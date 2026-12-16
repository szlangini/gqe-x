// Copyright 2026 NVIDIA Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The optimizer rule [`ExpandGroupingSets`] (F12): GQE's Substrait consumer executes an aggregate
//! with one grouping only ("Does not support groupby with multiple keys"), so an aggregate over
//! `GROUPING SETS`, `ROLLUP` or `CUBE` reaches GQE as a `UNION ALL` of plain aggregates, one per
//! grouping set, each over the same input and with the same measures.
//!
//! DataFusion's aggregate over grouping sets has the schema `[distinct keys, __grouping_id,
//! measures]`. Each branch of the union is a projection over `Aggregate(keys of the set, measures)`
//! with exactly that schema: a key of the set is the branch's key, a key outside the set is a NULL
//! of the key's type, `__grouping_id` is the set's id as a literal (DataFusion's layout: one bit per
//! distinct key, the first key the most significant, set when the key is outside the set), and the
//! measures are the branch's measures.
//!
//! - Every measure is recomputed per grouping set from the input rows; no measure is derived from
//!   another set's result, so every aggregate function keeps its meaning (AVG, COUNT DISTINCT,
//!   any_value).
//! - A NULL value of a key and the NULL of a key outside the set stay separate rows: they come from
//!   different branches.
//! - A duplicate grouping set is a duplicate branch, so its rows appear twice (SQL, DuckDB).
//! - The empty grouping set `()` is an aggregate without keys, which returns one row over empty
//!   input (COUNT 0, other measures NULL); Flight ExecutesKeylessAggregatesOverEmptyInput shows that
//!   GQE does.
//!
//! Refused before the expansion, each with its reason (Codex F12 r1):
//! - a constant-only grouping set (`GROUPING SETS ((k), ('x'))`), by the written-plan check
//!   `check_constant_grouping` (validate.rs), which checks every non-empty set, and again by the
//!   expansion on the optimized plan, where DataFusion may have folded a key to a constant
//!   (`CASE WHEN FALSE THEN v ELSE 1 END`, Codex F12 r2 #1): DataFusion would drop the keys of
//!   that branch, which then returns a row over empty input;
//! - a key outside a set of a type without a GQE NULL literal for its padding (BOOLEAN, SMALLINT:
//!   from_substrait.cpp, Codex F12 r2 B);
//! - an input that the branches could read differently (a LIMIT, a volatile expression) or
//!   volatile keys or measures, as for the DISTINCT rewrite ([`crate::distinct::unrepeatable`]):
//!   each branch reads the input again. A floating-point aggregate below is not refused (unlike
//!   for the DISTINCT rewrite, which joins its branches on such values): the branches are not
//!   joined, and each output row comes from one read of the input, as without the expansion;
//! - the empty set `()` without measures: DataFusion makes an aggregate without keys and measures
//!   a one-row `EmptyRelation`, a Substrait virtual table that GQE does not read;
//! - more than [`MAX_BRANCHES`] aggregates in the expanded plan, counted over the whole plan with
//!   nested expansions multiplied, before any set is enumerated; and more than [`MAX_BRANCHES`]
//!   sets in one `GROUP BY` on the SQL text ([`check_written_set_count`]), before DataFusion
//!   enumerates the sets of a mixed `GROUP BY s, CUBE(...)` (Codex F12 r2 #3). A single explicit
//!   set is no expansion and counts nothing (F13 r9);
//! - a filter conjunct without columns in the final plan of a query that expands, which DataFusion
//!   leaves when it pushes a filter on padded keys or GROUPING() into a branch (F13 r9, r10).
//!
//! `GROUPING()` (F13) is a literal per branch, as in DuckDB 1.5.6: BIGINT, and `GROUPING(a, b)`
//! has `a` as the most significant bit, set when `a` is outside the grouping set. The analyzer
//! rule [`ResolveGroupingPerSet`] runs first, before DataFusion resolves `GROUPING()` into bit
//! operations over its internal `__grouping_id` column, and replaces each `GROUPING(...)` of an
//! aggregate over grouping sets by the placeholder aggregate `gqe_grouping` (named like the
//! original output). The expansion computes it per branch and projects it as an Int64 literal; the
//! branch aggregate does not compute it. So GQE evaluates no grouping id and no bit operation. A
//! user column named `__grouping_id` is an ordinary column. The expansion's literal id is pruned
//! with the unused column. The rule replaces only `GROUPING()` of an expansion of several sets,
//! whose keys are bare columns, so every argument is found among them. Without an expansion (a
//! plain `GROUP BY`, a single explicit set) gqe-cli leaves `GROUPING()` to DataFusion, which
//! resolves it to 0 as in the base (INT32 where DuckDB has BIGINT, KNOWN-GQE-LIMITS B-32; Codex F12
//! r6). A `GROUPING()` that is not a measure of an aggregate is refused.

use datafusion::arrow::datatypes::{DataType, FieldRef};
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchemaRef, Result, ScalarValue, plan_err};
use datafusion::logical_expr::expr::{AggregateFunction, GroupingSet};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{
    Accumulator, Aggregate, AggregateUDF, AggregateUDFImpl, Expr, LogicalPlan, Projection,
    Signature, Union, Volatility,
};
use datafusion::optimizer::{AnalyzerRule, ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion::sql::sqlparser::ast::{
    Expr as SqlExpr, GroupByExpr, Query, SetExpr, Statement, Visit, Visitor,
};
use std::any::Any;
use std::ops::ControlFlow;
use std::sync::Arc;

/// The optimizer rule that expands an aggregate over grouping sets into a `UNION ALL` of plain
/// aggregates (module documentation). Registered before
/// [`crate::distinct::RewriteDistinctAggregates`], which then rewrites each branch.
#[derive(Debug, Default)]
pub struct ExpandGroupingSets;

impl ExpandGroupingSets {
    pub fn new() -> Self {
        Self
    }
}

/// The most aggregates that the expansion of one plan may produce (Codex F12 r1 #4). Prod-DS
/// query_55, query_6 and query_78 need at most 5.
pub const MAX_BRANCHES: usize = 64;

/// The number of grouping sets of `set`, or `None` if it does not fit in `usize`.
fn set_count(set: &GroupingSet) -> Option<usize> {
    match set {
        GroupingSet::Rollup(keys) => keys.len().checked_add(1),
        GroupingSet::Cube(keys) => {
            u32::try_from(keys.len()).ok().and_then(|n| 1usize.checked_shl(n))
        }
        GroupingSet::GroupingSets(sets) => Some(sets.len()),
    }
}

/// The number of grouping sets of one written `GROUP BY` expression, as DataFusion's SQL planner
/// counts it, saturating.
fn written_set_count(expr: &SqlExpr) -> u128 {
    match expr {
        SqlExpr::Rollup(keys) => keys.len() as u128 + 1,
        SqlExpr::Cube(keys) => {
            u32::try_from(keys.len()).ok().and_then(|n| 1u128.checked_shl(n)).unwrap_or(u128::MAX)
        }
        SqlExpr::GroupingSets(sets) => sets.len() as u128,
        _ => 1,
    }
}

/// Refuses a `GROUP BY` of `statement` (also in a subquery, a CTE or a view definition) whose
/// grouping sets, the product over its expressions as DataFusion crosses them (`GROUP BY s,
/// CUBE(a, b)`), are more than [`MAX_BRANCHES`]. On the SQL text, before DataFusion enumerates the
/// sets (Codex F12 r2 #3).
pub fn check_written_set_count(statement: &Statement) -> Result<()> {
    struct Counter(bool);
    impl Counter {
        fn set_expr(&mut self, body: &SetExpr) {
            match body {
                SetExpr::Select(select) => {
                    if let GroupByExpr::Expressions(exprs, _) = &select.group_by {
                        let count = exprs
                            .iter()
                            .map(written_set_count)
                            .fold(1u128, |product, n| product.saturating_mul(n));
                        self.0 |= count > MAX_BRANCHES as u128;
                    }
                }
                SetExpr::SetOperation { left, right, .. } => {
                    self.set_expr(left);
                    self.set_expr(right);
                }
                _ => {}
            }
        }
    }
    impl Visitor for Counter {
        type Break = ();
        fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
            self.set_expr(&query.body);
            ControlFlow::Continue(())
        }
    }
    let mut counter = Counter(false);
    let _ = statement.visit(&mut counter);
    if counter.0 {
        return plan_err!(
            "GQE expands at most {MAX_BRANCHES} grouping sets per query (nested expansions \
             multiplied); this query has more"
        );
    }
    Ok(())
}

/// Whether a key outside a grouping set may be padded with a NULL of `data_type`: a closed list of
/// the types whose NULL literal GQE's Substrait consumer reads with the same cuDF type as a column
/// of that type (Codex F12 r3, F12 r4). From `src/logical/from_substrait.cpp`: the producer's
/// Substrait type maps to cuDF in `substrait_to_cudf_type` (i8 INT8, i32 INT32, i64 INT64, fp32
/// FLOAT32, fp64 FLOAT64, string of any container variation STRING, date TIMESTAMP_DAYS: lines
/// 411-419); the typed-NULL switch builds a literal of exactly these (lines 644-656), and only an
/// integer type variation is refused (lines 534-542, 632). Not listed, so refused: BOOLEAN and
/// SMALLINT (no literal), timestamps (not lowered to Int64 when no L2 column is read), DECIMAL (the
/// literal is DECIMAL64 in `substrait_to_cudf_type_for_expression`, line 397, while a column's
/// width depends on its precision) and every other type.
fn has_null_literal(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int32
            | DataType::Int64
            | DataType::Float32
            | DataType::Float64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Date32
    )
}

/// The most (plan node, column) pairs that [`TypeTracer`] visits per aggregate (Codex F12 r4 #1).
const MAX_TRACE_VISITS: usize = 10_000;

/// Whether an output column of a plan has the same type in GQE as in DataFusion's schema: a
/// column read from a table, passed through unchanged, a string (one GQE type), or a `CASE` whose
/// results are such columns or NULL (its type is its results' type). A column computed otherwise
/// below the aggregate (`k + v`: Int32 here, INT64 in GQE) is not, so a NULL of its DataFusion
/// type could differ from GQE's branches (Codex F12 r3 #3). Each (plan node, column) is decided
/// once (memoized; shared projections would otherwise be revisited exponentially often), and at
/// most [`MAX_TRACE_VISITS`] are visited: beyond that the tracer fails, which refuses the query.
struct TypeTracer {
    memo: std::collections::HashMap<(*const LogicalPlan, usize), bool>,
    visits: usize,
}

impl TypeTracer {
    fn new() -> Self {
        Self { memo: std::collections::HashMap::new(), visits: 0 }
    }

    fn column(&mut self, plan: &LogicalPlan, index: usize) -> Result<bool> {
        let key = (plan as *const LogicalPlan, index);
        if let Some(known) = self.memo.get(&key) {
            return Ok(*known);
        }
        self.visits += 1;
        if self.visits > MAX_TRACE_VISITS {
            return plan_err!(
                "GQE does not support grouping sets over this input: tracing the types of the \
                 padded grouping keys visits more than {MAX_TRACE_VISITS} plan columns"
            );
        }
        let typed = self.decide(plan, index)?;
        self.memo.insert(key, typed);
        Ok(typed)
    }

    fn expr(&mut self, expr: &Expr, input: &LogicalPlan) -> Result<bool> {
        Ok(match expr {
            Expr::Alias(alias) => self.expr(&alias.expr, input)?,
            Expr::Column(column) => match input.schema().index_of_column(column) {
                Ok(index) => self.column(input, index)?,
                Err(_) => false,
            },
            Expr::Literal(value, _) => value.is_null(),
            Expr::Case(case) => {
                for (_, then) in &case.when_then_expr {
                    if !self.expr(then, input)? {
                        return Ok(false);
                    }
                }
                match &case.else_expr {
                    Some(e) => self.expr(e, input)?,
                    None => true,
                }
            }
            _ => false,
        })
    }

    fn decide(&mut self, plan: &LogicalPlan, index: usize) -> Result<bool> {
        if matches!(
            plan.schema().field(index).data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return Ok(true);
        }
        use datafusion::logical_expr::JoinType;
        match plan {
            LogicalPlan::TableScan(_) => Ok(true),
            LogicalPlan::Projection(projection) => {
                self.expr(&projection.expr[index], &projection.input)
            }
            LogicalPlan::Filter(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Repartition(_) => self.column(plan.inputs()[0], index),
            LogicalPlan::Union(union) => {
                for input in &union.inputs {
                    if !self.column(input, index)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LogicalPlan::Join(join) => {
                let left = join.left.schema().fields().len();
                match join.join_type {
                    JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                        if index < left {
                            self.column(&join.left, index)
                        } else {
                            self.column(&join.right, index - left)
                        }
                    }
                    JoinType::LeftSemi | JoinType::LeftAnti => self.column(&join.left, index),
                    JoinType::RightSemi | JoinType::RightAnti => self.column(&join.right, index),
                    _ => Ok(false),
                }
            }
            LogicalPlan::Aggregate(aggregate) => match aggregate.group_expr.get(index) {
                Some(key @ Expr::Column(_)) => self.expr(key, &aggregate.input),
                _ => Ok(false),
            },
            _ => Ok(false),
        }
    }
}

/// Whether the grouping key `key` of the optimized plan is a constant: no column, no subquery and
/// not volatile (an outer reference is constant within its subquery).
fn is_constant_key(key: &Expr) -> bool {
    !key.is_volatile()
        && !key
            .exists(|e| {
                Ok(matches!(
                    e,
                    Expr::Column(_)
                        | Expr::ScalarSubquery(_)
                        | Expr::Exists(_)
                        | Expr::InSubquery(_)
                        | Expr::GroupingSet(_)
                ))
            })
            .unwrap_or(true)
}

/// Whether `aggregate` is expanded into several branches: grouping sets other than one explicit
/// set (a ROLLUP, a CUBE, several sets, or a grouping set mixed with other keys).
pub fn expands(aggregate: &Aggregate) -> bool {
    match aggregate.group_expr.as_slice() {
        [Expr::GroupingSet(set)] => set_count(set).is_none_or(|n| n > 1),
        keys => keys.iter().any(|key| matches!(key, Expr::GroupingSet(_))),
    }
}

/// The most UNION inputs and table reads of a final plan that had an expansion (F13 r8, Codex
/// F12 r7): rewrites after the expansion (the DISTINCT rewrite) may copy its branches again.
/// Prod-DS query_90 needs 105 reads and 5 inputs, query_98 39 and 30.
pub const MAX_EXPANDED_UNION_INPUTS: usize = 64;
pub const MAX_EXPANDED_TABLE_READS: usize = 256;

/// Refuses a final plan `optimized` whose plan before optimization `before` expands grouping sets
/// and which has more than [`MAX_EXPANDED_UNION_INPUTS`] UNION inputs or
/// [`MAX_EXPANDED_TABLE_READS`] table reads in total (with subqueries), after all rewrites.
pub fn check_expanded_plan(before: &LogicalPlan, optimized: &LogicalPlan) -> Result<()> {
    let mut expanded = false;
    before.apply_with_subqueries(|node| {
        expanded = matches!(node, LogicalPlan::Aggregate(a) if expands(a));
        Ok(if expanded { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
    })?;
    if !expanded {
        return Ok(());
    }
    let (mut inputs, mut reads) = (0usize, 0usize);
    optimized.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::Union(union) => inputs += union.inputs.len(),
            LogicalPlan::TableScan(_) => reads += 1,
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    // F13 r9 (Codex F12 r8): DataFusion pushes a filter above the expansion into its branches,
    // where the padded keys and GROUPING() are literals; a predicate on them becomes a constant
    // that it may move below a branch's aggregate (the aggregate of () then returns a row that SQL
    // filters out). A filter without columns is refused in the final plan of such a query.
    let mut constant = None;
    optimized.apply_with_subqueries(|node| {
        // Each conjunct (F13 r10, Codex F12 r9): DataFusion joins the pushed constant with a
        // filter of the branch's input (`v > 0 AND <constant>`), also in a scan's filters.
        let predicates: Vec<&Expr> = match node {
            LogicalPlan::Filter(filter) => vec![&filter.predicate],
            LogicalPlan::TableScan(scan) => scan.filters.iter().collect(),
            _ => vec![],
        };
        let found = predicates
            .into_iter()
            .flat_map(|p| datafusion::logical_expr::utils::split_conjunction(p))
            .find(|conjunct| conjunct.column_refs().is_empty());
        if let Some(conjunct) = found {
            constant = Some(conjunct.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if let Some(predicate) = constant {
        return plan_err!(
            "GQE does not support a filter pushed into a grouping-set branch ({predicate}): \
             DataFusion moves a predicate on a padded key or GROUPING() below the branch's \
             aggregate, which can then return a row that SQL filters out"
        );
    }
    if inputs > MAX_EXPANDED_UNION_INPUTS || reads > MAX_EXPANDED_TABLE_READS {
        return plan_err!(
            "GQE expands at most {MAX_EXPANDED_UNION_INPUTS} UNION inputs and \
             {MAX_EXPANDED_TABLE_READS} table reads per query with grouping sets, after all \
             rewrites; this query has {inputs} and {reads}"
        );
    }
    Ok(())
}

/// The grouping set of an aggregate over grouping sets.
fn grouping_set(plan: &LogicalPlan) -> Option<&GroupingSet> {
    match plan {
        LogicalPlan::Aggregate(aggregate) => match aggregate.group_expr.as_slice() {
            [Expr::GroupingSet(set)] => Some(set),
            _ => None,
        },
        _ => None,
    }
}

/// The number of aggregates that expanding every grouping set in `plan` produces, where each copy
/// of an expanded input counts (`copies`: the product of the set counts of the enclosing
/// aggregates over grouping sets), or `None` if it overflows. A single explicit grouping set is
/// not an expansion (it becomes a plain GROUP BY) and counts nothing (F13 r9, Codex F12 r8).
fn branches(plan: &LogicalPlan, copies: usize) -> Option<usize> {
    let (copies, own) = match grouping_set(plan) {
        Some(set) => match set_count(set)? {
            1 => (copies, 0),
            n => {
                let copies = copies.checked_mul(n)?;
                (copies, copies)
            }
        },
        None => (copies, 0),
    };
    let mut total = Some(own);
    for input in plan.inputs() {
        total = total.and_then(|t| t.checked_add(branches(input, copies)?));
    }
    plan.apply_subqueries(|subquery| {
        total = total.and_then(|t| t.checked_add(branches(subquery, copies)?));
        Ok(TreeNodeRecursion::Continue)
    })
    .ok()?;
    total
}

/// The grouping sets of `set`, each as the expressions it groups by, in DataFusion's order. The
/// caller has bounded the count ([`MAX_BRANCHES`]).
fn grouping_sets(set: &GroupingSet) -> Vec<Vec<&Expr>> {
    match set {
        GroupingSet::Rollup(keys) => {
            (0..=keys.len()).rev().map(|n| keys[..n].iter().collect()).collect()
        }
        GroupingSet::Cube(keys) => (0..set_count(set).unwrap_or(0))
            .map(|mask| {
                keys.iter()
                    .enumerate()
                    .filter(|(i, _)| (mask >> i) & 1 == 1)
                    .map(|(_, key)| key)
                    .collect()
            })
            .collect(),
        GroupingSet::GroupingSets(sets) => sets.iter().map(|set| set.iter().collect()).collect(),
    }
}

/// The name of the placeholder aggregate of `GROUPING()` ([`ResolveGroupingPerSet`]).
const GROUPING_PLACEHOLDER: &str = "gqe_grouping";

/// The placeholder aggregate `gqe_grouping(keys...)`: BIGINT, computed only by the expansion as a
/// literal per grouping set. It has no accumulator.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct GroupingPlaceholder {
    signature: Signature,
}

impl GroupingPlaceholder {
    fn new() -> Self {
        Self { signature: Signature::variadic_any(Volatility::Immutable) }
    }
}

impl AggregateUDFImpl for GroupingPlaceholder {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        GROUPING_PLACEHOLDER
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn state_fields(&self, _args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        plan_err!("GROUPING() is computed by the grouping-set expansion, not as an aggregate")
    }

    fn accumulator(&self, _acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        plan_err!("GROUPING() is computed by the grouping-set expansion, not as an aggregate")
    }
}

/// The arguments of a `gqe_grouping` measure (possibly aliased), or `None` for another measure.
fn grouping_arguments(measure: &Expr) -> Option<&[Expr]> {
    match measure {
        Expr::Alias(alias) => grouping_arguments(&alias.expr),
        Expr::AggregateFunction(function) if function.func.name() == GROUPING_PLACEHOLDER => {
            Some(&function.params.args)
        }
        _ => None,
    }
}

/// The value of `GROUPING(arguments)` for the grouping set `keys`, as in DuckDB: the first
/// argument is the most significant bit, set when the argument is outside the set.
/// Every argument must be one of the aggregate's (column) keys `distinct`, so that a key that the
/// optimizer rewrote differently from the argument is refused, not reported as excluded.
fn grouping_value(arguments: &[Expr], keys: &[&Expr], distinct: &[&Expr]) -> Result<Expr> {
    if arguments.is_empty() || arguments.len() > 63 {
        return plan_err!("GQE supports GROUPING() of 1 to 63 grouping keys");
    }
    if !arguments.iter().all(|a| matches!(a, Expr::Column(_)) && distinct.contains(&a)) {
        return plan_err!("GQE supports GROUPING() only of grouping keys that are columns");
    }
    let mut value = 0i64;
    for argument in arguments {
        value = (value << 1) | i64::from(!keys.contains(&argument));
    }
    Ok(Expr::Literal(ScalarValue::Int64(Some(value)), None))
}

/// The literal grouping set id of type `data_type` with the bits of `excluded`.
fn grouping_id(excluded: u64, data_type: &datafusion::arrow::datatypes::DataType) -> Result<Expr> {
    use datafusion::arrow::datatypes::DataType;
    let value = match data_type {
        DataType::UInt8 => ScalarValue::UInt8(Some(excluded as u8)),
        DataType::UInt16 => ScalarValue::UInt16(Some(excluded as u16)),
        DataType::UInt32 => ScalarValue::UInt32(Some(excluded as u32)),
        DataType::UInt64 => ScalarValue::UInt64(Some(excluded)),
        other => return plan_err!("GQE does not expand a grouping set id of type {other}"),
    };
    Ok(Expr::Literal(value, None))
}

/// The output column `index` of `schema` as an expression.
fn column(schema: &DFSchemaRef, index: usize) -> Expr {
    Expr::Column(Column::from(schema.qualified_field(index)))
}

/// The `UNION ALL` of one aggregate per grouping set with the schema of `aggregate`, or `None` for
/// an aggregate without grouping sets.
fn expand(aggregate: &Aggregate) -> Result<Option<LogicalPlan>> {
    let set = match aggregate.group_expr.as_slice() {
        [Expr::GroupingSet(set)] => set,
        keys if keys.iter().any(|key| matches!(key, Expr::GroupingSet(_))) => {
            return plan_err!("GQE expects a grouping set to be the only grouping expression");
        }
        _ => return Ok(None),
    };
    let distinct = set.distinct_expr();
    let schema = &aggregate.schema;
    let id_index = distinct.len();
    if schema.fields().len() != id_index + 1 + aggregate.aggr_expr.len()
        || schema.field(id_index).name() != Aggregate::INTERNAL_GROUPING_ID
    {
        return plan_err!("GQE expects the keys, __grouping_id and the measures of a grouping set");
    }
    let id_type = schema.field(id_index).data_type();
    let sets = grouping_sets(set);
    // The measures that the branch aggregates compute: all but GROUPING().
    let measures: Vec<Expr> = aggregate
        .aggr_expr
        .iter()
        .filter(|measure| grouping_arguments(measure).is_none())
        .cloned()
        .collect();
    if measures.is_empty() && sets.iter().any(|keys| keys.is_empty()) {
        return plan_err!(
            "GQE does not support the empty grouping set () without aggregates: DataFusion plans \
             it as a one-row virtual table, which GQE does not read"
        );
    }
    // F13 r8 (Codex F12 r7): a window function below the expansion; each branch would compute
    // it again, and an unordered one (row_number() OVER ()) could select different rows.
    if sets.len() > 1 {
        let mut window = false;
        aggregate.input.apply_with_subqueries(|node| {
            window = matches!(node, LogicalPlan::Window(_));
            Ok(if window { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
        })?;
        if window {
            return plan_err!(
                "GQE does not support grouping sets over a window function: the expansion reads \
                 the input once per grouping set, and the sets could see different rows"
            );
        }
    }
    if sets.len() > 1 {
        use crate::distinct::Unrepeatable;
        let what = match crate::distinct::unrepeatable(aggregate, false)? {
            None => None,
            Some(Unrepeatable::Key) => Some("volatile grouping keys"),
            Some(Unrepeatable::Argument) => Some("volatile aggregate arguments"),
            Some(Unrepeatable::Input(what)) => Some(what),
        };
        if let Some(what) = what {
            return plan_err!(
                "GQE does not support grouping sets with {what}: the expansion reads the input \
                 once per grouping set, and the sets could see different rows"
            );
        }
    }
    if sets.iter().any(|keys| !keys.is_empty() && keys.iter().all(|key| is_constant_key(key))) {
        return plan_err!(
            "GQE does not support grouping by constants only: the optimizer folded the keys of a \
             grouping set to constants, and DataFusion drops them, so an empty input returns one \
             row where SQL returns none"
        );
    }
    // F12 r4: the keys are columns, each at most once per set, and every key outside a set has a
    // NULL that GQE reads with the type of its branches. A single set pads nothing: it is an
    // ordinary GROUP BY (Codex F12 r4 #2).
    if sets.len() > 1 && !distinct.iter().all(|key| matches!(key, Expr::Column(_))) {
        return plan_err!(
            "GQE supports only columns as grouping keys of grouping sets: the expansion pads a \
             key outside a set with a NULL of the key's type, which for a computed key may differ \
             from GQE's type"
        );
    }
    if sets.len() > 1
        && sets.iter().any(|keys| keys.iter().enumerate().any(|(i, key)| keys[..i].contains(key)))
    {
        return plan_err!("GQE does not support a grouping set with the same grouping key twice");
    }
    let mut tracer = TypeTracer::new();
    for (index, key) in distinct.iter().enumerate() {
        if sets.iter().all(|keys| keys.contains(key)) {
            continue;
        }
        let field = schema.field(index);
        if !has_null_literal(field.data_type()) {
            return plan_err!(
                "GQE has no NULL literal of type {} for the grouping key {} outside a grouping set",
                field.data_type(),
                field.name()
            );
        }
        let typed = tracer.expr(key, &aggregate.input)?;
        if !typed {
            return plan_err!(
                "GQE does not support the grouping key {} outside a grouping set: it is computed \
                 below the aggregate, and GQE may compute it with another type than the NULL that \
                 pads it",
                field.name()
            );
        }
    }
    let mut branches = Vec::new();
    for keys in sets {
        // The keys of this set, each once, in the order of the distinct keys.
        let included: Vec<&Expr> =
            distinct.iter().copied().filter(|key| keys.contains(key)).collect();
        let branch = Aggregate::try_new(
            Arc::clone(&aggregate.input),
            included.iter().map(|key| (*key).clone()).collect(),
            measures.clone(),
        )?;
        let branch_schema = Arc::clone(&branch.schema);
        let mut excluded = 0u64;
        let mut exprs = Vec::with_capacity(schema.fields().len());
        for key in &distinct {
            excluded <<= 1;
            match included.iter().position(|k| k == key) {
                Some(position) => exprs.push(column(&branch_schema, position)),
                None => {
                    excluded |= 1;
                    let data_type = schema.field(exprs.len()).data_type();
                    exprs.push(Expr::Literal(ScalarValue::try_from(data_type)?, None));
                }
            }
        }
        exprs.push(grouping_id(excluded, id_type)?);
        let mut computed = included.len();
        for measure in &aggregate.aggr_expr {
            match grouping_arguments(measure) {
                Some(arguments) => exprs.push(grouping_value(arguments, &keys, &distinct)?),
                None => {
                    exprs.push(column(&branch_schema, computed));
                    computed += 1;
                }
            }
        }
        // Each expression takes the name of the aggregate's output column.
        let exprs = exprs
            .into_iter()
            .enumerate()
            .map(|(index, expr)| {
                let (qualifier, field) = schema.qualified_field(index);
                expr.alias_qualified(qualifier.cloned(), field.name())
            })
            .collect();
        branches.push(LogicalPlan::Projection(Projection::try_new_with_schema(
            exprs,
            Arc::new(LogicalPlan::Aggregate(branch)),
            Arc::clone(schema),
        )?));
    }
    if branches.len() == 1 {
        return Ok(branches.pop());
    }
    // A union derives an unqualified schema from its inputs (`optimize_projections` rebuilds it),
    // so a projection over it restores the aggregate's qualified output names.
    let union = LogicalPlan::Union(Union::try_new(branches.into_iter().map(Arc::new).collect())?);
    let union_schema = Arc::clone(union.schema());
    let exprs = (0..schema.fields().len())
        .map(|index| {
            let (qualifier, field) = schema.qualified_field(index);
            column(&union_schema, index).alias_qualified(qualifier.cloned(), field.name())
        })
        .collect();
    Ok(Some(LogicalPlan::Projection(Projection::try_new_with_schema(
        exprs,
        Arc::new(union),
        Arc::clone(schema),
    )?)))
}

/// The analyzer rule that replaces `GROUPING()` of an aggregate over grouping sets by the
/// placeholder `gqe_grouping` (module documentation). Registered first, before DataFusion's
/// analyzer resolves `GROUPING()` into bit operations over `__grouping_id`.
#[derive(Debug, Default)]
pub struct ResolveGroupingPerSet;

/// Whether `plan` is an aggregate over several grouping sets that calls `GROUPING()`.
fn calls_grouping(plan: &LogicalPlan) -> bool {
    grouping_set(plan).and_then(set_count).is_some_and(|n| n > 1)
        && plan.expressions().iter().any(|e| {
            e.exists(|e| Ok(matches!(e, Expr::AggregateFunction(f) if f.func.name() == "grouping")))
                .unwrap_or(false)
        })
}

/// `aggregate` with every `GROUPING(...)` measure replaced by `gqe_grouping(...)`, grouped by
/// `set`.
fn replace_grouping(aggregate: &Aggregate, set: &GroupingSet) -> Result<LogicalPlan> {
    let keys = set.distinct_expr();
    let placeholder = Arc::new(AggregateUDF::new_from_impl(GroupingPlaceholder::new()));
    let measures = aggregate
        .aggr_expr
        .iter()
        .map(|measure| match measure {
            Expr::AggregateFunction(function) if function.func.name() == "grouping" => {
                let params = &function.params;
                if params.distinct || params.filter.is_some() || !params.order_by.is_empty() {
                    return plan_err!(
                        "GQE supports GROUPING() without DISTINCT, FILTER or ORDER BY"
                    );
                }
                // Before the optimizer may prune the measure (Codex F12 r6).
                if params.args.is_empty() || params.args.len() > 63 {
                    return plan_err!("GQE supports GROUPING() of 1 to 63 grouping keys");
                }
                if !params.args.iter().all(|a| keys.contains(&a)) {
                    return plan_err!("GQE supports GROUPING() only of grouping keys");
                }
                let name = measure.schema_name().to_string();
                Ok(Expr::AggregateFunction(AggregateFunction::new_udf(
                    Arc::clone(&placeholder),
                    params.args.clone(),
                    false,
                    None,
                    vec![],
                    None,
                ))
                .alias(name))
            }
            measure => Ok(measure.clone()),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::clone(&aggregate.input),
        vec![Expr::GroupingSet(set.clone())],
        measures,
    )?))
}

impl AnalyzerRule for ResolveGroupingPerSet {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        let mut found = false;
        plan.apply_with_subqueries(|node| {
            if !matches!(node, LogicalPlan::Aggregate(_)) {
                node.apply_expressions(|expr| {
                    expr.apply(|e| match e {
                        Expr::AggregateFunction(f) if f.func.name() == "grouping" => {
                            plan_err!("GQE does not support GROUPING() outside an aggregate")
                        }
                        Expr::WindowFunction(w) if w.fun.name() == "grouping" => {
                            plan_err!("GQE does not support GROUPING() as a window function")
                        }
                        _ => Ok(TreeNodeRecursion::Continue),
                    })
                })?;
            }
            found |= calls_grouping(node);
            Ok(TreeNodeRecursion::Continue)
        })?;
        if !found {
            return Ok(plan);
        }
        // The placeholder is BIGINT where DataFusion's GROUPING() is INT32, so the schemas above a
        // replaced aggregate are recomputed.
        plan.transform_up_with_subqueries(|node| {
            if calls_grouping(&node) {
                let LogicalPlan::Aggregate(aggregate) = &node else {
                    unreachable!("calls_grouping holds only for an aggregate");
                };
                let Some(set) = grouping_set(&node).cloned() else {
                    unreachable!("calls_grouping holds only for grouping sets");
                };
                return replace_grouping(aggregate, &set).map(Transformed::yes);
            }
            node.recompute_schema().map(Transformed::yes)
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "gqe_resolve_grouping_per_set"
    }
}

impl OptimizerRule for ExpandGroupingSets {
    fn name(&self) -> &str {
        "gqe_expand_grouping_sets"
    }

    /// The rule visits the whole plan itself, to bound the expansion before it starts.
    fn apply_order(&self) -> Option<ApplyOrder> {
        None
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut has_set = false;
        plan.apply_with_subqueries(|node| {
            has_set = grouping_set(node).is_some();
            Ok(if has_set { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
        })?;
        if !has_set {
            return Ok(Transformed::no(plan));
        }
        match branches(&plan, 1) {
            Some(n) if n <= MAX_BRANCHES => {}
            _ => {
                return plan_err!(
                    "GQE expands at most {MAX_BRANCHES} grouping sets per query (nested expansions \
                     multiplied); this query has more"
                );
            }
        }
        plan.transform_up_with_subqueries(|node| {
            let LogicalPlan::Aggregate(aggregate) = &node else {
                return Ok(Transformed::no(node));
            };
            match expand(aggregate)? {
                Some(expanded) => Ok(Transformed::yes(expanded)),
                None => Ok(Transformed::no(node)),
            }
        })
    }
}
