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

//! Rewrite of DISTINCT aggregates into plain aggregates for GQE.
//!
//! GQE aggregations have no distinct mode, and GQE's Substrait consumer rejects
//! `COUNT`, `SUM` and `AVG` with `DISTINCT`. DataFusion's
//! `single_distinct_to_groupby` rule already removes DISTINCT when all
//! distinct aggregates share one argument and the other aggregates can be
//! split. [`RewriteDistinctAggregates`] handles the remaining cases, for
//! example `COUNT(DISTINCT a), COUNT(DISTINCT b), SUM(c)` in one aggregate.
//!
//! # Design
//!
//! An aggregate with grouping keys `G`, plain aggregates `P`, and distinct
//! aggregates over arguments `x_1 .. x_n` becomes one branch per argument plus
//! one branch for `P`:
//!
//! - Branch `x_j` groups the input by `G, x_j` to remove duplicates, then
//!   groups that by `G` and applies the distinct aggregates of `x_j` without
//!   DISTINCT.
//! - The plain branch groups the input by `G` and applies `P`.
//!
//! Every branch has exactly one row per group of `G`, because each groups the
//! same input by `G` without filtering. The branches are joined on `G` with
//! null-safe equality, and a final projection restores the names, qualifiers
//! and order of the original output. The join is null-safe even when the
//! schema declares the keys NOT NULL, because the declared nullability of a
//! client's schema need not hold for the data.
//! Without grouping keys each branch has one row and gets a constant join key.
//!
//! A NULL argument forms its own group in the first step and is ignored by
//! `COUNT`, `SUM` and `AVG` in the second, as DISTINCT requires. An empty input
//! without grouping keys still returns one row, because the second step of
//! every branch is an ungrouped aggregate.
//!
//! The rewrite reads the input once per branch. Sharing it would need a
//! common-subplan facility that Substrait plans from DataFusion do not carry.
//!
//! `MIN`, `MAX` and unordered `ANY_VALUE` are the same with and without
//! DISTINCT and need no rewrite.
//!
//! # Rejections
//!
//! A DISTINCT aggregate that this rule cannot rewrite exactly fails planning
//! with an error, so it never reaches GQE (whose consumer would also reject
//! it):
//!
//! - grouping sets, DISTINCT aggregates other than `COUNT`, `SUM` and `AVG`,
//!   and DISTINCT aggregates with a filter, an ordering or not exactly one
//!   argument;
//! - an argument whose outermost operation is a cast that can map distinct
//!   values to one value in GQE's physical types (for example the `BIGINT` to
//!   `DOUBLE` coercion of `AVG`, or `BIGINT` to `DECIMAL(19, 0)`, which GQE
//!   executes as FLOAT64). The DISTINCT domain would then depend on whether the cast was
//!   written or inserted by type coercion;
//! - an input that is not repeatable: a `LIMIT` or a fetch anywhere below the
//!   aggregate, a volatile expression, or a floating-point or decimal
//!   aggregate whose value depends on GQE's concurrent accumulation order and
//!   selects rows or forms keys (a filter, join condition, grouping key,
//!   DISTINCT, window key, sort, subquery, the rewrite's keys or DISTINCT
//!   arguments). The branches read the input independently and could see
//!   different rows or keys. Such a value may reach the plain aggregates of the
//!   rewrite, which the plain branch computes once (F24, Prod-DS query_69 and
//!   query_92);
//! - a rewrite with more than [`MAX_BRANCHES`] branches, or one nested in
//!   more than [`MAX_NESTING`] levels of rewrites in total. Every level
//!   multiplies the reads of the input below it by its number of branches.

use std::collections::HashMap;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, JoinType, NullEquality, Result, plan_err};
use datafusion::logical_expr::expr::AggregateFunction;
use datafusion::logical_expr::{
    Aggregate, Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder, lit,
};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

/// Aggregates whose DISTINCT form this rule rewrites.
const REWRITTEN: [&str; 3] = ["count", "sum", "avg"];

/// Aggregates whose result does not depend on DISTINCT (`any_value` only without an ordering).
const DISTINCT_INVARIANT: [&str; 3] = ["min", "max", "any_value"];

/// The largest number of branches of one rewrite.
pub const MAX_BRANCHES: usize = 8;

/// The largest number of rewrites on one path from the root to a table scan.
pub const MAX_NESTING: usize = 2;

/// The optimizer rule. See the module documentation.
#[derive(Debug, Default)]
pub struct RewriteDistinctAggregates;

impl RewriteDistinctAggregates {
    pub fn new() -> Self {
        Self
    }
}

/// Returns the aggregate function of `expr`, looking through aliases.
fn aggregate_function(expr: &Expr) -> Option<&AggregateFunction> {
    match expr {
        Expr::Alias(alias) => aggregate_function(&alias.expr),
        Expr::AggregateFunction(function) => Some(function),
        _ => None,
    }
}

/// Whether the aggregate is DISTINCT with a result that depends on it.
pub(crate) fn needs_distinct(function: &AggregateFunction) -> bool {
    function.params.distinct
        && !(DISTINCT_INVARIANT.contains(&function.func.name())
            && function.params.order_by.is_empty())
}

/// Whether the rule can rewrite this DISTINCT aggregate.
fn is_rewritable(function: &AggregateFunction) -> bool {
    REWRITTEN.contains(&function.func.name())
        && function.params.args.len() == 1
        && function.params.filter.is_none()
        && function.params.order_by.is_empty()
}

/// The digits that GQE's native decimal mode holds (DECIMAL64), whatever precision a type
/// declares.
const DECIMAL64_DIGITS: i16 = 18;

/// The significant digits that FLOAT64 holds exactly.
const FLOAT64_DIGITS: u8 = 15;

/// Whether every value of `from` maps to a different value of `to` in GQE's physical
/// representation, so DISTINCT before and after the cast agree. GQE executes DECIMAL as FLOAT64 by
/// default and as DECIMAL64 in the native mode, so a cast to a decimal must be exact in both: the
/// source fits FLOAT64 exactly, the scaled source fits 18 digits, and no digit is cut off.
fn is_injective_cast(from: &DataType, to: &DataType) -> bool {
    use DataType::*;
    if from == to || from == &Null {
        return true;
    }
    match (from, to) {
        (Int8 | Int16 | Int32, Decimal128(p, s)) => {
            let digits: i16 = match from {
                Int8 => 3,
                Int16 => 5,
                _ => 10,
            };
            *s >= 0 && *p as i16 - *s as i16 >= digits && digits + *s as i16 <= DECIMAL64_DIGITS
        }
        (Decimal128(p1, s1), Decimal128(p2, s2)) => {
            let (p1, s1, p2, s2) = (*p1 as i16, *s1 as i16, *p2 as i16, *s2 as i16);
            s2 >= s1 && p2 - s2 >= p1 - s1 && p1 + (s2 - s1) <= DECIMAL64_DIGITS
        }
        (Decimal128(p, _), Float64) => *p <= FLOAT64_DIGITS,
        (Int8, Int16 | Int32 | Int64 | Float32 | Float64)
        | (Int16, Int32 | Int64 | Float32 | Float64)
        | (Int32, Int64 | Float64)
        | (UInt8, Int16 | Int32 | Int64 | UInt16 | UInt32 | UInt64 | Float32 | Float64)
        | (UInt16, Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64)
        | (UInt32, Int64 | UInt64 | Float64)
        | (Float32, Float64)
        | (Utf8, Utf8View | LargeUtf8)
        | (Utf8View, Utf8 | LargeUtf8)
        | (LargeUtf8, Utf8 | Utf8View) => true,
        _ => false,
    }
}

/// The largest DECIMAL precision whose values FLOAT64 (GQE's default DECIMAL representation)
/// holds exactly.
const EXACT_DECIMAL_COLUMN_DIGITS: u8 = FLOAT64_DIGITS;

pub(crate) fn is_decimal(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..)
            | DataType::Decimal256(..)
    )
}

/// Rejects a DISTINCT argument whose values GQE could represent differently from SQL, so that
/// equal and distinct values would be compared in another domain. The argument is traced through
/// the input plan to the stored columns. It is rejected if any expression on the way
///
/// - is a cast that can merge distinct values in GQE's physical types (an explicit cast as well as
///   one inserted by type coercion, for example `BIGINT` to `DOUBLE` for `AVG`);
/// - computes a DECIMAL value other than a literal or a stored column (`CASE`, arithmetic, `SUM`
///   and the like): GQE computes DECIMAL in FLOAT64 by default and does not round to the scale;
/// - reads a stored DECIMAL column with more digits than FLOAT64 holds exactly;
/// - cannot be traced (an unsupported plan node).
pub(crate) fn check_distinct_domain(argument: &Expr, input: &LogicalPlan) -> Result<()> {
    Tracer::new(argument, Domain::Distinct).expr(argument, input, 0)
}

/// Rejects a value whose identity GQE's physical DECIMAL representation (FLOAT64 by default) can
/// change: a grouping key, which must split and merge groups as in SQL, or an `ANY_VALUE`
/// argument, which must return one of the SQL values. The value is traced like a DISTINCT
/// argument, but only DECIMAL values are restricted: a computed DECIMAL, a cast to DECIMAL from
/// a type that FLOAT64 does not hold exactly, and a stored DECIMAL column with more digits than
/// FLOAT64 holds. Other casts compute the same values as in SQL.
pub(crate) fn check_physical_domain(
    value: &Expr,
    input: &LogicalPlan,
    context: &str,
) -> Result<()> {
    Tracer::new(value, Domain::Physical(context)).expr(value, input, 0)
}

/// The deepest plan that a [`Tracer`] traces.
const MAX_TRACE_DEPTH: usize = 256;

/// The most plan columns and expressions that one [`Tracer`] visits. With memoized columns this
/// bounds the work for plans that reference a column many times.
const MAX_TRACE_VISITS: usize = 100_000;

/// What a [`Tracer`] checks.
#[derive(Clone, Copy)]
enum Domain<'a> {
    /// A DISTINCT argument: see [`check_distinct_domain`].
    Distinct,
    /// A value in the named context: see [`check_physical_domain`].
    Physical(&'a str),
}

/// Traces one value through a plan. Columns that passed are memoized by plan node and index, so
/// each is checked once however often it is referenced.
struct Tracer<'a> {
    argument: &'a Expr,
    domain: Domain<'a>,
    checked: std::collections::HashSet<(*const LogicalPlan, usize)>,
    visits: usize,
}

impl<'a> Tracer<'a> {
    fn new(argument: &'a Expr, domain: Domain<'a>) -> Self {
        Self { argument, domain, checked: Default::default(), visits: 0 }
    }

    fn error<T>(&self, why: String) -> Result<T> {
        match self.domain {
            Domain::Distinct => plan_err!(
                "GQE does not support DISTINCT over {why}, whose values GQE can represent in \
                 another domain: {}",
                self.argument
            ),
            Domain::Physical(context) => plan_err!(
                "GQE does not support {context} over {why}, whose values GQE can represent in \
                 another domain: {}",
                self.argument
            ),
        }
    }

    fn visit(&mut self, depth: usize) -> Result<()> {
        self.visits += 1;
        if depth > MAX_TRACE_DEPTH {
            return self.error("a plan too deep to trace".to_string());
        }
        if self.visits > MAX_TRACE_VISITS {
            return self.error("a plan too large to trace".to_string());
        }
        Ok(())
    }

    fn expr(&mut self, expr: &Expr, plan: &LogicalPlan, depth: usize) -> Result<()> {
        /// Aggregate and window functions whose result is one of their argument values.
        const VALUE_FUNCTIONS: [&str; 8] =
            ["min", "max", "any_value", "first_value", "last_value", "nth_value", "lag", "lead"];
        self.visit(depth)?;
        let schema = plan.schema();
        let domain = self.domain;
        let mut result = Ok(());
        expr.apply(|e| {
            // `COUNT` or `RANK` over DECIMAL values is an integer that is not traced. Functions
            // that return one of their inputs are traced whatever their type: `MIN(CAST(CAST(x
            // AS DECIMAL(19, 0)) AS BIGINT))` returns a value of the lossy cast. Other non-DECIMAL
            // aggregates of such values are a known limit (experiment/design/KNOWN-GQE-LIMITS.md).
            let function = match e {
                Expr::AggregateFunction(f) => Some(f.func.name()),
                Expr::WindowFunction(f) => Some(f.fun.name()),
                _ => None,
            };
            if let (Domain::Physical(_), Some(function)) = (domain, function) {
                if !VALUE_FUNCTIONS.contains(&function)
                    && e.get_type(schema).is_ok_and(|t| !is_decimal(&t))
                {
                    return Ok(TreeNodeRecursion::Jump);
                }
            }
            // F33: DATE ± a constant INTEGER day count (its Duration-to-Interval coercion cast
            // included) shifts DATEs one-to-one: trace only the DATE operand.
            if let Some(date) = crate::date_days::constant_shift_operand(e)
                .filter(|d| d.get_type(schema).is_ok_and(|t| t == DataType::Date32))
            {
                let checked = self.expr(date, plan, depth + 1);
                if checked.is_err() {
                    result = checked;
                    return Ok(TreeNodeRecursion::Stop);
                }
                return Ok(TreeNodeRecursion::Jump);
            }
            let checked = match e {
                Expr::Alias(_) | Expr::Literal(..) => Ok(()),
                Expr::Column(column) => match schema.index_of_column(column) {
                    Ok(index) => self.column(plan, index, depth + 1),
                    Err(_) => self.error(format!("the untraceable column {column}")),
                },
                // `MIN`, `MAX` and `ANY_VALUE` return one of their (traced) inputs.
                Expr::AggregateFunction(f)
                    if ["min", "max", "any_value"].contains(&f.func.name()) =>
                {
                    Ok(())
                }
                Expr::WindowFunction(f) if ["min", "max", "any_value"].contains(&f.fun.name()) => {
                    Ok(())
                }
                Expr::Cast(cast) => self.cast(&cast.expr, &cast.data_type, schema),
                Expr::TryCast(cast) => self.cast(&cast.expr, &cast.data_type, schema),
                _ => match e.get_type(schema) {
                    Ok(t) if is_decimal(&t) => {
                        self.error(format!("a computed DECIMAL value ({e})"))
                    }
                    Ok(_) => Ok(()),
                    Err(_) => self.error(format!("the untraceable expression {e}")),
                },
            };
            if checked.is_err() {
                result = checked;
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        result
    }

    fn cast(&self, inner: &Expr, to: &DataType, schema: &DFSchema) -> Result<()> {
        let from = inner.get_type(schema)?;
        let exact = match self.domain {
            Domain::Distinct => is_injective_cast(&from, to),
            Domain::Physical(_) => !is_decimal(to) || is_exact_in_float64(&from),
        };
        if exact {
            Ok(())
        } else {
            self.error(format!("a cast from {from} to {to}, which can merge values"))
        }
    }

    /// Checks the expression that defines output column `index` of `plan`.
    fn column(&mut self, plan: &LogicalPlan, index: usize, depth: usize) -> Result<()> {
        use datafusion::logical_expr::Distinct;
        self.visit(depth)?;
        let key = (plan as *const LogicalPlan, index);
        if self.checked.contains(&key) {
            return Ok(());
        }
        // Every index below is within the output of `plan`, which is laid out as matched.
        if index >= plan.schema().fields().len() {
            return self.error(format!("a column beyond the output of a {} node", plan.display()));
        }
        match plan {
            LogicalPlan::Projection(p) => match p.expr.get(index) {
                Some(e) => self.expr(e, &p.input, depth)?,
                None => return self.error("an untraceable projection output".to_string()),
            },
            LogicalPlan::Filter(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Repartition(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Distinct(Distinct::All(_)) => {
                self.column(plan.inputs()[0], index, depth + 1)?
            }
            LogicalPlan::Join(j) => {
                let left = j.left.schema().fields().len();
                let right = j.right.schema().fields().len();
                let outputs = j.schema.fields().len();
                if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                    self.column(&j.right, index, depth + 1)?
                } else if index < left {
                    self.column(&j.left, index, depth + 1)?
                } else if outputs == left + right {
                    self.column(&j.right, index - left, depth + 1)?
                } else if outputs == left + 1
                    && j.schema.field(index).data_type() == &DataType::Boolean
                {
                    // The mark column of a mark join.
                } else {
                    return self.error(format!("an untraceable {} join output", j.join_type));
                }
            }
            LogicalPlan::Aggregate(a) => {
                if a.group_expr.iter().any(|g| matches!(g, Expr::GroupingSet(_))) {
                    return self.error("a grouping-set output".to_string());
                }
                let groups = a.group_expr.len();
                let e = if index < groups {
                    a.group_expr.get(index)
                } else {
                    a.aggr_expr.get(index - groups)
                };
                match e {
                    Some(e) => self.expr(e, &a.input, depth)?,
                    None => return self.error("an untraceable aggregate output".to_string()),
                }
            }
            LogicalPlan::Window(w) => {
                let inputs = w.input.schema().fields().len();
                if index < inputs {
                    self.column(&w.input, index, depth + 1)?
                } else {
                    match w.window_expr.get(index - inputs) {
                        Some(e) => self.expr(e, &w.input, depth)?,
                        None => return self.error("an untraceable window output".to_string()),
                    }
                }
            }
            LogicalPlan::Union(u) => {
                for input in &u.inputs {
                    self.column(input, index, depth + 1)?;
                }
            }
            // F27: the values of a recursive query are those of its static and recursive terms.
            // The column counts as checked while they are traced: a work table that the recursive
            // term reads holds only values that the trace checks (coinduction).
            LogicalPlan::RecursiveQuery(r) => {
                self.checked.insert(key);
                self.column(&r.static_term, index, depth + 1)?;
                self.column(&r.recursive_term, index, depth + 1)?;
            }
            // F27: a work table holds the values of the recursive query that defines it.
            LogicalPlan::TableScan(scan) if crate::recursive::work_table_name(scan).is_some() => {
                let name = scan.table_name.table();
                let source = scan.projection.as_ref().map_or(index, |p| p[index]);
                match crate::recursive::definition(plan) {
                    Some(definition) => self.column(&definition, source, depth + 1)?,
                    None => return self.error(format!("the untraceable work table {name}")),
                }
            }
            LogicalPlan::TableScan(scan) => match scan.projected_schema.field(index).data_type() {
                DataType::Decimal128(p, _) | DataType::Decimal64(p, _) | DataType::Decimal32(p, _)
                    if *p <= EXACT_DECIMAL_COLUMN_DIGITS => {}
                t if is_decimal(t) => {
                    return self.error(format!("a stored {t} column beyond FLOAT64 precision"));
                }
                _ => {}
            },
            LogicalPlan::Values(_) | LogicalPlan::EmptyRelation(_) => {}
            other => return self.error(format!("an untraceable {} node", other.display())),
        }
        self.checked.insert(key);
        Ok(())
    }
}

/// Whether FLOAT64, GQE's default DECIMAL representation, holds every value of `from` exactly, so
/// that a cast to DECIMAL keeps it.
pub(crate) fn is_exact_in_float64(from: &DataType) -> bool {
    use DataType::*;
    match from {
        Null | Int8 | Int16 | Int32 | UInt8 | UInt16 | UInt32 | Float16 | Float32 | Float64 => true,
        Decimal32(p, _) | Decimal64(p, _) | Decimal128(p, _) | Decimal256(p, _) => {
            *p <= EXACT_DECIMAL_COLUMN_DIGITS
        }
        _ => false,
    }
}

/// Why an aggregate rewritten into branches that each read its input could see different rows.
pub(crate) enum Unrepeatable {
    /// A volatile grouping key.
    Key,
    /// A volatile aggregate argument.
    Argument,
    /// The input has this (a LIMIT, a volatile expression, a floating-point aggregate).
    Input(&'static str),
}

/// What makes `aggregate` unrepeatable for a rewrite that reads its input once per branch: the
/// DISTINCT rewrite here and the grouping-set expansion ([`crate::grouping_sets`]).
///
/// `floating` also refuses a floating-point aggregate below whose value selects rows or forms keys
/// ([`float_selection`], accumulation order): the DISTINCT rewrite joins its branches on the keys,
/// so values that differ in the last bit lose rows. The grouping-set branches are not joined; each
/// output row comes from one read of the input.
pub(crate) fn unrepeatable(
    aggregate: &Aggregate,
    floating: bool,
) -> Result<Option<Unrepeatable>> {
    if aggregate.group_expr.iter().any(Expr::is_volatile) {
        return Ok(Some(Unrepeatable::Key));
    }
    if aggregate.aggr_expr.iter().any(Expr::is_volatile) {
        return Ok(Some(Unrepeatable::Argument));
    }
    let mut problem: Option<&'static str> = None;
    aggregate.input.apply_with_subqueries(|node| {
        let found = match node {
            LogicalPlan::Limit(_) => Some("a LIMIT"),
            LogicalPlan::Sort(sort) if sort.fetch.is_some() => Some("a LIMIT"),
            LogicalPlan::TableScan(scan) if scan.fetch.is_some() => Some("a LIMIT"),
            _ if node.expressions().iter().any(Expr::is_volatile) => {
                Some("a volatile expression")
            }
            _ => None,
        };
        if found.is_some() {
            problem = found;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if problem.is_none() && floating {
        problem = float_selection(aggregate).err();
    }
    Ok(problem.map(Unrepeatable::Input))
}

/// The refusal of [`float_selection`]: the existing message's subject, with the reason.
const FLOAT_SELECTION: &str =
    "a floating-point aggregate that selects rows or forms keys below the DISTINCT aggregate";

/// F24: whether every branch of a DISTINCT rewrite of `aggregate` reads the same rows and keys
/// although its input holds an order-dependent floating-point aggregate (Prod-DS query_69,
/// query_92). A column-level taint walk: the outputs of such aggregates and windows are tainted,
/// and so is every value computed from a tainted value (also a COUNT of it, whose NULLs can depend
/// on it). A tainted value may only reach the plain aggregates of the rewrite, which the plain
/// branch computes once, and no plain aggregate argument may hold a subquery. It must not
/// reach a filter, a join condition, a grouping key, a DISTINCT, a window's PARTITION BY or ORDER
/// BY, a sort, a subquery, an aggregate's FILTER or ORDER BY, the rewrite's grouping keys or a
/// DISTINCT argument. A node that the walk does not know refuses any tainted input
/// (fail-closed); a column reference that does not resolve is tainted when any input column is.
fn float_selection(aggregate: &Aggregate) -> std::result::Result<(), &'static str> {
    let input = taint(&aggregate.input)?;
    let schema = aggregate.input.schema();
    if aggregate.group_expr.iter().any(|e| reads(e, &input, schema)) {
        return Err(FLOAT_SELECTION);
    }
    for expr in &aggregate.aggr_expr {
        match aggregate_function(expr) {
            Some(f) if needs_distinct(f) => {
                if f.params.args.iter().any(|a| reads(a, &input, schema)) {
                    return Err(FLOAT_SELECTION);
                }
            }
            Some(f) => {
                let params = &f.params;
                // Codex F24 r1 #3: a subquery in a plain aggregate's argument is refused here, not
                // left to the Substrait producer.
                if params.filter.as_ref().is_some_and(|e| reads(e, &input, schema))
                    || params.order_by.iter().any(|o| reads(&o.expr, &input, schema))
                    || params.args.iter().any(has_subquery)
                {
                    return Err(FLOAT_SELECTION);
                }
            }
            None => return Err(FLOAT_SELECTION),
        }
    }
    Ok(())
}

/// Whether `expr` holds a subquery.
fn has_subquery(expr: &Expr) -> bool {
    let mut found = false;
    let _ = expr.apply(|e| {
        found = matches!(e, Expr::ScalarSubquery(_) | Expr::Exists(_) | Expr::InSubquery(_));
        Ok(if found { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
    });
    found
}

/// Whether `expr` over a node with `schema` and input taint `input` reads a tainted value. A
/// column that does not resolve in `schema` counts as tainted when any input column is; a
/// subquery counts as tainted when its own outputs are or when any input column is (its outer
/// references are not traced).
fn reads(expr: &Expr, input: &[bool], schema: &DFSchema) -> bool {
    let any = input.iter().any(|t| *t);
    if expr.column_refs().into_iter().any(|c| match schema.index_of_column(c) {
        Ok(i) => input.get(i).copied().unwrap_or(any),
        Err(_) => any,
    }) {
        return true;
    }
    let mut subquery = false;
    let _ = expr.apply(|e| {
        let plan = match e {
            Expr::ScalarSubquery(s) => Some(&s.subquery),
            Expr::Exists(e) => Some(&e.subquery.subquery),
            Expr::InSubquery(i) => Some(&i.subquery.subquery),
            _ => None,
        };
        if let Some(plan) = plan {
            if any || taint(plan).map_or(true, |t| t.iter().any(|t| *t)) {
                subquery = true;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    subquery
}

/// Whether an aggregate or window function's result is a floating-point or decimal (FLOAT64 in
/// GQE) value that depends on the accumulation order. GQE accumulates chunks concurrently, so two
/// reads of the same input can produce different values, and branches that select rows, group or
/// join on them would disagree. An expression that is no aggregate or window function counts as
/// such a value.
fn floating_result(expr: &Expr, data_type: &DataType) -> bool {
    let name = match expr.clone().unalias() {
        Expr::AggregateFunction(f) => f.func.name().to_string(),
        Expr::WindowFunction(f) => f.fun.name().to_string(),
        _ => return true,
    };
    is_floating(data_type) && !ORDER_INDEPENDENT.contains(&name.as_str())
}

/// The taint of every output column of `plan`, or the refusal when a tainted value selects rows
/// or forms keys inside it ([`float_selection`]).
fn taint(plan: &LogicalPlan) -> std::result::Result<Vec<bool>, &'static str> {
    let refuse = |b: bool| if b { Err(FLOAT_SELECTION) } else { Ok(()) };
    let width = plan.schema().fields().len();
    Ok(match plan {
        LogicalPlan::TableScan(_) | LogicalPlan::Values(_) | LogicalPlan::EmptyRelation(_) => {
            vec![false; width]
        }
        LogicalPlan::Projection(p) => {
            let input = taint(&p.input)?;
            let schema = p.input.schema();
            p.expr.iter().map(|e| reads(e, &input, schema)).collect()
        }
        LogicalPlan::Filter(f) => {
            let input = taint(&f.input)?;
            refuse(reads(&f.predicate, &input, f.input.schema()))?;
            input
        }
        LogicalPlan::Sort(s) => {
            let input = taint(&s.input)?;
            refuse(s.expr.iter().any(|o| reads(&o.expr, &input, s.input.schema())))?;
            input
        }
        LogicalPlan::Limit(l) => taint(&l.input)?,
        LogicalPlan::SubqueryAlias(a) => taint(&a.input)?,
        LogicalPlan::Distinct(datafusion::logical_expr::Distinct::All(input)) => {
            let input = taint(input)?;
            refuse(input.iter().any(|t| *t))?;
            input
        }
        LogicalPlan::Union(u) => {
            let mut out = vec![false; width];
            for input in &u.inputs {
                let t = taint(input)?;
                if t.len() != width {
                    refuse(t.iter().any(|t| *t))?;
                    out = vec![true; width];
                    continue;
                }
                out.iter_mut().zip(t).for_each(|(o, t)| *o |= t);
            }
            out
        }
        LogicalPlan::Join(j) => {
            let (left, right) = (taint(&j.left)?, taint(&j.right)?);
            for (l, r) in &j.on {
                refuse(reads(l, &left, j.left.schema()) || reads(r, &right, j.right.schema()))?;
            }
            let both: Vec<bool> = left.iter().chain(right.iter()).copied().collect();
            let joined = DFSchema::join(j.left.schema(), j.right.schema());
            if let Some(filter) = &j.filter {
                match &joined {
                    Ok(schema) => refuse(reads(filter, &both, schema))?,
                    Err(_) => refuse(both.iter().any(|t| *t))?,
                }
            }
            // The output columns by name in the join's schema (left and right, or one side for
            // semi and anti joins, or one side and a mark column).
            let any = both.iter().any(|t| *t);
            plan.schema()
                .columns()
                .iter()
                .map(|c| match &joined {
                    Ok(schema) => match schema.index_of_column(c) {
                        Ok(i) => both[i],
                        // The mark column: whether a row matched, decided by the (checked) keys.
                        Err(_) => any,
                    },
                    Err(_) => any,
                })
                .collect()
        }
        LogicalPlan::Aggregate(a) => {
            let input = taint(&a.input)?;
            let schema = a.input.schema();
            refuse(a.group_expr.iter().any(|e| reads(e, &input, schema)))?;
            let first = width - a.aggr_expr.len();
            let mut out = vec![false; width];
            for (i, expr) in a.aggr_expr.iter().enumerate() {
                let Some(f) = aggregate_function(expr) else {
                    out[first + i] = true;
                    continue;
                };
                let params = &f.params;
                refuse(
                    params.filter.as_ref().is_some_and(|e| reads(e, &input, schema))
                        || params.order_by.iter().any(|o| reads(&o.expr, &input, schema)),
                )?;
                // Codex F24 r1 #1: COUNT inherits its argument's taint too (the argument's NULLs
                // can depend on a floating value); only COUNT(*) and untainted arguments are clean.
                let argument = params.args.iter().any(|e| reads(e, &input, schema));
                out[first + i] =
                    argument || floating_result(expr, a.schema.field(first + i).data_type());
            }
            out
        }
        LogicalPlan::Window(w) => {
            let input = taint(&w.input)?;
            let schema = w.input.schema();
            let mut out = input.clone();
            for (i, expr) in w.window_expr.iter().enumerate() {
                let Expr::WindowFunction(f) = expr.clone().unalias() else {
                    out.push(true);
                    continue;
                };
                let params = &f.params;
                refuse(
                    params.partition_by.iter().any(|e| reads(e, &input, schema))
                        || params.order_by.iter().any(|o| reads(&o.expr, &input, schema))
                        || params.filter.as_ref().is_some_and(|e| reads(e, &input, schema)),
                )?;
                let argument = params.args.iter().any(|e| reads(e, &input, schema));
                out.push(
                    argument || floating_result(expr, w.schema.field(input.len() + i).data_type()),
                );
            }
            out
        }
        // Fail-closed: any other node refuses a tainted input and has untainted outputs only
        // when none of its inputs is tainted.
        other => {
            for input in other.inputs() {
                refuse(taint(input)?.iter().any(|t| *t))?;
            }
            let mut subquery = false;
            other.apply_subqueries(|s| {
                subquery |= taint(s).map_or(true, |t| t.iter().any(|t| *t));
                Ok(TreeNodeRecursion::Continue)
            })
            .map_err(|_| FLOAT_SELECTION)?;
            refuse(subquery)?;
            vec![false; width]
        }
    })
}

/// Rejects an aggregate whose input the branches could read differently.
fn check_repeatable(aggregate: &Aggregate) -> Result<()> {
    match unrepeatable(aggregate, true)? {
        Some(Unrepeatable::Key) => {
            plan_err!("GQE does not support DISTINCT aggregates over volatile grouping keys")
        }
        Some(Unrepeatable::Argument) => {
            plan_err!("GQE does not support DISTINCT aggregates with volatile arguments")
        }
        Some(Unrepeatable::Input(what)) => plan_err!(
            "GQE does not support DISTINCT aggregates over an input with {what}: the rewrite reads \
             the input once per DISTINCT argument and could see different rows"
        ),
        None => Ok(()),
    }
}

/// Aggregates whose result does not depend on the order in which GQE accumulates the rows.
const ORDER_INDEPENDENT: [&str; 4] = ["min", "max", "count", "any_value"];

/// A floating-point or decimal type (FLOAT64 in GQE).
fn is_floating(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..)
            | DataType::Decimal256(..)
    )
}

/// Whether `plan` outputs a value column of a rewrite. Such columns exist from the aggregates of
/// the branches up to the final projection of the rewrite.
fn has_rewrite_values(plan: &LogicalPlan) -> bool {
    plan.schema().fields().iter().any(|f| f.name().starts_with("__gqe_distinct_a"))
}

/// The largest number of rewrites on one path from `plan` to a table scan, including subqueries.
fn rewrite_nesting(plan: &LogicalPlan) -> Result<usize> {
    let mut children: Vec<&LogicalPlan> = plan.inputs();
    let mut subqueries: Vec<LogicalPlan> = vec![];
    plan.apply_subqueries(|subquery| {
        subqueries.push(subquery.clone());
        Ok(TreeNodeRecursion::Jump)
    })?;
    children.extend(subqueries.iter());
    let marked = has_rewrite_values(plan);
    let mut nesting = usize::from(marked && children.is_empty());
    for child in children {
        let entered = usize::from(marked && !has_rewrite_values(child));
        nesting = nesting.max(rewrite_nesting(child)? + entered);
    }
    Ok(nesting)
}

fn column(name: &str) -> Expr {
    Expr::Column(Column::new_unqualified(name))
}

fn key_name(key: usize, branch: usize) -> String {
    format!("__gqe_distinct_g{key}_{branch}")
}

fn value_name(index: usize) -> String {
    format!("__gqe_distinct_a{index}")
}

/// Rewrites `aggregate` if it has DISTINCT aggregates. Returns `None` to leave it unchanged.
fn rewrite_aggregate(aggregate: &Aggregate) -> Result<Option<LogicalPlan>> {
    let functions: Vec<Option<&AggregateFunction>> =
        aggregate.aggr_expr.iter().map(aggregate_function).collect();
    let distinct: Vec<bool> = functions
        .iter()
        .map(|f| f.is_some_and(needs_distinct))
        .collect();
    if !distinct.iter().any(|d| *d) {
        return Ok(None);
    }
    if aggregate
        .group_expr
        .iter()
        .any(|g| matches!(g, Expr::GroupingSet(_)))
    {
        return plan_err!("GQE does not support DISTINCT aggregates with grouping sets");
    }
    for (function, _) in functions.iter().zip(&distinct).filter(|(_, d)| **d) {
        let function = function.expect("a distinct aggregate is an aggregate function");
        if !is_rewritable(function) {
            return plan_err!(
                "GQE does not support {}(DISTINCT ...) with this form: only COUNT, SUM and AVG \
                 with one argument and without FILTER or ORDER BY",
                function.func.name()
            );
        }
        check_distinct_domain(&function.params.args[0], &aggregate.input)?;
    }
    check_repeatable(aggregate)?;

    let num_keys = aggregate.group_expr.len();
    let input = aggregate.input.as_ref().clone();
    let keys = |branch: usize| -> Vec<Expr> {
        aggregate
            .group_expr
            .iter()
            .enumerate()
            .map(|(i, g)| g.clone().alias(key_name(i, branch)))
            .collect()
    };
    let key_columns = |branch: usize| -> Vec<Expr> {
        (0..num_keys).map(|i| column(&key_name(i, branch))).collect()
    };

    // Distinct aggregates by argument, in first-use order.
    let mut by_argument: Vec<(Expr, Vec<usize>)> = vec![];
    let mut argument_index: HashMap<Expr, usize> = HashMap::new();
    let mut plain: Vec<usize> = vec![];
    for (index, function) in functions.iter().enumerate() {
        if distinct[index] {
            let argument = function.unwrap().params.args[0].clone();
            let slot = *argument_index.entry(argument.clone()).or_insert_with(|| {
                by_argument.push((argument, vec![]));
                by_argument.len() - 1
            });
            by_argument[slot].1.push(index);
        } else {
            plain.push(index);
        }
    }

    let branch_count = by_argument.len() + usize::from(!plain.is_empty());
    if branch_count > MAX_BRANCHES {
        return plan_err!(
            "GQE does not support this DISTINCT aggregate: its rewrite would read the input \
             {branch_count} times (limit {MAX_BRANCHES})"
        );
    }
    let nesting = rewrite_nesting(&input)? + 1;
    if nesting > MAX_NESTING {
        return plan_err!(
            "GQE does not support this DISTINCT aggregate: it would nest {nesting} DISTINCT \
             rewrites (limit {MAX_NESTING})"
        );
    }

    let mut branches: Vec<LogicalPlan> = vec![];
    if !plain.is_empty() {
        let branch = branches.len();
        // DISTINCT does not change `MIN`, `MAX` and `ANY_VALUE`, so it is dropped here.
        let values = plain.iter().map(|&k| match functions[k] {
            Some(function) if function.params.distinct => {
                let mut function = function.clone();
                function.params.distinct = false;
                Expr::AggregateFunction(function).alias(value_name(k))
            }
            _ => aggregate.aggr_expr[k].clone().unalias().alias(value_name(k)),
        });
        branches.push(
            LogicalPlanBuilder::from(input.clone())
                .aggregate(keys(branch), values)?
                .build()?,
        );
    }
    for (argument, indices) in &by_argument {
        let branch = branches.len();
        let distinct_name = format!("__gqe_distinct_d{branch}");
        let mut deduplicated = keys(branch);
        deduplicated.push(argument.clone().alias(&distinct_name));
        let values = indices.iter().map(|&k| {
            let mut function = functions[k].unwrap().clone();
            function.params.args = vec![column(&distinct_name)];
            function.params.distinct = false;
            Expr::AggregateFunction(function).alias(value_name(k))
        });
        branches.push(
            LogicalPlanBuilder::from(input.clone())
                .aggregate(deduplicated, Vec::<Expr>::new())?
                .aggregate(key_columns(branch), values)?
                .build()?,
        );
    }

    // Without grouping keys every branch has one row and joins on a constant key.
    let constant_key = num_keys == 0;
    let join_keys = |branch: usize| -> Vec<Column> {
        if constant_key {
            vec![Column::new_unqualified(key_name(0, branch))]
        } else {
            (0..num_keys)
                .map(|i| Column::new_unqualified(key_name(i, branch)))
                .collect()
        }
    };
    let with_join_key = |plan: LogicalPlan, branch: usize| -> Result<LogicalPlan> {
        if !constant_key {
            return Ok(plan);
        }
        let mut exprs: Vec<Expr> = plan.schema().columns().into_iter().map(Expr::Column).collect();
        exprs.push(lit(0i64).alias(key_name(0, branch)));
        LogicalPlanBuilder::from(plan).project(exprs)?.build()
    };
    // Null-safe even for keys declared NOT NULL: a NULL key must find its group in every branch.
    let null_equality = NullEquality::NullEqualsNull;


    let mut branches = branches.into_iter().enumerate();
    let (_, first) = branches.next().expect("at least one distinct branch");
    let mut builder = LogicalPlanBuilder::from(with_join_key(first, 0)?);
    for (branch, plan) in branches {
        builder = builder.join_detailed(
            with_join_key(plan, branch)?,
            JoinType::Inner,
            (join_keys(0), join_keys(branch)),
            None,
            null_equality,
        )?;
    }

    // Restore the output names, qualifiers and order of the original aggregate.
    let mut output = Vec::with_capacity(aggregate.schema.fields().len());
    for i in 0..num_keys {
        let (qualifier, field) = aggregate.schema.qualified_field(i);
        output.push(column(&key_name(i, 0)).alias_qualified(qualifier.cloned(), field.name()));
    }
    for k in 0..aggregate.aggr_expr.len() {
        let (qualifier, field) = aggregate.schema.qualified_field(num_keys + k);
        output.push(column(&value_name(k)).alias_qualified(qualifier.cloned(), field.name()));
    }
    Ok(Some(builder.project(output)?.build()?))
}

impl OptimizerRule for RewriteDistinctAggregates {
    fn name(&self) -> &str {
        "gqe_rewrite_distinct_aggregates"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(aggregate) = &plan else {
            return Ok(Transformed::no(plan));
        };
        match rewrite_aggregate(aggregate)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Decimal128Array, Int32Array, Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::arrow::util::display::array_value_to_string;
    use datafusion::datasource::MemTable;
    use datafusion::prelude::SessionContext;
    use datafusion_substrait::logical_plan::producer::to_substrait_plan;

    use crate::functions::register_gqe_functions;

    /// Composite keys `(k1, k2)` with every NULL combination, duplicate and NULL values of `x` and
    /// `y`, a group whose `x` and `y` are all NULL (`(2, 'b')`), and BIGINT values `big` that
    /// differ but are equal as DOUBLE.
    fn table() -> MemTable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int32, true),
            Field::new("k2", DataType::Utf8, true),
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Utf8, true),
            Field::new("v", DataType::Int64, false),
            Field::new("big", DataType::Int64, true),
            Field::new("d", DataType::Decimal128(7, 2), true),
        ]));
        let k1 = vec![Some(1), Some(1), Some(1), None, None, Some(1), None, None, None, Some(2)];
        let (a, b, p, q, r, s) = (Some("a"), Some("b"), Some("p"), Some("q"), Some("r"), Some("s"));
        let k2 = vec![a, a, a, a, a, None, None, None, None, b];
        let x = [10, 10, -1, 20, 20, 30, -1, 40, 40, -1].map(|x| (x >= 0).then_some(x)).to_vec();
        let y = vec![p, q, p, p, None, r, None, s, s, None];
        let v: Vec<i64> = (1..=10).collect();
        let big = vec![
            Some(9007199254740993),
            Some(9007199254740992),
            None,
            Some(1),
            Some(1),
            Some(2),
            None,
            Some(3),
            Some(4),
            None,
        ];
        let d = [110, 110, 225, -1, 225, 300, -1, 110, 450, -1].map(|d| (d >= 0).then_some(d));
        let d = Decimal128Array::from(d.to_vec()).with_precision_and_scale(7, 2).unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(k1)),
                Arc::new(StringArray::from(k2)),
                Arc::new(Int32Array::from(x)),
                Arc::new(StringArray::from(y)),
                Arc::new(Int64Array::from(v)),
                Arc::new(Int64Array::from(big)),
                Arc::new(d),
            ],
        )
        .unwrap();
        // Two partitions, so DataFusion also merges partial aggregates.
        MemTable::try_new(schema, vec![vec![batch.slice(0, 4)], vec![batch.slice(4, 6)]]).unwrap()
    }

    fn context(with_rule: bool) -> SessionContext {
        let ctx = SessionContext::new();
        if with_rule {
            register_gqe_functions(&ctx);
        }
        ctx.register_table("t", Arc::new(table())).unwrap();
        ctx
    }

    /// The rows of `sql` in result order, with columns joined by `|` and NULL as `NULL`.
    async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let mut rows = vec![];
        for batch in &batches {
            for row in 0..batch.num_rows() {
                let values: Vec<String> = batch
                    .columns()
                    .iter()
                    .map(|c| {
                        if c.is_null(row) {
                            "NULL".to_string()
                        } else {
                            array_value_to_string(c, row).unwrap()
                        }
                    })
                    .collect();
                rows.push(values.join("|"));
            }
        }
        rows
    }

    /// The Debug form of the Substrait plan that `ctx` produces for `sql`.
    async fn substrait(ctx: &SessionContext, sql: &str) -> String {
        let plan = ctx.sql(sql).await.unwrap().into_optimized_plan().unwrap();
        format!("{:?}", to_substrait_plan(&plan, &ctx.state()).unwrap())
    }

    /// Plans and serializes `sql`.
    async fn ctx_plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<()> {
        let plan = ctx.sql(sql).await?.into_optimized_plan()?;
        to_substrait_plan(&plan, &ctx.state()).map(|_| ())
    }

    /// The error of planning and serializing `sql`, which must fail.
    async fn planning_error(ctx: &SessionContext, sql: &str) -> String {
        let result = async {
            let plan = ctx.sql(sql).await?.into_optimized_plan()?;
            to_substrait_plan(&plan, &ctx.state())
        }
        .await;
        match result {
            Ok(plan) => panic!("planned {sql}: {plan:?}"),
            Err(error) => error.to_string(),
        }
    }

    /// Queries with their results from DuckDB 1.5.6 over the same rows. Every ORDER BY is total.
    const ORACLE: [(&str, &[&str]); 10] = [
        (
            "SELECT k1, k2, count(DISTINCT x), count(DISTINCT y), sum(DISTINCT x), \
             avg(DISTINCT x), sum(v), count(*) FROM t GROUP BY k1, k2 \
             ORDER BY k1 NULLS LAST, k2 NULLS LAST",
            &[
                "1|a|1|2|10|10.0|6|3",
                "1|NULL|1|1|30|30.0|6|1",
                "2|b|0|0|NULL|NULL|10|1",
                "NULL|a|1|1|20|20.0|9|2",
                "NULL|NULL|1|1|40|40.0|24|3",
            ],
        ),
        (
            "SELECT count(DISTINCT x), sum(DISTINCT x), avg(DISTINCT x), count(DISTINCT y), \
             count(*), max(DISTINCT y) FROM t",
            &["4|100|25.0|4|10|s"],
        ),
        // Empty input without grouping keys returns one row.
        (
            "SELECT count(DISTINCT x), sum(DISTINCT x), avg(DISTINCT x), count(DISTINCT y), \
             count(*) FROM t WHERE v > 100",
            &["0|NULL|NULL|0|0"],
        ),
        // Empty input with grouping keys returns no row.
        (
            "SELECT k1, count(DISTINCT x), count(DISTINCT y) FROM t WHERE v > 100 GROUP BY k1",
            &[],
        ),
        // One distinct argument with an aggregate that single_distinct_to_groupby cannot split.
        (
            "SELECT k1, count(DISTINCT x), count(DISTINCT y), median(CAST(v AS DOUBLE)) FROM t \
             GROUP BY k1 ORDER BY k1 NULLS LAST",
            &["1|2|3|2.5", "2|0|0|10.0", "NULL|2|2|7.0"],
        ),
        // A parent that references the aggregate output.
        (
            "SELECT k2, count(DISTINCT x) AS n FROM t GROUP BY k2 \
             HAVING count(DISTINCT y) >= 1 AND sum(v) > 0 ORDER BY k2 NULLS LAST",
            &["a|2", "NULL|2"],
        ),
        // A computed grouping key.
        (
            "SELECT k1 + 1 AS p, count(DISTINCT x), count(DISTINCT y) FROM t GROUP BY k1 + 1 \
             ORDER BY p NULLS LAST",
            &["2|2|3", "3|0|0", "NULL|2|2"],
        ),
        // Two nested rewrites.
        (
            "SELECT count(DISTINCT a), count(DISTINCT b), sum(a) FROM (SELECT k1, \
             count(DISTINCT x) AS a, count(DISTINCT y) AS b FROM t GROUP BY k1)",
            &["2|3|4"],
        ),
        // DISTINCT over a stored DECIMAL column, which FLOAT64 holds exactly.
        (
            "SELECT k1, count(DISTINCT d), sum(DISTINCT d), count(*) FROM t GROUP BY k1 \
             ORDER BY k1 NULLS LAST",
            &["1|3|6.35|4", "2|0|NULL|1", "NULL|3|7.85|5"],
        ),
        // DISTINCT over BIGINT values that are equal as DOUBLE, without a cast.
        ("SELECT count(DISTINCT big), sum(DISTINCT big), count(DISTINCT x) FROM t", &[
            "6|18014398509481995|4",
        ]),
    ];

    #[test]
    fn rewritten_results_match_duckdb() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let (gqe, reference) = (context(true), context(false));
            for (sql, expected) in ORACLE {
                assert!(substrait(&reference, sql).await.contains("invocation: Distinct"), "{sql}");
                // prost prints the enumeration field `invocation` by variant name.
                let plan = substrait(&gqe, sql).await;
                assert!(plan.contains("invocation: All"), "{sql}");
                assert!(!plan.contains("invocation: Distinct"), "{sql}");
                assert_eq!(rows(&gqe, sql).await, expected, "{sql}");
            }
        });
    }

    /// The names of the functions that the Substrait plan of `sql` declares.
    async fn function_names(ctx: &SessionContext, sql: &str) -> Vec<String> {
        use substrait::proto::extensions::simple_extension_declaration::MappingType;
        let plan = ctx.sql(sql).await.unwrap().into_optimized_plan().unwrap();
        let plan = to_substrait_plan(&plan, &ctx.state()).unwrap();
        plan.extensions
            .iter()
            .filter_map(|e| match e.mapping_type.as_ref() {
                Some(MappingType::ExtensionFunction(f)) => Some(f.name.clone()),
                _ => None,
            })
            .collect()
    }

    /// Branches join null-safely even on keys that the schema declares NOT NULL, because a GQE
    /// server can declare NOT NULL for columns that hold NULLs (query_45).
    #[test]
    fn branches_join_null_safely_on_keys_declared_not_null() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
        ]));
        let ctx = SessionContext::new();
        register_gqe_functions(&ctx);
        ctx.register_table("n", Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()))
            .unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let names = runtime.block_on(function_names(
            &ctx,
            "SELECT k, count(DISTINCT x), count(DISTINCT y) FROM n GROUP BY k",
        ));
        assert!(names.contains(&"is_not_distinct_from".to_string()), "{names:?}");
        assert!(!names.contains(&"equal".to_string()), "{names:?}");
    }

    /// Without the GQE rules the producer serializes `SUM(DISTINCT x) OVER` exactly like
    /// `SUM(x) OVER`, which is why gqe-cli rejects it.
    #[test]
    fn producer_drops_window_distinct_without_the_gqe_rules() {
        let reference = context(false);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let distinct =
                substrait(&reference, "SELECT sum(DISTINCT x) OVER (PARTITION BY k1) AS s FROM t")
                    .await;
            let plain =
                substrait(&reference, "SELECT sum(x) OVER (PARTITION BY k1) AS s FROM t").await;
            assert_eq!(distinct, plain);
        });
    }

    /// Plans that GQE would execute differently fail before serialization, with these errors.
    const REJECTED: [(&str, &str); 62] = [
        // B1: DuckDB returns 'r', 's' and NULL here; `MIN` returns 'p', 'p' and NULL.
        (
            "SELECT k1, any_value(y ORDER BY v DESC) FROM t GROUP BY k1",
            "GQE does not support ANY_VALUE with ORDER BY",
        ),
        (
            "SELECT any_value(y) OVER (PARTITION BY k1) FROM t",
            "GQE does not support ANY_VALUE as a window function",
        ),
        // B2: DuckDB returns 40 and 60 per partition, the dropped DISTINCT 50 and 120.
        (
            "SELECT v, sum(DISTINCT x) OVER (PARTITION BY k1) FROM t",
            "GQE does not support DISTINCT in window function sum",
        ),
        (
            "SELECT count(DISTINCT y) OVER (PARTITION BY k1 ORDER BY v) FROM t",
            "GQE does not support DISTINCT in window function count",
        ),
        (
            "SELECT first_value(y) IGNORE NULLS OVER (PARTITION BY k1 ORDER BY v) FROM t",
            "GQE does not support first_value with IGNORE NULLS",
        ),
        // M1: DuckDB counts 6 distinct BIGINT values but 5 distinct DOUBLE values.
        (
            "SELECT avg(DISTINCT big) FROM t",
            "GQE does not support DISTINCT over a cast from Int64 to Float64",
        ),
        (
            "SELECT k1, avg(DISTINCT big), count(DISTINCT x) FROM t GROUP BY k1",
            "GQE does not support DISTINCT over a cast from Int64 to Float64",
        ),
        (
            "SELECT count(DISTINCT CAST(big AS DOUBLE)) FROM t",
            "GQE does not support DISTINCT over a cast from Int64 to Float64",
        ),
        (
            "SELECT count(DISTINCT CAST(big AS DECIMAL(19, 0))) FROM t",
            "GQE does not support DISTINCT over a cast from Int64 to Decimal128(19, 0)",
        ),
        // M1 through projections and computed expressions. DuckDB counts 2 DECIMAL values for
        // 9007199254740992 and 9007199254740993, FLOAT64 holds 1.
        (
            "SELECT count(DISTINCT e) FROM (SELECT CAST(big AS DECIMAL(19, 0)) AS e FROM t)",
            "GQE does not support DISTINCT over a cast from Int64 to Decimal128(19, 0)",
        ),
        (
            "SELECT count(DISTINCT CASE WHEN v > 0 THEN CAST(big AS DECIMAL(19, 0)) END) FROM t",
            "GQE does not support DISTINCT over a computed DECIMAL value",
        ),
        // DuckDB rounds 0.1 and 0.2 to DECIMAL(4, 0) zero and returns (5, 1); GQE keeps 0.1 and
        // 0.2 in FLOAT64. The explicit cast is rejected wherever it is.
        (
            "SELECT count(*), count(DISTINCT CAST(e AS DOUBLE)) FROM (SELECT \
             CAST(CAST(k1 AS DOUBLE) / 10 AS DECIMAL(4, 0)) AS e FROM t WHERE k1 IS NOT NULL)",
            "GQE does not support a cast from Float64 to Decimal128(4, 0)",
        ),
        // r4 B1: an explicit DOUBLE-to-DECIMAL(30, 15) cast. DuckDB 1.5.6 rounds 3e-16 to zero
        // and returns 0; FLOAT64 keeps 3e-16 > 0.
        (
            "SELECT count(*) FROM t WHERE CAST(CAST(v AS DOUBLE) / 1e16 AS DECIMAL(30, 15)) > 0",
            "GQE does not support a cast from Float64 to Decimal128(30, 15)",
        ),
        // r4 B1: the comparison coercion against a computed DECIMAL. DuckDB sums 1.10 + 4.50
        // exactly, GQE in FLOAT64.
        (
            "SELECT k1 FROM t GROUP BY k1 HAVING sum(d) > CAST(max(v) AS DOUBLE) / 10",
            "GQE does not support a cast from Float64 to Decimal128(",
        ),
        // r5: the near miss of `avg_comparisons_are_accepted`. The DOUBLE is an exact value,
        // not an AVG, and the SUM is computed in FLOAT64.
        (
            "WITH r AS (SELECT k1, k2, sum(d) AS total, max(v) AS m FROM t GROUP BY k1, k2) \
             SELECT k1, k2 FROM r WHERE total > CAST(m AS DOUBLE) / 10 ORDER BY k1, k2",
            "GQE does not support a cast from Float64 to Decimal128(",
        ),
        // r4 B2: DuckDB rounds the literal to 1.01; DataFusion folds it to 1.00.
        (
            "SELECT k1, any_value(CAST(1.005 AS DECIMAL(15, 2))) FROM t GROUP BY k1",
            "GQE does not support a cast from Float64 to Decimal128(15, 2)",
        ),
        // r4 B2: DataFusion folds the DOUBLE to DECIMAL 1.00, which excludes d = 1.00.
        (
            "SELECT count(*) FROM t WHERE d < 1.0000000000000002e0",
            "GQE does not support a cast from Float64 to Decimal128(",
        ),
        // r4 M1: DuckDB groups 9007199254740992 and 9007199254740993 apart, FLOAT64 together.
        (
            "SELECT CAST(big AS DECIMAL(19, 0)) AS g, count(DISTINCT v), count(*) FROM t \
             GROUP BY CAST(big AS DECIMAL(19, 0))",
            "GQE does not support a grouping key over a cast from Int64 to Decimal128(19, 0)",
        ),
        (
            "SELECT any_value(CAST(big AS DECIMAL(19, 0))) FROM t WHERE v = 1",
            "GQE does not support ANY_VALUE over a cast from Int64 to Decimal128(19, 0)",
        ),
        // r4 M1: DuckDB's TRY_CAST returns NULL for 10 and above; GQE keeps the value.
        (
            "SELECT count(TRY_CAST(x AS DECIMAL(1, 0))) FROM t",
            "GQE does not support a cast from Int32 to Decimal128(1, 0)",
        ),
        (
            "SELECT count(DISTINCT e) FROM (SELECT sum(d) AS e FROM t GROUP BY k1)",
            "GQE does not support DISTINCT over a computed DECIMAL value",
        ),
        // A cast that must round: DuckDB returns 0 for k1 = 1.
        (
            "SELECT any_value(CAST(CAST(k1 AS DOUBLE) / 10 AS DECIMAL(4, 0))) FROM t",
            "GQE does not support a cast from Float64 to Decimal128(4, 0)",
        ),
        (
            "SELECT CAST(d AS DECIMAL(7, 1)) FROM t",
            "GQE does not support a cast from Decimal128(7, 2) to Decimal128(7, 1)",
        ),
        // B2: a filtered window, which the producer drops like DISTINCT.
        (
            "SELECT sum(x) FILTER (WHERE v > 3) OVER (PARTITION BY k1) FROM t",
            "GQE does not support FILTER in window function sum",
        ),
        // An ordering that GQE ignores. DuckDB 1.5.6 sums 1e16, -1e16 and 1.0 to 1.0 in one order
        // and to 0.0 in another.
        (
            "SELECT k1, sum(CAST(v AS DOUBLE) ORDER BY big) FROM t GROUP BY k1",
            "GQE does not support sum with ORDER BY",
        ),
        // M2: the branches could read different rows.
        (
            "SELECT count(*), count(DISTINCT k) FROM (SELECT k1 AS k, sum(CAST(v AS DOUBLE)) AS s \
             FROM t GROUP BY k1) GROUP BY s",
            "GQE does not support DISTINCT aggregates over an input with a floating-point \
             aggregate",
        ),
        (
            "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT * FROM t LIMIT 5)",
            "GQE does not support DISTINCT aggregates over an input with a LIMIT",
        ),
        (
            "SELECT count(DISTINCT x), count(DISTINCT y) FROM t WHERE random() < 0.5",
            "GQE does not support DISTINCT aggregates over an input with a volatile expression",
        ),
        // M3: 9 branches, and 3 nested rewrites.
        (
            "SELECT count(DISTINCT x), count(DISTINCT y), count(DISTINCT v), count(DISTINCT big), \
             count(DISTINCT k1), count(DISTINCT k2), count(DISTINCT x + 1), \
             count(DISTINCT v + 1), count(DISTINCT big + 1) FROM t",
            "its rewrite would read the input 9 times (limit 8)",
        ),
        (
            "SELECT count(DISTINCT c), count(DISTINCT d) FROM (SELECT count(DISTINCT a) AS c, \
             count(DISTINCT b) AS d FROM (SELECT k1, count(DISTINCT x) AS a, \
             count(DISTINCT y) AS b FROM t GROUP BY k1))",
            "it would nest 3 DISTINCT rewrites (limit 2)",
        ),
        // Forms without an exact rewrite.
        (
            "SELECT count(DISTINCT x) FILTER (WHERE v > 1), count(DISTINCT y) FROM t",
            "GQE does not support count(DISTINCT ...) with this form",
        ),
        // F12: DISTINCT aggregates with grouping sets are rewritten per grouping set after
        // `ExpandGroupingSets` (tests/grouping_sets.rs); they are no longer refused here.
        (
            "SELECT k1, string_agg(DISTINCT y, ','), count(DISTINCT x) FROM t GROUP BY k1",
            "GQE does not support string_agg(DISTINCT ...) with this form",
        ),
        // r5 B1: DuckDB 1.5.6 types the CASE DECIMAL(3,1) and returns no row for d = 0.25, 0.25
        // and v = 3, 3, where DataFusion compares with FLOAT64 0.49999999999999994.
        (
            "SELECT count(*) FROM t HAVING sum(d) > \
             CASE WHEN avg(v) > 0 THEN 0.7 - 0.2 ELSE 0.6 END",
            "GQE does not support a cast from Float64",
        ),
        // r5: DuckDB computes `v * 0.5` in DECIMAL. Its coercion is indistinguishable from an
        // explicit `CAST(v AS DOUBLE) * 0.5`, which is therefore rejected too.
        ("SELECT count(*) FROM t WHERE d > v * 0.5", "GQE does not support a cast from Float64"),
        (
            "SELECT count(*) FROM t WHERE d > CAST(v AS DOUBLE) * 0.5",
            "GQE does not support a cast from Float64",
        ),
        // r5 B2: DuckDB 1.5.6 counts d = 0.25 here; DataFusion folds the bound to DECIMAL 0.25.
        (
            "SELECT count(*) FROM t WHERE d < 0.25 + 1e-16",
            "GQE does not support a cast from Float64",
        ),
        // r5 B2: DuckDB 1.5.6 returns 9007199254740993, DataFusion's literal is 9007199254740992.
        (
            "SELECT k1, any_value(CAST(9007199254740993.0 AS DECIMAL(19, 0))) FROM t GROUP BY k1",
            "GQE does not support a cast from Float64",
        ),
        // r5: grouping sets emit an internal grouping id, which the AVG tracer does not map. This
        // panicked in r5.
        // F13 r8: a HAVING over ROLLUP is refused first; the AVG tracer over the grouping id is
        // still reached by the comparison in SELECT.
        (
            "SELECT k1, sum(d) FROM t GROUP BY ROLLUP(k1) HAVING sum(d) > avg(v) / 10",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        (
            "SELECT k1, sum(d) > avg(v) / 10 AS b FROM t GROUP BY ROLLUP(k1)",
            "GQE does not support a cast from Float64",
        ),
        // r5 M1: DuckDB 1.5.6 returns two groups for x = 9007199254740992, 9007199254740993 with
        // distinct k, where FLOAT64 merges them.
        (
            "SELECT val, count(*) FROM (SELECT k1, min(CAST(CAST(big AS DECIMAL(19, 0)) AS \
             BIGINT)) AS val FROM t GROUP BY k1) GROUP BY val",
            "GQE does not support",
        ),
        // r5: an AVG of DECIMALs against a constant computed in FLOAT64.
        (
            "SELECT k1 FROM t GROUP BY k1 HAVING avg(d) * 2 > 0.1 + 0.2",
            "GQE does not support a cast from Float64",
        ),
        // r6: DuckDB 1.5.6 returns 99999999999999900; DataFusion's DOUBLE literal is
        // 99999999999999904, which has 15 significant digits in its shortest form.
        (
            "SELECT k1, any_value(CAST(CAST(99999999999999900.0 AS DECIMAL(17, 0)) AS BIGINT)) \
             FROM t GROUP BY k1",
            "GQE does not support a cast from Float64 to Decimal128(17, 0)",
        ),
        // r6: DuckDB 1.5.6 returns no row for d = 0.25, 0.25 and v = 1, 1 (the CASE is DECIMAL);
        // the explicit DOUBLE cast does not make it an accepted shape.
        (
            "SELECT k1, any_value(v) FROM t GROUP BY k1 HAVING sum(d) > \
             avg(v) * CAST(CASE WHEN avg(v) > 0 THEN 0.7 - 0.2 ELSE 0.6 END AS DOUBLE)",
            "GQE does not support a cast from Float64",
        ),
        // r6: DuckDB 1.5.6 returns 1 for d = 0.25; DataFusion folds the projected constant.
        (
            "SELECT any_value(v) FROM (SELECT d, v, CAST(0.25 + 1e-16 AS DOUBLE) AS a FROM t) \
             AS u WHERE d < a",
            "GQE does not support a cast from Float64",
        ),
        // r6: a projected constant in a comparison without a DECIMAL coercion.
        (
            "SELECT count(*) FROM (SELECT v, 0.1 + 0.2 AS a FROM t) AS u \
             WHERE CAST(v AS DOUBLE) / 10 > a",
            "GQE does not support a comparison with the constant",
        ),
        // r6: only the AVG shapes are accepted against a DECIMAL, not other DOUBLEs.
        (
            "SELECT count(*) FROM t WHERE d > CAST(v AS DOUBLE) * CAST(0.5 AS DOUBLE)",
            "GQE does not support a cast from Float64",
        ),
        (
            "SELECT count(*) FROM t WHERE d > (SELECT max(CAST(v AS DOUBLE)) / 10 FROM t)",
            "GQE does not support a cast from Float64",
        ),
        (
            "SELECT count(*) FROM t WHERE d BETWEEN CAST(v AS DOUBLE) AND CAST(v AS DOUBLE) * 2",
            "GQE does not support a cast from Float64",
        ),
        (
            "SELECT k1 FROM t GROUP BY k1 HAVING sum(d) > avg(v) / 10",
            "GQE does not support a cast from Float64",
        ),
        (
            "SELECT k1 FROM t GROUP BY k1 HAVING sum(d) * 2 > avg(v) * 1.2",
            "GQE does not support a cast from Float64",
        ),
        // r7: a BETWEEN with AVG is accepted only if both bounds are accepted shapes. DuckDB 1.5.6
        // keeps the group of big = 9007199254740992, 9007199254740993 (the upper bound is 1).
        (
            "SELECT k1 FROM t GROUP BY k1 HAVING avg(x) BETWEEN sum(d) AND \
             CAST(max(big) AS DECIMAL(19, 0)) - CAST(min(big) AS DECIMAL(19, 0))",
            "GQE does not support a cast from Float64",
        ),
        // r7: AVG(CAST(v AS DOUBLE)) of BIGINTs rounds each value first; DuckDB's AVG(v) of
        // 9007199254740993 and -9007199254740992 is 0.5, the FLOAT64 one 0.
        (
            "SELECT k1 FROM t GROUP BY k1 HAVING sum(d) > avg(v)",
            "GQE does not support a cast from Float64",
        ),
        // r7: DataFusion maps FLOAT(53), a DOUBLE in DuckDB, to FLOAT32 (DuckDB 1.5.6 returns 1).
        (
            "SELECT count(*) FROM t WHERE CAST(v AS DOUBLE) = \
             CAST(16777217 AS FLOAT(53)) - CAST(16777216 AS FLOAT(53))",
            "GQE does not support a comparison with the constant",
        ),
        // r7: IN list items are comparison operands (DuckDB 1.5.6 counts v = 1).
        (
            "SELECT count(*) FROM t WHERE CAST(v AS DOUBLE) / 2 IN (CAST(0.7 - 0.2 AS DOUBLE))",
            "GQE does not support a comparison with the constant",
        ),
        // r7: a constant grouping key and a constant UNION input are constants.
        (
            "SELECT count(*) FROM (SELECT v, CAST(0.7 - 0.2 AS DOUBLE) AS a FROM t \
             GROUP BY v, CAST(0.7 - 0.2 AS DOUBLE)) AS u WHERE CAST(v AS DOUBLE) / 2 > a",
            "GQE does not support a comparison with the constant",
        ),
        (
            "SELECT count(*) FROM (SELECT CAST(0.7 - 0.2 AS DOUBLE) AS a FROM t \
             UNION ALL SELECT CAST(x AS DOUBLE) FROM t) AS u WHERE a > CAST(0.4 AS DOUBLE)",
            "GQE does not support a comparison with the constant",
        ),
        // r7: DuckDB 1.5.6 rounds 1.5 to 2; DataFusion and GQE truncate to 1.
        (
            "SELECT k1, any_value(CAST(CAST(1.5 AS DECIMAL(15, 2)) AS BIGINT)) FROM t GROUP BY k1",
            "GQE does not support a cast from Decimal128(15, 2) to Int64",
        ),
        (
            "SELECT CAST(d AS INT) FROM t",
            "GQE does not support a cast from Decimal128(7, 2) to Int32",
        ),
        (
            "SELECT CAST(1.5 AS BIGINT)",
            "GQE does not support a cast from Float64 to Int64",
        ),
        // r8: DuckDB 1.5.6 returns no row for v = 1 (the quotient is 1.0000000000000002).
        (
            "SELECT v FROM t WHERE CAST(v AS DOUBLE) = \
             CAST(1e-23 AS DOUBLE) / CAST(1e-23 AS DOUBLE)",
            "GQE does not support a comparison with the constant",
        ),
        // r8: DataFusion maps FLOAT(53), a DOUBLE in DuckDB, to FLOAT32 (16777217 -> 16777216).
        (
            "SELECT v FROM t WHERE CAST(v AS DOUBLE) = CAST(16777217 AS FLOAT(53))",
            "GQE does not support a comparison with the constant",
        ),
        // r8: DuckDB 1.5.6 returns no row for an empty input; DataFusion drops the constant key and
        // returns one row with count 0.
        (
            "SELECT count(v) FROM t WHERE k1 = 42 GROUP BY 1 + 1",
            "GQE does not support grouping by constants only",
        ),
    ];

    /// F24 (Prod-DS query_92, query_69): DISTINCT aggregates over an input whose floating-point
    /// or DECIMAL aggregate only a plain aggregate of the rewrite reads. Every branch then reads
    /// the same rows and keys, and the float value is computed once, in the plain branch. The
    /// DOUBLE sums add integers, so every order gives DuckDB 1.5.6's value over the same rows.
    #[test]
    fn distinct_next_to_float_aggregates_matches_duckdb() {
        let cases: [(&str, &[&str]); 4] = [
            // query_92: the float sum reaches only sum(s).
            (
                "SELECT k2, sum(s), count(DISTINCT x), count(DISTINCT y) FROM (SELECT k2, x, y, \
                 sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY k2, x, y) GROUP BY k2 \
                 ORDER BY k2 NULLS LAST",
                &["a|15.0|2|2", "b|10.0|0|0", "NULL|30.0|2|2"],
            ),
            // query_69: float sums in every UNION ALL input, one DISTINCT argument and an
            // aggregate that single_distinct_to_groupby cannot split.
            (
                "SELECT k1, sum(s), count(DISTINCT y), median(CAST(n AS DOUBLE)) FROM (SELECT k1, \
                 y, sum(CAST(v AS DOUBLE)) AS s, count(*) AS n FROM t GROUP BY k1, y UNION ALL \
                 SELECT k1, k2, sum(CAST(x AS DOUBLE)), count(x) FROM t GROUP BY k1, k2) \
                 GROUP BY k1 ORDER BY k1 NULLS LAST",
                &["1|62.0|4|1.0", "2|10.0|1|0.5", "NULL|153.0|3|2.0"],
            ),
            // A DECIMAL sum (FLOAT64 in GQE), without grouping keys.
            (
                "SELECT count(DISTINCT x), count(DISTINCT y), sum(s) FROM (SELECT x, y, sum(d) AS \
                 s FROM t GROUP BY x, y)",
                &["4|4|15.30"],
            ),
            // Codex F24 r1 #1 control: COUNT(*) next to the float sum is untainted and may form
            // the rewrite's keys.
            (
                "SELECT n, sum(s), count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, \
                 count(*) AS n, sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY x, y) GROUP BY n \
                 ORDER BY n",
                &["1|21.0|3|3", "2|34.0|1|1"],
            ),
        ];
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let (gqe, reference) = (context(true), context(false));
            for (sql, expected) in cases {
                assert!(substrait(&reference, sql).await.contains("invocation: Distinct"), "{sql}");
                let plan = substrait(&gqe, sql).await;
                assert!(!plan.contains("invocation: Distinct"), "{sql}");
                assert_eq!(rows(&gqe, sql).await, expected, "{sql}");
            }
        });
    }

    /// F24: a floating-point aggregate that selects rows or forms keys below a rewritten DISTINCT
    /// aggregate keeps the refusal: two reads could round it differently and select different
    /// rows. Nodes and expressions that the taint walk does not know taint every column
    /// (fail-closed).
    #[test]
    fn float_selections_below_distinct_are_rejected() {
        const FLOAT: &str = "GQE does not support DISTINCT aggregates over an input with a \
                             floating-point aggregate";
        const DOMAIN: &str = "GQE does not support DISTINCT over";
        let cases = [
            // A WHERE on the float sum.
            (
                "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, sum(CAST(v AS \
                 DOUBLE)) AS s FROM t GROUP BY x, y) WHERE s > 3",
                FLOAT,
            ),
            // A HAVING below the DISTINCT aggregate.
            (
                "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y FROM t GROUP BY x, \
                 y HAVING sum(CAST(v AS DOUBLE)) > 3)",
                FLOAT,
            ),
            // A join on the float sum.
            (
                "SELECT count(DISTINCT q.x), count(DISTINCT t.y) FROM (SELECT x, sum(CAST(v AS \
                 DOUBLE)) AS s FROM t GROUP BY x) q JOIN t ON CAST(t.v AS DOUBLE) = q.s",
                FLOAT,
            ),
            // The float sum as the rewrite's own grouping key.
            (
                "SELECT s, count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, sum(CAST(v AS \
                 DOUBLE)) AS s FROM t GROUP BY x, y) GROUP BY s",
                FLOAT,
            ),
            // A window ordered by the float sum, and its integer result as a filter.
            (
                "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, rank() OVER \
                 (ORDER BY s) AS r FROM (SELECT x, y, sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY \
                 x, y)) WHERE r < 3",
                FLOAT,
            ),
            // A window partitioned by the float sum.
            (
                "SELECT count(DISTINCT x), count(DISTINCT y), sum(c) FROM (SELECT x, y, count(*) \
                 OVER (PARTITION BY s) AS c FROM (SELECT x, y, sum(CAST(v AS DOUBLE)) AS s FROM t \
                 GROUP BY x, y))",
                FLOAT,
            ),
            // A correlated subquery on the float sum (decorrelated into a join).
            (
                "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, sum(CAST(v AS \
                 DOUBLE)) AS s FROM t GROUP BY x, y) q WHERE EXISTS (SELECT 1 FROM t u WHERE \
                 CAST(u.v AS DOUBLE) = q.s)",
                FLOAT,
            ),
            // An integer computed from the float sum as a grouping key (and, refused earlier by
            // the domain check, as a DISTINCT argument).
            (
                "SELECT c, count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, CASE WHEN s > 3 \
                 THEN 1 ELSE 0 END AS c FROM (SELECT x, y, sum(CAST(v AS DOUBLE)) AS s FROM t \
                 GROUP BY x, y)) GROUP BY c",
                FLOAT,
            ),
            (
                "SELECT count(DISTINCT x), count(DISTINCT c) FROM (SELECT x, y, CASE WHEN s > 3 \
                 THEN 1 ELSE 0 END AS c FROM (SELECT x, y, sum(CAST(v AS DOUBLE)) AS s FROM t \
                 GROUP BY x, y))",
                DOMAIN,
            ),
            // A DECIMAL sum in a WHERE (FLOAT64 in GQE).
            (
                "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, sum(d) AS s FROM t \
                 GROUP BY x, y) WHERE s > 2",
                FLOAT,
            ),
            // Fail-closed: a node that the taint walk does not know (UNNEST) above the float sum,
            // on a join side that the DISTINCT arguments do not read.
            (
                "SELECT count(DISTINCT t.x), count(DISTINCT t.y) FROM t JOIN (SELECT k1, \
                 unnest([s]) AS u FROM (SELECT k1, sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY \
                 k1)) q ON q.k1 = t.k1",
                FLOAT,
            ),
            // Codex F24 r1 #1: a COUNT whose argument's NULLs depend on the float sum is tainted,
            // grouped and windowed, so it must not form keys.
            (
                "SELECT n, count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, count(CASE \
                 WHEN s > 3 THEN 1 END) AS n FROM (SELECT x, y, sum(CAST(v AS DOUBLE)) AS s FROM \
                 t GROUP BY x, y) GROUP BY x, y) GROUP BY n",
                FLOAT,
            ),
            (
                "SELECT n, count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, count(CASE \
                 WHEN s > 3 THEN 1 END) OVER (PARTITION BY x) AS n FROM (SELECT x, y, \
                 sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY x, y)) GROUP BY n",
                FLOAT,
            ),
            // Codex F24 r1 #3: a subquery inside a plain aggregate's argument is refused by the
            // guard itself, not later by the Substrait producer.
            (
                "SELECT sum(CASE WHEN EXISTS (SELECT 1 FROM t u WHERE CAST(u.v AS DOUBLE) = q.s) \
                 THEN 1 ELSE 0 END), count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, \
                 sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY x, y) q",
                FLOAT,
            ),
            // The same node on the DISTINCT argument's path: the domain check refuses it first.
            (
                "SELECT count(DISTINCT x), count(DISTINCT y) FROM (SELECT x, y, unnest([s]) AS u \
                 FROM (SELECT x, y, sum(CAST(v AS DOUBLE)) AS s FROM t GROUP BY x, y))",
                "GQE does not support DISTINCT over an untraceable Unnest",
            ),
        ];
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let mut failures = vec![];
            for (sql, message) in cases {
                let result = async {
                    let plan = gqe.sql(sql).await?.into_optimized_plan()?;
                    to_substrait_plan(&plan, &gqe.state())
                }
                .await;
                match result {
                    Ok(_) => failures.push(format!("planned: {sql}")),
                    Err(e) if !e.to_string().contains(message) => {
                        failures.push(format!("{sql}\nfails with: {e}\nexpected: {message}"))
                    }
                    Err(_) => {}
                }
            }
            assert!(failures.is_empty(), "{}", failures.join("\n\n"));
        });
    }

    /// r6: DOUBLE constants that DuckDB computes in DOUBLE too, the shape of Prod-DS query_14,
    /// are planned when compared without a DECIMAL coercion.
    #[test]
    fn double_constants_are_accepted() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let sql = "SELECT count(*) FROM t WHERE CAST(x AS DOUBLE) / CAST(v AS DOUBLE) \
                       BETWEEN CAST(4.0 AS DOUBLE) / CAST(1.0 AS DOUBLE) \
                       AND CAST(9.0 AS DOUBLE) / CAST(2.0 AS DOUBLE)";
            // DuckDB 1.5.6 returns 2 (x / v = 4.0 and 4.44...).
            assert_eq!(rows(&gqe, sql).await, ["2"]);
        });
    }

    /// Casts to DECIMAL that need no rounding and cannot overflow are planned.
    #[test]
    fn exact_decimal_casts_are_accepted() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            for sql in [
                "SELECT k1, any_value(CAST(1.5 AS DECIMAL(15, 2))) FROM t GROUP BY k1",
                "SELECT count(*) FROM t WHERE d < 1.25",
                "SELECT CAST(x AS DECIMAL(12, 2)), CAST(d AS DECIMAL(9, 3)) FROM t",
                "SELECT k1, sum(d) FROM t GROUP BY k1 HAVING sum(d) > 2",
            ] {
                if let Err(e) = async { ctx_plan(&gqe, sql).await }.await {
                    panic!("{sql}: {e}");
                }
            }
        });
    }

    /// r5: DECIMAL values compared with a DOUBLE computed from an AVG, the shapes of Prod-DS
    /// query_37 and query_75 (a SUM against a correlated `avg(...) * 1.2`), query_44 (a column
    /// against a correlated `1.3 * avg(...)`) and query_71 (a SUM against `0.1 * ave`). DuckDB
    /// 1.5.6 types the AVG side DOUBLE and compares `CAST(sum AS DOUBLE)` with it, as GQE does in
    /// FLOAT64. The results are DuckDB 1.5.6's over the same rows.
    #[test]
    fn avg_comparisons_are_accepted() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let cases: [(&str, &[&str]); 3] = [
                (
                    "WITH r AS (SELECT k1, k2, sum(d) AS total FROM t GROUP BY k1, k2) \
                     SELECT k1, k2, total FROM r AS r1 WHERE total > \
                     (SELECT avg(total) * 1.1 FROM r AS r2 WHERE r1.k1 = r2.k1) ORDER BY k1, k2",
                    &["1|a|4.45"],
                ),
                (
                    "SELECT count(*) FROM t WHERE d > \
                     (SELECT 1.3 * avg(d) FROM t AS u WHERE u.k1 = t.k1)",
                    &["1"],
                ),
                (
                    "SELECT sc.k1, sc.k2, sc.revenue FROM (SELECT k1, avg(revenue) AS ave FROM \
                     (SELECT k1, k2, sum(d) AS revenue FROM t GROUP BY k1, k2) GROUP BY k1) AS sb, \
                     (SELECT k1, k2, sum(d) AS revenue FROM t GROUP BY k1, k2) AS sc \
                     WHERE sb.k1 = sc.k1 AND sc.revenue <= 0.9 * sb.ave ORDER BY sc.k1, sc.k2",
                    &["1|NULL|3.00"],
                ),
            ];
            for (sql, expected) in cases {
                assert!(substrait(&gqe, sql).await.contains("Decimal"), "{sql}");
                assert_eq!(rows(&gqe, sql).await, expected, "{sql}");
            }
        });
    }

    /// F42a: Prod-DS query_7's correlated `(SELECT 1.3 * avg(...) ... LIMIT 100)`. The LIMIT of
    /// one row is removed before the coerced-plan check, which then sees query_44's accepted
    /// shape. A LIMIT that can change the rows stays and is refused. DuckDB 1.5.6 returns 1 (and
    /// 0 for LIMIT 0) over the same rows. With F42b the LIMIT 0 form passes the comparison check
    /// (its AVG product is a projection column below the coercion) and is refused by DataFusion's
    /// decorrelation, as with physical types on 55f57a9.
    #[test]
    fn limited_avg_subquery_comparisons_are_accepted() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let sql = "SELECT count(*) FROM t WHERE d > \
                       (SELECT 1.3 * avg(d) FROM t AS u WHERE u.k1 = t.k1 LIMIT 100)";
            assert!(substrait(&gqe, sql).await.contains("Decimal"), "{sql}");
            assert_eq!(rows(&gqe, sql).await, ["1"], "{sql}");
            let sql = "SELECT count(*) FROM t WHERE d > \
                       (SELECT 1.3 * avg(d) FROM t AS u WHERE u.k1 = t.k1 LIMIT 0)";
            let error = planning_error(&gqe, sql).await;
            assert_eq!(
                error,
                "Optimizer rule 'scalar_subquery_to_join' failed\ncaused by\nError during \
                 planning: single expression required.",
                "{sql}"
            );
        });
    }

    /// F42b: Prod-DS query_12's `avg(ctr_total_return)*1.2 AS avg_total_return` computed in a
    /// derived table and compared with a SUM column one join above. DuckDB 1.5.6 computes the
    /// product in DOUBLE and compares `CAST(total AS DOUBLE)` with it, as GQE does in FLOAT64; its
    /// rows over the same data are the expected ones. Near misses keep the base refusal (the
    /// grammar admits exactly one literal factor over a plain AVG): two literals (`avg * 1.1 *
    /// 1.1` associates left and is DOUBLE in DuckDB as well, but is outside the grammar), a
    /// product stacked over a second derived table, `+`, a MAX instead of the AVG, and an AVG of a
    /// BIGINT (not exact in FLOAT64, [`is_plain_avg`]).
    #[test]
    fn derived_avg_products_are_accepted() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let shape = |product: &str, comparison: &str| {
            format!(
                "WITH r AS (SELECT k1, k2, sum(d) AS total FROM t GROUP BY k1, k2) \
                 SELECT r1.k1, r1.k2, r1.total FROM r AS r1, \
                 (SELECT k1, {product} AS a FROM r GROUP BY k1) AS ra \
                 WHERE r1.k1 = ra.k1 AND r1.total {comparison} ra.a ORDER BY r1.k1, r1.k2"
            )
        };
        runtime.block_on(async {
            for (sql, expected) in [
                (shape("avg(total) * 1.1", ">"), ["1|a|4.45"]),
                (shape("0.9 * avg(total)", "<="), ["1|NULL|3.00"]),
            ] {
                assert!(substrait(&gqe, &sql).await.contains("Decimal"), "{sql}");
                assert_eq!(rows(&gqe, &sql).await, expected, "{sql}");
            }
            for sql in [
                shape("avg(total) * 1.1 * 1.1", ">"),
                shape("avg(total) * 1.1 + 0.5", ">"),
                shape("max(total) * 1.1", ">"),
                "WITH r AS (SELECT k1, k2, sum(d) AS total FROM t GROUP BY k1, k2) \
                 SELECT r1.k1, r1.k2, r1.total FROM r AS r1, \
                 (SELECT k1, a * 1.1 AS a2 FROM \
                 (SELECT k1, avg(total) * 1.2 AS a FROM r GROUP BY k1) AS x) AS ra \
                 WHERE r1.k1 = ra.k1 AND r1.total > ra.a2 ORDER BY r1.k1, r1.k2"
                    .to_string(),
                "WITH r AS (SELECT k1, k2, sum(d) AS total, sum(big) AS sb FROM t GROUP BY k1, k2) \
                 SELECT r1.k1, r1.k2, r1.total FROM r AS r1, \
                 (SELECT k1, avg(sb) * 1.1 AS a FROM r GROUP BY k1) AS ra \
                 WHERE r1.k1 = ra.k1 AND r1.total > ra.a ORDER BY r1.k1, r1.k2"
                    .to_string(),
            ] {
                let error = planning_error(&gqe, &sql).await;
                assert!(
                    error.contains("GQE does not support a cast from Float64 to Decimal128("),
                    "{sql}: {error}"
                );
            }
        });
    }

    /// r5 B2: DataFusion reads a non-integer literal as FLOAT64 before planning, so its digits
    /// beyond FLOAT64 are checked in the SQL text. DuckDB 1.5.6 reads these as exact DECIMALs
    /// (`d < 0.25000000000000001` includes d = 0.25).
    #[test]
    fn literals_beyond_float64_are_rejected_in_sql_text() {
        use crate::validate::check_sql_literals;
        for sql in [
            "SELECT count(*) FROM t WHERE d < 0.25000000000000001",
            "SELECT CAST(9007199254740993.0 AS DECIMAL(19, 0))",
            "SELECT 1.0000000000000002e0",
            "SELECT 99999999999999900.0",
            "SELECT 1e16",
            "SELECT 1.5e300",
            // r8: scale 23; DuckDB 1.5.6 converts it to DOUBLE by an inexact division.
            "SELECT CAST(0.00000000000000000000001 AS DOUBLE) / CAST(1e-23 AS DOUBLE)",
            "SELECT 1.10 FROM t WHERE d < 0.250000000000000000",
            // r7: DuckDB 1.5.6 reads this as a DECIMAL of scale 24, whose DOUBLE is
            // 0.09999999999999999.
            "SELECT CAST(0.100000000000000000000000 AS DOUBLE) * CAST(10 AS DOUBLE)",
            "SELECT -1234567890.1234567",
            // r9: the written scale (trailing zeros included) is 23 and 16.
            "SELECT CAST(0.00000000000000300000000 AS DOUBLE) / CAST(3e-15 AS DOUBLE)",
            "SELECT 0.0000000000000030",
        ] {
            let error = check_sql_literals(sql).unwrap_err().to_string();
            assert!(error.contains("GQE does not support the numeric literal"), "{sql}: {error}");
        }
        for sql in [
            "SELECT 0.1 + 0.2, 1e-15, 1.5e15, -0.5, 12345678901234.5",
            "SELECT 9007199254740993, 18446744073709551615",
            "SELECT 1.10 FROM t WHERE d < 0.25000000000000",
            "SELECT 0.000000000000003, 3e-15, 1.5e-14",
        ] {
            assert!(check_sql_literals(sql).is_ok(), "{sql}");
        }
    }

    /// r11: gqe-cli's `execute`, the batch client and the producer parse with
    /// `validate::parse_sql` in the dialect of their planning session, and plan each checked AST
    /// with `validate::plan_statement`. A text that does not parse is an error, never a pass, and
    /// the planned statement is the checked AST, not its text parsed again.
    #[test]
    fn checked_statements_are_the_planned_statements() {
        use crate::validate::{check_sql_literals, parse_sql, plan_sql, plan_statement};
        use datafusion::sql::sqlparser::ast::{SelectItem, SetExpr, Statement};
        // The reproducer: FROM-first syntax, which DataFusion's Generic dialect parses.
        let zoned = "FROM t SELECT max(CAST(y AS TIMESTAMP WITH TIME ZONE))";
        let error = check_sql_literals(zoned).unwrap_err().to_string();
        assert!(error.contains("time zones are not supported"), "{error}");
        assert!(check_sql_literals("SELECT (").is_err());
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            // The session's own planner accepts the text (and plans a naive timestamp).
            assert!(gqe.sql(zoned).await.is_ok());
            let error = plan_sql(&gqe, zoned).await.unwrap_err().to_string();
            assert!(error.contains("time zones are not supported"), "{error}");
            assert!(plan_sql(&gqe, "FROM t SELECT max(CAST(y AS TIMESTAMP))").await.is_ok());
            // The parsing dialect is the session's planning dialect.
            let state = gqe.state();
            assert_eq!(state.config().options().sql_parser.dialect.to_string(), "generic");
            let mut postgres = state.config().options().as_ref().clone();
            postgres.sql_parser.dialect = "PostgreSQL".parse().unwrap();
            let error = parse_sql(&postgres, zoned).unwrap_err().to_string();
            assert!(error.contains("GQE cannot parse the SQL text"), "{error}");
            // The planned AST is the parsed one: an alias changed in the AST is the planned name.
            let options = state.config().options();
            let mut statements = parse_sql(options, "SELECT x AS a FROM t").unwrap();
            let Statement::Query(query) = &mut statements[0] else { panic!() };
            let SetExpr::Select(select) = query.body.as_mut() else { panic!() };
            let SelectItem::ExprWithAlias { alias, .. } = &mut select.projection[0] else {
                panic!()
            };
            alias.value = "b".to_string();
            let df = plan_statement(&gqe, &statements[0]).await.unwrap();
            assert_eq!(df.schema().field(0).name(), "b");
            // plan_statement checks the statement it plans.
            let statements = parse_sql(options, "SELECT max(CAST(y AS TIMESTAMPTZ)) FROM t").unwrap();
            let error = plan_statement(&gqe, &statements[0]).await.unwrap_err().to_string();
            assert!(error.contains("time zones are not supported"), "{error}");
        });
    }

    /// F2: DataFusion compares a number with a string as text (`CAST(x AS Utf8) = '05'`); DuckDB
    /// casts the string to the number's type. Such a comparison is rejected.
    #[test]
    fn comparisons_of_non_strings_as_strings_are_rejected() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            for sql in [
                "SELECT count(*) FROM t WHERE x = '05'",
                "SELECT count(*) FROM t WHERE big >= '2016-01-01 11:48:31+00:00'",
                "SELECT count(*) FROM t WHERE '7' < v",
                "SELECT count(*) FROM t WHERE x BETWEEN '1' AND '9'",
                "SELECT count(*) FROM t WHERE x IN ('1', '2')",
                "SELECT count(*) FROM t WHERE CAST(x AS VARCHAR) = '5'",
            ] {
                let error = planning_error(&gqe, sql).await;
                assert!(error.contains("with a string"), "{sql}: {error}");
            }
            for sql in [
                "SELECT count(*) FROM t WHERE y = '05'",
                "SELECT count(*) FROM t WHERE x = 5 AND y IN ('a', 'b')",
                "SELECT count(*) FROM t WHERE CAST(y AS VARCHAR) = 'a'",
                "SELECT CAST(x AS VARCHAR) AS s FROM t",
            ] {
                substrait(&gqe, sql).await;
            }
        });
    }

    /// r12: texts whose tokens the parser would read differently from DuckDB, or not entirely.
    #[test]
    fn ambiguous_sql_texts_are_rejected() {
        use crate::validate::{check_sql_literals, parse_sql, plan_sql};
        let options = datafusion::common::config::ConfigOptions::default();
        for (sql, message) in [
            // A bare CR: the tokenizer continues the `--` comment through the next line.
            ("SELECT 1 -- c\rFROM t WHERE x = 2", "carriage return"),
            // parse_statements stops at a stray END and ignores the rest.
            ("SELECT max(x) FROM t WHERE x = 2020 END; SELECT 1", "unexpected END"),
            // `10_000` reads as `10 AS _000`.
            ("SELECT 10_000", "numeric literal 10_000"),
            ("SELECT count(*) FROM t WHERE x < 1_0", "numeric literal 1_0"),
            ("SELECT 2abc", "numeric literal 2abc"),
        ] {
            let error = parse_sql(&options, sql).unwrap_err().to_string();
            assert!(error.contains(message), "{sql}: {error}");
            assert!(check_sql_literals(sql).is_err(), "{sql}");
        }
        for sql in [
            "SELECT 1 -- c\r\nFROM t WHERE x = 2",
            "SELECT 10 AS _000, 1e10, 1.5, x10 FROM t",
            "SELECT '10_000', \"a_1\" FROM t",
            "SELECT CASE WHEN x = 1 THEN 2 END FROM t; SELECT 1",
        ] {
            assert!(parse_sql(&options, sql).is_ok(), "{sql}");
        }
        // The producer's path (plan_sql) and the clients' (parse_sql) share the checks.
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            assert!(gqe.sql("SELECT 10_000").await.is_ok());
            let error = plan_sql(&gqe, "SELECT 10_000").await.unwrap_err().to_string();
            assert!(error.contains("numeric literal 10_000"), "{error}");
        });
    }

    /// r9 A2: DataFusion's default session has no time zone, so it plans a zoned cast as the naive
    /// one. DuckDB 1.5.6 returns `TIMESTAMP WITH TIME ZONE`, an hour apart from the naive value
    /// for July 2020 in Europe/London.
    #[test]
    fn zoned_time_types_are_rejected_in_sql_text() {
        use crate::validate::check_sql_literals;
        for sql in [
            "SELECT max(CAST(d AS TIMESTAMP WITH TIME ZONE)) FROM t",
            "SELECT max(CAST(d AS TIMESTAMPTZ)) FROM t",
            "SELECT max(d::timestamptz) FROM t",
            "SELECT max(TRY_CAST(d AS TIMESTAMP(6) WITH TIME ZONE)) FROM t",
            "SELECT count(*) FROM t WHERE d < TIMESTAMP WITH TIME ZONE '2020-07-01 12:00:00'",
            "SELECT CAST('12:00' AS TIME WITH TIME ZONE)",
            "SELECT CAST(d AS TIMESTAMP) AT TIME ZONE 'Europe/London' FROM t",
            "SELECT x FROM t WHERE x IN (SELECT 1 FROM t WHERE CAST(d AS TIMESTAMPTZ) IS NULL)",
        ] {
            let error = check_sql_literals(sql).unwrap_err().to_string();
            assert!(error.contains("time zones are not supported"), "{sql}: {error}");
        }
        for sql in [
            "SELECT max(CAST(d AS TIMESTAMP)) FROM t",
            "SELECT max(CAST(d AS TIMESTAMP WITHOUT TIME ZONE)) FROM t",
            "SELECT count(*) FROM t WHERE d < TIMESTAMP '2020-07-01 12:00:00'",
            "SELECT 'TIMESTAMP WITH TIME ZONE' AS s, 'timestamptz' AS u",
        ] {
            assert!(check_sql_literals(sql).is_ok(), "{sql}");
        }
        // The loss itself: the zoned and the naive cast plan to the same type.
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let zoned = gqe
                .sql("SELECT CAST(y AS TIMESTAMP WITH TIME ZONE) AS v FROM t")
                .await
                .unwrap();
            let naive = gqe.sql("SELECT CAST(y AS TIMESTAMP) AS v FROM t").await.unwrap();
            assert_eq!(
                zoned.schema().field(0).data_type(),
                naive.schema().field(0).data_type()
            );
        });
    }

    /// r4 M4: every column doubles the references to the one before it. Without memoization the
    /// tracer would visit 2^20 columns, beyond its visit budget, and reject the query.
    #[test]
    fn tracing_shared_columns_is_linear() {
        // DataFusion plans the nested subqueries recursively, beyond the default test stack.
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                let gqe = context(true);
                let runtime = tokio::runtime::Runtime::new().unwrap();
                let mut sql = "SELECT x AS c FROM t".to_string();
                for _ in 0..20 {
                    sql = format!("SELECT c + c AS c FROM ({sql})");
                }
                let sql = format!("SELECT count(DISTINCT c), count(DISTINCT c * 2) FROM ({sql})");
                runtime.block_on(async {
                    substrait(&gqe, &sql).await;
                });
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn unsupported_plans_fail_before_serialization() {
        let gqe = context(true);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            for (sql, message) in REJECTED {
                let error = planning_error(&gqe, sql).await;
                assert!(error.contains(message), "{sql}: {error}");
            }
        });
    }
}
