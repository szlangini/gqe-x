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
//!   aggregate whose value depends on GQE's concurrent accumulation order. The
//!   branches read the input independently and could see different rows or
//!   keys;
//! - a rewrite with more than [`MAX_BRANCHES`] branches, or one nested in
//!   more than [`MAX_NESTING`] levels of rewrites in total. Every level
//!   multiplies the reads of the input below it by its number of branches.

use std::collections::HashMap;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNodeRecursion};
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
    if from == to {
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

/// Rejects a DISTINCT argument whose outermost casts can merge distinct values.
pub(crate) fn check_distinct_domain(argument: &Expr, schema: &DFSchema) -> Result<()> {
    let mut expr = argument;
    loop {
        let inner = match expr {
            Expr::Alias(alias) => &alias.expr,
            Expr::Cast(cast) => &cast.expr,
            Expr::TryCast(cast) => &cast.expr,
            _ => return Ok(()),
        };
        if !matches!(expr, Expr::Alias(_)) {
            let from = inner.get_type(schema)?;
            let to = expr.get_type(schema)?;
            if !is_injective_cast(&from, &to) {
                return plan_err!(
                    "GQE does not support DISTINCT over a cast from {from} to {to}, which can \
                     merge distinct values: {argument}"
                );
            }
        }
        expr = inner;
    }
}

/// Rejects an aggregate whose input the branches could read differently.
fn check_repeatable(aggregate: &Aggregate) -> Result<()> {
    if aggregate.group_expr.iter().any(Expr::is_volatile) {
        return plan_err!("GQE does not support DISTINCT aggregates over volatile grouping keys");
    }
    if aggregate.aggr_expr.iter().any(Expr::is_volatile) {
        return plan_err!("GQE does not support DISTINCT aggregates with volatile arguments");
    }
    let mut problem: Option<&'static str> = None;
    aggregate.input.apply_with_subqueries(|node| {
        let found = match node {
            _ if has_floating_aggregate(node) => Some("a floating-point aggregate"),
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
    match problem {
        Some(what) => plan_err!(
            "GQE does not support DISTINCT aggregates over an input with {what}: the rewrite reads \
             the input once per DISTINCT argument and could see different rows"
        ),
        None => Ok(()),
    }
}

/// Aggregates whose result does not depend on the order in which GQE accumulates the rows.
const ORDER_INDEPENDENT: [&str; 4] = ["min", "max", "count", "any_value"];

/// Whether `node` computes a floating-point or decimal (FLOAT64 in GQE) aggregate or window value
/// that depends on the accumulation order. GQE accumulates chunks concurrently, so two reads of
/// the same input can produce different values, and branches that group or join on them would
/// disagree.
fn has_floating_aggregate(node: &LogicalPlan) -> bool {
    let floating = |t: &DataType| {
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
    };
    let (exprs, schema) = match node {
        LogicalPlan::Aggregate(a) => (&a.aggr_expr, &a.schema),
        LogicalPlan::Window(w) => (&w.window_expr, &w.schema),
        _ => return false,
    };
    let first = schema.fields().len() - exprs.len();
    exprs.iter().enumerate().any(|(i, expr)| {
        let name = match expr.clone().unalias() {
            Expr::AggregateFunction(f) => f.func.name().to_string(),
            Expr::WindowFunction(f) => f.fun.name().to_string(),
            _ => String::new(),
        };
        floating(schema.field(first + i).data_type()) && !ORDER_INDEPENDENT.contains(&name.as_str())
    })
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
        check_distinct_domain(&function.params.args[0], aggregate.input.schema())?;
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

    use datafusion::arrow::array::{Int32Array, Int64Array, StringArray};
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
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(k1)),
                Arc::new(StringArray::from(k2)),
                Arc::new(Int32Array::from(x)),
                Arc::new(StringArray::from(y)),
                Arc::new(Int64Array::from(v)),
                Arc::new(Int64Array::from(big)),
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
    const ORACLE: [(&str, &[&str]); 9] = [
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
    const REJECTED: [(&str, &str); 19] = [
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
        (
            "SELECT k1, k2, count(DISTINCT x), count(DISTINCT y) FROM t GROUP BY ROLLUP (k1, k2)",
            "GQE does not support DISTINCT aggregates with grouping sets",
        ),
        (
            "SELECT k1, string_agg(DISTINCT y, ','), count(DISTINCT x) FROM t GROUP BY k1",
            "GQE does not support string_agg(DISTINCT ...) with this form",
        ),
    ];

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
