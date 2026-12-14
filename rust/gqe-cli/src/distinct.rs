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
//! null-safe equality (plain equality when no key can be null), and a final
//! projection restores the names, qualifiers and order of the original output.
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
//! # Cases left unchanged
//!
//! Grouping sets, DISTINCT aggregates other than `COUNT`, `SUM`, `AVG`, `MIN`,
//! `MAX` and `ANY_VALUE`, and DISTINCT aggregates with a filter, an ordering or
//! not exactly one argument stay as they are. GQE then rejects the plan
//! instead of computing a wrong result. `MIN`, `MAX` and `ANY_VALUE` are
//! the same with and without DISTINCT and need no rewrite.

use std::collections::HashMap;

use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, JoinType, NullEquality, Result};
use datafusion::logical_expr::expr::AggregateFunction;
use datafusion::logical_expr::{Aggregate, Expr, LogicalPlan, LogicalPlanBuilder, lit};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

/// Aggregates whose DISTINCT form this rule rewrites.
const REWRITTEN: [&str; 3] = ["count", "sum", "avg"];

/// Aggregates whose result does not depend on DISTINCT.
const DISTINCT_INVARIANT: [&str; 3] = ["min", "max", "any_value"];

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
fn needs_distinct(function: &AggregateFunction) -> bool {
    function.params.distinct && !DISTINCT_INVARIANT.contains(&function.func.name())
}

/// Whether the rule can rewrite this DISTINCT aggregate.
fn is_rewritable(function: &AggregateFunction) -> bool {
    REWRITTEN.contains(&function.func.name())
        && function.params.args.len() == 1
        && function.params.filter.is_none()
        && function.params.order_by.is_empty()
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
        return Ok(None);
    }
    if functions
        .iter()
        .zip(&distinct)
        .any(|(f, d)| *d && !f.is_some_and(is_rewritable))
    {
        return Ok(None);
    }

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
    let null_equality = if (0..num_keys).any(|i| aggregate.schema.field(i).is_nullable()) {
        NullEquality::NullEqualsNull
    } else {
        NullEquality::NullEqualsNothing
    };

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
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::datasource::MemTable;
    use datafusion::prelude::SessionContext;
    use datafusion_substrait::logical_plan::producer::to_substrait_plan;

    use crate::functions::register_gqe_functions;

    /// Rows with NULL keys, NULL and duplicate values, and a group whose values are all NULL.
    fn table() -> MemTable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Int32, true),
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Int64, false),
        ]));
        let g = vec![Some(1), Some(1), Some(1), Some(2), Some(2), None, None, Some(3), Some(3)];
        let a = vec![Some(5), Some(5), Some(7), None, Some(5), Some(1), Some(1), None, None];
        let b = vec![Some("x"), Some("y"), Some("x"), Some("x"), None, Some("z"), Some("z"), None, None];
        let c = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(g)),
                Arc::new(Int32Array::from(a)),
                Arc::new(StringArray::from(b)),
                Arc::new(Int64Array::from(c)),
            ],
        )
        .unwrap();
        // Two partitions, so DataFusion also merges partial aggregates.
        MemTable::try_new(schema, vec![vec![batch.slice(0, 4)], vec![batch.slice(4, 5)]]).unwrap()
    }

    fn context(with_rule: bool) -> SessionContext {
        let ctx = SessionContext::new();
        if with_rule {
            register_gqe_functions(&ctx);
        }
        ctx.register_table("t", Arc::new(table())).unwrap();
        ctx
    }

    /// Sorted printed rows, so the comparison ignores row order.
    async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let text = pretty_format_batches(&batches).unwrap().to_string();
        let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
        lines.sort();
        lines
    }

    /// Whether the Substrait plan of `sql` still has a DISTINCT aggregate.
    async fn has_distinct_invocation(ctx: &SessionContext, sql: &str) -> bool {
        let plan = ctx.sql(sql).await.unwrap().into_optimized_plan().unwrap();
        let substrait = to_substrait_plan(&plan, &ctx.state()).unwrap();
        // prost prints the enumeration field `invocation` by variant name.
        let text = format!("{substrait:?}");
        assert!(text.contains("invocation: "), "plan without aggregate invocations");
        text.contains("invocation: Distinct")
    }

    const REWRITTEN: [&str; 7] = [
        // Two distinct arguments and a plain aggregate, with a NULL group key.
        "SELECT g, count(DISTINCT a), count(DISTINCT b), sum(c) FROM t GROUP BY g",
        // Without grouping keys, every rewritten kind.
        "SELECT count(DISTINCT a), count(DISTINCT b), sum(DISTINCT a), avg(DISTINCT a), \
         count(*), max(DISTINCT b) FROM t",
        // Empty input without grouping keys still returns one row.
        "SELECT count(DISTINCT a), count(DISTINCT b), sum(DISTINCT a) FROM t WHERE c > 100",
        // Empty input with grouping keys returns no row.
        "SELECT g, count(DISTINCT a), count(DISTINCT b) FROM t WHERE c > 100 GROUP BY g",
        // A computed grouping key.
        "SELECT g % 2 AS p, count(DISTINCT a), count(DISTINCT b) FROM t GROUP BY g % 2",
        // A parent that references the aggregate output by name and qualifier.
        "SELECT t.g, count(DISTINCT a) AS n FROM t GROUP BY t.g \
         HAVING count(DISTINCT b) >= 1 AND sum(c) > 0 ORDER BY t.g",
        // One distinct argument with an aggregate that single_distinct_to_groupby cannot split.
        "SELECT g, count(DISTINCT a), median(c) FROM t GROUP BY g",
    ];

    #[test]
    fn rewritten_results_match_datafusion_distinct() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let (gqe, reference) = (context(true), context(false));
            for sql in REWRITTEN {
                assert!(has_distinct_invocation(&reference, sql).await, "{sql}");
                assert!(!has_distinct_invocation(&gqe, sql).await, "{sql}");
                assert_eq!(rows(&gqe, sql).await, rows(&reference, sql).await, "{sql}");
            }
        });
    }

    #[test]
    fn unsupported_distinct_aggregates_stay_for_the_consumer_to_reject() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let gqe = context(true);
            // A filtered DISTINCT aggregate is not rewritten, so GQE rejects the plan.
            let sql = "SELECT count(DISTINCT a) FILTER (WHERE c > 1), count(DISTINCT b) FROM t";
            assert!(has_distinct_invocation(&gqe, sql).await);
        });
    }
}
