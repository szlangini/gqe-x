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
//!   GQE does. An empty set without measures is given `count(*)`, which the projection drops, so
//!   that it is not an aggregate without keys and measures.
//!
//! `GROUPING()` needs the grouping set id of each row, which DataFusion's analyzer computes from the
//! column `__grouping_id`. The analyzer rule [`RejectGroupingFunction`] refuses every analyzed plan
//! that refers to that column ("GQE does not support GROUPING()"), so no id reaches GQE; the
//! expansion's literal id is pruned with the unused column.

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchemaRef, Result, ScalarValue, plan_err};
use datafusion::functions_aggregate::count::count_all;
use datafusion::logical_expr::expr::GroupingSet;
use datafusion::logical_expr::{Aggregate, Expr, LogicalPlan, Projection, Union};
use datafusion::optimizer::{AnalyzerRule, ApplyOrder, OptimizerConfig, OptimizerRule};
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

/// The grouping sets of `set`, each as the expressions it groups by, in DataFusion's order.
fn grouping_sets(set: &GroupingSet) -> Vec<Vec<&Expr>> {
    match set {
        GroupingSet::Rollup(keys) => {
            (0..=keys.len()).rev().map(|n| keys[..n].iter().collect()).collect()
        }
        GroupingSet::Cube(keys) => (0..1usize << keys.len())
            .map(|mask| {
                keys.iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, key)| key)
                    .collect()
            })
            .collect(),
        GroupingSet::GroupingSets(sets) => sets.iter().map(|set| set.iter().collect()).collect(),
    }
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
    let mut branches = Vec::new();
    for keys in grouping_sets(set) {
        // The keys of this set, each once, in the order of the distinct keys.
        let included: Vec<&Expr> =
            distinct.iter().copied().filter(|key| keys.contains(key)).collect();
        let mut measures = aggregate.aggr_expr.clone();
        if included.is_empty() && measures.is_empty() {
            measures.push(count_all());
        }
        let branch = Aggregate::try_new(
            Arc::clone(&aggregate.input),
            included.iter().map(|key| (*key).clone()).collect(),
            measures,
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
        for measure in 0..aggregate.aggr_expr.len() {
            exprs.push(column(&branch_schema, included.len() + measure));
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

/// The analyzer rule that refuses `GROUPING()` (module documentation). It runs after DataFusion's
/// analyzer has resolved `GROUPING()` into expressions over the column `__grouping_id`, and before
/// the optimizer, where [`ExpandGroupingSets`] itself projects that column.
#[derive(Debug, Default)]
pub struct RejectGroupingFunction;

impl AnalyzerRule for RejectGroupingFunction {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.apply_with_subqueries(|node| {
            node.apply_expressions(|expr| {
                expr.apply(|e| match e {
                    Expr::Column(column) if column.name == Aggregate::INTERNAL_GROUPING_ID => {
                        plan_err!(
                            "GQE does not support GROUPING(): it needs the grouping set id of \
                             each row, which GQE does not compute"
                        )
                    }
                    _ => Ok(TreeNodeRecursion::Continue),
                })
            })
        })?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        "gqe_reject_grouping_function"
    }
}

impl OptimizerRule for ExpandGroupingSets {
    fn name(&self) -> &str {
        "gqe_expand_grouping_sets"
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
        match expand(aggregate)? {
            Some(expanded) => Ok(Transformed::yes(expanded)),
            None => Ok(Transformed::no(plan)),
        }
    }
}
