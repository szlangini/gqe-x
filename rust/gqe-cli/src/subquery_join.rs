// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! DataFusion 52.5's `ScalarSubqueryToJoin` (datafusion-optimizer 52.5.0,
//! src/scalar_subquery_to_join.rs), copied for GQE with these changes, each marked `GQE`:
//! - the count-bug CASE refers to `__always_true` and to the subquery's result qualified by the
//!   subquery alias (DataFusion: unqualified, ambiguous with two subqueries);
//! - the replacements are keyed by those qualified columns (DataFusion: by name);
//! - the Projection path applies every occurrence's replacements to all rewritten expressions
//!   (DataFusion: one expression per structurally equal subquery);
//! - the count-bug marker is an INT32 literal projected above the aggregate (DataFusion: a
//!   BOOLEAN grouping key).
//! [`crate::subqueries`] runs it only for the shapes it admits; every other plan goes through
//! DataFusion's own rule.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use datafusion::optimizer::decorrelate::{PullUpCorrelatedExpr, UN_MATCHED_ROW_INDICATOR};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::utils::evaluates_to_null;
// GQE: DataFusion's crate-private `utils::replace_qualified_name`, copied.
fn replace_qualified_name(
    expr: Expr,
    cols: &BTreeSet<Column>,
    subquery_alias: &str,
) -> Result<Expr> {
    let alias_cols: Vec<Column> = cols
        .iter()
        .map(|col| Column::new(Some(subquery_alias), &col.name))
        .collect();
    let replace_map: HashMap<&Column, &Column> = cols.iter().zip(alias_cols.iter()).collect();
    datafusion::logical_expr::expr_rewriter::replace_col(expr, &replace_map)
}
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use datafusion::common::alias::AliasGenerator;
use datafusion::common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion, TreeNodeRewriter,
};
use datafusion::common::{Column, Result, ScalarValue, assert_or_internal_err, plan_err};
use datafusion::logical_expr::expr_rewriter::create_col_from_scalar_expr;
use datafusion::logical_expr::logical_plan::{JoinType, Subquery};
use datafusion::logical_expr::utils::conjunction;
use datafusion::logical_expr::{
    Aggregate, EmptyRelation, Expr, LogicalPlan, LogicalPlanBuilder, Projection, expr,
};
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;

/// Optimizer rule for rewriting subquery filters to joins
/// and places additional projection on top of the filter, to preserve
/// original schema.
#[derive(Default, Debug)]
pub struct ScalarSubqueryToJoin {}

impl ScalarSubqueryToJoin {
    /// Finds expressions that have a scalar subquery in them (and recurses when found)
    ///
    /// # Arguments
    /// * `predicate` - A conjunction to split and search
    ///
    /// Returns a tuple (subqueries, alias)
    fn extract_subquery_exprs(
        &self,
        predicate: &Expr,
        alias_gen: &Arc<AliasGenerator>,
    ) -> Result<(Vec<(Subquery, String)>, Expr)> {
        let mut extract = ExtractScalarSubQuery {
            sub_query_info: vec![],
            alias_gen,
        };
        predicate
            .clone()
            .rewrite(&mut extract)
            .data()
            .map(|new_expr| (extract.sub_query_info, new_expr))
    }
}

impl OptimizerRule for ScalarSubqueryToJoin {
    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        match plan {
            LogicalPlan::Filter(filter) => {
                // Optimization: skip the rest of the rule and its copies if
                // there are no scalar subqueries
                if !contains_scalar_subquery(&filter.predicate) {
                    return Ok(Transformed::no(LogicalPlan::Filter(filter)));
                }

                let (subqueries, mut rewrite_expr) =
                    self.extract_subquery_exprs(&filter.predicate, config.alias_generator())?;

                assert_or_internal_err!(
                    !subqueries.is_empty(),
                    "Expected subqueries not found in filter"
                );

                // iterate through all subqueries in predicate, turning each into a left join
                let mut cur_input = filter.input.as_ref().clone();
                for (subquery, alias) in subqueries {
                    if let Some((optimized_subquery, expr_check_map)) =
                        build_join(&subquery, &cur_input, &alias)?
                    {
                        if !expr_check_map.is_empty() {
                            rewrite_expr = rewrite_expr
                                .transform_up(|expr| {
                                    // replace column references with entry in map, if it exists
                                    if let Some(map_expr) = expr
                                        .try_as_col()
                                        // GQE: by the qualified column, not by name.
                                        .and_then(|col| expr_check_map.get(col))
                                    {
                                        Ok(Transformed::yes(map_expr.clone()))
                                    } else {
                                        Ok(Transformed::no(expr))
                                    }
                                })
                                .data()?;
                        }
                        cur_input = optimized_subquery;
                    } else {
                        // if we can't handle all of the subqueries then bail for now
                        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
                    }
                }

                // Preserve original schema as new Join might have more fields than what Filter & parents expect.
                let projection = filter.input.schema().columns().into_iter().map(Expr::from);
                let new_plan = LogicalPlanBuilder::from(cur_input)
                    .filter(rewrite_expr)?
                    .project(projection)?
                    .build()?;
                Ok(Transformed::yes(new_plan))
            }
            LogicalPlan::Projection(projection) => {
                // Optimization: skip the rest of the rule and its copies if
                // there are no scalar subqueries
                if !projection.expr.iter().any(contains_scalar_subquery) {
                    return Ok(Transformed::no(LogicalPlan::Projection(projection)));
                }

                // GQE: one rewritten expression per projection position; every occurrence's
                // replacements are keyed by its own alias, so they apply to all of them
                // (DataFusion keyed them by structurally equal subqueries, Codex F18 #5).
                let mut all_subqueries = vec![];
                let mut rewritten = vec![];
                for expr in projection.expr.iter() {
                    let (subqueries, rewrite_exprs) =
                        self.extract_subquery_exprs(expr, config.alias_generator())?;
                    all_subqueries.extend(subqueries);
                    rewritten.push(rewrite_exprs);
                }
                assert_or_internal_err!(
                    !all_subqueries.is_empty(),
                    "Expected subqueries not found in projection"
                );
                // iterate through all subqueries in predicate, turning each into a left join
                let mut cur_input = projection.input.as_ref().clone();
                for (subquery, alias) in all_subqueries {
                    if let Some((optimized_subquery, expr_check_map)) =
                        build_join(&subquery, &cur_input, &alias)?
                    {
                        cur_input = optimized_subquery;
                        if !expr_check_map.is_empty() {
                            for rewrite_expr in rewritten.iter_mut() {
                                *rewrite_expr = rewrite_expr
                                    .clone()
                                    .transform_up(|expr| {
                                        // replace column references with entry in map, if it exists
                                        if let Some(map_expr) = expr
                                            .try_as_col()
                                            // GQE: by the qualified column, not by name.
                                            .and_then(|col| expr_check_map.get(col))
                                        {
                                            Ok(Transformed::yes(map_expr.clone()))
                                        } else {
                                            Ok(Transformed::no(expr))
                                        }
                                    })
                                    .data()?;
                            }
                        }
                    } else {
                        // if we can't handle all of the subqueries then bail for now
                        return Ok(Transformed::no(LogicalPlan::Projection(projection)));
                    }
                }

                let mut proj_exprs = vec![];
                for (expr, new_expr) in projection.expr.iter().zip(rewritten.iter()) {
                    let old_expr_name = expr.schema_name().to_string();
                    let new_expr_name = new_expr.schema_name().to_string();
                    if new_expr_name != old_expr_name {
                        proj_exprs.push(new_expr.clone().alias(old_expr_name))
                    } else {
                        proj_exprs.push(new_expr.clone());
                    }
                }
                let new_plan = LogicalPlanBuilder::from(cur_input)
                    .project(proj_exprs)?
                    .build()?;
                Ok(Transformed::yes(new_plan))
            }

            plan => Ok(Transformed::no(plan)),
        }
    }

    fn name(&self) -> &str {
        "scalar_subquery_to_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }
}

/// GQE: DataFusion's pulled-up subquery groups by `true AS __always_true` and projects that
/// column, so that a left join can tell matched rows (true) from unmatched ones (NULL). GQE has no
/// BOOLEAN literal expression (Codex F18 r1 #1). The aggregate is grouped by the correlation keys
/// anyway, so the marker is dropped from its keys and projected as `Int32(1) AS __always_true`
/// above it, which is non-NULL exactly on the same rows.
fn int32_marker(plan: LogicalPlan) -> Result<LogicalPlan> {
    let is_marker = |e: &Expr| matches!(e, Expr::Alias(a) if a.name == UN_MATCHED_ROW_INDICATOR);
    plan.transform_up(|node| match node {
        LogicalPlan::Aggregate(a) if a.group_expr.iter().any(is_marker) => {
            let groups = a
                .group_expr
                .iter()
                .filter(|e| !is_marker(e))
                .cloned()
                .collect();
            Ok(Transformed::yes(LogicalPlan::Aggregate(
                Aggregate::try_new(a.input.clone(), groups, a.aggr_expr.clone())?,
            )))
        }
        LogicalPlan::Projection(p) => {
            let marker =
                |e: &Expr| matches!(e, Expr::Column(c) if c.name == UN_MATCHED_ROW_INDICATOR);
            if p.expr.iter().any(marker) {
                let exprs = p
                    .expr
                    .iter()
                    .map(|e| match marker(e) {
                        true => Expr::Literal(ScalarValue::Int32(Some(1)), None)
                            .alias(UN_MATCHED_ROW_INDICATOR),
                        false => e.clone(),
                    })
                    .collect();
                Ok(Transformed::yes(LogicalPlan::Projection(
                    Projection::try_new(exprs, p.input.clone())?,
                )))
            } else {
                Ok(Transformed::yes(
                    LogicalPlan::Projection(p).recompute_schema()?,
                ))
            }
        }
        node => Ok(Transformed::yes(node.recompute_schema()?)),
    })
    .data()
}

/// Returns true if the expression has a scalar subquery somewhere in it
/// false otherwise
fn contains_scalar_subquery(expr: &Expr) -> bool {
    expr.exists(|expr| Ok(matches!(expr, Expr::ScalarSubquery(_))))
        .expect("Inner is always Ok")
}

struct ExtractScalarSubQuery<'a> {
    sub_query_info: Vec<(Subquery, String)>,
    alias_gen: &'a Arc<AliasGenerator>,
}

impl TreeNodeRewriter for ExtractScalarSubQuery<'_> {
    type Node = Expr;

    fn f_down(&mut self, expr: Expr) -> Result<Transformed<Expr>> {
        match expr {
            Expr::ScalarSubquery(subquery) => {
                let subqry_alias = self.alias_gen.next("__scalar_sq");
                self.sub_query_info
                    .push((subquery.clone(), subqry_alias.clone()));
                let scalar_expr = subquery
                    .subquery
                    .head_output_expr()?
                    .map_or(plan_err!("single expression required."), Ok)?;
                Ok(Transformed::new(
                    Expr::Column(create_col_from_scalar_expr(&scalar_expr, subqry_alias)?),
                    true,
                    TreeNodeRecursion::Jump,
                ))
            }
            _ => Ok(Transformed::no(expr)),
        }
    }
}

/// Takes a query like:
///
/// ```text
/// select id from customers where balance >
///     (select avg(total) from orders where orders.c_id = customers.id)
/// ```
///
/// and optimizes it into:
///
/// ```text
/// select c.id from customers c
/// left join (select c_id, avg(total) as val from orders group by c_id) o on o.c_id = c.c_id
/// where c.balance > o.val
/// ```
///
/// Or a query like:
///
/// ```text
/// select id from customers where balance >
///     (select avg(total) from orders)
/// ```
///
/// and optimizes it into:
///
/// ```text
/// select c.id from customers c
/// left join (select avg(total) as val from orders) a
/// where c.balance > a.val
/// ```
///
/// # Arguments
///
/// * `query_info` - The subquery portion of the `where` (select avg(total) from orders)
/// * `filter_input` - The non-subquery portion (from customers)
/// * `outer_others` - Any additional parts to the `where` expression (and c.x = y)
/// * `subquery_alias` - Subquery aliases
fn build_join(
    subquery: &Subquery,
    filter_input: &LogicalPlan,
    subquery_alias: &str,
) -> Result<Option<(LogicalPlan, HashMap<Column, Expr>)>> {
    let subquery_plan = subquery.subquery.as_ref();
    let mut pull_up = PullUpCorrelatedExpr::new().with_need_handle_count_bug(true);
    let new_plan = subquery_plan.clone().rewrite(&mut pull_up).data()?;
    if !pull_up.can_pull_up {
        return Ok(None);
    }

    let collected_count_expr_map = pull_up.collected_count_expr_map.get(&new_plan).cloned();
    // GQE: an INT32 marker instead of DataFusion's BOOLEAN one, which GQE cannot evaluate.
    let new_plan = match collected_count_expr_map {
        Some(_) => int32_marker(new_plan)?,
        None => new_plan,
    };
    let sub_query_alias = LogicalPlanBuilder::from(new_plan)
        .alias(subquery_alias.to_string())?
        .build()?;

    let mut all_correlated_cols = BTreeSet::new();
    pull_up
        .correlated_subquery_cols_map
        .values()
        .for_each(|cols| all_correlated_cols.extend(cols.clone()));

    // alias the join filter
    let join_filter_opt = conjunction(pull_up.join_filters).map_or(Ok(None), |filter| {
        replace_qualified_name(filter, &all_correlated_cols, subquery_alias).map(Some)
    })?;

    // join our sub query into the main plan
    let new_plan = if join_filter_opt.is_none() {
        match filter_input {
            LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: true,
                schema: _,
            }) => sub_query_alias,
            _ => {
                // if not correlated, group down to 1 row and left join on that (preserving row count)
                LogicalPlanBuilder::from(filter_input.clone())
                    .join_on(
                        sub_query_alias,
                        JoinType::Left,
                        vec![Expr::Literal(ScalarValue::Boolean(Some(true)), None)],
                    )?
                    .build()?
            }
        }
    } else {
        // left join if correlated, grouping by the join keys so we don't change row count
        LogicalPlanBuilder::from(filter_input.clone())
            .join_on(sub_query_alias, JoinType::Left, join_filter_opt)?
            .build()?
    };
    // GQE: the CASE's columns and the map keys are qualified by `subquery_alias`.
    let mut computation_project_expr = HashMap::new();
    if let Some(expr_map) = collected_count_expr_map {
        for (name, result) in expr_map {
            if evaluates_to_null(result.clone(), result.column_refs())? {
                // If expr always returns null when column is null, skip processing
                continue;
            }
            let computer_expr = if let Some(filter) = &pull_up.pull_up_having_expr {
                Expr::Case(expr::Case {
                    expr: None,
                    when_then_expr: vec![
                        (
                            Box::new(Expr::IsNull(Box::new(Expr::Column(Column::new(
                                Some(subquery_alias),
                                UN_MATCHED_ROW_INDICATOR,
                            ))))),
                            Box::new(result),
                        ),
                        (
                            Box::new(Expr::Not(Box::new(filter.clone()))),
                            Box::new(Expr::Literal(ScalarValue::Null, None)),
                        ),
                    ],
                    else_expr: Some(Box::new(Expr::Column(Column::new(
                        Some(subquery_alias),
                        name.clone(),
                    )))),
                })
            } else {
                Expr::Case(expr::Case {
                    expr: None,
                    when_then_expr: vec![(
                        Box::new(Expr::IsNull(Box::new(Expr::Column(Column::new(
                            Some(subquery_alias),
                            UN_MATCHED_ROW_INDICATOR,
                        ))))),
                        Box::new(result),
                    )],
                    else_expr: Some(Box::new(Expr::Column(Column::new(
                        Some(subquery_alias),
                        name.clone(),
                    )))),
                })
            };
            let mut expr_rewrite = TypeCoercionRewriter::new(new_plan.schema());
            computation_project_expr.insert(
                Column::new(Some(subquery_alias), name),
                computer_expr.rewrite(&mut expr_rewrite).data()?,
            );
        }
    }

    Ok(Some((new_plan, computation_project_expr)))
}
