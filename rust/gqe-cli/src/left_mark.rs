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

//! F25a (design `F25-LEFT-MARK.md`): mark joins.
//!
//! DataFusion 52.5 plans an EXISTS or IN subquery inside an expression of a filter (`a OR EXISTS
//! (...)`, `NOT (... OR EXISTS (...))`, `CASE WHEN EXISTS (...) ...`; Prod-DS query_26,
//! query_47) as a LeftMark join: every left row, and a column `mark` that is true if some right
//! row matches its keys. That is Substrait join type 11, which GQE cannot read. [`lower_left_marks`]
//! lowers each LeftMark join of the optimized plan to operators GQE executes:
//!
//! ```text
//! Projection: <left columns>, __gqe_mark_<n> IS NOT NULL AS <qualifier>.mark
//!   Left Join: <left keys> = __gqe_mark_<n>_k<i>
//!     <left input>
//!     Projection: __gqe_mark_<n>_k<i>, Int32(1) AS __gqe_mark_<n>
//!       Aggregate: groupBy=[[<right keys> AS __gqe_mark_<n>_k<i>]], aggr=[[]]
//!         <right input>
//! ```
//!
//! The distinct right keys match each left row at most once, so the left join keeps exactly the
//! left rows. Keys that never match NULL (DataFusion's NullEqualsNothing) leave a left row with a
//! NULL key, or one without a matching right key, unmatched; its marker is NULL, and its mark is
//! false. The marker is a constant of the distinct keys, not a right key (which may be NULL in the
//! right input), and the mark is never NULL, as DataFusion's.
//!
//! DataFusion's mark is the SQL value of EXISTS. For `x [NOT] IN (subquery)` SQL is NULL where x
//! is NULL, or where no row matches and the subquery has a NULL, and DataFusion's mark is false
//! (DuckDB: `k < 0 OR k NOT IN (SELECT k FROM r)` with r = {1, NULL} returns no row, DataFusion
//! the rows with k = 2 or NULL). Its optimized plan is that of an EXISTS, and nullability cannot be
//! proven soundly through DataFusion's schemas (a scalar subquery typed NOT NULL is NULL over no
//! row; Codex F25a r1 A1), so the origins are checked on the analyzed plan before simplification
//! ([`check_origins`], r2): a plan with a mark join is refused if any IN subquery is not a top-level
//! conjunct of a filter (those are DataFusion's semi and anti joins, not marks), or if an IN list
//! has a subquery (the simplifier turns a one-element list into an IN subquery; A2). Only EXISTS
//! and NOT EXISTS marks remain. Refused as well, with the guard of [`crate::semi_anti`]: a
//! correlated EXISTS or IN over an ungrouped aggregate or with a LIMIT, whose row or limit
//! decorrelation loses (B2). And refused per join: a further condition, no equality key, keys that
//! match NULL, and a key that is not a plain column (GQE's left join takes column keys only; A3).
//! The generated column names avoid the names of both inputs (B).

//!
//! F25b (design §8): DataFusion decorrelates an EXISTS only in a filter. [`MarkExistsInExpressions`]
//! plans an EXISTS in a SELECT list or an aggregate (SNB bi-13 `sum(CASE WHEN EXISTS (...) ...)`,
//! bi-14 `CASE WHEN EXISTS (...)`) as the LeftMark join that DataFusion builds for an EXISTS inside
//! a filter expression; [`lower_left_marks`] then lowers it with every check above.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use datafusion::common::alias::AliasGenerator;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, NullEquality, Result, plan_err};
use datafusion::logical_expr::expr::Exists;
use datafusion::logical_expr::expr_rewriter::{NamePreserver, replace_col};
use datafusion::logical_expr::utils::{conjunction, expr_to_columns, split_conjunction};
use datafusion::logical_expr::{
    Aggregate, Expr, Join, JoinConstraint, JoinType, LogicalPlan, LogicalPlanBuilder, Projection,
    lit,
};
use datafusion::optimizer::decorrelate::PullUpCorrelatedExpr;
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

/// The prefix of the columns that [`lower_left_marks`] adds.
const MARK_PREFIX: &str = "__gqe_mark_";

/// Whether `plan` has a LeftMark join at any depth, subqueries included.
fn has_left_mark(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        if matches!(node, LogicalPlan::Join(join) if join.join_type == JoinType::LeftMark) {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// Lowers every LeftMark join of the optimized `plan` (module documentation). `analyzed` returns
/// the statement's analyzed, not yet optimized plan (its origins are checked); it is called only
/// if `plan` has a LeftMark join, so a plan without one is returned unchanged.
pub fn lower_left_marks(
    plan: LogicalPlan,
    analyzed: impl FnOnce() -> Result<LogicalPlan>,
) -> Result<LogicalPlan> {
    if !has_left_mark(&plan) {
        return Ok(plan);
    }
    check_origins(&analyzed()?)?;
    let mut next = 0usize;
    let lowered = plan
        .transform_up_with_subqueries(|node| match node {
            LogicalPlan::Join(join) if join.join_type == JoinType::LeftMark => {
                let n = next;
                next += 1;
                Ok(Transformed::yes(lower_join(join, n)?))
            }
            node => Ok(Transformed::no(node)),
        })?
        .data;
    Ok(lowered)
}

/// The lowering of the LeftMark join `join` (module documentation); `n` numbers its columns.
fn lower_join(join: Join, n: usize) -> Result<LogicalPlan> {
    if join.null_equality != NullEquality::NullEqualsNothing {
        return plan_err!(
            "GQE plans an EXISTS subquery inside an expression (a mark join) only on keys that \
             never match NULL"
        );
    }
    if let Some(filter) = &join.filter {
        return plan_err!(
            "GQE plans an EXISTS subquery inside an expression (a mark join) only on equality keys, \
             not with the further condition {filter}"
        );
    }
    if join.on.is_empty() {
        return plan_err!(
            "GQE plans an EXISTS subquery inside an expression (a mark join) only on equality keys, \
             and this one has none"
        );
    }
    if let Some((left, right)) = join
        .on
        .iter()
        .find(|(l, r)| !matches!(l, Expr::Column(_)) || !matches!(r, Expr::Column(_)))
    {
        return plan_err!(
            "GQE plans an EXISTS subquery inside an expression (a mark join) only on plain column \
             keys, not on {left} = {right}"
        );
    }
    // The first numbering from `n` whose names no column of either input has (Codex F25a r1 B).
    let taken: std::collections::HashSet<&String> = join
        .left
        .schema()
        .fields()
        .iter()
        .chain(join.right.schema().fields().iter())
        .map(|f| f.name())
        .collect();
    let names = |t: usize| {
        let keys: Vec<String> = (0..join.on.len())
            .map(|i| format!("{MARK_PREFIX}{t}_k{i}"))
            .collect();
        (format!("{MARK_PREFIX}{t}"), keys)
    };
    let (marker, keys) = (n..)
        .map(names)
        .find(|(marker, keys)| !taken.contains(marker) && keys.iter().all(|k| !taken.contains(k)))
        .expect("a free numbering");
    let key_column = |name: &str| Expr::Column(Column::new_unqualified(name));

    let (left_keys, right_keys): (Vec<Expr>, Vec<Expr>) = join.on.iter().cloned().unzip();
    let group = right_keys
        .into_iter()
        .zip(&keys)
        .map(|(key, name)| key.alias(name))
        .collect();
    let distinct = Aggregate::try_new(Arc::clone(&join.right), group, vec![])?;
    let mut marked: Vec<Expr> = keys.iter().map(|k| key_column(k)).collect();
    marked.push(lit(1i32).alias(&marker));
    let marked = Projection::try_new(marked, Arc::new(LogicalPlan::Aggregate(distinct)))?;

    let on = left_keys
        .into_iter()
        .zip(&keys)
        .map(|(left, name)| (left, key_column(name)))
        .collect();
    let left_join = Join::try_new(
        Arc::clone(&join.left),
        Arc::new(LogicalPlan::Projection(marked)),
        on,
        None,
        JoinType::Left,
        JoinConstraint::On,
        NullEquality::NullEqualsNothing,
    )?;

    let mark_index = join.schema.fields().len() - 1;
    let (mark_qualifier, mark_field) = join.schema.qualified_field(mark_index);
    let mut output: Vec<Expr> = join
        .left
        .schema()
        .iter()
        .map(|(qualifier, field)| Expr::Column(Column::new(qualifier.cloned(), field.name())))
        .collect();
    output.push(
        Expr::IsNotNull(Box::new(key_column(&marker)))
            .alias_qualified(mark_qualifier.cloned(), mark_field.name()),
    );
    let lowered = Projection::try_new(output, Arc::new(LogicalPlan::Join(left_join)))?;
    // The parents keep the LeftMark join's schema: the same names, types and nullability.
    let same = lowered.schema.fields().len() == join.schema.fields().len()
        && lowered
            .schema
            .iter()
            .zip(join.schema.iter())
            .all(|((q1, f1), (q2, f2))| {
                q1 == q2
                    && f1.name() == f2.name()
                    && f1.data_type() == f2.data_type()
                    && f1.is_nullable() == f2.is_nullable()
            });
    if !same {
        return plan_err!(
            "GQE's lowering of a mark join changed its schema from {} to {}",
            join.schema,
            lowered.schema
        );
    }
    Ok(LogicalPlan::Projection(lowered))
}

/// Refuses the analyzed `plan` (any depth) of a query with a mark join if a mark may come from an
/// IN subquery or an IN list with a subquery, or if a correlated subquery loses rows in
/// decorrelation ([`crate::semi_anti::correlated_unsound`]). IN subqueries that are a top-level
/// conjunct `x [NOT] IN (...)` or `NOT x IN (...)` of a filter are DataFusion's semi and anti
/// joins, not marks.
fn check_origins(plan: &LogicalPlan) -> Result<()> {
    let mut refused: Option<(String, &'static str)> = None;
    plan.apply_with_subqueries(|node| {
        // The top-level IN subqueries of a filter.
        let mut top_level: Vec<*const Expr> = vec![];
        if let LogicalPlan::Filter(filter) = node {
            for conjunct in split_conjunction(&filter.predicate) {
                let top = match conjunct {
                    Expr::Not(inner) => inner.as_ref(),
                    conjunct => conjunct,
                };
                if matches!(top, Expr::InSubquery(_)) {
                    top_level.push(top as *const Expr);
                }
            }
        }
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                let reason = match e {
                    Expr::InSubquery(_) if !top_level.contains(&(e as *const Expr)) => {
                        Some("an IN subquery inside an expression")
                    }
                    Expr::InList(list)
                        if list
                            .list
                            .iter()
                            .chain([list.expr.as_ref()])
                            .any(has_subquery) =>
                    {
                        Some("an IN list with a subquery")
                    }
                    Expr::InSubquery(i) => crate::semi_anti::correlated_unsound(&i.subquery),
                    Expr::Exists(x) => crate::semi_anti::correlated_unsound(&x.subquery),
                    _ => None,
                };
                if let Some(reason) = reason {
                    refused = Some((e.to_string(), reason));
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(if refused.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    match refused {
        Some((expr, reason)) if reason.starts_with("an IN") => plan_err!(
            "GQE plans a subquery inside an expression (a mark join) only for EXISTS and NOT \
             EXISTS, and this query has {reason} ({expr}): DataFusion's mark makes it false where \
             SQL makes it NULL"
        ),
        Some((expr, reason)) => plan_err!(
            "GQE does not plan a subquery inside an expression (a mark join) in a query with \
             {reason} ({expr}): decorrelation loses its rows"
        ),
        None => Ok(()),
    }
}

/// Whether `e` contains a subquery expression.
fn has_subquery(e: &Expr) -> bool {
    let mut found = false;
    let _ = e.apply(|x| {
        found = matches!(
            x,
            Expr::ScalarSubquery(_) | Expr::InSubquery(_) | Expr::Exists(_)
        );
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    found
}

/// The name of DataFusion's rule that decorrelates the subqueries of filters;
/// [`MarkExistsInExpressions`] runs right before it.
pub const DECORRELATE_PREDICATE_SUBQUERY: &str = "decorrelate_predicate_subquery";

/// F25b: plans every `[NOT] EXISTS (subquery)` in the expressions of a Projection, or in the
/// grouping or aggregate expressions of an Aggregate, as `[NOT] <alias>.mark` over a LeftMark join
/// of the node's input with the subquery, built as DataFusion's `decorrelate_predicate_subquery`
/// builds it for an EXISTS inside a filter expression (`PullUpCorrelatedExpr`, the subquery
/// aliased, its correlated columns qualified by the alias, the right side projected to the columns
/// of the join condition). The LeftMark keeps every input row once, so the node keeps its rows (a
/// Projection) or its groups and their rows (an Aggregate); it keeps its output names.
///
/// An EXISTS whose correlation cannot be pulled up, or whose join condition names a column of
/// neither side (a correlation to an outer query level), and every IN subquery stay as written
/// and fail as before. The LeftMark joins are checked and lowered by [`lower_left_marks`].
#[derive(Debug, Default)]
pub struct MarkExistsInExpressions;

impl MarkExistsInExpressions {
    pub fn new() -> Self {
        Self
    }
}

impl OptimizerRule for MarkExistsInExpressions {
    fn name(&self) -> &str {
        "gqe_mark_exists_in_expressions"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // The subqueries first, as DataFusion's rule does.
        let Transformed { data: plan, transformed: in_subqueries, .. } = plan
            .map_subqueries(|subquery| subquery.transform_down(|p| self.rewrite(p, config)))?;
        let has_exists = match &plan {
            LogicalPlan::Projection(p) => p.expr.iter().any(contains_exists),
            LogicalPlan::Aggregate(a) => {
                a.group_expr.iter().chain(&a.aggr_expr).any(contains_exists)
            }
            _ => false,
        };
        if !has_exists {
            return Ok(Transformed::new_transformed(plan, in_subqueries));
        }
        let preserver = NamePreserver::new(&plan);
        let alias = config.alias_generator();
        let mut marked = false;
        let mut mark = |e: Expr, input: &mut LogicalPlan| -> Result<Expr> {
            let saved = preserver.save(&e);
            let e = e
                .transform(|x| match x {
                    Expr::Exists(Exists { subquery, negated }) => {
                        match mark_join(input, &subquery.subquery, negated, alias)? {
                            Some((joined, mark)) => {
                                *input = joined;
                                marked = true;
                                Ok(Transformed::yes(mark))
                            }
                            None => Ok(Transformed::no(Expr::Exists(Exists { subquery, negated }))),
                        }
                    }
                    x => Ok(Transformed::no(x)),
                })?
                .data;
            Ok(saved.restore(e))
        };
        let rewritten = match plan {
            LogicalPlan::Projection(p) => {
                let mut input = Arc::unwrap_or_clone(p.input);
                let exprs =
                    p.expr.into_iter().map(|e| mark(e, &mut input)).collect::<Result<Vec<_>>>()?;
                LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(input))?)
            }
            LogicalPlan::Aggregate(a) => {
                let mut input = Arc::unwrap_or_clone(a.input);
                let group =
                    a.group_expr.into_iter().map(|e| mark(e, &mut input)).collect::<Result<Vec<_>>>()?;
                let aggr =
                    a.aggr_expr.into_iter().map(|e| mark(e, &mut input)).collect::<Result<Vec<_>>>()?;
                LogicalPlan::Aggregate(Aggregate::try_new(Arc::new(input), group, aggr)?)
            }
            _ => unreachable!("only a Projection or an Aggregate has an EXISTS here"),
        };
        Ok(if marked {
            Transformed::yes(rewritten)
        } else {
            Transformed::new_transformed(rewritten, in_subqueries)
        })
    }
}

/// Whether `e` has an EXISTS (not one inside a subquery's plan).
fn contains_exists(e: &Expr) -> bool {
    e.exists(|x| Ok(matches!(x, Expr::Exists(_)))).unwrap_or(false)
}

/// The LeftMark join of `left` with the EXISTS subquery `subquery` and the expression of its value,
/// as DataFusion's `mark_join` and `build_join` (decorrelate_predicate_subquery.rs, 52.5) build it
/// for an EXISTS; None if the correlation cannot be pulled up or the join condition names a column
/// of neither side.
fn mark_join(
    left: &LogicalPlan,
    subquery: &LogicalPlan,
    negated: bool,
    alias: &Arc<AliasGenerator>,
) -> Result<Option<(LogicalPlan, Expr)>> {
    let mut pull_up = PullUpCorrelatedExpr::new().with_exists_sub_query(true);
    let pulled = subquery.clone().rewrite(&mut pull_up)?.data;
    if !pull_up.can_pull_up {
        return Ok(None);
    }
    let name = alias.next("__correlated_sq");
    let right = LogicalPlanBuilder::from(pulled).alias(name.clone())?.build()?;
    let correlated: BTreeSet<Column> =
        pull_up.correlated_subquery_cols_map.values().flatten().cloned().collect();
    let qualified: Vec<Column> =
        correlated.iter().map(|c| Column::new(Some(name.clone()), &c.name)).collect();
    let map: HashMap<&Column, &Column> = correlated.iter().zip(qualified.iter()).collect();
    let condition = match conjunction(pull_up.join_filters) {
        Some(filter) => replace_col(filter, &map)?,
        None => lit(true),
    };
    let mut needed = HashSet::new();
    expr_to_columns(&condition, &mut needed)?;
    if needed.iter().any(|c| !left.schema().has_column(c) && !right.schema().has_column(c)) {
        return Ok(None);
    }
    let mut right_columns: Vec<(usize, Column)> = needed
        .into_iter()
        .filter_map(|c| right.schema().index_of_column(&c).ok().map(|i| (i, c)))
        .collect();
    right_columns.sort_by_key(|(i, _)| *i);
    let right = if right_columns.is_empty() {
        right
    } else {
        LogicalPlanBuilder::from(right)
            .project(right_columns.into_iter().map(|(_, c)| Expr::Column(c)))?
            .build()?
    };
    let joined = LogicalPlanBuilder::from(left.clone())
        .join_on(right, JoinType::LeftMark, Some(condition))?
        .build()?;
    let mark = Expr::Column(Column::new(Some(name), "mark"));
    Ok(Some((joined, if negated { Expr::Not(Box::new(mark)) } else { mark })))
}
