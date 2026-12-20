// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F23a: the sources of semi and anti joins with a non-numeric key.
//!
//! Since F23a GQE runs a left semi/anti join with a non-numeric key and a smaller left input as the
//! regular semi/anti hash join (`plan_join.cpp`; before, QEP failed: "mark join keys must be
//! numeric", Prod-DS query_28, query_63, query_68). That join is exactly SQL's EXISTS, NOT EXISTS,
//! a positive IN conjunct, INTERSECT or EXCEPT. DataFusion 52 emits the same joins for shapes
//! with other semantics (Codex F8 r6-r8; KNOWN-GQE-LIMITS B-27):
//!
//! - `x NOT IN (SELECT ...)`, and `(x IN (SELECT ...)) = FALSE` or `<> TRUE`, which its simplifier
//!   turns into NOT IN: an anti join without NULL awareness (Substrait has no null-aware anti
//!   join), so a NULL in the subquery or in `x` does not empty the result;
//! - an IN list with a subquery (`x NOT IN (CASE WHEN .. THEN (SELECT ..) END)`), which the
//!   simplifier turns into an IN subquery after any check of the written IN subqueries;
//! - INTERSECT ALL and EXCEPT ALL, a semi/anti join that ignores the right input's multiplicity;
//! - an IN or EXISTS subquery correlated with the outer query over an ungrouped aggregate or a
//!   grouping set without keys (GROUPING SETS (()), ROLLUP, CUBE) (one row
//!   also over an empty input, `count(*)` = 0), a LIMIT or a window: decorrelation groups or joins
//!   by the correlation key and loses that row or the limit.
//!
//! [`check_sources`] refuses a query whose written plan has one of these shapes (any IN subquery
//! that is not a positive top-level conjunct of a WHERE or HAVING clause counts) if any semi, anti
//! or mark join of its final plan has a key that is not an integer, a float or a boolean. Joins
//! with numeric keys keep the base behavior (the mark join, class B), and so do queries without
//! these shapes. The check is per query, so it also refuses such a query whose non-numeric join
//! the base ran with the larger input on the left (fail closed, Codex F8 r7 #3).

use datafusion::common::NullEquality;
use datafusion::common::Result;
use datafusion::common::plan_err;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{Expr, ExprSchemable, GroupingSet, JoinType, LogicalPlan};

/// The first shape of `written` (the plan before analysis and optimization) whose semi/anti join
/// has other semantics than DataFusion's plain semi/anti join, or `None`.
pub fn unsound_source(written: &LogicalPlan) -> Option<&'static str> {
    let mut found = None;
    let _ = written.apply_with_subqueries(|node| {
        // The positive IN subqueries that are top-level conjuncts of a WHERE or HAVING clause.
        let mut top_level: Vec<*const Expr> = vec![];
        if let LogicalPlan::Filter(filter) = node {
            for conjunct in split_conjunction(&filter.predicate) {
                if matches!(conjunct, Expr::InSubquery(i) if !i.negated) {
                    top_level.push(conjunct as *const Expr);
                }
            }
        }
        // INTERSECT ALL and EXCEPT ALL: a NULL-equal semi/anti join without the DISTINCT of
        // INTERSECT and EXCEPT, which ignores the multiplicity of the right input (Codex F23a r1).
        if let LogicalPlan::Join(join) = node {
            if matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
                && join.null_equality == NullEquality::NullEqualsNull
                && !matches!(join.left.as_ref(), LogicalPlan::Distinct(_))
            {
                found = Some("INTERSECT ALL or EXCEPT ALL");
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        node.apply_expressions(|e| {
            e.apply(|x| {
                let reason = match x {
                    Expr::InSubquery(i) if i.negated => Some("NOT IN (subquery)"),
                    Expr::InSubquery(_) if !top_level.contains(&(x as *const Expr)) => {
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
                    _ => None,
                };
                let reason = reason.or_else(|| match x {
                    Expr::InSubquery(i) => correlated_unsound(&i.subquery),
                    Expr::Exists(e) => correlated_unsound(&e.subquery),
                    _ => None,
                });
                if let Some(reason) = reason {
                    found = Some(reason);
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(if found.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    found
}

thread_local! {
    /// (the query of the current planning has no [`unsound_source`], a lineage tracer passed a
    /// semi or anti join) for the planning of the current thread ([`SoundSources`]).
    static PASS_THROUGH: std::cell::Cell<(bool, bool)> =
        const { std::cell::Cell::new((false, false)) };
}

/// F35 r2 (Codex review-f34r2-f35-r1): while it lives, the lineage tracers of F16/F22a/F31/F32/F34
/// (`decimal::source_at`, `rank::plain_source_at`, `rank::integer_source_at`) follow a LeftSemi or
/// LeftAnti join to its left input only if the planned query has no [`unsound_source`]: the
/// criterion by which [`check_sources`] admits a semi/anti join as the plain join that GQE runs.
/// A numeric join of a query with such a shape (NOT IN, a negated IN, a correlated subquery over
/// an ungrouped aggregate, ...) keeps the base behavior; no second admission path exists.
/// `validate::plan_for_gqe` holds it for each planning; without it no join is followed.
pub(crate) struct SoundSources {
    previous: (bool, bool),
}

impl SoundSources {
    /// For the planning of `written` (an EXPLAIN's input for an EXPLAIN).
    pub(crate) fn enter(written: &LogicalPlan) -> Self {
        let written = match written {
            LogicalPlan::Explain(explain) => explain.plan.as_ref(),
            other => other,
        };
        let sound = unsound_source(written).is_none();
        SoundSources {
            previous: PASS_THROUGH.with(|p| p.replace((sound, false))),
        }
    }
}

impl Drop for SoundSources {
    fn drop(&mut self) {
        PASS_THROUGH.with(|p| p.set(self.previous));
    }
}

/// Whether a lineage tracer may follow a LeftSemi or LeftAnti join to its left input
/// ([`SoundSources`]); if so, records that it did ([`passed_semi_anti`]).
pub(crate) fn pass_semi_anti() -> bool {
    PASS_THROUGH.with(|p| {
        let (sound, _) = p.get();
        if sound {
            p.set((true, true));
        }
        sound
    })
}

/// Whether a lineage tracer followed a semi or anti join in the current planning.
pub(crate) fn passed_semi_anti() -> bool {
    PASS_THROUGH.with(|p| p.get().1)
}

thread_local! {
    /// Whether [`refuse_after_semi_anti`] refused a lowering since [`take_refused`].
    static REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// F35 r4 (Codex review-f35-r3): the refusal of a failed F16/F22a/F32/F34 lowering (whose trigger
/// holds, `error` its reason) if a lineage tracer followed a semi or anti join in the current
/// planning: no fallback to another plan (`validate::gqe_plan` stops at [`take_refused`]).
/// Without such a traversal None: the caller's fallback stays as before F35.
pub(crate) fn refuse_after_semi_anti(
    error: &datafusion::error::DataFusionError,
) -> Option<datafusion::error::DataFusionError> {
    if !passed_semi_anti() {
        return None;
    }
    REFUSED.with(|r| r.set(true));
    Some(datafusion::error::DataFusionError::Plan(format!(
        "GQE does not support this use of exact sums whose lineage passes a semi or anti join \
         (a lowering failed, and the FLOAT64 sums of another plan are not DuckDB's): {error}"
    )))
}

/// Whether [`refuse_after_semi_anti`] refused a lowering since the last call; resets.
pub(crate) fn take_refused() -> bool {
    REFUSED.with(|r| r.replace(false))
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

/// Whether `group_expr` has a grouping set without keys: `GROUPING SETS (.., (), ..)`, ROLLUP or
/// CUBE. Such an aggregate returns a row also over an empty input, as an ungrouped one does
/// (Codex F23a r1 A1).
fn has_empty_grouping_set(group_expr: &[Expr]) -> bool {
    group_expr.iter().any(|e| match e {
        Expr::GroupingSet(GroupingSet::Rollup(_) | GroupingSet::Cube(_)) => true,
        Expr::GroupingSet(GroupingSet::GroupingSets(sets)) => sets.iter().any(|set| set.is_empty()),
        _ => false,
    })
}

/// The reason why the correlated subquery `subquery` loses rows in decorrelation, if it does.
pub(crate) fn correlated_unsound(
    subquery: &datafusion::logical_expr::Subquery,
) -> Option<&'static str> {
    if subquery.outer_ref_columns.is_empty() {
        return None;
    }
    let mut found = None;
    let _ = subquery.subquery.apply_with_subqueries(|node| {
        // F27: a node without an outer reference below it is the same for every outer row, and
        // decorrelation keeps it whole (a LIMIT inside a CTE that the correlated filter reads).
        if !has_outer_reference(node) {
            return Ok(TreeNodeRecursion::Jump);
        }
        found = match node {
            LogicalPlan::Aggregate(a)
                if a.group_expr.is_empty() || has_empty_grouping_set(&a.group_expr) =>
            {
                Some("a correlated subquery over an ungrouped aggregate")
            }
            LogicalPlan::Limit(_) => Some("a correlated subquery with a LIMIT"),
            LogicalPlan::Sort(s) if s.fetch.is_some() => Some("a correlated subquery with a LIMIT"),
            LogicalPlan::Window(_) => Some("a correlated subquery with a window"),
            _ => None,
        };
        Ok(if found.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    found
}

/// Whether `plan` or any plan below it, subqueries included, has an outer reference column.
fn has_outer_reference(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        let _ = node.apply_expressions(|e| {
            e.apply(|x| {
                found = matches!(x, Expr::OuterReferenceColumn(..));
                Ok(if found { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
            })
        });
        Ok(if found { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
    });
    found
}

/// The first semi, anti or mark join of `plan` with a key that is not an integer, a float or a
/// boolean, as text.
pub fn non_numeric_semi_anti_join(plan: &LogicalPlan) -> Option<String> {
    let mut found = None;
    let _ = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(join) = node {
            let semi_anti = matches!(
                join.join_type,
                JoinType::LeftSemi
                    | JoinType::LeftAnti
                    | JoinType::RightSemi
                    | JoinType::RightAnti
                    | JoinType::LeftMark
                    | JoinType::RightMark
            );
            if semi_anti {
                let numeric = |e: &Expr, schema| {
                    e.get_type(schema).is_ok_and(|t| {
                        t.is_integer()
                            || t.is_floating()
                            || t == datafusion::arrow::datatypes::DataType::Boolean
                    })
                };
                if let Some((l, r)) = join.on.iter().find(|(l, r)| {
                    !numeric(l, join.left.schema().as_ref())
                        || !numeric(r, join.right.schema().as_ref())
                }) {
                    found = Some(format!("{} join on {l} = {r}", join.join_type));
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// The expression that defines the output column `column` of `plan`, through projections,
/// subquery aliases and the schema-preserving filter, sort, limit and distinct, or `None`.
fn defining_expr(column: &Expr, plan: &LogicalPlan, depth: usize) -> Option<Expr> {
    if depth > 64 {
        return None;
    }
    let Expr::Column(c) = column else {
        return Some(column.clone());
    };
    let index = plan.schema().index_of_column(c).ok()?;
    match plan {
        LogicalPlan::Projection(p) => {
            let e = p.expr.get(index)?.clone().unalias_nested().data;
            match &e {
                Expr::Column(_) => defining_expr(&e, &p.input, depth + 1),
                _ => Some(e),
            }
        }
        LogicalPlan::SubqueryAlias(a) => {
            let (q, f) = a.input.schema().qualified_field(index);
            let inner = Expr::Column(datafusion::common::Column::new(q.cloned(), f.name()));
            defining_expr(&inner, &a.input, depth + 1)
        }
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(_) => {
            let input = plan.inputs()[0];
            defining_expr(column, input, depth + 1)
        }
        _ => Some(column.clone()),
    }
}

/// The first semi or anti join of `plan` with a key that is not an integer, a float or a boolean
/// and whose defining expression on either side reads no column (a constant), as text. Such a
/// key is projected over a read without columns, whose row-count-only output GQE's projection
/// cannot consume (build-075: project.cpp "input is not a column-bearing logical relation").
pub fn constant_non_numeric_key(plan: &LogicalPlan) -> Option<String> {
    let mut found = None;
    let _ = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(join) = node {
            let semi_anti = matches!(
                join.join_type,
                JoinType::LeftSemi | JoinType::LeftAnti | JoinType::RightSemi | JoinType::RightAnti
            );
            let numeric = |e: &Expr, schema| {
                e.get_type(schema).is_ok_and(|t| {
                    t.is_integer()
                        || t.is_floating()
                        || t == datafusion::arrow::datatypes::DataType::Boolean
                })
            };
            let constant = |e: &Expr, side: &LogicalPlan| {
                defining_expr(e, side, 0).is_none_or(|d| d.column_refs().is_empty())
            };
            if semi_anti
                && let Some((l, r)) = join.on.iter().find(|(l, r)| {
                    (!numeric(l, join.left.schema().as_ref())
                        || !numeric(r, join.right.schema().as_ref()))
                        && (constant(l, &join.left) || constant(r, &join.right))
                })
            {
                found = Some(format!("{} join on {l} = {r}", join.join_type));
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// Refuses the query of the written plan `written` (an EXPLAIN's input for an EXPLAIN) and the
/// final plan `plan` if `plan` has a [`constant_non_numeric_key`], or if [`unsound_source`] finds
/// a shape and `plan` has a [`non_numeric_semi_anti_join`].
pub fn check_sources(written: &LogicalPlan, plan: &LogicalPlan) -> Result<()> {
    let written = match written {
        LogicalPlan::Explain(explain) => explain.plan.as_ref(),
        other => other,
    };
    if let Some(join) = constant_non_numeric_key(plan) {
        return plan_err!(
            "GQE does not support a semi or anti join on a non-numeric key that is a constant \
             ({join}): its input reads no column, and GQE cannot project over a row count"
        );
    }
    let Some(join) = non_numeric_semi_anti_join(plan) else {
        return Ok(());
    };
    match unsound_source(written) {
        Some(shape) => plan_err!(
            "GQE does not support a semi or anti join on a non-numeric key in a query with {shape} \
             ({join}): GQE runs it as a plain semi or anti join, which ignores NULLs (NOT IN) and \
             the row of an aggregate over an empty input"
        ),
        None => Ok(()),
    }
}
