// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F27 (SNB bi-15a/b, `path ... LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND
//! greatest(...) = mm.dst`): the computed equality keys of an outer, semi or anti join.
//!
//! GQE's join analysis (src/optimizer/utility.cpp `analyze_join_condition`) takes an equality as
//! a hash key only between bare columns of the two inputs; any other equality stays a residual
//! predicate, and the keyless broadcast join that evaluates a residual takes INNER joins only
//! ("keyless broadcast joins require an inner predicate", F43 r2 RejectsComputedKeyLeftJoins).
//! [`lower_join_keys`] gives such a join bare-column keys: below the join, each input gains a
//! projection of its columns and of its computed keys (`__gqe_join_key_<n>`); the join compares
//! those columns with the same null policy; above it, a projection restores the join's output
//! columns. A key is a deterministic function of its own input's row, so every row pair that
//! matches, and every row that finds no match, is the same as in the written join; the padding
//! NULLs of an outer join fall on the input's columns as before (the key columns are dropped).
//!
//! A computed floating-point or DECIMAL key is refused (bit equality is not DuckDB's: -0.0, NaN).
//!
//! INNER joins keep their plan (a computed INNER key is evaluated by the conditional join), as
//! do mark joins (lowered by crate::left_mark). A join with a volatile key keeps its plan, and its
//! refusal on the server.

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, Result, plan_err};
use datafusion::logical_expr::{
    Expr, ExprSchemable, Join, JoinConstraint, JoinType, LogicalPlan, Projection,
};

/// Every non-INNER join of `plan` (subqueries included) with bare-column keys (module
/// documentation).
pub fn lower_join_keys(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mut next = 0usize;
    Ok(plan
        .transform_up_with_subqueries(|node| match node {
            // A join with a computed floating-point or DECIMAL key keeps its plan: the guard's
            // policies refuse it first where they apply (a FULL join's conditions, STDDEV), and
            // [`refuse_inexact_keys`] after every other check.
            LogicalPlan::Join(join) if computed(&join) && inexact_key(&join)?.is_none() => {
                lower(join, &mut next).map(Transformed::yes)
            }
            node => Ok(Transformed::no(node)),
        })?
        .data)
}

/// The first computed floating-point or DECIMAL key of `join`, with its type.
fn inexact_key(join: &Join) -> Result<Option<(Expr, DataType)>> {
    for (l, r) in &join.on {
        for (key, input) in [(l, &join.left), (r, &join.right)] {
            if matches!(key, Expr::Column(_)) {
                continue;
            }
            let t = key.get_type(input.schema())?;
            if t.is_floating() || matches!(t, DataType::Decimal128(..) | DataType::Decimal256(..)) {
                return Ok(Some((key.clone(), t)));
            }
        }
    }
    Ok(None)
}

/// F27e review: a computed floating-point or DECIMAL key of an outer, semi or anti join (any
/// depth of `plan`) is refused. A hash join compares bits, where DuckDB takes -0.0 as 0.0 and NaN
/// as equal to NaN (and GQE may hold a DECIMAL as FLOAT64). Called after every other check.
pub fn refuse_inexact_keys(plan: &LogicalPlan) -> Result<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    let mut refusal = None;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(join) = node
            && computed(join)
            && let Some((key, t)) = inexact_key(join)?
        {
            refusal = Some(format!(
                "GQE does not compute the {t} key {key} of a {} join: its hash join compares \
                 bits, where DuckDB takes -0.0 as 0.0 and NaN as equal to NaN",
                join.join_type
            ));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match refusal {
        Some(why) => plan_err!("{why}"),
        None => Ok(()),
    }
}

fn computed(join: &Join) -> bool {
    !matches!(
        join.join_type,
        JoinType::Inner | JoinType::LeftMark | JoinType::RightMark
    ) && join
        .on
        .iter()
        .any(|(l, r)| !matches!(l, Expr::Column(_)) || !matches!(r, Expr::Column(_)))
        && join
            .on
            .iter()
            .all(|(l, r)| !l.is_volatile() && !r.is_volatile())
}

fn columns(plan: &LogicalPlan) -> Vec<Expr> {
    plan.schema()
        .iter()
        .map(|(qualifier, field)| Expr::Column(Column::new(qualifier.cloned(), field.name())))
        .collect()
}

fn lower(join: Join, next: &mut usize) -> Result<LogicalPlan> {
    let mut left = columns(&join.left);
    let mut right = columns(&join.right);
    let mut key = |e: Expr, exprs: &mut Vec<Expr>| -> Expr {
        if matches!(e, Expr::Column(_)) {
            return e;
        }
        let name = format!("__gqe_join_key_{next}");
        *next += 1;
        exprs.push(e.alias(name.as_str()));
        Expr::Column(Column::new_unqualified(name))
    };
    let mut on = Vec::with_capacity(join.on.len());
    for (l, r) in join.on.iter().cloned() {
        let l = key(l, &mut left);
        let r = key(r, &mut right);
        on.push((l, r));
    }
    let output = columns(&LogicalPlan::Join(join.clone()));
    let left = Arc::new(LogicalPlan::Projection(Projection::try_new(
        left,
        join.left.clone(),
    )?));
    let right = Arc::new(LogicalPlan::Projection(Projection::try_new(
        right,
        join.right.clone(),
    )?));
    let lowered = Join::try_new(
        left,
        right,
        on,
        join.filter.clone(),
        join.join_type,
        // The output projection keeps the written columns; a USING join's keys are now the
        // projected columns, which the Substrait producer takes only as ON keys.
        JoinConstraint::On,
        join.null_equality,
    )?;
    Ok(LogicalPlan::Projection(Projection::try_new(
        output,
        Arc::new(LogicalPlan::Join(lowered)),
    )?))
}
