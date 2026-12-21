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
//! INNER joins keep their plan (a computed INNER key is evaluated by the conditional join), as
//! do mark joins (lowered by crate::left_mark). A join with a volatile key keeps its plan, and its
//! refusal on the server.

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, Result};
use datafusion::logical_expr::{Expr, Join, JoinType, LogicalPlan, Projection};

/// Every non-INNER join of `plan` (subqueries included) with bare-column keys (module
/// documentation).
pub fn lower_join_keys(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mut next = 0usize;
    Ok(plan
        .transform_up_with_subqueries(|node| match node {
            LogicalPlan::Join(join) if computed(&join) => {
                lower(join, &mut next).map(Transformed::yes)
            }
            node => Ok(Transformed::no(node)),
        })?
        .data)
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
        join.join_constraint,
        join.null_equality,
    )?;
    Ok(LogicalPlan::Projection(Projection::try_new(
        output,
        Arc::new(LogicalPlan::Join(lowered)),
    )?))
}
