// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! build-095 (SNB bi-15a/b ran out of device memory on build-094b): a semi or anti join whose
//! condition reads columns of one input of an INNER join below it filters that input instead.
//!
//! DataFusion decorrelates `EXISTS`, `NOT EXISTS`, `IN` and `NOT IN` into semi and anti joins
//! above the joins of the query's FROM clause, and GQE keeps the written join order. bi-15's `mm`
//! (`FROM Person_knows_Person pp, Message msg, Message reply WHERE pp.person1id =
//! msg.creatorpersonid AND ... AND EXISTS (... f.id = msg.containerforumid) AND EXISTS (... f.id =
//! reply.containerforumid)`) thus built `pp JOIN msg` (3.9 billion rows on the SNB data) before the
//! forum filter keeps 20,255 of 26.5 million messages (pool exhausted at an 11.2 GiB allocation).
//!
//! A semi (anti) join keeps a row of its input iff some (no) row of its right input satisfies the
//! condition with it. When every input column the condition reads comes from one input X of an
//! INNER join, that decision depends on the X part of the row only, so the INNER join of the kept X
//! rows returns the same rows: each X row appears in the INNER join's output as often as before or
//! not at all, and its partner rows are unchanged. The same holds below a projection of bare
//! columns (the semi join's input columns pass through it unchanged). The rule repeats down the
//! chosen input, so a semi join reaches the scan it filters. NULL semantics are the condition's
//! own: it compares the same values per row. Anything else keeps its plan: a condition that reads
//! no input column, columns of both inputs or a column that both inputs resolve, an outer join (its NULL padding would meet the
//! condition after the join), mark joins (crate::left_mark).

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, Result};
use datafusion::logical_expr::{Expr, Join, JoinType, LogicalPlan, Projection};

/// Every semi and anti join of `plan` (subqueries included) over one input of an INNER join is
/// moved onto that input (module documentation).
pub fn push_semi_joins(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(plan
        .transform_up_with_subqueries(|node| match node {
            LogicalPlan::Join(semi)
                if matches!(semi.join_type, JoinType::LeftSemi | JoinType::LeftAnti) =>
            {
                match push(&semi)? {
                    Some(pushed) => Ok(Transformed::yes(pushed)),
                    None => Ok(Transformed::no(LogicalPlan::Join(semi))),
                }
            }
            node => Ok(Transformed::no(node)),
        })?
        .data)
}

/// The input columns that the condition of the semi or anti join `semi` reads.
fn read_columns(semi: &Join) -> Vec<Column> {
    let input = semi.left.schema();
    let mut read: Vec<Column> = vec![];
    for (l, _) in &semi.on {
        read.extend(l.column_refs().into_iter().cloned());
    }
    if let Some(filter) = &semi.filter {
        read.extend(
            filter
                .column_refs()
                .into_iter()
                .filter(|c| input.has_column(c))
                .cloned(),
        );
    }
    read
}

/// `semi` with `input` as its input.
fn over(semi: &Join, input: Arc<LogicalPlan>) -> Result<Join> {
    Join::try_new(
        input,
        Arc::clone(&semi.right),
        semi.on.clone(),
        semi.filter.clone(),
        semi.join_type,
        semi.join_constraint,
        semi.null_equality,
    )
}

/// The plan of `semi` moved below its input (an INNER join, through projections of bare
/// columns), or `None` if it stays.
fn push(semi: &Join) -> Result<Option<LogicalPlan>> {
    let read = read_columns(semi);
    if read.is_empty() {
        return Ok(None);
    }
    match semi.left.as_ref() {
        LogicalPlan::Projection(projection)
            if projection.expr.iter().all(|e| matches!(e, Expr::Column(_))) =>
        {
            let below = over(semi, Arc::clone(&projection.input))?;
            let Some(pushed) = push(&below)? else {
                return Ok(None);
            };
            Ok(Some(LogicalPlan::Projection(Projection::try_new(
                projection.expr.clone(),
                Arc::new(pushed),
            )?)))
        }
        LogicalPlan::Join(inner) if inner.join_type == JoinType::Inner => {
            // Every read column must resolve in exactly one of the two inputs (review of 34c3bba:
            // a column that both inputs could resolve keeps the semi join above the join).
            let reads = |side: &LogicalPlan| read.iter().all(|c| side.schema().has_column(c));
            let (left, right) = match (reads(&inner.left), reads(&inner.right)) {
                (true, false) => (filtered(semi, &inner.left)?, Arc::clone(&inner.right)),
                (false, true) => (Arc::clone(&inner.left), filtered(semi, &inner.right)?),
                _ => return Ok(None),
            };
            Ok(Some(LogicalPlan::Join(Join::try_new(
                left,
                right,
                inner.on.clone(),
                inner.filter.clone(),
                inner.join_type,
                inner.join_constraint,
                inner.null_equality,
            )?)))
        }
        _ => Ok(None),
    }
}

/// `input` filtered by `semi`, moved further down where it can be.
fn filtered(semi: &Join, input: &Arc<LogicalPlan>) -> Result<Arc<LogicalPlan>> {
    let below = over(semi, Arc::clone(input))?;
    Ok(Arc::new(match push(&below)? {
        Some(pushed) => pushed,
        None => LogicalPlan::Join(below),
    }))
}
