// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F48 piece 2, F16c (Prod-DS query_19): a filter comparison of DECIMAL SUMs scaled by a written
//! decimal literal, `X op c * Y` (also `c * X op Y`, `c1 * X op c2 * Y` and `X BETWEEN c1 * Y AND
//! c2 * Y`), computed exactly as an INT64 comparison of the scaled sums.
//!
//! DuckDB 1.5.6 computes `ss_item_rev BETWEEN 0.9 * cs_item_rev AND 1.1 * cs_item_rev` in
//! DECIMAL: `0.9` is DECIMAL(2,1), the SUMs DECIMAL(38,2), the products DECIMAL(38,3), compared
//! exactly. DataFusion reads `0.9` as the DOUBLE 0.9 (the campaign's session), and GQE computes
//! DECIMAL in FLOAT64, where `0.9 * 100.00` is 90.00000000000001: a tie decides differently. The
//! base refuses the comparison (a cast of the DOUBLE literal to DECIMAL).
//!
//! **Recognition (the written plan, before type coercion).** A conjunct of a filter whose operands
//! are each a column X or a product `c * X` / `X * c`, at least one a product, where
//! - c is a literal: a DECIMAL, or a DOUBLE, admitted only when the statement's written numerics
//!   are exact (`decimal::WrittenNumerics`: no exponent literal, no floating-point or DECIMAL
//!   cast or typed literal), so that every DOUBLE literal of the plan is a written decimal literal
//!   with at most 15 significant digits (`validate::check_statement_literals`), whose value is
//!   the shortest round-trip text of the DOUBLE (two decimals of at most 15 significant digits
//!   have distinct nearest DOUBLEs); c = P / 10^q exactly;
//! - X is a column followed through row-mapping nodes (`dependent_keys::atom`: bare columns of
//!   projections, aliases, filters, sorts, limits and INNER joins) to the output of an aggregate
//!   without grouping sets that is a plain `SUM(v)` of a stored DECIMAL source v of manifest
//!   precision p <= 15 and scale s (`decimal::source`, F16's sources).
//!
//! **Lowering.** Each such SUM gets two more outputs of its aggregate, K = `SUM(gqe_decimal_scale(v,
//! s))` (the exact INT64 A/10^s sum, F16) and n = `COUNT(v)`, carried as extra columns through the
//! nodes up to the filter; a projection above the filter restores its schema. With an operand
//! value P * K / 10^(q + s) (P = 1, q = 0 for a bare column) and E the larger exponent of the two
//! sides, `a op b` is `Ka * ma op Kb * mb`, ma = Pa * 10^(E - ea), mb likewise, each K wrapped in
//! `gqe_decimal_checked_sum(K, n, floor((2^63 - 1) / (B * |m|)))` with B = 10^p - 1: the check
//! fails the query unless n values of |A| <= B give |K * m| <= 2^63 - 1, so both products and the
//! sum are exact in INT64. `X BETWEEN L AND H` is `X >= L AND X <= H` (as DuckDB). A NULL SUM has a
//! NULL K (no values, or none but NULLs), so the comparison is NULL exactly where DuckDB's is.
//!
//! Every other comparison keeps the base path (and its refusal).

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, Result, ScalarValue, plan_err};
use datafusion::logical_expr::expr::{AggregateFunction, Between};
use datafusion::logical_expr::utils::{conjunction, split_conjunction};
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, Expr, Filter, LogicalPlan, Operator, Projection, SubqueryAlias, lit,
};

use crate::decimal::{Source, WrittenNumerics};

/// The name prefixes of the carried scaled sum and count.
const K_PREFIX: &str = "__gqe_f48_k_";
const N_PREFIX: &str = "__gqe_f48_n_";

/// The written plan with its scaled DECIMAL SUM comparisons lowered (module documentation).
pub fn lower_scaled_comparisons(
    plan: LogicalPlan,
    numerics: WrittenNumerics,
) -> Result<LogicalPlan> {
    let mut next = 0usize;
    plan.transform_up_with_subqueries(|node| match node {
        LogicalPlan::Filter(filter) => lower_filter(filter, numerics, &mut next),
        node => Ok(Transformed::no(node)),
    })
    .map(|t| t.data)
}

/// A recognized operand: the SUM at (path, index) below the filter, its source and the literal
/// c = p / 10^q.
#[derive(Clone, Debug)]
struct Operand {
    path: Vec<usize>,
    index: usize,
    source: Source,
    p: i128,
    q: u32,
}

/// The value P / 10^q of a literal, or None.
fn literal(e: &Expr, numerics: WrittenNumerics) -> Option<(i128, u32)> {
    match crate::decimal::strip_alias(e) {
        Expr::Literal(ScalarValue::Decimal128(Some(v), _, s), _) if *s >= 0 => {
            Some((*v, u32::try_from(*s).ok()?))
        }
        Expr::Literal(ScalarValue::Float64(Some(v)), _) if numerics.exact && v.is_finite() => {
            decimal_text(&format!("{v}"))
        }
        _ => None,
    }
}

/// P and q of a plain decimal text (`-12.5`) with at most 15 significant digits and scale.
fn decimal_text(text: &str) -> Option<(i128, u32)> {
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (whole, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    let digits = format!("{whole}{frac}");
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if digits.trim_start_matches('0').len() > 15 || frac.len() > 15 {
        return None;
    }
    let p: i128 = digits.parse().ok()?;
    Some((if negative { -p } else { p }, frac.len() as u32))
}

/// The SUM of a stored DECIMAL that column `c` of `input` is (module documentation).
fn sum_column(input: &LogicalPlan, c: &Column) -> Option<(Vec<usize>, usize, Source)> {
    let index = input.schema().index_of_column(c).ok()?;
    let (path, at) = crate::dependent_keys::atom(input, &mut vec![], index, 0)?;
    let LogicalPlan::Aggregate(a) = crate::dependent_keys::node_at(input, &path)? else {
        return None;
    };
    if a.group_expr.iter().any(|e| matches!(e, Expr::GroupingSet(_))) {
        return None;
    }
    let Expr::AggregateFunction(f) =
        crate::decimal::strip_alias(a.aggr_expr.get(at.checked_sub(a.group_expr.len())?)?)
    else {
        return None;
    };
    if !crate::decimal::is_plain_sum(f) {
        return None;
    }
    let source = crate::decimal::source(&f.params.args[0], &a.input, 0)?;
    Some((path, at, source))
}

/// An operand `X` or `c * X` / `X * c` over `input`, and whether it is a product.
fn operand(
    e: &Expr,
    input: &LogicalPlan,
    numerics: WrittenNumerics,
) -> Option<(Operand, bool)> {
    let make = |c: &Column, (p, q): (i128, u32)| {
        let (path, index, source) = sum_column(input, c)?;
        Some(Operand {
            path,
            index,
            source,
            p,
            q,
        })
    };
    match crate::decimal::strip_alias(e) {
        Expr::Column(c) => Some((make(c, (1, 0))?, false)),
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Multiply,
            right,
        }) => {
            let (c, l) = match (left.as_ref(), right.as_ref()) {
                (Expr::Column(c), other) | (other, Expr::Column(c)) => {
                    (c, literal(other, numerics)?)
                }
                _ => return None,
            };
            Some((make(c, l)?, true))
        }
        _ => None,
    }
}

/// A recognized comparison: (a, op, b).
type Comparison = (Operand, Operator, Operand);

/// The comparisons of `conjunct` if it is one of the recognized shapes.
fn comparisons(
    conjunct: &Expr,
    input: &LogicalPlan,
    numerics: WrittenNumerics,
) -> Option<Vec<Comparison>> {
    let pair = |a: &Expr, op: Operator, b: &Expr| {
        let (a, pa) = operand(a, input, numerics)?;
        let (b, pb) = operand(b, input, numerics)?;
        (pa || pb).then_some((a, op, b))
    };
    match crate::decimal::strip_alias(conjunct) {
        Expr::BinaryExpr(BinaryExpr { left, op, right })
            if matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            ) =>
        {
            Some(vec![pair(left, *op, right)?])
        }
        Expr::Between(Between {
            expr,
            negated: false,
            low,
            high,
        }) => Some(vec![
            pair(expr, Operator::GtEq, low)?,
            pair(expr, Operator::LtEq, high)?,
        ]),
        _ => None,
    }
}

/// The carried K and n columns of each SUM (path, index).
type Carried = HashMap<(Vec<usize>, usize), (Column, Column)>;

fn lower_filter(
    filter: Filter,
    numerics: WrittenNumerics,
    next: &mut usize,
) -> Result<Transformed<LogicalPlan>> {
    let input_arc = filter.input.clone();
    let input = input_arc.as_ref();
    let conjuncts: Vec<Expr> = split_conjunction(&filter.predicate)
        .into_iter()
        .cloned()
        .collect();
    let found: Vec<Option<Vec<Comparison>>> = conjuncts
        .iter()
        .map(|c| comparisons(c, input, numerics))
        .collect();
    if found.iter().all(Option::is_none) {
        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
    }
    // Every SUM once, with its source.
    let mut wanted: Vec<(Vec<usize>, usize, Source, usize)> = vec![];
    for (a, _, b) in found.iter().flatten().flatten() {
        for o in [a, b] {
            if !wanted
                .iter()
                .any(|(p, i, ..)| *p == o.path && *i == o.index)
            {
                *next += 1;
                wanted.push((o.path.clone(), o.index, o.source, *next));
            }
        }
    }
    // A node that cannot carry the sums: the filter keeps the base path.
    let Ok((carried_input, columns)) = carry(input, &wanted) else {
        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
    };
    let mut carried: Carried = HashMap::new();
    for (path, index, _, id) in &wanted {
        carried.insert((path.clone(), *index), columns[id].clone());
    }
    let mut lowered = vec![];
    for (conjunct, found) in conjuncts.into_iter().zip(found) {
        match found {
            None => lowered.push(conjunct),
            Some(comparisons) => {
                for (a, op, b) in comparisons {
                    match comparison(&a, op, &b, &carried) {
                        Some(e) => lowered.push(e),
                        // A literal too large for INT64: the conjunct keeps the base path.
                        None => return Ok(Transformed::no(LogicalPlan::Filter(filter))),
                    }
                }
            }
        }
    }
    let original = filter.input.schema().clone();
    let predicate = conjunction(lowered).expect("at least one conjunct");
    let lowered = LogicalPlan::Filter(Filter::try_new(predicate, Arc::new(carried_input))?);
    let exprs = original
        .iter()
        .map(|(q, f)| Expr::Column(Column::new(q.cloned(), f.name())))
        .collect();
    Ok(Transformed::yes(LogicalPlan::Projection(
        Projection::try_new_with_schema(exprs, Arc::new(lowered), original)?,
    )))
}

/// The exact INT64 form of `a op b` (module documentation), or None if a multiplier or a count
/// limit leaves INT64.
fn comparison(a: &Operand, op: Operator, b: &Operand, carried: &Carried) -> Option<Expr> {
    let ea = a.q + a.source.scale;
    let eb = b.q + b.source.scale;
    let e = ea.max(eb);
    let side = |o: &Operand, eo: u32| -> Option<Expr> {
        let m = o.p.checked_mul(10i128.checked_pow(e - eo)?)?;
        let m = i64::try_from(m).ok()?;
        let bound = o.source.bound().checked_mul(m.unsigned_abs() as u128)?;
        let limit = match bound {
            0 => i64::MAX,
            b => i64::try_from((i64::MAX as u128) / b).ok()?,
        };
        if limit == 0 {
            return None;
        }
        let (k, n) = carried.get(&(o.path.clone(), o.index))?;
        let k = crate::decimal::call(
            crate::decimal::CHECKED_SUM,
            vec![Expr::Column(k.clone()), Expr::Column(n.clone()), lit(limit)],
        );
        Some(match m {
            1 => k,
            m => k * lit(m),
        })
    };
    Some(Expr::BinaryExpr(BinaryExpr::new(
        Box::new(side(a, ea)?),
        op,
        Box::new(side(b, eb)?),
    )))
}

/// `plan` with the scaled sum K and count n of each wanted SUM (path, index, source, id) as extra
/// output columns, and those columns by id.
fn carry(
    plan: &LogicalPlan,
    wanted: &[(Vec<usize>, usize, Source, usize)],
) -> Result<(LogicalPlan, HashMap<usize, (Column, Column)>)> {
    if wanted.is_empty() {
        return Ok((plan.clone(), HashMap::new()));
    }
    let below = |step: usize| -> Vec<(Vec<usize>, usize, Source, usize)> {
        wanted
            .iter()
            .filter(|(p, ..)| p.first() == Some(&step))
            .map(|(p, i, s, id)| (p[1..].to_vec(), *i, *s, *id))
            .collect()
    };
    match plan {
        LogicalPlan::Aggregate(a) if wanted.iter().all(|(p, ..)| p.is_empty()) => {
            let mut aggr_expr = a.aggr_expr.clone();
            let mut columns = HashMap::new();
            for (_, index, source, id) in wanted {
                let Expr::AggregateFunction(AggregateFunction { params, .. }) =
                    crate::decimal::strip_alias(&a.aggr_expr[index - a.group_expr.len()])
                else {
                    return plan_err!("F48: not a SUM");
                };
                let v = params.args[0].clone();
                let (k, n) = (format!("{K_PREFIX}{id}"), format!("{N_PREFIX}{id}"));
                aggr_expr.push(
                    datafusion::functions_aggregate::expr_fn::sum(crate::decimal::scale(
                        v.clone(),
                        source.scale,
                    ))
                    .alias(&k),
                );
                aggr_expr.push(datafusion::functions_aggregate::expr_fn::count(v).alias(&n));
                columns.insert(*id, (Column::from_name(k), Column::from_name(n)));
            }
            let aggregate =
                Aggregate::try_new(a.input.clone(), a.group_expr.clone(), aggr_expr)?;
            Ok((LogicalPlan::Aggregate(aggregate), columns))
        }
        LogicalPlan::Projection(p) => {
            let (input, columns) = carry(&p.input, &below(0))?;
            let mut exprs = p.expr.clone();
            let mut ids: Vec<&usize> = columns.keys().collect();
            ids.sort();
            for id in ids {
                let (k, n) = &columns[id];
                exprs.push(Expr::Column(k.clone()));
                exprs.push(Expr::Column(n.clone()));
            }
            let projection = Projection::try_new(exprs, Arc::new(input))?;
            Ok((LogicalPlan::Projection(projection), columns))
        }
        LogicalPlan::SubqueryAlias(s) => {
            let (input, columns) = carry(&s.input, &below(0))?;
            let alias = SubqueryAlias::try_new(Arc::new(input), s.alias.clone())?;
            let columns = columns
                .into_iter()
                .map(|(id, (k, n))| {
                    let requalify = |c: Column| Column::new(Some(s.alias.clone()), c.name);
                    (id, (requalify(k), requalify(n)))
                })
                .collect();
            Ok((LogicalPlan::SubqueryAlias(alias), columns))
        }
        LogicalPlan::Filter(_) | LogicalPlan::Sort(_) | LogicalPlan::Limit(_) => {
            let (input, columns) = carry(plan.inputs()[0], &below(0))?;
            let rebuilt = plan.with_new_exprs(plan.expressions(), vec![input])?;
            Ok((rebuilt, columns))
        }
        LogicalPlan::Join(j) => {
            let (left, mut columns) = carry(&j.left, &below(0))?;
            let (right, right_columns) = carry(&j.right, &below(1))?;
            columns.extend(right_columns);
            let rebuilt = plan.with_new_exprs(plan.expressions(), vec![left, right])?;
            Ok((rebuilt, columns))
        }
        _ => plan_err!("F48: cannot carry a scaled sum through {}", plan.display()),
    }
}
