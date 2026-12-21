// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F43c (experiment/design/F43-HARD-SINGLES.md, Prod-DS query_5): where a STDDEV result may go.
//!
//! GQE's two-pass STDDEV differs from DuckDB's Welford update in the last bits, and DuckDB's own
//! STDDEV_SAMP depends on its thread count. A result compared at rel 1e-6 is unaffected, but a
//! comparison, a sort, a grouping or a join over the value can decide differently. The final plan
//! is checked against an allowlist ([`check`]) and the admitted decisions get run-time checks
//! ([`lower`]):
//!
//! - A *derived value* of a STDDEV source s is s, `CAST(d AS DOUBLE)`, `d / x` of a derived value
//!   d and a *divisor* x of s's aggregate, or a CASE whose operand and conditions read no derived
//!   value and whose results are derived values of s or read none (query_5's `CASE mean WHEN 0
//!   THEN NULL ELSE CAST(stdev AS DOUBLE) / CAST(mean AS DOUBLE) END`). Projections may compute
//!   them; every other computation that reads one is refused (a sum or difference could cancel the
//!   last bits). A divisor (r1) is an exact or correctly rounded value of the same aggregate, so
//!   that the quotient adds one rounding: a COUNT, a SUM or AVG of an INTEGER (Int8/16/32) column,
//!   or an INTEGER group key, through DOUBLE casts. A DOUBLE or DECIMAL SUM, a computed divisor
//!   and a value of another aggregate (the other side of a join) are refused.
//! - A filter may compare a derived value with a finite non-zero literal c (`<`, `<=`, `>`, `>=`,
//!   in a conjunction): the value is wrapped in `gqe_margin_check(d, n, mean, sd, c, MARGIN)`
//!   with the companions of its source's group, which [`lower`] adds to the aggregate (or reuses)
//!   and carries through projections, joins, aliases, sorts and limits: n = COUNT(*), mean = AVG
//!   of the argument, sd = the STDDEV. The check fails the query (no result) where |d - c| <=
//!   MARGIN * |c| or d is NaN, and then where the group has 2^22 rows or more or the bound
//!   [`error_bound`]`(n, mean, sd)` on the two engines' relative difference exceeds MARGIN / 2.
//!   Equality, a zero literal and a disjunction are refused.
//! - A sort may order by a derived value after a non-empty leading run of exact keys (integer,
//!   DATE, TIMESTAMP, VARCHAR or BOOLEAN columns that read none): a window counts the rows that
//!   share the run (NULL keys share it as one value), and `gqe_tie_check` fails the query if any
//!   count exceeds 1. Then the run alone orders the rows, and the derived key never decides.
//! - Only a STDDEV of an INTEGER column (Int8/16/32) makes derived values. Any other STDDEV (F19a's
//!   log returns) stays an output: bare columns of it may pass projections, joins, aliases, limits
//!   and sorts on other keys, nothing may read it.
//! - Joins may pass derived values through (inner joins; semi and anti joins on their left side)
//!   but not compare them; aliases and limits pass them through. This widens F19a r2, which let a
//!   STDDEV output pass no join: a join copies values, and a compared copy is checked as above.
//!   Aggregates, windows, DISTINCT, unions and every other node over a derived value are refused,
//!   as are subqueries whose outer references read one (r1) and STDDEV in a subquery
//!   (`guard::stddev_in_subquery`).
//!
//! The bound (r1; derivation in the design note): DuckDB's Welford update and GQE's two-pass
//! evaluation each compute the sample variance of n values with condition number kappa (kappa^2 =
//! sum x^2 / sum (x - mean)^2 = 1 + n mean^2 / ((n - 1) sd^2)) to a relative error of at most
//! about 2 n kappa u + n^2 kappa^2 u^2 (Chan, Golub and LeVeque 1983; Higham, Accuracy and
//! Stability, section 1.9); the square root halves it, the cast, division and CASE add at most 2 u.
//! B = (8 n kappa + 16) u + 2 n^2 kappa^2 u^2 covers the sum of both engines' errors with a factor
//! of at least 2 (K = 8 in the review's form K n (1 + 1/|c|) eps: kappa <= 1 + sqrt(n / (n - 1)) /
//! |cov| <= 1 + 1.5 / |cov| for a coefficient cov = sd / mean, which is near c where it matters).
//! Below 2^22 rows every INTEGER sum is exact in DOUBLE, so the mean is
//! correctly rounded in both engines and the divisors are exact or correctly rounded. With a
//! margin of 1e-9 the check admits B up to 5e-10. Every group that reaches the comparison is
//! checked: query_5's 6.12 million groups (4 or 5 rows) have B of at most 7.6e-12 (mean 880, sd
//! 0.58, kappa 1.7e3), 66 times below; its coefficients near the literal 1 (kappa about 1.5) about
//! 8e-15. The margin itself stays 1e-9: 3.5e4 times the
//! largest relative difference measured on query_5's 6.12 million groups (2.85e-14, DuckDB at 1, 8
//! and 32 threads and a two-pass DOUBLE evaluation); query_5's closest group to its literal 1 has
//! |cov - 1| = 4.4e-6, far outside it.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::array::{Array, Float64Array, Int64Array};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, ScalarValue, exec_err, plan_err};
use datafusion::functions_aggregate::expr_fn::{avg, count};
use datafusion::logical_expr::expr::{ScalarFunction, WindowFunction};
use datafusion::logical_expr::{
    BinaryExpr, ColumnarValue, Expr, ExprFunctionExt, ExprSchemable, Filter, JoinType, LogicalPlan,
    Operator, Projection, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
    Window, WindowFunctionDefinition, cast, lit,
};

/// The comparison margin's run-time check (GQE: `margin_check`).
pub const MARGIN_CHECK: &str = "gqe_margin_check";
/// The sort's run-time check (GQE: `tie_check`).
pub const TIE_CHECK: &str = "gqe_tie_check";
/// The relative comparison margin (module documentation).
pub const MARGIN: f64 = 1e-9;

/// The name of the tie count column below a checked sort.
const TIES: &str = "__gqe_f43_ties";

/// DOUBLE's unit roundoff u = 2^-53.
pub const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// The rows of a group below which every sum of its INTEGER values (|x| < 2^31) in DOUBLE is
/// exact (2^22 rows: every partial sum stays below 2^53); [`MARGIN_CHECK`] fails at or above it.
pub const MAX_ROWS: i64 = 1 << 22;

/// The smallest margin [`MARGIN_CHECK`] takes: 2^-48 = 32 u, twice the bound of an exact zero.
pub const MIN_MARGIN: f64 = 32.0 * UNIT_ROUNDOFF;

/// The bound B(n, mean, sd) on the relative difference between GQE's and DuckDB's value of a
/// derived value of a STDDEV_SAMP over a group of n rows of mean `mean` and standard deviation
/// `sd` (module documentation): `(8 n kappa + 16) u + 2 n^2 kappa^2 u^2` with the condition number
/// `kappa^2 = 1 + n mean^2 / ((n - 1) sd^2)`; 16 u when sd is 0 (both engines then compute 0
/// exactly) or n < 2 (NULL), which every admitted margin (at least [`MIN_MARGIN`]) admits. GQE's
/// `margin_check` evaluates the same expression in the same order.
pub fn error_bound(n: f64, mean: f64, sd: f64) -> f64 {
    let u = UNIT_ROUNDOFF;
    if n < 2.0 || sd.is_nan() || sd <= 0.0 {
        return 16.0 * u;
    }
    let kappa2 = 1.0 + n * mean * mean / ((n - 1.0) * sd * sd);
    (8.0 * n * kappa2.sqrt() + 16.0) * u + 2.0 * n * n * kappa2 * u * u
}

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        e => e,
    }
}

fn strip_double_casts(e: &Expr) -> &Expr {
    match strip_alias(e) {
        Expr::Cast(cast) if cast.data_type == DataType::Float64 => strip_double_casts(&cast.expr),
        e => e,
    }
}

/// `e` without casts to DOUBLE or BIGINT (exact for the INTEGER columns below them).
fn strip_widening_casts(e: &Expr) -> &Expr {
    match strip_alias(e) {
        Expr::Cast(cast) if matches!(cast.data_type, DataType::Float64 | DataType::Int64) => {
            strip_widening_casts(&cast.expr)
        }
        e => e,
    }
}

fn is_stddev_aggregate(e: &Expr) -> bool {
    matches!(strip_alias(e), Expr::AggregateFunction(f)
        if matches!(f.func.name(), "stddev" | "stddev_samp" | "stddev_pop"))
}

/// Whether `e` over `plan` is a column of a signed integer type of at most 32 bits.
fn narrow_integer_column(e: &Expr, plan: &LogicalPlan) -> bool {
    matches!(e, Expr::Column(_))
        && matches!(
            e.get_type(plan.schema()),
            Ok(DataType::Int8 | DataType::Int16 | DataType::Int32)
        )
}

/// Whether the STDDEV aggregate `e` over `input` has an INTEGER column argument (Int8/16/32,
/// through DataFusion's DOUBLE coercion): its argument, if so.
fn integer_argument<'e>(e: &'e Expr, input: &LogicalPlan) -> Option<&'e Expr> {
    let Expr::AggregateFunction(f) = strip_alias(e) else {
        return None;
    };
    let [argument] = f.params.args.as_slice() else {
        return None;
    };
    let column = strip_double_casts(argument);
    narrow_integer_column(column, input).then_some(column)
}

/// F43c r2: the STDDEV aggregate `e` over `input` with its INTEGER argument ([`integer_argument`])
/// cast to DOUBLE, if the argument is not DOUBLE yet.
fn double_argument(e: &Expr, input: &LogicalPlan) -> Result<Option<Expr>> {
    let Expr::AggregateFunction(f) = strip_alias(e) else {
        return Ok(None);
    };
    if !is_stddev_aggregate(e) || integer_argument(e, input).is_none() {
        return Ok(None);
    }
    let [argument] = f.params.args.as_slice() else {
        return Ok(None);
    };
    if argument.get_type(input.schema())? == DataType::Float64 {
        return Ok(None);
    }
    let mut f = f.clone();
    f.params.args = vec![cast(argument.clone(), DataType::Float64)];
    Ok(Some(Expr::AggregateFunction(f)))
}

/// Whether the aggregate `e` over `input` is an exact or correctly rounded divisor: COUNT, or SUM
/// or AVG of an INTEGER column (Int8/16/32, through DOUBLE and BIGINT casts), without DISTINCT,
/// FILTER or ORDER BY. In both engines COUNT and SUM are exact integers (cast to DOUBLE: correctly
/// rounded below 2^53), and AVG is the exact sum (the group has fewer than [`MAX_ROWS`] rows, or
/// [`MARGIN_CHECK`] fails) divided once.
fn divisor_aggregate(e: &Expr, input: &LogicalPlan) -> bool {
    let Expr::AggregateFunction(f) = strip_alias(e) else {
        return false;
    };
    let params = &f.params;
    if params.distinct
        || params.filter.is_some()
        || !params.order_by.is_empty()
        || params.null_treatment.is_some()
    {
        return false;
    }
    match (f.func.name(), params.args.as_slice()) {
        ("count", _) => true,
        ("sum" | "avg", [argument]) => narrow_integer_column(strip_widening_casts(argument), input),
        _ => false,
    }
}

/// What an output column holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// No STDDEV-derived value.
    Exact,
    /// An exact or correctly rounded value of aggregate `agg` (a group key or a
    /// [`divisor_aggregate`] of it, through DOUBLE casts): a divisor of a derived value of the
    /// same aggregate.
    Divisor(usize),
    /// A derived value of STDDEV source `src` (an INTEGER column's STDDEV): comparisons and sort
    /// keys get checks.
    Checked(usize),
    /// A STDDEV of another argument (F19a's log returns), or a bare column of one: only an
    /// output, which a join may pass on (the bound covers INTEGER arguments only).
    Plain,
}

impl Kind {
    fn derived(self) -> bool {
        matches!(self, Kind::Checked(_) | Kind::Plain)
    }
}

/// The output of one lowered node: what each column holds, and for each STDDEV source whose
/// comparisons are checked, the columns (indices) of its group's row count, mean and standard
/// deviation.
#[derive(Clone, Debug, Default)]
struct Out {
    kinds: Vec<Kind>,
    companions: HashMap<usize, [usize; 3]>,
}

/// The columns of a node's inputs, by qualified column, with what they hold.
type Columns = HashMap<Column, Kind>;

fn reads(e: &Expr, columns: &Columns) -> bool {
    e.column_refs()
        .iter()
        .any(|c| columns.get(c).is_some_and(|k| k.derived()))
}

fn reads_plain(e: &Expr, columns: &Columns) -> bool {
    e.column_refs()
        .iter()
        .any(|c| columns.get(c) == Some(&Kind::Plain))
}

/// Whether a subquery expression in `e` refers to a derived column of the outer query.
fn subquery_reads(e: &Expr, columns: &Columns) -> bool {
    use datafusion::logical_expr::expr::{Exists, InSubquery};
    e.exists(|x| {
        let subquery = match x {
            Expr::ScalarSubquery(subquery)
            | Expr::Exists(Exists { subquery, .. })
            | Expr::InSubquery(InSubquery { subquery, .. }) => subquery,
            _ => return Ok(false),
        };
        Ok(subquery.outer_ref_columns.iter().any(|outer| {
            outer
                .column_refs()
                .iter()
                .any(|c| columns.get(c).is_some_and(|k| k.derived()))
                || matches!(outer, Expr::OuterReferenceColumn(_, c)
                    if columns.get(c).is_some_and(|k| k.derived()))
        }))
    })
    .unwrap_or(true)
}

/// The lowering pass: in the first pass ([`Lowering::build`] false) it decides and records the
/// sources whose comparisons are checked; in the second it adds the checks and the companions of
/// those sources.
#[derive(Default)]
struct Lowering {
    build: bool,
    /// The aggregate of each STDDEV source, by source.
    sources: Vec<usize>,
    aggregates: usize,
    /// The sources compared in filters (first pass), whose companions the second pass adds.
    compared: HashSet<usize>,
    /// F43c r2: the DECIMAL comparison coercions of checked comparisons ([`decimal_coercion`]).
    coercions: HashSet<*const Expr>,
}

impl Lowering {
    /// The STDDEV source of the derived value `e` (module documentation), if it is one.
    fn derived_source(&self, e: &Expr, columns: &Columns) -> Option<usize> {
        match strip_alias(e) {
            Expr::Column(c) => match columns.get(c) {
                Some(Kind::Checked(src)) => Some(*src),
                _ => None,
            },
            Expr::Cast(cast) if cast.data_type == DataType::Float64 => {
                self.derived_source(&cast.expr, columns)
            }
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::Divide,
                right,
            }) => {
                let src = self.derived_source(left, columns)?;
                let divisor = match strip_double_casts(right) {
                    Expr::Column(c) => columns.get(c),
                    _ => None,
                };
                (divisor == Some(&Kind::Divisor(self.sources[src]))).then_some(src)
            }
            Expr::Case(case) => {
                let tested = case.expr.iter().map(AsRef::as_ref);
                let whens = case.when_then_expr.iter().map(|(w, _)| w.as_ref());
                if tested.chain(whens).any(|e| reads(e, columns)) {
                    return None;
                }
                let mut source = None;
                let results = case
                    .when_then_expr
                    .iter()
                    .map(|(_, t)| t.as_ref())
                    .chain(case.else_expr.as_deref());
                for result in results {
                    if !reads(result, columns) {
                        continue;
                    }
                    let src = self.derived_source(result, columns)?;
                    if source.is_some_and(|s| s != src) {
                        return None;
                    }
                    source = Some(src);
                }
                source
            }
            _ => None,
        }
    }

    /// The filter predicate `e` with each comparison of a derived value checked, or why not.
    fn checked_predicate(
        &mut self,
        e: &Expr,
        columns: &Columns,
        companions: &HashMap<usize, [Column; 3]>,
    ) -> std::result::Result<Expr, String> {
        if !reads(e, columns) {
            return Ok(e.clone());
        }
        // F43c r2: a comparison coercion of a value that reads a STDDEV result is left to this
        // module (admitted and checked, or refused with its reason by the guard).
        if let Expr::BinaryExpr(BinaryExpr { left, op, right }) = e
            && matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            )
        {
            for (value, literal) in [(left, right), (right, left)] {
                if let Some((operand, _)) = decimal_coercion(value)
                    && reads(operand, columns)
                    && decimal_value(literal).is_some()
                {
                    self.coercions.insert(strip_alias(value) as *const Expr);
                }
            }
        }
        match e {
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And,
                right,
            }) => Ok(self
                .checked_predicate(left, columns, companions)?
                .and(self.checked_predicate(right, columns, companions)?)),
            Expr::BinaryExpr(BinaryExpr { left, op, right })
                if matches!(
                    op,
                    Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
                ) =>
            {
                for (value, literal, value_left) in [(left, right, true), (right, left, false)] {
                    let coercion = decimal_coercion(value);
                    let (operand, c) = match coercion {
                        Some((operand, _)) => (operand, decimal_literal(literal)),
                        None => (value.as_ref(), comparison_literal(literal)),
                    };
                    let (Some(src), Some(c)) = (self.derived_source(operand, columns), c) else {
                        continue;
                    };
                    self.compared.insert(src);
                    if coercion.is_some() {
                        self.coercions.insert(strip_alias(value) as *const Expr);
                    }
                    if !self.build {
                        return Ok(e.clone());
                    }
                    let [n, mean, sd] = companions
                        .get(&src)
                        .ok_or_else(|| format!("the comparison {e} without its group's counts"))?
                        .clone();
                    let checked = margin_check(operand.clone(), n, mean, sd, c);
                    let checked = match coercion {
                        Some((_, to)) => cast(checked, to.clone()),
                        None => checked,
                    };
                    let (l, r) = match value_left {
                        true => (checked, literal.as_ref().clone()),
                        false => (literal.as_ref().clone(), checked),
                    };
                    return Ok(Expr::BinaryExpr(BinaryExpr::new(
                        Box::new(l),
                        *op,
                        Box::new(r),
                    )));
                }
                Err(format!(
                    "the comparison {e}, not of a STDDEV-derived value with a non-zero literal"
                ))
            }
            e => Err(format!("the predicate {e}, which reads a STDDEV result")),
        }
    }

    /// `plan` with its admitted uses of STDDEV results checked at run time (second pass), and its
    /// output; `Err(String)`: why a use is refused.
    fn lower_node(
        &mut self,
        plan: &LogicalPlan,
    ) -> Result<std::result::Result<(Option<LogicalPlan>, Out), String>> {
        let mut changed = false;
        let mut inputs = vec![];
        let mut outs = vec![];
        for input in plan.inputs() {
            match self.lower_node(input)? {
                Ok((new, out)) => {
                    changed |= new.is_some();
                    outs.push(out);
                    inputs.push(new.unwrap_or_else(|| input.clone()));
                }
                Err(why) => return Ok(Err(why)),
            }
        }
        let mut columns = Columns::new();
        for (input, out) in inputs.iter().zip(&outs) {
            for (i, kind) in out.kinds.iter().enumerate() {
                columns.insert(Column::from(input.schema().qualified_field(i)), *kind);
            }
        }
        let carried = columns.values().any(|k| k.derived());
        let rebuilt = |inputs: Vec<LogicalPlan>| -> Result<Option<LogicalPlan>> {
            Ok(match changed {
                true => Some(plan.with_new_exprs(plan.expressions(), inputs)?),
                false => None,
            })
        };
        let refuse = |why: String| Ok(Err(why));
        if carried
            && let Some(e) = plan
                .expressions()
                .iter()
                .find(|e| subquery_reads(e, &columns))
        {
            return refuse(format!(
                "the subquery in {e}, which reads a STDDEV result of the outer query"
            ));
        }
        if !carried {
            return match plan {
                LogicalPlan::Aggregate(a) => self.aggregate(a, inputs, changed),
                _ => {
                    let width = plan.schema().fields().len();
                    let kinds = vec![Kind::Exact; width];
                    Ok(Ok((
                        rebuilt(inputs)?,
                        Out {
                            kinds,
                            ..Out::default()
                        },
                    )))
                }
            };
        }
        let companion_columns = |input: &LogicalPlan, out: &Out| -> HashMap<usize, [Column; 3]> {
            out.companions
                .iter()
                .map(|(src, indices)| {
                    let column = |i: usize| Column::from(input.schema().qualified_field(i));
                    (*src, indices.map(column))
                })
                .collect()
        };
        match plan {
            LogicalPlan::Projection(p) => {
                let input = inputs.pop().expect("a projection has an input");
                let out = outs.pop().expect("a projection has an input");
                let mut kinds = vec![];
                for e in &p.expr {
                    if reads_plain(e, &columns) {
                        match strip_alias(e) {
                            Expr::Column(_) => kinds.push(Kind::Plain),
                            _ => {
                                return refuse(format!(
                                    "{e}, which reads a STDDEV result of a non-INTEGER argument \
                                     (only an output)"
                                ));
                            }
                        }
                    } else if reads(e, &columns) {
                        match self.derived_source(e, &columns) {
                            Some(src) => kinds.push(Kind::Checked(src)),
                            None => {
                                return refuse(format!("{e}, which computes with a STDDEV result"));
                            }
                        }
                    } else {
                        kinds.push(match strip_double_casts(e) {
                            Expr::Column(c) => match columns.get(c) {
                                Some(Kind::Divisor(agg)) => Kind::Divisor(*agg),
                                _ => Kind::Exact,
                            },
                            _ => Kind::Exact,
                        });
                    }
                }
                if !self.build {
                    return Ok(Ok((
                        None,
                        Out {
                            kinds,
                            ..Out::default()
                        },
                    )));
                }
                // The companions of the checked sources that the projection keeps, appended under
                // hidden names.
                let sources: HashSet<usize> = kinds
                    .iter()
                    .filter_map(|k| match k {
                        Kind::Checked(src) if self.compared.contains(src) => Some(*src),
                        _ => None,
                    })
                    .collect();
                let input_companions = companion_columns(&input, &out);
                let mut exprs = p.expr.clone();
                let mut companions = HashMap::new();
                let mut sorted: Vec<usize> = sources.into_iter().collect();
                sorted.sort_unstable();
                for src in sorted {
                    let Some(columns) = input_companions.get(&src) else {
                        return refuse(format!("a projection without the counts of source {src}"));
                    };
                    let mut indices = [0; 3];
                    for (k, (column, name)) in columns.iter().zip(["n", "mean", "sd"]).enumerate() {
                        indices[k] = exprs.len();
                        kinds.push(Kind::Exact);
                        exprs.push(
                            Expr::Column(column.clone()).alias(format!("__gqe_f43_{name}{src}")),
                        );
                    }
                    companions.insert(src, indices);
                }
                let new = Projection::try_new(exprs, Arc::new(input))?;
                Ok(Ok((
                    Some(LogicalPlan::Projection(new)),
                    Out { kinds, companions },
                )))
            }
            LogicalPlan::Filter(f) => {
                let input = inputs.pop().expect("a filter has an input");
                let out = outs.pop().expect("a filter has an input");
                if reads_plain(&f.predicate, &columns) {
                    return refuse(format!(
                        "{}, which reads a STDDEV result of a non-INTEGER argument (only an \
                         output)",
                        f.predicate
                    ));
                }
                let companions = companion_columns(&input, &out);
                let predicate = match self.checked_predicate(&f.predicate, &columns, &companions) {
                    Ok(p) => p,
                    Err(why) => return refuse(why),
                };
                if !self.build {
                    return Ok(Ok((None, out)));
                }
                let new = Filter::try_new(predicate, Arc::new(input))?;
                Ok(Ok((Some(LogicalPlan::Filter(new)), out)))
            }
            LogicalPlan::Sort(sort) => {
                let input = inputs.pop().expect("a sort has an input");
                let out = outs.pop().expect("a sort has an input");
                if let Some(key) = sort.expr.iter().find(|k| reads_plain(&k.expr, &columns)) {
                    return refuse(format!(
                        "the sort key {}, a STDDEV result of a non-INTEGER argument (only an \
                         output)",
                        key.expr
                    ));
                }
                let Some(first) = sort.expr.iter().position(|k| reads(&k.expr, &columns)) else {
                    return Ok(Ok((rebuilt(vec![input])?, out)));
                };
                for key in &sort.expr[first..] {
                    if reads(&key.expr, &columns)
                        && self.derived_source(&key.expr, &columns).is_none()
                    {
                        return refuse(format!(
                            "the sort key {}, a computed STDDEV result",
                            key.expr
                        ));
                    }
                }
                let run: Vec<Expr> = sort.expr[..first]
                    .iter()
                    .take_while(|k| {
                        matches!(&k.expr, Expr::Column(_))
                            && k.expr
                                .get_type(input.schema())
                                .is_ok_and(|t| exact_key_type(&t))
                    })
                    .map(|k| k.expr.clone())
                    .collect();
                if run.is_empty() {
                    return refuse(format!(
                        "the sort key {}, a STDDEV result without exact sort keys before it",
                        sort.expr[first].expr
                    ));
                }
                if !self.build {
                    return Ok(Ok((None, out)));
                }
                let tie_checked = tie_checked(input, run)?;
                let new = datafusion::logical_expr::logical_plan::Sort {
                    expr: sort.expr.clone(),
                    input: Arc::new(tie_checked),
                    fetch: sort.fetch,
                };
                Ok(Ok((Some(LogicalPlan::Sort(new)), out)))
            }
            LogicalPlan::Join(j) => {
                if plan.expressions().iter().any(|e| reads(e, &columns)) {
                    return refuse(format!(
                        "the condition of the {} join, which reads a STDDEV result",
                        j.join_type
                    ));
                }
                let out = match j.join_type {
                    JoinType::Inner
                        if j.schema.fields().len()
                            == j.left.schema().fields().len() + j.right.schema().fields().len() =>
                    {
                        let offset = outs[0].kinds.len();
                        let mut companions = outs[0].companions.clone();
                        for (src, indices) in &outs[1].companions {
                            companions.insert(*src, indices.map(|i| i + offset));
                        }
                        let mut kinds = outs[0].kinds.clone();
                        kinds.extend(outs[1].kinds.iter().copied());
                        Out { kinds, companions }
                    }
                    JoinType::LeftSemi | JoinType::LeftAnti => outs[0].clone(),
                    _ => return refuse(format!("a {} join over a STDDEV result", j.join_type)),
                };
                if !changed {
                    return Ok(Ok((None, out)));
                }
                // The inputs' schemas may hold companions: the join is rebuilt over them.
                let rebuilt = LogicalPlan::Join(datafusion::logical_expr::Join::try_new(
                    Arc::new(inputs[0].clone()),
                    Arc::new(inputs[1].clone()),
                    j.on.clone(),
                    j.filter.clone(),
                    j.join_type,
                    j.join_constraint,
                    j.null_equality,
                )?);
                Ok(Ok((Some(rebuilt), out)))
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let out = outs.pop().expect("one input");
                if !changed {
                    return Ok(Ok((None, out)));
                }
                let input = inputs.pop().expect("one input");
                let new = datafusion::logical_expr::SubqueryAlias::try_new(
                    Arc::new(input),
                    alias.alias.clone(),
                )?;
                Ok(Ok((Some(LogicalPlan::SubqueryAlias(new)), out)))
            }
            LogicalPlan::Limit(_) => {
                let out = outs.pop().expect("one input");
                Ok(Ok((rebuilt(inputs)?, out)))
            }
            other => refuse(format!(
                "a {} over a STDDEV result",
                other
                    .display()
                    .to_string()
                    .split(':')
                    .next()
                    .unwrap_or("node")
            )),
        }
    }

    /// An aggregate over inputs without derived values: its STDDEVs make sources (with their
    /// companions `count(*)` and `avg(a)` added if the first pass compared them), its group keys
    /// of narrow integers and its [`divisor_aggregate`]s are divisors of its sources.
    fn aggregate(
        &mut self,
        a: &datafusion::logical_expr::Aggregate,
        mut inputs: Vec<LogicalPlan>,
        changed: bool,
    ) -> Result<std::result::Result<(Option<LogicalPlan>, Out), String>> {
        let agg = self.aggregates;
        self.aggregates += 1;
        let keys = a.group_expr.len();
        let mut kinds = vec![];
        for (i, key) in a.group_expr.iter().enumerate() {
            let narrow = matches!(
                a.schema.field(i).data_type(),
                DataType::Int8 | DataType::Int16 | DataType::Int32
            );
            kinds.push(
                match narrow && matches!(strip_alias(key), Expr::Column(_)) {
                    true => Kind::Divisor(agg),
                    false => Kind::Exact,
                },
            );
        }
        let mut added = vec![];
        let mut companions = HashMap::new();
        let width = a.schema.fields().len();
        for (j, e) in a.aggr_expr.iter().enumerate() {
            if is_stddev_aggregate(e) {
                match integer_argument(e, &a.input) {
                    Some(argument) => {
                        let src = self.sources.len();
                        self.sources.push(agg);
                        kinds.push(Kind::Checked(src));
                        if self.build && self.compared.contains(&src) {
                            // An equal aggregate of the query serves (DataFusion would merge
                            // them under one name).
                            let mut index = |companion: Expr, name: String| {
                                let wanted = companion.schema_name().to_string();
                                let existing = a.aggr_expr.iter().chain(&added).position(|e| {
                                    strip_alias(e).schema_name().to_string() == wanted
                                });
                                match existing {
                                    Some(k) => keys + k,
                                    None => {
                                        added.push(companion.alias(name));
                                        width + added.len() - 1
                                    }
                                }
                            };
                            let n = index(count(lit(1i64)), format!("__gqe_f43_n{src}"));
                            let mean = index(
                                avg(cast(argument.clone(), DataType::Float64)),
                                format!("__gqe_f43_mean{src}"),
                            );
                            companions.insert(src, [n, mean, keys + j]);
                        }
                    }
                    None => kinds.push(Kind::Plain),
                }
            } else if divisor_aggregate(e, &a.input) {
                kinds.push(Kind::Divisor(agg));
            } else {
                kinds.push(Kind::Exact);
            }
        }
        let input = inputs.pop().expect("an aggregate has an input");
        // F43c r2: GQE computes STDDEV of FLOAT64 values only (stddev_decomposition), and
        // DataFusion's coercion of an INTEGER argument to DOUBLE stays implicit in the plan. The
        // plan for GQE casts it, as DuckDB's STDDEV_SAMP does (exact for INTEGER), under the
        // aggregate's output name.
        let mut aggr_expr = a.aggr_expr.clone();
        let mut cast_arguments = false;
        if self.build {
            for (j, e) in aggr_expr.iter_mut().enumerate() {
                if let Some(double) = double_argument(e, &a.input)? {
                    let name = a.schema.field(keys + j).name().clone();
                    *e = double.alias(name);
                    cast_arguments = true;
                }
            }
        }
        if added.is_empty() {
            let new = match changed || cast_arguments {
                true => Some(LogicalPlan::Aggregate(
                    datafusion::logical_expr::Aggregate::try_new(
                        Arc::new(input),
                        a.group_expr.clone(),
                        aggr_expr,
                    )?,
                )),
                false => None,
            };
            return Ok(Ok((new, Out { kinds, companions })));
        }
        kinds.extend(std::iter::repeat_n(Kind::Exact, added.len()));
        aggr_expr.extend(added);
        let new = datafusion::logical_expr::Aggregate::try_new(
            Arc::new(input),
            a.group_expr.clone(),
            aggr_expr,
        )?;
        Ok(Ok((
            Some(LogicalPlan::Aggregate(new)),
            Out { kinds, companions },
        )))
    }
}

/// A finite non-zero numeric literal as DOUBLE (an integer exactly), also under the DOUBLE casts of
/// the coerced plan (F43c r2: [`compared_casts`] reads the coerced plan, before constant folding).
fn comparison_literal(e: &Expr) -> Option<f64> {
    let value = match strip_double_casts(strip_alias(e)) {
        Expr::Literal(v, _) => v,
        _ => return None,
    };
    let c = match value {
        ScalarValue::Float64(Some(v)) => *v,
        ScalarValue::Int64(Some(v)) if v.unsigned_abs() <= 1 << 53 => *v as f64,
        ScalarValue::Int32(Some(v)) => f64::from(*v),
        _ => return None,
    };
    (c.is_finite() && c != 0.0).then_some(c)
}

/// F43c r2: the DOUBLE operand of a comparison coercion `CAST(d AS DECIMAL(30 or 38, 15))` and its
/// type. gqe-cli's Flight client parses `0.4` as a DECIMAL literal, and DataFusion compares a
/// DOUBLE with a DECIMAL by casting the DOUBLE; DuckDB 1.5.6 compares both as DOUBLE
/// (`0.1::DOUBLE * 3 > 0.3` is true), and so does GQE, which holds DECIMAL as FLOAT64: the cast keeps the value
/// (`validate::comparison_casts` admits it for the checked comparisons that [`compared_casts`]
/// reports).
fn decimal_coercion(e: &Expr) -> Option<(&Expr, &DataType)> {
    match strip_alias(e) {
        Expr::Cast(c) if crate::validate::is_comparison_coercion(&c.data_type) => {
            Some((c.expr.as_ref(), &c.data_type))
        }
        _ => None,
    }
}

/// F43c r2: DuckDB's DOUBLE value of a DECIMAL literal (possibly under a cast to
/// another DECIMAL): the nearest DOUBLE, as DuckDB's `unscaled / 10^scale` with both exact.
fn decimal_value(e: &Expr) -> Option<f64> {
    /// The powers of ten that DOUBLE holds exactly.
    const POWERS: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    // F43c r2 review: only a cast that keeps the value (at least the literal's scale and its
    // integer digits; DuckDB would round a scale-reducing cast, and DataFusion folds it).
    let (e, to) = match strip_alias(e) {
        Expr::Cast(c) => match c.data_type {
            DataType::Decimal128(p, s) => (strip_alias(&c.expr), Some((p, s))),
            _ => return None,
        },
        e => (e, None),
    };
    let (mut v, mut s) = match e {
        Expr::Literal(ScalarValue::Decimal128(Some(v), p, s), _) => {
            if let Some((to_p, to_s)) = to
                && (to_s < *s || i32::from(to_p) - i32::from(to_s) < i32::from(*p) - i32::from(*s))
            {
                return None;
            }
            (*v, i32::from(*s))
        }
        _ => return None,
    };
    while s > 0 && v % 10 == 0 {
        v /= 10;
        s -= 1;
    }
    let power = POWERS.get(usize::try_from(s).ok()?)?;
    if v.unsigned_abs() > 1 << 53 {
        return None;
    }
    Some(v as f64 / power)
}

/// [`decimal_value`] if it is not zero: a literal that a checked comparison takes.
fn decimal_literal(e: &Expr) -> Option<f64> {
    decimal_value(e).filter(|c| *c != 0.0)
}

/// `gqe_margin_check(value, n, mean, sd, c, MARGIN)`.
fn margin_check(value: Expr, n: Column, mean: Column, sd: Column, c: f64) -> Expr {
    Expr::ScalarFunction(ScalarFunction::new_udf(
        Arc::new(margin_check_udf()),
        vec![
            value,
            Expr::Column(n),
            Expr::Column(mean),
            Expr::Column(sd),
            lit(c),
            lit(MARGIN),
        ],
    ))
}

/// A column type whose values sort alike in both engines.
fn exact_key_type(t: &DataType) -> bool {
    t.is_integer()
        || matches!(
            t,
            DataType::Date32
                | DataType::Timestamp(..)
                | DataType::Utf8
                | DataType::Utf8View
                | DataType::LargeUtf8
                | DataType::Boolean
        )
}

/// `input` with a check that no two rows share the `run` of sort keys: the window
/// `count(*) OVER (PARTITION BY run)`, a filter `gqe_tie_check(n) = 1` (each count is 1 or the
/// query fails) and a projection back to `input`'s columns.
fn tie_checked(input: LogicalPlan, run: Vec<Expr>) -> Result<LogicalPlan> {
    let columns: Vec<Expr> = input
        .schema()
        .columns()
        .into_iter()
        .map(Expr::Column)
        .collect();
    let count =
        Expr::from(WindowFunction::new(
            WindowFunctionDefinition::AggregateUDF(
                datafusion::functions_aggregate::count::count_udaf(),
            ),
            vec![lit(1i64)],
        ))
        .partition_by(run)
        .build()?
        .alias(TIES);
    let window = LogicalPlan::Window(Window::try_new(vec![count], Arc::new(input))?);
    let check = Expr::ScalarFunction(ScalarFunction::new_udf(
        Arc::new(tie_check_udf()),
        vec![Expr::Column(Column::from_name(TIES))],
    ));
    let filter = LogicalPlan::Filter(Filter::try_new(check.eq(lit(1i64)), Arc::new(window))?);
    Ok(LogicalPlan::Projection(Projection::try_new(
        columns,
        Arc::new(filter),
    )?))
}

/// Why a use of a STDDEV result in the final `plan` is refused (module documentation), if one is.
pub fn check(plan: &LogicalPlan) -> Result<Option<String>> {
    match plan {
        LogicalPlan::Explain(explain) => check(&explain.plan),
        plan => Ok(Lowering::default().lower_node(plan)?.err()),
    }
}

/// F43c r2: the comparison coercions to DECIMAL ([`decimal_coercion`]) of the values that
/// `plan`'s filters compare with a DECIMAL literal and that read a STDDEV result, and the
/// [`checked_casts`]. Each is admitted here and left to this module: a plan with a STDDEV result
/// always passes the guard's STDDEV policy, which refuses every use outside the checked
/// comparisons with its own reason (`guard::check_stddev_outputs`; a refused use elsewhere keeps
/// the coercions found before it), and a plan that passes it gets every check ([`lower`]).
pub fn compared_casts(plan: &LogicalPlan) -> HashSet<*const Expr> {
    let mut lowering = Lowering::default();
    let _ = lowering.lower_node(plan);
    let mut casts = lowering.coercions;
    casts.extend(checked_casts(plan));
    casts
}

/// F43c r2: the comparison coercions to DECIMAL of values that [`lower`] already checked (only it
/// writes [`MARGIN_CHECK`], [`check_statement_functions`]), as in a plan for GQE that is read back
/// and planned again (the tests execute GQE's plans in DataFusion).
pub fn checked_casts(plan: &LogicalPlan) -> HashSet<*const Expr> {
    let mut casts = HashSet::new();
    let _ = plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            e.apply(|e| {
                if let Some((Expr::ScalarFunction(f), _)) = decimal_coercion(e)
                    && f.name() == MARGIN_CHECK
                {
                    casts.insert(e as *const Expr);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    });
    casts
}

/// The final `plan` with the run-time checks of its STDDEV-derived comparisons and sort keys
/// (module documentation); a refused use fails.
pub fn lower(plan: LogicalPlan) -> Result<LogicalPlan> {
    if matches!(plan, LogicalPlan::Explain(_) | LogicalPlan::Analyze(_)) {
        return Ok(plan);
    }
    let mut lowering = Lowering::default();
    if let Err(why) = lowering.lower_node(&plan)? {
        return plan_err!("GQE does not support this use of a STDDEV result: {why}");
    }
    let compared = std::mem::take(&mut lowering.compared);
    let mut lowering = Lowering {
        build: true,
        compared,
        ..Lowering::default()
    };
    let lowered = match lowering.lower_node(&plan)? {
        Ok((lowered, _)) => lowered,
        Err(why) => return plan_err!("GQE does not support this use of a STDDEV result: {why}"),
    };
    let Some(lowered) = lowered else {
        return Ok(plan);
    };
    // The companions are hidden: the output keeps the plan's columns.
    if lowered.schema().fields().len() == plan.schema().fields().len() {
        return Ok(lowered);
    }
    let columns = plan
        .schema()
        .columns()
        .into_iter()
        .map(Expr::Column)
        .collect();
    Ok(LogicalPlan::Projection(Projection::try_new(
        columns,
        Arc::new(lowered),
    )?))
}

/// Rejects a statement that calls [`MARGIN_CHECK`] or [`TIE_CHECK`]: only the lowering may.
pub fn check_statement_functions(
    statement: &datafusion::sql::sqlparser::ast::Statement,
) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, ObjectNamePart, visit_expressions};
    use std::ops::ControlFlow;
    let found = visit_expressions(statement, |expr| match expr {
        SqlExpr::Function(f) => {
            let name = match f.name.0.last() {
                Some(ObjectNamePart::Identifier(ident)) => ident.value.to_ascii_lowercase(),
                Some(part) => part.to_string().to_ascii_lowercase(),
                None => String::new(),
            };
            match [MARGIN_CHECK, TIE_CHECK].iter().any(|f| name.ends_with(f)) {
                true => ControlFlow::Break(name),
                false => ControlFlow::Continue(()),
            }
        }
        _ => ControlFlow::Continue(()),
    });
    match found {
        ControlFlow::Break(name) => plan_err!("GQE plans {name} only for STDDEV results"),
        ControlFlow::Continue(()) => Ok(()),
    }
}

// ------------------------------------------------------------------------------------------------
// The functions, evaluated by DataFusion for gqe-cli's tests with GQE's semantics.

fn margin_error(c: f64, m: f64) -> String {
    format!(
        "margin_check(): a STDDEV-derived value is NaN or within the comparison margin of {c} \
         (|x - {c}| <= {m} * {}); GQE's STDDEV can differ from DuckDB's in its last bits, so the \
         comparison could decide differently",
        c.abs()
    )
}

/// The text of GQE's error (`margin_check` in eval.cpp), with the offending group's row count and
/// bound, which GQE does not report.
fn bound_error(n: i64, bound: f64, m: f64) -> String {
    format!(
        "margin_check(): the error bound of a STDDEV-derived value exceeds half the comparison \
         margin {m} (from its group's row count, mean and standard deviation, or 2^22 rows or \
         more); GQE's and DuckDB's STDDEV could differ by more, so the comparison could decide \
         differently (a group of {n} rows, bound {bound:e})"
    )
}

/// [`MARGIN_CHECK`]`(x, n, mean, sd, c, m)`: x, if for every row with a non-NULL x, x is not NaN,
/// |x - c| > m * |c|, the group's row count n is below [`MAX_ROWS`] and the error bound
/// [`error_bound`]`(n, mean, sd)` is at most m / 2.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct MarginCheck {
    signature: Signature,
}

impl ScalarUDFImpl for MarginCheck {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        MARGIN_CHECK
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [value, n, mean, sd, c, m] = args.args.as_slice() else {
            return exec_err!(
                "{MARGIN_CHECK} takes a value, its group's count, mean and standard deviation, a \
                 literal and a margin"
            );
        };
        let (
            ColumnarValue::Scalar(ScalarValue::Float64(Some(c))),
            ColumnarValue::Scalar(ScalarValue::Float64(Some(m))),
        ) = (c, m)
        else {
            return exec_err!("{MARGIN_CHECK} takes DOUBLE literals as its literal and margin");
        };
        if !c.is_finite() || !(*m >= MIN_MARGIN && *m < 1.0) {
            return exec_err!("{MARGIN_CHECK} needs a finite literal and a margin in [2^-48, 1)");
        }
        let rows = args.number_rows;
        let array = value.to_array(rows)?;
        let (n, mean, sd) = (n.to_array(rows)?, mean.to_array(rows)?, sd.to_array(rows)?);
        let (Some(values), Some(n), Some(mean), Some(sd)) = (
            array.as_any().downcast_ref::<Float64Array>(),
            n.as_any().downcast_ref::<Int64Array>(),
            mean.as_any().downcast_ref::<Float64Array>(),
            sd.as_any().downcast_ref::<Float64Array>(),
        ) else {
            return exec_err!("{MARGIN_CHECK} takes DOUBLE, BIGINT, DOUBLE and DOUBLE columns");
        };
        // As GQE: first the values within the margin, then the bounds (of the rows with a value).
        let margin = m * c.abs();
        if values
            .iter()
            .flatten()
            .any(|x| x.is_nan() || (x - c).abs() <= margin)
        {
            return exec_err!("{}", margin_error(*c, *m));
        }
        for row in 0..values.len() {
            if values.is_null(row) || n.is_null(row) {
                continue;
            }
            let count = n.value(row);
            if count >= MAX_ROWS {
                return exec_err!("{}", bound_error(count, f64::INFINITY, *m));
            }
            if mean.is_null(row) || sd.is_null(row) {
                continue;
            }
            let bound = error_bound(count as f64, mean.value(row), sd.value(row));
            if bound > m / 2.0 {
                return exec_err!("{}", bound_error(count, bound, *m));
            }
        }
        Ok(ColumnarValue::Array(array))
    }
}

/// [`TIE_CHECK`]`(n)`: n, if no non-NULL n exceeds 1.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct TieCheck {
    signature: Signature,
}

impl ScalarUDFImpl for TieCheck {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        TIE_CHECK
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [count] = args.args.as_slice() else {
            return exec_err!("{TIE_CHECK} takes a count");
        };
        let array = count.to_array(args.number_rows)?;
        let Some(counts) = array.as_any().downcast_ref::<Int64Array>() else {
            return exec_err!("{TIE_CHECK} takes a BIGINT, not {}", array.data_type());
        };
        if let Some(n) = counts.iter().flatten().max()
            && n > 1
        {
            return exec_err!(
                "tie_check(): {n} rows share the sort keys before a STDDEV-derived sort key; \
                 GQE's STDDEV can differ from DuckDB's in its last bits, so their order could \
                 differ"
            );
        }
        Ok(ColumnarValue::Array(array))
    }
}

/// The functions, for `functions::register_gqe_functions` and the lowering.
pub fn margin_check_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(MarginCheck {
        signature: Signature::any(6, Volatility::Immutable),
    })
}

pub fn tie_check_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(TieCheck {
        signature: Signature::any(1, Volatility::Immutable),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::prelude::SessionContext;

    fn run(sql: &str) -> Result<usize> {
        let ctx = SessionContext::new();
        ctx.register_udf(margin_check_udf());
        ctx.register_udf(tie_check_udf());
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let batches = ctx.sql(sql).await?.collect().await?;
            Ok(batches.iter().map(|b| b.num_rows()).sum())
        })
    }

    /// `margin_check(x, n, mean, sd, c, m)` fails where |x - c| <= m * |c| (both signs of c, the
    /// bound itself) or x is NaN, and where the error bound exceeds m / 2; NULL passes.
    #[test]
    fn margin_check_fails_within_the_margin_and_for_nan() {
        let values = |x: &str, n: &str, mean: &str, sd: &str| {
            format!(
                "FROM (VALUES (1.0, CAST(3 AS BIGINT), 1.0, 1.0), (NULL, CAST(NULL AS BIGINT), \
                 NULL, NULL), ({x}, CAST({n} AS BIGINT), {mean}, {sd})) t(x, n, mean, sd)"
            )
        };
        let call = |c: &str| format!("SELECT {MARGIN_CHECK}(x, n, mean, sd, {c}, 1e-9)");
        for (x, c) in [
            ("1.999999997", "2.0"),
            ("2.000000003", "2.0"),
            ("-1.999999997", "-2.0"),
        ] {
            let sql = format!("{} {}", call(c), values(x, "4", "5.0", "2.0"));
            assert_eq!(
                run(&sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
                3,
                "{sql}"
            );
        }
        for (x, c) in [
            ("2.0", "2.0"),
            ("2.0000000019", "2.0"),
            ("1.9999999981", "2.0"),
            ("-2.000000001", "-2.0"),
            ("CAST('NaN' AS DOUBLE)", "2.0"),
        ] {
            let sql = format!("{} {}", call(c), values(x, "4", "5.0", "2.0"));
            let error = run(&sql).expect_err(&sql).to_string();
            assert!(
                error.contains("within the comparison margin of"),
                "{sql}: {error}"
            );
        }
        // kappa ~ 1e6 over 4 rows: the bound (about 3.5e-9) exceeds m / 2.
        let sql = format!(
            "{} {}",
            call("2.0"),
            values("10.0", "4", "1000000.0", "1.0")
        );
        let error = run(&sql).expect_err(&sql).to_string();
        assert!(error.contains("error bound"), "{sql}: {error}");
        // A zero standard deviation: both engines compute it exactly.
        let sql = format!(
            "{} {}",
            call("2.0"),
            values("10.0", "4", "1000000.0", "0.0")
        );
        assert_eq!(run(&sql).unwrap(), 3);
    }

    /// query_5's groups (4 or 5 rows) stay inside the bound: coefficients near 1 (kappa about
    /// 1.5) more than 5e4 times below half the margin, the worst of its 6.12 million groups (mean
    /// 879.67, sd 0.577, kappa 1.7e3; review-f43c/evidence-r1/q5bound.py) more than 50 times.
    #[test]
    fn query_5_groups_are_far_inside_the_bound() {
        let bound = error_bound(5.0, 1.0, 1.0);
        assert!(bound < 1e-14 && bound * 5e4 < MARGIN / 2.0, "{bound}");
        let worst = error_bound(5.0, 879.6666666666666, 0.5773502691896257);
        assert!(worst > 7e-12 && worst * 50.0 < MARGIN / 2.0, "{worst}");
        assert!(error_bound(2.0, 1.0, 0.0) == 16.0 * UNIT_ROUNDOFF);
    }

    /// `tie_check(n)` fails for a count above 1; NULL passes.
    #[test]
    fn tie_check_fails_above_one() {
        let sql = format!(
            "SELECT {TIE_CHECK}(n) FROM (VALUES (CAST(1 AS BIGINT)), (NULL), (CAST(1 AS BIGINT))) \
             t(n)"
        );
        assert_eq!(run(&sql).unwrap(), 3);
        let sql = format!("SELECT {TIE_CHECK}(n) FROM (VALUES (CAST(1 AS BIGINT)), (2)) t(n)");
        let error = run(&sql).expect_err(&sql).to_string();
        assert!(error.contains("2 rows share the sort keys"), "{error}");
    }
}

#[cfg(test)]
mod decimal_value_tests {
    use super::*;

    fn literal(v: i128, p: u8, s: i8) -> Expr {
        Expr::Literal(ScalarValue::Decimal128(Some(v), p, s), None)
    }

    /// F43c r2 review: `decimal_value` takes a literal and the casts that keep its value only.
    #[test]
    fn decimal_value_strips_only_value_keeping_casts() {
        assert_eq!(decimal_value(&literal(245, 3, 2)), Some(2.45));
        let widened = cast(literal(245, 3, 2), DataType::Decimal128(30, 15));
        assert_eq!(decimal_value(&widened), Some(2.45));
        // A cast to a smaller scale rounds (DuckDB: 2.5), one with fewer integer digits overflows.
        assert_eq!(
            decimal_value(&cast(literal(245, 3, 2), DataType::Decimal128(10, 1))),
            None
        );
        assert_eq!(
            decimal_value(&cast(literal(12345, 5, 2), DataType::Decimal128(4, 2))),
            None
        );
        assert_eq!(
            decimal_value(&cast(literal(245, 3, 2), DataType::Float64)),
            None
        );
        assert_eq!(
            decimal_value(&cast(widened, DataType::Decimal128(38, 15))),
            None
        );
    }
}
