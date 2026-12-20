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

//! F22a: RANK over exact DOUBLE values of stored DECIMALs (experiment/design/F22-DECIMAL-RANK.md).
//!
//! GQE stores a rule-L1 DECIMAL(p,s) source (p <= 15) as x = RN(A/10^s), so a FLOAT64 AVG or SUM
//! of such values is not DuckDB's, and the guard refuses ranking keys over them. This module
//! admits exactly the ranking keys of Prod-DS query_4 and query_48, computed from the exact sums
//! of the scaled integers (F16's `gqe_decimal_scale`):
//!
//! - **`avg(x)`**, x a stored DECIMAL of scale s (through value-preserving casts): DuckDB 1.5.6
//!   computes `(double)((long double)S / (long double)(N * 10^s))` over the exact sum S, an x87
//!   division rounded to 64 bits and then to 53 bits. It becomes
//!   `gqe_decimal_avg(gqe_decimal_checked_sum(S, N, L), N, s)` with S = `sum(gqe_decimal_scale(x,
//!   s))` and N = `count(x)`; the kernel rounds as the x87 does and fails loudly at
//!   N * 10^s >= 2^53 or |S| > 2^62.
//! - **`CAST(CAST(SUM(v) AS DECIMAL(p,t)) AS DOUBLE)`**, s <= t <= p <= 15, v a stored DECIMAL of
//!   scale s, an INTEGER (SMALLINT, TINYINT) source through widening casts, or `COALESCE(v, c)` /
//!   `CASE WHEN v IS NOT NULL THEN v ELSE c END` of such a source and an integer literal c (also as
//!   an integral DECIMAL literal; never a DOUBLE). The exact sum K of the scaled integers (checked
//!   by its count) is `gqe_decimal_unscale(gqe_decimal_range(K, 10^(p - t + s)), s)`: DuckDB's
//!   CAST fails at |value| >= 10^(p - t) (`gqe_decimal_range` fails loudly), and the DOUBLE of the
//!   DECIMAL(p,t) value is RN(K / 10^s).
//! - **The quotient** of two such casts (DOUBLE division, as in DuckDB).
//!
//! F28a (experiment/design/F28-RANK-GROUPING.md, Prod-DS query_11 and query_21) adds:
//!
//! - **`SUM(v)` itself** as a RANK order key, v as above: the RANK orders by the checked exact
//!   sum K, which orders as DuckDB's DECIMAL sum (ties included; RN(K / 10^s) would merge distinct
//!   sums above 2^46 units). As a root output it is `gqe_decimal_unscale(K, s)`, RN(K / 10^s),
//!   which fails loudly above 2^53 (an integer SUM stays K).
//! - **`CAST(SUM(v) AS DOUBLE)`** without the DECIMAL step, alone or in a quotient, also computed
//!   inside the window's order key: DuckDB's DOUBLE of the DECIMAL(38, s) sum is RN(K / 10^s),
//!   `gqe_decimal_range(K, 2^53)` keeps K exact in DOUBLE.
//! - **Grouping sets**: the aggregate may group by ROLLUP, CUBE or several sets (its outputs are
//!   the distinct keys, `__grouping_id`, then the measures); after F12's expansion each UNION ALL
//!   branch lowers its own sums, and every branch must lower the same columns.
//!
//! F31 (experiment/design/F31-SUM-MINUS-WINDOW-AVG.md, Prod-DS query_42, query_56, query_70)
//! adds the sort key **`S - A`** (and A itself): S a SUM of a stored DECIMAL of an ordinary
//! aggregate, A `AVG(S') OVER (PARTITION BY ..)` of such a SUM over the whole partition. DuckDB
//! computes DECIMAL minus DOUBLE in DOUBLE: RN(K / 10^s) minus its AVG of the non-NULL sums. The
//! aggregate below A's window also outputs the count of each averaged SUM's values (a hidden
//! column, [`Low::Count`]); the window becomes three SUM windows (of K, of the counts, of the
//! non-NULL sums) and A is `gqe_decimal_avg(gqe_decimal_checked_sum(..), groups, s)`. `S - A`,
//! its `abs`, its DOUBLE cast and its quotient by A are computed in DOUBLE in sort keys,
//! projections and conditions (compared with literals); [`check_lowered_sorts`] requires every
//! computed DOUBLE or DECIMAL sort key of the final plan to be such a lowered value.
//!
//! Only the lineage of RANK order keys (not ROW_NUMBER, not PARTITION BY) is lowered; the other
//! consumers of a lowered AVG are pass-through columns, comparisons with an integer, integral
//! DECIMAL or finite DOUBLE literal, bare sort keys, the RANK order key itself and the root
//! output; a lowered SUM is read only by its cast chain, as the RANK order key or as a root
//! output. Anything else fails the lowering, and the
//! statement is planned again as the base plans it ([`crate::validate::gqe_plan`]), so it keeps
//! the base's refusal byte for byte. Every RANK or ROW_NUMBER order key of type DOUBLE or DECIMAL
//! in the final plan must be such a lowered value ([`check_lowered_keys`]).
//!
//! F32 (experiment/design/F32-Q10-EXACT-SUMS.md, Prod-DS query_10) sorts by exact DECIMAL sums
//! ([`lower_sort_sums`]). Its trigger is a semantic plan shape, never a query's identity or text:
//! a key of the statement's final Sort is `COALESCE(S1, 0) + COALESCE(S2, 0)` or
//! `COALESCE(S1, 0) - COALESCE(S2, 0)` (also as `CASE WHEN S IS NOT NULL THEN S ELSE 0 END`),
//! read directly or as a projected column, S1 and S2 SUMs of stored DECIMALs of equal scale
//! reached through projections, aliases, filters and INNER or LEFT joins, and every other DECIMAL
//! key of that Sort is such a SUM itself. Then the lineage of these keys is lowered: each SUM is
//! its checked exact sum K (|K| <= 2^62 - 1, NULL for no value or a NULL-extended row, as
//! DuckDB's), the difference or sum of two is the INT64 `coalesce(K1, 0) +/- coalesce(K2, 0)`
//! ([`Low::Total`], |value| < 2^63, DuckDB's DECIMAL(38, s) value), the Sort orders by these
//! integers (DuckDB's DECIMAL order, ties included) and a root output is
//! `gqe_decimal_unscale(K, s)`. Any other consumer of these values fails the lowering, and the
//! base plan stays byte for byte.
//!
//! F34 (experiment/design/F34-Q46-RUNNING-WINDOWS.md, Prod-DS query_46) runs running windows
//! over exact DECIMAL sums ([`lower_running_sums`]). Its trigger is a semantic plan shape: a
//! running SUM, MIN or MAX (`UNBOUNDED PRECEDING` to `CURRENT ROW`, [`is_running`]) whose argument
//! is a column that is a SUM of stored DECIMALs ([`decimal_sum_at`]) or such a running window of
//! one, reached through bare columns of projections, aliases, filters, sorts, limits, joins of any
//! type and window inputs ([`running_sum_at`]). Then each such SUM is its checked exact sum K, the
//! running windows run over K (BIGINT: the sum of K, or the K of a row; the GPU fails loudly if a
//! running sum leaves BIGINT, DuckDB's HUGEINT), a comparison of two such values of equal scale
//! compares K, a sort key orders by K and a root output is `gqe_decimal_unscale(K, s)`. A FULL
//! join's NULL-extended K is NULL, as DuckDB's sum. Any other consumer fails the lowering, and the
//! statement is refused ([`crate::validate`]) if a running window over a DOUBLE or DECIMAL value
//! remains.
//!
//! NaN, infinities and -0.0 order differently in DuckDB; the GPU's ordered window refuses them in
//! every FLOAT64 order key. `gqe_decimal_avg` and the unscale never produce them (a zero sum is
//! +0.0); a quotient can (0 / 0, 0 / negative) and then fails loudly on the GPU.

use std::any::Any;
use std::collections::HashSet;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, Float64Array, Int64Array};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::expr::{AggregateFunction, Case, WindowFunction};
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, ColumnarValue, Distinct, Expr, ExprSchemable, Filter, JoinType,
    LogicalPlan, Operator, Projection, ScalarFunctionArgs, ScalarUDFImpl, Signature, SubqueryAlias,
    Volatility, Window, lit,
};

use crate::decimal::{
    CHECKED_SUM, MAX_DEPTH, Source, address, bare_column, call, column_at, count_limit,
    is_plain_sum, scale, source, source_column, strip_alias, unscale,
};
use crate::guard::{GQE_TYPE_KEY, LOAD_RULE_KEY, SOURCE_TYPE_KEY};

/// `gqe_decimal_avg(sum, count, s)`: DuckDB's AVG of a DECIMAL of scale s from the exact sum of
/// its scaled integers.
pub const AVG: &str = "gqe_decimal_avg";
/// `gqe_decimal_range(k, limit)`: `k`; fails if |k| >= limit (DuckDB's CAST to DECIMAL(p, t)).
pub const RANGE: &str = "gqe_decimal_range";

/// The bound of an INTEGER source: |v| <= 2^31.
const INTEGER_BOUND: u128 = 1 << 31;

/// The largest precision of the DECIMAL cast (its DOUBLE is RN(K / 10^s) up to 15 digits).
const CAST_DIGITS: u8 = 15;

/// The largest |S| that `gqe_decimal_avg` accepts: 2^62.
const AVG_SUM_LIMIT: i64 = 1 << 62;

/// N * 10^s of `gqe_decimal_avg` is below 2^53.
const AVG_DIVISOR_LIMIT: i64 = 1 << 53;

/// The reason of every F22a refusal (the base's reason is returned instead, see
/// [`crate::validate::gqe_plan`]).
const REFUSAL: &str = "GQE does not support this DOUBLE ranking key";

/// F35 r3: whether each of `casts` (projection address, output index) under `plan` is in the set
/// `only` of its node's output columns that reach the output unread ([`Lowering::check_dropped`]);
/// `found` counts the casts met.
fn output_only(
    plan: &LogicalPlan,
    only: &HashSet<usize>,
    casts: &[(usize, usize)],
    found: &mut usize,
    depth: usize,
) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    for (node, index) in casts {
        if *node == address(plan) {
            *found += 1;
            if !only.contains(index) {
                return false;
            }
        }
    }
    let index_of = |input: &LogicalPlan, c: &Column| input.schema().index_of_column(c).ok();
    let below: HashSet<usize> = match plan {
        LogicalPlan::Projection(p) => {
            let mut passed = HashSet::new();
            let mut read = HashSet::new();
            for (k, e) in p.expr.iter().enumerate() {
                match bare_column(e, &p.input) {
                    Some(j) if only.contains(&k) => {
                        passed.insert(j);
                    }
                    _ => read.extend(e.column_refs().into_iter().filter_map(|c| index_of(&p.input, c))),
                }
            }
            passed.difference(&read).copied().collect()
        }
        LogicalPlan::Sort(s) => {
            let mut set = only.clone();
            for e in &s.expr {
                for c in e.expr.column_refs() {
                    if let Some(j) = index_of(&s.input, c) {
                        set.remove(&j);
                    }
                }
            }
            set
        }
        LogicalPlan::Limit(_) | LogicalPlan::SubqueryAlias(_) => only.clone(),
        _ => HashSet::new(),
    };
    plan.inputs()
        .into_iter()
        .all(|input| output_only(input, &below, casts, found, depth + 1))
}

/// F35 r4: whether the optimized `plan` has a RANK over an exact value that [`lower_ranks`]
/// lowers (its trigger; without it F22a declines).
pub fn has_rank_keys(plan: &LogicalPlan) -> Result<bool> {
    required_columns(plan).map(|marks| !marks.required.is_empty())
}

/// F35 r4: whether `plan` has F32's trigger ([`lower_sort_sums`]).
pub fn has_sort_sums(plan: &LogicalPlan) -> bool {
    sort_sum_marks(plan, false).is_some()
}

/// F35 r4: whether `plan` has F34's trigger ([`lower_running_sums`]).
pub fn has_running_sums(plan: &LogicalPlan) -> bool {
    running_marks(plan, false).is_some()
}

/// F35 r2/r3: the refusal of [`Lowering::check_dropped`], which `validate::lower_sort_sums` passes
/// on instead of falling back to the FLOAT64 sums (Codex review-f34r3-f35-r2).
pub const DROPPED_ABOVE_SEMI_ANTI: &str = "GQE does not support a DOUBLE quotient or condition \
     over exact sums whose lineage passes a semi or anti join: DuckDB compares 0 / 0 = NaN above \
     every number, cuDF's comparison does not";

fn refuse<T>(why: impl std::fmt::Display) -> Result<T> {
    plan_err!("{REFUSAL} (F22a: {why})")
}

// ------------------------------------------------------------------------------------------------
// The mode of the planning thread.

thread_local! {
    /// (F22a enabled, a key was admitted or deferred) for the planning of the current thread.
    static MODE: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// Enables F22a while it lives: the guard admits the recognized RANK keys and the planning rules
/// defer the recognized grouping keys. `validate::gqe_plan` holds it for its F22a attempt only.
pub(crate) struct Mode {
    previous: (bool, bool),
}

impl Mode {
    pub(crate) fn enable() -> Self {
        let previous = MODE.with(|m| m.replace((true, false)));
        Mode { previous }
    }

    /// Whether a key was admitted or deferred since [`Mode::enable`].
    pub(crate) fn happened(&self) -> bool {
        MODE.with(|m| m.get().1)
    }
}

impl Drop for Mode {
    fn drop(&mut self) {
        MODE.with(|m| m.set(self.previous));
    }
}

/// Whether F22a is enabled on this thread.
pub(crate) fn enabled() -> bool {
    MODE.with(|m| m.get().0)
}

/// Records that a key was admitted or deferred.
pub(crate) fn note() {
    MODE.with(|m| m.set((m.get().0, true)));
}

// ------------------------------------------------------------------------------------------------
// Recognition (the guard, the deferral and the lowering share it; any phase of the plan).

/// A summand of an admitted SUM: the scale of its integers K and the bound of |K|; `product`
/// (F43b) if its bound is checked per group at run time ([`Input::Product`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Summand {
    scale: u32,
    bound: u128,
    product: bool,
}

/// The input of a summand: a stored DECIMAL or an integer column, or (F43b, Prod-DS query_35) the
/// product of a stored DECIMAL and an integer column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Decimal(Source),
    Integer,
    Product(Source),
}

impl Input {
    fn summand(self) -> Summand {
        match self {
            Input::Decimal(s) => Summand {
                scale: s.scale,
                bound: s.bound(),
                product: false,
            },
            Input::Integer => Summand {
                scale: 0,
                bound: INTEGER_BOUND,
                product: false,
            },
            Input::Product(s) => Summand {
                scale: s.scale,
                bound: s.bound() * INTEGER_BOUND,
                product: true,
            },
        }
    }
}

/// The largest |K| of a SUM that F16's INT64 accumulation keeps exact: 2^62 - 1.
const PRODUCT_SUM_LIMIT: i64 = (1 << 62) - 1;

/// A signed integer type.
fn is_integer(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    )
}

/// Whether `e` over `input` is a stored integer column of at most 32 bits (manifest TINYINT,
/// SMALLINT or INTEGER, stored as such) under widening integer casts (`written`: without any cast).
fn integer_source(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match strip_alias(e) {
        Expr::Column(c) => match input.schema().index_of_column(c) {
            Ok(index) => integer_source_at(input, index, depth + 1, written),
            Err(_) => false,
        },
        Expr::Cast(cast) if !written => {
            is_integer(&cast.data_type)
                && cast.expr.get_type(input.schema()).is_ok_and(|from| {
                    is_integer(&from) && integer_width(&from) <= integer_width(&cast.data_type)
                })
                && integer_source(&cast.expr, input, depth + 1, written)
        }
        _ => false,
    }
}

fn integer_width(t: &DataType) -> u32 {
    match t {
        DataType::Int8 => 8,
        DataType::Int16 => 16,
        DataType::Int32 => 32,
        _ => 64,
    }
}

/// [`integer_source`] of output column `index` of `plan`.
fn integer_source_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| integer_source(e, &p.input, depth, written)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => {
            integer_source_at(plan.inputs()[0], index, depth + 1, written)
        }
        // A semi or anti join outputs rows of its left input, with its columns (F35); r2: only in
        // a query whose semi/anti joins are sound (crate::semi_anti::SoundSources).
        LogicalPlan::Join(j)
            if matches!(j.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
                && crate::semi_anti::pass_semi_anti() =>
        {
            integer_source_at(&j.left, index, depth + 1, written)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return false;
            }
            match index < left {
                true => integer_source_at(&j.left, index, depth + 1, written),
                false => integer_source_at(&j.right, index - left, depth + 1, written),
            }
        }
        LogicalPlan::TableScan(scan) => {
            let field = scan.projected_schema.field(index);
            let metadata = field.metadata();
            let (Some(source), Some(rule), Some(gqe)) = (
                metadata.get(SOURCE_TYPE_KEY),
                metadata.get(LOAD_RULE_KEY),
                metadata.get(GQE_TYPE_KEY),
            ) else {
                return false;
            };
            // One width in the source, the GQE declaration and the stored field (as the guard's
            // integer class; Codex F22a r1 B).
            let stored = match source.as_str() {
                "TINYINT" => DataType::Int8,
                "SMALLINT" => DataType::Int16,
                "INTEGER" => DataType::Int32,
                _ => return false,
            };
            rule == "none" && gqe == source && *field.data_type() == stored
        }
        _ => false,
    }
}

/// The input of a summand operand: a stored DECIMAL ([`source`]) or an integer source. In the
/// `written` plan without any cast: DataFusion's coercions come later, any written cast is refused.
/// F43b: also `d * i` (either order) of a stored DECIMAL d and an integer source i ([`product`]).
fn summand_input(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> Option<Input> {
    if let Some(s) = decimal_operand(e, input, depth, written) {
        return Some(Input::Decimal(s));
    }
    if integer_source(e, input, depth, written) {
        return Some(Input::Integer);
    }
    product(e, input, depth, written).map(|(s, ..)| Input::Product(s))
}

/// A stored DECIMAL ([`source`]; in the `written` plan [`plain_source`], without any cast).
fn decimal_operand(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> Option<Source> {
    match written {
        true => plain_source(e, input, depth),
        false => source(e, input, depth),
    }
}

/// The integer source `e` as a factor of [`product`]: an [`integer_source`], or in the coerced
/// plan DataFusion's cast of one to a DECIMAL of scale 0 that holds every value of its type (the
/// multiplication's coercion). Returns the integer expression without that cast.
fn integer_factor<'e>(
    e: &'e Expr,
    input: &LogicalPlan,
    depth: usize,
    written: bool,
) -> Option<&'e Expr> {
    if integer_source(e, input, depth, written) {
        return Some(strip_alias(e));
    }
    match strip_alias(e) {
        Expr::Cast(cast) if !written => {
            let DataType::Decimal128(p, 0) = cast.data_type else {
                return None;
            };
            let digits = integer_digits(&cast.expr.get_type(input.schema()).ok()?)?;
            (u32::from(p) >= digits && integer_source(&cast.expr, input, depth, written))
                .then_some(strip_alias(&cast.expr))
        }
        _ => None,
    }
}

/// F43b (experiment/design/F43-HARD-SINGLES.md, Prod-DS query_35): `d * i` or `i * d` of a stored
/// DECIMAL d of scale s and precision p ([`decimal_operand`]) and an integer source i
/// ([`integer_factor`]) of q decimal digits (DuckDB's DECIMAL width of TINYINT 3, SMALLINT 5,
/// INTEGER 10) with p + q <= 18 ([`PRODUCT_DIGITS`]). DuckDB multiplies them as DECIMAL(p + q, s)
/// without an overflow check (it caps a wider product at DECIMAL(18, s) and fails at |K| >= 10^18,
/// Codex F43b r1), and a SUM of the products is their exact DECIMAL(38, s) sum. The row's scaled
/// integer K(d) * i has |K| < 10^p * 10^q <= 10^18 < 2^60, exact in INT64; the static bound of a
/// SUM's count would admit only a few rows, so the lowering checks each group's bound at run time
/// instead ([`Lowering::aggregate`]). Returns (d's source, d, i, the plan over which d and i are
/// expressions: `input`, or the input of the projection that computes the product as a common
/// subexpression).
fn product<'e>(
    e: &'e Expr,
    input: &'e LogicalPlan,
    depth: usize,
    written: bool,
) -> Option<Factors<'e>> {
    // In the coerced plan, a value-preserving DECIMAL cast of the product (the common type of a
    // COALESCE with an integer literal): the same scale, at least the product's precision.
    if let Expr::Cast(cast) = strip_alias(e)
        && !written
    {
        let (DataType::Decimal128(p2, s2), Ok(DataType::Decimal128(p1, s1))) =
            (&cast.data_type, cast.expr.get_type(input.schema()))
        else {
            return None;
        };
        if *s2 != s1 || *p2 < p1 {
            return None;
        }
        let found = product(&cast.expr, input, depth + 1, written)?;
        return (i64::from(found.0.scale) == i64::from(s1)).then_some(found);
    }
    // DataFusion's common subexpression elimination computes the product in a projection below
    // the aggregate (`__common_expr_n`): its definition there.
    if let (Expr::Column(c), LogicalPlan::Projection(p)) = (strip_alias(e), input) {
        let index = p.schema.index_of_column(c).ok()?;
        return product(p.expr.get(index)?, &p.input, depth + 1, written);
    }
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Multiply,
        right,
    }) = strip_alias(e)
    else {
        return None;
    };
    let ordered = |d: &'e Expr, i: &'e Expr| -> Option<Factors<'e>> {
        let s = decimal_operand(d, input, depth + 1, written)?;
        let i = integer_factor(i, input, depth + 1, written)?;
        // DuckDB's product type DECIMAL(p + q, s) holds every product (p + q <= 18).
        let digits = integer_digits(&i.get_type(input.schema()).ok()?)?;
        (s.precision + digits <= PRODUCT_DIGITS).then_some((s, d, i, input))
    };
    ordered(left, right).or_else(|| ordered(right, left))
}

/// A [`product`]'s DECIMAL source, its DECIMAL and integer factors, and the plan over which they
/// are expressions.
type Factors<'e> = (Source, &'e Expr, &'e Expr, &'e LogicalPlan);

/// The widest DECIMAL product that DuckDB computes without an overflow check (its DECIMAL(18)
/// limit, the INT64 representation): the digits of a [`product`]'s factors.
const PRODUCT_DIGITS: u32 = 18;

/// DuckDB's decimal digits of an integer type (its DECIMAL width in a DECIMAL product).
fn integer_digits(t: &DataType) -> Option<u32> {
    match t {
        DataType::Int8 => Some(3),
        DataType::Int16 => Some(5),
        DataType::Int32 => Some(10),
        _ => None,
    }
}

/// The integer `v` over `input` as BIGINT.
fn bigint(v: &Expr, input: &LogicalPlan) -> Option<Expr> {
    let v = strip_alias(v).clone();
    match v.get_type(input.schema()).ok()? {
        DataType::Int64 => Some(v),
        _ => Some(Expr::Cast(datafusion::logical_expr::Cast::new(
            Box::new(v),
            DataType::Int64,
        ))),
    }
}

/// F43b: the row integers K(d) * i of the [`product`] `e` over `input` (BIGINT, exact), and the
/// plan over which they are expressions ([`product`]'s fourth component, Codex F43b r1).
fn product_k<'e>(
    e: &'e Expr,
    input: &'e LogicalPlan,
    s: Source,
) -> Option<(Expr, &'e LogicalPlan)> {
    let (found, d, i, over) = product(e, input, 0, false)?;
    if found != s {
        return None;
    }
    let d = scale(Expr::Column(source_column(d)?.clone()), s.scale);
    Some((d * bigint(i, over)?, over))
}

/// The stored DECIMAL source of `e` over `input` without any cast in its lineage (columns through
/// projections and row-preserving pass-through nodes): its values, scale and AVG are DuckDB's.
fn plain_source(e: &Expr, input: &LogicalPlan, depth: usize) -> Option<Source> {
    if depth > MAX_DEPTH {
        return None;
    }
    match strip_alias(e) {
        Expr::Column(c) => {
            let index = input.schema().index_of_column(c).ok()?;
            plain_source_at(input, index, depth + 1)
        }
        _ => None,
    }
}

/// [`plain_source`] of output column `index` of `plan`.
fn plain_source_at(plan: &LogicalPlan, index: usize, depth: usize) -> Option<Source> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => plain_source(p.expr.get(index)?, &p.input, depth),
        LogicalPlan::Union(u) => {
            let mut found: Option<Source> = None;
            for input in &u.inputs {
                let s = plain_source_at(input, index, depth + 1)?;
                if found.is_some_and(|f| f != s) {
                    return None;
                }
                found = Some(s);
            }
            found
        }
        LogicalPlan::Distinct(Distinct::All(input)) => plain_source_at(input, index, depth + 1),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => plain_source_at(plan.inputs()[0], index, depth + 1),
        // A semi or anti join outputs rows of its left input, with its columns (F35); r2: only in
        // a query whose semi/anti joins are sound (crate::semi_anti::SoundSources).
        LogicalPlan::Join(j)
            if matches!(j.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
                && crate::semi_anti::pass_semi_anti() =>
        {
            plain_source_at(&j.left, index, depth + 1)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => plain_source_at(&j.left, index, depth + 1),
                false => plain_source_at(&j.right, index - left, depth + 1),
            }
        }
        // The stored column itself (F16's manifest check).
        LogicalPlan::TableScan(_) => {
            let column = Column::from(plan.schema().qualified_field(index));
            source(&Expr::Column(column), plan, depth + 1)
        }
        _ => None,
    }
}

/// The integer default c of a COALESCE or CASE summand: an integer literal of at most 32 bits
/// (DuckDB types it INTEGER at most, whose common type with a DECIMAL(p <= 18, s) keeps scale s).
/// In the `written` plan the literal itself, without any cast (a typed default such as
/// `CAST(0 AS DECIMAL(38,0))` changes DuckDB's common type; Codex F22a r1 A1).
fn default_value(e: &Expr, written: bool) -> Option<i128> {
    let c = match (written, strip_alias(e)) {
        (true, Expr::Literal(ScalarValue::Int64(Some(c)), _)) => i128::from(*c),
        (true, Expr::Literal(ScalarValue::Int32(Some(c)), _)) => i128::from(*c),
        (true, _) => return None,
        (false, e) => integer_literal(e)?,
    };
    (c.unsigned_abs() <= i32::MAX as u128).then_some(c)
}

/// The integer value c of an integer literal or an integral DECIMAL literal, under casts to
/// integer or DECIMAL types (a DOUBLE, a NULL or a fractional value is none).
fn integer_literal(e: &Expr) -> Option<i128> {
    match strip_alias(e) {
        Expr::Cast(cast) => match &cast.data_type {
            t if is_integer(t) || matches!(t, DataType::Decimal128(..)) => {
                integer_literal(&cast.expr)
            }
            _ => None,
        },
        Expr::Literal(v, _) => match v {
            ScalarValue::Int8(Some(x)) => Some(i128::from(*x)),
            ScalarValue::Int16(Some(x)) => Some(i128::from(*x)),
            ScalarValue::Int32(Some(x)) => Some(i128::from(*x)),
            ScalarValue::Int64(Some(x)) => Some(i128::from(*x)),
            ScalarValue::Decimal128(Some(x), _, s) if *s >= 0 => {
                let f = 10i128.checked_pow(u32::try_from(*s).ok()?)?;
                (x % f == 0).then_some(x / f)
            }
            _ => None,
        },
        _ => None,
    }
}

/// The definition of the column `e` in the projection `input` (common subexpressions), or `e`.
fn defined<'e>(e: &'e Expr, input: &'e LogicalPlan) -> &'e Expr {
    match (strip_alias(e), input) {
        (Expr::Column(c), LogicalPlan::Projection(p)) => match p.schema.index_of_column(c) {
            Ok(index) => strip_alias(&p.expr[index]),
            Err(_) => strip_alias(e),
        },
        (e, _) => e,
    }
}

/// `coalesce(v, c)` or `CASE WHEN v IS NOT NULL THEN v ELSE c END` over `input`: (v, c). The
/// condition and the value may be columns of the projection `input` defined as `x IS NOT NULL`
/// and `x` (common subexpression elimination).
fn defaulted<'e>(e: &'e Expr, input: &LogicalPlan) -> Option<(&'e Expr, &'e Expr)> {
    match strip_alias(e) {
        Expr::ScalarFunction(f) if f.name() == "coalesce" && f.args.len() == 2 => {
            Some((&f.args[0], &f.args[1]))
        }
        Expr::Case(Case {
            expr: None,
            when_then_expr,
            else_expr: Some(otherwise),
        }) if when_then_expr.len() == 1 => {
            let (when, then) = &when_then_expr[0];
            let tested_value = match defined(when, input) {
                Expr::IsNotNull(tested) => {
                    strip_alias(tested) == strip_alias(then)
                        || strip_alias(tested) == defined(then, input)
                }
                _ => false,
            };
            tested_value.then_some((then.as_ref(), otherwise.as_ref()))
        }
        _ => None,
    }
}

/// The summand `e` of an admitted SUM over `input`: (its input, the integer default c if any).
fn summand_parts(
    e: &Expr,
    input: &LogicalPlan,
    depth: usize,
    written: bool,
) -> Option<(Input, Option<i128>)> {
    if let Some(i) = summand_input(e, input, depth, written) {
        return Some((i, None));
    }
    let (value, default) = defaulted(e, input)?;
    let i = summand_input(value, input, depth, written)?;
    Some((i, Some(default_value(default, written)?)))
}

/// The class of the summand `e` over `input`.
fn summand(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> Option<Summand> {
    let (i, default) = summand_parts(e, input, depth, written)?;
    let mut s = i.summand();
    if let Some(c) = default {
        let k = c.checked_mul(10i128.checked_pow(s.scale)?)?;
        s.bound = s.bound.max(k.unsigned_abs());
    }
    Some(s)
}

/// `AVG` without DISTINCT, FILTER, ORDER BY or null treatment, of one argument.
fn is_plain_avg(f: &AggregateFunction) -> bool {
    f.func.name() == "avg"
        && f.params.args.len() == 1
        && !f.params.distinct
        && f.params.filter.is_none()
        && f.params.order_by.is_empty()
        && f.params.null_treatment.is_none()
}

/// The source of an admitted AVG over `input`: a stored DECIMAL without any cast in its lineage,
/// in every phase (a value-preserving cast changes the scale of DuckDB's AVG; Codex F22a r1 A3).
fn averaged(f: &AggregateFunction, input: &LogicalPlan, depth: usize) -> Option<Source> {
    match is_plain_avg(f) {
        true => plain_source(&f.params.args[0], input, depth),
        false => None,
    }
}

/// The summand of an admitted SUM over `input`, not a [`product`]: the cast chains of F22a and
/// F28 (`CAST(SUM(x) AS DECIMAL(p, t))`, `CAST(SUM(x) AS DOUBLE)`) keep the base's refusal of a sum
/// of products (F43b admits it as a bare ranked SUM only, [`summed_key`]).
fn summed(
    f: &AggregateFunction,
    input: &LogicalPlan,
    depth: usize,
    written: bool,
) -> Option<Summand> {
    summed_key(f, input, depth, written).filter(|s| !s.product)
}

/// The summand of an admitted SUM over `input` that is itself a RANK key (or the lowering's
/// summand), F43b's products included.
fn summed_key(
    f: &AggregateFunction,
    input: &LogicalPlan,
    depth: usize,
    written: bool,
) -> Option<Summand> {
    match is_plain_sum(f) {
        true => summand(&f.params.args[0], input, depth, written),
        false => None,
    }
}

/// The measure (index into `aggr_expr`) of output column `index` of `a`, if it is one: after the
/// keys, and for an aggregate over grouping sets (F28; written and coerced plans, before F12's
/// expansion) after its distinct keys and DataFusion's `__grouping_id`.
fn measure_index(a: &Aggregate, index: usize) -> Option<usize> {
    let keys = match a.group_expr.as_slice() {
        [Expr::GroupingSet(set)] => set.distinct_expr().len() + 1,
        groups if groups.iter().any(|g| matches!(g, Expr::GroupingSet(_))) => return None,
        groups => groups.len(),
    };
    index.checked_sub(keys)
}

/// The output column `index` of `plan` traced through pass-through nodes to an aggregate output:
/// (the aggregate, the aggregate expression).
fn aggregate_output(
    plan: &LogicalPlan,
    index: usize,
    depth: usize,
) -> Option<(&Aggregate, &AggregateFunction)> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => {
            let i = bare_column(p.expr.get(index)?, &p.input)?;
            aggregate_output(&p.input, i, depth + 1)
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => aggregate_output(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Window(w) => match index < w.input.schema().fields().len() {
            true => aggregate_output(&w.input, index, depth + 1),
            false => None,
        },
        LogicalPlan::Aggregate(a) => {
            match strip_alias(a.aggr_expr.get(measure_index(a, index)?)?) {
                Expr::AggregateFunction(f) => Some((a, f)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The DOUBLE cast of a SUM: `CAST(CAST(inner AS DECIMAL(p, t)) AS DOUBLE)` (F22a, `Some((p,
/// t))`) or (F28, Prod-DS query_21) `CAST(inner AS DOUBLE)` of an inner that is no cast (`None`).
fn cast_chain(e: &Expr) -> Option<(&Expr, Option<(u8, i8)>)> {
    let Expr::Cast(outer) = strip_alias(e) else {
        return None;
    };
    if outer.data_type != DataType::Float64 {
        return None;
    }
    match strip_alias(&outer.expr) {
        Expr::Cast(inner) => match inner.data_type {
            DataType::Decimal128(p, t) => Some((&inner.expr, Some((p, t)))),
            _ => None,
        },
        _ => Some((&outer.expr, None)),
    }
}

/// The admitted cast chain `e` over `input`: (the scale s of the sum's integers, the limit of
/// |K| ([`cast_limit`])).
fn cast_sum(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> Option<(u32, i64)> {
    let (inner, form) = cast_chain(e)?;
    let index = bare_column(inner, input)?;
    let s = sum_scale(input, index, depth + 1, written)?;
    cast_limit(s, form).map(|limit| (s, limit))
}

/// The scale s of the integers of the admitted SUM that output column `index` of `plan` is,
/// through pass-through nodes and (F28) the branches of a UNION ALL (F12's expansion of grouping
/// sets), every branch a SUM of the same scale.
fn sum_scale(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> Option<u32> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Union(u) => {
            let mut scales = u
                .inputs
                .iter()
                .map(|i| sum_scale(i, index, depth + 1, written));
            let first = scales.next()??;
            scales.all(|s| s == Some(first)).then_some(first)
        }
        LogicalPlan::Projection(p) => {
            let i = bare_column(p.expr.get(index)?, &p.input)?;
            sum_scale(&p.input, i, depth + 1, written)
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => sum_scale(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Window(w) => match index < w.input.schema().fields().len() {
            true => sum_scale(&w.input, index, depth + 1, written),
            false => None,
        },
        LogicalPlan::Aggregate(_) => {
            let (a, f) = aggregate_output(plan, index, depth + 1)?;
            summed(f, &a.input, depth + 1, written).map(|s| s.scale)
        }
        _ => None,
    }
}

/// The limit of |K| for integers K of scale s under the cast `form`: for DECIMAL(p, t), 10^(p - t +
/// s) if s <= t <= p <= 15; for the direct DOUBLE cast (F28), 2^53. DuckDB's DOUBLE of the
/// DECIMAL(38, s) sum is RN(K / 10^s) for |K| < 2^53 (its integer K is exact in DOUBLE, one
/// rounding division); a larger |K| fails loudly.
fn cast_limit(s: u32, form: Option<(u8, i8)>) -> Option<i64> {
    let Some((p, t)) = form else {
        return Some(1i64 << 53);
    };
    let t = u32::try_from(t).ok()?;
    let p = u32::from(p);
    (s <= t && t <= p && p <= u32::from(CAST_DIGITS)).then(|| 10i64.pow(p - t + s))
}

/// Whether the quotient operand `e` over `input` is an admitted cast chain, or a column defined by
/// one through pass-through nodes (a common subexpression in a projection below).
fn cast_operand(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    if cast_sum(e, input, depth + 1, written).is_some() {
        return true;
    }
    match bare_column(e, input) {
        Some(index) => cast_operand_at(input, index, depth + 1, written),
        None => false,
    }
}

/// [`cast_operand`] of output column `index` of `plan`.
fn cast_operand_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| cast_operand(e, &p.input, depth + 1, written)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => cast_operand_at(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Window(w) => {
            index < w.input.schema().fields().len()
                && cast_operand_at(&w.input, index, depth + 1, written)
        }
        _ => false,
    }
}

/// Whether `e` over `input` is an exact F22a value: an admitted AVG (also through columns), an
/// admitted cast chain, or the quotient of two.
fn exact(e: &Expr, input: &LogicalPlan, depth: usize, written: bool, sum_key: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match strip_alias(e) {
        Expr::Column(c) => match input.schema().index_of_column(c) {
            Ok(index) => exact_at(input, index, depth + 1, written, sum_key),
            Err(_) => false,
        },
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => {
            cast_operand(left, input, depth + 1, written)
                && cast_operand(right, input, depth + 1, written)
        }
        Expr::AggregateFunction(f) => {
            averaged(f, input, depth + 1).is_some()
                || (sum_key && summed_key(f, input, depth + 1, written).is_some())
        }
        e => cast_sum(e, input, depth + 1, written).is_some(),
    }
}

/// [`exact`] of output column `index` of `plan`.
fn exact_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool, sum_key: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| exact(e, &p.input, depth, written, sum_key)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => {
            exact_at(plan.inputs()[0], index, depth + 1, written, sum_key)
        }
        LogicalPlan::Window(w) => {
            index < w.input.schema().fields().len()
                && exact_at(&w.input, index, depth + 1, written, sum_key)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return false;
            }
            match index < left {
                true => exact_at(&j.left, index, depth + 1, written, sum_key),
                false => exact_at(&j.right, index - left, depth + 1, written, sum_key),
            }
        }
        LogicalPlan::Union(u) => {
            !u.inputs.is_empty()
                && u.inputs
                    .iter()
                    .all(|i| exact_at(i, index, depth + 1, written, sum_key))
        }
        LogicalPlan::Aggregate(a) => {
            let Some(j) = measure_index(a, index) else {
                return false;
            };
            match a.aggr_expr.get(j).map(strip_alias) {
                Some(Expr::AggregateFunction(f)) => {
                    averaged(f, &a.input, depth + 1).is_some()
                        || (sum_key && summed_key(f, &a.input, depth + 1, written).is_some())
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Whether the RANK order key `key` over `input` is an exact F22a value, which the guard admits
/// in F22a mode (`guard::verified_ordered_window`). In the `written` plan only the reviewed forms
/// without any further cast: AVG of a stored DECIMAL column, `CAST(CAST(SUM(v) AS DECIMAL(p, t))
/// AS DOUBLE)` or (F28) `CAST(SUM(v) AS DOUBLE)` of a stored column v or `COALESCE(v, c)` (or its
/// CASE) with an integer literal c, quotients of two such casts, and (F28) `SUM(v)` itself, ranked
/// by its exact integers K. The aggregate may group by grouping sets (F28).
pub(crate) fn exact_key(key: &Expr, input: &LogicalPlan, written: bool) -> bool {
    exact(key, input, 0, written, true)
}

/// Whether the [`exact_key`] `key` over `input` is one of the forms F22a admitted before F28
/// (a7f1fd2): an admitted AVG, `CAST(CAST(SUM(v) AS DECIMAL(p, t)) AS DOUBLE)` of an ordinary
/// aggregate's SUM, or a quotient of two, without grouping sets; the key itself a column or the
/// AVG (a7f1fd2 did not lower a cast chain or quotient computed in the window). Only these keep
/// F22a's path for their grouping keys (`guard::verified_ordered_window`); every measure F28 adds
/// (a bare SUM, a direct DOUBLE cast, a SUM over a UNION, grouping sets, a key computed in the
/// window) has its grouping keys checked on their own (Codex F28a r3).
pub(crate) fn f22a_key(key: &Expr, input: &LogicalPlan, written: bool) -> bool {
    matches!(
        strip_alias(key),
        Expr::Column(_) | Expr::AggregateFunction(_)
    ) && base(key, input, 0, written)
}

/// [`f22a_key`] of `e` over `input`.
fn base(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match strip_alias(e) {
        Expr::Column(c) => match input.schema().index_of_column(c) {
            Ok(index) => base_at(input, index, depth + 1, written),
            Err(_) => false,
        },
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => {
            base_operand(left, input, depth + 1, written)
                && base_operand(right, input, depth + 1, written)
        }
        Expr::AggregateFunction(f) => averaged(f, input, depth + 1).is_some(),
        e => base_cast_sum(e, input, depth + 1, written),
    }
}

/// [`base`] of output column `index` of `plan`.
fn base_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| base(e, &p.input, depth, written)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => {
            base_at(plan.inputs()[0], index, depth + 1, written)
        }
        LogicalPlan::Window(w) => {
            index < w.input.schema().fields().len() && base_at(&w.input, index, depth + 1, written)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return false;
            }
            match index < left {
                true => base_at(&j.left, index, depth + 1, written),
                false => base_at(&j.right, index - left, depth + 1, written),
            }
        }
        LogicalPlan::Union(u) => {
            !u.inputs.is_empty()
                && u.inputs
                    .iter()
                    .all(|i| base_at(i, index, depth + 1, written))
        }
        LogicalPlan::Aggregate(a) => {
            let groups = a.group_expr.len();
            if index < groups || ordinary(a).is_none() {
                return false;
            }
            match a.aggr_expr.get(index - groups).map(strip_alias) {
                Some(Expr::AggregateFunction(f)) => averaged(f, &a.input, depth + 1).is_some(),
                _ => false,
            }
        }
        _ => false,
    }
}

/// `a` if it groups by no grouping set.
fn ordinary(a: &Aggregate) -> Option<&Aggregate> {
    (!a.group_expr
        .iter()
        .any(|g| matches!(g, Expr::GroupingSet(_))))
    .then_some(a)
}

/// The quotient operand `e` of [`base`]: a cast chain of [`base_cast_sum`], or a column defined by
/// one through pass-through nodes.
fn base_operand(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    if base_cast_sum(e, input, depth + 1, written) {
        return true;
    }
    match bare_column(e, input) {
        Some(index) => base_operand_at(input, index, depth + 1, written),
        None => false,
    }
}

/// [`base_operand`] of output column `index` of `plan`.
fn base_operand_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| base_operand(e, &p.input, depth + 1, written)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => base_operand_at(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Window(w) => {
            index < w.input.schema().fields().len()
                && base_operand_at(&w.input, index, depth + 1, written)
        }
        _ => false,
    }
}

/// F22a's cast chain `CAST(CAST(SUM(v) AS DECIMAL(p, t)) AS DOUBLE)` over `input`: the SUM an
/// ordinary aggregate's output through pass-through nodes (no UNION), within [`cast_limit`].
fn base_cast_sum(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> bool {
    let Some((inner, form @ Some(_))) = cast_chain(e) else {
        return false;
    };
    let Some(index) = bare_column(inner, input) else {
        return false;
    };
    let Some((a, f)) = aggregate_output(input, index, depth + 1) else {
        return false;
    };
    ordinary(a).is_some()
        && summed(f, &a.input, depth + 1, written)
            .is_some_and(|s| cast_limit(s.scale, form).is_some())
}

/// Whether the computed grouping key `key` over `input` (the UNION DISTINCT of query_48's
/// quotients) is an exact F22a value: `validate::check_plan` defers its refusal in F22a mode;
/// the final check after the lowering decides.
pub(crate) fn deferrable_key(key: &Expr, input: &LogicalPlan) -> bool {
    exact(key, input, 0, false, false)
}

// ------------------------------------------------------------------------------------------------
// F31: a DECIMAL SUM minus the partition-only window AVG of DECIMAL SUMs (Prod-DS query_42,
// query_56, query_70; experiment/design/F31-SUM-MINUS-WINDOW-AVG.md).

/// The origin of an output column for F31.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    /// The SUM of a stored DECIMAL (no default, no integer) of an ordinary aggregate, of the scale.
    Sum(u32),
    /// The partition-only window AVG of such a SUM.
    WindowAvg(u32),
}

/// The window AVG of F31: `avg(c)` of one bare column, a PARTITION BY, no ORDER BY, FILTER,
/// DISTINCT or null treatment, its frame the whole partition.
fn window_avg(e: &Expr) -> Option<&Expr> {
    use datafusion::logical_expr::{WindowFrameBound, WindowFrameUnits};
    let Expr::WindowFunction(function) = strip_alias(e) else {
        return None;
    };
    let p = &function.params;
    let frame = &p.window_frame;
    let whole = matches!(frame.start_bound, WindowFrameBound::Preceding(_))
        && frame.start_bound.is_unbounded()
        && match &frame.end_bound {
            WindowFrameBound::Following(_) => frame.end_bound.is_unbounded(),
            // Without ORDER BY every row of the partition is a peer of the current row.
            WindowFrameBound::CurrentRow => frame.units == WindowFrameUnits::Range,
            WindowFrameBound::Preceding(_) => false,
        };
    let plain = function.fun.name() == "avg"
        && p.args.len() == 1
        && !p.partition_by.is_empty()
        && p.order_by.is_empty()
        && p.filter.is_none()
        && p.null_treatment.is_none()
        && !p.distinct
        && whole;
    match strip_alias(p.args.first()?) {
        arg @ Expr::Column(_) if plain => Some(arg),
        _ => None,
    }
}

/// The F31 origin of the bare column `e` over `input`.
fn origin(e: &Expr, input: &LogicalPlan, depth: usize, written: bool) -> Option<Origin> {
    let index = bare_column(e, input)?;
    origin_at(input, index, depth + 1, written)
}

/// The F31 origin of output column `index` of `plan`: through projections of bare columns,
/// row-preserving pass-through nodes, joins that keep both sides and the input columns of windows.
fn origin_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> Option<Origin> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => origin(p.expr.get(index)?, &p.input, depth + 1, written),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => origin_at(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => origin_at(&j.left, index, depth + 1, written),
                false => origin_at(&j.right, index - left, depth + 1, written),
            }
        }
        LogicalPlan::Window(w) => {
            let inputs = w.input.schema().fields().len();
            if index < inputs {
                return origin_at(&w.input, index, depth + 1, written);
            }
            let arg = window_avg(w.window_expr.get(index - inputs)?)?;
            match origin(arg, &w.input, depth + 1, written)? {
                Origin::Sum(s) => Some(Origin::WindowAvg(s)),
                Origin::WindowAvg(_) => None,
            }
        }
        LogicalPlan::Aggregate(a) => {
            let a = ordinary(a)?;
            let Expr::AggregateFunction(f) =
                strip_alias(a.aggr_expr.get(measure_index(a, index)?)?)
            else {
                return None;
            };
            if !is_plain_sum(f) {
                return None;
            }
            match summand_parts(&f.params.args[0], &a.input, depth + 1, written)? {
                (Input::Decimal(s), None) => Some(Origin::Sum(s.scale)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// F31: whether the sort key `key` over `input` is `S - A` (S the SUM of a stored DECIMAL of an
/// ordinary aggregate, A the partition-only window AVG of such a SUM, both columns) or A itself.
/// DuckDB 1.5.6 computes `S - A` in DOUBLE: RN(K / 10^s) of the exact sum K minus its AVG, which
/// the lowering computes from the exact sums ([`lower_ranks`]).
pub(crate) fn f31_key(key: &Expr, input: &LogicalPlan, written: bool) -> bool {
    match strip_alias(key) {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Minus,
            right,
        }) => {
            matches!(origin(left, input, 0, written), Some(Origin::Sum(_)))
                && matches!(origin(right, input, 0, written), Some(Origin::WindowAvg(_)))
        }
        e @ Expr::Column(_) => matches!(origin(e, input, 0, written), Some(Origin::WindowAvg(_))),
        _ => false,
    }
}

/// The aggregate output (node address, index) that output column `index` of `plan` passes
/// through from (the [`origin_at`] path).
fn aggregate_source(plan: &LogicalPlan, index: usize, depth: usize) -> Option<(usize, usize)> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => {
            let i = bare_column(p.expr.get(index)?, &p.input)?;
            aggregate_source(&p.input, i, depth + 1)
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => aggregate_source(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => aggregate_source(&j.left, index, depth + 1),
                false => aggregate_source(&j.right, index - left, depth + 1),
            }
        }
        LogicalPlan::Window(w) => match index < w.input.schema().fields().len() {
            true => aggregate_source(&w.input, index, depth + 1),
            false => None,
        },
        LogicalPlan::Aggregate(_) => Some((address(plan), index)),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------
// Lowering (the optimized plan).

/// A lowered output column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Low {
    /// DuckDB's AVG as DOUBLE (was the DECIMAL or DOUBLE `avg`).
    Avg,
    /// The checked exact sum K (BIGINT) of integers of scale `scale` (was the SUM).
    Sum { scale: u32 },
    /// F31: the count of the values of a lowered SUM (BIGINT), a hidden column after the
    /// aggregate's outputs for the window AVG of the SUM ([`Lowering::f31_window`]).
    Count,
    /// F31: a projected F31 value ([`f31_operand`]), DuckDB's DOUBLE (DataFusion's common
    /// subexpressions project `S - A` or `CAST(ABS(S - A) AS DOUBLE)` below their uses): read
    /// above only as an F31 value ([`f31_value`]), a sort key or an output (Codex F31 r1 m5).
    Value,
    /// F32: `coalesce(K1, 0) +/- coalesce(K2, 0)` of two lowered SUMs of scale `scale` (BIGINT,
    /// |value| < 2^63), read above only as a sort key or an output.
    Total { scale: u32 },
}

/// Whether `e` refers to an input column that is lowered.
fn uses_lowered(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> bool {
    e.column_refs().iter().any(|c| {
        input
            .schema()
            .index_of_column(c)
            .is_ok_and(|i| lows.get(i).copied().flatten().is_some())
    })
}

/// The lowered column of `e` (a bare column, possibly aliased) over `input`.
fn lowered_column(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Option<(usize, Low)> {
    let index = bare_column(e, input)?;
    Some((index, lows.get(index).copied().flatten()?))
}

/// The columns to lower: (node address, output index).
#[derive(Default)]
struct Marks {
    /// F34: also follow running windows of lowered SUMs ([`is_running`]) to their arguments.
    running: bool,
    /// The output columns in the lineage of a RANK order key or an F31 sort key.
    required: HashSet<(usize, usize)>,
    /// F31: the aggregate outputs (SUMs) that a lowered window AVG averages; their aggregate
    /// also outputs the count of their values ([`Low::Count`]).
    sources: HashSet<(usize, usize)>,
}

/// Marks output column `index` of `plan` and the columns that it is computed from.
fn mark(plan: &LogicalPlan, index: usize, marks: &mut Marks, depth: usize) {
    if depth > MAX_DEPTH || !marks.required.insert((address(plan), index)) {
        return;
    }
    let mark_refs = |e: &Expr, input: &LogicalPlan, marks: &mut _| {
        for c in e.column_refs() {
            if let Ok(i) = input.schema().index_of_column(c) {
                mark(input, i, marks, depth + 1);
            }
        }
    };
    match plan {
        LogicalPlan::Projection(p) => {
            if let Some(e) = p.expr.get(index) {
                mark_refs(e, &p.input, marks);
            }
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => {
            mark(plan.inputs()[0], index, marks, depth + 1)
        }
        LogicalPlan::Window(w) => {
            let inputs = w.input.schema().fields().len();
            if index < inputs {
                mark(&w.input, index, marks, depth + 1);
            } else if let Some(arg) = w
                .window_expr
                .get(index - inputs)
                .and_then(|e| running_argument(e))
                .filter(|_| marks.running)
            {
                // F34: a running window of a lowered SUM, computed over its K.
                if let Some(i) = bare_column(arg, &w.input) {
                    mark(&w.input, i, marks, depth + 1);
                }
            } else if let Some(arg) = w.window_expr.get(index - inputs).and_then(window_avg) {
                // F31: the window AVG of a DECIMAL SUM, computed from the SUM's lowering.
                if matches!(origin(arg, &w.input, 0, false), Some(Origin::Sum(_))) {
                    let i = bare_column(arg, &w.input).expect("an origin is a column");
                    if let Some(source) = aggregate_source(&w.input, i, depth + 1) {
                        marks.sources.insert(source);
                        mark(&w.input, i, marks, depth + 1);
                    }
                }
            }
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() == left + j.right.schema().fields().len() {
                match index < left {
                    true => mark(&j.left, index, marks, depth + 1),
                    false => mark(&j.right, index - left, marks, depth + 1),
                }
            }
        }
        LogicalPlan::Union(u) => {
            for input in &u.inputs {
                mark(input, index, marks, depth + 1);
            }
        }
        // An aggregate output is marked itself: the aggregate lowers it.
        _ => {}
    }
}

/// The inner expressions of the cast chains of `e`: a cast chain, or a quotient of two.
fn cast_chain_operands(e: &Expr) -> Vec<&Expr> {
    match strip_alias(e) {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => match (cast_chain(left), cast_chain(right)) {
            (Some((l, _)), Some((r, _))) => vec![l, r],
            _ => vec![],
        },
        e => cast_chain(e)
            .map(|(inner, _)| vec![inner])
            .unwrap_or_default(),
    }
}

/// Whether `function` is a RANK.
fn is_rank(function: &WindowFunction) -> bool {
    function.fun.name() == "rank" && function.params.args.is_empty()
}

/// The lineage of the bare RANK order keys and (F31) of the sort keys `S - A` and `A` of `plan`
/// (subqueries are not lowered).
fn required_columns(plan: &LogicalPlan) -> Result<Marks> {
    let mut marks = Marks::default();
    let required = &mut marks;
    plan.apply(|node| {
        if let LogicalPlan::Sort(sort) = node {
            for key in &sort.expr {
                if f31_key(&key.expr, &sort.input, false) {
                    for c in key.expr.column_refs() {
                        if let Ok(i) = sort.input.schema().index_of_column(c) {
                            mark(&sort.input, i, required, 0);
                        }
                    }
                }
            }
        }
        if let LogicalPlan::Window(w) = node {
            for e in &w.window_expr {
                let Expr::WindowFunction(function) = strip_alias(e) else {
                    continue;
                };
                if !is_rank(function) {
                    continue;
                }
                for sort in &function.params.order_by {
                    // An integer key (an INTEGER SUM among them) is a key of the base grammar,
                    // never lowered: the plan keeps the base's (Codex F28a r1 A2).
                    if sort
                        .expr
                        .get_type(w.input.schema())
                        .is_ok_and(|t| t.is_integer())
                    {
                        continue;
                    }
                    if let Some(index) = bare_column(&sort.expr, &w.input) {
                        if exact_at(&w.input, index, 0, false, true) {
                            mark(&w.input, index, required, 0);
                        }
                        continue;
                    }
                    // F28 (Prod-DS query_21): the key itself the cast chains of two SUM columns
                    // (or one), which the window computes from their lowering.
                    if exact(&sort.expr, &w.input, 0, false, false) {
                        for operand in cast_chain_operands(&sort.expr) {
                            if let Some(index) = bare_column(operand, &w.input) {
                                mark(&w.input, index, required, 0);
                            }
                        }
                    }
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(marks)
}

/// Lowers the exact RANK keys of the optimized `plan` (module documentation). Any error makes
/// `validate::gqe_plan` plan the statement again without F22a, as the base does.
pub fn lower_ranks(plan: LogicalPlan) -> Result<LogicalPlan> {
    let marks = required_columns(&plan)?;
    let mut lowering = Lowering {
        names: 0,
        required: marks.required,
        sources: marks.sources,
        counts: std::collections::HashMap::new(),
        sort_sums: false,
        running: false,
        dropped: false,
        casts: vec![],
        node: 0,
    };
    if lowering.required.is_empty() {
        return refuse("no RANK over an exact value in the optimized plan");
    }
    let (lowered, lows) = lowering.rewrite(&plan, 0)?;
    lowering.check_dropped(&plan)?;
    let lowered = lowered_root(&plan, lowered, &lows)?;
    check_lowered_keys(&lowered)?;
    check_lowered_sorts(&lowered)?;
    Ok(lowered)
}

/// The root of the lowered plan `lowered` of `plan` whose output columns are lowered as `lows`:
/// the lowered SUMs (and F32's sums of two) as DuckDB's values.
fn lowered_root(
    plan: &LogicalPlan,
    lowered: LogicalPlan,
    lows: &[Option<Low>],
) -> Result<LogicalPlan> {
    // F31: the hidden counts end at the window AVGs that read them.
    if lows.len() != plan.schema().fields().len() || lows.contains(&Some(Low::Count)) {
        return refuse("a count of a lowered SUM outside its window AVG");
    }
    // F28 (Prod-DS query_11): a SUM ranked by its K is also an output. A DOUBLE output (a stored
    // DECIMAL's SUM) is K / 10^s (`gqe_decimal_unscale` fails loudly above 2^53), DuckDB's DECIMAL
    // rounded once; an integer output is K itself. F32: so is a sum of two.
    let exact = |l: &Option<Low>| matches!(l, Some(Low::Sum { .. } | Low::Total { .. }));
    Ok(match lows.iter().any(exact) {
        false => lowered,
        true => {
            let mut exprs = vec![];
            for (i, (qualifier, field)) in plan.schema().iter().enumerate() {
                let value = match lows[i] {
                    Some(Low::Sum { scale } | Low::Total { scale })
                        if !field.data_type().is_integer() =>
                    {
                        unscale(column_at(&lowered, i), scale)
                    }
                    _ => column_at(&lowered, i),
                };
                exprs.push(value.alias_qualified(qualifier.cloned(), field.name()));
            }
            LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(lowered))?)
        }
    })
}

/// F31: every computed sort key of type DOUBLE or DECIMAL in `plan` is a lowered F31 value (the
/// guard admitted `S - A` on the written and coerced plans, so the lowering of the optimized plan
/// must have computed it exactly).
fn check_lowered_sorts(plan: &LogicalPlan) -> Result<()> {
    let mut failure: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Sort(sort) = node {
            for key in &sort.expr {
                if matches!(strip_alias(&key.expr), Expr::Column(_)) {
                    continue;
                }
                let floating = key
                    .expr
                    .get_type(sort.input.schema())
                    .map_or(true, |t| t.is_floating() || t.is_decimal());
                if floating && !lowered_f31(&key.expr, &sort.input) {
                    failure = Some(format!("the sort key {} is not lowered", key.expr));
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match failure {
        Some(why) => refuse(why),
        None => Ok(()),
    }
}

/// Whether `e` over `plan` is a lowered F31 value: `unscale(range(K), s) - A`, its `abs`, or
/// either divided by A, with A a column defined by `gqe_decimal_avg`.
fn lowered_f31(e: &Expr, plan: &LogicalPlan) -> bool {
    let avg = |e: &Expr| {
        matches!(strip_alias(e), Expr::Column(_))
            && bare_column(e, plan).is_some_and(|i| lowered_at(plan, i, 0))
    };
    match strip_alias(e) {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Minus,
            right,
        }) => unscaled_range(left) && avg(right),
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => lowered_f31(left, plan) && avg(right),
        Expr::ScalarFunction(f) if f.name() == "abs" && f.args.len() == 1 => {
            lowered_f31(&f.args[0], plan)
        }
        _ => false,
    }
}

/// Every RANK or ROW_NUMBER order key of type DOUBLE or DECIMAL in `plan` is a lowered F22a value
/// (the guard admitted it on the written and coerced plans, so the lowering of the optimized plan
/// must have computed it exactly).
pub fn check_lowered_keys(plan: &LogicalPlan) -> Result<()> {
    let mut failure: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Window(w) = node {
            for e in &w.window_expr {
                let Expr::WindowFunction(function) = strip_alias(e) else {
                    continue;
                };
                if !matches!(function.fun.name(), "rank" | "row_number") {
                    continue;
                }
                for sort in &function.params.order_by {
                    let floating = sort.expr.get_type(w.input.schema()).map_or(true, |t| {
                        matches!(
                            t,
                            DataType::Float16
                                | DataType::Float32
                                | DataType::Float64
                                | DataType::Decimal32(..)
                                | DataType::Decimal64(..)
                                | DataType::Decimal128(..)
                                | DataType::Decimal256(..)
                        )
                    });
                    if floating && !lowered_value(&sort.expr, &w.input, 0) {
                        failure = Some(format!("the order key {} is not lowered", sort.expr));
                        return Ok(TreeNodeRecursion::Stop);
                    }
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match failure {
        Some(why) => refuse(why),
        None => Ok(()),
    }
}

/// A call of the internal function `name`.
fn calls<'e>(e: &'e Expr, name: &str) -> Option<&'e [Expr]> {
    match strip_alias(e) {
        Expr::ScalarFunction(f) if f.name() == name => Some(&f.args),
        _ => None,
    }
}

/// `gqe_decimal_avg(...)` or `gqe_decimal_unscale(gqe_decimal_range(...), s)`.
fn lowered_term(e: &Expr) -> bool {
    calls(e, AVG).is_some() || unscaled_range(e)
}

/// Whether `e` over `plan` is a lowered F22a value: a lowered term, the quotient of two, or a
/// column defined by one.
fn lowered_value(e: &Expr, plan: &LogicalPlan, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match strip_alias(e) {
        Expr::Column(c) => match plan.schema().index_of_column(c) {
            Ok(index) => lowered_at(plan, index, depth + 1),
            Err(_) => false,
        },
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => lowered_operand(left, plan, depth + 1) && lowered_operand(right, plan, depth + 1),
        e => lowered_term(e),
    }
}

/// `gqe_decimal_unscale(gqe_decimal_range(...), s)`.
fn unscaled_range(e: &Expr) -> bool {
    calls(e, crate::decimal::UNSCALE)
        .and_then(|args| args.first())
        .is_some_and(|k| calls(k, RANGE).is_some())
}

/// Whether the quotient operand `e` over `plan` is an unscaled range-checked sum, or a column
/// defined by one through pass-through nodes.
fn lowered_operand(e: &Expr, plan: &LogicalPlan, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    if unscaled_range(e) {
        return true;
    }
    match bare_column(e, plan) {
        Some(index) => lowered_operand_at(plan, index, depth + 1),
        None => false,
    }
}

/// [`lowered_operand`] of output column `index` of `plan`.
fn lowered_operand_at(plan: &LogicalPlan, index: usize, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| lowered_operand(e, &p.input, depth + 1)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => lowered_operand_at(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Window(w) => {
            index < w.input.schema().fields().len()
                && lowered_operand_at(&w.input, index, depth + 1)
        }
        _ => false,
    }
}

/// [`lowered_value`] of output column `index` of `plan`.
fn lowered_at(plan: &LogicalPlan, index: usize, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| lowered_value(e, &p.input, depth)),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => lowered_at(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Window(w) => {
            index < w.input.schema().fields().len() && lowered_at(&w.input, index, depth + 1)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return false;
            }
            match index < left {
                true => lowered_at(&j.left, index, depth + 1),
                false => lowered_at(&j.right, index - left, depth + 1),
            }
        }
        LogicalPlan::Union(u) => {
            !u.inputs.is_empty() && u.inputs.iter().all(|i| lowered_at(i, index, depth + 1))
        }
        _ => false,
    }
}

/// A DOUBLE literal of the same value as the integer, integral DECIMAL or finite DOUBLE literal
/// `e` (under casts), which a lowered AVG may be compared with.
fn double_literal(e: &Expr) -> Option<Expr> {
    if let Some(c) = integer_literal(e) {
        // Exact in DOUBLE.
        return (c.unsigned_abs() <= 1u128 << 53).then(|| lit(c as f64));
    }
    match strip_alias(e) {
        Expr::Cast(cast)
            if matches!(cast.data_type, DataType::Float64 | DataType::Decimal128(..)) =>
        {
            match strip_alias(&cast.expr) {
                Expr::Literal(ScalarValue::Float64(Some(x)), _) if x.is_finite() => Some(lit(*x)),
                _ => None,
            }
        }
        Expr::Literal(ScalarValue::Float64(Some(x)), _) if x.is_finite() => Some(lit(*x)),
        _ => None,
    }
}

/// The lowered AVG column itself. Under any cast the comparison is not rewritten and the filter is
/// refused: a cast to a DECIMAL rounds DuckDB's DOUBLE (Codex F22a r1 A2).
fn avg_operand<'e>(e: &'e Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Option<&'e Column> {
    match strip_alias(e) {
        Expr::Column(c) => {
            let index = input.schema().index_of_column(c).ok()?;
            (lows.get(index).copied().flatten() == Some(Low::Avg)).then_some(c)
        }
        _ => None,
    }
}

/// `predicate` with each comparison of a lowered AVG with a literal compared in DOUBLE.
fn compare_averages(predicate: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Result<Expr> {
    let rewritten = predicate.clone().transform_down(|e| {
        let Expr::BinaryExpr(BinaryExpr { left, op, right }) = &e else {
            return Ok(Transformed::no(e));
        };
        if !matches!(
            op,
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
        ) {
            return Ok(Transformed::no(e));
        }
        let pair = match (
            avg_operand(left, input, lows),
            avg_operand(right, input, lows),
        ) {
            (Some(c), None) => double_literal(right).map(|l| (Expr::Column(c.clone()), l, false)),
            (None, Some(c)) => double_literal(left).map(|l| (Expr::Column(c.clone()), l, true)),
            _ => None,
        };
        match pair {
            Some((column, literal, swapped)) => {
                let (l, r) = match swapped {
                    false => (column, literal),
                    true => (literal, column),
                };
                Ok(Transformed::new(
                    Expr::BinaryExpr(BinaryExpr::new(Box::new(l), *op, Box::new(r))),
                    true,
                    TreeNodeRecursion::Jump,
                ))
            }
            None => Ok(Transformed::no(e)),
        }
    })?;
    Ok(rewritten.data)
}

/// `e` with each admitted cast chain over a lowered SUM replaced by its exact DOUBLE.
fn unscale_sums(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Result<Expr> {
    let mut failure: Option<String> = None;
    let rewritten = e.clone().transform_down(|e| {
        let Some((inner, form)) = cast_chain(&e) else {
            return Ok(Transformed::no(e));
        };
        let Some((index, Low::Sum { scale: s })) = lowered_column(inner, input, lows) else {
            return Ok(Transformed::no(e));
        };
        match cast_limit(s, form) {
            Some(limit) => {
                let k = call(RANGE, vec![column_at(input, index), lit(limit)]);
                Ok(Transformed::new(
                    unscale(k, s),
                    true,
                    TreeNodeRecursion::Jump,
                ))
            }
            None => {
                failure = Some(format!("a cast {form:?} of a sum of scale {s}"));
                Ok(Transformed::new(e, false, TreeNodeRecursion::Stop))
            }
        }
    })?;
    match failure {
        Some(why) => refuse(why),
        None => Ok(rewritten.data),
    }
}

struct Lowering {
    names: usize,
    /// The output columns (node address, index) in the lineage of a RANK order key or an F31 sort
    /// key.
    required: HashSet<(usize, usize)>,
    /// F31: the aggregate outputs whose count of values the aggregate also outputs.
    sources: HashSet<(usize, usize)>,
    /// F31: per source (aggregate address, output index), (the name of its hidden count column,
    /// the limit of the checked sum of its values).
    counts: std::collections::HashMap<(usize, usize), (String, i64)>,
    /// F32 ([`lower_sort_sums`]): sums of two lowered SUMs and sort keys over lowered SUMs.
    sort_sums: bool,
    /// F34 ([`lower_running_sums`]): running windows of lowered SUMs, comparisons of two and sort
    /// keys over them.
    running: bool,
    /// F35 r2: a projection read a lowered value into a column without lowering (a DOUBLE
    /// quotient of two SUMs, an F31 condition), whose later consumers nothing checks.
    dropped: bool,
    /// F35 r3: the (projection address, output index) of each DOUBLE cast chain of one lowered
    /// SUM, which [`Lowering::check_dropped`] admits as output only.
    casts: Vec<(usize, usize)>,
    /// The address of the original node that [`Lowering::rewrite`] rewrites.
    node: usize,
}

impl Lowering {
    /// F35 r2 (Codex review-f34r2-f35-r1): a lineage through a semi or anti join (F35) reaches
    /// only consumers whose lowering is checked (as F34 r2 for running values): a DOUBLE quotient
    /// of two zero SUMs is NaN, which DuckDB's comparison orders above every number and cuDF's
    /// does not.
    /// F35 r3: a DOUBLE cast of one lowered SUM ([`Lowering::casts`]) counts as dropped unless
    /// its column reaches the output of `plan` (the original plan) through bare columns of
    /// projections, sorts that do not order by it, limits and aliases, read by nothing else.
    fn check_dropped(&self, plan: &LogicalPlan) -> Result<()> {
        if !crate::semi_anti::passed_semi_anti() {
            return Ok(());
        }
        let all: HashSet<usize> = (0..plan.schema().fields().len()).collect();
        let mut found = 0;
        if self.dropped || !output_only(plan, &all, &self.casts, &mut found, 0)
            || found != self.casts.len()
        {
            return plan_err!("{DROPPED_ABOVE_SEMI_ANTI}");
        }
        Ok(())
    }

    fn name(&mut self, what: &str) -> String {
        self.names += 1;
        format!("__gqe_f22_{what}_{}", self.names)
    }

    /// Rewrites `plan`: the new plan and the lowering of each of its output columns.
    fn rewrite(
        &mut self,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<(LogicalPlan, Vec<Option<Low>>)> {
        if depth > MAX_DEPTH {
            return refuse("a plan too deep to lower");
        }
        let mut inputs = vec![];
        for input in plan.inputs() {
            inputs.push(self.rewrite(input, depth + 1)?);
        }
        let any_lowered = inputs
            .iter()
            .any(|(_, lows)| lows.iter().any(Option::is_some));
        // A subquery expression may refer to a lowered column through its correlation.
        if any_lowered
            && plan.expressions().iter().any(|e| {
                e.exists(|e| {
                    Ok(matches!(
                        e,
                        Expr::Exists(_) | Expr::InSubquery(_) | Expr::ScalarSubquery(_)
                    ))
                })
                .unwrap_or(true)
            })
        {
            return refuse("a subquery expression over a lowered value");
        }
        self.node = address(plan);
        match plan {
            LogicalPlan::Projection(p) => {
                let (input, lows) = inputs.pop().unwrap();
                self.projection(p, input, &lows)
            }
            LogicalPlan::Aggregate(a) => {
                let (input, lows) = inputs.pop().unwrap();
                self.aggregate(address(plan), a, input, &lows)
            }
            LogicalPlan::Filter(f) => {
                let (input, lows) = inputs.pop().unwrap();
                let predicate = match uses_lowered(&f.predicate, &input, &lows) {
                    // F34: comparisons of two lowered SUMs of equal scale compare their K.
                    true if self.running && compares_sums(&f.predicate, &input, &lows) => {
                        f.predicate.clone()
                    }
                    // F34 r2: no other condition over a running or lowered value.
                    true if self.running => {
                        return refuse("a condition over a running or lowered value");
                    }
                    true => lower_condition(&f.predicate, &input, &lows)?,
                    false => f.predicate.clone(),
                };
                let new = Filter::try_new(predicate, Arc::new(input))?;
                Ok((LogicalPlan::Filter(new), lows))
            }
            LogicalPlan::Window(w) => {
                let (input, lows) = inputs.pop().unwrap();
                if self.running && w.window_expr.iter().any(|e| uses_lowered(e, &input, &lows)) {
                    return running_window(w, input, lows);
                }
                if w.window_expr
                    .iter()
                    .any(|e| f31_average(e, &input, &lows).is_some())
                {
                    return self.f31_window(w, input, lows);
                }
                let mut window_expr = vec![];
                // F28: the order keys computed from lowered SUMs, in a projection below the window.
                let mut keys = vec![];
                for e in &w.window_expr {
                    if !uses_lowered(e, &input, &lows) {
                        window_expr.push(e.clone());
                        continue;
                    }
                    let Expr::WindowFunction(function) = strip_alias(e) else {
                        return refuse("a window expression over a lowered value");
                    };
                    // An AVG (DOUBLE), or (F28) the exact sum K of a SUM itself: K / 10^s orders
                    // as DuckDB's DECIMAL sum, ties included; or (F28) the cast chains of lowered
                    // SUMs (one or a quotient of two), computed from their checked ranges.
                    let mut keys_only = function
                        .params
                        .partition_by
                        .iter()
                        .all(|k| !uses_lowered(k, &input, &lows));
                    let mut function = function.as_ref().clone();
                    let mut computed = false;
                    for s in function.params.order_by.iter_mut() {
                        if !uses_lowered(&s.expr, &input, &lows)
                            || lowered_column(&s.expr, &input, &lows).is_some()
                        {
                            continue;
                        }
                        if cast_chain_operands(&s.expr).is_empty() {
                            keys_only = false;
                            break;
                        }
                        let value = unscale_sums(strip_alias(&s.expr), &input, &lows)?;
                        let lowered_refs: Vec<&Column> = value
                            .column_refs()
                            .into_iter()
                            .filter(|c| {
                                input
                                    .schema()
                                    .index_of_column(c)
                                    .is_ok_and(|i| lows.get(i).copied().flatten().is_some())
                            })
                            .collect();
                        let sums_only = lowered_refs.iter().all(|c| {
                            value_reads_only_ranges(&value, c)
                                && lowered_column(&Expr::Column((*c).clone()), &input, &lows)
                                    .is_some_and(|(_, l)| matches!(l, Low::Sum { .. }))
                        });
                        if !sums_only {
                            keys_only = false;
                            break;
                        }
                        let name = self.name("key");
                        keys.push(value.alias(name.clone()));
                        s.expr = Expr::Column(Column::from_name(name));
                        computed = true;
                    }
                    if !is_rank(&function) || !keys_only {
                        return refuse("a window over a lowered value other than a RANK order key");
                    }
                    window_expr.push(match computed {
                        true => Expr::WindowFunction(Box::new(function)),
                        false => e.clone(),
                    });
                }
                let width = w.window_expr.len();
                let mut lows = lows;
                if keys.is_empty() {
                    let new = Window::try_new(window_expr, Arc::new(input))?;
                    lows.extend(std::iter::repeat_n(None, width));
                    return Ok((LogicalPlan::Window(new), lows));
                }
                // The input and the keys below the window; above it, the window's own columns
                // under their names (the nodes above refer to them by name).
                let inputs = input.schema().fields().len();
                let mut below: Vec<Expr> = (0..inputs).map(|i| column_at(&input, i)).collect();
                let extra = keys.len();
                below.extend(keys);
                let below = Projection::try_new(below, Arc::new(input))?;
                let window = LogicalPlan::Window(Window::try_new(
                    window_expr,
                    Arc::new(LogicalPlan::Projection(below)),
                )?);
                let mut above: Vec<Expr> = (0..inputs).map(|i| column_at(&window, i)).collect();
                // The window's own fields follow its original input's (without the hidden counts
                // of F31 that `input` may carry; Codex F31 r1 M2).
                let original = w.input.schema().fields().len();
                for j in 0..width {
                    let (qualifier, field) = w.schema.qualified_field(original + j);
                    above.push(
                        column_at(&window, inputs + extra + j)
                            .alias_qualified(qualifier.cloned(), field.name()),
                    );
                }
                let new = Projection::try_new(above, Arc::new(window))?;
                lows.extend(std::iter::repeat_n(None, width));
                Ok((LogicalPlan::Projection(new), lows))
            }
            LogicalPlan::Sort(sort) => {
                let (input, lows) = inputs.pop().unwrap();
                let mut keys = vec![];
                for s in &sort.expr {
                    // F34 r2: only the lowered SUM column itself orders the rows.
                    if self.running
                        && uses_lowered(&s.expr, &input, &lows)
                        && !matches!(
                            lowered_column(&s.expr, &input, &lows),
                            Some((_, Low::Sum { .. }))
                        )
                    {
                        return refuse("a sort key over a running or lowered value");
                    }
                    if !uses_lowered(&s.expr, &input, &lows)
                        || lowered_column(&s.expr, &input, &lows).map(|(_, l)| l) == Some(Low::Avg)
                    {
                        keys.push(s.expr.clone());
                        continue;
                    }
                    // F43b (Prod-DS query_35): a lowered SUM column itself orders by its exact
                    // integer K, DuckDB's DECIMAL order (ties and NULLs included), also in F22a's
                    // RANK lowering.
                    if let Some((_, Low::Sum { .. })) = lowered_column(&s.expr, &input, &lows) {
                        keys.push(s.expr.clone());
                        continue;
                    }
                    // F32: a lowered SUM or sum of two (as a column or computed here) orders by
                    // its exact integer; F34: a lowered SUM column too.
                    if self.sort_sums || self.running {
                        if let Some((_, Low::Sum { .. } | Low::Total { .. })) =
                            lowered_column(&s.expr, &input, &lows)
                        {
                            keys.push(s.expr.clone());
                            continue;
                        }
                    }
                    if self.sort_sums {
                        if let Some((value, _)) = exact_total(&s.expr, &input, &lows) {
                            keys.push(value);
                            continue;
                        }
                    }
                    // F31: `S - A` (or its abs, or a ratio) in DOUBLE.
                    match f31_value(&s.expr, &input, &lows, &HashSet::new()) {
                        Some((value, _)) => keys.push(value),
                        None => {
                            return refuse(
                                "a sort key over a lowered value other than an AVG column or \
                                 S - A",
                            );
                        }
                    }
                }
                let new = plan.with_new_exprs(keys, vec![input])?;
                Ok((new, lows))
            }
            LogicalPlan::Limit(_) => {
                let (input, lows) = inputs.pop().unwrap();
                let new = plan.with_new_exprs(plan.expressions(), vec![input])?;
                Ok((new, lows))
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let (input, lows) = inputs.pop().unwrap();
                let new = SubqueryAlias::try_new(Arc::new(input), alias.alias.clone())?;
                Ok((LogicalPlan::SubqueryAlias(new), lows))
            }
            LogicalPlan::Join(j) => {
                let (right, right_lows) = inputs.pop().unwrap();
                let (left, left_lows) = inputs.pop().unwrap();
                if any_lowered {
                    if j.schema.fields().len()
                        != j.left.schema().fields().len() + j.right.schema().fields().len()
                    {
                        return refuse("a semi, anti or mark join over a lowered value");
                    }
                    let lowered: Vec<Column> = left_lows
                        .iter()
                        .enumerate()
                        .filter(|(_, l)| l.is_some())
                        .map(|(i, _)| Column::from(left.schema().qualified_field(i)))
                        .chain(
                            right_lows
                                .iter()
                                .enumerate()
                                .filter(|(_, l)| l.is_some())
                                .map(|(i, _)| Column::from(right.schema().qualified_field(i))),
                        )
                        .collect();
                    for e in plan.expressions() {
                        if e.column_refs().iter().any(|c| lowered.contains(c)) {
                            return refuse("a join condition on a lowered value");
                        }
                    }
                }
                let new = plan.with_new_exprs(plan.expressions(), vec![left, right])?;
                let mut lows = left_lows;
                match new.schema().fields().len() == lows.len() + right_lows.len() {
                    true => lows.extend(right_lows),
                    false => lows.resize(new.schema().fields().len(), None),
                }
                Ok((new, lows))
            }
            // F28: the UNION ALL of F12's expansion of grouping sets: one lowering per branch, the
            // same in every branch.
            LogicalPlan::Union(_) if any_lowered => {
                let first = inputs[0].1.clone();
                if inputs.iter().any(|(_, lows)| *lows != first) {
                    return refuse("UNION branches lowered differently");
                }
                let branches = inputs.into_iter().map(|(p, _)| Arc::new(p)).collect();
                let new = datafusion::logical_expr::Union::try_new_with_loose_types(branches)?;
                if new.schema.fields().len() != first.len() {
                    return refuse("a UNION of another width");
                }
                Ok((LogicalPlan::Union(new), first))
            }
            LogicalPlan::TableScan(_) | LogicalPlan::EmptyRelation(_) | LogicalPlan::Values(_) => {
                Ok((plan.clone(), vec![None; plan.schema().fields().len()]))
            }
            other => {
                if any_lowered {
                    return refuse(format!("a {} node over a lowered value", other.display()));
                }
                let new_inputs = inputs.into_iter().map(|(p, _)| p).collect();
                let new = other.with_new_exprs(other.expressions(), new_inputs)?;
                let width = new.schema().fields().len();
                Ok((new, vec![None; width]))
            }
        }
    }

    fn projection(
        &mut self,
        p: &Projection,
        input: LogicalPlan,
        lows: &[Option<Low>],
    ) -> Result<(LogicalPlan, Vec<Option<Low>>)> {
        let mut exprs = vec![];
        let mut out: Vec<Option<Low>> = vec![];
        for (i, e) in p.expr.iter().enumerate() {
            let (qualifier, field) = p.schema.qualified_field(i);
            let named = |e: Expr| e.alias_qualified(qualifier.cloned(), field.name());
            if let Some((index, low)) = lowered_column(e, &input, lows) {
                // A pass-through column (an AVG, or a SUM for its cast chain above).
                exprs.push(named(column_at(&input, index)));
                out.push(Some(low));
                continue;
            }
            if !uses_lowered(e, &input, lows) {
                exprs.push(e.clone());
                out.push(None);
                continue;
            }
            // F34 r2 (Codex review-f34-r1): a lowered or running value is read only by a running
            // window, an equal-scale comparison of two, a sort key or the output, never by
            // another projection (F28's DOUBLE quotients would drop its lineage).
            if self.running {
                return refuse("a projection over a running or lowered value");
            }
            // F32: the sum or difference of two lowered SUMs with the default 0.
            if self.sort_sums {
                if let Some((value, scale)) = exact_total(e, &input, lows) {
                    exprs.push(named(value));
                    out.push(Some(Low::Total { scale }));
                    continue;
                }
            }
            // F31: `S - A`, its abs, their DOUBLE casts or a guarded ratio, in DOUBLE (before the
            // cast chains, which would refuse `CAST(S - A AS DOUBLE)`; Codex F31 r1 m5).
            if let Some(value) = f31_operand(e, &input, lows) {
                exprs.push(named(value));
                out.push(Some(Low::Value));
                continue;
            }
            // The cast chain of a lowered SUM, alone or in a quotient of two.
            let admitted = match strip_alias(e) {
                Expr::BinaryExpr(BinaryExpr {
                    left,
                    op: Operator::Divide,
                    right,
                }) => cast_chain(left).is_some() && cast_chain(right).is_some(),
                e => cast_chain(e).is_some(),
            };
            if !admitted {
                // F31: a condition over F31 operands and comparisons of an AVG with a literal.
                exprs.push(named(lower_condition(strip_alias(e), &input, lows)?));
                out.push(None);
                self.dropped = true;
                continue;
            }
            let value = unscale_sums(strip_alias(e), &input, lows)?;
            // A lowered SUM is read only as the K of its range check, a lowered AVG not at all.
            for c in value.column_refs() {
                let lowered = input
                    .schema()
                    .index_of_column(c)
                    .is_ok_and(|i| lows.get(i).copied().flatten().is_some());
                if lowered && !value_reads_only_ranges(&value, c) {
                    return refuse("an expression over a lowered value");
                }
            }
            exprs.push(named(value));
            out.push(None);
            // F35 r3 (Codex review-f34r3-f35-r2): the DOUBLE cast chain of a bare lowered SUM
            // column is RN(K / 10^s), DuckDB's own cast; it is not dropped if nothing but the
            // output reads it ([`Lowering::check_dropped`]). r4 (Codex review-f35-r3): any other
            // inner operand (a CASE, arithmetic, a quotient: 0 / 0 = NaN) is dropped.
            let bare_sum = cast_chain(strip_alias(e))
                .and_then(|(inner, _)| bare_column(inner, &input))
                .is_some_and(|j| matches!(lows.get(j).copied().flatten(), Some(Low::Sum { .. })));
            match bare_sum {
                true => self.casts.push((self.node, i)),
                false => self.dropped = true,
            }
        }
        // F31: the hidden counts pass to the window AVGs above.
        for (i, low) in lows.iter().enumerate() {
            if *low == Some(Low::Count) {
                exprs.push(column_at(&input, i));
                out.push(Some(Low::Count));
            }
        }
        let new = Projection::try_new(exprs, Arc::new(input))?;
        Ok((LogicalPlan::Projection(new), out))
    }

    fn aggregate(
        &mut self,
        node: usize,
        a: &Aggregate,
        input: LogicalPlan,
        lows: &[Option<Low>],
    ) -> Result<(LogicalPlan, Vec<Option<Low>>)> {
        if a.group_expr
            .iter()
            .chain(a.aggr_expr.iter())
            .any(|e| uses_lowered(e, &input, lows))
        {
            return refuse("an aggregate over a lowered value");
        }
        let groups = a.group_expr.len();
        // The new aggregate's expressions: the kept ones, then K and N of each lowered one.
        let mut aggr_expr = vec![];
        // Per original aggregate expression: its new index, or (K index, N index, limit, scale,
        // AVG or SUM) if lowered.
        // F43b: a product summand also has the index of its per-group max |K| among the extras.
        enum Output {
            Kept(usize),
            Lowered(usize, usize, i64, u32, Low, Option<usize>),
        }
        let mut outputs = vec![];
        let mut extra = vec![];
        // F43b: the K of products that DataFusion computes in the projection `input`.
        let mut below = vec![];
        for (j, e) in a.aggr_expr.iter().enumerate() {
            let required = self.required.contains(&(node, groups + j));
            let function = match strip_alias(e) {
                Expr::AggregateFunction(f) if required => Some(f),
                _ => None,
            };
            let parts = function.and_then(|f| {
                if let Some(s) = averaged(f, &input, 0) {
                    let c = Expr::Column(source_column(&f.params.args[0])?.clone());
                    let k = scale(c.clone(), s.scale);
                    return Some((k, c, s.bound(), s.scale, Low::Avg, false));
                }
                let s = summed_key(f, &input, 0, false)?;
                let (k, pushed) = self.summand_k(&f.params.args[0], &input)?;
                // Codex F43b r1: pushed only once nothing can fail any more.
                below.extend(pushed);
                let low = Low::Sum { scale: s.scale };
                Some((k.clone(), k, s.bound, s.scale, low, s.product))
            });
            match parts {
                Some((k, counted, bound, s, low, product)) => {
                    let (k_name, n_name) = (self.name("k"), self.name("n"));
                    let at = extra.len();
                    // F43b: the largest |K| of the group, for the run-time bound of its sum.
                    let max = product.then(|| {
                        datafusion::functions_aggregate::expr_fn::max(
                            datafusion::functions::math::expr_fn::abs(k.clone()),
                        )
                        .alias(self.name("m"))
                    });
                    extra.push(datafusion::functions_aggregate::expr_fn::sum(k).alias(k_name));
                    extra.push(
                        datafusion::functions_aggregate::expr_fn::count(counted).alias(n_name),
                    );
                    let max = max.map(|m| {
                        extra.push(m);
                        at + 2
                    });
                    outputs.push(Output::Lowered(at, at + 1, count_limit(bound), s, low, max));
                }
                None => {
                    outputs.push(Output::Kept(aggr_expr.len()));
                    aggr_expr.push(e.clone());
                }
            }
        }
        if extra.is_empty() {
            let new = Aggregate::try_new(Arc::new(input), a.group_expr.clone(), aggr_expr)?;
            let width = new.schema.fields().len();
            return Ok((LogicalPlan::Aggregate(new), vec![None; width]));
        }
        let kept = aggr_expr.len();
        aggr_expr.extend(extra);
        let input = match (below.is_empty(), input) {
            (true, input) => input,
            (false, LogicalPlan::Projection(p)) => {
                // Only the columns that the new aggregate reads: the DECIMAL product that the
                // K replaces is not computed on the server.
                let read: HashSet<Column> = a
                    .group_expr
                    .iter()
                    .chain(aggr_expr.iter())
                    .flat_map(|e| e.column_refs())
                    .cloned()
                    .collect();
                let mut exprs: Vec<Expr> = p
                    .expr
                    .iter()
                    .zip(p.schema.iter())
                    .filter(|(_, (qualifier, field))| {
                        read.contains(&Column::new(qualifier.cloned(), field.name()))
                    })
                    .map(|(e, _)| e.clone())
                    .collect();
                exprs.extend(below);
                LogicalPlan::Projection(Projection::try_new(exprs, p.input.clone())?)
            }
            (false, _) => return refuse("a product computed below a node other than a projection"),
        };
        let aggregate = LogicalPlan::Aggregate(Aggregate::try_new(
            Arc::new(input),
            a.group_expr.clone(),
            aggr_expr,
        )?);
        // F43b: for each product summand, G = N - floor((2^62 - 1) / (M + 1)) in a projection
        // between the aggregate and the checks (the check reads its count as a column). G <= 0
        // implies N * M < N * (M + 1) <= 2^62 - 1, so |K| <= N * M stays in the exact range;
        // `gqe_decimal_checked_sum(K, G, 0)` fails loudly for any group with G > 0. N, M + 1 and
        // the quotient are below 2^63 (|K| of a row < 2^61), and M is NULL only for a group
        // without rows (G NULL, no check needed: K is NULL too).
        let mut bounds = std::collections::HashMap::new();
        let aggregate = match outputs
            .iter()
            .any(|o| matches!(o, Output::Lowered(.., Some(_))))
        {
            false => aggregate,
            true => {
                let width = aggregate.schema().fields().len();
                let mut exprs: Vec<Expr> = (0..width).map(|i| column_at(&aggregate, i)).collect();
                for (j, o) in outputs.iter().enumerate() {
                    if let Output::Lowered(_, n, _, _, _, Some(m)) = *o {
                        let n = column_at(&aggregate, groups + kept + n);
                        let m = column_at(&aggregate, groups + kept + m);
                        let g = n - lit(PRODUCT_SUM_LIMIT) / (m + lit(1i64));
                        bounds.insert(j, width + bounds.len());
                        exprs.push(g.alias(self.name("g")));
                    }
                }
                LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(aggregate))?)
            }
        };
        // The original columns, names and qualifiers; the checks directly above the aggregate.
        let mut exprs = vec![];
        let mut out = vec![];
        for (i, (qualifier, field)) in a.schema.iter().enumerate() {
            let (value, low) = match i.checked_sub(groups).map(|j| &outputs[j]) {
                None => (column_at(&aggregate, i), None),
                Some(Output::Kept(j)) => (column_at(&aggregate, groups + j), None),
                Some(&Output::Lowered(k, n, limit, s, low, max)) => {
                    let k = column_at(&aggregate, groups + kept + k);
                    let n = column_at(&aggregate, groups + kept + n);
                    let checked = match max {
                        None => call(CHECKED_SUM, vec![k, n.clone(), lit(limit)]),
                        Some(_) => {
                            let g = column_at(&aggregate, bounds[&(i - groups)]);
                            call(CHECKED_SUM, vec![k, g, lit(0i64)])
                        }
                    };
                    match low {
                        Low::Avg => (call(AVG, vec![checked, n, lit(i64::from(s))]), Some(low)),
                        Low::Sum { .. } => (checked, Some(low)),
                        Low::Count | Low::Value | Low::Total { .. } => {
                            return refuse("a count or an F31 value as an aggregate output");
                        }
                    }
                }
            };
            exprs.push(value.alias_qualified(qualifier.cloned(), field.name()));
            out.push(low);
        }
        // F31: the count of the values of each SUM that a window AVG averages, after the outputs.
        for i in groups..a.schema.fields().len() {
            let Output::Lowered(_, n, limit, _, Low::Sum { .. }, None) = outputs[i - groups] else {
                continue;
            };
            if !self.sources.contains(&(node, i)) {
                continue;
            }
            let name = self.name("f31_n");
            exprs.push(column_at(&aggregate, groups + kept + n).alias(name.clone()));
            out.push(Some(Low::Count));
            self.counts.insert((node, i), (name, limit));
        }
        let projection = Projection::try_new(exprs, Arc::new(aggregate))?;
        Ok((LogicalPlan::Projection(projection), out))
    }

    /// The integers K of an admitted summand `e` over `input` (BIGINT), and (F43b) the expression
    /// that the projection `input` must add. The K of a product is evaluated over the plan in
    /// which [`product`] found its factors (Codex F43b r1): `input` itself, or the input of the
    /// projection `input` that computes the product as a common subexpression; then K is computed
    /// in that projection and read as a column. Any other lineage is refused.
    fn summand_k(&mut self, e: &Expr, input: &LogicalPlan) -> Option<(Expr, Option<Expr>)> {
        let (i, default) = summand_parts(e, input, 0, false)?;
        let value = match default {
            None => e,
            Some(_) => defaulted(e, input)?.0,
        };
        let mut below = None;
        let product_k = match i {
            Input::Product(s) => {
                let (k, over) = product_k(value, input, s)?;
                if std::ptr::eq(over, input) {
                    Some(k)
                } else {
                    match input {
                        LogicalPlan::Projection(p) if std::ptr::eq(over, p.input.as_ref()) => {
                            let name = self.name("pk");
                            below = Some(k.alias(name.clone()));
                            Some(Expr::Column(Column::from_name(name)))
                        }
                        _ => return None,
                    }
                }
            }
            _ => None,
        };
        let k_of = |v: &Expr, i: Input| -> Option<Expr> {
            match i {
                Input::Decimal(s) => Some(scale(Expr::Column(source_column(v)?.clone()), s.scale)),
                Input::Integer => bigint(v, input),
                Input::Product(_) => product_k.clone(),
            }
        };
        let k = match default {
            None => k_of(e, i),
            Some(c) => {
                let s = match i {
                    Input::Decimal(s) | Input::Product(s) => s.scale,
                    Input::Integer => 0,
                };
                let k = i64::try_from(c.checked_mul(10i128.checked_pow(s)?)?).ok()?;
                let value_k = k_of(value, i)?;
                // F43b: a product is NULL exactly if a factor is, as its K (no DECIMAL product is
                // evaluated on the server).
                let tested = match i {
                    Input::Product(_) => value_k.clone(),
                    _ => strip_alias(value).clone(),
                };
                datafusion::logical_expr::when(tested.is_not_null(), value_k)
                    .otherwise(lit(k))
                    .ok()
            }
        }?;
        Some((k, below))
    }
}

// ------------------------------------------------------------------------------------------------
// F32: a final sort over exact DECIMAL sums (module documentation). The trigger is a plan shape.

/// The statement's final Sort: below the root's projections, aliases and limits.
fn final_sort(plan: &LogicalPlan) -> Option<&datafusion::logical_expr::Sort> {
    match plan {
        LogicalPlan::Sort(sort) => Some(sort),
        LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_) | LogicalPlan::Limit(_) => {
            final_sort(plan.inputs()[0])
        }
        _ => None,
    }
}

/// The scale s of output column `index` of `plan` if it is a plain SUM of a stored DECIMAL of
/// scale s (F22a's summands: a stored DECIMAL under value-preserving casts, or its COALESCE with
/// an integer literal) of an aggregate without grouping sets, of type DECIMAL(p, s), reached
/// through bare columns of projections, aliases, filters, sorts, limits and INNER or LEFT joins.
fn decimal_sum_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> Option<u32> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => {
            let i = bare_column(p.expr.get(index)?, &p.input)?;
            decimal_sum_at(&p.input, i, depth + 1, written)
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => decimal_sum_at(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Join(j) if matches!(j.join_type, JoinType::Inner | JoinType::Left) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => decimal_sum_at(&j.left, index, depth + 1, written),
                false => decimal_sum_at(&j.right, index - left, depth + 1, written),
            }
        }
        LogicalPlan::Aggregate(a) => {
            if a.group_expr
                .iter()
                .any(|g| matches!(g, Expr::GroupingSet(_)))
            {
                return None;
            }
            let j = index.checked_sub(a.group_expr.len())?;
            let Expr::AggregateFunction(f) = strip_alias(a.aggr_expr.get(j)?) else {
                return None;
            };
            if !is_plain_sum(f) {
                return None;
            }
            let (Input::Decimal(s), _) = summand_parts(&f.params.args[0], &a.input, 0, written)?
            else {
                return None;
            };
            match plan.schema().field(index).data_type() {
                DataType::Decimal128(_, t) if i64::from(*t) == i64::from(s.scale) => Some(s.scale),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The scale s if `e` over `input` is `COALESCE(S1, 0) + COALESCE(S2, 0)` or `COALESCE(S1, 0) -
/// COALESCE(S2, 0)` (or the `CASE WHEN S IS NOT NULL THEN S ELSE 0 END` form), S1 and S2 columns
/// that are SUMs of stored DECIMALs of scale s ([`decimal_sum_at`]), of type DECIMAL(p, s).
fn total_expr(e: &Expr, input: &LogicalPlan, written: bool) -> Option<u32> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = strip_alias(e) else {
        return None;
    };
    if !matches!(op, Operator::Plus | Operator::Minus) {
        return None;
    }
    let side = |e: &Expr| -> Option<u32> {
        let (value, default) = defaulted(e, input)?;
        // In the written plan the literal 0 itself (a typed default changes DuckDB's type).
        let zero = match written {
            true => default_value(default, true),
            false => integer_literal(default),
        };
        if zero != Some(0) {
            return None;
        }
        decimal_sum_at(input, bare_column(value, input)?, 0, written)
    };
    let (l, r) = (side(left)?, side(right)?);
    match e.get_type(input.schema()).ok()? {
        DataType::Decimal128(_, t) if l == r && i64::from(t) == i64::from(l) => Some(l),
        _ => None,
    }
}

/// [`total_expr`] of output column `index` of `plan`, computed in a projection and read through
/// bare columns of projections, aliases, filters, sorts, limits and INNER or LEFT joins.
fn total_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> Option<u32> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => {
            let e = p.expr.get(index)?;
            match bare_column(e, &p.input) {
                Some(i) => total_at(&p.input, i, depth + 1, written),
                None => total_expr(e, &p.input, written),
            }
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => total_at(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Join(j) if matches!(j.join_type, JoinType::Inner | JoinType::Left) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => total_at(&j.left, index, depth + 1, written),
                false => total_at(&j.right, index - left, depth + 1, written),
            }
        }
        _ => None,
    }
}

/// The F32 trigger on the optimized `plan`: a key of its final Sort is a sum of two
/// ([`total_expr`], [`total_at`]) and every DECIMAL key of that Sort is one or a bare SUM of a
/// stored DECIMAL ([`decimal_sum_at`]). The lineage of these DECIMAL keys, or None. In the
/// `written` plan (before type coercion) the summands, defaults and sources carry no cast, as
/// F22a requires of its written plan ([`summand_parts`]).
fn sort_sum_marks(plan: &LogicalPlan, written: bool) -> Option<Marks> {
    let sort = final_sort(plan)?;
    let input = sort.input.as_ref();
    let mut marks = Marks::default();
    let mut total = false;
    for key in &sort.expr {
        if !key.expr.get_type(input.schema()).ok()?.is_decimal() {
            continue;
        }
        let (is_total, is_sum) = match bare_column(&key.expr, input) {
            Some(i) => (
                total_at(input, i, 0, written).is_some(),
                decimal_sum_at(input, i, 0, written).is_some(),
            ),
            None => (total_expr(&key.expr, input, written).is_some(), false),
        };
        if !is_total && !is_sum {
            return None;
        }
        total |= is_total;
        for c in key.expr.column_refs() {
            if let Ok(i) = input.schema().index_of_column(c) {
                mark(input, i, &mut marks, 0);
            }
        }
    }
    total.then_some(marks)
}

/// F32: the lowering of `e` over `input` if it is `COALESCE(K1, 0) +/- COALESCE(K2, 0)` (or the
/// `CASE` form) of two lowered SUMs of equal scale: the INT64 value and the scale. |K| <= 2^62 - 1
/// (`gqe_decimal_checked_sum`), so the value is exact.
fn exact_total(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Option<(Expr, u32)> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = strip_alias(e) else {
        return None;
    };
    if !matches!(op, Operator::Plus | Operator::Minus) {
        return None;
    }
    let side = |e: &Expr| -> Option<(Expr, u32)> {
        let (value, default) = defaulted(e, input)?;
        if integer_literal(default) != Some(0) || !matches!(strip_alias(value), Expr::Column(_)) {
            return None;
        }
        let (index, Low::Sum { scale }) = lowered_column(value, input, lows)? else {
            return None;
        };
        let k = column_at(input, index);
        let value = datafusion::logical_expr::when(k.clone().is_not_null(), k)
            .otherwise(lit(0i64))
            .ok()?;
        Some((value, scale))
    };
    let ((l, ls), (r, rs)) = (side(left)?, side(right)?);
    (ls == rs).then(|| {
        (
            Expr::BinaryExpr(BinaryExpr::new(Box::new(l), *op, Box::new(r))),
            ls,
        )
    })
}

/// F32's trigger on the `written` plan of the statement (before type coercion): written
/// DECIMAL(38,0) defaults and source casts such as `::DECIMAL(28,2)`, which the optimized plan
/// no longer shows, change DuckDB's sums (Codex review-gcf-f32 r1).
pub fn written_sort_sums(written: &LogicalPlan) -> bool {
    let written = match written {
        LogicalPlan::Explain(explain) => explain.plan.as_ref(),
        written => written,
    };
    sort_sum_marks(written, true).is_some()
}

/// F32: lowers the sums of the final sort of the optimized `plan` if it has the trigger's shape
/// ([`sort_sum_marks`]); an error leaves the base plan. The caller also checks the written plan
/// ([`written_sort_sums`]).
pub fn lower_sort_sums(plan: LogicalPlan) -> Result<LogicalPlan> {
    let Some(marks) = sort_sum_marks(&plan, false) else {
        return refuse("no final sort over a sum of two DECIMAL sums");
    };
    let mut lowering = Lowering {
        names: 0,
        required: marks.required,
        sources: marks.sources,
        counts: std::collections::HashMap::new(),
        sort_sums: true,
        running: false,
        dropped: false,
        casts: vec![],
        node: 0,
    };
    let (lowered, lows) = lowering.rewrite(&plan, 0)?;
    lowering.check_dropped(&plan)?;
    let lowered = lowered_root(&plan, lowered, &lows)?;
    check_lowered_keys(&lowered)?;
    check_lowered_sorts(&lowered)?;
    // Every DECIMAL key of the final Sort orders by its exact integer.
    let Some(sort) = final_sort(&lowered) else {
        return refuse("no final sort after the lowering");
    };
    for key in &sort.expr {
        if key
            .expr
            .get_type(sort.input.schema())
            .map_or(true, |t| t.is_decimal())
        {
            return refuse(format!("the sort key {} is not lowered", key.expr));
        }
    }
    Ok(lowered)
}

/// F34: whether `function` is a running SUM, MIN or MAX: one argument, an ORDER BY, the frame
/// `UNBOUNDED PRECEDING` to `CURRENT ROW` in ROWS or RANGE units, without DISTINCT, FILTER or a
/// null treatment.
pub(crate) fn is_running(function: &WindowFunction) -> bool {
    use datafusion::logical_expr::{WindowFrameBound, WindowFrameUnits};
    let params = &function.params;
    let frame = &params.window_frame;
    matches!(function.fun.name(), "sum" | "min" | "max")
        && params.args.len() == 1
        && !params.order_by.is_empty()
        && !params.distinct
        && params.filter.is_none()
        && params.null_treatment.is_none()
        && matches!(frame.units, WindowFrameUnits::Rows | WindowFrameUnits::Range)
        && matches!(&frame.start_bound, WindowFrameBound::Preceding(v) if v.is_null())
        && matches!(frame.end_bound, WindowFrameBound::CurrentRow)
}

/// F34: the argument of the running window `e` ([`is_running`]).
fn running_argument(e: &Expr) -> Option<&Expr> {
    match strip_alias(e) {
        Expr::WindowFunction(function) if is_running(function) => function.params.args.first(),
        _ => None,
    }
}

/// F34: the scale s if output column `index` of `plan` is an exact DECIMAL sum: a plain SUM of a
/// stored DECIMAL of scale s ([`decimal_sum_at`]), or a running window ([`is_running`]) of a bare
/// column that is one, of type DECIMAL(p, s), reached through bare columns of projections,
/// aliases, filters, sorts, limits, joins of any type (a NULL-extended row's sum is NULL) and
/// window inputs.
fn running_sum_at(plan: &LogicalPlan, index: usize, depth: usize, written: bool) -> Option<u32> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => {
            let i = bare_column(p.expr.get(index)?, &p.input)?;
            running_sum_at(&p.input, i, depth + 1, written)
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => running_sum_at(plan.inputs()[0], index, depth + 1, written),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => running_sum_at(&j.left, index, depth + 1, written),
                false => running_sum_at(&j.right, index - left, depth + 1, written),
            }
        }
        LogicalPlan::Window(w) => {
            let inputs = w.input.schema().fields().len();
            if index < inputs {
                return running_sum_at(&w.input, index, depth + 1, written);
            }
            let argument = running_argument(w.window_expr.get(index - inputs)?)?;
            let s = running_sum_at(
                &w.input,
                bare_column(argument, &w.input)?,
                depth + 1,
                written,
            )?;
            match plan.schema().field(index).data_type() {
                DataType::Decimal128(_, t) if i64::from(*t) == i64::from(s) => Some(s),
                _ => None,
            }
        }
        LogicalPlan::Aggregate(_) => decimal_sum_at(plan, index, depth + 1, written),
        _ => None,
    }
}

/// F34: whether the argument `e` of a running window over `input` is a bare column that is an
/// exact DECIMAL sum ([`running_sum_at`]); in the `written` plan without casts.
pub(crate) fn running_sum_key(e: &Expr, input: &LogicalPlan, written: bool) -> bool {
    matches!(strip_alias(e), Expr::Column(_))
        && bare_column(e, input).is_some_and(|i| running_sum_at(input, i, 0, written).is_some())
}

/// F34's trigger on `plan`: a running window of an exact DECIMAL sum ([`running_sum_key`]). The
/// lineage of these arguments, or None.
fn running_marks(plan: &LogicalPlan, written: bool) -> Option<Marks> {
    let mut marks = Marks {
        running: true,
        ..Marks::default()
    };
    let mut found = false;
    plan.apply(|node| {
        if let LogicalPlan::Window(w) = node {
            for e in &w.window_expr {
                let Some(argument) = running_argument(e) else {
                    continue;
                };
                if running_sum_key(argument, &w.input, written) {
                    let i = bare_column(argument, &w.input).expect("a running sum is a column");
                    mark(&w.input, i, &mut marks, 0);
                    found = true;
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .ok()?;
    found.then_some(marks)
}

/// F34: whether every conjunct of `predicate` over `input` that reads a lowered column compares
/// two bare lowered SUM columns of equal scale (=, <>, <, <=, >, >=): K1 op K2 is DuckDB's
/// comparison of the two DECIMAL values.
fn compares_sums(predicate: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> bool {
    match predicate {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::And,
            right,
        }) => compares_sums(left, input, lows) && compares_sums(right, input, lows),
        e if !uses_lowered(e, input, lows) => true,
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
            let sum = |e: &Expr| match (e, lowered_column(e, input, lows)) {
                (Expr::Column(_), Some((_, Low::Sum { scale }))) => Some(scale),
                _ => None,
            };
            matches!((sum(left), sum(right)), (Some(l), Some(r)) if l == r)
        }
        _ => false,
    }
}

/// F34: the window `w` over its lowered `input`: each window expression that reads a lowered
/// column is a running SUM, MIN or MAX ([`is_running`]) of a bare lowered SUM column, partitioned
/// and ordered by unlowered keys, and is itself that SUM's K lowered (the sum of K, or the K of a
/// row; BIGINT). The expressions stay as written: their names do not change, their type becomes
/// BIGINT.
fn running_window(
    w: &Window,
    input: LogicalPlan,
    lows: Vec<Option<Low>>,
) -> Result<(LogicalPlan, Vec<Option<Low>>)> {
    if lows.contains(&Some(Low::Count)) {
        return refuse("a running window over the hidden count of a lowered SUM");
    }
    let mut window_lows = vec![];
    for e in &w.window_expr {
        if !uses_lowered(e, &input, &lows) {
            window_lows.push(None);
            continue;
        }
        let Expr::WindowFunction(function) = strip_alias(e) else {
            return refuse("a window expression over a lowered value");
        };
        let params = &function.params;
        if !is_running(function)
            || params
                .partition_by
                .iter()
                .chain(params.order_by.iter().map(|s| &s.expr))
                .any(|k| uses_lowered(k, &input, &lows))
        {
            return refuse("a window over a lowered value other than a running SUM, MIN or MAX");
        }
        let argument = &params.args[0];
        match (argument, lowered_column(argument, &input, &lows)) {
            (Expr::Column(_), Some((_, Low::Sum { scale }))) => {
                window_lows.push(Some(Low::Sum { scale }))
            }
            _ => return refuse("a running window of a lowered value other than a SUM column"),
        }
    }
    let new = Window::try_new(w.window_expr.clone(), Arc::new(input))?;
    let mut lows = lows;
    lows.extend(window_lows);
    if lows.len() != new.schema.fields().len() {
        return refuse("a window of another width");
    }
    Ok((LogicalPlan::Window(new), lows))
}

/// F34: why a running SUM, MIN or MAX (any frame, as [`is_running`] or not) of `plan` or its
/// subqueries reads a DOUBLE or DECIMAL value, which GQE does not compute as DuckDB, or None.
pub fn inexact_running(plan: &LogicalPlan) -> Option<String> {
    let mut found: Option<String> = None;
    let _ = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Window(w) = node {
            for e in &w.window_expr {
                let Expr::WindowFunction(function) = strip_alias(e) else {
                    continue;
                };
                if !matches!(function.fun.name(), "sum" | "min" | "max")
                    || function.params.order_by.is_empty()
                {
                    continue;
                }
                let inexact = function.params.args.iter().any(|a| {
                    a.get_type(w.input.schema())
                        .map_or(true, |t| t.is_floating() || t.is_decimal())
                });
                if inexact {
                    found = Some(format!("the window {e} over a DOUBLE or DECIMAL value"));
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// F34's trigger on the `written` plan of the statement (before type coercion): written casts of
/// the summands change DuckDB's sums, as for F32 ([`written_sort_sums`]).
pub fn written_running_sums(written: &LogicalPlan) -> bool {
    let written = match written {
        LogicalPlan::Explain(explain) => explain.plan.as_ref(),
        written => written,
    };
    running_marks(written, true).is_some()
}

/// F34: lowers the running windows of exact DECIMAL sums of the optimized `plan`
/// ([`running_marks`]); an error leaves them unlowered. The caller also checks the written plan
/// ([`written_running_sums`]).
pub fn lower_running_sums(plan: LogicalPlan) -> Result<LogicalPlan> {
    let Some(marks) = running_marks(&plan, false) else {
        return refuse("no running window over a DECIMAL sum");
    };
    let mut lowering = Lowering {
        names: 0,
        required: marks.required,
        sources: marks.sources,
        counts: std::collections::HashMap::new(),
        sort_sums: false,
        running: true,
        dropped: false,
        casts: vec![],
        node: 0,
    };
    let (lowered, lows) = lowering.rewrite(&plan, 0)?;
    lowering.check_dropped(&plan)?;
    let lowered = lowered_root(&plan, lowered, &lows)?;
    check_lowered_keys(&lowered)?;
    check_lowered_sorts(&lowered)?;
    if let Some(why) = inexact_running(&lowered) {
        return refuse(why);
    }
    Ok(lowered)
}

/// Whether every reference of `column` in `value` is the K of a `gqe_decimal_range` call.
fn value_reads_only_ranges(value: &Expr, column: &Column) -> bool {
    let mut outside = false;
    let _ = value.apply(|e| {
        if let Some(args) = calls(e, RANGE) {
            if matches!(args.first().map(strip_alias), Some(Expr::Column(c)) if c == column) {
                return Ok(TreeNodeRecursion::Jump);
            }
        }
        if matches!(e, Expr::Column(c) if c == column) {
            outside = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    !outside
}

/// Whether `predicate` reads a lowered column other than as the AVG of a comparison with a DOUBLE
/// literal (as [`compare_averages`] rewrote it).
fn uses_lowered_outside_comparisons(
    predicate: &Expr,
    input: &LogicalPlan,
    lows: &[Option<Low>],
) -> bool {
    let mut outside = false;
    let _ = predicate.apply(|e| {
        if let Expr::BinaryExpr(BinaryExpr { left, op, right }) = e {
            let comparison = matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            );
            let double = |e: &Expr| matches!(e, Expr::Literal(ScalarValue::Float64(Some(_)), _));
            let avg = |e: &Expr| {
                lowered_column(e, input, lows).is_some_and(|(_, l)| l == Low::Avg)
                    && matches!(e, Expr::Column(_))
            };
            if comparison && ((avg(left) && double(right)) || (double(left) && avg(right))) {
                return Ok(TreeNodeRecursion::Jump);
            }
        }
        if let Expr::Column(c) = e {
            if input
                .schema()
                .index_of_column(c)
                .is_ok_and(|i| lows.get(i).copied().flatten().is_some())
            {
                outside = true;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    outside
}

/// F31: the lowering of `e` over `input` if it is `S - A` or a projected F31 value
/// ([`Low::Value`]), `abs(..)` of it, `CAST(.. AS DOUBLE)` of either, or one of these divided by A
/// or `CAST(A AS DOUBLE)` (S a lowered SUM column, A a lowered AVG column in `nonzero`, proven
/// nonzero where `e` is evaluated, [`guarded_f31`]): (the DOUBLE value as DuckDB computes it,
/// whether `e` was DOUBLE). DuckDB computes DECIMAL minus DOUBLE in DOUBLE: RN(K / 10^s) (exact
/// below 2^53 units, else the range check fails loudly) minus the AVG, one IEEE subtraction; ABS, a
/// DOUBLE cast of a DOUBLE and the division by A are exact or one IEEE operation each, as in
/// DuckDB. A division by an A that may be 0 is refused (Codex F31 r1 M4): 0 / 0 is NaN, which
/// DuckDB compares and sorts above every number, the GPU as IEEE does.
fn f31_value(
    e: &Expr,
    input: &LogicalPlan,
    lows: &[Option<Low>],
    nonzero: &HashSet<usize>,
) -> Option<(Expr, bool)> {
    let avg = |e: &Expr| match lowered_column(e, input, lows) {
        Some((index, Low::Avg)) if matches!(strip_alias(e), Expr::Column(_)) => Some(index),
        _ => None,
    };
    let double_cast = |e: &Expr| match strip_alias(e) {
        Expr::Cast(cast) if cast.data_type == DataType::Float64 => Some(cast.expr.as_ref().clone()),
        _ => None,
    };
    match strip_alias(e) {
        // A projected F31 value (DOUBLE).
        Expr::Column(_) => match lowered_column(e, input, lows)? {
            (index, Low::Value) => Some((column_at(input, index), true)),
            _ => None,
        },
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Minus,
            right,
        }) => {
            let Some((k, Low::Sum { scale: s })) = lowered_column(left, input, lows) else {
                return None;
            };
            if !matches!(strip_alias(left), Expr::Column(_)) {
                return None;
            }
            let k = call(RANGE, vec![column_at(input, k), lit(1i64 << 53)]);
            Some((unscale(k, s) - column_at(input, avg(right)?), false))
        }
        Expr::ScalarFunction(f) if f.name() == "abs" && f.args.len() == 1 => {
            let (inner, double) = f31_value(&f.args[0], input, lows, nonzero)?;
            let abs =
                Expr::ScalarFunction(datafusion::logical_expr::expr::ScalarFunction::new_udf(
                    f.func.clone(),
                    vec![inner],
                ));
            Some((abs, double))
        }
        Expr::Cast(_) => {
            let (inner, _) = f31_value(&double_cast(e)?, input, lows, nonzero)?;
            Some((inner, true))
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => {
            let (dividend, left_double) = f31_value(left, input, lows, nonzero)?;
            let (divisor, right_double) = match double_cast(right) {
                Some(a) => (avg(&a)?, true),
                None => (avg(right)?, false),
            };
            if !nonzero.contains(&divisor) {
                return None;
            }
            // DataFusion divides in DOUBLE if an operand is DOUBLE (its analyzer casts the other).
            Some((
                dividend / column_at(input, divisor),
                left_double && right_double,
            ))
        }
        _ => None,
    }
}

/// F31: the window AVG `e` over `input` of a lowered SUM column: (its argument's index, scale).
fn f31_average(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Option<(usize, u32)> {
    match lowered_column(window_avg(e)?, input, lows)? {
        (index, Low::Sum { scale }) => Some((index, scale)),
        _ => None,
    }
}

/// F31: `e` over `input` as an F31 operand, its DOUBLE value as DuckDB computes it: an F31 value
/// without a ratio ([`f31_value`]), or a guarded one ([`guarded_f31`]).
fn f31_operand(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Option<Expr> {
    match f31_value(e, input, lows, &HashSet::new()) {
        Some((value, _)) => Some(value),
        None => guarded_f31(e, input, lows),
    }
}

/// F31: `CASE WHEN g THEN v ELSE NULL END` (or without ELSE) over `input`, v an F31 value
/// ([`f31_value`]) whose ratios divide by AVGs that `g` proves nonzero ([`nonzero_averages`]),
/// and g a condition whose lowered values are AVGs compared with literals ([`compare_averages`]),
/// lowered: Prod-DS's `CASE WHEN avg <> 0 (avg > 0) THEN |sum - avg| / avg ELSE NULL END`.
fn guarded_f31(e: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Option<Expr> {
    let Expr::Case(case) = strip_alias(e) else {
        return None;
    };
    let [(when, then)] = case.when_then_expr.as_slice() else {
        return None;
    };
    if case.expr.is_some()
        || case
            .else_expr
            .as_deref()
            .is_some_and(|other| !matches!(strip_alias(other), Expr::Literal(v, _) if v.is_null()))
    {
        return None;
    }
    let nonzero = nonzero_averages(when, input, lows);
    let (value, _) = f31_value(then, input, lows, &nonzero)?;
    let when = compare_averages(when, input, lows).ok()?;
    if uses_lowered_outside_comparisons(&when, input, lows) {
        return None;
    }
    Some(Expr::Case(Case::new(
        None,
        vec![(Box::new(when), Box::new(value))],
        Some(Box::new(lit(ScalarValue::Float64(None)))),
    )))
}

/// F31: the lowered AVG columns of `input` that the CASE condition `guard` proves nonzero where it
/// is true (NULL and false take the ELSE NULL branch): a conjunct `A <> 0`, `A = c` with c != 0,
/// `A > c` with c >= 0, `A >= c` with c > 0, `A < c` with c <= 0 or `A <= c` with c < 0 (or the
/// mirrored forms; c a literal, compared in DOUBLE as DuckDB compares the AVG), or a column that
/// the projection `input` computes as such a conjunct over the AVG's column (DataFusion's common
/// subexpression `__common_expr_<n>` of Prod-DS query_42 and query_70).
fn nonzero_averages(guard: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> HashSet<usize> {
    // The column that `conjunct` proves nonzero, if it is such a comparison.
    fn proven(conjunct: &Expr) -> Option<&Expr> {
        let Expr::BinaryExpr(BinaryExpr { left, op, right }) = strip_alias(conjunct) else {
            return None;
        };
        let constant = |e: &Expr| match double_literal(e) {
            Some(Expr::Literal(ScalarValue::Float64(Some(x)), _)) => Some(x),
            _ => None,
        };
        let (column, op, c) = match (constant(left), constant(right)) {
            (None, Some(c)) => (left.as_ref(), *op, c),
            (Some(c), None) => (right.as_ref(), op.swap()?, c),
            _ => return None,
        };
        let nonzero = match op {
            Operator::NotEq => c == 0.0,
            Operator::Eq => c != 0.0,
            Operator::Gt => c >= 0.0,
            Operator::GtEq => c > 0.0,
            Operator::Lt => c <= 0.0,
            Operator::LtEq => c < 0.0,
            _ => false,
        };
        (nonzero && matches!(strip_alias(column), Expr::Column(_))).then_some(column)
    }
    let mut out = HashSet::new();
    for conjunct in datafusion::logical_expr::utils::split_conjunction(guard) {
        if let Some(column) = proven(conjunct) {
            if let Some((index, Low::Avg)) = lowered_column(column, input, lows) {
                out.insert(index);
            }
            continue;
        }
        // A common subexpression: the projection below computes the comparison over the column
        // that it passes on as the AVG.
        let (Expr::Column(c), LogicalPlan::Projection(p)) = (strip_alias(conjunct), input) else {
            continue;
        };
        let Ok(at) = input.schema().index_of_column(c) else {
            continue;
        };
        for computed in datafusion::logical_expr::utils::split_conjunction(strip_alias(&p.expr[at]))
        {
            let Some(Expr::Column(source)) = proven(computed).map(strip_alias) else {
                continue;
            };
            for (index, low) in lows.iter().enumerate() {
                if *low == Some(Low::Avg)
                    && matches!(strip_alias(&p.expr[index]), Expr::Column(a) if a == source)
                {
                    out.insert(index);
                }
            }
        }
    }
    out
}

/// `condition` over `input` with each comparison of an F31 operand ([`f31_operand`]) with a
/// literal compared in DOUBLE, and each comparison of a lowered AVG with a literal compared in
/// DOUBLE ([`compare_averages`]). Any other use of a lowered column is refused (Codex F31 r1 m5:
/// `2 * CAST(S - A AS DOUBLE) > 0.1` too).
fn lower_condition(condition: &Expr, input: &LogicalPlan, lows: &[Option<Low>]) -> Result<Expr> {
    let lower = |placeholders: bool| -> Result<Expr> {
        let lowered = condition.clone().transform_down(|e| {
            if let Expr::BinaryExpr(BinaryExpr { left, op, right }) = &e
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
                let pair = match (
                    f31_operand(left, input, lows),
                    f31_operand(right, input, lows),
                ) {
                    (Some(l), None) => double_literal(right).map(|r| (l, r)),
                    (None, Some(r)) => double_literal(left).map(|l| (l, r)),
                    _ => None,
                };
                if let Some((l, r)) = pair {
                    let compared = match placeholders {
                        true => lit(true),
                        false => Expr::BinaryExpr(BinaryExpr::new(Box::new(l), *op, Box::new(r))),
                    };
                    return Ok(Transformed::new(compared, true, TreeNodeRecursion::Jump));
                }
            }
            Ok(Transformed::no(e))
        })?;
        compare_averages(&lowered.data, input, lows)
    };
    let residual = lower(true)?;
    if uses_lowered_outside_comparisons(&residual, input, lows) {
        return refuse(
            "a condition on a lowered value other than a comparison of an AVG or of S - A (or a \
             guarded ratio) with a literal",
        );
    }
    lower(false)
}

/// Codex F31 r1 M3, r2 majors 1-2: the optimizer folds constant expressions before the lowering,
/// and DataFusion's division of two integers is an integer division (`1/10` = 0) where DuckDB's
/// `/` is a DOUBLE division (0.1). A folded threshold cannot be told from a written one (through
/// aliases, COALESCE, BETWEEN, IN, ...), so a coerced plan (as written, before the optimizer) with
/// a division of two integer-typed operands anywhere declines the F22a/F31 attempt. An operand of
/// unknown type counts as an integer.
pub fn check_integer_divisions(coerced: &LogicalPlan) -> Result<()> {
    let mut found: Option<String> = None;
    coerced.apply_with_subqueries(|node| {
        let inputs = node.inputs();
        let schema = match inputs.as_slice() {
            [] => node.schema().as_ref().clone(),
            [first, rest @ ..] => {
                let mut schema = first.schema().as_ref().clone();
                for input in rest {
                    schema.merge(input.schema());
                }
                schema
            }
        };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                if let Expr::BinaryExpr(BinaryExpr {
                    left,
                    op: Operator::Divide,
                    right,
                }) = e
                {
                    let integer = |e: &Expr| e.get_type(&schema).map_or(true, |t| t.is_integer());
                    if integer(left) && integer(right) {
                        found = Some(e.to_string());
                        return Ok(TreeNodeRecursion::Stop);
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    match found {
        Some(division) => refuse(format!(
            "a division of two integers ({division}): DataFusion divides integers, DuckDB in DOUBLE"
        )),
        None => Ok(()),
    }
}

impl Lowering {
    /// F31: the window `w` over the lowered `input` with each window AVG of a lowered SUM S of
    /// scale s computed from the exact sums: three SUM windows over the same partition, of K, of
    /// the count of S's values and of the count of non-NULL K, and above them DuckDB's AVG of the
    /// non-NULL sums, `gqe_decimal_avg(gqe_decimal_checked_sum(sum K, count, limit), groups, s)`
    /// (an all-NULL partition: a NULL sum, a NULL AVG). The other window functions must not read a
    /// lowered value.
    fn f31_window(
        &mut self,
        w: &Window,
        input: LogicalPlan,
        lows: Vec<Option<Low>>,
    ) -> Result<(LogicalPlan, Vec<Option<Low>>)> {
        use datafusion::logical_expr::expr::WindowFunctionDefinition;
        let inputs = input.schema().fields().len();
        let mut window_expr = vec![];
        // Per window expression: its index in the new window, or (the indexes of the three SUMs,
        // the limit of the checked sum, the scale).
        let mut outputs: Vec<std::result::Result<usize, ([usize; 3], i64, u32)>> = vec![];
        let mut consumed: HashSet<usize> = HashSet::new();
        for (j, e) in w.window_expr.iter().enumerate() {
            let Some((k, s)) = f31_average(e, &input, &lows) else {
                if uses_lowered(e, &input, &lows) {
                    return refuse("a window over a lowered value next to an F31 window AVG");
                }
                outputs.push(Ok(window_expr.len()));
                window_expr.push(e.clone());
                continue;
            };
            // The SUM's aggregate output in the original plan, and its hidden count in `input`.
            let source = window_avg(&w.window_expr[j])
                .and_then(|arg| bare_column(arg, &w.input))
                .and_then(|i| aggregate_source(&w.input, i, 0));
            let counted =
                source
                    .and_then(|source| self.counts.get(&source))
                    .and_then(|(count, limit)| {
                        let fields = input.schema().fields();
                        let n = (0..fields.len()).find(|&n| {
                            fields[n].name() == count
                                && lows.get(n).copied().flatten() == Some(Low::Count)
                        })?;
                        Some((n, *limit))
                    });
            let Some((n, limit)) = counted else {
                return refuse("an F31 window AVG without the count of its SUM");
            };
            consumed.insert(n);
            let Expr::WindowFunction(function) = strip_alias(e) else {
                return refuse("an F31 window AVG that is no window function");
            };
            let k = column_at(&input, k);
            let present = datafusion::logical_expr::when(k.clone().is_null(), lit(0i64))
                .otherwise(lit(1i64))?;
            let mut sums = [0; 3];
            for (slot, arg) in [k, column_at(&input, n), present].into_iter().enumerate() {
                let mut sum = function.as_ref().clone();
                sum.fun = WindowFunctionDefinition::AggregateUDF(
                    datafusion::functions_aggregate::sum::sum_udaf(),
                );
                sum.params.args = vec![arg];
                sums[slot] = window_expr.len();
                window_expr.push(Expr::WindowFunction(Box::new(sum)));
            }
            outputs.push(Err((sums, limit, s)));
        }
        let window = LogicalPlan::Window(Window::try_new(window_expr, Arc::new(input))?);
        let mut above = vec![];
        let mut out = vec![];
        for (i, low) in lows.iter().enumerate() {
            if !consumed.contains(&i) {
                above.push(column_at(&window, i));
                out.push(*low);
            }
        }
        for (j, output) in outputs.into_iter().enumerate() {
            let (qualifier, field) = w
                .schema
                .qualified_field(w.input.schema().fields().len() + j);
            let (value, low) = match output {
                Ok(position) => (column_at(&window, inputs + position), None),
                Err(([k, n, groups], limit, s)) => {
                    let checked = call(
                        CHECKED_SUM,
                        vec![
                            column_at(&window, inputs + k),
                            column_at(&window, inputs + n),
                            lit(limit),
                        ],
                    );
                    let groups = column_at(&window, inputs + groups);
                    (
                        call(AVG, vec![checked, groups, lit(i64::from(s))]),
                        Some(Low::Avg),
                    )
                }
            };
            above.push(value.alias_qualified(qualifier.cloned(), field.name()));
            out.push(low);
        }
        let new = Projection::try_new(above, Arc::new(window))?;
        Ok((LogicalPlan::Projection(new), out))
    }
}

// ------------------------------------------------------------------------------------------------
// The functions (DataFusion evaluation for the test server; GQE evaluates them in eval.cpp and
// decimal_avg.cu).

/// DuckDB 1.5.6's `(double)((long double)sum / (long double)divisor)` on x86-64 (x87 80-bit
/// division, then rounded to DOUBLE), for |sum| <= 2^62 and 0 < divisor < 2^53: the exact
/// integer algorithm of `gqe::duckdb_average` (include/gqe/executor/decimal_avg.hpp).
pub fn duckdb_average(sum: i64, divisor: i64) -> f64 {
    if sum == 0 {
        return 0.0;
    }
    let negative = sum < 0;
    let a = sum.unsigned_abs();
    let d = divisor as u64;
    let bit_length = |v: u64| 64 - v.leading_zeros() as i32;
    let mut k = 66 + bit_length(d) - bit_length(a);
    let numerator = u128::from(a) << k;
    let mut quotient = numerator / u128::from(d);
    let mut sticky = numerator % u128::from(d) != 0;
    if quotient >> 66 != 0 {
        sticky |= quotient & 1 != 0;
        quotient >>= 1;
        k -= 1;
    }
    // quotient * 2^-k, quotient in [2^65, 2^66): the x87 significand, a round and a sticky bit.
    let mut significand = (quotient >> 2) as u64;
    let mut exponent = 2 - k;
    let round = (quotient >> 1) & 1 != 0;
    let rest = quotient & 1 != 0 || sticky;
    if round && (rest || significand & 1 != 0) {
        significand = significand.wrapping_add(1);
        if significand == 0 {
            significand = 1 << 63;
            exponent += 1;
        }
    }
    let mut rounded = significand >> 11;
    let tail = significand & 0x7FF;
    exponent += 11;
    if tail > 0x400 || (tail == 0x400 && rounded & 1 != 0) {
        rounded += 1;
        if rounded == 1 << 53 {
            rounded = 1 << 52;
            exponent += 1;
        }
    }
    // Exact: rounded < 2^53, and the value is a normal DOUBLE.
    let magnitude = rounded as f64 * 2f64.powi(exponent);
    match negative {
        true => -magnitude,
        false => magnitude,
    }
}

/// [`AVG`] or [`RANGE`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RankFunction {
    name: &'static str,
    signature: Signature,
}

impl RankFunction {
    pub fn new(name: &'static str) -> Self {
        let arity = if name == AVG { 3 } else { 2 };
        Self {
            name,
            signature: Signature::any(arity, Volatility::Immutable),
        }
    }
}

/// The integer parameter (a literal) of a call.
fn parameter(value: &ColumnarValue) -> Result<i64> {
    match value {
        ColumnarValue::Scalar(ScalarValue::Int64(Some(v))) => Ok(*v),
        _ => exec_err!("the parameter of a GQE DECIMAL function must be a BIGINT literal"),
    }
}

fn int64s(array: &ArrayRef, what: &str) -> Result<Int64Array> {
    match array.as_any().downcast_ref::<Int64Array>() {
        Some(a) => Ok(a.clone()),
        None => exec_err!("{what} of a non-BIGINT"),
    }
}

impl ScalarUDFImpl for RankFunction {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(match self.name {
            AVG => DataType::Float64,
            _ => DataType::Int64,
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let rows = args.number_rows;
        let arrays: Vec<ArrayRef> = args
            .args
            .iter()
            .map(|a| a.to_array(rows))
            .collect::<Result<_>>()?;
        match self.name {
            AVG => {
                let s = parameter(&args.args[2])?;
                if !(0..=15).contains(&s) {
                    return exec_err!("{AVG}: scale {s} out of range");
                }
                let factor = 10i64.pow(s as u32);
                let sums = int64s(&arrays[0], AVG)?;
                let counts = int64s(&arrays[1], AVG)?;
                let mut out = Vec::with_capacity(sums.len());
                for row in 0..sums.len() {
                    if sums.is_null(row) {
                        out.push(None);
                        continue;
                    }
                    let (sum, count) = (sums.value(row), counts.value(row));
                    if counts.is_null(row)
                        || sum.unsigned_abs() > AVG_SUM_LIMIT as u64
                        || count <= 0
                        || count > (AVG_DIVISOR_LIMIT - 1) / factor
                    {
                        return exec_err!(
                            "GQE: a DECIMAL average outside the exact range of DuckDB's long \
                             double division (sum {sum}, count {count}, scale {s})"
                        );
                    }
                    out.push(Some(duckdb_average(sum, count * factor)));
                }
                Ok(ColumnarValue::Array(Arc::new(Float64Array::from(out))))
            }
            _ => {
                let limit = parameter(&args.args[1])?;
                if limit < 1 {
                    return exec_err!("{RANGE}: limit {limit} out of range");
                }
                let k = int64s(&arrays[0], RANGE)?;
                if let Some(v) = k
                    .iter()
                    .flatten()
                    .find(|v| v.unsigned_abs() >= limit as u64)
                {
                    return exec_err!(
                        "GQE: a DECIMAL value of {v} scaled units, outside the precision of a \
                         DECIMAL cast (limit {limit})"
                    );
                }
                Ok(ColumnarValue::Array(arrays[0].clone()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DuckDB 1.5.6's AVG of DECIMAL(7,2) groups (sum of cents, rows, the DOUBLE), whose value is
    /// not the correctly rounded quotient (the C++ test `duckdb_averages` has the same 28).
    const DUCKDB: [(i64, i64, u64); 5] = [
        (-40409529606, 4271, 0xc0f7195be30c088c),
        (14950139031, 4203, 0x40e15e452dfb384a),
        (-1669338695, 3822, 0xc0b10fb5b7124c92),
        (0, 7, 0),
        // Codex F31 r1: 83 sums of 1089 cents, 0.13120481927710842 in DuckDB (x87), not the
        // ...845 of a DOUBLE division.
        (1089, 83, 0x3fc0cb51cbefb6f6),
    ];

    #[test]
    fn averages_round_like_duckdb() {
        for (sum, count, bits) in DUCKDB {
            assert_eq!(
                duckdb_average(sum, count * 100).to_bits(),
                bits,
                "{sum} / {count}"
            );
        }
    }

    #[test]
    fn cast_limits() {
        assert_eq!(cast_limit(0, Some((15, 4))), Some(100_000_000_000));
        assert_eq!(cast_limit(2, Some((15, 4))), Some(10_000_000_000_000));
        assert_eq!(cast_limit(2, Some((15, 1))), None);
        assert_eq!(cast_limit(0, Some((18, 4))), None);
        assert_eq!(cast_limit(4, Some((15, 4))), Some(1_000_000_000_000_000));
    }
}
