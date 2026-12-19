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

//! G-CF (experiment/design/G-CF-CONSTANT-FOLDING.md): DataFusion's optimizer evaluates every
//! column-free subexpression on the client with DataFusion's semantics, and GQE receives only the
//! result (`x > 1/10` arrives as `x > 0`). The coerced plan (after type coercion, before the
//! optimizer) of every query is checked, folded or not:
//!
//! - **Constants (an allowlist; r2 Codex review-gcf-f32 r1, r3 r2).** A maximal column-free
//!   subexpression reaches the plan only as a plain literal or in the reviewed grammar of
//!   constants ([`constant`]); anything else is refused as a constant expression outside the
//!   reviewed grammar. Since r3 the grammar holds only the forms of the campaign's column-free
//!   expressions (G-CF §3, the coerced plans of all five modes), each in its narrowest spelling:
//!   casts of NULL and of canonical literals (DATE, TIMESTAMP without fractional seconds, integer
//!   text, interval text, 'NaN'), value-preserving casts of integers, short DOUBLE literals and
//!   DECIMALs (to integer, DOUBLE, REAL, DECIMAL and string types), integer `+ - *` whose value
//!   fits DuckDB's type and DataFusion's type at every node, integer comparisons, `/` of two
//!   exact non-zero DOUBLEs (query_14), `||` of strings, DATE ± whole days or an INTEGER day count,
//!   EXTRACT of a year, quarter, month or day from a DATE, the byte-equal
//!   `regexp_replace(<integer text>, '[^0-9-]', '', 'g')` of query_24/60/94, the
//!   `ST_GeomFromText` of a POINT or POLYGON literal of the grammar of [`crate::spatial`]
//!   (SpatialBench q01, q03),
//!   and the Boolean CASE of GQE's own rewrites. No DOUBLE or DECIMAL arithmetic or comparison beyond that (DuckDB
//!   computes DECIMAL literals exactly in its own widths and keeps signed zeros), no month or
//!   TIMESTAMP arithmetic, no negation, TRY_CAST or other function. An interval's count must be a
//!   written integer ([`check_written_intervals`], on the SQL text: DataFusion reads
//!   `INTERVAL '1.5' MONTH` as one month and 15 days, DuckDB as one month).
//! - **Every expression**: R1 a division of two integers (DuckDB divides in DOUBLE: `1/10` is
//!   0.1, not 0); R2 `^` (DataFusion's BitwiseXor; DuckDB's power) and bit shifts; R3 a cast of a
//!   DOUBLE, REAL or DECIMAL with a scale to an integer type (DuckDB rounds, DataFusion and GQE
//!   truncate); R5 DATE ± an interval that is not a whole number of days (or months), and DATE −
//!   DATE (DataFusion's DATE result drops the time of day, DuckDB's is a TIMESTAMP or a day
//!   count). Inside a constant these rules give their own reasons first.
//!
//! Nothing is evaluated in DuckDB's place: a query with such an expression fails at planning.

use datafusion::arrow::datatypes::{DataType, IntervalUnit, TimeUnit};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, ScalarValue, plan_err};
use datafusion::logical_expr::{
    BinaryExpr, Cast, Expr, ExprSchemable, LogicalPlan, Operator, TryCast, Volatility,
};

/// Refuses the first expression of the coerced `plan` (subqueries included) that DataFusion folds
/// or GQE computes unlike DuckDB: a maximal constant outside the reviewed grammar
/// ([`check_constant`]) or a rule R1, R2, R3 or R5 of the module documentation.
///
/// [`crate::validate::gqe_plan`] calls it for every statement that it plans, on the analyzed plan
/// before the optimizer. It is not an analyzer rule: a session that executes GQE's lowered plans
/// (gqe-cli's test server) analyzes plans with GQE's own integer arithmetic (the timestamp
/// lowering divides microseconds).
///
/// F33 r1 (Codex review-f33-r1): `written` tells whether the statement casts a constant to BIGINT
/// (then a day count with a cast to Int64 is refused). F33 r2 (Codex review-f33-r2): a constant
/// DATE ± INTERVAL is admitted only as a comparison operand ([`check_interval_constants`]).
pub fn check(plan: &LogicalPlan, written: crate::date_days::WrittenCounts) -> Result<()> {
    plan.apply_with_subqueries(|node| {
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
                if is_constant(e) {
                    check_constant(e, &schema, written)?;
                    return Ok(TreeNodeRecursion::Jump);
                }
                check_expr(e, &schema)?;
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    check_interval_constants(plan)
}

/// F33 r2 (Codex review-f33-r2; the local rule R5b): DuckDB 1.5.6 types DATE ± INTERVAL as a
/// TIMESTAMP, and DataFusion folds a constant DATE ± INTERVAL of whole days to a DATE. Any value
/// computed from it (a CASE, COALESCE, GREATEST, LEAST, UNION, CTE column, GROUP BY key, MAX, a
/// cast, a day shift) has DuckDB's TIMESTAMP type or is rejected by DuckDB (`+(TIMESTAMP,
/// INTEGER_LITERAL)`), and tracing that type through the plan does not converge (casts, aggregates
/// and projections lose it; r1's merge check missed them). Only a comparison (=, <>, <, <=, >, >=,
/// BETWEEN, IN list) compares the TIMESTAMP at midnight as the DATE: a constant DATE ± INTERVAL is
/// admitted only as a direct operand of one (under casts, such as DataFusion's coercion), and
/// refused anywhere else, on the analyzed plan before the folding. An explicit CAST to DATE outside
/// a comparison is refused too (fail closed). DATE ± INTEGER days (a DATE in DuckDB) is not
/// concerned.
fn check_interval_constants(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        let schema = node_schema(node);
        node.apply_expressions(|expr| {
            check_interval_operands(expr, false, &schema)?;
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    Ok(())
}

/// The schema that the expressions of `node` are evaluated over (its inputs' merged, or its own).
fn node_schema(node: &LogicalPlan) -> DFSchema {
    match node.inputs().as_slice() {
        [] => node.schema().as_ref().clone(),
        [first, rest @ ..] => {
            let mut schema = first.schema().as_ref().clone();
            for input in rest {
                schema.merge(input.schema());
            }
            schema
        }
    }
}

/// Whether `e` is a constant DATE ± INTERVAL (INTERVAL + DATE), the interval not an INTEGER day
/// count of F33's coercion.
fn is_date_interval_constant(e: &Expr) -> bool {
    let Expr::BinaryExpr(BinaryExpr { left, op: Operator::Plus | Operator::Minus, right }) = e else {
        return false;
    };
    let ty = |y: &Expr| y.get_type(&DFSchema::empty()).ok();
    let date = |y: &Expr| matches!(ty(y), Some(DataType::Date32 | DataType::Date64));
    let interval = |y: &Expr| {
        matches!(ty(y), Some(DataType::Interval(_))) && crate::date_days::integer_days(y).is_none()
    };
    is_constant(e) && ((date(left) && interval(right)) || (interval(left) && date(right)))
}

/// F33 r3b (Codex review-f33-r3): the narrowest admitted form, `<DATE> ± <INTERVAL>` with `<DATE>`
/// a DATE literal or a string literal of a plain date cast to DATE, and `<INTERVAL>` one interval literal of whole
/// units (no time of day), nothing else inside.
fn is_narrow_date_interval(e: &Expr) -> bool {
    let Expr::BinaryExpr(BinaryExpr { left, op: Operator::Plus | Operator::Minus, right }) = e else {
        return false;
    };
    let date = match left.as_ref() {
        Expr::Literal(ScalarValue::Date32(Some(_)), _) => true,
        Expr::Cast(Cast { expr, data_type: DataType::Date32 }) => matches!(
            expr.as_ref(),
            Expr::Literal(ScalarValue::Utf8(Some(text)) | ScalarValue::LargeUtf8(Some(text)), _)
                if plain_date_text(text)
        ),
        _ => false,
    };
    let interval = match right.as_ref() {
        Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(i)), _) => i.nanoseconds == 0,
        Expr::Literal(ScalarValue::IntervalDayTime(Some(i)), _) => i.milliseconds == 0,
        Expr::Literal(ScalarValue::IntervalYearMonth(Some(_)), _) => true,
        _ => false,
    };
    date && interval
}

/// Whether `e` (under casts) is a constant DATE ± INTERVAL.
fn holds_date_interval(e: &Expr) -> bool {
    match e {
        Expr::Cast(Cast { expr, .. }) | Expr::TryCast(TryCast { expr, .. }) => {
            holds_date_interval(expr)
        }
        e => is_date_interval_constant(e),
    }
}

/// Whether the string literal `text` is a plain date (`YYYY-M-D`, optionally at `00:00:00`): its
/// TIMESTAMP (DuckDB's comparison type with a DATE ± INTERVAL) is the DATE at midnight.
fn plain_date_text(text: &str) -> bool {
    let date = text.strip_suffix(" 00:00:00").unwrap_or(text);
    let parts: Vec<&str> = date.split('-').collect();
    matches!(parts.as_slice(), [y, m, d]
        if y.len() == 4
            && (1..=2).contains(&m.len())
            && (1..=2).contains(&d.len())
            && [y, m, d].iter().all(|p| p.bytes().all(|b| b.is_ascii_digit())))
}

/// F33 r3b: another operand `e` of a comparison with a constant DATE ± INTERVAL must compare as
/// in DuckDB: a DATE or TIMESTAMP value that is no string (DuckDB compares DATE and TIMESTAMP in
/// TIMESTAMP, the constant at midnight; DataFusion casts the folded DATE to the same TIMESTAMP),
/// or a string literal of a plain date. A string value (DuckDB casts it to TIMESTAMP with its time
/// of day, DataFusion to DATE), a NULL or another type is refused.
fn check_date_operand(e: &Expr, schema: &DFSchema) -> Result<()> {
    let refuse = || {
        plan_err!(
            "GQE does not support the comparison operand {e} beside a constant DATE ± INTERVAL: \
             DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP and compares a string or another type \
             with it unlike DataFusion's folded DATE (admitted: DATE or TIMESTAMP values, string \
             literals of a plain date)"
        )
    };
    let mut inner = match e {
        Expr::Alias(alias) => alias.expr.as_ref(),
        e => e,
    };
    loop {
        match inner {
            Expr::Cast(Cast { expr, .. }) | Expr::TryCast(TryCast { expr, .. }) => {
                if matches!(
                    expr.get_type(schema),
                    Ok(DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
                ) {
                    return match expr.as_ref() {
                        Expr::Literal(
                            ScalarValue::Utf8(Some(text))
                            | ScalarValue::LargeUtf8(Some(text))
                            | ScalarValue::Utf8View(Some(text)),
                            _,
                        ) if plain_date_text(text) => Ok(()),
                        _ => refuse(),
                    };
                }
                inner = expr;
            }
            _ => break,
        }
    }
    if is_date_interval_constant(inner) {
        return Ok(());
    }
    match inner.get_type(schema) {
        Ok(DataType::Date32 | DataType::Date64 | DataType::Timestamp(..))
            if !matches!(inner, Expr::Literal(v, _) if v.is_null()) =>
        {
            Ok(())
        }
        _ => refuse(),
    }
}

/// Refuses a constant DATE ± INTERVAL in `e` (over `schema`) that is not of the narrow form
/// ([`is_narrow_date_interval`]) or not a direct comparison operand, and a comparison of one with
/// another operand that does not compare as in DuckDB ([`check_date_operand`]); `operand`: `e` is
/// a direct comparison operand (or a cast of one).
fn check_interval_operands(e: &Expr, operand: bool, schema: &DFSchema) -> Result<()> {
    if is_date_interval_constant(e) {
        if !is_narrow_date_interval(e) {
            return plan_err!(
                "GQE does not support the constant {e}: DuckDB 1.5.6 types DATE ± INTERVAL as \
                 TIMESTAMP, DataFusion folds it to a DATE (admitted only as a DATE literal ± one \
                 interval literal, as an operand of =, <>, <, <=, >, >=, BETWEEN or IN)"
            );
        }
        if operand {
            return Ok(());
        }
        return plan_err!(
            "GQE does not support the constant {e} outside a comparison: DuckDB 1.5.6 types DATE ± \
             INTERVAL as TIMESTAMP, DataFusion folds it to a DATE (admitted only as an operand of \
             =, <>, <, <=, >, >=, BETWEEN or IN)"
        );
    }
    let operands: Vec<&Expr> = match e {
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
            vec![left, right]
        }
        Expr::Between(between) => vec![&between.expr, &between.low, &between.high],
        Expr::InList(in_list) => std::iter::once(in_list.expr.as_ref())
            .chain(in_list.list.iter())
            .collect(),
        Expr::Cast(Cast { expr, .. }) | Expr::TryCast(TryCast { expr, .. }) => {
            return check_interval_operands(expr, operand, schema);
        }
        _ => {
            e.apply_children(|child| {
                check_interval_operands(child, false, schema)?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            return Ok(());
        }
    };
    if operands.iter().any(|x| holds_date_interval(x)) {
        for x in &operands {
            check_date_operand(x, schema)?;
        }
    }
    for x in operands {
        check_interval_operands(x, true, schema)?;
    }
    Ok(())
}

/// F40 r2 (Codex review-f40-r1): LIKE escapes whose DuckDB 1.5.6 semantics GQE does not
/// emulate. ESCAPE '%' or '_': DuckDB's matching does not follow the escape rule ('0-500%%'
/// ESCAPE '%' is true for '0-500'). A constant pattern that ends with an unescaped escape: DuckDB
/// fails only for the strings that reach it ('0-50!' ESCAPE '!' over '0-500'). GQE's engine
/// refuses both again (`gqe::check_like_escape`).
fn check_like(like: &datafusion::logical_expr::Like) -> Result<()> {
    if let Some(escape) = like.escape_char {
        if escape == '%' || escape == '_' {
            return plan_err!(
                "GQE does not support LIKE with ESCAPE '{escape}': DuckDB's matching does not \
                 follow the escape rule"
            );
        }
        if !escape.is_ascii() {
            return plan_err!("GQE supports a LIKE escape of one byte only, not '{escape}'");
        }
    }
    let mut pattern = like.pattern.as_ref();
    while let Expr::Cast(Cast { expr, .. }) | Expr::TryCast(TryCast { expr, .. }) = pattern {
        pattern = expr.as_ref();
    }
    if let Expr::Literal(
        ScalarValue::Utf8(Some(text)) | ScalarValue::LargeUtf8(Some(text)) | ScalarValue::Utf8View(Some(text)),
        _,
    ) = pattern
    {
        if let Some(escape) = like.escape_char {
            let trailing = text.chars().rev().take_while(|c| *c == escape).count();
            if trailing % 2 == 1 {
                return plan_err!(
                    "GQE does not support the LIKE pattern '{text}': it ends with an unescaped \
                     escape character '{escape}' (DuckDB fails only for strings that reach it)"
                );
            }
        }
        check_shift_and(text, like.escape_char.map(|c| c as u8))?;
    }
    Ok(())
}

/// F40 r3 (Codex review-f40-r2): GQE matches LIKE only with its shift-and kernel (like.cu; cuDF's
/// LIKE answers long multi-segment patterns and an escaped escape before '%' wrongly). As
/// `gqe::detail::parse_like_pattern` and `check_shift_and` (src/executor/like_match.hpp), over the
/// pattern's bytes: an unescaped '_' (one UTF-8 character in DuckDB, the kernel compares bytes),
/// a middle segment (between two unescaped '%', not the anchored prefix or suffix) longer than 64
/// bytes, or masks above a block's default shared memory, 48 KiB (per middle segment 256 masks of
/// 1, 2, 4 or 8 bytes by the longest middle segment, plus 8 bytes), are refused.
fn check_shift_and(text: &str, escape: Option<u8>) -> Result<()> {
    let bytes = text.as_bytes();
    let mut segments: Vec<usize> = vec![0];
    let (mut leading, mut trailing, mut wildcard) = (false, false, false);
    let mut i = 0;
    while i < bytes.len() {
        let mut c = bytes[i];
        let mut escaped = false;
        if escape == Some(c) && i + 1 < bytes.len() {
            i += 1;
            c = bytes[i];
            escaped = true;
        }
        if !escaped && c == b'%' {
            wildcard = true;
            leading |= i == 0;
            trailing |= i + 1 == bytes.len();
            if *segments.last().unwrap() != 0 {
                segments.push(0);
            }
        } else if !escaped && c == b'_' {
            return plan_err!(
                "GQE does not support '_' in the LIKE pattern '{text}': DuckDB matches one UTF-8 \
                 character, GQE's LIKE kernel compares bytes"
            );
        } else {
            *segments.last_mut().unwrap() += 1;
        }
        i += 1;
    }
    if !wildcard {
        return Ok(());
    }
    if segments.last() == Some(&0) {
        segments.pop();
    }
    let (mut first, mut last) = (0, segments.len());
    if !leading && first < last {
        first += 1;
    }
    if !trailing && first < last {
        last -= 1;
    }
    let middle = &segments[first..last];
    let longest = middle.iter().copied().max().unwrap_or(0);
    let mask = match longest {
        0..=8 => 1,
        9..=16 => 2,
        17..=32 => 4,
        33..=64 => 8,
        _ => {
            return plan_err!(
                "GQE does not support the LIKE pattern '{text}': a segment between two '%' is \
                 longer than 64 bytes"
            )
        }
    };
    let needed = middle.len() * (mask * 256 + 8);
    if needed > 48 * 1024 {
        return plan_err!(
            "GQE does not support the LIKE pattern '{text}': its {} segments between '%' need \
             {needed} bytes of shared memory (at most 49152)",
            middle.len()
        );
    }
    Ok(())
}

fn check_expr(e: &Expr, schema: &DFSchema) -> Result<()> {
    match e {
        Expr::Like(like) => check_like(like),
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            check_binary(e, left, *op, right, schema)
        }
        Expr::Cast(Cast { expr, data_type }) | Expr::TryCast(TryCast { expr, data_type }) => {
            check_cast(e, expr, data_type, schema)
        }
        _ => Ok(()),
    }
}

fn check_binary(
    e: &Expr,
    left: &Expr,
    op: Operator,
    right: &Expr,
    schema: &DFSchema,
) -> Result<()> {
    let ty = |x: &Expr| x.get_type(schema).ok();
    match op {
        // R1 (an operand of unknown type counts as an integer).
        Operator::Divide => {
            let integer = |x: &Expr| ty(x).is_none_or(|t| t.is_integer());
            if integer(left) && integer(right) {
                return plan_err!(
                    "GQE does not support the integer division {e}: DuckDB's / divides integers \
                     in DOUBLE (1/10 is 0.1), DataFusion and GQE truncate (0)"
                );
            }
        }
        // R2.
        Operator::BitwiseXor | Operator::BitwiseShiftLeft | Operator::BitwiseShiftRight => {
            return plan_err!(
                "GQE does not support the bitwise operator {op} ({e}): DuckDB reads ^ as a power, \
                 DataFusion as XOR, and its shifts are not verified against DuckDB"
            );
        }
        Operator::Plus | Operator::Minus | Operator::Multiply => {
            // R5.
            let (lt, rt) = (ty(left), ty(right));
            let date =
                |t: &Option<DataType>| matches!(t, Some(DataType::Date32 | DataType::Date64));
            if op == Operator::Minus && date(&lt) && date(&rt) {
                return plan_err!(
                    "GQE does not support DATE - DATE ({e}): DuckDB returns a number of days, \
                     DataFusion a duration"
                );
            }
            if op != Operator::Multiply {
                let interval = if date(&lt) && !date(&rt) {
                    Some(right)
                } else if date(&rt) && !date(&lt) && op == Operator::Plus {
                    Some(left)
                } else {
                    None
                };
                if let Some(interval) = interval {
                    if !whole_days(interval) {
                        return plan_err!(
                            "GQE does not support DATE ± {interval} ({e}) unless the interval is \
                             a whole number of days or months: DuckDB returns a TIMESTAMP with \
                             the time of day, DataFusion a DATE without it"
                        );
                    }
                    // F33 (crate::date_days): over a column (or with a column's count), only DATE ±
                    // a constant INTEGER day count; its count is a constant of the grammar
                    // ([`check_constant`], |n| <= MAX_DAYS).
                    if !is_constant(e) {
                        match crate::date_days::integer_days(interval) {
                            Some(count) if is_constant(count) => {}
                            Some(_) => {
                                return plan_err!(
                                    "GQE does not support DATE ± {interval} ({e}) with a day count \
                                     that is not a constant: GQE adds only a constant INTEGER \
                                     number of days to a DATE column"
                                );
                            }
                            None => {
                                return plan_err!(
                                    "GQE does not support DATE ± {interval} over a column ({e}): \
                                     DuckDB's DATE ± INTERVAL is a TIMESTAMP (a month ends at the \
                                     month's last day), DataFusion's a DATE; GQE adds only a \
                                     constant INTEGER number of days to a DATE column"
                                );
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// R3: whether a cast of `inner` (over `schema`) to an integer rounds in DuckDB, where DataFusion
/// and GQE truncate: from a floating-point value (not an integral literal) or a DECIMAL with a
/// scale, or from a value of unknown type.
fn rounds(inner: &Expr, schema: &DFSchema) -> bool {
    match &inner.get_type(schema).ok() {
        Some(DataType::Float16 | DataType::Float32 | DataType::Float64) => {
            !integral_float_literal(inner)
        }
        Some(
            DataType::Decimal32(_, s)
            | DataType::Decimal64(_, s)
            | DataType::Decimal128(_, s)
            | DataType::Decimal256(_, s),
        ) => *s > 0,
        Some(_) => false,
        None => true,
    }
}

/// F36 r2 (Codex F36 r1 major 1): whether `plan` (subqueries included) still has a cast to an
/// integer that [`rounds`], by type: after the optimizer, whose common subexpression
/// elimination can move query_81's quotient into a column (`CAST(<DOUBLE column> AS INT)`),
/// where `decimal::segment_operands` no longer sees it. The F16 attempt, the only planning in
/// which [`check_cast`] lets query_81's casts through, declines such a plan.
pub(crate) fn has_rounding_cast(plan: &LogicalPlan) -> bool {
    rounding_cast_beyond(plan, |_, _| false)
}

/// Whether `plan` (subqueries included) has a cast to an integer that [`rounds`] and that
/// `admitted(node, cast)` does not admit. F36 r3 (Codex F36 r2 minor B): an expression's types
/// are those of its node's inputs, as in [`check`] (not the merged output schema, in which an
/// output named like the optimizer's `__common_expr_1` hides the input column).
pub(crate) fn rounding_cast_beyond(
    plan: &LogicalPlan,
    mut admitted: impl FnMut(&LogicalPlan, &Expr) -> bool,
) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        let mut schema = node_schema(node);
        if let LogicalPlan::TableScan(scan) = node {
            if let Ok(source) =
                DFSchema::try_from_qualified_schema(scan.table_name.clone(), &scan.source.schema())
            {
                schema.merge(&source);
            }
        }
        let _ = node.apply_expressions(|e| {
            e.apply(|x| {
                if let Expr::Cast(datafusion::logical_expr::Cast { expr, data_type })
                | Expr::TryCast(datafusion::logical_expr::TryCast { expr, data_type }) = x
                {
                    found |= data_type.is_integer() && rounds(expr, &schema) && !admitted(node, x);
                }
                Ok(if found {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })
        });
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    found
}

fn check_cast(e: &Expr, inner: &Expr, to: &DataType, schema: &DFSchema) -> Result<()> {
    let from = inner.get_type(schema).ok();
    // R3.
    if to.is_integer() {
        let rounds = rounds(inner, schema);
        // F36: query_81's INT key of a SUM, which only the F16 attempt may lower exactly
        // (`decimal::segment_key`); a cast that it does not lower is refused there
        // (`validate::lower_decimal_keys`) and here by every other planning.
        if rounds
            && !(crate::decimal::deferral_enabled()
                && crate::decimal::segment_operands(e).is_some())
        {
            let from =
                from.map_or_else(|| "a value of unknown type".to_string(), |t| t.to_string());
            return plan_err!(
                "GQE does not support the cast {e} from {from} to {to}: DuckDB rounds to an \
                 integer, DataFusion and GQE truncate"
            );
        }
    }
    Ok(())
}

/// Whether `e` has no column, outer reference, subquery, aggregate, window, placeholder or
/// volatile function: DataFusion's optimizer folds it.
fn is_constant(e: &Expr) -> bool {
    !e.exists(|x| {
        Ok(match x {
            Expr::Column(_)
            | Expr::OuterReferenceColumn(..)
            | Expr::ScalarSubquery(_)
            | Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::AggregateFunction(_)
            | Expr::WindowFunction(_)
            | Expr::Placeholder(_)
            // GROUPING SETS (()) is no value.
            | Expr::GroupingSet(_) => true,
            #[allow(deprecated)]
            Expr::Wildcard { .. } => true,
            Expr::ScalarFunction(f) => f.func.signature().volatility == Volatility::Volatile,
            _ => false,
        })
    })
    .unwrap_or(false)
}

fn strip(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(a) => strip(&a.expr),
        Expr::Negative(x) => strip(x),
        e => e,
    }
}

fn float_literal(e: &Expr) -> Option<f64> {
    match strip(e) {
        Expr::Literal(ScalarValue::Float64(Some(v)), _) => Some(*v),
        Expr::Literal(ScalarValue::Float32(Some(v)), _) => Some(f64::from(*v)),
        _ => None,
    }
}

fn integral_float_literal(e: &Expr) -> bool {
    float_literal(e).is_some_and(|v| v.is_finite() && v.fract() == 0.0)
}

fn fits(v: i128, bits: u32) -> bool {
    if bits >= 128 {
        return true;
    }
    let max = (1i128 << (bits - 1)) - 1;
    (-max - 1..=max).contains(&v)
}

/// Whether the interval operand of DATE ± interval is a whole number of days or months: a
/// literal interval without a sub-day part, a string `'<n> day(s)|month(s)|year(s)'` cast to an
/// interval, or DataFusion's DATE + INTEGER coercion `CAST(CAST(n * 86400 AS Duration(s)) AS
/// Interval)`.
fn whole_days(e: &Expr) -> bool {
    const NANOS_PER_DAY: i64 = 86_400_000_000_000;
    match e {
        Expr::Alias(a) => whole_days(&a.expr),
        Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(i)), _) => i.nanoseconds == 0,
        Expr::Literal(ScalarValue::IntervalDayTime(Some(i)), _) => i.milliseconds == 0,
        Expr::Literal(ScalarValue::IntervalYearMonth(Some(_)), _) => true,
        Expr::Literal(ScalarValue::DurationSecond(Some(v)), _) => v % 86_400 == 0,
        Expr::Literal(ScalarValue::DurationNanosecond(Some(v)), _) => v % NANOS_PER_DAY == 0,
        Expr::Cast(Cast {
            expr,
            data_type: DataType::Interval(IntervalUnit::MonthDayNano),
        }) => match string_literal(expr) {
            Some(text) => text.split_once(' ').is_some_and(|(count, unit)| {
                !count.is_empty()
                    && count.len() <= 9
                    && count.bytes().all(|b| b.is_ascii_digit())
                    && matches!(
                        unit.to_ascii_lowercase().as_str(),
                        "day" | "days" | "month" | "months" | "year" | "years"
                    )
            }),
            None => whole_days(expr),
        },
        Expr::Cast(Cast {
            expr,
            data_type: DataType::Duration(TimeUnit::Second),
        }) => {
            matches!(
                expr.as_ref(),
                Expr::BinaryExpr(BinaryExpr { op: Operator::Multiply, right, .. })
                    if matches!(right.as_ref(), Expr::Literal(ScalarValue::Int64(Some(86_400)), _))
            )
        }
        _ => false,
    }
}

// ------------------------------------------------------------------------------------------------
// The reviewed grammar of constants (r3: the campaign's forms only).

/// The reason of every refused constant.
const OUTSIDE: &str = "it is outside the reviewed grammar of constant expressions that DuckDB \
                       1.5.6 and DataFusion evaluate alike";

/// The days of DuckDB's and DataFusion's common DATE range that a constant DATE may reach: the
/// years 0001 to 9999 (DataFusion's dates end at year 262143, DuckDB's at 5881580).
const DATE_DAYS: std::ops::RangeInclusive<i64> = -719_162..=2_932_896;

/// The only `regexp_replace` of the grammar: Prod-DS query_24, query_60 and query_94 strip
/// everything but digits and `-` from an integer's text, which keeps it (byte-equal pattern,
/// replacement and flags; Codex review-gcf-f32 r2: '[^0-9--0-]' is read differently).
const REGEXP_REPLACE: (&str, &str, &str) = ("[^0-9-]", "", "g");

/// What a constant of the grammar is. Values that DuckDB and DataFusion compute alike only as a
/// whole (a DOUBLE, a DECIMAL, a TIMESTAMP) take part in no arithmetic or comparison of the
/// grammar beyond the listed forms.
#[derive(Clone, Debug)]
enum K {
    Null,
    Bool,
    /// An integer value and the width in bits of DuckDB's type of it; None for integer literals
    /// only (an INTEGER, which DuckDB fits to the other operand's type).
    Int(i128, Option<u32>),
    /// A DOUBLE value that both engines hold exactly alike: a cast of an integer of at most 2^53,
    /// of a short DOUBLE literal, of a DECIMAL (one correctly rounded division in both), or of
    /// 'NaN'/'Infinity'. Only `/` of two of them (Prod-DS query_14) computes with it.
    Double(f64),
    /// A quotient of two [`K::Double`]s (one IEEE division in both engines); no further use.
    Quotient,
    /// A DOUBLE literal of the batch session, which DuckDB reads as a DECIMAL.
    FloatLiteral(f64),
    /// An exact DECIMAL: (unscaled value, scale); no arithmetic.
    Decimal(i128, i8),
    Str(String),
    /// A DATE, with its days since 1970-01-01 where known.
    Date(Option<i64>),
    /// A TIMESTAMP with its number of fractional digits (at most 6, DuckDB's microseconds; no cast
    /// to a coarser unit rounds it) and whether it has a time zone (no cast changes that).
    Timestamp(u32, bool),
    Interval { months: i32, days: i32, nanos: i64 },
    /// DataFusion's DATE + INTEGER coercion of n days: `CAST(CAST(n * 86400 AS Duration(s)) AS
    /// Interval)`, n an INTEGER (DuckDB has no DATE + BIGINT).
    Days(i128),
    /// A literal of another type, or an exact REAL; no arithmetic.
    Other,
}

/// Refuses the maximal constant `e` if a rule R1, R2, R3 or R5 refuses any node of it (their
/// reasons first) or if it is neither a plain literal nor in the reviewed grammar ([`constant`]).
/// A DATE + INTEGER day count beside a column becomes `gqe_date_add_days` (F33, crate::date_days)
/// for |n| <= 106751, whose n days DataFusion's interval holds in 64-bit nanoseconds.
fn check_constant(
    e: &Expr,
    schema: &DFSchema,
    written: crate::date_days::WrittenCounts,
) -> Result<()> {
    e.apply(|x| {
        check_expr(x, schema)?;
        Ok(TreeNodeRecursion::Continue)
    })?;
    // F33 r1 (Codex review-f33-r1): DataFusion's coercion casts every day count to BIGINT, so a
    // count with a cast to Int64 may be DuckDB's BIGINT (`5::INTEGER::BIGINT`) where the statement
    // writes such a cast (crate::date_days::WrittenCounts).
    if written.wide_integer_cast {
        let mut wide = None;
        e.apply(|x| {
            if crate::date_days::integer_days(x).is_some_and(crate::date_days::count_has_int64_cast)
            {
                wide = Some(x.to_string());
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if let Some(shift) = wide {
            return plan_err!(
                "GQE does not support DATE ± {shift}: DuckDB adds only an INTEGER number of days \
                 to a DATE (no BIGINT), and the statement casts a constant to BIGINT, which \
                 DataFusion's coercion of the day count (always BIGINT) cannot tell from it"
            );
        }
    }
    if matches!(strip_alias(e), Expr::Literal(..)) {
        return Ok(());
    }
    match constant(e) {
        Ok(K::Days(n)) if n.unsigned_abs() > crate::date_days::MAX_DAYS as u128 => plan_err!(
            "GQE does not support DATE ± {n} days over a column: GQE adds at most {} days to a \
             DATE column (DataFusion holds the day count as 64-bit nanoseconds; DuckDB adds {n} \
             days)",
            crate::date_days::MAX_DAYS
        ),
        Ok(_) => Ok(()),
        Err(detail) => plan_err!(
            "GQE does not support the constant expression {e}: {OUTSIDE} ({detail})"
        ),
    }
}

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(a) => strip_alias(&a.expr),
        e => e,
    }
}

/// The bits of a signed integer type.
fn integer_bits(t: &DataType) -> Option<u32> {
    match t {
        DataType::Int8 => Some(8),
        DataType::Int16 => Some(16),
        DataType::Int32 => Some(32),
        DataType::Int64 => Some(64),
        _ => None,
    }
}

/// The bits of DataFusion's integer type of the constant `e` (its type without columns).
fn datafusion_bits(e: &Expr) -> Option<u32> {
    e.get_type(&DFSchema::empty()).ok().as_ref().and_then(integer_bits)
}

/// The value of a DOUBLE literal if its shortest decimal form has at most 15 significant digits
/// (DuckDB's DECIMAL of the same digits converts to the same DOUBLE).
fn short_double(v: f64) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    let text = format!("{v:e}");
    let mantissa = text.split('e').next()?;
    let digits = mantissa.bytes().filter(u8::is_ascii_digit).count();
    (digits <= 15).then_some(v)
}

/// `d` days after the DATE `date`, within [`DATE_DAYS`].
fn add_days(date: Option<i64>, d: i128) -> Result<K, String> {
    match date {
        Some(days) => {
            let r = i128::from(days) + d;
            match DATE_DAYS.contains(&i64::try_from(r).map_err(|_| "a DATE out of range")?) {
                true => Ok(K::Date(Some(r as i64))),
                false => Err("a DATE outside the years 0001 to 9999".to_string()),
            }
        }
        None => Err("DATE arithmetic of an unknown DATE".to_string()),
    }
}

/// The grammar node `e` ([`check_constant`]); Err with the reason of the first node outside.
fn constant(e: &Expr) -> Result<K, String> {
    match e {
        Expr::Alias(a) => constant(&a.expr),
        Expr::Literal(v, _) => Ok(literal(v)),
        Expr::Cast(Cast { expr, data_type }) => cast(e, expr, data_type),
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => binary(e, left, *op, right),
        Expr::ScalarFunction(f) => function(e, f.name(), &f.args),
        Expr::Not(x) => match constant(x)? {
            K::Bool => Ok(K::Bool),
            _ => Err(format!("the expression {e}")),
        },
        // GQE's own rewrites (crate::string_case) leave CASE WHEN <constant> THEN true ELSE false.
        Expr::Case(case) if case.expr.is_none() => {
            let mut parts: Vec<&Expr> = vec![];
            for (when, then) in &case.when_then_expr {
                parts.push(when);
                parts.push(then);
            }
            parts.extend(case.else_expr.as_deref());
            for part in parts {
                if !matches!(constant(part)?, K::Bool | K::Null) {
                    return Err(format!("the expression {e}"));
                }
            }
            Ok(K::Bool)
        }
        _ => Err(format!("the expression {e}")),
    }
}

fn literal(v: &ScalarValue) -> K {
    if v.is_null() {
        return K::Null;
    }
    let int = |v: i128| K::Int(v, (!fits(v, 32)).then_some(if fits(v, 64) { 64 } else { 128 }));
    match v {
        ScalarValue::Int8(Some(x)) => int(i128::from(*x)),
        ScalarValue::Int16(Some(x)) => int(i128::from(*x)),
        ScalarValue::Int32(Some(x)) => int(i128::from(*x)),
        ScalarValue::Int64(Some(x)) => int(i128::from(*x)),
        ScalarValue::Float64(Some(x)) => K::FloatLiteral(*x),
        ScalarValue::Decimal128(Some(x), _, s) => K::Decimal(*x, *s),
        ScalarValue::Utf8(Some(t)) | ScalarValue::Utf8View(Some(t)) | ScalarValue::LargeUtf8(Some(t)) => {
            K::Str(t.clone())
        }
        ScalarValue::Boolean(Some(_)) => K::Bool,
        ScalarValue::Date32(Some(d)) => K::Date(Some(i64::from(*d))),
        ScalarValue::IntervalMonthDayNano(Some(i)) => K::Interval {
            months: i.months,
            days: i.days,
            nanos: i.nanoseconds,
        },
        _ => K::Other,
    }
}

/// An integer result `v` of the node `e` of DuckDB width `w` (None: INTEGER literals): it must fit
/// DuckDB's type and DataFusion's type of `e` (Codex review-gcf-f32 r2: DataFusion computes
/// `2147483647::INTEGER + EXTRACT(...)` in Int32, DuckDB in BIGINT).
fn int(v: i128, w: Option<u32>, e: &Expr) -> Result<K, String> {
    let bits = w.unwrap_or(32);
    let Some(datafusion) = datafusion_bits(e) else {
        return Err(format!("{e}: not an integer type in DataFusion"));
    };
    match bits <= 64 && fits(v, bits) && fits(v, datafusion) {
        true => Ok(K::Int(v, w)),
        false => Err(format!(
            "{e}: its value {v} overflows the {bits}-bit integer that DuckDB computes it in or \
             DataFusion's {datafusion}-bit integer"
        )),
    }
}

/// The interval of a string `'<n> <unit>'` cast to an interval, n a digit string.
fn interval_text(text: &str) -> Option<K> {
    let (count, unit) = text.split_once(' ')?;
    if count.is_empty() || count.len() > 9 || !count.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: i64 = count.parse().ok()?;
    let unit = unit.to_ascii_lowercase();
    let unit = unit.strip_suffix('s').unwrap_or(&unit);
    let (months, days, nanos) = match unit {
        "year" => (n.checked_mul(12)?, 0, 0),
        "month" => (n, 0, 0),
        "day" => (0, n, 0),
        "hour" => (0, 0, n.checked_mul(3_600_000_000_000)?),
        "minute" => (0, 0, n.checked_mul(60_000_000_000)?),
        "second" => (0, 0, n.checked_mul(1_000_000_000)?),
        _ => return None,
    };
    Some(K::Interval {
        months: i32::try_from(months).ok()?,
        days: i32::try_from(days).ok()?,
        nanos,
    })
}

/// The fractional digits of a timestamp's text (after its `.`, before an offset).
fn fraction_digits(text: &str) -> u32 {
    match text.split_once('.') {
        Some((_, rest)) => rest.bytes().take_while(u8::is_ascii_digit).count() as u32,
        None => 0,
    }
}

/// The fractional digits of a timestamp unit.
fn unit_digits(unit: &TimeUnit) -> u32 {
    match unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 3,
        TimeUnit::Microsecond => 6,
        TimeUnit::Nanosecond => 9,
    }
}

fn is_string(t: &DataType) -> bool {
    matches!(t, DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8)
}

fn cast(e: &Expr, inner: &Expr, to: &DataType) -> Result<K, String> {
    // DataFusion's DATE + INTEGER coercion.
    if matches!(to, DataType::Interval(IntervalUnit::MonthDayNano)) {
        if let Expr::Cast(Cast {
            expr: seconds,
            data_type: DataType::Duration(TimeUnit::Second),
        }) = strip_alias(inner)
        {
            if let Expr::BinaryExpr(BinaryExpr { left, op: Operator::Multiply, right }) =
                strip_alias(seconds)
            {
                if matches!(
                    strip_alias(right),
                    Expr::Literal(ScalarValue::Int64(Some(86_400)), _)
                ) {
                    return match constant(left)? {
                        K::Int(n, w) if w.is_none_or(|w| w <= 32) => Ok(K::Days(n)),
                        _ => Err(format!(
                            "{e}: DuckDB adds only an INTEGER number of days to a DATE"
                        )),
                    };
                }
            }
        }
    }
    let read_alike = "only the spellings that DuckDB and DataFusion read alike are accepted";
    let k = constant(inner)?;
    let out = match (k, to) {
        (K::Null, _) => Some(K::Null),
        (K::Int(v, w), t) if integer_bits(t).is_some() => {
            let b = integer_bits(t).unwrap();
            if !fits(v, b) {
                return Err(format!("{e}: {v} does not fit {t}"));
            }
            // A widening cast may be DataFusion's coercion, which DuckDB does not apply: the
            // narrower width stays (conservative).
            Some(K::Int(v, Some(w.map_or(b, |w| w.min(b)))))
        }
        (K::Int(v, _), DataType::Float64) => {
            (v.unsigned_abs() <= 1u128 << 53).then_some(K::Double(v as f64))
        }
        // An exact REAL (a coerced operand beside a REAL column); no arithmetic of its own.
        (K::Int(v, _), DataType::Float32) => (v.unsigned_abs() <= 1u128 << 24).then_some(K::Other),
        (K::Int(v, _), DataType::Decimal128(p, s)) if *s >= 0 => 10i128
            .checked_pow(*s as u32)
            .and_then(|f| v.checked_mul(f))
            .filter(|u| u.unsigned_abs() < 10u128.pow(u32::from(*p)))
            .map(|u| K::Decimal(u, *s)),
        (K::Int(v, _), t) if is_string(t) => Some(K::Str(v.to_string())),
        (K::FloatLiteral(v), DataType::Float64) => short_double(v).map(K::Double),
        (K::FloatLiteral(v), DataType::Decimal128(p, s)) if *s >= 0 => {
            // A short DOUBLE literal whose digits fit the DECIMAL: DuckDB's DECIMAL literal of the
            // same digits, if DataFusion's cast (RN(v * 10^s), rounded to an integer) gives
            // exactly its unscaled value.
            short_double(v).and_then(|v| {
                let text = format!("{v}");
                let (int, frac) = decimal_text(&text)?;
                if frac > *s as usize || int + *s as usize > usize::from(*p) {
                    return None;
                }
                let negative = text.starts_with('-');
                let body = text.trim_start_matches('-');
                let (i, f) = body.split_once('.').unwrap_or((body, ""));
                let digits = format!("{i}{f:0<width$}", width = *s as usize);
                let exact: i128 = digits.parse().ok()?;
                let exact = if negative { -exact } else { exact };
                let cast = (v * 10f64.powi(i32::from(*s))).round();
                (cast.is_finite() && cast.abs() < 1e38 && cast as i128 == exact)
                    .then_some(K::Decimal(exact, *s))
            })
        }
        // One correctly rounded division of two exact DOUBLEs in both engines.
        (K::Decimal(v, s), DataType::Float64) => (v.unsigned_abs() <= 1u128 << 53
            && (0..=22).contains(&s))
        .then(|| K::Double(v as f64 / 10f64.powi(i32::from(s)))),
        (K::Decimal(v, s), DataType::Decimal128(p, t)) if *t >= s && s >= 0 => 10i128
            .checked_pow((*t - s) as u32)
            .and_then(|f| v.checked_mul(f))
            .filter(|u| u.unsigned_abs() < 10u128.pow(u32::from(*p)))
            .map(|u| K::Decimal(u, *t)),
        (K::Str(text), DataType::Date32) => match date_days(&text) {
            Some(d) => Some(K::Date(Some(d))),
            None => return Err(format!("{e}: {read_alike}")),
        },
        // At most the target unit's fractional digits, so that no precision rounds or truncates
        // it (Codex review-gcf-f32 r2: TIMESTAMP(3) and TIMESTAMP(0) of '...59.999999').
        (K::Str(text), DataType::Timestamp(unit, tz)) => {
            let digits = fraction_digits(&text);
            match digits <= unit_digits(unit)
                && crate::timestamps::timestamp_text(&text)
                    .is_some_and(|t| t.offset.is_some() == tz.is_some())
            {
                true => Some(K::Timestamp(digits, tz.is_some())),
                false => return Err(format!("{e}: {read_alike}")),
            }
        }
        (K::Str(text), t) if integer_bits(t).is_some() => {
            let b = integer_bits(t).unwrap();
            match integer_text(&text).then(|| text.parse::<i128>().ok()).flatten() {
                Some(v) if fits(v, b) => Some(K::Int(v, Some(b))),
                _ => return Err(format!("{e}: {read_alike}")),
            }
        }
        // Only the names of NaN and the infinities.
        (K::Str(text), DataType::Float64) => match text.as_str() {
            "NaN" => Some(K::Double(f64::NAN)),
            "Infinity" => Some(K::Double(f64::INFINITY)),
            "-Infinity" => Some(K::Double(f64::NEG_INFINITY)),
            _ => return Err(format!("{e}: {read_alike}")),
        },
        (K::Str(t), t2) if is_string(t2) => Some(K::Str(t)),
        (K::Str(text), DataType::Interval(IntervalUnit::MonthDayNano)) => match interval_text(&text)
        {
            Some(k) => Some(k),
            None => return Err(format!("{e}: {read_alike}")),
        },
        (K::Date(d), DataType::Date32) => Some(K::Date(d)),
        (K::Date(_), DataType::Timestamp(_, None)) => Some(K::Timestamp(0, false)),
        (K::Timestamp(digits, zoned), DataType::Timestamp(unit, tz))
            if digits <= unit_digits(unit) && zoned == tz.is_some() =>
        {
            Some(K::Timestamp(digits, zoned))
        }
        (K::Bool, DataType::Boolean) => Some(K::Bool),
        _ => None,
    };
    out.ok_or_else(|| format!("the cast {e}"))
}

fn binary(e: &Expr, left: &Expr, op: Operator, right: &Expr) -> Result<K, String> {
    let (l, r) = (constant(left)?, constant(right)?);
    match (l, op, r) {
        // Integer + - * checked at every node against both engines' types.
        (K::Int(a, wa), Operator::Plus | Operator::Minus | Operator::Multiply, K::Int(b, wb)) => {
            let v = match op {
                Operator::Plus => a.checked_add(b),
                Operator::Minus => a.checked_sub(b),
                _ => a.checked_mul(b),
            };
            let w = match (wa, wb) {
                (None, None) => None,
                (Some(w), None) | (None, Some(w)) => Some(w),
                (Some(a), Some(b)) => Some(a.max(b)),
            };
            match v {
                Some(v) => int(v, w, e),
                None => Err(format!("{e}: it overflows")),
            }
        }
        (K::Int(..), Operator::Divide, K::Int(..)) => Err(format!("the integer division {e}")),
        // Prod-DS query_14: CAST(2.0 AS DOUBLE) / CAST(3.0 AS DOUBLE), one IEEE division of exact
        // values; no zero (signed zeros), no NaN or infinity.
        (K::Double(a), Operator::Divide, K::Double(b))
            if a.is_finite() && b.is_finite() && a != 0.0 && b != 0.0 =>
        {
            Ok(K::Quotient)
        }
        (l @ (K::FloatLiteral(_) | K::Double(_) | K::Quotient | K::Decimal(..)), _, r)
        | (l, _, r @ (K::FloatLiteral(_) | K::Double(_) | K::Quotient | K::Decimal(..))) => {
            let fractional =
                |k: &K| matches!(k, K::FloatLiteral(v) if !v.is_finite() || v.fract() != 0.0);
            match fractional(&l) || fractional(&r) {
                true => Err(format!(
                    "{e} with a fractional DOUBLE literal: DuckDB computes it in exact DECIMAL, \
                     DataFusion folds it in DOUBLE"
                )),
                false => Err(format!(
                    "{e}: DuckDB computes DOUBLE and DECIMAL constants in its own types (exact \
                     DECIMAL literals, its DECIMAL widths, signed zeros), DataFusion in its own"
                )),
            }
        }
        (K::Str(a), Operator::StringConcat, K::Str(b)) => Ok(K::Str(a + &b)),
        (K::Date(d), Operator::Plus | Operator::Minus, K::Days(n))
        | (K::Days(n), Operator::Plus, K::Date(d)) => {
            add_days(d, if op == Operator::Minus { -n } else { n })
        }
        // DATE ± whole days.
        (K::Date(d), Operator::Plus | Operator::Minus, K::Interval { months: 0, days, nanos: 0 })
        | (K::Interval { months: 0, days, nanos: 0 }, Operator::Plus, K::Date(d)) => {
            let sign: i128 = if op == Operator::Minus { -1 } else { 1 };
            add_days(d, sign * i128::from(days))
        }
        // A comparison of two integers.
        (
            K::Int(..),
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom,
            K::Int(..),
        ) => Ok(K::Bool),
        // Two known DATEs (day numbers), and string equality (GQE's own CASE of crate::string_case;
        // both engines compare bytes).
        (
            K::Date(Some(_)),
            Operator::Eq | Operator::NotEq | Operator::Lt | Operator::LtEq | Operator::Gt
            | Operator::GtEq,
            K::Date(Some(_)),
        )
        | (K::Str(_), Operator::Eq | Operator::NotEq, K::Str(_)) => Ok(K::Bool),
        (K::Bool, Operator::And | Operator::Or, K::Bool) => Ok(K::Bool),
        _ => Err(format!("the operation {e}")),
    }
}

fn function(e: &Expr, name: &str, args: &[Expr]) -> Result<K, String> {
    match (name, args) {
        // EXTRACT(<field> FROM <DATE>): DuckDB's BIGINT, DataFusion's type of the call.
        ("date_part", [field, date]) => {
            let (K::Str(field), K::Date(Some(d))) = (constant(field)?, constant(date)?) else {
                return Err(format!("the function {e}"));
            };
            let (y, m, day) = civil(d);
            let v = match field.to_ascii_lowercase().as_str() {
                "year" => y,
                "quarter" => (m - 1) / 3 + 1,
                "month" => m,
                "day" => day,
                _ => return Err(format!("the field {field} of {e}")),
            };
            int(i128::from(v), Some(64), e)
        }
        // regexp_replace(<integer's text>, '[^0-9-]', '', 'g'): the class matches no character of
        // the text, so the text stays (byte-equal arguments only).
        ("regexp_replace", [text, pattern, replacement, flags]) => {
            let (K::Str(text), K::Str(pattern), K::Str(replacement), K::Str(flags)) = (
                constant(text)?,
                constant(pattern)?,
                constant(replacement)?,
                constant(flags)?,
            ) else {
                return Err(format!("the function {e}"));
            };
            let integer = integer_text(&text) && !text.starts_with('+');
            match (pattern.as_str(), replacement.as_str(), flags.as_str()) == REGEXP_REPLACE
                && integer
            {
                true => Ok(K::Str(text)),
                false => Err(format!("the function {e}")),
            }
        }
        // Spatial S1 (crate::spatial): ST_GeomFromText of a POINT (S2b: or POLYGON) literal of
        // its grammar, whose WKB DataFusion computes as DuckDB does (correctly rounded
        // coordinates).
        ("st_geomfromtext", [text]) => match constant(text)? {
            K::Str(text) if crate::spatial::wkt_geometry(&text).is_some() => Ok(K::Other),
            _ => Err(format!("the function {e}")),
        },
        _ => Err(format!("the function {e}")),
    }
}

/// Refuses a statement with an interval whose count is not a written integer (Codex
/// review-gcf-f32 r1): `INTERVAL '<n> <unit> ...'`, `INTERVAL '<n>' <unit>`, `INTERVAL <n>
/// <unit>` and `'<n> <unit>'::INTERVAL` with integers n. DataFusion reads `INTERVAL '1.5' MONTH`
/// as one month and 15 days and `'0.5' MONTH` as 15 days, DuckDB 1.5.6 as one month and none.
pub fn check_written_intervals(statement: &datafusion::sql::sqlparser::ast::Statement) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, Value, visit_expressions};
    use std::ops::ControlFlow;
    let count = |t: &str| {
        let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
    };
    // '<n> <unit> [<n> <unit> ...]'.
    let text = |t: &str| {
        let words: Vec<&str> = t.split_whitespace().collect();
        !words.is_empty()
            && words.len() % 2 == 0
            && words.chunks(2).all(|w| {
                count(w[0]) && !w[1].is_empty() && w[1].bytes().all(|b| b.is_ascii_alphabetic())
            })
    };
    let string = |e: &SqlExpr| match e {
        SqlExpr::Value(v) => match &v.value {
            Value::SingleQuotedString(t) => Some(t.clone()),
            _ => None,
        },
        _ => None,
    };
    let interval_type =
        |t: &datafusion::sql::sqlparser::ast::DataType| t.to_string().to_ascii_uppercase().starts_with("INTERVAL");
    let found = visit_expressions(statement, |expr| {
        let integral = match expr {
            SqlExpr::Interval(interval) => {
                interval.last_field.is_none()
                    && match (interval.value.as_ref(), &interval.leading_field) {
                        (SqlExpr::Value(v), Some(_)) => match &v.value {
                            Value::SingleQuotedString(t) => count(t.trim()),
                            Value::Number(n, _) => count(n),
                            _ => false,
                        },
                        (value, None) => string(value).is_some_and(|t| text(&t)),
                        _ => false,
                    }
            }
            SqlExpr::Cast { data_type, expr: inner, .. } if interval_type(data_type) => {
                string(inner).is_some_and(|t| text(&t))
            }
            SqlExpr::TypedString(typed) if interval_type(&typed.data_type) => {
                match &typed.value.value {
                    Value::SingleQuotedString(t) => text(t),
                    _ => false,
                }
            }
            _ => true,
        };
        match integral {
            true => ControlFlow::Continue(()),
            false => ControlFlow::Break(expr.to_string()),
        }
    });
    match found {
        ControlFlow::Break(interval) => plan_err!(
            "GQE does not support the interval {interval}: it accepts only a written integer \
             count of each unit, which DuckDB and DataFusion read alike (DataFusion reads \
             INTERVAL '1.5' MONTH as one month and 15 days, DuckDB as one month)"
        ),
        ControlFlow::Continue(()) => Ok(()),
    }
}

fn string_literal(e: &Expr) -> Option<&str> {
    match e {
        Expr::Literal(
            ScalarValue::Utf8(Some(s))
            | ScalarValue::Utf8View(Some(s))
            | ScalarValue::LargeUtf8(Some(s)),
            _,
        ) => Some(s),
        _ => None,
    }
}

/// `YYYY-M[M]-D[D]`, or `YYYY-MM-DD 00:00:00` (padded: DataFusion reads no unpadded date with a
/// time of day, nor a `T`, Codex review-gcf-f32 r1), a valid calendar date in the years 1000 to
/// 9999.
#[cfg(test)]
fn date_text(text: &str) -> bool {
    date_days(text).is_some()
}

/// The days since 1970-01-01 of a [`date_text`].
fn date_days(text: &str) -> Option<i64> {
    let (date, padded) = match text.strip_suffix(" 00:00:00") {
        Some(date) => (date, true),
        None => (text, false),
    };
    let parts: Vec<&str> = date.split('-').collect();
    let [y, m, d] = parts.as_slice() else {
        return None;
    };
    let number = |s: &str, lo: usize, hi: usize| {
        (lo..=hi).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
    };
    let low = if padded { 2 } else { 1 };
    if !number(y, 4, 4) || !number(m, low, 2) || !number(d, low, 2) {
        return None;
    }
    let (year, month, day): (i64, i64, i64) =
        (y.parse().ok()?, m.parse().ok()?, d.parse().ok()?);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if year < 1000 || !(1..=days).contains(&day) {
        return None;
    }
    // Howard Hinnant's days_from_civil.
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// (year, month, day) of the days since 1970-01-01 (Howard Hinnant's civil_from_days).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

/// `[+-]digits`.
fn integer_text(text: &str) -> bool {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// `[+-]digits[.digits]`: the numbers of significant integer digits (leading zeros dropped) and
/// fractional digits.
fn decimal_text(text: &str) -> Option<(usize, usize)> {
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (int, frac) = body.split_once('.').unwrap_or((body, ""));
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    if int.is_empty() || !digits(int) || !digits(frac) || (body.contains('.') && frac.is_empty()) {
        return None;
    }
    Some((int.trim_start_matches('0').len(), frac.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duckdb_integer_widths() {
        assert!(fits(2147483647, 32));
        assert!(!fits(2147483648, 32));
        assert!(fits(-2147483648, 32));
        assert!(date_text("1999-5-01"));
        assert!(date_text("2010-06-08 00:00:00"));
        assert!(!date_text("2010-06-08 12:00:00"));
        assert!(!date_text("2000-02-30"));
        // Codex review-gcf-f32 r1: DataFusion reads neither.
        assert!(!date_text("2000-1-2 00:00:00"));
        assert!(!date_text("2000-01-02T00:00:00"));
        assert_eq!(date_days("1970-01-01"), Some(0));
        assert_eq!(date_days("2000-03-01"), Some(11_017));
        assert_eq!(civil(11_017), (2000, 3, 1));
        assert_eq!(civil(-1), (1969, 12, 31));
        assert_eq!(date_days("9999-12-31"), Some(*DATE_DAYS.end()));
        assert!(integer_text("-12"));
        assert!(!integer_text(" 12 "));
        assert_eq!(decimal_text("0012.50"), Some((2, 2)));
        assert_eq!(decimal_text("1e3"), None);
    }
}
