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
//! result (`x > 1/10` arrives as `x > 0`). Where those semantics differ from DuckDB 1.5.6's, the
//! coerced plan (after type coercion, before the optimizer) is refused for every query, folded or
//! not, because GQE computes the same operators as DataFusion does:
//! - R1 a division of two integers (DuckDB divides in DOUBLE: `1/10` is 0.1, not 0);
//! - R2 `^` (DataFusion's BitwiseXor; DuckDB's power) and bit shifts;
//! - R3 a cast of a DOUBLE, REAL or DECIMAL with a scale to an integer type (DuckDB rounds,
//!   DataFusion and GQE truncate), except a literal with an integral value;
//! - R4 column-free integer `+ - *` that leaves the type DuckDB computes it in (an integer literal
//!   is an INTEGER if it fits, else a BIGINT; a cast to a narrower type narrows it): DuckDB raises
//!   an overflow error, DataFusion widens or wraps;
//! - R5 DATE ± an interval that is not a whole number of days (or months), and DATE − DATE:
//!   DataFusion's DATE result drops the time of day, DuckDB's is a TIMESTAMP or a day count;
//! - R6 a cast of a string literal to a DATE, timestamp or number outside a grammar that both
//!   engines read alike;
//! - R7 column-free `+ - *` with a fractional DOUBLE literal (the batch client reads `0.1` as a
//!   DOUBLE; DuckDB computes `0.1 + 0.2` in exact DECIMAL).
//!
//! Nothing is evaluated in DuckDB's place: a query with such an expression fails at planning.

use datafusion::arrow::datatypes::{DataType, IntervalUnit, TimeUnit};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, ScalarValue, plan_err};
use datafusion::logical_expr::{
    BinaryExpr, Cast, Expr, ExprSchemable, LogicalPlan, Operator, TryCast, Volatility,
};

/// Refuses the first expression of the coerced `plan` (subqueries included) that DataFusion folds
/// or GQE computes unlike DuckDB (rules R1 to R7 of the module documentation).
///
/// [`crate::validate::gqe_plan`] calls it for every statement that it plans, on the analyzed plan
/// before the optimizer. It is not an analyzer rule: a session that executes GQE's lowered plans
/// (gqe-cli's test server) analyzes plans with GQE's own integer arithmetic (the timestamp
/// lowering divides microseconds).
pub fn check(plan: &LogicalPlan) -> Result<()> {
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
                check_expr(e, &schema)?;
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    Ok(())
}

fn check_expr(e: &Expr, schema: &DFSchema) -> Result<()> {
    match e {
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
            // R4.
            if ty(e).is_some_and(|t| t.is_integer()) {
                if let Some((value, bits)) = duckdb_integer(e) {
                    if !fits(value, bits) {
                        return plan_err!(
                            "GQE does not support the constant integer arithmetic {e}: its value \
                             {value} overflows the {bits}-bit integer that DuckDB computes it in \
                             (an error in DuckDB), while DataFusion widens or wraps it"
                        );
                    }
                }
            }
            // R7.
            if ty(e).is_some_and(|t| t.is_floating())
                && is_constant(left)
                && is_constant(right)
                && (fractional_float_literal(left) || fractional_float_literal(right))
            {
                return plan_err!(
                    "GQE does not support the constant arithmetic {e} with a fractional DOUBLE \
                     literal: DuckDB computes it in exact DECIMAL, DataFusion folds it in DOUBLE"
                );
            }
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
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_cast(e: &Expr, inner: &Expr, to: &DataType, schema: &DFSchema) -> Result<()> {
    let from = inner.get_type(schema).ok();
    // R3.
    if to.is_integer() {
        let rounds = match &from {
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
        };
        if rounds {
            let from =
                from.map_or_else(|| "a value of unknown type".to_string(), |t| t.to_string());
            return plan_err!(
                "GQE does not support the cast {e} from {from} to {to}: DuckDB rounds to an \
                 integer, DataFusion and GQE truncate"
            );
        }
    }
    // R6.
    if let Some(text) = string_literal(inner) {
        let read_alike = match to {
            DataType::Date32 | DataType::Date64 => date_text(text),
            DataType::Timestamp(_, tz) => crate::timestamps::timestamp_text(text)
                .is_some_and(|t| t.offset.is_some() == tz.is_some()),
            t if t.is_integer() => integer_text(text),
            // NaN and the infinities read alike too (DuckDB 1.5.6 and DataFusion: NaN, nan, inf,
            // -inf, Infinity, -Infinity).
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                matches!(text, "NaN" | "nan" | "inf" | "-inf" | "Infinity" | "-Infinity")
                    || decimal_text(text).is_some_and(|(int, frac)| int + frac <= 15)
            }
            DataType::Decimal32(p, s)
            | DataType::Decimal64(p, s)
            | DataType::Decimal128(p, s)
            | DataType::Decimal256(p, s) => decimal_text(text).is_some_and(|(int, frac)| {
                *s >= 0 && frac <= *s as usize && int + (*s as usize) <= usize::from(*p)
            }),
            _ => true,
        };
        if !read_alike {
            return plan_err!(
                "GQE does not support the cast {e} of the string literal '{text}' to {to}: only \
                 the spellings that DuckDB and DataFusion read alike are accepted"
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
            | Expr::Placeholder(_) => true,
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

fn fractional_float_literal(e: &Expr) -> bool {
    float_literal(e).is_some_and(|v| !v.is_finite() || v.fract() != 0.0)
}

fn integral_float_literal(e: &Expr) -> bool {
    float_literal(e).is_some_and(|v| v.is_finite() && v.fract() == 0.0)
}

/// The value of a column-free integer expression of literals, casts and `+ - *`, with the width
/// in bits of the integer type DuckDB computes it in: an integer literal is an INTEGER (32) if it
/// fits, else a BIGINT (64) or a HUGEINT (128); a cast to a narrower integer type narrows it (a
/// cast to a wider one, which DataFusion's coercion also inserts, is not counted); an operation
/// takes the wider operand. None for anything else.
fn duckdb_integer(e: &Expr) -> Option<(i128, u32)> {
    match e {
        Expr::Alias(a) => duckdb_integer(&a.expr),
        Expr::Literal(value, _) => {
            let v: i128 = match value {
                ScalarValue::Int8(Some(v)) => i128::from(*v),
                ScalarValue::Int16(Some(v)) => i128::from(*v),
                ScalarValue::Int32(Some(v)) => i128::from(*v),
                ScalarValue::Int64(Some(v)) => i128::from(*v),
                ScalarValue::UInt8(Some(v)) => i128::from(*v),
                ScalarValue::UInt16(Some(v)) => i128::from(*v),
                ScalarValue::UInt32(Some(v)) => i128::from(*v),
                ScalarValue::UInt64(Some(v)) => i128::from(*v),
                _ => return None,
            };
            let bits = if fits(v, 32) {
                32
            } else if fits(v, 64) {
                64
            } else {
                128
            };
            Some((v, bits))
        }
        Expr::Cast(Cast { expr, data_type }) | Expr::TryCast(TryCast { expr, data_type }) => {
            let (v, bits) = duckdb_integer(expr)?;
            let width = match data_type {
                DataType::Int8 => 8,
                DataType::Int16 => 16,
                DataType::Int32 => 32,
                DataType::Int64 => 64,
                _ => return None,
            };
            Some((v, bits.min(width)))
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            let (l, lb) = duckdb_integer(left)?;
            let (r, rb) = duckdb_integer(right)?;
            let v = match op {
                Operator::Plus => l.checked_add(r)?,
                Operator::Minus => l.checked_sub(r)?,
                Operator::Multiply => l.checked_mul(r)?,
                _ => return None,
            };
            Some((v, lb.max(rb)))
        }
        _ => None,
    }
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

/// `YYYY-M[M]-D[D]`, optionally followed by ` 00:00:00` or `T00:00:00`, a valid calendar date in
/// the years 1000 to 9999.
fn date_text(text: &str) -> bool {
    let date = text
        .strip_suffix(" 00:00:00")
        .or_else(|| text.strip_suffix("T00:00:00"))
        .unwrap_or(text);
    let parts: Vec<&str> = date.split('-').collect();
    let [y, m, d] = parts.as_slice() else {
        return false;
    };
    let number = |s: &str, lo: usize, hi: usize| {
        (lo..=hi).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
    };
    if !number(y, 4, 4) || !number(m, 1, 2) || !number(d, 1, 2) {
        return false;
    }
    let (year, month, day): (u32, u32, u32) =
        (y.parse().unwrap(), m.parse().unwrap(), d.parse().unwrap());
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    year >= 1000 && (1..=days).contains(&day)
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
        assert!(integer_text("-12"));
        assert!(!integer_text(" 12 "));
        assert_eq!(decimal_text("0012.50"), Some((2, 2)));
        assert_eq!(decimal_text("1e3"), None);
    }
}
