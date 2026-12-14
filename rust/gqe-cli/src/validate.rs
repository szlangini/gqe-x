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

//! Rejection of plans that GQE would execute with different semantics.
//!
//! The `datafusion-substrait` producer drops some aggregate and window
//! modifiers without an error, and GQE lowers `ANY_VALUE` to `MIN`. A plan
//! with such a modifier would therefore run as a different query. This module
//! rejects those plans before they are serialized:
//!
//! - `ANY_VALUE` with an aggregate ordering. DuckDB returns the first non-NULL
//!   value in that order, which `MIN` does not compute.
//! - `ANY_VALUE` as a window function.
//! - Other aggregates with an ordering, except `MIN`, `MAX` and `COUNT`. GQE's
//!   consumer ignores the ordering, which changes for example a floating-point
//!   `SUM`.
//! - Window functions with DISTINCT or FILTER. The producer serializes them as
//!   plain window functions (`window_function.rs`, `invocation: 0`).
//! - Aggregate and window functions with `IGNORE NULLS`, which the producer
//!   drops.
//! - DISTINCT aggregates whose argument GQE can represent in another domain:
//!   a cast that can merge values or a computed DECIMAL anywhere in its
//!   derivation (`distinct::check_distinct_domain`). DataFusion's
//!   `single_distinct_to_groupby` would group on those values.
//! - Casts to DECIMAL that must round to the target scale or can overflow its
//!   precision, which GQE checks neither: a literal must be exact at the
//!   target scale, and a DOUBLE only qualifies as DataFusion's comparison
//!   coercion against an exactly represented value ([`comparison_casts`]).
//! - Grouping keys and `ANY_VALUE` arguments whose DECIMAL values GQE's
//!   FLOAT64 representation can change (`distinct::check_physical_domain`).
//!
//! The check runs three times: as the first analyzer rule on the plan as
//! written, where every cast is explicit; as the last analyzer rule, after
//! type coercion and before the optimizer folds casts of literals; and as the
//! last optimizer rule on the plan that is serialized.

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DFSchema, Result, plan_err};
use datafusion::logical_expr::ExprSchemable;
use datafusion::logical_expr::expr::{NullTreatment, WindowFunction};
use datafusion::logical_expr::{Expr, JoinType, LogicalPlan};
use datafusion::optimizer::analyzer::AnalyzerRule;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use std::collections::HashSet;

use datafusion::common::ScalarValue;
use datafusion::logical_expr::Operator;

use crate::distinct::{
    check_distinct_domain, check_physical_domain, is_decimal, needs_distinct,
};

/// The significant digits that FLOAT64 holds for every decimal: two different decimals of at most
/// 15 significant digits are two different FLOAT64 values, and each prints back as itself.
const FLOAT64_EXACT_DIGITS: i16 = 15;

/// Rejects a non-integer numeric literal of `sql` with more significant digits than FLOAT64 holds.
///
/// DataFusion reads such a literal as a DOUBLE before any plan exists (`0.25000000000000001` is
/// 0.25, `9007199254740993.0` is 9007199254740992), while DuckDB reads it as an exact DECIMAL. The
/// plan cannot show the difference, so every client that plans SQL for GQE must check its text:
/// `gqe_cli::client::execute` does. Integer literals are exact (BIGINT or UBIGINT) and pass.
pub fn check_sql_literals(sql: &str) -> Result<()> {
    use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
    use datafusion::sql::sqlparser::parser::Parser;
    // A text that does not parse fails in the planner with its own error.
    match Parser::parse_sql(&PostgreSqlDialect {}, sql) {
        Ok(statements) => check_statement_literals(&statements),
        Err(_) => Ok(()),
    }
}

/// [`check_sql_literals`] of parsed statements.
pub fn check_statement_literals(
    statements: &[datafusion::sql::sqlparser::ast::Statement],
) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, Value, visit_expressions};
    use std::ops::ControlFlow;
    let found = statements.iter().try_for_each(|statement| {
        visit_expressions(statement, |expr| {
            if let SqlExpr::Value(value) = expr {
                if let Value::Number(text, _) = &value.value {
                    let integer = text.parse::<i64>().is_ok() || text.parse::<u64>().is_ok();
                    let digits = significant_digits(text);
                    if !integer && digits.is_none_or(|n| n > FLOAT64_EXACT_DIGITS) {
                        return ControlFlow::Break(text.clone());
                    }
                }
            }
            ControlFlow::Continue(())
        })
    });
    match found {
        ControlFlow::Break(text) => plan_err!(
            "GQE does not support the numeric literal {text}: DataFusion reads it as a DOUBLE, \
             which does not hold more than {FLOAT64_EXACT_DIGITS} significant digits"
        ),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// The significant digits of a numeric text (digits, an optional point and an optional exponent),
/// or `None` for another text.
fn significant_digits(text: &str) -> Option<i16> {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let mantissa = unsigned.split(['e', 'E']).next()?;
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(digits.trim_start_matches('0').trim_end_matches('0').len() as i16)
}

/// Aggregates whose result does not depend on the order of their input, even in floating point.
const ORDER_INSENSITIVE: [&str; 3] = ["min", "max", "count"];

/// The plan that a check sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Before type coercion: every cast is written in the query.
    Written,
    /// After type coercion and before optimization: casts may be DataFusion's, and each
    /// comparison coercion is still next to its comparison.
    Coerced,
    /// The optimized plan that is serialized. The optimizer can move a comparison coercion away
    /// from its comparison (into the projection of a decorrelated subquery, for example), so its
    /// shape is accepted here: the [`Pass::Written`] check rejected every such cast written in the
    /// query, and the [`Pass::Coerced`] check every coercion outside an accepted comparison.
    Optimized,
}

/// Returns an error for the first expression of `plan` (including subqueries) that GQE would
/// execute with different semantics.
pub fn check_plan(plan: &LogicalPlan, pass: Pass) -> Result<()> {
    let allowed_casts = if pass == Pass::Coerced {
        comparison_casts(plan)
    } else {
        HashSet::new()
    };
    plan.apply_with_subqueries(|node| {
        // Aggregate arguments refer to the input schema.
        let inputs = node.inputs();
        let (schema, input): (&DFSchema, Option<&LogicalPlan>) = match inputs.as_slice() {
            [input] => (input.schema(), Some(*input)),
            _ => (node.schema(), None),
        };
        let context = Context {
            schema,
            input: if pass == Pass::Written { None } else { input },
            pass,
            allowed_casts: &allowed_casts,
        };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                check_expr(e, &context)?;
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        // Before type coercion an expression may not have a type yet, so values are traced only in
        // the coerced plan.
        if let (Pass::Coerced | Pass::Optimized, LogicalPlan::Aggregate(aggregate)) = (pass, node) {
            for key in &aggregate.group_expr {
                let keys = match key {
                    Expr::GroupingSet(set) => set.distinct_expr(),
                    key => vec![key],
                };
                for key in keys {
                    check_physical_domain(key, &aggregate.input, "a grouping key")?;
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

/// What [`check_expr`] knows about the plan node of an expression.
struct Context<'a> {
    /// The schema that the expression references.
    schema: &'a DFSchema,
    /// The single input of the node, in the coerced plans only.
    input: Option<&'a LogicalPlan>,
    pass: Pass,
    /// The DOUBLE-to-DECIMAL casts that [`comparison_casts`] accepts, in [`Pass::Coerced`].
    allowed_casts: &'a HashSet<*const Expr>,
}

fn check_expr(expr: &Expr, context: &Context) -> Result<()> {
    match expr {
        Expr::AggregateFunction(function) => {
            let name = function.func.name();
            if let Some(input) = context.input {
                if needs_distinct(function) {
                    if let Some(argument) = function.params.args.first() {
                        check_distinct_domain(argument, input)?;
                    }
                }
                if name == "any_value" {
                    for argument in &function.params.args {
                        check_physical_domain(argument, input, "ANY_VALUE")?;
                    }
                }
            }
            if name == "any_value" && !function.params.order_by.is_empty() {
                return plan_err!(
                    "GQE does not support ANY_VALUE with ORDER BY: it executes ANY_VALUE as MIN"
                );
            }
            if !function.params.order_by.is_empty() && !ORDER_INSENSITIVE.contains(&name) {
                return plan_err!(
                    "GQE does not support {name} with ORDER BY: GQE ignores the ordering of \
                     aggregate inputs"
                );
            }
            if function.params.null_treatment == Some(NullTreatment::IgnoreNulls) {
                return plan_err!("GQE does not support {name} with IGNORE NULLS");
            }
            Ok(())
        }
        Expr::WindowFunction(window) => check_window(window),
        Expr::Cast(cast) => check_decimal_cast(expr, &cast.expr, &cast.data_type, false, context),
        Expr::TryCast(cast) => check_decimal_cast(expr, &cast.expr, &cast.data_type, true, context),
        _ => Ok(()),
    }
}

/// Rejects a cast to DECIMAL that GQE executes differently from SQL. GQE's default decimal mode
/// casts to FLOAT64 without rounding to the scale (`CAST(0.1 AS DECIMAL(4, 0))` stays 0.1) and
/// without checking the precision (`TRY_CAST(10 AS DECIMAL(1, 0))` stays 10, not NULL), and cuDF
/// truncates when it lowers a fixed-point scale, while SQL rounds half away from zero. A cast is
/// accepted if it cannot round:
///
/// - a literal whose value has at most the target's fractional digits;
/// - an integer or DECIMAL type whose every value has at most the target's fractional digits;
/// - a DOUBLE only in the comparison shape of [`comparison_casts`].
///
/// A `TRY_CAST` must also keep every value within the target's precision, because SQL returns
/// NULL for the others. A plain `CAST` of such a value fails in SQL, so the query has no result
/// that GQE could contradict.
fn check_decimal_cast(
    cast: &Expr,
    inner: &Expr,
    to: &DataType,
    try_cast: bool,
    context: &Context,
) -> Result<()> {
    let (precision, scale) = match to {
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s)
        | DataType::Decimal256(p, s) => (*p as i16, *s as i16),
        _ => return Ok(()),
    };
    let integer_digits = precision - scale;
    let exact = if let Some(text) = literal_text(inner) {
        match text {
            None => true, // NULL
            Some(text) => match decimal_digits(&text) {
                // A value with more significant digits than FLOAT64 holds comes from a longer
                // literal that DataFusion already rounded (see `check_sql_literals`).
                Some((int, frac)) => {
                    frac <= scale.max(0)
                        && (!try_cast || int <= integer_digits)
                        && significant_digits(&text).is_some_and(|n| n <= FLOAT64_EXACT_DIGITS)
                }
                None => false,
            },
        }
    } else {
        // A type that cannot be derived here (for example an outer reference) is checked when
        // the coerced plan is validated.
        let Ok(from) = inner.get_type(context.schema) else {
            return Ok(());
        };
        match &from {
            DataType::Null => true,
            DataType::Float16 | DataType::Float32 | DataType::Float64 => match context.pass {
                Pass::Written => false,
                Pass::Coerced => context.allowed_casts.contains(&(cast as *const Expr)),
                Pass::Optimized => is_comparison_coercion(to),
            },
            DataType::Decimal32(p, s)
            | DataType::Decimal64(p, s)
            | DataType::Decimal128(p, s)
            | DataType::Decimal256(p, s) => {
                let (p, s) = (*p as i16, *s as i16);
                s <= scale && (!try_cast || p - s <= integer_digits)
            }
            t => match integer_type_digits(t) {
                Some(digits) => scale >= 0 && (!try_cast || digits <= integer_digits),
                None => false,
            },
        }
    };
    if exact {
        Ok(())
    } else {
        let from = inner
            .get_type(context.schema)
            .map(|t| t.to_string())
            .unwrap_or_else(|_| inner.to_string());
        plan_err!(
            "GQE does not support a cast from {from} to {to}: GQE neither rounds to the scale of \
             the DECIMAL nor checks its precision"
        )
    }
}

/// The decimal digits of the largest value of an integer type.
fn integer_type_digits(t: &DataType) -> Option<i16> {
    use DataType::*;
    Some(match t {
        Int8 | UInt8 => 3,
        Int16 | UInt16 => 5,
        Int32 | UInt32 => 10,
        Int64 => 19,
        UInt64 => 20,
        _ => return None,
    })
}

/// The exact decimal text of a literal (possibly negated or aliased): `Some(None)` for NULL,
/// `Some(Some(text))` for a value with an exact decimal text, and `None` for an expression that
/// is not such a literal. A floating-point value is written in its shortest round-trip form, the
/// decimal that SQL reads for it.
fn literal_text(expr: &Expr) -> Option<Option<String>> {
    match expr {
        Expr::Alias(alias) => literal_text(&alias.expr),
        Expr::Negative(inner) => literal_text(inner),
        Expr::Literal(value, _) => {
            if value.is_null() {
                return Some(None);
            }
            let text = match value {
                ScalarValue::Float16(Some(v)) if v.is_finite() => format!("{v}"),
                ScalarValue::Float32(Some(v)) if v.is_finite() => format!("{v}"),
                ScalarValue::Float64(Some(v)) if v.is_finite() => format!("{v}"),
                ScalarValue::Int8(Some(v)) => v.to_string(),
                ScalarValue::Int16(Some(v)) => v.to_string(),
                ScalarValue::Int32(Some(v)) => v.to_string(),
                ScalarValue::Int64(Some(v)) => v.to_string(),
                ScalarValue::UInt8(Some(v)) => v.to_string(),
                ScalarValue::UInt16(Some(v)) => v.to_string(),
                ScalarValue::UInt32(Some(v)) => v.to_string(),
                ScalarValue::UInt64(Some(v)) => v.to_string(),
                ScalarValue::Decimal128(Some(v), _, s) => scaled_text(*v, *s),
                ScalarValue::Utf8(Some(v))
                | ScalarValue::Utf8View(Some(v))
                | ScalarValue::LargeUtf8(Some(v)) => v.trim().to_string(),
                // Infinite and NaN values, and other types, have no exact decimal text.
                _ => String::new(),
            };
            Some(Some(text))
        }
        _ => None,
    }
}

/// The decimal text of the unscaled value `value` at `scale`.
fn scaled_text(value: i128, scale: i8) -> String {
    let digits = value.unsigned_abs().to_string();
    if scale <= 0 {
        return format!("{digits}{}", "0".repeat((-scale) as usize));
    }
    let scale = scale as usize;
    let digits = format!("{digits:0>width$}", width = scale + 1);
    let (int, frac) = digits.split_at(digits.len() - scale);
    format!("{int}.{frac}")
}

/// The significant integer and fractional digits of a plain decimal text (an optional sign,
/// digits and an optional point), or `None` for any other text.
fn decimal_digits(text: &str) -> Option<(i16, i16)> {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (int, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if (int.is_empty() && frac.is_empty())
        || !int.chars().chain(frac.chars()).all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let int = int.trim_start_matches('0');
    let frac = frac.trim_end_matches('0');
    Some((int.len() as i16, frac.len() as i16))
}

/// The scale of DataFusion's DOUBLE-to-DECIMAL comparison coercion.
const FLOAT_COMPARISON_SCALE: i8 = 15;

/// The precisions of DataFusion's DOUBLE-to-DECIMAL comparison coercion.
const FLOAT_COMPARISON_PRECISIONS: [u8; 2] = [30, 38];

/// Whether `to` is the target of DataFusion's DOUBLE-to-DECIMAL comparison coercion.
fn is_comparison_coercion(to: &DataType) -> bool {
    matches!(to, DataType::Decimal128(p, s)
        if *s == FLOAT_COMPARISON_SCALE && FLOAT_COMPARISON_PRECISIONS.contains(p))
}

/// The DOUBLE-to-DECIMAL casts in `plan` (including subqueries) that GQE executes as DuckDB does.
///
/// DataFusion compares a DECIMAL with a DOUBLE by casting the DOUBLE to DECIMAL(30 or 38, 15).
/// DuckDB compares both as DOUBLE (`CAST(sum(d) AS DOUBLE) > avg(d) * 1.2`), and so does GQE,
/// which holds DECIMAL as FLOAT64. The cast must be a direct operand of a comparison or
/// `BETWEEN`, or the output of a scalar subquery that is one, and one of these must hold:
///
/// - The other operand has the same FLOAT64 value in GQE as in SQL: a literal, a DOUBLE, or a
///   DECIMAL value that [`check_physical_domain`] accepts (a stored column of at most 15 digits).
/// - The DOUBLE is computed from an `AVG` (`avg(total) * 1.2`), whose DOUBLE value DuckDB itself
///   rounds. The other operand may then be a computed DECIMAL such as a `SUM`, which DuckDB
///   compares as a DOUBLE.
///
/// A DOUBLE from an exact value, such as `CAST(v AS DOUBLE) / 10` against `SUM(d)`, can equal
/// the exact DECIMAL while GQE's FLOAT64 sum differs from it, and is rejected.
fn comparison_casts(plan: &LogicalPlan) -> HashSet<*const Expr> {
    let mut allowed = HashSet::new();
    let _ = plan.apply_with_subqueries(|node| {
        let inputs = node.inputs();
        let (schema, input): (&DFSchema, Option<&LogicalPlan>) = match inputs.as_slice() {
            [input] => (input.schema(), Some(*input)),
            _ => (node.schema(), None),
        };
        // The plan whose output the expressions of `node` reference, to trace their columns. A
        // join's expressions reference its own output (left and right columns).
        let traced = match node {
            LogicalPlan::Join(_) => Some(node),
            _ => input,
        };
        let mut consider = |operand: &Expr, other: &Expr| {
            if let Some(cast) = accepted_cast(operand, other, schema, traced) {
                allowed.insert(cast as *const Expr);
            }
        };
        // The expressions of `node` itself, so that the accepted casts are found by address.
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                match e {
                    Expr::BinaryExpr(b)
                        if matches!(
                            b.op,
                            Operator::Eq
                                | Operator::NotEq
                                | Operator::Lt
                                | Operator::LtEq
                                | Operator::Gt
                                | Operator::GtEq
                                | Operator::IsDistinctFrom
                                | Operator::IsNotDistinctFrom
                        ) =>
                    {
                        consider(&b.left, &b.right);
                        consider(&b.right, &b.left);
                    }
                    Expr::Between(b) => {
                        consider(&b.low, &b.expr);
                        consider(&b.high, &b.expr);
                    }
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    });
    allowed
}

/// The comparison coercion of `operand` that [`comparison_casts`] accepts against `other`: the
/// operand itself, or the output of a scalar subquery operand.
fn accepted_cast<'a>(
    operand: &'a Expr,
    other: &Expr,
    schema: &DFSchema,
    traced: Option<&LogicalPlan>,
) -> Option<&'a Expr> {
    let operand = strip_alias(operand);
    let outer_schema = schema;
    let (cast, schema, plan): (&Expr, &DFSchema, Option<&LogicalPlan>) = match operand {
        Expr::Cast(_) => (operand, schema, traced),
        // DataFusion coerces a scalar subquery by casting its single output.
        Expr::ScalarSubquery(subquery) => match subquery.subquery.as_ref() {
            LogicalPlan::Projection(p) if p.expr.len() == 1 => {
                (strip_alias(&p.expr[0]), p.input.schema().as_ref(), Some(p.input.as_ref()))
            }
            _ => return None,
        },
        _ => return None,
    };
    let Expr::Cast(c) = cast else { return None };
    if !is_comparison_coercion(&c.data_type) {
        return None;
    }
    let Ok(from) = c.expr.get_type(schema) else { return None };
    if !matches!(from, DataType::Float16 | DataType::Float32 | DataType::Float64) {
        return None;
    }
    // DataFusion folds a constant before serialization, rounding it to the scale 15 of the
    // coercion (`0.25 + 1e-16` becomes 0.25), where GQE would compare the FLOAT64 value. A single
    // literal is checked as a literal cast instead.
    if is_constant(&c.expr) {
        return None;
    }
    let mut budget = MAX_AVG_TRACE;
    // The other operand references the schema of the comparison, not of a subquery operand.
    // DuckDB compares a DOUBLE operand with a DECIMAL one in DOUBLE, which GQE does exactly if the
    // DECIMAL is exact in FLOAT64. An `AVG` is accepted against any DECIMAL, whose FLOAT64 value
    // GQE computes (see experiment/design/KNOWN-GQE-LIMITS.md for the boundary cases).
    match duckdb_double(&c.expr, plan, &mut budget) {
        Some(true) => Some(cast),
        Some(false) => is_exact_operand(other, outer_schema, traced).then_some(cast),
        None => None,
    }
}

/// Whether `expr` has no column, subquery, aggregate or window input, so the optimizer can fold
/// it.
fn is_constant(expr: &Expr) -> bool {
    !expr
        .exists(|e| {
            Ok(matches!(
                e,
                Expr::Column(_)
                    | Expr::OuterReferenceColumn(..)
                    | Expr::ScalarSubquery(_)
                    | Expr::AggregateFunction(_)
                    | Expr::WindowFunction(_)
                    | Expr::ScalarVariable(..)
            ) || e.is_volatile())
        })
        .unwrap_or(true)
}

fn strip_alias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        _ => expr,
    }
}

/// The most plan columns that [`duckdb_double`] visits for one expression.
const MAX_AVG_TRACE: usize = 10_000;

/// Whether `expr` (over the output of `plan`) is a DOUBLE in DuckDB by construction and, if so,
/// whether an `AVG` produces it: `Some(true)` for an `AVG`, `Some(false)` for another DOUBLE,
/// `None` if DuckDB may type it otherwise.
///
/// A DOUBLE by construction is an `AVG` aggregate or window value (DuckDB computes `AVG` as
/// DOUBLE), a `MIN` or `MAX` of a DOUBLE, a stored floating-point column, a column or scalar
/// subquery that is one, a cast to a floating-point type, or arithmetic (`+ - * /`, negation) of
/// one with another or with a numeric literal. Anything else is not, even if it depends on one:
/// DuckDB types `CASE WHEN AVG(v) > 0 THEN 0.7 - 0.2 ELSE 0.6 END` as DECIMAL(3,1), where
/// DataFusion computes FLOAT64 0.49999999999999994. The type coercion of DataFusion turns
/// `v * 1.2` (a DECIMAL in DuckDB) into `CAST(v AS DOUBLE) * 1.2`, so a cast of a value that is
/// not a DOUBLE by construction does not make arithmetic with a literal a DOUBLE.
fn duckdb_double(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> Option<bool> {
    match expr {
        Expr::Alias(alias) => duckdb_double(&alias.expr, plan, budget),
        Expr::AggregateFunction(f) => match (f.func.name(), f.params.args.as_slice()) {
            ("avg", _) => Some(true),
            // DuckDB keeps the type of the argument of MIN and MAX.
            ("min" | "max", [arg]) => duckdb_double(arg, plan, budget),
            _ => None,
        },
        Expr::WindowFunction(f) => (f.fun.name() == "avg").then_some(true),
        Expr::Cast(c) if matches!(c.data_type, DataType::Float32 | DataType::Float64) => {
            Some(duckdb_double(&c.expr, plan, budget).unwrap_or(false))
        }
        Expr::Negative(inner) => duckdb_double(inner, plan, budget),
        Expr::BinaryExpr(b)
            if matches!(
                b.op,
                Operator::Plus | Operator::Minus | Operator::Multiply | Operator::Divide
            ) =>
        {
            let left = duckdb_double(&b.left, plan, budget);
            let right = duckdb_double(&b.right, plan, budget);
            let mut with_literal = |double: &Expr, literal: &Expr| {
                is_numeric_literal(literal) && !is_float_cast_of_other(double, plan, budget)
            };
            match (left, right) {
                (Some(l), Some(r)) => Some(l || r),
                (Some(l), None) if with_literal(&b.left, &b.right) => Some(l),
                (None, Some(r)) if with_literal(&b.right, &b.left) => Some(r),
                _ => None,
            }
        }
        Expr::ScalarSubquery(subquery) => column_double(&subquery.subquery, 0, budget),
        Expr::Column(column) => plan.and_then(|plan| {
            let index = plan.schema().index_of_column(column).ok()?;
            column_double(plan, index, budget)
        }),
        _ => None,
    }
}

/// Whether `expr` is a cast to a floating-point type of a value that is not a DOUBLE by
/// construction ([`duckdb_double`]), which the type coercion of DataFusion may have inserted.
fn is_float_cast_of_other(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> bool {
    match expr {
        Expr::Alias(alias) => is_float_cast_of_other(&alias.expr, plan, budget),
        Expr::Negative(inner) => is_float_cast_of_other(inner, plan, budget),
        Expr::Cast(c) if matches!(c.data_type, DataType::Float32 | DataType::Float64) => {
            duckdb_double(&c.expr, plan, budget).is_none()
        }
        _ => false,
    }
}

/// Whether `expr` is a non-NULL numeric literal, possibly negated or cast.
fn is_numeric_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Alias(alias) => is_numeric_literal(&alias.expr),
        Expr::Negative(inner) => is_numeric_literal(inner),
        Expr::Cast(c) => is_numeric_literal(&c.expr),
        Expr::Literal(value, _) => !value.is_null() && value.data_type().is_numeric(),
        _ => false,
    }
}

/// [`duckdb_double`] of output column `index` of `plan`. Plans whose output layout is not known
/// here, such as grouping sets, are `None`.
fn column_double(plan: &LogicalPlan, index: usize, budget: &mut usize) -> Option<bool> {
    use datafusion::logical_expr::Distinct;
    if *budget == 0 || index >= plan.schema().fields().len() {
        return None;
    }
    *budget -= 1;
    match plan {
        LogicalPlan::Projection(p) => duckdb_double(p.expr.get(index)?, Some(&p.input), budget),
        LogicalPlan::Aggregate(a) => {
            // Grouping sets add an internal grouping id after the keys.
            if a.group_expr.iter().any(|g| matches!(g, Expr::GroupingSet(_))) {
                return None;
            }
            let groups = a.group_expr.len();
            let expr = if index < groups {
                a.group_expr.get(index)?
            } else {
                a.aggr_expr.get(index - groups)?
            };
            duckdb_double(expr, Some(&a.input), budget)
        }
        LogicalPlan::Window(w) => {
            let inputs = w.input.schema().fields().len();
            if index < inputs {
                column_double(&w.input, index, budget)
            } else {
                duckdb_double(w.window_expr.get(index - inputs)?, Some(&w.input), budget)
            }
        }
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Repartition(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => {
            column_double(plan.inputs().first()?, index, budget)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                column_double(&j.right, index, budget)
            } else if index < left {
                column_double(&j.left, index, budget)
            } else if j.schema.fields().len() == left + j.right.schema().fields().len() {
                column_double(&j.right, index - left, budget)
            } else {
                None
            }
        }
        LogicalPlan::TableScan(scan) => matches!(
            scan.projected_schema.field(index).data_type(),
            DataType::Float32 | DataType::Float64
        )
        .then_some(false),
        _ => None,
    }
}

/// Whether `operand` has the same FLOAT64 value in GQE as in SQL. Widening DECIMAL casts, which
/// keep the value, are looked through.
fn is_exact_operand(operand: &Expr, schema: &DFSchema, traced: Option<&LogicalPlan>) -> bool {
    let mut operand = operand;
    loop {
        match operand {
            Expr::Alias(alias) => operand = &alias.expr,
            Expr::Cast(c) if is_decimal(&c.data_type) => match c.expr.get_type(schema) {
                Ok(from) if is_widening_decimal_cast(&from, &c.data_type) => operand = &c.expr,
                _ => break,
            },
            _ => break,
        }
    }
    if matches!(operand, Expr::Literal(..)) {
        return true;
    }
    match operand.get_type(schema) {
        Ok(DataType::Float16 | DataType::Float32 | DataType::Float64) => true,
        Ok(t) if is_decimal(&t) => {
            traced.is_some_and(|plan| check_physical_domain(operand, plan, "").is_ok())
        }
        _ => false,
    }
}

/// Whether a cast between DECIMAL types keeps every value.
fn is_widening_decimal_cast(from: &DataType, to: &DataType) -> bool {
    let digits = |t: &DataType| match t {
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s)
        | DataType::Decimal256(p, s) => Some((*p as i16, *s as i16)),
        _ => None,
    };
    match (digits(from), digits(to)) {
        (Some((p1, s1)), Some((p2, s2))) => s1 <= s2 && p1 - s1 <= p2 - s2,
        _ => false,
    }
}

fn check_window(window: &WindowFunction) -> Result<()> {
    let name = window.fun.name();
    if name == "any_value" {
        return plan_err!("GQE does not support ANY_VALUE as a window function");
    }
    if window.params.distinct {
        return plan_err!(
            "GQE does not support DISTINCT in window function {name}: the Substrait producer \
             drops it"
        );
    }
    if window.params.filter.is_some() {
        return plan_err!(
            "GQE does not support FILTER in window function {name}: the Substrait producer \
             drops it"
        );
    }
    if window.params.null_treatment == Some(NullTreatment::IgnoreNulls) {
        return plan_err!("GQE does not support {name} with IGNORE NULLS");
    }
    Ok(())
}

/// The rule form of [`check_plan`] for one [`Pass`].
#[derive(Debug)]
pub struct RejectUnsupportedModifiers {
    pass: Pass,
}

impl RejectUnsupportedModifiers {
    /// The check of the plan as written, for the start of the analyzer.
    pub fn written() -> Self {
        Self { pass: Pass::Written }
    }

    /// The check of the coerced plan, for the end of the analyzer.
    pub fn coerced() -> Self {
        Self { pass: Pass::Coerced }
    }

    /// The check of the optimized plan, for the end of the optimizer.
    pub fn optimized() -> Self {
        Self { pass: Pass::Optimized }
    }
}

impl AnalyzerRule for RejectUnsupportedModifiers {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        check_plan(&plan, self.pass)?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        match self.pass {
            Pass::Written => "gqe_reject_unsupported_modifiers_written",
            Pass::Coerced | Pass::Optimized => "gqe_reject_unsupported_modifiers",
        }
    }
}

impl OptimizerRule for RejectUnsupportedModifiers {
    fn name(&self) -> &str {
        "gqe_reject_unsupported_modifiers"
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        check_plan(&plan, self.pass)?;
        Ok(Transformed::no(plan))
    }
}
