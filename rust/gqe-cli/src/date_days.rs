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

//! F33 (experiment/design/F33-Q87-DATE-DAYS.md): DATE ± INTEGER days (Prod-DS query_87,
//! `d3.d_date > d1.d_date + 5`).
//!
//! DuckDB 1.5.6 adds an INTEGER, SMALLINT or TINYINT number of days to a DATE with a DATE result;
//! it has no DATE + BIGINT and fails with "Date out of range" beyond the days ±2147483646.
//! DataFusion coerces the count n to `CAST(CAST(n * 86400 AS Duration(s)) AS Interval)` and its
//! optimizer folds that to an interval literal of n * 86400 * 10^9 nanoseconds, which GQE's
//! Substrait parser cannot read (literal type 36), and whose seconds the Substrait producer
//! narrows to 32 bits.
//!
//! - **Admitted** (G-CF's coerced-plan check, `folding`): a DATE operand that is not a constant ±
//!   the coercion of a constant INTEGER count (the reviewed grammar of constants: no BIGINT),
//!   |n| <= [`MAX_DAYS`] (n days in nanoseconds fit 64 bits). Every other DATE ± interval over a
//!   column is refused there: an INTERVAL (DuckDB's result is a TIMESTAMP), a count from a column.
//!   Plans with timestamp columns admit the same form (`timestamps`).
//! - **Lowered** ([`lower_date_days`], after the optimizer): DATE ± the folded interval literal of
//!   whole days becomes [`ADD_DAYS`]`(d, ±n)`, which GQE evaluates with DuckDB's range check
//!   (eval.cpp `date_add_days`: `cudf::minmax`, then `cudf::binary_operation` with a duration_D
//!   scalar). No interval reaches GQE: one that cannot be lowered is refused.
//!
//! The DATE + INTEGER operator keeps DuckDB's meaning (type, value, NULLs, range error); only its
//! implementation is GQE's own, as for F16's DECIMAL keys.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{Array, Date32Array, Date32Builder};
use datafusion::arrow::datatypes::{DataType, IntervalUnit, TimeUnit};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    BinaryExpr, Cast, ColumnarValue, Expr, ExprSchemable, LogicalPlan, Operator,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility, lit,
};

/// `gqe_date_add_days(d, n)`: the DATE d + n days (DuckDB's DATE + INTEGER); fails with "Date out
/// of range" if d or the result is outside DuckDB's finite range ([`LAST_DAY`]).
pub const ADD_DAYS: &str = "gqe_date_add_days";

/// The largest |n| of DATE ± n over a column: DataFusion's interval of n days holds n * 86400 *
/// 10^9 nanoseconds in 64 bits.
pub const MAX_DAYS: i64 = 106_751;

/// The days since 1970-01-01 of DuckDB's last finite DATE (5881580-07-10); its first is
/// -LAST_DAY (5877642-06-25 BC), and ±(LAST_DAY + 1) are its infinities.
pub const LAST_DAY: i64 = 2_147_483_646;

const NANOS_PER_DAY: i64 = 86_400_000_000_000;

/// The count x of DataFusion's DATE + INTEGER coercion `CAST(CAST(x * 86400 AS Duration(s)) AS
/// Interval(MonthDayNano))`.
pub fn integer_days(e: &Expr) -> Option<&Expr> {
    let Expr::Cast(Cast { expr: seconds, data_type: DataType::Interval(IntervalUnit::MonthDayNano) }) =
        strip_alias(e)
    else {
        return None;
    };
    let Expr::Cast(Cast { expr: product, data_type: DataType::Duration(TimeUnit::Second) }) =
        strip_alias(seconds)
    else {
        return None;
    };
    match strip_alias(product) {
        Expr::BinaryExpr(BinaryExpr { left, op: Operator::Multiply, right })
            if matches!(
                strip_alias(right),
                Expr::Literal(ScalarValue::Int64(Some(86_400)), _)
            ) =>
        {
            Some(left)
        }
        _ => None,
    }
}

/// The DATE operand d of DataFusion's DATE ± INTEGER coercion (`d + days`, `days + d`, `d - days`)
/// with a day count without columns, or None. (The caller checks that d is a DATE.) A constant
/// shift maps distinct DATEs to distinct DATEs, or fails (out of range): it merges no values.
pub fn constant_shift_operand(e: &Expr) -> Option<&Expr> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = strip_alias(e) else {
        return None;
    };
    let constant = |x: &Expr| {
        integer_days(x).is_some_and(|count| {
            !count
                .exists(|n| Ok(matches!(n, Expr::Column(_) | Expr::OuterReferenceColumn(..))))
                .unwrap_or(true)
        })
    };
    match op {
        Operator::Plus if constant(right) => Some(left),
        Operator::Plus if constant(left) => Some(right),
        Operator::Minus if constant(right) => Some(left),
        _ => None,
    }
}

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(a) => strip_alias(&a.expr),
        e => e,
    }
}

/// F33 r1 (Codex review-f33-r1): whether a statement writes a cast to a 64-bit (or wider) integer
/// type of an expression without columns. DataFusion's coercion casts every day count to BIGINT
/// (Int64), so the coerced plan of `d + 5::INTEGER` equals that of `d + 5::INTEGER::BIGINT`, which
/// DuckDB rejects (no DATE + BIGINT). With such a cast in the statement, a day count with a cast to
/// Int64 is refused (G-CF, `folding`). Absent (a plan not from [`crate::validate::plan_statement`]),
/// it counts as written.
#[derive(Clone, Copy, Debug)]
pub struct WrittenCounts {
    /// The statement casts a column-free expression to a 64-bit or wider integer.
    pub wide_integer_cast: bool,
}

impl Default for WrittenCounts {
    fn default() -> Self {
        WrittenCounts { wide_integer_cast: true }
    }
}

impl WrittenCounts {
    /// The casts of `statement`.
    pub fn of(statement: &datafusion::sql::sqlparser::ast::Statement) -> WrittenCounts {
        use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, visit_expressions};
        use std::ops::ControlFlow;
        let found = visit_expressions(statement, |expr| match expr {
            SqlExpr::Cast { data_type, expr, .. }
                if wide_integer_type(&data_type.to_string()) && !has_column(expr) =>
            {
                ControlFlow::Break(())
            }
            _ => ControlFlow::Continue(()),
        });
        WrittenCounts { wide_integer_cast: found.is_break() }
    }
}

/// Whether the written type `name` is a 64-bit or wider integer type (DuckDB's BIGINT, INT8,
/// INT64, LONG, HUGEINT, their unsigned forms and DataFusion's spellings).
fn wide_integer_type(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let base = name.split(['(', ' ']).next().unwrap_or("");
    matches!(
        base,
        "BIGINT"
            | "INT8"
            | "INT64"
            | "INT128"
            | "INT256"
            | "LONG"
            | "HUGEINT"
            | "UHUGEINT"
            | "UBIGINT"
            | "UINT64"
            | "UINT128"
            | "UINT256"
            | "SIGNED"
            | "UNSIGNED"
    )
}

/// Whether the written expression `e` names a column (or anything else that is not a literal).
fn has_column(e: &datafusion::sql::sqlparser::ast::Expr) -> bool {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, visit_expressions};
    use std::ops::ControlFlow;
    visit_expressions(e, |x| match x {
        SqlExpr::Identifier(_)
        | SqlExpr::CompoundIdentifier(_)
        | SqlExpr::Subquery(_)
        | SqlExpr::Exists { .. }
        | SqlExpr::InSubquery { .. } => ControlFlow::Break(()),
        _ => ControlFlow::Continue(()),
    })
    .is_break()
}

/// Whether the day count `count` of DataFusion's coercion holds a cast to Int64, which may be a
/// written BIGINT cast or DataFusion's own widening ([`WrittenCounts`]).
pub fn count_has_int64_cast(count: &Expr) -> bool {
    count
        .exists(|x| Ok(matches!(x, Expr::Cast(Cast { data_type: DataType::Int64, .. }))))
        .unwrap_or(true)
}

/// Rejects a statement that calls [`ADD_DAYS`]: only the lowering may (its count is checked there).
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
            match name.ends_with(ADD_DAYS) {
                true => ControlFlow::Break(()),
                false => ControlFlow::Continue(()),
            }
        }
        _ => ControlFlow::Continue(()),
    });
    match found {
        ControlFlow::Break(()) => plan_err!("GQE plans {ADD_DAYS} only for DATE ± INTEGER"),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// Lowers every DATE ± interval of the optimized `plan` (subqueries included) to
/// [`ADD_DAYS`]`(d, ±n)`; refuses one whose interval is not a literal of whole days (G-CF's
/// coerced-plan check admits only DataFusion's coercion of a constant INTEGER count, which the
/// optimizer folds to such a literal) or whose count exceeds [`MAX_DAYS`].
pub fn lower_date_days(plan: LogicalPlan) -> Result<LogicalPlan> {
    plan.transform_up_with_subqueries(|node| {
        let schema = input_schema(&node);
        let preserver = NamePreserver::new(&node);
        node.map_expressions(|e| {
            let saved = preserver.save(&e);
            Ok(e.transform_up(|x| lower_expr(x, &schema))?
                .update_data(|e| saved.restore(e)))
        })
    })
    .map(|t| t.data)
}

/// The schema that the expressions of `node` refer to: its inputs' (merged), or its own for a
/// leaf.
fn input_schema(node: &LogicalPlan) -> DFSchema {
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

fn lower_expr(e: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = &e else {
        return Ok(Transformed::no(e));
    };
    let ty = |x: &Expr| x.get_type(schema).ok();
    let date = |x: &Expr| matches!(ty(x), Some(DataType::Date32 | DataType::Date64));
    let interval = |x: &Expr| matches!(ty(x), Some(DataType::Interval(_) | DataType::Duration(_)));
    let (day, shift, sign) = match op {
        Operator::Plus if date(left) && interval(right) => (left, right, 1),
        Operator::Plus if interval(left) && date(right) => (right, left, 1),
        Operator::Minus if date(left) && interval(right) => (left, right, -1),
        _ => return Ok(Transformed::no(e)),
    };
    let days = match strip_alias(shift) {
        Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(i)), _)
            if i.months == 0 && i.days == 0 && i.nanoseconds % NANOS_PER_DAY == 0 =>
        {
            i.nanoseconds / NANOS_PER_DAY
        }
        _ => {
            return plan_err!(
                "GQE does not support DATE ± {shift} ({e}): only a constant INTEGER number of \
                 days reaches GQE ({ADD_DAYS})"
            );
        }
    };
    if days.abs() > MAX_DAYS || !matches!(ty(day), Some(DataType::Date32)) {
        return plan_err!(
            "GQE does not support DATE ± {shift} ({e}): GQE adds at most {MAX_DAYS} days to a DATE"
        );
    }
    Ok(Transformed::yes(Expr::ScalarFunction(ScalarFunction::new_udf(
        Arc::new(date_add_days_udf()),
        vec![day.as_ref().clone(), lit(sign * days)],
    ))))
}

/// [`ADD_DAYS`] (DataFusion evaluation for gqe-cli's test server and tests, with GQE's semantics).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DateAddDaysFunction {
    signature: Signature,
}

impl ScalarUDFImpl for DateAddDaysFunction {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        ADD_DAYS
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Date32)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [date, count] = args.args.as_slice() else {
            return exec_err!("{ADD_DAYS} takes a DATE and a day count");
        };
        let days = match count {
            ColumnarValue::Scalar(ScalarValue::Int64(Some(n))) => *n,
            ColumnarValue::Scalar(ScalarValue::Int32(Some(n))) => i64::from(*n),
            _ => return exec_err!("{ADD_DAYS} takes a literal day count"),
        };
        if days.abs() > MAX_DAYS {
            return exec_err!("{ADD_DAYS}: the day count {days} exceeds {MAX_DAYS}");
        }
        let array = date.to_array(args.number_rows)?;
        let Some(dates) = array.as_any().downcast_ref::<Date32Array>() else {
            return exec_err!("{ADD_DAYS} takes a DATE, not {}", array.data_type());
        };
        let mut out = Date32Builder::with_capacity(dates.len());
        for value in dates.iter() {
            match value {
                None => out.append_null(),
                Some(d) => {
                    let shifted = i64::from(d) + days;
                    if i64::from(d).abs() > LAST_DAY || shifted.abs() > LAST_DAY {
                        return exec_err!(
                            "Date out of range: {ADD_DAYS} of the day {d} and {days} days"
                        );
                    }
                    out.append_value(shifted as i32);
                }
            }
        }
        Ok(ColumnarValue::Array(Arc::new(out.finish())))
    }
}

/// The function, for `functions::register_gqe_functions` and the lowering.
pub fn date_add_days_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(DateAddDaysFunction {
        signature: Signature::any(2, Volatility::Immutable),
    })
}
