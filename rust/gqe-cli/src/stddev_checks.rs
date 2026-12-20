// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F43c (experiment/design/F43-HARD-SINGLES.md, Prod-DS query_5): where a STDDEV result may go.
//!
//! GQE's two-pass STDDEV differs from DuckDB's Welford update in the last bits, and DuckDB's own
//! STDDEV_SAMP depends on its thread count (query_5's data: up to 2.85e-14 relative between 1, 8
//! and 32 threads, and between DuckDB and a two-pass evaluation). A result compared at rel 1e-6
//! is unaffected, but a comparison, a sort, a grouping or a join over the value can decide
//! differently. The final plan is checked against an allowlist ([`check`]) and the admitted
//! decisions get run-time checks ([`lower`]):
//!
//! - A *derived value* is a STDDEV result, `CAST(d AS DOUBLE)`, `d / x` of a derived value d and a
//!   value x that reads none, or a CASE whose operand and conditions read none and whose results
//!   are derived values or read none (query_5's `CASE mean WHEN 0 THEN NULL ELSE
//!   CAST(stdev AS DOUBLE) / CAST(mean AS DOUBLE) END`). Projections may compute them; every other
//!   computation that reads one is refused (a sum or difference could cancel the last bits).
//! - A filter may compare a derived value with a finite non-zero literal c (`<`, `<=`, `>`, `>=`, in
//!   a conjunction): the value is wrapped in `gqe_margin_check(d, c, MARGIN)`, which fails the
//!   query (no result) where |d - c| <= MARGIN * |c| or d is NaN. Equality, a zero literal and a
//!   disjunction are refused.
//! - A sort may order by a derived value after a non-empty leading run of exact keys (integer,
//!   DATE, TIMESTAMP, VARCHAR or BOOLEAN columns that read none): a window counts the rows that
//!   share the run, and `gqe_tie_check` fails the query if any count exceeds 1. Then the run alone
//!   orders the rows, and the derived key never decides.
//! - Only a STDDEV of an INTEGER column (Int8/16/32), the argument of the measurement below, makes
//!   derived values. Any other STDDEV (F19a's log returns) stays an output: bare columns of it may
//!   pass projections, joins, aliases, limits and sorts on other keys, nothing may read it.
//! - Joins may pass derived values through (inner joins; semi and anti joins on their left side)
//!   but not compare them; aliases and limits pass them through. Aggregates, windows, DISTINCT,
//!   unions and every other node over a derived value are refused, as STDDEV in a subquery is
//!   (`guard::stddev_in_subquery`).
//!
//! MARGIN = 1e-9: 3.5e4 times the largest relative difference measured on query_5's 6.12 million
//! groups (2.85e-14, DuckDB at 1, 8 and 32 threads and a two-pass DOUBLE evaluation; the derived
//! value's few extra roundings add a few 1e-16). query_5's closest group to its literal 1 has
//! |cov - 1| = 4.4e-6, far outside the margin.

use std::any::Any;
use std::collections::HashSet;
use std::sync::Arc;

use datafusion::arrow::array::{Array, Float64Array, Int64Array};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Column, Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::expr::{ScalarFunction, WindowFunction};
use datafusion::logical_expr::{
    BinaryExpr, ColumnarValue, Expr, ExprFunctionExt, ExprSchemable, Filter, JoinType, LogicalPlan,
    Operator, Projection, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
    Window, WindowFunctionDefinition, lit,
};

/// The comparison margin's run-time check (GQE: `margin_check`).
pub const MARGIN_CHECK: &str = "gqe_margin_check";
/// The sort's run-time check (GQE: `tie_check`).
pub const TIE_CHECK: &str = "gqe_tie_check";
/// The relative comparison margin (module documentation).
pub const MARGIN: f64 = 1e-9;

/// The name of the tie count column below a checked sort.
const TIES: &str = "__gqe_f43_ties";

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        e => e,
    }
}

fn is_stddev_aggregate(e: &Expr) -> bool {
    matches!(strip_alias(e), Expr::AggregateFunction(f)
        if matches!(f.func.name(), "stddev" | "stddev_samp" | "stddev_pop"))
}

/// The derived columns of a node's inputs, by qualified column.
type Derived = HashSet<Column>;

fn reads(e: &Expr, derived: &Derived) -> bool {
    e.column_refs().iter().any(|c| derived.contains(c))
}

/// Whether `e` is a derived value (module documentation) over inputs whose derived columns are
/// `derived`.
fn derived_form(e: &Expr, derived: &Derived) -> bool {
    match strip_alias(e) {
        Expr::Column(c) => derived.contains(c),
        Expr::Cast(cast) => {
            cast.data_type == DataType::Float64 && derived_form(&cast.expr, derived)
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        }) => derived_form(left, derived) && !reads(right, derived),
        Expr::Case(case) => {
            let tested = case.expr.iter().map(AsRef::as_ref);
            let whens = case.when_then_expr.iter().map(|(w, _)| w.as_ref());
            if tested.chain(whens).any(|e| reads(e, derived)) {
                return false;
            }
            let results: Vec<&Expr> = case
                .when_then_expr
                .iter()
                .map(|(_, t)| t.as_ref())
                .chain(case.else_expr.as_deref())
                .collect();
            results.iter().any(|r| reads(r, derived))
                && results
                    .iter()
                    .all(|r| !reads(r, derived) || derived_form(r, derived))
        }
        _ => false,
    }
}

/// A finite non-zero numeric literal as DOUBLE (an integer exactly).
fn comparison_literal(e: &Expr) -> Option<f64> {
    let value = match strip_alias(e) {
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

fn margin_check(value: Expr, c: f64) -> Expr {
    Expr::ScalarFunction(ScalarFunction::new_udf(
        Arc::new(margin_check_udf()),
        vec![value, lit(c), lit(MARGIN)],
    ))
}

/// The filter predicate `e` with each comparison of a derived value checked, or why not.
fn checked_predicate(e: &Expr, derived: &Derived) -> std::result::Result<Expr, String> {
    if !reads(e, derived) {
        return Ok(e.clone());
    }
    match e {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::And,
            right,
        }) => Ok(checked_predicate(left, derived)?.and(checked_predicate(right, derived)?)),
        Expr::BinaryExpr(BinaryExpr { left, op, right })
            if matches!(
                op,
                Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) =>
        {
            let (left, right) = (left.as_ref(), right.as_ref());
            if derived_form(left, derived)
                && let Some(c) = comparison_literal(right)
            {
                return Ok(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(margin_check(left.clone(), c)),
                    *op,
                    Box::new(right.clone()),
                )));
            }
            if derived_form(right, derived)
                && let Some(c) = comparison_literal(left)
            {
                return Ok(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(left.clone()),
                    *op,
                    Box::new(margin_check(right.clone(), c)),
                )));
            }
            Err(format!(
                "the comparison {e}, not of a STDDEV-derived value with a non-zero literal"
            ))
        }
        e => Err(format!("the predicate {e}, which reads a STDDEV result")),
    }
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

/// What an output column holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// No STDDEV-derived value.
    Exact,
    /// A derived value of a STDDEV of an INTEGER column: comparisons and sort keys get checks.
    Checked,
    /// A STDDEV of another argument (F19a's log returns), or a bare column of one: only an
    /// output, which a join may pass on (the margin is measured for INTEGER arguments only).
    Plain,
}

/// The columns of `plan`'s output of `kind`, by qualified column.
fn output_set(plan: &LogicalPlan, kinds: &[Kind], kind: Kind) -> Derived {
    kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| **k == kind)
        .map(|(i, _)| Column::from(plan.schema().qualified_field(i)))
        .collect()
}

/// Whether the STDDEV aggregate `e` over `input` has an INTEGER column argument (Int8/16/32,
/// through DataFusion's DOUBLE coercion), the argument of the margin measurement.
fn integer_argument(e: &Expr, input: &LogicalPlan) -> bool {
    let Expr::AggregateFunction(f) = strip_alias(e) else {
        return false;
    };
    let [argument] = f.params.args.as_slice() else {
        return false;
    };
    let mut argument = argument;
    while let Expr::Cast(cast) = argument
        && cast.data_type == DataType::Float64
    {
        argument = &cast.expr;
    }
    matches!(argument, Expr::Column(_))
        && matches!(
            argument.get_type(input.schema()),
            Ok(DataType::Int8 | DataType::Int16 | DataType::Int32)
        )
}

/// The lowering of one node: its plan if a check was added at or below it (None: unchanged), and
/// what each of its output columns holds.
type Lowered = (Option<LogicalPlan>, Vec<Kind>);

/// `plan` with its admitted uses of STDDEV results checked at run time, and what each of its
/// output columns holds; `Err(String)`: why a use is refused.
fn lower_node(plan: &LogicalPlan) -> Result<std::result::Result<Lowered, String>> {
    let mut changed = false;
    let mut inputs = vec![];
    let mut input_kinds = vec![];
    for input in plan.inputs() {
        match lower_node(input)? {
            Ok((new, kinds)) => {
                changed |= new.is_some();
                input_kinds.push(kinds);
                inputs.push(new.unwrap_or_else(|| input.clone()));
            }
            Err(why) => return Ok(Err(why)),
        }
    }
    let width = plan.schema().fields().len();
    let carried_of = |kind: Kind| -> Derived {
        inputs
            .iter()
            .zip(&input_kinds)
            .flat_map(|(input, kinds)| output_set(input, kinds, kind))
            .collect()
    };
    let checked = carried_of(Kind::Checked);
    let plain = carried_of(Kind::Plain);
    let carried: Derived = checked.union(&plain).cloned().collect();
    let rebuilt = |inputs: Vec<LogicalPlan>| -> Result<Option<LogicalPlan>> {
        Ok(match changed {
            true => Some(plan.with_new_exprs(plan.expressions(), inputs)?),
            false => None,
        })
    };
    if carried.is_empty() {
        // No derived value reaches the node: only a STDDEV aggregate makes one.
        let kinds = match plan {
            LogicalPlan::Aggregate(a) => {
                let keys = a.group_expr.len();
                (0..width)
                    .map(
                        |i| match i >= keys && is_stddev_aggregate(&a.aggr_expr[i - keys]) {
                            false => Kind::Exact,
                            true if integer_argument(&a.aggr_expr[i - keys], &a.input) => {
                                Kind::Checked
                            }
                            true => Kind::Plain,
                        },
                    )
                    .collect()
            }
            _ => vec![Kind::Exact; width],
        };
        return Ok(Ok((rebuilt(inputs)?, kinds)));
    }
    let refuse = |why: String| Ok(Err(why));
    let plain_use = |e: &Expr| {
        format!("{e}, which reads a STDDEV result of a non-INTEGER argument (only an output)")
    };
    match plan {
        LogicalPlan::Projection(p) => {
            let mut kinds = vec![];
            for e in &p.expr {
                if reads(e, &plain) {
                    match strip_alias(e) {
                        Expr::Column(c) if plain.contains(c) => kinds.push(Kind::Plain),
                        _ => return refuse(plain_use(e)),
                    }
                } else if !reads(e, &checked) {
                    kinds.push(Kind::Exact);
                } else if derived_form(e, &checked) {
                    kinds.push(Kind::Checked);
                } else {
                    return refuse(format!("{e}, which computes with a STDDEV result"));
                }
            }
            Ok(Ok((rebuilt(inputs)?, kinds)))
        }
        LogicalPlan::Filter(f) => {
            if reads(&f.predicate, &plain) {
                return refuse(plain_use(&f.predicate));
            }
            let predicate = match checked_predicate(&f.predicate, &checked) {
                Ok(p) => p,
                Err(why) => return refuse(why),
            };
            let input = inputs.pop().expect("a filter has an input");
            let kinds = input_kinds.pop().expect("a filter has an input");
            let new = Filter::try_new(predicate, Arc::new(input))?;
            Ok(Ok((Some(LogicalPlan::Filter(new)), kinds)))
        }
        LogicalPlan::Sort(sort) => {
            let input = inputs.pop().expect("a sort has an input");
            let kinds = input_kinds.pop().expect("a sort has an input");
            if let Some(key) = sort.expr.iter().find(|k| reads(&k.expr, &plain)) {
                return refuse(plain_use(&key.expr));
            }
            let Some(first) = sort.expr.iter().position(|k| reads(&k.expr, &checked)) else {
                return Ok(Ok((rebuilt(vec![input])?, kinds)));
            };
            for key in &sort.expr[first..] {
                if reads(&key.expr, &checked) && !derived_form(&key.expr, &checked) {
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
            let tie_checked = tie_checked(input, run)?;
            let new = datafusion::logical_expr::logical_plan::Sort {
                expr: sort.expr.clone(),
                input: Arc::new(tie_checked),
                fetch: sort.fetch,
            };
            Ok(Ok((Some(LogicalPlan::Sort(new)), kinds)))
        }
        LogicalPlan::Join(j) => {
            if plan.expressions().iter().any(|e| reads(e, &carried)) {
                return refuse(format!(
                    "the condition of the {} join, which reads a STDDEV result",
                    j.join_type
                ));
            }
            let kinds = match j.join_type {
                JoinType::Inner
                    if j.schema.fields().len()
                        == j.left.schema().fields().len() + j.right.schema().fields().len() =>
                {
                    input_kinds.concat()
                }
                JoinType::LeftSemi | JoinType::LeftAnti => input_kinds[0].clone(),
                _ => return refuse(format!("a {} join over a STDDEV result", j.join_type)),
            };
            Ok(Ok((rebuilt(inputs)?, kinds)))
        }
        LogicalPlan::SubqueryAlias(_) | LogicalPlan::Limit(_) => {
            let kinds = input_kinds.pop().expect("one input");
            Ok(Ok((rebuilt(inputs)?, kinds)))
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
        plan => Ok(lower_node(plan)?.err()),
    }
}

/// The final `plan` with the run-time checks of its STDDEV-derived comparisons and sort keys
/// (module documentation); a refused use fails.
pub fn lower(plan: LogicalPlan) -> Result<LogicalPlan> {
    if matches!(plan, LogicalPlan::Explain(_) | LogicalPlan::Analyze(_)) {
        return Ok(plan);
    }
    match lower_node(&plan)? {
        Ok((lowered, _)) => Ok(lowered.unwrap_or(plan)),
        Err(why) => plan_err!("GQE does not support this use of a STDDEV result: {why}"),
    }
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

/// [`MARGIN_CHECK`]`(x, c, m)`: x, if no non-NULL x is NaN or within m * |c| of c.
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
        let [value, c, m] = args.args.as_slice() else {
            return exec_err!("{MARGIN_CHECK} takes a value, a literal and a margin");
        };
        let (
            ColumnarValue::Scalar(ScalarValue::Float64(Some(c))),
            ColumnarValue::Scalar(ScalarValue::Float64(Some(m))),
        ) = (c, m)
        else {
            return exec_err!("{MARGIN_CHECK} takes DOUBLE literals as its literal and margin");
        };
        if !c.is_finite() || !(*m > 0.0 && *m < 1.0) {
            return exec_err!("{MARGIN_CHECK} needs a finite literal and a margin in (0, 1)");
        }
        let array = value.to_array(args.number_rows)?;
        let Some(values) = array.as_any().downcast_ref::<Float64Array>() else {
            return exec_err!("{MARGIN_CHECK} takes a DOUBLE, not {}", array.data_type());
        };
        let bound = m * c.abs();
        if values
            .iter()
            .flatten()
            .any(|x| x.is_nan() || (x - c).abs() <= bound)
        {
            return exec_err!("{}", margin_error(*c, *m));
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
        signature: Signature::any(3, Volatility::Immutable),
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

    /// `margin_check(x, c, m)` fails where |x - c| <= m * |c| (both signs of c, the bound itself)
    /// or x is NaN; NULL passes.
    #[test]
    fn margin_check_fails_within_the_margin_and_for_nan() {
        let values = |x: &str| format!("FROM (VALUES (1.0), (NULL), ({x})) t(x)");
        for (x, c) in [
            ("1.999999997", "2.0"),
            ("2.000000003", "2.0"),
            ("-1.999999997", "-2.0"),
        ] {
            let sql = format!("SELECT {MARGIN_CHECK}(x, {c}, 1e-9) {}", values(x));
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
            let sql = format!("SELECT {MARGIN_CHECK}(x, {c}, 1e-9) {}", values(x));
            let error = run(&sql).expect_err(&sql).to_string();
            assert!(
                error.contains("within the comparison margin of"),
                "{sql}: {error}"
            );
        }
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
