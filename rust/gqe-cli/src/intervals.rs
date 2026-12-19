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

//! Spatial T (experiment/design/SPATIAL-T-INTERVAL.md): DuckDB's INTERVAL of `TIMESTAMP -
//! TIMESTAMP` and its AVG (SpatialBench q03, q10), month-free, for GQE.
//!
//! **DuckDB 1.5.6.** `a - b` of two TIMESTAMPs is the interval (0 months, `Δ / DAY` days,
//! `Δ % DAY` micros), `Δ = a - b` an INT64 ("Timestamp difference is out of bounds" if it
//! overflows; interval.cpp). `AVG` of intervals (avg.cpp:181-212) sums months, days (INT32, with
//! an overflow check: "Overflow in addition of INT32") and micros and returns, for a count `n`,
//! days `D / n` and micros `U / n + U % n + (D % n) * DAY / n` (the micros remainder is added
//! undivided), NULL for `n = 0`. DuckDB orders intervals by their normalization (interval.hpp
//! `Normalize`: micros carried into days, days into 30-day months), lexicographically. Its client
//! receives `Interval::GetMicro` (30-day months, 24-hour days) as an Arrow Duration(Microsecond).
//!
//! **GQE.** An interval travels as the INT64 `E = m * K1 + d * K2 + u` of its normalization
//! (`K2 = 2 DAY`, `K1 = 120 DAY`): the integer order of `E` is DuckDB's order, and equal `E` are
//! equal intervals. [`TS_DIFF`]`(a, b, part)` gives a difference's days, micros, positive or
//! negative days, or `E`; [`INTERVAL_AVG`]`(P, N, U, n)` the `E` of the AVG from the sums of the
//! positive and the negative days, of the micros and the count; [`INTERVAL_MICROS`]`(E)` the
//! Duration of the result. The analyzer rule [`IntervalAverages`] writes `AVG(a - b)`,
//! `COUNT(a - b)` and an output or sort key `a - b` (`a`, `b` TIMESTAMP columns) so; [`finish`]
//! admits `E` only as an output column or an ORDER BY key and returns it as the Duration.
//! Everything else with an INTERVAL fails at planning.
//!
//! **Class-B limits** (GQE fails where DuckDB returns a value): an interval whose normalization
//! has more than [`MAX_MONTHS`] months (about 74,000 years); an AVG whose positive days exceed
//! INT32 or whose negative days fall below it (DuckDB fails only if its order of additions
//! overflows); a group of more than [`MAX_COUNT`] rows.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, DurationMicrosecondBuilder, Int64Builder,
};
use datafusion::arrow::datatypes::{DataType, Int64Type, TimeUnit};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::expr::{AggregateFunction, AggregateFunctionParams, ScalarFunction};
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, ColumnarValue, Expr, ExprSchemable, LogicalPlan, Operator, Projection,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility, lit,
};

/// The parts of a difference (`difference_part` in eval.cpp).
pub const TS_DIFF: &str = "gqe_ts_diff";
pub const INTERVAL_AVG: &str = "gqe_interval_avg";
pub const INTERVAL_MICROS: &str = "gqe_interval_micros";
const NAMES: [&str; 3] = [TS_DIFF, INTERVAL_AVG, INTERVAL_MICROS];

pub const PART_DAYS: i64 = 0;
pub const PART_MICROS: i64 = 1;
pub const PART_POSITIVE_DAYS: i64 = 2;
pub const PART_NEGATIVE_DAYS: i64 = 3;
pub const PART_ENCODED: i64 = 4;

pub const DAY: i64 = 86_400_000_000;
const K2: i64 = 2 * DAY;
const K1: i64 = 120 * DAY;
/// The months of an encodable normalization: `|m| * K1 + 59 DAY` stays below 2^63.
pub const MAX_MONTHS: i64 = (i64::MAX - 30 * K2) / K1;
/// The rows of a group whose micros sum fits INT64 in every order (`|u| < DAY`).
pub const MAX_COUNT: i64 = i64::MAX / (DAY - 1);

/// The message of an INTERVAL outside the scope.
pub const SCOPE: &str = "GQE supports TIMESTAMP - TIMESTAMP of two TIMESTAMP columns (an INTERVAL) \
                         only as an output column, an ORDER BY key or the argument of AVG or COUNT";

/// DuckDB's `a - b` of two TIMESTAMP microseconds as (days, micros).
pub fn difference(a: i64, b: i64) -> std::result::Result<(i64, i64), String> {
    let delta = a
        .checked_sub(b)
        .ok_or_else(|| "Timestamp difference is out of bounds".to_string())?;
    Ok((delta / DAY, delta % DAY))
}

/// `E` of the interval (0, days, micros) (module documentation).
pub fn encode(days: i64, micros: i64) -> std::result::Result<i64, String> {
    let carry = micros / DAY;
    let u = micros - carry * DAY;
    let days = days
        .checked_add(carry)
        .ok_or_else(|| "GQE cannot order this INTERVAL".to_string())?;
    let m = days / 30;
    let d = days - m * 30;
    if m.abs() > MAX_MONTHS {
        return Err(format!(
            "GQE orders and returns an INTERVAL only up to {MAX_MONTHS} months (about 74,000 \
             years), not one of {days} days"
        ));
    }
    Ok(m * K1 + d * K2 + u)
}

/// Interval::GetMicro of the interval with encoding `e`.
pub fn folded(e: i64) -> i64 {
    let m = (e as i128 + (K1 / 2) as i128).div_euclid(K1 as i128) as i64;
    let r = e - m * K1;
    let d = (r + DAY).div_euclid(K2);
    let u = r - d * K2;
    (30 * m + d) * DAY + u
}

/// `E` of DuckDB's AVG of differences with positive days summing to `p`, negative days to `n`,
/// micros to `u`, over `count` rows; None for no row.
pub fn average(p: i64, n: i64, u: i64, count: i64) -> std::result::Result<Option<i64>, String> {
    if count == 0 {
        return Ok(None);
    }
    if p > i64::from(i32::MAX) || n < i64::from(i32::MIN) {
        return Err(format!(
            "Overflow in addition of INT32: the days of AVG of an INTERVAL (positive {p}, \
             negative {n}) leave INT32"
        ));
    }
    if count > MAX_COUNT {
        return Err(format!(
            "GQE computes AVG of an INTERVAL over at most {MAX_COUNT} rows, not {count}"
        ));
    }
    let days_sum = p + n;
    let days = days_sum / count;
    let remainder = (days_sum % count) * DAY;
    let micros = u / count + u % count + remainder / count;
    encode(days, micros).map(Some)
}

fn int64_at(array: &ArrayRef, row: usize) -> Result<Option<i64>> {
    match array.data_type() {
        DataType::Int64 => {
            let a = array.as_primitive::<Int64Type>();
            Ok(a.is_valid(row).then(|| a.value(row)))
        }
        DataType::Timestamp(TimeUnit::Microsecond, None) => {
            let a = array.as_primitive::<datafusion::arrow::datatypes::TimestampMicrosecondType>();
            Ok(a.is_valid(row).then(|| a.value(row)))
        }
        DataType::Null => Ok(None),
        t => exec_err!("GQE's interval functions take INT64 values, not {t}"),
    }
}

/// [`TS_DIFF`], [`INTERVAL_AVG`] or [`INTERVAL_MICROS`] (DataFusion's evaluation for gqe-cli's test
/// server; GQE evaluates them in spatial_temporal.cu).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct IntervalFunction {
    name: &'static str,
    signature: Signature,
}

impl ScalarUDFImpl for IntervalFunction {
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
            INTERVAL_MICROS => DataType::Duration(TimeUnit::Microsecond),
            _ => DataType::Int64,
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let rows = args.number_rows;
        let arrays = args
            .args
            .iter()
            .map(|a| a.to_array(rows))
            .collect::<Result<Vec<ArrayRef>>>()?;
        let fail = datafusion::common::DataFusionError::Execution;
        let array: ArrayRef = match self.name {
            TS_DIFF => {
                let part = match args.args.get(2) {
                    Some(ColumnarValue::Scalar(ScalarValue::Int64(Some(p)))) => *p,
                    _ => return exec_err!("{TS_DIFF} takes a literal part"),
                };
                let mut out = Int64Builder::with_capacity(rows);
                for row in 0..rows {
                    match (int64_at(&arrays[0], row)?, int64_at(&arrays[1], row)?) {
                        (Some(a), Some(b)) => {
                            let (days, micros) = difference(a, b).map_err(fail)?;
                            out.append_value(match part {
                                PART_DAYS => days,
                                PART_MICROS => micros,
                                PART_POSITIVE_DAYS => days.max(0),
                                PART_NEGATIVE_DAYS => days.min(0),
                                PART_ENCODED => encode(days, micros).map_err(fail)?,
                                p => return exec_err!("{TS_DIFF}: no part {p}"),
                            });
                        }
                        _ => out.append_null(),
                    }
                }
                Arc::new(out.finish())
            }
            INTERVAL_AVG => {
                let mut out = Int64Builder::with_capacity(rows);
                for row in 0..rows {
                    let count = int64_at(&arrays[3], row)?.unwrap_or(0);
                    let sums = (
                        int64_at(&arrays[0], row)?,
                        int64_at(&arrays[1], row)?,
                        int64_at(&arrays[2], row)?,
                    );
                    match sums {
                        (Some(p), Some(n), Some(u)) => {
                            match average(p, n, u, count).map_err(fail)? {
                                Some(e) => out.append_value(e),
                                None => out.append_null(),
                            }
                        }
                        _ => out.append_null(),
                    }
                }
                Arc::new(out.finish())
            }
            _ => {
                let mut out = DurationMicrosecondBuilder::with_capacity(rows);
                for row in 0..rows {
                    match int64_at(&arrays[0], row)? {
                        Some(e) => out.append_value(folded(e)),
                        None => out.append_null(),
                    }
                }
                Arc::new(out.finish())
            }
        };
        Ok(ColumnarValue::Array(array))
    }
}

/// The three functions, for `functions::register_gqe_functions`.
pub fn interval_udfs() -> Vec<ScalarUDF> {
    [(TS_DIFF, 3), (INTERVAL_AVG, 4), (INTERVAL_MICROS, 1)]
        .into_iter()
        .map(|(name, arity)| {
            ScalarUDF::new_from_impl(IntervalFunction {
                name,
                signature: Signature::any(arity, Volatility::Immutable),
            })
        })
        .collect()
}

fn call(name: &'static str, args: Vec<Expr>) -> Expr {
    let udf = interval_udfs()
        .into_iter()
        .find(|u| u.name() == name)
        .expect("registered");
    Expr::ScalarFunction(ScalarFunction::new_udf(Arc::new(udf), args))
}

/// Rejects a statement that calls one of the functions: only the planning may.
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
            match NAMES.iter().find(|n| name.ends_with(*n)) {
                Some(n) => ControlFlow::Break(*n),
                None => ControlFlow::Continue(()),
            }
        }
        _ => ControlFlow::Continue(()),
    });
    match found {
        ControlFlow::Break(name) => {
            plan_err!("GQE plans {name} only for TIMESTAMP - TIMESTAMP and its AVG")
        }
        ControlFlow::Continue(()) => Ok(()),
    }
}

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        e => e,
    }
}

/// The columns `(a, b)` of `a - b`, two TIMESTAMP (microsecond, no time zone) columns.
fn difference_columns<'a>(e: &'a Expr, schema: &DFSchema) -> Option<(&'a Expr, &'a Expr)> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Minus,
        right,
    }) = strip_alias(e)
    else {
        return None;
    };
    let column = |x: &Expr| {
        matches!(x, Expr::Column(_))
            && matches!(
                x.get_type(schema),
                Ok(DataType::Timestamp(TimeUnit::Microsecond, None))
            )
    };
    (column(left) && column(right)).then_some((left.as_ref(), right.as_ref()))
}

fn diff(a: &Expr, b: &Expr, part: i64) -> Expr {
    call(TS_DIFF, vec![a.clone(), b.clone(), lit(part)])
}

/// Spatial T: writes `AVG(a - b)`, `COUNT(a - b)` and the output columns and sort keys `a - b`
/// of the main plan (not of subqueries, where the coerced-plan check refuses them) as the module
/// documentation describes, before the coerced-plan check and DataFusion's optimizer.
#[derive(Debug, Default)]
pub struct IntervalAverages;

impl datafusion::optimizer::analyzer::AnalyzerRule for IntervalAverages {
    fn analyze(
        &self,
        plan: LogicalPlan,
        _config: &datafusion::common::config::ConfigOptions,
    ) -> Result<LogicalPlan> {
        if !has_candidates(&plan)? {
            return Ok(plan);
        }
        let mut next = 0usize;
        plan.transform_up(|node| {
            let node = node.recompute_schema()?;
            rewrite_node(node, &mut next)
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        "gqe_interval_averages"
    }
}

fn has_candidates(plan: &LogicalPlan) -> Result<bool> {
    let mut found = false;
    plan.apply(|node| {
        let Ok(schema) = expression_schema(node) else {
            return Ok(TreeNodeRecursion::Continue);
        };
        node.apply_expressions(|e| {
            e.apply(|x| {
                if difference_columns(x, &schema).is_some() {
                    found = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(found)
}

fn expression_schema(node: &LogicalPlan) -> Result<DFSchema> {
    let inputs = node.inputs();
    match inputs.as_slice() {
        [] => Ok(node.schema().as_ref().clone()),
        [one] => Ok(one.schema().as_ref().clone()),
        [first, rest @ ..] => {
            let mut schema = first.schema().as_ref().clone();
            for r in rest {
                schema = schema.join(r.schema())?;
            }
            Ok(schema)
        }
    }
}

fn rewrite_node(node: LogicalPlan, next: &mut usize) -> Result<Transformed<LogicalPlan>> {
    match node {
        LogicalPlan::Aggregate(aggregate) => rewrite_aggregate(aggregate, next),
        LogicalPlan::Projection(projection) => {
            let schema = projection.input.schema().clone();
            let mut changed = false;
            let mut exprs = Vec::with_capacity(projection.expr.len());
            for (item, field) in projection.expr.iter().zip(projection.schema.columns()) {
                match difference_columns(item, &schema) {
                    Some((a, b)) => {
                        changed = true;
                        exprs.push(diff(a, b, PART_ENCODED).alias(field.name()));
                    }
                    None => exprs.push(item.clone()),
                }
            }
            if !changed {
                return Ok(Transformed::no(LogicalPlan::Projection(projection)));
            }
            Ok(Transformed::yes(LogicalPlan::Projection(
                Projection::try_new(exprs, projection.input)?,
            )))
        }
        LogicalPlan::Sort(mut sort) => {
            let schema = sort.input.schema().clone();
            let mut changed = false;
            for s in &mut sort.expr {
                if let Some((a, b)) = difference_columns(&s.expr, &schema) {
                    s.expr = diff(a, b, PART_ENCODED);
                    changed = true;
                }
            }
            Ok(Transformed::new_transformed(
                LogicalPlan::Sort(sort),
                changed,
            ))
        }
        node => Ok(Transformed::no(node)),
    }
}

fn rewrite_aggregate(aggregate: Aggregate, next: &mut usize) -> Result<Transformed<LogicalPlan>> {
    let schema = aggregate.input.schema().clone();
    // The rewritten arguments: AVG(a - b) -> 4 sums, COUNT(a - b) -> COUNT(micros).
    enum Rewrite {
        Keep,
        Count(Expr),
        Avg(Expr, Expr),
    }
    let plain = |params: &AggregateFunctionParams| {
        !params.distinct && params.filter.is_none() && params.order_by.is_empty()
    };
    let rewrites: Vec<Rewrite> = aggregate
        .aggr_expr
        .iter()
        .map(|e| match strip_alias(e) {
            Expr::AggregateFunction(AggregateFunction { func, params })
                if plain(params) && params.args.len() == 1 =>
            {
                match (func.name(), difference_columns(&params.args[0], &schema)) {
                    ("avg", Some((a, b))) => Rewrite::Avg(a.clone(), b.clone()),
                    ("count", Some((a, b))) => Rewrite::Count(diff(a, b, PART_MICROS)),
                    _ => Rewrite::Keep,
                }
            }
            _ => Rewrite::Keep,
        })
        .collect();
    if rewrites.iter().all(|r| matches!(r, Rewrite::Keep)) {
        return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
    }
    if aggregate
        .group_expr
        .iter()
        .any(|g| matches!(g, Expr::GroupingSet(_)))
    {
        // GROUPING SETS: left to the coerced-plan check, which refuses the INTERVAL.
        return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
    }
    let sum = datafusion::functions_aggregate::sum::sum_udaf();
    let count = datafusion::functions_aggregate::count::count_udaf();
    let aggregate_of = |f: &Arc<datafusion::logical_expr::AggregateUDF>, arg: Expr| {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            f.clone(),
            vec![arg],
            false,
            None,
            vec![],
            None,
        ))
    };
    let groups = aggregate.group_expr.len();
    let mut aggr_expr = vec![];
    // Per original aggregate: its output (an expression over the new aggregate's columns).
    let mut outputs: Vec<Expr> = vec![];
    for (i, (e, rewrite)) in aggregate.aggr_expr.iter().zip(&rewrites).enumerate() {
        let (_, field) = aggregate.schema.qualified_field(groups + i);
        let name = field.name().clone();
        match rewrite {
            Rewrite::Keep => {
                aggr_expr.push(e.clone());
                outputs.push(Expr::Column(Column::new_unqualified(name)));
            }
            Rewrite::Count(arg) => {
                aggr_expr.push(aggregate_of(&count, arg.clone()).alias(&name));
                outputs.push(Expr::Column(Column::new_unqualified(name)));
            }
            Rewrite::Avg(a, b) => {
                let id = *next;
                *next += 1;
                let parts = [
                    (sum.clone(), PART_POSITIVE_DAYS, "p"),
                    (sum.clone(), PART_NEGATIVE_DAYS, "n"),
                    (sum.clone(), PART_MICROS, "u"),
                    (count.clone(), PART_MICROS, "c"),
                ];
                let mut columns = vec![];
                for (f, part, tag) in parts {
                    let alias = format!("__gqe_interval_{id}_{tag}");
                    aggr_expr.push(aggregate_of(&f, diff(a, b, part)).alias(&alias));
                    columns.push(Expr::Column(Column::new_unqualified(alias)));
                }
                outputs.push(call(INTERVAL_AVG, columns).alias(&name));
            }
        }
    }
    let original = aggregate.schema.clone();
    let rewritten = LogicalPlan::Aggregate(Aggregate::try_new(
        aggregate.input,
        aggregate.group_expr,
        aggr_expr,
    )?);
    let mut exprs: Vec<Expr> = (0..groups)
        .map(|i| {
            let (qualifier, field) = original.qualified_field(i);
            Expr::Column(Column::from((qualifier, field)))
        })
        .collect();
    exprs.extend(outputs);
    Ok(Transformed::yes(LogicalPlan::Projection(
        Projection::try_new(exprs, Arc::new(rewritten))?,
    )))
}

/// Whether `e` produces an `E`: [`TS_DIFF`] of [`PART_ENCODED`] or [`INTERVAL_AVG`].
fn produces_interval(e: &Expr) -> bool {
    match strip_alias(e) {
        Expr::ScalarFunction(f) if f.name() == INTERVAL_AVG => true,
        Expr::ScalarFunction(f) if f.name() == TS_DIFF => matches!(
            f.args.get(2).map(strip_alias),
            Some(Expr::Literal(ScalarValue::Int64(Some(PART_ENCODED)), _))
        ),
        _ => false,
    }
}

/// Whether `e` mentions an `E`: a producer or a column of `schema` whose index is flagged.
fn mentions_interval(e: &Expr, schema: &DFSchema, flags: &[bool]) -> bool {
    e.exists(|x| {
        Ok(produces_interval(x)
            || match x {
                Expr::Column(c) => schema
                    .index_of_column(c)
                    .is_ok_and(|i| flags.get(i).copied().unwrap_or(false)),
                _ => false,
            })
    })
    .unwrap_or(true)
}

/// Whether `e` is exactly one `E` (a producer or a flagged column, through aliases).
fn is_interval(e: &Expr, schema: &DFSchema, flags: &[bool]) -> bool {
    match strip_alias(e) {
        Expr::Column(c) => schema
            .index_of_column(c)
            .is_ok_and(|i| flags.get(i).copied().unwrap_or(false)),
        x => produces_interval(x),
    }
}

/// Checks that every `E` of `plan` is an output column or a sort key (or passes through a node),
/// and that a producer's arguments hold none; returns the flags of `plan`'s outputs.
fn interval_outputs(plan: &LogicalPlan, depth: usize) -> Result<Vec<bool>> {
    if depth > 256 {
        return plan_err!("{SCOPE}: the plan is too deep to trace");
    }
    let refuse = |what: &dyn std::fmt::Display| {
        datafusion::common::DataFusionError::Plan(format!("{SCOPE}, not in {what}"))
    };
    // Subqueries: no E may leave or enter one.
    let mut subquery_error = None;
    plan.apply_expressions(|e| {
        e.apply(|x| {
            if let Expr::ScalarSubquery(s)
            | Expr::InSubquery(datafusion::logical_expr::expr::InSubquery {
                subquery: s,
                ..
            })
            | Expr::Exists(datafusion::logical_expr::expr::Exists { subquery: s, .. }) = x
            {
                match interval_outputs(&s.subquery, depth + 1) {
                    Ok(flags) if flags.iter().any(|f| *f) => {
                        subquery_error = Some(plan_err!("{SCOPE}, not out of a subquery"));
                    }
                    Ok(_) => {}
                    Err(e) => subquery_error = Some(Err(e)),
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    if let Some(e) = subquery_error {
        return e;
    }
    let inputs: Vec<Vec<bool>> = plan
        .inputs()
        .iter()
        .map(|i| interval_outputs(i, depth + 1))
        .collect::<Result<_>>()?;
    let combined: Vec<bool> = inputs.iter().flatten().copied().collect();
    let schema = expression_schema(plan)?;
    // A producer's arguments: no E.
    let mut nested = false;
    plan.apply_expressions(|e| {
        e.apply(|x| {
            if let Expr::ScalarFunction(f) = x {
                if NAMES.contains(&f.name())
                    && f.args
                        .iter()
                        .any(|a| mentions_interval(a, &schema, &combined))
                {
                    nested = true;
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    if nested {
        return Err(refuse(&"an argument of a function"));
    }
    let none_in = |exprs: &[&Expr]| -> Result<()> {
        for e in exprs {
            if mentions_interval(e, &schema, &combined) {
                return Err(refuse(e));
            }
        }
        Ok(())
    };
    match plan {
        LogicalPlan::Projection(p) => {
            let mut flags = vec![];
            for item in &p.expr {
                if is_interval(item, &schema, &combined) {
                    flags.push(true);
                } else {
                    none_in(&[item])?;
                    flags.push(false);
                }
            }
            Ok(flags)
        }
        LogicalPlan::Sort(s) => {
            for key in &s.expr {
                if !is_interval(&key.expr, &schema, &combined) {
                    none_in(&[&key.expr])?;
                }
            }
            Ok(combined)
        }
        LogicalPlan::Limit(_) | LogicalPlan::SubqueryAlias(_) => Ok(combined),
        LogicalPlan::Filter(f) => {
            none_in(&[&f.predicate])?;
            Ok(combined)
        }
        LogicalPlan::Join(j) => {
            let exprs: Vec<&Expr> =
                j.on.iter()
                    .flat_map(|(l, r)| [l, r])
                    .chain(j.filter.iter())
                    .collect();
            none_in(&exprs)?;
            let left = inputs.first().cloned().unwrap_or_default();
            let right = inputs.get(1).cloned().unwrap_or_default();
            use datafusion::logical_expr::JoinType;
            Ok(match j.join_type {
                JoinType::LeftSemi | JoinType::LeftAnti => left,
                JoinType::RightSemi | JoinType::RightAnti => right,
                JoinType::LeftMark => left.into_iter().chain([false]).collect(),
                JoinType::RightMark => right.into_iter().chain([false]).collect(),
                _ => combined,
            })
        }
        _ => {
            let mut exprs = vec![];
            plan.apply_expressions(|e| {
                exprs.push(e.clone());
                Ok(TreeNodeRecursion::Continue)
            })?;
            none_in(&exprs.iter().collect::<Vec<_>>())?;
            if combined.iter().any(|f| *f) {
                return Err(refuse(&plan.display()));
            }
            Ok(vec![false; plan.schema().fields().len()])
        }
    }
}

/// The final check of a plan for GQE: an `E` only as an output column or an ORDER BY key; the
/// output `E` as the Duration that DuckDB's client receives ([`INTERVAL_MICROS`]).
pub fn finish(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mentions = plan
        .exists(|node| {
            let mut found = false;
            node.apply_expressions(|e| {
                found |= e.exists(|x| {
                    Ok(matches!(x, Expr::ScalarFunction(f) if NAMES.contains(&f.name())))
                })?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            Ok(found)
        })
        .unwrap_or(true);
    if !mentions {
        return Ok(plan);
    }
    let flags = interval_outputs(&plan, 0)?;
    if !flags.iter().any(|f| *f) {
        return Ok(plan);
    }
    let schema = plan.schema().clone();
    let exprs = schema
        .iter()
        .zip(&flags)
        .map(|((qualifier, field), interval)| {
            let column = Expr::Column(Column::from((qualifier, field)));
            match interval {
                true => call(INTERVAL_MICROS, vec![column])
                    .alias_qualified(qualifier.cloned(), field.name()),
                false => column,
            }
        })
        .collect();
    Ok(LogicalPlan::Projection(Projection::try_new(
        exprs,
        Arc::new(plan),
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_orders_and_folds_as_duckdb() {
        // 2 days - 12 hours > 1 day 13 hours (DuckDB's normalized order), folded below it.
        let a = encode(2, -12 * 3_600_000_000).unwrap();
        let b = encode(1, 13 * 3_600_000_000).unwrap();
        assert!(a > b);
        assert!(folded(a) < folded(b));
        for (days, micros) in [
            (0, 0),
            (-1, -5),
            (29, DAY - 1),
            (-61, 7),
            (30, -1),
            (1, -DAY + 1),
        ] {
            assert_eq!(folded(encode(days, micros).unwrap()), days * DAY + micros);
        }
        let top = MAX_MONTHS * 30 + 29;
        assert_eq!(folded(encode(top, DAY - 1).unwrap()), top * DAY + DAY - 1);
        assert_eq!(folded(encode(-top, 1 - DAY).unwrap()), -top * DAY - DAY + 1);
        assert!(encode(top + 1, 0).is_err());
        assert!(encode(-top - 1, 0).is_err());
    }

    #[test]
    fn averages_as_duckdb() {
        // spatial_temporal_duckdb.py: (P, N, U, n) -> (E, folded).
        for (p, n, u, count, e, f) in [
            (9, 0, 7_200_000_128, 4, 369_000_000_032, 196_200_000_032),
            (0, -1, -3_600_000_007, 3, -30_000_000_003, -30_000_000_003),
            (4, 0, -86_399_999_999, 2, 302_400_000_000, 129_600_000_000),
            (
                61,
                0,
                21_600_000_000,
                2,
                10_422_000_000_000,
                2_646_000_000_000,
            ),
            (2, -3, 7, 2, -43_199_999_996, -43_199_999_996),
            (0, 0, 9, 9, 1, 1),
        ] {
            assert_eq!(average(p, n, u, count), Ok(Some(e)));
            assert_eq!(folded(e), f);
        }
        assert_eq!(average(0, 0, 0, 0), Ok(None));
        assert!(
            average(i64::from(i32::MAX) + 1, 0, 0, 2)
                .unwrap_err()
                .contains("INT32")
        );
        assert!(
            average(0, i64::from(i32::MIN) - 1, 0, 2)
                .unwrap_err()
                .contains("INT32")
        );
        assert!(average(0, 0, 0, MAX_COUNT + 1).is_err());
        assert_eq!(
            difference(i64::MAX, -1).unwrap_err(),
            "Timestamp difference is out of bounds"
        );
    }
}
