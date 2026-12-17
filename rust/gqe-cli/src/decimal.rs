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

//! F16: exact DECIMAL grouping keys as scaled integers (experiment/design/F16-DECIMAL-EXACT.md).
//!
//! GQE stores a DECIMAL(p,s) source (load rule L1, p <= 15) as x = RN(A/10^s). FLOAT64
//! arithmetic over such values is not DECIMAL arithmetic, so a grouping key over a computed
//! DECIMAL is refused (`distinct::check_physical_domain`). This module admits exactly the keys of
//! Prod-DS query_3 and query_95 by computing them as the integers K = A:
//!
//! - **Row values:** `a - b` and `a - coalesce(b, 0)` (also as `CASE WHEN b IS NOT NULL THEN b
//!   ELSE 0 END`), a and b sources of one manifest scale s (through pass-through columns, common
//!   subexpressions and value-preserving DECIMAL casts), the zero a DOUBLE `0.0` or DECIMAL 0
//!   literal (not an integer 0). K = scale(a) - scale(b), with `gqe_decimal_scale(x, s)` =
//!   round(x * 10^s) (exact for p <= 15).
//! - **Sums:** `SUM` of a row value or a source, and the SUM of such SUMs (query_3's COUNT DISTINCT
//!   split). Each sum gets a COUNT of its argument (a nested sum the SUM of the inner counts); a
//!   projection directly above the aggregate checks `count <= floor((2^62 - 1) / B)`
//!   (`gqe_decimal_checked_sum`), so every accepted sum has |K| <= 2^62 - 1.
//! - **Difference** of two checked sums of one scale (query_3's `curr - prev`): |K| <= 2^63 - 2.
//! - Grouping keys, UNION inputs (row values of one scale) and bare sort keys use K. The root
//!   outputs `gqe_decimal_unscale(K, s)` = K / 10^s as DOUBLE, which fails above 2^53.
//!
//! Only the lineage of a deferred key is lowered from its sources; every consumer of a lowered
//! value other than those above fails planning (filters, join conditions, computed sort keys,
//! other aggregates and functions, subquery expressions, windows, ...), as does a statement whose
//! written SQL has an exponent literal, a floating-point cast or typed literal, an explicit NULLS
//! FIRST/LAST ([`WrittenNumerics`]), whose analyzed plan has a DECIMAL COALESCE/CASE alternative
//! other than a column or a non-NULL literal, or whose plan has a predicate over DECIMAL
//! arithmetic. A refused query keeps its reason from before F16 where it has one. A query without
//! a deferred key is planned unchanged.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, Decimal128Array, Float64Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, DFSchemaRef, Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::expr::{AggregateFunction, Case, ScalarFunction};
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, ColumnarValue, Distinct, Expr, ExprSchemable, Filter, LogicalPlan,
    Operator, Projection, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, SubqueryAlias,
    Union, Volatility, lit,
};

use crate::guard::{GQE_TYPE_KEY, LOAD_RULE_KEY, SOURCE_TYPE_KEY};

/// `gqe_decimal_scale(x, s)`: the INT64 K = round(x * 10^s) of a stored DECIMAL x of scale s.
pub const SCALE: &str = "gqe_decimal_scale";
/// `gqe_decimal_unscale(k, s)`: the DOUBLE K / 10^s; fails if |K| > 2^53.
pub const UNSCALE: &str = "gqe_decimal_unscale";
/// `gqe_decimal_checked_sum(sum, count, limit)`: `sum`; fails if `count > limit`.
pub const CHECKED_SUM: &str = "gqe_decimal_checked_sum";

/// Rejects a statement that calls one of the F16 functions: only the lowering may (a written
/// `gqe_decimal_checked_sum(s, 0, 0)` would skip its check).
pub fn check_statement_functions(
    statement: &datafusion::sql::sqlparser::ast::Statement,
) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, visit_expressions};
    use std::ops::ControlFlow;
    let found = visit_expressions(statement, |expr| match expr {
        SqlExpr::Function(f) => {
            let name = f.name.to_string().to_ascii_lowercase();
            match [SCALE, UNSCALE, CHECKED_SUM]
                .iter()
                .find(|n| name.ends_with(*n))
            {
                Some(n) => ControlFlow::Break(*n),
                None => ControlFlow::Continue(()),
            }
        }
        _ => ControlFlow::Continue(()),
    });
    match found {
        ControlFlow::Break(name) => plan_err!("GQE plans {name} only for its own DECIMAL keys"),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// The largest DECIMAL precision of a source (FLOAT64 holds 15 significant digits).
const SOURCE_DIGITS: u32 = 15;

/// Every accepted sum has |K| <= SUM_LIMIT, so the difference of two fits INT64.
const SUM_LIMIT: u128 = (1u128 << 62) - 1;

/// The largest |K| that converts to DOUBLE exactly.
const UNSCALE_LIMIT: i64 = 1i64 << 53;

/// The reason of every F16 refusal starts like the base refusal of the key.
const REFUSAL: &str = "GQE does not support a grouping key over a computed DECIMAL value";

// ------------------------------------------------------------------------------------------------
// The written SQL.

/// What the written SQL of a statement shows about its numeric literals (attached to the planned
/// DataFrame's session by `validate::plan_statement`, like `guard::WrittenIntervals`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WrittenNumerics {
    /// No numeric literal with an exponent, no cast or typed literal to a floating-point type and
    /// no explicit NULLS FIRST/LAST: every non-integer literal is DuckDB DECIMAL, and DOUBLE enters
    /// only through functions (refused by [`coerced_alternatives_are_plain`]).
    pub exact: bool,
}

impl WrittenNumerics {
    /// The numeric literals of `statement`.
    pub fn of(statement: &datafusion::sql::sqlparser::ast::Statement) -> WrittenNumerics {
        use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, Value, visit_expressions};
        use std::ops::ControlFlow;
        let floating = |t: &datafusion::sql::sqlparser::ast::DataType| {
            let t = t.to_string().to_ascii_uppercase();
            t.contains("FLOAT") || t.contains("DOUBLE") || t.contains("REAL")
        };
        let found = visit_expressions(statement, |expr| match expr {
            SqlExpr::Value(value) => match &value.value {
                Value::Number(text, _) if text.contains(['e', 'E']) => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            },
            SqlExpr::Cast { data_type, .. } if floating(data_type) => ControlFlow::Break(()),
            SqlExpr::TypedString(typed) if floating(&typed.data_type) => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        });
        // Explicit null placement (KNOWN-GQE-LIMITS B-11); also in text, which only refuses more.
        let text = statement.to_string().to_ascii_uppercase();
        let nulls = text.contains("NULLS FIRST") || text.contains("NULLS LAST");
        WrittenNumerics {
            exact: found.is_continue() && !nulls,
        }
    }
}

/// Whether every DECIMAL-typed COALESCE or CASE of the analyzed plan (subqueries included) selects
/// only columns, non-NULL numeric literals (possibly cast) or such COALESCE/CASE: then a zero
/// beside a source is a written literal, never a DOUBLE function result folded later.
pub fn coerced_alternatives_are_plain(coerced: &LogicalPlan) -> bool {
    fn plain(e: &Expr) -> bool {
        match e {
            Expr::Alias(a) => plain(&a.expr),
            Expr::Cast(c) => plain(&c.expr),
            Expr::TryCast(c) => plain(&c.expr),
            Expr::Column(_) => true,
            Expr::Literal(v, _) => !v.is_null() && v.data_type().is_numeric(),
            Expr::ScalarFunction(f) if f.name() == "coalesce" => f.args.iter().all(plain),
            Expr::Case(c) => {
                c.expr.is_none()
                    && c.when_then_expr.iter().all(|(_, then)| plain(then))
                    && c.else_expr.as_deref().is_none_or(plain)
            }
            _ => false,
        }
    }
    let mut ok = true;
    let _ = coerced.apply_with_subqueries(|node| {
        let inputs = node.inputs();
        let schema = match inputs.as_slice() {
            [input] => input.schema().clone(),
            _ => node.schema().clone(),
        };
        let _ = node.apply_expressions(|expr| {
            expr.apply(|e| {
                let selects = matches!(e, Expr::Case(_))
                    || matches!(e, Expr::ScalarFunction(f) if f.name() == "coalesce");
                // An expression without a type here is treated as DECIMAL.
                if selects && e.get_type(&schema).map_or(true, |t| is_decimal(&t)) && !plain(e) {
                    ok = false;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        });
        Ok(if ok {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    });
    ok
}

fn is_decimal(t: &DataType) -> bool {
    crate::distinct::is_decimal(t)
}

// ------------------------------------------------------------------------------------------------
// Recognition (the deferral in `validate::check_plan` and the lowering share it).

/// A stored DECIMAL source: its manifest precision and scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Source {
    precision: u32,
    scale: u32,
}

impl Source {
    /// The largest |K| of the source.
    fn bound(self) -> u128 {
        10u128.pow(self.precision) - 1
    }
}

/// The class of a value that F16 can compute exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// A row value with |K| <= bound.
    Row { scale: u32, bound: u128 },
    /// A SUM of row values with |K| <= bound each.
    Sum { scale: u32, row_bound: u128 },
}

/// The deepest plan that recognition follows.
const MAX_DEPTH: usize = 256;

/// Strips aliases.
fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(a) => strip_alias(&a.expr),
        e => e,
    }
}

/// Whether a cast between planned DECIMAL types keeps every value.
fn keeps_values(from: &DataType, to: &DataType) -> bool {
    match (from, to) {
        (DataType::Decimal128(p1, s1), DataType::Decimal128(p2, s2)) => {
            let (p1, s1, p2, s2) = (*p1 as i16, *s1 as i16, *p2 as i16, *s2 as i16);
            s2 >= s1 && p2 - s2 >= p1 - s1
        }
        _ => from == to,
    }
}

/// The stored column under value-preserving DECIMAL casts, or `None`.
fn source_column<'e>(e: &'e Expr, schema: &DFSchema) -> Option<&'e Column> {
    match strip_alias(e) {
        Expr::Column(c) => Some(c),
        Expr::Cast(cast) => {
            let from = cast.expr.get_type(schema).ok()?;
            keeps_values(&from, &cast.data_type)
                .then(|| source_column(&cast.expr, schema))
                .flatten()
        }
        _ => None,
    }
}

/// The source of `e` evaluated over `input`, or `None`.
fn source(e: &Expr, input: &LogicalPlan, depth: usize) -> Option<Source> {
    let column = source_column(e, input.schema())?;
    let index = input.schema().index_of_column(column).ok()?;
    source_at(input, index, depth + 1)
}

/// The source of output column `index` of `plan`, through row-preserving pass-through nodes.
fn source_at(plan: &LogicalPlan, index: usize, depth: usize) -> Option<Source> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => source(p.expr.get(index)?, &p.input, depth),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => source_at(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => source_at(&j.left, index, depth + 1),
                false => source_at(&j.right, index - left, depth + 1),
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
                return None;
            };
            let (precision, scale) = crate::guard::decimal_type(source)?;
            let stored = matches!(field.data_type(), DataType::Decimal128(..));
            (rule == "L1"
                && gqe == "DOUBLE"
                && stored
                && (1..=SOURCE_DIGITS).contains(&precision)
                && scale <= precision)
                .then_some(Source { precision, scale })
        }
        _ => None,
    }
}

/// A written DECIMAL zero: a DOUBLE +0.0 (`0.0` in the default session, gated by
/// [`WrittenNumerics`]) or a DECIMAL 0 literal, possibly cast.
fn is_zero(e: &Expr) -> bool {
    match strip_alias(e) {
        Expr::Cast(c) => is_zero(&c.expr),
        Expr::TryCast(c) => is_zero(&c.expr),
        Expr::Literal(v, _) => match v {
            ScalarValue::Float64(Some(x)) => *x == 0.0 && x.is_sign_positive(),
            ScalarValue::Decimal128(Some(x), ..) => *x == 0,
            // An integer zero is not a DECIMAL zero of the source's scale (F16 v2 scope).
            _ => false,
        },
        _ => false,
    }
}

/// The selected source of `coalesce(b, 0)` or `CASE WHEN b IS NOT NULL THEN b ELSE 0 END`.
fn zero_coalesce<'e>(e: &'e Expr) -> Option<&'e Expr> {
    match strip_alias(e) {
        Expr::ScalarFunction(f) if f.name() == "coalesce" && f.args.len() == 2 => {
            is_zero(&f.args[1]).then_some(&f.args[0])
        }
        Expr::Case(Case {
            expr: None,
            when_then_expr,
            else_expr: Some(otherwise),
        }) if when_then_expr.len() == 1 && is_zero(otherwise) => {
            let (when, then) = &when_then_expr[0];
            match strip_alias(when) {
                Expr::IsNotNull(tested) if strip_alias(tested) == strip_alias(then) => {
                    Some(then.as_ref())
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The operands of a row value `a - b` / `a - Z(b)` over `input`: (a, b, whether b is under Z, the
/// common source scale, the bound), or `None`.
fn row_value<'e>(
    e: &'e Expr,
    input: &LogicalPlan,
    depth: usize,
) -> Option<(&'e Expr, &'e Expr, bool, u32, u128)> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Minus,
        right,
    }) = strip_alias(e)
    else {
        return None;
    };
    let a = source(left, input, depth)?;
    let (b_expr, zero) = match zero_coalesce(right) {
        Some(b) => (b, true),
        None => (right.as_ref(), false),
    };
    let b = source(b_expr, input, depth)?;
    (a.scale == b.scale).then_some((left.as_ref(), b_expr, zero, a.scale, a.bound() + b.bound()))
}

/// The class of `e` evaluated over `input`.
fn class_of(e: &Expr, input: &LogicalPlan, depth: usize) -> Option<Class> {
    if depth > MAX_DEPTH {
        return None;
    }
    match strip_alias(e) {
        Expr::Column(c) => {
            let index = input.schema().index_of_column(c).ok()?;
            class_at(input, index, depth + 1)
        }
        Expr::AggregateFunction(f) if is_plain_sum(f) => {
            let argument = &f.params.args[0];
            if let Some(s) = source(argument, input, depth) {
                return Some(Class::Sum {
                    scale: s.scale,
                    row_bound: s.bound(),
                });
            }
            match class_of(argument, input, depth + 1)? {
                Class::Row { scale, bound } => Some(Class::Sum {
                    scale,
                    row_bound: bound,
                }),
                sum @ Class::Sum { .. } => Some(sum),
            }
        }
        e => row_value(e, input, depth).map(|(_, _, _, scale, bound)| Class::Row { scale, bound }),
    }
}

/// The class of output column `index` of `plan`.
fn class_at(plan: &LogicalPlan, index: usize, depth: usize) -> Option<Class> {
    if depth > MAX_DEPTH {
        return None;
    }
    match plan {
        LogicalPlan::Projection(p) => class_of(p.expr.get(index)?, &p.input, depth),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => class_at(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() != left + j.right.schema().fields().len() {
                return None;
            }
            match index < left {
                true => class_at(&j.left, index, depth + 1),
                false => class_at(&j.right, index - left, depth + 1),
            }
        }
        LogicalPlan::Aggregate(a) => {
            let groups = a.group_expr.len();
            let e = match index < groups {
                true => a.group_expr.get(index)?,
                false => a.aggr_expr.get(index - groups)?,
            };
            class_of(e, &a.input, depth)
        }
        LogicalPlan::Union(u) => {
            let mut class: Option<Class> = None;
            for input in &u.inputs {
                let Class::Row { scale, bound } = class_at(input, index, depth + 1)? else {
                    return None;
                };
                class = match class {
                    None => Some(Class::Row { scale, bound }),
                    Some(Class::Row { scale: s, bound: b }) if s == scale => Some(Class::Row {
                        scale,
                        bound: b.max(bound),
                    }),
                    _ => return None,
                };
            }
            class
        }
        _ => None,
    }
}

/// `SUM` without DISTINCT, FILTER, ORDER BY or null treatment, of one argument.
fn is_plain_sum(f: &AggregateFunction) -> bool {
    f.func.name() == "sum"
        && f.params.args.len() == 1
        && !f.params.distinct
        && f.params.filter.is_none()
        && f.params.order_by.is_empty()
        && f.params.null_treatment.is_none()
}

/// Whether the computed DECIMAL grouping key `key` of an aggregate over `input` is one that F16
/// can lower: `validate::check_plan` defers its refusal to [`lower_decimal_keys`].
pub(crate) fn deferrable_key(key: &Expr, input: &LogicalPlan) -> bool {
    class_of(key, input, 0).is_some()
}

// ------------------------------------------------------------------------------------------------
// Lowering.

/// A lowered output column: its scale and kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Low {
    scale: u32,
    kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A row value, |K| <= bound.
    Row { bound: u128 },
    /// A checked SUM of row values with |K| <= row_bound each; `count` is the output column of
    /// its count of values.
    Checked { row_bound: u128, count: usize },
    /// The difference of two checked SUMs, |K| <= 2^63 - 2.
    Diff,
}

fn refuse<T>(why: impl std::fmt::Display) -> Result<T> {
    plan_err!("{REFUSAL} (F16: {why})")
}

/// The keys whose refusal `check_plan` deferred: computed DECIMAL grouping keys (of every aggregate
/// of `plan`, subqueries included) that F16 recognizes. A deferred key inside a subquery
/// expression is refused (Err).
fn deferred_keys(plan: &LogicalPlan) -> Result<usize> {
    let mut count = 0;
    let mut nested: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            for key in &a.group_expr {
                if crate::distinct::check_physical_domain(key, &a.input, "a grouping key").is_err()
                    && deferrable_key(key, &a.input)
                {
                    count += 1;
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    // The keys of the main plan tree, without subqueries: those F16 lowers.
    let mut main = 0;
    plan.apply(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            for key in &a.group_expr {
                if crate::distinct::check_physical_domain(key, &a.input, "a grouping key").is_err()
                    && deferrable_key(key, &a.input)
                {
                    main += 1;
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if main != count {
        nested = Some("a key inside a subquery expression".to_string());
    }
    match nested {
        Some(why) => {
            base_refusal(plan)?;
            refuse(why)
        }
        None => Ok(count),
    }
}

/// Whether `plan` has a key whose refusal `check_plan` deferred (or one that F16 refuses).
pub(crate) fn has_deferred_keys(plan: &LogicalPlan) -> bool {
    deferred_keys(plan).map_or(true, |n| n > 0)
}

/// `error`, or the refusal of the first deferred key of `plan` if it has one: the reason that the
/// query had before F16.
pub(crate) fn key_refusal_first(
    plan: &LogicalPlan,
    error: datafusion::common::DataFusionError,
) -> datafusion::common::DataFusionError {
    match has_deferred_keys(plan) {
        true => base_refusal(plan).err().unwrap_or(error),
        false => error,
    }
}

/// The refusal of the first deferred key, with the base reason.
fn base_refusal(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            for key in &a.group_expr {
                crate::distinct::check_physical_domain(key, &a.input, "a grouping key")?;
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

/// Whether a predicate holds DECIMAL arithmetic (a comparison of a row value, possibly pushed
/// below the key that it would compare).
fn decimal_arithmetic(predicate: &Expr, schema: &DFSchema) -> bool {
    let mut found = false;
    let _ = predicate.apply(|e| {
        if let Expr::BinaryExpr(b) = e {
            if matches!(
                b.op,
                Operator::Plus | Operator::Minus | Operator::Multiply | Operator::Divide
            ) && e.get_type(schema).map_or(true, |t| is_decimal(&t))
            {
                found = true;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// Lowers the computed DECIMAL grouping keys that `check_plan` deferred (module documentation).
/// `numerics` is the written SQL's gate, `coerced` the analyzed plan (None: F16 is off).
pub fn lower_decimal_keys(
    plan: LogicalPlan,
    numerics: WrittenNumerics,
    coerced: Option<&LogicalPlan>,
) -> Result<LogicalPlan> {
    if deferred_keys(&plan)? == 0 {
        return Ok(plan);
    }
    let admitted = numerics.exact && coerced.is_some_and(coerced_alternatives_are_plain);
    if !admitted {
        base_refusal(&plan)?;
        return refuse("the statement's literals or casts");
    }
    // Comparisons of DECIMAL arithmetic anywhere (also pushed into scans) are not lowered.
    let mut compared = false;
    plan.apply(|node| {
        let schema = match node.inputs().as_slice() {
            [input] => input.schema().clone(),
            _ => node.schema().clone(),
        };
        let predicates: Vec<&Expr> = match node {
            LogicalPlan::Filter(f) => vec![&f.predicate],
            LogicalPlan::Join(j) => j
                .filter
                .iter()
                .chain(j.on.iter().flat_map(|(l, r)| [l, r]))
                .collect(),
            LogicalPlan::TableScan(s) => s.filters.iter().collect(),
            _ => vec![],
        };
        if predicates.iter().any(|p| decimal_arithmetic(p, &schema)) {
            compared = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if compared {
        return refuse("a predicate over DECIMAL arithmetic");
    }
    let mut lowering = Lowering {
        counts: 0,
        required: required_columns(&plan)?,
    };
    let (lowered, lows) = lowering.rewrite(&plan, 0)?;
    // The root: every original column, lowered ones as DOUBLE.
    let exprs = plan
        .schema()
        .iter()
        .enumerate()
        .map(|(i, (qualifier, field))| {
            let column = Expr::Column(Column::from(lowered.schema().qualified_field(i)));
            let value = match lows[i] {
                Some(low) => unscale(column, low.scale),
                None => column,
            };
            value.alias_qualified(qualifier.cloned(), field.name())
        })
        .collect();
    Ok(LogicalPlan::Projection(Projection::try_new(
        exprs,
        Arc::new(lowered),
    )?))
}

fn udf(name: &'static str) -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(DecimalFunction::new(name)))
}

fn call(name: &'static str, args: Vec<Expr>) -> Expr {
    Expr::ScalarFunction(ScalarFunction::new_udf(udf(name), args))
}

fn scale(column: Expr, scale: u32) -> Expr {
    call(SCALE, vec![column, lit(i64::from(scale))])
}

fn unscale(k: Expr, scale: u32) -> Expr {
    call(UNSCALE, vec![k, lit(i64::from(scale))])
}

/// The largest count of values of |K| <= `bound` whose sum has |K| <= 2^62 - 1.
fn count_limit(bound: u128) -> i64 {
    match bound {
        0 => i64::MAX,
        b => i64::try_from(SUM_LIMIT / b).unwrap_or(i64::MAX),
    }
}

#[derive(Default)]
struct Lowering {
    counts: usize,
    /// The output columns (node address, index) in the lineage of a deferred key: only these
    /// are lowered from sources; a consumer of a lowered column is lowered or refused.
    required: std::collections::HashSet<(usize, usize)>,
}

fn address(plan: &LogicalPlan) -> usize {
    plan as *const LogicalPlan as usize
}

/// Marks output column `index` of `plan` and the columns it is computed from.
fn mark(
    plan: &LogicalPlan,
    index: usize,
    required: &mut std::collections::HashSet<(usize, usize)>,
    depth: usize,
) {
    if depth > MAX_DEPTH || !required.insert((address(plan), index)) {
        return;
    }
    let mark_refs = |e: &Expr, input: &LogicalPlan, required: &mut _| {
        for c in e.column_refs() {
            if let Ok(i) = input.schema().index_of_column(c) {
                mark(input, i, required, depth + 1);
            }
        }
    };
    match plan {
        LogicalPlan::Projection(p) => {
            if let Some(e) = p.expr.get(index) {
                mark_refs(e, &p.input, required);
            }
        }
        LogicalPlan::Aggregate(a) => {
            let groups = a.group_expr.len();
            let e = match index < groups {
                true => a.group_expr.get(index),
                false => a.aggr_expr.get(index - groups),
            };
            if let Some(e) = e {
                mark_refs(e, &a.input, required);
            }
        }
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => {
            mark(plan.inputs()[0], index, required, depth + 1)
        }
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if j.schema.fields().len() == left + j.right.schema().fields().len() {
                match index < left {
                    true => mark(&j.left, index, required, depth + 1),
                    false => mark(&j.right, index - left, required, depth + 1),
                }
            }
        }
        LogicalPlan::Union(u) => {
            for input in &u.inputs {
                mark(input, index, required, depth + 1);
            }
        }
        _ => {}
    }
}

/// The lineage of the deferred keys of the main plan tree.
fn required_columns(plan: &LogicalPlan) -> Result<std::collections::HashSet<(usize, usize)>> {
    let mut required = std::collections::HashSet::new();
    plan.apply(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            for (i, key) in a.group_expr.iter().enumerate() {
                if crate::distinct::check_physical_domain(key, &a.input, "a grouping key").is_err()
                    && deferrable_key(key, &a.input)
                {
                    mark(node, i, &mut required, 0);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(required)
}

/// The output column of `plan` at `index`.
fn column_at(plan: &LogicalPlan, index: usize) -> Expr {
    Expr::Column(Column::from(plan.schema().qualified_field(index)))
}

/// The input column index that `e` (a bare column, possibly aliased) refers to.
fn bare_column(e: &Expr, input: &LogicalPlan) -> Option<usize> {
    match strip_alias(e) {
        Expr::Column(c) => input.schema().index_of_column(c).ok(),
        _ => None,
    }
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

impl Lowering {
    fn count_name(&mut self) -> String {
        self.counts += 1;
        format!("__gqe_f16_count_{}", self.counts)
    }

    /// The lowered row value `e` over `input` (whose sources are not lowered).
    fn row(&self, e: &Expr, input: &LogicalPlan) -> Option<(Expr, Low)> {
        let (a, b, zero, s, bound) = row_value(e, input, 0)?;
        let schema = input.schema();
        let a = Expr::Column(source_column(a, schema)?.clone());
        let b = Expr::Column(source_column(b, schema)?.clone());
        let right = match zero {
            true => datafusion::logical_expr::when(b.clone().is_not_null(), scale(b, s))
                .otherwise(lit(0i64))
                .ok()?,
            false => scale(b, s),
        };
        Some((
            scale(a, s) - right,
            Low {
                scale: s,
                kind: Kind::Row { bound },
            },
        ))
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
        // A subquery expression may refer to a lowered column through its correlation, which the
        // column references of the expression do not show.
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
        match plan {
            LogicalPlan::Projection(p) => {
                let (input, lows) = inputs.pop().unwrap();
                self.projection(address(plan), p, input, &lows)
            }
            LogicalPlan::Aggregate(a) => {
                let (input, lows) = inputs.pop().unwrap();
                self.aggregate(address(plan), a, input, &lows)
            }
            LogicalPlan::Union(u) => {
                let width = u.schema.fields().len();
                let mut lows: Vec<Option<Low>> = vec![None; width];
                for i in 0..width {
                    let mut low: Option<Option<Low>> = None;
                    for (_, input_lows) in &inputs {
                        let l = input_lows.get(i).copied().flatten();
                        low = Some(match (low, l) {
                            (None, l) => l,
                            (Some(None), None) => None,
                            (
                                Some(Some(Low {
                                    scale: s1,
                                    kind: Kind::Row { bound: b1 },
                                })),
                                Some(Low {
                                    scale: s2,
                                    kind: Kind::Row { bound: b2 },
                                }),
                            ) if s1 == s2 => Some(Low {
                                scale: s1,
                                kind: Kind::Row { bound: b1.max(b2) },
                            }),
                            _ => return refuse("a UNION of different lowered values"),
                        });
                    }
                    lows[i] = low.flatten();
                    if matches!(
                        lows[i],
                        Some(Low {
                            kind: Kind::Checked { .. } | Kind::Diff,
                            ..
                        })
                    ) {
                        return refuse("a UNION of lowered sums");
                    }
                }
                let new_inputs: Vec<LogicalPlan> = inputs.into_iter().map(|(p, _)| p).collect();
                if new_inputs
                    .iter()
                    .any(|p| p.schema().fields().len() != width)
                {
                    return refuse("a UNION input of another width");
                }
                // The union's own names and qualifiers, with the lowered columns INT64.
                let fields: Vec<(Option<datafusion::common::TableReference>, Arc<Field>)> = u
                    .schema
                    .iter()
                    .enumerate()
                    .map(|(i, (qualifier, field))| {
                        let mut field = field.as_ref().clone();
                        if lows[i].is_some() {
                            field = field.with_data_type(DataType::Int64);
                        }
                        let nullable = new_inputs.iter().any(|p| p.schema().field(i).is_nullable());
                        (qualifier.cloned(), Arc::new(field.with_nullable(nullable)))
                    })
                    .collect();
                let schema: DFSchemaRef = Arc::new(DFSchema::new_with_metadata(
                    fields,
                    u.schema.metadata().clone(),
                )?);
                let union = Union {
                    inputs: new_inputs.into_iter().map(Arc::new).collect(),
                    schema,
                };
                Ok((LogicalPlan::Union(union), lows))
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let (input, lows) = inputs.pop().unwrap();
                let new = SubqueryAlias::try_new(Arc::new(input), alias.alias.clone())?;
                Ok((LogicalPlan::SubqueryAlias(new), lows))
            }
            LogicalPlan::Filter(f) => {
                let (input, lows) = inputs.pop().unwrap();
                if uses_lowered(&f.predicate, &input, &lows) {
                    return refuse("a filter on a lowered value");
                }
                let new = Filter::try_new(f.predicate.clone(), Arc::new(input))?;
                Ok((LogicalPlan::Filter(new), lows))
            }
            LogicalPlan::Sort(sort) => {
                let (input, lows) = inputs.pop().unwrap();
                for s in &sort.expr {
                    if uses_lowered(&s.expr, &input, &lows)
                        && bare_column(&s.expr, &input).is_none()
                    {
                        return refuse("a computed sort key over a lowered value");
                    }
                }
                let new = plan.with_new_exprs(plan.expressions(), vec![input])?;
                Ok((new, lows))
            }
            LogicalPlan::Limit(_) | LogicalPlan::Distinct(Distinct::All(_)) => {
                let (input, lows) = inputs.pop().unwrap();
                if let LogicalPlan::Distinct(_) = plan {
                    if lows
                        .iter()
                        .flatten()
                        .any(|l| !matches!(l.kind, Kind::Row { .. }))
                    {
                        return refuse("DISTINCT over a lowered sum");
                    }
                }
                let new = plan.with_new_exprs(plan.expressions(), vec![input])?;
                Ok((new, lows))
            }
            LogicalPlan::Join(j) => {
                let (right, right_lows) = inputs.pop().unwrap();
                let (left, left_lows) = inputs.pop().unwrap();
                let left_width = left.schema().fields().len();
                if j.schema.fields().len()
                    != j.left.schema().fields().len() + j.right.schema().fields().len()
                {
                    if any_lowered {
                        return refuse("a semi, anti or mark join over a lowered value");
                    }
                }
                let lowered_columns: Vec<Column> = left_lows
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
                    if e.column_refs().iter().any(|c| lowered_columns.contains(c)) {
                        return refuse("a join condition on a lowered value");
                    }
                }
                let new = plan.with_new_exprs(plan.expressions(), vec![left, right])?;
                let mut lows = left_lows;
                if new.schema().fields().len() == left_width + right_lows.len() {
                    lows.extend(right_lows.into_iter().map(|l| {
                        l.map(|l| match l.kind {
                            Kind::Checked { row_bound, count } => Low {
                                kind: Kind::Checked {
                                    row_bound,
                                    count: count + left_width,
                                },
                                ..l
                            },
                            _ => l,
                        })
                    }));
                } else {
                    lows.resize(new.schema().fields().len(), None);
                }
                Ok((new, lows))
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
        node: usize,
        p: &Projection,
        input: LogicalPlan,
        lows: &[Option<Low>],
    ) -> Result<(LogicalPlan, Vec<Option<Low>>)> {
        let mut exprs = vec![];
        let mut out: Vec<Option<Low>> = vec![];
        // Counts of passed-through sums: input index -> output index.
        let mut counts: Vec<(usize, usize)> = vec![];
        for (i, e) in p.expr.iter().enumerate() {
            let (qualifier, field) = p.schema.qualified_field(i);
            let named = |e: Expr| e.alias_qualified(qualifier.cloned(), field.name());
            if let Some(index) = bare_column(e, &input) {
                if let Some(low) = lows.get(index).copied().flatten() {
                    exprs.push(named(column_at(&input, index)));
                    out.push(Some(low));
                    continue;
                }
                // A count column passed through by the original projection: keep its position.
                exprs.push(e.clone());
                out.push(None);
                counts.push((index, i));
                continue;
            }
            if let Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::Minus,
                right,
            }) = strip_alias(e)
            {
                let l = bare_column(left, &input).and_then(|i| lows.get(i).copied().flatten());
                let r = bare_column(right, &input).and_then(|i| lows.get(i).copied().flatten());
                if let (Some(l), Some(r)) = (l, r) {
                    match (l.kind, r.kind) {
                        (Kind::Checked { .. }, Kind::Checked { .. }) if l.scale == r.scale => {
                            exprs.push(named(strip_alias(e).clone()));
                            out.push(Some(Low {
                                scale: l.scale,
                                kind: Kind::Diff,
                            }));
                            continue;
                        }
                        _ => return refuse("arithmetic on lowered values other than SUM - SUM"),
                    }
                }
            }
            if uses_lowered(e, &input, lows) {
                return refuse("an expression over a lowered value");
            }
            let required = self.required.contains(&(node, i));
            if let Some((lowered, low)) = self.row(e, &input).filter(|_| required) {
                exprs.push(named(lowered));
                out.push(Some(low));
                continue;
            }
            exprs.push(e.clone());
            out.push(None);
        }
        // Each passed-through checked sum keeps its count.
        let width = exprs.len();
        for i in 0..width {
            if let Some(Low {
                scale,
                kind: Kind::Checked { row_bound, count },
            }) = out[i]
            {
                let _ = count;
                let index = bare_column(&p.expr[i], &input).unwrap();
                let Some(Low {
                    kind:
                        Kind::Checked {
                            count: input_count, ..
                        },
                    ..
                }) = lows[index]
                else {
                    unreachable!()
                };
                let position = match counts.iter().find(|(from, _)| *from == input_count) {
                    Some((_, to)) => *to,
                    None => {
                        exprs.push(column_at(&input, input_count));
                        out.push(None);
                        counts.push((input_count, exprs.len() - 1));
                        exprs.len() - 1
                    }
                };
                out[i] = Some(Low {
                    scale,
                    kind: Kind::Checked {
                        row_bound,
                        count: position,
                    },
                });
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
            .any(|g| matches!(g, Expr::GroupingSet(_)))
        {
            if lows.iter().any(Option::is_some) {
                return refuse("grouping sets over a lowered value");
            }
        }
        let mut group_expr = vec![];
        let mut out: Vec<Option<Low>> = vec![];
        for (i, key) in a.group_expr.iter().enumerate() {
            if let Some(index) = bare_column(key, &input) {
                if let Some(low) = lows.get(index).copied().flatten() {
                    if matches!(low.kind, Kind::Diff) {
                        return refuse("a key over a difference of sums");
                    }
                    if let Kind::Checked { .. } = low.kind {
                        // Its count is not kept: the key is K itself.
                        group_expr.push(key.clone());
                        out.push(Some(Low {
                            kind: Kind::Row { bound: SUM_LIMIT },
                            ..low
                        }));
                        continue;
                    }
                    group_expr.push(key.clone());
                    out.push(Some(low));
                    continue;
                }
            }
            if uses_lowered(key, &input, lows) {
                return refuse("a computed key over a lowered value");
            }
            let required = self.required.contains(&(node, i));
            if let Some((lowered, low)) = self.row(key, &input).filter(|_| required) {
                group_expr.push(lowered);
                out.push(Some(low));
                continue;
            }
            group_expr.push(key.clone());
            out.push(None);
        }
        let mut aggr_expr = vec![];
        // Per lowered sum: (its aggr index, count aggr index, row bound).
        let mut sums: Vec<(usize, usize, u128, u32)> = vec![];
        let mut extra = vec![];
        for (j, e) in a.aggr_expr.iter().enumerate() {
            let function = match strip_alias(e) {
                Expr::AggregateFunction(f) => Some(f),
                _ => None,
            };
            let argument_lowered = uses_lowered(e, &input, lows);
            let sum = function.filter(|f| is_plain_sum(f));
            match sum {
                Some(f) => {
                    let argument = &f.params.args[0];
                    let required = self.required.contains(&(node, a.group_expr.len() + j));
                    let lowered: Option<(Expr, Expr, u128, u32)> =
                        if let Some(index) = bare_column(argument, &input) {
                            match lows.get(index).copied().flatten() {
                                Some(Low {
                                    scale,
                                    kind: Kind::Row { bound },
                                }) => {
                                    let c = column_at(&input, index);
                                    Some((
                                        c.clone(),
                                        datafusion::functions_aggregate::expr_fn::count(c),
                                        bound,
                                        scale,
                                    ))
                                }
                                Some(Low {
                                    scale,
                                    kind: Kind::Checked { row_bound, count },
                                }) => Some((
                                    column_at(&input, index),
                                    datafusion::functions_aggregate::expr_fn::sum(column_at(
                                        &input, count,
                                    )),
                                    row_bound,
                                    scale,
                                )),
                                Some(Low {
                                    kind: Kind::Diff, ..
                                }) => {
                                    return refuse("a SUM of a difference of sums");
                                }
                                None => source(argument, &input, 0).filter(|_| required).map(|s| {
                                    let c = Expr::Column(
                                        source_column(argument, input.schema()).unwrap().clone(),
                                    );
                                    (
                                        scale(c.clone(), s.scale),
                                        datafusion::functions_aggregate::expr_fn::count(c),
                                        s.bound(),
                                        s.scale,
                                    )
                                }),
                            }
                        } else if argument_lowered {
                            return refuse("a SUM of an expression over a lowered value");
                        } else {
                            self.row(argument, &input)
                                .filter(|_| required)
                                .map(|(k, low)| {
                                    let Kind::Row { bound } = low.kind else {
                                        unreachable!()
                                    };
                                    (
                                        k.clone(),
                                        datafusion::functions_aggregate::expr_fn::count(k),
                                        bound,
                                        low.scale,
                                    )
                                })
                        };
                    match lowered {
                        Some((k, count, bound, s)) => {
                            aggr_expr.push(datafusion::functions_aggregate::expr_fn::sum(k));
                            let name = self.count_name();
                            extra.push(count.alias(name));
                            sums.push((j, a.aggr_expr.len() + extra.len() - 1, bound, s));
                        }
                        None => aggr_expr.push(e.clone()),
                    }
                }
                None => {
                    if argument_lowered {
                        return refuse("an aggregate other than SUM over a lowered value");
                    }
                    aggr_expr.push(e.clone());
                }
            }
        }
        let lowered_here = out.iter().any(Option::is_some) || !sums.is_empty();
        if !lowered_here {
            let new =
                Aggregate::try_new(Arc::new(input), a.group_expr.clone(), a.aggr_expr.clone())?;
            let width = new.schema.fields().len();
            return Ok((LogicalPlan::Aggregate(new), vec![None; width]));
        }
        let groups = group_expr.len();
        aggr_expr.extend(extra);
        let aggregate =
            LogicalPlan::Aggregate(Aggregate::try_new(Arc::new(input), group_expr, aggr_expr)?);
        // Names, qualifiers and the sum checks above the aggregate.
        let mut exprs = vec![];
        let mut lows_out: Vec<Option<Low>> = vec![];
        for (i, (qualifier, field)) in a.schema.iter().enumerate() {
            let column = column_at(&aggregate, i);
            let (value, low) = match i < groups {
                true => (column, out[i]),
                false => match sums.iter().find(|(j, ..)| *j == i - groups) {
                    Some((_, count, bound, s)) => {
                        let checked = call(
                            CHECKED_SUM,
                            vec![
                                column,
                                column_at(&aggregate, groups + count),
                                lit(count_limit(*bound)),
                            ],
                        );
                        let low = Low {
                            scale: *s,
                            kind: Kind::Checked {
                                row_bound: *bound,
                                count: a.schema.fields().len()
                                    + sums.iter().position(|x| x.1 == *count).unwrap(),
                            },
                        };
                        (checked, Some(low))
                    }
                    None => (column, None),
                },
            };
            exprs.push(value.alias_qualified(qualifier.cloned(), field.name()));
            lows_out.push(low);
        }
        for (_, count, _, _) in &sums {
            exprs.push(column_at(&aggregate, groups + count));
            lows_out.push(None);
        }
        let projection = Projection::try_new(exprs, Arc::new(aggregate))?;
        Ok((LogicalPlan::Projection(projection), lows_out))
    }
}

// ------------------------------------------------------------------------------------------------
// The functions (DataFusion evaluation for the test server; GQE evaluates them in eval.cpp).

/// One of [`SCALE`], [`UNSCALE`], [`CHECKED_SUM`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DecimalFunction {
    name: &'static str,
    signature: Signature,
}

impl DecimalFunction {
    pub fn new(name: &'static str) -> Self {
        let arity = if name == CHECKED_SUM { 3 } else { 2 };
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

/// K = round(x * 10^s) of a FLOAT64 stored DECIMAL, as GQE computes it (round half away from
/// zero of the product, both IEEE operations).
pub fn scale_float64(x: f64, s: u32) -> f64 {
    (x * 10f64.powi(s as i32)).round()
}

impl ScalarUDFImpl for DecimalFunction {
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
            UNSCALE => DataType::Float64,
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
            SCALE => {
                let s = u32::try_from(parameter(&args.args[1])?).unwrap_or(u32::MAX);
                if s > SOURCE_DIGITS {
                    return exec_err!("{SCALE}: scale {s} out of range");
                }
                let out: Int64Array = match arrays[0].data_type() {
                    DataType::Float64 => {
                        let x = arrays[0].as_any().downcast_ref::<Float64Array>().unwrap();
                        x.iter()
                            .map(|v| v.map(|v| scale_float64(v, s) as i64))
                            .collect()
                    }
                    DataType::Decimal128(_, ds) => {
                        let ds = *ds as i64;
                        let x = arrays[0]
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .unwrap();
                        let mut values = Vec::with_capacity(x.len());
                        for v in x.iter() {
                            values.push(match v {
                                None => None,
                                Some(v) => {
                                    let shift = ds - i64::from(s);
                                    let k = if shift >= 0 {
                                        let f = 10i128.pow(shift as u32);
                                        if v % f != 0 {
                                            return exec_err!(
                                                "{SCALE}: {v} is not exact at scale {s}"
                                            );
                                        }
                                        v / f
                                    } else {
                                        v * 10i128.pow((-shift) as u32)
                                    };
                                    Some(i64::try_from(k).map_err(|_| {
                                        datafusion::common::DataFusionError::Execution(format!(
                                            "{SCALE}: {k} beyond BIGINT"
                                        ))
                                    })?)
                                }
                            });
                        }
                        values.into_iter().collect()
                    }
                    t => return exec_err!("{SCALE} of {t}"),
                };
                Ok(ColumnarValue::Array(Arc::new(out)))
            }
            UNSCALE => {
                let s = parameter(&args.args[1])?;
                let k = arrays[0]
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion::common::DataFusionError::Execution(format!(
                            "{UNSCALE} of a non-BIGINT"
                        ))
                    })?;
                if k.iter()
                    .flatten()
                    .any(|k| k.unsigned_abs() > UNSCALE_LIMIT as u64)
                {
                    return exec_err!(
                        "GQE: a DECIMAL value beyond 2^53 scaled units has no exact DOUBLE"
                    );
                }
                let factor = 10f64.powi(s as i32);
                let out: Float64Array = k.iter().map(|v| v.map(|v| v as f64 / factor)).collect();
                Ok(ColumnarValue::Array(Arc::new(out)))
            }
            _ => {
                let limit = parameter(&args.args[2])?;
                let count = arrays[1]
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion::common::DataFusionError::Execution(format!(
                            "{CHECKED_SUM} count"
                        ))
                    })?;
                if count.iter().flatten().any(|c| c > limit) {
                    return exec_err!(
                        "GQE: a DECIMAL sum outside the exact INT64 range (more than {limit} values \
                         in a group)"
                    );
                }
                Ok(ColumnarValue::Array(arrays[0].clone()))
            }
        }
    }
}

/// The three functions, for `functions::register_gqe_functions`.
pub fn decimal_udfs() -> Vec<ScalarUDF> {
    [SCALE, UNSCALE, CHECKED_SUM]
        .into_iter()
        .map(|n| ScalarUDF::new_from_impl(DecimalFunction::new(n)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// K = A for every stored DECIMAL(15, s) at the extremes and near halves (the FLOAT64 form of
    /// the proof in the module documentation).
    #[test]
    fn scaling_recovers_the_integer() {
        for s in 0..=15u32 {
            for a in [
                0i64,
                1,
                -1,
                5,
                -5,
                999_999_999_999_999,
                -999_999_999_999_999,
                999_999_999_999_998,
                123_456_789_012_345,
                -500_000_000_000_001,
            ] {
                let x = a as f64 / 10f64.powi(s as i32); // RN(A / 10^s), the loader's cast
                assert_eq!(scale_float64(x, s) as i64, a, "A={a} s={s}");
            }
        }
    }

    #[test]
    fn count_limits_are_exact() {
        let b = 999_999_999_999_999u128;
        let l = count_limit(b) as u128;
        assert!(l * b <= SUM_LIMIT && (l + 1) * b > SUM_LIMIT);
        assert_eq!(l, 4611);
        assert_eq!(count_limit(0), i64::MAX);
        assert_eq!(count_limit(1), i64::try_from(SUM_LIMIT).unwrap());
    }

    #[test]
    fn written_numerics() {
        let of = |sql: &str| {
            let statements = crate::validate::parse_sql(
                &datafusion::common::config::ConfigOptions::default(),
                sql,
            )
            .unwrap();
            WrittenNumerics::of(&statements[0]).exact
        };
        assert!(of("SELECT coalesce(x, 0.0) FROM t ORDER BY 1 DESC"));
        assert!(!of("SELECT coalesce(x, 0.0e0) FROM t"));
        assert!(!of("SELECT coalesce(x, NULL::DOUBLE) FROM t"));
        assert!(!of("SELECT coalesce(x, CAST(0 AS REAL)) FROM t"));
        assert!(!of("SELECT x FROM t ORDER BY x DESC NULLS LAST"));
    }
}
