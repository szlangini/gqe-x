// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Policies for newly supported plan shapes (experiment/design/NUMERIC-DOMAIN-POLICY.md).
//!
//! A fix that lets GQE execute a new shape (a computed sort key, a FULL OUTER join, `round`, a
//! partition-only AVG/MIN/MAX window) must not expose a value that GQE computes in another
//! numeric domain than DuckDB (KNOWN-GQE-LIMITS B-28). Each such fix has a [`Policy`], decided
//! once per query and never inside the plan, by a positive whitelist: a candidate is accepted
//! only if its whole lineage, in the written and in the coerced plan, lies in a small closed
//! grammar sized to the targets (Prod-DS query_84, query_27, query_88, SNB bi-2a/2b, bi-8a/8b).
//!
//! The grammar (r4, after Codex framework r3):
//!
//! - **Sources.** A column of a load-manifest table whose manifest source, load rule and GQE type
//!   ([`SOURCE_TYPE_KEY`], [`LOAD_RULE_KEY`], [`GQE_TYPE_KEY`], never the type the server
//!   advertises) and planning type agree: TINYINT to BIGINT and UTINYINT to UINTEGER planned as
//!   exactly that integer type; DOUBLE; DATE; TIMESTAMP (rule L2); VARCHAR; and DECIMAL(p, s)
//!   with 0 <= s <= p <= 15, rule L1, stored as FLOAT64 (a stored DECIMAL, accepted only where
//!   the policy accepts it: Round and WindowArgument). A query any of whose relations is not a
//!   scan of such a table (VALUES, a FROM-less SELECT, a table without the manifest) has every
//!   policy off.
//! - **Operators.** `+` and `-` of integers (no literals; an overflow of these over SUM or COUNT
//!   wraps in INT64 where DuckDB widens, which is the base SUM's INT64 domain, class B); `/` of
//!   DOUBLE values; `CAST(<numeric> AS DOUBLE)`. No other operator or cast.
//! - **Aggregates and window values** (without DISTINCT, FILTER, ORDER BY or a null treatment;
//!   windows partition-only): COUNT, and (F26) `COUNT(DISTINCT <key>)` as an exact INT64 that is
//!   never cast; SUM of integers or stored DECIMALs; MIN and MAX; AVG of
//!   stored DECIMALs, whose result is a DOUBLE (with the stored-DECIMAL provenance). A DOUBLE
//!   result of an aggregate is not summed, rounded or used as a key. The GROUP BY keys of every
//!   aggregate, the PARTITION BY keys of every window and the columns of every DISTINCT that a
//!   value passes through are keys themselves: integer, DATE, TIMESTAMP or VARCHAR values of the
//!   grammar, without stored DECIMALs.
//! - **Functions.** `abs` of an integer; `coalesce` of values of one kind (integer literals only
//!   among integers).
//! - **CASE** with one `WHEN`, no operand, branches of one kind (NULL, or integer literals of an
//!   integer CASE) and the predicate `<VARCHAR> = | <> '<text>'`, `<value> IS [NOT] NULL`, or a
//!   comparison of a DATE or TIMESTAMP value with `DATE '<yyyy-mm-dd>' +|- INTERVAL`, where every
//!   interval of the statement is written as `INTERVAL '<n> day[s]'` or `INTERVAL <n> DAY`
//!   ([`WrittenIntervals`], checked on the SQL text). The predicate's provenance (a stored
//!   DECIMAL tested for NULL) is the CASE's provenance; COUNT keeps its argument's.
//! - **round** with literal integer places within INTEGER (in the coerced plan also the
//!   analyzer's cast of that literal to INTEGER).
//!
//! Policies: a computed sort key, a FULL join operand and a window partition key must be a key;
//! `round` takes a DOUBLE value (stored DECIMALs accepted, no DOUBLE aggregate); a new window is
//! AVG of a stored DECIMAL or MIN/MAX of an integer or a stored DECIMAL (no DOUBLE: NaN, -0.0
//! and infinities order and compare differently, r4).
//!
//! 1. [`decide`], on the written and the coerced plan: every candidate of an active policy in the
//!    query, including those the optimizer will remove, must be in the grammar in both plans.
//!    Any candidate outside it turns its policy off for the whole query; a query without the
//!    manifest or beyond the budget turns every policy off.
//! 2. [`check_shapes`], on the plan after timestamp lowering: a surviving new shape of a policy
//!    that is off fails the query with the reason (the base engine fails on it too). It traces
//!    nothing and has no budget: a query whose new shapes the optimizer or the lowering reduced
//!    to base shapes (a bare-column sort key, a FULL join turned INNER, a folded `round`, a pruned
//!    window) plans as on the base, also when its verification was exhausted.
//!
//! One budget of [`MAX_VISITS`] per query charges every plan node, expression node, alternative,
//! join conjunct and plan column of both phases, and [`MAX_DEPTH`] bounds the plan and expression
//! nesting together. Every diagnostic is rendered by a bounded renderer, suffix included.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use datafusion::arrow::datatypes::{DataType, Field, TimeUnit};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, JoinType, Result, ScalarValue, plan_err};
use datafusion::logical_expr::expr::WindowFunction;
use datafusion::logical_expr::{BinaryExpr, Case, Expr, ExprSchemable, LogicalPlan, Operator};

/// A newly supported shape and the values it accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    /// F9: computed sort keys that are grammar keys (integers, DATE, TIMESTAMP, VARCHAR).
    SortKey,
    /// F9: FULL OUTER joins on equalities of grammar keys (integers, DATE, TIMESTAMP, VARCHAR).
    FullJoin,
    /// F13: `round` of DOUBLE grammar values (stored DECIMALs accepted) with literal places.
    Round,
    /// F4'a: partition-only AVG (of stored DECIMALs) and MIN/MAX (of integers or stored DECIMALs)
    /// windows.
    WindowArgument,
    /// F4'a: partition keys of partition-only AVG/MIN/MAX windows (grammar keys).
    WindowKey,
    /// F17: `MIN`/`MAX` of one bare VARCHAR column over the whole input, `OVER ()` (Prod-DS
    /// query_30), decided with WindowArgument: it only widens what WindowArgument admits.
    StringWindow,
    /// F17: `nullif` in Prod-DS query_40's shape only: `CAST(NULLIF(CAST(<COUNT> AS DECIMAL(p, s)),
    /// 0) AS DOUBLE)`; F30 (Prod-DS query_76): also `CAST(NULLIF(x, 0) AS DOUBLE)` of an exact
    /// DECIMAL x (a stored DECIMAL or its MIN/MAX).
    NullIf,
    /// F19a: RANK over keys, ROW_NUMBER over keys (unique on the GPU), and LAG with the implicit
    /// offset 1 of one of the two DOUBLE forms of the trading queries, each with ORDER BY.
    OrderedWindow,
    /// F19a: `ln` of the DOUBLE forms of the trading queries (a manifest DOUBLE column, the
    /// midpoint of two, or an admitted LAG of either).
    Ln,
    /// F19a: STDDEV (STDDEV_SAMP) of a DOUBLE log return of the trading queries, grouped by keys.
    Stddev,
    /// F34: running SUM, MIN and MAX windows (`UNBOUNDED PRECEDING` to `CURRENT ROW`) of integers,
    /// of exact DECIMAL sums (crate::rank's lowering) and, for MIN and MAX, of DATE and TIMESTAMP
    /// values, partitioned and ordered by keys.
    RunningWindow,
}

impl Policy {
    /// Every policy.
    pub const ALL: [Policy; 11] = [
        Policy::SortKey,
        Policy::FullJoin,
        Policy::Round,
        Policy::WindowArgument,
        Policy::WindowKey,
        Policy::StringWindow,
        Policy::NullIf,
        Policy::OrderedWindow,
        Policy::Ln,
        Policy::Stddev,
        Policy::RunningWindow,
    ];
}

/// The policies that the planner enforces. The policy framework activates none; each fix that
/// adds a shape activates its policy with the shape: F13 (`round` on the GPU) activates Round,
/// F4'a (partition-only AVG/MIN/MAX windows) WindowArgument and WindowKey, F9 (computed sort keys,
/// FULL OUTER joins) SortKey and FullJoin, F17 (`MIN`/`MAX(<VARCHAR column>) OVER ()`, `nullif`)
/// StringWindow and NullIf, F19a (ordered RANK/ROW_NUMBER/LAG windows, `ln`, STDDEV)
/// OrderedWindow, Ln and Stddev, F34 (running SUM/MIN/MAX windows) RunningWindow.
const ACTIVE: &[Policy] = &Policy::ALL;

#[cfg(test)]
thread_local! {
    /// Policies that a test activates on its thread ([`with_policies`]).
    static TEST_POLICIES: std::cell::RefCell<Option<Vec<Policy>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `f` with `policies` active on this thread (planning runs on the calling thread).
#[cfg(test)]
pub(crate) fn with_policies<R>(policies: &[Policy], f: impl FnOnce() -> R) -> R {
    let previous = TEST_POLICIES.with(|p| p.replace(Some(policies.to_vec())));
    let result = f();
    TEST_POLICIES.with(|p| *p.borrow_mut() = previous);
    result
}

fn active(policy: Policy) -> bool {
    #[cfg(test)]
    if let Some(active) = TEST_POLICIES.with(|p| p.borrow().clone()) {
        return active.contains(&policy);
    }
    ACTIVE.contains(&policy)
}

/// F34: whether the RunningWindow policy is active (`validate::gqe_plan` then refuses a running
/// window of a DOUBLE or DECIMAL value that the lowering left).
pub fn running_windows_active() -> bool {
    active(Policy::RunningWindow)
}

/// Whether any policy is active (otherwise `validate::gqe_plan` plans exactly as the base).
pub fn any_active() -> bool {
    Policy::ALL.iter().any(|p| active(*p))
}

// ------------------------------------------------------------------------------------------------
// Bounded diagnostics.

/// The most characters of a value that a diagnostic shows, suffix included (Codex framework r1
/// #6).
const SHOWN: usize = 200;

/// The most characters of any diagnostic, suffix included (Codex framework r2 #8, r3).
const REASON: usize = 600;

/// The suffix of a cut diagnostic.
const CUT: &str = " ...";

/// The deepest expression that [`render`] renders.
const RENDER_DEPTH: usize = 16;

/// A `fmt::Write` that keeps at most `limit` characters including [`CUT`], and then stops the
/// formatter.
struct Bounded {
    text: String,
    limit: usize,
    cut: bool,
}

impl Bounded {
    fn new(limit: usize) -> Bounded {
        Bounded {
            text: String::new(),
            limit,
            cut: false,
        }
    }

    fn finish(mut self) -> String {
        if self.cut {
            self.text.push_str(CUT);
        }
        self.text
    }
}

impl std::fmt::Write for Bounded {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.cut {
            return Err(std::fmt::Error);
        }
        let room = self.limit.saturating_sub(CUT.len() + self.text.len());
        if s.len() <= room {
            self.text.push_str(s);
            return Ok(());
        }
        let mut end = room;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        self.text.push_str(&s[..end]);
        self.cut = true;
        Err(std::fmt::Error)
    }
}

fn bounded(args: std::fmt::Arguments<'_>, limit: usize) -> String {
    let mut out = Bounded::new(limit);
    let _ = out.write_fmt(args);
    out.finish()
}

/// A short value (a name, a type) displayed, cut after [`SHOWN`] characters.
fn show(value: &impl std::fmt::Display) -> String {
    bounded(format_args!("{value}"), SHOWN)
}

/// `e` rendered by the bounded renderer: at most [`SHOWN`] characters and [`RENDER_DEPTH`]
/// levels, without DataFusion's `Display` of nested expressions (which formats every argument
/// before it writes, Codex framework r3).
fn render(e: &Expr) -> String {
    let mut out = Bounded::new(SHOWN);
    put(e, &mut out, 0);
    out.finish()
}

fn put(e: &Expr, out: &mut Bounded, depth: usize) {
    if out.cut {
        return;
    }
    if depth > RENDER_DEPTH {
        let _ = out.write_str("...");
        return;
    }
    let list = |args: &[Expr], out: &mut Bounded| {
        for (i, arg) in args.iter().enumerate() {
            if out.cut {
                return;
            }
            if i > 0 {
                let _ = out.write_str(", ");
            }
            put(arg, out, depth + 1);
        }
    };
    let _ = match e {
        Expr::Column(column) => {
            if let Some(relation) = &column.relation {
                let _ = write!(out, "{}.", relation.table());
            }
            out.write_str(&column.name)
        }
        Expr::Literal(value, _) => match value {
            ScalarValue::Utf8(Some(s))
            | ScalarValue::Utf8View(Some(s))
            | ScalarValue::LargeUtf8(Some(s)) => write!(out, "'{s}'"),
            v if v.data_type().is_nested()
                || matches!(
                    v,
                    ScalarValue::Binary(_)
                        | ScalarValue::LargeBinary(_)
                        | ScalarValue::BinaryView(_)
                        | ScalarValue::FixedSizeBinary(..)
                ) =>
            {
                write!(out, "<{} literal>", v.data_type())
            }
            v => write!(out, "{v}"),
        },
        Expr::Alias(alias) => {
            put(&alias.expr, out, depth + 1);
            write!(out, " AS {}", alias.name)
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            let _ = out.write_str("(");
            put(left, out, depth + 1);
            let _ = write!(out, " {op} ");
            put(right, out, depth + 1);
            out.write_str(")")
        }
        Expr::Cast(cast) => {
            let _ = out.write_str("CAST(");
            put(&cast.expr, out, depth + 1);
            write!(out, " AS {})", cast.data_type)
        }
        Expr::TryCast(cast) => {
            let _ = out.write_str("TRY_CAST(");
            put(&cast.expr, out, depth + 1);
            write!(out, " AS {})", cast.data_type)
        }
        Expr::ScalarFunction(function) => {
            let _ = write!(out, "{}(", function.name());
            list(&function.args, out);
            out.write_str(")")
        }
        Expr::AggregateFunction(function) => {
            let _ = write!(out, "{}(", function.func.name());
            list(&function.params.args, out);
            out.write_str(")")
        }
        Expr::WindowFunction(function) => {
            let _ = write!(out, "{}(", function.fun.name());
            list(&function.params.args, out);
            let _ = out.write_str(") OVER (PARTITION BY ");
            list(&function.params.partition_by, out);
            out.write_str(")")
        }
        Expr::Case(case) => {
            let _ = out.write_str("CASE");
            for (when, then) in &case.when_then_expr {
                if out.cut {
                    break;
                }
                let _ = out.write_str(" WHEN ");
                put(when, out, depth + 1);
                let _ = out.write_str(" THEN ");
                put(then, out, depth + 1);
            }
            if let Some(otherwise) = &case.else_expr {
                let _ = out.write_str(" ELSE ");
                put(otherwise, out, depth + 1);
            }
            out.write_str(" END")
        }
        Expr::IsNull(value) => {
            put(value, out, depth + 1);
            out.write_str(" IS NULL")
        }
        Expr::IsNotNull(value) => {
            put(value, out, depth + 1);
            out.write_str(" IS NOT NULL")
        }
        Expr::Not(value) => {
            let _ = out.write_str("NOT ");
            put(value, out, depth + 1);
            Ok(())
        }
        Expr::Negative(value) => {
            let _ = out.write_str("-");
            put(value, out, depth + 1);
            Ok(())
        }
        other => write!(out, "<{}>", other.variant_name()),
    };
}

/// The kind of a plan node, for diagnostics (never its expressions).
fn node_name(plan: &LogicalPlan) -> &'static str {
    match plan {
        LogicalPlan::Projection(_) => "projection",
        LogicalPlan::Filter(_) => "filter",
        LogicalPlan::Window(_) => "window",
        LogicalPlan::Aggregate(_) => "aggregate",
        LogicalPlan::Sort(_) => "sort",
        LogicalPlan::Join(_) => "join",
        LogicalPlan::Repartition(_) => "repartition",
        LogicalPlan::Union(_) => "union",
        LogicalPlan::TableScan(_) => "table scan",
        LogicalPlan::EmptyRelation(_) => "FROM-less relation",
        LogicalPlan::Subquery(_) => "subquery",
        LogicalPlan::SubqueryAlias(_) => "subquery alias",
        LogicalPlan::Limit(_) => "limit",
        LogicalPlan::Values(_) => "VALUES",
        LogicalPlan::Distinct(_) => "DISTINCT",
        LogicalPlan::Unnest(_) => "unnest",
        LogicalPlan::RecursiveQuery(_) => "recursive query",
        _ => "plan",
    }
}

/// Every diagnostic is built with `why!`: at most [`REASON`] characters, suffix included.
macro_rules! why {
    ($($arg:tt)*) => {
        bounded(format_args!($($arg)*), REASON)
    };
}

// ------------------------------------------------------------------------------------------------
// The intervals of the statement.

/// Whether every interval of the SQL statement is written as whole days, `INTERVAL '<n> day[s]'`
/// or `INTERVAL <n> DAY` with at most six digits (Codex framework r3: `INTERVAL '0.5' MONTH`
/// reaches the plan as 15 days, DuckDB adds nothing). Attached to the planned DataFrame's session
/// by `validate::plan_statement`; without it no interval is verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WrittenIntervals {
    /// Every interval of the statement is whole days.
    pub whole_days: bool,
}

impl WrittenIntervals {
    /// The intervals of `statement`.
    pub fn of(statement: &datafusion::sql::sqlparser::ast::Statement) -> WrittenIntervals {
        use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, visit_expressions};
        use std::ops::ControlFlow;
        let found = visit_expressions(statement, |expr| match expr {
            SqlExpr::Interval(interval) if !whole_day_interval(interval) => ControlFlow::Break(()),
            // '1 day'::INTERVAL and INTERVAL-typed strings: not the written form.
            SqlExpr::Cast { data_type, .. }
                if data_type
                    .to_string()
                    .to_ascii_uppercase()
                    .contains("INTERVAL") =>
            {
                ControlFlow::Break(())
            }
            SqlExpr::TypedString(typed)
                if typed
                    .data_type
                    .to_string()
                    .to_ascii_uppercase()
                    .contains("INTERVAL") =>
            {
                ControlFlow::Break(())
            }
            _ => ControlFlow::Continue(()),
        });
        WrittenIntervals {
            whole_days: found.is_continue(),
        }
    }
}

/// One to six digits.
fn day_count(text: &str) -> bool {
    (1..=6).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_digit())
}

fn whole_day_interval(interval: &datafusion::sql::sqlparser::ast::Interval) -> bool {
    use datafusion::sql::sqlparser::ast::{DateTimeField, Expr as SqlExpr, Value};
    if interval.leading_precision.is_some()
        || interval.last_field.is_some()
        || interval.fractional_seconds_precision.is_some()
    {
        return false;
    }
    let SqlExpr::Value(value) = interval.value.as_ref() else {
        return false;
    };
    match (&value.value, &interval.leading_field) {
        (Value::SingleQuotedString(text), None) => text.split_once(' ').is_some_and(|(n, unit)| {
            day_count(n) && matches!(unit, "day" | "days" | "DAY" | "DAYS")
        }),
        (Value::SingleQuotedString(n) | Value::Number(n, false), Some(DateTimeField::Day)) => {
            day_count(n)
        }
        _ => false,
    }
}

// ------------------------------------------------------------------------------------------------
// The grammar.

/// The deepest plan and expression nesting (together) that the guard follows. F27-U: 512 (was
/// 256). A key of SNB bi-20's DISTINCT ON reaches depth 256 through the recursive CTE (the static
/// and recursive terms, the toExplore and found subqueries, the distinct keys), its shape over the
/// TPC-H nations 257. The tracer's stack grows by about 370 bytes per level (95 KB at depth 257,
/// release build), about 190 KB at 512, far below a 2 MiB thread stack.
const MAX_DEPTH: usize = 512;

/// The visits of one query: plan nodes, expression nodes, alternatives, join conjuncts and plan
/// columns of both phases.
const MAX_VISITS: usize = 100_000;

/// The largest DECIMAL precision whose values GQE's FLOAT64 storage holds exactly.
const STORED_DECIMAL_DIGITS: u32 = 15;

/// Field metadata of the planning schema: the load manifest's source type (`duckdb_type`) of the
/// column ([`crate::l2::L2Types`]).
pub const SOURCE_TYPE_KEY: &str = "gqe_x.source_type";

/// Field metadata: the column's load rule in the manifest (`L1`, `L2`, `L3` or `none`).
pub const LOAD_RULE_KEY: &str = "gqe_x.load_rule";

/// Field metadata: the column's GQE type in the manifest (`gqe_type`).
pub const GQE_TYPE_KEY: &str = "gqe_x.gqe_type";

/// What a grammar value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Integer,
    Double,
    /// A loader-converted DECIMAL of at most 15 digits (FLOAT64 in GQE), or a SUM, MIN or MAX of
    /// one.
    Decimal,
    Date,
    Timestamp,
    /// F44a: a rule-L2 `TIMESTAMP WITH TIME ZONE` column, stored as BIGINT microseconds since
    /// 1970-01-01 UTC. Equality and order of DuckDB's TIMESTAMPTZ compare the instants, whatever
    /// the session time zone, so it is a key; nothing else (its DATE parts and arithmetic depend
    /// on the session time zone).
    TimestampTz,
    Varchar,
}

/// A grammar value: its class, whether its lineage holds a stored DECIMAL, and whether it holds
/// a DOUBLE result of an aggregate (which depends on the order of the rows, Codex framework r3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Value {
    class: Class,
    stored: bool,
    float_aggregate: bool,
    /// The engine's integer type of an integer value ([`integer_type`]), 0 for other classes.
    integer: u8,
    /// F26: whether a COUNT(DISTINCT) is in the lineage; it is admitted only as an exact INT64,
    /// never cast.
    distinct_count: bool,
    /// F27b: whether a DOUBLE aggregate other than MIN or MAX is in the lineage. MIN and MAX of
    /// DOUBLE values pick one of the values: they differ from DuckDB's at most in the sign of a
    /// zero (which compares equal) or on a NaN (class B, as in every comparison).
    inexact: bool,
    /// F27e: whether a SUM of integers is in the lineage of this integer, which DuckDB types as
    /// HUGEINT (also coalesce, CASE and + or - over one): DuckDB cannot overflow adding a literal
    /// to it, and GQE's INT64 overflows only near the INT64 bounds, the base SUM's domain (class B).
    hugeint: bool,
}

/// INT64, the engine's type of integer `+`, `-`, SUM and COUNT (binary_op.cpp).
const INT64: u8 = 64;

/// An integer type as bits, with 0x80 for an unsigned type; 0 if `t` is not an integer type.
fn integer_type(t: &DataType) -> u8 {
    match t {
        DataType::Int8 => 8,
        DataType::Int16 => 16,
        DataType::Int32 => 32,
        DataType::Int64 => 64,
        DataType::UInt8 => 0x80 | 8,
        DataType::UInt16 => 0x80 | 16,
        DataType::UInt32 => 0x80 | 32,
        DataType::UInt64 => 0x80 | 64,
        _ => 0,
    }
}

/// F24: `e` over `plan` is a bare column (through aliases) whose planned type is a signed or
/// unsigned integer of at most 32 bits, which BIGINT holds exactly.
fn widened_column(e: &Expr, plan: &LogicalPlan) -> bool {
    let mut e = e;
    while let Expr::Alias(alias) = e {
        e = &alias.expr;
    }
    matches!(e, Expr::Column(_))
        && matches!(e.get_type(plan.schema()), Ok(t) if is_narrow(integer_type(&t)))
}

/// An integer type narrower than INT64 ([`integer_type`]), whose sum the analyzer widens.
fn is_narrow(integer: u8) -> bool {
    matches!(integer, 8 | 16 | 32 | 0x88 | 0x90 | 0xa0)
}

impl Value {
    fn of(class: Class) -> Value {
        Value {
            class,
            stored: class == Class::Decimal,
            float_aggregate: false,
            integer: if class == Class::Integer { INT64 } else { 0 },
            distinct_count: false,
            inexact: false,
            hugeint: false,
        }
    }

    /// An integer value of the engine's integer type `integer`.
    fn integer(integer: u8) -> Value {
        Value {
            integer,
            ..Value::of(Class::Integer)
        }
    }

    /// This value's class and type with the provenance of both.
    fn with(self, other: Value) -> Value {
        Value {
            stored: self.stored || other.stored,
            float_aggregate: self.float_aggregate || other.float_aggregate,
            distinct_count: self.distinct_count || other.distinct_count,
            inexact: self.inexact || other.inexact,
            // Only an integer is a HUGEINT (a DOUBLE of a SUM is a DOUBLE).
            hugeint: (self.hugeint || other.hugeint) && self.class == Class::Integer,
            ..self
        }
    }

    /// The same class, and for integers the same engine type (a CASE or coalesce of INT32 and
    /// INT64 alternatives fails in the engine, Codex framework r4).
    fn same_kind(self, other: Value) -> bool {
        self.class == other.class && self.integer == other.integer
    }

    /// A key: an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL or a DOUBLE
    /// aggregate in its lineage.
    fn is_key(self) -> bool {
        use Class::*;
        !self.stored
            && !self.float_aggregate
            && matches!(self.class, Integer | Date | Timestamp | TimestampTz | Varchar)
    }
}

/// The plan a candidate is checked in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Phase {
    /// As written in the SQL: every cast is explicit.
    Written,
    /// After the analyzer: also its coercions.
    Coerced,
}

/// `DECIMAL(p,s)` / `NUMERIC(p,s)` fully parsed, or `None`.
pub(crate) fn decimal_type(name: &str) -> Option<(u32, u32)> {
    let name = name.trim();
    let rest = name
        .strip_prefix("DECIMAL")
        .or_else(|| name.strip_prefix("NUMERIC"))?;
    let inner = rest.strip_prefix('(')?.strip_suffix(')')?;
    let (p, s) = inner.split_once(',')?;
    let digits = |t: &str| {
        let t = t.trim();
        (!t.is_empty() && t.len() <= 3 && t.bytes().all(|b| b.is_ascii_digit()))
            .then(|| t.parse::<u32>().ok())
            .flatten()
    };
    Some((digits(p)?, digits(s)?))
}

/// The class of a source column, from its manifest metadata and its planning type, which must
/// agree (Codex framework r3).
fn source_value(field: &Field) -> Result<Value, String> {
    let metadata = field.metadata();
    let (Some(source), Some(rule), Some(gqe)) = (
        metadata.get(SOURCE_TYPE_KEY),
        metadata.get(LOAD_RULE_KEY),
        metadata.get(GQE_TYPE_KEY),
    ) else {
        return Err(why!(
            "the column {} without a source type in the load manifest",
            show(&field.name())
        ));
    };
    let t = field.data_type();
    // GQE stores DOUBLE and rule-L1 DECIMAL columns as FLOAT64 and the server advertises them as
    // DECIMAL(15, 2).
    let float64 = *t == DataType::Float64 || *t == DataType::Decimal128(15, 2);
    let integer = match source.as_str() {
        "TINYINT" => Some(DataType::Int8),
        "SMALLINT" => Some(DataType::Int16),
        "INTEGER" => Some(DataType::Int32),
        "BIGINT" => Some(DataType::Int64),
        "UTINYINT" => Some(DataType::UInt8),
        "USMALLINT" => Some(DataType::UInt16),
        "UINTEGER" => Some(DataType::UInt32),
        _ => None,
    };
    let class = match (source.as_str(), rule.as_str(), gqe.as_str()) {
        (s, "none", g) if integer.as_ref() == Some(t) && g == s => {
            return Ok(Value::integer(integer_type(t)));
        }
        ("DOUBLE", "none", "DOUBLE") if float64 => Class::Double,
        ("DATE", "none", "DATE") if *t == DataType::Date32 => Class::Date,
        ("TIMESTAMP", "L2", "BIGINT") if *t == DataType::Timestamp(TimeUnit::Microsecond, None) => {
            Class::Timestamp
        }
        ("TIMESTAMP WITH TIME ZONE" | "TIMESTAMPTZ", "L2", "BIGINT")
            if *t == DataType::Timestamp(TimeUnit::Microsecond, Some(crate::l2::UTC.into())) =>
        {
            Class::TimestampTz
        }
        ("VARCHAR", "none", "VARCHAR")
            if matches!(t, DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8) =>
        {
            Class::Varchar
        }
        (s, "L1", "DOUBLE")
            if float64
                && decimal_type(s)
                    .is_some_and(|(p, s)| 1 <= p && s <= p && p <= STORED_DECIMAL_DIGITS) =>
        {
            Class::Decimal
        }
        _ => {
            return Err(why!(
                "the column {} of source type {} (rule {}, GQE type {}, planned as {t})",
                show(&field.name()),
                show(source),
                show(rule),
                show(gqe)
            ));
        }
    };
    Ok(Value::of(class))
}

/// F27b: the value of a literal source column: a non-NULL BOOLEAN literal (a truth value), an
/// integer literal of its type, or an integer literal cast to an integer type that holds it or to
/// DOUBLE (exactly, below 2^53).
fn literal_source(e: &Expr) -> Option<Value> {
    match e {
        Expr::Literal(ScalarValue::Boolean(Some(_)), _) => Some(Value::integer(INT64)),
        Expr::Literal(v, _) if integer_type(&v.data_type()) != 0 && !v.is_null() => {
            Some(Value::integer(integer_type(&v.data_type())))
        }
        Expr::Cast(cast) => {
            let Expr::Literal(literal, _) = cast.expr.as_ref() else {
                return None;
            };
            if integer_type(&literal.data_type()) == 0 || literal.is_null() {
                return None;
            }
            let ScalarValue::Int64(Some(v)) = literal.cast_to(&DataType::Int64).ok()? else {
                return None;
            };
            match &cast.data_type {
                DataType::Float64 if v.unsigned_abs() < (1u64 << 53) => Some(Value::of(Class::Double)),
                t if integer_type(t) != 0 => {
                    let back = ScalarValue::Int64(Some(v)).cast_to(t).ok()?;
                    (back.to_string() == v.to_string()).then(|| Value::integer(integer_type(t)))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// An integer literal without a cast.
fn integer_literal(value: &Expr) -> Option<i64> {
    match value {
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Some(*v),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Some(i64::from(*v)),
        Expr::Literal(ScalarValue::Int16(Some(v)), _) => Some(i64::from(*v)),
        Expr::Literal(ScalarValue::Int8(Some(v)), _) => Some(i64::from(*v)),
        _ => None,
    }
}

/// The type of a NULL: `Some(None)` for an untyped NULL, `Some(Some(t))` for a NULL of type `t`
/// (a typed NULL literal or `CAST(NULL AS t)`), `None` if `value` is not a NULL.
fn null_type(value: &Expr) -> Option<Option<DataType>> {
    match value {
        Expr::Literal(ScalarValue::Null, _) => Some(None),
        Expr::Literal(v, _) if v.is_null() => Some(Some(v.data_type())),
        Expr::Cast(cast) => match cast.expr.as_ref() {
            Expr::Literal(v, _) if v.is_null() => Some(Some(cast.data_type.clone())),
            _ => None,
        },
        _ => None,
    }
}

fn string_literal(value: &Expr) -> bool {
    matches!(
        value,
        Expr::Literal(
            ScalarValue::Utf8(Some(_))
                | ScalarValue::Utf8View(Some(_))
                | ScalarValue::LargeUtf8(Some(_)),
            _
        )
    )
}

/// F43d: whether the arguments after the input of `regexp_replace` (as written) or of
/// [`crate::regexp::REGEXP_REPLACE`] (as lowered, which only the lowering of the grammar makes)
/// are F21a's grammar.
fn regexp_in_grammar(name: &str, rest: &[Expr]) -> bool {
    let text = |e: &Expr| match e {
        Expr::Literal(
            ScalarValue::Utf8(Some(s)) | ScalarValue::Utf8View(Some(s)) | ScalarValue::LargeUtf8(Some(s)),
            _,
        ) => Some(s.clone()),
        _ => None,
    };
    if name != "regexp_replace" {
        return matches!(rest, [p, r, n] if text(p).is_some() && text(r).is_some()
            && integer_literal(n).is_some());
    }
    match rest {
        [p, r] => matches!((text(p), text(r)), (Some(p), Some(r))
            if crate::regexp::translate(&p, &r, None).is_some()),
        [p, r, f] => matches!((text(p), text(r), text(f)), (Some(p), Some(r), Some(f))
            if crate::regexp::translate(&p, &r, Some(&f)).is_some()),
        _ => false,
    }
}

/// F43d: whether `e` is a `date_part` call (as the guard admits only YEAR, MONTH, DAY and the ISO
/// WEEK of a DATE: a BIGINT whose magnitude GQE bounds by 32767, failing loudly beyond).
fn is_date_part(e: &Expr) -> bool {
    matches!(e, Expr::ScalarFunction(f) if f.func.name() == "date_part")
}

/// `YYYY-MM-DD`, optionally followed by a midnight time.
fn is_plain_date(text: &str) -> bool {
    let text = text.trim();
    let date = text
        .strip_suffix(" 00:00:00")
        .or_else(|| text.strip_suffix("T00:00:00"))
        .unwrap_or(text);
    let bytes = date.as_bytes();
    bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes
            .iter()
            .enumerate()
            .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit())
}

/// A DATE literal: `DATE 'YYYY-MM-DD'` or `'YYYY-MM-DD[ 00:00:00]'::DATE`.
fn date_literal(value: &Expr) -> bool {
    match value {
        Expr::Literal(ScalarValue::Date32(Some(_)), _) => true,
        Expr::Cast(cast) if cast.data_type == DataType::Date32 => match cast.expr.as_ref() {
            Expr::Literal(
                ScalarValue::Utf8(Some(s))
                | ScalarValue::Utf8View(Some(s))
                | ScalarValue::LargeUtf8(Some(s)),
                _,
            ) => is_plain_date(s),
            _ => false,
        },
        _ => false,
    }
}

/// An interval literal of whole days.
fn whole_days(value: &Expr) -> bool {
    match value {
        Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(v)), _) => {
            v.months == 0 && v.nanoseconds == 0
        }
        Expr::Literal(ScalarValue::IntervalDayTime(Some(v)), _) => v.milliseconds == 0,
        _ => false,
    }
}

/// A DATE literal, or one plus or minus whole days if the statement wrote every interval as
/// whole days; in the coerced plan possibly cast to a timestamp.
fn date_days(value: &Expr, phase: Phase, intervals: WrittenIntervals) -> bool {
    let value = match value {
        Expr::Cast(cast)
            if phase == Phase::Coerced
                && matches!(cast.data_type, DataType::Timestamp(_, None)) =>
        {
            cast.expr.as_ref()
        }
        value => value,
    };
    match value {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Plus | Operator::Minus,
            right,
        }) => intervals.whole_days && date_literal(left) && whole_days(right),
        value => date_literal(value),
    }
}

/// A window function that F4'a added: AVG, MIN or MAX over whole partitions (no ORDER BY). SUM,
/// COUNT and ordered windows keep the base behavior (Codex F4'a r5).
fn is_new_window(function: &WindowFunction) -> bool {
    (matches!(function.fun.name(), "avg" | "min" | "max") && function.params.order_by.is_empty())
        || (function.fun.name() == "any_value" && whole_input_min_max(function))
}

/// F17: `MIN`/`MAX` of one bare column without PARTITION BY and ORDER BY, over the whole input:
/// the only window shape that GQE's plan_window lowers on a constant key (Codex F17 design review
/// #5: RANK, SUM, computed arguments and partitioned VARCHAR windows keep the base behavior).
/// F37: also `ANY_VALUE` (Prod-DS query_62), which GQE's Substrait parser reads as the window MIN
/// of this shape only: one value of the input, the same on every row, as DuckDB allows.
pub(crate) fn whole_input_min_max(function: &WindowFunction) -> bool {
    let params = &function.params;
    matches!(function.fun.name(), "min" | "max" | "any_value")
        && params.partition_by.is_empty()
        && params.order_by.is_empty()
        && whole_partition(function)
        && matches!(params.args.as_slice(), [Expr::Column(_)])
}

/// The frame of a window over its whole partition (`UNBOUNDED PRECEDING` to `UNBOUNDED
/// FOLLOWING`, the default without ORDER BY): a bounded frame without an order depends on the
/// order of the rows (r4).
fn whole_partition(function: &WindowFunction) -> bool {
    use datafusion::logical_expr::WindowFrameBound;
    let frame = &function.params.window_frame;
    matches!(&frame.start_bound, WindowFrameBound::Preceding(v) if v.is_null())
        && matches!(&frame.end_bound, WindowFrameBound::Following(v) if v.is_null())
}

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        e => e,
    }
}

/// The plan that the expressions of `node` refer to: a join's own output (its condition), or
/// its single input (projections, filters, aggregates, windows, sorts), or the node itself.
fn expression_plan(node: &LogicalPlan) -> &LogicalPlan {
    match node {
        LogicalPlan::Join(_) | LogicalPlan::Union(_) => node,
        _ => match node.inputs().as_slice() {
            [input] => input,
            _ => node,
        },
    }
}

/// Runs `f` on each input of `plan` until it fails; a UNION's inputs are not collected first
/// (`LogicalPlan::inputs` collects them, Codex framework r6).
fn each_input(
    plan: &LogicalPlan,
    mut f: impl FnMut(&LogicalPlan) -> Result<(), String>,
) -> Result<(), String> {
    match plan {
        LogicalPlan::Union(union) => union.inputs.iter().try_for_each(|input| f(input)),
        _ => plan.inputs().into_iter().try_for_each(f),
    }
}

/// Runs `f` on each child of `e` until it fails (children are not collected first).
fn each_child(e: &Expr, mut f: impl FnMut(&Expr) -> Result<(), String>) -> Result<(), String> {
    let mut failure = Ok(());
    let _ = e.apply_children(|c| {
        failure = f(c);
        Ok(if failure.is_err() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    failure
}

/// Runs `f` on each expression of `plan` until it fails.
fn each_expression(
    plan: &LogicalPlan,
    mut f: impl FnMut(&Expr) -> Result<(), String>,
) -> Result<(), String> {
    let mut failure = Ok(());
    let _ = plan.apply_expressions(|e| {
        failure = f(e);
        Ok(if failure.is_err() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    failure
}

// ------------------------------------------------------------------------------------------------
// The tracer.

type ColumnKey = (*const LogicalPlan, usize);

/// Traces values through the plans of one query: plan columns are memoized per plan and phase,
/// and every visit is charged to one budget.
#[derive(Default)]
struct Tracer {
    visits: usize,
    /// F43e (MLFE uc06): this tracer only traces the argument of a MIN or MAX window, whose CASE
    /// predicates may also be an integer key column `=` (or `<>`) an integer literal
    /// ([`Self::predicate`]; F30's grammar for a NULLIF operand; an AND of predicates is admitted
    /// by every tracer since F43d). Never set on the query's main tracer, so its memoized columns
    /// and every other policy keep the base predicates (F28a r3: an integer CASE predicate in a
    /// sort or FULL JOIN key stays refused).
    min_max_argument: bool,
    /// The schema fields that column lookups actually inspected, each once (a measurement; the
    /// budget is charged conservatively in `visits`, Codex framework r5 and r6).
    inspected: usize,
    exhausted: bool,
    intervals: WrittenIntervals,
    columns: HashMap<(ColumnKey, Phase), Result<Value, String>>,
    /// The key checks of aggregate and DISTINCT nodes.
    nodes: HashMap<(*const LogicalPlan, Phase), Result<(), String>>,
    /// The field indexes of each schema by field name, built once per schema.
    names: HashMap<*const DFSchema, HashMap<String, Vec<usize>>>,
    /// F30: this tracer only traces the operand of a NULLIF of an exact DECIMAL, whose CASE
    /// predicates may also be an AND of predicates or an integer key column `=` (or `<>`) an
    /// integer literal ([`Self::predicate`]). Never set on the query's main tracer, so its memoized
    /// columns and every other policy keep the base predicates (F28a r3: an integer CASE
    /// predicate in a sort or FULL JOIN key stays refused).
    nullif_operand: bool,
    /// F27b: the recursive query columns whose truth ([`Tracer::truth_column`]) is being traced.
    truths: HashSet<ColumnKey>,
    /// F27-U: the DISTINCT nodes below a filtered ROW_NUMBER that orders by each of their DOUBLE
    /// columns ([`deduplications`]).
    dedups: HashSet<*const LogicalPlan>,
}

/// How a plan column is defined ([`Tracer::definition`]).
enum Definition<'a> {
    Source(&'a Field),
    /// An expression over a plan.
    Expr(&'a Expr, &'a LogicalPlan),
    /// An output (a key or a value) of an aggregate node over a plan, whose GROUP BY keys
    /// (checked once per node and phase) decide it.
    Aggregate(&'a Expr, &'a LogicalPlan, &'a LogicalPlan, &'a [Expr]),
    /// An input column.
    Column(&'a LogicalPlan, usize),
    /// The column of every UNION input.
    Union(&'a [std::sync::Arc<LogicalPlan>], usize),
    /// An input column of a DISTINCT node, all of whose input columns (checked once per node and
    /// phase) must be keys.
    Distinct(&'a LogicalPlan, &'a LogicalPlan, usize),
    /// F27b: the column of a recursive query: of its static and of its recursive term, whose work
    /// table scans read this column again ([`Tracer::column`] traces it coinductively).
    Recursive(&'a LogicalPlan, &'a LogicalPlan, usize),
}

impl Tracer {
    fn visit(&mut self, depth: usize) -> Result<(), String> {
        self.visits += 1;
        if self.visits > MAX_VISITS {
            self.exhausted = true;
            return Err("a query too large to verify".into());
        }
        if depth > MAX_DEPTH {
            self.exhausted = true;
            return Err("a query nested too deeply to verify".into());
        }
        Ok(())
    }

    /// What defines output column `index` of `plan`, within the grammar's plan shapes.
    fn definition(plan: &LogicalPlan, index: usize) -> Result<Definition<'_>, String> {
        use datafusion::logical_expr::Distinct;
        if index >= plan.schema().fields().len() {
            return Err(why!(
                "a column beyond the output of a {} node",
                node_name(plan)
            ));
        }
        Ok(match plan {
            // F27b: a work table scan reads the columns of the recursive query that defines it.
            LogicalPlan::TableScan(scan) if crate::recursive::work_table_name(scan).is_some() => {
                let Some(node) = crate::recursive::defining_node(plan) else {
                    return Err(why!("the untraceable work table {}", show(&scan.table_name)));
                };
                // SAFETY: `defining_node` returns the address of a node of a plan that entered a
                // live scope, which borrows that plan ([`crate::recursive::Scope`]); the scan is
                // a node of the same plan (scans are found by address), whose borrow `plan`
                // holds, so the node lives at least as long as `plan`.
                let node: &LogicalPlan = unsafe { &*(node as *const LogicalPlan) };
                let source = match &scan.projection {
                    Some(projection) => projection[index],
                    None => index,
                };
                Definition::Column(node, source)
            }
            LogicalPlan::RecursiveQuery(r) => {
                Definition::Recursive(&r.static_term, &r.recursive_term, index)
            }
            LogicalPlan::TableScan(scan) => Definition::Source(scan.projected_schema.field(index)),
            LogicalPlan::Projection(p) => match p.expr.get(index) {
                Some(e) => Definition::Expr(e, &p.input),
                None => return Err("an untraceable projection output".into()),
            },
            LogicalPlan::Subquery(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Repartition(_)
            | LogicalPlan::SubqueryAlias(_) => Definition::Column(plan.inputs()[0], index),
            LogicalPlan::Distinct(Distinct::All(input)) => Definition::Distinct(plan, input, index),
            LogicalPlan::Join(j) => {
                let left = j.left.schema().fields().len();
                let right = j.right.schema().fields().len();
                if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                    Definition::Column(&j.right, index)
                } else if index < left {
                    Definition::Column(&j.left, index)
                } else if j.schema.fields().len() == left + right {
                    Definition::Column(&j.right, index - left)
                } else {
                    return Err(why!("the output of a {} join", j.join_type));
                }
            }
            // F28 (Prod-DS query_11, query_21): an aggregate over grouping sets has the outputs
            // [distinct keys, __grouping_id, measures] (`Aggregate::try_new`); a key is the key or
            // the NULL padding of a set without it (F12), of the key's class.
            LogicalPlan::Aggregate(a) if grouping_set_keys(a).is_some() => {
                let keys = grouping_set_keys(a).unwrap_or_default();
                let e = match index.cmp(&keys.len()) {
                    std::cmp::Ordering::Less => keys[index],
                    std::cmp::Ordering::Equal => return Err("the grouping id".into()),
                    std::cmp::Ordering::Greater => match a.aggr_expr.get(index - keys.len() - 1) {
                        Some(e) => e,
                        None => return Err("an untraceable aggregate output".into()),
                    },
                };
                Definition::Aggregate(e, &a.input, plan, &a.group_expr)
            }
            LogicalPlan::Aggregate(a) => {
                let groups = a.group_expr.len();
                let e = match index < groups {
                    true => &a.group_expr[index],
                    false => match a.aggr_expr.get(index - groups) {
                        Some(e) => e,
                        None => return Err("an untraceable aggregate output".into()),
                    },
                };
                Definition::Aggregate(e, &a.input, plan, &a.group_expr)
            }
            LogicalPlan::Window(w) => {
                let inputs = w.input.schema().fields().len();
                if index < inputs {
                    Definition::Column(&w.input, index)
                } else {
                    match w.window_expr.get(index - inputs) {
                        Some(e) => Definition::Expr(e, &w.input),
                        None => return Err("an untraceable window output".into()),
                    }
                }
            }
            LogicalPlan::Union(u) => Definition::Union(&u.inputs, index),
            other => return Err(why!("the output of a {} node", node_name(other))),
        })
    }

    /// The value of plan column `index` of `plan`, memoized.
    fn column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        self.visit(depth)?;
        let key = ((plan as *const LogicalPlan, index), phase);
        if let Some(result) = self.columns.get(&key) {
            return result.clone();
        }
        let result = match Self::definition(plan, index) {
            Err(why) => Err(why),
            Ok(Definition::Source(field)) => source_value(field),
            // F27b: a literal output column (a FROM-less SELECT, a recursive CTE's static term)
            // has the literal's value.
            Ok(Definition::Expr(e, input)) => match literal_source(strip_alias(e)) {
                Some(v) => Ok(v),
                None => self.value(e, input, phase, depth + 1),
            },
            Ok(Definition::Recursive(base, step, index)) => {
                self.recursive(key, base, step, index, phase, depth)
            }
            // The GROUP BY keys decide the value (Codex framework r3), checked once per node.
            Ok(Definition::Aggregate(e, input, node, groups)) => self
                .group_keys(node, input, groups, phase, depth)
                .and_then(|()| match grouping_call(e, groups) {
                    Some(result) => result.map(|()| Value::integer(INT64)),
                    None => self.value(e, input, phase, depth + 1),
                }),
            Ok(Definition::Column(input, index)) => self.column(input, index, phase, depth + 1),
            Ok(Definition::Union(inputs, index)) => self.union(inputs, index, phase, depth),
            Ok(Definition::Distinct(node, input, index)) => {
                // F27-U: below its ROW_NUMBER, a DOUBLE column computed row by row.
                let dedup = self.dedups.contains(&(node as *const LogicalPlan));
                self.node_keys(node, phase, depth, |tracer| {
                    let width = input.schema().fields().len();
                    (0..width).try_for_each(|i| {
                        match tracer.column(input, i, phase, depth + 1)? {
                            v if v.is_key() => Ok(()),
                            v if dedup
                                && v.class == Class::Double
                                && !v.stored
                                && !v.float_aggregate =>
                            {
                                Ok(())
                            }
                            _ => Err("a DISTINCT over a column that is not a key".to_string()),
                        }
                    })
                })
                .and_then(|()| self.column(input, index, phase, depth + 1))
            }
        };
        // An exhausted budget fails the whole query; nothing more is traced.
        if !self.exhausted {
            self.columns.insert(key, result.clone());
        }
        result
    }

    /// F27b: the value of column `index` of a recursive query (memo `key`) with the static term
    /// `base` and the recursive term `step`. The static term's value is assumed for the column
    /// while the recursive term is traced (its work table scans read the column again); the
    /// column is in the grammar if the recursive term's value is of the same kind and adds no
    /// provenance, so that the assumption holds. Otherwise the values traced under the assumption
    /// are forgotten.
    fn recursive(
        &mut self,
        key: (ColumnKey, Phase),
        base: &LogicalPlan,
        step: &LogicalPlan,
        index: usize,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let assumed = self.column(base, index, phase, depth + 1)?;
        let saved = (self.columns.clone(), self.nodes.clone());
        self.columns.insert(key, Ok(assumed));
        let result = match self.column(step, index, phase, depth + 1) {
            Ok(v) if v.same_kind(assumed) && assumed.with(v) == assumed => Ok(assumed),
            Ok(_) => Err(why!(
                "the recursive CTE column {}, whose recursive term changes its kind",
                show(&step.schema().field(index).name())
            )),
            Err(why) => Err(why),
        };
        if result.is_err() {
            (self.columns, self.nodes) = saved;
        }
        result
    }

    /// Charges `work` units to the budget (not to the inspection count).
    fn charge(&mut self, work: usize) -> Result<(), String> {
        self.visits += work;
        if self.visits > MAX_VISITS {
            self.exhausted = true;
            return Err("a query too large to verify".into());
        }
        Ok(())
    }

    /// The index of `column` in `schema`, as `DFSchema::index_of_column` finds it (the first
    /// field of its name whose qualifier matches), without scanning the schema per lookup
    /// (Codex framework r5): the fields are indexed by name once per schema (each field
    /// inspected once, the schema's width charged), and a lookup charges every field of its name
    /// and inspects them up to the match.
    fn index_of_column(
        &mut self,
        schema: &DFSchema,
        column: &Column,
    ) -> Result<Option<usize>, String> {
        let key = schema as *const DFSchema;
        if !self.names.contains_key(&key) {
            self.charge(schema.fields().len())?;
            let mut names: HashMap<String, Vec<usize>> = HashMap::new();
            for (i, field) in schema.fields().iter().enumerate() {
                self.inspected += 1;
                names.entry(field.name().clone()).or_default().push(i);
            }
            self.names.insert(key, names);
        }
        let (charged, inspected, found) = {
            let candidates = self.names[&key]
                .get(&column.name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let found = candidates.iter().position(|i| {
                match (column.relation.as_ref(), schema.qualified_field(*i).0) {
                    (Some(q), Some(field_q)) => q.resolved_eq(field_q),
                    (Some(_), None) => false,
                    (None, _) => true,
                }
            });
            let inspected = found.map_or(candidates.len(), |at| at + 1);
            (candidates.len(), inspected, found.map(|at| candidates[at]))
        };
        self.inspected += inspected;
        self.charge(charged)?;
        Ok(found)
    }

    /// The check of a node's keys (`check`), once per node and phase.
    fn node_keys(
        &mut self,
        node: &LogicalPlan,
        phase: Phase,
        depth: usize,
        check: impl FnOnce(&mut Tracer) -> Result<(), String>,
    ) -> Result<(), String> {
        self.visit(depth)?;
        let key = (node as *const LogicalPlan, phase);
        if let Some(result) = self.nodes.get(&key) {
            return result.clone();
        }
        let result = check(self);
        if !self.exhausted {
            self.nodes.insert(key, result.clone());
        }
        result
    }

    /// The GROUP BY keys of aggregate `node` over `input` (checked once per node and phase): every
    /// key, and (F28) every distinct key of an expanded grouping set, is a grammar key (the
    /// expansion pads it with a NULL of its type, which a key may hold).
    fn group_keys(
        &mut self,
        node: &LogicalPlan,
        input: &LogicalPlan,
        groups: &[Expr],
        phase: Phase,
        depth: usize,
    ) -> Result<(), String> {
        self.node_keys(node, phase, depth, |tracer| {
            groups.iter().try_for_each(|key| {
                tracer.visit(depth + 1)?;
                match key {
                    Expr::GroupingSet(set) if expanded_set(set) => {
                        set.distinct_expr().into_iter().try_for_each(|k| {
                            tracer.visit(depth + 1)?;
                            tracer.key(k, input, phase, depth + 1)
                        })
                    }
                    Expr::GroupingSet(_) => Err("a grouping-set output".to_string()),
                    key => tracer.key(key, input, phase, depth + 1),
                }
            })
        })
    }

    /// F28 (Codex F28a r1 A3, m4): visits the aggregates in the lineage of `e` over `plan`
    /// (through projections, pass-through nodes, windows and UNION inputs; not below an
    /// aggregate), each plan column once (Codex F28a r2 B). `check` sees each aggregate node, its
    /// input and its GROUP BY expressions.
    fn lineage_aggregates(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
        check: &mut dyn FnMut(
            &mut Tracer,
            &LogicalPlan,
            &LogicalPlan,
            &[Expr],
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut seen = HashSet::new();
        self.lineage_expr(e, plan, depth, &mut seen, check)
    }

    /// [`Self::lineage_aggregates`] of `e` over `plan`, skipping the columns in `seen`.
    fn lineage_expr(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
        seen: &mut HashSet<(*const LogicalPlan, usize)>,
        check: &mut dyn FnMut(
            &mut Tracer,
            &LogicalPlan,
            &LogicalPlan,
            &[Expr],
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        self.visit(depth)?;
        for c in e.column_refs() {
            let index = self
                .index_of_column(plan.schema(), c)?
                .ok_or_else(|| why!("the column {c}, not in its input"))?;
            self.lineage_column(plan, index, depth + 1, seen, check)?;
        }
        Ok(())
    }

    /// [`Self::lineage_aggregates`] of output column `index` of `plan`.
    fn lineage_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
        seen: &mut HashSet<(*const LogicalPlan, usize)>,
        check: &mut dyn FnMut(
            &mut Tracer,
            &LogicalPlan,
            &LogicalPlan,
            &[Expr],
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        if !seen.insert((plan as *const LogicalPlan, index)) {
            return Ok(());
        }
        self.visit(depth)?;
        match Self::definition(plan, index)? {
            Definition::Source(_) => Ok(()),
            Definition::Expr(e, input) => self.lineage_expr(e, input, depth + 1, seen, check),
            Definition::Aggregate(_, input, node, groups) => check(self, node, input, groups),
            Definition::Column(input, i) | Definition::Distinct(_, input, i) => {
                self.lineage_column(input, i, depth + 1, seen, check)
            }
            Definition::Union(inputs, i) => inputs
                .iter()
                .try_for_each(|input| self.lineage_column(input, i, depth + 1, seen, check)),
            Definition::Recursive(base, step, i) => [base, step]
                .into_iter()
                .try_for_each(|input| self.lineage_column(input, i, depth + 1, seen, check)),
        }
    }

    /// F34 r2 (Codex review-f34-r1): whether an aggregate computes `e` over `plan` or any value
    /// in its lineage. A GROUP BY key is followed to its input, a running SUM, MIN or MAX window
    /// output to the columns of its arguments and keys (a verified running SUM over plain
    /// integers fails loudly outside BIGINT; corpus P1 stacks a running MAX on it); an aggregate
    /// function (a measure, a COUNT) or any other window (r3: a partition-only SUM, a RANK) ends
    /// the walk with true. Each plan column is decided once.
    /// F30: `e` over `plan` is computed without an aggregate or window other than MIN and MAX
    /// (each plan column decided once): a SUM or AVG of a DECIMAL is a FLOAT64 result in GQE
    /// that may miss DuckDB's exact zero.
    fn min_max_lineage(&mut self, e: &Expr, plan: &LogicalPlan, depth: usize) -> Result<(), String> {
        let mut seen = HashSet::new();
        self.min_max_expr(e, plan, depth, &mut seen)
    }

    /// [`Self::min_max_lineage`] of `e` over `plan`, skipping the columns in `seen`.
    fn min_max_expr(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
        seen: &mut HashSet<(*const LogicalPlan, usize)>,
    ) -> Result<(), String> {
        self.visit(depth)?;
        let other = e
            .exists(|e| {
                Ok(match e {
                    Expr::AggregateFunction(f) => !matches!(f.func.name(), "min" | "max"),
                    Expr::WindowFunction(_) => true,
                    _ => false,
                })
            })
            .unwrap_or(true);
        if other {
            return Err(why!("{}, computed by an aggregate other than MIN or MAX", render(e)));
        }
        for c in e.column_refs() {
            let index = self
                .index_of_column(plan.schema(), c)?
                .ok_or_else(|| why!("the column {c}, not in its input"))?;
            if !seen.insert((plan as *const LogicalPlan, index)) {
                continue;
            }
            match Self::definition(plan, index)? {
                Definition::Source(_) => {}
                Definition::Expr(e, input) | Definition::Aggregate(e, input, _, _) => {
                    self.min_max_expr(e, input, depth + 1, seen)?
                }
                Definition::Column(input, i) | Definition::Distinct(_, input, i) => {
                    let column = Expr::Column(datafusion::common::Column::from(
                        input.schema().qualified_field(i),
                    ));
                    self.min_max_expr(&column, input, depth + 1, seen)?
                }
                Definition::Union(inputs, i) => {
                    for input in inputs {
                        let column = Expr::Column(datafusion::common::Column::from(
                            input.schema().qualified_field(i),
                        ));
                        self.min_max_expr(&column, input, depth + 1, seen)?
                    }
                }
                // F27b: both terms of a recursive query (`seen` ends the recursion).
                Definition::Recursive(base, step, i) => {
                    for input in [base, step] {
                        let column = Expr::Column(datafusion::common::Column::from(
                            input.schema().qualified_field(i),
                        ));
                        self.min_max_expr(&column, input, depth + 1, seen)?
                    }
                }
            }
        }
        Ok(())
    }

    fn aggregated(&mut self, e: &Expr, plan: &LogicalPlan, depth: usize) -> Result<bool, String> {
        let mut seen = HashSet::new();
        self.aggregated_expr(e, plan, depth, &mut seen)
    }

    /// [`Self::aggregated`] of `e` over `plan`, skipping the columns in `seen`.
    fn aggregated_expr(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
        seen: &mut HashSet<(*const LogicalPlan, usize)>,
    ) -> Result<bool, String> {
        self.visit(depth)?;
        // r3 (Codex review-f34r2-f35-r1): every window but a running SUM, MIN or MAX (the ordered
        // window task, whose SUM fails loudly outside BIGINT) computes an aggregate: a
        // partition-only SUM window is an unchecked INT64 aggregate.
        let computed = e
            .exists(|e| {
                Ok(match e {
                    Expr::AggregateFunction(_) => true,
                    Expr::WindowFunction(w) => !crate::rank::is_running(w),
                    _ => false,
                })
            })
            .unwrap_or(true);
        if computed {
            return Ok(true);
        }
        for c in e.column_refs() {
            let index = self
                .index_of_column(plan.schema(), c)?
                .ok_or_else(|| why!("the column {c}, not in its input"))?;
            if self.aggregated_column(plan, index, depth + 1, seen)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// [`Self::aggregated`] of output column `index` of `plan`.
    fn aggregated_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
        seen: &mut HashSet<(*const LogicalPlan, usize)>,
    ) -> Result<bool, String> {
        if !seen.insert((plan as *const LogicalPlan, index)) {
            return Ok(false);
        }
        self.visit(depth)?;
        match Self::definition(plan, index)? {
            Definition::Source(_) => Ok(false),
            Definition::Expr(e, input) | Definition::Aggregate(e, input, _, _) => {
                self.aggregated_expr(e, input, depth + 1, seen)
            }
            Definition::Column(input, i) | Definition::Distinct(_, input, i) => {
                self.aggregated_column(input, i, depth + 1, seen)
            }
            Definition::Union(inputs, i) => {
                for input in inputs {
                    if self.aggregated_column(input, i, depth + 1, seen)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Definition::Recursive(base, step, i) => {
                for input in [base, step] {
                    if self.aggregated_column(input, i, depth + 1, seen)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }

    /// F28 (G3): whether `e` over `plan` is a GROUPING() value: `GROUPING(k..)` of an aggregate
    /// over an expanded grouping set (an output column, through projections and pass-through
    /// nodes) or a sum or difference of such values, each plan column decided once (Codex F28a
    /// r3 B). Only these take the integer CASE predicate (F9's CASE keys with other integer
    /// predicates stay refused).
    fn grouping_value(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<bool, String> {
        let mut seen = HashMap::new();
        self.grouping_expr(e, plan, depth, &mut seen)
    }

    /// [`Self::grouping_value`] of `e` over `plan`, with the columns decided in `seen`.
    fn grouping_expr(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
        seen: &mut HashMap<(*const LogicalPlan, usize), bool>,
    ) -> Result<bool, String> {
        self.visit(depth)?;
        match strip_alias(e) {
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::Plus | Operator::Minus,
                right,
            }) => Ok(self.grouping_expr(left, plan, depth + 1, seen)?
                && self.grouping_expr(right, plan, depth + 1, seen)?),
            Expr::Column(c) => match self.index_of_column(plan.schema(), c)? {
                Some(index) => self.grouping_column(plan, index, depth + 1, seen),
                None => Ok(false),
            },
            _ => Ok(false),
        }
    }

    /// [`Self::grouping_value`] of output column `index` of `plan`.
    fn grouping_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
        seen: &mut HashMap<(*const LogicalPlan, usize), bool>,
    ) -> Result<bool, String> {
        let key = (plan as *const LogicalPlan, index);
        if let Some(&decided) = seen.get(&key) {
            return Ok(decided);
        }
        self.visit(depth)?;
        let decided = match Self::definition(plan, index) {
            Ok(Definition::Aggregate(e, _, _, groups)) => {
                matches!(grouping_call(e, groups), Some(Ok(())))
            }
            Ok(Definition::Expr(e, input)) => self.grouping_expr(e, input, depth + 1, seen)?,
            Ok(Definition::Column(input, i)) => self.grouping_column(input, i, depth + 1, seen)?,
            _ => false,
        };
        seen.insert(key, decided);
        Ok(decided)
    }

    /// Every input column in the grammar, of one kind (a constant UNION branch is not).
    fn union(
        &mut self,
        inputs: &[std::sync::Arc<LogicalPlan>],
        index: usize,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let mut value: Option<Value> = None;
        for input in inputs {
            let v = self.column(input, index, phase, depth + 1)?;
            value = match value {
                None => Some(v),
                Some(w) if v.same_kind(w) => Some(v.with(w)),
                Some(_) => return Err("UNION inputs of different kinds".into()),
            };
        }
        value.ok_or_else(|| "an empty UNION".to_string())
    }

    /// `e` is a key of the grammar ([`Value::is_key`]).
    fn key(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<(), String> {
        match self.value(e, plan, phase, depth)? {
            v if v.is_key() => Ok(()),
            _ => Err(why!(
                "the key {}, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored \
                 DECIMAL",
                render(e)
            )),
        }
    }

    /// The value of `e` over `plan`, or why it is outside the grammar.
    fn value(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        use Class::*;
        self.visit(depth)?;
        match e {
            Expr::Alias(alias) => self.value(&alias.expr, plan, phase, depth + 1),
            Expr::Column(column) => {
                let index = self
                    .index_of_column(plan.schema(), column)?
                    .ok_or_else(|| why!("the untraceable column {}", show(column)))?;
                self.column(plan, index, phase, depth + 1)
            }
            // F27b (SNB bi-15/19/20 `dead OR EXISTS (...)`): a truth value is a key.
            Expr::BinaryExpr(BinaryExpr {
                op: Operator::And | Operator::Or,
                ..
            })
            | Expr::Not(_)
            | Expr::Exists(_) => self.truth(e, plan, phase, depth + 1),
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                // F43d (MLFE uc03, `EXTRACT(YEAR FROM d) - 1`): a date part plus or minus an
                // integer literal of at most 2^31 is exact in BIGINT (the part is at most 32767 in
                // magnitude in GQE, which fails beyond). Other integer sums may overflow.
                let date_part_and_literal = matches!(op, Operator::Plus | Operator::Minus)
                    && [(left, right), (right, left)].iter().any(|(a, b)| {
                        is_date_part(a)
                            && integer_literal(b).is_some_and(|v| v.unsigned_abs() <= 1 << 31)
                    });
                // F27e (SNB bi-15 `coalesce(w, 0) + 10`, w a SUM of integers): DuckDB's HUGEINT
                // sum plus or minus an integer literal of at most 2^31 cannot overflow in DuckDB;
                // GQE's INT64 sum is the base SUM's domain (class B). Other integers plus a
                // literal stay outside: DuckDB raises on an overflow where GQE wraps (F43,
                // framework r4 `id + 1`, adversarial r4).
                if !date_part_and_literal && matches!(op, Operator::Plus | Operator::Minus) {
                    for (value, literal) in [(left, right), (right, left)] {
                        if integer_literal(literal).is_some_and(|v| v.unsigned_abs() <= 1 << 31)
                            && integer_literal(value).is_none()
                        {
                            let v = self.value(value, plan, phase, depth + 1)?;
                            if v.class == Integer && v.integer == INT64 && v.hugeint {
                                return Ok(Value::integer(INT64).with(v));
                            }
                        }
                    }
                }
                let mut operand = |e: &Expr| match e {
                    Expr::Literal(literal, _) if date_part_and_literal => {
                        Ok(Value::integer(integer_type(&literal.data_type())))
                    }
                    e => self.value(e, plan, phase, depth + 1),
                };
                let l = operand(left)?;
                let r = operand(right)?;
                match op {
                    // An overflow wraps in INT64 where DuckDB widens: the base SUM's INT64 domain
                    // (class B, Codex framework r3).
                    Operator::Plus | Operator::Minus
                        if l.class == Integer && r.class == Integer =>
                    {
                        Ok(Value::integer(INT64).with(l).with(r))
                    }
                    Operator::Divide if l.class == Double && r.class == Double => {
                        Ok(Value::of(Double).with(l).with(r))
                    }
                    // F27b (SNB bi-15/19 path weights `e.w + p.w`): one IEEE addition or
                    // subtraction per row, as in DuckDB.
                    Operator::Plus | Operator::Minus if l.class == Double && r.class == Double => {
                        Ok(Value::of(Double).with(l).with(r))
                    }
                    _ => Err(why!(
                        "the operation {}, not + or - of integers or of DOUBLE values or / of \
                         DOUBLE values",
                        render(e)
                    )),
                }
            }
            // F27b (SNB bi-19/20 `f.w / 2`): an integer literal cast to DOUBLE, exactly (below
            // 2^53). Integer literals in integer arithmetic stay outside.
            Expr::Cast(cast)
                if cast.data_type == DataType::Float64
                    && literal_source(e) == Some(Value::of(Double)) =>
            {
                Ok(Value::of(Double))
            }
            Expr::Cast(cast) if cast.data_type == DataType::Float64 => {
                let inner = self.value(&cast.expr, plan, phase, depth + 1)?;
                if inner.distinct_count {
                    return Err(why!(
                        "the cast {} of a COUNT(DISTINCT), which is admitted only as an exact \
                         INT64",
                        render(e)
                    ));
                }
                match inner.class {
                    Integer | Double | Decimal => Ok(Value::of(Double).with(inner)),
                    _ => Err(why!("the cast {} of a non-numeric value", render(e))),
                }
            }
            // F27b (SNB bi-20 `e.w + p.w`, PathQ20.w INTEGER): in the coerced plan, the analyzer's
            // widening of a bare column to BIGINT whose engine type is a narrower integer, as F24
            // admits it under SUM: the cast is lossless and the value is the column's. A widening
            // of a computed integer, and a cast written in the SQL (also in the written plan),
            // stay outside.
            Expr::Cast(cast)
                if phase == Phase::Coerced
                    && cast.data_type == DataType::Int64
                    && widened_column(&cast.expr, plan) =>
            {
                match self.value(&cast.expr, plan, phase, depth + 1)? {
                    v if v.class == Integer && !v.float_aggregate && is_narrow(v.integer) => {
                        Ok(Value::integer(INT64).with(v))
                    }
                    _ => Err(why!(
                        "the cast {}, not a widening of a narrower integer column",
                        render(e)
                    )),
                }
            }
            // F27b: an uncorrelated scalar subquery is the value of its one output column (or NULL).
            Expr::ScalarSubquery(subquery) if subquery.outer_ref_columns.is_empty() => {
                self.column(&subquery.subquery, 0, phase, depth + 1)
            }
            Expr::Case(case) => self.case(case, e, plan, phase, depth),
            // F30 (Prod-DS query_76): a text constant column (`'s' AS sale_type`) that a CASE
            // predicate of the operand compares with a text literal, exact in both engines.
            e if self.nullif_operand && string_literal(e) => Ok(Value::of(Varchar)),
            Expr::ScalarFunction(function) => match (function.name(), function.args.as_slice()) {
                ("abs", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                    v if v.class == Integer => Ok(v),
                    _ => Err(why!("{}, abs of a non-integer value", render(e))),
                },
                ("coalesce", arguments) => {
                    self.alternatives(arguments.iter(), None, e, plan, phase, depth)
                }
                // F27 (SNB bi-15 `least(a, b)`, `greatest(a, b)`): of keys of one class, one of
                // them (NULLs ignored, as in DuckDB); crate::least_greatest lowers it to a CASE
                // after type coercion, which casts signed integers of different widths to the
                // widest (exact).
                ("least" | "greatest", arguments) if arguments.len() >= 2 => {
                    let signed = |v: Value| v.class == Integer && v.integer & 0x80 == 0;
                    let mut value: Option<Value> = None;
                    for argument in arguments {
                        let v = self.value(argument, plan, phase, depth + 1)?;
                        value = match value {
                            _ if !v.is_key() => None,
                            None => Some(v),
                            Some(w) if w.same_kind(v) => Some(w.with(v)),
                            Some(w) if signed(w) && signed(v) => {
                                Some(Value::integer(w.integer.max(v.integer)).with(w).with(v))
                            }
                            Some(_) => None,
                        };
                        if value.is_none() {
                            return Err(why!(
                                "{}, not of keys of one class",
                                render(e)
                            ));
                        }
                    }
                    Ok(value.expect("two arguments"))
                }
                // F43d (MLFE uc03): `lower` of a text value, which GQE computes only over ASCII
                // text (it fails loudly on any other byte, where cuDF's and DuckDB's (utf8proc)
                // case mappings are not proven equal).
                ("lower", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                    v if v.class == Class::Varchar => Ok(v),
                    _ => Err(why!("{}, lower of a non-text value", render(e))),
                },
                // F43d: `regexp_replace` of a text value with a pattern of F21a's grammar
                // (crate::regexp), as written or as lowered for GQE.
                ("regexp_replace" | crate::regexp::REGEXP_REPLACE, [argument, rest @ ..])
                    if regexp_in_grammar(function.name(), rest) =>
                {
                    match self.value(argument, plan, phase, depth + 1)? {
                        v if v.class == Class::Varchar => Ok(v),
                        _ => Err(why!("{}, regexp_replace of a non-text value", render(e))),
                    }
                }
                // F43d: YEAR, MONTH, DAY and the ISO WEEK of a DATE, which GQE extracts as DuckDB's
                // BIGINT (and fails on a DATE beyond cuDF's years). Parts of a TIMESTAMP are not
                // range-checked in GQE.
                ("date_part", [part, argument]) => {
                    let part = match part {
                        Expr::Literal(
                            ScalarValue::Utf8(Some(p))
                            | ScalarValue::Utf8View(Some(p))
                            | ScalarValue::LargeUtf8(Some(p)),
                            _,
                        ) => p.to_ascii_lowercase(),
                        _ => return Err(why!("the function call {}", render(e))),
                    };
                    let v = self.temporal(argument, plan, phase, depth + 1)?;
                    match (part.as_str(), v.class) {
                        ("year" | "month" | "day" | "week", Class::Date) => {
                            Ok(Value::integer(INT64).with(v))
                        }
                        _ => Err(why!(
                            "the function call {}, a date part other than year, month, day and \
                             week of a DATE",
                            render(e)
                        )),
                    }
                }
                _ => Err(why!("the function call {}", render(e))),
            },
            Expr::AggregateFunction(function) => {
                let params = &function.params;
                // F26 (SNB bi-16): COUNT(DISTINCT <key>) is an exact INT64. GQE's DISTINCT rewrite
                // counts the distinct keys per group (crate::distinct, whose domain check keeps the
                // key's distinct set DuckDB's); keys are integers, DATE, TIMESTAMP or VARCHAR.
                if let ("count", [argument]) = (function.func.name(), params.args.as_slice()) {
                    if params.distinct
                        && params.filter.is_none()
                        && params.order_by.is_empty()
                        && params.null_treatment.is_none()
                    {
                        self.key(argument, plan, phase, depth + 1)?;
                        return Ok(Value { distinct_count: true, ..Value::integer(INT64) });
                    }
                }
                if params.distinct
                    || params.filter.is_some()
                    || !params.order_by.is_empty()
                    || params.null_treatment.is_some()
                {
                    return Err(why!(
                        "the aggregate {} with DISTINCT, FILTER, ORDER BY or a null treatment",
                        render(e)
                    ));
                }
                self.aggregate(function.func.name(), &params.args, e, plan, phase, depth)
            }
            // F28 (Prod-DS query_11, query_21 `ORDER BY ..., rank_within_parent`): the rank of an
            // admitted RANK or ROW_NUMBER is an integer its keys decide (RANK gives peers one
            // rank; ROW_NUMBER's tuples are unique, checked on the GPU).
            Expr::WindowFunction(function)
                if matches!(function.fun.name(), "rank" | "row_number")
                    && is_ordered_window(function) =>
            {
                verified_ordered_window(function, plan, phase, self, depth + 1)
                    .map_err(|why| why!("the window function {}: {why}", render(e)))?;
                // The engine returns RANK and ROW_NUMBER as signed INT64 (window.cpp,
                // ordered_window.cpp; Codex F28a r1 m5), whatever DataFusion's UInt64.
                Ok(Value::integer(INT64))
            }
            // F34: an admitted running window is a value of its argument's class.
            Expr::WindowFunction(function) if is_running_window(function) => {
                verified_running_window(function, plan, phase, self, depth + 1)
                    .map_err(|why| why!("the window function {}: {why}", render(e)))
            }
            Expr::WindowFunction(function) => {
                let params = &function.params;
                // F37: a whole-input ANY_VALUE is the window MIN (GQE's Substrait parser).
                let name = match function.fun.name() {
                    "any_value" if whole_input_min_max(function) => "min",
                    name => name,
                };
                if !matches!(name, "avg" | "min" | "max" | "sum" | "count")
                    || !params.order_by.is_empty()
                    || !whole_partition(function)
                    || params.distinct
                    || params.filter.is_some()
                    || params.null_treatment.is_some()
                {
                    return Err(why!("the window function {}", render(e)));
                }
                // The partition keys decide the value (Codex framework r3).
                for key in &params.partition_by {
                    self.key(key, plan, phase, depth + 1)?;
                }
                self.aggregate(name, &params.args, e, plan, phase, depth)
            }
            _ => Err(why!("{}, outside the verified grammar", render(e))),
        }
    }

    /// `e` over `plan` is the output of a `count` aggregate without DISTINCT, FILTER or ORDER BY,
    /// through aliases, projections, filters, sorts, limits, subquery aliases and joins only.
    fn count(&mut self, e: &Expr, plan: &LogicalPlan, depth: usize) -> Result<(), String> {
        self.visit(depth)?;
        match e {
            Expr::Alias(alias) => self.count(&alias.expr, plan, depth + 1),
            Expr::Column(column) => {
                let mut index = self
                    .index_of_column(plan.schema(), column)?
                    .ok_or_else(|| why!("the untraceable column {}", show(column)))?;
                let mut plan = plan;
                loop {
                    self.visit(depth)?;
                    match Self::definition(plan, index)? {
                        Definition::Column(input, i) => (plan, index) = (input, i),
                        Definition::Expr(e, input) => return self.count(e, input, depth + 1),
                        Definition::Aggregate(e, input, ..) => {
                            return self.count(e, input, depth + 1);
                        }
                        _ => return Err(why!("{}, not a COUNT", show(column))),
                    }
                }
            }
            Expr::AggregateFunction(function) => {
                let params = &function.params;
                match function.func.name() {
                    "count"
                        if !params.distinct
                            && params.filter.is_none()
                            && params.order_by.is_empty()
                            && params.null_treatment.is_none() =>
                    {
                        Ok(())
                    }
                    "sum" => Err(why!("{}, a SUM, not a COUNT", render(e))),
                    _ => Err(why!("{}, not a COUNT", render(e))),
                }
            }
            _ => Err(why!("{}, not a COUNT", render(e))),
        }
    }

    fn aggregate(
        &mut self,
        name: &str,
        args: &[Expr],
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        use Class::*;
        let result = match (name, args) {
            ("count", []) => Value::integer(INT64),
            ("count", [Expr::Literal(v, _)]) if !v.is_null() => {
                self.visit(depth + 1)?;
                Value::integer(INT64)
            }
            // COUNT keeps its argument's provenance (Codex framework r3), also of a
            // COUNT(DISTINCT) (Codex F26 r1 A4).
            ("count", [argument]) => {
                let v = self.value(argument, plan, phase, depth + 1)?;
                Value {
                    stored: v.stored,
                    float_aggregate: v.float_aggregate,
                    distinct_count: v.distinct_count,
                    ..Value::integer(INT64)
                }
            }
            // F24 (Prod-DS query_10): the analyzer widens the argument of SUM to BIGINT. Only in
            // the coerced plan, only a bare column of a narrower integer type as the whole
            // argument: the cast is lossless, and the INT64 sum is the base SUM's domain (DuckDB
            // sums in HUGEINT; an overflow is class B). A cast written in the SQL is also in the
            // written plan, where it stays outside the grammar.
            ("sum", [Expr::Cast(cast)])
                if phase == Phase::Coerced
                    && cast.data_type == DataType::Int64
                    && widened_column(&cast.expr, plan) =>
            {
                // Codex F24 r1 #2: the traced engine type must be narrow as well (a subquery
                // column of an integer `+` is INT64 in the engine although planned INTEGER).
                match self.value(&cast.expr, plan, phase, depth + 1)? {
                    v if v.class == Integer && !v.float_aggregate && is_narrow(v.integer) => {
                        Value {
                            hugeint: true,
                            ..Value::integer(INT64).with(v)
                        }
                    }
                    _ => {
                        return Err(why!(
                            "{}, a sum of a value that is not an integer or a stored DECIMAL",
                            render(e)
                        ));
                    }
                }
            }
            // A sum of DOUBLE values depends on the order of the rows.
            ("sum", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                v if v.class == Integer && !v.float_aggregate => Value {
                    hugeint: true,
                    ..Value::integer(INT64).with(v)
                },
                v if v.class == Decimal && !v.float_aggregate => v,
                _ => {
                    return Err(why!(
                        "{}, a sum of a value that is not an integer or a stored DECIMAL",
                        render(e)
                    ));
                }
            },
            ("min" | "max", [argument]) => self.value(argument, plan, phase, depth + 1)?,
            // DuckDB averages integers exactly (HUGEINT sums), GQE in FLOAT64 (Codex F13 r2 #3);
            // an average of DOUBLE values depends on the order of the rows (Codex F4'a r4 #4).
            // The average of a stored DECIMAL is a DOUBLE (Codex framework r3).
            ("avg", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                v if v.class == Decimal && !v.float_aggregate => Value::of(Double).with(v),
                _ => {
                    return Err(why!(
                        "{}, an average of a value that is not a stored DECIMAL",
                        render(e)
                    ));
                }
            },
            _ => return Err(why!("the aggregate {}", render(e))),
        };
        Ok(Value {
            float_aggregate: result.float_aggregate || result.class == Double,
            inexact: result.inexact || (result.class == Double && !matches!(name, "min" | "max")),
            ..result
        })
    }

    /// `coalesce` arguments or CASE branches: grammar values of one class, NULLs, and integer
    /// literals only among integers (or as the branches of an integer CASE); at least one value
    /// or, for a CASE, its predicate (`predicate`, with the predicate's provenance). Every
    /// alternative is charged.
    fn alternatives<'e>(
        &mut self,
        alternatives: impl Iterator<Item = &'e Expr>,
        predicate: Option<Value>,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let mut value: Option<Value> = None;
        // The engine types of the integer literals and of the analyzer's integer NULLs.
        let mut literals: Vec<u8> = vec![];
        for alternative in alternatives {
            self.visit(depth + 1)?;
            let v = match null_type(alternative) {
                Some(None) => continue,
                // The analyzer's typed NULLs follow the other alternatives; an integer NULL must
                // have their engine type, like a literal (Codex framework r5: an INT32 NULL beside
                // an INT64 sum).
                Some(Some(t)) if phase == Phase::Coerced => {
                    if integer_type(&t) != 0 {
                        literals.push(integer_type(&t));
                    }
                    continue;
                }
                // A NULL cast written in the SQL is a written cast: its type is the
                // alternative's class (Codex framework r4: COALESCE(d, NULL::DOUBLE) is a DOUBLE).
                Some(Some(t)) => match t {
                    DataType::Float64 => Value::of(Class::Double),
                    DataType::Date32 => Value::of(Class::Date),
                    DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8 => {
                        Value::of(Class::Varchar)
                    }
                    t if integer_type(&t) != 0 => Value::integer(integer_type(&t)),
                    t => {
                        return Err(why!(
                            "{}, with a NULL of type {t} written in the SQL",
                            render(e)
                        ));
                    }
                },
                None => match alternative {
                    Expr::Literal(literal, _) if integer_literal(alternative).is_some() => {
                        literals.push(integer_type(&literal.data_type()));
                        continue;
                    }
                    _ => self.value(alternative, plan, phase, depth + 1)?,
                },
            };
            value = match value {
                None => Some(v),
                Some(w) if w.same_kind(v) => Some(v.with(w)),
                Some(_) => {
                    return Err(why!(
                        "{}, alternatives of different kinds or integer types",
                        render(e)
                    ));
                }
            };
        }
        let same = |integer: u8| literals.iter().all(|l| *l == integer);
        let value = match (value, literals.first(), predicate) {
            (Some(v), None, _) => v,
            (Some(v), Some(_), _) if v.class == Class::Integer && same(v.integer) => v,
            (None, Some(l), Some(_)) if same(*l) => Value::integer(*l),
            _ => {
                return Err(why!(
                    "{}, without a value of the query or with a literal of another kind or \
                     integer type",
                    render(e)
                ));
            }
        };
        Ok(match predicate {
            Some(p) => value.with(p),
            None => value,
        })
    }

    fn case(
        &mut self,
        case: &Case,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let [(when, then)] = case.when_then_expr.as_slice() else {
            return Err(why!("the CASE {} with more than one WHEN", render(e)));
        };
        if case.expr.is_some() {
            return Err(why!("the CASE {} with an operand", render(e)));
        }
        let predicate = self
            .predicate(when, plan, phase, depth + 1)
            .map_err(|why| why!("the CASE {} whose predicate holds {why}", render(e)))?;
        let branches = std::iter::once(then.as_ref()).chain(case.else_expr.as_deref());
        self.alternatives(branches, Some(predicate), e, plan, phase, depth)
    }

    /// A CASE predicate: `<VARCHAR> = '<text>'` (or `<>`), `<value> IS [NOT] NULL`, a
    /// comparison of a DATE or TIMESTAMP value with a DATE literal plus or minus whole days, or
    /// (F28, `CASE WHEN GROUPING(k) = 0 THEN ...`) a GROUPING() value ([`Self::grouping_value`])
    /// `=` (or `<>`) an integer literal, or (F23b) a truth value ([`Self::truth`]), exact in both
    /// engines. The value tested, for its provenance.
    fn predicate(
        &mut self,
        p: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        use Operator::*;
        self.visit(depth)?;
        match p {
            Expr::IsNull(value) | Expr::IsNotNull(value) => {
                self.value(value, plan, phase, depth + 1)
            }
            // F23b (SNB bi-14a/b): `CASE WHEN Flipped ...`, `CASE WHEN EXISTS (...) ...`.
            Expr::Column(_) | Expr::Exists(_) | Expr::Not(_) | Expr::Literal(..) => {
                self.truth(p, plan, phase, depth + 1)
            }
            // F30, F43d (MLFE uc03), F43e (MLFE uc06): an AND of two predicates; a CASE takes its
            // THEN branch exactly where both hold in both engines (Kleene logic: TRUE only if
            // both are TRUE).
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: And,
                right,
            }) => {
                let l = self.predicate(left, plan, phase, depth + 1)?;
                let r = self.predicate(right, plan, phase, depth + 1)?;
                Ok(l.with(r))
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                for (value, literal) in [(left, right), (right, left)] {
                    self.visit(depth + 1)?;
                    // F30: an integer key compared with an integer literal, exact in both engines;
                    // the analyzer may widen a narrower signed integer to the literal's type.
                    if self.nullif_operand
                        && matches!(op, Eq | NotEq)
                        && integer_literal(literal).is_some()
                    {
                        let value = match value.as_ref() {
                            Expr::Cast(cast) => {
                                let from = cast
                                    .expr
                                    .get_type(plan.schema())
                                    .map_err(|e| e.to_string())?;
                                let (from, to) =
                                    (integer_type(&from), integer_type(&cast.data_type));
                                if from == 0 || to == 0 || (from | to) & 0x80 != 0 || from > to {
                                    return Err(why!("the predicate {}", render(p)));
                                }
                                cast.expr.as_ref()
                            }
                            value => value,
                        };
                        if !matches!(strip_alias(value), Expr::Column(_)) {
                            return Err(why!("the predicate {}, not of a column", render(p)));
                        }
                        return match self.value(value, plan, phase, depth + 1)? {
                            v if v.class == Class::Integer && v.is_key() => Ok(v),
                            _ => Err(why!(
                                "{}, an integer literal compared with a value that is not an \
                                 integer key",
                                render(p)
                            )),
                        };
                    }
                    // F43d (MLFE uc03, `EXTRACT(WEEK FROM d) > 51`): a date part compared with an
                    // integer literal, exact in both engines.
                    if matches!(op, Eq | NotEq | Lt | LtEq | Gt | GtEq)
                        && is_date_part(value)
                        && integer_literal(literal).is_some()
                        && let Ok(v) = self.value(value, plan, phase, depth + 1)
                        && v.class == Class::Integer
                        && v.is_key()
                    {
                        return Ok(v);
                    }
                    if matches!(op, Eq | NotEq)
                        && integer_literal(literal).is_some()
                        && self.grouping_value(value, plan, depth + 1)?
                    {
                        return match self.value(value, plan, phase, depth + 1)? {
                            v if v.class == Class::Integer && v.is_key() => Ok(v),
                            _ => Err(why!(
                                "{}, an integer literal compared with a value that is not an \
                                 integer key",
                                render(p)
                            )),
                        };
                    }
                    // F43e: an integer key column compared with an integer literal, exact in both
                    // engines; the analyzer may widen a narrower signed integer to the literal's
                    // type.
                    if self.min_max_argument
                        && matches!(op, Eq | NotEq)
                        && integer_literal(literal).is_some()
                    {
                        let value = match value.as_ref() {
                            Expr::Cast(cast) => {
                                let from = cast
                                    .expr
                                    .get_type(plan.schema())
                                    .map_err(|e| e.to_string())?;
                                let (from, to) =
                                    (integer_type(&from), integer_type(&cast.data_type));
                                if from == 0 || to == 0 || (from | to) & 0x80 != 0 || from > to {
                                    return Err(why!("the predicate {}", render(p)));
                                }
                                cast.expr.as_ref()
                            }
                            value => value,
                        };
                        if !matches!(strip_alias(value), Expr::Column(_)) {
                            return Err(why!("the predicate {}, not of a column", render(p)));
                        }
                        return match self.value(value, plan, phase, depth + 1)? {
                            v if v.class == Class::Integer && v.is_key() => Ok(v),
                            _ => Err(why!(
                                "{}, an integer literal compared with a value that is not an \
                                 integer key",
                                render(p)
                            )),
                        };
                    }
                    if matches!(op, Eq | NotEq) && string_literal(literal) {
                        return match self.value(value, plan, phase, depth + 1)? {
                            v if v.class == Class::Varchar => Ok(v),
                            _ => Err(why!(
                                "{}, a text literal compared with a non-text value",
                                render(p)
                            )),
                        };
                    }
                    if matches!(op, Eq | NotEq | Lt | LtEq | Gt | GtEq)
                        && date_days(literal, phase, self.intervals)
                    {
                        return self.temporal(value, plan, phase, depth + 1);
                    }
                }
                Err(why!("the predicate {}", render(p)))
            }
            _ => Err(why!("the predicate {}", render(p))),
        }
    }

    /// F23b (SNB bi-14a/b): a truth value both engines compute alike, as a CASE predicate: a
    /// non-NULL boolean literal, EXISTS or NOT EXISTS (true or false; F25b plans it as a LeftMark
    /// join, whose subquery the guard discovers on its own), NOT of one, or a column all of whose
    /// definitions are one, through projections, filters, sorts, limits, aliases, joins and
    /// UNIONs, or the mark of a LeftMark join (the lowered EXISTS). A column from the NULL side of
    /// an outer join is NULL, which selects the ELSE branch in both engines (`cudf::copy_if_else`
    /// takes a NULL mask element as false). Anything else, a comparison or a stored or aggregated
    /// boolean included, stays outside. A truth value adds no provenance to the CASE.
    fn truth(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        self.visit(depth)?;
        match e {
            Expr::Alias(alias) => self.truth(&alias.expr, plan, phase, depth + 1),
            Expr::Not(inner) => self.truth(inner, plan, phase, depth + 1),
            Expr::Literal(ScalarValue::Boolean(Some(_)), _) | Expr::Exists(_) => {
                Ok(Value::integer(INT64))
            }
            // F27b (SNB bi-19/20 `coalesce(t.w > (SELECT ...), false)`): a comparison with a
            // non-NULL BOOLEAN literal for its NULL.
            Expr::ScalarFunction(function)
                if function.name() == "coalesce"
                    && matches!(
                        function.args.as_slice(),
                        [_, Expr::Literal(ScalarValue::Boolean(Some(_)), _)]
                    ) =>
            {
                match strip_alias(&function.args[0]) {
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
                        self.comparison(left, right, plan, phase, depth + 1)
                            .map_err(|why| why!("the predicate {}: {why}", render(e)))?;
                        Ok(Value::integer(INT64))
                    }
                    inner => self.truth(inner, plan, phase, depth + 1),
                }
            }
            // F27b: AND and OR of truth values (never NULL) are truth values in both engines.
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And | Operator::Or,
                right,
            }) => {
                self.truth(left, plan, phase, depth + 1)?;
                self.truth(right, plan, phase, depth + 1)
            }
            Expr::Column(column) => {
                let index = self
                    .index_of_column(plan.schema(), column)?
                    .ok_or_else(|| why!("the untraceable column {}", show(column)))?;
                self.truth_column(plan, index, phase, depth + 1)
                    .map_err(|why| why!("the predicate {}: {why}", render(e)))
            }
            _ => Err(why!("the predicate {}", render(e))),
        }
    }

    /// F27b: `left` and `right` are compared alike in both engines: two keys of one kind, or two
    /// DOUBLE values without a stored DECIMAL or an inexact aggregate ([`Value::inexact`]) in
    /// their lineage (IEEE comparisons; a NaN, which DuckDB orders above every number, is class B
    /// as in every filter).
    fn comparison(
        &mut self,
        left: &Expr,
        right: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<(), String> {
        let l = self.value(left, plan, phase, depth + 1)?;
        let r = self.value(right, plan, phase, depth + 1)?;
        let exact = |v: Value| !v.stored && !v.inexact && !v.distinct_count;
        match (l.same_kind(r) && l.is_key() && r.is_key())
            || (l.class == Class::Double && r.class == Class::Double && exact(l) && exact(r))
        {
            true => Ok(()),
            false => Err(why!(
                "the comparison of {} and {}, not of two keys of one kind or of two exact DOUBLE \
                 values",
                render(left),
                render(right)
            )),
        }
    }

    /// The output `index` of `plan` is a truth value ([`Self::truth`]).
    fn truth_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        self.visit(depth)?;
        if let LogicalPlan::Join(join) = plan {
            if join.join_type == JoinType::LeftMark && index == join.left.schema().fields().len() {
                return Ok(Value::integer(INT64));
            }
        }
        match Self::definition(plan, index)? {
            Definition::Expr(e, input) => self.truth(e, input, phase, depth + 1),
            // F27-U: a DISTINCT keeps its input's values.
            Definition::Column(input, index) | Definition::Distinct(_, input, index) => {
                self.truth_column(input, index, phase, depth + 1)
            }
            Definition::Union(inputs, index) => {
                for input in inputs {
                    self.truth_column(input, index, phase, depth + 1)?;
                }
                Ok(Value::integer(INT64))
            }
            // F27b: a recursive query column is a truth value if it is one in the static term and,
            // assuming it is one (the work table scans read it again), in the recursive term.
            Definition::Recursive(base, step, index) => {
                let key = (plan as *const LogicalPlan, index);
                if !self.truths.insert(key) {
                    return Ok(Value::integer(INT64));
                }
                let result = self
                    .truth_column(base, index, phase, depth + 1)
                    .and_then(|_| self.truth_column(step, index, phase, depth + 1));
                self.truths.remove(&key);
                result
            }
            _ => Err(why!("a boolean output of a {} node", node_name(plan))),
        }
    }

    /// A DATE or TIMESTAMP value; in the coerced plan a TIMESTAMP possibly cast to a timestamp
    /// of another unit.
    fn temporal(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let (inner, cast) = match e {
            Expr::Cast(cast)
                if phase == Phase::Coerced
                    && matches!(cast.data_type, DataType::Timestamp(_, None)) =>
            {
                (cast.expr.as_ref(), true)
            }
            e => (e, false),
        };
        match self.value(inner, plan, phase, depth + 1)? {
            v if v.class == Class::Timestamp => Ok(v),
            v if v.class == Class::Date && !cast => Ok(v),
            _ => Err(why!("{}, not a DATE or TIMESTAMP value", render(e))),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Phase 1: decide the policies of a query.

/// The decisions of one query: the active policies it turned off, with the reason.
#[derive(Default)]
pub struct Decisions {
    off: Vec<(Policy, String)>,
    /// A refusal of the statement whatever its final plan ([`check_shapes`]): a STDDEV in a
    /// written subquery, which the optimizer may remove or decorrelate (Codex F19a r2 #3).
    refused: Option<String>,
}

impl Decisions {
    fn reason(&self, policy: Policy) -> Option<&str> {
        self.off
            .iter()
            .find(|(p, _)| *p == policy)
            .map(|(_, why)| why.as_str())
    }

    fn is_on(&self, policy: Policy) -> bool {
        active(policy) && self.reason(policy).is_none()
    }

    /// F43c: whether the admitted uses of STDDEV results get their run-time checks
    /// ([`crate::stddev_checks::lower`]).
    pub fn stddev_checks(&self) -> bool {
        self.is_on(Policy::Stddev)
    }

    fn turn_off(&mut self, policy: Policy, why: String) {
        if self.is_on(policy) {
            self.off.push((policy, why));
        }
    }

    fn turn_all_off(&mut self, why: &str) {
        for policy in Policy::ALL {
            self.turn_off(policy, why.to_string());
        }
    }
}

/// The grammar in one line, for diagnostics.
const GRAMMAR: &str = "+ and - of integers, / of DOUBLE values, casts to DOUBLE, \
                       SUM/MIN/MAX/AVG/COUNT, abs, coalesce and one-branch CASE over columns with \
                       a load-manifest source type";

/// Decides every active policy for the query with the `written` and `coerced` (analyzed) plans,
/// whose statement wrote `intervals`: a policy is off if any of its candidates in either plan is
/// outside the grammar; every policy is off if a relation of the query is not a scan of a
/// load-manifest table, or if the query exceeds the budget.
pub fn decide(
    written: &LogicalPlan,
    coerced: &LogicalPlan,
    intervals: WrittenIntervals,
) -> Decisions {
    let mut decisions = Decisions::default();
    if !any_active() {
        return decisions;
    }
    // F27b: the work tables of both plans, for the tracer ([`Tracer::definition`]).
    let _written_scope = crate::recursive::Scope::enter(written);
    let _coerced_scope = crate::recursive::Scope::enter(coerced);
    let mut tracer = Tracer {
        intervals,
        dedups: deduplications(written).chain(deduplications(coerced)).collect(),
        ..Tracer::default()
    };
    // The manifest first, whatever the tracer reaches (Codex framework r3).
    if let Err(why) = manifest_relations(written, &mut tracer) {
        decisions.turn_all_off(&match tracer.exhausted {
            true => why!("GQE cannot verify the new shapes of {why}"),
            false => why!("GQE verifies new shapes only over load-manifest tables: {why}"),
        });
        return decisions;
    }
    // Codex F19a r2 #3: a STDDEV in a subquery (scalar, IN, EXISTS) is refused as written, whatever
    // decorrelation or the optimizer makes of it ([`check_stddev_outputs`] checks the final plan).
    if decisions.is_on(Policy::Stddev) && stddev_in_subquery(written) {
        let why = why!("{STDDEV_SHAPE}, as a plain output: a STDDEV in a subquery");
        decisions.refused = Some(why.clone());
        decisions.turn_off(Policy::Stddev, why);
    }
    for (plan, phase) in [(written, Phase::Written), (coerced, Phase::Coerced)] {
        if let Err(why) = discover(plan, phase, &mut decisions, &mut tracer, 0) {
            decisions.turn_all_off(&why!("GQE cannot verify the new shapes of {why}"));
            break;
        }
    }
    #[cfg(test)]
    WORK.with(|work| {
        work.set(Work {
            visits: tracer.visits,
            inspected: tracer.inspected,
        })
    });
    decisions
}

/// The work of one [`decide`]: the budget charged, and the schema fields actually inspected.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    pub visits: usize,
    pub inspected: usize,
}

#[cfg(test)]
thread_local! {
    /// The work of this thread's last [`decide`] that traced.
    pub static WORK: std::cell::Cell<Work> = const {
        std::cell::Cell::new(Work { visits: 0, inspected: 0 })
    };
}

/// F27-U (crate::distinct_on): the DISTINCT nodes of `plan` (subqueries included) that are the
/// input of a ROW_NUMBER window whose row number a filter above it compares with 1, and whose
/// ORDER BY has each DOUBLE column of the DISTINCT as a bare column. The engine checks a FLOAT64
/// order key of the window on the GPU for NaN, infinities and -0.0 over all of its input, so a
/// DOUBLE value that GQE's DISTINCT groups unlike DuckDB's fails the query; the filter keeps the
/// window in the plan.
fn deduplications(plan: &LogicalPlan) -> impl Iterator<Item = *const LogicalPlan> {
    let mut found = vec![];
    let _ = plan.apply_with_subqueries(|node| {
        let LogicalPlan::Filter(filter) = node else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let LogicalPlan::Window(window) = filter.input.as_ref() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let distinct = window.input.as_ref();
        if !matches!(distinct, LogicalPlan::Distinct(datafusion::logical_expr::Distinct::All(_))) {
            return Ok(TreeNodeRecursion::Continue);
        }
        // `CAST(rn AS Int64) = 1` or `rn = 1`.
        let Expr::BinaryExpr(BinaryExpr { left, op: Operator::Eq, right }) = &filter.predicate
        else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let rn = match left.as_ref() {
            Expr::Cast(cast) if cast.data_type == DataType::Int64 => cast.expr.as_ref(),
            e => e,
        };
        let (Expr::Column(rn), Some(1)) = (rn, integer_literal(right)) else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let width = distinct.schema().fields().len();
        let Ok(rn_index) = window.schema.index_of_column(rn) else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let Some(Expr::WindowFunction(function)) =
            rn_index.checked_sub(width).and_then(|i| window.window_expr.get(i)).map(strip_alias)
        else {
            return Ok(TreeNodeRecursion::Continue);
        };
        if function.fun.name() != "row_number" || !is_ordered_window(function) {
            return Ok(TreeNodeRecursion::Continue);
        }
        let ordered: Vec<usize> = function
            .params
            .order_by
            .iter()
            .filter_map(|s| match &s.expr {
                Expr::Column(c) => distinct.schema().index_of_column(c).ok(),
                _ => None,
            })
            .collect();
        let covered = distinct
            .schema()
            .fields()
            .iter()
            .enumerate()
            .all(|(i, f)| !f.data_type().is_floating() || ordered.contains(&i));
        if covered {
            found.push(distinct as *const LogicalPlan);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found.into_iter()
}

/// Every leaf relation of `plan` (subqueries included) is a scan of a table whose every column
/// carries its manifest source; the plan has at least one.
fn manifest_relations(plan: &LogicalPlan, tracer: &mut Tracer) -> Result<(), String> {
    fn walk(
        plan: &LogicalPlan,
        tracer: &mut Tracer,
        depth: usize,
        scans: &mut usize,
    ) -> Result<(), String> {
        tracer.visit(depth)?;
        match plan {
            LogicalPlan::TableScan(scan) if crate::recursive::work_table_name(scan).is_some() => {}
            LogicalPlan::TableScan(scan) => {
                *scans += 1;
                for field in scan.source.schema().fields() {
                    tracer.visit(depth + 1)?;
                    let metadata = field.metadata();
                    let complete = [SOURCE_TYPE_KEY, LOAD_RULE_KEY, GQE_TYPE_KEY]
                        .iter()
                        .all(|key| metadata.get(*key).is_some_and(|v| !v.is_empty()));
                    if !complete {
                        return Err(why!(
                            "the column {} of {} without a source type in the load manifest",
                            show(field.name()),
                            show(&scan.table_name)
                        ));
                    }
                }
            }
            // An empty input that the planner put for a false condition.
            LogicalPlan::EmptyRelation(empty) if !empty.produce_one_row => {}
            // F27b: a work table holds the rows of its recursive query's static and recursive
            // terms, which the walk visits; a FROM-less SELECT reads one row without columns, a
            // VALUES list only literals.
            LogicalPlan::EmptyRelation(_) => {}
            LogicalPlan::Values(values)
                if values.values.iter().flatten().all(|v| literal_source(v).is_some()) => {}
            LogicalPlan::Values(_) => {
                return Err(why!("a {} without a load-manifest table", node_name(plan)));
            }
            _ => {}
        }
        each_expression(plan, |e| subqueries(e, tracer, depth + 1, scans))?;
        each_input(plan, |child| walk(child, tracer, depth + 1, scans))
    }
    fn subqueries(
        e: &Expr,
        tracer: &mut Tracer,
        depth: usize,
        scans: &mut usize,
    ) -> Result<(), String> {
        tracer.visit(depth)?;
        match e {
            Expr::ScalarSubquery(subquery) => walk(&subquery.subquery, tracer, depth + 1, scans)?,
            Expr::Exists(exists) => walk(&exists.subquery.subquery, tracer, depth + 1, scans)?,
            Expr::InSubquery(in_subquery) => {
                walk(&in_subquery.subquery.subquery, tracer, depth + 1, scans)?
            }
            _ => {}
        }
        each_child(e, |c| subqueries(c, tracer, depth + 1, scans))
    }
    let mut scans = 0;
    walk(plan, tracer, 0, &mut scans)?;
    match scans {
        0 => Err("a query without a table".into()),
        _ => Ok(()),
    }
}

/// Every plan node and expression node of `plan` (subqueries included), charged at its depth;
/// each candidate is checked where it is found, without copying it.
fn discover(
    plan: &LogicalPlan,
    phase: Phase,
    decisions: &mut Decisions,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    tracer.visit(depth)?;
    decide_node(plan, phase, decisions, tracer, depth);
    if tracer.exhausted {
        return Err("a query too large to verify".into());
    }
    let input = expression_plan(plan);
    each_expression(plan, |e| {
        discover_expr(e, false, input, phase, decisions, tracer, depth + 1)
    })?;
    each_input(plan, |child| {
        discover(child, phase, decisions, tracer, depth + 1)
    })
}

/// `as_double`: `e` is the operand of a cast to DOUBLE.
fn discover_expr(
    e: &Expr,
    as_double: bool,
    input: &LogicalPlan,
    phase: Phase,
    decisions: &mut Decisions,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    tracer.visit(depth)?;
    match e {
        Expr::ScalarFunction(function) if function.name() == "nullif" => {
            if decisions.is_on(Policy::NullIf)
                && let Err(why) =
                    verified_nullif(&function.args, as_double, input, phase, tracer, depth)
            {
                decisions.turn_off(
                    Policy::NullIf,
                    why!("{NULLIF_SHAPE}: {why} in {}", render(e)),
                );
            }
            if tracer.exhausted {
                return Err("a query too large to verify".into());
            }
        }
        Expr::ScalarFunction(function) if function.name() == "ln" => {
            if decisions.is_on(Policy::Ln) {
                let verified = match function.args.as_slice() {
                    [argument] => ln_argument(argument, input, phase, tracer, depth + 1),
                    _ => Err(why!("{}, not one argument", render(e))),
                };
                if let Err(why) = verified {
                    decisions.turn_off(Policy::Ln, why!("{LN_SHAPE}: {why}"));
                }
            }
            if tracer.exhausted {
                return Err("a query too large to verify".into());
            }
        }
        Expr::ScalarFunction(function) if function.name() == "round" => {
            if decisions.is_on(Policy::Round)
                && let Some(why) = unverified_round(&function.args, e, input, phase, tracer, depth)
            {
                decisions.turn_off(Policy::Round, why);
            }
            if tracer.exhausted {
                return Err("a query too large to verify".into());
            }
        }
        Expr::ScalarSubquery(subquery) => {
            discover(&subquery.subquery, phase, decisions, tracer, depth + 1)?
        }
        Expr::Exists(exists) => discover(
            &exists.subquery.subquery,
            phase,
            decisions,
            tracer,
            depth + 1,
        )?,
        Expr::InSubquery(in_subquery) => discover(
            &in_subquery.subquery.subquery,
            phase,
            decisions,
            tracer,
            depth + 1,
        )?,
        _ => {}
    }
    let casts_to_double = matches!(e, Expr::Cast(cast) if cast.data_type == DataType::Float64);
    each_child(e, |c| {
        discover_expr(
            c,
            casts_to_double,
            input,
            phase,
            decisions,
            tracer,
            depth + 1,
        )
    })
}

/// The reason of the OrderedWindow policy (F19a).
const ORDERED_WINDOW_SHAPE: &str = "GQE supports ordered windows only as RANK or ROW_NUMBER over \
                                    integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a \
                                    DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, \
                                    ordered by keys and DOUBLE columns, without PARTITION BY";

/// The reason of the Ln policy (F19a).
const LN_SHAPE: &str = "GQE supports ln only of a DOUBLE column, the midpoint c1 / 2 + c2 / 2 of \
                        two, or an admitted LAG of either";

/// The reason of the Stddev policy (F19a).
const STDDEV_SHAPE: &str = "GQE supports STDDEV only as STDDEV_SAMP of ln(a) - ln(b) or ln(a) of \
                            the forms that ln admits or of an INTEGER column, grouped by keys";

/// F19a: a window that GQE computes in the ordered-window task: RANK, ROW_NUMBER or LAG with an
/// ORDER BY. Every other ordered window keeps the base behavior (the engine refuses it).
fn is_ordered_window(function: &WindowFunction) -> bool {
    matches!(function.fun.name(), "rank" | "row_number" | "lag")
        && !function.params.order_by.is_empty()
}

/// The reason of the RunningWindow policy (F34).
pub(crate) const RUNNING_WINDOW_SHAPE: &str = "GQE supports running windows only as SUM, MIN or \
                                               MAX of integers or of exact DECIMAL sums (MIN and \
                                               MAX also of DATE or TIMESTAMP values), partitioned \
                                               and ordered by keys, over UNBOUNDED PRECEDING to \
                                               CURRENT ROW";

/// F34: a candidate running window: SUM, MIN or MAX with an ORDER BY (any frame; the frame is
/// verified). RANK, ROW_NUMBER and LAG are F19a's; other ordered aggregates keep the base.
fn is_running_window(function: &WindowFunction) -> bool {
    matches!(function.fun.name(), "sum" | "min" | "max") && !function.params.order_by.is_empty()
}

/// F34: the value of the running window `function` over `input`, or why it is outside F34. The
/// frame is `UNBOUNDED PRECEDING` to `CURRENT ROW` (ROWS or RANGE: the GPU refuses peers, so they
/// agree), the partition and order keys are keys, and the argument is an exact DECIMAL sum
/// (crate::rank's lowering computes the window over its K; its GROUP BY keys must be keys) or a
/// value of the grammar: an integer for SUM (BIGINT), an integer, DATE or TIMESTAMP for MIN and
/// MAX, without a stored DECIMAL or a DOUBLE aggregate.
fn verified_running_window(
    function: &WindowFunction,
    input: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<Value, String> {
    use datafusion::logical_expr::{WindowFrameBound, WindowFrameUnits};
    let params = &function.params;
    if params.distinct || params.filter.is_some() || params.null_treatment.is_some() {
        return Err("DISTINCT, FILTER or a null treatment".into());
    }
    let frame = &params.window_frame;
    if !matches!(frame.units, WindowFrameUnits::Rows | WindowFrameUnits::Range)
        || !matches!(&frame.start_bound, WindowFrameBound::Preceding(v) if v.is_null())
        || !matches!(frame.end_bound, WindowFrameBound::CurrentRow)
    {
        return Err(why!("the frame {frame}"));
    }
    let [argument] = params.args.as_slice() else {
        return Err("not one argument".into());
    };
    for key in params
        .partition_by
        .iter()
        .chain(params.order_by.iter().map(|s| &s.expr))
    {
        tracer.key(key, input, phase, depth + 1)?;
    }
    // r3b (Codex review-f34r3-f35-r2): an integer ORDER BY key is read before any aggregate or
    // non-running window could wrap it in INT64 (a wrapped partition-only SUM reverses the order
    // the running window follows), as the argument below.
    for key in params.order_by.iter().map(|s| &s.expr) {
        let integer = key
            .get_type(input.schema())
            .map_or(true, |t| t.is_integer());
        if integer && tracer.aggregated(key, input, depth + 1)? {
            return Err(why!(
                "the ORDER BY key {}, an integer computed by an aggregate",
                render(key)
            ));
        }
    }
    if crate::rank::running_sum_key(argument, input, phase == Phase::Written) {
        tracer.lineage_aggregates(
            argument,
            input,
            depth + 1,
            &mut |tracer, node, input, groups| {
                tracer.group_keys(node, input, groups, phase, depth + 1)
            },
        )?;
        return Ok(Value::of(Class::Decimal));
    }
    // The analyzer widens a SUM's narrower integer argument to BIGINT.
    let argument = match (phase, argument) {
        (Phase::Coerced, Expr::Cast(cast))
            if cast.data_type == DataType::Int64
                && cast
                    .expr
                    .get_type(input.schema())
                    .is_ok_and(|t| is_narrow(integer_type(&t))) =>
        {
            cast.expr.as_ref()
        }
        (_, argument) => argument,
    };
    let v = tracer.value(argument, input, phase, depth + 1)?;
    let exact = !v.stored && !v.float_aggregate && !v.distinct_count;
    // F34 r2: an integer is read before any aggregate could wrap it in INT64 (an unchecked
    // grouped SUM(BIGINT) wraps silently); the exact DECIMAL sums are lowered above.
    if v.class == Class::Integer && tracer.aggregated(argument, input, depth + 1)? {
        return Err(why!(
            "{}, an integer computed by an aggregate",
            render(argument)
        ));
    }
    match function.fun.name() {
        "sum" if exact && v.class == Class::Integer => Ok(Value::integer(INT64)),
        "min" | "max"
            if exact && matches!(v.class, Class::Integer | Class::Date | Class::Timestamp) =>
        {
            Ok(v)
        }
        _ => Err(why!(
            "{}, not a value that the running window computes as DuckDB does",
            render(argument)
        )),
    }
}

/// F19a: the STDDEV aggregates (DataFusion's `stddev` is STDDEV_SAMP; every variant is a
/// candidate, only STDDEV_SAMP is admitted).
fn is_stddev(name: &str) -> bool {
    matches!(name, "stddev" | "stddev_samp" | "stddev_pop")
}

/// `e` without the casts that the analyzer adds in the coerced plan (to DOUBLE or DECIMAL, the
/// planning types of a stored FLOAT64 column); in the written plan `e` itself.
fn without_coercions(e: &Expr, phase: Phase) -> &Expr {
    match (phase, strip_alias(e)) {
        (Phase::Coerced, Expr::Cast(cast))
            if matches!(cast.data_type, DataType::Float64 | DataType::Decimal128(..)) =>
        {
            without_coercions(&cast.expr, phase)
        }
        (_, e) => e,
    }
}

/// `e` is a bare column whose source is a manifest DOUBLE column (not a stored DECIMAL), through
/// aliases, column projections, filters, sorts, limits, subquery aliases, join sides and window
/// inputs only (Codex F19a r1 #4): every definition on the way is a bare column (in the coerced
/// plan also with the analyzer's casts to DOUBLE or DECIMAL, which the written plan does not
/// have), never a computation such as `price / amount` or a written cast.
fn double_column(
    e: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    let mut e = without_coercions(e, phase);
    let mut plan = plan;
    loop {
        tracer.visit(depth)?;
        let Expr::Column(column) = e else {
            return Err(why!("{}, not a manifest DOUBLE column", render(e)));
        };
        let mut index = tracer
            .index_of_column(plan.schema(), column)?
            .ok_or_else(|| why!("the untraceable column {}", show(column)))?;
        loop {
            tracer.visit(depth)?;
            match Tracer::definition(plan, index)? {
                Definition::Column(input, i) => (plan, index) = (input, i),
                Definition::Expr(definition, input) => {
                    (e, plan) = (without_coercions(definition, phase), input);
                    break;
                }
                Definition::Source(field) => {
                    return match source_value(field)? {
                        v if v.class == Class::Double && !v.stored && !v.float_aggregate => Ok(()),
                        _ => Err(why!("{}, not a manifest DOUBLE column", show(column))),
                    };
                }
                _ => return Err(why!("{}, not a manifest DOUBLE column", show(column))),
            }
        }
    }
}

/// `e` is the literal 2, as written (an integer) or coerced (cast to DOUBLE or DECIMAL, or folded).
fn literal_two(e: &Expr, phase: Phase) -> bool {
    match without_coercions(e, phase) {
        Expr::Literal(ScalarValue::Float64(Some(v)), _) => phase == Phase::Coerced && *v == 2.0,
        Expr::Literal(ScalarValue::Decimal128(Some(v), _, s), _) => {
            phase == Phase::Coerced
                && *s >= 0
                && 10i128.checked_pow(*s as u32).and_then(|f| f.checked_mul(2)) == Some(*v)
        }
        e => integer_literal(e) == Some(2),
    }
}

/// `e` is one of the two DOUBLE forms of the trading queries: a manifest DOUBLE column `c`, or the
/// midpoint `c1 / 2 + c2 / 2` of two. Both engines compute the midpoint with the same IEEE
/// operations (a division by 2 and one addition of DOUBLEs).
fn trading_value(
    e: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    tracer.visit(depth)?;
    match without_coercions(e, phase) {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        }) => {
            for half in [left, right] {
                match without_coercions(half, phase) {
                    Expr::BinaryExpr(BinaryExpr {
                        left,
                        op: Operator::Divide,
                        right,
                    }) if literal_two(right, phase) => {
                        double_column(left, plan, phase, tracer, depth + 1)?
                    }
                    _ => return Err(why!("{}, not c / 2", render(half))),
                }
            }
            Ok(())
        }
        _ => double_column(e, plan, phase, tracer, depth + 1),
    }
}

/// The window function that defines column `e` of `plan` (through aliases, projections of
/// columns, filters, sorts, limits and subquery aliases), with its input.
fn window_column<'a>(
    e: &'a Expr,
    plan: &'a LogicalPlan,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(&'a WindowFunction, &'a LogicalPlan), String> {
    let mut e = e;
    let mut plan = plan;
    loop {
        tracer.visit(depth)?;
        match strip_alias(e) {
            Expr::WindowFunction(function) => return Ok((function, plan)),
            Expr::Column(column) => {
                let mut index = tracer
                    .index_of_column(plan.schema(), column)?
                    .ok_or_else(|| why!("the untraceable column {}", show(column)))?;
                loop {
                    tracer.visit(depth)?;
                    match Tracer::definition(plan, index)? {
                        Definition::Column(input, i) => (plan, index) = (input, i),
                        Definition::Expr(definition, input) => {
                            (e, plan) = (definition, input);
                            break;
                        }
                        _ => return Err(why!("{}, not a window output", show(column))),
                    }
                }
            }
            other => return Err(why!("{}, not a window output", render(other))),
        }
    }
}

/// Why the ordered window `function` over `input` is outside F19a, or `Ok`.
fn verified_ordered_window(
    function: &WindowFunction,
    input: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    let params = &function.params;
    if params.distinct || params.filter.is_some() || params.null_treatment.is_some() {
        return Err("DISTINCT, FILTER or a null treatment".into());
    }
    match (function.fun.name(), params.args.as_slice()) {
        ("rank" | "row_number", []) => {
            // RANK gives peers one rank whatever their order; ROW_NUMBER needs unique (partition,
            // order) tuples, which the engine checks on the GPU (Codex F19 design review #1).
            // F28 admits only RANK over the outputs of grouping sets (Codex F28a r1 m4).
            if function.fun.name() == "row_number" {
                for key in params
                    .partition_by
                    .iter()
                    .chain(params.order_by.iter().map(|s| &s.expr))
                {
                    tracer.lineage_aggregates(key, input, depth + 1, &mut |_, _, _, groups| {
                        match groups.iter().any(|g| matches!(g, Expr::GroupingSet(_))) {
                            true => Err("ROW_NUMBER over a grouping-set output".to_string()),
                            false => Ok(()),
                        }
                    })?;
                }
            }
            for key in &params.partition_by {
                tracer.key(key, input, phase, depth + 1)?;
            }
            for sort in &params.order_by {
                // F27b (SNB bi-15/19 `DISTINCT ON (...) ... ORDER BY ..., w`): a ROW_NUMBER order
                // key may be a DOUBLE value computed row by row (no stored DECIMAL, no DOUBLE
                // aggregate): the engine refuses a NaN, an infinity or -0.0 in a FLOAT64 order key
                // on the GPU (ordered_window.cpp), so both engines order the same values alike.
                if function.fun.name() == "row_number"
                    && matches!(
                        tracer.value(&sort.expr, input, phase, depth + 1),
                        Ok(v) if v.class == Class::Double && !v.stored && !v.float_aggregate
                    )
                {
                    continue;
                }
                if let Err(why) = tracer.key(&sort.expr, input, phase, depth + 1) {
                    // F22a (crate::rank): in its attempt, a RANK order key that is an exact
                    // DOUBLE value of stored DECIMALs, which the lowering computes as DuckDB.
                    let rank = function.fun.name() == "rank";
                    if !(rank
                        && crate::rank::enabled()
                        && crate::rank::exact_key(&sort.expr, input, phase == Phase::Written))
                    {
                        return Err(why);
                    }
                    // The exception covers the exact measure only: the keys of every grouping-set
                    // aggregate (F28) in its lineage must pass on their own (Codex F28a r1 A3).
                    // An ordinary GROUP BY keeps F22a's path as before (Codex F28a r2) for the
                    // measures F22a admitted; the measures F28 adds check every aggregate's keys
                    // (Codex F28a r3).
                    let f22a = crate::rank::f22a_key(&sort.expr, input, phase == Phase::Written);
                    tracer.lineage_aggregates(
                        &sort.expr,
                        input,
                        depth + 1,
                        &mut |tracer, node, input, groups| match f22a
                            && !groups.iter().any(|g| matches!(g, Expr::GroupingSet(_)))
                        {
                            true => Ok(()),
                            false => tracer.group_keys(node, input, groups, phase, depth + 1),
                        },
                    )?;
                    crate::rank::note();
                }
            }
            Ok(())
        }
        ("lag", [argument, offset @ ..]) => {
            // Only the implicit offset 1 or a written integer 1 (Codex F19 design review #10).
            match offset {
                [] => {}
                [one] if integer_literal(without_coercions(one, phase)) == Some(1) => {}
                _ => return Err("an offset other than 1 or a default value".into()),
            }
            if !params.partition_by.is_empty() {
                return Err("a PARTITION BY".into());
            }
            // Order keys: keys, or DOUBLE columns, which the engine checks on the GPU for NaN,
            // infinities and -0.0 (Codex F19 design review #7), as it checks the argument.
            for sort in &params.order_by {
                if tracer.key(&sort.expr, input, phase, depth + 1).is_err() {
                    double_column(&sort.expr, input, phase, tracer, depth + 1)?;
                }
            }
            trading_value(argument, input, phase, tracer, depth + 1)
        }
        _ => Err("a function or argument list outside F19a".into()),
    }
}

/// The argument of an admitted `ln` (cast to DOUBLE by the analyzer): a trading value, or a column
/// defined by an admitted LAG of one.
fn ln_argument(
    e: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    let e = without_coercions(e, phase);
    if trading_value(e, plan, phase, tracer, depth + 1).is_ok() {
        return Ok(());
    }
    if tracer.exhausted {
        return Err("a query too large to verify".into());
    }
    let (function, input) = window_column(e, plan, tracer, depth + 1)?;
    if function.fun.name() != "lag" || !is_ordered_window(function) {
        return Err(why!("{}, not a trading value or a LAG of one", render(e)));
    }
    verified_ordered_window(function, input, phase, tracer, depth + 1)
}

/// The argument of an admitted STDDEV: `ln(a) - ln(b)` or `ln(a)` of admitted `ln` arguments, as
/// an expression or a column defined by one.
fn log_return(
    e: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    tracer.visit(depth)?;
    let ln = |e: &Expr, tracer: &mut Tracer| -> Result<(), String> {
        match without_coercions(e, phase) {
            Expr::ScalarFunction(function) if function.name() == "ln" => {
                match function.args.as_slice() {
                    [argument] => ln_argument(argument, plan, phase, tracer, depth + 1),
                    _ => Err(why!("{}, not ln of one argument", render(e))),
                }
            }
            _ => Err(why!("{}, not ln", render(e))),
        }
    };
    match without_coercions(e, phase) {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Minus,
            right,
        }) => {
            ln(left, tracer)?;
            ln(right, tracer)
        }
        Expr::ScalarFunction(_) => ln(e, tracer),
        Expr::Column(column) => {
            let index = tracer
                .index_of_column(plan.schema(), column)?
                .ok_or_else(|| why!("the untraceable column {}", show(column)))?;
            match Tracer::definition(plan, index)? {
                Definition::Column(input, i) => {
                    let field = input.schema().qualified_field(i);
                    let column = Expr::Column(Column::from(field));
                    log_return(&column, input, phase, tracer, depth + 1)
                }
                Definition::Expr(definition, input) => {
                    log_return(definition, input, phase, tracer, depth + 1)
                }
                _ => Err(why!("{}, not a log return", show(column))),
            }
        }
        other => Err(why!("{}, not a log return", render(other))),
    }
}

/// Why the STDDEV `function` of `aggregate` is outside F19a, or `Ok`.
fn verified_stddev(
    aggregate: &datafusion::logical_expr::Aggregate,
    function: &datafusion::logical_expr::expr::AggregateFunction,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    let params = &function.params;
    if !matches!(function.func.name(), "stddev" | "stddev_samp") {
        return Err("only STDDEV_SAMP".into());
    }
    if params.distinct
        || params.filter.is_some()
        || !params.order_by.is_empty()
        || params.null_treatment.is_some()
    {
        return Err("DISTINCT, FILTER, ORDER BY or a null treatment".into());
    }
    // The engine joins the group means back on the keys, null-safely, so a key must equal itself
    // in the join as in the grouping: integer, DATE, TIMESTAMP or VARCHAR keys (no DOUBLE, whose
    // NaN is not equal to itself, and no stored FLOAT64 that the server advertises as DECIMAL),
    // no grouping sets. The keys are computed as in every base aggregate; only their type is
    // checked here.
    for key in &aggregate.group_expr {
        tracer.visit(depth + 1)?;
        if matches!(key, Expr::GroupingSet(_)) {
            return Err("a grouping set".into());
        }
        let joinable = match key.get_type(aggregate.input.schema()) {
            Ok(t) => {
                t.is_integer()
                    || matches!(
                        t,
                        DataType::Date32 | DataType::Timestamp(..) | DataType::Utf8
                    )
            }
            Err(_) => false,
        };
        if !joinable {
            return Err(why!(
                "the key {}, not an integer, DATE, TIMESTAMP or VARCHAR",
                render(key)
            ));
        }
    }
    match params.args.as_slice() {
        [argument] if integer_argument(argument, &aggregate.input, phase) => Ok(()),
        [argument] => log_return(argument, &aggregate.input, phase, tracer, depth + 1),
        _ => Err("not one argument".into()),
    }
}

/// F43c (Prod-DS query_5): a STDDEV argument that is an integer column of at most 32 bits (in the
/// coerced plan under DataFusion's cast to DOUBLE). DuckDB's STDDEV_SAMP casts it to DOUBLE, which
/// is exact; GQE's two-pass STDDEV differs from DuckDB's in the last bits only (as for a log
/// return), which [`check_stddev_outputs`] confines.
fn integer_argument(e: &Expr, plan: &LogicalPlan, phase: Phase) -> bool {
    match without_coercions(e, phase) {
        e @ Expr::Column(_) => matches!(
            e.get_type(plan.schema()),
            Ok(DataType::Int8 | DataType::Int16 | DataType::Int32)
        ),
        _ => false,
    }
}

/// The reason of the NullIf policy.
const NULLIF_SHAPE: &str = "GQE supports nullif only of an integer COUNT cast to DECIMAL (Prod-DS \
                            query_40) or of a stored DECIMAL or its MIN/MAX (Prod-DS query_76), \
                            compared with zero and cast to DOUBLE at once";

/// The first operand of an admitted `nullif` without the cast to DECIMAL: `CAST(x AS DECIMAL(p,
/// s))`, which the analyzer may widen to `DECIMAL(p', s)` (p' >= p) for the comparison. GQE stores
/// both DECIMALs as FLOAT64 (`decimal_type` double_), so the written and the coerced result types
/// are the same column, and the DOUBLE cast above the call removes the type (Codex F17 design
/// review #6).
fn decimal_cast_operand(value: &Expr) -> Option<&Expr> {
    fn decimal(e: &Expr) -> Option<(&datafusion::logical_expr::Cast, u8, i8)> {
        match e {
            Expr::Cast(cast) => match cast.data_type {
                DataType::Decimal128(p, s) if s >= 0 && (s as u8) <= p => Some((cast, p, s)),
                _ => None,
            },
            _ => None,
        }
    }
    let (cast, p, s) = decimal(value)?;
    match decimal(&cast.expr) {
        Some((inner, q, t)) if t == s && q <= p => Some(&inner.expr),
        Some(_) => None,
        None => Some(&cast.expr),
    }
}

/// A literal zero: an integer 0 or a DECIMAL 0 of any scale, exact in FLOAT64 (Codex F17 design
/// review #7: no other literal).
/// The analyzer coerces the zero to the common DECIMAL type of the comparison.
fn zero_literal(value: &Expr) -> bool {
    match value {
        Expr::Literal(ScalarValue::Decimal128(Some(0), _, _), _) => true,
        Expr::Cast(cast) if matches!(cast.data_type, DataType::Decimal128(..)) => {
            zero_literal(&cast.expr)
        }
        e => integer_literal(e) == Some(0),
    }
}

/// F30: the other operand of the NULLIF of an exact DECIMAL: a zero ([`zero_literal`]), or the
/// DOUBLE 0.0 (written, or the analyzer's common type where the DECIMAL is planned as DOUBLE).
fn zero_operand(value: &Expr) -> bool {
    match value {
        Expr::Literal(ScalarValue::Float64(Some(z)), _) => *z == 0.0,
        Expr::Cast(cast)
            if matches!(cast.data_type, DataType::Float64 | DataType::Decimal128(..)) =>
        {
            zero_operand(&cast.expr)
        }
        e => zero_literal(e),
    }
}

/// F30: the first operand of the NULLIF of an exact DECIMAL without its lossless DECIMAL casts
/// (the analyzer's common type of the comparison): a cast from `DECIMAL(q, t)` to `DECIMAL(p, s)`
/// with `s >= t` and `p - s >= q - t` keeps every value. A cast that drops a digit rounds in
/// DuckDB and not in FLOAT64, and any other cast is refused (`None`).
fn decimal_operand<'a>(value: &'a Expr, plan: &LogicalPlan) -> Option<&'a Expr> {
    match value {
        Expr::Cast(cast) => {
            let DataType::Decimal128(p, s) = cast.data_type else {
                return None;
            };
            let DataType::Decimal128(q, t) = cast.expr.get_type(plan.schema()).ok()? else {
                return None;
            };
            let lossless = s >= t && i16::from(p) - i16::from(s) >= i16::from(q) - i16::from(t);
            lossless.then(|| decimal_operand(&cast.expr, plan)).flatten()
        }
        Expr::TryCast(_) => None,
        e => Some(e),
    }
}

/// F30: the final-plan form of [`decimal_operand`] (no types at hand): no cast, or casts to
/// DECIMAL only; the lossless widths were verified in phase 1 on the written and coerced plans.
fn decimal_operand_shape(value: &Expr) -> bool {
    match value {
        Expr::Cast(cast) => {
            matches!(cast.data_type, DataType::Decimal128(..)) && decimal_operand_shape(&cast.expr)
        }
        Expr::TryCast(_) => false,
        _ => true,
    }
}

/// Whether `nullif(args)` has Prod-DS query_40's shape: the operand is an integer COUNT cast to
/// DECIMAL (traced to the `count` aggregate output; a SUM, MIN/MAX, UNION, DISTINCT or table
/// column is not one, Codex F17 design review #8), the other operand is zero, and the result is
/// cast to DOUBLE at once (`as_double`). The COUNT is also a grammar value, so the keys of its
/// aggregate are checked. A COUNT of at least 10^(p - s) makes DuckDB's cast raise, GQE's not:
/// the inherited cast (class B).
fn verified_nullif(
    args: &[Expr],
    as_double: bool,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<(), String> {
    if !as_double {
        return Err("a result that is not cast to DOUBLE at once".into());
    }
    let [value, other] = args else {
        return Err("not two operands".into());
    };
    // query_40: an integer COUNT cast to DECIMAL (a value outside the base grammar may still be
    // an exact DECIMAL below).
    if zero_literal(other)
        && let Some(count) = decimal_cast_operand(value)
        && matches!(tracer.value(count, plan, phase, depth + 1), Ok(v) if v.class == Class::Integer)
    {
        return tracer.count(count, plan, depth + 1);
    }
    if tracer.exhausted {
        return Err("a query too large to verify".into());
    }
    // F30 (query_76): an exact DECIMAL, under lossless DECIMAL casts only.
    if !zero_operand(other) {
        return Err(why!("the operand {}, not a literal zero", render(other)));
    }
    let operand = decimal_operand(value, plan).ok_or_else(|| {
        why!("the operand {}, not a COUNT or a DECIMAL under a lossless cast", render(value))
    })?;
    // Traced by a tracer of its own with the operand's CASE predicates (`nullif_operand`), its
    // visits charged to the query's budget.
    let mut own = Tracer {
        intervals: tracer.intervals,
        visits: tracer.visits,
        nullif_operand: true,
        ..Tracer::default()
    };
    let verified = own
        .value(operand, plan, phase, depth + 1)
        .and_then(|v| match v {
            v if v.class == Class::Decimal && !v.float_aggregate && !v.distinct_count => Ok(()),
            _ => Err(why!(
                "the value {}, not an integer COUNT or a stored DECIMAL",
                render(operand)
            )),
        })
        .and_then(|()| own.min_max_lineage(operand, plan, depth + 1));
    tracer.visits = own.visits;
    tracer.inspected += own.inspected;
    tracer.exhausted |= own.exhausted;
    verified
}

/// F28: the distinct keys of an aggregate over an expanded grouping set (F12: several sets), in
/// output order.
fn grouping_set_keys(a: &datafusion::logical_expr::Aggregate) -> Option<Vec<&Expr>> {
    match a.group_expr.as_slice() {
        [Expr::GroupingSet(set)] if expanded_set(set) => Some(set.distinct_expr()),
        _ => None,
    }
}

/// F28: whether F12 expands `set` into a UNION ALL of plain aggregates (more than one set), whose
/// `GROUPING()` F13 projects as an INT64 literal per branch.
fn expanded_set(set: &datafusion::logical_expr::GroupingSet) -> bool {
    use datafusion::logical_expr::GroupingSet;
    match set {
        GroupingSet::Rollup(keys) => !keys.is_empty(),
        GroupingSet::Cube(keys) => !keys.is_empty(),
        GroupingSet::GroupingSets(sets) => sets.len() > 1,
    }
}

/// F28 (F13): `GROUPING(k, ...)` of an aggregate over an expanded grouping set (`grouping` as
/// written, the placeholder `gqe_grouping` after the analyzer), every argument one of its keys:
/// `Some(Ok(()))`, an INT64 value (DuckDB BIGINT, F13's literal per branch); `Some(Err)` for another
/// `GROUPING()` of such an aggregate; `None` if `e` is no `GROUPING()` call there.
fn grouping_call(e: &Expr, groups: &[Expr]) -> Option<Result<(), String>> {
    let e = match e {
        Expr::Alias(alias) => alias.expr.as_ref(),
        e => e,
    };
    let Expr::AggregateFunction(function) = e else {
        return None;
    };
    if !matches!(function.func.name(), "grouping" | "gqe_grouping") {
        return None;
    }
    let [Expr::GroupingSet(set)] = groups else {
        return None;
    };
    if !expanded_set(set) {
        return None;
    }
    let keys = set.distinct_expr();
    let params = &function.params;
    let plain = !params.distinct
        && params.filter.is_none()
        && params.order_by.is_empty()
        && params.null_treatment.is_none()
        && !params.args.is_empty();
    Some(
        match plain && params.args.iter().all(|a| keys.contains(&a)) {
            true => Ok(()),
            false => Err(why!("{}, not GROUPING() of the grouping keys", render(e))),
        },
    )
}

/// The sort keys, FULL join conditions and partition-only AVG/MIN/MAX windows of `node`.
fn decide_node(
    node: &LogicalPlan,
    phase: Phase,
    decisions: &mut Decisions,
    tracer: &mut Tracer,
    depth: usize,
) {
    let mut off: Vec<(Policy, String)> = vec![];
    let [sort_key, full_join, window_argument, window_key] = [
        Policy::SortKey,
        Policy::FullJoin,
        Policy::WindowArgument,
        Policy::WindowKey,
    ]
    .map(|p| decisions.is_on(p));
    let depth = depth + 1;
    // F34: every running SUM, MIN or MAX window.
    if let LogicalPlan::Window(window) = node
        && decisions.is_on(Policy::RunningWindow)
    {
        for expr in &window.window_expr {
            let Expr::WindowFunction(function) = strip_alias(expr) else {
                continue;
            };
            if !is_running_window(function) {
                continue;
            }
            if let Err(why) =
                verified_running_window(function, &window.input, phase, tracer, depth)
            {
                off.push((
                    Policy::RunningWindow,
                    why!("{RUNNING_WINDOW_SHAPE}: {why} in {}", render(expr)),
                ));
                break;
            }
        }
    }
    match node {
        // Every sort key, also a bare column: the optimizer can inline a computed column.
        LogicalPlan::Sort(sort) if sort_key => {
            for key in &sort.expr {
                let checked = tracer
                    .value(&key.expr, &sort.input, phase, depth)
                    // Keys only: no DOUBLE (NaN, -0.0 and infinite orders, r4).
                    .and_then(|v| match v.is_key() {
                        false => Err(why!(
                            "the value {}, not an integer, DATE, TIMESTAMP or VARCHAR value \
                             without a stored DECIMAL",
                            render(&key.expr)
                        )),
                        true => Ok(()),
                    });
                // F31 (crate::rank): in the F22a attempt, `S - A` (a DECIMAL SUM minus the
                // partition-only window AVG of DECIMAL SUMs) or A itself, which the lowering
                // computes as DuckDB; the GROUP BY keys of every aggregate in its lineage must be
                // grammar keys (Codex F28a r3).
                let checked = match checked {
                    Err(why)
                        if crate::rank::enabled()
                            && crate::rank::f31_key(
                                &key.expr,
                                &sort.input,
                                phase == Phase::Written,
                            ) =>
                    {
                        tracer
                            .lineage_aggregates(
                                &key.expr,
                                &sort.input,
                                depth + 1,
                                &mut |tracer, node, input, groups| {
                                    tracer.group_keys(node, input, groups, phase, depth + 1)
                                },
                            )
                            .map(|()| crate::rank::note())
                            .map_err(|_| why)
                    }
                    checked => checked,
                };
                if let Err(why) = checked {
                    off.push((
                        Policy::SortKey,
                        why!(
                            "GQE does not support a computed sort key over {why} (only {GRAMMAR})"
                        ),
                    ));
                    break;
                }
            }
        }
        LogicalPlan::Join(join) if full_join && join.join_type == JoinType::Full => {
            let mut operands: Vec<(&Expr, &LogicalPlan)> = vec![];
            for (left, right) in &join.on {
                operands.push((left, &join.left));
                operands.push((right, &join.right));
            }
            let mut why = None;
            // ON conditions before the optimizer extracts the equijoin keys: equalities only.
            let mut conjuncts: Vec<&Expr> = join.filter.iter().collect();
            while let Some(conjunct) = conjuncts.pop() {
                if let Err(exhausted) = tracer.visit(depth) {
                    why = Some(exhausted);
                    break;
                }
                match conjunct {
                    Expr::BinaryExpr(BinaryExpr {
                        left,
                        op: Operator::And,
                        right,
                    }) => {
                        conjuncts.push(left);
                        conjuncts.push(right);
                    }
                    Expr::BinaryExpr(BinaryExpr {
                        left,
                        op: Operator::Eq,
                        right,
                    }) => {
                        operands.push((left, node));
                        operands.push((right, node));
                    }
                    other => {
                        why = Some(why!("the condition {}, not an equality", render(other)));
                        break;
                    }
                }
            }
            for (operand, input) in operands {
                if why.is_some() {
                    break;
                }
                why = tracer.key(operand, input, phase, depth).err();
            }
            if let Some(why) = why {
                off.push((
                    Policy::FullJoin,
                    why!("GQE does not support a FULL OUTER join condition over {why}"),
                ));
            }
        }
        LogicalPlan::Window(window) if decisions.is_on(Policy::OrderedWindow) => {
            for expr in &window.window_expr {
                let Expr::WindowFunction(function) = strip_alias(expr) else {
                    continue;
                };
                if !is_ordered_window(function) {
                    continue;
                }
                if let Err(why) =
                    verified_ordered_window(function, &window.input, phase, tracer, depth)
                {
                    off.push((
                        Policy::OrderedWindow,
                        why!("{ORDERED_WINDOW_SHAPE}: {why} in {}", render(expr)),
                    ));
                    break;
                }
            }
            if window_argument || window_key {
                decide_partition_windows(window, phase, &mut off, tracer, depth, decisions);
            }
        }
        LogicalPlan::Aggregate(aggregate) if decisions.is_on(Policy::Stddev) => {
            for expr in &aggregate.aggr_expr {
                let Expr::AggregateFunction(function) = strip_alias(expr) else {
                    continue;
                };
                if !is_stddev(function.func.name()) {
                    continue;
                }
                if let Err(why) = verified_stddev(aggregate, function, phase, tracer, depth) {
                    off.push((
                        Policy::Stddev,
                        why!("{STDDEV_SHAPE}: {why} in {}", render(expr)),
                    ));
                    break;
                }
            }
        }
        LogicalPlan::Window(window) if window_argument || window_key => {
            decide_partition_windows(window, phase, &mut off, tracer, depth, decisions);
        }
        _ => {}
    }
    for (policy, why) in off {
        decisions.turn_off(policy, why);
    }
}

/// The partition-only AVG/MIN/MAX windows of `window` (F4'a, F17).
fn decide_partition_windows(
    window: &datafusion::logical_expr::Window,
    phase: Phase,
    off: &mut Vec<(Policy, String)>,
    tracer: &mut Tracer,
    depth: usize,
    decisions: &Decisions,
) {
    let [window_argument, window_key, string_window] = [
        Policy::WindowArgument,
        Policy::WindowKey,
        Policy::StringWindow,
    ]
    .map(|p| decisions.is_on(p));
    for expr in &window.window_expr {
        let Expr::WindowFunction(function) = strip_alias(expr) else {
            continue;
        };
        if !is_new_window(function) {
            continue;
        }
        let name = function.fun.name();
        let params = &function.params;
        for key in params.partition_by.iter().filter(|_| window_key) {
            if let Err(why) = tracer.key(key, &window.input, phase, depth) {
                off.push((
                    Policy::WindowKey,
                    why!(
                        "GQE does not support a window partition key outside the \
                                 verified grammar: {why}"
                    ),
                ));
                break;
            }
        }
        let why = match params.args.as_slice() {
            _ if !window_argument => None,
            _ if !whole_partition(function) => Some(why!("{} over a bounded frame", render(expr))),
            _ if params.distinct || params.filter.is_some() || params.null_treatment.is_some() => {
                Some(why!(
                    "{} with DISTINCT, FILTER or a null treatment",
                    render(expr)
                ))
            }
            [argument] => match window_value(name, argument, &window.input, phase, tracer, depth) {
                Ok(v) if v.float_aggregate => Some(why!(
                    "{}, a DOUBLE result of an aggregate",
                    render(argument)
                )),
                Ok(v) if name == "avg" && v.class == Class::Decimal => None,
                // No DOUBLE: NaN is the largest value in DuckDB (r4).
                // F37: ANY_VALUE only of a VARCHAR (below); GQE's plan_window refuses other
                // frame-only windows.
                Ok(v)
                    if !matches!(name, "avg" | "any_value")
                        && matches!(v.class, Class::Integer | Class::Decimal) =>
                {
                    None
                }
                // F43e (MLFE uc06): MIN or MAX of a DATE: DuckDB orders DATEs by their days
                // (the infinities included), as cuDF orders TIMESTAMP_DAYS, and both skip NULLs.
                Ok(v) if matches!(name, "min" | "max") && v.class == Class::Date => None,
                // F17: a bare VARCHAR column over the whole input; DuckDB compares
                // VARCHAR bytewise without a collation, as cuDF does.
                Ok(v)
                    if v.class == Class::Varchar
                        && string_window
                        && whole_input_min_max(function) =>
                {
                    None
                }
                Ok(_) => Some(why!(
                    "{}, not a value that {name} computes as DuckDB does",
                    render(argument)
                )),
                Err(why) => Some(why),
            },
            _ => Some(render(expr)),
        };
        if let Some(why) = why {
            off.push((
                Policy::WindowArgument,
                why!(
                    "GQE does not support {name} as a window function over a value \
                             outside the verified grammar: {why}"
                ),
            ));
        }
    }
}

/// F43e (MLFE uc06): the value of a window argument. The argument of a MIN or MAX window is traced
/// by a tracer of its own whose CASE predicates are wider ([`Tracer::min_max_argument`]), with its
/// visits charged to the query's budget; every other argument by the query's tracer.
fn window_value(
    name: &str,
    argument: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Result<Value, String> {
    if !matches!(name, "min" | "max") {
        return tracer.value(argument, plan, phase, depth);
    }
    let mut own = Tracer {
        intervals: tracer.intervals,
        visits: tracer.visits,
        min_max_argument: true,
        ..Tracer::default()
    };
    let value = own.value(argument, plan, phase, depth);
    tracer.visits = own.visits;
    tracer.inspected += own.inspected;
    tracer.exhausted |= own.exhausted;
    value
}

/// Why `round(args)` in `plan` is outside the grammar, or `None`.
fn unverified_round(
    args: &[Expr],
    e: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
    depth: usize,
) -> Option<String> {
    let (argument, places) = match args {
        [argument] => (argument, None),
        [argument, places] => (argument, Some(places)),
        _ => {
            return Some(why!(
                "GQE supports round only with one or two arguments: {}",
                render(e)
            ));
        }
    };
    if let Some(places) = places {
        // The analyzer casts the literal places to INTEGER; a written cast is not accepted
        // (Codex framework r2 #10).
        let literal = match (phase, places) {
            (Phase::Coerced, Expr::Cast(cast)) if cast.data_type == DataType::Int32 => {
                integer_literal(&cast.expr)
            }
            (_, places) => integer_literal(places),
        };
        if !literal.is_some_and(|p| i32::try_from(p).is_ok()) {
            return Some(why!(
                "GQE supports round only with literal integer places within INTEGER: {}",
                render(e)
            ));
        }
    }
    match tracer.value(argument, plan, phase, depth + 1) {
        Ok(v) if v.class == Class::Double && !v.float_aggregate => None,
        Ok(_) => Some(why!(
            "GQE supports round only of DOUBLE values in the verified grammar: {} is not a DOUBLE \
             value or holds a DOUBLE result of an aggregate",
            render(argument)
        )),
        Err(why) => Some(why!(
            "GQE supports round only of DOUBLE values in the verified grammar ({GRAMMAR}): {} \
             holds {why}",
            render(argument)
        )),
    }
}

// ------------------------------------------------------------------------------------------------
// Phase 2: the shapes of the lowered plan.

/// Fails if the final `plan` (after timestamp lowering) holds a new shape of a policy that
/// `decisions` turned off. It traces nothing and has no budget (Codex framework r3): a plan
/// without a surviving new shape always plans.
pub fn check_shapes(plan: &LogicalPlan, decisions: &Decisions) -> Result<()> {
    if let Some(why) = &decisions.refused {
        return plan_err!("{why}");
    }
    if decisions.is_on(Policy::NullIf) {
        check_nullif_shapes(plan)?;
    }
    if decisions.is_on(Policy::Stddev) {
        check_stddev_outputs(plan)?;
    }
    if decisions.off.is_empty() {
        return Ok(());
    }
    let nullif = decisions.reason(Policy::NullIf);
    let round = decisions.reason(Policy::Round);
    let ln = decisions.reason(Policy::Ln);
    let mut failure: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        if let Some(why) = shape_failure(node, decisions) {
            failure = Some(why);
            return Ok(TreeNodeRecursion::Stop);
        }
        for (name, reason) in [("round", round), ("nullif", nullif), ("ln", ln)] {
            let Some(why) = reason else {
                continue;
            };
            node.apply_expressions(|e| {
                e.apply(|e| {
                    Ok(match e {
                        Expr::ScalarFunction(function) if function.name() == name => {
                            failure = Some(why.to_string());
                            TreeNodeRecursion::Stop
                        }
                        _ => TreeNodeRecursion::Continue,
                    })
                })
            })?;
            if failure.is_some() {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match failure {
        Some(why) => plan_err!("{why}"),
        None => Ok(()),
    }
}

/// F43c: the STDDEV results of the final plan go only where [`crate::stddev_checks`] admits them
/// (outputs, a few derived values, checked comparisons with literals and checked sort keys); the
/// lowering ([`crate::stddev_checks::lower`]) adds the run-time checks.
fn check_stddev_outputs(plan: &LogicalPlan) -> Result<()> {
    match crate::stddev_checks::check(plan)? {
        None => Ok(()),
        Some(why) => plan_err!("{STDDEV_SHAPE}, as an output or a checked comparison: {why}"),
    }
}

/// Whether a subquery expression of `plan` (at any depth) has a STDDEV aggregate.
fn stddev_in_subquery(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        node.apply_subqueries(|subquery| {
            subquery.apply_with_subqueries(|inner| {
                if let LogicalPlan::Aggregate(aggregate) = inner
                    && aggregate.aggr_expr.iter().any(is_stddev_aggregate)
                {
                    found = true;
                }
                Ok(match found {
                    true => TreeNodeRecursion::Stop,
                    false => TreeNodeRecursion::Continue,
                })
            })
        })?;
        Ok(match found {
            true => TreeNodeRecursion::Stop,
            false => TreeNodeRecursion::Continue,
        })
    });
    found
}

/// Whether `e` is a STDDEV aggregate (aliased or not).
fn is_stddev_aggregate(e: &Expr) -> bool {
    matches!(strip_alias(e), Expr::AggregateFunction(f) if is_stddev(f.func.name()))
}

/// With NullIf on: every `nullif` of the final plan still has query_40's form after the
/// optimizer (a DOUBLE cast above it, a DECIMAL cast of its operand, a zero), checked without
/// tracing; its COUNT was traced in phase 1 on the written and the coerced plan.
fn check_nullif_shapes(plan: &LogicalPlan) -> Result<()> {
    fn walk(e: &Expr, as_double: bool, failure: &mut Option<String>) {
        if failure.is_some() {
            return;
        }
        if let Expr::ScalarFunction(function) = e
            && function.name() == "nullif"
        {
            let admitted = as_double
                && matches!(function.args.as_slice(), [value, other]
                    if (zero_literal(other) && decimal_cast_operand(value).is_some())
                        || (zero_operand(other) && decimal_operand_shape(value)));
            if !admitted {
                *failure = Some(why!("{NULLIF_SHAPE}: {}", render(e)));
                return;
            }
        }
        let casts_to_double = matches!(e, Expr::Cast(cast) if cast.data_type == DataType::Float64);
        let _ = each_child(e, |c| {
            walk(c, casts_to_double, failure);
            Ok(())
        });
    }
    let mut failure: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            walk(e, false, &mut failure);
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(match failure {
            Some(_) => TreeNodeRecursion::Stop,
            None => TreeNodeRecursion::Continue,
        })
    })?;
    match failure {
        Some(why) => plan_err!("{why}"),
        None => Ok(()),
    }
}

fn shape_failure(node: &LogicalPlan, decisions: &Decisions) -> Option<String> {
    match node {
        LogicalPlan::Sort(sort) => decisions.reason(Policy::SortKey).and_then(|why| {
            sort.expr
                .iter()
                .any(|key| !matches!(strip_alias(&key.expr), Expr::Column(_)))
                .then(|| why.to_string())
        }),
        LogicalPlan::Join(join) if join.join_type == JoinType::Full => {
            decisions.reason(Policy::FullJoin).map(str::to_string)
        }
        LogicalPlan::Window(window) => {
            let any = |f: fn(&WindowFunction) -> bool| {
                window.window_expr.iter().any(
                    |e| matches!(strip_alias(e), Expr::WindowFunction(function) if f(function)),
                )
            };
            if let Some(why) = decisions.reason(Policy::OrderedWindow)
                && any(is_ordered_window)
            {
                return Some(why.to_string());
            }
            if let Some(why) = decisions.reason(Policy::RunningWindow)
                && any(is_running_window)
            {
                return Some(why.to_string());
            }
            if !any(is_new_window) {
                return None;
            }
            decisions
                .reason(Policy::WindowArgument)
                .or_else(|| decisions.reason(Policy::WindowKey))
                .map(str::to_string)
        }
        LogicalPlan::Aggregate(aggregate) => decisions.reason(Policy::Stddev).and_then(|why| {
            aggregate
                .aggr_expr
                .iter()
                .any(|e| {
                    matches!(strip_alias(e), Expr::AggregateFunction(function)
                        if is_stddev(function.func.name()))
                })
                .then(|| why.to_string())
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_types() {
        assert_eq!(decimal_type("DECIMAL(7,2)"), Some((7, 2)));
        assert_eq!(decimal_type("DECIMAL(18, 2)"), Some((18, 2)));
        assert_eq!(decimal_type("NUMERIC(15,5)"), Some((15, 5)));
        assert_eq!(decimal_type("DECIMAL(7,200)"), Some((7, 200)));
        assert_eq!(decimal_type("DECIMAL(7,foo)"), None);
        assert_eq!(decimal_type("DECIMAL(7)"), None);
        assert_eq!(decimal_type("HUGEINT"), None);
        assert_eq!(decimal_type("DOUBLE"), None);
    }

    #[test]
    fn plain_dates() {
        assert!(is_plain_date("2010-06-08"));
        assert!(is_plain_date("2010-06-08 00:00:00"));
        assert!(!is_plain_date("2010-06-08 12:00:00"));
        assert!(!is_plain_date("2010-6-08"));
    }

    #[test]
    fn diagnostics_are_bounded() {
        let long = "x".repeat(10_000);
        assert!(why!("{long}").len() <= REASON);
        assert!(show(&long).len() <= SHOWN);
        assert!(why!("{}", "y".repeat(REASON)).ends_with(CUT));
        assert_eq!(why!("short"), "short");
        // A wide call renders only its first arguments.
        let wide = Expr::ScalarFunction(datafusion::logical_expr::expr::ScalarFunction::new_udf(
            datafusion::functions::core::coalesce(),
            (0..100_000)
                .map(|i| Expr::Literal(ScalarValue::Int64(Some(i)), None))
                .collect(),
        ));
        assert!(render(&wide).len() <= SHOWN);
    }

    #[test]
    fn written_intervals() {
        use datafusion::sql::sqlparser::{dialect::GenericDialect, parser::Parser};
        let of = |sql: &str| {
            let statement = Parser::parse_sql(&GenericDialect {}, sql)
                .unwrap()
                .remove(0);
            WrittenIntervals::of(&statement).whole_days
        };
        assert!(of("SELECT DATE '2010-01-01' + INTERVAL '100 days'"));
        assert!(of("SELECT DATE '2010-01-01' + INTERVAL '1 day'"));
        assert!(of("SELECT DATE '2010-01-01' + INTERVAL 30 DAY"));
        assert!(of("SELECT 1"));
        assert!(!of("SELECT DATE '2010-01-01' + INTERVAL '0.5' MONTH"));
        assert!(!of("SELECT DATE '2010-01-01' + INTERVAL '1 hour'"));
        assert!(!of("SELECT DATE '2010-01-01' + INTERVAL '1.5 days'"));
        assert!(!of("SELECT DATE '2010-01-01' + INTERVAL '1 month'"));
        assert!(!of("SELECT DATE '2010-01-01' + '1 day'::INTERVAL"));
        assert!(!of("SELECT DATE '2010-01-01' + INTERVAL '1  day'"));
        assert!(!of("SELECT DATE '2010-01-01' + INTERVAL '-1 day'"));
    }
}
