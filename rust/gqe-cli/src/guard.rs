// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Policies for newly supported plan shapes (experiment/design/NUMERIC-DOMAIN-POLICY.md).
//!
//! A fix that lets GQE execute a new shape (a computed sort key, a FULL OUTER join, `round`, a
//! partition-only AVG/MIN/MAX window) must not expose a value that GQE computes in another
//! numeric domain than DuckDB (KNOWN-GQE-LIMITS B-28). Each such fix has a [`Policy`], decided
//! once per query and never inside the plan, by a positive whitelist (r3, after Codex framework
//! r2): a candidate is accepted only if its whole lineage, in the written and in the coerced
//! plan, lies in a small closed grammar sized to the targets (Prod-DS query_84, query_27,
//! query_56, query_88, SNB bi-2a/2b, bi-8a/8b):
//!
//! - a source column whose load-manifest source type ([`SOURCE_TYPE_KEY`], never the type the
//!   server advertises) is an integer type, DOUBLE, DATE, TIMESTAMP (rule L2) or VARCHAR, or a
//!   DECIMAL of at most 15 digits that GQE stores as FLOAT64 (only where the policy accepts
//!   stored DECIMALs: Round and WindowArgument);
//! - `+`, `-`, `*` of integers; `/` of DOUBLE values; `CAST(<grammar> AS DOUBLE)`;
//! - SUM (of integers or stored DECIMALs), MIN, MAX, AVG (of stored DECIMALs) and COUNT,
//!   without DISTINCT, FILTER or ORDER BY, and the same as partition-only window functions;
//! - `abs` of an integer, `coalesce` of values of one kind (integer literals only with
//!   integers);
//! - `CASE WHEN <predicate> THEN a ELSE b END` with one branch pair, where a and b are grammar
//!   values, NULL, or integer literals of an integer CASE, and the predicate is `<VARCHAR> =
//!   '<text>'`, `<value> IS [NOT] NULL`, or a comparison of a DATE or TIMESTAMP value with a
//!   DATE literal plus or minus whole days;
//! - for `round`: literal integer places within INTEGER (in the coerced plan also the
//!   analyzer's cast of that literal to INTEGER).
//!
//! Anything else (other functions, literals in arithmetic, other casts, implicit numeric
//! coercions, VALUES, grouping sets, other window functions) is outside the grammar.
//!
//! 1. [`decide`], on the written and the coerced plan: every candidate of an active policy in the
//!    query (every sort key, every FULL join condition, every `round` call, every argument and
//!    partition key of a partition-only AVG/MIN/MAX window), including those the optimizer will
//!    remove, must be in the grammar in both plans. Any candidate outside it, a column without a
//!    manifest source type, or an exhausted budget turns its policy off for the whole query.
//! 2. [`check_shapes`], on the plan after timestamp lowering: a new shape of a policy that is off
//!    fails the query with the reason (the base engine fails on it too); a shape that the
//!    optimizer or the lowering reduced to a base shape (a bare-column sort key, a FULL join turned
//!    INNER, a folded `round`, a pruned window) plans as on the base. No marker enters the plan.
//!
//! One budget per query charges every plan node, expression node and plan column of both phases
//! and of the final traversal (P2); a query that does not fit turns every active policy off, and
//! its new shapes fail. Every diagnostic is bounded where it is built.

use std::collections::HashMap;
use std::fmt::Write as _;

use datafusion::arrow::datatypes::{DataType, Field, TimeUnit};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{JoinType, Result, ScalarValue, plan_err};
use datafusion::logical_expr::expr::WindowFunction;
use datafusion::logical_expr::{BinaryExpr, Case, Expr, LogicalPlan, Operator};

/// A newly supported shape and the values it accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    /// F9: computed sort keys of grammar values without stored DECIMALs.
    SortKey,
    /// F9: FULL OUTER joins on equalities of grammar values (integers, DATE, TIMESTAMP, VARCHAR).
    FullJoin,
    /// F13: `round` of DOUBLE grammar values (stored DECIMALs accepted) with literal places.
    Round,
    /// F4'a: partition-only AVG (of stored DECIMALs) and MIN/MAX windows.
    WindowArgument,
    /// F4'a: partition keys of partition-only AVG/MIN/MAX windows (integers, DATE, TIMESTAMP,
    /// VARCHAR).
    WindowKey,
}

impl Policy {
    /// Every policy.
    pub const ALL: [Policy; 5] = [
        Policy::SortKey,
        Policy::FullJoin,
        Policy::Round,
        Policy::WindowArgument,
        Policy::WindowKey,
    ];
}

/// The policies that the planner enforces. The policy framework activates none; each fix that
/// adds a shape activates its policy with the shape.
const ACTIVE: &[Policy] = &[];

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

/// Whether any policy is active (otherwise `validate::gqe_plan` plans exactly as the base).
pub fn any_active() -> bool {
    Policy::ALL.iter().any(|p| active(*p))
}

// ------------------------------------------------------------------------------------------------
// Bounded diagnostics.

/// The most characters of a value that a diagnostic shows (Codex framework r1 #6).
const SHOWN: usize = 200;

/// The most characters of any diagnostic (Codex framework r2 #8).
const REASON: usize = 600;

/// A `fmt::Write` that keeps the first `limit` characters and then stops the formatter.
struct Bounded {
    text: String,
    limit: usize,
}

impl std::fmt::Write for Bounded {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let room = self.limit.saturating_sub(self.text.len());
        if s.len() <= room {
            self.text.push_str(s);
            return Ok(());
        }
        let mut end = room;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        self.text.push_str(&s[..end]);
        Err(std::fmt::Error)
    }
}

fn bounded(args: std::fmt::Arguments<'_>, limit: usize) -> String {
    let mut out = Bounded {
        text: String::new(),
        limit,
    };
    if out.write_fmt(args).is_err() {
        out.text.push_str(" ...");
    }
    out.text
}

/// `value` displayed, cut after [`SHOWN`] characters without formatting the rest.
fn show(value: &impl std::fmt::Display) -> String {
    bounded(format_args!("{value}"), SHOWN)
}

/// Every diagnostic is built with `why!`: at most [`REASON`] characters.
macro_rules! why {
    ($($arg:tt)*) => {
        bounded(format_args!($($arg)*), REASON)
    };
}

// ------------------------------------------------------------------------------------------------
// The grammar.

/// The deepest expression or plan column chain that the tracer follows.
const MAX_DEPTH: usize = 256;

/// The visits of one query (plan nodes, expression nodes and plan columns of both phases and of
/// the final traversal).
const MAX_VISITS: usize = 100_000;

/// The largest DECIMAL precision whose values GQE's FLOAT64 storage holds exactly.
const STORED_DECIMAL_DIGITS: u8 = 15;

/// Field metadata of the planning schema: the load manifest's source type (`duckdb_type`) of the
/// column ([`crate::l2::L2Types`]). A column without it is outside the grammar.
pub const SOURCE_TYPE_KEY: &str = "gqe_x.source_type";

/// What a grammar value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Integer,
    Double,
    /// A loader-converted DECIMAL of at most 15 digits (FLOAT64 in GQE), or a SUM, MIN, MAX or AVG
    /// of one.
    Decimal,
    Date,
    Timestamp,
    Varchar,
}

/// A grammar value: its class, and whether its lineage holds a stored DECIMAL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Value {
    class: Class,
    stored: bool,
}

impl Value {
    fn of(class: Class) -> Value {
        Value {
            class,
            stored: class == Class::Decimal,
        }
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

fn is_integer(t: &DataType) -> bool {
    use DataType::*;
    matches!(
        t,
        Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
    )
}

/// The precision of a DuckDB type name `DECIMAL(p, s)` / `NUMERIC(p, s)`, or `None`.
fn decimal_precision(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    let rest = name
        .strip_prefix("DECIMAL")
        .or_else(|| name.strip_prefix("NUMERIC"))?;
    let inner = rest.trim().strip_prefix('(')?.strip_suffix(')')?;
    inner.split(',').next()?.trim().parse().ok()
}

/// The class of a source column, from its manifest source type only.
fn source_value(field: &Field) -> Result<Value, String> {
    let Some(source) = field.metadata().get(SOURCE_TYPE_KEY) else {
        return Err(why!(
            "the column {} without a source type in the load manifest",
            show(&field.name())
        ));
    };
    let source = source.trim().to_ascii_uppercase();
    let t = field.data_type();
    // GQE stores DOUBLE and rule-L1 DECIMAL columns as FLOAT64 and advertises DECIMAL(15, 2).
    let stored = *t == DataType::Float64 || *t == DataType::Decimal128(15, 2);
    let class = match source.as_str() {
        "TINYINT" | "SMALLINT" | "INTEGER" | "BIGINT" | "UTINYINT" | "USMALLINT" | "UINTEGER"
            if is_integer(t) =>
        {
            Class::Integer
        }
        "DOUBLE" if stored => Class::Double,
        "DATE" if *t == DataType::Date32 => Class::Date,
        "TIMESTAMP" if *t == DataType::Timestamp(TimeUnit::Microsecond, None) => Class::Timestamp,
        "VARCHAR" if matches!(t, DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8) => {
            Class::Varchar
        }
        s if stored && decimal_precision(s).is_some_and(|p| p <= STORED_DECIMAL_DIGITS) => {
            Class::Decimal
        }
        _ => {
            return Err(why!(
                "the column {} of source type {} (planned as {t})",
                show(&field.name()),
                show(&source)
            ));
        }
    };
    Ok(Value::of(class))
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

/// NULL, or the analyzer's typed NULL (`CAST(NULL AS t)`).
fn is_null(value: &Expr) -> bool {
    match value {
        Expr::Literal(v, _) => v.is_null(),
        Expr::Cast(cast) => matches!(cast.expr.as_ref(), Expr::Literal(v, _) if v.is_null()),
        _ => false,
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

/// An interval of whole days (Codex framework r2 #2: `INTERVAL '1 hour'` is not).
fn whole_days(value: &Expr) -> bool {
    match value {
        Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(v)), _) => {
            v.months == 0 && v.nanoseconds == 0
        }
        Expr::Literal(ScalarValue::IntervalDayTime(Some(v)), _) => v.milliseconds == 0,
        _ => false,
    }
}

/// A DATE literal plus or minus whole days; in the coerced plan possibly cast to a timestamp.
fn date_days(value: &Expr, phase: Phase) -> bool {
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
        }) => date_literal(left) && whole_days(right),
        value => date_literal(value),
    }
}

/// A window function that F4'a added: AVG, MIN or MAX over whole partitions (no ORDER BY). SUM,
/// COUNT and ordered windows keep the base behavior (Codex F4'a r5).
fn is_new_window(function: &WindowFunction) -> bool {
    matches!(function.fun.name(), "avg" | "min" | "max") && function.params.order_by.is_empty()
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
    match (node, node.inputs().as_slice()) {
        (LogicalPlan::Join(_), _) => node,
        (_, [input]) => input,
        _ => node,
    }
}

fn children(e: &Expr) -> Vec<&Expr> {
    let mut children = vec![];
    let _ = e.apply_children(|c| {
        children.push(c);
        Ok(TreeNodeRecursion::Continue)
    });
    children
}

// ------------------------------------------------------------------------------------------------
// The tracer.

type ColumnKey = (*const LogicalPlan, usize);

/// Traces values through the plans of one query: plan columns are memoized per plan and phase,
/// and every visit is charged to one budget.
#[derive(Default)]
struct Tracer {
    visits: usize,
    exhausted: bool,
    columns: HashMap<(ColumnKey, Phase), Result<Value, String>>,
}

/// How a plan column is defined ([`Tracer::definition`]).
enum Definition<'a> {
    Source(&'a Field),
    /// An expression over a plan.
    Expr(&'a Expr, &'a LogicalPlan),
    /// Each of these input columns (one, or one per UNION input).
    Columns(Vec<(&'a LogicalPlan, usize)>),
}

impl Tracer {
    fn visit(&mut self, depth: usize) -> Result<(), String> {
        self.visits += 1;
        if self.visits > MAX_VISITS {
            self.exhausted = true;
            return Err("a query too large to verify".into());
        }
        if depth > MAX_DEPTH {
            return Err("a value nested too deeply to verify".into());
        }
        Ok(())
    }

    /// What defines output column `index` of `plan`, within the grammar's plan shapes.
    fn definition(plan: &LogicalPlan, index: usize) -> Result<Definition<'_>, String> {
        use datafusion::logical_expr::Distinct;
        if index >= plan.schema().fields().len() {
            return Err(why!(
                "a column beyond the output of a {} node",
                show(&plan.display())
            ));
        }
        Ok(match plan {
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
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Distinct(Distinct::All(_)) => {
                Definition::Columns(vec![(plan.inputs()[0], index)])
            }
            LogicalPlan::Join(j) => {
                let left = j.left.schema().fields().len();
                let right = j.right.schema().fields().len();
                if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                    Definition::Columns(vec![(&j.right, index)])
                } else if index < left {
                    Definition::Columns(vec![(&j.left, index)])
                } else if j.schema.fields().len() == left + right {
                    Definition::Columns(vec![(&j.right, index - left)])
                } else {
                    return Err(why!("the output of a {} join", j.join_type));
                }
            }
            LogicalPlan::Aggregate(a) => {
                if a.group_expr
                    .iter()
                    .any(|g| matches!(g, Expr::GroupingSet(_)))
                {
                    return Err("a grouping-set output".into());
                }
                let groups = a.group_expr.len();
                if index < groups {
                    Definition::Expr(&a.group_expr[index], &a.input)
                } else {
                    match a.aggr_expr.get(index - groups) {
                        Some(e) => Definition::Expr(e, &a.input),
                        None => return Err("an untraceable aggregate output".into()),
                    }
                }
            }
            LogicalPlan::Window(w) => {
                let inputs = w.input.schema().fields().len();
                if index < inputs {
                    Definition::Columns(vec![(&w.input, index)])
                } else {
                    match w.window_expr.get(index - inputs) {
                        Some(e) => Definition::Expr(e, &w.input),
                        None => return Err("an untraceable window output".into()),
                    }
                }
            }
            LogicalPlan::Union(u) => {
                Definition::Columns(u.inputs.iter().map(|i| (i.as_ref(), index)).collect())
            }
            other => return Err(why!("the output of a {} node", show(&other.display()))),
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
            Ok(Definition::Expr(e, input)) => self.value(e, input, phase, depth + 1),
            Ok(Definition::Columns(columns)) => self.union(columns, phase, depth),
        };
        self.columns.insert(key, result.clone());
        result
    }

    /// Every input column in the grammar, of one class (a constant UNION branch is not).
    fn union(
        &mut self,
        columns: Vec<(&LogicalPlan, usize)>,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let mut value: Option<Value> = None;
        for (input, i) in columns {
            let v = self.column(input, i, phase, depth + 1)?;
            value = match value {
                None => Some(v),
                Some(w) if v.class == w.class => Some(Value {
                    class: v.class,
                    stored: v.stored || w.stored,
                }),
                Some(_) => return Err("UNION inputs of different kinds".into()),
            };
        }
        value.ok_or_else(|| "an empty UNION".to_string())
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
                let index = plan
                    .schema()
                    .index_of_column(column)
                    .map_err(|_| why!("the untraceable column {}", show(column)))?;
                self.column(plan, index, phase, depth + 1)
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                let l = self.value(left, plan, phase, depth + 1)?;
                let r = self.value(right, plan, phase, depth + 1)?;
                match op {
                    Operator::Plus | Operator::Minus | Operator::Multiply
                        if l.class == Integer && r.class == Integer =>
                    {
                        Ok(Value::of(Integer))
                    }
                    Operator::Divide if l.class == Double && r.class == Double => Ok(Value {
                        class: Double,
                        stored: l.stored || r.stored,
                    }),
                    _ => Err(why!(
                        "the operation {}, not +, -, * of integers or / of DOUBLE values",
                        show(e)
                    )),
                }
            }
            Expr::Cast(cast) if cast.data_type == DataType::Float64 => {
                let inner = self.value(&cast.expr, plan, phase, depth + 1)?;
                match inner.class {
                    Integer | Double | Decimal => Ok(Value {
                        class: Double,
                        stored: inner.stored,
                    }),
                    _ => Err(why!("the cast {} of a non-numeric value", show(e))),
                }
            }
            Expr::Case(case) => self.case(case, e, plan, phase, depth),
            Expr::ScalarFunction(function) => match (function.name(), function.args.as_slice()) {
                ("abs", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                    v if v.class == Integer => Ok(v),
                    _ => Err(why!("{}, abs of a non-integer value", show(e))),
                },
                ("coalesce", arguments) => {
                    self.alternatives(arguments.iter(), e, plan, phase, depth)
                }
                _ => Err(why!("the function call {}", show(e))),
            },
            Expr::AggregateFunction(function) => {
                let params = &function.params;
                if params.distinct
                    || params.filter.is_some()
                    || !params.order_by.is_empty()
                    || params.null_treatment.is_some()
                {
                    return Err(why!(
                        "the aggregate {} with DISTINCT, FILTER, ORDER BY or a null treatment",
                        show(e)
                    ));
                }
                self.aggregate(function.func.name(), &params.args, e, plan, phase, depth)
            }
            Expr::WindowFunction(function) => {
                let params = &function.params;
                if !matches!(function.fun.name(), "avg" | "min" | "max" | "sum" | "count")
                    || !params.order_by.is_empty()
                    || params.distinct
                    || params.filter.is_some()
                    || params.null_treatment.is_some()
                {
                    return Err(why!("the window function {}", show(e)));
                }
                self.aggregate(function.fun.name(), &params.args, e, plan, phase, depth)
            }
            _ => Err(why!("{}, outside the verified grammar", show(e))),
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
        match (name, args) {
            ("count", []) => Ok(Value::of(Integer)),
            ("count", [Expr::Literal(v, _)]) if !v.is_null() => Ok(Value::of(Integer)),
            ("count", [argument]) => {
                self.value(argument, plan, phase, depth + 1)?;
                Ok(Value::of(Integer))
            }
            // A sum of DOUBLE values depends on the order of the rows.
            ("sum", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                v if matches!(v.class, Integer | Decimal) => Ok(v),
                _ => Err(why!(
                    "{}, a sum of a value that is not an integer or a stored DECIMAL",
                    show(e)
                )),
            },
            ("min" | "max", [argument]) => self.value(argument, plan, phase, depth + 1),
            // DuckDB averages integers exactly (HUGEINT sums), GQE in FLOAT64 (Codex F13 r2 #3);
            // an average of DOUBLE values depends on the order of the rows (Codex F4'a r4 #4).
            ("avg", [argument]) => match self.value(argument, plan, phase, depth + 1)? {
                v if v.class == Decimal => Ok(v),
                _ => Err(why!(
                    "{}, an average of a value that is not a stored DECIMAL",
                    show(e)
                )),
            },
            _ => Err(why!("the aggregate {}", show(e))),
        }
    }

    /// `coalesce` arguments or CASE branches: grammar values of one class, NULLs, and integer
    /// literals only among integers (or as the branches of an integer CASE); at least one value
    /// or, for a CASE, its predicate.
    fn alternatives<'e>(
        &mut self,
        alternatives: impl Iterator<Item = &'e Expr>,
        e: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<Value, String> {
        let mut value: Option<Value> = None;
        let mut literal = false;
        for alternative in alternatives {
            if is_null(alternative) {
                continue;
            }
            if integer_literal(alternative).is_some() {
                literal = true;
                continue;
            }
            let v = self.value(alternative, plan, phase, depth + 1)?;
            value = match value {
                None => Some(v),
                Some(w) if w.class == v.class => Some(Value {
                    class: v.class,
                    stored: v.stored || w.stored,
                }),
                Some(_) => return Err(why!("{}, alternatives of different kinds", show(e))),
            };
        }
        match (value, literal) {
            (Some(v), false) => Ok(v),
            (Some(v), true) if v.class == Class::Integer => Ok(v),
            (None, true) if matches!(e, Expr::Case(_)) => Ok(Value::of(Class::Integer)),
            _ => Err(why!(
                "{}, without a value of the query or with a literal of another kind",
                show(e)
            )),
        }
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
            return Err(why!("the CASE {} with more than one WHEN", show(e)));
        };
        if case.expr.is_some() {
            return Err(why!("the CASE {} with an operand", show(e)));
        }
        self.predicate(when, plan, phase, depth + 1)
            .map_err(|why| why!("the CASE {} whose predicate holds {why}", show(e)))?;
        let branches = std::iter::once(then.as_ref()).chain(case.else_expr.as_deref());
        self.alternatives(branches, e, plan, phase, depth)
    }

    /// A CASE predicate: `<VARCHAR> = '<text>'` (or `<>`), `<value> IS [NOT] NULL`, or a
    /// comparison of a DATE or TIMESTAMP value with a DATE literal plus or minus whole days.
    fn predicate(
        &mut self,
        p: &Expr,
        plan: &LogicalPlan,
        phase: Phase,
        depth: usize,
    ) -> Result<(), String> {
        use Operator::*;
        self.visit(depth)?;
        match p {
            Expr::IsNull(value) | Expr::IsNotNull(value) => {
                self.value(value, plan, phase, depth + 1).map(|_| ())
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                for (value, literal) in [(left, right), (right, left)] {
                    if matches!(op, Eq | NotEq) && string_literal(literal) {
                        return match self.value(value, plan, phase, depth + 1)?.class {
                            Class::Varchar => Ok(()),
                            _ => Err(why!(
                                "{}, a text literal compared with a non-text value",
                                show(p)
                            )),
                        };
                    }
                    if matches!(op, Eq | NotEq | Lt | LtEq | Gt | GtEq) && date_days(literal, phase)
                    {
                        return self.temporal(value, plan, phase, depth + 1);
                    }
                }
                Err(why!("the predicate {}", show(p)))
            }
            _ => Err(why!("the predicate {}", show(p))),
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
    ) -> Result<(), String> {
        let (inner, cast) = match e {
            Expr::Cast(cast)
                if phase == Phase::Coerced
                    && matches!(cast.data_type, DataType::Timestamp(_, None)) =>
            {
                (cast.expr.as_ref(), true)
            }
            e => (e, false),
        };
        match self.value(inner, plan, phase, depth + 1)?.class {
            Class::Timestamp => Ok(()),
            Class::Date if !cast => Ok(()),
            _ => Err(why!("{}, not a DATE or TIMESTAMP value", show(e))),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Phase 1: decide the policies of a query.

/// The decisions of one query: the active policies it turned off, with the reason, and the budget
/// that [`check_shapes`] continues.
#[derive(Default)]
pub struct Decisions {
    off: Vec<(Policy, String)>,
    tracer: Tracer,
    /// Whether the written or coerced plan has a `round` call.
    rounds: bool,
    /// Whether every node of both plans was visited.
    complete: bool,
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

    fn turn_off(&mut self, policy: Policy, why: String) {
        if self.is_on(policy) {
            self.off.push((policy, why));
        }
    }
}

/// The grammar in one line, for diagnostics.
const GRAMMAR: &str = "+, -, * of integers, / of DOUBLE values, casts to DOUBLE, \
                       SUM/MIN/MAX/AVG/COUNT, abs, coalesce and one-branch CASE over columns with \
                       a load-manifest source type";

/// Decides every active policy for the query with the `written` and `coerced` (analyzed) plans:
/// a policy is off if any of its candidates in either plan is outside the grammar, or if the
/// query exceeds the budget.
pub fn decide(written: &LogicalPlan, coerced: &LogicalPlan) -> Decisions {
    let mut decisions = Decisions {
        complete: true,
        ..Decisions::default()
    };
    if !any_active() {
        return decisions;
    }
    for (plan, phase) in [(written, Phase::Written), (coerced, Phase::Coerced)] {
        if let Err(why) = discover(plan, phase, &mut decisions) {
            decisions.complete = false;
            for policy in Policy::ALL {
                decisions.turn_off(policy, why!("GQE cannot verify the new shapes of {why}"));
            }
            break;
        }
    }
    decisions
}

/// Every plan node and expression node of `plan` (subqueries included), charged; each candidate
/// is checked where it is found, without copying it.
fn discover(plan: &LogicalPlan, phase: Phase, decisions: &mut Decisions) -> Result<(), String> {
    decisions.tracer.visit(0)?;
    decide_node(plan, phase, decisions);
    if decisions.tracer.exhausted {
        return Err("a query too large to verify".into());
    }
    let input = expression_plan(plan);
    let mut failure = Ok(());
    let _ = plan.apply_expressions(|e| {
        failure = discover_expr(e, input, phase, decisions, 0);
        Ok(if failure.is_err() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    failure?;
    for child in plan.inputs() {
        discover(child, phase, decisions)?;
    }
    Ok(())
}

fn discover_expr(
    e: &Expr,
    input: &LogicalPlan,
    phase: Phase,
    decisions: &mut Decisions,
    depth: usize,
) -> Result<(), String> {
    decisions.tracer.visit(depth)?;
    match e {
        Expr::ScalarFunction(function) if function.name() == "round" => {
            decisions.rounds = true;
            if decisions.is_on(Policy::Round)
                && let Some(why) =
                    unverified_round(&function.args, e, input, phase, &mut decisions.tracer)
            {
                decisions.turn_off(Policy::Round, why);
            }
            if decisions.tracer.exhausted {
                return Err("a query too large to verify".into());
            }
        }
        Expr::ScalarSubquery(subquery) => discover(&subquery.subquery, phase, decisions)?,
        Expr::Exists(exists) => discover(&exists.subquery.subquery, phase, decisions)?,
        Expr::InSubquery(in_subquery) => {
            discover(&in_subquery.subquery.subquery, phase, decisions)?
        }
        _ => {}
    }
    for child in children(e) {
        discover_expr(child, input, phase, decisions, depth + 1)?;
    }
    Ok(())
}

/// An equality operand of a FULL join or a window partition key: a grammar value of a class that
/// both engines compare exactly.
fn key_value(tracer: &mut Tracer, e: &Expr, plan: &LogicalPlan, phase: Phase) -> Option<String> {
    use Class::*;
    match tracer.value(e, plan, phase, 0) {
        Ok(v) if !v.stored && matches!(v.class, Integer | Date | Timestamp | Varchar) => None,
        Ok(_) => Some(why!(
            "{}, not an integer, DATE, TIMESTAMP or VARCHAR value",
            show(e)
        )),
        Err(why) => Some(why),
    }
}

/// The sort keys, FULL join conditions and partition-only AVG/MIN/MAX windows of `node`.
fn decide_node(node: &LogicalPlan, phase: Phase, decisions: &mut Decisions) {
    let mut off: Vec<(Policy, String)> = vec![];
    let [sort_key, full_join, window_argument, window_key] = [
        Policy::SortKey,
        Policy::FullJoin,
        Policy::WindowArgument,
        Policy::WindowKey,
    ]
    .map(|p| decisions.is_on(p));
    let tracer = &mut decisions.tracer;
    match node {
        // Every sort key, also a bare column: the optimizer can inline a computed column.
        LogicalPlan::Sort(sort) if sort_key => {
            for key in &sort.expr {
                let checked = tracer
                    .value(&key.expr, &sort.input, phase, 0)
                    .and_then(|v| match v.stored {
                        true => Err(why!("the stored DECIMAL value {}", show(&key.expr))),
                        false => Ok(()),
                    });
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
                        why = Some(why!("the condition {}, not an equality", show(other)));
                        break;
                    }
                }
            }
            for (operand, input) in operands {
                if why.is_some() {
                    break;
                }
                why = key_value(tracer, operand, input, phase);
            }
            if let Some(why) = why {
                off.push((
                    Policy::FullJoin,
                    why!("GQE does not support a FULL OUTER join condition over {why}"),
                ));
            }
        }
        LogicalPlan::Window(window) if window_argument || window_key => {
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
                    if let Some(why) = key_value(tracer, key, &window.input, phase) {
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
                    _ if params.distinct
                        || params.filter.is_some()
                        || params.null_treatment.is_some() =>
                    {
                        Some(why!(
                            "{} with DISTINCT, FILTER or a null treatment",
                            show(expr)
                        ))
                    }
                    [argument] => match tracer.value(argument, &window.input, phase, 0) {
                        Ok(v) if name == "avg" && v.class == Class::Decimal => None,
                        Ok(v)
                            if name != "avg"
                                && matches!(
                                    v.class,
                                    Class::Integer | Class::Double | Class::Decimal
                                ) =>
                        {
                            None
                        }
                        Ok(_) => Some(why!(
                            "{}, not a value that {name} computes as DuckDB does",
                            show(argument)
                        )),
                        Err(why) => Some(why),
                    },
                    _ => Some(show(expr)),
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
        _ => {}
    }
    for (policy, why) in off {
        decisions.turn_off(policy, why);
    }
}

/// Why `round(args)` in `plan` is outside the grammar, or `None`.
fn unverified_round(
    args: &[Expr],
    e: &Expr,
    plan: &LogicalPlan,
    phase: Phase,
    tracer: &mut Tracer,
) -> Option<String> {
    let (argument, places) = match args {
        [argument] => (argument, None),
        [argument, places] => (argument, Some(places)),
        _ => {
            return Some(why!(
                "GQE supports round only with one or two arguments: {}",
                show(e)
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
                show(e)
            ));
        }
    }
    match tracer.value(argument, plan, phase, 0) {
        Ok(v) if v.class == Class::Double => None,
        Ok(_) => Some(why!(
            "GQE supports round only of DOUBLE values in the verified grammar: {} is not a DOUBLE \
             value",
            show(argument)
        )),
        Err(why) => Some(why!(
            "GQE supports round only of DOUBLE values in the verified grammar ({GRAMMAR}): {} \
             holds {why}",
            show(argument)
        )),
    }
}

// ------------------------------------------------------------------------------------------------
// Phase 2: the shapes of the lowered plan.

/// Fails if the final `plan` (after timestamp lowering) holds a new shape of a policy that
/// `decisions` turned off. The traversal continues the query's budget; a query that exhausts it
/// fails.
pub fn check_shapes(plan: &LogicalPlan, decisions: &mut Decisions) -> Result<()> {
    if decisions.off.is_empty() {
        return Ok(());
    }
    // A round can survive only if the query has one (or was not visited completely).
    let rounds =
        decisions.reason(Policy::Round).is_some() && (decisions.rounds || !decisions.complete);
    match shapes(plan, decisions, rounds) {
        Ok(()) => Ok(()),
        Err(why) => plan_err!("{why}"),
    }
}

fn shapes(plan: &LogicalPlan, decisions: &mut Decisions, rounds: bool) -> Result<(), String> {
    decisions
        .tracer
        .visit(0)
        .map_err(|why| why!("GQE cannot verify the new shapes of the plan: {why}"))?;
    if let Some(why) = shape_failure(plan, decisions) {
        return Err(why);
    }
    let mut failure = Ok(());
    let _ = plan.apply_expressions(|e| {
        failure = shapes_expr(e, decisions, rounds, 0);
        Ok(if failure.is_err() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    failure?;
    for child in plan.inputs() {
        shapes(child, decisions, rounds)?;
    }
    Ok(())
}

fn shapes_expr(
    e: &Expr,
    decisions: &mut Decisions,
    rounds: bool,
    depth: usize,
) -> Result<(), String> {
    decisions
        .tracer
        .visit(depth)
        .map_err(|why| why!("GQE cannot verify the new shapes of the plan: {why}"))?;
    match e {
        Expr::ScalarFunction(function) if rounds && function.name() == "round" => {
            return Err(decisions
                .reason(Policy::Round)
                .unwrap_or("GQE supports round only where the query verifies it")
                .to_string());
        }
        Expr::ScalarSubquery(subquery) => shapes(&subquery.subquery, decisions, rounds)?,
        Expr::Exists(exists) => shapes(&exists.subquery.subquery, decisions, rounds)?,
        Expr::InSubquery(in_subquery) => shapes(&in_subquery.subquery.subquery, decisions, rounds)?,
        _ => {}
    }
    for child in children(e) {
        shapes_expr(child, decisions, rounds, depth + 1)?;
    }
    Ok(())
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
            let new = window.window_expr.iter().any(|e| {
                matches!(strip_alias(e), Expr::WindowFunction(function) if is_new_window(function))
            });
            if !new {
                return None;
            }
            decisions
                .reason(Policy::WindowArgument)
                .or_else(|| decisions.reason(Policy::WindowKey))
                .map(str::to_string)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_precisions() {
        assert_eq!(decimal_precision("DECIMAL(7,2)"), Some(7));
        assert_eq!(decimal_precision("decimal(18, 2)"), Some(18));
        assert_eq!(decimal_precision("NUMERIC(15,5)"), Some(15));
        assert_eq!(decimal_precision("HUGEINT"), None);
        assert_eq!(decimal_precision("DOUBLE"), None);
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
        assert!(why!("{long}").len() <= REASON + 4);
        assert!(show(&long).len() <= SHOWN + 4);
    }
}
