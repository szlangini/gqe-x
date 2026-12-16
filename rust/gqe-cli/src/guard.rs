// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Policies for newly supported plan shapes (experiment/design/NUMERIC-DOMAIN-POLICY.md).
//!
//! A fix that lets GQE execute a new shape (a computed sort key, a FULL OUTER join, `round`, a
//! partitioned AVG/MIN/MAX window) must not expose a value that GQE computes in another numeric
//! domain than DuckDB (KNOWN-GQE-LIMITS B-28: integer `/` truncating, DECIMAL as FLOAT64, a CASE
//! typed from its first THEN, constant arithmetic folded in FLOAT64). Each such fix has a
//! [`Policy`], decided once per query and never inside the plan:
//!
//! 1. [`decide`], on the written and the coerced plan (before DataFusion folds constants,
//!    prunes or extracts common expressions): every candidate of an active policy in the query
//!    (every sort key, every FULL join condition, every `round` call, every argument and
//!    partition key of a partition-only AVG/MIN/MAX window), including those that the optimizer
//!    will remove, is traced through its whole lineage. A hard taint in the lineage (an integer
//!    division, a cast of a FLOAT or DECIMAL to an integer, constant FLOAT or DECIMAL arithmetic,
//!    DECIMAL arithmetic, a CASE predicate that cannot be verified), a value outside the
//!    policy's domain, an untraceable lineage or an exhausted budget turns the policy off for the
//!    query.
//! 2. [`check_shapes`], on the optimized plan: a policy that is off leaves the base behavior,
//!    so a new shape of it that survives optimization fails the query with the reason (the base
//!    engine cannot execute it either); a shape that the optimizer reduced to a base shape (a
//!    bare-column sort key, a FULL join turned INNER, a folded `round`, a pruned window) plans as
//!    on the base. No marker enters the plan, so the optimizer plans every query as on the base
//!    (P1).
//!
//! The tracer memoizes every (plan column, analysis) it visits and charges every expression node,
//! plan node and plan column of both phases to one budget per query (P2): a query that does not
//! fit turns every active policy off. Diagnostics show at most [`SHOWN`] characters of a value.

use std::collections::HashMap;
use std::fmt::Write as _;

use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{JoinType, Result, ScalarValue, plan_err};
use datafusion::logical_expr::expr::WindowFunction;
use datafusion::logical_expr::{BinaryExpr, Case, Expr, ExprSchemable, LogicalPlan, Operator};

use crate::validate::Pass;

/// A newly supported shape and the values it accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    /// F9: computed sort keys, without a hard taint in the lineage of any sort key.
    SortKey,
    /// F9: FULL OUTER joins, without a hard taint in the lineage of any FULL join condition.
    FullJoin,
    /// F13: `round`, of arguments in the verified FLOAT domain ([`Domain::Float`]) with literal
    /// integer places.
    Round,
    /// F4'a: partition-only AVG/MIN/MAX windows, of arguments in [`Domain::Exact`].
    WindowArgument,
    /// F4'a: partition-only AVG/MIN/MAX windows, of partition keys in [`Domain::ExactKey`].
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

/// A `fmt::Write` that keeps the first [`SHOWN`] characters and then stops the formatter.
struct Bounded(String);

impl std::fmt::Write for Bounded {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let room = SHOWN.saturating_sub(self.0.len());
        if s.len() <= room {
            self.0.push_str(s);
            return Ok(());
        }
        let mut end = room;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        self.0.push_str(&s[..end]);
        Err(std::fmt::Error)
    }
}

/// `value` displayed, cut after [`SHOWN`] characters without formatting the rest.
fn show(value: &impl std::fmt::Display) -> String {
    let mut out = Bounded(String::new());
    if write!(out, "{value}").is_err() {
        out.0.push_str(" ...");
    }
    out.0
}

// ------------------------------------------------------------------------------------------------
// Value domains.

/// The deepest plan or expression that the tracer follows.
const MAX_DEPTH: usize = 256;

/// The most expression nodes, plan nodes and plan columns that the policies of one query visit.
const MAX_VISITS: usize = 100_000;

/// The most digits of a stored DECIMAL column that GQE's FLOAT64 representation holds exactly.
const STORED_DECIMAL_DIGITS: u8 = 15;

/// The field metadata key with a column's source type in the load manifest
/// ([`crate::l2::L2Types::planning_schema`]) for the columns that GQE stores as FLOAT64 (DOUBLE
/// and loader-converted DECIMAL columns): the server advertises each as DECIMAL(15, 2), whatever
/// its source type.
pub const SOURCE_TYPE_KEY: &str = "gqe_x.source_type";

/// What a traced value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A value of the domain.
    Value,
    /// A stored DECIMAL column (FLOAT64 in GQE, the approved loader conversion), or SUM, MIN or
    /// MAX of such columns. DuckDB computes DECIMAL arithmetic and `round` in decimal.
    StoredDecimal,
}

/// A traced value: its kind and whether it depends on a source column (not only on constants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Traced {
    kind: Kind,
    source: bool,
}

/// A domain of values that a policy accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Domain {
    /// `round` arguments (F13): DOUBLE or REAL source columns through `+`, `-`, `*`, `/`,
    /// selecting CASEs with verified predicates, SUM/MIN/MAX/AVG and casts to DOUBLE; stored
    /// DECIMAL columns through SUM/MIN/MAX and a cast to DOUBLE (Prod-DS query_84). No integer
    /// source, no literal, no DECIMAL arithmetic.
    Float,
    /// Window AVG/MIN/MAX arguments (F4'a): bare source columns of any type but a DECIMAL wider
    /// than FLOAT64 holds, or `+`, `-`, `*` of them and of literals of their numeric class, each
    /// over a source column; SUM, MIN and MAX of such values. Stored DECIMAL columns bare, through
    /// SUM/MIN/MAX and through a cast to DOUBLE that keeps their DECIMAL lineage, without
    /// arithmetic (Codex F4'a r6).
    Exact,
    /// Window partition keys (F4'a): [`Domain::Exact`] without aggregates of stored DECIMALs.
    ExactKey,
    /// Operands of a CASE predicate in [`Domain::Float`] (Codex F13 r3): comparisons, AND, OR,
    /// NOT and IS NULL of [`Domain::Exact`] values and of non-DECIMAL literals.
    Predicate,
}

impl Domain {
    fn operators(self) -> &'static [Operator] {
        match self {
            Domain::Float => &[
                Operator::Plus,
                Operator::Minus,
                Operator::Multiply,
                Operator::Divide,
            ],
            _ => &[Operator::Plus, Operator::Minus, Operator::Multiply],
        }
    }

    fn aggregates(self) -> &'static [&'static str] {
        match self {
            Domain::Float => &["sum", "min", "max", "avg"],
            _ => &["sum", "min", "max"],
        }
    }

    fn stored_aggregates(self) -> &'static [&'static str] {
        match self {
            Domain::ExactKey => &[],
            _ => &["sum", "min", "max"],
        }
    }

    /// Whether a [`Kind::StoredDecimal`] value is accepted as the traced value itself.
    fn stored_values(self) -> bool {
        !matches!(self, Domain::Float)
    }

    /// The kind of a source column of `field`, or `None` if it is outside the domain.
    fn leaf(self, field: &Field) -> Option<Kind> {
        if let Some(source) = field.metadata().get(SOURCE_TYPE_KEY) {
            // A column that GQE stores as FLOAT64: its source type decides.
            return match decimal_precision(source) {
                Some(p) if p <= STORED_DECIMAL_DIGITS => Some(Kind::StoredDecimal),
                Some(_) => None,
                None if source.trim().eq_ignore_ascii_case("DOUBLE") => Some(Kind::Value),
                None => None,
            };
        }
        let t = field.data_type();
        match t {
            DataType::Decimal32(p, _) | DataType::Decimal64(p, _) | DataType::Decimal128(p, _)
                if *p <= STORED_DECIMAL_DIGITS =>
            {
                Some(Kind::StoredDecimal)
            }
            t if is_decimal(t) => None,
            DataType::Float64 | DataType::Float32 => Some(Kind::Value),
            _ if self == Domain::Float => None,
            _ => Some(Kind::Value),
        }
    }

    /// The kind of a cast of a `kind` value from `from` to `to`, or `None` if it leaves the domain.
    /// A [`Kind::Value`] of a DECIMAL plan type is a manifest DOUBLE source that the server
    /// advertises as DECIMAL(15, 2) (real DECIMALs are [`Kind::StoredDecimal`] or outside every
    /// domain, DECIMAL literals are outside), so its cast to DOUBLE is the identity in GQE and in
    /// DuckDB (Codex framework r1 #7).
    fn cast(self, from: &DataType, to: &DataType, kind: Kind) -> Option<Kind> {
        let advertised_double = is_decimal(from) && *to == DataType::Float64;
        match (self, kind) {
            (Domain::Float, Kind::Value) => (*to == DataType::Float64
                && (is_float(from) || is_decimal(from)))
            .then_some(Kind::Value),
            (Domain::Float, Kind::StoredDecimal) => {
                (*to == DataType::Float64 && is_decimal_or_stored(from)).then_some(Kind::Value)
            }
            // Casts between non-numeric types (a string literal to a DATE or TIMESTAMP) select the
            // same rows in both engines.
            (Domain::Predicate, Kind::Value) => (widens_integer(from, to)
                || advertised_double
                || !from.is_numeric() && !to.is_numeric())
            .then_some(Kind::Value),
            (_, Kind::Value) => {
                (widens_integer(from, to) || advertised_double).then_some(Kind::Value)
            }
            // The DECIMAL lineage stays: no arithmetic on it (Codex F4'a r6).
            (_, Kind::StoredDecimal) => (*to == DataType::Float64 && is_decimal_or_stored(from))
                .then_some(Kind::StoredDecimal),
        }
    }

    fn literal(self, value: &ScalarValue) -> bool {
        let t = value.data_type();
        match self {
            Domain::Float => false,
            Domain::Exact | Domain::ExactKey => {
                !value.is_null() && t.is_numeric() && !is_decimal(&t)
            }
            Domain::Predicate => !value.is_null() && !is_decimal(&t),
        }
    }
}

fn is_float(t: &DataType) -> bool {
    matches!(t, DataType::Float16 | DataType::Float32 | DataType::Float64)
}

fn is_decimal(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..)
            | DataType::Decimal256(..)
    )
}

/// A DECIMAL, or the FLOAT64 that GQE stores for one (with server types, a loader-converted
/// column).
fn is_decimal_or_stored(t: &DataType) -> bool {
    is_decimal(t) || *t == DataType::Float64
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

fn is_temporal(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(..)
            | DataType::Time32(_)
            | DataType::Time64(_)
    )
}

/// Integer types, whose division DataFusion and GQE truncate.
fn is_integer(t: &DataType) -> bool {
    use DataType::*;
    matches!(
        t,
        Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
    )
}

/// Whether `from` and `to` are the same type, or integers of the same signedness with `to` wider.
pub(crate) fn widens_integer(from: &DataType, to: &DataType) -> bool {
    use DataType::*;
    let rank = |t: &DataType| match t {
        Int8 | UInt8 => Some(1),
        Int16 | UInt16 => Some(2),
        Int32 | UInt32 => Some(3),
        Int64 | UInt64 => Some(4),
        _ => None,
    };
    if from == to {
        return true;
    }
    (from.is_signed_integer() && to.is_signed_integer()
        || from.is_unsigned_integer() && to.is_unsigned_integer())
        && rank(from) < rank(to)
}

/// Whether `value` is an integer literal (possibly cast or negated).
pub(crate) fn integer_literal(value: &Expr) -> Option<i64> {
    match value {
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Some(*v),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Some(i64::from(*v)),
        Expr::Literal(ScalarValue::Int16(Some(v)), _) => Some(i64::from(*v)),
        Expr::Literal(ScalarValue::Int8(Some(v)), _) => Some(i64::from(*v)),
        Expr::Cast(cast) => integer_literal(&cast.expr),
        Expr::Negative(inner) => integer_literal(inner).map(|v| -v),
        _ => None,
    }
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

// ------------------------------------------------------------------------------------------------
// The tracer.

type ColumnKey = (*const LogicalPlan, usize);

/// Traces values through the plans of one query. Plan columns are memoized per analysis, and
/// every expression node, plan node and plan column visited is charged to one budget.
#[derive(Default)]
struct Tracer {
    visits: usize,
    taint: HashMap<ColumnKey, Result<Lineage, String>>,
    domain: HashMap<(ColumnKey, Domain), Result<Traced, String>>,
}

impl Tracer {
    fn visit(&mut self, depth: usize) -> Result<(), String> {
        self.visits += 1;
        if depth > MAX_DEPTH {
            return Err("a value nested too deeply to trace".into());
        }
        if self.visits > MAX_VISITS {
            return Err("a plan too large to trace".into());
        }
        Ok(())
    }

    /// The output column that `column` names in `plan`.
    fn index(plan: &LogicalPlan, e: &Expr) -> Result<usize, String> {
        match e {
            Expr::Column(column) => plan
                .schema()
                .index_of_column(column)
                .map_err(|_| format!("the untraceable column {column}")),
            _ => Err(format!("the untraceable expression {e}")),
        }
    }

    /// The expressions that define output column `index` of `plan`, with the plan they refer to,
    /// or the inputs whose column `index'` it passes through. `None` for a source column.
    fn definition<'a>(plan: &'a LogicalPlan, index: usize) -> Result<Definition<'a>, String> {
        use datafusion::logical_expr::Distinct;
        if index >= plan.schema().fields().len() {
            return Err(format!(
                "a column beyond the output of a {} node",
                plan.display()
            ));
        }
        Ok(match plan {
            LogicalPlan::TableScan(scan) => Definition::Source(scan.projected_schema.field(index)),
            LogicalPlan::EmptyRelation(_) => Definition::Empty,
            LogicalPlan::Projection(p) => match p.expr.get(index) {
                Some(e) => Definition::Exprs(vec![e], &p.input),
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
                let outputs = j.schema.fields().len();
                if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                    Definition::Columns(vec![(&j.right, index)])
                } else if index < left {
                    Definition::Columns(vec![(&j.left, index)])
                } else if outputs == left + right {
                    Definition::Columns(vec![(&j.right, index - left)])
                } else if outputs == left + 1
                    && j.schema.field(index).data_type() == &DataType::Boolean
                {
                    // The mark column of a mark join.
                    Definition::Mark
                } else {
                    return Err(format!("an untraceable {} join output", j.join_type));
                }
            }
            LogicalPlan::Aggregate(a) => {
                // The grouping keys (of a grouping set: its distinct expressions, then the
                // internal grouping id), then the aggregates.
                let keys = match a.group_expr.as_slice() {
                    [Expr::GroupingSet(set)] => set.distinct_expr(),
                    keys if keys.iter().any(|g| matches!(g, Expr::GroupingSet(_))) => {
                        return Err("an untraceable grouping-set output".into());
                    }
                    keys => keys.iter().collect(),
                };
                let groups = a.group_expr_len().map_err(|e| e.to_string())?;
                if index < keys.len() {
                    Definition::Group(
                        keys[index],
                        &a.input,
                        !matches!(a.group_expr.as_slice(), [Expr::GroupingSet(_)]),
                    )
                } else if index < groups {
                    Definition::GroupingId
                } else {
                    match a.aggr_expr.get(index - groups) {
                        Some(e) => Definition::Aggregate(e, &a.input),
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
                        Some(e) => Definition::Window(e, &w.input),
                        None => return Err("an untraceable window output".into()),
                    }
                }
            }
            LogicalPlan::Union(u) => {
                Definition::Columns(u.inputs.iter().map(|i| (i.as_ref(), index)).collect())
            }
            LogicalPlan::Values(v) => {
                let mut exprs = vec![];
                for row in &v.values {
                    match row.get(index) {
                        Some(e) => exprs.push(e),
                        None => return Err("an untraceable VALUES output".into()),
                    }
                }
                Definition::Exprs(exprs, plan)
            }
            other => return Err(format!("an untraceable {} node", other.display())),
        })
    }

    // -- Hard taints: the operations whose value GQE computes in another domain than DuckDB.

    /// The lineage of `e` over `plan`, or the first hard taint in it.
    fn taint_expr(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<Lineage, String> {
        self.visit(depth)?;
        let schema = plan.schema();
        let typed = |e: &Expr| {
            e.get_type(schema)
                .map_err(|_| format!("the untraceable expression {}", show(e)))
        };
        let constant = |n: Numeric| Lineage {
            numeric: n,
            source: false,
        };
        match e {
            Expr::Alias(alias) => self.taint_expr(&alias.expr, plan, depth + 1),
            Expr::Column(_) => {
                let index = Self::index(plan, e)?;
                self.taint_column(plan, index, depth + 1)
            }
            Expr::Literal(value, _) => Ok(constant(Numeric::of(&value.data_type()))),
            Expr::BinaryExpr(BinaryExpr { left, op, right }) if is_arithmetic(op) => {
                let l = self.taint_expr(left, plan, depth + 1)?;
                let r = self.taint_expr(right, plan, depth + 1)?;
                let t = typed(e)?;
                if matches!(op, Operator::Divide | Operator::IntegerDivide) && is_integer(&t) {
                    return Err(format!("the integer division {}", show(e)));
                }
                if l.numeric == Numeric::Decimal || r.numeric == Numeric::Decimal {
                    return Err(format!("the DECIMAL arithmetic {}", show(e)));
                }
                let fractional = |n: Numeric| matches!(n, Numeric::Float | Numeric::Decimal);
                if !l.source
                    && !r.source
                    && (fractional(l.numeric)
                        || fractional(r.numeric)
                        || is_float(&t)
                        || is_decimal(&t))
                {
                    return Err(format!("the constant arithmetic {}", show(e)));
                }
                let numeric = if l.numeric == Numeric::Float || r.numeric == Numeric::Float {
                    Numeric::Float
                } else {
                    Numeric::of(&t)
                };
                Ok(Lineage {
                    numeric,
                    source: l.source || r.source,
                })
            }
            Expr::Cast(datafusion::logical_expr::Cast { expr, data_type })
            | Expr::TryCast(datafusion::logical_expr::TryCast { expr, data_type }) => {
                let inner = self.taint_expr(expr, plan, depth + 1)?;
                let from = typed(expr)?;
                if matches!(inner.numeric, Numeric::Float | Numeric::Decimal)
                    && is_integer(data_type)
                {
                    return Err(format!("the cast from {from} to {data_type} {}", show(e)));
                }
                let numeric = if is_float(data_type) {
                    Numeric::Float
                } else if is_decimal(data_type) && is_decimal(&from) {
                    // A coercion between DECIMAL types keeps what the value is (a manifest
                    // DOUBLE stays a DOUBLE).
                    inner.numeric
                } else {
                    Numeric::of(data_type)
                };
                Ok(Lineage {
                    numeric,
                    source: inner.source,
                })
            }
            Expr::Case(case) => self.taint_case(case, e, plan, depth),
            Expr::ScalarSubquery(_)
            | Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::OuterReferenceColumn(..)
            | Expr::Placeholder(_) => Err(format!("the untraceable expression {}", show(e))),
            Expr::AggregateFunction(function) => {
                let mut numeric = vec![];
                for argument in &function.params.args {
                    numeric.push(self.taint_expr(argument, plan, depth + 1)?.numeric);
                }
                if let Some(filter) = &function.params.filter {
                    self.taint_expr(filter, plan, depth + 1)?;
                }
                for sort in &function.params.order_by {
                    self.taint_expr(&sort.expr, plan, depth + 1)?;
                }
                Ok(Lineage {
                    numeric: aggregate_numeric(function.func.name(), &numeric, &typed(e)?),
                    source: true,
                })
            }
            Expr::WindowFunction(function) => {
                let mut numeric = vec![];
                for argument in &function.params.args {
                    numeric.push(self.taint_expr(argument, plan, depth + 1)?.numeric);
                }
                for key in &function.params.partition_by {
                    self.taint_expr(key, plan, depth + 1)?;
                }
                for sort in &function.params.order_by {
                    self.taint_expr(&sort.expr, plan, depth + 1)?;
                }
                Ok(Lineage {
                    numeric: aggregate_numeric(function.fun.name(), &numeric, &typed(e)?),
                    source: true,
                })
            }
            e => {
                // Every other expression (functions, comparisons, IN lists, ...): its operands are
                // traced; it computes no arithmetic of its own.
                let mut numeric = vec![];
                let mut source = false;
                let operands = children(e);
                for child in &operands {
                    let t = self.taint_expr(child, plan, depth + 1)?;
                    numeric.push(t.numeric);
                    source |= t.source;
                }
                let t = typed(e)?;
                let numeric = if (is_float(&t) || is_decimal(&t))
                    && numeric.contains(&Numeric::Decimal)
                {
                    Numeric::Decimal
                } else if (is_float(&t) || is_decimal(&t)) && numeric.contains(&Numeric::Float) {
                    Numeric::Float
                } else {
                    Numeric::of(&t)
                };
                Ok(Lineage {
                    numeric,
                    // A function without operands (now(), random()) is not a constant of the query.
                    source: source || operands.is_empty(),
                })
            }
        }
    }

    /// A CASE: every predicate must select the same rows in GQE and DuckDB (Codex F13 r3).
    fn taint_case(
        &mut self,
        case: &Case,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<Lineage, String> {
        let mut numeric = vec![];
        let mut source = false;
        if let Some(operand) = case.expr.as_deref() {
            source |= self.verified_predicate(operand, e, plan, depth + 1)?;
        }
        for (when, then) in &case.when_then_expr {
            source |= self.verified_predicate(when, e, plan, depth + 1)?;
            let t = self.taint_expr(then, plan, depth + 1)?;
            numeric.push(t.numeric);
            source |= t.source;
        }
        if let Some(otherwise) = case.else_expr.as_deref() {
            let t = self.taint_expr(otherwise, plan, depth + 1)?;
            numeric.push(t.numeric);
            source |= t.source;
        }
        let t = e
            .get_type(plan.schema())
            .map_err(|_| format!("the untraceable expression {}", show(e)))?;
        Ok(Lineage {
            numeric: Numeric::join(&numeric, &t),
            source,
        })
    }

    /// Whether `predicate` (or a simple CASE's operand) depends on a source column; an error if
    /// it has a hard taint or is outside [`Domain::Predicate`].
    fn verified_predicate(
        &mut self,
        predicate: &Expr,
        case: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<bool, String> {
        let lineage = self.taint_expr(predicate, plan, depth)?;
        match self.domain_expr(Domain::Predicate, predicate, plan, depth) {
            Ok(t) if t.kind == Kind::Value => Ok(lineage.source),
            Ok(_) => Err(format!(
                "the CASE predicate {} of {}",
                show(predicate),
                show(case)
            )),
            Err(why) => Err(format!(
                "the CASE predicate {} of {}, which contains {}",
                show(predicate),
                show(case),
                show(&why)
            )),
        }
    }

    fn taint_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Result<Lineage, String> {
        self.visit(depth)?;
        let key = (plan as *const LogicalPlan, index);
        if let Some(result) = self.taint.get(&key) {
            return result.clone();
        }
        let result = self.compute_taint_column(plan, index, depth);
        self.taint.insert(key, result.clone());
        result
    }

    fn compute_taint_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Result<Lineage, String> {
        match Self::definition(plan, index)? {
            Definition::Source(field) => Ok(Lineage {
                numeric: Numeric::of_source(field),
                source: true,
            }),
            Definition::Empty => Ok(Lineage {
                numeric: Numeric::Other,
                source: false,
            }),
            Definition::Mark => Ok(Lineage {
                numeric: Numeric::Other,
                source: true,
            }),
            Definition::GroupingId => Ok(Lineage {
                numeric: Numeric::Integer,
                source: true,
            }),
            // Every input of a UNION (every VALUES row) must depend on a source column for the
            // column to (Codex framework r1 #8): a constant branch taints whatever the others are.
            Definition::Columns(columns) => {
                let mut numeric = vec![];
                let mut source = true;
                for (input, index) in columns {
                    let t = self.taint_column(input, index, depth + 1)?;
                    numeric.push(t.numeric);
                    source &= t.source;
                }
                let t = plan.schema().field(index).data_type().clone();
                Ok(Lineage {
                    numeric: Numeric::join(&numeric, &t),
                    source,
                })
            }
            Definition::Exprs(exprs, input) => {
                let mut numeric = vec![];
                let mut source = true;
                for e in exprs {
                    let t = self.taint_expr(e, input, depth + 1)?;
                    numeric.push(t.numeric);
                    source &= t.source;
                }
                let t = plan.schema().field(index).data_type().clone();
                Ok(Lineage {
                    numeric: Numeric::join(&numeric, &t),
                    source,
                })
            }
            Definition::Group(e, input, _)
            | Definition::Aggregate(e, input)
            | Definition::Window(e, input) => self.taint_expr(e, input, depth + 1),
        }
    }

    // -- Domains.

    fn domain_expr(
        &mut self,
        d: Domain,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<Traced, String> {
        self.visit(depth)?;
        let value = |source| Traced {
            kind: Kind::Value,
            source,
        };
        match e {
            Expr::Alias(alias) => self.domain_expr(d, &alias.expr, plan, depth + 1),
            Expr::Column(_) => {
                let index = Self::index(plan, e)?;
                self.domain_column(d, plan, index, depth + 1)
            }
            // DATE or TIMESTAMP arithmetic (`DATE '2010-06-08' + INTERVAL '100 days'`, SNB bi-2) in a
            // predicate: both engines compute the same instant, also from constants.
            Expr::BinaryExpr(BinaryExpr { left, op, right })
                if d == Domain::Predicate
                    && matches!(op, Operator::Plus | Operator::Minus)
                    && e.get_type(plan.schema()).is_ok_and(|t| is_temporal(&t)) =>
            {
                let l = self.domain_expr(d, left, plan, depth + 1)?;
                let r = self.domain_expr(d, right, plan, depth + 1)?;
                Ok(value(l.source || r.source))
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) if d.operators().contains(op) => {
                let l = self.domain_expr(d, left, plan, depth + 1)?;
                let r = self.domain_expr(d, right, plan, depth + 1)?;
                // DataFusion folds constant arithmetic in FLOAT64 where DuckDB computes it in
                // DECIMAL (Codex F4'a r5, r6), also through projected columns.
                if !l.source && !r.source {
                    return Err(format!("the constant arithmetic {e}"));
                }
                if l.kind != Kind::Value || r.kind != Kind::Value {
                    return Err(format!("DECIMAL arithmetic {e}"));
                }
                Ok(value(true))
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right })
                if d == Domain::Predicate && is_predicate_operator(op) =>
            {
                let l = self.domain_expr(d, left, plan, depth + 1)?;
                let r = self.domain_expr(d, right, plan, depth + 1)?;
                if matches!(op, Operator::And | Operator::Or) {
                    if l.kind != Kind::Value || r.kind != Kind::Value {
                        return Err(format!("the predicate {e}"));
                    }
                } else if l.kind != r.kind {
                    // A stored DECIMAL compared with anything but a stored DECIMAL compares a
                    // FLOAT64 in GQE and a DECIMAL in DuckDB.
                    return Err(format!(
                        "a comparison of a DECIMAL value with another value {e}"
                    ));
                }
                Ok(value(l.source || r.source))
            }
            Expr::BinaryExpr(binary) => Err(format!("the operator {}", binary.op)),
            Expr::Not(inner) if d == Domain::Predicate => {
                let t = self.domain_expr(d, inner, plan, depth + 1)?;
                if t.kind != Kind::Value {
                    return Err(format!("the predicate {e}"));
                }
                Ok(t)
            }
            Expr::IsNull(inner) | Expr::IsNotNull(inner) if d == Domain::Predicate => {
                let t = self.domain_expr(d, inner, plan, depth + 1)?;
                Ok(value(t.source))
            }
            Expr::Cast(cast) => {
                let from = cast
                    .expr
                    .get_type(plan.schema())
                    .map_err(|_| format!("the untraceable cast {e}"))?;
                let inner = self.domain_expr(d, &cast.expr, plan, depth + 1)?;
                if from == cast.data_type {
                    return Ok(inner);
                }
                match d.cast(&from, &cast.data_type, inner.kind) {
                    Some(kind) => Ok(Traced {
                        kind,
                        source: inner.source,
                    }),
                    None => Err(format!("a cast from {from} to {}", cast.data_type)),
                }
            }
            Expr::Case(case) if d == Domain::Float && case.expr.is_none() => {
                let mut kind = None;
                let mut source = false;
                for (when, then) in &case.when_then_expr {
                    // The selection must be the same in both engines (Codex F13 r3).
                    let predicate = self.domain_expr(Domain::Predicate, when, plan, depth + 1)?;
                    if predicate.kind != Kind::Value {
                        return Err(format!("the CASE predicate {when}"));
                    }
                    if let Some(selected) = self.selected(d, then, plan, depth + 1)? {
                        if kind.is_some_and(|k| k != selected.kind) {
                            return Err(format!("a CASE that mixes DECIMAL and DOUBLE: {e}"));
                        }
                        kind = Some(selected.kind);
                        source |= selected.source;
                    }
                }
                if let Some(otherwise) = case.else_expr.as_deref() {
                    if let Some(selected) = self.selected(d, otherwise, plan, depth + 1)? {
                        if kind.is_some_and(|k| k != selected.kind) {
                            return Err(format!("a CASE that mixes DECIMAL and DOUBLE: {e}"));
                        }
                        kind = Some(selected.kind);
                        source |= selected.source;
                    }
                }
                Ok(Traced {
                    kind: kind.unwrap_or(Kind::Value),
                    source,
                })
            }
            Expr::Case(_) => Err(format!("the CASE {e}")),
            Expr::Literal(v, _) if d.literal(v) => Ok(value(false)),
            Expr::Literal(..) => Err(format!("the literal {e}")),
            _ => Err(format!("the expression {e}")),
        }
    }

    /// A THEN or ELSE result of a selecting CASE: its trace, or `None` for a NULL literal.
    fn selected(
        &mut self,
        d: Domain,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<Option<Traced>, String> {
        // NULL results are charged too (Codex framework r1 #6).
        self.visit(depth)?;
        let null = |e: &Expr| matches!(e, Expr::Literal(value, _) if value.is_null());
        match e {
            e if null(e) => Ok(None),
            Expr::Cast(cast) if null(&cast.expr) => Ok(None),
            e => self.domain_expr(d, e, plan, depth).map(Some),
        }
    }

    fn domain_column(
        &mut self,
        d: Domain,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Result<Traced, String> {
        self.visit(depth)?;
        let key = ((plan as *const LogicalPlan, index), d);
        if let Some(result) = self.domain.get(&key) {
            return result.clone();
        }
        let result = self.compute_domain_column(d, plan, index, depth);
        self.domain.insert(key, result.clone());
        result
    }

    fn compute_domain_column(
        &mut self,
        d: Domain,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Result<Traced, String> {
        match Self::definition(plan, index)? {
            Definition::Source(field) => match d.leaf(field) {
                Some(kind) => Ok(Traced { kind, source: true }),
                None => {
                    let source = field
                        .metadata()
                        .get(SOURCE_TYPE_KEY)
                        .map(|t| format!(" (source type {t})"))
                        .unwrap_or_default();
                    Err(format!(
                        "the source column {} of type {}{source}",
                        field.name(),
                        field.data_type()
                    ))
                }
            },
            Definition::Exprs(exprs, input) => {
                let mut traced: Option<Traced> = None;
                for e in exprs {
                    let t = self.domain_expr(d, e, input, depth + 1)?;
                    if traced.is_some_and(|k| k.kind != t.kind) {
                        return Err("values that mix DECIMAL and DOUBLE".into());
                    }
                    // Every row (UNION input) must depend on a source column (Codex framework
                    // r1 #8).
                    traced = Some(Traced {
                        kind: t.kind,
                        source: t.source && traced.is_none_or(|k| k.source),
                    });
                }
                traced.ok_or_else(|| "an empty VALUES".to_string())
            }
            Definition::Columns(columns) => {
                let mut traced: Option<Traced> = None;
                for (input, index) in columns {
                    let t = self.domain_column(d, input, index, depth + 1)?;
                    if traced.is_some_and(|k| k.kind != t.kind) {
                        return Err("a UNION that mixes DECIMAL and DOUBLE".into());
                    }
                    // Every row (UNION input) must depend on a source column (Codex framework
                    // r1 #8).
                    traced = Some(Traced {
                        kind: t.kind,
                        source: t.source && traced.is_none_or(|k| k.source),
                    });
                }
                traced.ok_or_else(|| "an empty UNION".to_string())
            }
            Definition::Group(e, input, true) => self.domain_expr(d, e, input, depth + 1),
            Definition::Group(..) | Definition::GroupingId => Err("a grouping-set output".into()),
            Definition::Aggregate(measure, input) => {
                let measure = strip_alias(measure);
                let Expr::AggregateFunction(function) = measure else {
                    return Err(format!("the aggregate {measure}"));
                };
                let name = function.func.name();
                if function.params.filter.is_some()
                    || function.params.args.is_empty()
                    || function.params.distinct
                {
                    return Err(format!("the aggregate {measure}"));
                }
                let mut kinds = vec![];
                for argument in &function.params.args {
                    kinds.push(self.domain_expr(d, argument, input, depth + 1)?);
                }
                let source = kinds.iter().any(|k| k.source);
                if kinds.iter().all(|k| k.kind == Kind::Value) && d.aggregates().contains(&name) {
                    Ok(Traced {
                        kind: Kind::Value,
                        source,
                    })
                } else if kinds.iter().all(|k| k.kind == Kind::StoredDecimal)
                    && d.stored_aggregates().contains(&name)
                {
                    Ok(Traced {
                        kind: Kind::StoredDecimal,
                        source,
                    })
                } else {
                    Err(format!("the aggregate {measure}"))
                }
            }
            Definition::Window(..) => Err("a window function output".into()),
            Definition::Empty | Definition::Mark => {
                Err(format!("an untraceable {} output", plan.display()))
            }
        }
    }
}

/// How a plan column is defined ([`Tracer::definition`]).
enum Definition<'a> {
    /// A source column.
    Source(&'a Field),
    /// A column of an empty relation.
    Empty,
    /// The mark column of a mark join.
    Mark,
    /// The grouping id of a grouping set.
    GroupingId,
    /// Each of these expressions (one per VALUES row) over the plan.
    Exprs(Vec<&'a Expr>, &'a LogicalPlan),
    /// Each of these input columns.
    Columns(Vec<(&'a LogicalPlan, usize)>),
    /// A grouping key over the input; `false` for an expression of a grouping set.
    Group(&'a Expr, &'a LogicalPlan, bool),
    /// An aggregate over the input.
    Aggregate(&'a Expr, &'a LogicalPlan),
    /// A window function over the input.
    Window(&'a Expr, &'a LogicalPlan),
}

fn children(e: &Expr) -> Vec<&Expr> {
    let mut children = vec![];
    let _ = e.apply_children(|c| {
        children.push(c);
        Ok(TreeNodeRecursion::Continue)
    });
    children
}

fn is_predicate_operator(op: &Operator) -> bool {
    use Operator::*;
    matches!(
        op,
        Eq | NotEq | Lt | LtEq | Gt | GtEq | IsDistinctFrom | IsNotDistinctFrom | And | Or
    )
}

fn is_arithmetic(op: &Operator) -> bool {
    matches!(
        op,
        Operator::Plus
            | Operator::Minus
            | Operator::Multiply
            | Operator::Divide
            | Operator::IntegerDivide
            | Operator::Modulo
    )
}

/// What a value of a lineage is computed as, in GQE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Numeric {
    Integer,
    /// FLOAT or DOUBLE, also a manifest DOUBLE that the server advertises as DECIMAL(15, 2).
    Float,
    /// A DECIMAL (FLOAT64 in GQE, DECIMAL in DuckDB), also a loader-converted DECIMAL or HUGEINT.
    Decimal,
    Other,
}

impl Numeric {
    fn of(t: &DataType) -> Numeric {
        if is_integer(t) {
            Numeric::Integer
        } else if is_float(t) {
            Numeric::Float
        } else if is_decimal(t) {
            Numeric::Decimal
        } else {
            Numeric::Other
        }
    }

    /// A source column: its manifest source type where the server advertises another one.
    fn of_source(field: &Field) -> Numeric {
        match field.metadata().get(SOURCE_TYPE_KEY) {
            Some(source) if source.trim().eq_ignore_ascii_case("DOUBLE") => Numeric::Float,
            Some(_) => Numeric::Decimal,
            None => Numeric::of(field.data_type()),
        }
    }

    /// The combination of alternatives (CASE results, UNION inputs) of type `t`.
    fn join(alternatives: &[Numeric], t: &DataType) -> Numeric {
        if alternatives.contains(&Numeric::Decimal) {
            Numeric::Decimal
        } else if alternatives.contains(&Numeric::Float) && (is_float(t) || is_decimal(t)) {
            Numeric::Float
        } else {
            Numeric::of(t)
        }
    }
}

/// A traced lineage: what its value is computed as and whether it depends on a source column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lineage {
    numeric: Numeric,
    source: bool,
}

/// What an aggregate or window function of `arguments` computes, returning `t`.
fn aggregate_numeric(name: &str, arguments: &[Numeric], t: &DataType) -> Numeric {
    match name {
        // DuckDB averages a DECIMAL in DOUBLE, as GQE does.
        "avg" | "mean" => Numeric::Float,
        "sum" | "min" | "max" | "first_value" | "last_value" | "any_value" => {
            Numeric::join(arguments, t)
        }
        _ => Numeric::of(t),
    }
}

// ------------------------------------------------------------------------------------------------
// Phase 1: decide the policies of a query.

/// The active policies that a query turned off, with the reason.
#[derive(Debug, Default)]
pub struct Decisions {
    off: Vec<(Policy, String)>,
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

    /// Whether every active policy is off (nothing is left to decide).
    fn all_off(&self) -> bool {
        Policy::ALL.iter().all(|p| !self.is_on(*p))
    }
}

/// Decides every active policy for the query with the `written` and `coerced` (analyzed) plans:
/// a policy is off if any of its candidates in the query has a hard taint, a value outside the
/// policy's domain or an untraceable lineage, or if the query exceeds the budget.
pub fn decide(written: &LogicalPlan, coerced: &LogicalPlan) -> Decisions {
    let mut decisions = Decisions::default();
    if !any_active() {
        return decisions;
    }
    let mut tracer = Tracer::default();
    let result = (|| -> Result<(), String> {
        if active(Policy::Round) {
            decide_rounds(written, Pass::Written, &mut tracer, &mut decisions)?;
            decide_rounds(coerced, Pass::Coerced, &mut tracer, &mut decisions)?;
        }
        decide_shapes(coerced, &mut tracer, &mut decisions)
    })();
    if let Err(why) = result {
        // The budget or the depth is exhausted while finding candidates: no policy is verified.
        for policy in Policy::ALL {
            decisions.turn_off(policy, format!("GQE cannot verify {why}"));
        }
    }
    decisions
}

/// Visits every plan node (including subqueries) of `plan` in pre-order, charged to the budget.
fn each_node(
    plan: &LogicalPlan,
    tracer: &mut Tracer,
    f: &mut dyn FnMut(&LogicalPlan, &mut Tracer) -> Result<(), String>,
) -> Result<(), String> {
    let mut failure = None;
    let _ = plan.apply_with_subqueries(|node| {
        if let Err(why) = tracer.visit(0).and_then(|()| f(node, tracer)) {
            failure = Some(why);
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    failure.map_or(Ok(()), Err)
}

/// Every `round` call of every node of `plan`: literal integer places within INTEGER for every
/// call (Codex framework r1 #4), a DOUBLE argument as written, and in the coerced plan an argument
/// in [`Domain::Float`] without a hard taint. Expression nodes are charged as they are searched.
fn decide_rounds(
    plan: &LogicalPlan,
    pass: Pass,
    tracer: &mut Tracer,
    decisions: &mut Decisions,
) -> Result<(), String> {
    each_node(plan, tracer, &mut |node, tracer| {
        if !decisions.is_on(Policy::Round) {
            return Ok(());
        }
        let input = expression_plan(node);
        let mut calls = vec![];
        let mut failure = None;
        let _ = node.apply_expressions(|e| {
            e.apply(|e| {
                if let Err(why) = tracer.visit(0) {
                    failure = Some(why);
                    return Ok(TreeNodeRecursion::Stop);
                }
                if let Expr::ScalarFunction(f) = e
                    && f.name() == "round"
                {
                    calls.push(f.args.clone());
                }
                Ok(TreeNodeRecursion::Continue)
            })
        });
        if let Some(why) = failure {
            return Err(why);
        }
        for args in calls {
            if let Some(why) = unverified_round(&args, input, pass, tracer) {
                decisions.turn_off(Policy::Round, why);
                return Ok(());
            }
        }
        Ok(())
    })
}

/// The sort keys, FULL join conditions and partition-only AVG/MIN/MAX windows of the coerced
/// plan.
fn decide_shapes(
    plan: &LogicalPlan,
    tracer: &mut Tracer,
    decisions: &mut Decisions,
) -> Result<(), String> {
    each_node(plan, tracer, &mut |node, tracer| {
        if decisions.all_off() {
            return Ok(());
        }
        match node {
            // Every sort key, also a bare column: the optimizer can inline a computed column
            // into a key.
            LogicalPlan::Sort(sort) if decisions.is_on(Policy::SortKey) => {
                for key in &sort.expr {
                    if let Err(why) = tracer.taint_expr(&key.expr, &sort.input, 0) {
                        decisions.turn_off(
                            Policy::SortKey,
                            hard_taint_reason("a computed sort key", &why, &key.expr),
                        );
                        break;
                    }
                }
            }
            LogicalPlan::Join(join)
                if join.join_type == JoinType::Full && decisions.is_on(Policy::FullJoin) =>
            {
                let mut operands: Vec<(&Expr, &LogicalPlan)> = vec![];
                for (left, right) in &join.on {
                    operands.push((left, &join.left));
                    operands.push((right, &join.right));
                }
                if let Some(filter) = &join.filter {
                    operands.push((filter, node));
                }
                for (operand, input) in operands {
                    if let Err(why) = tracer.taint_expr(operand, input, 0) {
                        decisions.turn_off(
                            Policy::FullJoin,
                            hard_taint_reason("a FULL OUTER join condition", &why, operand),
                        );
                        break;
                    }
                }
            }
            LogicalPlan::Window(window) => {
                for expr in &window.window_expr {
                    let Expr::WindowFunction(function) = strip_alias(expr) else {
                        continue;
                    };
                    if !is_new_window(function) {
                        continue;
                    }
                    let name = function.fun.name().to_string();
                    if decisions.is_on(Policy::WindowKey) {
                        for key in &function.params.partition_by {
                            let checked = tracer
                                .domain_expr(Domain::ExactKey, key, &window.input, 0)
                                .and_then(|t| accept(Domain::ExactKey, t, key))
                                .and_then(|()| {
                                    tracer.taint_expr(key, &window.input, 0).map(|_| ())
                                });
                            if let Err(why) = checked {
                                decisions.turn_off(
                                    Policy::WindowKey,
                                    format!(
                                        "GQE does not support a window partition key outside bare \
                                         source columns and their +, -, *: {} contains {why}",
                                        show(key)
                                    ),
                                );
                                break;
                            }
                        }
                    }
                    if decisions.is_on(Policy::WindowArgument) {
                        for argument in &function.params.args {
                            let why = unverified_window_argument(
                                argument,
                                &window.input,
                                name == "avg",
                                tracer,
                            )
                            .or_else(|| tracer.taint_expr(argument, &window.input, 0).err());
                            if let Some(why) = why {
                                decisions.turn_off(
                                    Policy::WindowArgument,
                                    format!(
                                        "GQE does not support {name} as a window function over a \
                                         value outside bare source columns and their +, -, *: {} \
                                         contains {why}",
                                        show(argument)
                                    ),
                                );
                                break;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })
}

/// Whether `function` is a window that F4'a added: AVG, MIN or MAX over whole partitions (no ORDER
/// BY). SUM, COUNT and ordered windows keep the base behavior (Codex F4'a r5).
fn is_new_window(function: &WindowFunction) -> bool {
    matches!(function.fun.name(), "avg" | "min" | "max") && function.params.order_by.is_empty()
}

fn accept(d: Domain, t: Traced, value: &Expr) -> Result<(), String> {
    match t.kind {
        Kind::Value => Ok(()),
        Kind::StoredDecimal if d.stored_values() => Ok(()),
        Kind::StoredDecimal => Err(format!(
            "the DECIMAL value {}, not cast to DOUBLE",
            show(value)
        )),
    }
}

fn hard_taint_reason(context: &str, why: &str, value: &Expr) -> String {
    format!(
        "GQE does not support {context} over {why}: GQE truncates integer divisions and casts to \
         integers and computes DECIMALs and folded constants in FLOAT64, DuckDB does not: {}",
        show(value)
    )
}

/// Whether `round(args)` has no places or literal integer places within INTEGER.
fn literal_places(args: &[Expr]) -> bool {
    match args {
        [_] => true,
        [_, places] => integer_literal(places).is_some_and(|p| i32::try_from(p).is_ok()),
        _ => false,
    }
}

fn places_reason(args: &[Expr]) -> String {
    let mut shown = String::new();
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            shown.push_str(", ");
        }
        shown.push_str(&show(a));
    }
    format!("GQE supports round only with literal integer places within INTEGER: round({shown})")
}

/// Why GQE may round `args` differently from DuckDB, or `None` if the check of `pass` verifies it.
fn unverified_round(
    args: &[Expr],
    plan: &LogicalPlan,
    pass: Pass,
    tracer: &mut Tracer,
) -> Option<String> {
    let Some(argument) = args.first() else {
        return Some("GQE supports round only with an argument".into());
    };
    if !literal_places(args) {
        return Some(places_reason(args));
    }
    let not_double = |from: &DataType| {
        format!(
            "GQE supports round only of DOUBLE values, not of {from}: DuckDB rounds integers and \
             DECIMALs in their own type and REAL in REAL, GQE rounds a FLOAT64: {}",
            show(argument)
        )
    };
    match pass {
        Pass::Written => match argument.get_type(plan.schema()) {
            Ok(DataType::Float64) | Err(_) => None,
            Ok(from) => Some(not_double(&from)),
        },
        Pass::Coerced => {
            match argument.get_type(plan.schema()) {
                Ok(DataType::Float64) => {}
                Ok(from) => return Some(not_double(&from)),
                Err(_) => {
                    return Some(format!(
                        "GQE cannot verify the argument of round: {}",
                        show(argument)
                    ));
                }
            }
            let result = tracer
                .domain_expr(Domain::Float, argument, plan, 0)
                .and_then(|t| accept(Domain::Float, t, argument))
                .and_then(|()| tracer.taint_expr(argument, plan, 0).map(|_| ()));
            result.err().map(|why| {
                format!(
                    "GQE supports round only of DOUBLE values computed from DOUBLE source columns \
                     with +, -, * and /, or from stored DECIMAL columns of at most 15 digits \
                     through SUM, MIN, MAX and a cast to DOUBLE; {} contains {why}",
                    show(argument)
                )
            })
        }
        Pass::Optimized => None,
    }
}

/// Why an AVG/MIN/MAX window argument over `input` is outside [`Domain::Exact`]. AVG's own
/// coercion to FLOAT64 of an integer of at most 32 bits is accepted: its FLOAT64 sum is exact below
/// 2^53, like DuckDB's.
fn unverified_window_argument(
    value: &Expr,
    input: &LogicalPlan,
    is_avg: bool,
    tracer: &mut Tracer,
) -> Option<String> {
    let mut value = value;
    if is_avg
        && let Expr::Cast(cast) = value
        && cast.data_type == DataType::Float64
        && cast.expr.get_type(input.schema()).is_ok_and(|from| {
            matches!(
                from,
                DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
            )
        })
    {
        value = &cast.expr;
    }
    tracer
        .domain_expr(Domain::Exact, value, input, 0)
        .and_then(|t| accept(Domain::Exact, t, value))
        .err()
}

// ------------------------------------------------------------------------------------------------
// Phase 2: the shapes of the optimized plan.

/// Fails if the optimized `plan` holds a new shape of a policy that `decisions` turned off (the
/// base engine cannot execute it either), or a `round` call without literal integer places. A
/// shape that the optimizer reduced to a base shape plans as on the base. The plan is walked once,
/// without tracing.
pub fn check_shapes(plan: &LogicalPlan, decisions: &Decisions) -> Result<()> {
    if decisions.off.is_empty() && !active(Policy::Round) {
        return Ok(());
    }
    let mut failure: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        failure = shape_failure(node, decisions);
        Ok(if failure.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    match failure {
        Some(why) => plan_err!("{why}"),
        None => Ok(()),
    }
}

fn shape_failure(node: &LogicalPlan, decisions: &Decisions) -> Option<String> {
    if active(Policy::Round) {
        let mut failure = None;
        let _ = node.apply_expressions(|e| {
            e.apply(|e| {
                if let Expr::ScalarFunction(f) = e
                    && f.name() == "round"
                {
                    failure = match decisions.reason(Policy::Round) {
                        Some(why) => Some(why.to_string()),
                        // Every surviving call (Codex framework r1 #4).
                        None => (!literal_places(&f.args)).then(|| places_reason(&f.args)),
                    };
                }
                Ok(if failure.is_some() {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })
        });
        if failure.is_some() {
            return failure;
        }
    }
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
}
