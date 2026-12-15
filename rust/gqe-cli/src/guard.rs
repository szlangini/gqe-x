// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Guards for newly supported plan shapes (experiment/design/NUMERIC-DOMAIN-POLICY.md).
//!
//! A fix that lets GQE execute a new shape (a computed sort key, a FULL OUTER join, `round`, a
//! partitioned AVG/MIN/MAX window) must not expose a value that GQE computes in another numeric
//! domain than DuckDB (KNOWN-GQE-LIMITS B-28: integer `/` truncating, DECIMAL as FLOAT64, a CASE
//! typed from its first THEN, constant arithmetic folded in FLOAT64). Each such fix has a
//! [`Policy`]. A policy guards only the shape that its fix adds (P1): everything else, including
//! a guarded expression that DataFusion folds, prunes or simplifies into a base shape, plans as on
//! the base. The guard runs in two phases:
//!
//! 1. [`mark`], at the end of the analyzer (written and coerced plans, before DataFusion folds
//!    constants or extracts common expressions, which can hide a truncating division or a
//!    lifted cast): every candidate of an active policy (a computed sort key, a FULL join
//!    operand, a `round` argument, a window argument or partition key) is traced through the
//!    plan to its source columns. A candidate that the policy cannot verify is wrapped in
//!    `gqe_guard(value)`, an identity function that carries the policy and the reason. It keeps
//!    the value's name, type and nullability, so the optimizer treats the plan as before.
//! 2. [`decide`], on the optimized plan before serialization (`validate::gqe_plan`): a guard that
//!    still sits in (or, after common-expression extraction, below) a surviving candidate of its
//!    policy fails the query with its reason. Every guard is then removed. A computed sort key
//!    that the optimizer reduced to a bare column (`ORDER BY n / 1`) is a base shape; a FULL join
//!    that the optimizer turned into an inner join is a base shape.
//!
//! Policies that fold constants (sort keys, `round`) let DataFusion fold `gqe_guard(literal)`: the
//! value is then computed by DataFusion, as on the base. The others keep a guarded constant
//! unfolded (its evaluation fails on scalar input), so a folded `1000000000000.1 -
//! 1000000000000.0` cannot reach a new window as a literal (Codex F4'a r5).
//!
//! The tracer memoizes every (plan column, analysis) it visits and charges every expression node
//! and plan column to one budget per phase (P2, Codex F9 r4, F13 r2, F4'a r5): a value it cannot
//! trace within the budget is unverified, so only the new shape fails.

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    DFSchema, JoinType, Result, ScalarValue, exec_err, internal_err, plan_err,
};
use datafusion::logical_expr::expr::{ScalarFunction, WindowFunction};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyInfo};
use datafusion::logical_expr::{
    BinaryExpr, ColumnarValue, Expr, ExprSchemable, LogicalPlan, Operator, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

use crate::validate::Pass;

/// A newly supported shape and the values it accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    /// F9: a computed sort key without a truncating integer operation in its lineage.
    SortKey,
    /// F9: a FULL OUTER join condition without a truncating integer operation in its lineage.
    FullJoin,
    /// F13: the argument of `round`, in the verified FLOAT domain ([`FLOAT`]).
    Round,
    /// F4'a: the argument of a partitioned AVG/MIN/MAX window, in [`EXACT`].
    WindowArgument,
    /// F4'a: a partition key of an AVG/MIN/MAX window, in [`EXACT_KEY`].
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

    /// Whether DataFusion may fold a guarded constant of this policy: a constant sort key orders
    /// nothing, and a folded `round` is computed by DataFusion as on the base.
    fn folds_constants(self) -> bool {
        matches!(self, Policy::SortKey | Policy::Round)
    }
}

/// The policies that the planner enforces. The guard framework activates none; each fix that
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

fn any_active() -> bool {
    Policy::ALL.iter().any(|p| active(*p))
}

// ------------------------------------------------------------------------------------------------
// The guard function.

/// The name of the guard function.
pub const GUARD: &str = "gqe_guard";

/// `gqe_guard(value)`: `value`, with the policy that could not verify it and the reason.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Guard {
    policy: Policy,
    reason: String,
    signature: Signature,
}

impl ScalarUDFImpl for Guard {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        GUARD
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types {
            [t] => Ok(t.clone()),
            _ => internal_err!("{GUARD} takes one argument"),
        }
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        match args.arg_fields {
            [field] => Ok(Arc::clone(field)),
            _ => internal_err!("{GUARD} takes one argument"),
        }
    }

    // The value's own name, so that no output column is renamed.
    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        match args {
            [value] => Ok(value.schema_name().to_string()),
            _ => internal_err!("{GUARD} takes one argument"),
        }
    }

    fn display_name(&self, args: &[Expr]) -> Result<String> {
        match args {
            [value] => Ok(format!("{value}")),
            _ => internal_err!("{GUARD} takes one argument"),
        }
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let Some(value) = args.args.into_iter().next() else {
            return internal_err!("{GUARD} takes one argument");
        };
        // DataFusion folds a constant call by evaluating it; failing keeps the guard (and the
        // expression around it) unfolded.
        if matches!(value, ColumnarValue::Scalar(_)) && !self.policy.folds_constants() {
            return exec_err!("{}", self.reason);
        }
        Ok(value)
    }

    fn simplify(&self, args: Vec<Expr>, _info: &dyn SimplifyInfo) -> Result<ExprSimplifyResult> {
        match args.as_slice() {
            [Expr::Literal(..)] if self.policy.folds_constants() => Ok(
                ExprSimplifyResult::Simplified(args.into_iter().next().unwrap()),
            ),
            _ => Ok(ExprSimplifyResult::Original(args)),
        }
    }
}

/// `value` wrapped in a guard of `policy` with `reason`.
fn guarded(policy: Policy, reason: String, value: Expr) -> Expr {
    let guard = Guard {
        policy,
        reason,
        signature: Signature::any(1, Volatility::Immutable),
    };
    Expr::ScalarFunction(ScalarFunction::new_udf(
        Arc::new(ScalarUDF::new_from_impl(guard)),
        vec![value],
    ))
}

/// The guard and its value, if `e` is a guard call.
fn as_guard(e: &Expr) -> Option<(&Guard, &Expr)> {
    match e {
        Expr::ScalarFunction(f) => {
            match (f.func.inner().as_any().downcast_ref::<Guard>(), &f.args[..]) {
                (Some(guard), [value]) => Some((guard, value)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn contains_guard(e: &Expr, policy: Option<Policy>) -> bool {
    e.exists(|e| Ok(as_guard(e).is_some_and(|(g, _)| policy.is_none_or(|p| g.policy == p))))
        .unwrap_or(true)
}

/// Whether `plan` (including subqueries) contains a guard of `policy` (any policy if `None`).
fn plan_has_guard(plan: &LogicalPlan, policy: Option<Policy>) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            found = contains_guard(e, policy);
            Ok(if found {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            })
        })?;
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    found
}

/// Whether `plan` contains a guard.
pub fn has_guards(plan: &LogicalPlan) -> bool {
    plan_has_guard(plan, None)
}

/// `plan` without guards. Names, types and nullability are unchanged.
pub fn strip(plan: LogicalPlan) -> Result<LogicalPlan> {
    if !has_guards(&plan) {
        return Ok(plan);
    }
    plan.transform_up_with_subqueries(|node| {
        let mut has = false;
        node.apply_expressions(|e| {
            has = contains_guard(e, None);
            Ok(if has {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            })
        })?;
        if !has {
            return Ok(Transformed::no(node));
        }
        node.map_expressions(|e| {
            e.transform_up(|e| match as_guard(&e) {
                Some((_, value)) => Ok(Transformed::yes(value.clone())),
                None => Ok(Transformed::no(e)),
            })
        })
    })
    .map(|t| t.data)
}

// ------------------------------------------------------------------------------------------------
// Value domains.

/// The deepest plan or expression that the tracer follows.
const MAX_DEPTH: usize = 256;

/// The most expression nodes and plan columns that one phase visits.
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
    fn cast(self, from: &DataType, to: &DataType, kind: Kind) -> Option<Kind> {
        match (self, kind) {
            (Domain::Float, Kind::Value) => {
                (*to == DataType::Float64 && is_float(from)).then_some(Kind::Value)
            }
            (Domain::Float, Kind::StoredDecimal) => {
                (*to == DataType::Float64 && is_decimal_or_stored(from)).then_some(Kind::Value)
            }
            (_, Kind::Value) => widens_integer(from, to).then_some(Kind::Value),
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

/// Traces values through one plan. Plan columns are memoized per analysis, and every expression
/// node and plan column visited is charged to one budget.
#[derive(Default)]
struct Tracer {
    visits: usize,
    truncation: HashMap<ColumnKey, Result<(), String>>,
    domain: HashMap<(ColumnKey, Domain), Result<Traced, String>>,
    guards: HashMap<(ColumnKey, Policy), Option<String>>,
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
            LogicalPlan::Filter(_)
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

    // -- Truncation: no integer division and no cast of a fractional value to an integer.

    fn truncation_expr(
        &mut self,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Result<(), String> {
        self.visit(depth)?;
        let schema = plan.schema();
        match e {
            Expr::Column(_) => {
                let index = Self::index(plan, e)?;
                return self.truncation_column(plan, index, depth + 1);
            }
            Expr::BinaryExpr(b) if matches!(b.op, Operator::Divide | Operator::IntegerDivide) => {
                match e.get_type(schema) {
                    Ok(t) if is_integer(&t) => return Err(format!("the integer division {e}")),
                    Ok(_) => {}
                    Err(_) => return Err(format!("the untraceable expression {e}")),
                }
            }
            Expr::Cast(cast) => truncating_cast(e, &cast.expr, &cast.data_type, schema)?,
            Expr::TryCast(cast) => truncating_cast(e, &cast.expr, &cast.data_type, schema)?,
            Expr::ScalarSubquery(_)
            | Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::OuterReferenceColumn(..)
            | Expr::Placeholder(_) => return Err(format!("the untraceable expression {e}")),
            _ => {}
        }
        for child in children(e) {
            self.truncation_expr(child, plan, depth + 1)?;
        }
        Ok(())
    }

    fn truncation_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Result<(), String> {
        self.visit(depth)?;
        let key = (plan as *const LogicalPlan, index);
        if let Some(result) = self.truncation.get(&key) {
            return result.clone();
        }
        let result = self.compute_truncation_column(plan, index, depth);
        self.truncation.insert(key, result.clone());
        result
    }

    fn compute_truncation_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Result<(), String> {
        match Self::definition(plan, index)? {
            Definition::Source(_)
            | Definition::Empty
            | Definition::Mark
            | Definition::GroupingId => Ok(()),
            Definition::Columns(columns) => {
                for (input, index) in columns {
                    self.truncation_column(input, index, depth + 1)?;
                }
                Ok(())
            }
            Definition::Exprs(exprs, input) => {
                for e in exprs {
                    self.truncation_expr(e, input, depth + 1)?;
                }
                Ok(())
            }
            Definition::Group(e, input, _)
            | Definition::Aggregate(e, input)
            | Definition::Window(e, input) => self.truncation_expr(e, input, depth + 1),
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
        if let Some((_, inner)) = as_guard(e) {
            return self.domain_expr(d, inner, plan, depth + 1);
        }
        match e {
            Expr::Alias(alias) => self.domain_expr(d, &alias.expr, plan, depth + 1),
            Expr::Column(_) => {
                let index = Self::index(plan, e)?;
                self.domain_column(d, plan, index, depth + 1)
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
                    traced = Some(Traced {
                        kind: t.kind,
                        source: t.source || traced.is_some_and(|k| k.source),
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
                    traced = Some(Traced {
                        kind: t.kind,
                        source: t.source || traced.is_some_and(|k| k.source),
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

    // -- Guards in the lineage of a value of the optimized plan.

    /// The reason of the first guard of `policy` in `e` or in the lineage of its columns.
    fn guard_expr(
        &mut self,
        policy: Policy,
        e: &Expr,
        plan: &LogicalPlan,
        depth: usize,
    ) -> Option<String> {
        if let Err(why) = self.visit(depth) {
            return Some(format!("GQE cannot verify {why}: {e}"));
        }
        if let Some((guard, _)) = as_guard(e) {
            if guard.policy == policy {
                return Some(guard.reason.clone());
            }
        }
        if let Expr::Column(_) = e {
            return match Self::index(plan, e) {
                Ok(index) => self.guard_column(policy, plan, index, depth + 1),
                Err(why) => Some(format!("GQE cannot verify {why}")),
            };
        }
        for child in children(e) {
            if let Some(reason) = self.guard_expr(policy, child, plan, depth + 1) {
                return Some(reason);
            }
        }
        None
    }

    fn guard_column(
        &mut self,
        policy: Policy,
        plan: &LogicalPlan,
        index: usize,
        depth: usize,
    ) -> Option<String> {
        if let Err(why) = self.visit(depth) {
            return Some(format!("GQE cannot verify {why}"));
        }
        let key = ((plan as *const LogicalPlan, index), policy);
        if let Some(result) = self.guards.get(&key) {
            return result.clone();
        }
        let result = match Self::definition(plan, index) {
            Ok(
                Definition::Source(_)
                | Definition::Empty
                | Definition::Mark
                | Definition::GroupingId,
            ) => None,
            Ok(Definition::Columns(columns)) => columns
                .into_iter()
                .find_map(|(input, index)| self.guard_column(policy, input, index, depth + 1)),
            Ok(Definition::Exprs(exprs, input)) => exprs
                .into_iter()
                .find_map(|e| self.guard_expr(policy, e, input, depth + 1)),
            Ok(
                Definition::Group(e, input, _)
                | Definition::Aggregate(e, input)
                | Definition::Window(e, input),
            ) => self.guard_expr(policy, e, input, depth + 1),
            // Fail closed only where a guard of the policy could hide.
            Err(why) if plan_has_guard(plan, Some(policy)) => {
                Some(format!("GQE cannot verify {why}"))
            }
            Err(_) => None,
        };
        self.guards.insert(key, result.clone());
        result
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

/// Types whose cast to an integer GQE truncates and DuckDB rounds.
fn truncating_cast(
    cast: &Expr,
    inner: &Expr,
    to: &DataType,
    schema: &DFSchema,
) -> Result<(), String> {
    match inner.get_type(schema) {
        Ok(from) if (is_float(&from) || is_decimal(&from)) && is_integer(to) => {
            Err(format!("the cast from {from} to {to} {cast}"))
        }
        Ok(_) => Ok(()),
        Err(_) => Err(format!("the untraceable expression {cast}")),
    }
}

// ------------------------------------------------------------------------------------------------
// Phase 1: mark unverified candidates.

/// Where a candidate sits in its plan node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// Sort key `i`.
    SortKey(usize),
    /// Operand `side` (0 left, 1 right) of join equality `i`.
    JoinOn(usize, usize),
    /// Conjunct `i` of a join filter: operand `side` of a comparison, or the whole conjunct (2).
    JoinFilter(usize, usize),
    /// The argument of the `i`-th `round` call of the node (pre-order).
    RoundArgument(usize),
    /// Argument `j` of window expression `i`.
    WindowArgument(usize, usize),
    /// Partition key `j` of window expression `i`.
    WindowKey(usize, usize),
}

/// One unverified candidate.
struct Decision {
    slot: Slot,
    policy: Policy,
    reason: String,
}

/// Wraps every candidate of an active policy in `plan` (including subqueries) that the check of
/// `pass` cannot verify in a guard ([`decide`] rejects it if it survives optimization). Output
/// names are kept.
pub fn mark(plan: LogicalPlan, pass: Pass) -> Result<LogicalPlan> {
    if pass == Pass::Optimized || !any_active() {
        return Ok(plan);
    }
    // Decide on the unchanged plan (stable node addresses for the memoized tracer), then rewrite
    // the nodes in the same pre-order.
    let mut tracer = Tracer::default();
    let mut decisions: Vec<Vec<Decision>> = vec![];
    plan.apply_with_subqueries(|node| {
        decisions.push(node_decisions(node, pass, &mut tracer)?);
        Ok(TreeNodeRecursion::Continue)
    })?;
    if decisions.iter().all(Vec::is_empty) {
        return Ok(plan);
    }
    let count = decisions.len();
    let mut decisions = decisions.into_iter();
    let mut visited = 0;
    let marked = plan
        .transform_down_with_subqueries(|node| {
            visited += 1;
            match decisions.next() {
                Some(d) if d.is_empty() => Ok(Transformed::no(node)),
                Some(d) => apply_decisions(node, d),
                None => internal_err!("the guard visited more plan nodes than it checked"),
            }
        })?
        .data;
    if visited != count {
        return internal_err!("the guard checked {count} plan nodes but rewrote {visited}");
    }
    Ok(marked)
}

fn node_decisions(node: &LogicalPlan, pass: Pass, tracer: &mut Tracer) -> Result<Vec<Decision>> {
    let mut out = vec![];
    // `round` (F13): the written plan shows the argument's own type (DuckDB rounds integers and
    // DECIMALs in their type, REAL in REAL), the coerced plan every implicit cast.
    if active(Policy::Round) {
        let plan = expression_plan(node);
        let mut k = 0;
        node.apply_expressions(|e| {
            e.apply(|e| {
                if let Expr::ScalarFunction(f) = e
                    && f.name() == "round"
                {
                    if let Some(reason) = unverified_round(&f.args, plan, pass, tracer) {
                        out.push(Decision {
                            slot: Slot::RoundArgument(k),
                            policy: Policy::Round,
                            reason,
                        });
                    }
                    k += 1;
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
    }
    if pass != Pass::Coerced {
        return Ok(out);
    }
    match node {
        LogicalPlan::Sort(sort) if active(Policy::SortKey) => {
            for (i, key) in sort.expr.iter().enumerate() {
                if matches!(strip_alias(&key.expr), Expr::Column(_))
                    || contains_guard(&key.expr, None)
                {
                    continue;
                }
                if let Err(why) = tracer.truncation_expr(&key.expr, &sort.input, 0) {
                    out.push(Decision {
                        slot: Slot::SortKey(i),
                        policy: Policy::SortKey,
                        reason: truncation_reason("a computed sort key", &why, &key.expr),
                    });
                }
            }
        }
        LogicalPlan::Join(join) if join.join_type == JoinType::Full && active(Policy::FullJoin) => {
            for (i, (left, right)) in join.on.iter().enumerate() {
                for (side, operand, input) in [(0, left, &join.left), (1, right, &join.right)] {
                    if let Err(why) = tracer.truncation_expr(operand, input, 0) {
                        out.push(Decision {
                            slot: Slot::JoinOn(i, side),
                            policy: Policy::FullJoin,
                            reason: truncation_reason("a FULL OUTER join condition", &why, operand),
                        });
                    }
                }
            }
            if let Some(filter) = &join.filter {
                for (i, conjunct) in conjuncts(filter).into_iter().enumerate() {
                    let operands: Vec<(usize, &Expr)> = match conjunct {
                        Expr::BinaryExpr(b) if is_comparison(&b.op) => {
                            vec![(0, &b.left), (1, &b.right)]
                        }
                        e => vec![(2, e)],
                    };
                    for (side, operand) in operands {
                        if let Err(why) = tracer.truncation_expr(operand, node, 0) {
                            out.push(Decision {
                                slot: Slot::JoinFilter(i, side),
                                policy: Policy::FullJoin,
                                reason: truncation_reason(
                                    "a FULL OUTER join condition",
                                    &why,
                                    operand,
                                ),
                            });
                        }
                    }
                }
            }
        }
        LogicalPlan::Window(window) => {
            for (i, expr) in window.window_expr.iter().enumerate() {
                let Expr::WindowFunction(function) = strip_alias(expr) else {
                    continue;
                };
                if !is_new_window(function) {
                    continue;
                }
                let name = function.fun.name().to_string();
                if active(Policy::WindowKey) {
                    for (j, key) in function.params.partition_by.iter().enumerate() {
                        if let Err(why) = tracer
                            .domain_expr(Domain::ExactKey, key, &window.input, 0)
                            .and_then(|t| accept(Domain::ExactKey, t, key))
                        {
                            out.push(Decision {
                                slot: Slot::WindowKey(i, j),
                                policy: Policy::WindowKey,
                                reason: format!(
                                    "GQE does not support a window partition key outside bare source \
                                     columns and their +, -, *: {key} contains {why}"
                                ),
                            });
                        }
                    }
                }
                if active(Policy::WindowArgument) {
                    for (j, argument) in function.params.args.iter().enumerate() {
                        if let Some(why) = unverified_window_argument(
                            argument,
                            &window.input,
                            name == "avg",
                            tracer,
                        ) {
                            out.push(Decision {
                                slot: Slot::WindowArgument(i, j),
                                policy: Policy::WindowArgument,
                                reason: format!(
                                    "GQE does not support {name} as a window function over a value \
                                     outside bare source columns and their +, -, *: {argument} \
                                     contains {why}"
                                ),
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(out)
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
        Kind::StoredDecimal => Err(format!("the DECIMAL value {value}, not cast to DOUBLE")),
    }
}

fn truncation_reason(context: &str, why: &str, value: &Expr) -> String {
    format!(
        "GQE does not support {context} over {why}: GQE truncates integer divisions and casts to \
         integers, DuckDB divides integers as DOUBLE and rounds such casts: {value}"
    )
}

fn is_comparison(op: &Operator) -> bool {
    use Operator::*;
    matches!(
        op,
        Eq | NotEq | Lt | LtEq | Gt | GtEq | IsDistinctFrom | IsNotDistinctFrom
    )
}

/// The conjuncts of `e` (through AND), left to right.
fn conjuncts(e: &Expr) -> Vec<&Expr> {
    match e {
        Expr::BinaryExpr(b) if b.op == Operator::And => {
            let mut out = conjuncts(&b.left);
            out.extend(conjuncts(&b.right));
            out
        }
        e => vec![e],
    }
}

/// Rewrites the conjuncts of `e` (through AND) left to right with `f(index, conjunct)`.
fn map_conjuncts(e: Expr, next: &mut usize, f: &mut dyn FnMut(usize, Expr) -> Expr) -> Expr {
    match e {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::And,
            right,
        }) => {
            let left = map_conjuncts(*left, next, f);
            let right = map_conjuncts(*right, next, f);
            Expr::BinaryExpr(BinaryExpr::new(
                Box::new(left),
                Operator::And,
                Box::new(right),
            ))
        }
        e => {
            let i = *next;
            *next += 1;
            f(i, e)
        }
    }
}

/// Why GQE may round `args` differently from DuckDB, or `None` if the check of `pass` verifies it.
fn unverified_round(
    args: &[Expr],
    plan: &LogicalPlan,
    pass: Pass,
    tracer: &mut Tracer,
) -> Option<String> {
    let argument = args.first()?;
    if contains_guard(argument, Some(Policy::Round)) {
        return None;
    }
    if args
        .get(1)
        .is_some_and(|places| integer_literal(places).is_none())
    {
        return Some(format!(
            "GQE supports round only with literal integer places: {argument}"
        ));
    }
    let not_double = |from: &DataType| {
        format!(
            "GQE supports round only of DOUBLE values, not of {from}: DuckDB rounds integers and \
             DECIMALs in their own type and REAL in REAL, GQE rounds a FLOAT64: {argument}"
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
                        "GQE cannot verify the argument of round: {argument}"
                    ));
                }
            }
            let result = tracer
                .domain_expr(Domain::Float, argument, plan, 0)
                .and_then(|t| accept(Domain::Float, t, argument));
            result.err().map(|why| {
                format!(
                    "GQE supports round only of DOUBLE values computed from DOUBLE source columns \
                     with +, -, * and /, or from stored DECIMAL columns of at most 15 digits \
                     through SUM, MIN, MAX and a cast to DOUBLE; {argument} contains {why}"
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

fn apply_decisions(
    node: LogicalPlan,
    decisions: Vec<Decision>,
) -> Result<Transformed<LogicalPlan>> {
    let find = |slot: Slot| decisions.iter().find(|d| d.slot == slot);
    let wrap = |d: &Decision, e: Expr| guarded(d.policy, d.reason.clone(), e);
    // `round` arguments in any node.
    let has_round = decisions
        .iter()
        .any(|d| matches!(d.slot, Slot::RoundArgument(_)));
    let node = if has_round {
        let names = NamePreserver::new(&node);
        let mut k = 0;
        node.map_expressions(|expr| {
            let name = names.save(&expr);
            expr.transform_down(|e| match e {
                Expr::ScalarFunction(mut f) if f.name() == "round" => {
                    let slot = Slot::RoundArgument(k);
                    k += 1;
                    match find(slot) {
                        Some(d) if !f.args.is_empty() => {
                            let argument = f.args.remove(0);
                            f.args.insert(0, wrap(d, argument));
                            Ok(Transformed::yes(Expr::ScalarFunction(f)))
                        }
                        _ => Ok(Transformed::no(Expr::ScalarFunction(f))),
                    }
                }
                e => Ok(Transformed::no(e)),
            })
            .map(|t| t.update_data(|e| name.restore(e)))
        })?
        .data
    } else {
        node
    };
    let node = match node {
        LogicalPlan::Sort(mut sort) => {
            for (i, key) in sort.expr.iter_mut().enumerate() {
                if let Some(d) = find(Slot::SortKey(i)) {
                    let expr =
                        std::mem::replace(&mut key.expr, Expr::Literal(ScalarValue::Null, None));
                    key.expr = wrap(d, expr);
                }
            }
            LogicalPlan::Sort(sort)
        }
        LogicalPlan::Join(mut join) => {
            for (i, (left, right)) in join.on.iter_mut().enumerate() {
                for (side, operand) in [(0, left), (1, right)] {
                    if let Some(d) = find(Slot::JoinOn(i, side)) {
                        let expr =
                            std::mem::replace(operand, Expr::Literal(ScalarValue::Null, None));
                        *operand = wrap(d, expr);
                    }
                }
            }
            if let Some(filter) = join.filter.take() {
                let mut next = 0;
                join.filter =
                    Some(map_conjuncts(
                        filter,
                        &mut next,
                        &mut |i, conjunct| match conjunct {
                            Expr::BinaryExpr(BinaryExpr { left, op, right })
                                if is_comparison(&op) =>
                            {
                                let left = match find(Slot::JoinFilter(i, 0)) {
                                    Some(d) => wrap(d, *left),
                                    None => *left,
                                };
                                let right = match find(Slot::JoinFilter(i, 1)) {
                                    Some(d) => wrap(d, *right),
                                    None => *right,
                                };
                                Expr::BinaryExpr(BinaryExpr::new(
                                    Box::new(left),
                                    op,
                                    Box::new(right),
                                ))
                            }
                            e => match find(Slot::JoinFilter(i, 2)) {
                                Some(d) => wrap(d, e),
                                None => e,
                            },
                        },
                    ));
            }
            LogicalPlan::Join(join)
        }
        LogicalPlan::Window(mut window) => {
            for (i, expr) in window.window_expr.iter_mut().enumerate() {
                let taken = std::mem::replace(expr, Expr::Literal(ScalarValue::Null, None));
                *expr = taken
                    .transform_down(|e| match e {
                        Expr::WindowFunction(mut function) => {
                            let WindowFunction { params, .. } = function.as_mut();
                            for (j, argument) in params.args.iter_mut().enumerate() {
                                if let Some(d) = find(Slot::WindowArgument(i, j)) {
                                    let value = std::mem::replace(
                                        argument,
                                        Expr::Literal(ScalarValue::Null, None),
                                    );
                                    *argument = wrap(d, value);
                                }
                            }
                            for (j, key) in params.partition_by.iter_mut().enumerate() {
                                if let Some(d) = find(Slot::WindowKey(i, j)) {
                                    let value = std::mem::replace(
                                        key,
                                        Expr::Literal(ScalarValue::Null, None),
                                    );
                                    *key = wrap(d, value);
                                }
                            }
                            Ok(Transformed::new(
                                Expr::WindowFunction(function),
                                true,
                                TreeNodeRecursion::Jump,
                            ))
                        }
                        e => Ok(Transformed::no(e)),
                    })?
                    .data;
            }
            LogicalPlan::Window(window)
        }
        node => node,
    };
    Ok(Transformed::yes(node))
}

// ------------------------------------------------------------------------------------------------
// Phase 2: decide on the optimized plan.

/// Fails if a guard sits in or below a candidate of its policy that survived optimization in a
/// newly supported shape, and returns `plan` without guards otherwise.
pub fn decide(plan: LogicalPlan) -> Result<LogicalPlan> {
    if !has_guards(&plan) {
        return Ok(plan);
    }
    let mut tracer = Tracer::default();
    let mut failure: Option<String> = None;
    plan.apply_with_subqueries(|node| {
        failure = decide_node(node, &mut tracer)?;
        Ok(if failure.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    if let Some(reason) = failure {
        return plan_err!("{reason}");
    }
    strip(plan)
}

fn decide_node(node: &LogicalPlan, tracer: &mut Tracer) -> Result<Option<String>> {
    if active(Policy::Round) {
        let plan = expression_plan(node);
        let mut failure = None;
        node.apply_expressions(|e| {
            e.apply(|e| {
                if let Expr::ScalarFunction(f) = e
                    && f.name() == "round"
                    && let Some(argument) = f.args.first()
                {
                    failure = tracer.guard_expr(Policy::Round, argument, plan, 0);
                }
                Ok(if failure.is_some() {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })
        })?;
        if failure.is_some() {
            return Ok(failure);
        }
    }
    Ok(match node {
        LogicalPlan::Sort(sort) if active(Policy::SortKey) => sort.expr.iter().find_map(|key| {
            // A bare column (also a guarded one that the optimizer reduced to it) is a base shape.
            let k = strip_alias(&key.expr);
            let bare = match as_guard(k) {
                Some((_, value)) => matches!(strip_alias(value), Expr::Column(_)),
                None => matches!(k, Expr::Column(_)),
            };
            if bare {
                None
            } else {
                tracer.guard_expr(Policy::SortKey, k, &sort.input, 0)
            }
        }),
        LogicalPlan::Join(join) if join.join_type == JoinType::Full && active(Policy::FullJoin) => {
            let mut operands: Vec<(&Expr, &LogicalPlan)> = vec![];
            for (left, right) in &join.on {
                operands.push((left, &join.left));
                operands.push((right, &join.right));
            }
            if let Some(filter) = &join.filter {
                operands.push((filter, node));
            }
            operands
                .into_iter()
                .find_map(|(e, plan)| full_join_operand(e, plan, tracer))
        }
        LogicalPlan::Window(window) => window.window_expr.iter().find_map(|expr| {
            let Expr::WindowFunction(function) = strip_alias(expr) else {
                return None;
            };
            if !is_new_window(function) {
                return None;
            }
            let arguments = function
                .params
                .args
                .iter()
                .map(|a| (a, Policy::WindowArgument));
            let keys = function
                .params
                .partition_by
                .iter()
                .map(|k| (k, Policy::WindowKey));
            arguments
                .chain(keys)
                .filter(|(_, policy)| active(*policy))
                .find_map(|(e, policy)| tracer.guard_expr(policy, e, &window.input, 0))
        }),
        _ => None,
    })
}

/// A FULL join condition operand: a guard that the optimizer reduced to a bare column is
/// resolved if that column has no truncating operation in the optimized plan (`a.n / 1` became
/// `a.n`); any other guard of the policy fails.
fn full_join_operand(e: &Expr, plan: &LogicalPlan, tracer: &mut Tracer) -> Option<String> {
    let mut failure = None;
    let _ = e.apply(|e| {
        if let Some((guard, value)) = as_guard(e)
            && guard.policy == Policy::FullJoin
        {
            let value = strip_alias(value);
            let resolved = matches!(value, Expr::Column(_))
                && tracer.truncation_expr(value, plan, 0).is_ok()
                && tracer
                    .guard_expr(Policy::FullJoin, value, plan, 0)
                    .is_none();
            if !resolved {
                failure = Some(guard.reason.clone());
                return Ok(TreeNodeRecursion::Stop);
            }
            return Ok(TreeNodeRecursion::Jump);
        }
        if let Expr::Column(_) = e {
            failure = tracer.guard_expr(Policy::FullJoin, e, plan, 0);
            if failure.is_some() {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    failure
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
