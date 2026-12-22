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

//! Scalar subqueries that DataFusion 52.5 cannot plan for GQE (F18, design
//! `F18-BUNDLE-B.md` v2; Prod-DS query_29, query_72, query_96).
//!
//! - [`ScalarSubqueriesToJoins`] replaces DataFusion's `scalar_subquery_to_join`. A Filter or
//!   Projection with two or more scalar subqueries, all admitted, goes through the copy in
//!   [`crate::subquery_join`], whose count-bug CASE columns are qualified. DataFusion's rule
//!   fails there with "Ambiguous reference to unqualified field __always_true". Every other node
//!   goes through DataFusion's rule itself, so its plans and errors stay the same.
//! - [`HoistAggregateSubqueries`] moves an admitted uncorrelated scalar subquery out of an
//!   aggregate argument (`max(cast((select max(d_date) ...) as timestamp))`) into a projection
//!   below the aggregate, which the rule above turns into a join. The value is the same for every
//!   row, so the aggregate is the same, also over an empty input. Otherwise the Substrait
//!   producer fails ("Cannot convert <subquery> to Substrait").
//! - [`RemoveUnusedOneRowJoins`] removes a keyless join whose right input has one row and no
//!   column: projection pruning leaves one where a rewrite duplicated a hoisted join into a branch
//!   that does not use it (query_72's DISTINCT expansion), and GQE cannot read its one-row
//!   `VALUES` input (Codex F18 r1 #2).
//! - [`OneRowSubqueryLimits`] (F42a, analyzer) removes a LIMIT at the root of a scalar subquery
//!   whose input has at most one row (query_7's correlated `limit 100`).
//! - [`CheckedOneRowSubqueries`] (F48 piece 3, analyzer; KNOWN-GQE-LIMITS B-22) gives an
//!   uncorrelated scalar subquery of a non-floating scalar type that is not at most one row by
//!   construction (query_19's
//!   `(SELECT d_week_seq FROM date_dim WHERE d_date = '2002-04-24')`) DuckDB's cardinality check:
//!   `CASE WHEN gqe_decimal_range(n, 2) < 2 THEN m END` over `Aggregate([], [MIN(x) AS m,
//!   COUNT(*) AS n])` of its plan. No row gives NULL (MIN of nothing), one row its value x (NULL
//!   included), more rows fail the query in `gqe_decimal_range` (|n| >= 2; GQE's `decimal_range`,
//!   F22a), where DuckDB 1.5.6 fails with "More than one row returned by a subquery used as an
//!   expression". MIN of one value is that value for every type. The result has exactly one row,
//!   so DataFusion's decorrelation (a join on the one row) is exact, and the F18 hoist admits it
//!   as a nested subquery ([`checked_one_row`]).
//!
//! A subquery is admitted (Codex F18 design review #5-#8) if:
//! - its root, under aliases and projections of plain output columns, is an aggregate without
//!   grouping keys, so it has exactly one row per correlation (no HAVING above it);
//! - its plan has no LIMIT (also none pushed into a sort or scan), no further scalar subquery
//!   (also none already joined in as `__scalar_sq_N`) other than an uncorrelated checked one-row
//!   subquery ([`checked_one_row`], F48), and no volatile expression;
//! - every outer reference is one side of a conjunct `inner column = outer column` of a filter of
//!   its own plan, both of the same type (no cast), and that plan has no window and no second
//!   aggregate;
//! - for the hoist, it has no outer reference.

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, ScalarValue};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, Expr, ExprSchemable, JoinType, LogicalPlan, LogicalPlanBuilder,
    Operator, Subquery, col,
};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::scalar_subquery_to_join::ScalarSubqueryToJoin;
use datafusion::optimizer::{AnalyzerRule, OptimizerConfig, OptimizerRule};

/// The name of DataFusion's rule, which [`ScalarSubqueriesToJoins`] replaces.
pub const SCALAR_SUBQUERY_TO_JOIN: &str = "scalar_subquery_to_join";

/// Whether `plan` has exactly one row per correlation: an aggregate without grouping keys under
/// aliases and projections of its plain output columns (Codex F18 r1 #5: a derived value such as
/// `count(*) * 0` would lose its empty-input value).
fn one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(p) => {
            p.expr.iter().all(|e| match e {
                Expr::Alias(a) => matches!(a.expr.as_ref(), Expr::Column(_)),
                e => matches!(e, Expr::Column(_)),
            }) && one_row(&p.input)
        }
        LogicalPlan::SubqueryAlias(s) => one_row(&s.input),
        LogicalPlan::Aggregate(a) => a.group_expr.is_empty(),
        _ => false,
    }
}

/// Whether `e` is `inner = outer` of two columns of the same type, `inner` a column of `schema`.
fn plain_correlation(e: &Expr, schema: &DFSchema) -> bool {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = e
    else {
        return false;
    };
    let pair = match (left.as_ref(), right.as_ref()) {
        (inner @ Expr::Column(_), Expr::OuterReferenceColumn(field, _))
        | (Expr::OuterReferenceColumn(field, _), inner @ Expr::Column(_)) => Some((inner, field)),
        _ => None,
    };
    pair.is_some_and(|(inner, field)| {
        inner
            .get_type(schema)
            .is_ok_and(|t| &t == field.data_type())
    })
}

/// Whether `subquery` is admitted (module documentation); `correlated` allows outer references.
fn admitted(subquery: &Subquery, correlated: bool) -> bool {
    let plan = subquery.subquery.as_ref();
    if !one_row(plan) {
        return false;
    }
    // Every node, nested subqueries included: no LIMIT, no scalar subquery, nothing volatile;
    // count the outer references.
    let mut ok = true;
    let mut outer = 0usize;
    let _ = plan.apply_with_subqueries(|node| {
        // A scalar subquery that the optimizer already joined in (it rewrites subqueries
        // first) is a further scalar subquery too.
        // A LIMIT pushed into a sort or scan is a LIMIT too (Codex F18 r1 #6, as distinct.rs).
        match node {
            LogicalPlan::Limit(_) => ok = false,
            LogicalPlan::Sort(sort) if sort.fetch.is_some() => ok = false,
            LogicalPlan::TableScan(scan) if scan.fetch.is_some() => ok = false,
            LogicalPlan::SubqueryAlias(a)
                if a.alias.table().starts_with("__scalar_sq") && !checked_one_row(&a.input) =>
            {
                ok = false
            }
            _ => {}
        }
        let _ = node.apply_expressions(|e| {
            e.apply(|x| {
                match x {
                    Expr::ScalarSubquery(s)
                        if !(s.outer_ref_columns.is_empty() && checked_one_row(&s.subquery)) =>
                    {
                        ok = false
                    }
                    Expr::OuterReferenceColumn(..) => outer += 1,
                    x if x.is_volatile_node() => ok = false,
                    _ => {}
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
    if !ok {
        return false;
    }
    if outer == 0 {
        return true;
    }
    if !correlated {
        return false;
    }
    // The subquery's own plan (not nested subqueries): each outer reference in a plain
    // correlation conjunct of a filter; no window and no second aggregate, across which the
    // pulled-up correlation would change partitions or lose an empty-input row (Codex F18 r1 #3,
    // #4).
    let mut plain = 0usize;
    let mut aggregates = 0usize;
    let mut window = false;
    let _ = plan.apply(|node| {
        match node {
            LogicalPlan::Filter(f) => {
                plain += split_conjunction(&f.predicate)
                    .into_iter()
                    .filter(|c| plain_correlation(c, f.input.schema()))
                    .count()
            }
            LogicalPlan::Aggregate(_) => aggregates += 1,
            LogicalPlan::Window(_) => window = true,
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    });
    plain == outer && aggregates == 1 && !window
}

/// The scalar subqueries of `expr` that DataFusion's rule extracts (not those inside them).
fn scalar_subqueries(expr: &Expr) -> Vec<&Subquery> {
    let mut found = vec![];
    let _ = expr.apply(|e| {
        Ok(match e {
            Expr::ScalarSubquery(s) => {
                found.push(s);
                TreeNodeRecursion::Jump
            }
            _ => TreeNodeRecursion::Continue,
        })
    });
    found
}

/// DataFusion's `scalar_subquery_to_join`, with GQE's copy for two or more admitted subqueries.
#[derive(Debug, Default)]
pub struct ScalarSubqueriesToJoins {
    datafusion: ScalarSubqueryToJoin,
    gqe: crate::subquery_join::ScalarSubqueryToJoin,
}

impl ScalarSubqueriesToJoins {
    pub fn new() -> Self {
        Self::default()
    }
}

impl OptimizerRule for ScalarSubqueriesToJoins {
    fn name(&self) -> &str {
        SCALAR_SUBQUERY_TO_JOIN
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        self.datafusion.apply_order()
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let subqueries: Vec<&Subquery> = match &plan {
            LogicalPlan::Filter(f) => scalar_subqueries(&f.predicate),
            LogicalPlan::Projection(p) => p.expr.iter().flat_map(scalar_subqueries).collect(),
            _ => vec![],
        };
        if subqueries.len() >= 2 && subqueries.iter().all(|s| admitted(s, true)) {
            self.gqe.rewrite(plan, config)
        } else {
            self.datafusion.rewrite(plan, config)
        }
    }
}

/// Moves admitted uncorrelated scalar subqueries out of aggregate arguments (module
/// documentation).
#[derive(Debug, Default)]
pub struct HoistAggregateSubqueries;

impl HoistAggregateSubqueries {
    pub fn new() -> Self {
        Self
    }
}

impl OptimizerRule for HoistAggregateSubqueries {
    fn name(&self) -> &str {
        "gqe_hoist_aggregate_subqueries"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(a) = plan else {
            return Ok(Transformed::no(plan));
        };
        let subqueries: Vec<&Subquery> = a.aggr_expr.iter().flat_map(scalar_subqueries).collect();
        if subqueries.is_empty() || !subqueries.iter().all(|s| admitted(s, false)) {
            return Ok(Transformed::no(LogicalPlan::Aggregate(a)));
        }
        let mut hoisted: Vec<Expr> = vec![];
        let mut aggr_expr = vec![];
        for e in &a.aggr_expr {
            let name = e.schema_name().to_string();
            let t = e.clone().transform_down(|x| match x {
                Expr::ScalarSubquery(s) => {
                    let alias = config.alias_generator().next("__gqe_sq_arg");
                    hoisted.push(Expr::ScalarSubquery(s).alias(alias.clone()));
                    Ok(Transformed::new(col(alias), true, TreeNodeRecursion::Jump))
                }
                x => Ok(Transformed::no(x)),
            })?;
            // The aggregate keeps its output names.
            aggr_expr.push(match t.transformed {
                true => t.data.alias(name),
                false => t.data,
            });
        }
        let mut columns: Vec<Expr> = a
            .input
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect();
        columns.extend(hoisted);
        let input = LogicalPlanBuilder::from(a.input.as_ref().clone())
            .project(columns)?
            .build()?;
        Ok(Transformed::yes(LogicalPlan::Aggregate(
            Aggregate::try_new(Arc::new(input), a.group_expr.clone(), aggr_expr)?,
        )))
    }
}

/// Whether `plan` produces exactly one row whatever its input: a one-row empty relation or an
/// aggregate without grouping keys, under projections and aliases.
fn exactly_one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::EmptyRelation(e) => e.produce_one_row,
        LogicalPlan::Projection(p) => exactly_one_row(&p.input),
        LogicalPlan::SubqueryAlias(s) => exactly_one_row(&s.input),
        LogicalPlan::Aggregate(a) => a.group_expr.is_empty(),
        _ => false,
    }
}

/// Removes `left JOIN right ON true` (inner or left) where `right` has exactly one row and no
/// column: every left row then joins exactly once and keeps its columns, so the join is `left`.
#[derive(Debug, Default)]
pub struct RemoveUnusedOneRowJoins;

impl RemoveUnusedOneRowJoins {
    pub fn new() -> Self {
        Self
    }
}

impl OptimizerRule for RemoveUnusedOneRowJoins {
    fn name(&self) -> &str {
        "gqe_remove_unused_one_row_joins"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        match plan {
            LogicalPlan::Join(j)
                if matches!(j.join_type, JoinType::Inner | JoinType::Left)
                    && j.on.is_empty()
                    && j.filter.is_none()
                    && j.right.schema().fields().is_empty()
                    && exactly_one_row(&j.right)
                    && j.schema.fields().len() == j.left.schema().fields().len() =>
            {
                Ok(Transformed::yes(j.left.as_ref().clone()))
            }
            plan => Ok(Transformed::no(plan)),
        }
    }
}

/// F42a (design `F42-DOUBLE-DECIMAL.md`): removes a `LIMIT` that is the root of a scalar
/// subquery and returns the subquery's only row, Prod-DS query_7's correlated
/// `(select 1.3 * avg(...) ... limit 100)`. DataFusion 52.5 refuses that correlated form
/// ("Correlated scalar subquery must be aggregated to return at most one row"), and gqe-cli's
/// comparison-coercion check expects the projection at the subquery's root.
///
/// The LIMIT is removed only if it is the subquery's root (no alias above it), its OFFSET is
/// absent or the integer literal 0, its fetch is absent or an integer literal of at least 1 (a
/// NULL OFFSET or LIMIT keeps it), and its input has at most one row by construction
/// ([`at_most_one_row`]). On at most one row such a LIMIT returns its input, for every evaluation
/// of a correlated subquery too (DuckDB evaluates the LIMIT per outer row). Every other LIMIT
/// stays, with its plan and error.
///
/// It is an analyzer rule right after the written-plan check, so type coercion, the coerced-plan
/// check and DataFusion's subquery invariants see the subquery without the LIMIT.
#[derive(Debug, Default)]
pub struct OneRowSubqueryLimits;

impl AnalyzerRule for OneRowSubqueryLimits {
    fn name(&self) -> &str {
        "gqe_one_row_subquery_limits"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        Ok(plan
            .transform_up_with_subqueries(|node| {
                node.map_expressions(|expr| {
                    expr.transform_up(|e| match e {
                        Expr::ScalarSubquery(s) => Ok(match without_one_row_limit(&s.subquery) {
                            Some(input) => Transformed::yes(Expr::ScalarSubquery(Subquery {
                                subquery: input,
                                ..s
                            })),
                            None => Transformed::no(Expr::ScalarSubquery(s)),
                        }),
                        e => Ok(Transformed::no(e)),
                    })
                })
            })?
            .data)
    }
}

/// The input of `plan` if `plan` is a LIMIT that [`OneRowSubqueryLimits`] removes.
fn without_one_row_limit(plan: &LogicalPlan) -> Option<Arc<LogicalPlan>> {
    let LogicalPlan::Limit(limit) = plan else {
        return None;
    };
    // Only written integer literals: a NULL OFFSET or LIMIT (which DataFusion reads as 0 or as
    // no limit) keeps the LIMIT, conservatively (F42 review r1).
    let skip_zero = match limit.skip.as_deref() {
        None => true,
        Some(Expr::Literal(ScalarValue::Int64(Some(0)), _)) => true,
        Some(_) => false,
    };
    let fetch_some = match limit.fetch.as_deref() {
        None => true,
        Some(Expr::Literal(ScalarValue::Int64(Some(n)), _)) => *n >= 1,
        Some(_) => false,
    };
    (skip_zero && fetch_some && at_most_one_row(&limit.input)).then(|| Arc::clone(&limit.input))
}

/// Whether `plan` has at most one row by construction: an aggregate without grouping keys, with
/// an optional filter (HAVING) directly above it, under aliases and projections (one row in, one
/// row out).
fn at_most_one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(p) => at_most_one_row(&p.input),
        LogicalPlan::SubqueryAlias(a) => at_most_one_row(&a.input),
        LogicalPlan::Filter(f) => {
            matches!(f.input.as_ref(), LogicalPlan::Aggregate(a) if a.group_expr.is_empty())
        }
        LogicalPlan::Aggregate(a) => a.group_expr.is_empty(),
        _ => false,
    }
}

/// The name of the MIN of a checked one-row subquery.
const ONE_ROW_VALUE: &str = "__gqe_one_row_value";
/// The name of the COUNT(*) of a checked one-row subquery.
const ONE_ROW_COUNT: &str = "__gqe_one_row_count";

/// F48 piece 3 (module documentation): uncorrelated scalar subqueries with DuckDB's cardinality
/// check. An analyzer rule after type coercion, before the coerced-plan check.
#[derive(Debug, Default)]
pub struct CheckedOneRowSubqueries;

impl AnalyzerRule for CheckedOneRowSubqueries {
    fn name(&self) -> &str {
        "gqe_checked_one_row_subqueries"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        Ok(plan
            .transform_up_with_subqueries(|node| {
                node.map_expressions(|expr| {
                    expr.transform_up(|e| match e {
                        Expr::ScalarSubquery(s) => match checked(&s)? {
                            Some(plan) => Ok(Transformed::yes(Expr::ScalarSubquery(Subquery {
                                subquery: Arc::new(plan),
                                ..s
                            }))),
                            None => Ok(Transformed::no(Expr::ScalarSubquery(s))),
                        },
                        e => Ok(Transformed::no(e)),
                    })
                })
            })?
            .data)
    }
}

/// Whether `plan` (a subquery's plan, nested subqueries included) reads an outer column.
fn correlated(plan: &LogicalPlan) -> bool {
    let mut outer = false;
    let _ = plan.apply_with_subqueries(|node| {
        let _ = node.apply_expressions(|e| {
            e.apply(|x| {
                if matches!(x, Expr::OuterReferenceColumn(..)) {
                    outer = true;
                }
                Ok(TreeNodeRecursion::Continue)
            })
        });
        Ok(TreeNodeRecursion::Continue)
    });
    outer
}

/// The checked one-row plan of an uncorrelated scalar subquery that is not at most one row by
/// construction, or None (correlated, already at most one row or checked, or not one column).
fn checked(subquery: &Subquery) -> Result<Option<LogicalPlan>> {
    let plan = subquery.subquery.as_ref();
    if !subquery.outer_ref_columns.is_empty()
        || correlated(plan)
        || at_most_one_row(plan)
        || exactly_one_row(plan)
        || limited_to_one_row(plan)
        || checked_one_row(plan)
        || plan.schema().fields().len() != 1
        || !checked_type(plan.schema().field(0).data_type())
    {
        return Ok(None);
    }
    use datafusion::functions_aggregate::expr_fn::{count, min};
    let (qualifier, field) = plan.schema().qualified_field(0);
    let x = Expr::Column(datafusion::common::Column::new(qualifier.cloned(), field.name()));
    let aggregate = LogicalPlanBuilder::from(plan.clone())
        .aggregate(
            Vec::<Expr>::new(),
            vec![
                min(x).alias(ONE_ROW_VALUE),
                count(Expr::Literal(ScalarValue::Int64(Some(1)), None)).alias(ONE_ROW_COUNT),
            ],
        )?
        .build()?;
    let n = crate::decimal::call(
        crate::rank::RANGE,
        vec![col(ONE_ROW_COUNT), Expr::Literal(ScalarValue::Int64(Some(2)), None)],
    );
    let value = datafusion::logical_expr::when(
        n.lt(Expr::Literal(ScalarValue::Int64(Some(2)), None)),
        col(ONE_ROW_VALUE),
    )
    .end()?
    .alias_qualified(qualifier.cloned(), field.name());
    Ok(Some(LogicalPlanBuilder::from(aggregate).project(vec![value])?.build()?))
}

/// The types whose MIN GQE computes as one of the values: integers, DECIMAL, DATE, TIMESTAMP and
/// strings. Others keep their plans and refusals: FLOAT32/64 (review B7: MIN over NaN), a
/// geometry's BLOB (Spatial q02).
fn checked_type(t: &datafusion::arrow::datatypes::DataType) -> bool {
    use datafusion::arrow::datatypes::DataType;
    t.is_integer()
        || matches!(
            t,
            DataType::Decimal128(..)
                | DataType::Date32
                | DataType::Timestamp(..)
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
        )
}

/// Whether `plan`, under aliases and projections, is a LIMIT of at most one row without OFFSET
/// (Spatial q02's `LIMIT 1`): at most one row by construction, which keeps its plan.
fn limited_to_one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(p) => limited_to_one_row(&p.input),
        LogicalPlan::SubqueryAlias(a) => limited_to_one_row(&a.input),
        LogicalPlan::Limit(limit) => {
            let skip_zero = match limit.skip.as_deref() {
                None => true,
                Some(Expr::Literal(ScalarValue::Int64(Some(0)), _)) => true,
                Some(_) => false,
            };
            let fetch_one = matches!(
                limit.fetch.as_deref(),
                Some(Expr::Literal(ScalarValue::Int64(Some(0 | 1)), _))
            );
            skip_zero && fetch_one
        }
        _ => false,
    }
}

/// Whether `plan` is a checked one-row subquery plan of [`CheckedOneRowSubqueries`] (also after
/// the optimizer, under aliases and projections): exactly one row, uncorrelated.
pub(crate) fn checked_one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(p) => checked_one_row(&p.input),
        LogicalPlan::SubqueryAlias(a) => checked_one_row(&a.input),
        LogicalPlan::Aggregate(a) => {
            a.group_expr.is_empty()
                && a.schema.fields().iter().any(|f| f.name() == ONE_ROW_COUNT)
                && !correlated(plan)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::common::ScalarValue;
    use datafusion::functions_aggregate::expr_fn::count;
    use datafusion::logical_expr::{Limit, lit};

    /// F42 review r1: a typed NULL OFFSET or LIMIT (DataFusion reads them as 0 and as no limit)
    /// keeps the LIMIT; SQL text reaches the rule with an untyped NULL, which also keeps it.
    #[test]
    fn null_offsets_and_limits_keep_the_limit() {
        let one_row = LogicalPlanBuilder::empty(true)
            .aggregate(Vec::<Expr>::new(), vec![count(lit(1i64))])
            .unwrap()
            .build()
            .unwrap();
        let limit = |skip: Option<Expr>, fetch: Option<Expr>| {
            LogicalPlan::Limit(Limit {
                skip: skip.map(Box::new),
                fetch: fetch.map(Box::new),
                input: Arc::new(one_row.clone()),
            })
        };
        let null = || lit(ScalarValue::Int64(None));
        for (skip, fetch, removed) in [
            (None, Some(lit(5i64)), true),
            (Some(lit(0i64)), Some(lit(1i64)), true),
            (Some(lit(0i64)), None, true),
            (Some(null()), Some(lit(5i64)), false),
            (None, Some(null()), false),
            (Some(lit(ScalarValue::Null)), Some(lit(5i64)), false),
            (None, Some(lit(0i64)), false),
            (Some(lit(1i64)), Some(lit(5i64)), false),
        ] {
            let plan = limit(skip.clone(), fetch.clone());
            assert_eq!(
                without_one_row_limit(&plan).is_some(),
                removed,
                "skip {skip:?}, fetch {fetch:?}"
            );
        }
    }
}
