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

//! SQL functions that GQE executes but DataFusion does not provide.
//!
//! The GQE clients plan SQL with DataFusion and send the optimized plan as
//! Substrait. A function that DataFusion does not know fails at planning
//! time, before GQE sees the query. [`register_gqe_functions`] adds these
//! functions, and the DISTINCT aggregate rewrite of [`crate::distinct`], to a
//! planning context.
//!
//! # `ANY_VALUE`
//!
//! `ANY_VALUE(x)` returns one non-NULL value of `x` from the group, or NULL if
//! the group has no non-NULL value. This is the semantics of DuckDB and of the
//! Substrait `any_value` function with the default `ignore_nulls` behavior.
//! The planner emits the Substrait function name `any_value`. GQE's Substrait
//! consumer lowers it to a `MIN` aggregation, which is one legal answer and
//! which every GQE group-by and reduce path already supports for strings,
//! decimals, dates and numbers.
//!
//! DataFusion evaluation (for example in the `gqe-server` test server) reuses
//! the `MIN` accumulators for the same reason. The function does not forward
//! the `MIN` statistics, ordering and monotonicity hooks, so the optimizer
//! cannot treat it as an ordered aggregate.
//!
//! # `STRLEN`
//!
//! `STRLEN(s)` is the number of bytes of `s` (DuckDB, ClickBench). DataFusion
//! has the same function as `octet_length`; [`register_gqe_functions`] adds
//! `strlen` as an alias of it, so the plan carries the Substrait function
//! `octet_length`. It and `character_length` (`length`, `char_length`) return
//! BIGINT as in DuckDB, not DataFusion's INT32 ([`BigintLength`]).
//!
//! # `date_part` and `EXTRACT`
//!
//! F38b r2 (Codex review-f38b-r1): DuckDB 1.5.6 returns every date part as BIGINT (EPOCH as
//! DOUBLE); DataFusion types `date_part` INT32 before type coercion, so a CASE with an INTEGER
//! branch was planned in INT32. DataFusion's ISODOW counts from Monday = 0 (DuckDB: Monday = 1 to
//! Sunday = 7), and it has no WEEKDAY (DuckDB's alias of DOW); its optimizer folds a part of a
//! value that only it makes constant. [`DuckDbDatePart`] replaces `date_part` (and `datepart`):
//! Int64 at planning, and DuckDB's DOW, WEEKDAY and ISODOW wherever DataFusion evaluates it (the
//! optimizer's folding, gqe-server). [`DuckDbExtract`] plans SQL `EXTRACT` with it; DataFusion's
//! own planner builds its `date_part` directly.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, FieldRef};
use datafusion::common::{Result, ScalarValue, internal_err};
use datafusion::functions_aggregate::min_max::Min;
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::planner::{ExprPlanner, PlannerResult};
use datafusion::logical_expr::utils::AggregateOrderSensitivity;
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, ColumnarValue, Expr, GroupsAccumulator,
    ReturnFieldArgs, ReversedUDAF, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
};
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::SessionContext;

use crate::distinct::RewriteDistinctAggregates;
use crate::grouping_sets::{ExpandGroupingSets, ResolveGroupingPerSet};
use crate::validate::RejectUnsupportedModifiers;

/// The `any_value` aggregate. See the module documentation.
#[derive(Debug, PartialEq, Eq, Hash, Default)]
pub struct AnyValue {
    min: Min,
}

impl AnyValue {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AggregateUDFImpl for AnyValue {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        "any_value"
    }

    fn signature(&self) -> &Signature {
        self.min.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.min.coerce_types(arg_types)
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.min.return_type(arg_types)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.min.state_fields(args)
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.min.accumulator(acc_args)
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        self.min.groups_accumulator_supported(args)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        self.min.create_groups_accumulator(args)
    }

    fn create_sliding_accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.min.create_sliding_accumulator(args)
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }

    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }
}

/// Returns the `any_value` aggregate as a DataFusion UDAF.
pub fn any_value_udaf() -> AggregateUDF {
    AggregateUDF::new_from_impl(AnyValue::new())
}

/// A DataFusion string length function (`octet_length`, `character_length`) that returns BIGINT,
/// as DuckDB's `strlen`, `octet_length`, `length` and `character_length` do. DataFusion returns
/// INT32 over Utf8 and Utf8View; this wrapper keeps the name, aliases and signature of `inner` and
/// casts its result to Int64, so planning and GQE (whose string length expression is INT64) agree.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct BigintLength {
    inner: ScalarUDF,
    aliases: Vec<String>,
}

impl BigintLength {
    pub fn new(inner: ScalarUDF, extra_aliases: &[&str]) -> Self {
        let mut aliases = inner.aliases().to_vec();
        aliases.extend(extra_aliases.iter().map(|alias| alias.to_string()));
        Self { inner, aliases }
    }
}

impl ScalarUDFImpl for BigintLength {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn signature(&self) -> &Signature {
        self.inner.signature()
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        self.inner.invoke_with_args(args)?.cast_to(&DataType::Int64, None)
    }
}

/// Returns `octet_length` with the additional name `strlen`, as BIGINT ([`BigintLength`]).
pub fn strlen_udf() -> ScalarUDF {
    let inner = datafusion::functions::string::octet_length().as_ref().clone();
    ScalarUDF::new_from_impl(BigintLength::new(inner, &["strlen"]))
}

/// Returns `character_length` (also `length` and `char_length`) as BIGINT ([`BigintLength`]).
pub fn character_length_udf() -> ScalarUDF {
    let inner = datafusion::functions::unicode::character_length().as_ref().clone();
    ScalarUDF::new_from_impl(BigintLength::new(inner, &[]))
}

/// DataFusion's `date_part` with DuckDB 1.5.6's types and day-of-week numbering (see the module
/// documentation): an INT32 part is BIGINT (Int64), and DOW and WEEKDAY are Sunday = 0 to
/// Saturday = 6, ISODOW Monday = 1 to Sunday = 7. Name, aliases and signature are DataFusion's.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DuckDbDatePart {
    inner: ScalarUDF,
}

impl DuckDbDatePart {
    pub fn new() -> Self {
        Self { inner: datafusion::functions::datetime::date_part().as_ref().clone() }
    }
}

impl Default for DuckDbDatePart {
    fn default() -> Self {
        Self::new()
    }
}

/// The lower-case part of a `date_part` part argument, without DataFusion's optional quotes.
fn date_part_name(part: &str) -> String {
    let unquoted = part
        .strip_prefix(['\'', '"'])
        .and_then(|s| s.strip_suffix(['\'', '"']))
        .unwrap_or(part);
    unquoted.to_ascii_lowercase()
}

impl ScalarUDFImpl for DuckDbDatePart {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn aliases(&self) -> &[String] {
        self.inner.aliases()
    }

    fn signature(&self) -> &Signature {
        self.inner.signature()
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be called instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let field = self.inner.return_field_from_args(args)?;
        Ok(match field.data_type() {
            DataType::Int32 => Arc::new(field.as_ref().clone().with_data_type(DataType::Int64)),
            _ => field,
        })
    }

    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let part = match args.args.first() {
            Some(ColumnarValue::Scalar(part)) => part.try_as_str().flatten().map(date_part_name),
            _ => None,
        };
        // DuckDB's DOW (and its alias WEEKDAY) is DataFusion's DOW; its ISODOW is DOW with
        // Sunday = 7.
        let iso = match part.as_deref() {
            Some("dow" | "weekday") => Some(false),
            Some("isodow") => Some(true),
            _ => None,
        };
        if iso.is_some() {
            args.args[0] = ColumnarValue::Scalar(ScalarValue::Utf8(Some("dow".to_string())));
        }
        let value = self.inner.invoke_with_args(args)?;
        let value = match value.data_type() {
            DataType::Int32 => value.cast_to(&DataType::Int64, None)?,
            _ => value,
        };
        if iso != Some(true) {
            return Ok(value);
        }
        let sunday_seven = |v: i64| if v == 0 { 7 } else { v };
        Ok(match value {
            ColumnarValue::Scalar(ScalarValue::Int64(v)) => {
                ColumnarValue::Scalar(ScalarValue::Int64(v.map(sunday_seven)))
            }
            ColumnarValue::Array(array) => {
                let Some(days) = array.as_any().downcast_ref::<Int64Array>() else {
                    return internal_err!("date_part('dow') returned {}", array.data_type());
                };
                let iso: Int64Array = days.unary(sunday_seven);
                ColumnarValue::Array(Arc::new(iso))
            }
            other => return internal_err!("date_part('dow') returned {}", other.data_type()),
        })
    }
}

/// Returns [`DuckDbDatePart`] as a DataFusion UDF.
pub fn date_part_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(DuckDbDatePart::new())
}

/// Plans SQL `EXTRACT(<part> FROM <value>)` as [`DuckDbDatePart`] (DataFusion's planners call its
/// own `date_part`); placed before DataFusion's planners by [`register_gqe_functions`].
#[derive(Debug, Default)]
pub struct DuckDbExtract;

impl ExprPlanner for DuckDbExtract {
    fn plan_extract(&self, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        Ok(PlannerResult::Planned(Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::new(date_part_udf()),
            args,
        ))))
    }
}

/// Registers the GQE planning extensions with a planning context.
///
/// These are the functions that DataFusion lacks, the optimizer rule
/// [`ExpandGroupingSets`], which expands grouping sets into a UNION ALL of
/// aggregates, with the analyzer rule [`ResolveGroupingPerSet`], which makes
/// GROUPING() a literal per set, the optimizer rule [`RewriteDistinctAggregates`], which removes
/// the DISTINCT aggregates that GQE cannot execute, and
/// [`RejectUnsupportedModifiers`], which fails planning
/// for modifiers that would be dropped on the way to GQE. Every client that
/// plans SQL for GQE must call this on its `SessionContext` before planning.
pub fn register_gqe_functions(ctx: &SessionContext) {
    ctx.register_udaf(any_value_udaf());
    ctx.register_udf(crate::timestamps::time_bucket_udf());
    ctx.register_udf(strlen_udf());
    ctx.register_udf(character_length_udf());
    // F38b r2: date_part with DuckDB's BIGINT and day-of-week numbering (EXTRACT below).
    ctx.register_udf(date_part_udf());
    // F16: the exact DECIMAL key functions (crate::decimal); SQL cannot call them.
    for udf in crate::decimal::decimal_udfs() {
        ctx.register_udf(udf);
    }
    // F21a: regexp_replace of the closed grammar for GQE (crate::regexp); SQL cannot call it.
    ctx.register_udf(crate::regexp::regexp_replace_udf());
    // F33: DATE ± INTEGER days (crate::date_days); SQL cannot call it.
    ctx.register_udf(crate::date_days::date_add_days_udf());
    // F43c: the run-time checks of STDDEV results (crate::stddev_checks); SQL cannot call them.
    ctx.register_udf(crate::stddev_checks::margin_check_udf());
    ctx.register_udf(crate::stddev_checks::tie_check_udf());
    // F43e: DATE - DATE as BIGINT days (crate::date_diff); SQL cannot call it.
    ctx.register_udf(crate::date_diff::date_diff_days_udf());
    // Spatial T: TIMESTAMP - TIMESTAMP and its AVG (crate::intervals); SQL cannot call them.
    for udf in crate::intervals::interval_udfs() {
        ctx.register_udf(udf);
    }
    // Spatial S0/S1: the point functions and their lowered forms (crate::spatial); SQL cannot
    // call the lowered ones.
    for udf in crate::spatial::spatial_udfs() {
        ctx.register_udf(udf);
    }
    // The written plan is checked before type coercion, where every cast is explicit. DataFusion
    // only appends analyzer rules, so the state is rebuilt with the check first.
    {
        let state = ctx.state_ref();
        let mut state = state.write();
        let mut builder = SessionStateBuilder::new_from_existing(state.clone());
        // F38b r2: EXTRACT plans GQE's date_part, before DataFusion's planners.
        builder.expr_planners().get_or_insert_with(Vec::new).insert(0, Arc::new(DuckDbExtract));
        if let Some(analyzer) = builder.analyzer() {
            // F42a: right after the written-plan check, a scalar subquery's LIMIT over its only
            // row is removed (crate::subqueries), before type coercion and the coerced check.
            analyzer.rules.insert(0, Arc::new(crate::subqueries::OneRowSubqueryLimits));
            analyzer.rules.insert(0, Arc::new(RejectUnsupportedModifiers::written()));
            // GROUPING() becomes a literal per grouping set before DataFusion's analyzer resolves it.
            analyzer.rules.insert(0, Arc::new(ResolveGroupingPerSet));
        }
        // F18: DataFusion's scalar_subquery_to_join is replaced in place by GQE's (several
        // correlated scalar subqueries), with the aggregate-argument hoist right before it.
        if let Some(optimizer) = builder.optimizer() {
            // F25b: EXISTS in SELECT lists and aggregates as marks, before DataFusion decorrelates
            // the filters (crate::left_mark).
            let name = crate::left_mark::DECORRELATE_PREDICATE_SUBQUERY;
            if let Some(i) = optimizer.rules.iter().position(|r| r.name() == name) {
                optimizer
                    .rules
                    .insert(i, Arc::new(crate::left_mark::MarkExistsInExpressions::new()));
            }
            let name = crate::subqueries::SCALAR_SUBQUERY_TO_JOIN;
            if let Some(i) = optimizer.rules.iter().position(|r| r.name() == name) {
                optimizer.rules[i] = Arc::new(crate::subqueries::ScalarSubqueriesToJoins::new());
                optimizer
                    .rules
                    .insert(i, Arc::new(crate::subqueries::HoistAggregateSubqueries::new()));
            }
            // b094 (SNB bi-14): correlated inner columns of one name get distinct names before
            // any rule decorrelates a subquery (crate::correlated_names).
            let decorrelating = [
                crate::left_mark::DECORRELATE_PREDICATE_SUBQUERY,
                "gqe_mark_exists_in_expressions",
                "gqe_hoist_aggregate_subqueries",
                crate::subqueries::SCALAR_SUBQUERY_TO_JOIN,
            ];
            if let Some(i) =
                optimizer.rules.iter().position(|r| decorrelating.contains(&r.name()))
            {
                optimizer.rules.insert(
                    i,
                    Arc::new(crate::correlated_names::DisambiguateCorrelatedColumns::new()),
                );
            }
        }
        // F27: the Substrait producer encodes GQE's recursive CTE nodes (crate::recursive).
        let builder =
            builder.with_serializer_registry(Arc::new(crate::recursive::GqeSerializerRegistry));
        *state = builder.build();
        // DuckDB sorts NULLs last in both directions unless the query says otherwise
        // (`default_null_order`); DataFusion's default puts them first in descending order. The
        // engine translates the Substrait placement into cuDF's null order (review-gcf-f32 r2),
        // so client and engine must come from the same commit.
        state.config_mut().options_mut().sql_parser.default_null_ordering =
            "nulls_last".to_string();
    }
    // Prod-DS query_92: upper/lower of a column that the same WHERE fixes to an ASCII literal.
    ctx.add_analyzer_rule(Arc::new(crate::string_case::StringCaseOfEquals));
    // F26: CAST(<TIMESTAMP> AS DATE) comparisons as ranges, before the coerced-plan check.
    ctx.add_analyzer_rule(Arc::new(crate::timestamps::TimestampDateRanges));
    // Spatial T: AVG(TIMESTAMP - TIMESTAMP) as integer sums, before the coerced-plan check.
    ctx.add_analyzer_rule(Arc::new(crate::intervals::IntervalAverages));
    // F44b: a correlated top-1 LATERAL subquery as ROW_NUMBER = 1 per key, before the
    // coerced-plan checks (crate::lateral).
    ctx.add_analyzer_rule(Arc::new(crate::lateral::LateralTopOne));
    // F23b: DISTINCT ON as an ordered ROW_NUMBER, before the coerced-plan checks.
    ctx.add_analyzer_rule(Arc::new(crate::distinct_on::DistinctOnAsRowNumber));
    // F48 (Prod-DS query_19): a refused grouping key that is proven dependent on the other keys
    // is carried as MIN, before the coerced-plan check (crate::dependent_keys).
    ctx.add_analyzer_rule(Arc::new(crate::dependent_keys::DependentGroupingKeys));
    // F48 piece 3 (B-22): uncorrelated scalar subqueries that are not one row by construction
    // get DuckDB's cardinality check, before the coerced-plan check (crate::subqueries).
    ctx.add_analyzer_rule(Arc::new(crate::subqueries::CheckedOneRowSubqueries));
    ctx.add_analyzer_rule(Arc::new(RejectUnsupportedModifiers::coerced()));
    ctx.add_optimizer_rule(Arc::new(ExpandGroupingSets::new()));
    ctx.add_optimizer_rule(Arc::new(RewriteDistinctAggregates::new()));
    ctx.add_optimizer_rule(Arc::new(
        crate::subqueries::RemoveUnusedOneRowJoins::new(),
    ));
    ctx.add_optimizer_rule(Arc::new(RejectUnsupportedModifiers::optimized()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use datafusion::arrow::array::{
        Array, Int32Array, Int64Array, LargeStringArray, StringArray, StringViewArray,
    };
    use datafusion::arrow::compute::concat_batches;
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;
    use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
    use datafusion_substrait::logical_plan::producer::to_substrait_plan;
    use substrait::proto::extensions::simple_extension_declaration::MappingType;

    /// Groups 1 = (NULL, 'b', 'a'), 2 = (NULL), 3 = ('c').
    fn context() -> SessionContext {
        let schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 1, 2, 3])),
                Arc::new(StringArray::from(vec![None, Some("b"), Some("a"), None, Some("c")])),
            ],
        )
        .unwrap();
        let ctx = SessionContext::new();
        register_gqe_functions(&ctx);
        ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
            .unwrap();
        ctx
    }

    const QUERY: &str = "SELECT g, any_value(s) AS any_s FROM t GROUP BY g ORDER BY g";

    /// Checks one `any_value` result per group 1, 2 and 3.
    fn check(batches: &[RecordBatch]) {
        let batch = datafusion::arrow::compute::concat_batches(&batches[0].schema(), batches)
            .unwrap();
        assert_eq!(batch.num_rows(), 3);
        let values = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        let values: Vec<Option<&str>> = values.iter().collect();
        // Group 1 has the non-NULL values 'b' and 'a'. Which of them `ANY_VALUE` returns is an open
        // policy question: DuckDB returns the first in scan order ('b'), GQE's `MIN` returns 'a'.
        // This test only requires one of the group's non-NULL values.
        assert!(matches!(values[0], Some("a") | Some("b")), "{values:?}");
        // A group without non-NULL values returns NULL, and a group with one value returns it.
        assert_eq!(values[1..], [None, Some("c")]);
        assert_eq!(values.len(), 3);
    }

    #[test]
    fn any_value_ignores_nulls() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let batches = runtime.block_on(async {
            context().sql(QUERY).await.unwrap().collect().await.unwrap()
        });
        check(&batches);
    }

    #[test]
    fn any_value_without_registration_is_a_planning_error() {
        let ctx = SessionContext::new();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let err = runtime
            .block_on(async { ctx.sql("SELECT any_value(1)").await })
            .unwrap_err();
        assert!(err.to_string().contains("Invalid function 'any_value'"), "{err}");
    }

    #[test]
    fn any_value_reaches_substrait_by_name_and_round_trips() {
        let ctx = context();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let batches = runtime.block_on(async {
            let logical = ctx.sql(QUERY).await.unwrap().into_optimized_plan().unwrap();
            let plan = to_substrait_plan(&logical, &ctx.state()).unwrap();
            let names: Vec<String> = plan
                .extensions
                .iter()
                .filter_map(|e| match e.mapping_type.as_ref() {
                    Some(MappingType::ExtensionFunction(f)) => Some(f.name.clone()),
                    _ => None,
                })
                .collect();
            // GQE's Substrait consumer matches this exact name (from_substrait.cpp).
            assert!(names.iter().any(|n| n == "any_value"), "{names:?}");
            assert!(!names.iter().any(|n| n == "min"), "{names:?}");
            let consumed = from_substrait_plan(&ctx.state(), &plan).await.unwrap();
            ctx.execute_logical_plan(consumed).await.unwrap().collect().await.unwrap()
        });
        check(&batches);
    }

    #[test]
    fn strlen_counts_bytes_and_reaches_substrait_as_octet_length() {
        let ctx = context();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let query = "SELECT g, strlen(s) AS bytes, character_length(s) AS chars FROM \
                     (SELECT g, CASE WHEN g = 3 THEN s || '\u{e4}\u{20ac}' ELSE s END AS s FROM t) \
                     AS u ORDER BY g, s";
        runtime.block_on(async {
            let logical = ctx.sql(query).await.unwrap().into_optimized_plan().unwrap();
            let plan = to_substrait_plan(&logical, &ctx.state()).unwrap();
            let names: Vec<String> = plan
                .extensions
                .iter()
                .filter_map(|e| match e.mapping_type.as_ref() {
                    Some(MappingType::ExtensionFunction(f)) => Some(f.name.clone()),
                    _ => None,
                })
                .collect();
            // GQE's Substrait consumer matches these names (from_substrait.cpp).
            assert!(names.iter().any(|n| n == "octet_length"), "{names:?}");
            assert!(!names.iter().any(|n| n == "strlen"), "{names:?}");
            // Executed as planned and after a Substrait round trip (the producer leaves the
            // output type unset, so the consumer derives it from the registered function).
            let consumed = from_substrait_plan(&ctx.state(), &plan).await.unwrap();
            for batches in [
                ctx.sql(query).await.unwrap().collect().await.unwrap(),
                ctx.execute_logical_plan(consumed).await.unwrap().collect().await.unwrap(),
            ] {
                let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
                // BIGINT as in DuckDB, without a cast in the test.
                let as_i64 = |index: usize| -> Vec<Option<i64>> {
                    assert_eq!(batch.schema().field(index).data_type(), &DataType::Int64);
                    let column = batch.column(index).as_any().downcast_ref::<Int64Array>();
                    column.unwrap().iter().collect()
                };
                let (bytes, chars) = (as_i64(1), as_i64(2));
                // Rows in order: (1, 'a'), (1, 'b'), (1, NULL), (2, NULL), (3, 'c' + U+00E4 U+20AC).
                assert_eq!(bytes, [Some(1), Some(1), None, None, Some(6)]);
                assert_eq!(chars, [Some(1), Some(1), None, None, Some(3)]);
            }
        });
    }

    /// Codex F4'b r1 #1: every name of the length functions is BIGINT over Utf8, LargeUtf8 and
    /// Utf8View, also for NULL and empty strings, so a product of two lengths of a 50,000-byte
    /// string is DuckDB's 2500000000 and does not overflow INT32.
    #[test]
    fn string_lengths_are_bigint() {
        let ctx = context();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            for cast_to in ["VARCHAR", "STRING", "TEXT"] {
                for function in
                    ["strlen", "octet_length", "length", "char_length", "character_length"]
                {
                    for (argument, expected) in [
                        ("''", Some(0)),
                        ("NULL", None),
                        // Two characters, three bytes.
                        (
                            "'\u{e4}x'",
                            Some(if function.ends_with("length") && function != "octet_length" {
                                2
                            } else {
                                3
                            }),
                        ),
                    ] {
                        let query =
                            format!("SELECT {function}(CAST({argument} AS {cast_to})) AS n");
                        let batches = ctx.sql(&query).await.unwrap().collect().await.unwrap();
                        let column = batches[0].column(0);
                        assert_eq!(column.data_type(), &DataType::Int64, "{query}");
                        let column = column.as_any().downcast_ref::<Int64Array>().unwrap();
                        assert_eq!(column.iter().next().unwrap(), expected, "{query}");
                    }
                }
            }
            for source in ["s", "arrow_cast(s, 'LargeUtf8')", "arrow_cast(s, 'Utf8View')"] {
                let query = format!(
                    "SELECT length({source}) * strlen({source}) AS n, \
                     arrow_typeof(character_length({source})) AS t \
                     FROM (SELECT repeat('x', 50000) AS s) AS r"
                );
                let batches = ctx.sql(&query).await.unwrap().collect().await.unwrap();
                let n = batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                assert_eq!(n.value(0), 2_500_000_000, "{query}");
                let t = batches[0].column(1).as_any().downcast_ref::<StringArray>().unwrap();
                assert_eq!(t.value(0), "Int64", "{query}");
            }
        });
    }

    /// Codex F4'b r3: every length name over explicit Utf8, LargeUtf8 and Utf8View columns with
    /// NULL, empty, multibyte, combining-character and embedded-NUL values is BIGINT with DuckDB's
    /// values (bytes / characters): NULL, 0 / 0, 'ä€x' 6 / 3, 'e' + U+0301 3 / 2, 'a' NUL 'b' 3 / 3.
    #[test]
    fn string_lengths_over_every_string_representation() {
        let values = [None, Some(""), Some("\u{e4}\u{20ac}x"), Some("e\u{301}"), Some("a\0b")];
        let schema = Arc::new(Schema::new(vec![
            Field::new("s_utf8", DataType::Utf8, true),
            Field::new("s_large", DataType::LargeUtf8, true),
            Field::new("s_view", DataType::Utf8View, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(values.to_vec())),
                Arc::new(LargeStringArray::from(values.to_vec())),
                Arc::new(StringViewArray::from(values.to_vec())),
            ],
        )
        .unwrap();
        let ctx = SessionContext::new();
        register_gqe_functions(&ctx);
        ctx.register_table("u", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
            .unwrap();
        let bytes = [None, Some(0), Some(6), Some(3), Some(3)];
        let chars = [None, Some(0), Some(3), Some(2), Some(3)];
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            for column in ["s_utf8", "s_large", "s_view"] {
                for (function, expected) in [
                    ("strlen", bytes),
                    ("octet_length", bytes),
                    ("length", chars),
                    ("char_length", chars),
                    ("character_length", chars),
                ] {
                    let query = format!(
                        "SELECT {function}({column}) AS n, arrow_typeof({column}) AS t FROM u"
                    );
                    let batches = ctx.sql(&query).await.unwrap().collect().await.unwrap();
                    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
                    assert_eq!(batch.schema().field(0).data_type(), &DataType::Int64, "{query}");
                    let n = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                    let got: Vec<Option<i64>> = n.iter().collect();
                    assert_eq!(got, expected, "{query}");
                    // The validity mask apart from the values.
                    let valid: Vec<bool> = (0..n.len()).map(|i| n.is_valid(i)).collect();
                    assert_eq!(valid, [false, true, true, true, true], "{query}");
                    let t = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
                    let representation = match column {
                        "s_utf8" => "Utf8",
                        "s_large" => "LargeUtf8",
                        _ => "Utf8View",
                    };
                    assert_eq!(t.value(0), representation, "{query}");
                }
            }
        });
    }

}
