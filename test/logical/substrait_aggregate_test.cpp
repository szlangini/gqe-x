/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Unit tests for aggregate measures that GQE cannot execute as written. GQE ignores the ordering
// of aggregate inputs, so an ordered aggregate other than `min`, `max` and `count` is rejected: an
// ordered `any_value` returns the first non-null value in that order (GQE runs `MIN`), and a
// floating-point `sum` depends on the order.

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/logical/fetch.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/sort.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/storage/compression.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/tpch.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

/**
 * @brief `SELECT n_regionkey, <function>(<column> <sorts>) FROM nation GROUP BY n_regionkey`, as
 * the datafusion-substrait 52.5.0 producer emits it (without the extension URI fields and the
 * column `n_comment`, which GQE's TPC-H catalog omits).
 */
std::string aggregate_plan(std::string const& function, int column, std::string const& sorts)
{
  return R"({"extensions": [{"extensionFunction": {"name": ")" + function + R"("}}],
  "relations": [{"root": {"input": {"aggregate": {
    "groupingExpressions": [{"selection": {"directReference": {"structField": {"field": 2}},
                                           "rootReference": {}}}],
    "groupings": [{"expressionReferences": [0]}],
    "input": {"read": {
      "baseSchema": {"names": ["n_nationkey", "n_name", "n_regionkey"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["nation"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}, {"field": 2}]}}}},
    "measures": [{"measure": {
      "arguments": [{"value": {"selection": {"directReference": {"structField": {"field": )" +
         std::to_string(column) + R"(}},
                                             "rootReference": {}}}}],
      "invocation": "AGGREGATION_INVOCATION_ALL",
      "sorts": [)" +
         sorts + R"(]}}]}},
    "names": ["n_regionkey", "a"]}}]})";
}

std::string const descending_nationkey =
  R"({"direction": "SORT_DIRECTION_DESC_NULLS_FIRST",
      "expr": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}}})";

/**
 * @brief `SELECT <expression> FROM nation`, with the scalar function `function` as extension
 * function 0, in the shape the datafusion-substrait 52.5.0 producer emits.
 */
std::string project_plan(std::string const& function, std::string const& expression)
{
  return R"({"extensions": [{"extensionFunction": {"name": ")" + function + R"("}}],
  "relations": [{"root": {"input": {"project": {
    "common": {"emit": {"outputMapping": [3]}},
    "expressions": [)" +
         expression + R"(],
    "input": {"read": {
      "baseSchema": {"names": ["n_nationkey", "n_name", "n_regionkey"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["nation"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}, {"field": 2}]}}}}}},
    "names": ["e"]}}]})";
}

/**
 * @brief `SELECT <function>(n_name) OVER (<partitions> <sorts> <frame>) FROM nation`, in the shape
 * the datafusion-substrait 52.5.0 producer emits for a window (a project with the window function).
 */
std::string window_plan(std::string const& function,
                        std::string const& partitions,
                        std::string const& sorts,
                        std::string const& lower_bound)
{
  return R"({"extensions": [{"extensionFunction": {"name": ")" + function + R"("}}],
  "relations": [{"root": {"input": {"project": {
    "common": {"emit": {"outputMapping": [3]}},
    "expressions": [{"windowFunction": {
      "arguments": [{"value": {"selection": {"directReference": {"structField": {"field": 1}},
                                             "rootReference": {}}}}],
      "partitions": [)" +
         partitions + R"(],
      "sorts": [)" + sorts +
         R"(],
      "boundsType": "BOUNDS_TYPE_ROWS",
      "lowerBound": )" +
         lower_bound + R"(,
      "upperBound": {"unbounded": {}}}}],
    "input": {"read": {
      "baseSchema": {"names": ["n_nationkey", "n_name", "n_regionkey"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["nation"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}, {"field": 2}]}}}}}},
    "names": ["w"]}}]})";
}

std::string const unbounded_bound = R"({"unbounded": {}})";
std::string const regionkey_partition =
  R"({"selection": {"directReference": {"structField": {"field": 2}}, "rootReference": {}}})";

/** @brief The window relations of the plan below `relation`. */
void collect_windows(gqe::logical::relation* relation,
                     std::vector<gqe::logical::window_relation*>& windows)
{
  if (auto* window = dynamic_cast<gqe::logical::window_relation*>(relation)) {
    windows.push_back(window);
  }
  for (auto* child : relation->children_unsafe()) {
    collect_windows(child, windows);
  }
}

/** @brief `SELECT * FROM nation LIMIT <count> OFFSET <offset>` with literal expressions. */
std::string fetch_plan(std::string const& offset, std::string const& count)
{
  return R"({"relations": [{"root": {"input": {"fetch": {
    "offsetExpr": {"literal": )" +
         offset + R"(},
    "countExpr": {"literal": )" +
         count + R"(},
    "input": {"read": {
      "baseSchema": {"names": ["n_nationkey", "n_name", "n_regionkey"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["nation"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}, {"field": 2}]}}}}}},
    "names": ["n_nationkey", "n_name", "n_regionkey"]}}]})";
}

std::string const null_i64_literal =
  R"({"null": {"i64": {"nullability": "NULLABILITY_NULLABLE"}}})";

/** @brief A call of extension function 0 with `arguments`, of the output type `type`. */
std::string call(std::string const& arguments, std::string const& type)
{
  return R"({"scalarFunction": {"arguments": [)" + arguments + R"(], "outputType": )" + type + "}}";
}

std::string const name_argument =
  R"({"value": {"selection": {"directReference": {"structField": {"field": 1}},
                              "rootReference": {}}}})";
std::string const key_argument =
  R"({"value": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}}})";
std::string const nullable_string = R"({"string": {"nullability": "NULLABILITY_NULLABLE"}})";
std::string const nullable_i64    = R"({"i64": {"nullability": "NULLABILITY_NULLABLE"}})";
std::string const nullable_i32    = R"({"i32": {"nullability": "NULLABILITY_NULLABLE"}})";

/** @brief A literal argument. */
std::string literal(std::string const& literal)
{
  return R"({"value": {"literal": )" + literal + "}}";
}

}  // namespace

class SubstraitAggregateTest : public gqe::test::BaseFixture {
 protected:
  SubstraitAggregateTest()
  {
    auto const& table_definitions = gqe::utility::tpch::table_definitions(opms);
    for (auto const& [name, definition] : table_definitions) {
      catalog.register_table(name,
                             definition.columns,
                             gqe::storage_kind::parquet_file{{"/" + name}},
                             gqe::partitioning_schema_kind::automatic{},
                             definition.unique_keys);
    }
  }
  gqe::optimization_parameters const opms = gqe::make_optimization_parameters(true);
  gqe::catalog catalog{get_task_manager_ctx()};
};

TEST_F(SubstraitAggregateTest, UnorderedAnyValueIsParsed)
{
  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_EQ(parser.from_json(aggregate_plan("any_value", 1, "")).size(), 1u);
}

/**
 * F37 (Prod-DS query_62): `ANY_VALUE(x) OVER ()` is parsed as the window MIN, which F17's
 * frame-only path computes once on a constant key and joins back (plan_window.cpp): one non-null
 * value of the input, or NULL, on every row, as DuckDB's ANY_VALUE allows.
 */
TEST_F(SubstraitAggregateTest, FrameOnlyAnyValueWindowIsParsedAsMin)
{
  gqe::substrait_parser parser(&catalog, &opms);
  auto const relations = parser.from_json(window_plan("any_value", "", "", unbounded_bound));
  ASSERT_EQ(relations.size(), 1u);
  std::vector<gqe::logical::window_relation*> windows;
  collect_windows(relations[0].relation.get(), windows);
  ASSERT_EQ(windows.size(), 1u);
  EXPECT_EQ(windows[0]->aggr_func(), cudf::aggregation::Kind::MIN);
}

/**
 * F37: an ANY_VALUE window with a PARTITION BY, an ORDER BY or a bounded frame is rejected (an
 * ordered or bounded ANY_VALUE is not one value per partition; gqe-cli admits `OVER ()` only).
 */
TEST_F(SubstraitAggregateTest, OtherAnyValueWindowsAreRejected)
{
  std::string const bounded = R"({"preceding": {"offset": "1"}})";
  for (auto const& plan : {window_plan("any_value", regionkey_partition, "", unbounded_bound),
                           window_plan("any_value", "", descending_nationkey, unbounded_bound),
                           window_plan("any_value", "", "", bounded)}) {
    gqe::substrait_parser parser(&catalog, &opms);
    try {
      static_cast<void>(parser.from_json(plan));
      ADD_FAILURE() << "an ANY_VALUE window outside OVER () was parsed";
    } catch (std::invalid_argument const& error) {
      EXPECT_EQ(std::string(error.what()),
                "SubstraitParser supports window function \"any_value\" only over the whole "
                "input (OVER ())");
    }
  }
}

TEST_F(SubstraitAggregateTest, OrderedOrderSensitiveAggregatesAreRejected)
{
  for (auto const& [function, column] :
       {std::pair<std::string, int>{"any_value", 1}, std::pair<std::string, int>{"sum", 0}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    try {
      static_cast<void>(parser.from_json(aggregate_plan(function, column, descending_nationkey)));
      ADD_FAILURE() << "an ordered " << function << " was parsed";
    } catch (std::invalid_argument const& error) {
      EXPECT_EQ(
        std::string(error.what()),
        "SubstraitParser cannot parse aggregate function \"" + function + "\" with an ordering");
    }
  }
}

TEST_F(SubstraitAggregateTest, OrderedOrderInsensitiveAggregatesAreParsed)
{
  for (auto const& function : {"min", "max", "count"}) {
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_EQ(parser.from_json(aggregate_plan(function, 0, descending_nationkey)).size(), 1u)
      << function;
  }
}

TEST_F(SubstraitAggregateTest, ScalarFunctionParametersOfEveryIntegerWidthAreParsed)
{
  // DataFusion emits INT32 `ROUND` precisions (Prod-DS query_10 and query_84) and INT64
  // `SUBSTRING` positions. Each width is read as its own literal type.
  for (auto const& [function, expression] :
       {std::pair<std::string, std::string>{
          "round", call(key_argument + ", " + literal(R"({"i32": 2})"), nullable_i64)},
        std::pair<std::string, std::string>{
          "round", call(key_argument + ", " + literal(R"({"i64": "2"})"), nullable_i64)},
        std::pair<std::string, std::string>{
          "substring",
          call(name_argument + ", " + literal(R"({"i64": "1"})") + ", " + literal(R"({"i32": 3})"),
               nullable_string)}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_EQ(parser.from_json(project_plan(function, expression)).size(), 1u) << expression;
  }
}

// `round(x)` (DataFusion's `round/1`) rounds to 0 places, as DuckDB does.
TEST_F(SubstraitAggregateTest, RoundWithoutPlacesRoundsToZeroPlaces)
{
  gqe::substrait_parser parser(&catalog, &opms);
  auto const queries = parser.from_json(project_plan("round", call(key_argument, nullable_i64)));
  ASSERT_EQ(queries.size(), 1u);
  auto const* project =
    dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
  ASSERT_NE(project, nullptr);
  auto const* round =
    dynamic_cast<gqe::round_expression const*>(project->output_expressions_unsafe().front());
  ASSERT_NE(round, nullptr);
  EXPECT_EQ(round->decimal_places(), 0);
}

// F16: the gqe-cli functions `gqe_decimal_scale(x, s)`, `gqe_decimal_unscale(k, s)` and
// `gqe_decimal_checked_sum(sum, count, limit)` carry their integer parameter as a literal last
// argument; any other arity or a non-literal parameter is rejected.
TEST_F(SubstraitAggregateTest, DecimalFunctionsCarryTheirParameter)
{
  using kind = gqe::scalar_function_expression::function_kind;
  for (auto const& [function, arguments, expected_kind, parameter] :
       {std::tuple<std::string, std::string, kind, std::int64_t>{
          "gqe_decimal_scale",
          key_argument + ", " + literal(R"({"i64": "2"})"),
          kind::decimal_scale,
          2},
        std::tuple<std::string, std::string, kind, std::int64_t>{
          "gqe_decimal_unscale",
          key_argument + ", " + literal(R"({"i64": "3"})"),
          kind::decimal_unscale,
          3},
        std::tuple<std::string, std::string, kind, std::int64_t>{
          "gqe_decimal_checked_sum",
          key_argument + ", " + key_argument + ", " + literal(R"({"i64": "4611"})"),
          kind::decimal_checked_sum,
          4611}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(project_plan(function, call(arguments, nullable_i64)));
    ASSERT_EQ(queries.size(), 1u);
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
    ASSERT_NE(project, nullptr);
    auto const* lowered = dynamic_cast<gqe::decimal_function_expression const*>(
      project->output_expressions_unsafe().front());
    ASSERT_NE(lowered, nullptr) << function;
    EXPECT_EQ(lowered->fn_kind(), expected_kind);
    EXPECT_EQ(lowered->parameter(), parameter);
    EXPECT_EQ(lowered->children().size(), function == "gqe_decimal_checked_sum" ? 2u : 1u);
  }
  for (auto const& [function, arguments] :
       {std::pair<std::string, std::string>{"gqe_decimal_scale", key_argument},
        std::pair<std::string, std::string>{"gqe_decimal_scale",
                                            key_argument + ", " + key_argument},
        std::pair<std::string, std::string>{"gqe_decimal_checked_sum",
                                            key_argument + ", " + literal(R"({"i64": "1"})")}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_ANY_THROW(
      static_cast<void>(parser.from_json(project_plan(function, call(arguments, nullable_i64)))))
      << function << "(" << arguments << ")";
  }
}

// F22a: `gqe_decimal_avg(sum, count, s)` and `gqe_decimal_range(k, limit)` carry their integer
// parameter as a literal last argument, as the F16 functions do; another arity is rejected.
TEST_F(SubstraitAggregateTest, DecimalAverageAndRangeCarryTheirParameter)
{
  using kind      = gqe::scalar_function_expression::function_kind;
  using call_case = std::tuple<std::string, std::string, kind, std::int64_t, std::size_t>;
  for (auto const& [function, arguments, expected_kind, parameter, inputs] :
       {call_case{"gqe_decimal_avg",
                  key_argument + ", " + key_argument + ", " + literal(R"({"i64": "2"})"),
                  kind::decimal_avg,
                  2,
                  2},
        call_case{"gqe_decimal_range",
                  key_argument + ", " + literal(R"({"i64": "10000000000000"})"),
                  kind::decimal_range,
                  10000000000000,
                  1}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(project_plan(function, call(arguments, nullable_i64)));
    ASSERT_EQ(queries.size(), 1u);
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
    ASSERT_NE(project, nullptr);
    auto const* lowered = dynamic_cast<gqe::decimal_function_expression const*>(
      project->output_expressions_unsafe().front());
    ASSERT_NE(lowered, nullptr) << function;
    EXPECT_EQ(lowered->fn_kind(), expected_kind);
    EXPECT_EQ(lowered->parameter(), parameter);
    EXPECT_EQ(lowered->children().size(), inputs);
  }
  for (auto const& [function, arguments] :
       {std::pair<std::string, std::string>{"gqe_decimal_avg",
                                            key_argument + ", " + literal(R"({"i64": "2"})")},
        std::pair<std::string, std::string>{"gqe_decimal_range", key_argument},
        std::pair<std::string, std::string>{
          "gqe_decimal_range",
          key_argument + ", " + key_argument + ", " + literal(R"({"i64": "1"})")}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_ANY_THROW(
      static_cast<void>(parser.from_json(project_plan(function, call(arguments, nullable_i64)))))
      << function << "(" << arguments << ")";
  }
}

/** @brief Whether `expression` is a NULL literal of one of the F17 test types. */
bool is_null_literal(gqe::expression const* expression)
{
  if (auto const* l = dynamic_cast<gqe::literal_expression<int32_t> const*>(expression)) {
    return l->is_null();
  }
  if (auto const* l = dynamic_cast<gqe::literal_expression<int64_t> const*>(expression)) {
    return l->is_null();
  }
  if (auto const* l = dynamic_cast<gqe::literal_expression<double> const*>(expression)) {
    return l->is_null();
  }
  if (auto const* l = dynamic_cast<gqe::literal_expression<std::string> const*>(expression)) {
    return l->is_null();
  }
  // A catalog DECIMAL column (optimization parameters with decimal_type decimal).
  if (auto const* l = dynamic_cast<gqe::literal_expression<numeric::decimal32> const*>(expression)) {
    return l->is_null();
  }
  if (auto const* l = dynamic_cast<gqe::literal_expression<numeric::decimal64> const*>(expression)) {
    return l->is_null();
  }
  if (auto const* l =
        dynamic_cast<gqe::literal_expression<numeric::decimal128> const*>(expression)) {
    return l->is_null();
  }
  return false;
}

/**
 * @brief The parts (condition, THEN, ELSE) of a parsed `nullif`, empty if `result` does not have
 * the form `if_then_else(a = b, NULL, copy of a)` (each deviation is a test failure).
 */
std::vector<gqe::expression*> nullif_parts(gqe::expression const* result)
{
  auto const* conditional = dynamic_cast<gqe::if_then_else_expression const*>(result);
  EXPECT_NE(conditional, nullptr) << result->to_string();
  if (conditional == nullptr) { return {}; }
  auto const parts = conditional->children();
  EXPECT_EQ(parts.size(), 3u);
  if (parts.size() != 3u) { return {}; }
  auto const* equal = dynamic_cast<gqe::equal_expression const*>(parts[0]);
  EXPECT_NE(equal, nullptr) << parts[0]->to_string();
  if (equal == nullptr) { return {}; }
  // The ELSE value is a copy of the compared operand, not the same node.
  EXPECT_EQ(equal->children()[0]->to_string(), parts[2]->to_string());
  EXPECT_NE(equal->children()[0], parts[2]);
  // The THEN value is a NULL literal (Codex F17 r1 #2).
  EXPECT_TRUE(is_null_literal(parts[1])) << parts[1]->to_string();
  return parts;
}

/**
 * F17: `nullif(a, b)` is DuckDB 1.5.6's macro `CASE WHEN a = b THEN NULL ELSE a END`: an
 * if_then_else of `a = b`, a NULL of a's type (from the project's input types) and `a` itself. A
 * NULL comparison (either operand NULL) takes the ELSE branch, `a`. The catalog's n_nationkey is
 * INT32 (an explicit cast makes the INT64 case); the DECIMAL operand of Prod-DS query_40
 * (`CAST(... AS DECIMAL(24, 4))` against a DECIMAL zero) is FLOAT64 in GQE.
 */
TEST_F(SubstraitAggregateTest, NullIfIsAnEqualityCaseWithATypedNull)
{
  ASSERT_EQ(catalog.column_type("nation", "n_nationkey").id(), cudf::type_id::INT32);
  auto const decimal_operand =
    R"({"value": {"cast": {"failureBehavior": "FAILURE_BEHAVIOR_THROW_EXCEPTION",
        "input": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}},
        "type": {"decimal": {"nullability": "NULLABILITY_NULLABLE", "precision": 24,
                             "scale": 4}}}}})";
  auto const decimal_zero = literal(
    R"({"decimal": {"precision": 24, "scale": 4, "value": "AAAAAAAAAAAAAAAAAAAAAA=="}})");
  auto const int64_operand =
    R"({"value": {"cast": {"failureBehavior": "FAILURE_BEHAVIOR_THROW_EXCEPTION",
        "input": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}},
        "type": {"i64": {"nullability": "NULLABILITY_NULLABLE"}}}}})";
  for (auto const& [expression, type] :
       {std::pair<std::string, cudf::type_id>{
          call(key_argument + ", " + literal(R"({"i32": 0})"), nullable_i32),
          cudf::type_id::INT32},
        std::pair<std::string, cudf::type_id>{
          call(std::string(int64_operand) + ", " + literal(R"({"i64": "0"})"), nullable_i64),
          cudf::type_id::INT64},
        std::pair<std::string, cudf::type_id>{
          call(name_argument + ", " + literal(R"({"string": "CHINA"})"), nullable_string),
          cudf::type_id::STRING},
        std::pair<std::string, cudf::type_id>{
          call(std::string(decimal_operand) + ", " + decimal_zero,
               R"({"decimal": {"nullability": "NULLABILITY_NULLABLE", "precision": 24,
                               "scale": 4}})"),
          cudf::type_id::FLOAT64}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(project_plan("nullif", expression));
    ASSERT_EQ(queries.size(), 1u) << expression;
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
    ASSERT_NE(project, nullptr);
    auto const* result = project->output_expressions_unsafe().front();
    auto const parts   = nullif_parts(result);
    ASSERT_EQ(parts.size(), 3u) << expression;
    auto const input_types = project->children_unsafe()[0]->data_types();
    EXPECT_EQ(parts[1]->data_type(input_types).id(), type) << expression;
    EXPECT_EQ(result->data_type(input_types).id(), type) << expression;
  }
}

/** @brief `CASE WHEN true THEN <then> END`, without ELSE (as DataFusion serializes it). */
std::string case_without_else(std::string const& then)
{
  return R"({"ifThen": {"ifs": [{"if": {"literal": {"boolean": true}}, "then": )" + then + "}]}}";
}

/**
 * F28a (Codex F28a r1 A1): a CASE without ELSE yields NULL, as in SQL: an if_then_else whose ELSE
 * is a NULL literal of the THEN type, here INTEGER (n_nationkey) and VARCHAR (n_name). Prod-DS
 * query_11 and query_21 partition and sort by such CASEs. A CASE whose THEN values differ in type
 * is refused.
 */
TEST_F(SubstraitAggregateTest, CaseWithoutElseIsATypedNull)
{
  auto const key =
    R"({"selection": {"directReference": {"structField": {}}, "rootReference": {}}})";
  auto const name = R"({"selection": {"directReference": {"structField": {"field": 1}},
                        "rootReference": {}}})";
  for (auto const& [then, type] :
       {std::pair<std::string, cudf::type_id>{key,
                                              catalog.column_type("nation", "n_nationkey").id()},
        std::pair<std::string, cudf::type_id>{name, cudf::type_id::STRING}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(project_plan("is_null", case_without_else(then)));
    ASSERT_EQ(queries.size(), 1u) << then;
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
    ASSERT_NE(project, nullptr);
    auto const* result      = project->output_expressions_unsafe().front();
    auto const* conditional = dynamic_cast<gqe::if_then_else_expression const*>(result);
    ASSERT_NE(conditional, nullptr) << result->to_string();
    auto const parts = conditional->children();
    ASSERT_EQ(parts.size(), 3u);
    EXPECT_TRUE(is_null_literal(parts[2])) << parts[2]->to_string();
    auto const input_types = project->children_unsafe()[0]->data_types();
    EXPECT_EQ(parts[2]->data_type(input_types).id(), type) << then;
    EXPECT_EQ(result->data_type(input_types).id(), type) << then;
  }
  gqe::substrait_parser parser(&catalog, &opms);
  auto const mixed = R"({"ifThen": {"ifs": [{"if": {"literal": {"boolean": true}}, "then": )" +
                     std::string(key) + R"(}, {"if": {"literal": {"boolean": false}}, "then": )" +
                     name + "}]}}";
  EXPECT_THROW(static_cast<void>(parser.from_json(project_plan("is_null", mixed))),
               std::invalid_argument);
}

/**
 * @brief `SELECT l_orderkey FROM lineitem WHERE <filter>` with the filter in the ReadRel over the
 * full base schema, l_comment included (the TPC-H test catalog omits it). Extension function 0 is
 * `is_null`, 1 is `nullif`, 2 is `lt`.
 */
std::string lineitem_read_plan(std::string const& filter)
{
  return R"({"extensions": [{"extensionFunction": {"name": "is_null"}},
    {"extensionFunction": {"functionAnchor": 1, "name": "nullif"}},
    {"extensionFunction": {"functionAnchor": 2, "name": "lt"}}],
  "relations": [{"root": {"input": {"read": {
    "baseSchema": {"names": ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
      "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus", "l_shipdate",
      "l_commitdate", "l_receiptdate", "l_shipinstruct", "l_shipmode", "l_comment"]},
    "filter": )" +
         filter + R"(,
    "namedTable": {"names": ["lineitem"]},
    "projection": {"select": {"structItems": [{}]}}}},
    "names": ["l_orderkey"]}}]})";
}

/** @brief A function argument referencing base-schema column `field`. */
std::string field_argument(int field)
{
  return R"({"value": {"selection": {"directReference": {"structField": {"field": )" +
         std::to_string(field) + R"(}}, "rootReference": {}}}})";
}

/**
 * F17 r2 (Codex F17 r1 #1): a ReadRel filter resolves only the base-schema columns that a typed
 * expression references. A filter without nullif resolves none (l_comment, absent from the
 * catalog, is never looked up); a nullif of l_quantity (ordinal 4) or l_shipmode (ordinal 14) is
 * typed from the catalog at its base-schema ordinal.
 */
TEST_F(SubstraitAggregateTest, ReadFiltersResolveOnlyTheTypedColumns)
{
  ASSERT_ANY_THROW(static_cast<void>(catalog.column_type("lineitem", "l_comment")));
  {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const filter = R"({"scalarFunction": {"functionReference": 2, "arguments": [)" +
                        field_argument(4) + ", " + literal(R"({"i32": 24})") +
                        R"(], "outputType": {"bool": {"nullability": "NULLABILITY_NULLABLE"}}}})";
    EXPECT_EQ(parser.from_json(lineitem_read_plan(filter)).size(), 1u);
  }
  for (auto const& [field, other, column] :
       {std::tuple<int, std::string, std::string>{4, R"({"i32": 0})", "l_quantity"},
        std::tuple<int, std::string, std::string>{14, R"({"string": "AIR"})", "l_shipmode"}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const nullif =
      R"({"value": {"scalarFunction": {"functionReference": 1, "arguments": [)" +
      field_argument(field) + ", " + literal(other) +
      R"(], "outputType": {"string": {"nullability": "NULLABILITY_NULLABLE"}}}}})";
    auto const filter = R"({"scalarFunction": {"arguments": [)" + nullif +
                        R"(], "outputType": {"bool": {"nullability": "NULLABILITY_REQUIRED"}}}})";
    auto const queries = parser.from_json(lineitem_read_plan(filter));
    ASSERT_EQ(queries.size(), 1u) << column;
    auto const* read = dynamic_cast<gqe::logical::read_relation const*>(queries[0].relation.get());
    ASSERT_NE(read, nullptr) << column;
    auto const* is_null = read->partial_filter_unsafe();
    ASSERT_NE(is_null, nullptr) << column;
    ASSERT_EQ(is_null->children().size(), 1u) << is_null->to_string();
    auto const parts = nullif_parts(is_null->children()[0]);
    ASSERT_EQ(parts.size(), 3u) << column;
    // Only the referenced column carries a type; its NULL has the catalog type.
    std::vector<cudf::data_type> types(16);
    types[static_cast<std::size_t>(field)] = catalog.column_type("lineitem", column);
    EXPECT_EQ(parts[1]->data_type(types), types[static_cast<std::size_t>(field)]) << column;
  }
}

/** F17: a `nullif` of a type without a GQE NULL literal (BOOL8) fails loudly. */
TEST_F(SubstraitAggregateTest, NullIfWithoutANullLiteralIsRejected)
{
  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_THROW(static_cast<void>(parser.from_json(project_plan(
                 "nullif",
                 call(literal(R"({"boolean": true})") + ", " + literal(R"({"boolean": false})"),
                      R"({"bool": {"nullability": "NULLABILITY_NULLABLE"}})")))),
               std::invalid_argument);
}

TEST_F(SubstraitAggregateTest, NullScalarFunctionParametersAreRejected)
{
  // SQL returns NULL for `SUBSTRING(s, 1, NULL)` and `ROUND(x, NULL)`, which a parameter baked
  // into the GQE expression cannot express. The placeholder value of the NULL must not be used.
  auto const null_i64 = literal(R"({"null": {"i64": {"nullability": "NULLABILITY_NULLABLE"}}})");
  auto const null_i32 = literal(R"({"null": {"i32": {"nullability": "NULLABILITY_NULLABLE"}}})");
  for (auto const& [function, expression] :
       {std::pair<std::string, std::string>{
          "substring",
          call(name_argument + ", " + literal(R"({"i64": "1"})") + ", " + null_i64,
               nullable_string)},
        std::pair<std::string, std::string>{"round",
                                            call(key_argument + ", " + null_i32, nullable_i64)}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    try {
      static_cast<void>(parser.from_json(project_plan(function, expression)));
      ADD_FAILURE() << "a NULL parameter was parsed: " << expression;
    } catch (std::invalid_argument const& error) {
      EXPECT_EQ(std::string(error.what()),
                "SubstraitParser does not support a NULL literal as a scalar function parameter");
    }
  }
}

TEST_F(SubstraitAggregateTest, LikeWithoutEscapeIsParsed)
{
  // The producer encodes `n_name LIKE '%A%'` (no ESCAPE clause) with a NULL escape argument, as in
  // ClickBench q20 to q23 and Prod-DS query_13, query_64 and query_65.
  auto const expression =
    call(name_argument + ", " + literal(R"({"string": "%A%"})") + ", " +
           literal(R"({"null": {"string": {"nullability": "NULLABILITY_NULLABLE"}}})"),
         R"({"bool": {"nullability": "NULLABILITY_NULLABLE"}})");
  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_EQ(parser.from_json(project_plan("like", expression)).size(), 1u);
}

TEST_F(SubstraitAggregateTest, TinyintCaseBranchesHaveOneType)
{
  // `CASE WHEN ... THEN NULL ELSE CAST(1 AS TINYINT) END`: both literals are INT8.
  auto const expression = R"({"ifThen": {
    "ifs": [{"if": {"literal": {"boolean": true}},
             "then": {"literal": {"null": {"i8": {"nullability": "NULLABILITY_NULLABLE"}}}}}],
    "else": {"literal": {"i8": 1}}}})";
  gqe::substrait_parser parser(&catalog, &opms);
  auto const parsed = parser.from_json(project_plan("unused", expression));
  ASSERT_EQ(parsed.size(), 1u);
  auto const types = parsed[0].relation->data_types();
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0], cudf::data_type{cudf::type_id::INT8});
  auto const* project =
    dynamic_cast<gqe::logical::project_relation const*>(parsed[0].relation.get());
  ASSERT_NE(project, nullptr);
  auto const branches = project->output_expressions_unsafe()[0]->children();
  ASSERT_EQ(branches.size(), 3u);
  EXPECT_EQ(branches[1]->data_type({}), branches[2]->data_type({}));
}

TEST_F(SubstraitAggregateTest, NullFetchCountIsAllAndNullOffsetIsZero)
{
  // DuckDB 1.5.6 returns 2, 3 for `SELECT k FROM t ORDER BY k LIMIT CAST(NULL AS BIGINT) OFFSET 1`
  // over 1, 2, 3, and 1, 2 for `LIMIT 2 OFFSET CAST(NULL AS BIGINT)`. The placeholder value 0 of a
  // NULL count would return no rows.
  for (auto const& [offset, count, expected_offset, expected_count] :
       {std::tuple<std::string, std::string, int64_t, int64_t>{
          R"({"i64": "1"})", null_i64_literal, 1, -1},
        std::tuple<std::string, std::string, int64_t, int64_t>{
          null_i64_literal, R"({"i64": "2"})", 0, 2},
        std::tuple<std::string, std::string, int64_t, int64_t>{
          null_i64_literal, null_i64_literal, 0, -1}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const parsed = parser.from_json(fetch_plan(offset, count));
    ASSERT_EQ(parsed.size(), 1u);
    auto const* fetch = dynamic_cast<gqe::logical::fetch_relation const*>(parsed[0].relation.get());
    ASSERT_NE(fetch, nullptr);
    EXPECT_EQ(fetch->offset(), expected_offset) << offset;
    EXPECT_EQ(fetch->count(), expected_count) << count;
  }
}

TEST_F(SubstraitAggregateTest, UnsignedLiteralsKeepTheirValue)
{
  // DataFusion encodes UINT8 255 as i8 255 with type variation 1. It is INT32 255, not INT8 -1,
  // and an unsigned NULL of the same type has the same width.
  auto const expression = R"({"ifThen": {
    "ifs": [{"if": {"literal": {"boolean": true}},
             "then": {"literal": {"null": {"i8": {"typeVariationReference": 1,
                                                  "nullability": "NULLABILITY_NULLABLE"}}}}}],
    "else": {"literal": {"i8": 255, "typeVariationReference": 1}}}})";
  gqe::substrait_parser parser(&catalog, &opms);
  auto const parsed = parser.from_json(project_plan("unused", expression));
  ASSERT_EQ(parsed.size(), 1u);
  auto const* project =
    dynamic_cast<gqe::logical::project_relation const*>(parsed[0].relation.get());
  ASSERT_NE(project, nullptr);
  auto const branches = project->output_expressions_unsafe()[0]->children();
  ASSERT_EQ(branches.size(), 3u);
  EXPECT_EQ(branches[1]->data_type({}), cudf::data_type{cudf::type_id::INT32});
  EXPECT_EQ(branches[2]->data_type({}), cudf::data_type{cudf::type_id::INT32});
  auto const* value = dynamic_cast<gqe::literal_expression<int32_t> const*>(branches[2]);
  ASSERT_NE(value, nullptr);
  EXPECT_EQ(value->value(), 255);
}

TEST_F(SubstraitAggregateTest, SubstringPositionsAreChecked)
{
  // DuckDB 1.5.6 returns 'bc' for SUBSTRING('abc', 2, 2147483647). The length is clamped so that
  // the zero-based start plus the length does not overflow cuDF's size type.
  {
    auto const expression = call(name_argument + ", " + literal(R"({"i64": "2"})") + ", " +
                                   literal(R"({"i64": "2147483647"})"),
                                 nullable_string);
    gqe::substrait_parser parser(&catalog, &opms);
    auto const parsed = parser.from_json(project_plan("substring", expression));
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(parsed[0].relation.get());
    ASSERT_NE(project, nullptr);
    auto const* substr =
      dynamic_cast<gqe::substr_expression const*>(project->output_expressions_unsafe()[0]);
    ASSERT_NE(substr, nullptr);
    EXPECT_EQ(substr->start(), 1);
    EXPECT_EQ(static_cast<int64_t>(substr->start()) + substr->length(),
              std::numeric_limits<cudf::size_type>::max());
  }
  // A start before 1 counts differently in SQL and is rejected.
  {
    auto const expression =
      call(name_argument + ", " + literal(R"({"i64": "0"})") + ", " + literal(R"({"i64": "2"})"),
           nullable_string);
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_THROW(static_cast<void>(parser.from_json(project_plan("substring", expression))),
                 std::invalid_argument);
  }
}

TEST_F(SubstraitAggregateTest, AbsIsParsedAsAUnaryOperation)
{
  // SELECT abs(n_nationkey) FROM nation
  gqe::substrait_parser parser(&catalog, &opms);
  auto const parsed = parser.from_json(project_plan("abs", call(key_argument, nullable_i64)));
  ASSERT_EQ(parsed.size(), 1u);
  auto const* project =
    dynamic_cast<gqe::logical::project_relation const*>(parsed[0].relation.get());
  ASSERT_NE(project, nullptr);
  auto const* abs =
    dynamic_cast<gqe::abs_expression const*>(project->output_expressions_unsafe()[0]);
  ASSERT_NE(abs, nullptr);
  EXPECT_EQ(abs->unary_operator(), cudf::unary_operator::ABS);
  auto const* input = dynamic_cast<gqe::column_reference_expression const*>(abs->children()[0]);
  ASSERT_NE(input, nullptr);
  EXPECT_EQ(input->column_idx(), 0);
  EXPECT_EQ(project->data_types(),
            (std::vector<cudf::data_type>{project->children_unsafe()[0]->data_types()[0]}));
}

namespace {

/**
 * @brief `SELECT <function>(n_nationkey) OVER (PARTITION BY n_regionkey) FROM nation`, in the shape
 * the datafusion-substrait 52.5.0 producer emits (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED
 * FOLLOWING).
 */
std::string window_plan(std::string const& function, std::string const& invocation)
{
  return project_plan(function,
                      R"({"windowFunction": {
    "arguments": [)" + key_argument +
                        R"(],
    "invocation": ")" + invocation +
                        R"(",
    "lowerBound": {"unbounded": {}},
    "upperBound": {"unbounded": {}},
    "boundsType": "BOUNDS_TYPE_ROWS",
    "outputType": {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
    "partitions": [{"selection": {"directReference": {"structField": {"field": 2}},
                                  "rootReference": {}}}]}})");
}

}  // namespace

TEST_F(SubstraitAggregateTest, AvgMinMaxWindowsAreParsed)
{
  for (auto const& [function, kind] :
       {std::pair<std::string, cudf::aggregation::Kind>{"avg", cudf::aggregation::Kind::MEAN},
        std::pair<std::string, cudf::aggregation::Kind>{"min", cudf::aggregation::Kind::MIN},
        std::pair<std::string, cudf::aggregation::Kind>{"max", cudf::aggregation::Kind::MAX}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const parsed = parser.from_json(window_plan(function, "AGGREGATION_INVOCATION_ALL"));
    ASSERT_EQ(parsed.size(), 1u);
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(parsed[0].relation.get());
    ASSERT_NE(project, nullptr) << function;
    auto const* window =
      dynamic_cast<gqe::logical::window_relation const*>(project->children_unsafe()[0]);
    ASSERT_NE(window, nullptr) << function;
    EXPECT_EQ(window->aggr_func(), kind) << function;
    EXPECT_EQ(window->partition_by_unsafe().size(), 1u) << function;
    EXPECT_TRUE(window->order_by_unsafe().empty()) << function;
  }
}

TEST_F(SubstraitAggregateTest, DistinctAvgWindowIsRejected)
{
  // The window relation has no distinct mode. MIN and MAX do not depend on duplicates.
  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_THROW(
    static_cast<void>(parser.from_json(window_plan("avg", "AGGREGATION_INVOCATION_DISTINCT"))),
    std::invalid_argument);
  // A parser registers the function anchors of each plan it reads, so the second plan needs its
  // own parser.
  gqe::substrait_parser max_parser(&catalog, &opms);
  auto const parsed = max_parser.from_json(window_plan("max", "AGGREGATION_INVOCATION_DISTINCT"));
  ASSERT_EQ(parsed.size(), 1u);
}

namespace {

/**
 * @brief The Substrait plans gqe-cli (DataFusion 52.5, datafusion-substrait 52.5.0) emits, over the
 * SF0.01 fixture schema, without the `extensionUrnReference` fields the pinned Substrait v0.66.1
 * proto does not know (gqe-cli serializes protobuf messages, not this JSON), for
 *   SELECT o_orderkey AS id, avg(o_custkey) OVER (PARTITION BY o_orderpriority) AS a FROM orders
 * (DataFusion casts the integer argument: `avg(CAST(o_custkey AS Float64))`; rejected, F4'a r3),
 *   SELECT o_orderkey AS id, avg(o_shippriority) OVER (PARTITION BY o_orderpriority) AS a FROM
 * orders
 * (`avg(CAST(o_shippriority AS Float64))` of an INTEGER) and
 *   SELECT o_orderkey AS id, min(o_custkey + 1) OVER (PARTITION BY o_orderstatus) AS lo,
 *     max(o_custkey) OVER (PARTITION BY o_shippriority + 1) AS hi FROM orders
 * (a computed MIN argument and the computed partition key `CAST(o_shippriority AS Int64) + 1`).
 */
std::string const integer_avg_window_plan =
  R"json({"extensions":[{"extensionFunction":{"extensionUriReference":4294967295,
"name":"avg"}}],"relations":[{"root":{"input":{"project":{"common":{"emit":{"outputMapping":[4,
5]}},"expressions":[{"selection":{"directReference":{"structField":{}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":3}},"rootReference":{}}}],"input":{"project":{"common":{"emit":{"outputMapping":[3,
4,5,6]}},"expressions":[{"selection":{"directReference":{"structField":{}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":2}},
"rootReference":{}}},{"windowFunction":{"arguments":[{"value":{"cast":{"failureBehavior":"FAILURE_BEHAVIOR_THROW_EXCEPTION",
"input":{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}},"type":{"fp64":{"nullability":"NULLABILITY_NULLABLE"}}}}}],
"boundsType":"BOUNDS_TYPE_ROWS","lowerBound":{"unbounded":{}},"partitions":[{"selection":{"directReference":{"structField":{"field":2}},
"rootReference":{}}}],"upperBound":{"unbounded":{}}}}],"input":{"read":{"baseSchema":{"names":["o_orderkey",
"o_custkey","o_orderstatus","o_totalprice","o_orderdate","o_orderpriority","o_clerk","o_shippriority",
"o_comment"],"struct":{"nullability":"NULLABILITY_REQUIRED","types":[{"i64":{"nullability":"NULLABILITY_NULLABLE"}},
{"i64":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}},
{"decimal":{"nullability":"NULLABILITY_NULLABLE","precision":15,"scale":2}},{"date":{"nullability":"NULLABILITY_NULLABLE"}},
{"string":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}},
{"i32":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}}]}},
"namedTable":{"names":["orders"]},"projection":{"select":{"structItems":[{},{"field":1},{"field":5}]}}}}}}}},
"names":["id","a"]}}],"version":{"minorNumber":77,"producer":"datafusion"}})json";
std::string const int32_avg_window_plan =
  R"json({"extensions":[{"extensionFunction":{"extensionUriReference":4294967295,
"name":"avg"}}],
"relations":[{"root":{"input":{"project":{"common":{"emit":{"outputMapping":[4,5]}},
"expressions":[{"selection":{"directReference":{"structField":{}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":3}},"rootReference":{}}}],
"input":{"project":{"common":{"emit":{"outputMapping":[3,4,5,6]}},
"expressions":[{"selection":{"directReference":{"structField":{}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":2}},"rootReference":{}}},
{"windowFunction":{"arguments":[{"value":{"cast":{"failureBehavior":"FAILURE_BEHAVIOR_THROW_EXCEPTION",
"input":{"selection":{"directReference":{"structField":{"field":2}},"rootReference":{}}},
"type":{"fp64":{"nullability":"NULLABILITY_NULLABLE"}}}}}],"boundsType":"BOUNDS_TYPE_ROWS",
"lowerBound":{"unbounded":{}},
"partitions":[{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}}],
"upperBound":{"unbounded":{}}}}],"input":{"read":{"baseSchema":{"names":["o_orderkey","o_custkey",
"o_orderstatus","o_totalprice","o_orderdate","o_orderpriority","o_clerk","o_shippriority",
"o_comment"],"struct":{"nullability":"NULLABILITY_REQUIRED",
"types":[{"i64":{"nullability":"NULLABILITY_NULLABLE"}},
{"i64":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}},
{"decimal":{"nullability":"NULLABILITY_NULLABLE","precision":15,"scale":2}},
{"date":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}},
{"string":{"nullability":"NULLABILITY_NULLABLE"}},{"i32":{"nullability":"NULLABILITY_NULLABLE"}},
{"string":{"nullability":"NULLABILITY_NULLABLE"}}]}},"namedTable":{"names":["orders"]},
"projection":{"select":{"structItems":[{},{"field":5},{"field":7}]}}}}}}}},"names":["id","a"]}}],
"version":{"minorNumber":77,"producer":"datafusion"}})json";

std::string const computed_operand_windows_plan =
  R"json({"extensions":[{"extensionFunction":{"extensionUriReference":4294967295,
"functionAnchor":1,"name":"add"}},{"extensionFunction":{"extensionUriReference":4294967295,
"name":"min"}},{"extensionFunction":{"extensionUriReference":4294967295,
"functionAnchor":2,"name":"max"}}],"relations":[{"root":{"input":{"project":{"common":{"emit":{"outputMapping":[5,
6,7]}},"expressions":[{"selection":{"directReference":{"structField":{}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":3}},"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":4}},
"rootReference":{}}}],"input":{"project":{"common":{"emit":{"outputMapping":[4,5,6,7,8]}},"expressions":[{"selection":{"directReference":{"structField":{}},
"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":2}},"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":3}},
"rootReference":{}}},{"windowFunction":{"arguments":[{"value":{"selection":{"directReference":{"structField":{"field":1}},
"rootReference":{}}}}],"boundsType":"BOUNDS_TYPE_ROWS","functionReference":2,"lowerBound":{"unbounded":{}},
"partitions":[{"scalarFunction":{"arguments":[{"value":{"cast":{"failureBehavior":"FAILURE_BEHAVIOR_THROW_EXCEPTION",
"input":{"selection":{"directReference":{"structField":{"field":2}},"rootReference":{}}},"type":{"i64":{"nullability":"NULLABILITY_NULLABLE"}}}}},
{"value":{"literal":{"i64":"1"}}}],"functionReference":1}}],"upperBound":{"unbounded":{}}}}],
"input":{"project":{"common":{"emit":{"outputMapping":[5,6,7,8]}},"expressions":[{"selection":{"directReference":{"structField":{}},
"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":3}},"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":4}},
"rootReference":{}}}],"input":{"project":{"common":{"emit":{"outputMapping":[4,5,6,7,8]}},"expressions":[{"selection":{"directReference":{"structField":{}},
"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":1}},"rootReference":{}}},
{"selection":{"directReference":{"structField":{"field":2}},"rootReference":{}}},{"selection":{"directReference":{"structField":{"field":3}},
"rootReference":{}}},{"windowFunction":{"arguments":[{"value":{"scalarFunction":{"arguments":[{"value":{"selection":{"directReference":{"structField":{"field":1}},
"rootReference":{}}}},{"value":{"literal":{"i64":"1"}}}],"functionReference":1}}}],"boundsType":"BOUNDS_TYPE_ROWS",
"lowerBound":{"unbounded":{}},"partitions":[{"selection":{"directReference":{"structField":{"field":2}},
"rootReference":{}}}],"upperBound":{"unbounded":{}}}}],"input":{"read":{"baseSchema":{"names":["o_orderkey",
"o_custkey","o_orderstatus","o_totalprice","o_orderdate","o_orderpriority","o_clerk","o_shippriority",
"o_comment"],"struct":{"nullability":"NULLABILITY_REQUIRED","types":[{"i64":{"nullability":"NULLABILITY_NULLABLE"}},
{"i64":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}},
{"decimal":{"nullability":"NULLABILITY_NULLABLE","precision":15,"scale":2}},{"date":{"nullability":"NULLABILITY_NULLABLE"}},
{"string":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}},
{"i32":{"nullability":"NULLABILITY_NULLABLE"}},{"string":{"nullability":"NULLABILITY_NULLABLE"}}]}},
"namedTable":{"names":["orders"]},"projection":{"select":{"structItems":[{},{"field":1},{"field":2},
{"field":7}]}}}}}}}}}}}},"names":["id","lo","hi"]}}],"version":{"minorNumber":77,"producer":"datafusion"}})json";

/** @brief Table provider that resolves every table to an unread Parquet file list. */
class unread_table_provider final : public gqe::storage::table_provider {
 public:
  [[nodiscard]] std::shared_ptr<gqe::storage::table> get_table(
    std::string_view /*table_name*/) const override
  {
    return std::make_shared<gqe::storage::parquet_table>(
      std::vector<std::string>{"unused.parquet"});
  }
};

/** @brief Collect the concatenate aggregates of `relation` and its descendants. */
void collect_aggregates(gqe::physical::relation const* relation,
                        std::vector<gqe::physical::concatenate_aggregate_relation const*>& out,
                        std::unordered_set<gqe::physical::relation const*>& visited)
{
  // The plan is a DAG: a window's input feeds both its aggregate and its join. Visit each
  // relation once.
  if (!visited.insert(relation).second) { return; }
  if (auto const* aggregate =
        dynamic_cast<gqe::physical::concatenate_aggregate_relation const*>(relation)) {
    out.push_back(aggregate);
  }
  for (auto const* child : relation->children_unsafe()) {
    collect_aggregates(child, out, visited);
  }
}

}  // namespace

// Partition-only windows lower to an aggregate and a join, whose QEP tasks read bare column
// references (physical_qep_transformation.cpp). DataFusion's integer AVG casts its argument, and
// window arguments and partition keys can be computed; plan_window materializes them in a project
// first, so the real plans lower to QEP (Codex F4'a r1).
TEST_F(SubstraitAggregateTest, PartitionWindowsWithComputedOperandsLowerToQep)
{
  unread_table_provider const provider;
  for (auto const* plan : {&int32_avg_window_plan, &computed_operand_windows_plan}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const parsed = parser.from_json(*plan);
    ASSERT_EQ(parsed.size(), 1u);
    gqe::physical_plan_builder builder(&catalog, &opms);
    auto const physical = builder.build(parsed[0].relation.get());

    std::vector<gqe::physical::concatenate_aggregate_relation const*> aggregates;
    std::unordered_set<gqe::physical::relation const*> visited;
    collect_aggregates(physical.get(), aggregates, visited);
    EXPECT_EQ(aggregates.size(), plan == &int32_avg_window_plan ? 1u : 2u);
    for (auto const* aggregate : aggregates) {
      for (auto const* key : aggregate->keys_unsafe()) {
        EXPECT_EQ(key->type(), gqe::expression::expression_type::column_reference)
          << key->to_string();
      }
      for (auto const& [kind, value] : aggregate->values_unsafe()) {
        EXPECT_EQ(value->type(), gqe::expression::expression_type::column_reference)
          << value->to_string();
      }
    }

    auto const identified = gqe::physical::make_identified_plan(physical);
    EXPECT_NO_THROW(std::ignore =
                      gqe::qep::physical_qep_transformation(identified, &provider, opms));
  }
}

// DataFusion casts a BIGINT AVG argument to FLOAT64, which rounds above 2^53; plan_window rejects
// such an AVG window instead of returning a rounded average (Codex F4'a r2). The parser takes
// column types from the catalog, where TPC-H's o_custkey is INT32, so the plan reads a table whose
// o_custkey is a real INT64 column (Codex policies r1).
TEST_F(SubstraitAggregateTest, AvgWindowsOverInt64AreRejected)
{
  catalog.register_table("bigint_orders",
                         {{"o_orderkey", cudf::data_type(cudf::type_id::INT64)},
                          {"o_custkey", cudf::data_type(cudf::type_id::INT64)},
                          {"o_orderpriority", cudf::data_type(cudf::type_id::STRING)}},
                         gqe::storage_kind::parquet_file{{"/bigint_orders"}},
                         gqe::partitioning_schema_kind::automatic{});
  std::string plan               = integer_avg_window_plan;
  std::string const orders_table = R"("namedTable":{"names":["orders"]})";
  auto const table_at            = plan.find(orders_table);
  ASSERT_NE(table_at, std::string::npos);
  plan.replace(table_at, orders_table.size(), R"("namedTable":{"names":["bigint_orders"]})");

  gqe::substrait_parser parser(&catalog, &opms);
  auto const parsed = parser.from_json(plan);
  ASSERT_EQ(parsed.size(), 1u);

  // The AVG argument is CAST(o_custkey AS DOUBLE) over the INT64 column.
  std::vector<gqe::logical::relation*> pending{parsed[0].relation.get()};
  gqe::logical::window_relation const* window = nullptr;
  while (!pending.empty() && window == nullptr) {
    auto* const relation = pending.back();
    pending.pop_back();
    window = dynamic_cast<gqe::logical::window_relation const*>(relation);
    for (auto* child : relation->children_unsafe()) {
      pending.push_back(child);
    }
  }
  ASSERT_NE(window, nullptr);
  EXPECT_EQ(window->aggr_func(), cudf::aggregation::Kind::MEAN);
  ASSERT_EQ(window->arguments_unsafe().size(), 1u);
  auto const* argument = window->arguments_unsafe()[0];
  ASSERT_EQ(argument->type(), gqe::expression::expression_type::cast) << argument->to_string();
  auto const input_types = window->children_unsafe()[0]->data_types();
  EXPECT_EQ(argument->children()[0]->data_type(input_types).id(), cudf::type_id::INT64)
    << argument->to_string();
  EXPECT_EQ(argument->data_type(input_types).id(), cudf::type_id::FLOAT64);

  gqe::physical_plan_builder builder(&catalog, &opms);
  try {
    std::ignore = builder.build(parsed[0].relation.get());
    ADD_FAILURE() << "an AVG window over a BIGINT was planned";
  } catch (std::invalid_argument const& error) {
    EXPECT_NE(std::string(error.what()).find("AVG window over a 64-bit integer"), std::string::npos)
      << error.what();
  }
}

namespace {

/**
 * @brief `SELECT count(<arguments>) OVER (<partitions> <sorts> <frame>) FROM nation`: a window
 * expression as gqe-cli emits it (no output type, no invocation unless `invocation` is given) in
 * a project whose extension function 0 is `count`.
 */
std::string count_window_plan(std::string const& arguments,
                              std::string const& partitions,
                              std::string const& sorts,
                              std::string const& lower_bound,
                              std::string const& invocation = "")
{
  return project_plan(
    "count",
    R"({"windowFunction": {"arguments": [)" + arguments + R"(], "partitions": [)" + partitions +
      R"(], "sorts": [)" + sorts + R"(], )" +
      (invocation.empty() ? std::string() : R"("invocation": ")" + invocation + R"(", )") +
      R"("boundsType": "BOUNDS_TYPE_ROWS", "lowerBound": )" + lower_bound +
      R"(, "upperBound": {"unbounded": {}}}})");
}

std::string const count_one_argument = R"({"value": {"literal": {"i64": "1"}}})";
std::string const regionkey_and_name_partition =
  R"({"selection": {"directReference": {"structField": {"field": 2}}, "rootReference": {}}},
     {"selection": {"directReference": {"structField": {"field": 1}}, "rootReference": {}}})";

/** @brief The window relation below the root project of `relation`. */
gqe::logical::window_relation const* root_window(gqe::logical::relation* relation)
{
  auto const* project = dynamic_cast<gqe::logical::project_relation const*>(relation);
  if (project == nullptr) { return nullptr; }
  return dynamic_cast<gqe::logical::window_relation const*>(project->children_unsafe()[0]);
}

}  // namespace

/**
 * b093: F43c's tie check (rust/gqe-cli/src/stddev_checks.rs, `tie_checked`) is
 * `count(*) OVER (PARTITION BY <exact sort keys>)`, which gqe-cli emits exactly as below (one
 * INT64 literal 1, the partition keys, ROWS UNBOUNDED PRECEDING to UNBOUNDED FOLLOWING; pinned by
 * `the_tie_check_is_a_partitioned_count_window` in rust/gqe-cli/tests/stddev_checks.rs). The
 * parser rejected every `count` window, so build-093 failed each tie-checked query with
 * "SubstraitParser cannot parse aggr/window function \"count\"". A partition-only count is the
 * row count (COUNT_ALL) of its partition, a BIGINT as in DuckDB 1.5.6 and DataFusion; plan_window
 * lowers it to an aggregate and a join back on the partition keys (NULL keys form one partition),
 * whose QEP tasks read bare columns.
 */
TEST_F(SubstraitAggregateTest, TieCheckCountWindowLowersToQep)
{
  gqe::substrait_parser parser(&catalog, &opms);
  auto const parsed = parser.from_json(
    count_window_plan(count_one_argument, regionkey_and_name_partition, "", unbounded_bound));
  ASSERT_EQ(parsed.size(), 1u);
  auto const* window = root_window(parsed[0].relation.get());
  ASSERT_NE(window, nullptr);
  EXPECT_EQ(window->aggr_func(), cudf::aggregation::Kind::COUNT_ALL);
  EXPECT_EQ(window->partition_by_unsafe().size(), 2u);
  EXPECT_TRUE(window->order_by_unsafe().empty());
  EXPECT_EQ(window->data_types().back(), cudf::data_type(cudf::type_id::INT64));

  gqe::physical_plan_builder builder(&catalog, &opms);
  auto const physical = builder.build(parsed[0].relation.get());
  EXPECT_EQ(physical->output_data_types().back(), cudf::data_type(cudf::type_id::INT64));
  std::vector<gqe::physical::concatenate_aggregate_relation const*> aggregates;
  std::unordered_set<gqe::physical::relation const*> visited;
  collect_aggregates(physical.get(), aggregates, visited);
  ASSERT_EQ(aggregates.size(), 1u);
  ASSERT_EQ(aggregates[0]->values_unsafe().size(), 1u);
  EXPECT_EQ(aggregates[0]->values_unsafe()[0].first, cudf::aggregation::Kind::COUNT_ALL);
  for (auto const* key : aggregates[0]->keys_unsafe()) {
    EXPECT_EQ(key->type(), gqe::expression::expression_type::column_reference) << key->to_string();
  }
  EXPECT_EQ(aggregates[0]->values_unsafe()[0].second->type(),
            gqe::expression::expression_type::column_reference);

  unread_table_provider const provider;
  auto const identified = gqe::physical::make_identified_plan(physical);
  EXPECT_NO_THROW(std::ignore = gqe::qep::physical_qep_transformation(identified, &provider, opms));
}

/**
 * b093: the other partition-only counts, as the `count` aggregate reads them: no argument or a
 * non-null literal counts every row (COUNT_ALL), a column or a NULL literal counts the non-null
 * values (COUNT_VALID); each is a BIGINT.
 */
TEST_F(SubstraitAggregateTest, PartitionedCountWindowsAreParsedAsTheCountAggregate)
{
  for (auto const& [arguments, kind] : {
         std::pair<std::string, cudf::aggregation::Kind>{"", cudf::aggregation::Kind::COUNT_ALL},
         std::pair<std::string, cudf::aggregation::Kind>{literal(R"({"i32": 7})"),
                                                         cudf::aggregation::Kind::COUNT_ALL},
         std::pair<std::string, cudf::aggregation::Kind>{name_argument,
                                                         cudf::aggregation::Kind::COUNT_VALID},
         std::pair<std::string, cudf::aggregation::Kind>{literal(null_i64_literal),
                                                         cudf::aggregation::Kind::COUNT_VALID},
       }) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const parsed =
      parser.from_json(count_window_plan(arguments, regionkey_partition, "", unbounded_bound));
    ASSERT_EQ(parsed.size(), 1u) << arguments;
    auto const* window = root_window(parsed[0].relation.get());
    ASSERT_NE(window, nullptr) << arguments;
    EXPECT_EQ(window->aggr_func(), kind) << arguments;
    EXPECT_EQ(window->data_types().back(), cudf::data_type(cudf::type_id::INT64)) << arguments;

    gqe::physical_plan_builder builder(&catalog, &opms);
    auto const physical = builder.build(parsed[0].relation.get());
    EXPECT_EQ(physical->output_data_types().back(), cudf::data_type(cudf::type_id::INT64))
      << arguments;
    std::vector<gqe::physical::concatenate_aggregate_relation const*> aggregates;
    std::unordered_set<gqe::physical::relation const*> visited;
    collect_aggregates(physical.get(), aggregates, visited);
    ASSERT_EQ(aggregates.size(), 1u) << arguments;
    EXPECT_EQ(aggregates[0]->values_unsafe()[0].first, kind) << arguments;
  }
}

/**
 * b093: a running or ordered count, a count over the whole input (`OVER ()`, no partition
 * branch in plan_window), a bounded frame and `COUNT(DISTINCT x) OVER (...)` (the window relation
 * has no distinct mode) stay rejected, with one message.
 */
TEST_F(SubstraitAggregateTest, OtherCountWindowsAreRejected)
{
  std::string const bounded = R"({"preceding": {"offset": "1"}})";
  for (auto const& plan :
       {count_window_plan(count_one_argument, regionkey_partition, descending_nationkey,
                          unbounded_bound),
        count_window_plan(count_one_argument, "", "", unbounded_bound),
        count_window_plan(count_one_argument, regionkey_partition, "", bounded),
        count_window_plan(name_argument, regionkey_partition, "", unbounded_bound,
                          "AGGREGATION_INVOCATION_DISTINCT"),
        count_window_plan(name_argument + ", " + name_argument, regionkey_partition, "",
                          unbounded_bound)}) {
    gqe::substrait_parser parser(&catalog, &opms);
    try {
      static_cast<void>(parser.from_json(plan));
      ADD_FAILURE() << "a count window was parsed: " << plan;
    } catch (std::invalid_argument const& error) {
      EXPECT_EQ(std::string(error.what()),
                "SubstraitParser supports window function \"count\" only with at most one "
                "argument, a PARTITION BY, no ORDER BY, no DISTINCT and the whole partition as "
                "its frame")
        << plan;
    }
  }
}

namespace {

/**
 * @brief `SELECT * FROM nation ORDER BY n_nationkey <direction>, ...` with one sort field per
 * direction, in the shape the datafusion-substrait 52.5.0 producer emits.
 */
std::string sort_plan(std::vector<std::string> const& directions)
{
  std::string sorts;
  for (auto const& direction : directions) {
    if (!sorts.empty()) { sorts += ", "; }
    sorts += R"({"direction": ")" + direction +
             R"(", "expr": {"selection": {"directReference": {"structField": {}},
                                          "rootReference": {}}}})";
  }
  return R"({"relations": [{"root": {"input": {"sort": {
    "sorts": [)" +
         sorts + R"(],
    "input": {"read": {
      "baseSchema": {"names": ["n_nationkey", "n_name", "n_regionkey"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["nation"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}, {"field": 2}]}}}}}},
    "names": ["n_nationkey", "n_name", "n_regionkey"]}}]})";
}

/** @brief The sort relation at or right below the root of `relation`. */
gqe::logical::sort_relation const* sort_of(gqe::logical::relation const* relation)
{
  if (auto const* sort = dynamic_cast<gqe::logical::sort_relation const*>(relation)) {
    return sort;
  }
  auto const children = relation->children_unsafe();
  return children.empty() ? nullptr
                          : dynamic_cast<gqe::logical::sort_relation const*>(children[0]);
}

}  // namespace

// review-gcf-f32 r2 (Codex r1): a Substrait sort direction names the SQL placement of NULLs
// (NULLS FIRST: NULLs come first in the output). cuDF's null order says whether a NULL compares
// below (BEFORE) or above (AFTER) every value, and DESCENDING reverses that comparison, so a
// descending key that puts NULLs first needs AFTER. The sort relation holds cuDF's order (as the
// physical sort, merge sort and top-k pass it to cuDF); before r2 the parser passed the placement,
// and a DESC NULLS LAST key sorted NULLs first.
TEST_F(SubstraitAggregateTest, SortRelationsTranslateNullPlacements)
{
  gqe::substrait_parser parser(&catalog, &opms);
  auto const parsed = parser.from_json(sort_plan({"SORT_DIRECTION_ASC_NULLS_FIRST",
                                                  "SORT_DIRECTION_ASC_NULLS_LAST",
                                                  "SORT_DIRECTION_DESC_NULLS_FIRST",
                                                  "SORT_DIRECTION_DESC_NULLS_LAST"}));
  ASSERT_EQ(parsed.size(), 1u);
  auto const* sort = sort_of(parsed[0].relation.get());
  ASSERT_NE(sort, nullptr);
  EXPECT_EQ(sort->column_orders(),
            (std::vector<cudf::order>{cudf::order::ASCENDING,
                                      cudf::order::ASCENDING,
                                      cudf::order::DESCENDING,
                                      cudf::order::DESCENDING}));
  EXPECT_EQ(sort->null_orders(),
            (std::vector<cudf::null_order>{cudf::null_order::BEFORE,
                                           cudf::null_order::AFTER,
                                           cudf::null_order::AFTER,
                                           cudf::null_order::BEFORE}));
}

namespace {

/**
 * @brief `SELECT <expression> FROM orders` over (o_orderkey BIGINT, o_orderdate DATE), with the
 * scalar function `function` as extension function 0, in the shape the datafusion-substrait
 * 52.5.0 producer emits.
 */
std::string orders_project_plan(std::string const& function, std::string const& expression)
{
  return R"({"extensions": [{"extensionFunction": {"name": ")" + function + R"("}}],
  "relations": [{"root": {"input": {"project": {
    "common": {"emit": {"outputMapping": [2]}},
    "expressions": [)" +
         expression + R"(],
    "input": {"read": {
      "baseSchema": {"names": ["o_orderkey", "o_orderdate"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"date": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["orders"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}]}}}}}},
    "names": ["e"]}}]})";
}

std::string const orderdate_argument =
  R"({"value": {"selection": {"directReference": {"structField": {"field": 1}},
                              "rootReference": {}}}})";
std::string const orderkey_argument =
  R"({"value": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}}})";
std::string const nullable_date = R"({"date": {"nullability": "NULLABILITY_NULLABLE"}})";

}  // namespace

// F43e (gqe-cli `date_diff.rs`): `gqe_date_diff_days(a, b)` is DuckDB's DATE - DATE, BIGINT
// (INT64), of a DATE column and a DATE literal in either order; another arity or a non-DATE input
// is rejected.
TEST_F(SubstraitAggregateTest, DateDiffDaysIsBigint)
{
  std::string const date_literal = R"({"value": {"literal": {"date": 8401}}})";
  std::string const i64 = R"({"i64": {"nullability": "NULLABILITY_NULLABLE"}})";
  for (auto const& arguments :
       {orderdate_argument + ", " + date_literal, date_literal + ", " + orderdate_argument}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries =
      parser.from_json(orders_project_plan("gqe_date_diff_days", call(arguments, i64)));
    ASSERT_EQ(queries.size(), 1u) << arguments;
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
    ASSERT_NE(project, nullptr);
    EXPECT_EQ(project->data_types(),
              std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64)})
      << arguments;
    auto const* diff = project->output_expressions_unsafe().front();
    EXPECT_NE(dynamic_cast<gqe::date_diff_days_expression const*>(diff), nullptr)
      << diff->to_string();
    EXPECT_EQ(diff->children().size(), 2u);
  }
  for (auto const& arguments : {orderdate_argument,
                                orderdate_argument + ", " + orderdate_argument + ", " +
                                  orderdate_argument,
                                orderkey_argument + ", " + orderdate_argument}) {
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_ANY_THROW({
      auto const queries =
        parser.from_json(orders_project_plan("gqe_date_diff_days", call(arguments, i64)));
      static_cast<void>(queries.at(0).relation->data_types());
    }) << arguments;
  }
}

// F33 (gqe-cli `date_days.rs`): `gqe_date_add_days(d, n)` is DuckDB's DATE + INTEGER for a DATE
// column d and a literal day count n (INT32 or INT64), |n| <= 106751; its type is the DATE's
// (TIMESTAMP_DAYS). Before F33 the parser knew no such function (query_87 reached it as an
// interval literal: "SubstraitParser cannot parse literal expression with type 36").
TEST_F(SubstraitAggregateTest, DateAddDaysCarriesItsDayCount)
{
  for (auto const& [count, text] : {std::pair<std::string, std::string>{R"({"i32": 5})", "5"},
                                    std::pair<std::string, std::string>{R"({"i64": "-5"})", "-5"},
                                    std::pair<std::string, std::string>{R"({"i32": 106751})",
                                                                        "106751"},
                                    std::pair<std::string, std::string>{R"({"i64": "-106751"})",
                                                                        "-106751"}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(orders_project_plan(
      "gqe_date_add_days", call(orderdate_argument + ", " + literal(count), nullable_date)));
    ASSERT_EQ(queries.size(), 1u) << count;
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries[0].relation.get());
    ASSERT_NE(project, nullptr);
    EXPECT_EQ(project->data_types(),
              std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::TIMESTAMP_DAYS)})
      << count;
    auto const* shift = project->output_expressions_unsafe().front();
    EXPECT_EQ(shift->type(), gqe::expression::expression_type::scalar_function);
    EXPECT_EQ(shift->children().size(), 1u);
    EXPECT_NE(shift->to_string().find("date_add_days("), std::string::npos) << shift->to_string();
    EXPECT_NE(shift->to_string().find(", " + text + ")"), std::string::npos) << shift->to_string();
  }
  // A non-literal or out-of-range count, another arity, or a non-DATE input is rejected.
  for (auto const& arguments :
       {orderdate_argument + ", " + orderkey_argument,
        orderdate_argument + ", " + literal(R"({"i32": 106752})"),
        orderdate_argument + ", " + literal(R"({"i64": "-106752"})"),
        orderdate_argument + ", " + literal(null_i64_literal),
        orderdate_argument,
        orderdate_argument + ", " + literal(R"({"i32": 5})") + ", " + literal(R"({"i32": 5})"),
        orderkey_argument + ", " + literal(R"({"i32": 5})")}) {
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_ANY_THROW({
      auto const queries = parser.from_json(
        orders_project_plan("gqe_date_add_days", call(arguments, nullable_date)));
      static_cast<void>(queries.at(0).relation->data_types());
    }) << arguments;
  }
}

// F43c (gqe-cli `stddev_checks.rs`): `gqe_margin_check(x, n, mean, sd, c, m)` of a DOUBLE x, its
// group's BIGINT row count n and DOUBLE mean and sd, with DOUBLE literals c and m in [2^-48, 1),
// and `gqe_tie_check(n)` of a BIGINT n, keep their type and carry c and m as parameters. Another
// arity (the three arguments of F43c r0 among them), a non-literal or NULL c or m, a margin
// outside [2^-48, 1) and wrong input types are rejected. The catalog's TPC-H keys are INT32: the
// row count is `CAST(o_orderkey AS BIGINT)` (a COUNT in the plans of gqe-cli), and o_orderkey
// itself is rejected as n.
TEST_F(SubstraitAggregateTest, StddevChecksCarryTheirLiteralAndMargin)
{
  using kind                     = gqe::scalar_function_expression::function_kind;
  std::string const fp64         = R"({"fp64": {"nullability": "NULLABILITY_NULLABLE"}})";
  std::string const key_as_float = R"({"value": {"cast": {"type": )" + fp64 + R"(,
    "input": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}},
    "failureBehavior": "FAILURE_BEHAVIOR_THROW_EXCEPTION"}}})";
  std::string const key_as_int64 = R"({"value": {"cast": {"type": )" + nullable_i64 + R"(,
    "input": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}},
    "failureBehavior": "FAILURE_BEHAVIOR_THROW_EXCEPTION"}}})";
  auto const fp64_literal        = [](std::string const& v) {
    return literal(R"({"fp64": )" + v + "}");
  };
  auto const parse = [this](std::string const& function, std::string const& expression) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(orders_project_plan(function, expression));
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries.at(0).relation.get());
    if (project == nullptr) { throw std::runtime_error("not a projection"); }
    std::ignore = project->data_types();
    return project->output_expressions_unsafe().front()->clone();
  };
  // x, n, mean, sd
  std::string const group = key_as_float + ", " + key_as_int64 + ", " + key_as_float + ", " +
                            key_as_float + ", ";

  auto const margin = parse(
    "gqe_margin_check", call(group + fp64_literal("-2.5") + ", " + fp64_literal("1e-09"), fp64));
  auto const* check = dynamic_cast<gqe::stddev_check_expression const*>(margin.get());
  ASSERT_NE(check, nullptr) << margin->to_string();
  EXPECT_EQ(check->fn_kind(), kind::margin_check);
  EXPECT_EQ(check->literal(), -2.5);
  EXPECT_EQ(check->margin(), 1e-9);
  EXPECT_EQ(check->children().size(), 4u);
  EXPECT_EQ(check->data_type({cudf::data_type(cudf::type_id::INT64)}).id(),
            cudf::type_id::FLOAT64);

  auto const tie = parse("gqe_tie_check", call(key_as_int64, nullable_i64));
  auto const* tie_check = dynamic_cast<gqe::stddev_check_expression const*>(tie.get());
  ASSERT_NE(tie_check, nullptr) << tie->to_string();
  EXPECT_EQ(tie_check->fn_kind(), kind::tie_check);
  EXPECT_EQ(tie_check->data_type({cudf::data_type(cudf::type_id::INT64)}).id(),
            cudf::type_id::INT64);

  for (auto const& arguments :
       {key_as_float + ", " + fp64_literal("2.0") + ", " + fp64_literal("1e-09"),
        group + fp64_literal("2.0"),
        group + orderkey_argument + ", " + fp64_literal("1e-09"),
        group + fp64_literal("2.0") + ", " + literal(R"({"null": )" + fp64 + "}"),
        group + fp64_literal("2.0") + ", " + fp64_literal("0.0"),
        group + fp64_literal("2.0") + ", " + fp64_literal("1e-15"),
        group + fp64_literal("2.0") + ", " + fp64_literal("1.0"),
        orderkey_argument + ", " + orderkey_argument + ", " + key_as_float + ", " + key_as_float +
          ", " + fp64_literal("2.0") + ", " + fp64_literal("1e-09"),
        key_as_float + ", " + key_as_float + ", " + key_as_float + ", " + key_as_float + ", " +
          fp64_literal("2.0") + ", " + fp64_literal("1e-09"),
        key_as_float + ", " + orderkey_argument + ", " + orderkey_argument + ", " + key_as_float +
          ", " + fp64_literal("2.0") + ", " + fp64_literal("1e-09"),
        key_as_float + ", " + orderkey_argument + ", " + key_as_float + ", " + key_as_float + ", " +
          fp64_literal("2.0") + ", " + fp64_literal("1e-09")}) {
    EXPECT_ANY_THROW(std::ignore = parse("gqe_margin_check", call(arguments, fp64)))
      << arguments;
  }
  for (auto const& arguments :
       {key_as_float, orderkey_argument, key_as_int64 + ", " + key_as_int64}) {
    EXPECT_ANY_THROW(std::ignore = parse("gqe_tie_check", call(arguments, nullable_i64)))
      << arguments;
  }
}
