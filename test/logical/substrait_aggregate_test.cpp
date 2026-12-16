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
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/logical/fetch.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/storage/compression.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/tpch.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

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
    "expressions": [)" + expression + R"(],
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

/** @brief `SELECT * FROM nation LIMIT <count> OFFSET <offset>` with literal expressions. */
std::string fetch_plan(std::string const& offset, std::string const& count)
{
  return R"({"relations": [{"root": {"input": {"fetch": {
    "offsetExpr": {"literal": )" + offset + R"(},
    "countExpr": {"literal": )" + count + R"(},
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
  return R"({"scalarFunction": {"arguments": [)" + arguments + R"(], "outputType": )" + type +
         "}}";
}

std::string const name_argument =
  R"({"value": {"selection": {"directReference": {"structField": {"field": 1}},
                              "rootReference": {}}}})";
std::string const key_argument =
  R"({"value": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}}})";
std::string const nullable_string = R"({"string": {"nullability": "NULLABILITY_NULLABLE"}})";
std::string const nullable_i64     = R"({"i64": {"nullability": "NULLABILITY_NULLABLE"}})";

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

TEST_F(SubstraitAggregateTest, OrderedOrderSensitiveAggregatesAreRejected)
{
  for (auto const& [function, column] :
       {std::pair<std::string, int>{"any_value", 1}, std::pair<std::string, int>{"sum", 0}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    try {
      static_cast<void>(parser.from_json(aggregate_plan(function, column, descending_nationkey)));
      ADD_FAILURE() << "an ordered " << function << " was parsed";
    } catch (std::invalid_argument const& error) {
      EXPECT_EQ(std::string(error.what()),
                "SubstraitParser cannot parse aggregate function \"" + function +
                  "\" with an ordering");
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
          call(name_argument + ", " + literal(R"({"i64": "1"})") + ", " +
                 literal(R"({"i32": 3})"),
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
    auto const expression =
      call(name_argument + ", " + literal(R"({"i64": "2"})") + ", " +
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
    auto const expression = call(
      name_argument + ", " + literal(R"({"i64": "0"})") + ", " + literal(R"({"i64": "2"})"),
      nullable_string);
    gqe::substrait_parser parser(&catalog, &opms);
    EXPECT_THROW(static_cast<void>(parser.from_json(project_plan("substring", expression))),
                 std::invalid_argument);
  }
}
