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

// Unit tests for aggregate measures that GQE cannot execute as written: an ordered `any_value`
// (DuckDB returns the first non-null value in that order, GQE's `MIN` does not) is rejected.

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/storage/compression.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/tpch.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace {

/**
 * @brief `SELECT n_regionkey, any_value(n_name <sorts>) FROM nation GROUP BY n_regionkey`, as the
 * datafusion-substrait 52.5.0 producer emits it (without the extension URI fields and the
 * column `n_comment`, which GQE's TPC-H catalog omits).
 */
std::string any_value_plan(std::string const& sorts)
{
  return R"({"extensions": [{"extensionFunction": {"name": "any_value"}}],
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
      "arguments": [{"value": {"selection": {"directReference": {"structField": {"field": 1}},
                                             "rootReference": {}}}}],
      "invocation": "AGGREGATION_INVOCATION_ALL",
      "sorts": [)" +
         sorts + R"(]}}]}},
    "names": ["n_regionkey", "a"]}}]})";
}

std::string const descending_nationkey =
  R"({"direction": "SORT_DIRECTION_DESC_NULLS_FIRST",
      "expr": {"selection": {"directReference": {"structField": {}}, "rootReference": {}}}})";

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
  EXPECT_EQ(parser.from_json(any_value_plan("")).size(), 1u);
}

TEST_F(SubstraitAggregateTest, OrderedAnyValueIsRejected)
{
  gqe::substrait_parser parser(&catalog, &opms);
  try {
    static_cast<void>(parser.from_json(any_value_plan(descending_nationkey)));
    FAIL() << "an ordered any_value was parsed";
  } catch (std::invalid_argument const& error) {
    EXPECT_EQ(std::string(error.what()),
              "SubstraitParser cannot parse aggregate function \"any_value\" with an ordering");
  }
}
