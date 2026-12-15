/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "../utility.hpp"
#include "utilities.hpp"

#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/set.hpp>
#include <gqe/qep/operator/union_all.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/utility/error.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

namespace {

namespace physical = gqe::physical;
namespace qep      = gqe::qep;
namespace storage  = gqe::storage;

using int64_column_wrapper  = cudf::test::fixed_width_column_wrapper<int64_t>;
using string_column_wrapper = cudf::test::strings_column_wrapper;

class map_table_provider final : public storage::table_provider {
 public:
  void add_table(std::string name, std::vector<std::string> files)
  {
    _tables.emplace(std::move(name), std::make_shared<storage::parquet_table>(std::move(files)));
  }

  [[nodiscard]] std::shared_ptr<storage::table> get_table(
    std::string_view table_name) const override
  {
    auto const it = _tables.find(std::string{table_name});
    if (it == _tables.end()) {
      throw std::logic_error("map_table_provider: unknown table " + std::string{table_name});
    }
    return it->second;
  }

 private:
  std::map<std::string, std::shared_ptr<storage::table>> _tables;
};

std::vector<std::string> const column_names{"key", "name"};

std::vector<cudf::data_type> column_types()
{
  return {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::STRING}};
}

std::shared_ptr<physical::read_relation> make_read(std::string table,
                                                   std::vector<std::string> names,
                                                   std::vector<cudf::data_type> types)
{
  return std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::move(names),
    std::move(table),
    nullptr,
    std::move(types));
}

std::shared_ptr<physical::read_relation> make_read(std::string table)
{
  return make_read(std::move(table), column_names, column_types());
}

std::string write_file(std::string const& name, cudf::table_view table)
{
  auto const path = temp_env->get_temp_filepath(name);
  write_table_to_file(table, column_names, path);
  return path;
}

}  // namespace

class QepUnionAllIntegrationTest : public gqe::test::BaseFixture {
 protected:
  QepUnionAllIntegrationTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()}
  {
    // Table "a" has two files and so reads as two partitions; "b" has NULLs and a row equal to
    // one of "a"; "e" is empty.
    auto a0 = make_table_from_columns(int64_column_wrapper{1, 2}.release(),
                                      string_column_wrapper{"a1", "a2"}.release());
    auto a1 = make_table_from_columns(int64_column_wrapper{3, 1}.release(),
                                      string_column_wrapper{"a3", "a1"}.release());
    auto b  = make_table_from_columns(
      int64_column_wrapper({1, 0, 5}, {true, false, true}).release(),
      string_column_wrapper({"a1", "b0", ""}, {true, true, false}).release());
    auto e =
      make_table_from_columns(int64_column_wrapper{}.release(), string_column_wrapper{}.release());
    provider.add_table(
      "a",
      {write_file("union_a0.parquet", a0->view()), write_file("union_a1.parquet", a1->view())});
    provider.add_table("b", {write_file("union_b.parquet", b->view())});
    provider.add_table("e", {write_file("union_e.parquet", e->view())});
  }

  /** @brief Lower, normalize and execute `root`, returning the single root result. */
  qep::state_container run(physical::relation* root)
  {
    auto identified_plan = gqe_test::make_borrowed_identified_plan(root);
    auto lowered =
      qep::physical_qep_transformation(identified_plan, &provider, get_query_ctx()->parameters);
    auto normalized = qep::pipeline_normalization(
      lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
    EXPECT_EQ(gqe::test::tasks_of_type<qep::union_all_task>(normalized.plan()).size(), 1);

    auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
    GQE_EXPECTS(graph != nullptr, "QepUnionAllIntegrationTest: no task graph");
    gqe::test::execute_stage_roots(*graph);
    GQE_EXPECTS(graph->root_tasks.size() == 1, "QepUnionAllIntegrationTest: expected one root");
    auto result = graph->root_tasks.front()->qep_state_result();
    GQE_EXPECTS(result.has_value(), "QepUnionAllIntegrationTest: no root result");
    return std::move(*result);
  }

  /** @brief Check a plain result as a multiset: UNION ALL output order is unspecified. */
  static void expect_rows(qep::state_container const& result, cudf::table_view expected)
  {
    auto table = qep::to_table_view(result);
    ASSERT_TRUE(table.has_value());
    ASSERT_EQ(table->num_columns(), expected.num_columns());
    auto const sorted_result   = cudf::sort(*table);
    auto const sorted_expected = cudf::sort(expected);
    CUDF_TEST_EXPECT_TABLES_EQUAL(sorted_result->view(), sorted_expected->view());
  }

  gqe::context_reference ctx_ref;
  map_table_provider provider;
};

TEST_F(QepUnionAllIntegrationTest, ConcatenatesPartitionedInputsWithDuplicatesAndNulls)
{
  physical::union_all_relation union_all{make_read("a"), make_read("b")};

  auto const expected = make_table_from_columns(
    int64_column_wrapper({1, 2, 3, 1, 1, 0, 5}, {true, true, true, true, true, false, true})
      .release(),
    string_column_wrapper({"a1", "a2", "a3", "a1", "a1", "b0", ""},
                          {true, true, true, true, true, true, false})
      .release());
  expect_rows(run(&union_all), expected->view());
}

TEST_F(QepUnionAllIntegrationTest, NestedUnionWithEmptyAndRepeatedInputs)
{
  // (a UNION ALL e) UNION ALL (a UNION ALL b): "a" appears twice and must contribute twice.
  auto a     = make_read("a");
  auto left  = std::make_shared<physical::union_all_relation>(a, make_read("e"));
  auto right = std::make_shared<physical::union_all_relation>(a, make_read("b"));
  physical::union_all_relation union_all{left, right};

  auto const expected = make_table_from_columns(
    int64_column_wrapper({1, 2, 3, 1, 1, 2, 3, 1, 1, 0, 5},
                         {true, true, true, true, true, true, true, true, true, false, true})
      .release(),
    string_column_wrapper({"a1", "a2", "a3", "a1", "a1", "a2", "a3", "a1", "a1", "b0", ""},
                          {true, true, true, true, true, true, true, true, true, true, false})
      .release());
  expect_rows(run(&union_all), expected->view());
}

TEST_F(QepUnionAllIntegrationTest, AllInputsEmpty)
{
  physical::union_all_relation union_all{make_read("e"), make_read("e")};

  auto const result = run(&union_all);
  auto table        = qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  EXPECT_EQ(table->num_columns(), 2);
  EXPECT_EQ(table->num_rows(), 0);
}

TEST_F(QepUnionAllIntegrationTest, CountOnlyInputsSumTheirRowCounts)
{
  // Zero-column reads are the count-only shape that COUNT(*) plans scan.
  physical::union_all_relation union_all{make_read("a", {}, {}), make_read("b", {}, {})};
  auto const outer =
    std::make_shared<physical::union_all_relation>(make_read("e", {}, {}), make_read("a", {}, {}));
  physical::union_all_relation nested{
    std::make_shared<physical::union_all_relation>(make_read("a", {}, {}), make_read("b", {}, {})),
    outer};

  auto const result = run(&union_all);
  auto const count  = qep::try_row_count(result);
  ASSERT_TRUE(count.has_value());
  EXPECT_EQ(*count, 7);

  auto const nested_result = run(&nested);
  auto const nested_count  = qep::try_row_count(nested_result);
  ASSERT_TRUE(nested_count.has_value());
  EXPECT_EQ(*nested_count, 11);
}
