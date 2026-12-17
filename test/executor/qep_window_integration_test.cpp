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

/**
 * @file F19a: physical ordered windows (RANK, ROW_NUMBER, LAG) lowered to a merge sort and a
 * `qep::ordered_window_task`, executed over two parquet files (two partitions, several read
 * chunks): the sorted input reaches the window task in one chunk, and every row gets its window
 * value. The expected values are DuckDB 1.5.6's for the same windows over the same rows.
 */

#include "../utility.hpp"

#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/window.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

namespace {

namespace physical = gqe::physical;
namespace qep      = gqe::qep;
namespace storage  = gqe::storage;

using int64_column_wrapper   = cudf::test::fixed_width_column_wrapper<int64_t>;
using float64_column_wrapper = cudf::test::fixed_width_column_wrapper<double>;

class window_table_provider final : public storage::table_provider {
 public:
  window_table_provider(std::string name, std::shared_ptr<storage::table> table)
    : _name(std::move(name)), _table(std::move(table))
  {
  }

  [[nodiscard]] std::shared_ptr<storage::table> get_table(
    std::string_view table_name) const override
  {
    if (table_name != _name) {
      throw std::logic_error("window_table_provider: unknown table " + std::string{table_name});
    }
    return _table;
  }

 private:
  std::string _name;
  std::shared_ptr<storage::table> _table;
};

std::vector<std::unique_ptr<gqe::expression>> columns(
  std::initializer_list<cudf::size_type> indices)
{
  std::vector<std::unique_ptr<gqe::expression>> out;
  for (auto const index : indices) {
    out.push_back(std::make_unique<gqe::column_reference_expression>(index));
  }
  return out;
}

}  // namespace

/**
 * Rows (id, g, k, x) in two files: (1, 1, 10, 1.5), (2, 2, 30, 2.5), (3, 1, NULL, 4.0),
 * (4, 1, 10, 8.0) and (5, 2, 20, 16.0), (6, NULL, 5, 32.0), (7, 1, 20, 64.0).
 */
class QepWindowIntegrationTest : public gqe::test::BaseFixture {
 protected:
  QepWindowIntegrationTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()}
  {
    get_query_ctx()->parameters.num_partitions = 2;
  }

  void SetUp() override
  {
    gqe::test::BaseFixture::SetUp();
    auto first = make_table_from_columns(
      int64_column_wrapper{1, 2, 3, 4}.release(),
      int64_column_wrapper{1, 2, 1, 1}.release(),
      int64_column_wrapper{{10, 30, 0, 10}, {true, true, false, true}}.release(),
      float64_column_wrapper{1.5, 2.5, 4.0, 8.0}.release());
    auto second =
      make_table_from_columns(int64_column_wrapper{5, 6, 7}.release(),
                              int64_column_wrapper{{2, 0, 1}, {true, false, true}}.release(),
                              int64_column_wrapper{20, 5, 20}.release(),
                              float64_column_wrapper{16.0, 32.0, 64.0}.release());
    first_path  = temp_env->get_temp_filepath("window_first.parquet");
    second_path = temp_env->get_temp_filepath("window_second.parquet");
    write_table_to_file(first->view(), names, first_path);
    write_table_to_file(second->view(), names, second_path);
  }

  [[nodiscard]] std::shared_ptr<physical::relation> read() const
  {
    auto const i64 = cudf::data_type{cudf::type_id::INT64};
    auto const f64 = cudf::data_type{cudf::type_id::FLOAT64};
    return std::make_shared<physical::read_relation>(
      std::vector<std::shared_ptr<physical::relation>>{},
      names,
      "input",
      nullptr,
      std::vector{i64, i64, i64, f64});
  }

  /** The input with a constant INT32 partition key appended (as plan_window materializes it). */
  [[nodiscard]] std::shared_ptr<physical::relation> read_with_constant_key() const
  {
    auto expressions = columns({0, 1, 2, 3});
    expressions.push_back(std::make_unique<gqe::literal_expression<int32_t>>(0));
    return std::make_shared<physical::project_relation>(
      read(), std::vector<std::shared_ptr<physical::relation>>{}, std::move(expressions));
  }

  /** Execute `window` and return its result sorted by id (column 0). */
  std::unique_ptr<cudf::table> execute(physical::window_relation& window)
  {
    window_table_provider provider{
      "input", std::make_shared<storage::parquet_table>(std::vector{first_path, second_path})};
    auto identified_plan = gqe_test::make_borrowed_identified_plan(&window);
    auto lowered =
      qep::physical_qep_transformation(identified_plan, &provider, get_query_ctx()->parameters);
    auto normalized = qep::pipeline_normalization(
      lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations, 1);
    auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
    if (graph == nullptr) { throw std::logic_error("no task graph"); }
    gqe::execute_task_graph_single_gpu(ctx_ref, graph.get());
    if (graph->root_tasks.size() != 1) { throw std::logic_error("not one root task"); }
    auto result = graph->root_tasks.front()->qep_state_result();
    if (!result.has_value()) { throw std::logic_error("no result"); }
    auto table = qep::to_table_view(*result);
    if (!table.has_value()) { throw std::logic_error("result is not a table"); }
    return cudf::sort_by_key(*table, table->select({0}));
  }

  std::vector<std::string> const names{"id", "g", "k", "x"};
  std::string first_path;
  std::string second_path;
  gqe::context_reference ctx_ref;
};

/** RANK() OVER (PARTITION BY g ORDER BY k ASC NULLS LAST): peers share the minimum rank. */
TEST_F(QepWindowIntegrationTest, RanksPartitionsAcrossFiles)
{
  physical::window_relation window{read(),
                                   cudf::aggregation::RANK,
                                   {},
                                   columns({1}),
                                   columns({2}),
                                   {cudf::order::ASCENDING},
                                   {cudf::null_order::AFTER},
                                   4};
  auto const result = execute(window);
  ASSERT_EQ(result->num_columns(), 5);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0).view(),
                                 int64_column_wrapper({1, 2, 3, 4, 5, 6, 7}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(4).view(),
                                 int64_column_wrapper({1, 2, 4, 1, 1, 1, 3}));
}

/** RANK() OVER (PARTITION BY g ORDER BY id DESC). */
TEST_F(QepWindowIntegrationTest, RanksDescending)
{
  physical::window_relation window{read(),
                                   cudf::aggregation::RANK,
                                   {},
                                   columns({1}),
                                   columns({0}),
                                   {cudf::order::DESCENDING},
                                   {cudf::null_order::BEFORE},
                                   4};
  auto const result = execute(window);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(4).view(),
                                 int64_column_wrapper({4, 2, 3, 2, 1, 1, 1}));
}

/** ROW_NUMBER() OVER (ORDER BY x): a window without PARTITION BY, one constant partition. */
TEST_F(QepWindowIntegrationTest, NumbersRowsGlobally)
{
  physical::window_relation window{read_with_constant_key(),
                                   cudf::aggregation::ROW_NUMBER,
                                   {},
                                   columns({4}),
                                   columns({3}),
                                   {cudf::order::ASCENDING},
                                   {cudf::null_order::AFTER},
                                   4};
  auto const result = execute(window);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(4).view(),
                                 int64_column_wrapper({1, 2, 3, 4, 5, 6, 7}));
}

/** LAG(x) OVER (ORDER BY id): the previous row's x, NULL for the first row. */
TEST_F(QepWindowIntegrationTest, LagsGlobally)
{
  physical::window_relation window{read_with_constant_key(),
                                   cudf::aggregation::LAG,
                                   columns({3}),
                                   columns({4}),
                                   columns({0}),
                                   {cudf::order::ASCENDING},
                                   {cudf::null_order::AFTER},
                                   4};
  auto const result = execute(window);
  ASSERT_EQ(result->num_columns(), 5);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    result->get_column(4).view(),
    float64_column_wrapper({0.0, 1.5, 2.5, 4.0, 8.0, 16.0, 32.0},
                           {false, true, true, true, true, true, true}));
}

/** ROW_NUMBER() OVER (PARTITION BY g ORDER BY k): the ids 1 and 4 tie, which fails loudly (#1). */
TEST_F(QepWindowIntegrationTest, RefusesRowNumberTies)
{
  physical::window_relation window{read(),
                                   cudf::aggregation::ROW_NUMBER,
                                   {},
                                   columns({1}),
                                   columns({2}),
                                   {cudf::order::ASCENDING},
                                   {cudf::null_order::AFTER},
                                   4};
  EXPECT_ANY_THROW(std::ignore = execute(window));
}
