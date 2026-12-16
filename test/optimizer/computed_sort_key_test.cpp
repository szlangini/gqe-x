/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/sort.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/sort.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

/** @brief Resolves every table to an unread Parquet file list (QEP lowering reads no data). */
class unread_table_provider final : public gqe::storage::table_provider {
 public:
  [[nodiscard]] std::shared_ptr<gqe::storage::table> get_table(
    std::string_view /*table_name*/) const override
  {
    return std::make_shared<gqe::storage::parquet_table>(
      std::vector<std::string>{"unused.parquet"});
  }
};

/** @brief Sorts over computed keys (F9) on `r(k INT64, v INT64, s STRING)`. */
class ComputedSortKeyTest : public ::testing::Test {
 protected:
  ComputedSortKeyTest()
  {
    task_manager_context = std::make_unique<gqe::task_manager_context>();
    catalog              = std::make_unique<gqe::catalog>(task_manager_context.get());
    catalog->register_table("r",
                            {{"k", cudf::data_type(cudf::type_id::INT64)},
                             {"v", cudf::data_type(cudf::type_id::INT64)},
                             {"s", cudf::data_type(cudf::type_id::STRING)}},
                            gqe::storage_kind::system_memory{},
                            gqe::partitioning_schema_kind::none{});
  }

  [[nodiscard]] static std::shared_ptr<gqe::logical::read_relation> read_r()
  {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"k", "v", "s"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::STRING)},
      "r",
      nullptr);
  }

  std::unique_ptr<gqe::task_manager_context> task_manager_context;
  std::unique_ptr<gqe::catalog> catalog;
  gqe::optimization_parameters params = gqe::make_optimization_parameters(true);
};

}  // namespace

/**
 * A computed sort key runs in a project below the sort; a project above it restores the input
 * schema (SNB bi-8: `ORDER BY p.score + coalesce(sum(f.score), 0) DESC, p.personid`).
 */
TEST_F(ComputedSortKeyTest, ComputedKeysAreMaterializedAndDropped)
{
  std::vector<std::unique_ptr<gqe::expression>> keys;
  keys.push_back(
    std::make_unique<gqe::add_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                          std::make_shared<gqe::column_reference_expression>(1)));
  keys.push_back(std::make_unique<gqe::column_reference_expression>(2));
  auto const sort = std::make_shared<gqe::logical::sort_relation>(
    read_r(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<cudf::order>{cudf::order::DESCENDING, cudf::order::ASCENDING},
    std::vector<cudf::null_order>{cudf::null_order::BEFORE, cudf::null_order::AFTER},
    std::move(keys));
  gqe::physical_plan_builder builder(catalog.get(), &params);
  auto const physical = builder.build(sort.get());

  auto const* dropped = dynamic_cast<gqe::physical::project_relation const*>(physical.get());
  ASSERT_NE(dropped, nullptr) << physical->to_string();
  ASSERT_EQ(dropped->output_expressions_unsafe().size(), 3u);
  EXPECT_EQ(physical->output_data_types(), read_r()->data_types());
  auto const* sorted =
    dynamic_cast<gqe::physical::concatenate_sort_relation const*>(dropped->children_unsafe()[0]);
  ASSERT_NE(sorted, nullptr);
  auto const sort_keys = sorted->keys_unsafe();
  ASSERT_EQ(sort_keys.size(), 2u);
  EXPECT_EQ(sort_keys[0]->to_string(), gqe::column_reference_expression(3).to_string());
  EXPECT_EQ(sort_keys[1]->to_string(), gqe::column_reference_expression(2).to_string());
  auto const* computed =
    dynamic_cast<gqe::physical::project_relation const*>(sorted->children_unsafe()[0]);
  ASSERT_NE(computed, nullptr);
  ASSERT_EQ(computed->output_expressions_unsafe().size(), 4u);

  unread_table_provider const provider;
  auto const identified = gqe::physical::make_identified_plan(physical);
  EXPECT_NO_THROW(std::ignore =
                    gqe::qep::physical_qep_transformation(identified, &provider, params));
}

/** Sorts over column keys only keep the plain sort (no projects). */
TEST_F(ComputedSortKeyTest, ColumnKeysKeepThePlainSort)
{
  std::vector<std::unique_ptr<gqe::expression>> keys;
  keys.push_back(std::make_unique<gqe::column_reference_expression>(1));
  auto const sort = std::make_shared<gqe::logical::sort_relation>(
    read_r(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<cudf::order>{cudf::order::DESCENDING},
    std::vector<cudf::null_order>{cudf::null_order::BEFORE},
    std::move(keys));
  gqe::physical_plan_builder builder(catalog.get(), &params);
  auto const physical = builder.build(sort.get());
  EXPECT_NE(dynamic_cast<gqe::physical::concatenate_sort_relation const*>(physical.get()), nullptr)
    << physical->to_string();
}

/**
 * A computed key with an integer division or a DOUBLE-to-BIGINT cast is not materialized, so QEP
 * lowering rejects the sort loudly as before F9: GQE truncates both, DuckDB divides as DOUBLE and
 * rounds the cast (Codex F9 r2: `ORDER BY n_nationkey / 2, n_nationkey DESC LIMIT 1` returned 1,
 * DuckDB 0). A DOUBLE division is materialized.
 */
TEST_F(ComputedSortKeyTest, TruncatingKeysAreNotMaterialized)
{
  auto const column = [](cudf::size_type index) {
    return std::make_shared<gqe::column_reference_expression>(index);
  };
  auto const as = [](std::shared_ptr<gqe::expression> value, cudf::type_id id) {
    return std::make_shared<gqe::cast_expression>(std::move(value), cudf::data_type(id));
  };
  auto const halved_double = [&] {
    return std::make_shared<gqe::divide_expression>(as(column(0), cudf::type_id::FLOAT64),
                                                    as(column(1), cudf::type_id::FLOAT64));
  };
  std::vector<std::pair<std::shared_ptr<gqe::expression>, bool>> cases;
  cases.emplace_back(std::make_shared<gqe::divide_expression>(column(0), column(1)), false);
  cases.emplace_back(as(halved_double(), cudf::type_id::INT64), false);
  cases.emplace_back(halved_double(), true);
  for (auto const& [key, materialized] : cases) {
    std::vector<std::unique_ptr<gqe::expression>> keys;
    keys.push_back(key->clone());
    auto const sort = std::make_shared<gqe::logical::sort_relation>(
      read_r(),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::AFTER},
      std::move(keys));
    gqe::physical_plan_builder builder(catalog.get(), &params);
    auto const physical = builder.build(sort.get());
    EXPECT_EQ(dynamic_cast<gqe::physical::project_relation const*>(physical.get()) != nullptr,
              materialized)
      << key->to_string() << physical->to_string();
    unread_table_provider const provider;
    auto const identified = gqe::physical::make_identified_plan(physical);
    if (materialized) {
      EXPECT_NO_THROW(std::ignore =
                        gqe::qep::physical_qep_transformation(identified, &provider, params));
    } else {
      EXPECT_ANY_THROW(std::ignore =
                         gqe::qep::physical_qep_transformation(identified, &provider, params));
    }
  }
}

namespace {

/**
 * @brief `depth` stacked `MIN(v) OVER (PARTITION BY k)` windows over `input`. Each lowers to a
 * join of its input with an aggregate of the same input, so a physical schema derivation of the
 * top visits the shared inputs about 3^depth times.
 */
std::shared_ptr<gqe::logical::relation> window_stack(std::shared_ptr<gqe::logical::relation> input,
                                                     std::size_t depth)
{
  for (std::size_t level = 0; level < depth; ++level) {
    std::vector<std::unique_ptr<gqe::expression>> arguments;
    arguments.push_back(std::make_unique<gqe::column_reference_expression>(1));
    std::vector<std::unique_ptr<gqe::expression>> partition_by;
    partition_by.push_back(std::make_unique<gqe::column_reference_expression>(0));
    input = std::make_shared<gqe::logical::window_relation>(
      std::move(input),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      cudf::aggregation::Kind::MIN,
      std::move(arguments),
      std::vector<std::unique_ptr<gqe::expression>>{},
      std::move(partition_by),
      std::vector<cudf::order>{},
      gqe::window_frame_bound::unbounded{},
      gqe::window_frame_bound::unbounded{});
  }
  return input;
}

}  // namespace

/**
 * Codex policies r1: sort lowering needs its input schema only to materialize a computed key. A
 * sort over column keys must not request it, because the schema derivation of a deep window stack
 * is exponential; the builder fails with std::length_error before a lookup past the limit. A
 * computed key over a plain read requests it once. Never print the deep plan: its text expands
 * every shared input.
 */
TEST_F(ComputedSortKeyTest, ColumnKeysDoNotDeriveTheInputSchema)
{
  constexpr std::size_t depth = 40;
  {
    std::vector<std::unique_ptr<gqe::expression>> keys;
    keys.push_back(std::make_unique<gqe::column_reference_expression>(1));
    auto const sort = std::make_shared<gqe::logical::sort_relation>(
      window_stack(read_r(), depth),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::AFTER},
      std::move(keys));
    gqe::physical_plan_builder builder(catalog.get(), &params);
    builder.limit_sort_input_schema_lookups(0);
    std::shared_ptr<gqe::physical::relation> physical;
    ASSERT_NO_THROW(physical = builder.build(sort.get()));
    EXPECT_EQ(builder.sort_input_schema_lookups(), 0u);
    EXPECT_NE(dynamic_cast<gqe::physical::concatenate_sort_relation const*>(physical.get()),
              nullptr);
  }
  {
    std::vector<std::unique_ptr<gqe::expression>> keys;
    keys.push_back(
      std::make_unique<gqe::add_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::column_reference_expression>(1)));
    auto const sort = std::make_shared<gqe::logical::sort_relation>(
      read_r(),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::AFTER},
      std::move(keys));
    gqe::physical_plan_builder builder(catalog.get(), &params);
    builder.limit_sort_input_schema_lookups(1);
    std::shared_ptr<gqe::physical::relation> physical;
    ASSERT_NO_THROW(physical = builder.build(sort.get()));
    EXPECT_EQ(builder.sort_input_schema_lookups(), 1u);
    EXPECT_NE(dynamic_cast<gqe::physical::project_relation const*>(physical.get()), nullptr);
  }
}
