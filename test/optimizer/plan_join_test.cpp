/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/optimizer/statistics.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/filter.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/window.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/types.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

/** @brief Build `a == c` (left col 0 == right col 0). */
std::unique_ptr<gqe::expression> equality_condition()
{
  return std::make_unique<gqe::equal_expression>(
    std::make_shared<gqe::column_reference_expression>(0),
    std::make_shared<gqe::column_reference_expression>(2));
}

/** @brief Build `(a == c) AND (b > d)` — mixed equality + inequality. */
std::unique_ptr<gqe::expression> mixed_condition()
{
  auto eq =
    std::make_shared<gqe::equal_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::column_reference_expression>(2));
  auto gt = std::make_shared<gqe::greater_expression>(
    std::make_shared<gqe::column_reference_expression>(1),
    std::make_shared<gqe::column_reference_expression>(3));
  return std::make_unique<gqe::logical_and_expression>(eq, gt);
}

}  // namespace

/**
 * @brief Tests the hash-map-cache gating logic in plan_join.cpp.
 *
 * The optimizer now decides `use_hash_map_cache` based on both the user flag
 * and whether the join condition is equality-only. Mark-join on
 * left_semi/left_anti continues to force the cache on regardless of the flag.
 */
class PlanJoinHashMapCacheTest : public gqe::test::BaseFixture {
 protected:
  /**
   * @brief Register `left_table(a INT64, b INT32)` and
   *        `right_table(c INT64, d INT32)` in the catalog.
   *
   * @param left_rows  Optional row-count seed for `left_table` (>0 sets the
   *                   table_statistics).
   * @param right_rows Optional row-count seed for `right_table`.
   */
  void register_tables(int64_t left_rows = 0, int64_t right_rows = 0)
  {
    catalog = std::make_unique<gqe::catalog>(get_task_manager_ctx());

    catalog->register_table(
      "left_table",
      {{"a", cudf::data_type(cudf::type_id::INT64)}, {"b", cudf::data_type(cudf::type_id::INT32)}},
      gqe::storage_kind::system_memory{},
      gqe::partitioning_schema_kind::none{},
      std::vector<std::vector<std::string>>{});

    catalog->register_table(
      "right_table",
      {{"c", cudf::data_type(cudf::type_id::INT64)}, {"d", cudf::data_type(cudf::type_id::INT32)}},
      gqe::storage_kind::system_memory{},
      gqe::partitioning_schema_kind::none{},
      std::vector<std::vector<std::string>>{});

    if (left_rows > 0) catalog->statistics("left_table")->add_rows(left_rows);
    if (right_rows > 0) catalog->statistics("right_table")->add_rows(right_rows);
  }

  /**
   * @brief Build a logical join over `left_table` / `right_table` and lower it
   *        through `physical_plan_builder` with the given parameters.
   *
   * @param condition Join predicate (ownership transferred).
   * @param join_type Logical join type.
   * @param params    Optimization parameters that drive the gating decisions.
   * @return The resulting `broadcast_join_relation` (downcast from the
   *         physical plan root), or `nullptr` if the lowering produced a
   *         different relation type.
   */
  std::shared_ptr<gqe::physical::broadcast_join_relation const> build_physical_join(
    std::unique_ptr<gqe::expression> condition,
    gqe::join_type_type join_type,
    gqe::optimization_parameters const& params)
  {
    auto left_read = std::make_unique<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"a", "b"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::INT32)},
      "left_table",
      nullptr);

    auto right_read = std::make_unique<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"c", "d"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::INT32)},
      "right_table",
      nullptr);

    std::vector<cudf::size_type> proj = {0, 1, 2, 3};
    auto join                         = std::make_shared<gqe::logical::join_relation>(
      std::move(left_read),
      std::move(right_read),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(condition),
      join_type,
      proj);

    gqe::physical_plan_builder builder(catalog.get(), &params);
    auto physical = builder.build(join.get());
    return std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(physical);
  }

  std::unique_ptr<gqe::catalog> catalog;
};

/** Equality-only condition + flag enabled → cache enabled. */
TEST_F(PlanJoinHashMapCacheTest, EqualityOnlyWithFlagEnablesCache)
{
  register_tables();
  auto params                    = gqe::make_optimization_parameters(true);
  params.join_use_hash_map_cache = true;
  params.join_use_mark_join      = false;

  auto join = build_physical_join(equality_condition(), gqe::join_type_type::inner, params);
  ASSERT_NE(join, nullptr);
  EXPECT_TRUE(join->use_hash_map_cache());
  EXPECT_FALSE(join->use_mark_join());
}

/**
 * Mixed (non-equality) condition + flag enabled → cache disabled.
 * The optimizer now refuses to set `use_hash_map_cache` when the executor
 * would discard it at runtime anyway.
 */
TEST_F(PlanJoinHashMapCacheTest, MixedConditionWithFlagDisablesCache)
{
  register_tables();
  auto params                    = gqe::make_optimization_parameters(true);
  params.join_use_hash_map_cache = true;
  params.join_use_mark_join      = false;

  auto join = build_physical_join(mixed_condition(), gqe::join_type_type::inner, params);
  ASSERT_NE(join, nullptr);
  EXPECT_FALSE(join->use_hash_map_cache());
  EXPECT_FALSE(join->use_mark_join());
}

/** Flag off + equality-only → cache still off. */
TEST_F(PlanJoinHashMapCacheTest, FlagOffKeepsCacheOff)
{
  register_tables();
  auto params                    = gqe::make_optimization_parameters(true);
  params.join_use_hash_map_cache = false;
  params.join_use_mark_join      = false;

  auto join = build_physical_join(equality_condition(), gqe::join_type_type::inner, params);
  ASSERT_NE(join, nullptr);
  EXPECT_FALSE(join->use_hash_map_cache());
}

/**
 * Mark-join on left_semi (broadcast-left, equality-only) forces the cache on
 * even when the user flag is off.
 */
TEST_F(PlanJoinHashMapCacheTest, MarkJoinForcesCacheOnEvenWithFlagOff)
{
  // Need left_num_rows < right_num_rows so plan_join picks broadcast_policy::left,
  // which is the precondition for use_mark_join.
  register_tables(/*left_rows=*/10, /*right_rows=*/1000);
  auto params                    = gqe::make_optimization_parameters(true);
  params.join_use_hash_map_cache = false;
  params.join_use_mark_join      = true;

  auto join = build_physical_join(equality_condition(), gqe::join_type_type::left_semi, params);
  ASSERT_NE(join, nullptr);
  EXPECT_TRUE(join->use_mark_join());
  EXPECT_TRUE(join->use_hash_map_cache());
}

/**
 * Mark-join overrides the equality-only gate: even a mixed condition gets the
 * cache when mark-join is in effect (mark-join is its own self-contained cache
 * path).
 */
TEST_F(PlanJoinHashMapCacheTest, MarkJoinOverridesEqualityGate)
{
  register_tables(/*left_rows=*/10, /*right_rows=*/1000);
  auto params                    = gqe::make_optimization_parameters(true);
  params.join_use_hash_map_cache = false;
  params.join_use_mark_join      = true;

  auto join = build_physical_join(mixed_condition(), gqe::join_type_type::left_semi, params);
  ASSERT_NE(join, nullptr);
  EXPECT_TRUE(join->use_mark_join());
  EXPECT_TRUE(join->use_hash_map_cache());
}

/**
 * `SUM(b) OVER (PARTITION BY a)` lowers to an aggregate and an inner join on the partition key.
 * The join must be null-safe, or the rows with a NULL key lose their partition (Prod-DS query_32).
 */
namespace {

/**
 * @brief `<kind>(<argument>) OVER (PARTITION BY a)` over `left_table(a INT64, b INT32)`, where
 * `argument` is `b` or, with `cast_to_double`, `CAST(b AS DOUBLE)` as DataFusion plans `AVG(b)`.
 */
std::shared_ptr<gqe::logical::window_relation> make_partition_window(cudf::aggregation::Kind kind,
                                                                     bool cast_to_double)
{
  auto read = std::make_shared<gqe::logical::read_relation>(
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<std::string>{"a", "b"},
    std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                 cudf::data_type(cudf::type_id::INT32)},
    "left_table",
    nullptr);
  std::vector<std::unique_ptr<gqe::expression>> arguments;
  if (cast_to_double) {
    arguments.push_back(
      std::make_unique<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                             cudf::data_type(cudf::type_id::FLOAT64)));
  } else {
    arguments.push_back(std::make_unique<gqe::column_reference_expression>(1));
  }
  std::vector<std::unique_ptr<gqe::expression>> partition_by;
  partition_by.push_back(std::make_unique<gqe::column_reference_expression>(0));
  return std::make_shared<gqe::logical::window_relation>(
    std::move(read),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    kind,
    std::move(arguments),
    std::vector<std::unique_ptr<gqe::expression>>{},
    std::move(partition_by),
    std::vector<cudf::order>{},
    gqe::window_frame_bound::unbounded(),
    gqe::window_frame_bound::unbounded());
}

/** @brief The aggregation kinds of the aggregate below a partition-only window's join. */
std::vector<cudf::aggregation::Kind> window_aggregation_kinds(
  gqe::physical::broadcast_join_relation const& join)
{
  auto const children = join.children_unsafe();
  EXPECT_EQ(children.size(), 2u);
  auto const* aggregate =
    dynamic_cast<gqe::physical::concatenate_aggregate_relation const*>(children.at(1));
  EXPECT_NE(aggregate, nullptr);
  std::vector<cudf::aggregation::Kind> kinds;
  if (aggregate == nullptr) { return kinds; }
  for (auto const& [kind, value] : aggregate->values_unsafe()) {
    kinds.push_back(kind);
  }
  return kinds;
}

}  // namespace

/**
 * `AVG(CAST(b AS DOUBLE)) OVER (PARTITION BY a)`: the QEP aggregates have no MEAN, so the window
 * aggregates SUM and COUNT_VALID, joins them back and divides them in a project. The output keeps
 * the window's columns `a, b, avg` and the type of AVG.
 */
TEST_F(PlanJoinHashMapCacheTest, PartitionOnlyAvgWindowDividesSumByCount)
{
  register_tables();
  auto params = gqe::make_optimization_parameters(true);
  auto window = make_partition_window(cudf::aggregation::Kind::MEAN, /*cast_to_double=*/true);

  gqe::physical_plan_builder builder(catalog.get(), &params);
  auto const root    = builder.build(window.get());
  auto const project = std::dynamic_pointer_cast<gqe::physical::project_relation const>(root);
  ASSERT_NE(project, nullptr);
  EXPECT_EQ(project->output_data_types(), window->data_types());
  auto const expressions = project->output_expressions_unsafe();
  ASSERT_EQ(expressions.size(), 3u);
  for (cudf::size_type column = 0; column < 2; ++column) {
    auto const* reference =
      dynamic_cast<gqe::column_reference_expression const*>(expressions[column]);
    ASSERT_NE(reference, nullptr);
    EXPECT_EQ(reference->column_idx(), column);
  }
  auto const* average = dynamic_cast<gqe::divide_expression const*>(expressions[2]);
  ASSERT_NE(average, nullptr) << expressions[2]->to_string();
  auto const operands = average->children();
  ASSERT_EQ(operands.size(), 2u);
  auto const* sum   = dynamic_cast<gqe::column_reference_expression const*>(operands[0]);
  auto const* count = dynamic_cast<gqe::column_reference_expression const*>(operands[1]);
  ASSERT_NE(sum, nullptr);
  ASSERT_NE(count, nullptr);
  EXPECT_EQ(sum->column_idx(), 2);
  EXPECT_EQ(count->column_idx(), 3);

  auto const children = project->children_unsafe();
  ASSERT_EQ(children.size(), 1u);
  auto const* join = dynamic_cast<gqe::physical::broadcast_join_relation const*>(children[0]);
  ASSERT_NE(join, nullptr);
  EXPECT_NE(dynamic_cast<gqe::nulls_equal_expression const*>(join->condition()), nullptr);
  // Joined: a, b, CAST(b) (materialized), then the aggregate's a, sum, count.
  EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 1, 4, 5}));
  EXPECT_EQ(window_aggregation_kinds(*join),
            (std::vector<cudf::aggregation::Kind>{cudf::aggregation::Kind::SUM,
                                                  cudf::aggregation::Kind::COUNT_VALID}));

  // QEP aggregates read bare columns, so a project materializes the CAST below the aggregate and
  // the join, and the aggregate's measures reference it.
  auto const join_children = join->children_unsafe();
  ASSERT_EQ(join_children.size(), 2u);
  auto const* materialize = dynamic_cast<gqe::physical::project_relation const*>(join_children[0]);
  ASSERT_NE(materialize, nullptr);
  auto const materialized = materialize->output_expressions_unsafe();
  ASSERT_EQ(materialized.size(), 3u);
  EXPECT_EQ(materialized[2]->type(), gqe::expression::expression_type::cast);
  auto const* aggregate =
    dynamic_cast<gqe::physical::concatenate_aggregate_relation const*>(join_children[1]);
  ASSERT_NE(aggregate, nullptr);
  EXPECT_EQ(aggregate->children_unsafe().at(0), join_children[0]);
  for (auto const& [kind, value] : aggregate->values_unsafe()) {
    auto const* reference = dynamic_cast<gqe::column_reference_expression const*>(value);
    ASSERT_NE(reference, nullptr) << value->to_string();
    EXPECT_EQ(reference->column_idx(), 2);
  }
}

/** An AVG window over an integer argument would divide integers, so it is rejected. */
TEST_F(PlanJoinHashMapCacheTest, PartitionOnlyAvgWindowRejectsAnIntegerArgument)
{
  register_tables();
  auto params = gqe::make_optimization_parameters(true);
  auto window = make_partition_window(cudf::aggregation::Kind::MEAN, /*cast_to_double=*/false);
  gqe::physical_plan_builder builder(catalog.get(), &params);
  EXPECT_THROW(static_cast<void>(builder.build(window.get())), std::invalid_argument);
}

/** `MIN`/`MAX(b) OVER (PARTITION BY a)` aggregate MIN/MAX and join back, without a project. */
TEST_F(PlanJoinHashMapCacheTest, PartitionOnlyMinMaxWindowsAggregateAndJoin)
{
  register_tables();
  auto params = gqe::make_optimization_parameters(true);
  for (auto const kind : {cudf::aggregation::Kind::MIN, cudf::aggregation::Kind::MAX}) {
    auto window = make_partition_window(kind, /*cast_to_double=*/false);
    gqe::physical_plan_builder builder(catalog.get(), &params);
    auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(
      builder.build(window.get()));
    ASSERT_NE(join, nullptr);
    EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 1, 3}));
    EXPECT_EQ(window_aggregation_kinds(*join), (std::vector<cudf::aggregation::Kind>{kind}));
    EXPECT_EQ(join->output_data_types(), window->data_types());
  }
}

TEST_F(PlanJoinHashMapCacheTest, PartitionOnlyWindowJoinsNullSafely)
{
  register_tables();
  // With both perfect-hash flags on, neither relation may use perfect hashing: the perfect-hash
  // aggregate rejects NULL and string keys, and the join has no unique-key policy.
  auto params                         = gqe::make_optimization_parameters(true);
  params.aggregation_use_perfect_hash = true;
  params.join_use_perfect_hash        = true;
  auto read         = std::make_shared<gqe::logical::read_relation>(
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<std::string>{"a", "b"},
    std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                 cudf::data_type(cudf::type_id::INT32)},
    "left_table",
    nullptr);
  std::vector<std::unique_ptr<gqe::expression>> arguments;
  arguments.push_back(std::make_unique<gqe::column_reference_expression>(1));
  std::vector<std::unique_ptr<gqe::expression>> partition_by;
  partition_by.push_back(std::make_unique<gqe::column_reference_expression>(0));
  auto window = std::make_shared<gqe::logical::window_relation>(
    std::move(read),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    cudf::aggregation::Kind::SUM,
    std::move(arguments),
    std::vector<std::unique_ptr<gqe::expression>>{},
    std::move(partition_by),
    std::vector<cudf::order>{},
    gqe::window_frame_bound::unbounded(),
    gqe::window_frame_bound::unbounded());

  gqe::physical_plan_builder builder(catalog.get(), &params);
  auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(
    builder.build(window.get()));
  ASSERT_NE(join, nullptr);
  auto const* condition = dynamic_cast<gqe::nulls_equal_expression const*>(join->condition());
  ASSERT_NE(condition, nullptr) << join->condition()->to_string();
  EXPECT_EQ(join->unique_keys_policy(), gqe::unique_keys_policy::none);
  EXPECT_FALSE(join->perfect_hashing());
  auto const children = join->children_unsafe();
  ASSERT_EQ(children.size(), 2u);
  auto const* aggregate =
    dynamic_cast<gqe::physical::concatenate_aggregate_relation const*>(children[1]);
  ASSERT_NE(aggregate, nullptr);
  EXPECT_FALSE(aggregate->perfect_hashing());
}

namespace {

/**
 * @brief `<kind>(<argument>) OVER ()` (no PARTITION BY, no ORDER BY, the whole input) over
 * `string_table(a INT64, s STRING)` with `arguments` and the frame `lower`..`upper`.
 */
std::shared_ptr<gqe::logical::window_relation> make_frame_only_window(
  cudf::aggregation::Kind kind,
  std::vector<std::unique_ptr<gqe::expression>> arguments,
  gqe::window_frame_bound::type lower = gqe::window_frame_bound::unbounded(),
  gqe::window_frame_bound::type upper = gqe::window_frame_bound::unbounded())
{
  auto read = std::make_shared<gqe::logical::read_relation>(
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<std::string>{"a", "s"},
    std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                 cudf::data_type(cudf::type_id::STRING)},
    "string_table",
    nullptr);
  return std::make_shared<gqe::logical::window_relation>(
    std::move(read),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    kind,
    std::move(arguments),
    std::vector<std::unique_ptr<gqe::expression>>{},
    std::vector<std::unique_ptr<gqe::expression>>{},
    std::vector<cudf::order>{},
    lower,
    upper);
}

std::vector<std::unique_ptr<gqe::expression>> column_argument(cudf::size_type column)
{
  std::vector<std::unique_ptr<gqe::expression>> arguments;
  arguments.push_back(std::make_unique<gqe::column_reference_expression>(column));
  return arguments;
}

}  // namespace

/**
 * F17: `MIN`/`MAX(s) OVER ()` of a bare STRING column (Prod-DS query_30) aggregates on a constant
 * INT32 key that a project materializes after the input columns, and joins back on it null-safely
 * like a partition-only window: an empty input has no group and no output row, an all-NULL
 * argument gives a NULL group value.
 */
TEST_F(PlanJoinHashMapCacheTest, GlobalStringMinMaxWindowsAggregateOnAConstantKey)
{
  register_tables();
  catalog->register_table(
    "string_table",
    {{"a", cudf::data_type(cudf::type_id::INT64)}, {"s", cudf::data_type(cudf::type_id::STRING)}},
    gqe::storage_kind::system_memory{},
    gqe::partitioning_schema_kind::none{},
    std::vector<std::vector<std::string>>{});
  auto params = gqe::make_optimization_parameters(true);
  for (auto const kind : {cudf::aggregation::Kind::MIN, cudf::aggregation::Kind::MAX}) {
    auto window = make_frame_only_window(kind, column_argument(1));
    gqe::physical_plan_builder builder(catalog.get(), &params);
    auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(
      builder.build(window.get()));
    ASSERT_NE(join, nullptr);
    EXPECT_NE(dynamic_cast<gqe::nulls_equal_expression const*>(join->condition()), nullptr);
    // Joined: a, s, the constant key, then the aggregate's key and value.
    EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 1, 4}));
    EXPECT_EQ(join->output_data_types(), window->data_types());
    EXPECT_EQ(window_aggregation_kinds(*join), (std::vector<cudf::aggregation::Kind>{kind}));
    auto const children = join->children_unsafe();
    ASSERT_EQ(children.size(), 2u);
    auto const* key_project = dynamic_cast<gqe::physical::project_relation const*>(children[0]);
    ASSERT_NE(key_project, nullptr);
    auto const keyed = key_project->output_expressions_unsafe();
    ASSERT_EQ(keyed.size(), 3u);
    EXPECT_EQ(keyed[2]->type(), gqe::expression::expression_type::literal);
    EXPECT_EQ(keyed[2]->data_type({}), cudf::data_type(cudf::type_id::INT32));
    auto const* aggregate =
      dynamic_cast<gqe::physical::concatenate_aggregate_relation const*>(children[1]);
    ASSERT_NE(aggregate, nullptr);
    EXPECT_EQ(aggregate->children_unsafe().at(0), children[0]);
    auto const keys = aggregate->keys_unsafe();
    ASSERT_EQ(keys.size(), 1u);
    auto const* key = dynamic_cast<gqe::column_reference_expression const*>(keys[0]);
    ASSERT_NE(key, nullptr);
    EXPECT_EQ(key->column_idx(), 2);
    for (auto const& [value_kind, value] : aggregate->values_unsafe()) {
      auto const* reference = dynamic_cast<gqe::column_reference_expression const*>(value);
      ASSERT_NE(reference, nullptr) << value->to_string();
      EXPECT_EQ(reference->column_idx(), 1);
    }
  }
}

/**
 * F17: every other frame-only window keeps the base refusal (Codex F17 design review #5):
 * RANK() OVER () (no argument), SUM and MIN of an integer OVER () (SUM would need HUGEINT), MIN of
 * a computed STRING, and MIN of a STRING over a bounded frame.
 */
TEST_F(PlanJoinHashMapCacheTest, FrameOnlyWindowsOutsideTheShapeKeepTheBaseRefusal)
{
  register_tables();
  catalog->register_table(
    "string_table",
    {{"a", cudf::data_type(cudf::type_id::INT64)}, {"s", cudf::data_type(cudf::type_id::STRING)}},
    gqe::storage_kind::system_memory{},
    gqe::partitioning_schema_kind::none{},
    std::vector<std::vector<std::string>>{});
  auto params = gqe::make_optimization_parameters(true);
  std::vector<std::shared_ptr<gqe::logical::window_relation>> windows;
  windows.push_back(make_frame_only_window(cudf::aggregation::Kind::RANK, {}));
  windows.push_back(make_frame_only_window(cudf::aggregation::Kind::SUM, column_argument(0)));
  windows.push_back(make_frame_only_window(cudf::aggregation::Kind::MIN, column_argument(0)));
  std::vector<std::unique_ptr<gqe::expression>> computed;
  computed.push_back(std::make_unique<gqe::if_then_else_expression>(
    std::make_shared<gqe::equal_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::literal_expression<int64_t>>(0)),
    std::make_shared<gqe::literal_expression<std::string>>("", true),
    std::make_shared<gqe::column_reference_expression>(1)));
  windows.push_back(make_frame_only_window(cudf::aggregation::Kind::MIN, std::move(computed)));
  windows.push_back(make_frame_only_window(cudf::aggregation::Kind::MIN,
                                           column_argument(1),
                                           gqe::window_frame_bound::bounded(-1),
                                           gqe::window_frame_bound::unbounded()));
  for (auto const& window : windows) {
    gqe::physical_plan_builder builder(catalog.get(), &params);
    EXPECT_THROW(static_cast<void>(builder.build(window.get())), std::runtime_error);
  }
}

/**
 * Codex F19a r1 #1: `RANK() OVER (PARTITION BY CASE WHEN s = '' THEN 0 ELSE a END ORDER BY CASE
 * WHEN s = '' THEN NULL ELSE a END)` (ClickBench). The keys differ only in a zero and a typed NULL
 * literal, which expression equality does not tell apart: both stay keys (materialized as two
 * columns), and only a repeated bare column is dropped. Without an ORDER BY, ROW_NUMBER and LAG
 * fail like the frame-only windows.
 */
TEST_F(PlanJoinHashMapCacheTest, OrderedWindowKeepsKeysThatDifferOnlyInNullLiterals)
{
  register_tables();
  catalog->register_table(
    "string_table",
    {{"a", cudf::data_type(cudf::type_id::INT64)}, {"s", cudf::data_type(cudf::type_id::STRING)}},
    gqe::storage_kind::system_memory{},
    gqe::partitioning_schema_kind::none{},
    std::vector<std::vector<std::string>>{});
  auto const read = [] {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"a", "s"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::STRING)},
      "string_table",
      nullptr);
  };
  auto const key = [](bool null_branch) -> std::unique_ptr<gqe::expression> {
    auto const empty = std::make_shared<gqe::equal_expression>(
      std::make_shared<gqe::column_reference_expression>(1),
      std::make_shared<gqe::literal_expression<std::string>>(""));
    std::shared_ptr<gqe::expression> const then =
      std::make_shared<gqe::literal_expression<int64_t>>(0, null_branch);
    return std::make_unique<gqe::if_then_else_expression>(
      empty, then, std::make_shared<gqe::column_reference_expression>(0));
  };
  auto const make_window = [&](cudf::aggregation::Kind kind,
                               std::vector<std::unique_ptr<gqe::expression>> partition_by,
                               std::vector<std::unique_ptr<gqe::expression>> order_by) {
    auto const keys = order_by.size();
    return std::make_shared<gqe::logical::window_relation>(
      read(),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      kind,
      std::vector<std::unique_ptr<gqe::expression>>{},
      std::move(order_by),
      std::move(partition_by),
      std::vector<cudf::order>(keys, cudf::order::ASCENDING),
      gqe::window_frame_bound::unbounded(),
      gqe::window_frame_bound::unbounded(),
      std::vector<cudf::null_order>(keys, cudf::null_order::AFTER));
  };
  auto params = gqe::make_optimization_parameters(true);

  std::vector<std::unique_ptr<gqe::expression>> partition_by;
  partition_by.push_back(key(false));
  std::vector<std::unique_ptr<gqe::expression>> order_by;
  order_by.push_back(key(true));
  auto window = make_window(cudf::aggregation::RANK, std::move(partition_by), std::move(order_by));
  gqe::physical_plan_builder builder(catalog.get(), &params);
  auto physical       = builder.build(window.get());
  auto const* ordered = dynamic_cast<gqe::physical::window_relation const*>(physical.get());
  ASSERT_NE(ordered, nullptr);
  ASSERT_TRUE(ordered->kept_columns().has_value());
  ASSERT_EQ(ordered->partition_by_unsafe().size(), 1u);
  ASSERT_EQ(ordered->order_by_unsafe().size(), 1u);
  auto const column_of = [](gqe::expression const* e) {
    return static_cast<gqe::column_reference_expression const*>(e)->column_idx();
  };
  EXPECT_EQ(column_of(ordered->partition_by_unsafe()[0]), 2);
  EXPECT_EQ(column_of(ordered->order_by_unsafe()[0]), 3);

  // A repeated bare column is dropped.
  std::vector<std::unique_ptr<gqe::expression>> column_partition;
  column_partition.push_back(std::make_unique<gqe::column_reference_expression>(0));
  std::vector<std::unique_ptr<gqe::expression>> column_order;
  column_order.push_back(std::make_unique<gqe::column_reference_expression>(0));
  column_order.push_back(std::make_unique<gqe::column_reference_expression>(1));
  auto repeated =
    make_window(cudf::aggregation::RANK, std::move(column_partition), std::move(column_order));
  gqe::physical_plan_builder repeated_builder(catalog.get(), &params);
  auto repeated_physical = repeated_builder.build(repeated.get());
  auto const* repeated_window =
    dynamic_cast<gqe::physical::window_relation const*>(repeated_physical.get());
  ASSERT_NE(repeated_window, nullptr);
  ASSERT_EQ(repeated_window->order_by_unsafe().size(), 1u);
  EXPECT_EQ(column_of(repeated_window->order_by_unsafe()[0]), 1);

  // Codex F19a r2 #4: RANK with a PARTITION BY and no ORDER BY (every row ranks 1 in DuckDB) is
  // refused before the partition branch builds an aggregate without measures.
  std::vector<std::unique_ptr<gqe::expression>> rank_partition;
  rank_partition.push_back(std::make_unique<gqe::column_reference_expression>(1));
  auto partition_only = make_window(cudf::aggregation::RANK, std::move(rank_partition), {});
  gqe::physical_plan_builder partition_only_builder(catalog.get(), &params);
  try {
    static_cast<void>(partition_only_builder.build(partition_only.get()));
    ADD_FAILURE() << "a partition-only RANK was planned";
  } catch (std::runtime_error const& error) {
    EXPECT_NE(std::string(error.what()).find("RANK with PARTITION BY needs an ORDER BY in GQE"),
              std::string::npos)
      << error.what();
  }

  // ROW_NUMBER and LAG without an ORDER BY.
  for (auto const kind : {cudf::aggregation::ROW_NUMBER, cudf::aggregation::LAG}) {
    auto arguments = kind == cudf::aggregation::LAG
                       ? column_argument(0)
                       : std::vector<std::unique_ptr<gqe::expression>>{};
    auto unordered = make_frame_only_window(kind, std::move(arguments));
    gqe::physical_plan_builder unordered_builder(catalog.get(), &params);
    EXPECT_THROW(static_cast<void>(unordered_builder.build(unordered.get())), std::runtime_error);
  }
}

/**
 * F34 (decision (a)): with the qep_task_graph backend, a running SUM, MIN or MAX (ORDER BY, frame
 * `UNBOUNDED PRECEDING` to `CURRENT ROW`, as the Substrait parser reads both ROWS and RANGE) takes
 * the ordered path of F19a: a kept-columns window_relation whose argument is a bare column, SUM
 * BIGINT, MIN and MAX of the argument's type. The legacy backend, other frames and a running AVG
 * keep the base route (row identifier, window, broadcast join back).
 */
TEST_F(PlanJoinHashMapCacheTest, RunningWindowsTakeTheOrderedPathOnlyOnTheQepBackend)
{
  register_tables();
  std::vector<cudf::data_type> const types{cudf::data_type(cudf::type_id::INT32),
                                           cudf::data_type(cudf::type_id::INT64),
                                           cudf::data_type(cudf::type_id::INT32),
                                           cudf::data_type(cudf::type_id::TIMESTAMP_DAYS)};
  catalog->register_table("running_table",
                          {{"g", types[0]}, {"k", types[1]}, {"v", types[2]}, {"d", types[3]}},
                          gqe::storage_kind::system_memory{},
                          gqe::partitioning_schema_kind::none{},
                          std::vector<std::vector<std::string>>{});
  auto const make_window = [&](cudf::aggregation::Kind kind,
                               cudf::size_type argument,
                               gqe::window_frame_bound::type lower,
                               gqe::window_frame_bound::type upper) {
    std::vector<std::unique_ptr<gqe::expression>> partition_by;
    partition_by.push_back(std::make_unique<gqe::column_reference_expression>(0));
    std::vector<std::unique_ptr<gqe::expression>> order_by;
    order_by.push_back(std::make_unique<gqe::column_reference_expression>(1));
    auto read = std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"g", "k", "v", "d"},
      types,
      "running_table",
      nullptr);
    return std::make_shared<gqe::logical::window_relation>(
      std::move(read),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      kind,
      column_argument(argument),
      std::move(order_by),
      std::move(partition_by),
      std::vector<cudf::order>{cudf::order::ASCENDING},
      lower,
      upper,
      std::vector<cudf::null_order>{cudf::null_order::AFTER});
  };
  auto const running_lower = gqe::window_frame_bound::type{gqe::window_frame_bound::unbounded()};
  auto const running_upper = gqe::window_frame_bound::type{gqe::window_frame_bound::bounded(0)};
  auto qep              = gqe::make_optimization_parameters(true);
  qep.execution_backend = gqe::execution_backend_type::qep_task_graph;
  struct running_case {
    cudf::aggregation::Kind kind;
    cudf::size_type argument;
    cudf::data_type type;
  };
  for (auto const& [kind, argument, type] :
       {running_case{cudf::aggregation::SUM, 2, cudf::data_type(cudf::type_id::INT64)},
        running_case{cudf::aggregation::MAX, 2, cudf::data_type(cudf::type_id::INT32)},
        running_case{cudf::aggregation::MIN, 3, cudf::data_type(cudf::type_id::TIMESTAMP_DAYS)}}) {
    SCOPED_TRACE(static_cast<int>(kind));
    auto window = make_window(kind, argument, running_lower, running_upper);
    gqe::physical_plan_builder builder(catalog.get(), &qep);
    auto physical       = builder.build(window.get());
    auto const* ordered = dynamic_cast<gqe::physical::window_relation const*>(physical.get());
    ASSERT_NE(ordered, nullptr);
    ASSERT_TRUE(ordered->kept_columns().has_value());
    EXPECT_EQ(*ordered->kept_columns(), 4);
    EXPECT_EQ(ordered->aggr_func(), kind);
    ASSERT_EQ(ordered->arguments_unsafe().size(), 1u);
    auto const* reference =
      dynamic_cast<gqe::column_reference_expression const*>(ordered->arguments_unsafe()[0]);
    ASSERT_NE(reference, nullptr);
    EXPECT_EQ(reference->column_idx(), argument);
    auto expected = types;
    expected.push_back(type);
    EXPECT_EQ(ordered->output_data_types(), expected);
    EXPECT_EQ(window->data_types(), expected);

    // The legacy backend keeps the base route.
    auto legacy = gqe::make_optimization_parameters(true);
    gqe::physical_plan_builder legacy_builder(catalog.get(), &legacy);
    EXPECT_NE(std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(
                legacy_builder.build(window.get())),
              nullptr);
  }
  // Other frames and a running AVG keep the base route on the QEP backend too.
  std::vector<std::shared_ptr<gqe::logical::window_relation>> others;
  others.push_back(make_window(cudf::aggregation::SUM,
                               2,
                               gqe::window_frame_bound::bounded(-1),
                               gqe::window_frame_bound::bounded(0)));
  others.push_back(make_window(cudf::aggregation::MAX,
                               2,
                               gqe::window_frame_bound::unbounded(),
                               gqe::window_frame_bound::unbounded()));
  others.push_back(make_window(cudf::aggregation::MIN,
                               2,
                               gqe::window_frame_bound::unbounded(),
                               gqe::window_frame_bound::bounded(1)));
  others.push_back(make_window(cudf::aggregation::MEAN, 2, running_lower, running_upper));
  for (auto const& window : others) {
    gqe::physical_plan_builder builder(catalog.get(), &qep);
    EXPECT_NE(std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(
                builder.build(window.get())),
              nullptr);
  }
}

/**
 * @brief plan_join over `small_table(k STRING, n INT64)` (10 rows) and
 * `large_table(k STRING, n INT64)` (1000 rows), the inner-join shapes of Prod-DS query_8,
 * query_18 and query_50 (F8a), planned for the QEP backend.
 */
class PlanJoinStringKeyTest : public gqe::test::BaseFixture {
 protected:
  void SetUp() override
  {
    gqe::test::BaseFixture::SetUp();
    catalog = std::make_unique<gqe::catalog>(get_task_manager_ctx());
    for (auto const& [name, rows] :
         {std::pair<std::string, int64_t>{"small_table", 10}, {"large_table", 1000}}) {
      catalog->register_table(name,
                              {{"k", cudf::data_type(cudf::type_id::STRING)},
                               {"n", cudf::data_type(cudf::type_id::INT64)}},
                              gqe::storage_kind::system_memory{},
                              gqe::partitioning_schema_kind::none{},
                              std::vector<std::vector<std::string>>{});
      catalog->statistics(name)->add_rows(rows);
    }
  }

  /**
   * @brief Plan `small_table <join_type> large_table ON condition` (or `large_table <join_type>
   * small_table` if `small_left` is false) for the QEP backend unless `backend` says otherwise.
   */
  std::shared_ptr<gqe::physical::relation> plan(
    std::unique_ptr<gqe::expression> condition,
    gqe::join_type_type join_type,
    std::vector<cudf::size_type> projection,
    bool small_left                     = true,
    gqe::execution_backend_type backend = gqe::execution_backend_type::qep_task_graph)
  {
    return plan_over(read(small_left ? "small_table" : "large_table"),
                     read(small_left ? "large_table" : "small_table"),
                     std::move(condition),
                     join_type,
                     std::move(projection),
                     backend);
  }

  /** @brief A read of `table(k STRING, n INT64)`. */
  static std::shared_ptr<gqe::logical::relation> read(std::string table)
  {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"k", "n"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING),
                                   cudf::data_type(cudf::type_id::INT64)},
      std::move(table),
      nullptr);
  }

  /** @brief Plan `left <join_type> right ON condition` for `backend`. */
  std::shared_ptr<gqe::physical::relation> plan_over(
    std::shared_ptr<gqe::logical::relation> left,
    std::shared_ptr<gqe::logical::relation> right,
    std::unique_ptr<gqe::expression> condition,
    gqe::join_type_type join_type,
    std::vector<cudf::size_type> projection,
    gqe::execution_backend_type backend = gqe::execution_backend_type::qep_task_graph)
  {
    auto join = std::make_shared<gqe::logical::join_relation>(
      std::move(left),
      std::move(right),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(condition),
      join_type,
      std::move(projection));
    params.execution_backend = backend;
    gqe::physical_plan_builder builder(catalog.get(), &params);
    builder.limit_checked_output_derivations(derivation_limit);
    auto root   = builder.build(join.get());
    derivations = builder.checked_output_derivations();
    return root;
  }

  /** @brief `column(left) == column(right)`. */
  static std::shared_ptr<gqe::expression> equal(cudf::size_type left, cudf::size_type right)
  {
    return std::make_shared<gqe::equal_expression>(
      std::make_shared<gqe::column_reference_expression>(left),
      std::make_shared<gqe::column_reference_expression>(right));
  }

  /** @brief `SUBSTR(small.k, 1, 1) <> SUBSTR(large.k, 1, 1)`, which the cuDF AST cannot run. */
  static std::shared_ptr<gqe::expression> substr_not_equal()
  {
    return std::make_shared<gqe::not_equal_expression>(
      std::make_shared<gqe::substr_expression>(
        std::make_shared<gqe::column_reference_expression>(0), 0, 1),
      std::make_shared<gqe::substr_expression>(
        std::make_shared<gqe::column_reference_expression>(2), 0, 1));
  }

  std::unique_ptr<gqe::catalog> catalog;
  gqe::optimization_parameters params = gqe::make_optimization_parameters(true);
  /// The bound on checked schema derivations of the next `plan_over` (std::length_error past it).
  std::size_t derivation_limit = std::numeric_limits<std::size_t>::max();
  /// The checked schema derivations of the last `plan_over` that returned.
  std::size_t derivations = 0;
};

/**
 * An inner equi-join residual that the cuDF AST cannot evaluate becomes a filter above a join on
 * the equality keys, which emits every input column; the filter applies the join's projection
 * (before F8: "mixed join residual is not supported by the cuDF AST", Prod-DS query_8).
 */
TEST_F(PlanJoinStringKeyTest, NonAstInnerResidualIsFilteredAfterTheJoin)
{
  auto const root   = plan(std::make_unique<gqe::logical_and_expression>(
                           std::make_shared<gqe::logical_and_expression>(
                             equal(1, 3),
                             std::make_shared<gqe::greater_expression>(
                               std::make_shared<gqe::column_reference_expression>(1),
                               std::make_shared<gqe::column_reference_expression>(3))),
                           substr_not_equal()),
                         gqe::join_type_type::inner,
                           {2, 1});
  auto const filter = std::dynamic_pointer_cast<gqe::physical::filter_relation>(root);
  ASSERT_NE(filter, nullptr) << root->to_string();
  EXPECT_EQ(filter->projection_indices(), (std::vector<cudf::size_type>{2, 1}));
  EXPECT_EQ(filter->condition_unsafe()->to_string(), substr_not_equal()->to_string());
  auto const children = filter->children_unsafe();
  ASSERT_EQ(children.size(), 1u);
  auto const* join = dynamic_cast<gqe::physical::broadcast_join_relation const*>(children[0]);
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 1, 2, 3}));
  // The equality key and the AST-supported conjunct stay in the join.
  auto const kept = std::make_unique<gqe::logical_and_expression>(
    equal(1, 3),
    std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::column_reference_expression>(1),
      std::make_shared<gqe::column_reference_expression>(3)));
  EXPECT_EQ(join->condition()->to_string(), kept->to_string());
  EXPECT_EQ(root->output_data_types(),
            (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING),
                                          cudf::data_type(cudf::type_id::INT64)}));
}

/**
 * Left, semi and anti joins keep their residual: it decides which rows match. The semi/anti joins
 * have the larger input on the left, a shape the base executed.
 */
TEST_F(PlanJoinStringKeyTest, NonInnerJoinsKeepANonAstResidual)
{
  for (auto join_type : {gqe::join_type_type::left,
                         gqe::join_type_type::left_semi,
                         gqe::join_type_type::left_anti}) {
    auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(
      plan(std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
           join_type,
           {0, 1},
           /*small_left=*/join_type == gqe::join_type_type::left));
    ASSERT_NE(join, nullptr);
    EXPECT_NE(join->condition()->to_string().find("substr"), std::string::npos)
      << join->condition()->to_string();
  }
}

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

/** @brief `CAST(column(left) AS type) > CAST(column(right) AS type)` (scale 0 if fixed point). */
std::shared_ptr<gqe::expression> cast_greater(cudf::size_type left,
                                              cudf::size_type right,
                                              cudf::type_id type)
{
  auto const target = type == cudf::type_id::DECIMAL32 || type == cudf::type_id::DECIMAL64 ||
                          type == cudf::type_id::DECIMAL128
                        ? cudf::data_type{type, 0}
                        : cudf::data_type{type};
  return std::make_shared<gqe::greater_expression>(
    std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(left),
                                           target),
    std::make_shared<gqe::cast_expression>(
      std::make_shared<gqe::column_reference_expression>(right), target));
}

}  // namespace

/**
 * The join AST computes every floating-point cast in FLOAT64, so in a split join a FLOAT32
 * comparison next to a non-AST residual moves into the filter above the join with it, where it
 * runs in FLOAT32; a FLOAT64 comparison stays in the join (Codex F8 r1: 20 rows with REAL, 22 with
 * DOUBLE). A BIGINT comparison stays in the join too (Codex F8 r3); a narrower integer cast in a
 * split join is refused (Codex F8a r6, SplitJoinsRefuseNarrowingCastsKeptInTheJoin). A BOOLEAN
 * comparison moves into the filter: the AST computes a cast to BOOL8 as CAST_TO_INT64, which keeps
 * the value instead of its truth value (Codex F8 r4).
 */
TEST_F(PlanJoinStringKeyTest, CastsTheAstWouldWidenAreFilteredAfterTheJoin)
{
  for (auto type : {cudf::type_id::FLOAT32,
                    cudf::type_id::BOOL8,
                    cudf::type_id::FLOAT64,
                    cudf::type_id::INT64}) {
    auto const root =
      plan(std::make_unique<gqe::logical_and_expression>(
             std::make_shared<gqe::logical_and_expression>(equal(0, 2), cast_greater(1, 3, type)),
             substr_not_equal()),
           gqe::join_type_type::inner,
           {0, 2});
    auto const filter = std::dynamic_pointer_cast<gqe::physical::filter_relation>(root);
    ASSERT_NE(filter, nullptr) << root->to_string();
    auto const* join =
      dynamic_cast<gqe::physical::broadcast_join_relation const*>(filter->children_unsafe()[0]);
    ASSERT_NE(join, nullptr);
    auto const filtered = filter->condition_unsafe()->to_string();
    auto const joined   = join->condition()->to_string();
    bool const narrow   = type == cudf::type_id::FLOAT32 || type == cudf::type_id::BOOL8;
    EXPECT_EQ(filtered.find("cast") != std::string::npos, narrow) << filtered;
    EXPECT_EQ(joined.find("cast") != std::string::npos, !narrow) << joined;
  }
}

/**
 * In native decimal mode the parser emits fixed-point casts, which the join AST computes as
 * CAST_TO_FLOAT64 (Codex F8 r2: 56 instead of 92 rows above 2^53). In a split join such a
 * comparison moves into the filter above the join. A join the base engine executed keeps its
 * condition, casts included (Codex F8 r3, KNOWN-GQE-LIMITS B-27): no split, no filter.
 */
TEST_F(PlanJoinStringKeyTest, FixedPointCastsAreFilteredOnlyInSplitJoins)
{
  for (auto type : {cudf::type_id::DECIMAL64, cudf::type_id::DECIMAL128}) {
    for (bool const with_substr : {false, true}) {
      std::unique_ptr<gqe::expression> condition =
        std::make_unique<gqe::logical_and_expression>(equal(0, 2), cast_greater(1, 3, type));
      if (with_substr) {
        condition =
          std::make_unique<gqe::logical_and_expression>(std::move(condition), substr_not_equal());
      }
      auto const root   = plan(std::move(condition), gqe::join_type_type::inner, {0, 2});
      auto const filter = std::dynamic_pointer_cast<gqe::physical::filter_relation>(root);
      if (!with_substr) {
        EXPECT_EQ(filter, nullptr) << root->to_string();
        auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(root);
        ASSERT_NE(join, nullptr) << root->to_string();
        EXPECT_NE(join->condition()->to_string().find("cast"), std::string::npos)
          << join->condition()->to_string();
        continue;
      }
      ASSERT_NE(filter, nullptr) << root->to_string();
      auto const* join =
        dynamic_cast<gqe::physical::broadcast_join_relation const*>(filter->children_unsafe()[0]);
      ASSERT_NE(join, nullptr);
      auto const filtered = filter->condition_unsafe()->to_string();
      EXPECT_NE(filtered.find("cast"), std::string::npos) << filtered;
      if (join->condition() != nullptr) {
        EXPECT_EQ(join->condition()->to_string().find("cast"), std::string::npos)
          << join->condition()->to_string();
      }
    }
  }
}

/**
 * Joins whose residual the join AST supports keep their condition whatever the cast (Codex F8 r3:
 * r3 rejected INTEGER, FLOAT32 and fixed-point casts in LEFT, semi/anti and keyless joins and
 * moved them out of inner joins): inner, LEFT, semi and anti joins are not split. Only shapes the
 * base executed (Codex F8 r5): the semi/anti joins have the larger input on the left, so they
 * build the right input as on the base, and LEFT joins always build the right input.
 */
TEST_F(PlanJoinStringKeyTest, JoinsTheBaseExecutedKeepTheirCasts)
{
  for (auto join_type : {gqe::join_type_type::inner,
                         gqe::join_type_type::left,
                         gqe::join_type_type::left_semi,
                         gqe::join_type_type::left_anti}) {
    for (auto type : {cudf::type_id::INT32,
                      cudf::type_id::INT16,
                      cudf::type_id::FLOAT32,
                      cudf::type_id::DECIMAL64}) {
      bool const semi_anti =
        join_type == gqe::join_type_type::left_semi || join_type == gqe::join_type_type::left_anti;
      auto const root =
        plan(std::make_unique<gqe::logical_and_expression>(equal(0, 2), cast_greater(1, 3, type)),
             join_type,
             semi_anti ? std::vector<cudf::size_type>{0, 1} : std::vector<cudf::size_type>{0, 2},
             /*small_left=*/!semi_anti);
      auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(root);
      ASSERT_NE(join, nullptr) << root->to_string();
      if (semi_anti) { EXPECT_EQ(join->policy(), gqe::physical::broadcast_policy::right); }
      EXPECT_NE(join->condition()->to_string().find("cast"), std::string::npos)
        << join->condition()->to_string();
    }
  }
}

/** A split join lowers to QEP: a hash join on the keys, then the filter and its projection. */
TEST_F(PlanJoinStringKeyTest, SplitJoinsLowerToQep)
{
  unread_table_provider const provider;
  auto const root =
    plan(std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
         gqe::join_type_type::inner,
         {2, 1});
  ASSERT_NE(std::dynamic_pointer_cast<gqe::physical::filter_relation>(root), nullptr);
  auto const identified = gqe::physical::make_identified_plan(root);
  EXPECT_NO_THROW(std::ignore =
                    gqe::qep::physical_qep_transformation(identified, &provider, params));
}

/**
 * A count-only join (empty projection) is not split: QEP lowers no filter with an empty
 * projection, so the join keeps its residual and QEP lowering rejects it loudly, as before F8.
 */
TEST_F(PlanJoinStringKeyTest, CountOnlyJoinsAreNotSplit)
{
  unread_table_provider const provider;
  auto const root =
    plan(std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
         gqe::join_type_type::inner,
         {});
  auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(root);
  ASSERT_NE(join, nullptr) << root->to_string();
  EXPECT_NE(join->condition()->to_string().find("substr"), std::string::npos);
  auto const identified = gqe::physical::make_identified_plan(root);
  try {
    std::ignore = gqe::qep::physical_qep_transformation(identified, &provider, params);
    ADD_FAILURE() << "a count-only join with a non-AST residual was lowered";
  } catch (std::exception const& error) {
    EXPECT_NE(std::string(error.what()).find("mixed join residual is not supported"),
              std::string::npos)
      << error.what();
  }
}

/**
 * Codex F8a r1: legacy_task_graph evaluates computed equality operands as join keys, so its plan
 * stays as on 12ccf29: `a.n = b.n AND SUBSTR(a.k) = SUBSTR(b.k) AND a.n <= b.n` keeps the substring
 * equality in the join. For 70,000 rows per side with one `n` and unique substrings the inequality
 * is redundant, so dropping the substring key would grow the join from 70,000 rows to 70,000^2 =
 * 4,900,000,000 pairs (Codex F8a r2). QEP splits it into a filter after the join.
 */
TEST_F(PlanJoinStringKeyTest, LegacyJoinsKeepComputedKeys)
{
  auto const condition = [] {
    return std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::logical_and_expression>(
        equal(1, 3),
        std::make_shared<gqe::equal_expression>(
          std::make_shared<gqe::substr_expression>(
            std::make_shared<gqe::column_reference_expression>(0), 0, 1),
          std::make_shared<gqe::substr_expression>(
            std::make_shared<gqe::column_reference_expression>(2), 0, 1))),
      std::make_shared<gqe::less_equal_expression>(
        std::make_shared<gqe::column_reference_expression>(1),
        std::make_shared<gqe::column_reference_expression>(3)));
  };
  auto const legacy = plan(condition(),
                           gqe::join_type_type::inner,
                           {0, 2},
                           true,
                           gqe::execution_backend_type::legacy_task_graph);
  auto const join   = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(legacy);
  ASSERT_NE(join, nullptr) << legacy->to_string();
  EXPECT_EQ(join->condition()->to_string(), condition()->to_string());
  EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 2}));
  auto const qep    = plan(condition(), gqe::join_type_type::inner, {0, 2});
  auto const filter = std::dynamic_pointer_cast<gqe::physical::filter_relation>(qep);
  ASSERT_NE(filter, nullptr) << qep->to_string();
  EXPECT_NE(filter->condition_unsafe()->to_string().find("substr"), std::string::npos);
}

/**
 * Codex F8a r1: a conjunct that must move into the filter after the join (a cast the join AST
 * widens, here in an OR) and also contains a cast to an integer type narrower than BIGINT is
 * refused on QEP: the AST computes that cast in INT64, the regular evaluator wraps it (DuckDB
 * (4, 52), the filter (12, 221) on nation). The same OR with a DOUBLE cast stays in the join, and
 * legacy_task_graph plans the REAL case unchanged.
 */
TEST_F(PlanJoinStringKeyTest, MixedCastConjunctsAreRefusedAfterTheJoin)
{
  auto const condition = [](cudf::type_id type, cudf::type_id integer_type = cudf::type_id::INT32) {
    auto const narrowing = std::make_shared<gqe::less_equal_expression>(
      std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                             cudf::data_type{integer_type}),
      std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(3),
                                             cudf::data_type{integer_type}));
    return std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
      std::make_shared<gqe::logical_or_expression>(narrowing, cast_greater(1, 3, type)));
  };
  // FLOAT32: the OR moves after the join; FLOAT64 (Codex F8a r6): the OR stays in the split
  // join's AST, which computes the INTEGER cast in INT64 too. Both are refused.
  for (auto const type : {cudf::type_id::FLOAT32, cudf::type_id::FLOAT64}) {
    try {
      std::ignore = plan(condition(type), gqe::join_type_type::inner, {0, 2});
      ADD_FAILURE() << "a split join with a narrowing cast was planned";
    } catch (std::invalid_argument const& error) {
      EXPECT_NE(std::string_view{error.what()}.find(
                  "GQE does not support an inner join residual that needs a filter after the "
                  "join and contains a cast to an integer type that can change its value"),
                std::string_view::npos)
        << error.what();
    }
  }
  // A BIGINT cast is exact in the AST: the split join keeps the OR and filters the substring.
  auto const control = plan(
    condition(cudf::type_id::FLOAT64, cudf::type_id::INT64), gqe::join_type_type::inner, {0, 2});
  auto const filter  = std::dynamic_pointer_cast<gqe::physical::filter_relation>(control);
  ASSERT_NE(filter, nullptr) << control->to_string();
  EXPECT_EQ(filter->condition_unsafe()->to_string(), substr_not_equal()->to_string());
  auto const legacy = plan(condition(cudf::type_id::FLOAT32),
                           gqe::join_type_type::inner,
                           {0, 2},
                           true,
                           gqe::execution_backend_type::legacy_task_graph);
  ASSERT_NE(std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(legacy), nullptr)
    << legacy->to_string();
}

/**
 * Codex F8a r2: the narrowing-cast guard infers the input type of a moved cast, and a column
 * reference reads its type by unchecked index. A moved conjunct referencing a column outside the
 * joined width (here 9 of 4) is rejected with std::out_of_range before any type is inferred, also
 * beneath an OR and a CASE.
 */
TEST_F(PlanJoinStringKeyTest, MovedCastsWithInvalidColumnReferencesAreRejected)
{
  auto const bad_cast = [] {
    return std::make_shared<gqe::cast_expression>(
      std::make_shared<gqe::column_reference_expression>(9), cudf::data_type{cudf::type_id::INT32});
  };
  auto const moved = [&](bool in_case) -> std::shared_ptr<gqe::expression> {
    std::shared_ptr<gqe::expression> value = bad_cast();
    if (in_case) {
      value = std::make_shared<gqe::if_then_else_expression>(
        cast_greater(1, 3, cudf::type_id::FLOAT32), value, bad_cast());
    }
    return std::make_shared<gqe::logical_or_expression>(
      std::make_shared<gqe::less_equal_expression>(
        value,
        std::make_shared<gqe::cast_expression>(
          std::make_shared<gqe::column_reference_expression>(3),
          cudf::data_type{cudf::type_id::INT32})),
      cast_greater(1, 3, cudf::type_id::FLOAT32));
  };
  for (bool const in_case : {false, true}) {
    auto condition = std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
      moved(in_case));
    try {
      std::ignore = plan(std::move(condition), gqe::join_type_type::inner, {0, 2});
      ADD_FAILURE() << "a moved conjunct with an invalid column reference was planned, in_case="
                    << in_case;
    } catch (std::out_of_range const& error) {
      EXPECT_NE(std::string_view{error.what()}.find("logical column index 9 is out of range for "
                                                    "4 columns"),
                std::string_view::npos)
        << error.what();
    }
  }
}

/**
 * Codex F8a r2: casts that cannot change their input (to the same type, or from a narrower integer
 * of a compatible sign) are not narrowing, so a moved conjunct holding them is still split after
 * the join, also beneath a nested OR and a CASE. A CASE branch with a narrowing cast is refused.
 */
TEST_F(PlanJoinStringKeyTest, ExactIntegerCastsAreMovedAfterTheJoin)
{
  auto const to = [](std::shared_ptr<gqe::expression> value, cudf::type_id type) {
    return std::make_shared<gqe::cast_expression>(std::move(value), cudf::data_type{type});
  };
  // The conjunct that moves into the filter: a nested OR around `exact`.
  auto const moved = [&](std::shared_ptr<gqe::expression> exact) {
    return std::make_shared<gqe::logical_or_expression>(
      std::make_shared<gqe::logical_or_expression>(
        std::make_shared<gqe::less_equal_expression>(
          exact, to(std::make_shared<gqe::literal_expression<int32_t>>(7), cudf::type_id::INT32)),
        cast_greater(1, 3, cudf::type_id::FLOAT32)),
      cast_greater(3, 1, cudf::type_id::FLOAT32));
  };
  auto const condition = [&](std::shared_ptr<gqe::expression> exact) {
    return std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()), moved(exact));
  };
  auto const int16_value = [] { return std::make_shared<gqe::literal_expression<int16_t>>(5); };
  auto const uint8_value = [] { return std::make_shared<gqe::literal_expression<uint8_t>>(5); };
  std::vector<std::shared_ptr<gqe::expression>> const exact{
    // identity cast
    to(std::make_shared<gqe::literal_expression<int32_t>>(5), cudf::type_id::INT32),
    // signed widening
    to(int16_value(), cudf::type_id::INT32),
    // unsigned to wider signed
    to(uint8_value(), cudf::type_id::INT16),
    // CASE with exact casts in both branches
    std::make_shared<gqe::if_then_else_expression>(
      cast_greater(1, 3, cudf::type_id::FLOAT32),
      to(int16_value(), cudf::type_id::INT32),
      to(std::make_shared<gqe::literal_expression<int32_t>>(5), cudf::type_id::INT32)),
  };
  for (auto const& value : exact) {
    auto const planned = plan(condition(value), gqe::join_type_type::inner, {0, 2});
    auto const filter  = std::dynamic_pointer_cast<gqe::physical::filter_relation>(planned);
    ASSERT_NE(filter, nullptr) << value->to_string() << "\n" << planned->to_string();
    // The whole nested OR moves into the filter after the SUBSTR conjunct; the join keeps the key.
    auto const expected_filter =
      std::make_shared<gqe::logical_and_expression>(substr_not_equal(), moved(value));
    EXPECT_EQ(filter->condition_unsafe()->to_string(), expected_filter->to_string());
    EXPECT_EQ(filter->projection_indices(), (std::vector<cudf::size_type>{0, 2}));
    auto const children = filter->children_unsafe();
    ASSERT_EQ(children.size(), 1U);
    auto const* join = dynamic_cast<gqe::physical::broadcast_join_relation const*>(children[0]);
    ASSERT_NE(join, nullptr) << children[0]->to_string();
    EXPECT_EQ(join->condition()->to_string(), equal(1, 3)->to_string());
    EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 1, 2, 3}));
  }
  auto const narrowing = std::make_shared<gqe::if_then_else_expression>(
    cast_greater(1, 3, cudf::type_id::FLOAT32),
    to(int16_value(), cudf::type_id::INT32),
    to(std::make_shared<gqe::column_reference_expression>(1), cudf::type_id::INT32));
  try {
    std::ignore = plan(condition(narrowing), gqe::join_type_type::inner, {0, 2});
    ADD_FAILURE() << "a CASE branch with a narrowing cast was moved after the join";
  } catch (std::invalid_argument const& error) {
    EXPECT_NE(std::string_view{error.what()}.find("contains a cast to an integer type that can "
                                                  "change its value"),
              std::string_view::npos)
      << error.what();
  }
}

/**
 * Codex F8a r3: a CASE whose branches have different inferred types (INT32 and INT64) beneath a
 * cast to SMALLINT; gqe's if_then_else data_type() asserts equal branch types, so the guard must
 * not call it. The moved cast is refused (its input type cannot be determined) instead of
 * aborting.
 */
TEST_F(PlanJoinStringKeyTest, MixedTypeCaseUnderAMovedCastIsRefused)
{
  auto const mixed_case = std::make_shared<gqe::if_then_else_expression>(
    std::make_shared<gqe::less_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                           std::make_shared<gqe::column_reference_expression>(3)),
    std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                           cudf::data_type{cudf::type_id::INT32}),
    std::make_shared<gqe::add_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                          std::make_shared<gqe::column_reference_expression>(3)));
  auto condition = std::make_unique<gqe::logical_and_expression>(
    std::make_shared<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
    std::make_shared<gqe::logical_or_expression>(
      std::make_shared<gqe::less_equal_expression>(
        std::make_shared<gqe::cast_expression>(mixed_case, cudf::data_type{cudf::type_id::INT16}),
        std::make_shared<gqe::literal_expression<int16_t>>(3)),
      cast_greater(1, 3, cudf::type_id::FLOAT32)));
  try {
    std::ignore = plan(std::move(condition), gqe::join_type_type::inner, {0, 2});
    ADD_FAILURE() << "a cast over a mixed-type CASE was moved after the join";
  } catch (std::invalid_argument const& error) {
    EXPECT_NE(std::string_view{error.what()}.find("contains a cast to an integer type that can "
                                                  "change its value"),
              std::string_view::npos)
      << error.what();
  }
}

/**
 * Codex F8a r3: a split join emits all input columns and the filter above it applies the original
 * projection, so that projection is checked against the joined width (both bounds) before the
 * split is built, with QEP's join message.
 */
TEST_F(PlanJoinStringKeyTest, SplitJoinsCheckTheOriginalProjection)
{
  for (auto const& projection :
       {std::vector<cudf::size_type>{-1, 2}, std::vector<cudf::size_type>{0, 4}}) {
    try {
      std::ignore =
        plan(std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
             gqe::join_type_type::inner,
             projection);
      ADD_FAILURE() << "a split join with projection index " << projection.front() << ", "
                    << projection.back() << " was planned";
    } catch (std::exception const& error) {
      EXPECT_NE(std::string_view{error.what()}.find("join projection index is out of range"),
                std::string_view::npos)
        << error.what();
    }
  }
}

namespace {

/**
 * @brief A logical read of `small_table(k STRING, n INT64)` that counts its type lookups and fails
 * fast past `limit`: every logical schema derivation of a plan above it ends here, so the count
 * bounds the planner's logical schema work, and an exponential traversal throws instead of hanging.
 */
class counting_logical_read final : public gqe::logical::read_relation {
 public:
  explicit counting_logical_read(std::size_t limit)
    : gqe::logical::read_relation(
        {},
        {"k", "n"},
        {cudf::data_type(cudf::type_id::STRING), cudf::data_type(cudf::type_id::INT64)},
        "small_table",
        nullptr),
      _limit(limit)
  {
  }

  [[nodiscard]] std::vector<cudf::data_type> data_types() const override
  {
    if (++_lookups > _limit) {
      throw std::runtime_error("counting_logical_read: type lookups exceed the linear bound");
    }
    return gqe::logical::read_relation::data_types();
  }

  [[nodiscard]] std::size_t lookups() const noexcept { return _lookups; }

 private:
  std::size_t _limit;
  mutable std::size_t _lookups = 0;
};

/** @brief The height of `value`'s expression tree (a leaf has height 1). */
std::size_t expression_height(gqe::expression const& value)
{
  std::size_t height = 0;
  for (auto const* child : value.children()) {
    height = std::max(height, expression_height(*child));
  }
  return height + 1;
}

/** @brief The number of leaves of the AND tree at the top of `value`. */
std::size_t conjunct_count(gqe::expression const& value)
{
  if (auto const* conjunction = dynamic_cast<gqe::logical_and_expression const*>(&value)) {
    std::size_t count = 0;
    for (auto const* child : conjunction->children()) {
      count += conjunct_count(*child);
    }
    return count;
  }
  return 1;
}

}  // namespace

/**
 * Codex F8a r4: the planner derives no logical schema of a join input unless the join is split,
 * and a split reads the physical inputs' types, which are linear in a shared UNION ALL chain. With
 * U0 a read and Ui = UNION ALL(Ui-1, Ui-1), a logical schema lookup visits 2^i leaves; the
 * counting leaf throws past a linear bound instead. Checked for an unsplit QEP join, a split QEP
 * join and the same join on legacy_task_graph.
 */
TEST_F(PlanJoinStringKeyTest, SharedUnionInputsKeepSchemaLookupsLinear)
{
  constexpr std::size_t depth = 40;
  constexpr std::size_t bound = 10 * depth;
  struct join_case {
    bool split;
    gqe::execution_backend_type backend;
  };
  for (auto const& [split, backend] :
       {join_case{false, gqe::execution_backend_type::qep_task_graph},
        join_case{true, gqe::execution_backend_type::qep_task_graph},
        join_case{true, gqe::execution_backend_type::legacy_task_graph}}) {
    auto leaf = std::make_shared<counting_logical_read>(bound);
    std::vector<std::shared_ptr<gqe::logical::relation>> levels{leaf};
    for (std::size_t level = 1; level <= depth; ++level) {
      levels.push_back(std::make_shared<gqe::logical::set_relation>(
        levels.back(), levels.back(), gqe::logical::set_relation::set_union_all));
    }
    std::unique_ptr<gqe::expression> condition =
      split ? std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal())
            : equality_condition();
    std::shared_ptr<gqe::physical::relation> root;
    derivation_limit = bound;
    ASSERT_NO_THROW(root = plan_over(levels.back(),
                                     read("large_table"),
                                     std::move(condition),
                                     gqe::join_type_type::inner,
                                     {0, 2},
                                     backend))
      << "split=" << split << " backend=" << gqe::to_string(backend);
    EXPECT_LE(leaf->lookups(), bound);
    bool const is_split =
      std::dynamic_pointer_cast<gqe::physical::filter_relation>(root) != nullptr;
    // Codex F8a r6, r7: each union, the leaf and the right input are derived once by a split join;
    // an unsplit or legacy join derives none.
    if (split && backend == gqe::execution_backend_type::qep_task_graph) {
      EXPECT_LE(derivations, depth + 2);
      EXPECT_GE(derivations, depth);
    } else {
      EXPECT_EQ(derivations, 0U) << "split=" << split << " backend=" << gqe::to_string(backend);
    }
    // Never print the shared graph: its text expands every shared input (Codex F8a r5).
    EXPECT_EQ(is_split, split && backend == gqe::execution_backend_type::qep_task_graph)
      << "backend=" << gqe::to_string(backend) << " depth=" << depth
      << " root type=" << static_cast<int>(root->type());
    EXPECT_EQ(root->output_data_types(),
              (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING),
                                            cudf::data_type(cudf::type_id::STRING)}));
  }
}

/**
 * Codex F8a r4: a join input whose own projection is out of range (a filter over two columns with
 * projection {0, 2}). The base builder planned such joins without reading the input's schema and
 * QEP lowering rejected the filter (physical/filter.cpp). An unsplit QEP join and a legacy join
 * still plan as on the base, and QEP lowering still rejects the unsplit join; a split join reads
 * the inputs' checked physical types and is rejected while it is planned. No unchecked logical
 * schema lookup runs.
 */
TEST_F(PlanJoinStringKeyTest, InvalidInputProjectionsAreRejected)
{
  auto const bad_filter = [] {
    return std::make_shared<gqe::logical::filter_relation>(
      read("small_table"),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::make_unique<gqe::literal_expression<bool>>(true),
      std::vector<cudf::size_type>{0, 2});
  };
  auto const split_condition = [&] {
    return std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal());
  };
  try {
    std::ignore = plan_over(
      bad_filter(), read("large_table"), split_condition(), gqe::join_type_type::inner, {0, 2});
    ADD_FAILURE() << "a split join over an invalid input projection was planned";
  } catch (std::exception const& error) {
    EXPECT_NE(
      std::string_view{error.what()}.find("projection index 2 is out of range for 2 columns"),
      std::string_view::npos)
      << error.what();
  }

  unread_table_provider const provider;
  std::shared_ptr<gqe::physical::relation> unsplit;
  ASSERT_NO_THROW(
    unsplit = plan_over(
      bad_filter(), read("large_table"), equality_condition(), gqe::join_type_type::inner, {0, 2}));
  auto const identified = gqe::physical::make_identified_plan(unsplit);
  EXPECT_ANY_THROW(std::ignore =
                     gqe::qep::physical_qep_transformation(identified, &provider, params));

  EXPECT_NO_THROW(std::ignore = plan_over(bad_filter(),
                                          read("large_table"),
                                          split_condition(),
                                          gqe::join_type_type::inner,
                                          {0, 2},
                                          gqe::execution_backend_type::legacy_task_graph));
}

/**
 * Codex F8a r4: the moved conjuncts are rebuilt as a balanced AND tree, so a long residual does not
 * become a deep expression (512 moved conjuncts as a left-deep chain would need more than 1,000
 * nested protobuf messages, and every recursive clone and evaluation would follow the chain). The
 * input here is the left-deep chain the parser produces.
 */
TEST_F(PlanJoinStringKeyTest, MovedConjunctionsAreBalanced)
{
  constexpr std::size_t moved                = 512;
  std::shared_ptr<gqe::expression> condition = equal(1, 3);
  for (std::size_t i = 0; i < moved; ++i) {
    condition =
      std::make_shared<gqe::logical_and_expression>(std::move(condition), substr_not_equal());
  }
  auto const root   = plan(condition->clone(), gqe::join_type_type::inner, {0, 2});
  auto const filter = std::dynamic_pointer_cast<gqe::physical::filter_relation>(root);
  ASSERT_NE(filter, nullptr);
  auto const* moved_condition = filter->condition_unsafe();
  ASSERT_NE(moved_condition, nullptr);
  EXPECT_EQ(conjunct_count(*moved_condition), moved);
  // ceil(log2(512)) = 9 AND levels above the three levels of `substr_not_equal()`.
  EXPECT_EQ(expression_height(*moved_condition), 9U + expression_height(*substr_not_equal()));
  auto const children = filter->children_unsafe();
  ASSERT_EQ(children.size(), 1U);
  auto const* join = dynamic_cast<gqe::physical::broadcast_join_relation const*>(children[0]);
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->condition()->to_string(), equal(1, 3)->to_string());
}

namespace {

/**
 * @brief A column reference that counts its type lookups (`data_type`) in a counter shared by its
 * clones (the builder clones logical expressions into physical ones) and fails fast past `limit`,
 * so an exponential schema derivation above it throws instead of hanging.
 */
class counting_column_reference final : public gqe::column_reference_expression {
 public:
  struct counter {
    std::size_t limit;
    std::size_t lookups = 0;
  };

  counting_column_reference(cudf::size_type column_idx, std::shared_ptr<counter> count)
    : gqe::column_reference_expression(column_idx), _count(std::move(count))
  {
  }

  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const override
  {
    if (++_count->lookups > _count->limit) {
      throw std::runtime_error("counting_column_reference: type lookups exceed the linear bound");
    }
    return gqe::column_reference_expression::data_type(column_types);
  }

  [[nodiscard]] std::unique_ptr<gqe::expression> clone() const override
  {
    return std::make_unique<counting_column_reference>(column_idx(), _count);
  }

 private:
  std::shared_ptr<counter> _count;
};

/** @brief `Project(column 0, column 1)` of `small_table` with counting references. */
std::shared_ptr<gqe::logical::relation> counting_project(
  std::shared_ptr<gqe::logical::relation> input,
  std::shared_ptr<counting_column_reference::counter> count)
{
  std::vector<std::unique_ptr<gqe::expression>> columns;
  columns.push_back(std::make_unique<counting_column_reference>(0, count));
  columns.push_back(std::make_unique<counting_column_reference>(1, count));
  return std::make_shared<gqe::logical::project_relation>(
    std::move(input), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(columns));
}

}  // namespace

/**
 * Codex F8a r5: a split join over a chain of 40 aggregates (one grouping key, one MAX measure each,
 * over a projection with counting column references). Deriving each aggregate's schema by asking
 * its input twice (key and measure) takes 2^40 lookups; the split reads one memoized, checked
 * schema per relation.
 */
TEST_F(PlanJoinStringKeyTest, AggregateChainsKeepSchemaLookupsLinear)
{
  constexpr std::size_t depth = 40;
  constexpr std::size_t bound = 10 * depth;
  auto count =
    std::make_shared<counting_column_reference::counter>(counting_column_reference::counter{bound});
  auto level = counting_project(read("small_table"), count);
  for (std::size_t i = 1; i <= depth; ++i) {
    std::vector<std::unique_ptr<gqe::expression>> keys;
    keys.push_back(std::make_unique<gqe::column_reference_expression>(0));
    std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> measures;
    measures.emplace_back(cudf::aggregation::Kind::MAX,
                          std::make_unique<gqe::column_reference_expression>(1));
    level = std::make_shared<gqe::logical::aggregate_relation>(
      level,
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(keys),
      std::move(measures));
  }
  std::shared_ptr<gqe::physical::relation> root;
  // Codex F8a r6: the checked derivation itself is bounded, so a derivation without memoization
  // fails fast (std::length_error) instead of visiting 2^40 inputs.
  derivation_limit = bound;
  ASSERT_NO_THROW(
    root = plan_over(level,
                     read("large_table"),
                     std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
                     gqe::join_type_type::inner,
                     {0, 2}))
    << "depth=" << depth;
  EXPECT_LE(count->lookups, bound);
  // The 40 levels, the projection, its read and the right read, each once.
  EXPECT_LE(derivations, depth + 3);
  EXPECT_GE(derivations, depth);
  EXPECT_NE(std::dynamic_pointer_cast<gqe::physical::filter_relation>(root), nullptr)
    << "depth=" << depth << " root type=" << static_cast<int>(root->type());
}

/**
 * Codex F8a r5: a split join over a shared join chain Ji = JOIN(Ji-1, Ji-1) on column 1 with the
 * fixed projection {0, 1}, over a projection with counting column references; a derivation that
 * asks both inputs of every join visits the bottom 2^40 times.
 */
TEST_F(PlanJoinStringKeyTest, SharedJoinChainsKeepSchemaLookupsLinear)
{
  constexpr std::size_t depth = 40;
  constexpr std::size_t bound = 10 * depth;
  auto count =
    std::make_shared<counting_column_reference::counter>(counting_column_reference::counter{bound});
  auto level = counting_project(read("small_table"), count);
  for (std::size_t i = 1; i <= depth; ++i) {
    level = std::make_shared<gqe::logical::join_relation>(
      level,
      level,
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      equal(1, 3)->clone(),
      gqe::join_type_type::inner,
      std::vector<cudf::size_type>{0, 1});
  }
  std::shared_ptr<gqe::physical::relation> root;
  // Codex F8a r6: the checked derivation itself is bounded, so a derivation without memoization
  // fails fast (std::length_error) instead of visiting 2^40 inputs.
  derivation_limit = bound;
  ASSERT_NO_THROW(
    root = plan_over(level,
                     read("large_table"),
                     std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal()),
                     gqe::join_type_type::inner,
                     {0, 2}))
    << "depth=" << depth;
  EXPECT_LE(count->lookups, bound);
  // The 40 levels, the projection, its read and the right read, each once.
  EXPECT_LE(derivations, depth + 3);
  EXPECT_GE(derivations, depth);
  EXPECT_NE(std::dynamic_pointer_cast<gqe::physical::filter_relation>(root), nullptr)
    << "depth=" << depth << " root type=" << static_cast<int>(root->type());
}

/**
 * Codex F8a r5: negative projection indices in a filter or a join below a split join, and a
 * projection that references column 2 of a two-column input, are rejected while the split join
 * is planned, before any type is read by index.
 */
TEST_F(PlanJoinStringKeyTest, NestedInvalidIndicesAreRejectedBeforeASplit)
{
  auto const split_condition = [&] {
    return std::make_unique<gqe::logical_and_expression>(equal(1, 3), substr_not_equal());
  };
  auto const filter = [] {
    return std::make_shared<gqe::logical::filter_relation>(
      read("small_table"),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::make_unique<gqe::literal_expression<bool>>(true),
      std::vector<cudf::size_type>{-1, 0});
  };
  auto const join = [] {
    return std::make_shared<gqe::logical::join_relation>(
      read("small_table"),
      read("large_table"),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      equal(0, 2)->clone(),
      gqe::join_type_type::inner,
      std::vector<cudf::size_type>{-1, 0});
  };
  auto const project = [] {
    std::vector<std::unique_ptr<gqe::expression>> columns;
    columns.push_back(std::make_unique<gqe::column_reference_expression>(0));
    columns.push_back(std::make_unique<gqe::column_reference_expression>(2));
    return std::make_shared<gqe::logical::project_relation>(
      read("small_table"),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(columns));
  };
  struct invalid_input {
    char const* name;
    std::shared_ptr<gqe::logical::relation> relation;
    char const* message;
  };
  for (auto const& [name, input, message] :
       {invalid_input{"filter", filter(), "projection index -1 is out of range for 2 columns"},
        invalid_input{"join", join(), "projection index -1 is out of range for 4 columns"},
        invalid_input{
          "project", project(), "logical column index 2 is out of range for 2 columns"}}) {
    try {
      std::ignore = plan_over(
        input, read("large_table"), split_condition(), gqe::join_type_type::inner, {0, 2});
      ADD_FAILURE() << "a split join over an invalid " << name << " was planned";
    } catch (std::out_of_range const& error) {
      EXPECT_NE(std::string_view{error.what()}.find(message), std::string_view::npos)
        << name << ": " << error.what();
    }
  }
}

/**
 * Codex F8a r6: a split join keeps its AST-supported conjuncts in the join, whose AST computes an
 * integer cast in INT64: a TRY_CAST (the parser drops its NULL-on-overflow) or CAST to a narrower
 * integer keeps an overflowing value there (Flight inner_try_cast_boundary_non_ast with `>`:
 * DuckDB 36 / 368, INT64 casts 62 / 915). A split join with such a cast in the join part is refused
 * like one in the moved part; the same residual without the non-AST conjunct is not split and keeps
 * its cast, as on the base.
 */
TEST_F(PlanJoinStringKeyTest, SplitJoinsRefuseNarrowingCastsKeptInTheJoin)
{
  auto const narrowing = [](bool greater) -> std::shared_ptr<gqe::expression> {
    auto left = std::make_shared<gqe::cast_expression>(
      std::make_shared<gqe::column_reference_expression>(1), cudf::data_type{cudf::type_id::INT32});
    auto right = std::make_shared<gqe::cast_expression>(
      std::make_shared<gqe::column_reference_expression>(3), cudf::data_type{cudf::type_id::INT32});
    if (greater) { return std::make_shared<gqe::greater_expression>(left, right); }
    return std::make_shared<gqe::less_equal_expression>(left, right);
  };
  for (bool const greater : {false, true}) {
    try {
      std::ignore =
        plan(std::make_unique<gqe::logical_and_expression>(
               std::make_shared<gqe::logical_and_expression>(equal(0, 2), narrowing(greater)),
               substr_not_equal()),
             gqe::join_type_type::inner,
             {0, 2});
      ADD_FAILURE() << "a split join kept a narrowing cast in its AST (greater=" << greater << ")";
    } catch (std::invalid_argument const& error) {
      EXPECT_NE(std::string_view{error.what()}.find(
                  "GQE does not support an inner join residual that needs a filter after the "
                  "join and contains a cast to an integer type that can change its value"),
                std::string_view::npos)
        << error.what();
    }
    auto const unsplit =
      plan(std::make_unique<gqe::logical_and_expression>(equal(0, 2), narrowing(greater)),
           gqe::join_type_type::inner,
           {0, 2});
    auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(unsplit);
    ASSERT_NE(join, nullptr) << "greater=" << greater;
    EXPECT_EQ(join->condition()->to_string(),
              gqe::logical_and_expression(equal(0, 2), narrowing(greater)).to_string());
  }
}

/**
 * Codex F8a r6: an ordered window plans as a join of the input with a generated identifier and
 * the window; the window's emitted columns are not derived, so a join over it is not split and
 * keeps its condition (QEP rejects ordered windows and generated identifiers before and after).
 */
TEST_F(PlanJoinStringKeyTest, JoinsOverOrderedWindowsAreNotSplit)
{
  std::vector<std::unique_ptr<gqe::expression>> arguments;
  arguments.push_back(std::make_unique<gqe::column_reference_expression>(1));
  std::vector<std::unique_ptr<gqe::expression>> order_by;
  order_by.push_back(std::make_unique<gqe::column_reference_expression>(1));
  std::vector<std::unique_ptr<gqe::expression>> partition_by;
  partition_by.push_back(std::make_unique<gqe::column_reference_expression>(0));
  auto window = std::make_shared<gqe::logical::window_relation>(
    read("small_table"),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    cudf::aggregation::Kind::SUM,
    std::move(arguments),
    std::move(order_by),
    std::move(partition_by),
    std::vector<cudf::order>{cudf::order::ASCENDING},
    gqe::window_frame_bound::unbounded(),
    gqe::window_frame_bound::unbounded());
  // window(k, n, w) JOIN large(k, n) ON w.n = large.n AND SUBSTR(w.k) <> SUBSTR(large.k)
  auto const substr = [](cudf::size_type column) {
    return std::make_shared<gqe::substr_expression>(
      std::make_shared<gqe::column_reference_expression>(column), 0, 1);
  };
  auto condition = std::make_unique<gqe::logical_and_expression>(
    equal(1, 4), std::make_shared<gqe::not_equal_expression>(substr(0), substr(3)));
  auto const expected = condition->to_string();
  auto const root     = plan_over(
    window, read("large_table"), std::move(condition), gqe::join_type_type::inner, {2, 4});
  auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(root);
  ASSERT_NE(join, nullptr) << "root type=" << static_cast<int>(root->type());
  ASSERT_NE(join->condition(), nullptr);
  EXPECT_EQ(join->condition()->to_string(), expected);
}

namespace {

/** @brief `plan` refuses `condition` with an `std::invalid_argument` holding `message`. */
template <typename Plan>
void expect_refused(Plan&& plan,
                    std::unique_ptr<gqe::expression> condition,
                    std::string_view message)
{
  auto const text = condition->to_string();
  try {
    std::ignore = plan(std::move(condition));
    ADD_FAILURE() << "a split join was planned: " << text;
  } catch (std::invalid_argument const& error) {
    EXPECT_NE(std::string_view{error.what()}.find(message), std::string_view::npos) << text << "\n"
                                                                                    << error.what();
  }
}

}  // namespace

/**
 * Codex F8a r7: the join AST computes every integer cast in INT64 and the filter after the join in
 * the target type, which truncates a fractional value; BIGINT targets are no exception
 * (CAST((CAST(a.n_nationkey AS DOUBLE) - CAST(b.n_nationkey AS DOUBLE)) * 0.75 AS BIGINT) > 0 on
 * nation: DuckDB 1.5.6 (46, 764), truncation (41, 714)). A split join with a cast to BIGINT of a
 * DOUBLE value in either part is refused; the same cast of a BIGINT column is exact and splits,
 * and the same residual without the non-AST conjunct is not split and keeps its cast.
 */
TEST_F(PlanJoinStringKeyTest, SplitJoinsRefuseInexactBigintCasts)
{
  auto const to = [](std::shared_ptr<gqe::expression> value, cudf::type_id type) {
    return std::make_shared<gqe::cast_expression>(std::move(value), cudf::data_type{type});
  };
  auto const column = [](cudf::size_type index) {
    return std::make_shared<gqe::column_reference_expression>(index);
  };
  // CAST(CAST(n AS DOUBLE) AS BIGINT) > large.n: an AST conjunct, kept in the join.
  auto const kept = [&](bool exact) -> std::shared_ptr<gqe::expression> {
    auto const value =
      exact ? std::shared_ptr<gqe::expression>(column(1)) : to(column(1), cudf::type_id::FLOAT64);
    return std::make_shared<gqe::greater_expression>(to(value, cudf::type_id::INT64), column(3));
  };
  auto const planner = [&](std::unique_ptr<gqe::expression> condition) {
    return plan(std::move(condition), gqe::join_type_type::inner, {0, 2});
  };
  auto const message = "contains a cast to an integer type that can change its value";
  // Kept in the join's AST.
  expect_refused(
    planner,
    std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::logical_and_expression>(equal(0, 2), kept(false)), substr_not_equal()),
    message);
  // Moved after the join (in an OR with the substring comparison).
  expect_refused(
    planner,
    std::make_unique<gqe::logical_and_expression>(
      equal(0, 2), std::make_shared<gqe::logical_or_expression>(kept(false), substr_not_equal())),
    message);
  auto const exact = planner(std::make_unique<gqe::logical_and_expression>(
    std::make_shared<gqe::logical_and_expression>(equal(0, 2), kept(true)), substr_not_equal()));
  ASSERT_NE(std::dynamic_pointer_cast<gqe::physical::filter_relation>(exact), nullptr)
    << exact->to_string();
  auto const unsplit =
    planner(std::make_unique<gqe::logical_and_expression>(equal(0, 2), kept(false)));
  auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(unsplit);
  ASSERT_NE(join, nullptr) << unsplit->to_string();
  EXPECT_EQ(join->condition()->to_string(),
            gqe::logical_and_expression(equal(0, 2), kept(false)).to_string());
}

/**
 * Codex F8a r9: the join AST lowers every integer cast as CAST_TO_INT64, so a UINT64 value of 2^63
 * or more turns negative and comparisons across 2^63 reverse. Over UINT64 columns with the values
 * 0, 2^63 - 1, 2^63 and 2^64 - 1, `CAST(a.u AS UBIGINT) > CAST(b.u AS UBIGINT)` holds for six pairs
 * in DuckDB 1.5.6; the signed model keeps only (2^63 - 1, 0) and (2^64 - 1, 2^63) of them and adds
 * four others. A split join with a cast to UINT64 in either part is refused; the same residual
 * without the non-AST conjunct is not split and keeps its cast as on the base.
 */
TEST_F(PlanJoinStringKeyTest, SplitJoinsRefuseUint64Casts)
{
  for (auto const& [name, rows] :
       {std::pair<std::string, int64_t>{"small_unsigned", 4}, {"large_unsigned", 1000}}) {
    catalog->register_table(name,
                            {{"k", cudf::data_type(cudf::type_id::STRING)},
                             {"u", cudf::data_type(cudf::type_id::UINT64)}},
                            gqe::storage_kind::system_memory{},
                            gqe::partitioning_schema_kind::none{},
                            std::vector<std::vector<std::string>>{});
    catalog->statistics(name)->add_rows(rows);
  }
  auto const read_unsigned = [](std::string table) {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"k", "u"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING),
                                   cudf::data_type(cudf::type_id::UINT64)},
      std::move(table),
      nullptr);
  };
  auto const planner = [&](std::unique_ptr<gqe::expression> condition) {
    return plan_over(read_unsigned("small_unsigned"),
                     read_unsigned("large_unsigned"),
                     std::move(condition),
                     gqe::join_type_type::inner,
                     {0, 2});
  };
  auto const as_uint64 = [](cudf::size_type index) {
    return std::make_shared<gqe::cast_expression>(
      std::make_shared<gqe::column_reference_expression>(index),
      cudf::data_type{cudf::type_id::UINT64});
  };
  // CAST(small.u AS UBIGINT) > CAST(large.u AS UBIGINT): an AST conjunct.
  auto const greater = [&]() -> std::shared_ptr<gqe::expression> {
    return std::make_shared<gqe::greater_expression>(as_uint64(1), as_uint64(3));
  };
  auto const message = "contains a cast to an integer type that can change its value";
  // Kept in the join's AST.
  expect_refused(
    planner,
    std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::logical_and_expression>(equal(0, 2), greater()), substr_not_equal()),
    message);
  // Moved after the join (in an OR with the substring comparison).
  expect_refused(
    planner,
    std::make_unique<gqe::logical_and_expression>(
      equal(0, 2), std::make_shared<gqe::logical_or_expression>(greater(), substr_not_equal())),
    message);
  auto const unsplit =
    planner(std::make_unique<gqe::logical_and_expression>(equal(0, 2), greater()));
  auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(unsplit);
  ASSERT_NE(join, nullptr) << unsplit->to_string();
  EXPECT_EQ(join->condition()->to_string(),
            gqe::logical_and_expression(equal(0, 2), greater()).to_string());
}

/**
 * Codex F8a r7: gqe divides integers in INT64 with truncation, DuckDB's `/` does not
 * (a.n_nationkey / 2 > b.n_nationkey on nation: DuckDB 1.5.6 (27, 463), gqe (26, 460)). A split
 * join with an integer division in either part (kept in the join, or moved after it inside a CASE)
 * is refused; a division of DOUBLE casts (Prod-DS query_50) splits, and an unsplit join keeps its
 * integer division as on the base.
 */
TEST_F(PlanJoinStringKeyTest, SplitJoinsRefuseIntegerDivision)
{
  auto const column = [](cudf::size_type index) {
    return std::make_shared<gqe::column_reference_expression>(index);
  };
  auto const to_double = [](std::shared_ptr<gqe::expression> value) {
    return std::make_shared<gqe::cast_expression>(std::move(value),
                                                  cudf::data_type{cudf::type_id::FLOAT64});
  };
  // small.n / 2 > large.n, or the same with DOUBLE operands.
  auto const halved = [&](bool as_double) -> std::shared_ptr<gqe::expression> {
    std::shared_ptr<gqe::expression> numerator = column(1);
    std::shared_ptr<gqe::expression> two   = std::make_shared<gqe::literal_expression<int64_t>>(2);
    std::shared_ptr<gqe::expression> other = column(3);
    if (as_double) {
      numerator = to_double(numerator);
      two       = to_double(two);
      other     = to_double(other);
    }
    return std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::divide_expression>(numerator, two), other);
  };
  // CASE WHEN small.n > large.n THEN halved ELSE FALSE END: not an AST conjunct, so it moves.
  auto const in_case = [&](bool as_double) -> std::shared_ptr<gqe::expression> {
    return std::make_shared<gqe::if_then_else_expression>(
      std::make_shared<gqe::greater_expression>(column(1), column(3)),
      halved(as_double),
      std::make_shared<gqe::literal_expression<bool>>(false));
  };
  auto const planner = [&](std::unique_ptr<gqe::expression> condition) {
    return plan(std::move(condition), gqe::join_type_type::inner, {0, 2});
  };
  auto const message = "contains a division of operands that are not DOUBLE";
  expect_refused(planner,
                 std::make_unique<gqe::logical_and_expression>(
                   std::make_shared<gqe::logical_and_expression>(equal(0, 2), halved(false)),
                   substr_not_equal()),
                 message);
  expect_refused(
    planner, std::make_unique<gqe::logical_and_expression>(equal(0, 2), in_case(false)), message);
  for (auto const& condition :
       {std::make_shared<gqe::logical_and_expression>(
          std::make_shared<gqe::logical_and_expression>(equal(0, 2), halved(true)),
          substr_not_equal()),
        std::make_shared<gqe::logical_and_expression>(equal(0, 2), in_case(true))}) {
    auto const planned = planner(condition->clone());
    ASSERT_NE(std::dynamic_pointer_cast<gqe::physical::filter_relation>(planned), nullptr)
      << condition->to_string() << "\n"
      << planned->to_string();
  }
  auto const unsplit =
    planner(std::make_unique<gqe::logical_and_expression>(equal(0, 2), halved(false)));
  auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(unsplit);
  ASSERT_NE(join, nullptr) << unsplit->to_string();
  EXPECT_EQ(join->condition()->to_string(),
            gqe::logical_and_expression(equal(0, 2), halved(false)).to_string());
}

/**
 * F23a: a left_{semi,anti} join whose left input is smaller and whose pure-equality condition has
 * a non-numeric key builds its larger (right) input with the regular semi/anti hash join. QEP
 * lowers a broadcast-left semi/anti join only as a mark join, which needs numeric keys; before
 * F23a it failed with "mark join keys must be numeric" (Prod-DS query_28, query_63, query_68).
 */
TEST_F(PlanJoinStringKeyTest, NonNumericSemiAntiKeysBuildTheLargerInput)
{
  unread_table_provider const provider;
  params.join_use_mark_join = true;
  auto const conditions     = [] {
    std::vector<std::shared_ptr<gqe::expression>> result;
    result.push_back(equal(0, 2));  // STRING key
    result.push_back(
      std::make_shared<gqe::logical_and_expression>(equal(1, 3), equal(0, 2)));  // INT64, STRING
    result.push_back(std::make_shared<gqe::nulls_equal_expression>(  // INTERSECT, EXCEPT
      std::make_shared<gqe::column_reference_expression>(0),
      std::make_shared<gqe::column_reference_expression>(2)));
    return result;
  }();
  for (auto join_type : {gqe::join_type_type::left_semi, gqe::join_type_type::left_anti}) {
    for (auto const& condition : conditions) {
      auto const root = plan(condition->clone(), join_type, {0, 1});
      auto const join = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(root);
      ASSERT_NE(join, nullptr) << root->to_string();
      EXPECT_EQ(join->policy(), gqe::physical::broadcast_policy::right) << condition->to_string();
      EXPECT_FALSE(join->use_mark_join()) << condition->to_string();
      auto const identified = gqe::physical::make_identified_plan(root);
      EXPECT_NO_THROW(std::ignore =
                        gqe::qep::physical_qep_transformation(identified, &provider, params))
        << condition->to_string();
    }
  }
}

/**
 * Everything else keeps the base choice: numeric keys keep the mark join; a non-numeric key with
 * a residual (Codex F8 r5: the mixed semi/anti join's AST widens casts), the legacy backend and
 * disabled mark joins keep the broadcast-left join; a residual still fails loudly in QEP lowering.
 */
TEST_F(PlanJoinStringKeyTest, OtherSemiAntiJoinsKeepTheBaseChoice)
{
  unread_table_provider const provider;
  auto const greater = [] {
    return std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::column_reference_expression>(1),
      std::make_shared<gqe::column_reference_expression>(3));
  };
  for (auto join_type : {gqe::join_type_type::left_semi, gqe::join_type_type::left_anti}) {
    params.join_use_mark_join = true;
    auto numeric              = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(
      plan(equal(1, 3)->clone(), join_type, {0, 1}));
    ASSERT_NE(numeric, nullptr);
    EXPECT_EQ(numeric->policy(), gqe::physical::broadcast_policy::left);
    EXPECT_TRUE(numeric->use_mark_join());

    auto const residual_root = plan(
      std::make_unique<gqe::logical_and_expression>(equal(0, 2), greater()), join_type, {0, 1});
    auto residual =
      std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(residual_root);
    ASSERT_NE(residual, nullptr);
    EXPECT_EQ(residual->policy(), gqe::physical::broadcast_policy::left);
    EXPECT_TRUE(residual->use_mark_join());
    auto const identified = gqe::physical::make_identified_plan(residual_root);
    try {
      std::ignore = gqe::qep::physical_qep_transformation(identified, &provider, params);
      ADD_FAILURE() << "a string-key mark join lowered to QEP";
    } catch (std::exception const& error) {
      EXPECT_NE(std::string(error.what()).find("mark join keys must be numeric"), std::string::npos)
        << error.what();
    }

    auto legacy = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(
      plan(equal(0, 2)->clone(),
           join_type,
           {0, 1},
           /*small_left=*/true,
           gqe::execution_backend_type::legacy_task_graph));
    ASSERT_NE(legacy, nullptr);
    EXPECT_EQ(legacy->policy(), gqe::physical::broadcast_policy::left);

    params.join_use_mark_join = false;
    auto unmarked             = std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation>(
      plan(equal(0, 2)->clone(), join_type, {0, 1}));
    ASSERT_NE(unmarked, nullptr);
    EXPECT_EQ(unmarked->policy(), gqe::physical::broadcast_policy::left);
    EXPECT_FALSE(unmarked->use_mark_join());
  }
}
