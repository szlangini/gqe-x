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

/**
 * @file F19a: the `stddev_decomposition` rule rewrites STDDEV_SAMP (`STD`) into SUM and COUNT
 * aggregates, a null-safe join of the group means and a checked square root, keeping the output
 * types; it refuses non-FLOAT64 arguments and floating-point keys.
 */

#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>
#include <gqe/optimizer/logical_optimization.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/types.hpp>

#include <gtest/gtest.h>

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using relation_t = gqe::logical::relation::relation_type;
using expr_t     = gqe::expression::expression_type;
using rule_t     = gqe::optimizer::logical_optimization_rule_type;
using agg_kind   = cudf::aggregation::Kind;

namespace {

cudf::data_type const i32{cudf::type_id::INT32};
cudf::data_type const i64{cudf::type_id::INT64};
cudf::data_type const f64{cudf::type_id::FLOAT64};

using measure_list = std::vector<std::pair<agg_kind, std::unique_ptr<gqe::expression>>>;

}  // namespace

/** Table `t` {k INT64, x FLOAT64, y FLOAT64, n INT32}. */
class StddevDecompositionTest : public ::testing::Test {
 protected:
  StddevDecompositionTest()
  {
    task_manager_ctx_ = std::make_unique<gqe::task_manager_context>();
    catalog_          = std::make_unique<gqe::catalog>(task_manager_ctx_.get());
    catalog_->register_table("t",
                             {{"k", i64}, {"x", f64}, {"y", f64}, {"n", i32}},
                             gqe::storage_kind::system_memory{},
                             gqe::partitioning_schema_kind::none{});
    config_    = gqe::optimizer::optimization_configuration({rule_t::stddev_decomposition}, {});
    optimizer_ = std::make_unique<gqe::optimizer::logical_optimizer>(&config_, catalog_.get());
  }

  std::shared_ptr<gqe::logical::aggregate_relation> make_aggregate(
    std::vector<cudf::size_type> const& keys, measure_list measures)
  {
    std::vector<std::string> const columns{"k", "x", "y", "n"};
    auto read = std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      columns,
      std::vector{i64, f64, f64, i32},
      "t",
      nullptr);
    std::vector<std::unique_ptr<gqe::expression>> key_expressions;
    for (auto const key : keys) {
      key_expressions.push_back(std::make_unique<gqe::column_reference_expression>(key));
    }
    return std::make_shared<gqe::logical::aggregate_relation>(
      read,
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(key_expressions),
      std::move(measures));
  }

  static std::pair<agg_kind, std::unique_ptr<gqe::expression>> measure(agg_kind kind,
                                                                       cudf::size_type column)
  {
    return {kind, std::make_unique<gqe::column_reference_expression>(column)};
  }

  std::unique_ptr<gqe::task_manager_context> task_manager_ctx_;
  std::unique_ptr<gqe::catalog> catalog_;
  gqe::optimizer::optimization_configuration config_;
  std::unique_ptr<gqe::optimizer::logical_optimizer> optimizer_;
};

/**
 * GROUP BY k: STD(x), SUM(y) -> project(aggregate(project(join(P0, aggregate(P0))))). The output
 * types stay [INT64, FLOAT64, FLOAT64]; the STD output is `stddev_sqrt(CASE ...)`.
 */
TEST_F(StddevDecompositionTest, GroupedStddevWithOtherMeasure)
{
  measure_list measures;
  measures.push_back(measure(cudf::aggregation::STD, 1));
  measures.push_back(measure(cudf::aggregation::SUM, 2));
  auto aggregate      = make_aggregate({0}, std::move(measures));
  auto const expected = aggregate->data_types();
  ASSERT_EQ(expected, (std::vector{i64, f64, f64}));

  auto optimized = optimizer_->optimize(aggregate);
  EXPECT_EQ(optimizer_->get_rule_count(rule_t::stddev_decomposition), 1u);
  EXPECT_EQ(optimized->data_types(), expected);

  ASSERT_EQ(optimized->type(), relation_t::project);
  auto const* output = static_cast<gqe::logical::project_relation const*>(optimized.get());
  auto const outputs = output->output_expressions_unsafe();
  ASSERT_EQ(outputs.size(), 3u);
  ASSERT_EQ(outputs[1]->type(), expr_t::unary_op);
  auto const* root = dynamic_cast<gqe::unary_op_expression const*>(outputs[1]);
  ASSERT_NE(root, nullptr);
  EXPECT_EQ(root->unary_operator(), cudf::unary_operator::SQRT);
  EXPECT_EQ(root->children()[0]->type(), expr_t::if_then_else);

  // A2: GROUP BY k, [SUM, COUNT_VALID] of the squared deviations, SUM(y).
  auto const* second =
    dynamic_cast<gqe::logical::aggregate_relation const*>(output->children_safe()[0].get());
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->keys_unsafe().size(), 1u);
  auto const second_measures = second->measures_unsafe();
  ASSERT_EQ(second_measures.size(), 3u);
  EXPECT_EQ(second_measures[0].first, cudf::aggregation::SUM);
  EXPECT_EQ(second_measures[1].first, cudf::aggregation::COUNT_VALID);
  EXPECT_EQ(second_measures[2].first, cudf::aggregation::SUM);

  // P1 over the inner join of P0 and A1 on k, null-safely.
  auto const* deviations = second->children_safe()[0].get();
  ASSERT_EQ(deviations->type(), relation_t::project);
  auto const* join =
    dynamic_cast<gqe::logical::join_relation const*>(deviations->children_safe()[0].get());
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->join_type(), gqe::join_type_type::inner);
  auto const* condition = dynamic_cast<gqe::binary_op_expression const*>(join->condition());
  ASSERT_NE(condition, nullptr);
  EXPECT_EQ(condition->binary_operator(), cudf::binary_operator::NULL_EQUALS);
  auto const* first =
    dynamic_cast<gqe::logical::aggregate_relation const*>(join->children_safe()[1].get());
  ASSERT_NE(first, nullptr);
  auto const first_measures = first->measures_unsafe();
  ASSERT_EQ(first_measures.size(), 4u);
  EXPECT_EQ(first_measures[0].first, cudf::aggregation::SUM);
  EXPECT_EQ(first_measures[1].first, cudf::aggregation::COUNT_VALID);
  EXPECT_EQ(first_measures[2].first, cudf::aggregation::MIN);
  EXPECT_EQ(first_measures[3].first, cudf::aggregation::MAX);
  // Codex F19a r1 #3: the squared deviation is x - x in a constant group (MIN = MAX).
  auto const* squared =
    static_cast<gqe::logical::project_relation const*>(deviations)->output_expressions_unsafe()[1];
  EXPECT_EQ(squared->type(), expr_t::if_then_else);
  // P0 is shared by the join and A1.
  EXPECT_EQ(join->children_safe()[0], first->children_safe()[0]);
}

/** Without GROUP BY: a constant join key, no key in A2; the output is one FLOAT64 column. */
TEST_F(StddevDecompositionTest, GlobalStddev)
{
  measure_list measures;
  measures.push_back(measure(cudf::aggregation::STD, 1));
  auto optimized = optimizer_->optimize(make_aggregate({}, std::move(measures)));
  EXPECT_EQ(optimized->data_types(), (std::vector{f64}));
  auto const* second =
    dynamic_cast<gqe::logical::aggregate_relation const*>(optimized->children_safe()[0].get());
  ASSERT_NE(second, nullptr);
  EXPECT_TRUE(second->keys_unsafe().empty());
}

/** STD of a non-FLOAT64 value, or with a floating-point key, is refused. */
TEST_F(StddevDecompositionTest, RefusesIntegerArgumentsAndFloatKeys)
{
  {
    measure_list measures;
    measures.push_back(measure(cudf::aggregation::STD, 3));
    EXPECT_THROW(std::ignore = optimizer_->optimize(make_aggregate({0}, std::move(measures))),
                 std::invalid_argument);
  }
  {
    measure_list measures;
    measures.push_back(measure(cudf::aggregation::STD, 1));
    EXPECT_THROW(std::ignore = optimizer_->optimize(make_aggregate({2}, std::move(measures))),
                 std::invalid_argument);
  }
}

/** An aggregate without STD is left alone. */
TEST_F(StddevDecompositionTest, LeavesOtherAggregates)
{
  measure_list measures;
  measures.push_back(measure(cudf::aggregation::SUM, 1));
  auto aggregate = make_aggregate({0}, std::move(measures));
  auto optimized = optimizer_->optimize(aggregate);
  EXPECT_EQ(optimized, aggregate);
  EXPECT_EQ(optimizer_->get_rule_count(rule_t::stddev_decomposition), 0u);
}
