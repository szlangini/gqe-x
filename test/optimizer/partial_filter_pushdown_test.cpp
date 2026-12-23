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

// P-PRUNE: partial_filter_pushdown copies the condition of a filter directly above a read into the
// read's partial filter, at base-table column positions. The tests run the node manager's rule
// list (default_optimizer_rules) where they check what production does.

#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/optimizer/logical_optimization.hpp>
#include <gqe/optimizer/optimization_configuration.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace {

using rule = gqe::optimizer::logical_optimization_rule_type;

class PartialFilterPushdownTest : public testing::Test {
 protected:
  PartialFilterPushdownTest()
  {
    _catalog = std::make_unique<gqe::catalog>(&_task_manager_ctx);
    std::vector<gqe::column_traits> traits;
    for (auto const& name : {"a", "b", "c"}) {
      traits.push_back({name, cudf::data_type(cudf::type_id::INT8)});
    }
    _catalog->register_table(
      "t", traits, gqe::storage_kind::system_memory{}, gqe::partitioning_schema_kind::none{});
  }

  std::shared_ptr<gqe::logical::relation> optimize(std::shared_ptr<gqe::logical::relation> plan,
                                                   std::vector<rule> rules)
  {
    gqe::optimizer::optimization_configuration config(std::move(rules), {});
    return optimize(std::move(plan), config);
  }

  std::shared_ptr<gqe::logical::relation> optimize(
    std::shared_ptr<gqe::logical::relation> plan, gqe::optimizer::optimization_configuration config)
  {
    gqe::optimizer::logical_optimizer optimizer(&config, _catalog.get());
    return optimizer.optimize(std::move(plan));
  }

  /// The node manager's rules, with pruning on (the default) or off.
  std::shared_ptr<gqe::logical::relation> optimize_as_node_manager(
    std::shared_ptr<gqe::logical::relation> plan, bool use_partition_pruning = true)
  {
    return optimize(std::move(plan),
                    gqe::optimizer::default_optimizer_rules(use_partition_pruning));
  }

  static std::shared_ptr<gqe::logical::read_relation> read(
    std::vector<std::string> columns, std::unique_ptr<gqe::expression> partial_filter = nullptr)
  {
    std::vector<cudf::data_type> types(columns.size(), cudf::data_type(cudf::type_id::INT8));
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(columns),
      std::move(types),
      "t",
      std::move(partial_filter));
  }

  static std::unique_ptr<gqe::expression> less(cudf::size_type column, int8_t value)
  {
    return std::make_unique<gqe::less_expression>(
      std::make_shared<gqe::column_reference_expression>(column),
      std::make_shared<gqe::literal_expression<int8_t>>(value));
  }

  static std::shared_ptr<gqe::logical::filter_relation> filter(
    std::shared_ptr<gqe::logical::relation> input, std::unique_ptr<gqe::expression> condition)
  {
    return std::make_shared<gqe::logical::filter_relation>(
      std::move(input),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(condition),
      std::vector<cudf::size_type>{0});
  }

 private:
  gqe::task_manager_context _task_manager_ctx;
  std::unique_ptr<gqe::catalog> _catalog;
};

}  // namespace

// read projects (c, a); the filter's `a < 42` is column 1 of the read and column 0 of the table.
TEST_F(PartialFilterPushdownTest, CopiesConditionAndMapsItToBaseColumns)
{
  auto r    = read({"c", "a"});
  auto plan = filter(r, less(1, 42));
  optimize(plan, {rule::partial_filter_pushdown});
  ASSERT_NE(r->partial_filter_unsafe(), nullptr);
  EXPECT_TRUE(*r->partial_filter_unsafe() == *less(0, 42));
  EXPECT_TRUE(*plan->condition() == *less(1, 42)) << "the filter itself is unchanged";
}

// The same with the node manager's rules (pruning on by default).
TEST_F(PartialFilterPushdownTest, NodeManagerRulesSetTheBaseColumnPartialFilter)
{
  auto r    = read({"c", "a"});
  auto plan = filter(r, less(1, 42));
  optimize_as_node_manager(plan);
  ASSERT_NE(r->partial_filter_unsafe(), nullptr);
  EXPECT_TRUE(*r->partial_filter_unsafe() == *less(0, 42));
  EXPECT_TRUE(*plan->condition() == *less(1, 42)) << "the filter itself is unchanged";
}

// The node manager's rules without pruning: no partial filter appears.
TEST_F(PartialFilterPushdownTest, WithoutPruningNoPartialFilter)
{
  auto r = read({"c", "a"});
  optimize_as_node_manager(filter(r, less(1, 42)), /*use_partition_pruning=*/false);
  EXPECT_EQ(r->partial_filter_unsafe(), nullptr);
}

// A producer's ReadRel.filter (base-table positions: `b < 7`) is kept by the node manager's rules.
// With fix_partial_filter_column_references after partial_filter_pushdown it became the parent's
// `a < 42` (Codex review cp1-r1).
TEST_F(PartialFilterPushdownTest, ExistingPartialFilterIsKept)
{
  auto r = read({"a", "b"}, less(1, 7));
  optimize_as_node_manager(filter(r, less(0, 42)));
  ASSERT_NE(r->partial_filter_unsafe(), nullptr);
  EXPECT_TRUE(*r->partial_filter_unsafe() == *less(1, 7));
}

// One read under two filters with different conditions: either condition would prune rows that the
// other filter needs, so no partial filter is set.
TEST_F(PartialFilterPushdownTest, SharedReadGetsNoPartialFilter)
{
  auto r    = read({"a"});
  auto plan = std::make_shared<gqe::logical::set_relation>(
    filter(r, less(0, 10)), filter(r, less(0, 100)), gqe::logical::set_relation::set_union_all);
  optimize(plan, {rule::partial_filter_pushdown});
  EXPECT_EQ(r->partial_filter_unsafe(), nullptr);
}

// A filter whose own input is shared as a whole (one filter node, two parents) still gets it.
TEST_F(PartialFilterPushdownTest, SharedFilterOverOwnReadGetsPartialFilter)
{
  auto r = read({"a"});
  auto f = filter(r, less(0, 10));
  auto plan =
    std::make_shared<gqe::logical::set_relation>(f, f, gqe::logical::set_relation::set_union_all);
  optimize(plan, {rule::partial_filter_pushdown});
  ASSERT_NE(r->partial_filter_unsafe(), nullptr);
  EXPECT_TRUE(*r->partial_filter_unsafe() == *less(0, 10));
}

// A projected column that the table does not have: no partial filter instead of an exception.
TEST_F(PartialFilterPushdownTest, UnknownProjectedColumnGetsNoPartialFilter)
{
  auto r = read({"z"});
  optimize(filter(r, less(0, 10)), {rule::partial_filter_pushdown});
  EXPECT_EQ(r->partial_filter_unsafe(), nullptr);
}
