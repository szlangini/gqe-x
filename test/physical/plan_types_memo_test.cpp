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

// H2 item 1: the request-scoped type memos (`physical::output_types_memo_scope`,
// `logical::data_types_memo_scope`). With a scope, each relation's types are derived once and the
// types are the same as without one; without a scope (or after it ends) every request derives them
// again, as before.

#include <gqe/expression/column_reference.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/relation.hpp>

#include <gtest/gtest.h>

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

cudf::data_type int64_type() { return cudf::data_type{cudf::type_id::INT64}; }

/** @brief A physical leaf that counts how often its types are derived. */
class counted_physical_read final : public gqe::physical::read_relation {
 public:
  explicit counted_physical_read(std::vector<cudf::data_type> types = {int64_type(), int64_type()},
                                 std::size_t failures               = 0)
    : read_relation(
        {}, std::vector<std::string>(types.size(), "c"), "t", nullptr, std::move(types)),
      _failures(failures)
  {
  }

  [[nodiscard]] std::vector<cudf::data_type> output_data_types() const override
  {
    ++_calls;
    if (_calls <= _failures) {
      throw std::runtime_error("counted_physical_read: injected failure");
    }
    return read_relation::output_data_types();
  }

  [[nodiscard]] std::size_t calls() const noexcept { return _calls; }

 private:
  std::size_t _failures;
  mutable std::size_t _calls = 0;
};

/**
 * @brief `depth` aggregates over `leaf`, each grouping by columns 0 and 1 and summing column 1.
 *
 * Each aggregate asks its input for its types once per key and once per value, so without a memo
 * one request for the root's types derives the leaf's 3^depth times.
 */
std::shared_ptr<gqe::physical::relation> aggregate_chain(
  std::shared_ptr<gqe::physical::relation> leaf, int depth)
{
  auto rel = std::move(leaf);
  for (int level = 0; level < depth; ++level) {
    std::vector<std::unique_ptr<gqe::expression>> keys;
    keys.push_back(std::make_unique<gqe::column_reference_expression>(0));
    keys.push_back(std::make_unique<gqe::column_reference_expression>(1));
    std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> values;
    values.emplace_back(cudf::aggregation::SUM,
                        std::make_unique<gqe::column_reference_expression>(1));
    rel = std::make_shared<gqe::physical::concatenate_aggregate_relation>(
      std::move(rel),
      std::vector<std::shared_ptr<gqe::physical::relation>>{},
      std::move(keys),
      std::move(values));
  }
  return rel;
}

/** @brief A logical leaf that counts how often its types are derived. */
class counted_logical_read final : public gqe::logical::read_relation {
 public:
  explicit counted_logical_read(std::vector<cudf::data_type> types = {int64_type(), int64_type()})
    : read_relation({}, std::vector<std::string>(types.size(), "c"), std::move(types), "t", nullptr)
  {
  }

  [[nodiscard]] std::vector<cudf::data_type> data_types() const override
  {
    ++_calls;
    return read_relation::data_types();
  }

  [[nodiscard]] std::size_t calls() const noexcept { return _calls; }

 private:
  mutable std::size_t _calls = 0;
};

/**
 * @brief U0 = `leaf`, Ui = UNION ALL(Ui-1, Ui-1). A logical set relation asks both inputs for their
 * types, so without a memo one request for the root's types derives the leaf's 2^depth times.
 */
std::shared_ptr<gqe::logical::relation> union_chain(std::shared_ptr<gqe::logical::relation> leaf,
                                                    int depth)
{
  auto rel = std::move(leaf);
  for (int level = 0; level < depth; ++level) {
    rel = std::make_shared<gqe::logical::set_relation>(
      rel, rel, gqe::logical::set_relation::set_union_all);
  }
  return rel;
}

constexpr int physical_depth              = 6;
constexpr std::size_t physical_unmemoized = 729;  // 3^6
constexpr int logical_depth               = 10;
constexpr std::size_t logical_unmemoized  = 1024;  // 2^10

}  // namespace

TEST(PlanTypesMemoTest, PhysicalScopeDerivesEachRelationOnce)
{
  auto leaf       = std::make_shared<counted_physical_read>();
  auto const root = aggregate_chain(leaf, physical_depth);

  // Without a scope: the recursive derivation, as before H2.
  auto const expected = gqe::physical::output_types_of(*root);
  EXPECT_EQ(expected, root->output_data_types());
  EXPECT_EQ(expected, (std::vector<cudf::data_type>(3, int64_type())));
  ASSERT_EQ(leaf->calls(), 2 * physical_unmemoized);

  {
    gqe::physical::output_types_memo_scope const scope(/*enabled=*/true);
    ASSERT_TRUE(scope.owns_store());
    EXPECT_EQ(gqe::physical::output_types_of(*root), expected);
    EXPECT_EQ(leaf->calls(), 2 * physical_unmemoized + 1);
    EXPECT_EQ(scope.derivations(), static_cast<std::size_t>(physical_depth) + 1);
    EXPECT_EQ(scope.size(), static_cast<std::size_t>(physical_depth) + 1);

    // Further requests, also through the virtual call, reuse the stored types.
    EXPECT_EQ(gqe::physical::output_types_of(*root), expected);
    EXPECT_EQ(root->output_data_types(), expected);
    EXPECT_EQ(leaf->calls(), 2 * physical_unmemoized + 1);
    EXPECT_EQ(scope.derivations(), static_cast<std::size_t>(physical_depth) + 1);
  }

  // The store ended with the scope: the next request derives everything again.
  EXPECT_EQ(gqe::physical::output_types_of(*root), expected);
  EXPECT_EQ(leaf->calls(), 3 * physical_unmemoized + 1);
}

TEST(PlanTypesMemoTest, PhysicalDisabledScopeIsInert)
{
  auto leaf       = std::make_shared<counted_physical_read>();
  auto const root = aggregate_chain(leaf, physical_depth);
  gqe::physical::output_types_memo_scope const scope(/*enabled=*/false);
  EXPECT_FALSE(scope.owns_store());
  std::ignore = gqe::physical::output_types_of(*root);
  EXPECT_EQ(leaf->calls(), physical_unmemoized);
  EXPECT_EQ(scope.derivations(), 0u);
  EXPECT_EQ(scope.size(), 0u);
}

TEST(PlanTypesMemoTest, PhysicalNestedScopeUsesTheOuterStore)
{
  auto leaf       = std::make_shared<counted_physical_read>();
  auto const root = aggregate_chain(leaf, physical_depth);
  gqe::physical::output_types_memo_scope const outer(/*enabled=*/true);
  {
    gqe::physical::output_types_memo_scope const inner(/*enabled=*/true);
    EXPECT_FALSE(inner.owns_store());
    std::ignore = gqe::physical::output_types_of(*root);
    EXPECT_EQ(inner.derivations(), 0u);
  }
  // The inner scope's end leaves the outer one active.
  std::ignore = gqe::physical::output_types_of(*root);
  EXPECT_EQ(leaf->calls(), 1u);
  EXPECT_EQ(outer.derivations(), static_cast<std::size_t>(physical_depth) + 1);
}

TEST(PlanTypesMemoTest, PhysicalDestroyedRelationLeavesTheStore)
{
  gqe::physical::output_types_memo_scope const scope(/*enabled=*/true);
  auto first = std::make_shared<counted_physical_read>();
  EXPECT_EQ(gqe::physical::output_types_of(*first),
            (std::vector<cudf::data_type>(2, int64_type())));
  EXPECT_EQ(scope.size(), 1u);
  first.reset();
  EXPECT_EQ(scope.size(), 0u);

  // A relation built afterwards, possibly at the same address, has its own types.
  std::vector<cudf::data_type> const other{cudf::data_type{cudf::type_id::STRING}};
  auto second = std::make_shared<counted_physical_read>(other);
  EXPECT_EQ(gqe::physical::output_types_of(*second), other);
  EXPECT_EQ(second->calls(), 1u);
}

TEST(PlanTypesMemoTest, PhysicalFailedDerivationLeavesNoEntry)
{
  gqe::physical::output_types_memo_scope const scope(/*enabled=*/true);
  auto leaf = std::make_shared<counted_physical_read>(
    std::vector<cudf::data_type>{int64_type(), int64_type()}, /*failures=*/1);
  auto const root = aggregate_chain(leaf, 1);
  EXPECT_THROW(std::ignore = gqe::physical::output_types_of(*root), std::runtime_error);
  EXPECT_EQ(scope.size(), 0u);
  EXPECT_EQ(gqe::physical::output_types_of(*root), (std::vector<cudf::data_type>(3, int64_type())));
  EXPECT_EQ(scope.size(), 2u);
}

TEST(PlanTypesMemoTest, LogicalScopeDerivesEachRelationOnce)
{
  auto leaf       = std::make_shared<counted_logical_read>();
  auto const root = union_chain(leaf, logical_depth);

  auto const expected = gqe::logical::data_types_of(*root);
  EXPECT_EQ(expected, root->data_types());
  EXPECT_EQ(expected, (std::vector<cudf::data_type>(2, int64_type())));
  ASSERT_EQ(leaf->calls(), 2 * logical_unmemoized);

  {
    gqe::logical::data_types_memo_scope const scope(/*enabled=*/true);
    ASSERT_TRUE(scope.owns_store());
    EXPECT_EQ(gqe::logical::data_types_of(*root), expected);
    EXPECT_EQ(root->num_columns(), 2);
    EXPECT_EQ(root->data_types(), expected);
    EXPECT_EQ(leaf->calls(), 2 * logical_unmemoized + 1);
    EXPECT_EQ(scope.derivations(), static_cast<std::size_t>(logical_depth) + 1);
    EXPECT_EQ(scope.size(), static_cast<std::size_t>(logical_depth) + 1);
  }

  EXPECT_EQ(gqe::logical::data_types_of(*root), expected);
  EXPECT_EQ(leaf->calls(), 3 * logical_unmemoized + 1);
}

TEST(PlanTypesMemoTest, LogicalDisabledAndNestedScopes)
{
  auto leaf       = std::make_shared<counted_logical_read>();
  auto const root = union_chain(leaf, logical_depth);
  {
    gqe::logical::data_types_memo_scope const disabled(/*enabled=*/false);
    EXPECT_FALSE(disabled.owns_store());
    std::ignore = gqe::logical::data_types_of(*root);
    EXPECT_EQ(leaf->calls(), logical_unmemoized);
  }
  gqe::logical::data_types_memo_scope const outer(/*enabled=*/true);
  {
    gqe::logical::data_types_memo_scope const inner(/*enabled=*/true);
    EXPECT_FALSE(inner.owns_store());
    std::ignore = gqe::logical::data_types_of(*root);
  }
  std::ignore = gqe::logical::data_types_of(*root);
  EXPECT_EQ(leaf->calls(), logical_unmemoized + 1);
  EXPECT_EQ(outer.derivations(), static_cast<std::size_t>(logical_depth) + 1);
}

TEST(PlanTypesMemoTest, LogicalDestroyedRelationLeavesTheStore)
{
  gqe::logical::data_types_memo_scope const scope(/*enabled=*/true);
  auto first  = std::make_shared<counted_logical_read>();
  std::ignore = gqe::logical::data_types_of(*first);
  EXPECT_EQ(scope.size(), 1u);
  first.reset();
  EXPECT_EQ(scope.size(), 0u);

  std::vector<cudf::data_type> const other{cudf::data_type{cudf::type_id::STRING}};
  auto second = std::make_shared<counted_logical_read>(other);
  EXPECT_EQ(gqe::logical::data_types_of(*second), other);
  EXPECT_EQ(second->calls(), 1u);
}

TEST(PlanTypesMemoTest, PhysicalAndLogicalScopesAreIndependent)
{
  auto physical_leaf = std::make_shared<counted_physical_read>();
  auto logical_leaf  = std::make_shared<counted_logical_read>();
  gqe::logical::data_types_memo_scope const logical_scope(/*enabled=*/true);
  std::ignore = gqe::physical::output_types_of(*physical_leaf);
  std::ignore = gqe::physical::output_types_of(*physical_leaf);
  EXPECT_EQ(physical_leaf->calls(), 2u);
  std::ignore = gqe::logical::data_types_of(*logical_leaf);
  std::ignore = gqe::logical::data_types_of(*logical_leaf);
  EXPECT_EQ(logical_leaf->calls(), 1u);
}
