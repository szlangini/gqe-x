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

#include <gqe/optimizer/rules/stddev_decomposition.hpp>

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/utility/error.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/utilities/traits.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gqe::optimizer {

namespace {

/// @brief `true` if `agg` has at least one `STD` measure.
[[nodiscard]] bool has_stddev(gqe::logical::aggregate_relation const* agg)
{
  for (auto const& [kind, arg] : agg->measures_unsafe()) {
    if (kind == cudf::aggregation::STD) return true;
  }
  return false;
}

[[nodiscard]] std::shared_ptr<gqe::expression> column(cudf::size_type index)
{
  return std::make_shared<gqe::column_reference_expression>(index);
}

}  // namespace

class stddev_decomposition::apply_visitor : public gqe::logical::relation_visitor {
 public:
  apply_visitor(stddev_decomposition const& rule, bool& rule_applied)
    : _rule{rule}, _rule_applied{rule_applied}
  {
  }

  void visit_relation(gqe::logical::relation* rel) override
  {
    visit_children(rel);  // post-order: recurse into children first

    auto children = rel->children_safe();
    for (std::size_t i = 0; i < children.size(); ++i) {
      auto& child = children[i];
      if (child->type() != gqe::logical::relation::relation_type::aggregate) continue;
      auto* agg = static_cast<gqe::logical::aggregate_relation*>(child.get());
      if (!has_stddev(agg)) continue;
      stddev_decomposition::replace_child_at(rel, i, _rule.decompose(agg));
      _rule_applied = true;
    }
  }

 private:
  stddev_decomposition const& _rule;
  bool& _rule_applied;
};

std::shared_ptr<gqe::logical::relation> stddev_decomposition::decompose(
  gqe::logical::aggregate_relation* agg) const
{
  auto const keys        = agg->keys_unsafe();
  auto const measures    = agg->measures_unsafe();
  auto const input       = agg->children_safe()[0];
  auto const input_types = input->data_types();
  auto const num_keys    = static_cast<cudf::size_type>(keys.size());
  auto const num_values  = static_cast<cudf::size_type>(measures.size());
  cudf::data_type const float64{cudf::type_id::FLOAT64};

  for (auto const* key : keys) {
    GQE_EXPECTS(!cudf::is_floating_point(key->data_type(input_types)),
                "stddev_decomposition: STDDEV is supported only with integer, decimal, date, "
                "timestamp or string GROUP BY keys (a floating-point key is not equal to itself "
                "for NaN in the join of the group means)",
                std::invalid_argument);
  }
  for (auto const& [kind, arg] : measures) {
    if (kind != cudf::aggregation::STD) continue;
    GQE_EXPECTS(arg != nullptr && arg->data_type(input_types) == float64,
                "stddev_decomposition: STDDEV is supported only of a FLOAT64 value",
                std::invalid_argument);
  }

  // 1. P0 = [join keys..., measure arguments...]. Without GROUP BY, one constant join key.
  auto const num_join_keys = num_keys > 0 ? num_keys : 1;
  std::vector<std::unique_ptr<gqe::expression>> p0_exprs;
  for (auto const* key : keys) {
    p0_exprs.push_back(key->clone());
  }
  if (num_keys == 0) { p0_exprs.push_back(std::make_unique<gqe::literal_expression<int32_t>>(0)); }
  for (auto const& [kind, arg] : measures) {
    p0_exprs.push_back(arg != nullptr ? arg->clone()
                                      : std::make_unique<gqe::literal_expression<int64_t>>(1));
  }
  auto const p0 = std::make_shared<gqe::logical::project_relation>(
    input, agg->subqueries_safe(), std::move(p0_exprs));
  auto const p0_width = num_join_keys + num_values;
  auto const argument = [&](cudf::size_type j) { return num_join_keys + j; };

  // 2. A1 = [join keys..., (sum, count, min, max) per STD measure] grouped by the join keys.
  std::vector<std::unique_ptr<gqe::expression>> a1_keys;
  for (cudf::size_type k = 0; k < num_join_keys; ++k) {
    a1_keys.push_back(std::make_unique<gqe::column_reference_expression>(k));
  }
  std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> a1_measures;
  std::vector<cudf::size_type> stddev_slot(measures.size(), -1);
  for (cudf::size_type j = 0; j < num_values; ++j) {
    if (measures[j].first != cudf::aggregation::STD) continue;
    stddev_slot[j] = static_cast<cudf::size_type>(a1_measures.size());
    a1_measures.emplace_back(cudf::aggregation::SUM,
                             std::make_unique<gqe::column_reference_expression>(argument(j)));
    a1_measures.emplace_back(cudf::aggregation::COUNT_VALID,
                             std::make_unique<gqe::column_reference_expression>(argument(j)));
    a1_measures.emplace_back(cudf::aggregation::MIN,
                             std::make_unique<gqe::column_reference_expression>(argument(j)));
    a1_measures.emplace_back(cudf::aggregation::MAX,
                             std::make_unique<gqe::column_reference_expression>(argument(j)));
  }
  auto const num_a1_measures = static_cast<cudf::size_type>(a1_measures.size());
  auto const a1              = std::make_shared<gqe::logical::aggregate_relation>(
    p0,
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(a1_keys),
    std::move(a1_measures));

  // 3. J = P0 ⋈ A1 on the join keys, null-safely: [P0..., (sum, count, min, max) per STD
  // measure].
  std::unique_ptr<gqe::expression> condition =
    std::make_unique<gqe::nulls_equal_expression>(column(0), column(p0_width));
  for (cudf::size_type k = 1; k < num_join_keys; ++k) {
    condition = std::make_unique<gqe::logical_and_expression>(
      std::shared_ptr<gqe::expression>(std::move(condition)),
      std::make_shared<gqe::nulls_equal_expression>(column(k), column(p0_width + k)));
  }
  std::vector<cudf::size_type> projection;
  for (cudf::size_type c = 0; c < p0_width; ++c) {
    projection.push_back(c);
  }
  for (cudf::size_type c = 0; c < num_a1_measures; ++c) {
    projection.push_back(p0_width + num_join_keys + c);
  }
  auto const joined = std::make_shared<gqe::logical::join_relation>(
    p0,
    a1,
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(condition),
    gqe::join_type_type::inner,
    std::move(projection));

  // 4. P1 = [keys..., the squared deviation per STD measure or the argument]. The squared
  // deviation is (x - sum / count)^2, and x - x (0, NULL for NULL, NaN for NaN or an infinity) in
  // a group whose minimum equals its maximum: sum / count need not be the constant exactly, and
  // DuckDB's STDDEV_SAMP of a constant group is exactly 0 (Codex F19a r1 #3).
  std::vector<std::unique_ptr<gqe::expression>> p1_exprs;
  for (cudf::size_type k = 0; k < num_keys; ++k) {
    p1_exprs.push_back(std::make_unique<gqe::column_reference_expression>(k));
  }
  for (cudf::size_type j = 0; j < num_values; ++j) {
    if (measures[j].first != cudf::aggregation::STD) {
      p1_exprs.push_back(std::make_unique<gqe::column_reference_expression>(argument(j)));
      continue;
    }
    auto const sum     = p0_width + stddev_slot[j];
    auto const count   = sum + 1;
    auto const minimum = sum + 2;
    auto const maximum = sum + 3;
    auto const mean    = std::make_shared<gqe::divide_expression>(
      column(sum), std::make_shared<gqe::cast_expression>(column(count), float64));
    auto const deviation = std::make_shared<gqe::subtract_expression>(column(argument(j)), mean);
    p1_exprs.push_back(std::make_unique<gqe::if_then_else_expression>(
      std::make_shared<gqe::equal_expression>(column(minimum), column(maximum)),
      std::make_shared<gqe::subtract_expression>(column(argument(j)), column(argument(j))),
      std::make_shared<gqe::multiply_expression>(deviation, deviation)));
  }
  auto const p1 = std::make_shared<gqe::logical::project_relation>(
    joined, std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(p1_exprs));

  // 5. A2 = [keys..., (M2, n) per STD measure or the original measure].
  std::vector<std::unique_ptr<gqe::expression>> a2_keys;
  for (cudf::size_type k = 0; k < num_keys; ++k) {
    a2_keys.push_back(std::make_unique<gqe::column_reference_expression>(k));
  }
  std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> a2_measures;
  std::vector<cudf::size_type> output_slot;
  for (cudf::size_type j = 0; j < num_values; ++j) {
    output_slot.push_back(num_keys + static_cast<cudf::size_type>(a2_measures.size()));
    auto value = std::make_unique<gqe::column_reference_expression>(num_keys + j);
    if (measures[j].first == cudf::aggregation::STD) {
      a2_measures.emplace_back(cudf::aggregation::SUM, value->clone());
      a2_measures.emplace_back(cudf::aggregation::COUNT_VALID, std::move(value));
    } else {
      a2_measures.emplace_back(measures[j].first, std::move(value));
    }
  }
  auto const a2 = std::make_shared<gqe::logical::aggregate_relation>(
    p1,
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(a2_keys),
    std::move(a2_measures));

  // 6. P2 = [keys..., stddev_sqrt(CASE WHEN n < 2 THEN NULL ELSE M2 / (n - 1) END) or the measure].
  std::vector<std::unique_ptr<gqe::expression>> output_exprs;
  for (cudf::size_type k = 0; k < num_keys; ++k) {
    output_exprs.push_back(std::make_unique<gqe::column_reference_expression>(k));
  }
  for (cudf::size_type j = 0; j < num_values; ++j) {
    auto const slot = output_slot[static_cast<std::size_t>(j)];
    if (measures[j].first != cudf::aggregation::STD) {
      output_exprs.push_back(std::make_unique<gqe::column_reference_expression>(slot));
      continue;
    }
    auto const m2      = column(slot);
    auto const n       = column(slot + 1);
    auto const too_few = std::make_shared<gqe::less_expression>(
      n, std::make_shared<gqe::literal_expression<int64_t>>(2));
    auto const variance = std::make_shared<gqe::divide_expression>(
      m2,
      std::make_shared<gqe::cast_expression>(
        std::make_shared<gqe::subtract_expression>(
          n, std::make_shared<gqe::literal_expression<int64_t>>(1)),
        float64));
    auto const guarded = std::make_shared<gqe::if_then_else_expression>(
      too_few, std::make_shared<gqe::literal_expression<double>>(0.0, true), variance);
    output_exprs.push_back(std::make_unique<gqe::stddev_sqrt_expression>(guarded));
  }
  return std::make_shared<gqe::logical::project_relation>(
    a2, std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(output_exprs));
}

std::shared_ptr<gqe::logical::relation> stddev_decomposition::apply(
  std::shared_ptr<logical::relation> root, bool& rule_applied) const
{
  apply_visitor visitor{*this, rule_applied};
  root->accept(visitor);

  // Handle the root separately — the visitor only inspects children, not the root itself.
  if (root->type() == logical::relation::relation_type::aggregate) {
    auto* agg = static_cast<logical::aggregate_relation*>(root.get());
    if (has_stddev(agg)) {
      rule_applied = true;
      return decompose(agg);
    }
  }
  return root;
}

}  // namespace gqe::optimizer
