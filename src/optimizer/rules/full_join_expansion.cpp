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

#include <gqe/optimizer/rules/full_join_expansion.hpp>

#include "../utility.hpp"

#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/expression/is_null.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/set.hpp>

#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/types.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace gqe::optimizer {

namespace {

/** @brief A NULL decimal literal of `type`, whose scale it keeps. */
template <typename DecimalT>
std::unique_ptr<expression> null_decimal(cudf::data_type type)
{
  using rep = typename DecimalT::rep;
  return std::make_unique<literal_expression<DecimalT>>(
    DecimalT{numeric::scaled_integer<rep>{rep{0}, numeric::scale_type{type.scale()}}}, true);
}

/**
 * @brief A NULL literal of `type`, or `nullptr` for a type without a GQE literal (the types of
 * typed NULL literals in `substrait_parser`).
 */
std::unique_ptr<expression> null_literal(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::INT8: return std::make_unique<literal_expression<int8_t>>(0, true);
    case cudf::type_id::INT32: return std::make_unique<literal_expression<int32_t>>(0, true);
    case cudf::type_id::INT64: return std::make_unique<literal_expression<int64_t>>(0, true);
    case cudf::type_id::FLOAT32: return std::make_unique<literal_expression<float>>(0, true);
    case cudf::type_id::FLOAT64: return std::make_unique<literal_expression<double>>(0, true);
    case cudf::type_id::STRING: return std::make_unique<literal_expression<std::string>>("", true);
    case cudf::type_id::TIMESTAMP_DAYS:
      return std::make_unique<literal_expression<cudf::timestamp_D>>(
        cudf::timestamp_D{cudf::duration_D{0}}, true);
    case cudf::type_id::DECIMAL32: return null_decimal<numeric::decimal32>(type);
    case cudf::type_id::DECIMAL64: return null_decimal<numeric::decimal64>(type);
    case cudf::type_id::DECIMAL128: return null_decimal<numeric::decimal128>(type);
    default: return nullptr;
  }
}

/**
 * @brief Whether `condition` contains a cast that the join AST computes in a wider type: it has
 * only CAST_TO_INT64 and CAST_TO_FLOAT64, so a cast to FLOAT32 or a narrower integer would run in
 * 64 bits, and a fixed-point cast in FLOAT64 (Codex F9 r1: `CAST(l.x AS REAL) < CAST(r.x AS REAL)`
 * for 16777216 and 16777217 matched as DOUBLE).
 */
bool has_widened_cast(expression const& condition)
{
  if (auto const* cast = dynamic_cast<cast_expression const*>(&condition)) {
    auto const id = cast->out_type().id();
    if (id != cudf::type_id::INT64 && id != cudf::type_id::FLOAT64) { return true; }
  }
  auto const children = condition.children();
  return std::ranges::any_of(children, [](auto const* child) { return has_widened_cast(*child); });
}

}  // namespace

std::shared_ptr<logical::relation> full_join_expansion::apply(
  std::shared_ptr<logical::relation> root, bool& rule_applied) const
{
  expansion_cache cache;
  return expand(root, cache, rule_applied);
}

std::shared_ptr<logical::relation> full_join_expansion::expand(
  std::shared_ptr<logical::relation> const& relation,
  expansion_cache& cache,
  bool& rule_applied) const
{
  if (auto const cached = cache.expanded.find(relation.get()); cached != cache.expanded.end()) {
    return cached->second;
  }
  int nesting         = 0;
  auto const children = relation->children_safe();
  for (std::size_t i = 0; i < children.size(); ++i) {
    auto expanded = expand(children[i], cache, rule_applied);
    nesting       = std::max(nesting, cache.nesting.at(expanded.get()));
    if (expanded != children[i]) { replace_child_at(relation.get(), i, std::move(expanded)); }
  }
  auto const subqueries = relation->subqueries_safe();
  for (std::size_t i = 0; i < subqueries.size(); ++i) {
    auto expanded = expand(subqueries[i], cache, rule_applied);
    nesting       = std::max(nesting, cache.nesting.at(expanded.get()));
    if (expanded != subqueries[i]) { replace_subquery_at(relation.get(), i, std::move(expanded)); }
  }

  std::shared_ptr<logical::relation> result = relation;
  if (relation->type() == logical::relation::relation_type::join && nesting < max_nesting) {
    auto const& join = static_cast<logical::join_relation const&>(*relation);
    if (join.join_type() == join_type_type::full) {
      if (auto expansion = expand_full_join(join); expansion != nullptr) {
        result       = std::move(expansion);
        rule_applied = true;
        ++nesting;
      }
    }
  }
  cache.expanded.emplace(relation.get(), result);
  cache.nesting.emplace(relation.get(), nesting);
  cache.nesting.emplace(result.get(), nesting);
  return result;
}

std::shared_ptr<logical::relation> full_join_expansion::expand_full_join(
  logical::join_relation const& join) const
{
  auto const* condition = join.condition();
  auto const projection = join.projection_indices();
  if (condition == nullptr || contains_subquery(condition) || projection.empty() ||
      !join.subqueries_unsafe().empty()) {
    return nullptr;
  }
  auto const children    = join.children_safe();
  auto const& left       = children[0];
  auto const& right      = children[1];
  auto const left_types  = left->data_types();
  auto column_types      = left_types;
  auto const right_types = right->data_types();
  column_types.insert(column_types.end(), right_types.begin(), right_types.end());
  // Casts whose input already has the cast's type keep their input unchanged: DataFusion compares
  // a Utf8 value with a Utf8View column as `x = CAST(y AS Utf8)`, a STRING-to-STRING cast in GQE,
  // which `has_widened_cast` would reject and which would keep `y` out of the equality keys of the
  // expanded joins (build 041: a CASE ... ELSE NULL string against r_name).
  auto stripped_condition = condition->clone();
  if (auto root = rewrite_expression(
        stripped_condition.get(),
        [&column_types](expression* expr,
                        std::vector<cudf::data_type> const&) -> std::unique_ptr<expression> {
          if (expr->type() != expression::expression_type::cast) { return nullptr; }
          auto const* cast    = static_cast<cast_expression const*>(expr);
          auto const children = expr->children();
          if (children.size() != 1 || children[0]->data_type(column_types) != cast->out_type()) {
            return nullptr;
          }
          return children[0]->clone();
        },
        transform_direction::UP);
      root != nullptr) {
    stripped_condition = std::move(root);
  }
  condition = stripped_condition.get();
  if (has_widened_cast(*condition)) { return nullptr; }
  // An integer division or a DOUBLE-to-integer cast truncates in GQE (Codex F9 r2: `a.id / 2 >
  // b.rk` matched other rows than DuckDB's DOUBLE division); such a FULL join stays unexpanded and
  // fails loudly as before F9.
  if (optimizer::utility::has_truncating_integer_operation(*condition, column_types)) {
    return nullptr;
  }
  auto const num_left  = static_cast<cudf::size_type>(left_types.size());
  auto const num_right = static_cast<cudf::size_type>(right->num_columns());

  // The anti branch emits the join's projection: a typed NULL for each left column and the right
  // column otherwise.
  std::vector<std::unique_ptr<expression>> padded;
  padded.reserve(projection.size());
  for (auto const index : projection) {
    if (index < num_left) {
      auto null_value = null_literal(left_types[static_cast<std::size_t>(index)]);
      if (null_value == nullptr) { return nullptr; }
      padded.push_back(std::move(null_value));
    } else {
      padded.push_back(std::make_unique<column_reference_expression>(index - num_left));
    }
  }

  auto left_join =
    std::make_shared<logical::join_relation>(left,
                                             right,
                                             std::vector<std::shared_ptr<logical::relation>>{},
                                             condition->clone(),
                                             join_type_type::left,
                                             projection);

  // The same predicate over the swapped inputs [R, L]: L's column i becomes num_right + i and
  // R's column num_left + j becomes j.
  auto anti_condition = condition->clone();
  auto remapped       = rewrite_expression(
    anti_condition.get(),
    [num_left, num_right](expression* expr,
                          std::vector<cudf::data_type> const&) -> std::unique_ptr<expression> {
      if (expr->type() != expression::expression_type::column_reference) { return nullptr; }
      auto const index = static_cast<column_reference_expression const*>(expr)->column_idx();
      return std::make_unique<column_reference_expression>(index < num_left ? index + num_right
                                                                            : index - num_left);
    },
    transform_direction::DOWN);
  if (remapped != nullptr) { anti_condition = std::move(remapped); }
  // L with a marker column that is never NULL: `L.0 IS NULL` is true or false on every row.
  std::vector<std::unique_ptr<expression>> marked_columns;
  marked_columns.reserve(static_cast<std::size_t>(num_left) + 1);
  for (cudf::size_type column = 0; column < num_left; ++column) {
    marked_columns.push_back(std::make_unique<column_reference_expression>(column));
  }
  marked_columns.push_back(
    std::make_unique<is_null_expression>(std::make_shared<column_reference_expression>(0)));
  auto marked_left = std::make_shared<logical::project_relation>(
    left, std::vector<std::shared_ptr<logical::relation>>{}, std::move(marked_columns));

  // R LEFT JOIN L+[m] keeps R's columns and the marker, which is NULL exactly for the right rows
  // that no left row matches; those pass the filter, once each.
  std::vector<cudf::size_type> right_columns(static_cast<std::size_t>(num_right));
  std::iota(right_columns.begin(), right_columns.end(), cudf::size_type{0});
  auto probe_columns = right_columns;
  probe_columns.push_back(num_right + num_left);
  auto probe =
    std::make_shared<logical::join_relation>(right,
                                             std::move(marked_left),
                                             std::vector<std::shared_ptr<logical::relation>>{},
                                             std::move(anti_condition),
                                             join_type_type::left,
                                             std::move(probe_columns));
  auto unmatched = std::make_shared<logical::filter_relation>(
    std::move(probe),
    std::vector<std::shared_ptr<logical::relation>>{},
    std::make_unique<is_null_expression>(std::make_shared<column_reference_expression>(num_right)),
    std::move(right_columns));
  auto unmatched_right = std::make_shared<logical::project_relation>(
    std::move(unmatched), std::vector<std::shared_ptr<logical::relation>>{}, std::move(padded));

  return std::make_shared<logical::set_relation>(
    std::move(left_join), std::move(unmatched_right), logical::set_relation::set_union_all);
}

}  // namespace gqe::optimizer
