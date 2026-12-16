/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/optimizer/physical_transformation.hpp>

#include "utility.hpp"

#include <gqe/expression/column_reference.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/fetch.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/logical/sort.hpp>
#include <gqe/logical/top_k.hpp>
#include <gqe/logical/user_defined.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/logical/write.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/fetch.hpp>
#include <gqe/physical/filter.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/set.hpp>
#include <gqe/physical/sort.hpp>
#include <gqe/physical/top_k.hpp>
#include <gqe/physical/user_defined.hpp>
#include <gqe/physical/write.hpp>
#include <gqe/utility/error.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace gqe {

std::shared_ptr<physical::relation> physical_plan_builder::build(
  logical::relation const* logical_relation)
{
  // Search the cache to see whether the physical relation has already been generated
  auto cache_iter = _cache.find(logical_relation);
  if (cache_iter != _cache.end()) return std::shared_ptr<physical::relation>(cache_iter->second);

  // Recursively transform the children logical relations into physical relations
  auto const children_logical   = logical_relation->children_unsafe();
  auto const subqueries_logical = logical_relation->subqueries_unsafe();

  std::vector<std::shared_ptr<physical::relation>> children_physical;
  std::vector<std::shared_ptr<physical::relation>> subqueries_physical;
  children_physical.reserve(children_logical.size());
  subqueries_physical.reserve(subqueries_logical.size());

  for (auto const child_logical : children_logical)
    children_physical.push_back(build(child_logical));

  for (auto const subquery_logical : subqueries_logical)
    subqueries_physical.push_back(build(subquery_logical));

  // Transform the current logical relation depending on the relation type
  std::shared_ptr<physical::relation> out_physical_relation;

  switch (logical_relation->type()) {
    case logical::relation::relation_type::read: {
      auto const logical_read_relation =
        dynamic_cast<logical::read_relation const*>(logical_relation);
      auto const partial_filter_ptr = logical_read_relation->partial_filter_unsafe();

      {
        auto const& tname     = logical_read_relation->table_name();
        out_physical_relation = std::make_shared<physical::read_relation>(
          std::move(subqueries_physical),
          logical_read_relation->column_names(),
          tname,
          partial_filter_ptr ? partial_filter_ptr->clone() : nullptr,
          logical_read_relation->data_types());
      }
      break;
    }
    case logical::relation::relation_type::write: {
      assert(children_physical.size() == 1);
      auto& input_physical = children_physical[0];

      auto const logical_insert_relation =
        dynamic_cast<logical::write_relation const*>(logical_relation);

      {
        auto const& tname     = logical_insert_relation->table_name();
        out_physical_relation = std::make_shared<physical::write_relation>(
          std::move(input_physical), logical_insert_relation->column_names(), tname);
        break;
      }
    }
    case logical::relation::relation_type::join: {
      out_physical_relation =
        plan_join(static_cast<logical::join_relation const&>(*logical_relation),
                  children_logical,
                  std::move(children_physical),
                  std::move(subqueries_physical));
      break;
    }
    case logical::relation::relation_type::project: {
      assert(children_physical.size() == 1);
      auto const logical_project_relation =
        dynamic_cast<logical::project_relation const*>(logical_relation);

      std::vector<std::unique_ptr<expression>> exprs;
      for (auto const& expr : logical_project_relation->output_expressions_unsafe())
        exprs.push_back(expr->clone());

      bool const use_like_shift_and = _params && _params->filter_use_like_shift_and;
      out_physical_relation =
        std::make_shared<physical::project_relation>(std::move(children_physical[0]),
                                                     std::move(subqueries_physical),
                                                     std::move(exprs),
                                                     use_like_shift_and);
      break;
    }
    case logical::relation::relation_type::fetch: {
      assert(children_physical.size() == 1);
      auto const logical_fetch_relation =
        dynamic_cast<logical::fetch_relation const*>(logical_relation);

      out_physical_relation =
        std::make_shared<physical::fetch_relation>(std::move(children_physical[0]),
                                                   logical_fetch_relation->offset(),
                                                   logical_fetch_relation->count());
      break;
    }
    case logical::relation::relation_type::filter: {
      assert(children_physical.size() == 1);
      auto const logical_filter_relation =
        dynamic_cast<logical::filter_relation const*>(logical_relation);

      bool const use_like_shift_and = _params && _params->filter_use_like_shift_and;

      out_physical_relation =
        std::make_shared<physical::filter_relation>(std::move(children_physical[0]),
                                                    std::move(subqueries_physical),
                                                    logical_filter_relation->condition()->clone(),
                                                    logical_filter_relation->projection_indices(),
                                                    use_like_shift_and);
      break;
    }
    case logical::relation::relation_type::sort: {
      assert(children_physical.size() == 1);
      auto const logical_sort_relation =
        dynamic_cast<logical::sort_relation const*>(logical_relation);

      auto const in_keys = logical_sort_relation->expressions_unsafe();
      std::vector<std::unique_ptr<expression>> keys;
      keys.reserve(in_keys.size());
      for (auto const& key : in_keys)
        keys.push_back(key->clone());

      bool const use_like_shift_and = _params && _params->filter_use_like_shift_and;

      // The QEP merge sort reads bare column references as keys (physical_qep_transformation.cpp).
      // A computed key (`ORDER BY p.score + coalesce(sum(f.score), 0)`, SNB bi-8) is evaluated by
      // a project below the sort as a column after the input columns, and a project above the
      // sort drops those columns again, so the output schema stays the input's. A key with an
      // integer division or a DOUBLE-to-integer cast is not materialized: GQE truncates both
      // (Codex F9 r2: `ORDER BY n_nationkey / 2` tied 0 and 1, DuckDB divides as DOUBLE), so the
      // sort fails loudly in QEP lowering as before F9.
      // The input schema is requested only for a computed key: deriving it recurses through every
      // input, which is exponential over stacked windows (Codex policies r1).
      bool const has_computed_key = std::ranges::any_of(keys, [](auto const& key) {
        return key->type() != expression::expression_type::column_reference;
      });
      std::vector<cudf::data_type> input_types;
      if (has_computed_key) {
        if (++_sort_input_schema_lookups > _sort_input_schema_lookup_limit) {
          throw std::length_error("physical_plan_builder: more than " +
                                  std::to_string(_sort_input_schema_lookup_limit) +
                                  " sort input schema lookups");
        }
        input_types = children_physical[0]->output_data_types();
      }
      auto const num_input_columns = static_cast<cudf::size_type>(input_types.size());
      bool const can_materialize_keys =
        has_computed_key && std::ranges::none_of(keys, [&](auto const& key) {
          return contains_subquery(key.get()) ||
                 optimizer::utility::has_truncating_integer_operation(*key, input_types);
        });
      auto sort_input = std::move(children_physical[0]);
      if (can_materialize_keys) {
        std::vector<std::unique_ptr<expression>> materialized;
        for (cudf::size_type column = 0; column < num_input_columns; ++column) {
          materialized.push_back(std::make_unique<column_reference_expression>(column));
        }
        for (auto& key : keys) {
          if (key->type() == expression::expression_type::column_reference) { continue; }
          materialized.push_back(std::move(key));
          key = std::make_unique<column_reference_expression>(
            static_cast<cudf::size_type>(materialized.size()) - 1);
        }
        sort_input = std::make_shared<physical::project_relation>(std::move(sort_input),
                                                                  std::move(subqueries_physical),
                                                                  std::move(materialized),
                                                                  use_like_shift_and);
        subqueries_physical.clear();
      }

      out_physical_relation = std::make_shared<physical::concatenate_sort_relation>(
        std::move(sort_input),
        std::move(subqueries_physical),
        std::move(keys),
        logical_sort_relation->column_orders(),
        logical_sort_relation->null_orders(),
        use_like_shift_and);

      if (can_materialize_keys) {
        std::vector<std::unique_ptr<expression>> input_columns;
        for (cudf::size_type column = 0; column < num_input_columns; ++column) {
          input_columns.push_back(std::make_unique<column_reference_expression>(column));
        }
        out_physical_relation = std::make_shared<physical::project_relation>(
          std::move(out_physical_relation),
          std::vector<std::shared_ptr<physical::relation>>{},
          std::move(input_columns),
          use_like_shift_and);
      }
      break;
    }
    case logical::relation::relation_type::top_k: {
      assert(children_physical.size() == 1);
      auto const* logical_top_k = dynamic_cast<logical::top_k_relation const*>(logical_relation);
      auto const* key           = logical_top_k->key_unsafe();
      // Logical normalization owns computed-key materialization
      GQE_EXPECTS(key->type() == expression::expression_type::column_reference,
                  "physical_plan_builder::build: Top-K key must be a column reference");

      auto const key_index = static_cast<column_reference_expression const*>(key)->column_idx();
      out_physical_relation =
        std::make_shared<physical::top_k_relation>(std::move(children_physical[0]),
                                                   key_index,
                                                   logical_top_k->column_order(),
                                                   logical_top_k->null_precedence(),
                                                   logical_top_k->offset(),
                                                   logical_top_k->count());
      break;
    }
    case logical::relation::relation_type::aggregate: {
      assert(children_physical.size() == 1);
      auto const logical_aggregate_relation =
        dynamic_cast<logical::aggregate_relation const*>(logical_relation);

      auto const in_keys = logical_aggregate_relation->keys_unsafe();
      std::vector<std::unique_ptr<expression>> keys;
      keys.reserve(in_keys.size());
      for (auto const& key : in_keys)
        keys.push_back(key->clone());

      auto const in_values = logical_aggregate_relation->measures_unsafe();
      std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<expression>>> values;
      values.reserve(in_values.size());
      for (auto const& [kind, expr] : in_values)
        values.emplace_back(kind, expr->clone());

      bool const use_like_shift_and  = _params && _params->filter_use_like_shift_and;
      bool const use_perfect_hashing = _params && _params->aggregation_use_perfect_hash &&
                                       logical_aggregate_relation->is_perfect_hashable();

      out_physical_relation =
        std::make_shared<physical::concatenate_aggregate_relation>(std::move(children_physical[0]),
                                                                   std::move(subqueries_physical),
                                                                   std::move(keys),
                                                                   std::move(values),
                                                                   nullptr,
                                                                   use_perfect_hashing,
                                                                   use_like_shift_and);
      break;
    }
    case logical::relation::relation_type::window: {
      out_physical_relation =
        plan_window(static_cast<logical::window_relation const&>(*logical_relation),
                    children_logical,
                    std::move(children_physical),
                    std::move(subqueries_physical));
      break;
    }
    case logical::relation::relation_type::set: {
      assert(children_physical.size() == 2);
      auto const logical_set_relation =
        dynamic_cast<logical::set_relation const*>(logical_relation);

      switch (logical_set_relation->set_operator()) {
        case logical::set_relation::set_union_all: {
          out_physical_relation = std::make_shared<physical::union_all_relation>(
            std::move(children_physical[0]), std::move(children_physical[1]));
          break;
        }
        default: throw std::logic_error("Unsupported set operator");
      }
      break;
    }
    case logical::relation::relation_type::user_defined: {
      if (subqueries_physical.size())
        throw std::logic_error("Subqueries are not supported in user-defined relations");

      auto const logical_user_defined_relation =
        dynamic_cast<logical::user_defined_relation const*>(logical_relation);

      out_physical_relation = std::make_shared<physical::user_defined_relation>(
        std::move(children_physical),
        logical_user_defined_relation->task_functor(),
        logical_user_defined_relation->last_child_break_pipeline());
      break;
    }
    default:
      throw std::logic_error("Cannot convert the logical relation to physical: " +
                             logical_relation->to_string());
  }

  _cache[logical_relation] = out_physical_relation;

  return out_physical_relation;
}

}  // namespace gqe
