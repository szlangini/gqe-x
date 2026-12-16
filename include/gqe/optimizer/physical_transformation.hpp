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

#pragma once

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/optimizer/estimator.hpp>
#include <gqe/physical/relation.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace gqe::logical {
class join_relation;
class window_relation;
}  // namespace gqe::logical

namespace gqe {

/**
 * @brief A builder for generating the physical plan from the logical plan.
 */
class physical_plan_builder {
 public:
  /**
   * @brief Construct a physical plan builder.
   *
   * @param[in] cat Catalog containing table metadata.
   * @param[in] params Optimization parameters used to gate per-operator algorithm choices.
   */
  physical_plan_builder(catalog const* cat, optimization_parameters const* params = nullptr)
    : _catalog(cat), _params(params), _estimator(cat)
  {
  }

  /**
   * @brief Generate a physical plan from a logical plan.
   *
   * @param[in] logical_plan Root relation of the logical plan.
   *
   * @return Generated physical plan.
   */
  std::shared_ptr<physical::relation> build(logical::relation const* logical_plan);

  /**
   * @brief The number of relation schemas that split joins derived in this builder (each relation
   * at most once, `checked_output_types`).
   */
  [[nodiscard]] std::size_t checked_output_derivations() const noexcept
  {
    return _checked_derivations;
  }

  /**
   * @brief Fail with `std::length_error` once split joins derive more than `limit` relation
   * schemas (a bound for tests of shared plans).
   */
  void limit_checked_output_derivations(std::size_t limit) noexcept
  {
    _checked_derivation_limit = limit;
  }

  /**
   * @brief The number of sort input schemas this builder requested (`output_data_types` of a
   * sort's physical input, needed only to materialize computed sort keys, F9).
   */
  [[nodiscard]] std::size_t sort_input_schema_lookups() const noexcept
  {
    return _sort_input_schema_lookups;
  }

  /**
   * @brief Fail with `std::length_error` before a sort requests more than `limit` input schemas
   * (a bound for tests of deep plans, whose recursive schema derivation can be exponential).
   */
  void limit_sort_input_schema_lookups(std::size_t limit) noexcept
  {
    _sort_input_schema_lookup_limit = limit;
  }

 private:
  /**
   * @brief The column types of a physical relation, each where it is known without gqe's
   * asserting type inference, else `std::nullopt`.
   */
  using checked_types = std::vector<std::optional<cudf::data_type>>;

  /**
   * @brief The checked output schema of `relation`, derived without `output_data_types`.
   *
   * Derived relations: read, filter, project, broadcast and shuffle joins (inner, full, left,
   * single, left semi and anti), concatenate aggregate (key types only; value types are unknown),
   * concatenate sort, top-k, fetch and UNION ALL. Every projection index, column reference and
   * key index of these is checked against its input width (`0 <= i < width`, `std::out_of_range`
   * otherwise) before a type is read by index. Each relation is derived once per build (memoized
   * by relation, counted by `checked_output_derivations`), so shared inputs stay linear. Any other
   * relation (window and generated identifier, Codex F8a r6; user-defined, write, bounded hash
   * aggregate) and any relation above one gives `std::nullopt`: its join is not split. Used only
   * by joins that split their condition (`plan_join`, F8a).
   */
  std::optional<checked_types> checked_output_types(
    std::shared_ptr<physical::relation> const& relation);

  std::optional<checked_types> derive_checked_output_types(
    std::shared_ptr<physical::relation> const& relation);

  std::shared_ptr<physical::relation> plan_join(
    logical::join_relation const& node,
    std::vector<logical::relation*> const& children_logical,
    std::vector<std::shared_ptr<physical::relation>> children_physical,
    std::vector<std::shared_ptr<physical::relation>> subqueries_physical);

  std::shared_ptr<physical::relation> plan_window(
    logical::window_relation const& node,
    std::vector<logical::relation*> const& children_logical,
    std::vector<std::shared_ptr<physical::relation>> children_physical,
    std::vector<std::shared_ptr<physical::relation>> subqueries_physical);

  catalog const* _catalog;
  optimization_parameters const* _params;
  // A cache for keeping track of the previously-generated physical relations. Without the cache,
  // the builder can only generate a tree instead of a DAG.
  std::unordered_map<logical::relation const*, std::weak_ptr<physical::relation>> _cache;
  /// The schemas that `checked_output_types` derived, with the relation they belong to.
  struct checked_types_entry {
    std::weak_ptr<physical::relation> relation;
    std::optional<checked_types> types;
  };
  std::unordered_map<physical::relation const*, checked_types_entry> _checked_types;
  std::size_t _checked_derivations      = 0;
  std::size_t _checked_derivation_limit = std::numeric_limits<std::size_t>::max();
  std::size_t _sort_input_schema_lookups      = 0;
  std::size_t _sort_input_schema_lookup_limit = std::numeric_limits<std::size_t>::max();
  estimator _estimator;
};

}  // namespace gqe
