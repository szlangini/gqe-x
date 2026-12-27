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

#include <gqe/utility/helpers.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gqe {

namespace physical {

class relation;
class read_relation;
class write_relation;
class bounded_hash_aggregate_relation;
class broadcast_join_relation;
class shuffle_join_relation;
class project_relation;
class concatenate_sort_relation;
class top_k_relation;
class filter_relation;
class concatenate_aggregate_relation;
class fetch_relation;
class union_all_relation;
class user_defined_relation;
class window_relation;
class gen_ident_col_relation;
class shuffle_relation;

/**
 * @brief Base interface for a physical relation visitor.
 *
 * By default, each visit method recurses into children and subqueries.
 * Override individual methods to customize behavior for specific relation types.
 */
struct relation_visitor {
  virtual ~relation_visitor() = default;

  virtual void visit(read_relation*);
  virtual void visit(write_relation*);
  virtual void visit(bounded_hash_aggregate_relation*);
  virtual void visit(broadcast_join_relation*);
  virtual void visit(shuffle_join_relation*);
  virtual void visit(project_relation*);
  virtual void visit(concatenate_sort_relation*);
  virtual void visit(top_k_relation*);
  virtual void visit(filter_relation*);
  virtual void visit(concatenate_aggregate_relation*);
  virtual void visit(fetch_relation*);
  virtual void visit(union_all_relation*);
  virtual void visit(user_defined_relation*);
  virtual void visit(window_relation*);
  virtual void visit(gen_ident_col_relation*);
  virtual void visit(shuffle_relation*);

 protected:
  /// Visit all children and subqueries of a relation.
  void visit_children(relation* rel);
};

/**
 * @brief Abstract base class for all physical relations.
 *
 * Compared to a logical relation, a physical relation encodes information on how to execute the
 * operation. For example, a logical join relation could correspond to either BroadcastJoin or
 * RepartitionedJoin physical relation.
 */
class relation {
 public:
  enum class relation_type {
    bounded_hash_aggregate,
    broadcast_join,
    concatenate_aggregate,
    concatenate_sort,
    fetch,
    filter,
    gen_ident_col,
    project,
    read,
    shuffle,
    shuffle_join,
    top_k,
    union_all,
    user_defined,
    window,
    write
  };

  /**
   * @brief Construct a new physical relation.
   *
   * @param[in] children Child nodes of the new relation.
   * @param[in] subqueries Subquery relations that are referenced within the expressions
   * associated with this relation.
   */
  relation(std::vector<std::shared_ptr<relation>> children,
           std::vector<std::shared_ptr<relation>> subqueries)
    : _children(std::move(children)), _subqueries(std::move(subqueries))
  {
  }

  /**
   * @brief Destroy the relation.
   *
   * H2 item 1: removes the relation's entry from an `output_types_memo_scope` active on this
   * thread, so that a relation built later at the same address is computed afresh.
   */
  virtual ~relation();
  relation(const relation&)            = delete;
  relation& operator=(const relation&) = delete;

  /**
   * @brief Return the child nodes of the current relation.
   *
   * @note The returned relations do not share ownership. This object must be kept alive for the
   * returned relations to be valid.
   */
  [[nodiscard]] std::vector<relation*> children_unsafe() const noexcept
  {
    return utility::to_raw_ptrs(_children);
  }

  /**
   * @brief Return owning child nodes of the current relation.
   */
  [[nodiscard]] std::vector<std::shared_ptr<relation>> children_safe() const noexcept
  {
    return _children;
  }

  [[nodiscard]] std::vector<relation*> subqueries_unsafe() const noexcept
  {
    return utility::to_raw_ptrs(_subqueries);
  }

  /**
   * @brief Return the number of children
   */
  [[nodiscard]] std::size_t children_size() const noexcept { return _children.size(); }

  /**
   * @brief Return the type of this physical relation.
   */
  [[nodiscard]] virtual relation_type type() const noexcept = 0;

  /**
   * @brief Accept a visitor.
   *
   * Implement the visitor pattern (https://en.wikipedia.org/wiki/Visitor_pattern) through double
   * dispatch.
   */
  virtual void accept(relation_visitor& visitor) = 0;

  /**
   * @brief Return the output data types of this relation.
   *
   * @return A vector whose size is equal to the number of columns in the
   * output relation. Element `i` of the vector records the type of column
   * `i`.
   *
   * @note Overrides ask for their children's types through `output_types_of`, so that a lowering
   * that holds an `output_types_memo_scope` derives each relation's types only once.
   */
  [[nodiscard]] virtual std::vector<cudf::data_type> output_data_types() const = 0;

  /**
   * @brief Return a string representation (in json format) of this relation.
   *
   * @note The returned json string is not prettified. This is meant to be used in
   * conjunction with tools like [PlantUML](www.plantuml.com).
   */
  [[nodiscard]] virtual std::string to_string() const = 0;

 private:
  std::vector<std::shared_ptr<relation>> _children;
  std::vector<std::shared_ptr<relation>> _subqueries;
};

/**
 * @brief H2 item 1: memoize `relation::output_data_types` per relation on this thread while the
 * scope lives.
 *
 * `output_data_types` derives a relation's types from its children's, recursively. A lowering that
 * asks for the types of many relations (each visit, the runtime-join-filter walk, the join and
 * aggregate checks) therefore derives every subtree again at each request: quadratic in the plan
 * depth, and more where an aggregate asks once per key. While a scope is active on the calling
 * thread, `output_types_of` derives each relation's types once, stores them, and returns copies.
 * The `output_data_types` overrides ask for their children's types through `output_types_of`, so
 * the recursion itself is memoized too.
 *
 * Request scope: the store is owned by the scope object, which the QEP lowering and the legacy
 * task-graph builder hold on their stack for one plan, and is destroyed when they return. Nothing
 * outlives that call, and no other thread or query sees the store. A physical relation does not
 * change after its construction (its children and expressions are fixed; `condition_unsafe` gives
 * access to the condition, which no type depends on), so its stored types stay its types while the
 * scope lives. A relation destroyed while the scope is active on this thread removes its entry
 * (`~relation`), so a relation built later at the same address is derived afresh.
 *
 * A scope created while another one is active on this thread, or with `enabled` false, is inert:
 * `output_types_of` then behaves as `output_data_types` (with the outer scope's store, if any).
 */
class output_types_memo_scope {
 public:
  /**
   * @brief Start memoizing on this thread, unless `enabled` is false or a scope is already active.
   *
   * @param[in] enabled `optimization_parameters::memoize_plan_types`.
   */
  explicit output_types_memo_scope(bool enabled);

  /** @brief Stop memoizing on this thread if this scope started it, and drop the store. */
  ~output_types_memo_scope();

  output_types_memo_scope(output_types_memo_scope const&)            = delete;
  output_types_memo_scope& operator=(output_types_memo_scope const&) = delete;
  output_types_memo_scope(output_types_memo_scope&&)                 = delete;
  output_types_memo_scope& operator=(output_types_memo_scope&&)      = delete;

  /** @brief Whether this scope owns the thread's store (it is the active, outermost scope). */
  [[nodiscard]] bool owns_store() const noexcept { return _owns; }

  /**
   * @brief Test hook: how often `output_types_of` called `output_data_types` while this scope
   * owned the store (the misses). 0 for an inert scope.
   */
  [[nodiscard]] std::size_t derivations() const noexcept { return _derivations; }

  /** @brief Test hook: how many relations the store holds. 0 for an inert scope. */
  [[nodiscard]] std::size_t size() const noexcept { return _types.size(); }

 private:
  friend std::vector<cudf::data_type> output_types_of(relation const& rel);
  friend class relation;

  bool _owns               = false;
  std::size_t _derivations = 0;
  std::unordered_map<relation const*, std::vector<cudf::data_type>> _types;
};

/**
 * @brief The output types of `rel`: `rel.output_data_types()`, derived once per relation while an
 * `output_types_memo_scope` is active on this thread.
 *
 * @param[in] rel The relation. Must not change while the scope is active.
 *
 * @return A copy of the relation's output types.
 */
[[nodiscard]] std::vector<cudf::data_type> output_types_of(relation const& rel);

}  // namespace physical
}  // namespace gqe
