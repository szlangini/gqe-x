/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/expression/expression.hpp>
#include <gqe/expression/subquery.hpp>
#include <gqe/optimizer/relation_traits.hpp>
#include <gqe/types.hpp>
#include <gqe/utility/helpers.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gqe {
namespace optimizer {
class logical_optimizer;
class optimization_rule;
}  // namespace optimizer
namespace logical {

class relation;

class aggregate_relation;
class fetch_relation;
class filter_relation;
class join_relation;
class project_relation;
class read_relation;
class set_relation;
class sort_relation;
class top_k_relation;
class user_defined_relation;
class window_relation;
class write_relation;

/**
 * @brief Base interface for a logical relation visitor.
 *
 * The default traversal is **post-order** (children before parent): the base
 * `visit_relation` catch-all calls `visit_children`, so every un-overridden
 * node type is automatically walked bottom-up. The optimizer driver does no
 * traversal; each rule's visitor is self-contained.
 *
 * Subclasses control traversal by overriding specific `visit(SpecificType*)`
 * methods and placing `visit_children(rel)` at the desired point:
 *  - `visit_children(rel)` first → post-order (bottom-up, default)
 *  - `visit_children(rel)` last → pre-order (top-down)
 *  - Omit `visit_children(rel)` → process only this node (no subtree walk)
 *
 * Un-overridden types fall through to `visit_relation`, which recurses
 * transparently. Override `visit_relation` with a no-op to suppress automatic
 * recursion for types not explicitly handled (e.g. in per-node-only visitors
 * like `rewrite_expressions_visitor`).
 *
 */
struct relation_visitor {
  virtual ~relation_visitor() = default;

  /// Generic catch-all. Default: post-order recurse via `visit_children`.
  /// Override to handle every node type uniformly, or to suppress recursion.
  virtual void visit_relation(relation* rel);

  virtual void visit(aggregate_relation*);
  virtual void visit(fetch_relation*);
  virtual void visit(filter_relation*);
  virtual void visit(join_relation*);
  virtual void visit(project_relation*);
  virtual void visit(read_relation*);
  virtual void visit(set_relation*);
  virtual void visit(sort_relation*);
  virtual void visit(top_k_relation*);
  virtual void visit(user_defined_relation*);
  virtual void visit(window_relation*);
  virtual void visit(write_relation*);

  /// Walk all children and subqueries of `rel`, calling `accept(*this)` on each.
  /// Call from within a `visit(SpecificType*)` override to opt into recursion.
  void visit_children(relation* rel);
};

class relation {
  friend class gqe::optimizer::logical_optimizer;
  friend class gqe::optimizer::optimization_rule;

 public:
  enum class relation_type {
    fetch,
    sort,
    top_k,
    project,
    aggregate,
    join,
    window,
    read,
    write,
    filter,
    set,
    user_defined
  };

  /**
   * @brief Construct a relation node.
   *
   * @param[in] children Child nodes of the new relation node.
   * @param[in] subqueries Subquery relations references by expressions owned by this relation
   */
  relation(std::vector<std::shared_ptr<relation>> children,
           std::vector<std::shared_ptr<relation>> subqueries);

  /**
   * @brief Destroy the relation.
   *
   * H2 item 1: removes the relation's entry from a `data_types_memo_scope` active on this thread,
   * so that a relation built later at the same address is computed afresh.
   */
  virtual ~relation();
  relation(const relation&)            = delete;
  relation& operator=(const relation&) = delete;

  /**
   * @brief Return the operator type of the relation.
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
   * @note Overrides ask for their children's types through `data_types_of`, so that a parse that
   * holds a `data_types_memo_scope` derives each relation's types only once.
   */
  [[nodiscard]] virtual std::vector<cudf::data_type> data_types() const = 0;

  /**
   * @brief Return a string representation (in json format) of this relation.
   *
   * @note The returned json string is not prettified. This is meant to be used in
   * conjunction with tools like [PlantUML](www.plantuml.com).
   */
  [[nodiscard]] virtual std::string to_string() const = 0;

  /**
   * @brief Return the number of columns in the output relation.
   *
   * @return Number of columns.
   */
  [[nodiscard]] cudf::size_type num_columns() const;

  /**
   * @brief Return the children nodes as a list of `shared_ptr`.
   *
   * @note The returned relations share ownership with the caller. This is less
   * performant than the `children_unsafe()` function. This function should
   * only be used in place of its `_unsafe` counterpart if sharing of ownership
   * is absolutely necessary.
   */
  [[nodiscard]] std::vector<std::shared_ptr<relation>> children_safe() const noexcept;

  /**
   * @brief Return the children nodes as a list of raw pointers.
   *
   * @note The returned relations do not share ownership. This object must be kept alive for the
   * returned relations to be valid.
   */
  [[nodiscard]] std::vector<relation*> children_unsafe() const noexcept;

  /**
   * @brief Return the number of children
   */
  [[nodiscard]] std::size_t children_size() const noexcept;

  /**
   * @brief Return the subquery relation nodes as a list of `shared_ptr`.
   *
   * @note The returned relations share ownership with the caller. This is the shared-ownership
   * counterpart of `subqueries_unsafe()`, mirroring `children_safe()`. Use it when subqueries
   * must outlive this relation, e.g. when an optimizer rule moves them onto a new node.
   */
  [[nodiscard]] std::vector<std::shared_ptr<relation>> subqueries_safe() const noexcept;

  /**
   * @brief Return the subquery relation nodes as a list of raw pointers.
   *
   * @note The returned relations do not share ownership. This object must be kept alive for the
   * returned relations to be valid.
   */
  [[nodiscard]] std::vector<relation*> subqueries_unsafe() const noexcept;

  /**
   * @brief Return the number of subqueries that reference this relation
   */
  [[nodiscard]] std::size_t subqueries_size() const noexcept;

  /**
   * @brief Overloading == operator to compare this relation with another.
   *
   * @note This function compares the logical logical plans rooted at `this` and `other`
   * recursively and literally. It does not compare whether the two plans are semantically
   * equivalent.
   *
   * @param other The other relation to compare to
   * @return true if this and other relation have the same structure and members
   * @return false otherwise
   */
  virtual bool operator==(const relation& other) const = 0;

  /**
   * @brief Return relation traits associated with this relation
   */
  [[nodiscard]] optimizer::relation_traits const& relation_traits() const noexcept;

  /**
   * @brief Set relation traits associated with this relation
   *
   * @param traits The relation traits to be set to
   */
  void set_relation_traits(std::unique_ptr<optimizer::relation_traits> traits);

 protected:
  /**
   * @brief Function to compare members defined in the logical relation base class
   *
   * @note We do not want to define this funtion in operator==() of this class to keep it pure
   * virtual
   *
   * @param other The other relation to compare with
   * @return true If all base class members are equal
   * @return false Otherwise
   */
  [[nodiscard]] bool compare_relation_members(const relation& other) const;

 private:
  // Child nodes of the current relation
  std::vector<std::shared_ptr<relation>> _children;
  // Input relations to child subquery expressions
  std::vector<std::shared_ptr<relation>> _subqueries;
  // Property traits accessible by the optimizers
  std::unique_ptr<optimizer::relation_traits> _relation_traits;
};

/**
 * @brief H2 item 1: memoize `relation::data_types` per relation on this thread while the scope
 * lives.
 *
 * `data_types` derives a relation's types from its children's, recursively, and the Substrait
 * parser asks for the types of inputs while it builds each parent (`num_columns`, the input types
 * of expressions), and once more for the whole plan in its trace line. Each request derives the
 * whole subtree again. While a scope is active on the calling thread, `data_types_of` derives each
 * relation's types once, stores them, and returns copies; the overrides ask for their children's
 * types through `data_types_of`, so the recursion is memoized too.
 *
 * Request scope: `substrait_parser::from_plan` holds the scope on its stack for one request's plan
 * and drops it when it returns. The parser builds each relation from finished children and does
 * not change it afterwards, so its stored types stay its types while the scope lives. A relation
 * destroyed while the scope is active on this thread removes its entry (`~relation`), so a relation
 * built later at the same address is derived afresh.
 *
 * In-place rewrites: optimizer rules change logical relations in place (projection indices,
 * children, expressions), which changes their types. The parser's callbacks (recursive CTEs,
 * hoisted invariant subplans, one-row inputs) optimize and run whole plans while `from_plan` is
 * still on the stack. Therefore `logical_optimizer::optimize` and every parser callback run under
 * a `data_types_memo_suspension`, which empties the store and pauses it: no type stored before a
 * rewrite is served after it, and nothing is stored while relations may change.
 *
 * A scope created while another one is active on this thread, or with `enabled` false, is inert:
 * `data_types_of` then behaves as `data_types` (with the outer scope's store, if any).
 */
class data_types_memo_scope {
 public:
  /**
   * @brief Start memoizing on this thread, unless `enabled` is false or a scope is already active.
   *
   * @param[in] enabled `optimization_parameters::memoize_plan_types`.
   */
  explicit data_types_memo_scope(bool enabled);

  /** @brief Stop memoizing on this thread if this scope started it, and drop the store. */
  ~data_types_memo_scope();

  data_types_memo_scope(data_types_memo_scope const&)            = delete;
  data_types_memo_scope& operator=(data_types_memo_scope const&) = delete;
  data_types_memo_scope(data_types_memo_scope&&)                 = delete;
  data_types_memo_scope& operator=(data_types_memo_scope&&)      = delete;

  /** @brief Whether this scope owns the thread's store (it is the active, outermost scope). */
  [[nodiscard]] bool owns_store() const noexcept { return _owns; }

  /**
   * @brief Test hook: how often `data_types_of` called `data_types` while this scope owned the
   * store (the misses). 0 for an inert scope.
   */
  [[nodiscard]] std::size_t derivations() const noexcept { return _derivations; }

  /** @brief Test hook: how many relations the store holds. 0 for an inert scope. */
  [[nodiscard]] std::size_t size() const noexcept { return _types.size(); }

  /**
   * @brief Test hook: how often `data_types_of` on this thread has returned stored types (the
   * hits), over all scopes so far. It grows only while a scope's store is active, so a parse with
   * `memoize_plan_types` raises it and one without leaves it unchanged.
   */
  [[nodiscard]] static std::size_t hits_on_this_thread() noexcept;

 private:
  friend std::vector<cudf::data_type> data_types_of(relation const& rel);
  friend class relation;
  friend class data_types_memo_suspension;

  bool _owns               = false;
  std::size_t _derivations = 0;
  std::unordered_map<relation const*, std::vector<cudf::data_type>> _types;
};

/**
 * @brief Pauses the `data_types_memo_scope` active on this thread, if any, for the lifetime of
 * this object, after emptying its store.
 *
 * Code that may rewrite logical relations in place (`logical_optimizer::optimize`), or that runs
 * foreign code from inside a parse (the parser's callbacks), holds one. While it lives,
 * `data_types_of` derives without storing, and a scope created meanwhile memoizes on its own. When
 * it ends, the paused scope resumes with an empty store, so every relation's types are derived
 * afresh from its current state. Suspensions nest.
 */
class data_types_memo_suspension {
 public:
  /** @brief Empty and pause this thread's active store, if any. */
  data_types_memo_suspension() noexcept;

  /** @brief Resume the paused store, if any. */
  ~data_types_memo_suspension();

  data_types_memo_suspension(data_types_memo_suspension const&)            = delete;
  data_types_memo_suspension& operator=(data_types_memo_suspension const&) = delete;
  data_types_memo_suspension(data_types_memo_suspension&&)                 = delete;
  data_types_memo_suspension& operator=(data_types_memo_suspension&&)      = delete;

  /** @brief Test hook: whether a store was active and is paused by this object. */
  [[nodiscard]] bool pauses_a_store() const noexcept { return _paused != nullptr; }

 private:
  data_types_memo_scope* _paused = nullptr;
};

/**
 * @brief The output types of `rel`: `rel.data_types()`, derived once per relation while a
 * `data_types_memo_scope` is active on this thread.
 *
 * @param[in] rel The relation. Must not change while the scope is active (see
 *            `data_types_memo_suspension`).
 *
 * @return A copy of the relation's output types.
 */
[[nodiscard]] std::vector<cudf::data_type> data_types_of(relation const& rel);

}  // namespace logical
}  // namespace gqe
