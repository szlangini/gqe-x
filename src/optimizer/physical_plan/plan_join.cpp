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

#include "../../executor/join_predicate.hpp"
#include "../utility.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/utility.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/filter.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/sort.hpp>
#include <gqe/physical/top_k.hpp>
#include <gqe/utility/error.hpp>

#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <cassert>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace gqe {

namespace {

/** @brief Column types where known (`physical_plan_builder::checked_types`). */
using column_types_type = std::vector<std::optional<cudf::data_type>>;

/**
 * @brief Whether the join condition is composed only of equality leaves
 *        (`EQUAL` / `NULL_EQUALS`) connected by AND nodes.
 *
 * Assumes the input is a canonicalized boolean expression: NOTs pushed down
 * (e.g. `!(a || b)` rewritten to `!a && !b`) and ORs lifted out. Under
 * that canonical form, the only "equality-only" shape is an AND-tree whose
 * leaves are `EQUAL` or `NULL_EQUALS`.
 */
bool is_equality_only_condition(expression const* condition)
{
  // substrait_parser guarantees join condition is non-null (cross-join uses a
  // literal `true` condition); the assert documents that invariant.
  assert(condition != nullptr);
  if (condition->type() != expression::expression_type::binary_op) return false;
  auto const* bin        = static_cast<binary_op_expression const*>(condition);
  auto const child_exprs = condition->children();
  assert(child_exprs.size() == 2);
  switch (bin->binary_operator()) {
    case cudf::binary_operator::EQUAL:
    case cudf::binary_operator::NULL_EQUALS: return true;
    case cudf::binary_operator::LOGICAL_AND:
    case cudf::binary_operator::NULL_LOGICAL_AND:
      return is_equality_only_condition(child_exprs[0]) &&
             is_equality_only_condition(child_exprs[1]);
    default: return false;
  }
}

/** @brief Append the top-level conjuncts of `condition` (through either AND flavour). */
void collect_conjuncts(expression const* condition, std::vector<expression const*>& conjuncts)
{
  if (condition->type() == expression::expression_type::binary_op) {
    auto const op = static_cast<binary_op_expression const*>(condition)->binary_operator();
    if (op == cudf::binary_operator::LOGICAL_AND || op == cudf::binary_operator::NULL_LOGICAL_AND) {
      for (auto const* child : condition->children()) {
        collect_conjuncts(child, conjuncts);
      }
      return;
    }
  }
  conjuncts.push_back(condition);
}

/**
 * @brief Clone the conjunction of `conjuncts[begin, end)` (nonempty) as a balanced AND tree, so
 * that n conjuncts nest ceil(log2(n)) AND levels deep; a left-deep chain of hundreds of conjuncts
 * would exceed the plan serialization's nesting limit (Codex F8a r4). Two or three conjuncts keep
 * the left-deep shape.
 */
[[nodiscard]] std::shared_ptr<expression> make_balanced_conjunction(
  std::vector<expression const*> const& conjuncts, std::size_t begin, std::size_t end)
{
  assert(begin < end && end <= conjuncts.size());
  if (end - begin == 1) { return conjuncts[begin]->clone(); }
  auto const middle = begin + (end - begin + 1) / 2;
  return std::make_shared<logical_and_expression>(
    make_balanced_conjunction(conjuncts, begin, middle),
    make_balanced_conjunction(conjuncts, middle, end));
}

/** @brief Clone the conjunction of `conjuncts` (which must be nonempty). */
[[nodiscard]] std::unique_ptr<expression> make_conjunction(
  std::vector<expression const*> const& conjuncts)
{
  return make_balanced_conjunction(conjuncts, 0, conjuncts.size())->clone();
}

/**
 * @brief The type of `value` where it is known without gqe's assertion-based inference: a column
 * reference (validated by the caller), a literal, a cast (its target), and a CASE whose two
 * branches have the same known type. Anything else is unknown. gqe's `data_type()` is not called
 * on non-literal nodes because `if_then_else_expression::data_type` asserts equal branch types
 * (Codex F8a r3).
 */
[[nodiscard]] std::optional<cudf::data_type> known_type(expression const& value,
                                                        column_types_type const& column_types)
{
  auto const children = value.children();
  switch (value.type()) {
    case expression::expression_type::column_reference: {
      auto const index = static_cast<column_reference_expression const&>(value).column_idx();
      if (index < 0 || static_cast<std::size_t>(index) >= column_types.size()) {
        return std::nullopt;
      }
      return column_types[static_cast<std::size_t>(index)];
    }
    // A literal's type is its own; it reads no column.
    case expression::expression_type::literal: return value.data_type({});
    case expression::expression_type::cast:
      return static_cast<cast_expression const&>(value).out_type();
    case expression::expression_type::if_then_else: {
      if (children.size() != 3 || children[1] == nullptr || children[2] == nullptr) {
        return std::nullopt;
      }
      auto const then_type = known_type(*children[1], column_types);
      auto const else_type = known_type(*children[2], column_types);
      if (!then_type.has_value() || !else_type.has_value() || *then_type != *else_type) {
        return std::nullopt;
      }
      return then_type;
    }
    default: return std::nullopt;
  }
}

/**
 * @brief Whether `value` contains a cast to an integer type that can change its input's value: the
 * join AST computes every integer cast in INT64 without wrapping or rounding, the regular evaluator
 * in the target type, which wraps narrowing casts and truncates fractional values; a TRY_CAST loses
 * its NULL on overflow in both (KNOWN-GQE-LIMITS B-27, Codex F8a r7). Only a cast from the same
 * type or from a smaller integer type of a compatible sign is exact, for BIGINT targets too. No
 * cast to UINT64 is exact: the join's INT64 turns values of 2^63 or more negative (Codex F8a r9).
 * An input type that `known_type` cannot determine (for example arithmetic, an aggregate result, or
 * a CASE with differently typed branches) counts as inexact.
 */
[[nodiscard]] bool has_inexact_integer_cast(expression const& value,
                                            column_types_type const& column_types)
{
  if (value.type() == expression::expression_type::cast) {
    auto const& cast    = static_cast<cast_expression const&>(value);
    auto const out      = cast.out_type();
    auto const children = value.children();
    if (cudf::is_integral(out) && out.id() != cudf::type_id::BOOL8) {
      // The join computes integer casts in INT64, where UINT64 values of 2^63 or more turn
      // negative (Codex F8a r9).
      if (out.id() == cudf::type_id::UINT64) { return true; }
      if (children.size() != 1 || children[0] == nullptr) { return true; }
      auto const in = known_type(*children[0], column_types);
      if (!in.has_value()) { return true; }
      bool const exact =
        in->id() == out.id() || (cudf::is_integral(*in) && in->id() != cudf::type_id::BOOL8 &&
                                 cudf::size_of(*in) < cudf::size_of(out) &&
                                 (cudf::is_unsigned(*in) || !cudf::is_unsigned(out)));
      if (!exact) { return true; }
    }
  }
  auto const children = value.children();
  return std::ranges::any_of(children, [&](auto const* child) {
    return child == nullptr || has_inexact_integer_cast(*child, column_types);
  });
}

/**
 * @brief Whether `value` contains a division that is not a FLOAT64 division of FLOAT64 operands:
 * gqe divides integers in INT64 with C++ semantics (binary_op.cpp, eval.cpp), which DuckDB's `/`
 * does not (Codex F8a r7: (26, 460) instead of (27, 463) on nation). A division whose operand types
 * `known_type` cannot determine counts as integer division. Prod-DS query_50 divides explicit
 * DOUBLE casts.
 */
[[nodiscard]] bool has_integer_division(expression const& value,
                                        column_types_type const& column_types)
{
  if (value.type() == expression::expression_type::binary_op &&
      static_cast<binary_op_expression const&>(value).binary_operator() ==
        cudf::binary_operator::DIV) {
    auto const children = value.children();
    if (children.size() != 2 || std::ranges::any_of(children, [&](auto const* operand) {
          if (operand == nullptr) { return true; }
          auto const type = known_type(*operand, column_types);
          return !type.has_value() || type->id() != cudf::type_id::FLOAT64;
        })) {
      return true;
    }
  }
  auto const children = value.children();
  return std::ranges::any_of(children, [&](auto const* child) {
    return child == nullptr || has_integer_division(*child, column_types);
  });
}

/** @brief An inner-join condition split into a join part and a part filtered after the join. */
struct inner_join_condition_split {
  std::unique_ptr<expression> join_condition;    ///< Equality keys plus AST-supported conjuncts.
  std::unique_ptr<expression> filter_condition;  ///< Conjuncts the join AST cannot evaluate.
  cudf::size_type joined_width;                  ///< Columns of both inputs, which the join emits.
};

/**
 * @brief Split the conjuncts of an inner equi-join residual that the cuDF join AST cannot evaluate
 * (`gqe::detail::is_join_predicate_supported`) into a filter above the join.
 *
 * QEP lowers an inner join with equality keys and a residual as a mixed join, which evaluates the
 * residual with the cuDF AST, so `SUBSTR`, `CASE` or `IN` lists over strings fail there (Prod-DS
 * query_8, query_18 and query_50: "mixed join residual is not supported by the cuDF AST"). For an
 * inner join a row survives iff every conjunct is true, so the join can keep the equality keys and
 * the supported conjuncts and a filter can evaluate the rest on the join output with the regular
 * expression evaluator. Outer, semi and anti joins are not split: their residual decides matches.
 *
 * Only joins the base engine could not execute are split: a residual the join AST supports keeps
 * its join unchanged, casts included (Codex F8 r3). In a split join a conjunct with a cast the AST
 * would compute in a wider type with another value (to FLOAT32, to fixed point or to BOOL8,
 * `has_widened_join_predicate_cast`) is filtered after the join too, where the evaluator computes
 * it in its type; integer casts stay in the AST, which computes them in INT64 without wrapping. A
 * conjunct that must move and also contains a narrowing integer cast (an OR of both, Codex F8a r1)
 * would change that cast's value in the filter, and a narrowing cast that stays in the join's AST
 * is computed in INT64 (Codex F8a r6), so a split join with an inexact integer cast in either part
 * (any integer target, BIGINT included, from anything but a narrower integer, Codex F8a r7) fails
 * loudly instead, as does a split join with a division that is not of FLOAT64 operands (integer
 * division, Codex F8a r7).
 *
 * Only QEP splits: legacy_task_graph evaluates computed equality operands as join keys and runs
 * these joins as on 12ccf29; a split would drop such keys and multiply the join output (Codex F8a
 * r1).
 *
 * The inputs' schemas are read only once the conjuncts show that a split may be needed (some
 * conjunct the join AST cannot evaluate), through `input_types`
 * (`physical_plan_builder::checked_output_types`): every nested index is checked and each
 * relation is derived once per build. The logical `data_types` and the physical
 * `output_data_types` index projections unchecked and revisit shared inputs (2^i lookups for a
 * chain of i shared unions, joins or aggregates, Codex F8a r4, r5). An input whose schema is not
 * derived is not split, as on the base.
 *
 * @return The split, or `std::nullopt` if the join keeps its condition unchanged.
 */
template <typename InputTypes>
[[nodiscard]] std::optional<inner_join_condition_split> split_unsupported_inner_residual(
  logical::join_relation const& node,
  InputTypes&& input_types,
  optimization_parameters const* params)
{
  if (params == nullptr || params->execution_backend != execution_backend_type::qep_task_graph) {
    return std::nullopt;
  }
  auto const* condition = node.condition();
  // A join with an empty projection is count-only; QEP lowers no filter with an empty projection
  // (its project task needs a column), so such a join keeps its condition and fails loudly in QEP
  // lowering as before.
  if (node.join_type() != join_type_type::inner || condition == nullptr ||
      contains_subquery(condition) || node.projection_indices().empty()) {
    return std::nullopt;
  }
  std::vector<expression const*> conjuncts;
  collect_conjuncts(condition, conjuncts);
  // The residual is a conjunction of some of these conjuncts, so if the join AST supports every
  // conjunct it supports the residual and the join keeps its condition; no schema is read.
  if (std::ranges::all_of(conjuncts, [](auto const* conjunct) {
        return gqe::detail::is_join_predicate_supported(*conjunct);
      })) {
    return std::nullopt;
  }
  std::vector<expression const*> join_conjuncts;
  std::vector<expression const*> filter_conjuncts;
  for (auto const* conjunct : conjuncts) {
    bool const in_join = gqe::detail::is_join_predicate_supported(*conjunct) &&
                         !gqe::detail::has_widened_join_predicate_cast(*conjunct);
    (in_join ? join_conjuncts : filter_conjuncts).push_back(conjunct);
  }
  if (join_conjuncts.empty() || filter_conjuncts.empty()) { return std::nullopt; }
  std::optional<column_types_type> left_types  = input_types(0);
  std::optional<column_types_type> right_types = input_types(1);
  // An input whose schema is not derived, or that has no columns, gives no width to split
  // against; such a join keeps its condition as on the base.
  if (!left_types.has_value() || !right_types.has_value() || left_types->empty() ||
      right_types->empty()) {
    return std::nullopt;
  }
  auto column_types           = std::move(*left_types);
  auto const left_num_columns = static_cast<cudf::size_type>(column_types.size());
  auto const analysis = optimizer::utility::analyze_join_condition(condition, left_num_columns);
  if (!analysis.has_value() || analysis->keys.left.empty() || analysis->residual == nullptr ||
      gqe::detail::is_join_predicate_supported(*analysis->residual)) {
    return std::nullopt;
  }
  auto join_condition = make_conjunction(join_conjuncts);
  auto const kept =
    optimizer::utility::analyze_join_condition(join_condition.get(), left_num_columns);
  if (!kept.has_value() || kept->keys.left.empty()) { return std::nullopt; }
  column_types.insert(column_types.end(), right_types->begin(), right_types->end());
  auto const joined_width = static_cast<cudf::size_type>(column_types.size());
  // The split join emits all columns and the filter applies the original projection, which QEP's
  // join check (`index >= 0 && index < width`) no longer sees (Codex F8a r3).
  GQE_EXPECTS(std::ranges::all_of(node.projection_indices(),
                                  [&](auto index) { return index >= 0 && index < joined_width; }),
              "physical_plan_builder: join projection index is out of range");
  // Column references read their type by unchecked index, so every reference is validated against
  // the joined width before any type is inferred (Codex F8a r2); std::out_of_range if not.
  gqe::validate_column_references(gqe::collect_column_references(conjuncts), joined_width);
  // Both parts are checked (Codex F8a r6): the filter would wrap or truncate an inexact integer
  // cast, and the join's AST computes it in INT64 (a TRY_CAST loses its NULL on overflow,
  // KNOWN-GQE-LIMITS B-27); both divide integers in INT64 (Codex F8a r7). The join was not
  // executable before the split, so refusing it changes no executed join.
  GQE_EXPECTS(std::ranges::none_of(conjuncts,
                                   [&](auto const* conjunct) {
                                     return has_inexact_integer_cast(*conjunct, column_types);
                                   }),
              "GQE does not support an inner join residual that needs a filter after the join and "
              "contains a cast to an integer type that can change its value: only casts from a "
              "narrower integer type are exact, and none to UBIGINT (the join computes integer "
              "casts in BIGINT, without NULL for TRY_CAST, the filter would wrap or truncate them)",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::none_of(conjuncts,
                                   [&](auto const* conjunct) {
                                     return has_integer_division(*conjunct, column_types);
                                   }),
              "GQE does not support an inner join residual that needs a filter after the join and "
              "contains a division of operands that are not DOUBLE: gqe divides integers in "
              "BIGINT with truncation",
              std::invalid_argument);
  return inner_join_condition_split{
    std::move(join_condition), make_conjunction(filter_conjuncts), joined_width};
}

/**
 * @brief F23a: whether the left_{semi,anti} join `node` is a pure equality join with at least one
 * non-numeric key (VARCHAR, DATE, ...), which QEP cannot run as a mark join
 * (`physical_qep_transformation.cpp`: "mark join keys must be numeric").
 *
 * Pure equality: the condition is a conjunction of cross-input column equalities (EQUAL or
 * NULL_EQUALS, one null policy) and nothing else, so the regular semi/anti hash join evaluates it
 * exactly and the mixed join, whose AST widens casts (Codex F8 r5), is never reached.
 */
[[nodiscard]] bool is_non_numeric_equality_semi_anti(
  logical::join_relation const& node, std::vector<logical::relation*> const& children_logical)
{
  if (node.condition() == nullptr) { return false; }
  auto const left_types  = children_logical[0]->data_types();
  auto const right_types = children_logical[1]->data_types();
  auto const analysis    = optimizer::utility::analyze_join_condition(
    node.condition(), static_cast<cudf::size_type>(left_types.size()));
  if (!analysis.has_value() || analysis->keys.left.empty() || analysis->residual != nullptr ||
      analysis->keys.left.size() != analysis->keys.right.size()) {
    return false;
  }
  bool non_numeric = false;
  for (std::size_t i = 0; i < analysis->keys.left.size(); ++i) {
    auto const left  = analysis->keys.left[i];
    auto const right = analysis->keys.right[i];
    if (left < 0 || static_cast<std::size_t>(left) >= left_types.size() || right < 0 ||
        static_cast<std::size_t>(right) >= right_types.size() ||
        left_types[left] != right_types[right] || cudf::is_nested(left_types[left])) {
      return false;
    }
    non_numeric = non_numeric || !cudf::is_numeric(left_types[left]);
  }
  return non_numeric;
}

}  // namespace

std::shared_ptr<physical::relation> physical_plan_builder::plan_join(
  logical::join_relation const& node,
  std::vector<logical::relation*> const& children_logical,
  std::vector<std::shared_ptr<physical::relation>> children_physical,
  std::vector<std::shared_ptr<physical::relation>> subqueries_physical)
{
  assert(children_physical.size() == 2);

  // Currently GQE supports the following join types: inner, left, left_semi, left_anti, full,
  // single. There are three categories among these join types.
  // Cannot use broadcast join: full, single
  // Can only broadcast the right table: left
  // Free to broadcast either left or right table: inner, left_semi, left_anti
  //
  // For left_semi and left_anti based on the broadcasted side the materialization
  // differs with performance implications, hence, we need more benchmarking to decide the
  // logic of the side to be broadcasted
  // - Mark Join for left_{semi,anti} join is only enabled on left-side broadcast.
  //
  // So, we default the broadcast policy to broadcast_policy::right and only consider
  // broadcast_policy::left if it's an {inner,left_semi,left_anti} join.
  physical::broadcast_policy policy = physical::broadcast_policy::right;

  // If the join type is inner/left_{semi,anti} join, we broadcast the smaller table.
  if (node.join_type() == join_type_type::inner || node.join_type() == join_type_type::left_semi ||
      node.join_type() == join_type_type::left_anti) {
    auto const left_num_rows  = _estimator(children_logical[0]).num_rows;
    auto const right_num_rows = _estimator(children_logical[1]).num_rows;
    if (left_num_rows < right_num_rows) policy = physical::broadcast_policy::left;
  }

  // F23a: QEP lowers a broadcast-left left_{semi,anti} join only as a mark join, which needs
  // numeric keys. A pure equality join with a non-numeric key (Prod-DS query_28, query_63,
  // query_68: VARCHAR keys) builds the right input instead, the regular semi/anti hash join, which
  // the base already runs when the left input is larger. Only joins that would otherwise be such
  // a mark join change; legacy_task_graph, disabled mark joins and residuals keep the base choice.
  // gqe-cli refuses the query shapes that DataFusion emits as such joins with other semantics
  // (NOT IN, IN subqueries inside expressions, correlated ungrouped aggregates; B-27).
  if (policy == physical::broadcast_policy::left && _params != nullptr &&
      _params->join_use_mark_join &&
      _params->execution_backend == execution_backend_type::qep_task_graph &&
      (node.join_type() == join_type_type::left_semi ||
       node.join_type() == join_type_type::left_anti) &&
      is_non_numeric_equality_semi_anti(node, children_logical)) {
    policy = physical::broadcast_policy::right;
  }

  // If possible, enable unique keys join when building on broadcast side.
  gqe::unique_keys_policy unique_keys_pol = gqe::unique_keys_policy::none;
  if (policy == physical::broadcast_policy::right) {
    if (node.unique_keys_policy() == gqe::unique_keys_policy::right ||
        node.unique_keys_policy() == gqe::unique_keys_policy::either)
      unique_keys_pol = gqe::unique_keys_policy::right;
  } else {
    if (node.unique_keys_policy() == gqe::unique_keys_policy::left ||
        node.unique_keys_policy() == gqe::unique_keys_policy::either)
      unique_keys_pol = gqe::unique_keys_policy::left;
  }
  // Build side for unique keys join should have been determined by this point
  assert(unique_keys_pol != gqe::unique_keys_policy::either);

  // Apply global parameter gates (when params are provided via the node_manager path).

  // join_use_unique_keys is true by default, unless overridden by the gqe-cli
  if (_params && !_params->join_use_unique_keys) unique_keys_pol = gqe::unique_keys_policy::none;

  // Mark join: only valid for broadcast-left semi/anti.  Numeric-key precondition is also
  // required but can only be checked at execution time, so the executor still asserts it.
  bool const use_mark_join = (_params && _params->join_use_mark_join) &&
                             policy == physical::broadcast_policy::left &&
                             (node.join_type() == join_type_type::left_semi ||
                              node.join_type() == join_type_type::left_anti);

  /**
   * Hash-map cache is enabled when:
   * - mark-join is in use, OR
   * - the user opt-in is set AND the join condition is equality-only.
   */
  auto split = split_unsupported_inner_residual(
    node, [&](std::size_t side) { return checked_output_types(children_physical[side]); }, _params);
  auto const* join_condition = split ? split->join_condition.get() : node.condition();

  bool const is_equality_only = is_equality_only_condition(join_condition);
  bool const use_hash_map_cache =
    use_mark_join || ((_params && _params->join_use_hash_map_cache) && is_equality_only);

  bool const use_like_shift_and = _params && _params->filter_use_like_shift_and;

  // Perfect hashing is enabled only when BOTH hold:
  // - the global runtime flag join_use_perfect_hash is set (a master opt-in), AND
  // - the join_perfect_hash optimizer rule detected a PK/UK on the build side.
  // A false flag overrides the rule (off); a true flag honors the per-join decision.
  bool const pk_on_build_side = [&]() {
    if (policy == physical::broadcast_policy::right) {
      return node.perfect_hash_policy() == gqe::perfect_hash_policy::right ||
             node.perfect_hash_policy() == gqe::perfect_hash_policy::either;
    } else {
      return node.perfect_hash_policy() == gqe::perfect_hash_policy::left ||
             node.perfect_hash_policy() == gqe::perfect_hash_policy::either;
    }
  }();
  bool const use_perfect_hashing = (_params && _params->join_use_perfect_hash) && pk_on_build_side;

  // we construct the join with null left/right filter conditions. If left/right filter conditions
  // are provided, then use_hash_map_cache cannot be used when it's not unique-key-join, perfect
  // join, or mark join.
  // A split join emits all input columns, so the filter above it reads the original condition
  // coordinates and applies the original projection.
  std::vector<cudf::size_type> join_projection = node.projection_indices();
  if (split) {
    join_projection.resize(static_cast<std::size_t>(split->joined_width));
    std::iota(join_projection.begin(), join_projection.end(), cudf::size_type{0});
  }
  auto join =
    std::make_shared<physical::broadcast_join_relation>(std::move(children_physical[0]),
                                                        std::move(children_physical[1]),
                                                        std::move(subqueries_physical),
                                                        node.join_type(),
                                                        join_condition->clone(),
                                                        std::move(join_projection),
                                                        policy,
                                                        unique_keys_pol,
                                                        use_perfect_hashing,
                                                        /*left_filter_condition=*/nullptr,
                                                        /*right_filter_condition=*/nullptr,
                                                        use_hash_map_cache,
                                                        use_mark_join,
                                                        use_like_shift_and);
  if (!split) { return join; }
  return std::make_shared<physical::filter_relation>(
    std::move(join),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::move(split->filter_condition),
    node.projection_indices(),
    use_like_shift_and);
}

std::optional<physical_plan_builder::checked_types> physical_plan_builder::checked_output_types(
  std::shared_ptr<physical::relation> const& relation)
{
  GQE_EXPECTS(
    relation != nullptr, "physical_plan_builder: a join input is null", std::invalid_argument);
  if (auto const found = _checked_types.find(relation.get());
      found != _checked_types.end() && found->second.relation.lock() == relation) {
    return found->second.types;
  }
  if (++_checked_derivations > _checked_derivation_limit) {
    throw std::length_error(std::format(
      "physical_plan_builder: more than {} checked schema derivations", _checked_derivation_limit));
  }
  auto types = derive_checked_output_types(relation);
  _checked_types.insert_or_assign(relation.get(), checked_types_entry{relation, types});
  return types;
}

namespace {

/** @brief Throws std::out_of_range unless every column reference of `values` is below `width`. */
void check_references(std::vector<expression const*> const& values, std::size_t width)
{
  gqe::validate_column_references(gqe::collect_column_references(values),
                                  static_cast<cudf::size_type>(width));
}

/** @brief `input` projected to `indices`, each checked to be in `[0, input.size())`. */
column_types_type checked_projection(std::vector<cudf::size_type> const& indices,
                                     column_types_type const& input,
                                     char const* relation_name)
{
  column_types_type output;
  output.reserve(indices.size());
  for (auto const index : indices) {
    if (index < 0 || static_cast<std::size_t>(index) >= input.size()) {
      throw std::out_of_range(
        std::format("physical_plan_builder: {} projection index {} is out of range for {} columns",
                    relation_name,
                    index,
                    input.size()));
    }
    output.push_back(input[static_cast<std::size_t>(index)]);
  }
  return output;
}

/** @brief The expressions of `pointers` as pointers to const. */
template <typename Pointers>
std::vector<expression const*> const_expressions(Pointers const& pointers)
{
  return {pointers.begin(), pointers.end()};
}

}  // namespace

std::optional<physical_plan_builder::checked_types>
physical_plan_builder::derive_checked_output_types(
  std::shared_ptr<physical::relation> const& relation)
{
  using type          = physical::relation::relation_type;
  auto const children = relation->children_safe();
  auto input          = [&](std::size_t i) -> std::optional<checked_types> {
    if (i >= children.size()) { return std::nullopt; }
    return checked_output_types(children[i]);
  };
  switch (relation->type()) {
    case type::read: {
      // A read's types are its own member (no recursion).
      auto const types = static_cast<physical::read_relation const&>(*relation).output_data_types();
      return checked_types(types.begin(), types.end());
    }
    case type::filter: {
      auto in = input(0);
      if (!in) { return std::nullopt; }
      auto& filter = static_cast<physical::filter_relation&>(*relation);
      if (auto const* condition = filter.condition_unsafe()) {
        check_references({condition}, in->size());
      }
      return checked_projection(filter.projection_indices(), *in, "filter");
    }
    case type::project: {
      auto in = input(0);
      if (!in) { return std::nullopt; }
      auto const outputs =
        static_cast<physical::project_relation const&>(*relation).output_expressions_unsafe();
      check_references(const_expressions(outputs), in->size());
      checked_types types;
      types.reserve(outputs.size());
      for (auto const* output : outputs) {
        types.push_back(known_type(*output, *in));
      }
      return types;
    }
    case type::broadcast_join:
    case type::shuffle_join: {
      auto left  = input(0);
      auto right = input(1);
      if (!left || !right) { return std::nullopt; }
      auto const& join  = static_cast<physical::join_relation_base const&>(*relation);
      checked_types all = *left;
      all.insert(all.end(), right->begin(), right->end());
      if (auto const* condition = join.condition()) { check_references({condition}, all.size()); }
      switch (join.join_type()) {
        case join_type_type::inner:
        case join_type_type::full:
        case join_type_type::left:
        case join_type_type::single:
          return checked_projection(join.projection_indices(), all, "join");
        case join_type_type::left_semi:
        case join_type_type::left_anti:
          return checked_projection(join.projection_indices(), *left, "join");
        default: return std::nullopt;
      }
    }
    case type::concatenate_aggregate: {
      auto in = input(0);
      if (!in) { return std::nullopt; }
      auto const& aggregate = static_cast<physical::aggregate_relation_base const&>(*relation);
      auto const keys       = aggregate.keys_unsafe();
      auto const values     = aggregate.values_unsafe();
      auto referenced       = const_expressions(keys);
      for (auto const& value : values) {
        referenced.push_back(value.second);
      }
      check_references(referenced, in->size());
      checked_types types;
      types.reserve(keys.size() + values.size());
      for (auto const* key : keys) {
        types.push_back(known_type(*key, *in));
      }
      // Aggregate result types are not derived here; the guards treat unknown types as inexact.
      types.resize(keys.size() + values.size(), std::nullopt);
      return types;
    }
    // An ordered window emits columns of its generated identifier input that its join projects
    // (plan_window.cpp); neither is derived here, so a join over one is not split (Codex F8a r6).
    // QEP rejects both relations before and after F8a.
    case type::window:
    case type::gen_ident_col: return std::nullopt;
    case type::concatenate_sort: {
      auto in = input(0);
      if (!in) { return std::nullopt; }
      check_references(const_expressions(
                         static_cast<physical::sort_relation_base const&>(*relation).keys_unsafe()),
                       in->size());
      return in;
    }
    case type::top_k: {
      auto in = input(0);
      if (!in) { return std::nullopt; }
      auto const key = static_cast<physical::top_k_relation const&>(*relation).key_index();
      if (key < 0 || static_cast<std::size_t>(key) >= in->size()) {
        throw std::out_of_range(
          std::format("physical_plan_builder: top-k key index {} is out of range for {} columns",
                      key,
                      in->size()));
      }
      return in;
    }
    case type::fetch: return input(0);
    case type::union_all: {
      auto left  = input(0);
      auto right = input(1);
      if (!left || !right) { return std::nullopt; }
      if (left->size() != right->size()) {
        throw std::invalid_argument(
          std::format("physical_plan_builder: UNION ALL inputs have {} and {} columns",
                      left->size(),
                      right->size()));
      }
      for (std::size_t i = 0; i < left->size(); ++i) {
        if ((*left)[i] != (*right)[i]) { (*left)[i] = std::nullopt; }
      }
      return left;
    }
    // User-defined, write, bounded hash aggregate and shuffle relations: not derived, no split.
    default: return std::nullopt;
  }
}

}  // namespace gqe
