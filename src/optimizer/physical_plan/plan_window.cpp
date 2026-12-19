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

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/gen_ident_col.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/window.hpp>
#include <gqe/types.hpp>
#include <gqe/utility/error.hpp>

#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <variant>

namespace gqe {

std::shared_ptr<physical::relation> physical_plan_builder::plan_window(
  logical::window_relation const& node,
  std::vector<logical::relation*> const& children_logical,
  std::vector<std::shared_ptr<physical::relation>> children_physical,
  std::vector<std::shared_ptr<physical::relation>> subqueries_physical)
{
  // if there is only a partition by and no order by, this should be converted to a physical
  // aggregate and join relation
  auto aggr_func          = node.aggr_func();
  auto arguments          = node.arguments_unsafe();
  auto partition_by       = node.partition_by_unsafe();
  auto order_by           = node.order_by_unsafe();
  auto order_dirs         = node.order_dirs();
  auto window_lower_bound = node.window_lower_bound();
  auto window_upper_bound = node.window_upper_bound();

  // F17: `MIN`/`MAX(s) OVER ()` of one bare STRING column over the whole input (Prod-DS
  // query_30) is a partition-only window with one partition: a constant INT32 key, materialized
  // after the input columns by the partition branch below, groups every row, and the join on it
  // gives each row the group's value. An empty input has no group and gives no row, as SQL does;
  // MIN and MAX ignore NULLs and give NULL for an all-NULL argument, as the aggregate does. cuDF
  // compares strings bytewise (unsigned), as DuckDB 1.5.6 without a collation does. Every other
  // frame-only window keeps the refusal at the end of this function: RANK has no argument, SUM of
  // an integer would need DuckDB's HUGEINT, and integer, DOUBLE or computed arguments are not
  // verified (gqe-cli's WindowArgument policy admits only this shape for VARCHAR).
  std::unique_ptr<expression> const whole_input_key = [&]() -> std::unique_ptr<expression> {
    bool const unbounded =
      std::holds_alternative<gqe::window_frame_bound::unbounded>(window_lower_bound) &&
      std::holds_alternative<gqe::window_frame_bound::unbounded>(window_upper_bound);
    bool const is_min_max =
      aggr_func == cudf::aggregation::MIN || aggr_func == cudf::aggregation::MAX;
    if (!partition_by.empty() || !order_by.empty() || !unbounded || !is_min_max ||
        arguments.size() != 1 ||
        arguments[0]->type() != expression::expression_type::column_reference) {
      return nullptr;
    }
    auto const input_types = children_logical[0]->data_types();
    if (arguments[0]->data_type(input_types).id() != cudf::type_id::STRING) { return nullptr; }
    return std::make_unique<literal_expression<int32_t>>(0);
  }();
  if (whole_input_key != nullptr) { partition_by.push_back(whole_input_key.get()); }

  // F19a: RANK, ROW_NUMBER and LAG (offset 1) with an ORDER BY are computed by the QEP on their
  // input sorted by (partition keys, order keys), without a row identifier or a join back
  // (physical_qep_transformation.cpp, qep::ordered_window_task). Their frame does not change them.
  // Without an ORDER BY they keep the base behavior: a frame-only window such as RANK() OVER ()
  // fails with the base refusal at the end of this function (Codex F19a r1 #5).
  //
  // F34: a running SUM, MIN or MAX (an ORDER BY and the frame UNBOUNDED PRECEDING to CURRENT
  // ROW, which the Substrait parser reads as `bounded{0}` for ROWS and RANGE alike) takes the same
  // path on the qep_task_graph backend only (decision (a)): the legacy backend keeps its base
  // lowering. The task needs unique (partition, order) tuples, so ROWS and RANGE agree, and refuses
  // floating, decimal and string arguments (gqe-cli lowers exact DECIMAL sums to integers).
  bool const is_running_window = [&]() {
    if (aggr_func != cudf::aggregation::SUM && aggr_func != cudf::aggregation::MIN &&
        aggr_func != cudf::aggregation::MAX) {
      return false;
    }
    auto const* upper = std::get_if<gqe::window_frame_bound::bounded>(&window_upper_bound);
    return !order_by.empty() &&
           std::holds_alternative<gqe::window_frame_bound::unbounded>(window_lower_bound) &&
           upper != nullptr && upper->get_bound() == 0 && _params != nullptr &&
           _params->execution_backend == execution_backend_type::qep_task_graph;
  }();
  bool const is_ordered_window =
    ((aggr_func == cudf::aggregation::RANK || aggr_func == cudf::aggregation::ROW_NUMBER ||
      aggr_func == cudf::aggregation::LAG) &&
     !order_by.empty()) ||
    is_running_window;
  // A partition-only RANK (every row ranks 1) would reach the partition branch with no measure
  // (Codex F19a r2 #4).
  if (aggr_func == cudf::aggregation::RANK && order_by.empty() && !partition_by.empty()) {
    throw std::runtime_error("RANK with PARTITION BY needs an ORDER BY in GQE.");
  }
  // ROW_NUMBER and LAG, which the parser accepts since F19a, have no base lowering.
  if ((aggr_func == cudf::aggregation::ROW_NUMBER || aggr_func == cudf::aggregation::LAG) &&
      order_by.empty()) {
    throw std::runtime_error("GQE supports ROW_NUMBER and LAG windows only with an ORDER BY.");
  }
  if (is_ordered_window) {
    GQE_EXPECTS(
      arguments.size() == (aggr_func == cudf::aggregation::LAG || is_running_window ? 1u : 0u),
      "plan_window: LAG, SUM, MIN and MAX take one argument, RANK and ROW_NUMBER none",
      std::invalid_argument);
    auto const null_placements = node.null_placements();
    GQE_EXPECTS(null_placements.size() == order_by.size() && order_dirs.size() == order_by.size(),
                "plan_window: an ordered window needs a direction and a NULL placement per order "
                "key",
                std::invalid_argument);
    auto const num_input_cols = children_logical[0]->num_columns();

    // Operands as bare columns after the input columns; a computed operand is materialized by a
    // project (as in the partition branch below).
    std::vector<std::unique_ptr<expression>> materialized;
    auto const as_column = [&](expression const* operand) -> std::unique_ptr<expression> {
      if (operand->type() == expression::expression_type::column_reference) {
        return operand->clone();
      }
      materialized.push_back(operand->clone());
      return std::make_unique<column_reference_expression>(
        num_input_cols + static_cast<cudf::size_type>(materialized.size()) - 1);
    };
    // Only a bare column reference repeats another: computed keys are never merged, since
    // expression equality does not compare every literal's validity (Codex F19a r1 #1: a typed
    // NULL and a zero literal compare equal).
    auto const repeats = [](std::vector<expression const*> const& earlier, expression const* e) {
      if (e->type() != expression::expression_type::column_reference) { return false; }
      auto const index = static_cast<column_reference_expression const*>(e)->column_idx();
      return std::ranges::any_of(earlier, [&](expression const* x) {
        return x->type() == expression::expression_type::column_reference &&
               static_cast<column_reference_expression const*>(x)->column_idx() == index;
      });
    };
    // A repeated partition key, and an order key that repeats a partition key or an earlier order
    // key, does not change the order or the peers; it is dropped from the sort (Codex F19 design
    // review #12). Its NULL check of a DESC key is dropped with it (Codex F19a r1 #6): a repeated
    // key is constant among the rows that its earlier occurrence leaves tied, so where its NULLs
    // are placed never changes the order or the peers.
    std::vector<expression const*> seen;
    std::vector<std::unique_ptr<expression>> partition_columns;
    for (auto const* key : partition_by) {
      if (repeats(seen, key)) { continue; }
      seen.push_back(key);
      partition_columns.push_back(as_column(key));
    }
    // A window without PARTITION BY has one partition: a constant INT32 key column (a zero-column
    // cuDF key table has no rows, Codex F19 design review #9).
    std::unique_ptr<expression> const constant_key =
      std::make_unique<literal_expression<int32_t>>(0);
    if (partition_columns.empty()) { partition_columns.push_back(as_column(constant_key.get())); }
    std::vector<std::unique_ptr<expression>> order_columns;
    std::vector<cudf::order> kept_orders;
    std::vector<cudf::null_order> null_precedences;
    for (std::size_t i = 0; i < order_by.size(); ++i) {
      if (repeats(seen, order_by[i])) { continue; }
      seen.push_back(order_by[i]);
      order_columns.push_back(as_column(order_by[i]));
      kept_orders.push_back(order_dirs[i]);
      // SQL placement (BEFORE: NULLS FIRST in the output) to cuDF precedence: cuDF reverses the
      // precedence of a DESCENDING key (Codex F19 design review #2).
      bool const nulls_first = null_placements[i] == cudf::null_order::BEFORE;
      bool const descending  = order_dirs[i] == cudf::order::DESCENDING;
      null_precedences.push_back(nulls_first != descending ? cudf::null_order::BEFORE
                                                           : cudf::null_order::AFTER);
    }
    // ROW_NUMBER, LAG and running windows ordered only by their partition keys order peers
    // arbitrarily.
    GQE_EXPECTS(aggr_func == cudf::aggregation::RANK || !order_columns.empty(),
                "plan_window: ROW_NUMBER, LAG and running windows ordered only by their PARTITION "
                "BY keys have no defined order",
                std::invalid_argument);
    std::vector<std::unique_ptr<expression>> argument_columns;
    for (auto const* argument : arguments) {
      argument_columns.push_back(as_column(argument));
    }

    auto input = std::move(children_physical[0]);
    if (!materialized.empty()) {
      bool const use_like_shift_and = _params && _params->filter_use_like_shift_and;
      std::vector<std::unique_ptr<expression>> project_expressions;
      for (cudf::size_type column = 0; column < num_input_cols; ++column) {
        project_expressions.push_back(std::make_unique<column_reference_expression>(column));
      }
      for (auto& operand : materialized) {
        project_expressions.push_back(std::move(operand));
      }
      input = std::make_shared<physical::project_relation>(std::move(input),
                                                           std::move(subqueries_physical),
                                                           std::move(project_expressions),
                                                           use_like_shift_and);
    }
    return std::make_shared<physical::window_relation>(std::move(input),
                                                       aggr_func,
                                                       std::move(argument_columns),
                                                       std::move(partition_columns),
                                                       std::move(order_columns),
                                                       std::move(kept_orders),
                                                       std::move(null_precedences),
                                                       num_input_cols);
  }

  if ((std::holds_alternative<gqe::window_frame_bound::bounded>(window_lower_bound) ||
       std::holds_alternative<gqe::window_frame_bound::bounded>(window_upper_bound)) &&
      (order_by.size() == 0)) {
    throw std::runtime_error("Custom window frame only supported when order_by is present.");
  }

  bool const use_like_shift_and       = _params && _params->filter_use_like_shift_and;
  bool const use_join_perfect_hashing = _params && _params->join_use_perfect_hash;

  // Convert to aggregate + join
  if (partition_by.size() > 0 && order_by.size() == 0) {
    // The QEP aggregates have no MEAN, so an AVG window aggregates SUM and COUNT_VALID of its
    // argument and divides them after the join, like the logical `mean_decomposition` rule does
    // for an AVG aggregate. DataFusion casts an integer AVG argument to Float64, and GQE stores
    // DECIMAL as FLOAT64, so the division is a floating-point one; an all-NULL partition has a
    // NULL sum, so its AVG is NULL.
    bool const is_mean = aggr_func == cudf::aggregation::MEAN;
    if (arguments.size() > 1) {
      throw std::runtime_error("Logical window relation can have at most one argument.");
    }

    // QEP aggregates read bare column references as keys and measures, and the join reads its
    // keys the same way (physical_qep_transformation.cpp), but a window's partition keys and
    // argument can be computed, e.g. the `CAST(x AS Float64)` DataFusion puts around an integer
    // AVG argument. A project below the aggregate and the join materializes each computed operand
    // as a column after the input columns; the join drops these columns again.
    auto const num_input_cols = children_logical[0]->num_columns();
    std::vector<std::unique_ptr<expression>> materialized;
    auto const as_column = [&](expression const* operand) -> std::unique_ptr<expression> {
      if (operand->type() == expression::expression_type::column_reference) {
        return operand->clone();
      }
      materialized.push_back(operand->clone());
      return std::make_unique<column_reference_expression>(
        num_input_cols + static_cast<cudf::size_type>(materialized.size()) - 1);
    };
    std::vector<std::unique_ptr<expression>> key_columns;
    for (auto const& partition_expr : partition_by) {
      key_columns.push_back(as_column(partition_expr));
    }
    std::vector<std::unique_ptr<expression>> argument_columns;
    for (auto const& argument : arguments) {
      argument_columns.push_back(as_column(argument));
    }
    auto const num_left_cols = num_input_cols + static_cast<cudf::size_type>(materialized.size());
    auto input               = std::move(children_physical[0]);
    if (!materialized.empty()) {
      std::vector<std::unique_ptr<expression>> project_expressions;
      for (cudf::size_type column = 0; column < num_input_cols; ++column) {
        project_expressions.push_back(std::make_unique<column_reference_expression>(column));
      }
      for (auto& operand : materialized) {
        project_expressions.push_back(std::move(operand));
      }
      // The computed operands are the only ones that can reference the window's subqueries.
      input = std::make_shared<physical::project_relation>(std::move(input),
                                                           std::move(subqueries_physical),
                                                           std::move(project_expressions),
                                                           use_like_shift_and);
      subqueries_physical.clear();
    }

    std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<expression>>> values;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
      if (is_mean) {
        auto const input_types = children_logical[0]->data_types();
        GQE_EXPECTS(cudf::is_floating_point(arguments[i]->data_type(input_types)),
                    "plan_window: an AVG window needs a floating-point argument",
                    std::invalid_argument);
        // DataFusion casts an integer AVG argument to FLOAT64. That is exact for integers of up to
        // 32 bits but rounds 64-bit integers above 2^53, so SUM / COUNT of the cast values can
        // differ from the exact average (DuckDB averages 9007199254740993 and -9007199254740992 to
        // 0.5, the cast values to 0.0). The corpus averages DOUBLE values only; reject the rest.
        // This sees only an immediate cast, written or implicit (`AVG(CAST(big AS DOUBLE))` is
        // rejected too). gqe-cli accepts these windows only under the guard framework's
        // WindowArgument and WindowKey policies (rust/gqe-cli/src/guard.rs,
        // experiment/design/NUMERIC-DOMAIN-POLICY.md): AVG of stored DECIMALs, MIN/MAX of integers
        // or stored DECIMALs, grammar keys as partition keys.
        if (arguments[i]->type() == expression::expression_type::cast) {
          auto const operand_type = arguments[i]->children()[0]->data_type(input_types);
          GQE_EXPECTS(
            operand_type.id() != cudf::type_id::INT64 && operand_type.id() != cudf::type_id::UINT64,
            "plan_window: an AVG window over a 64-bit integer is not supported (its "
            "FLOAT64 cast is not exact above 2^53)",
            std::invalid_argument);
        }
        values.emplace_back(cudf::aggregation::SUM, argument_columns[i]->clone());
        values.emplace_back(cudf::aggregation::COUNT_VALID, argument_columns[i]->clone());
      } else {
        values.emplace_back(aggr_func, argument_columns[i]->clone());
      }
    }

    std::vector<std::unique_ptr<expression>> aggregate_key_cols;
    for (auto const& key : key_columns) {
      aggregate_key_cols.push_back(key->clone());
    }

    // Initialize join condition. The partition keys join null-safely: rows whose key is NULL form
    // one partition, and the aggregate has a NULL-key group for them.
    std::unique_ptr<expression> join_condition = std::make_unique<nulls_equal_expression>(
      std::shared_ptr<expression>(key_columns[0]->clone()),
      std::make_shared<column_reference_expression>(num_left_cols));

    // If there's more than one join condition
    for (std::size_t partition_idx = 1; partition_idx < partition_by.size(); ++partition_idx) {
      join_condition = std::make_unique<logical_and_expression>(
        std::shared_ptr<expression>(std::move(join_condition)),
        std::make_shared<nulls_equal_expression>(
          std::shared_ptr<expression>(key_columns[partition_idx]->clone()),
          std::make_shared<column_reference_expression>(num_left_cols + partition_idx)));
    }

    // Keep the input columns, dropping the materialized operands, then the aggregated argument
    // column that follows the key columns of the aggregate (for AVG: its sum and its count).
    std::vector<cudf::size_type> join_indices(num_input_cols);
    std::iota(join_indices.begin(), join_indices.end(), 0);
    auto const first_value = num_left_cols + static_cast<cudf::size_type>(partition_by.size());
    join_indices.push_back(first_value);
    if (is_mean) { join_indices.push_back(first_value + 1); }

    // Perfect hashing is off for both relations. The perfect-hash aggregate rejects NULL keys,
    // nullable values and string keys, which partition keys can have, and no optimizer rule has
    // checked its eligibility here. The perfect-hash join is never selected for this join, because
    // QEP generation requires a unique-key policy other than `none` and, for null-safe keys, plain
    // equality (physical_qep_transformation.cpp); it is passed as off to say so.
    auto aggregate_relation =
      std::make_shared<physical::concatenate_aggregate_relation>(input,
                                                                 std::move(subqueries_physical),
                                                                 std::move(aggregate_key_cols),
                                                                 std::move(values),
                                                                 nullptr,
                                                                 /*perfect_hashing=*/false,
                                                                 use_like_shift_and);

    // both hash map cache and mark join are disabled for this inner join case
    auto join = std::make_shared<physical::broadcast_join_relation>(
      std::move(input),
      std::move(aggregate_relation),
      std::vector<std::shared_ptr<physical::relation>>(),
      join_type_type::inner,
      std::move(join_condition),
      std::move(join_indices),
      physical::broadcast_policy::right,
      gqe::unique_keys_policy::none,
      /*perfect_hashing=*/false,
      nullptr,
      nullptr,
      /*use_hash_map_cache=*/false,
      /*use_mark_join=*/false,
      use_like_shift_and);
    if (!is_mean) { return join; }

    // AVG = sum / count over the joined `input columns, sum, count`.
    std::vector<std::unique_ptr<expression>> output_expressions;
    output_expressions.reserve(static_cast<std::size_t>(num_input_cols) + 1);
    for (cudf::size_type column = 0; column < num_input_cols; ++column) {
      output_expressions.push_back(std::make_unique<column_reference_expression>(column));
    }
    output_expressions.push_back(std::make_unique<divide_expression>(
      std::make_shared<column_reference_expression>(num_input_cols),
      std::make_shared<column_reference_expression>(num_input_cols + 1)));
    return std::make_shared<physical::project_relation>(
      std::move(join),
      std::vector<std::shared_ptr<physical::relation>>{},
      std::move(output_expressions),
      use_like_shift_and);
  }
  // Use physical window relation
  else if (order_by.size() > 0) {
    std::vector<std::unique_ptr<expression>> argument_cols;
    for (auto const& argument_expr : arguments) {
      argument_cols.push_back(argument_expr->clone());
    }
    std::vector<std::unique_ptr<expression>> partition_by_cols;
    for (auto const& partition_expr : partition_by) {
      partition_by_cols.push_back(partition_expr->clone());
    }
    std::vector<std::unique_ptr<expression>> order_by_cols;
    for (auto const& order_expr : order_by) {
      order_by_cols.push_back(order_expr->clone());
    }

    auto const num_input_cols = children_logical[0]->num_columns();

    auto input_with_row_id =
      std::make_shared<physical::gen_ident_col_relation>(children_physical[0]);

    // reference the primary key col we just added to the input
    std::vector<std::unique_ptr<expression>> ident_cols;
    ident_cols.emplace_back(std::make_unique<column_reference_expression>(num_input_cols));

    auto window_relation = std::make_shared<physical::window_relation>(
      input_with_row_id,
      std::vector<std::shared_ptr<physical::relation>>(),
      aggr_func,
      std::move(ident_cols),
      std::move(argument_cols),
      std::move(partition_by_cols),
      std::move(order_by_cols),
      std::move(order_dirs),
      window_lower_bound,
      window_upper_bound,
      use_like_shift_and);

    // Initialize join condition
    std::unique_ptr<expression> join_condition = std::make_unique<equal_expression>(
      std::make_shared<column_reference_expression>(num_input_cols),
      std::make_shared<column_reference_expression>(num_input_cols + 1));

    // Drop the primary key col and append the window col
    std::vector<cudf::size_type> join_indices(num_input_cols);
    std::iota(join_indices.begin(), join_indices.end(), 0);
    join_indices.push_back(num_input_cols + 2);

    return std::make_shared<physical::broadcast_join_relation>(
      std::move(input_with_row_id),
      std::move(window_relation),
      std::vector<std::shared_ptr<physical::relation>>(),
      join_type_type::inner,
      std::move(join_condition),
      std::move(join_indices),
      physical::broadcast_policy::right,
      gqe::unique_keys_policy::none,
      use_join_perfect_hashing,
      nullptr,
      nullptr,
      false,
      false,
      use_like_shift_and);
  } else {
    throw std::runtime_error(
      "GQE currently doesn't support frame-only window functions. Logical window relation must "
      "have partition-by or order-by clause.");
  }
}

}  // namespace gqe
