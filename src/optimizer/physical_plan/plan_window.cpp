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
#include <gqe/utility/error.hpp>

#include <cudf/utilities/traits.hpp>

#include <numeric>
#include <stdexcept>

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
