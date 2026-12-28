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

#pragma once

#include <gqe/executor/eval.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/task.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace gqe {
namespace qep {

/**
 * @brief Evaluate projection expressions on a column-bearing logical relation.
 *
 * A count-only input (a row count without columns) is accepted when no expression references a
 * column; each output then fills its value to the row count.
 *
 * Bare column-reference expressions pass the exact input shared state through, including indirect
 * columns and repetitions. Computed expressions materialize only their unique operands and produce
 * owned direct columns in the original expression order.
 *
 * Before evaluating projection expressions that are not just column references, project creates
 * temporary views of any input columns they reference. Rows rejected by the valid mask are null in
 * those views. The original input columns are unchanged, and the valid-mask state is passed through
 * to the output.
 */
class project_task : public stateless_transform_task {
 public:
  /**
   * @brief Construct a projection task.
   *
   * @param[in] output_expressions Projection expressions in output-column order.
   */
  explicit project_task(std::vector<std::unique_ptr<gqe::expression>> output_expressions);

  /**
   * @copydoc stateless_transform_task::next
   */
  [[nodiscard]] std::optional<state_container> next(
    state_container_view inputs,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc task::clone
   */
  [[nodiscard]] std::unique_ptr<task> clone() const override;

  /** @brief The number of output columns (projection expressions). */
  [[nodiscard]] std::size_t num_output_columns() const noexcept
  {
    return _output_expressions.size();
  }

  /**
   * @brief The input column that output column `output_index` passes through unchanged.
   *
   * UC08 E1 (pipeline normalization traces grouping keys through projects with it).
   *
   * @return The input data-column index if the expression is a bare column reference, otherwise
   * (a computed expression, or an index out of range) `std::nullopt`.
   */
  [[nodiscard]] std::optional<cudf::size_type> passthrough_input_column(
    std::size_t output_index) const noexcept;

  /** @brief H2 item 2: the output expressions build literal scalars. */
  [[nodiscard]] bool evaluates_literal_scalars() const noexcept override { return true; }

  /** @brief H2 item 2: see `stateless_transform_task::share_literal_scalars`. */
  void share_literal_scalars(std::shared_ptr<literal_scalar_cache> cache) override
  {
    _literal_scalars = std::move(cache);
  }

  /** @brief H2 item 2 test hook: the output expressions' literal scalar cache, or null. */
  [[nodiscard]] literal_scalar_cache const* literal_scalars() const noexcept
  {
    return _literal_scalars.get();
  }

 private:
  /**
   * @brief Fill the reference-free output expressions to the row count of a count-only input.
   *
   * build-094: the F6 key project of a keyless join and the literal output of a semi join without
   * output columns read a count-only input.
   */
  [[nodiscard]] std::optional<state_container> next_over_row_count(
    cudf::size_type row_count,
    context_reference ctx_ref,
    query_stream const& stream_handle,
    rmm::device_async_resource_ref mr) const;

  /**
   * @brief CP9 B-G3: evaluate the computed roots at the positions of the input's gather source.
   *
   * Applies when `use_indirect_consumption` is set, the input has rows and no valid mask, every
   * computed operand is an indirect column of one gather source without bounds checks, and every
   * computed root may be evaluated indirectly (`expression_evaluator::can_try_evaluate_indirect`).
   * The output is the one `next` builds after gathering the operands. A root whose indirect
   * evaluation declines gathers the operands once and is evaluated as before.
   *
   * @return The output, or `std::nullopt` when the path does not apply and nothing ran.
   */
  [[nodiscard]] std::optional<state_container> try_next_over_indirect(
    state_container_view inputs,
    logical_table_view const& logical,
    context_reference ctx_ref,
    query_stream const& stream_handle,
    rmm::device_async_resource_ref mr) const;

  /** @brief Build the output from the computed results, in output order. */
  [[nodiscard]] state_container build_output(
    logical_table_view const& logical,
    std::vector<std::unique_ptr<cudf::column>>&& computed_results,
    query_stream const& stream_handle) const;

  std::vector<std::unique_ptr<gqe::expression>> _output_expressions;
  std::vector<cudf::size_type> _all_column_indices;
  std::vector<cudf::size_type> _computed_column_indices;
  expression_binding _expression_binding;
  /// H2 item 2: the output expressions' literal scalars, shared by the partition clones of this
  /// operator in one task graph (`share_literal_scalars`); null unless `cache_literal_scalars` is
  /// set.
  std::shared_ptr<literal_scalar_cache> _literal_scalars;
};

}  // namespace qep
}  // namespace gqe
