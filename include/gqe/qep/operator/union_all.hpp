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

#include <gqe/qep/task.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace gqe {
namespace qep {

/**
 * @brief Emit the rows of several materialized relations, one after another (UNION ALL).
 *
 * # Inputs
 *
 * The task has `predecessor_count` materialized predecessors. The executor concatenates their
 * results horizontally into one `initialize` input, in predecessor order, so the input is split
 * by position:
 *
 * - With output types (`N > 0` columns), every predecessor result must be a plain table of
 *   exactly `N` cuDF column slots whose types equal the output types. The input has
 *   `predecessor_count * N` slots.
 * - Without output types (count-only, e.g. `COUNT(*)` over the union), every predecessor result
 *   must be one `row_count` slot.
 *
 * Masked, indirect, mixed or mistyped inputs are rejected with `std::logic_error`; lowering
 * places each input behind an intermediate writer, which produces plain or count-only results.
 *
 * # Output
 *
 * `next` emits one chunk per entry of `emission_order`, which names the predecessor whose result
 * the chunk carries. A predecessor may be named more than once, so `SELECT ... UNION ALL` of the
 * same shared subplan emits its rows once per occurrence (a QEP has at most one edge between two
 * tasks). Plain chunks share the input's column states without copies; count-only chunks carry
 * the predecessor's row count. A zero-row input emits a schema-correct zero-row chunk.
 *
 * The union establishes no row order (`task_ordering::unordered`), as in SQL.
 *
 * # Concurrency
 *
 * Concurrent `next` calls atomically claim distinct chunks. The task launches no device work.
 */
class union_all_task final : public iterate_task {
 public:
  /**
   * @brief Construct a union over materialized predecessor results.
   *
   * @param[in] predecessor_count Number of distinct materialized predecessors. Must be positive.
   * @param[in] emission_order Predecessor index of each emitted chunk, in order. Must contain at
   *   least two entries, each smaller than `predecessor_count`, and name every predecessor.
   * @param[in] output_data_types Output column types in emission order. An empty list denotes
   *   count-only input and output.
   *
   * @throws std::invalid_argument If the arguments violate these requirements.
   */
  union_all_task(std::size_t predecessor_count,
                 std::vector<std::size_t> emission_order,
                 std::vector<cudf::data_type> output_data_types);

  /** @copydoc iterate_task::initialize */
  [[nodiscard]] state_container initialize(
    state_container_view inputs,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc iterate_task::next */
  [[nodiscard]] std::optional<state_container> next(
    state_container_view iterator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc task::clone */
  [[nodiscard]] std::unique_ptr<task> clone() const override;

  /** @brief Number of distinct materialized predecessors. */
  [[nodiscard]] std::size_t predecessor_count() const noexcept { return _predecessor_count; }

  /** @brief Predecessor index of each emitted chunk. */
  [[nodiscard]] std::vector<std::size_t> const& emission_order() const noexcept
  {
    return _emission_order;
  }

  /** @brief Output column types; empty for count-only. */
  [[nodiscard]] std::vector<cudf::data_type> const& output_data_types() const noexcept
  {
    return _output_data_types;
  }

 private:
  std::size_t _predecessor_count;
  std::vector<std::size_t> _emission_order;
  std::vector<cudf::data_type> _output_data_types;
};

}  // namespace qep
}  // namespace gqe
