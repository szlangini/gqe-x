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

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace gqe {
namespace qep {

/**
 * @brief F19a: compute an ordered window (RANK, ROW_NUMBER, or LAG with the offset 1), or (F34) a
 * running SUM, MIN or MAX, on its input sorted by (partition keys, order keys).
 *
 * The physical planner lowers an ordered window to a `merge_sort_task` over the partition keys
 * (ascending) and the order keys (their directions and cuDF null precedences), followed by this
 * task. Normalization keeps the sorted result in one chunk on this ordering-preserving path; the
 * task retains every input chunk and fails loudly in `finalize` if more than one has rows.
 *
 * # Input shape
 *
 * Each call to `next` accepts one regular table of the types `input_data_types`: the relation's
 * kept columns `[0, kept_columns)`, then the materialized operands. Every partition key, order key
 * and argument is a column of it. A window without PARTITION BY has a constant partition key.
 *
 * # Semantics (DuckDB 1.5.6, Codex F19 design review)
 *
 * - RANK: 1 + the number of rows of the partition before the row's peers (rows with equal order
 *   keys, NULLs equal), `rank_method::MIN` of a presorted grouped scan. BIGINT.
 * - ROW_NUMBER: the row's position in its partition (an `INCLUDE` count scan, which counts NULL
 *   order keys). BIGINT. The (partition, order) tuples must be unique (#1): the task fails loudly
 *   on a tie (`cudf::distinct_count` of the key columns), since a peer order is arbitrary.
 * - LAG: the argument of the previous row of the partition, NULL for the first row (a grouped
 *   rolling LAG with the offset 1, preceding window 2 because cuDF's preceding window includes the
 *   current row, #10). The (partition, order) tuples must be unique, as for ROW_NUMBER (#1).
 * - F34: running SUM, MIN and MAX (frame `UNBOUNDED PRECEDING` to `CURRENT ROW`, ROWS or RANGE):
 *   the aggregate of the argument over the partition's rows up to the current one, NULL while
 *   every such argument is NULL. One presorted grouped scan of the argument (SUM or MIN/MAX, with
 *   a `COUNT_VALID` scan), whose values cuDF computes with NULLs replaced by the identity; the
 *   validity is rebuilt from the count when the argument holds NULL. The (partition, order) tuples
 *   must be unique, as for ROW_NUMBER (#1): RANGE peers would share a value. SUM takes integers
 *   (INT8 to INT64) and returns BIGINT: it scans in DECIMAL128 (no wrap) and fails loudly with
 *   `std::overflow_error` if a running sum leaves BIGINT (DuckDB's HUGEINT; class B). MIN and MAX
 *   take integers and timestamps (DATE included) and return the argument's type. Floating,
 *   decimal and string arguments are refused (gqe-cli lowers exact DECIMAL sums to integers).
 * - A FLOAT64 order key or LAG argument must hold no NaN, no infinity and no -0.0 (#7): DuckDB
 *   orders NaN last and normalizes -0.0 in an ordering column, cuDF does neither. Other floating
 *   types are refused.
 * - A DESCENDING order key must hold no NULL (#2): DataFusion serializes a plain DESC as DESC
 *   NULLS FIRST, DuckDB places its NULLs last.
 * - The input must have fewer than `INT32_MAX` rows (#12): cuDF's grouped scan computes the row
 *   count plus one in `size_type`.
 * - No input or only empty chunks gives a typed empty result (#9).
 *
 * # Output shape
 *
 * `finalize` returns one regular table `[kept columns..., window column]` in the input order.
 */
class ordered_window_task : public fold_task {
 public:
  /**
   * @brief Construct an ordered-window task.
   *
   * @param[in] kind `RANK`, `ROW_NUMBER`, `LAG`, or (F34) a running `SUM`, `MIN` or `MAX`.
   * @param[in] partition_column_indices The partition key columns (at least one).
   * @param[in] order_column_indices The order key columns (at least one except for RANK).
   * @param[in] column_orders The direction of each order key.
   * @param[in] argument_index The argument column of LAG, SUM, MIN and MAX, `std::nullopt` for
   * RANK and ROW_NUMBER.
   * @param[in] kept_columns The number of leading input columns of the output.
   * @param[in] input_data_types The input column types.
   *
   * @throws std::invalid_argument If the configuration is not one of the above.
   */
  ordered_window_task(cudf::aggregation::Kind kind,
                      std::vector<cudf::size_type> partition_column_indices,
                      std::vector<cudf::size_type> order_column_indices,
                      std::vector<cudf::order> column_orders,
                      std::optional<cudf::size_type> argument_index,
                      cudf::size_type kept_columns,
                      std::vector<cudf::data_type> input_data_types);

  /** @brief The output column types: the kept input columns and the window column. */
  [[nodiscard]] std::vector<cudf::data_type> output_data_types() const;

  /** @copydoc fold_task::initialize */
  [[nodiscard]] state_container initialize(
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc fold_task::next */
  void next(
    state_container_view inputs,
    state_container_view accumulator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc fold_task::finalize */
  [[nodiscard]] state_container finalize(
    state_container&& accumulator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc task::clone */
  [[nodiscard]] std::unique_ptr<task> clone() const override;

 private:
  cudf::aggregation::Kind _kind;
  std::vector<cudf::size_type> _partition_column_indices;
  std::vector<cudf::size_type> _order_column_indices;
  std::vector<cudf::order> _column_orders;
  std::optional<cudf::size_type> _argument_index;
  cudf::size_type _kept_columns;
  std::vector<cudf::data_type> _input_data_types;
};

}  // namespace qep
}  // namespace gqe
