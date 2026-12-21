/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

/**
 * @file
 * UC08 E2 (experiment/design/UC08-OOM.md, KNOWN-GQE-LIMITS B-17): a query result travels from a
 * task manager to the node manager as a stream of slices.
 *
 * `ExecutePlan` is a server-streaming RPC. Every message but the last carries one slice of the
 * result in `arrow_ipc_result`: an Arrow IPC stream with the schema and one record batch. The last
 * message carries no slice and the status fields, among them `result_slices`, the number of slices
 * sent; the node manager rejects the answer if another number arrived. A protobuf message cannot exceed 2 GiB, and the
 * task manager used to hold the whole result about four times in host memory (to_arrow_host,
 * CombineChunks, the IPC sink and a string copy). Now it holds one slice at a time:
 * - The task manager cuts each result view into row ranges of about
 *   @ref task_result_slice_bytes() device bytes (@ref result_row_ranges), copies one range to the
 *   host and serializes it (@ref send_result_slices). A slice over @ref max_result_message_bytes is
 *   halved until it fits; a single row over the bound fails the query.
 * - The node manager decodes each slice as it arrives (@ref read_result_slice, every batch of it)
 *   and keeps a rank's slices only if the rank's last message reports success. Any failed rank
 *   fails the query, so a partial result never counts.
 * - Order: the rows of rank 0's slices in stream order, then rank 1's, and so on
 *   (`merge_partial_results`); within a rank, the result views in root-task order, each view's
 *   rows in order.
 *
 * The rows of the slices, concatenated, are exactly the rows of the result views in order. A
 * result without rows is one slice without rows (its schema), as before.
 */

#pragma once

#include <arrow/type_fwd.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gqe::rpc {

/// The device bytes of one slice that a task manager aims for: 64 MiB, as DoGet's slices.
inline constexpr std::int64_t default_task_result_slice_bytes = std::int64_t{64} << 20;

/**
 * @brief The largest serialized slice in one `ExecutePlanResponse`: 1 GiB, half of protobuf's 2 GiB
 * message limit.
 */
inline constexpr std::int64_t max_result_message_bytes = std::int64_t{1} << 30;

/**
 * @brief The slice size of a task manager's result: @ref default_task_result_slice_bytes, or the
 * positive integer in the environment variable `GQE_TEST_TASK_RESULT_SLICE_BYTES`. The variable is
 * an internal test hook (the Flight test harness sets it so that small fixture results travel in
 * several messages), not a configuration parameter. Read once per process.
 */
[[nodiscard]] std::int64_t task_result_slice_bytes();

/** @brief The rows [begin, end) of a result view. */
struct row_range {
  std::int64_t begin;
  std::int64_t end;

  bool operator==(row_range const&) const = default;
};

/**
 * @brief Cuts @p num_rows rows of about @p estimated_bytes bytes into consecutive ranges of about
 * @p slice_bytes bytes each (at the average row size, at least one row per range).
 *
 * @return The ranges in row order; they cover [0, @p num_rows) exactly. No rows: one empty range.
 * @throws std::invalid_argument if @p num_rows or @p estimated_bytes is negative, or
 * @p slice_bytes is not positive.
 */
[[nodiscard]] std::vector<row_range> result_row_ranges(std::int64_t num_rows,
                                                       std::int64_t estimated_bytes,
                                                       std::int64_t slice_bytes);

/** @brief @p batch as an Arrow IPC stream: the schema and the one record batch. */
[[nodiscard]] std::string to_arrow_ipc(arrow::RecordBatch const& batch);

/**
 * @brief Sends @p num_rows rows as slices, in row order: each range of @ref result_row_ranges is
 * copied to the host with @p to_host, serialized with @ref to_arrow_ipc and passed to @p send. A
 * serialized range over @p max_message_bytes is halved (recursively) before it is sent.
 *
 * @param num_rows The rows of the result view.
 * @param estimated_bytes The view's estimated device bytes.
 * @param slice_bytes The target size of one range, see @ref task_result_slice_bytes.
 * @param max_message_bytes The largest serialized slice, see @ref max_result_message_bytes.
 * @param to_host Returns the host batch of one range (it must have the range's rows).
 * @param send Takes one serialized slice.
 * @return The number of slices sent.
 * @throws std::runtime_error if one row alone exceeds @p max_message_bytes, or @p to_host returns
 * a batch of another row count; whatever @p to_host or @p send throws.
 */
std::int64_t send_result_slices(
  std::int64_t num_rows,
  std::int64_t estimated_bytes,
  std::int64_t slice_bytes,
  std::int64_t max_message_bytes,
  std::function<std::shared_ptr<arrow::RecordBatch>(row_range)> const& to_host,
  std::function<void(std::string)> const& send);

/**
 * @brief Decodes one slice that a task manager sent: every record batch of its Arrow IPC stream,
 * in order (a task manager writes one; UC08 design review F4: never only the first).
 *
 * @return The batches; none if the stream holds only the schema.
 * @throws std::runtime_error if @p ipc is not an Arrow IPC stream.
 */
[[nodiscard]] std::vector<std::shared_ptr<arrow::RecordBatch>> read_result_slice(std::string ipc);

}  // namespace gqe::rpc
