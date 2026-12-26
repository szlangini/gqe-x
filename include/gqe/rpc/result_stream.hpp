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
 * sent; the node manager rejects the answer if another number arrived. A protobuf message cannot
 * exceed 2 GiB, and the task manager used to hold the whole result about four times in host memory
 * (to_arrow_host, CombineChunks, the IPC sink and a string copy). Now it holds a bounded number of
 * slices:
 * - The task manager cuts each result view into row ranges of about
 *   @ref task_result_slice_bytes() device bytes (@ref result_row_ranges), copies one range to the
 *   host and serializes it (@ref send_result_slices) into a string of its exact size
 *   (@ref to_arrow_ipc). A slice over @ref max_result_message_bytes is halved until it fits; a
 *   single row over the bound fails the query.
 * - Once enough of a result was sent, its slices go through a @ref result_slice_pipeline: range
 *   i+1 is copied and serialized while slice i is sent. The task manager then holds one range's
 *   host copy and at most two serialized slices, the one in the sender bounded in size.
 * - The node manager decodes each slice as it arrives (@ref read_result_slice, every batch of it,
 *   zero-copy on the message's bytes) and keeps a rank's slices only if the rank's last message
 *   reports success. It answers with these batches as they are (no combined copy). Any failed rank
 *   fails the query, so a partial result never counts.
 * - Order: the rows of rank 0's slices in stream order, then rank 1's, and so on
 *   (`merge_partial_results`); within a rank, the result views in root-task order, each view's
 *   rows in order.
 *
 * The rows of the slices, concatenated, are exactly the rows of the result views in order. A
 * result without rows is one slice without rows (its schema), as before.
 *
 * # CP7: shared slices (result path v3)
 *
 * The node manager may give an execution a region of the node's shared-memory segment
 * (`ExecutePlanRequest.result_region`). The task manager then copies a slice of flat columns from
 * the device straight into the region and sends only its descriptor (`ExecutePlanResponse.
 * shared_slice`, @ref describe_shared_slice). The node manager builds the slice's batch over the
 * region without a copy (@ref read_shared_slice), with the same buffers as the IPC round trip of
 * the same slice (@ref make_flat_batch). The shared slices of a stream precede its IPC slices, and
 * `result_slices` counts both kinds.
 */

#pragma once

#include <arrow/type_fwd.h>

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace gqe::proto {
class SharedResultSlice;
}  // namespace gqe::proto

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

/**
 * @brief @p batch as an Arrow IPC stream: the schema and the one record batch.
 *
 * The writer runs twice on the same batch. The first pass only counts the bytes (no data is
 * copied), and the second writes them into a string of exactly that size. The bytes are the ones a
 * single pass into a growing buffer would produce, without that buffer's reallocations and its
 * final copy into the string.
 *
 * @throws std::runtime_error if Arrow cannot write the batch.
 */
[[nodiscard]] std::string to_arrow_ipc(arrow::RecordBatch const& batch);

/**
 * @brief CP7: the size of @ref to_arrow_ipc for @p batch, from the same writer's counting pass
 * (copies no data).
 *
 * @throws std::runtime_error if Arrow cannot write the batch.
 */
[[nodiscard]] std::int64_t arrow_ipc_size(arrow::RecordBatch const& batch);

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
 * @param first_row CP7: send only the ranges from the one that begins at this row (the ranges
 * themselves are those of the whole view, so a result resumed here is cut exactly as if it had
 * been sent from row 0).
 * @return The number of slices sent.
 * @throws std::runtime_error if one row alone exceeds @p max_message_bytes, or @p to_host returns
 * a batch of another row count; whatever @p to_host or @p send throws.
 * @throws std::invalid_argument if @p first_row is not the first row of a range.
 */
std::int64_t send_result_slices(
  std::int64_t num_rows,
  std::int64_t estimated_bytes,
  std::int64_t slice_bytes,
  std::int64_t max_message_bytes,
  std::function<std::shared_ptr<arrow::RecordBatch>(row_range)> const& to_host,
  std::function<void(std::string)> const& send,
  std::int64_t first_row = 0);

/**
 * @brief Sends serialized result slices on a background thread, in order, so that a task manager
 * copies and serializes the next slice while the previous one is sent.
 *
 * # Design
 *
 * The producer (the thread that copies result rows to the host) hands each slice to `operator()`.
 * The sender thread calls the send function on it. `operator()` first waits until the previous
 * slice has been sent, so at most two serialized slices exist at a time, one being sent and one
 * being handed over. The producer's own host copy of the next slice exists alongside them. The
 * send function is called on one thread, one slice at a time, in hand-over order, so the order of
 * the slices on the stream is the order of the `operator()` calls.
 *
 * Only the send function runs on the sender thread. It must not use CUDA or thread-local state of
 * the producer. The device-to-host copies stay on the producer's thread.
 *
 * ## Failure behavior
 *
 * An exception from the send function is kept, and the thread sends no further slice. The next
 * `operator()` or `finish()` call rethrows it on the producer's thread. The destructor never
 * throws. It drops a slice that was handed over but not yet started, waits for a send in progress
 * and joins the thread. A producer that fails therefore unwinds without waiting for more than the
 * send in progress.
 */
class pipelined_slice_sender {
 public:
  /**
   * @brief Starts the sender thread.
   *
   * @param send Takes one serialized slice. It runs on the sender thread.
   * @throws std::invalid_argument if @p send is empty.
   */
  explicit pipelined_slice_sender(std::function<void(std::string)> send);

  /// Stops and joins the sender thread (see the failure behavior above).
  ~pipelined_slice_sender();

  pipelined_slice_sender(pipelined_slice_sender const&)            = delete;
  pipelined_slice_sender& operator=(pipelined_slice_sender const&) = delete;
  pipelined_slice_sender(pipelined_slice_sender&&)                 = delete;
  pipelined_slice_sender& operator=(pipelined_slice_sender&&)      = delete;

  /**
   * @brief Hands @p slice to the sender thread after the previous slice was sent.
   *
   * @throws Whatever the send function threw for an earlier slice.
   */
  void operator()(std::string slice);

  /**
   * @brief Waits until every slice handed over was sent.
   *
   * @return The number of slices sent.
   * @throws Whatever the send function threw.
   */
  std::int64_t finish();

 private:
  void run();
  void wait_until_idle(std::unique_lock<std::mutex>& guard);

  std::function<void(std::string)> _send;
  std::mutex _mutex;
  std::condition_variable _changed;  ///< Signals every change of the fields below.
  std::string _pending;              ///< The slice handed over and not yet taken.
  bool _is_busy     = false;         ///< Whether a slice was handed over and not yet sent.
  bool _is_stopping = false;         ///< Whether the destructor stops the thread.
  std::exception_ptr _error;         ///< The send function's exception, if any.
  std::int64_t _sent = 0;            ///< The slices sent.
  std::thread _thread;               ///< Started last, after every field it uses.
};

/**
 * @brief Sends result slices in order, through a @ref pipelined_slice_sender once enough bytes were
 * sent, with a bound on what the sender holds.
 *
 * # Design
 *
 * A slice goes to the sender thread only if both hold:
 * - The slices handed over before it have at least `start_after_bytes` bytes. Until then every
 *   slice is sent on the calling thread, as without a pipeline. The node manager then already
 *   holds that many bytes of the result, and no longer makes a combined second copy of them at the
 *   end, so the pipeline's extra memory is paid for by a saving at least that large.
 * - The slice has at most `max_pipelined_bytes` bytes. A larger slice (a skewed range) is sent on
 *   the calling thread after the sender has sent everything handed to it, so a blocked sender
 *   never holds more than one slice of at most `max_pipelined_bytes` bytes.
 *
 * The extra host memory over sending on the calling thread is therefore at most one slice of
 * `max_pipelined_bytes` bytes and its serialized message in the transport. The order of the slices
 * is the order of the `operator()` calls in every case, since a slice sent on the calling thread
 * waits for the sender first.
 *
 * Errors are those of @ref pipelined_slice_sender, rethrown by the next `operator()` or `finish()`.
 */
class result_slice_pipeline {
 public:
  /**
   * @brief A pipeline that has sent nothing yet.
   *
   * @param send Takes one serialized slice, on the calling thread or on the sender thread, never
   * concurrently.
   * @param start_after_bytes The bytes to send on the calling thread before the sender is used.
   * @param max_pipelined_bytes The largest slice that the sender takes.
   * @throws std::invalid_argument if @p send is empty or @p start_after_bytes is negative.
   */
  result_slice_pipeline(std::function<void(std::string)> send,
                        std::int64_t start_after_bytes,
                        std::int64_t max_pipelined_bytes);

  /**
   * @brief Sends @p slice after every earlier one, on this thread or on the sender thread.
   *
   * @throws Whatever the send function threw for this or an earlier slice.
   */
  void operator()(std::string slice);

  /**
   * @brief Waits until every slice was sent.
   *
   * @return The number of slices sent.
   * @throws Whatever the send function threw.
   */
  std::int64_t finish();

 private:
  std::function<void(std::string)> _send;
  std::int64_t _start_after_bytes;
  std::int64_t _max_pipelined_bytes;
  std::int64_t _handed_bytes   = 0;  ///< The bytes of the slices handed over so far.
  std::int64_t _sent_here      = 0;  ///< The slices sent on the calling thread.
  std::int64_t _sent_by_sender = 0;  ///< The slices the sender sent, as of its last `finish`.
  std::optional<pipelined_slice_sender> _sender;  ///< Started at the first pipelined slice.
};

/**
 * @brief Where one flat column's Arrow buffers lie in an allocation: byte offsets from its start,
 * -1 for no buffer.
 *
 * The buffers are those of Arrow's C-data import of `cudf::to_arrow_host` (see
 * `task_manager::pinned_result_slice`): a validity bitmap of `ceil(rows / 8)` bytes only if the
 * column has NULLs, `rows * width` data bytes (BOOL: `ceil(rows / 8)` bytes of bit-packed values),
 * and for strings `rows + 1` offsets of `offsets_width` bytes and the characters.
 */
struct flat_column_layout {
  std::int64_t null_count    = 0;
  std::int64_t validity      = -1;
  std::int64_t data          = -1;
  std::int64_t data_bytes    = 0;
  std::int64_t chars         = -1;
  std::int64_t chars_bytes   = 0;
  std::int32_t offsets_width = 0;  ///< Strings: 4 or 8; 0 for fixed-width columns.
};

/// Returns a buffer of @p size bytes at byte @p offset of an allocation.
using flat_buffer_factory =
  std::function<std::shared_ptr<arrow::Buffer>(std::int64_t offset, std::int64_t size)>;

/**
 * @brief The batch of @p rows rows whose columns lie in an allocation as @p columns says, one per
 * field of @p schema, with buffers from @p buffer_at. A string column's characters are exposed up
 * to its last offset, as Arrow's C-data import does. Copies nothing.
 *
 * @throws std::logic_error if a string column's last offset is negative or exceeds its characters.
 */
[[nodiscard]] std::shared_ptr<arrow::RecordBatch> make_flat_batch(
  std::shared_ptr<arrow::Schema> schema,
  std::int64_t rows,
  std::span<flat_column_layout const> columns,
  flat_buffer_factory const& buffer_at);

/**
 * @brief Whether a field of type @p type can travel as a shared slice: the Arrow types that
 * `cudf::to_arrow_schema` gives the flat cuDF types (integers, FLOAT, DOUBLE, BOOL, DECIMAL32/64/
 * 128, DATE32, TIMESTAMP, DURATION, STRING and LARGE_STRING).
 */
[[nodiscard]] bool is_shared_slice_type(arrow::DataType const& type);

/**
 * @brief The descriptor of a slice that lies at [@p offset, @p offset + @p bytes) of a result
 * region. The column offsets in @p columns are relative to the region's first byte.
 *
 * @throws std::runtime_error if Arrow cannot serialize @p schema.
 */
[[nodiscard]] proto::SharedResultSlice describe_shared_slice(
  std::int64_t offset,
  std::int64_t bytes,
  std::int64_t rows,
  arrow::Schema const& schema,
  std::span<flat_column_layout const> columns);

/**
 * @brief The node manager's side of a shared slice: validates @p slice against its region and
 * builds its batch over the region without a copy (@ref make_flat_batch).
 *
 * Fail closed: the slice must lie in [@p min_offset, @p region_bytes) with at least one row; its
 * schema must parse and have one supported field (@ref is_shared_slice_type) per column; each
 * column's buffers must lie within the slice and have exactly the sizes above (a validity bitmap
 * exactly when the null count is positive, at most the rows); a string column's offsets width
 * must match its type, and its first and last offsets must satisfy 0 <= first <= last <= its
 * characters; and the batch must pass `arrow::RecordBatch::Validate`.
 *
 * @param slice The descriptor.
 * @param min_offset The end of the previous shared slice of the stream (0 for the first).
 * @param region_bytes The region's usable bytes.
 * @param buffer_at Returns the region's bytes [offset, offset + size). Called only for ranges
 * within the slice, after these checks of the descriptor; the string offsets are read through it.
 * @throws std::runtime_error if any check fails.
 */
[[nodiscard]] std::shared_ptr<arrow::RecordBatch> read_shared_slice(
  proto::SharedResultSlice const& slice,
  std::int64_t min_offset,
  std::int64_t region_bytes,
  flat_buffer_factory const& buffer_at);

/**
 * @brief Decodes one slice that a task manager sent: every record batch of its Arrow IPC stream,
 * in order (a task manager writes one; UC08 design review F4: never only the first).
 *
 * @return The batches; none if the stream holds only the schema.
 * @throws std::runtime_error if @p ipc is not an Arrow IPC stream.
 */
[[nodiscard]] std::vector<std::shared_ptr<arrow::RecordBatch>> read_result_slice(std::string ipc);

}  // namespace gqe::rpc
