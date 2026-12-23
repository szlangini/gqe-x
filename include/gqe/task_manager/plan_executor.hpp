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

#pragma once

#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/storage/column_cache_index.hpp>
#include <gqe/storage/descriptor.hpp>
#include <gqe/task_manager/remote_table_cache.hpp>
#include <gqe/task_manager/service.hpp>

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace gqe {
class task_manager_context;
}

namespace gqe::task_manager {

/**
 * @brief Functor that builds and executes a task graph from a deserialized physical plan.
 *
 * Each call to operator() receives a plan and a set of storage descriptors,
 * updates the remote table cache, builds a task graph, executes it, and
 * returns the result as Arrow IPC bytes.
 *
 * Every execution phase is wrapped in an NVTX range so that per-stage timing can
 * be recorded externally. Each phase sits in its own block so that its range ends
 * at the phase boundary; values used after a phase are declared outside that block.
 * Wrap any phase added here in its own NVTX range.
 *
 * ## Thread Safety
 *
 * Calls are not synchronized and must not overlap. The calling thread must have run
 * `utility::enter_device_thread` for the context's device. The plan executor does not select the
 * device itself.
 */
class plan_executor {
 public:
  /**
   * @brief Construct a new plan executor.
   *
   * @param[in] ctx           The task manager context (single or multi-process).
   * @param[in] rank          This task manager's rank.
   * @param[in] multi_process Whether to use multi-process execution.
   */
  plan_executor(task_manager_context* ctx, int rank, bool multi_process);

  /**
   * @brief Execute a physical plan.
   *
   * @param[in] plan        The physical relation graph and its query-scoped node IDs.
   * @param[in] query_id    Unique identifier for this query.
   * @param[in] descriptors Storage descriptors for the tables referenced by the plan.
   * @param[in] opt_params  Optimization parameters forwarded from the node manager for this query.
   * @param[in] send_slice  Takes the result slices of a SELECT query, in order (UC08 E2,
   *            @ref send_result_views); a write plan sends none.
   * @param[in] cache_scope The client request this execution belongs to (P-CACHE). Reads share
   *            device columns only within one scope, and the final execution drops them. Without a
   *            scope, the device column cache is dropped and stays unused.
   * @return The execution result: the write statistics of a write plan.
   * @throws std::invalid_argument If `qep_task_graph` is selected for multi-process execution or a
   *         write plan, because QEP state migration and write-statistics propagation are not
   *         supported.
   */
  service::execution_result operator()(
    physical::identified_plan plan,
    utility::uuid query_id,
    std::vector<storage::descriptor> descriptors,
    gqe::optimization_parameters opt_params,
    service::result_sink const& send_slice,
    std::optional<storage::device_cache_scope> cache_scope = std::nullopt);

  /**
   * @brief Overwrite the contents of shared_segment_memory statistics tables from projected Arrow
   * data.
   *
   * Updates the remote table cache with the stats tables' descriptors, then for each write
   * deserializes its Arrow IPC payload into a device table and replaces the corresponding table's
   * row group (rank 0 writes shared memory; all ranks update local references). Uses the persistent
   * cache so the row groups written here are visible to a subsequent read of the same table.
   *
   * @param[in] writes      Per-table projected contents (Arrow IPC; empty payload clears the
   * table).
   * @param[in] query_id    Unique identifier for this refresh.
   * @param[in] descriptors Storage descriptors for the statistics tables.
   * @param[in] epoch       Monotonic value mixed into shared-object names.
   */
  void refresh_stats(std::vector<service::stats_table_write> writes,
                     utility::uuid query_id,
                     std::vector<storage::descriptor> descriptors,
                     std::uint64_t epoch);

  /**
   * @brief End a request's device column cache scope after the request failed or ended without
   * its final execution (P-CACHE). A no-op if the scope already ended.
   *
   * @param[in] scope The request's scope id.
   */
  void end_cache_scope(utility::uuid const& scope);

 private:
  task_manager_context* _ctx;
  remote_table_cache _cache;
  int _rank;
  /// P-CACHE: the scope of the current client request, and the most query-pool bytes any of its
  /// executions had allocated at once, with `track_query_memory`.
  std::optional<utility::uuid> _request_scope;
  std::uint64_t _request_peak_bytes = 0;
  /// P-CACHE: the client request whose cache counters `_cache_request_start` holds at its start.
  std::optional<utility::uuid> _cache_request;
  storage::detail::column_cache_statistics _cache_request_start;
  bool _multi_process;
};

/**
 * @brief A result view whose sliced STRING columns were copied to columns of their own rows.
 *
 * `view` refers to `owned` for the copied columns and to the input view for every other column.
 */
struct compacted_result_view {
  /// The copies of the sliced STRING columns.
  std::vector<std::unique_ptr<cudf::column>> owned;

  /// The input view with each sliced STRING column replaced by its copy.
  cudf::table_view view;
};

/**
 * @brief Copies every STRING column of @p view that is a slice of a larger column into a column
 * of the slice's rows only, so that a host copy of @p view holds only the slice's characters.
 *
 * For a sliced STRING column, `cudf::to_arrow_host` copies the characters from the start of the
 * underlying column, not from the slice's first row. The host copy then holds at least the
 * characters [0, last offset of the slice), which is all that Arrow's import exposes. The cuDF
 * 26.10.02 source copies `chars_size`, the last offset of the unsliced offsets child, so the
 * allocation can be the whole column's characters. Either way, slice i of k equal slices copies
 * the characters of the slices before it as well, which is quadratic in k. The copy here
 * (`cudf::column` from the view, which cuts the offsets, characters and null mask to the slice) has
 * the same values, the same NULLs, the same null-mask presence and the same offset type. Its Arrow
 * schema and values are therefore the same as the slice's.
 *
 * A column counts as sliced if its offset is not zero or its offsets child has more entries than
 * its rows plus one. Columns of other types and unsliced STRING columns are not copied.
 *
 * @param[in] view The rows to copy to the host.
 * @param[in] stream The stream of the copies.
 * @param[in] mr The memory resource of the copies.
 * @return The view to copy to the host and the columns it refers to.
 */
[[nodiscard]] compacted_result_view compact_sliced_strings(cudf::table_view view,
                                                           cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr);

/**
 * @brief The slices' worth of bytes (in units of `slice_bytes`) that @ref send_result_views sends
 * on the calling thread before it uses the pipelined sender.
 *
 * # Host memory
 *
 * Let S be `slice_bytes`. The pipeline holds at most one extra serialized slice of at most
 * @ref pipeline_max_message_slices * S bytes, plus its message in the transport, so at most 4 S
 * more than sending on the calling thread. It starts only after 8 S bytes were sent, which the
 * node manager then holds. The node manager no longer combines the result into a second copy at
 * the end, which saves at least those 8 S, twice the extra. The pipeline's extra is held while the
 * result streams, the saving applies at its end. The combined peak is therefore not above the
 * old one as long as the old streaming peak was within the result's size of the old final peak.
 * This is the condition to confirm by measurement under backpressure.
 */
inline constexpr std::int64_t pipeline_start_slices = 8;

/**
 * @brief The largest slice (in units of `slice_bytes`) that the pipelined sender of
 * @ref send_result_views takes. A larger slice is sent on the calling thread, after the sender
 * has sent everything handed to it.
 */
inline constexpr std::int64_t pipeline_max_message_slices = 2;

/**
 * @brief UC08 E2: sends the result views as slices (gqe/rpc/result_stream.hpp), in order: each
 * view's rows in ranges of about @p slice_bytes device bytes, each range copied to the host
 * (`cudf::slice`, @ref compact_sliced_strings, `cudf_table_to_arrow`) and serialized only when it
 * is sent. A serialized slice over @p max_message_bytes is halved. Views without rows send
 * nothing, unless every view is empty: then one slice without rows carries the schema.
 *
 * The slices are sent through an `rpc::result_slice_pipeline` (see @ref pipeline_start_slices).
 * Once it uses its sender, the host copy and serialization of range i+1 overlap the send of
 * slice i, and the host holds one range's copy and at most two serialized slices. @p send_slice
 * then runs on the sender's thread, one slice at a time and in order. The device-to-host copies
 * stay on the calling thread.
 *
 * @param[in] views The result views of the root tasks, all of one schema. Must not be empty.
 * @param[in] slice_bytes The target device bytes of one slice (`rpc::task_result_slice_bytes()`).
 * @param[in] max_message_bytes The largest serialized slice (`rpc::max_result_message_bytes`).
 * @param[in] stream The stream of the device-to-host copies.
 * @param[in] mr The memory resource of the copies.
 * @param[in] send_slice Takes one serialized slice.
 * @return The number of slices sent.
 */
std::int64_t send_result_views(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               std::int64_t max_message_bytes,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr,
                               service::result_sink const& send_slice);

}  // namespace gqe::task_manager
