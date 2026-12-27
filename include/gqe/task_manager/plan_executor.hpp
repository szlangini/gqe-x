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
#include <gqe/rpc/result_stream.hpp>
#include <gqe/storage/column_cache_index.hpp>
#include <gqe/storage/descriptor.hpp>
#include <gqe/task_manager/remote_table_cache.hpp>
#include <gqe/task_manager/service.hpp>

#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <arrow/type_fwd.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gqe {
class task_manager_context;
}

namespace gqe::task_manager {

/**
 * @brief CP7: the task manager's cursor over a result region (result path v3).
 *
 * The region is the range of the node's shared-memory segment that the node manager granted the
 * execution, as mapped in this process (the task manager registered the whole mapping with CUDA
 * when it attached, so copies into it are DMA as into pinned memory). Slices are placed one after
 * another, each at a 64-byte boundary. The first slice that does not fit closes the writer, so
 * every later slice of the result takes the gRPC path too (the shared slices of a result precede
 * its IPC slices).
 */
class result_region_writer {
 public:
  /// Each slice starts on a 64-byte boundary, Arrow's preferred alignment.
  static constexpr std::int64_t slice_alignment = 64;

  /**
   * @param base The region's first byte in this process. Must be 64-byte aligned.
   * @param bytes The region's bytes.
   * @throws std::invalid_argument if @p base is null or misaligned, or @p bytes is not positive.
   */
  result_region_writer(std::byte* base, std::int64_t bytes);

  /**
   * @brief Reserve @p bytes bytes after every earlier slice.
   *
   * @return The offset of the reserved bytes from the region's first byte, or `std::nullopt` if
   * they do not fit or the writer is closed; a slice that does not fit closes the writer.
   */
  [[nodiscard]] std::optional<std::int64_t> reserve(std::int64_t bytes) noexcept;

  /** @brief Close the writer: every later reservation fails. */
  void close() noexcept { _is_open = false; }

  [[nodiscard]] bool is_open() const noexcept { return _is_open; }
  [[nodiscard]] std::byte* base() const noexcept { return _base; }
  [[nodiscard]] std::int64_t bytes() const noexcept { return _bytes; }
  [[nodiscard]] std::int64_t used() const noexcept { return _used; }

 private:
  std::byte* _base;
  std::int64_t _bytes;
  std::int64_t _used = 0;
  bool _is_open      = true;
};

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
   * @param[in] results     Takes the result slices of a SELECT query, in order (UC08 E2,
   *            @ref send_result_views); a write plan sends none. CP7: if the request carried a
   *            result region, it is resolved in this process's mapping of the segment (a region
   *            outside the mapping fails the execution), and the slices go through it where they
   *            can (result path v3).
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
    service::result_transport const& results,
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

  /**
   * @brief Forget tables that the node manager dropped (see remote_table_cache::evict).
   *
   * @param[in] table_names The names of the dropped tables.
   */
  void evict_tables(std::vector<std::string> const& table_names);

 private:
  /**
   * @brief CP7: the request's result region in this process's mapping of the segment, or none.
   *
   * @throws std::runtime_error if the region does not lie in the mapping.
   */
  [[nodiscard]] std::optional<result_region_writer> resolve_result_region(
    service::result_transport const& results);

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
 * its rows plus one. CP7: LIST and STRUCT columns with a non-zero offset are copied as well, since
 * their host copy would otherwise encode offsets past the encoded child (see the definition).
 * Columns of other types, unsliced STRING columns and nested columns at offset zero are not
 * copied.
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
 * @brief CP7: a slice in a result region, as @ref pinned_result_slice::finish_shared describes it.
 * Offsets are relative to the region's first byte.
 */
struct shared_result_slice_layout {
  std::int64_t offset = 0;  ///< The slice's first byte.
  std::int64_t bytes  = 0;  ///< The slice's extent, padding included.
  std::int64_t rows   = 0;
  std::shared_ptr<arrow::Schema> schema;
  std::vector<rpc::flat_column_layout> columns;
  std::int64_t payload_bytes = 0;  ///< The bytes copied from the device.
};

/**
 * @brief H2 item 4: where the characters of a STRING column's rows lie in its (unsliced)
 * characters: `[first, last)`, as `cudf::strings::detail::get_first_and_last_offset` gives them
 * (`first` is 0 for a column at offset 0).
 */
struct string_bounds {
  std::int64_t first = 0;
  std::int64_t last  = 0;
};

/**
 * @brief H2 item 4: the byte offset of entry `child_offset + row` of a STRING column's offsets
 * child, whose entries are `width` bytes wide (4 or 8), from the child's `head()`.
 *
 * `row` is the row in the parent's (unsliced) rows: the parent's `offset()` plus the row in the
 * view. The batched path stages sliced columns where they lie, so `row` reaches 2^31 / `width`
 * (row 268435456 with INT64 offsets, 536870912 with INT32 offsets) well before `cudf::size_type`
 * runs out. Computed in 64 bits throughout.
 */
[[nodiscard]] constexpr std::int64_t offsets_entry_byte(std::int64_t child_offset,
                                                        std::int64_t row,
                                                        std::int64_t width) noexcept
{
  return (child_offset + row) * width;
}

/**
 * @brief P-RESULT v2: the host copy of one result slice, staged in pinned memory.
 *
 * `cudf::to_arrow_host` copies each buffer into fresh pageable host memory, which the driver
 * stages through its own pinned bounce buffer (a few GB/s, and new pages faulted in for every
 * slice), and it synchronizes the stream once per nullable column. This class copies the same
 * buffers (`cudf::slice` rows, @ref compact_sliced_strings, the same null masks, `bools_to_mask`
 * for BOOL8) with asynchronous copies into one allocation from cuDF's pinned pool
 * (`cudf::get_pinned_memory_resource`, no new pool) and records one event after them. The
 * constructor only enqueues: it waits on the host only for the character counts of STRING columns
 * (`chars_size`, as `to_arrow_host` does) and for `bools_to_mask`'s count. @ref finish waits for
 * this slice's copies only, so the copies of a slice staged after it keep running while the caller
 * encodes this one (@ref send_result_views double-buffers that way).
 *
 * # Same bytes
 *
 * The batch of @ref finish has the schema of `cudf::to_arrow_schema` (as `cudf_table_to_arrow`)
 * and, per column, the buffers that Arrow's C-data import of `cudf::to_arrow_host`'s array
 * exposes, with the same contents and sizes: a validity buffer of `ceil(rows / 8)` bytes only if
 * the column has NULLs, `rows * width` data bytes (BOOL8: `ceil(rows / 8)` bytes of its bit-packed
 * values), and for STRING `rows + 1` offsets of the offsets child's width and the characters up to
 * the last offset; null counts as cuDF reports them; offset 0. Its Arrow IPC encoding is therefore
 * byte-identical to the old host copy's.
 *
 * # Supported columns
 *
 * Flat columns of a type that `cudf::to_arrow_schema` maps: signed and unsigned integers, FLOAT32,
 * FLOAT64, BOOL8, DECIMAL32/64/128, the five timestamps, the durations in seconds, milliseconds,
 * microseconds and nanoseconds, and STRING with INT32 or INT64 offsets. A view with any other
 * column (LIST, STRUCT, DICTIONARY32, EMPTY, DURATION_DAYS), without rows or without columns is
 * not supported (@ref supports); the caller copies it the old way.
 *
 * # Lifetime
 *
 * The batch's buffers share ownership of the pinned allocation, so the batch may outlive this
 * object. The destructor waits for the copies before it frees anything, also when @ref finish was
 * never called (a failure). The pinned allocation goes back to the pool, stream-ordered on the
 * copy stream, when the last buffer is released; destroy the batch on the calling thread (the
 * stream may be the per-thread default stream).
 */
class pinned_result_slice {
 public:
  /**
   * @brief Whether @p view can be staged: it has rows and columns, and every column is flat
   * (fixed width or STRING).
   */
  [[nodiscard]] static bool supports(cudf::table_view const& view);

  /**
   * @brief Enqueues the copies of @p view into pinned host memory.
   *
   * @pre `supports(view)`.
   * @param[in] view The rows to copy (e.g. a `cudf::slice` of a result view).
   * @param[in] column_names The Arrow field names, one per column.
   * @param[in] stream The stream of the copies and of the device temporaries.
   * @param[in] mr The memory resource of the device temporaries (compacted strings, masks).
   */
  pinned_result_slice(cudf::table_view view,
                      std::span<std::string const> column_names,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr);

  /**
   * @brief Enqueues the copies of @p view into a result region or pinned host memory.
   *
   * CP7: with a @p region, the slice is placed in the region if it fits (@ref is_staged); if it
   * does not fit, nothing is copied (`is_staged()` is false) and the region's writer is closed.
   * Without one, as the constructor above.
   *
   * @param[in] region The result region to copy into, or null for cuDF's pinned pool.
   * @param[in] evidence_slice The slice id for the `gqe_result_copy` evidence range around the
   *            copies; empty for no range.
   */
  pinned_result_slice(cudf::table_view view,
                      std::span<std::string const> column_names,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr,
                      result_region_writer* region,
                      std::string_view evidence_slice);

  /**
   * @brief H2 item 4: as the constructor above, with the character bounds of every STRING column
   * known to the caller (who read them back for many slices at once).
   *
   * A sliced STRING column is then not copied on the device first (@ref compact_sliced_strings):
   * its `rows + 1` offsets and its characters `[first, last)` are copied to the host as they lie,
   * and @ref finish (@ref finish_shared) subtracts `first` from the host copy of the offsets once
   * the copies completed, as the device copy did. No offset is read back and no device copy is
   * made, so the constructor waits on the host only for `bools_to_mask`'s count. The bytes, the
   * copies' total and the evidence range are those of the constructor above.
   *
   * @param[in] known_bounds Empty (as the constructor above), or one entry per column of @p view:
   *            for a STRING column the bounds of its rows' characters, ignored for other columns.
   */
  pinned_result_slice(cudf::table_view view,
                      std::span<std::string const> column_names,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr,
                      result_region_writer* region,
                      std::string_view evidence_slice,
                      std::span<string_bounds const> known_bounds);

  ~pinned_result_slice() = default;

  pinned_result_slice(pinned_result_slice const&)            = delete;
  pinned_result_slice& operator=(pinned_result_slice const&) = delete;
  pinned_result_slice(pinned_result_slice&&)                 = delete;
  pinned_result_slice& operator=(pinned_result_slice&&)      = delete;

  /**
   * @brief Waits for this slice's copies and returns its rows as an Arrow batch over the pinned
   * buffer. Releases the device temporaries. Call at most once.
   */
  [[nodiscard]] std::shared_ptr<arrow::RecordBatch> finish();

  /** @brief Whether the copies were enqueued (always, unless a region was given and was full). */
  [[nodiscard]] bool is_staged() const noexcept { return _copied.event != nullptr; }

  /** @brief Whether the slice was staged in a result region. */
  [[nodiscard]] bool is_in_region() const noexcept { return _region_offset >= 0; }

  /**
   * @brief CP7: waits for this slice's copies into the region, releases the device temporaries,
   * and describes where the slice lies. Call at most once, instead of @ref finish.
   *
   * @pre @ref is_in_region.
   */
  [[nodiscard]] shared_result_slice_layout finish_shared();

 private:
  /// Where one column's buffers lie in the allocation (byte offsets; -1: no buffer).
  using column_layout = rpc::flat_column_layout;

  /// Waits for the copies, rebases the offsets in @ref _rebases, and releases the device
  /// temporaries.
  void wait_for_copies();

  /// H2 item 4: host-copied offsets of a STRING column that start at its first character.
  struct offsets_rebase {
    std::int64_t offset = 0;  ///< The offsets' byte offset in the host copy.
    std::int64_t count  = 0;  ///< `rows + 1`.
    std::int32_t width  = 4;  ///< 4 (INT32) or 8 (INT64).
    std::int64_t first  = 0;  ///< Subtracted from each.
  };

  std::int64_t _rows = 0;
  std::shared_ptr<arrow::Schema> _schema;
  std::vector<column_layout> _columns;
  compacted_result_view _compacted;              ///< Device copies of sliced STRING columns.
  std::vector<rmm::device_buffer> _temporaries;  ///< Device masks (sliced null masks, BOOL8 bits).
  std::shared_ptr<rmm::device_buffer> _pinned;   ///< Host-accessible (cuDF pinned pool).
  std::uint8_t* _host = nullptr;         ///< The copies' first byte (pinned memory or the region).
  std::vector<offsets_rebase> _rebases;  ///< H2 item 4: applied once the copies completed.
  std::int64_t _region_offset = -1;  ///< CP7: the slice's offset in the region; -1: not there.
  std::int64_t _total         = 0;   ///< The slice's extent, padding included.
  std::int64_t _payload       = 0;   ///< The bytes copied from the device.
  bool _finished              = false;

  /// The event recorded after this slice's copies. Its destructor waits for the event, then
  /// destroys it.
  struct copy_event {
    cudaEvent_t event = nullptr;
    copy_event()      = default;
    ~copy_event();
    copy_event(copy_event const&)            = delete;
    copy_event& operator=(copy_event const&) = delete;
  };
  /// Declared last, so destroyed first: no buffer above is freed before the copies are done, also
  /// when the constructor throws.
  copy_event _copied;
};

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
 * @brief The largest range (device bytes) that @ref send_result_views stages ahead while it still
 * holds the previous one: twice the default slice size. A larger range is staged only when it is
 * sent.
 */
inline constexpr std::int64_t prefetch_max_bytes = std::int64_t{128} << 20;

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
 * P-RESULT v2: a range of flat columns (@ref pinned_result_slice::supports) is copied into pinned
 * memory with asynchronous copies instead of `cudf::to_arrow_host`, with the same bytes. The
 * ranges are known in advance, so the copies of range i+1 are enqueued before range i is waited
 * for: they run while range i is encoded and handed over (double buffering; at most two staged
 * ranges, i.e. two ranges' pinned host copies and device temporaries). A halved range's halves
 * are copied on their own. Other ranges (LIST, STRUCT, ...) and an empty result use the old host
 * copy.
 *
 * H2 item 4 (@p batch_readbacks, `GQE_BATCH_RESULT_READBACKS`): each view is sliced once into all
 * its planned ranges, the string offsets at their boundaries are read back with one batched copy
 * and one synchronization per view (one more for a view of several ranges), and the planned
 * ranges are staged with those bounds (@ref pinned_result_slice, no device copy of sliced
 * strings). The slices are the same bytes. A halved range's halves are sliced and staged as
 * before.
 *
 * @param[in] views The result views of the root tasks, all of one schema. Must not be empty.
 * @param[in] slice_bytes The target device bytes of one slice (`rpc::task_result_slice_bytes()`).
 * @param[in] max_message_bytes The largest serialized slice (`rpc::max_result_message_bytes`).
 * @param[in] stream The stream of the device-to-host copies.
 * @param[in] mr The memory resource of the copies.
 * @param[in] send_slice Takes one serialized slice.
 * @param[in] batch_readbacks H2 item 4 (see above); false: each range reads back on its own.
 * @return The number of slices sent.
 */
std::int64_t send_result_views(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               std::int64_t max_message_bytes,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr,
                               service::result_sink const& send_slice,
                               bool batch_readbacks = true);

/**
 * @brief CP7 result path v3: sends the result views as @ref send_result_views does, but through
 * a result region where it can.
 *
 * The views are cut into the same planned ranges. In order, each range of flat columns is copied
 * from the device into the region (@ref pinned_result_slice with a region, double-buffered as in
 * v2: the copies of range i+1 are enqueued before range i is waited for), and once its copies
 * completed its descriptor goes to `transport.send_shared`. The first range that is not flat or
 * does not fit closes the region, and that range and every later row go through
 * `transport.send_ipc` exactly as in @ref send_result_views (the same pinned staging, halving and
 * pipeline). An empty result is one schema-only IPC slice, as there.
 *
 * Evidence (`GQE_EVIDENCE=1`, with a non-empty @p evidence_query), see
 * experiment/design/PERF-CP7-RESULTPATH.md section 1.7: the range
 * `gqe_result_copy:<slice>:dir=d2h:bytes=<payload>:dst=<shm|pinned>` around each staged range's
 * copies, `gqe_result_copy:<slice>:dir=d2h:bytes=0:dst=cudf` around a cuDF host copy, the mark
 * `gqe_evidence:result_slice:<query>:<slice>:<shm|grpc>:<rows>:<bytes>` per slice sent (a halved
 * range's halves as `<slice>.<k>`), and `gqe_evidence:result_end:<query>:<slices>:<shm_slices>:
 * <rows>` at the end.
 *
 * @param[in] region The result region, open.
 * @param[in] transport Takes the slices; `send_shared` must be set.
 * @param[in] evidence_query The query id for the evidence marks; empty for none.
 * @param[in] batch_readbacks H2 item 4, as in the overload above (also for the ranges that take
 *            the gRPC path); the slices, ranges and marks are the same either way.
 * @return The number of slices sent, of both kinds.
 */
std::int64_t send_result_views(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               std::int64_t max_message_bytes,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr,
                               result_region_writer& region,
                               service::result_transport const& transport,
                               std::string_view evidence_query = {},
                               bool batch_readbacks            = true);

}  // namespace gqe::task_manager
