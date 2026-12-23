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

#include <gqe/storage/column_cache_index.hpp>
#include <gqe/storage/device_cache_identity.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/uuid.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/types.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace gqe {
struct optimization_parameters;
}  // namespace gqe

namespace gqe::storage {

/**
 * @brief Device data of one cache entry: the buffers of one built read column.
 *
 * Fixed-width columns hold their values in `data`. String columns hold their characters in
 * `data` and their offsets in `offsets`. Every buffer is owned by the cache, was allocated on the
 * cache stream, and is released on it.
 */
class device_column_payload final : public detail::column_cache_payload {
 public:
  device_column_payload() = default;
  ~device_column_payload() override;

  device_column_payload(device_column_payload const&)            = delete;
  device_column_payload& operator=(device_column_payload const&) = delete;
  device_column_payload(device_column_payload&&)                 = delete;
  device_column_payload& operator=(device_column_payload&&)      = delete;

  /** @brief The bytes of all buffers, each rounded up to the arena's 256-byte granularity. */
  [[nodiscard]] std::uint64_t bytes() const noexcept;

  /** @brief The bytes of the buffers per payload part, as the evidence copy sites declare them. */
  [[nodiscard]] utility::evidence_payload parts() const noexcept;

  cudf::data_type type{cudf::type_id::EMPTY};  ///< The column's type.

  cudf::size_type size = 0;  ///< The column's rows.

  cudf::size_type null_count = 0;  ///< The column's nulls.

  rmm::device_buffer data;  ///< Fixed-width values, or the characters of a string column.

  rmm::device_buffer null_mask;  ///< The null mask, empty for a column without one.

  cudf::data_type offsets_type{cudf::type_id::EMPTY};  ///< Offset type of a string column.

  cudf::size_type offsets_size = 0;  ///< Offset count of a string column.

  rmm::device_buffer offsets;  ///< The offsets of a string column.

  cudaEvent_t ready = nullptr;  ///< Recorded on the cache stream after the fill's copies.
};

/**
 * @brief Request-scoped cache of device copies of in-memory read columns.
 *
 * # Purpose
 *
 * In-memory reads upload their projected columns from host memory in every execution. A client
 * query that reads the same base-table columns several times in one plan therefore moves the
 * same bytes over PCIe again and again. The cache keeps a device copy of each such column for the
 * duration of the client request, so later reads copy it device to device instead.
 *
 * # Memory requirement
 *
 * The requirement is: no cache byte lives in the query pool; the arena only takes device memory
 * that is free beyond a reserve; and a query that passes without the cache must not run out of
 * memory because of it. Unchanged physical peak device memory is not a goal: a fill adds its
 * entry's bytes to the device's use, outside the query pool, up to the budget.
 *
 * - Cache buffers come from a separate arena, a CUDA stream ordered memory pool
 *   (`cudaMallocAsync`) outside the query pool. A fill takes arena memory only while
 *   `cudaMemGetInfo` reports at least the fill, in 2 MiB pages, plus
 *   `device_column_cache_min_free_bytes` (2 GiB by default) free. Otherwise the fill is skipped
 *   and the read keeps the host path's result.
 * - A read that misses or fills issues the same query-pool allocations as without the cache, in
 *   the same order: the fill's copy goes to the arena.
 * - A hit allocates from the query pool exactly the read's output buffers, of the sizes the host
 *   path's outputs have, and skips the host path's transient allocations. The query pool's live
 *   bytes therefore never exceed those without the cache.
 * - The query pool's capacity is fixed (task managers preallocate it), so no cache byte takes
 *   memory a query allocation could have used, and no eviction is needed to let a query
 *   allocation succeed. Allocations outside the pools (CUDA driver, kernels' local memory,
 *   libraries) keep at least the reserve.
 * - At the end of every request, also an aborted one (`end_scope`), the arena returns its memory
 *   to the device.
 *
 * With several ranks per device (MPG mode) free memory is shared, so the task manager disables
 * the cache (see `task_manager_context`).
 *
 * # Design
 *
 * - **Scope.** Entries live within one request. The node manager sends one scope id with every
 *   execution of a client query and marks its last execution as final. A recursive request (one
 *   with a recursive CTE) bypasses the cache: none of its executions carries a scope (see
 *   Evidence). `begin_execution` drops
 *   every entry when the scope changes, `end_execution` drops every entry after the final
 *   execution, and `end_scope` drops them when the request ended without its final execution
 *   (the node manager's scope guard, also on errors). No entry is ever shared across client
 *   queries.
 * - **Granularity and key.** An entry is one projected column of one read-task work range,
 *   keyed by the table's id and storage revision, the row groups read, the column, its type and
 *   its null count (see `detail::column_cache_key`). Only base-table columns are cached, never
 *   operator results, so a hit can only stand in for a transfer.
 * - **Coverage.** A column is keyed only if every row group of its read is read whole, i.e. has one
 *   consolidated partition [0, size()), and is stored contiguously (uncompressed). Zone-map pruning
 *   that drops part of a row group makes the column uncacheable. Pruning that drops whole row
 *   groups leaves them out of the key, which then names exactly the rows read.
 * - **Fill on repeat.** The first read of a key in the request only counts it, and the second
 *   read fills it (`detail::column_cache_limits::fill_on_read`). A column read once per request
 *   thus costs no device memory and no copy. Where the plan proves the repeat, the first read
 *   fills: a column that several read nodes of one plan project. (`is_repeating_plan`, fill on
 *   the first read in a plan the node manager runs repeatedly, is kept in the interface, but the
 *   node manager no longer sets it: recursive requests bypass the cache.)
 * - **Hit.** A hit allocates a fresh column of the cached geometry from the query's memory
 *   resource and copies every buffer with one `cudaMemcpyAsync` device to device. Consumers
 *   receive a column they own alone, exactly as from the host path.
 * - **Fill.** A fill builds the column from the host table as without the cache. The cache then
 *   copies it, device to device on the cache stream, into arena buffers of its own.
 * - **Budget.** Entries and fill reservations never exceed `device_column_cache_bytes` (24 GiB
 *   by default), and one entry never exceeds `device_column_cache_max_entry_bytes` (8 GiB). Both
 *   count every buffer rounded up to the arena's 256-byte allocation granularity; evidence marks
 *   carry exact bytes instead. The earlier cap of half the query pool is gone: it bounded the
 *   cache's share of the pool, and the cache no longer lives in the pool. The arena's physical
 *   footprint, in 2 MiB pages, is bounded separately by the reserve check.
 *
 * # Stream ordering
 *
 * - A fill waits on the query stream, copies on the cache stream and records the entry's
 *   `ready` event. The query stream then waits for the copy, so the source column is not freed
 *   while the cache still reads it.
 * - A hit makes the query stream wait on `ready`, copies on the query stream, and makes the cache
 *   stream wait for that copy.
 * - Evicted buffers are freed on the cache stream, which is therefore ordered after every copy
 *   that read them. At the end of a request the cache stream is synchronized and the arena
 *   trimmed, so its memory returns to the device.
 *
 * # Evidence
 *
 * With `GQE_EVIDENCE=1`, the read path emits the marks below and declares the hit and fill copies
 * as `copy dir=d2d` sites (see `output_table_builder::build`). Every mark is one NVTX mark whose
 * fields are joined by `:`, in exactly this order:
 *
 * - `gqe_evidence:cache_scope:<scope>:<execution>`. `<scope>` is the client request's scope id,
 *   a hyphenated UUID that the node manager generates per request (not a query id). `<execution>`
 *   is the query id of this `ExecutePlan`, as in its `gqe_evidence:query:<execution>` and
 *   `gqe_evidence:query_end:<execution>:...` marks. Emitted once per execution, before its first
 *   `cache_hit` or `cache_fill` mark (`mark_execution`), and only if it has one.
 * - `cache_hit` and `cache_fill`, with the fields
 *   @code
 *   gqe_evidence:cache_hit:<task>:<entry>:<position>:t=<table>:r=<revision>:c=<column>:
 *     g=<digest>:bytes=<bytes>
 *   gqe_evidence:cache_fill:<task>:<entry>:<position>:t=<table>:r=<revision>:c=<column>:
 *     g=<digest>:bytes=<bytes>:src=<source>
 *   @endcode
 * - `gqe_evidence:cache_evict:<entry>:<reason>`, `<reason>` one of `budget`, `invalidate`,
 *   `scope_end`, `bypass`. Emitted only in an execution that already has its `cache_scope` mark;
 *   entries removed in other executions go silently.
 *
 * Each is one mark, without line break or spaces. `<task>` is the read task's evidence label
 * (`evidence_current_task_label`). `<entry>` is the process-unique decimal entry id: a hit names
 * the entry of an earlier fill, possibly of an earlier execution of the same scope. `<position>` is
 * the decimal output position of the column in the read, `<table>` the table's catalog UUID,
 * `<revision>` its decimal storage revision, `<column>` the decimal column index in the table,
 * `<digest>` 16 lowercase hex digits naming the row groups read. `<bytes>` is the exact number of
 * bytes the copy moves, the sum of the column's data (values or characters), offsets and null mask
 * buffers: the payload of the matching `copy dir=d2d` site, not the budget's rounded bytes.
 * `<source>` is `copy` or `concatenate`: how the read uploaded the filled column from the host
 * table. `copy` is the read's batched host-to-device copy site; `concatenate` is the concatenation
 * of contiguous row groups by the column builder, which reads pinned host memory directly and has
 * no separate host-to-device copy site. `cache_hit` has no source field.
 *
 * Every execution brackets its own marks: the task manager emits `query:<execution>` first and
 * `query_end:<execution>:...` last for each `ExecutePlan`, and an execution's cache marks lie
 * between them. A task manager runs one `ExecutePlan` at a time. An execution without a fill or
 * hit, in particular every execution with the cache off, emits no cache mark at all. Cache
 * decisions never depend on the evidence setting.
 *
 * Recursive requests: cache bypassed, no marks. The node manager decides once per client
 * request, before its first execution, whether the request is recursive: it has a recursive CTE,
 * so it runs recursive-step executions (static term, iterations, appends) before its final plan.
 * Then no execution of the request, neither a recursive step nor the final plan, carries the
 * request's scope. The task managers run them with the cache inactive: no fill, no hit, no plan
 * hint, and no `cache_scope`, `cache_hit`, `cache_fill` or `cache_evict` mark in any of them. Its
 * results are those of the cache off. Non-recursive requests are unaffected.
 *
 * # Thread Safety
 *
 * Every member function is thread-safe. See `detail::column_cache_index` for the locking rules.
 */
class device_column_cache {
 public:
  /** @brief Create an empty, inactive cache. The arena is created on the first fill. */
  device_column_cache();

  /** @brief Release every entry, then the cache stream. */
  ~device_column_cache();

  device_column_cache(device_column_cache const&)            = delete;
  device_column_cache& operator=(device_column_cache const&) = delete;
  device_column_cache(device_column_cache&&)                 = delete;
  device_column_cache& operator=(device_column_cache&&)      = delete;

  /**
   * @brief Start one execution.
   *
   * @param[in] scope The request's scope, or empty for an execution outside a client query.
   * @param[in] params The execution's parameters, which enable the cache and bound it.
   * @param[in] is_repeating_plan Whether the node manager runs this plan repeatedly within the
   * request (a recursive CTE's recursive term), so that its reads fill on their first read.
   * @param[in] execution The execution's query id (the `ExecutePlan` query id, which the
   * execution's `query` and `query_end` evidence marks carry), for its `cache_scope` mark. Empty
   * emits the nil UUID.
   */
  void begin_execution(std::optional<utility::uuid> scope,
                       optimization_parameters const& params,
                       bool is_repeating_plan                 = false,
                       std::optional<utility::uuid> execution = std::nullopt);

  /**
   * @brief End one execution, successful or not.
   *
   * @param[in] is_final Whether it was its request's final execution.
   */
  void end_execution(bool is_final) noexcept;

  /**
   * @brief End a request that did not end with a final execution, e.g. after an error.
   *
   * Drops every entry of `scope` if it is the current scope, and returns the arena's memory.
   */
  void end_scope(utility::uuid const& scope) noexcept;

  /** @brief Drop every entry of a table whose descriptor changed. */
  void invalidate_table(utility::uuid const& table_id) noexcept;

  /** @brief Drop every entry. */
  void clear() noexcept;

  /** @brief Whether reads of the current execution may use the cache. */
  [[nodiscard]] bool is_active() const noexcept;

  /** @brief The host-side index. */
  [[nodiscard]] detail::column_cache_index& index() noexcept { return _index; }

  /** @brief The stream that owns every entry's buffers. */
  [[nodiscard]] cuda::stream_ref stream() const noexcept
  {
    return cuda::stream_ref{_stream.value()};
  }

  /**
   * @brief Allocate an entry's buffers from the arena on the cache stream.
   *
   * Succeeds only if the device keeps the reserve free after the allocation. Never touches the
   * query pool.
   *
   * @param[in,out] payload Receives the buffers, uninitialized.
   * @param[in] data_bytes, mask_bytes, offsets_bytes The buffer sizes.
   * @return Whether the buffers were allocated. On failure `payload` holds no buffer.
   */
  [[nodiscard]] bool allocate_entry(device_column_payload& payload,
                                    std::size_t data_bytes,
                                    std::size_t mask_bytes,
                                    std::size_t offsets_bytes) noexcept;

  /**
   * @brief Opt-in evidence: emit this execution's `cache_scope` mark if it has none yet.
   *
   * Called before every `cache_hit` and `cache_fill` mark.
   */
  void mark_execution() noexcept;

  /**
   * @brief Release removed entries outside every lock.
   *
   * Emits their `cache_evict` marks if this execution has its `cache_scope` mark.
   *
   * @param[in] evictions The removed entries.
   */
  void release(detail::column_cache_evictions evictions) noexcept;

  /** @brief The index's counters. */
  [[nodiscard]] detail::column_cache_statistics statistics() const;

  /** @brief The device bytes the arena holds, including freed but not yet trimmed memory. */
  [[nodiscard]] std::uint64_t arena_reserved_bytes() const noexcept;

  /**
   * @brief The most device bytes the arena held since the current request began, or since the
   * last call, which resets it.
   *
   * The high-water mark is also reset at every request boundary: when an execution of another
   * request (or of none) begins, and when `end_scope` ends a request, so that no request reports
   * an earlier request's arena peak, also after an aborted one.
   */
  [[nodiscard]] std::uint64_t take_arena_peak_bytes() noexcept;

 private:
  /** @brief Return the arena's freed memory to the device, after the cache stream's frees. */
  void trim_arena() noexcept;

  /** @brief Reset the arena's high-water mark to its current reservation. */
  void reset_arena_peak() noexcept;

  rmm::cuda_stream _stream;
  detail::column_cache_index _index;

  mutable std::mutex _arena_mutex;  ///< Serializes the reserve check with the allocation.
  std::optional<rmm::mr::cuda_async_memory_resource> _arena;  ///< Created on the first fill.
  bool _is_arena_unavailable = false;  ///< Creating the arena failed; the cache never fills.
  std::atomic<std::uint64_t> _min_free_bytes{0};  ///< The current execution's reserve.

  std::mutex _mark_mutex;  ///< Orders the lazy `cache_scope` mark before every cache mark.
  std::atomic<bool> _is_marked{false};  ///< Whether this execution emitted `cache_scope`.
  std::string _scope_text;              ///< The current scope id, for the mark.
  std::string _execution_text;          ///< The current execution's query id, for the mark.

  std::optional<utility::uuid> _peak_scope;  ///< The request the arena peak belongs to.
};

namespace detail {

/** @brief The 16 bytes of a UUID, as the index keys tables. */
[[nodiscard]] column_cache_uuid to_column_cache_uuid(utility::uuid const& id) noexcept;

/** @brief Fresh output buffers of a hit, allocated before its entry is pinned. */
struct device_column_hit_buffers {
  rmm::device_buffer data;       ///< Receives the values or characters.
  rmm::device_buffer null_mask;  ///< Receives the null mask.
  rmm::device_buffer offsets;    ///< Receives the string offsets.
};

/**
 * @brief Allocate the output buffers of a hit on `payload`'s geometry.
 *
 * @param[in] payload The entry, read only for its sizes.
 * @param[in] stream The query stream. The buffers retain it.
 * @param[in] mr The query's memory resource.
 * @throws std::bad_alloc If an allocation fails. The caller then takes the host path.
 */
[[nodiscard]] device_column_hit_buffers allocate_hit_buffers(device_column_payload const& payload,
                                                             cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr);

/**
 * @brief Copy a pinned entry into a hit's buffers, device to device on `stream`.
 *
 * Makes `stream` wait on the entry's `ready` event, issues one `cudaMemcpyAsync` per nonempty
 * buffer, and assembles the column. The caller then orders the cache stream after `stream` and
 * unpins the entry.
 *
 * @param[in] payload The pinned entry.
 * @param[in] buffers The hit's buffers from `allocate_hit_buffers`.
 * @param[in] stream The query stream.
 * @return The column, owning `buffers`.
 */
[[nodiscard]] std::unique_ptr<cudf::column> copy_hit(device_column_payload const& payload,
                                                     device_column_hit_buffers&& buffers,
                                                     cuda::stream_ref stream);

/**
 * @brief Make `waiter` wait for the work enqueued on `producer` so far.
 *
 * @param[in] waiter The stream that waits.
 * @param[in] producer The stream waited for.
 */
void order_after(cuda::stream_ref waiter, cuda::stream_ref producer);

/**
 * @brief Whether a built read column has a shape the cache can copy buffer by buffer.
 *
 * Accepts fixed-width columns without children and string columns whose only child is a
 * non-nullable INT32 or INT64 offsets column without children.
 */
[[nodiscard]] bool is_cacheable_column(cudf::column const& column) noexcept;

/**
 * @brief Allocate an entry for a built column from the cache's arena, on the cache stream.
 *
 * Releases and reassembles `column` to read its exact buffer sizes. That changes no device data
 * and launches no device work. Never allocates from the query pool.
 *
 * @param[in,out] column The built column, reassembled before return.
 * @param[in,out] cache The cache.
 * @return The entry with uninitialized buffers, or null if the arena could not take it.
 */
[[nodiscard]] std::shared_ptr<device_column_payload> allocate_fill(
  std::unique_ptr<cudf::column>& column, device_column_cache& cache);

/**
 * @brief Copy a built column into its entry, device to device on the cache stream.
 *
 * The cache stream first waits on `stream`. After the copies, the entry's `ready` event is
 * recorded, and `stream` waits for it, so the source buffers outlive the copy.
 *
 * @param[in] column The built column, valid on `stream`.
 * @param[in,out] payload The entry from `allocate_fill`.
 * @param[in] stream The query stream.
 * @param[in] cache_stream The cache stream.
 */
void copy_fill(cudf::column const& column,
               device_column_payload& payload,
               cuda::stream_ref stream,
               cuda::stream_ref cache_stream);

}  // namespace detail

}  // namespace gqe::storage
