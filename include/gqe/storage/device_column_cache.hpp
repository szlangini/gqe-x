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
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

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

  /** @brief The bytes of all buffers. */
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
 * query that reads the same base-table columns several times, in one plan or in the separate
 * executions of a recursive CTE's iterations, therefore moves the same bytes over PCIe again and
 * again. The cache keeps a device copy of each such column for the duration of the client
 * request, so later reads copy it device to device instead.
 *
 * # Design
 *
 * - **Scope.** Entries live within one request. The node manager sends one scope id with every
 *   execution of a client query and marks its last execution as final. `begin_execution` drops
 *   every entry when the scope changes, and `end_execution` drops every entry after the final
 *   execution. No entry is ever shared across client queries.
 * - **Granularity and key.** An entry is one projected column of one read-task work range,
 *   keyed by the table's id and storage revision, the row groups read, the column, its type and
 *   its null count (see `detail::column_cache_key`). Only base-table columns are cached, never
 *   operator results, so a hit can only stand in for a transfer.
 * - **Hit.** A hit allocates a fresh column of the cached geometry from the query's memory
 *   resource and copies every buffer with one `cudaMemcpyAsync` device to device. Consumers
 *   receive a column they own alone, exactly as from the host path. Borrowed views were rejected
 *   because they would tie cache lifetime to QEP state lifetime and leave the hit without
 *   observable device work.
 * - **Coverage.** A column is keyed only if every row group of its read is read whole, i.e. has one
 *   consolidated partition [0, size()). Zone-map pruning that drops part of a row group makes the
 *   column uncacheable. Pruning that drops whole row groups leaves them out of the key, which
 *   then names exactly the rows read.
 * - **Fill on repeat.** The first read of a key in the request only counts it, and the second
 *   read fills it (`detail::column_cache_limits::fill_on_read`). A column read once per request
 *   thus costs no device memory and no copy. Counting at run time rather than from the plan sees
 *   the actual keys, which depend on pruning and work-range splitting, and spans the separate
 *   executions of materialized CTEs and recursive iterations. Its price is one more host read
 *   per repeated key.
 * - **Fill.** A fill builds the column from the host table as without the cache. The cache then
 *   copies it, device to device on the cache stream, into buffers of its own. Moving the built
 *   column into the cache was rejected for the same reasons as borrowed views.
 * - **Memory.** Cache buffers come from the query pool, because the pool is fixed and is all the
 *   device memory there is. The query resource is wrapped so that a failed query allocation
 *   first evicts cache entries and retries (see `yield_for_allocation`). A query allocation
 *   therefore fails only if it would fail with an empty cache. A hit whose own allocation fails
 *   evicts its entry and reads the host table instead.
 * - **Budget.** Entries and fill reservations never exceed `device_column_cache_bytes`, and one
 *   entry never exceeds `device_column_cache_max_entry_bytes`. A known pool size caps the budget
 *   at half the pool.
 *
 * # Stream ordering
 *
 * - A fill waits on the query stream, copies on the cache stream and records the entry's
 *   `ready` event. The query stream then waits for the copy, so the source column is not freed
 *   while the cache still reads it.
 * - A hit makes the query stream wait on `ready`, copies on the query stream, and makes the cache
 *   stream wait for that copy.
 * - Evicted buffers are freed on the cache stream, which is therefore ordered after every copy
 *   that read them. The pool hands their blocks to other streams with an event wait.
 *
 * # Evidence
 *
 * With `GQE_EVIDENCE=1`, the cache emits `gqe_evidence:cache_evict:<entry>:<reason>` for every
 * removed entry. The read path emits `cache_hit` and `cache_fill` marks and declares the copies as
 * `copy dir=d2d` sites (see `output_table_builder::build`). The plan executor emits
 * `cache_scope`. Cache decisions never depend on the evidence setting.
 *
 * # Thread Safety
 *
 * Every member function is thread-safe. See `detail::column_cache_index` for the locking rules.
 */
class device_column_cache {
 public:
  /**
   * @brief Create an empty, inactive cache.
   *
   * @param[in] upstream The query pool, without the yield wrapper. Cache buffers come from it.
   */
  explicit device_column_cache(cuda::mr::any_resource<cuda::mr::device_accessible> upstream);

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
   * @param[in] pool_bytes The size of the query pool, if known.
   */
  void begin_execution(std::optional<utility::uuid> scope,
                       optimization_parameters const& params,
                       std::optional<std::size_t> pool_bytes);

  /**
   * @brief End one execution, successful or not.
   *
   * @param[in] is_final Whether it was its request's final execution.
   */
  void end_execution(bool is_final) noexcept;

  /** @brief Drop every entry of a table whose descriptor changed. */
  void invalidate_table(utility::uuid const& table_id) noexcept;

  /** @brief Drop every entry. */
  void clear() noexcept;

  /** @brief Whether reads of the current execution may use the cache. */
  [[nodiscard]] bool is_active() const noexcept;

  /**
   * @brief Free one entry so that a failed query allocation can retry.
   *
   * @param[in] bytes The size of the failed allocation, for the log.
   * @return Whether an entry was freed, that is, whether the allocation should retry.
   */
  [[nodiscard]] bool yield_for_allocation(std::size_t bytes) noexcept;

  /**
   * @brief The `rmm::mr::failure_callback_t` of the query resource's yield wrapper.
   *
   * @param[in] bytes The size of the failed allocation.
   * @param[in] cache The `device_column_cache`.
   */
  [[nodiscard]] static bool on_allocation_failure(std::size_t bytes, void* cache) noexcept;

  /**
   * @brief Note that the calling thread starts holding pins or a fill window.
   *
   * A yield from a thread that holds them must not wait for pins and windows to end, because it
   * could wait for its own. Calls nest.
   */
  static void begin_thread_hold() noexcept;

  /** @brief Note that the calling thread ends one `begin_thread_hold`. */
  static void end_thread_hold() noexcept;

  /** @brief Whether the calling thread holds pins or a fill window. */
  [[nodiscard]] static bool thread_holds() noexcept;

  /** @brief The host-side index. */
  [[nodiscard]] detail::column_cache_index& index() noexcept { return _index; }

  /** @brief The stream that owns every entry's buffers. */
  [[nodiscard]] cuda::stream_ref stream() const noexcept
  {
    return cuda::stream_ref{_stream.value()};
  }

  /**
   * @brief The resource that entry buffers come from.
   *
   * Buffers keep a copy, which shares the pool, so an entry may outlive the cache object.
   */
  [[nodiscard]] cuda::mr::any_resource<cuda::mr::device_accessible> const& upstream() const noexcept
  {
    return _upstream;
  }

  /**
   * @brief Release removed entries outside every lock and emit their `cache_evict` marks.
   *
   * @param[in] evictions The removed entries.
   */
  void release(detail::column_cache_evictions evictions) noexcept;

  /** @brief The index's counters. */
  [[nodiscard]] detail::column_cache_statistics statistics() const;

 private:
  cuda::mr::any_resource<cuda::mr::device_accessible> _upstream;
  rmm::cuda_stream _stream;
  detail::column_cache_index _index;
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
 * @brief Allocate an entry for a built column, on the cache stream from the cache's upstream.
 *
 * Releases and reassembles `column` to read its exact buffer sizes. That changes no device data
 * and launches no device work. On a failed allocation it evicts unpinned entries and retries,
 * without waiting.
 *
 * @param[in,out] column The built column, reassembled before return.
 * @param[in,out] cache The cache.
 * @return The entry with uninitialized buffers, or null if the memory could not be found.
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
