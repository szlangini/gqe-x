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
 * CP7 result path v3 (experiment/design/PERF-CP7-RESULTPATH.md): the node manager's result regions.
 *
 * # Design
 *
 * A result region is a block of the node's shared-memory segment that the node manager allocates
 * for one execution on one task manager. The task manager copies its result slices from the device
 * straight into the region and sends a descriptor of each (gqe/rpc/result_stream.hpp). The node
 * manager builds the slices' batches over the region without a copy; their buffers share ownership
 * of the region, which returns to the segment when the last of them is released, normally when
 * DoGet's stream ends.
 *
 * Only the node manager allocates and frees regions. A task manager only writes into the range it
 * was given, and only while it executes the request.
 *
 * ## Fencing
 *
 * A region may return to the segment only once its task manager can no longer write into it:
 * either the task manager confirmed the request (its status message arrived, which it sends only
 * after every copy into the region completed), or its process was reaped. The node manager keeps
 * the region of an unconfirmed request in its task-manager group's quarantine
 * (`task_manager_group::quarantine`), which releases it only after the group's processes were
 * stopped.
 *
 * ## Reads
 *
 * The node manager reads a slice's bytes only after the task manager's descriptor of that slice
 * arrived, which the task manager sends after the slice's copies completed. @ref result_region::
 * publish records the end of the last slice whose descriptor arrived, and @ref result_region::view
 * refuses (std::logic_error) any range beyond it, so a read of bytes the task manager may still
 * write is a detected programming error rather than a silent race.
 *
 * ## Memory bounds
 *
 * @ref result_region_pool bounds the bytes of all live regions (budget). A region that cannot be
 * allocated is halved down to @ref result_region_pool::min_region_bytes; below that the execution
 * gets none and its result takes the gRPC path. A region is shrunk to the bytes its slices use once
 * its task manager confirmed success.
 *
 * ## Failure behavior
 *
 * Releasing a region never throws. If the segment's allocator fails (a poisoned lock), the block is
 * leaked and the segment is marked poisoned, as for the segment's containers. After
 * @ref result_region_pool::close, releases and shrinks do nothing: the segment may be gone.
 */

#pragma once

#include <arrow/type_fwd.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace gqe {
class shared_segment;
}  // namespace gqe

namespace gqe::node_manager {

/**
 * @brief A request-scoped region of the node's shared-memory segment (see the file comment).
 *
 * ## Thread safety
 *
 * @ref publish, @ref view and @ref shrink_to_published are called by one thread at a time (the
 * thread that reads the task manager's stream, then the one that collects its result, ordered by
 * the result's future). The buffers that @ref view returns may be used and released on any thread.
 */
class result_region : public std::enable_shared_from_this<result_region> {
 public:
  /** @brief Frees a region's block. */
  class owner {
   public:
    virtual ~owner() = default;

    /** @brief Return the block of @p bytes bytes at @p base. Must not throw. */
    virtual void release(std::byte* base, std::int64_t bytes) noexcept = 0;

    /**
     * @brief Shrink the block of @p bytes bytes at @p base to at least @p used bytes.
     *
     * @return The block's new size, @p bytes if it is unchanged.
     */
    virtual std::int64_t shrink(std::byte* base, std::int64_t bytes, std::int64_t used) noexcept
    {
      static_cast<void>(base);
      static_cast<void>(used);
      return bytes;
    }
  };

  /**
   * @param owner Frees the block when the region is destroyed.
   * @param base The block's first byte in this process.
   * @param bytes The block's usable bytes.
   * @param handle The handle of @p base that the task manager resolves.
   * @throws std::invalid_argument if @p owner or @p base is null or @p bytes is not positive.
   */
  result_region(std::shared_ptr<owner> owner,
                std::byte* base,
                std::int64_t bytes,
                std::int64_t handle);

  /** @brief Returns the block to its owner. */
  ~result_region();

  result_region(result_region const&)            = delete;
  result_region& operator=(result_region const&) = delete;
  result_region(result_region&&)                 = delete;
  result_region& operator=(result_region&&)      = delete;

  /** @brief The handle that the request carries. */
  [[nodiscard]] std::int64_t handle() const noexcept { return _handle; }

  /** @brief The usable bytes (after @ref shrink_to_published, the shrunk size). */
  [[nodiscard]] std::int64_t bytes() const noexcept { return _bytes; }

  /**
   * @brief Record that the task manager completed the bytes [0, @p end): a slice that ends there
   * was described to the node manager.
   *
   * @throws std::logic_error if @p end is below the extent published before or beyond @ref bytes.
   */
  void publish(std::int64_t end);

  /** @brief The end of the bytes the task manager completed. */
  [[nodiscard]] std::int64_t published() const noexcept { return _published; }

  /**
   * @brief A buffer over the bytes [@p offset, @p offset + @p size) that shares ownership of the
   * region. Copies nothing.
   *
   * @throws std::logic_error if the range is not within the published bytes [0, @ref published):
   * the node manager must not read bytes the task manager may still write.
   */
  [[nodiscard]] std::shared_ptr<arrow::Buffer> view(std::int64_t offset, std::int64_t size);

  /**
   * @brief Return the bytes beyond the published ones to the segment.
   *
   * @pre The task manager is fenced (it confirmed the request). Does nothing if nothing was
   * published or the owner cannot shrink the block.
   */
  void shrink_to_published() noexcept;

 private:
  std::shared_ptr<owner> _owner;
  std::byte* _base;
  std::int64_t _bytes;
  std::int64_t _handle;
  std::int64_t _published = 0;
};

/**
 * @brief Allocates result regions from the node's shared-memory segment within a budget.
 *
 * ## Thread safety
 *
 * Every member function may be called concurrently.
 */
class result_region_pool final : public result_region::owner,
                                 public std::enable_shared_from_this<result_region_pool> {
 public:
  /// The smallest region allocated; a smaller one is not worth the descriptor round trips.
  static constexpr std::int64_t min_region_bytes = std::int64_t{64} << 20;

  /// The alignment of a region (a page, so that a region never shares a page with a table).
  static constexpr std::int64_t region_alignment = 4096;

  /**
   * @param segment The segment to allocate from. It must outlive the pool or the pool's
   * @ref close. Create the pool with `std::make_shared`: its regions share ownership of it.
   * @param min_bytes The smallest region to allocate (tests use small segments).
   */
  explicit result_region_pool(shared_segment& segment, std::int64_t min_bytes = min_region_bytes);

  result_region_pool(result_region_pool const&)            = delete;
  result_region_pool& operator=(result_region_pool const&) = delete;
  result_region_pool(result_region_pool&&)                 = delete;
  result_region_pool& operator=(result_region_pool&&)      = delete;

  /**
   * @brief Allocate a region of at most @p bytes bytes, within @p budget_bytes live bytes.
   *
   * The request is cut to the budget left and rounded down to @ref region_alignment, then halved
   * until the segment can serve it. Never throws for lack of memory: a failure to allocate, a
   * failed allocator lock (recorded as poisoning) or a closed pool give no region.
   *
   * @return The region, or null if none of at least the pool's minimum bytes
   * (@ref min_region_bytes by default) could be allocated.
   */
  [[nodiscard]] std::shared_ptr<result_region> allocate(std::int64_t bytes,
                                                        std::int64_t budget_bytes) noexcept;

  /** @brief The bytes of all live regions, and of released ones a hold has not yet freed. */
  [[nodiscard]] std::int64_t live_bytes() const noexcept;

  /** @brief The segment's free memory (an upper bound for one region), 0 after @ref close. */
  [[nodiscard]] std::int64_t free_memory() const noexcept;

  /**
   * @brief Stop using the segment: later allocations give no region, and later releases and
   * shrinks do nothing (the blocks are left to the segment, which is about to go).
   */
  void close() noexcept;

  /**
   * @brief While held, the pool leaves the segment's free memory alone: releases are deferred
   * until the last hold ends, and shrinks do nothing.
   *
   * The node manager measures memory it retains as a delta of the segment's free memory (the
   * recursive invariant tables, CP5a). It runs one operation at a time, but a DoGet releases a
   * result's region whenever its client drops the last batch, outside that serialization. A
   * measurement holds the pool for its window, so that no region is freed inside it.
   */
  class release_hold {
   public:
    release_hold() = default;
    release_hold(release_hold&&) noexcept;
    release_hold& operator=(release_hold&&) noexcept;
    release_hold(release_hold const&)            = delete;
    release_hold& operator=(release_hold const&) = delete;
    ~release_hold();

   private:
    friend class result_region_pool;
    /// Only @ref hold_releases, which counted the hold (review r2).
    explicit release_hold(std::shared_ptr<result_region_pool> pool) noexcept;

    std::shared_ptr<result_region_pool> _pool;
  };

  /**
   * @brief Hold the pool (see @ref release_hold). Holds nest; the last one frees the deferred.
   *
   * @throws std::bad_alloc if the room to defer every live region's release cannot be reserved
   * (a release during the hold then never needs memory).
   */
  [[nodiscard]] release_hold hold_releases();

  /** @brief The regions whose release waits for the holds to end (for tests). */
  [[nodiscard]] std::size_t deferred_releases() const noexcept;

  void release(std::byte* base, std::int64_t bytes) noexcept override;
  std::int64_t shrink(std::byte* base, std::int64_t bytes, std::int64_t used) noexcept override;

 private:
  /// Free @p base; the lock is held.
  void deallocate_locked(std::byte* base) noexcept;
  void end_hold() noexcept;

  mutable std::mutex _mutex;
  shared_segment* _segment;  ///< Null after close().
  std::int64_t _min_bytes;
  std::int64_t _live   = 0;
  std::size_t _regions = 0;  ///< Live regions (each can be deferred once).
  std::int64_t _holds  = 0;
  /// Released during a hold, freed after it; its capacity covers every live region while held.
  /// Their bytes stay in `_live` (the budget) until they are freed (review r2).
  std::vector<std::pair<std::byte*, std::int64_t>> _deferred;
};

}  // namespace gqe::node_manager
