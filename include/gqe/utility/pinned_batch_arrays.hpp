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

#include <cstddef>
#include <mutex>
#include <vector>

namespace gqe::utility::detail {

/**
 * @brief Pinned host storage for the pointer and size arrays of one `cudaMemcpyBatchAsync` call.
 *
 * The three arrays share one pinned allocation of `3 * capacity` eight-byte entries.
 */
struct pinned_batch_arrays {
  void** dst_ptrs{};

  void** src_ptrs{};

  size_t* sizes{};

  size_t capacity{};
};

/**
 * @brief Pool of pinned batch arrays, reused by `copy_batch::execute`.
 *
 * # Design
 *
 * `copy_batch::execute` used to allocate its three arrays from the cuDF pinned pool on every call.
 * That pool is stream-ordered and shared with cuDF, so a block can still be read by a copy that a
 * cuDF call enqueued earlier on the same stream. A `stream.sync()` before the host wrote the arrays
 * was therefore required on every call. A buffer of this pool is only ever used by one caller at a
 * time (see `pinned_batch_arrays_lease`), and it comes back to the pool only when no batched copy
 * can still read it. A buffer handed out again therefore has no pending reader, and the host may
 * write it without synchronizing first.
 *
 * Buffers are allocated with `cudaHostAlloc(cudaHostAllocPortable)`, so they are valid for every
 * device context of the process. They are never freed: `cudaFreeHost` synchronizes the device,
 * and freeing at static destruction could run after the CUDA runtime is torn down.
 *
 * Capacities are powers of two of at least `min_capacity` requests. A new buffer is allocated
 * only when every free buffer is too small or all are in use. Without failed copies the pool
 * therefore holds at most `C * (1 + log2(N / min_capacity))` buffers, where `C` is the peak number
 * of concurrent `execute` calls and `N` the largest batch, each of `24 * capacity` bytes. A copy
 * that fails after it was submitted leaks its buffer (see `pinned_batch_arrays_lease`).
 *
 * ## Thread Safety
 *
 * `acquire` and `release` are thread-safe. The free list is guarded by a mutex that is never held
 * across a CUDA call.
 */
class pinned_batch_array_pool {
 public:
  /// Smallest capacity in requests of a new buffer (96 KiB of arrays).
  static constexpr size_t min_capacity = 4096;

  pinned_batch_array_pool() = default;

  pinned_batch_array_pool(pinned_batch_array_pool const&)            = delete;
  pinned_batch_array_pool& operator=(pinned_batch_array_pool const&) = delete;

  /**
   * @brief Return the process-wide pool.
   *
   * The pool is intentionally leaked so that no buffer is freed after the CUDA runtime is torn
   * down.
   */
  static pinned_batch_array_pool& instance();

  /**
   * @brief Take the smallest free buffer with room for @p num_requests requests, or allocate one.
   *
   * @param[in] num_requests Number of copy requests the arrays must hold.
   * @return Arrays that the caller owns exclusively until it calls `release`.
   */
  [[nodiscard]] pinned_batch_arrays acquire(size_t num_requests);

  /**
   * @brief Return arrays that no pending copy reads.
   *
   * @param[in] arrays Arrays from `acquire` that no submitted copy can still read.
   */
  void release(pinned_batch_arrays arrays) noexcept;

  /** @brief The number of free buffers, for tests. */
  [[nodiscard]] size_t free_count() const;

 private:
  mutable std::mutex _mutex;
  std::vector<pinned_batch_arrays> _free;  // Guarded by _mutex.
};

/**
 * @brief Exclusive use of one pool buffer for one `copy_batch::execute` call.
 *
 * The lease decides when the buffer may go back to the pool.
 *
 * - Before `mark_submitted`, no copy can read the buffer. The destructor returns it, also when
 *   the call fails before submitting anything.
 * - After `mark_submitted`, a copy may read the buffer until the stream has been synchronized.
 *   `release_after_sync` returns it. If the call fails before that, the destructor cannot
 *   establish that the copy finished, so it leaks the buffer instead of reusing it.
 */
class pinned_batch_arrays_lease {
 public:
  /**
   * @brief Acquire arrays for @p num_requests requests from @p pool.
   *
   * @param[in] pool Pool to take the arrays from and return them to.
   * @param[in] num_requests Number of copy requests the arrays must hold.
   */
  pinned_batch_arrays_lease(pinned_batch_array_pool& pool, size_t num_requests)
    : _pool(&pool), _arrays(pool.acquire(num_requests))
  {
  }

  pinned_batch_arrays_lease(pinned_batch_arrays_lease const&)            = delete;
  pinned_batch_arrays_lease& operator=(pinned_batch_arrays_lease const&) = delete;

  ~pinned_batch_arrays_lease()
  {
    if (_state == state::not_submitted) { _pool->release(_arrays); }
  }

  /** @brief The leased arrays. */
  [[nodiscard]] pinned_batch_arrays const& arrays() const noexcept { return _arrays; }

  /** @brief Record that a copy reading the arrays is about to be submitted. */
  void mark_submitted() noexcept
  {
    if (_state == state::not_submitted) { _state = state::submitted; }
  }

  /** @brief Return the arrays after the stream of every submitted copy has been synchronized. */
  void release_after_sync() noexcept
  {
    if (_state == state::released) { return; }
    _state = state::released;
    _pool->release(_arrays);
  }

 private:
  enum class state { not_submitted, submitted, released };

  pinned_batch_array_pool* _pool;
  pinned_batch_arrays _arrays;
  state _state{state::not_submitted};
};

}  // namespace gqe::utility::detail
