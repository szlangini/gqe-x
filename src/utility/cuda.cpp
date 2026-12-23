/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/utility/cuda.hpp>

#include <gqe/device_properties.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/logger.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

struct extra_dummy_copy_config {
  size_t base_copied_bytes{};
  size_t target_dummy_bytes{};
  size_t full_dummy_copy_passes{};
  size_t partial_pass_full_buffer_count{};
  size_t partial_pass_last_buffer_bytes{};
};

// Compute how many extra dummy memcpy operations are needed to match the configured multiplier.
extra_dummy_copy_config compute_extra_dummy_copy_config(std::span<size_t const> sizes_buffer,
                                                        double total_copy_multiplier)
{
  extra_dummy_copy_config config{};
  if (total_copy_multiplier < 1.0) {
    throw std::invalid_argument("in_memory_dummy_copy_multiplier must be >= 1.0");
  }
  if (total_copy_multiplier == 1.0 || sizes_buffer.size() == 0) { return config; }

  config.base_copied_bytes = std::reduce(sizes_buffer.begin(), sizes_buffer.end(), size_t{0});
  if (config.base_copied_bytes == 0) { return config; }

  config.target_dummy_bytes = static_cast<size_t>(
    std::ceil(static_cast<double>(config.base_copied_bytes) * (total_copy_multiplier - 1.0)));
  config.full_dummy_copy_passes    = config.target_dummy_bytes / config.base_copied_bytes;
  const auto remaining_dummy_bytes = config.target_dummy_bytes % config.base_copied_bytes;
  if (remaining_dummy_bytes == 0) { return config; }

  size_t remaining_bytes_in_partial_pass = remaining_dummy_bytes;
  for (const auto buffer_size : sizes_buffer) {
    if (remaining_bytes_in_partial_pass > buffer_size) {
      remaining_bytes_in_partial_pass -= buffer_size;
      ++config.partial_pass_full_buffer_count;
      continue;
    }
    if (remaining_bytes_in_partial_pass == buffer_size) {
      ++config.partial_pass_full_buffer_count;
    } else {
      config.partial_pass_last_buffer_bytes = remaining_bytes_in_partial_pass;
    }
    break;
  }
  return config;
}

void execute_extra_dummy_copy(void** dst_ptrs,
                              void** src_ptrs,
                              size_t* sizes,
                              size_t num_copied_buffers,
                              cuda::stream_ref stream,
                              const extra_dummy_copy_config& config)
{
  for (size_t i = 0; i < config.full_dummy_copy_passes; ++i) {
    gqe::utility::do_batched_memcpy(dst_ptrs, src_ptrs, sizes, num_copied_buffers, stream.get());
  }
  if (config.partial_pass_full_buffer_count > 0) {
    gqe::utility::do_batched_memcpy(
      dst_ptrs, src_ptrs, sizes, config.partial_pass_full_buffer_count, stream.get());
  }
  if (config.partial_pass_last_buffer_bytes > 0) {
    const auto partial_last_idx = config.partial_pass_full_buffer_count;
    GQE_CUDA_TRY(cudaMemcpyAsync(dst_ptrs[partial_last_idx],
                                 src_ptrs[partial_last_idx],
                                 config.partial_pass_last_buffer_bytes,
                                 cudaMemcpyDefault,
                                 stream.get()));
  }
}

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

static_assert(sizeof(void*) == sizeof(size_t), "The batch arrays share one allocation");

/**
 * @brief Process-wide pool of pinned batch arrays, reused by `copy_batch::execute`.
 *
 * # Design
 *
 * `copy_batch::execute` used to allocate its three arrays from the cuDF pinned pool on every call.
 * That pool is stream-ordered and shared with cuDF, so a block can still be read by a copy that a
 * cuDF call enqueued earlier on the same stream. A `stream.sync()` before the host wrote the arrays
 * was therefore required on every call. A buffer of this pool is only ever used by one caller at a
 * time, and the caller returns it only after `stream.sync()` has observed that the batched copy
 * consumed it. A buffer handed out again therefore has no pending reader, and the host may write it
 * without synchronizing first.
 *
 * Buffers are allocated with `cudaHostAlloc(cudaHostAllocPortable)`, so they are valid for every
 * device context of the process. They are never freed: `cudaFreeHost` synchronizes the device,
 * and freeing at static destruction could run after the CUDA runtime is torn down. A caller that
 * fails after enqueueing a copy does not return its buffer (the copy may still read it), so the
 * buffer is leaked instead of reused.
 *
 * Capacities are powers of two of at least `min_capacity` requests. A new buffer is allocated
 * only when every free buffer is too small or all are in use. The pool therefore holds at most
 * `C * (1 + log2(N / min_capacity))` buffers, where `C` is the peak number of concurrent
 * `execute` calls and `N` the largest batch, each of `24 * capacity` bytes.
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

  /**
   * @brief Return the process-wide pool.
   *
   * The pool is intentionally leaked so that no buffer is freed after the CUDA runtime is torn
   * down.
   */
  static pinned_batch_array_pool& instance()
  {
    static auto* pool = new pinned_batch_array_pool();
    return *pool;
  }

  /**
   * @brief Take a free buffer with room for @p num_requests requests, or allocate one.
   *
   * @param[in] num_requests Number of copy requests the arrays must hold.
   * @return Arrays that the caller owns exclusively until it calls `release`.
   */
  pinned_batch_arrays acquire(size_t num_requests)
  {
    {
      std::scoped_lock guard(_mutex);
      // The smallest buffer that fits keeps the larger ones for larger batches.
      auto best = _free.end();
      for (auto it = _free.begin(); it != _free.end(); ++it) {
        if (it->capacity >= num_requests &&
            (best == _free.end() || it->capacity < best->capacity)) {
          best = it;
        }
      }
      if (best != _free.end()) {
        auto const arrays = *best;
        _free.erase(best);
        return arrays;
      }
    }
    auto const capacity = std::bit_ceil(std::max(num_requests, min_capacity));
    void* storage{};
    GQE_CUDA_TRY(cudaHostAlloc(&storage, 3 * capacity * sizeof(void*), cudaHostAllocPortable));
    auto** entries = static_cast<void**>(storage);
    return {.dst_ptrs = entries,
            .src_ptrs = entries + capacity,
            .sizes    = reinterpret_cast<size_t*>(entries + 2 * capacity),
            .capacity = capacity};
  }

  /**
   * @brief Return arrays that no pending copy reads any more.
   *
   * @param[in] arrays Arrays from `acquire`, whose last batched copy the caller has synchronized.
   */
  void release(pinned_batch_arrays arrays) noexcept
  {
    std::scoped_lock guard(_mutex);
    try {
      _free.push_back(arrays);
    } catch (...) {
      // Out of host memory for the free list: leak the buffer rather than free it.
    }
  }

 private:
  pinned_batch_array_pool() = default;

  std::mutex _mutex;
  std::vector<pinned_batch_arrays> _free;  // Guarded by _mutex.
};

}  // namespace

namespace gqe {

namespace utility {

namespace detail {
int detect_launch_grid_size(void const* const kernel,
                            const int block_size,
                            const size_t dynamic_shared_memory_bytes)
{
  auto device_id = current_cuda_device_id();
  auto num_sms =
    device_properties::instance().get<device_properties::multiProcessorCount>(device_id);

  int max_active_blocks = 0;
  GQE_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &max_active_blocks, kernel, block_size, dynamic_shared_memory_bytes));

  return max_active_blocks * num_sms;
}
}  // namespace detail

int get_device_count()
{
  int count{};
  GQE_CUDA_TRY(cudaGetDeviceCount(&count));
  return count;
}

rmm::cuda_device_id current_cuda_device_id()
{
  int id{};
  GQE_CUDA_TRY(cudaGetDevice(&id));
  return rmm::cuda_device_id{id};
}

std::optional<cudaError_t> cuda_context_is_unrecoverable()
{
  // ref: https://forums.developer.nvidia.com/t/cuda-errors-determine-sticky-ness/271625
  // Only asynchronous errors are sticky, and cudaGetLastError() does not reliably surface
  // them, so the probe has to synchronize.
  cudaError_t const first  = cudaDeviceSynchronize();
  cudaError_t const second = cudaDeviceSynchronize();
  return (first != cudaSuccess && first == second) ? std::optional<cudaError_t>{first}
                                                   : std::nullopt;
}

void do_batched_memcpy(
  void** dst_ptrs, void** src_ptrs, size_t* sizes, size_t num_buffers, cudaStream_t stream)
{
  assert(num_buffers > 0 && "Must at least copy a single buffer");
  std::vector<cudaMemcpyAttributes> attrs(1);
  attrs[0].srcAccessOrder       = cudaMemcpySrcAccessOrderStream;
  attrs[0].flags                = 0;
  std::vector<size_t> attrsIdxs = {0};
  size_t numAttrs               = attrs.size();
#ifndef NDEBUG
  for (size_t i = 0; i < num_buffers; ++i) {
    GQE_LOG_DEBUG("i = {}, dst_ptrs[i] = {}, src_ptrs[i] = {}, sizes[i] = {}",
                  i,
                  (void*)dst_ptrs[i],
                  (void*)src_ptrs[i],
                  sizes[i]);
  }
#endif
#if CUDART_VERSION >= 13000
  GQE_CUDA_TRY(cudaMemcpyBatchAsync((void**)dst_ptrs,
                                    (void**)src_ptrs,
                                    sizes,
                                    num_buffers,
                                    attrs.data(),
                                    attrsIdxs.data(),
                                    numAttrs,
                                    stream));
#else
  // CUDA 12 takes an out-parameter reporting the index of the copy that failed.
  size_t fail_idx;
  GQE_CUDA_TRY(cudaMemcpyBatchAsync((void**)dst_ptrs,
                                    (void**)src_ptrs,
                                    sizes,
                                    num_buffers,
                                    attrs.data(),
                                    attrsIdxs.data(),
                                    numAttrs,
                                    &fail_idx,
                                    stream));
#endif
}

void copy_batch::add(std::byte* dst_ptr, std::byte const* src_ptr, size_t size_in_bytes)
{
  if (size_in_bytes == 0) { return; }
  _requests.push_back({dst_ptr, src_ptr, size_in_bytes});
}

void copy_batch::reserve(size_t num_requests) { _requests.reserve(num_requests); }

bool copy_batch::empty() const { return _requests.empty(); }

size_t copy_batch::size() const { return _requests.size(); }

size_t copy_batch::total_bytes() const noexcept
{
  size_t bytes = 0;
  for (auto const& request : _requests) {
    bytes += request.size_in_bytes;
  }
  return bytes;
}

copy_batch::location_class copy_batch::classify_locations() const noexcept
{
  // Do not query while an engine error is pending, so that the queries cannot mask it.
  if (cudaPeekAtLastError() != cudaSuccess) { return location_class::unknown; }
  bool has_host   = false;
  bool has_device = false;
  for (auto const& request : _requests) {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, request.src_ptr) != cudaSuccess) {
      // Clear the error this query raised. No engine error was pending before the query.
      static_cast<void>(cudaGetLastError());
      return location_class::unknown;
    }
    switch (attributes.type) {
      case cudaMemoryTypeUnregistered:
      case cudaMemoryTypeHost: has_host = true; break;
      case cudaMemoryTypeDevice: has_device = true; break;
      default: return location_class::unknown;
    }
  }
  if (has_host == has_device) { return location_class::unknown; }
  return has_host ? location_class::host_to_device : location_class::device_to_device;
}

void copy_batch::execute(cuda::stream_ref stream, double total_copy_multiplier) const
{
  if (empty()) { return; }

  // Reject a bad multiplier before taking arrays that a later throw would not return.
  if (total_copy_multiplier < 1.0) {
    throw std::invalid_argument("in_memory_dummy_copy_multiplier must be >= 1.0");
  }

  nvtx_scoped_range nvtx_range("Filling cudaMemcpyBatchAsync arrays");

  // The arrays have no pending reader (see `pinned_batch_array_pool`), so the host writes them
  // without synchronizing the stream first.
  auto& array_pool  = pinned_batch_array_pool::instance();
  auto const arrays = array_pool.acquire(size());
  auto** dst_ptrs   = arrays.dst_ptrs;
  auto** src_ptrs   = arrays.src_ptrs;
  auto* sizes       = arrays.sizes;

  GQE_LOG_DEBUG(
    "Acquired pointer arrays for batched memcpy; src_ptrs = {}, dst_ptrs = {}, sizes = {}",
    static_cast<void*>(src_ptrs),
    static_cast<void*>(dst_ptrs),
    static_cast<void*>(sizes));

  GQE_LOG_DEBUG("Filling pointer arrays for batched memcpy");
  for (size_t copy_idx = 0; copy_idx < _requests.size(); ++copy_idx) {
    const auto& request = _requests[copy_idx];
    dst_ptrs[copy_idx]  = request.dst_ptr;
    // cudaMemcpyBatchAsync takes `void**` sources, it only reads them.
    src_ptrs[copy_idx] = const_cast<std::byte*>(request.src_ptr);
    sizes[copy_idx]    = request.size_in_bytes;
#ifndef NDEBUG
    GQE_LOG_DEBUG("copy_idx = {}, dst_ptrs[copy_idx] = {}, src_ptrs[copy_idx] = {}, size = {}",
                  copy_idx,
                  dst_ptrs[copy_idx],
                  src_ptrs[copy_idx],
                  sizes[copy_idx]);
#endif
  }

  const auto dummy_copy_config =
    compute_extra_dummy_copy_config(std::span<size_t const>(sizes, size()), total_copy_multiplier);
  if (dummy_copy_config.target_dummy_bytes > 0) {
    GQE_LOG_DEBUG(
      "Extra dummy memcpy enabled; multiplier = {}, base_copied_bytes = {}, dummy_bytes = {}",
      total_copy_multiplier,
      dummy_copy_config.base_copied_bytes,
      dummy_copy_config.target_dummy_bytes);
  }

  GQE_LOG_DEBUG("Batched memcpy");
  do_batched_memcpy(dst_ptrs, src_ptrs, sizes, size(), stream.get());
  if (total_copy_multiplier > 1.0) {
    execute_extra_dummy_copy(dst_ptrs, src_ptrs, sizes, size(), stream, dummy_copy_config);
  }
  // Keep this sync in this function because cudaMemcpyBatchAsync consumes the pointer/size arrays
  // asynchronously, and the arrays go back to the pool when we return. If anything above throws,
  // the arrays are not returned, because an enqueued copy may still read them.
  stream.sync();
  array_pool.release(arrays);
}

}  // namespace utility

}  // namespace gqe
