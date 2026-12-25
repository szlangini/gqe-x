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

#include "lightweight_decode.hpp"

#include <gqe/utility/error.hpp>

#include <cub/device/device_scan.cuh>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace gqe::storage::lwc {

namespace {

constexpr int block_size = 256;

/// Blocks for a grid-stride loop over `n` elements, bounded by the grid limit.
[[nodiscard]] unsigned grid_x(std::uint64_t n)
{
  auto const blocks = (n + block_size - 1) / block_size;
  return static_cast<unsigned>(std::clamp<std::uint64_t>(blocks, 1, 65'535));
}

/// Grid rows for `count` ranges, bounded by the grid limit (the kernels stride over the rest).
[[nodiscard]] unsigned grid_y(std::size_t count)
{
  return static_cast<unsigned>(std::clamp<std::size_t>(count, 1, 65'535));
}

/// The partition and row of row id `row_id`.
__device__ __forceinline__ device_partition const& locate(std::int64_t row_id,
                                                          device_partition const* partitions,
                                                          gather_slot const* slots,
                                                          std::uint64_t& row)
{
  auto const slot  = static_cast<std::uint32_t>(static_cast<std::uint64_t>(row_id) >> 32);
  auto const local = static_cast<std::uint64_t>(row_id) & 0xffffffffULL;
  auto const& s    = slots[slot];
  row              = local % s.partition_size;
  return partitions[s.first_partition + local / s.partition_size];
}

template <typename T>
__device__ __forceinline__ T narrow(std::uint64_t bits)
{
  return static_cast<T>(bits);
}

}  // namespace

// ----- Full path -----

/// K1: every row of every range, ALP exceptions not applied.
template <typename T>
__global__ void decode_fixed_kernel(device_partition const* ranges, std::size_t count, T* out)
{
  for (std::size_t r = blockIdx.y; r < count; r += gridDim.y) {
    auto const& range  = ranges[r];
    auto const stride  = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < range.rows;
         i += stride) {
      out[range.out_row + i] = narrow<T>(
        fixed_base_bits(range.header, range.payload, sizeof(T), range.row_begin + i));
    }
  }
}

/// K2: the ALP exceptions within each range, over the values K1 wrote.
template <typename T>
__global__ void patch_exceptions_kernel(device_partition const* ranges, std::size_t count, T* out)
{
  for (std::size_t r = blockIdx.y; r < count; r += gridDim.y) {
    auto const& range = ranges[r];
    auto const& h     = range.header;
    if (h.kind() != scheme::alp || h.num_exceptions == 0) { continue; }
    auto const* rows  = reinterpret_cast<std::uint32_t const*>(range.payload + h.section1);
    auto const* bits  = reinterpret_cast<std::uint64_t const*>(range.payload + h.section2);
    auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (auto k = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < h.num_exceptions;
         k += stride) {
      auto const row = static_cast<std::uint64_t>(rows[k]);
      if (row < range.row_begin || row >= range.row_begin + range.rows) { continue; }
      out[range.out_row + (row - range.row_begin)] = narrow<T>(bits[k]);
    }
  }
}

/// K3: row lengths at their output offsets, and 0 at `offsets[total_rows]` for the scan.
template <typename O>
__global__ void string_lengths_kernel(device_partition const* ranges,
                                      std::size_t count,
                                      std::uint64_t total_rows,
                                      O* offsets)
{
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) { offsets[total_rows] = 0; }
  for (std::size_t r = blockIdx.y; r < count; r += gridDim.y) {
    auto const& range = ranges[r];
    auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < range.rows;
         i += stride) {
      offsets[range.out_row + i] =
        static_cast<O>(string_length(range.header, range.payload, range.row_begin + i));
    }
  }
}

/// K5: row characters at their output offsets.
template <typename O>
__global__ void string_chars_kernel(device_partition const* ranges,
                                    std::size_t count,
                                    O const* offsets,
                                    std::byte* chars)
{
  for (std::size_t r = blockIdx.y; r < count; r += gridDim.y) {
    auto const& range = ranges[r];
    auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < range.rows;
         i += stride) {
      std::uint64_t first  = 0;
      std::uint64_t length = 0;
      string_span(range.header, range.payload, range.row_begin + i, first, length);
      auto* target       = chars + offsets[range.out_row + i];
      auto const* source = range.payload + first;
      for (std::uint64_t b = 0; b < length; ++b) {
        target[b] = source[b];
      }
    }
  }
}

// ----- Gather -----

/// K6: the values of the row ids.
template <typename T>
__global__ void gather_fixed_kernel(std::int64_t const* row_ids,
                                    std::uint64_t n,
                                    device_partition const* partitions,
                                    gather_slot const* slots,
                                    T* out)
{
  auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    std::uint64_t row = 0;
    auto const& p     = locate(row_ids[i], partitions, slots, row);
    out[i]            = narrow<T>(fixed_value_bits(p.header, p.payload, sizeof(T), row));
  }
}

/// K7: the lengths of the row ids, and 0 at `offsets[n]` for the scan.
template <typename O>
__global__ void gather_string_lengths_kernel(std::int64_t const* row_ids,
                                             std::uint64_t n,
                                             device_partition const* partitions,
                                             gather_slot const* slots,
                                             O* offsets)
{
  if (blockIdx.x == 0 && threadIdx.x == 0) { offsets[n] = 0; }
  auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    std::uint64_t row = 0;
    auto const& p     = locate(row_ids[i], partitions, slots, row);
    offsets[i]        = static_cast<O>(string_length(p.header, p.payload, row));
  }
}

/// K8: the characters of the row ids.
template <typename O>
__global__ void gather_string_chars_kernel(std::int64_t const* row_ids,
                                           std::uint64_t n,
                                           device_partition const* partitions,
                                           gather_slot const* slots,
                                           O const* offsets,
                                           std::byte* chars)
{
  auto const stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    std::uint64_t row    = 0;
    auto const& p        = locate(row_ids[i], partitions, slots, row);
    std::uint64_t first  = 0;
    std::uint64_t length = 0;
    string_span(p.header, p.payload, row, first, length);
    auto* target       = chars + offsets[i];
    auto const* source = p.payload + first;
    for (std::uint64_t b = 0; b < length; ++b) {
      target[b] = source[b];
    }
  }
}

/// K9: one mask word per warp of 32 consecutive outputs, and the null count.
__global__ void gather_validity_kernel(std::int64_t const* row_ids,
                                       std::uint64_t n,
                                       gather_slot const* slots,
                                       std::uint32_t* mask,
                                       unsigned long long* null_count)
{
  auto const rounded = (n + 31) / 32 * 32;
  auto const stride  = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < rounded;
       i += stride) {
    bool in_range = i < n;
    bool valid    = false;
    if (in_range) {
      auto const row_id = static_cast<std::uint64_t>(row_ids[i]);
      auto const slot   = static_cast<std::uint32_t>(row_id >> 32);
      auto const local  = row_id & 0xffffffffULL;
      auto const* words = slots[slot].null_mask;
      valid = words == nullptr || ((words[local / 32] >> (local % 32)) & 1u) != 0;
    }
    auto const valid_bits = __ballot_sync(0xffffffffu, valid);
    auto const range_bits = __ballot_sync(0xffffffffu, in_range);
    if ((threadIdx.x % 32) == 0) {
      mask[i / 32] = valid_bits;
      auto const nulls = __popc(range_bits & ~valid_bits);
      if (nulls > 0) { atomicAdd(null_count, static_cast<unsigned long long>(nulls)); }
    }
  }
}

// ----- Launchers -----

namespace {

template <template <typename> class Dispatch, typename... Args>
void by_width(unsigned width, Args&&... args)
{
  switch (width) {
    case 1: Dispatch<std::uint8_t>{}(args...); return;
    case 2: Dispatch<std::uint16_t>{}(args...); return;
    case 4: Dispatch<std::uint32_t>{}(args...); return;
    case 8: Dispatch<std::uint64_t>{}(args...); return;
    default: throw std::invalid_argument("lightweight decode: unsupported value width");
  }
}

template <typename T>
struct launch_decode_fixed {
  void operator()(device_partition const* ranges,
                  std::size_t count,
                  std::uint64_t max_rows,
                  std::uint64_t max_exceptions,
                  void* out,
                  cudaStream_t stream) const
  {
    dim3 const grid(grid_x(max_rows), grid_y(count));
    decode_fixed_kernel<T><<<grid, block_size, 0, stream>>>(ranges, count, static_cast<T*>(out));
    GQE_CUDA_TRY(cudaGetLastError());
    if (max_exceptions == 0) { return; }
    dim3 const patch_grid(grid_x(max_exceptions), grid_y(count));
    patch_exceptions_kernel<T>
      <<<patch_grid, block_size, 0, stream>>>(ranges, count, static_cast<T*>(out));
    GQE_CUDA_TRY(cudaGetLastError());
  }
};

template <typename T>
struct launch_gather_fixed {
  void operator()(std::int64_t const* row_ids,
                  std::uint64_t n,
                  device_partition const* partitions,
                  gather_slot const* slots,
                  void* out,
                  cudaStream_t stream) const
  {
    gather_fixed_kernel<T><<<grid_x(n), block_size, 0, stream>>>(
      row_ids, n, partitions, slots, static_cast<T*>(out));
    GQE_CUDA_TRY(cudaGetLastError());
  }
};

template <typename O>
void scan(void* offsets, std::uint64_t n, cudaStream_t stream, rmm::device_async_resource_ref mr)
{
  auto* data              = static_cast<O*>(offsets);
  auto const items        = static_cast<std::int64_t>(n);
  std::size_t temp_bytes  = 0;
  GQE_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, data, items, stream));
  rmm::device_buffer temp(std::max<std::size_t>(temp_bytes, 1), stream, mr);
  GQE_CUDA_TRY(cub::DeviceScan::ExclusiveSum(temp.data(), temp_bytes, data, items, stream));
}

}  // namespace

void decode_fixed(device_partition const* ranges,
                  std::size_t count,
                  std::uint64_t max_rows,
                  std::uint64_t max_exceptions,
                  unsigned width,
                  void* out,
                  cudaStream_t stream)
{
  if (count == 0 || max_rows == 0) { return; }
  by_width<launch_decode_fixed>(width, ranges, count, max_rows, max_exceptions, out, stream);
}

void string_lengths(device_partition const* ranges,
                    std::size_t count,
                    std::uint64_t max_rows,
                    std::uint64_t total_rows,
                    bool offsets64,
                    void* offsets,
                    cudaStream_t stream)
{
  dim3 const grid(grid_x(max_rows), grid_y(count));
  if (offsets64) {
    string_lengths_kernel<std::int64_t><<<grid, block_size, 0, stream>>>(
      ranges, count, total_rows, static_cast<std::int64_t*>(offsets));
  } else {
    string_lengths_kernel<std::int32_t><<<grid, block_size, 0, stream>>>(
      ranges, count, total_rows, static_cast<std::int32_t*>(offsets));
  }
  GQE_CUDA_TRY(cudaGetLastError());
}

void exclusive_scan_offsets(void* offsets,
                            std::uint64_t n,
                            bool offsets64,
                            cudaStream_t stream,
                            rmm::device_async_resource_ref mr)
{
  if (n == 0) { return; }
  if (offsets64) {
    scan<std::int64_t>(offsets, n, stream, mr);
  } else {
    scan<std::int32_t>(offsets, n, stream, mr);
  }
}

void string_chars(device_partition const* ranges,
                  std::size_t count,
                  std::uint64_t max_rows,
                  bool offsets64,
                  void const* offsets,
                  std::byte* chars,
                  cudaStream_t stream)
{
  if (count == 0 || max_rows == 0) { return; }
  dim3 const grid(grid_x(max_rows), grid_y(count));
  if (offsets64) {
    string_chars_kernel<std::int64_t><<<grid, block_size, 0, stream>>>(
      ranges, count, static_cast<std::int64_t const*>(offsets), chars);
  } else {
    string_chars_kernel<std::int32_t><<<grid, block_size, 0, stream>>>(
      ranges, count, static_cast<std::int32_t const*>(offsets), chars);
  }
  GQE_CUDA_TRY(cudaGetLastError());
}

void gather_fixed(std::int64_t const* row_ids,
                  std::uint64_t n,
                  device_partition const* partitions,
                  gather_slot const* slots,
                  unsigned width,
                  void* out,
                  cudaStream_t stream)
{
  if (n == 0) { return; }
  by_width<launch_gather_fixed>(width, row_ids, n, partitions, slots, out, stream);
}

void gather_string_lengths(std::int64_t const* row_ids,
                           std::uint64_t n,
                           device_partition const* partitions,
                           gather_slot const* slots,
                           bool offsets64,
                           void* offsets,
                           cudaStream_t stream)
{
  if (n == 0) { return; }
  if (offsets64) {
    gather_string_lengths_kernel<std::int64_t><<<grid_x(n), block_size, 0, stream>>>(
      row_ids, n, partitions, slots, static_cast<std::int64_t*>(offsets));
  } else {
    gather_string_lengths_kernel<std::int32_t><<<grid_x(n), block_size, 0, stream>>>(
      row_ids, n, partitions, slots, static_cast<std::int32_t*>(offsets));
  }
  GQE_CUDA_TRY(cudaGetLastError());
}

void gather_string_chars(std::int64_t const* row_ids,
                         std::uint64_t n,
                         device_partition const* partitions,
                         gather_slot const* slots,
                         bool offsets64,
                         void const* offsets,
                         std::byte* chars,
                         cudaStream_t stream)
{
  if (n == 0) { return; }
  if (offsets64) {
    gather_string_chars_kernel<std::int64_t><<<grid_x(n), block_size, 0, stream>>>(
      row_ids, n, partitions, slots, static_cast<std::int64_t const*>(offsets), chars);
  } else {
    gather_string_chars_kernel<std::int32_t><<<grid_x(n), block_size, 0, stream>>>(
      row_ids, n, partitions, slots, static_cast<std::int32_t const*>(offsets), chars);
  }
  GQE_CUDA_TRY(cudaGetLastError());
}

void gather_validity(std::int64_t const* row_ids,
                     std::uint64_t n,
                     gather_slot const* slots,
                     std::uint32_t* mask,
                     unsigned long long* null_count,
                     cudaStream_t stream)
{
  if (n == 0) { return; }
  // Whole warps: every warp writes one mask word.
  gather_validity_kernel<<<grid_x(n), block_size, 0, stream>>>(
    row_ids, n, slots, mask, null_count);
  GQE_CUDA_TRY(cudaGetLastError());
}

}  // namespace gqe::storage::lwc
