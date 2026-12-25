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

/**
 * @file
 * @brief CP6: the device decoders of lightweight columns (kernels in `lightweight_decode.cu`).
 *
 * Kernel names (evidence §7): `decode_fixed_kernel<T>` (K1), `patch_exceptions_kernel<T>` (K2),
 * `string_lengths_kernel<O>` (K3), CUB `DeviceScan` ExclusiveSum (K4), `string_chars_kernel<O>`
 * (K5), `gather_fixed_kernel<T>` (K6), `gather_string_lengths_kernel<O>` (K7),
 * `gather_string_chars_kernel<O>` (K8), `gather_validity_kernel` (K9). `T` is the unsigned integer
 * of the value width, `O` the output offset type.
 */

#include <gqe/storage/lightweight_codec.hpp>

#include <cuda_runtime_api.h>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>

namespace gqe::storage::lwc {

/**
 * @brief Rows `[row_begin, row_begin + rows)` of one partition, decoded to output row `out_row`.
 *
 * `payload` is device-readable: a staged device copy, or registered host memory for a gather.
 */
struct device_partition {
  partition_header header;
  std::byte const* payload;
  std::uint64_t row_begin;
  std::uint64_t rows;
  std::uint64_t out_row;
};

/// One row group of a gathered column.
struct gather_slot {
  std::uint64_t first_partition;      ///< Index of its first `device_partition`.
  std::uint64_t partition_size;       ///< Rows per partition.
  std::uint32_t const* null_mask;     ///< Device-readable null mask, or null if it has no null.
};

/**
 * @brief K1 (+ K2): decode `count` ranges of `width`-byte values into `out`.
 *
 * @param[in] ranges Device array of ranges (none PLAIN-only is required; PLAIN decodes as a copy).
 * @param[in] max_rows The largest `rows` of a range.
 * @param[in] max_exceptions The largest ALP exception count of a range; 0 launches no K2.
 */
void decode_fixed(device_partition const* ranges,
                  std::size_t count,
                  std::uint64_t max_rows,
                  std::uint64_t max_exceptions,
                  unsigned width,
                  void* out,
                  cudaStream_t stream);

/**
 * @brief K3: the length of each row of the ranges at `offsets[out_row + i]` (offsets of `O`
 * bits), and 0 at `offsets[total_rows]`. Always launches (it writes the final entry).
 */
void string_lengths(device_partition const* ranges,
                    std::size_t count,
                    std::uint64_t max_rows,
                    std::uint64_t total_rows,
                    bool offsets64,
                    void* offsets,
                    cudaStream_t stream);

/// K4: in-place exclusive sum of `n` offsets.
void exclusive_scan_offsets(void* offsets,
                            std::uint64_t n,
                            bool offsets64,
                            cudaStream_t stream,
                            rmm::device_async_resource_ref mr);

/// K5: the characters of each row of the ranges at `chars + offsets[out_row + i]`.
void string_chars(device_partition const* ranges,
                  std::size_t count,
                  std::uint64_t max_rows,
                  bool offsets64,
                  void const* offsets,
                  std::byte* chars,
                  cudaStream_t stream);

/// K6: `out[i]` is the value of row id `row_ids[i]` (`(slot << 32) | local`).
void gather_fixed(std::int64_t const* row_ids,
                  std::uint64_t n,
                  device_partition const* partitions,
                  gather_slot const* slots,
                  unsigned width,
                  void* out,
                  cudaStream_t stream);

/// K7: `offsets[i]` is the length of row id `row_ids[i]`, and `offsets[n]` is 0.
void gather_string_lengths(std::int64_t const* row_ids,
                           std::uint64_t n,
                           device_partition const* partitions,
                           gather_slot const* slots,
                           bool offsets64,
                           void* offsets,
                           cudaStream_t stream);

/// K8: the characters of row id `row_ids[i]` at `chars + offsets[i]`.
void gather_string_chars(std::int64_t const* row_ids,
                         std::uint64_t n,
                         device_partition const* partitions,
                         gather_slot const* slots,
                         bool offsets64,
                         void const* offsets,
                         std::byte* chars,
                         cudaStream_t stream);

/**
 * @brief K9: the validity of the gathered rows as a cuDF null mask, and its null count.
 *
 * @param[out] mask `ceil(n / 32)` words (the caller zero-pads the allocation).
 * @param[out] null_count One device counter, zeroed by the caller (with its upload, no memset).
 */
void gather_validity(std::int64_t const* row_ids,
                     std::uint64_t n,
                     gather_slot const* slots,
                     std::uint32_t* mask,
                     unsigned long long* null_count,
                     cudaStream_t stream);

}  // namespace gqe::storage::lwc
