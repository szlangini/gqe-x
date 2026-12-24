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

#include "scan_positions.hpp"

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <limits>
#include <cstdint>

namespace gqe::storage::detail {

namespace {

using scan_planning::scan_segment;

constexpr int block_size = 256;

/// Blocks for a grid-stride loop over `n` elements, bounded by the grid limit.
[[nodiscard]] int grid_size(std::int64_t n)
{
  auto const blocks = (n + block_size - 1) / block_size;
  return static_cast<int>(std::clamp<std::int64_t>(blocks, 1, 65'535));
}

__global__ void positions_to_row_ids_kernel(std::int32_t const* positions,
                                            std::int64_t n,
                                            scan_segment const* segments,
                                            std::int32_t num_segments,
                                            std::int64_t* row_ids)
{
  auto const stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    row_ids[i] = scan_planning::position_to_row_id(segments, num_segments, positions[i]);
  }
}

__global__ void row_ids_to_positions_kernel(std::int64_t const* row_ids,
                                            std::int64_t n,
                                            scan_segment const* segments,
                                            std::int32_t num_segments,
                                            std::int32_t* positions)
{
  auto const stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    positions[i] = static_cast<std::int32_t>(
      scan_planning::row_id_to_position(segments, num_segments, row_ids[i]));
  }
}

__global__ void slot_bounds_kernel(std::int64_t const* row_ids,
                                   std::int64_t n,
                                   std::int32_t num_slots,
                                   std::int32_t* bounds)
{
  auto const stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  auto const count  = static_cast<std::int64_t>(num_slots) + 1;
  for (auto slot = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; slot < count;
       slot += stride) {
    // The first row id at or after the slot's first possible row id.
    auto const key    = scan_planning::make_row_id(static_cast<std::int32_t>(slot), 0);
    std::int64_t low  = 0;
    std::int64_t high = n;
    while (low < high) {
      auto const middle = low + (high - low) / 2;
      if (row_ids[middle] < key) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    bounds[slot] = static_cast<std::int32_t>(low);
  }
}

__global__ void local_rows_kernel(std::int64_t const* row_ids, std::int64_t n, std::int32_t* rows)
{
  auto const stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    rows[i] = scan_planning::row_id_local(row_ids[i]);
  }
}

/// The segment table on the device, uploaded on `stream`.
[[nodiscard]] rmm::device_uvector<scan_segment> upload_segments(
  std::span<scan_segment const> segments,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<scan_segment> device_segments(segments.size(), stream, mr);
  if (!segments.empty()) {
    GQE_CUDA_TRY(cudaMemcpyAsync(device_segments.data(),
                                 segments.data(),
                                 segments.size_bytes(),
                                 cudaMemcpyHostToDevice,
                                 stream.get()));
  }
  return device_segments;
}

}  // namespace

std::unique_ptr<cudf::column> scan_positions_to_row_ids(
  cudf::column_view positions,
  std::span<scan_segment const> segments,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(positions.type().id() == cudf::type_id::INT32 && !positions.has_nulls(),
              "scan_positions_to_row_ids: positions must be INT32 without nulls");
  auto const n = positions.size();
  auto row_ids = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  if (n == 0) { return row_ids; }
  GQE_EXPECTS(!segments.empty(), "scan_positions_to_row_ids: positions need segments");
  auto const device_segments = upload_segments(segments, stream, mr);
  positions_to_row_ids_kernel<<<grid_size(n), block_size, 0, stream.get()>>>(
    positions.data<std::int32_t>(),
    n,
    device_segments.data(),
    static_cast<std::int32_t>(segments.size()),
    row_ids->mutable_view().data<std::int64_t>());
  GQE_CUDA_TRY(cudaGetLastError());
  // The segment table is freed in stream order after the kernel.
  return row_ids;
}

std::unique_ptr<cudf::column> scan_row_ids_to_positions(
  cudf::column_view row_ids,
  std::span<scan_segment const> segments,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(row_ids.type().id() == cudf::type_id::INT64 && !row_ids.has_nulls(),
              "scan_row_ids_to_positions: row ids must be INT64 without nulls");
  auto const n   = row_ids.size();
  auto positions = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  if (n == 0) { return positions; }
  GQE_EXPECTS(!segments.empty(), "scan_row_ids_to_positions: row ids need segments");
  auto const device_segments = upload_segments(segments, stream, mr);
  row_ids_to_positions_kernel<<<grid_size(n), block_size, 0, stream.get()>>>(
    row_ids.data<std::int64_t>(),
    n,
    device_segments.data(),
    static_cast<std::int32_t>(segments.size()),
    positions->mutable_view().data<std::int32_t>());
  GQE_CUDA_TRY(cudaGetLastError());
  return positions;
}

std::unique_ptr<cudf::column> scan_slot_bounds(cudf::column_view row_ids,
                                               std::int32_t num_slots,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(row_ids.type().id() == cudf::type_id::INT64 && !row_ids.has_nulls(),
              "scan_slot_bounds: row ids must be INT64 without nulls");
  GQE_EXPECTS(num_slots >= 0 && num_slots < std::numeric_limits<cudf::size_type>::max(),
              "scan_slot_bounds: num_slots + 1 must fit a cuDF column");
  auto bounds = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                          num_slots + 1,
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  slot_bounds_kernel<<<grid_size(num_slots + 1), block_size, 0, stream.get()>>>(
    row_ids.data<std::int64_t>(),
    row_ids.size(),
    num_slots,
    bounds->mutable_view().data<std::int32_t>());
  GQE_CUDA_TRY(cudaGetLastError());
  return bounds;
}

std::unique_ptr<cudf::column> scan_local_rows(cudf::column_view row_ids,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(row_ids.type().id() == cudf::type_id::INT64 && !row_ids.has_nulls(),
              "scan_local_rows: row ids must be INT64 without nulls");
  auto const n = row_ids.size();
  auto rows    = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  if (n == 0) { return rows; }
  local_rows_kernel<<<grid_size(n), block_size, 0, stream.get()>>>(
    row_ids.data<std::int64_t>(), n, rows->mutable_view().data<std::int32_t>());
  GQE_CUDA_TRY(cudaGetLastError());
  return rows;
}

}  // namespace gqe::storage::detail
