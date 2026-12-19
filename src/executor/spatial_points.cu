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

// Compiled with -fmad=false (src/CMakeLists.txt): no multiply-add of this file is fused. The
// arithmetic of `point_distance` uses the round-to-nearest intrinsics as well.

#include <gqe/executor/spatial_points.hpp>

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/error.hpp>
#include <rmm/device_scalar.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gqe::spatial {

namespace detail {

constexpr int spatial_point_block_size = 256;

/**
 * @brief One thread per row: decodes the L3 text of the row (NULL rows are skipped), ORs the
 * decode error bits of the rows that are not a 2D POINT into `error`, and writes the value of
 * `Function` and its validity (one warp ballot per 32 rows, when `output_mask` is not null; the
 * NULL rows of the warp are added to `nulls`). `check` writes nothing but the error bits.
 */
template <point_function Function>
__global__ void spatial_point_kernel(cudf::column_device_view const input,
                                     point constant,
                                     double limit,
                                     double* doubles,
                                     bool* bools,
                                     cudf::bitmask_type* output_mask,
                                     int* error,
                                     int* nulls)
{
  auto const row    = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const size   = static_cast<std::int64_t>(input.size());
  bool const inside = row < size;
  bool const present =
    inside && input.is_valid(static_cast<cudf::size_type>(row));
  point p{0.0, 0.0, true};
  int status = decoded;
  if (present) {
    auto const text = input.element<cudf::string_view>(static_cast<cudf::size_type>(row));
    status          = decode_l3_point(text.data(), text.size_bytes(), p);
    if (status != decoded) { atomicOr(error, status); }
  }
  bool valid = present && status == decoded;
  if constexpr (Function == point_function::x || Function == point_function::y) {
    valid = valid && !p.empty;  // DuckDB: ST_X and ST_Y of POINT EMPTY are NULL
  }
  if (output_mask != nullptr) {
    // The block size is a multiple of 32, so a warp covers the 32 rows of one mask word; the
    // whole warp reaches the ballot (rows past the end vote false).
    auto const word      = __ballot_sync(0xFFFF'FFFFu, valid);
    auto const first_row = row - static_cast<std::int64_t>(threadIdx.x % 32);
    if (threadIdx.x % 32 == 0 && first_row < size) {
      output_mask[row / 32] = word;
      auto const rows = static_cast<int>(size - first_row < 32 ? size - first_row : 32);
      int const invalid = rows - __popc(word);
      if (invalid != 0) { atomicAdd(nulls, invalid); }
    }
  }
  if (!inside) { return; }
  if constexpr (Function == point_function::x) {
    doubles[row] = valid ? p.x : 0.0;
  } else if constexpr (Function == point_function::y) {
    doubles[row] = valid ? p.y : 0.0;
  } else if constexpr (Function == point_function::distance) {
    doubles[row] = valid ? st_distance(p, constant) : 0.0;
  } else if constexpr (Function == point_function::dwithin) {
    bools[row] = valid && st_dwithin(p, constant, limit);
  }
}

template <point_function Function>
void launch(cudf::column_device_view const& input,
            point constant,
            double limit,
            double* doubles,
            bool* bools,
            cudf::bitmask_type* output_mask,
            int* error,
            int* nulls,
            cuda::stream_ref stream)
{
  // One block also for an empty input: the kernel always runs once (evidence kinds st_point_*).
  auto const blocks = std::max<std::int64_t>(
    1,
    (static_cast<std::int64_t>(input.size()) + spatial_point_block_size - 1) /
      spatial_point_block_size);
  spatial_point_kernel<Function>
    <<<static_cast<unsigned int>(blocks), spatial_point_block_size, 0, stream.get()>>>(
      input, constant, limit, doubles, bools, output_mask, error, nulls);
}

}  // namespace detail

std::unique_ptr<cudf::column> spatial_point_function(cudf::column_view const& input,
                                                     point_function function,
                                                     point constant,
                                                     double limit,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::STRING,
              "The spatial point functions expect the STRING text of a geometry, not " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
  auto const size = input.size();
  // ST_X and ST_Y are NULL for POINT EMPTY: always a mask. The others are NULL only for NULL.
  bool const coordinate = function == point_function::x || function == point_function::y;
  bool const masked     = coordinate || input.nullable();
  std::unique_ptr<cudf::column> output;
  if (function != point_function::check) {
    output = cudf::make_numeric_column(
      cudf::data_type{function == point_function::dwithin ? cudf::type_id::BOOL8
                                                          : cudf::type_id::FLOAT64},
      size,
      masked ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED,
      stream,
      mr);
  }
  auto const d_input = cudf::column_device_view::create(input, stream);
  int const no_error = decoded;
  rmm::device_scalar<int> error(no_error, stream, cudf::get_current_device_resource_ref());
  // The NULL rows of the output, counted by the kernel (rows < 2^31: cudf::size_type).
  int const no_nulls = 0;
  rmm::device_scalar<int> nulls(no_nulls, stream, cudf::get_current_device_resource_ref());
  double* doubles                 = nullptr;
  bool* bools                     = nullptr;
  cudf::bitmask_type* output_mask = nullptr;
  if (output != nullptr) {
    auto view = output->mutable_view();
    if (function == point_function::dwithin) {
      bools = view.data<bool>();
    } else {
      doubles = view.data<double>();
    }
    if (masked) { output_mask = view.null_mask(); }
  }
  switch (function) {
    case point_function::check:
      detail::launch<point_function::check>(
        *d_input, constant, limit, doubles, bools, output_mask, error.data(), nulls.data(), stream);
      break;
    case point_function::x:
      detail::launch<point_function::x>(
        *d_input, constant, limit, doubles, bools, output_mask, error.data(), nulls.data(), stream);
      break;
    case point_function::y:
      detail::launch<point_function::y>(
        *d_input, constant, limit, doubles, bools, output_mask, error.data(), nulls.data(), stream);
      break;
    case point_function::distance:
      detail::launch<point_function::distance>(
        *d_input, constant, limit, doubles, bools, output_mask, error.data(), nulls.data(), stream);
      break;
    case point_function::dwithin:
      detail::launch<point_function::dwithin>(
        *d_input, constant, limit, doubles, bools, output_mask, error.data(), nulls.data(), stream);
      break;
  }
  CUDF_CHECK_CUDA(stream.get());
  int const failed = error.value(stream);
  if (failed != decoded) {
    std::string reasons;
    if ((failed & invalid_escape) != 0) { reasons += " an invalid \\x escape;"; }
    if ((failed & non_ascii) != 0) { reasons += " a byte above 0x7F;"; }
    if ((failed & not_a_2d_point) != 0) {
      reasons += " a WKB value that is not 21 bytes of byte order 0 or 1 and type 1;";
    }
    reasons.pop_back();
    throw std::invalid_argument(
      "GQE supports only 2D POINT geometries (the rule-L3 text of their WKB), not a value with" +
      reasons);
  }
  if (function == point_function::check) {
    return std::make_unique<cudf::column>(input, stream, mr);
  }
  if (masked) { output->set_null_count(nulls.value(stream)); }
  return output;
}

}  // namespace gqe::spatial
