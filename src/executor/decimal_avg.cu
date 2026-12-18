/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/executor/decimal_avg.hpp>

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_scalar.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gqe {

namespace detail {

/** @brief The error bits of `decimal_avg_kernel`. */
enum decimal_avg_error : int {
  sum_beyond_limit = 1,  // |sum| > 2^62
  count_outside    = 2,  // count <= 0, or count * 10^s >= 2^53
  null_count       = 4,  // a NULL count next to a non-NULL sum
};

constexpr int decimal_avg_block_size = 256;

/**
 * @brief One thread per row: `duckdb_average(sum, count * factor)` of the non-NULL sums, the
 * validity of the sums as the output's null mask (one warp ballot per 32 rows, when `output_mask`
 * is not null), and the error bits of the rows outside the exact range.
 *
 * `max_count` = floor((2^53 - 1) / factor): count * factor < 2^53 iff count <= max_count.
 */
__global__ void decimal_avg_kernel(std::int64_t const* sums,
                                   cudf::bitmask_type const* sum_mask,
                                   cudf::size_type sum_offset,
                                   std::int64_t const* counts,
                                   cudf::bitmask_type const* count_mask,
                                   cudf::size_type count_offset,
                                   cudf::size_type size,
                                   std::int64_t factor,
                                   std::int64_t max_count,
                                   double* output,
                                   cudf::bitmask_type* output_mask,
                                   int* error)
{
  auto const row    = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const inside = row < size;
  bool const valid =
    inside && (sum_mask == nullptr ||
               cudf::bit_is_set(sum_mask, static_cast<cudf::size_type>(row) + sum_offset));
  if (output_mask != nullptr) {
    // The block size is a multiple of 32, so a warp covers the 32 rows of one mask word; the
    // whole warp reaches the ballot (rows past the end vote false).
    auto const word      = __ballot_sync(0xFFFF'FFFFu, valid);
    auto const first_row = row - static_cast<std::int64_t>(threadIdx.x % 32);
    if (threadIdx.x % 32 == 0 && first_row < size) { output_mask[row / 32] = word; }
  }
  if (!inside) { return; }
  if (!valid) {
    output[row] = 0.0;
    return;
  }
  auto const sum   = sums[row];
  auto const count = counts[row];
  int failed       = 0;
  if (count_mask != nullptr &&
      !cudf::bit_is_set(count_mask, static_cast<cudf::size_type>(row) + count_offset)) {
    failed |= null_count;
  } else if (count <= 0 || count > max_count) {
    failed |= count_outside;
  }
  if (sum > duckdb_average_sum_limit || sum < -duckdb_average_sum_limit) {
    failed |= sum_beyond_limit;
  }
  if (failed != 0) {
    atomicOr(error, failed);
    output[row] = 0.0;
    return;
  }
  output[row] = duckdb_average(sum, count * factor);
}

}  // namespace detail

std::unique_ptr<cudf::column> decimal_avg(cudf::column_view const& sum,
                                          cudf::column_view const& count,
                                          std::int64_t scale,
                                          cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr)
{
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  GQE_EXPECTS(sum.type() == int64 && count.type() == int64,
              "decimal_avg() expects a BIGINT sum and count, not " +
                gqe::utility::data_type_to_string(sum.type()) + " and " +
                gqe::utility::data_type_to_string(count.type()),
              std::logic_error);
  GQE_EXPECTS(sum.size() == count.size(),
              "decimal_avg() expects a sum and a count of the same size, not " +
                std::to_string(sum.size()) + " and " + std::to_string(count.size()),
              std::logic_error);
  GQE_EXPECTS(scale >= 0 && scale <= 15,
              "decimal_avg() supports the scales 0 to 15, not " + std::to_string(scale),
              std::logic_error);
  std::int64_t factor = 1;
  for (std::int64_t i = 0; i < scale; ++i) {
    factor *= 10;
  }
  std::int64_t const max_count = (duckdb_average_divisor_limit - 1) / factor;

  auto const size = sum.size();
  auto output     = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT64},
    size,
    sum.nullable() ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED,
    stream,
    mr);
  int const no_error = 0;
  rmm::device_scalar<int> error(no_error, stream, cudf::get_current_device_resource_ref());
  // One block also for an empty input: the kernel always runs once (evidence kind decimal_avg).
  auto const blocks =
    std::max<std::int64_t>(1,
                           (static_cast<std::int64_t>(size) + detail::decimal_avg_block_size - 1) /
                             detail::decimal_avg_block_size);
  auto output_view = output->mutable_view();
  detail::decimal_avg_kernel<<<static_cast<unsigned int>(blocks),
                               detail::decimal_avg_block_size,
                               0,
                               stream.get()>>>(sum.data<std::int64_t>(),
                                               sum.null_mask(),
                                               sum.offset(),
                                               count.data<std::int64_t>(),
                                               count.null_mask(),
                                               count.offset(),
                                               size,
                                               factor,
                                               max_count,
                                               output_view.data<double>(),
                                               sum.nullable() ? output_view.null_mask() : nullptr,
                                               error.data());
  CUDF_CHECK_CUDA(stream.get());
  if (sum.nullable()) { output->set_null_count(sum.null_count()); }
  int const failed = error.value(stream);
  if (failed != 0) {
    std::string reasons;
    if ((failed & detail::sum_beyond_limit) != 0) { reasons += " a sum beyond 2^62 scaled units;"; }
    if ((failed & detail::count_outside) != 0) {
      reasons += " a count outside [1, " + std::to_string(max_count) + "] (count * 10^" +
                 std::to_string(scale) + " must be below 2^53);";
    }
    if ((failed & detail::null_count) != 0) { reasons += " a NULL count;"; }
    reasons.pop_back();
    throw std::overflow_error(
      "decimal_avg(): a DECIMAL average outside the exact range of DuckDB's long double "
      "division:" +
      reasons);
  }
  return output;
}

}  // namespace gqe
