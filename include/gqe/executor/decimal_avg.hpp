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

#pragma once

#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cmath>
#include <cstdint>
#include <memory>

namespace gqe {

namespace detail {

/** @brief The number of significant bits of a positive `value`. */
CUDF_HOST_DEVICE inline int bit_length(std::uint64_t value)
{
#ifdef __CUDA_ARCH__
  return 64 - __clzll(static_cast<long long>(value));
#else
  return 64 - __builtin_clzll(value);
#endif
}

}  // namespace detail

/** @brief The largest |sum| that `duckdb_average` accepts: 2^62. */
constexpr std::int64_t duckdb_average_sum_limit = std::int64_t{1} << 62;

/** @brief The bound of the divisor of `duckdb_average`: it is below 2^53. */
constexpr std::int64_t duckdb_average_divisor_limit = std::int64_t{1} << 53;

/**
 * @brief F22a: DuckDB 1.5.6's AVG of a DECIMAL whose scaled integers sum to `sum` over a divisor
 * `divisor` = N * 10^s: `(double)((long double)sum / (long double)divisor)` as computed on x86-64,
 * where `long double` is the x87 80-bit format. The quotient is rounded to a 64-bit significand
 * (round to nearest, ties to even), and that value is rounded again to 53 bits (ties to even).
 * The double rounding can differ from the correctly rounded quotient by one unit in the last
 * place (experiment/design/F22-DECIMAL-RANK.md); DuckDB's ranks order those values.
 *
 * Exact integer arithmetic: with a = |sum| and k = 66 + bitlen(divisor) - bitlen(a), the
 * quotient Q = floor(a * 2^k / divisor) lies in [2^65, 2^67), the remainder is the sticky bit; Q
 * is normalized to [2^65, 2^66), giving the 64-bit significand, a round bit and a sticky bit.
 * Both operands are exact in the x87 format (|sum| <= 2^62 < 2^64, divisor < 2^53), so the x87
 * division is this one correctly rounded division. a * 2^k has at most 66 + 53 bits, which fits
 * in 128 bits.
 *
 * A zero sum gives +0.0 (DuckDB: +0.0 / positive), never -0.0: the result's sign is the sum's.
 *
 * @param sum The exact sum of the scaled integers, |sum| <= 2^62 (precondition)
 * @param divisor N * 10^s, in [1, 2^53) (precondition)
 */
CUDF_HOST_DEVICE inline double duckdb_average(std::int64_t sum, std::int64_t divisor)
{
  if (sum == 0) { return 0.0; }
  bool const negative = sum < 0;
  std::uint64_t const a =
    negative ? std::uint64_t{0} - static_cast<std::uint64_t>(sum) : static_cast<std::uint64_t>(sum);
  auto const d                      = static_cast<std::uint64_t>(divisor);
  int k                             = 66 + detail::bit_length(d) - detail::bit_length(a);
  unsigned __int128 const numerator = static_cast<unsigned __int128>(a) << k;
  unsigned __int128 quotient        = numerator / d;
  bool sticky                       = numerator % d != 0;
  if ((quotient >> 66) != 0) {
    sticky = sticky || (quotient & 1) != 0;
    quotient >>= 1;
    k -= 1;
  }
  // The quotient is quotient * 2^-k (plus a sticky part), quotient in [2^65, 2^66): its top 64
  // bits are the x87 significand, bit 1 the round bit, bit 0 and the remainder the sticky bit.
  auto significand = static_cast<std::uint64_t>(quotient >> 2);
  int exponent     = 2 - k;
  bool const round = ((quotient >> 1) & 1) != 0;
  bool const rest  = (quotient & 1) != 0 || sticky;
  if (round && (rest || (significand & 1) != 0)) {
    significand += 1;
    if (significand == 0) {  // 2^64: the carry renormalizes to 2^63 * 2
      significand = std::uint64_t{1} << 63;
      exponent += 1;
    }
  }
  // The second rounding: 64 bits to the 53 of a DOUBLE, ties to even on the x87 value alone.
  std::uint64_t rounded    = significand >> 11;
  std::uint64_t const tail = significand & 0x7FF;
  exponent += 11;
  if (tail > 0x400 || (tail == 0x400 && (rounded & 1) != 0)) {
    rounded += 1;
    if (rounded == (std::uint64_t{1} << 53)) {
      rounded = std::uint64_t{1} << 52;
      exponent += 1;
    }
  }
  // Exact: rounded < 2^53 and the result lies in [2^-53, 2^62], a normal DOUBLE.
  double const magnitude = ::ldexp(static_cast<double>(rounded), exponent);
  return negative ? -magnitude : magnitude;
}

/**
 * @brief F22a `decimal_avg(sum, count, s)`: the FLOAT64 `duckdb_average(sum, count * 10^s)` of
 * every row (one kernel, `decimal_avg_kernel`). A row is NULL if its sum is NULL (DuckDB's AVG of
 * a group without non-NULL values); NULL rows are not checked.
 *
 * @param sum The exact INT64 sums of the scaled integers (checked by `decimal_checked_sum`)
 * @param count The INT64 counts of the summed values
 * @param scale s, in [0, 15]
 *
 * @throws std::logic_error If `sum` or `count` is not INT64, their sizes differ, or `scale` is
 * not in [0, 15].
 * @throws std::overflow_error If a non-NULL sum has |sum| > 2^62, a NULL or non-positive count, or
 * count * 10^s >= 2^53 (DuckDB's operands would no longer be exact DOUBLE-range integers; GQE
 * fails loudly instead of approximating).
 */
std::unique_ptr<cudf::column> decimal_avg(
  cudf::column_view const& sum,
  cudf::column_view const& count,
  std::int64_t scale,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace gqe
