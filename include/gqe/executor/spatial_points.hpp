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

#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <cstring>
#include <memory>

/**
 * Spatial S0/S1 (experiment/design/SPATIAL-DESIGN.md, gqe-cli `spatial.rs`): DuckDB spatial's
 * point functions over a geometry that GQE carries as the loader's rule-L3 text of its WKB.
 *
 * The functions below are shared by the GPU kernels (`spatial_points.cu`) and the host (the
 * Substrait parser decodes a constant point; the unit tests compare with DuckDB). The arithmetic
 * is IEEE double precision with every operation rounded on its own: on the device the
 * `__dsub_rn`, `__dmul_rn`, `__dadd_rn` and `__dsqrt_rn` intrinsics, which the compiler never
 * contracts into a fused multiply-add (CUDA math API, "note_nofma"); `spatial_points.cu` is also
 * compiled with `-fmad=false`. On the host the plain operators, compiled with
 * `-ffp-contract=off` where these functions compute (the unit test). DuckDB 1.5.6 (sgl
 * `vertex_distance`) computes `sqrt(dx * dx + dy * dy)` without fused multiply-add; a fused
 * multiply-add changes some distances (5 of the 37 DuckDB samples of the unit test).
 */
namespace gqe::spatial {

/** @brief The size of a 2D POINT in WKB: byte order, type, x, y. */
constexpr int point_wkb_size = 21;

/** @brief The bits of DuckDB's NaN coordinates of POINT EMPTY. */
constexpr std::uint64_t empty_coordinate_bits = 0x7FF8'0000'0000'0000ULL;

/** @brief The outcome of decoding one L3 text (bits, OR-ed over rows by the kernels). */
enum decode_status : int {
  decoded        = 0,
  invalid_escape = 1,  // `\` not followed by `x` and two hex digits (DuckDB's cast fails too)
  non_ascii      = 2,  // a byte above 0x7F (DuckDB's cast fails too)
  not_a_2d_point = 4,  // not 21 bytes, byte order not 0/1, or type not 1 (POINT)
};

/** @brief A decoded 2D point; `empty` for POINT EMPTY (both coordinates NaN). */
struct point {
  double x;
  double y;
  bool empty;
};

/** @brief `bits` as a double. */
CUDF_HOST_DEVICE inline double double_from_bits(std::uint64_t bits)
{
#ifdef __CUDA_ARCH__
  return __longlong_as_double(static_cast<long long>(bits));
#else
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
#endif
}

/** @brief The value of a hex digit (either case), or -1. */
CUDF_HOST_DEVICE inline int hex_digit(unsigned char c)
{
  if (c >= '0' && c <= '9') { return c - '0'; }
  if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
  if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
  return -1;
}

/** @brief The unsigned integer of `bytes` bytes at `at` of `wkb`, big or little endian. */
CUDF_HOST_DEVICE inline std::uint64_t wkb_word(unsigned char const* wkb, int at, int bytes, bool big)
{
  std::uint64_t value = 0;
  for (int k = 0; k < bytes; ++k) {
    value = (value << 8) | (big ? wkb[at + k] : wkb[at + bytes - 1 - k]);
  }
  return value;
}

/**
 * @brief Decodes the rule-L3 text of one 2D POINT WKB value (DuckDB's VARCHAR to BLOB cast: `\x`
 * and two hex digits is one byte, another `\` is an error, any other ASCII byte stands for itself,
 * a byte above 0x7F is an error) and its WKB: exactly 21 bytes, byte order 0 (big endian) or 1
 * (little endian), type 1; POINT EMPTY if both coordinates are NaN (any payload).
 *
 * @param text The L3 text
 * @param size Its size in bytes
 * @param out The point, if the status is `decoded`
 * @return `decoded` or the error bit
 */
CUDF_HOST_DEVICE inline int decode_l3_point(char const* text, std::int64_t size, point& out)
{
  unsigned char wkb[point_wkb_size];
  int n = 0;
  for (std::int64_t i = 0; i < size;) {
    auto const c = static_cast<unsigned char>(text[i]);
    unsigned char byte;
    if (c == '\\') {
      // DuckDB requires the three characters after `\` (`i + 3 < size`).
      if (i + 3 >= size || text[i + 1] != 'x') { return invalid_escape; }
      int const high = hex_digit(static_cast<unsigned char>(text[i + 2]));
      int const low  = hex_digit(static_cast<unsigned char>(text[i + 3]));
      if (high < 0 || low < 0) { return invalid_escape; }
      byte = static_cast<unsigned char>(high * 16 + low);
      i += 4;
    } else if (c <= 0x7F) {
      byte = c;
      i += 1;
    } else {
      return non_ascii;
    }
    if (n == point_wkb_size) { return not_a_2d_point; }
    wkb[n++] = byte;
  }
  if (n != point_wkb_size || wkb[0] > 1) { return not_a_2d_point; }
  bool const big = wkb[0] == 0;
  if (wkb_word(wkb, 1, 4, big) != 1) { return not_a_2d_point; }
  out.x     = double_from_bits(wkb_word(wkb, 5, 8, big));
  out.y     = double_from_bits(wkb_word(wkb, 13, 8, big));
  out.empty = out.x != out.x && out.y != out.y;
  return decoded;
}

/** @brief `a - b`, rounded to nearest even. */
CUDF_HOST_DEVICE inline double sub_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dsub_rn(a, b);
#else
  return a - b;
#endif
}

/** @brief `a * b`, rounded to nearest even, never fused with an addition. */
CUDF_HOST_DEVICE inline double mul_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

/** @brief `a + b`, rounded to nearest even. */
CUDF_HOST_DEVICE inline double add_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

/** @brief The correctly rounded square root. */
CUDF_HOST_DEVICE inline double sqrt_rn(double a)
{
#ifdef __CUDA_ARCH__
  return __dsqrt_rn(a);
#else
  return __builtin_sqrt(a);
#endif
}

/**
 * @brief DuckDB's `ST_Distance` of two non-empty points: `sqrt(dx * dx + dy * dy)` with
 * `dx = a.x - b.x`, `dy = a.y - b.y`. DuckDB keeps the smallest distance starting from +infinity
 * with `!(d < best) ? best : d` (sgl `distance_result`), so a NaN distance is +infinity.
 */
CUDF_HOST_DEVICE inline double point_distance(point const& a, point const& b)
{
  double const dx       = sub_rn(a.x, b.x);
  double const dy       = sub_rn(a.y, b.y);
  double const d        = sqrt_rn(add_rn(mul_rn(dx, dx), mul_rn(dy, dy)));
  double const infinity = double_from_bits(0x7FF0'0000'0000'0000ULL);
  return d < infinity ? d : infinity;
}

/** @brief DuckDB's `ST_Distance` of two points: 0.0 if either is empty. */
CUDF_HOST_DEVICE inline double st_distance(point const& a, point const& b)
{
  return (a.empty || b.empty) ? 0.0 : point_distance(a, b);
}

/** @brief DuckDB's `ST_DWithin` of two points: false if either is empty. */
CUDF_HOST_DEVICE inline bool st_dwithin(point const& a, point const& b, double limit)
{
  return !(a.empty || b.empty) && point_distance(a, b) <= limit;
}

/** @brief The point functions of `spatial_point_function`. */
enum class point_function : int {
  check,     // ST_GeomFromWKB: the input, checked
  x,         // ST_X
  y,         // ST_Y
  distance,  // ST_Distance to a constant point
  dwithin,   // ST_DWithin of a constant point and distance
};

/**
 * @brief Evaluates a point function over a STRING column of L3 texts on the GPU.
 *
 * NULL rows give NULL; `x` and `y` also give NULL for POINT EMPTY. `check` returns a copy of the
 * input (STRING), `x`, `y` and `distance` FLOAT64, `dwithin` BOOL8. Any non-NULL row that is not
 * the L3 text of a 2D POINT fails the call (`std::invalid_argument`). Strings of either offset
 * width (32 or 64 bits) are read through cuDF's offset normalization, so a column above 2^31
 * bytes is read as such. One kernel launch (`detail::spatial_point_kernel`), at least one block
 * also for an empty input; the kernel also counts the NULL rows of the result.
 *
 * @param input The STRING column
 * @param function The function
 * @param constant The constant point of `distance` and `dwithin`
 * @param limit The distance of `dwithin`
 */
std::unique_ptr<cudf::column> spatial_point_function(
  cudf::column_view const& input,
  point_function function,
  point constant,
  double limit,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace gqe::spatial
