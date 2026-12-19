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

/*
 * Spatial T and S2b (experiment/design/SPATIAL-T-INTERVAL.md, gqe-cli `intervals.rs` and
 * `spatial.rs`), SpatialBench q03 and q10, against DuckDB 1.5.6 (spatial 04270fe).
 *
 * Intervals. DuckDB's TIMESTAMP `a - b` is the interval (0 months, Δ / DAY days, Δ % DAY micros)
 * of the INT64 Δ = a - b ("Timestamp difference is out of bounds" if it overflows). Its AVG
 * (avg.cpp:181-212) of n rows with the days summing to D and the micros to U is (D / n days,
 * U / n + U % n + (D % n) * DAY / n micros), NULL for n = 0; DuckDB sums the days as INT32
 * ("Overflow in addition of INT32"). DuckDB orders intervals by their normalization (micros
 * carried into days, days into 30-day months), lexicographically, and its client receives
 * Interval::GetMicro (a Duration(Microsecond)). GQE carries an interval as the INT64
 * E = m * K1 + d * K2 + u of the normalization (m, d, u), K2 = 2 DAY, K1 = 120 DAY: |u| < DAY and
 * |d| <= 29, so the integer order of E is DuckDB's order. Class-B limits (GQE fails where DuckDB
 * returns a value): |m| > `max_months` (about 74,000 years); positive days above INT32 or
 * negative days below it (DuckDB fails only if its order of additions overflows); more than
 * `max_count` rows in a group.
 *
 * Polygon distance. DuckDB's ST_DWithin(point, constant POLYGON, constant r) is sgl's
 * `distance_point_polyg` <= r: outside the shell the distance to the shell's segments; inside,
 * the distance to the first hole whose ring does not leave the point outside; otherwise (inside,
 * on the shell) 0. A segment distance is sgl's `vertex_segment_distance` and the ring test sgl's
 * `raycast_fast`, each operation rounded on its own (no fused multiply-add). POINT EMPTY is false,
 * NULL is NULL.
 */

#include <gqe/executor/spatial_points.hpp>

#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace gqe::temporal {

/** @brief Microseconds per day. */
constexpr std::int64_t micros_per_day = 86'400'000'000;
/** @brief The weights of the order encoding: K2 per day, K1 per 30-day month. */
constexpr std::int64_t day_weight   = 2 * micros_per_day;
constexpr std::int64_t month_weight = 120 * micros_per_day;
/** @brief The months of an encodable normalization. */
constexpr std::int64_t max_months =
  (std::numeric_limits<std::int64_t>::max() - 30 * day_weight) / month_weight;
/** @brief The rows of a group whose micros sum fits INT64 in every order (|u| < DAY). */
constexpr std::int64_t max_count = std::numeric_limits<std::int64_t>::max() / (micros_per_day - 1);

/** @brief The part of a difference of `timestamp_difference` (gqe-cli `intervals.rs`). */
enum class difference_part : int {
  days          = 0,  // Δ / DAY
  micros        = 1,  // Δ % DAY
  positive_days = 2,  // max(days, 0)
  negative_days = 3,  // min(days, 0)
  encoded       = 4,  // E
};

/** @brief The error bits of the interval kernels. */
enum interval_error : int {
  difference_out_of_bounds = 1,  // a - b overflows INT64
  beyond_encoding          = 2,  // |m| > max_months
  int32_days               = 4,  // P > INT32 max or N < INT32 min
  too_many_rows            = 8,  // n > max_count
};

/** @brief The floor of `a / b` for b > 0, without overflow for every INT64 `a`. */
CUDF_HOST_DEVICE inline std::int64_t floor_div(std::int64_t a, std::int64_t b)
{
  std::int64_t q = a / b;
  if ((a % b) < 0) { --q; }
  return q;
}

/**
 * @brief E of the interval (0, days, micros), or `beyond_encoding` in `error` (then 0).
 * `|days| < 2^62` and `|micros| < 2^62`.
 */
CUDF_HOST_DEVICE inline std::int64_t encode_interval(std::int64_t days,
                                                     std::int64_t micros,
                                                     int& error)
{
  std::int64_t const carry = micros / micros_per_day;
  std::int64_t const u     = micros - carry * micros_per_day;
  days += carry;
  std::int64_t const m = days / 30;
  std::int64_t const d = days - m * 30;
  if (m > max_months || m < -max_months) {
    error |= beyond_encoding;
    return 0;
  }
  return m * month_weight + d * day_weight + u;
}

/**
 * @brief Interval::GetMicro of the interval with encoding `e`: m is the nearest multiple of K1
 * (the rest lies in (-59 DAY, 59 DAY), K1 / 2 = 60 DAY), d the nearest multiple of K2 of the rest
 * (u in (-DAY, DAY), K2 / 2 = DAY). m comes from the truncating quotient and remainder (|r| < K1,
 * then corrected to [-K1 / 2, K1 / 2)), so no intermediate leaves INT64 for any encoding (a floor
 * quotient times K1 would: -26,687,971 days, Codex review r1).
 */
CUDF_HOST_DEVICE inline std::int64_t interval_folded_micros(std::int64_t e)
{
  std::int64_t m = e / month_weight;
  std::int64_t r = e % month_weight;
  if (r >= month_weight / 2) {
    m += 1;
    r -= month_weight;
  } else if (r < -(month_weight / 2)) {
    m -= 1;
    r += month_weight;
  }
  std::int64_t const d = floor_div(r + micros_per_day, day_weight);
  std::int64_t const u = r - d * day_weight;
  return (30 * m + d) * micros_per_day + u;
}

/**
 * @brief E of DuckDB's AVG of differences whose positive days sum to `p`, negative days to `n`,
 * micros to `u` over `count` > 0 rows; errors in `error`.
 */
CUDF_HOST_DEVICE inline std::int64_t interval_average_of(
  std::int64_t p, std::int64_t n, std::int64_t u, std::int64_t count, int& error)
{
  if (p > std::numeric_limits<std::int32_t>::max() ||
      n < std::numeric_limits<std::int32_t>::min()) {
    error |= int32_days;
    return 0;
  }
  if (count > max_count || count <= 0) {
    error |= too_many_rows;
    return 0;
  }
  std::int64_t const days_sum  = p + n;
  std::int64_t const days      = days_sum / count;
  std::int64_t const remainder = (days_sum % count) * micros_per_day;
  std::int64_t const micros    = u / count + u % count + remainder / count;
  return encode_interval(days, micros, error);
}

/**
 * @brief The part `part` of DuckDB's `a - b` of every row of two INT64 (TIMESTAMP microseconds,
 * rule L2) columns, NULL if either is NULL (one kernel, `ts_diff_kernel`).
 *
 * @throw std::overflow_error "Timestamp difference is out of bounds" if a difference overflows
 * INT64; for `encoded`, if a difference is beyond the encoding (class B)
 * @throw std::logic_error For other types or sizes
 */
std::unique_ptr<cudf::column> timestamp_difference(
  cudf::column_view const& a,
  cudf::column_view const& b,
  difference_part part,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief E of DuckDB's AVG of the differences of every group from the INT64 sums of their
 * positive days, negative days and micros and their count; NULL if a sum is NULL or the count is
 * 0 or NULL (one kernel, `interval_avg_kernel`).
 *
 * @throw std::overflow_error "Overflow in addition of INT32" if the positive days exceed INT32 or
 * the negative days fall below it; for a count above `max_count` ("AVG of an INTERVAL"); for an
 * average beyond the encoding ("INTERVAL")
 */
std::unique_ptr<cudf::column> interval_average(
  cudf::column_view const& positive_days,
  cudf::column_view const& negative_days,
  cudf::column_view const& micros,
  cudf::column_view const& count,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief The DURATION_MICROSECONDS Interval::GetMicro of every encoded interval, NULL for NULL
 * (one kernel, `interval_micros_kernel`; the data of a NULL row is not read).
 */
std::unique_ptr<cudf::column> interval_micros(
  cudf::column_view const& encoded,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace gqe::temporal

namespace gqe::spatial {

/** @brief The rings and vertices of a constant POLYGON (gqe-cli `spatial.rs`). */
constexpr int max_polygon_rings    = 16;
constexpr int max_polygon_vertices = 64;

/**
 * @brief A constant POLYGON: ring k holds the vertices [ring_ends[k - 1], ring_ends[k]) (from 0
 * for k = 0) of `x` and `y`; ring 0 is the shell. Every ring is closed with at least 4 vertices.
 */
struct constant_polygon {
  std::vector<std::int32_t> ring_ends;
  std::vector<double> x;
  std::vector<double> y;
};

/** @brief `a / b`, rounded to nearest even. */
CUDF_HOST_DEVICE inline double div_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __ddiv_rn(a, b);
#else
  return a / b;
#endif
}

/** @brief The sign of sgl's `orient2d_fast(p, q, r)`. */
CUDF_HOST_DEVICE inline int orient_sign(
  double px, double py, double qx, double qy, double rx, double ry)
{
  double const det = sub_rn(mul_rn(sub_rn(px, rx), sub_rn(qy, ry)),
                            mul_rn(sub_rn(py, ry), sub_rn(qx, rx)));
  return (det > 0.0) - (det < 0.0);
}

/** @brief sgl's `raycast_fast` of the segment prev-next and the vertex v: 0, 1 (a crossing) or 2
 * (the boundary). */
CUDF_HOST_DEVICE inline int raycast(
  double prev_x, double prev_y, double next_x, double next_y, double vx, double vy)
{
  if (prev_x < vx && next_x < vx) { return 0; }
  if (next_x == vx && next_y == vy) { return 2; }
  if (prev_y == vy && next_y == vy) {
    double const lo = prev_x > next_x ? next_x : prev_x;
    double const hi = prev_x > next_x ? prev_x : next_x;
    return (lo <= vx && vx <= hi) ? 2 : 0;
  }
  if ((prev_y > vy && next_y <= vy) || (next_y > vy && prev_y <= vy)) {
    int side = orient_sign(prev_x, prev_y, next_x, next_y, vx, vy);
    if (side == 0) { return 2; }
    if (next_y < prev_y) { side = -side; }
    if (side > 0) { return 1; }
  }
  return 0;
}

/** @brief sgl's `vertex_in_ring` of the ring [begin, end): 0 exterior, 1 interior, 2 boundary. */
CUDF_HOST_DEVICE inline int in_ring(
  double vx, double vy, double const* x, double const* y, int begin, int end)
{
  unsigned crossings = 0;
  for (int i = begin + 1; i < end; ++i) {
    int const r = raycast(x[i - 1], y[i - 1], x[i], y[i], vx, vy);
    if (r == 2) { return 2; }
    crossings += static_cast<unsigned>(r);
  }
  return static_cast<int>(crossings % 2);
}

/** @brief sgl's `vertex_segment_distance` of p and the segment v-w. */
CUDF_HOST_DEVICE inline double segment_distance(
  double px, double py, double vx, double vy, double wx, double wy)
{
  double const dx = sub_rn(vx, wx);
  double const dy = sub_rn(vy, wy);
  double const l2 = add_rn(mul_rn(dx, dx), mul_rn(dy, dy));
  if (l2 == 0.0) {
    double const a = sub_rn(px, vx);
    double const b = sub_rn(py, vy);
    return sqrt_rn(add_rn(mul_rn(a, a), mul_rn(b, b)));
  }
  double const ex = sub_rn(wx, vx);
  double const ey = sub_rn(wy, vy);
  double t = div_rn(add_rn(mul_rn(sub_rn(px, vx), ex), mul_rn(sub_rn(py, vy), ey)), l2);
  // sgl math::min / math::max: `a < b ? a : b`, `a > b ? a : b`.
  t                = 1.0 < t ? 1.0 : t;
  t                = 0.0 > t ? 0.0 : t;
  double const x   = add_rn(vx, mul_rn(t, ex));
  double const y   = add_rn(vy, mul_rn(t, ey));
  double const a   = sub_rn(px, x);
  double const b   = sub_rn(py, y);
  return sqrt_rn(add_rn(mul_rn(a, a), mul_rn(b, b)));
}

/** @brief sgl's `distance_point_lines` of the ring [begin, end): `e < d ? e : d` from +inf. */
CUDF_HOST_DEVICE inline double lines_distance(
  double px, double py, double const* x, double const* y, int begin, int end)
{
  double d = double_from_bits(0x7FF0'0000'0000'0000ULL);
  for (int i = begin + 1; i < end; ++i) {
    double const e = segment_distance(px, py, x[i - 1], y[i - 1], x[i], y[i]);
    d              = e < d ? e : d;
  }
  return d;
}

/**
 * @brief DuckDB's distance of the point (px, py) and the polygon with `rings` rings ending at
 * `ring_ends` (sgl `distance_point_polyg`, module documentation).
 */
CUDF_HOST_DEVICE inline double polygon_distance(double px,
                                                double py,
                                                std::int32_t const* ring_ends,
                                                int rings,
                                                double const* x,
                                                double const* y)
{
  int const shell = in_ring(px, py, x, y, 0, ring_ends[0]);
  if (shell == 0) { return lines_distance(px, py, x, y, 0, ring_ends[0]); }
  if (shell == 2) { return 0.0; }
  for (int k = 1; k < rings; ++k) {
    if (in_ring(px, py, x, y, ring_ends[k - 1], ring_ends[k]) != 0) {
      return lines_distance(px, py, x, y, ring_ends[k - 1], ring_ends[k]);
    }
  }
  return 0.0;
}

/**
 * @brief DuckDB's `ST_DWithin(g, polygon, limit)` of every row of a STRING column of rule-L3
 * texts of 2D POINTs (either argument order in SQL): BOOL8, NULL for NULL, false for POINT EMPTY
 * (one kernel, `polygon_dwithin_kernel`).
 *
 * @throw std::invalid_argument If a value is not the text of a 2D POINT, or the polygon is not a
 * constant POLYGON of the limits
 */
std::unique_ptr<cudf::column> point_polygon_dwithin(
  cudf::column_view const& points,
  constant_polygon const& polygon,
  double limit,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief The constant polygon of the rule-L3 text of a POLYGON WKB as gqe-cli writes it (little
 * endian, 1 to `max_polygon_rings` closed rings of at least 4 vertices, at most
 * `max_polygon_vertices` vertices), or nullopt.
 */
std::optional<constant_polygon> decode_l3_polygon(char const* text, std::int64_t size);

/** @brief The rows of a LEFT join batch (`extend_left_join`). */
struct left_join_rows {
  /** @brief Probe (logical left) positions: the matched pairs', then each unmatched row once. */
  rmm::device_uvector<cudf::size_type> left;
  /** @brief Build positions: the matched pairs', then `cudf::JoinNoMatch` (NULL-extended). */
  rmm::device_uvector<cudf::size_type> right;
  /** @brief The number of rows (the size of both vectors unless `count_only`). */
  std::size_t rows;
};

/** @brief The words of `extend_left_join` for a batch of `probe_rows` rows (marks, error, count). */
constexpr std::size_t left_join_words(cudf::size_type probe_rows)
{
  return static_cast<std::size_t>(probe_rows) + 2;
}

/**
 * @brief Spatial S2b: the LEFT join rows of a probe batch of `probe_rows` rows from its `matches`
 * matched pairs (`left[i]`, `right[i]`), which keep their order and multiplicity; the probe rows
 * that appear in no pair follow in ascending order, each once, with the build position
 * `cudf::JoinNoMatch`.
 *
 * `words` holds `left_join_words(probe_rows)` zeroed ints (the caller zeroes them, inside its typed
 * memset site): a mark per probe row, the error word, cub's selected count. A probe row may appear
 * in any number of pairs: each row's mark is an atomic OR into its own word
 * (`left_join_mark_kernel`), so duplicates are safe. The unmatched rows are selected in order
 * (`cub::DeviceSelect::If` over the row numbers; then the 8-byte read of the error word and the
 * count, and a stream synchronization), and both outputs are written by
 * `left_join_append_kernel`. The compute stages, each marked (`utility::evidence_op_dispatch`)
 * inside the caller's open `gqe_op` range: `mark` (skipped as `skipped_empty` without pairs),
 * `select`, `append` (skipped as `count_only`).
 *
 * @param[in] left Probe positions of the pairs (device).
 * @param[in] right Build positions of the pairs (device).
 * @param[in] matches Number of pairs.
 * @param[in] probe_rows Rows of the probe batch, positive.
 * @param[in,out] words The zeroed words (device).
 * @param[in] count_only Only count the rows (the vectors stay empty).
 * @throw std::logic_error If a probe position lies outside [0, probe_rows)
 * @throw std::overflow_error If the rows exceed `cudf::size_type`
 */
left_join_rows extend_left_join(
  cudf::size_type const* left,
  cudf::size_type const* right,
  std::size_t matches,
  cudf::size_type probe_rows,
  int* words,
  bool count_only,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace gqe::spatial
