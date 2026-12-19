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

#include <gqe/executor/spatial_points.hpp>

#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/**
 * Spatial S2 (experiment/design/SPATIAL-DESIGN.md, gqe-cli `spatial.rs` and `spatial_polygons.rs`):
 * DuckDB spatial's `ST_Within(point, polygonal)` and `ST_Intersects(point, polygonal)` as DuckDB
 * 1.5.6 (spatial 04270fe) evaluates them with GEOS 3.14.1, over geometries that GQE carries as the
 * loader's rule-L3 text of their WKB.
 *
 * Values: the first argument is a 2D POINT (`decode_l3_point`) with finite coordinates or POINT
 * EMPTY; the second a POLYGON (WKB type 3) or a MULTIPOLYGON (type 6 of type-3 parts), byte order
 * 0 or 1 in every header, every ring closed with at least 3 points of finite coordinates, and no
 * byte after the value. A POLYGON of no rings and a MULTIPOLYGON of no or only empty parts are
 * empty. Any other non-NULL value fails the call (`std::invalid_argument`); DuckDB fails on some of
 * them and returns a value for others.
 *
 * Semantics (GEOS 3.14.1; DuckDB's `ST_Within` is `GEOSWithin_r`, `ST_Intersects`
 * `GEOSIntersects_r`): both false if either geometry is empty; `within` is "the point is in the
 * INTERIOR" (`RelateNG::within`); `intersects` is "covered by the envelope" for a rectangle POLYGON
 * (`Polygon::isRectangle`, `RectangleIntersects`) and "not EXTERIOR" otherwise
 * (`RelateNG::intersects`). The location is `SimplePointInAreaLocator::locateInGeometry` with
 * `RayCrossingCounter` and `CGAlgorithmsDD::orientationIndex` (the filter, then double-double
 * arithmetic, `DD::selfAdd` and `DD::selfMultiply`), ported operation by operation. Every
 * operation is rounded on its own: the `*_rn` helpers of spatial_points.hpp on the device (and
 * `spatial_polygons.cu` is compiled with `-fmad=false`), the plain operators on the host, where the
 * callers compile with `-ffp-contract=off`. GEOS on x86-64 without FMA rounds each operation too;
 * a fused multiply-add changes some double-double determinants (the unit test shows one).
 */
namespace gqe::spatial {

/** @brief Further decode errors of the S2 values (bits next to `decode_status`). */
enum polygon_status : int {
  not_polygonal    = 8,    // a byte order other than 0/1, a type other than 3/6, a part not 3
  short_ring       = 16,   // a ring of fewer than 3 points
  open_ring        = 32,   // a ring whose first and last points differ
  not_finite       = 64,   // a ring coordinate that is not finite
  wrong_length     = 128,  // the WKB ends before the geometry or continues after it
  point_not_finite = 256,  // a point (not POINT EMPTY) with a coordinate that is not finite
};

/** @brief The predicates of `spatial_point_polygon_predicate` and `spatial_join`. */
enum class polygon_predicate : int {
  within,      // ST_Within(point, polygonal)
  intersects,  // ST_Intersects(point, polygonal)
};

/** @brief A double-double value (GEOS `DD`). */
struct dd {
  double hi;
  double lo;
};

/** @brief GEOS `DD::selfAdd(y)` of `a`. */
CUDF_HOST_DEVICE inline dd dd_add(dd a, dd y)
{
  double const S = add_rn(a.hi, y.hi);
  double const T = add_rn(a.lo, y.lo);
  double e       = sub_rn(S, a.hi);
  double const f = sub_rn(T, a.lo);
  double s       = sub_rn(S, e);
  double t       = sub_rn(T, f);
  s              = add_rn(sub_rn(y.hi, e), sub_rn(a.hi, s));
  t              = add_rn(sub_rn(y.lo, f), sub_rn(a.lo, t));
  e              = add_rn(s, T);
  double const H = add_rn(S, e);
  double const h = add_rn(e, sub_rn(S, H));
  e              = add_rn(t, h);
  double const z = add_rn(H, e);
  return dd{z, add_rn(e, sub_rn(H, z))};
}

/** @brief GEOS `DD::selfMultiply(y)` of `a` (`SPLIT` = 2^27 + 1). */
CUDF_HOST_DEVICE inline dd dd_mul(dd a, dd y)
{
  double const split = 134217729.0;
  double C           = mul_rn(split, a.hi);
  double hx          = sub_rn(C, a.hi);
  double c           = mul_rn(split, y.hi);
  hx                 = sub_rn(C, hx);
  double const tx    = sub_rn(a.hi, hx);
  double hy          = sub_rn(c, y.hi);
  C                  = mul_rn(a.hi, y.hi);
  hy                 = sub_rn(c, hy);
  double const ty    = sub_rn(y.hi, hy);
  c = add_rn(add_rn(add_rn(add_rn(sub_rn(mul_rn(hx, hy), C), mul_rn(hx, ty)), mul_rn(tx, hy)),
                    mul_rn(tx, ty)),
             add_rn(mul_rn(a.hi, y.lo), mul_rn(a.lo, y.hi)));
  double const zhi = add_rn(C, c);
  hx               = sub_rn(C, zhi);
  return dd{zhi, add_rn(c, hx)};
}

/** @brief The result of `orientation_filter` when the filter cannot decide. */
constexpr int orientation_filter_failed = 2;

/** @brief GEOS `CGAlgorithmsDD::orientationIndexFilter(pa, pb, pc)`. */
CUDF_HOST_DEVICE inline int orientation_filter(
  double pax, double pay, double pbx, double pby, double pcx, double pcy)
{
  double const detleft  = mul_rn(sub_rn(pax, pcx), sub_rn(pby, pcy));
  double const detright = mul_rn(sub_rn(pay, pcy), sub_rn(pbx, pcx));
  double const det      = sub_rn(detleft, detright);
  double const sum      = add_rn(detleft, detright);
  double const error    = mul_rn(sum < 0.0 ? -sum : sum, 3.3306690621773724e-16);
  double const magnitude = det < 0.0 ? -det : det;
  if (magnitude >= error) { return (det > 0.0) - (det < 0.0); }
  return orientation_filter_failed;
}

/** @brief The double-double determinant of `CGAlgorithmsDD::orientationIndex(p1, p2, q)`. */
CUDF_HOST_DEVICE inline dd orientation_determinant(
  double p1x, double p1y, double p2x, double p2y, double qx, double qy)
{
  dd const dx1 = dd_add(dd{p2x, 0.0}, dd{-p1x, 0.0});
  dd const dy1 = dd_add(dd{p2y, 0.0}, dd{-p1y, 0.0});
  dd const dx2 = dd_add(dd{qx, 0.0}, dd{-p2x, 0.0});
  dd const dy2 = dd_add(dd{qy, 0.0}, dd{-p2y, 0.0});
  dd const m1  = dd_mul(dx1, dy2);
  dd const m2  = dd_mul(dy1, dx2);
  // GEOS DD::selfSubtract(d) is selfAdd(-d.hi, -d.lo).
  return dd_add(m1, dd{-m2.hi, -m2.lo});
}

/** @brief GEOS `CGAlgorithmsDD::orientationIndex(p1, p2, q)`: 1 left, -1 right, 0 collinear. */
CUDF_HOST_DEVICE inline int orientation_index(
  double p1x, double p1y, double p2x, double p2y, double qx, double qy)
{
  int const index = orientation_filter(p1x, p1y, p2x, p2y, qx, qy);
  if (index <= 1) { return index; }
  dd const d = orientation_determinant(p1x, p1y, p2x, p2y, qx, qy);
  if (d.hi < 0.0 || (d.hi == 0.0 && d.lo < 0.0)) { return -1; }
  if (d.hi > 0.0 || (d.hi == 0.0 && d.lo > 0.0)) { return 1; }
  return 0;
}

/** @brief The location of a point relative to an area (GEOS `Location`). */
enum class location : int { interior, boundary, exterior };

/** @brief GEOS `RayCrossingCounter::locatePointInRing` of the closed ring of `n` points. */
CUDF_HOST_DEVICE inline location locate_in_ring(
  double px, double py, double const* xs, double const* ys, std::int64_t n)
{
  std::int64_t crossings = 0;
  for (std::int64_t i = 1; i < n; ++i) {
    double const x1 = xs[i - 1], y1 = ys[i - 1], x2 = xs[i], y2 = ys[i];
    if (x1 < px && x2 < px) { continue; }
    if (px == x2 && py == y2) { return location::boundary; }
    if (y1 == py && y2 == py) {
      double const lo = x1 > x2 ? x2 : x1;
      double const hi = x1 > x2 ? x1 : x2;
      if (lo <= px && px <= hi) { return location::boundary; }
      continue;
    }
    if ((y1 > py && y2 <= py) || (y2 > py && y1 <= py)) {
      int sign = orientation_index(x1, y1, x2, y2, px, py);
      if (sign == 0) { return location::boundary; }
      if (y2 < y1) { sign = -sign; }
      if (sign > 0) { ++crossings; }
    }
  }
  return (crossings % 2 == 1) ? location::interior : location::exterior;
}

/** @brief A closed envelope. */
struct envelope {
  double min_x;
  double min_y;
  double max_x;
  double max_y;
};

/** @brief Whether the closed envelope covers the point. */
CUDF_HOST_DEVICE inline bool covers(envelope const& e, double px, double py)
{
  return e.min_x <= px && px <= e.max_x && e.min_y <= py && py <= e.max_y;
}

/** @brief Row flags of decoded polygonal geometries. */
constexpr std::uint8_t row_nonempty  = 1;  // a non-NULL, non-empty geometry
constexpr std::uint8_t row_rectangle = 2;  // a POLYGON that GEOS's isRectangle accepts

/**
 * @brief Decoded polygonal rows (structure of arrays, 64-bit offsets): row r has the parts
 * `row_parts[r]` to `row_parts[r + 1]`, part p the rings `part_rings[p]` to `part_rings[p + 1]`
 * (shell first), ring k the vertices `ring_vertices[k]` to `ring_vertices[k + 1]`.
 */
struct polygons_view {
  std::int64_t const* row_parts;
  std::int64_t const* part_rings;
  std::int64_t const* ring_vertices;
  double const* x;
  double const* y;
  envelope const* ring_envelopes;
  envelope const* row_envelopes;  // the union of the non-empty parts' shell envelopes
  std::uint8_t const* row_flags;
};

/** @brief GEOS `SimplePointInAreaLocator::locateInGeometry` of a point in row `row`. */
CUDF_HOST_DEVICE inline location locate_in_row(polygons_view const& g,
                                               std::int64_t row,
                                               double px,
                                               double py)
{
  if ((g.row_flags[row] & row_nonempty) == 0 || !covers(g.row_envelopes[row], px, py)) {
    return location::exterior;
  }
  for (std::int64_t part = g.row_parts[row]; part < g.row_parts[row + 1]; ++part) {
    std::int64_t const first = g.part_rings[part];
    std::int64_t const last  = g.part_rings[part + 1];
    // locatePointInSurface: an empty part, or outside the shell's envelope, is exterior.
    if (first == last || !covers(g.ring_envelopes[first], px, py)) { continue; }
    auto const shell_begin = g.ring_vertices[first];
    auto const shell       = locate_in_ring(
      px, py, g.x + shell_begin, g.y + shell_begin, g.ring_vertices[first + 1] - shell_begin);
    if (shell == location::boundary) { return location::boundary; }
    if (shell == location::exterior) { continue; }
    bool in_hole = false;
    for (std::int64_t hole = first + 1; hole < last && !in_hole; ++hole) {
      if (!covers(g.ring_envelopes[hole], px, py)) { continue; }
      auto const begin = g.ring_vertices[hole];
      auto const where =
        locate_in_ring(px, py, g.x + begin, g.y + begin, g.ring_vertices[hole + 1] - begin);
      if (where == location::boundary) { return location::boundary; }
      in_hole = where == location::interior;
    }
    if (!in_hole) { return location::interior; }
  }
  return location::exterior;
}

/**
 * @brief The predicate of a non-empty point with finite coordinates and the (non-NULL) row `row`;
 * false for an empty geometry.
 */
CUDF_HOST_DEVICE inline bool point_polygon_predicate(polygons_view const& g,
                                                     std::int64_t row,
                                                     double px,
                                                     double py,
                                                     polygon_predicate predicate)
{
  auto const flags = g.row_flags[row];
  if ((flags & row_nonempty) == 0) { return false; }
  if (predicate == polygon_predicate::intersects && (flags & row_rectangle) != 0) {
    return covers(g.row_envelopes[row], px, py);
  }
  auto const where = locate_in_row(g, row, px, py);
  return predicate == polygon_predicate::within ? where == location::interior
                                                : where != location::exterior;
}

/** @brief Reads the bytes of an L3 text (DuckDB's VARCHAR to BLOB cast, as `decode_l3_point`). */
struct l3_reader {
  char const* text;
  std::int64_t size;
  std::int64_t at;
  int status;

  CUDF_HOST_DEVICE bool byte(unsigned char& out)
  {
    if (status != decoded) { return false; }
    if (at >= size) {
      status = wrong_length;
      return false;
    }
    auto const c = static_cast<unsigned char>(text[at]);
    if (c == '\\') {
      if (at + 3 >= size || text[at + 1] != 'x') {
        status = invalid_escape;
        return false;
      }
      int const high = hex_digit(static_cast<unsigned char>(text[at + 2]));
      int const low  = hex_digit(static_cast<unsigned char>(text[at + 3]));
      if (high < 0 || low < 0) {
        status = invalid_escape;
        return false;
      }
      out = static_cast<unsigned char>(high * 16 + low);
      at += 4;
      return true;
    }
    if (c > 0x7F) {
      status = non_ascii;
      return false;
    }
    out = c;
    at += 1;
    return true;
  }

  CUDF_HOST_DEVICE bool word(int bytes, bool big, std::uint64_t& out)
  {
    out = 0;
    for (int k = 0; k < bytes; ++k) {
      unsigned char b = 0;
      if (!byte(b)) { return false; }
      out = big ? ((out << 8) | b) : (out | (static_cast<std::uint64_t>(b) << (8 * k)));
    }
    return true;
  }

  CUDF_HOST_DEVICE bool order(bool& big)
  {
    unsigned char b = 0;
    if (!byte(b)) { return false; }
    if (b > 1) {
      status = not_polygonal;
      return false;
    }
    big = b == 0;
    return true;
  }
};

/** @brief Whether `v` is finite (`v - v` is 0 for a finite value, NaN otherwise). */
CUDF_HOST_DEVICE inline bool is_finite(double v) { return sub_rn(v, v) == 0.0; }

/**
 * @brief Walks the L3 text of a POLYGON or MULTIPOLYGON WKB value, calling `sink.part()` per
 * polygon, `sink.ring(n)` per ring, `sink.vertex(x, y)` per point and `sink.end_ring()` after
 * each ring.
 *
 * @return `decoded` or the error bit (the sink saw a prefix of the value)
 */
// The sink decides where this runs: the host sink (std::vector) is only instantiated on the host.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename Sink>
CUDF_HOST_DEVICE inline int walk_polygonal(char const* text, std::int64_t size, Sink& sink)
{
  l3_reader r{text, size, 0, decoded};
  bool big           = false;
  std::uint64_t type = 0;
  if (!r.order(big) || !r.word(4, big, type)) { return r.status; }
  if (type != 3 && type != 6) { return not_polygonal; }
  bool const multi    = type == 6;
  std::uint64_t parts = 1;
  if (multi && !r.word(4, big, parts)) { return r.status; }
  sink.begin(multi);
  for (std::uint64_t p = 0; p < parts; ++p) {
    bool part_big = big;
    if (multi) {
      std::uint64_t part_type = 0;
      if (!r.order(part_big) || !r.word(4, part_big, part_type)) { return r.status; }
      if (part_type != 3) { return not_polygonal; }
    }
    std::uint64_t rings = 0;
    if (!r.word(4, part_big, rings)) { return r.status; }
    sink.part();
    for (std::uint64_t k = 0; k < rings; ++k) {
      std::uint64_t n = 0;
      if (!r.word(4, part_big, n)) { return r.status; }
      if (n < 3) { return short_ring; }
      // The bytes of the points must be there (at least 16 per point) before the sink sees them.
      if (static_cast<std::uint64_t>(size - r.at) < n * 16) { return wrong_length; }
      sink.ring(static_cast<std::int64_t>(n));
      double first_x = 0.0, first_y = 0.0, x = 0.0, y = 0.0;
      for (std::uint64_t i = 0; i < n; ++i) {
        std::uint64_t xb = 0, yb = 0;
        if (!r.word(8, part_big, xb) || !r.word(8, part_big, yb)) { return r.status; }
        x = double_from_bits(xb);
        y = double_from_bits(yb);
        if (!is_finite(x) || !is_finite(y)) { return not_finite; }
        if (i == 0) {
          first_x = x;
          first_y = y;
        }
        sink.vertex(x, y);
      }
      sink.end_ring();
      if (!(x == first_x && y == first_y)) { return open_ring; }
    }
  }
  if (r.at != size) { return wrong_length; }
  return decoded;
}

/** @brief A sink of `walk_polygonal` that counts the parts, rings and vertices. */
struct polygonal_counter {
  std::int64_t parts    = 0;
  std::int64_t rings    = 0;
  std::int64_t vertices = 0;
  CUDF_HOST_DEVICE void begin(bool) {}
  CUDF_HOST_DEVICE void part() { ++parts; }
  CUDF_HOST_DEVICE void ring(std::int64_t n)
  {
    ++rings;
    vertices += n;
  }
  CUDF_HOST_DEVICE void vertex(double, double) {}
  CUDF_HOST_DEVICE void end_ring() {}
};

/**
 * @brief The status of the point argument: `decoded` for a 2D POINT with finite coordinates or
 * POINT EMPTY, else the error bits.
 */
CUDF_HOST_DEVICE inline int decode_predicate_point(char const* text, std::int64_t size, point& out)
{
  int const status = decode_l3_point(text, size, out);
  if (status != decoded) { return status; }
  if (!out.empty && !(is_finite(out.x) && is_finite(out.y))) { return point_not_finite; }
  return decoded;
}

/**
 * @brief The predicate of two L3 texts on the host (the same functions as the kernels).
 * @throw std::invalid_argument for a value outside the S2 values
 */
bool host_point_polygon_predicate(std::string const& point_text,
                                  std::string const& polygon_text,
                                  polygon_predicate predicate);

/**
 * @brief ST_Within or ST_Intersects of the rows of two STRING columns of L3 texts (row i with row
 * i) on the GPU: BOOL8, NULL if either row is NULL. Any non-NULL value outside the S2 values fails
 * the call (`std::invalid_argument`, "only of a 2D POINT and a POLYGON or MULTIPOLYGON").
 * Kernels: `gqe::spatial::detail::{decode_points_kernel, count_polygons_kernel,
 * write_polygons_kernel, polygon_flags_kernel, predicate_kernel}`, plus Thrust scans.
 */
std::unique_ptr<cudf::column> spatial_point_polygon_predicate(
  cudf::column_view const& points,
  cudf::column_view const& polygons,
  polygon_predicate predicate,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief ST_GeomFromWKB of a STRING column of L3 texts that a projection outputs (S2): a copy of
 * the input, after checking that every non-NULL row is a 2D POINT or an S2 POLYGON or
 * MULTIPOLYGON (`std::invalid_argument` otherwise). Kernel:
 * `gqe::spatial::detail::geometry_check_kernel`.
 */
std::unique_ptr<cudf::column> spatial_geometry_check(
  cudf::column_view const& input,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/** @brief The matching pairs of `spatial_join`: row positions into each input. */
struct spatial_join_pairs {
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> points;
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> polygons;
};

/**
 * @brief The pairs (point row, polygonal row) for which the predicate is true (NULL and false
 * pairs do not match), in no particular order. Every non-NULL row of both inputs is checked
 * (`std::invalid_argument` outside the S2 values). Candidates are the pairs whose polygonal
 * envelope covers the point (a superset of the matches: both predicates are false outside the
 * envelope); each candidate is then evaluated exactly. More than 2^31 - 1 candidates fail
 * (`std::overflow_error`). Kernels: `gqe::spatial::detail::{decode_points_kernel,
 * count_polygons_kernel, write_polygons_kernel, polygon_flags_kernel, candidate_count_kernel,
 * candidate_write_kernel, refine_kernel}`, plus Thrust scans and a copy_if.
 */
spatial_join_pairs spatial_join(
  cudf::column_view const& points,
  cudf::column_view const& polygons,
  polygon_predicate predicate,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

namespace detail {

/** @brief An orientation of `orientation_on_device`. */
struct orientation_result {
  int index;
  dd determinant;
};

/**
 * @brief `orientation_index` and `orientation_determinant` of each (p1x, p1y, p2x, p2y, qx, qy) on
 * the GPU (the unit test compares them with the host bit for bit). Kernel:
 * `gqe::spatial::detail::orientation_kernel`.
 */
std::vector<orientation_result> orientation_on_device(
  std::vector<std::array<double, 6>> const& inputs,
  cuda::stream_ref stream = cudf::get_default_stream());

}  // namespace detail

}  // namespace gqe::spatial
