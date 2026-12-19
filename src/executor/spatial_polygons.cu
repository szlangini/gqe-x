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

// Compiled with -fmad=false and -ffp-contract=off (src/CMakeLists.txt): no multiply and add of
// this file is fused; the GEOS arithmetic also uses the round-to-nearest intrinsics
// (spatial_polygons.hpp).

#include <gqe/executor/spatial_polygons.hpp>

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scan.h>
#include <thrust/tuple.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gqe::spatial {

namespace detail {

constexpr int block_size = 256;

/** @brief The point states of `decoded_points`. */
constexpr std::int8_t point_null  = 0;
constexpr std::int8_t point_empty = 1;
constexpr std::int8_t point_at    = 2;

unsigned int blocks_for(std::int64_t rows)
{
  return static_cast<unsigned int>(std::max<std::int64_t>(1, (rows + block_size - 1) / block_size));
}

/** @brief The reasons of the error bits. */
std::string reasons(int bits)
{
  std::string out;
  auto const add = [&](int bit, char const* text) {
    if ((bits & bit) != 0) { out += std::string(out.empty() ? " " : "; ") + text; }
  };
  add(invalid_escape, "an invalid \\x escape");
  add(non_ascii, "a byte above 0x7F");
  add(not_a_2d_point, "a first argument that is not a 2D POINT (21 bytes of WKB, type 1)");
  add(point_not_finite, "a POINT with a coordinate that is not finite");
  add(not_polygonal,
      "a second argument that is not a POLYGON or MULTIPOLYGON (WKB byte order 0 or 1, type 3, or "
      "6 of type-3 parts)");
  add(short_ring, "a ring of fewer than 3 points");
  add(open_ring, "a ring that is not closed");
  add(not_finite, "a ring coordinate that is not finite");
  add(wrong_length, "a WKB value that ends before its geometry or continues after it");
  return out;
}

[[noreturn]] void throw_predicate_error(int bits)
{
  throw std::invalid_argument(
    "GQE supports ST_Within and ST_Intersects only of a 2D POINT and a POLYGON or MULTIPOLYGON of "
    "closed rings of at least 3 finite points (the rule-L3 text of their WKB), not a value "
    "with:" +
    reasons(bits));
}

/** @brief One thread per row: the point of each row, its state, and the error bits. */
__global__ void decode_points_kernel(cudf::column_device_view const input,
                                     double* xs,
                                     double* ys,
                                     std::int8_t* states,
                                     int* error)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= input.size()) { return; }
  auto const r = static_cast<cudf::size_type>(row);
  if (!input.is_valid(r)) {
    states[row] = point_null;
    return;
  }
  auto const text = input.element<cudf::string_view>(r);
  point p{0.0, 0.0, true};
  int const status = decode_predicate_point(text.data(), text.size_bytes(), p);
  if (status != decoded) {
    atomicOr(error, status);
    states[row] = point_null;
    return;
  }
  states[row] = p.empty ? point_empty : point_at;
  xs[row]     = p.x;
  ys[row]     = p.y;
}

/** @brief One thread per row: the parts, rings and vertices of each row, and the error bits. */
__global__ void count_polygons_kernel(cudf::column_device_view const input,
                                      std::int64_t* parts,
                                      std::int64_t* rings,
                                      std::int64_t* vertices,
                                      int* error)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= input.size()) { return; }
  auto const r = static_cast<cudf::size_type>(row);
  polygonal_counter counter;
  if (input.is_valid(r)) {
    auto const text  = input.element<cudf::string_view>(r);
    int const status = walk_polygonal(text.data(), text.size_bytes(), counter);
    if (status != decoded) {
      atomicOr(error, status);
      counter = polygonal_counter{};
    }
  }
  parts[row]    = counter.parts;
  rings[row]    = counter.rings;
  vertices[row] = counter.vertices;
}

/** @brief A sink of `walk_polygonal` that writes a row at its offsets. */
struct polygonal_writer {
  std::int64_t next_part;
  std::int64_t next_ring;
  std::int64_t next_vertex;
  std::int64_t* part_rings;
  std::int64_t* ring_vertices;
  double* x;
  double* y;
  envelope* ring_envelopes;
  envelope current;
  bool multi;

  __device__ void begin(bool is_multi) { multi = is_multi; }
  __device__ void part() { part_rings[next_part++] = next_ring; }
  __device__ void ring(std::int64_t)
  {
    ring_vertices[next_ring] = next_vertex;
    double const inf         = double_from_bits(0x7FF0'0000'0000'0000ULL);
    current             = envelope{inf, inf, -inf, -inf};
  }
  __device__ void vertex(double vx, double vy)
  {
    x[next_vertex] = vx;
    y[next_vertex] = vy;
    ++next_vertex;
    current.min_x = vx < current.min_x ? vx : current.min_x;
    current.min_y = vy < current.min_y ? vy : current.min_y;
    current.max_x = vx > current.max_x ? vx : current.max_x;
    current.max_y = vy > current.max_y ? vy : current.max_y;
  }
  __device__ void end_ring() { ring_envelopes[next_ring++] = current; }
};

/** @brief A scratch bit of `row_flags` between the two kernels: the row is a MULTIPOLYGON. */
constexpr std::uint8_t row_multi = 0x80;

/**
 * @brief One thread per row: writes the parts, rings and vertices of each (valid) row at its
 * offsets, and whether it is a MULTIPOLYGON (`row_multi`). The row's last part and ring end at
 * the next row's offsets, which another thread writes: `polygon_flags_kernel` reads them after
 * this kernel (Codex review-spatial-r1 F1).
 */
__global__ void write_polygons_kernel(cudf::column_device_view const input,
                                      std::int64_t const* row_parts,
                                      std::int64_t const* row_rings,
                                      std::int64_t const* row_vertices,
                                      std::int64_t* part_rings,
                                      std::int64_t* ring_vertices,
                                      double* x,
                                      double* y,
                                      envelope* ring_envelopes,
                                      std::uint8_t* row_flags)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= input.size()) { return; }
  auto const r       = static_cast<cudf::size_type>(row);
  std::uint8_t flags = 0;
  if (input.is_valid(r)) {
    auto const text = input.element<cudf::string_view>(r);
    polygonal_writer writer{row_parts[row],
                            row_rings[row],
                            row_vertices[row],
                            part_rings,
                            ring_vertices,
                            x,
                            y,
                            ring_envelopes,
                            envelope{},
                            false};
    // The counting pass accepted every row: the walk succeeds.
    walk_polygonal(text.data(), text.size_bytes(), writer);
    if (writer.multi) { flags = row_multi; }
  }
  row_flags[row] = flags;
}

/**
 * @brief One thread per row, after `write_polygons_kernel` (every offset written, the sentinels
 * set): the row's envelope and flags (GEOS's envelope of a POLYGON is its shell's, of a
 * MULTIPOLYGON the union of its non-empty parts'; `Polygon::isRectangle`). A NULL row has no
 * parts.
 */
__global__ void polygon_flags_kernel(std::int64_t rows,
                                     std::int64_t const* row_parts,
                                     std::int64_t const* part_rings,
                                     std::int64_t const* ring_vertices,
                                     double const* x,
                                     double const* y,
                                     envelope const* ring_envelopes,
                                     envelope* row_envelopes,
                                     std::uint8_t* row_flags)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) { return; }
  bool const multi   = (row_flags[row] & row_multi) != 0;
  std::uint8_t flags = 0;
  envelope env{0.0, 0.0, 0.0, 0.0};
  for (auto part = row_parts[row]; part < row_parts[row + 1]; ++part) {
    auto const first = part_rings[part];
    if (first == part_rings[part + 1]) { continue; }
    auto const& shell = ring_envelopes[first];
    if ((flags & row_nonempty) == 0) {
      env = shell;
    } else {
      env.min_x = shell.min_x < env.min_x ? shell.min_x : env.min_x;
      env.min_y = shell.min_y < env.min_y ? shell.min_y : env.min_y;
      env.max_x = shell.max_x > env.max_x ? shell.max_x : env.max_x;
      env.max_y = shell.max_y > env.max_y ? shell.max_y : env.max_y;
    }
    flags |= row_nonempty;
  }
  // Polygon::isRectangle: a POLYGON without holes, 5 points on the envelope's sides, and each
  // step changes exactly one coordinate.
  auto const first_part = row_parts[row];
  if (!multi && row_parts[row + 1] - first_part == 1 &&
      part_rings[first_part + 1] - part_rings[first_part] == 1) {
    auto const ring  = part_rings[first_part];
    auto const begin = ring_vertices[ring];
    if (ring_vertices[ring + 1] - begin == 5) {
      auto const& e  = ring_envelopes[ring];
      bool rectangle = true;
      for (int i = 0; i < 5 && rectangle; ++i) {
        double const px = x[begin + i], py = y[begin + i];
        rectangle = (px == e.min_x || px == e.max_x) && (py == e.min_y || py == e.max_y);
      }
      for (int i = 1; i < 5 && rectangle; ++i) {
        bool const x_changed = x[begin + i] != x[begin + i - 1];
        bool const y_changed = y[begin + i] != y[begin + i - 1];
        rectangle            = x_changed != y_changed;
      }
      if (rectangle) { flags |= row_rectangle; }
    }
  }
  row_envelopes[row] = env;
  row_flags[row]     = flags;
}

/** @brief The decoded points of a column. */
struct decoded_points {
  rmm::device_uvector<double> x;
  rmm::device_uvector<double> y;
  rmm::device_uvector<std::int8_t> states;
};

/** @brief The decoded polygonal rows of a column and their storage. */
struct decoded_polygons {
  rmm::device_uvector<std::int64_t> row_parts;
  rmm::device_uvector<std::int64_t> part_rings;
  rmm::device_uvector<std::int64_t> ring_vertices;
  rmm::device_uvector<double> x;
  rmm::device_uvector<double> y;
  rmm::device_uvector<envelope> ring_envelopes;
  rmm::device_uvector<envelope> row_envelopes;
  rmm::device_uvector<std::uint8_t> row_flags;

  [[nodiscard]] polygons_view view() const
  {
    return polygons_view{row_parts.data(),
                         part_rings.data(),
                         ring_vertices.data(),
                         x.data(),
                         y.data(),
                         ring_envelopes.data(),
                         row_envelopes.data(),
                         row_flags.data()};
  }
};

void expect_strings(cudf::column_view const& input)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::STRING,
              "ST_Within and ST_Intersects expect the STRING text of a geometry, not " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
}

/** @brief Decodes the points of `input`; error bits are ORed into `error`. */
decoded_points decode_points(cudf::column_view const& input, int* error, cuda::stream_ref stream)
{
  auto const mr   = cudf::get_current_device_resource_ref();
  auto const size = static_cast<std::size_t>(input.size());
  decoded_points out{rmm::device_uvector<double>(size, stream, mr),
                     rmm::device_uvector<double>(size, stream, mr),
                     rmm::device_uvector<std::int8_t>(size, stream, mr)};
  auto const d_input = cudf::column_device_view::create(input, stream);
  decode_points_kernel<<<blocks_for(input.size()), block_size, 0, stream.get()>>>(
    *d_input, out.x.data(), out.y.data(), out.states.data(), error);
  CUDF_CHECK_CUDA(stream.get());
  return out;
}

/** @brief Decodes the polygonal rows of `input`; throws on the first invalid value. */
decoded_polygons decode_polygons(cudf::column_view const& input, cuda::stream_ref stream)
{
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const rows    = static_cast<std::size_t>(input.size());
  auto const d_input = cudf::column_device_view::create(input, stream);
  int const no_error = decoded;
  rmm::device_scalar<int> error(no_error, stream, mr);
  // Counts with one more (zero) entry: the exclusive scans end with the totals.
  rmm::device_uvector<std::int64_t> parts(rows + 1, stream, mr);
  rmm::device_uvector<std::int64_t> rings(rows + 1, stream, mr);
  rmm::device_uvector<std::int64_t> vertices(rows + 1, stream, mr);
  for (auto* counts : {&parts, &rings, &vertices}) {
    CUDF_CUDA_TRY(cudaMemsetAsync(
      counts->data() + rows, 0, sizeof(std::int64_t), stream.get()));
  }
  count_polygons_kernel<<<blocks_for(input.size()), block_size, 0, stream.get()>>>(
    *d_input, parts.data(), rings.data(), vertices.data(), error.data());
  CUDF_CHECK_CUDA(stream.get());
  if (int const failed = error.value(stream); failed != decoded) { throw_predicate_error(failed); }
  auto const policy = rmm::exec_policy_nosync(stream, mr);
  for (auto* counts : {&parts, &rings, &vertices}) {
    thrust::exclusive_scan(policy, counts->begin(), counts->end(), counts->begin());
  }
  auto const total = [&](rmm::device_uvector<std::int64_t> const& offsets) {
    return static_cast<std::size_t>(offsets.back_element(stream));
  };
  auto const total_parts    = total(parts);
  auto const total_rings    = total(rings);
  auto const total_vertices = total(vertices);
  decoded_polygons out{std::move(parts),
                       rmm::device_uvector<std::int64_t>(total_parts + 1, stream, mr),
                       rmm::device_uvector<std::int64_t>(total_rings + 1, stream, mr),
                       rmm::device_uvector<double>(total_vertices, stream, mr),
                       rmm::device_uvector<double>(total_vertices, stream, mr),
                       rmm::device_uvector<envelope>(total_rings, stream, mr),
                       rmm::device_uvector<envelope>(rows, stream, mr),
                       rmm::device_uvector<std::uint8_t>(rows, stream, mr)};
  auto const rings_end    = static_cast<std::int64_t>(total_rings);
  auto const vertices_end = static_cast<std::int64_t>(total_vertices);
  out.part_rings.set_element_async(total_parts, rings_end, stream);
  out.ring_vertices.set_element_async(total_rings, vertices_end, stream);
  write_polygons_kernel<<<blocks_for(input.size()), block_size, 0, stream.get()>>>(
    *d_input,
    out.row_parts.data(),
    rings.data(),
    vertices.data(),
    out.part_rings.data(),
    out.ring_vertices.data(),
    out.x.data(),
    out.y.data(),
    out.ring_envelopes.data(),
    out.row_flags.data());
  CUDF_CHECK_CUDA(stream.get());
  polygon_flags_kernel<<<blocks_for(input.size()), block_size, 0, stream.get()>>>(
    static_cast<std::int64_t>(rows),
    out.row_parts.data(),
    out.part_rings.data(),
    out.ring_vertices.data(),
    out.x.data(),
    out.y.data(),
    out.ring_envelopes.data(),
    out.row_envelopes.data(),
    out.row_flags.data());
  CUDF_CHECK_CUDA(stream.get());
  // `rings` and `vertices` are freed in stream order after the kernels.
  return out;
}

/** @brief One thread per row: the predicate of row i of the points and row i of the polygons. */
__global__ void predicate_kernel(double const* xs,
                                 double const* ys,
                                 std::int8_t const* states,
                                 polygons_view const polygons,
                                 polygon_predicate predicate,
                                 std::int64_t rows,
                                 bool* out)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) { return; }
  // NULL rows are masked; POINT EMPTY is false.
  out[row] = states[row] == point_at &&
             point_polygon_predicate(polygons, row, xs[row], ys[row], predicate);
}

/**
 * @brief One thread per element of the larger side: the number of rows of the other side that
 * form a candidate with it (the polygonal envelope covers the point).
 */
__global__ void candidate_count_kernel(double const* xs,
                                       double const* ys,
                                       std::int8_t const* states,
                                       std::int64_t point_rows,
                                       polygons_view const polygons,
                                       std::int64_t polygon_rows,
                                       bool outer_points,
                                       std::int64_t* counts)
{
  auto const i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const outer = outer_points ? point_rows : polygon_rows;
  if (i >= outer) { return; }
  std::int64_t count = 0;
  if (outer_points) {
    if (states[i] == point_at) {
      for (std::int64_t g = 0; g < polygon_rows; ++g) {
        count += (polygons.row_flags[g] & row_nonempty) != 0 &&
                 covers(polygons.row_envelopes[g], xs[i], ys[i]);
      }
    }
  } else if ((polygons.row_flags[i] & row_nonempty) != 0) {
    auto const env = polygons.row_envelopes[i];
    for (std::int64_t p = 0; p < point_rows; ++p) {
      count += states[p] == point_at && covers(env, xs[p], ys[p]);
    }
  }
  counts[i] = count;
}

/** @brief As `candidate_count_kernel`, writing the candidates at the scanned offsets. */
__global__ void candidate_write_kernel(double const* xs,
                                       double const* ys,
                                       std::int8_t const* states,
                                       std::int64_t point_rows,
                                       polygons_view const polygons,
                                       std::int64_t polygon_rows,
                                       bool outer_points,
                                       std::int64_t const* offsets,
                                       cudf::size_type* candidate_points,
                                       cudf::size_type* candidate_polygons)
{
  auto const i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const outer = outer_points ? point_rows : polygon_rows;
  if (i >= outer) { return; }
  auto at = offsets[i];
  if (outer_points) {
    if (states[i] != point_at) { return; }
    for (std::int64_t g = 0; g < polygon_rows; ++g) {
      if ((polygons.row_flags[g] & row_nonempty) != 0 &&
          covers(polygons.row_envelopes[g], xs[i], ys[i])) {
        candidate_points[at]   = static_cast<cudf::size_type>(i);
        candidate_polygons[at] = static_cast<cudf::size_type>(g);
        ++at;
      }
    }
  } else if ((polygons.row_flags[i] & row_nonempty) != 0) {
    auto const env = polygons.row_envelopes[i];
    for (std::int64_t p = 0; p < point_rows; ++p) {
      if (states[p] == point_at && covers(env, xs[p], ys[p])) {
        candidate_points[at]   = static_cast<cudf::size_type>(p);
        candidate_polygons[at] = static_cast<cudf::size_type>(i);
        ++at;
      }
    }
  }
}

/** @brief One thread per candidate: whether the predicate holds. */
__global__ void refine_kernel(double const* xs,
                              double const* ys,
                              polygons_view const polygons,
                              polygon_predicate predicate,
                              cudf::size_type const* candidate_points,
                              cudf::size_type const* candidate_polygons,
                              std::int64_t candidates,
                              bool* matches)
{
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= candidates) { return; }
  auto const p = candidate_points[i];
  matches[i]   = point_polygon_predicate(polygons, candidate_polygons[i], xs[p], ys[p], predicate);
}

/** @brief One thread per input of `orientation_on_device`. */
__global__ void orientation_kernel(double const* inputs,
                                   std::int64_t count,
                                   int* indices,
                                   double* determinants)
{
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) { return; }
  double const* in = inputs + 6 * i;
  indices[i]       = orientation_index(in[0], in[1], in[2], in[3], in[4], in[5]);
  dd const d       = orientation_determinant(in[0], in[1], in[2], in[3], in[4], in[5]);
  determinants[2 * i]     = d.hi;
  determinants[2 * i + 1] = d.lo;
}

/** @brief One thread per row: the error bits of rows that are neither S2 points nor polygons. */
__global__ void geometry_check_kernel(cudf::column_device_view const input, int* error)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= input.size()) { return; }
  auto const r = static_cast<cudf::size_type>(row);
  if (!input.is_valid(r)) { return; }
  auto const text = input.element<cudf::string_view>(r);
  point p{0.0, 0.0, true};
  int const as_point = decode_l3_point(text.data(), text.size_bytes(), p);
  if (as_point == decoded) { return; }
  if (as_point != not_a_2d_point) {
    atomicOr(error, as_point);
    return;
  }
  polygonal_counter counter;
  int const as_polygon = walk_polygonal(text.data(), text.size_bytes(), counter);
  if (as_polygon != decoded) { atomicOr(error, as_polygon); }
}

}  // namespace detail

namespace {

/** @brief A host sink of `walk_polygonal`: one row in the layout of `polygons_view`. */
struct host_polygonal {
  std::vector<std::int64_t> row_parts{0};
  std::vector<std::int64_t> part_rings;
  std::vector<std::int64_t> ring_vertices;
  std::vector<double> x;
  std::vector<double> y;
  std::vector<envelope> ring_envelopes;
  std::vector<envelope> row_envelopes;
  std::vector<std::uint8_t> row_flags;
  bool multi = false;

  void begin(bool is_multi) { multi = is_multi; }
  void part() { part_rings.push_back(static_cast<std::int64_t>(ring_envelopes.size())); }
  void ring(std::int64_t)
  {
    ring_vertices.push_back(static_cast<std::int64_t>(x.size()));
    double const inf = std::numeric_limits<double>::infinity();
    ring_envelopes.push_back(envelope{inf, inf, -inf, -inf});
  }
  void vertex(double vx, double vy)
  {
    x.push_back(vx);
    y.push_back(vy);
    auto& e = ring_envelopes.back();
    e.min_x = std::min(e.min_x, vx);
    e.min_y = std::min(e.min_y, vy);
    e.max_x = std::max(e.max_x, vx);
    e.max_y = std::max(e.max_y, vy);
  }
  void end_ring() {}

  /** @brief Closes the row: the sentinels, the envelope and the flags (as the kernel). */
  polygons_view finish()
  {
    row_parts.push_back(static_cast<std::int64_t>(part_rings.size()));
    part_rings.push_back(static_cast<std::int64_t>(ring_envelopes.size()));
    ring_vertices.push_back(static_cast<std::int64_t>(x.size()));
    std::uint8_t flags = 0;
    envelope env{0.0, 0.0, 0.0, 0.0};
    for (std::size_t part = 0; part + 1 < part_rings.size(); ++part) {
      auto const first = part_rings[part];
      if (first == part_rings[part + 1]) { continue; }
      auto const& shell = ring_envelopes[first];
      if ((flags & row_nonempty) == 0) {
        env = shell;
      } else {
        env = envelope{std::min(env.min_x, shell.min_x),
                       std::min(env.min_y, shell.min_y),
                       std::max(env.max_x, shell.max_x),
                       std::max(env.max_y, shell.max_y)};
      }
      flags |= row_nonempty;
    }
    if (!multi && part_rings.size() == 2 && part_rings[1] - part_rings[0] == 1 &&
        ring_vertices[1] - ring_vertices[0] == 5) {
      auto const& e  = ring_envelopes[0];
      bool rectangle = true;
      for (int i = 0; i < 5 && rectangle; ++i) {
        rectangle = (x[i] == e.min_x || x[i] == e.max_x) && (y[i] == e.min_y || y[i] == e.max_y);
      }
      for (int i = 1; i < 5 && rectangle; ++i) {
        rectangle = (x[i] != x[i - 1]) != (y[i] != y[i - 1]);
      }
      if (rectangle) { flags |= row_rectangle; }
    }
    row_envelopes.push_back(env);
    row_flags.push_back(flags);
    return polygons_view{row_parts.data(),
                         part_rings.data(),
                         ring_vertices.data(),
                         x.data(),
                         y.data(),
                         ring_envelopes.data(),
                         row_envelopes.data(),
                         row_flags.data()};
  }
};

}  // namespace

bool host_point_polygon_predicate(std::string const& point_text,
                                  std::string const& polygon_text,
                                  polygon_predicate predicate)
{
  point p{0.0, 0.0, true};
  int const point_status = decode_predicate_point(
    point_text.data(), static_cast<std::int64_t>(point_text.size()), p);
  if (point_status != decoded) { detail::throw_predicate_error(point_status); }
  host_polygonal sink;
  int const polygon_status =
    walk_polygonal(polygon_text.data(), static_cast<std::int64_t>(polygon_text.size()), sink);
  if (polygon_status != decoded) { detail::throw_predicate_error(polygon_status); }
  auto const view = sink.finish();
  return !p.empty && point_polygon_predicate(view, 0, p.x, p.y, predicate);
}

std::unique_ptr<cudf::column> spatial_point_polygon_predicate(cudf::column_view const& points,
                                                              cudf::column_view const& polygons,
                                                              polygon_predicate predicate,
                                                              cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr)
{
  detail::expect_strings(points);
  detail::expect_strings(polygons);
  GQE_EXPECTS(points.size() == polygons.size(),
              "ST_Within and ST_Intersects of rows expect columns of the same size",
              std::logic_error);
  int const no_error = decoded;
  rmm::device_scalar<int> error(no_error, stream, cudf::get_current_device_resource_ref());
  auto const decoded_points = detail::decode_points(points, error.data(), stream);
  if (int const failed = error.value(stream); failed != decoded) {
    detail::throw_predicate_error(failed);
  }
  auto const decoded_polygons = detail::decode_polygons(polygons, stream);
  auto [mask, null_count] =
    cudf::bitmask_and(cudf::table_view{{points, polygons}}, stream, mr);
  auto output = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8},
                                          points.size(),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  detail::predicate_kernel<<<detail::blocks_for(points.size()),
                             detail::block_size,
                             0,
                             stream.get()>>>(decoded_points.x.data(),
                                             decoded_points.y.data(),
                                             decoded_points.states.data(),
                                             decoded_polygons.view(),
                                             predicate,
                                             points.size(),
                                             output->mutable_view().data<bool>());
  CUDF_CHECK_CUDA(stream.get());
  if (null_count > 0) { output->set_null_mask(std::move(mask), null_count); }
  return output;
}

std::unique_ptr<cudf::column> spatial_geometry_check(cudf::column_view const& input,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  detail::expect_strings(input);
  int const no_error = decoded;
  rmm::device_scalar<int> error(no_error, stream, cudf::get_current_device_resource_ref());
  auto const d_input = cudf::column_device_view::create(input, stream);
  detail::geometry_check_kernel<<<detail::blocks_for(input.size()),
                                  detail::block_size,
                                  0,
                                  stream.get()>>>(*d_input, error.data());
  CUDF_CHECK_CUDA(stream.get());
  if (int const failed = error.value(stream); failed != decoded) {
    throw std::invalid_argument(
      "GQE supports ST_GeomFromWKB only of a 2D POINT, a POLYGON or a MULTIPOLYGON (ST_Within and "
      "ST_Intersects only of a 2D POINT and a POLYGON or MULTIPOLYGON of closed rings of at least "
      "3 finite points), not a value with:" +
      detail::reasons(failed & ~not_a_2d_point));
  }
  return std::make_unique<cudf::column>(input, stream, mr);
}

spatial_join_pairs spatial_join(cudf::column_view const& points,
                                cudf::column_view const& polygons,
                                polygon_predicate predicate,
                                cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  detail::expect_strings(points);
  detail::expect_strings(polygons);
  auto const temp    = cudf::get_current_device_resource_ref();
  int const no_error = decoded;
  rmm::device_scalar<int> error(no_error, stream, temp);
  auto const decoded_points = detail::decode_points(points, error.data(), stream);
  if (int const failed = error.value(stream); failed != decoded) {
    detail::throw_predicate_error(failed);
  }
  auto const decoded_polygons = detail::decode_polygons(polygons, stream);
  auto const view             = decoded_polygons.view();
  std::int64_t const point_rows   = points.size();
  std::int64_t const polygon_rows = polygons.size();
  // Threads over the larger side, each looping over the smaller one.
  bool const outer_points  = point_rows >= polygon_rows;
  std::int64_t const outer = outer_points ? point_rows : polygon_rows;

  rmm::device_uvector<std::int64_t> offsets(static_cast<std::size_t>(outer) + 1, stream, temp);
  CUDF_CUDA_TRY(cudaMemsetAsync(offsets.data() + outer, 0, sizeof(std::int64_t), stream.get()));
  detail::candidate_count_kernel<<<detail::blocks_for(outer), detail::block_size, 0, stream.get()>>>(
    decoded_points.x.data(),
    decoded_points.y.data(),
    decoded_points.states.data(),
    point_rows,
    view,
    polygon_rows,
    outer_points,
    offsets.data());
  CUDF_CHECK_CUDA(stream.get());
  auto const policy = rmm::exec_policy_nosync(stream, temp);
  thrust::exclusive_scan(policy, offsets.begin(), offsets.end(), offsets.begin());
  auto const candidates = offsets.back_element(stream);
  GQE_EXPECTS(candidates <= std::numeric_limits<cudf::size_type>::max(),
              "The spatial join has " + std::to_string(candidates) +
                " candidate pairs (envelope matches), more than 2^31 - 1",
              std::overflow_error);

  auto const n = static_cast<std::size_t>(candidates);
  rmm::device_uvector<cudf::size_type> candidate_points(n, stream, temp);
  rmm::device_uvector<cudf::size_type> candidate_polygons(n, stream, temp);
  detail::candidate_write_kernel<<<detail::blocks_for(outer), detail::block_size, 0, stream.get()>>>(
    decoded_points.x.data(),
    decoded_points.y.data(),
    decoded_points.states.data(),
    point_rows,
    view,
    polygon_rows,
    outer_points,
    offsets.data(),
    candidate_points.data(),
    candidate_polygons.data());
  CUDF_CHECK_CUDA(stream.get());
  rmm::device_uvector<bool> matches(n, stream, temp);
  detail::refine_kernel<<<detail::blocks_for(candidates), detail::block_size, 0, stream.get()>>>(
    decoded_points.x.data(),
    decoded_points.y.data(),
    view,
    predicate,
    candidate_points.data(),
    candidate_polygons.data(),
    candidates,
    matches.data());
  CUDF_CHECK_CUDA(stream.get());
  auto const count = static_cast<std::size_t>(
    thrust::count(policy, matches.begin(), matches.end(), true));
  spatial_join_pairs out{
    std::make_unique<rmm::device_uvector<cudf::size_type>>(count, stream, mr),
    std::make_unique<rmm::device_uvector<cudf::size_type>>(count, stream, mr)};
  auto const in_pairs =
    thrust::make_zip_iterator(thrust::make_tuple(candidate_points.begin(), candidate_polygons.begin()));
  auto const out_pairs =
    thrust::make_zip_iterator(thrust::make_tuple(out.points->begin(), out.polygons->begin()));
  thrust::copy_if(policy,
                  in_pairs,
                  in_pairs + static_cast<std::ptrdiff_t>(n),
                  matches.begin(),
                  out_pairs,
                  [] __device__(bool match) { return match; });
  return out;
}

namespace detail {

std::vector<orientation_result> orientation_on_device(
  std::vector<std::array<double, 6>> const& inputs, cuda::stream_ref stream)
{
  auto const mr    = cudf::get_current_device_resource_ref();
  auto const count = static_cast<std::int64_t>(inputs.size());
  std::vector<double> flat;
  for (auto const& in : inputs) {
    flat.insert(flat.end(), in.begin(), in.end());
  }
  rmm::device_uvector<double> d_inputs(flat.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_inputs.data(),
                                flat.data(),
                                flat.size() * sizeof(double),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  rmm::device_uvector<int> indices(inputs.size(), stream, mr);
  rmm::device_uvector<double> determinants(2 * inputs.size(), stream, mr);
  orientation_kernel<<<blocks_for(count), block_size, 0, stream.get()>>>(
    d_inputs.data(), count, indices.data(), determinants.data());
  CUDF_CHECK_CUDA(stream.get());
  std::vector<int> h_indices(inputs.size());
  std::vector<double> h_determinants(2 * inputs.size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(h_indices.data(),
                                indices.data(),
                                h_indices.size() * sizeof(int),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(h_determinants.data(),
                                determinants.data(),
                                h_determinants.size() * sizeof(double),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  std::vector<orientation_result> out;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    out.push_back({h_indices[i], dd{h_determinants[2 * i], h_determinants[2 * i + 1]}});
  }
  return out;
}

}  // namespace detail

}  // namespace gqe::spatial
