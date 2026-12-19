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
// polygon distance uses the round-to-nearest intrinsics as well.

#include <gqe/executor/spatial_temporal.hpp>

#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/helpers.hpp>

#include <cub/device/device_select.cuh>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/join/join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/error.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gqe::temporal {

namespace detail {

constexpr int interval_block_size = 256;

/** @brief The number of blocks for `size` rows; one also for an empty input (evidence). */
inline unsigned int blocks_of(cudf::size_type size)
{
  return static_cast<unsigned int>(std::max<std::int64_t>(
    1, (static_cast<std::int64_t>(size) + interval_block_size - 1) / interval_block_size));
}

/** @brief Whether row `row` of a column (mask, offset) is valid. */
__device__ inline bool row_valid(cudf::bitmask_type const* mask,
                                 cudf::size_type offset,
                                 std::int64_t row)
{
  return mask == nullptr || cudf::bit_is_set(mask, static_cast<cudf::size_type>(row) + offset);
}

/**
 * @brief Writes the validity of the warp's 32 rows (the whole warp reaches the ballot; rows past
 * the end vote false) and adds its NULL rows to `nulls`.
 */
__device__ inline void write_validity(bool valid,
                                      std::int64_t row,
                                      std::int64_t size,
                                      cudf::bitmask_type* output_mask,
                                      int* nulls)
{
  auto const word      = __ballot_sync(0xFFFF'FFFFu, valid);
  auto const first_row = row - static_cast<std::int64_t>(threadIdx.x % 32);
  if (threadIdx.x % 32 == 0 && first_row < size) {
    output_mask[row / 32] = word;
    auto const rows       = static_cast<int>(size - first_row < 32 ? size - first_row : 32);
    int const invalid     = rows - __popc(word);
    if (invalid != 0) { atomicAdd(nulls, invalid); }
  }
}

struct int64_input {
  std::int64_t const* data;
  cudf::bitmask_type const* mask;
  cudf::size_type offset;
};

/** @brief One thread per row: the part of `a - b`, NULL if either is NULL. */
__global__ void ts_diff_kernel(int64_input a,
                               int64_input b,
                               cudf::size_type size,
                               int part,
                               std::int64_t* output,
                               cudf::bitmask_type* output_mask,
                               int* error,
                               int* nulls)
{
  auto const row    = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const inside = row < size;
  bool const valid =
    inside && row_valid(a.mask, a.offset, row) && row_valid(b.mask, b.offset, row);
  if (output_mask != nullptr) { write_validity(valid, row, size, output_mask, nulls); }
  if (!inside) { return; }
  if (!valid) {
    output[row] = 0;
    return;
  }
  std::int64_t const x = a.data[row];
  std::int64_t const y = b.data[row];
  // DuckDB: "Timestamp difference is out of bounds" for an INT64 overflow of x - y.
  bool const overflow = (y < 0 && x > std::numeric_limits<std::int64_t>::max() + y) ||
                        (y > 0 && x < std::numeric_limits<std::int64_t>::min() + y);
  if (overflow) {
    atomicOr(error, difference_out_of_bounds);
    output[row] = 0;
    return;
  }
  std::int64_t const delta  = x - y;
  std::int64_t const days   = delta / micros_per_day;
  std::int64_t const micros = delta % micros_per_day;
  std::int64_t value        = 0;
  switch (static_cast<difference_part>(part)) {
    case difference_part::days: value = days; break;
    case difference_part::micros: value = micros; break;
    case difference_part::positive_days: value = days > 0 ? days : 0; break;
    case difference_part::negative_days: value = days < 0 ? days : 0; break;
    case difference_part::encoded: {
      int failed = 0;
      value      = encode_interval(days, micros, failed);
      if (failed != 0) { atomicOr(error, failed); }
      break;
    }
  }
  output[row] = value;
}

/** @brief One thread per group: E of the AVG; NULL for a NULL sum or a count 0 or NULL. */
__global__ void interval_avg_kernel(int64_input p,
                                    int64_input n,
                                    int64_input u,
                                    int64_input count,
                                    cudf::size_type size,
                                    std::int64_t* output,
                                    cudf::bitmask_type* output_mask,
                                    int* error,
                                    int* nulls)
{
  auto const row    = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const inside = row < size;
  bool const valid  = inside && row_valid(p.mask, p.offset, row) &&
                     row_valid(n.mask, n.offset, row) && row_valid(u.mask, u.offset, row) &&
                     row_valid(count.mask, count.offset, row) && count.data[row] != 0;
  write_validity(valid, row, size, output_mask, nulls);
  if (!inside) { return; }
  if (!valid) {
    output[row] = 0;
    return;
  }
  int failed  = 0;
  output[row] = interval_average_of(p.data[row], n.data[row], u.data[row], count.data[row], failed);
  if (failed != 0) { atomicOr(error, failed); }
}

/**
 * @brief One thread per row: Interval::GetMicro of the encoding; 0 for a NULL row, whose data is
 * not read (it may be uninitialized; the output keeps the input's mask).
 */
__global__ void interval_micros_kernel(int64_input encoded,
                                       cudf::size_type size,
                                       std::int64_t* output)
{
  auto const row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= size) { return; }
  output[row] = row_valid(encoded.mask, encoded.offset, row)
                  ? interval_folded_micros(encoded.data[row])
                  : 0;
}

int64_input input_of(cudf::column_view const& column)
{
  return {column.data<std::int64_t>(), column.null_mask(), column.offset()};
}

void check_int64(cudf::column_view const& column, char const* function, char const* what)
{
  GQE_EXPECTS(column.type().id() == cudf::type_id::INT64,
              std::string(function) + "() expects an INT64 " + what + ", not " +
                gqe::utility::data_type_to_string(column.type()),
              std::logic_error);
}

/** @brief Throws the errors of the interval kernels. */
void throw_interval_errors(int failed)
{
  if (failed == 0) { return; }
  if ((failed & difference_out_of_bounds) != 0) {
    throw std::overflow_error("Timestamp difference is out of bounds");
  }
  if ((failed & int32_days) != 0) {
    throw std::overflow_error(
      "Overflow in addition of INT32: the days of AVG of an INTERVAL leave INT32 (GQE fails if "
      "the positive or the negative days of a group do)");
  }
  if ((failed & too_many_rows) != 0) {
    throw std::overflow_error("GQE computes AVG of an INTERVAL over at most " +
                              std::to_string(max_count) + " rows per group");
  }
  throw std::overflow_error("GQE orders and returns an INTERVAL only up to " +
                            std::to_string(max_months) + " months (about 74,000 years)");
}

}  // namespace detail

std::unique_ptr<cudf::column> timestamp_difference(cudf::column_view const& a,
                                                   cudf::column_view const& b,
                                                   difference_part part,
                                                   cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr)
{
  detail::check_int64(a, "ts_diff", "timestamp");
  detail::check_int64(b, "ts_diff", "timestamp");
  GQE_EXPECTS(a.size() == b.size(), "ts_diff() expects columns of the same size", std::logic_error);
  auto const size   = a.size();
  bool const masked = a.nullable() || b.nullable();
  auto output       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64},
    size,
    masked ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED,
    stream,
    mr);
  int const zero = 0;
  rmm::device_scalar<int> error(zero, stream, cudf::get_current_device_resource_ref());
  rmm::device_scalar<int> nulls(zero, stream, cudf::get_current_device_resource_ref());
  auto view = output->mutable_view();
  detail::ts_diff_kernel<<<detail::blocks_of(size), detail::interval_block_size, 0, stream.get()>>>(
    detail::input_of(a),
    detail::input_of(b),
    size,
    static_cast<int>(part),
    view.data<std::int64_t>(),
    masked ? view.null_mask() : nullptr,
    error.data(),
    nulls.data());
  CUDF_CHECK_CUDA(stream.get());
  detail::throw_interval_errors(error.value(stream));
  if (masked) { output->set_null_count(nulls.value(stream)); }
  return output;
}

std::unique_ptr<cudf::column> interval_average(cudf::column_view const& positive_days,
                                               cudf::column_view const& negative_days,
                                               cudf::column_view const& micros,
                                               cudf::column_view const& count,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  for (auto const* column : {&positive_days, &negative_days, &micros, &count}) {
    detail::check_int64(*column, "interval_avg", "sum or count");
    GQE_EXPECTS(column->size() == count.size(),
                "interval_avg() expects columns of the same size",
                std::logic_error);
  }
  auto const size = count.size();
  // A count of 0 is NULL: always a mask.
  auto output = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, size, cudf::mask_state::UNINITIALIZED, stream, mr);
  int const zero = 0;
  rmm::device_scalar<int> error(zero, stream, cudf::get_current_device_resource_ref());
  rmm::device_scalar<int> nulls(zero, stream, cudf::get_current_device_resource_ref());
  auto view = output->mutable_view();
  detail::interval_avg_kernel<<<detail::blocks_of(size),
                                detail::interval_block_size,
                                0,
                                stream.get()>>>(detail::input_of(positive_days),
                                                detail::input_of(negative_days),
                                                detail::input_of(micros),
                                                detail::input_of(count),
                                                size,
                                                view.data<std::int64_t>(),
                                                view.null_mask(),
                                                error.data(),
                                                nulls.data());
  CUDF_CHECK_CUDA(stream.get());
  detail::throw_interval_errors(error.value(stream));
  output->set_null_count(nulls.value(stream));
  return output;
}

std::unique_ptr<cudf::column> interval_micros(cudf::column_view const& encoded,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  detail::check_int64(encoded, "interval_micros", "interval");
  auto const size = encoded.size();
  auto output     = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::DURATION_MICROSECONDS},
    size,
    cudf::copy_bitmask(encoded, stream, mr),
    encoded.null_count(),
    stream,
    mr);
  detail::interval_micros_kernel<<<detail::blocks_of(size),
                                   detail::interval_block_size,
                                   0,
                                   stream.get()>>>(detail::input_of(encoded),
                                                   size,
                                                   output->mutable_view().data<std::int64_t>());
  CUDF_CHECK_CUDA(stream.get());
  return output;
}

}  // namespace gqe::temporal

namespace gqe::spatial {

namespace detail {

constexpr int polygon_block_size = 256;

/**
 * @brief One thread per row: decodes the L3 point (NULL rows are skipped; the decode error bits
 * of the rows that are not a 2D POINT go to `error`) and writes DuckDB's ST_DWithin of it and the
 * polygon (false for POINT EMPTY) and the validity (one warp ballot per 32 rows when
 * `output_mask` is not null).
 */
__global__ void polygon_dwithin_kernel(cudf::column_device_view const input,
                                       std::int32_t const* ring_ends,
                                       int rings,
                                       double const* x,
                                       double const* y,
                                       double limit,
                                       bool* output,
                                       cudf::bitmask_type* output_mask,
                                       int* error,
                                       int* nulls)
{
  auto const row     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const size    = static_cast<std::int64_t>(input.size());
  bool const inside  = row < size;
  bool const present = inside && input.is_valid(static_cast<cudf::size_type>(row));
  point p{0.0, 0.0, true};
  int status = decoded;
  if (present) {
    auto const text = input.element<cudf::string_view>(static_cast<cudf::size_type>(row));
    status          = decode_l3_point(text.data(), text.size_bytes(), p);
    if (status != decoded) { atomicOr(error, status); }
  }
  bool const valid = present && status == decoded;
  if (output_mask != nullptr) {
    temporal::detail::write_validity(valid, row, size, output_mask, nulls);
  }
  if (!inside) { return; }
  output[row] = valid && !p.empty && polygon_distance(p.x, p.y, ring_ends, rings, x, y) <= limit;
}

}  // namespace detail

std::optional<constant_polygon> decode_l3_polygon(char const* text, std::int64_t size)
{
  std::vector<unsigned char> wkb;
  for (std::int64_t i = 0; i < size;) {
    auto const c = static_cast<unsigned char>(text[i]);
    if (c == '\\') {
      if (i + 3 >= size || text[i + 1] != 'x') { return std::nullopt; }
      int const high = hex_digit(static_cast<unsigned char>(text[i + 2]));
      int const low  = hex_digit(static_cast<unsigned char>(text[i + 3]));
      if (high < 0 || low < 0) { return std::nullopt; }
      wkb.push_back(static_cast<unsigned char>(high * 16 + low));
      i += 4;
    } else if (c <= 0x7F) {
      wkb.push_back(c);
      i += 1;
    } else {
      return std::nullopt;
    }
  }
  std::size_t at  = 0;
  auto const word = [&](int bytes) -> std::optional<std::uint64_t> {
    if (at + static_cast<std::size_t>(bytes) > wkb.size()) { return std::nullopt; }
    auto const value = wkb_word(wkb.data(), static_cast<int>(at), bytes, false);
    at += static_cast<std::size_t>(bytes);
    return value;
  };
  if (wkb.empty() || wkb[0] != 1) { return std::nullopt; }
  at              = 1;
  auto const type = word(4);
  if (!type || *type != 3) { return std::nullopt; }
  auto const rings = word(4);
  if (!rings || *rings == 0 || *rings > static_cast<std::uint64_t>(max_polygon_rings)) {
    return std::nullopt;
  }
  constant_polygon polygon;
  for (std::uint64_t k = 0; k < *rings; ++k) {
    auto const vertices = word(4);
    if (!vertices || *vertices < 4 ||
        polygon.x.size() + *vertices > static_cast<std::uint64_t>(max_polygon_vertices)) {
      return std::nullopt;
    }
    auto const first = polygon.x.size();
    for (std::uint64_t v = 0; v < *vertices; ++v) {
      auto const xb = word(8);
      auto const yb = word(8);
      if (!xb || !yb) { return std::nullopt; }
      polygon.x.push_back(double_from_bits(*xb));
      polygon.y.push_back(double_from_bits(*yb));
    }
    // Closed: the last vertex is the first (bit for bit, as gqe-cli checks it).
    auto const last = polygon.x.size() - 1;
    if (std::memcmp(&polygon.x[first], &polygon.x[last], sizeof(double)) != 0 ||
        std::memcmp(&polygon.y[first], &polygon.y[last], sizeof(double)) != 0) {
      return std::nullopt;
    }
    polygon.ring_ends.push_back(static_cast<std::int32_t>(polygon.x.size()));
  }
  if (at != wkb.size()) { return std::nullopt; }
  return polygon;
}

std::unique_ptr<cudf::column> point_polygon_dwithin(cudf::column_view const& points,
                                                    constant_polygon const& polygon,
                                                    double limit,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(points.type().id() == cudf::type_id::STRING,
              "ST_DWithin expects the STRING text of a geometry, not " +
                gqe::utility::data_type_to_string(points.type()),
              std::logic_error);
  auto const rings = static_cast<int>(polygon.ring_ends.size());
  bool shape_ok    = rings >= 1 && rings <= max_polygon_rings && polygon.x.size() == polygon.y.size() &&
                  polygon.x.size() <= static_cast<std::size_t>(max_polygon_vertices) &&
                  polygon.ring_ends.back() == static_cast<std::int32_t>(polygon.x.size());
  std::int64_t previous = 0;
  for (int k = 0; shape_ok && k < rings; ++k) {
    std::int64_t const end = polygon.ring_ends[k];
    shape_ok = end >= previous + 4 && end <= static_cast<std::int64_t>(polygon.x.size());
    previous = end;
  }
  GQE_EXPECTS(shape_ok,
              "ST_DWithin expects a constant POLYGON of 1 to " +
                std::to_string(max_polygon_rings) + " rings of at least 4 vertices, at most " +
                std::to_string(max_polygon_vertices) + " vertices",
              std::invalid_argument);
  auto const size   = points.size();
  bool const masked = points.nullable();
  auto output       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8},
    size,
    masked ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED,
    stream,
    mr);
  auto const temporary = cudf::get_current_device_resource_ref();
  rmm::device_uvector<std::int32_t> ends(polygon.ring_ends.size(), stream, temporary);
  rmm::device_uvector<double> xs(polygon.x.size(), stream, temporary);
  rmm::device_uvector<double> ys(polygon.y.size(), stream, temporary);
  CUDF_CUDA_TRY(cudaMemcpyAsync(ends.data(),
                                polygon.ring_ends.data(),
                                polygon.ring_ends.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(xs.data(),
                                polygon.x.data(),
                                polygon.x.size() * sizeof(double),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(ys.data(),
                                polygon.y.data(),
                                polygon.y.size() * sizeof(double),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  auto const d_points = cudf::column_device_view::create(points, stream);
  int const zero      = decoded;
  rmm::device_scalar<int> error(zero, stream, temporary);
  rmm::device_scalar<int> nulls(zero, stream, temporary);
  auto view         = output->mutable_view();
  auto const blocks = std::max<std::int64_t>(
    1, (static_cast<std::int64_t>(size) + detail::polygon_block_size - 1) / detail::polygon_block_size);
  detail::polygon_dwithin_kernel<<<static_cast<unsigned int>(blocks),
                                   detail::polygon_block_size,
                                   0,
                                   stream.get()>>>(*d_points,
                                                   ends.data(),
                                                   rings,
                                                   xs.data(),
                                                   ys.data(),
                                                   limit,
                                                   view.data<bool>(),
                                                   masked ? view.null_mask() : nullptr,
                                                   error.data(),
                                                   nulls.data());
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
      "GQE supports ST_DWithin of a constant POLYGON only with 2D POINT geometries (the rule-L3 "
      "text of their WKB), not a value with" +
      reasons);
  }
  if (masked) { output->set_null_count(nulls.value(stream)); }
  return output;
}

namespace detail {

constexpr int extend_block_size = 256;

/** @brief The grid of a grid-stride loop over `n` items. */
unsigned int extend_blocks(std::size_t n)
{
  auto const blocks = (n + extend_block_size - 1) / extend_block_size;
  return static_cast<unsigned int>(std::clamp<std::size_t>(blocks, 1, 65'535));
}

/**
 * @brief Marks every probe row of a pair: an atomic OR into the row's word, so a row in many
 * pairs is marked once whatever the order (no scatter of repeated indices). A position outside
 * [0, probe_rows) sets `words[probe_rows]`.
 */
__global__ void left_join_mark_kernel(cudf::size_type const* left,
                                      std::size_t matches,
                                      cudf::size_type probe_rows,
                                      int* words)
{
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < matches;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    auto const row = left[i];
    if (row < 0 || row >= probe_rows) {
      atomicOr(words + probe_rows, 1);
    } else {
      atomicOr(words + row, 1);
    }
  }
}

/** @brief Whether a probe row has no mark. */
struct is_unmarked {
  int const* words;
  __device__ bool operator()(cudf::size_type row) const { return words[row] == 0; }
};

/** @brief The pairs, then each unmatched row with `cudf::JoinNoMatch`. */
__global__ void left_join_append_kernel(cudf::size_type const* left,
                                        cudf::size_type const* right,
                                        std::size_t matches,
                                        cudf::size_type const* unmatched,
                                        std::size_t rows,
                                        cudf::size_type* out_left,
                                        cudf::size_type* out_right)
{
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < rows;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (i < matches) {
      out_left[i]  = left[i];
      out_right[i] = right[i];
    } else {
      out_left[i]  = unmatched[i - matches];
      out_right[i] = cudf::JoinNoMatch;
    }
  }
}

}  // namespace detail

left_join_rows extend_left_join(cudf::size_type const* left,
                                cudf::size_type const* right,
                                std::size_t matches,
                                cudf::size_type probe_rows,
                                int* words,
                                bool count_only,
                                cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(probe_rows > 0, "extend_left_join expects probe rows", std::logic_error);
  auto const temporary = cudf::get_current_device_resource_ref();
  auto const n         = static_cast<std::size_t>(probe_rows);
  // words[0, n): the marks; words[n]: the error word; words[n + 1]: cub's selected count.
  if (matches == 0) {
    utility::evidence_op_dispatch_skipped("mark", "skipped_empty");
  } else {
    utility::evidence_op_dispatch("mark");
    detail::left_join_mark_kernel<<<detail::extend_blocks(matches),
                                    detail::extend_block_size,
                                    0,
                                    stream.get()>>>(left, matches, probe_rows, words);
    CUDF_CHECK_CUDA(stream.get());
  }
  // The unmatched rows in ascending order.
  rmm::device_uvector<cudf::size_type> unmatched(n, stream, temporary);
  auto const rows_in = thrust::counting_iterator<cudf::size_type>(0);
  detail::is_unmarked const select{words};
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                      temp_bytes,
                                      rows_in,
                                      unmatched.data(),
                                      words + n + 1,
                                      probe_rows,
                                      select,
                                      stream.get()));
  rmm::device_buffer temp(temp_bytes, stream, temporary);
  utility::evidence_op_dispatch("select");
  CUDF_CUDA_TRY(cub::DeviceSelect::If(temp.data(),
                                      temp_bytes,
                                      rows_in,
                                      unmatched.data(),
                                      words + n + 1,
                                      probe_rows,
                                      select,
                                      stream.get()));
  // Part of the selection: the error word and the selected count (8 bytes).
  std::array<int, 2> host{};
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    host.data(), words + n, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  GQE_EXPECTS(host[0] == 0,
              "extend_left_join: a probe position outside the probe batch",
              std::logic_error);
  auto const extra = static_cast<std::size_t>(host[1]);
  auto const rows  = matches + extra;
  if (rows > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
    throw std::overflow_error("GQE's LEFT join batch of " + std::to_string(rows) +
                              " rows exceeds cudf::size_type");
  }
  left_join_rows out{rmm::device_uvector<cudf::size_type>(0, stream, mr),
                     rmm::device_uvector<cudf::size_type>(0, stream, mr),
                     rows};
  // rows >= probe_rows > 0: every probe row is in a pair or unmatched.
  if (count_only) {
    utility::evidence_op_dispatch_skipped("append", "count_only");
    return out;
  }
  out.left.resize(rows, stream);
  out.right.resize(rows, stream);
  utility::evidence_op_dispatch("append");
  detail::left_join_append_kernel<<<detail::extend_blocks(rows),
                                    detail::extend_block_size,
                                    0,
                                    stream.get()>>>(
    left, right, matches, unmatched.data(), rows, out.left.data(), out.right.data());
  CUDF_CHECK_CUDA(stream.get());
  return out;
}

}  // namespace gqe::spatial
