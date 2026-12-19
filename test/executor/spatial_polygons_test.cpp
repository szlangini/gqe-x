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

// Spatial S2: ST_Within and ST_Intersects of a 2D point and a POLYGON or MULTIPOLYGON (GEOS
// 3.14.1's point location, as DuckDB 1.5.6 with spatial 04270fe evaluates them) on the GPU,
// against DuckDB. The tables are the Flight fixture's (test/resource/gqex_tpch_sf0.01/trip and
// zone, read with cuDF); the expected values come from spatial_polygons_duckdb.py, which also
// checks its Python port of GEOS against DuckDB on all 15,132 (trip, zone) pairs. This file is
// compiled with -ffp-contract=off (test/CMakeLists.txt): the host reference must not fuse a
// multiply and an add either.

#include <gqe/executor/eval.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/executor/spatial_polygons.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/scalar_function.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using gqe::spatial::polygon_predicate;

/** @brief The DuckDB predicates of one zone over the designed trips (t_tripkey 1 to 64): N NULL,
 * 0 neither, 1 intersects only, 3 within and intersects. */
struct zone_sample {
  std::int64_t zonekey;
  char const* predicates;
};

// spatial_polygons_duckdb.py, "C++" (DuckDB 1.5.6).
constexpr zone_sample duckdb_zones[] = {
  {2, "33000000003333000N1100000000000000000000000000000030000033330000"},
  {3, "00000000000000000N0031110110100000000000000000000000000000000000"},
  {4, "00000000000000000N0031110113130000000000000000000000000000000000"},
  {5, "00000000000000000N0000000000000130000000000000000000000000000000"},
  {6, "00000000000000000N0000000000000000033110000000000000000000000000"},
  {7, "00000000000000000N0000000000000000000001133000000000000000003333"},
  {8, "00000000000000000N0000000000000000000000000100000000000000000000"},
  {9, "00000000000000000N0000000000000000000000000001030000000000000000"},
  {10, "00000000000000000N0000000000000000000000000000000000000000000000"},
  {11, "00000000000000000N0000000000000000000000000000000000000000000000"},
  {12, "NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN"},
  {13, "00000000000000000N0031113330100000000000000000000000000000000000"},
  {434037, "33111001330113000N0300000000000000000000000000003000003300330000"},
};
constexpr int designed_trips = 64;

/** @brief An orientation sample: segment p1 -> p2, point q (bits), GEOS's orientation index and
 * the sign of the plain double determinant (which differs: the filter fails and the double-double
 * determinant decides). */
struct orientation_sample {
  std::uint64_t p1x, p1y, p2x, p2y, qx, qy;
  int geos;
  int plain;
};

// spatial_polygons_duckdb.py, "The double-double orientation samples".
constexpr orientation_sample orientation_samples[] = {
  {0xC05BFE9E30EE298EULL, 0x4041F59BB6E5675BULL, 0xC05BF650A440B145ULL, 0x40420BB4C2E81FB2ULL, 0xC05BFA930EEE9B9AULL, 0x4042005EAB907D2CULL, -1, 0},
  {0xC05C0685EC5AA316ULL, 0x4041E6A5724EDFC5ULL, 0xC05BFE9E30EE298EULL, 0x4041F59BB6E5675BULL, 0xC05C05A9FDE93012ULL, 0x4041E845B48E0B59ULL, 1, 0},
  {0xC05C09879510A3D4ULL, 0x40416CF0D5DEB859ULL, 0xC05C0C9D9764A8A4ULL, 0x4041845E1307267EULL, 0xC05C0C7461647990ULL, 0x404183253A3C315DULL, 1, 0},
  {0xC05BB6328BF5E18CULL, 0x4041ACCCCCCCCCCDULL, 0xC05BC0D97DE89E33ULL, 0x404196F64005553AULL, 0xC05BB9D6DFD27679ULL, 0x4041A5556BEFE33BULL, 1, 0},
  {0xC05BC960B57D3242ULL, 0x4041ED3E95059B7CULL, 0xC05BBD7EA6E2E662ULL, 0x4041DFBA76BEE321ULL, 0xC05BC605554E38D4ULL, 0x4041E96D1AD72D10ULL, 1, 0},
  {0xC05BF650A440B145ULL, 0x40420BB4C2E81FB2ULL, 0xC05BE9999999999AULL, 0x404209BCCC3E9641ULL, 0xC05BF27BC1B079D4ULL, 0x40420B1CE5338E6FULL, 1, 0},
  {0xC05BDCE79D431387ULL, 0x40420B8F060297E0ULL, 0xC05BCFD10D1B5808ULL, 0x4042061DC5925571ULL, 0xC05BD646BEA4D585ULL, 0x404208CD6BB5FBCEULL, -1, 0},
  {0xC05BE9999999999AULL, 0x404157EC5D50B313ULL, 0xC05BF43480ABF389ULL, 0x40415DA47DAE4EFBULL, 0xC05BED0E48992079ULL, 0x404159C977B95DC6ULL, -1, 0},
  {0xC05BDCCCCCCCCCCDULL, 0x4041A66666666666ULL, 0xC05BE147AE147AE1ULL, 0x4041B47AE147AE14ULL, 0xC05BDE2555B44479ULL, 0x4041AAA1393DDE83ULL, 1, 0},
  {0xC05BDCCCCCCCCCCDULL, 0x4041A66666666666ULL, 0xC05BE147AE147AE1ULL, 0x4041B47AE147AE14ULL, 0xC05BDFF019D7E61FULL, 0x4041B0430F64B5FBULL, 1, 0},
  {0xC05BDCCCCCCCCCCDULL, 0x4041A66666666666ULL, 0xC05BE147AE147AE1ULL, 0x4041B47AE147AE14ULL, 0xC05BDD3F37AEE3B0ULL, 0x4041A7CDFF761C0BULL, -1, 0},
  {0xC05BDCCCCCCCCCCDULL, 0x4041A66666666666ULL, 0xC05BE147AE147AE1ULL, 0x4041B47AE147AE14ULL, 0xC05BDE96FBA24D29ULL, 0x4041AC06674E8C1AULL, -1, 0},
  {0x4059200000000000ULL, 0x3FD0000000000000ULL, 0x405BB00000000000ULL, 0x3FF8000000000000ULL, 0x4059AAE127666BA8ULL, 0x3FE077E00F9C6B07ULL, 1, 0},
  {0x405BB00000000000ULL, 0x3FF8000000000000ULL, 0x4059C80000000000ULL, 0x401C000000000000ULL, 0x405B70452F0D06CBULL, 0x4001BF020D839590ULL, 1, 0},
  {0x405BB00000000000ULL, 0x3FF8000000000000ULL, 0x4059C80000000000ULL, 0x401C000000000000ULL, 0x405A42D0DE244E98ULL, 0x4016769575F84297ULL, 1, 0},
  {0x405BB00000000000ULL, 0x3FF8000000000000ULL, 0x4059C80000000000ULL, 0x401C000000000000ULL, 0x405AA228C6B0BE14ULL, 0x40122A3A30B0162EULL, 1, 0},
};

double from_bits(std::uint64_t bits) { return std::bit_cast<double>(bits); }
std::uint64_t to_bits(double value) { return std::bit_cast<std::uint64_t>(value); }

/** @brief A fixture table's columns as host strings (nullopt for NULL) and integers. */
struct fixture_table {
  std::vector<std::int64_t> keys;
  std::vector<std::optional<std::string>> geometries;
};

fixture_table read_fixture(std::string const& table, std::string const& key, std::string const& g)
{
  fixture_table out;
  for (int part = 0; part < 2; ++part) {
    auto const path = std::string(TEST_RESOURCE_DIR) + "gqex_tpch_sf0.01/" + table + "/" + table +
                      "_" + std::to_string(part) + ".parquet";
    if (FILE* f = std::fopen(path.c_str(), "rb"); f != nullptr) {
      std::fclose(f);
    } else {
      continue;
    }
    auto const options =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{path}).column_names({key, g}).build();
    auto const result  = cudf::io::read_parquet(options);
    auto const columns = result.tbl->view();
    auto const [keys, keys_mask] = cudf::test::to_host<std::int64_t>(columns.column(0));
    auto const [texts, texts_mask] = cudf::test::to_host<std::string>(columns.column(1));
    for (cudf::size_type i = 0; i < columns.num_rows(); ++i) {
      out.keys.push_back(keys[i]);
      bool const valid = !columns.column(1).nullable() || cudf::bit_is_set(texts_mask.data(), i);
      out.geometries.push_back(valid ? std::optional<std::string>(texts[i]) : std::nullopt);
    }
  }
  // Key order (the files split the keys by parity).
  std::vector<std::size_t> order(out.keys.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](auto a, auto b) { return out.keys[a] < out.keys[b]; });
  fixture_table sorted;
  for (auto const i : order) {
    sorted.keys.push_back(out.keys[i]);
    sorted.geometries.push_back(out.geometries[i]);
  }
  return sorted;
}

cudf::test::strings_column_wrapper strings_column(
  std::vector<std::optional<std::string>> const& texts)
{
  std::vector<std::string> values;
  std::vector<bool> valid;
  for (auto const& text : texts) {
    values.push_back(text.value_or(""));
    valid.push_back(text.has_value());
  }
  return cudf::test::strings_column_wrapper(values.begin(), values.end(), valid.begin());
}

std::vector<std::optional<bool>> host_bools(cudf::column_view const& column)
{
  auto const [data, mask] = cudf::test::to_host<bool>(column);
  std::vector<std::optional<bool>> values;
  for (cudf::size_type i = 0; i < column.size(); ++i) {
    bool const valid = !column.nullable() || cudf::bit_is_set(mask.data(), i);
    values.push_back(valid ? std::optional<bool>(data[i]) : std::nullopt);
  }
  return values;
}

/** @brief DuckDB's character for a (within, intersects) pair. */
char code(std::optional<bool> within, std::optional<bool> intersects)
{
  if (!within.has_value() || !intersects.has_value()) { return 'N'; }
  return static_cast<char>('0' + 2 * static_cast<int>(*within) + static_cast<int>(*intersects));
}

/** @brief DuckDB's VARCHAR of a BLOB (rule L3). */
std::string l3_text(std::vector<unsigned char> const& bytes)
{
  std::string text;
  for (auto const c : bytes) {
    if (c >= 0x20 && c <= 0x7E && c != 0x22 && c != 0x27 && c != 0x5C) {
      text.push_back(static_cast<char>(c));
    } else {
      char escape[5];
      std::snprintf(escape, sizeof(escape), "\\x%02X", c);
      text += escape;
    }
  }
  return text;
}

/** @brief Little-endian WKB writer. */
struct wkb {
  std::vector<unsigned char> bytes;
  wkb& u8(unsigned v)
  {
    bytes.push_back(static_cast<unsigned char>(v));
    return *this;
  }
  wkb& u32(std::uint32_t v)
  {
    for (int k = 0; k < 4; ++k) {
      bytes.push_back(static_cast<unsigned char>((v >> (8 * k)) & 0xFF));
    }
    return *this;
  }
  wkb& f64(double v)
  {
    auto const bits = to_bits(v);
    for (int k = 0; k < 8; ++k) {
      bytes.push_back(static_cast<unsigned char>((bits >> (8 * k)) & 0xFF));
    }
    return *this;
  }
  wkb& ring(std::vector<std::pair<double, double>> const& points)
  {
    u32(static_cast<std::uint32_t>(points.size()));
    for (auto const& [x, y] : points) {
      f64(x).f64(y);
    }
    return *this;
  }
  [[nodiscard]] std::string text() const { return l3_text(bytes); }
};

std::string point_text(double x, double y) { return wkb{}.u8(1).u32(1).f64(x).f64(y).text(); }

std::vector<std::pair<double, double>> const square{
  {0.0, 0.0}, {10.0, 0.0}, {10.0, 10.0}, {0.0, 10.0}, {0.0, 0.0}};

std::string square_text() { return wkb{}.u8(1).u32(3).u32(1).ring(square).text(); }

/** @brief The predicates of `points` x `zones` (every pair, point-major) on the GPU. */
std::pair<std::vector<std::optional<bool>>, std::vector<std::optional<bool>>> device_pairs(
  std::vector<std::optional<std::string>> const& points,
  std::vector<std::optional<std::string>> const& zones)
{
  std::vector<std::optional<std::string>> left;
  std::vector<std::optional<std::string>> right;
  for (auto const& p : points) {
    for (auto const& z : zones) {
      left.push_back(p);
      right.push_back(z);
    }
  }
  auto const l = strings_column(left);
  auto const r = strings_column(right);
  auto const within =
    gqe::spatial::spatial_point_polygon_predicate(l, r, polygon_predicate::within);
  auto const intersects =
    gqe::spatial::spatial_point_polygon_predicate(l, r, polygon_predicate::intersects);
  return {host_bools(within->view()), host_bools(intersects->view())};
}

std::optional<bool> host_predicate(std::optional<std::string> const& point,
                                   std::optional<std::string> const& polygon,
                                   polygon_predicate predicate)
{
  if (!point || !polygon) { return std::nullopt; }
  return gqe::spatial::host_point_polygon_predicate(*point, *polygon, predicate);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Host: GEOS's orientation index (filter, then double-double arithmetic).

TEST(SpatialOrientationTest, DoubleDoubleSignsAsGeos)
{
  for (auto const& s : orientation_samples) {
    double const p1x = from_bits(s.p1x), p1y = from_bits(s.p1y), p2x = from_bits(s.p2x),
                 p2y = from_bits(s.p2y), qx = from_bits(s.qx), qy = from_bits(s.qy);
    EXPECT_EQ(gqe::spatial::orientation_filter(p1x, p1y, p2x, p2y, qx, qy),
              gqe::spatial::orientation_filter_failed);
    EXPECT_EQ(gqe::spatial::orientation_index(p1x, p1y, p2x, p2y, qx, qy), s.geos);
    double const plain = (p2x - p1x) * (qy - p2y) - (p2y - p1y) * (qx - p2x);
    EXPECT_EQ((plain > 0) - (plain < 0), s.plain);
    EXPECT_NE(s.geos, s.plain);
  }
  // Collinear, exactly representable: the filter decides 0 (on the segment).
  EXPECT_EQ(gqe::spatial::orientation_index(0.0, 0.0, 10.0, 1.0, 5.0, 0.5), 0);
  EXPECT_EQ(gqe::spatial::orientation_index(0.0, 0.0, 10.0, 1.0, 5.0, 0.75), 1);
  EXPECT_EQ(gqe::spatial::orientation_index(0.0, 0.0, 10.0, 1.0, 5.0, 0.25), -1);
}

TEST(SpatialOrientationTest, AFusedMultiplyAddWouldChangeTheDoubleDoubleDeterminant)
{
  // GEOS (DD::selfMultiply) splits the factors and adds the partial products, each operation
  // rounded on its own. Fusing `hx * hy - C` with C = a.hi * y.hi (what a contracting compiler
  // may emit: C's product unrounded) changes the determinants of the samples. (Codex
  // review-spatial-r1 F3: fusing hx * hy instead changes nothing, hx * hy being exact.)
  int changed = 0;
  for (auto const& s : orientation_samples) {
    double const p1x = from_bits(s.p1x), p1y = from_bits(s.p1y), p2x = from_bits(s.p2x),
                 p2y = from_bits(s.p2y), qx = from_bits(s.qx), qy = from_bits(s.qy);
    auto const separate = gqe::spatial::orientation_determinant(p1x, p1y, p2x, p2y, qx, qy);
    // The same product with the first partial product fused.
    auto const fused_multiply = [](gqe::spatial::dd a, gqe::spatial::dd y) {
      double const split = 134217729.0;
      double C = split * a.hi, hx = C - a.hi, c = split * y.hi;
      hx       = C - hx;
      double const tx = a.hi - hx;
      double hy       = c - y.hi;
      C               = a.hi * y.hi;
      hy              = c - hy;
      double const ty = y.hi - hy;
      c = (((std::fma(-a.hi, y.hi, hx * hy) + hx * ty) + tx * hy) + tx * ty) + (a.hi * y.lo + a.lo * y.hi);
      double const zhi = C + c;
      hx               = C - zhi;
      return gqe::spatial::dd{zhi, c + hx};
    };
    using gqe::spatial::dd;
    auto const dx1 = gqe::spatial::dd_add(dd{p2x, 0.0}, dd{-p1x, 0.0});
    auto const dy1 = gqe::spatial::dd_add(dd{p2y, 0.0}, dd{-p1y, 0.0});
    auto const dx2 = gqe::spatial::dd_add(dd{qx, 0.0}, dd{-p2x, 0.0});
    auto const dy2 = gqe::spatial::dd_add(dd{qy, 0.0}, dd{-p2y, 0.0});
    auto const m2  = fused_multiply(dy1, dx2);
    auto const fused =
      gqe::spatial::dd_add(fused_multiply(dx1, dy2), dd{-1 * m2.hi, -1 * m2.lo});
    changed += to_bits(fused.hi) != to_bits(separate.hi) || to_bits(fused.lo) != to_bits(separate.lo);
  }
  EXPECT_GT(changed, 0);
}

TEST(SpatialOrientationTest, DeviceDeterminantsAreBitIdenticalToTheHost)
{
  std::vector<std::array<double, 6>> inputs;
  for (auto const& s : orientation_samples) {
    inputs.push_back({from_bits(s.p1x),
                      from_bits(s.p1y),
                      from_bits(s.p2x),
                      from_bits(s.p2y),
                      from_bits(s.qx),
                      from_bits(s.qy)});
  }
  // Seeded points around the samples' segments, most of them decided by the filter.
  std::uint64_t state = 2026;
  auto next           = [&]() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  for (int i = 0; i < 4096; ++i) {
    auto const& s  = orientation_samples[i % std::size(orientation_samples)];
    double const t = static_cast<double>(next() >> 11) / 9007199254740992.0;
    double const x = from_bits(s.p1x) + t * (from_bits(s.p2x) - from_bits(s.p1x));
    double const y = from_bits(s.p1y) + t * (from_bits(s.p2y) - from_bits(s.p1y));
    inputs.push_back({from_bits(s.p1x),
                      from_bits(s.p1y),
                      from_bits(s.p2x),
                      from_bits(s.p2y),
                      std::nextafter(x, (i & 1) ? 1e300 : -1e300),
                      y});
  }
  auto const device = gqe::spatial::detail::orientation_on_device(inputs);
  ASSERT_EQ(device.size(), inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto const& [p1x, p1y, p2x, p2y, qx, qy] = inputs[i];
    auto const host = gqe::spatial::orientation_determinant(p1x, p1y, p2x, p2y, qx, qy);
    EXPECT_EQ(device[i].index, gqe::spatial::orientation_index(p1x, p1y, p2x, p2y, qx, qy)) << i;
    EXPECT_EQ(to_bits(device[i].determinant.hi), to_bits(host.hi)) << i;
    EXPECT_EQ(to_bits(device[i].determinant.lo), to_bits(host.lo)) << i;
  }
}

// ---------------------------------------------------------------------------------------------
// GPU: the predicates over the fixture.

TEST(SpatialPolygonsKernelTest, DesignedPairsAsDuckDB)
{
  auto const trips = read_fixture("trip", "t_tripkey", "t_pickuploc");
  auto const zones = read_fixture("zone", "z_zonekey", "z_boundary");
  ASSERT_EQ(zones.keys.size(), std::size(duckdb_zones));
  ASSERT_GE(trips.keys.size(), static_cast<std::size_t>(designed_trips));
  std::vector<std::optional<std::string>> const designed(trips.geometries.begin(),
                                                         trips.geometries.begin() + designed_trips);
  auto const [within, intersects] = device_pairs(designed, zones.geometries);
  for (std::size_t z = 0; z < zones.keys.size(); ++z) {
    ASSERT_EQ(zones.keys[z], duckdb_zones[z].zonekey);
    std::string got;
    for (int t = 0; t < designed_trips; ++t) {
      auto const i = static_cast<std::size_t>(t) * zones.keys.size() + z;
      got.push_back(code(within[i], intersects[i]));
    }
    EXPECT_EQ(got, duckdb_zones[z].predicates) << "zone " << zones.keys[z];
  }
}

TEST(SpatialPolygonsKernelTest, AllPairsEqualTheHostPort)
{
  auto const trips = read_fixture("trip", "t_tripkey", "t_pickuploc");
  auto const zones = read_fixture("zone", "z_zonekey", "z_boundary");
  auto const [within, intersects] = device_pairs(trips.geometries, zones.geometries);
  std::size_t i = 0;
  for (auto const& t : trips.geometries) {
    for (auto const& z : zones.geometries) {
      EXPECT_EQ(within[i], host_predicate(t, z, polygon_predicate::within)) << i;
      EXPECT_EQ(intersects[i], host_predicate(t, z, polygon_predicate::intersects)) << i;
      ++i;
    }
  }
}

TEST(SpatialPolygonsKernelTest, FailsLoudlyOnOtherGeometries)
{
  auto const bad = read_fixture("gqex_spatial_badzone", "k", "g");
  ASSERT_EQ(bad.keys.size(), 12u);
  auto const point = point_text(5.0, 5.0);
  for (std::size_t k = 0; k < bad.keys.size(); ++k) {
    auto const points   = strings_column({point});
    auto const polygons = strings_column({bad.geometries[k]});
    for (auto const predicate : {polygon_predicate::within, polygon_predicate::intersects}) {
      try {
        gqe::spatial::spatial_point_polygon_predicate(points, polygons, predicate);
        ADD_FAILURE() << "badzone " << bad.keys[k] << " evaluated";
      } catch (std::invalid_argument const& e) {
        EXPECT_NE(std::string(e.what()).find("only of a 2D POINT and a POLYGON or MULTIPOLYGON"),
                  std::string::npos)
          << e.what();
      }
      EXPECT_THROW(gqe::spatial::spatial_join(points, polygons, predicate), std::invalid_argument);
    }
  }
  // A polygon as the point, a point with one NaN or an infinite coordinate, a broken escape.
  double const nan = std::nan("");
  for (auto const& p : {square_text(),
                        point_text(nan, 1.0),
                        point_text(INFINITY, 1.0),
                        std::string("\\x0")}) {
    auto const points   = strings_column({p});
    auto const polygons = strings_column({square_text()});
    EXPECT_THROW(
      gqe::spatial::spatial_point_polygon_predicate(points, polygons, polygon_predicate::within),
      std::invalid_argument)
      << p;
    EXPECT_THROW(gqe::spatial::spatial_join(points, polygons, polygon_predicate::intersects),
                 std::invalid_argument)
      << p;
  }
  // NULL rows are not decoded: NULL (scalar), no pair (join).
  auto const points   = strings_column({std::nullopt, point_text(1.0, 1.0)});
  auto const polygons = strings_column({square_text(), std::nullopt});
  auto const result =
    gqe::spatial::spatial_point_polygon_predicate(points, polygons, polygon_predicate::within);
  EXPECT_EQ(host_bools(result->view()),
            (std::vector<std::optional<bool>>{std::nullopt, std::nullopt}));
}

TEST(SpatialPolygonsKernelTest, GeometryCheckAcceptsPointsAndPolygons)
{
  auto const zones = read_fixture("zone", "z_zonekey", "z_boundary");
  auto const trips = read_fixture("trip", "t_tripkey", "t_pickuploc");
  for (auto const* table : {&zones, &trips}) {
    auto const column  = strings_column(table->geometries);
    auto const checked = gqe::spatial::spatial_geometry_check(column);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked->view(), column);
  }
  // gqex_spatial_badzone holds values the predicates refuse; k = 2 is a 2D POINT, which
  // ST_GeomFromWKB accepts (only the polygon operand of the predicates refuses it).
  auto const bad = read_fixture("gqex_spatial_badzone", "k", "g");
  ASSERT_EQ(bad.keys.size(), 12u);
  for (std::size_t i = 0; i < bad.keys.size(); ++i) {
    auto const column = strings_column({bad.geometries[i]});
    if (bad.keys[i] == 2) {
      auto const checked = gqe::spatial::spatial_geometry_check(column);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked->view(), column);
    } else {
      EXPECT_THROW(std::ignore = gqe::spatial::spatial_geometry_check(column), std::invalid_argument)
        << "k = " << bad.keys[i];
    }
  }
}

TEST(SpatialPolygonsKernelTest, EmptyAndSlicedColumns)
{
  auto const empty = strings_column({});
  auto const none =
    gqe::spatial::spatial_point_polygon_predicate(empty, empty, polygon_predicate::within);
  EXPECT_EQ(none->size(), 0);
  auto const pairs = gqe::spatial::spatial_join(empty, empty, polygon_predicate::within);
  EXPECT_EQ(pairs.points->size(), 0u);
  // Offsets into both columns.
  auto const points = strings_column(
    {point_text(50.0, 50.0), point_text(1.0, 1.0), point_text(5.0, 0.0), point_text(11.0, 1.0)});
  auto const polygons = strings_column({point_text(0.0, 0.0), square_text(), square_text(), square_text()});
  auto const p        = cudf::slice(points, {1, 4})[0];
  auto const g        = cudf::slice(polygons, {1, 4})[0];
  auto const within =
    gqe::spatial::spatial_point_polygon_predicate(p, g, polygon_predicate::within);
  auto const intersects =
    gqe::spatial::spatial_point_polygon_predicate(p, g, polygon_predicate::intersects);
  EXPECT_EQ(host_bools(within->view()), (std::vector<std::optional<bool>>{true, false, false}));
  EXPECT_EQ(host_bools(intersects->view()), (std::vector<std::optional<bool>>{true, true, false}));
}

TEST(SpatialPolygonsKernelTest, RowsAcrossBlocksDecodeIndependently)
{
  // Codex review-spatial-r1 F1: the decoder read the next row's first part and ring offsets
  // before that row's thread had written them (a square followed by empty MULTIPOLYGONs could
  // lose its match). 64 blocks of 256 rows: a square at the last lane of each block, empty rows
  // at the first lane of the next, mixed kinds in between and a long run of empty rows before a
  // last square; decoded repeatedly (fresh allocations).
  std::vector<std::pair<double, double>> const hole{
    {0.5, 0.5}, {2.0, 0.5}, {2.0, 2.0}, {0.5, 2.0}, {0.5, 0.5}};
  std::string const kinds[] = {
    square_text(),                                                              // A
    wkb{}.u8(1).u32(6).u32(0).text(),                                           // B
    wkb{}.u8(1).u32(3).u32(0).text(),                                           // C
    wkb{}.u8(1).u32(6).u32(2).u8(1).u32(3).u32(0).u8(1).u32(3).u32(1).ring(square).text(),  // D
    wkb{}.u8(1).u32(3).u32(2).ring(square).ring(hole).text(),                   // E
  };
  // DuckDB 1.5.6 (ST_Within, ST_Intersects) of POINT(1 1), POINT(0 5), POINT(50 50) and the
  // kinds A..E: A TT FT FF, B FF FF FF, C FF FF FF, D TT FT FF, E FF FT FF.
  constexpr char const* duckdb[3] = {"TTFFFFTTFF", "FTFFFFFTFT", "FFFFFFFFFF"};
  std::vector<std::optional<std::string>> polygons;
  std::vector<int> kind_of;
  int constexpr rows = 64 * 256;
  for (int i = 0; i < rows; ++i) {
    int kind = (i * 7 + i / 13) % 6;  // 5: NULL
    if (i % 256 == 255) { kind = 0; }
    if (i % 256 == 0) { kind = 1; }
    if (i >= rows - 3000) { kind = i == rows - 1 ? 0 : 1 + i % 2; }
    kind_of.push_back(kind);
    polygons.push_back(kind == 5 ? std::nullopt : std::optional<std::string>(kinds[kind]));
  }
  std::vector<std::optional<std::string>> const probes{
    point_text(1.0, 1.0), point_text(0.0, 5.0), point_text(50.0, 50.0)};
  auto const polygon_column = strings_column(polygons);
  for (int repeat = 0; repeat < 4; ++repeat) {
    for (std::size_t p = 0; p < probes.size(); ++p) {
      auto const points = strings_column(std::vector<std::optional<std::string>>(rows, probes[p]));
      auto const within = host_bools(
        gqe::spatial::spatial_point_polygon_predicate(points, polygon_column, polygon_predicate::within)
          ->view());
      auto const intersects = host_bools(gqe::spatial::spatial_point_polygon_predicate(
                                           points, polygon_column, polygon_predicate::intersects)
                                           ->view());
      int wrong = 0;
      for (int i = 0; i < rows; ++i) {
        auto const k = kind_of[i];
        std::optional<bool> const w =
          k == 5 ? std::nullopt : std::optional<bool>(duckdb[p][2 * k] == 'T');
        std::optional<bool> const s =
          k == 5 ? std::nullopt : std::optional<bool>(duckdb[p][2 * k + 1] == 'T');
        wrong += within[i] != w || intersects[i] != s;
      }
      EXPECT_EQ(wrong, 0) << "probe " << p << ", repeat " << repeat;
      // The join of one probe point with every row: the rows whose predicates are true.
      for (auto const predicate : {polygon_predicate::within, polygon_predicate::intersects}) {
        auto const pairs = gqe::spatial::spatial_join(
          strings_column({probes[p]}), polygon_column, predicate);
        auto g = cudf::detail::make_std_vector(*pairs.polygons, cudf::get_default_stream());
        std::sort(g.begin(), g.end());
        std::vector<int> expected;
        for (int i = 0; i < rows; ++i) {
          auto const k   = kind_of[i];
          auto const off = predicate == polygon_predicate::within ? 0 : 1;
          if (k != 5 && duckdb[p][2 * k + off] == 'T') { expected.push_back(i); }
        }
        EXPECT_EQ(std::vector<int>(g.begin(), g.end()), expected)
          << "probe " << p << ", repeat " << repeat;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// GPU: the spatial join.

TEST(SpatialJoinTest, PairsAreThoseOfTheScalarPredicate)
{
  auto const trips    = read_fixture("trip", "t_tripkey", "t_pickuploc");
  auto const zones    = read_fixture("zone", "z_zonekey", "z_boundary");
  auto const points   = strings_column(trips.geometries);
  auto const polygons = strings_column(zones.geometries);
  // DuckDB 1.5.6 (spatial_polygons_duckdb.py, the Flight join cases): per zone, the count and the
  // sum of the trip keys.
  std::map<std::int64_t, std::pair<std::int64_t, std::int64_t>> const duckdb_within{
    {2, {270, 158730}},
    {3, {1, 21}},
    {4, {3, 79}},
    {5, {1, 33}},
    {6, {2, 73}},
    {7, {6, 335}},
    {9, {1, 48}},
    {13, {4, 99}},
    {434037, {498, 298553}}};
  std::map<std::int64_t, std::pair<std::int64_t, std::int64_t>> const duckdb_intersects{
    {2, {272, 158769}},
    {3, {7, 172}},
    {4, {9, 230}},
    {5, {2, 65}},
    {6, {4, 150}},
    {7, {8, 416}},
    {8, {1, 44}},
    {9, {2, 94}},
    {13, {8, 197}},
    {434037, {504, 298598}}};
  for (auto const predicate : {polygon_predicate::within, polygon_predicate::intersects}) {
    auto const pairs  = gqe::spatial::spatial_join(points, polygons, predicate);
    auto const stream = cudf::get_default_stream();
    auto const p      = cudf::detail::make_std_vector(*pairs.points, stream);
    auto const g      = cudf::detail::make_std_vector(*pairs.polygons, stream);
    ASSERT_EQ(p.size(), g.size());
    std::set<std::pair<int, int>> got;
    for (std::size_t i = 0; i < p.size(); ++i) {
      got.emplace(p[i], g[i]);
    }
    EXPECT_EQ(got.size(), p.size()) << "a pair twice";
    std::set<std::pair<int, int>> expected;
    std::map<std::int64_t, std::pair<std::int64_t, std::int64_t>> by_zone;
    for (std::size_t t = 0; t < trips.keys.size(); ++t) {
      for (std::size_t z = 0; z < zones.keys.size(); ++z) {
        if (host_predicate(trips.geometries[t], zones.geometries[z], predicate) == true) {
          expected.emplace(static_cast<int>(t), static_cast<int>(z));
          by_zone[zones.keys[z]].first += 1;
          by_zone[zones.keys[z]].second += trips.keys[t];
        }
      }
    }
    EXPECT_EQ(got, expected);
    EXPECT_EQ(by_zone,
              predicate == polygon_predicate::within ? duckdb_within : duckdb_intersects);
  }
}

// ---------------------------------------------------------------------------------------------
// The expression: evaluation and its checks.

TEST(SpatialPolygonsExpressionTest, EvaluatesThroughTheExpressionEvaluator)
{
  using kind        = gqe::scalar_function_expression::function_kind;
  auto const points = strings_column({point_text(1.0, 1.0), point_text(5.0, 0.0), std::nullopt});
  auto const polygons = strings_column({square_text(), square_text(), square_text()});
  cudf::table_view const table{{points, polygons}};
  auto const params = gqe::make_optimization_parameters(true);
  auto const p      = std::make_shared<gqe::column_reference_expression>(0);
  auto const g      = std::make_shared<gqe::column_reference_expression>(1);
  gqe::spatial_predicate_expression const within(kind::st_within, p, g);
  gqe::spatial_predicate_expression const intersects(kind::st_intersects, p, g);
  std::vector<gqe::expression const*> const expressions{&within, &intersects};
  auto const evaluated =
    gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  ASSERT_EQ(evaluated.evaluated_result.size(), 2u);
  EXPECT_EQ(host_bools(evaluated.evaluated_result[0]),
            (std::vector<std::optional<bool>>{true, false, std::nullopt}));
  EXPECT_EQ(host_bools(evaluated.evaluated_result[1]),
            (std::vector<std::optional<bool>>{true, true, std::nullopt}));
  EXPECT_EQ(within.data_type({}), cudf::data_type(cudf::type_id::BOOL8));
  EXPECT_EQ(within.to_string(), "st_within(" + p->to_string() + ", " + g->to_string() + ")");
}

TEST(SpatialPolygonsExpressionTest, ChecksItsKindAndArguments)
{
  using kind   = gqe::scalar_function_expression::function_kind;
  auto const p = std::make_shared<gqe::column_reference_expression>(0);
  auto const g = std::make_shared<gqe::column_reference_expression>(1);
  EXPECT_THROW(gqe::spatial_predicate_expression(kind::st_x, p, g), std::invalid_argument);
  EXPECT_THROW(gqe::spatial_predicate_expression(kind::st_within, nullptr, g),
               std::invalid_argument);
  EXPECT_TRUE(gqe::spatial_predicate_expression(kind::st_within, p, g) ==
              gqe::spatial_predicate_expression(kind::st_within, p, g));
  EXPECT_FALSE(gqe::spatial_predicate_expression(kind::st_within, p, g) ==
               gqe::spatial_predicate_expression(kind::st_intersects, p, g));
  EXPECT_FALSE(gqe::spatial_predicate_expression(kind::st_within, p, g) ==
               gqe::spatial_predicate_expression(kind::st_within, g, p));
}
