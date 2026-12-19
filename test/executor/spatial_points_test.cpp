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

// Spatial S0/S1: the rule-L3 decoder of 2D POINT WKB values and the point kernels against
// DuckDB 1.5.6 (spatial 04270fe). The samples come from
// test/resource/gqex_tpch_sf0.01/spatial_points_duckdb.py (the same 42 points as the Flight cases
// and gqe-cli's tests/spatial_points.rs). This file is compiled with -ffp-contract=off
// (test/CMakeLists.txt): the host reference must not fuse a multiply and an add either.

#include <gqe/executor/eval.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/executor/spatial_points.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/scalar_function.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using gqe::spatial::point;
using gqe::spatial::point_function;

/** @brief One DuckDB sample: ST_X and ST_Y bits, ST_Distance to the q01 center, ST_DWithin 0.45. */
struct duckdb_sample {
  int k;
  std::uint64_t x;
  std::uint64_t y;
  std::uint64_t distance;
  bool within;
};

// DuckDB 1.5.6: SELECT k, ST_X(ST_GeomFromWKB(g)), ST_Y(ST_GeomFromWKB(g)),
// ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('POINT (-111.7610 34.8697)')),
// ST_DWithin(..., 0.45) of the non-empty, non-NULL rows (spatial_points_duckdb.py).
constexpr duckdb_sample duckdb_samples[] = {
  {1, 0xC05BF0B439581062ULL, 0x40416F525460AA65ULL, 0x0000000000000000ULL, true},
  {2, 0xC05BF00000000000ULL, 0x40416F5C28F5C28FULL, 0x3F86894FFA7C670CULL, true},
  {3, 0xC05BF9999999999AULL, 0x40414CCCCCCCCCCDULL, 0x3FD36B1BE1941E63ULL, true},
  {4, 0xC05C133333333333ULL, 0x40416F525460AA65ULL, 0x3FE13F7CED916880ULL, false},
  {7, 0xC05BEA4DD25C2722ULL, 0x40417C1F2122275CULL, 0x3FC21A191D708DF1ULL, true},
  {10, 0xC05BD5388610B182ULL, 0x40416AF6AC45D252ULL, 0x3FDB91C78C5D28D5ULL, true},
  {11, 0xC05BE3DA169B1F6BULL, 0x40415D9F79B3F75FULL, 0x3FCF3547F16F27C0ULL, true},
  {12, 0xC05BDA4F0A82414EULL, 0x40419218E7D7F16EULL, 0x3FDC5A546F0DCA2CULL, true},
  {13, 0xC05BCDE9AFCF8B90ULL, 0x40419E199750B31AULL, 0x3FE4F60DBC8931D8ULL, false},
  {14, 0xC05BFD634A82EEF2ULL, 0x404145DC035EEA24ULL, 0x3FD84DAF89670255ULL, true},
  {15, 0xC05BFD5D86B140E4ULL, 0x4041AD0C6EE66318ULL, 0x3FE0AE07EFF74B3FULL, false},
  {16, 0xC05BFEA102306F63ULL, 0x40414DA2CE931623ULL, 0x3FD5DA8C74EF3596ULL, true},
  {17, 0xC05BE5B326FDE609ULL, 0x40413AA61282FAB3ULL, 0x3FDC8AFEFE645D8AULL, true},
  {18, 0xC05C0586EDAB6DAEULL, 0x4041525076D14EF2ULL, 0x3FD96053FEBE34FAULL, true},
  {19, 0xC05BE76066546FE9ULL, 0x40417C3BA577CB63ULL, 0x3FC6AFEB9737DEF9ULL, true},
  {20, 0xC05BE644FBE06891ULL, 0x404186A38FC23A61ULL, 0x3FCF4ADB506978C6ULL, true},
  {21, 0xC05BE25F1D40B99DULL, 0x404139DFDC80FD43ULL, 0x3FDE530B3D22F47BULL, false},
  {22, 0xC05BF7EA150D69B4ULL, 0x40416680BADF2FEBULL, 0x3FC0E74CD6C4D929ULL, true},
  {23, 0xC05BE50A231527A0ULL, 0x4041B771BAC06036ULL, 0x3FE2F35071C797F2ULL, false},
  {24, 0xC05BD1CD6E40F303ULL, 0x404196152D21183CULL, 0x3FE23CF32C73DBE4ULL, false},
  {25, 0xC05BF123A5FDB18AULL, 0x40416939775CBA13ULL, 0x3FA8A2C40E18355CULL, true},
  {26, 0xC05BF7DDC1A1E380ULL, 0x4041708A5BD1DFDAULL, 0x3FBCC0A1CE0618ACULL, true},
  {27, 0xC05BE229CF4C0049ULL, 0x404135CA2C93C56CULL, 0x3FE01DB65AD87E82ULL, false},
  {28, 0xC05BDC4E9146172CULL, 0x404175CBF0108A5CULL, 0x3FD4A705E89AF055ULL, true},
  {29, 0xC05BD12A1B9061A8ULL, 0x4041A1E5834D81C2ULL, 0x3FE4366D173CEDE1ULL, false},
  {30, 0xC05BF64F9DEDF60BULL, 0x40416E94BD38B590ULL, 0x3FB67A142E150AF2ULL, true},
  {31, 0xC05C08CB28DCE733ULL, 0x40415BB442420244ULL, 0x3FDA028ED45EA1ABULL, true},
  {32, 0xC05C0208F05FE1BFULL, 0x40419401E5EE880DULL, 0x3FD93C3FFE41F2FEULL, true},
  {33, 0xC05BCFF79EC5DC79ULL, 0x404187741EB190B6ULL, 0x3FE171DD62ACC064ULL, false},
  {34, 0xC05BCD556A08E0C7ULL, 0x404164C7037DE074ULL, 0x3FE1E16BF3B37724ULL, false},
  {35, 0xC05BDAD8B6990056ULL, 0x40413B08EBFBD4A8ULL, 0x3FE109D2E1509644ULL, false},
  {36, 0xC05BEC245C69A11EULL, 0x40413E44B23D7923ULL, 0x3FD8F28136F11867ULL, true},
  {37, 0xC05BEFC97CB66C96ULL, 0x404184FC6D12ABA3ULL, 0x3FC5BDEE6B86EFAFULL, true},
  {38, 0xC05C0DFD672AC789ULL, 0x404190CBC2EC63BBULL, 0x3FE0DD9826467224ULL, false},
  {39, 0xC05C0745B90C70C8ULL, 0x4041B941A8D578FBULL, 0x3FE5A7ECF89C78EFULL, false},
  {40, 0xC05BF0114FF60D7AULL, 0x4041674CED9A6F3BULL, 0x3FB03E2E7828F456ULL, true},
  {41, 0xC05C122EF1388D25ULL, 0x40413A0FE9495F65ULL, 0x3FE563A9CB332088ULL, false},
  // One NaN coordinate: not POINT EMPTY; ST_X NaN, ST_Distance +infinity, not within.
  {42, 0x7FF8000000000000ULL, 0x3FF0000000000000ULL, 0x7FF0000000000000ULL, false},
};

/** @brief The q01 center POINT (-111.7610 34.8697). */
point const center{-111.7610, 34.8697, false};

/** @brief The rule-L3 text of the q01 center (gqe-cli's literal, tests/spatial_points.rs). */
std::string const center_text = "\\x01\\x01\\x00\\x00\\x00b\\x10X9\\xB4\\xF0[\\xC0e\\xAA`TRoA@";

double from_bits(std::uint64_t bits) { return std::bit_cast<double>(bits); }
std::uint64_t to_bits(double value) { return std::bit_cast<std::uint64_t>(value); }

/** @brief 2D POINT WKB of two 64-bit patterns, big endian (byte order 0) or little endian. */
std::vector<unsigned char> point_wkb(std::uint64_t x, std::uint64_t y, bool big)
{
  std::vector<unsigned char> wkb{static_cast<unsigned char>(big ? 0 : 1)};
  auto const put = [&](std::uint64_t value, int bytes) {
    for (int k = 0; k < bytes; ++k) {
      int const shift = 8 * (big ? bytes - 1 - k : k);
      wkb.push_back(static_cast<unsigned char>((value >> shift) & 0xFF));
    }
  };
  put(1, 4);
  put(x, 8);
  put(y, 8);
  return wkb;
}

/** @brief DuckDB's VARCHAR of a BLOB (rule L3): printable ASCII but `"`, `'`, `\` as is. */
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

/** @brief The byte order of the generator's row k (big endian: 3, 8 and multiples of 3 from 10). */
bool big_endian(int k) { return k == 3 || k == 8 || (k >= 10 && k <= 41 && k % 3 == 0); }

std::optional<point> decode(std::string const& text, int* status = nullptr)
{
  point p{};
  int const result =
    gqe::spatial::decode_l3_point(text.data(), static_cast<std::int64_t>(text.size()), p);
  if (status != nullptr) { *status = result; }
  if (result != gqe::spatial::decoded) { return std::nullopt; }
  return p;
}

/** @brief The texts of the generator's rows 1..42: POINT EMPTY at 5, 8, 9; NULL (nullopt) at 6. */
std::vector<std::optional<std::string>> generator_texts()
{
  std::vector<std::optional<std::string>> texts(42);
  for (auto const& s : duckdb_samples) {
    texts[s.k - 1] = l3_text(point_wkb(s.x, s.y, big_endian(s.k)));
  }
  texts[4] = l3_text(point_wkb(0x7FF8000000000000ULL, 0x7FF8000000000000ULL, false));
  texts[7] = l3_text(point_wkb(0x7FF8000000000000ULL, 0x7FF8000000000000ULL, true));
  texts[8] = l3_text(point_wkb(0x7FF0000000000001ULL, 0xFFF8000000000000ULL, false));
  return texts;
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

/** @brief The host value of row `i` of a FLOAT64 or BOOL8 column, nullopt if NULL. */
template <typename T>
std::vector<std::optional<T>> host_values(cudf::column_view const& column)
{
  auto const [data, mask] = cudf::test::to_host<T>(column);
  std::vector<std::optional<T>> values;
  for (cudf::size_type i = 0; i < column.size(); ++i) {
    // `to_host` returns the data and the mask from the first row of the view (offset 0).
    bool const valid = !column.nullable() || cudf::bit_is_set(mask.data(), i);
    values.push_back(valid ? std::optional<T>(data[i]) : std::nullopt);
  }
  return values;
}

/** @brief The host reference of `function` over the texts (decoded on the host). */
template <typename T>
std::vector<std::optional<T>> reference(std::vector<std::optional<std::string>> const& texts,
                                        point_function function,
                                        point constant,
                                        double limit)
{
  std::vector<std::optional<T>> values;
  for (auto const& text : texts) {
    if (!text) {
      values.push_back(std::nullopt);
      continue;
    }
    auto const p = decode(*text);
    EXPECT_TRUE(p.has_value()) << *text;
    switch (function) {
      case point_function::x:
        values.push_back(p->empty ? std::nullopt : std::optional<T>(p->x));
        break;
      case point_function::y:
        values.push_back(p->empty ? std::nullopt : std::optional<T>(p->y));
        break;
      case point_function::distance:
        values.push_back(gqe::spatial::st_distance(*p, constant));
        break;
      default: values.push_back(gqe::spatial::st_dwithin(*p, constant, limit)); break;
    }
  }
  return values;
}

void expect_bitwise_equal(std::vector<std::optional<double>> const& actual,
                          std::vector<std::optional<double>> const& expected,
                          std::string const& what)
{
  ASSERT_EQ(actual.size(), expected.size()) << what;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ASSERT_EQ(actual[i].has_value(), expected[i].has_value()) << what << " row " << i;
    if (actual[i]) { EXPECT_EQ(to_bits(*actual[i]), to_bits(*expected[i])) << what << " row " << i; }
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Host: the decoder.

TEST(SpatialPointsDecoderTest, DecodesBothByteOrdersAsDuckDB)
{
  for (auto const& s : duckdb_samples) {
    for (bool const big : {false, true}) {
      auto const p = decode(l3_text(point_wkb(s.x, s.y, big)));
      ASSERT_TRUE(p.has_value()) << s.k;
      EXPECT_EQ(to_bits(p->x), s.x) << s.k;
      EXPECT_EQ(to_bits(p->y), s.y) << s.k;
      EXPECT_FALSE(p->empty) << s.k;  // k = 42 has one NaN coordinate only
    }
  }
  auto const c = decode(center_text);
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(to_bits(c->x), to_bits(center.x));
  EXPECT_EQ(to_bits(c->y), to_bits(center.y));
}

TEST(SpatialPointsDecoderTest, BothNaNIsPointEmptyInEitherOrderAndPayload)
{
  for (auto const& [x, y] : std::vector<std::pair<std::uint64_t, std::uint64_t>>{
         {0x7FF8000000000000ULL, 0x7FF8000000000000ULL},
         {0x7FF0000000000001ULL, 0xFFF8000000000000ULL},
         {0xFFFFFFFFFFFFFFFFULL, 0x7FF8000000000001ULL}}) {
    for (bool const big : {false, true}) {
      auto const p = decode(l3_text(point_wkb(x, y, big)));
      ASSERT_TRUE(p.has_value());
      EXPECT_TRUE(p->empty);
    }
  }
  auto const one_nan = decode(l3_text(point_wkb(0x3FF0000000000000ULL, 0x7FF8000000000000ULL, true)));
  ASSERT_TRUE(one_nan.has_value());
  EXPECT_FALSE(one_nan->empty);
}

TEST(SpatialPointsDecoderTest, EscapesAsDuckDBCastsVarcharToBlob)
{
  // Row 7 has the bytes `"`, `'` and `\` in both coordinates: L3 escapes them as \x22 \x27 \x5C.
  auto const text = l3_text(point_wkb(0xC05BEA4DD25C2722ULL, 0x40417C1F2122275CULL, false));
  EXPECT_NE(text.find("\\x22\\x27\\x5C"), std::string::npos) << text;
  auto const p = decode(text);
  ASSERT_TRUE(p.has_value());
  EXPECT_EQ(to_bits(p->x), 0xC05BEA4DD25C2722ULL);
  EXPECT_EQ(to_bits(p->y), 0x40417C1F2122275CULL);
  // Every byte escaped, in lowercase hex: the same point (DuckDB accepts either case).
  std::string lower;
  for (auto const c : point_wkb(0xC05BEA4DD25C2722ULL, 0x40417C1F2122275CULL, false)) {
    char escape[5];
    std::snprintf(escape, sizeof(escape), "\\x%02x", c);
    lower += escape;
  }
  auto const q = decode(lower);
  ASSERT_TRUE(q.has_value());
  EXPECT_EQ(to_bits(q->x), to_bits(p->x));
  EXPECT_EQ(to_bits(q->y), to_bits(p->y));
}

TEST(SpatialPointsDecoderTest, FailsOnEverythingButA2DPoint)
{
  using gqe::spatial::invalid_escape;
  using gqe::spatial::non_ascii;
  using gqe::spatial::not_a_2d_point;
  auto const good = point_wkb(0xC05BF0B439581062ULL, 0x40416F525460AA65ULL, false);
  auto const status_of = [](std::string const& text) {
    int status = 0;
    decode(text, &status);
    return status;
  };
  // A copy without the last byte (pop_back on a copy trips GCC 14's -Warray-bounds).
  std::remove_cvref_t<decltype(good)> const shorter(good.begin(), good.end() - 1);
  auto longer = good;
  longer.push_back(0);  // DuckDB fails on a trailing byte as well
  auto order_two = good;
  order_two[0] = 2;
  auto z_point = good;
  z_point[1] = 0xE9;  // type 1001 (POINT Z), little endian
  z_point[2] = 0x03;
  auto srid = good;
  srid[4] = 0x20;  // EWKB with an SRID flag
  auto line = good;
  line[1] = 2;  // LINESTRING
  EXPECT_EQ(status_of(""), not_a_2d_point);
  EXPECT_EQ(status_of(l3_text(shorter)), not_a_2d_point);
  EXPECT_EQ(status_of(l3_text(longer)), not_a_2d_point);
  EXPECT_EQ(status_of(l3_text(order_two)), not_a_2d_point);
  EXPECT_EQ(status_of(l3_text(z_point)), not_a_2d_point);
  EXPECT_EQ(status_of(l3_text(srid)), not_a_2d_point);
  EXPECT_EQ(status_of(l3_text(line)), not_a_2d_point);
  auto const text = l3_text(good);
  EXPECT_EQ(status_of("\\X01" + text.substr(4)), invalid_escape);  // DuckDB: `\X` is an error
  EXPECT_EQ(status_of(text + "\\x0"), invalid_escape);              // unterminated
  EXPECT_EQ(status_of("\\x0G" + text.substr(4)), invalid_escape);
  EXPECT_EQ(status_of(text.substr(0, 4) + "\\" + text.substr(4)), invalid_escape);
  EXPECT_EQ(status_of(text.substr(0, text.size() - 1) + "\xC3"), non_ascii);
  EXPECT_EQ(status_of(text), gqe::spatial::decoded);
}

// ---------------------------------------------------------------------------------------------
// Host: the distance formula.

TEST(SpatialPointsDistanceTest, HostFormulaIsBitIdenticalToDuckDB)
{
  for (auto const& s : duckdb_samples) {
    point const p{from_bits(s.x), from_bits(s.y), false};
    EXPECT_EQ(to_bits(gqe::spatial::st_distance(p, center)), s.distance) << s.k;
    EXPECT_EQ(to_bits(gqe::spatial::st_distance(center, p)), s.distance) << s.k;
    EXPECT_EQ(gqe::spatial::st_dwithin(p, center, 0.45), s.within) << s.k;
  }
  // DuckDB: POINT EMPTY is at distance 0.0 and never within, even of an infinite distance.
  point const empty{from_bits(0x7FF8000000000000ULL), from_bits(0x7FF8000000000000ULL), true};
  double const infinity = std::numeric_limits<double>::infinity();
  EXPECT_EQ(to_bits(gqe::spatial::st_distance(empty, center)), 0ULL);
  EXPECT_EQ(to_bits(gqe::spatial::st_distance(center, empty)), 0ULL);
  EXPECT_FALSE(gqe::spatial::st_dwithin(empty, center, infinity));
  // One NaN coordinate: +infinity, within only an infinite distance.
  point const one_nan{from_bits(0x7FF8000000000000ULL), 1.0, false};
  EXPECT_FALSE(gqe::spatial::st_dwithin(one_nan, center, 1e308));
  EXPECT_TRUE(gqe::spatial::st_dwithin(one_nan, center, infinity));
  // An overflowing distance is +infinity (DuckDB: 1e308 to -1e308).
  EXPECT_EQ(gqe::spatial::st_distance(point{1e308, 0.0, false}, point{-1e308, 0.0, false}),
            infinity);
}

TEST(SpatialPointsDistanceTest, AFusedMultiplyAddWouldDifferFromDuckDB)
{
  int changed = 0;
  for (auto const& s : duckdb_samples) {
    if (s.k == 42) { continue; }
    double const dx = from_bits(s.x) - center.x;
    double const dy = from_bits(s.y) - center.y;
    double const first  = std::sqrt(std::fma(dx, dx, dy * dy));
    double const second = std::sqrt(std::fma(dy, dy, dx * dx));
    changed += to_bits(first) != s.distance || to_bits(second) != s.distance;
  }
  // spatial_points_duckdb.py: 5 of the 37 distances.
  EXPECT_EQ(changed, 5);
}

// ---------------------------------------------------------------------------------------------
// GPU: the kernels.

TEST(SpatialPointsKernelTest, EveryFunctionOverTheDuckDBRows)
{
  auto const texts  = generator_texts();
  auto const column = strings_column(texts);
  auto const x = gqe::spatial::spatial_point_function(column, point_function::x, {}, 0.0);
  auto const y = gqe::spatial::spatial_point_function(column, point_function::y, {}, 0.0);
  auto const d =
    gqe::spatial::spatial_point_function(column, point_function::distance, center, 0.0);
  auto const w =
    gqe::spatial::spatial_point_function(column, point_function::dwithin, center, 0.45);
  auto const g = gqe::spatial::spatial_point_function(column, point_function::check, {}, 0.0);

  auto const xs = host_values<double>(x->view());
  auto const ys = host_values<double>(y->view());
  auto const ds = host_values<double>(d->view());
  auto const ws = host_values<bool>(w->view());
  ASSERT_EQ(xs.size(), 42u);
  for (auto const& s : duckdb_samples) {
    auto const i = static_cast<std::size_t>(s.k - 1);
    ASSERT_TRUE(xs[i] && ys[i] && ds[i] && ws[i]) << s.k;
    EXPECT_EQ(to_bits(*xs[i]), s.x) << s.k;
    EXPECT_EQ(to_bits(*ys[i]), s.y) << s.k;
    EXPECT_EQ(to_bits(*ds[i]), s.distance) << s.k;
    EXPECT_EQ(*ws[i], s.within) << s.k;
  }
  for (int const k : {5, 8, 9}) {  // POINT EMPTY: ST_X, ST_Y NULL; distance 0.0; not within
    auto const i = static_cast<std::size_t>(k - 1);
    EXPECT_FALSE(xs[i].has_value()) << k;
    EXPECT_FALSE(ys[i].has_value()) << k;
    ASSERT_TRUE(ds[i].has_value()) << k;
    EXPECT_EQ(to_bits(*ds[i]), 0ULL) << k;
    ASSERT_TRUE(ws[i].has_value()) << k;
    EXPECT_FALSE(*ws[i]) << k;
  }
  EXPECT_FALSE(xs[5] || ys[5] || ds[5] || ws[5]);  // k = 6: NULL
  EXPECT_EQ(x->null_count(), 4);
  EXPECT_EQ(d->null_count(), 1);
  EXPECT_EQ(w->null_count(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(g->view(), column);
}

TEST(SpatialPointsKernelTest, PointEmptyConstant)
{
  auto const texts  = generator_texts();
  auto const column = strings_column(texts);
  point const empty{from_bits(0x7FF8000000000000ULL), from_bits(0x7FF8000000000000ULL), true};
  auto const d = gqe::spatial::spatial_point_function(column, point_function::distance, empty, 0.0);
  auto const w = gqe::spatial::spatial_point_function(
    column, point_function::dwithin, empty, std::numeric_limits<double>::infinity());
  expect_bitwise_equal(host_values<double>(d->view()),
                       reference<double>(texts, point_function::distance, empty, 0.0),
                       "distance to POINT EMPTY");
  for (auto const& value : host_values<bool>(w->view())) {
    if (value) { EXPECT_FALSE(*value); }
  }
}

TEST(SpatialPointsKernelTest, SeededRowsMatchTheHostBitForBit)
{
  // 100000 points of both byte orders, every tenth NULL, every 97th POINT EMPTY, with full
  // significands at several magnitudes: the device arithmetic must equal the host's (and so
  // DuckDB's, HostFormulaIsBitIdenticalToDuckDB) on every row.
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  std::vector<std::optional<std::string>> texts;
  for (int i = 0; i < 100000; ++i) {
    if (i % 10 == 3) {
      texts.emplace_back(std::nullopt);
      continue;
    }
    double const scale = i % 3 == 0 ? 1.0 : (i % 3 == 1 ? 180.0 : 1e7);
    std::uint64_t const x =
      i % 97 == 5 ? 0x7FF8000000000000ULL : to_bits(center.x + unit(rng) * scale);
    std::uint64_t const y =
      i % 97 == 5 ? 0x7FF8000000000000ULL : to_bits(center.y + unit(rng) * scale);
    texts.emplace_back(l3_text(point_wkb(x, y, (i & 1) != 0)));
  }
  auto const column = strings_column(texts);
  for (auto const function : {point_function::x, point_function::y, point_function::distance}) {
    auto const result = gqe::spatial::spatial_point_function(column, function, center, 0.0);
    expect_bitwise_equal(host_values<double>(result->view()),
                         reference<double>(texts, function, center, 0.0),
                         "seeded function " + std::to_string(static_cast<int>(function)));
  }
  for (double const limit : {0.0, 0.45, 100.0, std::numeric_limits<double>::infinity()}) {
    auto const result =
      gqe::spatial::spatial_point_function(column, point_function::dwithin, center, limit);
    EXPECT_EQ(host_values<bool>(result->view()),
              reference<bool>(texts, point_function::dwithin, center, limit))
      << limit;
  }
}

TEST(SpatialPointsKernelTest, FailsLoudlyOnAnythingButA2DPoint)
{
  auto texts = generator_texts();
  // DuckDB: ST_X of LINESTRING(0 0, 1 1) fails, ST_Distance of it is 0.0; GQE fails on both.
  texts.push_back(
    std::string("\\x01\\x02\\x00\\x00\\x00\\x02\\x00\\x00\\x00") + std::string(64, 'A'));
  auto const column = strings_column(texts);
  for (auto const function :
       {point_function::check, point_function::x, point_function::distance, point_function::dwithin}) {
    try {
      (void)gqe::spatial::spatial_point_function(column, function, center, 0.45);
      ADD_FAILURE() << "no error for function " << static_cast<int>(function);
    } catch (std::invalid_argument const& error) {
      EXPECT_NE(std::string(error.what()).find("2D POINT"), std::string::npos) << error.what();
    }
  }
  // A NULL row is never decoded.
  auto valid_only = generator_texts();
  valid_only.push_back(std::nullopt);
  EXPECT_NO_THROW((void)gqe::spatial::spatial_point_function(
    strings_column(valid_only), point_function::x, {}, 0.0));
  // A bad escape and a non-ASCII byte fail as well.
  for (std::string const& bad : {std::string("\\X01"), std::string("\xC3\xA9")}) {
    cudf::test::strings_column_wrapper const one({bad});
    EXPECT_THROW((void)gqe::spatial::spatial_point_function(one, point_function::y, {}, 0.0),
                 std::invalid_argument);
  }
}

TEST(SpatialPointsKernelTest, EmptyAndSlicedColumns)
{
  cudf::test::strings_column_wrapper const empty_column(std::initializer_list<std::string>{});
  for (auto const function : {point_function::check,
                              point_function::x,
                              point_function::y,
                              point_function::distance,
                              point_function::dwithin}) {
    auto const result = gqe::spatial::spatial_point_function(empty_column, function, center, 0.45);
    EXPECT_EQ(result->size(), 0);
  }
  // A slice that starts in the middle of a mask word and of the strings.
  auto const texts  = generator_texts();
  auto const column = strings_column(texts);
  auto const sliced = cudf::slice(column, {3, 40})[0];
  std::vector<std::optional<std::string>> const sliced_texts(texts.begin() + 3, texts.begin() + 40);
  auto const d = gqe::spatial::spatial_point_function(sliced, point_function::distance, center, 0.0);
  expect_bitwise_equal(host_values<double>(d->view()),
                       reference<double>(sliced_texts, point_function::distance, center, 0.0),
                       "sliced distance");
  auto const x = gqe::spatial::spatial_point_function(sliced, point_function::x, center, 0.0);
  expect_bitwise_equal(host_values<double>(x->view()),
                       reference<double>(sliced_texts, point_function::x, center, 0.0),
                       "sliced x");
  auto const g = gqe::spatial::spatial_point_function(sliced, point_function::check, center, 0.0);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(g->view(), sliced);
}

// ---------------------------------------------------------------------------------------------
// The expression: evaluation and its checks.

TEST(SpatialPointsExpressionTest, EvaluatesThroughTheExpressionEvaluator)
{
  using kind        = gqe::scalar_function_expression::function_kind;
  auto const texts  = generator_texts();
  auto const column = strings_column(texts);
  cudf::table_view const table{{column}};
  auto const params = gqe::make_optimization_parameters(true);
  auto const g      = std::make_shared<gqe::column_reference_expression>(0);
  gqe::spatial_point_expression const x(kind::st_x, g);
  gqe::spatial_point_expression const y(kind::st_y, g);
  gqe::spatial_point_expression const d(kind::st_distance, g, center.x, center.y);
  gqe::spatial_point_expression const w(kind::st_dwithin, g, center.x, center.y, 0.45);
  gqe::spatial_point_expression const checked(kind::st_geomfromwkb, g);
  std::vector<gqe::expression const*> const expressions{&x, &y, &d, &w, &checked};
  auto const evaluated =
    gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  ASSERT_EQ(evaluated.evaluated_result.size(), 5u);
  expect_bitwise_equal(host_values<double>(evaluated.evaluated_result[0]),
                       reference<double>(texts, point_function::x, center, 0.0),
                       "st_x");
  expect_bitwise_equal(host_values<double>(evaluated.evaluated_result[1]),
                       reference<double>(texts, point_function::y, center, 0.0),
                       "st_y");
  expect_bitwise_equal(host_values<double>(evaluated.evaluated_result[2]),
                       reference<double>(texts, point_function::distance, center, 0.0),
                       "st_distance");
  EXPECT_EQ(host_values<bool>(evaluated.evaluated_result[3]),
            reference<bool>(texts, point_function::dwithin, center, 0.45));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(evaluated.evaluated_result[4], column);
  EXPECT_EQ(x.data_type({}), cudf::data_type(cudf::type_id::FLOAT64));
  EXPECT_EQ(w.data_type({}), cudf::data_type(cudf::type_id::BOOL8));
  EXPECT_EQ(checked.data_type({}), cudf::data_type(cudf::type_id::STRING));
}

TEST(SpatialPointsExpressionTest, ChecksItsKindAndCompareConstantsBitForBit)
{
  using kind   = gqe::scalar_function_expression::function_kind;
  auto const g = std::make_shared<gqe::column_reference_expression>(0);
  EXPECT_THROW(gqe::spatial_point_expression(kind::like, g), std::invalid_argument);
  EXPECT_THROW(gqe::spatial_point_expression(kind::st_x, nullptr), std::invalid_argument);
  double const nan = std::numeric_limits<double>::quiet_NaN();
  gqe::spatial_point_expression const empty(kind::st_distance, g, nan, nan);
  EXPECT_TRUE(empty == gqe::spatial_point_expression(kind::st_distance, g, nan, nan));
  EXPECT_FALSE(empty == gqe::spatial_point_expression(kind::st_distance, g, 0.0, 0.0));
  EXPECT_FALSE(gqe::spatial_point_expression(kind::st_dwithin, g, 1.0, 2.0, 0.45) ==
               gqe::spatial_point_expression(kind::st_dwithin, g, 1.0, 2.0, 0.5));
  // The constant of st_x is ignored (0.0), so st_x expressions compare equal.
  EXPECT_TRUE(gqe::spatial_point_expression(kind::st_x, g, 1.0, 2.0) ==
              gqe::spatial_point_expression(kind::st_x, g));
  EXPECT_FALSE(gqe::spatial_point_expression(kind::st_x, g) ==
               gqe::spatial_point_expression(kind::st_y, g));
}
