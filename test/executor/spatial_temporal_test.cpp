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

/*
 * Spatial T and S2b (experiment/design/SPATIAL-T-INTERVAL.md) on the GPU against DuckDB 1.5.6
 * (spatial 04270fe), the values printed by
 * test/resource/gqex_tpch_sf0.01/spatial_temporal_duckdb.py:
 * - TIMESTAMP - TIMESTAMP as DuckDB's (days, micros) (interval.cpp:517-537) and its order
 *   encoding; AVG of the differences from the integer sums (avg.cpp:181-212, the micros remainder
 *   added undivided); the Duration(Microsecond) of Interval::GetMicro; DuckDB's errors;
 * - ST_DWithin of a point and a constant POLYGON (sgl's distance_point_polyg), at radii equal to
 *   DuckDB's distance and the double below it.
 */

#include <gqe/executor/spatial_temporal.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/utilities/bit.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using gqe::temporal::difference_part;

constexpr std::int64_t day = 86'400'000'000;

/** @brief (a, b) -> (days, micros, E) of DuckDB's a - b (spatial_temporal_duckdb.py "C++"). */
struct difference_sample {
  std::int64_t a, b, days, micros, encoded;
};
constexpr difference_sample duckdb_differences[] = {
  {1624003200000005LL, 1623744000000000LL, 3LL, 5LL, 518400000005LL},
  {1624003200000000LL, 1623744000000000LL, 3LL, 0LL, 518400000000LL},
  {1624003200000000LL, 1623744000000000LL, 3LL, 0LL, 518400000000LL},
  {1623751200000123LL, 1623744000000000LL, 0LL, 7200000123LL, 7200000123LL},
  {1623743999999995LL, 1623744000000000LL, 0LL, -5LL, -5LL},
  {1623657599999999LL, 1623744000000000LL, -1LL, -1LL, -172800000001LL},
  {1623740399999999LL, 1623744000000000LL, 0LL, -3600000001LL, -3600000001LL},
  {1624089600000000LL, 1623744000000000LL, 4LL, 0LL, 691200000000LL},
  {1623657600000001LL, 1623744000000000LL, 0LL, -86399999999LL, -86399999999LL},
  {1623877200000000LL, 1623744000000000LL, 1LL, 46800000000LL, 219600000000LL},
  {1623873600000000LL, 1623744000000000LL, 1LL, 43200000000LL, 216000000000LL},
  {1623744090000000LL, 1623744000000000LL, 0LL, 90000000LL, 90000000LL},
  {1626357600000000LL, 1623744000000000LL, 30LL, 21600000000LL, 10389600000000LL},
  {1626422400000000LL, 1623744000000000LL, 31LL, 0LL, 10540800000000LL},
  {1623484800000000LL, 1623744000000000LL, -3LL, 0LL, -518400000000LL},
  {1623916800000007LL, 1623744000000000LL, 2LL, 7LL, 345600000007LL},
  {1583020799999999LL, 1583020799999998LL, 0LL, 1LL, 1LL},
  {1583020800000000LL, 1583020799999999LL, 0LL, 1LL, 1LL},
  {951825600000000LL, 951825599999999LL, 0LL, 1LL, 1LL},
  {-2203891200000001LL, -2203891200000002LL, 0LL, 1LL, 1LL},
  {-2203891200000000LL, -2203891200000001LL, 0LL, 1LL, 1LL},
  {-1LL, -2LL, 0LL, 1LL, 1LL},
  {0LL, -1LL, 0LL, 1LL, 1LL},
  {1735689599999999LL, 1735689599999998LL, 0LL, 1LL, 1LL},
  {-11670975000000000LL, -11670975000000001LL, 0LL, 1LL, 1LL},
};

/** @brief The sums (P, N, U) and count n of a group of differences -> (E, folded micros) of
 * DuckDB's AVG (groups 1 to 10 of gqex_temporal, not the all-NULL group 7). */
struct average_sample {
  std::int64_t positive_days, negative_days, micros, count, encoded, folded;
};
constexpr average_sample duckdb_averages[] = {
  {9LL, 0LL, 7200000128LL, 4LL, 369000000032LL, 196200000032LL},  // g = 1
  {0LL, -1LL, -3600000007LL, 3LL, -30000000003LL, -30000000003LL},  // g = 2
  {4LL, 0LL, -86399999999LL, 2LL, 302400000000LL, 129600000000LL},  // g = 3
  {1LL, 0LL, 46800000000LL, 1LL, 219600000000LL, 133200000000LL},  // g = 4
  {1LL, 0LL, 43200000000LL, 1LL, 216000000000LL, 129600000000LL},  // g = 5
  {0LL, 0LL, 90000000LL, 1LL, 90000000LL, 90000000LL},  // g = 6
  {61LL, 0LL, 21600000000LL, 2LL, 10422000000000LL, 2646000000000LL},  // g = 8
  {2LL, -3LL, 7LL, 2LL, -43199999996LL, -43199999996LL},  // g = 9
  {0LL, 0LL, 9LL, 9LL, 1LL, 1LL},  // g = 10
};

/** @brief ST_DWithin(trip point, polygon, r): r = DuckDB's ST_Distance (true) and the double
 * below it (false); polygon 0 is q03's, 1 the polygon with a hole. */
struct dwithin_sample {
  int polygon;
  std::int64_t tripkey;
  std::uint64_t distance;
  bool at;
  bool below;
};
constexpr dwithin_sample duckdb_dwithin[] = {
  {0, 1, 0x3FD619652BD3C380ULL, true, false},
  {0, 2, 0x3FDFB2FEC56D5D00ULL, true, false},
  {0, 4, 0x3FC361B58A6968F5ULL, true, false},
  {0, 5, 0x3FB29F802038D89FULL, true, false},
  {0, 6, 0x3FA87923EDF1C000ULL, true, false},
  {0, 7, 0x3FC499A60C1D5260ULL, true, false},
  {0, 10, 0x3FA6872B020C4800ULL, true, false},
  {0, 11, 0x3FD588D29449E2BFULL, true, false},
  {0, 12, 0x3FD5AE3CE3E608F0ULL, true, false},
  {0, 13, 0x3FD44E1888833DFDULL, true, false},
  {0, 14, 0x3FD76A5A25071744ULL, true, false},
  {0, 19, 0x3FD9374BC6A7EF00ULL, true, false},
  {0, 20, 0x3FD7C657FFDAF240ULL, true, false},
  {0, 51, 0x3FD283AC922211C0ULL, true, false},
  {0, 56, 0x3FA104BA4B46F400ULL, true, false},
  {0, 57, 0x3FD6F8A0DE6A3178ULL, true, false},
  {0, 58, 0x3FD8FA76A2EAB668ULL, true, false},
  {0, 59, 0x3FD616063BF3CC78ULL, true, false},
  {0, 60, 0x3FD770AF2DC5866FULL, true, false},
  {0, 68, 0x3FCE37350B2C6959ULL, true, false},
  {0, 69, 0x3FACFE6DBE767800ULL, true, false},
  {0, 70, 0x3FD84F6087ED8B00ULL, true, false},
  {0, 71, 0x3FE22908F0D94F0FULL, true, false},
  {0, 73, 0x3FCE3C41F5504500ULL, true, false},
  {0, 75, 0x3FD1465F51A76B4BULL, true, false},
  {0, 79, 0x3FD596C1BAA899F6ULL, true, false},
  {0, 82, 0x3FE2F137984BA7E1ULL, true, false},
  {0, 84, 0x3FDCEB56519EE300ULL, true, false},
  {0, 85, 0x3FCFC5E70D20ABB0ULL, true, false},
  {0, 86, 0x3FD9B3A7CC258AD7ULL, true, false},
  {0, 99, 0x3FE3201C4B7F0E31ULL, true, false},
  {0, 100, 0x3FD3820441CE3113ULL, true, false},
  {0, 105, 0x3FCA7F2374875C9EULL, true, false},
  {0, 106, 0x3FE0939B8D341880ULL, true, false},
  {0, 111, 0x3FE03904142783CDULL, true, false},
  {0, 112, 0x3FD84B1574CE7A7EULL, true, false},
  {0, 113, 0x3F99642BC4E3C000ULL, true, false},
  {0, 116, 0x3FE1477884290680ULL, true, false},
  {0, 118, 0x3FD66C34E56C4800ULL, true, false},
  {0, 119, 0x3FC8716294A4802DULL, true, false},
  {1, 1, 0x3FA999999999A000ULL, true, false},
  {1, 3, 0x3FDD00A73D51A700ULL, true, false},
  {1, 4, 0x3FCB46D5E2802000ULL, true, false},
  {1, 5, 0x3FCB46D5E2802000ULL, true, false},
  {1, 6, 0x3FCB46D5E2802000ULL, true, false},
  {1, 7, 0x3FCB46D5E2802000ULL, true, false},
  {1, 8, 0x3FC37DA1A4218E00ULL, true, false},
  {1, 9, 0x3FA9097551EB6800ULL, true, false},
  {1, 10, 0x3F9973DE9BB51000ULL, true, false},
  {1, 49, 0x3FD36288FB71C900ULL, true, false},
  {1, 50, 0x3FBD5835E8E37E00ULL, true, false},
  {1, 52, 0x3FD95C5360BCBA00ULL, true, false},
  {1, 53, 0x3FCEBE9DC02D3F4EULL, true, false},
  {1, 54, 0x3FD8C1A5CCFA6A80ULL, true, false},
  {1, 55, 0x3FD799E90E311A00ULL, true, false},
  {1, 56, 0x3FC969BB79D56D00ULL, true, false},
  {1, 65, 0x3FDA9AF799159700ULL, true, false},
  {1, 66, 0x3FCA1E4782ED9E00ULL, true, false},
  {1, 70, 0x3FB0ADED87710000ULL, true, false},
  {1, 72, 0x3F77E2C05CDF2863ULL, true, false},
  {1, 73, 0x3FC209779DA8BE00ULL, true, false},
  {1, 75, 0x3F8736A28192E000ULL, true, false},
  {1, 76, 0x3F83ED859662E000ULL, true, false},
  {1, 77, 0x3FCD971F2AD84C00ULL, true, false},
  {1, 78, 0x3FD6F21E922AF000ULL, true, false},
  {1, 80, 0x3FDF8DB10F015F19ULL, true, false},
  {1, 84, 0x3FC63DF9AF0A2964ULL, true, false},
  {1, 87, 0x3FE268F3E705EF80ULL, true, false},
  {1, 88, 0x3FE0CC8A34E5EAFAULL, true, false},
  {1, 89, 0x3FC6F973E333D000ULL, true, false},
  {1, 90, 0x3FA163DF9BB8B800ULL, true, false},
  {1, 91, 0x3FC10E38FCFA8800ULL, true, false},
  {1, 94, 0x3FC6DE36BD5C1D00ULL, true, false},
  {1, 95, 0x3FC938EB9B4B9000ULL, true, false},
  {1, 96, 0x3FE2A03119944B44ULL, true, false},
  {1, 97, 0x3FCD2205E09DD180ULL, true, false},
  {1, 99, 0x3FD3F3058BA8300EULL, true, false},
  {1, 101, 0x3FE2E355F25B0C80ULL, true, false},
  {1, 102, 0x3FD3EDE7BF6F9CD8ULL, true, false},
  {1, 103, 0x3FCC7BC9474E1A00ULL, true, false},
};

gqe::spatial::constant_polygon polygon(int which)
{
  // The WKT numbers as DuckDB's strtod reads them (exact decimal -> nearest double).
  if (which == 0) {
    return {{5},
            {-111.9060, -111.6160, -111.6160, -111.9060, -111.9060},
            {34.7347, 34.7347, 35.0047, 35.0047, 34.7347}};
  }
  return {{5, 10},
          {-112.3, -111.3, -111.3, -112.3, -112.3, -112.0, -111.6, -111.6, -112.0, -112.0},
          {34.9, 34.9, 35.7, 35.7, 34.9, 35.1, 35.1, 35.5, 35.5, 35.1}};
}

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

std::string point_text(double x, double y)
{
  std::vector<unsigned char> bytes{1, 1, 0, 0, 0};
  for (double const v : {x, y}) {
    auto const bits = std::bit_cast<std::uint64_t>(v);
    for (int k = 0; k < 8; ++k) {
      bytes.push_back(static_cast<unsigned char>((bits >> (8 * k)) & 0xFF));
    }
  }
  return l3_text(bytes);
}

std::map<std::int64_t, std::string> trip_points()
{
  std::map<std::int64_t, std::string> out;
  for (int part = 0; part < 2; ++part) {
    auto const path = std::string(TEST_RESOURCE_DIR) + "gqex_tpch_sf0.01/trip/trip_" +
                      std::to_string(part) + ".parquet";
    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{path})
                           .column_names({"t_tripkey", "t_pickuploc"})
                           .build();
    auto const result              = cudf::io::read_parquet(options);
    auto const columns             = result.tbl->view();
    auto const [keys, keys_mask]   = cudf::test::to_host<std::int64_t>(columns.column(0));
    auto const [texts, texts_mask] = cudf::test::to_host<std::string>(columns.column(1));
    for (cudf::size_type i = 0; i < columns.num_rows(); ++i) {
      if (!columns.column(1).nullable() || cudf::bit_is_set(texts_mask.data(), i)) {
        out[keys[i]] = texts[i];
      }
    }
  }
  return out;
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

template <typename T>
std::vector<std::optional<T>> host_values(cudf::column_view const& column)
{
  auto const [data, mask] = cudf::test::to_host<T>(column);
  std::vector<std::optional<T>> values;
  for (cudf::size_type i = 0; i < column.size(); ++i) {
    bool const valid = !column.nullable() || cudf::bit_is_set(mask.data(), i);
    values.push_back(valid ? std::optional<T>(data[i]) : std::nullopt);
  }
  return values;
}

std::vector<std::optional<std::int64_t>> durations(cudf::column_view const& column)
{
  EXPECT_EQ(column.type().id(), cudf::type_id::DURATION_MICROSECONDS);
  std::vector<std::optional<std::int64_t>> out;
  for (auto const& v : host_values<cudf::duration_us>(column)) {
    out.push_back(v.has_value() ? std::optional<std::int64_t>(v->count()) : std::nullopt);
  }
  return out;
}

template <typename F>
void expect_overflow(F&& f, std::string const& message)
{
  try {
    f();
    ADD_FAILURE() << "no error, expected: " << message;
  } catch (std::overflow_error const& e) {
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
  }
}

}  // namespace

TEST(SpatialTemporalTest, DifferencesAsDuckDB)
{
  std::vector<std::int64_t> a, b;
  std::vector<bool> valid;
  for (auto const& s : duckdb_differences) {
    a.push_back(s.a);
    b.push_back(s.b);
    valid.push_back(true);
  }
  // A NULL row whose values would overflow: not evaluated.
  a.push_back(std::numeric_limits<std::int64_t>::max());
  b.push_back(-1);
  valid.push_back(false);
  cudf::test::fixed_width_column_wrapper<std::int64_t> const as(a.begin(), a.end(), valid.begin());
  cudf::test::fixed_width_column_wrapper<std::int64_t> const bs(b.begin(), b.end());
  for (auto const part : {difference_part::days,
                          difference_part::micros,
                          difference_part::positive_days,
                          difference_part::negative_days,
                          difference_part::encoded}) {
    auto const got = host_values<std::int64_t>(gqe::temporal::timestamp_difference(as, bs, part)->view());
    ASSERT_EQ(got.size(), a.size());
    for (std::size_t i = 0; i < std::size(duckdb_differences); ++i) {
      auto const& s            = duckdb_differences[i];
      std::int64_t const value = part == difference_part::days            ? s.days
                                 : part == difference_part::micros        ? s.micros
                                 : part == difference_part::positive_days ? std::max<std::int64_t>(s.days, 0)
                                 : part == difference_part::negative_days ? std::min<std::int64_t>(s.days, 0)
                                                                          : s.encoded;
      EXPECT_EQ(got[i], value) << i << " part " << static_cast<int>(part);
    }
    EXPECT_FALSE(got.back().has_value());
  }
  // DuckDB: "Timestamp difference is out of bounds" (an INT64 overflow of the difference).
  std::vector<std::int64_t> const tops{0, std::numeric_limits<std::int64_t>::max()};
  std::vector<std::int64_t> const bottoms{0, -1};
  cudf::test::fixed_width_column_wrapper<std::int64_t> const top(tops.begin(), tops.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> const bottom(bottoms.begin(), bottoms.end());
  expect_overflow(
    [&] { gqe::temporal::timestamp_difference(top, bottom, difference_part::micros); },
    "Timestamp difference is out of bounds");
}

TEST(SpatialTemporalTest, AveragesAsDuckDB)
{
  std::vector<std::int64_t> p, n, u, c;
  for (auto const& s : duckdb_averages) {
    p.push_back(s.positive_days);
    n.push_back(s.negative_days);
    u.push_back(s.micros);
    c.push_back(s.count);
  }
  // An empty group: NULL sums, count 0 -> NULL.
  std::vector<bool> valid(p.size(), true);
  p.push_back(0);
  n.push_back(0);
  u.push_back(0);
  c.push_back(0);
  valid.push_back(false);
  cudf::test::fixed_width_column_wrapper<std::int64_t> const ps(p.begin(), p.end(), valid.begin());
  cudf::test::fixed_width_column_wrapper<std::int64_t> const ns(n.begin(), n.end(), valid.begin());
  cudf::test::fixed_width_column_wrapper<std::int64_t> const us(u.begin(), u.end(), valid.begin());
  cudf::test::fixed_width_column_wrapper<std::int64_t> const cs(c.begin(), c.end());
  auto const encoded = gqe::temporal::interval_average(ps, ns, us, cs);
  auto const got     = host_values<std::int64_t>(encoded->view());
  auto const micros  = durations(gqe::temporal::interval_micros(encoded->view())->view());
  for (std::size_t i = 0; i < std::size(duckdb_averages); ++i) {
    EXPECT_EQ(got[i], duckdb_averages[i].encoded) << i;
    EXPECT_EQ(micros[i], duckdb_averages[i].folded) << i;
  }
  EXPECT_FALSE(got.back().has_value());
  EXPECT_FALSE(micros.back().has_value());
  // DuckDB's order of the groups (ORDER BY AVG(a - b) DESC): 8, 1, 3, 4, 5, 6, 10, 2, 9; group 3
  // has the smaller total but the larger normalized interval (2 days -12 hours > 1 day 13 hours).
  std::vector<std::pair<std::int64_t, int>> order;
  int const groups[] = {1, 2, 3, 4, 5, 6, 8, 9, 10};
  for (std::size_t i = 0; i < std::size(duckdb_averages); ++i) {
    order.emplace_back(*got[i], groups[i]);
  }
  std::sort(order.begin(), order.end(), [](auto x, auto y) { return x.first > y.first; });
  std::vector<int> sorted;
  for (auto const& [e, g] : order) {
    sorted.push_back(g);
  }
  EXPECT_EQ(sorted, (std::vector<int>{8, 1, 3, 4, 5, 6, 10, 2, 9}));
  EXPECT_LT(duckdb_averages[2].folded, duckdb_averages[3].folded);
}

TEST(SpatialTemporalTest, AveragesFailAsDuckDB)
{
  using column = cudf::test::fixed_width_column_wrapper<std::int64_t>;
  std::int64_t const int32_max = std::numeric_limits<std::int32_t>::max();
  std::int64_t const int32_min = std::numeric_limits<std::int32_t>::min();
  // DuckDB adds the INT32 days with an overflow check ("Overflow in addition of INT32"); GQE fails
  // when the positive or the negative days leave INT32 (every order of additions stays within
  // [N, P] otherwise).
  expect_overflow([&] { gqe::temporal::interval_average(column{int32_max + 1}, column{0}, column{0}, column{2}); },
                  "Overflow in addition of INT32");
  expect_overflow([&] { gqe::temporal::interval_average(column{0}, column{int32_min - 1}, column{0}, column{2}); },
                  "Overflow in addition of INT32");
  // At the limits: no error (P + N = 0).
  auto const at_limits = host_values<std::int64_t>(
    gqe::temporal::interval_average(column{int32_max}, column{-int32_max}, column{0}, column{2})->view());
  EXPECT_EQ(at_limits[0], 0);
  // A group too large for an INT64 micros sum in every order.
  std::int64_t const max_count = std::numeric_limits<std::int64_t>::max() / (day - 1);
  expect_overflow([&] { gqe::temporal::interval_average(column{0}, column{0}, column{0}, column{max_count + 1}); },
                  "AVG of an INTERVAL");
  // An average beyond the order encoding (about 74,000 years): GQE fails (class B).
  expect_overflow([&] { gqe::temporal::interval_average(column{int32_max}, column{0}, column{0}, column{1}); },
                  "INTERVAL");
}

// The order encoding folds back to Interval::GetMicro (days * DAY + micros) up to its limits,
// on the host and in interval_micros_kernel: no intermediate leaves INT64. Codex review r1:
// -26,687,971 days encode to -9223362604800000000, whose floor quotient by K1 (-889600) times K1
// is below INT64_MIN.
TEST(SpatialTemporalTest, EncodingFoldsAtItsLimits)
{
  using gqe::temporal::max_months;
  std::int64_t const day = gqe::temporal::micros_per_day;
  std::int64_t const top = max_months * 30 + 29;
  std::vector<std::int64_t> encoded;
  std::vector<std::int64_t> expected;
  for (std::int64_t const days :
       {top, top - 1, top - 28, top - 29, top - 30, max_months * 30, std::int64_t{26'687'971}}) {
    for (std::int64_t const sign : {1, -1}) {
      for (std::int64_t const micros : {std::int64_t{0}, std::int64_t{1}, day / 2, day - 1}) {
        for (std::int64_t const micros_sign : {1, -1}) {
          int error           = 0;
          auto const d        = sign * days;
          auto const u        = micros_sign * micros;
          auto const e        = gqe::temporal::encode_interval(d, u, error);
          __int128 const want = static_cast<__int128>(d) * day + u;
          ASSERT_EQ(error, 0) << d << " " << u;
          ASSERT_EQ(gqe::temporal::interval_folded_micros(e), static_cast<std::int64_t>(want))
            << d << " " << u << " " << e;
          encoded.push_back(e);
          expected.push_back(static_cast<std::int64_t>(want));
        }
      }
    }
  }
  int error = 0;
  EXPECT_EQ(gqe::temporal::encode_interval(-26'687'971, 0, error), -9223362604800000000LL);
  EXPECT_EQ(gqe::temporal::interval_folded_micros(-9223362604800000000LL),
            -26'687'971LL * day);
  // One month past the limit does not encode.
  gqe::temporal::encode_interval(top + 1, 0, error);
  EXPECT_NE(error, 0);
  // The kernel.
  cudf::test::fixed_width_column_wrapper<std::int64_t> const column(encoded.begin(),
                                                                     encoded.end());
  auto const got = durations(gqe::temporal::interval_micros(column)->view());
  ASSERT_EQ(got.size(), expected.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_EQ(got[i], expected[i]) << encoded[i];
  }
}

/**
 * The data of a NULL row is not read (build-090 compute-sanitizer initcheck): cuDF leaves the data
 * of an ALL_NULL column uninitialized, so a kernel that reads it is reported by initcheck (the
 * values are discarded either way). With a slice (offset 5) the valid rows keep their values.
 */
TEST(SpatialTemporalTest, MicrosOfNullRowsReadNoData)
{
  auto const nulls = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, 100, cudf::mask_state::ALL_NULL);
  auto const all_null = durations(gqe::temporal::interval_micros(nulls->view())->view());
  ASSERT_EQ(all_null.size(), 100U);
  for (auto const& v : all_null) {
    EXPECT_FALSE(v.has_value());
  }
  std::vector<std::int64_t> values;
  std::vector<bool> valid;
  for (std::int64_t i = 0; i < 70; ++i) {
    values.push_back(i * 1'000'003);  // micros only: folded to themselves
    valid.push_back(i % 3 != 0);
  }
  cudf::test::fixed_width_column_wrapper<std::int64_t> const column(
    values.begin(), values.end(), valid.begin());
  auto const sliced = cudf::slice(column, {5, 70})[0];
  auto const got    = durations(gqe::temporal::interval_micros(sliced)->view());
  ASSERT_EQ(got.size(), 65U);
  for (std::size_t i = 0; i < got.size(); ++i) {
    auto const row = i + 5;
    if (valid[row]) {
      EXPECT_EQ(got[i], values[row]) << row;
    } else {
      EXPECT_FALSE(got[i].has_value()) << row;
    }
  }
}

TEST(SpatialTemporalTest, PolygonDistancesAsDuckDB)
{
  auto const points = trip_points();
  for (auto const& s : duckdb_dwithin) {
    auto const text = points.at(s.tripkey);
    auto const r    = std::bit_cast<double>(s.distance);
    auto const below = std::nextafter(r, 0.0);
    auto const column = strings_column({text});
    for (auto const& [limit, expected] : {std::pair{r, s.at}, std::pair{below, s.below}}) {
      auto const got = host_values<bool>(
        gqe::spatial::point_polygon_dwithin(column, polygon(s.polygon), limit)->view());
      EXPECT_EQ(got[0], expected) << "polygon " << s.polygon << ", trip " << s.tripkey;
    }
  }
  // Designed points (DuckDB 1.5.6, radii 0, 0.19, 0.2, 0.21): in the hole (distance to its ring
  // 0.19999999999999574), inside the shell, on the shell, POINT EMPTY (false), NULL (NULL).
  double const nan = std::nan("");
  std::vector<std::optional<std::string>> const designed{point_text(-111.8, 35.3),
                                                         point_text(-112.2, 35.0),
                                                         point_text(-112.3, 35.0),
                                                         point_text(nan, nan),
                                                         point_text(-111.7, 34.8),
                                                         point_text(-111.906, 34.7347),
                                                         std::nullopt};
  std::vector<std::vector<std::optional<bool>>> const duckdb_hole{{false, false, true, true},
                                                                  {true, true, true, true},
                                                                  {true, true, true, true},
                                                                  {false, false, false, false},
                                                                  {false, true, true, true},
                                                                  {false, true, true, true}};
  std::vector<std::vector<std::optional<bool>>> const duckdb_flagstaff{
    {false, false, false, false},
    {false, false, false, false},
    {false, false, false, false},
    {false, false, false, false},
    {true, true, true, true},
    {true, true, true, true}};
  auto const column   = strings_column(designed);
  double const radii[] = {0.0, 0.19, 0.2, 0.21};
  for (int which : {0, 1}) {
    for (int k = 0; k < 4; ++k) {
      auto const got = host_values<bool>(
        gqe::spatial::point_polygon_dwithin(column, polygon(which), radii[k])->view());
      auto const& expected = which == 0 ? duckdb_flagstaff : duckdb_hole;
      for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(got[i], expected[i][k]) << "polygon " << which << ", point " << i << ", r " << radii[k];
      }
      EXPECT_FALSE(got.back().has_value());
    }
  }
  // Not a 2D POINT: fails loudly.
  EXPECT_THROW(gqe::spatial::point_polygon_dwithin(strings_column({std::string("\\x0")}), polygon(0), 1.0),
               std::invalid_argument);
}
