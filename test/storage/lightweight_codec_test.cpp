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

/**
 * @file
 * @brief CP6: the lightweight codec on the host (no GPU): scheme choice, bit-exact round trips,
 * random access, the incompressible fallback and the partition layout.
 */

#include <gqe/storage/lightweight_codec.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace lwc = gqe::storage::lwc;

namespace {

template <class T>
[[nodiscard]] std::byte const* bytes_of(std::vector<T> const& v)
{
  return reinterpret_cast<std::byte const*>(v.data());
}

/// Every partition decodes to the input bytes, and random access equals the full decode.
template <class T>
void expect_fixed_round_trip(std::vector<T> const& values,
                             lwc::encoded_column const& encoded,
                             std::uint64_t partition_size)
{
  ASSERT_EQ(encoded.rows, values.size());
  ASSERT_EQ(encoded.headers.size(), (values.size() + partition_size - 1) / partition_size);
  auto const width = static_cast<unsigned>(sizeof(T));
  std::uint64_t row = 0;
  for (auto const& h : encoded.headers) {
    ASSERT_EQ(h.payload_offset % 8, 0u);
    ASSERT_LE(h.payload_offset + h.payload_bytes, encoded.payload.size());
    auto const* payload = encoded.payload.data() + h.payload_offset;
    std::vector<T> decoded(h.num_rows);
    lwc::decode_fixed(h, payload, width, reinterpret_cast<std::byte*>(decoded.data()));
    ASSERT_EQ(0, std::memcmp(decoded.data(), values.data() + row, h.num_rows * sizeof(T)))
      << "scheme " << lwc::scheme_name(h.kind()) << " at row " << row;
    for (std::uint64_t i = 0; i < h.num_rows; ++i) {
      auto const bits = lwc::fixed_value_bits(h, payload, width, i);
      T value;
      std::memcpy(&value, &bits, sizeof(T));
      ASSERT_EQ(0, std::memcmp(&value, &values[row + i], sizeof(T)))
        << "random access, scheme " << lwc::scheme_name(h.kind()) << " row " << row + i;
    }
    row += h.num_rows;
  }
  ASSERT_EQ(row, values.size());
  EXPECT_EQ(encoded.verify_fallbacks, 0u);
}

/// Strings `values` as offsets + chars.
struct string_column {
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  explicit string_column(std::vector<std::string> const& values)
  {
    for (auto const& v : values) {
      chars += v;
      offsets.push_back(static_cast<std::int32_t>(chars.size()));
    }
  }
};

void expect_string_round_trip(std::vector<std::string> const& values,
                              lwc::encoded_column const& encoded,
                              std::uint64_t partition_size)
{
  ASSERT_EQ(encoded.headers.size(), (values.size() + partition_size - 1) / partition_size);
  std::uint64_t row = 0;
  for (auto const& h : encoded.headers) {
    auto const* payload = encoded.payload.data() + h.payload_offset;
    std::vector<std::int64_t> offsets;
    std::vector<std::byte> chars;
    lwc::decode_strings(h, payload, offsets, chars);
    ASSERT_EQ(offsets.size(), h.num_rows + 1u);
    ASSERT_EQ(chars.size(), h.chars_bytes);
    for (std::uint64_t i = 0; i < h.num_rows; ++i) {
      std::string const got(reinterpret_cast<char const*>(chars.data()) + offsets[i],
                            static_cast<std::size_t>(offsets[i + 1] - offsets[i]));
      ASSERT_EQ(got, values[row + i]) << "scheme " << lwc::scheme_name(h.kind());
      std::uint64_t first = 0, length = 0;
      lwc::string_span(h, payload, i, first, length);
      ASSERT_EQ(std::string(reinterpret_cast<char const*>(payload) + first, length),
                values[row + i]);
      ASSERT_LE(lwc::staged_bytes(h), h.payload_bytes);
    }
    row += h.num_rows;
  }
  EXPECT_EQ(row, values.size());
  EXPECT_EQ(encoded.verify_fallbacks, 0u);
}

[[nodiscard]] std::uint64_t count(lwc::encoded_column const& e, lwc::scheme s)
{
  return e.scheme_counts[static_cast<std::size_t>(s)];
}

constexpr std::uint64_t P = 1000;  // partition size of most tests

}  // namespace

TEST(LightweightCodec, ConstantPartitions)
{
  std::vector<std::int32_t> values(2500, 7);
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 4, lwc::value_kind::signed_integer, P);
  EXPECT_EQ(count(e, lwc::scheme::constant), 3u);
  EXPECT_TRUE(e.payload.empty());
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, FrameOfReferenceSignedNegative)
{
  std::vector<std::int64_t> values;
  std::mt19937_64 rng(1);
  for (int i = 0; i < 3000; ++i) {
    values.push_back(-1'000'000'000'000LL + static_cast<std::int64_t>(rng() % 5000));
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::signed_integer, P);
  EXPECT_EQ(count(e, lwc::scheme::frame), 3u);
  for (auto const& h : e.headers) {
    EXPECT_LE(h.bit_width, 13);
  }
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, FrameOfReferenceNarrowSignedAndUnsigned)
{
  std::vector<std::int8_t> s8;
  std::vector<std::uint16_t> u16;
  std::vector<std::int16_t> s16;
  for (int i = 0; i < 2000; ++i) {  // whole partitions: a tiny last one stays plain
    s8.push_back(static_cast<std::int8_t>((i % 7) - 3));
    u16.push_back(static_cast<std::uint16_t>(65000 + i % 300));
    s16.push_back(static_cast<std::int16_t>(i % 2 == 0 ? -32768 + i % 5 : -32760));
  }
  auto const e8 = lwc::encode_fixed(bytes_of(s8), s8.size(), 1, lwc::value_kind::signed_integer, P);
  expect_fixed_round_trip(s8, e8, P);
  auto const eu = lwc::encode_fixed(bytes_of(u16), u16.size(), 2, lwc::value_kind::unsigned_integer, P);
  expect_fixed_round_trip(u16, eu, P);
  auto const es = lwc::encode_fixed(bytes_of(s16), s16.size(), 2, lwc::value_kind::signed_integer, P);
  expect_fixed_round_trip(s16, es, P);
  EXPECT_EQ(count(eu, lwc::scheme::plain), 0u);
}

TEST(LightweightCodec, FrameFullInt64RangeFallsBackToPlain)
{
  std::vector<std::int64_t> values{std::numeric_limits<std::int64_t>::min(),
                                   std::numeric_limits<std::int64_t>::max(), 0, -1};
  for (int i = 0; i < 996; ++i) {
    values.push_back(static_cast<std::int64_t>(std::mt19937_64(i)()));
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::signed_integer, P);
  EXPECT_EQ(count(e, lwc::scheme::plain), 1u);
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, DictionaryOfWideValues)
{
  std::vector<std::int64_t> palette{-5, 1LL << 60, 42, std::numeric_limits<std::int64_t>::min()};
  std::vector<std::int64_t> values;
  for (int i = 0; i < 3000; ++i) {
    values.push_back(palette[(i * 7) % palette.size()]);
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::signed_integer, P);
  EXPECT_EQ(count(e, lwc::scheme::dict), 3u);
  for (auto const& h : e.headers) {
    EXPECT_EQ(h.dict_size, 4u);
    EXPECT_EQ(h.bit_width, 2);
  }
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, DictionaryOfDoubleBitPatterns)
{
  double const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> palette{0.1, -0.0, nan, std::numeric_limits<double>::infinity(), 3.0};
  std::vector<double> values;
  for (int i = 0; i < 2000; ++i) {
    values.push_back(palette[(i * 3) % palette.size()]);
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::float64, P);
  EXPECT_EQ(count(e, lwc::scheme::dict), 2u);
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, FloatsNeverUseFrameOfReference)
{
  std::vector<float> values;
  for (int i = 0; i < 2000; ++i) {
    values.push_back(static_cast<float>(i) * 0.37f);
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 4, lwc::value_kind::float32, P);
  EXPECT_EQ(count(e, lwc::scheme::frame), 0u);
  EXPECT_EQ(count(e, lwc::scheme::alp), 0u);
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, AlpDecimalsWithExceptions)
{
  std::vector<double> values;
  std::mt19937_64 rng(3);
  for (int i = 0; i < 3000; ++i) {
    values.push_back(static_cast<double>(rng() % 100000) / 100.0);  // two decimals
  }
  values[5]    = std::numeric_limits<double>::quiet_NaN();
  values[17]   = -0.0;
  values[1200] = std::numeric_limits<double>::infinity();
  values[2999] = 1.0 / 3.0;
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::float64, P);
  EXPECT_EQ(count(e, lwc::scheme::alp), 3u);
  EXPECT_EQ(e.headers[0].num_exceptions, 2u);
  EXPECT_EQ(e.headers[0].exponent, 2);
  EXPECT_EQ(e.headers[1].num_exceptions, 1u);
  EXPECT_EQ(e.headers[2].num_exceptions, 1u);
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, AlpNegativeAndLargeExponent)
{
  std::vector<double> values;
  for (int i = 0; i < 1500; ++i) {
    values.push_back(-12.345678 + static_cast<double>(i % 97) * 1e-6);
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::float64, P);
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, IncompressibleFallbackIsPlain)
{
  std::vector<std::uint64_t> values;
  std::mt19937_64 rng(7);
  for (int i = 0; i < 2500; ++i) {
    values.push_back(rng());
  }
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::unsigned_integer, P);
  EXPECT_EQ(count(e, lwc::scheme::plain), 3u);
  expect_fixed_round_trip(values, e, P);
  std::vector<double> doubles;
  for (int i = 0; i < 2500; ++i) {
    auto const bits = rng() >> 2;  // random finite doubles
    double d;
    std::memcpy(&d, &bits, 8);
    doubles.push_back(d);
  }
  auto const ed = lwc::encode_fixed(bytes_of(doubles), doubles.size(), 8, lwc::value_kind::float64, P);
  EXPECT_EQ(count(ed, lwc::scheme::plain), 3u);
  expect_fixed_round_trip(doubles, ed, P);
}

TEST(LightweightCodec, SavingThresholdEdge)
{
  // 7 of 8 bits: FOR saves 12.5 % minus the directory entry; at a 10 % minimum it is kept for a
  // large partition and refused when the minimum saving is 20 %.
  std::vector<std::uint8_t> values;
  for (int i = 0; i < 8000; ++i) {
    values.push_back(static_cast<std::uint8_t>((i * 37) % 128));
  }
  auto const kept = lwc::encode_fixed(bytes_of(values), values.size(), 1, lwc::value_kind::unsigned_integer, 8000);
  EXPECT_EQ(count(kept, lwc::scheme::frame), 1u);
  lwc::encode_options strict;
  strict.min_saving   = 0.2;
  auto const refused  = lwc::encode_fixed(bytes_of(values), values.size(), 1, lwc::value_kind::unsigned_integer, 8000, strict);
  EXPECT_EQ(count(refused, lwc::scheme::plain), 1u);
  expect_fixed_round_trip(values, kept, 8000);
  expect_fixed_round_trip(values, refused, 8000);
}

TEST(LightweightCodec, NullSlotGarbageIsPreserved)
{
  // The codec sees null slots as ordinary values: whatever bytes they hold come back.
  std::vector<std::int32_t> values(1000, 100);
  values[3]   = static_cast<std::int32_t>(0xdeadbeef);
  values[999] = 0;
  auto const e = lwc::encode_fixed(bytes_of(values), values.size(), 4, lwc::value_kind::signed_integer, P);
  expect_fixed_round_trip(values, e, P);
}

TEST(LightweightCodec, BoolsAndDatesAndDecimals)
{
  std::vector<std::uint8_t> bools;
  std::vector<std::int32_t> dates;
  std::vector<std::int64_t> decimals;
  for (int i = 0; i < 2100; ++i) {
    bools.push_back(static_cast<std::uint8_t>(i % 3 == 0));
    dates.push_back(19000 + i / 50);
    decimals.push_back(1234500 + (i % 11) * 25);  // DECIMAL64 scaled integers
  }
  auto const eb = lwc::encode_fixed(bytes_of(bools), bools.size(), 1, lwc::value_kind::unsigned_integer, P);
  for (auto const& h : eb.headers) {
    EXPECT_EQ(h.kind(), lwc::scheme::frame);
    EXPECT_EQ(h.bit_width, 1);
  }
  expect_fixed_round_trip(bools, eb, P);
  expect_fixed_round_trip(
    dates, lwc::encode_fixed(bytes_of(dates), dates.size(), 4, lwc::value_kind::signed_integer, P), P);
  expect_fixed_round_trip(decimals,
                          lwc::encode_fixed(bytes_of(decimals), decimals.size(), 8, lwc::value_kind::signed_integer, P),
                          P);
}

TEST(LightweightCodec, EmptySingleRowAndPartialLastPartition)
{
  std::vector<std::int32_t> empty;
  auto const e0 = lwc::encode_fixed(bytes_of(empty), 0, 4, lwc::value_kind::signed_integer, P);
  EXPECT_TRUE(e0.headers.empty());
  EXPECT_TRUE(e0.payload.empty());
  std::vector<std::int32_t> one{-17};
  auto const e1 = lwc::encode_fixed(bytes_of(one), 1, 4, lwc::value_kind::signed_integer, P);
  ASSERT_EQ(e1.headers.size(), 1u);
  expect_fixed_round_trip(one, e1, P);
  std::vector<std::int32_t> partial;
  for (int i = 0; i < 2001; ++i) {
    partial.push_back(i);
  }
  auto const e2 = lwc::encode_fixed(bytes_of(partial), partial.size(), 4, lwc::value_kind::signed_integer, P);
  ASSERT_EQ(e2.headers.size(), 3u);
  EXPECT_EQ(e2.headers[2].num_rows, 1u);
  expect_fixed_round_trip(partial, e2, P);
  auto const empty_strings = lwc::encode_strings(nullptr, std::vector<std::int32_t>{0}.data(), false, 0, P);
  EXPECT_TRUE(empty_strings.headers.empty());
}

TEST(LightweightCodec, DeterministicAcrossThreadCounts)
{
  std::vector<std::int64_t> values;
  std::mt19937_64 rng(11);
  for (int i = 0; i < 20000; ++i) {
    values.push_back(static_cast<std::int64_t>(rng() % (i % 3 == 0 ? 4 : 100000)));
  }
  lwc::encode_options one;
  one.threads = 1;
  lwc::encode_options many;
  many.threads = 8;
  auto const a = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::signed_integer, P, one);
  auto const b = lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::signed_integer, P, many);
  ASSERT_EQ(a.payload, b.payload);
  ASSERT_EQ(a.headers.size(), b.headers.size());
  EXPECT_EQ(0, std::memcmp(a.headers.data(), b.headers.data(), a.headers.size() * sizeof(lwc::partition_header)));
  expect_fixed_round_trip(values, a, P);
}

TEST(LightweightCodec, StringDictionary)
{
  std::vector<std::string> palette{"", "GOOGLE", "https://example.org/a?b=c", "x"};
  std::vector<std::string> values;
  for (int i = 0; i < 2500; ++i) {
    values.push_back(palette[(i * 5) % palette.size()]);
  }
  string_column const c(values);
  auto const e = lwc::encode_strings(reinterpret_cast<std::byte const*>(c.chars.data()), c.offsets.data(), false, values.size(), P);
  EXPECT_EQ(count(e, lwc::scheme::s_dict), 3u);
  EXPECT_EQ(e.chars_bytes, c.chars.size());
  for (auto const& h : e.headers) {
    EXPECT_EQ(h.dict_size, 4u);
  }
  expect_string_round_trip(values, e, P);
}

TEST(LightweightCodec, StringUniqueValuesUseOffsets)
{
  std::vector<std::string> values;
  std::mt19937_64 rng(5);
  for (int i = 0; i < 2100; ++i) {
    std::string s;
    auto const n = rng() % 40;
    for (std::uint64_t k = 0; k < n; ++k) {
      s.push_back(static_cast<char>('a' + rng() % 26));
    }
    values.push_back(s + std::to_string(i));
  }
  string_column const c(values);
  auto const e = lwc::encode_strings(reinterpret_cast<std::byte const*>(c.chars.data()), c.offsets.data(), false, values.size(), P);
  EXPECT_EQ(count(e, lwc::scheme::s_for), 3u);
  expect_string_round_trip(values, e, P);
}

TEST(LightweightCodec, StringsEmptyNullRowsAndWideOffsets)
{
  // Null rows of a cuDF strings column have length 0: they are ordinary empty strings here.
  std::vector<std::string> values;
  for (int i = 0; i < 1500; ++i) {
    values.push_back(i % 4 == 0 ? std::string() : std::string(static_cast<std::size_t>(i % 300), 'q'));
  }
  string_column const c(values);
  std::vector<std::int64_t> wide(c.offsets.begin(), c.offsets.end());
  auto const e32 = lwc::encode_strings(reinterpret_cast<std::byte const*>(c.chars.data()), c.offsets.data(), false, values.size(), P);
  auto const e64 = lwc::encode_strings(reinterpret_cast<std::byte const*>(c.chars.data()), wide.data(), true, values.size(), P);
  EXPECT_EQ(e32.payload, e64.payload);
  expect_string_round_trip(values, e32, P);
  std::vector<std::string> all_empty(1000, "");
  string_column const z(all_empty);
  auto const ez = lwc::encode_strings(reinterpret_cast<std::byte const*>(z.chars.data()), z.offsets.data(), false, all_empty.size(), P);
  expect_string_round_trip(all_empty, ez, P);
}

TEST(LightweightCodec, StringSlicedInputOffsetsNeedNotStartAtZero)
{
  std::vector<std::string> values;
  for (int i = 0; i < 1200; ++i) {
    values.push_back("v" + std::to_string(i % 10));
  }
  string_column c(values);
  // Shift every offset: the encoder works on offsets relative to the column's first offset.
  std::string padded = "PREFIX" + c.chars;
  for (auto& o : c.offsets) {
    o += 6;
  }
  auto const e = lwc::encode_strings(reinterpret_cast<std::byte const*>(padded.data()), c.offsets.data(), false, values.size(), P);
  EXPECT_EQ(e.chars_bytes, padded.size() - 6);
  expect_string_round_trip(values, e, P);
}

TEST(LightweightCodec, RejectsBadArguments)
{
  std::vector<std::int32_t> v(10, 1);
  EXPECT_THROW(std::ignore = lwc::encode_fixed(bytes_of(v), v.size(), 3, lwc::value_kind::signed_integer, P), std::invalid_argument);
  EXPECT_THROW(std::ignore = lwc::encode_fixed(bytes_of(v), v.size(), 4, lwc::value_kind::float64, P), std::invalid_argument);
  EXPECT_THROW(std::ignore = lwc::encode_fixed(bytes_of(v), v.size(), 4, lwc::value_kind::signed_integer, 0), std::invalid_argument);
}

TEST(LightweightCodec, CorruptedPayloadIsDetectedByReDecode)
{
  // The reference decoder is what the encoder checks against: a flipped payload bit changes the
  // decode, which is what makes the encoder's comparison discriminating.
  std::vector<std::int32_t> values;
  for (int i = 0; i < 1000; ++i) {
    values.push_back(i % 50);
  }
  auto e = lwc::encode_fixed(bytes_of(values), values.size(), 4, lwc::value_kind::signed_integer, P);
  ASSERT_NE(e.headers[0].kind(), lwc::scheme::plain);
  e.payload[0] ^= std::byte{1};
  std::vector<std::int32_t> decoded(1000);
  lwc::decode_fixed(e.headers[0], e.payload.data(), 4, reinterpret_cast<std::byte*>(decoded.data()));
  EXPECT_NE(0, std::memcmp(decoded.data(), values.data(), 4000));
}

TEST(LightweightCodec, UnpackStraddlesWords)
{
  std::vector<std::uint64_t> values;
  for (std::uint64_t i = 0; i < 300; ++i) {
    values.push_back((i * 0x9E3779B97F4A7C15ULL) & ((1ULL << 61) - 1));
  }
  for (unsigned bits : {1u, 3u, 7u, 13u, 31u, 33u, 61u, 63u, 64u}) {
    std::vector<std::uint64_t> masked;
    for (auto v : values) {
      masked.push_back(bits == 64 ? v : v & ((1ULL << bits) - 1));
    }
    std::vector<std::uint64_t> words(lwc::packed_bytes(masked.size(), bits) / 8, 0);
    for (std::size_t i = 0; i < masked.size(); ++i) {
      auto const bit = i * bits;
      words[bit >> 6] |= masked[i] << (bit & 63);
      if ((bit & 63) + bits > 64) { words[(bit >> 6) + 1] |= masked[i] >> (64 - (bit & 63)); }
    }
    for (std::size_t i = 0; i < masked.size(); ++i) {
      ASSERT_EQ(lwc::unpack(words.data(), i, bits), masked[i]) << bits << " bits, value " << i;
    }
  }
  EXPECT_EQ(lwc::bits_for(0), 0u);
  EXPECT_EQ(lwc::bits_for(1), 1u);
  EXPECT_EQ(lwc::bits_for(255), 8u);
  EXPECT_EQ(lwc::bits_for(~0ULL), 64u);
}

// Review r1 blocker: a 100,000-row DOUBLE partition of 99,999 zeros and one 0.01 after the
// exponent sample. ALP wins with a zero-width integer stream and one exception, which must be
// collected although no code bits are packed.
TEST(LightweightCodec, ZeroWidthAlpKeepsItsExceptions)
{
  constexpr std::uint64_t rows = 100'000;
  std::vector<double> values(rows, 0.0);
  values.back() = 0.01;
  auto const e = lwc::encode_fixed(bytes_of(values), rows, 8, lwc::value_kind::float64, rows);
  ASSERT_EQ(e.headers.size(), 1U);
  auto const& h = e.headers.front();
  EXPECT_EQ(h.kind(), lwc::scheme::alp);
  EXPECT_EQ(h.bit_width, 0);
  EXPECT_EQ(h.num_exceptions, 1U);
  EXPECT_TRUE(lwc::fixed_header_valid(h, h.payload_bytes, 8));
  expect_fixed_round_trip(values, e, rows);
}

// The same with other exceptional bit patterns after the sample: -0.0, two NaN payloads,
// infinities and a subnormal, each kept bit for bit.
TEST(LightweightCodec, ZeroWidthAlpKeepsExceptionalBitPatterns)
{
  constexpr std::uint64_t rows = 100'000;
  std::vector<double> values(rows, 0.0);
  auto const from_bits = [](std::uint64_t bits) {
    double d;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
  };
  values[50'000] = -0.0;
  values[60'000] = from_bits(0x7ff8000000000001ULL);  // quiet NaN, payload 1
  values[60'001] = from_bits(0xfff4000000000abcULL);  // negative signalling NaN payload
  values[70'000] = std::numeric_limits<double>::infinity();
  values[70'001] = -std::numeric_limits<double>::infinity();
  values[99'999] = std::numeric_limits<double>::denorm_min();
  auto const e = lwc::encode_fixed(bytes_of(values), rows, 8, lwc::value_kind::float64, rows);
  ASSERT_EQ(e.headers.size(), 1U);
  EXPECT_EQ(e.headers.front().kind(), lwc::scheme::alp);
  EXPECT_EQ(e.headers.front().num_exceptions, 6U);
  expect_fixed_round_trip(values, e, rows);
}

// Review r1: equal-size ALP and DICT candidates choose DICT (tie order CONST, FOR, DICT, ALP).
// 128 rows alternating 0.0 and 2.0: ALP is 2 bits x 128 = 32 bytes, DICT 16 + 16 = 32 bytes.
TEST(LightweightCodec, DictionaryWinsATieWithAlp)
{
  std::vector<double> values;
  for (int i = 0; i < 128; ++i) {
    values.push_back(i % 2 == 0 ? 0.0 : 2.0);
  }
  auto const e =
    lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::float64, 128);
  ASSERT_EQ(e.headers.size(), 1U);
  EXPECT_EQ(e.headers.front().kind(), lwc::scheme::dict);
  EXPECT_EQ(e.headers.front().payload_bytes, 32U);
  expect_fixed_round_trip(values, e, 128);
}

// Headers whose sections leave the payload are rejected before any decode.
TEST(LightweightCodec, HeaderValidationRejectsOutOfBoundsSections)
{
  std::vector<double> values(100'000, 0.0);
  values.back() = 0.01;
  auto const e =
    lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::float64, 100'000);
  auto h = e.headers.front();
  ASSERT_EQ(h.kind(), lwc::scheme::alp);
  EXPECT_TRUE(lwc::fixed_header_valid(h, h.payload_bytes, 8));
  EXPECT_FALSE(lwc::fixed_header_valid(h, h.payload_bytes, 4));
  h.num_exceptions += 1;
  EXPECT_FALSE(lwc::fixed_header_valid(h, h.payload_bytes, 8));
  h = e.headers.front();
  EXPECT_FALSE(lwc::fixed_header_valid(h, h.payload_bytes - 8, 8));
  std::vector<std::string> strings{"a", "bb", "a", "bb"};
  string_column const c(strings);
  auto const s = lwc::encode_strings(
    reinterpret_cast<std::byte const*>(c.chars.data()), c.offsets.data(), false, 4, 4);
  auto sh = s.headers.front();
  EXPECT_TRUE(lwc::string_header_valid(sh, sh.payload_bytes));
  sh.section1 = sh.payload_bytes + 8;
  EXPECT_FALSE(lwc::string_header_valid(sh, sh.payload_bytes));
}

// Review r2: bounds are checked without unsigned wraparound, and DICT codes are 8-byte aligned.
TEST(LightweightCodec, HeaderValidationResistsWraparoundAndMisalignment)
{
  std::vector<double> values(100'000, 0.0);
  values.back() = 0.01;
  auto const alp =
    lwc::encode_fixed(bytes_of(values), values.size(), 8, lwc::value_kind::float64, 100'000);
  auto h = alp.headers.front();
  ASSERT_EQ(h.kind(), lwc::scheme::alp);
  ASSERT_EQ(h.num_exceptions, 1U);
  h.section2 = std::numeric_limits<std::uint64_t>::max() - 7;  // + 8 wraps to 0
  EXPECT_FALSE(lwc::fixed_header_valid(h, h.payload_bytes, 8));
  h          = alp.headers.front();
  h.section1 = std::numeric_limits<std::uint64_t>::max() - 3;  // + 4 wraps to 0
  EXPECT_FALSE(lwc::fixed_header_valid(h, h.payload_bytes, 8));

  std::vector<std::int64_t> keys;
  for (int i = 0; i < 1000; ++i) {
    keys.push_back(i % 2 == 0 ? -5 : std::int64_t{1} << 60);
  }
  auto const dict = lwc::encode_fixed(reinterpret_cast<std::byte const*>(keys.data()),
                                      keys.size(),
                                      8,
                                      lwc::value_kind::signed_integer,
                                      1000);
  auto d = dict.headers.front();
  ASSERT_EQ(d.kind(), lwc::scheme::dict);
  EXPECT_TRUE(lwc::fixed_header_valid(d, d.payload_bytes, 8));
  d.section1 += 4;  // misaligned codes
  EXPECT_FALSE(lwc::fixed_header_valid(d, d.payload_bytes, 8));
  d          = dict.headers.front();
  d.section1 = std::numeric_limits<std::uint64_t>::max() - 7;
  EXPECT_FALSE(lwc::fixed_header_valid(d, d.payload_bytes, 8));
}
