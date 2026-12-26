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

/**
 * @file
 * @brief Lightweight compression of in-memory columns (CP6): the stored format, the host encoder
 * and the reference decoder.
 *
 * A column of one row group is split into its zone-map partitions. Each partition is stored in
 * the smallest of a few schemes chosen from the partition's own data:
 *
 * - fixed width: PLAIN, CONST, FOR (frame of reference + bitpacking), DICT (dictionary of values +
 *   bitpacked codes), ALP (FLOAT64 as decimal-scaled integers + exceptions);
 * - strings: S_FOR (bitpacked partition-local offsets + raw characters, the plain equivalent) and
 *   S_DICT (dictionary of strings + bitpacked codes).
 *
 * Every scheme decodes every row on its own (random access), so the device decoder and the fused
 * late-materialization gather use the same functions as the host reference decoder below. The
 * functions marked `GQE_LWC_HD` compile for host and device.
 *
 * Decoding is bit-exact: a decoded partition is byte-identical to the stored input, including the
 * values under null rows. The encoder decodes every partition with the reference decoder and
 * compares the bytes; a mismatch stores the partition in its plain scheme.
 *
 * This header and its translation unit depend on no cuDF, RMM or CUDA header.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#if defined(__CUDACC__)
#define GQE_LWC_HD __host__ __device__ __forceinline__
#else
#define GQE_LWC_HD inline
#endif

namespace gqe::storage::lwc {

/// Encoding of one partition.
enum class scheme : std::uint8_t {
  plain    = 0,  ///< Fixed width: raw values.
  constant = 1,  ///< Fixed width: every row holds `base`.
  frame    = 2,  ///< Fixed width integers: `base + code`, codes bitpacked (FOR).
  dict     = 3,  ///< Fixed width: dictionary of values, codes bitpacked.
  alp      = 4,  ///< FLOAT64: `(base + code) / 10^exponent`, plus exceptions.
  s_dict   = 5,  ///< Strings: dictionary of strings, codes bitpacked.
  s_for    = 6,  ///< Strings: bitpacked local offsets and raw characters.
};

/// Number of schemes.
inline constexpr std::size_t num_schemes = 7;

/// Short name of `s`, as used in evidence marks and logs ("plain", "const", "for", ...).
[[nodiscard]] char const* scheme_name(scheme s) noexcept;

/// How the encoder orders and compares the raw bits of a fixed-width value.
enum class value_kind : std::uint8_t {
  signed_integer,    ///< Two's complement integers (incl. dates, timestamps, durations, decimals).
  unsigned_integer,  ///< Unsigned integers and BOOL8.
  float32,           ///< IEEE binary32: bit patterns only (CONST, DICT).
  float64,           ///< IEEE binary64: bit patterns (CONST, DICT) and ALP.
};

/**
 * @brief Directory entry of one partition (64 bytes, trivially copyable to the device).
 *
 * Section offsets are relative to the start of the partition's payload.
 */
struct partition_header {
  std::uint8_t scheme_id;        ///< `scheme` of the partition.
  std::uint8_t bit_width;        ///< Code bits: FOR, DICT, ALP, S_DICT codes, S_FOR offsets.
  std::uint8_t aux_bits;         ///< S_DICT: bits of the dictionary offsets.
  std::int8_t exponent;          ///< ALP: decimal exponent.
  std::uint32_t num_rows;        ///< Rows of the partition.
  std::uint64_t base;            ///< CONST value bits, FOR minimum, ALP minimum integer.
  std::uint64_t payload_offset;  ///< Offset of the payload in the column's payload buffer.
  std::uint64_t payload_bytes;   ///< Bytes of the payload.
  std::uint64_t section1;  ///< DICT/S_DICT codes, ALP exception rows, S_FOR characters.
  std::uint64_t section2;  ///< S_DICT dictionary characters, ALP exception values.
  std::uint32_t dict_size;       ///< DICT/S_DICT entries.
  std::uint32_t num_exceptions;  ///< ALP exceptions.
  std::uint64_t chars_bytes;     ///< Strings: decoded characters of the partition.

  [[nodiscard]] GQE_LWC_HD scheme kind() const noexcept { return static_cast<scheme>(scheme_id); }
};

static_assert(sizeof(partition_header) == 64, "partition_header must stay 64 bytes");

/// Largest ALP exponent. Every power of ten up to 10^22 is exact in binary64.
inline constexpr int max_alp_exponent = 18;

/// Largest dictionary of a fixed-width partition.
inline constexpr std::uint32_t max_fixed_dict_size = 1u << 16;

// ----- Bit and byte access (host and device) -----

/// Bytes of `count` values of `bits` bits, packed into whole 64-bit words.
[[nodiscard]] GQE_LWC_HD std::uint64_t packed_bytes(std::uint64_t count, unsigned bits) noexcept
{
  return (count * bits + 63) / 64 * 8;
}

/// Bits needed for values in `[0, span]`.
[[nodiscard]] GQE_LWC_HD unsigned bits_for(std::uint64_t span) noexcept
{
  unsigned bits = 0;
  while (span != 0) {
    ++bits;
    span >>= 1;
  }
  return bits;
}

/// Value `i` of a little-endian bitstream of `bits`-bit values in 64-bit words.
[[nodiscard]] GQE_LWC_HD std::uint64_t unpack(std::uint64_t const* words,
                                              std::uint64_t i,
                                              unsigned bits) noexcept
{
  if (bits == 0) { return 0; }
  auto const bit   = i * bits;
  auto const word  = bit >> 6;
  auto const shift = static_cast<unsigned>(bit & 63);
  std::uint64_t value = words[word] >> shift;
  if (shift + bits > 64) { value |= words[word + 1] << (64 - shift); }
  return bits == 64 ? value : value & ((std::uint64_t{1} << bits) - 1);
}

/// The `width` low bytes at `p` (little endian), zero-extended.
[[nodiscard]] GQE_LWC_HD std::uint64_t load_bits(std::byte const* p, unsigned width) noexcept
{
  std::uint64_t value = 0;
  for (unsigned k = 0; k < width; ++k) {
    value |= static_cast<std::uint64_t>(static_cast<unsigned char>(p[k])) << (8 * k);
  }
  return value;
}

/// 10^e as an exact binary64, for 0 <= e <= max_alp_exponent.
[[nodiscard]] GQE_LWC_HD double power_of_ten(int e) noexcept
{
  switch (e) {
    case 0: return 1e0;
    case 1: return 1e1;
    case 2: return 1e2;
    case 3: return 1e3;
    case 4: return 1e4;
    case 5: return 1e5;
    case 6: return 1e6;
    case 7: return 1e7;
    case 8: return 1e8;
    case 9: return 1e9;
    case 10: return 1e10;
    case 11: return 1e11;
    case 12: return 1e12;
    case 13: return 1e13;
    case 14: return 1e14;
    case 15: return 1e15;
    case 16: return 1e16;
    case 17: return 1e17;
    default: return 1e18;
  }
}

/// The ALP value of integer `k` at exponent `e`: the correctly rounded quotient `k / 10^e`.
[[nodiscard]] GQE_LWC_HD std::uint64_t alp_value_bits(std::int64_t k, int e) noexcept
{
#if defined(__CUDA_ARCH__)
  double const value = __ddiv_rn(__ll2double_rn(k), power_of_ten(e));
  return static_cast<std::uint64_t>(__double_as_longlong(value));
#else
  double const value = static_cast<double>(k) / power_of_ten(e);
  std::uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
#endif
}

// ----- Random access (host and device) -----

/**
 * @brief The raw bits of row `row` of a fixed-width partition, zero-extended from `width` bytes.
 *
 * ALP exceptions are not applied (see `fixed_value_bits`).
 */
[[nodiscard]] GQE_LWC_HD std::uint64_t fixed_base_bits(partition_header const& h,
                                                       std::byte const* payload,
                                                       unsigned width,
                                                       std::uint64_t row) noexcept
{
  auto const* words = reinterpret_cast<std::uint64_t const*>(payload);
  auto const mask = width >= 8 ? ~std::uint64_t{0} : (std::uint64_t{1} << (8 * width)) - 1;
  switch (h.kind()) {
    case scheme::constant: return h.base & mask;
    case scheme::frame: return (h.base + unpack(words, row, h.bit_width)) & mask;
    case scheme::dict: {
      auto const code   = unpack(reinterpret_cast<std::uint64_t const*>(payload + h.section1),
                               row,
                               h.bit_width);
      return load_bits(payload + code * width, width);
    }
    case scheme::alp: {
      auto const k = static_cast<std::int64_t>(h.base + unpack(words, row, h.bit_width));
      return alp_value_bits(k, h.exponent);
    }
    default: return load_bits(payload + row * width, width);
  }
}

/// Whether row `row` of an ALP partition is an exception; if so, its bits in `bits`.
[[nodiscard]] GQE_LWC_HD bool alp_exception(partition_header const& h,
                                            std::byte const* payload,
                                            std::uint64_t row,
                                            std::uint64_t& bits) noexcept
{
  if (h.kind() != scheme::alp || h.num_exceptions == 0) { return false; }
  auto const* rows   = reinterpret_cast<std::uint32_t const*>(payload + h.section1);
  std::uint32_t low  = 0;
  std::uint32_t high = h.num_exceptions;
  while (low < high) {
    auto const middle = low + (high - low) / 2;
    if (rows[middle] < row) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  if (low < h.num_exceptions && rows[low] == row) {
    bits = reinterpret_cast<std::uint64_t const*>(payload + h.section2)[low];
    return true;
  }
  return false;
}

/// The raw bits of row `row` of a fixed-width partition, ALP exceptions applied.
[[nodiscard]] GQE_LWC_HD std::uint64_t fixed_value_bits(partition_header const& h,
                                                        std::byte const* payload,
                                                        unsigned width,
                                                        std::uint64_t row) noexcept
{
  std::uint64_t bits = 0;
  if (alp_exception(h, payload, row, bits)) { return bits; }
  return fixed_base_bits(h, payload, width, row);
}

/**
 * @brief Row `row` of a string partition: its characters start `first` bytes into the payload and
 * span `length` bytes.
 */
GQE_LWC_HD void string_span(partition_header const& h,
                            std::byte const* payload,
                            std::uint64_t row,
                            std::uint64_t& first,
                            std::uint64_t& length) noexcept
{
  auto const* words = reinterpret_cast<std::uint64_t const*>(payload);
  if (h.kind() == scheme::s_dict) {
    auto const code  = unpack(reinterpret_cast<std::uint64_t const*>(payload + h.section1),
                             row,
                             h.bit_width);
    auto const begin = unpack(words, code, h.aux_bits);
    auto const end   = unpack(words, code + 1, h.aux_bits);
    first            = h.section2 + begin;
    length           = end - begin;
    return;
  }
  auto const begin = unpack(words, row, h.bit_width);
  auto const end   = unpack(words, row + 1, h.bit_width);
  first            = h.section1 + begin;
  length           = end - begin;
}

/// The length of row `row` of a string partition.
[[nodiscard]] GQE_LWC_HD std::uint64_t string_length(partition_header const& h,
                                                     std::byte const* payload,
                                                     std::uint64_t row) noexcept
{
  std::uint64_t first  = 0;
  std::uint64_t length = 0;
  string_span(h, payload, row, first, length);
  return length;
}

// ----- Host encoder -----

/// Encoder settings.
struct encode_options {
  /// A scheme is used only if it saves at least this share of the plain bytes.
  double min_saving = 0.1;
  /// Encoder threads; 0 picks `min(hardware threads, 16)`.
  unsigned threads = 0;
};

/**
 * @brief One encoded column of one row group.
 *
 * `headers[p].payload_offset` is the offset of partition `p` in `payload`. Every section starts at
 * a multiple of 8 bytes of the payload buffer.
 */
struct encoded_column {
  std::vector<partition_header> headers;  ///< One entry per partition, in row order.
  std::vector<std::byte> payload;         ///< All partitions' payloads.
  std::uint64_t rows        = 0;          ///< Rows of the column.
  std::uint64_t plain_bytes = 0;  ///< Plain bytes: values, or 4-byte offsets plus characters.
  std::uint64_t chars_bytes = 0;  ///< Strings: characters of the column.
  std::array<std::uint64_t, num_schemes> scheme_counts{};  ///< Partitions per scheme.
  std::uint64_t verify_fallbacks = 0;  ///< Partitions whose re-decode differed (then plain).
};

/**
 * @brief Encode a fixed-width column of `rows` values of `width` bytes at `data`.
 *
 * @param[in] data The values, `rows * width` bytes, including the slots of null rows.
 * @param[in] rows Rows of the column.
 * @param[in] width Bytes per value: 1, 2, 4 or 8.
 * @param[in] kind How the values compare.
 * @param[in] partition_size Rows per partition (the zone-map partition size), > 0.
 * @param[in] options Encoder settings.
 */
[[nodiscard]] encoded_column encode_fixed(std::byte const* data,
                                          std::uint64_t rows,
                                          unsigned width,
                                          value_kind kind,
                                          std::uint64_t partition_size,
                                          encode_options const& options = {});

/**
 * @brief Encode a string column of `rows` strings.
 *
 * @param[in] chars The characters addressed by `offsets`.
 * @param[in] offsets `rows + 1` ascending offsets into `chars`, 32 or 64 bits wide.
 * @param[in] offsets64 Whether the offsets are 64 bits wide.
 */
[[nodiscard]] encoded_column encode_strings(std::byte const* chars,
                                            void const* offsets,
                                            bool offsets64,
                                            std::uint64_t rows,
                                            std::uint64_t partition_size,
                                            encode_options const& options = {});

// ----- Host reference decoder -----

/**
 * @brief Whether the sections of a fixed-width partition's header lie inside its payload of
 * `payload_size` bytes (checked before every re-decode; a partition that fails is stored plain).
 */
[[nodiscard]] bool fixed_header_valid(partition_header const& h,
                                      std::uint64_t payload_size,
                                      unsigned width) noexcept;

/// As `fixed_header_valid`, for a string partition.
[[nodiscard]] bool string_header_valid(partition_header const& h,
                                       std::uint64_t payload_size) noexcept;

/// Decode a fixed-width partition into `out` (`h.num_rows * width` bytes).
void decode_fixed(partition_header const& h,
                  std::byte const* payload,
                  unsigned width,
                  std::byte* out) noexcept;

/**
 * @brief Decode a string partition: `offsets` gets `h.num_rows + 1` local offsets starting at 0,
 * `chars` the characters.
 */
void decode_strings(partition_header const& h,
                    std::byte const* payload,
                    std::vector<std::int64_t>& offsets,
                    std::vector<std::byte>& chars);

/// The bytes the device copies for a partition before decoding (S_FOR: its offsets only).
[[nodiscard]] GQE_LWC_HD std::uint64_t staged_bytes(partition_header const& h) noexcept
{
  return h.kind() == scheme::s_for ? h.section1 : h.payload_bytes;
}

}  // namespace gqe::storage::lwc
