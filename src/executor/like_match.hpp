/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

// The pattern analysis and the per-string match of the shift-and LIKE (like.cu), shared by the
// kernel and the host test like_match_test.cpp (F40, Prod-DS query_13).
//
// SQL LIKE (DuckDB 1.5.6): the whole string must match; an unescaped '%' matches any sequence,
// an unescaped '_' one character (here: one byte; F40 r3: the UTF-8 path refuses '_');
// the escape character makes the next character literal. A pattern without an unescaped '%'
// matches strings of exactly its length; the empty pattern matches only ''.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#define GQE_LIKE_HOST_DEVICE __host__ __device__
#else
#define GQE_LIKE_HOST_DEVICE
#endif

namespace gqe {
namespace detail {

constexpr char multi_wildcard  = '%';
constexpr char single_wildcard = '_';
// meaning it's asc only with 256 chars
constexpr int charset_bits = 8;
constexpr int num_chars    = 256;

// Encoding type for compile-time dispatch
enum class EncodingTag { ascii, utf8Bytewise };

/**
 * @brief A LIKE pattern split at its unescaped '%': the anchored prefix and suffix and the
 * segments between them, without escape characters; a flag per byte marks an unescaped '_'.
 */
struct like_pattern {
  /// No unescaped '%': the string must be `prefix` exactly (also the empty pattern).
  bool exact = false;
  std::string prefix;
  std::vector<uint8_t> prefix_wildcard_flags;
  std::string suffix;
  std::vector<uint8_t> suffix_wildcard_flags;
  std::vector<std::string> middle_patterns;
  std::vector<std::vector<uint8_t>> middle_wildcard_flags;
  std::size_t max_mid_pattern_len = 0;
  bool has_single_wildcard        = false;
};

/**
 * @brief Splits `pattern` (whose escapes are valid: no unpaired escape character at its end) at
 * its unescaped '%'. `escape_character` 0 is no escape character. Whether the pattern starts or
 * ends with a wildcard is decided while parsing, so an escaped '%' or an escaped escape character
 * before a '%' is read correctly.
 */
inline like_pattern parse_like_pattern(std::string const& pattern, char const escape_character)
{
  like_pattern out;
  std::vector<std::string> segments(1);
  std::vector<std::vector<uint8_t>> flags(1);
  bool leading_wildcard  = false;
  bool trailing_wildcard = false;
  bool any_wildcard      = false;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    char c       = pattern[i];
    bool escaped = false;
    if (escape_character != 0 && c == escape_character && i + 1 < pattern.size()) {
      c       = pattern[++i];
      escaped = true;
    }
    if (!escaped && c == multi_wildcard) {
      any_wildcard = true;
      if (i == 0) { leading_wildcard = true; }
      if (i + 1 == pattern.size()) { trailing_wildcard = true; }
      if (!segments.back().empty()) {
        segments.emplace_back();
        flags.emplace_back();
      }
      continue;
    }
    bool const single = !escaped && c == single_wildcard;
    segments.back().push_back(c);
    flags.back().push_back(single ? 1 : 0);
    out.has_single_wildcard = out.has_single_wildcard || single;
  }
  if (!any_wildcard) {
    out.exact                 = true;
    out.prefix                = segments.front();
    out.prefix_wildcard_flags = flags.front();
    return out;
  }
  if (segments.back().empty()) {
    segments.pop_back();
    flags.pop_back();
  }
  std::size_t first = 0;
  std::size_t last  = segments.size();
  if (!leading_wildcard && first < last) {
    out.prefix                = segments[first];
    out.prefix_wildcard_flags = flags[first];
    ++first;
  }
  if (!trailing_wildcard && first < last) {
    --last;
    out.suffix                = segments[last];
    out.suffix_wildcard_flags = flags[last];
  }
  for (std::size_t i = first; i < last; ++i) {
    out.max_mid_pattern_len = std::max(out.max_mid_pattern_len, segments[i].size());
    out.middle_patterns.push_back(segments[i]);
    out.middle_wildcard_flags.push_back(flags[i]);
  }
  return out;
}

/**
 * @brief F40 r3 (Codex review-f40-r2): the shift-and kernel's dynamic shared memory per block may
 * not exceed the default limit of every CUDA device (48 KiB), so the kernel needs no opt-in.
 */
constexpr std::size_t shift_and_shared_memory_limit = 48 * 1024;

/** @brief The kernel's dynamic shared memory: 256 masks and one length per middle segment. */
constexpr std::size_t shift_and_shared_memory(std::size_t num_middle_patterns,
                                              std::size_t mask_bytes) noexcept
{
  return num_middle_patterns * mask_bytes * num_chars + sizeof(std::size_t) * num_middle_patterns;
}

/** @brief The mask width in bytes for the longest middle segment, 0 above 64 bytes. */
constexpr std::size_t shift_and_mask_bytes(std::size_t max_mid_pattern_len) noexcept
{
  return max_mid_pattern_len <= 8    ? 1
         : max_mid_pattern_len <= 16 ? 2
         : max_mid_pattern_len <= 32 ? 4
         : max_mid_pattern_len <= 64 ? 8
                                     : 0;
}

/**
 * @brief F40 r3 (Codex review-f40-r2): the mask width of the shift-and kernel for `parsed`, or
 * `std::invalid_argument` if the kernel cannot match it. GQE has no other LIKE implementation
 * (cuDF's LIKE answers long multi-segment patterns and an escaped escape before '%' wrongly):
 * an unescaped '_' on the UTF-8 path (one character in DuckDB, the kernel compares bytes), a
 * middle segment longer than 64 bytes, or masks above `shift_and_shared_memory_limit`. gqe-cli
 * refuses the same patterns when planning (folding::check_like).
 */
inline std::size_t check_shift_and(like_pattern const& parsed, EncodingTag encoding)
{
  if (encoding == EncodingTag::utf8Bytewise && parsed.has_single_wildcard) {
    throw std::invalid_argument(
      "GQE does not support '_' in a LIKE pattern: DuckDB matches one UTF-8 character, GQE's "
      "LIKE kernel compares bytes");
  }
  auto const bytes = shift_and_mask_bytes(parsed.max_mid_pattern_len);
  if (bytes == 0) {
    throw std::invalid_argument(
      "GQE does not support a LIKE pattern with a segment between two '%' longer than 64 bytes");
  }
  auto const needed = shift_and_shared_memory(parsed.middle_patterns.size(), bytes);
  if (needed > shift_and_shared_memory_limit) {
    throw std::invalid_argument("GQE does not support a LIKE pattern whose " +
                                std::to_string(parsed.middle_patterns.size()) +
                                " segments between '%' need " + std::to_string(needed) +
                                " bytes of shared memory (at most 49152)");
  }
  return bytes;
}

/**
 * @brief Generate shift-and mask tables for all middle patterns
 * @tparam MASK_TYPE The type of the mask
 * @tparam encoding The encoding type for compile-time dispatch
 * @param middle_patterns The middle patterns to generate masks for
 * @param middle_wildcard_flags The wildcard flags for each pattern (only used for ASCII encoding)
 * @return A vector containing all mask tables concatenated (num_chars * num_patterns elements)
 */
template <typename MASK_TYPE, EncodingTag encoding>
std::vector<MASK_TYPE> generate_shift_and_mask_tables(
  std::vector<std::string> const& middle_patterns,
  std::vector<std::vector<uint8_t>> const& middle_wildcard_flags)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");

  std::size_t num_middle_patterns = middle_patterns.size();
  if (num_middle_patterns == 0) { return {}; }

  // Allocate mask table: num_chars entries per pattern
  std::vector<MASK_TYPE> mask_tables(num_chars * num_middle_patterns, 0);

  for (std::size_t i = 0; i < num_middle_patterns; i++) {
    std::string const& pattern = middle_patterns[i];
    MASK_TYPE* out_mask        = mask_tables.data() + num_chars * i;

    if constexpr (encoding == EncodingTag::utf8Bytewise) {
      // UTF-8 bytewise: simple byte-by-byte matching (no wildcard support)
      for (std::size_t pattern_idx = 0; pattern_idx < pattern.length(); pattern_idx++) {
        char c               = pattern[pattern_idx];
        out_mask[(uint8_t)c] = out_mask[(uint8_t)c] | (static_cast<MASK_TYPE>(1) << pattern_idx);
      }
    } else {
      // ASCII: support single-character wildcards
      std::vector<uint8_t> const& wildcard_flags = middle_wildcard_flags[i];
      for (std::size_t pattern_idx = 0; pattern_idx < pattern.length(); pattern_idx++) {
        char c = pattern[pattern_idx];
        // Use pre-computed wildcard flags from parse_like_pattern
        if (wildcard_flags[pattern_idx]) {
          // This position is an unescaped single wildcard
          for (std::size_t j = 0; j < num_chars; j++) {
            out_mask[j] = out_mask[j] | (static_cast<MASK_TYPE>(1) << pattern_idx);
          }
        } else {
          // This is a regular character (or escaped underscore)
          out_mask[(uint8_t)c] = out_mask[(uint8_t)c] | (static_cast<MASK_TYPE>(1) << pattern_idx);
        }
      }
    }
  }

  return mask_tables;
}

/**
 * @brief Whether the `pattern_len` bytes at `string_ptr` match `pattern` (a flag marks a byte
 * that matches any byte).
 */
GQE_LIKE_HOST_DEVICE inline bool check_exact_pattern_match(char const* string_ptr,
                                                           char const* pattern,
                                                           bool const* wildcard_flags,
                                                           std::size_t pattern_len)
{
  for (std::size_t i = 0; i < pattern_len; i++) {
    // When wildcard_flags[i] is false, this position is a regular character
    if (!wildcard_flags[i] && string_ptr[i] != pattern[i]) { return false; }
  }
  return true;
}

/**
 * @brief Whether the middle patterns occur in order, without overlapping, in the `string_len`
 * bytes at `string_ptr` (shift-and; the leftmost occurrence of each is the best choice, since the
 * patterns have fixed lengths).
 * @param pattern_masks `num_chars` masks per pattern: bit j of the mask of byte c is set if c
 * matches position j of the pattern
 * @param total_pattern_len The sum of the pattern lengths
 */
template <typename MASK_TYPE>
GQE_LIKE_HOST_DEVICE bool check_multi_pattern_match_bytewise(char const* string_ptr,
                                                             std::size_t string_len,
                                                             MASK_TYPE const* pattern_masks,
                                                             std::size_t const* pattern_lengths,
                                                             std::size_t num_middle_patterns,
                                                             std::size_t total_pattern_len)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");
  if (num_middle_patterns == 0) { return true; }
  if (string_len < total_pattern_len) { return false; }
  MASK_TYPE state       = 0;
  MASK_TYPE const* mask = pattern_masks;
  std::size_t pattern_num = 0;  // 0-indexed counter of pattern number
  std::size_t pattern_len = pattern_lengths[0];
  MASK_TYPE final_state   = static_cast<MASK_TYPE>(1) << (pattern_len - 1);
  // The last position at which the current pattern can start (the remaining patterns must fit
  // after it): past it without a partial match, the string cannot match.
  std::size_t farthest_start = string_len - total_pattern_len;
  for (std::size_t i = 0; i < string_len; i++) {
    auto const c = static_cast<unsigned char>(string_ptr[i]);
    state        = static_cast<MASK_TYPE>((state << 1) + static_cast<MASK_TYPE>(1)) & mask[c];
    if ((state & final_state) != 0) {
      farthest_start += pattern_len;
      pattern_num++;
      if (pattern_num == num_middle_patterns) { return true; }
      state       = 0;
      pattern_len = pattern_lengths[pattern_num];
      final_state = static_cast<MASK_TYPE>(1) << (pattern_len - 1);  // reset for next word
      mask += num_chars;                                             // each mask is 256 elements
    }
    // Exit early if not possible to complete pattern in remaining characters
    if (i >= farthest_start && state == 0) { return false; }
  }
  return false;
}

/**
 * @brief Whether the `string_len` bytes at `string_ptr` match a pattern analysed by
 * [`parse_like_pattern`]: exactly the prefix (`exact`), or the prefix at the start and the
 * suffix at the end without overlapping, and the middle patterns in order between them. A string
 * shorter than the prefix and the suffix does not match (Prod-DS query_13: '0-500' LIKE
 * '>10000%').
 */
template <typename MASK_TYPE>
GQE_LIKE_HOST_DEVICE bool like_match(char const* string_ptr,
                                     std::size_t string_len,
                                     bool exact,
                                     char const* prefix,
                                     bool const* prefix_wildcard_flags,
                                     std::size_t prefix_len,
                                     char const* suffix,
                                     bool const* suffix_wildcard_flags,
                                     std::size_t suffix_len,
                                     MASK_TYPE const* middle_masks,
                                     std::size_t const* middle_lengths,
                                     std::size_t num_middle_patterns,
                                     std::size_t total_pattern_len)
{
  if (exact) {
    return string_len == prefix_len &&
           check_exact_pattern_match(string_ptr, prefix, prefix_wildcard_flags, prefix_len);
  }
  if (string_len < prefix_len + suffix_len) { return false; }
  if (prefix_len > 0 &&
      !check_exact_pattern_match(string_ptr, prefix, prefix_wildcard_flags, prefix_len)) {
    return false;
  }
  if (suffix_len > 0 && !check_exact_pattern_match(string_ptr + string_len - suffix_len,
                                                   suffix,
                                                   suffix_wildcard_flags,
                                                   suffix_len)) {
    return false;
  }
  return check_multi_pattern_match_bytewise(string_ptr + prefix_len,
                                            string_len - prefix_len - suffix_len,
                                            middle_masks,
                                            middle_lengths,
                                            num_middle_patterns,
                                            total_pattern_len);
}

}  // namespace detail
}  // namespace gqe
