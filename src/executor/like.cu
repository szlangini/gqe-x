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

#include <gqe/executor/like.hpp>

#include "like_match.hpp"

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <cuco/extent.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_map.cuh>
#include <cuco/storage.cuh>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/contains.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include <cooperative_groups.h>

#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace gqe {

namespace detail {

// uint32_t has 4 bytes (shift 2), for each char, we need to shift 8,
// but for each uint32_t, we need to shift 6
constexpr int shift_with_uint32 = 6;

using size_t = std::size_t;

/**
 * @brief Kernel function for the like pattern matching
 * @tparam MASK_TYPE The type of the mask
 * @param d_strings The column of strings to evaluate
 * @param d_prefix The prefix of the pattern
 * @param d_suffix The suffix of the pattern
 * @param prefix_wildcard_flags The wildcard flags for the prefix
 * @param suffix_wildcard_flags The wildcard flags for the suffix
 * @param middle_masks The masks for the middle patterns
 * @param middle_lengths The lengths of the middle patterns
 * @param num_middle_patterns The number of middle patterns
 * @param total_pattern_len The total length of the pattern
 * @param exact Whether the pattern has no unescaped '%' (the string must be the prefix)
 * @param results The results of the pattern matching
 */
template <typename MASK_TYPE>
__global__ void like_fn_shift_and_kernel(cudf::column_device_view d_strings,
                                         bool exact,
                                         cudf::string_view const d_prefix,
                                         cudf::string_view const d_suffix,
                                         bool const* prefix_wildcard_flags,
                                         bool const* suffix_wildcard_flags,
                                         MASK_TYPE const* middle_masks,
                                         size_t const* middle_lengths,
                                         size_t num_middle_patterns,
                                         size_t total_pattern_len,
                                         bool* results)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");
  extern __shared__ unsigned char smem[];

  MASK_TYPE* s_middle_masks = (MASK_TYPE*)smem;
  size_t mask_table_size    = (num_middle_patterns << charset_bits) * sizeof(MASK_TYPE);
  size_t* s_middle_lengths  = (size_t*)(smem + mask_table_size);

  const int tid  = threadIdx.x + blockIdx.x * blockDim.x;
  bool is_active = tid < d_strings.size() && !d_strings.is_null(tid);

  bool result = is_active;

  const char* string_ptr = nullptr;
  size_t string_len      = 0;
  if (is_active) {
    auto const d_str = d_strings.element<cudf::string_view>(tid);
    string_ptr       = d_str.data();
    // Use size_bytes() for ASCII charset, it's much faster than length()
    // since cudf::string_view is UTF-8 compatible
    string_len = d_str.size_bytes();
  }

  size_t const prefix_len = d_prefix.size_bytes();
  size_t const suffix_len = d_suffix.size_bytes();

  // Read the masks of the middle patterns into shared memory (every thread of the block takes
  // part before the barrier)
  if (num_middle_patterns > 0) {
    uint32_t int32_num_per_mask = sizeof(MASK_TYPE) << shift_with_uint32;
    uint32_t total_int32_read   = int32_num_per_mask * num_middle_patterns;
    for (int i = threadIdx.x; i < total_int32_read; i += blockDim.x) {
      reinterpret_cast<uint32_t*>(s_middle_masks)[i] =
        reinterpret_cast<uint32_t const*>(middle_masks)[i];
    }
    for (int i = threadIdx.x; i < num_middle_patterns; i += blockDim.x) {
      s_middle_lengths[i] = middle_lengths[i];
    }
    __syncthreads();
  }

  // F40: the prefix and the suffix must fit (Prod-DS query_13: '0-500' LIKE '>10000%' is false);
  // without an unescaped '%' the string must be the prefix exactly.
  if (result) {
    result = like_match(string_ptr,
                        string_len,
                        exact,
                        d_prefix.data(),
                        prefix_wildcard_flags,
                        prefix_len,
                        d_suffix.data(),
                        suffix_wildcard_flags,
                        suffix_len,
                        s_middle_masks,
                        s_middle_lengths,
                        num_middle_patterns,
                        total_pattern_len);
  }

  // Update bitmap when active and the string is not null
  if (is_active) { results[tid] = result; }
}

/** @brief The dynamic shared memory of the shift-and kernel: the masks and lengths of the middle
 * segments. */
size_t shift_and_shared_memory(size_t num_middle_patterns, size_t mask_bytes)
{
  return num_middle_patterns * mask_bytes * num_chars + sizeof(size_t) * num_middle_patterns;
}

/**
 * @brief Run the string matching kernel
 * @tparam MASK_TYPE The type of the mask
 * @tparam encoding The encoding type
 * @param input The input column
 * @param exact Whether the pattern has no unescaped '%' (the string must be the prefix)
 * @param middle_patterns The middle patterns
 * @param middle_wildcard_flags The wildcard flags for the middle patterns
 * @param prefix The prefix of the pattern
 * @param suffix The suffix of the pattern
 * @param prefix_wildcard_flags The wildcard flags for the prefix
 * @param suffix_wildcard_flags The wildcard flags for the suffix
 * @param results The results of the pattern matching
 * @param stream The CUDA stream
 * @param mr The device memory resource
 */
template <typename MASK_TYPE, EncodingTag encoding = EncodingTag::ascii>
void run_string_match(cudf::strings_column_view const& input,
                      bool exact,
                      std::vector<std::string> const& middle_patterns,
                      std::vector<std::vector<uint8_t>> const& middle_wildcard_flags,
                      std::string const& prefix,
                      std::string const& suffix,
                      std::vector<uint8_t> const& prefix_wildcard_flags,
                      std::vector<uint8_t> const& suffix_wildcard_flags,
                      cudf::mutable_column_view results,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");
  std::unique_ptr<std::vector<MASK_TYPE>> middle_masks = nullptr;

  size_t num_middle_patterns = middle_patterns.size();
  bool has_prefix            = prefix.length() > 0;
  bool has_suffix            = suffix.length() > 0;
  bool has_middles           = num_middle_patterns > 0;

  if (has_middles) {
    assert(middle_wildcard_flags.size() == num_middle_patterns);
    // Generate mask tables for all middle patterns
    // here num_chars=256 means the character size is 256, only applicable for ASCII-like character
    // set not applicable for Unicode charset
    auto mask_tables =
      generate_shift_and_mask_tables<MASK_TYPE, encoding>(middle_patterns, middle_wildcard_flags);
    middle_masks = std::make_unique<std::vector<MASK_TYPE>>(std::move(mask_tables));
  }

  // Allocate device buffers for prefix, suffix, and wildcard flags
  std::unique_ptr<rmm::device_buffer> d_prefix_buf                = nullptr;
  std::unique_ptr<rmm::device_buffer> d_suffix_buf                = nullptr;
  std::unique_ptr<rmm::device_buffer> d_prefix_wildcard_flags_buf = nullptr;
  std::unique_ptr<rmm::device_buffer> d_suffix_wildcard_flags_buf = nullptr;
  // Pointers to device memory for prefix, suffix, and wildcard flags
  char* d_prefix                = nullptr;
  char* d_suffix                = nullptr;
  bool* d_prefix_wildcard_flags = nullptr;
  bool* d_suffix_wildcard_flags = nullptr;
  if (has_prefix) {
    d_prefix_buf = std::make_unique<rmm::device_buffer>(prefix.length(), stream, mr);
    d_prefix     = reinterpret_cast<char*>(d_prefix_buf->data());
    GQE_CUDA_TRY(cudaMemcpy(d_prefix, prefix.data(), prefix.length(), cudaMemcpyDefault));
    d_prefix_wildcard_flags_buf =
      std::make_unique<rmm::device_buffer>(prefix.length() * sizeof(bool), stream, mr);
    d_prefix_wildcard_flags = reinterpret_cast<bool*>(d_prefix_wildcard_flags_buf->data());
    GQE_CUDA_TRY(cudaMemcpy(d_prefix_wildcard_flags,
                            prefix_wildcard_flags.data(),
                            prefix.length() * sizeof(bool),
                            cudaMemcpyDefault));
  }
  if (has_suffix) {
    d_suffix_buf = std::make_unique<rmm::device_buffer>(suffix.length(), stream, mr);
    d_suffix     = reinterpret_cast<char*>(d_suffix_buf->data());
    GQE_CUDA_TRY(cudaMemcpy(d_suffix, suffix.data(), suffix.length(), cudaMemcpyDefault));
    d_suffix_wildcard_flags_buf =
      std::make_unique<rmm::device_buffer>(suffix.length() * sizeof(bool), stream, mr);
    d_suffix_wildcard_flags = reinterpret_cast<bool*>(d_suffix_wildcard_flags_buf->data());
    GQE_CUDA_TRY(cudaMemcpy(d_suffix_wildcard_flags,
                            suffix_wildcard_flags.data(),
                            suffix.length() * sizeof(bool),
                            cudaMemcpyDefault));
  }

  // get the length for each middle pattern and put them in middle_lengths
  std::unique_ptr<std::vector<size_t>> middle_lengths = nullptr;
  if (has_middles) {
    middle_lengths = std::make_unique<std::vector<size_t>>(num_middle_patterns, 0);
  }
  size_t total_pattern_len = 0;
  for (size_t i = 0; i < num_middle_patterns; i++) {
    size_t len           = middle_patterns[i].length();
    (*middle_lengths)[i] = len;
    total_pattern_len += len;
  }

  // Execute the string matching kernel
  auto const d_strings = cudf::column_device_view::create(input.parent(), stream);

  std::unique_ptr<rmm::device_uvector<MASK_TYPE>> d_middle_masks = nullptr;
  std::unique_ptr<rmm::device_uvector<size_t>> d_middle_lengths  = nullptr;
  if (has_middles) {
    d_middle_masks =
      std::make_unique<rmm::device_uvector<MASK_TYPE>>(num_chars * num_middle_patterns, stream, mr);
    GQE_CUDA_TRY(cudaMemcpy(d_middle_masks->data(),
                            middle_masks->data(),
                            middle_masks->size() * sizeof(MASK_TYPE),
                            cudaMemcpyDefault));

    d_middle_lengths =
      std::make_unique<rmm::device_uvector<size_t>>(num_middle_patterns, stream, mr);
    GQE_CUDA_TRY(cudaMemcpy(d_middle_lengths->data(),
                            middle_lengths->data(),
                            middle_lengths->size() * sizeof(size_t),
                            cudaMemcpyDefault));
  }

  size_t block_size = 256;
  size_t grid_size  = gqe::utility::divide_round_up(d_strings->size(), block_size);
  size_t smem_size  = shift_and_shared_memory(num_middle_patterns, sizeof(MASK_TYPE));
  // F40 r2 (Codex review-f40-r1): like_impl chose this kernel only if `smem_size` fits the
  // device's opt-in limit per block; above the default limit the kernel opts in.
  int device = 0;
  GQE_CUDA_TRY(cudaGetDevice(&device));
  int default_limit = 0;
  GQE_CUDA_TRY(
    cudaDeviceGetAttribute(&default_limit, cudaDevAttrMaxSharedMemoryPerBlock, device));
  if (smem_size > static_cast<size_t>(default_limit)) {
    GQE_CUDA_TRY(cudaFuncSetAttribute(like_fn_shift_and_kernel<MASK_TYPE>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(smem_size)));
  }
  // performs the like pattern matching on a single string per thread
  like_fn_shift_and_kernel<<<grid_size, block_size, smem_size, stream.get()>>>(
    *d_strings,
    exact,
    d_prefix != nullptr ? cudf::string_view{d_prefix, (cudf::size_type)prefix.length()}
                        : cudf::string_view{},
    d_suffix != nullptr ? cudf::string_view{d_suffix, (cudf::size_type)suffix.length()}
                        : cudf::string_view{},
    d_prefix_wildcard_flags,
    d_suffix_wildcard_flags,
    d_middle_masks != nullptr ? d_middle_masks->data() : nullptr,
    d_middle_lengths != nullptr ? d_middle_lengths->data() : nullptr,
    num_middle_patterns,
    total_pattern_len,
    results.data<bool>());
  CUDF_CHECK_CUDA(stream.get());
}

/**
 * @brief Check if the pattern ends with a valid escape sequence
 *
 * If the pattern ends with an escape character, we need to check if it's escaped itself.
 * Odd number of consecutive escape chars at the end = invalid (unescaped escape at end)
 * Even number of consecutive escape chars at the end = valid (all paired up)
 *
 * @param pattern The LIKE pattern string
 * @param escape_char The escape character
 * @return true if the pattern is valid, false if it ends with an unescaped escape character
 */
bool is_valid_pattern_escape(std::string const& pattern, char const escape_char)
{
  if (escape_char == 0 || pattern.empty()) { return true; }

  if (pattern.back() != escape_char) { return true; }

  // Count consecutive escape characters from the end
  size_t escape_count = 0;
  size_t pos          = pattern.length();
  while (pos > 0 && pattern[pos - 1] == escape_char) {
    escape_count++;
    pos--;
  }

  // Odd number = invalid (last escape is unescaped), even number = valid (all paired)
  return (escape_count % 2 == 0);
}

/**
 * @brief F40 r2: the mask width in bytes of the shift-and kernel for `parsed`, or 0 for cuDF's
 * LIKE: a '_' in the UTF-8 variant, a middle segment longer than 64 bytes, or masks above the
 * opt-in shared memory per block of the current device (Codex review-f40-r1: 24 segments of
 * 64-bit masks need 49,344 bytes).
 */
std::size_t shift_and_mask_bytes(like_pattern const& parsed, EncodingTag encoding) noexcept
{
  if (encoding == EncodingTag::utf8Bytewise && parsed.has_single_wildcard) { return 0; }
  std::size_t const bytes = parsed.max_mid_pattern_len <= 8    ? 1
                            : parsed.max_mid_pattern_len <= 16 ? 2
                            : parsed.max_mid_pattern_len <= 32 ? 4
                            : parsed.max_mid_pattern_len <= 64 ? 8
                                                               : 0;
  if (bytes == 0) { return 0; }
  int device = 0;
  int limit  = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
        cudaSuccess) {
    return 0;
  }
  return shift_and_shared_memory(parsed.middle_patterns.size(), bytes) <=
             static_cast<std::size_t>(limit)
           ? bytes
           : 0;
}

}  // end of namespace detail

// Internal implementation that handles both ASCII and UTF-8 bytewise matching
template <detail::EncodingTag encoding>
std::unique_ptr<cudf::column> like_impl(cudf::strings_column_view const& input,
                                        std::string const& pattern,
                                        cudf::string_scalar const& escape_character,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  // sanity check just like cudf::strings::like
  CUDF_EXPECTS(escape_character.is_valid(stream),
               "Parameter escape_character must be valid",
               std::invalid_argument);

  auto const d_escape = escape_character.value(stream);
  CUDF_EXPECTS(d_escape.size_bytes() <= 1,
               "Parameter escape_character must be a single character",
               std::invalid_argument);

  auto const h_escape = escape_character.to_string(stream);
  // F40 r2 (Codex review-f40-r1): escapes whose DuckDB semantics GQE does not emulate fail loudly
  // (an unwritten result was returned for a pattern ending in an unescaped escape).
  check_like_escape(pattern, h_escape);
  char const esc_char = h_escape.empty() ? 0 : h_escape.data()[0];

  // F40: split the pattern at its unescaped '%'; whether it starts or ends with a wildcard and
  // whether it has one at all come from the parse (an escaped '%' or escape is a character).
  auto const parsed = gqe::detail::parse_like_pattern(pattern, esc_char);

  // F40 r2: the implementation is chosen before any allocation. cuDF's character-aware LIKE for
  // a '_' in the UTF-8 variant ('_' is one character, not one byte), for a middle segment longer
  // than 64 bytes and for masks above the device's shared memory per block.
  auto const mask_bytes = gqe::detail::shift_and_mask_bytes(parsed, encoding);
  if (mask_bytes == 0) {
    return cudf::strings::like(
      input, std::string_view{pattern}, std::string_view{h_escape}, stream, mr);
  }

  auto results = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8},
                                           input.size(),
                                           cudf::copy_bitmask(input.parent(), stream, mr),
                                           input.null_count(),
                                           stream,
                                           mr);
  if (input.is_empty()) { return results; }

  auto const run = [&](auto mask_tag) {
    using mask_type = decltype(mask_tag);
    gqe::detail::run_string_match<mask_type, encoding>(input,
                                                       parsed.exact,
                                                       parsed.middle_patterns,
                                                       parsed.middle_wildcard_flags,
                                                       parsed.prefix,
                                                       parsed.suffix,
                                                       parsed.prefix_wildcard_flags,
                                                       parsed.suffix_wildcard_flags,
                                                       results->mutable_view(),
                                                       stream,
                                                       mr);
  };
  switch (mask_bytes) {
    case 1: run(uint8_t{}); break;
    case 2: run(uint16_t{}); break;
    case 4: run(uint32_t{}); break;
    default: run(uint64_t{}); break;
  }

  results->set_null_count(input.null_count());
  return results;
}

void check_like_escape(std::string const& pattern, std::string_view escape_character)
{
  if (escape_character.empty()) { return; }
  if (escape_character.size() != 1) {
    throw std::invalid_argument("GQE supports a LIKE escape of one byte only");
  }
  char const escape = escape_character[0];
  if (escape == '%' || escape == '_') {
    throw std::invalid_argument(std::string{"GQE does not support LIKE with ESCAPE '"} + escape +
                                "': DuckDB's matching does not follow the escape rule");
  }
  if (!detail::is_valid_pattern_escape(pattern, escape)) {
    throw std::invalid_argument(
      "GQE does not support a LIKE pattern that ends with an unescaped escape character (DuckDB "
      "fails only for strings that reach it)");
  }
}

bool like_utf8_bytewise_uses_shift_and(std::string const& pattern,
                                       std::string_view escape_character) noexcept
{
  try {
    check_like_escape(pattern, escape_character);
    auto const parsed =
      detail::parse_like_pattern(pattern, escape_character.empty() ? 0 : escape_character[0]);
    return detail::shift_and_mask_bytes(parsed, detail::EncodingTag::utf8Bytewise) != 0;
  } catch (...) {
    return false;
  }
}

std::unique_ptr<cudf::column> like_utf8_bytewise(cudf::strings_column_view const& input,
                                                 std::string const& pattern,
                                                 cudf::string_scalar const& escape_character,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  return like_impl<detail::EncodingTag::utf8Bytewise>(input, pattern, escape_character, stream, mr);
}

std::unique_ptr<cudf::column> like(cudf::strings_column_view const& input,
                                   std::string const& pattern,
                                   cudf::string_scalar const& escape_character,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  return like_impl<detail::EncodingTag::ascii>(input, pattern, escape_character, stream, mr);
}

// UTF-8 static_map implementation
namespace detail {
// Cooperative group size
auto constexpr cg_size    = 1;
using Key                 = cudf::char_utf8;
using probing_scheme_type = cuco::linear_probing<cg_size, cuco::default_hash_function<Key>>;

/**
 * @brief Structure to hold a pattern string and its wildcard flags together
 */
struct pattern_info {
  std::string pattern;
  std::vector<uint8_t> wildcard_flags;
};

/**
 * @brief Preprocess the LIKE pattern for UTF-8 bytewise matching
 *
 * @param pattern The pattern string
 * @param escape_character The escape character
 * @return A pair containing the extracted middle patterns and the maximum middle pattern length
 */
std::pair<std::vector<pattern_info>, size_t> preprocess_like_utf8(std::string const& pattern,
                                                                  char const escape_character)
{
  // we still use std::string to hold utf-8 since it can represent it properly
  // for holding the temporary string that's processed in the middle
  std::vector<pattern_info> patterns;
  size_t max_mid_pattern_len = 0;

  pattern_info tmp_pattern_info;
  std::string& tmp_string                  = tmp_pattern_info.pattern;
  std::vector<uint8_t>& tmp_wildcard_flags = tmp_pattern_info.wildcard_flags;

  bool escaped             = false;
  size_t curr              = 0;
  size_t const pattern_len = pattern.length();
  auto const pattern_str   = pattern.data();
  cudf::char_utf8 curr_char;
  size_t tmp_len = 0;  // count the number of utf-8 chars
  while (curr < pattern_len) {
    auto char_width = cudf::strings::detail::to_char_utf8(pattern_str + curr, curr_char);
    escaped         = (curr_char == static_cast<cudf::char_utf8>(escape_character));
    curr += char_width;
    // update curr_char by getting the next char and ignoring the escaped char
    if (escaped && curr < pattern_len) {
      char_width = cudf::strings::detail::to_char_utf8(pattern_str + curr, curr_char);
      curr += char_width;
    }

    if (escaped || curr_char != static_cast<cudf::char_utf8>(multi_wildcard)) {
      // push back the pattern_char into tmp_string when
      // 1) its previous char is escaped char
      // or 2) its previous char isn't escaped char and it's not multi_wildcard
      char tmp_buffer[sizeof(cudf::char_utf8)];
      size_t tmp_size = cudf::strings::detail::from_char_utf8(curr_char, tmp_buffer);
      tmp_string.append(tmp_buffer, tmp_size);
      // Remember if this position is an unescaped single wildcard
      tmp_wildcard_flags.push_back(!escaped && curr_char == single_wildcard);
      tmp_len += 1;
      if (curr == pattern_len) {
        patterns.push_back(std::move(tmp_pattern_info));
        // Update max values
        max_mid_pattern_len = max(max_mid_pattern_len, tmp_len);
      }
    } else if (tmp_string.length() > 0) {
      // If this is a multi_wildcard
      patterns.push_back(std::move(tmp_pattern_info));
      // Update max values
      max_mid_pattern_len = max(max_mid_pattern_len, tmp_len);
      // reset for the next middle pattern
      tmp_pattern_info = pattern_info{};
      tmp_len          = 0;
    }
  }
  return {std::move(patterns), max_mid_pattern_len};
}

/**
 * @brief Generate shift-and-mask table for UTF-8 pattern
 *
 * This function:
 * 1. Iterates through the pattern string to extract UTF-8 characters
 * 2. Builds a mask table mapping each UTF-8 character to its bit positions in the pattern
 * 3. Calculates and returns the pattern length in terms of UTF-8 characters (not bytes)
 *
 * @param pattern_info The pattern info containing pattern string and wildcard flags
 * @param mask_map // Map to accumulate masks for duplicate UTF-8 characters
 * @param wildcard_mask Output parameter for the wildcard bit mask
 * @param stream CUDA stream for device operations
 * @return The pattern length in UTF-8 characters
 */
template <typename MASK_TYPE>
size_t generate_shift_and_mask_table_utf8(std::unordered_map<Key, MASK_TYPE>& mask_map,
                                          pattern_info const& pattern_info,
                                          MASK_TYPE& wildcard_mask,
                                          cuda::stream_ref stream)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");

  // Iterate over UTF-8 characters in pattern
  // wildcard_flags tells us which positions are unescaped single wildcards
  std::string const& pattern                 = pattern_info.pattern;
  std::vector<uint8_t> const& wildcard_flags = pattern_info.wildcard_flags;

  size_t pattern_idx = 0;
  wildcard_mask      = 0;
  size_t curr        = 0;
  while (curr < pattern.length()) {
    cudf::char_utf8 c;
    auto char_width = cudf::strings::detail::to_char_utf8(pattern.data() + curr, c);
    curr += char_width;
    // Use pre-computed wildcard flags from preprocess_like_utf8
    if (wildcard_flags[pattern_idx]) {
      // This position is an unescaped single wildcard - set bit in wildcard_mask
      wildcard_mask |= (static_cast<MASK_TYPE>(1) << pattern_idx);
    } else {
      // This is a regular character - add to character mask table
      mask_map[c] |= (static_cast<MASK_TYPE>(1) << pattern_idx);
    }
    pattern_idx += 1;
  }

  return pattern_idx;
}

template <typename MAP_REF, typename MASK_TYPE>
__device__ bool check_multi_pattern_match_utf8(cudf::string_view const& str,
                                               MAP_REF const* middle_masks,
                                               MASK_TYPE const* wildcard_masks,
                                               size_t const* pattern_lengths,
                                               size_t num_middle_patterns)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");
  MASK_TYPE state       = 0;
  size_t pattern_num    = 0;  // 0-indexed counter of pattern number
  size_t pattern_len    = pattern_lengths[0];
  MASK_TYPE final_state = static_cast<MASK_TYPE>(1) << (pattern_len - 1);

  // Iterate bytewise through the string (improves performance 10%-20%)
  // Avoid calling str.length() as it's expensive for UTF-8 (requires scanning entire string)
  auto target_itr    = str.data();
  auto const end_ptr = str.data() + str.size_bytes();

  while (target_itr < end_ptr) {
    state = (state << 1) + static_cast<MASK_TYPE>(1);

    // Extract UTF-8 character
    cudf::char_utf8 target_char;
    auto char_width = cudf::strings::detail::to_char_utf8(target_itr, target_char);

    // Look up mask for this character in global memory (L2 cached)
    auto const map_it = middle_masks[pattern_num].find(target_char);
    MASK_TYPE mask    = (map_it != middle_masks[pattern_num].end() ? map_it->second : 0);
    state             = state & (mask | wildcard_masks[pattern_num]);

    // Matched pattern so switching state and masks to next pattern
    if ((state & final_state) != 0) {
      pattern_num++;
      if (pattern_num == num_middle_patterns) { return true; }
      // Switch to probing next pattern
      state       = 0;
      pattern_len = pattern_lengths[pattern_num];
      final_state = static_cast<MASK_TYPE>(1) << (pattern_len - 1);  // reset for next word
    }

    // Advance to next UTF-8 character
    target_itr += char_width;
  }

  return false;
}

template <typename MASK_TYPE, typename MapRefFind>
__global__ void like_fn_shift_and_utf8_kernel(cudf::column_device_view d_strings,
                                              MapRefFind const* d_map_refs,
                                              MASK_TYPE const* wildcard_masks,
                                              size_t const* middle_lengths,
                                              size_t num_middle_patterns,
                                              bool* results)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");

  // Each thread processes its string - maps are accessed from global memory (L2 cached)
  const int tid  = threadIdx.x + blockIdx.x * blockDim.x;
  bool is_active = tid < d_strings.size() && !d_strings.is_null(tid);
  if (!is_active) { return; }  // early return

  bool result = true;

  auto const d_str = d_strings.element<cudf::string_view>(tid);

  // Check for middle patterns using maps in global memory
  if (num_middle_patterns > 0) {
    result = check_multi_pattern_match_utf8(
      d_str, d_map_refs, wildcard_masks, middle_lengths, num_middle_patterns);
  }

  // Update bitmap
  results[tid] = result;
}

template <typename MASK_TYPE>
void run_string_match_utf8(cudf::strings_column_view const& input,
                           std::vector<pattern_info> const& patterns,
                           cudf::mutable_column_view results,
                           cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr)
{
  static_assert(std::is_integral<MASK_TYPE>::value, "MASK_TYPE must be an integral type");
  size_t num_middle_patterns = patterns.size();

  // Allocate device vectors for wildcard masks and middle lengths
  rmm::device_uvector<MASK_TYPE> d_wildcard_masks(num_middle_patterns, stream, mr);
  rmm::device_uvector<size_t> d_middle_lengths(num_middle_patterns, stream, mr);

  // For each pattern, store keys and values for direct insertion into cuco::static_map
  std::vector<rmm::device_uvector<Key>> d_pattern_keys;
  d_pattern_keys.reserve(num_middle_patterns);
  std::vector<rmm::device_uvector<MASK_TYPE>> d_pattern_values;
  d_pattern_values.reserve(num_middle_patterns);

  // Keep each async copy's host source alive and unchanged until stream.sync()
  // below. Loop-local host source could be destroyed or overwritten before the
  // queued copies consume them.
  std::vector<MASK_TYPE> wildcard_masks(num_middle_patterns, 0);
  std::vector<size_t> pattern_lens(num_middle_patterns);
  std::vector<std::unordered_map<Key, MASK_TYPE>> middle_masks_maps(
    num_middle_patterns);  // defined outside loop so host vectors stay in scope during copy
  for (size_t i = 0; i < num_middle_patterns; i++) {
    auto& mask_map      = middle_masks_maps[i];
    auto& wildcard_mask = wildcard_masks[i];
    pattern_lens[i] =
      generate_shift_and_mask_table_utf8(mask_map, patterns[i], wildcard_mask, stream);

    // Convert mask_map to keys/values vectors for direct insertion
    d_pattern_keys.emplace_back(mask_map.size(), stream);
    d_pattern_values.emplace_back(mask_map.size(), stream);
    cudf::size_type idx = 0;
    for (const auto& [key, value] : mask_map) {
      d_pattern_keys.back().set_element_async(idx, key, stream);
      d_pattern_values.back().set_element_async(idx, value, stream);
      idx += 1;
    }

    // Write directly to device memory
    d_wildcard_masks.set_element_async(i, wildcard_mask, stream);
    d_middle_lengths.set_element_async(i, pattern_lens[i], stream);
  }

  // Set map capacity based on MASK_TYPE bit width (32 for uint32_t, 64 for uint64_t)
  // 8 stands for 8bit per byte, and we use 0.5 load factor for hash table
  constexpr double load_factor  = 0.5;
  constexpr size_t map_capacity = static_cast<size_t>(sizeof(MASK_TYPE) * 8 / load_factor);
  using extent_type             = cuco::extent<uint64_t, map_capacity>;

  using map_type                           = cuco::static_map<Key,
                                                              MASK_TYPE,
                                                              extent_type,
                                                              cuda::thread_scope_device,
                                                              cuda::std::equal_to<Key>,
                                                              probing_scheme_type,
                                                              rmm::mr::polymorphic_allocator<cuco::pair<Key, MASK_TYPE>>>;
  Key constexpr empty_key_sentinel         = cuda::std::numeric_limits<Key>::max();
  MASK_TYPE constexpr empty_value_sentinel = 0;
  std::vector<std::unique_ptr<map_type>> d_middle_masks_maps(num_middle_patterns);

  // Initialize each map and use bulk insert API
  using map_ref_find_type = typename map_type::template ref_type<cuco::op::find_tag>;
  rmm::device_uvector<map_ref_find_type> d_map_refs(num_middle_patterns, stream, mr);

  rmm::mr::polymorphic_allocator<cuco::pair<Key, MASK_TYPE>> polly_alloc(mr);
  using cuco_storage_type = cuco::storage<1>;

  std::vector<map_ref_find_type> map_refs;
  map_refs.reserve(num_middle_patterns);  // keep in scope for async host-to-device copy

  for (size_t i = 0; i < num_middle_patterns; i++) {
    // Create the map in global memory
    d_middle_masks_maps[i] =
      std::make_unique<map_type>(extent_type{},
                                 cuco::empty_key<Key>{empty_key_sentinel},
                                 cuco::empty_value<MASK_TYPE>{empty_value_sentinel},
                                 cuda::std::equal_to<Key>{},
                                 probing_scheme_type{},
                                 cuco::thread_scope_device,
                                 cuco_storage_type{},
                                 polly_alloc,
                                 stream.get());

    // Create pairs iterator for insertion
    auto pairs_begin = thrust::make_transform_iterator(
      thrust::counting_iterator{0},
      cuda::proclaim_return_type<cuco::pair<Key, MASK_TYPE>>(
        [d_keys = d_pattern_keys[i].data(), d_values = d_pattern_values[i].data()] __device__(
          int idx) { return cuco::pair<Key, MASK_TYPE>(d_keys[idx], d_values[idx]); }));

    // Insert into map in global memory asynchronously
    d_middle_masks_maps[i]->insert_async(
      pairs_begin, pairs_begin + d_pattern_keys[i].size(), stream);

    // Store find-only reference object
    map_refs.emplace_back(d_middle_masks_maps[i]->ref(cuco::op::find));
    d_map_refs.set_element_async(i, map_refs[i], stream);
  }

  // synchronize all host-to-device memcopies from pageable memory
  // (set_element_async calls are synchronized here)
  // Note that a stream synchronization preceeds this at the beginning
  // of like_utf8() when is_valid(stream) is called so this only affects
  // small pre-processing host-to-device copies within this function
  stream.sync();

  auto const d_strings = cudf::column_device_view::create(input.parent(), stream);
  size_t block_size    = 256;
  size_t grid_size     = gqe::utility::divide_round_up(d_strings->size(), block_size);

  // Execute string matching kernel using maps in global memory (should be L2 cached)
  like_fn_shift_and_utf8_kernel<MASK_TYPE, map_ref_find_type>
    <<<grid_size, block_size, 0, stream.get()>>>(*d_strings,
                                                 d_map_refs.data(),
                                                 d_wildcard_masks.data(),
                                                 d_middle_lengths.data(),
                                                 num_middle_patterns,
                                                 results.data<bool>());
}

}  // end of namespace detail

std::unique_ptr<cudf::column> like_utf8(cudf::strings_column_view const& input,
                                        std::string const& pattern,
                                        cudf::string_scalar const& escape_character,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  // sanity check just like cudf::strings::like
  // is_valid() results in a stream synchronization
  CUDF_EXPECTS(escape_character.is_valid(stream),
               "Parameter escape_character must be valid",
               std::invalid_argument);

  auto const d_escape = escape_character.value(stream);
  CUDF_EXPECTS(d_escape.size_bytes() <= 1,
               "Parameter escape_character must be a single character",
               std::invalid_argument);

  auto results = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8},
                                           input.size(),
                                           cudf::copy_bitmask(input.parent(), stream, mr),
                                           input.null_count(),
                                           stream,
                                           mr);
  if (input.is_empty()) { return results; }

  // If there is no character after an escape character in the LIKE pattern,
  // the pattern isn't valid and the LIKE returns FALSE.
  // REF:
  // https://learn.microsoft.com/en-us/sql/t-sql/language-elements/like-transact-sql?view=sql-server-ver17
  // the escape is a cudf::string_scalar as a parameter in the interface, which starts from the
  // device memory.
  auto const h_escape = escape_character.to_string(stream);
  if (!gqe::detail::is_valid_pattern_escape(pattern, h_escape.empty() ? 0 : h_escape.data()[0])) {
    // F40 r2 (Codex review-f40-r1): a written result (FALSE), never an unwritten buffer. Not on
    // the SQL path: the evaluator uses like_utf8_bytewise or cuDF's LIKE, after
    // check_like_escape.
    GQE_CUDA_TRY(cudaMemsetAsync(
      results->mutable_view().data<bool>(), 0, static_cast<size_t>(input.size()), stream.get()));
    return results;
  }

  // Check if pattern has prefix or suffix (doesn't start/end with %)
  // UTF-8 static map version only supports middle-pattern-only cases (%pattern%)
  char const esc_char = h_escape.empty() ? 0 : h_escape.data()[0];

  // Check for prefix: pattern doesn't start with unescaped '%'
  bool has_prefix = false;
  if (!pattern.empty()) {
    if (pattern[0] != gqe::detail::multi_wildcard) {
      has_prefix = true;  // Doesn't start with % at all
    } else if (!h_escape.empty() && esc_char == gqe::detail::multi_wildcard) {
      // Special case: escape character is '%'
      // If there are at least 2 consecutive '%' at the start, there's at least one escaped % (has
      // prefix)
      has_prefix = (pattern.length() > 1 && pattern[1] == gqe::detail::multi_wildcard);
    }
    // Note: If pattern starts with '%' and escape is not '%', then the first '%' is a wildcard (no
    // prefix)
  }

  // Check for suffix: pattern doesn't end with unescaped '%'
  bool has_suffix = false;
  if (!pattern.empty()) {
    if (pattern.back() != gqe::detail::multi_wildcard) {
      has_suffix = true;  // Doesn't end with % at all
    } else if (pattern.length() > 1 && !h_escape.empty() &&
               pattern[pattern.length() - 2] == esc_char) {
      // It's possible there is no suffix and we make has_suffix as true, but to make it simple,
      // we just fall back to use cudf::like
      // There are two cases:
      // Case 1: has suffix, escape char is '\\', the pattern is '%world\\%'
      // Case 2: no suffix, escape char is '\\', the pattern is '%world\\\\%'
      has_suffix = true;
    }
  }

  if (has_prefix || has_suffix || pattern.empty()) {
    // Fall back to cudf::strings::like for patterns with prefix/suffix or empty pattern
    return cudf::strings::like(
      input, std::string_view{pattern}, std::string_view{h_escape}, stream, mr);
  }

  // preprocess the pattern (middle patterns only)
  // extract the middle patterns here
  auto [patterns, max_mid_pattern_len] = gqe::detail::preprocess_like_utf8(pattern, esc_char);

  // if the number of middle patterns is 0, call cudf::strings::like
  if (patterns.empty()) {
    // call cudf::strings::like - slow path
    return cudf::strings::like(
      input, std::string_view{pattern}, std::string_view{h_escape}, stream, mr);
  }

  // run string match based on different max length of mid pattern strings
  // the key of cuco::static_map can only be 4 bytes or 8 bytes
  if (max_mid_pattern_len <= 32) {
    gqe::detail::run_string_match_utf8<uint32_t>(
      input, patterns, results->mutable_view(), stream, mr);
  } else if (max_mid_pattern_len <= 64) {
    gqe::detail::run_string_match_utf8<uint64_t>(
      input, patterns, results->mutable_view(), stream, mr);
  } else {
    // call cudf::strings::like - slow path
    return cudf::strings::like(
      input, std::string_view{pattern}, std::string_view{h_escape}, stream, mr);
  }

  results->set_null_count(input.null_count());
  return results;
}

}  // end of namespace gqe
