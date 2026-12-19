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

// F40 (Prod-DS query_13): the shift-and LIKE's pattern analysis and per-string match
// (src/executor/like_match.hpp, which the kernel calls for each string) on the host, against
// DuckDB 1.5.6 (like_cases.hpp). The GPU tests run the same cases through the kernel and the
// evaluator (LikeExpressionTest.MatchesDuckDbCases, EvalExpressionsTest.*LikeMatchesDuckDb).

#include "../../src/executor/like_match.hpp"
#include "like_cases.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

bool is_ascii(std::string const& s)
{
  return std::all_of(
    s.begin(), s.end(), [](char c) { return static_cast<unsigned char>(c) < 0x80; });
}

/** @brief The kernel's result for `s`, with the masks that like.cu builds for `encoding`. */
template <typename MASK_TYPE, gqe::detail::EncodingTag encoding>
bool kernel_result(gqe::detail::like_pattern const& p, std::string const& s)
{
  auto const masks = gqe::detail::generate_shift_and_mask_tables<MASK_TYPE, encoding>(
    p.middle_patterns, p.middle_wildcard_flags);
  std::vector<std::size_t> lengths;
  std::size_t total = 0;
  for (auto const& m : p.middle_patterns) {
    lengths.push_back(m.size());
    total += m.size();
  }
  // The kernel reads the flags as bool: genuine bool storage (Codex review-f40-r1 minor 7: no
  // access of char storage through bool).
  auto const as_bools = [](auto const& flags) {
    auto copy = std::make_unique<bool[]>(flags.size() + 1);
    std::copy(flags.begin(), flags.end(), copy.get());
    return copy;
  };
  auto const prefix_flags = as_bools(p.prefix_wildcard_flags);
  auto const suffix_flags = as_bools(p.suffix_wildcard_flags);
  return gqe::detail::like_match(s.data(),
                                 s.size(),
                                 p.exact,
                                 p.prefix.data(),
                                 prefix_flags.get(),
                                 p.prefix.size(),
                                 p.suffix.data(),
                                 suffix_flags.get(),
                                 p.suffix.size(),
                                 masks.data(),
                                 lengths.data(),
                                 p.middle_patterns.size(),
                                 total);
}

template <gqe::detail::EncodingTag encoding>
bool dispatch(gqe::detail::like_pattern const& p, std::string const& s)
{
  if (p.max_mid_pattern_len <= 8) { return kernel_result<std::uint8_t, encoding>(p, s); }
  if (p.max_mid_pattern_len <= 16) { return kernel_result<std::uint16_t, encoding>(p, s); }
  if (p.max_mid_pattern_len <= 32) { return kernel_result<std::uint32_t, encoding>(p, s); }
  return kernel_result<std::uint64_t, encoding>(p, s);
}

}  // namespace

/**
 * Every case and string that the shift-and kernel evaluates (like_impl falls back to cuDF for a
 * '_' in the UTF-8 variant; the ASCII variant reads '_' as one byte, so over ASCII strings only):
 * DuckDB's result, among them '0-500' LIKE '>10000%' (false).
 */
TEST(LikeMatchTest, MatchesDuckDbCases)
{
  std::size_t checked = 0;
  for (auto const& c : gqe_test::like_cases) {
    std::string const escape{c.escape};
    auto const p = gqe::detail::parse_like_pattern(c.pattern, escape.empty() ? 0 : escape[0]);
    for (std::size_t i = 0; i < gqe_test::like_strings.size(); ++i) {
      if (gqe_test::like_strings[i] == nullptr) { continue; }
      std::string const s{gqe_test::like_strings[i]};
      bool const expected = c.expected[i] == 'T';
      SCOPED_TRACE(std::string{"'"} + s + "' LIKE '" + c.pattern + "' ESCAPE '" + escape + "'");
      if (!p.has_single_wildcard) {
        EXPECT_EQ(dispatch<gqe::detail::EncodingTag::utf8Bytewise>(p, s), expected);
        ++checked;
      }
      if (is_ascii(s)) {
        EXPECT_EQ(dispatch<gqe::detail::EncodingTag::ascii>(p, s), expected);
        ++checked;
      }
    }
  }
  EXPECT_GT(checked, 1500u);
}

/** The split of patterns whose anchors depend on escapes, and patterns without '%'. */
TEST(LikeMatchTest, SplitsAtUnescapedWildcards)
{
  auto const p = gqe::detail::parse_like_pattern(">10000%", 0);
  EXPECT_FALSE(p.exact);
  EXPECT_EQ(p.prefix, ">10000");
  EXPECT_EQ(p.suffix, "");
  EXPECT_TRUE(p.middle_patterns.empty());

  auto const exact = gqe::detail::parse_like_pattern("a_b", 0);
  EXPECT_TRUE(exact.exact);
  EXPECT_EQ(exact.prefix, "a_b");
  EXPECT_TRUE(exact.has_single_wildcard);

  auto const empty = gqe::detail::parse_like_pattern("", 0);
  EXPECT_TRUE(empty.exact);
  EXPECT_EQ(empty.prefix, "");

  // An escaped escape before '%': the '%' is a wildcard, the prefix ends with a backslash.
  auto const escaped_escape = gqe::detail::parse_like_pattern("ab\\\\%", '\\');
  EXPECT_FALSE(escaped_escape.exact);
  EXPECT_EQ(escaped_escape.prefix, "ab\\");
  EXPECT_EQ(escaped_escape.suffix, "");

  // An escaped '%' at the end: a suffix '%'.
  auto const escaped_wildcard = gqe::detail::parse_like_pattern("%\\%", '\\');
  EXPECT_EQ(escaped_wildcard.prefix, "");
  EXPECT_EQ(escaped_wildcard.suffix, "%");

  // The escape character '%' (a pattern of escaped percent signs has no wildcard).
  auto const percent_escape = gqe::detail::parse_like_pattern("%%a", '%');
  EXPECT_TRUE(percent_escape.exact);
  EXPECT_EQ(percent_escape.prefix, "%a");

  auto const middles = gqe::detail::parse_like_pattern("%a%%bc%", 0);
  EXPECT_EQ(middles.prefix, "");
  EXPECT_EQ(middles.suffix, "");
  ASSERT_EQ(middles.middle_patterns.size(), 2u);
  EXPECT_EQ(middles.middle_patterns[1], "bc");
  EXPECT_EQ(middles.max_mid_pattern_len, 2u);
}
