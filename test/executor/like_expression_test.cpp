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

#include "like_cases.hpp"

#include <gqe/executor/eval.hpp>
#include <gqe/executor/like.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cuda/std/chrono>
#include <cudf/column/column.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

template <typename T>
using column_wrapper = cudf::test::fixed_width_column_wrapper<T>;

TEST(LikeExpressionTest, ScalarLikeInvalidPatternSingleEscapeAtEnd)
{
  auto c_0   = cudf::test::strings_column_wrapper{"test", "hello", "world"};
  auto table = cudf::table_view{{c_0}};

  // Pattern ending with a single unescaped escape: refused loudly (F40 r2; DuckDB fails when a
  // string reaches it, gqe-cli refuses such a constant pattern).
  cudf::string_scalar const escape_char{"^"};
  EXPECT_THROW(gqe::like(table.column(0), "%test^", escape_char), std::invalid_argument);
}

TEST(LikeExpressionTest, ScalarLikeValidPatternDoubleEscapeAtEndInputEscaped)
{
  auto c_0   = cudf::test::strings_column_wrapper{"test^^", "hello^^", "world"};
  auto table = cudf::table_view{{c_0}};

  // Pattern ending with double escape = valid (matches literal ^)
  cudf::string_scalar const escape_char{"^"};
  auto expected         = column_wrapper<bool>{true, true, false};
  auto evaluated_result = gqe::like(table.column(0), "%^^", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeInvalidPatternTripleEscapeAtEnd)
{
  auto c_0   = cudf::test::strings_column_wrapper{"test", "hello", "world"};
  auto table = cudf::table_view{{c_0}};

  // Pattern ending with triple escape (two escaped, last unescaped): refused loudly (F40 r2)
  cudf::string_scalar const escape_char{"\\"};
  EXPECT_THROW(gqe::like(table.column(0), "%test\\\\\\", escape_char), std::invalid_argument);
}

TEST(LikeExpressionTest, ScalarLikeValidPatternQuadrupleEscapeAtEndInputEscaped)
{
  auto c_0   = cudf::test::strings_column_wrapper{"test\\\\", "hello\\\\", "world"};
  auto table = cudf::table_view{{c_0}};

  // Pattern ending with four escapes = valid (matches two literal backslashes)
  cudf::string_scalar const escape_char{"\\"};
  auto expected         = column_wrapper<bool>{true, true, false};
  auto evaluated_result = gqe::like(table.column(0), "%\\\\\\\\", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8InvalidPatternSingleEscapeAtEnd)
{
  auto c_0   = cudf::test::strings_column_wrapper{"test啊", "hello世界", "world"};
  auto table = cudf::table_view{{c_0}};

  // Pattern ending with single backslash = invalid
  cudf::string_scalar const escape_char{"|"};
  auto expected         = column_wrapper<bool>{false, false, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%test|", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8ValidPatternDoubleEscapeAtEndInputEscaped)
{
  auto c_0   = cudf::test::strings_column_wrapper{"test||", "hello||", "world"};
  auto table = cudf::table_view{{c_0}};

  // Pattern ending with double escape = valid (matches literal |)
  cudf::string_scalar const escape_char{"|"};
  auto expected         = column_wrapper<bool>{true, true, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%||", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapeCharIsPercentBoth)
{
  // Pattern %%hello% with escape '%' ends with single % = INVALID (odd count)
  auto c_0   = cudf::test::strings_column_wrapper{"%hello%", "%helloworld", "hello"};
  auto table = cudf::table_view{{c_0}};

  cudf::string_scalar const escape_char{"%"};
  auto expected         = column_wrapper<bool>{true, false, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%%hello%%", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapeCharIsPercentSuffix)
{
  // Pattern %world%% with escape '%' = ends with literal % (has suffix)
  auto c_0   = cudf::test::strings_column_wrapper{"world%", "helloworld", "world"};
  auto table = cudf::table_view{{c_0}};

  cudf::string_scalar const escape_char{"%"};
  auto expected         = column_wrapper<bool>{true, false, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%world%%", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapeCharInvalidSuffixInputPrefixEscaped)
{
  // Pattern %%%hello% with escape '%' ends with single % = INVALID (odd count)
  auto c_0   = cudf::test::strings_column_wrapper{"%hello", "%%hello", "hello"};
  auto table = cudf::table_view{{c_0}};

  cudf::string_scalar const escape_char{"%"};
  auto expected         = column_wrapper<bool>{false, false, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%%%hello%", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapeCharInvalidSuffixInputSuffixEscaped)
{
  // Pattern %world%%% with escape '%' ends with %%% (3 = odd) = INVALID
  auto c_0   = cudf::test::strings_column_wrapper{"world%", "world%%", "world"};
  auto table = cudf::table_view{{c_0}};

  cudf::string_scalar const escape_char{"%"};
  auto expected         = column_wrapper<bool>{false, false, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%world%%%", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapedWildcardAtEnd)
{
  // Pattern %world\% with escape '\' = ends with escaped % (has suffix)
  // Should fall back to cudf::strings::like
  auto c_0   = cudf::test::strings_column_wrapper{"world%", "helloworld%", "world"};
  auto table = cudf::table_view{{c_0}};

  cudf::string_scalar const escape_char{"\\"};
  auto expected         = column_wrapper<bool>{true, true, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), "%world\\%", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapedEscapeBeforeWildcard)
{
  // Pattern %world\\% with escape '\' = ends with \\ (escaped \) then % (wildcard) = no suffix
  auto c_0   = cudf::test::strings_column_wrapper{"world\\", "world\\suffix", "world\\"};
  auto table = cudf::table_view{{c_0}};

  cudf::string_scalar const escape_char{"\\"};
  auto expected = column_wrapper<bool>{true, true, true};
  // this uses the cudf::like although the last '%' is a wildcard
  auto evaluated_result = gqe::like_utf8(table.column(0), "%world\\\\%", escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeInvalidSuffixEscapeChar)
{
  auto c_0   = cudf::test::strings_column_wrapper{"az_a^", "abab_abba", "aaxa^"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr =
    gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0), "%a__a%^", "^");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  // Refused loudly (F40 r2): the pattern ends with an unescaped escape.
  EXPECT_THROW(gqe::like(table.column(0), like_expr.pattern(), escape_char),
               std::invalid_argument);
}

TEST(LikeExpressionTest, ScalarLikeEscapedVsWildcard)
{
  // Test pattern: %hello^_the_e%
  // ^_ is an escaped underscore (literal _)
  // _ after "the" is a single wildcard (matches any single UTF-8 character)
  // escape character: ^
  auto c_0 = cudf::test::strings_column_wrapper{
    "hello_there",                // MATCH: contains "hello_the" + "r" + "e"
    "prefix hello_these suffix",  // MATCH: contains "hello_the" + "s" + "e"
    "hello_theze",                // MATCH: contains "hello_the" + "z" + "e"
    "helloxthese",                // NO MATCH: missing literal _
    "hello_thee"                  // NO MATCH: missing wildcard character between "the" and "e"
  };
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "%hello^_the_e%", "^");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected         = column_wrapper<bool>{true, true, true, false, false};
  auto evaluated_result = gqe::like(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeEscapedVsWildcardPreSuffix)
{
  // Test pattern: %hello^_the_e%
  // ^_ is an escaped underscore (literal _)
  // _ after "the" is a single wildcard (matches any single UTF-8 character)
  // escape character: ^
  auto c_0 = cudf::test::strings_column_wrapper{
    "hello_thereworldeveryonehello_world!",
    "hello_theseprefixeveryonehello_these suffixhello_world.",
    "hello_thezeprefix_everyone_suffixhello_world;",
    "helloxtheseprefixeveryonehello_world!",  // prefix not matched
    "hello_theeeprefixeveryonehellozworld!",  // suffix not matched
    "hello_theeeprefixeveryonehello_world^"   // matched
  };
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0),
                                        "hello^_the_e%everyone%hello^_world_",
                                        "^");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected         = column_wrapper<bool>{true, true, true, false, false, true};
  auto evaluated_result = gqe::like(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeMultiWithoutWildcard)
{
  auto c_0 = cudf::test::strings_column_wrapper{
    "az啊ahello你好世界world", "ababz啊abbahello世界world", "ax啊ahello你好world"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "%z啊a%hello%世界world%", "");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected = column_wrapper<bool>{true, true, false};
  auto evaluated_result =
    gqe::like_utf8_bytewise(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeMultiWithoutWildcardPreSuffix)
{
  // the last one should not match due to lack of the suffix "!"
  auto c_0 = cudf::test::strings_column_wrapper{
    "啊az啊ahello你好世界world!", "啊ababz啊abbahello世界world!", "啊ax啊ahello世界你好world"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "啊%z啊a%hello%世界world%!", "");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected = column_wrapper<bool>{true, true, false};
  auto evaluated_result =
    gqe::like_utf8_bytewise(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8)
{
  auto c_0   = cudf::test::strings_column_wrapper{"az啊a", "abab啊abba", "aaxa"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr =
    gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0), "%a__a%", "");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected         = column_wrapper<bool>{true, true, true};
  auto evaluated_result = gqe::like_utf8(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8Multi)
{
  auto c_0 = cudf::test::strings_column_wrapper{
    "az啊ahello你好世界world", "abab啊abbahello世界world", "ax啊ahello你好world"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "%a_啊a%hello%世界world%", "");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected         = column_wrapper<bool>{true, true, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8MultiPrefixSuffix)
{
  // the last one should not match due to lack of the suffix "!"
  auto c_0 = cudf::test::strings_column_wrapper{
    "啊az啊ahello你好世界world!", "啊abab啊abbahello世界world!", "啊ax啊ahello世界你好world"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "啊%a_啊a%hello%世_world%!", "");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected         = column_wrapper<bool>{true, true, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

TEST(LikeExpressionTest, ScalarLikeUtf8EscapedVsWildcardUnderscore)
{
  // Test pattern: %hello^_the_e%
  // ^_ is an escaped underscore (literal _)
  // _ after "the" is a single wildcard (matches any single UTF-8 character)
  // escape character: ^
  auto c_0 = cudf::test::strings_column_wrapper{
    "hello_there",                // MATCH: contains "hello_the" + "r" + "e"
    "prefix hello_these suffix",  // MATCH: contains "hello_the" + "s" + "e"
    "hello_the世e",               // MATCH: contains "hello_the" + "世" + "e"
    "helloxthese",                // NO MATCH: missing literal _
    "hello_thee"                  // NO MATCH: missing wildcard character between "the" and "e"
  };
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "%hello^_the_e%", "^");
  cudf::string_scalar const escape_char{like_expr.escape_character()};

  auto expected         = column_wrapper<bool>{true, true, true, false, false};
  auto evaluated_result = gqe::like_utf8(table.column(0), like_expr.pattern(), escape_char);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated_result->view());
}

namespace {

/** @brief Whether `s` has only ASCII bytes. */
bool is_ascii(char const* s)
{
  return std::all_of(s, s + std::char_traits<char>::length(s), [](char c) {
    return static_cast<unsigned char>(c) < 0x80;
  });
}

/**
 * @brief The entries of `gqe_test::like_strings` (all, or the ASCII ones and NULL) as a strings
 * column, and the indices they come from.
 */
std::pair<cudf::test::strings_column_wrapper, std::vector<std::size_t>> like_inputs(bool ascii_only)
{
  std::vector<std::string> values;
  std::vector<bool> valid;
  std::vector<std::size_t> indices;
  for (std::size_t i = 0; i < gqe_test::like_strings.size(); ++i) {
    auto const* s = gqe_test::like_strings[i];
    if (s != nullptr && ascii_only && !is_ascii(s)) { continue; }
    values.emplace_back(s == nullptr ? "" : s);
    valid.push_back(s != nullptr);
    indices.push_back(i);
  }
  return {cudf::test::strings_column_wrapper(values.begin(), values.end(), valid.begin()),
          indices};
}

/** @brief DuckDB's results of `c` at `indices`. */
column_wrapper<bool> like_expected(gqe_test::like_case const& c,
                                   std::vector<std::size_t> const& indices)
{
  std::vector<bool> values;
  std::vector<bool> valid;
  for (auto i : indices) {
    values.push_back(c.expected[i] == 'T');
    valid.push_back(c.expected[i] != 'N');
  }
  return column_wrapper<bool>(values.begin(), values.end(), valid.begin());
}

/** @brief Whether `pattern` has a '_' that `escape` does not escape. */
bool has_unescaped_underscore(std::string const& pattern, std::string const& escape)
{
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (!escape.empty() && pattern[i] == escape[0] && i + 1 < pattern.size()) {
      ++i;
    } else if (pattern[i] == '_') {
      return true;
    }
  }
  return false;
}

}  // namespace

/**
 * F40 (Prod-DS query_13): the shift-and LIKE matches DuckDB 1.5.6 (like_cases.hpp): a prefix
 * longer than the string ('0-500' LIKE '>10000%' is false), a suffix that does not fit, no '%'
 * (the whole string), the empty pattern, overlapping prefix and suffix, escaped wildcards and
 * escaped escapes, and '_' over multi-byte UTF-8 characters. `like_utf8_bytewise` (the evaluator's
 * path) over every string (F40 r3: a pattern with an unescaped '_' fails loudly); `gqe::like`, which reads '_' as one byte, over the ASCII ones;
 * cuDF's `like` as the reference.
 */
TEST(LikeExpressionTest, MatchesDuckDbCases)
{
  auto const [all, all_indices]     = like_inputs(false);
  auto const [ascii, ascii_indices] = like_inputs(true);
  for (auto const& c : gqe_test::like_cases) {
    SCOPED_TRACE(std::string{"pattern '"} + c.pattern + "' escape '" + c.escape + "'");
    cudf::string_scalar const escape{c.escape};
    auto const expected = like_expected(c, all_indices);
    // F40 r3: '_' is one UTF-8 character in DuckDB; the bytewise kernel refuses it.
    if (has_unescaped_underscore(c.pattern, c.escape)) {
      EXPECT_THROW(gqe::like_utf8_bytewise(cudf::column_view{all}, c.pattern, escape),
                   std::invalid_argument);
    } else {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(
        expected, gqe::like_utf8_bytewise(cudf::column_view{all}, c.pattern, escape)->view());
    }
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      expected,
      cudf::strings::like(cudf::column_view{all}, std::string_view{c.pattern}, c.escape)->view());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(like_expected(c, ascii_indices),
                                   gqe::like(cudf::column_view{ascii}, c.pattern, escape)->view());
  }
}

/**
 * F40 r2 (Codex review-f40-r1): a pattern that ends in an unescaped escape (DuckDB 1.5.6 fails
 * only when a string reaches it: '0-50!' ESCAPE '!') and ESCAPE '%' or '_' (DuckDB's matching
 * does not follow the escape rule: '0-500%%' ESCAPE '%' is true for '0-500') are refused loudly,
 * never answered with a result; gqe-cli refuses them when planning.
 */
TEST(LikeExpressionTest, RejectsUnsupportedEscapes)
{
  auto const strings = cudf::test::strings_column_wrapper{"0-500", "0-50", "a_b"};
  std::vector<std::pair<std::string, std::string>> const cases{
    {"0-50!", "!"}, {"!", "!"}, {"a!!!", "!"}, {"0-500%%", "%"}, {"a_b", "_"}, {"abc", "%"}};
  for (auto const& [pattern, escape] : cases) {
    SCOPED_TRACE(pattern + " ESCAPE " + escape);
    cudf::string_scalar const esc{escape};
    EXPECT_THROW(gqe::like_utf8_bytewise(cudf::column_view{strings}, pattern, esc),
                 std::invalid_argument);
    EXPECT_THROW(gqe::like(cudf::column_view{strings}, pattern, esc), std::invalid_argument);
  }
}

namespace {

/** A 33-byte segment and `n - 1` one-byte segments ('=' and '&'), 64-bit masks: n * 2,056 bytes
 * of shared memory. */
std::string wide_segments(int n)
{
  std::string p = "%http://example.com/a/b/c/d/e/f/g/%";
  for (int i = 1; i < n; ++i) {
    p += (i % 2 == 1) ? "=%" : "&%";
  }
  return p;
}

/** `n` one-byte segments ('a' and 'b'), 8-bit masks: n * 264 bytes of shared memory. */
std::string narrow_segments(int n)
{
  std::string p = "%";
  for (int i = 0; i < n; ++i) {
    p += (i % 2 == 0) ? "a%" : "b%";
  }
  return p;
}

/** Codex review-f40-r2 major 1 (ClickBench hits p0 row 24101's URL; 122 middle segments, 250,832
 * bytes). cuDF's LIKE matches rows 24101 and 24102; DuckDB matches none. */
std::string const codex_q20_suffix =
  "%http://sp-mamrostova.ru/search.phtml?%n%=%65%&%pvno%=%2%&%evlg%=%VC%2%VL%858%IC%11%VL%81679782327%currency%=%1%&%gearbox%=%0%&%text%=%3%&%sll%=%37%61767%&%show%34%ab%areajyt%forum%forum%abbarnault188%html%1%=%1%&%cid%=%516273294386861692%&%pt%=%b%&%pd%=%7%&%arch%countpage%aspx%&%pNum%=%20%0%50727%NET%CLR%3%5%30729%MASM%NET%CLR%2%0%Gecko%Chrome%2F9%80%Windows%1251%&%uuid%=%1777%frl%4%trashbox%ru%nizhegory%=%cinema%&%page%aspx%group%=%days%&%cid%=%577%&%oki%=%1%&%op%style%=%0%&%driver%ru%search%text%=%коротки%ие";

/** Codex review-f40-r2 major 2 (ESCAPE '?', an escaped escape before '%'; 121 middle segments,
 * 248,776 bytes). DuckDB matches two rows; cuDF's LIKE none. */
std::string const codex_q20_escaped_escape =
  "%http://sp-mamrostova.ru/search.phtml??%n%=%65%&%pvno%=%2%&%evlg%=%VC%2%VL%858%IC%11%VL%81679782327%currency%=%1%&%gearbox%=%0%&%text%=%3%&%sll%=%37%61767%&%show%34%ab%areajyt%forum%forum%abbarnault188%html%1%=%1%&%cid%=%516273294386861692%&%pt%=%b%&%pd%=%7%&%arch%countpage%aspx%&%pNum%=%20%0%50727%NET%CLR%3%5%30729%MASM%NET%CLR%2%0%Gecko%Chrome%2F9%80%Windows%1251%&%uuid%=%1777%frl%4%trashbox%ru%nizhegory%=%cinema%&%page%aspx%group%=%days%&%cid%=%577%&%oki%=%1%&%op%style%=%0%&%driver%ru%search%text%=%";

}  // namespace

/**
 * F40 r3 (Codex review-f40-r2): GQE matches LIKE only with its shift-and kernel; cuDF's LIKE is no
 * fallback. A pattern beyond the kernel fails loudly (gqe-cli refuses it when planning): a
 * middle segment longer than 64 bytes, masks above a block's default shared memory (48 KiB:
 * 24 wide segments need 49,344 bytes, 187 narrow ones 49,368), Codex's two ClickBench q20
 * variants, and in `like_utf8_bytewise` (the evaluator's path) an unescaped '_' (one UTF-8
 * character in DuckDB).
 */
TEST(LikeExpressionTest, PatternsBeyondTheKernelFailLoudly)
{
  auto const strings = cudf::test::strings_column_wrapper(
    {"http://sp-mamrostova.ru/search.phtml?n=65", "abab", "a_b", ""}, {1, 1, 1, 0});
  std::vector<std::pair<std::string, std::string>> const both{
    {"%" + std::string(65, 'x') + "%", ""},
    {wide_segments(24), ""},
    {narrow_segments(187), ""},
    {codex_q20_suffix, ""},
    {codex_q20_escaped_escape, "?"}};
  for (auto const& [pattern, escape] : both) {
    SCOPED_TRACE(pattern.substr(0, 80) + " ESCAPE '" + escape + "'");
    cudf::string_scalar const esc{escape};
    EXPECT_THROW(gqe::like_utf8_bytewise(cudf::column_view{strings}, pattern, esc),
                 std::invalid_argument);
    EXPECT_THROW(gqe::like(cudf::column_view{strings}, pattern, esc), std::invalid_argument);
  }
  for (std::string const pattern : {"a_b", "%_", "_%", "%a!%_%"}) {
    SCOPED_TRACE(pattern);
    cudf::string_scalar const esc{"!"};
    EXPECT_THROW(gqe::like_utf8_bytewise(cudf::column_view{strings}, pattern, esc),
                 std::invalid_argument);
  }
}

/**
 * F40 r3: patterns at the kernel's limit match DuckDB 1.5.6 (test/resource/like/
 * f40_like_limits_duckdb.py): 23 wide segments (47,288 bytes), 186 narrow ones (49,104 bytes) and
 * one 64-byte segment; and an escaped '_' is a character.
 */
TEST(LikeExpressionTest, PatternsAtTheKernelLimitMatchDuckDb)
{
  std::string const longest = "http://example.com/a/b/c/d/e/f/g/";
  std::string seg64;
  for (int i = 0; i < 6; ++i) {
    seg64 += "0123456789";
  }
  seg64 += "abcd";
  ASSERT_EQ(longest.size(), 33u);
  ASSERT_EQ(seg64.size(), 64u);
  std::string full = "x" + longest;
  for (int i = 0; i < 11; ++i) {
    full += "=1&2";
  }
  std::string ab92;
  std::string ba93;
  std::string pairs10;
  for (int i = 0; i < 92; ++i) {
    ab92 += "ab";
  }
  for (int i = 0; i < 93; ++i) {
    ba93 += "ba";
  }
  for (int i = 0; i < 10; ++i) {
    pairs10 += "=&";
  }
  std::string const ab93 = ab92 + "ab";
  struct limit_case {
    std::string pattern;
    std::vector<std::string> strings;
    std::string expected;  // DuckDB: T, F or N (the last string is NULL)
  };
  std::vector<limit_case> const cases{
    {wide_segments(23), {full, full.substr(0, full.size() - 2), longest + pairs10, "", ""}, "TFFFN"},
    {narrow_segments(186), {ab93, ab92 + "a", ba93, "zz" + ab93 + "zz", ""}, "TFFTN"},
    {"%" + seg64 + "%",
     {"zz" + seg64 + "zz", seg64, seg64.substr(0, 63), seg64.substr(1) + "a", ""},
     "TTFFN"}};
  cudf::string_scalar const esc{""};
  for (auto const& c : cases) {
    SCOPED_TRACE(c.pattern.substr(0, 80));
    std::vector<bool> valid(c.strings.size(), true);
    valid.back() = false;
    auto const strings =
      cudf::test::strings_column_wrapper(c.strings.begin(), c.strings.end(), valid.begin());
    std::vector<bool> values;
    for (char e : c.expected) {
      values.push_back(e == 'T');
    }
    auto const expected = column_wrapper<bool>(values.begin(), values.end(), valid.begin());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      expected, gqe::like_utf8_bytewise(cudf::column_view{strings}, c.pattern, esc)->view());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected,
                                   gqe::like(cudf::column_view{strings}, c.pattern, esc)->view());
  }
  // 'a!_b%' ESCAPE '!': DuckDB true for 'a_bc', false for 'axbc' (like_cases.hpp has more).
  auto const underscore = cudf::test::strings_column_wrapper{"a_bc", "axbc"};
  cudf::string_scalar const bang{"!"};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<bool>({1, 0}),
    gqe::like_utf8_bytewise(cudf::column_view{underscore}, "a!_b%", bang)->view());
}
