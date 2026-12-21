/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

// Unit tests for the Substrait string functions of F4'b: `str_concat` (SQL `||`), `octet_length`
// (DuckDB `strlen` through the gqe-cli alias) and `character_length`.

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/json_formatter.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

/**
 * @brief A plan `SELECT <name>(s, args...) FROM t` in Substrait JSON, `t(s STRING)`.
 *
 * @param name Substrait function name
 * @param arguments JSON of the arguments after the column `s`
 * @param output_type JSON of the declared output type, or empty for none (DataFusion's producer)
 */
/**
 * @brief A plan `SELECT <name>(arguments) FROM t` in Substrait JSON, `t(s STRING)`.
 *
 * @param name Substrait function name
 * @param arguments JSON of all arguments (possibly none)
 * @param output_type JSON of the declared output type, or empty for none (DataFusion's producer)
 */
std::string plan_json_with_arguments(std::string const& name,
                                     std::string const& arguments,
                                     std::string const& output_type)
{
  return R"({"extensions":[{"extensionFunction":{"functionAnchor":1,"name":")" + name +
         R"("}}],"relations":[{"root":{"input":{"project":{"input":{"read":{"baseSchema":)" +
         R"({"names":["s"]},"namedTable":{"names":["t"]}}},"expressions":[{"scalarFunction":)" +
         R"({"functionReference":1,"arguments":[)" + arguments + R"(])" +
         (output_type.empty() ? "" : R"(,"outputType":)" + output_type) +
         R"(}}]}},"names":["v"]}}]})";
}

/** @brief The column `s` as a Substrait function argument. */
std::string const column_argument =
  R"({"value":{"selection":{"directReference":{"structField":{"field":0}},"rootReference":{}}}})";

std::string plan_json(std::string const& name,
                      std::string const& arguments,
                      std::string const& output_type)
{
  return plan_json_with_arguments(name, column_argument + arguments, output_type);
}

class SubstraitStringFunctionTest : public ::testing::Test {
 protected:
  SubstraitStringFunctionTest()
  {
    catalog.register_table("t",
                           {{"s", cudf::data_type(cudf::type_id::STRING)}},
                           gqe::storage_kind::system_memory{},
                           gqe::partitioning_schema_kind::none{});
  }

  /** @brief The single output expression of the parsed plan. */
  [[nodiscard]] std::string parse(std::string const& json)
  {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const queries = parser.from_json(json);
    EXPECT_EQ(queries.size(), 1u);
    auto const* project =
      dynamic_cast<gqe::logical::project_relation const*>(queries.at(0).relation.get());
    EXPECT_NE(project, nullptr);
    types = project->data_types();
    return project->output_expressions_unsafe().at(0)->to_string();
  }

  gqe::optimization_parameters const opms = gqe::make_optimization_parameters(true);
  gqe::task_manager_context task_manager_ctx;
  gqe::catalog catalog{&task_manager_ctx};
  std::vector<cudf::data_type> types;
};

}  // namespace

/** `s || 'x' || s`: one str_concat over all arguments, typed STRING. */
TEST_F(SubstraitStringFunctionTest, StrConcatTakesAllArguments)
{
  auto const parsed =
    parse(plan_json("str_concat",
                    R"(,{"value":{"literal":{"string":"x"}}},{"value":{"selection":)"
                    R"({"directReference":{"structField":{"field":0}},"rootReference":{}}}})",
                    R"({"string":{}})"));
  gqe::str_concat_expression const expected(
    {std::make_shared<gqe::column_reference_expression>(0),
     std::make_shared<gqe::literal_expression<std::string>>("x"),
     std::make_shared<gqe::column_reference_expression>(0)});
  EXPECT_EQ(parsed, expected.to_string());
  EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING)}));
}

/**
 * The lengths are BIGINT (INT64) as in DuckDB: without an output type (DataFusion's producer) and
 * with i64 (Codex F4'b r1 #1). A plan that declares another type, such as i32, is refused.
 */
TEST_F(SubstraitStringFunctionTest, LengthsAreBigint)
{
  auto const input = std::make_shared<gqe::column_reference_expression>(0);
  for (auto kind : {gqe::scalar_function_expression::function_kind::octet_length,
                    gqe::scalar_function_expression::function_kind::character_length}) {
    std::string const name = kind == gqe::scalar_function_expression::function_kind::octet_length
                               ? "octet_length"
                               : "character_length";
    gqe::string_length_expression const length(kind, input);
    for (std::string const output_type : {"", R"({"i64":{}})"}) {
      types.clear();
      EXPECT_EQ(parse(plan_json(name, "", output_type)), length.to_string()) << output_type;
      EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64)}))
        << output_type;
    }
    EXPECT_THROW(std::ignore = parse(plan_json(name, "", R"({"i32":{}})")), std::invalid_argument);
    // Codex F4'b r2 #2: only signed i64 without a variation; DataFusion's variation 1 is UInt64.
    for (std::string const output_type : {R"({"i64":{"typeVariationReference":1}})",
                                          R"({"i64":{"typeVariationReference":7}})",
                                          R"({"string":{}})",
                                          R"({"fp64":{}})"}) {
      EXPECT_THROW(std::ignore = parse(plan_json(name, "", output_type)), std::invalid_argument)
        << output_type;
    }
  }
}

/** Codex F4'b r2 #2: str_concat declares no output type or string without a variation. */
TEST_F(SubstraitStringFunctionTest, StrConcatOutputTypeIsString)
{
  std::string const x = R"(,{"value":{"literal":{"string":"x"}}})";
  for (std::string const output_type : {"", R"({"string":{}})"}) {
    types.clear();
    std::ignore = parse(plan_json("str_concat", x, output_type));
    EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING)}))
      << output_type;
  }
  for (std::string const output_type : {R"({"i64":{}})",
                                        R"({"string":{"typeVariationReference":1}})",
                                        R"({"varchar":{"length":3}})"}) {
    EXPECT_THROW(std::ignore = parse(plan_json("str_concat", x, output_type)),
                 std::invalid_argument)
      << output_type;
  }
}

/** Codex F4'b r2 #3: a string length has a non-null input. */
TEST(StringLengthExpressionTest, ConstructorRejectsNullInput)
{
  for (auto kind : {gqe::scalar_function_expression::function_kind::octet_length,
                    gqe::scalar_function_expression::function_kind::character_length}) {
    EXPECT_THROW(gqe::string_length_expression(kind, nullptr), std::invalid_argument);
    gqe::string_length_expression const length(
      kind, std::make_shared<gqe::column_reference_expression>(0));
    EXPECT_EQ(length.children().size(), 1u);
  }
}

/** Codex F4'b r1 #3: str_concat has at least two arguments, none of them null. */
TEST(StrConcatExpressionTest, ConstructorRejectsFewerThanTwoOrNullArguments)
{
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  using arguments   = std::vector<std::shared_ptr<gqe::expression>>;
  EXPECT_THROW(gqe::str_concat_expression(arguments{}), std::invalid_argument);
  EXPECT_THROW(gqe::str_concat_expression(arguments{column}), std::invalid_argument);
  EXPECT_THROW(gqe::str_concat_expression(arguments{column, nullptr}), std::invalid_argument);
  EXPECT_THROW(gqe::str_concat_expression(arguments{nullptr, column, column}),
               std::invalid_argument);
  gqe::str_concat_expression const two(arguments{column, column});
  EXPECT_EQ(two.children().size(), 2u);
}

/**
 * DataFusion's `concat()` skips NULL arguments, unlike `||`; it is not parsed as str_concat and
 * fails loudly. A length without its argument is malformed.
 */
TEST_F(SubstraitStringFunctionTest, OtherShapesFailLoudly)
{
  EXPECT_THROW(std::ignore = parse(plan_json(
                 "concat", R"(,{"value":{"literal":{"string":"x"}}})", R"({"string":{}})")),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = parse(plan_json("str_concat", "", R"({"string":{}})")),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = parse(plan_json(
                 "octet_length", R"(,{"value":{"literal":{"string":"x"}}})", R"({"i32":{}})")),
               std::invalid_argument);
}

/**
 * Codex F4'b r3: a length takes exactly one argument, refused for zero and two arguments with a
 * valid (signed i64) or unset output type, so the output-type guard cannot hide the arity check.
 */
TEST_F(SubstraitStringFunctionTest, LengthArityIsCheckedWithValidOutputTypes)
{
  std::string const literal = R"({"value":{"literal":{"string":"x"}}})";
  for (std::string const name : {"octet_length", "character_length"}) {
    for (std::string const output_type : {"", R"({"i64":{}})"}) {
      EXPECT_THROW(std::ignore = parse(plan_json_with_arguments(name, "", output_type)),
                   std::invalid_argument)
        << name << " without arguments " << output_type;
      EXPECT_THROW(std::ignore = parse(
                     plan_json_with_arguments(name, column_argument + "," + literal, output_type)),
                   std::invalid_argument)
        << name << " with two arguments " << output_type;
      // The same declaration with one argument parses.
      std::ignore = parse(plan_json_with_arguments(name, column_argument, output_type));
    }
  }
}

namespace {

/** @brief The arguments of `gqe_regexp_replace(s, pattern, replacement, max_count)`. */
std::string regexp_arguments(std::string const& pattern,
                             std::string const& replacement,
                             std::string const& max_count)
{
  return R"(,{"value":{"literal":{"string":")" + pattern + R"("}}})" +
         R"(,{"value":{"literal":{"string":")" + replacement + R"("}}})" +
         R"(,{"value":{"literal":{"i64":")" + max_count + R"("}}})";
}

}  // namespace

/**
 * F21a: gqe-cli's `gqe_regexp_replace` parses into a STRING regexp_replace_expression; DuckDB's own
 * `regexp_replace` keeps the base error, and a call outside the grammar fails loudly.
 */
TEST_F(SubstraitStringFunctionTest, RegexpReplaceOfTheGrammar)
{
  // JSON escapes: "\\1" is \1 and "\\Z" is \Z.
  EXPECT_EQ(parse(plan_json("gqe_regexp_replace",
                            regexp_arguments(R"(^https?://([^/]+)/[a-z]*\\Z)", R"(\\1)", "-1"),
                            "")),
            gqe::regexp_replace_expression(std::make_shared<gqe::column_reference_expression>(0),
                                           R"(^https?://([^/]+)/[a-z]*\Z)",
                                           R"(\1)",
                                           -1)
              .to_string());
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0].id(), cudf::type_id::STRING);
  EXPECT_EQ(parse(plan_json(
              "gqe_regexp_replace", regexp_arguments("[^0-9-]", "", "-1"), R"({"string":{}})")),
            gqe::regexp_replace_expression(
              std::make_shared<gqe::column_reference_expression>(0), "[^0-9-]", "", -1)
              .to_string());
  try {
    std::ignore =
      parse(plan_json("regexp_replace", regexp_arguments("[^0-9-]", "", "-1"), R"({"string":{}})"));
    ADD_FAILURE() << "regexp_replace parsed";
  } catch (std::invalid_argument const& error) {
    EXPECT_NE(std::string(error.what())
                .find("Cannot find matching multi-argument scalar function \"regexp_replace\""),
              std::string::npos)
      << error.what();
  }
  for (auto const& [pattern, replacement, max_count] :
       std::vector<std::tuple<std::string, std::string, std::string>>{{"a|b", "", "-1"},
                                                                      {"x*", "", "-1"},
                                                                      {"[a-z]", "", "1"},
                                                                      {"^(x)?y", R"(\\1)", "1"},
                                                                      {"(x)y", R"(\\2)", "-1"},
                                                                      {"x$", "", "-1"},
                                                                      {"x", "", "2"}}) {
    EXPECT_THROW(std::ignore = parse(plan_json(
                   "gqe_regexp_replace", regexp_arguments(pattern, replacement, max_count), "")),
                 std::invalid_argument)
      << pattern << " " << replacement << " " << max_count;
  }
  EXPECT_THROW(std::ignore = parse(
                 plan_json("gqe_regexp_replace", R"(,{"value":{"literal":{"string":"x"}}})", "")),
               std::invalid_argument);
}

/**
 * F21a: the constructor checks the grammar of gqe-cli's `regexp.rs` (cuDF syntax), so a plan from
 * any client is in it.
 */
TEST(RegexpReplaceExpressionTest, ConstructorChecksTheGrammar)
{
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  for (auto const& [pattern, replacement, max_count] :
       std::vector<std::tuple<std::string, std::string, std::int64_t>>{
         {"[^0-9-]", "", -1},
         {"[^0-9]", "", -1},
         {"^[A-Z]", "_", 1},
         {"[^A-Z0-9_]+", "_", -1},
         {R"(^https?://([^/]+)/[a-z]*\Z)", R"(\1)", -1},
         {R"(\.com)", "", -1},
         {"a-b", "x", -1},
         {"[-a]", "", -1},
         {"[a-]", "", -1},
         {R"(x\Z)", "", -1},
         // F43a: anchored at both ends, no determinism condition; an optional non-capturing group
         // (ClickBench q28).
         {R"(^https?://(?:www\.)?([^/]+)/.*\Z)", R"(\1)", 1},
         {R"(^(.+)/.*\Z)", R"(\1)", 1},
         {R"(^a?a\Z)", "", 1},
         {R"(^[0-9]*[0-9]\Z)", "x", -1},
         {R"(^(?:ab)?c\Z)", "", -1},
         {R"(^(?:a?b)?(c)\Z)", R"(\1)", 1},
         {R"(^(.+)(?:ab)?b\Z)", R"(\1)", 1}}) {
    gqe::regexp_replace_expression const expression(column, pattern, replacement, max_count);
    EXPECT_EQ(expression.pattern(), pattern);
    EXPECT_EQ(expression.uses_backreference(), replacement == R"(\1)");
  }
  for (auto const& [pattern, replacement, max_count] :
       std::vector<std::tuple<std::string, std::string, std::int64_t>>{
         {"", "", -1},
         {"x*", "", -1},
         {"(x?)", "", -1},
         {"^", "", -1},
         {R"(\Z)", "", -1},
         {"a|b", "", -1},
         {"x{2}", "", -1},
         {"x**", "", -1},
         {"x+?", "", -1},
         {"((x))", "", -1},
         {"()", "", -1},
         {"[]", "", -1},
         {"[a-]x]", "", -1},
         {"[a-b-c]", "", -1},
         {"[z-a]", "", -1},
         {R"([\d])", "", -1},
         {R"(\d)", "", -1},
         {R"(\w)", "", -1},
         {R"(\Zx)", "", -1},
         {R"((x\Z))", "", -1},
         {"x$", "", -1},
         {"$", "", -1},
         {"a^b", "", -1},
         {"x<y", "", -1},
         {"x\n", "", -1},
         {"\xc3\xa4", "", -1},
         {"x", "", 1},
         {"^x", "", 2},
         {"^x", "", 0},
         {"x", "$1", -1},
         {"x", R"(\1)", -1},
         {"(x)", R"(\2)", -1},
         {"(x)?y", R"(\1)", -1},
         {"(x)", R"(\0)", -1},
         {"(x)", R"(a\1)", -1},
         {"(x)", R"(\\)", -1},
         // Codex F21a r1: quantified groups (ambiguous repetitions, repeated nullable groups),
         // quantified atoms that overlap what follows them, nullable referenced groups, and
         // patterns longer than 128 bytes.
         {"24?(?:[0-9][0-9])+", "0", -1},
         // F43a: only patterns anchored at both ends skip the determinism condition and may have
         // an optional group.
         {R"(^https?://(?:www\.)?([^/]+)/)", R"(\1)", 1},
         {R"(https?://(?:www\.)?([^/]+)/.*\Z)", R"(\1)", -1},
         {R"(^a?a\$)", "", 1},
         {R"(^(?:ab)+c\Z)", "", 1},
         {R"(^(?:ab)*c\Z)", "", 1},
         {R"(^(ab)?c\Z)", "", 1},
         {R"(^(?:a?)?b\Z)", "", 1},
         {R"(^(?:ab)?\Z)", "", 1},
         {R"(^(?:ab)??c\Z)", "", 1},
         {R"(^(?:ab)?(c)?\Z)", R"(\1)", 1},
         {R"(^(.*)(?:ab)?b\Z)", R"(\1)", 1},
         {"-?(?:[0-9]*,?)+[0-9]", "9", -1},
         {"(?:ab)+", "", -1},
         {"(?:ab)?c", "", -1},
         {"(ab)?c", "", -1},
         {"[0-9]*[0-9]", "", -1},
         {"a?a", "", -1},
         {"x+.", "", -1},
         {"[^/]+w", "", -1},
         {"a*[a-c]", "", -1},
         {"a*(a)", "", -1},
         {"^(x?)y", R"(\1)", 1},
         {std::string(129, 'a'), "", -1}}) {
    EXPECT_THROW(gqe::regexp_replace_expression(column, pattern, replacement, max_count),
                 std::invalid_argument)
      << pattern << " " << replacement << " " << max_count;
  }
  EXPECT_THROW(gqe::regexp_replace_expression(nullptr, "x", "", -1), std::invalid_argument);
}

namespace {

/**
 * @brief The JSON string value of `key` in the JSON text `json`, unescaped; nullopt if the key is
 * missing or the value is not a valid JSON string (RFC 8259: an unescaped quote or backslash, a
 * control character, or an escape other than \" \\ \/ \b \f \n \r \t \uXXXX).
 */
std::optional<std::string> json_string_value(std::string const& json, std::string const& key)
{
  auto const prefix = "\"" + key + "\":\"";
  auto position     = json.find(prefix);
  if (position == std::string::npos) { return std::nullopt; }
  position += prefix.size();
  std::string value;
  while (position < json.size()) {
    auto const c = static_cast<unsigned char>(json[position++]);
    if (c == '"') { return value; }
    if (c < 0x20) { return std::nullopt; }
    if (c != '\\') {
      value.push_back(static_cast<char>(c));
      continue;
    }
    if (position >= json.size()) { return std::nullopt; }
    switch (json[position++]) {
      case '"': value.push_back('"'); break;
      case '\\': value.push_back('\\'); break;
      case '/': value.push_back('/'); break;
      case 'b': value.push_back('\b'); break;
      case 'f': value.push_back('\f'); break;
      case 'n': value.push_back('\n'); break;
      case 'r': value.push_back('\r'); break;
      case 't': value.push_back('\t'); break;
      case 'u': {
        if (position + 4 > json.size()) { return std::nullopt; }
        auto const code = std::stoi(json.substr(position, 4), nullptr, 16);
        if (code > 0x7f) { return std::nullopt; }
        value.push_back(static_cast<char>(code));
        position += 4;
      } break;
      default: return std::nullopt;
    }
  }
  return std::nullopt;
}

}  // namespace

/**
 * Codex F21a r1 minor: the JSON form of a regexp_replace escapes its pattern and replacement, so
 * that the text is valid JSON and the values come back unchanged.
 */
TEST(RegexpReplaceExpressionTest, JsonEscapesPatternAndReplacement)
{
  std::string const pattern = R"re(^"(a\.b)"[a-z]*\Z)re";
  gqe::regexp_replace_expression const expression(
    std::make_shared<gqe::column_reference_expression>(0), pattern, R"(\1)", -1);
  auto const json = gqe::expression_json_formatter::to_json(expression);
  EXPECT_EQ(json_string_value(json, "pattern"), pattern) << json;
  EXPECT_EQ(json_string_value(json, "replacement"), R"(\1)") << json;
  EXPECT_EQ(json_string_value(json, "max_count"), "-1") << json;
}

/**
 * F43d (MLFE uc03): `lower(s)` parses to the lower expression, typed STRING, without an output
 * type (DataFusion's producer) or with string; another output type and another arity are refused.
 */
TEST_F(SubstraitStringFunctionTest, LowerIsString)
{
  gqe::lower_expression const expected(std::make_shared<gqe::column_reference_expression>(0));
  for (std::string const output_type : {"", R"({"string":{}})"}) {
    types.clear();
    EXPECT_EQ(parse(plan_json("lower", "", output_type)), expected.to_string()) << output_type;
    EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING)}))
      << output_type;
  }
  for (std::string const output_type :
       {R"({"i64":{}})", R"({"string":{"typeVariationReference":1}})"}) {
    EXPECT_THROW(std::ignore = parse(plan_json("lower", "", output_type)), std::invalid_argument)
      << output_type;
  }
  std::string const literal = R"({"value":{"literal":{"string":"x"}}})";
  EXPECT_THROW(std::ignore = parse(plan_json_with_arguments("lower", "", "")),
               std::invalid_argument);
  EXPECT_THROW(
    std::ignore = parse(plan_json_with_arguments("lower", column_argument + "," + literal, "")),
    std::invalid_argument);
  // `upper` stays unsupported.
  EXPECT_THROW(std::ignore = parse(plan_json("upper", "", "")), std::invalid_argument);
}

/**
 * F43d: `date_part('week', d)` (any case, as DuckDB's EXTRACT(WEEK)) parses to the ISO week, a DAY
 * date part with `iso_week`; the evaluation takes a DATE only (ScalarFunctionDatepartIsoWeek).
 */
TEST_F(SubstraitStringFunctionTest, DatePartWeekIsTheIsoWeek)
{
  auto const input = std::make_shared<gqe::column_reference_expression>(0);
  gqe::datepart_expression const week(input, cudf::datetime::datetime_component::DAY, false, true);
  for (std::string const part : {"week", "WEEK"}) {
    types.clear();
    std::string const arguments =
      R"({"value":{"literal":{"string":")" + part + R"("}}},)" + column_argument;
    EXPECT_EQ(parse(plan_json_with_arguments("date_part", arguments, "")), week.to_string());
    EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64)}));
  }
}
