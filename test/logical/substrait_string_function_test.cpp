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
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <memory>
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
