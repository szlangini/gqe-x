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

#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <substrait/algebra.pb.h>
#include <substrait/plan.pb.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

/**
 * @brief Helper function to create a simple Substrait literal expression
 */
substrait::Expression create_literal_expression(int32_t value)
{
  substrait::Expression expr;
  auto* literal = expr.mutable_literal();
  literal->set_i32(value);
  return expr;
}

/**
 * @brief Helper function to create a Substrait field reference expression
 */
substrait::Expression create_field_reference_expression(int field_index)
{
  substrait::Expression expr;
  auto* selection  = expr.mutable_selection();
  auto* direct_ref = selection->mutable_direct_reference();
  direct_ref->mutable_struct_field()->set_field(field_index);
  selection->mutable_root_reference();
  return expr;
}

/**
 * @brief Helper function to create a Substrait boolean literal expression
 */
substrait::Expression create_boolean_literal_expression(bool value)
{
  substrait::Expression expr;
  auto* literal = expr.mutable_literal();
  literal->set_boolean(value);
  return expr;
}

/**
 * @brief Helper function to create a Substrait IfThen expression with multiple WHEN clauses
 */
substrait::Expression create_if_then_expression(
  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses,
  substrait::Expression else_expr)
{
  substrait::Expression expr;
  auto* if_then = expr.mutable_if_then();

  for (auto& [condition, value] : when_clauses) {
    auto* if_clause            = if_then->add_ifs();
    *if_clause->mutable_if_()  = std::move(condition);
    *if_clause->mutable_then() = std::move(value);
  }

  *if_then->mutable_else_() = std::move(else_expr);
  return expr;
}

}  // namespace

class SubstraitIfThenTest : public ::testing::Test {
 protected:
  SubstraitIfThenTest()
  {
    task_manager_ctx = std::make_unique<gqe::task_manager_context>();
    catalog          = std::make_unique<gqe::catalog>(task_manager_ctx.get());
    parser           = std::make_unique<gqe::substrait_parser>(catalog.get(), &opms);
  }

  gqe::optimization_parameters const opms = gqe::make_optimization_parameters(true);
  std::unique_ptr<gqe::task_manager_context> task_manager_ctx;
  std::unique_ptr<gqe::catalog> catalog;
  std::unique_ptr<gqe::substrait_parser> parser;
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
};

/**
 * @brief Test parsing a simple IfThen expression with a single WHEN clause
 */
TEST_F(SubstraitIfThenTest, SingleWhenClause)
{
  // Create: CASE WHEN true THEN 10 ELSE 20
  auto condition  = create_boolean_literal_expression(true);
  auto then_value = create_literal_expression(10);
  auto else_value = create_literal_expression(20);

  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(std::move(condition), std::move(then_value));

  auto substrait_expr = create_if_then_expression(std::move(when_clauses), std::move(else_value));

  // Parse the expression
  auto parsed_expr = parser->parse_expression(substrait_expr, subquery_relations);

  // Verify it's an if_then_else_expression
  ASSERT_NE(parsed_expr, nullptr);
  auto* ite_expr = dynamic_cast<gqe::if_then_else_expression*>(parsed_expr.get());
  ASSERT_NE(ite_expr, nullptr);

  // Verify structure: IF (true) THEN 10 ELSE 20
  auto children = ite_expr->children();
  ASSERT_EQ(children.size(), 3);
  // The condition, then, and else expressions should be present
}

/**
 * @brief Test parsing an IfThen expression with two WHEN clauses
 */
TEST_F(SubstraitIfThenTest, TwoWhenClauses)
{
  // Create: CASE WHEN true THEN 10 WHEN false THEN 20 ELSE 30
  auto condition1  = create_boolean_literal_expression(true);
  auto then_value1 = create_literal_expression(10);

  auto condition2  = create_boolean_literal_expression(false);
  auto then_value2 = create_literal_expression(20);

  auto else_value = create_literal_expression(30);

  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(std::move(condition1), std::move(then_value1));
  when_clauses.emplace_back(std::move(condition2), std::move(then_value2));

  auto substrait_expr = create_if_then_expression(std::move(when_clauses), std::move(else_value));

  // Parse the expression
  auto parsed_expr = parser->parse_expression(substrait_expr, subquery_relations);

  // Verify it's an if_then_else_expression (nested structure)
  ASSERT_NE(parsed_expr, nullptr);
  auto* outer_ite = dynamic_cast<gqe::if_then_else_expression*>(parsed_expr.get());
  ASSERT_NE(outer_ite, nullptr);

  // Verify nested structure: IF (true) THEN 10 ELSE (IF (false) THEN 20 ELSE 30)
  auto children = outer_ite->children();
  ASSERT_EQ(children.size(), 3);

  // The else branch should be another if_then_else_expression
  auto* inner_ite = dynamic_cast<gqe::if_then_else_expression*>(children[2]);
  ASSERT_NE(inner_ite, nullptr);
  ASSERT_EQ(inner_ite->children().size(), 3);
}

/**
 * @brief Test parsing an IfThen expression with three WHEN clauses
 */
TEST_F(SubstraitIfThenTest, ThreeWhenClauses)
{
  // Create: CASE WHEN true THEN 10 WHEN false THEN 20 WHEN true THEN 25 ELSE 30
  auto condition1  = create_boolean_literal_expression(true);
  auto then_value1 = create_literal_expression(10);

  auto condition2  = create_boolean_literal_expression(false);
  auto then_value2 = create_literal_expression(20);

  auto condition3  = create_boolean_literal_expression(true);
  auto then_value3 = create_literal_expression(25);

  auto else_value = create_literal_expression(30);

  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(std::move(condition1), std::move(then_value1));
  when_clauses.emplace_back(std::move(condition2), std::move(then_value2));
  when_clauses.emplace_back(std::move(condition3), std::move(then_value3));

  auto substrait_expr = create_if_then_expression(std::move(when_clauses), std::move(else_value));

  // Parse the expression
  auto parsed_expr = parser->parse_expression(substrait_expr, subquery_relations);

  // Verify it's an if_then_else_expression (nested structure)
  ASSERT_NE(parsed_expr, nullptr);
  auto* level1_ite = dynamic_cast<gqe::if_then_else_expression*>(parsed_expr.get());
  ASSERT_NE(level1_ite, nullptr);

  // Verify nested structure with 3 levels
  // Level 1: IF (true) THEN 10 ELSE (level2)
  auto level1_children = level1_ite->children();
  ASSERT_EQ(level1_children.size(), 3);

  // Level 2: IF (false) THEN 20 ELSE (level3)
  auto* level2_ite = dynamic_cast<gqe::if_then_else_expression*>(level1_children[2]);
  ASSERT_NE(level2_ite, nullptr);
  auto level2_children = level2_ite->children();
  ASSERT_EQ(level2_children.size(), 3);

  // Level 3: IF (true) THEN 25 ELSE 30
  auto* level3_ite = dynamic_cast<gqe::if_then_else_expression*>(level2_children[2]);
  ASSERT_NE(level3_ite, nullptr);
  auto level3_children = level3_ite->children();
  ASSERT_EQ(level3_children.size(), 3);
}

/**
 * @brief Test that parsing fails when IfThen expression has no WHEN clauses
 */
TEST_F(SubstraitIfThenTest, NoWhenClausesThrows)
{
  substrait::Expression expr;
  auto* if_then = expr.mutable_if_then();
  // No ifs added
  *if_then->mutable_else_() = create_literal_expression(0);

  // Should throw an error
  EXPECT_THROW(parser->parse_expression(expr, subquery_relations), std::invalid_argument);
}

/**
 * @brief Test parsing with multiple WHEN clauses using different column references
 */
TEST_F(SubstraitIfThenTest, MultipleWhenClausesDifferentColumns)
{
  // Create: CASE WHEN true THEN col_1 WHEN false THEN col_3 ELSE col_0
  auto condition1  = create_boolean_literal_expression(true);
  auto then_value1 = create_field_reference_expression(1);

  auto condition2  = create_boolean_literal_expression(false);
  auto then_value2 = create_field_reference_expression(3);

  auto else_value = create_field_reference_expression(0);

  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(std::move(condition1), std::move(then_value1));
  when_clauses.emplace_back(std::move(condition2), std::move(then_value2));

  auto substrait_expr = create_if_then_expression(std::move(when_clauses), std::move(else_value));

  // Parse the expression
  auto parsed_expr = parser->parse_expression(substrait_expr, subquery_relations);

  // Verify it parses successfully
  ASSERT_NE(parsed_expr, nullptr);
  auto* outer_ite = dynamic_cast<gqe::if_then_else_expression*>(parsed_expr.get());
  ASSERT_NE(outer_ite, nullptr);

  // Verify nested structure
  auto children = outer_ite->children();
  ASSERT_EQ(children.size(), 3);

  auto* inner_ite = dynamic_cast<gqe::if_then_else_expression*>(children[2]);
  ASSERT_NE(inner_ite, nullptr);
}

namespace {

/** @brief A clause list as DataFusion encodes simple CASE: the operand first, without THEN. */
substrait::Expression create_operand_if_then_expression(
  substrait::Expression operand,
  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses,
  std::optional<substrait::Expression> else_expr)
{
  substrait::Expression expr;
  auto* if_then                      = expr.mutable_if_then();
  *if_then->add_ifs()->mutable_if_() = std::move(operand);
  for (auto& [value, result] : when_clauses) {
    auto* clause            = if_then->add_ifs();
    *clause->mutable_if_()  = std::move(value);
    *clause->mutable_then() = std::move(result);
  }
  if (else_expr.has_value()) { *if_then->mutable_else_() = std::move(*else_expr); }
  return expr;
}

/** @brief A ProjectRel with `expression` over a ReadRel of table `t(a INT64, s STRING)`. */
substrait::Rel create_project_over_t(substrait::Expression expression)
{
  substrait::Rel rel;
  auto* project = rel.mutable_project();
  auto* read    = project->mutable_input()->mutable_read();
  read->mutable_named_table()->add_names("t");
  read->mutable_base_schema()->add_names("a");
  read->mutable_base_schema()->add_names("s");
  *project->add_expressions() = std::move(expression);
  return rel;
}

}  // namespace

/**
 * F43c (port of F10 B-19, Prod-DS query_5): simple CASE. The then-less first clause is the
 * operand; each WHEN becomes `operand = value`, all over one shared operand node.
 */
TEST_F(SubstraitIfThenTest, OperandFormComparesEachWhenWithTheOperand)
{
  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(create_literal_expression(1), create_literal_expression(10));
  when_clauses.emplace_back(create_literal_expression(2), create_literal_expression(20));
  auto const substrait_expr = create_operand_if_then_expression(
    create_field_reference_expression(0), std::move(when_clauses), create_literal_expression(30));

  auto const parsed  = parser->parse_expression(substrait_expr, subquery_relations);
  auto const operand = std::make_shared<gqe::column_reference_expression>(0);
  gqe::if_then_else_expression const expected(
    std::make_shared<gqe::equal_expression>(operand,
                                            std::make_shared<gqe::literal_expression<int32_t>>(1)),
    std::make_shared<gqe::literal_expression<int32_t>>(10),
    std::make_shared<gqe::if_then_else_expression>(
      std::make_shared<gqe::equal_expression>(
        operand, std::make_shared<gqe::literal_expression<int32_t>>(2)),
      std::make_shared<gqe::literal_expression<int32_t>>(20),
      std::make_shared<gqe::literal_expression<int32_t>>(30)));
  EXPECT_EQ(parsed->to_string(), expected.to_string());
  EXPECT_TRUE(*parsed == expected);

  auto const outer = parsed->children();
  auto const inner = outer[2]->children();
  EXPECT_EQ(outer[0]->children()[0], inner[0]->children()[0]) << "the operand is shared";
}

/** An operand without any WHEN clause, or a later clause without THEN, is malformed. */
TEST_F(SubstraitIfThenTest, OperandWithoutWhenThrows)
{
  auto const lone_operand =
    create_operand_if_then_expression(create_field_reference_expression(0), {}, std::nullopt);
  EXPECT_THROW(std::ignore = parser->parse_expression(lone_operand, subquery_relations),
               std::invalid_argument);

  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(create_literal_expression(1), create_literal_expression(10));
  auto missing_then = create_operand_if_then_expression(
    create_field_reference_expression(0), std::move(when_clauses), create_literal_expression(30));
  *missing_then.mutable_if_then()->add_ifs()->mutable_if_() = create_literal_expression(2);
  EXPECT_THROW(std::ignore = parser->parse_expression(missing_then, subquery_relations),
               std::invalid_argument);
}

/** A simple CASE without ELSE in a projection: ELSE NULL of the THEN type (here STRING). */
TEST_F(SubstraitIfThenTest, OperandFormWithoutElseIsNullOfTheThenType)
{
  catalog->register_table(
    "t",
    {{"a", cudf::data_type(cudf::type_id::INT64)}, {"s", cudf::data_type(cudf::type_id::STRING)}},
    gqe::storage_kind::system_memory{},
    gqe::partitioning_schema_kind::none{});
  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(create_field_reference_expression(0),
                            create_field_reference_expression(1));
  auto const relation = parser->parse_relation(create_project_over_t(create_operand_if_then_expression(
    create_field_reference_expression(0), std::move(when_clauses), std::nullopt)));
  auto const* project = dynamic_cast<gqe::logical::project_relation const*>(relation.get());
  ASSERT_NE(project, nullptr);
  auto const* case_expression = project->output_expressions_unsafe().front();
  auto const otherwise        = case_expression->children()[2];
  EXPECT_EQ(otherwise->to_string(), gqe::literal_expression<std::string>("", true).to_string())
    << case_expression->to_string();
  EXPECT_EQ(relation->data_types(),
            (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::STRING)}));
  EXPECT_EQ(case_expression->children()[0]->type(), gqe::expression::expression_type::binary_op)
    << case_expression->to_string();
}

namespace {

/** @brief A FLOAT32 Substrait literal. */
substrait::Expression create_fp32_literal_expression(float value)
{
  substrait::Expression expr;
  expr.mutable_literal()->set_fp32(value);
  return expr;
}

/**
 * @brief A ProjectRel with `expression` over a ReadRel of table
 * `w(d FLOAT64, f FLOAT32, i INT32, l INT64)`.
 */
substrait::Rel create_project_over_w(substrait::Expression expression)
{
  substrait::Rel rel;
  auto* project = rel.mutable_project();
  auto* read    = project->mutable_input()->mutable_read();
  read->mutable_named_table()->add_names("w");
  for (auto const* name : {"d", "f", "i", "l"}) {
    read->mutable_base_schema()->add_names(name);
  }
  *project->add_expressions() = std::move(expression);
  return rel;
}

}  // namespace

/**
 * b094 triage (SNB bi-13): a CASE whose branches GQE types differently. The producer coerces a
 * CASE's values to one type, but GQE widens FLOAT32 arithmetic to FLOAT64 and integer arithmetic
 * to INT64, so bi-13's `CASE WHEN t > 0 THEN z::float / t ELSE 0 END` has a FLOAT64 THEN and a
 * FLOAT32 ELSE. Here the columns stand in for the widened branches: the parser casts the narrower
 * branch to the lossless common type (FLOAT64; the widest signed integer), so the evaluator sees
 * equal branch types. Mixed families and agreeing branches stay as written. build-094: every branch
 * is cast, also one GQE already types as the common type. A FLOAT32 quotient is typed FLOAT64, but
 * cuDF's AST divides two FLOAT32 columns in FLOAT32, so an uncast THEN reached `copy_if_else` as
 * FLOAT32 against the widened FLOAT64 ELSE ("Both inputs must be of the same type"); a cast always
 * yields its type.
 */
class SubstraitIfThenWideningTest : public SubstraitIfThenTest {
 protected:
  SubstraitIfThenWideningTest()
  {
    catalog->register_table("w",
                            {{"d", cudf::data_type(cudf::type_id::FLOAT64)},
                             {"f", cudf::data_type(cudf::type_id::FLOAT32)},
                             {"i", cudf::data_type(cudf::type_id::INT32)},
                             {"l", cudf::data_type(cudf::type_id::INT64)}},
                            gqe::storage_kind::system_memory{},
                            gqe::partitioning_schema_kind::none{});
  }

  /** @brief The projected CASE of `create_project_over_w(expression)` and the project's types. */
  std::pair<std::string, std::vector<cudf::data_type>> parse_case(substrait::Expression expression)
  {
    _relation           = parser->parse_relation(create_project_over_w(std::move(expression)));
    auto const* project = dynamic_cast<gqe::logical::project_relation const*>(_relation.get());
    EXPECT_NE(project, nullptr);
    if (project == nullptr) { return {}; }
    return {project->output_expressions_unsafe().front()->to_string(), _relation->data_types()};
  }

  std::unique_ptr<gqe::logical::relation> _relation;
};

TEST_F(SubstraitIfThenWideningTest, FloatBranchesWidenToDouble)
{
  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(create_boolean_literal_expression(true),
                            create_field_reference_expression(0));
  auto const [text, types] = parse_case(
    create_if_then_expression(std::move(when_clauses), create_fp32_literal_expression(0.0f)));
  EXPECT_NE(text.find("ELSE (cast(literal("), std::string::npos) << text;
  EXPECT_NE(text.find(" as double))"), std::string::npos) << text;
  // The THEN that is already FLOAT64 is cast too (build-094).
  EXPECT_NE(text.find("THEN (cast(column_reference(0) as double))"), std::string::npos) << text;
  EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::FLOAT64)}));

  // The narrower THEN widens as well (the FLOAT32 column against a FLOAT64 ELSE).
  std::vector<std::pair<substrait::Expression, substrait::Expression>> float_then;
  float_then.emplace_back(create_boolean_literal_expression(true),
                          create_field_reference_expression(1));
  auto const [then_text, then_types] = parse_case(
    create_if_then_expression(std::move(float_then), create_field_reference_expression(0)));
  EXPECT_NE(then_text.find("THEN (cast(column_reference(1) as double))"), std::string::npos)
    << then_text;
  EXPECT_NE(then_text.find("ELSE (cast(column_reference(0) as double))"), std::string::npos)
    << then_text;
  EXPECT_EQ(then_types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::FLOAT64)}));
}

TEST_F(SubstraitIfThenWideningTest, IntegerBranchesWidenToTheWidest)
{
  std::vector<std::pair<substrait::Expression, substrait::Expression>> when_clauses;
  when_clauses.emplace_back(create_boolean_literal_expression(true),
                            create_field_reference_expression(3));
  auto const [text, types] = parse_case(
    create_if_then_expression(std::move(when_clauses), create_literal_expression(0)));
  EXPECT_NE(text.find("ELSE (cast(literal("), std::string::npos) << text;
  // The INT64 THEN is cast too (build-094).
  EXPECT_NE(text.find("THEN (cast(column_reference(3) as "), std::string::npos) << text;
  EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64)}));
}

TEST_F(SubstraitIfThenWideningTest, CaseWithoutElseWidensItsThenValues)
{
  substrait::Expression expr;
  auto* if_then = expr.mutable_if_then();
  for (int column : {0, 1}) {
    auto* clause            = if_then->add_ifs();
    *clause->mutable_if_()  = create_boolean_literal_expression(column == 0);
    *clause->mutable_then() = create_field_reference_expression(column);
  }
  auto const [text, types] = parse_case(std::move(expr));
  EXPECT_NE(text.find("THEN (cast(column_reference(1) as double))"), std::string::npos) << text;
  EXPECT_NE(text.find("THEN (cast(column_reference(0) as double))"), std::string::npos) << text;
  EXPECT_EQ(types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::FLOAT64)}));
}

TEST_F(SubstraitIfThenWideningTest, MixedOrAgreeingBranchesStayAsWritten)
{
  // FLOAT64 against INT32 has no lossless widening within one family: a CASE without ELSE whose
  // THEN values differ is still refused.
  substrait::Expression mixed;
  for (int column : {0, 2}) {
    auto* clause            = mixed.mutable_if_then()->add_ifs();
    *clause->mutable_if_()  = create_boolean_literal_expression(column == 0);
    *clause->mutable_then() = create_field_reference_expression(column);
  }
  EXPECT_THROW(std::ignore = parser->parse_relation(create_project_over_w(std::move(mixed))),
               std::invalid_argument);

  // INT32 against INT32: nothing to widen.
  std::vector<std::pair<substrait::Expression, substrait::Expression>> same;
  same.emplace_back(create_boolean_literal_expression(true), create_field_reference_expression(2));
  auto const [same_text, same_types] =
    parse_case(create_if_then_expression(std::move(same), create_literal_expression(0)));
  EXPECT_EQ(same_text.find("cast("), std::string::npos) << same_text;
  EXPECT_EQ(same_types, (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT32)}));
}
