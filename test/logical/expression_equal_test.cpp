/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <vector>

class ExpressionEqualTest : public ::testing::Test {
 protected:
  ExpressionEqualTest()
  {
    int32_literal_one  = std::make_shared<gqe::literal_expression<int32_t>>(1);
    int32_literal_two  = std::make_shared<gqe::literal_expression<int32_t>>(2);
    int64_literal_one  = std::make_shared<gqe::literal_expression<int64_t>>(1);
    bool_literal_true  = std::make_shared<gqe::literal_expression<bool>>(true);
    bool_literal_false = std::make_shared<gqe::literal_expression<bool>>(false);

    col_0 = std::make_shared<gqe::column_reference_expression>(0);
    col_1 = std::make_shared<gqe::column_reference_expression>(1);
    col_2 = std::make_shared<gqe::column_reference_expression>(2);
    col_3 = std::make_shared<gqe::column_reference_expression>(3);
  }

  template <typename T>
  void test_binary()
  {
    auto expr1 = std::make_unique<T>(col_0, col_1);
    auto expr2 = std::make_unique<T>(col_0, col_2);
    EXPECT_FALSE(*expr1 == *expr2);
    EXPECT_EQ(*expr1, *expr1->clone());
  }

  template <typename T>
  void test_unary()
  {
    auto expr1 = std::make_unique<T>(col_0);
    auto expr2 = std::make_unique<T>(col_1);
    EXPECT_FALSE(*expr1 == *expr2);
    EXPECT_EQ(*expr1, *expr1->clone());
  }

  std::shared_ptr<gqe::literal_expression<int32_t>> int32_literal_one;
  std::shared_ptr<gqe::literal_expression<int32_t>> int32_literal_two;
  std::shared_ptr<gqe::literal_expression<int64_t>> int64_literal_one;
  std::shared_ptr<gqe::literal_expression<bool>> bool_literal_true;
  std::shared_ptr<gqe::literal_expression<bool>> bool_literal_false;

  std::shared_ptr<gqe::column_reference_expression> col_0;
  std::shared_ptr<gqe::column_reference_expression> col_1;
  std::shared_ptr<gqe::column_reference_expression> col_2;
  std::shared_ptr<gqe::column_reference_expression> col_3;

  std::vector<std::shared_ptr<gqe::expression>> base_cols_0;
  std::vector<std::shared_ptr<gqe::expression>> base_cols_1;
};

TEST_F(ExpressionEqualTest, BinaryOp)
{
  test_binary<gqe::add_expression>();
  test_binary<gqe::subtract_expression>();
  test_binary<gqe::multiply_expression>();
  test_binary<gqe::divide_expression>();
  test_binary<gqe::logical_and_expression>();
  test_binary<gqe::logical_or_expression>();
  test_binary<gqe::equal_expression>();
  test_binary<gqe::nulls_equal_expression>();
  test_binary<gqe::not_equal_expression>();
  test_binary<gqe::less_expression>();
  test_binary<gqe::greater_expression>();
  test_binary<gqe::less_equal_expression>();
  test_binary<gqe::greater_equal_expression>();
}

TEST_F(ExpressionEqualTest, Cast)
{
  auto cast_expr1 =
    std::make_unique<gqe::cast_expression>(col_0, cudf::data_type(cudf::type_id::BOOL8));
  auto cast_expr2 =
    std::make_unique<gqe::cast_expression>(col_1, cudf::data_type(cudf::type_id::BOOL8));
  auto cast_expr3 =
    std::make_unique<gqe::cast_expression>(col_1, cudf::data_type(cudf::type_id::INT16));
  EXPECT_FALSE(*cast_expr1 == *cast_expr2);  // different input
  EXPECT_FALSE(*cast_expr2 == *cast_expr3);  // different cast output type
  EXPECT_EQ(*cast_expr1, *cast_expr1->clone());
}

TEST_F(ExpressionEqualTest, ColumnReference)
{
  EXPECT_FALSE(*col_0 == *col_1);  // different index
  // TODO: add different data_types
  EXPECT_EQ(*col_0, *col_0->clone());
}

TEST_F(ExpressionEqualTest, Literal)
{
  EXPECT_FALSE(*int32_literal_one == *int32_literal_two);  // different values
  EXPECT_FALSE(*int32_literal_one == *int64_literal_one);  // different types
  EXPECT_EQ(*int32_literal_one, *int32_literal_one->clone());
}

TEST_F(ExpressionEqualTest, IfThenElse)
{
  auto ite1     = std::make_unique<gqe::if_then_else_expression>(bool_literal_true, col_0, col_1);
  auto ite1_dup = std::make_unique<gqe::if_then_else_expression>(bool_literal_true, col_0, col_1);
  auto ite2 =
    std::make_unique<gqe::if_then_else_expression>(bool_literal_true, int32_literal_one, col_1);
  auto ite3 =
    std::make_unique<gqe::if_then_else_expression>(bool_literal_true, col_0, int32_literal_one);
  auto ite4 =
    std::make_unique<gqe::if_then_else_expression>(bool_literal_false, col_0, int32_literal_one);
  EXPECT_FALSE(*ite1 == *ite2);  // different then_expr
  EXPECT_FALSE(*ite1 == *ite3);  // different else_expr
  EXPECT_FALSE(*ite3 == *ite4);  // different if_expr
  EXPECT_EQ(*ite1, *ite1_dup);
  EXPECT_EQ(*ite1, *ite1->clone());
}

TEST_F(ExpressionEqualTest, InPredicateSubquery)
{
  base_cols_0.push_back(col_0);
  base_cols_1.push_back(col_1);
  auto inpred_expr1 = std::make_unique<gqe::in_predicate_expression>(base_cols_0, 0);  // {col_0}
  auto inpred_expr2 = std::make_unique<gqe::in_predicate_expression>(base_cols_1, 0);  // {col_1}
  base_cols_0.push_back(col_2);
  auto inpred_expr3 =
    std::make_unique<gqe::in_predicate_expression>(base_cols_0, 0);  // {col_0, col_2}
  base_cols_0.back() = col_3;
  auto inpred_expr4 =
    std::make_unique<gqe::in_predicate_expression>(base_cols_0, 0);  // {col_0, col_3}
  auto inpred_expr5 = std::make_unique<gqe::in_predicate_expression>(base_cols_0, 1);
  EXPECT_FALSE(*inpred_expr1 ==
               *inpred_expr2);  // different needles (same length) {col_0} vs {col_1}
  EXPECT_FALSE(*inpred_expr1 ==
               *inpred_expr3);  // different needles (different length) {col_0} vs {col_0, col_2}
  EXPECT_FALSE(*inpred_expr3 == *inpred_expr4);  // different needles (different non-first element)
                                                 // {col_0, col_2} vs {col_0, col_3}
  EXPECT_FALSE(*inpred_expr4 == *inpred_expr5);  // different haystack_relation_index
  EXPECT_EQ(*inpred_expr1, *inpred_expr1->clone());
  EXPECT_EQ(*inpred_expr3, *inpred_expr3->clone());
}

TEST_F(ExpressionEqualTest, DatepartScalarFunction)
{
  auto datepart_expr1 =
    std::make_unique<gqe::datepart_expression>(col_0, cudf::datetime::datetime_component::DAY);
  auto datepart_expr2 =
    std::make_unique<gqe::datepart_expression>(col_1, cudf::datetime::datetime_component::DAY);
  auto datepart_expr3 =
    std::make_unique<gqe::datepart_expression>(col_1, cudf::datetime::datetime_component::SECOND);

  EXPECT_FALSE(*datepart_expr1 == *datepart_expr2);  // different input
  EXPECT_FALSE(*datepart_expr2 == *datepart_expr3);  // different datepart
  EXPECT_EQ(*datepart_expr1, *datepart_expr1->clone());
  // F38b: DOW (Sunday = 0) and ISODOW are different expressions.
  auto const dow =
    gqe::datepart_expression(col_1, cudf::datetime::datetime_component::WEEKDAY, true);
  auto const isodow = gqe::datepart_expression(col_1, cudf::datetime::datetime_component::WEEKDAY);
  EXPECT_FALSE(dow == isodow);
  EXPECT_EQ(dow, *dow.clone());
  // F43d: the ISO WEEK and DAY are different expressions.
  auto const week =
    gqe::datepart_expression(col_1, cudf::datetime::datetime_component::DAY, false, true);
  auto const day = gqe::datepart_expression(col_1, cudf::datetime::datetime_component::DAY);
  EXPECT_FALSE(week == day);
  EXPECT_FALSE(day == week);
  EXPECT_EQ(week, *week.clone());
  // F43d: lower equals by its input, and differs from another scalar function.
  auto const lower_0 = gqe::lower_expression(col_0);
  auto const lower_1 = gqe::lower_expression(col_1);
  EXPECT_FALSE(lower_0 == lower_1);
  EXPECT_EQ(lower_0, *lower_0.clone());
  EXPECT_NO_THROW(EXPECT_FALSE(lower_1 == day));
  EXPECT_NO_THROW(EXPECT_FALSE(day == lower_1));
  // F38b r2 (Codex review-f38b-r1): a datepart and another scalar function (a ROUND) are unequal
  // in both directions, without std::bad_cast.
  auto const rounded = gqe::round_expression(col_1, 1);
  gqe::expression const& as_expression = rounded;
  EXPECT_NO_THROW(EXPECT_FALSE(dow == as_expression));
  EXPECT_NO_THROW(EXPECT_FALSE(as_expression == dow));
}

TEST_F(ExpressionEqualTest, LikeScalarFunction)
{
  auto like_expr1  = std::make_unique<gqe::like_expression>(col_0, "pattern1%", "", false);
  auto like_expr2  = std::make_unique<gqe::like_expression>(col_1, "pattern1%", "", false);
  auto like_expr3  = std::make_unique<gqe::like_expression>(col_1, "pattern2%", "", false);
  auto like_expr4  = std::make_unique<gqe::like_expression>(col_1, "pattern2%", "\\", false);
  auto ilike_expr1 = std::make_unique<gqe::like_expression>(col_0, "pattern1%", "", true);

  EXPECT_FALSE(*like_expr1 == *like_expr2);   // different input
  EXPECT_FALSE(*like_expr2 == *like_expr3);   // different pattern
  EXPECT_FALSE(*like_expr3 == *like_expr4);   // different escape character
  EXPECT_FALSE(*like_expr1 == *ilike_expr1);  // like vs ilike
  EXPECT_EQ(*like_expr1, *like_expr1->clone());
  EXPECT_EQ(*ilike_expr1, *ilike_expr1->clone());
}

TEST_F(ExpressionEqualTest, RoundScalarFunction)
{
  auto round_expr1 = std::make_unique<gqe::round_expression>(col_0, 1);
  auto round_expr2 = std::make_unique<gqe::round_expression>(col_1, 1);
  auto round_expr3 = std::make_unique<gqe::round_expression>(col_1, 10);

  EXPECT_FALSE(*round_expr1 == *round_expr2);  // different input
  EXPECT_FALSE(*round_expr2 == *round_expr3);  // different number of decimal points
  EXPECT_EQ(*round_expr1, *round_expr1->clone());
}

TEST_F(ExpressionEqualTest, DecimalScalarFunctions)
{
  using kind   = gqe::scalar_function_expression::function_kind;
  auto scale_0 = std::make_unique<gqe::decimal_function_expression>(
    kind::decimal_scale, std::vector<std::shared_ptr<gqe::expression>>{col_0}, 2);
  auto scale_1 = std::make_unique<gqe::decimal_function_expression>(
    kind::decimal_scale, std::vector<std::shared_ptr<gqe::expression>>{col_1}, 2);
  auto scale_3 = std::make_unique<gqe::decimal_function_expression>(
    kind::decimal_scale, std::vector<std::shared_ptr<gqe::expression>>{col_0}, 3);
  auto unscale = std::make_unique<gqe::decimal_function_expression>(
    kind::decimal_unscale, std::vector<std::shared_ptr<gqe::expression>>{col_0}, 2);
  auto checked = std::make_unique<gqe::decimal_function_expression>(
    kind::decimal_checked_sum, std::vector<std::shared_ptr<gqe::expression>>{col_0, col_1}, 2);

  EXPECT_FALSE(*scale_0 == *scale_1);  // different input
  EXPECT_FALSE(*scale_0 == *scale_3);  // different scale
  EXPECT_FALSE(*scale_0 == *unscale);  // different function
  EXPECT_FALSE(*scale_0 == *checked);
  EXPECT_EQ(*scale_0, *scale_0->clone());
  EXPECT_EQ(*checked, *checked->clone());
}

// F43c: margin_check compares its four inputs, literal and margin, tie_check only its input.
TEST_F(ExpressionEqualTest, StddevChecks)
{
  auto const check = [this](std::shared_ptr<gqe::expression> x,
                            std::shared_ptr<gqe::expression> n,
                            double c,
                            double m) {
    return std::make_unique<gqe::stddev_check_expression>(x, n, col_1, col_0, c, m);
  };
  auto const margin      = check(col_0, col_1, 2.0, 1e-9);
  auto const other_input = check(col_1, col_1, 2.0, 1e-9);
  auto const other_count = check(col_0, col_0, 2.0, 1e-9);
  auto const other_c     = check(col_0, col_1, -2.0, 1e-9);
  auto const other_m     = check(col_0, col_1, 2.0, 1e-8);
  auto const tie_0       = std::make_unique<gqe::stddev_check_expression>(col_0);
  auto const tie_1       = std::make_unique<gqe::stddev_check_expression>(col_1);

  EXPECT_FALSE(*margin == *other_input);
  EXPECT_FALSE(*margin == *other_count);
  EXPECT_FALSE(*margin == *other_c);
  EXPECT_FALSE(*margin == *other_m);
  EXPECT_FALSE(*margin == *tie_0);
  EXPECT_FALSE(*tie_0 == *tie_1);
  EXPECT_EQ(*margin, *margin->clone());
  EXPECT_EQ(*tie_0, *tie_0->clone());
  EXPECT_EQ(margin->to_string(),
            "margin_check(" + col_0->to_string() + ", " + col_1->to_string() + ", " +
              col_1->to_string() + ", " + col_0->to_string() + ", 2, 1.0000000000000001e-09)");
  // A margin below 2^-48 (twice the bound of an exact 0) or not below 1 is refused.
  EXPECT_THROW(std::ignore = check(col_0, col_1, 2.0, 0x1p-49), std::invalid_argument);
  EXPECT_THROW(std::ignore = check(col_0, col_1, 2.0, 1.0), std::invalid_argument);
  EXPECT_NO_THROW(std::ignore = check(col_0, col_1, 2.0, 0x1p-48));
}

TEST_F(ExpressionEqualTest, DecimalAverageAndRange)
{
  using kind   = gqe::scalar_function_expression::function_kind;
  using inputs = std::vector<std::shared_ptr<gqe::expression>>;
  auto average_2 =
    std::make_unique<gqe::decimal_function_expression>(kind::decimal_avg, inputs{col_0, col_1}, 2);
  auto average_3 =
    std::make_unique<gqe::decimal_function_expression>(kind::decimal_avg, inputs{col_0, col_1}, 3);
  auto swapped =
    std::make_unique<gqe::decimal_function_expression>(kind::decimal_avg, inputs{col_1, col_0}, 2);
  auto checked = std::make_unique<gqe::decimal_function_expression>(
    kind::decimal_checked_sum, inputs{col_0, col_1}, 2);
  auto range_a =
    std::make_unique<gqe::decimal_function_expression>(kind::decimal_range, inputs{col_0}, 100);
  auto range_b =
    std::make_unique<gqe::decimal_function_expression>(kind::decimal_range, inputs{col_0}, 1000);
  auto unscale =
    std::make_unique<gqe::decimal_function_expression>(kind::decimal_unscale, inputs{col_0}, 2);

  EXPECT_FALSE(*average_2 == *average_3);  // different scale
  EXPECT_FALSE(*average_2 == *swapped);    // different inputs
  EXPECT_FALSE(*average_2 == *checked);    // different function, same inputs and parameter
  EXPECT_FALSE(*range_a == *range_b);      // different limit
  EXPECT_FALSE(*range_a == *unscale);
  EXPECT_EQ(*average_2, *average_2->clone());
  // F33: date_add_days compares its day count and input.
  auto shift_5  = std::make_unique<gqe::date_add_days_expression>(col_0, 5);
  auto shift_6  = std::make_unique<gqe::date_add_days_expression>(col_0, 6);
  auto shift_1  = std::make_unique<gqe::date_add_days_expression>(col_1, 5);
  EXPECT_FALSE(*shift_5 == *shift_6);
  EXPECT_FALSE(*shift_5 == *shift_1);
  EXPECT_FALSE(*shift_5 == *range_a);
  EXPECT_EQ(*shift_5, *shift_5->clone());
  EXPECT_EQ(*range_a, *range_a->clone());
  // F43e: date_diff_days compares its inputs in order.
  auto const diff_01 = gqe::date_diff_days_expression(col_0, col_1);
  auto const diff_10 = gqe::date_diff_days_expression(col_1, col_0);
  EXPECT_FALSE(diff_01 == diff_10);
  EXPECT_EQ(diff_01, *diff_01.clone());
  EXPECT_NO_THROW(EXPECT_FALSE(diff_01 == *shift_5));
  EXPECT_NO_THROW(EXPECT_FALSE(*shift_5 == diff_01));
  EXPECT_THROW(std::ignore = gqe::date_diff_days_expression(col_0, nullptr), std::invalid_argument);
}

TEST_F(ExpressionEqualTest, SubstrScalarFunction)
{
  auto substr_expr1 = std::make_unique<gqe::substr_expression>(col_0, 0, 10);
  auto substr_expr2 = std::make_unique<gqe::substr_expression>(col_1, 0, 10);
  auto substr_expr3 = std::make_unique<gqe::substr_expression>(col_1, 5, 10);
  auto substr_expr4 = std::make_unique<gqe::substr_expression>(col_1, 5, 15);

  EXPECT_FALSE(*substr_expr1 == *substr_expr2);  // different input
  EXPECT_FALSE(*substr_expr2 == *substr_expr3);  // different start
  EXPECT_FALSE(*substr_expr3 == *substr_expr4);  // different length
  EXPECT_EQ(*substr_expr1, *substr_expr1->clone());
}

TEST_F(ExpressionEqualTest, UnaryOp) { test_unary<gqe::not_expression>(); }
