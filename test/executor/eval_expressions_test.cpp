/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include "../../src/executor/masked_ast.hpp"

#include "like_cases.hpp"

#include <gqe/executor/decimal_avg.hpp>
#include <gqe/executor/eval.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/query_context.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/debug_utilities.hpp>
#include <cudf_test/stream_checking_resource_adaptor.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cuda/std/chrono>
#include <cudf/ast/detail/expression_parser.hpp>
#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

// TODO - consider typed tests.

template <typename T>
using column_wrapper = cudf::test::fixed_width_column_wrapper<T>;

struct expression_optimization_params {
  bool use_ast_jit{false};
  bool filter_use_like_shift_and{false};
};

class EvalExpressionsTest : public ::testing::TestWithParam<expression_optimization_params> {
 protected:
  EvalExpressionsTest()
  {
    auto const test_params                        = GetParam();
    optimization_params.use_ast_jit               = test_params.use_ast_jit;
    optimization_params.filter_use_like_shift_and = test_params.filter_use_like_shift_and;
  }

  gqe::optimization_parameters optimization_params = gqe::make_optimization_parameters(true);
};

// Used for decimal tests, where columns can be fixed or decimal type.
template <template <typename> typename TWrapper, typename TData>
auto make_numeric_column_wrapper(std::initializer_list<TData> values, numeric::scale_type scale)
{
  using wrapper_type = TWrapper<TData>;
  if constexpr (std::is_same_v<wrapper_type, cudf::test::fixed_width_column_wrapper<TData>>) {
    std::vector<TData> scaled_values(values);
    for (auto& val : scaled_values) {
      val = static_cast<int>(val * pow(10.0, double(scale)));
    }
    return cudf::test::fixed_width_column_wrapper<TData>(scaled_values.begin(),
                                                         scaled_values.end());
  } else if constexpr (std::is_same_v<wrapper_type,
                                      cudf::test::fixed_point_column_wrapper<TData>>) {
    return cudf::test::fixed_point_column_wrapper<TData>(values, scale);
  } else {
    throw std::runtime_error("Unsupported column wrapper.");
  }
}

template <template <typename> typename ResultColType, typename ResultDataType>
void expect_columns_equal(cudf::column_view const& expected,
                          cudf::column_view const& evaluated,
                          float abs_error)
{
  cudf::data_type result_type = expected.type();

  auto diff_col =
    cudf::binary_operation(evaluated, expected, cudf::binary_operator::SUB, result_type);

  auto abs_diff_col = cudf::unary_operation(diff_col->view(), cudf::unary_operator::ABS);

  auto abs_err_col = make_numeric_column_wrapper<ResultColType, ResultDataType>(
    {ResultDataType(abs_error * pow(10, -result_type.scale())),
     ResultDataType(abs_error * pow(10, -result_type.scale())),
     ResultDataType(abs_error * pow(10, -result_type.scale())),
     ResultDataType(abs_error * pow(10, -result_type.scale()))},
    numeric::scale_type{result_type.scale()});

  auto comp_col = cudf::binary_operation(abs_diff_col->view(),
                                         abs_err_col,
                                         cudf::binary_operator::LESS_EQUAL,
                                         cudf::data_type(cudf::type_id::BOOL8));

  auto truth_col = column_wrapper<bool>{true, true, true, true};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(comp_col->view(), truth_col);
}

TEST_P(EvalExpressionsTest, ColumnReference)
{
  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0                                  = gqe::column_reference_expression(0);
  std::vector<gqe::expression const*> expressions = {&col_ref_0};

  auto const& expected = c_0;
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, LogicalBindingResolvesBareAndAstReferences)
{
  auto logical_3 = column_wrapper<int32_t>{30, 40, 50};
  auto logical_1 = column_wrapper<int32_t>{1, 2, 3};
  auto table     = cudf::table_view{{logical_3, logical_1}};
  std::vector<cudf::size_type> const physical_to_logical{3, 1};
  gqe::expression_binding const binding(physical_to_logical);
  gqe::expression_input const input(table, binding, table.num_rows());

  auto bare = gqe::column_reference_expression(1);
  auto sum  = gqe::add_expression(std::make_shared<gqe::column_reference_expression>(3),
                                 std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> const expressions{&bare, &sum};
  auto evaluated = gqe::evaluate_expressions(optimization_params, input, expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(logical_1, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>{31, 42, 53},
                                 evaluated.evaluated_result[1]);
}

TEST_P(EvalExpressionsTest, LogicalBindingResolvesFallbackReference)
{
  using days = cuda::std::chrono::days;
  auto dates =
    column_wrapper<cudf::timestamp_D>{cudf::timestamp_D{days{0}}, cudf::timestamp_D{days{19358}}};
  auto table = cudf::table_view{{dates}};
  std::vector<cudf::size_type> const physical_to_logical{4};
  gqe::expression_binding const binding(physical_to_logical);
  gqe::expression_input const input(table, binding, table.num_rows());
  auto expression = gqe::datepart_expression(std::make_shared<gqe::column_reference_expression>(4),
                                             cudf::datetime::datetime_component::YEAR);
  std::vector<gqe::expression const*> const expressions{&expression};

  auto evaluated = gqe::evaluate_expressions(optimization_params, input, expressions);

  // F38b r2: every date part is BIGINT (INT64) as in DuckDB 1.5.6.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>{1970, 2023},
                                 evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, LogicalBindingRejectsDuplicatesAndMissingReferences)
{
  auto first      = column_wrapper<int32_t>{1, 2};
  auto second     = column_wrapper<int32_t>{3, 4};
  auto table      = cudf::table_view{{first, second}};
  auto expression = gqe::column_reference_expression(2);
  std::vector<gqe::expression const*> const expressions{&expression};

  std::vector<cudf::size_type> const duplicate{0, 0};
  EXPECT_THROW(std::ignore = gqe::expression_binding(duplicate), std::invalid_argument);
  std::vector<cudf::size_type> const missing{0, 1};
  gqe::expression_binding const binding(missing);
  gqe::expression_input const missing_input(table, binding, table.num_rows());
  EXPECT_THROW(
    std::ignore = gqe::evaluate_expressions(optimization_params, missing_input, expressions),
    std::out_of_range);
}

// `round` computes DuckDB 1.5.6's round(DOUBLE, n) bit for bit: `round(x * 10^n) / 10^n`, so the
// binary value decides halves (2.675 * 100 is 267.5: 2.68; 1.005 * 100 is 100.49999999999999:
// 1.0), halves of negative values round away from zero, the input is kept where `x * 10^n`
// overflows (1.7e308) and for infinity, and with negative places infinity and NaN give 0. The
// expected values are DuckDB's.
TEST_P(EvalExpressionsTest, RoundFollowsDuckDB)
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  auto values   = column_wrapper<double>({2.675, 1.005, -2.5, 0.5, 0.0, 1.7e308, inf, -0.4, 1e300},
                                         {true, true, true, true, false, true, true, true, true});
  auto with_nan = column_wrapper<double>({2.675, -2.5, inf, nan, -0.4});
  struct round_case {
    cudf::column_view input;
    cudf::size_type places;
    cudf::test::fixed_width_column_wrapper<double> expected;
  };
  std::vector<round_case> cases;
  cases.push_back(
    {values,
     2,
     column_wrapper<double>({2.68, 1.0, -2.5, 0.5, 0.0, 1.7e308, inf, -0.4, 1e300},
                            {true, true, true, true, false, true, true, true, true})});
  cases.push_back(
    {values,
     0,
     column_wrapper<double>({3.0, 1.0, -3.0, 1.0, 0.0, 1.7e308, inf, -0.0, 1e300},
                            {true, true, true, true, false, true, true, true, true})});
  cases.push_back(
    {values,
     -1,
     column_wrapper<double>({0.0, 0.0, -0.0, 0.0, 0.0, 1.7e308, 0.0, -0.0, 1e300},
                            {true, true, true, true, false, true, true, true, true})});
  cases.push_back({with_nan, -1, column_wrapper<double>({0.0, -0.0, 0.0, 0.0, -0.0})});
  for (auto& [input, places, expected] : cases) {
    auto table = cudf::table_view{{input}};
    auto round =
      gqe::round_expression(std::make_shared<gqe::column_reference_expression>(0), places);
    std::vector<gqe::expression const*> const expressions{&round};
    auto evaluated =
      gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  }
}

/**
 * b094 r2 audit: GQE types `+`, `-` and `*` of two integers INT64 (`arithmetic_output_type`), and
 * the fallback path computes them in INT64. For two operands of one narrower type the evaluator
 * used cuDF's AST, which computes in the operands' C++ type (`decltype(a * b)`): an INT32 product
 * wrapped, and the column was INT32 where GQE declared INT64. The AST now widens both operands to
 * INT64 first, so every path gives the exact INT64 value (INT32 bounds and an INT16 product, which
 * cuDF promoted to INT32). b094 r3: INT32_MIN / -1, whose INT32 quotient does not exist, and an
 * INT8 sum beyond INT8.
 */
TEST_P(EvalExpressionsTest, NarrowIntegerArithmeticIsComputedInInt64)
{
  auto a = column_wrapper<int32_t>({1, 2, 3, std::numeric_limits<int32_t>::max(),
                                    std::numeric_limits<int32_t>::min(), -7},
                                   {true, true, true, true, true, false});
  auto b = column_wrapper<int32_t>({2000000000, 2000000000, 2000000000, 1, -1, 3});
  auto c = column_wrapper<int16_t>({30000, -30000, 2, 3, 4, 5});
  auto d = column_wrapper<int8_t>({120, -128, 127, -1, 0, 7});
  auto table = cudf::table_view{{a, b, c, d}};
  auto const col = [](cudf::size_type i) {
    return std::make_shared<gqe::column_reference_expression>(i);
  };
  auto product      = gqe::multiply_expression(col(0), col(1));
  auto sum          = gqe::add_expression(col(0), col(1));
  auto difference   = gqe::subtract_expression(col(0), col(1));
  auto by_literal   = gqe::multiply_expression(
    col(0), std::make_shared<gqe::literal_expression<int32_t>>(2000000000));
  auto int16_square = gqe::multiply_expression(col(2), col(2));
  auto quotient     = gqe::divide_expression(col(0), col(1));
  auto int8_sum     = gqe::add_expression(col(3), col(3));
  std::vector<gqe::expression const*> const expressions{
    &product, &sum, &difference, &by_literal, &int16_square, &quotient, &int8_sum};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  std::vector<bool> const valid{true, true, true, true, true, false};
  auto const int64 = [&](std::initializer_list<int64_t> values) {
    return column_wrapper<int64_t>(values, valid.begin());
  };
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    int64({2000000000LL, 4000000000LL, 6000000000LL, 2147483647LL, 2147483648LL, 0}),
    evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    int64({2000000001LL, 2000000002LL, 2000000003LL, 2147483648LL, -2147483649LL, 0}),
    evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    int64({-1999999999LL, -1999999998LL, -1999999997LL, 2147483646LL, -2147483647LL, 0}),
    evaluated.evaluated_result[2]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(int64({2000000000LL,
                                        4000000000LL,
                                        6000000000LL,
                                        4294967294000000000LL,
                                        -4294967296000000000LL,
                                        0}),
                                 evaluated.evaluated_result[3]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>({900000000LL, 900000000LL, 4LL, 9LL, 16LL, 25LL}),
    evaluated.evaluated_result[4]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(int64({0, 0, 0, 2147483647LL, 2147483648LL, 0}),
                                 evaluated.evaluated_result[5]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({240LL, -256LL, 254LL, -2LL, 0LL, 14LL}),
                                 evaluated.evaluated_result[6]);
}

// `round` over another type than DOUBLE fails loudly (DataFusion casts integers to DOUBLE).
TEST_P(EvalExpressionsTest, RoundOfANonDoubleFailsLoudly)
{
  auto values = column_wrapper<float>{2.675F};
  auto table  = cudf::table_view{{values}};
  auto round  = gqe::round_expression(std::make_shared<gqe::column_reference_expression>(0), 2);
  std::vector<gqe::expression const*> const expressions{&round};
  EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                 optimization_params, gqe::expression_input(table), expressions),
               std::logic_error);
}

// F16 (experiment/design/F16-DECIMAL-EXACT.md): `decimal_scale(x, s)` recovers the integer A of a
// DECIMAL(p, s) value stored as the FLOAT64 x = RN(A / 10^s), p <= 15, as round half away from zero
// of RN(x * 10^s). The inputs are the loader's doubles of the DECIMAL values: the extremes of
// DECIMAL(15, s), values near halves, zero, NULL and a negative value of scale 3.
TEST_P(EvalExpressionsTest, DecimalScaleRecoversTheScaledInteger)
{
  struct scale_case {
    std::int64_t scale;
    std::vector<std::int64_t> integers;
  };
  std::vector<scale_case> const cases{
    {2, {30, -10, 0, 20, 999'999'999'999'999, -999'999'999'999'999, 1, -1, 9'999'999}},
    {3, {-5, 5, 999'999'999'999'999, -500'000'000'000'001, 0}},
    {0, {999'999'999'999'999, -999'999'999'999'999, 7}},
    {15, {999'999'999'999'999, -999'999'999'999'999, 123'456'789'012'345, 1}}};
  for (auto const& [scale, integers] : cases) {
    std::vector<double> stored;
    std::vector<bool> valid;
    for (auto const integer : integers) {
      stored.push_back(static_cast<double>(integer) / std::pow(10.0, static_cast<double>(scale)));
      valid.push_back(true);
    }
    // A NULL row with a value whose product would not fit INT64.
    stored.push_back(1e300);
    valid.push_back(false);
    auto input = column_wrapper<double>(stored.begin(), stored.end(), valid.begin());
    std::vector<std::int64_t> expected_values(integers);
    expected_values.push_back(0);
    auto expected =
      column_wrapper<std::int64_t>(expected_values.begin(), expected_values.end(), valid.begin());
    auto table   = cudf::table_view{{input}};
    auto lowered = gqe::decimal_function_expression(
      gqe::scalar_function_expression::function_kind::decimal_scale,
      {std::make_shared<gqe::column_reference_expression>(0)},
      scale);
    std::vector<gqe::expression const*> const expressions{&lowered};
    auto evaluated =
      gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  }
}

// `decimal_scale` over another type than DOUBLE fails loudly in the evaluator.
TEST_P(EvalExpressionsTest, DecimalScaleOfANonDoubleFailsLoudly)
{
  auto integers = column_wrapper<int32_t>{3};
  auto table    = cudf::table_view{{integers}};
  auto lowered =
    gqe::decimal_function_expression(gqe::scalar_function_expression::function_kind::decimal_scale,
                                     {std::make_shared<gqe::column_reference_expression>(0)},
                                     2);
  std::vector<gqe::expression const*> const expressions{&lowered};
  EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                 optimization_params, gqe::expression_input(table), expressions),
               std::logic_error);
}

// A decimal function with a scale outside [0, 15], a negative count limit, another kind or arity
// is rejected when it is constructed (Codex F16 r1 #6: the evaluator never sees it).
TEST(EvalExpressionsTest, DecimalFunctionConstructorRejectsInvalidParameters)
{
  using kind      = gqe::scalar_function_expression::function_kind;
  auto column     = [] { return std::make_shared<gqe::column_reference_expression>(0); };
  using arguments = std::vector<std::shared_ptr<gqe::expression>>;
  EXPECT_THROW(gqe::decimal_function_expression(kind::decimal_scale, arguments{column()}, 16),
               std::invalid_argument);
  EXPECT_THROW(gqe::decimal_function_expression(kind::decimal_unscale, arguments{column()}, -1),
               std::invalid_argument);
  EXPECT_THROW(
    gqe::decimal_function_expression(kind::decimal_checked_sum, arguments{column(), column()}, -1),
    std::invalid_argument);
  EXPECT_THROW(
    gqe::decimal_function_expression(kind::decimal_scale, arguments{column(), column()}, 2),
    std::invalid_argument);
  EXPECT_THROW(gqe::decimal_function_expression(kind::decimal_checked_sum, arguments{column()}, 2),
               std::invalid_argument);
  EXPECT_THROW(gqe::decimal_function_expression(kind::round, arguments{column()}, 2),
               std::invalid_argument);
  EXPECT_NO_THROW(gqe::decimal_function_expression(kind::decimal_scale, arguments{column()}, 15));
}

// `decimal_unscale(k, s)` is the DOUBLE RN(k / 10^s), exact up to |k| = 2^53 (NULL stays NULL,
// even over a large placeholder value). Beyond 2^53 it throws instead of rounding.
TEST_P(EvalExpressionsTest, DecimalUnscaleIsExactUpTo2To53)
{
  constexpr std::int64_t limit = std::int64_t{1} << 53;
  auto values                  = column_wrapper<std::int64_t>(
    std::initializer_list<std::int64_t>{30, -10, 0, 20, limit, -limit, limit * 8},
    {true, true, true, true, true, true, false});
  auto table    = cudf::table_view{{values}};
  auto unscaled = gqe::decimal_function_expression(
    gqe::scalar_function_expression::function_kind::decimal_unscale,
    {std::make_shared<gqe::column_reference_expression>(0)},
    2);
  std::vector<gqe::expression const*> const expressions{&unscaled};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<double>({0.3,
                            -0.1,
                            0.0,
                            0.2,
                            static_cast<double>(limit) / 100.0,
                            -static_cast<double>(limit) / 100.0,
                            0.0},
                           {true, true, true, true, true, true, false}),
    evaluated.evaluated_result[0]);

  for (auto const beyond : {limit + 1, -limit - 1, std::numeric_limits<std::int64_t>::min()}) {
    auto large       = column_wrapper<std::int64_t>{std::int64_t{0}, beyond};
    auto large_table = cudf::table_view{{large}};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(large_table), expressions),
                 std::overflow_error)
      << beyond;
  }
}

// `decimal_checked_sum(sum, count, L)` returns the INT64 sum while every group has count <= L, and
// throws for count = L + 1 (L = floor((2^62 - 1) / B); 4611 for DECIMAL(15, s)). NULL sums stay
// NULL.
TEST_P(EvalExpressionsTest, DecimalCheckedSumFailsAboveItsCount)
{
  constexpr std::int64_t limit = 4611;
  auto sums                    = column_wrapper<std::int64_t>({5, -7, 0}, {true, true, false});
  auto counts   = column_wrapper<std::int64_t>{limit, std::int64_t{1}, std::int64_t{0}};
  auto too_many = column_wrapper<std::int64_t>{limit, limit + 1, std::int64_t{0}};
  auto checked  = gqe::decimal_function_expression(
    gqe::scalar_function_expression::function_kind::decimal_checked_sum,
    {std::make_shared<gqe::column_reference_expression>(0),
      std::make_shared<gqe::column_reference_expression>(1)},
    limit);
  std::vector<gqe::expression const*> const expressions{&checked};
  auto table = cudf::table_view{{sums, counts}};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<std::int64_t>({5, -7, 0}, {true, true, false}),
                                 evaluated.evaluated_result[0]);
  auto failing = cudf::table_view{{sums, too_many}};
  EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                 optimization_params, gqe::expression_input(failing), expressions),
               std::overflow_error);
}

// F43c `margin_check(x, n, mean, sd; c, m)`: x unchanged (NULL stays NULL) while every non-NULL x
// satisfies |x - c| > m * |c|; it throws for an x at the bound (2 + 2^-29 against c = 2 and
// m = 2^-30, all exact), inside it (both signs of c) or NaN.
TEST_P(EvalExpressionsTest, MarginCheckFailsWithinTheMarginOfItsLiteral)
{
  // The evaluation owns its result columns: the caller keeps it while it reads them. Every group
  // has 4 rows, mean 5 and sd 2 (bound about 1e-14).
  auto const run = [this](cudf::column_view const& values, double literal, double margin) {
    auto const check = gqe::stddev_check_expression(
      std::make_shared<gqe::column_reference_expression>(0),
      std::make_shared<gqe::column_reference_expression>(1),
      std::make_shared<gqe::column_reference_expression>(2),
      std::make_shared<gqe::column_reference_expression>(3),
      literal,
      margin);
    std::vector<gqe::expression const*> const expressions{&check};
    auto const size = static_cast<std::size_t>(values.size());
    std::vector<std::int64_t> const counts(size, 4);
    std::vector<double> const fives(size, 5.0);
    std::vector<double> const twos(size, 2.0);
    auto rows        = column_wrapper<std::int64_t>(counts.begin(), counts.end());
    auto means       = column_wrapper<double>(fives.begin(), fives.end());
    auto sds         = column_wrapper<double>(twos.begin(), twos.end());
    auto const table = cudf::table_view{{values, rows, means, sds}};
    return gqe::evaluate_expressions(
      optimization_params, gqe::expression_input(table), expressions);
  };
  // 2 * 1e-9 = 2e-9: 2 +- 3e-9 is outside, 2 +- 1.9e-9 inside.
  auto outside = column_wrapper<double>({1.999999997, 2.000000003, 0.0, 1e300, -2.0},
                                        {true, true, true, true, false});
  {
    auto const evaluated = run(outside, 2.0, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(outside, evaluated.evaluated_result[0]);
  }
  auto negative = column_wrapper<double>({-1.999999997, -2.000000003, 2.0});
  {
    auto const evaluated = run(negative, -2.0, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(negative, evaluated.evaluated_result[0]);
  }
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  for (double const inside : {2.0, 2.0000000019, 1.9999999981, nan}) {
    auto values = column_wrapper<double>({1.0, inside});
    EXPECT_THROW(std::ignore = run(values, 2.0, 1e-9), std::domain_error) << inside;
  }
  auto values = column_wrapper<double>({-2.0000000019});
  EXPECT_THROW(std::ignore = run(values, -2.0, 1e-9), std::domain_error);
  // Exactly at the margin: |x - c| = m * |c| = 2^-29 fails, twice that passes.
  auto at = column_wrapper<double>({2.0 + 0x1p-29});
  EXPECT_THROW(std::ignore = run(at, 2.0, 0x1p-30), std::domain_error);
  auto beyond = column_wrapper<double>({2.0 + 0x1p-28, 2.0 - 0x1p-28});
  {
    auto const evaluated = run(beyond, 2.0, 0x1p-30);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(beyond, evaluated.evaluated_result[0]);
  }
  // Only DOUBLE inputs.
  auto integers = column_wrapper<std::int64_t>({1, 2});
  EXPECT_ANY_THROW(std::ignore = run(integers, 5.0, 1e-9));
}

// F43c `margin_check`'s error bound B = (8 n kappa + 16) u + 2 n^2 kappa^2 u^2, kappa^2 = 1 +
// n mean^2 / ((n - 1) sd^2), u = 2^-53 (gqe-cli `stddev_checks::error_bound`, the same order of
// operations): it throws where a non-NULL x has B > m / 2 or n >= 2^22; B exactly m / 2 passes,
// the next smaller m fails; an sd of 0, a single row and NULL n, mean or sd skip the bound; a
// NULL x skips every check.
TEST_P(EvalExpressionsTest, MarginCheckFailsAboveItsErrorBound)
{
  auto const run = [this](cudf::column_view const& values,
                          cudf::column_view const& rows,
                          cudf::column_view const& means,
                          cudf::column_view const& sds,
                          double margin) {
    auto const check =
      gqe::stddev_check_expression(std::make_shared<gqe::column_reference_expression>(0),
                                   std::make_shared<gqe::column_reference_expression>(1),
                                   std::make_shared<gqe::column_reference_expression>(2),
                                   std::make_shared<gqe::column_reference_expression>(3),
                                   2.0,
                                   margin);
    std::vector<gqe::expression const*> const expressions{&check};
    auto const table = cudf::table_view{{values, rows, means, sds}};
    return gqe::evaluate_expressions(
      optimization_params, gqe::expression_input(table), expressions);
  };
  auto const bound = [](double n, double mean, double sd) {
    double const u      = 0x1p-53;
    double const kappa2 = 1.0 + n * mean * mean / ((n - 1.0) * sd * sd);
    return (8.0 * n * std::sqrt(kappa2) + 16.0) * u + 2.0 * n * n * kappa2 * u * u;
  };
  // query_5's groups: 5 rows, coefficient near 1 (kappa 1.5): B about 8.4e-15.
  auto values = column_wrapper<double>({10.0, 3.0}, {true, false});
  {
    auto rows      = column_wrapper<std::int64_t>({5, 1 << 30});
    auto means     = column_wrapper<double>({1.0, 1e9});
    auto sds       = column_wrapper<double>({1.0, 1.0});
    auto evaluated = run(values, rows, means, sds, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
  }
  // The worst of query_5's 6.12 million groups (5 rows, mean 879.67, sd 0.577, kappa 1.7e3): B
  // about 7.6e-12, 66 times below m / 2.
  {
    auto rows      = column_wrapper<std::int64_t>({5, 5});
    auto means     = column_wrapper<double>({879.6666666666666, 879.6666666666666});
    auto sds       = column_wrapper<double>({0.5773502691896257, 0.5773502691896257});
    auto evaluated = run(values, rows, means, sds, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
    EXPECT_THROW(std::ignore = run(values, rows, means, sds, 1e-11), std::domain_error);
  }
  // Exactly at the bound: 5 rows of mean 1000 and sd 0.5 (B about 2.0e-11).
  {
    double const at = 2.0 * bound(5.0, 1000.0, 0.5);
    auto rows       = column_wrapper<std::int64_t>({5, 5});
    auto means      = column_wrapper<double>({1000.0, 1000.0});
    auto sds        = column_wrapper<double>({0.5, 0.5});
    auto evaluated  = run(values, rows, means, sds, at);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
    EXPECT_THROW(std::ignore = run(values, rows, means, sds, std::nextafter(at, 0.0)),
                 std::domain_error);
  }
  // kappa about 1e6 over 4 rows: B about 3.5e-9 > 5e-10; an sd of 0 or NULL skips the bound.
  {
    auto rows  = column_wrapper<std::int64_t>({4, 4});
    auto means = column_wrapper<double>({1e6, 1e6});
    auto ill   = column_wrapper<double>({1.0, 1.0});
    EXPECT_THROW(std::ignore = run(values, rows, means, ill, 1e-9), std::domain_error);
    auto exact     = column_wrapper<double>({0.0, 1.0});
    auto evaluated = run(values, rows, means, exact, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
    auto unknown = column_wrapper<double>({0.0, 0.0}, {false, true});
    evaluated    = run(values, rows, means, unknown, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
  }
  // 2^22 rows fail, 2^22 - 1 pass (at a margin that admits their bound), a NULL count skips.
  {
    auto means = column_wrapper<double>({0.0, 0.0});
    auto sds   = column_wrapper<double>({1.0, 1.0});
    auto many  = column_wrapper<std::int64_t>({1 << 22, 1});
    EXPECT_THROW(std::ignore = run(values, many, means, sds, 0.5), std::domain_error);
    auto fewer     = column_wrapper<std::int64_t>({(1 << 22) - 1, 1});
    auto evaluated = run(values, fewer, means, sds, 0.5);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
    auto unknown = column_wrapper<std::int64_t>({0, 1}, {false, true});
    evaluated    = run(values, unknown, means, sds, 1e-9);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
  }
}

// F43c `tie_check(n)`: n unchanged (NULL stays NULL) while no n exceeds 1.
TEST_P(EvalExpressionsTest, TieCheckFailsAboveOne)
{
  auto const check =
    gqe::stddev_check_expression(std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> const expressions{&check};
  auto counts = column_wrapper<std::int64_t>({1, 1, 0}, {true, true, false});
  auto table  = cudf::table_view{{counts}};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(counts, evaluated.evaluated_result[0]);
  auto ties       = column_wrapper<std::int64_t>({1, 2, 1});
  auto ties_table = cudf::table_view{{ties}};
  EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                 optimization_params, gqe::expression_input(ties_table), expressions),
               std::domain_error);
}

// F22a (experiment/design/F22-DECIMAL-RANK.md): DuckDB 1.5.6 averages a DECIMAL(p, s) as
// `(double)((long double)S / (long double)(N * 10^s))` over the exact sum S of the scaled
// integers: on x86-64 an x87 division rounded to 64 bits, then rounded to 53 bits. These pairs are
// DuckDB AVGs of DECIMAL(7, 2) groups (S cents, N rows) whose value is not the correctly rounded
// S / (100 N) (DuckDB 1.5.6 confirmed).
struct duckdb_average {
  std::int64_t sum;
  std::int64_t count;
  double average;
};
constexpr std::array<duckdb_average, 28> duckdb_averages{{
  {-40409529606,
   4271,
   -0x1.7195be30c088cp+16},  // -94613.7429313978, correctly rounded -94613.74293139779
  {14950139031,
   4203,
   0x1.15e452dfb384ap+15},  // 35570.161862955036, correctly rounded 35570.16186295503
  {-1669338695,
   3822,
   -0x1.10fb5b7124c92p+12},  // -4367.70982469911, correctly rounded -4367.709824699111
  {7839773484,
   2409,
   0x1.fc7ebc73a302ep+14},  // 32543.684034869242, correctly rounded 32543.68403486924
  {-4744692195,
   1163,
   -0x1.3eba04d215384p+15},  // -40797.00941530525, correctly rounded -40797.00941530524
  {-8567882584,
   2467,
   -0x1.0f53ee8891be2p+15},  // -34729.96588569113, correctly rounded -34729.96588569112
  {-23859593371,
   3508,
   -0x1.09aecdead1c62p+16},  // -68014.80436431014, correctly rounded -68014.80436431016
  {28032676509,
   2852,
   0x1.7ff34ac78b26ep+16},  // 98291.29210729312, correctly rounded 98291.29210729313
  {4954861437,
   1570,
   0x1.ed1e8208f2d68p+14},  // 31559.626987261145, correctly rounded 31559.62698726115
  {10024432496,
   3647,
   0x1.ad7b29794c996p+14},  // 27486.790501782285, correctly rounded 27486.79050178229
  {-10483756052,
   3940,
   -0x1.9fc21253fa782p+14},  // -26608.517898477156, correctly rounded -26608.51789847716
  {2930914648,
   457,
   0x1.f50b99772eceep+15},  // 64133.79973741794, correctly rounded 64133.79973741795
  {5198131527,
   4138,
   0x1.888f88db4fab0p+13},  // 12561.941824552923, correctly rounded 12561.941824552925
  {-13120096608,
   2020,
   -0x1.fb6df2554938ap+15},  // -64950.9733069307, correctly rounded -64950.97330693069
  {-26042781268,
   2875,
   -0x1.61d79646e2bf6p+16},  // -90583.58701913044, correctly rounded -90583.58701913043
  {25279992576,
   3294,
   0x1.2bc9935538af0p+16},  // 76745.57551912568, correctly rounded 76745.57551912569
  {3999044390,
   447,
   0x1.5d78148f67e3ap+16},  // 89464.08031319911, correctly rounded 89464.0803131991
  {16263007769,
   2104,
   0x1.2defaa0fa6ea8p+16},  // 77295.6643013308, correctly rounded 77295.66430133079
  {4607582422,
   4641,
   0x1.363ff5819a5bep+13},  // 9927.994876104287, correctly rounded 9927.994876104289
  {9134345302,
   3393,
   0x1.a4a496e7aa81cp+14},  // 26921.14736811082, correctly rounded 26921.147368110815
  {-5943474960,
   2459,
   -0x1.79a92ba9a1edcp+14},  // -24170.292639284264, correctly rounded -24170.29263928426
  {85774887,
   3340,
   0x1.00cfa03f2e712p+8},  // 256.8110389221557, correctly rounded 256.81103892215566
  {-19671167303,
   2412,
   -0x1.3e936b84d929ap+16},  // -81555.41999585406, correctly rounded -81555.41999585407
  {7769258319,
   4061,
   0x1.2aed917a64b20p+14},  // 19131.392068456043, correctly rounded 19131.392068456047
  {-20011919859,
   2116,
   -0x1.716e4a5adcf1ap+16},  // -94574.2904489603, correctly rounded -94574.29044896031
  {26269098050,
   3635,
   0x1.1a4b1eabb3182p+16},  // 72267.11980742778, correctly rounded 72267.11980742779
  {-1300239218,
   206,
   -0x1.ed1cd1395d278p+15},  // -63118.4086407767, correctly rounded -63118.408640776695
  {-19493301527,
   4658,
   -0x1.46f229077cd62p+15},  // -41849.08013525118, correctly rounded -41849.080135251184
}};

/**
 * @brief The x87 model of DuckDB's AVG on the host: `long double` is the x87 80-bit format with a
 * 64-bit significand on x86-64 Linux (numpy.longdouble is the same C type). nullopt elsewhere
 * (aarch64: binary128), where the host is no oracle.
 */
std::optional<double> host_average(std::int64_t sum, std::int64_t divisor)
{
  if constexpr (std::numeric_limits<long double>::digits != 64) {
    return std::nullopt;
  } else {
    return static_cast<double>(static_cast<long double>(sum) / static_cast<long double>(divisor));
  }
}

/**
 * @brief `count` (sum, divisor) pairs with |sum| <= 2^62 and 0 < divisor < 2^53 from a fixed seed:
 * sums of uniform bit lengths, and sums whose quotient lies within one unit of a midpoint between
 * two DOUBLEs (where rounding to 64 bits first can move the result).
 */
std::vector<std::pair<std::int64_t, std::int64_t>> average_pairs(std::size_t count,
                                                                 std::uint64_t seed)
{
  std::mt19937_64 random(seed);
  // Uniform in [0, bound).
  auto below = [&](std::uint64_t bound) {
    return std::uniform_int_distribution<std::uint64_t>(0, bound - 1)(random);
  };
  constexpr std::int64_t sum_limit     = std::int64_t{1} << 62;
  constexpr std::int64_t divisor_limit = std::int64_t{1} << 53;
  std::vector<std::pair<std::int64_t, std::int64_t>> pairs;
  while (pairs.size() < count) {
    // A divisor of a uniform bit length in [1, 53].
    auto const width           = 1 + below(53);
    std::int64_t const divisor = static_cast<std::int64_t>(
      std::min<std::uint64_t>(below(std::uint64_t{1} << width) + 1, divisor_limit - 1));
    std::int64_t sum = 0;
    if (below(2) == 0) {
      sum = static_cast<std::int64_t>(below((std::uint64_t{1} << below(63)) + 1));
    } else {
      // A midpoint m = (2M + 1) * 2^(e - 1) between two DOUBLEs, M a 53-bit significand: the
      // nearest sum to m * divisor, then -1, 0 or +1.
      int const room         = 62 - (64 - __builtin_clzll(static_cast<std::uint64_t>(divisor)));
      int const e            = static_cast<int>(below(static_cast<std::uint64_t>(room + 40))) - 92;
      auto const significand = (std::uint64_t{1} << 52) | below(std::uint64_t{1} << 52);
      __int128 const scaled  = static_cast<__int128>(2 * significand + 1) * divisor;
      int const shift        = 1 - e;  // m * divisor = scaled * 2^(e - 1)
      __int128 const rounded = shift <= 0
                                 ? scaled << -shift
                                 : (scaled + (static_cast<__int128>(1) << (shift - 1))) >> shift;
      if (rounded > sum_limit - 1) { continue; }
      sum = static_cast<std::int64_t>(rounded) + static_cast<std::int64_t>(below(3)) - 1;
    }
    if (sum > sum_limit) { continue; }
    if (below(2) == 0) { sum = -sum; }
    pairs.emplace_back(sum, divisor);
  }
  return pairs;
}

// The host function of the kernel: DuckDB's 28 values, and the host x87 division over a million
// seeded pairs (x86-64 only).
TEST(DecimalAverageTest, HostFunctionRoundsLikeDuckDB)
{
  for (auto const& [sum, count, average] : duckdb_averages) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(gqe::duckdb_average(sum, count * 100)),
              std::bit_cast<std::uint64_t>(average))
      << sum << " / " << count;
  }
  EXPECT_EQ(std::bit_cast<std::uint64_t>(gqe::duckdb_average(0, 7)), std::uint64_t{0});
  if (!host_average(1, 3).has_value()) { GTEST_SKIP() << "long double is not the x87 format"; }
  std::size_t double_rounded = 0;
  for (auto const& [sum, divisor] : average_pairs(1'000'000, 22)) {
    auto const expected = *host_average(sum, divisor);
    ASSERT_EQ(std::bit_cast<std::uint64_t>(gqe::duckdb_average(sum, divisor)),
              std::bit_cast<std::uint64_t>(expected))
      << sum << " / " << divisor;
    // The correctly rounded quotient (|sum|, divisor < 2^53 here: one IEEE division).
    if (sum < (std::int64_t{1} << 53) && sum > -(std::int64_t{1} << 53) &&
        static_cast<double>(sum) / static_cast<double>(divisor) != expected) {
      ++double_rounded;
    }
  }
  // Not a property of the function, a property of the sample: it reaches double roundings.
  EXPECT_GT(double_rounded, 0u);
}

// `decimal_avg(sum, count, s)` on the GPU: DuckDB's 28 values, 10^5 seeded pairs against the host
// x87 division (x86-64 only), NULL for a NULL sum, +0.0 for a zero sum (never -0.0), and the
// extremes |S| = 2^62 and N * 10^s = 2^53 - 1.
TEST_P(EvalExpressionsTest, DecimalAvgRoundsLikeDuckDB)
{
  using kind = gqe::scalar_function_expression::function_kind;
  auto average =
    gqe::decimal_function_expression(kind::decimal_avg,
                                     {std::make_shared<gqe::column_reference_expression>(0),
                                      std::make_shared<gqe::column_reference_expression>(1)},
                                     2);
  std::vector<gqe::expression const*> const expressions{&average};

  std::vector<std::int64_t> sums;
  std::vector<std::int64_t> counts;
  std::vector<double> expected;
  std::vector<bool> valid;
  for (auto const& [sum, count, value] : duckdb_averages) {
    sums.push_back(sum);
    counts.push_back(count);
    expected.push_back(value);
    valid.push_back(true);
  }
  constexpr std::int64_t sum_limit = std::int64_t{1} << 62;
  constexpr std::int64_t count_max = ((std::int64_t{1} << 53) - 1) / 100;
  std::vector<std::pair<std::int64_t, std::int64_t>> const extremes{
    {0, 3}, {sum_limit, 1}, {-sum_limit, count_max}, {1, count_max}, {-1, 1}};
  for (auto const& [sum, count] : extremes) {
    sums.push_back(sum);
    counts.push_back(count);
    expected.push_back(gqe::duckdb_average(sum, count * 100));
    valid.push_back(true);
  }
  // A NULL sum (all its values NULL) over a count of 0.
  sums.push_back(12345);
  counts.push_back(0);
  expected.push_back(0.0);
  valid.push_back(false);
  auto sum_column   = column_wrapper<std::int64_t>(sums.begin(), sums.end(), valid.begin());
  auto count_column = column_wrapper<std::int64_t>(counts.begin(), counts.end());
  auto table        = cudf::table_view{{sum_column, count_column}};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<double>(expected.begin(), expected.end(), valid.begin()),
    evaluated.evaluated_result[0]);
  // +0.0, not -0.0: bitwise.
  auto const host = cudf::test::to_host<double>(evaluated.evaluated_result[0]).first;
  EXPECT_EQ(std::bit_cast<std::uint64_t>(host[duckdb_averages.size()]), std::uint64_t{0});

  if (!host_average(1, 3).has_value()) { GTEST_SKIP() << "long double is not the x87 format"; }
  // Scale 0 (the divisor is the count) over 10^5 seeded pairs.
  auto plain =
    gqe::decimal_function_expression(kind::decimal_avg,
                                     {std::make_shared<gqe::column_reference_expression>(0),
                                      std::make_shared<gqe::column_reference_expression>(1)},
                                     0);
  std::vector<gqe::expression const*> const plain_expressions{&plain};
  std::vector<std::int64_t> random_sums;
  std::vector<std::int64_t> random_counts;
  std::vector<std::uint64_t> random_expected;
  for (auto const& [sum, divisor] : average_pairs(100'000, 48)) {
    random_sums.push_back(sum);
    random_counts.push_back(divisor);
    random_expected.push_back(std::bit_cast<std::uint64_t>(*host_average(sum, divisor)));
  }
  auto random_sum_column = column_wrapper<std::int64_t>(random_sums.begin(), random_sums.end());
  auto random_count_column =
    column_wrapper<std::int64_t>(random_counts.begin(), random_counts.end());
  auto random_table     = cudf::table_view{{random_sum_column, random_count_column}};
  auto random_evaluated = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(random_table), plain_expressions);
  auto const values =
    cudf::test::to_host<double>(random_evaluated.evaluated_result[0]).first;
  ASSERT_EQ(values.size(), random_expected.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    ASSERT_EQ(std::bit_cast<std::uint64_t>(values[i]), random_expected[i])
      << random_sums[i] << " / " << random_counts[i];
  }
}

// Outside the exact range `decimal_avg` fails loudly: |S| > 2^62, N * 10^s >= 2^53, a negative
// count, and a non-NULL sum over a count of 0. NULL rows are not checked.
TEST_P(EvalExpressionsTest, DecimalAvgFailsOutsideItsRange)
{
  using kind = gqe::scalar_function_expression::function_kind;
  auto average =
    gqe::decimal_function_expression(kind::decimal_avg,
                                     {std::make_shared<gqe::column_reference_expression>(0),
                                      std::make_shared<gqe::column_reference_expression>(1)},
                                     2);
  std::vector<gqe::expression const*> const expressions{&average};
  constexpr std::int64_t sum_limit = std::int64_t{1} << 62;
  constexpr std::int64_t count_max = ((std::int64_t{1} << 53) - 1) / 100;
  std::vector<std::pair<std::int64_t, std::int64_t>> const outside{
    {sum_limit + 1, 1},
    {-sum_limit - 1, 1},
    {std::numeric_limits<std::int64_t>::min(), 1},
    {1, count_max + 1},
    {1, std::numeric_limits<std::int64_t>::max()},
    {1, -1},
    {1, 0}};
  for (auto const& [sum, count] : outside) {
    auto sums   = column_wrapper<std::int64_t>{std::int64_t{5}, sum};
    auto counts = column_wrapper<std::int64_t>{std::int64_t{1}, count};
    auto table  = cudf::table_view{{sums, counts}};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(table), expressions),
                 std::overflow_error)
      << sum << " / " << count;
  }
  // The same values in NULL rows pass.
  auto sums   = column_wrapper<std::int64_t>({std::int64_t{5}, sum_limit + 1, std::int64_t{1}},
                                             {true, false, false});
  auto counts = column_wrapper<std::int64_t>{std::int64_t{1}, std::int64_t{1}, count_max + 1};
  auto table  = cudf::table_view{{sums, counts}};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<double>({0.05, 0.0, 0.0}, {true, false, false}),
                                 evaluated.evaluated_result[0]);
}

// `decimal_range(k, L)` returns k while |k| < L (DuckDB's CAST to DECIMAL(p, t) of a value of
// scale s has L = 10^(p - t + s)) and fails loudly at |k| >= L; NULL rows are not checked.
TEST_P(EvalExpressionsTest, DecimalRangeChecksTheCastPrecision)
{
  constexpr std::int64_t limit = 100'000'000'000;  // 10^11: an INTEGER sum to DECIMAL(15, 4)
  auto range =
    gqe::decimal_function_expression(gqe::scalar_function_expression::function_kind::decimal_range,
                                     {std::make_shared<gqe::column_reference_expression>(0)},
                                     limit);
  std::vector<gqe::expression const*> const expressions{&range};
  auto values = column_wrapper<std::int64_t>({limit - 1, -(limit - 1), std::int64_t{0}, limit * 9},
                                             {true, true, true, false});
  auto table  = cudf::table_view{{values}};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(values, evaluated.evaluated_result[0]);
  for (auto const beyond : {limit, -limit, std::numeric_limits<std::int64_t>::min()}) {
    auto large       = column_wrapper<std::int64_t>{std::int64_t{0}, beyond};
    auto large_table = cudf::table_view{{large}};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(large_table), expressions),
                 std::overflow_error)
      << beyond;
  }
}

// F33: `date_add_days(d, n)` is DuckDB's DATE + INTEGER: d + n days, NULLs stay NULL, also when
// nested over a shifted DATE and in a comparison; DuckDB's last finite days (+-2147483646) are
// reached exactly, and one day beyond, an infinity (+-2147483647) or a value whose shift leaves the
// range fails with "Date out of range" (std::overflow_error). An all-NULL and an empty input pass.
TEST_P(EvalExpressionsTest, DateAddDaysShiftsWithinDuckDBsRange)
{
  using days     = cuda::std::chrono::days;
  auto const day = [](std::int32_t d) { return cudf::timestamp_D{days{d}}; };
  constexpr std::int32_t last = 2'147'483'646;
  auto plus_five  = gqe::date_add_days_expression(
    std::make_shared<gqe::column_reference_expression>(0), 5);
  auto minus_five = gqe::date_add_days_expression(
    std::make_shared<gqe::column_reference_expression>(0), -5);
  auto twice      = gqe::date_add_days_expression(
    std::make_shared<gqe::date_add_days_expression>(
      std::make_shared<gqe::column_reference_expression>(0), 106'751),
    -106'751);
  auto later      = gqe::greater_expression(
    std::make_shared<gqe::date_add_days_expression>(
      std::make_shared<gqe::column_reference_expression>(0), 30),
    std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> const expressions{&plus_five, &minus_five, &twice, &later};
  // 1995-01-31, NULL, 1969-12-28, 1996-02-27
  auto dates = column_wrapper<cudf::timestamp_D>({day(9161), day(0), day(-4), day(9553)},
                                                 {true, false, true, true});
  auto bound = column_wrapper<cudf::timestamp_D>{day(9191), day(0), day(26), day(9583)};
  auto table = cudf::table_view{{dates, bound}};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<cudf::timestamp_D>({day(9166), day(0), day(1), day(9558)},
                                      {true, false, true, true}),
    evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<cudf::timestamp_D>({day(9156), day(0), day(-9), day(9548)},
                                      {true, false, true, true}),
    evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(dates, evaluated.evaluated_result[2]);
  // d + 30 > bound with d + 30 = 1995-03-02, NULL, 1970-01-27, 1996-03-27: equal bounds (the
  // first evaluation) are false; here the bounds are one day earlier (true), equal (false) and one
  // day later (false).
  auto bound_early = column_wrapper<cudf::timestamp_D>{day(9190), day(0), day(26), day(9584)};
  auto early_table = cudf::table_view{{dates, bound_early}};
  std::vector<gqe::expression const*> const compare_only{&later};
  auto compared = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(early_table), compare_only);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::test::fixed_width_column_wrapper<bool>({true, false, false, false},
                                                 {true, false, true, true}),
    compared.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::test::fixed_width_column_wrapper<bool>({false, false, false, false},
                                                 {true, false, true, true}),
    evaluated.evaluated_result[3]);

  // The range ends are reached exactly.
  auto ends       = column_wrapper<cudf::timestamp_D>{day(last - 5), day(-last + 5)};
  auto ends_table = cudf::table_view{{ends}};
  auto shift_up   = gqe::date_add_days_expression(
    std::make_shared<gqe::column_reference_expression>(0), 5);
  auto shift_down = gqe::date_add_days_expression(
    std::make_shared<gqe::column_reference_expression>(0), -5);
  std::vector<gqe::expression const*> const up_only{&shift_up};
  std::vector<gqe::expression const*> const down_only{&shift_down};
  auto up_and_down = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(ends_table), up_only);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<cudf::timestamp_D>{day(last), day(-last + 10)},
                                 up_and_down.evaluated_result[0]);
  auto down = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(ends_table), down_only);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<cudf::timestamp_D>{day(last - 10), day(-last)},
                                 down.evaluated_result[0]);
  // One day beyond, and DuckDB's infinities.
  auto six_up   = gqe::date_add_days_expression(
    std::make_shared<gqe::column_reference_expression>(0), 6);
  auto six_down = gqe::date_add_days_expression(
    std::make_shared<gqe::column_reference_expression>(0), -6);
  for (auto const* shift : std::array<gqe::date_add_days_expression const*, 2>{&six_up, &six_down}) {
    std::vector<gqe::expression const*> const beyond{shift};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(ends_table), beyond),
                 std::overflow_error)
      << shift->to_string();
  }
  for (auto const infinity : {last + 1, -last - 1}) {
    auto value       = column_wrapper<cudf::timestamp_D>{day(0), day(infinity)};
    auto value_table = cudf::table_view{{value}};
    auto zero        = gqe::date_add_days_expression(
      std::make_shared<gqe::column_reference_expression>(0), 0);
    std::vector<gqe::expression const*> const zero_only{&zero};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(value_table), zero_only),
                 std::overflow_error)
      << infinity;
  }
  // NULL rows are not checked; an all-NULL and an empty input pass.
  auto nulls       = column_wrapper<cudf::timestamp_D>({day(last), day(last)}, {false, false});
  auto nulls_table = cudf::table_view{{nulls}};
  std::vector<gqe::expression const*> const plus_five_only{&plus_five};
  auto all_null = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(nulls_table), plus_five_only);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<cudf::timestamp_D>({day(0), day(0)}, {false, false}),
    all_null.evaluated_result[0]);
  auto empty       = column_wrapper<cudf::timestamp_D>{};
  auto empty_table = cudf::table_view{{empty}};
  auto none        = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(empty_table), plus_five_only);
  EXPECT_EQ(none.evaluated_result[0].size(), 0);
}

// F33: the day count is at most 106751 days (gqe-cli's bound); the input must be a DATE.
TEST(EvalExpressionsTest, DateAddDaysRejectsInvalidArguments)
{
  auto column = [] { return std::make_shared<gqe::column_reference_expression>(0); };
  EXPECT_THROW(gqe::date_add_days_expression(column(), 106'752), std::invalid_argument);
  EXPECT_THROW(gqe::date_add_days_expression(column(), -106'752), std::invalid_argument);
  EXPECT_THROW(gqe::date_add_days_expression(nullptr, 5), std::invalid_argument);
  auto const shift = gqe::date_add_days_expression(column(), -106'751);
  EXPECT_EQ(shift.data_type({cudf::data_type(cudf::type_id::TIMESTAMP_DAYS)}),
            cudf::data_type(cudf::type_id::TIMESTAMP_DAYS));
  EXPECT_THROW(std::ignore = shift.data_type({cudf::data_type(cudf::type_id::INT32)}),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = shift.data_type({cudf::data_type(cudf::type_id::TIMESTAMP_SECONDS)}),
               std::invalid_argument);
  EXPECT_EQ(shift.to_string(), "date_add_days(" + column()->to_string() + ", -106751)");
}

// The F22a kinds check their arity and parameter when constructed: decimal_avg (sum, count) with
// a scale in [0, 15], decimal_range (k) with a limit >= 1.
TEST(EvalExpressionsTest, DecimalAverageAndRangeRejectInvalidParameters)
{
  using kind      = gqe::scalar_function_expression::function_kind;
  auto column     = [] { return std::make_shared<gqe::column_reference_expression>(0); };
  using arguments = std::vector<std::shared_ptr<gqe::expression>>;
  EXPECT_THROW(gqe::decimal_function_expression(kind::decimal_avg, arguments{column()}, 2),
               std::invalid_argument);
  EXPECT_THROW(
    gqe::decimal_function_expression(kind::decimal_avg, arguments{column(), column()}, 16),
    std::invalid_argument);
  EXPECT_THROW(
    gqe::decimal_function_expression(kind::decimal_avg, arguments{column(), column()}, -1),
    std::invalid_argument);
  EXPECT_THROW(
    gqe::decimal_function_expression(kind::decimal_range, arguments{column(), column()}, 10),
    std::invalid_argument);
  EXPECT_THROW(gqe::decimal_function_expression(kind::decimal_range, arguments{column()}, 0),
               std::invalid_argument);
  EXPECT_NO_THROW(
    gqe::decimal_function_expression(kind::decimal_avg, arguments{column(), column()}, 15));
  EXPECT_NO_THROW(gqe::decimal_function_expression(kind::decimal_range, arguments{column()}, 1));
  auto const average =
    gqe::decimal_function_expression(kind::decimal_avg, arguments{column(), column()}, 2);
  EXPECT_EQ(average.data_type({cudf::data_type(cudf::type_id::INT64)}),
            cudf::data_type(cudf::type_id::FLOAT64));
  auto const range = gqe::decimal_function_expression(kind::decimal_range, arguments{column()}, 7);
  EXPECT_EQ(range.data_type({cudf::data_type(cudf::type_id::INT64)}),
            cudf::data_type(cudf::type_id::INT64));
}

// `abs` takes its type from its input's context, not from the logical column index: with the
// binding {3, 0}, `_column_types` has two entries, so column 3 is no index into it, and column 0 is
// the physical DOUBLE column (Codex F4'a r1).
TEST_P(EvalExpressionsTest, AbsResolvesItsTypeThroughALogicalBinding)
{
  auto logical_3 = column_wrapper<double>{-1.5, 2.0, -0.0};
  auto logical_0 = column_wrapper<int32_t>({-7, 0, 9}, {true, false, true});
  auto table     = cudf::table_view{{logical_3, logical_0}};
  std::vector<cudf::size_type> const physical_to_logical{3, 0};
  gqe::expression_binding const binding(physical_to_logical);
  gqe::expression_input const input(table, binding, table.num_rows());

  auto abs_double = gqe::abs_expression(std::make_shared<gqe::column_reference_expression>(3));
  auto abs_int    = gqe::abs_expression(std::make_shared<gqe::column_reference_expression>(0));
  auto nested     = gqe::add_expression(
    std::make_shared<gqe::abs_expression>(std::make_shared<gqe::column_reference_expression>(0)),
    std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> const expressions{&abs_double, &abs_int, &nested};
  auto evaluated = gqe::evaluate_expressions(optimization_params, input, expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<double>{1.5, 2.0, 0.0},
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int32_t>({7, 0, 9}, {true, false, true}),
                                 evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0, 18}, {true, false, true}),
                                 evaluated.evaluated_result[2]);
}

// `abs` of the smallest signed integer has no result in its type: cuDF's ABS would return the input
// unchanged, DuckDB raises "Overflow on abs(...)". GQE throws, also inside a larger expression.
TEST_P(EvalExpressionsTest, AbsOfTheSmallestIntegerOverflows)
{
  constexpr auto int64_min = std::numeric_limits<int64_t>::min();
  constexpr auto int32_min = std::numeric_limits<int32_t>::min();
  auto int64_values        = column_wrapper<int64_t>{int64_t{-1}, int64_min, int64_t{5}};
  auto int32_values        = column_wrapper<int32_t>{int32_min, int32_t{2}};
  for (cudf::column_view const& column :
       {cudf::column_view{int64_values}, cudf::column_view{int32_values}}) {
    auto table = cudf::table_view{{column}};
    auto abs   = gqe::abs_expression(std::make_shared<gqe::column_reference_expression>(0));
    std::shared_ptr<gqe::expression> const zero =
      column.type().id() == cudf::type_id::INT64
        ? std::shared_ptr<gqe::expression>(std::make_shared<gqe::literal_expression<int64_t>>(0))
        : std::make_shared<gqe::literal_expression<int32_t>>(0);
    auto filter = gqe::greater_expression(
      std::make_shared<gqe::abs_expression>(std::make_shared<gqe::column_reference_expression>(0)),
      zero);
    for (gqe::expression const* expression : {static_cast<gqe::expression const*>(&abs),
                                              static_cast<gqe::expression const*>(&filter)}) {
      std::vector<gqe::expression const*> const expressions{expression};
      EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                     optimization_params, gqe::expression_input(table), expressions),
                   std::overflow_error)
        << expression->to_string();
    }
  }
}

// F19a: `ln` of DOUBLE values as DuckDB 1.5.6: NULL stays NULL, NaN gives NaN, +inf gives +inf;
// zero (also -0.0), negative values and -inf raise "cannot take logarithm of ...".
TEST_P(EvalExpressionsTest, LnFollowsDuckDbOnItsDomain)
{
  auto const inf = std::numeric_limits<double>::infinity();
  auto values = column_wrapper<double>({1.0, std::exp(2.0), 0.0, inf}, {true, true, false, true});
  auto table  = cudf::table_view{{values}};
  auto ln     = gqe::ln_expression(std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> const expressions{&ln};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    column_wrapper<double>({0.0, 2.0, 0.0, inf}, {true, true, false, true}),
    evaluated.evaluated_result[0]);

  auto nan_values = column_wrapper<double>{std::numeric_limits<double>::quiet_NaN()};
  auto nan_table  = cudf::table_view{{nan_values}};
  auto nan_result =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(nan_table), expressions);
  auto host = cudf::test::to_host<double>(nan_result.evaluated_result[0]);
  ASSERT_EQ(host.first.size(), 1u);
  EXPECT_TRUE(std::isnan(host.first[0]));

  for (double const bad : {0.0, -0.0, -1.0, -inf}) {
    auto bad_values = column_wrapper<double>{2.0, bad};
    auto bad_table  = cudf::table_view{{bad_values}};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(bad_table), expressions),
                 std::domain_error)
      << bad;
  }
}

// F19a: `stddev_sqrt` (the root of the decomposed STDDEV_SAMP) of a NULL stays NULL; a negative,
// NaN or infinite variance raises DuckDB's "STDDEV_SAMP is out of range!".
TEST_P(EvalExpressionsTest, StddevSqrtRefusesNonFiniteVariances)
{
  auto values = column_wrapper<double>({2.25, 0.0, 9.0}, {true, true, false});
  auto table  = cudf::table_view{{values}};
  auto root   = gqe::stddev_sqrt_expression(std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> const expressions{&root};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(column_wrapper<double>({1.5, 0.0, 0.0}, {true, true, false}),
                                      evaluated.evaluated_result[0]);
  for (double const bad :
       {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    auto bad_values = column_wrapper<double>{bad};
    auto bad_table  = cudf::table_view{{bad_values}};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   optimization_params, gqe::expression_input(bad_table), expressions),
                 std::domain_error)
      << bad;
  }
}

// Class B (KNOWN-GQE-LIMITS B-25): the evaluator checks `abs` over every row of its operand. An
// unselected CASE branch is evaluated eagerly, so `CASE WHEN x < -9223372036854775807 THEN 0 ELSE
// ABS(x) END` raises the overflow for x = INT64_MIN, where DuckDB returns 0. The error is loud; the
// test pins that it never becomes a wrong value.
TEST_P(EvalExpressionsTest, AbsInAnUnselectedCaseBranchFailsLoudly)
{
  constexpr auto int64_min = std::numeric_limits<int64_t>::min();
  auto values              = column_wrapper<int64_t>{int64_min, int64_t{-4}};
  auto table               = cudf::table_view{{values}};
  auto const x             = std::make_shared<gqe::column_reference_expression>(0);
  auto const guarded       = gqe::if_then_else_expression(
    std::make_shared<gqe::less_expression>(
      x, std::make_shared<gqe::literal_expression<int64_t>>(int64_min + 1)),
    std::make_shared<gqe::literal_expression<int64_t>>(0),
    std::make_shared<gqe::abs_expression>(x));
  std::vector<gqe::expression const*> const expressions{&guarded};
  EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                 optimization_params, gqe::expression_input(table), expressions),
               std::overflow_error);
}

// The boundary next to the smallest value, and the smallest value under a NULL, do not overflow.
TEST_P(EvalExpressionsTest, AbsNextToTheSmallestIntegerAndUnderNullsSucceeds)
{
  constexpr auto int64_min = std::numeric_limits<int64_t>::min();
  constexpr auto int64_max = std::numeric_limits<int64_t>::max();
  auto values =
    column_wrapper<int64_t>({int64_min + 1, int64_min, int64_t{-3}}, {true, false, true});
  auto table = cudf::table_view{{values}};
  auto abs   = gqe::abs_expression(std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> const expressions{&abs};
  auto evaluated =
    gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>({int64_max, int64_t{0}, int64_t{3}}, {true, false, true}),
    evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, EvaluatedAndOwnedResultsArePositional)
{
  auto c_0   = column_wrapper<int32_t>{1, 2, 3, 4};
  auto c_1   = column_wrapper<int32_t>{10, 20, 30, 40};
  auto table = cudf::table_view{{c_0, c_1}};

  gqe::evaluated_expressions evaluated;
  {
    auto add      = gqe::add_expression(std::make_shared<gqe::column_reference_expression>(0),
                                   std::make_shared<gqe::literal_expression<int32_t>>(5));
    auto ref_1    = gqe::column_reference_expression(1);
    auto multiply = gqe::multiply_expression(std::make_shared<gqe::column_reference_expression>(1),
                                             std::make_shared<gqe::literal_expression<int32_t>>(2));
    auto ref_0    = gqe::column_reference_expression(0);
    std::vector<gqe::expression const*> const expressions{&add, &ref_1, &multiply, &ref_0};

    evaluated =
      gqe::evaluate_expressions(optimization_params, gqe::expression_input(table), expressions);
  }

  ASSERT_EQ(evaluated.evaluated_result.size(), 4u);
  ASSERT_EQ(evaluated.owned_result.size(), 4u);
  EXPECT_NE(evaluated.owned_result[0], nullptr);
  EXPECT_EQ(evaluated.owned_result[1], nullptr);
  EXPECT_NE(evaluated.owned_result[2], nullptr);
  EXPECT_EQ(evaluated.owned_result[3], nullptr);
  EXPECT_EQ(evaluated.evaluated_result[1].head(), table.column(1).head());
  EXPECT_EQ(evaluated.evaluated_result[3].head(), table.column(0).head());

  column_wrapper<int64_t> const expected_add{6, 7, 8, 9};
  column_wrapper<int64_t> const expected_multiply{20, 40, 60, 80};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_add, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_multiply, evaluated.evaluated_result[2]);
}

TEST_P(EvalExpressionsTest, IntegerColumnIntegerColumnEquality)
{
  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);

  auto eq_0_1                                     = gqe::equal_expression(col_ref_0, col_ref_1);
  std::vector<gqe::expression const*> expressions = {&eq_0_1};

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, IntegerColumnIntegerColumnEqualityMixedTypes)
{
  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int64_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);

  auto eq_0_1                                     = gqe::equal_expression(col_ref_0, col_ref_1);
  std::vector<gqe::expression const*> expressions = {&eq_0_1};

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, StringColumnStringColumnEquality)
{
  auto c_0   = cudf::test::strings_column_wrapper{"asdf", "qwer"};
  auto c_1   = cudf::test::strings_column_wrapper{"yxcv", "qwer"};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);

  auto eq_0_1                                     = gqe::equal_expression(col_ref_0, col_ref_1);
  std::vector<gqe::expression const*> expressions = {&eq_0_1};

  auto expected = column_wrapper<bool>{false, true};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, NestedDecimal64ArithmeticIntermediateScale)
{
  auto const scale = numeric::scale_type{-2};
  auto col_a =
    cudf::test::fixed_point_column_wrapper<int64_t>({100, 200, 500, 1000, 2500, 5000}, scale);
  auto col_threshold =
    cudf::test::fixed_point_column_wrapper<int64_t>({20, 20, 20, 20, 20, 20}, scale);
  auto col_average =
    cudf::test::fixed_point_column_wrapper<int64_t>({2500, 2500, 2500, 2500, 2500, 2500}, scale);
  auto table = cudf::table_view{{col_a, col_threshold, col_average}};

  auto threshold_times_average = std::make_shared<gqe::multiply_expression>(
    std::make_shared<gqe::column_reference_expression>(1),
    std::make_shared<gqe::column_reference_expression>(2));
  auto predicate = gqe::less_expression(std::make_shared<gqe::column_reference_expression>(0),
                                        threshold_times_average);
  std::vector<gqe::expression const*> expressions{&predicate};

  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);
  auto expected =
    cudf::test::fixed_width_column_wrapper<bool>{true, true, false, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

template <typename FixedPointSizeType>
void DecimalColumnDecimalColumnEqualityTest()
{
  auto c_0   = cudf::test::fixed_point_column_wrapper<FixedPointSizeType>{{FixedPointSizeType(11),
                                                                           FixedPointSizeType(20),
                                                                           FixedPointSizeType(33),
                                                                           FixedPointSizeType(40)},
                                                                          numeric::scale_type{-1}};
  auto c_1   = cudf::test::fixed_point_column_wrapper<FixedPointSizeType>{{FixedPointSizeType(11),
                                                                           FixedPointSizeType(22),
                                                                           FixedPointSizeType(33),
                                                                           FixedPointSizeType(44)},
                                                                          numeric::scale_type{-1}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);

  auto eq_0_1                                     = gqe::equal_expression(col_ref_0, col_ref_1);
  std::vector<gqe::expression const*> expressions = {&eq_0_1};

  auto expected   = column_wrapper<bool>{true, false, true, false};
  auto const opms = gqe::make_optimization_parameters(true);
  auto evaluated  = gqe::evaluate_expressions(opms, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST(EvalExpressionsTest, Decimal32ColumnDecimal32ColumnEquality)
{
  DecimalColumnDecimalColumnEqualityTest<int32_t>();
}

TEST(EvalExpressionsTest, Decimal64lumnDecimal64ColumnEquality)
{
  DecimalColumnDecimalColumnEqualityTest<int64_t>();
}

TEST(EvalExpressionsTest, Decimal128ColumnDecimal128ColumnEquality)
{
  DecimalColumnDecimalColumnEqualityTest<__int128_t>();
}

template <typename FloatType, typename FixedPointSizeType>
void FloatingPointColumnDecimalColumnEqualityTest()
{
  // 1.0 and 3.0 are representable in floating-point and fixed-point, but 2.2 and 4.4 are not
  // representable as doubles.
  auto c_0   = column_wrapper<FloatType>{1.0, 2.2, 3.0, 4.4};
  auto c_1   = cudf::test::fixed_point_column_wrapper<FixedPointSizeType>{{FixedPointSizeType(10),
                                                                           FixedPointSizeType(22),
                                                                           FixedPointSizeType(30),
                                                                           FixedPointSizeType(44)},
                                                                          numeric::scale_type{-1}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);

  auto eq_0_1                                     = gqe::equal_expression(col_ref_0, col_ref_1);
  std::vector<gqe::expression const*> expressions = {&eq_0_1};

  auto expected   = column_wrapper<bool>{true, false, true, false};
  auto const opms = gqe::make_optimization_parameters(true);
  auto evaluated  = gqe::evaluate_expressions(opms, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

// @TODO Enable once we are on the latest version of cudf.

TEST(EvalExpressionsTest, DISABLED_FloatColumnDecimal32ColumnEquality)
{
  FloatingPointColumnDecimalColumnEqualityTest<float, int32_t>();
}

TEST(EvalExpressionsTest, DISABLED_DoubleColumnDecimal64ColumnEquality)
{
  FloatingPointColumnDecimalColumnEqualityTest<double, int64_t>();
}

TEST(EvalExpressionsTest, DISABLED_DoublePointColumnDecimal128ColumnEquality)
{
  FloatingPointColumnDecimalColumnEqualityTest<double, __int128_t>();
}

TEST_P(EvalExpressionsTest, IntegerColumnIntegerLiteralEquality)
{
  auto c_0   = column_wrapper<int32_t>{42, 20, 42, 50};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto lit       = std::make_shared<gqe::literal_expression<int32_t>>(42);

  auto eq                                         = gqe::equal_expression(col_ref_0, lit);
  std::vector<gqe::expression const*> expressions = {&eq};

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, IntegerColumnIntegerLiteralEqualityMixedTypes)
{
  auto c_0   = column_wrapper<int32_t>{42, 20, 42, 50};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto lit       = std::make_shared<gqe::literal_expression<int64_t>>(42);

  auto eq                                         = gqe::equal_expression(col_ref_0, lit);
  std::vector<gqe::expression const*> expressions = {&eq};

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, StringColumnStringLiteralEquality)
{
  auto c_0   = cudf::test::strings_column_wrapper{"A", "B", "A", "C"};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto lit       = std::make_shared<gqe::literal_expression<std::string>>("A");

  auto eq                                         = gqe::equal_expression(col_ref_0, lit);
  std::vector<gqe::expression const*> expressions = {&eq};

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, HeterogeneousEvaluationStrategy)
{
  auto c_0   = cudf::test::strings_column_wrapper{"A", "B", "A", "C"};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);
  auto lit0      = std::make_shared<gqe::literal_expression<std::string>>("A");
  auto lit1      = std::make_shared<gqe::literal_expression<int32_t>>(1);

  auto eq0  = std::make_shared<gqe::equal_expression>(col_ref_0, lit0);
  auto eq1  = std::make_shared<gqe::equal_expression>(col_ref_1, lit1);
  auto root = gqe::logical_and_expression(eq0, eq1);
  std::vector<gqe::expression const*> expressions = {&root};

  auto expected = column_wrapper<bool>{false, false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, IntegerAddition)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<int64_t>{5, 4, 3, 3};
  auto table = cudf::table_view{{c_0, c_1}};

  auto add_expr = gqe::add_expression(std::make_shared<gqe::column_reference_expression>(0),
                                      std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&add_expr};

  auto expected = column_wrapper<int64_t>{7, 9, 6, 9};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, FloatAddition)
{
  auto c_0   = column_wrapper<int64_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<float>{5.0, 4.0, 3.0, 3.0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto add_expr = gqe::add_expression(std::make_shared<gqe::column_reference_expression>(0),
                                      std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&add_expr};

  auto expected = column_wrapper<double>{7.0, 9.0, 6.0, 9.0};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, IntegerSubtraction)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<uint32_t>{5, 4, 3, 3};
  auto table = cudf::table_view{{c_0, c_1}};

  auto subtract_expr =
    gqe::subtract_expression(std::make_shared<gqe::column_reference_expression>(0),
                             std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&subtract_expr};

  auto expected = column_wrapper<int64_t>{-3, 1, 0, 3};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, IntegerMultiplication)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<int32_t>{5, 4, 3, 3};
  auto table = cudf::table_view{{c_0, c_1}};

  auto multiply_expr =
    gqe::multiply_expression(std::make_shared<gqe::column_reference_expression>(0),
                             std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&multiply_expr};

  auto expected = column_wrapper<int64_t>{10, 20, 9, 18};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, IntegerDivision)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<int64_t>{5, 4, 3, 3};
  auto table = cudf::table_view{{c_0, c_1}};

  auto divide_expr = gqe::divide_expression(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&divide_expr};

  // Integer DIV truncates toward zero and promotes to INT64.
  auto expected = column_wrapper<int64_t>{0, 1, 1, 2};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, FloatDivision)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<float>{5.0, 4.0, 3.0, 3.0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto divide_expr = gqe::divide_expression(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&divide_expr};

  auto expected = column_wrapper<double>{0.4, 1.25, 1.0, 2.0};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

template <template <typename> typename LhsType,
          typename LhsDataType,
          template <typename> typename RhsType,
          typename RhsDataType,
          template <typename> typename ResultColType,
          typename ResultDataType>
void DecimalAdditionTest()
{
  std::vector<cudf::test::detail::column_wrapper> table_columns;
  std::vector<cudf::column_view> table_column_views;
  std::shared_ptr<gqe::expression> lhs;
  std::shared_ptr<gqe::expression> rhs;
  cudf::data_type lhs_type;
  cudf::data_type rhs_type;

  bool is_lhs_scalar = true;
  bool is_rhs_scalar = true;

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs = std::make_shared<gqe::literal_expression<LhsDataType>>(
      LhsDataType(2, numeric::scale_type(-3)));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs      = std::make_shared<gqe::literal_expression<LhsDataType>>(LhsDataType(2));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>>) {
    auto col = make_numeric_column_wrapper<LhsType, LhsDataType>(
      {LhsDataType(-2000), LhsDataType(5000), LhsDataType(3000), LhsDataType(6000)},
      numeric::scale_type{-3});

    lhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    lhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_lhs_scalar = false;
  }

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs = std::make_shared<gqe::literal_expression<RhsDataType>>(
      RhsDataType(5, numeric::scale_type(-2)));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs      = std::make_shared<gqe::literal_expression<RhsDataType>>(RhsDataType(5));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>>) {
    auto col = make_numeric_column_wrapper<RhsType, RhsDataType>(
      {RhsDataType(-500), RhsDataType(400), RhsDataType(300), RhsDataType(300)},
      numeric::scale_type{-2});

    rhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    rhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_rhs_scalar = false;
  }

  auto table                                      = cudf::table_view{table_column_views};
  auto expr                                       = gqe::add_expression(lhs, rhs);
  std::vector<gqe::expression const*> expressions = {&expr};
  auto const opms                                 = gqe::make_optimization_parameters(true);
  auto evaluated = gqe::evaluate_expressions(opms, gqe::expression_input(table), expressions);

  auto result_type = gqe::arithmetic_output_type(cudf::binary_operator::ADD, lhs_type, rhs_type);

  if (is_lhs_scalar && is_rhs_scalar) {
    assert(0 && "Not Supported");
  } else if (!is_lhs_scalar && is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(3 * pow(10, -result_type.scale())),
       ResultDataType(10 * pow(10, -result_type.scale())),
       ResultDataType(8 * pow(10, -result_type.scale())),
       ResultDataType(11 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  } else if (is_lhs_scalar && !is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-3 * pow(10, -result_type.scale())),
       ResultDataType(6 * pow(10, -result_type.scale())),
       ResultDataType(5 * pow(10, -result_type.scale())),
       ResultDataType(5 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  } else {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-7 * pow(10, -result_type.scale())),
       ResultDataType(9 * pow(10, -result_type.scale())),
       ResultDataType(6 * pow(10, -result_type.scale())),
       ResultDataType(9 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  }
}

TEST(EvalExpressionsTest, Decimal32ColDecimal32ColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      int32_t>();
}
TEST(EvalExpressionsTest, Decimal64ColDecimal64ColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      int64_t,
                      cudf::test::fixed_point_column_wrapper,
                      int64_t,
                      cudf::test::fixed_point_column_wrapper,
                      int64_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDecimal128ColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, Decimal32ColDecimal128ColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColInt32ColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_width_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, FloatColDecimal128ColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_width_column_wrapper,
                      float,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDoubleColAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_width_column_wrapper,
                      double,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}

TEST(EvalExpressionsTest, Decimal128LitDecimal128ColAddition)
{
  DecimalAdditionTest<cudf::fixed_point_scalar,
                      numeric::decimal128,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDecimal32LitAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::fixed_point_scalar,
                      numeric::decimal32,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColFloatLitAddition)
{
  DecimalAdditionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::numeric_scalar,
                      float,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}
TEST(EvalExpressionsTest, DoubleLitDecimal128ColAddition)
{
  DecimalAdditionTest<cudf::numeric_scalar,
                      double,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>();
}

template <template <typename> typename LhsType,
          typename LhsDataType,
          template <typename> typename RhsType,
          typename RhsDataType,
          template <typename> typename ResultColType,
          typename ResultDataType>
void DecimalSubtractionTest()
{
  std::vector<cudf::test::detail::column_wrapper> table_columns;
  std::vector<cudf::column_view> table_column_views;
  std::shared_ptr<gqe::expression> lhs;
  std::shared_ptr<gqe::expression> rhs;
  cudf::data_type lhs_type;
  cudf::data_type rhs_type;

  bool is_lhs_scalar = true;
  bool is_rhs_scalar = true;

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs = std::make_shared<gqe::literal_expression<LhsDataType>>(
      LhsDataType(2, numeric::scale_type(-3)));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs      = std::make_shared<gqe::literal_expression<LhsDataType>>(LhsDataType(2));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>>) {
    auto col = make_numeric_column_wrapper<LhsType, LhsDataType>(
      {LhsDataType(-2000), LhsDataType(5000), LhsDataType(3000), LhsDataType(3000)},
      numeric::scale_type{-3});

    lhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    lhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_lhs_scalar = false;
  }

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs = std::make_shared<gqe::literal_expression<RhsDataType>>(
      RhsDataType(5, numeric::scale_type(-2)));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs      = std::make_shared<gqe::literal_expression<RhsDataType>>(RhsDataType(5));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>>) {
    auto col = make_numeric_column_wrapper<RhsType, RhsDataType>(
      {RhsDataType(-500), RhsDataType(400), RhsDataType(300), RhsDataType(600)},
      numeric::scale_type{-2});

    rhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    rhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_rhs_scalar = false;
  }

  auto table                                      = cudf::table_view{table_column_views};
  auto expr                                       = gqe::subtract_expression(lhs, rhs);
  std::vector<gqe::expression const*> expressions = {&expr};
  auto const opms                                 = gqe::make_optimization_parameters(true);
  auto evaluated = gqe::evaluate_expressions(opms, gqe::expression_input(table), expressions);

  auto result_type = gqe::arithmetic_output_type(cudf::binary_operator::SUB, lhs_type, rhs_type);

  if (is_lhs_scalar && is_rhs_scalar) {
    assert(0 && "Not Supported");
  } else if (!is_lhs_scalar && is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-7 * pow(10, -result_type.scale())),
       ResultDataType(0 * pow(10, -result_type.scale())),
       ResultDataType(-2 * pow(10, -result_type.scale())),
       ResultDataType(-2 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  } else if (is_lhs_scalar && !is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(7 * pow(10, -result_type.scale())),
       ResultDataType(-2 * pow(10, -result_type.scale())),
       ResultDataType(-1 * pow(10, -result_type.scale())),
       ResultDataType(-4 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  } else {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(3 * pow(10, -result_type.scale())),
       ResultDataType(1 * pow(10, -result_type.scale())),
       ResultDataType(0 * pow(10, -result_type.scale())),
       ResultDataType(-3 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  }
}

TEST(EvalExpressionsTest, Decimal32ColDecimal32ColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         int32_t,
                         cudf::test::fixed_point_column_wrapper,
                         int32_t,
                         cudf::test::fixed_point_column_wrapper,
                         int32_t>();
}
TEST(EvalExpressionsTest, Decimal64ColDecimal64ColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         int64_t,
                         cudf::test::fixed_point_column_wrapper,
                         int64_t,
                         cudf::test::fixed_point_column_wrapper,
                         int64_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDecimal128ColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, Decimal32ColDecimal128ColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         int32_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColInt32ColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_width_column_wrapper,
                         int32_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, FloatColDecimal128ColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_width_column_wrapper,
                         float,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDoubleColSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_width_column_wrapper,
                         double,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}

TEST(EvalExpressionsTest, Decimal128LitDecimal128ColSubtraction)
{
  DecimalSubtractionTest<cudf::fixed_point_scalar,
                         numeric::decimal128,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDecimal32LitSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::fixed_point_scalar,
                         numeric::decimal32,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColFloatLitSubtraction)
{
  DecimalSubtractionTest<cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::numeric_scalar,
                         float,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}
TEST(EvalExpressionsTest, DoubleLitDecimal128ColSubtraction)
{
  DecimalSubtractionTest<cudf::numeric_scalar,
                         double,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t,
                         cudf::test::fixed_point_column_wrapper,
                         __int128_t>();
}

template <template <typename> typename LhsType,
          typename LhsDataType,
          template <typename> typename RhsType,
          typename RhsDataType,
          template <typename> typename ResultColType,
          typename ResultDataType>
void DecimalMultiplicationTest()
{
  std::vector<cudf::test::detail::column_wrapper> table_columns;
  std::vector<cudf::column_view> table_column_views;
  std::shared_ptr<gqe::expression> lhs;
  std::shared_ptr<gqe::expression> rhs;
  cudf::data_type lhs_type;
  cudf::data_type rhs_type;

  bool is_lhs_scalar = true;
  bool is_rhs_scalar = true;

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs = std::make_shared<gqe::literal_expression<LhsDataType>>(
      LhsDataType(2, numeric::scale_type(-3)));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs      = std::make_shared<gqe::literal_expression<LhsDataType>>(LhsDataType(2));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>>) {
    auto col = make_numeric_column_wrapper<LhsType, LhsDataType>(
      {LhsDataType(-2000), LhsDataType(5000), LhsDataType(3000), LhsDataType(4000)},
      numeric::scale_type{-3});

    lhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    lhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_lhs_scalar = false;
  }

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs = std::make_shared<gqe::literal_expression<RhsDataType>>(
      RhsDataType(5, numeric::scale_type(-2)));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs      = std::make_shared<gqe::literal_expression<RhsDataType>>(RhsDataType(5));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>>) {
    auto col = make_numeric_column_wrapper<RhsType, RhsDataType>(
      {RhsDataType(500), RhsDataType(400), RhsDataType(300), RhsDataType(600)},
      numeric::scale_type{-2});

    rhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    rhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_rhs_scalar = false;
  }

  auto table                                      = cudf::table_view{table_column_views};
  auto expr                                       = gqe::multiply_expression(lhs, rhs);
  std::vector<gqe::expression const*> expressions = {&expr};
  auto const opms                                 = gqe::make_optimization_parameters(true);
  auto evaluated = gqe::evaluate_expressions(opms, gqe::expression_input(table), expressions);

  auto result_type = gqe::arithmetic_output_type(cudf::binary_operator::MUL, lhs_type, rhs_type);

  if (is_lhs_scalar && is_rhs_scalar) {
    assert(0 && "Not Supported");
  } else if (!is_lhs_scalar && is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-10 * pow(10, -result_type.scale())),
       ResultDataType(25 * pow(10, -result_type.scale())),
       ResultDataType(15 * pow(10, -result_type.scale())),
       ResultDataType(20 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  } else if (is_lhs_scalar && !is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(10 * pow(10, -result_type.scale())),
       ResultDataType(8 * pow(10, -result_type.scale())),
       ResultDataType(6 * pow(10, -result_type.scale())),
       ResultDataType(12 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  } else {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-10 * pow(10, -result_type.scale())),
       ResultDataType(20 * pow(10, -result_type.scale())),
       ResultDataType(9 * pow(10, -result_type.scale())),
       ResultDataType(24 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    cudf::test::print(expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  }
}

TEST(EvalExpressionsTest, Decimal32ColDecimal32ColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            int32_t,
                            cudf::test::fixed_point_column_wrapper,
                            int32_t,
                            cudf::test::fixed_point_column_wrapper,
                            int32_t>();
}
TEST(EvalExpressionsTest, Decimal64ColDecimal64ColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            int64_t,
                            cudf::test::fixed_point_column_wrapper,
                            int64_t,
                            cudf::test::fixed_point_column_wrapper,
                            int64_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDecimal128ColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, Decimal32ColDecimal128ColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            int32_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColInt32ColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_width_column_wrapper,
                            int32_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, FloatColDecimal128ColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_width_column_wrapper,
                            float,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDoubleColMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_width_column_wrapper,
                            double,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}

TEST(EvalExpressionsTest, Decimal128LitDecimal128ColMultiplication)
{
  DecimalMultiplicationTest<cudf::fixed_point_scalar,
                            numeric::decimal128,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColDecimal32LitMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::fixed_point_scalar,
                            numeric::decimal32,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, Decimal128ColFloatLitMultiplication)
{
  DecimalMultiplicationTest<cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::numeric_scalar,
                            float,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}
TEST(EvalExpressionsTest, DoubleLitDecimal128ColMultiplication)
{
  DecimalMultiplicationTest<cudf::numeric_scalar,
                            double,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t,
                            cudf::test::fixed_point_column_wrapper,
                            __int128_t>();
}

template <template <typename> typename LhsType,
          typename LhsDataType,
          template <typename> typename RhsType,
          typename RhsDataType,
          template <typename> typename ResultColType,
          typename ResultDataType>
void DecimalDivisionTest(double abs_error = 0.0)
{
  std::vector<cudf::test::detail::column_wrapper> table_columns;
  std::vector<cudf::column_view> table_column_views;
  std::shared_ptr<gqe::expression> lhs;
  std::shared_ptr<gqe::expression> rhs;
  cudf::data_type lhs_type;
  cudf::data_type rhs_type;

  bool is_lhs_scalar = true;
  bool is_rhs_scalar = true;

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs = std::make_shared<gqe::literal_expression<LhsDataType>>(
      LhsDataType(2, numeric::scale_type(-3)));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<LhsDataType>, LhsType<LhsDataType>>) {
    lhs      = std::make_shared<gqe::literal_expression<LhsDataType>>(LhsDataType(2));
    lhs_type = static_cast<gqe::literal_expression<LhsDataType>*>(lhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<LhsDataType>,
                                      LhsType<LhsDataType>>) {
    auto col = make_numeric_column_wrapper<LhsType, LhsDataType>(
      {LhsDataType(-2000), LhsDataType(5000), LhsDataType(3000), LhsDataType(8000)},
      numeric::scale_type{-3});

    lhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    lhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_lhs_scalar = false;
  }

  if constexpr (std::is_same_v<cudf::fixed_point_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs = std::make_shared<gqe::literal_expression<RhsDataType>>(
      RhsDataType(5, numeric::scale_type(-2)));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::numeric_scalar<RhsDataType>, RhsType<RhsDataType>>) {
    rhs      = std::make_shared<gqe::literal_expression<RhsDataType>>(RhsDataType(5));
    rhs_type = static_cast<gqe::literal_expression<RhsDataType>*>(rhs.get())->data_type(
      std::vector<cudf::data_type>{});
  } else if constexpr (std::is_same_v<cudf::test::fixed_point_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>> ||
                       std::is_same_v<cudf::test::fixed_width_column_wrapper<RhsDataType>,
                                      RhsType<RhsDataType>>) {
    auto col = make_numeric_column_wrapper<RhsType, RhsDataType>(
      {RhsDataType(500), RhsDataType(400), RhsDataType(300), RhsDataType(200)},
      numeric::scale_type{-2});

    rhs_type = static_cast<cudf::column_view>(col).type();
    table_columns.push_back(std::move(col));
    table_column_views.push_back(table_columns.back());
    rhs           = std::make_shared<gqe::column_reference_expression>(table_columns.size() - 1);
    is_rhs_scalar = false;
  }

  auto table                                      = cudf::table_view{table_column_views};
  auto expr                                       = gqe::divide_expression(lhs, rhs);
  std::vector<gqe::expression const*> expressions = {&expr};
  auto const opms                                 = gqe::make_optimization_parameters(true);
  auto evaluated = gqe::evaluate_expressions(opms, gqe::expression_input(table), expressions);

  // Floating point columns and cudf::cast introduce small precision artifacts, even for values
  // that are representable in IEEE754. This seems to happen when casting to larger precision type,
  // like float->DECIMAL128. We use absolute error ignore these artifacts.

  auto result_type = gqe::arithmetic_output_type(cudf::binary_operator::DIV, lhs_type, rhs_type);

  if (is_lhs_scalar && is_rhs_scalar) {
    assert(0 && "Not Supported");
  } else if (!is_lhs_scalar && is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-0.4 * pow(10, -result_type.scale())),
       ResultDataType(1.0 * pow(10, -result_type.scale())),
       ResultDataType(0.6 * pow(10, -result_type.scale())),
       ResultDataType(1.6 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    expect_columns_equal<ResultColType, ResultDataType>(
      expected, evaluated.evaluated_result[0], abs_error);
  } else if (is_lhs_scalar && !is_rhs_scalar) {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(0.4 * pow(10, -result_type.scale())),
       ResultDataType(0.5 * pow(10, -result_type.scale())),
       ResultDataType((2.0 / 3.0) * pow(10, -result_type.scale())),
       ResultDataType(1.0 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    expect_columns_equal<ResultColType, ResultDataType>(
      expected, evaluated.evaluated_result[0], abs_error);
  } else {
    auto expected = make_numeric_column_wrapper<ResultColType, ResultDataType>(
      {ResultDataType(-0.4 * pow(10, -result_type.scale())),
       ResultDataType(1.25 * pow(10, -result_type.scale())),
       ResultDataType(1.0 * pow(10, -result_type.scale())),
       ResultDataType(4.0 * pow(10, -result_type.scale()))},
      numeric::scale_type{result_type.scale()});
    expect_columns_equal<ResultColType, ResultDataType>(
      expected, evaluated.evaluated_result[0], abs_error);
  }
}

constexpr double decimal_division_error = 0.001;

TEST(EvalExpressionsTest, Decimal32ColDecimal32ColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      int64_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal64ColDecimal64ColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      int64_t,
                      cudf::test::fixed_point_column_wrapper,
                      int64_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal128ColDecimal128ColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal32ColDecimal128ColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal128ColInt32ColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_width_column_wrapper,
                      int32_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, FloatColDecimal128ColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_width_column_wrapper,
                      float,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal128ColDoubleColDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_width_column_wrapper,
                      double,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}

TEST(EvalExpressionsTest, Decimal128LitDecimal128ColDivision)
{
  DecimalDivisionTest<cudf::fixed_point_scalar,
                      numeric::decimal128,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal128ColDecimal32LitDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::fixed_point_scalar,
                      numeric::decimal32,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, Decimal128ColFloatLitDivision)
{
  DecimalDivisionTest<cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::numeric_scalar,
                      float,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}
TEST(EvalExpressionsTest, DoubleLitDecimal128ColDivision)
{
  DecimalDivisionTest<cudf::numeric_scalar,
                      double,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t,
                      cudf::test::fixed_point_column_wrapper,
                      __int128_t>(decimal_division_error);
}

TEST_P(EvalExpressionsTest, SimpleConditional)
{
  auto c_0   = column_wrapper<bool>{true, false, false, true};
  auto c_1   = column_wrapper<int32_t>{42, 43, 44, 45};
  auto c_2   = column_wrapper<int32_t>{52, 53, 54, 55};
  auto table = cudf::table_view{{c_0, c_1, c_2}};

  auto cond_expr =
    gqe::if_then_else_expression(std::make_shared<gqe::column_reference_expression>(0),
                                 std::make_shared<gqe::column_reference_expression>(1),
                                 std::make_shared<gqe::column_reference_expression>(2));
  std::vector<gqe::expression const*> expressions = {&cond_expr};

  auto expected = column_wrapper<int32_t>{42, 53, 54, 45};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, ComplexConditional)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 1, 9};
  auto c_1   = column_wrapper<int32_t>{42, 43, 44, 45};
  auto c_2   = column_wrapper<int32_t>{52, 53, 54, 55};
  auto table = cudf::table_view{{c_0, c_1, c_2}};

  auto ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto ref_1 = std::make_shared<gqe::column_reference_expression>(1);
  auto ref_2 = std::make_shared<gqe::column_reference_expression>(2);

  auto if_expr = std::make_shared<gqe::greater_expression>(
    ref_0, std::make_shared<gqe::literal_expression<int32_t>>(3));
  auto then_expr = std::make_shared<gqe::add_expression>(ref_0, ref_1);
  auto else_expr = std::make_shared<gqe::add_expression>(ref_0, ref_2);

  // IF (ref_0 > 3) THEN return ref_0 + ref_1 ELSE return ref_0 + ref_2 FI
  auto cond_expr = gqe::if_then_else_expression(if_expr, then_expr, else_expr);
  std::vector<gqe::expression const*> expressions = {&cond_expr};

  auto expected = column_wrapper<int64_t>{54, 48, 55, 54};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, NumericalLiteral)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<float>{5.0, 4.0, 3.0, 3.0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto literal_expr                               = gqe::literal_expression<int32_t>(1);
  auto literal_expr_null                          = gqe::literal_expression<int32_t>(1, true);
  std::vector<gqe::expression const*> expressions = {&literal_expr, &literal_expr_null};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  auto expected = column_wrapper<int32_t>{1, 1, 1, 1};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);

  auto expected_null = column_wrapper<int32_t>{{1, 1, 1, 1}, {false, false, false, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null, evaluated.evaluated_result[1]);
}

TEST_P(EvalExpressionsTest, StringLiteral)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<float>{5.0, 4.0, 3.0, 3.0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto literal_expr      = gqe::literal_expression<std::string>("apple");
  auto literal_expr_null = gqe::literal_expression<std::string>("apple", true);
  std::vector<gqe::expression const*> expressions = {&literal_expr, &literal_expr_null};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  auto expected = cudf::test::strings_column_wrapper{"apple", "apple", "apple", "apple"};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);

  auto expected_null = cudf::test::strings_column_wrapper{{"apple", "apple", "apple", "apple"},
                                                          {false, false, false, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null, evaluated.evaluated_result[1]);
}

TEST_P(EvalExpressionsTest, Cast)
{
  auto c_0   = column_wrapper<int32_t>{2, 5, 3, 6};
  auto c_1   = column_wrapper<float>{5.0, 4.0, 3.0, 3.0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto cast_expr_0 = gqe::cast_expression(std::make_shared<gqe::column_reference_expression>(0),
                                          cudf::data_type(cudf::type_id::INT64));
  auto cast_expr_1 = gqe::cast_expression(std::make_shared<gqe::column_reference_expression>(1),
                                          cudf::data_type(cudf::type_id::FLOAT64));
  auto cast_expr_2 = gqe::cast_expression(std::make_shared<gqe::column_reference_expression>(0),
                                          cudf::data_type(cudf::type_id::INT8));
  std::vector<gqe::expression const*> expressions = {&cast_expr_0, &cast_expr_1, &cast_expr_2};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  auto expected_0 = column_wrapper<int64_t>{2, 5, 3, 6};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_0, evaluated.evaluated_result[0]);

  auto expected_1 = column_wrapper<double>{5.0, 4.0, 3.0, 3.0};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_1, evaluated.evaluated_result[1]);

  auto expected_2 = column_wrapper<int8_t>{2, 5, 3, 6};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_2, evaluated.evaluated_result[2]);
}

/**
 * F14: a cast of a signed integer to STRING is cuDF's `from_integers` (decimal digits and a
 * leading '-', as DuckDB 1.5.6 casts INTEGER/BIGINT to VARCHAR), including the INT64 and INT8
 * extremes, zero and NULL; a cast of a STRING to STRING copies the column (Prod-DS query_78,
 * query_1 and the J-queries; before F14 both failed in `cudf::cast`: "Unary cast type must be
 * fixed-width").
 */
TEST_P(EvalExpressionsTest, CastToString)
{
  std::vector<int64_t> const big_values{
    std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(), 0, -42, 7};
  std::vector<bool> const validity{true, true, true, true, false};
  auto big    = column_wrapper<int64_t>(big_values.begin(), big_values.end(), validity.begin());
  auto medium = column_wrapper<int32_t>(
    {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), 0, -42, 7},
    {1, 1, 1, 1, 0});
  auto small = column_wrapper<int16_t>({-32768, 32767, 0, -42, 7}, {1, 1, 1, 1, 0});
  auto tiny  = column_wrapper<int8_t>({-128, 127, 0, -42, 7}, {1, 1, 1, 1, 0});
  auto text  = cudf::test::strings_column_wrapper({"a", "", "\xc3\xa4", "x", "y"}, {1, 1, 1, 1, 0});
  auto const table  = cudf::table_view{{big, medium, small, tiny, text}};
  auto const string = cudf::data_type(cudf::type_id::STRING);
  std::vector<std::unique_ptr<gqe::cast_expression>> casts;
  for (int column = 0; column < 5; ++column) {
    casts.push_back(std::make_unique<gqe::cast_expression>(
      std::make_shared<gqe::column_reference_expression>(column), string));
  }
  std::vector<gqe::expression const*> expressions;
  for (auto const& cast : casts) {
    expressions.push_back(cast.get());
  }
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);
  ASSERT_EQ(evaluated.evaluated_result.size(), 5u);

  using strings = cudf::test::strings_column_wrapper;
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    strings({"-9223372036854775808", "9223372036854775807", "0", "-42", ""}, {1, 1, 1, 1, 0}),
    evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    strings({"-2147483648", "2147483647", "0", "-42", ""}, {1, 1, 1, 1, 0}),
    evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(strings({"-32768", "32767", "0", "-42", ""}, {1, 1, 1, 1, 0}),
                                 evaluated.evaluated_result[2]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(strings({"-128", "127", "0", "-42", ""}, {1, 1, 1, 1, 0}),
                                 evaluated.evaluated_result[3]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(text, evaluated.evaluated_result[4]);
}

/**
 * F14: a cast to STRING from any other type (floating point, DECIMAL, dates, booleans, unsigned
 * integers) is refused with GQE's reason: its text form could differ from DuckDB's.
 */
TEST_P(EvalExpressionsTest, CastToStringFromOtherTypesIsRefused)
{
  auto doubles         = column_wrapper<double>{1.5, 0.1};
  auto days            = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>{0, 1};
  auto flags           = column_wrapper<bool>{true, false};
  auto unsigned_values = column_wrapper<uint32_t>{1, 2};
  auto const table     = cudf::table_view{{doubles, days, flags, unsigned_values}};
  for (int column = 0; column < 4; ++column) {
    gqe::cast_expression const cast(std::make_shared<gqe::column_reference_expression>(column),
                                    cudf::data_type(cudf::type_id::STRING));
    std::vector<gqe::expression const*> const expressions{&cast};
    try {
      std::ignore = gqe::evaluate_expressions(
        this->optimization_params, gqe::expression_input(table), expressions);
      ADD_FAILURE() << "column " << column << " was cast to STRING";
    } catch (std::invalid_argument const& error) {
      EXPECT_NE(std::string(error.what())
                  .find("GQE casts to STRING only signed integers and "
                        "strings"),
                std::string::npos)
        << error.what();
    } catch (std::exception const& error) {
      ADD_FAILURE() << "column " << column << ": not GQE's refusal: " << error.what();
    }
  }
}

TEST_P(EvalExpressionsTest, EmptyInput)
{
  auto c_0   = column_wrapper<int32_t>{};
  auto c_1   = column_wrapper<int32_t>{};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto col_ref_1 = std::make_shared<gqe::column_reference_expression>(1);

  auto eq_0_1                                     = gqe::equal_expression(col_ref_0, col_ref_1);
  std::vector<gqe::expression const*> expressions = {&eq_0_1};

  auto expected = column_wrapper<bool>{};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, SimpleUnaryNot)
{
  auto c_0   = column_wrapper<bool>{false, true, true, false};
  auto table = cudf::table_view{{c_0}};

  auto not_expr = gqe::not_expression(std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> expressions = {&not_expr};

  auto expected = column_wrapper<bool>{true, false, false, true};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, ScalarFunctionLike)
{
  auto c_0   = cudf::test::strings_column_wrapper{"azaa", "ababaabba", "aaxa"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr =
    gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0), "%a_aa%", "");
  std::vector<gqe::expression const*> expressions = {&like_expr};

  auto expected = column_wrapper<bool>{true, true, false};
  rmm::cuda_stream stream;
  // F40 r3 (Codex review-f40-r2): the shift-and path refuses '_' (one UTF-8 character in DuckDB)
  // loudly; it has no cuDF fallback.
  if (this->optimization_params.filter_use_like_shift_and) {
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(this->optimization_params,
                                           gqe::expression_input(table),
                                           expressions,
                                           stream,
                                           cudf::get_current_device_resource_ref()),
                 std::invalid_argument);
    return;
  }
  auto evaluated = gqe::evaluate_expressions(this->optimization_params,
                                             gqe::expression_input(table),
                                             expressions,
                                             stream,
                                             cudf::get_current_device_resource_ref());
  stream.synchronize();

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, ScalarFunctionLikeInputNullable)
{
  auto c_0 = cudf::test::strings_column_wrapper(
    {"azaa", "ababaabba", "aaxa", "ababaaxxxxxxxxbb", "ababaabx"},
    {false, true, false, true, true});

  auto table = cudf::table_view{{c_0}};

  auto like_expr =
    gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0), "ab%a_aa%b", "");
  std::vector<gqe::expression const*> expressions = {&like_expr};

  auto expected =
    column_wrapper<bool>({true, false, true, true, false}, {false, true, false, true, true});
  // F40 r3: the shift-and path refuses '_' loudly.
  if (this->optimization_params.filter_use_like_shift_and) {
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   this->optimization_params, gqe::expression_input(table), expressions),
                 std::invalid_argument);
    return;
  }
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

/**
 * F37b (tgt085, Prod-DS query_62): DataFusion projects `Boolean(true) AS __always_true` on the
 * right side of a decorrelated scalar COUNT subquery and reads it as `CASE WHEN __always_true IS
 * NULL THEN 0 ELSE cnt END`. TRUE and FALSE fill BOOL8 columns, and the CASE over the joined
 * (nullable) flag gives 0 where the LEFT join found no match.
 */
TEST_P(EvalExpressionsTest, BooleanLiterals)
{
  auto flag  = column_wrapper<bool>({true, false, true}, {1, 0, 1});
  auto count = column_wrapper<int64_t>({4, 0, 1}, {1, 0, 1});
  auto table = cudf::table_view{{flag, count}};
  auto const always_true = gqe::literal_expression<bool>(true);
  auto const always_false = gqe::literal_expression<bool>(false);
  auto const zero_if_unmatched = gqe::if_then_else_expression(
    std::make_shared<gqe::is_null_expression>(std::make_shared<gqe::column_reference_expression>(0)),
    std::make_shared<gqe::literal_expression<int64_t>>(0),
    std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> const expressions{
    &always_true, &always_false, &zero_if_unmatched};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);
  ASSERT_EQ(evaluated.evaluated_result.size(), 3u);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(column_wrapper<bool>({1, 1, 1}),
                                      evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(column_wrapper<bool>({0, 0, 0}),
                                      evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(column_wrapper<int64_t>({4, 0, 1}),
                                      evaluated.evaluated_result[2]);
}

TEST_P(EvalExpressionsTest, ScalarFunctionLikePrefix)
{
  auto c_0 = cudf::test::strings_column_wrapper{
    "MEDIUM PLATED NICKEL", "MEDIUM POLISHED COPPER", "MEDIUM BRUSHED BRASS"};
  auto table = cudf::table_view{{c_0}};

  auto like_expr = gqe::like_expression(
    std::make_shared<gqe::column_reference_expression>(0), "MEDIUM POLISHED%", "");
  std::vector<gqe::expression const*> expressions = {&like_expr};

  auto expected = column_wrapper<bool>{false, true, false};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

/**
 * F40 (Prod-DS query_13): LIKE through the evaluator (shift-and or cuDF) matches DuckDB 1.5.6 on
 * every case of like_cases.hpp, among them '0-500' LIKE '>10000%' (false; the shift-and kernel
 * skipped a prefix longer than the string), patterns without '%', the empty pattern, escapes and
 * '_' over multi-byte UTF-8 characters.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionLikeMatchesDuckDb)
{
  std::vector<std::string> values;
  std::vector<bool> valid;
  for (auto const* s : gqe_test::like_strings) {
    values.emplace_back(s == nullptr ? "" : s);
    valid.push_back(s != nullptr);
  }
  auto c_0   = cudf::test::strings_column_wrapper(values.begin(), values.end(), valid.begin());
  auto table = cudf::table_view{{c_0}};
  for (auto const& c : gqe_test::like_cases) {
    SCOPED_TRACE(std::string{"pattern '"} + c.pattern + "' escape '" + c.escape + "'");
    auto like_expr = gqe::like_expression(
      std::make_shared<gqe::column_reference_expression>(0), c.pattern, c.escape);
    std::vector<gqe::expression const*> expressions = {&like_expr};
    std::vector<bool> expected_values;
    for (auto const* e = c.expected; *e != '\0'; ++e) {
      expected_values.push_back(*e == 'T');
    }
    auto expected =
      column_wrapper<bool>(expected_values.begin(), expected_values.end(), valid.begin());
    // F40 r3: the shift-and path refuses an unescaped '_' loudly.
    bool underscore = false;
    std::string const pattern{c.pattern};
    std::string const escape{c.escape};
    for (std::size_t i = 0; i < pattern.size(); ++i) {
      if (!escape.empty() && pattern[i] == escape[0] && i + 1 < pattern.size()) {
        ++i;
      } else if (pattern[i] == '_') {
        underscore = true;
      }
    }
    if (underscore && this->optimization_params.filter_use_like_shift_and) {
      EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                     this->optimization_params, gqe::expression_input(table), expressions),
                   std::invalid_argument);
      continue;
    }
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
  }
}

/**
 * F40 r2 (Codex review-f40-r1): through the evaluator, which evaluates every LIKE (filters,
 * projections, join residuals, CASE), on both paths: a pattern that ends in an unescaped escape
 * and ESCAPE '%' or '_' are refused loudly, never answered with a result.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionLikeRejectsUnsupportedEscapes)
{
  auto c_0   = cudf::test::strings_column_wrapper{"0-500", "0-50", "a_b"};
  auto table = cudf::table_view{{c_0}};
  std::vector<std::pair<std::string, std::string>> const cases{
    {"0-50!", "!"}, {"0-500!", "!"}, {"0-500%%", "%"}, {"a_b", "_"}};
  for (auto const& [pattern, escape] : cases) {
    SCOPED_TRACE(pattern + " ESCAPE " + escape);
    auto like_expr =
      gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0), pattern, escape);
    std::vector<gqe::expression const*> expressions = {&like_expr};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   this->optimization_params, gqe::expression_input(table), expressions),
                 std::invalid_argument);
  }
}

/**
 * F40 r3 (Codex review-f40-r2): on the shift-and path (the default) LIKE has no cuDF fallback. A
 * '_' (one UTF-8 character in DuckDB), a middle segment longer than 64 bytes and masks above a
 * block's default shared memory (48 KiB; 24 segments with a 33-byte one need 49,344 bytes) are
 * refused loudly through the evaluator; gqe-cli refuses them when planning.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionLikeRejectsPatternsBeyondTheKernel)
{
  if (!this->optimization_params.filter_use_like_shift_and) {
    GTEST_SKIP() << "cuDF's LIKE (GQE_FILTER_USE_LIKE_SHIFT_AND=0)";
  }
  auto c_0   = cudf::test::strings_column_wrapper{"a_b", "abab", "http://example.com/"};
  auto table = cudf::table_view{{c_0}};
  std::string wide = "%http://example.com/a/b/c/d/e/f/g/%";
  for (int i = 1; i < 24; ++i) {
    wide += (i % 2 == 1) ? "=%" : "&%";
  }
  for (std::string const& pattern :
       std::vector<std::string>{"a_b", "%_%", "%" + std::string(65, 'x') + "%", wide}) {
    SCOPED_TRACE(pattern);
    auto like_expr =
      gqe::like_expression(std::make_shared<gqe::column_reference_expression>(0), pattern, "");
    std::vector<gqe::expression const*> expressions = {&like_expr};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   this->optimization_params, gqe::expression_input(table), expressions),
                 std::invalid_argument);
  }
}

TEST_P(EvalExpressionsTest, ScalarFunctionSubstr)
{
  auto c_0   = cudf::test::strings_column_wrapper{"azaa", "ababaabba", "aaxa"};
  auto table = cudf::table_view{{c_0}};

  auto substr_expr =
    gqe::substr_expression(std::make_shared<gqe::column_reference_expression>(0), 1, 2);
  std::vector<gqe::expression const*> expressions = {&substr_expr};

  auto expected = cudf::test::strings_column_wrapper{"za", "ba", "ax"};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

// SQL `||`: a NULL argument makes the row NULL (DuckDB: NULL || x = NULL); a literal argument is
// filled to a column; multibyte UTF-8 is concatenated bytewise.
TEST_P(EvalExpressionsTest, ScalarFunctionStrConcat)
{
  auto c_0   = cudf::test::strings_column_wrapper({"ab", "", "x", "\xc3\xa4"}, {1, 0, 1, 1});
  auto c_1   = cudf::test::strings_column_wrapper({"c", "d", "", "\xe2\x82\xac"}, {1, 1, 0, 1});
  auto table = cudf::table_view{{c_0, c_1}};

  auto concat_expr =
    gqe::str_concat_expression({std::make_shared<gqe::column_reference_expression>(0),
                                std::make_shared<gqe::literal_expression<std::string>>("-"),
                                std::make_shared<gqe::column_reference_expression>(1)});
  std::vector<gqe::expression const*> expressions = {&concat_expr};

  auto expected =
    cudf::test::strings_column_wrapper({"ab-c", "", "", "\xc3\xa4-\xe2\x82\xac"}, {1, 0, 0, 1});
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

// Codex F4'b r1 #2: with an explicit stream and result resource, `||` over valid empty strings on
// both sides, an all-NULL row, a repeated operand and a nested concatenation; the result is
// allocated from the result resource, its validity mask is checked apart from the values, and zero
// rows give an empty STRING column. The temporary separator and NULL scalars use the same
// (temporary = result) resource; this test does not tell their resource apart.
TEST_P(EvalExpressionsTest, ScalarFunctionStrConcatWithResultResource)
{
  auto c_0   = cudf::test::strings_column_wrapper({"", "a", "", "b"}, {1, 1, 0, 1});
  auto c_1   = cudf::test::strings_column_wrapper({"", "", "", "c"}, {1, 1, 0, 1});
  auto table = cudf::table_view{{c_0, c_1}};

  auto const col_0 = std::make_shared<gqe::column_reference_expression>(0);
  auto const col_1 = std::make_shared<gqe::column_reference_expression>(1);
  auto repeated    = gqe::str_concat_expression({col_0, col_1, col_0});
  auto nested =
    gqe::str_concat_expression({std::make_shared<gqe::str_concat_expression>(
                                  std::vector<std::shared_ptr<gqe::expression>>{col_1, col_0}),
                                col_1});
  std::vector<gqe::expression const*> expressions = {&repeated, &nested};

  rmm::cuda_stream stream;
  rmm::mr::tracking_resource_adaptor result_mr{cudf::get_current_device_resource_ref()};
  auto evaluated = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(table), expressions, stream, result_mr);
  stream.synchronize();

  auto expected_repeated = cudf::test::strings_column_wrapper({"", "aa", "", "bcb"}, {1, 1, 0, 1});
  auto expected_nested   = cudf::test::strings_column_wrapper({"", "a", "", "cbc"}, {1, 1, 0, 1});
  ASSERT_EQ(evaluated.evaluated_result.size(), 2u);
  for (auto const& [result, expected] :
       {std::pair{evaluated.evaluated_result[0], cudf::column_view{expected_repeated}},
        std::pair{evaluated.evaluated_result[1], cudf::column_view{expected_nested}}}) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result);
    ASSERT_EQ(result.null_count(), 1);
    auto const validity = cudf::is_valid(result);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<bool>({true, true, false, true}), *validity);
  }
  EXPECT_TRUE(result_mr.get_outstanding_allocations().contains(
    const_cast<void*>(evaluated.evaluated_result[0].head())));

  auto e_0   = cudf::test::strings_column_wrapper(std::initializer_list<std::string>{});
  auto e_1   = cudf::test::strings_column_wrapper(std::initializer_list<std::string>{});
  auto empty = cudf::table_view{{e_0, e_1}};
  std::vector<gqe::expression const*> repeated_only = {&repeated};
  auto evaluated_empty                              = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(empty), repeated_only);
  EXPECT_EQ(evaluated_empty.evaluated_result.front().size(), 0);
  EXPECT_EQ(evaluated_empty.evaluated_result.front().type().id(), cudf::type_id::STRING);
}

// octet_length counts bytes (DuckDB strlen), character_length UTF-8 code points (DuckDB length):
// U+00E4 U+00F6 U+20AC U+1D11E have 11 bytes and 4 characters, 'e' + U+0301 has 3 bytes and 2
// characters.
TEST_P(EvalExpressionsTest, ScalarFunctionStringLengths)
{
  auto c_0 = cudf::test::strings_column_wrapper(
    {"a", "\xc3\xa4\xc3\xb6\xe2\x82\xac\xf0\x9d\x84\x9e", "", "", "e\xcc\x81"}, {1, 1, 0, 1, 1});
  auto table = cudf::table_view{{c_0}};

  auto bytes_expr =
    gqe::string_length_expression(gqe::scalar_function_expression::function_kind::octet_length,
                                  std::make_shared<gqe::column_reference_expression>(0));
  auto chars_expr =
    gqe::string_length_expression(gqe::scalar_function_expression::function_kind::character_length,
                                  std::make_shared<gqe::column_reference_expression>(0));
  std::vector<gqe::expression const*> expressions = {&bytes_expr, &chars_expr};

  // BIGINT as in DuckDB (Codex F4'b r1 #1): the INT32 counts of cuDF are cast to INT64.
  auto expected_bytes = column_wrapper<int64_t>({1, 11, 0, 0, 3}, {1, 1, 0, 1, 1});
  auto expected_chars = column_wrapper<int64_t>({1, 4, 0, 0, 2}, {1, 1, 0, 1, 1});
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  EXPECT_EQ(bytes_expr.data_type({cudf::data_type(cudf::type_id::STRING)}).id(),
            cudf::type_id::INT64);
  EXPECT_EQ(chars_expr.data_type({cudf::data_type(cudf::type_id::STRING)}).id(),
            cudf::type_id::INT64);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_bytes, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_chars, evaluated.evaluated_result[1]);
}

/**
 * F21a: regexp_replace of the closed grammar on cuDF equals DuckDB 1.5.6 (the expected columns):
 * a back-reference with `$` as `\Z` (no match before a final newline, none of `[a-z]*` over
 * non-ASCII), Prod-DS's class with every match, a first match with `^`, and a class with `+`; NULL
 * stays NULL, and matching is on code points.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionRegexpReplace)
{
  using strings     = cudf::test::strings_column_wrapper;
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  struct regexp_case {
    strings input;
    gqe::regexp_replace_expression expression;
    strings expected;
  };
  std::vector<regexp_case> cases;
  cases.push_back(
    {strings({"http://www.a.com/x",
              "https://b.org/",
              "https://www.www.c/p",
              "http://d/p\n",
              "",
              "",
              "ftp://e/x",
              "http://www.f/",
              "https://\xc3\xa9.fr/\xc3\xbc"},
             {1, 1, 1, 1, 1, 0, 1, 1, 1}),
     gqe::regexp_replace_expression(column, R"(^https?://([^/]+)/[a-z]*\Z)", R"(\1)", -1),
     strings({"www.a.com",
              "b.org",
              "www.www.c",
              "http://d/p\n",
              "",
              "",
              "ftp://e/x",
              "www.f",
              "https://\xc3\xa9.fr/\xc3\xbc"},
             {1, 1, 1, 1, 1, 0, 1, 1, 1})});
  cases.push_back({strings({"a-1b2", "", "", "\xc3\xa4x9", "--", "a\nb-3"}, {1, 1, 0, 1, 1, 1}),
                   gqe::regexp_replace_expression(column, "[^0-9-]", "", -1),
                   strings({"-12", "", "", "9", "--", "-3"}, {1, 1, 0, 1, 1, 1})});
  cases.push_back({strings({"ABC",
                            "aBC",
                            "",
                            "",
                            "\xc3\x84"
                            "B"},
                           {1, 1, 1, 0, 1}),
                   gqe::regexp_replace_expression(column, "^[A-Z]", "_", 1),
                   strings({"_BC",
                            "aBC",
                            "",
                            "",
                            "\xc3\x84"
                            "B"},
                           {1, 1, 1, 0, 1})});
  cases.push_back({strings({"UNITED STATES", "  A  B ", "\xc3\xbc", "", ""}, {1, 1, 1, 1, 0}),
                   gqe::regexp_replace_expression(column, "[^A-Z0-9_]+", "_", -1),
                   strings({"UNITED_STATES", "_A_B_", "_", "", ""}, {1, 1, 1, 1, 0})});
  for (auto const& [input, expression, expected] : cases) {
    auto const table = cudf::table_view{{input}};
    std::vector<gqe::expression const*> const expressions{&expression};
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    EXPECT_EQ(expression.data_type({cudf::data_type(cudf::type_id::STRING)}).id(),
              cudf::type_id::STRING);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, evaluated.evaluated_result[0]);
  }
}

/**
 * P-STRING fixture (perf phase H4 #4): regexp_replace with a pattern anchored at both ends and a
 * back-reference as the whole replacement, ClickBench q28's shape. The result is the group of the
 * whole-string match, or the input unchanged when there is none; NULL stays NULL. Expected columns
 * are DuckDB 1.5.6's (RE2, `$` as cuDF `\Z`): the optional group taken, skipped by backtracking
 * (`www.`), taken once of two; no match before a final newline, over a `\n` for `.`, for an empty
 * `[^/]+` and without a `/`; non-ASCII; the second of two groups; an input without NULLs where
 * every row matches, an all-NULL input, a sliced input, and a pattern anchored at the start only
 * (the rest of the string is kept).
 */
TEST_P(EvalExpressionsTest, ScalarFunctionRegexpReplaceWholeMatch)
{
  using strings     = cudf::test::strings_column_wrapper;
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  std::string const q28 = R"(^https?://(?:www\.)?([^/]+)/.*\Z)";
  struct regexp_case {
    strings input;
    gqe::regexp_replace_expression expression;
    strings expected;
  };
  std::vector<regexp_case> cases;
  cases.push_back({strings({"http://www.a.com/x",
                            "https://b.org/",
                            "http://www./FRANCE",
                            "https://www.www.c/p",
                            "http://d/p\n",
                            "",
                            "",
                            "ftp://e/x",
                            "http://www.f.com",
                            "https://\xc3\xa9.fr/\xc3\xbc",
                            "http://x.y/a\nb",
                            "http:///p"},
                           {1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1}),
                   gqe::regexp_replace_expression(column, q28, R"(\1)", -1),
                   strings({"a.com",
                            "b.org",
                            "www.",
                            "www.c",
                            "http://d/p\n",
                            "",
                            "",
                            "ftp://e/x",
                            "http://www.f.com",
                            "\xc3\xa9.fr",
                            "http://x.y/a\nb",
                            "http:///p"},
                           {1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1})});
  cases.push_back(
    {strings({"ab-12", "ab-", "-12", "x-1y", "", "zz-007", "q-9\n"}, {1, 1, 1, 1, 0, 1, 1}),
     gqe::regexp_replace_expression(column, R"(^([a-z]+)-([0-9]+)\Z)", R"(\2)", -1),
     strings({"12", "ab-", "-12", "x-1y", "", "007", "q-9\n"}, {1, 1, 1, 1, 0, 1, 1})});
  cases.push_back({strings({"http://a/", "https://www.b/c"}),
                   gqe::regexp_replace_expression(column, q28, R"(\1)", -1),
                   strings({"a", "b"})});
  cases.push_back({strings({"", ""}, {0, 0}),
                   gqe::regexp_replace_expression(column, q28, R"(\1)", -1),
                   strings({"", ""}, {0, 0})});
  cases.push_back({strings({"ab-12", "AB-1", "", "c-"}, {1, 1, 0, 1}),
                   gqe::regexp_replace_expression(column, "^([a-z]+)-", R"(\1)", -1),
                   strings({"ab12", "AB-1", "", "c"}, {1, 1, 0, 1})});
  for (auto const& [input, expression, expected] : cases) {
    auto const table = cudf::table_view{{input}};
    std::vector<gqe::expression const*> const expressions{&expression};
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, evaluated.evaluated_result[0]);
  }
  // A sliced input (column offset 2): rows 2..7 of the first case.
  auto const& first = cases[0];
  auto const sliced = cudf::slice(first.input, {2, 8})[0];
  std::vector<gqe::expression const*> const expressions{&first.expression};
  auto evaluated = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(cudf::table_view{{sliced}}), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    strings({"www.", "www.c", "http://d/p\n", "", "", "ftp://e/x"}, {1, 1, 1, 1, 0, 1}),
    evaluated.evaluated_result[0]);
}

namespace {

/**
 * @brief `value IN (options)` as gqe::substrait_parser builds it (`construct_or_eq_list_expression`):
 * a right-deep OR of `value = option` from the last option to the first, each with its own clone of
 * `value`. With `reversed`, every second comparison is `option = value`.
 */
std::shared_ptr<gqe::expression> make_in_list(gqe::expression const& value,
                                              std::vector<std::shared_ptr<gqe::expression>> options,
                                              bool reversed = false)
{
  std::shared_ptr<gqe::expression> result;
  for (std::size_t i = 0; i < options.size(); ++i) {
    std::shared_ptr<gqe::expression> lhs = value.clone();
    std::shared_ptr<gqe::expression> rhs = options[options.size() - 1 - i];
    if (reversed && i % 2 == 1) { std::swap(lhs, rhs); }
    auto equal = std::make_shared<gqe::equal_expression>(std::move(lhs), std::move(rhs));
    result     = result ? std::make_shared<gqe::logical_or_expression>(std::move(equal), result)
                        : std::shared_ptr<gqe::expression>(std::move(equal));
  }
  return result;
}

}  // namespace

/**
 * P-STRING fixture (perf phase H4 #8): a long IN list (20 options, gqe::substrait_parser's OR of
 * equalities) has SQL's three-valued result, DuckDB 1.5.6's: TRUE on a match, NULL for a NULL
 * value, and for no match NULL if an option is NULL, else FALSE; NOT IN negates it (NULL stays
 * NULL). Values: an INT64 column, a substring (an expression evaluated per row, cloned per option
 * as the parser does), DECIMAL64, comparisons written either way round, and a list whose value
 * differs in one option (not one value, the plain OR).
 */
TEST_P(EvalExpressionsTest, LongInListMembership)
{
  std::vector<std::shared_ptr<gqe::expression>> numbers;
  for (std::int64_t v = 100; v < 120; ++v) {
    numbers.push_back(std::make_shared<gqe::literal_expression<std::int64_t>>(v));
  }
  auto with_null = numbers;
  with_null.insert(with_null.begin() + 7,
                   std::make_shared<gqe::literal_expression<std::int64_t>>(0, true));
  column_wrapper<std::int64_t> const ints({100, 119, 105, 120, 0, -1, 0}, {1, 1, 1, 1, 0, 1, 1});
  gqe::column_reference_expression const column0(0);
  using bools = column_wrapper<bool>;
  {
    auto const in_list   = make_in_list(column0, numbers);
    auto const in_null   = make_in_list(column0, with_null, true);
    auto const not_in    = gqe::not_expression(make_in_list(column0, with_null));
    auto const table     = cudf::table_view{{ints}};
    std::vector<gqe::expression const*> const expressions{in_list.get(), in_null.get(), &not_in};
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      bools({true, true, true, false, false, false, false}, {1, 1, 1, 1, 0, 1, 1}),
      evaluated.evaluated_result[0]);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      bools({true, true, true, false, false, false, false}, {1, 1, 1, 0, 0, 0, 0}),
      evaluated.evaluated_result[1]);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      bools({false, false, false, false, false, false, false}, {1, 1, 1, 0, 0, 0, 0}),
      evaluated.evaluated_result[2]);
  }
  {
    // substr(s, 0, 3) IN ('a00', ..., 'a19'): DuckDB substr(s, 1, 3).
    std::vector<std::shared_ptr<gqe::expression>> prefixes;
    for (int v = 0; v < 20; ++v) {
      prefixes.push_back(std::make_shared<gqe::literal_expression<std::string>>(
        std::string{"a"} + static_cast<char>('0' + v / 10) + static_cast<char>('0' + v % 10)));
    }
    cudf::test::strings_column_wrapper const words(
      {"a00x", "a19", "a2", "", "b05", "a07\xc3\xa4", "a20"}, {1, 1, 1, 1, 0, 1, 1});
    gqe::substr_expression const prefix(std::make_shared<gqe::column_reference_expression>(0), 0, 3);
    auto const in_list = make_in_list(prefix, prefixes, true);
    auto const table   = cudf::table_view{{words}};
    std::vector<gqe::expression const*> const expressions{in_list.get()};
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      bools({true, true, false, false, false, true, false}, {1, 1, 1, 1, 0, 1, 1}),
      evaluated.evaluated_result[0]);
  }
  {
    // DECIMAL(15, 2): 1.00, 1.01, ..., 1.19.
    std::vector<std::shared_ptr<gqe::expression>> amounts;
    for (std::int64_t v = 100; v < 120; ++v) {
      amounts.push_back(std::make_shared<gqe::literal_expression<numeric::decimal64>>(
        numeric::decimal64{numeric::scaled_integer<std::int64_t>{v, numeric::scale_type{-2}}}));
    }
    cudf::test::fixed_point_column_wrapper<std::int64_t> const decimals(
      {100, 119, 120, 10, 0}, {1, 1, 1, 1, 0}, numeric::scale_type{-2});
    auto const in_list = make_in_list(column0, amounts);
    auto const table   = cudf::table_view{{decimals}};
    std::vector<gqe::expression const*> const expressions{in_list.get()};
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bools({true, true, false, false, false}, {1, 1, 1, 1, 0}),
                                        evaluated.evaluated_result[0]);
  }
  {
    // One option compares another column: x = 100 OR ... OR y = 119 OR ... (not one value).
    column_wrapper<std::int64_t> const other({119, 0, 119, 0, 119, 0, 0});
    auto mixed = make_in_list(column0, numbers);
    auto const tail =
      std::make_shared<gqe::equal_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                              std::make_shared<gqe::literal_expression<std::int64_t>>(119));
    auto const either = gqe::logical_or_expression(mixed, tail);
    auto const table  = cudf::table_view{{ints, other}};
    std::vector<gqe::expression const*> const expressions{&either};
    auto evaluated = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      bools({true, true, true, false, true, false, false}, {1, 1, 1, 1, 1, 1, 1}),
      evaluated.evaluated_result[0]);
  }
}

/**
 * P-STRING r2 (Codex CP1 r1 major): an OR of 16 equalities whose values differ only in a CASE
 * branch that is NULL in one and '' in the other (a typed NULL string stores the empty string) is
 * no IN list: A IN (15 options) OR B = '' with A = CASE WHEN c THEN NULL ELSE substr(s, 0, 3) END
 * and B = CASE WHEN c THEN '' ELSE substr(s, 0, 3) END. Collapsed into A IN (15 options, ''), a row
 * with c gives NULL instead of TRUE. Expected: DuckDB 1.5.6 (rows 1 and 5 discriminate). The same
 * with INT64 values that differ in a NULL against a 0 literal.
 */
TEST_P(EvalExpressionsTest, LongInListKeepsValuesThatDifferInNullLiterals)
{
  using bools = column_wrapper<bool>;
  cudf::test::strings_column_wrapper const words({"a00x", "zzz", "zzz", "", "", "a01"},
                                                 {1, 1, 1, 1, 0, 1});
  column_wrapper<bool> const flags({false, true, false, false, false, true});
  auto const prefix = std::make_shared<gqe::substr_expression>(
    std::make_shared<gqe::column_reference_expression>(0), 0, 3);
  auto const flag = std::make_shared<gqe::column_reference_expression>(1);
  gqe::if_then_else_expression const a(
    flag, std::make_shared<gqe::literal_expression<std::string>>("", true), prefix);
  auto const b = std::make_shared<gqe::if_then_else_expression>(
    flag, std::make_shared<gqe::literal_expression<std::string>>(""), prefix);
  std::vector<std::shared_ptr<gqe::expression>> options;
  // 'a00' .. 'a14'.
  for (int v = 0; v < 15; ++v) {
    options.push_back(std::make_shared<gqe::literal_expression<std::string>>(
      std::string{"a"} + static_cast<char>('0' + v / 10) + static_cast<char>('0' + v % 10)));
  }
  auto const strings_or = gqe::logical_or_expression(
    make_in_list(a, options),
    std::make_shared<gqe::equal_expression>(
      b, std::make_shared<gqe::literal_expression<std::string>>("")));

  column_wrapper<std::int64_t> const ints({3, 5, 20, 0, 0, 7}, {1, 1, 1, 1, 0, 1});
  auto const int_ref = std::make_shared<gqe::column_reference_expression>(2);
  gqe::if_then_else_expression const x(
    flag, std::make_shared<gqe::literal_expression<std::int64_t>>(0, true), int_ref);
  auto const y = std::make_shared<gqe::if_then_else_expression>(
    flag, std::make_shared<gqe::literal_expression<std::int64_t>>(0), int_ref);
  std::vector<std::shared_ptr<gqe::expression>> numbers;
  for (std::int64_t v = 1; v <= 15; ++v) {
    numbers.push_back(std::make_shared<gqe::literal_expression<std::int64_t>>(v));
  }
  auto const ints_or = gqe::logical_or_expression(
    make_in_list(x, numbers),
    std::make_shared<gqe::equal_expression>(
      y, std::make_shared<gqe::literal_expression<std::int64_t>>(0)));

  auto const table = cudf::table_view{{words, flags, ints}};
  std::vector<gqe::expression const*> const expressions{&strings_or, &ints_or};
  auto evaluated = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    bools({true, true, false, true, false, true}, {1, 1, 1, 1, 0, 1}),
    evaluated.evaluated_result[0]);
  // x IN (1..15) OR y = 0: 3 TRUE; c TRUE (y = 0); 20 FALSE; 0 TRUE (y = 0); NULL; c TRUE.
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    bools({true, true, false, true, false, true}, {1, 1, 1, 1, 0, 1}),
    evaluated.evaluated_result[1]);
}

/**
 * F21a: CAST(VARCHAR AS BIGINT) of [+-]digits within the BIGINT range equals DuckDB 1.5.6, also
 * of a regexp_replace result; NULL stays NULL. Every other string fails loudly ("Conversion
 * Error"): those DuckDB refuses ('', '-', '+', overflow, '12a', non-ASCII digits) and those it
 * accepts and GQE does not (' 1', '1 ', '1_000', '1e3', '1.0', '0x1'; KNOWN-GQE-LIMITS).
 */
TEST_P(EvalExpressionsTest, CastStringToBigint)
{
  using strings     = cudf::test::strings_column_wrapper;
  auto const bigint = cudf::data_type(cudf::type_id::INT64);
  strings const text({"0",
                      "-12",
                      "007",
                      "+5",
                      "-0",
                      "-9223372036854775808",
                      "9223372036854775807",
                      "x",
                      "-0009223372036854775808",
                      "+0009223372036854775807",
                      "00000000000000000000001"},
                     {1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1});
  gqe::cast_expression const cast(std::make_shared<gqe::column_reference_expression>(0), bigint);
  // CAST(regexp_replace(s, '[^0-9-]', '', 'g') AS BIGINT): the Prod-DS shape.
  strings const dirty({"a-1b2", "x", "7 ", ""}, {1, 0, 1, 0});
  gqe::cast_expression const nested(
    std::make_shared<gqe::regexp_replace_expression>(
      std::make_shared<gqe::column_reference_expression>(0), "[^0-9-]", "", -1),
    bigint);
  auto const evaluate = [this](cudf::column_view const& input, gqe::expression const& expression) {
    auto const table = cudf::table_view{{input}};
    std::vector<gqe::expression const*> const expressions{&expression};
    return gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(table), expressions);
  };
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({int64_t{0},
                                                          int64_t{-12},
                                                          int64_t{7},
                                                          int64_t{5},
                                                          int64_t{0},
                                                          std::numeric_limits<int64_t>::min(),
                                                          std::numeric_limits<int64_t>::max(),
                                                          int64_t{0},
                                                          std::numeric_limits<int64_t>::min(),
                                                          std::numeric_limits<int64_t>::max(),
                                                          int64_t{1}},
                                                         {1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1}),
                                 evaluate(text, cast).evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({-12, 0, 7, 0}, {1, 0, 1, 0}),
                                 evaluate(dirty, nested).evaluated_result[0]);
  // No rows and only NULL rows convert.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>{},
    evaluate(strings(std::initializer_list<std::string>{}), cast).evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0}, {0, 0}),
                                 evaluate(strings({"a", "b"}, {0, 0}), cast).evaluated_result[0]);

  for (std::string const value : {"",
                                  // Codex F21a r1: beyond INT64_MIN by a digit and by one; beyond
                                  // INT64_MAX by one, also after leading zeros.
                                  "-92233720368547758080",
                                  "-9223372036854775809",
                                  "+9223372036854775808",
                                  "-00009223372036854775809",
                                  "99999999999999999999",
                                  "-",
                                  "+",
                                  "12a",
                                  "9223372036854775808",
                                  "-9223372036854775809",
                                  "\xd9\xa1",
                                  " 1",
                                  "1 ",
                                  "1_000",
                                  "1e3",
                                  "1.0",
                                  "0x1"}) {
    strings const invalid({"1", value.c_str(), "2"}, {1, 1, 0});
    try {
      std::ignore = evaluate(invalid, cast);
      ADD_FAILURE() << "'" << value << "' converted";
    } catch (std::domain_error const& error) {
      EXPECT_TRUE(std::string_view(error.what()).starts_with("Conversion Error")) << error.what();
    }
  }
  // Codex F21a r1: INT64_MIN's text with its final 8 replaced by 80 is beyond the range.
  gqe::cast_expression const widened(
    std::make_shared<gqe::regexp_replace_expression>(
      std::make_shared<gqe::column_reference_expression>(0), R"(8\Z)", "80", -1),
    bigint);
  try {
    std::ignore = evaluate(strings({"-9223372036854775808"}), widened);
    ADD_FAILURE() << "'-92233720368547758080' converted";
  } catch (std::domain_error const& error) {
    EXPECT_TRUE(std::string_view(error.what()).starts_with("Conversion Error")) << error.what();
  }
  // '7 ' after the regexp_replace of '[^0-9-]' keeps no space; '1 2' becomes '12'. A '--' fails.
  try {
    std::ignore = evaluate(strings({"a-1b2", "--"}), nested);
    ADD_FAILURE() << "'--' converted";
  } catch (std::domain_error const& error) {
    EXPECT_TRUE(std::string_view(error.what()).starts_with("Conversion Error")) << error.what();
  }
}

TEST_P(EvalExpressionsTest, ScalarFunctionDatepart)
{
  auto t1 = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>(0);
  auto t2 = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>(19358);

  cudf::timestamp_D ct1{t1};  // 1970-01-01
  cudf::timestamp_D ct2{t2};  // 2023-01-01

  auto c_0   = column_wrapper<cudf::timestamp_D>{ct1, ct2};
  auto table = cudf::table_view{{c_0}};

  auto dt_component = cudf::datetime::datetime_component::YEAR;
  auto dp_expr =
    gqe::datepart_expression(std::make_shared<gqe::column_reference_expression>(0), dt_component);
  std::vector<gqe::expression const*> expressions = {&dp_expr};

  // F38b r2: every date part is BIGINT (INT64) as in DuckDB 1.5.6.
  auto expected = column_wrapper<int64_t>{1970, 2023};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result[0]);
}

// build-091: a date part of a DATE keeps cuDF's nullability: a column without a validity mask gives
// one without a mask (as cudf::datetime::extract_datetime_component), a column with a mask but no
// NULL keeps a mask without NULLs, a NULL stays NULL, and an infinite DATE (DuckDB: NULL part)
// adds a mask to a column that had none.
TEST_P(EvalExpressionsTest, ScalarFunctionDatepartKeepsCudfNullability)
{
  using days_t      = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  constexpr int inf = std::numeric_limits<int32_t>::max();
  using component   = cudf::datetime::datetime_component;
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  auto year         = gqe::datepart_expression(column, component::YEAR);
  auto dow          = gqe::datepart_expression(column, component::WEEKDAY, true);
  std::vector<gqe::expression const*> const parts = {&year, &dow};
  // 1970-01-01 (Thursday), 2023-01-01 (Sunday)
  std::vector<cudf::timestamp_D> const days{cudf::timestamp_D{days_t{0}},
                                            cudf::timestamp_D{days_t{19358}}};

  auto plain       = column_wrapper<cudf::timestamp_D>(days.begin(), days.end());
  auto plain_table = cudf::table_view{{plain}};
  auto result =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(plain_table), parts);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>{1970, 2023}, result.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>{4, 0}, result.evaluated_result[1]);

  std::vector<bool> const all_valid{true, true};
  auto masked = column_wrapper<cudf::timestamp_D>(days.begin(), days.end(), all_valid.begin());
  auto masked_table = cudf::table_view{{masked}};
  result =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(masked_table), parts);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({1970, 2023}, all_valid.begin()),
                                 result.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({4, 0}, all_valid.begin()),
                                 result.evaluated_result[1]);

  std::vector<bool> const second_null{true, false};
  auto with_null = column_wrapper<cudf::timestamp_D>(days.begin(), days.end(), second_null.begin());
  auto with_null_table = cudf::table_view{{with_null}};
  result               = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(with_null_table), parts);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({1970, 0}, second_null.begin()),
                                 result.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({4, 0}, second_null.begin()),
                                 result.evaluated_result[1]);

  std::vector<cudf::timestamp_D> const infinite_days{cudf::timestamp_D{days_t{0}},
                                                     cudf::timestamp_D{days_t{inf}}};
  auto infinite       = column_wrapper<cudf::timestamp_D>(infinite_days.begin(), infinite_days.end());
  auto infinite_table = cudf::table_view{{infinite}};
  result              = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(infinite_table), parts);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({1970, 0}, second_null.begin()),
                                 result.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({4, 0}, second_null.begin()),
                                 result.evaluated_result[1]);
}

// F38b: DuckDB's DOW (Sunday = 0 to Saturday = 6) is cuDF's ISO weekday modulo 7, for days and
// microseconds before and after 1970; NULLs stay NULL. ISODOW keeps Sunday = 7.
TEST_P(EvalExpressionsTest, ScalarFunctionDatepartDayOfWeek)
{
  using days_t   = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  using micros_t = cuda::std::chrono::duration<int64_t, cuda::std::micro>;
  // F38b r2 (Codex review-f38b-r1): both columns have six rows; every part is BIGINT (INT64) as in
  // DuckDB 1.5.6.
  // 1970-01-01 (Thursday), 1970-01-03 (Saturday), 1970-01-04 (Sunday), 1970-01-05 (Monday),
  // 1969-12-28 (Sunday), NULL
  auto dates = column_wrapper<cudf::timestamp_D>(
    {cudf::timestamp_D{days_t{0}},
     cudf::timestamp_D{days_t{2}},
     cudf::timestamp_D{days_t{3}},
     cudf::timestamp_D{days_t{4}},
     cudf::timestamp_D{days_t{-4}},
     cudf::timestamp_D{days_t{0}}},
    {true, true, true, true, true, false});
  // -1 us (1969-12-31 23:59:59.999999, Wednesday), 1970-01-04 00:00:00 (Sunday), one microsecond
  // before it (Saturday), 2024-06-02 23:59:59.999999 (Sunday), 1969-12-28 00:00:00 (Sunday), NULL
  constexpr int64_t day = 86'400'000'000;
  auto stamps           = column_wrapper<cudf::timestamp_us>(
    {cudf::timestamp_us{micros_t{-1}},
     cudf::timestamp_us{micros_t{3 * day}},
     cudf::timestamp_us{micros_t{3 * day - 1}},
     cudf::timestamp_us{micros_t{19876 * day + day - 1}},
     cudf::timestamp_us{micros_t{-4 * day}},
     cudf::timestamp_us{micros_t{0}}},
    {true, true, true, true, true, false});
  auto table = cudf::table_view{{dates, stamps}};

  using component    = cudf::datetime::datetime_component;
  auto const column  = [](cudf::size_type i) {
    return std::make_shared<gqe::column_reference_expression>(i);
  };
  auto dow_d   = gqe::datepart_expression(column(0), component::WEEKDAY, true);
  auto iso_d   = gqe::datepart_expression(column(0), component::WEEKDAY);
  auto year_d  = gqe::datepart_expression(column(0), component::YEAR);
  auto dow_us  = gqe::datepart_expression(column(1), component::WEEKDAY, true);
  auto iso_us  = gqe::datepart_expression(column(1), component::WEEKDAY);
  std::vector<gqe::expression const*> expressions = {&dow_d, &iso_d, &year_d, &dow_us, &iso_us};
  for (auto const* expression : expressions) {
    EXPECT_EQ(expression->data_type({cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                     cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}}),
              cudf::data_type{cudf::type_id::INT64});
  }

  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  std::vector<bool> const valid{true, true, true, true, true, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({4, 6, 0, 1, 0, 0}, valid.begin()),
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({4, 6, 7, 1, 7, 0}, valid.begin()),
                                 evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>({1970, 1970, 1970, 1970, 1969, 0}, valid.begin()),
    evaluated.evaluated_result[2]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({3, 0, 6, 0, 0, 0}, valid.begin()),
                                 evaluated.evaluated_result[3]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({3, 7, 6, 7, 7, 0}, valid.begin()),
                                 evaluated.evaluated_result[4]);
  auto const child = dow_d.children()[0]->to_string();
  EXPECT_EQ(dow_d.to_string(), "date_part(" + child + ", DOW)");
  EXPECT_EQ(iso_d.to_string(), "date_part(" + child + ", ISODOW)");
  EXPECT_THROW(std::ignore = gqe::datepart_expression(column(0), component::DAY, true),
               std::invalid_argument);

  // All-NULL and empty inputs.
  for (cudf::size_type const rows : {3, 0}) {
    SCOPED_TRACE(rows);
    std::vector<cudf::timestamp_D> values(static_cast<std::size_t>(rows),
                                          cudf::timestamp_D{days_t{3}});
    std::vector<bool> const none(static_cast<std::size_t>(rows), false);
    auto nulls = column_wrapper<cudf::timestamp_D>(values.begin(), values.end(), none.begin());
    auto null_table = cudf::table_view{{nulls}};
    std::vector<gqe::expression const*> const date_parts = {&dow_d, &iso_d};
    auto result = gqe::evaluate_expressions(
      this->optimization_params, gqe::expression_input(null_table), date_parts);
    std::vector<int64_t> const zeros(static_cast<std::size_t>(rows), 0);
    for (std::size_t i = 0; i < date_parts.size(); ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(
        column_wrapper<int64_t>(zeros.begin(), zeros.end(), none.begin()),
        result.evaluated_result[i]);
    }
  }
}

/**
 * F38b r2 (Codex review-f38b-r1): DuckDB 1.5.6's DATE infinity and -infinity are the days
 * +-2147483647; every part of them is NULL. The finite DATEs reach the days +-2147483646
 * (5881580-07-10, 5877642-06-25 BC), where DuckDB's DOW and ISODOW are 4 and its YEAR is BIGINT.
 * cuDF's year, month and day are INT16 and exact only for the years -32767 to 32767 (the days
 * -12687428 to 11248737): GQE computes the day of the week of a DATE itself and refuses YEAR, MONTH
 * and DAY of a finite DATE beyond that range loudly.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionDatepartOfInfiniteAndFarDates)
{
  using days_t = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  constexpr int infinity = std::numeric_limits<int32_t>::max();
  auto const dates_of    = [](std::vector<int> const& days, std::vector<bool> const& valid) {
    std::vector<cudf::timestamp_D> values;
    for (auto const d : days) {
      values.emplace_back(days_t{d});
    }
    return column_wrapper<cudf::timestamp_D>(values.begin(), values.end(), valid.begin());
  };
  using component   = cudf::datetime::datetime_component;
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  auto dow          = gqe::datepart_expression(column, component::WEEKDAY, true);
  auto iso          = gqe::datepart_expression(column, component::WEEKDAY);
  auto year         = gqe::datepart_expression(column, component::YEAR);
  auto month        = gqe::datepart_expression(column, component::MONTH);
  auto day          = gqe::datepart_expression(column, component::DAY);
  auto hour         = gqe::datepart_expression(column, component::HOUR);

  // infinity, -infinity, the last and first finite days, 32767-12-31, -32767-01-01, NULL
  std::vector<bool> const valid{true, true, true, true, true, true, false};
  auto far = dates_of({infinity, -infinity, infinity - 1, 1 - infinity, 11248737, -12687428, 0},
                      valid);
  auto far_table = cudf::table_view{{far}};
  std::vector<gqe::expression const*> const weekdays = {&dow, &iso, &hour};
  auto result =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(far_table), weekdays);
  std::vector<bool> const finite{false, false, true, true, true, true, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0, 4, 4, 0, 6, 0}, finite.begin()),
                                 result.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0, 4, 4, 7, 6, 0}, finite.begin()),
                                 result.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0, 0, 0, 0, 0, 0}, finite.begin()),
                                 result.evaluated_result[2]);

  // Within cuDF's range and the infinities: YEAR, MONTH and DAY as DuckDB, the infinities NULL.
  std::vector<bool> const in_range_valid{true, true, true, true, false};
  auto in_range = dates_of({infinity, -infinity, 11248737, -12687428, 0}, in_range_valid);
  auto in_range_table = cudf::table_view{{in_range}};
  std::vector<gqe::expression const*> const ymd = {&year, &month, &day};
  result                                        = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(in_range_table), ymd);
  std::vector<bool> const in_range_finite{false, false, true, true, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>({0, 0, 32767, -32767, 0}, in_range_finite.begin()),
    result.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0, 12, 1, 0}, in_range_finite.begin()),
                                 result.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({0, 0, 31, 1, 0}, in_range_finite.begin()),
                                 result.evaluated_result[2]);

  // One finite DATE beyond cuDF's range (32768-01-01; DuckDB's year 32768) fails loudly.
  for (auto const beyond : {11248738, -12687429, infinity - 1}) {
    SCOPED_TRACE(beyond);
    auto beyond_column = dates_of({0, beyond}, {true, true});
    auto beyond_table  = cudf::table_view{{beyond_column}};
    for (auto const* part : ymd) {
      std::vector<gqe::expression const*> const one{part};
      EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                     this->optimization_params, gqe::expression_input(beyond_table), one),
                   std::domain_error);
    }
  }
}

/**
 * F43d (MLFE uc03): DuckDB 1.5.6's EXTRACT(WEEK) of a DATE, the ISO 8601 week, is the day of the
 * year of the week's Thursday divided into weeks. The expected weeks are DuckDB's
 * ($SP/f43/uc03/cxx_weeks.py): ISO year boundaries (1969/70, 1992/93 with a week 53 into 1993,
 * 1996/97, 1997/98, 2008/09, 2009/10), the years 0 and -1 (proleptic Gregorian, 1 BC is 0), a
 * negative year, and the first and last days GQE takes (-32767-01-04, 32767-12-28). The
 * infinities and NULL are NULL. A finite DATE whose week's Thursday may be beyond cuDF's years
 * fails loudly, and the WEEK of a TIMESTAMP is refused.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionDatepartIsoWeek)
{
  using days_t           = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  constexpr int infinity = std::numeric_limits<int32_t>::max();
  auto const dates_of    = [](std::vector<int> const& days, std::vector<bool> const& valid) {
    std::vector<cudf::timestamp_D> values;
    for (auto const d : days) {
      values.emplace_back(days_t{d});
    }
    return column_wrapper<cudf::timestamp_D>(values.begin(), values.end(), valid.begin());
  };
  using component   = cudf::datetime::datetime_component;
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  auto week         = gqe::datepart_expression(column, component::DAY, false, true);
  auto day          = gqe::datepart_expression(column, component::DAY);
  EXPECT_TRUE(week.iso_week());
  EXPECT_FALSE(day.iso_week());
  EXPECT_EQ(week.to_string(), "date_part(" + column->to_string() + ", WEEK)");
  EXPECT_EQ(week.data_type({cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}}).id(),
            cudf::type_id::INT64);
  EXPECT_THROW(std::ignore = gqe::datepart_expression(column, component::YEAR, false, true),
               std::invalid_argument);

  std::vector<int> days{0,        -1,      -3,      -4,      14242,      14609,    14612,
                        14613,    8401,    8400,    8399,    8398,       8364,     8365,
                        9860,     9861,    10225,   10226,   -719528,    -719529,  -719162,
                        -1000000, 11248734, -12687425, 11248733, -12687424};
  std::vector<int64_t> weeks{1, 1, 1, 52, 1, 53, 53, 1, 53, 53, 53, 53, 48,
                             48, 1, 1, 1, 1, 52, 52, 1, 6, 52, 1, 52, 1};
  std::vector<bool> valid(days.size(), true);
  // infinity, -infinity, NULL
  days.insert(days.end(), {infinity, -infinity, 0});
  weeks.insert(weeks.end(), {0, 0, 0});
  valid.insert(valid.end(), {true, true, false});
  std::vector<bool> finite(valid);
  finite[finite.size() - 3] = false;
  finite[finite.size() - 2] = false;
  auto dates                = dates_of(days, valid);
  auto table                = cudf::table_view{{dates}};
  std::vector<gqe::expression const*> const expressions{&week, &day};
  auto result =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>(weeks.begin(), weeks.end(), finite.begin()),
    result.evaluated_result[0]);

  // build-093b (memcheck): NULL rows whose stored days are far outside cuDF's calendar, the
  // infinities and a NULL first row; only checked finite days reach cuDF's day_of_year.
  auto far_nulls = dates_of({std::numeric_limits<int32_t>::min(), 8401, infinity - 1, -infinity,
                             -infinity + 1, 0, infinity},
                            {false, true, false, true, false, true, true});
  auto far_nulls_table = cudf::table_view{{far_nulls}};
  std::vector<gqe::expression const*> const week_only{&week};
  auto far_result = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(far_nulls_table), week_only);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>({0, 53, 0, 0, 0, 1, 0}, {false, true, false, false, false, true, false}),
    far_result.evaluated_result[0]);

  // One day beyond -32767-01-04 or 32767-12-28 fails loudly, also next to a valid day.
  for (auto const beyond : {11248735, -12687426, 11248737, -12687428, infinity - 1}) {
    SCOPED_TRACE(beyond);
    auto beyond_column = dates_of({0, beyond}, {true, true});
    auto beyond_table  = cudf::table_view{{beyond_column}};
    std::vector<gqe::expression const*> const one{&week};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   this->optimization_params, gqe::expression_input(beyond_table), one),
                 std::domain_error);
  }

  // The WEEK of a TIMESTAMP is not GQE's.
  auto stamps = column_wrapper<cudf::timestamp_us>({cudf::timestamp_us{cudf::duration_us{0}}});
  auto stamps_table = cudf::table_view{{stamps}};
  std::vector<gqe::expression const*> const one{&week};
  EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                 this->optimization_params, gqe::expression_input(stamps_table), one),
               std::invalid_argument);
}

/**
 * F43d (MLFE uc03): `lower` of ASCII text is DuckDB 1.5.6's (`lower('AbC xyZ_09-')` is
 * 'abc xyz_09-'); NULL stays NULL. A string with a non-ASCII byte (DuckDB maps 'É' to 'é' by
 * utf8proc) fails instead of answering, also next to ASCII strings and after a NULL.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionLowerOfAscii)
{
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  auto lower        = gqe::lower_expression(column);
  EXPECT_EQ(lower.to_string(), "lower(" + column->to_string() + ")");
  EXPECT_EQ(lower.data_type({cudf::data_type{cudf::type_id::STRING}}).id(), cudf::type_id::STRING);
  EXPECT_THROW(std::ignore = lower.data_type({cudf::data_type{cudf::type_id::INT32}}),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = gqe::lower_expression(nullptr), std::invalid_argument);

  auto ascii = cudf::test::strings_column_wrapper(
    {"AbC xyZ_09-", "", "HOME & GARDEN", "x", "@[`{"}, {1, 1, 1, 0, 1});
  auto table = cudf::table_view{{ascii}};
  std::vector<gqe::expression const*> const expressions{&lower};
  auto result =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::test::strings_column_wrapper({"abc xyz_09-", "", "home & garden", "", "@[`{"},
                                       {1, 1, 1, 0, 1}),
    result.evaluated_result[0]);

  for (auto const* other : {"\xc3\x89", "abc\xc3\xa9", "\xe2\x82\xac", "\xf0\x9d\x84\x9e"}) {
    SCOPED_TRACE(other);
    auto mixed = cudf::test::strings_column_wrapper({"A", "B", other}, {1, 0, 1});
    auto mixed_table = cudf::table_view{{mixed}};
    EXPECT_THROW(std::ignore = gqe::evaluate_expressions(
                   this->optimization_params, gqe::expression_input(mixed_table), expressions),
                 std::domain_error);
  }
}

/**
 * F43e (MLFE uc06): DuckDB 1.5.6's DATE - DATE is the BIGINT difference of the day numbers, also
 * for the infinities ('infinity' - '-infinity' is 4294967294, '-infinity' - 1970-01-01 is
 * -2147483647) and DuckDB's first and last finite DATEs (4294967292); NULL if either is NULL. A
 * non-DATE input is refused.
 */
TEST_P(EvalExpressionsTest, ScalarFunctionDateDiffDays)
{
  using days_t           = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  constexpr int infinity = std::numeric_limits<int32_t>::max();
  auto const dates_of    = [](std::vector<int> const& days, std::vector<bool> const& valid) {
    std::vector<cudf::timestamp_D> values;
    for (auto const d : days) {
      values.emplace_back(days_t{d});
    }
    return column_wrapper<cudf::timestamp_D>(values.begin(), values.end(), valid.begin());
  };
  std::vector<bool> const valid_a{true, true, true, true, true, false, true, true};
  std::vector<bool> const valid_b{true, true, true, true, true, true, false, true};
  auto a = dates_of({8, 4, infinity, -infinity, infinity - 1, 0, 3, infinity}, valid_a);
  auto b = dates_of({4, 8, -infinity, 0, 1 - infinity, 1, 0, infinity}, valid_b);
  auto table = cudf::table_view{{a, b}};
  auto diff  = gqe::date_diff_days_expression(std::make_shared<gqe::column_reference_expression>(0),
                                             std::make_shared<gqe::column_reference_expression>(1));
  auto const date_type = cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
  EXPECT_EQ(diff.data_type({date_type, date_type}).id(), cudf::type_id::INT64);
  EXPECT_THROW(std::ignore = diff.data_type({date_type, cudf::data_type{cudf::type_id::INT32}}),
               std::invalid_argument);
  std::vector<gqe::expression const*> const expressions{&diff};
  auto result =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);
  std::vector<bool> const valid{true, true, true, true, true, false, false, true};
  std::vector<int64_t> const differences{4, -4, 4294967294, -2147483647, 4294967292, 0, 0, 0};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>(differences.begin(), differences.end(), valid.begin()),
    result.evaluated_result[0]);

  // A DATE literal operand is filled to a column.
  auto literal_diff = gqe::date_diff_days_expression(
    std::make_shared<gqe::column_reference_expression>(0),
    std::make_shared<gqe::literal_expression<cudf::timestamp_D>>(cudf::timestamp_D{days_t{4}}));
  std::vector<gqe::expression const*> const literal_expressions{&literal_diff};
  result = gqe::evaluate_expressions(
    this->optimization_params, gqe::expression_input(table), literal_expressions);
  std::vector<int64_t> const shifted{
    4, 0, 2147483643, -2147483651, 2147483642, 0, -1, 2147483643};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    column_wrapper<int64_t>(shifted.begin(), shifted.end(), valid_a.begin()),
    result.evaluated_result[0]);
}

TEST_P(EvalExpressionsTest, LogicalOperators)
{
  // [true, false, null]
  auto c_0 = column_wrapper<bool>{{true, false, true}, {true, true, false}};
  // [null, null, null]
  auto c_1   = column_wrapper<bool>{{false, true, true}, {false, false, false}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto and_expr =
    gqe::logical_and_expression(std::make_shared<gqe::column_reference_expression>(0),
                                std::make_shared<gqe::column_reference_expression>(1));
  auto or_expr = gqe::logical_or_expression(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> expressions = {&and_expr, &or_expr};

  // [null, false, null]
  auto expected_and = column_wrapper<bool>{{false, false, false}, {false, true, false}};
  // [true, null, null]
  auto expected_or = column_wrapper<bool>{{true, true, true}, {true, false, false}};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_and, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_or, evaluated.evaluated_result[1]);
}

TEST_P(EvalExpressionsTest, IsNull)
{
  auto c_0 = column_wrapper<int32_t>({1, 2, 3, 4, 5}, {false, true, false, true, false});
  auto c_1 = cudf::test::strings_column_wrapper({"azaa", "ababaabba", "aaxa", "fsadfsa", "dsfdsaf"},
                                                {true, false, true, false, true});

  auto table = cudf::table_view{{c_0, c_1}};

  auto is_null_expr_0 =
    gqe::is_null_expression(std::make_shared<gqe::column_reference_expression>(0));
  auto is_null_expr_1 =
    gqe::is_null_expression(std::make_shared<gqe::column_reference_expression>(1));

  std::vector<gqe::expression const*> expressions = {&is_null_expr_0, &is_null_expr_1};
  auto evaluated =
    gqe::evaluate_expressions(this->optimization_params, gqe::expression_input(table), expressions);

  auto expected_0 = column_wrapper<bool>{{true, false, true, false, true}, {1, 1, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_0, evaluated.evaluated_result[0]);

  auto expected_1 = column_wrapper<bool>{{false, true, false, true, false}, {1, 1, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_1, evaluated.evaluated_result[1]);
}

TEST_P(EvalExpressionsTest, ExplicitStreamAndResultResource)
{
  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto table = cudf::table_view{{c_0}};

  auto col_ref = std::make_shared<gqe::column_reference_expression>(0);
  auto literal = std::make_shared<gqe::literal_expression<int32_t>>(3);
  auto equal   = gqe::equal_expression(col_ref, literal);
  std::vector<gqe::expression const*> expressions{&equal};

  rmm::cuda_stream stream;
  rmm::mr::tracking_resource_adaptor result_mr{cudf::get_current_device_resource_ref()};
  auto evaluated = gqe::evaluate_expressions(
    optimization_params, gqe::expression_input(table), expressions, stream, result_mr);
  stream.synchronize();

  auto expected = column_wrapper<bool>{true, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result.front());
  EXPECT_TRUE(result_mr.get_outstanding_allocations().contains(
    const_cast<void*>(evaluated.evaluated_result.front().head())));
}

TEST_P(EvalExpressionsTest, FallbackUsesExplicitStream)
{
  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto table = cudf::table_view{{c_0}};

  auto col_ref = std::make_shared<gqe::column_reference_expression>(0);
  auto literal = std::make_shared<gqe::literal_expression<int64_t>>(3);
  auto equal   = gqe::equal_expression(col_ref, literal);
  std::vector<gqe::expression const*> expressions{&equal};

  rmm::cuda_stream stream;
  auto evaluated = gqe::evaluate_expressions(optimization_params,
                                             gqe::expression_input(table),
                                             expressions,
                                             stream,
                                             cudf::get_current_device_resource_ref());
  stream.synchronize();

  auto expected = column_wrapper<bool>{true, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, evaluated.evaluated_result.front());
}

TEST_P(EvalExpressionsTest, ReusesFallbackPlanWithNullableInputViews)
{
  cudf::test::strings_column_wrapper original{"éclair", "banana", "東京"};
  cudf::test::strings_column_wrapper nullable{{"éclair", "banana", "東京"}, {true, false, true}};
  gqe::expression_input input{cudf::table_view{{original}}};
  auto expression =
    gqe::substr_expression(std::make_shared<gqe::column_reference_expression>(0), 0, 1);
  rmm::cuda_stream stream;
  gqe::expression_evaluator evaluator{input, &expression, optimization_params.use_ast_jit, stream};
  column_wrapper<bool> selection{true, false, true};
  EXPECT_EQ(evaluator.try_evaluate_masked_projection(selection), nullptr);
  auto [view, owner] =
    evaluator.evaluate(optimization_params.filter_use_like_shift_and, cudf::table_view{{nullable}});
  stream.synchronize();
  cudf::test::strings_column_wrapper expected{{"é", "b", "東"}, {true, false, true}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, view);
  auto [original_view, original_owner] =
    evaluator.evaluate(optimization_params.filter_use_like_shift_and);
  stream.synchronize();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL((cudf::test::strings_column_wrapper{"é", "b", "東"}),
                                 original_view);
  column_wrapper<int32_t> wrong_type{1, 2, 3};
  EXPECT_THROW((void)evaluator.evaluate(false, cudf::table_view{{wrong_type}}),
               std::invalid_argument);
  cudf::test::strings_column_wrapper wrong_size{"one"};
  EXPECT_THROW((void)evaluator.evaluate(false, cudf::table_view{{wrong_size}}),
               std::invalid_argument);
}

/**
 * @brief Check decimal representation writes, scale, and nulls through masked projection.
 * @tparam Rep The decimal representation type, int32_t or int64_t.
 */
template <typename Rep>
void check_masked_decimal_projection()
{
  numeric::scale_type const scale{-2};
  cudf::test::fixed_point_column_wrapper<Rep> values{
    {999, 100, -250, 300, 400, 500, 625, 888},
    {true, true, true, false, true, true, true, true},
    scale};
  // Selecting the source-null row makes the evaluator produce a null decimal result.
  column_wrapper<bool> selection{{false, false, true, true, true, false, true, true, false, false},
                                 {true, true, true, true, true, true, false, true, true, true}};
  // Different slice offsets exercise both decimal data addressing and selection validity.
  auto const value_slice = cudf::slice(values, {1, 7}).front();
  auto const mask_slice  = cudf::slice(selection, {2, 8}).front();
  cudf::table_view const table{{value_slice}};
  gqe::expression_input const input{table};
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  gqe::add_expression const expression{column, column};
  rmm::cuda_stream stream;
  gqe::expression_evaluator evaluator{input, &expression, false, stream};
  auto result = evaluator.try_evaluate_masked_projection(mask_slice);
  ASSERT_NE(result, nullptr) << "Decimal coverage must exercise masked evaluation, not fallback";
  stream.synchronize();

  cudf::test::fixed_point_column_wrapper<Rep> expected{
    {200, -500, 0, 0, 0, 1250}, {true, true, false, false, false, true}, scale};
  EXPECT_EQ(result->type().id(), value_slice.type().id());
  EXPECT_EQ(result->type().scale(), -2);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
}

TEST(EvalExpressionsTest, MaskedDecimal32ProjectionKeepsValuesScaleAndNulls)
{
  check_masked_decimal_projection<int32_t>();
}

TEST(EvalExpressionsTest, MaskedDecimal64ProjectionKeepsValuesScaleAndNulls)
{
  check_masked_decimal_projection<int64_t>();
}

TEST(EvalExpressionsTest, MaskedAstAdaptsToSharedMemoryLimits)
{
  int device_id;
  GQE_CUDA_TRY(cudaGetDevice(&device_id));
  int shared_memory_limit;
  GQE_CUDA_TRY(
    cudaDeviceGetAttribute(&shared_memory_limit, cudaDevAttrMaxSharedMemoryPerBlock, device_id));
  rmm::cuda_stream stream;
  auto const mr           = cudf::get_current_device_resource_ref();
  constexpr int row_count = 257;
  std::vector<int32_t> values(row_count);
  std::vector<bool> validity(row_count), selected(row_count);
  for (int row = 0; row < row_count; ++row) {
    values[row]   = row % 7;
    validity[row] = row % 5 != 0;
    selected[row] = row % 3 != 0;
  }
  column_wrapper<int32_t> input(values.begin(), values.end(), validity.begin());
  column_wrapper<bool> selection(selected.begin(), selected.end());
  cudf::table_view const table{{input}};

  // Keep each left-hand sum live while descending into the right subtree. A simple
  // left-associated chain would reuse scratch slots instead of exercising the limit.
  for (int target_threads : {96, 16}) {
    SCOPED_TRACE(target_threads);
    auto const depth = shared_memory_limit /
                         (target_threads * sizeof(cudf::ast::detail::IntermediateDataType<true>)) +
                       1;
    cudf::ast::tree tree;
    auto const& column                      = tree.emplace<cudf::ast::column_reference>(0);
    cudf::ast::expression const* expression = &column;
    for (size_t level = 0; level < depth; ++level) {
      auto const& left =
        tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::ADD, column, column);
      expression =
        &tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::ADD, left, *expression);
    }
    cudf::ast::detail::expression_parser parser{*expression, table, true, stream, mr};
    ASSERT_GT(parser.shmem_per_thread * target_threads, shared_memory_limit);
    ASSERT_LE(parser.shmem_per_thread, shared_memory_limit);
    if (target_threads == 96) {
      ASSERT_LE(parser.shmem_per_thread * 32, shared_memory_limit);
    } else {
      ASSERT_GT(parser.shmem_per_thread * 32, shared_memory_limit);
    }
    auto projection = gqe::detail::masked_projection_ast(
      table, *expression, selection, cudf::data_type{cudf::type_id::INT32}, stream, mr);
    ASSERT_NE(projection, nullptr);
    auto const& predicate =
      tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::GREATER, *expression, column);
    auto filter = gqe::detail::masked_filter_ast(
      table, predicate, selection, cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
    ASSERT_NE(filter, nullptr);
    stream.synchronize();

    std::vector<int32_t> expected_values(row_count);
    std::vector<bool> expected_validity(row_count), expected_filter(row_count);
    for (int row = 0; row < row_count; ++row) {
      expected_values[row]   = values[row] * static_cast<int32_t>(2 * depth + 1);
      expected_validity[row] = selected[row] && validity[row];
      expected_filter[row]   = expected_validity[row] && values[row] > 0;
    }
    column_wrapper<int32_t> expected_projection(
      expected_values.begin(), expected_values.end(), expected_validity.begin());
    column_wrapper<bool> expected_mask(expected_filter.begin(), expected_filter.end());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_projection, projection->view());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_mask, filter->view());
  }
}

TEST_P(EvalExpressionsTest, MaskedStringComparisonHandlesSelectionNullability)
{
  if (optimization_params.use_ast_jit) return;
  cudf::test::strings_column_wrapper values{"é", "é", "x", "é"};
  gqe::expression_input input{cudf::table_view{{values}}};
  auto expression =
    gqe::equal_expression(std::make_shared<gqe::column_reference_expression>(0),
                          std::make_shared<gqe::literal_expression<std::string>>("é"));
  rmm::cuda_stream stream;
  gqe::expression_evaluator evaluator{input, &expression, false, stream};
  for (bool has_nulls : {false, true}) {
    column_wrapper<bool> selection{{true, true, true, false}, {true, !has_nulls, true, true}};
    auto result = evaluator.try_evaluate_masked_filter(selection);
    ASSERT_NE(result, nullptr);
    stream.synchronize();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL((column_wrapper<bool>{true, !has_nulls, false, false}),
                                   result->view());
  }
}

// Test transformations which remove an expression because it cannot be used for pruning
INSTANTIATE_TEST_SUITE_P(
  ExpressionOptimizationParams,
  EvalExpressionsTest,
  testing::Values(
    expression_optimization_params{.use_ast_jit = false, .filter_use_like_shift_and = false},
    expression_optimization_params{.use_ast_jit = true, .filter_use_like_shift_and = false},
    expression_optimization_params{.use_ast_jit = false, .filter_use_like_shift_and = true},
    expression_optimization_params{.use_ast_jit = true, .filter_use_like_shift_and = true}));

// Restore the process resource after all evaluator-owned buffers have been released.
class EvalQueryStreamTest : public ::testing::Test {
 protected:
  void check_streams()
  {
    _previous_resource.emplace(rmm::mr::reset_current_device_resource());
    rmm::mr::set_current_device_resource(
      cudf::test::stream_checking_resource_adaptor{*_previous_resource, true, true});
  }

  void TearDown() override
  {
    if (_previous_resource) {
      rmm::mr::set_current_device_resource(std::move(*_previous_resource));
    }
  }

 private:
  std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> _previous_resource;
};

TEST_F(EvalQueryStreamTest, DecimalConditioningUsesQueryStream)
{
  // Mixed widths force both the column cast and the scalar conditioning fallback.
  cudf::test::fixed_point_column_wrapper<int32_t> input{{-2000, 5000, 3000, 6000},
                                                        numeric::scale_type{-3}};
  cudf::get_default_stream().sync();
  auto parameters = gqe::make_optimization_parameters(true);
  gqe::query_context query_context{parameters};
  auto const stream_handle = query_context.create_stream("decimal-conditioning-test");
  auto const stream        = stream_handle.ref();
  auto column              = std::make_shared<gqe::column_reference_expression>(0);
  auto literal             = std::make_shared<gqe::literal_expression<numeric::decimal64>>(
    numeric::decimal64{5, numeric::scale_type{-2}});
  auto expression = gqe::add_expression{column, literal};
  std::vector<gqe::expression const*> expressions{&expression};
  check_streams();
  auto evaluated = gqe::evaluate_expressions(
    parameters, gqe::expression_input{cudf::table_view{{input}}}, expressions, stream);
  EXPECT_EQ(evaluated.evaluated_result[0].type(), (cudf::data_type{cudf::type_id::DECIMAL64, -3}));
  std::vector<int64_t> actual(4);
  GQE_CUDA_TRY(cudaMemcpyAsync(actual.data(),
                               evaluated.evaluated_result[0].data<int64_t>(),
                               actual.size() * sizeof(int64_t),
                               cudaMemcpyDeviceToHost,
                               stream.get()));
  stream.sync();
  EXPECT_EQ(actual, (std::vector<int64_t>{3000, 10000, 8000, 11000}));
}

namespace {

using evidence_events = std::vector<std::pair<gqe::utility::detail::evidence_event, std::string>>;

evidence_events& recorded_evidence()
{
  static evidence_events events;
  return events;
}

void record_evidence(gqe::utility::detail::evidence_event event, std::string_view message) noexcept
{
  try {
    recorded_evidence().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief Installs the recording sink for its lifetime and removes it on any exit. */
class scoped_evidence_sink {
 public:
  scoped_evidence_sink()
  {
    recorded_evidence().clear();
    gqe::utility::detail::set_evidence_sink(&record_evidence);
  }
  ~scoped_evidence_sink() { gqe::utility::detail::set_evidence_sink(nullptr); }
  scoped_evidence_sink(scoped_evidence_sink const&)            = delete;
  scoped_evidence_sink& operator=(scoped_evidence_sink const&) = delete;
};

}  // namespace

/**
 * A reference-free literal over a zero-column input with five logical rows is filled
 * (`make_column_from_scalar`). The `expr_fill` mark ties the literal's NULL flag, its type class
 * and the row count to the expression range. Only a NULL fixed-width fill launches no kernel (the
 * null mask is set with a memset); a NULL STRING fill still fills its offsets with a kernel (SNB
 * bi-8a/8b r32/r59.project: the NULL columns of the FULL join expansion; Codex evidence-marks r1).
 * The complete event sequence is checked: each fill mark follows its fill dispatch exactly once and
 * precedes the dispatch count and the close of its own expression range. Run with GQE_EVIDENCE
 * unset (no events) and set (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, LiteralFillMarksNullFlagAndRowCount)
{
  constexpr cudf::size_type rows = 5;
  gqe::expression_binding const binding;
  cudf::table_view const no_columns{std::vector<cudf::column_view>{}};
  gqe::expression_input const input(no_columns, binding, rows);
  auto const params = gqe::make_optimization_parameters(true);

  gqe::literal_expression<int64_t> const null_literal(0, true);
  gqe::literal_expression<int64_t> const valid_literal(7);
  gqe::literal_expression<std::string> const null_string(std::string{}, true);
  std::vector<gqe::expression const*> const expressions{
    &null_literal, &valid_literal, &null_string};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r32.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, input, expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 3u);
  column_wrapper<int64_t> const expected_null({0, 0, 0, 0, 0}, {0, 0, 0, 0, 0});
  column_wrapper<int64_t> const expected_valid{7, 7, 7, 7, 7};
  cudf::test::strings_column_wrapper const expected_null_string({"", "", "", "", ""},
                                                                {0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_valid, evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null_string, evaluated.evaluated_result[2]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  evidence_events expected{
    {evidence_event::range_open, "gqe_task:r32.project#0:next:gqe::qep::project_task"},
    {evidence_event::mark, "gqe_evidence:expr_inventory:r32.project#0:3"},
  };
  for (auto const& [ordinal, fill] : std::vector<std::pair<std::string, std::string>>{
         {"0", "null:fixed"}, {"1", "valid:fixed"}, {"2", "null:string"}}) {
    std::string const site = "r32.project#0:" + ordinal;
    expected.emplace_back(evidence_event::range_open, "gqe_expr:" + site + ":literal:compute");
    expected.emplace_back(evidence_event::mark, "gqe_evidence:expr_plan:" + site + ":1:fill:cast?");
    expected.emplace_back(evidence_event::mark, "gqe_evidence:expr_dispatch:" + site + ":0:fill");
    expected.emplace_back(evidence_event::mark,
                          "gqe_evidence:expr_fill:" + site + ":" + fill + ":5");
    expected.emplace_back(evidence_event::mark, "gqe_evidence:expr_dispatches:" + site + ":1");
    expected.emplace_back(evidence_event::range_close, "");
  }
  expected.emplace_back(evidence_event::range_close, "");
  EXPECT_EQ(recorded_evidence(), expected);
}

/**
 * F40 r3 (Codex review-f40-r2): LIKE runs only GQE's shift-and kernel, so its evidence plan and
 * dispatch mark are `like_shift_and`, and no `like_cudf` exists. A pattern beyond the kernel fails
 * before its dispatch mark. Run with GQE_EVIDENCE unset (no events) and set (ctest
 * eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, LikeNamesTheImplementationThatRuns)
{
  cudf::test::strings_column_wrapper text(
    {std::string{"xabcx"}, std::string{"a\xc3\xa9"} + "c", std::string{"abc"}});
  cudf::table_view const table{{text}};
  auto const params = gqe::make_optimization_parameters(true);
  ASSERT_TRUE(params.filter_use_like_shift_and);
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  gqe::like_expression const contains(column, "%abc%", "");
  gqe::like_expression const prefix(column, "a!_%", "!");
  std::vector<gqe::expression const*> const expressions{&contains, &prefix};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r9.filter#0", "next", "gqe::qep::filter_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 2u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<bool>{1, 0, 1}, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<bool>{0, 0, 0}, evaluated.evaluated_result[1]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  auto const starts_with = [](std::string const& s, std::string const& prefix) {
    return s.rfind(prefix, 0) == 0;
  };
  auto const ends_with = [](std::string const& s, std::string const& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  for (auto const& message : recorded_evidence()) {
    EXPECT_EQ(message.second.find("like_cudf"), std::string::npos) << message.second;
  }
  for (std::string const ordinal : {"0", "1"}) {
    SCOPED_TRACE(ordinal);
    std::string const site = "r9.filter#0:" + ordinal;
    int plans              = 0;
    int dispatches         = 0;
    for (auto const& [event, message] : recorded_evidence()) {
      if (starts_with(message, "gqe_evidence:expr_plan:" + site + ":")) {
        ++plans;
        EXPECT_NE(message.find(":like_shift_and"), std::string::npos) << message;
      }
      if (starts_with(message, "gqe_evidence:expr_dispatch:" + site + ":")) {
        dispatches += ends_with(message, ":like_shift_and") ? 1 : 0;
      }
    }
    EXPECT_EQ(plans, 1);
    EXPECT_EQ(dispatches, 1);
  }
}

/**
 * F14: a cast of an integer to STRING is planned and dispatched as `cast_to_string` (cuDF's
 * `from_integers`), and a cast of a STRING to STRING as `cast_copy` (a column copy, no conversion
 * kernel). Run with GQE_EVIDENCE unset (no events) and set (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, CastToStringDispatchesFromIntegersOrCopy)
{
  column_wrapper<int32_t> integers({-1, 0, 7}, {1, 1, 0});
  cudf::test::strings_column_wrapper text({"a", "", "b"}, {1, 1, 0});
  cudf::table_view const table{{integers, text}};
  auto const params = gqe::make_optimization_parameters(true);
  auto const string = cudf::data_type(cudf::type_id::STRING);
  gqe::cast_expression const from_integer(std::make_shared<gqe::column_reference_expression>(0),
                                          string);
  gqe::cast_expression const from_string(std::make_shared<gqe::column_reference_expression>(1),
                                         string);
  std::vector<gqe::expression const*> const expressions{&from_integer, &from_string};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r7.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 2u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::strings_column_wrapper({"-1", "0", ""}, {1, 1, 0}),
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(text, evaluated.evaluated_result[1]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  evidence_events expected{
    {evidence_event::range_open, "gqe_task:r7.project#0:next:gqe::qep::project_task"},
    {evidence_event::mark, "gqe_evidence:expr_inventory:r7.project#0:2"},
  };
  for (auto const& [ordinal, kind] : std::vector<std::pair<std::string, std::string>>{
         {"0", "cast_to_string"}, {"1", "cast_copy"}}) {
    std::string const site = "r7.project#0:" + ordinal;
    expected.emplace_back(evidence_event::range_open, "gqe_expr:" + site + ":cast:compute");
    expected.emplace_back(evidence_event::mark,
                          "gqe_evidence:expr_plan:" + site + ":1:" + kind + ":cast?");
    expected.emplace_back(evidence_event::mark,
                          "gqe_evidence:expr_dispatch:" + site + ":0:" + kind);
    expected.emplace_back(evidence_event::mark, "gqe_evidence:expr_dispatches:" + site + ":1");
    expected.emplace_back(evidence_event::range_close, "");
  }
  expected.emplace_back(evidence_event::range_close, "");
  EXPECT_EQ(recorded_evidence(), expected);
}

/**
 * Codex F14 r1: a cast to STRING of an intermediate result (whose type the plan does not know) is
 * declared as `cast_to_string_any` (`cast_to_string` or `cast_copy`), not `cast_any`, and
 * dispatches `cast_to_string` for an integer and `cast_copy` for a string. Run with GQE_EVIDENCE
 * unset (no events) and set (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, NestedCastToStringIsDeclaredAsCastToStringAny)
{
  column_wrapper<int64_t> integers({-3, 0, 12}, {1, 1, 0});
  cudf::test::strings_column_wrapper text({"x", "", "y"}, {1, 0, 1});
  cudf::table_view const table{{integers, text}};
  auto const params = gqe::make_optimization_parameters(true);
  auto const string = cudf::data_type(cudf::type_id::STRING);
  // CAST(CAST(i AS INTEGER) AS VARCHAR), CAST(CAST(s AS VARCHAR) AS VARCHAR) and
  // CAST(i + 1 AS VARCHAR).
  gqe::cast_expression const from_integer(
    std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                           cudf::data_type(cudf::type_id::INT32)),
    string);
  gqe::cast_expression const from_string(
    std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                           string),
    string);
  gqe::cast_expression const from_sum(
    std::make_shared<gqe::add_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                          std::make_shared<gqe::literal_expression<int64_t>>(1)),
    string);
  std::vector<gqe::expression const*> const expressions{&from_integer, &from_string, &from_sum};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r8.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 3u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::strings_column_wrapper({"-3", "0", ""}, {1, 1, 0}),
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(text, evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::strings_column_wrapper({"-2", "1", ""}, {1, 1, 0}),
                                 evaluated.evaluated_result[2]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  for (auto const& [ordinal, outer] : std::vector<std::pair<std::string, std::string>>{
         {"0", "cast_to_string"}, {"1", "cast_copy"}, {"2", "cast_to_string"}}) {
    std::string const site        = "r8.project#0:" + ordinal;
    std::string const plan_prefix = "gqe_evidence:expr_plan:" + site + ":";
    auto const plan = std::find_if(events.begin(), events.end(), [&](auto const& event) {
      return event.first == evidence_event::mark && event.second.starts_with(plan_prefix);
    });
    ASSERT_NE(plan, events.end()) << site;
    // "<count>:<kinds...>:cast?": the outer cast is the last declared kind before `cast?`.
    std::string const kinds = plan->second.substr(plan_prefix.size());
    EXPECT_TRUE(kinds.ends_with(":cast_to_string_any:cast?")) << site << " " << kinds;
    EXPECT_EQ(kinds.find("cast_any"), std::string::npos) << site << " " << kinds;
    std::string const dispatch_prefix = "gqe_evidence:expr_dispatch:" + site + ":";
    std::vector<std::string> dispatched;
    for (auto const& event : events) {
      if (event.first == evidence_event::mark && event.second.starts_with(dispatch_prefix)) {
        auto const rest = event.second.substr(dispatch_prefix.size());
        dispatched.push_back(rest.substr(rest.find(':') + 1));
      }
    }
    ASSERT_FALSE(dispatched.empty()) << site;
    EXPECT_EQ(dispatched.back(), outer) << site;
    // The plan declares one kind per dispatch (plus the optional trailing `cast?`).
    EXPECT_EQ(kinds.substr(0, kinds.find(':')), std::to_string(dispatched.size())) << kinds;
  }
}

/**
 * Codex F4'b r2 #1: a string length dispatches cuDF's count and then the mandatory cast of the
 * INT32 count to INT64. Both are declared in the plan (`count_*`, `cast`, counted) and marked in
 * that order, at the root and nested in arithmetic. Run with GQE_EVIDENCE unset (no events) and set
 * (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, StringLengthsDispatchCountAndCast)
{
  cudf::test::strings_column_wrapper const strings({"a", "\xc3\xa4x", "", "zz"}, {1, 1, 1, 0});
  cudf::table_view const table{{strings}};
  auto const params = gqe::make_optimization_parameters(true);
  using kind        = gqe::scalar_function_expression::function_kind;
  auto const column = std::make_shared<gqe::column_reference_expression>(0);

  gqe::string_length_expression const bytes(kind::octet_length, column);
  gqe::string_length_expression const chars(kind::character_length, column);
  gqe::add_expression const nested(std::make_shared<gqe::string_length_expression>(bytes),
                                   std::make_shared<gqe::literal_expression<int64_t>>(1));
  std::vector<gqe::expression const*> const expressions{&bytes, &chars, &nested};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r3.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 3u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({1, 3, 0, 0}, {1, 1, 1, 0}),
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({1, 2, 0, 0}, {1, 1, 1, 0}),
                                 evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({2, 4, 1, 0}, {1, 1, 1, 0}),
                                 evaluated.evaluated_result[2]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  // The roots: the exact sequence.
  evidence_events expected{
    {evidence_event::range_open, "gqe_task:r3.project#0:next:gqe::qep::project_task"},
    {evidence_event::mark, "gqe_evidence:expr_inventory:r3.project#0:3"},
  };
  for (auto const& [ordinal, count] : std::vector<std::pair<std::string, std::string>>{
         {"0", "count_bytes"}, {"1", "count_characters"}}) {
    std::string const site = "r3.project#0:" + ordinal;
    expected.emplace_back(evidence_event::range_open,
                          "gqe_expr:" + site + ":scalar_function:compute");
    expected.emplace_back(evidence_event::mark,
                          "gqe_evidence:expr_plan:" + site + ":2:" + count + ":cast:cast?");
    expected.emplace_back(evidence_event::mark,
                          "gqe_evidence:expr_dispatch:" + site + ":0:" + count);
    expected.emplace_back(evidence_event::mark, "gqe_evidence:expr_dispatch:" + site + ":1:cast");
    expected.emplace_back(evidence_event::mark, "gqe_evidence:expr_dispatches:" + site + ":2");
    expected.emplace_back(evidence_event::range_close, "");
  }
  ASSERT_GE(events.size(), expected.size());
  EXPECT_EQ(evidence_events(events.begin(), events.begin() + expected.size()), expected);

  // Nested in arithmetic: the plan declares count_bytes followed by a counted cast, and the
  // dispatch marks follow the plan's kinds in order.
  std::string const site = "r3.project#0:2";
  auto const plan        = std::find_if(events.begin(), events.end(), [&](auto const& event) {
    return event.second.starts_with("gqe_evidence:expr_plan:" + site + ":");
  });
  ASSERT_NE(plan, events.end());
  std::string const kinds = plan->second.substr(("gqe_evidence:expr_plan:" + site + ":").size());
  EXPECT_NE(kinds.find(":count_bytes:cast:"), std::string::npos) << kinds;
  std::vector<std::string> dispatched;
  for (auto const& event : events) {
    std::string const prefix = "gqe_evidence:expr_dispatch:" + site + ":";
    if (event.first == evidence_event::mark && event.second.starts_with(prefix)) {
      auto const rest = event.second.substr(prefix.size());
      dispatched.push_back(rest.substr(rest.find(':') + 1));
    }
  }
  std::string joined;
  for (auto const& d : dispatched) {
    joined += ":" + d;
  }
  // The planned kinds without the count prefix and the conditional trailing `cast?`.
  std::string const planned = kinds.substr(kinds.find(':'));
  EXPECT_EQ(joined + ":cast?", planned) << kinds;
  EXPECT_EQ(std::to_string(dispatched.size()), kinds.substr(0, kinds.find(':')));
}

/**
 * F21a: regexp_replace dispatches `replace_re` or, for a back-reference, `replace_with_backrefs`
 * (P-STRING: `extract_single`, then `replace_nulls` for the unmatched "12", for a pattern anchored
 * at both ends);
 * CAST(VARCHAR AS BIGINT) dispatches its range check (`is_integer`, two `strip`, `count_bytes`,
 * `starts_with`, two `binary_operation`, `compute_column`, `reduce`) and `to_integers`, of a
 * column and of an intermediate regexp_replace result. The plan declares them in that order. Run
 * with GQE_EVIDENCE unset (no events) and set (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, RegexpReplaceAndStringCastsDispatchTheirKernels)
{
  cudf::test::strings_column_wrapper const strings({"http://www.a/x", "12", "-3"}, {1, 1, 0});
  // `literal` of `strings`: "", "12", NULL.
  cudf::test::strings_column_wrapper const digits({"12", "-3", "x"}, {1, 1, 0});
  cudf::table_view const table{{strings, digits}};
  auto const params = gqe::make_optimization_parameters(true);
  auto const bigint = cudf::data_type(cudf::type_id::INT64);
  auto const column = std::make_shared<gqe::column_reference_expression>(0);
  gqe::regexp_replace_expression const backrefs(
    column, R"(^https?://([^/]+)/[a-z]*\Z)", R"(\1)", -1);
  gqe::regexp_replace_expression const literal(column, "[^0-9-]", "", -1);
  gqe::cast_expression const cast(std::make_shared<gqe::column_reference_expression>(1), bigint);
  // A different column than `literal`, so that the evaluation does not share the subexpression.
  gqe::cast_expression const nested(
    std::make_shared<gqe::regexp_replace_expression>(
      std::make_shared<gqe::column_reference_expression>(1), "[^0-9-]", "", -1),
    bigint);
  std::vector<gqe::expression const*> const expressions{&backrefs, &literal, &cast, &nested};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r9.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 4u);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    cudf::test::strings_column_wrapper({"www.a", "12", ""}, {1, 1, 0}),
    evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({12, -3, 0}, {1, 1, 0}),
                                 evaluated.evaluated_result[2]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({12, -3, 0}, {1, 1, 0}),
                                 evaluated.evaluated_result[3]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  for (auto const& [ordinal, planned] : std::vector<std::pair<std::string, std::string>>{
         {"0", "1:extract_single:replace_nulls?:cast?"},
         {"1", "1:replace_re:cast?"},
         {"2",
          "10:is_integer:strip:strip:count_bytes:starts_with:binary_operation:binary_operation:"
          "compute_column:reduce:to_integers:cast?"},
         {"3",
          "11:replace_re:is_integer:strip:strip:count_bytes:starts_with:binary_operation:binary_"
          "operation:compute_column:reduce:to_integers:cast?"}}) {
    std::string const site        = "r9.project#0:" + ordinal;
    std::string const plan_prefix = "gqe_evidence:expr_plan:" + site + ":";
    auto const plan = std::find_if(events.begin(), events.end(), [&](auto const& event) {
      return event.first == evidence_event::mark && event.second.starts_with(plan_prefix);
    });
    ASSERT_NE(plan, events.end()) << site;
    EXPECT_EQ(plan->second.substr(plan_prefix.size()), planned) << site;
    std::string const dispatch_prefix = "gqe_evidence:expr_dispatch:" + site + ":";
    std::string dispatched;
    for (auto const& event : events) {
      if (event.first == evidence_event::mark && event.second.starts_with(dispatch_prefix)) {
        auto const rest = event.second.substr(dispatch_prefix.size());
        dispatched += rest.substr(rest.find(':') + 1) + ":";
      }
    }
    // `replace_nulls?` ran (the "12" did not match).
    auto expected = planned.substr(planned.find(':') + 1);
    if (auto const at = expected.find("replace_nulls?"); at != std::string::npos) {
      expected.erase(at + std::string_view{"replace_nulls"}.size(), 1);
    }
    EXPECT_EQ(dispatched + "cast?", expected) << site;
  }
}

/**
 * P-STRING: a regexp_replace anchored at both ends with a back-reference dispatches only
 * `extract_single` when every non-NULL input matches (one regex pass, no `replace_with_backrefs`);
 * one anchored at the start only keeps `replace_with_backrefs`. A long IN list (16 options)
 * dispatches its value once and one `contains` (plus `binary_operation` for a NULL option); a
 * substring value is sliced once, not once per option. A 15-option list stays the OR of
 * equalities (one AST `compute_column`). The plans declare these kinds and the dispatch marks
 * follow them. Run with GQE_EVIDENCE unset (no events) and set (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, WholeMatchRegexpAndLongInListsDispatchTheirKernels)
{
  cudf::test::strings_column_wrapper const urls({"http://a/", "https://www.b/c", ""}, {1, 1, 0});
  cudf::test::strings_column_wrapper const words({"ab-12", "x", "c-"});
  column_wrapper<std::int64_t> const ints({3, 16, 0}, {1, 1, 0});
  cudf::table_view const table{{urls, words, ints}};
  auto const params = gqe::make_optimization_parameters(true);
  gqe::regexp_replace_expression const whole(
    std::make_shared<gqe::column_reference_expression>(0),
    R"(^https?://(?:www\.)?([^/]+)/.*\Z)",
    R"(\1)",
    -1);
  gqe::regexp_replace_expression const prefix(
    std::make_shared<gqe::column_reference_expression>(1), "^([a-z]+)-", R"(\1)", -1);
  auto const options = [](std::int64_t count, bool with_null) {
    std::vector<std::shared_ptr<gqe::expression>> result;
    for (std::int64_t v = 0; v < count; ++v) {
      result.push_back(std::make_shared<gqe::literal_expression<std::int64_t>>(v));
    }
    if (with_null) {
      result.back() = std::make_shared<gqe::literal_expression<std::int64_t>>(0, true);
    }
    return result;
  };
  gqe::column_reference_expression const ints_ref(2);
  auto const in_list   = make_in_list(ints_ref, options(16, false));
  auto const in_null   = make_in_list(ints_ref, options(16, true));
  auto const short_one = make_in_list(ints_ref, options(15, false));
  std::vector<std::shared_ptr<gqe::expression>> letters;
  for (char c = 'a'; c < 'q'; ++c) {
    letters.push_back(std::make_shared<gqe::literal_expression<std::string>>(std::string(1, c)));
  }
  gqe::substr_expression const first_letter(
    std::make_shared<gqe::column_reference_expression>(1), 0, 1);
  auto const in_letters = make_in_list(first_letter, letters);
  std::vector<gqe::expression const*> const expressions{
    &whole, &prefix, in_list.get(), in_null.get(), in_letters.get(), short_one.get()};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r9.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 6u);
  using bools = column_wrapper<bool>;
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    cudf::test::strings_column_wrapper({"a", "b", ""}, {1, 1, 0}), evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(cudf::test::strings_column_wrapper({"ab12", "x", "c"}),
                                      evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bools({true, false, false}, {1, 1, 0}),
                                      evaluated.evaluated_result[2]);
  // Option 15 is NULL: 16 is none of 0..14 and NULL.
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bools({true, false, false}, {1, 0, 0}),
                                      evaluated.evaluated_result[3]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bools({true, false, true}), evaluated.evaluated_result[4]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bools({true, false, false}, {1, 1, 0}),
                                      evaluated.evaluated_result[5]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  for (auto const& [ordinal, planned, expected] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
         {"0", "1:extract_single:replace_nulls?:cast?", "extract_single:"},
         {"1", "1:replace_with_backrefs:cast?", "replace_with_backrefs:"},
         {"2", "1:contains:cast?", "contains:"},
         {"3", "2:contains:binary_operation:cast?", "contains:binary_operation:"},
         {"4", "2:slice_strings:contains:cast?", "slice_strings:contains:"},
         {"5", "1:compute_column:cast?", "compute_column:"}}) {
    std::string const site        = "r9.project#0:" + ordinal;
    std::string const plan_prefix = "gqe_evidence:expr_plan:" + site + ":";
    auto const plan = std::find_if(events.begin(), events.end(), [&](auto const& event) {
      return event.first == evidence_event::mark && event.second.starts_with(plan_prefix);
    });
    ASSERT_NE(plan, events.end()) << site;
    EXPECT_EQ(plan->second.substr(plan_prefix.size()), planned) << site;
    std::string const dispatch_prefix = "gqe_evidence:expr_dispatch:" + site + ":";
    std::string dispatched;
    for (auto const& event : events) {
      if (event.first == evidence_event::mark && event.second.starts_with(dispatch_prefix)) {
        auto const rest = event.second.substr(dispatch_prefix.size());
        dispatched += rest.substr(rest.find(':') + 1) + ":";
      }
    }
    EXPECT_EQ(dispatched, expected) << site;
  }
}

/**
 * F22a: `decimal_avg` dispatches its own kernel (evidence kind `decimal_avg`: one launch of
 * `decimal_avg_kernel`, which also checks the range, and the copy of its error flag) and
 * `decimal_range` a `minmax` check and the copy of its input (`cast_copy`). The plan declares them
 * in that order and the dispatch marks follow it. Run with GQE_EVIDENCE unset (no events) and set
 * (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, DecimalAverageAndRangeDispatchTheirKernels)
{
  auto sums   = column_wrapper<std::int64_t>({3, -7, 0}, {1, 1, 0});
  auto counts = column_wrapper<std::int64_t>{std::int64_t{2}, std::int64_t{1}, std::int64_t{0}};
  cudf::table_view const table{{sums, counts}};
  auto const params = gqe::make_optimization_parameters(true);
  using kind        = gqe::scalar_function_expression::function_kind;
  auto const sum    = std::make_shared<gqe::column_reference_expression>(0);
  auto const count  = std::make_shared<gqe::column_reference_expression>(1);
  gqe::decimal_function_expression const average(kind::decimal_avg, {sum, count}, 2);
  gqe::decimal_function_expression const range(kind::decimal_range, {sum}, 100'000'000'000);
  std::vector<gqe::expression const*> const expressions{&average, &range};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r5.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 2u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<double>({0.015, -0.07, 0.0}, {1, 1, 0}),
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sums, evaluated.evaluated_result[1]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  evidence_events expected{
    {evidence_event::range_open, "gqe_task:r5.project#0:next:gqe::qep::project_task"},
    {evidence_event::mark, "gqe_evidence:expr_inventory:r5.project#0:2"},
  };
  std::vector<std::pair<std::string, std::vector<std::string>>> const sites{
    {"0", {"decimal_avg"}}, {"1", {"minmax", "cast_copy"}}};
  for (auto const& [ordinal, kinds] : sites) {
    std::string const site = "r5.project#0:" + ordinal;
    std::string plan       = std::to_string(kinds.size());
    for (auto const& k : kinds) {
      plan += ":" + k;
    }
    expected.emplace_back(evidence_event::range_open,
                          "gqe_expr:" + site + ":scalar_function:compute");
    expected.emplace_back(evidence_event::mark,
                          "gqe_evidence:expr_plan:" + site + ":" + plan + ":cast?");
    for (std::size_t i = 0; i < kinds.size(); ++i) {
      expected.emplace_back(
        evidence_event::mark,
        "gqe_evidence:expr_dispatch:" + site + ":" + std::to_string(i) + ":" + kinds[i]);
    }
    expected.emplace_back(
      evidence_event::mark,
      "gqe_evidence:expr_dispatches:" + site + ":" + std::to_string(kinds.size()));
    expected.emplace_back(evidence_event::range_close, "");
  }
  ASSERT_GE(events.size(), expected.size());
  EXPECT_EQ(evidence_events(events.begin(), events.begin() + expected.size()), expected);
}

/**
 * F43d: `lower` dispatches `count_bytes`, `count_characters`, `binary_operation`, `reduce` and
 * `to_lower`; the WEEK of a DATE `compute_column` (finite), `compute_column` and `reduce` (range),
 * `copy_if_else` (the finite days, others as day 0), `compute_column` (Thursday), `cast`,
 * `day_of_year`, `compute_column` (week) and `copy_if_else`. The plan declares exactly the dispatched kinds in that order.
 */
TEST(EvalExpressionsEvidenceTest, LowerAndIsoWeekDispatchTheirKernels)
{
  using days_t = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  cudf::test::strings_column_wrapper const strings({"Ab", "", "x"}, {1, 1, 0});
  std::vector<cudf::timestamp_D> const day_values{cudf::timestamp_D{days_t{8401}},
                                                  cudf::timestamp_D{days_t{0}},
                                                  cudf::timestamp_D{days_t{9860}}};
  column_wrapper<cudf::timestamp_D> const dates(day_values.begin(), day_values.end());
  cudf::table_view const table{{strings, dates}};
  auto const params = gqe::make_optimization_parameters(true);
  gqe::lower_expression const lower(std::make_shared<gqe::column_reference_expression>(0));
  gqe::datepart_expression const week(std::make_shared<gqe::column_reference_expression>(1),
                                      cudf::datetime::datetime_component::DAY,
                                      false,
                                      true);
  std::vector<gqe::expression const*> const expressions{&lower, &week};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r3.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 2u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::strings_column_wrapper({"ab", "", ""}, {1, 1, 0}),
                                 evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({53, 1, 1}),
                                 evaluated.evaluated_result[1]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  for (auto const& [ordinal, kinds] : std::vector<std::pair<std::string, std::string>>{
         {"0", ":count_bytes:count_characters:binary_operation:reduce:to_lower"},
         {"1",
          ":compute_column:compute_column:reduce:copy_if_else:compute_column:cast:day_of_year:"
          "compute_column:copy_if_else"}}) {
    SCOPED_TRACE(ordinal);
    std::string const site = "r3.project#0:" + ordinal;
    auto const plan        = std::find_if(events.begin(), events.end(), [&](auto const& event) {
      return event.second.starts_with("gqe_evidence:expr_plan:" + site + ":");
    });
    ASSERT_NE(plan, events.end());
    std::string const plan_prefix = "gqe_evidence:expr_plan:" + site + ":";
    std::string const planned     = plan->second.substr(plan_prefix.size());
    std::vector<std::string> dispatched;
    for (auto const& event : events) {
      std::string const prefix = "gqe_evidence:expr_dispatch:" + site + ":";
      if (event.first == evidence_event::mark && event.second.starts_with(prefix)) {
        auto const rest = event.second.substr(prefix.size());
        dispatched.push_back(rest.substr(rest.find(':') + 1));
      }
    }
    std::string joined;
    for (auto const& d : dispatched) {
      joined += ":" + d;
    }
    EXPECT_EQ(joined, kinds);
    EXPECT_EQ(planned, std::to_string(dispatched.size()) + kinds + ":cast?");
  }
}

/**
 * F43e: date_diff_days dispatches one AST `compute_column`, which its plan declares.
 */
TEST(EvalExpressionsEvidenceTest, DateDiffDaysDispatchesOneComputeColumn)
{
  using days_t = cuda::std::chrono::duration<int, cuda::std::ratio<86400>>;
  std::vector<cudf::timestamp_D> const a_values{cudf::timestamp_D{days_t{8401}},
                                                cudf::timestamp_D{days_t{0}}};
  std::vector<cudf::timestamp_D> const b_values{cudf::timestamp_D{days_t{8400}},
                                                cudf::timestamp_D{days_t{7}}};
  column_wrapper<cudf::timestamp_D> const a(a_values.begin(), a_values.end());
  column_wrapper<cudf::timestamp_D> const b(b_values.begin(), b_values.end());
  cudf::table_view const table{{a, b}};
  auto const params = gqe::make_optimization_parameters(true);
  gqe::date_diff_days_expression const diff(std::make_shared<gqe::column_reference_expression>(0),
                                            std::make_shared<gqe::column_reference_expression>(1));
  std::vector<gqe::expression const*> const expressions{&diff};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r3.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 1u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<int64_t>({1, -7}), evaluated.evaluated_result[0]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  std::string const site = "r3.project#0:0";
  auto const has         = [&](std::string const& mark) {
    return std::ranges::any_of(events, [&](auto const& event) {
      return event.first == evidence_event::mark && event.second == mark;
    });
  };
  EXPECT_TRUE(has("gqe_evidence:expr_plan:" + site + ":1:compute_column:cast?"));
  EXPECT_TRUE(has("gqe_evidence:expr_dispatch:" + site + ":0:compute_column"));
  EXPECT_TRUE(has("gqe_evidence:expr_dispatches:" + site + ":1"));
}

/**
 * F33 r1 (Codex review-f33-r1, B): `date_add_days` of an all-NULL input (also an empty one) is all
 * NULL without its `minmax` range check and its `binary_operation` (`cudf::minmax` returns NULL
 * scalars without a kernel there). The plan declares no kind for a shift of an all-NULL input
 * column, both kinds for a shift of a column with values, and both as optional (`minmax?`,
 * `binary_operation?`) for a shift of an intermediate result, whose NULLs are known only when it
 * is evaluated. Run with GQE_EVIDENCE unset (no events) and set (ctest eval_expressions_evidence).
 */
TEST(EvalExpressionsEvidenceTest, DateAddDaysOfAllNullInputDispatchesNothing)
{
  using days     = cuda::std::chrono::days;
  auto const day = [](std::int32_t d) { return cudf::timestamp_D{days{d}}; };
  // DuckDB's last finite day: a range check of these values would fail.
  constexpr std::int32_t last = 2'147'483'646;
  auto nulls = column_wrapper<cudf::timestamp_D>({day(last), day(last)}, {false, false});
  auto dates = column_wrapper<cudf::timestamp_D>{day(9161), day(-4)};
  cudf::table_view const table{{nulls, dates}};
  auto const params = gqe::make_optimization_parameters(true);
  gqe::date_add_days_expression const of_nulls(
    std::make_shared<gqe::column_reference_expression>(0), 5);
  gqe::date_add_days_expression const of_dates(
    std::make_shared<gqe::column_reference_expression>(1), -5);
  gqe::date_add_days_expression const nested(
    std::make_shared<gqe::date_add_days_expression>(
      std::make_shared<gqe::column_reference_expression>(0), 1),
    1);
  std::vector<gqe::expression const*> const expressions{&of_nulls, &of_dates, &nested};

  scoped_evidence_sink const sink;
  gqe::evaluated_expressions evaluated;
  {
    gqe::utility::evidence_task_call const call{"r33.project#0", "next", "gqe::qep::project_task"};
    evaluated = gqe::evaluate_expressions(params, gqe::expression_input(table), expressions);
  }
  ASSERT_EQ(evaluated.evaluated_result.size(), 3u);
  auto const all_null = column_wrapper<cudf::timestamp_D>({day(0), day(0)}, {false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(all_null, evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(column_wrapper<cudf::timestamp_D>{day(9156), day(-9)},
                                 evaluated.evaluated_result[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(all_null, evaluated.evaluated_result[2]);

  if (!gqe::utility::evidence_enabled()) {
    EXPECT_TRUE(recorded_evidence().empty());
    return;
  }
  using gqe::utility::detail::evidence_event;
  auto const& events = recorded_evidence();
  auto const marked  = [&](std::string const& message) {
    return std::count(events.begin(),
                      events.end(),
                      std::pair<evidence_event, std::string>{evidence_event::mark, message});
  };
  auto const dispatched = [&](std::string const& site) {
    std::string const prefix = "gqe_evidence:expr_dispatch:" + site + ":";
    return std::count_if(events.begin(), events.end(), [&](auto const& event) {
      return event.second.rfind(prefix, 0) == 0;
    });
  };
  std::string const label = "gqe_evidence:expr_plan:r33.project#0:";
  EXPECT_EQ(marked(label + "0:0:cast?"), 1);
  EXPECT_EQ(marked(label + "1:2:minmax:binary_operation:cast?"), 1);
  EXPECT_EQ(marked(label + "2:0:minmax?:binary_operation?:cast?"), 1);
  EXPECT_EQ(dispatched("r33.project#0:0"), 0);
  EXPECT_EQ(dispatched("r33.project#0:2"), 0);
  EXPECT_EQ(marked("gqe_evidence:expr_dispatch:r33.project#0:1:0:minmax"), 1);
  EXPECT_EQ(marked("gqe_evidence:expr_dispatch:r33.project#0:1:1:binary_operation"), 1);
  EXPECT_EQ(marked("gqe_evidence:expr_dispatches:r33.project#0:0:0"), 1);
  EXPECT_EQ(marked("gqe_evidence:expr_dispatches:r33.project#0:1:2"), 1);
  EXPECT_EQ(marked("gqe_evidence:expr_dispatches:r33.project#0:2:0"), 1);
}
