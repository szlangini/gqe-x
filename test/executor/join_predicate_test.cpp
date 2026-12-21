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

#include "../../src/executor/join_predicate.hpp"

#include <gqe/executor/eval.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/unary_op.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column.hpp>
#include <cudf/join/mixed_join.hpp>
#include <cudf/sorting.hpp>
#include <rmm/device_buffer.hpp>

#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

using int32_column_wrapper = cudf::test::fixed_width_column_wrapper<int32_t>;

/** @brief Exercises join AST bindings through cuDF execution and checked reference failures. */
class JoinPredicateTest : public cudf::test::BaseFixture {};

TEST_F(JoinPredicateTest, SparseReorderedInputsHaveIndependentRowGeometry)
{
  int32_column_wrapper left_values{5, 15, 25};
  int32_column_wrapper left_keys{1, 1, 1};
  int32_column_wrapper right_keys{1, 1};
  int32_column_wrapper right_values{10, 20};
  cudf::table_view const left({left_values, left_keys});
  cudf::table_view const right({right_keys, right_values});
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  // Logical left width is 5, including an unmaterialized trailing column.
  // Left column 3 and right column 0 occupy different physical positions.
  gqe::logical_and_expression residual(
    std::make_shared<gqe::less_expression>(std::make_shared<gqe::column_reference_expression>(3),
                                           std::make_shared<gqe::column_reference_expression>(5)),
    std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::column_reference_expression>(3),
      std::make_shared<gqe::literal_expression<int32_t>>(0)));
  auto predicate = [&] {
    std::array<cudf::size_type, 2> const left_indices{3, 1};
    std::array<cudf::size_type, 2> const right_indices{2, 0};
    gqe::expression_binding const left_binding(left_indices);
    gqe::expression_binding const right_binding(right_indices);
    gqe::expression_input const left_input(left, left_binding, left.num_rows());
    gqe::expression_input const right_input(right, right_binding, right.num_rows());
    return gqe::detail::make_join_predicate(residual, 5, left_input, right_input, stream, mr);
  }();

  // The bindings have expired, but the AST and its literal still own everything they need.
  auto matches = cudf::mixed_left_semi_join(left.select({1}),
                                            right.select({0}),
                                            left,
                                            right,
                                            predicate.root(),
                                            cudf::null_equality::UNEQUAL,
                                            stream,
                                            mr);
  cudf::column positions(std::move(*matches), rmm::device_buffer(), 0);
  auto sorted = cudf::sort(cudf::table_view({positions.view()}));
  int32_column_wrapper expected{0, 1};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sorted->view().column(0), expected);
}

TEST_F(JoinPredicateTest, IdentityBindingsPreserveExistingConversion)
{
  int32_column_wrapper left_values{5, 25};
  int32_column_wrapper right_values{10};
  cudf::table_view const left({left_values});
  cudf::table_view const right({right_values});
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  gqe::less_expression residual(std::make_shared<gqe::column_reference_expression>(0),
                                std::make_shared<gqe::column_reference_expression>(1));
  auto const original = gqe::detail::make_join_predicate(residual, 1, stream, mr);
  auto const bound    = gqe::detail::make_join_predicate(
    residual, 1, gqe::expression_input(left), gqe::expression_input(right), stream, mr);
  // Equal constant keys make this an existence test for the residual on each left row.
  int32_column_wrapper left_keys{1, 1};
  int32_column_wrapper right_keys{1};
  for (auto const* predicate : {&original, &bound}) {
    auto matches = cudf::mixed_left_semi_join(cudf::table_view({left_keys}),
                                              cudf::table_view({right_keys}),
                                              left,
                                              right,
                                              predicate->root(),
                                              cudf::null_equality::UNEQUAL,
                                              stream,
                                              mr);
    cudf::column positions(std::move(*matches), rmm::device_buffer(), 0);
    int32_column_wrapper expected{0};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(positions.view(), expected);
  }
}

TEST_F(JoinPredicateTest, RejectsMissingAndOutOfRangeReferencesOnEitherSide)
{
  int32_column_wrapper values{1};
  cudf::table_view const table({values});
  std::array<cudf::size_type, 1> const indices{1};
  gqe::expression_binding const binding(indices);
  gqe::expression_input const left(table, binding, table.num_rows());
  gqe::expression_input const right(table, binding, table.num_rows());
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  // Left 0 and right 0 are missing. Combined index 5 is past the logical schema.
  for (auto index : {0, 3, 5}) {
    gqe::column_reference_expression reference(index);
    EXPECT_THROW((void)gqe::detail::make_join_predicate(reference, 3, left, right, stream, mr),
                 std::out_of_range);
  }
  gqe::column_reference_expression valid(1);
  EXPECT_THROW((void)gqe::detail::make_join_predicate(valid, -1, left, right, stream, mr),
               std::invalid_argument);
  gqe::column_reference_expression negative(-1);
  EXPECT_THROW((void)gqe::detail::make_join_predicate(negative, 3, left, right, stream, mr),
               std::invalid_argument);
}

// The join AST has only CAST_TO_INT64 and CAST_TO_FLOAT64 and lowers every numeric cast to one of
// them, as the base engine did, so LEFT, semi/anti and keyless joins it executed keep working
// (Codex F8 r3). A cast to FLOAT32 or to fixed point then has another value than the cast (Codex F8
// r1: `CAST(x AS REAL) > CAST(y AS REAL)` kept rows that differ below FLOAT32 precision; r2:
// decimals above 2^53); `has_widened_join_predicate_cast` reports them so that a split join can
// filter them after the join. Integer casts run in INT64, which keeps every in-range value. A cast
// to BOOL8 is lowered as CAST_TO_INT64 too (cuDF counts BOOL8 as integral), which keeps the value
// instead of its truth value (Codex F8 r4: 92 / 1090 instead of 8 / 50), so it is reported as well.
TEST_F(JoinPredicateTest, CastsKeepTheBaseLoweringAndWidenedCastsAreReported)
{
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const compare_as = [](cudf::type_id type) {
    auto const target = type == cudf::type_id::DECIMAL32 || type == cudf::type_id::DECIMAL64 ||
                            type == cudf::type_id::DECIMAL128
                          ? cudf::data_type{type, 0}
                          : cudf::data_type{type};
    return gqe::greater_expression(
      std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                             target),
      std::make_shared<gqe::cast_expression>(std::make_shared<gqe::column_reference_expression>(1),
                                             target));
  };
  for (auto type : {cudf::type_id::FLOAT32,
                    cudf::type_id::BOOL8,
                    cudf::type_id::DECIMAL32,
                    cudf::type_id::DECIMAL64,
                    cudf::type_id::DECIMAL128,
                    cudf::type_id::INT16,
                    cudf::type_id::INT32,
                    cudf::type_id::INT64,
                    cudf::type_id::FLOAT64}) {
    auto const predicate = compare_as(type);
    bool const widened   = type == cudf::type_id::FLOAT32 || type == cudf::type_id::BOOL8 ||
                         type == cudf::type_id::DECIMAL32 || type == cudf::type_id::DECIMAL64 ||
                         type == cudf::type_id::DECIMAL128;
    EXPECT_TRUE(gqe::detail::is_join_predicate_supported(predicate)) << predicate.to_string();
    EXPECT_NO_THROW((void)gqe::detail::make_join_predicate(predicate, 1, stream, mr))
      << predicate.to_string();
    EXPECT_EQ(gqe::detail::has_widened_join_predicate_cast(predicate), widened)
      << predicate.to_string();
  }
}

// `abs` is no join predicate: the AST `ABS` does not check overflow and the operand types are not
// known here. The optimizer materializes a one-sided `abs` in a project; a two-sided one is
// rejected loudly in QEP lowering.
TEST_F(JoinPredicateTest, AbsIsNotASupportedJoinPredicate)
{
  auto const left_k  = std::make_shared<gqe::column_reference_expression>(0);
  auto const right_k = std::make_shared<gqe::column_reference_expression>(1);
  gqe::less_expression const compare(left_k, right_k);
  EXPECT_TRUE(gqe::detail::is_join_predicate_supported(compare));
  gqe::less_expression const with_abs(std::make_shared<gqe::abs_expression>(left_k), right_k);
  EXPECT_FALSE(gqe::detail::is_join_predicate_supported(with_abs));
  gqe::not_expression const negated(std::make_shared<gqe::less_expression>(left_k, right_k));
  EXPECT_TRUE(gqe::detail::is_join_predicate_supported(negated));
}

// The predicate rewriter itself rejects `abs`, so a join path that skips
// `is_join_predicate_supported` (the legacy join executor) cannot build an unchecked AST `ABS`,
// e.g. `ABS(l.x - r.y) < 1` over INT64_MIN (Codex F4'a r2).
TEST_F(JoinPredicateTest, MakeJoinPredicateRejectsAbs)
{
  auto stream    = cudf::get_default_stream();
  auto const mr  = cudf::get_current_device_resource_ref();
  auto const lhs = std::make_shared<gqe::column_reference_expression>(0);
  auto const rhs = std::make_shared<gqe::column_reference_expression>(1);
  gqe::less_expression const two_sided(
    std::make_shared<gqe::abs_expression>(std::make_shared<gqe::subtract_expression>(lhs, rhs)),
    std::make_shared<gqe::literal_expression<int64_t>>(1));
  EXPECT_THROW((void)gqe::detail::make_join_predicate(two_sided, 1, stream, mr), std::logic_error);
  gqe::less_expression const without_abs(std::make_shared<gqe::subtract_expression>(lhs, rhs),
                                         std::make_shared<gqe::literal_expression<int64_t>>(1));
  EXPECT_NO_THROW((void)gqe::detail::make_join_predicate(without_abs, 1, stream, mr));
}

// b094 r3: GQE types integer arithmetic INT64 (`arithmetic_output_type`), and cuDF's AST computes
// in the operands' C++ type, so the join AST of `l.x * r.y > 0` over two INT32 columns (an INT32
// literal, as DataFusion types it) wrapped: 2 * 2000000000 became -294967296 and lost the pair,
// -2 * 2000000000 became 294967296 and gained one. With the inputs' column types known (every
// executor caller binds its inputs) both operands are widened to INT64 first, as in the expression
// evaluator, and so is the narrower integer side of a comparison with the widened value. The INT8
// sum is exact either way (C++ promotes it to int); it checks the widened comparison.
TEST_F(JoinPredicateTest, NarrowIntegerArithmeticIsComputedInInt64)
{
  int32_column_wrapper left_values{1, 2, -2, std::numeric_limits<int32_t>::min()};
  int32_column_wrapper right_values{2000000000};
  cudf::test::fixed_width_column_wrapper<int8_t> left_small{120, 120, 120, 120};
  cudf::test::fixed_width_column_wrapper<int8_t> right_small{100};
  cudf::table_view const left({left_values, left_small});
  cudf::table_view const right({right_values, right_small});
  int32_column_wrapper left_keys{1, 1, 1, 1};
  int32_column_wrapper right_keys{1};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const column = [](cudf::size_type index) {
    return std::make_shared<gqe::column_reference_expression>(index);
  };
  auto const int32_literal = [](int32_t value) {
    return std::make_shared<gqe::literal_expression<int32_t>>(value);
  };
  auto const semi = [&](gqe::expression const& residual) {
    auto const predicate = gqe::detail::make_join_predicate(
      residual, 2, gqe::expression_input(left), gqe::expression_input(right), stream, mr);
    auto matches = cudf::mixed_left_semi_join(cudf::table_view({left_keys}),
                                              cudf::table_view({right_keys}),
                                              left,
                                              right,
                                              predicate.root(),
                                              cudf::null_equality::UNEQUAL,
                                              stream,
                                              mr);
    cudf::column positions(std::move(*matches), rmm::device_buffer(), 0);
    return cudf::sort(cudf::table_view({positions.view()}));
  };
  // Exact products 2e9, 4e9, -4e9, -4294967296e9: the first two are positive (wrapped: 0 and 2).
  gqe::greater_expression const product(
    std::make_shared<gqe::multiply_expression>(column(0), column(2)), int32_literal(0));
  int32_column_wrapper const positive{0, 1};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(semi(product)->view().column(0), positive);
  // Exact differences -1999999999, -1999999998, -2000000002, -4147483648: the last two are below
  // -2000000000 (wrapped: 2 only).
  gqe::less_expression const difference(
    std::make_shared<gqe::subtract_expression>(column(0), column(2)), int32_literal(-2000000000));
  int32_column_wrapper const below{2, 3};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(semi(difference)->view().column(0), below);
  // 120 + 100 = 220 exceeds INT8.
  gqe::greater_expression const small_sum(
    std::make_shared<gqe::add_expression>(column(1), column(3)), int32_literal(200));
  int32_column_wrapper const all{0, 1, 2, 3};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(semi(small_sum)->view().column(0), all);
}
