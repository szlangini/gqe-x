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

/**
 * @file
 * Differential test of `gqe::detail::compute_ast_column` against `cudf::compute_column`.
 *
 * # Design
 *
 * Every case evaluates one AST over one table with both functions and requires byte identity.
 * That means the same output type, nullability and null count, the same validity bits for rows
 * `[0, n)` and the same data bytes for every valid row. A byte comparison distinguishes -0.0
 * from 0.0 and NaN payloads, which a value comparison would hide. Null rows' data bytes are
 * unspecified in both functions and are not compared.
 *
 * Every case also states its expected outcome, independently of both functions.
 * - `native()`: cuDF succeeds, `try_compute_ast_column` returns a column, and the production
 *   wrapper `compute_ast_column` returns the same bytes. A non-null result means that GQE handled
 *   the case natively. Its kernel runs only for nonempty inputs. In builds with
 *   `GQE_ENABLE_FAULT_INJECTION`, the wrapper's native-result counter must also advance by one,
 *   which proves that the wrapper itself did not delegate.
 * - `delegated()`: cuDF succeeds, `try_compute_ast_column` declines, and `compute_ast_column`
 *   returns cuDF's result.
 * - `fails<E>()`: cuDF throws exactly `E`, `try_compute_ast_column` declines without throwing,
 *   and `compute_ast_column` throws the same type with the same message.
 *
 * Delegated and failing cases must leave the wrapper's native-result counter unchanged.
 *
 * The expectations follow the operator definitions of cuDF v26.10.02
 * (the `cudf/detail/operators` headers, `cpp/src/ast/expression_parser.cpp`). Inputs avoid undefined
 * behavior. Integer divisors are nonzero, signed values cannot overflow, and float-to-integer casts
 * see only finite, representable, non-negative values. `LIBCUDF_JIT_ENABLED` is unset by the
 * ctest entry.
 */

#include "../../src/executor/masked_ast.hpp"

#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <vector>

namespace {

using cudf::ast::ast_operator;

/**
 * @brief Make the device's primary context current before the first test.
 *
 * The first case of the numeric matrix builds empty columns. An empty cuDF test column allocates
 * nothing, so its `stream.sync()` reaches the driver API before any runtime call has made the
 * primary context current, and fails with `CUDA_ERROR_INVALID_CONTEXT` (201). `cudaFree(nullptr)`
 * initializes the runtime and binds the primary context to the test thread.
 */
class cuda_context_environment final : public ::testing::Environment {
 public:
  void SetUp() override { ASSERT_EQ(cudaFree(nullptr), cudaSuccess); }
};

[[maybe_unused]] ::testing::Environment* const cuda_context =
  ::testing::AddGlobalTestEnvironment(new cuda_context_environment);

/** @brief Row counts below, at and above a warp and a block, and a grid-stride count. */
constexpr std::array<cudf::size_type, 4> matrix_row_counts{0, 1, 33, 389};
constexpr std::array<cudf::size_type, 6> geometry_row_counts{
  31, 32, 129, 128 * 3 + 5, 4096, 1'000'003};

enum class null_mode { non_nullable, nullable_all_valid, some_null, all_null };
constexpr std::array<null_mode, 4> null_modes{null_mode::non_nullable,
                                              null_mode::nullable_all_valid,
                                              null_mode::some_null,
                                              null_mode::all_null};

std::string describe(null_mode mode)
{
  switch (mode) {
    case null_mode::non_nullable: return "non_nullable";
    case null_mode::nullable_all_valid: return "nullable_all_valid";
    case null_mode::some_null: return "some_null";
    default: return "all_null";
  }
}

std::vector<std::uint8_t> make_validity(cudf::size_type rows, null_mode mode, std::mt19937& random)
{
  std::vector<std::uint8_t> validity(static_cast<std::size_t>(rows), 1);
  if (mode == null_mode::all_null) { std::fill(validity.begin(), validity.end(), 0); }
  if (mode == null_mode::some_null) {
    std::bernoulli_distribution is_valid(0.7);
    for (auto& bit : validity) {
      bit = is_valid(random) ? 1 : 0;
    }
  }
  return validity;
}

/**
 * @brief Generate values of a numeric type, including the type's special values.
 *
 * `is_nonzero` replaces integer zeros by one. Floating-point zeros stay, since IEEE division by
 * zero is defined.
 *
 * @tparam T The element type.
 */
template <typename T>
std::vector<T> make_values(cudf::size_type rows,
                           [[maybe_unused]] bool is_nonzero,
                           std::mt19937& random)
{
  std::vector<T> values(static_cast<std::size_t>(rows));
  if constexpr (std::is_floating_point_v<T>) {
    std::array<T, 9> const specials{std::numeric_limits<T>::quiet_NaN(),
                                    std::numeric_limits<T>::infinity(),
                                    -std::numeric_limits<T>::infinity(),
                                    T{-0.0},
                                    T{0.0},
                                    std::numeric_limits<T>::denorm_min(),
                                    std::numeric_limits<T>::max(),
                                    std::numeric_limits<T>::lowest(),
                                    T{2.5}};
    std::uniform_real_distribution<double> uniform(-1e6, 1e6);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] =
        i % 5 == 2 ? specials[(i / 5) % specials.size()] : static_cast<T>(uniform(random));
    }
  } else if constexpr (std::is_signed_v<T>) {
    // Signed values stay small so that no signed operation overflows.
    std::uniform_int_distribution<std::int64_t> uniform(
      std::max<std::int64_t>(std::numeric_limits<T>::lowest(), -1000),
      std::min<std::int64_t>(std::numeric_limits<T>::max(), 1000));
    for (auto& value : values) {
      value = static_cast<T>(uniform(random));
    }
  } else {
    // Unsigned arithmetic wraps, so the full range is defined.
    std::uniform_int_distribution<std::uint64_t> uniform(0, std::numeric_limits<T>::max());
    for (auto& value : values) {
      value = static_cast<T>(uniform(random));
    }
  }
  if constexpr (!std::is_floating_point_v<T>) {
    if (is_nonzero) {
      for (auto& value : values) {
        if (value == T{0}) { value = T{1}; }
      }
    }
  }
  return values;
}

/**
 * @brief Generate finite, non-negative values that every integer type of a cast represents.
 *
 * @tparam T The element type.
 */
template <typename T>
std::vector<T> make_cast_safe_values(cudf::size_type rows, std::mt19937& random)
{
  std::vector<T> values(static_cast<std::size_t>(rows));
  if constexpr (std::is_floating_point_v<T>) {
    std::uniform_real_distribution<double> uniform(0.0, 1e6);
    for (auto& value : values) {
      value = static_cast<T>(uniform(random));
    }
  } else {
    std::uniform_int_distribution<std::uint64_t> uniform(
      0,
      std::min<std::uint64_t>(static_cast<std::uint64_t>(std::numeric_limits<T>::max()), 1000000));
    for (auto& value : values) {
      value = static_cast<T>(uniform(random));
    }
  }
  return values;
}

/**
 * @brief Build a fixed-width column from host values.
 *
 * @tparam T The column element type.
 * @tparam Source The host element type.
 */
template <typename T, typename Source>
std::unique_ptr<cudf::column> make_column(std::vector<Source> const& values,
                                          null_mode mode,
                                          std::mt19937& random)
{
  if (mode == null_mode::non_nullable) {
    return cudf::test::fixed_width_column_wrapper<T, Source>(values.begin(), values.end())
      .release();
  }
  auto const validity = make_validity(static_cast<cudf::size_type>(values.size()), mode, random);
  return cudf::test::fixed_width_column_wrapper<T, Source>(
           values.begin(), values.end(), validity.begin())
    .release();
}

/** @brief Copy `bytes` bytes of device memory to the host. */
std::vector<std::uint8_t> to_host(void const* device, std::size_t bytes)
{
  std::vector<std::uint8_t> host(bytes);
  if (bytes != 0) {
    EXPECT_EQ(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDefault), cudaSuccess);
  }
  return host;
}

bool is_bit_set(std::vector<std::uint8_t> const& mask, cudf::size_type row)
{
  return ((mask[static_cast<std::size_t>(row) / 8] >> (static_cast<std::size_t>(row) % 8)) & 1) !=
         0;
}

/** @brief Require byte identity of two evaluation results, as defined in the file comment. */
void expect_identical(cudf::column_view expected,
                      cudf::column_view actual,
                      std::string const& label)
{
  ASSERT_EQ(expected.type(), actual.type()) << label;
  ASSERT_EQ(expected.size(), actual.size()) << label;
  ASSERT_EQ(expected.nullable(), actual.nullable()) << label;
  ASSERT_EQ(expected.null_count(), actual.null_count()) << label;
  ASSERT_EQ(expected.offset(), 0) << label;
  ASSERT_EQ(actual.offset(), 0) << label;
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << label;

  auto const rows          = expected.size();
  auto const width         = cudf::size_of(expected.type());
  auto const expected_data = to_host(expected.head(), static_cast<std::size_t>(rows) * width);
  auto const actual_data   = to_host(actual.head(), static_cast<std::size_t>(rows) * width);

  std::vector<std::uint8_t> expected_mask;
  std::vector<std::uint8_t> actual_mask;
  if (expected.nullable()) {
    auto const mask_bytes =
      static_cast<std::size_t>(cudf::num_bitmask_words(rows)) * sizeof(cudf::bitmask_type);
    expected_mask = to_host(expected.null_mask(), mask_bytes);
    actual_mask   = to_host(actual.null_mask(), mask_bytes);
  }
  cudf::size_type mismatches = 0;
  for (cudf::size_type row = 0; row < rows && mismatches < 5; ++row) {
    bool const is_valid = !expected.nullable() || is_bit_set(expected_mask, row);
    if (expected.nullable() && is_valid != is_bit_set(actual_mask, row)) {
      ADD_FAILURE() << label << ": validity differs at row " << row;
      ++mismatches;
      continue;
    }
    if (is_valid && std::memcmp(expected_data.data() + static_cast<std::size_t>(row) * width,
                                actual_data.data() + static_cast<std::size_t>(row) * width,
                                width) != 0) {
      ADD_FAILURE() << label << ": data bytes differ at row " << row;
      ++mismatches;
    }
  }
}

/** @brief A column or the exception that evaluation threw. */
struct outcome {
  std::unique_ptr<cudf::column> column;
  std::string error;
  std::optional<std::type_index> error_type;
};

template <typename Evaluate>
outcome run(Evaluate&& evaluate)
{
  outcome result;
  try {
    result.column = evaluate();
  } catch (std::exception const& error) {
    result.error      = std::string(typeid(error).name()) + ": " + error.what();
    result.error_type = std::type_index(typeid(error));
  }
  return result;
}

/** @brief Which function produces the result of a case. */
enum class route { native, delegated };

/** @brief The expected outcome of one case, as described in the file comment. */
struct expectation {
  route path;
  std::optional<std::type_index> error;
};

expectation native() { return {route::native, std::nullopt}; }

expectation delegated() { return {route::delegated, std::nullopt}; }

/**
 * @brief cuDF throws exactly `Error`, and GQE delegates.
 *
 * @tparam Error The dynamic exception type that cuDF throws.
 */
template <typename Error>
expectation fails()
{
  return {route::delegated, std::type_index(typeid(Error))};
}

/** @brief The wrapper's native-result count, or nothing in builds without the test counter. */
std::optional<std::uint64_t> native_results()
{
#ifdef GQE_ENABLE_FAULT_INJECTION
  return gqe::detail::compute_ast_column_native_results();
#else
  return std::nullopt;
#endif
}

/** @brief Require that one wrapper call added `added` native results, where countable. */
void expect_native_results(std::optional<std::uint64_t> before,
                           std::uint64_t added,
                           std::string const& label)
{
  auto const after = native_results();
  if (!before.has_value() || !after.has_value()) { return; }
  EXPECT_EQ(*after, *before + added) << label << ": the wrapper took the wrong path";
}

/** @brief Evaluate with both paths and require the expected, identical outcome. */
void check(cudf::table_view const& table,
           cudf::ast::expression const& expression,
           std::string const& label,
           expectation const& expected)
{
  auto const stream    = cudf::get_default_stream();
  auto const mr        = cudf::get_current_device_resource_ref();
  auto const reference = run([&] { return cudf::compute_column(table, expression, stream, mr); });
  auto const attempt =
    run([&] { return gqe::detail::try_compute_ast_column(table, expression, stream, mr); });
  ASSERT_FALSE(attempt.error_type.has_value())
    << label << ": try_compute_ast_column threw " << attempt.error;

  if (expected.error.has_value()) {
    ASSERT_TRUE(reference.error_type.has_value()) << label << ": cuDF did not throw";
    ASSERT_TRUE(*reference.error_type == *expected.error)
      << label << ": cuDF threw " << reference.error << ", expected " << expected.error->name();
    ASSERT_EQ(attempt.column.get(), nullptr)
      << label << ": GQE evaluated an expression cuDF rejects";
    auto const before = native_results();
    auto const actual =
      run([&] { return gqe::detail::compute_ast_column(table, expression, stream, mr); });
    ASSERT_EQ(reference.error, actual.error) << label;
    expect_native_results(before, 0, label);
    return;
  }

  ASSERT_FALSE(reference.error_type.has_value()) << label << ": cuDF threw " << reference.error;
  if (expected.path == route::native) {
    ASSERT_NE(attempt.column.get(), nullptr)
      << label << ": GQE delegated instead of handling the case natively";
    expect_identical(reference.column->view(), attempt.column->view(), label);
    auto const before = native_results();
    auto const actual =
      run([&] { return gqe::detail::compute_ast_column(table, expression, stream, mr); });
    ASSERT_FALSE(actual.error_type.has_value()) << label << ": wrapper threw " << actual.error;
    expect_identical(reference.column->view(), actual.column->view(), label + " (wrapper)");
    expect_native_results(before, 1, label);
    return;
  }
  ASSERT_EQ(attempt.column.get(), nullptr)
    << label << ": GQE handled the case natively instead of delegating";
  auto const before = native_results();
  auto const actual =
    run([&] { return gqe::detail::compute_ast_column(table, expression, stream, mr); });
  ASSERT_FALSE(actual.error_type.has_value()) << label << ": " << actual.error;
  expect_identical(reference.column->view(), actual.column->view(), label);
  expect_native_results(before, 0, label);
}

std::string describe(ast_operator op) { return "op " + std::to_string(static_cast<int>(op)); }

template <typename T>
std::string type_label()
{
  return cudf::type_to_name(cudf::data_type{cudf::type_to_id<T>()});
}

constexpr std::array<ast_operator, 15> arithmetic_and_comparison{ast_operator::ADD,
                                                                 ast_operator::SUB,
                                                                 ast_operator::MUL,
                                                                 ast_operator::DIV,
                                                                 ast_operator::TRUE_DIV,
                                                                 ast_operator::FLOOR_DIV,
                                                                 ast_operator::MOD,
                                                                 ast_operator::PYMOD,
                                                                 ast_operator::EQUAL,
                                                                 ast_operator::NULL_EQUAL,
                                                                 ast_operator::NOT_EQUAL,
                                                                 ast_operator::LESS,
                                                                 ast_operator::GREATER,
                                                                 ast_operator::LESS_EQUAL,
                                                                 ast_operator::GREATER_EQUAL};
constexpr std::array<ast_operator, 7> bitwise_and_logical{ast_operator::BITWISE_AND,
                                                          ast_operator::BITWISE_OR,
                                                          ast_operator::BITWISE_XOR,
                                                          ast_operator::LOGICAL_AND,
                                                          ast_operator::LOGICAL_OR,
                                                          ast_operator::NULL_LOGICAL_AND,
                                                          ast_operator::NULL_LOGICAL_OR};
// The exact or correctly rounded unary operators. Approximate math operators are delegated to
// cuDF by `compute_ast_column` and are covered by `ApproximateOperatorsDelegate`.
constexpr std::array<ast_operator, 12> exact_unary{ast_operator::IDENTITY,
                                                   ast_operator::IS_NULL,
                                                   ast_operator::SQRT,
                                                   ast_operator::CEIL,
                                                   ast_operator::FLOOR,
                                                   ast_operator::ABS,
                                                   ast_operator::RINT,
                                                   ast_operator::BIT_INVERT,
                                                   ast_operator::NOT,
                                                   ast_operator::CAST_TO_INT64,
                                                   ast_operator::CAST_TO_UINT64,
                                                   ast_operator::CAST_TO_FLOAT64};

/**
 * @brief Expected outcome of a binary operator on two operands of numeric type `T`.
 *
 * Bitwise operators require integers (`cudf::detail::ops::bitwise_*`). Every other listed
 * operator is defined for all integer and floating-point types.
 *
 * @tparam T The operand type.
 */
template <typename T>
expectation binary_expectation(ast_operator op)
{
  bool const is_bitwise = op == ast_operator::BITWISE_AND || op == ast_operator::BITWISE_OR ||
                          op == ast_operator::BITWISE_XOR;
  return is_bitwise && std::is_floating_point_v<T> ? fails<cudf::logic_error>() : native();
}

/**
 * @brief Expected outcome of a unary operator on an operand of numeric type `T`.
 *
 * SQRT, CEIL, FLOOR and RINT require floating point, BIT_INVERT requires an integer. IDENTITY,
 * IS_NULL, ABS, NOT and the casts are defined for all numeric types.
 *
 * @tparam T The operand type.
 */
template <typename T>
expectation unary_expectation(ast_operator op)
{
  bool const is_float = std::is_floating_point_v<T>;
  switch (op) {
    case ast_operator::SQRT:
    case ast_operator::CEIL:
    case ast_operator::FLOOR:
    case ast_operator::RINT: return is_float ? native() : fails<cudf::logic_error>();
    case ast_operator::BIT_INVERT: return is_float ? fails<cudf::logic_error>() : native();
    default: return native();
  }
}

bool is_integer_cast(ast_operator op)
{
  return op == ast_operator::CAST_TO_INT64 || op == ast_operator::CAST_TO_UINT64;
}

}  // namespace

template <typename T>
class AstComputeColumnNumericTest : public ::testing::Test {};

using numeric_types = ::testing::Types<std::int8_t,
                                       std::int16_t,
                                       std::int32_t,
                                       std::int64_t,
                                       std::uint8_t,
                                       std::uint32_t,
                                       std::uint64_t,
                                       float,
                                       double>;
TYPED_TEST_SUITE(AstComputeColumnNumericTest, numeric_types);

TYPED_TEST(AstComputeColumnNumericTest, OperatorsColumnsLiteralsAndNulls)
{
  using T = TypeParam;
  std::mt19937 random(20261224);
  for (auto const rows : matrix_row_counts) {
    for (auto const mode : null_modes) {
      auto const left = make_column<T, T>(make_values<T>(rows, false, random), mode, random);
      // Integer divisors are nonzero. Division by zero is undefined for integers.
      auto const right = make_column<T, T>(make_values<T>(rows, true, random), mode, random);
      auto const table = cudf::table_view{{left->view(), right->view()}};
      // Float-to-integer casts are undefined outside the target range, so casts see safe values.
      auto const cast_safe =
        make_column<T, T>(make_cast_safe_values<T>(rows, random), mode, random);
      auto const cast_table = cudf::table_view{{cast_safe->view()}};
      auto const base = type_label<T>() + " rows " + std::to_string(rows) + " " + describe(mode);

      cudf::numeric_scalar<T> valid_literal(static_cast<T>(7), true);
      cudf::numeric_scalar<T> null_literal(static_cast<T>(7), false);
      for (auto const op : arithmetic_and_comparison) {
        cudf::ast::tree tree;
        auto const& a = tree.push(cudf::ast::column_reference(0));
        auto const& b = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(op, a, b));
        check(table,
              tree.back(),
              base + " column " + describe(op) + " column",
              binary_expectation<T>(op));

        cudf::ast::tree literal_tree;
        auto const& column  = literal_tree.push(cudf::ast::column_reference(0));
        auto const& valid   = literal_tree.push(cudf::ast::literal(valid_literal));
        auto const& is_null = literal_tree.push(cudf::ast::literal(null_literal));
        literal_tree.push(cudf::ast::operation(op, column, valid));
        check(table,
              literal_tree.back(),
              base + " column " + describe(op) + " literal",
              binary_expectation<T>(op));
        literal_tree.push(cudf::ast::operation(op, is_null, column));
        check(table,
              literal_tree.back(),
              base + " null literal " + describe(op) + " column",
              binary_expectation<T>(op));
      }
      for (auto const op : bitwise_and_logical) {
        cudf::ast::tree tree;
        auto const& a = tree.push(cudf::ast::column_reference(0));
        auto const& b = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(op, a, b));
        check(table,
              tree.back(),
              base + " column " + describe(op) + " column",
              binary_expectation<T>(op));
      }
      for (auto const op : exact_unary) {
        cudf::ast::tree tree;
        auto const& a = tree.push(cudf::ast::column_reference(0));
        tree.push(cudf::ast::operation(op, a));
        check(is_integer_cast(op) ? cast_table : table,
              tree.back(),
              base + " " + describe(op) + " column",
              unary_expectation<T>(op));
      }
      // A bare column reference and a bare literal (both wrapped in IDENTITY by the parser).
      check(table, cudf::ast::column_reference(1), base + " bare column reference", native());
      check(table, cudf::ast::literal(valid_literal), base + " bare literal", native());
      check(table, cudf::ast::literal(null_literal), base + " bare null literal", native());
    }
  }
}

TEST(AstComputeColumnTest, BooleanLogic)
{
  std::mt19937 random(7);
  for (auto const rows : matrix_row_counts) {
    for (auto const mode : null_modes) {
      std::bernoulli_distribution coin(0.5);
      std::vector<std::uint8_t> a_values(static_cast<std::size_t>(rows));
      std::vector<std::uint8_t> b_values(static_cast<std::size_t>(rows));
      for (std::size_t i = 0; i < a_values.size(); ++i) {
        a_values[i] = coin(random) ? 1 : 0;
        b_values[i] = coin(random) ? 1 : 0;
      }
      auto const a     = make_column<bool, std::uint8_t>(a_values, mode, random);
      auto const b     = make_column<bool, std::uint8_t>(b_values, null_mode::some_null, random);
      auto const table = cudf::table_view{{a->view(), b->view()}};
      auto const base  = "bool rows " + std::to_string(rows) + " " + describe(mode);
      cudf::numeric_scalar<bool> null_literal(false, false);
      for (auto const op : {ast_operator::LOGICAL_AND,
                            ast_operator::LOGICAL_OR,
                            ast_operator::NULL_LOGICAL_AND,
                            ast_operator::NULL_LOGICAL_OR,
                            ast_operator::EQUAL,
                            ast_operator::NULL_EQUAL,
                            ast_operator::NOT_EQUAL}) {
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(op, left, right));
        check(table, tree.back(), base + " " + describe(op), native());
        auto const& null = tree.push(cudf::ast::literal(null_literal));
        tree.push(cudf::ast::operation(op, left, null));
        check(table, tree.back(), base + " " + describe(op) + " null literal", native());
      }
      for (auto const op : {ast_operator::NOT, ast_operator::IS_NULL, ast_operator::IDENTITY}) {
        cudf::ast::tree tree;
        auto const& left = tree.push(cudf::ast::column_reference(0));
        tree.push(cudf::ast::operation(op, left));
        check(table, tree.back(), base + " " + describe(op), native());
      }
    }
  }
}

template <typename Rep>
class AstComputeColumnDecimalTest : public ::testing::Test {};

using decimal_reps = ::testing::Types<std::int32_t, std::int64_t, __int128_t>;
TYPED_TEST_SUITE(AstComputeColumnDecimalTest, decimal_reps);

TYPED_TEST(AstComputeColumnDecimalTest, FixedPointOperators)
{
  using Rep        = TypeParam;
  using decimal    = numeric::fixed_point<Rep, numeric::Radix::BASE_10>;
  auto const scale = numeric::scale_type{-2};
  std::mt19937 random(11);
  for (auto const rows : matrix_row_counts) {
    for (auto const mode : null_modes) {
      // Products of two values stay below 2^31, so no fixed-point product overflows.
      std::uniform_int_distribution<std::int64_t> uniform(-30000, 30000);
      std::vector<Rep> a_values(static_cast<std::size_t>(rows));
      std::vector<Rep> b_values(static_cast<std::size_t>(rows));
      for (std::size_t i = 0; i < a_values.size(); ++i) {
        a_values[i] = static_cast<Rep>(uniform(random));
        b_values[i] = static_cast<Rep>(uniform(random));
      }
      auto const validity = make_validity(rows, mode, random);
      auto const a =
        mode == null_mode::non_nullable
          ? cudf::test::fixed_point_column_wrapper<Rep>(a_values.begin(), a_values.end(), scale)
              .release()
          : cudf::test::fixed_point_column_wrapper<Rep>(
              a_values.begin(), a_values.end(), validity.begin(), scale)
              .release();
      auto const b = cudf::test::fixed_point_column_wrapper<Rep>(
                       b_values.begin(), b_values.end(), validity.begin(), scale)
                       .release();
      auto const table = cudf::table_view{{a->view(), b->view()}};
      auto const base  = "decimal rep " + std::to_string(sizeof(Rep) * 8) + " rows " +
                        std::to_string(rows) + " " + describe(mode);
      cudf::fixed_point_scalar<decimal> literal(Rep{1234}, scale, true);
      // decimal128 supports only comparisons and no decimal128 output (expression_parser.cpp).
      bool const is_decimal128 = std::is_same_v<Rep, __int128_t>;
      auto const binary        = [&](ast_operator op) {
        bool const is_comparison =
          op != ast_operator::ADD && op != ast_operator::SUB && op != ast_operator::MUL;
        return is_decimal128 && !is_comparison ? fails<cudf::data_type_error>() : native();
      };
      auto const unary = [&](ast_operator op) {
        return is_decimal128 && op != ast_operator::IS_NULL ? fails<cudf::data_type_error>()
                                                            : native();
      };
      for (auto const op : {ast_operator::ADD,
                            ast_operator::SUB,
                            ast_operator::MUL,
                            ast_operator::EQUAL,
                            ast_operator::NULL_EQUAL,
                            ast_operator::LESS,
                            ast_operator::GREATER_EQUAL}) {
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(op, left, right));
        check(table, tree.back(), base + " " + describe(op), binary(op));
        auto const& constant = tree.push(cudf::ast::literal(literal));
        tree.push(cudf::ast::operation(op, left, constant));
        check(table, tree.back(), base + " " + describe(op) + " literal", binary(op));
      }
      for (auto const op : {ast_operator::IS_NULL, ast_operator::IDENTITY, ast_operator::ABS}) {
        cudf::ast::tree tree;
        auto const& left = tree.push(cudf::ast::column_reference(0));
        tree.push(cudf::ast::operation(op, left));
        check(table, tree.back(), base + " " + describe(op), unary(op));
      }
    }
  }
}

TEST(AstComputeColumnTest, StringComparisons)
{
  std::mt19937 random(13);
  std::array<std::string, 7> const words{"", "a", "ab", "abc", "b", "\xc3\xa9t\xc3\xa9", "zz"};
  for (auto const rows : matrix_row_counts) {
    for (auto const mode : null_modes) {
      std::uniform_int_distribution<std::size_t> pick(0, words.size() - 1);
      std::vector<std::string> a_values(static_cast<std::size_t>(rows));
      std::vector<std::string> b_values(static_cast<std::size_t>(rows));
      for (std::size_t i = 0; i < a_values.size(); ++i) {
        a_values[i] = words[pick(random)];
        b_values[i] = words[pick(random)];
      }
      auto const validity = make_validity(rows, mode, random);
      auto const a =
        mode == null_mode::non_nullable
          ? cudf::test::strings_column_wrapper(a_values.begin(), a_values.end()).release()
          : cudf::test::strings_column_wrapper(a_values.begin(), a_values.end(), validity.begin())
              .release();
      auto const b =
        cudf::test::strings_column_wrapper(b_values.begin(), b_values.end(), validity.begin())
          .release();
      auto const table = cudf::table_view{{a->view(), b->view()}};
      auto const base  = "string rows " + std::to_string(rows) + " " + describe(mode);
      cudf::string_scalar valid_literal("ab", true);
      cudf::string_scalar null_literal("", false);
      for (auto const op : {ast_operator::EQUAL,
                            ast_operator::NULL_EQUAL,
                            ast_operator::NOT_EQUAL,
                            ast_operator::LESS,
                            ast_operator::GREATER,
                            ast_operator::LESS_EQUAL,
                            ast_operator::GREATER_EQUAL,
                            ast_operator::ADD}) {
        // `string_view` has comparisons but no `+`.
        auto const expected = op == ast_operator::ADD ? fails<cudf::logic_error>() : native();
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(op, left, right));
        check(table, tree.back(), base + " " + describe(op), expected);
        auto const& valid = tree.push(cudf::ast::literal(valid_literal));
        tree.push(cudf::ast::operation(op, left, valid));
        check(table, tree.back(), base + " " + describe(op) + " literal", expected);
        auto const& null = tree.push(cudf::ast::literal(null_literal));
        tree.push(cudf::ast::operation(op, null, right));
        check(table, tree.back(), base + " null literal " + describe(op), expected);
      }
      cudf::ast::tree tree;
      auto const& left = tree.push(cudf::ast::column_reference(0));
      tree.push(cudf::ast::operation(ast_operator::IS_NULL, left));
      check(table, tree.back(), base + " IS_NULL", native());
    }
  }
}

TEST(AstComputeColumnTest, TimestampsAndDurations)
{
  std::mt19937 random(17);
  for (auto const rows : matrix_row_counts) {
    for (auto const mode : null_modes) {
      auto const days = make_values<std::int32_t>(rows, false, random);
      auto const ms   = make_values<std::int64_t>(rows, false, random);
      auto const a    = make_column<cudf::timestamp_D, std::int32_t>(days, mode, random);
      auto const b =
        make_column<cudf::timestamp_D, std::int32_t>(days, null_mode::some_null, random);
      auto const c     = make_column<cudf::timestamp_ms, std::int64_t>(ms, mode, random);
      auto const d     = make_column<cudf::duration_D, std::int32_t>(days, mode, random);
      auto const table = cudf::table_view{{a->view(), b->view(), c->view(), d->view()}};
      auto const base  = "chrono rows " + std::to_string(rows) + " " + describe(mode);
      cudf::timestamp_scalar<cudf::timestamp_D> day_literal(std::int32_t{100}, true);
      cudf::timestamp_scalar<cudf::timestamp_ms> ms_literal(std::int64_t{100}, true);
      for (auto const op : {ast_operator::EQUAL,
                            ast_operator::NULL_EQUAL,
                            ast_operator::LESS,
                            ast_operator::GREATER_EQUAL}) {
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(op, left, right));
        check(table, tree.back(), base + " timestamp_D " + describe(op), native());
        auto const& day = tree.push(cudf::ast::literal(day_literal));
        tree.push(cudf::ast::operation(op, left, day));
        check(table, tree.back(), base + " timestamp_D " + describe(op) + " literal", native());
        auto const& millis    = tree.push(cudf::ast::column_reference(2));
        auto const& ms_scalar = tree.push(cudf::ast::literal(ms_literal));
        tree.push(cudf::ast::operation(op, millis, ms_scalar));
        check(table, tree.back(), base + " timestamp_ms " + describe(op) + " literal", native());
        auto const& duration = tree.push(cudf::ast::column_reference(3));
        tree.push(cudf::ast::operation(op, duration, duration));
        check(table, tree.back(), base + " duration_D " + describe(op), native());
      }
      // Durations add and subtract to a duration of the same type.
      for (auto const op : {ast_operator::ADD, ast_operator::SUB}) {
        cudf::ast::tree tree;
        auto const& duration = tree.push(cudf::ast::column_reference(3));
        tree.push(cudf::ast::operation(op, duration, duration));
        check(table, tree.back(), base + " duration_D " + describe(op), native());
      }
      // Two time points subtract to a duration of their common precision: DURATION_DAYS for
      // timestamp_D, DURATION_MILLISECONDS for timestamp_ms.
      {
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(ast_operator::SUB, left, right));
        check(table, tree.back(), base + " timestamp_D SUB", native());
        auto const& day = tree.push(cudf::ast::literal(day_literal));
        tree.push(cudf::ast::operation(ast_operator::SUB, left, day));
        check(table, tree.back(), base + " timestamp_D SUB literal", native());
        tree.push(cudf::ast::operation(ast_operator::SUB, day, right));
        check(table, tree.back(), base + " literal SUB timestamp_D", native());
        auto const& millis    = tree.push(cudf::ast::column_reference(2));
        auto const& ms_scalar = tree.push(cudf::ast::literal(ms_literal));
        tree.push(cudf::ast::operation(ast_operator::SUB, millis, ms_scalar));
        check(table, tree.back(), base + " timestamp_ms SUB literal", native());
        tree.push(cudf::ast::operation(ast_operator::SUB, millis, millis));
        check(table, tree.back(), base + " timestamp_ms SUB timestamp_ms", native());
      }
      // Two time points have no `+`, and a time point has no conversion to an integer.
      {
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        tree.push(cudf::ast::operation(ast_operator::ADD, left, right));
        check(table, tree.back(), base + " timestamp_D ADD", fails<cudf::logic_error>());
        tree.push(cudf::ast::operation(ast_operator::CAST_TO_INT64, left));
        check(table, tree.back(), base + " timestamp_D CAST_TO_INT64", fails<cudf::logic_error>());
      }
      for (auto const op : {ast_operator::IS_NULL, ast_operator::IDENTITY}) {
        cudf::ast::tree tree;
        auto const& left = tree.push(cudf::ast::column_reference(0));
        tree.push(cudf::ast::operation(op, left));
        check(table, tree.back(), base + " timestamp_D " + describe(op), native());
      }
    }
  }
}

// The AST shapes of GQE's call sites: the round mask, the ordered-window float check, the
// running-window `count > 0`, the key-partitioned bucket mask and the margin-check flags.
TEST(AstComputeColumnTest, CallSiteShapes)
{
  std::mt19937 random(19);
  for (auto const rows : geometry_row_counts) {
    for (auto const mode : null_modes) {
      auto const base = "rows " + std::to_string(rows) + " " + describe(mode);
      auto const x =
        make_column<double, double>(make_values<double>(rows, false, random), mode, random);
      auto const x_table = cudf::table_view{{x->view()}};
      cudf::numeric_scalar<double> zero(0.0, true);
      cudf::numeric_scalar<double> one(1.0, true);
      {
        cudf::ast::tree tree;
        auto const& value      = tree.push(cudf::ast::column_reference(0));
        auto const& difference = tree.push(cudf::ast::operation(ast_operator::SUB, value, value));
        auto const& zero_lit   = tree.push(cudf::ast::literal(zero));
        tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, difference, zero_lit));
        check(x_table, tree.back(), base + " round non-finite mask", native());
      }
      {
        cudf::ast::tree tree;
        auto const& value      = tree.push(cudf::ast::column_reference(0));
        auto const& zero_lit   = tree.push(cudf::ast::literal(zero));
        auto const& one_lit    = tree.push(cudf::ast::literal(one));
        auto const& difference = tree.push(cudf::ast::operation(ast_operator::SUB, value, value));
        auto const& finite =
          tree.push(cudf::ast::operation(ast_operator::EQUAL, difference, zero_lit));
        auto const& not_finite = tree.push(cudf::ast::operation(ast_operator::NOT, finite));
        auto const& is_zero = tree.push(cudf::ast::operation(ast_operator::EQUAL, value, zero_lit));
        auto const& inverse = tree.push(cudf::ast::operation(ast_operator::DIV, one_lit, value));
        auto const& negative_inverse =
          tree.push(cudf::ast::operation(ast_operator::LESS, inverse, zero_lit));
        auto const& negative_zero =
          tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, is_zero, negative_inverse));
        tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, not_finite, negative_zero));
        check(x_table, tree.back(), base + " ordered-window float check", native());
      }
      {
        auto const counts = make_column<std::int64_t, std::int64_t>(
          make_values<std::int64_t>(rows, false, random), mode, random);
        cudf::numeric_scalar<std::int64_t> zero_count(0, true);
        cudf::ast::tree tree;
        auto const& count    = tree.push(cudf::ast::column_reference(0));
        auto const& zero_lit = tree.push(cudf::ast::literal(zero_count));
        tree.push(cudf::ast::operation(ast_operator::GREATER, count, zero_lit));
        check(cudf::table_view{{counts->view()}}, tree.back(), base + " count > 0", native());
      }
      {
        auto const hashes = make_column<std::uint32_t, std::uint32_t>(
          make_values<std::uint32_t>(rows, false, random), null_mode::non_nullable, random);
        cudf::numeric_scalar<std::uint64_t> count(std::uint64_t{7}, true);
        cudf::numeric_scalar<std::uint64_t> shift(std::uint64_t{1} << 32, true);
        cudf::numeric_scalar<std::uint64_t> wanted(std::uint64_t{3}, true);
        cudf::ast::tree tree;
        auto const& hash      = tree.push(cudf::ast::column_reference(0));
        auto const& wide      = tree.push(cudf::ast::operation(ast_operator::CAST_TO_UINT64, hash));
        auto const& count_lit = tree.push(cudf::ast::literal(count));
        auto const& scaled    = tree.push(cudf::ast::operation(ast_operator::MUL, wide, count_lit));
        auto const& shift_lit = tree.push(cudf::ast::literal(shift));
        auto const& bucket = tree.push(cudf::ast::operation(ast_operator::DIV, scaled, shift_lit));
        auto const& wanted_lit = tree.push(cudf::ast::literal(wanted));
        tree.push(cudf::ast::operation(ast_operator::EQUAL, bucket, wanted_lit));
        check(cudf::table_view{{hashes->view()}},
              tree.back(),
              base + " key-partition bucket",
              native());
      }
      {
        cudf::numeric_scalar<double> bound(100.0, true);
        cudf::ast::tree tree;
        auto const& value     = tree.push(cudf::ast::column_reference(0));
        auto const& magnitude = tree.push(cudf::ast::operation(ast_operator::ABS, value));
        auto const& bound_lit = tree.push(cudf::ast::literal(bound));
        auto const& near =
          tree.push(cudf::ast::operation(ast_operator::LESS, magnitude, bound_lit));
        auto const& nan = tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, value, value));
        auto const& is_null  = tree.push(cudf::ast::operation(ast_operator::IS_NULL, value));
        auto const& not_null = tree.push(cudf::ast::operation(ast_operator::NOT, is_null));
        auto const& flagged =
          tree.push(cudf::ast::operation(ast_operator::NULL_LOGICAL_OR, near, nan));
        tree.push(cudf::ast::operation(ast_operator::NULL_LOGICAL_AND, not_null, flagged));
        check(x_table, tree.back(), base + " margin-check flags", native());
      }
    }
  }
}

// Deep trees hold many live intermediates, so the shared-memory limit shrinks the block below
// 128 threads and, for the deepest tree, below one warp.
TEST(AstComputeColumnTest, ManyIntermediatesShrinkTheBlock)
{
  std::mt19937 random(23);
  for (auto const depth : {12, 24, 100}) {
    for (auto const rows : {cudf::size_type{1}, cudf::size_type{389}, cudf::size_type{100'003}}) {
      for (auto const mode : {null_mode::non_nullable, null_mode::some_null}) {
        auto const a = make_column<std::int64_t, std::int64_t>(
          make_values<std::int64_t>(rows, false, random), mode, random);
        auto const b =
          make_column<double, double>(make_values<double>(rows, false, random), mode, random);
        auto const table = cudf::table_view{{a->view(), b->view()}};
        cudf::ast::tree tree;
        auto const& left  = tree.push(cudf::ast::column_reference(0));
        auto const& right = tree.push(cudf::ast::column_reference(1));
        auto const& wide  = tree.push(cudf::ast::operation(ast_operator::CAST_TO_FLOAT64, left));
        cudf::ast::expression const& wide_operand  = wide;
        cudf::ast::expression const& right_operand = right;
        // The sum nests to the right. Each product stays live until the innermost sum, so the
        // plan holds about `depth` live intermediates.
        std::vector<cudf::ast::operation const*> products;
        for (int i = 0; i < depth; ++i) {
          products.push_back(
            &tree.push(cudf::ast::operation(i % 2 == 0 ? ast_operator::MUL : ast_operator::SUB,
                                            i % 3 == 0 ? wide_operand : right_operand,
                                            right_operand)));
        }
        cudf::ast::expression const* sum = products.back();
        for (int i = depth - 2; i >= 0; --i) {
          sum = &tree.push(cudf::ast::operation(ast_operator::ADD, *products[i], *sum));
        }
        check(
          table,
          *sum,
          "depth " + std::to_string(depth) + " rows " + std::to_string(rows) + " " + describe(mode),
          native());
      }
    }
  }
}

TEST(AstComputeColumnTest, SlicedAndMultiColumnInputs)
{
  std::mt19937 random(29);
  constexpr cudf::size_type rows = 1000;
  auto const a                   = make_column<std::int32_t, std::int32_t>(
    make_values<std::int32_t>(rows, false, random), null_mode::some_null, random);
  auto const b = make_column<float, float>(
    make_values<float>(rows, false, random), null_mode::some_null, random);
  auto const c = make_column<std::int32_t, std::int32_t>(
    make_values<std::int32_t>(rows, true, random), null_mode::non_nullable, random);
  for (auto const offset : {cudf::size_type{7}, cudf::size_type{37}}) {
    for (auto const end : {offset, offset + 1, offset + 33, rows}) {
      auto const sa    = cudf::slice(a->view(), {offset, end}).front();
      auto const sb    = cudf::slice(b->view(), {offset, end}).front();
      auto const sc    = cudf::slice(c->view(), {offset, end}).front();
      auto const table = cudf::table_view{{sa, sb, sc}};
      cudf::ast::tree tree;
      auto const& x       = tree.push(cudf::ast::column_reference(0));
      auto const& y       = tree.push(cudf::ast::column_reference(1));
      auto const& z       = tree.push(cudf::ast::column_reference(2));
      auto const& wide_x  = tree.push(cudf::ast::operation(ast_operator::CAST_TO_FLOAT64, x));
      auto const& wide_y  = tree.push(cudf::ast::operation(ast_operator::CAST_TO_FLOAT64, y));
      auto const& sum     = tree.push(cudf::ast::operation(ast_operator::ADD, wide_x, wide_y));
      auto const& wide_z  = tree.push(cudf::ast::operation(ast_operator::CAST_TO_FLOAT64, z));
      auto const& divided = tree.push(cudf::ast::operation(ast_operator::TRUE_DIV, sum, wide_z));
      auto const& mod     = tree.push(cudf::ast::operation(ast_operator::PYMOD, x, z));
      auto const& cast    = tree.push(cudf::ast::operation(ast_operator::CAST_TO_FLOAT64, mod));
      tree.push(cudf::ast::operation(ast_operator::LESS, divided, cast));
      auto const label = "offset " + std::to_string(offset) + " end " + std::to_string(end);
      check(table, tree.back(), label + " comparison", native());
      check(table, divided, label + " division", native());
      check(table, mod, label + " pymod", native());
    }
  }
}

TEST(AstComputeColumnTest, UnsupportedExpressionsThrowLikeCudf)
{
  auto a     = cudf::test::fixed_width_column_wrapper<std::int32_t>({1, 2, 3});
  auto b     = cudf::test::fixed_width_column_wrapper<std::int64_t>({1, 2, 3});
  auto s     = cudf::test::strings_column_wrapper({"x", "y", "z"});
  auto table = cudf::table_view{{a, b, s}};
  {
    cudf::ast::tree tree;
    auto const& left  = tree.push(cudf::ast::column_reference(0));
    auto const& right = tree.push(cudf::ast::column_reference(1));
    tree.push(cudf::ast::operation(ast_operator::ADD, left, right));
    check(table, tree.back(), "int32 + int64", fails<cudf::logic_error>());
  }
  {
    cudf::ast::tree tree;
    auto const& left = tree.push(cudf::ast::column_reference(2));
    tree.push(cudf::ast::operation(ast_operator::ABS, left));
    check(table, tree.back(), "ABS of a string", fails<cudf::logic_error>());
  }
  {
    cudf::ast::tree tree;
    auto const& left  = tree.push(cudf::ast::column_reference(0));
    auto const& right = tree.push(cudf::ast::column_reference(7));
    tree.push(cudf::ast::operation(ast_operator::ADD, left, right));
    check(table, tree.back(), "column index out of range", fails<std::out_of_range>());
  }
  {
    auto const scale = numeric::scale_type{0};
    cudf::fixed_point_scalar<numeric::decimal128> literal(__int128_t{5}, scale, true);
    auto d = cudf::test::fixed_point_column_wrapper<__int128_t>({1, 2, 3}, scale);
    cudf::ast::tree tree;
    auto const& left     = tree.push(cudf::ast::column_reference(0));
    auto const& constant = tree.push(cudf::ast::literal(literal));
    tree.push(cudf::ast::operation(ast_operator::ADD, left, constant));
    check(cudf::table_view{{d}}, tree.back(), "DECIMAL128 ADD", fails<cudf::data_type_error>());
  }
}

// Approximate math operators are delegated to cuDF, also when nested below exact operators.
TEST(AstComputeColumnTest, ApproximateOperatorsDelegate)
{
  std::mt19937 random(31);
  auto const x = make_column<double, double>(
    make_values<double>(389, false, random), null_mode::some_null, random);
  auto const table = cudf::table_view{{x->view()}};
  for (auto const op : {ast_operator::SIN,
                        ast_operator::EXP,
                        ast_operator::LOG,
                        ast_operator::CBRT,
                        ast_operator::TANH}) {
    cudf::ast::tree tree;
    auto const& value = tree.push(cudf::ast::column_reference(0));
    tree.push(cudf::ast::operation(op, value));
    check(table, tree.back(), describe(op), delegated());
  }
  cudf::ast::tree tree;
  auto const& value = tree.push(cudf::ast::column_reference(0));
  tree.push(cudf::ast::operation(ast_operator::POW, value, value));
  check(table, tree.back(), "POW", delegated());
  cudf::ast::tree nested;
  auto const& x_ref   = nested.push(cudf::ast::column_reference(0));
  auto const& sine    = nested.push(cudf::ast::operation(ast_operator::SIN, x_ref));
  auto const& sum     = nested.push(cudf::ast::operation(ast_operator::ADD, x_ref, sine));
  auto const& is_null = nested.push(cudf::ast::operation(ast_operator::IS_NULL, sum));
  nested.push(cudf::ast::operation(ast_operator::NOT, is_null));
  check(table, nested.back(), "SIN nested below ADD, IS_NULL and NOT", delegated());
}
