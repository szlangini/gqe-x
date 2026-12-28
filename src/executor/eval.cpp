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

#include <gqe/executor/eval.hpp>

#include "masked_ast.hpp"

#include <gqe/executor/decimal_avg.hpp>
#include <gqe/executor/like.hpp>
#include <gqe/executor/spatial_points.hpp>
#include <gqe/executor/spatial_polygons.hpp>
#include <gqe/executor/spatial_temporal.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/datetime.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_checks.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

/**
 * @brief Integer power of 10 in the specified representation type.
 *
 * @tparam Rep Integer representation type for the result.
 * @param exponent Non-negative exponent.
 * @return 10^exponent as Rep.
 */
template <typename Rep = int64_t>
constexpr Rep int_pow10(int32_t exponent)
{
  Rep result = 1;
  for (int32_t i = 0; i < exponent; ++i) {
    result *= 10;
  }
  return result;
}

/**
 * @brief Whether a binary op must avoid the interpreted cuDF AST path for DECIMAL128.
 *
 * cuDF AST intermediates are stored in 8-byte slots, so DECIMAL128 arithmetic silently
 * produces zeros (see `DecimalArithmeticTypes` in cudf/cpp/tests/ast/transform_tests.cpp).
 * DECIMAL128 comparisons and other BOOL-producing ops remain AST-eligible.
 */
[[nodiscard]] constexpr bool is_decimal_arithmetic_op(cudf::binary_operator op)
{
  return op == cudf::binary_operator::ADD || op == cudf::binary_operator::SUB ||
         op == cudf::binary_operator::MUL || op == cudf::binary_operator::DIV;
}

[[nodiscard]] constexpr bool decimal128_interpreted_ast_arithmetic_unsupported(
  cudf::binary_operator op, cudf::data_type const& result_dt)
{
  return result_dt.id() == cudf::type_id::DECIMAL128 && is_decimal_arithmetic_op(op);
}

/**
 * @brief Whether an operation reads fixed-point operand scales when consuming an intermediate.
 *
 * cuDF 26.06's interpreted AST corrupts the scale when reading a fixed-point intermediate.
 * Multiplication and division use only the representation and therefore do not expose this bug,
 * while addition, subtraction, and comparisons rescale their operands and do.
 */
[[nodiscard]] constexpr bool consumes_fixed_point_scale(cudf::binary_operator op)
{
  return op == cudf::binary_operator::ADD || op == cudf::binary_operator::SUB ||
         op == cudf::binary_operator::EQUAL || op == cudf::binary_operator::NOT_EQUAL ||
         op == cudf::binary_operator::LESS || op == cudf::binary_operator::GREATER ||
         op == cudf::binary_operator::LESS_EQUAL || op == cudf::binary_operator::GREATER_EQUAL ||
         op == cudf::binary_operator::NULL_EQUALS;
}

// FIXME (breta): On a high-level, shouldn't we be passing the executor an "executable" plan? The
// scaling logic could already take place on the logical query plan. That would also mean that
// conditioning takes place once, instead of each time evaluate_expressions is called (i.e., for
// each partition).
class binary_op_data_conditioner {
 public:
  binary_op_data_conditioner(cudf::binary_operator op,
                             cudf::table_view const& table,
                             gqe::column_reference_expression const* lhs_ref,
                             gqe::expression_evaluator::evaluation_context const* lhs_context,
                             gqe::column_reference_expression const* rhs_ref,
                             gqe::expression_evaluator::evaluation_context const* rhs_context,
                             cudf::data_type const& result_data_type,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
    : _stream{stream}, _mr{mr}
  {
    cudf::data_type const lhs_type = set_input_and_get_type(LHS, table, lhs_ref, lhs_context);
    cudf::data_type const rhs_type = set_input_and_get_type(RHS, table, rhs_ref, rhs_context);

    _conditioned_binary_op = op;

    bool const has_fixed_point_inputs =
      cudf::is_fixed_point(lhs_type) || cudf::is_fixed_point(rhs_type);
    if (has_fixed_point_inputs) {
      // FIXED POINT NOTES:
      // 1) Binary ops require compatible decimal widths. Different scales are supported.
      // 2) cudf division
      //    a) TRUE_DIV is not allowed
      //    b) Dividend and divisor scales are subtracted for the result scale. This requires
      //       us to cast the dividend to a larger scale to account for the subtraction.
      // 3) cudf does not round. This must be done manually. (not implemented)

      // FIXME (breta): Should TRUE_DIV always be floating point?

      // TRUE_DIV is unsupported when producing fixed-point results.
      if (cudf::is_fixed_point(result_data_type) && op == cudf::binary_operator::TRUE_DIV) {
        throw std::logic_error("TRUE_DIV is not supported for fixed-point (decimal) types.");
      }

      int needed_lhs_scale = 0;
      // If dividing, calculate the scale for the dividend so that we promote to a large enough
      // decimal type. cudf computes: result_scale = lhs_scale - rhs_scale, so we need
      // lhs_cond_scale = result_scale + rhs_scale.
      if (_conditioned_binary_op == cudf::binary_operator::DIV) {
        needed_lhs_scale = result_data_type.scale() + rhs_type.scale();
      }

      // LHS and RSH can be different sizes or non-decimal, so we need to find a common decimal
      // type to promote to when conditioning.
      cudf::type_id const promotion_type =
        gqe::binary_op_decimal_promotion_type(needed_lhs_scale, lhs_type, rhs_type);
      cudf::type_id conditioned_type = promotion_type;
      if (cudf::is_fixed_point(result_data_type)) {
        conditioned_type = std::max(conditioned_type, result_data_type.id());
      }
      GQE_LOG_TRACE(
        "eval::binary_op_data_conditioner: op={} fixed-point conditioning enabled; lhs=({}), "
        "rhs=({}), result=({}), needed_lhs_scale={}, promotion_type_id={}, conditioned_type_id={}",
        static_cast<int>(op),
        gqe::utility::data_type_to_string(lhs_type),
        gqe::utility::data_type_to_string(rhs_type),
        gqe::utility::data_type_to_string(result_data_type),
        needed_lhs_scale,
        static_cast<int>(promotion_type),
        static_cast<int>(conditioned_type));

      condition_fixed_point_inputs(conditioned_type, result_data_type, rhs_type);
    }
  }

  [[nodiscard]] cudf::binary_operator binary_op() const noexcept { return _conditioned_binary_op; }

  [[nodiscard]] cudf::column_view const& lhs_col_view() const noexcept
  {
    return _conditioned_input[LHS].col_view;
  }

  [[nodiscard]] cudf::scalar const* lhs_scalar() const noexcept
  {
    return _conditioned_input[LHS].scalar;
  }

  [[nodiscard]] cudf::column_view const& rhs_col_view() const noexcept
  {
    return _conditioned_input[RHS].col_view;
  }

  [[nodiscard]] cudf::scalar const* rhs_scalar() const noexcept
  {
    return _conditioned_input[RHS].scalar;
  }

 private:
  cudf::data_type set_input_and_get_type(
    int input_idx,
    cudf::table_view const& table,
    gqe::column_reference_expression const* col_ref,
    gqe::expression_evaluator::evaluation_context const* eval_context) noexcept
  {
    if (col_ref) {
      _conditioned_input[input_idx].col_view = table.column(col_ref->column_idx());
      return _conditioned_input[input_idx].col_view.type();
    } else {
      _conditioned_input[input_idx].scalar = eval_context->cudf_scalar.value().get();
      return _conditioned_input[input_idx].scalar->type();
    }
  }

  void condition_fixed_point_inputs(cudf::type_id promotion_type,
                                    cudf::data_type const& result_data_type,
                                    cudf::data_type const& rhs_type)
  {
    // Get the LHS original scale before conditioning.
    auto const& lhs_input  = _conditioned_input[LHS];
    int32_t lhs_orig_scale = !lhs_input.col_view.is_empty() ? lhs_input.col_view.type().scale()
                                                            : lhs_input.scalar->type().scale();

    for (int input_idx = 0; input_idx < INPUT_COUNT; ++input_idx) {
      // The fixed-point scale delta for the conditioned input.
      // condition_fixed_point_input will add the input's original scale to this value.
      int64_t scale_delta = 0;
      // When applying the scale to an original input value, cudf::fixed_point_scalar will shift the
      // decimal point. For example, {2, -3} will become 0.002. Since, we want it to be 2.000, we
      // have to multiply the value such that we pass in {2000, -3}. The exponent is used instead of
      // a pre-computed multiplier so that the multiplication can be done in the target rep type
      // (e.g., __int128_t for DECIMAL128), avoiding integer overflow.
      int32_t multiplier_exp = 0;

      // If dividing, condition the dividend so that cudf produces the correct result scale.
      // cudf computes: result_scale = lhs_cond_scale - rhs_cond_scale
      // The conditioned RHS preserves its original scale, so rhs_cond_scale = rhs_original_scale.
      // We need: lhs_cond_scale = result_scale + rhs_original_scale
      // Since condition_fixed_point_input adds lhs_original_scale:
      //   lhs_cond_scale = scale_delta + lhs_original_scale
      //   scale_delta = result_scale + rhs_original_scale - lhs_original_scale
      if (input_idx == LHS && _conditioned_binary_op == cudf::binary_operator::DIV) {
        scale_delta    = result_data_type.scale() + rhs_type.scale() - lhs_orig_scale;
        multiplier_exp = static_cast<int32_t>(-scale_delta);
      }

      condition_fixed_point_input(input_idx, scale_delta, multiplier_exp, promotion_type);
    }
  }

  void condition_fixed_point_input(int input_idx,
                                   int64_t scale_delta,
                                   int32_t multiplier_exp,
                                   cudf::type_id promotion_type)
  {
    // TODO: Consider checks to avoid unneeded conditioning.
    auto& cond_input = _conditioned_input[input_idx];
    if (!cond_input.col_view.is_empty()) {
      auto const original_type = cond_input.col_view.type();
      auto const target_scale  = scale_delta + cond_input.col_view.type().scale();
      GQE_LOG_TRACE(
        "eval::condition_fixed_point_input: input={} kind=column original=({}) -> "
        "target=(type_id={}, scale={}), "
        "scale_delta={}, multiplier_exp={}",
        input_idx,
        gqe::utility::data_type_to_string(original_type),
        static_cast<int>(promotion_type),
        target_scale,
        scale_delta,
        multiplier_exp);
      cond_input.conditioned_col = cudf::cast(
        cond_input.col_view, cudf::data_type(promotion_type, target_scale), _stream, _mr);
      cond_input.col_view = cond_input.conditioned_col->view();
    } else {
      auto const original_type = cond_input.scalar->type();
      auto const target_scale  = scale_delta + cond_input.scalar->type().scale();
      GQE_LOG_TRACE(
        "eval::condition_fixed_point_input: input={} kind=scalar original=({}) -> "
        "target=(type_id={}, scale={}), "
        "scale_delta={}, multiplier_exp={}",
        input_idx,
        gqe::utility::data_type_to_string(original_type),
        static_cast<int>(promotion_type),
        target_scale,
        scale_delta,
        multiplier_exp);
      cond_input.conditioned_scalar =
        condition_scalar(cond_input.scalar, promotion_type, multiplier_exp, target_scale);
      cond_input.scalar = cond_input.conditioned_scalar.get();
    }
  }

  std::unique_ptr<cudf::scalar> condition_scalar(cudf::scalar* src,
                                                 cudf::type_id dst_type_id,
                                                 int32_t multiplier_exp,
                                                 int64_t scale)
  {
    auto const is_valid = src->is_valid(_stream);
    if (cudf::is_numeric(src->type())) {
      switch (src->type().id()) {
        case cudf::type_id::INT8: {
          auto val = static_cast<cudf::numeric_scalar<int8_t>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::INT16: {
          auto val = static_cast<cudf::numeric_scalar<int16_t>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::INT32: {
          auto val = static_cast<cudf::numeric_scalar<int32_t>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::INT64: {
          auto val = static_cast<cudf::numeric_scalar<int64_t>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::FLOAT32: {
          auto val = static_cast<cudf::numeric_scalar<float>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::FLOAT64: {
          auto val = static_cast<cudf::numeric_scalar<double>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        default: throw std::runtime_error("src is not a numeric scalar type.");
      }
    } else if (cudf::is_fixed_point(src->type())) {
      switch (src->type().id()) {
        case cudf::type_id::DECIMAL32: {
          auto val =
            static_cast<cudf::fixed_point_scalar<numeric::decimal32>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::DECIMAL64: {
          auto val =
            static_cast<cudf::fixed_point_scalar<numeric::decimal64>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        case cudf::type_id::DECIMAL128: {
          auto val =
            static_cast<cudf::fixed_point_scalar<numeric::decimal128>*>(src)->value(_stream);
          return created_conditioned_scalar(val, dst_type_id, multiplier_exp, scale, is_valid);
        }
        default: throw std::runtime_error("src is not a fixed point scalar type.");
      }
    } else {
      throw std::runtime_error("src is an unsupported scalar type.");
    }
  }

  template <typename T, typename Rep>
  [[nodiscard]] T scale_conditioned_value(T const& value, int32_t multiplier_exp)
  {
    if (multiplier_exp > 0) {
      return value * int_pow10<Rep>(multiplier_exp);
    } else if (multiplier_exp < 0) {
      return value / int_pow10<Rep>(-multiplier_exp);
    }
    return value;
  }

  template <typename T>
  std::unique_ptr<cudf::scalar> created_conditioned_scalar(
    T const& val, cudf::type_id dst_type_id, int32_t multiplier_exp, int64_t scale, bool is_valid)
  {
    if (dst_type_id == cudf::type_id::DECIMAL32) {
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal32>>(
        scale_conditioned_value<T, int32_t>(val, multiplier_exp),
        numeric::scale_type(scale),
        is_valid,
        _stream,
        _mr);
    } else if (dst_type_id == cudf::type_id::DECIMAL64) {
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal64>>(
        scale_conditioned_value<T, int64_t>(val, multiplier_exp),
        numeric::scale_type(scale),
        is_valid,
        _stream,
        _mr);
    } else if (dst_type_id == cudf::type_id::DECIMAL128) {
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal128>>(
        scale_conditioned_value<T, __int128_t>(val, multiplier_exp),
        numeric::scale_type(scale),
        is_valid,
        _stream,
        _mr);
    } else {
      throw std::runtime_error("dst_type_id must be a decimal type.");
    }
  }

  enum { LHS, RHS, INPUT_COUNT };

  struct _conditioned_input {
    // Placeholders for potential conditioned vales
    std::unique_ptr<cudf::column> conditioned_col;
    std::unique_ptr<cudf::scalar> conditioned_scalar;
    cudf::column_view col_view;
    cudf::scalar* scalar = nullptr;
  } _conditioned_input[INPUT_COUNT];

  cuda::stream_ref _stream;
  rmm::device_async_resource_ref _mr;
  cudf::binary_operator _conditioned_binary_op;
};

}  // namespace

namespace gqe {

namespace {

/**
 * @brief Whether a cast of `type` to STRING is cuDF's `from_integers` (F14): the signed integer
 * types, whose decimal text with a leading '-' is DuckDB's text of an INTEGER/BIGINT.
 */
[[nodiscard]] bool is_signed_integer_for_string_cast(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64: return true;
    default: return false;
  }
}

// ----- Evidence helpers -----

/**
 * @brief Return the evidence name of an expression type.
 *
 * Names match the enumerator identifiers. A value without a name maps to `unknown`.
 */
[[nodiscard]] char const* evidence_expression_type_name(expression::expression_type type) noexcept
{
  switch (type) {
    case expression::expression_type::column_reference: return "column_reference";
    case expression::expression_type::literal: return "literal";
    case expression::expression_type::is_null: return "is_null";
    case expression::expression_type::cast: return "cast";
    case expression::expression_type::if_then_else: return "if_then_else";
    case expression::expression_type::unary_op: return "unary_op";
    case expression::expression_type::binary_op: return "binary_op";
    case expression::expression_type::scalar_function: return "scalar_function";
    case expression::expression_type::subquery: return "subquery";
    case expression::expression_type::gen_ident_col: return "gen_ident_col";
  }
  return "unknown";
}

/**
 * @brief Open the evidence range of one top-level expression evaluation.
 *
 * Opens `gqe_expr:<task label>:<ordinal>:<expression type>:<mode>`. The ordinal identifies the
 * evaluator's root expression: `ordinal_slot` is assigned on first use and reused afterwards, so
 * a masked attempt and its fallback share one ordinal. A non-null `outcome` names a legitimately
 * kernel-free evaluation and is emitted inside the range as
 * `gqe_evidence:expr_outcome:<task label>:<ordinal>:<expression type>:<mode>:<outcome>`. Inert
 * when evidence is disabled.
 */
void open_expression_evidence(utility::evidence_range& range,
                              std::optional<std::uint64_t>& ordinal_slot,
                              expression::expression_type type,
                              char const* mode,
                              char const* outcome) noexcept
{
  if (!utility::evidence_enabled()) { return; }
  if (!ordinal_slot.has_value()) { ordinal_slot = utility::evidence_next_expression_ordinal(); }
  auto const label     = utility::evidence_current_task_label();
  auto const ordinal   = utility::evidence_number(*ordinal_slot);
  auto const type_name = evidence_expression_type_name(type);
  range.open("gqe_expr", label, ordinal, type_name, mode);
  if (outcome != nullptr) {
    utility::evidence_mark("expr_outcome", label, ordinal, type_name, mode, outcome);
  }
}

/**
 * @brief Emit an outcome inside an open expression range, using the evaluator's ordinal.
 *
 * Emits `gqe_evidence:expr_outcome:<task label>:<ordinal>:<expression type>:<mode>:<outcome>`.
 * Inert when evidence is disabled or no ordinal was assigned.
 */
void mark_expression_outcome_in_range(std::optional<std::uint64_t> const& ordinal_slot,
                                      expression::expression_type type,
                                      char const* mode,
                                      char const* outcome) noexcept
{
  if (!utility::evidence_enabled() || !ordinal_slot.has_value()) { return; }
  utility::evidence_mark("expr_outcome",
                         utility::evidence_current_task_label(),
                         utility::evidence_number(*ordinal_slot),
                         evidence_expression_type_name(type),
                         mode,
                         outcome);
}

}  // namespace

[[nodiscard]] cudf::ast::ast_operator cudf_to_ast_operator(
  std::variant<cudf::binary_operator, cudf::unary_operator> op)
{
  static const std::unordered_map<std::variant<cudf::binary_operator, cudf::unary_operator>,
                                  cudf::ast::ast_operator>
    _operator_map = {
      {cudf::binary_operator::ADD, cudf::ast::ast_operator::ADD},
      {cudf::binary_operator::SUB, cudf::ast::ast_operator::SUB},
      {cudf::binary_operator::MUL, cudf::ast::ast_operator::MUL},
      {cudf::binary_operator::TRUE_DIV, cudf::ast::ast_operator::TRUE_DIV},
      {cudf::binary_operator::DIV, cudf::ast::ast_operator::DIV},
      {cudf::binary_operator::NULL_LOGICAL_AND, cudf::ast::ast_operator::NULL_LOGICAL_AND},
      {cudf::binary_operator::NULL_LOGICAL_OR, cudf::ast::ast_operator::NULL_LOGICAL_OR},
      {cudf::binary_operator::EQUAL, cudf::ast::ast_operator::EQUAL},
      {cudf::binary_operator::NOT_EQUAL, cudf::ast::ast_operator::NOT_EQUAL},
      {cudf::binary_operator::LESS, cudf::ast::ast_operator::LESS},
      {cudf::binary_operator::GREATER, cudf::ast::ast_operator::GREATER},
      {cudf::binary_operator::LESS_EQUAL, cudf::ast::ast_operator::LESS_EQUAL},
      {cudf::binary_operator::GREATER_EQUAL, cudf::ast::ast_operator::GREATER_EQUAL},
      {cudf::binary_operator::NULL_EQUALS, cudf::ast::ast_operator::NULL_EQUAL},
      {cudf::unary_operator::ABS, cudf::ast::ast_operator::ABS},
      {cudf::unary_operator::NOT,
       cudf::ast::ast_operator::NOT}};  ///> Emum mapper between cudf::{unary|binary}_op and
                                        /// cudf::ast::ast_operator.

  auto search = _operator_map.find(op);
  if (search == _operator_map.end()) {
    throw std::logic_error(
      "Unable to convert cudf::{unary|binary}_operator to cudf::ast::ast_operator");
  }

  return search->second;
}

namespace {

/**
 * @brief The cuDF calls of `round_like_duckdb`, in order, for the evidence plan.
 */
constexpr std::array<char const*, 5> round_dispatches{
  "binary_operation", "round", "binary_operation", "compute_column", "copy_if_else"};

/**
 * @brief SQL `round(x, places)` of a FLOAT64 column as DuckDB 1.5.6 computes it.
 *
 * DuckDB (`RoundOperatorPrecision`) computes `std::round(x * 10^places) / 10^places`, and returns
 * `x` if that is infinite or NaN; for negative `places` it computes `std::round(x / 10^-places) *
 * 10^-places` and returns 0 if that is infinite or NaN. The binary value of `x * 10^places`
 * decides halves: 2.675 * 100 is 267.5 in FLOAT64, so `round(2.675, 2)` is 2.68, while
 * `round(1.005, 2)` is 1.0. `cudf::round` with places other than 0 computes
 * `trunc(x) + round(frac(x) * 10^places) / 10^places` instead and differs (2.675 gives 2.67), so
 * only its 0-places form, which is `::round` (half away from zero), is used, between the same
 * IEEE multiplication and division. Each step rounds exactly as DuckDB's C++ does.
 *
 * @throws std::logic_error If `input` is not FLOAT64.
 */
std::unique_ptr<cudf::column> round_like_duckdb(cudf::column_view const& input,
                                                cudf::size_type places,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::FLOAT64,
              "round() is supported for DOUBLE only, not for " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
  bool const negative = places < 0;
  auto const float64  = cudf::data_type{cudf::type_id::FLOAT64};
  // DuckDB: `std::pow(10, double(places))`, or `std::pow(10, -double(places))` if negative.
  cudf::numeric_scalar<double> const modifier{
    std::pow(10.0, negative ? -static_cast<double>(places) : static_cast<double>(places)),
    true,
    stream,
    mr};
  // Every allocation uses `mr`; each intermediate is released once its consumer has run.
  utility::evidence_expr_dispatch(round_dispatches[0]);
  auto scaled =
    cudf::binary_operation(input,
                           modifier,
                           negative ? cudf::binary_operator::DIV : cudf::binary_operator::MUL,
                           float64,
                           stream,
                           mr);
  utility::evidence_expr_dispatch(round_dispatches[1]);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  // Deprecated for floating point in cuDF 26.10 (`round_decimal` takes integers and fixed point
  // only); the 0-places HALF_UP form is `::round`, which DuckDB uses.
  auto rounded = cudf::round(scaled->view(), 0, cudf::rounding_method::HALF_UP, stream, mr);
#pragma GCC diagnostic pop
  scaled.reset();
  utility::evidence_expr_dispatch(round_dispatches[2]);
  auto const result =
    cudf::binary_operation(rounded->view(),
                           modifier,
                           negative ? cudf::binary_operator::MUL : cudf::binary_operator::DIV,
                           float64,
                           stream,
                           mr);
  rounded.reset();
  // `r - r` is 0 for a finite `r` and NaN for an infinite or NaN one, which compares unequal to 0;
  // a NULL `r` gives a NULL mask entry, which selects the (NULL) result below.
  cudf::ast::tree tree;
  auto const& value = tree.push(cudf::ast::column_reference{0});
  auto const& difference =
    tree.push(cudf::ast::operation{cudf::ast::ast_operator::SUB, value, value});
  cudf::numeric_scalar<double> zero{0.0, true, stream, mr};  // non-const for `cudf::ast::literal`
  auto const& zero_literal = tree.push(cudf::ast::literal{zero});
  auto const& non_finite =
    tree.push(cudf::ast::operation{cudf::ast::ast_operator::NOT_EQUAL, difference, zero_literal});
  utility::evidence_expr_dispatch(round_dispatches[3]);
  auto const mask =
    gqe::detail::compute_ast_column(cudf::table_view{{result->view()}}, non_finite, stream, mr);
  utility::evidence_expr_dispatch(round_dispatches[4]);
  if (negative) { return cudf::copy_if_else(zero, result->view(), mask->view(), stream, mr); }
  return cudf::copy_if_else(input, result->view(), mask->view(), stream, mr);
}

/**
 * @brief The cuDF calls of the F16 decimal functions, in order, for the evidence plan. Each range
 * check is a `cudf::minmax` reduction (also over an all-NULL or empty input).
 */
constexpr std::array<char const*, 4> decimal_scale_dispatches{
  "binary_operation", "round", "minmax", "cast"};
constexpr std::array<char const*, 3> decimal_unscale_dispatches{
  "minmax", "cast", "binary_operation"};
constexpr std::array<char const*, 2> decimal_checked_sum_dispatches{"minmax", "cast_copy"};
/**
 * @brief F22a: `decimal_avg` is one launch of `decimal_avg_kernel` (it also checks the range and
 * writes the null mask) and the copy of its error flag; `decimal_range` a `minmax` check and the
 * copy of its input.
 */
constexpr std::array<char const*, 1> decimal_avg_dispatches{"decimal_avg"};
constexpr std::array<char const*, 2> decimal_range_dispatches{"minmax", "cast_copy"};
/**
 * @brief F33: `date_add_days` is a `minmax` range check and the compiled `binary_operation` of the
 * DATE column and a duration_D scalar.
 */
constexpr std::array<char const*, 2> date_add_days_dispatches{"minmax", "binary_operation"};
/**
 * @brief F43c: `margin_check` is a `compute_column` of the margin predicate and its `reduce`
 * (ANY), the same for the error bound predicate, and the copy of its input; `tie_check` a
 * `minmax` check and the copy of its input.
 */
constexpr std::array<char const*, 5> margin_check_dispatches{
  "compute_column", "reduce", "compute_column", "reduce", "cast_copy"};
constexpr std::array<char const*, 2> tie_check_dispatches{"minmax", "cast_copy"};

/**
 * @brief Spatial S0/S1: each point function is one launch of `spatial_point_kernel` (it decodes
 * and checks every row, writes the values and the null mask and counts the NULL rows) and the
 * copies of its error flag and NULL count. Spatial S2: `st_geomfromwkb` alone is one launch of
 * `geometry_check_kernel` (a 2D POINT, POLYGON or MULTIPOLYGON) and a copy of its input
 * (`st_geometry_check`); `st_within` and `st_intersects` of two columns decode the points and the
 * polygons (`decode_points_kernel`, `count_polygons_kernel`, Thrust scans,
 * `write_polygons_kernel`, `polygon_flags_kernel`), AND the null masks and run `predicate_kernel`
 * (`st_point_in_polygon`).
 */
[[nodiscard]] char const* spatial_point_dispatch(gqe::scalar_function_expression::function_kind kind)
{
  using fn = gqe::scalar_function_expression::function_kind;
  switch (kind) {
    case fn::st_geomfromwkb: return "st_geometry_check";
    case fn::st_within:
    case fn::st_intersects: return "st_point_in_polygon";
    case fn::st_polygon_dwithin: return "st_polygon_dwithin";
    case fn::st_x: return "st_point_x";
    case fn::st_y: return "st_point_y";
    case fn::st_distance: return "st_point_distance";
    default: return "st_point_dwithin";
  }
}

/**
 * @brief Spatial T: each interval function is one launch of its kernel (`ts_diff_kernel`,
 * `interval_avg_kernel`, `interval_micros_kernel`; the first two also write the null mask and
 * check the range) and the copies of the error flag and the NULL count. Spatial S2b:
 * `st_polygon_dwithin` is one launch of `polygon_dwithin_kernel` (see `spatial_point_dispatch`).
 */
[[nodiscard]] char const* interval_dispatch(gqe::scalar_function_expression::function_kind kind)
{
  using fn = gqe::scalar_function_expression::function_kind;
  switch (kind) {
    case fn::ts_diff: return "ts_diff";
    case fn::interval_avg: return "interval_avg";
    default: return "interval_micros";
  }
}

/** @brief The non-NULL minimum and maximum of an INT64 or FLOAT64 column, or nullopt if none. */
template <typename T>
[[nodiscard]] std::optional<std::pair<T, T>> column_range(cudf::column_view const& input,
                                                          cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr)
{
  auto const [minimum, maximum] = cudf::minmax(input, stream, mr);
  if (!minimum->is_valid(stream) || !maximum->is_valid(stream)) { return std::nullopt; }
  return std::pair<T, T>{static_cast<cudf::numeric_scalar<T> const&>(*minimum).value(stream),
                         static_cast<cudf::numeric_scalar<T> const&>(*maximum).value(stream)};
}

/**
 * @brief F16 `decimal_scale(x, s)`: the INT64 A of a DECIMAL(p, s) value, p <= 15, stored as the
 * FLOAT64 x = RN(A / 10^s).
 *
 * K = round half away from zero of RN(x * 10^s). |RN(x * 10^s) - A| <= 2.0001u|A| < 0.23 for
 * |A| < 10^15 (u = 2^-53), so K = A. The rounded values are checked to lie within 10^15 (the
 * largest DECIMAL(15, s) integer is 10^15 - 1) before the INT64 cast, so no out-of-range FLOAT64
 * is cast; a value outside that range is no stored DECIMAL(15, s) and fails loudly.
 *
 * @throws std::logic_error If `input` is not FLOAT64 or `scale` is not in [0, 15].
 * @throws std::overflow_error If a value is outside the DECIMAL(15, s) range.
 */
std::unique_ptr<cudf::column> decimal_scale(cudf::column_view const& input,
                                            std::int64_t scale,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::FLOAT64,
              "decimal_scale() is supported for DOUBLE only, not for " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
  GQE_EXPECTS(scale >= 0 && scale <= 15,
              "decimal_scale() supports the scales 0 to 15, not " + std::to_string(scale),
              std::logic_error);
  auto const float64 = cudf::data_type{cudf::type_id::FLOAT64};
  cudf::numeric_scalar<double> const factor{
    std::pow(10.0, static_cast<double>(scale)), true, stream, mr};
  utility::evidence_expr_dispatch(decimal_scale_dispatches[0]);
  auto scaled =
    cudf::binary_operation(input, factor, cudf::binary_operator::MUL, float64, stream, mr);
  utility::evidence_expr_dispatch(decimal_scale_dispatches[1]);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  // The 0-places HALF_UP form is `::round` (half away from zero), as in `round_like_duckdb`.
  auto rounded = cudf::round(scaled->view(), 0, cudf::rounding_method::HALF_UP, stream, mr);
#pragma GCC diagnostic pop
  scaled.reset();
  utility::evidence_expr_dispatch(decimal_scale_dispatches[2]);
  // NaN compares false: a NaN extreme is out of range too.
  if (auto const range = column_range<double>(rounded->view(), stream, mr);
      range.has_value() && !(range->first > -1e15 && range->second < 1e15)) {
    throw std::overflow_error(
      "decimal_scale(): a value is outside the range of a stored DECIMAL(15, " +
      std::to_string(scale) + ")");
  }
  utility::evidence_expr_dispatch(decimal_scale_dispatches[3]);
  return cudf::cast(rounded->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
}

/**
 * @brief F16 `decimal_unscale(k, s)`: the FLOAT64 RN(k / 10^s), DuckDB's CAST of the DECIMAL
 * k / 10^s to DOUBLE. Both IEEE steps are exact or correctly rounded only for |k| <= 2^53, so a
 * larger |k| fails loudly instead of rounding twice.
 *
 * @throws std::logic_error If `input` is not INT64 or `scale` is not in [0, 15].
 * @throws std::overflow_error If |k| > 2^53 for a non-NULL k.
 */
std::unique_ptr<cudf::column> decimal_unscale(cudf::column_view const& input,
                                              std::int64_t scale,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::INT64,
              "decimal_unscale() is supported for BIGINT only, not for " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
  GQE_EXPECTS(scale >= 0 && scale <= 15,
              "decimal_unscale() supports the scales 0 to 15, not " + std::to_string(scale),
              std::logic_error);
  constexpr std::int64_t limit = std::int64_t{1} << 53;
  utility::evidence_expr_dispatch(decimal_unscale_dispatches[0]);
  if (auto const range = column_range<std::int64_t>(input, stream, mr);
      range.has_value() && (range->first < -limit || range->second > limit)) {
    throw std::overflow_error(
      "decimal_unscale(): a DECIMAL value beyond 2^53 scaled units has no exact DOUBLE");
  }
  auto const float64 = cudf::data_type{cudf::type_id::FLOAT64};
  utility::evidence_expr_dispatch(decimal_unscale_dispatches[1]);
  auto const converted = cudf::cast(input, float64, stream, mr);
  cudf::numeric_scalar<double> const factor{
    std::pow(10.0, static_cast<double>(scale)), true, stream, mr};
  utility::evidence_expr_dispatch(decimal_unscale_dispatches[2]);
  return cudf::binary_operation(
    converted->view(), factor, cudf::binary_operator::DIV, float64, stream, mr);
}

/**
 * @brief F16 `decimal_checked_sum(sum, count, limit)`: `sum` (INT64), if every group summed at
 * most `limit` values (`count`). The planner sets limit = floor((2^62 - 1) / B) for values with
 * |K| <= B, so every accepted sum has |K| <= 2^62 - 1 and its INT64 accumulation (which wraps
 * modulo 2^64 when an intermediate overflows) is exact.
 *
 * @throws std::logic_error If `sum` or `count` is not INT64.
 * @throws std::overflow_error If a count exceeds `limit`.
 */
std::unique_ptr<cudf::column> decimal_checked_sum(cudf::column_view const& sum,
                                                  cudf::column_view const& count,
                                                  std::int64_t limit,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  GQE_EXPECTS(sum.type() == int64 && count.type() == int64,
              "decimal_checked_sum() expects a BIGINT sum and count, not " +
                gqe::utility::data_type_to_string(sum.type()) + " and " +
                gqe::utility::data_type_to_string(count.type()),
              std::logic_error);
  utility::evidence_expr_dispatch(decimal_checked_sum_dispatches[0]);
  if (auto const range = column_range<std::int64_t>(count, stream, mr);
      range.has_value() && range->second > limit) {
    throw std::overflow_error(
      "decimal_checked_sum(): a DECIMAL sum outside the exact INT64 range (more than " +
      std::to_string(limit) + " values in a group)");
  }
  // A same-type cast copies the column.
  utility::evidence_expr_dispatch(decimal_checked_sum_dispatches[1]);
  return cudf::cast(sum, int64, stream, mr);
}

/**
 * @brief F22a `decimal_range(k, limit)`: `k` (INT64) if every non-NULL |k| is below `limit`.
 * gqe-cli sets limit = 10^(p - t + s) for DuckDB's CAST of a DECIMAL of scale s (the scaled
 * integer k) to DECIMAL(p, t), which fails at |value| >= 10^(p - t) ("value is out of range").
 *
 * @throws std::logic_error If `input` is not INT64 or `limit` is not positive.
 * @throws std::overflow_error If |k| >= limit for a non-NULL k.
 */
std::unique_ptr<cudf::column> decimal_range(cudf::column_view const& input,
                                            std::int64_t limit,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  GQE_EXPECTS(input.type() == int64,
              "decimal_range() is supported for BIGINT only, not for " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
  GQE_EXPECTS(limit >= 1,
              "decimal_range() needs a positive limit, not " + std::to_string(limit),
              std::logic_error);
  utility::evidence_expr_dispatch(decimal_range_dispatches[0]);
  // -limit < k < limit; INT64_MIN is below -limit for every positive limit.
  if (auto const range = column_range<std::int64_t>(input, stream, mr);
      range.has_value() && (range->first <= -limit || range->second >= limit)) {
    throw std::overflow_error(
      "decimal_range(): a DECIMAL value of " +
      std::to_string(range->second >= limit ? range->second : range->first) +
      " scaled units, outside the precision of a DECIMAL cast (limit " + std::to_string(limit) +
      ")");
  }
  // A same-type cast copies the column.
  utility::evidence_expr_dispatch(decimal_range_dispatches[1]);
  return cudf::cast(input, int64, stream, mr);
}

/**
 * @brief Whether a non-NULL row of the BOOL8 `flags` is true (`cudf::reduce` ANY).
 */
bool any_true(cudf::column_view const& flags,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr)
{
  auto const any = cudf::reduce(flags,
                                *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type(cudf::type_id::BOOL8),
                                stream,
                                mr);
  return any->is_valid(stream) &&
         static_cast<cudf::numeric_scalar<bool> const&>(*any).value(stream);
}

/**
 * @brief F43c `margin_check(x, n, mean, sd; c, m)`: the FLOAT64 x, if no non-NULL x is NaN or lies
 * within the comparison margin of the literal c (|x - c| <= m * |c|), and if for no non-NULL x
 * the analytic bound on the relative difference between GQE's and DuckDB's x exceeds m / 2.
 * gqe-cli puts it around a STDDEV-derived value compared with c: GQE's value can differ from
 * DuckDB's in its last bits, so outside the margin both compare alike, and within it the query
 * fails instead of guessing. NULL rows stay NULL (a NULL comparison is NULL in both engines).
 *
 * The bound (gqe-cli `stddev_checks::error_bound`, experiment/design/F43-HARD-SINGLES.md F43c r1)
 * of a STDDEV_SAMP over a group of n rows (INT64; gqe-cli passes the group's COUNT(*), an upper
 * bound of the STDDEV's count) whose argument has the mean `mean` and the standard deviation `sd`
 * (FLOAT64) is B = (8 n kappa + 16) u + 2 n^2 kappa^2 u^2 with the condition number
 * kappa^2 = 1 + n mean^2 / ((n - 1) sd^2) and u = 2^-53, evaluated in this order. It is checked
 * where n >= 2 and sd > 0 (an exact 0 or a single row: 16 u <= m / 2 for every admitted m); a
 * group of 2^22 rows or more fails (INTEGER sums are exact in DOUBLE below it). NULL n, mean or sd
 * skip the bound.
 *
 * @throws std::logic_error If the inputs are not FLOAT64, INT64, FLOAT64 and FLOAT64, c is not
 * finite or m is not in [2^-48, 1).
 * @throws std::domain_error If a value is NaN or within the margin, or its bound exceeds m / 2.
 */
std::unique_ptr<cudf::column> margin_check(cudf::column_view const& input,
                                           cudf::column_view const& rows,
                                           cudf::column_view const& mean,
                                           cudf::column_view const& sd,
                                           double literal,
                                           double margin,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  using cudf::ast::ast_operator;
  auto const float64 = cudf::data_type{cudf::type_id::FLOAT64};
  auto const int64   = cudf::data_type{cudf::type_id::INT64};
  GQE_EXPECTS(input.type() == float64 && rows.type() == int64 && mean.type() == float64 &&
                sd.type() == float64,
              "margin_check() is supported for DOUBLE values with BIGINT counts and DOUBLE means "
              "and standard deviations only, not for " +
                gqe::utility::data_type_to_string(input.type()) + ", " +
                gqe::utility::data_type_to_string(rows.type()) + ", " +
                gqe::utility::data_type_to_string(mean.type()) + " and " +
                gqe::utility::data_type_to_string(sd.type()),
              std::logic_error);
  GQE_EXPECTS(std::isfinite(literal) && margin >= gqe::stddev_check_expression::min_margin &&
                margin < 1.0,
              "margin_check() needs a finite literal and a margin in [2^-48, 1)",
              std::logic_error);
  // The shortest text that reads back as the same DOUBLE (as gqe-cli prints the literal).
  auto const shortest = [](double value) {
    std::array<char, 32> buffer{};
    auto const [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    return error == std::errc{} ? std::string(buffer.data(), end) : std::to_string(value);
  };

  // 1. The values within the margin of c, or NaN.
  {
    double const bound = margin * std::abs(literal);
    // Non-const for `cudf::ast::literal`.
    cudf::numeric_scalar<double> c{literal, true, stream, mr};
    cudf::numeric_scalar<double> limit{bound, true, stream, mr};
    cudf::ast::tree tree;
    auto const& x        = tree.push(cudf::ast::column_reference(0));
    auto const& distance = tree.push(cudf::ast::operation(
      ast_operator::ABS,
      tree.push(cudf::ast::operation(ast_operator::SUB, x, tree.push(cudf::ast::literal(c))))));
    auto const& near     = tree.push(cudf::ast::operation(
      ast_operator::LESS_EQUAL, distance, tree.push(cudf::ast::literal(limit))));
    // NaN is the only value unequal to itself.
    auto const& nan = tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, x, x));
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, near, nan));
    utility::evidence_expr_dispatch(margin_check_dispatches[0]);
    auto const flags =
      gqe::detail::compute_ast_column(cudf::table_view{{input}}, tree.back(), stream, mr);
    utility::evidence_expr_dispatch(margin_check_dispatches[1]);
    if (any_true(flags->view(), stream, mr)) {
      throw std::domain_error(
        "margin_check(): a STDDEV-derived value is NaN or within the comparison margin of " +
        shortest(literal) + " (|x - " + shortest(literal) + "| <= " + shortest(margin) + " * " +
        shortest(std::abs(literal)) +
        "); GQE's STDDEV can differ from DuckDB's in its last bits, so the comparison could "
        "decide differently");
    }
  }

  // 2. The rows with a value whose group has 2^22 rows or more, or whose bound exceeds m / 2.
  {
    // Non-const for `cudf::ast::literal`.
    cudf::numeric_scalar<std::int64_t> max_rows{std::int64_t{1} << 22, true, stream, mr};
    cudf::numeric_scalar<std::int64_t> two_rows{2, true, stream, mr};
    cudf::numeric_scalar<double> zero{0.0, true, stream, mr};
    cudf::numeric_scalar<double> one{1.0, true, stream, mr};
    cudf::numeric_scalar<double> two{2.0, true, stream, mr};
    cudf::numeric_scalar<double> eight{8.0, true, stream, mr};
    cudf::numeric_scalar<double> sixteen{16.0, true, stream, mr};
    cudf::numeric_scalar<double> u{0x1p-53, true, stream, mr};
    cudf::numeric_scalar<double> half{margin / 2.0, true, stream, mr};
    cudf::ast::tree tree;
    auto const op = [&tree](ast_operator kind, auto const&... operands) -> auto const& {
      return tree.push(cudf::ast::operation(kind, operands...));
    };
    auto const& x   = tree.push(cudf::ast::column_reference(0));
    auto const& n   = tree.push(cudf::ast::column_reference(1));
    auto const& mu  = tree.push(cudf::ast::column_reference(2));
    auto const& s   = tree.push(cudf::ast::column_reference(3));
    auto const lit = [&tree](auto& scalar) -> auto const& {
      return tree.push(cudf::ast::literal(scalar));
    };
    auto const& nf = op(ast_operator::CAST_TO_FLOAT64, n);
    // kappa^2 = 1 + ((n * mean) * mean) / (((n - 1) * sd) * sd)
    auto const& kappa2 = op(
      ast_operator::ADD,
      lit(one),
      op(ast_operator::DIV,
         op(ast_operator::MUL, op(ast_operator::MUL, nf, mu), mu),
         op(ast_operator::MUL,
            op(ast_operator::MUL, op(ast_operator::SUB, nf, lit(one)), s),
            s)));
    // B = ((8 * n) * sqrt(kappa^2) + 16) * u + ((((2 * n) * n) * kappa^2) * u) * u
    auto const& first = op(
      ast_operator::MUL,
      op(ast_operator::ADD,
         op(ast_operator::MUL,
            op(ast_operator::MUL, lit(eight), nf),
            op(ast_operator::SQRT, kappa2)),
         lit(sixteen)),
      lit(u));
    auto const& two_n2 = op(ast_operator::MUL, op(ast_operator::MUL, lit(two), nf), nf);
    auto const& second = op(
      ast_operator::MUL,
      op(ast_operator::MUL, op(ast_operator::MUL, two_n2, kappa2), lit(u)),
      lit(u));
    auto const& bound    = op(ast_operator::ADD, first, second);
    auto const& checked  = op(ast_operator::NULL_LOGICAL_AND,
                             op(ast_operator::GREATER_EQUAL, n, lit(two_rows)),
                             op(ast_operator::GREATER, s, lit(zero)));
    auto const& exceeds  = op(ast_operator::NULL_LOGICAL_AND,
                             checked,
                             op(ast_operator::GREATER, bound, lit(half)));
    auto const& too_many = op(ast_operator::GREATER_EQUAL, n, lit(max_rows));
    op(ast_operator::NULL_LOGICAL_AND,
       op(ast_operator::NOT, op(ast_operator::IS_NULL, x)),
       op(ast_operator::NULL_LOGICAL_OR, too_many, exceeds));
    utility::evidence_expr_dispatch(margin_check_dispatches[2]);
    auto const flags = gqe::detail::compute_ast_column(
      cudf::table_view{{input, rows, mean, sd}}, tree.back(), stream, mr);
    utility::evidence_expr_dispatch(margin_check_dispatches[3]);
    if (any_true(flags->view(), stream, mr)) {
      throw std::domain_error(
        "margin_check(): the error bound of a STDDEV-derived value exceeds half the comparison "
        "margin " +
        shortest(margin) +
        " (from its group's row count, mean and standard deviation, or 2^22 rows or more); GQE's "
        "and DuckDB's STDDEV could differ by more, so the comparison could decide differently");
    }
  }
  // A same-type cast copies the column.
  utility::evidence_expr_dispatch(margin_check_dispatches[4]);
  return cudf::cast(input, float64, stream, mr);
}

/**
 * @brief F43c `tie_check(n)`: the INT64 n, if no non-NULL n exceeds 1. gqe-cli computes n as the
 * number of rows that share the exact sort keys before a STDDEV-derived sort key: then that key
 * never decides the order (its last bits can differ from DuckDB's).
 *
 * @throws std::logic_error If `count` is not INT64.
 * @throws std::domain_error If a count exceeds 1.
 */
std::unique_ptr<cudf::column> tie_check(cudf::column_view const& count,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  GQE_EXPECTS(count.type() == int64,
              "tie_check() is supported for BIGINT only, not for " +
                gqe::utility::data_type_to_string(count.type()),
              std::logic_error);
  utility::evidence_expr_dispatch(tie_check_dispatches[0]);
  if (auto const range = column_range<std::int64_t>(count, stream, mr);
      range.has_value() && range->second > 1) {
    throw std::domain_error("tie_check(): " + std::to_string(range->second) +
                            " rows share the sort keys before a STDDEV-derived sort key; GQE's "
                            "STDDEV can differ from DuckDB's in its last bits, so their order "
                            "could differ");
  }
  utility::evidence_expr_dispatch(tie_check_dispatches[1]);
  return cudf::cast(count, int64, stream, mr);
}

/**
 * @brief F33 `date_add_days(d, n)`: DuckDB's DATE + INTEGER, the TIMESTAMP_DAYS d + n days.
 * DuckDB's finite DATE range is the days +-2147483646 (its infinities are +-2147483647); DuckDB
 * fails with "Date out of range" if a result leaves it. The non-NULL minimum and maximum of the
 * input and their shifts must lie in it (an infinity input fails too: DuckDB would keep it). NULL
 * rows stay NULL. An all-NULL or empty input gives an all-NULL column of its size without the
 * range check and the shift (F33 r1, Codex review-f33-r1: `cudf::minmax` launches no kernel
 * there), and no dispatch is marked; the evidence plan declares none for an all-NULL input column.
 *
 * @throws std::logic_error If `input` is not TIMESTAMP_DAYS or |days| > 106751.
 * @throws std::overflow_error "Date out of range" if a value or a result is outside the range.
 */
std::unique_ptr<cudf::column> date_add_days(cudf::column_view const& input,
                                            std::int64_t days,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::TIMESTAMP_DAYS,
              "date_add_days() is supported for DATE only, not for " +
                gqe::utility::data_type_to_string(input.type()),
              std::logic_error);
  GQE_EXPECTS(days >= -gqe::date_add_days_expression::max_days &&
                days <= gqe::date_add_days_expression::max_days,
              "date_add_days() needs at most 106751 days, not " + std::to_string(days),
              std::logic_error);
  constexpr std::int64_t last_day = 2'147'483'646;
  if (input.null_count() == input.size()) {
    return cudf::make_timestamp_column(
      input.type(), input.size(), cudf::mask_state::ALL_NULL, stream, mr);
  }
  utility::evidence_expr_dispatch(date_add_days_dispatches[0]);
  auto const [minimum, maximum] = cudf::minmax(input, stream, mr);
  if (minimum->is_valid(stream) && maximum->is_valid(stream)) {
    auto const day = [&](cudf::scalar const& value) -> std::int64_t {
      return static_cast<cudf::timestamp_scalar<cudf::timestamp_D> const&>(value)
        .value(stream)
        .time_since_epoch()
        .count();
    };
    auto const low  = day(*minimum);
    auto const high = day(*maximum);
    auto const outside = [&](std::int64_t d) { return d < -last_day || d > last_day; };
    if (outside(low) || outside(high) || outside(low + days) || outside(high + days)) {
      throw std::overflow_error("Date out of range: date_add_days() of the days [" +
                                std::to_string(low) + ", " + std::to_string(high) + "] and " +
                                std::to_string(days) + " days");
    }
  }
  utility::evidence_expr_dispatch(date_add_days_dispatches[1]);
  cudf::duration_scalar<cudf::duration_D> const shift(
    static_cast<cudf::duration_D::rep>(days), true, stream, mr);
  return cudf::binary_operation(input, shift, cudf::binary_operator::ADD, input.type(), stream, mr);
}

/** @brief The nanoseconds of one tick of a timestamp type, or nullopt for another type. */
[[nodiscard]] std::optional<std::int64_t> nanoseconds_per_tick(cudf::type_id id)
{
  switch (id) {
    case cudf::type_id::TIMESTAMP_DAYS: return std::int64_t{86'400'000'000'000};
    case cudf::type_id::TIMESTAMP_SECONDS: return std::int64_t{1'000'000'000};
    case cudf::type_id::TIMESTAMP_MILLISECONDS: return std::int64_t{1'000'000};
    case cudf::type_id::TIMESTAMP_MICROSECONDS: return std::int64_t{1'000};
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return std::int64_t{1};
    default: return std::nullopt;
  }
}

/**
 * @brief Throws if a cast of `input` to the finer timestamp type `out_type` overflows.
 *
 * `cudf::cast` multiplies the ticks of a coarser timestamp without a range check, so DATE
 * '2500-01-01' as nanoseconds (16725225600000000000, beyond INT64) would wrap to 1915-06-14. SQL
 * engines either represent it or fail; GQE fails. The check reduces the input's minimum and
 * maximum on the device.
 *
 * @throws std::overflow_error If a value is outside the range of `out_type` (for nanoseconds,
 * 1677-09-21 to 2262-04-11).
 */
void check_timestamp_cast_range(cudf::column_view const& input,
                                cudf::data_type out_type,
                                cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  auto const from = nanoseconds_per_tick(input.type().id());
  auto const to   = nanoseconds_per_tick(out_type.id());
  if (!from || !to || *from <= *to || input.size() == input.null_count()) { return; }
  auto const factor = *from / *to;
  // The ticks of TIMESTAMP_DAYS are INT32, those of the other timestamps INT64.
  bool const days = input.type().id() == cudf::type_id::TIMESTAMP_DAYS;
  auto const ticks =
    cudf::bit_cast(input, cudf::data_type{days ? cudf::type_id::INT32 : cudf::type_id::INT64});
  auto const extrema = cudf::minmax(ticks, stream, mr);
  auto const value   = [&](cudf::scalar const& scalar) -> std::int64_t {
    if (days) {
      return static_cast<cudf::numeric_scalar<std::int32_t> const&>(scalar).value(stream);
    }
    return static_cast<cudf::numeric_scalar<std::int64_t> const&>(scalar).value(stream);
  };
  std::array<std::int64_t, 2> const bounds{value(*extrema.first), value(*extrema.second)};
  for (auto const tick : bounds) {
    std::int64_t converted = 0;
    if (__builtin_mul_overflow(tick, factor, &converted)) {
      throw std::overflow_error(
        "Cannot cast " + gqe::utility::data_type_to_string(input.type()) + " to " +
        gqe::utility::data_type_to_string(out_type) + ": the value of " + std::to_string(tick) +
        " ticks since 1970-01-01 is outside the range of the target type (1677-09-21 to "
        "2262-04-11 for nanoseconds)");
    }
  }
}

/**
 * @brief Whether `abs` of a value of `type` can overflow: the smallest value of a signed integer,
 * and the smallest representation of a fixed-point type, have no positive counterpart.
 */
[[nodiscard]] bool abs_can_overflow(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DECIMAL128: return true;
    default: return false;
  }
}

/** @brief Whether the scalar `minimum` of type `Scalar` holds the smallest value of `Rep`. */
template <typename Scalar, typename Rep>
[[nodiscard]] bool holds_smallest(cudf::scalar const& minimum, cuda::stream_ref stream)
{
  return static_cast<Scalar const&>(minimum).value(stream) == std::numeric_limits<Rep>::min();
}

/**
 * @brief Throws if `abs` of `input` overflows.
 *
 * cuDF's `ABS` (unary operation and AST operator) does not check overflow: the absolute value of
 * the smallest signed integer wraps to itself, where DuckDB raises "Overflow on abs(...)". GQE
 * fails too. The check reduces the input's minimum on the device.
 *
 * @throws std::overflow_error If `input` holds the smallest value of its type.
 */
void check_abs_range(cudf::column_view const& input,
                     cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
{
  if (!abs_can_overflow(input.type()) || input.size() == input.null_count()) { return; }
  auto const minimum = cudf::minmax(input, stream, mr).first;
  bool overflows     = false;
  switch (input.type().id()) {
    case cudf::type_id::INT8:
      overflows = holds_smallest<cudf::numeric_scalar<std::int8_t>, std::int8_t>(*minimum, stream);
      break;
    case cudf::type_id::INT16:
      overflows =
        holds_smallest<cudf::numeric_scalar<std::int16_t>, std::int16_t>(*minimum, stream);
      break;
    case cudf::type_id::INT32:
      overflows =
        holds_smallest<cudf::numeric_scalar<std::int32_t>, std::int32_t>(*minimum, stream);
      break;
    case cudf::type_id::INT64:
      overflows =
        holds_smallest<cudf::numeric_scalar<std::int64_t>, std::int64_t>(*minimum, stream);
      break;
    case cudf::type_id::DECIMAL32:
      overflows = holds_smallest<cudf::fixed_point_scalar<numeric::decimal32>, std::int32_t>(
        *minimum, stream);
      break;
    case cudf::type_id::DECIMAL64:
      overflows = holds_smallest<cudf::fixed_point_scalar<numeric::decimal64>, std::int64_t>(
        *minimum, stream);
      break;
    case cudf::type_id::DECIMAL128:
      overflows =
        holds_smallest<cudf::fixed_point_scalar<numeric::decimal128>, __int128_t>(*minimum, stream);
      break;
    default: break;
  }
  if (overflows) {
    throw std::overflow_error("Overflow on abs: the input of type " +
                              gqe::utility::data_type_to_string(input.type()) +
                              " holds the smallest value of its type, which has no absolute value "
                              "in that type");
  }
}

/**
 * @brief F38b r2 (Codex review-f38b-r1): the date part `component` of `input` as DuckDB 1.5.6
 * computes it, BIGINT (INT64) for every part.
 *
 * A DATE (`TIMESTAMP_DAYS`): DuckDB's infinity and -infinity are the days +-2147483647, and every
 * part of them is NULL. The day of the week is GQE's own exact INT64 arithmetic for every day
 * (1970-01-01 was a Thursday): DOW (`sunday_zero`) is `(days + 4) mod 7`, ISODOW is
 * `(days + 3) mod 7 + 1` (floored modulo); cuDF's weekday overflows next to the largest days.
 * cuDF's year, month and day are INT16 and exact only for the years -32767 to 32767 (the days
 * -12687428 to 11248737): a finite DATE beyond them fails loudly for YEAR, MONTH and DAY. One AST
 * `compute_column` marks the finite days, one more and an `ANY` reduction check the range
 * (YEAR, MONTH, DAY), one AST `compute_column` (weekday) or `extract_datetime_component` and
 * `cast` compute the part, and `copy_if_else` makes the infinite days NULL.
 *
 * F43d (MLFE uc03): WEEK (`iso_week`, DuckDB's EXTRACT(WEEK)) is the ISO 8601 week of a DATE:
 * the week's Thursday t = days + 4 - ISODOW (the ISO year is t's year), and the week is
 * (day_of_year(t) - 1) / 7 + 1. A `copy_if_else` keeps the finite days and makes the others (the
 * infinities, and NULL rows, whose stored days are arbitrary) day 0, so cuDF's `day_of_year` reads
 * only checked days and their Thursdays, never the wrapped Thursdays of the infinities or arbitrary
 * stored days under NULL (build-093b: memcheck failed the WEEK tests, whose rows hold the
 * infinities and a NULL). One AST `compute_column` computes t in INT64, a `cast` narrows it
 * to the INT32 days (exact: t is within 3 days of a checked day), cuDF's `day_of_year` reads t's
 * proleptic Gregorian day of the year, and one AST `compute_column` divides it into weeks. t's
 * year must be cuDF's: a finite DATE outside -32767-01-04 to 32767-12-28 fails loudly (DuckDB's
 * EXTRACT(WEEK) of every DATE in the years -1000 to 3000 and of the year-boundary weeks of the
 * years -32766 to 32766 equals this algorithm, $SP/f43/uc03/isoweek_model.py).
 *
 * Another input (a TIMESTAMP that is not a loader rule L2 column; gqe-cli lowers the parts of
 * those to Int64 arithmetic): cuDF's component, DOW as its ISO weekday modulo 7, cast to INT64;
 * WEEK of it is refused. Each dispatch takes its expression dispatch mark.
 *
 * @throws std::domain_error If YEAR, MONTH or DAY is asked of a finite DATE beyond the years
 * -32767 to 32767, or WEEK beyond -32767-01-04 to 32767-12-28.
 * @throws std::invalid_argument If WEEK is asked of another input than a DATE.
 */
std::unique_ptr<cudf::column> datepart_like_duckdb(cudf::column_view const& input,
                                                   cudf::datetime::datetime_component component,
                                                   bool sunday_zero,
                                                   bool iso_week,
                                                   cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr,
                                                   rmm::device_async_resource_ref temporary_mr)
{
  using component_t = cudf::datetime::datetime_component;
  using cudf::ast::ast_operator;
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  if (input.type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    if (iso_week) {
      throw std::invalid_argument(
        "GQE extracts the WEEK (ISO 8601 week) only of a DATE, not of " +
        gqe::utility::data_type_to_string(input.type()));
    }
    utility::evidence_expr_dispatch("extract_datetime_component");
    auto const part =
      cudf::datetime::extract_datetime_component(input, component, stream, temporary_mr);
    if (sunday_zero) {
      cudf::numeric_scalar<int64_t> const days_per_week(7, true, stream, temporary_mr);
      utility::evidence_expr_dispatch("binary_operation");
      return cudf::binary_operation(
        part->view(), days_per_week, cudf::binary_operator::MOD, int64, stream, mr);
    }
    utility::evidence_expr_dispatch("cast");
    return cudf::cast(part->view(), int64, stream, mr);
  }
  auto const days = cudf::bit_cast(input, cudf::data_type{cudf::type_id::INT32});
  auto const days_table = cudf::table_view({days});
  constexpr int32_t infinity = std::numeric_limits<int32_t>::max();
  cudf::numeric_scalar<int32_t> plus_infinity(infinity, true, stream, temporary_mr);
  cudf::numeric_scalar<int32_t> minus_infinity(-infinity, true, stream, temporary_mr);
  cudf::ast::tree finite_tree;
  {
    auto const& day  = finite_tree.push(cudf::ast::column_reference(0));
    auto const& plus = finite_tree.push(cudf::ast::literal(plus_infinity));
    auto const& minus = finite_tree.push(cudf::ast::literal(minus_infinity));
    auto const& not_plus =
      finite_tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, day, plus));
    auto const& not_minus =
      finite_tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, day, minus));
    finite_tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, not_plus, not_minus));
  }
  utility::evidence_expr_dispatch("compute_column");
  auto const finite =
    gqe::detail::compute_ast_column(days_table, finite_tree.back(), stream, temporary_mr);

  std::unique_ptr<cudf::column> part;
  if (component == component_t::WEEKDAY) {
    cudf::numeric_scalar<int64_t> shift(sunday_zero ? 4 : 3, true, stream, temporary_mr);
    cudf::numeric_scalar<int64_t> days_per_week(7, true, stream, temporary_mr);
    cudf::numeric_scalar<int64_t> one(1, true, stream, temporary_mr);
    cudf::ast::tree tree;
    auto const& day     = tree.push(cudf::ast::column_reference(0));
    auto const& wide    = tree.push(cudf::ast::operation(ast_operator::CAST_TO_INT64, day));
    auto const& shifted = tree.push(cudf::ast::operation(
      ast_operator::ADD, wide, tree.push(cudf::ast::literal(shift))));
    auto const& weekday = tree.push(cudf::ast::operation(
      ast_operator::PYMOD, shifted, tree.push(cudf::ast::literal(days_per_week))));
    if (!sunday_zero) {
      tree.push(
        cudf::ast::operation(ast_operator::ADD, weekday, tree.push(cudf::ast::literal(one))));
    }
    utility::evidence_expr_dispatch("compute_column");
    part = gqe::detail::compute_ast_column(days_table, tree.back(), stream, temporary_mr);
  } else {
    if (component == component_t::YEAR || component == component_t::MONTH ||
        component == component_t::DAY) {
      // The days of -32767-01-01 and 32767-12-31 (DuckDB 1.5.6); for WEEK, of -32767-01-04 and
      // 32767-12-28, whose weeks' Thursdays are in cuDF's years.
      int32_t const margin = iso_week ? 3 : 0;
      cudf::numeric_scalar<int32_t> first(-12'687'428 + margin, true, stream, temporary_mr);
      cudf::numeric_scalar<int32_t> last(11'248'737 - margin, true, stream, temporary_mr);
      cudf::ast::tree tree;
      auto const& day   = tree.push(cudf::ast::column_reference(0));
      auto const& plus  = tree.push(cudf::ast::literal(plus_infinity));
      auto const& minus = tree.push(cudf::ast::literal(minus_infinity));
      auto const& below = tree.push(cudf::ast::operation(
        ast_operator::LESS, day, tree.push(cudf::ast::literal(first))));
      auto const& above = tree.push(cudf::ast::operation(
        ast_operator::GREATER, day, tree.push(cudf::ast::literal(last))));
      auto const& outside = tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, below, above));
      auto const& not_plus = tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, day, plus));
      auto const& not_minus = tree.push(cudf::ast::operation(ast_operator::NOT_EQUAL, day, minus));
      auto const& finite_day =
        tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, not_plus, not_minus));
      tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, finite_day, outside));
      utility::evidence_expr_dispatch("compute_column");
      auto const violations =
        gqe::detail::compute_ast_column(days_table, tree.back(), stream, temporary_mr);
      utility::evidence_expr_dispatch("reduce");
      auto const any = cudf::reduce(violations->view(),
                                    *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                                    cudf::data_type(cudf::type_id::BOOL8),
                                    stream,
                                    temporary_mr);
      if (any->is_valid(stream) &&
          static_cast<cudf::numeric_scalar<bool> const&>(*any).value(stream)) {
        throw std::domain_error(
          iso_week
            ? "GQE extracts the WEEK of a DATE only from -32767-01-04 to 32767-12-28 (cuDF's INT16 "
              "calendar); DuckDB's DATEs reach the years -5877641 to 5881580"
            : "GQE extracts YEAR, MONTH and DAY of a DATE only for the years -32767 to 32767 "
              "(cuDF's INT16 calendar); DuckDB's DATEs reach the years -5877641 to 5881580");
      }
    }
    if (iso_week) {
      // Only the finite (checked) days: a NULL or infinite day becomes day 0, whose part is
      // replaced by NULL below.
      cudf::numeric_scalar<int32_t> const epoch(0, true, stream, temporary_mr);
      utility::evidence_expr_dispatch("copy_if_else");
      auto const finite_days =
        cudf::copy_if_else(days, epoch, finite->view(), stream, temporary_mr);
      // t = days + 4 - ISODOW, ISODOW = (days + 3) mod 7 + 1 (floored modulo; 1970-01-01 was a
      // Thursday), in INT64.
      cudf::numeric_scalar<int64_t> three(3, true, stream, temporary_mr);
      cudf::numeric_scalar<int64_t> days_per_week(7, true, stream, temporary_mr);
      cudf::ast::tree thursday_tree;
      {
        auto const& day  = thursday_tree.push(cudf::ast::column_reference(0));
        auto const& wide =
          thursday_tree.push(cudf::ast::operation(ast_operator::CAST_TO_INT64, day));
        auto const& shifted = thursday_tree.push(cudf::ast::operation(
          ast_operator::ADD, wide, thursday_tree.push(cudf::ast::literal(three))));
        // days + 4 - ((days + 3) mod 7 + 1) = (days + 3) - (days + 3) mod 7
        auto const& weekday = thursday_tree.push(cudf::ast::operation(
          ast_operator::PYMOD, shifted, thursday_tree.push(cudf::ast::literal(days_per_week))));
        thursday_tree.push(cudf::ast::operation(ast_operator::SUB, shifted, weekday));
      }
      utility::evidence_expr_dispatch("compute_column");
      auto const thursday_days = gqe::detail::compute_ast_column(
        cudf::table_view({finite_days->view()}), thursday_tree.back(), stream, temporary_mr);
      // Every day is checked above or 0, so t is an INT32 day within cuDF's calendar.
      utility::evidence_expr_dispatch("cast");
      auto const thursday_int32 = cudf::cast(
        thursday_days->view(), cudf::data_type{cudf::type_id::INT32}, stream, temporary_mr);
      auto const thursday =
        cudf::bit_cast(thursday_int32->view(), cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});
      utility::evidence_expr_dispatch("day_of_year");
      auto const day_of_year = cudf::datetime::day_of_year(thursday, stream, temporary_mr);
      cudf::numeric_scalar<int64_t> one(1, true, stream, temporary_mr);
      cudf::ast::tree week_tree;
      {
        auto const& doy  = week_tree.push(cudf::ast::column_reference(0));
        auto const& wide = week_tree.push(cudf::ast::operation(ast_operator::CAST_TO_INT64, doy));
        auto const& zero_based = week_tree.push(
          cudf::ast::operation(ast_operator::SUB, wide, week_tree.push(cudf::ast::literal(one))));
        auto const& weeks = week_tree.push(cudf::ast::operation(
          ast_operator::DIV, zero_based, week_tree.push(cudf::ast::literal(days_per_week))));
        week_tree.push(
          cudf::ast::operation(ast_operator::ADD, weeks, week_tree.push(cudf::ast::literal(one))));
      }
      utility::evidence_expr_dispatch("compute_column");
      part = gqe::detail::compute_ast_column(
        cudf::table_view({day_of_year->view()}), week_tree.back(), stream, temporary_mr);
    } else {
      utility::evidence_expr_dispatch("extract_datetime_component");
      auto const component_part =
        cudf::datetime::extract_datetime_component(input, component, stream, temporary_mr);
      utility::evidence_expr_dispatch("cast");
      part = cudf::cast(component_part->view(), int64, stream, temporary_mr);
    }
  }
  cudf::numeric_scalar<int64_t> const null_part(0, false, stream, temporary_mr);
  utility::evidence_expr_dispatch("copy_if_else");
  auto result = cudf::copy_if_else(part->view(), null_part, finite->view(), stream, mr);
  // copy_if_else always allocates a mask (its NULL scalar). cuDF's date parts keep the input's
  // mask: without one and without an infinite DATE, the part has none either (build-091).
  if (!input.nullable() && result->null_count() == 0) {
    result->set_null_mask(rmm::device_buffer{0, stream, mr}, 0);
  }
  return result;
}

/**
 * @brief F43d (MLFE uc03): DuckDB 1.5.6's `lower` of ASCII text: A-Z map to a-z, every other byte
 * stays, NULL stays NULL.
 *
 * cuDF's and DuckDB's (utf8proc) case mappings of other characters are not shown to agree, so a
 * non-NULL string with a byte outside ASCII fails the query instead of answering. A valid UTF-8
 * string is ASCII exactly if its bytes and its characters are as many (every other character has
 * at least two bytes); GQE's strings are DuckDB's VARCHARs (valid UTF-8, checked by DuckDB) and
 * their concatenations and code point slices. `count_bytes` and `count_characters` count, a
 * `binary_operation` compares them, an `ANY` reduction finds a non-ASCII string, and
 * `to_lower` maps the ASCII letters. Each dispatch takes its expression dispatch mark.
 *
 * @throws std::domain_error If a non-NULL string of `input` is not ASCII.
 */
std::unique_ptr<cudf::column> lower_ascii(cudf::column_view const& input,
                                          cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr,
                                          rmm::device_async_resource_ref temporary_mr)
{
  auto const strings = cudf::strings_column_view{input};
  utility::evidence_expr_dispatch("count_bytes");
  auto const bytes = cudf::strings::count_bytes(strings, stream, temporary_mr);
  utility::evidence_expr_dispatch("count_characters");
  auto const characters = cudf::strings::count_characters(strings, stream, temporary_mr);
  utility::evidence_expr_dispatch("binary_operation");
  auto const non_ascii = cudf::binary_operation(bytes->view(),
                                                characters->view(),
                                                cudf::binary_operator::NOT_EQUAL,
                                                cudf::data_type{cudf::type_id::BOOL8},
                                                stream,
                                                temporary_mr);
  utility::evidence_expr_dispatch("reduce");
  auto const any = cudf::reduce(non_ascii->view(),
                                *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type{cudf::type_id::BOOL8},
                                stream,
                                temporary_mr);
  if (any->is_valid(stream) && static_cast<cudf::numeric_scalar<bool> const&>(*any).value(stream)) {
    throw std::domain_error(
      "GQE computes lower() of ASCII text only; lower() of non-ASCII text (DuckDB's utf8proc case "
      "mapping) is not supported");
  }
  utility::evidence_expr_dispatch("to_lower");
  return cudf::strings::to_lower(strings, stream, mr);
}

/**
 * @brief F43e (MLFE uc06): DuckDB 1.5.6's DATE - DATE, the BIGINT difference of the day numbers
 * of two TIMESTAMP_DAYS columns (also for the infinities, the days +-2147483647, as DuckDB), NULL
 * if either is NULL. One AST `compute_column` widens both INT32 day numbers to INT64 and
 * subtracts them: exact, no overflow.
 *
 * @throws std::invalid_argument If an input is not TIMESTAMP_DAYS.
 */
std::unique_ptr<cudf::column> date_diff_days(cudf::column_view const& a,
                                             cudf::column_view const& b,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  if (a.type().id() != cudf::type_id::TIMESTAMP_DAYS ||
      b.type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    throw std::invalid_argument("GQE subtracts DATE - DATE only of two DATEs");
  }
  using cudf::ast::ast_operator;
  auto const int32 = cudf::data_type{cudf::type_id::INT32};
  auto const days  = cudf::table_view({cudf::bit_cast(a, int32), cudf::bit_cast(b, int32)});
  cudf::ast::tree tree;
  auto const& left  = tree.push(cudf::ast::operation(
    ast_operator::CAST_TO_INT64, tree.push(cudf::ast::column_reference(0))));
  auto const& right = tree.push(cudf::ast::operation(
    ast_operator::CAST_TO_INT64, tree.push(cudf::ast::column_reference(1))));
  tree.push(cudf::ast::operation(ast_operator::SUB, left, right));
  utility::evidence_expr_dispatch("compute_column");
  return gqe::detail::compute_ast_column(days, tree.back(), stream, mr);
}

/**
 * @brief Throws if a valid value of `input` is outside the domain of the domain-checked unary
 * operator `op` (F19a, `gqe::is_domain_checked_unary`).
 *
 * - `LOG` (`ln`): a value <= 0, -0.0 and -infinity included, raises as DuckDB 1.5.6 ("cannot take
 *   logarithm of zero" or "of a negative number"); NaN and +infinity pass (DuckDB returns NaN and
 *   +infinity, as cuDF's `LOG`).
 * - `SQRT` (the STDDEV_SAMP root over `M2 / (n - 1)`): a value that is NaN, infinite or negative
 *   raises as DuckDB's "STDDEV_SAMP is out of range!".
 *
 * The check runs on the device: one `cudf::compute_column` of the violation predicate (NULL for a
 * NULL value) and one `ANY` reduction; only the scalar outcome is read on the host. Each dispatch
 * takes its expression dispatch mark (`compute_column`, `reduce`).
 *
 * @throws std::invalid_argument If `input` is not FLOAT64.
 * @throws std::domain_error If a valid value of `input` is outside the domain.
 */
void check_unary_domain(cudf::column_view const& input,
                        cudf::unary_operator op,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(input.type().id() == cudf::type_id::FLOAT64,
              "The input of ln and of the STDDEV square root must be FLOAT64, not " +
                gqe::utility::data_type_to_string(input.type()),
              std::invalid_argument);
  using cudf::ast::ast_operator;
  cudf::numeric_scalar<double> zero(0.0, true, stream);
  cudf::ast::tree tree;
  auto const& value        = tree.push(cudf::ast::column_reference(0));
  auto const& zero_literal = tree.push(cudf::ast::literal(zero));
  if (op == cudf::unary_operator::LOG) {
    tree.push(cudf::ast::operation(ast_operator::LESS_EQUAL, value, zero_literal));
  } else {
    // x - x is 0 exactly for every finite x, NaN for NaN and the infinities.
    auto const& difference = tree.push(cudf::ast::operation(ast_operator::SUB, value, value));
    auto const& finite =
      tree.push(cudf::ast::operation(ast_operator::EQUAL, difference, zero_literal));
    auto const& not_finite = tree.push(cudf::ast::operation(ast_operator::NOT, finite));
    auto const& negative = tree.push(cudf::ast::operation(ast_operator::LESS, value, zero_literal));
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, not_finite, negative));
  }
  utility::evidence_expr_dispatch("compute_column");
  auto const violations =
    gqe::detail::compute_ast_column(cudf::table_view({input}), tree.back(), stream, mr);
  utility::evidence_expr_dispatch("reduce");
  auto const any = cudf::reduce(violations->view(),
                                *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type(cudf::type_id::BOOL8),
                                stream,
                                mr);
  bool const violated =
    any->is_valid(stream) && static_cast<cudf::numeric_scalar<bool> const&>(*any).value(stream);
  if (!violated) { return; }
  if (op == cudf::unary_operator::LOG) {
    throw std::domain_error(
      "Out of Range Error: cannot take logarithm of zero or of a negative number");
  }
  throw std::domain_error("Out of Range Error: STDDEV_SAMP is out of range!");
}

/**
 * @brief F21a: CAST(VARCHAR AS BIGINT) of strings that are [+-]digits within the BIGINT range,
 * where cuDF's `to_integers` equals DuckDB 1.5.6. DuckDB also accepts surrounding whitespace,
 * `_` between digits, exponents, decimals and hexadecimal; GQE fails loudly on every string
 * that is not [+-]digits in range (KNOWN-GQE-LIMITS B-42), as DuckDB does on the empty string,
 * a lone sign, other characters and an overflow. NULL gives NULL.
 *
 * The range check is GQE's own (Codex F21a r1: cuDF's range-checked `is_integer` accumulates the
 * magnitude of INT64_MIN in a signed INT64 and accepts '-92233720368547758080'). A string is in
 * range if it is [+-]digits (`is_integer` without a type) and its digits without the sign and
 * leading zeros (two `strip`) are fewer than 19 bytes (`count_bytes`), or 19 bytes that compare
 * at most "9223372036854775807", or "9223372036854775808" after a '-' (`starts_with`, two string
 * `binary_operation`; digit strings of equal length order as their values). One AST
 * `compute_column` combines them, one `ALL` reduction (NULL rows skipped) decides, and
 * `to_integers` converts. Each dispatch takes its expression dispatch mark.
 *
 * @throws std::domain_error If a valid string is not [+-]digits within the BIGINT range.
 */
std::unique_ptr<cudf::column> strings_to_bigint(cudf::column_view const& input,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref temporary_mr,
                                                rmm::device_async_resource_ref mr)
{
  cudf::strings_column_view const strings{input};
  utility::evidence_expr_dispatch("is_integer");
  auto const digits_only = cudf::strings::is_integer(strings, stream, temporary_mr);
  utility::evidence_expr_dispatch("strip");
  auto const unsigned_text = cudf::strings::strip(strings,
                                                  cudf::strings::side_type::LEFT,
                                                  cudf::string_scalar("+-", true, stream),
                                                  stream,
                                                  temporary_mr);
  utility::evidence_expr_dispatch("strip");
  auto const digits = cudf::strings::strip(cudf::strings_column_view{unsigned_text->view()},
                                           cudf::strings::side_type::LEFT,
                                           cudf::string_scalar("0", true, stream),
                                           stream,
                                           temporary_mr);
  utility::evidence_expr_dispatch("count_bytes");
  auto const length =
    cudf::strings::count_bytes(cudf::strings_column_view{digits->view()}, stream, temporary_mr);
  utility::evidence_expr_dispatch("starts_with");
  auto const negative = cudf::strings::starts_with(
    strings, cudf::string_scalar("-", true, stream), stream, temporary_mr);
  auto const at_most = [&](char const* bound) {
    utility::evidence_expr_dispatch("binary_operation");
    return cudf::binary_operation(digits->view(),
                                  cudf::string_scalar(bound, true, stream),
                                  cudf::binary_operator::LESS_EQUAL,
                                  cudf::data_type(cudf::type_id::BOOL8),
                                  stream,
                                  temporary_mr);
  };
  auto const below_max = at_most("9223372036854775807");
  auto const below_min = at_most("9223372036854775808");

  // digits_only AND (length < 19 OR (length == 19 AND (negative ? below_min : below_max)))
  using cudf::ast::ast_operator;
  cudf::numeric_scalar<cudf::size_type> nineteen(19, true, stream);
  cudf::ast::tree tree;
  auto const& c_digits    = tree.push(cudf::ast::column_reference(0));
  auto const& c_length    = tree.push(cudf::ast::column_reference(1));
  auto const& c_negative  = tree.push(cudf::ast::column_reference(2));
  auto const& c_below_max = tree.push(cudf::ast::column_reference(3));
  auto const& c_below_min = tree.push(cudf::ast::column_reference(4));
  auto const& l_nineteen  = tree.push(cudf::ast::literal(nineteen));
  auto const& shorter  = tree.push(cudf::ast::operation(ast_operator::LESS, c_length, l_nineteen));
  auto const& equal    = tree.push(cudf::ast::operation(ast_operator::EQUAL, c_length, l_nineteen));
  auto const& positive = tree.push(cudf::ast::operation(ast_operator::NOT, c_negative));
  auto const& negative_ok =
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, c_negative, c_below_min));
  auto const& positive_ok =
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, positive, c_below_max));
  auto const& bound_ok =
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, negative_ok, positive_ok));
  auto const& at_bound =
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, equal, bound_ok));
  auto const& in_range =
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, shorter, at_bound));
  tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, c_digits, in_range));
  utility::evidence_expr_dispatch("compute_column");
  auto const valid = gqe::detail::compute_ast_column(cudf::table_view({digits_only->view(),
                                                                       length->view(),
                                                                       negative->view(),
                                                                       below_max->view(),
                                                                       below_min->view()}),
                                                     tree.back(),
                                                     stream,
                                                     temporary_mr);
  utility::evidence_expr_dispatch("reduce");
  auto const all = cudf::reduce(valid->view(),
                                *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type(cudf::type_id::BOOL8),
                                stream,
                                temporary_mr);
  if (all->is_valid(stream) &&
      !static_cast<cudf::numeric_scalar<bool> const&>(*all).value(stream)) {
    throw std::domain_error(
      "Conversion Error: GQE casts VARCHAR to BIGINT only from [+-]digits within the BIGINT "
      "range");
  }
  utility::evidence_expr_dispatch("to_integers");
  return cudf::strings::to_integers(strings, cudf::data_type(cudf::type_id::INT64), stream, mr);
}

/**
 * @brief Whether a cast of `in` to `out` is `strings_to_bigint` (F21a).
 */
[[nodiscard]] bool is_string_to_bigint_cast(cudf::data_type in, cudf::data_type out) noexcept
{
  return in.id() == cudf::type_id::STRING && out.id() == cudf::type_id::INT64;
}

/**
 * @brief F21a: regexp_replace of the closed grammar (`regexp_replace_expression`): cuDF's
 * `extract_single` for a back-reference in a pattern anchored at both ends (P-STRING), else
 * `replace_with_backrefs` for a back-reference, else `replace_re` with every match (-1) or the
 * first (1). The program has cuDF's default flags (`.` without `\n`, `^` at the start only, `\Z`
 * at the end only).
 */
std::unique_ptr<cudf::column> regexp_replace(cudf::column_view const& input,
                                             gqe::regexp_replace_expression const& expression,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref temporary_mr,
                                             rmm::device_async_resource_ref mr)
{
  auto const program = cudf::strings::regex_program::create(expression.pattern());
  cudf::strings_column_view const strings{input};
  if (expression.whole_match_backreference()) {
    // P-STRING (PERF-HOTSPOTS H4 #4, ClickBench q28): the pattern matches the whole string or
    // nothing and the replacement is one group, which every match sets (grammar: capture groups
    // are unquantified and outside any group). So the result is the group of the match, or the
    // input unchanged without one: one regex pass (`extract_single`: cuDF's find, then extract
    // of that match, the calls of `backrefs_fn`) instead of `replace_with_backrefs`'s two (the
    // sizes, then the chars). `extract_single` gives NULL for a NULL input and for no match; the
    // input then fills in the latter (a NULL input stays NULL).
    utility::evidence_expr_dispatch("extract_single");
    auto extracted = cudf::strings::extract_single(
      strings, *program, expression.backreference_group(), stream, mr);
    if (extracted->null_count() == input.null_count()) {
      // Every non-NULL input matched: the NULLs are the input's (no copy needed).
      return extracted;
    }
    utility::evidence_expr_dispatch("replace_nulls");
    return cudf::replace_nulls(extracted->view(), input, stream, mr);
  }
  if (expression.uses_backreference()) {
    utility::evidence_expr_dispatch("replace_with_backrefs");
    return cudf::strings::replace_with_backrefs(
      strings, *program, expression.replacement(), stream, mr);
  }
  cudf::string_scalar const replacement(expression.replacement(), true, stream, temporary_mr);
  auto const max_count = expression.max_count() == 1 ? std::optional<cudf::size_type>{1}
                                                     : std::optional<cudf::size_type>{};
  utility::evidence_expr_dispatch("replace_re");
  return cudf::strings::replace_re(strings, *program, replacement, max_count, stream, mr);
}

/**
 * @brief P-STRING: the fewest options of an IN list that `try_in_list` evaluates as a set
 * membership test. Below it the OR of equalities stays: for a fixed-width value it is one AST
 * kernel, and a hash set's build and probe do not pay off for a few options.
 */
constexpr std::size_t in_list_min_options = 16;

/**
 * @brief Whether `node` is a NULL literal; nullopt if it is a literal of no known C++ type.
 */
[[nodiscard]] std::optional<bool> literal_null(gqe::expression const& node)
{
  std::optional<bool> result;
  auto const probe = [&]<typename T>(std::type_identity<T>) {
    if (auto const* literal = dynamic_cast<gqe::literal_expression<T> const*>(&node)) {
      result = literal->is_null();
    }
  };
  probe(std::type_identity<std::int8_t>{});
  probe(std::type_identity<bool>{});
  probe(std::type_identity<std::int32_t>{});
  probe(std::type_identity<std::int64_t>{});
  probe(std::type_identity<float>{});
  probe(std::type_identity<double>{});
  probe(std::type_identity<numeric::decimal32>{});
  probe(std::type_identity<numeric::decimal64>{});
  probe(std::type_identity<numeric::decimal128>{});
  probe(std::type_identity<std::string>{});
  probe(std::type_identity<cudf::timestamp_D>{});
  return result;
}

/**
 * @brief P-STRING r2 (Codex CP1 r1 major): whether two expressions compute the same value in every
 * row, exactly. `operator==` compares a literal's type and stored value but not whether it is
 * NULL (a typed NULL string holds the empty string), and a CASE compares its children with it.
 * So every node must be `operator==`-equal, a literal must also agree on NULL-ness (a NULL
 * literal equals only a NULL literal of the same type), and the children must be exactly equal,
 * recursively. Unknown literal types are never equal.
 */
[[nodiscard]] bool same_row_value(gqe::expression const& a, gqe::expression const& b)
{
  if (&a == &b) { return true; }
  if (a.type() != b.type() || !(a == b)) { return false; }
  if (a.type() == gqe::expression::expression_type::literal) {
    auto const a_null = literal_null(a);
    auto const b_null = literal_null(b);
    return a_null.has_value() && b_null.has_value() && *a_null == *b_null;
  }
  auto const a_children = a.children();
  auto const b_children = b.children();
  if (a_children.size() != b_children.size()) { return false; }
  for (std::size_t i = 0; i < a_children.size(); ++i) {
    if (a_children[i] == nullptr || b_children[i] == nullptr ||
        !same_row_value(*a_children[i], *b_children[i])) {
      return false;
    }
  }
  return true;
}

/**
 * @brief P-STRING: the value types of an IN list that `try_in_list` takes. Equality is exact on
 * their storage in both evaluations (cuDF's EQUAL of one type and `cudf::contains`); floating
 * point is excluded (NaN and -0.0 compare differently there), as are types without a GQE literal.
 */
[[nodiscard]] bool is_in_list_value_type(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DECIMAL128:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::STRING: return true;
    default: return false;
  }
}

/**
 * @brief The values of `options`, each a `literal_expression<Literal>`, through `convert`; a NULL
 * option sets `has_null` instead.
 *
 * @returns False if an option is another expression.
 */
template <typename Literal, typename Value, typename Convert>
[[nodiscard]] bool in_list_values(std::vector<gqe::expression const*> const& options,
                                  std::vector<Value>& values,
                                  bool& has_null,
                                  Convert convert)
{
  values.reserve(options.size());
  for (auto const* option : options) {
    auto const* literal = dynamic_cast<gqe::literal_expression<Literal> const*>(option);
    if (literal == nullptr) { return false; }
    if (literal->is_null()) {
      has_null = true;
    } else {
      values.push_back(convert(literal->value()));
    }
  }
  return true;
}

/**
 * @brief A column of `type` holding `values` (its storage), copied from the host.
 */
template <typename Rep>
[[nodiscard]] std::unique_ptr<cudf::column> fixed_width_options(cudf::data_type type,
                                                                std::vector<Rep> const& values,
                                                                cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr)
{
  rmm::device_buffer data(values.data(), values.size() * sizeof(Rep), stream, mr);
  // The source is pageable host memory owned by the caller.
  stream.sync();
  return std::make_unique<cudf::column>(
    type, static_cast<cudf::size_type>(values.size()), std::move(data), rmm::device_buffer{}, 0);
}

/**
 * @brief P-STRING: the non-NULL options of an IN list as a column of `type` (the value's type,
 * which every option has), copied from the host without a kernel; `has_null` is set for a NULL
 * option.
 *
 * @returns Null if an option is not a literal of `type`'s C++ type.
 */
[[nodiscard]] std::unique_ptr<cudf::column> make_in_list_options(
  std::vector<gqe::expression const*> const& options,
  cudf::data_type type,
  bool& has_null,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const identity = [](auto value) { return value; };
  auto const rep      = [](auto value) { return value.value(); };
  switch (type.id()) {
    case cudf::type_id::INT8: {
      std::vector<std::int8_t> values;
      if (!in_list_values<std::int8_t>(options, values, has_null, identity)) { return nullptr; }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::INT32: {
      std::vector<std::int32_t> values;
      if (!in_list_values<std::int32_t>(options, values, has_null, identity)) { return nullptr; }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::INT64: {
      std::vector<std::int64_t> values;
      if (!in_list_values<std::int64_t>(options, values, has_null, identity)) { return nullptr; }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::DECIMAL32: {
      std::vector<std::int32_t> values;
      if (!in_list_values<numeric::decimal32>(options, values, has_null, rep)) { return nullptr; }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::DECIMAL64: {
      std::vector<std::int64_t> values;
      if (!in_list_values<numeric::decimal64>(options, values, has_null, rep)) { return nullptr; }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::DECIMAL128: {
      std::vector<__int128_t> values;
      if (!in_list_values<numeric::decimal128>(options, values, has_null, rep)) { return nullptr; }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::TIMESTAMP_DAYS: {
      std::vector<cudf::timestamp_D::rep> values;
      if (!in_list_values<cudf::timestamp_D>(
            options, values, has_null, [](cudf::timestamp_D value) {
              return value.time_since_epoch().count();
            })) {
        return nullptr;
      }
      return fixed_width_options(type, values, stream, mr);
    }
    case cudf::type_id::STRING: {
      std::vector<std::string> values;
      if (!in_list_values<std::string>(options, values, has_null, identity)) { return nullptr; }
      std::vector<cudf::size_type> offsets{0};
      std::string chars;
      for (auto const& value : values) {
        if (chars.size() + value.size() >
            static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max())) {
          return nullptr;
        }
        chars += value;
        offsets.push_back(static_cast<cudf::size_type>(chars.size()));
      }
      auto offsets_column =
        fixed_width_options(cudf::data_type(cudf::type_id::INT32), offsets, stream, mr);
      rmm::device_buffer chars_buffer(chars.data(), chars.size(), stream, mr);
      stream.sync();
      return cudf::make_strings_column(static_cast<cudf::size_type>(values.size()),
                                       std::move(offsets_column),
                                       std::move(chars_buffer),
                                       0,
                                       rmm::device_buffer{});
    }
    default: return nullptr;
  }
}

}  // namespace

[[nodiscard]] std::optional<cudf::ast::ast_operator> cast_to_ast_operator(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::INT64: return cudf::ast::ast_operator::CAST_TO_INT64;
    case cudf::type_id::UINT64: return cudf::ast::ast_operator::CAST_TO_UINT64;
    case cudf::type_id::FLOAT64: return cudf::ast::ast_operator::CAST_TO_FLOAT64;
    default: return std::nullopt;
  }
}

std::string expression_evaluator::evaluation_context::to_string() const noexcept
{
  std::string s = "evaluation_context(" + this->gqe_expression->to_string() + ", ";
  s += (this->cudf_ast_expression.has_value()) ? "has" : "no";
  s += " cudf::ast equivalent, ";
  s += (this->column_idx.has_value())
         ? "column_offset = " + std::to_string(this->column_idx.value()) + ")"
         : "no task)";
  return s;
}

expression_binding::expression_binding(std::span<cudf::size_type const> physical_to_logical)
{
  constexpr auto max_columns = std::numeric_limits<cudf::size_type>::max();
  GQE_EXPECTS(physical_to_logical.size() <= static_cast<std::size_t>(max_columns),
              "expression_binding: too many physical columns",
              std::invalid_argument);
  cudf::size_type required_width = 0;
  for (auto const logical_index : physical_to_logical) {
    GQE_EXPECTS(logical_index >= 0 && logical_index < max_columns,
                "expression_binding: logical index must fit in a cuDF schema",
                std::invalid_argument);
    required_width = std::max(required_width, logical_index + 1);
  }
  _physical_column_count = static_cast<cudf::size_type>(physical_to_logical.size());
  constexpr auto missing = cudf::size_type{-1};
  _logical_to_physical.assign(static_cast<std::size_t>(required_width), missing);
  for (cudf::size_type physical_index = 0; physical_index < _physical_column_count;
       ++physical_index) {
    auto const logical_index = physical_to_logical[physical_index];
    GQE_EXPECTS(_logical_to_physical[logical_index] == missing,
                "expression_binding: mapped logical indices must be unique",
                std::invalid_argument);
    _logical_to_physical[logical_index] = physical_index;
  }
}

cudf::size_type expression_binding::physical_column_index(cudf::size_type logical_index) const
{
  GQE_EXPECTS(logical_index >= 0 && logical_index < required_logical_column_count() &&
                _logical_to_physical[logical_index] >= 0,
              "expression_binding: logical column reference is absent from the physical table",
              std::out_of_range);
  return _logical_to_physical[logical_index];
}

expression_input::expression_input(cudf::table_view table) noexcept
  : _table{table}, _logical_row_count{table.num_rows()}, _binding{nullptr}
{
}

expression_input::expression_input(cudf::table_view table,
                                   expression_binding const& binding,
                                   cudf::size_type logical_row_count)
  : _table{table}, _logical_row_count{logical_row_count}, _binding{&binding}
{
  GQE_EXPECTS(
    logical_row_count >= 0 && (table.num_columns() == 0 || logical_row_count == table.num_rows()),
    "expression_input: logical row count must match table geometry",
    std::invalid_argument);
  GQE_EXPECTS(binding.physical_column_count() == table.num_columns(),
              "expression_input: mapping size must equal the table column count",
              std::invalid_argument);
}

cudf::size_type expression_input::physical_column_index(cudf::size_type logical_index) const
{
  if (_binding != nullptr) { return _binding->physical_column_index(logical_index); }
  GQE_EXPECTS(logical_index >= 0 && logical_index < _table.num_columns(),
              "expression_input: logical column reference is out of range",
              std::out_of_range);
  return logical_index;
}

expression_evaluator::expression_evaluator(expression_input const& input,
                                           expression const* root_expression,
                                           bool use_ast_jit,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref result_mr,
                                           literal_scalar_cache* literal_scalars)
  : _input{input},
    _table{input.table()},
    _root_expression{root_expression},
    _use_ast_jit{use_ast_jit},
    _stream{stream},
    _result_mr{result_mr},
    _temporary_mr{result_mr},
    _literal_scalars{literal_scalars != nullptr && literal_scalar_cache::admits(stream, result_mr)
                       ? literal_scalars
                       : nullptr},
    _root_context{nullptr},
    _next_task{_table.num_columns()}
{
  if (root_expression == nullptr) {
    throw std::invalid_argument("expression_evaluator: root expression must not be null");
  }

  // _column_types is an empty member vector.
  _column_types.reserve(_table.num_columns());
  for (auto const& col : _table) {
    _column_types.push_back(col.type());
  }

  // traverse AST recursively starting at the root node
  _root_expression->accept(*this);

  // mark the root expression as to be evaluated as well
  auto& root_context = this->find_context(_root_expression);
  this->dispatch_task(root_context);
  _root_context = &root_context;
}

[[nodiscard]] std::pair<cudf::column_view, std::unique_ptr<cudf::column>>
expression_evaluator::evaluate(bool use_like_shift_and,
                               std::optional<cudf::table_view> input_override) const
{
  auto table = input_override.value_or(_table);
  if (input_override &&
      (table.num_rows() != _table.num_rows() || !cudf::have_same_types(table, _table))) {
    throw std::invalid_argument(
      "expression_evaluator: override must preserve input shape and types");
  }
  // Opt-in evidence range for this top-level evaluation. The mode names the branch taken below.
  //  - `forward` returns a borrowed input column without device work.
  //  - `empty` materializes an empty column for zero input rows.
  //  - `compute` evaluates the expression with cuDF. Each kernel dispatch below is preceded by an
  //    `expr_dispatch` mark, and the range ends with the `expr_dispatches` count.
  // The dispatch scope is declared after the range, so its count mark lies inside the range.
  utility::evidence_range evidence;
  std::optional<utility::evidence_expr_dispatch_scope> evidence_dispatches;
  if (utility::evidence_enabled()) {
    auto const type = _root_expression->type();
    if (type == expression::expression_type::column_reference) {
      open_expression_evidence(evidence, _evidence_ordinal, type, "forward", "forwarded");
    } else if (_input.row_count() == 0) {
      open_expression_evidence(evidence, _evidence_ordinal, type, "empty", "empty");
    } else {
      open_expression_evidence(evidence, _evidence_ordinal, type, "compute", nullptr);
      if (_evidence_ordinal.has_value()) {
        emit_evidence_plan(table, use_like_shift_and);
        evidence_dispatches.emplace(*_evidence_ordinal);
      }
    }
  }
  if (_root_expression->type() == expression::expression_type::column_reference) {
    auto const index = _root_context->column_idx;
    if (!index || *index < 0 || *index >= table.num_columns()) {
      throw std::logic_error("expression_evaluator: resolved reference is not a table column");
    }
    return {table.column(*index), nullptr};
  }
  if (_input.row_count() == 0) {
    auto output = cudf::make_empty_column(_root_context->data_type());
    auto view   = output->view();
    return {view, std::move(output)};
  }
  auto column_types = this->_column_types;

  // storage for intermediate result columns
  std::vector<std::unique_ptr<cudf::column>> intermediate_results;
  intermediate_results.reserve(_tasks.size());

  // helper function to append any newly generated column to the table
  auto append_result =
    [&table, &column_types, &intermediate_results](std::unique_ptr<cudf::column> result) {
      // All columns in a table_view must have the same row count, and a zero-column table_view
      // cannot represent nonzero row geometry. Reference-free expressions materialize their first
      // result from expression_input::row_count(), so use that column to establish the physical
      // table geometry instead of concatenating it with the empty, zero-row view.
      table = table.num_columns() == 0
                ? cudf::table_view{{result->view()}}
                : cudf::table_view({table, cudf::table_view{{result->view()}}});
      column_types.push_back(result->type());
      intermediate_results.push_back(std::move(result));
    };

  for (auto context : _tasks) {
    auto const output_mr = context == _root_context ? _result_mr : _temporary_mr;
    // cudf::compute_column only supports fixed-width output columns.
    // A zero-column table_view cannot carry non-zero row geometry. Ensure the first task in a
    // reference-free expression uses the fallback path, which expands its scalar to the logical
    // row count. Subsequent tasks can then use the materialized column's geometry.
    bool const has_input_geometry =
      table.num_columns() > 0 || table.num_rows() == _input.row_count();
    bool const can_use_cudf_ast = context->cudf_ast_expression.has_value() &&
                                  cudf::is_fixed_width(context->data_type()) && has_input_geometry;

    if (can_use_cudf_ast) {
      // evaluate the `cudf::ast` (sub-)expression with the semantics of `cudf::compute_column`
      if (_use_ast_jit) {
        utility::evidence_expr_dispatch("compute_column_jit");
        append_result(cudf::compute_column_jit(
          table, *context->cudf_ast_expression.value(), _stream, output_mr));
      } else {
        utility::evidence_expr_dispatch("compute_column");
        append_result(gqe::detail::compute_ast_column(
          table, *context->cudf_ast_expression.value(), _stream, output_mr));
      }
    } else {
      // fallback evaluation method
      auto const expression = context->gqe_expression.get();
      auto const children   = expression->children();

      if (context->in_list_options != nullptr) {
        // P-STRING (`try_in_list`): TRUE where the value is an option, FALSE where it is none,
        // NULL for a NULL value (`cudf::contains` keeps the value's NULLs). With a NULL option, a
        // value that is none of the others is NULL, not FALSE: SQL's OR of the equalities, here
        // as `found OR NULL`.
        auto const value = table.column(context->child_contexts[0]->column_idx.value());
        utility::evidence_expr_dispatch("contains");
        auto found = cudf::contains(context->in_list_options->view(),
                                    value,
                                    _stream,
                                    context->in_list_has_null ? _temporary_mr : output_mr);
        if (context->in_list_has_null) {
          cudf::numeric_scalar<bool> const null_option(false, false, _stream, _temporary_mr);
          utility::evidence_expr_dispatch("binary_operation");
          found = cudf::binary_operation(found->view(),
                                         null_option,
                                         cudf::binary_operator::NULL_LOGICAL_OR,
                                         cudf::data_type(cudf::type_id::BOOL8),
                                         _stream,
                                         output_mr);
        }
        append_result(std::move(found));
        continue;
      }

      switch (expression->type()) {
        case gqe::expression::expression_type::column_reference: {
          throw std::logic_error("Evaluating " + expression->to_string() + " is not supported");
          // TODO either implement a deep copy of the input column to the output table
          // or share a reference-counted view.
          // With this, we can remove the WAR in the evaluate_expressions function
          // for when the input expressions is just a column reference
          break;
        }
        case gqe::expression::expression_type::literal: {
          // expand literal to a column
          utility::evidence_expr_dispatch("fill");
          // Opt-in evidence: the mark
          //   gqe_evidence:expr_fill:<task label>:<ordinal>:<null|valid>:<class>:<rows>
          // with <class> fixed, string or other ties the literal's NULL flag, its type class and
          // the filled row count to this expression range (the NULL columns of the FULL join
          // expansion, SNB bi-8). Only a NULL fixed-width fill launches no kernel: cuDF sets its
          // all-null mask with a memset. A NULL STRING fill still fills its offsets with
          // copy_range_kernel, and a valid fill runs a fill kernel (as `evidence_open_fill` in
          // reduce_aggregate.cpp). The NULL flag was recorded host-side when the literal was
          // visited. Inert when evidence is disabled.
          if (utility::evidence_enabled() && _evidence_ordinal.has_value()) {
            auto const fill_type  = context->cudf_scalar.value()->type();
            auto const type_class = cudf::is_fixed_width(fill_type)           ? "fixed"
                                    : fill_type.id() == cudf::type_id::STRING ? "string"
                                                                              : "other";
            utility::evidence_mark(
              "expr_fill",
              utility::evidence_current_task_label(),
              utility::evidence_number(*_evidence_ordinal),
              context->literal_is_null ? "null" : "valid",
              type_class,
              utility::evidence_number(static_cast<std::uint64_t>(_input.row_count())));
          }
          append_result(cudf::make_column_from_scalar(
            *context->cudf_scalar.value().get(), _input.row_count(), _stream, output_mr));
          break;
        }
        case gqe::expression::expression_type::binary_op: {
          auto const binop = dynamic_cast<gqe::binary_op_expression const*>(expression);

          auto const lhs_ref = dynamic_cast<gqe::column_reference_expression const*>(children[0]);
          auto const rhs_ref = dynamic_cast<gqe::column_reference_expression const*>(children[1]);

          auto const& lhs_context = context->child_contexts[0];
          auto const& rhs_context = context->child_contexts[1];

          // children must either be a column reference or literal expression
          if (!lhs_ref && children[0]->type() != expression::expression_type::literal) {
            throw std::logic_error("Evaluating " + binop->to_string() +
                                   " in the fallback path requires an LHS child which is either a "
                                   "column reference or literal expression but is " +
                                   children[0]->to_string() + ".");
          }

          if (!rhs_ref && children[1]->type() != expression::expression_type::literal) {
            throw std::logic_error("Evaluating " + binop->to_string() +
                                   " in the fallback path requires an LHS child which is either a "
                                   "column reference or literal expression but is " +
                                   children[1]->to_string() + ".");
          }

          auto const binary_op        = binop->binary_operator();
          auto const result_data_type = binop->data_type(column_types);

          binary_op_data_conditioner data_conditioner(binary_op,
                                                      table,
                                                      lhs_ref,
                                                      lhs_context,
                                                      rhs_ref,
                                                      rhs_context,
                                                      result_data_type,
                                                      _stream,
                                                      _temporary_mr);

          // If the expression is a binary op we can evaluate it using `cudf::binary_operation`.
          // Children can only be of type column_reference or literal -> 4 combinations.
          if (lhs_ref || rhs_ref) { utility::evidence_expr_dispatch("binary_operation"); }
          if (lhs_ref && rhs_ref) {
            append_result(cudf::binary_operation(data_conditioner.lhs_col_view(),
                                                 data_conditioner.rhs_col_view(),
                                                 data_conditioner.binary_op(),
                                                 result_data_type,
                                                 _stream,
                                                 output_mr));
          } else if (lhs_ref && !rhs_ref) {
            append_result(cudf::binary_operation(data_conditioner.lhs_col_view(),
                                                 *data_conditioner.rhs_scalar(),
                                                 data_conditioner.binary_op(),
                                                 result_data_type,
                                                 _stream,
                                                 output_mr));
          } else if (!lhs_ref && rhs_ref) {
            append_result(cudf::binary_operation(*data_conditioner.lhs_scalar(),
                                                 data_conditioner.rhs_col_view(),
                                                 data_conditioner.binary_op(),
                                                 result_data_type,
                                                 _stream,
                                                 output_mr));
          } else if (!lhs_ref && !rhs_ref) {
            throw std::logic_error("Evaluating " + binop->to_string() +
                                   " on two scalar inputs in the fallback path is not supported");
          }
          break;
        }
        case gqe::expression::expression_type::unary_op: {
          auto const op      = dynamic_cast<gqe::unary_op_expression const*>(expression);
          auto const col_ref = dynamic_cast<gqe::column_reference_expression const*>(children[0]);

          if (!col_ref) {
            throw std::logic_error(
              "Input of `cudf::unary_operation` must be a column reference but is " +
              children[0]->to_string());
          }

          if (is_domain_checked_unary(op->unary_operator())) {
            check_unary_domain(
              table.column(col_ref->column_idx()), op->unary_operator(), _stream, _temporary_mr);
          }
          utility::evidence_expr_dispatch("unary_operation");
          if (op->unary_operator() == cudf::unary_operator::ABS) {
            check_abs_range(table.column(col_ref->column_idx()), _stream, _temporary_mr);
          }
          append_result(cudf::unary_operation(
            table.column(col_ref->column_idx()), op->unary_operator(), _stream, output_mr));
          break;
        }
        case gqe::expression::expression_type::if_then_else: {
          auto const if_ref = dynamic_cast<gqe::column_reference_expression const*>(children[0]);

          if (!if_ref) {
            throw std::logic_error(
              "Input predicate of `cudf::copy_if_else` must be a column reference but is " +
              children[0]->to_string());
          }

          auto const then_ref = dynamic_cast<gqe::column_reference_expression const*>(children[1]);
          auto const else_ref = dynamic_cast<gqe::column_reference_expression const*>(children[2]);

          auto const& then_context = context->child_contexts[1];
          auto const& else_context = context->child_contexts[2];

          // `cudf::copy_if_else` supports THEN and ELSE children to be either
          // of type column_reference or literal -> 4 combinations.
          utility::evidence_expr_dispatch("copy_if_else");
          if (then_ref && else_ref) {
            append_result(cudf::copy_if_else(table.column(then_ref->column_idx()),
                                             table.column(else_ref->column_idx()),
                                             table.column(if_ref->column_idx()),
                                             _stream,
                                             output_mr));
          }

          if (!then_ref && else_ref) {
            append_result(cudf::copy_if_else(*(then_context->cudf_scalar.value().get()),
                                             table.column(else_ref->column_idx()),
                                             table.column(if_ref->column_idx()),
                                             _stream,
                                             output_mr));
          }

          if (then_ref && !else_ref) {
            append_result(cudf::copy_if_else(table.column(then_ref->column_idx()),
                                             *(else_context->cudf_scalar.value().get()),
                                             table.column(if_ref->column_idx()),
                                             _stream,
                                             output_mr));
          }

          if (!then_ref && !else_ref) {
            append_result(cudf::copy_if_else(*(then_context->cudf_scalar.value().get()),
                                             *(else_context->cudf_scalar.value().get()),
                                             table.column(if_ref->column_idx()),
                                             _stream,
                                             output_mr));
          }
          break;
        }
        case gqe::expression::expression_type::cast: {
          auto const child_ref = dynamic_cast<gqe::column_reference_expression const*>(children[0]);
          GQE_EXPECTS(
            child_ref != nullptr,
            "Input of `cudf::cast` must be a column reference but is " + children[0]->to_string());
          auto const out_type = dynamic_cast<gqe::cast_expression*>(expression)->out_type();
          auto const& input   = table.column(child_ref->column_idx());

          // F14: a cast to STRING (cuDF's `cast` takes fixed-width targets only).
          if (out_type.id() == cudf::type_id::STRING) {
            if (input.type().id() == cudf::type_id::STRING) {
              // A STRING to STRING cast copies the column.
              utility::evidence_expr_dispatch("cast_copy");
              append_result(std::make_unique<cudf::column>(input, _stream, output_mr));
              break;
            }
            if (is_signed_integer_for_string_cast(input.type())) {
              // Decimal digits with a leading '-', as DuckDB casts INTEGER/BIGINT to VARCHAR.
              utility::evidence_expr_dispatch("cast_to_string");
              append_result(cudf::strings::from_integers(input, _stream, output_mr));
              break;
            }
            throw std::invalid_argument(
              "GQE casts to STRING only signed integers and strings, not type id " +
              std::to_string(static_cast<int>(input.type().id())) +
              ": the text of other types could differ from SQL's");
          }

          // F21a: VARCHAR to BIGINT (cuDF's `cast` takes fixed-width inputs only).
          if (is_string_to_bigint_cast(input.type(), out_type)) {
            append_result(strings_to_bigint(input, _stream, _temporary_mr, output_mr));
            break;
          }

          // A same-type cast copies the column instead of converting it.
          utility::evidence_expr_dispatch(input.type() == out_type ? "cast_copy" : "cast");
          check_timestamp_cast_range(input, out_type, _stream, _temporary_mr);
          append_result(cudf::cast(input, out_type, _stream, output_mr));
          break;
        }
        case gqe::expression::expression_type::scalar_function: {
          auto const scalar_func = dynamic_cast<gqe::scalar_function_expression*>(expression);
          auto const col_ref = dynamic_cast<gqe::column_reference_expression const*>(children[0]);

          // Scalar function expressions are always evaluated in the fallback path.
          // Thus, the child expression must always be a column reference.
          if (!col_ref) {
            throw std::logic_error(
              "Input of `gqe::scalar_function_expression` must be a column reference but is " +
              children[0]->to_string());
          }

          switch (scalar_func->fn_kind()) {
            case gqe::scalar_function_expression::function_kind::like: {
              auto const like_expr = dynamic_cast<gqe::like_expression*>(scalar_func);

              if (like_expr->ignore_case()) {
                throw std::logic_error("Evaluating ILIKE expression not implemented");
              }

              // F40 r2 (Codex review-f40-r1): unsupported escapes fail loudly on both paths.
              gqe::check_like_escape(like_expr->pattern(), like_expr->escape_character());
              cudf::string_scalar const escape_char{
                like_expr->escape_character(), true, _stream, _temporary_mr};

              if (use_like_shift_and) {
                // if filter_use_like_shift_and is true,
                // we use the like_shift_and kernel for better performance. F40: the bytewise
                // UTF-8 variant. F40 r3 (Codex review-f40-r2): it is the only LIKE on this path
                // (no cuDF fallback); a '_' (one character in DuckDB, not one byte) and masks
                // above 48 KiB of shared memory fail loudly before the dispatch mark.
                gqe::check_like_utf8_bytewise(like_expr->pattern(),
                                              like_expr->escape_character());
                utility::evidence_expr_dispatch("like_shift_and");
                append_result(gqe::like_utf8_bytewise(table.column(col_ref->column_idx()),
                                                      like_expr->pattern(),
                                                      escape_char,
                                                      _stream,
                                                      output_mr));
              } else {
                utility::evidence_expr_dispatch("like");
                append_result(cudf::strings::like(table.column(col_ref->column_idx()),
                                                  std::string_view{like_expr->pattern()},
                                                  std::string_view{like_expr->escape_character()},
                                                  _stream,
                                                  output_mr));
              }
              break;
            }
            case gqe::scalar_function_expression::function_kind::substr: {
              auto const substr_expr = dynamic_cast<gqe::substr_expression*>(scalar_func);

              auto const start = std::optional{substr_expr->start()};
              auto const end   = std::optional{substr_expr->start() + substr_expr->length()};
              auto const step  = std::optional<cudf::size_type>{1};

              utility::evidence_expr_dispatch("slice_strings");
              append_result(cudf::strings::slice_strings(
                table.column(col_ref->column_idx()), start, end, step, _stream, output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::datepart: {
              auto const dp_expr = dynamic_cast<gqe::datepart_expression*>(scalar_func);
              // F38b r2: DuckDB's BIGINT parts, NULL for the infinite DATEs.
              append_result(datepart_like_duckdb(table.column(col_ref->column_idx()),
                                                 dp_expr->component(),
                                                 dp_expr->sunday_zero(),
                                                 dp_expr->iso_week(),
                                                 _stream,
                                                 output_mr,
                                                 _temporary_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::round: {
              auto const round_expr = dynamic_cast<gqe::round_expression*>(scalar_func);
              append_result(round_like_duckdb(table.column(col_ref->column_idx()),
                                              round_expr->decimal_places(),
                                              _stream,
                                              output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::decimal_scale:
            case gqe::scalar_function_expression::function_kind::decimal_unscale:
            case gqe::scalar_function_expression::function_kind::decimal_range: {
              using kind = gqe::scalar_function_expression::function_kind;
              auto const decimal_expr =
                dynamic_cast<gqe::decimal_function_expression*>(scalar_func);
              auto const& input = table.column(col_ref->column_idx());
              auto const kind_  = scalar_func->fn_kind();
              append_result(
                kind_ == kind::decimal_scale
                  ? decimal_scale(input, decimal_expr->parameter(), _stream, output_mr)
                : kind_ == kind::decimal_unscale
                  ? decimal_unscale(input, decimal_expr->parameter(), _stream, output_mr)
                  : decimal_range(input, decimal_expr->parameter(), _stream, output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::margin_check:
            case gqe::scalar_function_expression::function_kind::tie_check: {
              auto const* check = dynamic_cast<gqe::stddev_check_expression*>(scalar_func);
              GQE_EXPECTS(check != nullptr,
                          "A STDDEV check must be a `stddev_check_expression`",
                          std::logic_error);
              auto const& input = table.column(col_ref->column_idx());
              if (scalar_func->fn_kind() ==
                  gqe::scalar_function_expression::function_kind::tie_check) {
                append_result(tie_check(input, _stream, output_mr));
                break;
              }
              // The group's row count, mean and standard deviation (materialized columns).
              std::array<cudf::column_view, 3> group;
              for (std::size_t i = 0; i < group.size(); ++i) {
                auto const* ref =
                  dynamic_cast<gqe::column_reference_expression const*>(children[i + 1]);
                GQE_EXPECTS(ref != nullptr,
                            "The inputs of `margin_check` must be column references but one is " +
                              children[i + 1]->to_string(),
                            std::logic_error);
                group[i] = table.column(ref->column_idx());
              }
              append_result(margin_check(input,
                                         group[0],
                                         group[1],
                                         group[2],
                                         check->literal(),
                                         check->margin(),
                                         _stream,
                                         output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::date_add_days: {
              auto const* shift = dynamic_cast<gqe::date_add_days_expression*>(scalar_func);
              append_result(date_add_days(
                table.column(col_ref->column_idx()), shift->days(), _stream, output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::decimal_checked_sum: {
              auto const decimal_expr =
                dynamic_cast<gqe::decimal_function_expression*>(scalar_func);
              auto const* count_ref =
                dynamic_cast<gqe::column_reference_expression const*>(children[1]);
              GQE_EXPECTS(count_ref != nullptr,
                          "The count of `decimal_checked_sum` must be a column reference but is " +
                            children[1]->to_string(),
                          std::logic_error);
              append_result(decimal_checked_sum(table.column(col_ref->column_idx()),
                                                table.column(count_ref->column_idx()),
                                                decimal_expr->parameter(),
                                                _stream,
                                                output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::decimal_avg: {
              auto const decimal_expr =
                dynamic_cast<gqe::decimal_function_expression*>(scalar_func);
              auto const* count_ref =
                dynamic_cast<gqe::column_reference_expression const*>(children[1]);
              GQE_EXPECTS(count_ref != nullptr,
                          "The count of `decimal_avg` must be a column reference but is " +
                            children[1]->to_string(),
                          std::logic_error);
              utility::evidence_expr_dispatch(decimal_avg_dispatches[0]);
              append_result(gqe::decimal_avg(table.column(col_ref->column_idx()),
                                             table.column(count_ref->column_idx()),
                                             decimal_expr->parameter(),
                                             _stream,
                                             output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::str_concat: {
              std::vector<cudf::column_view> arguments;
              for (auto const* child : children) {
                auto const* argument = dynamic_cast<gqe::column_reference_expression const*>(child);
                GQE_EXPECTS(argument != nullptr,
                            "Input of `cudf::strings::concatenate` must be a column reference but "
                            "is " +
                              child->to_string(),
                            std::logic_error);
                arguments.push_back(table.column(argument->column_idx()));
              }
              // Without a NULL replacement, a row with any NULL argument is NULL (SQL `||`).
              utility::evidence_expr_dispatch("concatenate");
              append_result(
                cudf::strings::concatenate(cudf::table_view{arguments},
                                           cudf::string_scalar("", true, _stream, _temporary_mr),
                                           cudf::string_scalar("", false, _stream, _temporary_mr),
                                           cudf::strings::separator_on_nulls::YES,
                                           _stream,
                                           output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::octet_length: {
              utility::evidence_expr_dispatch("count_bytes");
              // cuDF counts in INT32; the expression is INT64 (BIGINT, DuckDB).
              auto const count = cudf::strings::count_bytes(
                cudf::strings_column_view{table.column(col_ref->column_idx())},
                _stream,
                _temporary_mr);
              // A mandatory dispatch, declared in the plan (Codex F4'b r2 #1).
              utility::evidence_expr_dispatch("cast");
              append_result(cudf::cast(
                count->view(), cudf::data_type(cudf::type_id::INT64), _stream, output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::regexp_replace: {
              auto const* regexp_expr =
                dynamic_cast<gqe::regexp_replace_expression const*>(scalar_func);
              append_result(regexp_replace(table.column(col_ref->column_idx()),
                                           *regexp_expr,
                                           _stream,
                                           _temporary_mr,
                                           output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::st_geomfromwkb:
            case gqe::scalar_function_expression::function_kind::st_x:
            case gqe::scalar_function_expression::function_kind::st_y:
            case gqe::scalar_function_expression::function_kind::st_distance:
            case gqe::scalar_function_expression::function_kind::st_dwithin: {
              using kind = gqe::scalar_function_expression::function_kind;
              if (scalar_func->fn_kind() == kind::st_geomfromwkb) {
                // S2: a projected geometry may also be a POLYGON or MULTIPOLYGON.
                utility::evidence_expr_dispatch(spatial_point_dispatch(kind::st_geomfromwkb));
                append_result(spatial::spatial_geometry_check(
                  table.column(col_ref->column_idx()), _stream, output_mr));
                break;
              }
              auto const* spatial_expr =
                dynamic_cast<gqe::spatial_point_expression const*>(scalar_func);
              GQE_EXPECTS(spatial_expr != nullptr,
                          "A spatial function must be a `spatial_point_expression`",
                          std::logic_error);
              auto const fn_kind  = scalar_func->fn_kind();
              auto const function = fn_kind == kind::st_geomfromwkb ? spatial::point_function::check
                                    : fn_kind == kind::st_x         ? spatial::point_function::x
                                    : fn_kind == kind::st_y         ? spatial::point_function::y
                                    : fn_kind == kind::st_distance
                                      ? spatial::point_function::distance
                                      : spatial::point_function::dwithin;
              double const cx = spatial_expr->constant_x();
              double const cy = spatial_expr->constant_y();
              // DuckDB's POINT EMPTY: both coordinates NaN.
              spatial::point const constant{cx, cy, cx != cx && cy != cy};
              utility::evidence_expr_dispatch(spatial_point_dispatch(fn_kind));
              append_result(spatial::spatial_point_function(table.column(col_ref->column_idx()),
                                                            function,
                                                            constant,
                                                            spatial_expr->limit(),
                                                            _stream,
                                                            output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::st_within:
            case gqe::scalar_function_expression::function_kind::st_intersects: {
              auto const* polygon_ref =
                dynamic_cast<gqe::column_reference_expression const*>(children[1]);
              GQE_EXPECTS(polygon_ref != nullptr,
                          "The polygonal geometry of " + scalar_func->to_string() +
                            " must be a column reference but is " + children[1]->to_string(),
                          std::logic_error);
              utility::evidence_expr_dispatch(spatial_point_dispatch(scalar_func->fn_kind()));
              append_result(spatial::spatial_point_polygon_predicate(
                table.column(col_ref->column_idx()),
                table.column(polygon_ref->column_idx()),
                scalar_func->fn_kind() == gqe::scalar_function_expression::function_kind::st_within
                  ? spatial::polygon_predicate::within
                  : spatial::polygon_predicate::intersects,
                _stream,
                output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::st_polygon_dwithin: {
              auto const* polygon_expr =
                dynamic_cast<gqe::spatial_polygon_dwithin_expression const*>(scalar_func);
              GQE_EXPECTS(polygon_expr != nullptr,
                          "st_polygon_dwithin must be a `spatial_polygon_dwithin_expression`",
                          std::logic_error);
              utility::evidence_expr_dispatch(spatial_point_dispatch(scalar_func->fn_kind()));
              append_result(spatial::point_polygon_dwithin(
                table.column(col_ref->column_idx()),
                spatial::constant_polygon{
                  polygon_expr->ring_ends(), polygon_expr->x(), polygon_expr->y()},
                polygon_expr->limit(),
                _stream,
                output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::ts_diff:
            case gqe::scalar_function_expression::function_kind::interval_avg:
            case gqe::scalar_function_expression::function_kind::interval_micros: {
              using kind = gqe::scalar_function_expression::function_kind;
              auto const* interval_expr =
                dynamic_cast<gqe::interval_function_expression const*>(scalar_func);
              GQE_EXPECTS(interval_expr != nullptr,
                          "An interval function must be an `interval_function_expression`",
                          std::logic_error);
              std::vector<cudf::column_view> inputs;
              for (auto const* child : children) {
                auto const* argument = dynamic_cast<gqe::column_reference_expression const*>(child);
                GQE_EXPECTS(argument != nullptr,
                            "The arguments of " + scalar_func->to_string() +
                              " must be column references but one is " + child->to_string(),
                            std::logic_error);
                inputs.push_back(table.column(argument->column_idx()));
              }
              utility::evidence_expr_dispatch(interval_dispatch(scalar_func->fn_kind()));
              switch (scalar_func->fn_kind()) {
                case kind::ts_diff:
                  append_result(temporal::timestamp_difference(
                    inputs[0],
                    inputs[1],
                    static_cast<temporal::difference_part>(interval_expr->part()),
                    _stream,
                    output_mr));
                  break;
                case kind::interval_avg:
                  append_result(temporal::interval_average(
                    inputs[0], inputs[1], inputs[2], inputs[3], _stream, output_mr));
                  break;
                default:
                  append_result(temporal::interval_micros(inputs[0], _stream, output_mr));
                  break;
              }
              break;
            }
            case gqe::scalar_function_expression::function_kind::date_diff_days: {
              // F43e (MLFE uc06): DuckDB's DATE - DATE.
              auto const* other = dynamic_cast<gqe::column_reference_expression const*>(
                children.size() == 2 ? children[1] : nullptr);
              GQE_EXPECTS(other != nullptr,
                          "The arguments of " + scalar_func->to_string() +
                            " must be column references",
                          std::logic_error);
              append_result(date_diff_days(table.column(col_ref->column_idx()),
                                           table.column(other->column_idx()),
                                           _stream,
                                           output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::character_length: {
              utility::evidence_expr_dispatch("count_characters");
              // cuDF counts in INT32; the expression is INT64 (BIGINT, DuckDB).
              auto const count = cudf::strings::count_characters(
                cudf::strings_column_view{table.column(col_ref->column_idx())},
                _stream,
                _temporary_mr);
              // A mandatory dispatch, declared in the plan (Codex F4'b r2 #1).
              utility::evidence_expr_dispatch("cast");
              append_result(cudf::cast(
                count->view(), cudf::data_type(cudf::type_id::INT64), _stream, output_mr));
              break;
            }
            case gqe::scalar_function_expression::function_kind::lower:
              // F43d (MLFE uc03): DuckDB's lower of ASCII text; fails on any other.
              append_result(lower_ascii(
                table.column(col_ref->column_idx()), _stream, output_mr, _temporary_mr));
              break;
            default:
              throw std::logic_error("Unable to evaluate `scalar_function_expression` " +
                                     expression->to_string());
          }
          break;
        }
        default:
          throw std::logic_error("Cannot evaluate expression in the fallback path: " +
                                 expression->to_string());
      }
    }
  }

  // cuDF's AST module might evaluate expression to a different type than GQE expression's data
  // type. For example, the AST module might evaluate an expression to int32_t, while GQE promotes
  // the result to int64_t. In such case, we cast the result to GQE expression's data type.
  auto const root_search = this->_evaluation_contexts.find(_root_expression);
  if (root_search == this->_evaluation_contexts.end()) {
    throw std::logic_error("Unable to find evaluation context for root expression " +
                           _root_expression->to_string());
  }
  auto const expected_type = root_search->second.data_type();
  if (intermediate_results.back()->type() != expected_type) {
    utility::evidence_expr_dispatch("cast");
    check_timestamp_cast_range(
      intermediate_results.back()->view(), expected_type, _stream, _temporary_mr);
    append_result(
      cudf::cast(intermediate_results.back()->view(), expected_type, _stream, _result_mr));
  }

  return std::make_pair(intermediate_results.back()->view(),
                        std::move(intermediate_results.back()));
}

void expression_evaluator::emit_evidence_plan(cudf::table_view const& table,
                                              bool use_like_shift_and) const noexcept
{
  if (!_evidence_ordinal.has_value()) { return; }
  try {
    // Replays the dispatch decisions of `evaluate` from the expression tree and input types,
    // without dispatching. The input column types are known; intermediate result types are not
    // (cuDF's AST output type is only known after `compute_column`), so a cast of an intermediate
    // result is `cast_any` (`cast` or `cast_copy`), or `cast_to_string_any` (`cast_to_string` or
    // `cast_copy`) for a STRING target (F14), and the trailing type cast is `cast?`.
    std::vector<char const*> plan;
    plan.reserve(_tasks.size() + 1);
    bool has_columns = table.num_columns() > 0;
    for (auto const* context : _tasks) {
      bool const has_input_geometry = has_columns || table.num_rows() == _input.row_count();
      bool const can_use_cudf_ast   = context->cudf_ast_expression.has_value() &&
                                    cudf::is_fixed_width(context->data_type()) &&
                                    has_input_geometry;
      has_columns = true;
      if (can_use_cudf_ast) {
        plan.push_back(_use_ast_jit ? "compute_column_jit" : "compute_column");
        continue;
      }
      if (context->in_list_options != nullptr) {
        // P-STRING: an IN list's membership test, then its NULL option.
        plan.push_back("contains");
        if (context->in_list_has_null) { plan.push_back("binary_operation"); }
        continue;
      }
      auto const expression = context->gqe_expression.get();
      auto const children   = expression->children();
      switch (expression->type()) {
        case gqe::expression::expression_type::literal: plan.push_back("fill"); break;
        case gqe::expression::expression_type::binary_op: plan.push_back("binary_operation"); break;
        case gqe::expression::expression_type::unary_op: {
          // F19a: `ln` and the STDDEV square root check their domain first (`check_unary_domain`).
          auto const* unary = dynamic_cast<gqe::unary_op_expression const*>(expression);
          if (unary != nullptr && is_domain_checked_unary(unary->unary_operator())) {
            plan.push_back("compute_column");
            plan.push_back("reduce");
          }
          plan.push_back("unary_operation");
          break;
        }
        case gqe::expression::expression_type::if_then_else: plan.push_back("copy_if_else"); break;
        case gqe::expression::expression_type::cast: {
          auto const* child_ref =
            dynamic_cast<gqe::column_reference_expression const*>(children[0]);
          auto const out_type = dynamic_cast<gqe::cast_expression*>(expression)->out_type();
          // F21a: a string (a column or an intermediate result, never an AST result) has its type
          // in the child context.
          if (context->child_contexts.size() == 1 &&
              is_string_to_bigint_cast(context->child_contexts[0]->data_type(), out_type)) {
            // strings_to_bigint: its range check, then the conversion.
            for (auto const* kind : {"is_integer",
                                     "strip",
                                     "strip",
                                     "count_bytes",
                                     "starts_with",
                                     "binary_operation",
                                     "binary_operation",
                                     "compute_column",
                                     "reduce",
                                     "to_integers"}) {
              plan.push_back(kind);
            }
          } else if (child_ref == nullptr || child_ref->column_idx() < 0 ||
                     static_cast<std::size_t>(child_ref->column_idx()) >= _column_types.size()) {
            plan.push_back(out_type.id() == cudf::type_id::STRING ? "cast_to_string_any"
                                                                  : "cast_any");
          } else {
            auto const in_type = _column_types[static_cast<std::size_t>(child_ref->column_idx())];
            if (out_type.id() == cudf::type_id::STRING &&
                is_signed_integer_for_string_cast(in_type)) {
              plan.push_back("cast_to_string");
            } else {
              plan.push_back(in_type == out_type ? "cast_copy" : "cast");
            }
          }
          break;
        }
        case gqe::expression::expression_type::scalar_function: {
          auto const scalar_func = dynamic_cast<gqe::scalar_function_expression*>(expression);
          switch (scalar_func->fn_kind()) {
            case gqe::scalar_function_expression::function_kind::like: {
              // F40 r3 (Codex review-f40-r2): the implementation that runs. The shift-and path
              // has no cuDF fallback; a pattern beyond its kernel fails at the dispatch.
              plan.push_back(use_like_shift_and ? "like_shift_and" : "like");
              break;
            }
            case gqe::scalar_function_expression::function_kind::substr:
              plan.push_back("slice_strings");
              break;
            case gqe::scalar_function_expression::function_kind::datepart: {
              // F38b r2: the dispatches of datepart_like_duckdb.
              using component_t = cudf::datetime::datetime_component;
              auto const* datepart = dynamic_cast<gqe::datepart_expression const*>(scalar_func);
              auto const component = datepart->component();
              bool const date      = context->child_contexts.size() == 1 &&
                                context->child_contexts[0]->data_type().id() ==
                                  cudf::type_id::TIMESTAMP_DAYS;
              if (!date) {
                // F43d: WEEK of another input fails before any dispatch.
                if (datepart->iso_week()) { break; }
                plan.push_back("extract_datetime_component");
                plan.push_back(datepart->sunday_zero() ? "binary_operation" : "cast");
                break;
              }
              plan.push_back("compute_column");
              if (component == component_t::WEEKDAY) {
                plan.push_back("compute_column");
              } else {
                if (component == component_t::YEAR || component == component_t::MONTH ||
                    component == component_t::DAY) {
                  plan.push_back("compute_column");
                  plan.push_back("reduce");
                }
                if (datepart->iso_week()) {
                  // F43d: the finite days, the week's Thursday, its INT32 days, its day of the
                  // year, the week.
                  plan.push_back("copy_if_else");
                  plan.push_back("compute_column");
                  plan.push_back("cast");
                  plan.push_back("day_of_year");
                  plan.push_back("compute_column");
                } else {
                  plan.push_back("extract_datetime_component");
                  plan.push_back("cast");
                }
              }
              plan.push_back("copy_if_else");
              break;
            }
            case gqe::scalar_function_expression::function_kind::round:
              plan.insert(plan.end(), round_dispatches.begin(), round_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::str_concat:
              plan.push_back("concatenate");
              break;
            case gqe::scalar_function_expression::function_kind::decimal_scale:
              plan.insert(
                plan.end(), decimal_scale_dispatches.begin(), decimal_scale_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::decimal_unscale:
              plan.insert(
                plan.end(), decimal_unscale_dispatches.begin(), decimal_unscale_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::decimal_checked_sum:
              plan.insert(plan.end(),
                          decimal_checked_sum_dispatches.begin(),
                          decimal_checked_sum_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::decimal_avg:
              plan.insert(plan.end(), decimal_avg_dispatches.begin(), decimal_avg_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::decimal_range:
              plan.insert(
                plan.end(), decimal_range_dispatches.begin(), decimal_range_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::margin_check:
              plan.insert(
                plan.end(), margin_check_dispatches.begin(), margin_check_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::tie_check:
              plan.insert(plan.end(), tie_check_dispatches.begin(), tie_check_dispatches.end());
              break;
            case gqe::scalar_function_expression::function_kind::date_add_days: {
              // F33 r1: none for an all-NULL input column (`date_add_days` dispatches nothing
              // there); both optional for an intermediate result, whose NULLs are unknown here.
              auto const* input_ref =
                dynamic_cast<gqe::column_reference_expression const*>(children[0]);
              if (input_ref == nullptr || input_ref->column_idx() < 0 ||
                  input_ref->column_idx() >= table.num_columns()) {
                plan.push_back("minmax?");
                plan.push_back("binary_operation?");
              } else if (auto const input = table.column(input_ref->column_idx());
                         input.null_count() != input.size()) {
                plan.insert(
                  plan.end(), date_add_days_dispatches.begin(), date_add_days_dispatches.end());
              }
              break;
            }
            // The INT32 count is always cast to INT64 (BIGINT): a mandatory `cast`.
            case gqe::scalar_function_expression::function_kind::octet_length:
              plan.push_back("count_bytes");
              plan.push_back("cast");
              break;
            case gqe::scalar_function_expression::function_kind::character_length:
              plan.push_back("count_characters");
              plan.push_back("cast");
              break;
            // F43d: lower_ascii's dispatches.
            case gqe::scalar_function_expression::function_kind::lower:
              plan.insert(plan.end(),
                          {"count_bytes", "count_characters", "binary_operation", "reduce",
                           "to_lower"});
              break;
            case gqe::scalar_function_expression::function_kind::regexp_replace: {
              auto const* regexp_expr =
                dynamic_cast<gqe::regexp_replace_expression const*>(scalar_func);
              if (regexp_expr != nullptr && regexp_expr->whole_match_backreference()) {
                // P-STRING: the extract, then the unmatched inputs unless every row matched.
                plan.push_back("extract_single");
                plan.push_back("replace_nulls?");
              } else {
                plan.push_back(regexp_expr != nullptr && regexp_expr->uses_backreference()
                                 ? "replace_with_backrefs"
                                 : "replace_re");
              }
              break;
            }
            case gqe::scalar_function_expression::function_kind::st_geomfromwkb:
            case gqe::scalar_function_expression::function_kind::st_x:
            case gqe::scalar_function_expression::function_kind::st_y:
            case gqe::scalar_function_expression::function_kind::st_distance:
            case gqe::scalar_function_expression::function_kind::st_dwithin:
            case gqe::scalar_function_expression::function_kind::st_within:
            case gqe::scalar_function_expression::function_kind::st_intersects:
            case gqe::scalar_function_expression::function_kind::st_polygon_dwithin:
              plan.push_back(spatial_point_dispatch(scalar_func->fn_kind()));
              break;
            case gqe::scalar_function_expression::function_kind::ts_diff:
            case gqe::scalar_function_expression::function_kind::interval_avg:
            case gqe::scalar_function_expression::function_kind::interval_micros:
              plan.push_back(interval_dispatch(scalar_func->fn_kind()));
              break;
            // F43e: date_diff_days's one AST dispatch.
            case gqe::scalar_function_expression::function_kind::date_diff_days:
              plan.push_back("compute_column");
              break;
            default: plan.push_back("unsupported"); break;
          }
          break;
        }
        default: plan.push_back("unsupported"); break;
      }
    }
    plan.push_back("cast?");
    utility::evidence_expr_plan(*_evidence_ordinal, plan);
  } catch (...) {
    utility::evidence_record_loss();
  }
}

std::unique_ptr<cudf::column> expression_evaluator::try_evaluate_masked_filter(
  cudf::column_view selection) const
{
  return try_evaluate_masked(selection, masked_evaluation_mode::filter);
}

std::unique_ptr<cudf::column> expression_evaluator::try_evaluate_masked_projection(
  cudf::column_view selection) const
{
  return try_evaluate_masked(selection, masked_evaluation_mode::projection);
}

std::unique_ptr<cudf::column> expression_evaluator::try_evaluate_masked(
  cudf::column_view selection, masked_evaluation_mode mode) const
{
  if (_use_ast_jit || _tasks.size() != 1 || !_root_context->cudf_ast_expression ||
      _root_expression->type() == expression::expression_type::column_reference ||
      (mode == masked_evaluation_mode::filter &&
       _root_context->data_type().id() != cudf::type_id::BOOL8) ||
      !cudf::is_fixed_width(_root_context->data_type()) || _table.num_columns() == 0) {
    // Opt-in evidence: the masked path declines, so the caller falls back to `evaluate`. A short
    // range encloses the declined attempt and shares its ordinal with the fallback.
    if (utility::evidence_enabled()) {
      utility::evidence_range declined;
      auto const* evidence_mode =
        mode == masked_evaluation_mode::filter ? "masked_filter" : "masked_projection";
      open_expression_evidence(
        declined, _evidence_ordinal, _root_expression->type(), evidence_mode, "declined");
    }
    return nullptr;
  }
  // Opt-in evidence: the masked kernel and, for projections, its null count are preceded by
  // `expr_dispatch` marks in `masked_ast`. A declined or empty evaluation has none.
  utility::evidence_range evidence;
  std::optional<utility::evidence_expr_dispatch_scope> evidence_dispatches;
  char const* evidence_mode = nullptr;
  if (utility::evidence_enabled()) {
    evidence_mode = mode == masked_evaluation_mode::filter ? "masked_filter" : "masked_projection";
    open_expression_evidence(
      evidence, _evidence_ordinal, _root_expression->type(), evidence_mode, nullptr);
    if (_evidence_ordinal.has_value()) {
      // The masked kernel, then for projections its null count (`masked_ast.cu`). A decline or an
      // empty table is explained by an `expr_outcome` instead.
      std::array<char const*, 2> const plan{"masked_ast", "null_count"};
      std::size_t const plan_size = mode == masked_evaluation_mode::filter ? 1 : 2;
      utility::evidence_expr_plan(*_evidence_ordinal,
                                  std::span<char const* const>{plan.data(), plan_size});
      evidence_dispatches.emplace(*_evidence_ordinal);
    }
  }
  std::unique_ptr<cudf::column> result;
  if (mode == masked_evaluation_mode::filter) {
    result = detail::masked_filter_ast(_table,
                                       **_root_context->cudf_ast_expression,
                                       selection,
                                       _root_context->data_type(),
                                       _stream,
                                       _result_mr);
  } else {
    result = detail::masked_projection_ast(_table,
                                           **_root_context->cudf_ast_expression,
                                           selection,
                                           _root_context->data_type(),
                                           _stream,
                                           _result_mr);
  }
  // Opt-in evidence, inside the open range: a null result declines before any launch, and an
  // empty table returns the allocated output without a launch.
  if (evidence_mode != nullptr) {
    if (result == nullptr) {
      mark_expression_outcome_in_range(
        _evidence_ordinal, _root_expression->type(), evidence_mode, "declined");
    } else if (_table.num_rows() == 0) {
      mark_expression_outcome_in_range(
        _evidence_ordinal, _root_expression->type(), evidence_mode, "empty");
    }
  }
  return result;
}

bool expression_evaluator::can_try_evaluate_indirect() const noexcept
{
  return !_use_ast_jit && _tasks.size() == 1 && _root_context != nullptr &&
         _root_context->cudf_ast_expression.has_value() &&
         _root_expression->type() != expression::expression_type::column_reference &&
         cudf::is_fixed_width(_root_context->data_type()) && _table.num_columns() > 0;
}

namespace {

/**
 * @brief Whether the OR tree rooted at `expression` has the host shape that `try_in_list` turns
 * into a set-membership task: at least `in_list_min_options` EQUAL leaves, each comparing one
 * literal with one value that is the same in every leaf. Mirrors the host part of `try_in_list`.
 */
[[nodiscard]] bool has_in_list_shape(binary_op_expression const& expression)
{
  std::size_t leaves = 0;
  gqe::expression const* value = nullptr;
  std::vector<gqe::expression const*> pending{&expression};
  while (!pending.empty()) {
    auto const* node = dynamic_cast<binary_op_expression const*>(pending.back());
    pending.pop_back();
    if (node == nullptr) { return false; }
    auto const children = node->children();
    if (children.size() != 2 || children[0] == nullptr || children[1] == nullptr) { return false; }
    if (node->binary_operator() == cudf::binary_operator::NULL_LOGICAL_OR) {
      pending.push_back(children[1]);
      pending.push_back(children[0]);
      continue;
    }
    if (node->binary_operator() != cudf::binary_operator::EQUAL) { return false; }
    auto const* lhs        = children[0];
    auto const* rhs        = children[1];
    bool const lhs_literal = lhs->type() == gqe::expression::expression_type::literal;
    bool const rhs_literal = rhs->type() == gqe::expression::expression_type::literal;
    if (lhs_literal == rhs_literal) { return false; }
    auto const* operand = lhs_literal ? rhs : lhs;
    if (value == nullptr) {
      value = operand;
    } else if (!same_row_value(*value, *operand)) {
      return false;
    }
    ++leaves;
  }
  return leaves >= in_list_min_options;
}

}  // namespace

bool expression_evaluator::may_evaluate_as_one_ast(gqe::expression const& expression)
{
  using type = gqe::expression::expression_type;
  if (expression.type() == type::column_reference) { return false; }
  std::vector<gqe::expression const*> pending{&expression};
  while (!pending.empty()) {
    auto const* node = pending.back();
    pending.pop_back();
    switch (node->type()) {
      case type::column_reference:
      case type::literal: continue;
      case type::is_null:
      case type::cast: break;
      case type::unary_op: {
        auto const* unary = dynamic_cast<unary_op_expression const*>(node);
        if (unary == nullptr || is_domain_checked_unary(unary->unary_operator())) { return false; }
        break;
      }
      case type::binary_op: {
        auto const* binary = dynamic_cast<binary_op_expression const*>(node);
        if (binary == nullptr) { return false; }
        if (binary->binary_operator() == cudf::binary_operator::NULL_LOGICAL_OR &&
            has_in_list_shape(*binary)) {
          return false;
        }
        break;
      }
      default: return false;
    }
    for (auto const* child : node->children()) {
      if (child == nullptr) { return false; }
      pending.push_back(child);
    }
  }
  return true;
}

std::unique_ptr<cudf::column> expression_evaluator::try_evaluate_indirect(
  cudf::table_view source, cudf::column_view positions) const
{
  if (source.num_columns() != _table.num_columns() || !cudf::have_same_types(source, _table)) {
    throw std::invalid_argument(
      "expression_evaluator::try_evaluate_indirect: source must match the input column types");
  }
  if (!can_try_evaluate_indirect()) {
    // Opt-in evidence: as a declined masked attempt, a short range shares its ordinal with the
    // caller's fallback.
    if (utility::evidence_enabled()) {
      utility::evidence_range declined;
      open_expression_evidence(
        declined, _evidence_ordinal, _root_expression->type(), "indirect_projection", "declined");
    }
    return nullptr;
  }
  // Opt-in evidence: one `indirect_ast` dispatch (`masked_ast.cu`) for the kernel and its null
  // count. A decline is explained by an `expr_outcome` instead.
  utility::evidence_range evidence;
  std::optional<utility::evidence_expr_dispatch_scope> evidence_dispatches;
  if (utility::evidence_enabled()) {
    open_expression_evidence(
      evidence, _evidence_ordinal, _root_expression->type(), "indirect_projection", nullptr);
    if (_evidence_ordinal.has_value()) {
      std::array<char const*, 1> const plan{"indirect_ast"};
      utility::evidence_expr_plan(*_evidence_ordinal, std::span<char const* const>{plan});
      evidence_dispatches.emplace(*_evidence_ordinal);
    }
  }
  auto result = detail::try_compute_ast_column_indirect(source,
                                                        positions,
                                                        **_root_context->cudf_ast_expression,
                                                        _root_context->data_type(),
                                                        _stream,
                                                        _result_mr);
  if (result == nullptr) {
    mark_expression_outcome_in_range(
      _evidence_ordinal, _root_expression->type(), "indirect_projection", "declined");
  }
  return result;
}

void expression_evaluator::visit(column_reference_expression const* expression)
{
  auto const column_id = _input.physical_column_index(expression->column_idx());
  auto [context, is_new] =
    this->emplace_context(expression, std::make_unique<column_reference_expression>(column_id));
  if (is_new) {
    context.cudf_ast_expression = std::make_unique<cudf::ast::column_reference>(column_id);
    context.column_idx          = column_id;
    context.result_data_type    = this->_column_types[column_id];
  }
}

void expression_evaluator::visit(literal_expression<int8_t> const* expression)
{
  this->create_literal_context(expression);
}

// F37b (tgt085, Prod-DS query_62): a BOOL8 scalar, filled for a projected `__always_true`.
void expression_evaluator::visit(literal_expression<bool> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<int32_t> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<int64_t> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<float> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<double> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<numeric::decimal32> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<numeric::decimal64> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<numeric::decimal128> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<std::string> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(literal_expression<cudf::timestamp_D> const* expression)
{
  this->create_literal_context(expression);
}

void expression_evaluator::visit(unary_op_expression const* expression)
{
  // Emplace context in the context map
  auto [context, is_new] = this->emplace_context(expression, expression->clone());

  if (is_new) {
    auto const child = expression->_children[0];
    // compute AST for the child expression
    child->accept(*this);

    // Store a reference to the child context in the parent context
    auto& child_context = this->find_context(child.get());
    context.child_contexts.emplace_back(&child_context);

    bool const child_is_column = child_context.column_idx.has_value();
    bool const child_has_ast   = child_context.cudf_ast_expression.has_value();
    // `not_expression` is BOOL8. `abs_expression` has the type of its input: take it from the
    // child's context, because `_column_types` holds only the bound (materialized) columns, while
    // the expression's own column references are logical indices.
    bool const is_abs = expression->unary_operator() == cudf::unary_operator::ABS;
    context.result_data_type =
      is_abs ? child_context.data_type() : expression->data_type(this->_column_types);
    // cuDF's AST `ABS` does not check overflow, so `abs` of a signed integer or fixed-point input
    // runs as `cudf::unary_operation` after `check_abs_range`.
    bool const is_checked_abs = is_abs && abs_can_overflow(context.result_data_type);
    // F19a: `ln` and the STDDEV square root run as `cudf::unary_operation` after a device domain
    // check (`check_unary_domain`), never in an AST.
    bool const is_domain_checked = is_domain_checked_unary(expression->unary_operator());
    // Gate on the child actually having an AST-usable representation: subqueries,
    // scalar functions, etc. populate only cudf_scalar / require a materialized
    // column.
    bool const can_use_cudf_ast = !is_checked_abs && !is_domain_checked &&
                                  cudf::is_fixed_width(context.result_data_type) &&
                                  (child_is_column || child_has_ast);

    if (can_use_cudf_ast) {
      auto const op = cudf_to_ast_operator(expression->unary_operator());

      if (child_is_column) {
        auto const child_column_idx = child_context.column_idx.value();
        context.gqe_expression->_children[0] =
          std::make_shared<column_reference_expression>(child_column_idx);
        auto new_child = std::make_unique<cudf::ast::column_reference>(child_column_idx);
        context.cudf_ast_expression = std::make_unique<cudf::ast::operation>(op, *new_child);
        context.cudf_ast_dependencies.emplace_back(std::move(new_child));
      } else {
        context.gqe_expression->_children[0] = child_context.gqe_expression;
        context.cudf_ast_expression =
          std::make_unique<cudf::ast::operation>(op, *child_context.cudf_ast_expression.value());
      }
    } else {
      auto const child_column_idx = this->dispatch_task(child_context);
      context.gqe_expression->_children[0] =
        std::make_shared<column_reference_expression>(child_column_idx);
      this->dispatch_task(context);
    }
  }
}

void expression_evaluator::visit(is_null_expression const* expression)
{
  // Emplace context in the context map
  auto [context, is_new] = this->emplace_context(expression, expression->clone());

  if (is_new) {
    auto const child = expression->_children[0];
    // compute AST for the child expression
    child->accept(*this);

    // Store a reference to the child context in the parent context
    auto& child_context = this->find_context(child.get());
    context.child_contexts.emplace_back(&child_context);

    bool const child_is_column = child_context.column_idx.has_value();
    bool const child_has_ast   = child_context.cudf_ast_expression.has_value();
    auto const op              = cudf::ast::ast_operator::IS_NULL;
    context.result_data_type   = cudf::data_type(cudf::type_id::BOOL8);

    // IS NULL expression always returns a BOOL8, which is fixed width so we can use cudf ast
    // same logic as in visit(unary_op_expression const*)
    if (child_is_column) {
      auto const child_column_idx = child_context.column_idx.value();
      context.gqe_expression->_children[0] =
        std::make_shared<column_reference_expression>(child_column_idx);
      auto new_child              = std::make_unique<cudf::ast::column_reference>(child_column_idx);
      context.cudf_ast_expression = std::make_unique<cudf::ast::operation>(op, *new_child);
      context.cudf_ast_dependencies.emplace_back(std::move(new_child));
    } else if (child_has_ast) {
      context.gqe_expression->_children[0] = child_context.gqe_expression;
      context.cudf_ast_expression =
        std::make_unique<cudf::ast::operation>(op, *child_context.cudf_ast_expression.value());
    } else {
      // Child produced only a cudf_scalar (e.g. a scalar_function result). Materialize it
      // as a column and take the column-ref branch so IS NULL still evaluates via the AST
      // path.
      auto const child_column_idx = this->dispatch_task(child_context);
      context.gqe_expression->_children[0] =
        std::make_shared<column_reference_expression>(child_column_idx);
      auto new_child              = std::make_unique<cudf::ast::column_reference>(child_column_idx);
      context.cudf_ast_expression = std::make_unique<cudf::ast::operation>(op, *new_child);
      context.cudf_ast_dependencies.emplace_back(std::move(new_child));
    }
  }
}

bool expression_evaluator::try_in_list(binary_op_expression const* expression,
                                       evaluation_context& context)
{
  // The leaves of the OR tree, iteratively: gqe::substrait_parser nests one OR per option.
  std::vector<binary_op_expression const*> leaves;
  std::vector<gqe::expression const*> pending{expression};
  while (!pending.empty()) {
    auto const* node = dynamic_cast<binary_op_expression const*>(pending.back());
    pending.pop_back();
    if (node == nullptr) { return false; }
    if (node->binary_operator() == cudf::binary_operator::NULL_LOGICAL_OR) {
      pending.push_back(node->_children[1].get());
      pending.push_back(node->_children[0].get());
    } else if (node->binary_operator() == cudf::binary_operator::EQUAL) {
      leaves.push_back(node);
    } else {
      return false;
    }
  }
  if (leaves.size() < in_list_min_options) { return false; }
  // Each leaf compares one value, exactly the same in every leaf (`same_row_value`), with a
  // literal.
  std::shared_ptr<gqe::expression> value;
  std::vector<gqe::expression const*> options;
  options.reserve(leaves.size());
  for (auto const* leaf : leaves) {
    auto const& lhs        = leaf->_children[0];
    auto const& rhs        = leaf->_children[1];
    bool const lhs_literal = lhs->type() == gqe::expression::expression_type::literal;
    bool const rhs_literal = rhs->type() == gqe::expression::expression_type::literal;
    if (lhs_literal == rhs_literal) { return false; }
    auto const& operand = lhs_literal ? rhs : lhs;
    if (value == nullptr) {
      value = operand;
    } else if (!same_row_value(*value, *operand)) {
      return false;
    }
    options.push_back(lhs_literal ? lhs.get() : rhs.get());
  }
  // The value once; the normal path would visit this same node first, so a refusal below leaves
  // nothing it would not have done.
  value->accept(*this);
  auto& value_context = this->find_context(value.get());
  auto const type     = value_context.data_type();
  if (!is_in_list_value_type(type) || value_context.cudf_scalar.has_value()) { return false; }
  for (auto const* option : options) {
    if (option->data_type({}) != type) { return false; }
  }
  bool has_null = false;
  auto values   = make_in_list_options(options, type, has_null, _stream, _temporary_mr);
  // At least one non-NULL option (`cudf::contains` gets a non-empty haystack).
  if (values == nullptr || values->size() == 0) { return false; }
  context.child_contexts.push_back(&value_context);
  context.result_data_type = cudf::data_type(cudf::type_id::BOOL8);
  context.in_list_options  = std::move(values);
  context.in_list_has_null = has_null;
  this->dispatch_task(value_context);
  this->dispatch_task(context);
  return true;
}

void expression_evaluator::visit(binary_op_expression const* expression)
{
  auto [context, is_new] = this->emplace_context(expression, expression->clone());

  if (is_new) {
    // P-STRING: a long IN list evaluates its value once and tests set membership.
    if (expression->binary_operator() == cudf::binary_operator::NULL_LOGICAL_OR &&
        this->try_in_list(expression, context)) {
      return;
    }
    auto const lhs = expression->_children[0];
    auto const rhs = expression->_children[1];
    // compute AST for the child expressions
    lhs->accept(*this);
    rhs->accept(*this);

    auto& lhs_context = this->find_context(lhs.get());
    auto& rhs_context = this->find_context(rhs.get());

    context.child_contexts.emplace_back(&lhs_context);
    context.child_contexts.emplace_back(&rhs_context);

    auto const lhs_dt   = lhs_context.data_type();
    auto const rhs_dt   = rhs_context.data_type();
    auto const op       = expression->binary_operator();
    bool const is_arith = op == cudf::binary_operator::ADD || op == cudf::binary_operator::SUB ||
                          op == cudf::binary_operator::MUL || op == cudf::binary_operator::DIV;
    auto const result_dt     = is_arith ? gqe::arithmetic_output_type(op, lhs_dt, rhs_dt)
                                        : expression->data_type(this->_column_types);
    context.result_data_type = result_dt;
    // Force the fallback path for fixed-point DIV. cuDF AST decimal division applies the
    // natural rule `result_scale = lhs_scale - rhs_scale` (e.g. decimal64:-4 / decimal64:-4
    // → decimal64:0), which is integer-division semantics on the underlying rep and yields
    // 0 for ratios with magnitude < 1. The Spark-style wider output scale that GQE plans
    // expect (e.g. decimal128:-20) is only produced by `binary_op_data_conditioner`, which
    // pre-widens the dividend so that cuDF's division leaves the result at the wider scale.
    bool const fixed_point_width_compatible =
      cudf::is_fixed_point(lhs_dt) && cudf::is_fixed_point(rhs_dt) && lhs_dt.id() == rhs_dt.id();
    bool const needs_fixed_point_conditioning =
      cudf::is_fixed_point(result_dt) &&
      (op == cudf::binary_operator::DIV || !cudf::is_fixed_point(lhs_dt) ||
       !cudf::is_fixed_point(rhs_dt) || result_dt.id() != lhs_dt.id() ||
       result_dt.id() != rhs_dt.id());
    bool const exact_type_match = lhs_dt == rhs_dt;
    bool const decimal128_interpreted_ast_unsupported =
      !_use_ast_jit && decimal128_interpreted_ast_arithmetic_unsupported(op, result_dt);
    auto const is_fixed_point_ast_intermediate = [](gqe::expression const& child,
                                                    evaluation_context const& child_context) {
      return child.type() == gqe::expression::expression_type::binary_op &&
             !child_context.column_idx.has_value() &&
             child_context.cudf_ast_expression.has_value() &&
             cudf::is_fixed_point(child_context.data_type());
    };
    bool const fixed_point_intermediate_scale_unsupported =
      !_use_ast_jit && consumes_fixed_point_scale(op) &&
      (is_fixed_point_ast_intermediate(*lhs, lhs_context) ||
       is_fixed_point_ast_intermediate(*rhs, rhs_context));
    bool const can_use_cudf_ast =
      cudf::is_fixed_width(result_dt) && (exact_type_match || fixed_point_width_compatible) &&
      !needs_fixed_point_conditioning && !decimal128_interpreted_ast_unsupported &&
      !fixed_point_intermediate_scale_unsupported;
    GQE_LOG_TRACE(
      "eval::visit(binary_op): expr='{}' op={} lhs=({}) rhs=({}) result=({}) can_use_ast={} "
      "exact_type_match={} fixed_point_width_compatible={} needs_fixed_point_conditioning={} "
      "decimal128_interpreted_ast_unsupported={} "
      "fixed_point_intermediate_scale_unsupported={} use_ast_jit={}",
      expression->to_string(),
      static_cast<int>(op),
      gqe::utility::data_type_to_string(lhs_dt),
      gqe::utility::data_type_to_string(rhs_dt),
      gqe::utility::data_type_to_string(result_dt),
      can_use_cudf_ast,
      exact_type_match,
      fixed_point_width_compatible,
      needs_fixed_point_conditioning,
      decimal128_interpreted_ast_unsupported,
      fixed_point_intermediate_scale_unsupported,
      _use_ast_jit);

    if (can_use_cudf_ast) {
      auto const op = cudf_to_ast_operator(expression->binary_operator());

      auto process_child = [&](auto& context,
                               auto const child_idx) -> cudf::ast::expression const& {
        auto const& child_context = context.child_contexts[child_idx];
        bool const is_task        = child_context->column_idx.has_value();
        if (is_task) {
          auto const column_idx = child_context->column_idx.value();
          context.gqe_expression->_children[child_idx] =
            std::make_shared<column_reference_expression>(column_idx);
          auto new_child = std::make_unique<cudf::ast::column_reference>(column_idx);
          return *context.cudf_ast_dependencies.emplace_back(std::move(new_child));
        } else {
          context.gqe_expression->_children[child_idx] = child_context->gqe_expression;
          return *child_context->cudf_ast_expression.value();
        }
      };

      auto const& cudf_ast_lhs = process_child(context, 0);
      auto const& cudf_ast_rhs = process_child(context, 1);

      // b094 r2 audit: GQE types integer arithmetic INT64 (`arithmetic_output_type`), and the
      // fallback path computes it so (`cudf::binary_operation` in the common type of the output
      // and the inputs). cuDF's AST computes in the operands' C++ type (`decltype(a * b)`), so two
      // operands of one narrower integer type wrapped (INT32 * INT32) and gave a column narrower
      // than the declared type. Both operands are widened to INT64 first; every value of a
      // narrower integer type converts exactly.
      bool const widen_operands = is_arith && cudf::is_integral_not_bool(lhs_dt) &&
                                  lhs_dt == rhs_dt && result_dt.id() == cudf::type_id::INT64 &&
                                  cudf::size_of(lhs_dt) < cudf::size_of(result_dt);
      auto const widened =
        [&](cudf::ast::expression const& operand) -> cudf::ast::expression const& {
        if (!widen_operands) { return operand; }
        return *context.cudf_ast_dependencies.emplace_back(
          std::make_unique<cudf::ast::operation>(cudf::ast::ast_operator::CAST_TO_INT64, operand));
      };
      auto const& lhs_operand = widened(cudf_ast_lhs);
      auto const& rhs_operand = widened(cudf_ast_rhs);

      context.cudf_ast_expression =
        std::make_unique<cudf::ast::operation>(op, lhs_operand, rhs_operand);
    } else {
      auto process_child = [&](auto& context, int child_idx) {
        auto const& child_context = context.child_contexts[child_idx];
        bool const is_scalar      = child_context->cudf_scalar.has_value();

        if (is_scalar) {
          context.gqe_expression->_children[child_idx] = child_context->gqe_expression;
        } else {
          context.gqe_expression->_children[child_idx] =
            std::make_shared<column_reference_expression>(dispatch_task(*child_context));
        }
      };

      bool const lhs_is_scalar = lhs_context.cudf_scalar.has_value();
      bool const rhs_is_scalar = rhs_context.cudf_scalar.has_value();

      if (lhs_is_scalar && rhs_is_scalar) {
        throw std::logic_error(
          "Unable to evaluate cudf::binary_operation on two cudf::scalars in " +
          expression->to_string());
      }

      process_child(context, 0);
      process_child(context, 1);

      dispatch_task(context);
    }
  }
}

void expression_evaluator::visit(if_then_else_expression const* expression)
{
  auto [context, is_new] = this->emplace_context(expression, expression->clone());

  if (is_new) {
    for (std::size_t child_id = 0; child_id < expression->_children.size(); ++child_id) {
      auto const& child = expression->_children[child_id];
      child->accept(*this);
      auto& child_context = this->find_context(child.get());
      context.child_contexts.emplace_back(&child_context);
    }

    auto const cond_dt = context.child_contexts[0]->data_type();
    auto const then_dt = context.child_contexts[1]->data_type();
    auto const else_dt = context.child_contexts[2]->data_type();

    if (!cudf::is_boolean(cond_dt)) {
      throw std::logic_error("Cannot convert " + expression->_children[0]->to_string() +
                             " to boolean");
    }

    if (then_dt != else_dt) {
      throw std::logic_error("Column types of " + expression->_children[1]->to_string() + " and " +
                             expression->_children[2]->to_string() + " must be equal");
    }

    context.result_data_type = then_dt;

    for (std::size_t child_id = 0; child_id < expression->_children.size(); ++child_id) {
      auto& child_context = *context.child_contexts[child_id];

      // IF, THEN, and ELSE columns need to be evaluated.
      // However, cudf::copy_if_else supports scalar arguments for THEN and ELSE
      if (child_id == 0 || !child_context.cudf_scalar.has_value()) {
        auto const child_column_idx = this->dispatch_task(child_context);
        context.gqe_expression->_children[child_id] =
          std::make_shared<column_reference_expression>(child_column_idx);
      }
    }

    this->dispatch_task(context);
  }
}

void expression_evaluator::visit(cast_expression const* expression)
{
  auto [context, is_new] = this->emplace_context(expression, expression->clone());

  if (is_new) {
    auto const& child = expression->_children[0];
    child->accept(*this);

    auto& child_context = this->find_context(child.get());
    context.child_contexts.emplace_back(&child_context);
    bool const child_is_column = child_context.column_idx.has_value();
    bool const child_has_ast   = child_context.cudf_ast_expression.has_value();

    auto const cudf_ast_operator = cast_to_ast_operator(expression->out_type());

    context.result_data_type = expression->out_type();
    // F21a: a cast of a string is not an AST operation (`strings_to_bigint`).
    bool const child_is_string = child_context.data_type().id() == cudf::type_id::STRING;
    bool const can_use_cudf_ast =
      cudf_ast_operator.has_value() && (child_is_column || child_has_ast) && !child_is_string;

    if (can_use_cudf_ast) {
      // same logic as in visit(unary_op_expression const*)
      if (child_is_column) {
        auto const child_column_idx = child_context.column_idx.value();
        context.gqe_expression->_children[0] =
          std::make_shared<column_reference_expression>(child_column_idx);
        auto new_child = std::make_unique<cudf::ast::column_reference>(child_column_idx);
        context.cudf_ast_expression =
          std::make_unique<cudf::ast::operation>(*cudf_ast_operator, *new_child);
        context.cudf_ast_dependencies.emplace_back(std::move(new_child));
      } else {
        context.gqe_expression->_children[0] = child_context.gqe_expression;
        context.cudf_ast_expression          = std::make_unique<cudf::ast::operation>(
          *cudf_ast_operator, *child_context.cudf_ast_expression.value());
      }
    } else {
      auto const child_column_idx = dispatch_task(child_context);
      context.gqe_expression->_children[0] =
        std::make_shared<column_reference_expression>(child_column_idx);
      dispatch_task(context);
    }
  }
}

void expression_evaluator::visit(scalar_function_expression const* expression)
{
  auto [context, is_new] = this->emplace_context(expression, expression->clone());

  if (is_new) {
    // Every argument becomes a column (a literal argument is filled to one), which the fallback
    // path reads by column reference.
    std::vector<cudf::data_type> child_types;
    for (std::size_t child_id = 0; child_id < expression->_children.size(); ++child_id) {
      auto const& child = expression->_children[child_id];
      child->accept(*this);
      auto& child_context = this->find_context(child.get());
      context.child_contexts.emplace_back(&child_context);
      auto const child_column_idx = dispatch_task(child_context);
      context.gqe_expression->_children[child_id] =
        std::make_shared<column_reference_expression>(child_column_idx);
      if (child_types.size() <= static_cast<std::size_t>(child_column_idx)) {
        child_types.resize(child_column_idx + 1);
      }
      child_types[child_column_idx] = child_context.data_type();
    }
    context.result_data_type = context.gqe_expression->data_type(child_types);

    // scalar function expressions are always evaluated in the fallback path
    dispatch_task(context);
  }
}

void expression_evaluator::visit(subquery_expression const* expression)
{
  expression_visitor::visit(expression);
}

cudf::size_type expression_evaluator::dispatch_task(evaluation_context& context) noexcept
{
  // is already a task
  if (context.column_idx.has_value()) {
    return context.column_idx.value();
  } else {
    // make it a new task and emit column index of the result
    auto const column_idx = _next_task++;
    context.column_idx    = column_idx;

    this->_tasks.emplace_back(&context);
    return column_idx;
  }
}

template <typename... Args>
std::pair<expression_evaluator::evaluation_context&, bool> expression_evaluator::emplace_context(
  expression const* expression, Args&&... args) noexcept
{
  auto [iter, is_new] =
    this->_evaluation_contexts.try_emplace(expression, std::forward<Args>(args)...);
  return {iter->second, is_new};
}

[[nodiscard]] expression_evaluator::evaluation_context& expression_evaluator::find_context(
  expression const* expression)
{
  auto search = this->_evaluation_contexts.find(expression);
  if (search == this->_evaluation_contexts.end()) {
    throw std::logic_error("Unable to find evaluation context for " + expression->to_string());
  }

  return search->second;
}

namespace {

/**
 * @brief H2 item 2: the identity of the scalar `create_literal_context` builds for `literal` on
 * the calling thread and its current device: its type, NULL flag and value bytes.
 */
template <typename T>
literal_scalar_cache::key literal_scalar_key(literal_expression<T> const& literal)
{
  auto const value = literal.value();
  literal_scalar_cache::key key{.thread  = std::this_thread::get_id(),
                                .device  = rmm::get_current_cuda_device().value(),
                                .type    = cudf::type_id::EMPTY,
                                .scale   = 0,
                                .is_null = literal.is_null(),
                                .value   = {}};
  auto const append_bytes = [&key](auto const& bytes) {
    key.value.append(reinterpret_cast<char const*>(&bytes), sizeof(bytes));
  };
  if constexpr (std::is_same_v<T, std::string>) {
    key.type  = cudf::type_id::STRING;
    key.value = value;
  } else if constexpr (std::is_same_v<T, cudf::timestamp_D>) {
    key.type = cudf::type_id::TIMESTAMP_DAYS;
    append_bytes(value.time_since_epoch().count());
  } else if constexpr (cudf::is_fixed_point<T>()) {
    key.type  = cudf::type_to_id<T>();
    key.scale = static_cast<std::int32_t>(value.scale());
    append_bytes(value.value());
  } else {
    static_assert(std::is_arithmetic_v<T>, "literal_scalar_key: unexpected literal type");
    key.type = cudf::type_to_id<T>();
    append_bytes(value);
  }
  return key;
}

}  // namespace

template <typename T>
void expression_evaluator::create_literal_context(literal_expression<T> const* expression) noexcept
{
  using cudf_scalar_type =
    std::conditional_t<std::is_same_v<T, std::string>,
                       cudf::string_scalar,
                       std::conditional_t<std::is_same_v<T, cudf::timestamp_D>,
                                          cudf::timestamp_scalar<cudf::timestamp_D>,
                                          std::conditional_t<cudf::is_fixed_point<T>(),
                                                             cudf::fixed_point_scalar<T>,
                                                             cudf::numeric_scalar<T>>>>;
  auto [context, is_new] = this->emplace_context(expression, expression->clone());
  if (is_new) {
    if (_literal_scalars == nullptr) {
      // Without a cache, as before H2 item 2: the context owns its scalar.
      auto scalar = std::make_unique<cudf_scalar_type>(
        expression->value(), !expression->is_null(), _stream, _temporary_mr);
      context.cudf_ast_expression = std::make_unique<cudf::ast::literal>(*scalar);
      context.cudf_scalar = context_scalar{std::unique_ptr<cudf::scalar>{std::move(scalar)}};
    } else {
      // H2 item 2: the scalar this operator built for an earlier partition or batch on this thread,
      // if any. It holds the same type, NULL flag and value bytes as a fresh one.
      auto const create = [&]() -> std::shared_ptr<cudf::scalar> {
        return std::make_shared<cudf_scalar_type>(
          expression->value(), !expression->is_null(), _stream, _temporary_mr);
      };
      std::shared_ptr<cudf::scalar> scalar =
        _literal_scalars->find_or_create(literal_scalar_key(*expression), _temporary_mr, create);
      auto* typed = dynamic_cast<cudf_scalar_type*>(scalar.get());
      if (typed == nullptr) {
        scalar = create();
        typed  = static_cast<cudf_scalar_type*>(scalar.get());
      }
      context.cudf_ast_expression = std::make_unique<cudf::ast::literal>(*typed);
      context.cudf_scalar         = context_scalar{std::move(scalar)};
    }
    context.result_data_type = expression->data_type({});
    context.literal_is_null  = expression->is_null();
  }
}

bool literal_scalar_cache::admits(cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr) noexcept
{
  return stream.get() == cudf::get_default_stream().get() &&
         mr == cudf::get_current_device_resource_ref();
}

evaluated_expressions evaluate_expressions(gqe::optimization_parameters const& parameters,
                                           expression_input const& input,
                                           std::span<expression const* const> exprs,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref result_mr)
{
  utility::nvtx_scoped_range eval_expr_range("evaluate_expressions");
  auto const table = input.table();
  evaluated_expressions results;
  results.evaluated_result.reserve(exprs.size());
  results.owned_result.reserve(exprs.size());

  // Opt-in evidence: every root is counted, and its root index is its ordinal.
  utility::evidence_expression_inventory(exprs.size());
  std::size_t evidence_root_index = 0;
  for (auto expr : exprs) {
    auto const evidence_ordinal = evidence_root_index++;
    if (expr == nullptr) {
      throw std::invalid_argument("evaluate_expressions: root expression must not be null");
    }
    if (expr->type() == expression::expression_type::column_reference) {
      // Opt-in evidence: the column is forwarded without an evaluator or device work.
      utility::evidence_expression_outcome(
        evidence_ordinal, "column_reference", "direct", "forwarded");
      auto const* reference = static_cast<column_reference_expression const*>(expr);
      auto const column_idx = input.physical_column_index(reference->column_idx());
      results.evaluated_result.push_back(table.column(column_idx));
      results.owned_result.push_back(nullptr);
      continue;
    }

    expression_evaluator evaluator(input, expr, parameters.use_ast_jit, stream, result_mr);
    if (utility::evidence_enabled()) { evaluator.set_evidence_ordinal(evidence_ordinal); }
    auto [result, cache] = evaluator.evaluate(parameters.filter_use_like_shift_and);
    if (cache == nullptr) {
      throw std::logic_error("evaluate_expressions: computed expression has no owning result");
    }
    results.evaluated_result.push_back(result);
    results.owned_result.push_back(std::move(cache));
  }

  return results;
}

cudf::column_view make_gathered_nullability_view(cudf::column_view const& source,
                                                  cudf::column_view const& positions,
                                                  cuda::stream_ref stream)
{
  auto const gathered_nulls = detail::count_nulls_at_positions(source, positions, stream);
  std::vector<cudf::column_view> const children(source.child_begin(), source.child_end());
  return cudf::column_view(source.type(),
                           source.size(),
                           source.head(),
                           source.null_mask(),
                           gathered_nulls > 0 ? source.null_count() : 0,
                           source.offset(),
                           children);
}

}  // namespace gqe
