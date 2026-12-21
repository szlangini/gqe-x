/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/is_null.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/subquery.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/rpc/serialization/data_type.hpp>
#include <gqe/rpc/serialization/expression.hpp>
#include <gqe/utility/error.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace gqe::rpc {

namespace {

std::shared_ptr<expression> deserialize_expression_shared(proto::Expression const& proto)
{
  return std::shared_ptr<expression>(deserialize_expression(proto));
}

/**
 * @brief Decode a fixed-width little-endian value from a client-controlled byte buffer.
 *
 * The buffer length is fully client-controlled, so its size is validated before the copy
 * to avoid an out-of-bounds read past the end of @p bytes.
 *
 * @tparam T Trivially copyable fixed-width type to decode (e.g. int32_t, double).
 * @param bytes Little-endian raw bytes of the literal value (from a protobuf `bytes` field).
 * @return The decoded value of type @p T.
 * @throws std::out_of_range if @p bytes is shorter than `sizeof(T)`.
 */
template <typename T>
T decode_fixed_width_literal(std::span<std::byte const> bytes)
{
  static_assert(std::is_trivially_copyable_v<T>,
                "decode_fixed_width_literal<T> requires trivially copyable T");
  if (bytes.size() < sizeof(T)) {
    throw std::out_of_range(
      std::format("Literal value too short: expected {} bytes, got {}", sizeof(T), bytes.size()));
  }
  T v{};
  std::memcpy(&v, bytes.data(), sizeof(v));
  return v;
}

}  // namespace

std::unique_ptr<expression> deserialize_expression(proto::Expression const& proto)
{
  switch (proto.expr_case()) {
    case proto::Expression::kColumnReference: {
      auto const& msg = proto.column_reference();
      if (msg.column_name().empty()) {
        return std::make_unique<column_reference_expression>(msg.column_idx());
      }
      return std::make_unique<column_reference_expression>(msg.column_idx(), msg.column_name());
    }
    case proto::Expression::kLiteral: {
      auto const& msg = proto.literal();
      auto dt         = deserialize_data_type(msg.data_type());
      auto const& val = msg.value();
      auto const bytes =
        std::as_bytes(std::span{val.data(), val.size()});  // little-endian for fixed-width types

      switch (dt.id()) {
        case cudf::type_id::BOOL8: {
          // F37b: one byte; any value other than 0 is TRUE (no bool is read from a foreign byte).
          auto v = decode_fixed_width_literal<uint8_t>(bytes);
          return std::make_unique<literal_expression<bool>>(v != 0, msg.is_null());
        }
        case cudf::type_id::INT8: {
          auto v = decode_fixed_width_literal<int8_t>(bytes);
          return std::make_unique<literal_expression<int8_t>>(v, msg.is_null());
        }
        case cudf::type_id::INT32: {
          auto v = decode_fixed_width_literal<int32_t>(bytes);
          return std::make_unique<literal_expression<int32_t>>(v, msg.is_null());
        }
        case cudf::type_id::INT64: {
          auto v = decode_fixed_width_literal<int64_t>(bytes);
          return std::make_unique<literal_expression<int64_t>>(v, msg.is_null());
        }
        case cudf::type_id::FLOAT32: {
          auto v = decode_fixed_width_literal<float>(bytes);
          return std::make_unique<literal_expression<float>>(v, msg.is_null());
        }
        case cudf::type_id::FLOAT64: {
          auto v = decode_fixed_width_literal<double>(bytes);
          return std::make_unique<literal_expression<double>>(v, msg.is_null());
        }
        case cudf::type_id::STRING:
          return std::make_unique<literal_expression<std::string>>(val, msg.is_null());
        case cudf::type_id::DECIMAL32: {
          using rep  = numeric::decimal32::rep;
          auto v     = decode_fixed_width_literal<rep>(bytes);
          auto scale = static_cast<numeric::scale_type>(dt.scale());
          return std::make_unique<literal_expression<numeric::decimal32>>(
            numeric::decimal32{numeric::scaled_integer<rep>{v, scale}}, msg.is_null());
        }
        case cudf::type_id::DECIMAL64: {
          using rep  = numeric::decimal64::rep;
          auto v     = decode_fixed_width_literal<rep>(bytes);
          auto scale = static_cast<numeric::scale_type>(dt.scale());
          return std::make_unique<literal_expression<numeric::decimal64>>(
            numeric::decimal64{numeric::scaled_integer<rep>{v, scale}}, msg.is_null());
        }
        case cudf::type_id::DECIMAL128: {
          using rep  = numeric::decimal128::rep;
          auto v     = decode_fixed_width_literal<rep>(bytes);
          auto scale = static_cast<numeric::scale_type>(dt.scale());
          return std::make_unique<literal_expression<numeric::decimal128>>(
            numeric::decimal128{numeric::scaled_integer<rep>{v, scale}}, msg.is_null());
        }
        case cudf::type_id::TIMESTAMP_DAYS: {
          auto count = decode_fixed_width_literal<int32_t>(bytes);
          return std::make_unique<literal_expression<cudf::timestamp_D>>(
            cudf::timestamp_D{cudf::duration_D{count}}, msg.is_null());
        }
        default:
          throw std::logic_error("Unsupported literal data type for deserialization: " +
                                 std::to_string(static_cast<int>(dt.id())));
      }
    }
    case proto::Expression::kIsNull: {
      return std::make_unique<is_null_expression>(
        deserialize_expression_shared(proto.is_null().input()));
    }
    case proto::Expression::kCast: {
      auto const& msg = proto.cast();
      return std::make_unique<cast_expression>(deserialize_expression_shared(msg.input()),
                                               deserialize_data_type(msg.target_type()));
    }
    case proto::Expression::kBinaryOp: {
      auto const& msg = proto.binary_op();
      auto op         = static_cast<cudf::binary_operator>(msg.op());
      auto lhs        = deserialize_expression_shared(msg.left());
      auto rhs        = deserialize_expression_shared(msg.right());
      switch (op) {
        case cudf::binary_operator::ADD: return std::make_unique<add_expression>(lhs, rhs);
        case cudf::binary_operator::SUB: return std::make_unique<subtract_expression>(lhs, rhs);
        case cudf::binary_operator::MUL: return std::make_unique<multiply_expression>(lhs, rhs);
        case cudf::binary_operator::DIV:
        case cudf::binary_operator::TRUE_DIV: return std::make_unique<divide_expression>(lhs, rhs);
        case cudf::binary_operator::NULL_LOGICAL_AND:
          return std::make_unique<logical_and_expression>(lhs, rhs);
        case cudf::binary_operator::NULL_LOGICAL_OR:
          return std::make_unique<logical_or_expression>(lhs, rhs);
        case cudf::binary_operator::EQUAL: return std::make_unique<equal_expression>(lhs, rhs);
        case cudf::binary_operator::NULL_EQUALS:
          return std::make_unique<nulls_equal_expression>(lhs, rhs);
        case cudf::binary_operator::NOT_EQUAL:
          return std::make_unique<not_equal_expression>(lhs, rhs);
        case cudf::binary_operator::LESS: return std::make_unique<less_expression>(lhs, rhs);
        case cudf::binary_operator::GREATER: return std::make_unique<greater_expression>(lhs, rhs);
        case cudf::binary_operator::LESS_EQUAL:
          return std::make_unique<less_equal_expression>(lhs, rhs);
        case cudf::binary_operator::GREATER_EQUAL:
          return std::make_unique<greater_equal_expression>(lhs, rhs);
        default:
          throw std::logic_error("Unsupported binary operator for deserialization: " +
                                 std::to_string(msg.op()));
      }
    }
    case proto::Expression::kUnaryOp: {
      auto const& msg = proto.unary_op();
      auto op         = static_cast<cudf::unary_operator>(msg.op());
      if (op == cudf::unary_operator::NOT) {
        return std::make_unique<not_expression>(deserialize_expression_shared(msg.input()));
      }
      if (op == cudf::unary_operator::ABS) {
        return std::make_unique<abs_expression>(deserialize_expression_shared(msg.input()));
      }
      if (op == cudf::unary_operator::LOG) {
        return std::make_unique<ln_expression>(deserialize_expression_shared(msg.input()));
      }
      if (op == cudf::unary_operator::SQRT) {
        return std::make_unique<stddev_sqrt_expression>(deserialize_expression_shared(msg.input()));
      }
      throw std::logic_error("Unsupported unary operator for deserialization: " +
                             std::to_string(msg.op()));
    }
    case proto::Expression::kIfThenElse: {
      auto const& msg = proto.if_then_else();
      return std::make_unique<if_then_else_expression>(
        deserialize_expression_shared(msg.condition()),
        deserialize_expression_shared(msg.then_expr()),
        deserialize_expression_shared(msg.else_expr()));
    }
    case proto::Expression::kScalarFunction: {
      auto const& msg = proto.scalar_function();
      auto fn_kind    = static_cast<scalar_function_expression::function_kind>(msg.function_kind());

      auto deserialize_unary_argument = [&]() {
        GQE_EXPECTS(msg.arguments_size() == 1,
                    "Scalar function kind " + std::to_string(msg.function_kind()) +
                      " expects exactly one argument, got " + std::to_string(msg.arguments_size()),
                    std::invalid_argument);
        auto argument = deserialize_expression_shared(msg.arguments(0));
        GQE_EXPECTS(argument != nullptr,
                    "Scalar function kind " + std::to_string(msg.function_kind()) +
                      " requires a valid argument expression",
                    std::invalid_argument);
        return argument;
      };

      switch (fn_kind) {
        case scalar_function_expression::function_kind::datepart:
          return std::make_unique<datepart_expression>(
            deserialize_unary_argument(),
            static_cast<cudf::datetime::datetime_component>(msg.datetime_component()),
            msg.sunday_zero(),
            msg.iso_week());
        case scalar_function_expression::function_kind::like:
          return std::make_unique<like_expression>(
            deserialize_unary_argument(), msg.pattern(), msg.escape_character(), msg.ignore_case());
        case scalar_function_expression::function_kind::round:
          return std::make_unique<round_expression>(deserialize_unary_argument(),
                                                    msg.decimal_places());
        case scalar_function_expression::function_kind::substr:
          return std::make_unique<substr_expression>(
            deserialize_unary_argument(), msg.start(), msg.length());
        case scalar_function_expression::function_kind::str_concat: {
          GQE_EXPECTS(msg.arguments_size() >= 2,
                      "str_concat expects at least two arguments, got " +
                        std::to_string(msg.arguments_size()),
                      std::invalid_argument);
          std::vector<std::shared_ptr<expression>> arguments;
          for (auto const& argument : msg.arguments()) {
            arguments.push_back(deserialize_expression_shared(argument));
            GQE_EXPECTS(arguments.back() != nullptr,
                        "str_concat requires valid argument expressions",
                        std::invalid_argument);
          }
          return std::make_unique<str_concat_expression>(std::move(arguments));
        }
        case scalar_function_expression::function_kind::octet_length:
        case scalar_function_expression::function_kind::character_length:
          return std::make_unique<string_length_expression>(fn_kind, deserialize_unary_argument());
        case scalar_function_expression::function_kind::lower:
          return std::make_unique<lower_expression>(deserialize_unary_argument());
        case scalar_function_expression::function_kind::date_add_days:
          // The constructor checks the range of the day count.
          return std::make_unique<date_add_days_expression>(deserialize_unary_argument(),
                                                            msg.int64_parameter());
        case scalar_function_expression::function_kind::regexp_replace:
          // The constructor checks the grammar.
          return std::make_unique<regexp_replace_expression>(
            deserialize_unary_argument(), msg.pattern(), msg.replacement(), msg.int64_parameter());
        case scalar_function_expression::function_kind::decimal_scale:
        case scalar_function_expression::function_kind::decimal_unscale:
        case scalar_function_expression::function_kind::decimal_checked_sum:
        case scalar_function_expression::function_kind::decimal_avg:
        case scalar_function_expression::function_kind::decimal_range: {
          // The constructor checks the arity and the parameter.
          std::vector<std::shared_ptr<expression>> arguments;
          for (auto const& argument : msg.arguments()) {
            arguments.push_back(deserialize_expression_shared(argument));
          }
          return std::make_unique<decimal_function_expression>(
            fn_kind, std::move(arguments), msg.int64_parameter());
        }
        case scalar_function_expression::function_kind::st_geomfromwkb:
        case scalar_function_expression::function_kind::st_x:
        case scalar_function_expression::function_kind::st_y:
        case scalar_function_expression::function_kind::st_distance:
        case scalar_function_expression::function_kind::st_dwithin: {
          int const parameters =
            fn_kind == scalar_function_expression::function_kind::st_distance  ? 2
            : fn_kind == scalar_function_expression::function_kind::st_dwithin ? 3
                                                                               : 0;
          GQE_EXPECTS(msg.double_parameters_size() == parameters,
                      "Spatial function kind " + std::to_string(msg.function_kind()) +
                        " expects " + std::to_string(parameters) + " double parameters, got " +
                        std::to_string(msg.double_parameters_size()),
                      std::invalid_argument);
          auto const parameter = [&](int i) {
            return i < parameters ? msg.double_parameters(i) : 0.0;
          };
          return std::make_unique<spatial_point_expression>(
            fn_kind, deserialize_unary_argument(), parameter(0), parameter(1), parameter(2));
        }
        case scalar_function_expression::function_kind::st_within:
        case scalar_function_expression::function_kind::st_intersects: {
          GQE_EXPECTS(msg.arguments_size() == 2 && msg.double_parameters_size() == 0,
                      "Spatial predicate kind " + std::to_string(msg.function_kind()) +
                        " expects 2 arguments and no double parameters, got " +
                        std::to_string(msg.arguments_size()) + " and " +
                        std::to_string(msg.double_parameters_size()),
                      std::invalid_argument);
          auto point     = deserialize_expression_shared(msg.arguments(0));
          auto polygonal = deserialize_expression_shared(msg.arguments(1));
          return std::make_unique<spatial_predicate_expression>(
            fn_kind, std::move(point), std::move(polygonal));
        }
        case scalar_function_expression::function_kind::date_diff_days: {
          GQE_EXPECTS(msg.arguments_size() == 2,
                      "date_diff_days expects 2 arguments, got " +
                        std::to_string(msg.arguments_size()),
                      std::invalid_argument);
          return std::make_unique<date_diff_days_expression>(
            deserialize_expression_shared(msg.arguments(0)),
            deserialize_expression_shared(msg.arguments(1)));
        }
        case scalar_function_expression::function_kind::ts_diff:
        case scalar_function_expression::function_kind::interval_avg:
        case scalar_function_expression::function_kind::interval_micros: {
          // The constructor checks the arity and the part.
          std::vector<std::shared_ptr<expression>> arguments;
          for (auto const& argument : msg.arguments()) {
            arguments.push_back(deserialize_expression_shared(argument));
          }
          return std::make_unique<interval_function_expression>(
            fn_kind, std::move(arguments), msg.int64_parameter());
        }
        case scalar_function_expression::function_kind::margin_check: {
          // The value, its group's row count, mean and standard deviation; the constructor checks
          // the literal and the margin.
          GQE_EXPECTS(msg.arguments_size() == 4 && msg.double_parameters_size() == 2,
                      "margin_check expects 4 arguments and 2 double parameters",
                      std::invalid_argument);
          std::array<std::shared_ptr<expression>, 4> arguments;
          for (int i = 0; i < 4; ++i) {
            arguments[i] = deserialize_expression_shared(msg.arguments(i));
            GQE_EXPECTS(arguments[i] != nullptr,
                        "margin_check requires valid argument expressions",
                        std::invalid_argument);
          }
          return std::make_unique<stddev_check_expression>(arguments[0],
                                                           arguments[1],
                                                           arguments[2],
                                                           arguments[3],
                                                           msg.double_parameters(0),
                                                           msg.double_parameters(1));
        }
        case scalar_function_expression::function_kind::tie_check:
          GQE_EXPECTS(msg.arguments_size() == 1,
                      "tie_check expects 1 argument",
                      std::invalid_argument);
          return std::make_unique<stddev_check_expression>(deserialize_unary_argument());
        case scalar_function_expression::function_kind::st_polygon_dwithin: {
          // double_parameters: the distance, the ring count k, the k ring ends, then x and y of
          // every vertex.
          auto const size = msg.double_parameters_size();
          GQE_EXPECTS(msg.arguments_size() == 1 && size >= 2,
                      "st_polygon_dwithin expects 1 argument and at least 2 double parameters",
                      std::invalid_argument);
          double const limit = msg.double_parameters(0);
          double const rings = msg.double_parameters(1);
          // Every count is checked as a double before any conversion: finite, integral, in range.
          GQE_EXPECTS(rings >= 1 && rings <= 16 && rings == std::trunc(rings) &&
                        size >= 2 + static_cast<int>(rings),
                      "st_polygon_dwithin: invalid ring count",
                      std::invalid_argument);
          int const first    = 2 + static_cast<int>(rings);
          int const vertices = (size - first) / 2;
          GQE_EXPECTS((size - first) % 2 == 0,
                      "st_polygon_dwithin: unpaired coordinates",
                      std::invalid_argument);
          // Ring ends: integers increasing by at least 4 from 0, the last the vertex count.
          std::vector<std::int32_t> ends;
          double previous = 0;
          for (int k = 0; k < static_cast<int>(rings); ++k) {
            double const end = msg.double_parameters(2 + k);
            GQE_EXPECTS(std::isfinite(end) && end == std::trunc(end) && end >= previous + 4 &&
                          end <= vertices,
                        "st_polygon_dwithin: invalid ring end",
                        std::invalid_argument);
            ends.push_back(static_cast<std::int32_t>(end));
            previous = end;
          }
          GQE_EXPECTS(previous == vertices,
                      "st_polygon_dwithin: the last ring end is not the vertex count",
                      std::invalid_argument);
          std::vector<double> x;
          std::vector<double> y;
          for (int i = 0; i < vertices; ++i) {
            x.push_back(msg.double_parameters(first + i));
            y.push_back(msg.double_parameters(first + vertices + i));
          }
          // The constructor checks the polygon.
          return std::make_unique<spatial_polygon_dwithin_expression>(
            deserialize_expression_shared(msg.arguments(0)),
            std::move(ends),
            std::move(x),
            std::move(y),
            limit);
        }
        default:
          throw std::logic_error("Unknown scalar function kind: " +
                                 std::to_string(msg.function_kind()));
      }
    }
    case proto::Expression::kInPredicate: {
      auto const& msg = proto.in_predicate();
      std::vector<std::shared_ptr<expression>> needles;
      for (auto const& n : msg.needles()) {
        needles.push_back(deserialize_expression_shared(n));
      }
      return std::make_unique<in_predicate_expression>(
        std::move(needles), static_cast<cudf::size_type>(msg.relation_index()));
    }
    case proto::Expression::EXPR_NOT_SET: return nullptr;
    default:
      throw std::logic_error("Unknown expression type in protobuf: " +
                             std::to_string(proto.expr_case()));
  }
}

}  // namespace gqe::rpc
