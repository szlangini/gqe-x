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

#include <cstring>
#include <string>
#include <type_traits>

namespace gqe::rpc {

namespace {

template <typename T>
std::string value_to_bytes(T value)
{
  return std::string(reinterpret_cast<char const*>(&value), sizeof(value));
}

/**
 * @brief Encode a literal's value for the protobuf `value` field.
 *
 * Strings are stored as their UTF-8 contents. Every other type is stored as the
 * little-endian bytes of its underlying representation: the day count for a date,
 * the scaled integer for a fixed-point value, the value itself otherwise. A
 * fixed-point value's scale is carried by the literal's data type, not here.
 *
 * @tparam T C++ type of the literal value.
 * @param value Value held by the literal expression.
 * @return Bytes to store in the protobuf `value` field.
 */
template <typename T>
std::string literal_value_bytes(T const& value)
{
  if constexpr (std::is_convertible_v<T, std::string>) {
    return value;
  } else if constexpr (std::is_same_v<T, cudf::timestamp_D>) {
    return value_to_bytes(value.time_since_epoch().count());
  } else if constexpr (cudf::is_fixed_point<T>()) {
    return value_to_bytes(value.value());
  } else {
    return value_to_bytes(value);
  }
}

template <typename T>
void serialize_literal(proto::LiteralExpr* msg, literal_expression<T> const* expr)
{
  *msg->mutable_data_type() = serialize_data_type(expr->data_type({}));
  msg->set_value(literal_value_bytes(expr->value()));
  msg->set_is_null(expr->is_null());
}

class serialize_expression_visitor : public expression_visitor {
 public:
  proto::Expression result;

  void visit(column_reference_expression const* expr) override
  {
    auto* msg = result.mutable_column_reference();
    msg->set_column_idx(expr->column_idx());
    msg->set_column_name(expr->column_name());
  }

  // F37b: one byte, 1 for TRUE (DataFusion's `__always_true` of a decorrelated COUNT subquery).
  void visit(literal_expression<bool> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<int8_t> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<int32_t> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<int64_t> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<float> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<double> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<std::string> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<numeric::decimal32> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<numeric::decimal64> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<numeric::decimal128> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(literal_expression<cudf::timestamp_D> const* expr) override
  {
    serialize_literal(result.mutable_literal(), expr);
  }

  void visit(is_null_expression const* expr) override
  {
    auto* msg             = result.mutable_is_null();
    *msg->mutable_input() = serialize_expression(expr->children()[0]);
  }

  void visit(cast_expression const* expr) override
  {
    auto* msg                   = result.mutable_cast();
    *msg->mutable_input()       = serialize_expression(expr->children()[0]);
    *msg->mutable_target_type() = serialize_data_type(expr->out_type());
  }

  void visit(binary_op_expression const* expr) override
  {
    auto* msg = result.mutable_binary_op();
    msg->set_op(static_cast<int32_t>(expr->binary_operator()));
    auto children         = expr->children();
    *msg->mutable_left()  = serialize_expression(children[0]);
    *msg->mutable_right() = serialize_expression(children[1]);
  }

  void visit(unary_op_expression const* expr) override
  {
    auto* msg = result.mutable_unary_op();
    msg->set_op(static_cast<int32_t>(expr->unary_operator()));
    *msg->mutable_input() = serialize_expression(expr->children()[0]);
  }

  void visit(if_then_else_expression const* expr) override
  {
    auto* msg                 = result.mutable_if_then_else();
    auto children             = expr->children();
    *msg->mutable_condition() = serialize_expression(children[0]);
    *msg->mutable_then_expr() = serialize_expression(children[1]);
    *msg->mutable_else_expr() = serialize_expression(children[2]);
  }

  void visit(scalar_function_expression const* expr) override
  {
    auto* msg = result.mutable_scalar_function();
    msg->set_function_kind(static_cast<int32_t>(expr->fn_kind()));

    for (auto const* child : expr->children()) {
      *msg->add_arguments() = serialize_expression(child);
    }

    switch (expr->fn_kind()) {
      case scalar_function_expression::function_kind::datepart: {
        auto const* dp = static_cast<datepart_expression const*>(expr);
        msg->set_datetime_component(static_cast<int32_t>(dp->component()));
        msg->set_sunday_zero(dp->sunday_zero());
        msg->set_iso_week(dp->iso_week());
        break;
      }
      case scalar_function_expression::function_kind::like: {
        auto const* lk = static_cast<like_expression const*>(expr);
        msg->set_pattern(lk->pattern());
        msg->set_escape_character(lk->escape_character());
        msg->set_ignore_case(lk->ignore_case());
        break;
      }
      case scalar_function_expression::function_kind::round: {
        auto const* rn = static_cast<round_expression const*>(expr);
        msg->set_decimal_places(rn->decimal_places());
        break;
      }
      case scalar_function_expression::function_kind::substr: {
        auto const* ss = static_cast<substr_expression const*>(expr);
        msg->set_start(ss->start());
        msg->set_length(ss->length());
        break;
      }
      case scalar_function_expression::function_kind::decimal_scale:
      case scalar_function_expression::function_kind::decimal_unscale:
      case scalar_function_expression::function_kind::decimal_checked_sum:
      case scalar_function_expression::function_kind::decimal_avg:
      case scalar_function_expression::function_kind::decimal_range: {
        auto const* df = static_cast<decimal_function_expression const*>(expr);
        msg->set_int64_parameter(df->parameter());
        break;
      }
      case scalar_function_expression::function_kind::date_add_days: {
        auto const* shift = static_cast<date_add_days_expression const*>(expr);
        msg->set_int64_parameter(shift->days());
        break;
      }
      case scalar_function_expression::function_kind::regexp_replace: {
        auto const* rr = static_cast<regexp_replace_expression const*>(expr);
        msg->set_pattern(rr->pattern());
        msg->set_replacement(rr->replacement());
        msg->set_int64_parameter(rr->max_count());
        break;
      }
      case scalar_function_expression::function_kind::str_concat:
      case scalar_function_expression::function_kind::octet_length:
      case scalar_function_expression::function_kind::character_length:
      case scalar_function_expression::function_kind::lower:
        // No parameters besides the arguments.
        break;
      case scalar_function_expression::function_kind::st_geomfromwkb:
      case scalar_function_expression::function_kind::st_x:
      case scalar_function_expression::function_kind::st_y:
        // No parameters besides the geometry.
        break;
      case scalar_function_expression::function_kind::st_within:
      case scalar_function_expression::function_kind::st_intersects:
        // No parameters besides the point and the polygonal geometry.
        break;
      case scalar_function_expression::function_kind::date_diff_days:
        // F43e: no parameters besides the two DATEs.
        break;
      case scalar_function_expression::function_kind::ts_diff:
      case scalar_function_expression::function_kind::interval_avg:
      case scalar_function_expression::function_kind::interval_micros: {
        auto const* iv = static_cast<interval_function_expression const*>(expr);
        msg->set_int64_parameter(iv->part());
        break;
      }
      case scalar_function_expression::function_kind::margin_check: {
        auto const* check = static_cast<stddev_check_expression const*>(expr);
        msg->add_double_parameters(check->literal());
        msg->add_double_parameters(check->margin());
        break;
      }
      case scalar_function_expression::function_kind::tie_check:
        // No parameters besides the count.
        break;
      case scalar_function_expression::function_kind::st_polygon_dwithin: {
        auto const* pd = static_cast<spatial_polygon_dwithin_expression const*>(expr);
        msg->add_double_parameters(pd->limit());
        msg->add_double_parameters(static_cast<double>(pd->ring_ends().size()));
        for (auto const end : pd->ring_ends()) {
          msg->add_double_parameters(static_cast<double>(end));
        }
        for (auto const v : pd->x()) {
          msg->add_double_parameters(v);
        }
        for (auto const v : pd->y()) {
          msg->add_double_parameters(v);
        }
        break;
      }
      case scalar_function_expression::function_kind::st_distance:
      case scalar_function_expression::function_kind::st_dwithin: {
        auto const* sp = static_cast<spatial_point_expression const*>(expr);
        msg->add_double_parameters(sp->constant_x());
        msg->add_double_parameters(sp->constant_y());
        if (sp->fn_kind() == scalar_function_expression::function_kind::st_dwithin) {
          msg->add_double_parameters(sp->limit());
        }
        break;
      }
    }
  }

  void visit(subquery_expression const* expr) override
  {
    auto const* ip = static_cast<in_predicate_expression const*>(expr);
    auto* msg      = result.mutable_in_predicate();
    msg->set_relation_index(static_cast<int32_t>(ip->relation_index()));
    for (auto const* child : expr->children()) {
      *msg->add_needles() = serialize_expression(child);
    }
  }
};

}  // namespace

proto::Expression serialize_expression(expression const* expr)
{
  if (!expr) return {};
  serialize_expression_visitor visitor;
  expr->accept(visitor);
  return visitor.result;
}

}  // namespace gqe::rpc
