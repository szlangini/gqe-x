/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/expression/json_formatter.hpp>

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/is_null.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>

#include <cstdio>
#include <sstream>
#include <string>

gqe::expression_json_formatter::expression_json_formatter(std::ostream& out)
  : _out(out), _isFirst(true)
{
}

std::string gqe::expression_json_formatter::to_json(const gqe::expression& expression)
{
  std::stringstream ss;
  expression_json_formatter formatter(ss);
  expression.accept(formatter);
  return ss.str();
}

void gqe::expression_json_formatter::open()
{
  _out << "{";
  _isFirst = true;
}

void gqe::expression_json_formatter::close() const { _out << "}"; }

void gqe::expression_json_formatter::add_key_value_pair(
  const std::string_view key, const std::function<void()>& value_serialization_functor)
{
  if (!_isFirst) {
    _out << ",";
  } else {
    _isFirst = false;
  }
  _out << "\"" << key << "\":";
  value_serialization_functor();
}

void gqe::expression_json_formatter::add_key_value_pair(const std::string_view key,
                                                        const std::string_view value)
{
  // A JSON string (RFC 8259): quotes, backslashes and control characters escaped, so that
  // regexp patterns and replacements such as `\.` and `\1` stay valid JSON (Codex F21a r1).
  add_key_value_pair(key, [&] {
    _out << "\"";
    for (char const c : value) {
      auto const byte = static_cast<unsigned char>(c);
      if (c == '"' || c == '\\') {
        _out << '\\' << c;
      } else if (byte < 0x20) {
        constexpr char hex[] = "0123456789abcdef";
        _out << "\\u00" << hex[byte >> 4] << hex[byte & 0xf];
      } else {
        _out << c;
      }
    }
    _out << "\"";
  });
}

void gqe::expression_json_formatter::add_expression_type_key_value_pair(
  const std::string_view value)
{
  add_key_value_pair("expression_type", value);
}

void gqe::expression_json_formatter::add_literal_key_value_pair(const expression& expression,
                                                                const std::string_view value)
{
  open();
  add_expression_type_key_value_pair("literal(" + cudf::type_to_name(expression.data_type({})) +
                                     ")");
  add_key_value_pair("value", value);
  close();
}

void gqe::expression_json_formatter::visit(const gqe::binary_op_expression* expression)
{
  open();
  const std::function<const std::string()> type_to_string{[&expression]() -> std::string {
    switch (auto op = expression->binary_operator()) {
      case cudf::binary_operator::NULL_LOGICAL_AND: return "and_expression";
      case cudf::binary_operator::NULL_LOGICAL_OR: return "or_expression";
      case cudf::binary_operator::EQUAL: return "equal_expression";
      case cudf::binary_operator::NOT_EQUAL: return "not_equal_expression";
      case cudf::binary_operator::LESS: return "less_expression";
      case cudf::binary_operator::LESS_EQUAL: return "less_equal_expression";
      case cudf::binary_operator::GREATER: return "greater_expression";
      case cudf::binary_operator::GREATER_EQUAL: return "greater_equal_expression";
      default: return "unknown binary operator type: " + std::to_string(static_cast<int32_t>(op));
    }
  }};
  const auto children = expression->children();
  const auto lhs      = children[0];
  const auto rhs      = children[1];
  add_expression_type_key_value_pair(type_to_string());
  add_key_value_pair("lhs", [&] { lhs->accept(*this); });
  add_key_value_pair("rhs", [&] { rhs->accept(*this); });
  close();
}

void gqe::expression_json_formatter::visit(const column_reference_expression* expression)
{
  open();
  add_expression_type_key_value_pair("column_reference");
  add_key_value_pair("column_index", std::to_string(expression->column_idx()));
  close();
}

void gqe::expression_json_formatter::visit(const literal_expression<std::string>* expression)
{
  add_literal_key_value_pair(*expression, expression->value());
}

void gqe::expression_json_formatter::visit(const literal_expression<int32_t>* expression)
{
  add_literal_key_value_pair(*expression, std::to_string(expression->value()));
}

void gqe::expression_json_formatter::visit(const literal_expression<int64_t>* expression)
{
  add_literal_key_value_pair(*expression, std::to_string(expression->value()));
}

void gqe::expression_json_formatter::visit(const literal_expression<float>* expression)
{
  add_literal_key_value_pair(*expression, std::to_string(expression->value()));
}

void gqe::expression_json_formatter::visit(const literal_expression<bool>* expression)
{
  add_literal_key_value_pair(*expression, expression->value() ? "true" : "false");
}

void gqe::expression_json_formatter::visit(const literal_expression<int8_t>* expression)
{
  add_literal_key_value_pair(*expression, std::to_string(expression->value()));
}

void gqe::expression_json_formatter::visit(const literal_expression<cudf::timestamp_D>* expression)
{
  const std::time_t time_since_epoch =
    cuda::std::chrono::system_clock::to_time_t(expression->value());
  std::tm tm{};
  localtime_r(&time_since_epoch, &tm);
  std::stringstream ss;
  ss << std::put_time(&tm, "%Y-%m-%d");
  add_literal_key_value_pair(*expression, ss.str());
}

void gqe::expression_json_formatter::visit(const literal_expression<double>* expression)
{
  add_literal_key_value_pair(*expression, std::to_string(expression->value()));
}

void gqe::expression_json_formatter::visit(const literal_expression<numeric::decimal32>* expression)
{
  add_literal_key_value_pair(*expression, std::string(expression->value()));
}

void gqe::expression_json_formatter::visit(const literal_expression<numeric::decimal64>* expression)
{
  add_literal_key_value_pair(*expression, std::string(expression->value()));
}

void gqe::expression_json_formatter::visit(
  const literal_expression<numeric::decimal128>* expression)
{
  add_literal_key_value_pair(*expression, std::string(expression->value()));
}

void gqe::expression_json_formatter::visit(const scalar_function_expression* expression)
{
  open();
  switch (expression->fn_kind()) {
    case gqe::scalar_function_expression::function_kind::like: {
      const auto like_expression = dynamic_cast<const gqe::like_expression*>(expression);
      add_expression_type_key_value_pair("like_expression");
      add_key_value_pair("pattern", like_expression->pattern());
      add_key_value_pair("escape_character", like_expression->escape_character());
      add_key_value_pair("ignore_case", std::to_string(like_expression->ignore_case()));
    } break;
    case gqe::scalar_function_expression::function_kind::datepart: {
      const auto datepart_expression = dynamic_cast<const gqe::datepart_expression*>(expression);
      add_expression_type_key_value_pair("datepart_expression");
      add_key_value_pair("component",
                         std::to_string(static_cast<uint8_t>(datepart_expression->component())));
      add_key_value_pair("sunday_zero", std::to_string(datepart_expression->sunday_zero()));
      add_key_value_pair("iso_week", std::to_string(datepart_expression->iso_week()));
    } break;
    case gqe::scalar_function_expression::function_kind::round: {
      const auto round_expression = dynamic_cast<const gqe::round_expression*>(expression);
      add_expression_type_key_value_pair("round_expression");
      add_key_value_pair("decimal_places", std::to_string(round_expression->decimal_places()));
    } break;
    case gqe::scalar_function_expression::function_kind::substr: {
      const auto substr_expression = dynamic_cast<const gqe::substr_expression*>(expression);
      add_expression_type_key_value_pair("substr_expression");
      add_key_value_pair("start", std::to_string(substr_expression->start()));
      add_key_value_pair("length", std::to_string(substr_expression->length()));
    } break;
    case gqe::scalar_function_expression::function_kind::str_concat:
      add_expression_type_key_value_pair("str_concat_expression");
      break;
    case gqe::scalar_function_expression::function_kind::octet_length:
      add_expression_type_key_value_pair("octet_length_expression");
      break;
    case gqe::scalar_function_expression::function_kind::character_length:
      add_expression_type_key_value_pair("character_length_expression");
      break;
    case gqe::scalar_function_expression::function_kind::lower:
      add_expression_type_key_value_pair("lower_expression");
      break;
    case gqe::scalar_function_expression::function_kind::regexp_replace: {
      const auto regexp_expression =
        dynamic_cast<const gqe::regexp_replace_expression*>(expression);
      add_expression_type_key_value_pair("regexp_replace_expression");
      add_key_value_pair("pattern", regexp_expression->pattern());
      add_key_value_pair("replacement", regexp_expression->replacement());
      add_key_value_pair("max_count", std::to_string(regexp_expression->max_count()));
    } break;
    case gqe::scalar_function_expression::function_kind::date_add_days: {
      const auto shift = dynamic_cast<const gqe::date_add_days_expression*>(expression);
      add_expression_type_key_value_pair("date_add_days_expression");
      add_key_value_pair("days", std::to_string(shift->days()));
    } break;
    case gqe::scalar_function_expression::function_kind::decimal_scale:
    case gqe::scalar_function_expression::function_kind::decimal_unscale:
    case gqe::scalar_function_expression::function_kind::decimal_checked_sum:
    case gqe::scalar_function_expression::function_kind::decimal_avg:
    case gqe::scalar_function_expression::function_kind::decimal_range: {
      using kind = gqe::scalar_function_expression::function_kind;
      const auto decimal_expression =
        dynamic_cast<const gqe::decimal_function_expression*>(expression);
      add_expression_type_key_value_pair(
        expression->fn_kind() == kind::decimal_scale     ? "decimal_scale_expression"
        : expression->fn_kind() == kind::decimal_unscale ? "decimal_unscale_expression"
        : expression->fn_kind() == kind::decimal_avg     ? "decimal_avg_expression"
        : expression->fn_kind() == kind::decimal_range   ? "decimal_range_expression"
                                                         : "decimal_checked_sum_expression");
      add_key_value_pair("parameter", std::to_string(decimal_expression->parameter()));
    } break;
    case gqe::scalar_function_expression::function_kind::st_geomfromwkb:
    case gqe::scalar_function_expression::function_kind::st_x:
    case gqe::scalar_function_expression::function_kind::st_y:
    case gqe::scalar_function_expression::function_kind::st_distance:
    case gqe::scalar_function_expression::function_kind::st_dwithin: {
      using kind = gqe::scalar_function_expression::function_kind;
      const auto spatial_expression =
        dynamic_cast<const gqe::spatial_point_expression*>(expression);
      add_expression_type_key_value_pair(
        expression->fn_kind() == kind::st_geomfromwkb ? "st_geomfromwkb_expression"
        : expression->fn_kind() == kind::st_x         ? "st_x_expression"
        : expression->fn_kind() == kind::st_y         ? "st_y_expression"
        : expression->fn_kind() == kind::st_distance  ? "st_distance_expression"
                                                      : "st_dwithin_expression");
      if (spatial_expression->has_constant()) {
        auto const number = [](double value) {
          char text[32];
          std::snprintf(text, sizeof(text), "%.17g", value);
          return std::string(text);
        };
        add_key_value_pair("constant_x", number(spatial_expression->constant_x()));
        add_key_value_pair("constant_y", number(spatial_expression->constant_y()));
        if (expression->fn_kind() == kind::st_dwithin) {
          add_key_value_pair("limit", number(spatial_expression->limit()));
        }
      }
    } break;
    case gqe::scalar_function_expression::function_kind::st_within:
      add_expression_type_key_value_pair("st_within_expression");
      break;
    case gqe::scalar_function_expression::function_kind::st_intersects:
      add_expression_type_key_value_pair("st_intersects_expression");
      break;
    case gqe::scalar_function_expression::function_kind::ts_diff:
    case gqe::scalar_function_expression::function_kind::interval_avg:
    case gqe::scalar_function_expression::function_kind::interval_micros: {
      using kind = gqe::scalar_function_expression::function_kind;
      add_expression_type_key_value_pair(
        expression->fn_kind() == kind::ts_diff        ? "ts_diff_expression"
        : expression->fn_kind() == kind::interval_avg ? "interval_avg_expression"
                                                      : "interval_micros_expression");
      if (expression->fn_kind() == kind::ts_diff) {
        auto const* interval = dynamic_cast<gqe::interval_function_expression const*>(expression);
        if (interval != nullptr) { add_key_value_pair("part", std::to_string(interval->part())); }
      }
    } break;
    case gqe::scalar_function_expression::function_kind::date_diff_days:
      add_expression_type_key_value_pair("date_diff_days_expression");
      break;
    case gqe::scalar_function_expression::function_kind::st_polygon_dwithin:
      add_expression_type_key_value_pair("st_polygon_dwithin_expression");
      add_key_value_pair("polygon", expression->to_string());
      break;
    case gqe::scalar_function_expression::function_kind::margin_check:
    case gqe::scalar_function_expression::function_kind::tie_check:
      add_expression_type_key_value_pair(
        expression->fn_kind() == gqe::scalar_function_expression::function_kind::margin_check
          ? "margin_check_expression"
          : "tie_check_expression");
      add_key_value_pair("check", expression->to_string());
      break;
    default: expression_visitor::visit(expression);
  }
  const auto children = expression->children();
  add_key_value_pair("child", [&] { children[0]->accept(*this); });
  // Further arguments (str_concat) follow as child1, child2, ...
  for (std::size_t i = 1; i < children.size(); ++i) {
    add_key_value_pair("child" + std::to_string(i), [&] { children[i]->accept(*this); });
  }
  close();
}

void gqe::expression_json_formatter::visit(const unary_op_expression* expression)
{
  open();
  const std::function<const std::string()> type_to_string{[&expression]() -> std::string {
    switch (const auto op = expression->unary_operator()) {
      case cudf::unary_operator::NOT: return "not_expression";
      case cudf::unary_operator::ABS: return "abs_expression";
      case cudf::unary_operator::LOG: return "ln_expression";
      case cudf::unary_operator::SQRT: return "stddev_sqrt_expression";
      default: return "unknown unary operator type: " + std::to_string(static_cast<int32_t>(op));
    }
  }};
  const auto child = expression->children()[0];
  add_expression_type_key_value_pair(type_to_string());
  add_key_value_pair("child", [&] { child->accept(*this); });
  close();
}

void gqe::expression_json_formatter::visit(const subquery_expression* expression)
{
  open();
  const std::function<const std::string()> type_to_string{[&expression]() -> std::string {
    switch (const auto type = expression->subquery_type()) {
      case gqe::subquery_expression::subquery_type_type::in_predicate: return "in_predicate";
      default: return "unknown subquery type: " + std::to_string(static_cast<int32_t>(type));
    }
  }};
  add_expression_type_key_value_pair(type_to_string());
  add_key_value_pair("relation_index", std::to_string(expression->relation_index()));
  add_key_value_pair("children", [&] {
    _out << "[";
    const auto& children = expression->children();
    std::for_each(children.begin(), children.end() - 1, [&](const auto& child) {
      child->accept(*this);
      _out << ",";
    });
    children.back()->accept(*this);
    _out << "]";
  });
  close();
}

void gqe::expression_json_formatter::visit(const if_then_else_expression* expression)
{
  open();
  const auto& children = expression->children();
  const auto if_expr   = children[0];
  const auto then_expr = children[1];
  const auto else_expr = children[2];
  add_expression_type_key_value_pair("if_then_else_expression");
  add_key_value_pair("if_expr", [&]() { if_expr->accept(*this); });
  add_key_value_pair("then_expr", [&]() { then_expr->accept(*this); });
  add_key_value_pair("else_expr", [&]() { else_expr->accept(*this); });
  close();
}

void gqe::expression_json_formatter::visit(const cast_expression* expression)
{
  open();
  add_expression_type_key_value_pair("cast_expression");
  add_key_value_pair("out_type", cudf::type_to_name(expression->out_type()));
  add_key_value_pair("child", [&] { expression->children().front()->accept(*this); });
  close();
}

void gqe::expression_json_formatter::visit(const is_null_expression* expression)
{
  open();
  add_expression_type_key_value_pair("is_null_expression");
  add_key_value_pair("child", [&] { expression->children().front()->accept(*this); });
  close();
}
