/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/expression/scalar_function.hpp>

#include <gqe/utility/helpers.hpp>

#include <optional>
#include <string_view>
#include <utility>

namespace {
/**
 * @brief Return the string representation of datetime `component`
 */
std::string datetime_component_str(cudf::datetime::datetime_component component)
{
  std::string s;
  switch (component) {
    case cudf::datetime::datetime_component::YEAR: s = "YEAR"; break;
    case cudf::datetime::datetime_component::MONTH: s = "MONTH"; break;
    case cudf::datetime::datetime_component::DAY: s = "DAY"; break;
    case cudf::datetime::datetime_component::WEEKDAY: s = "WEEKDAY"; break;
    case cudf::datetime::datetime_component::HOUR: s = "HOUR"; break;
    case cudf::datetime::datetime_component::MINUTE: s = "MINUTE"; break;
    case cudf::datetime::datetime_component::SECOND: s = "SECOND"; break;
    case cudf::datetime::datetime_component::MILLISECOND: s = "MILLISECOND"; break;
    case cudf::datetime::datetime_component::MICROSECOND: s = "MICROSECOND"; break;
    case cudf::datetime::datetime_component::NANOSECOND: s = "NANOSECOND"; break;
  }
  return s;
}
}  // namespace

[[nodiscard]] std::string gqe::datepart_expression::to_string() const noexcept
{
  auto child_exprs = children();
  assert(child_exprs.size() == 1);
  return "date_part(" + child_exprs[0]->to_string() + ", " + datetime_component_str(_component) +
         ")";
}

[[nodiscard]] std::string gqe::like_expression::to_string() const noexcept
{
  auto child_exprs = children();
  assert(child_exprs.size() == 1);
  std::string fn_name = _ignore_case ? "ilike" : "like";
  return fn_name + "(" + child_exprs[0]->to_string() + ", '" + _pattern + "', '" +
         _escape_character + "')";
}

bool gqe::datepart_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto other_datepart_expr = dynamic_cast<const datepart_expression&>(other);
  // Compare attributes
  if (this->fn_kind() != other_datepart_expr.fn_kind() ||
      this->component() != other_datepart_expr.component()) {
    return false;
  }
  // Recuresively compare children
  return utility::compare_pointer_vectors(this->children(), other_datepart_expr.children());
}

bool gqe::like_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto other_like_expr = dynamic_cast<const like_expression&>(other);
  // Compare attributes
  if (this->pattern() != other_like_expr.pattern() ||
      this->escape_character() != other_like_expr.escape_character() ||
      this->ignore_case() != other_like_expr.ignore_case()) {
    return false;
  }
  // Recuresively compare children
  return utility::compare_pointer_vectors(this->children(), other_like_expr.children());
}

bool gqe::round_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto other_round_expr = dynamic_cast<const round_expression&>(other);
  // Compare attributes
  if (this->decimal_places() != other_round_expr.decimal_places()) { return false; }
  // Recuresively compare children
  return utility::compare_pointer_vectors(this->children(), other_round_expr.children());
}

bool gqe::decimal_function_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_decimal = dynamic_cast<const decimal_function_expression*>(&other);
  if (other_decimal == nullptr || this->fn_kind() != other_decimal->fn_kind() ||
      this->parameter() != other_decimal->parameter()) {
    return false;
  }
  return utility::compare_pointer_vectors(this->children(), other_decimal->children());
}

bool gqe::substr_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto other_substr_expr = dynamic_cast<const substr_expression&>(other);
  // Compare attributes
  if (this->start() != other_substr_expr.start() || this->length() != other_substr_expr.length()) {
    return false;
  }
  // Recuresively compare children
  return utility::compare_pointer_vectors(this->children(), other_substr_expr.children());
}

bool gqe::str_concat_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_function = dynamic_cast<const scalar_function_expression*>(&other);
  if (other_function == nullptr || other_function->fn_kind() != fn_kind()) { return false; }
  return utility::compare_pointer_vectors(this->children(), other.children());
}

bool gqe::string_length_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_function = dynamic_cast<const scalar_function_expression*>(&other);
  if (other_function == nullptr || other_function->fn_kind() != fn_kind()) { return false; }
  return utility::compare_pointer_vectors(this->children(), other.children());
}

namespace {

/**
 * @brief F21a: the grammar of gqe-cli's `regexp.rs` over cuDF's syntax (the final RE2 `$` is
 * `\Z`). A recursive descent over the pattern bytes; `groups` records per capture group whether
 * it has a quantifier.
 */
class regexp_grammar {
 public:
  explicit regexp_grammar(std::string const& pattern) : _p(pattern) {}

  /** @brief Whether the pattern is in the grammar and cannot match the empty string. */
  bool check()
  {
    if (_p.empty()) { return false; }
    for (unsigned char c : _p) {
      if (c < 0x20 || c > 0x7e) { return false; }
    }
    if (_p[0] == '^') { ++_i; }
    auto const nullable = sequence(false);
    return nullable.has_value() && !*nullable && _i == _p.size();
  }

  [[nodiscard]] bool anchored() const noexcept { return !_p.empty() && _p[0] == '^'; }
  [[nodiscard]] std::vector<bool> const& groups() const noexcept { return _groups; }

 private:
  static bool is_special(char c) noexcept
  {
    return std::string_view{"\\.^$|?*+()[]{}<>"}.find(c) != std::string_view::npos;
  }
  static bool is_escapable(char c) noexcept
  {
    return std::string_view{".\\^$|?*+()[]{}/-"}.find(c) != std::string_view::npos;
  }
  [[nodiscard]] int peek(std::size_t ahead = 0) const noexcept
  {
    return _i + ahead < _p.size() ? static_cast<unsigned char>(_p[_i + ahead]) : -1;
  }

  // A sequence up to the end, a `)` of a group or the final `\Z`; whether it can match empty.
  std::optional<bool> sequence(bool in_group)
  {
    bool nullable = true;
    int items     = 0;
    while (peek() >= 0) {
      if (peek() == ')') {
        if (!in_group) { return std::nullopt; }
        break;
      }
      if (peek() == '\\' && peek(1) == 'Z') {
        // `\Z` only as the last two characters, outside a group.
        if (in_group || _i + 2 != _p.size()) { return std::nullopt; }
        _i += 2;
        break;
      }
      auto const atom_result = atom(in_group);
      if (!atom_result.has_value()) { return std::nullopt; }
      auto const [atom_nullable, group] = *atom_result;
      int quantifier                    = -1;
      if (peek() == '*' || peek() == '+' || peek() == '?') {
        quantifier = peek();
        ++_i;
        if (peek() == '*' || peek() == '+' || peek() == '?' || peek() == '{') {
          return std::nullopt;
        }
      } else if (peek() == '{') {
        return std::nullopt;
      }
      if (group >= 0 && quantifier >= 0) { _groups[static_cast<std::size_t>(group)] = true; }
      nullable = nullable && (atom_nullable || quantifier == '*' || quantifier == '?');
      ++items;
    }
    if (in_group && items == 0) { return std::nullopt; }
    return nullable;
  }

  // One atom: whether it can match empty, and its capture group (-1: none).
  std::optional<std::pair<bool, int>> atom(bool in_group)
  {
    auto const c = peek();
    ++_i;
    switch (c) {
      case '(': {
        if (in_group) { return std::nullopt; }
        int group = -1;
        if (peek() == '?' && peek(1) == ':') {
          _i += 2;
        } else {
          _groups.push_back(false);
          group = static_cast<int>(_groups.size()) - 1;
        }
        auto const nullable = sequence(true);
        if (!nullable.has_value() || peek() != ')') { return std::nullopt; }
        ++_i;
        return std::pair{*nullable, group};
      }
      case '[':
        if (!cls()) { return std::nullopt; }
        return std::pair{false, -1};
      case '.': return std::pair{false, -1};
      case '\\': {
        auto const escaped = peek();
        ++_i;
        if (escaped < 0 || !is_escapable(static_cast<char>(escaped))) { return std::nullopt; }
        return std::pair{false, -1};
      }
      default:
        if (is_special(static_cast<char>(c))) { return std::nullopt; }
        return std::pair{false, -1};
    }
  }

  // A class after its `[`, up to and including its `]`.
  bool cls()
  {
    if (peek() == '^') { ++_i; }
    int members = 0;
    while (true) {
      auto const c = peek();
      if (c < 0) { return false; }
      ++_i;
      if (c == ']' && members > 0) { return true; }
      if (c == '[' || c == ']' || c == '\\') { return false; }
      if (c == '-') {
        if (members > 0 && peek() != ']') { return false; }
      } else if (peek() == '-' && peek(1) != ']') {
        auto const high = peek(1);
        if (high < 0 || high == '[' || high == ']' || high == '\\' || high == '-' || high < c) {
          return false;
        }
        _i += 2;
      }
      ++members;
    }
  }

  std::string const& _p;
  std::size_t _i = 0;
  std::vector<bool> _groups;
};

}  // namespace

gqe::regexp_replace_expression::regexp_replace_expression(std::shared_ptr<expression> input,
                                                          std::string pattern,
                                                          std::string replacement,
                                                          std::int64_t max_count)
  : scalar_function_expression(function_kind::regexp_replace, {std::move(input)}),
    _pattern(std::move(pattern)),
    _replacement(std::move(replacement)),
    _max_count(max_count)
{
  if (children().empty() || children()[0] == nullptr) {
    throw std::invalid_argument("regexp_replace_expression: null input");
  }
  regexp_grammar grammar(_pattern);
  bool valid = grammar.check() && (_max_count == -1 || (_max_count == 1 && grammar.anchored()));
  if (valid && _replacement.find_first_of("\\$") != std::string::npos) {
    auto const& groups = grammar.groups();
    auto const n = _replacement.size() == 2 && _replacement[0] == '\\' && _replacement[1] >= '1' &&
                       _replacement[1] <= '9'
                     ? static_cast<std::size_t>(_replacement[1] - '0')
                     : std::size_t{0};
    valid        = n >= 1 && n <= groups.size() && !groups[n - 1];
  }
  if (!valid) {
    throw std::invalid_argument(
      "GQE supports regexp_replace only for the patterns of its closed grammar (F21a), not '" +
      _pattern + "' with '" + _replacement + "' and max_count " + std::to_string(_max_count));
  }
}

[[nodiscard]] std::string gqe::regexp_replace_expression::to_string() const noexcept
{
  auto child_exprs = children();
  assert(child_exprs.size() == 1);
  return "regexp_replace(" + child_exprs[0]->to_string() + ", '" + _pattern + "', '" +
         _replacement + "', " + std::to_string(_max_count) + ")";
}

bool gqe::regexp_replace_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_regexp = dynamic_cast<const regexp_replace_expression*>(&other);
  if (other_regexp == nullptr || other_regexp->pattern() != _pattern ||
      other_regexp->replacement() != _replacement || other_regexp->max_count() != _max_count) {
    return false;
  }
  return utility::compare_pointer_vectors(this->children(), other_regexp->children());
}
