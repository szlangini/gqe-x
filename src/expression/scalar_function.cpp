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

#include <bit>
#include <bitset>
#include <cstdint>
#include <cstdio>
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

bool gqe::date_add_days_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_shift = dynamic_cast<const date_add_days_expression*>(&other);
  if (other_shift == nullptr || this->days() != other_shift->days()) { return false; }
  return utility::compare_pointer_vectors(this->children(), other_shift->children());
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
 * @brief F21a: the grammar of gqe-cli's `regexp.rs` (r2) over cuDF's syntax (the final RE2 `$` is
 * `\Z`). A recursive descent over the pattern bytes into a flat list of atoms with quantifiers;
 * `groups` records per capture group whether it can match the empty string.
 *
 * Codex F21a r1: no quantified groups, at most 128 bytes, and deterministic: no quantified atom
 * shares a code point with what can follow it (the atoms up to the first one that cannot match
 * the empty string). Then every input character decides whether a quantifier repeats or the
 * pattern continues, a start position has one path, and RE2's leftmost-first (greedy) match is
 * cuDF's match.
 */
class regexp_grammar {
 public:
  static constexpr std::size_t max_pattern_bytes = 128;

  explicit regexp_grammar(std::string const& pattern) : _p(pattern) {}

  /** @brief Whether the pattern is in the grammar and cannot match the empty string. */
  bool check()
  {
    if (_p.empty() || _p.size() > max_pattern_bytes) { return false; }
    for (unsigned char c : _p) {
      if (c < 0x20 || c > 0x7e) { return false; }
    }
    if (_p[0] == '^') { ++_i; }
    auto const nullable = sequence(false);
    return nullable.has_value() && !*nullable && _i == _p.size() && deterministic();
  }

  [[nodiscard]] bool anchored() const noexcept { return !_p.empty() && _p[0] == '^'; }
  [[nodiscard]] std::vector<bool> const& groups() const noexcept { return _groups; }

 private:
  /** @brief The code points of an atom: ASCII ones by bit, all non-ASCII ones or none. */
  struct char_set {
    std::bitset<128> ascii;
    bool non_ascii = false;

    void add(unsigned char c) { ascii.set(c); }
    [[nodiscard]] bool overlaps(char_set const& other) const
    {
      return (ascii & other.ascii).any() || (non_ascii && other.non_ascii);
    }
    void unite(char_set const& other)
    {
      ascii |= other.ascii;
      non_ascii = non_ascii || other.non_ascii;
    }
    [[nodiscard]] char_set complement() const { return char_set{~ascii, true}; }
  };

  struct item {
    char_set set;
    int quantifier = -1;
    [[nodiscard]] bool nullable() const noexcept { return quantifier == '*' || quantifier == '?'; }
  };

  static bool is_special(char c) noexcept
  {
    return std::string_view{"\\.^$|?*+()[]{}<>"}.find(c) != std::string_view::npos;
  }
  static bool is_escapable(char c) noexcept
  {
    return std::string_view{".\\^$|?*+()[]{}/-"}.find(c) != std::string_view::npos;
  }
  static bool is_quantifier_or_brace(int c) noexcept
  {
    return c == '*' || c == '+' || c == '?' || c == '{';
  }
  [[nodiscard]] int peek(std::size_t ahead = 0) const noexcept
  {
    return _i + ahead < _p.size() ? static_cast<unsigned char>(_p[_i + ahead]) : -1;
  }

  // The items up to the end, a `)` of a group or the final `\Z`; whether they can all match empty.
  std::optional<bool> sequence(bool in_group)
  {
    bool nullable = true;
    int count     = 0;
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
      if (peek() == '(') {
        if (in_group) { return std::nullopt; }
        ++_i;
        int group = -1;
        if (peek() == '?' && peek(1) == ':') {
          _i += 2;
        } else {
          _groups.push_back(false);
          group = static_cast<int>(_groups.size()) - 1;
        }
        auto const group_nullable = sequence(true);
        if (!group_nullable.has_value() || peek() != ')') { return std::nullopt; }
        ++_i;
        // No quantified groups: their repetitions can be ambiguous (Codex F21a r1).
        if (is_quantifier_or_brace(peek())) { return std::nullopt; }
        if (group >= 0) { _groups[static_cast<std::size_t>(group)] = *group_nullable; }
        nullable = nullable && *group_nullable;
      } else {
        auto const set = atom();
        if (!set.has_value()) { return std::nullopt; }
        item next{*set};
        if (peek() == '*' || peek() == '+' || peek() == '?') {
          next.quantifier = peek();
          ++_i;
        }
        if (is_quantifier_or_brace(peek())) { return std::nullopt; }
        nullable = nullable && next.nullable();
        _items.push_back(next);
      }
      ++count;
    }
    if (in_group && count == 0) { return std::nullopt; }
    return nullable;
  }

  // One atom: a literal, an escaped character, `.` or a class.
  std::optional<char_set> atom()
  {
    auto const c = peek();
    ++_i;
    char_set set;
    switch (c) {
      case '[': return cls();
      case '.':
        // Every code point but `\n`.
        set.add('\n');
        return set.complement();
      case '\\': {
        auto const escaped = peek();
        ++_i;
        if (escaped < 0 || !is_escapable(static_cast<char>(escaped))) { return std::nullopt; }
        set.add(static_cast<unsigned char>(escaped));
        return set;
      }
      default:
        if (c < 0 || is_special(static_cast<char>(c))) { return std::nullopt; }
        set.add(static_cast<unsigned char>(c));
        return set;
    }
  }

  // A class after its `[`, up to and including its `]`.
  std::optional<char_set> cls()
  {
    bool const negated = peek() == '^';
    if (negated) { ++_i; }
    char_set set;
    int members = 0;
    while (true) {
      auto const c = peek();
      if (c < 0) { return std::nullopt; }
      ++_i;
      if (c == ']' && members > 0) { return negated ? set.complement() : set; }
      if (c == '[' || c == ']' || c == '\\') { return std::nullopt; }
      if (c == '-') {
        if (members > 0 && peek() != ']') { return std::nullopt; }
        set.add('-');
      } else {
        auto high = c;
        if (peek() == '-' && peek(1) != ']') {
          high = peek(1);
          if (high < 0 || high == '[' || high == ']' || high == '\\' || high == '-' || high < c) {
            return std::nullopt;
          }
          _i += 2;
        }
        for (auto b = c; b <= high; ++b) {
          set.add(static_cast<unsigned char>(b));
        }
      }
      ++members;
    }
  }

  // No quantified atom overlaps what can follow it.
  [[nodiscard]] bool deterministic() const
  {
    for (std::size_t i = 0; i < _items.size(); ++i) {
      if (_items[i].quantifier < 0) { continue; }
      char_set follow;
      for (std::size_t j = i + 1; j < _items.size(); ++j) {
        follow.unite(_items[j].set);
        if (!_items[j].nullable()) { break; }
      }
      if (_items[i].set.overlaps(follow)) { return false; }
    }
    return true;
  }

  std::string const& _p;
  std::size_t _i = 0;
  std::vector<item> _items;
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

gqe::spatial_point_expression::spatial_point_expression(function_kind fn_kind,
                                                        std::shared_ptr<expression> geometry,
                                                        double constant_x,
                                                        double constant_y,
                                                        double limit)
  : scalar_function_expression(fn_kind, {std::move(geometry)}),
    _constant_x(constant_x),
    _constant_y(constant_y),
    _limit(limit)
{
  if (fn_kind != function_kind::st_geomfromwkb && fn_kind != function_kind::st_x &&
      fn_kind != function_kind::st_y && fn_kind != function_kind::st_distance &&
      fn_kind != function_kind::st_dwithin) {
    throw std::invalid_argument("spatial_point_expression: not a spatial function kind");
  }
  if (children()[0] == nullptr) {
    throw std::invalid_argument("spatial_point_expression: null geometry");
  }
  if (!has_constant()) {
    _constant_x = 0.0;
    _constant_y = 0.0;
  }
  if (fn_kind != function_kind::st_dwithin) { _limit = 0.0; }
}

namespace {

/** @brief `value` with 17 significant digits (round trip), "nan" for NaN. */
std::string spatial_number(double value)
{
  char text[32];
  std::snprintf(text, sizeof(text), "%.17g", value);
  return text;
}

}  // namespace

[[nodiscard]] std::string gqe::spatial_point_expression::to_string() const noexcept
{
  auto const* geometry = children()[0];
  switch (fn_kind()) {
    case function_kind::st_geomfromwkb: return "st_geomfromwkb(" + geometry->to_string() + ")";
    case function_kind::st_x: return "st_x(" + geometry->to_string() + ")";
    case function_kind::st_y: return "st_y(" + geometry->to_string() + ")";
    default: break;
  }
  std::string const point = "POINT (" + spatial_number(_constant_x) + " " +
                            spatial_number(_constant_y) + ")";
  if (fn_kind() == function_kind::st_distance) {
    return "st_distance(" + geometry->to_string() + ", " + point + ")";
  }
  return "st_dwithin(" + geometry->to_string() + ", " + point + ", " + spatial_number(_limit) +
         ")";
}

bool gqe::spatial_point_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_spatial = dynamic_cast<const spatial_point_expression*>(&other);
  // The constants bit for bit (NaN coordinates of POINT EMPTY are equal to themselves).
  auto const bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  if (other_spatial == nullptr || other_spatial->fn_kind() != fn_kind() ||
      bits(other_spatial->constant_x()) != bits(_constant_x) ||
      bits(other_spatial->constant_y()) != bits(_constant_y) ||
      bits(other_spatial->limit()) != bits(_limit)) {
    return false;
  }
  return utility::compare_pointer_vectors(this->children(), other_spatial->children());
}

gqe::spatial_predicate_expression::spatial_predicate_expression(
  function_kind fn_kind, std::shared_ptr<expression> point, std::shared_ptr<expression> polygonal)
  : scalar_function_expression(fn_kind, {std::move(point), std::move(polygonal)})
{
  if (fn_kind != function_kind::st_within && fn_kind != function_kind::st_intersects) {
    throw std::invalid_argument("spatial_predicate_expression: not a spatial predicate kind");
  }
  if (children()[0] == nullptr || children()[1] == nullptr) {
    throw std::invalid_argument("spatial_predicate_expression: null geometry");
  }
}

[[nodiscard]] std::string gqe::spatial_predicate_expression::to_string() const noexcept
{
  std::string const name = fn_kind() == function_kind::st_within ? "st_within" : "st_intersects";
  return name + "(" + children()[0]->to_string() + ", " + children()[1]->to_string() + ")";
}

bool gqe::spatial_predicate_expression::operator==(const expression& other) const
{
  if (this->type() != other.type()) { return false; }
  auto const* other_spatial = dynamic_cast<const spatial_predicate_expression*>(&other);
  if (other_spatial == nullptr || other_spatial->fn_kind() != fn_kind()) { return false; }
  return utility::compare_pointer_vectors(this->children(), other_spatial->children());
}
