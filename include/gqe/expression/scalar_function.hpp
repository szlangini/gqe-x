/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights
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

#pragma once

#include <gqe/expression/expression.hpp>
#include <gqe/logical/utility.hpp>

#include <cudf/datetime.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gqe {

/**
 * @brief Scalar function expressions are created from Substrait ScalarFunction expressions
 *
 * @note The consumer will check whether the function name can be mapped to a
 * `gqe::scalar_function_expression::function_kind`. If so, it will translate the Substrait
 * `ScalarFunction` expression into `gqe::scalar_function_expression`. Otherwise, it will check if
 * the Substrait `ScalarFunction` can be mapped to a cudf binary or unary op. If so, it will be
 * parsed into `gqe::binary_op_expression`s or `gqe::unary_op_expression`s (`TODO`. Tracked in
 * https://gitlab-master.nvidia.com/Devtech-Compute/gqe/-/issues/60). If not, the consumer will
 * throw an exception.
 */
class scalar_function_expression : public expression {
 public:
  enum class function_kind {
    // date_part(input, component): return the `component` part of timestamp `input`. For example
    // date_part(timestamp_D(2023-02-04), "year") returns 2023
    datepart,
    // like(input, pattern, escape_character, ignore_case): returns a boolean column identifying
    // rows which match the given pattern
    like,
    // substr(size_type start, size_type length): returns a substring of input starting from the
    // character at the `start` index to `start+length-1`
    substr,
    // round(input, decimal_places): rounds the input to the specified number of decimal places
    round,
    // str_concat(a, b, ...): concatenation of the strings, NULL if any argument is NULL (SQL `||`)
    str_concat,
    // octet_length(input): the number of bytes of each string (DuckDB `strlen`)
    octet_length,
    // character_length(input): the number of UTF-8 characters (code points) of each string
    character_length,
    // F16 (gqe-cli `decimal.rs`): exact DECIMAL keys as scaled INT64 integers.
    // decimal_scale(x, s): the INT64 round(x * 10^s) of a FLOAT64 stored DECIMAL of scale s
    decimal_scale,
    // decimal_unscale(k, s): the FLOAT64 k / 10^s; fails if |k| > 2^53
    decimal_unscale,
    // decimal_checked_sum(sum, count, limit): the INT64 sum; fails if a count exceeds limit
    decimal_checked_sum,
    // F21a (gqe-cli `regexp.rs`): regexp_replace(input, pattern, replacement, max_count) of the
    // closed grammar, `pattern` in cuDF's syntax; every match (-1) or the first (1)
    regexp_replace,
    // F22a: decimal_avg(sum, count, s): DuckDB's AVG of a DECIMAL of scale s, the FLOAT64
    // (double)((long double)sum / (long double)(count * 10^s)) of the x87 80-bit format (64-bit
    // significand, then rounded to 53 bits); fails if |sum| > 2^62 or count * 10^s is not in
    // [1, 2^53) for a non-NULL sum
    decimal_avg,
    // F22a: decimal_range(k, limit): the INT64 k; fails if |k| >= limit (the precision of a
    // DuckDB CAST to DECIMAL(p, t) of a value of scale s: limit = 10^(p - t + s))
    decimal_range,
    // F33 (gqe-cli `date_days.rs`): date_add_days(d, n): DuckDB's DATE + INTEGER, the DATE
    // (TIMESTAMP_DAYS) d + n days; fails ("Date out of range") if d or the result is outside
    // DuckDB's finite DATE range (days +-2147483646)
    date_add_days,
    // Spatial S0/S1 (gqe-cli `spatial.rs`): DuckDB spatial's point functions over a geometry
    // carried as the STRING rule-L3 text of a 2D POINT's WKB (`spatial_point_expression`).
    // st_geomfromwkb(g): g, checked; st_x(g), st_y(g): FLOAT64, NULL for POINT EMPTY
    st_geomfromwkb,
    st_x,
    st_y,
    // st_distance(g, c): FLOAT64 distance to the constant point c
    st_distance,
    // st_dwithin(g, c, r): BOOL8 st_distance(g, c) <= r for the constant point c and distance r
    st_dwithin,
    // Spatial S2 (gqe-cli `spatial.rs`): st_within(p, g), st_intersects(p, g): BOOL8 DuckDB
    // ST_Within / ST_Intersects of a 2D POINT p and a POLYGON or MULTIPOLYGON g, both STRING
    // rule-L3 texts (`spatial_predicate_expression`)
    st_within,
    st_intersects,
    // Spatial T (gqe-cli `intervals.rs`, `interval_function_expression`): DuckDB's INTERVAL of
    // TIMESTAMP - TIMESTAMP and its AVG, carried as the INT64 order encoding E.
    // ts_diff(a, b; part): INT64 part of a - b of two INT64 (rule L2) microsecond columns: the days,
    // the micros, the positive days, the negative days or E; fails as DuckDB if a - b overflows
    ts_diff,
    // interval_avg(p, n, u, count): INT64 E of DuckDB's AVG of the differences of a group from the
    // sums of their positive days, negative days and micros and their count; NULL for count 0
    interval_avg,
    // interval_micros(e): DURATION_MICROSECONDS Interval::GetMicro of E (DuckDB's client value)
    interval_micros,
    // Spatial S2b (gqe-cli `spatial.rs`, `spatial_polygon_dwithin_expression`):
    // st_polygon_dwithin(g; polygon, r): BOOL8 DuckDB ST_DWithin of a 2D POINT g (STRING rule-L3
    // text) and a constant POLYGON with the constant distance r
    st_polygon_dwithin,
    // F43c (gqe-cli `stddev_checks.rs`, `stddev_check_expression`): the run-time checks that
    // confine a STDDEV-derived DOUBLE value, which can differ from DuckDB's in its last bits.
    // margin_check(x, n, mean, sd; c, m): FLOAT64 x; fails if a non-NULL x is NaN or
    // |x - c| <= m * |c|, or if the error bound of its group (n rows, mean, sd) exceeds m / 2
    margin_check,
    // tie_check(n): INT64 n; fails if a non-NULL n exceeds 1
    tie_check,
    // F43d (MLFE uc03, `lower_expression`): lower(s) of STRING s, DuckDB's `lower` of ASCII text
    // (A-Z to a-z); the evaluation fails on a string with any other byte
    lower,
    // F43e (MLFE uc06, gqe-cli `date_diff.rs`, `date_diff_days_expression`): date_diff_days(a, b):
    // INT64 DuckDB DATE - DATE of two TIMESTAMP_DAYS, the difference of their day numbers
    date_diff_days
  };

  /**
   * @brief Construct a new scalar function expression object
   *
   * @param fn_kind Scalar function kind for this expression
   * @param arguments List of argument expressions
   */
  scalar_function_expression(function_kind fn_kind,
                             std::vector<std::shared_ptr<expression>> arguments)
    : expression(std::move(arguments)), _fn_kind(fn_kind)
  {
  }

  /**
   * @copydoc gqe::expression::type()
   */
  [[nodiscard]] expression_type type() const noexcept final
  {
    return expression_type::scalar_function;
  }

  /**
   * @copydoc gqe::expression::accept()
   */
  void accept(expression_visitor& visitor) const override { visitor.visit(this); }

  /**
   * @brief Return the scalar function kind of this expression
   */
  [[nodiscard]] function_kind fn_kind() const { return _fn_kind; }

 private:
  function_kind _fn_kind;
};

class datepart_expression : public scalar_function_expression {
 public:
  /**
   * @brief Construct a new datepart expression object
   *
   * @param input Expression to extract date part from
   * @param component Type of date part to extract
   * @param sunday_zero F38b: DuckDB's DOW, the weekday from Sunday = 0 to Saturday = 6; only with
   * `WEEKDAY`, which cuDF numbers from Monday = 1 to Sunday = 7 (ISODOW)
   * @param iso_week F43d: DuckDB's WEEK, the ISO 8601 week (1 to 53) of a DATE, which cuDF has no
   * component for; only with `DAY` (the evaluation counts it from the days)
   */
  datepart_expression(std::shared_ptr<expression> input,
                      cudf::datetime::datetime_component component,
                      bool sunday_zero = false,
                      bool iso_week    = false)
    : scalar_function_expression(function_kind::datepart, {std::move(input)}),
      _component(component),
      _sunday_zero(sunday_zero),
      _iso_week(iso_week)
  {
    if (sunday_zero && component != cudf::datetime::datetime_component::WEEKDAY) {
      throw std::invalid_argument("datepart: Sunday = 0 numbers only the WEEKDAY component");
    }
    if (iso_week && component != cudf::datetime::datetime_component::DAY) {
      throw std::invalid_argument("datepart: the ISO week is counted only from the DAY component");
    }
  }

  /**
   * @brief Returns the component type of the input timestamp to extract
   */
  [[nodiscard]] cudf::datetime::datetime_component component() const noexcept { return _component; }

  /**
   * @brief Whether the weekday is DuckDB's DOW (Sunday = 0) rather than cuDF's ISO weekday
   * (Sunday = 7)
   */
  [[nodiscard]] bool sunday_zero() const noexcept { return _sunday_zero; }

  /**
   * @brief Whether the part is DuckDB's WEEK, the ISO 8601 week of a DATE (component `DAY`)
   */
  [[nodiscard]] bool iso_week() const noexcept { return _iso_week; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    // F38b r2 (Codex review-f38b-r1): every date part is BIGINT in DuckDB 1.5.6, and gqe-cli plans
    // it as Int64 before type coercion; cuDF's INT16 components are widened by the evaluator.
    return cudf::data_type(cudf::type_id::INT64);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<datepart_expression>(*this);
  }

  /**
   * @copydoc expression::operator==(const relation& other)
   */
  bool operator==(const expression& other) const override;

 private:
  cudf::datetime::datetime_component _component;
  bool _sunday_zero;
  bool _iso_week;
};

class like_expression : public scalar_function_expression {
 public:
  like_expression(std::shared_ptr<expression> input,
                  std::string pattern,
                  std::string escape_character,
                  bool ignore_case = false)
    : scalar_function_expression(function_kind::like, {std::move(input)}),
      _pattern(std::move(pattern)),
      _escape_character(std::move(escape_character)),
      _ignore_case(ignore_case)
  {
  }

  /**
   * @brief Return the pattern wildcard that is used to check matches to entries in the input.
   */
  [[nodiscard]] std::string pattern() const noexcept { return _pattern; }

  /**
   * @brief Return the character to use as escape for each input charater. If more than one
   * charaters are passed, only the first is used.
   */
  [[nodiscard]] std::string escape_character() const noexcept { return _escape_character; }

  /**
   * @brief Return whether the evaluator should ignore the input case. This is `true` for `ILIKE`
   * and `false for `LIKE`.
   */
  [[nodiscard]] bool ignore_case() const noexcept { return _ignore_case; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::BOOL8);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<like_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  std::string _pattern;
  std::string _escape_character;
  bool _ignore_case;
};

class round_expression : public scalar_function_expression {
 public:
  /**
   * @brief Construct a new round expression object
   *
   * @param input Expression to round
   * @param decimal_places Number of decimal places to round the `input` to
   */
  round_expression(std::shared_ptr<expression> input, cudf::size_type decimal_places)
    : scalar_function_expression(function_kind::round, {std::move(input)}),
      _decimal_places(decimal_places)
  {
  }

  /**
   * @brief Returns number of decimal places to round the input to
   */
  [[nodiscard]] cudf::size_type decimal_places() const noexcept { return _decimal_places; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    auto const child_exprs = children();
    assert(child_exprs.size() == 1);
    return child_exprs[0]->data_type(column_types);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    auto child_exprs = children();
    assert(child_exprs.size() == 1);
    return "round(" + child_exprs[0]->to_string() + ", " + std::to_string(_decimal_places) + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<round_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  cudf::size_type _decimal_places;
};

class substr_expression : public scalar_function_expression {
 public:
  /**
   * @brief Construct a new substr expression object
   *
   * @param input Expression to extract the susbtraing from
   * @param start Start index in `input` as the first character of the result substring
   * @param length The length of the result substring
   */
  substr_expression(std::shared_ptr<expression> input,
                    cudf::size_type start,
                    cudf::size_type length)
    : scalar_function_expression(function_kind::substr, {std::move(input)}),
      _start(start),
      _length(length)
  {
  }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::STRING);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    auto child_exprs = children();
    assert(child_exprs.size() == 1);
    return "substr(" + child_exprs[0]->to_string() + ", " + std::to_string(_start) + ", " +
           std::to_string(_length) + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<substr_expression>(*this);
  }

  bool operator==(const expression& other) const override;

  /**
   * @brief Returns the start index of the substring
   */
  [[nodiscard]] cudf::size_type start() const noexcept { return _start; }

  /**
   * @brief Returns the length of the substring
   */
  [[nodiscard]] cudf::size_type length() const noexcept { return _length; }

 private:
  cudf::size_type _start;
  cudf::size_type _length;
};

/**
 * @brief SQL string concatenation `a || b || ...`: NULL if any argument is NULL.
 *
 * DataFusion plans `||` over strings as the Substrait function `str_concat`. The `concat()`
 * function, which skips NULL arguments, is a different function and not parsed into this
 * expression.
 */
class str_concat_expression : public scalar_function_expression {
 public:
  /**
   * @brief Construct a new string concatenation expression
   *
   * @param arguments At least two string expressions, none of them null
   *
   * @throw std::invalid_argument if there are fewer than two arguments or one is null
   */
  explicit str_concat_expression(std::vector<std::shared_ptr<expression>> arguments)
    : scalar_function_expression(function_kind::str_concat, checked_arguments(std::move(arguments)))
  {
  }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::STRING);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    std::string result     = "str_concat(";
    auto const child_exprs = children();
    for (std::size_t i = 0; i < child_exprs.size(); ++i) {
      if (i > 0) { result += ", "; }
      result += child_exprs[i]->to_string();
    }
    return result + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<str_concat_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::vector<std::shared_ptr<expression>> checked_arguments(
    std::vector<std::shared_ptr<expression>> arguments)
  {
    if (arguments.size() < 2) {
      throw std::invalid_argument("str_concat_expression: expects at least 2 arguments, got " +
                                  std::to_string(arguments.size()));
    }
    for (auto const& argument : arguments) {
      if (argument == nullptr) {
        throw std::invalid_argument("str_concat_expression: null argument");
      }
    }
    return arguments;
  }
};

/**
 * @brief The length of each string in bytes (`octet_length`, DuckDB `strlen`) or in UTF-8
 * characters, i.e. code points (`character_length`, `length`). NULL for a NULL string.
 */
class string_length_expression : public scalar_function_expression {
 public:
  /**
   * @brief Construct a new string length expression
   *
   * @param fn_kind `function_kind::octet_length` or `function_kind::character_length`
   * @param input String expression, not null
   *
   * @throw std::invalid_argument if `fn_kind` is not a length kind or `input` is null
   */
  string_length_expression(function_kind fn_kind, std::shared_ptr<expression> input)
    : scalar_function_expression(fn_kind, {checked_input(std::move(input))})
  {
    if (fn_kind != function_kind::octet_length && fn_kind != function_kind::character_length) {
      throw std::invalid_argument("string_length_expression: not a string length function kind");
    }
  }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   *
   * BIGINT (INT64) as in DuckDB and in gqe-cli's planning (`BigintLength`, functions.rs). cuDF
   * counts in `size_type` (INT32); the evaluation casts the count to INT64.
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::INT64);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    auto const child_exprs = children();
    assert(child_exprs.size() == 1);
    return std::string(fn_kind() == function_kind::octet_length ? "octet_length("
                                                                : "character_length(") +
           child_exprs[0]->to_string() + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<string_length_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::shared_ptr<expression> checked_input(std::shared_ptr<expression> input)
  {
    if (input == nullptr) { throw std::invalid_argument("string_length_expression: null input"); }
    return input;
  }
};

/**
 * @brief F43d (MLFE uc03): `lower(s)` of a STRING s, DuckDB's `lower` of ASCII text: A-Z map to
 * a-z, every other ASCII byte stays. cuDF's and DuckDB's (utf8proc) case mappings of other
 * characters are not shown to agree, so the evaluation fails (no result) if a non-NULL string has
 * a byte outside ASCII; NULL stays NULL.
 */
class lower_expression : public scalar_function_expression {
 public:
  /**
   * @throw std::invalid_argument if `input` is null
   */
  explicit lower_expression(std::shared_ptr<expression> input)
    : scalar_function_expression(function_kind::lower, {checked_input(std::move(input))})
  {
  }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   *
   * @throw std::invalid_argument if the input is not STRING
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    auto const string = cudf::data_type(cudf::type_id::STRING);
    if (children()[0]->data_type(column_types) != string) {
      throw std::invalid_argument("lower_expression: lower needs a STRING input");
    }
    return string;
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    return "lower(" + children()[0]->to_string() + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<lower_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::shared_ptr<expression> checked_input(std::shared_ptr<expression> input)
  {
    if (input == nullptr) { throw std::invalid_argument("lower_expression: null input"); }
    return input;
  }
};

/**
 * @brief F43e (MLFE uc06): DuckDB 1.5.6's `a - b` of two DATEs, the BIGINT difference of their
 * day numbers (also for the infinities, the days +-2147483647); NULL if either is NULL. Exact for
 * every pair of INT32 day numbers in INT64.
 */
class date_diff_days_expression : public scalar_function_expression {
 public:
  /**
   * @throw std::invalid_argument if an input is null
   */
  date_diff_days_expression(std::shared_ptr<expression> a, std::shared_ptr<expression> b)
    : scalar_function_expression(function_kind::date_diff_days,
                                 {checked_input(std::move(a)), checked_input(std::move(b))})
  {
  }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   *
   * @throw std::invalid_argument if an input is not TIMESTAMP_DAYS (DATE)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    for (auto const* child : children()) {
      if (child->data_type(column_types).id() != cudf::type_id::TIMESTAMP_DAYS) {
        throw std::invalid_argument("date_diff_days_expression: DATE - DATE needs two DATEs");
      }
    }
    return cudf::data_type(cudf::type_id::INT64);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    return "date_diff_days(" + children()[0]->to_string() + ", " + children()[1]->to_string() +
           ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<date_diff_days_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::shared_ptr<expression> checked_input(std::shared_ptr<expression> input)
  {
    if (input == nullptr) { throw std::invalid_argument("date_diff_days_expression: null input"); }
    return input;
  }
};

/**
 * @brief An F16 exact DECIMAL function (`decimal_scale`, `decimal_unscale` or
 * `decimal_checked_sum`) or an F22a one (`decimal_avg`, `decimal_range`) with its integer
 * parameter (the scale, the count limit or the range limit).
 *
 * gqe-cli lowers the computed DECIMAL grouping keys of Prod-DS query_3 and query_95 to scaled
 * INT64 integers (experiment/design/F16-DECIMAL-EXACT.md): a stored DECIMAL(p, s), p <= 15, is
 * the FLOAT64 x = RN(A / 10^s), and `decimal_scale(x, s)` recovers A exactly. Sums of such
 * integers are checked by `decimal_checked_sum` and the output is `decimal_unscale(K, s)`.
 * F22a (experiment/design/F22-DECIMAL-RANK.md) computes the exact DOUBLE ranking keys of
 * query_4 (`decimal_avg`, DuckDB's AVG of a DECIMAL) and query_48 (`decimal_range`, the precision
 * check of DuckDB's CAST to DECIMAL(15, 4)) from such sums.
 */
class decimal_function_expression : public scalar_function_expression {
 public:
  /**
   * @brief Construct a new decimal function expression
   *
   * @param fn_kind `decimal_scale`, `decimal_unscale`, `decimal_range` (one argument),
   * `decimal_checked_sum` or `decimal_avg` (the sum and the count)
   * @param arguments The arguments, not null
   * @param parameter The scale (0 to 15: `decimal_scale`, `decimal_unscale`, `decimal_avg`), the
   * largest accepted count (non-negative: `decimal_checked_sum`) or the range limit (positive:
   * `decimal_range`)
   *
   * @throw std::invalid_argument for another kind, arity or parameter
   */
  decimal_function_expression(function_kind fn_kind,
                              std::vector<std::shared_ptr<expression>> arguments,
                              std::int64_t parameter)
    : scalar_function_expression(fn_kind, checked_arguments(fn_kind, std::move(arguments))),
      _parameter(parameter)
  {
    bool const scaled = fn_kind == function_kind::decimal_scale ||
                        fn_kind == function_kind::decimal_unscale ||
                        fn_kind == function_kind::decimal_avg;
    if ((scaled && parameter > 15) || parameter < 0 ||
        (fn_kind == function_kind::decimal_range && parameter < 1)) {
      throw std::invalid_argument("decimal_function_expression: parameter " +
                                  std::to_string(parameter) + " out of range");
    }
  }

  /**
   * @brief The scale of `decimal_scale`, `decimal_unscale` and `decimal_avg`, the count limit of
   * `decimal_checked_sum`, the range limit of `decimal_range`
   */
  [[nodiscard]] std::int64_t parameter() const noexcept { return _parameter; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    bool const real =
      fn_kind() == function_kind::decimal_unscale || fn_kind() == function_kind::decimal_avg;
    return cudf::data_type(real ? cudf::type_id::FLOAT64 : cudf::type_id::INT64);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    std::string text = fn_kind() == function_kind::decimal_scale     ? "decimal_scale("
                       : fn_kind() == function_kind::decimal_unscale ? "decimal_unscale("
                       : fn_kind() == function_kind::decimal_avg     ? "decimal_avg("
                       : fn_kind() == function_kind::decimal_range   ? "decimal_range("
                                                                     : "decimal_checked_sum(";
    for (auto const* child : children()) {
      text += child->to_string() + ", ";
    }
    return text + std::to_string(_parameter) + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<decimal_function_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::vector<std::shared_ptr<expression>> checked_arguments(
    function_kind fn_kind, std::vector<std::shared_ptr<expression>> arguments)
  {
    std::size_t const arity =
      fn_kind == function_kind::decimal_checked_sum || fn_kind == function_kind::decimal_avg ? 2
                                                                                             : 1;
    if (fn_kind != function_kind::decimal_scale && fn_kind != function_kind::decimal_unscale &&
        fn_kind != function_kind::decimal_checked_sum && fn_kind != function_kind::decimal_avg &&
        fn_kind != function_kind::decimal_range) {
      throw std::invalid_argument("decimal_function_expression: not a decimal function kind");
    }
    if (arguments.size() != arity) {
      throw std::invalid_argument("decimal_function_expression: expected " + std::to_string(arity) +
                                  " arguments, got " + std::to_string(arguments.size()));
    }
    for (auto const& argument : arguments) {
      if (argument == nullptr) {
        throw std::invalid_argument("decimal_function_expression: null argument");
      }
    }
    return arguments;
  }

  std::int64_t _parameter;
};

/**
 * @brief F33: `date_add_days(d, n)`, DuckDB 1.5.6's DATE + INTEGER (experiment/design/
 * F33-Q87-DATE-DAYS.md): the DATE (TIMESTAMP_DAYS) d plus the constant n days, |n| <= 106751, a
 * DATE. DuckDB fails with "Date out of range" if the result leaves its finite range (days
 * +-2147483646); so does GQE, which also refuses DuckDB's infinities (+-2147483647) as inputs.
 *
 * gqe-cli lowers DataFusion's DATE ± INTEGER (an interval literal of n * 86400 seconds, which
 * GQE does not parse) to `gqe_date_add_days(d, n)` (Prod-DS query_87).
 */
class date_add_days_expression : public scalar_function_expression {
 public:
  /// The largest |n|: gqe-cli's bound (DataFusion's interval of n days in 64-bit nanoseconds).
  static constexpr std::int64_t max_days = 106'751;

  /**
   * @throw std::invalid_argument if `input` is null or |days| > max_days
   */
  date_add_days_expression(std::shared_ptr<expression> input, std::int64_t days)
    : scalar_function_expression(function_kind::date_add_days, {checked_input(std::move(input))}),
      _days(days)
  {
    if (days < -max_days || days > max_days) {
      throw std::invalid_argument("date_add_days_expression: " + std::to_string(days) +
                                  " days is outside [-106751, 106751]");
    }
  }

  /** @brief The number of days n. */
  [[nodiscard]] std::int64_t days() const noexcept { return _days; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   *
   * @throw std::invalid_argument if the input is not a DATE (TIMESTAMP_DAYS)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    auto const input = children()[0]->data_type(column_types);
    if (input.id() != cudf::type_id::TIMESTAMP_DAYS) {
      throw std::invalid_argument(
        "date_add_days_expression: the input must be a DATE (TIMESTAMP_DAYS)");
    }
    return input;
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final
  {
    return "date_add_days(" + children()[0]->to_string() + ", " + std::to_string(_days) + ")";
  }

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<date_add_days_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::shared_ptr<expression> checked_input(std::shared_ptr<expression> input)
  {
    if (input == nullptr) { throw std::invalid_argument("date_add_days_expression: null input"); }
    return input;
  }

  std::int64_t _days;
};

/**
 * @brief F21a: regexp_replace of the closed grammar of gqe-cli's `regexp.rs` (design note
 * F21-MLFE-REGEXP), whose cuDF 26.10 result equals DuckDB 1.5.6's (RE2) on every input.
 *
 * The pattern is in cuDF's syntax: RE2's final `$` is `\Z`; it is deterministic, without
 * quantified groups, and at most 128 bytes (r2, Codex F21a r1). The replacement is a literal
 * without `\` and `$` (cuDF `replace_re`), or exactly `\n` for a capture group n that cannot match
 * the empty string (cuDF `replace_with_backrefs`). `max_count` is -1 (every match) or 1 (the
 * first; the pattern starts with `^`). The constructor checks the grammar again, so a plan from any
 * client is in it.
 */
class regexp_replace_expression : public scalar_function_expression {
 public:
  /**
   * @throw std::invalid_argument if `input` is null or the call is outside the grammar
   */
  regexp_replace_expression(std::shared_ptr<expression> input,
                            std::string pattern,
                            std::string replacement,
                            std::int64_t max_count);

  [[nodiscard]] std::string const& pattern() const noexcept { return _pattern; }
  [[nodiscard]] std::string const& replacement() const noexcept { return _replacement; }
  [[nodiscard]] std::int64_t max_count() const noexcept { return _max_count; }
  /** @brief Whether the replacement is a back-reference (`replace_with_backrefs`). */
  [[nodiscard]] bool uses_backreference() const noexcept
  {
    return _replacement.size() == 2 && _replacement[0] == '\\';
  }
  /**
   * @brief P-STRING: whether the pattern is anchored at both ends (`^` first, `\Z` last) and the
   * replacement is a back-reference. The pattern then matches the whole string or nothing, and its
   * capture groups are unquantified and outside any group (the grammar), so every match sets them:
   * the result is the referenced group of the match, or the input unchanged without one.
   */
  [[nodiscard]] bool whole_match_backreference() const noexcept
  {
    return _whole_match && uses_backreference();
  }
  /** @brief The 0-based capture group of a back-reference replacement `\n` (n - 1). */
  [[nodiscard]] int backreference_group() const noexcept
  {
    return uses_backreference() ? _replacement[1] - '1' : -1;
  }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::STRING);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<regexp_replace_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  std::string _pattern;
  std::string _replacement;
  std::int64_t _max_count;
  bool _whole_match = false;  ///< Anchored at both ends (P-STRING), set from the grammar.
};

/**
 * @brief Spatial S0/S1 (experiment/design/SPATIAL-DESIGN.md, gqe-cli `spatial.rs`): DuckDB 1.5.6
 * spatial's `ST_GeomFromWKB`, `ST_X`, `ST_Y`, `ST_Distance` and `ST_DWithin` over a geometry that
 * GQE carries as the loader's rule-L3 text of its WKB (STRING). Only 2D POINT values are
 * supported; any other value fails the evaluation (`gqe::spatial::spatial_point_function`).
 *
 * `st_distance` and `st_dwithin` take one constant point (both coordinates NaN: POINT EMPTY),
 * which the Substrait parser decodes from the L3 string literal that gqe-cli sends, and
 * `st_dwithin` a constant distance. The expression has one child: the geometry.
 */
class spatial_point_expression : public scalar_function_expression {
 public:
  /**
   * @param fn_kind `st_geomfromwkb`, `st_x`, `st_y`, `st_distance` or `st_dwithin`
   * @param geometry The geometry (STRING), not null
   * @param constant_x The x coordinate of the constant point of `st_distance` and `st_dwithin`
   * @param constant_y Its y coordinate
   * @param limit The distance of `st_dwithin`
   *
   * The constant and the distance of the other kinds are 0.0.
   *
   * @throw std::invalid_argument for another kind or a null geometry
   */
  spatial_point_expression(function_kind fn_kind,
                           std::shared_ptr<expression> geometry,
                           double constant_x = 0.0,
                           double constant_y = 0.0,
                           double limit      = 0.0);

  /** @brief Whether the kind has a constant point (`st_distance`, `st_dwithin`). */
  [[nodiscard]] bool has_constant() const noexcept
  {
    return fn_kind() == function_kind::st_distance || fn_kind() == function_kind::st_dwithin;
  }
  [[nodiscard]] double constant_x() const noexcept { return _constant_x; }
  [[nodiscard]] double constant_y() const noexcept { return _constant_y; }
  [[nodiscard]] double limit() const noexcept { return _limit; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    switch (fn_kind()) {
      case function_kind::st_geomfromwkb: return cudf::data_type(cudf::type_id::STRING);
      case function_kind::st_dwithin: return cudf::data_type(cudf::type_id::BOOL8);
      default: return cudf::data_type(cudf::type_id::FLOAT64);
    }
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<spatial_point_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  double _constant_x;
  double _constant_y;
  double _limit;
};

/**
 * @brief Spatial S2 (experiment/design/SPATIAL-DESIGN.md, gqe-cli `spatial.rs`): DuckDB 1.5.6
 * spatial's `ST_Within(point, polygonal)` and `ST_Intersects(point, polygonal)` (GEOS 3.14.1
 * semantics, `gqe/executor/spatial_polygons.hpp`) over two geometries that GQE carries as the
 * loader's rule-L3 text of their WKB (STRING). The expression has two children: the point and the
 * polygonal geometry; it is BOOL8, NULL if either is NULL. As a row value it is evaluated by
 * `gqe::spatial::spatial_point_polygon_predicate`; as the whole condition of a keyless inner join
 * the QEP conditional inner join evaluates it with `gqe::spatial::spatial_join`.
 */
class spatial_predicate_expression : public scalar_function_expression {
 public:
  /**
   * @param fn_kind `st_within` or `st_intersects`
   * @param point The point (STRING), not null
   * @param polygonal The POLYGON or MULTIPOLYGON (STRING), not null
   * @throw std::invalid_argument for another kind or a null argument
   */
  spatial_predicate_expression(function_kind fn_kind,
                               std::shared_ptr<expression> point,
                               std::shared_ptr<expression> polygonal);

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::BOOL8);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<spatial_predicate_expression>(*this);
  }

  bool operator==(const expression& other) const override;
};

/**
 * @brief Spatial T (experiment/design/SPATIAL-T-INTERVAL.md, gqe-cli `intervals.rs`): the
 * INTERVAL functions `ts_diff(a, b; part)`, `interval_avg(p, n, u, count)` and
 * `interval_micros(e)` (`gqe/executor/spatial_temporal.hpp`). Every child is an INT64 column.
 */
class interval_function_expression : public scalar_function_expression {
 public:
  /**
   * @param fn_kind `ts_diff`, `interval_avg` or `interval_micros`
   * @param arguments 2, 4 or 1 children, not null
   * @param part The part of `ts_diff` (`gqe::temporal::difference_part`, 0 to 4); 0 otherwise
   * @throw std::invalid_argument for another kind, arity, part or a null argument
   */
  interval_function_expression(function_kind fn_kind,
                               std::vector<std::shared_ptr<expression>> arguments,
                               std::int64_t part = 0);

  [[nodiscard]] std::int64_t part() const noexcept { return _part; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return fn_kind() == function_kind::interval_micros
             ? cudf::data_type(cudf::type_id::DURATION_MICROSECONDS)
             : cudf::data_type(cudf::type_id::INT64);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<interval_function_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  std::int64_t _part;
};

/**
 * @brief Spatial S2b (gqe-cli `spatial.rs`): DuckDB's `ST_DWithin(g, polygon, r)` of a 2D POINT
 * `g` (the STRING rule-L3 text of its WKB, the only child) and a constant POLYGON with a constant
 * distance (`gqe::spatial::point_polygon_dwithin`). Ring k of the polygon holds the vertices
 * [ring_ends[k - 1], ring_ends[k]) of `x` and `y`; ring 0 is the shell.
 */
class spatial_polygon_dwithin_expression : public scalar_function_expression {
 public:
  /**
   * @throw std::invalid_argument for a null geometry or a polygon outside
   * `gqe::spatial::constant_polygon`'s limits
   */
  spatial_polygon_dwithin_expression(std::shared_ptr<expression> geometry,
                                     std::vector<std::int32_t> ring_ends,
                                     std::vector<double> x,
                                     std::vector<double> y,
                                     double limit);

  [[nodiscard]] std::vector<std::int32_t> const& ring_ends() const noexcept { return _ring_ends; }
  [[nodiscard]] std::vector<double> const& x() const noexcept { return _x; }
  [[nodiscard]] std::vector<double> const& y() const noexcept { return _y; }
  [[nodiscard]] double limit() const noexcept { return _limit; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    return cudf::data_type(cudf::type_id::BOOL8);
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<spatial_polygon_dwithin_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  std::vector<std::int32_t> _ring_ends;
  std::vector<double> _x;
  std::vector<double> _y;
  double _limit;
};

/**
 * @brief F43c (gqe-cli `stddev_checks.rs`, experiment/design/F43-HARD-SINGLES.md, Prod-DS query_5):
 * the run-time checks of a STDDEV-derived DOUBLE value. GQE's two-pass STDDEV can differ from
 * DuckDB's in the last bits (DuckDB's own result depends on its thread count), so gqe-cli admits
 * such a value in a comparison or a sort key only behind these checks; each returns its input and
 * fails the query (no result) where the value could decide differently from DuckDB.
 *
 * - `margin_check(x, n, mean, sd; c, m)` (a comparison `x <op> c`): fails if a non-NULL FLOAT64 x
 *   is NaN or |x - c| <= m * |c|, for a finite literal c and a margin 2^-48 <= m < 1; and then if,
 *   for a non-NULL x, its STDDEV's group has n >= 2^22 rows (INT64) or the analytic bound
 *   B = (8 n kappa + 16) u + 2 n^2 kappa^2 u^2, kappa^2 = 1 + n mean^2 / ((n - 1) sd^2), u = 2^-53,
 *   on the relative difference between GQE's and DuckDB's x exceeds m / 2 (n >= 2 and sd > 0;
 *   FLOAT64 mean and sd of the STDDEV's argument, NULL: no bound check).
 * - `tie_check(n)` (a sort key): fails if a non-NULL INT64 n, the number of rows that share the
 *   exact sort keys before the STDDEV-derived one, exceeds 1.
 */
class stddev_check_expression : public scalar_function_expression {
 public:
  /** @brief The smallest margin of `margin_check`: 2^-48, twice the bound 16 u of an exact 0. */
  static constexpr double min_margin = 0x1p-48;

  /**
   * @brief `margin_check(input, rows, mean, sd; literal, margin)`
   *
   * @throw std::invalid_argument for a null input, a non-finite literal or a margin outside
   * [2^-48, 1)
   */
  stddev_check_expression(std::shared_ptr<expression> input,
                          std::shared_ptr<expression> rows,
                          std::shared_ptr<expression> mean,
                          std::shared_ptr<expression> sd,
                          double literal,
                          double margin)
    : scalar_function_expression(function_kind::margin_check,
                                 {checked_input(std::move(input)),
                                  checked_input(std::move(rows)),
                                  checked_input(std::move(mean)),
                                  checked_input(std::move(sd))}),
      _literal(literal),
      _margin(margin)
  {
    if (!std::isfinite(literal) || !(margin >= min_margin && margin < 1.0)) {
      throw std::invalid_argument("stddev_check_expression: margin_check needs a finite literal "
                                  "and a margin in [2^-48, 1)");
    }
  }

  /**
   * @brief `tie_check(count)`
   *
   * @throw std::invalid_argument for a null input
   */
  explicit stddev_check_expression(std::shared_ptr<expression> count)
    : scalar_function_expression(function_kind::tie_check, {checked_input(std::move(count))})
  {
  }

  /** @brief The literal c of `margin_check` (0 for `tie_check`). */
  [[nodiscard]] double literal() const noexcept { return _literal; }

  /** @brief The relative margin m of `margin_check` (0 for `tie_check`). */
  [[nodiscard]] double margin() const noexcept { return _margin; }

  /**
   * @copydoc gqe::expression::data_type(std::vector<cudf::data_type> const&)
   *
   * @throw std::invalid_argument if the inputs are not FLOAT64, INT64, FLOAT64 and FLOAT64
   * (`margin_check`) or INT64 (`tie_check`)
   */
  [[nodiscard]] cudf::data_type data_type(
    std::vector<cudf::data_type> const& column_types) const final
  {
    auto const float64 = cudf::data_type(cudf::type_id::FLOAT64);
    auto const int64   = cudf::data_type(cudf::type_id::INT64);
    auto const inputs  = children();
    if (fn_kind() == function_kind::tie_check) {
      if (inputs[0]->data_type(column_types) != int64) {
        throw std::invalid_argument("stddev_check_expression: tie_check needs an INT64 input");
      }
      return int64;
    }
    if (inputs[0]->data_type(column_types) != float64 ||
        inputs[1]->data_type(column_types) != int64 ||
        inputs[2]->data_type(column_types) != float64 ||
        inputs[3]->data_type(column_types) != float64) {
      throw std::invalid_argument(
        "stddev_check_expression: margin_check needs FLOAT64, INT64, FLOAT64 and FLOAT64 inputs");
    }
    return float64;
  }

  /**
   * @copydoc gqe::expression::to_string()
   */
  [[nodiscard]] std::string to_string() const noexcept final;

  /**
   * @copydoc gqe::expression::clone()
   */
  [[nodiscard]] std::unique_ptr<expression> clone() const override
  {
    return std::make_unique<stddev_check_expression>(*this);
  }

  bool operator==(const expression& other) const override;

 private:
  static std::shared_ptr<expression> checked_input(std::shared_ptr<expression> input)
  {
    if (input == nullptr) { throw std::invalid_argument("stddev_check_expression: null input"); }
    return input;
  }

  double _literal = 0.0;
  double _margin  = 0.0;
};

}  // namespace gqe
