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

#include <gqe/qep/operator/ordered_window.hpp>

#include "../../executor/masked_ast.hpp"

#include <gqe/qep/column_materialization.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/rolling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cassert>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

struct ordered_window_accumulator : public task_private_state {
  std::mutex mutex;
  std::vector<state_container> chunks;  ///< The retained input chunks.
};

/** @brief F34: a running SUM, MIN or MAX (`UNBOUNDED PRECEDING` to `CURRENT ROW`). */
[[nodiscard]] bool is_running_kind(cudf::aggregation::Kind kind) noexcept
{
  return kind == cudf::aggregation::SUM || kind == cudf::aggregation::MIN ||
         kind == cudf::aggregation::MAX;
}

[[nodiscard]] bool is_supported_kind(cudf::aggregation::Kind kind) noexcept
{
  return kind == cudf::aggregation::RANK || kind == cudf::aggregation::ROW_NUMBER ||
         kind == cudf::aggregation::LAG || is_running_kind(kind);
}

/** @brief Whether the window takes one argument column (LAG and the running windows). */
[[nodiscard]] bool takes_argument(cudf::aggregation::Kind kind) noexcept
{
  return kind == cudf::aggregation::LAG || is_running_kind(kind);
}

/**
 * @brief Whether the window needs unique (partition, order) tuples (Codex F19 review #1; F34:
 * running windows, whose RANGE peers would share a value and whose ROWS peers have no order).
 */
[[nodiscard]] bool needs_unique_keys(cudf::aggregation::Kind kind) noexcept
{
  return kind == cudf::aggregation::ROW_NUMBER || kind == cudf::aggregation::LAG ||
         is_running_kind(kind);
}

/** @brief A signed integer type (the arguments of a running SUM). */
[[nodiscard]] bool is_signed_integer(cudf::data_type type) noexcept
{
  auto const id = type.id();
  return id == cudf::type_id::INT8 || id == cudf::type_id::INT16 || id == cudf::type_id::INT32 ||
         id == cudf::type_id::INT64;
}

/**
 * @brief Throws if the FLOAT64 `column` holds a NaN, an infinity or -0.0 (Codex F19 review #7).
 *
 * One `cudf::compute_column` of `NOT(x - x == 0) OR (x == 0 AND 1 / x < 0)` (NULL for a NULL
 * value; `x - x` is NaN exactly for NaN and the infinities, `1 / -0.0` is -infinity) and one `ANY`
 * reduction, each an operator site; only the scalar outcome is read on the host.
 */
void check_ordered_float(cudf::column_view const& column,
                         char const* role,
                         cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr)
{
  using cudf::ast::ast_operator;
  cudf::numeric_scalar<double> zero(0.0, true, stream);
  cudf::numeric_scalar<double> one(1.0, true, stream);
  cudf::ast::tree tree;
  auto const& value        = tree.push(cudf::ast::column_reference(0));
  auto const& zero_literal = tree.push(cudf::ast::literal(zero));
  auto const& one_literal  = tree.push(cudf::ast::literal(one));
  auto const& difference   = tree.push(cudf::ast::operation(ast_operator::SUB, value, value));
  auto const& finite =
    tree.push(cudf::ast::operation(ast_operator::EQUAL, difference, zero_literal));
  auto const& not_finite = tree.push(cudf::ast::operation(ast_operator::NOT, finite));
  auto const& is_zero = tree.push(cudf::ast::operation(ast_operator::EQUAL, value, zero_literal));
  auto const& inverse = tree.push(cudf::ast::operation(ast_operator::DIV, one_literal, value));
  auto const& negative_inverse =
    tree.push(cudf::ast::operation(ast_operator::LESS, inverse, zero_literal));
  auto const& negative_zero =
    tree.push(cudf::ast::operation(ast_operator::LOGICAL_AND, is_zero, negative_inverse));
  tree.push(cudf::ast::operation(ast_operator::LOGICAL_OR, not_finite, negative_zero));

  utility::evidence_op_range evidence_compute;
  if (utility::evidence_op_plan_active()) { evidence_compute.open("compute_column"); }
  auto const violations =
    gqe::detail::compute_ast_column(cudf::table_view({column}), tree.back(), stream, mr);
  evidence_compute.close();

  utility::evidence_op_range evidence_reduce;
  if (utility::evidence_op_plan_active()) { evidence_reduce.open("reduce"); }
  auto const any = cudf::reduce(violations->view(),
                                *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type(cudf::type_id::BOOL8),
                                stream,
                                mr);
  evidence_reduce.close();
  bool const violated =
    any->is_valid(stream) && static_cast<cudf::numeric_scalar<bool> const&>(*any).value(stream);
  if (violated) {
    throw std::domain_error(std::string("GQE ordered window: the DOUBLE ") + role +
                            " holds a NaN, an infinity or -0.0, which DuckDB orders or "
                            "normalizes differently (F19a refuses such inputs)");
  }
}

/**
 * @brief F34: the running SUM, MIN or MAX (`kind`) of `argument` over the presorted partitions
 * `partition_keys` (frame `UNBOUNDED PRECEDING` to `CURRENT ROW`, unique keys).
 *
 * One presorted grouped scan with two aggregations: the running aggregate and the COUNT_VALID of
 * the argument. cuDF scans with NULLs replaced by the aggregate's identity, so every row holds the
 * aggregate of the valid values so far, but it copies the argument's validity (group_scan_util.cuh);
 * with `rebuild_validity` (the argument holds NULL) the result is NULL exactly where the count is
 * 0, as in DuckDB 1.5.6 (`compute_column` of `count > 0`, `bools_to_mask`). A SUM scans the
 * argument cast to DECIMAL128 (scale 0; |sum| < 2^94 for fewer than 2^31 rows of 64-bit values),
 * checks every running sum against the BIGINT range with one `minmax` over the values without
 * their mask (masked rows hold the carried sums), and casts it to INT64: outside BIGINT (DuckDB's
 * HUGEINT) it fails loudly (`std::overflow_error`, class B).
 */
std::unique_ptr<cudf::column> running_window(cudf::aggregation::Kind kind,
                                             cudf::table_view const& partition_keys,
                                             cudf::column_view const& argument,
                                             bool rebuild_validity,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  bool const is_sum = kind == cudf::aggregation::SUM;
  std::unique_ptr<cudf::column> widened;
  if (is_sum) {
    utility::evidence_op_range evidence_widen;
    if (utility::evidence_op_plan_active()) { evidence_widen.open("cast"); }
    widened = cudf::cast(argument, cudf::data_type(cudf::type_id::DECIMAL128, 0), stream, mr);
    evidence_widen.close();
  }

  cudf::groupby::groupby grouped(partition_keys, cudf::null_policy::INCLUDE, cudf::sorted::YES);
  std::vector<cudf::groupby::scan_request> requests(1);
  requests[0].values = is_sum ? widened->view() : argument;
  if (is_sum) {
    requests[0].aggregations.push_back(
      cudf::make_sum_aggregation<cudf::groupby_scan_aggregation>());
  } else if (kind == cudf::aggregation::MIN) {
    requests[0].aggregations.push_back(
      cudf::make_min_aggregation<cudf::groupby_scan_aggregation>());
  } else {
    requests[0].aggregations.push_back(
      cudf::make_max_aggregation<cudf::groupby_scan_aggregation>());
  }
  requests[0].aggregations.push_back(
    cudf::make_count_aggregation<cudf::groupby_scan_aggregation>(cudf::null_policy::EXCLUDE));
  utility::evidence_op_range evidence_scan;
  if (utility::evidence_op_plan_active()) { evidence_scan.open("groupby_scan"); }
  auto scanned = grouped.scan(requests, stream, mr);
  evidence_scan.close();
  auto& results = scanned.second.front().results;
  assert(results.size() == 2);
  std::unique_ptr<cudf::column> window = std::move(results[0]);
  std::unique_ptr<cudf::column> const counts = std::move(results[1]);

  if (is_sum) {
    auto const scanned_view = window->view();
    cudf::column_view const values(scanned_view.type(),
                                   scanned_view.size(),
                                   scanned_view.head(),
                                   nullptr,
                                   0,
                                   scanned_view.offset());
    utility::evidence_op_range evidence_minmax;
    if (utility::evidence_op_plan_active()) { evidence_minmax.open("minmax"); }
    auto const bounds = cudf::minmax(values, stream, mr);
    evidence_minmax.close();
    using decimal128_scalar = cudf::fixed_point_scalar<numeric::decimal128>;
    __int128_t const lowest  = static_cast<decimal128_scalar const&>(*bounds.first).value(stream);
    __int128_t const highest = static_cast<decimal128_scalar const&>(*bounds.second).value(stream);
    if (lowest < static_cast<__int128_t>(std::numeric_limits<int64_t>::min()) ||
        highest > static_cast<__int128_t>(std::numeric_limits<int64_t>::max())) {
      throw std::overflow_error(
        "GQE ordered window: a running SUM leaves BIGINT (DuckDB's HUGEINT), which GQE does not "
        "represent (F34)");
    }
    utility::evidence_op_range evidence_narrow;
    if (utility::evidence_op_plan_active()) { evidence_narrow.open("cast"); }
    window = cudf::cast(window->view(), cudf::data_type(cudf::type_id::INT64), stream, mr);
    evidence_narrow.close();
  }

  if (rebuild_validity) {
    using cudf::ast::ast_operator;
    cudf::numeric_scalar<cudf::size_type> zero(0, true, stream, mr);
    cudf::ast::tree tree;
    auto const& count        = tree.push(cudf::ast::column_reference(0));
    auto const& zero_literal = tree.push(cudf::ast::literal(zero));
    tree.push(cudf::ast::operation(ast_operator::GREATER, count, zero_literal));
    utility::evidence_op_range evidence_compute;
    if (utility::evidence_op_plan_active()) { evidence_compute.open("compute_column"); }
    auto const valid =
      gqe::detail::compute_ast_column(cudf::table_view({counts->view()}), tree.back(), stream, mr);
    evidence_compute.close();
    utility::evidence_op_range evidence_mask;
    if (utility::evidence_op_plan_active()) { evidence_mask.open("bools_to_mask"); }
    auto mask = cudf::bools_to_mask(valid->view(), stream, mr);
    evidence_mask.close();
    window->set_null_mask(std::move(*mask.first), mask.second);
  }
  return window;
}

}  // namespace

ordered_window_task::ordered_window_task(cudf::aggregation::Kind kind,
                                         std::vector<cudf::size_type> partition_column_indices,
                                         std::vector<cudf::size_type> order_column_indices,
                                         std::vector<cudf::order> column_orders,
                                         std::optional<cudf::size_type> argument_index,
                                         cudf::size_type kept_columns,
                                         std::vector<cudf::data_type> input_data_types)
  : fold_task(task_ordering::preserve),
    _kind(kind),
    _partition_column_indices(std::move(partition_column_indices)),
    _order_column_indices(std::move(order_column_indices)),
    _column_orders(std::move(column_orders)),
    _argument_index(argument_index),
    _kept_columns(kept_columns),
    _input_data_types(std::move(input_data_types))
{
  auto const in_range = [&](cudf::size_type index) {
    return index >= 0 && static_cast<std::size_t>(index) < _input_data_types.size();
  };
  GQE_EXPECTS(is_supported_kind(_kind),
              "qep::ordered_window_task: the window function must be RANK, ROW_NUMBER, LAG or a "
              "running SUM, MIN or MAX",
              std::invalid_argument);
  GQE_EXPECTS(!_partition_column_indices.empty(),
              "qep::ordered_window_task: a window needs a partition key column (a constant one "
              "without PARTITION BY)",
              std::invalid_argument);
  GQE_EXPECTS(_order_column_indices.size() == _column_orders.size(),
              "qep::ordered_window_task: order keys and directions must have equal lengths",
              std::invalid_argument);
  GQE_EXPECTS(_kind == cudf::aggregation::RANK || !_order_column_indices.empty(),
              "qep::ordered_window_task: ROW_NUMBER, LAG and running windows need an order key",
              std::invalid_argument);
  GQE_EXPECTS(_argument_index.has_value() == takes_argument(_kind),
              "qep::ordered_window_task: LAG, SUM, MIN and MAX take one argument, RANK and "
              "ROW_NUMBER none",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_partition_column_indices, in_range) &&
                std::ranges::all_of(_order_column_indices, in_range) &&
                (!_argument_index.has_value() || in_range(*_argument_index)),
              "qep::ordered_window_task: a column index is out of range",
              std::invalid_argument);
  GQE_EXPECTS(
    _kept_columns >= 0 && static_cast<std::size_t>(_kept_columns) <= _input_data_types.size(),
    "qep::ordered_window_task: the kept columns exceed the input",
    std::invalid_argument);
  for (auto const index : _order_column_indices) {
    auto const type = _input_data_types[static_cast<std::size_t>(index)].id();
    GQE_EXPECTS(type != cudf::type_id::FLOAT32,
                "qep::ordered_window_task: FLOAT32 order keys are not supported",
                std::invalid_argument);
  }
  if (_argument_index.has_value() && _kind == cudf::aggregation::LAG) {
    auto const type = _input_data_types[static_cast<std::size_t>(*_argument_index)];
    GQE_EXPECTS(cudf::is_fixed_width(type) && type.id() != cudf::type_id::FLOAT32,
                "qep::ordered_window_task: LAG supports fixed-width arguments other than FLOAT32",
                std::invalid_argument);
  }
  // F34 (decision (b)): no floating, decimal or string running windows; gqe-cli lowers exact
  // DECIMAL sums to integers.
  if (_argument_index.has_value() && is_running_kind(_kind)) {
    auto const type = _input_data_types[static_cast<std::size_t>(*_argument_index)];
    GQE_EXPECTS(_kind == cudf::aggregation::SUM
                  ? is_signed_integer(type)
                  : is_signed_integer(type) || cudf::is_timestamp(type),
                "qep::ordered_window_task: a running SUM takes integer arguments, a running MIN "
                "or MAX integer, DATE or TIMESTAMP arguments",
                std::invalid_argument);
  }
}

std::vector<cudf::data_type> ordered_window_task::output_data_types() const
{
  std::vector<cudf::data_type> types(_input_data_types.begin(),
                                     _input_data_types.begin() + _kept_columns);
  // BIGINT for RANK, ROW_NUMBER and (F34) a running SUM; the argument's type for LAG, MIN, MAX.
  types.push_back(_argument_index.has_value() && _kind != cudf::aggregation::SUM
                    ? _input_data_types[static_cast<std::size_t>(*_argument_index)]
                    : cudf::data_type(cudf::type_id::INT64));
  return types;
}

std::unique_ptr<task> ordered_window_task::clone() const
{
  return std::make_unique<ordered_window_task>(_kind,
                                               _partition_column_indices,
                                               _order_column_indices,
                                               _column_orders,
                                               _argument_index,
                                               _kept_columns,
                                               _input_data_types);
}

state_container ordered_window_task::initialize(context_reference,
                                                query_stream const&,
                                                rmm::device_async_resource_ref) const
{
  utility::nvtx_scoped_range range{"qep::ordered_window_task::initialize"};
  // Opt-in evidence: initialization only builds host state.
  utility::evidence_op_inventory(0, "initialize_host_only");
  return state_container_builder()
    .add_state(state_kind::task_private{std::make_unique<ordered_window_accumulator>()})
    .build();
}

void ordered_window_task::next(state_container_view inputs,
                               state_container_view accumulator,
                               context_reference,
                               query_stream const&,
                               rmm::device_async_resource_ref) const
{
  utility::nvtx_scoped_range range{"qep::ordered_window_task::next"};
  // Opt-in evidence: `next` only retains the chunk.
  utility::evidence_op_inventory(0, "retain_chunk");
  GQE_EXPECTS(inputs.size() == _input_data_types.size(),
              "qep::ordered_window_task::next: input column count does not match the schema");
  auto const table = to_table_view(inputs);
  GQE_EXPECTS(table.has_value(),
              "qep::ordered_window_task::next: input must have regular-table shape");
  for (cudf::size_type index = 0; index < table->num_columns(); ++index) {
    GQE_EXPECTS(table->column(index).type() == _input_data_types[static_cast<std::size_t>(index)],
                "qep::ordered_window_task::next: input column type does not match the schema");
  }
  auto& accumulator_data = get_task_private_state<ordered_window_accumulator>(accumulator, 0);
  {
    std::scoped_lock const guard{accumulator_data.mutex};
    accumulator_data.chunks.push_back(make_mutable_state_copy(inputs));
  }
  // Opt-in evidence: the chunk is retained for finalize, without device work.
  utility::evidence_mark(
    "call_outcome", utility::evidence_current_task_label(), "next", "deferred");
}

state_container ordered_window_task::finalize(state_container&& accumulator,
                                              context_reference,
                                              query_stream const& stream_handle,
                                              rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  utility::nvtx_scoped_range range{"qep::ordered_window_task::finalize"};
  auto& accumulator_data  = get_task_private_state<ordered_window_accumulator>(accumulator, 0);
  auto const output_types = output_data_types();

  // The sorted input: the one chunk with rows. Normalization keeps this ordering-preserving path
  // single-chunk; several chunks with rows would have no common order, so they fail loudly.
  std::optional<std::size_t> input_chunk;
  for (std::size_t index = 0; index < accumulator_data.chunks.size(); ++index) {
    if (get_row_count(accumulator_data.chunks[index]) == 0) { continue; }
    GQE_EXPECTS(!input_chunk.has_value(),
                "qep::ordered_window_task::finalize: the sorted input arrived in more than one "
                "chunk with rows",
                std::logic_error);
    input_chunk = index;
  }
  if (!input_chunk.has_value()) {
    // Typed empty result: no input, or only empty chunks (Codex F19 review #9).
    utility::evidence_op_inventory(0, "empty_input");
    return make_empty_state_container(output_types);
  }
  auto const& chunk = accumulator_data.chunks[*input_chunk];
  auto const input  = to_table_view(chunk);
  assert(input.has_value());
  auto const rows = input->num_rows();
  // cuDF's grouped scan computes `rows + 1` in size_type (Codex F19 review #12).
  GQE_EXPECTS(rows < std::numeric_limits<cudf::size_type>::max(),
              "qep::ordered_window_task: an ordered window over 2^31 - 1 rows or more is not "
              "supported",
              std::invalid_argument);

  // The FLOAT64 order keys and LAG argument checked for NaN, infinities and -0.0.
  std::vector<std::pair<cudf::size_type, char const*>> float_checks;
  for (auto const index : _order_column_indices) {
    if (_input_data_types[static_cast<std::size_t>(index)].id() == cudf::type_id::FLOAT64) {
      float_checks.emplace_back(index, "order key");
    }
  }
  if (_kind == cudf::aggregation::LAG &&
      _input_data_types[static_cast<std::size_t>(*_argument_index)].id() ==
        cudf::type_id::FLOAT64) {
    float_checks.emplace_back(*_argument_index, "LAG argument");
  }
  bool const check_unique = needs_unique_keys(_kind);
  // F34: the validity of a running window is rebuilt from its COUNT_VALID scan only if the
  // argument holds NULL (the null count is metadata).
  bool const rebuild_validity =
    is_running_kind(_kind) && input->column(*_argument_index).null_count() > 0;
  // Opt-in evidence: two sites per float check (`compute_column`, `reduce`), one
  // `distinct_count` site for the uniqueness check, the window's sites (`groupby_scan` and `cast`
  // for RANK and ROW_NUMBER, `grouped_rolling_window` for LAG; F34: `cast`, `groupby_scan`,
  // `minmax` and `cast` for a running SUM, `groupby_scan` for MIN and MAX, plus `compute_column`
  // and `bools_to_mask` when the validity is rebuilt) and one copy of the kept columns.
  if (utility::evidence_enabled()) {
    std::size_t window_sites = _kind == cudf::aggregation::LAG ? 1 : 2;
    if (is_running_kind(_kind)) {
      window_sites = (_kind == cudf::aggregation::SUM ? 4 : 1) + (rebuild_validity ? 2 : 0);
    }
    utility::evidence_op_inventory(2 * float_checks.size() + (check_unique ? 1 : 0) + window_sites +
                                   1);
  }

  // A DESC order key holds no NULL (Codex F19 review #2). The null count is metadata.
  for (std::size_t key = 0; key < _order_column_indices.size(); ++key) {
    if (_column_orders[key] != cudf::order::DESCENDING) { continue; }
    GQE_EXPECTS(input->column(_order_column_indices[key]).null_count() == 0,
                "GQE ordered window: a descending order key holds NULL, whose placement in a "
                "plain DESC differs between DataFusion's plan and DuckDB (F19a refuses it)",
                std::invalid_argument);
  }
  for (auto const& [index, role] : float_checks) {
    check_ordered_float(input->column(index), role, stream, mr);
  }

  auto const partition_keys = input->select(_partition_column_indices);
  if (check_unique) {
    std::vector<cudf::size_type> key_indices(_partition_column_indices);
    key_indices.insert(
      key_indices.end(), _order_column_indices.begin(), _order_column_indices.end());
    utility::evidence_op_range evidence_distinct;
    if (utility::evidence_op_plan_active()) { evidence_distinct.open("distinct_count"); }
    auto const distinct =
      cudf::distinct_count(input->select(key_indices), cudf::null_equality::EQUAL, stream);
    evidence_distinct.close();
    GQE_EXPECTS(distinct == rows,
                "GQE ordered window: ROW_NUMBER, LAG and running SUM/MIN/MAX need unique "
                "(PARTITION BY, ORDER BY) values; ties have no defined order (F19a refuses them)",
                std::invalid_argument);
  }

  std::unique_ptr<cudf::column> window;
  if (_kind == cudf::aggregation::LAG) {
    // LAG(x, 1): cuDF's preceding window includes the current row, so the previous row needs a
    // preceding window of 2 (Codex F19 review #10). Out of the partition: NULL.
    utility::evidence_op_range evidence_lag;
    if (utility::evidence_op_plan_active()) { evidence_lag.open("grouped_rolling_window"); }
    window = cudf::grouped_rolling_window(partition_keys,
                                          input->column(*_argument_index),
                                          /*preceding_window=*/2,
                                          /*following_window=*/0,
                                          /*min_periods=*/1,
                                          *cudf::make_lag_aggregation<cudf::rolling_aggregation>(1),
                                          stream,
                                          mr);
    evidence_lag.close();
  } else if (is_running_kind(_kind)) {
    window = running_window(
      _kind, partition_keys, input->column(*_argument_index), rebuild_validity, stream, mr);
  } else {
    // The input is sorted by (partition keys, order keys): a presorted grouped scan. RANK: MIN
    // rank of the order keys (one key, or a struct of them; peers are equal rows, NULLs equal).
    // ROW_NUMBER: the INCLUDE count of the rows so far (NULL order keys counted, Codex F19 review
    // #8). RANK without an order key (all order keys were partition keys) ranks the partition key
    // itself, which is constant in its partition: 1 everywhere.
    cudf::groupby::groupby grouped(partition_keys, cudf::null_policy::INCLUDE, cudf::sorted::YES);
    std::vector<cudf::column_view> order_children;
    for (auto const index : _order_column_indices) {
      order_children.push_back(input->column(index));
    }
    if (order_children.empty()) { order_children.push_back(partition_keys.column(0)); }
    cudf::column_view const values =
      order_children.size() == 1
        ? order_children.front()
        : cudf::column_view(
            cudf::data_type(cudf::type_id::STRUCT), rows, nullptr, nullptr, 0, 0, order_children);
    std::vector<cudf::groupby::scan_request> requests(1);
    requests[0].values = values;
    if (_kind == cudf::aggregation::RANK) {
      requests[0].aggregations.push_back(
        cudf::make_rank_aggregation<cudf::groupby_scan_aggregation>(
          cudf::rank_method::MIN, cudf::order::ASCENDING, cudf::null_policy::INCLUDE));
    } else {
      requests[0].aggregations.push_back(
        cudf::make_count_aggregation<cudf::groupby_scan_aggregation>(cudf::null_policy::INCLUDE));
    }
    utility::evidence_op_range evidence_scan;
    if (utility::evidence_op_plan_active()) { evidence_scan.open("groupby_scan"); }
    auto scanned = grouped.scan(requests, stream, mr);
    evidence_scan.close();
    auto& result = scanned.second.front().results.front();
    // BIGINT, as DuckDB (Codex F19 review #8).
    utility::evidence_op_range evidence_cast;
    if (utility::evidence_op_plan_active()) { evidence_cast.open("cast"); }
    window = cudf::cast(result->view(), cudf::data_type(cudf::type_id::INT64), stream, mr);
    evidence_cast.close();
  }

  // The kept input columns, copied in order, then the window column.
  std::vector<cudf::size_type> kept(static_cast<std::size_t>(_kept_columns));
  for (cudf::size_type index = 0; index < _kept_columns; ++index) {
    kept[static_cast<std::size_t>(index)] = index;
  }
  auto const kept_view = input->select(kept);
  utility::evidence_op_range evidence_copy;
  std::vector<evidence_offsets_adjust> evidence_adjust;
  if (utility::evidence_op_plan_active()) {
    auto const payload = evidence_table_payload(kept_view, stream);
    evidence_adjust    = evidence_offsets_adjust_plan(kept_view, stream);
    evidence_copy.open_copy(utility::evidence_copy_direction::d2d, payload, payload.total() == 0);
  }
  auto output = copy_table_with_evidence(kept_view, evidence_adjust, stream, mr).release();
  evidence_copy.close();
  output.push_back(std::move(window));

  GQE_LOG_TRACE("Finalize QEP ordered window: kind={}, rows={}, chunks={}",
                static_cast<int>(_kind),
                rows,
                accumulator_data.chunks.size());
  auto result =
    state_container_builder().add_state(cudf::table(std::move(output)), stream_handle).build();
  order_deallocation_after_stream_use(chunk, stream_handle);
  return result;
}

}  // namespace qep
}  // namespace gqe
