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

#include <gqe/qep/operator/hash_aggregate.hpp>

#include "apply_concat_apply_aggregate_common.hpp"
#include "materialized_chunks.hpp"

#include <gqe/aggregation.hpp>
#include <gqe/executor/groupby.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {

namespace {

/**
 * @brief Retained partial chunks for one hash-aggregate fold.
 *
 * `mutex` protects `chunks`, `input_row_count`, and their joint update in `next`. The executor
 * calls `finalize` only after all concurrent `next` calls finish, so finalization needs no latch.
 */
struct hash_aggregate_accumulator : public task_private_state {
  std::mutex mutex;  ///< Protects `chunks`, `input_row_count`, and their joint update in `next`.
  std::vector<state_container> chunks;
  int64_t input_row_count{0};
};

[[nodiscard]] bool is_supported_aggregation(cudf::aggregation::Kind kind)
{
  switch (kind) {
    case cudf::aggregation::SUM:
    case cudf::aggregation::COUNT_VALID:
    case cudf::aggregation::COUNT_ALL:
    case cudf::aggregation::MIN:
    case cudf::aggregation::MAX: return true;
    default: return false;
  }
}

void validate_configuration(
  std::span<cudf::size_type const> key_indices,
  std::span<std::pair<cudf::aggregation::Kind, cudf::size_type> const> value_indices,
  bool allow_count_aggregations,
  std::optional<std::size_t> output_type_count = std::nullopt)
{
  GQE_EXPECTS(!key_indices.empty(),
              "hash_aggregate_task: at least one grouping key is required",
              std::invalid_argument);
  if (output_type_count.has_value()) {
    GQE_EXPECTS(*output_type_count == key_indices.size() + value_indices.size(),
                "hash_aggregate_task: output type count must equal key count plus aggregate count",
                std::invalid_argument);
  }
  for (auto const& [kind, index] : value_indices) {
    static_cast<void>(index);
    auto const is_count =
      kind == cudf::aggregation::COUNT_VALID || kind == cudf::aggregation::COUNT_ALL;
    GQE_EXPECTS(
      is_supported_aggregation(kind) && (allow_count_aggregations || !is_count),
      std::format("hash_aggregate_task: unsupported aggregation kind {}", static_cast<int>(kind)),
      std::invalid_argument);
  }
}

void validate_indices(
  cudf::table_view table,
  std::span<cudf::size_type const> key_indices,
  std::span<std::pair<cudf::aggregation::Kind, cudf::size_type> const> value_indices)
{
  auto const num_columns = table.num_columns();
  for (auto const index : key_indices) {
    GQE_EXPECTS(index >= 0 && index < num_columns,
                std::format("hash_aggregate_task: key column index {} is out of range for {} input "
                            "columns",
                            index,
                            num_columns),
                std::out_of_range);
  }
  for (auto const& [kind, index] : value_indices) {
    static_cast<void>(kind);
    GQE_EXPECTS(index >= 0 && index < num_columns,
                std::format("hash_aggregate_task: value column index {} is out of range for {} "
                            "input columns",
                            index,
                            num_columns),
                std::out_of_range);
  }
}

void validate_fold_schema(
  cudf::table_view table,
  std::span<cudf::size_type const> key_indices,
  std::span<std::pair<cudf::aggregation::Kind, cudf::size_type> const> value_indices,
  std::span<cudf::data_type const> final_output_types)
{
  GQE_EXPECTS(
    table.num_columns() == static_cast<cudf::size_type>(key_indices.size() + value_indices.size()),
    "hash_aggregate_task: partial column count must equal key count plus aggregate count",
    std::invalid_argument);
  validate_indices(table, key_indices, value_indices);

  for (std::size_t i = 0; i < key_indices.size(); ++i) {
    auto const expected = cudf::column_view{final_output_types[i], 0, nullptr, nullptr, 0, 0, {}};
    GQE_EXPECTS(cudf::have_same_types(table.column(key_indices[i]), expected),
                "hash_aggregate_task: partial key type does not match final key type",
                std::invalid_argument);
  }
  for (std::size_t i = 0; i < value_indices.size(); ++i) {
    auto const [kind, index] = value_indices[i];
    auto const result_type   = gqe::detail::compute_target_type(table.column(index).type(), kind);
    auto const actual        = cudf::column_view{result_type, 0, nullptr, nullptr, 0, 0, {}};
    auto const expected =
      cudf::column_view{final_output_types[key_indices.size() + i], 0, nullptr, nullptr, 0, 0, {}};
    GQE_EXPECTS(cudf::have_same_types(actual, expected),
                "hash_aggregate_task: combine result type does not match declared final type",
                std::invalid_argument);
  }
}

[[nodiscard]] std::vector<cudf::groupby::aggregation_request> make_requests(
  cudf::table_view table,
  std::span<std::pair<cudf::aggregation::Kind, cudf::size_type> const> value_indices)
{
  std::vector<cudf::groupby::aggregation_request> requests;
  requests.reserve(value_indices.size());
  for (auto const& [kind, index] : value_indices) {
    std::vector<std::unique_ptr<cudf::groupby_aggregation>> aggregations;
    aggregations.push_back(make_groupby_aggregation(kind));
    requests.push_back(
      cudf::groupby::aggregation_request{table.column(index), std::move(aggregations)});
  }
  return requests;
}

[[nodiscard]] cudf::table aggregate(
  cudf::table_view table,
  std::span<cudf::size_type const> key_indices,
  std::span<std::pair<cudf::aggregation::Kind, cudf::size_type> const> value_indices,
  cudf::column_view active_mask,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr)
{
  auto const stream = stream_handle.ref();
  std::vector<cudf::column_view> key_columns;
  key_columns.reserve(key_indices.size());
  for (auto const index : key_indices) {
    key_columns.push_back(table.column(index));
  }
  auto requests = make_requests(table, value_indices);

  groupby::groupby grouped{cudf::table_view{key_columns}};
  auto [key_result, aggregate_results] = grouped.aggregate(requests, active_mask, stream, mr);
  auto result_columns                  = key_result->release();
  for (auto& result : aggregate_results) {
    GQE_EXPECTS(result.results.size() == 1,
                "hash_aggregate_task: group-by aggregation returned an unexpected result count");
    result_columns.push_back(std::move(result.results.front()));
  }
  return cudf::table(std::move(result_columns));
}

/**
 * @brief Whether a SUM over one `partial` value gives exactly that value as `final_type`: the
 * same type, an integer widened to a wider integer of compatible signedness (COUNT partials to
 * INT64), or a decimal widened to a wider decimal of the same scale (UC08 E1, check 3).
 */
[[nodiscard]] bool is_exact_widening(cudf::data_type partial, cudf::data_type final_type)
{
  if (partial == final_type) { return true; }
  if (cudf::is_integral_not_bool(partial) && cudf::is_integral_not_bool(final_type)) {
    auto const wider = cudf::size_of(final_type) > cudf::size_of(partial);
    // Signed to unsigned is never exact; unsigned to a strictly wider signed type is.
    if (cudf::is_signed(partial)) { return wider && cudf::is_signed(final_type); }
    return wider;
  }
  if (cudf::is_fixed_point(partial) && cudf::is_fixed_point(final_type)) {
    return partial.scale() == final_type.scale() &&
           cudf::size_of(final_type) >= cudf::size_of(partial);
  }
  return false;
}

/**
 * @brief Whether the concat finalize may replace the regroup for these partial columns (UC08 E1,
 * check 3). Every combining kind must return the one value of a group unchanged: SUM, MIN or MAX
 * (any other kind, such as COUNT over a partial or PRODUCT, regroups). Each value column must have
 * its final type already, or, for SUM, widen exactly to it (COUNT partials INT32 to INT64).
 */
[[nodiscard]] bool concat_types_match(
  cudf::table_view partial,
  std::span<cudf::size_type const> key_indices,
  std::span<std::pair<cudf::aggregation::Kind, cudf::size_type> const> value_indices,
  std::span<cudf::data_type const> final_output_types)
{
  for (std::size_t i = 0; i < value_indices.size(); ++i) {
    auto const [kind, index] = value_indices[i];
    if (kind != cudf::aggregation::SUM && kind != cudf::aggregation::MIN &&
        kind != cudf::aggregation::MAX) {
      return false;
    }
    auto const partial_type   = partial.column(index).type();
    auto const final_type     = final_output_types[key_indices.size() + i];
    bool const same           = partial_type == final_type;
    bool const exactly_summed = kind == cudf::aggregation::SUM &&
                                is_exact_widening(partial_type, final_type);
    if (!same && !exactly_summed) { return false; }
  }
  return true;
}

/** @brief Whether finalize checks that concatenated keys are unique (UC08 E1, check 5). */
[[nodiscard]] bool key_disjoint_check_enabled()
{
#ifndef NDEBUG
  return true;
#else
  auto const* value = std::getenv("GQE_TEST_CHECK_KEY_DISJOINT");
  return value != nullptr && value[0] == '1';
#endif
}

}  // namespace

hash_partial_aggregate_task::hash_partial_aggregate_task(
  std::vector<cudf::size_type> key_indices,
  std::vector<std::pair<cudf::aggregation::Kind, cudf::size_type>> value_indices)
  : _key_indices(std::move(key_indices)), _value_indices(std::move(value_indices))
{
  validate_configuration(_key_indices, _value_indices, /*allow_count_aggregations=*/true);

  auto layout                 = detail::make_aggregate_input_layout(_key_indices, _value_indices);
  _materialized_indices       = std::move(layout.materialized_indices);
  _materialized_key_indices   = std::move(layout.materialized_key_indices);
  _materialized_value_indices = std::move(layout.materialized_value_indices);
}

std::unique_ptr<task> hash_partial_aggregate_task::clone() const
{
  return std::make_unique<hash_partial_aggregate_task>(_key_indices, _value_indices);
}

std::optional<state_container> hash_partial_aggregate_task::next(
  state_container_view inputs,
  context_reference /* ctx_ref */,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"hash_partial_aggregate_task::next"};

  // Opt-in evidence: the gather sites, a mask normalization for masked input, then `groupby`.
  if (utility::evidence_enabled()) {
    auto const logical = logical_table_view::try_from(inputs);
    if (logical.has_value()) {
      utility::evidence_op_inventory(
        evidence_materialization_op_count(*logical, _materialized_indices, /*compacted=*/false) +
        (logical->valid_mask().has_value() ? 1 : 0) + 1);
    } else {
      utility::evidence_record_loss();
    }
  }
  auto materialized =
    detail::materialize_aggregate_input(inputs, _materialized_indices, stream_handle, mr);
  auto const input = materialized.view();
  validate_indices(input.table, _materialized_key_indices, _materialized_value_indices);
  auto normalized =
    detail::normalize_active_mask(input.mask, stream_handle, mr, /*evidence_site=*/input.has_mask);
  // Opt-in evidence: the GQE hash group-by marks its stages inside this range with `op_dispatch`
  // marks: `active_keys`, `map_init`, `insert`, `select_slots`/`init_results`,
  // `compute_aggregates`, optional `direct_aggregates`/`select_slots`, then one
  // `gather_fixed`/`gather_strings` per extracted column.
  utility::evidence_op_range evidence_groupby;
  if (utility::evidence_op_plan_active()) {
    evidence_groupby.open("groupby", input.table.num_rows() == 0);
  }
  auto result = aggregate(input.table,
                          _materialized_key_indices,
                          _materialized_value_indices,
                          normalized.view,
                          stream_handle,
                          mr);
  evidence_groupby.close();

  GQE_LOG_TRACE(
    "Apply QEP hash partial aggregate: input_rows={}, input_columns={}, "
    "input_has_valid_mask={}, output_groups={}",
    input.table.num_rows(),
    materialized.logical_column_count,
    input.has_mask,
    result.num_rows());
  auto output = state_container_builder().add_state(std::move(result), stream_handle).build();
  order_deallocation_after_stream_use(inputs, stream_handle);
  return output;
}

hash_aggregate_task::hash_aggregate_task(
  std::vector<cudf::size_type> key_indices,
  std::vector<std::pair<cudf::aggregation::Kind, cudf::size_type>> value_indices,
  std::vector<cudf::data_type> final_output_types)
  : _key_indices(std::move(key_indices)),
    _value_indices(std::move(value_indices)),
    _final_output_types(std::move(final_output_types))
{
  validate_configuration(_key_indices,
                         _value_indices,
                         /*allow_count_aggregations=*/false,
                         _final_output_types.size());
}

std::unique_ptr<task> hash_aggregate_task::clone() const
{
  auto copy =
    std::make_unique<hash_aggregate_task>(_key_indices, _value_indices, _final_output_types);
  copy->set_key_disjoint_partials(_key_disjoint);
  return copy;
}

state_container hash_aggregate_task::initialize(context_reference /* ctx_ref */,
                                                query_stream const&,
                                                rmm::device_async_resource_ref /* mr */) const
{
  utility::nvtx_scoped_range range{"hash_aggregate_task::initialize"};
  // Opt-in evidence: initialization only builds host state.
  utility::evidence_op_inventory(0, "initialize_host_only");
  GQE_LOG_TRACE("Initialize QEP hash aggregate: key_count={}, aggregate_count={}",
                _key_indices.size(),
                _value_indices.size());
  return state_container_builder()
    .add_state(state_kind::task_private{std::make_unique<hash_aggregate_accumulator>()})
    .build();
}

void hash_aggregate_task::next(state_container_view inputs,
                               state_container_view accumulator,
                               context_reference /* ctx_ref */,
                               query_stream const&,
                               rmm::device_async_resource_ref /* mr */) const
{
  utility::nvtx_scoped_range range{"hash_aggregate_task::next"};
  // Opt-in evidence: `next` only retains the chunk.
  utility::evidence_op_inventory(0, "retain_chunk");
  auto const input = detail::resolve_aggregate_input(inputs, /*is_mask_allowed=*/false);
  validate_fold_schema(input.table, _key_indices, _value_indices, _final_output_types);
  auto& accumulator_data = get_task_private_state<hash_aggregate_accumulator>(accumulator, 0);

  {
    std::scoped_lock const guard{accumulator_data.mutex};
    if (!accumulator_data.chunks.empty()) {
      auto const first = to_table_view(accumulator_data.chunks.front());
      assert(first.has_value());
      GQE_EXPECTS(cudf::have_same_types(*first, input.table),
                  "hash_aggregate_task: partial chunk schemas do not match",
                  std::invalid_argument);
    }
    accumulator_data.chunks.push_back(make_mutable_state_copy(inputs));
    accumulator_data.input_row_count += input.table.num_rows();
  }
  // Opt-in evidence: the chunk is retained for finalize, without device work.
  utility::evidence_mark(
    "call_outcome", utility::evidence_current_task_label(), "next", "deferred");

  GQE_LOG_TRACE("Fold QEP hash aggregate chunk: chunk_rows={}, chunk_columns={}",
                input.table.num_rows(),
                input.table.num_columns());
}

state_container hash_aggregate_task::finalize(state_container&& accumulator,
                                              context_reference /* ctx_ref */,
                                              query_stream const& stream_handle,
                                              rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"hash_aggregate_task::finalize"};
  auto& accumulator_data = get_task_private_state<hash_aggregate_accumulator>(accumulator, 0);

  // UC08 E1 (S1): key-disjoint partials are concatenated without a regroup when their value types
  // allow it (check 3); empty partials are dropped first (check 4).
  if (_key_disjoint && !accumulator_data.chunks.empty()) {
    auto const first = to_table_view(accumulator_data.chunks.front());
    assert(first.has_value());
    if (concat_types_match(*first, _key_indices, _value_indices, _final_output_types)) {
      return finalize_key_disjoint(accumulator_data.chunks, stream_handle, mr);
    }
    GQE_LOG_DEBUG(
      "Finalize QEP hash aggregate: key-disjoint partials regrouped (a combining kind other than "
      "SUM, MIN or MAX, or a value type that does not widen exactly to its final type)");
  }
  // Opt-in evidence: the concatenation sites, then one `groupby` site.
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(
      accumulator_data.chunks.empty()
        ? 0
        : detail::evidence_materialized_chunks_op_count(accumulator_data.chunks) + 1,
        "empty_input");
  }
  if (accumulator_data.chunks.empty()) {
    GQE_LOG_TRACE("Finalize QEP hash aggregate: chunk_count=0, input_rows=0, output_groups=0");
    return make_empty_state_container(_final_output_types);
  }

  auto const chunk_count = accumulator_data.chunks.size();
  auto concatenated =
    detail::concatenate_materialized_chunks(accumulator_data.chunks, stream_handle, mr);

  utility::evidence_op_range evidence_groupby;
  if (utility::evidence_op_plan_active()) {
    evidence_groupby.open("groupby", concatenated.table->num_rows() == 0);
  }
  auto result = aggregate(concatenated.table->view(),
                          _key_indices,
                          _value_indices,
                          cudf::column_view{},
                          stream_handle,
                          mr);
  evidence_groupby.close();

  GQE_LOG_TRACE("Finalize QEP hash aggregate: chunk_count={}, input_rows={}, output_groups={}",
                chunk_count,
                accumulator_data.input_row_count,
                result.num_rows());
  return state_container_builder().add_state(std::move(result), stream_handle).build();
}

state_container hash_aggregate_task::finalize_key_disjoint(std::vector<state_container>& chunks,
                                                           query_stream const& stream_handle,
                                                           rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  std::vector<state_container> present;
  present.reserve(chunks.size());
  for (auto& chunk : chunks) {
    if (get_row_count(chunk) > 0) { present.push_back(std::move(chunk)); }
  }
  chunks.clear();
  if (utility::evidence_enabled()) {
    std::size_t casts = 0;
    if (!present.empty()) {
      auto const first = to_table_view(present.front());
      for (std::size_t i = 0; i < _value_indices.size(); ++i) {
        casts += first->column(_value_indices[i].second).type() ==
                     _final_output_types[_key_indices.size() + i]
                   ? 0
                   : 1;
      }
    }
    utility::evidence_op_inventory(
      present.empty() ? 0 : detail::evidence_materialized_chunks_op_count(present) + casts,
      "empty_input");
  }
  if (present.empty()) {
    GQE_LOG_TRACE("Finalize QEP hash aggregate: key-disjoint, all partials empty");
    return make_empty_state_container(_final_output_types);
  }

  auto const chunk_count = present.size();
  auto concatenated      = detail::concatenate_materialized_chunks(present, stream_handle, mr);
  auto const num_columns = concatenated.table->num_columns();
  auto columns           = concatenated.table->release();
  std::vector<std::size_t> uses(static_cast<std::size_t>(num_columns), 0);
  for (auto const index : _key_indices) {
    ++uses[static_cast<std::size_t>(index)];
  }
  for (auto const& [kind, index] : _value_indices) {
    static_cast<void>(kind);
    ++uses[static_cast<std::size_t>(index)];
  }
  auto const output_column = [&](cudf::size_type index) -> std::unique_ptr<cudf::column> {
    auto& remaining = uses[static_cast<std::size_t>(index)];
    --remaining;
    // A repeated index is copied until its last use, which takes the column.
    if (remaining > 0) {
      return std::make_unique<cudf::column>(
        columns[static_cast<std::size_t>(index)]->view(), stream, mr);
    }
    return std::move(columns[static_cast<std::size_t>(index)]);
  };

  std::vector<std::unique_ptr<cudf::column>> result_columns;
  result_columns.reserve(_key_indices.size() + _value_indices.size());
  for (auto const index : _key_indices) {
    result_columns.push_back(output_column(index));
  }
  for (std::size_t i = 0; i < _value_indices.size(); ++i) {
    auto const final_type = _final_output_types[_key_indices.size() + i];
    auto column           = output_column(_value_indices[i].second);
    if (column->type() != final_type) {
      column = cudf::cast(column->view(), final_type, stream, mr);
    }
    result_columns.push_back(std::move(column));
  }
  cudf::table result{std::move(result_columns)};

  if (key_disjoint_check_enabled()) {
    std::vector<cudf::column_view> keys;
    keys.reserve(_key_indices.size());
    for (std::size_t i = 0; i < _key_indices.size(); ++i) {
      keys.push_back(result.view().column(static_cast<cudf::size_type>(i)));
    }
    // NULL keys are equal, as in the groupby; NaN keys count as distinct, so the check never
    // rejects a correct result.
    auto const distinct = cudf::distinct_indices(cudf::table_view{keys},
                                                 cudf::duplicate_keep_option::KEEP_ANY,
                                                 cudf::null_equality::EQUAL,
                                                 cudf::nan_equality::UNEQUAL,
                                                 stream,
                                                 mr)
                            ->size();
    GQE_EXPECTS(distinct == result.num_rows(),
                std::format("hash_aggregate_task: key-disjoint partials share keys ({} rows, {} "
                            "distinct keys)",
                            result.num_rows(),
                            distinct),
                std::logic_error);
  }

  GQE_LOG_TRACE(
    "Finalize QEP hash aggregate: key-disjoint concat, chunk_count={}, output_groups={}",
    chunk_count,
    result.num_rows());
  return state_container_builder().add_state(std::move(result), stream_handle).build();
}

}  // namespace qep
}  // namespace gqe
