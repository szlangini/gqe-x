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

#include <gqe/storage/oneshot_in_memory_reader.hpp>
#include <gqe/storage/lightweight_column.hpp>

#include "in_memory_common.hpp"
#include "scan_late_materialization.hpp"
#include "source_work_split.hpp"

#include <gqe/expression/expression.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/query_context.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/utilities/traits.hpp>

#include <arrow/compute/expression.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gqe::storage {

namespace {

struct oneshot_in_memory_iterator_private : qep::task_private_state {
  std::mutex mutex;
  bool emitted                    = false;
  cudf::size_type count_only_rows = 0;
  std::vector<cudf::size_type> column_indexes;
  std::unique_ptr<pruning_results_t> pruning_results;
  std::optional<detail::scan_lm_plan> scan_plan;  ///< Late materialization, if the read qualifies.
  std::optional<detail::scan_topk_plan> topk_plan;  ///< Top-k threshold feedback, if it applies.
};

}  // namespace

cudf::data_type detail::cudf_type_of(column_base const& column)
{
  switch (column.layout()) {
    case column_layout::contiguous:
      return dynamic_cast<contiguous_column_interface const&>(column).view().type();
    case column_layout::compressed_sliced:
      return dynamic_cast<compressed_sliced_column_interface const&>(column)
        .data_buffer_view()
        .element_type();
    case column_layout::string_compressed_sliced:
    case column_layout::large_string_compressed_sliced:
      return cudf::data_type{cudf::type_id::STRING};
    case column_layout::lightweight:
      return dynamic_cast<lightweight_column_interface const&>(column).type();
  }
  throw std::logic_error("unknown in-memory column type");
}

oneshot_in_memory_read_task::oneshot_in_memory_read_task(
  std::vector<row_group_interface const*> row_groups,
  std::vector<cudf::size_type> column_indexes,
  std::vector<cudf::data_type> output_data_types,
  std::unique_ptr<gqe::expression> partial_filter)
  : _row_groups(std::move(row_groups)),
    _column_indexes(std::move(column_indexes)),
    _output_data_types(std::move(output_data_types)),
    _partial_filter(std::move(partial_filter))
{
  GQE_EXPECTS(
    std::all_of(
      _row_groups.cbegin(), _row_groups.cend(), [](auto const* rg) { return rg != nullptr; }),
    "oneshot_in_memory_read_task: row groups must not contain null",
    std::invalid_argument);
  GQE_EXPECTS(_column_indexes.size() == _output_data_types.size(),
              "oneshot_in_memory_read_task: column_indexes and output_data_types must have the "
              "same length",
              std::invalid_argument);
  GQE_EXPECTS(
    std::ranges::none_of(
      _output_data_types,
      [](auto type) { return type.id() != cudf::type_id::EMPTY && cudf::is_nested(type); }),
    "oneshot_in_memory_read_task: nested LIST and STRUCT columns are not supported because "
    "output_data_types does not describe their child schemas",
    std::invalid_argument);
  GQE_EXPECTS(!_column_indexes.empty() || _partial_filter == nullptr,
              "oneshot_in_memory_read_task: partial filters are not supported in count-only mode",
              std::invalid_argument);
}

oneshot_in_memory_read_task::~oneshot_in_memory_read_task() = default;

qep::state_container oneshot_in_memory_read_task::initialize(
  qep::state_container_view inputs,
  context_reference ctx_ref,
  gqe::query_stream const& /* stream_handle */,
  rmm::device_async_resource_ref /* mr */) const
{
  utility::nvtx_scoped_range range{"oneshot_in_memory_read_task::initialize"};
  // Opt-in evidence: zone-map pruning runs on the host.
  gqe::utility::evidence_op_inventory(0, "initialize_host_only");

  GQE_EXPECTS(inputs.empty(),
              "oneshot_in_memory_read_task: source task expects no initialize inputs",
              std::invalid_argument);
  GQE_EXPECTS(ctx_ref._query_context != nullptr,
              "oneshot_in_memory_read_task: query context must not be null",
              std::invalid_argument);
  GQE_EXPECTS(ctx_ref._task_manager_context != nullptr,
              "oneshot_in_memory_read_task: task-manager context must not be null",
              std::invalid_argument);

  std::vector<std::optional<column_layout>> expected_layouts(_column_indexes.size());
  for (auto const* row_group : _row_groups) {
    for (std::size_t i = 0; i < _column_indexes.size(); ++i) {
      auto const column_index = _column_indexes[i];
      GQE_EXPECTS(
        column_index >= 0 && static_cast<int64_t>(column_index) < row_group->num_columns(),
        "oneshot_in_memory_read_task: column index is outside the row-group schema",
        std::out_of_range);
      auto const& column     = row_group->get_column(column_index);
      auto const column_type = detail::cudf_type_of(column);
      GQE_EXPECTS(column_type == _output_data_types[i],
                  "oneshot_in_memory_read_task: requested output type must match the stored column "
                  "type",
                  std::invalid_argument);
      auto const nulls_supported = column.layout() == column_layout::contiguous ||
                                   column.layout() == column_layout::lightweight;
      GQE_EXPECTS(column.null_count() == 0 || nulls_supported,
                  "oneshot_in_memory_read_task: projected column materialization does not support "
                  "null values",
                  std::invalid_argument);
      if (expected_layouts[i]) {
        GQE_EXPECTS(
          column.layout() == *expected_layouts[i] ||
            (detail::is_compressed_string_layout(column.layout()) &&
             detail::is_compressed_string_layout(*expected_layouts[i])) ||
            (detail::is_plain_or_lightweight_layout(column.layout()) &&
             detail::is_plain_or_lightweight_layout(*expected_layouts[i])),
          "oneshot_in_memory_read_task: projected column storage layouts must match across row "
          "groups",
          std::invalid_argument);
      } else {
        expected_layouts[i] = column.layout();
      }
    }
  }

  // H2 item 3: the read's split tasks share the transform of the static filter and its bindings.
  auto* const zone_map_memo =
    ctx_ref._query_context->parameters.zone_map_bind_once ? _zone_map_filter_memo.get() : nullptr;
  std::optional<arrow::compute::Expression> partial_filter;
  if (_partial_filter && zone_map_memo != nullptr) {
    partial_filter = zone_map_memo->transform_static_filter(*_partial_filter);
  } else if (_partial_filter) {
    partial_filter = zone_map_expression_transformer::transform(*_partial_filter);
  }
  // CP3 runtime join filters: each published build range is one more conjunct of the zone-map
  // filter. Each is transformed on its own, so a static filter that cannot be mapped does not
  // discard it; `and_kleene` keeps a partition whose result is unknown, as the transformer's AND.
  // Whether each binding's range became a conjunct (recorded on its filter below).
  std::vector<bool> runtime_filter_conjunct(_runtime_join_filters.size(), false);
  std::size_t runtime_filters_applied = 0;
  for (std::size_t i = 0; i < _runtime_join_filters.size(); ++i) {
    auto const& binding  = _runtime_join_filters[i];
    auto const predicate = binding.filter->predicate(_column_indexes[binding.output_position]);
    if (predicate == nullptr) { continue; }
    auto transformed = zone_map_expression_transformer::transform(*predicate);
    if (!transformed.has_value()) { continue; }
    partial_filter = partial_filter.has_value()
                       ? arrow::compute::call("and_kleene", {*partial_filter, *transformed})
                       : std::move(*transformed);
    runtime_filter_conjunct[i] = true;
    ++runtime_filters_applied;
  }
  if (!_runtime_join_filters.empty()) {
    GQE_LOG_DEBUG("oneshot_in_memory_read_task: {} of {} runtime join filters published",
                  runtime_filters_applied,
                  _runtime_join_filters.size());
  }

  auto pruning_results =
    detail::evaluate_in_memory_pruning(_row_groups,
                                       _column_indexes,
                                       partial_filter,
                                       ctx_ref._query_context->parameters.use_partition_pruning,
                                       ctx_ref._query_context->parameters.zone_map_partition_size,
                                       zone_map_memo);

  // CP3: what this read kept, recorded on each of its runtime join filters (diagnostics, tests).
  if (!_runtime_join_filters.empty()) {
    auto const& parameters = ctx_ref._query_context->parameters;
    bool const pruned = parameters.use_partition_pruning && parameters.zone_map_partition_size > 0;
    std::uint64_t partitions_total = 0;
    std::uint64_t rows_total       = 0;
    for (auto const* row_group : _row_groups) {
      auto const rows = static_cast<std::uint64_t>(row_group->size());
      rows_total += rows;
      partitions_total +=
        row_group->zone_map() != nullptr && parameters.zone_map_partition_size > 0
          ? gqe::utility::divide_round_up(
              rows, static_cast<std::uint64_t>(parameters.zone_map_partition_size))
          : 1;
    }
    std::uint64_t partitions_kept = 0;
    std::uint64_t rows_kept       = 0;
    for (auto const& [row_group, result] : *pruning_results) {
      partitions_kept += result.candidate_partitions().size();
      rows_kept += static_cast<std::uint64_t>(result.num_rows());
    }
    for (std::size_t i = 0; i < _runtime_join_filters.size(); ++i) {
      // Applied: its range was a conjunct of the filter that pruning evaluated.
      bool const applied = pruned && runtime_filter_conjunct[i];
      _runtime_join_filters[i].filter->record_use(
        applied, partitions_total, partitions_kept, rows_total, rows_kept);
    }
  }

  auto private_state = std::make_unique<oneshot_in_memory_iterator_private>();
  if (_column_indexes.empty()) {
    private_state->count_only_rows = detail::checked_row_count(*pruning_results);
  } else {
    private_state->pruning_results = std::move(pruning_results);
  }
  private_state->column_indexes = _column_indexes;
  if (_partial_filter != nullptr && !_column_indexes.empty() &&
      ctx_ref._query_context->parameters.use_scan_late_materialization) {
    private_state->scan_plan = detail::make_scan_lm_plan(*_partial_filter, _column_indexes);
  }
  // CP4 x CP3: top-k threshold feedback declines a read with runtime join filters. QEP lowering
  // never gives a read both (a hinted read reaches only a Top-K through projections and a filter, a
  // bound one only a join's probe); the check keeps the threshold over exactly the rows the Top-K
  // sees should that ever change. Runtime ranges only prune partitions: they are never conjuncts
  // of the late-materialization plan, which is built from the query's static partial filter.
  if (_scan_topk_hint.has_value() && _runtime_join_filters.empty() && !_column_indexes.empty() &&
      ctx_ref._query_context->parameters.use_scan_topk_pruning) {
    private_state->topk_plan = detail::make_scan_topk_plan(
      *_scan_topk_hint,
      _partial_filter.get(),
      private_state->scan_plan.has_value() ? &*private_state->scan_plan : nullptr,
      _column_indexes,
      _output_data_types);
  }

  return qep::state_container_builder()
    .add_state(qep::state_kind::task_private{std::move(private_state)})
    .build();
}

std::optional<qep::state_container> oneshot_in_memory_read_task::next(
  qep::state_container_view iterator,
  context_reference ctx_ref,
  gqe::query_stream const& stream_handle,
  rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  utility::nvtx_scoped_range range{"oneshot_in_memory_read_task::next"};

  GQE_EXPECTS(iterator.size() == 1,
              "oneshot_in_memory_read_task: invalid iterator state",
              std::invalid_argument);
  auto* private_slot = std::get_if<qep::state_kind::task_private>(iterator.front().get());
  GQE_EXPECTS(private_slot != nullptr,
              "oneshot_in_memory_read_task: invalid iterator state",
              std::invalid_argument);
  auto* iter_data = dynamic_cast<oneshot_in_memory_iterator_private*>(private_slot->data.get());
  GQE_EXPECTS(iter_data != nullptr,
              "oneshot_in_memory_read_task: invalid iterator private state",
              std::invalid_argument);

  {
    std::lock_guard const guard{iter_data->mutex};
    if (iter_data->emitted) {
      // Opt-in evidence: end of stream has no operator site.
      gqe::utility::evidence_op_inventory(0, "end_of_stream");
      return std::nullopt;
    }
    iter_data->emitted = true;
  }

  if (iter_data->column_indexes.empty()) {
    gqe::utility::evidence_op_inventory(0, "count_only_input");
    gqe::utility::evidence_op_input("count_only",
                                    static_cast<std::uint64_t>(iter_data->count_only_rows));
    gqe::utility::evidence_mark("host_row_count", "oneshot_in_memory_read");
    return qep::make_row_count_container(iter_data->count_only_rows);
  }

  assert(iter_data->pruning_results != nullptr);
  if (iter_data->pruning_results->empty()) {
    // Opt-in evidence: an empty relation is built from type metadata.
    gqe::utility::evidence_op_inventory(0, "empty_input");
    return qep::make_empty_state_container(_output_data_types);
  }

  std::shared_ptr<pruning_results_t> pruning_results = std::move(iter_data->pruning_results);
  if (iter_data->topk_plan.has_value()) {
    // Top-k threshold feedback declares its sites step by step. Without a key bound it returns
    // null before any device work.
    auto result = detail::read_topk_pruned(
      {.ctx_ref         = ctx_ref,
       .column_indexes  = iter_data->column_indexes,
       .data_types      = _output_data_types,
       .pruning_results = pruning_results,
       .cache_identity  = _device_cache_identity},
      iter_data->scan_plan.has_value() ? &*iter_data->scan_plan : nullptr,
      *iter_data->topk_plan,
      stream,
      mr);
    if (result != nullptr) {
      return qep::state_container_builder().add_state(std::move(*result), stream_handle).build();
    }
  }
  if (iter_data->scan_plan.has_value()) {
    // Scan-level late materialization declares its sites step by step. A read with nothing to
    // defer returns null and takes the plain path below.
    auto result = detail::read_late_materialized({.ctx_ref         = ctx_ref,
                                                  .column_indexes  = iter_data->column_indexes,
                                                  .data_types      = _output_data_types,
                                                  .pruning_results = pruning_results,
                                                  .cache_identity  = _device_cache_identity},
                                                 *iter_data->scan_plan,
                                                 stream,
                                                 mr);
    if (result != nullptr) {
      return qep::state_container_builder().add_state(std::move(*result), stream_handle).build();
    }
  }

  output_table_builder builder{
    ctx_ref, iter_data->column_indexes, _output_data_types, std::move(pruning_results)};
  // Opt-in evidence: the build is this call's only device work, so it declares the inventory.
  builder.set_evidence_inventory_owner();
  builder.set_device_cache_identity(_device_cache_identity);
  auto result = builder.build(stream, mr);
  return qep::state_container_builder().add_state(std::move(*result), stream_handle).build();
}

std::size_t oneshot_in_memory_read_task::work_unit_count() const noexcept
{
  return _row_groups.size();
}

std::unique_ptr<qep::iterate_task> oneshot_in_memory_read_task::split(
  qep::source_work_range range) const
{
  auto task = std::make_unique<oneshot_in_memory_read_task>(
    detail::select_source_work(_row_groups, range),
    _column_indexes,
    _output_data_types,
    _partial_filter ? _partial_filter->clone() : nullptr);
  task->set_device_cache_identity(_device_cache_identity);
  task->_runtime_join_filters = _runtime_join_filters;
  task->set_scan_topk_hint(_scan_topk_hint);
  task->_zone_map_filter_memo = _zone_map_filter_memo;
  return task;
}

void oneshot_in_memory_read_task::share_zone_map_filter_memo()
{
  if (_zone_map_filter_memo == nullptr) {
    _zone_map_filter_memo = std::make_shared<zone_map_filter_memo>();
  }
}

bool oneshot_in_memory_read_task::has_zone_map() const
{
  return std::ranges::any_of(
    _row_groups, [](auto const* row_group) { return row_group->zone_map() != nullptr; });
}

void oneshot_in_memory_read_task::add_runtime_join_filter(
  std::shared_ptr<qep::runtime_join_filter const> filter, std::size_t output_position)
{
  GQE_EXPECTS(filter != nullptr,
              "oneshot_in_memory_read_task: a runtime join filter must not be null",
              std::invalid_argument);
  GQE_EXPECTS(output_position < _column_indexes.size(),
              "oneshot_in_memory_read_task: runtime join filter column is out of range",
              std::invalid_argument);
  GQE_EXPECTS(_output_data_types[output_position] == filter->key_type(),
              "oneshot_in_memory_read_task: runtime join filter key type differs from the column",
              std::invalid_argument);
  _runtime_join_filters.push_back({std::move(filter), output_position});
}

std::unique_ptr<qep::task> oneshot_in_memory_read_task::clone() const
{
  return split({0, work_unit_count()});
}

}  // namespace gqe::storage
