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

#include <gqe/qep/operator/merge_sort.hpp>

#include <gqe/qep/column_materialization.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/merge.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace gqe {
namespace qep {
namespace {

struct merge_sort_accumulator : public task_private_state {
  std::mutex mutex;
  std::vector<cudf::table> sorted_chunks;
};

[[nodiscard]] merge_sort_accumulator& get_accumulator(state_container_view accumulator)
{
  assert(accumulator.size() == 1);
  assert(accumulator.front() != nullptr);
  auto* private_state = std::get_if<state_kind::task_private>(accumulator.front().get());
  assert(private_state != nullptr);
  assert(private_state->data != nullptr);
  return *static_cast<merge_sort_accumulator*>(private_state->data.get());
}

/**
 * @brief The input checks of `cudf::merge` (cuDF 26.10.02, cpp/src/merge/merge.cu:610-634), with
 * its exceptions and messages.
 *
 * The evidence path copies a lone non-empty chunk itself instead of calling `cudf::merge`, which
 * copies it after these checks. Running them first keeps a malformed merge (repeated key columns,
 * more keys than columns, mismatched orders or types) failing whether evidence is on or off.
 */
void check_merge_inputs(std::vector<cudf::table_view> const& tables,
                        std::vector<cudf::size_type> const& key_cols,
                        std::vector<cudf::order> const& column_order)
{
  if (tables.empty()) { return; }
  auto const& first_table = tables.front();
  auto const n_cols       = first_table.num_columns();
  CUDF_EXPECTS(std::ranges::all_of(
                 tables, [n_cols](auto const& table) { return n_cols == table.num_columns(); }),
               "Mismatched number of columns");
  CUDF_EXPECTS(std::ranges::all_of(
                 tables,
                 [&](auto const& table) { return cudf::have_same_types(first_table, table); }),
               "Mismatched column types");
  CUDF_EXPECTS(!key_cols.empty(), "Empty key_cols");
  CUDF_EXPECTS(key_cols.size() <= static_cast<std::size_t>(n_cols), "Too many values in key_cols");
  CUDF_EXPECTS(key_cols.size() == column_order.size(),
               "Mismatched size between key_cols and column_order");
  std::size_t rows = 0;
  for (auto const& table : tables) {
    rows += static_cast<std::size_t>(table.num_rows());
  }
  CUDF_EXPECTS(rows <= static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
               "Total number of merged rows exceeds row limit");
}

/** @brief Whether `table` has a dictionary column, whose keys `cudf::merge` matches first. */
[[nodiscard]] bool has_dictionary_column(cudf::table_view const& table)
{
  return std::ranges::any_of(
    table, [](cudf::column_view const& column) { return cudf::is_dictionary(column.type()); });
}

}  // namespace

merge_sort_task::merge_sort_task(std::vector<cudf::size_type> key_column_indices,
                                 std::vector<cudf::order> column_orders,
                                 std::vector<cudf::null_order> null_precedences,
                                 std::vector<cudf::data_type> output_data_types)
  : fold_task(task_ordering::establish),
    _key_column_indices(std::move(key_column_indices)),
    _column_orders(std::move(column_orders)),
    _null_precedences(std::move(null_precedences)),
    _output_data_types(std::move(output_data_types))
{
  GQE_EXPECTS(!_output_data_types.empty(),
              "qep::merge_sort_task: output_data_types must not be empty",
              std::invalid_argument);
  GQE_EXPECTS(!_key_column_indices.empty(),
              "qep::merge_sort_task: key_column_indices must not be empty",
              std::invalid_argument);
  GQE_EXPECTS(_key_column_indices.size() == _column_orders.size(),
              "qep::merge_sort_task: key_column_indices and column_orders must have equal lengths",
              std::invalid_argument);
  GQE_EXPECTS(
    _key_column_indices.size() == _null_precedences.size(),
    "qep::merge_sort_task: key_column_indices and null_precedences must have equal lengths",
    std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_key_column_indices,
                                  [&](auto const index) {
                                    return index >= 0 && static_cast<std::size_t>(index) <
                                                           _output_data_types.size();
                                  }),
              "qep::merge_sort_task: key column index is out of range",
              std::invalid_argument);
}

std::unique_ptr<task> merge_sort_task::clone() const
{
  return std::make_unique<merge_sort_task>(
    _key_column_indices, _column_orders, _null_precedences, _output_data_types);
}

state_container merge_sort_task::initialize(context_reference,
                                            query_stream const&,
                                            rmm::device_async_resource_ref) const
{
  utility::nvtx_scoped_range range{"qep::merge_sort_task::initialize"};
  // Opt-in evidence: initialization only builds host state.
  utility::evidence_op_inventory(0, "initialize_host_only");
  return state_container_builder()
    .add_state(state_kind::task_private{std::make_unique<merge_sort_accumulator>()})
    .build();
}

void merge_sort_task::next(state_container_view inputs,
                           state_container_view accumulator,
                           context_reference,
                           query_stream const& stream_handle,
                           rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  utility::nvtx_scoped_range range{"qep::merge_sort_task::next"};
  GQE_EXPECTS(!inputs.empty(), "qep::merge_sort_task::next: input container is empty");
  GQE_EXPECTS(inputs.size() == _output_data_types.size(),
              "qep::merge_sort_task::next: input column count does not match declared schema");

  cudf::size_type row_count = 0;
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    auto const& slot = inputs[index];
    GQE_EXPECTS(slot != nullptr, "qep::merge_sort_task::next: input contains a null state slot");
    GQE_EXPECTS(std::holds_alternative<state_kind::cudf_column>(*slot) ||
                  std::holds_alternative<state_kind::cudf_column_view>(*slot),
                "qep::merge_sort_task::next: input must have regular-table shape");
    auto const column = to_column_view(slot);
    assert(column.has_value());
    if (index == 0) {
      row_count = column->size();
    } else {
      GQE_EXPECTS(column->size() == row_count,
                  "qep::merge_sort_task::next: input column row counts do not match");
    }
    GQE_EXPECTS(column->type() == _output_data_types[index],
                "qep::merge_sort_task::next: input column type does not match declared schema");
  }

  auto const table = to_table_view(inputs);
  GQE_EXPECTS(table.has_value(), "qep::merge_sort_task::next: input must have regular-table shape");

  auto const key_table = table->select(_key_column_indices);
  // Opt-in evidence: one `sort` site per chunk.
  if (utility::evidence_enabled()) { utility::evidence_op_inventory(1); }
  utility::evidence_op_range evidence_sort;
  if (utility::evidence_op_plan_active()) { evidence_sort.open("sort", table->num_rows() == 0); }
  auto sorted = cudf::sort_by_key(*table, key_table, _column_orders, _null_precedences, stream, mr);
  evidence_sort.close();

  GQE_LOG_TRACE("Sort QEP merge-sort chunk: input_rows={}, input_cols={}",
                table->num_rows(),
                table->num_columns());

  auto& accumulator_data = get_accumulator(accumulator);
  std::lock_guard<std::mutex> const guard{accumulator_data.mutex};
  accumulator_data.sorted_chunks.emplace_back(std::move(*sorted));
}

state_container merge_sort_task::finalize(state_container&& accumulator,
                                          context_reference,
                                          query_stream const& stream_handle,
                                          rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  utility::nvtx_scoped_range range{"qep::merge_sort_task::finalize"};
  auto& accumulator_data = get_accumulator(accumulator);
  // cuDF merges by copying when exactly one input has rows (merge.cu: "If there is only one
  // non-empty table_view, return its copy"); a single chunk is that case too.
  auto const& chunks = accumulator_data.sorted_chunks;
  // `lone_index` is meaningful only when `is_lone` (a plain index, not an optional, so that no
  // compiler sees a read of an unset value).
  std::size_t lone_index = 0;
  std::size_t candidates = 0;
  for (std::size_t index = 0; index < chunks.size(); ++index) {
    if (chunks.size() > 1 && chunks[index].num_rows() == 0) { continue; }
    if (candidates == 0) { lone_index = index; }
    ++candidates;
  }
  bool const is_lone = candidates == 1;
  // Opt-in evidence: several chunks take one `merge` site. A lone (non-empty) chunk takes
  // `merge:single_chunk` and a device-to-device `copy` site, because cuDF copies it.
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(chunks.empty() ? 0 : (is_lone ? 2 : 1), "empty_input");
  }
  if (accumulator_data.sorted_chunks.empty()) {
    return make_empty_state_container(_output_data_types);
  }

  std::vector<cudf::table_view> sorted_chunk_views;
  sorted_chunk_views.reserve(accumulator_data.sorted_chunks.size());
  for (auto const& chunk : accumulator_data.sorted_chunks) {
    sorted_chunk_views.push_back(chunk.view());
  }

  // Opt-in evidence: cuDF merges a lone non-empty table by copying it, so the evidence path copies
  // that table column by column with each column's string dispatch mark
  // (`copy_table_with_evidence`), which yields the same table. cuDF's input checks run first, so
  // evidence never changes whether a merge fails (Codex mark-merge r1).
  //
  // A lone chunk with a dictionary column is copied with evidence on or off, as the base copied a
  // single chunk with evidence on: `cudf::merge` matches dictionary keys first, which turns a NaN
  // key into a NULL row and rejects an all-NULL dictionary without keys (Codex mark-merge r3).
  // Its copy evidence stays incomplete (`evidence_column_payload` records a loss for the nested
  // dictionary payload), so a verifier keeps it pending.
  //
  // Behaviour change against the base with evidence off (intended, not observability only): the
  // base called cudf::merge for a lone dictionary chunk and for all-empty chunks. A lone
  // dictionary chunk now keeps a NaN key as NaN (cudf::merge made it NULL) and accepts an
  // all-NULL dictionary without keys (cudf::merge rejected it); all-empty chunks with a dictionary
  // payload return an empty copy instead of failing in the key matching (Codex evidence-marks r1).
  bool const dictionary = is_lone && has_dictionary_column(sorted_chunk_views[lone_index]);
  bool const copy_lone  = is_lone && (utility::evidence_op_plan_active() || dictionary);
  // All chunks empty: a copy of the first (empty) chunk, with evidence on or off. cudf::merge
  // matches dictionary keys before it checks for empty inputs, and an empty gathered dictionary
  // column has no keys child (Codex mark-merge r2).
  bool const all_empty = std::ranges::all_of(
    sorted_chunk_views, [](cudf::table_view const& view) { return view.num_rows() == 0; });
  if (copy_lone || all_empty) {
    check_merge_inputs(sorted_chunk_views, _key_column_indices, _column_orders);
  }
  utility::evidence_op_range evidence_merge;
  std::vector<evidence_offsets_adjust> evidence_adjust;
  if (utility::evidence_op_plan_active()) {
    if (is_lone) {
      utility::evidence_op_outcome("merge", "single_chunk");
      auto const& lone   = sorted_chunk_views[lone_index];
      auto const payload = evidence_table_payload(lone, stream);
      evidence_adjust    = evidence_offsets_adjust_plan(lone, stream);
      evidence_merge.open_copy(
        utility::evidence_copy_direction::d2d, payload, payload.total() == 0);
    } else {
      bool const empty = std::ranges::all_of(
        sorted_chunk_views, [](cudf::table_view const& view) { return view.num_rows() == 0; });
      evidence_merge.open("merge", empty);
    }
  }
  auto merged =
    all_empty ? std::make_unique<cudf::table>(sorted_chunk_views.front(), stream, mr)
    : copy_lone
      ? std::make_unique<cudf::table>(
          copy_table_with_evidence(sorted_chunk_views[lone_index], evidence_adjust, stream, mr))
      : cudf::merge(
          sorted_chunk_views, _key_column_indices, _column_orders, _null_precedences, stream, mr);
  evidence_merge.close();

  GQE_LOG_TRACE("Finalize QEP merge-sort: output_rows={}, output_cols={}, chunks={}",
                merged->num_rows(),
                merged->num_columns(),
                sorted_chunk_views.size());
  return state_container_builder().add_state(std::move(*merged), stream_handle).build();
}

}  // namespace qep
}  // namespace gqe
