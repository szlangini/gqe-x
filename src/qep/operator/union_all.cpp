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

#include <gqe/qep/operator/union_all.hpp>

#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

/**
 * @brief Iterator of one `union_all_task` invocation.
 *
 * `parts` holds each predecessor's result slots (shared, not copied), `row_counts` the row count
 * of each count-only predecessor. Both are immutable after construction; `next_chunk` atomically
 * assigns each emitted chunk to one caller.
 */
struct union_all_state final : task_private_state {
  union_all_state(std::vector<state_container> parts, std::vector<cudf::size_type> row_counts)
    : parts(std::move(parts)), row_counts(std::move(row_counts))
  {
  }

  std::vector<state_container> parts;       ///< Plain-table slots per predecessor.
  std::vector<cudf::size_type> row_counts;  ///< Row count per predecessor (count-only only).
  std::atomic<std::size_t> next_chunk{0};   ///< Next entry of the emission order.
};

}  // namespace

union_all_task::union_all_task(std::size_t predecessor_count,
                               std::vector<std::size_t> emission_order,
                               std::vector<cudf::data_type> output_data_types)
  : _predecessor_count(predecessor_count),
    _emission_order(std::move(emission_order)),
    _output_data_types(std::move(output_data_types))
{
  GQE_EXPECTS(_predecessor_count > 0,
              "union_all_task: predecessor_count must be positive",
              std::invalid_argument);
  GQE_EXPECTS(_emission_order.size() >= 2,
              "union_all_task: a union has at least two inputs",
              std::invalid_argument);
  std::vector<bool> named(_predecessor_count, false);
  for (auto const index : _emission_order) {
    GQE_EXPECTS(index < _predecessor_count,
                "union_all_task: emission order names a missing predecessor",
                std::invalid_argument);
    named[index] = true;
  }
  GQE_EXPECTS(std::ranges::all_of(named, [](bool is_named) { return is_named; }),
              "union_all_task: every predecessor must be emitted",
              std::invalid_argument);
}

state_container union_all_task::initialize(state_container_view inputs,
                                           context_reference,
                                           query_stream const&,
                                           rmm::device_async_resource_ref) const
{
  std::vector<state_container> parts;
  std::vector<cudf::size_type> row_counts;
  if (_output_data_types.empty()) {
    // Count-only: one `row_count` slot per predecessor.
    GQE_EXPECTS(inputs.size() == _predecessor_count,
                std::format("union_all_task::initialize: expected {} count-only inputs, got {} "
                            "slots",
                            _predecessor_count,
                            inputs.size()));
    row_counts.reserve(_predecessor_count);
    for (std::size_t index = 0; index < _predecessor_count; ++index) {
      auto const count = try_row_count(inputs.subspan(index, 1));
      GQE_EXPECTS(count.has_value(),
                  "union_all_task::initialize: a count-only union input is not a row count");
      row_counts.push_back(*count);
    }
  } else {
    // Plain tables: `N` column slots per predecessor, of the output types.
    auto const width = _output_data_types.size();
    GQE_EXPECTS(inputs.size() == _predecessor_count * width,
                std::format("union_all_task::initialize: expected {} inputs of {} columns, got "
                            "{} slots",
                            _predecessor_count,
                            width,
                            inputs.size()));
    parts.reserve(_predecessor_count);
    for (std::size_t index = 0; index < _predecessor_count; ++index) {
      auto const part  = inputs.subspan(index * width, width);
      auto const table = to_table_view(part);
      // A leading `row_count` slot would be skipped by `to_table_view`; the column count catches
      // it, a mask or an indirect column.
      GQE_EXPECTS(table.has_value() && static_cast<std::size_t>(table->num_columns()) == width,
                  "union_all_task::initialize: a union input is not a plain table");
      for (std::size_t column = 0; column < width; ++column) {
        GQE_EXPECTS(
          table->column(static_cast<cudf::size_type>(column)).type() == _output_data_types[column],
          std::format("union_all_task::initialize: column {} of union input {} has "
                      "another type than the union output",
                      column,
                      index));
      }
      parts.push_back(make_mutable_state_copy(part));
    }
  }

  // Opt-in evidence: initialization only shares the input states or reads host row counts.
  gqe::utility::evidence_op_inventory(
    0, _output_data_types.empty() ? "count_only_input" : "initialize_host_only");
  if (_output_data_types.empty()) {
    gqe::utility::evidence_op_input(
      "count_only",
      std::accumulate(row_counts.begin(), row_counts.end(), std::uint64_t{0}, [](auto sum, auto n) {
        return sum + static_cast<std::uint64_t>(n);
      }));
  }
  auto iterator = std::make_unique<union_all_state>(std::move(parts), std::move(row_counts));
  return state_container_builder().add_state(state_kind::task_private{std::move(iterator)}).build();
}

std::optional<state_container> union_all_task::next(state_container_view iterator,
                                                    context_reference,
                                                    query_stream const&,
                                                    rmm::device_async_resource_ref) const
{
  auto& state      = get_task_private_state<union_all_state>(iterator, 0);
  auto const chunk = state.next_chunk.fetch_add(1, std::memory_order_relaxed);
  if (chunk >= _emission_order.size()) {
    // Opt-in evidence: the iterator is exhausted.
    gqe::utility::evidence_op_inventory(0, "end_of_stream");
    return std::nullopt;
  }
  auto const source = _emission_order[chunk];
  if (_output_data_types.empty()) {
    // Opt-in evidence: a host row count, without row data.
    gqe::utility::evidence_op_inventory(0, "count_only_input");
    gqe::utility::evidence_op_input("count_only",
                                    static_cast<std::uint64_t>(state.row_counts[source]));
    return make_row_count_container(state.row_counts[source]);
  }
  // Opt-in evidence: the chunk shares the predecessor's column states without device work.
  gqe::utility::evidence_op_inventory(0, "view_only_input");
  if (gqe::utility::evidence_enabled()) {
    // `initialize` checked that every part is a plain table.
    gqe::utility::evidence_op_input(
      "plain", static_cast<std::uint64_t>(to_table_view(state.parts[source])->num_rows()));
  }
  // The chunk shares the predecessor's column states; the iterator keeps them alive as well.
  return state.parts[source];
}

std::unique_ptr<task> union_all_task::clone() const
{
  return std::make_unique<union_all_task>(_predecessor_count, _emission_order, _output_data_types);
}

}  // namespace qep
}  // namespace gqe
