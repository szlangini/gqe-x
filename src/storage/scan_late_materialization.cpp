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

#include "scan_late_materialization.hpp"

#include "lightweight_decode.hpp"

#include "scan_positions.hpp"
#include "scan_reader.hpp"

#include <gqe/executor/eval.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/expression/utility.hpp>
#include <gqe/query_context.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/lightweight_column.hpp>
#include <gqe/storage/scan_planning.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace gqe::storage::detail {

namespace {

/// Whether `expression` holds a node whose value depends on other rows or on a subquery.
[[nodiscard]] bool has_non_row_wise_node(gqe::expression const* expression)
{
  if (expression == nullptr) { return true; }
  auto const type = expression->type();
  if (type == gqe::expression::expression_type::subquery ||
      type == gqe::expression::expression_type::gen_ident_col) {
    return true;
  }
  return std::ranges::any_of(expression->children(),
                             [](gqe::expression const* child) { return has_non_row_wise_node(child); });
}

/// Append the top-level AND conjuncts of `expression` in query order.
void split_conjuncts(gqe::expression const* expression, std::vector<gqe::expression const*>& out)
{
  if (expression->type() == gqe::expression::expression_type::binary_op) {
    auto const op = static_cast<gqe::binary_op_expression const*>(expression)->binary_operator();
    if (op == cudf::binary_operator::NULL_LOGICAL_AND || op == cudf::binary_operator::LOGICAL_AND) {
      for (auto const* child : expression->children()) {
        split_conjuncts(child, out);
      }
      return;
    }
  }
  out.push_back(expression);
}

}  // namespace

bool conjunct_cannot_throw(gqe::expression const& expression)
{
  auto const children_cannot_throw = [&] {
    return std::ranges::all_of(expression.children(), [](gqe::expression const* child) {
      return child != nullptr && conjunct_cannot_throw(*child);
    });
  };
  using type = gqe::expression::expression_type;
  switch (expression.type()) {
    case type::column_reference:
    case type::literal: return true;
    case type::is_null: return children_cannot_throw();
    case type::unary_op:
      return static_cast<gqe::unary_op_expression const&>(expression).unary_operator() ==
               cudf::unary_operator::NOT &&
             children_cannot_throw();
    case type::binary_op: {
      switch (static_cast<gqe::binary_op_expression const&>(expression).binary_operator()) {
        case cudf::binary_operator::EQUAL:
        case cudf::binary_operator::NOT_EQUAL:
        case cudf::binary_operator::LESS:
        case cudf::binary_operator::GREATER:
        case cudf::binary_operator::LESS_EQUAL:
        case cudf::binary_operator::GREATER_EQUAL:
        case cudf::binary_operator::NULL_EQUALS:
        case cudf::binary_operator::NULL_NOT_EQUALS:
        case cudf::binary_operator::LOGICAL_AND:
        case cudf::binary_operator::LOGICAL_OR:
        case cudf::binary_operator::NULL_LOGICAL_AND:
        case cudf::binary_operator::NULL_LOGICAL_OR: return children_cannot_throw();
        default: return false;
      }
    }
    case type::scalar_function:
      return static_cast<gqe::scalar_function_expression const&>(expression).fn_kind() ==
               gqe::scalar_function_expression::function_kind::like &&
             children_cannot_throw();
    default: return false;
  }
}

std::optional<scan_lm_plan> make_scan_lm_plan(gqe::expression const& partial_filter,
                                              std::span<cudf::size_type const> column_indexes)
{
  if (column_indexes.empty() || has_non_row_wise_node(&partial_filter)) { return std::nullopt; }
  std::vector<gqe::expression const*> parts;
  split_conjuncts(&partial_filter, parts);

  scan_lm_plan plan;
  plan.conjuncts.reserve(parts.size());
  for (auto const* part : parts) {
    scan_conjunct conjunct;
    std::array<gqe::expression const*, 1> const roots{part};
    conjunct.base_columns = collect_column_references(roots);
    if (conjunct.base_columns.empty()) { return std::nullopt; }
    for (auto const base : conjunct.base_columns) {
      auto const it = std::ranges::find(column_indexes, base);
      if (it == column_indexes.end()) { return std::nullopt; }
      conjunct.positions.push_back(static_cast<std::size_t>(it - column_indexes.begin()));
    }
    conjunct.expression = part->clone();
    conjunct.may_throw  = !conjunct_cannot_throw(*part);
    plan.conjuncts.push_back(std::move(conjunct));
  }
  auto const throwing = std::ranges::count_if(
    plan.conjuncts, [](scan_conjunct const& conjunct) { return conjunct.may_throw; });
  if (throwing > 1) { return std::nullopt; }
  return plan;
}

// ----- scan_reader -----

scan_reader::scan_reader(context_reference ctx_ref,
                         std::span<cudf::size_type const> column_indexes,
                         std::span<cudf::data_type const> data_types,
                         std::shared_ptr<pruning_results_t> all,
                         cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr)
  : _ctx_ref(ctx_ref),
    _column_indexes(column_indexes),
    _data_types(data_types),
    _all(std::move(all)),
    _parameters(ctx_ref._query_context->parameters),
    _stream(stream),
    _mr(mr)
{
  GQE_EXPECTS(_all != nullptr, "scan_reader: pruning results must not be null");
  GQE_EXPECTS(_all->size() <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
              "scan_reader: too many row groups");
  _source_memory.resize(_column_indexes.size());
}

std::string_view scan_reader::label() const noexcept
{
  return utility::evidence_current_task_label();
}

read_space scan_reader::space_of(std::span<std::size_t const> slots,
                                 std::vector<std::vector<zone_map::partition>> partitions) const
{
  GQE_EXPECTS(slots.size() == partitions.size(),
              "scan_reader::space_of: one partition list per slot");
  read_space space;
  space.pruning = std::make_shared<pruning_results_t>();
  space.pruning->reserve(slots.size());
  std::vector<scan_planning::scan_segment> ranges;
  for (std::size_t k = 0; k < slots.size(); ++k) {
    auto const slot      = slots[k];
    auto const& selected = (*_all)[slot];
    pruning_result_t result{partitions[k], selected.second.partition_size()};
    for (auto const& range : result.consolidated_partitions()) {
      ranges.push_back({.space_begin = 0,
                        .slot        = static_cast<std::int32_t>(slot),
                        .local_begin = range.start,
                        .local_end   = range.end});
    }
    if (result.num_rows() == 0) { continue; }
    space.slots.push_back(static_cast<std::int32_t>(slot));
    space.pruning->emplace_back(selected.first, std::move(result));
  }
  space.segments = scan_planning::make_segments(ranges);
  space.rows     = 0;
  for (auto const& range : ranges) {
    space.rows += range.local_end - range.local_begin;
  }
  GQE_EXPECTS(space.rows <= std::numeric_limits<cudf::size_type>::max(),
              "scan_reader: the read space exceeds the cuDF row limit");
  return space;
}

read_space scan_reader::whole_space() const
{
  std::vector<std::size_t> slots(_all->size());
  std::vector<std::vector<zone_map::partition>> partitions(_all->size());
  for (std::size_t slot = 0; slot < _all->size(); ++slot) {
    slots[slot]      = slot;
    partitions[slot] = (*_all)[slot].second.candidate_partitions();
  }
  return space_of(slots, std::move(partitions));
}

scan_planning::column_estimate scan_reader::estimate(read_space const& space,
                                                     std::size_t position) const
{
  scan_planning::column_estimate estimate;
  auto const type      = _data_types[position];
  auto const column    = _column_indexes[position];
  estimate.is_string   = type.id() == cudf::type_id::STRING;
  estimate.value_width = cudf::is_fixed_width(type) ? cudf::size_of(type) : 0;
  estimate.rows        = static_cast<std::uint64_t>(space.rows);
  long double full     = 0;
  long double chars    = 0;
  long double upload   = 0;  // CP6: the encoded bytes of lightweight row groups
  bool any_lightweight = false;
  bool any_dictionary  = false;
  for (auto const& [row_group, result] : *space.pruning) {
    auto const& stored = row_group->get_column(column);
    auto const size    = row_group->size();
    if (size <= 0) { continue; }
    auto const share = static_cast<long double>(result.num_rows()) / static_cast<long double>(size);
    full += share * static_cast<long double>(stored.get_uncompressed_size());
    if (stored.layout() == column_layout::lightweight) {
      auto const& lightweight = dynamic_cast<lightweight_column_interface const&>(stored).storage();
      any_lightweight         = true;
      // The encoded payloads of exactly the partitions the selected ranges touch, and their
      // schemes (a dictionary partition adds a scattered dictionary load per gathered row).
      auto const partition_size = lightweight.partition_size();
      auto const headers        = lightweight.headers();
      std::int64_t last         = -1;
      for (auto const& range : result.consolidated_partitions()) {
        if (range.end <= range.start) { continue; }
        auto const first = static_cast<std::int64_t>(range.start / partition_size);
        auto const end   = static_cast<std::int64_t>((range.end - 1) / partition_size);
        for (auto p = std::max(first, last + 1); p <= end; ++p) {
          GQE_EXPECTS(static_cast<std::uint64_t>(p) < lightweight.num_partitions(),
                      "scan_reader: a selected range exceeds the lightweight partitions");
          auto const& h = headers[static_cast<std::size_t>(p)];
          upload += static_cast<long double>(h.payload_bytes);
          any_dictionary =
            any_dictionary || h.kind() == lwc::scheme::dict || h.kind() == lwc::scheme::s_dict;
        }
        last = std::max(last, end);
      }
    } else {
      upload += share * static_cast<long double>(stored.get_uncompressed_size());
    }
    if (estimate.is_string) {
      auto const stats = stored.get_compression_stats();
      if (auto const* parts = std::get_if<string_compression_statistics>(&stats); parts != nullptr) {
        chars += share * static_cast<long double>(parts->chars_stats.uncompressed_size);
      }
    }
    if (stored.null_count() > 0) {
      // The upload also moves the null mask, which `get_uncompressed_size` does not count.
      estimate.is_nullable = true;
      auto const mask = share * static_cast<long double>(
                                  cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(size)));
      full += mask;
      upload += mask;
    }
  }
  estimate.full_bytes  = static_cast<std::uint64_t>(full);
  estimate.chars_bytes = static_cast<std::uint64_t>(chars);
  if (any_lightweight) {
    // At least one byte, so that an all-constant column still has an upload to compare with.
    estimate.upload_bytes = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(upload));
    if (any_dictionary) { estimate.extra_scattered_bytes = scan_planning::scattered_value_bytes; }
  }
  return estimate;
}

namespace {

/// The memory class of one buffer for the device, by `cudaPointerGetAttributes`.
[[nodiscard]] scan_source_memory classify(void const* pointer)
{
  if (pointer == nullptr) { return scan_source_memory::device; }
  // A pending error belongs to earlier work: raise it rather than clear it below.
  GQE_CUDA_TRY(cudaPeekAtLastError());
  cudaPointerAttributes attributes{};
  auto const status = cudaPointerGetAttributes(&attributes, pointer);
  if (status == cudaErrorInvalidValue) {
    // Clear the error this query raised: the pointer is unknown to CUDA, so it is not gathered.
    static_cast<void>(cudaGetLastError());
    return scan_source_memory::unaddressable;
  }
  GQE_CUDA_TRY(status);
  switch (attributes.type) {
    case cudaMemoryTypeDevice: return scan_source_memory::device;
    case cudaMemoryTypeManaged: return scan_source_memory::managed;
    case cudaMemoryTypeHost:
      return attributes.devicePointer == pointer ? scan_source_memory::host_registered
                                                 : scan_source_memory::unaddressable;
    default: return scan_source_memory::unaddressable;
  }
}

/// The combined class: unaddressable dominates, then registered host, then managed.
[[nodiscard]] scan_source_memory combine(scan_source_memory a, scan_source_memory b) noexcept
{
  return static_cast<scan_source_memory>(std::max(static_cast<int>(a), static_cast<int>(b)));
}

/// The class of every buffer of `view` and of its children.
[[nodiscard]] scan_source_memory classify(cudf::column_view const& view)
{
  if (view.size() == 0) { return scan_source_memory::device; }
  auto memory = classify(view.head());
  if (view.nullable()) { memory = combine(memory, classify(view.null_mask())); }
  for (auto child = view.child_begin(); child != view.child_end(); ++child) {
    memory = combine(memory, classify(*child));
  }
  return memory;
}

}  // namespace

char const* to_string(scan_source_memory memory) noexcept
{
  switch (memory) {
    case scan_source_memory::device: return "device";
    case scan_source_memory::managed: return "managed";
    case scan_source_memory::host_registered: return "host_registered";
    default: return "unaddressable";
  }
}

scan_source_memory scan_reader::source_memory(std::size_t position)
{
  auto& known = _source_memory[position];
  if (known.has_value()) { return *known; }
  auto memory = scan_source_memory::device;
  bool const lightweight = is_lightweight(position);
  for (std::size_t slot = 0; slot < _all->size(); ++slot) {
    auto const& stored = (*_all)[slot].first->get_column(_column_indexes[position]);
    if (lightweight) {
      // CP6: the device reads the payloads and the mask in place; the directory is uploaded.
      auto const& storage = dynamic_cast<lightweight_column_interface const&>(stored).storage();
      memory              = combine(memory, classify(static_cast<void const*>(storage.payload())));
      memory = combine(memory, classify(static_cast<void const*>(storage.null_mask())));
      // Device memory is never lightweight: a device class means an empty buffer.
      if (memory == scan_source_memory::unaddressable) { break; }
      continue;
    }
    if (stored.layout() != column_layout::contiguous) {
      memory = scan_source_memory::unaddressable;
      break;
    }
    memory = combine(memory,
                     classify(dynamic_cast<contiguous_column_interface const&>(stored).view()));
    if (memory == scan_source_memory::unaddressable) { break; }
  }
  known = memory;
  return memory;
}

bool scan_reader::is_gatherable(std::size_t position)
{
  return _parameters.read_use_zero_copy &&
         source_memory(position) != scan_source_memory::unaddressable;
}

bool scan_reader::prefers_gather(read_space const& space,
                                 std::size_t position,
                                 std::uint64_t survivors)
{
  return is_gatherable(position) && scan_planning::prefer_gather(estimate(space, position),
                                                                 survivors,
                                                                 _parameters.scan_gather_max_cost_ratio);
}

// ----- Evidence -----

void scan_reader::open_site(utility::evidence_op_range& range, char const* kind, bool skipped)
{
  utility::evidence_op_inventory_extend(1);
  if (utility::evidence_op_plan_active()) { range.open(kind, skipped); }
}

void scan_reader::open_site(utility::evidence_op_range& range,
                            char const* kind,
                            utility::evidence_payload const& payload,
                            bool skipped)
{
  utility::evidence_op_inventory_extend(1);
  if (utility::evidence_op_plan_active()) { range.open(kind, payload, skipped); }
}

void scan_reader::mark_fetch(std::size_t position, char const* path, std::int64_t rows) const
{
  if (!utility::evidence_enabled()) { return; }
  try {
    utility::evidence_mark("scan_fetch",
                           label(),
                           utility::evidence_number(position),
                           path,
                           "rows=" + std::to_string(rows));
  } catch (...) {
    utility::evidence_record_loss();
  }
}

// ----- Device steps -----

std::vector<std::unique_ptr<cudf::column>> scan_reader::build(
  read_space const& space,
  std::span<std::size_t const> positions,
  std::vector<bool> deferrable,
  std::optional<device_cache_table_identity> const& cache_identity)
{
  std::vector<cudf::size_type> column_indexes;
  std::vector<cudf::data_type> data_types;
  column_indexes.reserve(positions.size());
  data_types.reserve(positions.size());
  for (auto const position : positions) {
    column_indexes.push_back(_column_indexes[position]);
    data_types.push_back(_data_types[position]);
  }
  GQE_EXPECTS(!space.pruning->empty(), "scan_reader::build: the read space is empty");
  auto const build_index = _builds++;
  if (cache_identity.has_value() && utility::evidence_enabled()) {
    // Opt-in evidence: the next builder segment is the call's only one that may hit or fill the
    // device column cache; its hit and fill sites belong to that segment.
    try {
      utility::evidence_mark("scan_build_cached", label());
    } catch (...) {
      utility::evidence_record_loss();
    }
  }
  if (utility::evidence_enabled()) {
    // Opt-in evidence: the next inventory block is this builder's (its `op_inventory`, or its
    // `op_inventory_extend` in extension mode), so the tools need no heuristic for builder blocks.
    try {
      utility::evidence_mark("scan_build",
                             label(),
                             utility::evidence_number(build_index),
                             cache_identity.has_value() ? "cached=1" : "cached=0",
                             "columns=" + std::to_string(positions.size()),
                             "rows=" + std::to_string(space.rows));
    } catch (...) {
      utility::evidence_record_loss();
    }
  }
  output_table_builder builder{
    _ctx_ref, std::move(column_indexes), std::move(data_types), space.pruning};
  builder.set_evidence_inventory_extension();
  builder.set_device_cache_identity(cache_identity);
  builder.set_deferrable_positions(std::move(deferrable));
  return builder.build_columns(_stream, _mr);
}

scan_mask scan_reader::evaluate(scan_conjunct const& conjunct,
                                std::span<cudf::column_view const> columns,
                                cudf::size_type rows)
{
  expression_binding const binding{std::span<cudf::size_type const>(conjunct.base_columns)};
  expression_input const input{cudf::table_view{std::vector<cudf::column_view>(columns.begin(),
                                                                               columns.end())},
                               binding,
                               rows};
  expression_evaluator evaluator(
    input, conjunct.expression.get(), _parameters.use_ast_jit, _stream, _mr);
  // Opt-in evidence: every evaluation is its own single-root inventory, so its root is ordinal 0.
  if (utility::evidence_enabled()) {
    utility::evidence_expression_inventory(1);
    evaluator.set_evidence_ordinal(0);
  }
  // A column-reference conjunct borrows its input column, which outlives the mask's use.
  auto [result, owner] = evaluator.evaluate(_parameters.filter_use_like_shift_and);
  GQE_EXPECTS(result.type().id() == cudf::type_id::BOOL8,
              "scan_reader: a filter conjunct must evaluate to BOOL8");
  GQE_EXPECTS(result.size() == rows, "scan_reader: a filter conjunct changed the row count");
  return {result, std::move(owner)};
}

void scan_reader::start_survivors(scan_state& state, cudf::column_view mask)
{
  auto const rows = static_cast<cudf::size_type>(state.space->rows);
  std::unique_ptr<cudf::column> sequence;
  {
    utility::evidence_op_range evidence_sequence;
    open_site(evidence_sequence, "other:sequence", rows == 0);
    sequence = cudf::sequence(rows, cudf::numeric_scalar<cudf::size_type>(0, true, _stream), _stream, _mr);
  }
  {
    utility::evidence_op_range evidence_mask;
    open_site(evidence_mask, "apply_mask", rows == 0);
    auto kept = cudf::apply_retention_mask(cudf::table_view{{sequence->view()}}, mask, _stream, _mr);
    state.positions = std::move(kept->release().front());
  }
  state.row_ids     = to_row_ids(*state.space, state.positions->view());
  state.is_all_rows = false;
}

std::unique_ptr<cudf::column> scan_reader::to_row_ids(read_space const& space,
                                                      cudf::column_view positions)
{
  utility::evidence_payload payload;
  payload.counts = space.segments.size() * sizeof(scan_planning::scan_segment);
  utility::evidence_op_range evidence_row_ids;
  open_site(evidence_row_ids, "other:scan_row_ids", payload, positions.size() == 0);
  return scan_positions_to_row_ids(positions, space.segments, _stream, _mr);
}

void scan_reader::narrow(scan_state& state, cudf::column_view mask)
{
  std::vector<cudf::column_view> views{state.row_ids->view(), state.positions->view()};
  std::vector<std::size_t> kept_positions;
  for (std::size_t p = 0; p < state.compact.size(); ++p) {
    if (state.compact[p] != nullptr) {
      views.push_back(state.compact[p]->view());
      kept_positions.push_back(p);
    }
  }
  utility::evidence_op_range evidence_mask;
  open_site(evidence_mask, "apply_mask", mask.size() == 0);
  auto kept    = cudf::apply_retention_mask(cudf::table_view{views}, mask, _stream, _mr);
  auto columns = kept->release();
  evidence_mask.close();
  state.row_ids   = std::move(columns[0]);
  state.positions = std::move(columns[1]);
  for (std::size_t k = 0; k < kept_positions.size(); ++k) {
    state.compact[kept_positions[k]] = std::move(columns[k + 2]);
  }
}

void scan_reader::gather_from_host(scan_state& state, std::span<std::size_t const> positions)
{
  if (positions.empty()) { return; }
  auto const survivors = state.row_ids->size();
  auto const num_slots = static_cast<std::int32_t>(_all->size());

  // The survivors of each row group: row ids are ascending, so each slot is one range.
  std::vector<std::int32_t> bounds(static_cast<std::size_t>(num_slots) + 1, 0);
  {
    std::unique_ptr<cudf::column> device_bounds;
    {
      utility::evidence_op_range evidence_bounds;
      open_site(evidence_bounds, "other:scan_slot_bounds");
      device_bounds = scan_slot_bounds(state.row_ids->view(), num_slots, _stream, _mr);
    }
    utility::evidence_op_range evidence_copy;
    utility::evidence_op_inventory_extend(1);
    if (utility::evidence_op_plan_active()) {
      evidence_copy.open_copy(utility::evidence_copy_direction::d2h,
                              bounds.size() * sizeof(std::int32_t),
                              utility::evidence_copy_part::counts);
    }
    GQE_CUDA_TRY(cudaMemcpyAsync(bounds.data(),
                                 device_bounds->view().data<std::int32_t>(),
                                 bounds.size() * sizeof(std::int32_t),
                                 cudaMemcpyDeviceToHost,
                                 _stream.get()));
    _stream.sync();
  }
  std::unique_ptr<cudf::column> local_rows;
  {
    utility::evidence_op_range evidence_local;
    open_site(evidence_local, "other:scan_local_rows", survivors == 0);
    local_rows = scan_local_rows(state.row_ids->view(), _stream, _mr);
  }

  std::vector<std::vector<std::unique_ptr<cudf::column>>> pieces(positions.size());
  for (std::int32_t slot = 0; slot < num_slots; ++slot) {
    auto const begin = bounds[slot];
    auto const end   = bounds[slot + 1];
    if (end <= begin) { continue; }
    auto const* row_group = (*_all)[slot].first;
    std::vector<cudf::column_view> sources;
    sources.reserve(positions.size());
    for (auto const position : positions) {
      auto const& stored = row_group->get_column(_column_indexes[position]);
      sources.push_back(dynamic_cast<contiguous_column_interface const&>(stored).view());
    }
    cudf::column_view const map{cudf::data_type{cudf::type_id::INT32},
                                end - begin,
                                local_rows->view().data<std::int32_t>() + begin,
                                nullptr,
                                0};
    std::unique_ptr<cudf::table> gathered;
    {
      // The device reads the surviving rows of the host row group in place (zero copy).
      utility::evidence_op_range evidence_gather;
      open_site(evidence_gather, "scan_gather");
      gathered = cudf::gather(cudf::table_view{sources},
                              map,
                              cudf::out_of_bounds_policy::DONT_CHECK,
                              _stream,
                              _mr);
    }
    mark_gather(slot, gathered->view(), positions, *state.space);
    auto columns = gathered->release();
    for (std::size_t k = 0; k < positions.size(); ++k) {
      pieces[k].push_back(std::move(columns[k]));
    }
  }

  for (std::size_t k = 0; k < positions.size(); ++k) {
    auto const position = positions[k];
    if (pieces[k].empty()) {
      state.compact[position] = cudf::make_empty_column(_data_types[position]);
    } else if (pieces[k].size() == 1) {
      state.compact[position] = std::move(pieces[k].front());
    } else {
      std::vector<cudf::column_view> views;
      views.reserve(pieces[k].size());
      for (auto const& piece : pieces[k]) {
        views.push_back(piece->view());
      }
      utility::evidence_op_range evidence_concatenate;
      open_site(evidence_concatenate, "concatenate");
      state.compact[position] = cudf::concatenate(views, _stream, _mr);
    }
    mark_fetch(position, "gather", survivors);
  }
}

void scan_reader::mark_gather(std::int32_t slot,
                              cudf::table_view const& gathered,
                              std::span<std::size_t const> positions,
                              read_space const& space)
{
  if (!utility::evidence_enabled()) { return; }
  try {
    // Logical output bytes of the gather, by part. The PCIe traffic of a gather from registered
    // host memory is not measured here: `est_scattered` is the cost rule's estimate of it
    // (`scan_planning::gather_bytes_per_row`), over the columns read from host memory only.
    utility::evidence_payload payload;
    auto const rows         = static_cast<std::uint64_t>(gathered.num_rows());
    auto memory             = scan_source_memory::device;
    std::uint64_t scattered = 0;
    for (std::size_t k = 0; k < positions.size(); ++k) {
      auto const column = gathered.column(static_cast<cudf::size_type>(k));
      if (column.type().id() == cudf::type_id::STRING) {
        cudf::strings_column_view const strings{column};
        if (rows > 0) {
          payload.offsets += (rows + 1) * cudf::size_of(strings.offsets().type());
          payload.chars += static_cast<std::uint64_t>(strings.chars_size(_stream));
        }
      } else {
        payload.values += rows * cudf::size_of(column.type());
      }
      if (column.nullable()) {
        payload.validity +=
          cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(rows));
      }
      // The class of this slot's own source buffers, not the column's aggregate over slots.
      auto const& stored = (*_all)[static_cast<std::size_t>(slot)].first->get_column(
        _column_indexes[positions[k]]);
      auto const source =
        classify(dynamic_cast<contiguous_column_interface const&>(stored).view());
      memory = std::max(memory, source);
      if (source == scan_source_memory::host_registered) {
        scattered += rows * scan_planning::gather_bytes_per_row(estimate(space, positions[k]));
      }
    }
    utility::evidence_mark("scan_gather_bytes",
                           label(),
                           "slot=" + std::to_string(slot),
                           "rows=" + std::to_string(rows),
                           std::string{"source="} + to_string(memory),
                           "out_values=" + std::to_string(payload.values),
                           "out_offsets=" + std::to_string(payload.offsets),
                           "out_chars=" + std::to_string(payload.chars),
                           "out_validity=" + std::to_string(payload.validity),
                           "est_scattered=" + std::to_string(scattered));
  } catch (...) {
    utility::evidence_record_loss();
  }
}

void scan_reader::ensure_compact(scan_state& state, std::span<std::size_t const> positions)
{
  auto const survivors = static_cast<std::uint64_t>(state.row_ids->size());
  std::vector<std::size_t> from_full;
  std::vector<std::size_t> to_gather;
  std::vector<std::size_t> to_upload;
  for (auto const position : positions) {
    if (state.compact[position] != nullptr) { continue; }
    if (std::ranges::find(from_full, position) != from_full.end() ||
        std::ranges::find(to_gather, position) != to_gather.end() ||
        std::ranges::find(to_upload, position) != to_upload.end()) {
      continue;
    }
    if (state.full[position] != nullptr) {
      from_full.push_back(position);
    } else if (survivors == 0) {
      state.compact[position] = cudf::make_empty_column(_data_types[position]);
      mark_fetch(position, "empty", 0);
    } else if (prefers_gather(*state.space, position, survivors)) {
      to_gather.push_back(position);
    } else {
      to_upload.push_back(position);
    }
  }

  if (!to_upload.empty()) {
    auto built = build(*state.space, to_upload, {}, std::nullopt);
    for (std::size_t k = 0; k < to_upload.size(); ++k) {
      state.full[to_upload[k]] = std::move(built[k]);
      mark_fetch(to_upload[k], "full", state.space->rows);
      from_full.push_back(to_upload[k]);
    }
  }
  if (!from_full.empty()) {
    std::vector<cudf::column_view> views;
    views.reserve(from_full.size());
    for (auto const position : from_full) {
      views.push_back(state.full[position]->view());
    }
    std::unique_ptr<cudf::table> compacted;
    {
      utility::evidence_op_range evidence_gather;
      open_site(evidence_gather, "gather", survivors == 0);
      compacted = cudf::gather(cudf::table_view{views},
                               state.positions->view(),
                               cudf::out_of_bounds_policy::DONT_CHECK,
                               _stream,
                               _mr);
    }
    auto columns = compacted->release();
    for (std::size_t k = 0; k < from_full.size(); ++k) {
      state.compact[from_full[k]] = std::move(columns[k]);
      // The full column is no longer needed: every later step narrows the compact one.
      state.full[from_full[k]].reset();
    }
  }
  // CP6: lightweight columns are gathered by their own kernels, the others by `cudf::gather`.
  std::vector<std::size_t> to_gather_lightweight;
  std::vector<std::size_t> to_gather_contiguous;
  for (auto const position : to_gather) {
    (is_lightweight(position) ? to_gather_lightweight : to_gather_contiguous).push_back(position);
  }
  gather_from_host(state, to_gather_contiguous);
  gather_lightweight(state, to_gather_lightweight);
}

bool scan_reader::is_lightweight(std::size_t position) const
{
  if (_all->empty()) { return false; }
  for (auto const& [row_group, result] : *_all) {
    if (row_group->get_column(_column_indexes[position]).layout() != column_layout::lightweight) {
      return false;
    }
  }
  return true;
}

namespace {

/// Upload `values` to a new device buffer.
template <typename T>
[[nodiscard]] rmm::device_buffer upload(std::vector<T> const& values,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  rmm::device_buffer device(std::max<std::size_t>(1, values.size() * sizeof(T)), stream, mr);
  if (!values.empty()) {
    GQE_CUDA_TRY(cudaMemcpyAsync(device.data(),
                                 values.data(),
                                 values.size() * sizeof(T),
                                 cudaMemcpyHostToDevice,
                                 stream.get()));
  }
  return device;
}

/// Read one device value of `bytes` bytes (4 or 8) back, under a `copy dir=d2h part=counts` site.
[[nodiscard]] std::uint64_t read_count(void const* device, std::size_t bytes, cuda::stream_ref stream)
{
  utility::evidence_op_range evidence_copy;
  utility::evidence_op_inventory_extend(1);
  if (utility::evidence_op_plan_active()) {
    evidence_copy.open_copy(
      utility::evidence_copy_direction::d2h, bytes, utility::evidence_copy_part::counts);
  }
  std::uint64_t value = 0;
  GQE_CUDA_TRY(cudaMemcpyAsync(&value, device, bytes, cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return value;
}

}  // namespace

void scan_reader::gather_lightweight(scan_state& state, std::span<std::size_t const> positions)
{
  if (positions.empty()) { return; }
  auto const survivors = static_cast<std::uint64_t>(state.row_ids->size());
  auto const* row_ids  = state.row_ids->view().data<std::int64_t>();
  for (auto const position : positions) {
    auto const type      = _data_types[position];
    bool const is_string = type.id() == cudf::type_id::STRING;

    // Descriptors of every partition of every slot; payloads stay in registered host memory.
    std::vector<lwc::device_partition> partitions;
    std::vector<lwc::gather_slot> slots(_all->size());
    bool nullable              = false;
    std::uint64_t chars_bound  = 0;
    for (std::size_t slot = 0; slot < _all->size(); ++slot) {
      auto const& stored  = (*_all)[slot].first->get_column(_column_indexes[position]);
      auto const& storage = dynamic_cast<lightweight_column_interface const&>(stored).storage();
      slots[slot]         = {partitions.size(),
                             storage.partition_size(),
                             reinterpret_cast<std::uint32_t const*>(storage.null_mask())};
      nullable            = nullable || storage.null_mask() != nullptr;
      chars_bound += storage.chars_bytes();
      for (std::uint64_t p = 0; p < storage.num_partitions(); ++p) {
        auto const& h = storage.headers()[p];
        partitions.push_back({h, storage.payload() + h.payload_offset, 0, h.num_rows, 0});
      }
    }
    // The slots are followed by the zeroed null counter, so that one upload initializes both.
    std::vector<std::byte> slot_bytes(slots.size() * sizeof(lwc::gather_slot) +
                                        sizeof(unsigned long long),
                                      std::byte{0});
    std::memcpy(slot_bytes.data(), slots.data(), slots.size() * sizeof(lwc::gather_slot));
    // Structural sizes of the descriptors, checked before any of them reaches the device.
    GQE_EXPECTS(slots.size() == _all->size() &&
                  slot_bytes.size() ==
                    slots.size() * sizeof(lwc::gather_slot) + sizeof(unsigned long long),
                "scan_reader: malformed lightweight gather slots");
    for (std::size_t slot = 0; slot < slots.size(); ++slot) {
      auto const end =
        slot + 1 < slots.size() ? slots[slot + 1].first_partition : partitions.size();
      GQE_EXPECTS(slots[slot].first_partition <= end && end <= partitions.size() &&
                    slots[slot].partition_size > 0,
                  "scan_reader: malformed lightweight gather partitions");
    }

    // Both descriptor uploads happen inside the first gather site (`upload_descriptors`).
    rmm::device_buffer device_partitions;
    rmm::device_buffer device_slots;
    lwc::device_partition const* d_partitions = nullptr;
    lwc::gather_slot const* d_slots           = nullptr;
    unsigned long long* null_counter          = nullptr;
    auto const upload_descriptors             = [&] {
      device_partitions = upload(partitions, _stream, _mr);
      device_slots      = upload(slot_bytes, _stream, _mr);
      d_partitions      = static_cast<lwc::device_partition const*>(device_partitions.data());
      d_slots           = static_cast<lwc::gather_slot const*>(device_slots.data());
      null_counter      = reinterpret_cast<unsigned long long*>(
        static_cast<std::byte*>(device_slots.data()) + slots.size() * sizeof(lwc::gather_slot));
    };

    rmm::device_buffer null_mask;
    auto const gather_validity = [&] {
      if (!nullable) { return; }
      null_mask = rmm::device_buffer(
        cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(survivors)), _stream, _mr);
      lwc::gather_validity(row_ids,
                           survivors,
                           d_slots,
                           static_cast<std::uint32_t*>(null_mask.data()),
                           null_counter,
                           _stream.get());
    };

    utility::evidence_payload out;
    std::unique_ptr<cudf::column> result;
    if (!is_string) {
      auto const width = static_cast<unsigned>(cudf::size_of(type));
      rmm::device_buffer values(survivors * width, _stream, _mr);
      {
        utility::evidence_op_range evidence_gather;
        open_site(evidence_gather, "other:lwc_gather");
        upload_descriptors();
        lwc::gather_fixed(
          row_ids, survivors, d_partitions, d_slots, width, values.data(), _stream.get());
        gather_validity();
      }
      out.values = survivors * width;
      cudf::size_type nulls = 0;
      if (nullable) {
        nulls = static_cast<cudf::size_type>(
          read_count(null_counter, sizeof(unsigned long long), _stream));
      }
      result = std::make_unique<cudf::column>(type,
                                              static_cast<cudf::size_type>(survivors),
                                              std::move(values),
                                              std::move(null_mask),
                                              nulls);
    } else {
      // The offsets are as wide as cuDF makes them for the gathered characters. Their bound
      // decides the scan's width; a wide scan whose total turns out narrow is cast back.
      GQE_EXPECTS(survivors <
                    static_cast<std::uint64_t>(std::numeric_limits<cudf::size_type>::max()),
                  "scan_reader: too many rows for a strings column",
                  std::overflow_error);
      bool const wide_scan =
        static_cast<std::int64_t>(chars_bound) >= cudf::strings::get_offset64_threshold();
      auto const offset_width = wide_scan ? 8 : 4;
      rmm::device_buffer offsets((survivors + 1) * offset_width, _stream, _mr);
      {
        utility::evidence_op_range evidence_gather;
        open_site(evidence_gather, "other:lwc_gather");
        upload_descriptors();
        lwc::gather_string_lengths(
          row_ids, survivors, d_partitions, d_slots, wide_scan, offsets.data(), _stream.get());
        lwc::exclusive_scan_offsets(offsets.data(), survivors + 1, wide_scan, _stream.get(), _mr);
      }
      auto const total = read_count(
        static_cast<std::byte const*>(offsets.data()) + survivors * offset_width, offset_width, _stream);
      rmm::device_buffer chars(total, _stream, _mr);
      std::unique_ptr<cudf::column> offsets_column = std::make_unique<cudf::column>(
        cudf::data_type{wide_scan ? cudf::type_id::INT64 : cudf::type_id::INT32},
        static_cast<cudf::size_type>(survivors + 1),
        std::move(offsets),
        rmm::device_buffer{},
        0);
      bool const wide = static_cast<std::int64_t>(total) >= cudf::strings::get_offset64_threshold();
      GQE_EXPECTS(!wide || cudf::strings::is_large_strings_enabled(),
                  "scan_reader: size of output exceeds the column size limit",
                  std::overflow_error);
      {
        utility::evidence_op_range evidence_gather;
        open_site(evidence_gather, "other:lwc_gather");
        lwc::gather_string_chars(row_ids,
                                 survivors,
                                 d_partitions,
                                 d_slots,
                                 wide_scan,
                                 offsets_column->view().head(),
                                 static_cast<std::byte*>(chars.data()),
                                 _stream.get());
        gather_validity();
        if (wide_scan && !wide) {
          offsets_column =
            cudf::cast(offsets_column->view(), cudf::data_type{cudf::type_id::INT32}, _stream, _mr);
        }
      }
      out.offsets = (survivors + 1) * (wide ? 8 : 4);
      out.chars   = total;
      cudf::size_type nulls = 0;
      if (nullable) {
        nulls = static_cast<cudf::size_type>(
          read_count(null_counter, sizeof(unsigned long long), _stream));
      }
      result = cudf::make_strings_column(static_cast<cudf::size_type>(survivors),
                                         std::move(offsets_column),
                                         std::move(chars),
                                         nulls,
                                         std::move(null_mask));
    }
    if (nullable) {
      out.validity = cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(survivors));
    }
    if (utility::evidence_enabled()) {
      try {
        auto const estimate_bytes =
          survivors * scan_planning::gather_bytes_per_row(estimate(*state.space, position));
        utility::evidence_mark("scan_lwc_gather_bytes",
                               label(),
                               "pos=" + std::to_string(position),
                               "rows=" + std::to_string(survivors),
                               "slots=" + std::to_string(_all->size()),
                               "source=host_registered",
                               "out_values=" + std::to_string(out.values),
                               "out_offsets=" + std::to_string(out.offsets),
                               "out_chars=" + std::to_string(out.chars),
                               "out_validity=" + std::to_string(out.validity),
                               "est_scattered=" + std::to_string(estimate_bytes));
      } catch (...) {
        utility::evidence_record_loss();
      }
    }
    state.compact[position] = std::move(result);
    mark_fetch(position, "gather", static_cast<std::int64_t>(survivors));
  }
}

std::vector<cudf::column_view> scan_reader::conjunct_inputs(scan_state const& state,
                                                            scan_conjunct const& conjunct) const
{
  std::vector<cudf::column_view> views;
  views.reserve(conjunct.positions.size());
  for (auto const position : conjunct.positions) {
    auto const& column = state.is_all_rows ? state.full[position] : state.compact[position];
    GQE_EXPECTS(column != nullptr, "scan_reader: a conjunct column is not materialized");
    views.push_back(column->view());
  }
  return views;
}

void scan_reader::mark_step(std::size_t step, std::int64_t survivors, std::int64_t of) const
{
  if (!utility::evidence_enabled()) { return; }
  try {
    utility::evidence_mark("scan_lm_step",
                           label(),
                           utility::evidence_number(step),
                           "survivors=" + std::to_string(survivors),
                           "of=" + std::to_string(of));
  } catch (...) {
    utility::evidence_record_loss();
  }
}

bool scan_reader::any_gather(read_space const& space,
                             scan_state const& state,
                             std::uint64_t survivors)
{
  for (std::size_t position = 0; position < _column_indexes.size(); ++position) {
    if (state.full[position] == nullptr && prefers_gather(space, position, survivors)) {
      return true;
    }
  }
  return false;
}

std::int64_t scan_reader::count_survivors(cudf::column_view mask)
{
  // An empty or all-NULL mask has no valid row: cuDF's SUM would return an invalid scalar without
  // reducing, so neither the reduction nor a read back runs (one skipped site, as
  // `column_materialization.cpp`'s `mask_count`).
  if (mask.size() == mask.null_count()) {
    utility::evidence_op_range evidence_count;
    open_site(evidence_count, "other:count_survivors", /*skipped=*/true);
    return 0;
  }
  std::unique_ptr<cudf::scalar> count;
  {
    utility::evidence_op_range evidence_count;
    open_site(evidence_count, "other:count_survivors");
    count = cudf::reduce(mask,
                         *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                         cudf::data_type{cudf::type_id::INT64},
                         _stream,
                         _mr);
  }
  // At least one valid row: the sum is valid, so only its 8-byte value is read back.
  utility::evidence_op_range evidence_copy;
  utility::evidence_op_inventory_extend(1);
  if (utility::evidence_op_plan_active()) {
    evidence_copy.open_copy(utility::evidence_copy_direction::d2h,
                            sizeof(std::int64_t),
                            utility::evidence_copy_part::counts);
  }
  return static_cast<cudf::numeric_scalar<std::int64_t> const&>(*count).value(_stream);
}

bool scan_reader::filter(scan_state& state,
                         std::span<scan_conjunct const* const> conjuncts,
                         bool allow_fallback)
{
  for (std::size_t step = 0; step < conjuncts.size(); ++step) {
    auto const& conjunct = *conjuncts[step];
    std::int64_t rows    = 0;
    if (state.is_all_rows) {
      rows = state.space->rows;
      // The plain read if no column still to fetch could be gathered at any survivor count: then
      // the filter is not evaluated here at all.
      if (allow_fallback && rows > 0 && !any_gather(*state.space, state, 1)) { return false; }
      auto const input = conjunct_inputs(state, conjunct);
      auto mask        = evaluate(conjunct, input, static_cast<cudf::size_type>(rows));
      if (allow_fallback) {
        // The plain read, unless some column still to fetch would be gathered at this count. No
        // survivor positions are built before this decision.
        auto const survivors  = count_survivors(mask.view);
        state.survivor_count  = survivors;
        mark_step(step, survivors, rows);
        if (survivors > 0 && !any_gather(*state.space, state, static_cast<std::uint64_t>(survivors))) {
          return false;
        }
        start_survivors(state, mask.view);
        continue;
      }
      start_survivors(state, mask.view);
    } else {
      rows = state.row_ids->size();
      if (rows == 0) { break; }
      ensure_compact(state, conjunct.positions);
      auto const input = conjunct_inputs(state, conjunct);
      auto const mask  = evaluate(conjunct, input, static_cast<cudf::size_type>(rows));
      narrow(state, mask.view);
    }
    state.survivor_count = state.row_ids->size();
    mark_step(step, state.survivor_count, rows);
  }
  return true;
}

std::unique_ptr<cudf::table> scan_reader::assemble_compact(scan_state& state)
{
  std::vector<std::size_t> all(_column_indexes.size());
  std::iota(all.begin(), all.end(), std::size_t{0});
  ensure_compact(state, all);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(all.size());
  for (auto& column : state.compact) {
    // A survivor column without nulls carries no mask, as an upload without nulls does not.
    if (column->nullable() && column->null_count() == 0) {
      column->set_null_mask(rmm::device_buffer{0, _stream, _mr}, 0);
    }
    columns.push_back(std::move(column));
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

std::unique_ptr<cudf::table> scan_reader::assemble_full(scan_state& state)
{
  std::vector<std::size_t> missing;
  for (std::size_t position = 0; position < state.full.size(); ++position) {
    if (state.full[position] == nullptr) { missing.push_back(position); }
  }
  if (!missing.empty()) {
    auto built = build(*state.space, missing, {}, std::nullopt);
    for (std::size_t k = 0; k < missing.size(); ++k) {
      state.full[missing[k]] = std::move(built[k]);
      mark_fetch(missing[k], "full", state.space->rows);
    }
  }
  return std::make_unique<cudf::table>(std::move(state.full));
}

std::vector<scan_conjunct const*> scan_reader::order_conjuncts(read_space const& space,
                                                               scan_lm_plan const& plan) const
{
  std::vector<std::uint64_t> costs;
  costs.reserve(plan.conjuncts.size());
  for (auto const& conjunct : plan.conjuncts) {
    std::uint64_t cost = 0;
    for (auto const position : conjunct.positions) {
      cost += estimate(space, position).full_bytes;
    }
    // A conjunct that may throw sees every row: it goes first.
    costs.push_back(conjunct.may_throw ? 0 : cost);
  }
  std::vector<scan_conjunct const*> ordered;
  for (auto const index : scan_planning::order_by_cost(costs)) {
    ordered.push_back(&plan.conjuncts[index]);
  }
  return ordered;
}

void scan_reader::mark_begin(scan_lm_plan const& plan, read_space const& space) const
{
  if (!utility::evidence_enabled()) { return; }
  try {
    utility::evidence_mark("scan_lm",
                           label(),
                           "conjuncts=" + std::to_string(plan.conjuncts.size()),
                           "columns=" + std::to_string(_column_indexes.size()),
                           "rows=" + std::to_string(space.rows));
  } catch (...) {
    utility::evidence_record_loss();
  }
}

// ----- Entry point -----

std::unique_ptr<cudf::table> read_space_late_materialized(
  scan_reader& reader,
  read_space const& space,
  scan_lm_plan const& plan,
  std::optional<device_cache_table_identity> const& cache_identity,
  std::size_t num_positions)
{
  // A space without rows (a split of stored empty row groups): the caller reads as without late
  // materialization, before any device work.
  if (space.pruning->empty() || space.rows == 0) { return nullptr; }
  auto const ordered = reader.order_conjuncts(space, plan);
  GQE_EXPECTS(!ordered.empty(), "read_late_materialized: the plan has no conjunct");

  // The first fetch builds the first conjunct's columns; every other column is deferrable.
  std::vector<bool> deferrable(num_positions, true);
  for (auto const position : ordered.front()->positions) {
    deferrable[position] = false;
  }
  bool const has_later_fetch =
    std::ranges::any_of(deferrable, [](bool is_deferrable) { return is_deferrable; });
  if (!has_later_fetch) { return nullptr; }

  reader.mark_begin(plan, space);
  scan_state state;
  state.space = &space;
  state.compact.resize(num_positions);
  std::vector<std::size_t> all(num_positions);
  std::iota(all.begin(), all.end(), std::size_t{0});
  state.full = reader.build(space, all, deferrable, cache_identity);
  for (std::size_t position = 0; position < num_positions; ++position) {
    if (state.full[position] != nullptr) {
      reader.mark_fetch(position, deferrable[position] ? "cache" : "first", space.rows);
    }
  }

  if (!reader.filter(state, ordered, /*allow_fallback=*/true)) {
    if (utility::evidence_enabled()) {
      try {
        // survivors=-1: the filter was not evaluated, no column could be gathered.
        utility::evidence_mark("scan_lm_fallback",
                               reader.label(),
                               "survivors=" + std::to_string(state.survivor_count),
                               "of=" + std::to_string(space.rows));
      } catch (...) {
        utility::evidence_record_loss();
      }
    }
    return reader.assemble_full(state);
  }
  return reader.assemble_compact(state);
}

std::unique_ptr<cudf::table> read_late_materialized(scan_lm_inputs const& inputs,
                                                    scan_lm_plan const& plan,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  scan_reader reader{
    inputs.ctx_ref, inputs.column_indexes, inputs.data_types, inputs.pruning_results, stream, mr};
  auto const space = reader.whole_space();
  return read_space_late_materialized(
    reader, space, plan, inputs.cache_identity, inputs.column_indexes.size());
}

}  // namespace gqe::storage::detail
