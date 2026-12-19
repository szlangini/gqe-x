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

#include <gqe/qep/operator/hash_join.hpp>

#include <gqe/qep/operator/filter_join_indices.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>

#include "join_output.hpp"
#include "materialized_chunks.hpp"

#include <gqe/qep/column_materialization.hpp>
#include <gqe/qep/indirect_gather.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_checks.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {

namespace {

// ----- Build state -----

/**
 * @brief Retains build chunks until the fold is finalized.
 *
 * `mutex` protects `chunks`. Each `next` call prepares and validates one complete chunk before
 * locking, then atomically appends that chunk. The fold lifecycle guarantees that `finalize` runs
 * only after all `next` calls return, so finalization reads `chunks` without the mutex.
 */
struct build_accumulator : public task_private_state {
  std::mutex mutex;                     ///< Protects every mutation of `chunks`.
  std::vector<state_container> chunks;  ///< Complete retained chunks in append order.
};

/**
 * @brief Owns the finalized build payload and the hash join that views its selected keys.
 *
 * The payload states precede `_cached_join` in declaration order, ensuring that destruction
 * releases the viewing hash join before its backing columns. After construction the state is
 * immutable, so multiple probe tasks may share it concurrently.
 */
class build_state : public task_private_state {
 public:
  build_state(state_container build_column_states,
              detail::join_materialized_column_layout column_layout,
              std::vector<cudf::size_type> build_key_indices,
              cudf::null_equality null_equality,
              bool is_hash_map_cache_enabled,
              query_stream const& stream_handle,
              rmm::device_async_resource_ref mr)
    : _build_column_states{std::move(build_column_states)},
      _column_layout{std::move(column_layout)},
      _build_key_indices{std::move(build_key_indices)},
      _null_equality{null_equality}
  {
    auto const stream = stream_handle.ref();
    if (_build_column_states.empty()) { return; }

    auto const relation = to_table_view(state_container_view(_build_column_states));
    GQE_EXPECTS(relation.has_value(), "hash_join build_state: states must form a plain table");
    _build_keys = relation->select(_column_layout.remap(_build_key_indices));
    if (is_hash_map_cache_enabled) {
      // Opt-in evidence: building the cached hash table is one `hash_build` site. cuDF returns
      // before its memsets and build kernel for an empty build table (hash_join.cu:91/101).
      utility::evidence_op_range evidence_build;
      if (utility::evidence_op_plan_active()) {
        evidence_build.open("hash_build", _build_keys.num_rows() == 0);
      }
      _cached_join = std::make_unique<cudf::hash_join>(_build_keys, _null_equality, stream, mr);
      evidence_build.close();
    }
  }

  [[nodiscard]] bool has_build_relation() const noexcept { return !_build_column_states.empty(); }

  [[nodiscard]] cudf::table_view build_relation_view() const
  {
    auto const relation = to_table_view(state_container_view(_build_column_states));
    GQE_EXPECTS(relation.has_value(), "hash_join build_state: no build relation is available");
    return *relation;
  }

  [[nodiscard]] cudf::table_view build_keys() const noexcept { return _build_keys; }
  /** @brief The build row count, without copying the key view (evidence checks). */
  [[nodiscard]] cudf::size_type build_key_rows() const noexcept { return _build_keys.num_rows(); }

  [[nodiscard]] detail::join_materialized_column_layout const& column_layout() const noexcept
  {
    return _column_layout;
  }

  [[nodiscard]] cudf::null_equality null_equality() const noexcept { return _null_equality; }

  [[nodiscard]] cudf::hash_join const* cached_join() const noexcept { return _cached_join.get(); }

  [[nodiscard]] state_container_view build_column_states() const noexcept
  {
    return state_container_view(_build_column_states);
  }

 private:
  // Declaration order is intentional. `_cached_join` must be destroyed before the columns that
  // back `_build_keys`.
  state_container _build_column_states;
  detail::join_materialized_column_layout _column_layout;
  std::vector<cudf::size_type> _build_key_indices;
  cudf::table_view _build_keys;
  cudf::null_equality _null_equality;
  std::unique_ptr<cudf::hash_join> _cached_join;
};

// ----- Probing -----

[[nodiscard]] std::pair<std::unique_ptr<rmm::device_uvector<cudf::size_type>>,
                        std::unique_ptr<rmm::device_uvector<cudf::size_type>>>
probe_hash_join(cudf::hash_join const& join,
                cudf::table_view probe_keys,
                join_type_type join_type,
                std::size_t output_size,
                query_stream const& stream_handle,
                rmm::device_async_resource_ref mr)
{
  // The size comes from `probe_hash_join_size`, so cuDF skips its own count.
  auto const stream = stream_handle.ref();
  switch (join_type) {
    case join_type_type::inner: return join.inner_join(probe_keys, output_size, stream, mr);
    case join_type_type::left: return join.left_join(probe_keys, output_size, stream, mr);
    default: throw std::logic_error("hash_join_probe_task: unsupported join type");
  }
}

[[nodiscard]] std::size_t probe_hash_join_size(cudf::hash_join const& join,
                                               cudf::table_view probe_keys,
                                               join_type_type join_type,
                                               query_stream const& stream_handle)
{
  auto const stream = stream_handle.ref();
  switch (join_type) {
    case join_type_type::inner: return join.inner_join_size(probe_keys, stream);
    case join_type_type::left: return join.left_join_size(probe_keys, stream);
    default: throw std::logic_error("hash_join_probe_task: unsupported join type");
  }
}

constexpr auto size_type_max = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());

/** @brief Whether two column views view the same device data. */
[[nodiscard]] bool same_view(cudf::column_view const& lhs, cudf::column_view const& rhs)
{
  if (lhs.type() != rhs.type() || lhs.size() != rhs.size() || lhs.offset() != rhs.offset() ||
      lhs.head() != rhs.head() || lhs.null_mask() != rhs.null_mask() ||
      lhs.num_children() != rhs.num_children()) {
    return false;
  }
  for (cudf::size_type i = 0; i < lhs.num_children(); ++i) {
    if (!same_view(lhs.child(i), rhs.child(i))) { return false; }
  }
  return true;
}

/**
 * @brief Whether two relation sources view the same columns. Each slice wraps the same build and
 * probe column states in a relation source of its own.
 */
[[nodiscard]] bool same_relation(indirect_table_source_state const& lhs,
                                 indirect_table_source_state const& rhs)
{
  if (&lhs == &rhs) { return true; }
  if (lhs.num_columns() != rhs.num_columns() || lhs.row_count() != rhs.row_count()) {
    return false;
  }
  for (cudf::size_type i = 0; i < lhs.num_columns(); ++i) {
    if (!same_view(lhs.column(i), rhs.column(i))) { return false; }
  }
  return true;
}

/**
 * @brief Concatenate the filtered outputs of the slices of one probe batch (F41).
 *
 * Every slice output comes from the same residual filter over the same build and probe sources,
 * so its columns share gather sources in the same pattern, over the same relations and bounds
 * policies. Each shared source becomes one source over the concatenated position lists.
 */
[[nodiscard]] state_container concatenate_slice_outputs(std::vector<state_container>&& slices,
                                                        query_stream const& stream_handle,
                                                        rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(!slices.empty(), "hash_join_probe_task::next: a sliced probe has no slices");
  if (try_row_count(slices.front()).has_value()) {
    std::size_t rows = 0;
    for (auto const& slice : slices) {
      auto const count = try_row_count(slice);
      GQE_EXPECTS(count.has_value(), "hash_join_probe_task::next: slice output shapes differ");
      rows += static_cast<std::size_t>(*count);
    }
    GQE_EXPECTS(rows <= size_type_max,
                "hash_join_probe_task::next: the residual keeps more than 2^31 - 1 rows of one "
                "probe batch",
                std::overflow_error);
    return make_row_count_container(static_cast<cudf::size_type>(rows));
  }

  // An empty plain slice output contributes no rows.
  std::vector<indirect_table_view> indirect_slices;
  std::vector<std::size_t> indirect_slice_indices;
  for (std::size_t i = 0; i < slices.size(); ++i) {
    if (auto view = indirect_table_view::try_from(slices[i]); view.has_value()) {
      indirect_slices.push_back(std::move(*view));
      indirect_slice_indices.push_back(i);
    } else {
      auto const plain = to_table_view(slices[i]);
      GQE_EXPECTS(plain.has_value() && plain->num_rows() == 0,
                  "hash_join_probe_task::next: a slice output is neither indirect nor empty");
    }
  }
  if (indirect_slices.empty()) { return std::move(slices.front()); }

  auto const column_state = [](indirect_table_view const& view, std::size_t column) {
    return std::get<state_kind::indirect_column>(*view.columns[column]).state();
  };
  auto const& first        = indirect_slices.front();
  auto const column_count  = first.columns.size();
  // group[j]: the first column that shares column j's gather source.
  auto const source_groups = [&](indirect_table_view const& view) {
    std::vector<std::size_t> group(view.columns.size());
    for (std::size_t j = 0; j < view.columns.size(); ++j) {
      group[j] = j;
      for (std::size_t i = 0; i < j; ++i) {
        if (column_state(view, i)->gather_source() == column_state(view, j)->gather_source()) {
          group[j] = group[i];
          break;
        }
      }
    }
    return group;
  };
  auto const groups = source_groups(first);
  for (auto const& view : indirect_slices) {
    GQE_EXPECTS(view.columns.size() == column_count && source_groups(view) == groups,
                "hash_join_probe_task::next: slice outputs share sources differently");
    for (std::size_t j = 0; j < column_count; ++j) {
      auto const& column   = *column_state(view, j);
      auto const& expected = *column_state(first, j);
      GQE_EXPECTS(column.source_column_index() == expected.source_column_index() &&
                    same_relation(*column.gather_source()->relation_source(),
                                  *expected.gather_source()->relation_source()) &&
                    column.gather_source()->bounds_policy() ==
                      expected.gather_source()->bounds_policy(),
                  "hash_join_probe_task::next: slice outputs have different sources");
    }
  }

  std::vector<indirect_gather_source> sources(column_count);
  state_container output;
  output.reserve(column_count);
  for (std::size_t j = 0; j < column_count; ++j) {
    if (groups[j] == j) {
      std::vector<cudf::column_view> positions;
      positions.reserve(indirect_slices.size());
      std::size_t rows = 0;
      for (auto const& view : indirect_slices) {
        auto const& list = column_state(view, j)->gather_source()->position_list();
        positions.push_back(list->column().view());
        rows += static_cast<std::size_t>(list->column().size());
      }
      GQE_EXPECTS(rows <= size_type_max,
                  "hash_join_probe_task::next: the residual keeps more than 2^31 - 1 rows of one "
                  "probe batch",
                  std::overflow_error);
      auto const& source = column_state(first, j)->gather_source();
      sources[j]         = indirect_gather_source_state::make(
        source->relation_source(),
        make_position_list(cudf::concatenate(positions, stream_handle.ref(), mr), stream_handle),
        source->bounds_policy());
    }
    output.push_back(indirect_column_state::make(sources[groups[j]],
                                                 column_state(first, j)->source_column_index()));
  }
  for (auto const& slice : slices) {
    order_deallocation_after_stream_use(slice, stream_handle);
  }
  return output;
}


/**
 * @brief Probe `probe_keys` in row slices of at most `max_pairs` matches and filter each slice with
 * `filter` (F41). Returns the concatenated filtered output; `slice_count` receives the number of
 * probed slices.
 *
 * The first split is into `ceil(match_count / max_pairs)` equal contiguous row ranges. A range with
 * more than `max_pairs` matches is halved, first half first, so the slices keep probe-row order.
 *
 * @throws std::overflow_error If one probe row has more than `max_pairs` matches, or the residual
 * keeps more than `2^31 - 1` rows.
 */
[[nodiscard]] state_container probe_slices(cudf::hash_join const& join,
                                           cudf::table_view probe_keys,
                                           std::size_t match_count,
                                           join_type_type join_type,
                                           std::size_t max_pairs,
                                           filter_join_indices_task const& filter,
                                           std::span<cudf::size_type const> projection_indices,
                                           build_state const& build,
                                           logical_table_view const& probe,
                                           position_list_handle const& probe_rows,
                                           cudf::out_of_bounds_policy build_policy,
                                           std::size_t& slice_count,
                                           query_stream const& stream_handle,
                                           rmm::device_async_resource_ref mr)
{
  auto const rows = static_cast<std::size_t>(probe_keys.num_rows());
  GQE_EXPECTS(max_pairs >= 1 && match_count > max_pairs && rows > 0,
              "hash_join_probe_task::next: probe_slices needs more matches than max_pairs");
  auto const initial = std::min(rows, (match_count + max_pairs - 1) / max_pairs);

  // Pending row ranges, the next one at the back.
  std::vector<std::pair<std::size_t, std::size_t>> pending;
  pending.reserve(initial);
  for (std::size_t i = initial; i > 0; --i) {
    pending.emplace_back(rows * (i - 1) / initial, rows * i / initial);
  }

  std::vector<state_container> outputs;
  slice_count = 0;
  while (!pending.empty()) {
    auto const [begin, end] = pending.back();
    pending.pop_back();
    if (begin == end) { continue; }
    auto const slice_keys = cudf::slice(
      probe_keys, {static_cast<cudf::size_type>(begin), static_cast<cudf::size_type>(end)});
    auto const count = probe_hash_join_size(join, slice_keys.front(), join_type, stream_handle);
    if (count > max_pairs) {
      GQE_EXPECTS(end - begin > 1,
                  "hash_join_probe_task::next: one probe row matches more than "
                  "join_probe_max_pairs build rows",
                  std::overflow_error);
      auto const middle = begin + (end - begin) / 2;
      pending.emplace_back(middle, end);
      pending.emplace_back(begin, middle);
      continue;
    }
    ++slice_count;
    auto [probe_matches, build_matches] =
      probe_hash_join(join, slice_keys.front(), join_type, count, stream_handle, mr);
    GQE_EXPECTS(probe_matches != nullptr && build_matches != nullptr,
                "hash_join_probe_task::next: cuDF returned null match vectors");
    GQE_EXPECTS(probe_matches->size() == build_matches->size(),
                "hash_join_probe_task::next: match-vector sizes differ");
    auto build_positions = make_position_list(
      std::make_unique<cudf::column>(std::move(*build_matches), rmm::device_buffer{}, 0),
      stream_handle);
    auto probe_positions = make_position_list(
      std::make_unique<cudf::column>(std::move(*probe_matches), rmm::device_buffer{}, 0),
      stream_handle);
    // Slice positions address the slice's keys: map them to compacted rows, then to logical rows.
    cudf::numeric_scalar<cudf::size_type> const first_row{
      static_cast<cudf::size_type>(begin), true, stream_handle.ref(), mr};
    auto const slice_rows = make_position_list(
      cudf::sequence(static_cast<cudf::size_type>(end - begin), first_row, stream_handle.ref(), mr),
      stream_handle);
    probe_positions = compose_position_lists(slice_rows, probe_positions, stream_handle, mr);
    if (probe_rows != nullptr) {
      probe_positions = compose_position_lists(probe_rows, probe_positions, stream_handle, mr);
    }
    auto candidates = detail::make_join_indirect_output(projection_indices,
                                                        build.build_column_states(),
                                                        build.column_layout(),
                                                        probe,
                                                        build_positions,
                                                        probe_positions,
                                                        build_policy,
                                                        stream_handle,
                                                        mr);
    outputs.push_back(filter.filter_candidates(candidates, stream_handle, mr));
    order_deallocation_after_stream_use(candidates, stream_handle);
  }
  return concatenate_slice_outputs(std::move(outputs), stream_handle, mr);
}

}  // namespace

hash_join_build_task::hash_join_build_task(cudf::size_type build_logical_column_count,
                                           std::vector<cudf::size_type> build_key_indices,
                                           std::vector<cudf::size_type> projected_payload_indices,
                                           cudf::null_equality null_equality,
                                           bool is_hash_map_cache_enabled)
  : _build_key_indices{std::move(build_key_indices)},
    _column_layout{build_logical_column_count, _build_key_indices, projected_payload_indices},
    _null_equality{null_equality},
    _is_hash_map_cache_enabled{is_hash_map_cache_enabled}
{
  GQE_EXPECTS(!_build_key_indices.empty(),
              "hash_join_build_task: build_key_indices must be non-empty",
              std::invalid_argument);
}

std::unique_ptr<task> hash_join_build_task::clone() const
{
  return std::make_unique<hash_join_build_task>(*this);
}

state_container hash_join_build_task::initialize(context_reference,
                                                 query_stream const&,
                                                 rmm::device_async_resource_ref) const
{
  utility::nvtx_scoped_range range{"qep::hash_join_build_task::initialize"};
  utility::evidence_op_inventory(0, "initialize_host_only");
  return state_container_builder()
    .add_state(state_kind::task_private{std::make_unique<build_accumulator>()})
    .build();
}

void hash_join_build_task::next(state_container_view inputs,
                                state_container_view accumulator,
                                context_reference,
                                query_stream const& stream_handle,
                                rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"qep::hash_join_build_task::next"};
  auto const logical = logical_table_view::try_from(inputs);
  GQE_EXPECTS(logical.has_value(), "hash_join_build_task::next: input must be a logical relation");
  GQE_EXPECTS(logical->num_columns() == _column_layout.logical_column_count(),
              "hash_join_build_task::next: input logical width differs from configuration");
  GQE_EXPECTS(accumulator.size() == 1,
              "hash_join_build_task::next: expected exactly one accumulator state");

  // Opt-in evidence: the compaction and gather sites of the build chunk.
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(evidence_materialization_op_count(
      *logical, _column_layout.logical_indices(), /*compacted=*/true), "view_only_input");
    evidence_logical_input(*logical);
  }
  column_materialization materialized =
    materialize_compacted_columns(*logical, _column_layout.logical_indices(), stream_handle, mr);
  auto chunk  = std::move(materialized).release_column_states();
  auto& state = get_task_private_state<build_accumulator>(accumulator, 0);
  {
    std::scoped_lock const guard{state.mutex};
    state.chunks.push_back(std::move(chunk));
  }
}

state_container hash_join_build_task::finalize(state_container&& accumulator,
                                               context_reference,
                                               query_stream const& stream_handle,
                                               rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"qep::hash_join_build_task::finalize"};
  GQE_EXPECTS(accumulator.size() == 1,
              "hash_join_build_task::finalize: expected exactly one accumulator state");
  auto& state = get_task_private_state<build_accumulator>(accumulator, 0);

  // Opt-in evidence: the concatenation sites, then the cached `hash_build` site.
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(
      state.chunks.empty() ? 0
                           : detail::evidence_materialized_chunks_op_count(state.chunks) +
                               (_is_hash_map_cache_enabled ? 1 : 0), "empty_input");
  }
  auto concatenated = detail::concatenate_materialized_chunks(state.chunks, stream_handle, mr);
  state_container build_column_states;
  if (concatenated.table.has_value()) {
    build_column_states =
      state_container_builder().add_state(std::move(*concatenated.table), stream_handle).build();
  }

  auto finalized = std::make_unique<build_state>(std::move(build_column_states),
                                                 _column_layout,
                                                 _build_key_indices,
                                                 _null_equality,
                                                 _is_hash_map_cache_enabled,
                                                 stream_handle,
                                                 mr);
  return state_container_builder()
    .add_state(state_kind::task_private{std::move(finalized)})
    .build();
}

hash_join_probe_task::hash_join_probe_task(
  std::vector<cudf::size_type> probe_key_indices,
  join_type_type join_type,
  std::vector<cudf::size_type> projection_indices,
  std::vector<cudf::data_type> output_data_types,
  std::shared_ptr<filter_join_indices_task const> residual_filter,
  std::size_t max_pairs)
  : _probe_key_indices{std::move(probe_key_indices)},
    _join_type{join_type},
    _projection_indices{std::move(projection_indices)},
    _output_data_types{std::move(output_data_types)},
    _residual_filter{std::move(residual_filter)},
    _max_pairs{max_pairs}
{
  GQE_EXPECTS(_max_pairs >= 1 && _max_pairs <= size_type_max,
              "hash_join_probe_task: max_pairs must be in [1, 2^31 - 1]",
              std::invalid_argument);
  GQE_EXPECTS(!_probe_key_indices.empty(),
              "hash_join_probe_task: probe_key_indices must be non-empty",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_probe_key_indices, [](auto index) { return index >= 0; }),
              "hash_join_probe_task: key indices must be non-negative",
              std::invalid_argument);
  GQE_EXPECTS(_join_type == join_type_type::inner || _join_type == join_type_type::left,
              "hash_join_probe_task: only inner and left joins are supported",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_projection_indices, [](auto index) { return index >= 0; }),
              "hash_join_probe_task: projection indices must be non-negative",
              std::invalid_argument);
  GQE_EXPECTS(_projection_indices.size() == _output_data_types.size(),
              "hash_join_probe_task: projection and output type counts must match",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_output_data_types,
                                  [](cudf::data_type type) {
                                    return cudf::is_fixed_width(type) ||
                                           type.id() == cudf::type_id::STRING;
                                  }),
              "hash_join_probe_task: output types must be fixed-width or STRING",
              std::invalid_argument);
}

std::unique_ptr<task> hash_join_probe_task::clone() const
{
  return std::make_unique<hash_join_probe_task>(_probe_key_indices,
                                                _join_type,
                                                _projection_indices,
                                                _output_data_types,
                                                _residual_filter,
                                                _max_pairs);
}

state_container hash_join_probe_task::initialize(state_container_view inputs,
                                                 context_reference,
                                                 query_stream const&,
                                                 rmm::device_async_resource_ref) const
{
  utility::nvtx_scoped_range range{"qep::hash_join_probe_task::initialize"};
  utility::evidence_op_inventory(0, "initialize_host_only");
  GQE_EXPECTS(inputs.size() == 1,
              "hash_join_probe_task::initialize: expected exactly one build state");
  std::ignore = get_task_private_state<build_state>(inputs, 0);
  return make_mutable_state_copy(inputs);
}

std::optional<state_container> hash_join_probe_task::next(state_container_view inputs,
                                                          state_container_view accumulator,
                                                          context_reference,
                                                          query_stream const& stream_handle,
                                                          rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  utility::nvtx_scoped_range range{"qep::hash_join_probe_task::next"};
  auto const logical_probe = logical_table_view::try_from(inputs);
  GQE_EXPECTS(logical_probe.has_value(),
              "hash_join_probe_task::next: input must be a logical relation");
  GQE_EXPECTS(accumulator.size() == 1,
              "hash_join_probe_task::next: expected exactly one build state");
  auto const& build = get_task_private_state<build_state>(accumulator, 0);
  if (!build.has_build_relation()) {
    GQE_EXPECTS(_join_type == join_type_type::inner,
                "hash_join_probe_task::next: a left join requires a schema-bearing build input");
    utility::evidence_op_inventory(0, "empty_build");
    if (_output_data_types.empty()) {
      // Opt-in evidence: a count-only probe against an empty build is a host-derived zero.
      gqe::utility::evidence_mark("host_count", "hash_join_empty_build");
    }
    return _output_data_types.empty() ? make_row_count_container(0)
                                      : make_empty_state_container(_output_data_types);
  }

  auto const probe_column_layout = detail::join_materialized_column_layout{
    logical_probe->num_columns(), _probe_key_indices, std::span<cudf::size_type const>{}};
  auto const build_columns = build.build_relation_view();
  detail::validate_join_projection_types(
    _projection_indices, _output_data_types, build_columns, build.column_layout(), *logical_probe);
  auto const has_probe_projection = std::ranges::any_of(_projection_indices, [&](auto index) {
    return index >= build.column_layout().logical_column_count();
  });
  // Opt-in evidence: the probe compaction and gather sites, an uncached `hash_build`, the
  // `hash_probe`, then the row-position composition and the output compositions.
  std::size_t evidence_sites_after_probe = 0;
  if (utility::evidence_enabled()) {
    bool const restores_rows = has_probe_projection && logical_probe->valid_mask().has_value();
    auto const evidence_output_sites =
      _projection_indices.empty()
        ? std::size_t{0}
        : detail::evidence_join_output_op_count(
            _projection_indices, build.column_layout(), *logical_probe);
    evidence_sites_after_probe =
      _projection_indices.empty() ? 0 : (restores_rows ? 1 : 0) + evidence_output_sites;
    utility::evidence_op_inventory(
      evidence_materialization_op_count(*logical_probe,
                                        probe_column_layout.logical_indices(),
                                        /*compacted=*/true,
                                        has_probe_projection) +
      (build.cached_join() == nullptr ? 1 : 0) + 1 +
      (_projection_indices.empty() ? 0 : (restores_rows ? 1 : 0) + evidence_output_sites));
  }
  column_materialization materialized_probe = materialize_compacted_columns(
    *logical_probe, probe_column_layout.logical_indices(), has_probe_projection, stream_handle, mr);
  auto const probe_columns = materialized_probe.table_view();
  auto const probe_keys    = probe_columns.select(probe_column_layout.remap(_probe_key_indices));
  GQE_EXPECTS(build.build_keys().num_columns() == probe_keys.num_columns(),
              "hash_join_probe_task::next: build/probe key counts differ");
  GQE_EXPECTS(cudf::have_same_types(build.build_keys(), probe_keys),
              "hash_join_probe_task::next: build/probe key types differ");

  std::unique_ptr<cudf::hash_join> local_join;
  auto const* join = build.cached_join();
  if (join == nullptr) {
    // cuDF returns before its memsets and build kernel for an empty build table.
    utility::evidence_op_range evidence_build;
    if (utility::evidence_op_plan_active()) {
      evidence_build.open("hash_build", build.build_key_rows() == 0);
    }
    local_join =
      std::make_unique<cudf::hash_join>(build.build_keys(), build.null_equality(), stream, mr);
    evidence_build.close();
    join = local_join.get();
  }

  // An empty projection is count-only, so avoid materializing match position lists.
  if (_projection_indices.empty()) {
    // cuDF launches no probe kernel for an empty probe side, and `join_size` returns 0 (INNER) or
    // the probe row count (LEFT) at once for an empty build (size_impl.cuh:31/33).
    bool const build_empty = build.build_key_rows() == 0;
    utility::evidence_op_range evidence_probe;
    if (utility::evidence_op_plan_active()) {
      evidence_probe.open("hash_probe", probe_keys.num_rows() == 0 || build_empty);
    }
    auto const match_count = probe_hash_join_size(*join, probe_keys, _join_type, stream_handle);
    evidence_probe.close();
    // Opt-in evidence: a count without a probe kernel is host-derived. Against an empty build it
    // is 0 (INNER) or the probe row count (LEFT, taken from metadata); against an empty probe it
    // is 0.
    if (build_empty && _join_type == join_type_type::left) {
      gqe::utility::evidence_mark("host_count",
                                  "hash_join_left_empty_build_probe_rows",
                                  gqe::utility::evidence_number(match_count));
    } else if (build_empty) {
      gqe::utility::evidence_mark("host_count", "hash_join_empty_build");
    } else if (probe_keys.num_rows() == 0) {
      gqe::utility::evidence_mark("host_count", "hash_join_empty_probe");
    }
    GQE_EXPECTS(
      match_count <= static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
      "hash_join_probe_task::next: count-only result exceeds cudf::size_type",
      std::overflow_error);
    order_deallocation_after_stream_use(build.build_column_states(), stream_handle);
    order_deallocation_after_stream_use(materialized_probe.states(), stream_handle);
    order_deallocation_after_stream_use(inputs, stream_handle);
    return make_row_count_container(static_cast<cudf::size_type>(match_count));
  }

  // cuDF launches no probe kernel for an empty probe side, nor for an inner join against an empty
  // build (a trivial join). A LEFT join against an empty build fills the trivial left indices with
  // kernels (retrieve_impl.cuh:57, join_utils.cu:60), so it keeps its range.
  bool const skips_probe = probe_keys.num_rows() == 0 ||
                           (_join_type == join_type_type::inner && build.build_key_rows() == 0);
  auto const build_policy = _join_type == join_type_type::left
                              ? cudf::out_of_bounds_policy::NULLIFY
                              : cudf::out_of_bounds_policy::DONT_CHECK;
  utility::evidence_op_range evidence_probe;
  if (utility::evidence_op_plan_active()) { evidence_probe.open("hash_probe", skips_probe); }
  // Count first (cuDF counts before every retrieval anyway), so the bound is checked before the
  // match positions are allocated.
  auto const match_count = probe_hash_join_size(*join, probe_keys, _join_type, stream_handle);
  if (_residual_filter == nullptr) {
    GQE_EXPECTS(match_count <= size_type_max,
                "hash_join_probe_task::next: join result exceeds cudf::size_type",
                std::overflow_error);
  } else if (match_count > _max_pairs) {
    // F41: slice the probe rows and apply the residual per slice. Their sites stay inert; all of
    // their device work lies in this `hash_probe` site.
    std::size_t slice_count = 0;
    state_container output;
    {
      utility::evidence_op_plan_suspension const evidence_suspension;
      output = probe_slices(*join,
                            probe_keys,
                            match_count,
                            _join_type,
                            _max_pairs,
                            *_residual_filter,
                            _projection_indices,
                            build,
                            *logical_probe,
                            materialized_probe.row_positions(),
                            build_policy,
                            slice_count,
                            stream_handle,
                            mr);
    }
    gqe::utility::evidence_mark("join_probe_slices",
                                gqe::utility::evidence_current_task_label(),
                                gqe::utility::evidence_number(slice_count));
    evidence_probe.close();
    // Opt-in evidence: the row-position and output compositions ran per slice in `hash_probe`.
    if (utility::evidence_op_plan_active()) {
      for (std::size_t i = 0; i < evidence_sites_after_probe; ++i) {
        utility::evidence_op_outcome("gather", "join_probe_sliced");
      }
    }
    order_deallocation_after_stream_use(build.build_column_states(), stream_handle);
    order_deallocation_after_stream_use(materialized_probe.states(), stream_handle);
    order_deallocation_after_stream_use(inputs, stream_handle);
    output.push_back(make_join_residual_applied_marker());
    return output;
  }
  auto [probe_matches, build_matches] =
    probe_hash_join(*join, probe_keys, _join_type, match_count, stream_handle, mr);
  // Opt-in evidence: without matches cuDF skips the retrieve kernel after the count and the sizes
  // scan. The mark lies inside the open probe range.
  if (!skips_probe && probe_matches != nullptr && probe_matches->size() == 0) {
    gqe::utility::evidence_mark("host_count", "hash_join_probe_zero_matches");
  }
  evidence_probe.close();
  GQE_EXPECTS(probe_matches != nullptr && build_matches != nullptr,
              "hash_join_probe_task::next: cuDF returned null match vectors");
  GQE_EXPECTS(probe_matches->size() == build_matches->size(),
              "hash_join_probe_task::next: match-vector sizes differ");

  auto build_positions = make_position_list(
    std::make_unique<cudf::column>(std::move(*build_matches), rmm::device_buffer{}, 0),
    stream_handle);
  auto probe_positions = make_position_list(
    std::make_unique<cudf::column>(std::move(*probe_matches), rmm::device_buffer{}, 0),
    stream_handle);

  // cuDF match positions address compacted keys. Restore the original logical row coordinates
  // before composing them with existing payload indirection.
  if (auto const& rows = materialized_probe.row_positions(); rows != nullptr) {
    probe_positions = compose_position_lists(rows, probe_positions, stream_handle, mr);
  }
  auto output = detail::make_join_indirect_output(_projection_indices,
                                                  build.build_column_states(),
                                                  build.column_layout(),
                                                  *logical_probe,
                                                  build_positions,
                                                  probe_positions,
                                                  build_policy,
                                                  stream_handle,
                                                  mr);
  order_deallocation_after_stream_use(build.build_column_states(), stream_handle);
  order_deallocation_after_stream_use(materialized_probe.states(), stream_handle);
  order_deallocation_after_stream_use(inputs, stream_handle);
  return output;
}

}  // namespace qep
}  // namespace gqe
