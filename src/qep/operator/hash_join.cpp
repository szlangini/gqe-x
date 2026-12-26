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
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>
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
#include <string>
#include <ranges>
#include <stdexcept>
#include <array>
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
                query_stream const& stream_handle,
                rmm::device_async_resource_ref mr)
{
  auto const stream = stream_handle.ref();
  switch (join_type) {
    case join_type_type::inner: return join.inner_join(probe_keys, std::nullopt, stream, mr);
    case join_type_type::left: return join.left_join(probe_keys, std::nullopt, stream, mr);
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

/** @brief The compacted probe rows [begin, end) of `probe_keys`, sliced on `stream_handle`. */
[[nodiscard]] cudf::table_view probe_key_rows(cudf::table_view probe_keys,
                                              std::size_t begin,
                                              std::size_t end,
                                              query_stream const& stream_handle)
{
  std::array<cudf::size_type, 2> const bounds{static_cast<cudf::size_type>(begin),
                                              static_cast<cudf::size_type>(end)};
  return cudf::slice(probe_keys, bounds, stream_handle.ref()).front();
}

/**
 * @brief Plan the slices of a probe batch with `match_count` candidate pairs (F41).
 *
 * The first split is into `ceil(match_count / max_pairs)` equal contiguous row ranges (at least
 * one, at most one per row); each range is counted with `inner_join_size` (its key slice included),
 * and a range with more than `max_pairs` pairs is halved, first half first, so the slices keep
 * probe-row order and partition the rows. The caller runs it inside its `hash_probe` site.
 *
 * @return The slices, or nothing if one probe row has more than `max_pairs` pairs.
 */
[[nodiscard]] std::optional<std::vector<join_probe_slices_state::slice>> plan_probe_slices(
  cudf::hash_join const& join,
  cudf::table_view probe_keys,
  std::size_t match_count,
  std::size_t max_pairs,
  query_stream const& stream_handle)
{
  auto const rows = static_cast<std::size_t>(probe_keys.num_rows());
  GQE_EXPECTS(max_pairs >= 1 && rows > 0,
              "hash_join_probe_task::next: a sliced probe needs probe rows and a bound");
  auto const initial =
    std::clamp<std::size_t>((match_count + max_pairs - 1) / max_pairs, 1, rows);
  // Pending row ranges, the next one at the back.
  std::vector<std::pair<std::size_t, std::size_t>> pending;
  pending.reserve(initial);
  for (std::size_t i = initial; i > 0; --i) {
    pending.emplace_back(rows * (i - 1) / initial, rows * i / initial);
  }
  std::vector<join_probe_slices_state::slice> slices;
  slices.reserve(initial);
  while (!pending.empty()) {
    auto const [begin, end] = pending.back();
    pending.pop_back();
    if (begin == end) { continue; }
    auto const pairs =
      join.inner_join_size(probe_key_rows(probe_keys, begin, end, stream_handle), stream_handle.ref());
    if (pairs > max_pairs) {
      if (end - begin == 1) { return std::nullopt; }
      auto const middle = begin + (end - begin) / 2;
      pending.emplace_back(middle, end);
      pending.emplace_back(begin, middle);
      continue;
    }
    slices.push_back({begin, end, pairs});
  }
  return slices;
}

}  // namespace

hash_join_build_task::hash_join_build_task(cudf::size_type build_logical_column_count,
                                           std::vector<cudf::size_type> build_key_indices,
                                           std::vector<cudf::size_type> projected_payload_indices,
                                           cudf::null_equality null_equality,
                                           bool is_hash_map_cache_enabled,
                                           std::optional<std::size_t> hash_table_once_max_bytes)
  : _build_key_indices{std::move(build_key_indices)},
    _column_layout{build_logical_column_count, _build_key_indices, projected_payload_indices},
    _null_equality{null_equality},
    _is_hash_map_cache_enabled{is_hash_map_cache_enabled},
    _hash_table_once_max_bytes{hash_table_once_max_bytes}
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

  // CP8: the plan's cache request, or one table per join when its estimate fits the bound (the
  // row count is host metadata of the retained chunks, known before any site opens).
  bool const cache_hash_table =
    _is_hash_map_cache_enabled ||
    (_hash_table_once_max_bytes.has_value() &&
     hash_table_once_applies(detail::materialized_chunks_row_count(state.chunks),
                             *_hash_table_once_max_bytes));

  // Opt-in evidence: the concatenation sites, then the cached `hash_build` site.
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(state.chunks.empty()
                                     ? 0
                                     : detail::evidence_materialized_chunks_op_count(state.chunks) +
                                         (cache_hash_table ? 1 : 0) +
                                         (runtime_join_filter_binding() != nullptr ? 1 : 0),
                                   "empty_input");
  }
  bool const has_chunks = !state.chunks.empty();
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
                                                 cache_hash_table,
                                                 stream_handle,
                                                 mr);
  // CP3 runtime join filter: the bounds of the complete build's key, after the existing sites.
  if (auto const& filter = runtime_join_filter_binding(); filter != nullptr && has_chunks) {
    std::optional<cudf::column_view> keys;
    if (finalized->has_build_relation()) {
      keys = finalized->build_keys().column(filter->build_key_position());
    }
    filter->publish(keys, stream_handle.ref(), mr);
  }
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
  std::size_t max_pairs,
  std::size_t slice_above)
  : _probe_key_indices{std::move(probe_key_indices)},
    _join_type{join_type},
    _projection_indices{std::move(projection_indices)},
    _output_data_types{std::move(output_data_types)},
    _residual_filter{std::move(residual_filter)},
    _max_pairs{max_pairs},
    _slice_above{slice_above}
{
  GQE_EXPECTS(_max_pairs >= 1 && _max_pairs <= size_type_max,
              "hash_join_probe_task: max_pairs must be in [1, 2^31 - 1]",
              std::invalid_argument);
  GQE_EXPECTS(_slice_above >= 1 && _slice_above <= size_type_max,
              "hash_join_probe_task: slice_above must be in [1, 2^31 - 1]",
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
                                                _max_pairs,
                                                _slice_above);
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
  auto [probe_matches, build_matches] =
    probe_hash_join(*join, probe_keys, _join_type, stream_handle, mr);
  // Opt-in evidence: without matches cuDF skips the retrieve kernel after the count and the sizes
  // scan. The mark lies inside the open probe range.
  if (!skips_probe && probe_matches != nullptr && probe_matches->size() == 0) {
    gqe::utility::evidence_mark("host_count", "hash_join_probe_zero_matches");
  }
  // F41 (Prod-DS query_87): a batch of a join with a residual whose candidate count C (the size of
  // the retrieval above, so nothing is counted for the decision) exceeds `_slice_above` (default
  // 2^31 - 1, where the positions cannot become columns) is sliced if it can be: then the slices
  // are planned in this `hash_probe` site, the retrieval is released, and the filter task probes
  // and filters one slice at a time. Every other batch continues unsliced below, as before F41.
  // A batch can be sliced when the build is nonempty (a LEFT join's retrieval over an empty build is
  // already its result), both sides have candidate columns, the probe's are direct (a slice's
  // probe positions address the batch's rows), and a LEFT probe has no relation mask (the LEFT
  // completion covers every row of the probe relation; the lowering gathers a masked LEFT probe
  // input first).
  auto const sliceable_probe = [&] {
    if (build.build_key_rows() == 0 || probe_keys.num_rows() == 0 || !has_probe_projection) {
      return false;
    }
    if (_join_type == join_type_type::left && materialized_probe.row_positions() != nullptr) {
      return false;
    }
    bool has_build_projection = false;
    for (auto const index : _projection_indices) {
      auto const source = detail::resolve_join_projection(
        index, build.column_layout().logical_column_count(), logical_probe->num_columns());
      if (source.is_build) {
        has_build_projection = true;
      } else if (try_get_indirect_column(
                   logical_probe->column_state(source.logical_column_index)) != nullptr) {
        return false;
      }
    }
    return has_build_projection;
  };
  if (_residual_filter != nullptr && probe_matches != nullptr && build_matches != nullptr &&
      probe_matches->size() > _slice_above && sliceable_probe()) {
    auto const match_count     = probe_matches->size();
    bool const above_size_type = match_count > size_type_max;
    // Above 2^31 - 1 the retrieval is unusable: release it before planning.
    if (above_size_type) {
      probe_matches.reset();
      build_matches.reset();
    }
    auto slices = plan_probe_slices(*join, probe_keys, match_count, _max_pairs, stream_handle);
    // A probe row with more than `_max_pairs` pairs: unsliceable, unsliced below 2^31 - 1.
    GQE_EXPECTS(slices.has_value() || !above_size_type,
                "hash_join_probe_task::next: a probe batch has " + std::to_string(match_count) +
                  " candidate pairs, more than cudf::size_type holds, and one probe row matches "
                  "more than join_probe_max_pairs build rows",
                std::overflow_error);
    if (slices.has_value()) {
      probe_matches.reset();
      build_matches.reset();
      gqe::utility::evidence_mark("join_probe_slices",
                                  gqe::utility::evidence_current_task_label(),
                                  gqe::utility::evidence_number(slices->size()),
                                  gqe::utility::evidence_number(match_count));
      evidence_probe.close();
      auto sliced    = std::make_unique<join_probe_slices_state>();
      sliced->slices = std::move(*slices);
      // Opt-in evidence: the row-position and output compositions run per slice in the filter.
      if (utility::evidence_op_plan_active()) {
        for (std::size_t i = 0; i < evidence_sites_after_probe; ++i) {
          utility::evidence_op_outcome("gather", "join_probe_sliced");
        }
      }

      // Zero-row candidates fix the slices' sources: one per side, over the direct columns.
      auto const empty_positions = [&] {
        return make_position_list(cudf::make_empty_column(cudf::type_to_id<cudf::size_type>()),
                                  stream_handle);
      };
      auto template_candidates = detail::make_join_indirect_output(_projection_indices,
                                                                   build.build_column_states(),
                                                                   build.column_layout(),
                                                                   *logical_probe,
                                                                   empty_positions(),
                                                                   empty_positions(),
                                                                   build_policy,
                                                                   stream_handle,
                                                                   mr);
      // Each template column's side: its source is the build or the probe gather source.
      auto const template_view = indirect_table_view::try_from(template_candidates);
      GQE_EXPECTS(template_view.has_value(),
                  "hash_join_probe_task::next: sliced candidates must be indirect");
      std::vector<bool> from_build;
      indirect_gather_source build_source;
      indirect_gather_source probe_source;
      for (std::size_t i = 0; i < template_view->columns.size(); ++i) {
        auto const& column =
          *std::get<state_kind::indirect_column>(*template_view->columns[i]).state();
        auto const source = detail::resolve_join_projection(
          _projection_indices[i], build.column_layout().logical_column_count(),
          logical_probe->num_columns());
        auto& side = source.is_build ? build_source : probe_source;
        if (!side) { side = column.gather_source(); }
        GQE_EXPECTS(side == column.gather_source(),
                    "hash_join_probe_task::next: sliced candidates need one source per side");
        from_build.push_back(source.is_build);
      }

      auto const& row_positions = materialized_probe.row_positions();
      sliced->slice_site_kinds  = {"hash_probe", "other:sequence", "gather"};
      if (row_positions != nullptr) { sliced->slice_site_kinds.push_back("gather"); }
      sliced->template_candidates = template_candidates;
      // The slices keep the build state (and its cached hash table), an uncached hash table, the
      // compacted probe columns and the probe input alive.
      std::shared_ptr<cudf::hash_join const> join_owner = std::move(local_join);
      auto const probe_owner =
        std::make_shared<column_materialization>(std::move(materialized_probe));
      sliced->probe_slice =
        [join_owner,
         join_ptr     = join,
         build_states = state_container(accumulator.begin(), accumulator.end()),
         probe_inputs = state_container(inputs.begin(), inputs.end()),
         probe_owner,
         key_columns   = probe_column_layout.remap(_probe_key_indices),
         template_view = *template_view,
         from_build,
         build_source,
         probe_source](join_probe_slices_state::slice const& slice,
                       query_stream const& slice_stream,
                       rmm::device_async_resource_ref slice_mr) -> state_container {
        std::unique_ptr<rmm::device_uvector<cudf::size_type>> probe_matches;
        std::unique_ptr<rmm::device_uvector<cudf::size_type>> build_matches;
        {
          // F41 r3 (Codex review-f41-r2): the key slice (for nullable keys cuDF counts the slice's
          // nulls on the device) belongs to the slice's `hash_probe` site.
          utility::evidence_op_range evidence_slice_probe;
          if (utility::evidence_op_plan_active()) { evidence_slice_probe.open("hash_probe"); }
          auto const keys = probe_owner->table_view().select(key_columns);
          auto const rows = probe_key_rows(keys, slice.begin, slice.end, slice_stream);
          std::tie(probe_matches, build_matches) =
            join_ptr->inner_join(rows, slice.pairs, slice_stream.ref(), slice_mr);
        }
        GQE_EXPECTS(probe_matches != nullptr && build_matches != nullptr &&
                      probe_matches->size() == build_matches->size() &&
                      probe_matches->size() == slice.pairs,
                    "hash_join_probe_task::next: a slice's match vectors differ from its count");
        auto build_positions = make_position_list(
          std::make_unique<cudf::column>(std::move(*build_matches), rmm::device_buffer{}, 0),
          slice_stream);
        auto probe_positions = make_position_list(
          std::make_unique<cudf::column>(std::move(*probe_matches), rmm::device_buffer{}, 0),
          slice_stream);
        // Slice positions address the slice's rows: shift them to the batch's compacted rows,
        // then to its logical rows.
        position_list_handle slice_rows;
        {
          utility::evidence_op_range evidence_sequence;
          if (utility::evidence_op_plan_active()) { evidence_sequence.open("other:sequence"); }
          cudf::numeric_scalar<cudf::size_type> const first_row{
            static_cast<cudf::size_type>(slice.begin), true, slice_stream.ref(), slice_mr};
          slice_rows = make_position_list(
            cudf::sequence(static_cast<cudf::size_type>(slice.end - slice.begin),
                           first_row,
                           slice_stream.ref(),
                           slice_mr),
            slice_stream);
        }
        probe_positions =
          compose_position_lists(slice_rows, probe_positions, slice_stream, slice_mr);
        if (auto const& compacted_rows = probe_owner->row_positions(); compacted_rows != nullptr) {
          probe_positions =
            compose_position_lists(compacted_rows, probe_positions, slice_stream, slice_mr);
        }
        auto const rebuilt = [](indirect_gather_source const& source,
                                position_list_handle positions) {
          return indirect_gather_source_state::make(
            source->relation_source(), std::move(positions), source->bounds_policy());
        };
        auto const slice_build_source = rebuilt(build_source, std::move(build_positions));
        auto const slice_probe_source = rebuilt(probe_source, std::move(probe_positions));
        state_container candidates;
        candidates.reserve(template_view.columns.size());
        for (std::size_t i = 0; i < template_view.columns.size(); ++i) {
          auto const& column =
            *std::get<state_kind::indirect_column>(*template_view.columns[i]).state();
          candidates.push_back(indirect_column_state::make(
            from_build[i] ? slice_build_source : slice_probe_source, column.source_column_index()));
        }
        return candidates;
      };
      state_container output;
      output.push_back(make_shared_state(state_kind::task_private{std::move(sliced)}));
      return output;
    }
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
