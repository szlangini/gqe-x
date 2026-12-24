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
#include <gqe/qep/operator/key_partitioned_read.hpp>

#include "../../executor/masked_ast.hpp"

#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/query_context.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/copying.hpp>
#include <cudf/hashing.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

/** @brief The 12 bytes per input row of the groupby's hash set and mapping indices (§2.3). */
constexpr std::uint64_t hash_set_row_bytes = 12;
/** @brief The 4 B row hash and 1 B selection mask per input row of one live split (R4). */
constexpr std::uint64_t split_scratch_row_bytes = 5;

/** @brief The emitted chunk of one split, claimed once by `next`. */
struct key_partitioned_read_state final : task_private_state {
  explicit key_partitioned_read_state(state_container chunk) : chunk(std::move(chunk)) {}

  state_container chunk;
  std::atomic<bool> emitted{false};
};

/** @brief B: the test override, else the query pool / 8 (at least one byte). */
[[nodiscard]] std::uint64_t budget_bytes(context_reference ctx_ref)
{
  if (auto const* value = std::getenv("GQE_TEST_KEY_PARTITION_BUDGET_BYTES");
      value != nullptr && value[0] != '\0') {
    std::uint64_t parsed = 0;
    auto const end       = value + std::strlen(value);
    auto const result    = std::from_chars(value, end, parsed);
    GQE_EXPECTS(result.ec == std::errc{} && result.ptr == end && parsed > 0,
                "key_partitioned_read_task: GQE_TEST_KEY_PARTITION_BUDGET_BYTES must be a "
                "positive integer",
                std::invalid_argument);
    return parsed;
  }
  std::optional<std::size_t> pool;
  if (ctx_ref._task_manager_context != nullptr) {
    pool = ctx_ref._task_manager_context->query_memory_pool_bytes();
  }
  if (!pool.has_value() && ctx_ref._query_context != nullptr) {
    pool = ctx_ref._query_context->parameters.max_query_memory;
  }
  auto const bytes = pool.value_or(gqe::detail::default_device_memory_pool_size());
  return std::max<std::uint64_t>(1, static_cast<std::uint64_t>(bytes) / 8);
}

/** @brief m = min(num_workers, split count), at least 1. */
[[nodiscard]] cudf::size_type live_chains(context_reference ctx_ref, cudf::size_type split_count)
{
  std::size_t workers = 1;
  if (ctx_ref._query_context != nullptr) {
    workers = std::max<std::size_t>(1, ctx_ref._query_context->parameters.num_workers);
  }
  return static_cast<cudf::size_type>(
    std::min<std::size_t>(workers, static_cast<std::size_t>(std::max(split_count, 1))));
}

/** @brief A zero-row plain chunk of `table`'s columns, borrowing the input states. */
[[nodiscard]] state_container empty_plain_chunk(state_container_view inputs,
                                                cudf::table_view table,
                                                query_stream const& stream_handle)
{
  auto const empty = cudf::slice(table, {0, 0}, stream_handle.ref()).front();
  state_container output;
  output.reserve(static_cast<std::size_t>(empty.num_columns()));
  for (cudf::size_type i = 0; i < empty.num_columns(); ++i) {
    output.push_back(make_anchored_state(inputs[static_cast<std::size_t>(i)],
                                         state_kind::cudf_column_view{empty.column(i)}));
  }
  return output;
}

/** @brief A zero-row masked chunk of the masked input, borrowing the input states. */
[[nodiscard]] state_container empty_masked_chunk(state_container_view inputs,
                                                 masked_table_view const& masked,
                                                 query_stream const& stream_handle)
{
  auto const stream     = stream_handle.ref();
  auto const empty_mask = cudf::slice(masked.mask, {0, 0}, stream).front();
  auto const empty      = cudf::slice(masked.columns, {0, 0}, stream).front();
  state_container_builder builder;
  builder.add_state(
    make_anchored_state(inputs.front(), state_kind::valid_mask_view{empty_mask}));
  for (cudf::size_type i = 0; i < empty.num_columns(); ++i) {
    builder.add_state(make_anchored_state(inputs[static_cast<std::size_t>(i) + 1],
                                          state_kind::cudf_column_view{empty.column(i)}));
  }
  return builder.build();
}

/**
 * @brief The rows of `table` whose key hash lands in partition `index` of `partitions`.
 *
 * Scratch: the UINT32 row hash and the BOOL8 mask (5 bytes per input row).
 */
[[nodiscard]] std::unique_ptr<cudf::table> select_partition(
  cudf::table_view table,
  std::vector<cudf::size_type> const& key_columns,
  cudf::size_type partitions,
  cudf::size_type index,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr)
{
  auto const stream = stream_handle.ref();
  std::vector<cudf::column_view> keys;
  keys.reserve(key_columns.size());
  for (auto const column : key_columns) {
    keys.push_back(table.column(column));
  }
  auto hashes = cudf::hashing::murmurhash3_x86_32(
    cudf::table_view{keys}, key_partitioned_read_task::hash_seed, stream, mr);
  // partition = (h * P) >> 32: the high bits of the 32-bit hash (R5); h * P < 2^36.
  cudf::numeric_scalar<std::uint64_t> count(
    static_cast<std::uint64_t>(partitions), true, stream);
  cudf::numeric_scalar<std::uint64_t> shift(std::uint64_t{1} << 32, true, stream);
  cudf::numeric_scalar<std::uint64_t> wanted(static_cast<std::uint64_t>(index), true, stream);
  cudf::ast::tree tree;
  auto const& hash      = tree.push(cudf::ast::column_reference(0));
  auto const& wide_hash =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::CAST_TO_UINT64, hash));
  auto const& count_lit = tree.push(cudf::ast::literal(count));
  auto const& scaled =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::MUL, wide_hash, count_lit));
  auto const& shift_lit = tree.push(cudf::ast::literal(shift));
  auto const& bucket =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::DIV, scaled, shift_lit));
  auto const& wanted_lit = tree.push(cudf::ast::literal(wanted));
  auto const& selected =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::EQUAL, bucket, wanted_lit));
  auto const mask =
    gqe::detail::compute_ast_column(cudf::table_view{{hashes->view()}}, selected, stream, mr);
  hashes.reset();
  return cudf::apply_retention_mask(table, mask->view(), stream, mr);
}

}  // namespace

key_partition_decision::outcome decide_key_partitions(cudf::size_type rows,
                                                      std::uint64_t budget_bytes,
                                                      cudf::size_type live_chains,
                                                      key_partition_spec const& spec,
                                                      cudf::size_type split_count)
{
  GQE_EXPECTS(budget_bytes > 0 && live_chains > 0 && split_count > 0,
              "decide_key_partitions: the budget, live chains and split count must be positive",
              std::invalid_argument);
  auto const r          = static_cast<std::uint64_t>(std::max(rows, cudf::size_type{0}));
  auto const m          = static_cast<std::uint64_t>(live_chains);
  auto const row_bytes  = static_cast<std::uint64_t>(spec.projected_row_bytes) +
                         static_cast<std::uint64_t>(spec.sparse_row_bytes) + hash_set_row_bytes;
  auto const estimate   = r * row_bytes + split_scratch_row_bytes * r * m;
  auto const demand     = estimate * m;
  key_partition_decision::outcome result{rows, budget_bytes, live_chains, estimate, 1, false};
  if (demand <= budget_bytes || rows < 2) { return result; }
  auto const needed = (demand + budget_bytes - 1) / budget_bytes;
  auto const cap    = static_cast<std::uint64_t>(split_count);
  result.bound_exceeded = needed > cap;
  result.partitions     = static_cast<cudf::size_type>(
    std::min(std::min(cap, std::max<std::uint64_t>(2, needed)), r));
  if (result.partitions < 2) { result.partitions = 1; }
  return result;
}

key_partition_decision::outcome key_partition_decision::decide(
  cudf::size_type rows,
  bool partitionable,
  std::function<std::uint64_t()> const& budget_bytes,
  cudf::size_type live_chains,
  key_partition_spec const& spec,
  cudf::size_type split_count)
{
  std::call_once(_once, [&] {
    _partitionable = partitionable;
    _split_count   = split_count;
    _outcome       = decide_key_partitions(rows, budget_bytes(), live_chains, spec, split_count);
    if (!partitionable) {
      _outcome.partitions     = 1;
      _outcome.bound_exceeded = false;
    }
  });
  GQE_EXPECTS(_outcome.rows == rows && _partitionable == partitionable &&
                _outcome.live_chains == live_chains && _split_count == split_count,
              std::format("key_partitioned_read_task: a split saw {} rows (partitionable {}, {} "
                          "live chains, {} splits), the decision {} ({}, {}, {})",
                          rows,
                          partitionable,
                          live_chains,
                          split_count,
                          _outcome.rows,
                          _partitionable,
                          _outcome.live_chains,
                          _split_count),
              std::logic_error);
  return _outcome;
}

key_partitioned_read_task::key_partitioned_read_task(key_partition_spec spec)
  : _spec(std::move(spec)), _decision(std::make_shared<key_partition_decision>())
{
  GQE_EXPECTS(!_spec.key_columns.empty(),
              "key_partitioned_read_task: at least one key column is required",
              std::invalid_argument);
}

key_partitioned_read_task::key_partitioned_read_task(
  key_partition_spec spec,
  std::shared_ptr<key_partition_decision> decision,
  cudf::size_type split_index,
  cudf::size_type split_total)
  : _spec(std::move(spec)),
    _decision(std::move(decision)),
    _split_index(split_index),
    _split_total(split_total),
    _is_split(true)
{
  GQE_EXPECTS(!_spec.key_columns.empty(),
              "key_partitioned_read_task: at least one key column is required",
              std::invalid_argument);
  GQE_EXPECTS(_decision != nullptr,
              "key_partitioned_read_task: a split needs the shared decision",
              std::invalid_argument);
  GQE_EXPECTS(split_total >= 1 && split_total <= split_count && split_index >= 0 &&
                split_index < split_total,
              "key_partitioned_read_task: split index or count out of range",
              std::invalid_argument);
}

std::unique_ptr<iterate_task> key_partitioned_read_task::split(cudf::size_type split_idx,
                                                               cudf::size_type total_splits) const
{
  return std::make_unique<key_partitioned_read_task>(_spec, _decision, split_idx, total_splits);
}

std::unique_ptr<task> key_partitioned_read_task::clone() const
{
  if (_is_split) {
    return std::make_unique<key_partitioned_read_task>(
      _spec, _decision, _split_index, _split_total);
  }
  return std::make_unique<key_partitioned_read_task>(_spec);
}

state_container key_partitioned_read_task::initialize(state_container_view inputs,
                                                      context_reference ctx_ref,
                                                      query_stream const& stream_handle,
                                                      rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"key_partitioned_read_task::initialize"};
  // The input shape, as `intermediate_state_read_task` recognizes it.
  cudf::size_type rows = 0;
  std::optional<cudf::size_type> count;
  std::optional<indirect_table_view> indirect;
  std::optional<masked_table_view> masked;
  std::optional<cudf::table_view> plain;
  if ((count = try_row_count(inputs))) {
    rows = *count;
  } else if ((indirect = indirect_table_view::try_from(inputs))) {
    rows = indirect->row_count;
  } else if ((masked = masked_table_view::try_from(inputs))) {
    rows = masked->row_count;
  } else {
    plain = to_table_view(inputs);
    GQE_EXPECTS(
      plain.has_value() && static_cast<std::size_t>(plain->num_columns()) == inputs.size(),
      "key_partitioned_read_task::initialize: input is not a plain table");
    rows = plain->num_rows();
  }

  auto const total     = _is_split ? _split_total : cudf::size_type{1};
  auto const index     = _is_split ? _split_index : cudf::size_type{0};
  auto const outcome   = _decision->decide(rows,
                                         plain.has_value(),
                                         [&] { return budget_bytes(ctx_ref); },
                                         live_chains(ctx_ref, total),
                                         _spec,
                                         total);
  bool const partition = outcome.partitions > 1;
  if (index == 0) {
    // R7: the run-time decision of every gated reader.
    GQE_LOG_INFO(
      "E1 key-partitioned read: rows={} estimate_bytes={} budget_bytes={} live_chains={} "
      "partitions={} of {} splits{}",
      outcome.rows,
      outcome.estimate_bytes,
      outcome.budget_bytes,
      outcome.live_chains,
      outcome.partitions,
      total,
      plain.has_value() ? "" : " (input is not a plain table: unpartitioned)");
    utility::evidence_mark("key_partition_decision",
                           partition ? "partitioned" : "unpartitioned",
                           std::to_string(outcome.partitions));
    if (outcome.bound_exceeded) {
      // R3: the stage needs more than `split_count` chunks to stay within the budget.
      GQE_LOG_WARN(
        "E1 key-partitioned read: {} rows need more than {} chunks to stay within {} bytes per "
        "chunk ({} live chains); each chunk holds about {} bytes",
        outcome.rows,
        total,
        outcome.budget_bytes,
        outcome.live_chains,
        outcome.estimate_bytes / static_cast<std::uint64_t>(outcome.partitions));
      utility::evidence_mark("key_partition_bound_exceeded", std::to_string(outcome.partitions));
    }
  }

  state_container chunk;
  if (!partition) {
    utility::evidence_op_inventory(0, index == 0 ? "replay" : "empty_split");
    if (index == 0) {
      chunk = make_mutable_state_copy(inputs);
    } else if (count.has_value()) {
      chunk = make_row_count_container(0);
    } else if (indirect.has_value()) {
      chunk = slice_indirect_table(*indirect, 0, 0, stream_handle, mr);
    } else if (masked.has_value()) {
      chunk = empty_masked_chunk(inputs, *masked, stream_handle);
    } else {
      chunk = empty_plain_chunk(inputs, *plain, stream_handle);
    }
  } else if (index >= outcome.partitions) {
    utility::evidence_op_inventory(0, "empty_split");
    chunk = empty_plain_chunk(inputs, *plain, stream_handle);
  } else {
    // Opt-in evidence: the row hash, the partition mask and the selection.
    utility::evidence_op_inventory(3);
    auto selected = select_partition(*plain, _spec.key_columns, outcome.partitions, index,
                                     stream_handle, mr);
    chunk = state_container_builder().add_state(std::move(*selected), stream_handle).build();
  }
  auto iterator = std::make_unique<key_partitioned_read_state>(std::move(chunk));
  return state_container_builder().add_state(state_kind::task_private{std::move(iterator)}).build();
}

std::optional<state_container> key_partitioned_read_task::next(state_container_view iterator,
                                                               context_reference,
                                                               query_stream const&,
                                                               rmm::device_async_resource_ref) const
{
  utility::evidence_op_inventory(0, "replay");
  auto& state = get_task_private_state<key_partitioned_read_state>(iterator, 0);
  if (state.emitted.exchange(true, std::memory_order_acq_rel)) { return std::nullopt; }
  return make_mutable_state_copy(state.chunk);
}

}  // namespace qep
}  // namespace gqe
