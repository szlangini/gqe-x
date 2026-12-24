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

/**
 * @file
 * @brief CP4 top-k threshold feedback for a one-shot in-memory read below a Top-K.
 *
 * See `gqe/storage/scan_topk.hpp` for the rule and `scan_late_materialization.hpp` for the read.
 */

#include "scan_late_materialization.hpp"

#include "scan_reader.hpp"

#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/optimizer/logical_optimization.hpp>
#include <gqe/optimizer/optimization_configuration.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/scan_planning.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf/column/column.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <array>
#include <cstring>
#include <optional>
#include <type_traits>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gqe::storage::detail {

namespace {

/**
 * @brief Rewrites column references of a standalone expression. An `optimization_rule` is the
 * class that may replace expression children; this one is never registered or applied.
 */
class column_reference_remapper final : public optimizer::optimization_rule {
 public:
  column_reference_remapper() : optimization_rule(nullptr) {}

  std::shared_ptr<logical::relation> apply(std::shared_ptr<logical::relation>,
                                           bool&) const override
  {
    throw std::logic_error("column_reference_remapper is not a plan rule");
  }

  [[nodiscard]] optimizer::logical_optimization_rule_type type() const noexcept override
  {
    return optimizer::logical_optimization_rule_type::constant_folding;
  }

  [[nodiscard]] std::unique_ptr<gqe::expression> remap(gqe::expression const& expression,
                                                       std::span<cudf::size_type const> map) const
  {
    bool mapped   = true;
    auto modifier = [&](gqe::expression* node,
                        [[maybe_unused]] std::vector<cudf::data_type> const& column_types)
      -> std::unique_ptr<gqe::expression> {
      if (node->type() != gqe::expression::expression_type::column_reference) { return nullptr; }
      auto const index = static_cast<gqe::column_reference_expression*>(node)->column_idx();
      if (index < 0 || static_cast<std::size_t>(index) >= map.size()) {
        mapped = false;
        return nullptr;
      }
      return std::make_unique<gqe::column_reference_expression>(map[index]);
    };
    auto copy = expression.clone();
    auto root = rewrite_expression(copy.get(), modifier, transform_direction::DOWN);
    if (root) { copy = std::move(root); }
    return mapped ? std::move(copy) : nullptr;
  }
};

/// Signed integer representations whose order is the key's order.
[[nodiscard]] bool is_topk_key_type(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return true;
    default: return false;
  }
}

/// The running `limit` best non-NULL keys and, once there are `limit`, the worst of them.
struct topk_threshold {
  std::unique_ptr<cudf::column> top;     ///< At most `limit` keys, best first once full.
  std::optional<std::int64_t> threshold;  ///< The `limit`-th best key, once known.
};

/// Merge one round's surviving keys into the running threshold, on the device.
void update_threshold(scan_reader& reader,
                      topk_threshold& state,
                      std::unique_ptr<cudf::column> keys,
                      cudf::size_type limit,
                      bool descending)
{
  auto const stream = reader.stream();
  auto const mr     = reader.mr();
  auto values       = std::move(keys);
  if (values->null_count() > 0) {
    utility::evidence_op_range evidence_drop;
    scan_reader::open_site(evidence_drop, "other:drop_nulls");
    auto kept = cudf::drop_nulls(cudf::table_view{{values->view()}}, {0}, stream, mr);
    values    = std::move(kept->release().front());
  }
  if (state.top != nullptr) {
    if (values->size() == 0) {
      values = std::move(state.top);
    } else {
      std::vector<cudf::column_view> const parts{state.top->view(), values->view()};
      utility::evidence_op_range evidence_concatenate;
      scan_reader::open_site(evidence_concatenate, "concatenate");
      values = cudf::concatenate(parts, stream, mr);
    }
  }
  if (values->size() < limit) {
    state.top = std::move(values);
    return;
  }
  auto const order = descending ? cudf::order::DESCENDING : cudf::order::ASCENDING;
  if (values->size() > limit) {
    utility::evidence_op_range evidence_topk;
    scan_reader::open_site(evidence_topk, "topk");
    values = cudf::top_k(values->view(), limit, order, stream, mr);
  }
  {
    utility::evidence_op_range evidence_sort;
    scan_reader::open_site(evidence_sort, "sort");
    auto sorted = cudf::sort(cudf::table_view{{values->view()}}, {order}, {}, stream, mr);
    values      = std::move(sorted->release().front());
  }
  // The last of the sorted `limit` keys is the threshold.
  auto const width = static_cast<std::size_t>(cudf::size_of(values->type()));
  std::array<std::byte, 8> bytes{};
  {
    utility::evidence_op_range evidence_copy;
    utility::evidence_op_inventory_extend(1);
    if (utility::evidence_op_plan_active()) {
      evidence_copy.open_copy(
        utility::evidence_copy_direction::d2h, width, utility::evidence_copy_part::values);
    }
    GQE_CUDA_TRY(cudaMemcpyAsync(bytes.data(),
                                 values->view().head<std::byte>() + (limit - 1) * width,
                                 width,
                                 cudaMemcpyDeviceToHost,
                                 stream.get()));
    stream.sync();
  }
  std::int64_t threshold = 0;
  switch (width) {
    case 1: {
      std::int8_t v;
      std::memcpy(&v, bytes.data(), 1);
      threshold = v;
      break;
    }
    case 2: {
      std::int16_t v;
      std::memcpy(&v, bytes.data(), 2);
      threshold = v;
      break;
    }
    case 4: {
      std::int32_t v;
      std::memcpy(&v, bytes.data(), 4);
      threshold = v;
      break;
    }
    default: std::memcpy(&threshold, bytes.data(), 8); break;
  }
  state.top       = std::move(values);
  state.threshold = threshold;
}

/// The surviving keys of one round's space: the key and filter columns only.
[[nodiscard]] std::unique_ptr<cudf::column> round_keys(scan_reader& reader,
                                                       read_space const& space,
                                                       scan_lm_plan const* lm_plan,
                                                       std::size_t key_position,
                                                       std::size_t num_positions)
{
  std::vector<std::size_t> positions{key_position};
  if (lm_plan != nullptr) {
    for (auto const& conjunct : lm_plan->conjuncts) {
      positions.insert(positions.end(), conjunct.positions.begin(), conjunct.positions.end());
    }
  }
  std::ranges::sort(positions);
  positions.erase(std::unique(positions.begin(), positions.end()), positions.end());

  scan_state state;
  state.space = &space;
  state.full.resize(num_positions);
  state.compact.resize(num_positions);
  auto built = reader.build(space, positions, {}, std::nullopt);
  for (std::size_t k = 0; k < positions.size(); ++k) {
    state.full[positions[k]] = std::move(built[k]);
  }
  if (lm_plan == nullptr) { return std::move(state.full[key_position]); }
  auto const ordered = reader.order_conjuncts(space, *lm_plan);
  // Exact survivors: the threshold is only sound over rows the Top-K can see.
  static_cast<void>(reader.filter(state, ordered, /*allow_fallback=*/false));
  std::array<std::size_t, 1> const key{key_position};
  reader.ensure_compact(state, key);
  return std::move(state.compact[key_position]);
}

/// The space of some units, in row order.
[[nodiscard]] read_space units_space(
  scan_reader const& reader,
  std::span<std::size_t const> unit_ids,
  std::vector<scan_planning::topk_unit> const& units,
  std::vector<std::vector<zone_map::partition>> const& unit_partitions)
{
  std::map<std::size_t, std::vector<zone_map::partition>> by_slot;
  for (auto const id : unit_ids) {
    auto& partitions = by_slot[static_cast<std::size_t>(units[id].slot)];
    auto const& own  = unit_partitions[static_cast<std::size_t>(units[id].index)];
    partitions.insert(partitions.end(), own.begin(), own.end());
  }
  std::vector<std::size_t> slots;
  std::vector<std::vector<zone_map::partition>> partitions;
  for (auto& [slot, list] : by_slot) {
    std::ranges::sort(list, {}, &zone_map::partition::start);
    slots.push_back(slot);
    partitions.push_back(std::move(list));
  }
  return reader.space_of(slots, std::move(partitions));
}

/**
 * @brief Whether `node` is a NULL literal; none for a literal of no known C++ type. As
 * `literal_null` in `src/executor/eval.cpp`.
 */
[[nodiscard]] std::optional<bool> literal_null(gqe::expression const& node)
{
  std::optional<bool> result;
  auto const probe = [&]<typename T>(std::type_identity<T>) {
    if (auto const* literal = dynamic_cast<gqe::literal_expression<T> const*>(&node)) {
      result = literal->is_null();
    }
  };
  probe(std::type_identity<std::int8_t>{});
  probe(std::type_identity<bool>{});
  probe(std::type_identity<std::int32_t>{});
  probe(std::type_identity<std::int64_t>{});
  probe(std::type_identity<float>{});
  probe(std::type_identity<double>{});
  probe(std::type_identity<numeric::decimal32>{});
  probe(std::type_identity<numeric::decimal64>{});
  probe(std::type_identity<numeric::decimal128>{});
  probe(std::type_identity<std::string>{});
  probe(std::type_identity<cudf::timestamp_D>{});
  return result;
}

/**
 * @brief Whether two expressions compute the same value in every row, exactly: every node is
 * `operator==`-equal, a literal also agrees on NULL-ness, and the children are exactly equal,
 * recursively. Unknown literal types are never equal. As `same_row_value` in
 * `src/executor/eval.cpp`.
 */
[[nodiscard]] bool same_row_value(gqe::expression const& a, gqe::expression const& b)
{
  if (&a == &b) { return true; }
  if (a.type() != b.type() || !(a == b)) { return false; }
  if (a.type() == gqe::expression::expression_type::literal) {
    auto const a_null = literal_null(a);
    auto const b_null = literal_null(b);
    return a_null.has_value() && b_null.has_value() && *a_null == *b_null;
  }
  auto const a_children = a.children();
  auto const b_children = b.children();
  if (a_children.size() != b_children.size()) { return false; }
  for (std::size_t i = 0; i < a_children.size(); ++i) {
    if (a_children[i] == nullptr || b_children[i] == nullptr ||
        !same_row_value(*a_children[i], *b_children[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::unique_ptr<gqe::expression> remap_column_references(gqe::expression const& expression,
                                                         std::span<cudf::size_type const> map)
{
  return column_reference_remapper{}.remap(expression, map);
}

std::optional<scan_topk_plan> make_scan_topk_plan(scan_topk_hint const& hint,
                                                  gqe::expression const* partial_filter,
                                                  scan_lm_plan const* lm_plan,
                                                  std::span<cudf::size_type const> column_indexes,
                                                  std::span<cudf::data_type const> data_types)
{
  if (hint.position >= column_indexes.size() || hint.limit <= 0 ||
      hint.limit > std::numeric_limits<cudf::size_type>::max() ||
      !is_topk_key_type(data_types[hint.position])) {
    return std::nullopt;
  }
  if (hint.filter == nullptr) {
    // Without a filter above, the read must not drop rows by a filter of its own either.
    if (partial_filter != nullptr) { return std::nullopt; }
  } else {
    // Rounds filter some partitions only: no conjunct may raise a row-dependent error that the
    // skipped partitions would raise in the plain read.
    if (partial_filter == nullptr || lm_plan == nullptr || !lm_plan->cannot_throw()) {
      return std::nullopt;
    }
    auto const remapped = remap_column_references(*hint.filter, column_indexes);
    if (remapped == nullptr || !same_row_value(*remapped, *partial_filter)) { return std::nullopt; }
  }
  return scan_topk_plan{.hint = hint, .key_column = column_indexes[hint.position]};
}

std::unique_ptr<cudf::table> read_topk_pruned(scan_lm_inputs const& inputs,
                                              scan_lm_plan const* lm_plan,
                                              scan_topk_plan const& topk,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  scan_reader reader{
    inputs.ctx_ref, inputs.column_indexes, inputs.data_types, inputs.pruning_results, stream, mr};
  auto const& all           = reader.all();
  auto const num_positions  = inputs.column_indexes.size();
  auto const key_position   = topk.hint.position;
  auto const key_width      = cudf::size_of(inputs.data_types[key_position]);
  bool const descending     = topk.hint.order == cudf::order::DESCENDING;
  bool const nulls_first    = topk.hint.nulls_rank_first();
  auto const limit          = static_cast<cudf::size_type>(topk.hint.limit);
  auto const key_column_idx = static_cast<std::size_t>(topk.key_column);

  // Units: the zone-map partitions the read selected, or a whole row group's selection if its
  // zone map has no key bounds or does not tile the selection.
  std::vector<scan_planning::topk_unit> units;
  std::vector<std::vector<zone_map::partition>> unit_partitions;
  std::int64_t candidate_rows = 0;
  for (std::size_t slot = 0; slot < all.size(); ++slot) {
    auto const& [row_group, result] = all[slot];
    std::vector<zone_map::partition> selected;
    for (auto const& partition : result.candidate_partitions()) {
      if (!partition.pruned && partition.end > partition.start) { selected.push_back(partition); }
    }
    if (selected.empty()) { continue; }
    std::int64_t selected_rows = 0;
    for (auto const& partition : selected) {
      selected_rows += partition.end - partition.start;
    }
    candidate_rows += selected_rows;

    std::optional<zone_map::integer_bounds_t> bounds;
    if (auto const* zone_map = row_group->zone_map(); zone_map != nullptr) {
      bounds = zone_map->integer_bounds(topk.key_column);
    }
    std::vector<std::size_t> covered;
    bool aligned = bounds.has_value() && bounds->partition_size == result.partition_size() &&
                   bounds->value_width == static_cast<int>(key_width);
    std::int64_t covered_rows = 0;
    for (std::size_t z = 0; aligned && z < bounds->partitions.size(); ++z) {
      auto const& zone = bounds->partitions[z];
      for (auto const& partition : selected) {
        bool const overlaps = partition.start < zone.end && zone.start < partition.end;
        if (!overlaps) { continue; }
        if (partition.start <= zone.start && zone.end <= partition.end) {
          covered.push_back(z);
          covered_rows += zone.end - zone.start;
        } else {
          aligned = false;
        }
        break;
      }
    }
    aligned = aligned && covered_rows == selected_rows;
    if (!aligned) {
      units.push_back({.slot        = static_cast<std::int32_t>(slot),
                       .index       = static_cast<std::int32_t>(unit_partitions.size()),
                       .always_read = true});
      unit_partitions.push_back(std::move(selected));
      continue;
    }
    for (auto const z : covered) {
      auto const& zone        = bounds->partitions[z];
      bool const has_key_null = key_column_idx < zone.null_counts.size() &&
                                zone.null_counts[key_column_idx] > 0;
      units.push_back(scan_planning::make_topk_unit(static_cast<std::int32_t>(slot),
                                                    static_cast<std::int32_t>(unit_partitions.size()),
                                                    bounds->min[z].has_value(),
                                                    bounds->min[z].value_or(0),
                                                    bounds->max[z].has_value(),
                                                    bounds->max[z].value_or(0),
                                                    has_key_null,
                                                    descending,
                                                    nulls_first));
      unit_partitions.push_back({zone});
    }
  }
  bool const any_bounded = std::ranges::any_of(
    units, [](scan_planning::topk_unit const& unit) { return !unit.always_read; });
  if (!any_bounded || units.size() < 2 || candidate_rows <= limit) { return nullptr; }

  scan_planning::order_topk_units(units, descending);

  // Threshold rounds, best bound first.
  enum class unit_state : std::uint8_t { pending, read, skipped };
  std::vector<unit_state> states(units.size(), unit_state::pending);
  topk_threshold threshold;
  auto const budget       = candidate_rows / static_cast<std::int64_t>(scan_planning::topk_round_rows_divisor);
  std::int64_t rows_read  = 0;
  std::size_t rounds      = 0;
  std::size_t next        = 0;
  auto const unit_rows = [&](std::size_t u) {
    std::int64_t rows = 0;
    for (auto const& partition : unit_partitions[static_cast<std::size_t>(units[u].index)]) {
      rows += partition.end - partition.start;
    }
    return rows;
  };
  std::size_t comparisons  = 0;
  auto const skip_pending = [&] {
    if (!threshold.threshold.has_value()) { return; }
    for (std::size_t u = next; u < units.size(); ++u) {
      if (states[u] != unit_state::pending || units[u].always_read) { continue; }
      ++comparisons;
      if (scan_planning::topk_can_skip(units[u], *threshold.threshold, descending)) {
        states[u] = unit_state::skipped;
      }
    }
  };
  while (true) {
    skip_pending();
    while (next < units.size() && states[next] != unit_state::pending) {
      ++next;
    }
    if (next >= units.size()) { break; }
    // At most `wanted` units, and every unit within the row budget, except the read's very first
    // unit: one unit is always probed, so probe rows <= max(budget, rows of that first unit).
    std::vector<std::size_t> batch;
    std::int64_t batch_rows = 0;
    auto const wanted       = scan_planning::topk_round_units(rounds);
    for (auto u = next; u < units.size() && batch.size() < wanted; ++u) {
      if (states[u] != unit_state::pending) { continue; }
      auto const rows        = unit_rows(u);
      bool const first_probe = rounds == 0 && batch.empty();
      if (!first_probe && rows_read + batch_rows + rows > budget) { break; }
      batch.push_back(u);
      batch_rows += rows;
    }
    if (batch.empty()) { break; }
    auto const space = units_space(reader, batch, units, unit_partitions);
    if (utility::evidence_enabled()) {
      // Opt-in evidence: the device work up to the next round mark (or `scan_topk`) is round
      // `rounds`, which probes `units` units with `rows` rows.
      try {
        utility::evidence_mark("scan_topk_round",
                               reader.label(),
                               utility::evidence_number(rounds),
                               "units=" + std::to_string(batch.size()),
                               "rows=" + std::to_string(space.rows));
      } catch (...) {
        utility::evidence_record_loss();
      }
    }
    auto keys        = round_keys(reader, space, lm_plan, key_position, num_positions);
    update_threshold(reader, threshold, std::move(keys), limit, descending);
    for (auto const u : batch) {
      states[u] = unit_state::read;
    }
    rows_read += space.rows;
    ++rounds;
  }
  skip_pending();

  std::vector<std::size_t> kept;
  std::size_t skipped = 0;
  for (std::size_t u = 0; u < units.size(); ++u) {
    if (states[u] == unit_state::skipped) {
      ++skipped;
    } else {
      kept.push_back(u);
    }
  }
  if (utility::evidence_enabled() && comparisons > 0) {
    // Opt-in evidence: the threshold was compared with zone-map bounds on the host, as CP1's
    // `host_partition_filter:zone_map` marks a zone-map evaluation.
    utility::evidence_mark("host_partition_filter", "topk_threshold");
  }
  if (utility::evidence_enabled()) {
    try {
      utility::evidence_mark("scan_topk",
                             reader.label(),
                             "partitions=" + std::to_string(units.size()),
                             "read=" + std::to_string(kept.size()),
                             "skipped=" + std::to_string(skipped),
                             "rounds=" + std::to_string(rounds),
                             "probe_rows=" + std::to_string(rows_read),
                             "budget=" + std::to_string(budget),
                             "overshoot=" + std::to_string(std::max<std::int64_t>(0, rows_read - budget)),
                             "candidate_rows=" + std::to_string(candidate_rows),
                             "limit=" + std::to_string(limit));
    } catch (...) {
      utility::evidence_record_loss();
    }
  }
  // The final read: every unit that is not skipped, in row order. Without a skipped unit it is
  // the read's whole selection, so whole row groups may use the device column cache; the read
  // still finishes here, as its inventory is extended. Only this build carries the cache
  // identity (`scan_build_cached` marks it); partial row groups miss.
  auto const space =
    skipped == 0 ? reader.whole_space() : units_space(reader, kept, units, unit_partitions);
  if (lm_plan != nullptr) {
    auto result =
      read_space_late_materialized(reader, space, *lm_plan, inputs.cache_identity, num_positions);
    if (result != nullptr) { return result; }
  }
  std::vector<std::size_t> positions(num_positions);
  std::iota(positions.begin(), positions.end(), std::size_t{0});
  auto columns = reader.build(space, positions, {}, inputs.cache_identity);
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace gqe::storage::detail
