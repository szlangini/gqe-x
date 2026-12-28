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

#pragma once

#include <gqe/context_reference.hpp>
#include <gqe/qep/runtime_join_filter.hpp>
#include <gqe/qep/task.hpp>
#include <gqe/qep/traits/splittable_source_trait.hpp>
#include <gqe/storage/device_cache_identity.hpp>
#include <gqe/storage/scan_topk.hpp>
#include <gqe/storage/zone_map.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace gqe {

class expression;

namespace storage {

class row_group_interface;

/**
 * @brief One-shot QEP reader for GQE in-memory row groups.
 *
 * Each initialized iterator emits exactly one owned chunk containing all rows assigned to that
 * task, then signals end-of-stream. An empty split still emits a schema-carrying empty chunk.
 *
 * An empty column list enables count-only mode and emits `[row_count{N}]` without materializing
 * columns. Optional predicate pruning is conservative: it only removes row-group partitions that
 * the row groups' zone maps prove cannot match. Count-only mode is only supported if no predicate
 * is to be applied.
 *
 * Nullable contiguous fixed-width and string columns are supported. Projected compressed-sliced
 * columns containing null values are rejected during `initialize()`. Nullable columns that are
 * not projected, including all columns in count-only mode, are permitted.
 *
 * Nested LIST and STRUCT columns are not supported because `output_data_types` does not describe
 * their child schemas.
 *
 * With a partial filter and `use_scan_late_materialization`, the read uploads the filter's columns
 * first, evaluates the filter on the device, and fetches its other columns only for the surviving
 * rows (see `src/storage/scan_late_materialization.hpp`). It then emits exactly the filter's
 * survivors in their original row order. If no remaining column is worth a gather at the first
 * conjunct's survivor count, it falls back and emits every selected row, as without late
 * materialization. Both are permitted by the pushdown contract: the filter above the read still
 * runs and removes the rows it rejects.
 * Row-group references are non-owning. Their pointees must outlive this task and every task
 * returned by `split()` or `clone()`. Splitting copies only the
 * assigned row-group addresses into the returned task and does not modify the source task.
 *
 * Implements `qep::splittable_source_trait` so an executor can assign an exact half-open
 * row-group range as an independent streaming reader.
 */
class oneshot_in_memory_read_task final : public qep::iterate_task,
                                          public qep::splittable_source_trait,
                                          public device_cacheable_source,
                                          public topk_prunable_source {
 public:
  /**
   * @brief Construct a one-shot in-memory read task.
   *
   * @param[in] row_groups Non-owning references to the row groups to read.
   * @param[in] column_indexes Columns to emit, in output order. Empty enables count-only mode.
   * @param[in] output_data_types Exact stored type for each requested column.
   * @param[in] partial_filter Optional logical predicate used for conservative zone-map pruning.
   *
   * @throws std::invalid_argument If a requested output type is LIST or STRUCT.
   */
  oneshot_in_memory_read_task(std::vector<row_group_interface const*> row_groups,
                              std::vector<cudf::size_type> column_indexes,
                              std::vector<cudf::data_type> output_data_types,
                              std::unique_ptr<gqe::expression> partial_filter = nullptr);

  ~oneshot_in_memory_read_task() override;

  /**
   * @copydoc gqe::qep::iterate_task::initialize
   *
   * @throws std::invalid_argument If a projected nullable column's materialization path does not
   * support null masks.
   */
  [[nodiscard]] qep::state_container initialize(
    qep::state_container_view inputs,
    context_reference ctx_ref,
    gqe::query_stream const& stream_handle = gqe::query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc gqe::qep::iterate_task::next
   */
  [[nodiscard]] std::optional<qep::state_container> next(
    qep::state_container_view iterator,
    context_reference ctx_ref,
    gqe::query_stream const& stream_handle = gqe::query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc gqe::qep::splittable_source_trait::work_unit_count */
  [[nodiscard]] std::size_t work_unit_count() const noexcept override;

  /** @copydoc gqe::qep::splittable_source_trait::split */
  [[nodiscard]] std::unique_ptr<qep::iterate_task> split(
    qep::source_work_range range) const override;

  /**
   * @copydoc gqe::qep::task::clone
   */
  [[nodiscard]] std::unique_ptr<qep::task> clone() const override;

  /**
   * @copydoc gqe::storage::device_cacheable_source::set_device_cache_identity
   *
   * Splits and clones keep the identity.
   */
  void set_device_cache_identity(
    std::optional<device_cache_table_identity> identity) noexcept override
  {
    _device_cache_identity = std::move(identity);
  }

  /**
   * @brief A runtime join filter on one output column (CP3, see `qep::runtime_join_filter`).
   */
  struct runtime_join_filter_binding {
    std::shared_ptr<qep::runtime_join_filter const> filter;  ///< The build side's filter.
    std::size_t output_position;                             ///< The probe key's output column.
  };

  /**
   * @brief Let `initialize` prune with the bounds of a join's completed build.
   *
   * `initialize` adds the filter's predicate on the base-table column of `output_position` to the
   * zone-map evaluation of the partial filter, when the filter is published by then. QEP lowering
   * binds a filter only if every row this task emits reaches only that join's probe, on its
   * streaming side, with the column unchanged. Splits and clones keep the bindings.
   *
   * @param[in] filter The filter, not null.
   * @param[in] output_position The output column holding the probe key; its type must be the
   * filter's key type.
   *
   * @throws std::invalid_argument If the filter is null, the position is out of range, or the type
   * differs.
   */
  void add_runtime_join_filter(std::shared_ptr<qep::runtime_join_filter const> filter,
                               std::size_t output_position);

  /** @brief Whether any row group of this task has a zone map, so that it can prune. */
  [[nodiscard]] bool has_zone_map() const;

  /** @brief The runtime join filters, in binding order. */
  [[nodiscard]] std::span<runtime_join_filter_binding const> runtime_join_filters() const noexcept
  {
    return _runtime_join_filters;
  }

  /**
   * @brief H2 item 3: give this read a zone-map filter memo, if it has none, which the tasks
   * `split` from it from now on share. The QEP lowering calls it when `zone_map_bind_once` is set.
   */
  void share_zone_map_filter_memo();

  /** @brief H2 item 3 test hook: the zone-map filter memo this task shares with its splits, or
   * null. */
  [[nodiscard]] zone_map_filter_memo const* shared_zone_map_filter_memo() const noexcept
  {
    return _zone_map_filter_memo.get();
  }

  /**
   * @copydoc gqe::storage::topk_prunable_source::set_scan_topk_hint
   *
   * With `use_scan_topk_pruning`, the read skips the zone-map partitions that cannot reach the
   * Top-K above it (see `gqe/storage/scan_topk.hpp`).
   */
  void set_scan_topk_hint(std::optional<scan_topk_hint> hint) noexcept override
  {
    _scan_topk_hint = std::move(hint);
  }

  /// The hint set by `set_scan_topk_hint`, if any.
  [[nodiscard]] std::optional<scan_topk_hint> const& topk_hint() const noexcept
  {
    return _scan_topk_hint;
  }

 private:
  std::vector<row_group_interface const*> _row_groups;
  std::vector<cudf::size_type> _column_indexes;
  std::vector<cudf::data_type> _output_data_types;
  std::unique_ptr<gqe::expression> _partial_filter;
  std::optional<device_cache_table_identity> _device_cache_identity;  ///< See the setter.
  std::vector<runtime_join_filter_binding> _runtime_join_filters;     ///< See the adder.
  std::optional<scan_topk_hint> _scan_topk_hint;                      ///< See the setter.
  /// H2 item 3: the zone-map form and bindings of the partial filter, shared with the tasks
  /// `split` from this one; used when `zone_map_bind_once` is set. Null unless
  /// `share_zone_map_filter_memo` was called.
  std::shared_ptr<zone_map_filter_memo> _zone_map_filter_memo;
};

}  // namespace storage
}  // namespace gqe
