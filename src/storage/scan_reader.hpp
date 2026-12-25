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

/**
 * @file
 * @brief The device steps of scan-level late materialization, shared by its entry points.
 *
 * See `scan_late_materialization.hpp` for the design and `gqe/storage/scan_planning.hpp` for the
 * terms. Every step runs on the reader's stream and allocates from its memory resource. Every
 * device site extends the calling task call's evidence inventory right before it opens.
 */

#include "scan_late_materialization.hpp"

#include <gqe/context_reference.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/storage/device_cache_identity.hpp>
#include <gqe/storage/pruning.hpp>
#include <gqe/storage/scan_planning.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/utility/evidence.hpp>

#include <cuda/stream>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace gqe::storage::detail {

/**
 * @brief Where the device reads a stored column's buffers from, in increasing order of cost.
 */
enum class scan_source_memory : int {
  device          = 0,  ///< Device memory.
  managed         = 1,  ///< Managed memory.
  host_registered = 2,  ///< Registered (pinned) host memory, mapped at the same address.
  unaddressable   = 3,  ///< Not readable by a device kernel at its address, or not contiguous.
};

/// The evidence name of `memory`.
[[nodiscard]] char const* to_string(scan_source_memory memory) noexcept;

/**
 * @brief A read space: a subset of the read's selected partitions, in row order.
 */
struct read_space {
  std::shared_ptr<pruning_results_t> pruning;  ///< The space's row groups and partitions.

  std::vector<std::int32_t> slots;  ///< Each entry's slot in the read's pruning results.

  std::vector<scan_planning::scan_segment> segments;  ///< The space's row ranges.

  std::int64_t rows = 0;  ///< Rows of the space.
};

/**
 * @brief The columns and survivors of a read space during late materialization.
 *
 * Until the first conjunct is evaluated, every row of the space survives (`is_all_rows`) and only
 * `full` holds columns. Afterwards `row_ids` and `positions` name the survivors in row order, and
 * `compact` holds columns over them.
 */
struct scan_state {
  read_space const* space = nullptr;  ///< The space. Not owned.

  bool is_all_rows = true;  ///< Whether every row of the space survives.

  std::unique_ptr<cudf::column> row_ids;  ///< INT64 row ids of the survivors.

  std::unique_ptr<cudf::column> positions;  ///< INT32 positions of the survivors in the space.

  std::vector<std::unique_ptr<cudf::column>> full;  ///< Columns over the space, by position.

  std::vector<std::unique_ptr<cudf::column>> compact;  ///< Columns over the survivors.

  /// Survivors after the last evaluated conjunct; -1 before any (opt-in evidence only).
  std::int64_t survivor_count = -1;
};

/**
 * @brief A conjunct's BOOL8 result, which may borrow its input column.
 */
struct scan_mask {
  cudf::column_view view;  ///< The mask.

  std::unique_ptr<cudf::column> owner;  ///< Its storage, or null if it borrows an input.
};

/**
 * @brief The device steps of one late-materialized read call.
 */
class scan_reader {
 public:
  /**
   * @param[in] ctx_ref The task's context.
   * @param[in] column_indexes Projected base-table columns, in output order.
   * @param[in] data_types Their stored types.
   * @param[in] all The read's selected partitions. A row group's index here is its slot.
   * @param[in] stream CUDA stream of all device work.
   * @param[in] mr Memory resource of results and temporary memory.
   */
  scan_reader(context_reference ctx_ref,
              std::span<cudf::size_type const> column_indexes,
              std::span<cudf::data_type const> data_types,
              std::shared_ptr<pruning_results_t> all,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr);

  /// The calling task call's evidence label.
  [[nodiscard]] std::string_view label() const noexcept;

  /// The space of all selected partitions.
  [[nodiscard]] read_space whole_space() const;

  /**
   * @brief The space of some partitions of some slots.
   *
   * @param[in] slots Ascending slots.
   * @param[in] partitions The unpruned zone-map partitions of each slot, ascending.
   */
  [[nodiscard]] read_space space_of(std::span<std::size_t const> slots,
                                    std::vector<std::vector<zone_map::partition>> partitions) const;

  /// The cost rule's view of the column at `position` over `space`.
  [[nodiscard]] scan_planning::column_estimate estimate(read_space const& space,
                                                        std::size_t position) const;

  /// The conjuncts of `plan` in evaluation order, cheapest columns first.
  [[nodiscard]] std::vector<scan_conjunct const*> order_conjuncts(read_space const& space,
                                                                  scan_lm_plan const& plan) const;

  /**
   * @brief Build the columns at `positions` over `space` with one `output_table_builder` call.
   *
   * @param[in] deferrable Positions, by index into `positions`, that the cache may leave
   * unbuilt.
   * @param[in] cache_identity The cache identity; only the read's first build passes it.
   *
   * With evidence on, emits `scan_build:<label>:<i>:cached=<0|1>:columns=<c>:rows=<r>` (after
   * `scan_build_cached`, if any) right before the builder's inventory block: `i` counts this
   * reader's builder calls from 0, `c` is `positions.size()` and `r` the space's rows.
   * @return One column per entry of `positions`, null for a deferred one.
   */
  [[nodiscard]] std::vector<std::unique_ptr<cudf::column>> build(
    read_space const& space,
    std::span<std::size_t const> positions,
    std::vector<bool> deferrable,
    std::optional<device_cache_table_identity> const& cache_identity);

  /**
   * @brief Evaluate conjuncts in order and narrow the survivors after each.
   *
   * @param[in] allow_fallback Whether to stop after the first conjunct when no column still to
   * fetch would be gathered at its survivor count.
   * @return False if the read falls back to the plain upload.
   */
  [[nodiscard]] bool filter(scan_state& state,
                            std::span<scan_conjunct const* const> conjuncts,
                            bool allow_fallback);

  /// Make the columns at `positions` available over the survivors.
  void ensure_compact(scan_state& state, std::span<std::size_t const> positions);

  /// Every projected column over the survivors, in projection order.
  [[nodiscard]] std::unique_ptr<cudf::table> assemble_compact(scan_state& state);

  /// Every projected column over the whole space, in projection order (the plain read).
  [[nodiscard]] std::unique_ptr<cudf::table> assemble_full(scan_state& state);

  /// The INT64 row ids of INT32 `positions` of `space`.
  [[nodiscard]] std::unique_ptr<cudf::column> to_row_ids(read_space const& space,
                                                         cudf::column_view positions);

  /// Opt-in evidence: open a compute site of the extended inventory.
  static void open_site(utility::evidence_op_range& range, char const* kind, bool skipped = false);

  /// Opt-in evidence: open a compute site with payload parts of the extended inventory.
  static void open_site(utility::evidence_op_range& range,
                        char const* kind,
                        utility::evidence_payload const& payload,
                        bool skipped = false);

  /// Opt-in evidence: `scan_lm:<label>:conjuncts=<k>:columns=<c>:rows=<n>`.
  void mark_begin(scan_lm_plan const& plan, read_space const& space) const;

  /// Opt-in evidence: `scan_fetch:<label>:<position>:<path>:rows=<r>`.
  void mark_fetch(std::size_t position, char const* path, std::int64_t rows) const;

  /// The query's optimization parameters.
  [[nodiscard]] optimization_parameters const& parameters() const noexcept { return _parameters; }

  /// The reader's stream.
  [[nodiscard]] cuda::stream_ref stream() const noexcept { return _stream; }

  /// The reader's memory resource.
  [[nodiscard]] rmm::device_async_resource_ref mr() const noexcept { return _mr; }

  /// The read's selected partitions.
  [[nodiscard]] pruning_results_t const& all() const noexcept { return *_all; }

 private:
  [[nodiscard]] bool is_gatherable(std::size_t position);
  /// The memory class of the column's stored buffers in every row group, probed once.
  [[nodiscard]] scan_source_memory source_memory(std::size_t position);
  [[nodiscard]] bool prefers_gather(read_space const& space,
                                    std::size_t position,
                                    std::uint64_t survivors);
  [[nodiscard]] scan_mask evaluate(scan_conjunct const& conjunct,
                                   std::span<cudf::column_view const> columns,
                                   cudf::size_type rows);
  [[nodiscard]] std::vector<cudf::column_view> conjunct_inputs(scan_state const& state,
                                                               scan_conjunct const& conjunct) const;
  [[nodiscard]] bool any_gather(read_space const& space,
                                scan_state const& state,
                                std::uint64_t survivors);
  [[nodiscard]] std::int64_t count_survivors(cudf::column_view mask);
  void start_survivors(scan_state& state, cudf::column_view mask);
  void narrow(scan_state& state, cudf::column_view mask);
  void gather_from_host(scan_state& state, std::span<std::size_t const> positions);
  /// CP6: whether the column is stored in the lightweight layout in every row group.
  [[nodiscard]] bool is_lightweight(std::size_t position) const;
  /// CP6: gather lightweight columns from registered host memory, decoding each row in place
  /// (`lwc::gather_*` kernels), one `other:lwc_gather` site per column.
  void gather_lightweight(scan_state& state, std::span<std::size_t const> positions);
  void mark_gather(std::int32_t slot,
                   cudf::table_view const& gathered,
                   std::span<std::size_t const> positions,
                   read_space const& space);
  void mark_step(std::size_t step, std::int64_t survivors, std::int64_t of) const;

  context_reference _ctx_ref;
  std::span<cudf::size_type const> _column_indexes;
  std::span<cudf::data_type const> _data_types;
  std::shared_ptr<pruning_results_t> _all;
  optimization_parameters const& _parameters;
  cuda::stream_ref _stream;
  rmm::device_async_resource_ref _mr;
  std::vector<std::optional<scan_source_memory>> _source_memory;  ///< See `source_memory`.
  std::size_t _builds = 0;  ///< Builder calls so far, the index of `scan_build` marks.
};


/**
 * @brief Late materialization over one read space with an existing reader.
 *
 * @param[in] cache_identity The cache identity of the space's first build, if any.
 * @param[in] num_positions Projected columns.
 * @return As `read_late_materialized`; null, before any device work, if no column can be
 * deferred.
 */
[[nodiscard]] std::unique_ptr<cudf::table> read_space_late_materialized(
  scan_reader& reader,
  read_space const& space,
  scan_lm_plan const& plan,
  std::optional<device_cache_table_identity> const& cache_identity,
  std::size_t num_positions);

}  // namespace gqe::storage::detail
