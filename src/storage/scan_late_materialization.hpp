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
 * @brief Scan-level late materialization of one-shot in-memory reads.
 *
 * # Design
 *
 * A read whose partial filter is a pushdown hint may return exactly the filter's survivors (see
 * `in_memory_read_task`): the filter relation above the read still filters. This component uses
 * that freedom to move fewer bytes from the host.
 *
 * 1. The filter is split into its top-level AND conjuncts, ordered by the upload bytes of their
 *    columns, cheapest first; a conjunct that may throw goes first. Under three-valued logic a row passes `a AND b` only if `a` and `b`
 *    are TRUE, so evaluating `b` only on the rows where `a` is TRUE keeps the same rows.
 * 2. One `output_table_builder` call uploads the first conjunct's columns over all selected
 *    partitions. It also builds every other projected column that the device column cache hits or
 *    fills in this call, so cached columns keep the normal path.
 * 3. The conjunct is evaluated on the device with `expression_evaluator`. Its survivors become
 *    positions and row ids (`scan_planning.hpp`).
 * 4. Every further column is fetched for the current survivors only. It is either gathered in
 *    place from the host row group by `cudf::gather` on the device (zero copy), or uploaded in
 *    full and compacted by a device gather, by the cost rule `scan_planning::prefer_gather`.
 * 5. If at the first conjunct's survivor count no remaining column would be gathered, the read
 *    uploads the remaining columns in full and returns the uncompacted table: every selected row,
 *    including rows the filter rejects, as without this component. The filter above the read
 *    removes them.
 *
 * Otherwise the result holds the survivors in their original row order, with every projected
 * column. A survivor column without nulls carries no null mask.
 *
 * # Evidence
 *
 * The call's operator inventory is declared step by step with
 * `utility::evidence_op_inventory_extend`. The marks are listed in
 * `experiment/design/PERF-CP4-DESIGN.md` and in the implementation.
 */

#include <gqe/context_reference.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/storage/device_cache_identity.hpp>
#include <gqe/storage/pruning.hpp>
#include <gqe/storage/scan_topk.hpp>

#include <cuda/stream>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace gqe::storage::detail {

/**
 * @brief One top-level AND conjunct of a read's partial filter.
 */
struct scan_conjunct {
  std::unique_ptr<gqe::expression> expression;  ///< The conjunct over base-table columns.

  std::vector<cudf::size_type> base_columns;  ///< Its distinct column references.

  std::vector<std::size_t> positions;  ///< The read's output position of each base column.

  /// Whether evaluating the conjunct may raise an error for some row values (a checked cast,
  /// arithmetic or another function outside `conjunct_cannot_throw`). Such a conjunct is
  /// evaluated first, on every selected row, as the filter above the plain read would.
  bool may_throw = false;
};

/**
 * @brief The host plan of a late-materialized read.
 */
struct scan_lm_plan {
  std::vector<scan_conjunct> conjuncts;  ///< The conjuncts in query order.

  /// Whether no conjunct may raise a row-dependent error, so that any subset of the rows may be
  /// filtered (top-k threshold rounds skip whole partitions).
  [[nodiscard]] bool cannot_throw() const noexcept
  {
    for (auto const& conjunct : conjuncts) {
      if (conjunct.may_throw) { return false; }
    }
    return true;
  }
};

/**
 * @brief Whether evaluating `expression` can raise no row-dependent error.
 *
 * Only column references, literals, IS NULL, NOT, comparisons, AND / OR and LIKE qualify. Casts,
 * arithmetic and the other functions may throw on some values (checked conversions, overflow,
 * domain checks), so a row that an earlier conjunct removes must still reach them.
 */
[[nodiscard]] bool conjunct_cannot_throw(gqe::expression const& expression);

/**
 * @brief Split `partial_filter` into a late-materialization plan, or decline.
 *
 * Declines when a conjunct references no column or a column the read does not project, or holds
 * a subquery or a row-number generator (`gen_ident_col`), whose value depends on the rows around
 * it, or when more than one conjunct may throw (`conjunct_cannot_throw`): only one conjunct can
 * see every selected row, so that the read raises every error that the plain read's filter
 * raises.
 *
 * @param[in] partial_filter The read's filter over base-table columns.
 * @param[in] column_indexes The read's projected base-table columns, in output order.
 */
[[nodiscard]] std::optional<scan_lm_plan> make_scan_lm_plan(
  gqe::expression const& partial_filter, std::span<cudf::size_type const> column_indexes);

/**
 * @brief The inputs of one late-materialized read call.
 */
struct scan_lm_inputs {
  context_reference ctx_ref;  ///< The task's context.

  std::span<cudf::size_type const> column_indexes;  ///< Projected base-table columns.

  std::span<cudf::data_type const> data_types;  ///< Their stored types.

  std::shared_ptr<pruning_results_t> pruning_results;  ///< The selected partitions.

  std::optional<device_cache_table_identity> cache_identity;  ///< The cache identity, if any.
};

/**
 * @brief Read the selected partitions with late materialization.
 *
 * @param[in] inputs The read.
 * @param[in] plan The read's plan from `make_scan_lm_plan`.
 * @param[in] stream CUDA stream of all device work and of the result.
 * @param[in] mr Memory resource of the result and of temporary device memory.
 * @return The filter's survivors, or every selected row when the read falls back, with all
 * projected columns. Null if no column can be deferred, so that the caller reads as without
 * late materialization.
 */
[[nodiscard]] std::unique_ptr<cudf::table> read_late_materialized(
  scan_lm_inputs const& inputs,
  scan_lm_plan const& plan,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);


// ----- Top-k threshold feedback (CP4 item 2) -----

/**
 * @brief `expression` with each column reference `i` replaced by `map[i]`, or null if a
 * reference is outside `map`.
 */
[[nodiscard]] std::unique_ptr<gqe::expression> remap_column_references(
  gqe::expression const& expression, std::span<cudf::size_type const> map);

/**
 * @brief A read's validated top-k hint.
 */
struct scan_topk_plan {
  scan_topk_hint hint;  ///< The hint.

  cudf::size_type key_column = 0;  ///< The key's base-table column.
};

/**
 * @brief Validate a top-k hint against the read.
 *
 * The hint applies if its key is a projected signed integer, date or timestamp column and, under
 * a filter, the read emits exactly that filter's survivors: its partial filter is the filter's
 * condition and the read has a late-materialization plan. The threshold is only sound over the
 * rows the Top-K can see.
 *
 * @param[in] hint The hint.
 * @param[in] partial_filter The read's partial filter, or null.
 * @param[in] lm_plan The read's late-materialization plan, or null.
 * @param[in] column_indexes Projected base-table columns.
 * @param[in] data_types Their stored types.
 */
[[nodiscard]] std::optional<scan_topk_plan> make_scan_topk_plan(
  scan_topk_hint const& hint,
  gqe::expression const* partial_filter,
  scan_lm_plan const* lm_plan,
  std::span<cudf::size_type const> column_indexes,
  std::span<cudf::data_type const> data_types);

/**
 * @brief Read the selected partitions with top-k threshold feedback.
 *
 * Threshold rounds read the key and filter columns of 1, 2, 4, ... zone-map partitions, best key
 * bound first, and keep the `limit` best non-NULL keys of the filter's survivors. Once there are
 * `limit` of them, every partition whose best bound is strictly worse than the `limit`-th is
 * skipped. The rounds stop when no partition is left or when the next one would exceed 1/8 of the
 * candidate rows (the very first partition is always probed, so the probe may exceed 1/8 by at
 * most that partition); the
 * final read then reads the partitions that are not skipped, in row order, with late
 * materialization under a filter. The top-k path does not use the device column cache.
 *
 * @return The rows of the partitions that are not skipped (exactly the filter's survivors, or all
 * their rows on a late-materialization fallback), or null, before any device work, if no
 * partition has a key bound, so that the caller reads as without the hint.
 */
[[nodiscard]] std::unique_ptr<cudf::table> read_topk_pruned(scan_lm_inputs const& inputs,
                                                            scan_lm_plan const* lm_plan,
                                                            scan_topk_plan const& topk,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

}  // namespace gqe::storage::detail
