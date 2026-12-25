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
 * @brief Host-side decisions of scan-level late materialization, free of device dependencies.
 *
 * # Terms
 *
 * - A *read space* is the concatenation, in order, of row ranges (`scan_segment`) of the row
 *   groups a read selects. A *position* is a row index within that concatenation, as it appears in
 *   the read's uploaded columns.
 * - A *row id* names one row of the read independently of any space: `(slot << 32) | local row`,
 *   where `slot` is the row group's index in the read's pruning results and `local row` the row
 *   within the row group. Row ids sort in the read's original row order.
 * - A column is *gathered* when a device kernel reads only its surviving rows from the host row
 *   group in place, and *uploaded* when its selected rows are copied in full and compacted on the
 *   device.
 *
 * The functions here are pure host arithmetic. The segment searches are also compiled for the
 * device, where the row-id kernels call them.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

#if defined(__CUDACC__)
#define GQE_SCAN_HOST_DEVICE __host__ __device__
#else
#define GQE_SCAN_HOST_DEVICE
#endif

namespace gqe::storage::scan_planning {

// ----- Cost rule -----

/// Estimated PCIe bytes of reading one scattered fixed-width value in place: one 32-byte sector
/// plus the request overhead of a zero-copy read.
inline constexpr std::uint64_t scattered_value_bytes = 64;

/// Estimated PCIe bytes of reading one scattered string's two offsets, which share a sector.
inline constexpr std::uint64_t scattered_offset_bytes = 64;

/// Estimated PCIe bytes of reading one scattered row's null-mask word.
inline constexpr std::uint64_t scattered_mask_bytes = 64;

/// Granularity of a scattered character read, and the expected misalignment of its start.
inline constexpr std::uint64_t sector_bytes = 32;

/**
 * @brief What the cost rule knows about one column over one read space.
 */
struct column_estimate {
  bool is_string = false;  ///< Whether the column holds strings.

  std::uint64_t value_width = 0;  ///< Bytes of one value of a fixed-width column.

  std::uint64_t rows = 0;  ///< Rows of the read space.

  std::uint64_t full_bytes = 0;  ///< Bytes an upload of the read space copies.

  std::uint64_t chars_bytes = 0;  ///< Characters of a string column over the read space.

  bool is_nullable = false;  ///< Whether the column has a null mask.

  /// CP6: bytes an upload of a lightweight column copies (its encoded payloads), or 0 for the
  /// plain `full_bytes`. Only the gather decision reads it; the conjunct order keeps `full_bytes`.
  std::uint64_t upload_bytes = 0;

  /// CP6: further scattered bytes per gathered row of a lightweight column (a dictionary read).
  std::uint64_t extra_scattered_bytes = 0;
};

/**
 * @brief The estimated PCIe bytes of gathering one surviving row of `column` in place.
 *
 * Fixed width: `scattered_value_bytes`. String: `scattered_offset_bytes`, plus the average length
 * rounded up to `sector_bytes`, plus one `sector_bytes` for misalignment. A nullable column adds
 * `scattered_mask_bytes`.
 */
[[nodiscard]] inline std::uint64_t gather_bytes_per_row(column_estimate const& column) noexcept
{
  std::uint64_t bytes = 0;
  if (column.is_string) {
    auto const average = column.rows == 0 ? 0 : (column.chars_bytes + column.rows - 1) / column.rows;
    auto const rounded = (average + sector_bytes - 1) / sector_bytes * sector_bytes;
    bytes              = scattered_offset_bytes + rounded + sector_bytes;
  } else {
    bytes = scattered_value_bytes;
  }
  if (column.is_nullable) { bytes += scattered_mask_bytes; }
  return bytes + column.extra_scattered_bytes;
}

/**
 * @brief Whether `survivors` rows of `column` are cheaper to gather in place than to upload.
 *
 * Gather iff `survivors * gather_bytes_per_row(column) <= max_cost_ratio * full_bytes`. The ratio
 * is a safety margin for the unmeasured efficiency of scattered zero-copy reads. For 8-, 4-, 2-
 * and 1-byte columns, the default ratio 0.5 gathers below 6.25 %, 3.1 %, 1.6 % and 0.8 %
 * survivors. A ratio of zero never gathers, and neither does an empty column.
 *
 * @param[in] column The column over the read space.
 * @param[in] survivors Rows of the read space that survive the filter.
 * @param[in] max_cost_ratio The share of the upload bytes that the gather may cost.
 */
[[nodiscard]] inline bool prefer_gather(column_estimate const& column,
                                        std::uint64_t survivors,
                                        double max_cost_ratio) noexcept
{
  if (!(max_cost_ratio > 0.0) || column.full_bytes == 0) { return false; }
  auto const gather = static_cast<long double>(survivors) *
                      static_cast<long double>(gather_bytes_per_row(column));
  auto const upload = column.upload_bytes > 0 ? column.upload_bytes : column.full_bytes;
  auto const budget =
    static_cast<long double>(max_cost_ratio) * static_cast<long double>(upload);
  return gather <= budget;
}

// ----- Conjunct order -----

/**
 * @brief The evaluation order of a filter's conjuncts: cheapest first, ties in query order.
 *
 * @param[in] costs Estimated upload bytes of the columns each conjunct adds, by conjunct.
 * @return Conjunct indices in evaluation order.
 */
[[nodiscard]] inline std::vector<std::size_t> order_by_cost(std::span<std::uint64_t const> costs)
{
  std::vector<std::size_t> order(costs.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(
    order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return costs[a] < costs[b]; });
  return order;
}

// ----- Row ids and read spaces -----

/**
 * @brief One row range of a read space.
 */
struct scan_segment {
  std::int64_t space_begin = 0;  ///< Position of the range's first row within the space.

  std::int32_t slot = 0;  ///< Index of the row group in the read's pruning results.

  std::int32_t local_begin = 0;  ///< First row of the range within the row group.

  std::int32_t local_end = 0;  ///< One past the range's last row within the row group.
};

/// The row id of row `local` of the row group at `slot`.
[[nodiscard]] GQE_SCAN_HOST_DEVICE constexpr std::int64_t make_row_id(std::int32_t slot,
                                                                      std::int32_t local) noexcept
{
  return (static_cast<std::int64_t>(slot) << 32) |
         static_cast<std::int64_t>(static_cast<std::uint32_t>(local));
}

/// The row-group slot of `row_id`.
[[nodiscard]] GQE_SCAN_HOST_DEVICE constexpr std::int32_t row_id_slot(std::int64_t row_id) noexcept
{
  return static_cast<std::int32_t>(row_id >> 32);
}

/// The row of `row_id` within its row group.
[[nodiscard]] GQE_SCAN_HOST_DEVICE constexpr std::int32_t row_id_local(std::int64_t row_id) noexcept
{
  return static_cast<std::int32_t>(static_cast<std::uint32_t>(row_id & 0xffffffffLL));
}

/**
 * @brief The index of the segment that holds position `position`.
 *
 * `segments` must be ordered by `space_begin` and start at position zero. Binary search, O(log n)
 * for `n` segments.
 */
[[nodiscard]] GQE_SCAN_HOST_DEVICE inline std::int32_t find_segment_by_position(
  scan_segment const* segments, std::int32_t num_segments, std::int64_t position) noexcept
{
  std::int32_t low  = 0;
  std::int32_t high = num_segments;
  while (high - low > 1) {
    auto const middle = low + (high - low) / 2;
    if (segments[middle].space_begin <= position) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

/**
 * @brief The index of the segment that holds `row_id`.
 *
 * `segments` must be ordered by row id, which holds for the segments of one read space. The row
 * must lie in one of them. Binary search, O(log n) for `n` segments.
 */
[[nodiscard]] GQE_SCAN_HOST_DEVICE inline std::int32_t find_segment_by_row_id(
  scan_segment const* segments, std::int32_t num_segments, std::int64_t row_id) noexcept
{
  std::int32_t low  = 0;
  std::int32_t high = num_segments;
  while (high - low > 1) {
    auto const middle = low + (high - low) / 2;
    if (make_row_id(segments[middle].slot, segments[middle].local_begin) <= row_id) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

/// The row id of position `position` of a read space.
[[nodiscard]] GQE_SCAN_HOST_DEVICE inline std::int64_t position_to_row_id(
  scan_segment const* segments, std::int32_t num_segments, std::int64_t position) noexcept
{
  auto const& segment = segments[find_segment_by_position(segments, num_segments, position)];
  return make_row_id(segment.slot,
                     segment.local_begin + static_cast<std::int32_t>(position - segment.space_begin));
}

/// The position of `row_id` in a read space that holds it.
[[nodiscard]] GQE_SCAN_HOST_DEVICE inline std::int64_t row_id_to_position(
  scan_segment const* segments, std::int32_t num_segments, std::int64_t row_id) noexcept
{
  auto const& segment = segments[find_segment_by_row_id(segments, num_segments, row_id)];
  return segment.space_begin + (row_id_local(row_id) - segment.local_begin);
}

/**
 * @brief The segments of a read space from its row ranges, in order.
 *
 * @param[in] ranges `(slot, local_begin, local_end)` per range, ordered by slot and row.
 * @return The segments with their `space_begin` set.
 */
[[nodiscard]] inline std::vector<scan_segment> make_segments(
  std::span<scan_segment const> ranges)
{
  std::vector<scan_segment> segments(ranges.begin(), ranges.end());
  std::int64_t position = 0;
  for (auto& segment : segments) {
    segment.space_begin = position;
    position += segment.local_end - segment.local_begin;
  }
  return segments;
}


// ----- Top-k threshold feedback (CP4 item 2) -----

/// Whether NULL keys rank before every non-NULL key: cuDF's `null_order::BEFORE` makes NULL the
/// smallest value, so it ranks first in ascending and last in descending order.
[[nodiscard]] constexpr bool nulls_rank_first(bool descending, bool nulls_before) noexcept
{
  return descending != nulls_before;
}

/**
 * @brief One zone-map partition of a read below a Top-K.
 */
struct topk_unit {
  std::int32_t slot  = 0;  ///< The row group's slot in the read.
  std::int32_t index = 0;  ///< The partition's index in its row group's zone map.
  bool always_read   = true;  ///< Whether no key bound can skip it.
  std::int64_t best  = 0;  ///< Its best possible non-NULL key (MAX descending, MIN ascending).
};

/**
 * @brief Make a unit from a partition's key bounds.
 *
 * A unit is always read if a bound is unknown (no zone-map value, or every key NULL), or if it
 * holds NULL keys and NULLs rank first.
 */
[[nodiscard]] constexpr topk_unit make_topk_unit(std::int32_t slot,
                                                 std::int32_t index,
                                                 bool has_min,
                                                 std::int64_t min,
                                                 bool has_max,
                                                 std::int64_t max,
                                                 bool has_key_nulls,
                                                 bool descending,
                                                 bool nulls_first) noexcept
{
  topk_unit unit{.slot = slot, .index = index};
  unit.always_read = !has_min || !has_max || (has_key_nulls && nulls_first);
  unit.best        = descending ? max : min;
  return unit;
}

/**
 * @brief Visit order: units that are always read first, then best bound first; ties and the
 * always-read units keep the read's order (slot, then partition).
 */
inline void order_topk_units(std::vector<topk_unit>& units, bool descending)
{
  std::stable_sort(units.begin(), units.end(), [descending](topk_unit const& a, topk_unit const& b) {
    if (a.always_read != b.always_read) { return a.always_read; }
    if (a.always_read) { return false; }
    return descending ? a.best > b.best : a.best < b.best;
  });
}

/**
 * @brief Whether a unit holds no row that can rank before the threshold, the `limit`-th best
 * non-NULL key of rows already read. Ties with the threshold are kept.
 */
[[nodiscard]] constexpr bool topk_can_skip(topk_unit const& unit,
                                           std::int64_t threshold,
                                           bool descending) noexcept
{
  if (unit.always_read) { return false; }
  return descending ? unit.best < threshold : unit.best > threshold;
}

/// Units of the threshold round `round` (0-based): 1, 2, 4, ... units, at most 1024.
[[nodiscard]] constexpr std::size_t topk_round_units(std::size_t round) noexcept
{
  return std::size_t{1} << (round < 10 ? round : 10);
}

/**
 * @brief The share of the candidate rows that threshold rounds may read before the final read
 * takes over: the rounds read the key and filter columns of their units, which the final read
 * reads again. A round admits a unit only while the probed rows stay within 1/8 of the candidate
 * rows; the only exception is the read's very first unit, which is always probed. So the probed
 * rows are at most max(candidate_rows / 8, rows of the first unit); `scan_topk` records them and
 * the overshoot.
 */
inline constexpr std::uint64_t topk_round_rows_divisor = 8;

}  // namespace gqe::storage::scan_planning
