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
 * @brief CP4: the host decisions of scan-level late materialization (no GPU work).
 *
 * The cost rule at its documented survivor-fraction thresholds, the conjunct order, and the
 * row-id arithmetic that the device kernels share, against brute-force references.
 */

#include <gqe/storage/scan_planning.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace sp = gqe::storage::scan_planning;

namespace {

sp::column_estimate fixed(std::uint64_t width, std::uint64_t rows, bool nullable = false)
{
  return {.is_string   = false,
          .value_width = width,
          .rows        = rows,
          .full_bytes  = width * rows,
          .chars_bytes = 0,
          .is_nullable = nullable};
}

/// The largest survivor count that the rule still gathers, by bisection over [0, rows].
std::uint64_t largest_gathered(sp::column_estimate const& column, double ratio)
{
  if (!sp::prefer_gather(column, 0, ratio)) { return 0; }
  std::uint64_t low = 0, high = column.rows + 1;
  while (high - low > 1) {
    auto const middle = low + (high - low) / 2;
    if (sp::prefer_gather(column, middle, ratio)) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

}  // namespace

// The default ratio 0.5 gathers 8-, 4-, 2- and 1-byte columns below 6.25 %, 3.125 %, 1.5625 % and
// 0.78125 % survivors, inclusive at the boundary.
TEST(ScanPlanningTest, FixedWidthThresholdsAtTheDefaultRatio)
{
  constexpr std::uint64_t rows = 1'000'000;
  EXPECT_EQ(largest_gathered(fixed(8, rows), 0.5), 62'500U);
  EXPECT_EQ(largest_gathered(fixed(4, rows), 0.5), 31'250U);
  EXPECT_EQ(largest_gathered(fixed(2, rows), 0.5), 15'625U);
  EXPECT_EQ(largest_gathered(fixed(1, rows), 0.5), 7'812U);
  // A null mask adds a scattered word per row: an 8-byte nullable column (full bytes as a
  // non-nullable one's, the mask is small) gathers half as many rows.
  EXPECT_EQ(largest_gathered(fixed(8, rows, true), 0.5), 31'250U);
}

// Zero survivors always gather (nothing to read); a zero ratio and an empty column never do.
TEST(ScanPlanningTest, DegenerateInputs)
{
  EXPECT_TRUE(sp::prefer_gather(fixed(8, 100), 0, 0.5));
  EXPECT_FALSE(sp::prefer_gather(fixed(8, 100), 0, 0.0));
  EXPECT_FALSE(sp::prefer_gather(fixed(8, 0), 0, 0.5));
  // All survivors never gather a fixed-width column.
  EXPECT_FALSE(sp::prefer_gather(fixed(8, 100), 100, 1.0));
}

// Strings: 64 bytes of offsets, the average length rounded up to 32, plus 32. ClickBench URL
// (94 characters on average plus 4 offset bytes per row) gathers up to about 25 % survivors.
TEST(ScanPlanningTest, StringCostUsesTheRoundedAverageLength)
{
  constexpr std::uint64_t rows = 1'000'000;
  sp::column_estimate url{.is_string   = true,
                          .value_width = 0,
                          .rows        = rows,
                          .full_bytes  = rows * (94 + 4),
                          .chars_bytes = rows * 94,
                          .is_nullable = false};
  EXPECT_EQ(sp::gather_bytes_per_row(url), 64U + 96U + 32U);
  EXPECT_EQ(largest_gathered(url, 0.5), 255'208U);
  // An all-empty string column: 64 + 0 + 32 per row against 4 offset bytes: never at 4 %.
  sp::column_estimate empty{.is_string   = true,
                            .value_width = 0,
                            .rows        = rows,
                            .full_bytes  = rows * 4,
                            .chars_bytes = 0,
                            .is_nullable = false};
  EXPECT_EQ(sp::gather_bytes_per_row(empty), 96U);
  EXPECT_FALSE(sp::prefer_gather(empty, rows / 25, 0.5));
  EXPECT_TRUE(sp::prefer_gather(empty, rows / 100, 0.5));
}

// Cheapest conjunct first; equal costs keep the query order.
TEST(ScanPlanningTest, ConjunctOrderIsStableByCost)
{
  std::vector<std::uint64_t> const costs{9'440, 1'140, 2'000, 1'140};
  EXPECT_EQ(sp::order_by_cost(costs), (std::vector<std::size_t>{1, 3, 2, 0}));
  EXPECT_TRUE(sp::order_by_cost({}).empty());
}

// Row ids sort in the read's row order and keep slot and local row.
TEST(ScanPlanningTest, RowIdsKeepSlotAndRow)
{
  EXPECT_EQ(sp::row_id_slot(sp::make_row_id(7, 99'999)), 7);
  EXPECT_EQ(sp::row_id_local(sp::make_row_id(7, 99'999)), 99'999);
  EXPECT_EQ(sp::row_id_local(sp::make_row_id(0, 2'147'483'647)), 2'147'483'647);
  EXPECT_LT(sp::make_row_id(1, 2'147'483'647), sp::make_row_id(2, 0));
  EXPECT_LT(sp::make_row_id(2, 0), sp::make_row_id(2, 1));
}

// Positions and row ids translate both ways over a space with several row groups, a pruned gap
// inside a row group and an unselected row group, against a brute-force enumeration.
TEST(ScanPlanningTest, PositionsAndRowIdsRoundTrip)
{
  std::vector<sp::scan_segment> const ranges{
    {.space_begin = 0, .slot = 0, .local_begin = 0, .local_end = 3},
    {.space_begin = 0, .slot = 0, .local_begin = 10, .local_end = 12},
    {.space_begin = 0, .slot = 2, .local_begin = 5, .local_end = 9},
    {.space_begin = 0, .slot = 3, .local_begin = 0, .local_end = 1},
  };
  auto const segments = sp::make_segments(ranges);
  ASSERT_EQ(segments.size(), 4U);
  EXPECT_EQ(segments[1].space_begin, 3);
  EXPECT_EQ(segments[2].space_begin, 5);
  EXPECT_EQ(segments[3].space_begin, 9);

  std::vector<std::int64_t> expected;
  for (auto const& range : ranges) {
    for (auto row = range.local_begin; row < range.local_end; ++row) {
      expected.push_back(sp::make_row_id(range.slot, row));
    }
  }
  auto const n = static_cast<std::int32_t>(segments.size());
  for (std::size_t position = 0; position < expected.size(); ++position) {
    auto const row_id = sp::position_to_row_id(segments.data(), n, position);
    EXPECT_EQ(row_id, expected[position]) << "position " << position;
    EXPECT_EQ(sp::row_id_to_position(segments.data(), n, row_id),
              static_cast<std::int64_t>(position));
  }
  // A single segment.
  std::vector<sp::scan_segment> const one{
    {.space_begin = 0, .slot = 5, .local_begin = 100, .local_end = 200}};
  EXPECT_EQ(sp::position_to_row_id(one.data(), 1, 0), sp::make_row_id(5, 100));
  EXPECT_EQ(sp::row_id_to_position(one.data(), 1, sp::make_row_id(5, 199)), 99);
}
