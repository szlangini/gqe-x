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
 * row-id arithmetic that the device kernels share, and the top-k unit order and skip rule, against
 * brute-force references.
 */

#include <gqe/storage/scan_planning.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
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

// CP6: a lightweight column compares the gather with its encoded upload, and a dictionary read
// adds a scattered access per row. Without `upload_bytes` the rule is unchanged.
TEST(ScanPlanningTest, LightweightUploadBytesBoundTheGather)
{
  constexpr std::uint64_t rows = 1'000'000;
  auto column                  = fixed(8, rows);
  EXPECT_EQ(largest_gathered(column, 0.5), 62'500U);
  column.upload_bytes = rows;  // 8x compression: one byte per row
  EXPECT_EQ(largest_gathered(column, 0.5), 7'812U);
  column.extra_scattered_bytes = sp::scattered_value_bytes;
  EXPECT_EQ(largest_gathered(column, 0.5), 3'906U);
  EXPECT_EQ(sp::gather_bytes_per_row(column), 2 * sp::scattered_value_bytes);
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

// ----- Top-k threshold feedback -----

// cuDF's NULL order is by value: BEFORE makes NULL the smallest key.
TEST(ScanPlanningTest, NullsRankFirstFollowsTheSortDirection)
{
  EXPECT_TRUE(sp::nulls_rank_first(/*descending=*/false, /*nulls_before=*/true));
  EXPECT_FALSE(sp::nulls_rank_first(false, false));
  EXPECT_FALSE(sp::nulls_rank_first(true, true));
  EXPECT_TRUE(sp::nulls_rank_first(true, false));
}

// Units without both bounds, and units with NULL keys when NULLs rank first, are always read.
TEST(ScanPlanningTest, UnitsWithoutBoundsOrWithLeadingNullsAreAlwaysRead)
{
  auto const unit = [](bool has_min, bool has_max, bool nulls, bool descending, bool nulls_first) {
    return sp::make_topk_unit(0, 0, has_min, 5, has_max, 9, nulls, descending, nulls_first);
  };
  EXPECT_FALSE(unit(true, true, false, true, true).always_read);
  EXPECT_EQ(unit(true, true, false, true, true).best, 9);
  EXPECT_EQ(unit(true, true, false, false, true).best, 5);
  EXPECT_TRUE(unit(false, true, false, true, false).always_read);
  EXPECT_TRUE(unit(true, false, false, true, false).always_read);
  EXPECT_TRUE(unit(true, true, true, true, /*nulls_first=*/true).always_read);
  EXPECT_FALSE(unit(true, true, true, true, /*nulls_first=*/false).always_read);
}

// Always-read units first, then best bound first; ties keep the read's order.
TEST(ScanPlanningTest, UnitOrderIsBestBoundFirstAndStable)
{
  std::vector<sp::topk_unit> units{
    {.slot = 0, .index = 0, .always_read = false, .best = 10},
    {.slot = 0, .index = 1, .always_read = true, .best = 0},
    {.slot = 1, .index = 2, .always_read = false, .best = 30},
    {.slot = 1, .index = 3, .always_read = false, .best = 10},
    {.slot = 2, .index = 4, .always_read = true, .best = 99},
  };
  auto descending = units;
  sp::order_topk_units(descending, /*descending=*/true);
  std::vector<std::int32_t> order;
  for (auto const& unit : descending) {
    order.push_back(unit.index);
  }
  EXPECT_EQ(order, (std::vector<std::int32_t>{1, 4, 2, 0, 3}));
  auto ascending = units;
  sp::order_topk_units(ascending, /*descending=*/false);
  order.clear();
  for (auto const& unit : ascending) {
    order.push_back(unit.index);
  }
  EXPECT_EQ(order, (std::vector<std::int32_t>{1, 4, 0, 3, 2}));
}

// A unit is skipped only if its best bound is strictly worse than the threshold: ties stay.
TEST(ScanPlanningTest, SkipOnlyStrictlyWorseBounds)
{
  sp::topk_unit const bounded{.slot = 0, .index = 0, .always_read = false, .best = 10};
  EXPECT_TRUE(sp::topk_can_skip(bounded, 11, /*descending=*/true));
  EXPECT_FALSE(sp::topk_can_skip(bounded, 10, true));
  EXPECT_FALSE(sp::topk_can_skip(bounded, 9, true));
  EXPECT_TRUE(sp::topk_can_skip(bounded, 9, /*descending=*/false));
  EXPECT_FALSE(sp::topk_can_skip(bounded, 10, false));
  sp::topk_unit const always{.slot = 0, .index = 0, .always_read = true, .best = 10};
  EXPECT_FALSE(sp::topk_can_skip(always, 1'000, true));
  EXPECT_FALSE(sp::topk_can_skip(always, -1'000, false));
}

// Rounds double up to 1024 units.
TEST(ScanPlanningTest, RoundsDouble)
{
  EXPECT_EQ(sp::topk_round_units(0), 1U);
  EXPECT_EQ(sp::topk_round_units(3), 8U);
  EXPECT_EQ(sp::topk_round_units(10), 1024U);
  EXPECT_EQ(sp::topk_round_units(40), 1024U);
}

// Brute force: for random partitions, the skip rule never drops a row of the reference top-k by
// the first key (rows tied with the boundary key included), for both orders and NULL orders.
TEST(ScanPlanningTest, SkipRuleKeepsEveryTopRowAgainstBruteForce)
{
  std::uint64_t state = 12345;
  auto const random   = [&state](std::int64_t modulo) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::int64_t>((state >> 33) % static_cast<std::uint64_t>(modulo));
  };
  for (int trial = 0; trial < 300; ++trial) {
    bool const descending   = trial % 2 == 0;
    bool const nulls_before = (trial / 2) % 2 == 0;
    bool const nulls_first  = sp::nulls_rank_first(descending, nulls_before);
    auto const limit        = 1 + random(12);
    auto const num_units    = 2 + static_cast<int>(random(8));
    // Each unit: some keys, NULL encoded as nullopt.
    std::vector<std::vector<std::optional<std::int64_t>>> keys(num_units);
    std::vector<sp::topk_unit> units;
    for (int u = 0; u < num_units; ++u) {
      auto const rows = 1 + random(6);
      std::optional<std::int64_t> min, max;
      bool nulls = false;
      for (std::int64_t r = 0; r < rows; ++r) {
        if (random(5) == 0) {
          keys[u].push_back(std::nullopt);
          nulls = true;
        } else {
          auto const v = random(20) - 10;
          keys[u].push_back(v);
          min = min ? std::min(*min, v) : v;
          max = max ? std::max(*max, v) : v;
        }
      }
      units.push_back(sp::make_topk_unit(0,
                                         u,
                                         min.has_value(),
                                         min.value_or(0),
                                         max.has_value(),
                                         max.value_or(0),
                                         nulls,
                                         descending,
                                         nulls_first));
    }
    // Rank: smaller is better.
    auto const rank = [&](std::optional<std::int64_t> key) -> std::pair<int, std::int64_t> {
      if (!key) { return {nulls_first ? 0 : 2, 0}; }
      return {1, descending ? -*key : *key};
    };
    std::vector<std::pair<std::pair<int, std::int64_t>, int>> all;
    for (int u = 0; u < num_units; ++u) {
      for (auto const& key : keys[u]) {
        all.push_back({rank(key), u});
      }
    }
    std::ranges::sort(all);
    // Simulate: read units in order one by one; threshold from non-NULL keys read so far.
    auto ordered = units;
    sp::order_topk_units(ordered, descending);
    std::vector<std::int64_t> seen;
    std::vector<bool> skipped(num_units, false);
    for (auto const& unit : ordered) {
      if (static_cast<std::int64_t>(seen.size()) >= limit) {
        auto copy = seen;
        std::ranges::sort(copy);
        if (descending) { std::ranges::reverse(copy); }
        if (sp::topk_can_skip(unit, copy[limit - 1], descending)) {
          skipped[unit.index] = true;
          continue;
        }
      }
      for (auto const& key : keys[unit.index]) {
        if (key) { seen.push_back(*key); }
      }
    }
    if (static_cast<std::int64_t>(all.size()) < limit) { continue; }
    auto const boundary = all[limit - 1].first;
    for (auto const& [key_rank, unit] : all) {
      if (key_rank <= boundary) {
        EXPECT_FALSE(skipped[unit]) << "trial " << trial << " dropped a top row";
      }
    }
  }
}
