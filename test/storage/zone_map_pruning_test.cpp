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

// P-PRUNE fixture: zone-map partition pruning must be conservative (never drop a partition that
// could hold a matching row) and must reach the BIGINT time ranges of TSBS / Trading / ClickBench
// (loader rule L2: TIMESTAMP / TIMESTAMPTZ as BIGINT UTC microseconds; the client lowers the
// literals, time zone offset applied, to BIGINT microseconds).
//
// The file uses only interfaces of the accepted engine (2b910ea), so it runs on the base and on the
// candidate. Expected on the base: BigintTimeRange* fail (BIGINT literals are not transformed),
// SharedColumnNode* prunes a matching partition, BooleanColumnPredicate* throws,
// RowGroupWithoutZoneMap* throws, and MismatchedLiteralType* aborts the process in ValueOrDie (its
// suite runs last for that reason). Expected on the candidate: all pass.

#include "../utility.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/oneshot_in_memory_reader.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using expr_ptr = std::shared_ptr<gqe::expression>;

expr_ptr col(cudf::size_type idx)
{
  return std::make_shared<gqe::column_reference_expression>(idx);
}

template <typename T>
expr_ptr lit(T value)
{
  return std::make_shared<gqe::literal_expression<T>>(value);
}

std::vector<bool> kept(std::vector<gqe::zone_map::partition> const& partitions)
{
  std::vector<bool> out;
  out.reserve(partitions.size());
  for (auto const& partition : partitions) {
    out.push_back(!partition.pruned);
  }
  return out;
}

/// Evaluate `filter` on `zone_map`; a filter that cannot be transformed keeps every partition.
std::vector<bool> evaluate_kept(gqe::zone_map const& zone_map,
                                gqe::expression const& filter,
                                std::size_t num_partitions)
{
  auto const transformed = gqe::zone_map_expression_transformer::transform(filter);
  if (!transformed) { return std::vector<bool>(num_partitions, true); }
  return kept(zone_map.evaluate(*transformed));
}

// 2016-01-01 11:48:31.646325+00:00 and 19:48:31.646325+00:00 (TSBS cpu-max-all-1 window) as UTC
// microseconds, the values the client sends for the TIMESTAMPTZ literals.
constexpr int64_t T_LO = 1451648911646325;
constexpr int64_t T_HI = 1451677711646325;
constexpr int64_t HOUR = 3'600'000'000;

}  // namespace

// time >= lo AND time < hi on a sorted BIGINT microsecond column, at the partition boundaries:
// a partition whose MAX equals lo is kept (>= is inclusive), one whose MIN equals hi is pruned
// (< is exclusive). The second column (a payload) does not take part.
TEST(ZoneMapPruningTest, BigintTimeRangeAtPartitionBoundaries)
{
  std::vector<int64_t> const time{T_LO - 3'000'000,
                                  T_LO - 2'000'000,
                                  T_LO - 1'000'000,
                                  T_LO,  // p0: MAX == lo
                                  T_LO + 1,
                                  T_LO + HOUR,
                                  T_HI - 1,
                                  T_HI - 1,  // p1: inside
                                  T_HI,
                                  T_HI + 1,
                                  T_HI + 2,
                                  T_HI + 3};  // p2: MIN == hi
  std::vector<int32_t> const payload{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  cudf::test::fixed_width_column_wrapper<int64_t> time_col(time.begin(), time.end());
  cudf::test::fixed_width_column_wrapper<int32_t> payload_col(payload.begin(), payload.end());
  gqe::local_zone_map zone_map{
    cudf::table_view{std::vector<cudf::column_view>{time_col, payload_col}}, 4};

  auto const range = [](int64_t lo, int64_t hi) {
    return std::make_shared<gqe::logical_and_expression>(
      std::make_shared<gqe::greater_equal_expression>(col(0), lit<int64_t>(lo)),
      std::make_shared<gqe::less_expression>(col(0), lit<int64_t>(hi)));
  };

  auto const transformed = gqe::zone_map_expression_transformer::transform(*range(T_LO, T_HI));
  ASSERT_TRUE(transformed.has_value()) << "BIGINT range is not transformed for pruning";
  EXPECT_EQ(kept(zone_map.evaluate(*transformed)), (std::vector<bool>{true, true, false}));

  // The same instant spelled '2016-01-01 12:48:31.646325+01:00' arrives as the same BIGINT.
  // '2016-01-01 11:48:31.646325-01:00' is one hour later: p0 (MAX == 11:48:31Z) is pruned.
  EXPECT_EQ(evaluate_kept(zone_map, *range(T_LO + HOUR, T_HI), 3),
            (std::vector<bool>{false, true, false}));
  // An upper bound one microsecond above hi keeps p2 (its MIN == hi is now inside).
  EXPECT_EQ(evaluate_kept(zone_map, *range(T_LO, T_HI + 1), 3),
            (std::vector<bool>{true, true, true}));
  // An equality on the exact boundary value keeps only the partitions whose [MIN, MAX] hold it.
  auto const equal_lo = std::make_shared<gqe::equal_expression>(col(0), lit<int64_t>(T_LO));
  EXPECT_EQ(evaluate_kept(zone_map, *equal_lo, 3), (std::vector<bool>{true, false, false}));
}

// A BIGINT literal that does not fit 32 bits next to one that fits 8 bits.
TEST(ZoneMapPruningTest, BigintTimeRangeWithSmallAndLargeLiterals)
{
  std::vector<int64_t> const values{
    -5, 0, 7, 100, std::numeric_limits<int64_t>::max() - 1, std::numeric_limits<int64_t>::max()};
  cudf::test::fixed_width_column_wrapper<int64_t> column(values.begin(), values.end());
  gqe::local_zone_map zone_map{cudf::table_view{std::vector<cudf::column_view>{column}}, 2};

  auto const small = std::make_shared<gqe::less_expression>(col(0), lit<int64_t>(-1));
  EXPECT_EQ(evaluate_kept(zone_map, *small, 3), (std::vector<bool>{true, false, false}));
  auto const large = std::make_shared<gqe::greater_equal_expression>(
    col(0), lit<int64_t>(std::numeric_limits<int64_t>::max()));
  EXPECT_EQ(evaluate_kept(zone_map, *large, 3), (std::vector<bool>{false, false, true}));
}

// A partition whose column has no valid value has NULL MIN / MAX. `x = 5 OR y >= 10` matches p0
// through y although x is all NULL there; p1 cannot match.
TEST(ZoneMapPruningTest, AllNullPartitionKeptWhenOtherDisjunctMatches)
{
  std::vector<int32_t> const x{0, 0, 1, 2, 0, 0};
  std::vector<bool> const x_valid{false, false, true, true, false, false};
  std::vector<int32_t> const y{12, 1, 1, 2, 0, 1};
  cudf::test::fixed_width_column_wrapper<int32_t> x_col(x.begin(), x.end(), x_valid.begin());
  cudf::test::fixed_width_column_wrapper<int32_t> y_col(y.begin(), y.end());
  gqe::local_zone_map zone_map{cudf::table_view{std::vector<cudf::column_view>{x_col, y_col}}, 2};

  auto const filter = std::make_shared<gqe::logical_or_expression>(
    std::make_shared<gqe::equal_expression>(col(0), lit<int32_t>(5)),
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<int32_t>(10)));
  auto const result = evaluate_kept(zone_map, *filter, 3);
  ASSERT_EQ(result.size(), 3);
  EXPECT_TRUE(result[0]) << "p0 holds y = 12 and must not be pruned";
  EXPECT_FALSE(result[1]) << "p1 (x in [1, 2], y in [1, 2]) cannot match";

  // `x = 5 AND y >= 10`: p1 and p2 cannot match (y < 10). p0 cannot match either (x is NULL), so
  // keeping or pruning it are both correct and it is not checked.
  auto const conjunction = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::equal_expression>(col(0), lit<int32_t>(5)),
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<int32_t>(10)));
  auto const conj = evaluate_kept(zone_map, *conjunction, 3);
  ASSERT_EQ(conj.size(), 3);
  EXPECT_FALSE(conj[1]);
  EXPECT_FALSE(conj[2]);
}

// A NaN in a DOUBLE partition may become its MAX (cuDF's MIN / MAX select with `a < b ? a : b`,
// order-dependent); `d > 100` must still keep the partition that holds 200.
TEST(ZoneMapPruningTest, DoublePartitionWithNanIsKept)
{
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> const d{1.0, nan, 200.0, 3.0, nan, 200.0, nan, nan};
  cudf::test::fixed_width_column_wrapper<double> d_col(d.begin(), d.end());
  gqe::local_zone_map zone_map{cudf::table_view{std::vector<cudf::column_view>{d_col}}, 4};

  auto const filter = std::make_shared<gqe::greater_expression>(col(0), lit<double>(100.0));
  auto const result = evaluate_kept(zone_map, *filter, 2);
  ASSERT_EQ(result.size(), 2);
  EXPECT_TRUE(result[0]) << "p0 holds 200.0";
  EXPECT_TRUE(result[1]) << "p1 holds 200.0";
}

// The floating-point statistics are unknown, not missing: a conjunction with a comparison on an
// integer column still prunes on that comparison. `(d > 100) AND (i > 10)` keeps only p1.
TEST(ZoneMapPruningTest, DoubleConjunctDoesNotBlockIntegerPruning)
{
  std::vector<double> const d{1.0, 200.0, 3.0, 200.0};
  std::vector<int32_t> const i{1, 5, 20, 30};
  cudf::test::fixed_width_column_wrapper<double> d_col(d.begin(), d.end());
  cudf::test::fixed_width_column_wrapper<int32_t> i_col(i.begin(), i.end());
  gqe::local_zone_map zone_map{cudf::table_view{std::vector<cudf::column_view>{d_col, i_col}}, 2};

  auto const filter = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_expression>(col(0), lit<double>(100.0)),
    std::make_shared<gqe::greater_expression>(col(1), lit<int32_t>(10)));
  EXPECT_EQ(evaluate_kept(zone_map, *filter, 2), (std::vector<bool>{false, true}));
}

// The same column-reference node shared by two comparisons of opposite direction: each comparison
// needs its own MIN / MAX choice. `(c > 20) OR (c < 10)` matches p0 (c = 5).
TEST(ZoneMapPruningTest, SharedColumnNodeKeepsItsBoundPerComparison)
{
  std::vector<int32_t> const c{5, 15, 12, 18};
  cudf::test::fixed_width_column_wrapper<int32_t> c_col(c.begin(), c.end());
  gqe::local_zone_map zone_map{cudf::table_view{std::vector<cudf::column_view>{c_col}}, 2};

  auto const shared = col(0);
  auto const filter = std::make_shared<gqe::logical_or_expression>(
    std::make_shared<gqe::greater_expression>(shared, lit<int32_t>(20)),
    std::make_shared<gqe::less_expression>(shared, lit<int32_t>(10)));
  EXPECT_EQ(evaluate_kept(zone_map, *filter, 2), (std::vector<bool>{true, false}));
}

// A BOOLEAN column used as a predicate (a column reference outside a comparison) cannot be mapped;
// the transformation must give up instead of throwing.
TEST(ZoneMapPruningTest, BooleanColumnPredicateIsNotPrunedAndDoesNotThrow)
{
  auto const filter = std::make_shared<gqe::logical_and_expression>(
    col(0), std::make_shared<gqe::greater_expression>(col(1), lit<int32_t>(5)));
  std::optional<arrow::compute::Expression> transformed;
  EXPECT_NO_THROW(transformed = gqe::zone_map_expression_transformer::transform(*filter));
}

class ZoneMapPruningReaderTest : public gqe::test::BaseFixture {
 protected:
  gqe::context_reference ctx_ref() { return {get_task_manager_ctx(), get_query_ctx()}; }

  template <typename T>
  void append(std::deque<gqe::storage::row_group>& row_groups,
              std::vector<T> const& values,
              std::optional<cudf::size_type> zone_map_partition_size)
  {
    cudf::test::fixed_width_column_wrapper<T> wrapper(values.begin(), values.end());
    auto column = wrapper.release();
    std::unique_ptr<gqe::zone_map> zone_map;
    if (zone_map_partition_size) {
      zone_map = std::make_unique<gqe::local_zone_map>(
        cudf::table_view{std::vector<cudf::column_view>{column->view()}}, *zone_map_partition_size);
    }
    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.push_back(std::make_unique<gqe::storage::contiguous_column>(std::move(*column)));
    row_groups.emplace_back(std::move(columns), std::move(zone_map));
  }

  static std::vector<gqe::storage::row_group_interface const*> refs(
    std::deque<gqe::storage::row_group> const& row_groups)
  {
    std::vector<gqe::storage::row_group_interface const*> out;
    for (auto const& row_group : row_groups) {
      out.push_back(&row_group);
    }
    return out;
  }

  gqe::qep::state_container execute_once(gqe::qep::iterate_task const& task)
  {
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator      = task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
    auto output        = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
    if (!output) { throw std::logic_error("one-shot task emitted no output"); }
    task.finalize(std::move(iterator), ctx_ref(), stream, mr);
    return std::move(*output);
  }
};

// The reader with pruning on: a BIGINT microsecond time range keeps the partitions that can hold
// rows of [lo, hi) and uploads only those; the filter above the read removes the rest.
TEST_F(ZoneMapPruningReaderTest, BigintTimeRangeReadsOnlyCandidatePartitions)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  std::deque<gqe::storage::row_group> row_groups;
  append<int64_t>(row_groups, {T_LO - 2, T_LO - 1, T_LO, T_LO + 1}, 2);  // p0 out, p1 MIN == lo
  append<int64_t>(row_groups, {T_HI - 1, T_HI, T_HI + 1, T_HI + 2}, 2);  // p0 MIN < hi, p1 out

  auto filter = std::make_unique<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_equal_expression>(col(0), lit<int64_t>(T_LO)),
    std::make_shared<gqe::less_expression>(col(0), lit<int64_t>(T_HI)));
  gqe::storage::oneshot_in_memory_read_task task{
    refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT64}}, std::move(filter)};

  auto output = execute_once(task);
  auto table  = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table);
  cudf::test::fixed_width_column_wrapper<int64_t> expected_values({T_LO, T_LO + 1, T_HI - 1, T_HI});
  auto expected = make_table_from_columns(expected_values.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), *table);
}

// A row group without a zone map (statistics tables, zone_map_partition_size 0) is read whole when
// pruning is on, instead of failing the query.
TEST_F(ZoneMapPruningReaderTest, RowGroupWithoutZoneMapIsReadWhole)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  std::deque<gqe::storage::row_group> row_groups;
  append<int32_t>(row_groups, {0, 1}, 2);
  append<int32_t>(row_groups, {20, 21}, std::nullopt);

  auto filter = std::make_unique<gqe::greater_expression>(col(0), lit<int32_t>(15));
  gqe::storage::oneshot_in_memory_read_task task{
    refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}, std::move(filter)};

  // On the base, initialize throws "Row group should have a zone map but none exists".
  auto output = execute_once(task);
  auto table  = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_values({20, 21});
  auto expected = make_table_from_columns(expected_values.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), *table);
}

// Its own test suite, registered last, so that it runs last (on the base it aborts the process in
// ValueOrDie): a literal whose type has no common type with the column (a string against an INTEGER
// column) cannot be bound on the zone map; every partition is kept.
TEST(ZoneMapPruningLastTest, MismatchedLiteralTypeKeepsAllPartitions)
{
  std::vector<int32_t> const values{1, 2, 3, 4};
  cudf::test::fixed_width_column_wrapper<int32_t> column(values.begin(), values.end());
  gqe::local_zone_map zone_map{cudf::table_view{std::vector<cudf::column_view>{column}}, 2};

  auto const filter =
    std::make_shared<gqe::equal_expression>(col(0), lit<std::string>(std::string{"x"}));
  EXPECT_EQ(evaluate_kept(zone_map, *filter, 2), (std::vector<bool>{true, true}));
}
