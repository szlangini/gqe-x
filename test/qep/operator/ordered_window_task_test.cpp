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
 * @file F19a: `qep::ordered_window_task` (RANK, ROW_NUMBER, LAG with the offset 1) on input sorted
 * by (partition keys, order keys), and the loud refusals of the Codex F19 design review: ties of
 * ROW_NUMBER and LAG (#1), NULL in a descending key (#2), NaN, infinities and -0.0 in DOUBLE keys
 * and LAG arguments (#7), typed empty results (#9) and several chunks with rows.
 */

#include <gqe/qep/operator/ordered_window.hpp>
#include <gqe/qep/state.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/aggregation.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using int32_column_wrapper   = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64_column_wrapper   = cudf::test::fixed_width_column_wrapper<int64_t>;
using float64_column_wrapper = cudf::test::fixed_width_column_wrapper<double>;
using strings_column_wrapper = cudf::test::strings_column_wrapper;
using days_column_wrapper =
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, cudf::timestamp_D::rep>;

cudf::data_type const i32{cudf::type_id::INT32};
cudf::data_type const i64{cudf::type_id::INT64};
cudf::data_type const f64{cudf::type_id::FLOAT64};
cudf::data_type const str{cudf::type_id::STRING};
cudf::data_type const days{cudf::type_id::TIMESTAMP_DAYS};

gqe::qep::state_container make_owned_table(std::vector<std::unique_ptr<cudf::column>> columns)
{
  return gqe::qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

template <typename... Columns>
gqe::qep::state_container table_of(Columns&&... columns)
{
  std::vector<std::unique_ptr<cudf::column>> owned;
  (owned.push_back(columns.release()), ...);
  return make_owned_table(std::move(owned));
}

}  // namespace

class QepOrderedWindowTaskTest : public gqe::test::BaseFixture {
 protected:
  QepOrderedWindowTaskTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()} {}

  gqe::qep::state_container run(gqe::qep::ordered_window_task const& task,
                                std::vector<gqe::qep::state_container_view> inputs)
  {
    auto accumulator = task.initialize(ctx_ref);
    for (auto input : inputs) {
      task.next(input, accumulator, ctx_ref);
    }
    return task.finalize(std::move(accumulator), ctx_ref);
  }

  gqe::context_reference ctx_ref;
};

TEST_F(QepOrderedWindowTaskTest, RejectsInvalidConstruction)
{
  using gqe::qep::ordered_window_task;
  auto const asc = cudf::order::ASCENDING;
  // Not RANK, ROW_NUMBER, LAG or a running SUM, MIN or MAX.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::MEAN, {0}, {1}, {asc}, 1, 1, {i32, i64}),
               std::invalid_argument);
  // No partition key.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::RANK, {}, {1}, {asc}, {}, 1, {i32, i64}),
               std::invalid_argument);
  // Keys and directions of different lengths.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::RANK, {0}, {1}, {}, {}, 1, {i32, i64}),
               std::invalid_argument);
  // ROW_NUMBER and LAG need an order key.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::ROW_NUMBER, {0}, {}, {}, {}, 1, {i32, i64}),
               std::invalid_argument);
  // LAG takes one argument, RANK none.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::LAG, {0}, {1}, {asc}, {}, 1, {i32, i64}),
               std::invalid_argument);
  EXPECT_THROW(ordered_window_task(cudf::aggregation::RANK, {0}, {1}, {asc}, 1, 1, {i32, i64}),
               std::invalid_argument);
  // Column indices out of range, kept columns beyond the input.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::RANK, {2}, {1}, {asc}, {}, 1, {i32, i64}),
               std::invalid_argument);
  EXPECT_THROW(ordered_window_task(cudf::aggregation::RANK, {0}, {1}, {asc}, {}, 3, {i32, i64}),
               std::invalid_argument);
  // FLOAT32 order keys and LAG arguments.
  cudf::data_type const f32{cudf::type_id::FLOAT32};
  EXPECT_THROW(ordered_window_task(cudf::aggregation::RANK, {0}, {1}, {asc}, {}, 1, {i32, f32}),
               std::invalid_argument);
  EXPECT_THROW(ordered_window_task(cudf::aggregation::LAG, {0}, {1}, {asc}, 2, 1, {i32, i64, f32}),
               std::invalid_argument);
}

TEST_F(QepOrderedWindowTaskTest, OutputTypesAreBigintOrTheLagArgument)
{
  using gqe::qep::ordered_window_task;
  auto const asc = cudf::order::ASCENDING;
  EXPECT_EQ(ordered_window_task(cudf::aggregation::RANK, {0}, {1}, {asc}, {}, 2, {i32, str, f64})
              .output_data_types(),
            (std::vector{i32, str, i64}));
  EXPECT_EQ(ordered_window_task(cudf::aggregation::ROW_NUMBER, {0}, {1}, {asc}, {}, 1, {i32, str})
              .output_data_types(),
            (std::vector{i32, i64}));
  EXPECT_EQ(ordered_window_task(cudf::aggregation::LAG, {0}, {1}, {asc}, 2, 1, {i64, i64, f64})
              .output_data_types(),
            (std::vector{i64, f64}));
}

/**
 * RANK: peers (equal order keys, NULLs equal) share the minimum rank, the next rank skips them; the
 * partitions restart at 1. Two order keys (a struct of them in cuDF), a NULL order key placed last.
 * Input columns: [payload, partition, key1, key2], sorted by (partition, key1, key2).
 */
TEST_F(QepOrderedWindowTaskTest, RanksPeersWithMultipleKeysAndNulls)
{
  auto input = table_of(
    int64_column_wrapper{1, 2, 3, 4, 5, 6, 7},
    int32_column_wrapper{1, 1, 1, 1, 1, 2, 2},
    strings_column_wrapper{{"a", "a", "a", "b", "", "x", "x"},
                           {true, true, true, true, false, true, true}},
    int64_column_wrapper{{10, 10, 20, 10, 0, 5, 5}, {true, true, true, true, false, true, true}});
  gqe::qep::ordered_window_task task{cudf::aggregation::RANK,
                                     {1},
                                     {2, 3},
                                     {cudf::order::ASCENDING, cudf::order::ASCENDING},
                                     std::nullopt,
                                     1,
                                     {i64, i32, str, i64}};
  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  ASSERT_EQ(table->num_columns(), 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({1, 2, 3, 4, 5, 6, 7}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), int64_column_wrapper({1, 1, 3, 4, 5, 1, 1}));
}

/** RANK with descending keys: the presorted scan needs no direction (no NULL in a DESC key). */
TEST_F(QepOrderedWindowTaskTest, RanksDescendingKeys)
{
  auto input = table_of(int32_column_wrapper{0, 0, 0, 0}, int64_column_wrapper{9, 7, 7, 1});
  gqe::qep::ordered_window_task task{
    cudf::aggregation::RANK, {0}, {1}, {cudf::order::DESCENDING}, std::nullopt, 2, {i32, i64}};
  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(2), int64_column_wrapper({1, 2, 2, 4}));
}

/** ROW_NUMBER: positions in the partition, NULL order keys counted (INCLUDE), BIGINT. */
TEST_F(QepOrderedWindowTaskTest, NumbersRowsPerPartition)
{
  auto input = table_of(int32_column_wrapper{{0, 0, 1, 1, 1}, {false, false, true, true, true}},
                        int64_column_wrapper{{1, 2, 1, 3, 0}, {true, true, true, true, false}});
  gqe::qep::ordered_window_task task{
    cudf::aggregation::ROW_NUMBER, {0}, {1}, {cudf::order::ASCENDING}, std::nullopt, 0, {i32, i64}};
  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  ASSERT_EQ(table->num_columns(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({1, 2, 1, 2, 3}));
}

/** LAG(x, 1): the previous row's argument in the partition, NULL for the first row (#10). */
TEST_F(QepOrderedWindowTaskTest, LagsByOneRowWithinPartitions)
{
  auto input =
    table_of(int32_column_wrapper{0, 0, 0, 1, 1},
             int64_column_wrapper{1, 2, 3, 1, 2},
             float64_column_wrapper{{1.5, 2.5, 0.0, 4.0, 8.0}, {true, true, false, true, true}});
  gqe::qep::ordered_window_task task{
    cudf::aggregation::LAG, {0}, {1}, {cudf::order::ASCENDING}, 2, 2, {i32, i64, f64}};
  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  ASSERT_EQ(table->num_columns(), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    table->column(2),
    float64_column_wrapper({0.0, 1.5, 2.5, 0.0, 4.0}, {false, true, true, false, true}));
}

/** LAG over DOUBLE order keys (the trading queries' ordering): finite values pass. */
TEST_F(QepOrderedWindowTaskTest, LagsOverFiniteDoubleKeys)
{
  auto input = table_of(int32_column_wrapper{0, 0, 0},
                        float64_column_wrapper{0.0, 0.5, 2.0},
                        float64_column_wrapper{10.0, 20.0, 30.0});
  gqe::qep::ordered_window_task task{
    cudf::aggregation::LAG, {0}, {1}, {cudf::order::ASCENDING}, 2, 0, {i32, f64, f64}};
  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0),
                                 float64_column_wrapper({0.0, 10.0, 20.0}, {false, true, true}));
}

/** #1: ROW_NUMBER and LAG of peers have no defined order: a tie fails loudly; RANK allows it. */
TEST_F(QepOrderedWindowTaskTest, RefusesTiesOfRowNumberAndLag)
{
  auto make_input = [] {
    return table_of(int32_column_wrapper{0, 0, 1},
                    int64_column_wrapper{{5, 5, 5}},
                    float64_column_wrapper{1.0, 2.0, 3.0});
  };
  auto const asc = cudf::order::ASCENDING;
  auto first     = make_input();
  gqe::qep::ordered_window_task row_number{
    cudf::aggregation::ROW_NUMBER, {0}, {1}, {asc}, std::nullopt, 0, {i32, i64, f64}};
  EXPECT_THROW(std::ignore = run(row_number, {first}), std::invalid_argument);
  auto second = make_input();
  gqe::qep::ordered_window_task lag{cudf::aggregation::LAG, {0}, {1}, {asc}, 2, 0, {i32, i64, f64}};
  EXPECT_THROW(std::ignore = run(lag, {second}), std::invalid_argument);
  auto third = make_input();
  gqe::qep::ordered_window_task rank{
    cudf::aggregation::RANK, {0}, {1}, {asc}, std::nullopt, 0, {i32, i64, f64}};
  auto result = run(rank, {third});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({1, 1, 1}));
}

/** #2: a descending key with NULL fails (DataFusion writes DESC as DESC NULLS FIRST). */
TEST_F(QepOrderedWindowTaskTest, RefusesNullsInDescendingKeys)
{
  auto input = table_of(int32_column_wrapper{0, 0}, int64_column_wrapper{{0, 3}, {false, true}});
  gqe::qep::ordered_window_task task{
    cudf::aggregation::RANK, {0}, {1}, {cudf::order::DESCENDING}, std::nullopt, 0, {i32, i64}};
  EXPECT_THROW(std::ignore = run(task, {input}), std::invalid_argument);
}

/** #7: NaN, infinities and -0.0 in a DOUBLE order key or LAG argument fail on the device. */
TEST_F(QepOrderedWindowTaskTest, RefusesNonFiniteAndNegativeZeroDoubles)
{
  auto const asc = cudf::order::ASCENDING;
  for (double const bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           -0.0}) {
    SCOPED_TRACE(bad);
    auto key_input = table_of(int32_column_wrapper{0, 0},
                              float64_column_wrapper{1.0, bad},
                              float64_column_wrapper{1.0, 2.0});
    gqe::qep::ordered_window_task key_task{
      cudf::aggregation::LAG, {0}, {1}, {asc}, 2, 0, {i32, f64, f64}};
    EXPECT_THROW(std::ignore = run(key_task, {key_input}), std::domain_error);

    auto argument_input = table_of(
      int32_column_wrapper{0, 0}, int64_column_wrapper{1, 2}, float64_column_wrapper{bad, 2.0});
    gqe::qep::ordered_window_task argument_task{
      cudf::aggregation::LAG, {0}, {1}, {asc}, 2, 0, {i32, i64, f64}};
    EXPECT_THROW(std::ignore = run(argument_task, {argument_input}), std::domain_error);
  }
  // NULL is no violation.
  auto null_input = table_of(int32_column_wrapper{0, 0},
                             int64_column_wrapper{1, 2},
                             float64_column_wrapper{{0.0, 2.0}, {false, true}});
  gqe::qep::ordered_window_task null_task{
    cudf::aggregation::LAG, {0}, {1}, {asc}, 2, 0, {i32, i64, f64}};
  EXPECT_NO_THROW(std::ignore = run(null_task, {null_input}));
}

/** #9: no input, or only empty chunks, gives a typed empty result. */
TEST_F(QepOrderedWindowTaskTest, EmptyInputGivesTypedEmptyResult)
{
  gqe::qep::ordered_window_task task{
    cudf::aggregation::LAG, {0}, {1}, {cudf::order::ASCENDING}, 2, 2, {i32, i64, f64}};
  for (bool const with_chunk : {false, true}) {
    SCOPED_TRACE(with_chunk);
    auto empty = table_of(int32_column_wrapper{}, int64_column_wrapper{}, float64_column_wrapper{});
    std::vector<gqe::qep::state_container_view> inputs;
    if (with_chunk) { inputs.push_back(empty); }
    auto result = run(task, inputs);
    auto table  = gqe::qep::to_table_view(result);
    ASSERT_TRUE(table.has_value());
    ASSERT_EQ(table->num_columns(), 3);
    EXPECT_EQ(table->num_rows(), 0);
    EXPECT_EQ(table->column(0).type(), i32);
    EXPECT_EQ(table->column(1).type(), i64);
    EXPECT_EQ(table->column(2).type(), f64);
  }
}

/** Several chunks with rows have no common order: fail loudly. Empty chunks around one pass. */
TEST_F(QepOrderedWindowTaskTest, RefusesSeveralChunksWithRows)
{
  gqe::qep::ordered_window_task task{
    cudf::aggregation::ROW_NUMBER, {0}, {1}, {cudf::order::ASCENDING}, std::nullopt, 2, {i32, i64}};
  auto first  = table_of(int32_column_wrapper{0}, int64_column_wrapper{1});
  auto second = table_of(int32_column_wrapper{0}, int64_column_wrapper{2});
  EXPECT_THROW(std::ignore = run(task, {first, second}), std::logic_error);

  auto before = table_of(int32_column_wrapper{}, int64_column_wrapper{});
  auto rows   = table_of(int32_column_wrapper{0, 0}, int64_column_wrapper{1, 2});
  auto after  = table_of(int32_column_wrapper{}, int64_column_wrapper{});
  auto result = run(task, {before, rows, after});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(2), int64_column_wrapper({1, 2}));
}

/** Input that is not a regular table of the declared types is refused in `next`. */
TEST_F(QepOrderedWindowTaskTest, RejectsMalformedInput)
{
  gqe::qep::ordered_window_task task{
    cudf::aggregation::RANK, {0}, {1}, {cudf::order::ASCENDING}, std::nullopt, 2, {i32, i64}};
  auto accumulator = task.initialize(ctx_ref);
  auto wrong_count = table_of(int32_column_wrapper{0});
  EXPECT_THROW(task.next(wrong_count, accumulator, ctx_ref), std::logic_error);
  auto wrong_type = table_of(int64_column_wrapper{0}, int64_column_wrapper{1});
  EXPECT_THROW(task.next(wrong_type, accumulator, ctx_ref), std::logic_error);
}

/**
 * F34: running SUM, MIN and MAX (`ROWS/RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` with
 * unique keys) as one presorted grouped scan. Three partitions (a NULL partition key first, as the
 * merge sort places it), NULL arguments carried forward, an all-NULL prefix and an all-NULL
 * partition (NULL until the first value, as in DuckDB 1.5.6: `$SP/f34/oracle/oracle.py`'s nums).
 * Input columns: [partition, order key, INTEGER value, DATE value].
 */
TEST_F(QepOrderedWindowTaskTest, RunningSumMinMaxCarryForwardWithinPartitions)
{
  auto const make_input = [] {
    return table_of(
      int32_column_wrapper{{0, 0, 1, 1, 1, 1, 2}, {false, false, true, true, true, true, true}},
      int64_column_wrapper{1, 2, 1, 2, 3, 4, 1},
      int32_column_wrapper{{7, 0, 0, 5, 0, -3, 0}, {true, false, false, true, false, true, false}},
      days_column_wrapper{{10959, 0, 0, 10958, 10957, 0, 0},
                          {true, false, false, true, true, false, false}});
  };
  auto const asc = cudf::order::ASCENDING;
  std::vector<cudf::data_type> const types{i32, i64, i32, days};

  auto sum_input = make_input();
  gqe::qep::ordered_window_task sum{cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 2, types};
  auto sum_result = run(sum, {sum_input});
  auto sum_table  = gqe::qep::to_table_view(sum_result);
  ASSERT_TRUE(sum_table.has_value());
  ASSERT_EQ(sum_table->num_columns(), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    sum_table->column(2),
    int64_column_wrapper({7, 7, 0, 5, 5, 2, 0}, {true, true, false, true, true, true, false}));

  auto max_input = make_input();
  gqe::qep::ordered_window_task max{cudf::aggregation::MAX, {0}, {1}, {asc}, 2, 2, types};
  auto max_result = run(max, {max_input});
  auto max_table  = gqe::qep::to_table_view(max_result);
  ASSERT_TRUE(max_table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    max_table->column(2),
    int32_column_wrapper({7, 7, 0, 5, 5, 5, 0}, {true, true, false, true, true, true, false}));

  auto min_input = make_input();
  gqe::qep::ordered_window_task min{cudf::aggregation::MIN, {0}, {1}, {asc}, 3, 2, types};
  auto min_result = run(min, {min_input});
  auto min_table  = gqe::qep::to_table_view(min_result);
  ASSERT_TRUE(min_table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(min_table->column(2),
                                 days_column_wrapper({10959, 10959, 0, 10958, 10957, 10957, 0},
                                                     {true, true, false, true, true, true, false}));

  // Without NULL arguments the result has no NULL (no mask rebuilt).
  auto dense_input = table_of(
    int32_column_wrapper{0, 0, 0}, int64_column_wrapper{1, 2, 3}, int64_column_wrapper{4, -9, 6});
  gqe::qep::ordered_window_task dense_sum{
    cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 0, {i32, i64, i64}};
  auto dense_result = run(dense_sum, {dense_input});
  auto dense_table  = gqe::qep::to_table_view(dense_result);
  ASSERT_TRUE(dense_table.has_value());
  ASSERT_EQ(dense_table->num_columns(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(dense_table->column(0), int64_column_wrapper({4, -5, 1}));
  EXPECT_EQ(dense_table->column(0).null_count(), 0);
}

/**
 * F34: a running SUM of integers is BIGINT (DuckDB's HUGEINT within the BIGINT range): INTEGER
 * values widen without wrapping, and a prefix sum outside BIGINT fails loudly (class B,
 * KNOWN-GQE-LIMITS), also when a later prefix would return into the range.
 */
TEST_F(QepOrderedWindowTaskTest, RunningSumWidensAndFailsOutsideBigint)
{
  auto const asc = cudf::order::ASCENDING;
  auto wide      = table_of(int32_column_wrapper{0, 0, 0},
                       int64_column_wrapper{1, 2, 3},
                       int32_column_wrapper{std::numeric_limits<int32_t>::max(),
                                            std::numeric_limits<int32_t>::max(),
                                            std::numeric_limits<int32_t>::min()});
  gqe::qep::ordered_window_task wide_sum{
    cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 0, {i32, i64, i32}};
  auto wide_result = run(wide_sum, {wide});
  auto wide_table  = gqe::qep::to_table_view(wide_result);
  ASSERT_TRUE(wide_table.has_value());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(wide_table->column(0),
                                 int64_column_wrapper({int64_t{2147483647}, int64_t{4294967294}, int64_t{2147483646}}));

  for (int64_t const sign : {int64_t{1}, int64_t{-1}}) {
    SCOPED_TRACE(sign);
    auto const extreme = sign > 0 ? std::numeric_limits<int64_t>::max()
                                  : std::numeric_limits<int64_t>::min();
    auto overflow      = table_of(int32_column_wrapper{0, 0, 0},
                             int64_column_wrapper{1, 2, 3},
                             int64_column_wrapper{extreme, sign, -sign});
    gqe::qep::ordered_window_task overflow_sum{
      cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 0, {i32, i64, i64}};
    EXPECT_THROW(std::ignore = run(overflow_sum, {overflow}), std::overflow_error);
  }
}

/** F34: running windows of peers have no defined order: ties fail loudly, as for ROW_NUMBER. */
TEST_F(QepOrderedWindowTaskTest, RunningWindowsRefuseTies)
{
  auto const asc = cudf::order::ASCENDING;
  for (auto const kind : {cudf::aggregation::SUM, cudf::aggregation::MIN, cudf::aggregation::MAX}) {
    SCOPED_TRACE(static_cast<int>(kind));
    auto input = table_of(
      int32_column_wrapper{0, 0, 1}, int64_column_wrapper{5, 5, 5}, int64_column_wrapper{1, 2, 3});
    gqe::qep::ordered_window_task task{kind, {0}, {1}, {asc}, 2, 0, {i32, i64, i64}};
    try {
      std::ignore = run(task, {input});
      ADD_FAILURE() << "a tie was accepted";
    } catch (std::invalid_argument const& error) {
      EXPECT_NE(std::string(error.what()).find("need unique (PARTITION BY, ORDER BY) values"),
                std::string::npos)
        << error.what();
    }
  }
}

/** F34: SUM is BIGINT, MIN and MAX have the argument's type; empty input is typed. */
TEST_F(QepOrderedWindowTaskTest, RunningWindowOutputTypes)
{
  using gqe::qep::ordered_window_task;
  auto const asc = cudf::order::ASCENDING;
  EXPECT_EQ(ordered_window_task(cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 2, {i32, i64, i32})
              .output_data_types(),
            (std::vector{i32, i64, i64}));
  EXPECT_EQ(ordered_window_task(cudf::aggregation::MAX, {0}, {1}, {asc}, 2, 1, {i32, i64, days})
              .output_data_types(),
            (std::vector{i32, days}));
  EXPECT_EQ(ordered_window_task(cudf::aggregation::MIN, {0}, {1}, {asc}, 2, 0, {i32, i64, i32})
              .output_data_types(),
            (std::vector{i32}));

  ordered_window_task sum{cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 2, {i32, i64, i32}};
  auto empty  = table_of(int32_column_wrapper{}, int64_column_wrapper{}, int32_column_wrapper{});
  auto result = run(sum, {empty});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  ASSERT_EQ(table->num_columns(), 3);
  EXPECT_EQ(table->num_rows(), 0);
  EXPECT_EQ(table->column(2).type(), i64);
}

/**
 * F34: running SUM only of integers, MIN and MAX only of integers, DATE and TIMESTAMP (decision
 * (b): no DOUBLE, DECIMAL or string), each with exactly one argument and an order key.
 */
TEST_F(QepOrderedWindowTaskTest, RunningWindowsRejectOtherArguments)
{
  using gqe::qep::ordered_window_task;
  auto const asc = cudf::order::ASCENDING;
  cudf::data_type const dec64{cudf::type_id::DECIMAL64, -2};
  cudf::data_type const ts_us{cudf::type_id::TIMESTAMP_MICROSECONDS};
  for (auto const kind : {cudf::aggregation::SUM, cudf::aggregation::MIN, cudf::aggregation::MAX}) {
    SCOPED_TRACE(static_cast<int>(kind));
    for (auto const type : {f64, dec64, str}) {
      EXPECT_THROW(ordered_window_task(kind, {0}, {1}, {asc}, 2, 0, {i32, i64, type}),
                   std::invalid_argument);
    }
    // No argument; no order key.
    EXPECT_THROW(ordered_window_task(kind, {0}, {1}, {asc}, {}, 0, {i32, i64, i64}),
                 std::invalid_argument);
    EXPECT_THROW(ordered_window_task(kind, {0}, {}, {}, 2, 0, {i32, i64, i64}),
                 std::invalid_argument);
  }
  // SUM of a DATE or TIMESTAMP is no sum; MIN and MAX of them are.
  EXPECT_THROW(ordered_window_task(cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 0, {i32, i64, days}),
               std::invalid_argument);
  EXPECT_THROW(
    ordered_window_task(cudf::aggregation::SUM, {0}, {1}, {asc}, 2, 0, {i32, i64, ts_us}),
    std::invalid_argument);
  EXPECT_NO_THROW(
    ordered_window_task(cudf::aggregation::MAX, {0}, {1}, {asc}, 2, 0, {i32, i64, ts_us}));
}
