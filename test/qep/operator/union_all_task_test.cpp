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

#include <gqe/qep/operator/union_all.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/table/table.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using int32_column_wrapper  = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64_column_wrapper  = cudf::test::fixed_width_column_wrapper<int64_t>;
using string_column_wrapper = cudf::test::strings_column_wrapper;

cudf::data_type int32_type() { return cudf::data_type{cudf::type_id::INT32}; }
cudf::data_type int64_type() { return cudf::data_type{cudf::type_id::INT64}; }
cudf::data_type string_type() { return cudf::data_type{cudf::type_id::STRING}; }

/** @brief A plain two-column (INT64, STRING) state container. */
gqe::qep::state_container plain(int64_column_wrapper keys, string_column_wrapper names)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(keys.release());
  columns.push_back(names.release());
  return gqe::qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

/** @brief Horizontal concatenation, as the executor builds an iterate task's input. */
gqe::qep::state_container concat(std::vector<gqe::qep::state_container> parts)
{
  gqe::qep::state_container out;
  for (auto& part : parts) {
    out.insert(out.end(), part.begin(), part.end());
  }
  return out;
}

class UnionAllTaskTest : public gqe::test::BaseFixture {
 protected:
  UnionAllTaskTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()} {}

  std::vector<gqe::qep::state_container> run(gqe::qep::union_all_task const& task,
                                             gqe::qep::state_container const& input)
  {
    auto iterator = task.initialize(input, ctx_ref);
    std::vector<gqe::qep::state_container> output;
    while (auto chunk = task.next(iterator, ctx_ref)) {
      output.push_back(std::move(*chunk));
    }
    task.finalize(std::move(iterator), ctx_ref);
    return output;
  }

  gqe::context_reference ctx_ref;
};

/** Rows of every input, input by input, with NULLs, strings and an empty input. */
TEST_F(UnionAllTaskTest, EmitsEachInputInOrderWithNullsAndEmptyInputs)
{
  gqe::qep::union_all_task task{3, {0, 1, 2}, {int64_type(), string_type()}};
  auto const input =
    concat({plain(int64_column_wrapper({1, 2}, {true, false}), string_column_wrapper({"a", "b"})),
            plain(int64_column_wrapper{}, string_column_wrapper{}),
            plain(int64_column_wrapper({3, 3, 4}),
                  string_column_wrapper({"c", "", "d"}, {true, false, true}))});
  auto const chunks = run(task, input);

  ASSERT_EQ(chunks.size(), 3);
  auto const first  = *gqe::qep::to_table_view(chunks[0]);
  auto const empty  = *gqe::qep::to_table_view(chunks[1]);
  auto const second = *gqe::qep::to_table_view(chunks[2]);
  EXPECT_EQ(first.num_rows(), 2);
  EXPECT_EQ(empty.num_rows(), 0);
  EXPECT_EQ(empty.num_columns(), 2);
  EXPECT_EQ(second.num_rows(), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(first.column(0), int64_column_wrapper({1, 2}, {true, false}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(first.column(1), string_column_wrapper({"a", "b"}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(second.column(0), int64_column_wrapper({3, 3, 4}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(second.column(1),
                                 string_column_wrapper({"c", "", "d"}, {true, false, true}));
  // Shared, not copied: the chunk's slots are the input's.
  EXPECT_EQ(chunks[0][0].get(), input[0].get());
  EXPECT_EQ(chunks[2][1].get(), input[5].get());
}

/** A predecessor named twice (a shared subplan) is emitted twice; duplicates are kept. */
TEST_F(UnionAllTaskTest, RepeatedPredecessorIsEmittedPerOccurrence)
{
  gqe::qep::union_all_task task{2, {0, 1, 0}, {int64_type(), string_type()}};
  auto const input  = concat({plain(int64_column_wrapper{7}, string_column_wrapper{"x"}),
                              plain(int64_column_wrapper{8, 9}, string_column_wrapper{"y", "z"})});
  auto const chunks = run(task, input);

  ASSERT_EQ(chunks.size(), 3);
  EXPECT_EQ(gqe::qep::get_row_count(chunks[0]), 1);
  EXPECT_EQ(gqe::qep::get_row_count(chunks[1]), 2);
  EXPECT_EQ(gqe::qep::get_row_count(chunks[2]), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gqe::qep::to_table_view(chunks[2])->column(0),
                                 int64_column_wrapper({7}));
}

/** Count-only inputs (no columns, e.g. COUNT(*) over the union) keep every row count. */
TEST_F(UnionAllTaskTest, CountOnlyInputsEmitTheirRowCounts)
{
  gqe::qep::union_all_task task{3, {0, 1, 2}, {}};
  auto const input  = concat({gqe::qep::make_row_count_container(15000),
                              gqe::qep::make_row_count_container(0),
                              gqe::qep::make_row_count_container(1500)});
  auto const chunks = run(task, input);

  ASSERT_EQ(chunks.size(), 3);
  EXPECT_EQ(gqe::qep::try_row_count(chunks[0]), 15000);
  EXPECT_EQ(gqe::qep::try_row_count(chunks[1]), 0);
  EXPECT_EQ(gqe::qep::try_row_count(chunks[2]), 1500);
}

/** Wrong slot counts, mistyped, count-only or extra slots are rejected, never reinterpreted. */
TEST_F(UnionAllTaskTest, RejectsInputsOfAnotherShape)
{
  gqe::qep::union_all_task task{2, {0, 1}, {int64_type(), string_type()}};
  // One input missing.
  EXPECT_THROW(std::ignore = task.initialize(
                 plain(int64_column_wrapper{1}, string_column_wrapper{"a"}), ctx_ref),
               std::logic_error);
  // A column of another type (INT32 instead of INT64).
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int32_column_wrapper{1}.release());
  columns.push_back(string_column_wrapper{"a"}.release());
  auto mistyped = gqe::qep::state_container_builder()
                    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
                    .build();
  EXPECT_THROW(
    std::ignore = task.initialize(
      concat({plain(int64_column_wrapper{1}, string_column_wrapper{"a"}), std::move(mistyped)}),
      ctx_ref),
    std::logic_error);
  // A row count where a table belongs: the slot count matches, the shape does not.
  EXPECT_THROW(std::ignore =
                 task.initialize(concat({gqe::qep::make_row_count_container(1),
                                         plain(int64_column_wrapper{1}, string_column_wrapper{"a"}),
                                         gqe::qep::make_row_count_container(1)}),
                                 ctx_ref),
               std::logic_error);
  // Count-only union given a table.
  gqe::qep::union_all_task count_only{2, {0, 1}, {}};
  EXPECT_THROW(std::ignore = count_only.initialize(
                 plain(int64_column_wrapper{1}, string_column_wrapper{"a"}), ctx_ref),
               std::logic_error);
}

TEST_F(UnionAllTaskTest, RejectsInvalidConstruction)
{
  using union_task = gqe::qep::union_all_task;
  EXPECT_THROW(std::ignore = union_task(0, {}, {int64_type()}), std::invalid_argument);
  EXPECT_THROW(std::ignore = union_task(2, {0}, {int64_type()}), std::invalid_argument);
  EXPECT_THROW(std::ignore = union_task(2, {0, 2}, {int64_type()}), std::invalid_argument);
  // Input 1 is never emitted.
  EXPECT_THROW(std::ignore = union_task(2, {0, 0}, {int64_type()}), std::invalid_argument);
}

TEST_F(UnionAllTaskTest, CloneKeepsTheConfiguration)
{
  gqe::qep::union_all_task task{2, {1, 0, 1}, {int64_type()}};
  auto clone       = task.clone();
  auto const* copy = dynamic_cast<gqe::qep::union_all_task const*>(clone.get());
  ASSERT_NE(copy, nullptr);
  EXPECT_EQ(copy->predecessor_count(), 2);
  EXPECT_EQ(copy->emission_order(), (std::vector<std::size_t>{1, 0, 1}));
  EXPECT_EQ(copy->output_data_types(), std::vector<cudf::data_type>{int64_type()});
  EXPECT_EQ(copy->ordering_policy(), gqe::qep::task_ordering::unordered);
}

}  // namespace
