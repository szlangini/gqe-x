/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
 * @file Codex F15 r1 (class B, inherited): `cudf_table_to_arrow` converts the result views of a
 * query (one per root task, plan_executor.cpp) into one record batch. It read only the first batch
 * of the table built from the views' batches, so views after the first were dropped.
 */

#include <gqe/utility/cudf_to_arrow.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <arrow/api.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using int_column    = cudf::test::fixed_width_column_wrapper<std::int64_t>;
using string_column = cudf::test::strings_column_wrapper;

/// Checks @p batch against the expected names, nullability flags and values. The values are
/// compared column by column (Array::Equals ignores the field flags), the flags separately: cuDF
/// exports `column.nullable()` (a null mask is allocated) as the Arrow nullable flag, and
/// RecordBatch::Equals compares the flags even without metadata (Codex F15 r2).
void expect_batch(arrow::RecordBatch const& batch,
                  std::vector<std::string> const& names,
                  std::vector<bool> const& nullable,
                  std::vector<std::shared_ptr<arrow::Array>> const& values)
{
  ASSERT_EQ(batch.num_columns(), static_cast<int>(names.size())) << batch.ToString();
  for (std::size_t i = 0; i < names.size(); ++i) {
    auto const& field = batch.schema()->field(static_cast<int>(i));
    EXPECT_EQ(field->name(), names[i]);
    EXPECT_EQ(field->nullable(), nullable[i]) << field->ToString();
    auto const& column = batch.column(static_cast<int>(i));
    EXPECT_TRUE(column->Equals(*values[i])) << column->ToString() << "\nexpected\n"
                                            << values[i]->ToString();
  }
}

std::shared_ptr<arrow::Array> int64_array(std::vector<std::int64_t> const& values,
                                          std::vector<bool> const& valid = {})
{
  arrow::Int64Builder builder;
  EXPECT_TRUE(
    (valid.empty() ? builder.AppendValues(values) : builder.AppendValues(values, valid)).ok());
  return builder.Finish().ValueOrDie();
}

std::shared_ptr<arrow::Array> string_array(std::vector<std::string> const& values)
{
  arrow::StringBuilder builder;
  EXPECT_TRUE(builder.AppendValues(values).ok());
  return builder.Finish().ValueOrDie();
}

TEST(CudfToArrowTest, EveryViewIsConverted)
{
  int_column first_keys{1, 2, 3};
  string_column first_names{"a", "b", "c"};
  int_column empty_keys{};
  string_column empty_names{};
  int_column second_keys{4, 5};
  string_column second_names{"d", "e"};
  std::array<cudf::table_view, 3> const views{cudf::table_view{{first_keys, first_names}},
                                              cudf::table_view{{empty_keys, empty_names}},
                                              cudf::table_view{{second_keys, second_names}}};
  std::array<std::string, 2> const names{"k", "s"};
  auto const batch = gqe::utility::cudf_table_to_arrow(views, names);
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->num_rows(), 5);
  expect_batch(*batch,
               {"k", "s"},
               {false, false},
               {int64_array({1, 2, 3, 4, 5}), string_array({"a", "b", "c", "d", "e"})});
}

TEST(CudfToArrowTest, SingleViewIsUnchanged)
{
  int_column keys{7, 8};
  string_column names_column{"x", "y"};
  std::array<cudf::table_view, 1> const views{cudf::table_view{{keys, names_column}}};
  std::array<std::string, 2> const names{"k", "s"};
  auto const batch = gqe::utility::cudf_table_to_arrow(views, names);
  ASSERT_NE(batch, nullptr);
  expect_batch(*batch, {"k", "s"}, {false, false}, {int64_array({7, 8}), string_array({"x", "y"})});
}

// Codex F15 r2 (class B): views whose columns differ in null-mask presence have different Arrow
// nullable flags; the batches are joined with the union of the flags (nullable if any view is).
TEST(CudfToArrowTest, ViewsWithMixedNullMasksAreConverted)
{
  int_column first_keys{1, 2, 3};
  string_column first_names{"a", "b", "c"};
  int_column second_keys({4, 0}, {true, false});
  string_column second_names{"d", "e"};
  std::array<cudf::table_view, 2> const views{cudf::table_view{{first_keys, first_names}},
                                              cudf::table_view{{second_keys, second_names}}};
  std::array<std::string, 2> const names{"k", "s"};
  auto const batch = gqe::utility::cudf_table_to_arrow(views, names);
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->num_rows(), 5);
  expect_batch(*batch,
               {"k", "s"},
               {true, false},
               {int64_array({1, 2, 3, 4, 0}, {true, true, true, true, false}),
                string_array({"a", "b", "c", "d", "e"})});
}

}  // namespace
