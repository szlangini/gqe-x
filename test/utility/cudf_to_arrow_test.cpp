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

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <arrow/api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

// The columns are built from host data with plain cuDF factories (cudftestutil needs gmock, which
// the build environment lacks). A column gets a null mask only if @p valid is given.

/// A device null mask with the bits of @p valid (empty: no mask).
rmm::device_buffer null_mask_of(std::vector<bool> const& valid)
{
  if (valid.empty()) { return rmm::device_buffer{}; }
  std::vector<cudf::bitmask_type> words(
    cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(valid.size())) /
      sizeof(cudf::bitmask_type),
    0);
  for (std::size_t i = 0; i < valid.size(); ++i) {
    if (valid[i]) { words[i / 32] |= cudf::bitmask_type{1} << (i % 32); }
  }
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer mask(words.data(), words.size() * sizeof(cudf::bitmask_type), stream);
  stream.sync();
  return mask;
}

cudf::size_type null_count_of(std::vector<bool> const& valid)
{
  cudf::size_type nulls = 0;
  for (bool const v : valid) {
    nulls += v ? 0 : 1;
  }
  return nulls;
}

/// An INT64 column of @p values; with @p valid, a null mask (a false bit is a NULL row).
std::unique_ptr<cudf::column> int_column(std::vector<std::int64_t> const& values,
                                         std::vector<bool> const& valid = {})
{
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer data(values.data(), values.size() * sizeof(std::int64_t), stream);
  stream.sync();
  return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64},
                                        static_cast<cudf::size_type>(values.size()),
                                        std::move(data),
                                        null_mask_of(valid),
                                        null_count_of(valid));
}

/// A STRING column of @p values, without a null mask.
std::unique_ptr<cudf::column> string_column(std::vector<std::string> const& values)
{
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer offset_data(offsets.data(), offsets.size() * sizeof(std::int32_t), stream);
  rmm::device_buffer char_data(chars.data(), chars.size(), stream);
  stream.sync();
  auto offset_column = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
                                                      static_cast<cudf::size_type>(offsets.size()),
                                                      std::move(offset_data),
                                                      rmm::device_buffer{},
                                                      0);
  return cudf::make_strings_column(static_cast<cudf::size_type>(values.size()),
                                   std::move(offset_column),
                                   std::move(char_data),
                                   0,
                                   rmm::device_buffer{});
}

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
  auto const first_keys   = int_column({1, 2, 3});
  auto const first_names  = string_column({"a", "b", "c"});
  auto const empty_keys   = int_column({});
  auto const empty_names  = string_column({});
  auto const second_keys  = int_column({4, 5});
  auto const second_names = string_column({"d", "e"});
  std::array<cudf::table_view, 3> const views{
    cudf::table_view{{first_keys->view(), first_names->view()}},
    cudf::table_view{{empty_keys->view(), empty_names->view()}},
    cudf::table_view{{second_keys->view(), second_names->view()}}};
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
  auto const keys         = int_column({7, 8});
  auto const names_column = string_column({"x", "y"});
  std::array<cudf::table_view, 1> const views{
    cudf::table_view{{keys->view(), names_column->view()}}};
  std::array<std::string, 2> const names{"k", "s"};
  auto const batch = gqe::utility::cudf_table_to_arrow(views, names);
  ASSERT_NE(batch, nullptr);
  expect_batch(*batch, {"k", "s"}, {false, false}, {int64_array({7, 8}), string_array({"x", "y"})});
}

// Codex F15 r2 (class B): views whose columns differ in null-mask presence have different Arrow
// nullable flags; the batches are joined with the union of the flags (nullable if any view is).
TEST(CudfToArrowTest, ViewsWithMixedNullMasksAreConverted)
{
  auto const first_keys   = int_column({1, 2, 3});
  auto const first_names  = string_column({"a", "b", "c"});
  auto const second_keys  = int_column({4, 0}, {true, false});
  auto const second_names = string_column({"d", "e"});
  std::array<cudf::table_view, 2> const views{
    cudf::table_view{{first_keys->view(), first_names->view()}},
    cudf::table_view{{second_keys->view(), second_names->view()}}};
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

// CP7: a STRUCT column, a STRUCT holding a LIST and a LIST of STRUCTs convert (cuDF needs one
// metadata entry per STRUCT child: build-117 failed "Number of field names and number of children
// doesn't match"). STRUCT children are named by their index, LIST elements "element"; a LIST
// without a STRUCT keeps cuDF's default schema.
TEST(CudfToArrowTest, NestedColumnsWithStructsAreConverted)
{
  cudf::test::fixed_width_column_wrapper<std::int32_t> ints({1, 2, 3});
  cudf::test::lists_column_wrapper<std::int32_t> lists{{1, 2}, {}, {3}};
  cudf::test::structs_column_wrapper pairs({ints, lists});
  cudf::test::fixed_width_column_wrapper<std::int64_t> inner({7, 8, 9, 10});
  cudf::test::structs_column_wrapper inner_structs({inner});
  auto offsets = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 2, 2, 4}).release();
  auto const list_of_structs = cudf::make_lists_column(
    3, std::move(offsets), inner_structs.release(), 0, rmm::device_buffer{});
  cudf::test::lists_column_wrapper<std::int32_t> plain_lists{{4}, {5, 6}, {}};

  cudf::table_view const table({pairs, list_of_structs->view(), plain_lists});
  std::vector<std::string> const names{"pairs", "list_of_structs", "plain"};
  std::array<cudf::table_view, 1> const views{table};
  auto const batch = gqe::utility::cudf_table_to_arrow(views, names);
  ASSERT_NE(batch, nullptr);
  ASSERT_TRUE(batch->ValidateFull().ok());
  EXPECT_EQ(batch->num_rows(), 3);
  // Names and types (cuDF marks a field without NULLs as not nullable, which is not checked here).
  auto const& schema     = *batch->schema();
  auto const& pairs_type = *schema.field(0)->type();
  ASSERT_EQ(pairs_type.id(), arrow::Type::STRUCT) << schema.ToString();
  ASSERT_EQ(pairs_type.num_fields(), 2) << schema.ToString();
  EXPECT_EQ(pairs_type.field(0)->name(), "0");
  EXPECT_EQ(pairs_type.field(0)->type()->id(), arrow::Type::INT32);
  EXPECT_EQ(pairs_type.field(1)->name(), "1");
  ASSERT_EQ(pairs_type.field(1)->type()->id(), arrow::Type::LIST);
  EXPECT_EQ(pairs_type.field(1)->type()->field(0)->name(), "element");
  auto const& nested_type = *schema.field(1)->type();
  ASSERT_EQ(nested_type.id(), arrow::Type::LIST) << schema.ToString();
  EXPECT_EQ(nested_type.field(0)->name(), "element");
  ASSERT_EQ(nested_type.field(0)->type()->id(), arrow::Type::STRUCT);
  EXPECT_EQ(nested_type.field(0)->type()->field(0)->name(), "0");
  EXPECT_EQ(nested_type.field(0)->type()->field(0)->type()->id(), arrow::Type::INT64);
  auto const& plain_type = *schema.field(2)->type();
  ASSERT_EQ(plain_type.id(), arrow::Type::LIST) << schema.ToString();
  EXPECT_EQ(plain_type.field(0)->name(), "element");
  auto const values = std::static_pointer_cast<arrow::StructArray>(batch->column(0));
  auto const second = std::static_pointer_cast<arrow::ListArray>(values->field(1));
  EXPECT_EQ(second->value_length(0), 2);
  EXPECT_EQ(second->value_length(1), 0);
  auto const nested = std::static_pointer_cast<arrow::ListArray>(batch->column(1));
  EXPECT_EQ(nested->value_length(0), 2);
  EXPECT_EQ(nested->value_length(2), 2);
}

}  // namespace
