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

std::shared_ptr<arrow::RecordBatch> expected_batch(std::vector<std::int64_t> const& keys,
                                                   std::vector<std::string> const& names)
{
  arrow::Int64Builder key_builder;
  arrow::StringBuilder name_builder;
  EXPECT_TRUE(key_builder.AppendValues(keys).ok());
  EXPECT_TRUE(name_builder.AppendValues(names).ok());
  auto schema =
    arrow::schema({arrow::field("k", arrow::int64()), arrow::field("s", arrow::utf8())});
  return arrow::RecordBatch::Make(
    schema,
    static_cast<std::int64_t>(keys.size()),
    {key_builder.Finish().ValueOrDie(), name_builder.Finish().ValueOrDie()});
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
  auto const expected = expected_batch({1, 2, 3, 4, 5}, {"a", "b", "c", "d", "e"});
  EXPECT_TRUE(batch->Equals(*expected, /*check_metadata=*/false))
    << batch->ToString() << "\nexpected\n"
    << expected->ToString();
}

TEST(CudfToArrowTest, SingleViewIsUnchanged)
{
  int_column keys{7, 8};
  string_column names_column{"x", "y"};
  std::array<cudf::table_view, 1> const views{cudf::table_view{{keys, names_column}}};
  std::array<std::string, 2> const names{"k", "s"};
  auto const batch = gqe::utility::cudf_table_to_arrow(views, names);
  ASSERT_NE(batch, nullptr);
  EXPECT_TRUE(batch->Equals(*expected_batch({7, 8}, {"x", "y"}), /*check_metadata=*/false))
    << batch->ToString();
}

}  // namespace
