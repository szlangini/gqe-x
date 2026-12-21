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

#include <gqe/task_manager/plan_executor.hpp>

#include "../utility.hpp"

#include <gqe/physical/read.hpp>
#include <gqe/physical/write.hpp>
#include <gqe/rpc/result_stream.hpp>
#include <gqe/rpc/serialization/physical_plan.hpp>
#include <gqe/rpc/serialization/statistics.hpp>
#include <gqe/storage/descriptor.hpp>
#include <gqe/utility/cudf_to_arrow.hpp>
#include <gqe/utility/uuid.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

namespace {

std::shared_ptr<gqe::physical::read_relation> make_read_plan()
{
  return std::make_shared<gqe::physical::read_relation>(
    std::vector<std::shared_ptr<gqe::physical::relation>>{},
    std::vector<std::string>{"value"},
    "input",
    nullptr,
    std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT64}});
}

gqe::physical::identified_plan make_deserialized_plan(std::shared_ptr<gqe::physical::relation> root)
{
  auto identified_plan = gqe::physical::make_identified_plan(std::move(root));
  return gqe::rpc::deserialize_physical_plan(gqe::rpc::serialize_physical_plan(identified_plan));
}

gqe::optimization_parameters make_qep_parameters()
{
  auto parameters              = gqe::make_optimization_parameters(true);
  parameters.execution_backend = gqe::execution_backend_type::qep_task_graph;
  return parameters;
}

}  // namespace

/** @brief Test fixture for physical-plan execution through the task-manager boundary. */
class PlanExecutorTest : public gqe::test::BaseFixture {
 protected:
  PlanExecutorTest() { initialize_contexts(gqe::make_optimization_parameters(true)); }
};

TEST_F(PlanExecutorTest, ExecutesQepTaskGraphBackend)
{
  using int64_column_wrapper = cudf::test::fixed_width_column_wrapper<std::int64_t>;

  auto input = make_table_from_columns(int64_column_wrapper{4, 8, 15, 16, 23, 42}.release());
  auto const filepath = temp_env->get_temp_filepath("plan_executor_qep.parquet");
  write_table_to_file(input->view(), {"value"}, filepath);

  auto const table_id = gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440001");
  auto descriptor     = gqe::storage::parquet_file_descriptor{
        .table_name = "input", .table_id = table_id, .storage_revision = 0, .file_paths = {filepath}};
  gqe::task_manager::plan_executor executor(get_task_manager_ctx(), 0, false);

  std::vector<std::string> slices;
  std::ignore = executor(make_deserialized_plan(make_read_plan()),
                         gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440002"),
                         {gqe::storage::descriptor{std::move(descriptor)}},
                         make_qep_parameters(),
                         [&](std::string ipc) { slices.push_back(std::move(ipc)); });

  // UC08 E2: a result of 48 bytes is one slice at the default slice size.
  ASSERT_EQ(slices.size(), 1U);
  auto const batches = gqe::rpc::read_result_slice(slices[0]);
  ASSERT_EQ(batches.size(), 1U);
  auto const& batch = batches[0];
  ASSERT_EQ(batch->num_columns(), 1);

  auto values = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
  ASSERT_NE(values, nullptr);
  ASSERT_EQ(values->length(), 6);
  EXPECT_EQ(values->Value(0), 4);
  EXPECT_EQ(values->Value(1), 8);
  EXPECT_EQ(values->Value(2), 15);
  EXPECT_EQ(values->Value(3), 16);
  EXPECT_EQ(values->Value(4), 23);
  EXPECT_EQ(values->Value(5), 42);
}

TEST_F(PlanExecutorTest, RejectsQepTaskGraphBackendForMultipleProcesses)
{
  gqe::task_manager::plan_executor executor(get_task_manager_ctx(), 0, true);

  EXPECT_THROW(
    std::ignore = executor(make_deserialized_plan(make_read_plan()),
                           gqe::utility::uuid{},
                           {},
                           make_qep_parameters(),
                           [](std::string) {}),
    std::invalid_argument);
}

TEST_F(PlanExecutorTest, ExecutesQepTaskGraphBackendForWritePlans)
{
  using int64_column_wrapper = cudf::test::fixed_width_column_wrapper<std::int64_t>;

  auto input = make_table_from_columns(int64_column_wrapper{4, 8, 15, 16, 23, 42}.release());
  auto const input_filepath = temp_env->get_temp_filepath("plan_executor_qep_write_input.parquet");
  auto const output_filepath =
    temp_env->get_temp_filepath("plan_executor_qep_write_output.parquet");
  write_table_to_file(input->view(), {"value"}, input_filepath);

  auto plan = std::make_shared<gqe::physical::write_relation>(
    make_read_plan(), std::vector<std::string>{"value"}, "output");
  auto input_descriptor = gqe::storage::parquet_file_descriptor{
    .table_name       = "input",
    .table_id         = gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440003"),
    .storage_revision = 0,
    .file_paths       = {input_filepath}};
  auto output_descriptor = gqe::storage::parquet_file_descriptor{
    .table_name       = "output",
    .table_id         = gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440004"),
    .storage_revision = 0,
    .file_paths       = {output_filepath}};
  gqe::task_manager::plan_executor executor(get_task_manager_ctx(), 0, false);

  int slices  = 0;
  auto result = executor(make_deserialized_plan(plan),
                         gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440005"),
                         {gqe::storage::descriptor{std::move(input_descriptor)},
                          gqe::storage::descriptor{std::move(output_descriptor)}},
                         make_qep_parameters(),
                         [&](std::string) { ++slices; });

  EXPECT_EQ(slices, 0);
  ASSERT_TRUE(result.has_write_stats);
  auto const statistics = gqe::rpc::deserialize_table_statistics(result.write_stats);
  EXPECT_EQ(statistics.num_rows, 6);
  EXPECT_EQ(statistics.num_row_groups, 1);
  EXPECT_EQ(statistics.num_columns, 1);

  auto const read_options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(output_filepath)).build();
  auto output = cudf::io::read_parquet(read_options).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(input->view(), output->view());
}

namespace {

/// @p batch with every field nullable (slices may differ in the flags: a slice without NULLs says
/// NOT NULL, which the node manager's merge allows).
std::shared_ptr<arrow::RecordBatch> all_nullable(std::shared_ptr<arrow::RecordBatch> const& batch)
{
  arrow::FieldVector fields;
  for (auto const& field : batch->schema()->fields()) {
    fields.push_back(field->WithNullable(true));
  }
  return arrow::RecordBatch::Make(arrow::schema(fields), batch->num_rows(), batch->columns());
}

/// The rows of @p slices, in order, as one batch (every slice holds exactly one batch).
std::shared_ptr<arrow::RecordBatch> rows_of(std::vector<std::string> const& slices)
{
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  for (auto const& slice : slices) {
    auto part = gqe::rpc::read_result_slice(slice);
    EXPECT_EQ(part.size(), 1U);
    batches.push_back(all_nullable(part.at(0)));
  }
  auto const table = arrow::Table::FromRecordBatches(batches).ValueOrDie();
  return table->CombineChunksToBatch().ValueOrDie();
}

/// @p view copied to the host in one piece, as before UC08 E2 (the reference).
std::shared_ptr<arrow::RecordBatch> rows_at_once(cudf::table_view const& view)
{
  std::vector<std::string> names;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    names.push_back("column_" + std::to_string(i));
  }
  return all_nullable(gqe::utility::cudf_table_to_arrow(std::span<cudf::table_view const>(&view, 1),
                                                        names,
                                                        cudf::get_default_stream(),
                                                        cudf::get_current_device_resource_ref()));
}

}  // namespace

// UC08 E2: with a tiny slice bound the result views go out in many slices, whose rows in order
// are exactly the views' rows: a sliced (offset) view, nullable INT64 and STRING columns, an empty
// view between two others.
TEST_F(PlanExecutorTest, SendsResultViewsInSlicesOfExactlyTheirRows)
{
  auto const valid = cudf::test::iterators::nulls_at({1, 5, 6, 40});
  std::vector<std::int64_t> keys(50);
  std::vector<std::string> texts(50);
  for (int i = 0; i < 50; ++i) {
    keys[i]  = 1000 + i;
    texts[i] = std::string(static_cast<std::size_t>(i % 9), static_cast<char>('a' + i % 26));
  }
  cudf::test::fixed_width_column_wrapper<std::int64_t> key_column(keys.begin(), keys.end(), valid);
  cudf::test::strings_column_wrapper text_column(texts.begin(), texts.end(), valid);
  cudf::table_view const whole({key_column, text_column});
  // Three views as root tasks would deliver them: rows [3, 30), none, [30, 50).
  auto const parts = cudf::slice(whole, {3, 30, 30, 30, 30, 50});
  std::vector<cudf::table_view> const views{parts[0], parts[1], parts[2]};

  for (std::int64_t const slice_bytes : {1, 64, 300}) {
    std::vector<std::string> slices;
    auto const sent = gqe::task_manager::send_result_views(views,
                                                           slice_bytes,
                                                           gqe::rpc::max_result_message_bytes,
                                                           cudf::get_default_stream(),
                                                           cudf::get_current_device_resource_ref(),
                                                           [&](std::string ipc) {
                                                             slices.push_back(std::move(ipc));
                                                           });
    EXPECT_EQ(sent, static_cast<std::int64_t>(slices.size()));
    EXPECT_GT(slices.size(), 2U) << "slice_bytes " << slice_bytes;
    if (slice_bytes == 1) { EXPECT_EQ(slices.size(), 47U); }  // One row per slice.
    auto const rows = rows_of(slices);
    ASSERT_EQ(rows->num_rows(), 47);
    auto const expected = rows_at_once(whole)->Slice(3, 47);
    EXPECT_TRUE(rows->Equals(*expected)) << "slice_bytes " << slice_bytes << "\n"
                                         << rows->ToString() << "\nvs\n"
                                         << expected->ToString();
  }
}

// An empty result is one slice without rows, with the schema (the node manager answers it as
// empty, B-34).
TEST_F(PlanExecutorTest, SendsAnEmptyResultAsOneSliceWithItsSchema)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> key_column{};
  cudf::test::strings_column_wrapper text_column{};
  cudf::table_view const empty({key_column, text_column});
  std::vector<cudf::table_view> const views{empty, empty};
  std::vector<std::string> slices;
  auto const sent = gqe::task_manager::send_result_views(views,
                                                         1,
                                                         gqe::rpc::max_result_message_bytes,
                                                         cudf::get_default_stream(),
                                                         cudf::get_current_device_resource_ref(),
                                                         [&](std::string ipc) {
                                                           slices.push_back(std::move(ipc));
                                                         });
  ASSERT_EQ(sent, 1);
  ASSERT_EQ(slices.size(), 1U);
  auto const batches = gqe::rpc::read_result_slice(slices[0]);
  ASSERT_EQ(batches.size(), 1U);
  EXPECT_EQ(batches[0]->num_rows(), 0);
  EXPECT_EQ(batches[0]->num_columns(), 2);
}
