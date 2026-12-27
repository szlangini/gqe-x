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
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/uuid.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/wrappers/durations.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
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

/// Owns the columns of a test table of every result type; `views` are their views in order.
struct template_columns {
  std::vector<std::unique_ptr<cudf::column>> owned;
  std::vector<cudf::column_view> views;

  cudf::column_view own(std::unique_ptr<cudf::column> column)
  {
    owned.push_back(std::move(column));
    return owned.back()->view();
  }

  template <typename T, typename Valid>
  void push_fixed(std::vector<std::int64_t> const& values, Valid valid)
  {
    std::vector<T> typed;
    for (auto const value : values) {
      if constexpr (std::is_same_v<T, bool>) {
        typed.push_back(value % 2 != 0);
      } else {
        typed.push_back(static_cast<T>(value));
      }
    }
    views.push_back(own(
      cudf::test::fixed_width_column_wrapper<T>(typed.begin(), typed.end(), valid).release()));
  }

  template <typename Decimal, typename Valid>
  void push_decimal(std::vector<std::int64_t> const& values, Valid valid, int scale)
  {
    using rep = typename Decimal::rep;
    std::vector<rep> typed;
    for (auto const value : values) {
      // DECIMAL128 values beyond 64 bits, so that both words of the rep travel.
      typed.push_back(sizeof(rep) == 16 ? static_cast<rep>(value) * static_cast<rep>(1'000'000'007) *
                                            static_cast<rep>(1'000'000'009) * 97
                                        : static_cast<rep>(value));
    }
    views.push_back(own(cudf::test::fixed_point_column_wrapper<rep>(
                          typed.begin(), typed.end(), valid, numeric::scale_type{scale})
                          .release()));
  }

  template <typename Timestamp, typename Valid>
  void push_timestamp(std::vector<std::int64_t> const& values, Valid valid)
  {
    using rep = typename Timestamp::rep;
    std::vector<rep> typed;
    for (auto const value : values) {
      typed.push_back(static_cast<rep>(value) * 86'400);  // Days to whole units apart.
    }
    views.push_back(own(cudf::test::fixed_width_column_wrapper<Timestamp, rep>(
                          typed.begin(), typed.end(), valid)
                          .release()));
  }
};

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
// are exactly the views' rows. The columns are every type a result can have (the types
// `substrait_to_cudf_column_type` produces; LIST and STRUCT are not among them), each nullable with
// NULLs at rows that are not multiples of 8, so that slices start inside a null-mask word. The
// views are sliced (offset 3), and an empty view lies between two others.
TEST_F(PlanExecutorTest, SendsResultViewsInSlicesOfExactlyTheirRows)
{
  constexpr int rows = 61;
  std::vector<int> const null_rows{1, 5, 6, 9, 13, 19, 22, 29, 35, 40, 47, 53, 59};
  auto const valid = cudf::test::iterators::nulls_at(null_rows);
  auto const ints  = [rows](int factor) {
    std::vector<std::int64_t> values(rows);
    for (int i = 0; i < rows; ++i) {
      values[i] = (i * factor) % 1000 - 500;
    }
    return values;
  };
  auto const i64 = ints(7);

  template_columns columns;
  columns.push_fixed<std::int8_t>(ints(3), valid);
  columns.push_fixed<std::int16_t>(ints(11), valid);
  columns.push_fixed<std::int32_t>(ints(13), valid);
  columns.push_fixed<std::int64_t>(i64, valid);
  columns.push_fixed<float>(ints(17), valid);
  columns.push_fixed<double>(ints(19), valid);
  columns.push_fixed<bool>(ints(1), valid);  // value % 2 != 0
  columns.push_decimal<numeric::decimal32>(ints(23), valid, -2);
  columns.push_decimal<numeric::decimal64>(ints(29), valid, -4);
  columns.push_decimal<numeric::decimal128>(ints(31), valid, -10);
  columns.push_timestamp<cudf::timestamp_D>(ints(37), valid);
  columns.push_timestamp<cudf::timestamp_s>(ints(41), valid);
  columns.push_timestamp<cudf::timestamp_ms>(ints(43), valid);
  columns.push_timestamp<cudf::timestamp_us>(ints(47), valid);
  columns.push_timestamp<cudf::timestamp_ns>(ints(53), valid);
  std::vector<std::string> texts(rows);
  for (int i = 0; i < rows; ++i) {
    texts[i] = std::string(static_cast<std::size_t>(i % 9), static_cast<char>('a' + i % 26));
  }
  columns.views.push_back(
    columns.own(cudf::test::strings_column_wrapper(texts.begin(), texts.end(), valid).release()));
  cudf::table_view const whole(columns.views);
  ASSERT_EQ(whole.num_columns(), 16);

  // Three views as root tasks would deliver them: rows [3, 30), none, [30, 61).
  auto const parts = cudf::slice(whole, {3, 30, 30, 30, 30, rows});
  std::vector<cudf::table_view> const views{parts[0], parts[1], parts[2]};
  auto const expected = rows_at_once(whole)->Slice(3, rows - 3);

  for (std::int64_t const slice_bytes : {1, 64, 300, 4096}) {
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
    if (slice_bytes == 1) { EXPECT_EQ(slices.size(), static_cast<std::size_t>(rows - 3)); }
    if (slice_bytes <= 300) { EXPECT_GT(slices.size(), 2U) << "slice_bytes " << slice_bytes; }
    auto const received = rows_of(slices);
    ASSERT_EQ(received->num_rows(), rows - 3);
    EXPECT_TRUE(received->Equals(*expected)) << "slice_bytes " << slice_bytes << "\n"
                                             << received->ToString() << "\nvs\n"
                                             << expected->ToString();
  }
}

// The message bound halves a slice on the device side as well: every slice fits, the rows are
// exact.
TEST_F(PlanExecutorTest, HalvesResultSlicesOverTheMessageBound)
{
  std::vector<std::string> texts(40);
  for (int i = 0; i < 40; ++i) {
    texts[i] = std::string(static_cast<std::size_t>(50 + i), static_cast<char>('a' + i % 26));
  }
  auto const valid = cudf::test::iterators::nulls_at({3, 17, 33});
  cudf::test::strings_column_wrapper text_column(texts.begin(), texts.end(), valid);
  cudf::table_view const whole({text_column});
  std::vector<cudf::table_view> const views{whole};
  std::int64_t const bound = 1024;
  std::vector<std::string> slices;
  std::ignore = gqe::task_manager::send_result_views(views,
                                                      std::int64_t{1} << 40,
                                                      bound,
                                                      cudf::get_default_stream(),
                                                      cudf::get_current_device_resource_ref(),
                                                      [&](std::string ipc) {
                                                        slices.push_back(std::move(ipc));
                                                      });
  EXPECT_GT(slices.size(), 2U);
  for (auto const& slice : slices) {
    EXPECT_LE(static_cast<std::int64_t>(slice.size()), bound);
  }
  auto const received = rows_of(slices);
  EXPECT_TRUE(received->Equals(*rows_at_once(whole)));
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

namespace {

/// The host copy of @p view as one batch (columns `column_0`, `column_1`, ...), unchanged.
std::shared_ptr<arrow::RecordBatch> host_copy(cudf::table_view const& view)
{
  std::vector<std::string> names;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    names.push_back("column_" + std::to_string(i));
  }
  return gqe::utility::cudf_table_to_arrow(std::span<cudf::table_view const>(&view, 1),
                                           names,
                                           cudf::get_default_stream(),
                                           cudf::get_current_device_resource_ref());
}

}  // namespace

// A host copy of a sliced STRING column refers to characters before the slice: Arrow's import
// sizes the values buffer up to the slice's last offset (characters [0, last)), and
// `cudf::to_arrow_host` copies at least those. For a slice that does not start at row 0 that is
// more than its own characters. The compacted slice's values buffer holds exactly its own
// characters, with the same values, schema (types, nullability) and NULLs. Slices: inside (with
// NULLs), at the end without NULLs (the null mask stays), at the start, and the whole column (not
// copied). The INT64 column is never copied.
TEST_F(PlanExecutorTest, CompactsSlicedStringsToTheirCharacters)
{
  constexpr int rows = 100;
  std::vector<std::string> texts(rows);
  std::vector<std::int64_t> keys(rows);
  for (int i = 0; i < rows; ++i) {
    texts[i] = std::string(static_cast<std::size_t>(10 + i % 7), static_cast<char>('a' + i % 26));
    keys[i]  = i;
  }
  auto const valid = cudf::test::iterators::nulls_at({2, 40, 41, 77});
  cudf::test::strings_column_wrapper text_column(texts.begin(), texts.end(), valid);
  cudf::test::fixed_width_column_wrapper<std::int64_t> key_column(keys.begin(), keys.end(), valid);
  cudf::table_view const whole({key_column, text_column});
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  for (auto const& [begin, end] :
       {std::pair{30, 60}, std::pair{80, 100}, std::pair{0, 20}, std::pair{0, rows}}) {
    auto const slice         = cudf::slice(whole, {begin, end}, stream).front();
    auto const [first, last] = cudf::strings::detail::get_first_and_last_offset(
      cudf::strings_column_view(slice.column(1)), stream);
    bool const is_whole = begin == 0 && end == rows;

    auto const before          = host_copy(slice);
    auto const& before_strings = static_cast<arrow::StringArray const&>(*before->column(1));
    EXPECT_EQ(before_strings.value_data()->size(), last) << begin << ".." << end;
    if (begin > 0) { EXPECT_GT(last, last - first) << begin << ".." << end; }

    auto const compacted = gqe::task_manager::compact_sliced_strings(slice, stream, mr);
    EXPECT_EQ(compacted.owned.size(), is_whole ? 0U : 1U);
    EXPECT_EQ(compacted.view.column(0).head(), slice.column(0).head());
    EXPECT_EQ(compacted.view.column(1).nullable(), slice.column(1).nullable());
    EXPECT_EQ(compacted.view.column(1).null_count(), slice.column(1).null_count());

    auto const after          = host_copy(compacted.view);
    auto const& after_strings = static_cast<arrow::StringArray const&>(*after->column(1));
    EXPECT_EQ(after_strings.value_data()->size(), last - first) << begin << ".." << end;
    EXPECT_TRUE(after->schema()->Equals(*before->schema()))
      << after->schema()->ToString() << "\nvs\n"
      << before->schema()->ToString();
    EXPECT_TRUE(after->Equals(*before)) << after->ToString() << "\nvs\n" << before->ToString();
    EXPECT_EQ(gqe::rpc::read_result_slice(gqe::rpc::to_arrow_ipc(*after)).at(0)->ToString(),
              gqe::rpc::read_result_slice(gqe::rpc::to_arrow_ipc(*before)).at(0)->ToString());
  }
}

namespace {

/// The heap bytes in use (glibc: arena plus mmapped blocks).
std::int64_t heap_bytes_in_use()
{
  auto const info = mallinfo2();
  return static_cast<std::int64_t>(info.uordblks) + static_cast<std::int64_t>(info.hblkhd);
}

}  // namespace

// The host bytes that a slice's host copy holds, measured on the heap while the copy is alive:
// 4,000 strings of 500 characters (2,000,000 characters), slice [2000, 2010). Uncompacted, the
// copy holds at least the 1,000,000 characters before the slice's end; compacted, only the
// slice's 5,000 and its small buffers. The uncompacted figure is printed, so the log shows
// whether cuDF copies the prefix [0, last) or the whole column's characters.
TEST_F(PlanExecutorTest, HostCopyOfACompactedSliceHoldsOnlyItsCharacters)
{
  constexpr int rows  = 4000;
  constexpr int width = 500;
  std::vector<std::string> texts(rows);
  for (int i = 0; i < rows; ++i) {
    texts[i] = std::string(width, static_cast<char>('a' + i % 26));
  }
  cudf::test::strings_column_wrapper text_column(texts.begin(), texts.end());
  cudf::table_view const whole({text_column});
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const slice  = cudf::slice(whole, {2000, 2010}, stream).front();

  auto const held_by = [](cudf::table_view const& view) {
    auto const start = heap_bytes_in_use();
    auto const batch = host_copy(view);
    return heap_bytes_in_use() - start;
  };
  auto const uncompacted = held_by(slice);
  auto const compacted   = gqe::task_manager::compact_sliced_strings(slice, stream, mr);
  auto const held        = held_by(compacted.view);
  std::cout << "host bytes of the slice's copy: uncompacted " << uncompacted
            << " (prefix [0, last) = " << std::int64_t{2010} * width
            << ", whole column = " << std::int64_t{rows} * width << "), compacted " << held << '\n';
  EXPECT_GE(uncompacted, std::int64_t{2010} * width);
  EXPECT_LT(held, std::int64_t{256} << 10);
}

// The first `pipeline_start_slices` slices' worth of bytes are sent on the calling thread, the rest
// on the pipelined sender's thread, in order. A failed send fails the call, on either thread, and
// no slice is sent after it. A result below the threshold is sent on the calling thread only.
TEST_F(PlanExecutorTest, SendsSlicesOnAnotherThreadOnlyAfterEnoughBytes)
{
  std::vector<std::int64_t> keys(100'000);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    keys[i] = static_cast<std::int64_t>(i);
  }
  cudf::test::fixed_width_column_wrapper<std::int64_t> key_column(keys.begin(), keys.end());
  cudf::table_view const whole({key_column});
  std::vector<cudf::table_view> const views{whole};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const caller = std::this_thread::get_id();
  std::int64_t const slice_bytes = 16384;  // 800,000 bytes: 49 ranges

  std::vector<std::string> slices;
  std::vector<std::thread::id> threads;
  auto const sent = gqe::task_manager::send_result_views(
    views, slice_bytes, gqe::rpc::max_result_message_bytes, stream, mr, [&](std::string ipc) {
      threads.push_back(std::this_thread::get_id());
      slices.push_back(std::move(ipc));
    });
  ASSERT_EQ(sent, static_cast<std::int64_t>(slices.size()));
  ASSERT_GT(slices.size(), 20U);
  std::size_t first_pipelined = 0;
  std::int64_t bytes_before   = 0;
  while (first_pipelined < threads.size() && threads[first_pipelined] == caller) {
    bytes_before += static_cast<std::int64_t>(slices[first_pipelined].size());
    ++first_pipelined;
  }
  ASSERT_LT(first_pipelined, threads.size()) << "no slice was pipelined";
  auto const start = gqe::task_manager::pipeline_start_slices * slice_bytes;
  EXPECT_GE(bytes_before, start);
  EXPECT_LT(bytes_before - static_cast<std::int64_t>(slices[first_pipelined - 1].size()), start);
  for (std::size_t i = first_pipelined; i < threads.size(); ++i) {
    EXPECT_NE(threads[i], caller) << "slice " << i;
    EXPECT_LE(static_cast<std::int64_t>(slices[i].size()),
              gqe::task_manager::pipeline_max_message_slices * slice_bytes);
  }
  EXPECT_TRUE(rows_of(slices)->Equals(*rows_at_once(whole)));

  // A failure on the calling thread (slice 2) and on the sender thread (slice 30).
  for (int const failing : {2, 30}) {
    int calls = 0;
    EXPECT_THROW(std::ignore = gqe::task_manager::send_result_views(
                   views,
                   slice_bytes,
                   gqe::rpc::max_result_message_bytes,
                   stream,
                   mr,
                   [&](std::string) {
                     if (++calls == failing) { throw std::runtime_error("the node manager left"); }
                   }),
                 std::runtime_error);
    EXPECT_EQ(calls, failing);
  }

  // One range, and four ranges (below the threshold of 8 slices' worth of bytes).
  for (auto const& [few_slice_bytes, ranges] :
       {std::pair{std::int64_t{1} << 30, 1}, std::pair{std::int64_t{200'000}, 4}}) {
    std::vector<std::thread::id> few_threads;
    std::vector<std::string> few_slices;
    EXPECT_EQ(
      gqe::task_manager::send_result_views(views,
                                           few_slice_bytes,
                                           gqe::rpc::max_result_message_bytes,
                                           stream,
                                           mr,
                                           [&](std::string ipc) {
                                             few_threads.push_back(std::this_thread::get_id());
                                             few_slices.push_back(std::move(ipc));
                                           }),
      ranges);
    ASSERT_EQ(few_threads.size(), static_cast<std::size_t>(ranges));
    for (auto const& thread : few_threads) {
      EXPECT_EQ(thread, caller);
    }
    EXPECT_TRUE(rows_of(few_slices)->Equals(*rows_at_once(whole)));
  }
}

namespace {

/// The bytes the result path sent for @p range of @p view before P-RESULT v2: the range compacted
/// (@ref gqe::task_manager::compact_sliced_strings), copied with `cudf::to_arrow_host`
/// (`cudf_table_to_arrow`) and encoded (`to_arrow_ipc`). The reference of the byte-identity tests.
std::string reference_slice_ipc(cudf::table_view const& view, gqe::rpc::row_range range)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  std::vector<std::string> names;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    names.push_back("column_" + std::to_string(i));
  }
  auto const slice = cudf::slice(view,
                                 {static_cast<cudf::size_type>(range.begin),
                                  static_cast<cudf::size_type>(range.end)},
                                 stream)
                       .front();
  auto const compacted = gqe::task_manager::compact_sliced_strings(slice, stream, mr);
  return gqe::rpc::to_arrow_ipc(*gqe::utility::cudf_table_to_arrow(
    std::span<cudf::table_view const>(&compacted.view, 1), names, stream, mr));
}

/// Checks that @p slices, sent for @p views in order, are byte for byte the reference encoding of
/// their rows: each slice's rows are the next rows of the next view with rows.
void expect_reference_bytes(std::vector<cudf::table_view> const& views,
                            std::vector<std::string> const& slices,
                            std::string const& context)
{
  std::size_t view_index = 0;
  std::int64_t row       = 0;
  for (std::size_t i = 0; i < slices.size(); ++i) {
    while (view_index < views.size() && row == views[view_index].num_rows()) {
      ++view_index;
      row = 0;
    }
    ASSERT_LT(view_index, views.size()) << context << ": slice " << i << " has no rows left";
    auto const batches = gqe::rpc::read_result_slice(slices[i]);
    ASSERT_EQ(batches.size(), 1U) << context << ": slice " << i;
    auto const rows = batches[0]->num_rows();
    ASSERT_GT(rows, 0) << context << ": slice " << i;
    gqe::rpc::row_range const range{row, row + rows};
    ASSERT_LE(range.end, views[view_index].num_rows()) << context << ": slice " << i;
    EXPECT_EQ(slices[i], reference_slice_ipc(views[view_index], range))
      << context << ": slice " << i << " rows [" << range.begin << ", " << range.end << ")";
    row = range.end;
  }
  while (view_index < views.size() && row == views[view_index].num_rows()) {
    ++view_index;
    row = 0;
  }
  EXPECT_EQ(view_index, views.size()) << context << ": rows were not sent";
}

/// Sends @p views with @p slice_bytes and @p max_message_bytes; returns the slices.
std::vector<std::string> send_all(std::vector<cudf::table_view> const& views,
                                  std::int64_t slice_bytes,
                                  std::int64_t max_message_bytes)
{
  std::vector<std::string> slices;
  auto const sent = gqe::task_manager::send_result_views(
    views,
    slice_bytes,
    max_message_bytes,
    cudf::get_default_stream(),
    cudf::get_current_device_resource_ref(),
    [&](std::string ipc) { slices.push_back(std::move(ipc)); });
  EXPECT_EQ(sent, static_cast<std::int64_t>(slices.size()));
  return slices;
}

/// A STRING column with INT64 offsets (a large-string column) of @p texts, NULL at @p nulls.
std::unique_ptr<cudf::column> make_large_strings(std::vector<std::string> const& texts,
                                                 std::vector<int> const& nulls)
{
  std::vector<std::int64_t> offsets{0};
  std::string chars;
  for (auto const& text : texts) {
    chars += text;
    offsets.push_back(static_cast<std::int64_t>(chars.size()));
  }
  auto offsets_column =
    cudf::test::fixed_width_column_wrapper<std::int64_t>(offsets.begin(), offsets.end()).release();
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer chars_buffer(chars.data(), chars.size(), stream);
  stream.sync();  // The characters are copied before `chars` goes away.
  std::vector<bool> valid(texts.size(), true);
  for (auto const index : nulls) {
    valid[static_cast<std::size_t>(index)] = false;
  }
  auto [mask, null_count] = cudf::test::detail::make_null_mask(valid.begin(), valid.end());
  return cudf::make_strings_column(static_cast<cudf::size_type>(texts.size()),
                                   std::move(offsets_column),
                                   std::move(chars_buffer),
                                   null_count,
                                   std::move(mask));
}

}  // namespace

namespace {

/// Columns of every flat result type with @p rows rows, NULL at @p null_rows where nullable
/// (33 columns): signed and unsigned integers of every width, floats, BOOL8, the three decimals,
/// timestamps, the four Arrow-mapped durations, STRING with INT32 and INT64 offsets; then nullable
/// columns without NULLs, all-NULL columns and columns without a null mask.
void push_every_flat_type(int rows, std::vector<int> const& null_rows, template_columns& columns)
{
  auto const valid = cudf::test::iterators::nulls_at(null_rows);
  auto const ints  = [rows](int factor) {
    std::vector<std::int64_t> values(rows);
    for (int i = 0; i < rows; ++i) {
      values[i] = (i * factor) % 1000 - 500;
    }
    return values;
  };

  columns.push_fixed<std::int8_t>(ints(3), valid);
  columns.push_fixed<std::int16_t>(ints(11), valid);
  columns.push_fixed<std::int32_t>(ints(13), valid);
  columns.push_fixed<std::int64_t>(ints(7), valid);
  columns.push_fixed<std::uint8_t>(ints(5), valid);
  columns.push_fixed<std::uint16_t>(ints(27), valid);
  columns.push_fixed<std::uint32_t>(ints(9), valid);
  columns.push_fixed<std::uint64_t>(ints(15), valid);
  columns.push_fixed<float>(ints(17), valid);
  columns.push_fixed<double>(ints(19), valid);
  columns.push_fixed<bool>(ints(1), valid);
  columns.push_decimal<numeric::decimal32>(ints(23), valid, -2);
  columns.push_decimal<numeric::decimal64>(ints(29), valid, -4);
  columns.push_decimal<numeric::decimal128>(ints(31), valid, -10);
  columns.push_timestamp<cudf::timestamp_D>(ints(37), valid);
  columns.push_timestamp<cudf::timestamp_s>(ints(41), valid);
  columns.push_timestamp<cudf::timestamp_ms>(ints(43), valid);
  columns.push_timestamp<cudf::timestamp_us>(ints(47), valid);
  columns.push_timestamp<cudf::timestamp_ns>(ints(53), valid);
  {
    auto const values = ints(59);
    std::vector<cudf::duration_ms::rep> typed(values.begin(), values.end());
    columns.views.push_back(
      columns.own(cudf::test::fixed_width_column_wrapper<cudf::duration_ms, cudf::duration_ms::rep>(
                    typed.begin(), typed.end(), valid)
                    .release()));
  }
  auto const push_duration = [&]<typename Duration>(Duration, int factor) {
    auto const values = ints(factor);
    std::vector<typename Duration::rep> typed(values.begin(), values.end());
    columns.views.push_back(
      columns.own(cudf::test::fixed_width_column_wrapper<Duration, typename Duration::rep>(
                    typed.begin(), typed.end(), valid)
                    .release()));
  };
  push_duration(cudf::duration_s{}, 57);
  push_duration(cudf::duration_us{}, 61);
  push_duration(cudf::duration_ns{}, 67);
  std::vector<std::string> texts(rows);
  for (int i = 0; i < rows; ++i) {
    texts[i] = std::string(static_cast<std::size_t>(i % 9), static_cast<char>('a' + i % 26));
  }
  columns.views.push_back(
    columns.own(cudf::test::strings_column_wrapper(texts.begin(), texts.end(), valid).release()));
  columns.views.push_back(columns.own(make_large_strings(texts, null_rows)));
  // Nullable without NULLs: the null mask exists, the null count is 0.
  auto const all_valid = cudf::test::iterators::no_nulls();
  columns.push_fixed<std::int64_t>(ints(61), all_valid);
  columns.push_fixed<bool>(ints(3), all_valid);
  columns.views.push_back(columns.own(
    cudf::test::strings_column_wrapper(texts.begin(), texts.end(), all_valid).release()));
  // All NULL.
  auto const all_null = cudf::test::iterators::all_nulls();
  columns.push_fixed<std::int32_t>(ints(67), all_null);
  columns.views.push_back(columns.own(
    cudf::test::strings_column_wrapper(texts.begin(), texts.end(), all_null).release()));
  // Without a null mask.
  {
    auto const values = ints(71);
    columns.views.push_back(
      columns.own(cudf::test::fixed_width_column_wrapper<std::int64_t>(values.begin(), values.end())
                    .release()));
    columns.views.push_back(
      columns.own(cudf::test::strings_column_wrapper(texts.begin(), texts.end()).release()));
    std::vector<bool> flags;
    for (auto const value : values) {
      flags.push_back(value % 3 == 0);
    }
    columns.views.push_back(columns.own(
      cudf::test::fixed_width_column_wrapper<bool>(flags.begin(), flags.end()).release()));
  }
}

}  // namespace

// P-RESULT v2: every slice the result path sends is byte for byte the encoding of the old host
// copy of its rows (compacted, `cudf::to_arrow_host`, `to_arrow_ipc`), so a client decodes the same
// values, NULLs, types and nullability. Columns: every flat result type (signed and unsigned
// integers, floats, BOOL8, the three decimals, timestamps, durations, STRING with INT32 and INT64
// offsets), nullable with NULLs inside null-mask words, nullable without NULLs (the mask is there,
// the count is 0), all NULL, and without a mask. Views as root tasks deliver them: sliced at row 3,
// an empty view between two others, and a view sliced in the middle of a null-mask word. Slice
// sizes from one row per slice to one slice per view, and a message bound that halves slices.
// A result with a LIST column, which only the old host copy handles, is checked the same way.
// The test is portable: it compares against the reference encoding, not against the new code.
TEST_F(PlanExecutorTest, SendsEverySliceByteIdenticalToTheReferenceHostCopy)
{
  constexpr int rows = 77;
  std::vector<int> const null_rows{1, 5, 6, 9, 13, 19, 22, 29, 35, 40, 47, 53, 59, 64, 71, 76};
  template_columns columns;
  push_every_flat_type(rows, null_rows, columns);
  cudf::table_view const whole(columns.views);
  ASSERT_EQ(whole.num_columns(), 33);

  // Rows [3, 37), none, [37, 77): the second view starts at row 37, inside a null-mask word.
  auto const parts = cudf::slice(whole, {3, 37, 37, 37, 37, rows});
  std::vector<cudf::table_view> const views{parts[0], parts[1], parts[2]};
  for (std::int64_t const slice_bytes : {std::int64_t{1},
                                         std::int64_t{64},
                                         std::int64_t{700},
                                         std::int64_t{4096},
                                         std::int64_t{1} << 30}) {
    auto const slices = send_all(views, slice_bytes, gqe::rpc::max_result_message_bytes);
    if (slice_bytes == 1) { EXPECT_EQ(slices.size(), static_cast<std::size_t>(rows - 3)); }
    if (slice_bytes == std::int64_t{1} << 30) { EXPECT_EQ(slices.size(), 2U); }
    expect_reference_bytes(views, slices, "slice_bytes " + std::to_string(slice_bytes));
  }
  // Halving: each whole view's slice exceeds the bound and is halved, rows of other slices
  // follow in order.
  {
    auto const whole_slices =
      send_all(views, std::int64_t{1} << 30, gqe::rpc::max_result_message_bytes);
    ASSERT_EQ(whole_slices.size(), 2U);
    auto const bound  = static_cast<std::int64_t>(whole_slices[1].size()) * 2 / 3;
    auto const slices = send_all(views, std::int64_t{1} << 30, bound);
    EXPECT_GT(slices.size(), 2U);
    expect_reference_bytes(views, slices, "halving");
  }
  // Many slices of one wide view of 6000 rows, so that the pipelined sender delivers some of them
  // (it starts after 8 slices' worth of bytes and takes slices of at most 2 slice sizes; the IPC
  // metadata of 33 fields fits a 32 KiB slice many times over).
  {
    constexpr int wide_rows = 6000;
    std::vector<int> wide_nulls;
    for (int i = 0; i < wide_rows; ++i) {
      if (i % 7 == 1 || i % 64 == 63) { wide_nulls.push_back(i); }
    }
    template_columns wide_columns;
    push_every_flat_type(wide_rows, wide_nulls, wide_columns);
    cudf::table_view const wide(wide_columns.views);
    ASSERT_EQ(wide.num_columns(), 33);
    // Sliced at row 5, inside a null-mask word.
    std::vector<cudf::table_view> const one{cudf::slice(wide, {5, wide_rows}).front()};
    std::int64_t const slice_bytes = std::int64_t{32} << 10;
    auto const caller              = std::this_thread::get_id();
    std::vector<std::string> slices;
    std::size_t on_sender = 0;
    auto const sent =
      gqe::task_manager::send_result_views(one,
                                           slice_bytes,
                                           gqe::rpc::max_result_message_bytes,
                                           cudf::get_default_stream(),
                                           cudf::get_current_device_resource_ref(),
                                           [&](std::string ipc) {
                                             if (std::this_thread::get_id() != caller) {
                                               ++on_sender;
                                             }
                                             slices.push_back(std::move(ipc));
                                           });
    ASSERT_EQ(sent, static_cast<std::int64_t>(slices.size()));
    EXPECT_GT(slices.size(), 16U);
    EXPECT_GT(on_sender, 0U) << "no slice was delivered by the sender thread";
    expect_reference_bytes(one, slices, "one wide view, 32 KiB");
  }

  // A LIST column next to flat columns.
  cudf::test::lists_column_wrapper<std::int32_t> lists{
    {1, 2}, {}, {3}, {4, 5, 6}, {7}, {8, 9}, {10}, {}, {11, 12}, {13}};
  cudf::test::fixed_width_column_wrapper<std::int64_t> keys({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                                                            {1, 0, 1, 1, 0, 1, 1, 1, 0, 1});
  cudf::test::strings_column_wrapper words({"a", "bb", "", "ccc", "d", "ee", "f", "", "gg", "h"},
                                           {1, 1, 0, 1, 1, 1, 0, 1, 1, 1});
  cudf::table_view const with_list({keys, lists, words});
  auto const list_parts = cudf::slice(with_list, {1, 10});
  std::vector<cudf::table_view> const list_views{list_parts[0]};
  for (std::int64_t const slice_bytes : {std::int64_t{1}, std::int64_t{1} << 30}) {
    auto const slices = send_all(list_views, slice_bytes, gqe::rpc::max_result_message_bytes);
    expect_reference_bytes(list_views, slices, "list, slice_bytes " + std::to_string(slice_bytes));
  }
}

namespace {

/**
 * @brief A device resource whose `fail_at`-th nonempty allocation (1-based) throws
 * `rmm::out_of_memory`, as an exhausted pool does; 0 never fails. Counts every nonempty one.
 */
class nth_allocation_fails {
 public:
  struct state {
    std::atomic<int> allocations{0};
    int fail_at{0};
  };

  nth_allocation_fails(rmm::device_async_resource_ref upstream, std::shared_ptr<state> shared)
    : _upstream(upstream), _state(std::move(shared))
  {
  }

  void* allocate(cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    if (bytes > 0 && ++_state->allocations == _state->fail_at) {
      throw rmm::out_of_memory("nth_allocation_fails: injected allocation failure");
    }
    return _upstream.allocate(stream, bytes, alignment);
  }

  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    _upstream.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    return allocate(cuda::stream_ref{cudf::get_default_stream().get()}, bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    deallocate(cuda::stream_ref{cudf::get_default_stream().get()}, ptr, bytes, alignment);
  }

  friend void get_property(nth_allocation_fails const&, cuda::mr::device_accessible) noexcept {}

  [[nodiscard]] bool operator==(nth_allocation_fails const& other) const noexcept
  {
    return _state == other._state;
  }
  [[nodiscard]] bool operator!=(nth_allocation_fails const& other) const noexcept
  {
    return !(*this == other);
  }

 private:
  rmm::device_async_resource_ref _upstream;
  std::shared_ptr<state> _state;
};

}  // namespace

// P-RESULT v2 under memory pressure: when staging the next range ahead fails to allocate, the
// result is still sent, one range at a time, byte for byte as before. Every staging of a range
// allocates from `mr` (BOOL8 values bit-packed on the device; the nullable column's mask shifted
// for a slice that starts inside a mask word), so failing the n-th allocation hits either the
// range being sent (the result fails, as before) or a range staged ahead (it must not).
TEST_F(PlanExecutorTest, SendsTheResultWhenStagingAheadFailsToAllocate)
{
  constexpr int rows = 300;
  std::vector<std::int64_t> values(rows);
  std::vector<bool> flags(rows);
  for (int i = 0; i < rows; ++i) {
    values[i] = i * 7 - 100;
    flags[i]  = i % 3 == 0;
  }
  cudf::test::fixed_width_column_wrapper<bool> flag_column(flags.begin(), flags.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> value_column(
    values.begin(), values.end(), cudf::test::iterators::nulls_at({1, 2, 70, 150, 299}));
  cudf::table_view const whole({flag_column, value_column});
  std::vector<cudf::table_view> const views{cudf::slice(whole, {3, rows}).front()};
  std::int64_t const slice_bytes = 600;  // About 9 bytes a row: 5 ranges.

  auto const reference = send_all(views, slice_bytes, gqe::rpc::max_result_message_bytes);
  ASSERT_GE(reference.size(), 4U);
  expect_reference_bytes(views, reference, "no failure");

  int recovered = 0;
  for (int fail_at = 1; fail_at <= 24; ++fail_at) {
    auto shared     = std::make_shared<nth_allocation_fails::state>();
    shared->fail_at = fail_at;
    cuda::mr::any_resource<cuda::mr::device_accessible> failing{
      nth_allocation_fails{cudf::get_current_device_resource_ref(), shared}};
    std::vector<std::string> slices;
    bool failed = false;
    try {
      std::ignore = gqe::task_manager::send_result_views(
        views,
        slice_bytes,
        gqe::rpc::max_result_message_bytes,
        cudf::get_default_stream(),
        failing,
        [&](std::string ipc) { slices.push_back(std::move(ipc)); });
    } catch (rmm::bad_alloc const&) {
      failed = true;
    }
    if (failed) { continue; }
    EXPECT_EQ(slices, reference) << "fail_at " << fail_at;
    if (shared->allocations.load() >= fail_at) { ++recovered; }
  }
  EXPECT_GT(recovered, 0) << "no injected failure of a range staged ahead was recovered";
}

// P-RESULT v2: an empty result (two empty views) is one slice, byte for byte the reference encoding
// of its schema without rows.
TEST_F(PlanExecutorTest, SendsAnEmptyResultByteIdenticalToTheReferenceHostCopy)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> key_column{};
  cudf::test::fixed_width_column_wrapper<bool> flag_column{};
  cudf::test::strings_column_wrapper text_column{};
  cudf::table_view const empty({key_column, flag_column, text_column});
  std::vector<cudf::table_view> const views{empty, empty};
  auto const slices = send_all(views, 1, gqe::rpc::max_result_message_bytes);
  ASSERT_EQ(slices.size(), 1U);
  EXPECT_EQ(slices[0], reference_slice_ipc(empty, {0, 0}));
}

namespace {

/// The old host copy of @p view (compacted, `cudf_table_to_arrow`), the reference batch.
std::shared_ptr<arrow::RecordBatch> reference_batch(cudf::table_view const& view)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  std::vector<std::string> names;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    names.push_back("column_" + std::to_string(i));
  }
  auto const compacted = gqe::task_manager::compact_sliced_strings(view, stream, mr);
  return gqe::utility::cudf_table_to_arrow(
    std::span<cudf::table_view const>(&compacted.view, 1), names, stream, mr);
}

std::vector<std::string> column_names_of(cudf::table_view const& view)
{
  std::vector<std::string> names;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    names.push_back("column_" + std::to_string(i));
  }
  return names;
}

/// Expects @p batch to be the reference batch of its rows: equal values and schema, the same
/// buffers (presence and sizes) per column, and the same IPC bytes.
void expect_same_host_copy(arrow::RecordBatch const& batch, arrow::RecordBatch const& reference)
{
  ASSERT_TRUE(batch.schema()->Equals(*reference.schema(), /*check_metadata=*/true))
    << batch.schema()->ToString() << "\nvs\n"
    << reference.schema()->ToString();
  EXPECT_TRUE(batch.Equals(reference)) << batch.ToString() << "\nvs\n" << reference.ToString();
  ASSERT_EQ(batch.num_columns(), reference.num_columns());
  for (int i = 0; i < batch.num_columns(); ++i) {
    auto const& got  = *batch.column_data(i);
    auto const& want = *reference.column_data(i);
    EXPECT_EQ(got.offset, want.offset) << "column " << i;
    EXPECT_EQ(got.null_count.load(), want.null_count.load()) << "column " << i;
    ASSERT_EQ(got.buffers.size(), want.buffers.size()) << "column " << i;
    for (std::size_t b = 0; b < got.buffers.size(); ++b) {
      EXPECT_EQ(got.buffers[b] == nullptr, want.buffers[b] == nullptr)
        << "column " << i << " buffer " << b;
      if (got.buffers[b] != nullptr && want.buffers[b] != nullptr) {
        EXPECT_EQ(got.buffers[b]->size(), want.buffers[b]->size())
          << "column " << i << " buffer " << b;
      }
    }
  }
  EXPECT_EQ(gqe::rpc::to_arrow_ipc(batch), gqe::rpc::to_arrow_ipc(reference));
}

}  // namespace

// P-RESULT v2: only views with rows and columns, all of them flat (fixed width or STRING), are
// staged in pinned memory; LIST (and every other nested type) keeps the old host copy.
TEST_F(PlanExecutorTest, PinnedResultSliceSupportsOnlyFlatColumns)
{
  using gqe::task_manager::pinned_result_slice;
  cudf::test::fixed_width_column_wrapper<std::int64_t> keys({1, 2, 3});
  cudf::test::fixed_width_column_wrapper<bool> flags({true, false, true});
  cudf::test::strings_column_wrapper words({"a", "", "ccc"});
  cudf::test::fixed_point_column_wrapper<std::int32_t> prices({100, 200, 300},
                                                              numeric::scale_type{-2});
  cudf::test::lists_column_wrapper<std::int32_t> lists{{1}, {}, {2, 3}};
  EXPECT_TRUE(pinned_result_slice::supports(cudf::table_view({keys, flags, words, prices})));
  EXPECT_FALSE(pinned_result_slice::supports(cudf::table_view({keys, lists})));
  EXPECT_FALSE(pinned_result_slice::supports(cudf::slice(cudf::table_view({keys}), {1, 1})[0]));
  EXPECT_FALSE(pinned_result_slice::supports(cudf::table_view(std::vector<cudf::column_view>{})));
}

// P-RESULT v2: a staged slice is the old host copy of its rows: same schema, values, NULLs,
// buffers (presence and sizes) and IPC bytes. Slices start inside a null-mask word and inside a
// sliced STRING column. Two slices are staged before either is finished, and finished out of
// order; the batch outlives its staging object; a staging that is never finished is destroyed
// safely.
TEST_F(PlanExecutorTest, PinnedResultSliceIsTheHostCopyOfItsRows)
{
  using gqe::task_manager::pinned_result_slice;
  constexpr int rows = 45;
  std::vector<int> const null_rows{0, 3, 8, 9, 15, 21, 30, 31, 44};
  auto const valid = cudf::test::iterators::nulls_at(null_rows);
  std::vector<std::int64_t> values(rows);
  std::vector<bool> flags(rows);
  std::vector<std::string> texts(rows);
  std::vector<__int128_t> wide(rows);
  for (int i = 0; i < rows; ++i) {
    values[i] = i * 37 - 400;
    flags[i]  = i % 3 == 1;
    texts[i]  = std::string(static_cast<std::size_t>(i % 7), static_cast<char>('k' + i % 11));
    wide[i]   = static_cast<__int128_t>(values[i]) * 1'000'000'007 * 1'000'000'009;
  }
  cudf::test::fixed_width_column_wrapper<std::int64_t> value_column(
    values.begin(), values.end(), valid);
  cudf::test::fixed_width_column_wrapper<bool> flag_column(flags.begin(), flags.end(), valid);
  cudf::test::strings_column_wrapper text_column(texts.begin(), texts.end(), valid);
  cudf::test::fixed_point_column_wrapper<__int128_t> wide_column(
    wide.begin(), wide.end(), valid, numeric::scale_type{-6});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep> time_column(
    values.begin(), values.end());
  cudf::table_view const whole({value_column, flag_column, text_column, wide_column, time_column});
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const names  = column_names_of(whole);

  auto const parts = cudf::slice(whole, {0, rows, 5, 20, 20, 44, 44, rows});
  for (auto const& part : parts) {
    ASSERT_TRUE(pinned_result_slice::supports(part));
  }
  {
    // Two staged at once, finished in reverse order.
    auto first              = std::make_unique<pinned_result_slice>(parts[1], names, stream, mr);
    auto second             = std::make_unique<pinned_result_slice>(parts[2], names, stream, mr);
    auto const second_batch = second->finish();
    second.reset();  // The batch keeps its pinned memory.
    auto const first_batch = first->finish();
    first.reset();
    expect_same_host_copy(*first_batch, *reference_batch(parts[1]));
    expect_same_host_copy(*second_batch, *reference_batch(parts[2]));
  }
  for (auto const& part : {parts[0], parts[3]}) {
    pinned_result_slice staging(part, names, stream, mr);
    expect_same_host_copy(*staging.finish(), *reference_batch(part));
  }
  // Destroyed without `finish` (a failure while it was staged).
  {
    pinned_result_slice unfinished(parts[0], names, stream, mr);
  }
  {
    pinned_result_slice staging(parts[3], names, stream, mr);
    std::ignore = staging.finish();
    EXPECT_THROW(std::ignore = staging.finish(), std::logic_error);
  }
}

// ----- CP7 result path v3: send_result_views through a result region -----

namespace {

/// A result region in page-locked host memory, as the task manager's registered segment mapping.
struct pinned_region {
  explicit pinned_region(std::int64_t bytes) : bytes(bytes)
  {
    void* memory = nullptr;
    EXPECT_EQ(cudaMallocHost(&memory, static_cast<std::size_t>(bytes)), cudaSuccess);
    data = static_cast<std::byte*>(memory);
  }
  ~pinned_region() { std::ignore = cudaFreeHost(data); }
  pinned_region(pinned_region const&)            = delete;
  pinned_region& operator=(pinned_region const&) = delete;

  std::byte* data = nullptr;
  std::int64_t bytes;
};

/// What a v3 send delivered: the transports in stream order, and the rows decoded as the node
/// manager decodes them.
struct shared_delivery {
  std::string kinds;  ///< One letter per slice: 's' shared, 'g' gRPC.
  std::int64_t sent = 0;
  std::int64_t used = 0;  ///< The region's bytes in use afterwards.
  std::shared_ptr<arrow::RecordBatch> rows;
  /// Review r1: every batch as the node manager holds it, serialized as v2 serializes a slice
  /// (a gRPC slice as it arrived; a shared one by `to_arrow_ipc` of the batch over the region).
  std::vector<std::string> batch_ipc;
};

shared_delivery send_shared(std::vector<cudf::table_view> const& views,
                            std::int64_t slice_bytes,
                            pinned_region& region,
                            std::int64_t max_message_bytes = gqe::rpc::max_result_message_bytes,
                            bool batch_readbacks           = true)
{
  shared_delivery delivery;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  std::int64_t shared_end = 0;
  gqe::task_manager::service::result_transport transport;
  transport.send_ipc = [&](std::string ipc) {
    delivery.kinds += 'g';
    delivery.batch_ipc.push_back(ipc);
    for (auto& batch : gqe::rpc::read_result_slice(std::move(ipc))) {
      batches.push_back(all_nullable(batch));
    }
  };
  transport.send_shared = [&](gqe::proto::SharedResultSlice slice) {
    delivery.kinds += 's';
    // As the node manager: validated against the region, built over it without a copy.
    auto const batch = gqe::rpc::read_shared_slice(
      slice, shared_end, region.bytes, [&](std::int64_t offset, std::int64_t size) {
        return std::make_shared<arrow::Buffer>(
          reinterpret_cast<std::uint8_t const*>(region.data) + offset, size);
      });
    delivery.batch_ipc.push_back(gqe::rpc::to_arrow_ipc(*batch));
    batches.push_back(all_nullable(batch));
    shared_end = slice.offset() + slice.bytes();
  };
  transport.region_bytes = region.bytes;
  gqe::task_manager::result_region_writer writer(region.data, region.bytes);
  delivery.sent = gqe::task_manager::send_result_views(views,
                                                       slice_bytes,
                                                       max_message_bytes,
                                                       cudf::get_default_stream(),
                                                       cudf::get_current_device_resource_ref(),
                                                       writer,
                                                       transport,
                                                       "test-query",
                                                       batch_readbacks);
  delivery.used = writer.used();
  if (!batches.empty()) {
    delivery.rows =
      arrow::Table::FromRecordBatches(batches).ValueOrDie()->CombineChunksToBatch().ValueOrDie();
  }
  return delivery;
}

/// The slices of the v2 path (off switch), one batch each: the reference bytes.
std::vector<std::string> send_v2_slices(
  std::vector<cudf::table_view> const& views,
  std::int64_t slice_bytes,
  std::int64_t max_message_bytes = gqe::rpc::max_result_message_bytes,
  bool batch_readbacks           = true)
{
  std::vector<std::string> slices;
  std::ignore = gqe::task_manager::send_result_views(
    views,
    slice_bytes,
    max_message_bytes,
    cudf::get_default_stream(),
    cudf::get_current_device_resource_ref(),
    [&](std::string ipc) { slices.push_back(std::move(ipc)); },
    batch_readbacks);
  return slices;
}

/// The rows of the v2 path (off switch): the reference.
std::shared_ptr<arrow::RecordBatch> send_v2(std::vector<cudf::table_view> const& views,
                                            std::int64_t slice_bytes)
{
  return rows_of(send_v2_slices(views, slice_bytes));
}

/// Checks that @p delivery's batches are, one for one, v2's slices: the same boundaries, buffer
/// sizes, schema flags and bytes.
void expect_v2_batches(shared_delivery const& delivery, std::vector<std::string> const& v2)
{
  ASSERT_EQ(delivery.batch_ipc.size(), v2.size()) << delivery.kinds;
  for (std::size_t i = 0; i < v2.size(); ++i) {
    EXPECT_EQ(delivery.batch_ipc[i], v2[i])
      << "batch " << i << " (" << delivery.kinds[i] << ") differs from v2's";
  }
}

/// @p rows rows whose average size changes half-way: short strings, then long ones. A result
/// resumed half-way on the gRPC path would be replanned at another average (review r1).
struct skewed_result {
  explicit skewed_result(int rows)
  {
    std::vector<std::int64_t> values(static_cast<std::size_t>(rows));
    std::vector<std::string> texts(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) {
      values[i] = i;
      texts[i]  = std::string(i < rows / 2 ? 1 : 60, static_cast<char>(0x61 + i % 26));
    }
    auto const valid = cudf::test::iterators::nulls_at({3, rows / 2, rows - 2});
    columns.push_fixed<std::int64_t>(values, cudf::test::iterators::no_nulls());
    columns.push_fixed<std::int32_t>(values, valid);
    columns.views.push_back(
      columns.own(cudf::test::strings_column_wrapper(texts.begin(), texts.end(), valid).release()));
    whole = cudf::table_view(columns.views);
  }
  template_columns columns;
  cudf::table_view whole;
};

/// A wide flat result of @p rows rows: INT64 keys, nullable INT32, BOOL, DECIMAL128, strings.
struct flat_result {
  explicit flat_result(int rows)
  {
    std::vector<std::int64_t> values(static_cast<std::size_t>(rows));
    std::vector<std::string> texts(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) {
      values[i] = i * 7 - 3000;
      texts[i]  = std::string(static_cast<std::size_t>(i % 13), static_cast<char>(0x61 + i % 26));
      if (i % 17 == 0) { texts[i] = "\xc3\xa9\xe2\x82\xac"; }  // Bytes over 0x7F.
    }
    auto const valid = cudf::test::iterators::nulls_at({1, 9, 64, 65, 1000, rows - 1});
    auto const none  = cudf::test::iterators::no_nulls();
    columns.push_fixed<std::int64_t>(values, none);
    columns.push_fixed<std::int32_t>(values, valid);
    columns.push_fixed<bool>(values, valid);
    columns.push_decimal<numeric::decimal128>(values, valid, -6);
    columns.views.push_back(
      columns.own(cudf::test::strings_column_wrapper(texts.begin(), texts.end(), valid).release()));
    whole = cudf::table_view(columns.views);
  }
  template_columns columns;
  cudf::table_view whole;
};

}  // namespace

// Many slices of a large result all go through the region, in order, and decode to exactly the
// rows of the v2 path; the views are sliced and an empty view lies between them.
TEST_F(PlanExecutorTest, SendResultViewsSharedRegionLargeManySlices)
{
  constexpr int rows = 200'000;
  flat_result const result(rows);
  auto const parts = cudf::slice(result.whole, {5, 90'000, 90'000, 90'000, 90'000, rows});
  std::vector<cudf::table_view> const views{parts[0], parts[1], parts[2]};
  pinned_region region(std::int64_t{64} << 20);
  for (std::int64_t const slice_bytes : {std::int64_t{64} << 10, std::int64_t{1} << 20}) {
    auto const delivery = send_shared(views, slice_bytes, region);
    EXPECT_GT(delivery.kinds.size(), 4U) << "slice_bytes " << slice_bytes;
    EXPECT_EQ(delivery.kinds, std::string(delivery.kinds.size(), 's'));
    EXPECT_EQ(delivery.sent, static_cast<std::int64_t>(delivery.kinds.size()));
    ASSERT_NE(delivery.rows, nullptr);
    ASSERT_EQ(delivery.rows->num_rows(), rows - 5);
    EXPECT_TRUE(delivery.rows->Equals(*send_v2(views, slice_bytes)))
      << "slice_bytes " << slice_bytes;
    expect_v2_batches(delivery, send_v2_slices(views, slice_bytes));
    EXPECT_GT(delivery.used, 0);
  }
}

// An empty result is the schema-only IPC slice of v2; the region is not used.
TEST_F(PlanExecutorTest, SendResultViewsSharedRegionEmptyResult)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> key_column{};
  cudf::test::strings_column_wrapper text_column{};
  cudf::table_view const empty({key_column, text_column});
  std::vector<cudf::table_view> const views{empty, empty};
  pinned_region region(std::int64_t{1} << 20);
  auto const delivery = send_shared(views, 1, region);
  EXPECT_EQ(delivery.kinds, "g");
  EXPECT_EQ(delivery.sent, 1);
  EXPECT_EQ(delivery.used, 0);
  ASSERT_NE(delivery.rows, nullptr);
  EXPECT_EQ(delivery.rows->num_rows(), 0);
  EXPECT_EQ(delivery.rows->num_columns(), 2);
}

// A region too small for the result: the slices that fit go through it, then every later slice
// takes the gRPC path (never shared after gRPC), with exactly the rows of v2.
TEST_F(PlanExecutorTest, SendResultViewsSharedRegionOverflowFallsBackMidResult)
{
  constexpr int rows = 50'000;
  flat_result const result(rows);
  std::vector<cudf::table_view> const views{result.whole};
  constexpr std::int64_t slice_bytes = std::int64_t{64} << 10;
  pinned_region region(std::int64_t{256} << 10);  // About three slices.
  auto const delivery   = send_shared(views, slice_bytes, region);
  auto const first_grpc = delivery.kinds.find('g');
  ASSERT_NE(first_grpc, std::string::npos) << delivery.kinds;
  EXPECT_GT(first_grpc, 0U) << "no slice went through the region: " << delivery.kinds;
  EXPECT_EQ(delivery.kinds.find('s', first_grpc), std::string::npos) << delivery.kinds;
  EXPECT_LE(delivery.used, region.bytes);
  ASSERT_NE(delivery.rows, nullptr);
  ASSERT_EQ(delivery.rows->num_rows(), rows);
  EXPECT_TRUE(delivery.rows->Equals(*send_v2(views, slice_bytes)));
  expect_v2_batches(delivery, send_v2_slices(views, slice_bytes));
}

// Review r1 (major): after the region overflows, the rest keeps v2's planned ranges. The rows'
// average size changes half-way, so a rest replanned on its own average would be cut elsewhere.
// Every batch is v2's, byte for byte, whatever the region's size.
TEST_F(PlanExecutorTest, SendResultViewsSharedRegionResumesV2RangesAfterOverflow)
{
  constexpr int rows = 40'000;
  skewed_result const result(rows);
  std::vector<cudf::table_view> const views{cudf::slice(result.whole, {7, rows}).front()};
  constexpr std::int64_t slice_bytes = std::int64_t{16} << 10;
  auto const v2                      = send_v2_slices(views, slice_bytes);
  ASSERT_GT(v2.size(), 8U);
  for (std::int64_t const region_bytes :
       {std::int64_t{40} << 10, std::int64_t{100} << 10, std::int64_t{400} << 10}) {
    SCOPED_TRACE(region_bytes);
    pinned_region region(region_bytes);
    auto const delivery   = send_shared(views, slice_bytes, region);
    auto const first_grpc = delivery.kinds.find('g');
    ASSERT_NE(first_grpc, std::string::npos) << delivery.kinds;
    EXPECT_GT(first_grpc, 0U) << delivery.kinds;
    EXPECT_EQ(delivery.kinds.find('s', first_grpc), std::string::npos) << delivery.kinds;
    expect_v2_batches(delivery, v2);
  }
}

// Review r1 (major): v2 halves a range whose IPC exceeds the message bound; a shared slice is
// never halved, so such a range (and the rest) takes the v2 path and is halved exactly as there.
TEST_F(PlanExecutorTest, SendResultViewsSharedRegionOversizedSliceTakesV2Halving)
{
  constexpr int rows = 20'000;
  skewed_result const result(rows);
  std::vector<cudf::table_view> const views{result.whole};
  constexpr std::int64_t slice_bytes = std::int64_t{16} << 10;
  // A bound between the IPC sizes of a short-row and a long-row range, from v2's own slices.
  auto const unbounded = send_v2_slices(views, slice_bytes);
  ASSERT_GT(unbounded.size(), 4U);
  auto const short_size = static_cast<std::int64_t>(unbounded.front().size());
  auto const long_size  = static_cast<std::int64_t>(unbounded[unbounded.size() - 2].size());
  ASSERT_LT(short_size, long_size);
  auto const bound = (short_size + long_size) / 2;
  auto const v2    = send_v2_slices(views, slice_bytes, bound);
  ASSERT_GT(v2.size(), unbounded.size()) << "v2 halved no range";
  pinned_region region(std::int64_t{16} << 20);
  auto const delivery   = send_shared(views, slice_bytes, region, bound);
  auto const first_grpc = delivery.kinds.find('g');
  ASSERT_NE(first_grpc, std::string::npos) << delivery.kinds;
  EXPECT_GT(first_grpc, 0U) << delivery.kinds;
  EXPECT_EQ(delivery.kinds.find('s', first_grpc), std::string::npos) << delivery.kinds;
  expect_v2_batches(delivery, v2);
}

// Without a region (GQE_RESULT_SHARED_MEMORY off, a write plan, no room) the executor's transport
// has no shared path, and the v3 overload refuses a transport without one.
TEST_F(PlanExecutorTest, SendResultViewsSharedRegionNoRegion)
{
  std::vector<std::string> slices;
  gqe::task_manager::service::result_transport const transport(
    [&](std::string ipc) { slices.push_back(std::move(ipc)); });
  EXPECT_FALSE(transport.has_region());
  flat_result const result(100);
  std::vector<cudf::table_view> const views{result.whole};
  pinned_region region(std::int64_t{1} << 20);
  gqe::task_manager::result_region_writer writer(region.data, region.bytes);
  EXPECT_THROW(
    std::ignore = gqe::task_manager::send_result_views(views,
                                                       1024,
                                                       gqe::rpc::max_result_message_bytes,
                                                       cudf::get_default_stream(),
                                                       cudf::get_current_device_resource_ref(),
                                                       writer,
                                                       transport),
    std::invalid_argument);
  EXPECT_TRUE(slices.empty());
}

// A result with a column outside the flat types (LIST) takes the gRPC path from its first slice.
// CP7 (build-115): every slice of a sliced LIST column, and of a STRUCT holding one, is a valid
// Arrow batch and the slices concatenate to the rows. Before, `cudf::to_arrow_host` kept a slice's
// list offsets unshifted (first offset > 0) and Arrow's IPC writer cut the child without rebasing
// them, so the slice read back failed validation ("Offset invariant failure") and concatenating
// the slices aborted ("array slice would exceed array length").
TEST_F(PlanExecutorTest, SlicedNestedColumnsGiveValidSlices)
{
  cudf::test::lists_column_wrapper<std::int32_t> lists{
    {1, 2}, {}, {3}, {4, 5, 6}, {7}, {8, 9}, {10}, {}, {11, 12}, {13}};
  cudf::test::fixed_width_column_wrapper<std::int64_t> keys({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                                                            {1, 0, 1, 1, 0, 1, 1, 1, 0, 1});
  cudf::test::lists_column_wrapper<std::int32_t> struct_lists{
    {1}, {2, 3}, {}, {4}, {5, 6, 7}, {8}, {}, {9}, {10, 11}, {12}};
  cudf::test::fixed_width_column_wrapper<std::int32_t> struct_ints({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  cudf::test::structs_column_wrapper pairs({struct_ints, struct_lists});
  for (bool const with_struct : {false, true}) {
    SCOPED_TRACE(with_struct ? "STRUCT holding a LIST" : "LIST");
    cudf::table_view const table =
      with_struct ? cudf::table_view({keys, pairs}) : cudf::table_view({keys, lists});
    // A view at a non-zero offset, as a result view cut from a larger column.
    std::vector<cudf::table_view> const views{cudf::slice(table, {2, 10}).front()};
    for (std::int64_t const slice_bytes :
         {std::int64_t{1}, std::int64_t{32}, std::int64_t{1} << 30}) {
      SCOPED_TRACE(slice_bytes);
      std::vector<std::string> slices;
      std::ignore = gqe::task_manager::send_result_views(
        views,
        slice_bytes,
        gqe::rpc::max_result_message_bytes,
        cudf::get_default_stream(),
        cudf::get_current_device_resource_ref(),
        [&](std::string ipc) { slices.push_back(std::move(ipc)); });
      ASSERT_FALSE(slices.empty());
      std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
      for (std::size_t i = 0; i < slices.size(); ++i) {
        for (auto const& batch : gqe::rpc::read_result_slice(slices[i])) {
          auto const valid = batch->ValidateFull();
          ASSERT_TRUE(valid.ok()) << "slice " << i << ": " << valid.ToString();
          batches.push_back(all_nullable(batch));
        }
      }
      auto const table_result = arrow::Table::FromRecordBatches(batches);
      ASSERT_TRUE(table_result.ok()) << table_result.status().ToString();
      auto const combined = (*table_result)->CombineChunksToBatch();
      ASSERT_TRUE(combined.ok()) << combined.status().ToString();
      auto const whole = all_nullable(rows_at_once(views.front()));
      ASSERT_TRUE(whole->ValidateFull().ok());
      EXPECT_TRUE((*combined)->Equals(*whole)) << (*combined)->ToString() << "\n"
                                               << whole->ToString();
    }
  }
}

TEST_F(PlanExecutorTest, SendResultViewsSharedRegionNonFlatTypesFallBack)
{
  cudf::test::lists_column_wrapper<std::int32_t> lists{
    {1, 2}, {}, {3}, {4, 5, 6}, {7}, {8, 9}, {10}, {}, {11, 12}, {13}};
  cudf::test::fixed_width_column_wrapper<std::int64_t> keys({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                                                            {1, 0, 1, 1, 0, 1, 1, 1, 0, 1});
  cudf::table_view const with_list({keys, lists});
  std::vector<cudf::table_view> const views{with_list};
  pinned_region region(std::int64_t{1} << 20);
  auto const delivery = send_shared(views, 32, region);
  EXPECT_FALSE(delivery.kinds.empty());
  EXPECT_EQ(delivery.kinds, std::string(delivery.kinds.size(), 'g'));
  EXPECT_EQ(delivery.used, 0);
  ASSERT_NE(delivery.rows, nullptr);
  EXPECT_TRUE(delivery.rows->Equals(*send_v2(views, 32)));
}

// ----- H2 item 4: batched result readbacks (GQE_BATCH_RESULT_READBACKS) -----

namespace {

/// Sends @p views on the v2 path, with or without H2 item 4's batched readbacks.
std::vector<std::string> send_all_with(
  std::vector<cudf::table_view> const& views,
  std::int64_t slice_bytes,
  std::int64_t max_message_bytes,
  bool batch_readbacks,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
{
  std::vector<std::string> slices;
  auto const sent = gqe::task_manager::send_result_views(
    views,
    slice_bytes,
    max_message_bytes,
    cudf::get_default_stream(),
    mr,
    [&](std::string ipc) { slices.push_back(std::move(ipc)); },
    batch_readbacks);
  EXPECT_EQ(sent, static_cast<std::int64_t>(slices.size()));
  return slices;
}

/// @p rows rows of an INT64 key and three STRING columns of the same texts: INT32 offsets with
/// NULLs (inside and across null-mask words), INT64 offsets with the same NULLs, and without a
/// mask. The texts are empty in rows 0 to 4 and in runs of four rows, so that a range can start
/// with empty strings after row 0 or hold only empty ones.
struct string_result {
  explicit string_result(int rows)
  {
    std::vector<std::int64_t> values(static_cast<std::size_t>(rows));
    std::vector<std::string> texts(static_cast<std::size_t>(rows));
    std::vector<int> nulls;
    for (int i = 0; i < rows; ++i) {
      values[i]        = i * 3 - 100;
      bool const empty = i < 5 || (i / 4) % 10 == 3;
      texts[i] =
        empty ? std::string{}
              : std::string(static_cast<std::size_t>(1 + i % 11), static_cast<char>('A' + i % 26));
      if (i % 13 == 2 || (i >= 64 && i < 70)) { nulls.push_back(i); }
    }
    columns.push_fixed<std::int64_t>(values, cudf::test::iterators::no_nulls());
    columns.views.push_back(
      columns.own(cudf::test::strings_column_wrapper(
                    texts.begin(), texts.end(), cudf::test::iterators::nulls_at(nulls))
                    .release()));
    columns.views.push_back(columns.own(make_large_strings(texts, nulls)));
    columns.views.push_back(
      columns.own(cudf::test::strings_column_wrapper(texts.begin(), texts.end()).release()));
    whole = cudf::table_view(columns.views);
  }
  template_columns columns;
  cudf::table_view whole;
};

// Evidence capture (as in qep_chain_task_test).
using evidence_event = gqe::utility::detail::evidence_event;

std::mutex& recorded_events_mutex()
{
  static std::mutex mutex;
  return mutex;
}

std::vector<std::pair<evidence_event, std::string>>& recorded_events()
{
  static std::vector<std::pair<evidence_event, std::string>> events;
  return events;
}

void record_event(evidence_event event, std::string_view message) noexcept
{
  try {
    std::lock_guard const lock{recorded_events_mutex()};
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/// Captures the evidence events while in scope, framed as one query.
class evidence_capture {
 public:
  evidence_capture()
  {
    recorded_events().clear();
    gqe::utility::detail::set_evidence_sink(&record_event);
    _start = gqe::utility::evidence_begin_query();
  }

  ~evidence_capture()
  {
    gqe::utility::evidence_end_query(_start);
    gqe::utility::detail::set_evidence_sink(nullptr);
  }

  evidence_capture(evidence_capture const&)            = delete;
  evidence_capture& operator=(evidence_capture const&) = delete;

  [[nodiscard]] std::vector<std::pair<evidence_event, std::string>> take()
  {
    std::lock_guard const lock{recorded_events_mutex()};
    return std::exchange(recorded_events(), {});
  }

 private:
  gqe::utility::evidence_counters _start{};
};

}  // namespace

// H2 item 4: with batched readbacks (each view sliced once into all its planned ranges, the string
// offsets at their boundaries read back in one batch per view, the ranges staged without device
// copies of their sliced strings), the v2 path sends the same slices, byte for byte, as with
// per-range readbacks, and both are the reference host copy of their rows. Views: every flat type
// sliced at row 3 and inside a null-mask word; STRING views at offset 0 but shorter than their
// columns (the offsets child is longer than rows + 1), at offset 2 with empty first strings (the
// first character offset is 0 after row 0), with INT64 offsets, and whole. Slice sizes from one row
// per slice to one slice per view, halved slices, and the pipelined sender.
TEST_F(PlanExecutorTest, BatchedResultReadbacksSendTheSameSlices)
{
  constexpr auto max_bytes = gqe::rpc::max_result_message_bytes;
  constexpr int rows       = 77;
  std::vector<int> const null_rows{1, 5, 6, 9, 13, 19, 22, 29, 35, 40, 47, 53, 59, 64, 71, 76};
  template_columns columns;
  push_every_flat_type(rows, null_rows, columns);
  cudf::table_view const whole(columns.views);
  auto const parts = cudf::slice(whole, {3, 37, 37, 37, 37, rows});
  string_result const strings(300);
  auto const string_parts = cudf::slice(strings.whole, {0, 150, 2, 290, 150, 300});
  std::vector<std::pair<std::string, std::vector<cudf::table_view>>> const cases{
    {"every flat type", {parts[0], parts[1], parts[2]}},
    {"strings at offset 0, shorter than their columns", {string_parts[0]}},
    {"strings at offset 2, empty first strings; then rows 150 on",
     {string_parts[1], string_parts[2]}},
    {"whole strings", {strings.whole}}};
  for (auto const& [name, views] : cases) {
    SCOPED_TRACE(name);
    for (std::int64_t const slice_bytes : {std::int64_t{1},
                                           std::int64_t{64},
                                           std::int64_t{700},
                                           std::int64_t{4096},
                                           std::int64_t{1} << 30}) {
      SCOPED_TRACE(slice_bytes);
      auto const batched   = send_all_with(views, slice_bytes, max_bytes, true);
      auto const per_range = send_all_with(views, slice_bytes, max_bytes, false);
      EXPECT_EQ(batched, per_range);
      expect_reference_bytes(views, batched, name);
    }
    // Halving: the largest whole slice exceeds the bound.
    auto const whole_slices = send_all_with(views, std::int64_t{1} << 30, max_bytes, true);
    ASSERT_FALSE(whole_slices.empty());
    auto const largest   = std::ranges::max(whole_slices, {}, [](std::string const& slice) {
                           return slice.size();
                         }).size();
    auto const bound     = static_cast<std::int64_t>(largest) * 2 / 3;
    auto const batched   = send_all_with(views, std::int64_t{1} << 30, bound, true);
    auto const per_range = send_all_with(views, std::int64_t{1} << 30, bound, false);
    EXPECT_GT(batched.size(), whole_slices.size());
    EXPECT_EQ(batched, per_range);
    expect_reference_bytes(views, batched, name + ", halving");
  }
  // Many slices of one wide view, so that the pipelined sender delivers some of them.
  {
    constexpr int wide_rows = 6000;
    std::vector<int> wide_nulls;
    for (int i = 0; i < wide_rows; ++i) {
      if (i % 7 == 1 || i % 64 == 63) { wide_nulls.push_back(i); }
    }
    template_columns wide_columns;
    push_every_flat_type(wide_rows, wide_nulls, wide_columns);
    cudf::table_view const wide(wide_columns.views);
    std::vector<cudf::table_view> const one{cudf::slice(wide, {5, wide_rows}).front()};
    std::int64_t const slice_bytes = std::int64_t{32} << 10;
    auto const batched             = send_all_with(one, slice_bytes, max_bytes, true);
    auto const per_range           = send_all_with(one, slice_bytes, max_bytes, false);
    EXPECT_GT(batched.size(), 16U);
    EXPECT_EQ(batched, per_range);
    expect_reference_bytes(one, batched, "one wide view, 32 KiB");
  }
}

// H2 item 4: GQE_BATCH_RESULT_READBACKS is on by default.
TEST_F(PlanExecutorTest, BatchedResultReadbacksAreOnByDefault)
{
  EXPECT_TRUE(gqe::make_optimization_parameters(/*only_defaults=*/true).batch_result_readbacks);
}

// H2 item 4: a slice staged with the character bounds of its STRING columns known (copied as they
// lie, the offsets rebased on the host) is the old host copy of its rows, in pinned memory and in
// a result region, for slices at offset 0, inside a null-mask word, with empty first strings and
// with INT64 offsets. The bounds are those `get_first_and_last_offset` reads.
TEST_F(PlanExecutorTest, PinnedResultSliceWithKnownStringBoundsIsTheHostCopyOfItsRows)
{
  using gqe::task_manager::pinned_result_slice;
  using gqe::task_manager::string_bounds;
  string_result const result(300);
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const names  = column_names_of(result.whole);
  auto const parts =
    cudf::slice(result.whole, {0, 300, 0, 40, 2, 9, 37, 120, 12, 16, 64, 70, 299, 300});
  pinned_region region(std::int64_t{1} << 20);
  for (auto const& part : parts) {
    SCOPED_TRACE(std::to_string(part.column(0).offset()) + " + " + std::to_string(part.num_rows()));
    ASSERT_TRUE(pinned_result_slice::supports(part));
    std::vector<string_bounds> bounds(static_cast<std::size_t>(part.num_columns()));
    for (cudf::size_type c = 0; c < part.num_columns(); ++c) {
      if (part.column(c).type().id() != cudf::type_id::STRING) { continue; }
      auto const [first, last] = cudf::strings::detail::get_first_and_last_offset(
        cudf::strings_column_view(part.column(c)), stream);
      bounds[static_cast<std::size_t>(c)] = {first, last};
    }
    auto const reference = reference_batch(part);
    {
      pinned_result_slice staging(part, names, stream, mr, nullptr, {}, bounds);
      expect_same_host_copy(*staging.finish(), *reference);
    }
    {
      gqe::task_manager::result_region_writer writer(region.data, region.bytes);
      pinned_result_slice staging(part, names, stream, mr, &writer, {}, bounds);
      ASSERT_TRUE(staging.is_in_region());
      auto const layout = staging.finish_shared();
      auto const batch  = gqe::rpc::make_flat_batch(
        layout.schema, layout.rows, layout.columns, [&](std::int64_t offset, std::int64_t size) {
          return std::make_shared<arrow::Buffer>(
            reinterpret_cast<std::uint8_t const*>(region.data) + offset, size);
        });
      expect_same_host_copy(*batch, *reference);
    }
  }
}

// H2 item 4: the batched path copies no sliced STRING column on the device. A result of strings
// without a null mask (so nothing else is allocated per range) allocates nothing from the result
// path's memory resource, while per-range readbacks copy every range's offsets and characters
// first (`compact_sliced_strings`: two allocations per range). The slices are the same.
TEST_F(PlanExecutorTest, BatchedResultReadbacksMakeNoDeviceCopiesOfSlicedStrings)
{
  constexpr int rows = 2000;
  std::vector<std::string> texts(rows);
  for (int i = 0; i < rows; ++i) {
    texts[i] = std::string(static_cast<std::size_t>(1 + i % 17), static_cast<char>('a' + i % 26));
  }
  cudf::test::strings_column_wrapper words(texts.begin(), texts.end());
  cudf::table_view const table({words});
  // Sliced at row 3: every range starts at a non-zero offset.
  std::vector<cudf::table_view> const views{cudf::slice(table, {3, rows}).front()};
  std::int64_t const slice_bytes = 4096;
  auto const send_counting       = [&](bool batch_readbacks) {
    auto shared = std::make_shared<nth_allocation_fails::state>();  // fail_at 0: only counts
    cuda::mr::any_resource<cuda::mr::device_accessible> counting{
      nth_allocation_fails{cudf::get_current_device_resource_ref(), shared}};
    auto slices = send_all_with(
      views, slice_bytes, gqe::rpc::max_result_message_bytes, batch_readbacks, counting);
    return std::pair{std::move(slices), shared->allocations.load()};
  };
  auto const [batched, batched_allocations]     = send_counting(true);
  auto const [per_range, per_range_allocations] = send_counting(false);
  ASSERT_GT(per_range.size(), 4U);
  EXPECT_EQ(batched, per_range);
  expect_reference_bytes(views, batched, "strings without a mask");
  EXPECT_EQ(batched_allocations, 0);
  EXPECT_GE(per_range_allocations, 2 * static_cast<int>(per_range.size()));
}

// H2 item 4 (Codex r1 M1): the byte offset of an offsets entry is computed in 64 bits. In 32 bits
// it overflows at row 2^28 with INT64 offsets and at row 2^29 with INT32 offsets.
TEST(PlanExecutorOffsetsTest, OffsetsEntryBytesAreComputedIn64Bits)
{
  using gqe::task_manager::offsets_entry_byte;
  constexpr std::int64_t two_31 = std::int64_t{1} << 31;
  static_assert(offsets_entry_byte(0, std::int64_t{1} << 28, 8) == two_31);
  // As the callers pass them: `cudf::size_type` child offset and row, a 4- or 8-byte width.
  cudf::size_type const int64_boundary = cudf::size_type{1} << 28;
  cudf::size_type const int32_boundary = cudf::size_type{1} << 29;
  std::int32_t const wide              = 8;
  std::int32_t const narrow            = 4;
  EXPECT_EQ(offsets_entry_byte(0, int64_boundary, wide), two_31);
  EXPECT_EQ(offsets_entry_byte(0, int32_boundary, narrow), two_31);
  EXPECT_EQ(offsets_entry_byte(0, int64_boundary - 1, wide), two_31 - 8);
  EXPECT_EQ(offsets_entry_byte(3, int32_boundary, narrow), two_31 + 12);
  EXPECT_EQ(offsets_entry_byte(cudf::size_type{1} << 30, cudf::size_type{1} << 30, wide),
            std::int64_t{1} << 34);
  cudf::size_type const last = std::numeric_limits<cudf::size_type>::max();
  EXPECT_EQ(offsets_entry_byte(0, last, wide), std::int64_t{last} * 8);
}

namespace {

/**
 * @brief H2 item 4 (Codex r1 M1): a STRING view of @p texts (NULL at @p nulls) whose rows are rows
 * `first_row` on of its offsets child, without allocating the rows before them.
 *
 * The offsets child's data pointer lies `first_row` entries before a device buffer of the view's
 * own `rows + 1` offsets, and the null mask `first_row` bits before the view's own mask. cuDF only
 * reads the entries and bits of the view's rows. The characters start with @p pad filler bytes, so
 * the first offset is @p pad.
 */
struct far_strings {
  far_strings(std::vector<std::string> texts,
              std::vector<int> const& nulls,
              cudf::size_type first_row,
              bool wide_offsets,
              std::size_t pad)
  {
    EXPECT_EQ(first_row % 32, 0) << "the mask is shifted by whole words";
    auto const stream = cudf::get_default_stream();
    auto const rows   = static_cast<cudf::size_type>(texts.size());
    std::vector<bool> valid(texts.size(), true);
    for (auto const index : nulls) {
      valid[static_cast<std::size_t>(index)] = false;
      texts[static_cast<std::size_t>(index)].clear();  // NULL rows hold no characters in all three
    }
    std::string chars(pad, '#');
    std::vector<std::int64_t> ends{static_cast<std::int64_t>(pad)};
    for (auto const& text : texts) {
      chars += text;
      ends.push_back(static_cast<std::int64_t>(chars.size()));
    }
    width = wide_offsets ? 8 : 4;
    std::vector<std::uint8_t> offsets_bytes(ends.size() * static_cast<std::size_t>(width));
    for (std::size_t i = 0; i < ends.size(); ++i) {
      if (wide_offsets) {
        std::memcpy(offsets_bytes.data() + i * 8, &ends[i], 8);
      } else {
        auto const narrow = static_cast<std::int32_t>(ends[i]);
        std::memcpy(offsets_bytes.data() + i * 4, &narrow, 4);
      }
    }
    offsets    = rmm::device_buffer(offsets_bytes.data(), offsets_bytes.size(), stream);
    characters = rmm::device_buffer(chars.data(), chars.size(), stream);
    auto [own_mask, null_count] = cudf::test::detail::make_null_mask(valid.begin(), valid.end());
    mask                        = std::move(own_mask);
    stream.sync();  // The host vectors go away.

    auto const shift = static_cast<std::uintptr_t>(first_row) * static_cast<std::uintptr_t>(width);
    auto const offsets_address = reinterpret_cast<std::uintptr_t>(offsets.data());
    EXPECT_GE(offsets_address, shift);
    auto const mask_shift =
      static_cast<std::uintptr_t>(first_row / 32) * sizeof(cudf::bitmask_type);
    auto const mask_address = reinterpret_cast<std::uintptr_t>(mask.data());
    EXPECT_GE(mask_address, mask_shift);
    cudf::column_view const offsets_child(
      cudf::data_type{wide_offsets ? cudf::type_id::INT64 : cudf::type_id::INT32},
      first_row + rows + 1,
      reinterpret_cast<void const*>(offsets_address - shift),
      nullptr,
      0);
    column = cudf::column_view(
      cudf::data_type{cudf::type_id::STRING},
      rows,
      characters.data(),
      null_count > 0 ? reinterpret_cast<cudf::bitmask_type const*>(mask_address - mask_shift)
                     : nullptr,
      null_count,
      first_row,
      {offsets_child});
    // The same rows at row 0 of their own columns, with offsets of the same width.
    near = wide_offsets ? make_large_strings(texts, nulls)
                        : cudf::test::strings_column_wrapper(
                            texts.begin(), texts.end(), cudf::test::iterators::nulls_at(nulls))
                            .release();
    if (null_count == 0) { near->set_null_mask(rmm::device_buffer{}, 0); }
  }

  std::int32_t width = 0;
  rmm::device_buffer offsets;
  rmm::device_buffer characters;
  rmm::device_buffer mask;
  cudf::column_view column;            ///< The far view.
  std::unique_ptr<cudf::column> near;  ///< The same rows at row 0.
};

/// The texts of rows `0` to `rows - 1`: lengths 0 to 12, with an empty string every 7 rows.
std::vector<std::string> far_texts(int rows)
{
  std::vector<std::string> texts(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    texts[static_cast<std::size_t>(i)] =
      i % 7 == 3
        ? std::string{}
        : std::string(static_cast<std::size_t>(1 + i % 12), static_cast<char>('a' + i % 26));
  }
  return texts;
}

}  // namespace

// H2 item 4 (Codex r1 M1): a slice staged where it lies, from a row at which the byte offset of
// its first offsets entry passes 2^31 (row 2^28 of INT64 offsets, row 2^29 of INT32 offsets), is
// the old host copy of its rows: in pinned memory and in a result region, with and without NULLs,
// and with a first offset after filler characters (rebased on the host). The rows start 32 rows
// before the boundary, and the slices start below, at and above it. Without 64-bit arithmetic the
// first offset would be read 2 GiB before the offsets.
TEST_F(PlanExecutorTest, PinnedResultSliceWithKnownStringBoundsPastTwoGigabytesOfOffsets)
{
  using gqe::task_manager::pinned_result_slice;
  using gqe::task_manager::string_bounds;
  constexpr int rows = 96;
  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const texts   = far_texts(rows);
  pinned_region region(std::int64_t{1} << 20);
  for (bool const wide : {true, false}) {
    for (bool const with_nulls : {false, true}) {
      SCOPED_TRACE(std::string(wide ? "INT64" : "INT32") + (with_nulls ? ", NULLs" : ""));
      cudf::size_type const boundary = wide ? cudf::size_type{1} << 28 : cudf::size_type{1} << 29;
      std::vector<int> const nulls =
        with_nulls ? std::vector<int>{0, 5, 31, 32, 33, 64, 95} : std::vector<int>{};
      far_strings const far(texts, nulls, boundary - 32, wide, /*pad=*/5);
      cudf::table_view const far_table({far.column});
      cudf::table_view const near_table({far.near->view()});
      auto const names = column_names_of(far_table);
      // [0, 96): from row boundary - 32; [32, 96): from the boundary; [33, 70): above it.
      std::vector<cudf::size_type> const cuts{0, rows, 32, rows, 33, 70, 31, 33};
      auto const far_parts  = cudf::slice(far_table, cuts);
      auto const near_parts = cudf::slice(near_table, cuts);
      for (std::size_t k = 0; k < far_parts.size(); ++k) {
        auto const& part = far_parts[k];
        SCOPED_TRACE(std::to_string(part.column(0).offset()) + " + " +
                     std::to_string(part.num_rows()));
        auto const [first, last] = cudf::strings::detail::get_first_and_last_offset(
          cudf::strings_column_view(part.column(0)), stream);
        std::vector<string_bounds> const bounds{{first, last}};
        auto const reference = reference_batch(near_parts[k]);
        {
          pinned_result_slice staging(part, names, stream, mr, nullptr, {}, bounds);
          expect_same_host_copy(*staging.finish(), *reference);
        }
        {
          gqe::task_manager::result_region_writer writer(region.data, region.bytes);
          pinned_result_slice staging(part, names, stream, mr, &writer, {}, bounds);
          ASSERT_TRUE(staging.is_in_region());
          auto const layout = staging.finish_shared();
          auto const batch  = gqe::rpc::make_flat_batch(
            layout.schema,
            layout.rows,
            layout.columns,
            [&](std::int64_t offset, std::int64_t size) {
              return std::make_shared<arrow::Buffer>(
                reinterpret_cast<std::uint8_t const*>(region.data) + offset, size);
            });
          expect_same_host_copy(*batch, *reference);
        }
      }
    }
  }
}

// H2 item 4 (Codex r1 M1): the v2 path sends a result whose rows cross the 2^31-byte boundary of
// its offsets (as a large result does past row 268435456 or 536870912) in the same slices as the
// same rows at row 0, with and without batched readbacks, and in ranges that start below, at and
// above the boundary.
TEST_F(PlanExecutorTest, BatchedResultReadbacksSendRowsPastTwoGigabytesOfOffsets)
{
  constexpr auto max_bytes = gqe::rpc::max_result_message_bytes;
  constexpr int rows       = 96;
  auto const texts         = far_texts(rows);
  for (bool const wide : {true, false}) {
    SCOPED_TRACE(wide ? "INT64" : "INT32");
    cudf::size_type const boundary = wide ? cudf::size_type{1} << 28 : cudf::size_type{1} << 29;
    std::vector<int> const nulls{2, 30, 31, 32, 63, 80};
    far_strings const far(texts, nulls, boundary - 32, wide, /*pad=*/3);
    std::vector<cudf::table_view> const far_views{
      cudf::table_view({far.column}),
      cudf::slice(cudf::table_view({far.column}), {32, 50}).front()};
    std::vector<cudf::table_view> const near_views{
      cudf::table_view({far.near->view()}),
      cudf::slice(cudf::table_view({far.near->view()}), {32, 50}).front()};
    for (std::int64_t const slice_bytes :
         {std::int64_t{1}, std::int64_t{100}, std::int64_t{1} << 30}) {
      SCOPED_TRACE(slice_bytes);
      auto const batched   = send_all_with(far_views, slice_bytes, max_bytes, true);
      auto const per_range = send_all_with(far_views, slice_bytes, max_bytes, false);
      auto const near      = send_all_with(near_views, slice_bytes, max_bytes, true);
      EXPECT_EQ(batched, near);
      EXPECT_EQ(batched, per_range);
      expect_reference_bytes(near_views, batched, "far strings");
    }
  }
}

// H2 item 4: the v3 path sends the same batches with and without batched readbacks: all through
// the region (views sliced, an empty view between them), and when the region overflows mid-result
// and the rest resumes on the v2 path over the plan's ranges.
TEST_F(PlanExecutorTest, BatchedResultReadbacksSendTheSameSharedSlices)
{
  constexpr auto max_bytes = gqe::rpc::max_result_message_bytes;
  {
    constexpr int rows = 20'000;
    flat_result const result(rows);
    auto const parts = cudf::slice(result.whole, {5, 9'000, 9'000, 9'000, 9'000, rows});
    std::vector<cudf::table_view> const views{parts[0], parts[1], parts[2]};
    pinned_region region(std::int64_t{16} << 20);
    for (std::int64_t const slice_bytes : {std::int64_t{16} << 10, std::int64_t{1} << 20}) {
      SCOPED_TRACE(slice_bytes);
      auto const batched   = send_shared(views, slice_bytes, region, max_bytes, true);
      auto const per_range = send_shared(views, slice_bytes, region, max_bytes, false);
      EXPECT_EQ(batched.kinds, std::string(batched.kinds.size(), 's'));
      EXPECT_EQ(batched.kinds, per_range.kinds);
      EXPECT_EQ(batched.sent, per_range.sent);
      EXPECT_EQ(batched.used, per_range.used);
      EXPECT_EQ(batched.batch_ipc, per_range.batch_ipc);
      expect_v2_batches(batched, send_v2_slices(views, slice_bytes, max_bytes, false));
    }
  }
  {
    constexpr int rows = 40'000;
    skewed_result const result(rows);
    std::vector<cudf::table_view> const views{cudf::slice(result.whole, {7, rows}).front()};
    constexpr std::int64_t slice_bytes = std::int64_t{16} << 10;
    auto const v2                      = send_v2_slices(views, slice_bytes, max_bytes, false);
    for (std::int64_t const region_bytes : {std::int64_t{40} << 10, std::int64_t{400} << 10}) {
      SCOPED_TRACE(region_bytes);
      pinned_region region(region_bytes);
      auto const batched   = send_shared(views, slice_bytes, region, max_bytes, true);
      auto const per_range = send_shared(views, slice_bytes, region, max_bytes, false);
      EXPECT_NE(batched.kinds.find('g'), std::string::npos) << batched.kinds;
      EXPECT_EQ(batched.kinds, per_range.kinds);
      expect_v2_batches(batched, v2);
      expect_v2_batches(per_range, v2);
    }
  }
}

// H2 item 4: the evidence events of a result are the same with and without batched readbacks:
// the `gqe_result_copy` ranges with their payload bytes, the `result_slice` and `result_end`
// marks, through the region and on the v2 rest after an overflow. They are recorded with
// GQE_EVIDENCE=1 (ctest plan_executor_batched_readbacks_evidence); without it, none are.
TEST_F(PlanExecutorTest, BatchedResultReadbacksKeepTheEvidence)
{
  constexpr int rows = 40'000;
  skewed_result const result(rows);
  std::vector<cudf::table_view> const views{cudf::slice(result.whole, {7, rows}).front()};
  constexpr std::int64_t slice_bytes = std::int64_t{16} << 10;
  for (std::int64_t const region_bytes : {std::int64_t{40} << 10, std::int64_t{16} << 20}) {
    SCOPED_TRACE(region_bytes);
    auto const capture_run = [&](bool batch_readbacks) {
      pinned_region region(region_bytes);
      evidence_capture capture;
      std::ignore = send_shared(
        views, slice_bytes, region, gqe::rpc::max_result_message_bytes, batch_readbacks);
      return capture.take();
    };
    auto const batched   = capture_run(true);
    auto const per_range = capture_run(false);
    EXPECT_EQ(batched, per_range);
    if (gqe::utility::evidence_enabled()) { EXPECT_FALSE(batched.empty()); }
  }
}
