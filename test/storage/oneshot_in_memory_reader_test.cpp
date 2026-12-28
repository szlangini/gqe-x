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

#include <gqe/storage/oneshot_in_memory_reader.hpp>

#include "../utility.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/chunked_in_memory_reader.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/concatenate.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

gqe::qep::state_container execute_once(
  gqe::qep::iterate_task const& task,
  gqe::context_reference ctx_ref,
  gqe::query_stream const& stream_handle = gqe::query_stream::default_stream(),
  rmm::device_async_resource_ref mr      = cudf::get_current_device_resource_ref())
{
  auto iterator = task.initialize(gqe::qep::state_container_view{}, ctx_ref, stream_handle, mr);
  auto output   = task.next(gqe::qep::state_container_view{iterator}, ctx_ref, stream_handle, mr);
  if (!output) { throw std::logic_error("one-shot task emitted no output"); }
  if (task.next(gqe::qep::state_container_view{iterator}, ctx_ref, stream_handle, mr)) {
    throw std::logic_error("one-shot task emitted more than one output");
  }
  task.finalize(std::move(iterator), ctx_ref, stream_handle, mr);
  return std::move(*output);
}

}  // namespace

class OneshotInMemoryReaderTest : public gqe::test::BaseFixture {
 protected:
  using row_group_storage = std::deque<gqe::storage::row_group>;

  gqe::context_reference ctx_ref() { return {get_task_manager_ctx(), get_query_ctx()}; }

  std::vector<gqe::storage::row_group_interface const*> row_group_refs(
    row_group_storage const& row_groups)
  {
    std::vector<gqe::storage::row_group_interface const*> refs;
    refs.reserve(row_groups.size());
    for (auto const& row_group : row_groups) {
      refs.push_back(&row_group);
    }
    return refs;
  }

  void append_row_group(row_group_storage& row_groups,
                        std::vector<std::vector<int32_t>> const& values,
                        std::optional<cudf::size_type> zone_map_partition_size = std::nullopt)
  {
    if (values.empty()) { throw std::invalid_argument("row group must have at least one column"); }
    auto const row_count = values.front().size();
    for (auto const& column : values) {
      if (column.size() != row_count) {
        throw std::invalid_argument("row-group columns must have equal lengths");
      }
    }

    std::vector<std::unique_ptr<cudf::column>> cudf_columns;
    cudf_columns.reserve(values.size());
    for (auto const& column : values) {
      cudf::test::fixed_width_column_wrapper<int32_t> wrapper(column.begin(), column.end());
      cudf_columns.push_back(wrapper.release());
    }

    std::vector<cudf::column_view> column_views;
    column_views.reserve(cudf_columns.size());
    for (auto const& column : cudf_columns) {
      column_views.push_back(column->view());
    }

    std::unique_ptr<gqe::zone_map> zone_map;
    if (zone_map_partition_size) {
      zone_map = std::make_unique<gqe::local_zone_map>(cudf::table_view{column_views},
                                                       *zone_map_partition_size);
    }

    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.reserve(cudf_columns.size());
    for (auto& column : cudf_columns) {
      columns.push_back(std::make_unique<gqe::storage::contiguous_column>(std::move(*column)));
    }
    row_groups.emplace_back(std::move(columns), std::move(zone_map));
  }

  void append_row_group_with_nullable_column(row_group_storage& row_groups,
                                             std::vector<int32_t> const& values,
                                             std::vector<bool> const& validity)
  {
    if (values.size() != validity.size()) {
      throw std::invalid_argument("column values and validity must have equal lengths");
    }

    cudf::test::fixed_width_column_wrapper<int32_t> nullable_column(
      values.begin(), values.end(), validity.begin());
    cudf::test::fixed_width_column_wrapper<int32_t> nonnullable_column(values.begin(),
                                                                       values.end());

    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.push_back(
      std::make_unique<gqe::storage::contiguous_column>(std::move(*nullable_column.release())));
    columns.push_back(
      std::make_unique<gqe::storage::contiguous_column>(std::move(*nonnullable_column.release())));
    row_groups.emplace_back(std::move(columns));
  }

  void append_compressed_row_group(row_group_storage& row_groups,
                                   std::vector<int32_t> const& values,
                                   std::vector<bool> validity = {})
  {
    if (validity.empty()) { validity.assign(values.size(), true); }
    cudf::test::fixed_width_column_wrapper<int32_t> wrapper(
      values.begin(), values.end(), validity.begin());
    auto cudf_column = wrapper.release();
    auto compression_config =
      gqe::compression::configuration{.primary_compression_format   = gqe::compression_format::lz4,
                                      .secondary_compression_format = gqe::compression_format::none,
                                      .compression_chunk_size       = 64 * 1024,
                                      .compression_ratio_threshold  = 1000.0,
                                      .secondary_compression_ratio_threshold      = 1000.0,
                                      .secondary_compression_multiplier_threshold = 1.0,
                                      .use_cpu_compression                        = false,
                                      .compression_level                          = 0};

    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.push_back(std::make_unique<gqe::storage::compressed_sliced_column>(
      std::move(*cudf_column),
      32,
      gqe::memory_kind::device{rmm::get_current_cuda_device()},
      std::move(compression_config),
      cudf::get_default_stream(),
      rmm::mr::get_current_device_resource_ref()));
    row_groups.emplace_back(std::move(columns));
  }

  std::pair<row_group_storage, std::vector<int32_t>> make_unequal_five_group_source()
  {
    row_group_storage row_groups;
    std::vector<int32_t> all_values;
    int32_t next_value = 0;
    for (cudf::size_type row_group_idx = 0; row_group_idx < 5; ++row_group_idx) {
      std::vector<int32_t> values(static_cast<std::size_t>(row_group_idx + 1));
      std::iota(values.begin(), values.end(), next_value);
      next_value += static_cast<int32_t>(values.size());
      all_values.insert(all_values.end(), values.begin(), values.end());
      append_row_group(row_groups, {std::move(values)});
    }
    return {std::move(row_groups), std::move(all_values)};
  }

  // A one-row-group table holding {1, 2, 3} in managed memory. `mr` must outlive the table.
  std::unique_ptr<gqe::storage::in_memory_table> make_managed_table(
    rmm::mr::managed_memory_resource& mr)
  {
    auto table = std::make_unique<gqe::storage::in_memory_table>(
      gqe::memory_kind::managed{},
      std::vector<std::string>{"value"},
      std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT32}},
      get_task_manager_ctx());
    cudf::test::fixed_width_column_wrapper<int32_t> input({1, 2, 3});
    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.push_back(std::make_unique<gqe::storage::contiguous_column>(
      std::move(*input.release()), cudf::get_default_stream(), mr));
    table->get_row_group_appender()(gqe::storage::row_group{std::move(columns)});
    return table;
  }
};

TEST_F(OneshotInMemoryReaderTest, ProjectsMultipleRowGroupsOnExplicitStreamAndResource)
{
  row_group_storage row_groups;
  append_row_group(row_groups, {{1, 2}, {10, 20}});
  append_row_group(row_groups, {{3}, {30}});

  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups),
    {1, 0},
    {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}}};
  gqe::query_context query_context{gqe::make_optimization_parameters(true)};
  auto const stream_handle = query_context.create_stream("test-explicit-stream");
  rmm::mr::tracking_resource_adaptor result_mr{cudf::get_current_device_resource_ref()};
  auto result = execute_once(task, ctx_ref(), stream_handle, result_mr);
  stream_handle.ref().sync();

  auto result_table = gqe::qep::to_table_view(result);
  ASSERT_TRUE(result_table);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_value({10, 20, 30});
  cudf::test::fixed_width_column_wrapper<int32_t> expected_before({1, 2, 3});
  auto expected = make_table_from_columns(expected_value.release(), expected_before.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), *result_table);
  for (auto const& column : *result_table) {
    EXPECT_TRUE(result_mr.get_outstanding_allocations().contains(const_cast<void*>(column.head())));
  }
}

TEST_F(OneshotInMemoryReaderTest, SplitIsIdempotentAndIncludesNaturallyEmptyTail)
{
  auto [row_groups, all_values] = make_unequal_five_group_source();
  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};
  ASSERT_EQ(task.work_unit_count(), 5);

  constexpr std::array<cudf::size_type, 4> expected_rows{3, 7, 5, 0};
  constexpr std::array<cudf::size_type, 4> split_order{3, 0, 2, 1};
  std::array<gqe::qep::state_container, 4> outputs;
  std::vector<gqe::qep::source_work_range> const ranges{{0, 2}, {2, 4}, {4, 5}, {5, 5}};
  for (auto const split_idx : split_order) {
    auto split = task.split(ranges[static_cast<std::size_t>(split_idx)]);
    outputs[static_cast<std::size_t>(split_idx)] = execute_once(*split, ctx_ref());
    EXPECT_EQ(gqe::qep::get_row_count(outputs[static_cast<std::size_t>(split_idx)]),
              expected_rows[static_cast<std::size_t>(split_idx)]);
    EXPECT_EQ(task.work_unit_count(), 5);
  }

  auto repeated_split = task.split(ranges[1]);
  auto repeated       = execute_once(*repeated_split, ctx_ref());
  auto repeated_table = gqe::qep::to_table_view(repeated);
  auto first_table    = gqe::qep::to_table_view(outputs[1]);
  ASSERT_TRUE(repeated_table);
  ASSERT_TRUE(first_table);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*first_table, *repeated_table);

  std::vector<cudf::table_view> split_views;
  split_views.reserve(outputs.size());
  for (auto const& output : outputs) {
    auto table_view = gqe::qep::to_table_view(output);
    ASSERT_TRUE(table_view);
    ASSERT_EQ(table_view->num_columns(), 1);
    EXPECT_EQ(table_view->column(0).type(), cudf::data_type{cudf::type_id::INT32});
    split_views.push_back(*table_view);
  }
  auto combined = cudf::concatenate(split_views);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_values(all_values.begin(),
                                                                  all_values.end());
  auto expected = make_table_from_columns(expected_values.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), combined->view());
}

TEST_F(OneshotInMemoryReaderTest, MakesExplicitSourceSplits)
{
  [[maybe_unused]] auto [row_groups, all_values] = make_unequal_five_group_source();
  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};
  EXPECT_EQ(task.work_unit_count(), 5);

  std::vector<gqe::qep::source_work_range> const ranges{{0, 2}, {2, 3}, {3, 4}, {4, 5}};
  std::vector<cudf::size_type> const expected_rows{3, 3, 4, 5};
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    auto split_reader = task.split(ranges[i]);
    ASSERT_NE(dynamic_cast<gqe::storage::oneshot_in_memory_read_task*>(split_reader.get()),
              nullptr);

    auto iterator        = split_reader->initialize(gqe::qep::state_container_view{}, ctx_ref());
    cudf::size_type rows = 0;
    std::size_t chunks   = 0;
    while (auto output = split_reader->next(gqe::qep::state_container_view{iterator}, ctx_ref())) {
      rows += gqe::qep::get_row_count(*output);
      ++chunks;
    }
    split_reader->finalize(std::move(iterator), ctx_ref());

    EXPECT_EQ(rows, expected_rows[i]);
    EXPECT_EQ(chunks, 1);
  }
}

TEST_F(OneshotInMemoryReaderTest, SourceSplitRejectsInvalidRanges)
{
  row_group_storage row_groups;
  append_row_group(row_groups, {{1}});
  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};

  EXPECT_THROW(std::ignore = task.split({1, 0}), std::invalid_argument);
  EXPECT_THROW(std::ignore = task.split({0, 2}), std::invalid_argument);
}

TEST_F(OneshotInMemoryReaderTest, CountOnlyAcrossSplitsAndEmptyInput)
{
  [[maybe_unused]] auto [row_groups, all_values] = make_unequal_five_group_source();
  gqe::storage::oneshot_in_memory_read_task task{row_group_refs(row_groups), {}, {}};

  constexpr std::array<cudf::size_type, 4> expected_rows{3, 7, 5, 0};
  cudf::size_type total_rows = 0;
  std::vector<gqe::qep::source_work_range> const ranges{{0, 2}, {2, 4}, {4, 5}, {5, 5}};
  for (cudf::size_type split_idx = 0; split_idx < 4; ++split_idx) {
    auto split      = task.split(ranges[static_cast<std::size_t>(split_idx)]);
    auto output     = execute_once(*split, ctx_ref());
    auto const rows = gqe::qep::get_row_count(output);
    EXPECT_EQ(rows, expected_rows[static_cast<std::size_t>(split_idx)]);
    total_rows += rows;
  }
  EXPECT_EQ(total_rows, 15);

  row_group_storage empty_row_groups;
  gqe::storage::oneshot_in_memory_read_task empty_task{row_group_refs(empty_row_groups), {}, {}};
  ASSERT_EQ(empty_task.work_unit_count(), 0);
  auto empty_split  = empty_task.split({0, 0});
  auto empty_output = execute_once(*empty_split, ctx_ref());
  EXPECT_EQ(gqe::qep::get_row_count(empty_output), 0);
}

TEST_F(OneshotInMemoryReaderTest, PruningConfigurationIsPreservedBySplit)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  row_group_storage row_groups;
  append_row_group(row_groups, {{0, 1}}, 2);
  append_row_group(row_groups, {{10, 11}}, 2);
  append_row_group(row_groups, {{20, 21}}, 2);
  append_row_group(row_groups, {{30, 31}}, 2);

  auto filter = std::make_unique<gqe::greater_expression>(
    std::make_unique<gqe::column_reference_expression>(0),
    std::make_unique<gqe::literal_expression<int32_t>>(15));
  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}, std::move(filter)};

  auto pruned_split  = task.split({0, 1});
  auto pruned_output = execute_once(*pruned_split, ctx_ref());
  EXPECT_EQ(gqe::qep::get_row_count(pruned_output), 0);

  auto retained_split  = task.split({2, 3});
  auto retained_output = execute_once(*retained_split, ctx_ref());
  auto retained_table  = gqe::qep::to_table_view(retained_output);
  ASSERT_TRUE(retained_table);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_values({20, 21});
  auto expected = make_table_from_columns(expected_values.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), *retained_table);
}

TEST_F(OneshotInMemoryReaderTest, ReadableViewConstructsOneshotTaskWithProjectionAndFilter)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  row_group_storage row_groups;
  append_row_group(row_groups, {{0, 1}, {10, 11}}, 2);
  append_row_group(row_groups, {{20, 21}, {30, 31}}, 2);

  gqe::storage::in_memory_table table{
    gqe::memory_kind::device{rmm::get_current_cuda_device()},
    {"value", "projected"},
    {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
    get_task_manager_ctx()};
  auto appender = table.get_row_group_appender();
  while (!row_groups.empty()) {
    appender(std::move(row_groups.front()));
    row_groups.pop_front();
  }

  auto filter = std::make_unique<gqe::greater_expression>(
    std::make_unique<gqe::column_reference_expression>(0),
    std::make_unique<gqe::literal_expression<int32_t>>(15));
  auto task = table.readable_view()
                ->get_read_pipeline(
                  gqe::source_reader_type::oneshot,
                  "t",
                  nullptr,
                  {"projected", "value"},
                  {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}},
                  std::nullopt,
                  std::move(filter))
                .source;
  ASSERT_NE(dynamic_cast<gqe::storage::oneshot_in_memory_read_task*>(task.get()), nullptr);
  auto output       = execute_once(*task, ctx_ref());
  auto output_table = gqe::qep::to_table_view(output);

  ASSERT_TRUE(output_table);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_projected({30, 31});
  cudf::test::fixed_width_column_wrapper<int32_t> expected_values({20, 21});
  auto expected = make_table_from_columns(expected_projected.release(), expected_values.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), *output_table);
}

TEST_F(OneshotInMemoryReaderTest, ReadsManagedMemoryThroughSplitsAndClones)
{
  auto const column_type = cudf::data_type{cudf::type_id::INT32};
  rmm::mr::managed_memory_resource managed_mr;
  auto table = make_managed_table(managed_mr);

  auto source =
    table->readable_view()
      ->get_read_pipeline(gqe::source_reader_type::oneshot, "t", nullptr, {"value"}, {column_type})
      .source;
  auto output = execute_once(*source, ctx_ref());
  auto actual = gqe::qep::to_table_view(output);
  ASSERT_TRUE(actual);
  cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 2, 3});
  CUDF_TEST_EXPECT_TABLES_EQUAL((cudf::table_view{{expected}}), *actual);

  auto const* splittable = dynamic_cast<gqe::qep::splittable_source_trait const*>(source.get());
  ASSERT_NE(splittable, nullptr);
  auto split_reader = splittable->split({0, 1});
  auto clone        = gqe::qep::clone_qep_task_as<gqe::qep::iterate_task>(*split_reader);
  for (auto const* reader : {split_reader.get(), clone.get()}) {
    auto chunk      = execute_once(*reader, ctx_ref());
    auto chunk_view = gqe::qep::to_table_view(chunk);
    ASSERT_TRUE(chunk_view);
    CUDF_TEST_EXPECT_TABLES_EQUAL((cudf::table_view{{expected}}), *chunk_view);
  }
}

TEST_F(OneshotInMemoryReaderTest, ChunkedAndDeferredReadersRejectManagedMemory)
{
  auto const column_type = cudf::data_type{cudf::type_id::INT32};
  rmm::mr::managed_memory_resource managed_mr;
  auto table = make_managed_table(managed_mr);
  for (auto reader : {gqe::source_reader_type::chunked, gqe::source_reader_type::deferred}) {
    EXPECT_THROW(std::ignore = table->readable_view()->get_read_pipeline(
                   reader, "t", nullptr, {"value"}, {column_type}),
                 std::invalid_argument);
  }
}

TEST_F(OneshotInMemoryReaderTest, ReadableViewValidatesArguments)
{
  gqe::storage::in_memory_table table{gqe::memory_kind::device{rmm::get_current_cuda_device()},
                                      {"value"},
                                      {cudf::data_type{cudf::type_id::INT32}},
                                      get_task_manager_ctx()};

  EXPECT_THROW(std::ignore = table.readable_view()->get_read_pipeline(
                 gqe::source_reader_type::oneshot, "t", nullptr, {"value"}, {}),
               std::length_error);
  EXPECT_THROW(
    std::ignore = table.readable_view()->get_read_pipeline(gqe::source_reader_type::oneshot,
                                                           "t",
                                                           nullptr,
                                                           {"missing"},
                                                           {cudf::data_type{cudf::type_id::INT32}}),
    std::out_of_range);
  EXPECT_THROW(
    std::ignore = table.readable_view()->get_read_pipeline(gqe::source_reader_type::oneshot,
                                                           "t",
                                                           nullptr,
                                                           {"value"},
                                                           {cudf::data_type{cudf::type_id::INT32}},
                                                           cudf::size_type{0}),
    std::logic_error);

  auto filter = std::make_unique<gqe::greater_expression>(
    std::make_unique<gqe::column_reference_expression>(0),
    std::make_unique<gqe::literal_expression<int32_t>>(0));
  EXPECT_THROW(
    std::ignore = table.readable_view()->get_read_pipeline(
      gqe::source_reader_type::oneshot, "t", nullptr, {}, {}, std::nullopt, std::move(filter)),
    std::invalid_argument);
}

TEST_F(OneshotInMemoryReaderTest, ValidatesColumnIndexesAndTypesDuringInitialize)
{
  row_group_storage row_groups;
  append_row_group(row_groups, {{1}});

  gqe::storage::oneshot_in_memory_read_task invalid_column_index{
    row_group_refs(row_groups), {1}, {cudf::data_type{cudf::type_id::INT32}}};
  EXPECT_THROW(
    std::ignore = invalid_column_index.initialize(gqe::qep::state_container_view{}, ctx_ref()),
    std::out_of_range);

  gqe::storage::oneshot_in_memory_read_task wrong_type{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT64}}};
  EXPECT_THROW(std::ignore = wrong_type.initialize(gqe::qep::state_container_view{}, ctx_ref()),
               std::invalid_argument);
}

TEST_F(OneshotInMemoryReaderTest, RejectsNestedOutputTypesDuringConstruction)
{
  for (auto const type :
       {cudf::data_type{cudf::type_id::LIST}, cudf::data_type{cudf::type_id::STRUCT}}) {
    EXPECT_THROW(std::ignore = gqe::storage::oneshot_in_memory_read_task({}, {0}, {type}),
                 std::invalid_argument);
  }
}

TEST_F(OneshotInMemoryReaderTest, RejectsMixedProjectedColumnLayoutsDuringInitialize)
{
  row_group_storage row_groups;
  append_row_group(row_groups, {{1}});
  append_compressed_row_group(row_groups, {2});

  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};
  EXPECT_THROW(std::ignore = task.initialize(gqe::qep::state_container_view{}, ctx_ref()),
               std::invalid_argument);
}

TEST_F(OneshotInMemoryReaderTest, ReadsCompressedStringsWithMixedOffsetWidths)
{
  // Writers pick 64-bit offsets per row group by character size, so row groups of one column can
  // use both compressed string layouts. Pruning selects zone-map partitions, so the nvCOMP
  // partitions use the query's zone-map partition size.
  auto const config =
    gqe::compression::configuration{.primary_compression_format   = gqe::compression_format::lz4,
                                    .secondary_compression_format = gqe::compression_format::none,
                                    .compression_chunk_size       = 64 * 1024,
                                    .compression_ratio_threshold  = 1000.0,
                                    .secondary_compression_ratio_threshold      = 1000.0,
                                    .secondary_compression_multiplier_threshold = 1.0,
                                    .use_cpu_compression                        = false,
                                    .compression_level                          = 0};
  auto const partition_size = get_query_ctx()->parameters.zone_map_partition_size;
  auto const device         = gqe::memory_kind::device{rmm::get_current_cuda_device()};
  auto const stream_handle  = gqe::query_stream::default_stream();
  auto const stream         = stream_handle.ref();
  auto const mr             = rmm::mr::get_current_device_resource_ref();

  cudf::test::strings_column_wrapper large_input({"large", "offsets"});
  auto large = large_input.release()->release();
  large.children[0] =
    cudf::cast(large.children[0]->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
  cudf::column large_column(cudf::data_type{cudf::type_id::STRING},
                            2,
                            std::move(*large.data),
                            {},
                            0,
                            std::move(large.children));
  cudf::test::strings_column_wrapper regular_input({"regular", "", "offsets"});

  row_group_storage row_groups;
  std::vector<std::unique_ptr<gqe::storage::column_base>> large_columns;
  large_columns.push_back(std::make_unique<gqe::storage::string_compressed_sliced_column<true>>(
    std::move(large_column), partition_size, device, config, stream, mr));
  row_groups.emplace_back(std::move(large_columns));
  std::vector<std::unique_ptr<gqe::storage::column_base>> regular_columns;
  regular_columns.push_back(std::make_unique<gqe::storage::string_compressed_sliced_column<false>>(
    std::move(*regular_input.release()), partition_size, device, config, stream, mr));
  row_groups.emplace_back(std::move(regular_columns));

  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::STRING}}};
  auto output       = execute_once(task, ctx_ref(), stream_handle, mr);
  auto output_table = gqe::qep::to_table_view(output);

  ASSERT_TRUE(output_table);
  cudf::test::strings_column_wrapper expected({"large", "offsets", "regular", "", "offsets"});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, output_table->column(0));
}

TEST_F(OneshotInMemoryReaderTest, PreservesNullsForContiguousStringColumns)
{
  row_group_storage row_groups;
  cudf::test::strings_column_wrapper first({"alpha", ""}, {true, false});
  cudf::test::strings_column_wrapper second({"", "gamma"}, {false, true});
  std::array<std::unique_ptr<cudf::column>, 2> input_columns{first.release(), second.release()};
  for (auto& column : input_columns) {
    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.push_back(std::make_unique<gqe::storage::contiguous_column>(std::move(*column)));
    row_groups.emplace_back(std::move(columns));
  }

  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::STRING}}};
  auto output       = execute_once(task, ctx_ref());
  auto output_table = gqe::qep::to_table_view(output);

  ASSERT_TRUE(output_table);
  ASSERT_EQ(output_table->num_columns(), 1);
  EXPECT_EQ(output_table->column(0).null_count(), 2);
  cudf::test::strings_column_wrapper expected({"alpha", "", "", "gamma"},
                                              {true, false, false, true});
  auto expected_table = make_table_from_columns(expected.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table->view(), *output_table);
}

TEST_F(OneshotInMemoryReaderTest, PreservesNullsForContiguousFixedWidthColumns)
{
  row_group_storage row_groups;
  append_row_group_with_nullable_column(row_groups, {1, 2, 3}, {true, false, true});
  append_row_group_with_nullable_column(row_groups, {4, 5}, {false, false});

  gqe::storage::oneshot_in_memory_read_task nullable_projection{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};
  auto output       = execute_once(nullable_projection, ctx_ref());
  auto output_table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(output_table);
  ASSERT_EQ(output_table->num_columns(), 1);
  EXPECT_EQ(output_table->column(0).null_count(), 3);
  cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 2, 3, 4, 5},
                                                           {true, false, true, false, false});
  auto expected_table = make_table_from_columns(expected.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table->view(), *output_table);

  gqe::storage::oneshot_in_memory_read_task nonnullable_projection{
    row_group_refs(row_groups), {1}, {cudf::data_type{cudf::type_id::INT32}}};
  EXPECT_EQ(gqe::qep::get_row_count(execute_once(nonnullable_projection, ctx_ref())), 5);

  gqe::storage::oneshot_in_memory_read_task count_only{row_group_refs(row_groups), {}, {}};
  EXPECT_EQ(gqe::qep::get_row_count(execute_once(count_only, ctx_ref())), 5);
}

TEST_F(OneshotInMemoryReaderTest, BothReadersRejectNullableCompressedColumns)
{
  row_group_storage row_groups;
  append_compressed_row_group(row_groups, {1, 2, 3}, {true, false, true});
  gqe::storage::oneshot_in_memory_read_task oneshot{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};
  EXPECT_THROW(std::ignore = oneshot.initialize({}, ctx_ref()), std::invalid_argument);

  gqe::storage::chunked_in_memory_read_task chunked{
    row_group_refs(row_groups),
    {0},
    {cudf::data_type{cudf::type_id::INT32}},
    {.residency = gqe::qep::data_residency::device}};
  EXPECT_THROW(std::ignore = chunked.initialize({}, ctx_ref()), std::invalid_argument);
}

TEST_F(OneshotInMemoryReaderTest, EmptySourceSplitPreservesOutputShape)
{
  auto const type = cudf::data_type{cudf::type_id::INT32};
  gqe::storage::oneshot_in_memory_read_task source{{}, {0}, {type}};
  EXPECT_EQ(source.work_unit_count(), 0);
  auto split_reader = source.split({0, 0});
  ASSERT_NE(dynamic_cast<gqe::storage::oneshot_in_memory_read_task*>(split_reader.get()), nullptr);
  auto iterator = split_reader->initialize({}, ctx_ref());
  auto chunk    = split_reader->next(iterator, ctx_ref());
  ASSERT_TRUE(chunk);
  auto table = gqe::qep::to_table_view(*chunk);
  ASSERT_TRUE(table);
  EXPECT_EQ(table->num_rows(), 0);
  ASSERT_EQ(table->num_columns(), 1);
  EXPECT_EQ(table->column(0).type(), type);
  EXPECT_FALSE(split_reader->next(iterator, ctx_ref()));
  split_reader->finalize(std::move(iterator), ctx_ref());
  EXPECT_THROW(std::ignore = source.split({1, 1}), std::invalid_argument);
}

namespace {

/// Append a one-column STRING row group with a zone map of `partition_size` rows.
void append_string_row_group(std::deque<gqe::storage::row_group>& row_groups,
                             std::vector<std::string> const& values,
                             cudf::size_type partition_size)
{
  cudf::test::strings_column_wrapper wrapper(values.begin(), values.end());
  auto column = wrapper.release();
  auto zone_map =
    std::make_unique<gqe::local_zone_map>(cudf::table_view{{column->view()}}, partition_size);
  std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
  columns.push_back(std::make_unique<gqe::storage::contiguous_column>(std::move(*column)));
  row_groups.emplace_back(std::move(columns), std::move(zone_map));
}

/// The rows a read emits, as a host vector of its first INT32 column.
std::vector<int32_t> int32_rows(gqe::qep::state_container const& output)
{
  auto const table = gqe::qep::to_table_view(output);
  if (!table || table->num_columns() == 0) { return {}; }
  auto const host = cudf::test::to_host<int32_t>(table->column(0));
  return {host.first.begin(), host.first.end()};
}

}  // namespace

// CP3 runtime join filter: a published build range prunes the partitions whose zone-map range is
// disjoint from it, exactly as a static partial filter would; an unpublished filter prunes none.
TEST_F(OneshotInMemoryReaderTest, RuntimeJoinFilterPrunesDisjointPartitionsOncePublished)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  row_group_storage row_groups;
  append_row_group(row_groups, {{0, 1, 2, 3}}, 2);
  append_row_group(row_groups, {{10, 11, 12, 13}}, 2);
  append_row_group(row_groups, {{20, 21, 30, 31}}, 2);

  auto const int32_type = cudf::data_type{cudf::type_id::INT32};
  auto filter           = std::make_shared<gqe::qep::runtime_join_filter>(int32_type, 0);
  gqe::storage::oneshot_in_memory_read_task task{row_group_refs(row_groups), {0}, {int32_type}};
  task.add_runtime_join_filter(filter, 0);
  ASSERT_EQ(task.runtime_join_filters().size(), 1);

  // Not yet published: every row.
  EXPECT_EQ(int32_rows(execute_once(task, ctx_ref())),
            (std::vector<int32_t>{0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 30, 31}));

  // The build keys {13, 20} with NULLs: the bounds ignore the NULLs.
  cudf::test::fixed_width_column_wrapper<int32_t> keys({20, 0, 13, 0}, {true, false, true, false});
  filter->publish(cudf::column_view{keys});
  ASSERT_TRUE(filter->published().has_value());
  EXPECT_EQ(*filter->published(),
            (gqe::qep::runtime_join_filter::bounds{.min = int32_t{13}, .max = int32_t{20}}));

  EXPECT_EQ(filter->statistics(),
            (gqe::qep::runtime_join_filter::use_statistics{.unapplied_reads = 1}));

  // Partitions [0,1], [2,3], [10,11] and [30,31] are disjoint from [13, 20].
  EXPECT_EQ(int32_rows(execute_once(task, ctx_ref())), (std::vector<int32_t>{12, 13, 20, 21}));
  EXPECT_EQ(filter->statistics(),
            (gqe::qep::runtime_join_filter::use_statistics{.applied_reads    = 1,
                                                           .unapplied_reads  = 1,
                                                           .partitions_total = 6,
                                                           .partitions_kept  = 2,
                                                           .rows_total       = 12,
                                                           .rows_kept        = 4}));
  // Splits and clones keep the binding.
  auto const split = task.split({1, 3});
  EXPECT_EQ(int32_rows(execute_once(*split, ctx_ref())), (std::vector<int32_t>{12, 13, 20, 21}));
  auto const clone = task.clone();
  EXPECT_EQ(
    int32_rows(execute_once(dynamic_cast<gqe::qep::iterate_task const&>(*clone), ctx_ref())),
    (std::vector<int32_t>{12, 13, 20, 21}));

  // With pruning disabled the filter is not applied.
  get_query_ctx()->parameters.use_partition_pruning = false;
  EXPECT_EQ(int32_rows(execute_once(task, ctx_ref())).size(), 12);
  get_query_ctx()->parameters.use_partition_pruning = true;
}

// The runtime range is one more conjunct of the static partial filter; a static filter that the
// zone map cannot evaluate does not discard it.
TEST_F(OneshotInMemoryReaderTest, RuntimeJoinFilterComposesWithTheStaticPartialFilter)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  row_group_storage row_groups;
  append_row_group(row_groups, {{0, 1, 10, 11, 20, 21, 30, 31}}, 2);
  auto const int32_type = cudf::data_type{cudf::type_id::INT32};
  cudf::test::fixed_width_column_wrapper<int32_t> keys({5, 25});

  // Static `value > 15` and runtime [5, 25]: only [20, 21].
  auto filter = std::make_shared<gqe::qep::runtime_join_filter>(int32_type, 0);
  filter->publish(cudf::column_view{keys});
  gqe::storage::oneshot_in_memory_read_task combined{
    row_group_refs(row_groups),
    {0},
    {int32_type},
    std::make_unique<gqe::greater_expression>(
      std::make_unique<gqe::column_reference_expression>(0),
      std::make_unique<gqe::literal_expression<int32_t>>(15))};
  combined.add_runtime_join_filter(filter, 0);
  EXPECT_EQ(int32_rows(execute_once(combined, ctx_ref())), (std::vector<int32_t>{20, 21}));

  // `value <> 15` cannot be mapped to the zone map; the runtime range still prunes.
  gqe::storage::oneshot_in_memory_read_task unmappable{
    row_group_refs(row_groups),
    {0},
    {int32_type},
    std::make_unique<gqe::not_equal_expression>(
      std::make_unique<gqe::column_reference_expression>(0),
      std::make_unique<gqe::literal_expression<int32_t>>(15))};
  unmappable.add_runtime_join_filter(filter, 0);
  EXPECT_EQ(int32_rows(execute_once(unmappable, ctx_ref())),
            (std::vector<int32_t>{10, 11, 20, 21}));
}

// STRING bounds are bytewise (unsigned) both in `cudf::minmax` and in the zone-map comparison, so
// bytes >= 0x80 sort after ASCII. A signed order anywhere would change the kept rows.
TEST_F(OneshotInMemoryReaderTest, RuntimeJoinFilterOrdersStringsBytewise)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  row_group_storage row_groups;
  append_string_row_group(row_groups, {"C", "D"}, 2);                  // inside [B, \x80]: kept
  append_string_row_group(row_groups, {"\x90", "\xff"}, 2);            // above: pruned
  append_string_row_group(row_groups, {"A", "A"}, 2);                  // below: pruned
  append_string_row_group(row_groups, {"A", "\xc0"}, 2);               // spans it: kept
  append_string_row_group(row_groups, {"D_2450816", "D_2450830"}, 2);  // inside: kept

  auto const string_type = cudf::data_type{cudf::type_id::STRING};
  auto filter            = std::make_shared<gqe::qep::runtime_join_filter>(string_type, 0);
  cudf::test::strings_column_wrapper keys({"\x80", "B", "D_2450820"});
  filter->publish(cudf::column_view{keys});
  ASSERT_TRUE(filter->published().has_value());
  EXPECT_EQ(
    *filter->published(),
    (gqe::qep::runtime_join_filter::bounds{.min = std::string{"B"}, .max = std::string{"\x80"}}));

  gqe::storage::oneshot_in_memory_read_task task{row_group_refs(row_groups), {0}, {string_type}};
  task.add_runtime_join_filter(filter, 0);
  auto const output = execute_once(task, ctx_ref());
  auto const table  = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table);
  cudf::test::strings_column_wrapper expected({"C", "D", "A", "\xc0", "D_2450816", "D_2450830"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, table->column(0));
}

// Valid UTF-8 campaign-like strings: multibyte characters (2 and 3 bytes), equal prefixes (a
// shorter string sorts first), the empty string and embedded NULs, which are bytes like any other
// (a C-string comparison would end "ab\0c" at "ab"). Bytewise order is also UTF-8 code point order.
TEST_F(OneshotInMemoryReaderTest, RuntimeJoinFilterOrdersValidUtf8StringsBytewise)
{
  get_query_ctx()->parameters.use_partition_pruning   = true;
  get_query_ctx()->parameters.zone_map_partition_size = 2;

  using namespace std::string_literals;
  row_group_storage row_groups;
  append_string_row_group(row_groups, {""s, "a"s}, 2);             // below: pruned
  append_string_row_group(row_groups, {"ab"s, "ab\0c"s}, 2);       // max "ab\0c": kept
  append_string_row_group(row_groups, {"abc"s, "abd"s}, 2);        // inside: kept
  append_string_row_group(row_groups, {"\u00e9"s, "\u00fc"s}, 2);  // min = max bound: kept
  append_string_row_group(
    row_groups, {"\u65e5\u672c"s, "\u65e5\u672c\u8a9e"s}, 2);  // above: pruned
  append_string_row_group(row_groups, {"ab"s, "ab"s}, 2);      // prefix of the min: pruned

  auto const string_type = cudf::data_type{cudf::type_id::STRING};
  auto filter            = std::make_shared<gqe::qep::runtime_join_filter>(string_type, 0);
  std::vector<std::string> const keys{"\u00e9"s, "ab\0b"s, "abz"s, "ab\0b"s};
  cudf::test::strings_column_wrapper key_column(keys.begin(), keys.end());
  filter->publish(cudf::column_view{key_column});
  ASSERT_TRUE(filter->published().has_value());
  EXPECT_EQ(*filter->published(),
            (gqe::qep::runtime_join_filter::bounds{.min = "ab\0b"s, .max = "\u00e9"s}));

  gqe::storage::oneshot_in_memory_read_task task{row_group_refs(row_groups), {0}, {string_type}};
  task.add_runtime_join_filter(filter, 0);
  auto const output = execute_once(task, ctx_ref());
  auto const table  = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table);
  std::vector<std::string> const kept{"ab"s, "ab\0c"s, "abc"s, "abd"s, "\u00e9"s, "\u00fc"s};
  cudf::test::strings_column_wrapper expected(kept.begin(), kept.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, table->column(0));
  auto const stats = filter->statistics();
  EXPECT_EQ(stats.applied_reads, 1U);
  EXPECT_EQ(stats.rows_total, 12U);
  EXPECT_EQ(stats.rows_kept, 6U);
  EXPECT_EQ(stats.partitions_total, 6U);
  EXPECT_EQ(stats.partitions_kept, 3U);
}

// No bounds are published for a build without a non-null key; any second publication, with or
// without bounds, withdraws them (the single-publication safeguard); the binding is checked
// against the column.
TEST_F(OneshotInMemoryReaderTest, RuntimeJoinFilterPublishesOnlyCompleteNonNullBounds)
{
  auto const int64_type = cudf::data_type{cudf::type_id::INT64};
  cudf::test::fixed_width_column_wrapper<int64_t> empty{};
  cudf::test::fixed_width_column_wrapper<int64_t> all_null({1, 2}, {false, false});
  cudf::test::fixed_width_column_wrapper<int64_t> keys({7, 3});
  std::vector<std::optional<cudf::column_view>> const without_bounds{
    std::nullopt, cudf::column_view{empty}, cudf::column_view{all_null}};
  for (auto const& none : without_bounds) {
    gqe::qep::runtime_join_filter filter{int64_type, 0};
    filter.publish(none);
    EXPECT_FALSE(filter.published().has_value());
    EXPECT_EQ(filter.predicate(0), nullptr);
    // A publication without bounds, then one with bounds: withdrawn.
    filter.publish(cudf::column_view{keys});
    EXPECT_FALSE(filter.published().has_value());
  }
  for (auto const& second :
       std::vector<std::optional<cudf::column_view>>{cudf::column_view{keys},
                                                     std::nullopt,
                                                     cudf::column_view{empty},
                                                     cudf::column_view{all_null}}) {
    gqe::qep::runtime_join_filter filter{int64_type, 0};
    filter.publish(cudf::column_view{keys});
    EXPECT_EQ(*filter.published(),
              (gqe::qep::runtime_join_filter::bounds{.min = int64_t{3}, .max = int64_t{7}}));
    EXPECT_NE(filter.predicate(0), nullptr);
    // Any second publication withdraws the bounds.
    filter.publish(second);
    EXPECT_FALSE(filter.published().has_value());
    EXPECT_EQ(filter.predicate(0), nullptr);
  }
  {
    auto const date_type = cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    gqe::qep::runtime_join_filter filter{date_type, 0};
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, cudf::timestamp_D::rep> dates(
      {20000, 19000, 21000});
    filter.publish(cudf::column_view{dates});
    EXPECT_EQ(
      *filter.published(),
      (gqe::qep::runtime_join_filter::bounds{.min = cudf::timestamp_D{cudf::duration_D{19000}},
                                             .max = cudf::timestamp_D{cudf::duration_D{21000}}}));
    cudf::test::fixed_width_column_wrapper<int64_t> wrong_type({1});
    EXPECT_THROW(filter.publish(cudf::column_view{wrong_type}), std::invalid_argument);
  }
  EXPECT_THROW((gqe::qep::runtime_join_filter{cudf::data_type{cudf::type_id::FLOAT64}, 0}),
               std::invalid_argument);

  row_group_storage row_groups;
  append_row_group(row_groups, {{1, 2}}, 2);
  gqe::storage::oneshot_in_memory_read_task task{
    row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}};
  auto const filter = std::make_shared<gqe::qep::runtime_join_filter>(int64_type, 0);
  EXPECT_THROW(task.add_runtime_join_filter(filter, 0), std::invalid_argument);
  EXPECT_THROW(task.add_runtime_join_filter(nullptr, 0), std::invalid_argument);
  EXPECT_THROW(
    task.add_runtime_join_filter(
      std::make_shared<gqe::qep::runtime_join_filter>(cudf::data_type{cudf::type_id::INT32}, 0), 1),
    std::invalid_argument);
  EXPECT_TRUE(task.runtime_join_filters().empty());
}

// ----- H2 item 3: one zone-map transform per read, one binding per read and schema -----

namespace {

using zone_map_evidence_event = gqe::utility::detail::evidence_event;

std::mutex& zone_map_events_mutex()
{
  static std::mutex mutex;
  return mutex;
}

std::vector<std::pair<zone_map_evidence_event, std::string>>& zone_map_events()
{
  static std::vector<std::pair<zone_map_evidence_event, std::string>> events;
  return events;
}

void record_zone_map_event(zone_map_evidence_event event, std::string_view message) noexcept
{
  try {
    std::lock_guard const lock{zone_map_events_mutex()};
    zone_map_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief Capture evidence events while in scope, framed as one query. */
class zone_map_evidence_capture {
 public:
  zone_map_evidence_capture()
  {
    zone_map_events().clear();
    gqe::utility::detail::set_evidence_sink(&record_zone_map_event);
    _start = gqe::utility::evidence_begin_query();
  }

  ~zone_map_evidence_capture()
  {
    gqe::utility::evidence_end_query(_start);
    gqe::utility::detail::set_evidence_sink(nullptr);
  }

  zone_map_evidence_capture(zone_map_evidence_capture const&)            = delete;
  zone_map_evidence_capture& operator=(zone_map_evidence_capture const&) = delete;

  [[nodiscard]] std::vector<std::pair<zone_map_evidence_event, std::string>> take()
  {
    std::lock_guard const lock{zone_map_events_mutex()};
    return std::exchange(zone_map_events(), {});
  }

 private:
  gqe::utility::evidence_counters _start{};
};

std::unique_ptr<gqe::expression> greater_than_15()
{
  return std::make_unique<gqe::greater_expression>(
    std::make_unique<gqe::column_reference_expression>(0),
    std::make_unique<gqe::literal_expression<int32_t>>(15));
}

}  // namespace

class OneshotZoneMapBindOnceTest : public OneshotInMemoryReaderTest {
 protected:
  OneshotZoneMapBindOnceTest()
  {
    get_query_ctx()->parameters.use_partition_pruning   = true;
    get_query_ctx()->parameters.zone_map_partition_size = 2;
    // Four row groups of four rows, two zone-map partitions each: {0..3}, {10..13}, {20..23},
    // {30..33}. `value > 15` prunes the first two row groups and keeps the last two.
    for (int32_t base = 0; base < 40; base += 10) {
      append_row_group(row_groups, {{base, base + 1, base + 2, base + 3}}, 2);
    }
  }

  ~OneshotZoneMapBindOnceTest() override
  {
    get_query_ctx()->parameters.zone_map_bind_once =
      gqe::make_optimization_parameters(/*only_defaults=*/true).zone_map_bind_once;
  }

  /** @brief The rows of each split of `task`: one per row group, then all row groups at once. */
  std::vector<std::vector<int32_t>> read_splits(gqe::storage::oneshot_in_memory_read_task& task)
  {
    std::vector<std::vector<int32_t>> rows;
    for (std::size_t row_group = 0; row_group < row_groups.size(); ++row_group) {
      auto const split = task.split({row_group, row_group + 1});
      rows.push_back(int32_rows(execute_once(*split, ctx_ref())));
    }
    rows.push_back(int32_rows(execute_once(task, ctx_ref())));
    return rows;
  }

  gqe::storage::oneshot_in_memory_read_task make_task()
  {
    return gqe::storage::oneshot_in_memory_read_task{
      row_group_refs(row_groups), {0}, {cudf::data_type{cudf::type_id::INT32}}, greater_than_15()};
  }

  /// H2 item 3: gives `task` a memo when `zone_map_bind_once` is set, as
  /// `physical_qep_transformation` does for the reads it lowers.
  void lower(gqe::storage::oneshot_in_memory_read_task& task)
  {
    if (get_query_ctx()->parameters.zone_map_bind_once) { task.share_zone_map_filter_memo(); }
  }

  row_group_storage row_groups;
};

TEST_F(OneshotZoneMapBindOnceTest, IsOnByDefault)
{
  EXPECT_TRUE(gqe::make_optimization_parameters(/*only_defaults=*/true).zone_map_bind_once);
}

TEST_F(OneshotZoneMapBindOnceTest, SplitTasksShareOneTransformAndOneBinding)
{
  get_query_ctx()->parameters.zone_map_bind_once = true;
  auto shared                                    = make_task();
  lower(shared);
  auto const shared_rows                         = read_splits(shared);

  get_query_ctx()->parameters.zone_map_bind_once = false;
  auto separate                                  = make_task();
  lower(separate);
  auto const separate_rows                       = read_splits(separate);

  EXPECT_EQ(shared_rows, separate_rows);
  EXPECT_EQ(shared_rows.back(), (std::vector<int32_t>{20, 21, 22, 23, 30, 31, 32, 33}));
  EXPECT_TRUE(shared_rows.front().empty());
  // Five tasks and eight row-group evaluations: one transform, one binding (equal schemas).
  ASSERT_NE(shared.shared_zone_map_filter_memo(), nullptr);
  EXPECT_EQ(shared.shared_zone_map_filter_memo()->transforms(), 1u);
  EXPECT_EQ(shared.shared_zone_map_filter_memo()->binds(), 1u);
  // Without the switch there is no memo, in the read or its splits.
  EXPECT_EQ(separate.shared_zone_map_filter_memo(), nullptr);
  auto const split = separate.split({0, 1});
  EXPECT_EQ(dynamic_cast<gqe::storage::oneshot_in_memory_read_task const&>(*split)
              .shared_zone_map_filter_memo(),
            nullptr);
}

TEST_F(OneshotZoneMapBindOnceTest, ReadsDoNotShareTheirMemos)
{
  get_query_ctx()->parameters.zone_map_bind_once = true;
  auto first                                     = make_task();
  lower(first);
  auto second                                    = make_task();
  lower(second);
  std::ignore                                    = execute_once(first, ctx_ref());
  std::ignore                                    = execute_once(second, ctx_ref());
  ASSERT_NE(first.shared_zone_map_filter_memo(), nullptr);
  ASSERT_NE(second.shared_zone_map_filter_memo(), nullptr);
  EXPECT_EQ(first.shared_zone_map_filter_memo()->transforms(), 1u);
  EXPECT_EQ(second.shared_zone_map_filter_memo()->transforms(), 1u);
  EXPECT_NE(first.shared_zone_map_filter_memo(), second.shared_zone_map_filter_memo());
  auto const split = first.split({0, 1});
  EXPECT_EQ(dynamic_cast<gqe::storage::oneshot_in_memory_read_task const&>(*split)
              .shared_zone_map_filter_memo(),
            first.shared_zone_map_filter_memo());
  // Sharing again keeps the memo the splits already share.
  first.share_zone_map_filter_memo();
  EXPECT_EQ(first.shared_zone_map_filter_memo(),
            dynamic_cast<gqe::storage::oneshot_in_memory_read_task const&>(*split)
              .shared_zone_map_filter_memo());
}

TEST_F(OneshotZoneMapBindOnceTest, APublishedRuntimeFilterIsBoundAsANewFilter)
{
  auto const int32_type = cudf::data_type{cudf::type_id::INT32};
  auto const run        = [&](bool bind_once) {
    get_query_ctx()->parameters.zone_map_bind_once = bind_once;
    auto filter = std::make_shared<gqe::qep::runtime_join_filter>(int32_type, 0);
    auto task   = make_task();
    lower(task);
    task.add_runtime_join_filter(filter, 0);
    std::vector<std::vector<int32_t>> rows;
    // Unpublished: only the static filter.
    rows.push_back(int32_rows(execute_once(task, ctx_ref())));
    // Published [12, 21]: the static filter AND the range keeps the partition {20, 21} only.
    cudf::test::fixed_width_column_wrapper<int32_t> keys({12, 21});
    filter->publish(cudf::column_view{keys});
    rows.push_back(int32_rows(execute_once(task, ctx_ref())));
    auto const split = task.split({2, 4});
    rows.push_back(int32_rows(execute_once(*split, ctx_ref())));
    auto const* const memo = task.shared_zone_map_filter_memo();
    return std::make_pair(rows, memo != nullptr ? memo->binds() : std::size_t{0});
  };
  auto const [shared_rows, shared_binds]     = run(true);
  auto const [separate_rows, separate_binds] = run(false);
  EXPECT_EQ(shared_rows, separate_rows);
  EXPECT_EQ(shared_rows[0], (std::vector<int32_t>{20, 21, 22, 23, 30, 31, 32, 33}));
  EXPECT_EQ(shared_rows[1], (std::vector<int32_t>{20, 21}));
  EXPECT_EQ(shared_rows[2], (std::vector<int32_t>{20, 21}));
  // The static filter, then the static filter with the range; the split reuses the latter.
  EXPECT_EQ(shared_binds, 2u);
  EXPECT_EQ(separate_binds, 0u);
}

TEST_F(OneshotZoneMapBindOnceTest, EvidenceIsTheSameWithAndWithoutTheMemo)
{
  auto const capture_run = [&](bool bind_once) {
    get_query_ctx()->parameters.zone_map_bind_once = bind_once;
    auto task                                      = make_task();
    lower(task);
    zone_map_evidence_capture capture;
    std::ignore = read_splits(task);
    return capture.take();
  };
  auto const shared   = capture_run(true);
  auto const separate = capture_run(false);
  EXPECT_EQ(shared, separate);
  if (gqe::utility::evidence_enabled()) {
    // One `host_partition_filter` mark per row-group evaluation, with or without the memo.
    auto const marks = std::ranges::count_if(shared, [](auto const& event) {
      return event.first == zone_map_evidence_event::mark &&
             event.second.find("host_partition_filter:zone_map") != std::string::npos;
    });
    EXPECT_EQ(marks, 8);
  }
}
