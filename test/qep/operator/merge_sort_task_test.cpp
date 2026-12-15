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

#include <gqe/qep/operator/merge_sort.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using int32_column_wrapper = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64_column_wrapper = cudf::test::fixed_width_column_wrapper<int64_t>;
using bool_column_wrapper  = cudf::test::fixed_width_column_wrapper<bool>;

class merge_sort_private_state final : public gqe::qep::task_private_state {};

gqe::qep::state_container make_owned_table(std::vector<std::unique_ptr<cudf::column>> columns)
{
  return gqe::qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

gqe::qep::state_container make_two_column_table(std::initializer_list<int64_t> first,
                                                std::initializer_list<int64_t> second)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column_wrapper(first).release());
  columns.push_back(int64_column_wrapper(second).release());
  return make_owned_table(std::move(columns));
}

gqe::qep::position_list_handle positions(std::initializer_list<int32_t> values)
{
  return gqe::qep::make_position_list(int32_column_wrapper(values).release(),
                                      gqe::query_stream::default_stream());
}

gqe::qep::shared_state make_indirect_state()
{
  gqe::qep::state_container sources;
  sources.push_back(gqe::qep::make_shared_state(
    gqe::qep::state_kind::cudf_column{int64_column_wrapper{1}.release()},
    gqe::query_stream::default_stream()));
  auto relation = gqe::qep::indirect_table_source_state::make(std::move(sources));
  auto source   = gqe::qep::indirect_gather_source_state::make(
    std::move(relation), positions({0}), cudf::out_of_bounds_policy::DONT_CHECK);
  return gqe::qep::indirect_column_state::make(std::move(source), 0);
}

class QepMergeSortTaskTest : public gqe::test::BaseFixture {
 protected:
  QepMergeSortTaskTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()} {}

  gqe::qep::state_container run(
    gqe::qep::merge_sort_task const& task,
    std::vector<gqe::qep::state_container_view> inputs,
    gqe::query_stream const& stream_handle = gqe::query_stream::default_stream(),
    rmm::device_async_resource_ref mr      = cudf::get_current_device_resource_ref())
  {
    auto accumulator = task.initialize(ctx_ref, stream_handle, mr);
    for (auto input : inputs) {
      task.next(input, accumulator, ctx_ref, stream_handle, mr);
    }
    return task.finalize(std::move(accumulator), ctx_ref, stream_handle, mr);
  }

  gqe::context_reference ctx_ref;
};

TEST_F(QepMergeSortTaskTest, RejectsInvalidConstruction)
{
  using type     = cudf::data_type;
  auto const i64 = type{cudf::type_id::INT64};

  EXPECT_THROW(
    gqe::qep::merge_sort_task({0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {}),
    std::invalid_argument);
  EXPECT_THROW(gqe::qep::merge_sort_task({}, {}, {}, {i64}), std::invalid_argument);
  EXPECT_THROW(gqe::qep::merge_sort_task({0}, {}, {cudf::null_order::AFTER}, {i64}),
               std::invalid_argument);
  EXPECT_THROW(gqe::qep::merge_sort_task({0}, {cudf::order::ASCENDING}, {}, {i64}),
               std::invalid_argument);
  EXPECT_THROW(
    gqe::qep::merge_sort_task({-1}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64}),
    std::invalid_argument);
  EXPECT_THROW(
    gqe::qep::merge_sort_task({1}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64}),
    std::invalid_argument);
}

TEST_F(QepMergeSortTaskTest, RejectsUnsupportedAndMalformedInputShapes)
{
  auto const i64 = cudf::data_type{cudf::type_id::INT64};
  gqe::qep::merge_sort_task task{{0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64}};
  auto accumulator = task.initialize(ctx_ref);

  gqe::qep::state_container empty;
  EXPECT_THROW(task.next(empty, accumulator, ctx_ref), std::logic_error);

  auto count_only = gqe::qep::make_row_count_container(1);
  EXPECT_THROW(task.next(count_only, accumulator, ctx_ref), std::logic_error);

  auto masked = gqe::qep::state_container_builder()
                  .add_state(gqe::qep::state_kind::valid_mask{bool_column_wrapper{true}.release()},
                             gqe::query_stream::default_stream())
                  .add_state(gqe::qep::state_kind::cudf_column{int64_column_wrapper{1}.release()},
                             gqe::query_stream::default_stream())
                  .build();
  EXPECT_THROW(task.next(masked, accumulator, ctx_ref), std::logic_error);

  gqe::qep::state_container indirect{make_indirect_state()};
  EXPECT_THROW(task.next(indirect, accumulator, ctx_ref), std::logic_error);

  gqe::qep::state_container private_input{gqe::qep::make_shared_state(
    gqe::qep::state_kind::task_private{std::make_unique<merge_sort_private_state>()})};
  EXPECT_THROW(task.next(private_input, accumulator, ctx_ref), std::logic_error);

  gqe::qep::state_container null_slot{nullptr};
  EXPECT_THROW(task.next(null_slot, accumulator, ctx_ref), std::logic_error);

  gqe::qep::state_container null_column{gqe::qep::make_shared_state(
    gqe::qep::state_kind::cudf_column{nullptr}, gqe::query_stream::default_stream())};
  EXPECT_THROW(task.next(null_column, accumulator, ctx_ref), std::logic_error);

  auto wrong_count = make_two_column_table({1}, {2});
  EXPECT_THROW(task.next(wrong_count, accumulator, ctx_ref), std::logic_error);

  std::vector<std::unique_ptr<cudf::column>> wrong_type_columns;
  wrong_type_columns.push_back(int32_column_wrapper{1}.release());
  auto wrong_type = make_owned_table(std::move(wrong_type_columns));
  EXPECT_THROW(task.next(wrong_type, accumulator, ctx_ref), std::logic_error);

  gqe::qep::merge_sort_task two_column_task{
    {0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64, i64}};
  auto two_column_accumulator = two_column_task.initialize(ctx_ref);
  gqe::qep::state_container mismatched_rows;
  mismatched_rows.push_back(gqe::qep::make_shared_state(
    gqe::qep::state_kind::cudf_column{int64_column_wrapper{1, 2}.release()},
    gqe::query_stream::default_stream()));
  mismatched_rows.push_back(gqe::qep::make_shared_state(
    gqe::qep::state_kind::cudf_column{int64_column_wrapper{3}.release()},
    gqe::query_stream::default_stream()));
  EXPECT_THROW(two_column_task.next(mismatched_rows, two_column_accumulator, ctx_ref),
               std::logic_error);
}

TEST_F(QepMergeSortTaskTest, SortsNonLeadingKeyAndPreservesLogicalColumnOrder)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column_wrapper{30, 10, 20}.release());
  columns.push_back(int64_column_wrapper{3, 1, 2}.release());
  columns.push_back(int64_column_wrapper{300, 100, 200}.release());
  auto input = make_owned_table(std::move(columns));
  gqe::qep::merge_sort_task task{{1},
                                 {cudf::order::ASCENDING},
                                 {cudf::null_order::AFTER},
                                 {cudf::data_type{cudf::type_id::INT64},
                                  cudf::data_type{cudf::type_id::INT64},
                                  cudf::data_type{cudf::type_id::INT64}}};

  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_first{10, 20, 30};
  int64_column_wrapper expected_key{1, 2, 3};
  int64_column_wrapper expected_third{100, 200, 300};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_first);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_key);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(2), expected_third);
}

TEST_F(QepMergeSortTaskTest, MultipleChunksAreMergedIntoOneGlobalOrdering)
{
  auto first  = make_two_column_table({1, 4, 7}, {10, 40, 70});
  auto second = make_two_column_table({2, 3, 8}, {20, 30, 80});
  gqe::qep::merge_sort_task task{
    {0},
    {cudf::order::ASCENDING},
    {cudf::null_order::AFTER},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}}};

  auto result = run(task, {first, second});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_keys{1, 2, 3, 4, 7, 8};
  int64_column_wrapper expected_payload{10, 20, 30, 40, 70, 80};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_keys);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_payload);
}

TEST_F(QepMergeSortTaskTest, MixedKeyOrdersAndNullPrecedencesSortNullableColumns)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    int32_column_wrapper{{2, 0, 1, 1, 0}, {true, false, true, true, false}}.release());
  columns.push_back(
    int32_column_wrapper{{0, 5, 3, 0, 0}, {false, true, true, false, false}}.release());
  columns.push_back(
    int64_column_wrapper{{20, 10, 30, 40, 50}, {true, true, false, true, true}}.release());
  auto input = make_owned_table(std::move(columns));
  gqe::qep::merge_sort_task task{{0, 1},
                                 {cudf::order::ASCENDING, cudf::order::DESCENDING},
                                 {cudf::null_order::AFTER, cudf::null_order::BEFORE},
                                 {cudf::data_type{cudf::type_id::INT32},
                                  cudf::data_type{cudf::type_id::INT32},
                                  cudf::data_type{cudf::type_id::INT64}}};

  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int32_column_wrapper expected_first{{1, 1, 2, 0, 0}, {true, true, true, false, false}};
  int32_column_wrapper expected_second{{3, 0, 0, 5, 0}, {true, false, false, true, false}};
  int64_column_wrapper expected_payload{{30, 40, 20, 10, 50}, {false, true, true, true, true}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_first);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_second);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(2), expected_payload);
}

TEST_F(QepMergeSortTaskTest, RepeatedKeysProduceOneGlobalOrdering)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column_wrapper{30, 10, 20}.release());
  columns.push_back(int64_column_wrapper{3, 1, 2}.release());
  columns.push_back(int64_column_wrapper{300, 100, 200}.release());
  auto input = make_owned_table(std::move(columns));
  gqe::qep::merge_sort_task task{{1, 1},
                                 {cudf::order::ASCENDING, cudf::order::ASCENDING},
                                 {cudf::null_order::AFTER, cudf::null_order::AFTER},
                                 {cudf::data_type{cudf::type_id::INT64},
                                  cudf::data_type{cudf::type_id::INT64},
                                  cudf::data_type{cudf::type_id::INT64}}};

  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_first{10, 20, 30};
  int64_column_wrapper expected_key{1, 2, 3};
  int64_column_wrapper expected_third{100, 200, 300};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_first);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_key);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(2), expected_third);
}

TEST_F(QepMergeSortTaskTest, SupportsSlicedBorrowedAndOwnedInputStates)
{
  int64_column_wrapper key_owner{9, 3, 1, 2, 8};
  auto sliced_key = cudf::slice(key_owner, {1, 4}).front();
  auto borrowed   = gqe::qep::make_shared_state(gqe::qep::state_kind::cudf_column_view{sliced_key});
  auto owned      = gqe::qep::make_shared_state(
    gqe::qep::state_kind::cudf_column{int64_column_wrapper{30, 10, 20}.release()},
    gqe::query_stream::default_stream());
  gqe::qep::state_container input{owned, borrowed};
  gqe::qep::merge_sort_task task{
    {1},
    {cudf::order::ASCENDING},
    {cudf::null_order::AFTER},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}}};

  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_payload{10, 20, 30};
  int64_column_wrapper expected_keys{1, 2, 3};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_payload);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_keys);
}

TEST_F(QepMergeSortTaskTest, EmptyLifecycleResultsAreSchemaCorrect)
{
  auto const types = std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT64},
                                                  cudf::data_type{cudf::type_id::INT32}};
  gqe::qep::merge_sort_task task{{0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, types};

  auto no_chunks = run(task, {});
  auto empty     = gqe::qep::to_table_view(no_chunks);
  ASSERT_TRUE(empty.has_value());
  EXPECT_EQ(empty->num_columns(), 2);
  EXPECT_EQ(empty->num_rows(), 0);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(cudf::make_empty_column(types[0]));
  columns.push_back(cudf::make_empty_column(types[1]));
  auto zero_chunk  = make_owned_table(std::move(columns));
  auto zero_result = run(task, {zero_chunk});
  auto zero_table  = gqe::qep::to_table_view(zero_result);
  ASSERT_TRUE(zero_table.has_value());
  EXPECT_EQ(zero_table->num_columns(), 2);
  EXPECT_EQ(zero_table->num_rows(), 0);
}

TEST_F(QepMergeSortTaskTest, ProducesRegularMaterializedTable)
{
  auto input = make_two_column_table({2, 1, 1}, {1, 2, 3});
  gqe::qep::merge_sort_task task{
    {0, 1},
    {cudf::order::ASCENDING, cudf::order::DESCENDING},
    {cudf::null_order::AFTER, cudf::null_order::AFTER},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}}};

  auto result = run(task, {input});
  auto table  = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_first{1, 1, 2};
  int64_column_wrapper expected_second{3, 2, 1};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_first);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_second);
}

TEST_F(QepMergeSortTaskTest, ResultRetainsOwnedPayloadAfterInputContainerDies)
{
  gqe::qep::merge_sort_task task{
    {0},
    {cudf::order::ASCENDING},
    {cudf::null_order::AFTER},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}}};
  gqe::qep::state_container result;
  {
    auto input = make_two_column_table({3, 1, 2}, {30, 10, 20});
    result     = run(task, {input});
  }

  int64_column_wrapper expected_payload{10, 20, 30};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gqe::qep::to_table_view(result)->column(1), expected_payload);
}

TEST_F(QepMergeSortTaskTest, CloneIsIndependentAndEquivalent)
{
  auto original = std::make_unique<gqe::qep::merge_sort_task>(
    std::vector<cudf::size_type>{0},
    std::vector<cudf::order>{cudf::order::ASCENDING},
    std::vector<cudf::null_order>{cudf::null_order::AFTER},
    std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT64},
                                 cudf::data_type{cudf::type_id::INT64}});
  auto clone_task = original->clone();
  original.reset();
  auto* clone = dynamic_cast<gqe::qep::merge_sort_task*>(clone_task.get());
  ASSERT_NE(clone, nullptr);
  auto input = make_two_column_table({2, 1}, {20, 10});

  auto result = run(*clone, {input});
  int64_column_wrapper expected{10, 20};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gqe::qep::to_table_view(result)->column(1), expected);
}

TEST_F(QepMergeSortTaskTest, ConcurrentNextCallsProduceOneGlobalOrdering)
{
  gqe::qep::merge_sort_task task{
    {0},
    {cudf::order::ASCENDING},
    {cudf::null_order::AFTER},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}}};
  std::vector<gqe::qep::state_container> chunks;
  chunks.push_back(make_two_column_table({7, 3}, {70, 30}));
  chunks.push_back(make_two_column_table({8, 1}, {80, 10}));
  chunks.push_back(make_two_column_table({6, 2}, {60, 20}));
  chunks.push_back(make_two_column_table({5, 4}, {50, 40}));
  // The column wrappers produce the input chunks on the default stream. The executor normally
  // orders producer work before `next`; reproduce that contract before reading the chunks from
  // independent streams below.
  gqe::query_stream::default_stream().ref().sync();
  auto accumulator = task.initialize(ctx_ref);
  std::vector<gqe::query_stream> streams;
  streams.reserve(chunks.size());
  for (std::size_t index = 0; index < chunks.size(); ++index) {
    streams.push_back(get_query_ctx()->create_stream("merge-sort-worker"));
  }
  std::vector<std::thread> threads;
  for (std::size_t index = 0; index < chunks.size(); ++index) {
    threads.emplace_back(
      [&, index]() { task.next(chunks[index], accumulator, ctx_ref, streams[index]); });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (auto const& stream : streams) {
    stream.ref().sync();
  }

  auto result = task.finalize(std::move(accumulator), ctx_ref);
  // `fold_finalize_adapter_task` retains the accumulator until its finalization stream is
  // synchronized during result publication. Mirror that lifecycle here, then release the
  // per-stream sorted chunks before destroying their explicit streams.
  gqe::query_stream::default_stream().ref().sync();
  accumulator.clear();
  auto table = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_keys{1, 2, 3, 4, 5, 6, 7, 8};
  int64_column_wrapper expected_payload{10, 20, 30, 40, 50, 60, 70, 80};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected_keys);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), expected_payload);
}

TEST_F(QepMergeSortTaskTest, UsesExplicitStreamAndMemoryResourceForOutputAllocations)
{
  auto first  = make_two_column_table({3, 1}, {30, 10});
  auto second = make_two_column_table({4, 2}, {40, 20});
  gqe::qep::merge_sort_task task{
    {0},
    {cudf::order::ASCENDING},
    {cudf::null_order::AFTER},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}}};
  gqe::query_context query_context{gqe::make_optimization_parameters(true)};
  auto const stream_handle = query_context.create_stream("test-explicit-stream");
  rmm::mr::tracking_resource_adaptor mr{cudf::get_current_device_resource_ref()};

  auto result = run(task, {first, second}, stream_handle, mr);
  stream_handle.ref().sync();
  auto table = gqe::qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  EXPECT_TRUE(
    mr.get_outstanding_allocations().contains(const_cast<void*>(table->column(0).head())));
  EXPECT_TRUE(
    mr.get_outstanding_allocations().contains(const_cast<void*>(table->column(1).head())));
}

namespace {

using evidence_events = std::vector<std::pair<gqe::utility::detail::evidence_event, std::string>>;

evidence_events& recorded_events()
{
  static evidence_events events;
  return events;
}

void record_event(gqe::utility::detail::evidence_event event, std::string_view message) noexcept
{
  try {
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief Installs the recording sink for its lifetime and removes it on any exit. */
class scoped_evidence_sink {
 public:
  scoped_evidence_sink()
  {
    recorded_events().clear();
    gqe::utility::detail::set_evidence_sink(&record_event);
  }
  ~scoped_evidence_sink() { gqe::utility::detail::set_evidence_sink(nullptr); }
  scoped_evidence_sink(scoped_evidence_sink const&)            = delete;
  scoped_evidence_sink& operator=(scoped_evidence_sink const&) = delete;
};

/** @brief The events of one `finalize` call of `task` over `chunks` under task label `label`. */
std::pair<gqe::qep::state_container, evidence_events> finalize_with_events(
  gqe::qep::merge_sort_task const& task,
  std::vector<gqe::qep::state_container>& chunks,
  gqe::context_reference ctx_ref,
  std::string_view label)
{
  auto const stream = gqe::query_stream::default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto accumulator  = task.initialize(ctx_ref, stream, mr);
  for (auto& chunk : chunks) {
    task.next(chunk, accumulator, ctx_ref, stream, mr);
  }
  gqe::qep::state_container result;
  {
    scoped_evidence_sink const sink;
    gqe::utility::evidence_task_call const call{label, "finalize", "gqe::qep::merge_sort_task"};
    result = task.finalize(std::move(accumulator), ctx_ref, stream, mr);
  }
  return {std::move(result), std::exchange(recorded_events(), {})};
}

}  // namespace

// ctest runs this binary with and without `GQE_EVIDENCE`. cuDF merges by copying when exactly one
// input has rows (merge.cu: "If there is only one non-empty table_view, return its copy"), so a
// finalize with exactly one chunk, or with one non-empty and several empty chunks, is marked
// `merge:single_chunk` with a d2d `copy` site, not a `merge` range (the historical Trading O_T
// traces: 1 non-empty + 7 empty chunks, only DtoD copies). Two non-empty chunks still open a
// `merge` range. The whole event sequence is checked: one task range, a two-site inventory, the
// outcome, and a copy of exactly the lone chunk's 2 x 2 INT64 values (32 bytes, no validity,
// offsets or chars), each site once, with no lost record.
TEST_F(QepMergeSortTaskTest, OneNonEmptyChunkIsMarkedACopy)
{
  namespace evidence = gqe::utility;
  using event_kind   = evidence::detail::evidence_event;
  auto const i64     = cudf::data_type{cudf::type_id::INT64};
  gqe::qep::merge_sort_task task{
    {0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64, i64}};
  std::string const task_range = "gqe_task:r5.sort#f:finalize:gqe::qep::merge_sort_task";
  // {chunk count, position of the lone non-empty chunk}: the only chunk, the lone non-empty chunk
  // among four in each position, and (position 4) a second non-empty chunk.
  for (auto const& [count, lone_at] : {std::pair<std::size_t, std::size_t>{1, 0},
                                       std::pair<std::size_t, std::size_t>{4, 0},
                                       std::pair<std::size_t, std::size_t>{4, 1},
                                       std::pair<std::size_t, std::size_t>{4, 3},
                                       std::pair<std::size_t, std::size_t>{4, 4}}) {
    bool const lone = lone_at < count;
    SCOPED_TRACE(::testing::Message() << count << " chunks, lone at " << lone_at);
    std::vector<gqe::qep::state_container> chunks;
    for (std::size_t index = 0; index < count; ++index) {
      chunks.push_back(index == (lone ? lone_at : std::size_t{1})
                         ? make_two_column_table({3, 1}, {30, 10})
                         : make_two_column_table({}, {}));
    }
    if (!lone) { chunks[3] = make_two_column_table({2}, {20}); }
    auto const before     = evidence::evidence_counter_snapshot();
    auto [result, events] = finalize_with_events(task, chunks, ctx_ref, "r5.sort#f");
    auto const after      = evidence::evidence_counter_snapshot();

    auto const table = gqe::qep::to_table_view(result);
    ASSERT_TRUE(table.has_value());
    if (lone) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({1, 3}));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), int64_column_wrapper({10, 30}));
    } else {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({1, 2, 3}));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(1), int64_column_wrapper({10, 20, 30}));
    }
    if (!evidence::evidence_enabled()) {
      EXPECT_TRUE(events.empty());
      continue;
    }
    EXPECT_EQ(after.lost, before.lost);
    evidence_events const expected =
      lone ? evidence_events{{event_kind::range_open, task_range},
                             {event_kind::mark, "gqe_evidence:op_inventory:r5.sort#f:2"},
                             {event_kind::mark,
                              "gqe_evidence:op_outcome:r5.sort#f:0:merge:single_chunk"},
                             {event_kind::range_open,
                              "gqe_op:r5.sort#f:1:copy:dir=d2d:bytes=32:part=values"},
                             {event_kind::range_close, ""},
                             {event_kind::range_close, ""}}
           : evidence_events{{event_kind::range_open, task_range},
                             {event_kind::mark, "gqe_evidence:op_inventory:r5.sort#f:1"},
                             {event_kind::range_open, "gqe_op:r5.sort#f:0:merge"},
                             {event_kind::range_close, ""},
                             {event_kind::range_close, ""}};
    EXPECT_EQ(events, expected);
  }
}

// Codex mark-merge r1: the evidence copy path must not skip cuDF's merge validation. Repeated key
// columns {0, 0} over a one-column table pass construction, but `cudf::merge` rejects them ("Too
// many values in key_cols") even when only one input has rows, so finalize fails with and without
// `GQE_EVIDENCE` (ctest runs both). Shapes: one non-empty chunk, one non-empty and one empty chunk,
// two non-empty and one empty chunk, and (Codex mark-merge r3) one empty chunk and three empty
// chunks, which take the all-empty copy.
TEST_F(QepMergeSortTaskTest, CopyShortcutKeepsMergeValidation)
{
  auto const i64 = cudf::data_type{cudf::type_id::INT64};
  gqe::qep::merge_sort_task task{{0, 0},
                                 {cudf::order::ASCENDING, cudf::order::ASCENDING},
                                 {cudf::null_order::AFTER, cudf::null_order::AFTER},
                                 {i64}};
  auto one_column = [](std::initializer_list<int64_t> values) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column_wrapper(values).release());
    return make_owned_table(std::move(columns));
  };
  for (int const shape : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(shape);
    std::vector<gqe::qep::state_container> chunks;
    if (shape <= 2) {
      chunks.push_back(one_column({2, 1}));
      if (shape >= 1) { chunks.push_back(one_column({})); }
      if (shape == 2) { chunks.push_back(one_column({0})); }
    } else {
      for (int index = 0; index < (shape == 3 ? 1 : 3); ++index) {
        chunks.push_back(one_column({}));
      }
    }
    EXPECT_THROW(finalize_with_events(task, chunks, ctx_ref, "r6.sort#f"), cudf::logic_error);
  }
}

// Codex mark-merge r2: a finalize whose chunks are all empty returns a schema-preserving empty
// table without merging, in both evidence modes (ctest runs both). cuDF's merge matches dictionary
// keys before it checks for empty inputs, and an empty gathered DICTIONARY32 column has no children
// (cuDF 26.10.02 gather.cuh:410, match_keys.cu:103), so merging it reads a missing child. One empty
// chunk and three empty chunks, with an INT64 key and a DICTIONARY32 payload.
TEST_F(QepMergeSortTaskTest, AllEmptyChunksSkipTheMerge)
{
  auto const i64        = cudf::data_type{cudf::type_id::INT64};
  auto const dictionary = cudf::data_type{cudf::type_id::DICTIONARY32};
  gqe::qep::merge_sort_task task{
    {0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64, dictionary}};
  for (std::size_t const count : {1u, 3u}) {
    SCOPED_TRACE(count);
    std::vector<gqe::qep::state_container> chunks;
    for (std::size_t index = 0; index < count; ++index) {
      std::vector<std::unique_ptr<cudf::column>> columns;
      columns.push_back(int64_column_wrapper({}).release());
      columns.push_back(cudf::make_empty_column(dictionary));
      chunks.push_back(make_owned_table(std::move(columns)));
    }
    auto [result, events] = finalize_with_events(task, chunks, ctx_ref, "r7.sort#f");
    auto const table      = gqe::qep::to_table_view(result);
    ASSERT_TRUE(table.has_value());
    EXPECT_EQ(table->num_rows(), 0);
    ASSERT_EQ(table->num_columns(), 2);
    EXPECT_EQ(table->column(0).type(), i64);
    EXPECT_EQ(table->column(1).type(), dictionary);
  }
}

namespace {

/**
 * @brief A two-column chunk: an INT64 key and a DICTIONARY32 payload. `kind` 0 is FLOAT64 keys
 * [NaN] with index [0] (one row), 1 is zero keys with two NULL indices (two rows, built with the
 * owning factory, which keeps the indices' null mask), 2 is empty (no rows, no children).
 */
gqe::qep::state_container make_dictionary_chunk(int kind)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  if (kind == 0) {
    columns.push_back(int64_column_wrapper({5}).release());
    cudf::test::fixed_width_column_wrapper<double> keys{std::nan("")};
    int32_column_wrapper indices{0};
    columns.push_back(cudf::make_dictionary_column(keys.release(), indices.release()));
  } else if (kind == 1) {
    columns.push_back(int64_column_wrapper({5, 6}).release());
    cudf::test::fixed_width_column_wrapper<double> keys{};
    int32_column_wrapper indices{{0, 0}, {false, false}};
    columns.push_back(cudf::make_dictionary_column(keys.release(), indices.release()));
  } else {
    columns.push_back(int64_column_wrapper({}).release());
    columns.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::DICTIONARY32}));
  }
  return make_owned_table(std::move(columns));
}

}  // namespace

// Codex mark-merge r3/r4: a single chunk with a DICTIONARY32 column is copied after cuDF's input
// checks, with and without `GQE_EVIDENCE` (ctest runs both), as the base copied a single chunk
// with evidence on. `cudf::merge` matches dictionary keys first (cuDF 26.10.02
// match_keys.cu:112,140, set_keys.cu:50,188): a NaN key becomes a NULL row, and an all-NULL
// dictionary without keys is rejected. Payloads: FLOAT64 keys [NaN] with index [0], and zero keys
// with two NULL indices. The input is checked first (rows, null count). With evidence the copy is
// marked like any lone chunk, and its payload is recorded as a loss (nested dictionary payloads
// are not described), so a verifier keeps it pending.
TEST_F(QepMergeSortTaskTest, LoneDictionaryChunkIsCopied)
{
  namespace evidence    = gqe::utility;
  auto const i64        = cudf::data_type{cudf::type_id::INT64};
  auto const dictionary = cudf::data_type{cudf::type_id::DICTIONARY32};
  gqe::qep::merge_sort_task task{
    {0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64, dictionary}};
  for (int const kind : {0, 1}) {
    SCOPED_TRACE(kind == 0 ? "nan key" : "all null without keys");
    std::vector<gqe::qep::state_container> chunks;
    chunks.push_back(make_dictionary_chunk(kind));
    {
      auto const input = gqe::qep::to_table_view(chunks.front());
      ASSERT_TRUE(input.has_value());
      ASSERT_EQ(input->num_rows(), kind == 0 ? 1 : 2);
      ASSERT_EQ(input->column(1).size(), kind == 0 ? 1 : 2);
      ASSERT_EQ(input->column(1).null_count(), kind == 0 ? 0 : 2);
    }
    auto const before     = evidence::evidence_counter_snapshot();
    auto [result, events] = finalize_with_events(task, chunks, ctx_ref, "r8.sort#f");
    auto const after      = evidence::evidence_counter_snapshot();
    auto const table      = gqe::qep::to_table_view(result);
    ASSERT_TRUE(table.has_value());
    ASSERT_EQ(table->num_columns(), 2);
    ASSERT_EQ(table->column(1).type(), dictionary);
    if (kind == 0) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({5}));
      auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view{table->column(1)});
      ASSERT_EQ(decoded->size(), 1);
      EXPECT_EQ(decoded->null_count(), 0);
      auto const [values, mask] = cudf::test::to_host<double>(decoded->view());
      ASSERT_EQ(values.size(), 1u);
      EXPECT_TRUE(std::isnan(values[0]));
    } else {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), int64_column_wrapper({5, 6}));
      EXPECT_EQ(table->column(1).size(), 2);
      EXPECT_EQ(table->column(1).null_count(), 2);
    }
    if (!evidence::evidence_enabled()) {
      EXPECT_TRUE(events.empty());
      continue;
    }
    // Pending: the copy's dictionary payload is a counted loss.
    EXPECT_GT(after.lost, before.lost);
    ASSERT_GE(events.size(), 3u);
    EXPECT_EQ(events[1].second, "gqe_evidence:op_inventory:r8.sort#f:2");
    EXPECT_EQ(events[2].second, "gqe_evidence:op_outcome:r8.sort#f:0:merge:single_chunk");
    EXPECT_TRUE(std::ranges::none_of(
      events, [](auto const& event) { return event.second == "gqe_op:r8.sort#f:0:merge"; }));
  }
}

// Codex mark-merge r4: a non-empty dictionary chunk between empty ones is rejected, as by the
// base's `cudf::merge`. An empty gathered dictionary has no children (cuDF 26.10.02
// gather.cuh:410), and `cudf::have_same_types` (type_checks.cpp:27-33) matches a childless
// dictionary only with another empty one, so the input checks fail with "Mismatched column types"
// before any copy, with and without `GQE_EVIDENCE` (ctest runs both).
TEST_F(QepMergeSortTaskTest, DictionaryChunkBetweenEmptyChunksIsRejected)
{
  auto const i64        = cudf::data_type{cudf::type_id::INT64};
  auto const dictionary = cudf::data_type{cudf::type_id::DICTIONARY32};
  gqe::qep::merge_sort_task task{
    {0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, {i64, dictionary}};
  for (int const kind : {0, 1}) {
    SCOPED_TRACE(kind);
    std::vector<gqe::qep::state_container> chunks;
    chunks.push_back(make_dictionary_chunk(2));
    chunks.push_back(make_dictionary_chunk(kind));
    chunks.push_back(make_dictionary_chunk(2));
    try {
      std::ignore = finalize_with_events(task, chunks, ctx_ref, "r9.sort#f");
      ADD_FAILURE() << "finalize did not throw";
    } catch (cudf::logic_error const& error) {
      EXPECT_NE(std::string_view{error.what()}.find("Mismatched column types"),
                std::string_view::npos)
        << error.what();
    }
  }
}
