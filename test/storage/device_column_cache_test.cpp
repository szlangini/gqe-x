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
 * @file
 * @brief P-CACHE: the request-scoped device column cache in `output_table_builder::build`.
 *
 * The tests read local row groups that carry test cache ids, so that the builder keys them like
 * shared row groups, and one shared in-memory table through `remote_table_cache`. They check that
 * a hit returns the same bytes as the host path, that every change of the table identity misses,
 * that fills live outside the query pool and leave its allocations unchanged, the free-memory
 * reserve, the fill on a repeat the plan proves, the budget, the host-path fallback of a hit that
 * cannot allocate, concurrent reads within one request, scope teardown, and invalidation.
 */

#include <gqe/storage/device_column_cache.hpp>

#include <gqe/catalog.hpp>
#include <gqe/context_reference.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/node_manager/context.hpp>
#include <gqe/query_context.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/pruning.hpp>
#include <gqe/storage/segment_layout.hpp>
#include <gqe/storage/shared_memory.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/task_manager/remote_table_cache.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/uuid.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <boost/interprocess/shared_memory_object.hpp>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cudf/column/column.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using gqe::storage::device_cache_table_identity;
using gqe::storage::device_column_cache;

/**
 * @brief A device resource that fails a set number of its next nonempty allocations.
 *
 * The failures throw `rmm::out_of_memory`, as an exhausted pool does. Other calls forward to the
 * upstream resource.
 */
class failing_resource {
 public:
  failing_resource(rmm::device_async_resource_ref upstream, std::shared_ptr<std::atomic<int>> fail)
    : _upstream(upstream), _fail(std::move(fail))
  {
  }

  void* allocate(cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    if (bytes > 0 && _fail->load() > 0) {
      _fail->fetch_sub(1);
      throw rmm::out_of_memory("failing_resource: injected allocation failure");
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

  friend void get_property(failing_resource const&, cuda::mr::device_accessible) noexcept {}

  [[nodiscard]] bool operator==(failing_resource const& other) const noexcept
  {
    return _fail == other._fail;
  }
  [[nodiscard]] bool operator!=(failing_resource const& other) const noexcept
  {
    return !(*this == other);
  }

 private:
  rmm::device_async_resource_ref _upstream;
  std::shared_ptr<std::atomic<int>> _fail;
};

/** @brief The bytes of a device buffer, copied to the host. */
std::vector<std::byte> host_bytes(void const* data, std::size_t size)
{
  std::vector<std::byte> bytes(size);
  if (size > 0) {
    EXPECT_EQ(cudaMemcpy(bytes.data(), data, size, cudaMemcpyDeviceToHost), cudaSuccess);
  }
  return bytes;
}

/**
 * @brief Expect that two built columns have the same type, sizes and buffer bytes.
 *
 * Null masks compare the bits of the column's rows; bits past the last row are undefined.
 */
void expect_same_bytes(cudf::column_view const& a, cudf::column_view const& b)
{
  ASSERT_EQ(a.type(), b.type());
  ASSERT_EQ(a.size(), b.size());
  ASSERT_EQ(a.null_count(), b.null_count());
  ASSERT_EQ(a.nullable(), b.nullable());
  ASSERT_EQ(a.num_children(), b.num_children());
  if (a.type().id() == cudf::type_id::STRING) {
    auto const offsets_a = a.child(0);
    auto const offsets_b = b.child(0);
    ASSERT_EQ(offsets_a.type(), offsets_b.type());
    auto const offset_bytes =
      static_cast<std::size_t>(offsets_a.size()) * cudf::size_of(offsets_a.type());
    EXPECT_EQ(host_bytes(offsets_a.head(), offset_bytes),
              host_bytes(offsets_b.head(), offset_bytes));
  } else {
    auto const value_bytes = static_cast<std::size_t>(a.size()) * cudf::size_of(a.type());
    EXPECT_EQ(host_bytes(a.head(), value_bytes), host_bytes(b.head(), value_bytes));
  }
  if (a.nullable()) {
    auto mask_a = host_bytes(a.null_mask(), (static_cast<std::size_t>(a.size()) + 7) / 8);
    auto mask_b = host_bytes(b.null_mask(), (static_cast<std::size_t>(b.size()) + 7) / 8);
    if (auto const tail = a.size() % 8; tail != 0) {
      auto const keep = static_cast<std::byte>((1U << tail) - 1U);
      mask_a.back() &= keep;
      mask_b.back() &= keep;
    }
    EXPECT_EQ(mask_a, mask_b);
  }
}

/** @brief The streams that the nonempty buffers of `column` retain, recursively. */
void collect_buffer_streams(std::unique_ptr<cudf::column> column,
                            std::vector<cuda::stream_ref>& streams)
{
  auto contents = column->release();
  if (contents.data && contents.data->size() > 0) { streams.push_back(contents.data->stream()); }
  if (contents.null_mask && contents.null_mask->size() > 0) {
    streams.push_back(contents.null_mask->stream());
  }
  for (auto& child : contents.children) {
    collect_buffer_streams(std::move(child), streams);
  }
}

}  // namespace

/**
 * @brief Reads of local row groups with test cache ids, with and without the overlap mutex.
 */
class DeviceColumnCacheTest : public gqe::test::BaseFixtureWithParam<bool> {
 public:
  DeviceColumnCacheTest() : _params(gqe::make_optimization_parameters(false))
  {
    _params.compression_format          = gqe::compression_format::none;
    _params.use_overlap_mtx             = GetParam();
    _params.read_use_zero_copy          = false;
    _params.use_partition_pruning       = false;
    _params.initial_task_manager_memory = std::size_t{256} * 1024 * 1024;
    _params.max_task_manager_memory     = std::size_t{4} * 1024 * 1024 * 1024;
    initialize_contexts(_params);

    // Non-ASCII strings and nulls exercise the chars, offsets, and null mask buffers.
    add_row_group(
      11, {1, 2, 3, 4}, {"alpha", "b\xC3\xA9ta", "", "delta"}, {true, true, false, true});
    add_row_group(12, {5, 6, 7}, {"\xCE\xB5psilon", "zeta", "eta"}, {true, true, true});
  }

  ~DeviceColumnCacheTest() override
  {
    if (cache() != nullptr) { cache()->end_execution(true); }
  }

  [[nodiscard]] device_column_cache* cache()
  {
    return get_task_manager_ctx()->device_column_cache();
  }

  void begin(gqe::utility::uuid const& scope) { begin(scope, _params); }

  void begin(gqe::utility::uuid const& scope, gqe::optimization_parameters const& params)
  {
    ASSERT_NE(cache(), nullptr);
    cache()->begin_execution(scope, params);
  }

  /// Append a row group holding one INT32 and one nullable STRING column, with a cache id.
  void add_row_group(std::uint64_t cache_id,
                     std::vector<int32_t> const& ints,
                     std::vector<std::string> const& strings,
                     std::vector<bool> const& validity)
  {
    cudf::test::fixed_width_column_wrapper<int32_t> int_column(ints.begin(), ints.end());
    cudf::test::strings_column_wrapper string_column(
      strings.begin(), strings.end(), validity.begin());
    _expected_ints.push_back(int_column.release());
    _expected_strings.push_back(string_column.release());

    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    columns.push_back(
      std::make_unique<gqe::storage::contiguous_column>(cudf::column(*_expected_ints.back())));
    columns.push_back(
      std::make_unique<gqe::storage::contiguous_column>(cudf::column(*_expected_strings.back())));
    auto row_group = std::make_unique<gqe::storage::row_group>(std::move(columns));
    row_group->set_device_cache_id(cache_id);
    _row_groups.push_back(std::move(row_group));
  }

  /// Every row of every row group, as the unpruned read selects them.
  std::unique_ptr<gqe::storage::pruning_results_t> full_read(
    std::vector<cudf::size_type> const& column_indexes)
  {
    std::vector<gqe::storage::row_group_interface const*> row_groups;
    for (auto const& row_group : _row_groups) {
      row_groups.push_back(row_group.get());
    }
    return gqe::storage::detail::evaluate_in_memory_pruning(
      row_groups, column_indexes, std::nullopt, false, 0);
  }

  /// Build both columns of every row group.
  std::unique_ptr<cudf::table> build(
    std::optional<device_cache_table_identity> identity,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr           = rmm::mr::get_current_device_resource_ref(),
    std::vector<cudf::size_type> column_indexes = {0, 1})
  {
    std::vector<cudf::data_type> types;
    for (auto const index : column_indexes) {
      types.emplace_back(index == 0 ? cudf::type_id::INT32 : cudf::type_id::STRING);
    }
    gqe::context_reference ctx_ref{get_task_manager_ctx(), get_query_ctx()};
    gqe::storage::output_table_builder builder{
      ctx_ref, column_indexes, std::move(types), full_read(column_indexes)};
    builder.set_device_cache_identity(std::move(identity));
    auto table = builder.build(stream, mr);
    stream.sync();
    return table;
  }

  std::unique_ptr<cudf::table> build(std::optional<device_cache_table_identity> identity)
  {
    return build(std::move(identity), cuda::stream_ref{_stream.value()});
  }

  /// The expected table of both columns.
  std::unique_ptr<cudf::table> expected()
  {
    std::vector<cudf::column_view> ints;
    std::vector<cudf::column_view> strings;
    for (auto const& column : _expected_ints) {
      ints.push_back(column->view());
    }
    for (auto const& column : _expected_strings) {
      strings.push_back(column->view());
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::concatenate(ints));
    columns.push_back(cudf::concatenate(strings));
    return std::make_unique<cudf::table>(std::move(columns));
  }

  gqe::optimization_parameters _params;
  device_cache_table_identity const _identity{gqe::utility::uuid::generate(), 3};
  gqe::utility::uuid const _scope = gqe::utility::uuid::generate();
  rmm::cuda_stream _stream;
  std::vector<std::unique_ptr<cudf::column>> _expected_ints;
  std::vector<std::unique_ptr<cudf::column>> _expected_strings;
  std::vector<std::unique_ptr<gqe::storage::row_group>> _row_groups;
};

// The first read of a request only counts its columns and leaves the device untouched. The second
// fills one entry per column. The third copies them device to device and returns the same bytes as
// the host path, in columns that own their buffers alone and free them on the caller's stream.
TEST_P(DeviceColumnCacheTest, FillOnTheSecondReadThenHitReturnsTheSameBytes)
{
  auto const uncached = build(std::nullopt);
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  auto const first = build(_identity);
  auto stats       = cache()->statistics();
  EXPECT_EQ(stats.counted_reads, 2U);
  EXPECT_EQ(stats.fills, 0U);
  EXPECT_EQ(stats.entries, 0U);
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.reserved_bytes, 0U);
  EXPECT_EQ(stats.used_bytes, 0U);

  auto const second = build(_identity);
  stats             = cache()->statistics();
  EXPECT_EQ(stats.fills, 2U);
  EXPECT_EQ(stats.entries, 2U);
  EXPECT_EQ(stats.hits, 0U);
  EXPECT_EQ(stats.claims, 0U);

  auto third = build(_identity);
  stats      = cache()->statistics();
  EXPECT_EQ(stats.hits, 2U);
  EXPECT_EQ(stats.fills, 2U);
  EXPECT_EQ(stats.counted_reads, 2U);
  EXPECT_EQ(stats.pins, 0U);

  auto const want = expected();
  CUDF_TEST_EXPECT_TABLES_EQUAL(uncached->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(first->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(second->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(third->view(), want->view());
  for (cudf::size_type i = 0; i < want->num_columns(); ++i) {
    expect_same_bytes(second->get_column(i).view(), uncached->get_column(i).view());
    expect_same_bytes(third->get_column(i).view(), uncached->get_column(i).view());
  }

  // The hit owns its buffers: dropping every entry leaves it intact.
  cache()->end_execution(true);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_EQ(cache()->statistics().counted_keys, 0U);
  CUDF_TEST_EXPECT_TABLES_EQUAL(third->view(), want->view());

  auto columns = third->release();
  for (auto& column : columns) {
    std::vector<cuda::stream_ref> streams;
    collect_buffer_streams(std::move(column), streams);
    ASSERT_FALSE(streams.empty());
    for (auto const stream : streams) {
      EXPECT_EQ(stream.get(), _stream.value()) << "A hit retains a stream other than the caller's";
    }
  }
}

// Every change of the table identity is another key: an append or replacement (revision) and a
// DROP and CREATE (table id) read the host table again, as a first read of their own.
TEST_P(DeviceColumnCacheTest, ChangedIdentityMisses)
{
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().fills, 2U);

  auto const new_revision = build(device_cache_table_identity{_identity.table_id, 4});
  EXPECT_EQ(cache()->statistics().hits, 0U);
  EXPECT_EQ(cache()->statistics().fills, 2U);
  EXPECT_EQ(cache()->statistics().counted_reads, 4U);

  auto const recreated = build(device_cache_table_identity{gqe::utility::uuid::generate(), 3});
  EXPECT_EQ(cache()->statistics().hits, 0U);
  EXPECT_EQ(cache()->statistics().fills, 2U);
  EXPECT_EQ(cache()->statistics().counted_reads, 6U);

  auto const again = build(_identity);
  EXPECT_EQ(cache()->statistics().hits, 2U);

  auto const want = expected();
  CUDF_TEST_EXPECT_TABLES_EQUAL(new_revision->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(recreated->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(again->view(), want->view());
}

// A read that does not cover every row of its row groups (a zone-map partition pruned) is not
// cached: its key would not name its rows. It is not even counted, so repeating it never fills.
TEST_P(DeviceColumnCacheTest, PartialReadsAreNotCached)
{
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  // Make the full column 0 a cache entry, so that a partial read would hit it if it were keyed.
  std::ignore = build(
    _identity, cuda::stream_ref{_stream.value()}, rmm::mr::get_current_device_resource_ref(), {0});
  std::ignore = build(
    _identity, cuda::stream_ref{_stream.value()}, rmm::mr::get_current_device_resource_ref(), {0});
  ASSERT_EQ(cache()->statistics().entries, 1U);

  std::vector<cudf::size_type> const column_indexes{0};
  cudf::test::fixed_width_column_wrapper<int32_t> want({2, 3});
  for (int read = 0; read < 3; ++read) {
    auto pruning = std::make_unique<gqe::storage::pruning_results_t>();
    gqe::zone_map::partition partition{
      .pruned = false, .start = 1, .end = 3, .null_counts = {0, 0}};
    pruning->emplace_back(_row_groups.front().get(),
                          gqe::storage::pruning_result_t({partition}, 0));
    gqe::context_reference ctx_ref{get_task_manager_ctx(), get_query_ctx()};
    gqe::storage::output_table_builder builder{
      ctx_ref, column_indexes, {cudf::data_type{cudf::type_id::INT32}}, std::move(pruning)};
    builder.set_device_cache_identity(_identity);
    auto const table =
      builder.build(cuda::stream_ref{_stream.value()}, rmm::mr::get_current_device_resource_ref());
    _stream.synchronize();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->get_column(0).view(), want);
  }
  auto const stats = cache()->statistics();
  EXPECT_EQ(stats.fills, 1U);
  EXPECT_EQ(stats.hits, 0U);
  EXPECT_EQ(stats.counted_reads, 1U);
  EXPECT_EQ(stats.entries, 1U);
}

// A read whose pruning dropped whole row groups reads every row of the others. Its key names
// exactly those row groups: it neither hits the full read's entry nor shares its read count.
TEST_P(DeviceColumnCacheTest, ReadsOfFewerRowGroupsHaveTheirOwnKey)
{
  ASSERT_GE(_row_groups.size(), 2U);
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(
    _identity, cuda::stream_ref{_stream.value()}, rmm::mr::get_current_device_resource_ref(), {0});
  std::ignore = build(
    _identity, cuda::stream_ref{_stream.value()}, rmm::mr::get_current_device_resource_ref(), {0});
  ASSERT_EQ(cache()->statistics().entries, 1U);

  std::vector<cudf::size_type> const column_indexes{0};
  auto const read_last = [&] {
    std::vector<gqe::storage::row_group_interface const*> const row_groups{
      _row_groups.back().get()};
    gqe::context_reference ctx_ref{get_task_manager_ctx(), get_query_ctx()};
    gqe::storage::output_table_builder builder{
      ctx_ref,
      column_indexes,
      {cudf::data_type{cudf::type_id::INT32}},
      gqe::storage::detail::evaluate_in_memory_pruning(
        row_groups, column_indexes, std::nullopt, false, 0)};
    builder.set_device_cache_identity(_identity);
    auto table =
      builder.build(cuda::stream_ref{_stream.value()}, rmm::mr::get_current_device_resource_ref());
    _stream.synchronize();
    return table;
  };
  auto const first = read_last();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(first->get_column(0).view(), _expected_ints.back()->view());
  EXPECT_EQ(cache()->statistics().hits, 0U);
  EXPECT_EQ(cache()->statistics().fills, 1U);
  std::ignore = read_last();
  EXPECT_EQ(cache()->statistics().fills, 2U);
  auto const third = read_last();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(third->get_column(0).view(), _expected_ints.back()->view());
  EXPECT_EQ(cache()->statistics().hits, 1U);
}

// Without the parameter, an identity or an execution, reads never touch the cache.
TEST_P(DeviceColumnCacheTest, DisabledCacheIsNeutral)
{
  auto const want = expected();

  // No execution has begun: the cache is inactive.
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), want->view());
  EXPECT_EQ(cache()->statistics().fills, 0U);

  // The parameter is off.
  auto off                    = _params;
  off.use_device_column_cache = false;
  ASSERT_NO_FATAL_FAILURE(begin(_scope, off));
  EXPECT_FALSE(cache()->is_active());
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), want->view());
  EXPECT_EQ(cache()->statistics().fills, 0U);
  EXPECT_EQ(cache()->statistics().hits, 0U);

  // The cache is active, but the read has no identity, or its query turned the cache off.
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(std::nullopt)->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(std::nullopt)->view(), want->view());
  get_query_ctx()->parameters.use_device_column_cache = false;
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), want->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), want->view());
  EXPECT_EQ(cache()->statistics().fills, 0U);
  EXPECT_EQ(cache()->statistics().counted_reads, 0U);
  get_query_ctx()->parameters.use_device_column_cache = true;
}

// Entries and read counts live within their request: the executions of one scope share them, the
// final execution drops them, and an execution of another scope starts empty.
TEST_P(DeviceColumnCacheTest, ScopeTeardown)
{
  // A read in one execution and its repeat in the next, as of a recursive CTE's iterations: the
  // count carries over, so the repeat fills.
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  cache()->end_execution(false);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_EQ(cache()->statistics().counted_keys, 2U);
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  cache()->end_execution(false);
  EXPECT_EQ(cache()->statistics().entries, 2U);

  // A later execution of the same request, such as a recursive CTE's next iteration.
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().hits, 2U);
  cache()->end_execution(true);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_EQ(cache()->statistics().used_bytes, 0U);

  EXPECT_EQ(cache()->statistics().counted_keys, 0U);

  // The next request counts and fills anew; an execution of yet another request drops its entries.
  ASSERT_NO_FATAL_FAILURE(begin(gqe::utility::uuid::generate()));
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().hits, 2U);
  EXPECT_EQ(cache()->statistics().entries, 2U);
  ASSERT_NO_FATAL_FAILURE(begin(gqe::utility::uuid::generate()));
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_EQ(cache()->statistics().counted_keys, 0U);

  // An execution outside any request drops every entry and leaves the cache unused.
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().entries, 2U);
  cache()->begin_execution(std::nullopt, _params);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_FALSE(cache()->is_active());
}

// The budget bounds the cached bytes; admitting another column evicts the least recently used.
TEST_P(DeviceColumnCacheTest, BudgetEvictsTheLeastRecentlyUsed)
{
  // Seven INT32 values are 28 bytes, which the budget counts as one 256-byte buffer: one entry
  // fits, two do not.
  auto small                      = _params;
  small.device_column_cache_bytes = 300;
  ASSERT_NO_FATAL_FAILURE(begin(_scope, small));
  device_cache_table_identity const other{gqe::utility::uuid::generate(), 0};
  auto const stream = cuda::stream_ref{_stream.value()};
  auto const mr     = rmm::mr::get_current_device_resource_ref();

  std::ignore = build(_identity, stream, mr, {0});
  std::ignore = build(_identity, stream, mr, {0});
  EXPECT_EQ(cache()->statistics().entries, 1U);
  EXPECT_EQ(cache()->statistics().used_bytes, 256U);
  std::ignore = build(other, stream, mr, {0});
  std::ignore = build(other, stream, mr, {0});
  EXPECT_EQ(cache()->statistics().entries, 1U);
  EXPECT_EQ(cache()->statistics().evictions, 1U);
  EXPECT_LE(cache()->statistics().used_bytes, 300U);

  // The first table's column was evicted, the second one's is still there. The first column is
  // known to repeat, so its next read fills again at once.
  std::ignore = build(other, stream, mr, {0});
  EXPECT_EQ(cache()->statistics().hits, 1U);
  auto const reread = build(_identity, stream, mr, {0});
  EXPECT_EQ(cache()->statistics().hits, 1U);
  EXPECT_EQ(cache()->statistics().fills, 3U);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(reread->get_column(0).view(), expected()->get_column(0).view());
}

/// The query-pool allocations of one build, as the read's output resource and the current device
/// resource see them.
struct pool_use {
  std::int64_t allocations = 0;  ///< Allocations issued.
  std::int64_t bytes       = 0;  ///< Bytes allocated in total.
  std::int64_t peak_bytes  = 0;  ///< Peak live bytes.
};

// A fill allocates its entry from the cache's arena outside the query pool: the read that fills
// issues exactly the query-pool allocations of the read that only counts, and a hit never needs
// more live pool bytes than a miss. The final execution returns the arena's memory to the device.
TEST_P(DeviceColumnCacheTest, FillsLiveOutsideTheQueryPool)
{
  rmm::mr::statistics_resource_adaptor pool{rmm::mr::get_current_device_resource_ref()};
  auto previous = rmm::mr::set_current_device_resource(pool);
  auto measured = [&] {
    pool.push_counters();
    std::ignore                     = build(_identity, cuda::stream_ref{_stream.value()}, pool);
    auto const [bytes, allocations] = pool.pop_counters();
    return pool_use{allocations.total, bytes.total, bytes.peak};
  };
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  auto const counted = measured();
  ASSERT_EQ(cache()->statistics().fills, 0U);
  auto const filled = measured();
  ASSERT_EQ(cache()->statistics().fills, 2U);
  auto const hit = measured();
  ASSERT_EQ(cache()->statistics().hits, 2U);
  std::ignore = rmm::mr::set_current_device_resource(std::move(previous));

  EXPECT_EQ(filled.allocations, counted.allocations);
  EXPECT_EQ(filled.bytes, counted.bytes);
  EXPECT_EQ(filled.peak_bytes, counted.peak_bytes);
  EXPECT_LE(hit.peak_bytes, counted.peak_bytes);
  EXPECT_GT(cache()->arena_reserved_bytes(), 0U);

  cache()->end_execution(true);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_EQ(cache()->arena_reserved_bytes(), 0U);
}

// The cache fills only while the device keeps the reserve free beyond the fill: with a reserve
// larger than any device, the repeat is read from the host table and nothing is cached.
TEST_P(DeviceColumnCacheTest, TheFreeMemoryReserveBlocksFills)
{
  auto reserved                               = _params;
  reserved.device_column_cache_min_free_bytes = std::uint64_t{1} << 50;
  ASSERT_NO_FATAL_FAILURE(begin(_scope, reserved));
  auto const want = expected();
  for (int read = 0; read < 3; ++read) {
    CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), want->view());
  }
  auto const stats = cache()->statistics();
  EXPECT_EQ(stats.fills, 0U);
  EXPECT_EQ(stats.hits, 0U);
  EXPECT_EQ(stats.entries, 0U);
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.reserved_bytes, 0U);
  EXPECT_EQ(cache()->arena_reserved_bytes(), 0U);
}

// Where the plan proves the repeat, the first read fills: the recursive term's executions, and a
// column that another read node of the same plan also projects. Other columns count first.
TEST_P(DeviceColumnCacheTest, ARepeatThePlanProvesFillsOnTheFirstRead)
{
  ASSERT_NE(cache(), nullptr);
  // The index's counters are cumulative since construction: compare deltas.
  auto const start = cache()->statistics();
  cache()->begin_execution(_scope, _params, true);
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().fills - start.fills, 2U);
  EXPECT_EQ(cache()->statistics().counted_reads - start.counted_reads, 0U);
  cache()->end_execution(true);

  auto const before = cache()->statistics();
  ASSERT_NO_FATAL_FAILURE(begin(gqe::utility::uuid::generate()));
  auto hinted               = _identity;
  hinted.repeated_positions = {1};
  std::ignore               = build(hinted);
  EXPECT_EQ(cache()->statistics().fills - before.fills, 1U) << "Only the string column is hinted";
  EXPECT_EQ(cache()->statistics().counted_reads - before.counted_reads, 1U);
  auto const second = build(hinted);
  EXPECT_EQ(cache()->statistics().fills - before.fills, 2U);
  EXPECT_EQ(cache()->statistics().hits - before.hits, 1U);
  EXPECT_EQ(cache()->statistics().string_hits - before.string_hits, 1U);
  CUDF_TEST_EXPECT_TABLES_EQUAL(second->view(), expected()->view());
}

// A request that ends without its final execution (a failed query, a failed plan step) drops its
// entries and read counts when the node manager ends its scope; other scopes are untouched.
TEST_P(DeviceColumnCacheTest, EndScopeDropsTheRequest)
{
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  std::ignore = build(_identity);
  cache()->end_execution(false);
  ASSERT_EQ(cache()->statistics().entries, 2U);

  cache()->end_scope(gqe::utility::uuid::generate());
  EXPECT_EQ(cache()->statistics().entries, 2U);
  cache()->end_scope(_scope);
  EXPECT_EQ(cache()->statistics().entries, 0U);
  EXPECT_EQ(cache()->statistics().counted_keys, 0U);
  EXPECT_EQ(cache()->statistics().used_bytes, 0U);
  EXPECT_EQ(cache()->arena_reserved_bytes(), 0U);
}

// A hit that cannot allocate its output evicts its entry and reads the host table, as without the
// cache, with no pin held while the host path allocates.
TEST_P(DeviceColumnCacheTest, HitThatCannotAllocateReadsTheHostTable)
{
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  std::ignore = build(_identity);
  std::ignore = build(_identity);
  ASSERT_EQ(cache()->statistics().entries, 2U);

  auto fail = std::make_shared<std::atomic<int>>(1);
  cuda::mr::any_resource<cuda::mr::device_accessible> failing{
    failing_resource{rmm::mr::get_current_device_resource_ref(), fail}};
  auto const table = build(_identity, cuda::stream_ref{_stream.value()}, failing);
  EXPECT_EQ(fail->load(), 0);
  CUDF_TEST_EXPECT_TABLES_EQUAL(table->view(), expected()->view());

  auto const stats = cache()->statistics();
  EXPECT_EQ(stats.pins, 0U);
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.entries, 0U) << "The bypassed hits' entries are evicted";
  EXPECT_EQ(stats.evictions, 2U);

  // The next read fills again.
  std::ignore = build(_identity);
  EXPECT_EQ(cache()->statistics().fills, 4U);
}

// Concurrent reads of the same columns within one request: the first counts them, the next fills
// each column once, and the others wait for the fill and copy it.
TEST_P(DeviceColumnCacheTest, ConcurrentReadsFillOnce)
{
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  constexpr int num_threads = 8;
  // The streams outlive the results, whose buffers are freed on them.
  std::vector<rmm::cuda_stream> streams(num_threads);
  std::vector<std::unique_ptr<cudf::table>> results(num_threads);
  std::vector<std::thread> threads;
  std::atomic<int> failures{0};
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&, t] {
      try {
        results[t] = build(_identity, cuda::stream_ref{streams[t].value()});
      } catch (...) {
        ++failures;
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  ASSERT_EQ(failures.load(), 0);
  auto const want = expected();
  for (auto const& result : results) {
    ASSERT_NE(result, nullptr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), want->view());
  }
  auto const stats = cache()->statistics();
  EXPECT_EQ(stats.counted_reads, 2U);
  EXPECT_EQ(stats.fills, 2U);
  EXPECT_EQ(stats.hits, 2U * (num_threads - 2));
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.pins, 0U);
  EXPECT_EQ(stats.reserved_bytes, 0U);
}

namespace {

std::mutex evidence_mutex;
std::vector<std::string> evidence_marks;

void collect_evidence(gqe::utility::detail::evidence_event event, std::string_view message) noexcept
{
  if (event != gqe::utility::detail::evidence_event::mark) { return; }
  if (!message.starts_with("gqe_evidence:cache_")) { return; }
  try {
    std::lock_guard guard(evidence_mutex);
    evidence_marks.emplace_back(message);
  } catch (...) {
  }
}

/** @brief The collected cache marks since the last call. */
std::vector<std::string> take_evidence_marks()
{
  std::lock_guard guard(evidence_mutex);
  return std::exchange(evidence_marks, {});
}

/** @brief The `:`-separated fields of a mark. */
std::vector<std::string> mark_fields(std::string const& mark)
{
  std::vector<std::string> fields;
  std::size_t start = 0;
  while (true) {
    auto const end = mark.find(':', start);
    fields.push_back(mark.substr(start, end - start));
    if (end == std::string::npos) { break; }
    start = end + 1;
  }
  return fields;
}

}  // namespace

// Opt-in evidence (ctest entry `device_column_cache_evidence`, GQE_EVIDENCE=1): each execution
// with a fill or hit emits its own `cache_scope:<scope>:<execution>` mark before its cache marks,
// an execution without either emits none, and `cache_fill` and `cache_hit` carry the exact bytes
// that their copies move, not the budget's 256-byte-rounded bytes.
TEST_P(DeviceColumnCacheTest, EvidenceMarksAreLazyPerExecutionAndExact)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "Needs GQE_EVIDENCE=1"; }
  gqe::utility::detail::set_evidence_sink(&collect_evidence);
  std::ignore = take_evidence_marks();
  ASSERT_NE(cache(), nullptr);
  auto const scope_text = _scope.to_string();

  // Execution 1 counts: no mark.
  auto const first = gqe::utility::uuid::generate();
  cache()->begin_execution(_scope, _params, false, first);
  std::ignore = build(_identity);
  cache()->end_execution(false);
  EXPECT_TRUE(take_evidence_marks().empty());

  // Execution 2 fills both columns.
  auto const second = gqe::utility::uuid::generate();
  cache()->begin_execution(_scope, _params, false, second);
  std::ignore = build(_identity);
  cache()->end_execution(false);
  auto marks = take_evidence_marks();
  ASSERT_EQ(marks.size(), 3U);
  EXPECT_EQ(marks[0], "gqe_evidence:cache_scope:" + scope_text + ":" + second.to_string());
  std::vector<std::string> fill_bytes(2);
  for (std::size_t i = 1; i < marks.size(); ++i) {
    auto const fields = mark_fields(marks[i]);
    // gqe_evidence, cache_fill, task, entry, position, t=, r=, c=, g=, bytes=, src=.
    ASSERT_EQ(fields.size(), 11U) << marks[i];
    EXPECT_EQ(fields[1], "cache_fill");
    EXPECT_TRUE(fields[10] == "src=copy" || fields[10] == "src=concatenate") << marks[i];
    auto const position = std::stoul(fields[4]);
    ASSERT_LT(position, 2U);
    fill_bytes[position] = fields[9];
  }
  // Seven INT32 values without nulls: 28 bytes, where the budget counts 256.
  EXPECT_EQ(fill_bytes[0], "bytes=28");
  // 30 characters, eight 4-byte offsets and the null mask: far below its rounded 768 bytes.
  ASSERT_TRUE(fill_bytes[1].starts_with("bytes="));
  EXPECT_LT(std::stoul(fill_bytes[1].substr(6)), 256U);

  // Execution 3 hits both, with its own scope mark and the fills' exact bytes.
  auto const third = gqe::utility::uuid::generate();
  cache()->begin_execution(_scope, _params, false, third);
  std::ignore = build(_identity);
  cache()->end_execution(false);
  marks = take_evidence_marks();
  ASSERT_EQ(marks.size(), 3U);
  EXPECT_EQ(marks[0], "gqe_evidence:cache_scope:" + scope_text + ":" + third.to_string());
  for (std::size_t i = 1; i < marks.size(); ++i) {
    auto const fields = mark_fields(marks[i]);
    ASSERT_EQ(fields.size(), 10U) << marks[i];
    EXPECT_EQ(fields[1], "cache_hit");
    EXPECT_EQ(fields[9], fill_bytes.at(std::stoul(fields[4])));
  }

  // The final execution of a new request reads once: no mark, also for the dropped entries.
  cache()->begin_execution(
    gqe::utility::uuid::generate(), _params, false, gqe::utility::uuid::generate());
  std::ignore = build(_identity);
  cache()->end_execution(true);
  EXPECT_TRUE(take_evidence_marks().empty());

  // With the cache off, nothing.
  auto off                    = _params;
  off.use_device_column_cache = false;
  cache()->begin_execution(_scope, off, false, gqe::utility::uuid::generate());
  std::ignore = build(_identity);
  std::ignore = build(_identity);
  cache()->end_execution(true);
  EXPECT_TRUE(take_evidence_marks().empty());
  gqe::utility::detail::set_evidence_sink(nullptr);
}

// CP2: a recursive request bypasses the cache. The node manager sends no scope with any of its
// executions (recursive steps and final plan), and an execution without a scope neither counts,
// fills nor hits, ignores plan hints, emits no cache mark (checked with GQE_EVIDENCE=1, ctest
// `device_column_cache_evidence`), and returns exactly the cache-off result. The control, the same
// reads within a request's scope, still fills and hits.
TEST_P(DeviceColumnCacheTest, ExecutionsWithoutAScopeBypassTheCache)
{
  bool const is_evidence = gqe::utility::evidence_enabled();
  if (is_evidence) { gqe::utility::detail::set_evidence_sink(&collect_evidence); }
  std::ignore = take_evidence_marks();
  ASSERT_NE(cache(), nullptr);
  auto const uncached       = build(std::nullopt);
  auto hinted               = _identity;
  hinted.repeated_positions = {0, 1};

  // Recursive steps and the final plan of a recursive request: no scope.
  auto const start = cache()->statistics();
  for (int execution = 0; execution < 3; ++execution) {
    cache()->begin_execution(std::nullopt, _params, false, gqe::utility::uuid::generate());
    EXPECT_FALSE(cache()->is_active());
    for (int read = 0; read < 3; ++read) {
      auto const table = build(read == 0 ? hinted : _identity);
      CUDF_TEST_EXPECT_TABLES_EQUAL(table->view(), uncached->view());
      for (cudf::size_type i = 0; i < table->num_columns(); ++i) {
        expect_same_bytes(table->get_column(i).view(), uncached->get_column(i).view());
      }
    }
    cache()->end_execution(execution == 2);
  }
  auto const bypassed = cache()->statistics();
  EXPECT_EQ(bypassed.fills, start.fills);
  EXPECT_EQ(bypassed.hits, start.hits);
  EXPECT_EQ(bypassed.hit_lookups, start.hit_lookups);
  EXPECT_EQ(bypassed.counted_reads, start.counted_reads);
  EXPECT_EQ(bypassed.entries, 0U);
  EXPECT_EQ(cache()->arena_reserved_bytes(), 0U);
  EXPECT_TRUE(take_evidence_marks().empty()) << "A bypassed request emits no cache mark";

  // Control: a non-recursive request's scope. The second read fills, the third hits.
  ASSERT_NO_FATAL_FAILURE(begin(_scope));
  for (int read = 0; read < 3; ++read) {
    CUDF_TEST_EXPECT_TABLES_EQUAL(build(_identity)->view(), uncached->view());
  }
  EXPECT_EQ(cache()->statistics().fills - bypassed.fills, 2U);
  EXPECT_EQ(cache()->statistics().hits - bypassed.hits, 2U);
  cache()->end_execution(true);
  if (is_evidence) {
    EXPECT_FALSE(take_evidence_marks().empty()) << "The control emits cache marks";
    gqe::utility::detail::set_evidence_sink(nullptr);
  }
}

INSTANTIATE_TEST_SUITE_P(OverlapMutex,
                         DeviceColumnCacheTest,
                         ::testing::Bool(),
                         [](::testing::TestParamInfo<bool> const& info) {
                           return info.param ? "UseOverlapMtx" : "NoOverlapMtx";
                         });

/**
 * @brief A shared in-memory table read through `remote_table_cache`, as task managers read it.
 */
class DeviceColumnCacheSharedTableTest : public gqe::test::BaseFixture {
 protected:
  /// Append one published row group of INT32 values to the shared table `t`.
  void append(gqe::catalog& catalog, std::vector<int32_t> const& values)
  {
    auto shared_table =
      std::dynamic_pointer_cast<gqe::storage::shared_in_memory_table>(catalog.table_storage("t"));
    ASSERT_NE(shared_table, nullptr);
    auto& segment = get_task_manager_ctx()->shared_memory_segment();
    auto stream   = cudf::get_default_stream();
    auto shared_mr =
      get_task_manager_ctx()->get_table_memory_resource(gqe::memory_kind::shared_segment{});
    gqe::shared_memory_allocator alloc(segment.get_segment_manager());
    cudf::test::fixed_width_column_wrapper<int32_t> column(values.begin(), values.end());
    auto source          = cudf::column(column);
    auto* column_storage = segment.construct<gqe::storage::shared_contiguous_column_storage>(
      boost::interprocess::anonymous_instance)(source.view(), stream, shared_mr, alloc);
    gqe::storage::shared_row_group_storage row_group(source.size(), alloc);
    row_group.columns.push_back(
      {gqe::storage::column_layout::contiguous, segment.get_handle_from_address(column_storage)});
    shared_table->get_row_group_appender()(std::move(row_group));
    stream.sync();
  }

  /// The table's current descriptor, marked cacheable or not.
  gqe::storage::descriptor descriptor(gqe::catalog& catalog, bool cacheable)
  {
    auto desc = std::get<gqe::storage::shared_memory_descriptor>(catalog.storage_descriptor("t"));
    desc.device_cacheable = cacheable;
    return desc;
  }

  /// Read column 0 of every row group of `t` through `tables`.
  std::unique_ptr<cudf::table> read(gqe::task_manager::remote_table_cache const& tables)
  {
    auto table     = tables.get_table("t");
    auto in_memory = std::dynamic_pointer_cast<gqe::storage::in_memory_table_interface>(table);
    EXPECT_NE(in_memory, nullptr);
    std::vector<gqe::storage::row_group_interface const*> row_groups;
    for (std::size_t i = 0; i < in_memory->num_row_groups(); ++i) {
      row_groups.push_back(in_memory->row_group_at(i));
      EXPECT_TRUE(row_groups.back()->device_cache_id().has_value());
    }
    std::vector<cudf::size_type> const column_indexes{0};
    gqe::context_reference ctx_ref{get_task_manager_ctx(), get_query_ctx()};
    gqe::storage::output_table_builder builder{
      ctx_ref,
      column_indexes,
      {cudf::data_type{cudf::type_id::INT32}},
      gqe::storage::detail::evaluate_in_memory_pruning(
        row_groups, column_indexes, std::nullopt, false, 0)};
    builder.set_device_cache_identity(tables.device_cache_identity("t"));
    auto result =
      builder.build(cudf::get_default_stream(), rmm::mr::get_current_device_resource_ref());
    cudf::get_default_stream().sync();
    return result;
  }
};

// The node manager's cacheable flag gives a table its identity, reads of a shared table hit, and
// an append, which bumps the revision, drops the table's entries when the new descriptor arrives.
TEST_F(DeviceColumnCacheSharedTableTest, RemoteTableCacheIdentityAndInvalidation)
{
  boost::interprocess::shared_memory_object::remove(gqe::node_manager::shared_memory_name);
  {
    [[maybe_unused]] gqe::shared_segment created_segment(
      gqe::create_only,
      gqe::node_manager::shared_memory_name,
      8 << 20,
      gqe::segment_layout_policy_type::single_arena_unplaced);
    gqe::catalog catalog{get_task_manager_ctx()};
    catalog.register_table("t",
                           {{"a", cudf::data_type{cudf::type_id::INT32}}},
                           gqe::storage_kind::shared_segment_memory{},
                           gqe::partitioning_schema_kind::none{});
    ASSERT_NO_FATAL_FAILURE(append(catalog, {1, 2, 3}));

    auto* cache = get_task_manager_ctx()->device_column_cache();
    ASSERT_NE(cache, nullptr);
    gqe::task_manager::remote_table_cache tables(get_task_manager_ctx());

    // Not cacheable: no identity.
    tables.update({descriptor(catalog, false)});
    EXPECT_FALSE(tables.device_cache_identity("t").has_value());

    auto const first = std::get<gqe::storage::shared_memory_descriptor>(descriptor(catalog, true));
    tables.update({first});
    auto const identity = tables.device_cache_identity("t");
    ASSERT_TRUE(identity.has_value());
    EXPECT_EQ(identity->table_id, first.table_id);
    EXPECT_EQ(identity->storage_revision, first.storage_revision);

    auto const params = gqe::make_optimization_parameters(false);
    cache->begin_execution(gqe::utility::uuid::generate(), params);
    cudf::test::fixed_width_column_wrapper<int32_t> want_first({1, 2, 3});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(tables)->get_column(0).view(), want_first);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(tables)->get_column(0).view(), want_first);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(tables)->get_column(0).view(), want_first);
    EXPECT_EQ(cache->statistics().fills, 1U);
    EXPECT_EQ(cache->statistics().hits, 1U);

    // An append publishes a new revision. Its descriptor replaces the old one and drops the
    // table's entries and read counts; the read sees the new rows and counts its first read.
    ASSERT_NO_FATAL_FAILURE(append(catalog, {4, 5}));
    auto const second = std::get<gqe::storage::shared_memory_descriptor>(descriptor(catalog, true));
    ASSERT_NE(second.storage_revision, first.storage_revision);
    tables.update({second});
    EXPECT_EQ(cache->statistics().entries, 0U);
    EXPECT_EQ(tables.device_cache_identity("t")->storage_revision, second.storage_revision);
    cudf::test::fixed_width_column_wrapper<int32_t> want_second({1, 2, 3, 4, 5});
    EXPECT_EQ(cache->statistics().counted_keys, 0U);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(tables)->get_column(0).view(), want_second);
    EXPECT_EQ(cache->statistics().fills, 1U);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(tables)->get_column(0).view(), want_second);
    EXPECT_EQ(cache->statistics().hits, 1U);
    EXPECT_EQ(cache->statistics().fills, 2U);

    cache->end_execution(true);
    catalog.unregister_table("t");
  }
  boost::interprocess::shared_memory_object::remove(gqe::node_manager::shared_memory_name);
}
