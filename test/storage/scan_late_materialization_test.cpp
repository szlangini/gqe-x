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
 * @brief CP4: scan-level late materialization and top-k threshold feedback in
 * `oneshot_in_memory_read_task`.
 *
 * Three row groups of 1000 rows with 100-row zone-map partitions hold a sorted BIGINT key, a
 * nullable INTEGER, a nullable string and a DOUBLE. Every read is compared with the exact rows the
 * filter keeps, computed on the host, or, where the read must fall back, with the plain read
 * (`use_scan_late_materialization` off). The interfaces are those of the base engine, so on the
 * base the selective cases fail (the base read returns every candidate partition's rows) and the
 * fallback cases pass.
 */

#include "../utility.hpp"
#include "../../src/storage/scan_late_materialization.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/qep/runtime_join_filter.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/device_cache_identity.hpp>
#include <gqe/storage/device_column_cache.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/uuid.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/oneshot_in_memory_reader.hpp>
#include <gqe/storage/scan_topk.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using expr_ptr = std::shared_ptr<gqe::expression>;

constexpr int rows_per_group = 1000;
constexpr int num_groups     = 3;
constexpr int partition_size = 100;

expr_ptr col(cudf::size_type idx)
{
  return std::make_shared<gqe::column_reference_expression>(idx);
}

template <typename T>
expr_ptr lit(T value)
{
  return std::make_shared<gqe::literal_expression<T>>(value);
}

// Base columns: 0 key (BIGINT, sorted), 1 v (INTEGER, nullable), 2 s (VARCHAR, nullable),
// 3 d (DOUBLE).
std::int64_t key_of(int row) { return std::int64_t{10} * row; }
std::int32_t v_of(int row) { return static_cast<std::int32_t>((row * 7919) % 1000); }
bool v_valid(int row) { return row % 17 != 0; }
std::string s_of(int row) { return "s" + std::to_string(row); }
bool s_valid(int row) { return row % 4 != 3; }
double d_of(int row) { return 0.5 * row; }

/// Host-side rows, in order, that a filter keeps.
using row_predicate = std::function<bool(int)>;

std::vector<int> rows_where(row_predicate const& keep)
{
  std::vector<int> rows;
  for (int row = 0; row < rows_per_group * num_groups; ++row) {
    if (keep(row)) { rows.push_back(row); }
  }
  return rows;
}

/// The expected table of `rows` for a projection of base columns.
std::unique_ptr<cudf::table> expected_table(std::vector<int> const& rows,
                                            std::vector<cudf::size_type> const& projection)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  for (auto const base : projection) {
    switch (base) {
      case 0: {
        std::vector<std::int64_t> values;
        for (auto row : rows) {
          values.push_back(key_of(row));
        }
        columns.push_back(
          cudf::test::fixed_width_column_wrapper<std::int64_t>(values.begin(), values.end())
            .release());
        break;
      }
      case 1: {
        std::vector<std::int32_t> values;
        std::vector<bool> valid;
        for (auto row : rows) {
          values.push_back(v_of(row));
          valid.push_back(v_valid(row));
        }
        bool const has_nulls = std::find(valid.begin(), valid.end(), false) != valid.end();
        columns.push_back(
          has_nulls ? cudf::test::fixed_width_column_wrapper<std::int32_t>(
                        values.begin(), values.end(), valid.begin())
                        .release()
                    : cudf::test::fixed_width_column_wrapper<std::int32_t>(values.begin(),
                                                                          values.end())
                        .release());
        break;
      }
      case 2: {
        std::vector<std::string> values;
        std::vector<bool> valid;
        for (auto row : rows) {
          values.push_back(s_valid(row) ? s_of(row) : std::string{});
          valid.push_back(s_valid(row));
        }
        bool const has_nulls = std::find(valid.begin(), valid.end(), false) != valid.end();
        columns.push_back(
          has_nulls
            ? cudf::test::strings_column_wrapper(values.begin(), values.end(), valid.begin())
                .release()
            : cudf::test::strings_column_wrapper(values.begin(), values.end()).release());
        break;
      }
      default: {
        std::vector<double> values;
        for (auto row : rows) {
          values.push_back(d_of(row));
        }
        columns.push_back(
          cudf::test::fixed_width_column_wrapper<double>(values.begin(), values.end()).release());
        break;
      }
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

/** @brief The events of an evidence sink, for the evidence test. */
std::vector<std::string>& sink_messages()
{
  static std::vector<std::string> messages;
  return messages;
}

void record_message(gqe::utility::detail::evidence_event event, std::string_view message) noexcept
{
  try {
    if (event != gqe::utility::detail::evidence_event::range_close) {
      sink_messages().emplace_back(message);
    }
  } catch (...) {
  }
}

}  // namespace

class ScanLateMaterializationTest : public gqe::test::BaseFixture {
 protected:
  gqe::context_reference ctx_ref() { return {get_task_manager_ctx(), get_query_ctx()}; }

  void SetUp() override
  {
    get_query_ctx()->parameters.use_partition_pruning         = true;
    get_query_ctx()->parameters.zone_map_partition_size       = partition_size;
    get_query_ctx()->parameters.use_scan_late_materialization = true;
    get_query_ctx()->parameters.scan_gather_max_cost_ratio    = 0.5;
  }

  /// Three row groups; with `pinned`, the columns live in registered host memory (zero copy).
  void make_row_groups(bool pinned = false)
  {
    _row_groups.clear();
    for (int group = 0; group < num_groups; ++group) {
      std::vector<std::int64_t> keys;
      std::vector<std::int32_t> vs;
      std::vector<bool> v_valids;
      std::vector<std::string> ss;
      std::vector<bool> s_valids;
      std::vector<double> ds;
      for (int i = 0; i < rows_per_group; ++i) {
        auto const row = group * rows_per_group + i;
        keys.push_back(key_of(row));
        vs.push_back(v_of(row));
        v_valids.push_back(v_valid(row));
        ss.push_back(s_valid(row) ? s_of(row) : std::string{});
        s_valids.push_back(s_valid(row));
        ds.push_back(d_of(row));
      }
      std::vector<std::unique_ptr<cudf::column>> device;
      device.push_back(
        cudf::test::fixed_width_column_wrapper<std::int64_t>(keys.begin(), keys.end()).release());
      device.push_back(cudf::test::fixed_width_column_wrapper<std::int32_t>(
                         vs.begin(), vs.end(), v_valids.begin())
                         .release());
      device.push_back(
        cudf::test::strings_column_wrapper(ss.begin(), ss.end(), s_valids.begin()).release());
      device.push_back(
        cudf::test::fixed_width_column_wrapper<double>(ds.begin(), ds.end()).release());

      std::vector<cudf::column_view> views;
      for (auto const& column : device) {
        views.push_back(column->view());
      }
      auto zone_map = std::make_unique<gqe::local_zone_map>(cudf::table_view{views}, partition_size);
      std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
      for (auto& column : device) {
        if (pinned) {
          // The storage copies the column with the resource it is given: the pinned one.
          columns.push_back(std::make_unique<gqe::storage::contiguous_column>(
            std::move(*column), cudf::get_default_stream(), rmm::device_async_resource_ref{_pinned}));
        } else {
          columns.push_back(std::make_unique<gqe::storage::contiguous_column>(std::move(*column)));
        }
      }
      _row_groups.emplace_back(std::move(columns), std::move(zone_map));
    }
    cudf::get_default_stream().sync();
  }

  std::vector<gqe::storage::row_group_interface const*> refs() const
  {
    std::vector<gqe::storage::row_group_interface const*> out;
    for (auto const& row_group : _row_groups) {
      out.push_back(&row_group);
    }
    return out;
  }

  static std::vector<cudf::data_type> types_of(std::vector<cudf::size_type> const& projection)
  {
    std::vector<cudf::data_type> types;
    for (auto const base : projection) {
      switch (base) {
        case 0: types.emplace_back(cudf::type_id::INT64); break;
        case 1: types.emplace_back(cudf::type_id::INT32); break;
        case 2: types.emplace_back(cudf::type_id::STRING); break;
        default: types.emplace_back(cudf::type_id::FLOAT64); break;
      }
    }
    return types;
  }

  /// Read the row groups once with the given projection and filter.
  std::unique_ptr<cudf::table> read(
    std::vector<cudf::size_type> const& projection,
    expr_ptr const& filter,
    std::optional<gqe::storage::device_cache_table_identity> identity = std::nullopt,
    std::optional<gqe::storage::scan_topk_hint> topk                  = std::nullopt,
    std::shared_ptr<gqe::qep::runtime_join_filter const> runtime      = nullptr,
    std::size_t runtime_position                                      = 0)
  {
    gqe::storage::oneshot_in_memory_read_task task{
      refs(), projection, types_of(projection), filter ? filter->clone() : nullptr};
    task.set_device_cache_identity(std::move(identity));
    task.set_scan_topk_hint(std::move(topk));
    if (runtime != nullptr) { task.add_runtime_join_filter(std::move(runtime), runtime_position); }
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator      = task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
    auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
    if (!output) { throw std::logic_error("one-shot task emitted no output"); }
    task.finalize(std::move(iterator), ctx_ref(), stream, mr);
    auto view = gqe::qep::to_table_view(*output);
    if (!view) { throw std::logic_error("one-shot task emitted no table"); }
    return std::make_unique<cudf::table>(*view);
  }

  /// The plain read, as without late materialization.
  std::unique_ptr<cudf::table> plain_read(std::vector<cudf::size_type> const& projection,
                                          expr_ptr const& filter)
  {
    get_query_ctx()->parameters.use_scan_late_materialization = false;
    auto table = read(projection, filter);
    get_query_ctx()->parameters.use_scan_late_materialization = true;
    return table;
  }

  /// Every buffer of every stored column (values or chars, offsets, validity) is registered host
  /// memory that the device reads at the same address.
  void expect_pinned_sources() const
  {
    auto const expect_host = [](void const* pointer, char const* what) {
      if (pointer == nullptr) { return; }
      cudaPointerAttributes attributes{};
      ASSERT_EQ(cudaPointerGetAttributes(&attributes, pointer), cudaSuccess) << what;
      EXPECT_EQ(attributes.type, cudaMemoryTypeHost) << what;
      EXPECT_EQ(attributes.devicePointer, pointer) << what;
    };
    for (auto const& row_group : _row_groups) {
      for (cudf::size_type c = 0; c < 4; ++c) {
        auto const view =
          dynamic_cast<gqe::storage::contiguous_column_interface const&>(row_group.get_column(c))
            .view();
        expect_host(view.head(), "values or chars");
        if (view.nullable()) { expect_host(view.null_mask(), "validity"); }
        for (auto child = view.child_begin(); child != view.child_end(); ++child) {
          expect_host(child->head(), "offsets");
        }
        if (c == 1 || c == 2) { EXPECT_TRUE(view.nullable()) << "column " << c; }
        if (c == 2) { EXPECT_EQ(view.num_children(), 1) << "string offsets"; }
      }
    }
  }

  rmm::mr::pinned_host_memory_resource _pinned;
  std::deque<gqe::storage::row_group> _row_groups;
};

// 1 % of the rows survive `v >= 990`: the read returns exactly them, in row order, for a
// projection in another order than the table. Strings and both null masks survive the gather.
TEST_F(ScanLateMaterializationTest, SelectiveFilterReturnsExactlyTheSurvivors)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{2, 0, 3, 1};
  auto const rows = rows_where([](int row) { return v_valid(row) && v_of(row) >= 990; });
  ASSERT_GT(rows.size(), 10U);
  auto const expected = expected_table(rows, projection);
  auto const actual   = read(projection, filter);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// The same read from registered host memory: the gather reads the row groups in place.
TEST_F(ScanLateMaterializationTest, ZeroCopyGatherFromPinnedHostMemory)
{
  make_row_groups(/*pinned=*/true);
  expect_pinned_sources();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const rows = rows_where([](int row) { return v_valid(row) && v_of(row) >= 990; });
  auto const expected = expected_table(rows, projection);
  auto const actual   = read(projection, filter);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// Two conjuncts on different columns: `v` (4 bytes) is evaluated first, then `key` only for its
// survivors; zone maps prune the first row group by `key >= 10000`.
TEST_F(ScanLateMaterializationTest, CascadeEvaluatesTheCheaperConjunctFirst)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_equal_expression>(col(0), lit<std::int64_t>(10'000)),
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990)));
  std::vector<cudf::size_type> const projection{3, 2, 1, 0};
  auto const rows = rows_where(
    [](int row) { return key_of(row) >= 10'000 && v_valid(row) && v_of(row) >= 990; });
  ASSERT_FALSE(rows.empty());
  auto const expected = expected_table(rows, projection);
  auto const actual   = read(projection, filter);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// A point filter keeps one row of the one partition that zone maps keep; a second conjunct that no
// survivor meets leaves no row, and the read returns an empty table of the projected types.
TEST_F(ScanLateMaterializationTest, PointAndEmptySurvivors)
{
  make_row_groups();
  int row = 1;
  while (!v_valid(row) || v_of(row) == 500) {
    ++row;
  }
  auto const point =
    std::make_shared<gqe::equal_expression>(col(0), lit<std::int64_t>(key_of(row)));
  std::vector<cudf::size_type> const point_projection{0, 2, 3};
  auto const expected = expected_table(rows_where([&](int r) { return r == row; }), point_projection);
  auto const actual   = read(point_projection, point);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());

  auto const none = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::equal_expression>(col(0), lit<std::int64_t>(key_of(row))),
    std::make_shared<gqe::equal_expression>(col(1), lit<std::int32_t>(500)));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const empty = read(projection, none);
  EXPECT_EQ(empty->num_rows(), 0);
  ASSERT_EQ(empty->num_columns(), 4);
  EXPECT_EQ(empty->get_column(0).type().id(), cudf::type_id::INT64);
  EXPECT_EQ(empty->get_column(1).type().id(), cudf::type_id::INT32);
  EXPECT_EQ(empty->get_column(2).type().id(), cudf::type_id::STRING);
  EXPECT_EQ(empty->get_column(3).type().id(), cudf::type_id::FLOAT64);
}

// Every row survives: no column is worth a gather, so the read falls back to the plain read and
// returns its bytes.
TEST_F(ScanLateMaterializationTest, AllSurvivorsFallBackToThePlainRead)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(0), lit<std::int64_t>(0));
  std::vector<cudf::size_type> const projection{0, 2, 3, 1};
  auto const expected = plain_read(projection, filter);
  auto const actual   = read(projection, filter);
  EXPECT_EQ(actual->num_rows(), rows_per_group * num_groups);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// A zero gather ratio disables the gather: the selective read falls back to the plain read.
TEST_F(ScanLateMaterializationTest, ZeroRatioFallsBackToThePlainRead)
{
  make_row_groups();
  get_query_ctx()->parameters.scan_gather_max_cost_ratio = 0.0;
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const expected = plain_read(projection, filter);
  auto const actual   = read(projection, filter);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// A projection that holds only the filter's columns has nothing to defer: the plain read.
TEST_F(ScanLateMaterializationTest, NothingToDeferKeepsThePlainRead)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{1};
  auto const expected = plain_read(projection, filter);
  auto const actual   = read(projection, filter);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// The cache rule: a column that the read fills or hits is uploaded in full, so the read keeps the
// plain path for it. A first read that fills every column and a second that hits every column
// both return the plain read's bytes; a read whose deferred columns miss without a fill gathers
// them and returns exactly the survivors.
TEST_F(ScanLateMaterializationTest, DeviceCacheFillHitAndMiss)
{
  auto params                          = gqe::make_optimization_parameters(false);
  params.compression_format            = gqe::compression_format::none;
  // No partition pruning: the cache keys whole row groups, and `v >= 990` leaves qualifying rows
  // in only some partitions of each row group.
  params.use_partition_pruning         = false;
  params.zone_map_partition_size       = partition_size;
  params.use_scan_late_materialization = true;
  params.use_device_column_cache       = true;
  params.initial_task_manager_memory   = std::size_t{256} * 1024 * 1024;
  params.max_task_manager_memory       = std::size_t{4} * 1024 * 1024 * 1024;
  initialize_contexts(params);
  auto* cache = get_task_manager_ctx()->device_column_cache();
  ASSERT_NE(cache, nullptr);
  make_row_groups();
  for (std::size_t group = 0; group < _row_groups.size(); ++group) {
    _row_groups[group].set_device_cache_id(100 + group);
  }
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const plain = plain_read(projection, filter);

  cache->begin_execution(gqe::utility::uuid::generate(), params);
  gqe::storage::device_cache_table_identity const repeated{
    gqe::utility::uuid::generate(), 1, {0, 1, 2, 3}};
  auto const fills_before = cache->statistics().fills;
  auto const filled       = read(projection, filter, repeated);
  EXPECT_GT(cache->statistics().fills, fills_before);
  CUDF_TEST_EXPECT_TABLES_EQUAL(plain->view(), filled->view());

  auto const hits_before = cache->statistics().hits;
  auto const hit         = read(projection, filter, repeated);
  EXPECT_GT(cache->statistics().hits, hits_before);
  CUDF_TEST_EXPECT_TABLES_EQUAL(plain->view(), hit->view());

  gqe::storage::device_cache_table_identity const once{gqe::utility::uuid::generate(), 1, {}};
  auto const missed   = read(projection, filter, once);
  auto const expected = expected_table(
    rows_where([](int row) { return v_valid(row) && v_of(row) >= 990; }), projection);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), missed->view());
  cache->end_execution(true);
}

namespace {

/// The `scan_build` marks of `label` count 0, 1, ... in order, and each is followed by an
/// inventory block (`op_inventory` for the first, `op_inventory_extend` for later ones) before the
/// next `scan_build` mark or the end.
void expect_builder_blocks(std::vector<std::string> const& messages, std::string const& label)
{
  auto const build_prefix  = "gqe_evidence:scan_build:" + label + ":";
  auto const base_prefix   = "gqe_evidence:op_inventory:" + label + ":";
  auto const extend_prefix = "gqe_evidence:op_inventory_extend:" + label + ":";
  std::size_t builds       = 0;
  bool open                = false;
  for (auto const& m : messages) {
    if (m.starts_with(build_prefix)) {
      EXPECT_FALSE(open) << "builder " << builds - 1 << " declared no block";
      EXPECT_TRUE(m.starts_with(build_prefix + std::to_string(builds) + ":cached=")) << m;
      ++builds;
      open = true;
    } else if (open && (m.starts_with(base_prefix) || m.starts_with(extend_prefix))) {
      EXPECT_EQ(m.starts_with(base_prefix), builds == 1) << m;
      open = false;
    }
  }
  EXPECT_GT(builds, 0U);
  EXPECT_FALSE(open) << "the last builder declared no block";
}

}  // namespace

// With GQE_EVIDENCE=1 (its own ctest entry): the read's step-by-step inventory loses no record,
// opens with `scan_lm`, extends its inventory, and names its zero-copy gathers.
TEST_F(ScanLateMaterializationTest, EvidenceDeclaresEveryStep)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  make_row_groups(/*pinned=*/true);
  expect_pinned_sources();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  sink_messages().clear();
  gqe::utility::detail::set_evidence_sink(&record_message);
  auto const before = gqe::utility::evidence_counter_snapshot();
  {
    std::string const label{"r1.read#0"};
    gqe::storage::oneshot_in_memory_read_task task{
      refs(), projection, types_of(projection), filter->clone()};
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator = [&] {
      gqe::utility::evidence_task_call const call{label, "initialize", "oneshot_in_memory_read_task"};
      return task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
    }();
    gqe::utility::evidence_task_call const call{label, "next", "oneshot_in_memory_read_task"};
    auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
    ASSERT_TRUE(output.has_value());
  }
  auto const after = gqe::utility::evidence_counter_snapshot();
  gqe::utility::detail::set_evidence_sink(nullptr);
  EXPECT_EQ(after.lost, before.lost);
  auto const has = [](std::string_view prefix) {
    return std::ranges::any_of(sink_messages(),
                               [&](std::string const& m) { return m.starts_with(prefix); });
  };
  EXPECT_TRUE(has("gqe_evidence:scan_lm:r1.read#0:conjuncts=1:columns=4:rows="));
  EXPECT_TRUE(has("gqe_evidence:op_inventory:r1.read#0:"));
  EXPECT_TRUE(has("gqe_evidence:op_inventory_extend:r1.read#0:"));
  EXPECT_TRUE(has("gqe_evidence:scan_lm_step:r1.read#0:0:survivors="));
  EXPECT_TRUE(has("gqe_evidence:scan_fetch:r1.read#0:3:gather:rows="));
  EXPECT_TRUE(has("gqe_evidence:scan_gather_bytes:r1.read#0:slot="));
  EXPECT_TRUE(std::ranges::any_of(sink_messages(), [](std::string const& m) {
    return m.starts_with("gqe_evidence:scan_gather_bytes:") &&
           m.find(":source=host_registered:") != std::string::npos;
  }));
  // The survivor count is read back before any survivor position is built.
  EXPECT_TRUE(std::ranges::any_of(sink_messages(), [](std::string const& m) {
    return m.starts_with("gqe_op:r1.read#0:") && m.ends_with(":other:count_survivors");
  }));
  // Each conjunct evaluation is a single-root inventory with ordinal 0.
  EXPECT_TRUE(has("gqe_evidence:expr_inventory:r1.read#0:1"));
  EXPECT_TRUE(std::ranges::any_of(sink_messages(), [](std::string const& m) {
    return m.starts_with("gqe_op:r1.read#0:") && m.ends_with(":scan_gather");
  }));
  // The first builder call is marked and owns the base inventory; every builder call is marked
  // in order and declares its own block before the next one.
  EXPECT_TRUE(has("gqe_evidence:scan_build:r1.read#0:0:cached=0:columns=4:rows="));
  expect_builder_blocks(sink_messages(), "r1.read#0");
  // The row-ids-to-positions kernel is gone.
  EXPECT_FALSE(std::ranges::any_of(sink_messages(), [](std::string const& m) {
    return m.find("other:scan_positions") != std::string::npos;
  }));
}

// ----- Top-k threshold feedback -----

namespace {

gqe::storage::scan_topk_hint topk_hint(std::size_t position,
                                       cudf::order order,
                                       cudf::null_order nulls,
                                       std::int64_t limit,
                                       expr_ptr filter = nullptr)
{
  gqe::storage::scan_topk_hint hint;
  hint.position        = position;
  hint.order           = order;
  hint.null_precedence = nulls;
  hint.limit           = limit;
  hint.filter          = filter ? std::shared_ptr<gqe::expression const>(filter->clone()) : nullptr;
  return hint;
}

/// The INT64 key column (base column 0) of a read, as rows (key / 10).
std::vector<int> rows_of_keys(cudf::column_view keys)
{
  auto const [values, mask] = cudf::test::to_host<std::int64_t>(keys);
  static_cast<void>(mask);
  std::vector<int> rows;
  for (auto const value : values) {
    rows.push_back(static_cast<int>(value / 10));
  }
  return rows;
}

/// Whether `rows` is ascending and a subset of `allowed`, and holds every row of `required`.
void expect_ordered_superset(std::vector<int> const& rows,
                             std::vector<int> const& allowed,
                             std::vector<int> const& required)
{
  EXPECT_TRUE(std::ranges::is_sorted(rows));
  for (auto const row : rows) {
    EXPECT_TRUE(std::ranges::binary_search(allowed, row)) << "row " << row << " not allowed";
  }
  for (auto const row : required) {
    EXPECT_TRUE(std::ranges::binary_search(rows, row)) << "top row " << row << " missing";
  }
}

}  // namespace

// ORDER BY key DESC LIMIT 5 over a sorted key: the first round reads the partition with the
// largest bound, whose 5th key beats every other partition's bound, so the read returns exactly
// that partition, byte for byte.
TEST_F(ScanLateMaterializationTest, TopkDescendingReadsOnlyTheBestPartition)
{
  make_row_groups();
  std::vector<cudf::size_type> const projection{0, 3, 2};
  auto const actual =
    read(projection,
         nullptr,
         std::nullopt,
         topk_hint(0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 5));
  auto const expected = expected_table(
    rows_where([](int row) { return row >= rows_per_group * num_groups - partition_size; }),
    projection);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// ASC with OFFSET 1 LIMIT 3 (limit 4) under a 1 % filter. CP1 keeps 18 partitions, so the probe
// budget is 1800 / 8 = 225 rows. Round 0 probes 1 partition (100 rows), round 1 one more (200);
// a third would exceed the budget. The 4 survivors of those 2 partitions set the threshold, which
// skips 16 partitions. The read returns exact survivors of the kept partitions, fewer than all,
// and every one of the first 4.
TEST_F(ScanLateMaterializationTest, TopkAscendingUnderAFilterEstablishesTheThreshold)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const actual = read(projection,
                           filter,
                           std::nullopt,
                           topk_hint(0, cudf::order::ASCENDING, cudf::null_order::AFTER, 4, filter));
  auto const survivors = rows_where([](int row) { return v_valid(row) && v_of(row) >= 990; });
  ASSERT_GT(survivors.size(), 4U);
  std::vector<int> const first(survivors.begin(), survivors.begin() + 4);
  auto const rows = rows_of_keys(actual->get_column(0).view());
  expect_ordered_superset(rows, survivors, first);
  EXPECT_LT(rows.size(), survivors.size());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table(rows, projection)->view(), actual->view());
}

// Limit 5 under the same filter: the 225-row budget admits only 2 partitions with 4 survivors, so
// no threshold exists and nothing is skipped. The read returns exactly all survivors, byte for
// byte.
TEST_F(ScanLateMaterializationTest, TopkAscendingUnderAFilterRunsOutOfBudget)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const actual = read(projection,
                           filter,
                           std::nullopt,
                           topk_hint(0, cudf::order::ASCENDING, cudf::null_order::AFTER, 5, filter));
  auto const survivors = rows_where([](int row) { return v_valid(row) && v_of(row) >= 990; });
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table(survivors, projection)->view(), actual->view());
}

// A filter that may throw (a cast) is never filtered in threshold rounds: the hint is ignored.
TEST_F(ScanLateMaterializationTest, TopkIgnoresAThrowingFilter)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990)),
    std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::cast_expression>(col(3), cudf::data_type{cudf::type_id::INT64}),
      lit<std::int64_t>(-1)));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const expected = read(projection, filter);
  auto const actual   = read(projection,
                           filter,
                           std::nullopt,
                           topk_hint(0, cudf::order::ASCENDING, cudf::null_order::AFTER, 5, filter));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// A nullable key with many ties (each v value occurs 3 times) and NULLs ranking last, limit 3:
// the 300 probed rows (budget 375) hold the 3 rows of v = 999, so the threshold 999 skips 27 of 30
// partitions. Every row whose key ties with or beats the 3rd largest survives.
TEST_F(ScanLateMaterializationTest, TopkKeepsTiesAndRanksNullsLast)
{
  make_row_groups();
  std::vector<cudf::size_type> const projection{1, 0};
  auto const actual =
    read(projection,
         nullptr,
         std::nullopt,
         topk_hint(0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 3));
  auto all = rows_where([](int) { return true; });
  std::vector<int> valid = rows_where([](int row) { return v_valid(row); });
  std::ranges::sort(valid, [](int a, int b) { return v_of(a) > v_of(b); });
  auto const boundary = v_of(valid[2]);
  auto const required = rows_where([&](int row) { return v_valid(row) && v_of(row) >= boundary; });
  auto const rows     = rows_of_keys(actual->get_column(1).view());
  expect_ordered_superset(rows, all, required);
  EXPECT_LT(rows.size(), all.size());
}

// The keep-ties path: LIMIT 1 on the same tied key. v = 999 occurs once in each of partitions 3,
// 13 and 23, the three best bounds. Round 0 probes partition 3 alone, so the threshold is 999
// while partitions 13 and 23 are still pending with a bound equal to it. They must be kept (only
// strictly worse bounds are skipped); every other partition (MAX < 999) is skipped. The read
// returns exactly the rows of partitions 3, 13 and 23, byte for byte.
TEST_F(ScanLateMaterializationTest, TopkKeepsPendingPartitionsTiedWithTheThreshold)
{
  make_row_groups();
  std::vector<cudf::size_type> const projection{1, 0};
  auto const actual =
    read(projection,
         nullptr,
         std::nullopt,
         topk_hint(0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 1));
  auto const in_tied_partition = [](int row) {
    auto const partition = row / partition_size;
    return partition == 3 || partition == 13 || partition == 23;
  };
  auto const tied = rows_where([](int row) { return v_valid(row) && v_of(row) == 999; });
  ASSERT_EQ(tied.size(), 3U);
  for (auto const row : tied) {
    ASSERT_TRUE(in_tied_partition(row)) << "row " << row;
  }
  auto const expected = expected_table(rows_where(in_tied_partition), projection);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// NULLs ranking first in partitions that all hold NULL keys: nothing can be skipped, and the read
// is the plain read.
TEST_F(ScanLateMaterializationTest, TopkWithLeadingNullsInEveryPartitionReadsEverything)
{
  make_row_groups();
  std::vector<cudf::size_type> const projection{1, 0};
  auto const expected = read(projection, nullptr);
  auto const actual =
    read(projection,
         nullptr,
         std::nullopt,
         topk_hint(0, cudf::order::DESCENDING, cudf::null_order::AFTER, 5));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// A hint whose filter is not the read's partial filter is ignored: the threshold would be computed
// over rows the Top-K does not see.
TEST_F(ScanLateMaterializationTest, TopkIgnoresAHintWithAnotherFilter)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  auto const other  = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(500));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  auto const expected = read(projection, filter);
  auto const actual   = read(projection,
                           filter,
                           std::nullopt,
                           topk_hint(0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 5, other));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
  // Without any filter in the hint, a read with a partial filter ignores it too.
  auto const unfiltered = read(projection,
                               filter,
                               std::nullopt,
                               topk_hint(0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 5));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), unfiltered->view());
}

// A limit beyond the candidate rows skips nothing: the plain read.
TEST_F(ScanLateMaterializationTest, TopkWithALargeLimitReadsEverything)
{
  make_row_groups();
  std::vector<cudf::size_type> const projection{0, 2};
  auto const expected = read(projection, nullptr);
  auto const actual =
    read(projection,
         nullptr,
         std::nullopt,
         topk_hint(0, cudf::order::ASCENDING, cudf::null_order::AFTER, 1'000'000));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// ----- Plan policy (host only) -----

// At most one conjunct may throw; it is flagged so that it is evaluated first, on every row. Two
// throwing conjuncts decline the plan. LIKE, comparisons, IS NULL and NOT cannot throw.
TEST(ScanLateMaterializationPlanTest, ThrowingConjunctsArePinnedOrDeclined)
{
  std::vector<cudf::size_type> const columns{0, 1, 2, 3};
  auto const cast = [](cudf::size_type c) {
    return std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::cast_expression>(col(c), cudf::data_type{cudf::type_id::INT64}),
      lit<std::int64_t>(0));
  };
  auto const cheap = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  auto const like =
    std::make_shared<gqe::like_expression>(col(2), std::string{"%google%"}, std::string{""});

  gqe::logical_and_expression const safe{cheap, like};
  auto const safe_plan = gqe::storage::detail::make_scan_lm_plan(safe, columns);
  ASSERT_TRUE(safe_plan.has_value());
  EXPECT_TRUE(safe_plan->cannot_throw());

  gqe::logical_and_expression const one{cheap, cast(2)};
  auto const one_plan = gqe::storage::detail::make_scan_lm_plan(one, columns);
  ASSERT_TRUE(one_plan.has_value());
  ASSERT_EQ(one_plan->conjuncts.size(), 2U);
  EXPECT_FALSE(one_plan->conjuncts[0].may_throw);
  EXPECT_TRUE(one_plan->conjuncts[1].may_throw);
  EXPECT_FALSE(one_plan->cannot_throw());

  gqe::logical_and_expression const two{cast(2), cast(3)};
  EXPECT_FALSE(gqe::storage::detail::make_scan_lm_plan(two, columns).has_value());

  auto const arithmetic = std::make_shared<gqe::greater_expression>(
    std::make_shared<gqe::add_expression>(col(0), lit<std::int64_t>(1)), lit<std::int64_t>(0));
  EXPECT_FALSE(gqe::storage::detail::conjunct_cannot_throw(*arithmetic));
  EXPECT_TRUE(gqe::storage::detail::conjunct_cannot_throw(*like));
}

// An all-NULL nullable predicate column: `x >= 0` is NULL on every row, so no row survives. cuDF's
// SUM of an all-NULL mask runs no reduction, so the survivor count is 0 without a reduction or a
// read back; with evidence on (its own ctest entry) the count site is skipped and no 8-byte count
// copy is declared. The read returns an empty table of the projected types.
TEST_F(ScanLateMaterializationTest, EvidenceAllNullPredicateCountsNoSurvivor)
{
  std::deque<gqe::storage::row_group> row_groups;
  for (int group = 0; group < 2; ++group) {
    std::vector<std::int64_t> keys(rows_per_group);
    std::vector<std::int32_t> xs(rows_per_group, 0);
    std::vector<bool> none(rows_per_group, false);
    std::vector<double> ds(rows_per_group);
    for (int i = 0; i < rows_per_group; ++i) {
      keys[i] = key_of(group * rows_per_group + i);
      ds[i]   = d_of(group * rows_per_group + i);
    }
    std::vector<std::unique_ptr<cudf::column>> device;
    device.push_back(
      cudf::test::fixed_width_column_wrapper<std::int64_t>(keys.begin(), keys.end()).release());
    device.push_back(
      cudf::test::fixed_width_column_wrapper<std::int32_t>(xs.begin(), xs.end(), none.begin())
        .release());
    device.push_back(
      cudf::test::fixed_width_column_wrapper<double>(ds.begin(), ds.end()).release());
    ASSERT_EQ(device[1]->null_count(), rows_per_group);
    std::vector<cudf::column_view> views;
    for (auto const& column : device) {
      views.push_back(column->view());
    }
    auto zone_map = std::make_unique<gqe::local_zone_map>(cudf::table_view{views}, partition_size);
    std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
    for (auto& column : device) {
      columns.push_back(std::make_unique<gqe::storage::contiguous_column>(std::move(*column)));
    }
    row_groups.emplace_back(std::move(columns), std::move(zone_map));
  }
  std::vector<gqe::storage::row_group_interface const*> refs;
  for (auto const& row_group : row_groups) {
    refs.push_back(&row_group);
  }
  // No partition pruning: zone maps would prune every all-NULL partition before the read.
  get_query_ctx()->parameters.use_partition_pruning = false;
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(0));
  std::vector<cudf::size_type> const projection{0, 1, 2};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::INT32},
                                           cudf::data_type{cudf::type_id::FLOAT64}};

  bool const evidence = gqe::utility::evidence_enabled();
  if (evidence) {
    sink_messages().clear();
    gqe::utility::detail::set_evidence_sink(&record_message);
  }
  auto const before = gqe::utility::evidence_counter_snapshot();
  std::unique_ptr<cudf::table> actual;
  {
    std::string const label{"r2.read#0"};
    gqe::storage::oneshot_in_memory_read_task task{refs, projection, types, filter->clone()};
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator      = [&] {
      gqe::utility::evidence_task_call const call{label, "initialize", "oneshot_in_memory_read_task"};
      return task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
    }();
    gqe::utility::evidence_task_call const call{label, "next", "oneshot_in_memory_read_task"};
    auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
    ASSERT_TRUE(output.has_value());
    auto view = gqe::qep::to_table_view(*output);
    ASSERT_TRUE(view.has_value());
    actual = std::make_unique<cudf::table>(*view);
  }
  auto const after = gqe::utility::evidence_counter_snapshot();
  if (evidence) { gqe::utility::detail::set_evidence_sink(nullptr); }

  EXPECT_EQ(actual->num_rows(), 0);
  ASSERT_EQ(actual->num_columns(), 3);
  EXPECT_EQ(actual->get_column(0).type().id(), cudf::type_id::INT64);
  EXPECT_EQ(actual->get_column(1).type().id(), cudf::type_id::INT32);
  EXPECT_EQ(actual->get_column(2).type().id(), cudf::type_id::FLOAT64);
  if (!evidence) { return; }
  EXPECT_EQ(after.lost, before.lost);
  auto const any = [](auto const& predicate) {
    return std::ranges::any_of(sink_messages(), predicate);
  };
  EXPECT_TRUE(any([](std::string const& m) {
    return m.starts_with("gqe_evidence:op_outcome:r2.read#0:") &&
           m.find(":other:count_survivors") != std::string::npos;
  }));
  EXPECT_FALSE(any([](std::string const& m) {
    return m.starts_with("gqe_op:r2.read#0:") && m.ends_with(":other:count_survivors");
  }));
  EXPECT_FALSE(any([](std::string const& m) {
    return m.starts_with("gqe_op:r2.read#0:") && m.find(":copy:dir=d2h:bytes=8:part=counts") != std::string::npos;
  }));
  EXPECT_TRUE(any([](std::string const& m) {
    return m.starts_with("gqe_evidence:scan_lm_step:r2.read#0:0:survivors=0:of=2000");
  }));
}

// With GQE_EVIDENCE=1 (its own ctest entry): the top-k read of TopkDescendingReadsOnlyTheBestPartition
// marks its one probe round (1 of 30 units, 100 rows), reports `candidate_rows=3000:limit=5` with
// `budget=375`, and marks both builder calls (the round's key column, then the final read of the
// one kept unit) in order, each before its inventory block.
TEST_F(ScanLateMaterializationTest, EvidenceTopkMarksRoundsAndBuilds)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  make_row_groups();
  std::vector<cudf::size_type> const projection{0, 3, 2};
  sink_messages().clear();
  gqe::utility::detail::set_evidence_sink(&record_message);
  auto const before = gqe::utility::evidence_counter_snapshot();
  std::unique_ptr<cudf::table> actual;
  {
    std::string const label{"r3.read#0"};
    gqe::storage::oneshot_in_memory_read_task task{refs(), projection, types_of(projection), nullptr};
    task.set_scan_topk_hint(topk_hint(0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 5));
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator      = [&] {
      gqe::utility::evidence_task_call const call{label, "initialize", "oneshot_in_memory_read_task"};
      return task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
    }();
    gqe::utility::evidence_task_call const call{label, "next", "oneshot_in_memory_read_task"};
    auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
    ASSERT_TRUE(output.has_value());
    auto view = gqe::qep::to_table_view(*output);
    ASSERT_TRUE(view.has_value());
    actual = std::make_unique<cudf::table>(*view);
  }
  auto const after = gqe::utility::evidence_counter_snapshot();
  gqe::utility::detail::set_evidence_sink(nullptr);
  EXPECT_EQ(after.lost, before.lost);
  auto const expected = expected_table(
    rows_where([](int row) { return row >= rows_per_group * num_groups - partition_size; }),
    projection);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());

  auto const& messages = sink_messages();
  auto const index     = [&](std::string_view prefix) {
    auto const it = std::ranges::find_if(
      messages, [&](std::string const& m) { return m.starts_with(prefix); });
    return it == messages.end() ? std::ptrdiff_t{-1} : std::distance(messages.begin(), it);
  };
  auto const round = index("gqe_evidence:scan_topk_round:r3.read#0:0:units=1:rows=100");
  auto const probe = index("gqe_evidence:scan_build:r3.read#0:0:cached=0:columns=1:rows=100");
  auto const topk  = index(
    "gqe_evidence:scan_topk:r3.read#0:partitions=30:read=1:skipped=29:rounds=1:probe_rows=100:"
    "budget=375:overshoot=0:candidate_rows=3000:limit=5");
  auto const final_read = index("gqe_evidence:scan_build:r3.read#0:1:cached=0:columns=3:rows=100");
  ASSERT_GE(round, 0);
  ASSERT_GE(probe, 0);
  ASSERT_GE(topk, 0);
  ASSERT_GE(final_read, 0);
  EXPECT_LT(round, probe);
  EXPECT_LT(probe, topk);
  EXPECT_LT(topk, final_read);
  EXPECT_EQ(index("gqe_evidence:scan_topk_round:r3.read#0:1:"), -1);
  EXPECT_EQ(index("gqe_evidence:scan_build:r3.read#0:2:"), -1);
  expect_builder_blocks(messages, "r3.read#0");
}

// ----- CP4 x CP3: runtime join filters -----

// A probe read with a published runtime join filter (key in [10000, 19990], row group 1) and the
// static filter `v >= 990` (late materialization). The runtime range only prunes partitions; it is
// never a late-materialization conjunct. After the operators above the read (the filter and the
// join's key range, applied here on the device), the result is byte-identical with each feature
// on and off. With both on, the read returns exactly the static survivors of row group 1. A
// top-k hint is declined on a read with a runtime filter.
TEST_F(ScanLateMaterializationTest, RuntimeJoinFilterComposesWithLateMaterialization)
{
  make_row_groups();
  auto const filter = std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  std::vector<cudf::size_type> const projection{0, 1, 2, 3};
  std::int64_t const low  = 10'000;
  std::int64_t const high = 19'990;
  cudf::test::fixed_width_column_wrapper<std::int64_t> build_keys({low, std::int64_t{15'000}, high});
  auto runtime =
    std::make_shared<gqe::qep::runtime_join_filter>(cudf::data_type{cudf::type_id::INT64}, 0);
  runtime->publish(cudf::column_view{build_keys});

  // The rows the query keeps: the static filter and the join's key range.
  auto const query_rows = rows_where(
    [&](int row) { return v_valid(row) && v_of(row) >= 990 && key_of(row) >= low && key_of(row) <= high; });
  auto const expected = expected_table(query_rows, projection);
  auto const above = [&](cudf::table_view read) {
    auto const& stream = cudf::get_default_stream();
    auto const bool8   = cudf::data_type{cudf::type_id::BOOL8};
    auto const v_ok    = cudf::binary_operation(read.column(1),
                                             cudf::numeric_scalar<std::int32_t>(990),
                                             cudf::binary_operator::GREATER_EQUAL,
                                             bool8);
    auto const low_ok  = cudf::binary_operation(read.column(0),
                                               cudf::numeric_scalar<std::int64_t>(low),
                                               cudf::binary_operator::GREATER_EQUAL,
                                               bool8);
    auto const high_ok = cudf::binary_operation(read.column(0),
                                                cudf::numeric_scalar<std::int64_t>(high),
                                                cudf::binary_operator::LESS_EQUAL,
                                                bool8);
    auto const range =
      cudf::binary_operation(low_ok->view(), high_ok->view(), cudf::binary_operator::NULL_LOGICAL_AND, bool8);
    auto const mask =
      cudf::binary_operation(v_ok->view(), range->view(), cudf::binary_operator::NULL_LOGICAL_AND, bool8);
    static_cast<void>(stream);
    auto kept = cudf::apply_retention_mask(read, mask->view());
    // The plain read keeps the stored null masks; compare without masks that hold no null.
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (auto& column : kept->release()) {
      if (column->nullable() && column->null_count() == 0) {
        column->set_null_mask(rmm::device_buffer{}, 0);
      }
      columns.push_back(std::move(column));
    }
    return std::make_unique<cudf::table>(std::move(columns));
  };

  for (bool const late : {true, false}) {
    for (bool const runtime_on : {true, false}) {
      SCOPED_TRACE(std::string{"late="} + (late ? "on" : "off") + " runtime=" + (runtime_on ? "on" : "off"));
      get_query_ctx()->parameters.use_scan_late_materialization = late;
      auto const read_table = read(projection,
                                   filter,
                                   std::nullopt,
                                   std::nullopt,
                                   runtime_on ? runtime : nullptr,
                                   0);
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), above(read_table->view())->view());
      if (late && runtime_on) {
        // Exactly the static survivors of the partitions the runtime range keeps.
        auto const survivors_in_group = rows_where([](int row) {
          return v_valid(row) && v_of(row) >= 990 && row >= rows_per_group && row < 2 * rows_per_group;
        });
        CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table(survivors_in_group, projection)->view(),
                                      read_table->view());
      }
    }
  }
  get_query_ctx()->parameters.use_scan_late_materialization = true;

  // A top-k hint on a read with a runtime filter is declined: the read is the late-materialized
  // read without the hint.
  auto const without_hint = read(projection, filter, std::nullopt, std::nullopt, runtime, 0);
  auto const with_hint    = read(projection,
                              filter,
                              std::nullopt,
                              topk_hint(0, cudf::order::ASCENDING, cudf::null_order::AFTER, 1, filter),
                              runtime,
                              0);
  CUDF_TEST_EXPECT_TABLES_EQUAL(without_hint->view(), with_hint->view());
}
