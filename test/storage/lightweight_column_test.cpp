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
 * @brief CP6: lightweight columns on the GPU.
 *
 * Three row groups of 1000 rows with 100-row zone-map partitions hold one column per scheme
 * (FOR, CONST, DICT, ALP with and without exceptions, PLAIN, S_FOR, S_DICT) and the types of the
 * suites (BIGINT, INTEGER, DOUBLE, DECIMAL64, BOOLEAN, TIMESTAMP, USMALLINT, VARCHAR), with NULLs.
 * Every read of the lightweight row groups is compared with the same read of contiguous row groups
 * of the same data (`CUDF_TEST_EXPECT_TABLES_EQUAL`: values, offsets and null masks), through the
 * one-shot reader: full reads, pruned reads, late materialization with the fused gather from
 * registered host memory, the device column cache, and the builder over partial partitions. The
 * write path, the catalog policy, COUNT(*) over empty and non-empty tables and the serialization
 * refusal are tested on their own.
 */

#include "../utility.hpp"
#include "../../src/storage/in_memory_common.hpp"

#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/device_cache_identity.hpp>
#include <gqe/storage/device_column_cache.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/lightweight_column.hpp>
#include <gqe/storage/oneshot_in_memory_reader.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/uuid.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using expr_ptr = std::shared_ptr<gqe::expression>;
namespace lwc  = gqe::storage::lwc;

constexpr int rows_per_group = 1000;
constexpr int num_groups     = 3;
constexpr int partition_size = 100;
constexpr int num_columns    = 13;

expr_ptr col(cudf::size_type idx)
{
  return std::make_shared<gqe::column_reference_expression>(idx);
}

template <typename T>
expr_ptr lit(T value)
{
  return std::make_shared<gqe::literal_expression<T>>(value);
}

// Base columns, by the scheme they exercise:
//  0 key   BIGINT, sorted                      FOR
//  1 v     INTEGER, nullable                    FOR
//  2 s     VARCHAR, nullable, unique            S_FOR
//  3 d     DOUBLE, one decimal                  ALP
//  4 c     INTEGER, constant                    CONST
//  5 g     VARCHAR, four values (one empty)     S_DICT
//  6 w     BIGINT, four wide values             DICT
//  7 dec   DECIMAL64(scale -2)                  FOR
//  8 r     DOUBLE, random bits                  PLAIN (incompressible)
//  9 b     BOOLEAN, nullable                    FOR (1 bit)
// 10 ts    TIMESTAMP[us]                        FOR
// 11 x     DOUBLE, two decimals + NaNs/-0/inf    ALP with exceptions (three NaN payloads)
// 12 u     USMALLINT                            FOR
std::int64_t key_of(int row) { return std::int64_t{10} * row; }
std::int32_t v_of(int row) { return static_cast<std::int32_t>((row * 7919) % 1000); }
bool v_valid(int row) { return row % 17 != 0; }
std::string s_of(int row) { return "s" + std::to_string(row); }
bool s_valid(int row) { return row % 4 != 3; }
double d_of(int row) { return 0.5 * row; }
std::array<std::string, 4> const palette{"", "alpha", "beta-gamma", "\xce\xb4-unicode"};
std::string g_of(int row) { return palette[static_cast<std::size_t>((row * 5) % 4)]; }
std::array<std::int64_t, 4> const wide{
  -5, std::int64_t{1} << 60, 42, std::numeric_limits<std::int64_t>::min()};
std::int64_t w_of(int row) { return wide[static_cast<std::size_t>((row * 7) % 4)]; }
std::int64_t dec_of(int row) { return 1'234'500 + (row % 11) * 25; }
double r_of(int row)
{
  std::mt19937_64 rng(static_cast<std::uint64_t>(row) * 0x9E3779B97F4A7C15ULL + 1);
  auto const bits = rng() >> 2;  // finite
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
bool b_of(int row) { return row % 3 == 0; }
bool b_valid(int row) { return row % 13 != 5; }
std::int64_t ts_of(int row) { return std::int64_t{1'700'000'000'000'000} + std::int64_t{1000} * row; }
double bits_to_double(std::uint64_t bits)
{
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
double x_of(int row)
{
  if (row % 250 == 7) { return std::numeric_limits<double>::quiet_NaN(); }
  if (row % 250 == 19) { return bits_to_double(0x7ff8000000000123ULL); }  // NaN payload
  if (row % 250 == 23) { return bits_to_double(0xfff0000000000001ULL); }  // negative sNaN
  if (row % 250 == 11) { return -0.0; }
  if (row % 250 == 13) { return std::numeric_limits<double>::infinity(); }
  if (row % 250 == 17) { return 1.0 / 3.0; }
  return static_cast<double>((row * 37) % 100'000) / 100.0;
}
std::uint16_t u_of(int row) { return static_cast<std::uint16_t>(65'000 + row % 300); }

/// The device columns of rows `[first, first + rows)`.
std::vector<std::unique_ptr<cudf::column>> make_columns(int first, int rows)
{
  std::vector<std::int64_t> keys, ws, decs, tss;
  std::vector<std::int32_t> vs, cs;
  std::vector<bool> v_valids, s_valids, bs, b_valids;
  std::vector<std::string> ss, gs;
  std::vector<double> ds, rs, xs;
  std::vector<std::uint16_t> us;
  for (int i = 0; i < rows; ++i) {
    auto const row = first + i;
    keys.push_back(key_of(row));
    vs.push_back(v_of(row));
    v_valids.push_back(v_valid(row));
    ss.push_back(s_valid(row) ? s_of(row) : std::string{});
    s_valids.push_back(s_valid(row));
    ds.push_back(d_of(row));
    cs.push_back(7);
    gs.push_back(g_of(row));
    ws.push_back(w_of(row));
    decs.push_back(dec_of(row));
    rs.push_back(r_of(row));
    bs.push_back(b_of(row));
    b_valids.push_back(b_valid(row));
    tss.push_back(ts_of(row));
    xs.push_back(x_of(row));
    us.push_back(u_of(row));
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<std::int64_t>(keys.begin(), keys.end()).release());
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<std::int32_t>(vs.begin(), vs.end(), v_valids.begin())
      .release());
  columns.push_back(
    cudf::test::strings_column_wrapper(ss.begin(), ss.end(), s_valids.begin()).release());
  columns.push_back(cudf::test::fixed_width_column_wrapper<double>(ds.begin(), ds.end()).release());
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<std::int32_t>(cs.begin(), cs.end()).release());
  columns.push_back(cudf::test::strings_column_wrapper(gs.begin(), gs.end()).release());
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<std::int64_t>(ws.begin(), ws.end()).release());
  columns.push_back(cudf::test::fixed_point_column_wrapper<std::int64_t>(
                      decs.begin(), decs.end(), numeric::scale_type{-2})
                      .release());
  columns.push_back(cudf::test::fixed_width_column_wrapper<double>(rs.begin(), rs.end()).release());
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<bool>(bs.begin(), bs.end(), b_valids.begin()).release());
  columns.push_back(cudf::test::fixed_width_column_wrapper<cudf::timestamp_us, std::int64_t>(
                      tss.begin(), tss.end())
                      .release());
  columns.push_back(cudf::test::fixed_width_column_wrapper<double>(xs.begin(), xs.end()).release());
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<std::uint16_t>(us.begin(), us.end()).release());
  return columns;
}

std::vector<cudf::data_type> all_types()
{
  return {cudf::data_type{cudf::type_id::INT64},
          cudf::data_type{cudf::type_id::INT32},
          cudf::data_type{cudf::type_id::STRING},
          cudf::data_type{cudf::type_id::FLOAT64},
          cudf::data_type{cudf::type_id::INT32},
          cudf::data_type{cudf::type_id::STRING},
          cudf::data_type{cudf::type_id::INT64},
          cudf::data_type{cudf::type_id::DECIMAL64, -2},
          cudf::data_type{cudf::type_id::FLOAT64},
          cudf::data_type{cudf::type_id::BOOL8},
          cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
          cudf::data_type{cudf::type_id::FLOAT64},
          cudf::data_type{cudf::type_id::UINT16}};
}

std::vector<cudf::size_type> all_positions()
{
  std::vector<cudf::size_type> positions(num_columns);
  for (cudf::size_type i = 0; i < num_columns; ++i) {
    positions[static_cast<std::size_t>(i)] = i;
  }
  return positions;
}

/// How the row groups of a test store their columns.
enum class layout { contiguous, lightweight, mixed };

/// Row groups that release their columns' pinned memory when they go out of scope.
class owned_row_groups : public std::deque<gqe::storage::row_group> {
 public:
  explicit owned_row_groups(rmm::mr::pinned_host_memory_resource& mr) : _mr(&mr) {}
  owned_row_groups(owned_row_groups&& other) noexcept
    : std::deque<gqe::storage::row_group>(std::move(other)), _mr(std::exchange(other._mr, nullptr))
  {
  }
  owned_row_groups(owned_row_groups const&)            = delete;
  owned_row_groups& operator=(owned_row_groups const&) = delete;
  owned_row_groups& operator=(owned_row_groups&&)      = delete;
  ~owned_row_groups()
  {
    if (_mr == nullptr) { return; }
    auto const stream = cudf::get_default_stream();
    stream.sync();
    for (auto& row_group : *this) {
      row_group.deallocate(stream, rmm::device_async_resource_ref{*_mr});
    }
    stream.sync();
  }

 private:
  rmm::mr::pinned_host_memory_resource* _mr;
};

/**
 * @brief A device resource whose allocations of `bytes` bytes throw `std::bad_alloc` from the
 * `fail_at`-th one on (counted from 1), while armed; all others go to the current resource.
 */
class failing_device_resource {
 public:
  failing_device_resource(std::size_t bytes, int fail_at) : _bytes(bytes), _fail_at(fail_at) {}

  void* allocate(cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    if (_state->armed && bytes == _bytes && ++_state->matches >= _fail_at) {
      ++_state->failures;
      throw std::bad_alloc();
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
  friend void get_property(failing_device_resource const&, cuda::mr::device_accessible) noexcept
  {
  }
  [[nodiscard]] bool operator==(failing_device_resource const& other) const noexcept
  {
    return _state == other._state;
  }
  [[nodiscard]] bool operator!=(failing_device_resource const& other) const noexcept
  {
    return !(*this == other);
  }

  void arm(bool armed) noexcept
  {
    _state->armed   = armed;
    _state->matches = 0;
  }
  [[nodiscard]] int failures() const noexcept { return _state->failures; }

 private:
  struct state {
    bool armed   = false;
    int matches  = 0;
    int failures = 0;
  };
  std::shared_ptr<state> _state = std::make_shared<state>();
  rmm::device_async_resource_ref _upstream = cudf::get_current_device_resource_ref();
  std::size_t _bytes;
  int _fail_at;
};

/// The bytes of a fixed-width column's values, null slots included.
std::vector<std::byte> value_bytes(cudf::column_view const& column)
{
  auto const width = static_cast<std::size_t>(cudf::size_of(column.type()));
  std::vector<std::byte> bytes(static_cast<std::size_t>(column.size()) * width);
  if (!bytes.empty()) {
    auto const status = cudaMemcpy(bytes.data(),
                                   column.head<std::byte>() + column.offset() * width,
                                   bytes.size(),
                                   cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) { throw std::runtime_error("value_bytes: cudaMemcpy failed"); }
  }
  return bytes;
}

/// Fixed-width columns are equal bit for bit (NaN payloads, -0.0 and the bytes of null slots,
/// which `CUDF_TEST_EXPECT_TABLES_EQUAL` does not compare).
void expect_same_bytes(cudf::table_view const& expected, cudf::table_view const& actual)
{
  ASSERT_EQ(expected.num_columns(), actual.num_columns());
  ASSERT_EQ(expected.num_rows(), actual.num_rows());
  for (cudf::size_type c = 0; c < expected.num_columns(); ++c) {
    if (!cudf::is_fixed_width(expected.column(c).type())) { continue; }
    EXPECT_TRUE(value_bytes(expected.column(c)) == value_bytes(actual.column(c))) << "column " << c;
  }
}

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

class LightweightColumnTest : public gqe::test::BaseFixture {
 protected:
  gqe::context_reference ctx_ref() { return {get_task_manager_ctx(), get_query_ctx()}; }

  void SetUp() override
  {
    get_query_ctx()->parameters.use_partition_pruning         = true;
    get_query_ctx()->parameters.zone_map_partition_size       = partition_size;
    get_query_ctx()->parameters.use_scan_late_materialization = true;
    get_query_ctx()->parameters.scan_gather_max_cost_ratio    = 0.5;
  }

  /// Three row groups in registered host memory, stored as `how`.
  owned_row_groups make_row_groups(layout how)
  {
    owned_row_groups row_groups{_pinned};
    auto const stream = cudf::get_default_stream();
    for (int group = 0; group < num_groups; ++group) {
      auto device = make_columns(group * rows_per_group, rows_per_group);
      std::vector<cudf::column_view> views;
      for (auto const& column : device) {
        views.push_back(column->view());
      }
      auto zone_map = std::make_unique<gqe::local_zone_map>(cudf::table_view{views}, partition_size);
      bool const lightweight =
        how == layout::lightweight || (how == layout::mixed && group != 1);
      std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
      for (auto& column : device) {
        if (lightweight) {
          columns.push_back(std::make_unique<gqe::storage::lightweight_column>(
            column->view(), partition_size, stream, rmm::device_async_resource_ref{_pinned}));
        } else {
          columns.push_back(std::make_unique<gqe::storage::contiguous_column>(
            std::move(*column), stream, rmm::device_async_resource_ref{_pinned}));
        }
      }
      row_groups.emplace_back(std::move(columns), std::move(zone_map));
    }
    stream.sync();
    return row_groups;
  }

  static std::vector<gqe::storage::row_group_interface const*> refs(
    std::deque<gqe::storage::row_group> const& row_groups)
  {
    std::vector<gqe::storage::row_group_interface const*> out;
    for (auto const& row_group : row_groups) {
      out.push_back(&row_group);
    }
    return out;
  }

  static std::vector<cudf::data_type> types_of(std::vector<cudf::size_type> const& projection)
  {
    auto const types = all_types();
    std::vector<cudf::data_type> out;
    for (auto const base : projection) {
      out.push_back(types[static_cast<std::size_t>(base)]);
    }
    return out;
  }

  /// Read the row groups once (the plain read if `projection` is empty: COUNT(*)).
  gqe::qep::state_container read_state(
    std::deque<gqe::storage::row_group> const& row_groups,
    std::vector<cudf::size_type> const& projection,
    expr_ptr const& filter,
    std::optional<gqe::storage::device_cache_table_identity> identity = std::nullopt)
  {
    gqe::storage::oneshot_in_memory_read_task task{
      refs(row_groups), projection, types_of(projection), filter ? filter->clone() : nullptr};
    task.set_device_cache_identity(std::move(identity));
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator      = task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
    auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
    if (!output) { throw std::logic_error("one-shot task emitted no output"); }
    task.finalize(std::move(iterator), ctx_ref(), stream, mr);
    return std::move(*output);
  }

  std::unique_ptr<cudf::table> read(
    std::deque<gqe::storage::row_group> const& row_groups,
    std::vector<cudf::size_type> const& projection,
    expr_ptr const& filter,
    std::optional<gqe::storage::device_cache_table_identity> identity = std::nullopt)
  {
    auto output = read_state(row_groups, projection, filter, std::move(identity));
    auto view   = gqe::qep::to_table_view(output);
    if (!view) { throw std::logic_error("one-shot task emitted no table"); }
    return std::make_unique<cudf::table>(*view);
  }

  /// The read of the contiguous row groups and of the lightweight (or mixed) ones are equal.
  void expect_same_read(std::vector<cudf::size_type> const& projection,
                        expr_ptr const& filter,
                        layout how = layout::lightweight)
  {
    auto const plain       = make_row_groups(layout::contiguous);
    auto const lightweight = make_row_groups(how);
    auto const expected    = read(plain, projection, filter);
    auto const actual      = read(lightweight, projection, filter);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
    expect_same_bytes(expected->view(), actual->view());
  }

  /// Opt-in evidence: the marks of one read under the task label `label`.
  std::vector<std::string> evidence_read(std::deque<gqe::storage::row_group> const& row_groups,
                                         std::vector<cudf::size_type> const& projection,
                                         expr_ptr const& filter,
                                         std::string const& label)
  {
    sink_messages().clear();
    gqe::utility::detail::set_evidence_sink(&record_message);
    {
      gqe::storage::oneshot_in_memory_read_task task{
        refs(row_groups), projection, types_of(projection), filter ? filter->clone() : nullptr};
      auto const& stream = gqe::query_stream::default_stream();
      auto mr            = cudf::get_current_device_resource_ref();
      auto iterator      = [&] {
        gqe::utility::evidence_task_call const call{
          label, "initialize", "oneshot_in_memory_read_task"};
        return task.initialize(gqe::qep::state_container_view{}, ctx_ref(), stream, mr);
      }();
      gqe::utility::evidence_task_call const call{label, "next", "oneshot_in_memory_read_task"};
      auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), stream, mr);
      EXPECT_TRUE(output.has_value());
    }
    gqe::utility::detail::set_evidence_sink(nullptr);
    return sink_messages();
  }

  /// Whether `messages` hold the `scan_fetch` mark of `path` for `position` with `rows`.
  static bool fetched(std::vector<std::string> const& messages,
                      std::string const& label,
                      int position,
                      std::string const& path,
                      int rows)
  {
    auto const mark = "gqe_evidence:scan_fetch:" + label + ":" + std::to_string(position) + ":" +
                      path + ":rows=" + std::to_string(rows);
    return std::ranges::any_of(messages, [&](std::string const& m) { return m == mark; });
  }

  /// Whether `messages` hold any `scan_fetch` gather mark (of `position`, if not negative).
  static bool gathered(std::vector<std::string> const& messages,
                       std::string const& label,
                       int position = -1)
  {
    auto const prefix = "gqe_evidence:scan_fetch:" + label + ":" +
                        (position < 0 ? std::string{} : std::to_string(position) + ":gather:");
    return std::ranges::any_of(messages, [&](std::string const& m) {
      return m.starts_with(prefix) && m.find(":gather:") != std::string::npos;
    });
  }

  /// Whether the lightweight gather kernels (not a decode and a cuDF gather) fetched `position`.
  static bool lwc_gathered(std::vector<std::string> const& messages,
                           std::string const& label,
                           int position)
  {
    auto const prefix =
      "gqe_evidence:scan_lwc_gather_bytes:" + label + ":pos=" + std::to_string(position) + ":";
    return std::ranges::any_of(messages,
                               [&](std::string const& m) { return m.starts_with(prefix); });
  }

  rmm::mr::pinned_host_memory_resource _pinned;
};

// Every column of every row group is stored lightweight, and the columns cover all seven schemes.
TEST_F(LightweightColumnTest, EverySchemeIsChosen)
{
  auto const row_groups = make_row_groups(layout::lightweight);
  std::array<std::uint64_t, lwc::num_schemes> counts{};
  for (auto const& row_group : row_groups) {
    for (cudf::size_type c = 0; c < num_columns; ++c) {
      auto const& column = row_group.get_column(c);
      ASSERT_EQ(column.layout(), gqe::storage::column_layout::lightweight) << "column " << c;
      auto const& storage =
        dynamic_cast<gqe::storage::lightweight_column_interface const&>(column).storage();
      EXPECT_EQ(storage.num_partitions(), static_cast<std::uint64_t>(rows_per_group / partition_size));
      for (std::size_t s = 0; s < lwc::num_schemes; ++s) {
        counts[s] += storage.scheme_counts()[s];
      }
    }
  }
  for (std::size_t s = 0; s < lwc::num_schemes; ++s) {
    EXPECT_GT(counts[s], 0U) << lwc::scheme_name(static_cast<lwc::scheme>(s));
  }
  // The ALP column with exceptions has some, and the incompressible column stays plain.
  auto const& x = dynamic_cast<gqe::storage::lightweight_column_interface const&>(
                    row_groups.front().get_column(11))
                    .storage();
  std::uint64_t exceptions = 0;
  for (std::uint64_t p = 0; p < x.num_partitions(); ++p) {
    exceptions += x.headers()[p].num_exceptions;
  }
  EXPECT_GT(exceptions, 0U);
  auto const& r = dynamic_cast<gqe::storage::lightweight_column_interface const&>(
                    row_groups.front().get_column(8))
                    .storage();
  EXPECT_EQ(r.scheme_counts()[static_cast<std::size_t>(lwc::scheme::plain)], r.num_partitions());
  // Statistics: the plain bytes as the contiguous layout reports them, the encoded bytes fewer.
  auto const& key = row_groups.front().get_column(0);
  EXPECT_EQ(key.get_uncompressed_size(), rows_per_group * 8);
  EXPECT_LT(key.get_compressed_size(), key.get_uncompressed_size());
}

// A full read of every column: values, offsets and null masks are those of the contiguous read.
TEST_F(LightweightColumnTest, FullReadMatchesContiguous)
{
  expect_same_read(all_positions(), nullptr);
}

// A projection in another order, and a single column of each kind.
TEST_F(LightweightColumnTest, ProjectionsMatchContiguous)
{
  expect_same_read({11, 5, 0, 2, 9}, nullptr);
  expect_same_read({2}, nullptr);
  expect_same_read({4}, nullptr);
}

// Zone maps prune the first row group and partitions of the others; without late
// materialization the builder reads the surviving partitions.
TEST_F(LightweightColumnTest, PrunedReadMatchesContiguous)
{
  get_query_ctx()->parameters.use_scan_late_materialization = false;
  auto const filter = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_equal_expression>(col(0), lit<std::int64_t>(12'340)),
    std::make_shared<gqe::less_expression>(col(0), lit<std::int64_t>(25'550)));
  expect_same_read(all_positions(), filter);
}

// Late materialization: 1 % of the rows survive `v >= 990`; the other columns are gathered from
// registered host memory by the lightweight gather (strings and both null masks included).
TEST_F(LightweightColumnTest, SelectiveGatherMatchesContiguous)
{
  auto const filter =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  expect_same_read(all_positions(), filter);
}

// A selective projection that holds the predicate column `v`, so late materialization is not
// rejected. With `v >= 990` (29 survivors of 1800 candidate rows) the contiguous read gathers `s`,
// `g` (29 x 128 B <= 0.5 x 18.5 KB plain) and `x` (29 x 64 B <= 0.5 x 14.4 KB plain), and reads `b`
// in full; the lightweight one gathers none (`x`: > 0.5 x 3.2 KB encoded; `s` as in the cost-rule
// test; `g` adds the dictionary read against a small encoded upload), so it falls back to the
// plain read of the candidate partitions. With `v >= 995` (15 survivors) the contiguous read
// gathers `s`, `g` and `x`, the lightweight one `s` and `x`; both read `b` (and lightweight `g`)
// in full: mixed gather/full reads whose rows must stay aligned. The evidence test
// `EvidenceFetchPathsPerPosition` asserts these paths.
TEST_F(LightweightColumnTest, SelectiveGatherWithPredicateColumnMatchesContiguous)
{
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  std::vector<cudf::size_type> const projection{1, 2, 5, 9, 11};
  auto const at_990 =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  EXPECT_EQ(read(plain, projection, at_990)->num_rows(), 29);
  auto const fallback = read(lightweight, projection, at_990);
  get_query_ctx()->parameters.use_scan_late_materialization = false;
  auto const plain_read = read(plain, projection, at_990);
  get_query_ctx()->parameters.use_scan_late_materialization = true;
  ASSERT_EQ(fallback->num_rows(), 1800);
  CUDF_TEST_EXPECT_TABLES_EQUAL(plain_read->view(), fallback->view());
  expect_same_bytes(plain_read->view(), fallback->view());

  auto const at_995 =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(995));
  auto const expected = read(plain, projection, at_995);
  auto const actual   = read(lightweight, projection, at_995);
  ASSERT_EQ(actual->num_rows(), 15);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
  expect_same_bytes(expected->view(), actual->view());
  // The survivors are the rows with `v >= 995`, in row order.
  auto const v = value_bytes(actual->get_column(0).view());
  for (cudf::size_type i = 0; i < actual->num_rows(); ++i) {
    std::int32_t value;
    std::memcpy(&value, v.data() + i * 4, 4);
    EXPECT_GE(value, 995) << "row " << i;
  }
}

// The gather over the exceptional ALP rows of `x` (NaNs with three payloads, -0.0, inf, 1/3),
// which the `v` filters select none of. The cost ratio lets every column gather.
TEST_F(LightweightColumnTest, GatherOfAlpExceptionsMatchesContiguousBitForBit)
{
  get_query_ctx()->parameters.scan_gather_max_cost_ratio = 1e6;
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  std::vector<cudf::size_type> const projection{0, 11, 1, 3};
  // Rows 7..23 of one 250-row period (offsets 7, 11, 13, 17, 19 and 23 are exceptions), in the
  // first and in the last row group.
  for (int first : {7, 2757}) {
    auto const filter = std::make_shared<gqe::logical_and_expression>(
      std::make_shared<gqe::greater_equal_expression>(col(0), lit(key_of(first))),
      std::make_shared<gqe::less_equal_expression>(col(0), lit(key_of(first + 16))));
    auto const expected = read(plain, projection, filter);
    auto const actual   = read(lightweight, projection, filter);
    ASSERT_EQ(actual->num_rows(), 17);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
    expect_same_bytes(expected->view(), actual->view());
    // And against the data itself: the NaN payloads and -0.0 survive the gather bit for bit.
    auto const bytes = value_bytes(actual->get_column(1).view());
    auto const keys  = value_bytes(actual->get_column(0).view());
    for (cudf::size_type i = 0; i < actual->num_rows(); ++i) {
      std::int64_t key;
      std::memcpy(&key, keys.data() + i * 8, 8);
      auto const want = x_of(static_cast<int>(key / 10));
      EXPECT_EQ(std::memcmp(bytes.data() + i * 8, &want, 8), 0) << "row " << key / 10;
    }
  }
}

// A cascade on a constant and a dictionary column, and a filter no row meets.
TEST_F(LightweightColumnTest, CascadeAndEmptySurvivorsMatchContiguous)
{
  auto const cascade = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::equal_expression>(col(6), lit<std::int64_t>(42)),
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(900)));
  expect_same_read(all_positions(), cascade);
  // Zone maps prune `c == 8` entirely; `d == 0.25` and `x == 0.123` keep candidate partitions
  // (0.25 lies inside partition 0's range of `d`; `x` holds NaNs and infinities), and no row of
  // them survives.
  auto const pruned = std::make_shared<gqe::equal_expression>(col(4), lit<std::int32_t>(8));
  expect_same_read(all_positions(), pruned);
  expect_same_read(all_positions(), std::make_shared<gqe::equal_expression>(col(3), lit(0.25)));
  expect_same_read(all_positions(), std::make_shared<gqe::equal_expression>(col(11), lit(0.123)));
}

// One column may mix contiguous and lightweight row groups (a table written under both settings).
// With a filter, late materialization gathers no column of a mixed table (a column gathers only
// if all its row groups are contiguous or all lightweight), so the read is the plain read of the
// candidate partitions, as with `use_scan_late_materialization` off; the filter is applied above.
TEST_F(LightweightColumnTest, MixedLayoutsMatchContiguous)
{
  expect_same_read(all_positions(), nullptr, layout::mixed);
  auto const filter =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  auto const plain = make_row_groups(layout::contiguous);
  auto const mixed = make_row_groups(layout::mixed);
  get_query_ctx()->parameters.use_scan_late_materialization = false;
  auto const expected = read(plain, all_positions(), filter);
  get_query_ctx()->parameters.use_scan_late_materialization = true;
  auto const actual = read(mixed, all_positions(), filter);
  EXPECT_EQ(actual->num_rows(), 1800);  // the 18 candidate partitions
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
  expect_same_bytes(expected->view(), actual->view());
}

// CP6 cost rule: the gather is compared with the encoded upload. With `v >= 990` (29 survivors of
// 1800 candidate rows) the contiguous string column `s` is gathered (29 x 192 B <= 0.5 x 13.7 KB
// plain), the lightweight one is not (> 0.5 x 8.7 KB encoded), and neither is the dictionary
// column `g`; so the lightweight read falls back to the plain read. With `v >= 995` (15 survivors)
// both gather `s` and return the same survivors.
TEST_F(LightweightColumnTest, GatherDecisionUsesTheEncodedUpload)
{
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  std::vector<cudf::size_type> const projection{1, 2, 5};
  auto const at_990 =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(990));
  auto const gathered = read(plain, projection, at_990);
  EXPECT_EQ(gathered->num_rows(), 29);
  auto const fallback = read(lightweight, projection, at_990);
  get_query_ctx()->parameters.use_scan_late_materialization = false;
  auto const plain_read = read(plain, projection, at_990);
  get_query_ctx()->parameters.use_scan_late_materialization = true;
  EXPECT_EQ(fallback->num_rows(), 1800);
  CUDF_TEST_EXPECT_TABLES_EQUAL(plain_read->view(), fallback->view());

  auto const at_995 =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(995));
  auto const expected = read(plain, projection, at_995);
  auto const actual   = read(lightweight, projection, at_995);
  EXPECT_EQ(actual->num_rows(), 15);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
}

// The builder over partitions that start and end inside storage partitions.
TEST_F(LightweightColumnTest, PartialPartitionsMatchContiguous)
{
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  auto const build = [&](std::deque<gqe::storage::row_group> const& row_groups) {
    auto results = std::make_unique<gqe::storage::pruning_results_t>();
    for (std::size_t g = 0; g < row_groups.size(); ++g) {
      std::vector<gqe::zone_map::partition> partitions;
      for (auto [start, end] : std::vector<std::pair<int, int>>{{37, 163}, {500, 501}, {990, 1000}}) {
        gqe::zone_map::partition partition;
        partition.start = start;
        partition.end   = end;
        partition.null_counts.assign(num_columns, 0);
        for (int i = start; i < end; ++i) {
          auto const row = static_cast<int>(g) * rows_per_group + i;
          partition.null_counts[1] += v_valid(row) ? 0 : 1;
          partition.null_counts[2] += s_valid(row) ? 0 : 1;
          partition.null_counts[9] += b_valid(row) ? 0 : 1;
        }
        partitions.push_back(std::move(partition));
      }
      results->emplace_back(&row_groups[g],
                            gqe::storage::pruning_result_t(partitions, partition_size));
    }
    gqe::storage::output_table_builder builder{
      ctx_ref(), all_positions(), all_types(), std::move(results)};
    return builder.build(cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  };
  auto const expected = build(plain);
  auto const actual   = build(lightweight);
  ASSERT_EQ(expected->num_rows(), num_groups * (126 + 1 + 10));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
  expect_same_bytes(expected->view(), actual->view());
}

// The device column cache fills and hits lightweight columns.
TEST_F(LightweightColumnTest, DeviceCacheFillAndHitMatchContiguous)
{
  auto params                          = gqe::make_optimization_parameters(false);
  params.compression_format            = gqe::compression_format::none;
  params.use_partition_pruning         = false;
  params.zone_map_partition_size       = partition_size;
  params.use_scan_late_materialization = true;
  params.use_device_column_cache       = true;
  params.initial_task_manager_memory   = std::size_t{256} * 1024 * 1024;
  params.max_task_manager_memory       = std::size_t{4} * 1024 * 1024 * 1024;
  initialize_contexts(params);
  auto* cache = get_task_manager_ctx()->device_column_cache();
  ASSERT_NE(cache, nullptr);
  auto const plain = make_row_groups(layout::contiguous);
  auto lightweight = make_row_groups(layout::lightweight);
  for (std::size_t group = 0; group < lightweight.size(); ++group) {
    lightweight[group].set_device_cache_id(200 + group);
  }
  auto const projection = all_positions();
  auto const expected   = read(plain, projection, nullptr);

  cache->begin_execution(gqe::utility::uuid::generate(), params);
  gqe::storage::device_cache_table_identity const repeated{
    gqe::utility::uuid::generate(), 1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}};
  auto const fills_before = cache->statistics().fills;
  auto const filled       = read(lightweight, projection, nullptr, repeated);
  EXPECT_GT(cache->statistics().fills, fills_before);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), filled->view());
  auto const hits_before = cache->statistics().hits;
  auto const hit         = read(lightweight, projection, nullptr, repeated);
  EXPECT_GT(cache->statistics().hits, hits_before);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), hit->view());
  expect_same_bytes(expected->view(), filled->view());
  expect_same_bytes(expected->view(), hit->view());
}

// COUNT(*) over several lightweight row groups with several partitions each is exact, and so is a
// read of a table whose only row group is empty.
TEST_F(LightweightColumnTest, CountStarOverEmptyAndNonEmptyTables)
{
  auto const row_groups = make_row_groups(layout::lightweight);
  EXPECT_EQ(gqe::qep::get_row_count(read_state(row_groups, {}, nullptr)),
            num_groups * rows_per_group);

  gqe::storage::in_memory_table table{
    gqe::memory_kind::pinned{}, {"a", "s"}, {cudf::data_type{cudf::type_id::INT32},
                                             cudf::data_type{cudf::type_id::STRING}},
    get_task_manager_ctx()};
  table.set_lightweight_encoding(true);
  cudf::test::fixed_width_column_wrapper<std::int32_t> a{};
  cudf::test::strings_column_wrapper s{};
  auto input    = make_table_from_columns(a.release(), s.release());
  auto appender = table.get_row_group_appender();
  auto const stream = cuda::stream_ref{cudf::get_default_stream().get()};
  std::ignore       = gqe::storage::detail::write_row_group(
    appender,
    input->view(),
    get_task_manager_ctx()->get_table_memory_resource(gqe::memory_kind::pinned{}),
    gqe::memory_kind::pinned{},
    {0, 1},
    {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::STRING}},
    gqe::storage::detail::make_compression_configuration(*get_query_ctx()),
    partition_size,
    true,
    stream);
  ASSERT_EQ(table.num_row_groups(), 1U);
  EXPECT_EQ(table.row_group_at(0)->get_column(0).layout(),
            gqe::storage::column_layout::lightweight);
  std::vector<gqe::storage::row_group_interface const*> refs{table.row_group_at(0)};
  gqe::storage::oneshot_in_memory_read_task count{refs, {}, {}};
  auto const& query_stream = gqe::query_stream::default_stream();
  auto mr                  = cudf::get_current_device_resource_ref();
  auto iterator = count.initialize(gqe::qep::state_container_view{}, ctx_ref(), query_stream, mr);
  auto output   = count.next(gqe::qep::state_container_view{iterator}, ctx_ref(), query_stream, mr);
  ASSERT_TRUE(output.has_value());
  EXPECT_EQ(gqe::qep::get_row_count(*output), 0);
  count.finalize(std::move(iterator), ctx_ref(), query_stream, mr);

  gqe::storage::oneshot_in_memory_read_task full{
    refs, {0, 1}, {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::STRING}}};
  auto full_iterator = full.initialize(gqe::qep::state_container_view{}, ctx_ref(), query_stream, mr);
  auto full_output =
    full.next(gqe::qep::state_container_view{full_iterator}, ctx_ref(), query_stream, mr);
  ASSERT_TRUE(full_output.has_value());
  auto const view = gqe::qep::to_table_view(*full_output);
  ASSERT_TRUE(view.has_value());
  EXPECT_EQ(view->num_rows(), 0);
  EXPECT_EQ(view->column(1).type().id(), cudf::type_id::STRING);
  full.finalize(std::move(full_iterator), ctx_ref(), query_stream, mr);
}

// The write path: lightweight only with the table's policy and the parameter, and never for types
// it does not support; every written row group reads back as written.
TEST_F(LightweightColumnTest, WriteRowGroupHonorsPolicyAndType)
{
  std::vector<std::string> const names{"a", "s", "big"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::STRING},
                                           cudf::data_type{cudf::type_id::DECIMAL128, -3}};
  auto const stream = cuda::stream_ref{cudf::get_default_stream().get()};
  auto const write  = [&](bool table_policy, bool parameter) {
    gqe::storage::in_memory_table table{
      gqe::memory_kind::pinned{}, names, types, get_task_manager_ctx()};
    table.set_lightweight_encoding(table_policy);
    std::vector<std::int64_t> as;
    std::vector<std::string> ss;
    std::vector<bool> valid;
    std::vector<__int128_t> bigs;
    for (int i = 0; i < 250; ++i) {
      as.push_back(i % 9);
      ss.push_back(i % 5 == 0 ? std::string{} : "v" + std::to_string(i % 3));
      valid.push_back(i % 5 != 0);
      bigs.push_back(static_cast<__int128_t>(i) * 1'000'000'007);
    }
    cudf::test::fixed_width_column_wrapper<std::int64_t> a(as.begin(), as.end());
    cudf::test::strings_column_wrapper s(ss.begin(), ss.end(), valid.begin());
    cudf::test::fixed_point_column_wrapper<__int128_t> big(
      bigs.begin(), bigs.end(), numeric::scale_type{-3});
    auto input    = make_table_from_columns(a.release(), s.release(), big.release());
    auto appender = table.get_row_group_appender();
    std::ignore   = gqe::storage::detail::write_row_group(
      appender,
      input->view(),
      get_task_manager_ctx()->get_table_memory_resource(gqe::memory_kind::pinned{}),
      gqe::memory_kind::pinned{},
      {0, 1, 2},
      types,
      gqe::storage::detail::make_compression_configuration(*get_query_ctx()),
      partition_size,
      parameter,
      stream);
    auto const* row_group = table.row_group_at(0);
    std::vector<gqe::storage::column_layout> layouts;
    for (cudf::size_type c = 0; c < 3; ++c) {
      layouts.push_back(row_group->get_column(c).layout());
    }
    std::vector<gqe::storage::row_group_interface const*> refs{row_group};
    gqe::storage::oneshot_in_memory_read_task task{refs, {0, 1, 2}, types};
    auto const& query_stream = gqe::query_stream::default_stream();
    auto mr                  = cudf::get_current_device_resource_ref();
    auto iterator = task.initialize(gqe::qep::state_container_view{}, ctx_ref(), query_stream, mr);
    auto output = task.next(gqe::qep::state_container_view{iterator}, ctx_ref(), query_stream, mr);
    EXPECT_TRUE(output.has_value());
    auto const view = gqe::qep::to_table_view(*output);
    EXPECT_TRUE(view.has_value());
    CUDF_TEST_EXPECT_TABLES_EQUAL(input->view(), *view);
    task.finalize(std::move(iterator), ctx_ref(), query_stream, mr);
    return layouts;
  };
  using gqe::storage::column_layout;
  auto const on = write(true, true);
  EXPECT_EQ(on[0], column_layout::lightweight);
  EXPECT_EQ(on[1], column_layout::lightweight);
  EXPECT_EQ(on[2], column_layout::contiguous);  // DECIMAL128 is not supported
  for (auto const& layouts : {write(false, true), write(true, false)}) {
    for (auto const layout : layouts) {
      EXPECT_EQ(layout, column_layout::contiguous);
    }
  }
}

// The catalog admits client tables in host memory, not internal, system or device tables.
TEST_F(LightweightColumnTest, CatalogPolicy)
{
  gqe::catalog catalog{get_task_manager_ctx()};
  std::vector<gqe::column_traits> const columns{{"a", cudf::data_type{cudf::type_id::INT32}}};
  catalog.register_table("t", columns, gqe::storage_kind::pinned_memory{},
                         gqe::partitioning_schema_kind::none{});
  catalog.register_table("_gqe_scratch", columns, gqe::storage_kind::pinned_memory{},
                         gqe::partitioning_schema_kind::none{});
  catalog.register_table("__gqe_recursive_1", columns, gqe::storage_kind::system_memory{},
                         gqe::partitioning_schema_kind::none{});
  catalog.register_table("on_device", columns,
                         gqe::storage_kind::device_memory{rmm::get_current_cuda_device()},
                         gqe::partitioning_schema_kind::none{});
  catalog.register_system_table("stats", columns, gqe::storage_kind::pinned_memory{},
                                gqe::partitioning_schema_kind::none{});
  auto const policy = [&](std::string const& name) {
    auto table = std::dynamic_pointer_cast<gqe::storage::in_memory_table_interface>(
      catalog.table_storage(name));
    EXPECT_NE(table, nullptr) << name;
    return table != nullptr && table->lightweight_encoding();
  };
  EXPECT_TRUE(policy("t"));
  EXPECT_FALSE(policy("_gqe_scratch"));
  EXPECT_FALSE(policy("__gqe_recursive_1"));
  EXPECT_FALSE(policy("on_device"));
  EXPECT_FALSE(policy("stats"));
}

// Serializing a table with lightweight columns fails closed with a clear error and writes nothing.
TEST_F(LightweightColumnTest, SerializationIsRefused)
{
  gqe::storage::in_memory_table table{gqe::memory_kind::pinned{},
                                      {"a"},
                                      {cudf::data_type{cudf::type_id::INT32}},
                                      get_task_manager_ctx()};
  table.set_lightweight_encoding(true);
  std::vector<std::int32_t> values(300, 5);
  cudf::test::fixed_width_column_wrapper<std::int32_t> a(values.begin(), values.end());
  auto input    = make_table_from_columns(a.release());
  auto appender = table.get_row_group_appender();
  auto const stream = cuda::stream_ref{cudf::get_default_stream().get()};
  std::ignore       = gqe::storage::detail::write_row_group(
    appender,
    input->view(),
    get_task_manager_ctx()->get_table_memory_resource(gqe::memory_kind::pinned{}),
    gqe::memory_kind::pinned{},
    {0},
    {cudf::data_type{cudf::type_id::INT32}},
    gqe::storage::detail::make_compression_configuration(*get_query_ctx()),
    partition_size,
    true,
    stream);
  ASSERT_EQ(table.row_group_at(0)->get_column(0).layout(),
            gqe::storage::column_layout::lightweight);
  auto const root =
    std::filesystem::temp_directory_path() / ("gqe_lwc_" + gqe::utility::uuid::generate().to_string());
  try {
    table.serialize_table_to_disk(root.string(), "t", get_query_ctx()->parameters, stream);
    FAIL() << "serialization of a lightweight table must throw";
  } catch (std::runtime_error const& error) {
    std::string_view const what{error.what()};
    EXPECT_NE(what.find("lightweight"), std::string_view::npos) << what;
    // The recovery names the supported configuration, with a value the bool parser accepts.
    EXPECT_NE(what.find("compression_format"), std::string_view::npos) << what;
    EXPECT_NE(what.find("GQE_USE_LIGHTWEIGHT_COMPRESSION=false"), std::string_view::npos) << what;
    EXPECT_EQ(what.find("GQE_USE_LIGHTWEIGHT_COMPRESSION=0"), std::string_view::npos) << what;
  }
  std::error_code ec;
  EXPECT_FALSE(std::filesystem::exists(root / "rg-0", ec));
  std::filesystem::remove_all(root, ec);
}

// Strings whose characters pass cuDF's large-strings threshold get 64-bit offsets, as the
// contiguous read does (run with a small LIBCUDF_LARGE_STRINGS_THRESHOLD).
TEST_F(LightweightColumnTest, LargeOffsetsMatchContiguous)
{
  auto const projection = std::vector<cudf::size_type>{2, 5};
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  auto const expected    = read(plain, projection, nullptr);
  auto const actual      = read(lightweight, projection, nullptr);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
  EXPECT_EQ(cudf::strings_column_view(actual->get_column(0).view()).offsets().type(),
            cudf::strings_column_view(expected->get_column(0).view()).offsets().type());
  auto const filter =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(995));
  get_query_ctx()->parameters.use_scan_late_materialization = true;
  auto const gathered_expected = read(plain, {1, 2, 5}, filter);
  auto const gathered_actual   = read(lightweight, {1, 2, 5}, filter);
  EXPECT_EQ(gathered_actual->num_rows(), 15);
  CUDF_TEST_EXPECT_TABLES_EQUAL(gathered_expected->view(), gathered_actual->view());
}

// Opt-in evidence: the decode and gather marks and sites, without lost evidence.
TEST_F(LightweightColumnTest, EvidenceMarksDecodeAndGather)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  auto const row_groups = make_row_groups(layout::lightweight);
  // 15 survivors: the strings column `s` (position 2) is gathered (see the cost-rule test).
  auto const filter =
    std::make_shared<gqe::greater_equal_expression>(col(1), lit<std::int32_t>(995));
  auto const projection = all_positions();
  sink_messages().clear();
  gqe::utility::detail::set_evidence_sink(&record_message);
  auto const before = gqe::utility::evidence_counter_snapshot();
  for (auto const& [label, with_filter] :
       std::vector<std::pair<std::string, bool>>{{"r1.read#0", true}, {"r2.read#0", false}}) {
    gqe::storage::oneshot_in_memory_read_task task{
      refs(row_groups), projection, types_of(projection), with_filter ? filter->clone() : nullptr};
    auto const& stream = gqe::query_stream::default_stream();
    auto mr            = cudf::get_current_device_resource_ref();
    auto iterator      = [&] {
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
  auto const has = [](std::string_view prefix, std::string_view part = {}) {
    return std::ranges::any_of(sink_messages(), [&](std::string const& m) {
      return m.starts_with(prefix) && m.find(part) != std::string::npos;
    });
  };
  EXPECT_TRUE(has("gqe_evidence:lwc_decode:r2.read#0:0:rows=3000:parts=30:", ":schemes=for=30"));
  EXPECT_TRUE(has("gqe_evidence:lwc_decode:r2.read#0:4:rows=3000:", ":schemes=const=30"));
  EXPECT_TRUE(has("gqe_evidence:lwc_decode:r2.read#0:8:rows=3000:", ":schemes=plain=30"));
  EXPECT_TRUE(has("gqe_evidence:lwc_decode:r2.read#0:5:", "s_dict="));
  EXPECT_TRUE(has("gqe_op:r2.read#0:", ":decompress"));
  EXPECT_TRUE(has("gqe_evidence:op_part:r2.read#0:", ":encoded:bytes="));
  // The strings column `s` and the plain DOUBLE column `r` (15 x 64 B <= 0.5 x 9.6 KB) gather.
  for (int position : {2, 8}) {
    auto const pos = std::to_string(position);
    EXPECT_TRUE(has("gqe_evidence:scan_lwc_gather_bytes:r1.read#0:pos=" + pos + ":",
                    ":source=host_registered:"))
      << pos;
    EXPECT_TRUE(has("gqe_evidence:scan_fetch:r1.read#0:" + pos + ":gather:rows=15")) << pos;
  }
  EXPECT_TRUE(has("gqe_op:r1.read#0:", ":other:lwc_gather"));
}

// Opt-in evidence: the fetch path of each position, for both layouts and both cost decisions of
// `SelectiveGatherWithPredicateColumnMatchesContiguous`, and of the exceptional ALP gather.
TEST_F(LightweightColumnTest, EvidenceFetchPathsPerPosition)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  std::vector<cudf::size_type> const projection{1, 2, 5, 9, 11};  // v s g b x
  constexpr int s = 1, g = 2, b = 3, x = 4;
  auto const at = [](std::int32_t threshold) {
    return std::make_shared<gqe::greater_equal_expression>(col(1), lit(threshold));
  };

  auto const c990 = evidence_read(plain, projection, at(990), "r3.read#0");
  for (int position : {s, g, x}) {
    EXPECT_TRUE(fetched(c990, "r3.read#0", position, "gather", 29)) << position;
  }
  EXPECT_FALSE(gathered(c990, "r3.read#0", b));
  auto const l990 = evidence_read(lightweight, projection, at(990), "r4.read#0");
  EXPECT_FALSE(gathered(l990, "r4.read#0"));  // the plain read of the candidate partitions

  auto const c995 = evidence_read(plain, projection, at(995), "r5.read#0");
  for (int position : {s, g, x}) {
    EXPECT_TRUE(fetched(c995, "r5.read#0", position, "gather", 15)) << position;
  }
  EXPECT_FALSE(gathered(c995, "r5.read#0", b));
  auto const l995 = evidence_read(lightweight, projection, at(995), "r6.read#0");
  for (int position : {s, x}) {
    EXPECT_TRUE(fetched(l995, "r6.read#0", position, "gather", 15)) << position;
    EXPECT_TRUE(lwc_gathered(l995, "r6.read#0", position)) << position;
  }
  EXPECT_FALSE(gathered(l995, "r6.read#0", g));  // S_DICT: the dictionary read does not pay
  EXPECT_FALSE(gathered(l995, "r6.read#0", b));

  // The exceptional ALP rows of `x` (position 1) and the ALP column `d` (position 3) are gathered
  // by the lightweight kernels, not decoded in full and gathered by cuDF.
  get_query_ctx()->parameters.scan_gather_max_cost_ratio = 1e6;
  auto const exceptions = std::make_shared<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_equal_expression>(col(0), lit(key_of(7))),
    std::make_shared<gqe::less_equal_expression>(col(0), lit(key_of(23))));
  auto const alp = evidence_read(lightweight, {0, 11, 1, 3}, exceptions, "r7.read#0");
  for (int position : {1, 3}) {
    EXPECT_TRUE(fetched(alp, "r7.read#0", position, "gather", 17)) << position;
    EXPECT_TRUE(lwc_gathered(alp, "r7.read#0", position)) << position;
  }
}

// Review r2: an allocation that fails while the null masks are built, after the string decode was
// launched on the shared stream (`use_overlap_mtx`), and after an earlier output column took
// ownership of its buffers, unwinds without releasing buffers that pending kernels use; later
// reads are unaffected. The failing size is that of the 3000-row null masks.
TEST_F(LightweightColumnTest, MaskAllocationFailureAfterDecodeUnwindsSafely)
{
  ASSERT_TRUE(get_query_ctx()->parameters.use_overlap_mtx);
  auto const plain       = make_row_groups(layout::contiguous);
  auto const lightweight = make_row_groups(layout::lightweight);
  auto const mask_bytes =
    cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(num_groups * rows_per_group));
  std::vector<cudf::size_type> const projection{2, 1};  // s (S_FOR, nullable), v (nullable)
  auto const build = [&](std::deque<gqe::storage::row_group> const& row_groups,
                         rmm::device_async_resource_ref mr) {
    auto results = std::make_unique<gqe::storage::pruning_results_t>();
    for (std::size_t group = 0; group < row_groups.size(); ++group) {
      gqe::zone_map::partition partition;  // the whole row group
      partition.start = 0;
      partition.end   = rows_per_group;
      partition.null_counts.assign(num_columns, 0);
      for (int i = 0; i < rows_per_group; ++i) {
        auto const row = static_cast<int>(group) * rows_per_group + i;
        partition.null_counts[1] += v_valid(row) ? 0 : 1;
        partition.null_counts[2] += s_valid(row) ? 0 : 1;
      }
      results->emplace_back(&row_groups[group],
                            gqe::storage::pruning_result_t({partition}, partition_size));
    }
    gqe::storage::output_table_builder builder{
      ctx_ref(), projection, types_of(projection), std::move(results)};
    return builder.build(cudf::get_default_stream(), mr);
  };
  auto const expected = build(plain, cudf::get_current_device_resource_ref());
  for (int fail_at : {1, 2}) {  // the mask of `s`, then the mask of `v` after `s` is built
    failing_device_resource failing{mask_bytes, fail_at};
    failing.arm(true);
    EXPECT_THROW(std::ignore = build(lightweight, rmm::device_async_resource_ref{failing}),
                 std::bad_alloc)
      << fail_at;
    EXPECT_EQ(failing.failures(), 1) << fail_at;
    failing.arm(false);
    auto const actual = build(lightweight, rmm::device_async_resource_ref{failing});
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), actual->view());
  }
  cudf::get_default_stream().sync();
}
