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

// CP3 runtime join filters: an eligible join's completed build passes its key range to the
// probe-side oneshot in-memory read, which skips the zone-map partitions outside it. The result is
// identical with and without the filter; ineligible joins and shared reads get no filter.

#include "../utility.hpp"

#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/physical/filter.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/sort.hpp>
#include <gqe/qep/operator/equality_semi_anti_join.hpp>
#include <gqe/qep/operator/hash_join.hpp>
#include <gqe/qep/operator/unique_key_inner_join.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/runtime_join_filter.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/oneshot_in_memory_reader.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <rmm/cuda_device.hpp>

#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace physical = gqe::physical;
namespace qep      = gqe::qep;
namespace storage  = gqe::storage;

using int64_wrapper = cudf::test::fixed_width_column_wrapper<int64_t>;

constexpr cudf::size_type partition_rows = 5;

class map_provider final : public storage::table_provider {
 public:
  void add(std::string name, std::shared_ptr<storage::table> table)
  {
    _tables.emplace(std::move(name), std::move(table));
  }

  [[nodiscard]] std::shared_ptr<storage::table> get_table(
    std::string_view table_name) const override
  {
    auto const it = _tables.find(std::string{table_name});
    if (it == _tables.end()) { throw std::logic_error("unknown table"); }
    return it->second;
  }

 private:
  std::map<std::string, std::shared_ptr<storage::table>> _tables;
};

/// A key column of `type` from the logical keys: INT64 as is, STRING as `D_<2450800 + key>`.
std::unique_ptr<cudf::column> key_column(cudf::data_type type, std::vector<int64_t> const& keys)
{
  if (type.id() == cudf::type_id::STRING) {
    std::vector<std::string> strings;
    for (auto key : keys) {
      strings.push_back(std::format("D_{}", 2450800 + key));
    }
    return cudf::test::strings_column_wrapper(strings.begin(), strings.end()).release();
  }
  return int64_wrapper(keys.begin(), keys.end()).release();
}

/// An in-memory table `{key, value}` with one row group per `rows_per_group` rows, each with a
/// zone map of `partition_rows` rows.
std::shared_ptr<storage::in_memory_table> make_table(gqe::task_manager_context* ctx,
                                                     cudf::data_type key_type,
                                                     std::vector<int64_t> const& keys,
                                                     std::vector<int64_t> const& values,
                                                     std::size_t rows_per_group)
{
  auto table = std::make_shared<storage::in_memory_table>(
    gqe::memory_kind::device{rmm::get_current_cuda_device()},
    std::vector<std::string>{"key", "value"},
    std::vector<cudf::data_type>{key_type, cudf::data_type{cudf::type_id::INT64}},
    ctx);
  auto appender = table->get_row_group_appender();
  for (std::size_t start = 0; start < keys.size(); start += rows_per_group) {
    auto const end = std::min(keys.size(), start + rows_per_group);
    std::vector<int64_t> const group_keys(keys.begin() + start, keys.begin() + end);
    std::vector<int64_t> const group_values(values.begin() + start, values.begin() + end);
    auto key      = key_column(key_type, group_keys);
    auto value    = int64_wrapper(group_values.begin(), group_values.end()).release();
    auto zone_map = std::make_unique<gqe::local_zone_map>(
      cudf::table_view{{key->view(), value->view()}}, partition_rows);
    std::vector<std::unique_ptr<storage::column_base>> columns;
    columns.push_back(std::make_unique<storage::contiguous_column>(std::move(*key)));
    columns.push_back(std::make_unique<storage::contiguous_column>(std::move(*value)));
    appender(storage::row_group{std::move(columns), std::move(zone_map)});
  }
  return table;
}

std::shared_ptr<physical::read_relation> make_read(std::string table, cudf::data_type key_type)
{
  return std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::string>{"key", "value"},
    std::move(table),
    nullptr,
    std::vector<cudf::data_type>{key_type, cudf::data_type{cudf::type_id::INT64}});
}

/// `dim` rows whose value equals `selected`.
std::shared_ptr<physical::relation> select_dim(std::shared_ptr<physical::relation> dim,
                                               int64_t selected)
{
  return std::make_shared<physical::filter_relation>(
    std::move(dim),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::make_unique<gqe::equal_expression>(
      std::make_shared<gqe::column_reference_expression>(1),
      std::make_shared<gqe::literal_expression<int64_t>>(selected)),
    std::vector<cudf::size_type>{0, 1});
}

/// `left JOIN right ON left.key = right.key` (or `IS NOT DISTINCT FROM`), building the right.
std::shared_ptr<physical::broadcast_join_relation> join(
  std::shared_ptr<physical::relation> left,
  std::shared_ptr<physical::relation> right,
  gqe::join_type_type type,
  bool nulls_equal                  = false,
  gqe::unique_keys_policy unique    = gqe::unique_keys_policy::none,
  cudf::size_type left_key          = 0,
  std::vector<cudf::size_type> proj = {})
{
  bool const semi_anti =
    type == gqe::join_type_type::left_semi || type == gqe::join_type_type::left_anti;
  if (proj.empty()) {
    proj = semi_anti ? std::vector<cudf::size_type>{0, 1} : std::vector<cudf::size_type>{0, 1, 3};
  }
  auto const left_width = static_cast<cudf::size_type>(left->output_data_types().size());
  std::unique_ptr<gqe::expression> condition;
  auto lhs = std::make_shared<gqe::column_reference_expression>(left_key);
  auto rhs = std::make_shared<gqe::column_reference_expression>(left_width);
  if (nulls_equal) {
    condition = std::make_unique<gqe::nulls_equal_expression>(lhs, rhs);
  } else {
    condition = std::make_unique<gqe::equal_expression>(lhs, rhs);
  }
  return std::make_shared<physical::broadcast_join_relation>(
    std::move(left),
    std::move(right),
    std::vector<std::shared_ptr<physical::relation>>{},
    type,
    std::move(condition),
    std::move(proj),
    physical::broadcast_policy::right,
    unique);
}

/// Whether `plan` has a task of type `Task` bound to a runtime join filter.
template <typename Task>
bool has_bound_build(qep::query_execution_plan const& plan)
{
  for (auto const* task : plan.tasks()) {
    auto const* build = dynamic_cast<Task const*>(task);
    if (build != nullptr && build->runtime_join_filter_binding() != nullptr) { return true; }
  }
  return false;
}

/// `root` ordered by all of its columns, ascending, NULLs first (the order of `cudf::sort`).
std::shared_ptr<physical::relation> order_by_all(std::shared_ptr<physical::relation> root)
{
  auto const width = root->output_data_types().size();
  std::vector<std::unique_ptr<gqe::expression>> keys;
  for (std::size_t i = 0; i < width; ++i) {
    keys.push_back(
      std::make_unique<gqe::column_reference_expression>(static_cast<cudf::size_type>(i)));
  }
  return std::make_shared<physical::concatenate_sort_relation>(
    std::move(root),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::move(keys),
    std::vector<cudf::order>(width, cudf::order::ASCENDING),
    std::vector<cudf::null_order>(width, cudf::null_order::BEFORE));
}

/// The result of one execution and the runtime join filters lowering bound.
struct execution {
  std::unique_ptr<cudf::table> actual;  ///< The result as the engine returned it.
  std::unique_ptr<cudf::table> sorted;  ///< The result sorted by `cudf::sort`.
  /// The bound reads of the lowered plan, which share their filters with the executed clones.
  std::vector<storage::oneshot_in_memory_read_task const*> filtered_reads;
  qep::physical_qep_transformation_result lowered;  ///< Owns the reads above.
};

}  // namespace

class QepRuntimeJoinFilterIntegrationTest : public gqe::test::BaseFixture {
 protected:
  QepRuntimeJoinFilterIntegrationTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()}
  {
    auto& parameters                    = get_query_ctx()->parameters;
    parameters.use_partition_pruning    = true;
    parameters.zone_map_partition_size  = partition_rows;
    parameters.join_use_unique_keys     = false;
    parameters.use_runtime_join_filters = true;
  }

  /// The fact table: keys 0..39 in four row groups of ten rows, value = 10 * key.
  std::shared_ptr<storage::in_memory_table> make_fact(cudf::data_type key_type)
  {
    std::vector<int64_t> keys, values;
    for (int64_t key = 0; key < 40; ++key) {
      keys.push_back(key);
      values.push_back(10 * key);
    }
    return make_table(get_task_manager_ctx(), key_type, keys, values, 10);
  }

  /// The dimension table: value 1 selects keys {12, 13, 17}, value 2 keys {30, 31}.
  std::shared_ptr<storage::in_memory_table> make_dim(cudf::data_type key_type)
  {
    return make_table(
      get_task_manager_ctx(), key_type, {12, 13, 17, 30, 31, 99}, {1, 1, 1, 2, 2, 3}, 6);
  }

  execution execute(std::shared_ptr<physical::relation> root,
                    storage::table_provider const& provider,
                    bool use_runtime_join_filters)
  {
    get_query_ctx()->parameters.use_runtime_join_filters = use_runtime_join_filters;
    auto identified = gqe_test::make_borrowed_identified_plan(root.get());
    auto lowered =
      qep::physical_qep_transformation(identified, &provider, get_query_ctx()->parameters);
    std::vector<storage::oneshot_in_memory_read_task const*> filtered_reads;
    for (auto const* task : lowered.plan.tasks()) {
      auto const* read = dynamic_cast<storage::oneshot_in_memory_read_task const*>(task);
      if (read != nullptr && !read->runtime_join_filters().empty()) {
        filtered_reads.push_back(read);
      }
    }
    auto normalized = qep::pipeline_normalization(
      lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
    auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
    gqe::execute_task_graph_single_gpu(ctx_ref, graph.get());
    auto result = graph->root_tasks.front()->qep_state_result();
    EXPECT_TRUE(result.has_value());
    auto table = qep::to_table_view(*result);
    EXPECT_TRUE(table.has_value());
    return execution{std::make_unique<cudf::table>(*table),
                     cudf::sort(*table),
                     std::move(filtered_reads),
                     std::move(lowered)};
  }

  /**
   * @brief Execute `root` with and without runtime join filters.
   *
   * The join's output order is not defined, so the two results of `root` are compared as sorted
   * tables. `root` under an ORDER BY of all its columns has a defined order: those two results are
   * compared as returned, and against the sorted result of `root`. Returns the execution of
   * `root` with filters, whose filters hold the uses of the reads that actually executed.
   */
  execution execute_both(std::shared_ptr<physical::relation> root,
                         storage::table_provider const& provider)
  {
    auto without = execute(root, provider, false);
    EXPECT_TRUE(without.filtered_reads.empty());
    auto with = execute(root, provider, true);
    CUDF_TEST_EXPECT_TABLES_EQUAL(without.sorted->view(), with.sorted->view());

    auto const ordered       = order_by_all(root);
    auto const ordered_plain = execute(ordered, provider, false);
    auto const ordered_with  = execute(ordered, provider, true);
    EXPECT_EQ(ordered_with.filtered_reads.size(), with.filtered_reads.size());
    CUDF_TEST_EXPECT_TABLES_EQUAL(ordered_plain.actual->view(), ordered_with.actual->view());
    CUDF_TEST_EXPECT_TABLES_EQUAL(with.sorted->view(), ordered_with.actual->view());
    return with;
  }

  /// The uses of filter `binding` of the single filtered read, by the reads that executed.
  static qep::runtime_join_filter::use_statistics uses(execution const& run,
                                                       std::size_t binding = 0)
  {
    EXPECT_EQ(run.filtered_reads.size(), 1);
    if (run.filtered_reads.empty()) { return {}; }
    auto const bindings = run.filtered_reads.front()->runtime_join_filters();
    EXPECT_LT(binding, bindings.size());
    if (binding >= bindings.size()) { return {}; }
    return bindings[binding].filter->statistics();
  }

  /// Every executed split of the filtered read applied the filter and kept `rows_kept` of 40 rows
  /// in `partitions_kept` of 8 partitions.
  static void expect_pruned(execution const& run,
                            std::uint64_t rows_kept,
                            std::uint64_t partitions_kept,
                            std::size_t binding = 0)
  {
    auto const stats = uses(run, binding);
    EXPECT_GE(stats.applied_reads, 1U);
    EXPECT_EQ(stats.unapplied_reads, 0U) << "a split initialized before the build published";
    EXPECT_EQ(stats.rows_total, 40U);
    EXPECT_EQ(stats.rows_kept, rows_kept);
    EXPECT_EQ(stats.partitions_total, 8U);
    EXPECT_EQ(stats.partitions_kept, partitions_kept);
  }

  gqe::context_reference ctx_ref;
};

// Inner hash join and its unique-key variant, INT64 and STRING keys: the fact read is bound, the
// build publishes the selected keys' range, and the read skips all but the two partitions of
// [12, 17] (10 of 40 rows). The result equals the expected join.
TEST_F(QepRuntimeJoinFilterIntegrationTest, InnerJoinPrunesTheProbeReadAndKeepsTheResult)
{
  for (auto const key_type :
       {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::STRING}}) {
    for (bool const unique : {false, true}) {
      SCOPED_TRACE(std::format("type {} unique {}", static_cast<int>(key_type.id()), unique));
      get_query_ctx()->parameters.join_use_unique_keys = unique;
      map_provider provider;
      provider.add("fact", make_fact(key_type));
      provider.add("dim", make_dim(key_type));
      auto root         = join(make_read("fact", key_type),
                       select_dim(make_read("dim", key_type), 1),
                       gqe::join_type_type::inner,
                       false,
                       unique ? gqe::unique_keys_policy::right : gqe::unique_keys_policy::none);
      auto const result = execute_both(root, provider);

      auto expected = make_table_from_columns(key_column(key_type, {12, 13, 17}),
                                              int64_wrapper{120, 130, 170}.release(),
                                              int64_wrapper{1, 1, 1}.release());
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.sorted->view());
      ASSERT_EQ(result.filtered_reads.size(), 1);
      auto const& read = *result.filtered_reads.front();
      ASSERT_EQ(read.runtime_join_filters().size(), 1);
      auto const published = read.runtime_join_filters().front().filter->published();
      ASSERT_TRUE(published.has_value());
      if (key_type.id() == cudf::type_id::STRING) {
        EXPECT_EQ(*published,
                  (qep::runtime_join_filter::bounds{.min = std::string{"D_2450812"},
                                                    .max = std::string{"D_2450817"}}));
      } else {
        EXPECT_EQ(*published,
                  (qep::runtime_join_filter::bounds{.min = int64_t{12}, .max = int64_t{17}}));
      }
      expect_pruned(result, 10, 2);
      // STRING keys have no unique-key join; they take the general hash join.
      bool const unique_build = unique && key_type.id() == cudf::type_id::INT64;
      EXPECT_EQ(has_bound_build<qep::unique_key_inner_join_build_task>(result.lowered.plan),
                unique_build);
      EXPECT_EQ(has_bound_build<qep::hash_join_build_task>(result.lowered.plan), !unique_build);
    }
  }
}

// A left semi join (built on the right, not a mark join) filters its streamed left side.
TEST_F(QepRuntimeJoinFilterIntegrationTest, SemiJoinPrunesTheProbeRead)
{
  auto const key_type = cudf::data_type{cudf::type_id::INT64};
  map_provider provider;
  provider.add("fact", make_fact(key_type));
  provider.add("dim", make_dim(key_type));
  auto root         = join(make_read("fact", key_type),
                   select_dim(make_read("dim", key_type), 2),
                   gqe::join_type_type::left_semi);
  auto const result = execute_both(root, provider);
  auto expected =
    make_table_from_columns(int64_wrapper{30, 31}.release(), int64_wrapper{300, 310}.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.sorted->view());
  ASSERT_EQ(result.filtered_reads.size(), 1);
  expect_pruned(result, 5, 1);
  EXPECT_TRUE(has_bound_build<qep::equality_semi_anti_join_build_task>(result.lowered.plan));
}

// A filter traces through the streaming side of an inner join: the outer join's key is a fact
// column that the inner join passes through, so the fact read carries both joins' filters.
TEST_F(QepRuntimeJoinFilterIntegrationTest, FilterTracesThroughAStreamedInnerJoin)
{
  auto const key_type = cudf::data_type{cudf::type_id::INT64};
  map_provider provider;
  provider.add("fact", make_fact(key_type));
  provider.add("dim", make_dim(key_type));
  provider.add("dim2", make_table(get_task_manager_ctx(), key_type, {100, 130}, {1, 1}, 2));
  // Inner: fact.key = dim.key over keys {12, 13, 17}, output {key, value, dim.value}.
  auto inner = join(make_read("fact", key_type),
                    select_dim(make_read("dim", key_type), 1),
                    gqe::join_type_type::inner);
  // Outer: inner.value (= fact.value) = dim2.key over {100, 130}, output {key, value}.
  auto outer        = join(inner,
                    select_dim(make_read("dim2", key_type), 1),
                    gqe::join_type_type::inner,
                    false,
                    gqe::unique_keys_policy::none,
                    /*left_key=*/1,
                           {0, 1});
  auto const result = execute_both(outer, provider);
  auto expected =
    make_table_from_columns(int64_wrapper{13}.release(), int64_wrapper{130}.release());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.sorted->view());
  ASSERT_EQ(result.filtered_reads.size(), 1);
  EXPECT_EQ(result.filtered_reads.front()->runtime_join_filters().size(), 2);
  // [12, 17] on the key and [100, 130] on the value (10 * key): only the partition of 10..14,
  // recorded on both filters.
  expect_pruned(result, 5, 1, 0);
  expect_pruned(result, 5, 1, 1);
}

// No filter where dropping a probe row could change the result, or where the read has another
// consumer: left joins (the probe is preserved), anti joins, NULL-equal keys, a read shared by
// both sides, and with the switch off (checked by `execute_both`).
TEST_F(QepRuntimeJoinFilterIntegrationTest, IneligibleJoinsAndSharedReadsGetNoFilter)
{
  auto const key_type = cudf::data_type{cudf::type_id::INT64};
  map_provider provider;
  provider.add("fact", make_fact(key_type));
  provider.add("dim", make_dim(key_type));
  auto const dim = [&] { return select_dim(make_read("dim", key_type), 1); };

  auto left =
    execute_both(join(make_read("fact", key_type), dim(), gqe::join_type_type::left), provider);
  EXPECT_TRUE(left.filtered_reads.empty());
  EXPECT_EQ(left.sorted->num_rows(), 40);

  auto anti = execute_both(join(make_read("fact", key_type), dim(), gqe::join_type_type::left_anti),
                           provider);
  EXPECT_TRUE(anti.filtered_reads.empty());
  EXPECT_EQ(anti.sorted->num_rows(), 37);

  auto nulls_equal = execute_both(
    join(make_read("fact", key_type), dim(), gqe::join_type_type::inner, /*nulls_equal=*/true),
    provider);
  EXPECT_TRUE(nulls_equal.filtered_reads.empty());
  EXPECT_EQ(nulls_equal.sorted->num_rows(), 3);

  // One read relation on both sides: its task feeds the build and the probe.
  auto shared = make_read("fact", key_type);
  auto self   = execute_both(join(shared, shared, gqe::join_type_type::inner), provider);
  EXPECT_TRUE(self.filtered_reads.empty());
  EXPECT_EQ(self.sorted->num_rows(), 40);
}
