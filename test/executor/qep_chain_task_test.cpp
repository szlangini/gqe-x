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
 * @file CP9 C0: a run of QEP stateless transforms of one partition runs as one chain task.
 *
 * Every test lowers the same QEP with `use_chain_tasks` on and off and checks that the chain
 * changes only the executor structure. The results are compared column by column, including row
 * order, null masks and, for DOUBLE columns, the bit patterns. The evidence events of the operators
 * are compared event by event (test entry `qep_chain_task_evidence`, which sets `GQE_EVIDENCE=1`).
 */

#include "../utility.hpp"
#include "utilities.hpp"

#include <gqe/context_reference.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/executor/qep_adapter.hpp>
#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/operator/filter.hpp>
#include <gqe/qep/operator/hash_aggregate.hpp>
#include <gqe/qep/operator/project.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/query_execution_plan.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/qep/task.hpp>
#include <gqe/qep/traits/static_iterate_split_trait.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cudf/column/column.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using int64_column_wrapper  = cudf::test::fixed_width_column_wrapper<int64_t>;
using double_column_wrapper = cudf::test::fixed_width_column_wrapper<double>;
using string_column_wrapper = cudf::test::strings_column_wrapper;
using evidence_event        = gqe::utility::detail::evidence_event;

constexpr cudf::size_type num_partitions = 4;

// ----- Evidence capture -----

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

/** @brief Capture evidence events while in scope, and frame them as one query. */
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

  /** @brief Return the captured events and clear the record. */
  [[nodiscard]] std::vector<std::pair<evidence_event, std::string>> take()
  {
    std::lock_guard const lock{recorded_events_mutex()};
    return std::exchange(recorded_events(), {});
  }

 private:
  gqe::utility::evidence_counters _start{};
};

/** @brief Whether `message` is a lowering mark (manifest, task or chain) rather than execution. */
[[nodiscard]] bool is_lowering_mark(std::string_view message)
{
  return message.starts_with("gqe_evidence:task_manifest:") ||
         message.starts_with("gqe_evidence:task:") || message.starts_with("gqe_evidence:chain:");
}

/** @brief Return the execution events of `events`: every event but the lowering marks. */
[[nodiscard]] std::vector<std::pair<evidence_event, std::string>> execution_events(
  std::vector<std::pair<evidence_event, std::string>> const& events)
{
  std::vector<std::pair<evidence_event, std::string>> result;
  for (auto const& event : events) {
    if (event.first == evidence_event::mark && is_lowering_mark(event.second)) { continue; }
    result.push_back(event);
  }
  return result;
}

/** @brief Return the messages of the `gqe_evidence:chain:` marks of `events`, in order. */
[[nodiscard]] std::vector<std::string> chain_marks(
  std::vector<std::pair<evidence_event, std::string>> const& events)
{
  std::vector<std::string> result;
  for (auto const& event : events) {
    if (event.first == evidence_event::mark && event.second.starts_with("gqe_evidence:chain:")) {
      result.push_back(event.second);
    }
  }
  return result;
}

// ----- Test tasks -----

/** @brief Iterate task that emits one copy of a table once. */
class table_chunk_iterate_task : public gqe::qep::iterate_task {
 public:
  explicit table_chunk_iterate_task(std::shared_ptr<cudf::table const> table)
    : _table(std::move(table))
  {
  }

  gqe::qep::state_container initialize(gqe::qep::state_container_view,
                                       gqe::context_reference,
                                       gqe::query_stream const&,
                                       rmm::device_async_resource_ref) const override
  {
    return {};
  }

  std::optional<gqe::qep::state_container> next(gqe::qep::state_container_view,
                                                gqe::context_reference,
                                                gqe::query_stream const& stream_handle,
                                                rmm::device_async_resource_ref mr) const override
  {
    if (_emitted) { return std::nullopt; }
    _emitted = true;
    return gqe::qep::state_container_builder()
      .add_state(cudf::table{_table->view(), stream_handle.ref(), mr}, stream_handle)
      .build();
  }

  std::unique_ptr<gqe::qep::task> clone() const override
  {
    return std::make_unique<table_chunk_iterate_task>(_table);
  }

 private:
  std::shared_ptr<cudf::table const> _table;
  mutable bool _emitted = false;
};

/** @brief Splittable source whose split `i` emits partition `i` of a fixed set of tables. */
class partitioned_source_task : public gqe::qep::iterate_task,
                                public gqe::qep::static_iterate_split_trait {
 public:
  explicit partitioned_source_task(
    std::shared_ptr<std::vector<std::shared_ptr<cudf::table const>>> partitions)
    : _partitions(std::move(partitions))
  {
  }

  gqe::qep::state_container initialize(gqe::qep::state_container_view,
                                       gqe::context_reference,
                                       gqe::query_stream const&,
                                       rmm::device_async_resource_ref) const override
  {
    return {};
  }

  std::optional<gqe::qep::state_container> next(gqe::qep::state_container_view,
                                                gqe::context_reference,
                                                gqe::query_stream const&,
                                                rmm::device_async_resource_ref) const override
  {
    return std::nullopt;
  }

  std::unique_ptr<gqe::qep::task> clone() const override
  {
    return std::make_unique<partitioned_source_task>(_partitions);
  }

  cudf::size_type max_splits() const noexcept override
  {
    return static_cast<cudf::size_type>(_partitions->size());
  }

  std::unique_ptr<gqe::qep::iterate_task> split(cudf::size_type index,
                                                cudf::size_type count) const override
  {
    GQE_EXPECTS(count == max_splits(), "partitioned_source_task: expected one split per table");
    return std::make_unique<table_chunk_iterate_task>(_partitions->at(index));
  }

 private:
  std::shared_ptr<std::vector<std::shared_ptr<cudf::table const>>> _partitions;
};

/**
 * @brief Stateless transform that passes its input on, or exits on an empty input.
 *
 * An exit is `std::nullopt` or, with `engaged_exit`, an engaged empty container.
 */
class exit_on_empty_transform_task : public gqe::qep::stateless_transform_task {
 public:
  explicit exit_on_empty_transform_task(bool engaged_exit) : _engaged_exit(engaged_exit) {}

  std::optional<gqe::qep::state_container> next(gqe::qep::state_container_view inputs,
                                                gqe::context_reference,
                                                gqe::query_stream const&,
                                                rmm::device_async_resource_ref) const override
  {
    if (gqe::qep::get_row_count(inputs) == 0) {
      if (_engaged_exit) { return gqe::qep::state_container{}; }
      return std::nullopt;
    }
    return gqe::qep::make_mutable_state_copy(inputs);
  }

  std::unique_ptr<gqe::qep::task> clone() const override
  {
    return std::make_unique<exit_on_empty_transform_task>(_engaged_exit);
  }

 private:
  bool _engaged_exit;
};

/** @brief Stateless transform that counts its calls and passes its input on. */
class counting_transform_task : public gqe::qep::stateless_transform_task {
 public:
  explicit counting_transform_task(std::shared_ptr<std::atomic<int>> calls)
    : _calls(std::move(calls))
  {
  }

  std::optional<gqe::qep::state_container> next(gqe::qep::state_container_view inputs,
                                                gqe::context_reference,
                                                gqe::query_stream const&,
                                                rmm::device_async_resource_ref) const override
  {
    _calls->fetch_add(1);
    return gqe::qep::make_mutable_state_copy(inputs);
  }

  std::unique_ptr<gqe::qep::task> clone() const override
  {
    return std::make_unique<counting_transform_task>(_calls);
  }

 private:
  std::shared_ptr<std::atomic<int>> _calls;
};

/** @brief Stateless transform whose `next` throws. */
class throwing_transform_task : public gqe::qep::stateless_transform_task {
 public:
  std::optional<gqe::qep::state_container> next(gqe::qep::state_container_view,
                                                gqe::context_reference,
                                                gqe::query_stream const&,
                                                rmm::device_async_resource_ref) const override
  {
    throw std::runtime_error("chain member failure");
  }

  std::unique_ptr<gqe::qep::task> clone() const override
  {
    return std::make_unique<throwing_transform_task>();
  }
};

/** @brief Upstream task that counts its executions and can be cancelled. */
class counting_upstream_task : public gqe::task, public gqe::cancellable_task_trait {
 public:
  counting_upstream_task(gqe::context_reference ctx_ref,
                         int32_t task_id,
                         std::shared_ptr<std::atomic<int>> executions)
    : task(ctx_ref, task_id, /*stage_id=*/0, {}, {}), _executions{std::move(executions)}
  {
  }

  void execute() override
  {
    _executions->fetch_add(1);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column_wrapper{1, 2}.release());
    emit_result(std::make_unique<cudf::table>(std::move(columns)));
  }

  void cancel() override
  {
    if (qep_state_result().has_value()) { return; }
    emit_result(gqe::qep::state_container{});
  }

 private:
  std::shared_ptr<std::atomic<int>> _executions;
};

// ----- Data -----

/**
 * @brief Four partitions of `(key INT64, value FLOAT64, name STRING)` with nulls in every column.
 *
 * Partition 2 has no rows. The values are multiples of 0.5, so every partial and final sum is
 * exact whatever the order of the additions, and the bitwise comparison of the sums cannot depend
 * on the order in which an atomic aggregation adds them.
 */
[[nodiscard]] std::shared_ptr<std::vector<std::shared_ptr<cudf::table const>>> make_partitions()
{
  auto make_table = [](int64_column_wrapper keys,
                       double_column_wrapper values,
                       string_column_wrapper names) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(keys.release());
    columns.push_back(values.release());
    columns.push_back(names.release());
    return std::make_shared<cudf::table const>(std::move(columns));
  };
  auto partitions = std::make_shared<std::vector<std::shared_ptr<cudf::table const>>>();
  partitions->push_back(make_table(int64_column_wrapper{{1, 2, 3, 4, 2}, {1, 1, 0, 1, 1}},
                                   double_column_wrapper{{0.5, 1.5, 2.0, 3.5, 4.0}, {1, 0, 1, 1, 1}},
                                   string_column_wrapper{{"a", "bb", "", "dddd", "e"},
                                                         {true, true, true, false, true}}));
  partitions->push_back(make_table(int64_column_wrapper{{5, 2, 4}, {1, 1, 1}},
                                   double_column_wrapper{{-1.5, 2.5, 8.0}, {1, 1, 0}},
                                   string_column_wrapper{{"ff", "", "hhh"}, {false, true, true}}));
  partitions->push_back(make_table(
    int64_column_wrapper{}, double_column_wrapper{}, string_column_wrapper{}));
  partitions->push_back(make_table(int64_column_wrapper{{3, 3, 7, 1}, {1, 1, 1, 0}},
                                   double_column_wrapper{{0.25, 0.75, 16.0, 1.0}, {1, 1, 1, 1}},
                                   string_column_wrapper{{"iiiii", "j", "k", "ll"},
                                                         {true, true, true, true}}));
  return partitions;
}

[[nodiscard]] std::vector<cudf::data_type> row_types()
{
  return {cudf::data_type{cudf::type_id::INT64},
          cudf::data_type{cudf::type_id::FLOAT64},
          cudf::data_type{cudf::type_id::STRING}};
}

[[nodiscard]] std::shared_ptr<gqe::expression> col(cudf::size_type index)
{
  return std::make_shared<gqe::column_reference_expression>(index);
}

/** @brief `key > 1`, which keeps a masked output under late materialization. */
[[nodiscard]] std::unique_ptr<gqe::expression> key_greater_than_one()
{
  return std::make_unique<gqe::greater_expression>(
    col(0), std::make_shared<gqe::literal_expression<int64_t>>(1));
}

/** @brief A QEP and the output types of its terminal tasks. */
struct test_plan {
  gqe::qep::query_execution_plan plan;
  gqe::qep::task_output_data_types output_types;
};

/**
 * @brief Assign stable keys in dataflow order: relation id 1 to the source, 2 to its successor,
 *        and so on.
 *
 * `gqe_test::make_test_task_stable_keys` follows `plan.tasks()`, whose order comes from the
 * builder's pointer-hashed set and so differs between runs. Evidence labels are built from the
 * stable keys, so this test, which compares the labels of two runs, needs keys that do not
 * depend on task addresses. Production keys come from the physical plan's node ids
 * (`physical_qep_transformation`), not from the task order. The test plans are linear, so the
 * depth of a task identifies it.
 */
[[nodiscard]] gqe::qep::task_stable_keys make_dataflow_stable_keys(
  gqe::qep::query_execution_plan const& plan)
{
  std::vector<std::pair<std::size_t, gqe::qep::task const*>> by_depth;
  for (auto const* task : plan.tasks()) {
    std::size_t depth = 0;
    for (auto predecessors = plan.predecessors(task); !predecessors.empty();
         predecessors      = plan.predecessors(predecessors.front())) {
      GQE_EXPECTS(predecessors.size() == 1, "make_dataflow_stable_keys: plan must be linear");
      ++depth;
    }
    by_depth.emplace_back(depth, task);
  }
  std::sort(by_depth.begin(), by_depth.end(), [](auto const& left, auto const& right) {
    return left.first < right.first;
  });
  gqe::qep::task_stable_keys stable_keys;
  for (std::size_t index = 0; index < by_depth.size(); ++index) {
    GQE_EXPECTS(index == 0 || by_depth[index - 1].first != by_depth[index].first,
                "make_dataflow_stable_keys: plan must be linear");
    stable_keys.emplace(
      by_depth[index].second,
      gqe::qep::stable_task_key{.relation_id = static_cast<gqe::physical::plan_node_id>(index + 1),
                                .role        = gqe::qep::lowering_role::read});
  }
  return stable_keys;
}

// ----- Comparison -----

/** @brief Expect `actual` to equal `expected` row by row, with DOUBLE columns bit for bit. */
void expect_tables_bitwise_equal(cudf::table_view const& expected, cudf::table_view const& actual)
{
  ASSERT_EQ(expected.num_columns(), actual.num_columns());
  ASSERT_EQ(expected.num_rows(), actual.num_rows());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, actual);
  for (cudf::size_type index = 0; index < expected.num_columns(); ++index) {
    auto const& left  = expected.column(index);
    auto const& right = actual.column(index);
    EXPECT_EQ(left.null_count(), right.null_count()) << "column " << index;
    if (left.type().id() != cudf::type_id::FLOAT64) { continue; }
    auto const left_bits  = cudf::bit_cast(left, cudf::data_type{cudf::type_id::INT64});
    auto const right_bits = cudf::bit_cast(right, cudf::data_type{cudf::type_id::INT64});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(left_bits, right_bits);
  }
}

// ----- Fixture -----

class QepChainTaskTest : public gqe::test::BaseFixture {
 protected:
  QepChainTaskTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()}
  {
    get_query_ctx()->parameters.num_partitions = num_partitions;
  }

  /** @brief The result of one lowering and execution. */
  struct run_result {
    std::unique_ptr<cudf::table> table;        ///< Copy of the published result.
    int32_t first_root_id = -1;  ///< Smallest task id of the first stage's roots.
    std::vector<std::pair<evidence_event, std::string>> events;  ///< Evidence, when enabled.
  };

  /**
   * @brief Lower the plan `make_plan` returns with `use_chain_tasks` set to `chain`, execute it,
   *        and return a copy of the result.
   */
  run_result run(std::function<test_plan()> const& make_plan, bool chain)
  {
    get_query_ctx()->parameters.use_chain_tasks = chain;
    auto plan                                   = make_plan();
    run_result result;
    evidence_capture capture;
    auto normalized = gqe::qep::pipeline_normalization(
      plan.plan, plan.output_types, make_dataflow_stable_keys(plan.plan), {});
    auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
    EXPECT_NE(graph, nullptr);
    if (graph == nullptr) { return result; }

    // The roots of the first stage are the fold accumulate adapters, lowered after every
    // stateless adapter. Adapter ids are assigned in creation order, so the smallest root id
    // counts the adapters lowered before them.
    for (auto const& weak_root : graph->stage_root_tasks.front()) {
      auto const root = weak_root.lock();
      EXPECT_NE(root, nullptr);
      if (root == nullptr) { continue; }
      if (result.first_root_id < 0 || root->task_id() < result.first_root_id) {
        result.first_root_id = root->task_id();
      }
    }

    gqe::test::execute_stage_roots(*graph);
    EXPECT_EQ(graph->root_tasks.size(), 1u);
    auto const state = graph->root_tasks.front()->qep_state_result();
    EXPECT_TRUE(state.has_value());
    if (!state.has_value()) { return result; }
    auto const view = gqe::qep::to_table_view(*state);
    EXPECT_TRUE(view.has_value());
    if (!view.has_value()) { return result; }
    result.table  = std::make_unique<cudf::table>(*view);
    result.events = capture.take();
    return result;
  }

  /**
   * @brief Run `make_plan` without and with chains, and expect the same result, and chains of
   *        `expected_chain_length` members.
   */
  std::pair<run_result, run_result> expect_chain_equivalence(
    std::function<test_plan()> const& make_plan,
    std::size_t expected_chain_length,
    bool sort_result = false)
  {
    auto unfused = run(make_plan, /*chain=*/false);
    auto fused   = run(make_plan, /*chain=*/true);
    // A chain of `expected_chain_length` members per partition replaces that many adapters.
    EXPECT_EQ(unfused.first_root_id - fused.first_root_id,
              static_cast<int32_t>(expected_chain_length - 1) * num_partitions);
    if (unfused.table == nullptr || fused.table == nullptr) {
      ADD_FAILURE() << "missing result";
      return {std::move(unfused), std::move(fused)};
    }
    if (sort_result) {
      auto const sorted_unfused = cudf::sort(unfused.table->view());
      auto const sorted_fused   = cudf::sort(fused.table->view());
      expect_tables_bitwise_equal(sorted_unfused->view(), sorted_fused->view());
    } else {
      expect_tables_bitwise_equal(unfused.table->view(), fused.table->view());
    }
    if (gqe::utility::evidence_enabled()) {
      EXPECT_EQ(execution_events(unfused.events), execution_events(fused.events));
      EXPECT_TRUE(chain_marks(unfused.events).empty());
    }
    return {std::move(unfused), std::move(fused)};
  }

  gqe::context_reference ctx_ref;
};

// ----- Plans -----

/** @brief `source -> filter(key > 1) -> project(key, value * 2, name, value + 0.25)`. */
test_plan filter_project_plan()
{
  auto source = std::make_unique<partitioned_source_task>(make_partitions());
  auto filter = std::make_unique<gqe::qep::filter_task>(key_greater_than_one());
  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(0));
  expressions.push_back(std::make_unique<gqe::multiply_expression>(
    col(1), std::make_shared<gqe::literal_expression<double>>(2.0)));
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(2));
  expressions.push_back(std::make_unique<gqe::add_expression>(
    col(1), std::make_shared<gqe::literal_expression<double>>(0.25)));
  auto project            = std::make_unique<gqe::qep::project_task>(std::move(expressions));
  auto const* source_ptr  = source.get();
  auto const* filter_ptr  = filter.get();
  auto const* project_ptr = project.get();
  auto plan               = gqe::qep::query_execution_plan_builder()
               .add_task(std::move(source))
               .add_task(std::move(filter))
               .add_task(std::move(project))
               .add_successor(source_ptr, filter_ptr)
               .add_successor(filter_ptr, project_ptr)
               .build();
  auto types = row_types();
  types.push_back(cudf::data_type{cudf::type_id::FLOAT64});
  types[1] = cudf::data_type{cudf::type_id::FLOAT64};
  return {std::move(plan), {{project_ptr, std::move(types)}}};
}

/** @brief `source -> filter(key > 1) -> partial(sum, count by key) -> final aggregate`. */
test_plan filter_aggregate_plan()
{
  auto source  = std::make_unique<partitioned_source_task>(make_partitions());
  auto filter  = std::make_unique<gqe::qep::filter_task>(key_greater_than_one());
  auto partial = std::make_unique<gqe::qep::hash_partial_aggregate_task>(
    std::vector<cudf::size_type>{0},
    std::vector<std::pair<cudf::aggregation::Kind, cudf::size_type>>{
      {cudf::aggregation::SUM, 1}, {cudf::aggregation::COUNT_ALL, 1}});
  auto combine = std::make_unique<gqe::qep::hash_aggregate_task>(
    std::vector<cudf::size_type>{0},
    std::vector<std::pair<cudf::aggregation::Kind, cudf::size_type>>{{cudf::aggregation::SUM, 1},
                                                                     {cudf::aggregation::SUM, 2}},
    std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::INT64},
                                 cudf::data_type{cudf::type_id::FLOAT64},
                                 cudf::data_type{cudf::type_id::INT64}});
  auto const* source_ptr  = source.get();
  auto const* filter_ptr  = filter.get();
  auto const* partial_ptr = partial.get();
  auto const* combine_ptr = combine.get();
  auto plan               = gqe::qep::query_execution_plan_builder()
               .add_task(std::move(source))
               .add_task(std::move(filter))
               .add_task(std::move(partial))
               .add_task(std::move(combine))
               .add_successor(source_ptr, filter_ptr)
               .add_successor(filter_ptr, partial_ptr)
               .add_successor(partial_ptr, combine_ptr)
               .build();
  return {std::move(plan), {}};
}

/** @brief `source -> exit_on_empty -> filter(key > 1) -> project(name, key)`. */
test_plan early_exit_plan(bool engaged_exit)
{
  auto source = std::make_unique<partitioned_source_task>(make_partitions());
  auto exit   = std::make_unique<exit_on_empty_transform_task>(engaged_exit);
  auto filter = std::make_unique<gqe::qep::filter_task>(key_greater_than_one());
  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(2));
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(0));
  auto project            = std::make_unique<gqe::qep::project_task>(std::move(expressions));
  auto const* source_ptr  = source.get();
  auto const* exit_ptr    = exit.get();
  auto const* filter_ptr  = filter.get();
  auto const* project_ptr = project.get();
  auto plan               = gqe::qep::query_execution_plan_builder()
               .add_task(std::move(source))
               .add_task(std::move(exit))
               .add_task(std::move(filter))
               .add_task(std::move(project))
               .add_successor(source_ptr, exit_ptr)
               .add_successor(exit_ptr, filter_ptr)
               .add_successor(filter_ptr, project_ptr)
               .build();
  return {std::move(plan),
          {{project_ptr,
            {cudf::data_type{cudf::type_id::STRING}, cudf::data_type{cudf::type_id::INT64}}}}};
}

// ----- Equivalence -----

/**
 * @brief Filter, project and the terminal gather run as one chain per partition, over nullable
 *        integer, DOUBLE and string columns, the filter's mask and an empty partition.
 */
TEST_F(QepChainTaskTest, FilterProjectGatherChainMatchesUnfused)
{
  auto const [unfused, fused] = expect_chain_equivalence(filter_project_plan, 3);
  ASSERT_NE(fused.table, nullptr);
  // Keys 2, 4, 2 of partition 0 (the null key is rejected), 5, 2, 4 of partition 1 and 3, 3, 7
  // of partition 3.
  EXPECT_EQ(fused.table->num_rows(), 9);
}

/** @brief Filter and partial aggregate run as one chain; the DOUBLE sums are bitwise the same. */
TEST_F(QepChainTaskTest, FilterPartialAggregateChainMatchesUnfused)
{
  auto const [unfused, fused] =
    expect_chain_equivalence(filter_aggregate_plan, 2, /*sort_result=*/true);
  ASSERT_NE(fused.table, nullptr);
  EXPECT_EQ(fused.table->num_rows(), 5);  // Keys 2, 3, 4, 5, 7.
}

/** @brief A member that returns `std::nullopt` skips the following members, as unfused. */
TEST_F(QepChainTaskTest, EndOfStreamSkipsLaterMembers)
{
  auto const [unfused, fused] =
    expect_chain_equivalence([] { return early_exit_plan(/*engaged_exit=*/false); }, 4);
  ASSERT_NE(fused.table, nullptr);
  EXPECT_EQ(fused.table->num_rows(), 9);
}

/** @brief A member that returns an engaged empty container exits like a per-transform adapter. */
TEST_F(QepChainTaskTest, EngagedEmptyOutputSkipsLaterMembers)
{
  auto const [unfused, fused] =
    expect_chain_equivalence([] { return early_exit_plan(/*engaged_exit=*/true); }, 4);
  ASSERT_NE(fused.table, nullptr);
  EXPECT_EQ(fused.table->num_rows(), 9);
}

/** @brief `use_chain_tasks` is on by default. */
TEST(QepChainTaskParameterTest, ChainTasksAreOnByDefault)
{
  EXPECT_TRUE(gqe::make_optimization_parameters(/*only_defaults=*/true).use_chain_tasks);
}

// ----- Cancellation and exceptions -----

/**
 * @brief Cancelling a chain releases its predecessor without running a member, as cancelling the
 *        last of the per-transform adapters does.
 */
TEST_F(QepChainTaskTest, CancelReleasesPredecessorWithoutRunningMembers)
{
  for (bool const chain : {false, true}) {
    SCOPED_TRACE(chain ? "chain" : "per-transform adapters");
    auto executions = std::make_shared<std::atomic<int>>(0);
    auto calls      = std::make_shared<std::atomic<int>>(0);
    auto upstream   = std::make_shared<counting_upstream_task>(ctx_ref, 0, executions);
    auto head       = std::make_shared<gqe::stateless_transform_adapter_task>(
      ctx_ref,
      1,
      0,
      std::vector<std::shared_ptr<gqe::task>>{upstream},
      std::make_unique<counting_transform_task>(calls));
    std::shared_ptr<gqe::stateless_transform_adapter_task> tail = head;
    if (chain) {
      head->append_chain_member(std::make_unique<counting_transform_task>(calls));
    } else {
      tail = std::make_shared<gqe::stateless_transform_adapter_task>(
        ctx_ref,
        2,
        0,
        std::vector<std::shared_ptr<gqe::task>>{head},
        std::make_unique<counting_transform_task>(calls));
    }

    tail->cancel();

    EXPECT_EQ(executions->load(), 0);
    EXPECT_EQ(calls->load(), 0);
    auto const tail_state = tail->qep_state_result();
    ASSERT_TRUE(tail_state.has_value());
    EXPECT_TRUE(tail_state->empty());
    auto const upstream_state = upstream->qep_state_result();
    ASSERT_TRUE(upstream_state.has_value());
    EXPECT_TRUE(upstream_state->empty());
    // A cancelled chain cannot run afterwards.
    tail->cancel();
    EXPECT_THROW(head->append_chain_member(std::make_unique<counting_transform_task>(calls)),
                 std::logic_error);
  }
}

/**
 * @brief An exception of a member propagates out of the chain's `execute`, after the earlier
 *        members ran, and the chain publishes no result.
 */
TEST_F(QepChainTaskTest, MemberExceptionPropagates)
{
  for (bool const chain : {false, true}) {
    SCOPED_TRACE(chain ? "chain" : "per-transform adapters");
    auto executions = std::make_shared<std::atomic<int>>(0);
    auto calls      = std::make_shared<std::atomic<int>>(0);
    auto upstream   = std::make_shared<counting_upstream_task>(ctx_ref, 0, executions);
    auto head       = std::make_shared<gqe::stateless_transform_adapter_task>(
      ctx_ref,
      1,
      0,
      std::vector<std::shared_ptr<gqe::task>>{upstream},
      std::make_unique<counting_transform_task>(calls));
    std::shared_ptr<gqe::stateless_transform_adapter_task> tail = head;
    if (chain) {
      head->append_chain_member(std::make_unique<throwing_transform_task>());
      EXPECT_EQ(head->chain_length(), 2u);
    } else {
      tail = std::make_shared<gqe::stateless_transform_adapter_task>(
        ctx_ref,
        2,
        0,
        std::vector<std::shared_ptr<gqe::task>>{head},
        std::make_unique<throwing_transform_task>());
    }

    try {
      tail->execute();
      ADD_FAILURE() << "expected the member's exception";
    } catch (std::runtime_error const& error) {
      EXPECT_STREQ(error.what(), "chain member failure");
    }
    EXPECT_EQ(executions->load(), 1);
    EXPECT_EQ(calls->load(), 1);
    EXPECT_FALSE(tail->qep_state_result().has_value());
  }
}

// ----- H2 item 2: literal scalars across the partitions of one operator -----

namespace {

/** @brief A device resource that counts its allocations of exactly `bytes` bytes. */
class size_counting_resource {
 public:
  struct state {
    std::size_t bytes = 0;
    std::atomic<int> matches{0};
  };

  size_counting_resource(rmm::device_async_resource_ref upstream, std::shared_ptr<state> shared)
    : _upstream(upstream), _state(std::move(shared))
  {
  }

  void* allocate(cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    if (bytes == _state->bytes) { ++_state->matches; }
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

  friend void get_property(size_counting_resource const&, cuda::mr::device_accessible) noexcept {}

  [[nodiscard]] bool operator==(size_counting_resource const& other) const noexcept
  {
    return _state == other._state;
  }
  [[nodiscard]] bool operator!=(size_counting_resource const& other) const noexcept
  {
    return !(*this == other);
  }

 private:
  rmm::device_async_resource_ref _upstream;
  std::shared_ptr<state> _state;
};

/**
 * @brief While it lives, the current device resource counts its allocations of `bytes` bytes over
 * the previous one. Everything allocated meanwhile must be freed before it ends.
 */
class counting_current_resource {
 public:
  explicit counting_current_resource(std::size_t bytes)
    : _state(std::make_shared<size_counting_resource::state>())
  {
    _state->bytes = bytes;
    _previous.emplace(rmm::mr::reset_current_device_resource());
    rmm::mr::set_current_device_resource(cuda::mr::any_resource<cuda::mr::device_accessible>{
      size_counting_resource{*_previous, _state}});
  }

  ~counting_current_resource() { rmm::mr::set_current_device_resource(std::move(*_previous)); }

  counting_current_resource(counting_current_resource const&)            = delete;
  counting_current_resource& operator=(counting_current_resource const&) = delete;

  /** @brief The allocations counted since the last call. */
  int take() { return _state->matches.exchange(0); }

 private:
  std::shared_ptr<size_counting_resource::state> _state;
  std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> _previous;
};

/// The length of the filter's string literal; no other allocation of the plan has this size.
constexpr std::size_t literal_bytes = 97;

/**
 * @brief `source -> filter(name <> 'zz...z') -> project(key, value * 2)`, the string literal
 * `literal_bytes` characters long (as `i_category = 'Shoes'` in query_3, whose scalar each
 * partition rebuilt).
 */
test_plan string_literal_plan()
{
  auto source = std::make_unique<partitioned_source_task>(make_partitions());
  auto filter = std::make_unique<gqe::qep::filter_task>(std::make_unique<gqe::not_equal_expression>(
    col(2),
    std::make_shared<gqe::literal_expression<std::string>>(std::string(literal_bytes, 'z'))));
  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(0));
  expressions.push_back(std::make_unique<gqe::multiply_expression>(
    col(1), std::make_shared<gqe::literal_expression<double>>(2.0)));
  auto project            = std::make_unique<gqe::qep::project_task>(std::move(expressions));
  auto const* source_ptr  = source.get();
  auto const* filter_ptr  = filter.get();
  auto const* project_ptr = project.get();
  auto plan               = gqe::qep::query_execution_plan_builder()
                .add_task(std::move(source))
                .add_task(std::move(filter))
                .add_task(std::move(project))
                .add_successor(source_ptr, filter_ptr)
                .add_successor(filter_ptr, project_ptr)
                .build();
  return {std::move(plan),
          {{project_ptr,
            {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::FLOAT64}}}}};
}

}  // namespace

// H2 item 2 (Codex r1 M2): the lowering gives every partition a clone of the filter, and each clone
// runs `next` once. The literal's scalar is built once per worker thread for all partitions of the
// operator, not once per partition: with chain tasks and without, on one thread (the stage roots
// run in turn) and on two workers (`execute_task_graph_single_gpu`). The results are those without
// the cache. Counted: the device allocations of the literal's 97 characters.
TEST_F(QepChainTaskTest, LiteralScalarsAreBuiltOncePerWorkerAcrossPartitions)
{
  auto& parameters         = get_query_ctx()->parameters;
  auto const saved_cache   = parameters.cache_literal_scalars;
  auto const saved_chain   = parameters.use_chain_tasks;
  auto const saved_workers = parameters.num_workers;
  std::shared_ptr<void> const restore(nullptr, [&](void*) {
    parameters.cache_literal_scalars = saved_cache;
    parameters.use_chain_tasks       = saved_chain;
    parameters.num_workers           = saved_workers;
  });
  counting_current_resource counting(literal_bytes);
  struct run {
    std::unique_ptr<cudf::table> sorted;
    int literal_allocations = 0;
  };
  auto const lower_and_execute = [&](bool cache, bool chain, std::size_t workers) {
    parameters.cache_literal_scalars = cache;
    parameters.use_chain_tasks       = chain;
    parameters.num_workers           = workers;
    run result;
    {
      auto plan       = string_literal_plan();
      auto normalized = gqe::qep::pipeline_normalization(
        plan.plan, plan.output_types, make_dataflow_stable_keys(plan.plan), {});
      auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
      EXPECT_NE(graph, nullptr);
      if (graph == nullptr) { return result; }
      if (workers == 1) {
        gqe::test::execute_stage_roots(*graph);
      } else {
        gqe::execute_task_graph_single_gpu(ctx_ref, graph.get());
      }
      EXPECT_EQ(graph->root_tasks.size(), 1u);
      auto const state = graph->root_tasks.front()->qep_state_result();
      EXPECT_TRUE(state.has_value());
      if (!state.has_value()) { return result; }
      auto const view = gqe::qep::to_table_view(*state);
      EXPECT_TRUE(view.has_value());
      if (!view.has_value()) { return result; }
      result.sorted = cudf::sort(*view);
      cudf::get_default_stream().sync();
    }  // The graph, its operators and their scalars are released here.
    result.literal_allocations = counting.take();
    return result;
  };

  auto const reference = lower_and_execute(/*cache=*/false, /*chain=*/false, 1);
  ASSERT_NE(reference.sorted, nullptr);
  // Partitions 0, 1 and 3 have rows; each partition's clone builds the scalar without the cache.
  EXPECT_GE(reference.literal_allocations, 3);
  for (bool const chain : {false, true}) {
    SCOPED_TRACE(chain ? "chain tasks" : "adapters");
    auto const uncached = lower_and_execute(/*cache=*/false, chain, 1);
    auto const cached   = lower_and_execute(/*cache=*/true, chain, 1);
    ASSERT_NE(uncached.sorted, nullptr);
    ASSERT_NE(cached.sorted, nullptr);
    EXPECT_EQ(uncached.literal_allocations, reference.literal_allocations);
    EXPECT_EQ(cached.literal_allocations, 1);
    expect_tables_bitwise_equal(reference.sorted->view(), uncached.sorted->view());
    expect_tables_bitwise_equal(reference.sorted->view(), cached.sorted->view());

    // Two workers: one scalar per worker that evaluated a partition with rows.
    auto const workers_uncached = lower_and_execute(/*cache=*/false, chain, 2);
    auto const workers_cached   = lower_and_execute(/*cache=*/true, chain, 2);
    ASSERT_NE(workers_uncached.sorted, nullptr);
    ASSERT_NE(workers_cached.sorted, nullptr);
    EXPECT_EQ(workers_uncached.literal_allocations, reference.literal_allocations);
    EXPECT_GE(workers_cached.literal_allocations, 1);
    EXPECT_LE(workers_cached.literal_allocations, 2);
    expect_tables_bitwise_equal(reference.sorted->view(), workers_uncached.sorted->view());
    expect_tables_bitwise_equal(reference.sorted->view(), workers_cached.sorted->view());
  }
}

// H2 item 2: the lowering makes one literal scalar cache per QEP filter or project, which every
// partition clone uses and the task graph keeps until it is destroyed; none without the switch.
TEST_F(QepChainTaskTest, LoweringSharesOneLiteralScalarCachePerOperator)
{
  auto& parameters       = get_query_ctx()->parameters;
  auto const saved_cache = parameters.cache_literal_scalars;
  auto const saved_chain = parameters.use_chain_tasks;
  std::shared_ptr<void> const restore(nullptr, [&](void*) {
    parameters.cache_literal_scalars = saved_cache;
    parameters.use_chain_tasks       = saved_chain;
  });
  for (bool const chain : {false, true}) {
    for (bool const cache : {false, true}) {
      SCOPED_TRACE(std::string(chain ? "chain tasks" : "adapters") + (cache ? ", cache" : ""));
      parameters.use_chain_tasks       = chain;
      parameters.cache_literal_scalars = cache;
      auto plan                        = string_literal_plan();
      auto normalized                  = gqe::qep::pipeline_normalization(
        plan.plan, plan.output_types, make_dataflow_stable_keys(plan.plan), {});
      auto const graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
      ASSERT_NE(graph, nullptr);
      EXPECT_EQ(graph->literal_scalar_caches.size(), cache ? 2U : 0U);  // the filter, the project
      for (auto const& shared : graph->literal_scalar_caches) {
        ASSERT_NE(shared, nullptr);
        // The graph and one clone per partition.
        EXPECT_EQ(shared.use_count(), 1 + num_partitions);
        EXPECT_EQ(shared->created(), 0U);  // nothing is built ahead of the batches
      }
    }
  }
}

// ----- Evidence (test entry qep_chain_task_evidence, GQE_EVIDENCE=1) -----

/**
 * @brief Every member keeps its `gqe_task` range and operator events, and the manifest lists one
 *        `gqe_evidence:chain` mark per partition naming the members in execution order.
 */
TEST_F(QepChainTaskTest, EvidenceKeepsEveryMemberAndListsTheChains)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  auto const [unfused, fused] = expect_chain_equivalence(filter_project_plan, 3);
  auto const marks            = chain_marks(fused.events);
  ASSERT_EQ(marks.size(), static_cast<std::size_t>(num_partitions));
  for (cudf::size_type partition = 0; partition < num_partitions; ++partition) {
    auto const& mark  = marks[partition];
    auto const prefix = "gqe_evidence:chain:" + std::to_string(partition) + ":";
    ASSERT_TRUE(mark.starts_with(prefix)) << mark;
    auto const members = mark.substr(prefix.size());
    EXPECT_EQ(std::count(members.begin(), members.end(), ','), 2) << mark;
    // Each member's label ends with the partition, and its range opens in the same order.
    std::vector<std::string> labels;
    std::size_t begin = 0;
    while (begin <= members.size()) {
      auto const end = std::min(members.find(',', begin), members.size());
      labels.push_back(members.substr(begin, end - begin));
      begin = end + 1;
    }
    std::vector<std::string> opened;
    for (auto const& [event, message] : fused.events) {
      if (event != evidence_event::range_open) { continue; }
      for (auto const& label : labels) {
        EXPECT_TRUE(label.ends_with("#" + std::to_string(partition))) << label;
        if (message.starts_with("gqe_task:" + label + ":next:")) { opened.push_back(label); }
      }
    }
    EXPECT_EQ(opened, labels) << mark;
  }
}

/** @brief Skipped members emit the `skipped` outcome of a skipped per-transform adapter. */
TEST_F(QepChainTaskTest, EvidenceMarksSkippedMembers)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  for (bool const engaged_exit : {false, true}) {
    SCOPED_TRACE(engaged_exit ? "engaged empty exit" : "end of stream");
    auto const [unfused, fused] =
      expect_chain_equivalence([engaged_exit] { return early_exit_plan(engaged_exit); }, 4);
    // The labels of the `next:skipped` outcomes, in order.
    std::string const outcome_prefix = "gqe_evidence:call_outcome:";
    std::string const skipped_suffix = ":next:skipped";
    std::vector<std::string> skipped;
    for (auto const& [event, message] : fused.events) {
      if (event == evidence_event::mark && message.starts_with(outcome_prefix) &&
          message.ends_with(skipped_suffix)) {
        skipped.push_back(message.substr(
          outcome_prefix.size(), message.size() - outcome_prefix.size() - skipped_suffix.size()));
      }
    }
    // Partition 2 is empty. The exit member ran; its chain's filter, project and gather members
    // are skipped, and so is the terminal writer's fold accumulate adapter of partition 2, which
    // sees the chain's empty result, as it sees the gather adapter's result without chains.
    auto const marks = chain_marks(fused.events);
    ASSERT_EQ(marks.size(), static_cast<std::size_t>(num_partitions));
    std::string const prefix = "gqe_evidence:chain:2:";
    ASSERT_TRUE(marks[2].starts_with(prefix)) << marks[2];
    std::vector<std::string> members;
    auto const list = marks[2].substr(prefix.size());
    for (std::size_t begin = 0; begin <= list.size();) {
      auto const end = std::min(list.find(',', begin), list.size());
      members.push_back(list.substr(begin, end - begin));
      begin = end + 1;
    }
    ASSERT_EQ(members.size(), 4u);
    ASSERT_EQ(skipped.size(), 4u);
    EXPECT_EQ(std::vector<std::string>(skipped.begin(), skipped.begin() + 3),
              std::vector<std::string>(members.begin() + 1, members.end()));
    EXPECT_TRUE(skipped[3].ends_with("#2")) << skipped[3];
    EXPECT_EQ(std::count(members.begin(), members.end(), skipped[3]), 0) << skipped[3];
  }
}

/** @brief A cancelled chain marks its members from the last to the first, as unfused. */
TEST_F(QepChainTaskTest, EvidenceCancelMarksMembersLastFirst)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "needs GQE_EVIDENCE=1"; }
  std::vector<std::vector<std::pair<evidence_event, std::string>>> runs;
  for (bool const chain : {false, true}) {
    auto executions = std::make_shared<std::atomic<int>>(0);
    auto calls      = std::make_shared<std::atomic<int>>(0);
    auto upstream   = std::make_shared<counting_upstream_task>(ctx_ref, 0, executions);
    auto head       = std::make_shared<gqe::stateless_transform_adapter_task>(
      ctx_ref,
      1,
      0,
      std::vector<std::shared_ptr<gqe::task>>{upstream},
      std::make_unique<counting_transform_task>(calls));
    head->set_evidence_identity("r1.filter", 0, "first");
    std::shared_ptr<gqe::stateless_transform_adapter_task> tail = head;
    if (chain) {
      head->append_chain_member(std::make_unique<counting_transform_task>(calls));
      head->set_chain_member_evidence_identity(1, "r2.project", 0, "second");
    } else {
      tail = std::make_shared<gqe::stateless_transform_adapter_task>(
        ctx_ref,
        2,
        0,
        std::vector<std::shared_ptr<gqe::task>>{head},
        std::make_unique<counting_transform_task>(calls));
      tail->set_evidence_identity("r2.project", 0, "second");
    }
    evidence_capture capture;
    tail->cancel();
    runs.push_back(capture.take());
  }
  std::vector<std::pair<evidence_event, std::string>> const expected{
    {evidence_event::mark, "gqe_evidence:call_outcome:r2.project#0:cancel:cancelled"},
    {evidence_event::mark, "gqe_evidence:call_outcome:r1.filter#0:cancel:cancelled"}};
  EXPECT_EQ(runs.at(0), expected);
  EXPECT_EQ(runs.at(1), expected);
}

}  // namespace
