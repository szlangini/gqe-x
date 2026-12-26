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
 * @file CP9 B-G3: a project and a bounded hash aggregate read a join output through its positions.
 *
 * The inputs are indirect columns, as late materialization leaves a join output. Every test
 * compares the result with the result over the same columns gathered first, bit for bit. The
 * evidence tests (test entry `qep_indirect_consumption_evidence`, `GQE_EVIDENCE=1`) check that the
 * default parameters read the positions instead of gathering.
 */

#include <gqe/context_reference.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/operator/bounded_hash_aggregate.hpp>
#include <gqe/qep/operator/project.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/query_context.hpp>
#include <gqe/types.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace qep               = gqe::qep;
using evidence_event        = gqe::utility::detail::evidence_event;
using int32_column_wrapper  = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64_column_wrapper  = cudf::test::fixed_width_column_wrapper<int64_t>;
using double_column_wrapper = cudf::test::fixed_width_column_wrapper<double>;
using string_column_wrapper = cudf::test::strings_column_wrapper;

constexpr std::string_view project_label   = "r3.project#0";
constexpr std::string_view aggregate_label = "r4.aggregate_build#0";

// ----- Evidence capture -----

std::vector<std::pair<evidence_event, std::string>>& recorded_events()
{
  static std::vector<std::pair<evidence_event, std::string>> events;
  return events;
}

void record_event(evidence_event event, std::string_view message) noexcept
{
  try {
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief Capture the evidence events of one task call while in scope. */
class evidence_capture {
 public:
  evidence_capture(std::string_view label, std::string_view type)
  {
    recorded_events().clear();
    gqe::utility::detail::set_evidence_sink(&record_event);
    _call.emplace(label, "next", type);
  }

  ~evidence_capture() { gqe::utility::detail::set_evidence_sink(nullptr); }

  evidence_capture(evidence_capture const&)            = delete;
  evidence_capture& operator=(evidence_capture const&) = delete;

  /** @brief Close the task call and return its events. */
  [[nodiscard]] std::vector<std::pair<evidence_event, std::string>> finish()
  {
    _call.reset();
    return std::exchange(recorded_events(), {});
  }

 private:
  std::optional<gqe::utility::evidence_task_call> _call;
};

/** @brief Whether `events` open a `gqe_op` range of `kind` in task `label`. */
[[nodiscard]] bool opens_op_range(std::vector<std::pair<evidence_event, std::string>> const& events,
                                  std::string_view label,
                                  std::string_view kind)
{
  auto const prefix = "gqe_op:" + std::string{label} + ":";
  auto const suffix = ":" + std::string{kind};
  for (auto const& [event, message] : events) {
    if (event == evidence_event::range_open && message.starts_with(prefix) &&
        message.ends_with(suffix)) {
      return true;
    }
  }
  return false;
}

/** @brief Whether `events` contain a mark that starts with `prefix` and ends with `suffix`. */
[[nodiscard]] bool has_mark(std::vector<std::pair<evidence_event, std::string>> const& events,
                            std::string_view prefix,
                            std::string_view suffix)
{
  for (auto const& [event, message] : events) {
    if (event == evidence_event::mark && message.starts_with(prefix) &&
        message.ends_with(suffix)) {
      return true;
    }
  }
  return false;
}

// ----- Inputs -----

[[nodiscard]] qep::shared_state owned(std::unique_ptr<cudf::column> column)
{
  return qep::make_shared_state(qep::state_kind::cudf_column{std::move(column)},
                                gqe::query_stream::default_stream());
}

[[nodiscard]] qep::position_list_handle make_positions(std::vector<int32_t> const& rows)
{
  return qep::make_position_list(int32_column_wrapper(rows.begin(), rows.end()).release(),
                                 gqe::query_stream::default_stream());
}

/** @brief A gather source over `columns`; bounds are unchecked unless requested. */
[[nodiscard]] qep::indirect_gather_source make_source(
  qep::state_container columns,
  qep::position_list_handle positions,
  cudf::out_of_bounds_policy bounds = cudf::out_of_bounds_policy::DONT_CHECK)
{
  return qep::indirect_gather_source_state::make(
    qep::indirect_table_source_state::make(std::move(columns)), std::move(positions), bounds);
}

/** @brief The indirect columns `0, ..., n - 1` of `source`. */
[[nodiscard]] qep::state_container indirect_columns(qep::indirect_gather_source const& source)
{
  qep::state_container columns;
  for (cudf::size_type index = 0; index < source->relation_source()->num_columns(); ++index) {
    columns.push_back(qep::indirect_column_state::make(source, index));
  }
  return columns;
}

/** @brief The columns of `source` gathered at its positions, as direct columns. */
[[nodiscard]] qep::state_container gathered_columns(qep::indirect_gather_source const& source)
{
  auto const relation = source->relation_source()->contiguous_table_view();
  auto gathered       = cudf::gather(
    relation, source->position_list()->column().view(), source->bounds_policy());
  qep::state_container columns;
  for (auto& column : gathered->release()) {
    columns.push_back(owned(std::move(column)));
  }
  return columns;
}

[[nodiscard]] std::shared_ptr<gqe::expression> col(cudf::size_type index)
{
  return std::make_shared<gqe::column_reference_expression>(index);
}

// ----- Comparison -----

/** @brief Expect equal tables, with DOUBLE columns bit for bit and the same null counts. */
void expect_tables_bitwise_equal(cudf::table_view const& expected, cudf::table_view const& actual)
{
  ASSERT_EQ(expected.num_columns(), actual.num_columns());
  ASSERT_EQ(expected.num_rows(), actual.num_rows());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, actual);
  for (cudf::size_type index = 0; index < expected.num_columns(); ++index) {
    auto const& left  = expected.column(index);
    auto const& right = actual.column(index);
    EXPECT_EQ(left.nullable(), right.nullable()) << "column " << index;
    EXPECT_EQ(left.null_count(), right.null_count()) << "column " << index;
    if (left.type().id() != cudf::type_id::FLOAT64) { continue; }
    auto const left_bits  = cudf::bit_cast(left, cudf::data_type{cudf::type_id::INT64});
    auto const right_bits = cudf::bit_cast(right, cudf::data_type{cudf::type_id::INT64});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(left_bits, right_bits);
  }
}

// ----- Fixture -----

class QepIndirectConsumptionTest : public gqe::test::BaseFixture {
 protected:
  QepIndirectConsumptionTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()} {}

  /** @brief Run `project` over `input` and return its output with its evidence events. */
  std::pair<std::unique_ptr<cudf::table>, std::vector<std::pair<evidence_event, std::string>>>
  run_project(qep::project_task const& project, qep::state_container const& input)
  {
    evidence_capture capture{project_label, "gqe::qep::project_task"};
    auto output = project.next(input, ctx_ref);
    auto events = capture.finish();
    EXPECT_TRUE(output.has_value());
    if (!output.has_value()) { return {nullptr, std::move(events)}; }
    auto const view = qep::to_table_view(*output);
    EXPECT_TRUE(view.has_value()) << "the computed outputs are direct columns";
    if (!view.has_value()) { return {nullptr, std::move(events)}; }
    return {std::make_unique<cudf::table>(*view), std::move(events)};
  }

  /**
   * @brief Run `build` over `chunks` and scan the map; return the sorted result and the evidence
   *        events of the last chunk's `next`.
   */
  std::pair<std::unique_ptr<cudf::table>, std::vector<std::pair<evidence_event, std::string>>>
  run_aggregate(qep::bounded_hash_aggregate_build_task const& build,
                std::span<qep::state_container const> chunks)
  {
    auto accumulator = build.initialize(ctx_ref);
    std::vector<std::pair<evidence_event, std::string>> events;
    for (auto const& chunk : chunks) {
      evidence_capture capture{aggregate_label,
                               "gqe::qep::bounded_hash_aggregate_build_task"};
      build.next(chunk, accumulator, ctx_ref);
      events = capture.finish();
    }
    auto map = build.finalize(std::move(accumulator), ctx_ref);
    qep::bounded_hash_aggregate_scan_task const scan{1024};
    auto iterator = scan.initialize(map, ctx_ref);
    std::vector<cudf::table_view> views;
    std::vector<qep::state_container> outputs;
    while (auto chunk = scan.next(iterator, ctx_ref)) {
      outputs.push_back(std::move(*chunk));
    }
    scan.finalize(std::move(iterator), ctx_ref);
    for (auto const& output : outputs) {
      auto const view = qep::to_table_view(output);
      EXPECT_TRUE(view.has_value());
      if (view.has_value()) { views.push_back(*view); }
    }
    auto const result = cudf::concatenate(views);
    return {cudf::sort(result->view()), std::move(events)};
  }

  gqe::context_reference ctx_ref;
};

/** @brief `a + 1`, `b * 2.0` and `a > 15` over `(a INT64, b FLOAT64)`. */
[[nodiscard]] std::unique_ptr<qep::project_task> arithmetic_project()
{
  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(std::make_unique<gqe::add_expression>(
    col(0), std::make_shared<gqe::literal_expression<int64_t>>(1)));
  expressions.push_back(std::make_unique<gqe::multiply_expression>(
    col(1), std::make_shared<gqe::literal_expression<double>>(2.0)));
  expressions.push_back(std::make_unique<gqe::greater_expression>(
    col(0), std::make_shared<gqe::literal_expression<int64_t>>(15)));
  return std::make_unique<qep::project_task>(std::move(expressions));
}

/** @brief `(a INT64, b FLOAT64)` with nulls in both, behind repeated and unsorted positions. */
[[nodiscard]] qep::indirect_gather_source arithmetic_source()
{
  return make_source({owned(int64_column_wrapper{{10, 20, 30, 40}, {1, 0, 1, 1}}.release()),
                      owned(double_column_wrapper{{0.5, 1.5, 2.5, 3.5}, {1, 1, 0, 1}}.release())},
                     make_positions({3, 1, 1, 0, 2}));
}

// ----- Equivalence and evidence with the default parameters -----

/**
 * @brief A project over a join output evaluates at the positions: no gather site, and the result
 *        of the gathered evaluation.
 */
TEST_F(QepIndirectConsumptionTest, ProjectReadsJoinOutputThroughPositions)
{
  auto const project = arithmetic_project();
  auto const source  = arithmetic_source();
  auto const [direct, direct_events]     = run_project(*project, gathered_columns(source));
  auto const [indirect, indirect_events] = run_project(*project, indirect_columns(source));
  ASSERT_NE(direct, nullptr);
  ASSERT_NE(indirect, nullptr);
  expect_tables_bitwise_equal(direct->view(), indirect->view());
  int64_column_wrapper const expected_sum{{41, 0, 0, 11, 31}, {1, 0, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(indirect->get_column(0).view(), expected_sum);
  if (!gqe::utility::evidence_enabled()) { return; }
  EXPECT_FALSE(opens_op_range(indirect_events, project_label, "gather"));
  EXPECT_TRUE(has_mark(indirect_events,
                       "gqe_evidence:op_outcome:" + std::string{project_label} + ":",
                       ":gather:indirect"));
}

/**
 * @brief A bounded hash aggregate reads its indirect key and value columns through the
 *        positions: no gather site, and the result over the gathered columns, bit for bit.
 *
 * The DOUBLE values are not exactly summable in every order (`0.1 + 0.2 != 0.3`), and the 32 rows
 * fit one warp, whose reduction order is fixed by the lane of each row. The sums are therefore
 * bitwise the same exactly when row `i` is handled by the same lane as over the gathered columns.
 */
TEST_F(QepIndirectConsumptionTest, AggregateReadsJoinOutputThroughPositions)
{
  std::vector<int64_t> keys;
  std::vector<double> values;
  std::vector<bool> key_valid;
  std::vector<bool> value_valid;
  for (int row = 0; row < 16; ++row) {
    keys.push_back(row % 3);
    values.push_back(row % 2 == 0 ? 0.1 * (row + 1) : 1e16 / (row + 1));
    key_valid.push_back(row != 5);
    value_valid.push_back(row != 7);
  }
  std::vector<int32_t> positions;
  for (int row = 0; row < 32; ++row) {
    positions.push_back((row * 7 + 3) % 16);
  }
  auto const source =
    make_source({owned(int64_column_wrapper(keys.begin(), keys.end(), key_valid.begin()).release()),
                 owned(double_column_wrapper(values.begin(), values.end(), value_valid.begin())
                         .release())},
                make_positions(positions));
  qep::bounded_hash_aggregate_build_task const build{
    0,
    {cudf::aggregation::SUM, 1, std::nullopt, gqe::nullability::nullable},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::FLOAT64}},
    8};

  std::vector<qep::state_container> direct_chunks{gathered_columns(source)};
  std::vector<qep::state_container> indirect_chunks{indirect_columns(source)};
  auto const [direct, direct_events]     = run_aggregate(build, direct_chunks);
  auto const [indirect, indirect_events] = run_aggregate(build, indirect_chunks);
  ASSERT_NE(direct, nullptr);
  ASSERT_NE(indirect, nullptr);
  expect_tables_bitwise_equal(direct->view(), indirect->view());
  if (!gqe::utility::evidence_enabled()) { return; }
  EXPECT_FALSE(opens_op_range(indirect_events, aggregate_label, "gather"));
  EXPECT_TRUE(opens_op_range(direct_events, aggregate_label, "groupby"));
}

}  // namespace
