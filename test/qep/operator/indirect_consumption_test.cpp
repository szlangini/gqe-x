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

#include "../../../src/executor/masked_ast.hpp"

#include <gqe/context_reference.hpp>
#include <gqe/device_properties.hpp>
#include <gqe/executor/eval.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/is_null.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/qep/operator/bounded_hash_aggregate.hpp>
#include <gqe/qep/operator/project.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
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
#include <tuple>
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

/** @brief The index of the first event of `kind` with `prefix` and `suffix`, or -1. */
[[nodiscard]] std::ptrdiff_t first_event(
  std::vector<std::pair<evidence_event, std::string>> const& events,
  evidence_event kind,
  std::string_view prefix,
  std::string_view suffix)
{
  for (std::size_t index = 0; index < events.size(); ++index) {
    auto const& [event, message] = events[index];
    if (event == kind && message.starts_with(prefix) && message.ends_with(suffix)) {
      return static_cast<std::ptrdiff_t>(index);
    }
  }
  return -1;
}

/** @brief The number of events of `kind` with `prefix` and `suffix`. */
[[nodiscard]] std::size_t count_events(
  std::vector<std::pair<evidence_event, std::string>> const& events,
  evidence_event kind,
  std::string_view prefix,
  std::string_view suffix)
{
  std::size_t count = 0;
  for (auto const& [event, message] : events) {
    if (event == kind && message.starts_with(prefix) && message.ends_with(suffix)) { ++count; }
  }
  return count;
}

/**
 * @brief Whether task `label` has a gather site: an opened `gather` range, or a `gather` outcome
 *        other than `indirect` (an empty position list gathers nothing: `skipped_empty`).
 */
[[nodiscard]] bool has_gather_site(
  std::vector<std::pair<evidence_event, std::string>> const& events, std::string_view label)
{
  if (opens_op_range(events, label, "gather")) { return true; }
  auto const prefix = "gqe_evidence:op_outcome:" + std::string{label} + ":";
  for (auto const& [event, message] : events) {
    if (event == evidence_event::mark && message.starts_with(prefix) &&
        message.find(":gather:") != std::string::npos && !message.ends_with(":gather:indirect")) {
      return true;
    }
  }
  return false;
}

/**
 * @brief Whether `events` contain any evidence of the CP9 B-G3 path: a null-count site, an
 *        `indirect_projection` expression range or outcome, an `indirect_ast` or
 *        `insert_indirect` dispatch, or the `gather:indirect` outcome.
 */
[[nodiscard]] bool has_indirect_evidence(
  std::vector<std::pair<evidence_event, std::string>> const& events)
{
  for (auto const& [event, message] : events) {
    for (std::string_view const needle : {"indirect_null_count",
                                          "indirect_projection",
                                          "indirect_ast",
                                          "insert_indirect",
                                          ":gather:indirect"}) {
      if (message.find(needle) != std::string::npos) { return true; }
    }
  }
  return false;
}

/**
 * @brief `events` with every digit replaced by `N`: ordinals and dispatch ids drawn from
 *        query-wide counters differ between two runs, the sequence does not.
 */
[[nodiscard]] std::vector<std::pair<evidence_event, std::string>> without_numbers(
  std::vector<std::pair<evidence_event, std::string>> events)
{
  for (auto& [event, message] : events) {
    for (auto& character : message) {
      if (character >= '0' && character <= '9') { character = 'N'; }
    }
  }
  return events;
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
    if (auto const view = qep::to_table_view(*output); view.has_value()) {
      return {std::make_unique<cudf::table>(*view), std::move(events)};
    }
    // A masked input keeps its valid mask in the output: compare the mask as the first column.
    auto const masked = qep::masked_table_view::try_from(*output);
    EXPECT_TRUE(masked.has_value()) << "the computed outputs are direct columns";
    if (!masked.has_value()) { return {nullptr, std::move(events)}; }
    std::vector<cudf::column_view> columns{masked->mask};
    columns.insert(columns.end(), masked->columns.begin(), masked->columns.end());
    return {std::make_unique<cudf::table>(cudf::table_view{columns}), std::move(events)};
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
 * fit one warp. For the ordinary keys 0, 1 and 2 the warp reduction fixes the order by the lane of
 * each row, so a changed row-to-lane mapping would very likely change the sums. The NULL-key group
 * goes through per-row atomics instead; it holds source row 5 twice (rows 14 and 30), whose sum
 * does not depend on the order. One run shows equality, not an order guarantee; cross-warp atomic
 * order is not covered (PERF-CP9-FUSION.md §11.3).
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

// ----- Equivalence with `use_indirect_consumption` on and off -----

/** @brief Pseudo-random positions into `rows` source rows, with repeats and no order. */
[[nodiscard]] std::vector<int32_t> scattered_positions(std::size_t count, int32_t rows)
{
  std::vector<int32_t> positions;
  positions.reserve(count);
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (std::size_t i = 0; i < count; ++i) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    positions.push_back(static_cast<int32_t>(state % static_cast<std::uint64_t>(rows)));
  }
  return positions;
}

class QepIndirectConsumptionSwitchTest : public QepIndirectConsumptionTest {
 protected:
  ~QepIndirectConsumptionSwitchTest() override
  {
    get_query_ctx()->parameters.use_indirect_consumption = true;
  }

  /**
   * @brief Run `project` over `input` with the switch off and on, expect the same output, and
   *        return the events of the run with the switch on.
   */
  std::vector<std::pair<evidence_event, std::string>> expect_project_switch_equivalence(
    qep::project_task const& project, qep::state_container const& input)
  {
    get_query_ctx()->parameters.use_indirect_consumption = false;
    auto [off, off_events] = run_project(project, input);
    get_query_ctx()->parameters.use_indirect_consumption = true;
    auto [on, on_events] = run_project(project, input);
    EXPECT_NE(off, nullptr);
    EXPECT_NE(on, nullptr);
    if (off != nullptr && on != nullptr) { expect_tables_bitwise_equal(off->view(), on->view()); }
    if (gqe::utility::evidence_enabled()) {
      // Codex r1 item 2: the switch off is today's path. Every input here has indirect operands,
      // so it gathers, and it shows nothing of the indirect path.
      EXPECT_TRUE(has_gather_site(off_events, project_label));
      EXPECT_FALSE(has_indirect_evidence(off_events));
    }
    return std::move(on_events);
  }

  /**
   * @brief As `expect_project_switch_equivalence`, for a bounded hash aggregate.
   *
   * @param reads_indirect Whether the aggregate reads an indirect column: its key, value or
   * argument column. The build materializes only those (`_materialized_indices`), so COUNT_ALL
   * over a direct key reads no indirect column and has no gather site in either mode.
   */
  std::vector<std::pair<evidence_event, std::string>> expect_aggregate_switch_equivalence(
    qep::bounded_hash_aggregate_build_task const& build,
    std::span<qep::state_container const> chunks,
    bool reads_indirect = true)
  {
    get_query_ctx()->parameters.use_indirect_consumption = false;
    auto [off, off_events] = run_aggregate(build, chunks);
    get_query_ctx()->parameters.use_indirect_consumption = true;
    auto [on, on_events] = run_aggregate(build, chunks);
    EXPECT_NE(off, nullptr);
    EXPECT_NE(on, nullptr);
    if (off != nullptr && on != nullptr) { expect_tables_bitwise_equal(off->view(), on->view()); }
    if (gqe::utility::evidence_enabled()) {
      // Codex r1 item 2: as for the project, the switch off gathers every indirect column it reads
      // and never inserts indirectly.
      EXPECT_EQ(has_gather_site(off_events, aggregate_label), reads_indirect);
      EXPECT_FALSE(has_indirect_evidence(off_events));
      if (!reads_indirect) {
        // Nothing to read through positions: the switch on keeps the direct insert, too.
        EXPECT_FALSE(has_gather_site(on_events, aggregate_label));
        EXPECT_FALSE(has_indirect_evidence(on_events));
      }
    }
    return std::move(on_events);
  }
};

/** @brief `use_indirect_consumption` is on by default. */
TEST(QepIndirectConsumptionParameterTest, IndirectConsumptionIsOnByDefault)
{
  EXPECT_TRUE(gqe::make_optimization_parameters(/*only_defaults=*/true).use_indirect_consumption);
}

/** @brief Nulls in every operand, repeated and unsorted positions; the switch only drops gathers. */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectMatchesWithNullsAndRepeats)
{
  auto const project = arithmetic_project();
  auto const events  = expect_project_switch_equivalence(*project, indirect_columns(arithmetic_source()));
  if (!gqe::utility::evidence_enabled()) { return; }
  EXPECT_FALSE(opens_op_range(events, project_label, "gather"));
  // One null-count site per operand. Both have nulls, so both count.
  EXPECT_TRUE(opens_op_range(events, project_label, "other:indirect_null_count"));
  EXPECT_TRUE(has_mark(events, "gqe_evidence:expr_dispatch:", ":indirect_ast"));
}

/**
 * @brief A source column whose nulls the positions skip gives a non-nullable result, as the
 *        gathered column without nulls does; one with nulls the positions hit gives a nullable one.
 */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectKeepsTheGatheredNullability)
{
  auto const project = arithmetic_project();
  for (auto const& rows : {std::vector<int32_t>{0, 2, 3, 0}, std::vector<int32_t>{1, 2}}) {
    auto const source =
      make_source({owned(int64_column_wrapper{{10, 20, 30, 40}, {1, 0, 1, 1}}.release()),
                   owned(double_column_wrapper{{0.5, 1.5, 2.5, 3.5}, {1, 1, 0, 1}}.release())},
                  make_positions(rows));
    std::ignore = expect_project_switch_equivalence(*project, indirect_columns(source));
  }
}

/** @brief Strings: an AST comparison of a string operand, next to a DOUBLE operand. */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectMatchesWithStringOperands)
{
  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(std::make_unique<gqe::equal_expression>(
    col(0), std::make_shared<gqe::literal_expression<std::string>>("bb")));
  expressions.push_back(std::make_unique<gqe::add_expression>(
    col(1), std::make_shared<gqe::literal_expression<double>>(0.1)));
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(0));
  qep::project_task const project{std::move(expressions)};
  auto const source = make_source(
    {owned(string_column_wrapper{{"a", "bb", "", "bb", "ccc"}, {true, true, true, false, true}}
             .release()),
     owned(double_column_wrapper{{0.2, 0.7, 1e300, -0.0, 3.0}, {1, 1, 1, 1, 0}}.release())},
    make_positions({4, 3, 1, 1, 0, 2}));
  auto const input = indirect_columns(source);
  get_query_ctx()->parameters.use_indirect_consumption = false;
  auto off = project.next(input, ctx_ref);
  get_query_ctx()->parameters.use_indirect_consumption = true;
  auto on = project.next(input, ctx_ref);
  ASSERT_TRUE(off.has_value() && on.has_value());
  ASSERT_EQ(off->size(), 3u);
  ASSERT_EQ(on->size(), 3u);
  // The pass-through column is the input's indirect state in both runs.
  EXPECT_EQ((*off)[2], input[0]);
  EXPECT_EQ((*on)[2], input[0]);
  qep::state_container const off_computed{(*off)[0], (*off)[1]};
  qep::state_container const on_computed{(*on)[0], (*on)[1]};
  auto const off_view = qep::to_table_view(off_computed);
  auto const on_view  = qep::to_table_view(on_computed);
  ASSERT_TRUE(off_view.has_value() && on_view.has_value());
  expect_tables_bitwise_equal(*off_view, *on_view);
}

/** @brief Negative positions read from the end of the source, as `cudf::gather` resolves them. */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectMatchesWithNegativePositions)
{
  auto const project = arithmetic_project();
  auto const source =
    make_source({owned(int64_column_wrapper{{10, 20, 30, 40}, {1, 0, 1, 1}}.release()),
                 owned(double_column_wrapper{{0.5, 1.5, 2.5, 3.5}, {1, 1, 0, 1}}.release())},
                make_positions({-1, 0, -4, -3, 2}));
  std::ignore = expect_project_switch_equivalence(*project, indirect_columns(source));
  auto const [direct, unused] = run_project(*project, gathered_columns(source));
  ASSERT_NE(direct, nullptr);
  int64_column_wrapper const expected_sum{{41, 11, 11, 0, 31}, {1, 1, 1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(direct->get_column(0).view(), expected_sum);
}

/** @brief A large position list over a nullable source: several blocks and grid strides. */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectMatchesWithALargePositionList)
{
  constexpr int32_t source_rows = 4099;
  std::vector<int64_t> a(source_rows);
  std::vector<double> b(source_rows);
  std::vector<bool> valid(source_rows);
  for (int32_t row = 0; row < source_rows; ++row) {
    a[row]     = row * 31 - 7000;
    b[row]     = 0.1 * row - 13.0;
    valid[row] = row % 11 != 0;
  }
  auto const source = make_source(
    {owned(int64_column_wrapper(a.begin(), a.end(), valid.begin()).release()),
     owned(double_column_wrapper(b.begin(), b.end()).release())},
    make_positions(scattered_positions(std::size_t{1} << 21, source_rows)));
  auto const project = arithmetic_project();
  std::ignore = expect_project_switch_equivalence(*project, indirect_columns(source));
}

/** @brief An empty position list keeps today's path, with the same empty output. */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectMatchesWithAnEmptyPositionList)
{
  auto const project = arithmetic_project();
  auto const source =
    make_source({owned(int64_column_wrapper{{10, 20}, {1, 0}}.release()),
                 owned(double_column_wrapper{0.5, 1.5}.release())},
                make_positions({}));
  std::ignore = expect_project_switch_equivalence(*project, indirect_columns(source));
}

/**
 * @brief Guards: an outer join's null extension (bounds-checked positions), operands of two
 *        gather sources and a masked input keep today's path, gather site included.
 */
TEST_F(QepIndirectConsumptionSwitchTest, ProjectGuardsKeepGathering)
{
  auto const project = arithmetic_project();
  auto expect_gathers = [](auto const& events) {
    if (!gqe::utility::evidence_enabled()) { return; }
    EXPECT_TRUE(opens_op_range(events, project_label, "gather"));
    EXPECT_FALSE(opens_op_range(events, project_label, "other:indirect_null_count"));
  };
  // LEFT join build side: out-of-bounds positions are nullified, which only a gather does.
  auto const nullified =
    make_source({owned(int64_column_wrapper{{10, 20, 30, 40}, {1, 0, 1, 1}}.release()),
                 owned(double_column_wrapper{0.5, 1.5, 2.5, 3.5}.release())},
                make_positions({3, 8, 0}),
                cudf::out_of_bounds_policy::NULLIFY);
  expect_gathers(expect_project_switch_equivalence(*project, indirect_columns(nullified)));

  // Probe and build columns of an inner join: two gather sources.
  auto const probe = make_source({owned(int64_column_wrapper{{10, 20, 30}, {1, 0, 1}}.release())},
                                 make_positions({2, 0, 1}));
  auto const build = make_source({owned(double_column_wrapper{0.5, 1.5}.release())},
                                 make_positions({1, 1, 0}));
  qep::state_container two_sources{qep::indirect_column_state::make(probe, 0),
                                   qep::indirect_column_state::make(build, 0)};
  expect_gathers(expect_project_switch_equivalence(*project, two_sources));

  // A filter mask over the join output: the masked projection runs as before.
  auto masked = indirect_columns(arithmetic_source());
  masked.insert(masked.begin(),
                qep::make_shared_state(
                  qep::state_kind::valid_mask{
                    cudf::test::fixed_width_column_wrapper<bool>{true, false, true, true, false}
                      .release()},
                  gqe::query_stream::default_stream()));
  auto const masked_events = expect_project_switch_equivalence(*project, masked);
  if (gqe::utility::evidence_enabled()) {
    EXPECT_FALSE(opens_op_range(masked_events, project_label, "other:indirect_null_count"));
  }
}

/** @brief Aggregates: the warp-ordered DOUBLE sum, a mask, and each kind's columns indirect. */
TEST_F(QepIndirectConsumptionSwitchTest, AggregateMatchesForEveryReadColumn)
{
  auto const int64_type   = cudf::data_type{cudf::type_id::INT64};
  auto const float64_type = cudf::data_type{cudf::type_id::FLOAT64};
  auto const source       = make_source(
    {owned(int64_column_wrapper{{1, 2, 1, 3, 2, 1, 4}, {1, 1, 1, 0, 1, 1, 1}}.release()),
     owned(double_column_wrapper{{0.1, 0.2, 0.3, 1e16, -1e16, 0.7, 2.5}, {1, 1, 0, 1, 1, 1, 1}}
             .release()),
     owned(int64_column_wrapper{{100, 200, 300, 400, 500, 600, 700}, {1, 1, 1, 1, 0, 1, 1}}
             .release())},
    make_positions({0, 4, 2, 1, 3, 5, 6, 0, -2, 4, 6, 1}));
  struct aggregate_case {
    cudf::aggregation::Kind kind;
    std::optional<cudf::size_type> value;  ///< Disengaged exactly for COUNT_ALL (task contract).
    std::optional<cudf::size_type> argument;
    std::vector<cudf::data_type> types;
  };
  std::vector<aggregate_case> const cases{
    {cudf::aggregation::SUM, 1, std::nullopt, {int64_type, float64_type}},
    {cudf::aggregation::MIN, 1, std::nullopt, {int64_type, float64_type}},
    {cudf::aggregation::MAX, 1, std::nullopt, {int64_type, float64_type}},
    {cudf::aggregation::COUNT_VALID, 1, std::nullopt, {int64_type, int64_type}},
    {cudf::aggregation::COUNT_ALL, std::nullopt, std::nullopt, {int64_type, int64_type}},
    {cudf::aggregation::ARGMIN, 1, 2, {int64_type, int64_type, float64_type}},
    {cudf::aggregation::ARGMAX, 1, 2, {int64_type, int64_type, float64_type}},
  };
  for (auto const& aggregate : cases) {
    SCOPED_TRACE(static_cast<int>(aggregate.kind));
    // ARGMIN/ARGMAX accumulate a 16-byte pair with a 128-bit CAS, which needs compute capability
    // 9.0, as in `bounded_hash_aggregate_task_test` (`supports_128_bit_cas`).
    bool const carries_payload =
      aggregate.kind == cudf::aggregation::ARGMIN || aggregate.kind == cudf::aggregation::ARGMAX;
    if (carries_payload && gqe::device_properties::instance()
                               .get<gqe::device_properties::computeCapabilityMajor>() < 9) {
      continue;
    }
    qep::bounded_hash_aggregate_build_task const build{
      0,
      {aggregate.kind, aggregate.value, aggregate.argument, gqe::nullability::nullable},
      aggregate.types,
      8};
    // Every column indirect.
    std::vector<qep::state_container> chunks{indirect_columns(source)};
    auto const events = expect_aggregate_switch_equivalence(build, chunks);
    if (gqe::utility::evidence_enabled()) {
      EXPECT_FALSE(opens_op_range(events, aggregate_label, "gather"));
      EXPECT_TRUE(has_mark(events, "gqe_evidence:op_dispatch:", ":insert_indirect"));
    }
    // A direct key next to indirect values, under a valid mask.
    auto mixed      = indirect_columns(source);
    mixed[0]        = gathered_columns(source)[0];
    auto mask       = cudf::test::fixed_width_column_wrapper<bool>{
      {true, true, false, true, true, true, false, true, true, true, true, true},
      {true, true, true, true, false, true, true, true, true, true, true, true}};
    mixed.insert(mixed.begin(),
                 qep::make_shared_state(qep::state_kind::valid_mask{mask.release()},
                                        gqe::query_stream::default_stream()));
    std::vector<qep::state_container> mixed_chunks{std::move(mixed)};
    // The key is direct here. Every kind but COUNT_ALL reads its indirect value column (and
    // ARGMIN/ARGMAX the indirect argument column); COUNT_ALL reads the key only.
    bool const mixed_reads_indirect = aggregate.value.has_value() || aggregate.argument.has_value();
    auto const mixed_events =
      expect_aggregate_switch_equivalence(build, mixed_chunks, mixed_reads_indirect);
    if (gqe::utility::evidence_enabled()) {
      EXPECT_FALSE(opens_op_range(mixed_events, aggregate_label, "gather"));
      EXPECT_EQ(has_mark(mixed_events, "gqe_evidence:op_dispatch:", ":insert_indirect"),
                mixed_reads_indirect);
    }
  }
}

/** @brief A large position list: many warps and blocks insert through the positions. */
TEST_F(QepIndirectConsumptionSwitchTest, AggregateMatchesWithALargePositionList)
{
  constexpr int32_t source_rows = 10007;
  std::vector<int64_t> keys(source_rows);
  std::vector<int64_t> values(source_rows);
  std::vector<bool> valid(source_rows);
  for (int32_t row = 0; row < source_rows; ++row) {
    keys[row]   = row % 97;
    values[row] = row * 3 - 5000;
    valid[row]  = row % 13 != 0;
  }
  auto const source = make_source(
    {owned(int64_column_wrapper(keys.begin(), keys.end()).release()),
     owned(int64_column_wrapper(values.begin(), values.end(), valid.begin()).release())},
    make_positions(scattered_positions(std::size_t{1} << 21, source_rows)));
  qep::bounded_hash_aggregate_build_task const build{
    0,
    {cudf::aggregation::SUM, 1, std::nullopt, gqe::nullability::nullable},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::INT64}},
    128};
  std::vector<qep::state_container> chunks{indirect_columns(source)};
  std::ignore = expect_aggregate_switch_equivalence(build, chunks);
}

/**
 * @brief Guards: a NOT NULL value column needs its NULL check over gathered rows, and a
 *        bounds-checked position list needs the gather's null extension; both gather as before.
 */
TEST_F(QepIndirectConsumptionSwitchTest, AggregateGuardsKeepGathering)
{
  auto const int64_type = cudf::data_type{cudf::type_id::INT64};
  auto const source =
    make_source({owned(int64_column_wrapper{1, 2, 1, 3}.release()),
                 owned(int64_column_wrapper{10, 20, 30, 40}.release())},
                make_positions({0, 3, 2, 2}));
  qep::bounded_hash_aggregate_build_task const not_null{
    0, {cudf::aggregation::SUM, 1, std::nullopt, gqe::nullability::not_null}, {int64_type, int64_type}, 8};
  std::vector<qep::state_container> chunks{indirect_columns(source)};
  auto const not_null_events = expect_aggregate_switch_equivalence(not_null, chunks);

  auto const nullified =
    make_source({owned(int64_column_wrapper{1, 2, 1, 3}.release()),
                 owned(int64_column_wrapper{10, 20, 30, 40}.release())},
                make_positions({0, 7, 2}),
                cudf::out_of_bounds_policy::NULLIFY);
  qep::bounded_hash_aggregate_build_task const nullable{
    0, {cudf::aggregation::SUM, 1, std::nullopt, gqe::nullability::nullable}, {int64_type, int64_type}, 8};
  std::vector<qep::state_container> nullified_chunks{indirect_columns(nullified)};
  auto const nullified_events = expect_aggregate_switch_equivalence(nullable, nullified_chunks);
  if (!gqe::utility::evidence_enabled()) { return; }
  EXPECT_TRUE(opens_op_range(not_null_events, aggregate_label, "gather"));
  EXPECT_TRUE(opens_op_range(nullified_events, aggregate_label, "gather"));
}

// ----- Evidence sequences of the three outcomes (Codex r1 item 3, PERF-CP9-FUSION.md §12) -----

/**
 * @brief Static rejection: a root that does not lower to one AST task (a CASE, rejected on the
 *        host before any evaluator; a mixed-type sum, rejected by the evaluator's type rules)
 *        leaves today's sequence unchanged: the same events as with the switch off.
 */
TEST_F(QepIndirectConsumptionSwitchTest, StaticRejectionKeepsTodaysSequence)
{
  auto const source = arithmetic_source();
  std::shared_ptr<gqe::expression> const case_root = std::make_shared<gqe::if_then_else_expression>(
    std::make_shared<gqe::greater_expression>(
      col(0), std::make_shared<gqe::literal_expression<int64_t>>(15)),
    col(1),
    std::make_shared<gqe::multiply_expression>(
      col(1), std::make_shared<gqe::literal_expression<double>>(2.0)));
  std::shared_ptr<gqe::expression> const mixed_root =
    std::make_shared<gqe::add_expression>(col(0), col(1));
  EXPECT_FALSE(gqe::expression_evaluator::may_evaluate_as_one_ast(*case_root));
  EXPECT_TRUE(gqe::expression_evaluator::may_evaluate_as_one_ast(*mixed_root));
  for (auto const& root : {case_root, mixed_root}) {
    SCOPED_TRACE(root->to_string());
    std::vector<std::unique_ptr<gqe::expression>> expressions;
    expressions.push_back(std::make_unique<gqe::add_expression>(
      col(0), std::make_shared<gqe::literal_expression<int64_t>>(1)));
    expressions.push_back(root->clone());
    qep::project_task const project{std::move(expressions)};
    auto const input = indirect_columns(source);
    get_query_ctx()->parameters.use_indirect_consumption = false;
    auto [off, off_events] = run_project(project, input);
    get_query_ctx()->parameters.use_indirect_consumption = true;
    auto [on, on_events] = run_project(project, input);
    ASSERT_NE(off, nullptr);
    ASSERT_NE(on, nullptr);
    expect_tables_bitwise_equal(off->view(), on->view());
    if (!gqe::utility::evidence_enabled()) { continue; }
    EXPECT_TRUE(has_gather_site(on_events, project_label));
    EXPECT_FALSE(has_indirect_evidence(on_events));
    EXPECT_EQ(without_numbers(off_events), without_numbers(on_events));
  }
}

/**
 * @brief Runtime decline: the root passes every static check, and the indirect evaluation
 *        declines inside its range. Then the operands' one gather site runs and the root is
 *        evaluated over the gathered columns, as today.
 *
 * `FLOAT32 + FLOAT32` is declared FLOAT64 (`arithmetic_output_type`), while cuDF's AST computes
 * it in FLOAT32 (`decltype(a + b)`), so the parser's output type differs from the declared one
 * and `try_compute_ast_column_indirect` declines. The gathered AST evaluation keeps cuDF's FLOAT32
 * result, today's behavior; this test only needs the two runs to agree.
 */
TEST_F(QepIndirectConsumptionSwitchTest, RuntimeDeclineGathersAfterTheIndirectRange)
{
  using float_column_wrapper = cudf::test::fixed_width_column_wrapper<float>;
  auto const source =
    make_source({owned(float_column_wrapper{{0.5f, 1.25f, 2.0f, -3.0f}, {1, 0, 1, 1}}.release())},
                make_positions({3, 1, 0, 2, 0}));
  auto const root = std::make_shared<gqe::add_expression>(col(0), col(0));
  EXPECT_TRUE(gqe::expression_evaluator::may_evaluate_as_one_ast(*root));
  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(root->clone());
  qep::project_task const project{std::move(expressions)};
  auto const events = expect_project_switch_equivalence(project, indirect_columns(source));
  if (!gqe::utility::evidence_enabled()) { return; }
  auto const label     = std::string{project_label};
  auto const op_range  = "gqe_op:" + label + ":";
  auto const inventory = first_event(
    events, evidence_event::mark, "gqe_evidence:op_inventory:" + label + ":", ":2");
  auto const null_count =
    first_event(events, evidence_event::range_open, op_range, ":other:indirect_null_count");
  auto const indirect_range = first_event(
    events, evidence_event::range_open, "gqe_expr:" + label + ":", ":indirect_projection");
  auto const declined = first_event(events,
                                    evidence_event::mark,
                                    "gqe_evidence:expr_outcome:" + label + ":",
                                    ":indirect_projection:declined");
  auto const plan = first_event(
    events, evidence_event::mark, "gqe_evidence:expr_plan:" + label + ":", ":1:indirect_ast");
  auto const no_dispatches = first_event(
    events, evidence_event::mark, "gqe_evidence:expr_dispatches:" + label + ":", ":0");
  auto const gather = first_event(events, evidence_event::range_open, op_range, ":gather");
  EXPECT_GE(inventory, 0);
  EXPECT_LT(inventory, null_count);
  EXPECT_LT(null_count, indirect_range);
  EXPECT_LT(indirect_range, plan);
  EXPECT_LT(plan, declined);
  EXPECT_LT(declined, no_dispatches);
  EXPECT_LT(no_dispatches, gather);
  EXPECT_EQ(count_events(events, evidence_event::range_open, op_range, ":gather"), 1u);
  EXPECT_FALSE(has_mark(events, "gqe_evidence:expr_dispatch:", ":indirect_ast"));
  EXPECT_FALSE(has_mark(events, "gqe_evidence:op_outcome:" + label + ":", ":gather:indirect"));
}

/**
 * @brief Success: the inventory counts one null-count site per operand and the gather site; the
 *        null-count sites come first, then one `indirect_projection` range with one `indirect_ast`
 *        dispatch per root, and last the gather site's outcome `gather:indirect`.
 */
TEST_F(QepIndirectConsumptionSwitchTest, SuccessEndsWithTheIndirectGatherOutcome)
{
  auto const project = arithmetic_project();
  auto const events  = expect_project_switch_equivalence(*project, indirect_columns(arithmetic_source()));
  if (!gqe::utility::evidence_enabled()) { return; }
  auto const label    = std::string{project_label};
  auto const op_range = "gqe_op:" + label + ":";
  auto const expr_range = "gqe_expr:" + label + ":";
  auto const inventory = first_event(
    events, evidence_event::mark, "gqe_evidence:op_inventory:" + label + ":", ":3");
  auto const first_range =
    first_event(events, evidence_event::range_open, expr_range, ":indirect_projection");
  auto const outcome = first_event(
    events, evidence_event::mark, "gqe_evidence:op_outcome:" + label + ":", ":gather:indirect");
  EXPECT_GE(inventory, 0);
  EXPECT_EQ(
    count_events(events, evidence_event::range_open, op_range, ":other:indirect_null_count"), 2u);
  for (std::size_t index = 0; index < events.size(); ++index) {
    auto const& [event, message] = events[index];
    if (event == evidence_event::range_open && message.starts_with(op_range) &&
        message.ends_with(":other:indirect_null_count")) {
      EXPECT_GT(static_cast<std::ptrdiff_t>(index), inventory);
      EXPECT_LT(static_cast<std::ptrdiff_t>(index), first_range);
    }
    if (event == evidence_event::range_open && message.starts_with(expr_range) &&
        message.ends_with(":indirect_projection")) {
      EXPECT_LT(static_cast<std::ptrdiff_t>(index), outcome);
    }
  }
  EXPECT_EQ(count_events(events, evidence_event::range_open, expr_range, ":indirect_projection"),
            3u);
  EXPECT_EQ(count_events(events, evidence_event::mark, "gqe_evidence:expr_dispatch:", ":indirect_ast"),
            3u);
  EXPECT_FALSE(has_gather_site(events, project_label));
  EXPECT_FALSE(has_mark(events, "gqe_evidence:expr_outcome:" + label + ":", ":declined"));
}

// ----- Host-only eligibility (Codex r1 item 1) -----

/** @brief The host pre-check rejects exactly the roots that never lower to one AST task. */
TEST(QepIndirectConsumptionEligibilityTest, HostPreCheckRejectsRootsWithoutOneAst)
{
  using gqe::expression_evaluator;
  auto const literal = [](int64_t value) {
    return std::make_shared<gqe::literal_expression<int64_t>>(value);
  };
  EXPECT_FALSE(expression_evaluator::may_evaluate_as_one_ast(*col(0)));
  EXPECT_TRUE(expression_evaluator::may_evaluate_as_one_ast(
    gqe::add_expression(col(0), literal(1))));
  EXPECT_TRUE(expression_evaluator::may_evaluate_as_one_ast(gqe::is_null_expression(col(0))));
  EXPECT_FALSE(expression_evaluator::may_evaluate_as_one_ast(
    gqe::if_then_else_expression(gqe::is_null_expression(col(0)).clone(), col(1), col(1))));
  EXPECT_FALSE(expression_evaluator::may_evaluate_as_one_ast(
    gqe::add_expression(std::make_shared<gqe::ln_expression>(col(1)), col(1))));
  // An OR of equalities is one AST below `in_list_min_options` (16) options and a set-membership
  // task from there on.
  auto const or_of_equalities = [&](int options) {
    std::shared_ptr<gqe::expression> tree =
      std::make_shared<gqe::equal_expression>(col(0), literal(0));
    for (int option = 1; option < options; ++option) {
      tree = std::make_shared<gqe::logical_or_expression>(
        tree, std::make_shared<gqe::equal_expression>(col(0), literal(option)));
    }
    return tree;
  };
  EXPECT_TRUE(expression_evaluator::may_evaluate_as_one_ast(*or_of_equalities(15)));
  EXPECT_FALSE(expression_evaluator::may_evaluate_as_one_ast(*or_of_equalities(16)));
}

// ----- EMPTY columns (Codex r1 item 4) -----

/**
 * @brief A `type_id::EMPTY` column has every row null and no null mask. The indirect null count
 *        counts every position without reading a mask; the gathered nullability view keeps the
 *        column's null count, which cuDF fixes to its size.
 */
TEST_F(QepIndirectConsumptionTest, NullCountOfAnEmptyTypeColumnIsEveryPosition)
{
  cudf::column_view const empty{cudf::data_type{cudf::type_id::EMPTY}, 4, nullptr, nullptr, 0};
  ASSERT_EQ(empty.null_count(), 4);
  ASSERT_EQ(empty.null_mask(), nullptr);
  int32_column_wrapper const positions{3, 0, -1, 2, 2, -4};
  auto const stream = gqe::query_stream::default_stream().ref();
  EXPECT_EQ(gqe::detail::count_nulls_at_positions(empty, positions, stream), 6);
  int32_column_wrapper const no_positions{};
  EXPECT_EQ(gqe::detail::count_nulls_at_positions(empty, no_positions, stream), 0);
  auto const view = gqe::make_gathered_nullability_view(empty, positions, stream);
  EXPECT_EQ(view.type().id(), cudf::type_id::EMPTY);
  EXPECT_EQ(view.null_count(), 4);
}

}  // namespace
