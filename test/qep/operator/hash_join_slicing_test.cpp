/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * F41 (Prod-DS query_87): an equi-join with a residual whose candidate pairs exceed
 * cudf::size_type in one probe batch. The tasks come from QEP lowering of a physical broadcast
 * join, so the test exercises the probe and residual tasks the engine runs, with default
 * optimization parameters. Before F41 the probe wrapped all 2^31 + 2^16 candidate pairs in one
 * cudf::column and failed ("The device_uvector size exceeds the column size limit") before the
 * residual kept 15 of them.
 *
 * GPU: the base allocates about 17 GiB of match positions before it fails; the fixed probe holds
 * at most `join_probe_max_pairs` (2^28) candidates, about 6 GiB with the residual operands.
 */

#include "../../utility.hpp"
#include "join_task_test_util.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/qep/operator/filter_join_indices.hpp>
#include <gqe/qep/operator/hash_join.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/query_execution_plan.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gqe_test {
namespace {

namespace physical = gqe::physical;
namespace qep      = gqe::qep;

/** @brief Minimal table provider; lowering only needs the table to exist. */
class single_table_provider : public gqe::storage::table_provider {
 public:
  [[nodiscard]] std::shared_ptr<gqe::storage::table> get_table(std::string_view) const override
  {
    return _table;
  }

 private:
  std::shared_ptr<gqe::storage::table> _table = std::make_shared<gqe::storage::parquet_table>(
    std::vector<std::string>{"unused.parquet"});
};

std::shared_ptr<physical::read_relation> make_read()
{
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  return std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::string>{"k", "v"},
    "t",
    nullptr,
    std::vector<cudf::data_type>{int64, int64});
}

template <typename TaskType>
TaskType const* single_task(qep::query_execution_plan const& plan)
{
  TaskType const* found = nullptr;
  for (auto const* task : plan.tasks()) {
    if (auto const* typed = dynamic_cast<TaskType const*>(task); typed != nullptr) {
      EXPECT_EQ(found, nullptr) << "more than one task of the requested type";
      found = typed;
    }
  }
  return found;
}

// 2^16 build rows and 2^15 + 1 probe rows share one key: 2^31 + 2^16 candidate pairs.
constexpr int64_t build_rows = int64_t{1} << 16;
constexpr int64_t probe_rows = (int64_t{1} << 15) + 1;
// probe.v < build.v keeps 5 + 4 + 3 + 2 + 1 = 15 pairs (probe rows 0 to 4).
constexpr int64_t probe_first_value = build_rows - 6;

gqe::qep::state_container key_value_columns(int64_t rows, int64_t first_value)
{
  std::vector<int64_t> keys(static_cast<std::size_t>(rows), 0);
  std::vector<int64_t> values(static_cast<std::size_t>(rows));
  for (int64_t i = 0; i < rows; ++i) {
    values[static_cast<std::size_t>(i)] = first_value + i;
  }
  return two_int64_columns(keys, values);
}

/**
 * @brief Whether a probe output is sliced: its last slot is task-private state (r1: the
 * residual-applied marker after the filtered columns; r2: the deferred slices), where an unsliced
 * probe output ends with a candidate column. Portable across both versions.
 */
bool is_sliced_probe_output(gqe::qep::state_container const& output)
{
  return !output.empty() && output.back() != nullptr &&
         std::holds_alternative<gqe::qep::state_kind::task_private>(*output.back());
}

using evidence_event = gqe::utility::detail::evidence_event;
using event_list     = std::vector<std::pair<evidence_event, std::string>>;

event_list& recorded_events()
{
  static event_list events;
  return events;
}

void record_event(evidence_event event, std::string_view message) noexcept
{
  try {
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief The evidence events of `run` inside one `evidence_task_call` (label, phase `next`). */
template <typename Run>
event_list call_events(std::string_view label, std::string_view type, Run&& run)
{
  recorded_events().clear();
  gqe::utility::detail::set_evidence_sink(&record_event);
  try {
    gqe::utility::evidence_task_call const call{label, "next", type};
    run();
  } catch (...) {
    gqe::utility::detail::set_evidence_sink(nullptr);
    throw;
  }
  gqe::utility::detail::set_evidence_sink(nullptr);
  return std::exchange(recorded_events(), {});
}

std::vector<std::string> split_fields(std::string const& text)
{
  std::vector<std::string> fields;
  for (std::size_t start = 0;;) {
    auto const end = text.find(':', start);
    fields.push_back(text.substr(start, end == std::string::npos ? end : end - start));
    if (end == std::string::npos) { return fields; }
    start = end + 1;
  }
}

/**
 * @brief Checks the evidence contract of one task call and returns its trace.
 *
 * One `gqe_task` range holds every event; one `op_inventory` comes before every site; the sites
 * (`gqe_op` ranges and numbered `op_outcome` marks) take the ordinals 0 to the declared count minus
 * one in order; ranges are balanced; and no `gqe_op` or `gqe_join_pred` range opens while another
 * one is open (the verifier attributes every launch to exactly one such range). The trace lists
 * `op:<kind>`, `skip:<kind>:<reason>`, `pred:<site>`, and the other `gqe_evidence` marks without
 * their label (`<category>:<fields after the label>`), in event order.
 */
std::vector<std::string> checked_trace(event_list const& events, std::string const& label)
{
  std::vector<std::string> trace;
  if (events.empty()) {
    ADD_FAILURE() << "no evidence events";
    return trace;
  }
  EXPECT_EQ(events.front().first, evidence_event::range_open);
  EXPECT_TRUE(events.front().second.starts_with("gqe_task:" + label + ":next:"))
    << events.front().second;
  std::vector<std::string> open;
  std::size_t inventories = 0;
  std::optional<std::size_t> declared;
  std::size_t next_site = 0;
  auto const is_site_range = [](std::string const& message) {
    return message.starts_with("gqe_op:") || message.starts_with("gqe_join_pred:");
  };
  for (std::size_t i = 0; i < events.size(); ++i) {
    auto const& [event, message] = events[i];
    if (event == evidence_event::range_close) {
      if (open.empty()) {
        ADD_FAILURE() << "a close without an open range";
        continue;
      }
      open.pop_back();
      if (open.empty()) { EXPECT_EQ(i + 1, events.size()) << "events after the task range"; }
      continue;
    }
    if (i > 0 && open.empty()) { ADD_FAILURE() << message << " outside the task range"; }
    auto const fields = split_fields(message);
    if (event == evidence_event::range_open) {
      if (i > 0 && is_site_range(message)) {
        EXPECT_FALSE(std::ranges::any_of(open, is_site_range))
          << message << " opens inside " << open.back();
      }
      if (fields[0] == "gqe_op" && fields.size() >= 4) {
        EXPECT_EQ(fields[1], label) << message;
        EXPECT_EQ(fields[2], std::to_string(next_site)) << message;
        ++next_site;
        trace.push_back("op:" + fields[3]);
      } else if (fields[0] == "gqe_join_pred" && fields.size() >= 3) {
        EXPECT_EQ(fields[1], label) << message;
        trace.push_back("pred:" + fields[2]);
      }
      open.push_back(message);
      continue;
    }
    if (fields.size() < 3 || fields[0] != "gqe_evidence") { continue; }
    if (fields[1] == "op_inventory") {
      ++inventories;
      EXPECT_EQ(fields[2], label) << message;
      EXPECT_EQ(next_site, 0u) << "a site before the inventory";
      if (fields.size() == 4) { declared = std::stoul(fields[3]); }
      continue;
    }
    if (fields[1] == "op_outcome" && fields.size() >= 6 && fields[3] != "-") {
      EXPECT_EQ(fields[2], label) << message;
      EXPECT_EQ(fields[3], std::to_string(next_site)) << message;
      ++next_site;
      trace.push_back("skip:" + fields[4] + ":" + fields[5]);
      continue;
    }
    if (fields[1] == "op_dispatch" || fields[1] == "op_dispatches" || fields[1] == "op_part" ||
        fields[1] == "expr_inventory") {
      continue;
    }
    // Other marks: category, then the fields after the task label (if the label comes next).
    std::string entry = fields[1];
    for (std::size_t j = 2; j < fields.size(); ++j) {
      if (j == 2 && fields[j] == label) { continue; }
      entry += ":" + fields[j];
    }
    trace.push_back(entry);
  }
  EXPECT_EQ(inventories, 1u);
  EXPECT_EQ(declared, std::optional<std::size_t>{next_site}) << "every declared site is accounted";
  EXPECT_TRUE(open.empty()) << "unclosed ranges";
  return trace;
}

}  // namespace

class QepHashJoinSlicingTest : public QepJoinTaskTestBase {
 protected:
  /**
   * @brief Lower `t AS l <join_type> JOIN t AS r ON l.k = r.k AND l.v < r.v` (projecting l.v, r.v)
   * and run its build, probe and residual tasks on the inputs above.
   */
  gqe::qep::state_container run_join(gqe::join_type_type join_type)
  {
    bool residual_in_probe = false;
    return run_join(join_type,
                    key_value_columns(build_rows, 0),
                    key_value_columns(probe_rows, probe_first_value),
                    gqe::make_optimization_parameters(/*only_defaults=*/true).join_probe_max_pairs,
                    residual_in_probe);
  }

  /**
   * @brief As above, over `build_input` and `probe_input` with the bound `max_pairs`.
   * `residual_in_probe` tells whether the probe applied the residual (sliced).
   */
  gqe::qep::state_container run_join(gqe::join_type_type join_type,
                                     gqe::qep::state_container const& build_input,
                                     gqe::qep::state_container const& probe_input,
                                     std::size_t max_pairs,
                                     bool& residual_in_probe,
                                     std::vector<cudf::size_type> projection = {1, 3},
                                     event_list* probe_events                = nullptr,
                                     event_list* filter_events               = nullptr)
  {
    auto condition = std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::equal_expression>(
        std::make_shared<gqe::column_reference_expression>(0),
        std::make_shared<gqe::column_reference_expression>(2)),
      std::make_shared<gqe::less_expression>(
        std::make_shared<gqe::column_reference_expression>(1),
        std::make_shared<gqe::column_reference_expression>(3)));
    physical::broadcast_join_relation join{make_read(),
                                           make_read(),
                                           {},
                                           join_type,
                                           std::move(condition),
                                           std::move(projection),
                                           physical::broadcast_policy::right,
                                           gqe::unique_keys_policy::none,
                                           /*perfect_hashing=*/false};
    single_table_provider const provider;
    auto identified = make_borrowed_identified_plan(&join);
    auto parameters = gqe::make_optimization_parameters(/*only_defaults=*/true);
    parameters.join_probe_max_pairs = max_pairs;
    auto lowered = qep::physical_qep_transformation(identified, &provider, parameters);

    auto const* build_task = single_task<qep::hash_join_build_task>(lowered.plan);
    auto const* probe_task = single_task<qep::hash_join_probe_task>(lowered.plan);
    auto const* filter     = single_task<qep::filter_join_indices_task>(lowered.plan);
    if (build_task == nullptr || probe_task == nullptr || filter == nullptr) {
      ADD_FAILURE() << "the join did not lower to a hash probe with a residual filter";
      return {};
    }
    EXPECT_EQ(lowered.plan.predecessors(filter), std::vector<qep::task const*>{probe_task});

    auto build = fold(*build_task, {build_input});
    gqe::qep::state_container candidates;
    auto const run_probe = [&] { candidates = probe(*probe_task, build, probe_input); };
    if (probe_events != nullptr) {
      *probe_events = call_events("r0.join_probe#0", "hash_join_probe_task", run_probe);
    } else {
      run_probe();
    }
    residual_in_probe = is_sliced_probe_output(candidates);
    std::optional<gqe::qep::state_container> filtered;
    auto const run_filter = [&] { filtered = filter->next(candidates, ctx_ref); };
    if (filter_events != nullptr) {
      *filter_events = call_events("r0.filter#0", "filter_join_indices_task", run_filter);
    } else {
      run_filter();
    }
    candidates.clear();
    if (!filtered.has_value()) {
      ADD_FAILURE() << "the residual filter returned no result";
      return {};
    }
    if (gqe::qep::try_row_count(*filtered).has_value()) { return std::move(*filtered); }
    return gather(*filtered);
  }

  /** @brief The 15 pairs (probe.v, build.v) the residual keeps. */
  static std::pair<std::vector<int64_t>, std::vector<int64_t>> kept_pairs()
  {
    std::vector<int64_t> probe_values;
    std::vector<int64_t> build_values;
    for (int64_t row = 0; row < 5; ++row) {
      for (int64_t build_value = probe_first_value + row + 1; build_value < build_rows;
           ++build_value) {
        probe_values.push_back(probe_first_value + row);
        build_values.push_back(build_value);
      }
    }
    return {probe_values, build_values};
  }
};

TEST_F(QepHashJoinSlicingTest, InnerResidualJoinAboveSizeTypeCandidates)
{
  gqe::qep::state_container output;
  ASSERT_NO_THROW(output = run_join(gqe::join_type_type::inner));
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  auto const sorted         = cudf::sort(*table);
  auto const [probe, build] = kept_pairs();
  int64_column_wrapper expected_probe(probe.begin(), probe.end());
  int64_column_wrapper expected_build(build.begin(), build.end());
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted->view(), cudf::table_view({expected_probe, expected_build}));
}

TEST_F(QepHashJoinSlicingTest, LeftResidualJoinAboveSizeTypeCandidates)
{
  gqe::qep::state_container output;
  ASSERT_NO_THROW(output = run_join(gqe::join_type_type::left));
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  // Probe rows 5 and later keep no candidate and appear once with a NULL build value.
  auto [probe, build] = kept_pairs();
  std::vector<bool> valid(build.size(), true);
  for (int64_t row = 5; row < probe_rows; ++row) {
    probe.push_back(probe_first_value + row);
    build.push_back(0);
    valid.push_back(false);
  }
  int64_column_wrapper expected_probe(probe.begin(), probe.end());
  int64_column_wrapper expected_build(build.begin(), build.end(), valid.begin());
  auto const expected = cudf::table_view({expected_probe, expected_build});
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::sort(*table)->view(), cudf::sort(expected)->view());
}

/** @brief `rows` rows of the keys `key(row)` and the values `first_value + row`. */
gqe::qep::state_container keyed_columns(int64_t rows,
                                        int64_t first_value,
                                        int64_t (*key)(int64_t))
{
  std::vector<int64_t> keys(static_cast<std::size_t>(rows));
  std::vector<int64_t> values(static_cast<std::size_t>(rows));
  for (int64_t i = 0; i < rows; ++i) {
    keys[static_cast<std::size_t>(i)]   = key(i);
    values[static_cast<std::size_t>(i)] = first_value + i;
  }
  return two_int64_columns(keys, values);
}

/**
 * Small inputs with an injected bound of 64 candidate pairs: 40 build rows over 4 keys and 300
 * probe rows over 5 keys (key 4 has no build row) give 2,400 INNER candidates (2,460 LEFT ones,
 * with the 60 probe rows of key 4), so the probe slices. The result must equal the unsliced
 * probe's, for INNER and LEFT.
 */
TEST_F(QepHashJoinSlicingTest, SlicedProbeMatchesUnslicedProbe)
{
  auto const build_input = keyed_columns(40, 0, [](int64_t row) { return row % 4; });
  auto const probe_input = keyed_columns(300, 20, [](int64_t row) { return row % 5; });
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    SCOPED_TRACE(static_cast<int>(join_type));
    bool sliced   = false;
    bool unsliced = true;
    auto const expected =
      run_join(join_type, build_input, probe_input, std::size_t{1} << 28, unsliced);
    auto const actual = run_join(join_type, build_input, probe_input, 64, sliced);
    EXPECT_FALSE(unsliced);
    EXPECT_TRUE(sliced);
    auto const expected_table = gqe::qep::to_table_view(expected);
    auto const actual_table   = gqe::qep::to_table_view(actual);
    ASSERT_TRUE(expected_table.has_value() && actual_table.has_value());
    EXPECT_GT(expected_table->num_rows(), 0);
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::sort(*actual_table)->view(),
                                  cudf::sort(*expected_table)->view());
  }
}

/** @brief The rows of a gathered output, sorted, or its count for a count-only output. */
struct join_result {
  std::optional<cudf::size_type> count;
  std::unique_ptr<cudf::table> rows;
};

join_result result_of(gqe::qep::state_container const& output)
{
  if (auto const count = gqe::qep::try_row_count(output); count.has_value()) {
    return {count, nullptr};
  }
  auto const table = gqe::qep::to_table_view(output);
  if (!table.has_value()) {
    ADD_FAILURE() << "the join output is neither a count nor a table";
    return {};
  }
  return {std::nullopt, cudf::sort(*table)};
}

void expect_same_result(join_result const& actual, join_result const& expected)
{
  ASSERT_EQ(actual.count.has_value(), expected.count.has_value());
  if (expected.count.has_value()) {
    EXPECT_EQ(actual.count, expected.count);
    return;
  }
  ASSERT_TRUE(actual.rows != nullptr && expected.rows != nullptr);
  CUDF_TEST_EXPECT_TABLES_EQUAL(actual.rows->view(), expected.rows->view());
}

/**
 * F41 r2 (Codex review-f41-r1 blocker): a sliced LEFT join emits each probe row's NULL extension
 * once, not once per slice. With the bound 1, the probe rows (1, 5) and (2, 20) against the build
 * rows (1, 10) and (2, 10) on `l.k = r.k AND l.v < r.v` give (5, 10) and (20, NULL); r1 returned
 * four rows.
 */
TEST_F(QepHashJoinSlicingTest, SlicedLeftJoinExtendsEachProbeRowOnce)
{
  bool sliced       = false;
  auto const output = run_join(gqe::join_type_type::left,
                               two_int64_columns({1, 2}, {10, 10}),
                               two_int64_columns({1, 2}, {5, 20}),
                               1,
                               sliced);
  EXPECT_TRUE(sliced);
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  int64_column_wrapper expected_probe{5, 20};
  int64_column_wrapper expected_build({10, 0}, {true, false});
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::sort(*table)->view(),
                                cudf::table_view({expected_probe, expected_build}));
}

/** A sliced LEFT join whose probe keys match no build key: every probe row once, NULL-extended. */
TEST_F(QepHashJoinSlicingTest, SlicedLeftJoinWithoutKeyMatches)
{
  auto const build_input = keyed_columns(40, 0, [](int64_t row) { return 100 + row % 4; });
  auto const probe_input = keyed_columns(300, 0, [](int64_t row) { return row % 5; });
  bool sliced            = false;
  auto const output = run_join(gqe::join_type_type::left, build_input, probe_input, 64, sliced);
  EXPECT_TRUE(sliced);
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  EXPECT_EQ(table->num_rows(), 300);
  EXPECT_EQ(table->column(1).null_count(), 300);
}

/**
 * The sliced probe equals the unsliced one around the bound (the candidate count minus one, the
 * count itself, which does not slice, and small bounds), for INNER and LEFT, projected and
 * count-only, over duplicate keys, NULL keys and NULL residual operands, probe rows whose
 * candidates all fail the residual, probe rows without a key match, and a probe input with a
 * relation mask (masked-out rows are not part of the relation's logical rows).
 */
TEST_F(QepHashJoinSlicingTest, SlicedProbeMatchesUnslicedAroundTheBound)
{
  // Build: 24 rows over keys 0-3 (key NULL every 7th row), values 0-23 (NULL every 5th row).
  std::vector<int64_t> build_keys, build_values;
  std::vector<bool> build_key_valid, build_value_valid;
  for (int64_t row = 0; row < 24; ++row) {
    build_keys.push_back(row % 4);
    build_key_valid.push_back(row % 7 != 3);
    build_values.push_back(row);
    build_value_valid.push_back(row % 5 != 2);
  }
  // Probe: 60 rows over keys 0-5 (4 and 5 have no build row; NULL every 11th row), values from 10.
  std::vector<int64_t> probe_keys, probe_values;
  std::vector<bool> probe_key_valid, probe_value_valid;
  for (int64_t row = 0; row < 60; ++row) {
    probe_keys.push_back(row % 6);
    probe_key_valid.push_back(row % 11 != 4);
    probe_values.push_back(10 + row % 17);
    probe_value_valid.push_back(row % 13 != 6);
  }
  auto const columns = [](std::vector<int64_t> const& keys,
                          std::vector<bool> const& key_valid,
                          std::vector<int64_t> const& values,
                          std::vector<bool> const& value_valid) {
    std::vector<std::unique_ptr<cudf::column>> result;
    result.push_back(int64_column_wrapper(keys.begin(), keys.end(), key_valid.begin()).release());
    result.push_back(
      int64_column_wrapper(values.begin(), values.end(), value_valid.begin()).release());
    return table_state(std::move(result));
  };
  auto const build_input =
    columns(build_keys, build_key_valid, build_values, build_value_valid);
  auto const plain_probe = columns(probe_keys, probe_key_valid, probe_values, probe_value_valid);
  std::vector<bool> keep(60);
  for (std::size_t row = 0; row < keep.size(); ++row) {
    keep[row] = row % 3 != 1;
  }
  auto const masked_probe = with_valid_mask(
    cudf::test::fixed_width_column_wrapper<bool>(keep.begin(), keep.end()).release(),
    columns(probe_keys, probe_key_valid, probe_values, probe_value_valid));

  for (auto const* probe_input : {&plain_probe, &masked_probe}) {
    for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
      for (bool const count_only : {false, true}) {
        std::vector<cudf::size_type> const projection =
          count_only ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{1, 3};
        SCOPED_TRACE(::testing::Message()
                     << "masked=" << (probe_input == &masked_probe)
                     << " left=" << (join_type == gqe::join_type_type::left)
                     << " count_only=" << count_only);
        bool unsliced       = true;
        auto const expected = result_of(run_join(
          join_type, build_input, *probe_input, std::size_t{1} << 28, unsliced, projection));
        EXPECT_FALSE(unsliced);
        // About 100 candidates: the bound 1 slices to single rows, 7 and 64 to several slices.
        for (std::size_t const bound : {std::size_t{1}, std::size_t{7}, std::size_t{64}}) {
          SCOPED_TRACE(bound);
          bool sliced = false;
          expect_same_result(
            result_of(run_join(join_type, build_input, *probe_input, bound, sliced, projection)),
            expected);
          EXPECT_TRUE(sliced);
        }
      }
    }
  }
}

/** All residuals fail: a sliced INNER join is empty, a sliced LEFT join extends every probe row. */
TEST_F(QepHashJoinSlicingTest, SlicedProbeWhoseResidualAlwaysFails)
{
  auto const build_input = keyed_columns(40, -1000, [](int64_t row) { return row % 4; });
  auto const probe_input = keyed_columns(300, 0, [](int64_t row) { return row % 4; });
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    bool sliced       = false;
    auto const output = run_join(join_type, build_input, probe_input, 64, sliced);
    EXPECT_TRUE(sliced);
    auto const table = gqe::qep::to_table_view(output);
    ASSERT_TRUE(table.has_value());
    bool const left = join_type == gqe::join_type_type::left;
    EXPECT_EQ(table->num_rows(), left ? 300 : 0);
    EXPECT_EQ(table->column(1).null_count(), left ? 300 : 0);
  }
}

/**
 * F41 r2 (Codex review-f41-r1 major): the sliced evidence. Every launch belongs to exactly one
 * site or `gqe_join_pred` range, so no such range opens inside another; the probe call ends at its
 * `hash_probe` site (the count and the slice plan), the filter call runs each slice in its own sites
 * and predicate range, marks every slice with its index, and accounts for every declared site.
 * Evidence runs only (`qep_hash_join_slicing_evidence`).
 */
TEST_F(QepHashJoinSlicingTest, SlicedEvidenceHasDisjointSites)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "GQE_EVIDENCE is not set"; }
  auto const build_input = two_int64_columns({1, 2}, {10, 10});
  auto const probe_input = two_int64_columns({1, 2, 3}, {5, 20, 0});
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    SCOPED_TRACE(static_cast<int>(join_type));
    event_list probe_events;
    event_list filter_events;
    bool sliced = false;
    auto const counters_before = gqe::utility::evidence_counter_snapshot();
    std::ignore                = run_join(
      join_type, build_input, probe_input, 1, sliced, {1, 3}, &probe_events, &filter_events);
    EXPECT_TRUE(sliced);
    EXPECT_EQ(gqe::utility::evidence_counter_snapshot().lost, counters_before.lost);
    auto const probe_trace  = checked_trace(probe_events, "r0.join_probe#0");
    auto const filter_trace = checked_trace(filter_events, "r0.filter#0");
    // The probe's `hash_probe` site is its last range.
    EXPECT_TRUE(std::ranges::find(probe_trace, "op:hash_probe") != probe_trace.end());
    // Every slice is marked in the filter call, and each nonempty slice has a predicate range.
    auto const slices = std::ranges::count_if(
      filter_trace, [](std::string const& entry) { return entry.starts_with("join_slice:"); });
    auto const predicates = std::ranges::count_if(
      filter_trace, [](std::string const& entry) { return entry.starts_with("pred:"); });
    EXPECT_GE(slices, 2);
    EXPECT_GE(predicates, 1);
    EXPECT_LE(predicates, slices);
  }
}

/** A LEFT join against an empty build has one candidate per probe row, sliced as well. */
TEST_F(QepHashJoinSlicingTest, SlicedLeftProbeOverEmptyBuild)
{
  auto const build_input = keyed_columns(0, 0, [](int64_t) { return int64_t{0}; });
  auto const probe_input = keyed_columns(300, 0, [](int64_t row) { return row % 5; });
  bool sliced            = false;
  auto const output = run_join(gqe::join_type_type::left, build_input, probe_input, 64, sliced);
  EXPECT_TRUE(sliced);
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  EXPECT_EQ(table->num_rows(), 300);
  EXPECT_EQ(table->column(1).null_count(), 300);
}

/** An empty probe has no candidates and is not sliced. */
TEST_F(QepHashJoinSlicingTest, EmptyProbeIsNotSliced)
{
  auto const build_input = keyed_columns(40, 0, [](int64_t row) { return row % 4; });
  auto const probe_input = keyed_columns(0, 0, [](int64_t) { return int64_t{0}; });
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    bool sliced       = true;
    auto const output = run_join(join_type, build_input, probe_input, 64, sliced);
    EXPECT_FALSE(sliced);
    auto const table = gqe::qep::to_table_view(output);
    ASSERT_TRUE(table.has_value());
    EXPECT_EQ(table->num_rows(), 0);
  }
}

/** One probe row with more candidates than the bound fails loudly. */
TEST_F(QepHashJoinSlicingTest, ProbeRowAboveTheBoundFailsLoudly)
{
  auto const build_input = keyed_columns(100, 0, [](int64_t) { return int64_t{0}; });
  auto const probe_input = keyed_columns(3, 0, [](int64_t row) { return row; });
  bool sliced            = false;
  EXPECT_THROW(
    std::ignore = run_join(gqe::join_type_type::inner, build_input, probe_input, 64, sliced),
    std::overflow_error);
}

/** The bound is validated: [1, 2^31 - 1]. */
TEST(QepHashJoinSlicingParameters, BoundIsValidated)
{
  auto parameters                 = gqe::make_optimization_parameters(/*only_defaults=*/true);
  parameters.join_probe_max_pairs = 0;
  EXPECT_THROW(gqe::validate_optimization_parameters(parameters), std::invalid_argument);
  parameters.join_probe_max_pairs = std::size_t{1} << 31;
  EXPECT_THROW(gqe::validate_optimization_parameters(parameters), std::invalid_argument);
  parameters.join_probe_max_pairs = (std::size_t{1} << 31) - 1;
  EXPECT_NO_THROW(gqe::validate_optimization_parameters(parameters));
  EXPECT_THROW(std::ignore = gqe::qep::hash_join_probe_task(
                 {0}, gqe::join_type_type::inner, {}, {}, nullptr, 0),
               std::invalid_argument);
}

}  // namespace gqe_test
