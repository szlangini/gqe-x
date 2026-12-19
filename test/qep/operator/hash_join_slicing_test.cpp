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
 * GPU memory (F41 r3 follow-up, Codex review-f41-r3): the three tests over 2^31 + 2^16 candidates
 * first retrieve all match positions unsliced, two 4-byte positions per candidate: 16 GiB
 * (17.2 GB), on the base before it fails as on the fixed engine, which decides on that retrieval's
 * size (no count is added below the threshold) and releases it before planning the slices. A slice
 * then holds at most `join_probe_max_pairs` (2^28) candidates, up to 6.25 GiB with the residual
 * operands, after the retrieval is freed. The peak is the retrieval: the tests check for
 * `large_fixture_bytes` (18 GiB) of free device memory and skip with a message naming the
 * requirement otherwise; CTest runs them serially (RUN_SERIAL, label large_vram).
 *
 * F41 r3 (Codex review-f41-r2): a batch is sliced only above `join_probe_slice_above` candidates
 * (default 2^31 - 1) and only when it can be sliced; every other batch runs unsliced as before. The
 * fixtures set the threshold through `set_slice_above`, which is a no-op on an engine without it
 * (r2 sliced above `join_probe_max_pairs`), so the file builds on both revisions.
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

#include <cuda_runtime_api.h>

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

/** @brief Free device memory the 2^31 + 2^16 candidate tests need: 16 GiB of unsliced match
 * positions and 2 GiB of headroom. */
constexpr std::size_t large_fixture_bytes = std::size_t{18} << 30;

/** @brief Why the device cannot run a 2^31 + 2^16 candidate test, or nothing if it can. */
std::optional<std::string> missing_device_memory()
{
  std::size_t free_bytes  = 0;
  std::size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    return "cudaMemGetInfo failed";
  }
  if (free_bytes >= large_fixture_bytes) { return std::nullopt; }
  return "needs " + std::to_string(large_fixture_bytes >> 30) +
         " GiB of free device memory for 16 GiB of unsliced match positions; the device has " +
         std::to_string(free_bytes >> 20) + " MiB free of " + std::to_string(total_bytes >> 20) +
         " MiB";
}

/** @brief Sets `join_probe_slice_above` where the engine has it (F41 r3); else a no-op. */
template <typename Parameters>
void set_slice_above(Parameters& parameters, std::size_t slice_above)
{
  if constexpr (requires { parameters.join_probe_slice_above; }) {
    parameters.join_probe_slice_above = slice_above;
  }
}

/** @brief Rows (key, value) of a test relation; `nullopt` is NULL. */
struct test_rows {
  std::vector<std::optional<int64_t>> keys;
  std::vector<std::optional<int64_t>> values;
};

std::unique_ptr<cudf::column> nullable_int64(std::vector<std::optional<int64_t>> const& values)
{
  std::vector<int64_t> data;
  std::vector<bool> valid;
  for (auto const& value : values) {
    data.push_back(value.value_or(0));
    valid.push_back(value.has_value());
  }
  return int64_column_wrapper(data.begin(), data.end(), valid.begin()).release();
}

/** @brief `rows` as two direct nullable INT64 columns. */
gqe::qep::state_container direct_state(test_rows const& rows)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(nullable_int64(rows.keys));
  columns.push_back(nullable_int64(rows.values));
  return table_state(std::move(columns));
}

/** @brief `relation`'s rows at `positions`, as two indirect columns over one gather source. */
gqe::qep::state_container indirect_state(test_rows const& relation,
                                         std::vector<cudf::size_type> const& positions)
{
  auto source = gqe::qep::indirect_table_source_state::make(direct_state(relation));
  auto list   = gqe::qep::make_position_list(
    int32_column_wrapper(positions.begin(), positions.end()).release(),
    gqe::query_stream::default_stream());
  auto gather_source = gqe::qep::indirect_gather_source_state::make(
    std::move(source), std::move(list), cudf::out_of_bounds_policy::DONT_CHECK);
  gqe::qep::state_container result;
  result.push_back(gqe::qep::indirect_column_state::make(gather_source, 0));
  result.push_back(gqe::qep::indirect_column_state::make(gather_source, 1));
  return result;
}

/** @brief `relation`'s rows at `positions`. */
test_rows rows_at(test_rows const& relation, std::vector<cudf::size_type> const& positions)
{
  test_rows rows;
  for (auto const position : positions) {
    rows.keys.push_back(relation.keys[static_cast<std::size_t>(position)]);
    rows.values.push_back(relation.values[static_cast<std::size_t>(position)]);
  }
  return rows;
}

/** @brief The rows of a gathered output, sorted, or its count for a count-only output. */
struct join_result {
  std::optional<cudf::size_type> count;
  std::unique_ptr<cudf::table> rows;
};

/**
 * @brief The host result of `probe <join> build ON p.k = b.k AND p.v < b.v` projecting
 * (p.v, b.v), computed without GQE: the sorted rows, or their count; and the candidate count `C`
 * the probe retrieves (INNER: the pairs of equal non-NULL keys; LEFT: plus one per probe row
 * without such a pair).
 */
std::pair<join_result, std::size_t> reference_join(test_rows const& build,
                                                   test_rows const& probe,
                                                   bool left,
                                                   bool count_only)
{
  std::vector<std::optional<int64_t>> probe_out;
  std::vector<std::optional<int64_t>> build_out;
  std::size_t candidates = 0;
  for (std::size_t p = 0; p < probe.keys.size(); ++p) {
    bool key_match = false;
    bool passed    = false;
    for (std::size_t b = 0; b < build.keys.size(); ++b) {
      if (!probe.keys[p].has_value() || !build.keys[b].has_value() ||
          *probe.keys[p] != *build.keys[b]) {
        continue;
      }
      key_match = true;
      ++candidates;
      if (probe.values[p].has_value() && build.values[b].has_value() &&
          *probe.values[p] < *build.values[b]) {
        passed = true;
        probe_out.push_back(probe.values[p]);
        build_out.push_back(build.values[b]);
      }
    }
    if (left && !key_match) { ++candidates; }
    if (left && !passed) {
      probe_out.push_back(probe.values[p]);
      build_out.push_back(std::nullopt);
    }
  }
  if (count_only) {
    return {join_result{static_cast<cudf::size_type>(probe_out.size()), nullptr}, candidates};
  }
  auto const probe_column = nullable_int64(probe_out);
  auto const build_column = nullable_int64(build_out);
  return {join_result{std::nullopt, cudf::sort(cudf::table_view({*probe_column, *build_column}))},
          candidates};
}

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

/**
 * @brief Expects the same rows: the same values and the same NULLs. build-091: the reference
 * columns always carry a validity mask (`nullable_int64`), while the engine's INNER join output of
 * NULL-free rows has none (cuDF allocates a mask only where it needs one), so the comparison is
 * cuDF's equivalence, which compares every NULL position but not whether a NULL-free column has a
 * mask.
 */
void expect_same_result(join_result const& actual, join_result const& expected)
{
  ASSERT_EQ(actual.count.has_value(), expected.count.has_value());
  if (expected.count.has_value()) {
    EXPECT_EQ(actual.count, expected.count);
    return;
  }
  ASSERT_TRUE(actual.rows != nullptr && expected.rows != nullptr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(actual.rows->view(), expected.rows->view());
}

}  // namespace

class QepHashJoinSlicingTest : public QepJoinTaskTestBase {
 protected:
  /**
   * @brief Lower `t AS l <join_type> JOIN t AS r ON l.k = r.k AND l.v < r.v` (projecting l.v, r.v)
   * and run its build, probe and residual tasks on the inputs above, with default parameters.
   */
  gqe::qep::state_container run_join(gqe::join_type_type join_type)
  {
    bool sliced = false;
    return run_join(join_type,
                    key_value_columns(build_rows, 0),
                    key_value_columns(probe_rows, probe_first_value),
                    gqe::make_optimization_parameters(/*only_defaults=*/true).join_probe_max_pairs,
                    std::nullopt,
                    sliced);
  }

  /**
   * @brief As above, over `build_input` and `probe_input` with the slice bound `max_pairs` and the
   * slicing threshold `slice_above` (the default if unset). `sliced` tells whether the probe
   * deferred the batch to slices. The evidence lists, if given, receive the events of the probe's
   * and the filter's `next` call only (as the production adapter instruments each phase).
   */
  gqe::qep::state_container run_join(gqe::join_type_type join_type,
                                     gqe::qep::state_container const& build_input,
                                     gqe::qep::state_container const& probe_input,
                                     std::size_t max_pairs,
                                     std::optional<std::size_t> slice_above,
                                     bool& sliced,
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
    if (slice_above.has_value()) { set_slice_above(parameters, *slice_above); }
    auto lowered = qep::physical_qep_transformation(identified, &provider, parameters);

    auto const* build_task = single_task<qep::hash_join_build_task>(lowered.plan);
    auto const* probe_task = single_task<qep::hash_join_probe_task>(lowered.plan);
    auto const* filter     = single_task<qep::filter_join_indices_task>(lowered.plan);
    if (build_task == nullptr || probe_task == nullptr || filter == nullptr) {
      ADD_FAILURE() << "the join did not lower to a hash probe with a residual filter";
      return {};
    }
    EXPECT_EQ(lowered.plan.predecessors(filter), std::vector<qep::task const*>{probe_task});

    auto build       = fold(*build_task, {build_input});
    auto const& stream = gqe::query_stream::default_stream();
    auto const mr      = cudf::get_current_device_resource_ref();
    // The probe input passes the lowering's boundary gather if it has one: a LEFT join with a
    // residual gathers its streaming input (physical_qep_transformation), so masked or inherited
    // probe sources reach the probe as an ordinary table, as in production (Codex review-f41-r3).
    gqe::qep::state_container gathered_probe;
    auto const* probe_rows = &probe_input;
    for (auto const* predecessor : lowered.plan.predecessors(probe_task)) {
      if (auto const* boundary = dynamic_cast<qep::gather_task const*>(predecessor);
          boundary != nullptr) {
        auto result = boundary->next(probe_input, ctx_ref);
        if (!result.has_value()) {
          ADD_FAILURE() << "the boundary gather returned no result";
          return {};
        }
        gathered_probe = std::move(*result);
        probe_rows     = &gathered_probe;
      }
    }
    auto accumulator = probe_task->initialize(build, ctx_ref, stream, mr);
    gqe::qep::state_container candidates;
    auto const run_probe = [&] {
      auto result = probe_task->next(*probe_rows, accumulator, ctx_ref, stream, mr);
      if (!result.has_value()) {
        ADD_FAILURE() << "join probe task returned no result";
        return;
      }
      candidates = std::move(*result);
    };
    if (probe_events != nullptr) {
      *probe_events = call_events("r0.join_probe#0", "hash_join_probe_task", run_probe);
    } else {
      run_probe();
    }
    probe_task->finalize(std::move(accumulator), ctx_ref, stream, mr);
    sliced = is_sliced_probe_output(candidates);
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
  if (auto const missing = missing_device_memory()) { GTEST_SKIP() << *missing; }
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
  if (auto const missing = missing_device_memory()) { GTEST_SKIP() << *missing; }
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

/**
 * F41 r3: above 2^31 - 1 candidates a batch whose probe rows each have more candidates than
 * `join_probe_max_pairs` (2^16 each, bound 2^16 - 1) cannot be sliced and fails loudly, as the
 * unsliced probe did.
 */
TEST_F(QepHashJoinSlicingTest, UnsliceableBatchAboveSizeTypeFailsLoudly)
{
  if (auto const missing = missing_device_memory()) { GTEST_SKIP() << *missing; }
  bool sliced = false;
  EXPECT_THROW(std::ignore = run_join(gqe::join_type_type::inner,
                                      key_value_columns(build_rows, 0),
                                      key_value_columns(probe_rows, probe_first_value),
                                      (std::size_t{1} << 16) - 1,
                                      std::nullopt,
                                      sliced),
               std::overflow_error);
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
 * Small inputs with the threshold and bound 64: 40 build rows over 4 keys and 300 probe rows over 5
 * keys (key 4 has no build row) give 2,400 INNER candidates (2,460 LEFT ones, with the 60 probe
 * rows of key 4), so the probe slices. The result must equal the unsliced probe's.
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
      run_join(join_type, build_input, probe_input, std::size_t{1} << 28, std::nullopt, unsliced);
    auto const actual = run_join(join_type, build_input, probe_input, 64, 64, sliced);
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

/**
 * F41 r2 (Codex review-f41-r1 blocker): a sliced LEFT join emits each probe row's NULL extension
 * once, not once per slice. With the threshold and bound 1, the probe rows (1, 5) and (2, 20)
 * against the build rows (1, 10) and (2, 10) on `l.k = r.k AND l.v < r.v` give (5, 10) and
 * (20, NULL); r1 returned four rows.
 */
TEST_F(QepHashJoinSlicingTest, SlicedLeftJoinExtendsEachProbeRowOnce)
{
  bool sliced       = false;
  auto const output = run_join(gqe::join_type_type::left,
                               two_int64_columns({1, 2}, {10, 10}),
                               two_int64_columns({1, 2}, {5, 20}),
                               1,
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
  auto const output = run_join(gqe::join_type_type::left, build_input, probe_input, 64, 64, sliced);
  EXPECT_TRUE(sliced);
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  EXPECT_EQ(table->num_rows(), 300);
  EXPECT_EQ(table->column(1).null_count(), 300);
}

/**
 * F41 r3 (Codex review-f41-r2 minor): around the threshold. With `join_probe_slice_above` at the
 * batch's candidate count `C` minus one the probe slices, at `C` it does not; the slice bounds 6
 * (the widest probe row's candidates), 7 and 64 are all feasible. INNER and LEFT, projected and
 * count-only, over duplicate keys, NULL keys and NULL residual operands, probe rows whose
 * candidates all fail the residual, and probe rows without a key match; C is 189 INNER and 213
 * LEFT. Every result equals the host reference join, not GQE's unsliced probe. A probe input with
 * a relation mask has C = 144 INNER and 157 LEFT over its 40 kept rows; a LEFT join's input passes
 * the lowering's boundary gather first, as in production.
 */
TEST_F(QepHashJoinSlicingTest, SlicedProbeMatchesReferenceAroundTheThreshold)
{
  // Build: 24 rows over keys 0-3 (key NULL every 7th row), values 0-23 (NULL every 5th row).
  test_rows build;
  for (int64_t row = 0; row < 24; ++row) {
    build.keys.push_back(row % 7 != 3 ? std::optional<int64_t>{row % 4} : std::nullopt);
    build.values.push_back(row % 5 != 2 ? std::optional<int64_t>{row} : std::nullopt);
  }
  // Probe: 60 rows over keys 0-5 (4 and 5 have no build row; NULL every 11th row), values from 10.
  test_rows probe;
  for (int64_t row = 0; row < 60; ++row) {
    probe.keys.push_back(row % 11 != 4 ? std::optional<int64_t>{row % 6} : std::nullopt);
    probe.values.push_back(row % 13 != 6 ? std::optional<int64_t>{10 + row % 17} : std::nullopt);
  }
  std::vector<bool> keep(60);
  std::vector<cudf::size_type> kept_rows;
  for (std::size_t row = 0; row < keep.size(); ++row) {
    keep[row] = row % 3 != 1;
    if (keep[row]) { kept_rows.push_back(static_cast<cudf::size_type>(row)); }
  }
  auto const build_input  = direct_state(build);
  auto const plain_probe  = direct_state(probe);
  auto const masked_probe = with_valid_mask(
    cudf::test::fixed_width_column_wrapper<bool>(keep.begin(), keep.end()).release(),
    direct_state(probe));

  for (bool const masked : {false, true}) {
    for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
      bool const left = join_type == gqe::join_type_type::left;
      for (bool const count_only : {false, true}) {
        std::vector<cudf::size_type> const projection =
          count_only ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{1, 3};
        SCOPED_TRACE(::testing::Message() << "masked=" << masked << " left=" << left
                                          << " count_only=" << count_only);
        auto const [expected, candidates] =
          reference_join(build, masked ? rows_at(probe, kept_rows) : probe, left, count_only);
        EXPECT_EQ(candidates, masked ? (left ? 157u : 144u) : (left ? 213u : 189u));
        auto const& probe_input = masked ? masked_probe : plain_probe;
        bool unsliced           = true;
        auto const unsliced_output = run_join(
          join_type, build_input, probe_input, std::size_t{1} << 28, std::nullopt, unsliced,
          projection);
        EXPECT_FALSE(unsliced);
        expect_same_result(result_of(unsliced_output), expected);
        for (std::size_t const slice_above : {candidates - 1, candidates}) {
          for (std::size_t const bound : {std::size_t{6}, std::size_t{7}, std::size_t{64}}) {
            SCOPED_TRACE(::testing::Message() << "slice_above=" << slice_above
                                              << " bound=" << bound);
            bool sliced       = false;
            auto const output = run_join(
              join_type, build_input, probe_input, bound, slice_above, sliced, projection);
            EXPECT_EQ(sliced, slice_above < candidates);
            expect_same_result(result_of(output), expected);
          }
        }
      }
    }
  }
}

/**
 * F41 r3 (Codex review-f41-r2 major 1): many passing candidates per probe row. 20 probe rows pass
 * all 50 build rows of their key, 10 pass some, 15 rows of a second key pass some of 10 build rows,
 * and 15 rows have no build key. A sliced LEFT join marks each probe row with a passing pair once
 * (an atomic OR per row, no scatter of repeated positions) and NULL-extends the others once.
 */
TEST_F(QepHashJoinSlicingTest, SlicedJoinWithManyPassingCandidatesPerProbeRow)
{
  test_rows build;
  for (int64_t row = 0; row < 50; ++row) {
    build.keys.push_back(0);
    build.values.push_back(100 + row);
  }
  for (int64_t row = 0; row < 10; ++row) {
    build.keys.push_back(1);
    build.values.push_back(row);
  }
  test_rows probe;
  for (int64_t row = 0; row < 60; ++row) {
    probe.keys.push_back(row < 30 ? 0 : (row < 45 ? 1 : 2));
    probe.values.push_back(row < 20 ? row : (row < 30 ? 120 + row : (row < 45 ? row - 30 : row)));
  }
  auto const build_input = direct_state(build);
  auto const probe_input = direct_state(probe);
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    bool const left = join_type == gqe::join_type_type::left;
    for (bool const count_only : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "left=" << left << " count_only=" << count_only);
      std::vector<cudf::size_type> const projection =
        count_only ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{1, 3};
      auto const [expected, candidates] = reference_join(build, probe, left, count_only);
      EXPECT_GT(candidates, 64u);
      bool sliced       = false;
      auto const output =
        run_join(join_type, build_input, probe_input, 64, 1, sliced, projection);
      EXPECT_TRUE(sliced);
      expect_same_result(result_of(output), expected);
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
    auto const output = run_join(join_type, build_input, probe_input, 64, 64, sliced);
    EXPECT_TRUE(sliced);
    auto const table = gqe::qep::to_table_view(output);
    ASSERT_TRUE(table.has_value());
    bool const left = join_type == gqe::join_type_type::left;
    EXPECT_EQ(table->num_rows(), left ? 300 : 0);
    EXPECT_EQ(table->column(1).null_count(), left ? 300 : 0);
  }
}

/**
 * F41 r2/r3 (Codex review-f41-r1 major, review-f41-r2 minor): the sliced evidence of each `next`
 * call (initialize and finalize run outside the captured events, as the production adapter
 * instruments each phase on its own). Every launch belongs to exactly one site or `gqe_join_pred`
 * range, so no such range opens inside another; the probe call ends at its `hash_probe` site (the
 * unsliced retrieval that measures the candidates, and the slice plan); the filter call runs each
 * slice in its own sites and predicate range, marks every slice with its index, and accounts for
 * every declared site. Probe rows (1, 5), (2, 20), (3, 0) against build rows (1, 10), (2, 10): only
 * the first slice keeps a pair, so the INNER recombination forwards one list (`single_chunk`); the
 * LEFT completion is a typed memset and `left_join_extend`, without a scatter. A count-only INNER
 * join sums the survivors on the host without a concatenation. Evidence runs only
 * (`qep_hash_join_slicing_evidence`).
 */
TEST_F(QepHashJoinSlicingTest, SlicedEvidenceHasDisjointSites)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "GQE_EVIDENCE is not set"; }
  auto const build_input = two_int64_columns({1, 2}, {10, 10});
  auto const probe_input = two_int64_columns({1, 2, 3}, {5, 20, 0});
  auto const count_of    = [](std::vector<std::string> const& trace, std::string_view prefix) {
    return std::ranges::count_if(
      trace, [&](std::string const& entry) { return entry.starts_with(prefix); });
  };
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    for (bool const count_only : {false, true}) {
      bool const left = join_type == gqe::join_type_type::left;
      SCOPED_TRACE(::testing::Message() << "left=" << left << " count_only=" << count_only);
      std::vector<cudf::size_type> const projection =
        count_only ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{1, 3};
      event_list probe_events;
      event_list filter_events;
      bool sliced                = false;
      auto const counters_before = gqe::utility::evidence_counter_snapshot();
      std::ignore = run_join(
        join_type, build_input, probe_input, 1, 1, sliced, projection, &probe_events, &filter_events);
      EXPECT_TRUE(sliced);
      EXPECT_EQ(gqe::utility::evidence_counter_snapshot().lost, counters_before.lost);
      auto const probe_trace  = checked_trace(probe_events, "r0.join_probe#0");
      auto const filter_trace = checked_trace(filter_events, "r0.filter#0");
      EXPECT_EQ(count_of(probe_trace, "op:hash_probe"), 1);
      EXPECT_EQ(count_of(probe_trace, "join_probe_slices:"), 1);
      // Every slice is marked in the filter call, and each slice with pairs has a predicate range.
      auto const slices = count_of(filter_trace, "join_slice:");
      EXPECT_GE(slices, 2);
      EXPECT_GE(count_of(filter_trace, "pred:"), 1);
      EXPECT_LE(count_of(filter_trace, "pred:"), slices);
      EXPECT_EQ(count_of(filter_trace, "op:scatter"), 0);
      if (left) {
        EXPECT_EQ(count_of(filter_trace, "op:memset"), 1);
        EXPECT_EQ(count_of(filter_trace, "op:left_join_extend"), 1);
        EXPECT_EQ(count_of(filter_trace, "skip:concatenate:single_chunk"), count_only ? 1 : 2);
      } else if (count_only) {
        EXPECT_EQ(count_of(filter_trace, "op:concatenate"), 0);
        EXPECT_EQ(count_of(filter_trace, "skip:concatenate"), 0);
        EXPECT_EQ(count_of(filter_trace, "host_count:"), 1);
      } else {
        EXPECT_EQ(count_of(filter_trace, "skip:concatenate:single_chunk"), 2);
      }
    }
  }
}

/**
 * F41 r3 (Codex review-f41-r2 major 4): a LEFT join against an empty build is not sliced. Its
 * unsliced retrieval already is the final result, one NULL-extended row per probe row.
 */
TEST_F(QepHashJoinSlicingTest, LeftProbeOverEmptyBuildIsNotSliced)
{
  auto const build_input = keyed_columns(0, 0, [](int64_t) { return int64_t{0}; });
  auto const probe_input = keyed_columns(300, 0, [](int64_t row) { return row % 5; });
  bool sliced            = true;
  auto const output = run_join(gqe::join_type_type::left, build_input, probe_input, 64, 64, sliced);
  EXPECT_FALSE(sliced);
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
    auto const output = run_join(join_type, build_input, probe_input, 64, 1, sliced);
    EXPECT_FALSE(sliced);
    auto const table = gqe::qep::to_table_view(output);
    ASSERT_TRUE(table.has_value());
    EXPECT_EQ(table->num_rows(), 0);
  }
}

/**
 * F41 r3: a probe row with more candidates than the bound makes a batch unsliceable; below
 * 2^31 - 1 candidates it runs unsliced, as before F41 (r2 failed it).
 */
TEST_F(QepHashJoinSlicingTest, ProbeRowAboveTheBoundRunsUnsliced)
{
  test_rows build;
  for (int64_t row = 0; row < 100; ++row) {
    build.keys.push_back(0);
    build.values.push_back(row);
  }
  test_rows const probe{{0, 1, 2}, {50, 0, 0}};
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    bool const left = join_type == gqe::join_type_type::left;
    SCOPED_TRACE(left);
    auto const [expected, candidates] = reference_join(build, probe, left, false);
    EXPECT_EQ(candidates, left ? 102u : 100u);
    bool sliced       = true;
    auto const output =
      run_join(join_type, direct_state(build), direct_state(probe), 64, 1, sliced);
    EXPECT_FALSE(sliced);
    expect_same_result(result_of(output), expected);
  }
}

/**
 * F41 r3 (Codex review-f41-r2 major 2, Prod-DS query_71's shape): probe columns inherited from an
 * earlier operator (indirect, 150 of 300 relation rows). An INNER probe receives them and runs
 * unsliced below 2^31 - 1 candidates (r2 failed it at a lowered bound); 800 pairs pass. A LEFT
 * join's input passes the lowering's boundary gather first, so its probe slices (Codex
 * review-f41-r3): 834 rows (800 pairs and 34 NULL-extended probe rows, DuckDB 1.5.6).
 */
TEST_F(QepHashJoinSlicingTest, IndirectProbeColumnsRunUnslicedOrGathered)
{
  test_rows build;
  for (int64_t row = 0; row < 40; ++row) {
    build.keys.push_back(row % 4);
    build.values.push_back(20 + row);
  }
  test_rows relation;
  for (int64_t row = 0; row < 300; ++row) {
    relation.keys.push_back(row % 5);
    relation.values.push_back(row % 61);
  }
  std::vector<cudf::size_type> positions;
  for (cudf::size_type row = 299; row >= 0; row -= 2) {
    positions.push_back(row);
  }
  auto const probe = rows_at(relation, positions);
  for (auto const join_type : {gqe::join_type_type::inner, gqe::join_type_type::left}) {
    bool const left = join_type == gqe::join_type_type::left;
    for (bool const count_only : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "left=" << left << " count_only=" << count_only);
      std::vector<cudf::size_type> const projection =
        count_only ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{1, 3};
      auto const [expected, candidates] = reference_join(build, probe, left, count_only);
      EXPECT_EQ(candidates, left ? 1230u : 1200u);
      if (count_only) { EXPECT_EQ(expected.count, left ? 834 : 800); }
      bool sliced       = !left;
      auto const output = run_join(join_type,
                                   direct_state(build),
                                   indirect_state(relation, positions),
                                   64,
                                   1,
                                   sliced,
                                   projection);
      EXPECT_EQ(sliced, left);
      expect_same_result(result_of(output), expected);
    }
  }
}

/** @brief Checks `join_probe_slice_above`'s default and range where the engine has it (F41 r3). */
template <typename Parameters>
void expect_slice_above_validated(Parameters parameters)
{
  if constexpr (requires { parameters.join_probe_slice_above; }) {
    EXPECT_EQ(parameters.join_probe_slice_above, (std::size_t{1} << 31) - 1);
    parameters.join_probe_slice_above = 0;
    EXPECT_THROW(gqe::validate_optimization_parameters(parameters), std::invalid_argument);
    parameters.join_probe_slice_above = std::size_t{1} << 31;
    EXPECT_THROW(gqe::validate_optimization_parameters(parameters), std::invalid_argument);
    parameters.join_probe_slice_above = 1;
    EXPECT_NO_THROW(gqe::validate_optimization_parameters(parameters));
  } else {
    ADD_FAILURE() << "optimization_parameters has no join_probe_slice_above (F41 r3)";
  }
}

/** The bound and the threshold are validated: [1, 2^31 - 1]. */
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
  expect_slice_above_validated(parameters);
}

}  // namespace gqe_test
