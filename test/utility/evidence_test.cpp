/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include <gqe/utility/evidence.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace gqe::utility {
namespace {

struct evidence_test_type {
  virtual ~evidence_test_type() = default;
};

struct evidence_test_derived : evidence_test_type {};

/** @brief Events recorded by `record_event` while a `sink_guard` is installed. */
std::vector<std::pair<detail::evidence_event, std::string>>& recorded_events()
{
  static std::vector<std::pair<detail::evidence_event, std::string>> events;
  return events;
}

void record_event(detail::evidence_event event, std::string_view message) noexcept
{
  try {
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief Install the recording sink for one test and remove it afterwards. */
struct sink_guard {
  sink_guard()
  {
    recorded_events().clear();
    detail::set_evidence_sink(&record_event);
  }
  ~sink_guard() { detail::set_evidence_sink(nullptr); }
  sink_guard(sink_guard const&)            = delete;
  sink_guard& operator=(sink_guard const&) = delete;
};

using event = std::pair<detail::evidence_event, std::string>;

// ctest runs this binary once with `GQE_EVIDENCE` unset and once with `GQE_EVIDENCE=1`, so both
// the disabled and the enabled paths execute. Expectations depend on the cached flag.
TEST(EvidenceTest, EnabledMatchesEnvironment)
{
  EXPECT_EQ(evidence_enabled(), detail::parse_evidence_flag(std::getenv("GQE_EVIDENCE")));
  EXPECT_EQ(evidence_enabled(), evidence_enabled());
}

TEST(EvidenceTest, ParseFlag)
{
  EXPECT_FALSE(detail::parse_evidence_flag(nullptr));
  EXPECT_FALSE(detail::parse_evidence_flag(""));
  EXPECT_FALSE(detail::parse_evidence_flag("0"));
  EXPECT_FALSE(detail::parse_evidence_flag("true"));
  EXPECT_FALSE(detail::parse_evidence_flag("11"));
  EXPECT_FALSE(detail::parse_evidence_flag(" 1"));
  EXPECT_TRUE(detail::parse_evidence_flag("1"));
}

TEST(EvidenceTest, JoinFields)
{
  std::array<std::string_view, 4> const task_fields{
    "gqe_task", "r12.join_probe#3", "next", "gqe::qep::hash_join_probe_task"};
  EXPECT_EQ(detail::join_evidence_fields(task_fields),
            "gqe_task:r12.join_probe#3:next:gqe::qep::hash_join_probe_task");

  std::array<std::string_view, 3> const empty_middle{"a", "", "c"};
  EXPECT_EQ(detail::join_evidence_fields(empty_middle), "a::c");

  std::array<std::string_view, 1> const single{"only"};
  EXPECT_EQ(detail::join_evidence_fields(single), "only");

  EXPECT_EQ(detail::join_evidence_fields(std::span<std::string_view const>{}), "");
}

TEST(EvidenceTest, Number)
{
  EXPECT_EQ(std::string_view(evidence_number(0)), "0");
  EXPECT_EQ(std::string_view(evidence_number(42)), "42");
  EXPECT_EQ(std::string_view(evidence_number(18446744073709551615ULL)), "18446744073709551615");
}

TEST(EvidenceTest, NoexceptContract)
{
  static_assert(noexcept(evidence_enabled()));
  static_assert(noexcept(evidence_mark("category")));
  static_assert(noexcept(evidence_mark("category", std::string_view{"detail"})));
  static_assert(noexcept(evidence_log(std::string_view{"message"})));
  static_assert(noexcept(demangled_type_name(typeid(int))));
  static_assert(noexcept(evidence_record_loss()));
  static_assert(noexcept(evidence_begin_query()));
  static_assert(std::is_nothrow_constructible_v<evidence_range, char const*, std::string_view>);
  static_assert(std::is_nothrow_default_constructible_v<evidence_range>);
  static_assert(std::is_nothrow_destructible_v<evidence_range>);
  static_assert(!std::is_copy_constructible_v<evidence_range>);
  static_assert(!std::is_move_constructible_v<evidence_range>);
  static_assert(std::is_nothrow_constructible_v<evidence_task_call,
                                                std::string_view,
                                                char const*,
                                                char const*>);
  static_assert(std::is_nothrow_destructible_v<evidence_task_call>);
  SUCCEED();
}

TEST(EvidenceTest, MarksAreEmittedOnlyWhenEnabled)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  evidence_mark("test");
  evidence_mark("test", "detail");
  evidence_mark("test", std::string{"a"}, evidence_number(7), std::string_view{"b"});
  evidence_mark(nullptr, "ignored");
  evidence_log("evidence_test");
  auto const after = evidence_counter_snapshot();

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::mark, "gqe_evidence:test"},
      {detail::evidence_event::mark, "gqe_evidence:test:detail"},
      {detail::evidence_event::mark, "gqe_evidence:test:a:7:b"},
    };
    EXPECT_EQ(recorded_events(), expected);
    EXPECT_EQ(after.emitted - before.emitted, 3U);
    // The null category is the only lost record.
    EXPECT_EQ(after.lost - before.lost, 1U);
  } else {
    EXPECT_TRUE(recorded_events().empty());
    EXPECT_EQ(after.emitted, before.emitted);
    EXPECT_EQ(after.lost, before.lost);
  }
}

TEST(EvidenceTest, RangesAreBalanced)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const key{"r1.read"};
  {
    evidence_range const outer{"gqe_expr", key, evidence_number(3), "binary_op", "compute"};
    {
      evidence_range inner;
      inner.open("gqe_join_pred", "none", "site");
      inner.close();
      inner.close();
    }
  }
  auto const after = evidence_counter_snapshot();

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_expr:r1.read:3:binary_op:compute"},
      {detail::evidence_event::range_open, "gqe_join_pred:none:site"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
    EXPECT_EQ(after.emitted - before.emitted, 2U);
  } else {
    EXPECT_TRUE(recorded_events().empty());
    EXPECT_EQ(after.emitted, before.emitted);
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, TaskCallSetsAndRestoresLabel)
{
  sink_guard const guard;
  EXPECT_EQ(evidence_current_task_label(), "none");
  std::string const outer_label{"r2.join_probe#0"};
  std::string const inner_label{"x5@r2.join_probe#1"};
  {
    evidence_task_call outer{outer_label, "next", "outer_type"};
    EXPECT_EQ(evidence_current_task_label(), evidence_enabled() ? "r2.join_probe#0" : "none");
    {
      evidence_task_call const inner{inner_label, "finalize", "inner_type"};
      EXPECT_EQ(evidence_current_task_label(),
                evidence_enabled() ? "x5@r2.join_probe#1" : "none");
    }
    EXPECT_EQ(evidence_current_task_label(), evidence_enabled() ? "r2.join_probe#0" : "none");
    outer.close();
    EXPECT_EQ(evidence_current_task_label(), "none");
    outer.close();
  }
  EXPECT_EQ(evidence_current_task_label(), "none");

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_task:r2.join_probe#0:next:outer_type"},
      {detail::evidence_event::range_open, "gqe_task:x5@r2.join_probe#1:finalize:inner_type"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
}

TEST(EvidenceTest, ExpressionInventoryCoversEveryRootOnce)
{
  static_assert(noexcept(evidence_expression_inventory(0)));
  static_assert(noexcept(evidence_expression_outcome(0, "t", "m", "o")));
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r3.project#0"};
  {
    // A project call with three roots: a forwarded column, a computed root whose masked attempt
    // declines before its fallback, and a computed root over empty input.
    evidence_task_call const call{label, "next", "gqe::qep::project_task"};
    evidence_expression_inventory(3);
    evidence_expression_outcome(0, "column_reference", "project", "forwarded");
    {
      evidence_range const declined{
        "gqe_expr", evidence_current_task_label(), evidence_number(1), "binary_op", "masked"};
      evidence_expression_outcome(1, "binary_op", "masked", "declined");
    }
    {
      evidence_range const fallback{
        "gqe_expr", evidence_current_task_label(), evidence_number(1), "binary_op", "compute"};
    }
    {
      evidence_range const empty{
        "gqe_expr", evidence_current_task_label(), evidence_number(2), "cast", "empty"};
      evidence_expression_outcome(2, "cast", "empty", "empty");
    }
  }
  auto const after = evidence_counter_snapshot();

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_task:r3.project#0:next:gqe::qep::project_task"},
      {detail::evidence_event::mark, "gqe_evidence:expr_inventory:r3.project#0:3"},
      {detail::evidence_event::mark,
       "gqe_evidence:expr_outcome:r3.project#0:0:column_reference:project:forwarded"},
      {detail::evidence_event::range_open, "gqe_expr:r3.project#0:1:binary_op:masked"},
      {detail::evidence_event::mark,
       "gqe_evidence:expr_outcome:r3.project#0:1:binary_op:masked:declined"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_expr:r3.project#0:1:binary_op:compute"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_expr:r3.project#0:2:cast:empty"},
      {detail::evidence_event::mark, "gqe_evidence:expr_outcome:r3.project#0:2:cast:empty:empty"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
    EXPECT_EQ(after.emitted - before.emitted, 8U);
  } else {
    EXPECT_TRUE(recorded_events().empty());
    EXPECT_EQ(after.emitted, before.emitted);
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, ReplayOutcomeUsesCallLabel)
{
  sink_guard const guard;
  std::string const label{"x3@r2.aggregate_final#0"};
  for (char const* phase : {"initialize", "next"}) {
    // As in `intermediate_state_read_task`, the outcome reads the label of the enclosing call.
    evidence_task_call const call{label, phase, "gqe::qep::intermediate_state_read_task"};
    evidence_mark("call_outcome", evidence_current_task_label(), phase, "replay");
  }

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open,
       "gqe_task:x3@r2.aggregate_final#0:initialize:gqe::qep::intermediate_state_read_task"},
      {detail::evidence_event::mark,
       "gqe_evidence:call_outcome:x3@r2.aggregate_final#0:initialize:replay"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open,
       "gqe_task:x3@r2.aggregate_final#0:next:gqe::qep::intermediate_state_read_task"},
      {detail::evidence_event::mark,
       "gqe_evidence:call_outcome:x3@r2.aggregate_final#0:next:replay"},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
}

TEST(EvidenceTest, OperatorPlanAssignsSequentialSites)
{
  static_assert(noexcept(evidence_op_inventory(0)));
  static_assert(noexcept(evidence_op_outcome("gather", "skipped_empty")));
  static_assert(std::is_nothrow_default_constructible_v<evidence_op_range>);
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  {
    // Outside a plan, operator sites are inert.
    evidence_op_range outside;
    outside.open("gather");
    evidence_op_outcome("gather", "skipped_empty");
  }
  std::string const label{"r1.aggregate#0"};
  {
    evidence_task_call const call{label, "next", "gqe::qep::reduce_aggregate_task"};
    evidence_op_inventory(4);
    EXPECT_EQ(evidence_op_plan_active(), evidence_enabled());
    {
      evidence_op_range gather;
      gather.open("gather");
    }
    {
      evidence_op_range mask_count;
      mask_count.open("mask_count", /*skipped=*/true);
    }
    {
      evidence_op_range copy;
      copy.open_copy(evidence_copy_direction::h2d, 4096, evidence_copy_part::values);
    }
    {
      evidence_op_range reduce;
      reduce.open("reduce");
    }
  }
  EXPECT_FALSE(evidence_op_plan_active());
  auto const after = evidence_counter_snapshot();

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open,
       "gqe_task:r1.aggregate#0:next:gqe::qep::reduce_aggregate_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r1.aggregate#0:4"},
      {detail::evidence_event::range_open, "gqe_op:r1.aggregate#0:0:gather"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::mark,
       "gqe_evidence:op_outcome:r1.aggregate#0:1:mask_count:skipped_empty"},
      {detail::evidence_event::range_open,
       "gqe_op:r1.aggregate#0:2:copy:dir=h2d:bytes=4096:part=values"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_op:r1.aggregate#0:3:reduce"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

// CP4: a call whose sites are declared step by step. The first extension starts the plan, later
// ones add sites whose indices continue, and a zero extension before any plan does nothing.
TEST(EvidenceTest, InventoryExtensionsContinueTheSiteIndices)
{
  static_assert(noexcept(evidence_op_inventory_extend(0)));
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r5.read#0"};
  {
    evidence_task_call const call{label, "next", "gqe::storage::oneshot_in_memory_read_task"};
    evidence_op_inventory_extend(0);
    EXPECT_FALSE(evidence_op_plan_active());
    evidence_op_inventory_extend(1);
    {
      evidence_op_range copy;
      copy.open_copy(evidence_copy_direction::h2d, 64, evidence_copy_part::values);
    }
    evidence_op_inventory_extend(2);
    {
      evidence_op_range gather;
      gather.open("scan_gather");
    }
    evidence_op_outcome("gather", "skipped_empty");
    evidence_op_inventory_extend(0);
  }
  auto const after = evidence_counter_snapshot();
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open,
       "gqe_task:r5.read#0:next:gqe::storage::oneshot_in_memory_read_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r5.read#0:1"},
      {detail::evidence_event::range_open, "gqe_op:r5.read#0:0:copy:dir=h2d:bytes=64:part=values"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory_extend:r5.read#0:2:3"},
      {detail::evidence_event::range_open, "gqe_op:r5.read#0:1:scan_gather"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::mark, "gqe_evidence:op_outcome:r5.read#0:2:gather:skipped_empty"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory_extend:r5.read#0:0:3"},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);

  // An extension that declares more sites than the call takes is still a mismatch.
  auto const before_mismatch = evidence_counter_snapshot();
  {
    evidence_task_call const call{label, "next", "gqe::storage::oneshot_in_memory_read_task"};
    evidence_op_inventory_extend(1);
    evidence_op_inventory_extend(1);
    evidence_op_outcome("gather", "skipped_empty");
  }
  auto const after_mismatch = evidence_counter_snapshot();
  EXPECT_EQ(after_mismatch.lost - before_mismatch.lost, evidence_enabled() ? 1U : 0U);
}

TEST(EvidenceTest, OperatorPlanMismatchIsLost)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r1.gather#0"};
  {
    // One declared site is never taken.
    evidence_task_call const call{label, "next", "gqe::qep::gather_task"};
    evidence_op_inventory(1);
  }
  {
    // A site beyond the inventory is dropped.
    evidence_task_call const call{label, "next", "gqe::qep::gather_task"};
    evidence_op_inventory(0);
    evidence_op_range extra;
    extra.open("gather");
  }
  auto const after = evidence_counter_snapshot();
  EXPECT_EQ(after.lost - before.lost, evidence_enabled() ? 2U : 0U);
}

TEST(EvidenceTest, SuspendedPlanKeepsNestedSitesInert)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r2.gather#1"};
  {
    evidence_task_call const call{label, "next", "gqe::qep::gather_task"};
    evidence_op_inventory(1);
    evidence_op_range gather;
    gather.open("gather");
    {
      // A deferred source materializes inside the gather site.
      evidence_op_plan_suspension const suspension;
      EXPECT_FALSE(evidence_op_plan_active());
      evidence_op_range nested;
      nested.open_copy(evidence_copy_direction::h2d, 64, evidence_copy_part::chars);
    }
    EXPECT_EQ(evidence_op_plan_active(), evidence_enabled());
  }
  auto const after = evidence_counter_snapshot();

  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_task:r2.gather#1:next:gqe::qep::gather_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r2.gather#1:1"},
      {detail::evidence_event::range_open, "gqe_op:r2.gather#1:0:gather"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, QueryScopeResetsExpressionOrdinal)
{
  std::ignore = evidence_next_expression_ordinal();
  auto const start = evidence_begin_query();
  EXPECT_EQ(evidence_next_expression_ordinal(), 0U);
  EXPECT_EQ(evidence_next_expression_ordinal(), 1U);
  auto const now = evidence_counter_snapshot();
  EXPECT_EQ(now.emitted, start.emitted);
  EXPECT_EQ(now.lost, start.lost);
  evidence_end_query(start);
  EXPECT_EQ(evidence_counter_snapshot().lost, start.lost);
}

TEST(EvidenceTest, OverlappingQueriesAreLost)
{
  static_assert(noexcept(evidence_end_query(evidence_counters{})));
  auto const before = evidence_counter_snapshot();
  auto const first  = evidence_begin_query();
  auto const second = evidence_begin_query();
  evidence_end_query(second);
  evidence_end_query(first);
  // Both overlapping queries record a loss; a later serialized query records none.
  auto const third = evidence_begin_query();
  evidence_end_query(third);
  auto const after = evidence_counter_snapshot();
  EXPECT_EQ(after.lost - before.lost, evidence_enabled() ? 2U : 0U);
}

TEST(EvidenceTest, ZeroInventoryNamesItsReason)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r3.read#0"};
  {
    evidence_task_call const call{label, "next", "gqe::storage::read_task"};
    evidence_op_inventory(0, "end_of_stream");
  }
  {
    evidence_task_call const call{label, "next", "gqe::storage::read_task"};
    evidence_op_inventory(0);
  }
  auto const after = evidence_counter_snapshot();
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_task:r3.read#0:next:gqe::storage::read_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r3.read#0:0"},
      {detail::evidence_event::mark, "gqe_evidence:op_outcome:r3.read#0:-:none:end_of_stream"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_task:r3.read#0:next:gqe::storage::read_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r3.read#0:0"},
      {detail::evidence_event::mark, "gqe_evidence:op_outcome:r3.read#0:-:none:unexplained"},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, CountOnlyJoinMaterializationMarksItsInput)
{
  // The marks of `materialize_selective_join_output` for a count-only input, like those of the
  // other count-only paths (fetch, gather, reduce).
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r7.join_materialization#0"};
  {
    evidence_task_call const call{label, "next", "gqe::qep::join_materialization_task"};
    evidence_op_inventory(0, "count_only_input");
    evidence_op_input("count_only", 42);
  }
  auto const after = evidence_counter_snapshot();
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open,
       "gqe_task:r7.join_materialization#0:next:gqe::qep::join_materialization_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r7.join_materialization#0:0"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_outcome:r7.join_materialization#0:-:none:count_only_input"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_input:r7.join_materialization#0:count_only:rows=42"},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, PartsMemsetAndDispatchMarks)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r4.join#0"};
  {
    evidence_task_call const call{label, "finalize", "gqe::qep::mark_join_task"};
    evidence_op_inventory(5);
    {
      evidence_op_range memset;
      memset.open_memset(1000);
    }
    {
      evidence_op_range copy;
      copy.open_copy(evidence_copy_direction::d2d,
                     evidence_payload{.values = 80, .offsets = 44, .chars = 917});
    }
    {
      evidence_op_range concatenate;
      concatenate.open("concatenate", evidence_payload{.offsets = 8, .chars = 30});
    }
    {
      evidence_op_range groupby;
      groupby.open("groupby");
      evidence_op_dispatch("map_init");
      evidence_op_dispatch("compute_aggregates");
    }
    {
      evidence_op_range skipped;
      skipped.open_memset(0, /*skipped=*/true);
    }
    // Outside an operator range, dispatch marks are inert.
    evidence_op_dispatch("map_init");
  }
  auto const after = evidence_counter_snapshot();
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open,
       "gqe_task:r4.join#0:finalize:gqe::qep::mark_join_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r4.join#0:5"},
      {detail::evidence_event::range_open, "gqe_op:r4.join#0:0:memset:bytes=1000"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open,
       "gqe_op:r4.join#0:1:copy:dir=d2d:bytes=1041:part=values+offsets+chars"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r4.join#0:1:values:bytes=80"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r4.join#0:1:offsets:bytes=44"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r4.join#0:1:chars:bytes=917"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_op:r4.join#0:2:concatenate"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r4.join#0:2:offsets:bytes=8"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r4.join#0:2:chars:bytes=30"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_op:r4.join#0:3:groupby"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatch:r4.join#0:3:0:map_init"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_dispatch:r4.join#0:3:1:compute_aggregates"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatches:r4.join#0:3:2"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::mark, "gqe_evidence:op_outcome:r4.join#0:4:memset:skipped_empty"},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

// The call sequences of the v7.9 coverage sites (fetch slice and copy, null-mask copy, null fill,
// empty and zero-match probes, empty join predicate) with the existing protocol strings.
TEST(EvidenceTest, CoverageSitesUseExistingProtocol)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r2.fetch#0"};
  {
    evidence_task_call const call{label, "next", "gqe::qep::fetch_task"};
    evidence_op_inventory(6);
    {
      // `cudf::slice` without nullable columns.
      evidence_op_range slice;
      slice.open("other:slice", /*skipped=*/true, "view_only");
    }
    {
      // The copy of a nullable string column at character zero, a nullable sliced one, and a
      // string column without nulls at character zero.
      evidence_op_range copy;
      copy.open_copy(evidence_copy_direction::d2d, evidence_payload{.offsets = 8, .chars = 4});
      evidence_op_dispatch("null_count");
      evidence_op_dispatch("offsets_adjust_null_count");
      evidence_op_dispatch_skipped("offsets_adjust", "zero_offset");
    }
    {
      // `cudf::copy_bitmask` of an unsliced host mask.
      evidence_op_range mask;
      mask.open_copy(evidence_copy_direction::h2d, evidence_payload{.validity = 64});
    }
    {
      // A null fixed-width reduce result.
      evidence_op_range fill;
      fill.open_memset(64);
    }
    {
      // An empty probe side.
      evidence_op_range probe;
      probe.open("hash_probe", /*skipped=*/true);
    }
    {
      // A probe without matches, and a join predicate without candidates.
      evidence_op_range probe;
      probe.open("hash_probe");
      evidence_mark("host_count", "hash_join_probe_zero_matches");
      evidence_mark("join_pred_outcome",
                    evidence_current_task_label(),
                    "filter_join_indices_sources",
                    "skipped_empty");
    }
  }
  auto const after = evidence_counter_snapshot();
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_task:r2.fetch#0:next:gqe::qep::fetch_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r2.fetch#0:6"},
      {detail::evidence_event::mark, "gqe_evidence:op_outcome:r2.fetch#0:0:other:slice:view_only"},
      {detail::evidence_event::range_open,
       "gqe_op:r2.fetch#0:1:copy:dir=d2d:bytes=12:part=offsets+chars"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r2.fetch#0:1:offsets:bytes=8"},
      {detail::evidence_event::mark, "gqe_evidence:op_part:r2.fetch#0:1:chars:bytes=4"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatch:r2.fetch#0:1:0:null_count"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_dispatch:r2.fetch#0:1:1:offsets_adjust_null_count"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_dispatch_outcome:r2.fetch#0:1:2:offsets_adjust:zero_offset"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatches:r2.fetch#0:1:3"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open,
       "gqe_op:r2.fetch#0:2:copy:dir=h2d:bytes=64:part=validity"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_open, "gqe_op:r2.fetch#0:3:memset:bytes=64"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::mark,
       "gqe_evidence:op_outcome:r2.fetch#0:4:hash_probe:skipped_empty"},
      {detail::evidence_event::range_open, "gqe_op:r2.fetch#0:5:hash_probe"},
      {detail::evidence_event::mark, "gqe_evidence:host_count:hash_join_probe_zero_matches"},
      {detail::evidence_event::mark,
       "gqe_evidence:join_pred_outcome:r2.fetch#0:filter_join_indices_sources:skipped_empty"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, ExpressionDispatchScopeCountsDispatches)
{
  sink_guard const guard;
  std::string const label{"r5.filter#0"};
  {
    evidence_task_call const call{label, "next", "gqe::qep::filter_task"};
    // Outside a scope, expression dispatch marks are inert.
    evidence_expr_dispatch("cast");
    evidence_range expr{"gqe_expr", label, "7"};
    evidence_expr_dispatch_scope const scope{7};
    evidence_expr_dispatch("compute_column");
    evidence_expr_dispatch("cast");
  }
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open, "gqe_task:r5.filter#0:next:gqe::qep::filter_task"},
      {detail::evidence_event::range_open, "gqe_expr:r5.filter#0:7"},
      {detail::evidence_event::mark,
       "gqe_evidence:expr_dispatch:r5.filter#0:7:0:compute_column"},
      {detail::evidence_event::mark, "gqe_evidence:expr_dispatch:r5.filter#0:7:1:cast"},
      {detail::evidence_event::mark, "gqe_evidence:expr_dispatches:r5.filter#0:7:2"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
}

TEST(EvidenceTest, DetailsInputsSkippedStagesAndPlans)
{
  sink_guard const guard;
  auto const before = evidence_counter_snapshot();
  std::string const label{"r6.aggregate#0"};
  {
    evidence_task_call const call{label, "next", "gqe::qep::reduce_aggregate_task"};
    // Outside a plan, a detail is inert.
    evidence_op_detail("MIN", 0);
    evidence_op_inventory(2);
    evidence_op_input("masked", 7);
    // The detail names the next site without taking it.
    evidence_op_detail("COUNT_VALID", 1);
    {
      evidence_op_range reduce;
      reduce.open("reduce", /*skipped=*/true, "count_only:COUNT_VALID");
    }
    {
      evidence_op_range groupby;
      groupby.open("groupby");
      evidence_op_dispatch_skipped("active_keys", "no_mask");
      evidence_op_dispatch("map_init");
      {
        // A suspended scope hides the operator's dispatch context.
        evidence_op_plan_suspension const suspension;
        evidence_op_dispatch("insert");
      }
      evidence_op_dispatch("insert");
    }
    // After the last site, a detail is inert.
    evidence_op_detail("MAX", 2);
    std::array<char const*, 3> const plan{"compute_column", "like", "cast?"};
    evidence_expr_plan(3, plan);
    evidence_expr_plan(4, std::span<char const* const>{});
  }
  auto const after = evidence_counter_snapshot();
  if (evidence_enabled()) {
    std::vector<event> const expected{
      {detail::evidence_event::range_open,
       "gqe_task:r6.aggregate#0:next:gqe::qep::reduce_aggregate_task"},
      {detail::evidence_event::mark, "gqe_evidence:op_inventory:r6.aggregate#0:2"},
      {detail::evidence_event::mark, "gqe_evidence:op_input:r6.aggregate#0:masked:rows=7"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_inventory_detail:r6.aggregate#0:0:COUNT_VALID:1"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_outcome:r6.aggregate#0:0:reduce:count_only:COUNT_VALID"},
      {detail::evidence_event::range_open, "gqe_op:r6.aggregate#0:1:groupby"},
      {detail::evidence_event::mark,
       "gqe_evidence:op_dispatch_outcome:r6.aggregate#0:1:0:active_keys:no_mask"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatch:r6.aggregate#0:1:1:map_init"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatch:r6.aggregate#0:1:2:insert"},
      {detail::evidence_event::mark, "gqe_evidence:op_dispatches:r6.aggregate#0:1:3"},
      {detail::evidence_event::range_close, ""},
      {detail::evidence_event::mark,
       "gqe_evidence:expr_plan:r6.aggregate#0:3:2:compute_column:like:cast?"},
      {detail::evidence_event::mark, "gqe_evidence:expr_plan:r6.aggregate#0:4:0"},
      {detail::evidence_event::range_close, ""},
    };
    EXPECT_EQ(recorded_events(), expected);
  } else {
    EXPECT_TRUE(recorded_events().empty());
  }
  EXPECT_EQ(after.lost, before.lost);
}

TEST(EvidenceTest, OffsetSpanCountsSlicedCharacters)
{
  static_assert(noexcept(evidence_offset_span(0, 0)));
  auto const before = evidence_counter_snapshot();
  // A slice whose characters start at offset 1000 and end at 1450 spans 450 bytes.
  EXPECT_EQ(evidence_offset_span(1000, 1450), 450U);
  EXPECT_EQ(evidence_offset_span(0, 0), 0U);
  EXPECT_EQ(evidence_counter_snapshot().lost, before.lost);
  // Decreasing offsets are invalid: zero bytes and, when enabled, a lost record.
  EXPECT_EQ(evidence_offset_span(10, 4), 0U);
  EXPECT_EQ(evidence_counter_snapshot().lost - before.lost, evidence_enabled() ? 1U : 0U);
}

TEST(EvidenceTest, DemangledTypeName)
{
  evidence_test_derived const derived{};
  evidence_test_type const& base = derived;
  // The dynamic type is reported, not the static type of the reference.
  auto const name = demangled_type_name(typeid(base));
  EXPECT_NE(name.find("evidence_test_derived"), std::string::npos) << name;
  EXPECT_EQ(name.find("evidence_test_type"), std::string::npos) << name;
  EXPECT_EQ(demangled_type_name(typeid(int)), "int");
}

}  // namespace
}  // namespace gqe::utility
