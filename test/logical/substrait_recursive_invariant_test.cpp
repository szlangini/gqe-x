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

// CP5a: unit tests for gqe::recursive_invariance (which subplans of a recursive term read no work
// table) and for the parser's hand-off of hoist points to the invariant subplan handler. The
// analysis memoizes by address, so every relation analyzed lives as long as its analyzer (named
// variables, never temporaries).

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <proto/recursive_extension.pb.h>

#include <cudf/types.hpp>

#include <google/protobuf/message.h>
#include <google/protobuf/unknown_field_set.h>

#include <substrait/algebra.pb.h>
#include <substrait/plan.pb.h>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

using functions_type = gqe::recursive_invariance::function_names;

/// A read of the named table `nation` with columns `n_nationkey`, `n_regionkey`.
substrait::Rel read_nation()
{
  substrait::Rel rel;
  auto* read = rel.mutable_read();
  read->mutable_named_table()->add_names("nation");
  read->mutable_base_schema()->add_names("n_nationkey");
  read->mutable_base_schema()->add_names("n_regionkey");
  for (int i = 0; i < 2; ++i) {
    read->mutable_base_schema()->mutable_struct_()->add_types()->mutable_i64()->set_nullability(
      substrait::Type::NULLABILITY_REQUIRED);
  }
  return rel;
}

/// A read of the work table of the recursive query `id` (`ExtensionLeafRel gqe_work_table`).
substrait::Rel work_table(uint32_t id)
{
  gqe::proto::WorkTableExtension extension;
  extension.set_name("t");
  extension.set_id(id);
  substrait::Rel rel;
  auto* detail = rel.mutable_extension_leaf()->mutable_detail();
  detail->set_type_url("gqe_work_table");
  detail->set_value(extension.SerializeAsString());
  return rel;
}

/// A recursive query `id` (`ExtensionMultiRel gqe_recursive_query`).
substrait::Rel recursive_query(uint32_t id, substrait::Rel static_term, substrait::Rel term)
{
  gqe::proto::RecursiveQueryExtension extension;
  extension.set_name("r");
  extension.set_id(id);
  substrait::Rel rel;
  auto* multi  = rel.mutable_extension_multi();
  auto* detail = multi->mutable_detail();
  detail->set_type_url("gqe_recursive_query");
  detail->set_value(extension.SerializeAsString());
  *multi->add_inputs() = std::move(static_term);
  *multi->add_inputs() = std::move(term);
  return rel;
}

/// An inner join of `left` and `right` on `true`.
substrait::Rel join(substrait::Rel left, substrait::Rel right)
{
  substrait::Rel rel;
  auto* join_rel = rel.mutable_join();
  join_rel->set_type(substrait::JoinRel::JOIN_TYPE_INNER);
  *join_rel->mutable_left()  = std::move(left);
  *join_rel->mutable_right() = std::move(right);
  join_rel->mutable_expression()->mutable_literal()->set_boolean(true);
  return rel;
}

/// UNION ALL of `inputs`.
substrait::Rel union_all(std::vector<substrait::Rel> inputs)
{
  substrait::Rel rel;
  auto* set = rel.mutable_set();
  set->set_op(substrait::SetRel::SET_OP_UNION_ALL);
  for (auto& input : inputs) {
    *set->add_inputs() = std::move(input);
  }
  return rel;
}

/// An aggregate without keys and measures over `input`.
substrait::Rel aggregate(substrait::Rel input)
{
  substrait::Rel rel;
  *rel.mutable_aggregate()->mutable_input() = std::move(input);
  return rel;
}

/// A filter over `input` with `condition`.
substrait::Rel filter(substrait::Rel input, substrait::Expression condition)
{
  substrait::Rel rel;
  *rel.mutable_filter()->mutable_input()     = std::move(input);
  *rel.mutable_filter()->mutable_condition() = std::move(condition);
  return rel;
}

/// A projection of `input` that appends the call of function `anchor` on column 0.
substrait::Rel project_call(substrait::Rel input, uint32_t anchor)
{
  substrait::Rel rel;
  auto* project             = rel.mutable_project();
  *project->mutable_input() = std::move(input);
  auto* call                = project->add_expressions()->mutable_scalar_function();
  call->set_function_reference(anchor);
  auto* argument = call->add_arguments()->mutable_value()->mutable_selection();
  argument->mutable_direct_reference()->mutable_struct_field()->set_field(0);
  return rel;
}

/// A projection of `input` that passes column 0 through.
substrait::Rel project(substrait::Rel input)
{
  substrait::Rel rel;
  *rel.mutable_project()->mutable_input() = std::move(input);
  auto* column = rel.mutable_project()->add_expressions()->mutable_selection();
  column->mutable_direct_reference()->mutable_struct_field()->set_field(0);
  return rel;
}

/// A condition `EXISTS (subquery)`-like scalar subquery over `input`.
substrait::Expression subquery_over(substrait::Rel input)
{
  substrait::Expression expression;
  *expression.mutable_subquery()->mutable_scalar()->mutable_input() = std::move(input);
  return expression;
}

/// The invariant join-and-aggregate of nation with itself.
substrait::Rel heavy() { return aggregate(join(read_nation(), read_nation())); }

/// The invariant `nation UNION ALL nation`, with the columns of nation.
substrait::Rel heavy_union() { return union_all({read_nation(), read_nation()}); }

}  // namespace

TEST(RecursiveInvarianceTest, JoinsAndAggregatesOfBaseTablesAreHoistPoints)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  auto const rel = heavy();
  EXPECT_TRUE(invariance.is_invariant(rel, functions));
  EXPECT_TRUE(invariance.is_hoist_point(rel, functions));
  auto const both = union_all({read_nation(), read_nation()});
  EXPECT_TRUE(invariance.is_hoist_point(both, functions));
}

TEST(RecursiveInvarianceTest, PlainReadsAreInvariantButNoHoistPoints)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  auto const read = read_nation();
  EXPECT_TRUE(invariance.is_invariant(read, functions));
  EXPECT_FALSE(invariance.is_hoist_point(read, functions));
  substrait::Expression truth;
  truth.mutable_literal()->set_boolean(true);
  auto const filtered = project(filter(read_nation(), truth));
  EXPECT_TRUE(invariance.is_invariant(filtered, functions));
  EXPECT_FALSE(invariance.is_hoist_point(filtered, functions));
}

TEST(RecursiveInvarianceTest, AWorkTableAnywhereBelowIsFree)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  // The work table deep under a projection, a filter and a join.
  substrait::Expression truth;
  truth.mutable_literal()->set_boolean(true);
  auto const deep = project(filter(join(read_nation(), project(work_table(1))), truth));
  EXPECT_FALSE(invariance.is_invariant(deep, functions));
  EXPECT_EQ(invariance.analyze(deep, functions).free_work_tables, (std::set<uint32_t>{1}));
  EXPECT_FALSE(invariance.is_hoist_point(deep, functions));
  // Its invariant sibling is a hoist point by itself.
  auto const term = join(work_table(1), heavy());
  EXPECT_FALSE(invariance.is_hoist_point(term, functions));
  EXPECT_TRUE(invariance.is_hoist_point(term.join().right(), functions));
  EXPECT_FALSE(invariance.is_invariant(term.join().left(), functions));
}

TEST(RecursiveInvarianceTest, ANestedRecursiveQueryBindsOnlyItsOwnWorkTable)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  // Reads only its own work table: invariant, and a hoist point.
  auto const own = recursive_query(2, read_nation(), join(work_table(2), read_nation()));
  EXPECT_TRUE(invariance.is_invariant(own, functions));
  EXPECT_TRUE(invariance.is_hoist_point(own, functions));
  // Reads the outer work table 1 in its static term, or in its recursive term.
  auto const in_static = recursive_query(2, project(work_table(1)), work_table(2));
  EXPECT_EQ(invariance.analyze(in_static, functions).free_work_tables, (std::set<uint32_t>{1}));
  auto const in_term = recursive_query(2, read_nation(), join(work_table(2), work_table(1)));
  EXPECT_EQ(invariance.analyze(in_term, functions).free_work_tables, (std::set<uint32_t>{1}));
  // Its own work table in its static term is not bound there.
  auto const own_in_static = recursive_query(2, work_table(2), read_nation());
  EXPECT_FALSE(invariance.is_invariant(own_in_static, functions));
}

TEST(RecursiveInvarianceTest, AWorkTableInAnExpressionSubqueryIsFree)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  auto const rel = aggregate(filter(read_nation(), subquery_over(project(work_table(1)))));
  EXPECT_EQ(invariance.analyze(rel, functions).free_work_tables, (std::set<uint32_t>{1}));
  EXPECT_FALSE(invariance.is_hoist_point(rel, functions));
}

TEST(RecursiveInvarianceTest, UnknownExtensionsAndRelationsFailClosed)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  auto other = work_table(1);
  other.mutable_extension_leaf()->mutable_detail()->set_type_url("other_extension");
  auto const over_other = aggregate(std::move(other));
  EXPECT_FALSE(invariance.is_invariant(over_other, functions));
  auto malformed = recursive_query(2, read_nation(), read_nation());
  malformed.mutable_extension_multi()->mutable_detail()->set_value("\xff\xff\xff");
  EXPECT_FALSE(invariance.is_invariant(malformed, functions));
  substrait::Rel cross;
  *cross.mutable_cross()->mutable_left()  = read_nation();
  *cross.mutable_cross()->mutable_right() = read_nation();
  auto const over_cross = aggregate(std::move(cross));
  EXPECT_FALSE(invariance.is_invariant(over_cross, functions));
  // A reference to an enclosing query's row.
  substrait::Expression outer;
  auto* reference = outer.mutable_selection();
  reference->mutable_direct_reference()->mutable_struct_field()->set_field(0);
  reference->mutable_outer_reference()->set_steps_out(1);
  auto const over_outer = aggregate(filter(read_nation(), outer));
  EXPECT_FALSE(invariance.is_invariant(over_outer, functions));
}

TEST(RecursiveInvarianceTest, OnlyListedDeterministicFunctionsAreInvariant)
{
  gqe::recursive_invariance invariance;
  // Anchor 0 is proto3's default value, which reflection does not list.
  functions_type const functions{{0, "add:i64_i64"},
                                 {1, "random:"},
                                 {2, "any_value:any"},
                                 {3, "some_new_function:i64"},
                                 {4, ""}};
  auto const add_call        = project_call(heavy(), 0);
  auto const random_call     = project_call(heavy(), 1);
  auto const any_value_call  = project_call(heavy(), 2);
  auto const declared_call   = project_call(heavy(), 3);
  auto const empty_name_call = project_call(heavy(), 4);
  auto const undeclared_call = project_call(heavy(), 7);
  EXPECT_TRUE(invariance.is_hoist_point(add_call, functions));
  EXPECT_FALSE(invariance.is_invariant(random_call, functions));
  EXPECT_FALSE(invariance.is_invariant(any_value_call, functions));
  // Declared in the plan, but not on the list.
  EXPECT_FALSE(invariance.is_invariant(declared_call, functions));
  EXPECT_FALSE(invariance.is_invariant(empty_name_call, functions));
  EXPECT_FALSE(invariance.is_invariant(undeclared_call, functions));
  using gqe::recursive_invariance;
  EXPECT_TRUE(recursive_invariance::is_deterministic_function("add:i64_i64"));
  EXPECT_TRUE(recursive_invariance::is_deterministic_function("sum"));
  EXPECT_TRUE(recursive_invariance::is_deterministic_function("gqe_decimal_scale:dec"));
  for (auto const* name : {"random:",
                           "gen_random_uuid",
                           "randomize_nothing",
                           "any_value",
                           "row_number",
                           "lag",
                           "",
                           ":i64",
                           "Add"}) {
    EXPECT_FALSE(recursive_invariance::is_deterministic_function(name)) << name;
  }
}

TEST(RecursiveInvarianceTest, WindowsFetchesAndSortComparatorsFailClosed)
{
  gqe::recursive_invariance invariance;
  functions_type const functions{{0, "sum"}};
  // A window function, even of a listed name.
  auto windowed = heavy();
  {
    substrait::Rel rel;
    *rel.mutable_project()->mutable_input() = std::move(windowed);
    rel.mutable_project()->add_expressions()->mutable_window_function()->set_function_reference(0);
    windowed = std::move(rel);
  }
  auto const window_call = windowed;
  EXPECT_FALSE(invariance.is_invariant(window_call, functions));
  // A Fetch, also over a sort.
  substrait::Rel fetch;
  *fetch.mutable_fetch()->mutable_input() = heavy();
  fetch.mutable_fetch()->mutable_count_expr()->mutable_literal()->set_i64(1);
  auto const unordered = fetch;
  EXPECT_FALSE(invariance.is_invariant(unordered, functions));
  EXPECT_TRUE(invariance.is_hoist_point(unordered.fetch().input(), functions));
  substrait::Rel sorted;
  *sorted.mutable_sort()->mutable_input() = heavy();
  sorted.mutable_sort()->add_sorts()->set_direction(
    substrait::SortField::SORT_DIRECTION_ASC_NULLS_LAST);
  substrait::Rel ordered;
  *ordered.mutable_fetch()->mutable_input() = sorted;
  ordered.mutable_fetch()->mutable_count_expr()->mutable_literal()->set_i64(1);
  auto const top = aggregate(ordered);
  EXPECT_FALSE(invariance.is_invariant(top, functions));
  // The ORDER BY stays with its LIMIT: the Sort below the Fetch is invariant but no hoist point;
  // its input is one.
  auto const& kept_sort = top.aggregate().input().fetch().input();
  EXPECT_TRUE(invariance.is_invariant(kept_sort, functions));
  EXPECT_FALSE(invariance.is_hoist_point(kept_sort, functions));
  EXPECT_TRUE(invariance.is_hoist_point(kept_sort.sort().input(), functions));
  // The same alone (not below a Fetch) is a hoist point.
  EXPECT_TRUE(invariance.is_hoist_point(sorted, functions));
  // Also with a projection between the Fetch and the Sort.
  substrait::Rel projected_fetch;
  *projected_fetch.mutable_fetch()->mutable_input() = project(sorted);
  projected_fetch.mutable_fetch()->mutable_count_expr()->mutable_literal()->set_i64(1);
  auto const projected_top = projected_fetch;
  EXPECT_FALSE(invariance.is_invariant(projected_top, functions));
  auto const& kept_project = projected_top.fetch().input();
  EXPECT_FALSE(invariance.is_hoist_point(kept_project, functions));
  EXPECT_FALSE(invariance.is_hoist_point(kept_project.project().input(), functions));
  EXPECT_TRUE(
    invariance.is_hoist_point(kept_project.project().input().sort().input(), functions));
  // A sort by a custom comparison function.
  substrait::Rel custom;
  *custom.mutable_sort()->mutable_input() = heavy();
  custom.mutable_sort()->add_sorts()->set_comparison_function_reference(0);
  auto const custom_sort = custom;
  EXPECT_FALSE(invariance.is_invariant(custom_sort, functions));
}

TEST(RecursiveInvarianceTest, InternalTablesAndExtensionTablesFailClosed)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  EXPECT_TRUE(gqe::recursive_invariance::is_internal_table("_gqe_table_stats"));
  EXPECT_TRUE(gqe::recursive_invariance::is_internal_table("__gqe_recursive_7"));
  EXPECT_FALSE(gqe::recursive_invariance::is_internal_table("nation"));
  EXPECT_FALSE(gqe::recursive_invariance::is_internal_table("gqe_nation"));
  auto stats = read_nation();
  stats.mutable_read()->mutable_named_table()->set_names(0, "_gqe_table_stats");
  auto const over_stats = join(read_nation(), stats);
  EXPECT_FALSE(invariance.is_invariant(over_stats, functions));
  auto temporary = read_nation();
  temporary.mutable_read()->mutable_named_table()->set_names(0, "__gqe_recursive_3");
  auto const over_temporary = aggregate(temporary);
  EXPECT_FALSE(invariance.is_invariant(over_temporary, functions));
  auto extension_read = read_nation();
  extension_read.mutable_read()->mutable_extension_table()->mutable_detail()->set_type_url("x");
  auto const over_extension = aggregate(extension_read);
  EXPECT_FALSE(invariance.is_invariant(over_extension, functions));
}

TEST(RecursiveInvarianceTest, UnknownFieldsFailClosed)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  // Field 999 is defined by no Substrait message: a newer field, or a newer relation kind.
  auto const with_unknown = [](google::protobuf::Message& message) {
    message.GetReflection()->MutableUnknownFields(&message)->AddVarint(999, 1);
  };
  auto in_relation = heavy();
  with_unknown(in_relation);
  auto const unknown_relation = in_relation;
  EXPECT_FALSE(invariance.is_invariant(unknown_relation, functions));
  auto in_join = heavy();
  with_unknown(*in_join.mutable_aggregate()->mutable_input()->mutable_join());
  auto const unknown_join = in_join;
  EXPECT_FALSE(invariance.is_invariant(unknown_join, functions));
  auto in_expression = heavy();
  with_unknown(
    *in_expression.mutable_aggregate()->mutable_input()->mutable_join()->mutable_expression());
  auto const unknown_expression = in_expression;
  EXPECT_FALSE(invariance.is_invariant(unknown_expression, functions));
  // In the extension's own message.
  gqe::proto::RecursiveQueryExtension extension;
  extension.set_name("r");
  extension.set_id(2);
  with_unknown(extension);
  auto in_extension = recursive_query(2, read_nation(), join(work_table(2), read_nation()));
  in_extension.mutable_extension_multi()->mutable_detail()->set_value(
    extension.SerializeAsString());
  auto const unknown_extension = in_extension;
  EXPECT_FALSE(invariance.is_invariant(unknown_extension, functions));
  auto in_multi = recursive_query(2, read_nation(), join(work_table(2), read_nation()));
  with_unknown(*in_multi.mutable_extension_multi());
  auto const unknown_multi = in_multi;
  EXPECT_FALSE(invariance.is_invariant(unknown_multi, functions));
  // The same relations without them are invariant.
  auto const plain = recursive_query(2, read_nation(), join(work_table(2), read_nation()));
  EXPECT_TRUE(invariance.is_invariant(plain, functions));
}

/// CP5a: GQE_RECURSIVE_INVARIANT_MAX_BYTES takes only a full unsigned decimal up to INT64_MAX.
TEST(RecursiveInvariantMaxBytesTest, ParsesOnlyAFullUnsignedByteCount)
{
  constexpr char const* name = "GQE_RECURSIVE_INVARIANT_MAX_BYTES";
  std::optional<std::string> saved;
  if (auto const* value = std::getenv(name); value != nullptr) { saved = value; }
  auto const defaults = gqe::make_optimization_parameters(true).recursive_invariant_max_bytes;
  EXPECT_EQ(defaults, std::size_t{4} << 30);
  auto const parsed = [&](char const* value) {
    setenv(name, value, /*overwrite=*/1);
    return gqe::make_optimization_parameters(false).recursive_invariant_max_bytes;
  };
  EXPECT_EQ(parsed("0"), 0U);
  EXPECT_EQ(parsed("1"), 1U);
  EXPECT_EQ(parsed("4294967296"), std::size_t{4} << 30);
  EXPECT_EQ(parsed("9223372036854775807"), std::size_t{9223372036854775807ULL});
  for (auto const* invalid : {"",
                              "-1",
                              "+5",
                              " 5",
                              "5 ",
                              "12abc",
                              "0x10",
                              "1e9",
                              "9223372036854775808",
                              "18446744073709551615",
                              "99999999999999999999999"}) {
    EXPECT_EQ(parsed(invalid), defaults) << "'" << invalid << "'";
  }
  if (saved) {
    setenv(name, saved->c_str(), /*overwrite=*/1);
  } else {
    unsetenv(name);
  }
}

namespace {

/// An aggregate over heavy() with one measure: function `anchor` with result type `fp64` or I64.
substrait::Rel measured(uint32_t anchor, bool fp64, bool declare_type = true)
{
  substrait::Rel rel = heavy();
  auto* measure      = rel.mutable_aggregate()->add_measures()->mutable_measure();
  measure->set_function_reference(anchor);
  if (declare_type) {
    if (fp64) {
      measure->mutable_output_type()->mutable_fp64();
    } else {
      measure->mutable_output_type()->mutable_i64();
    }
  }
  return rel;
}

}  // namespace

TEST(RecursiveInvarianceTest, FloatingPointAccumulationsAreNotInvariant)
{
  gqe::recursive_invariance invariance;
  functions_type const functions{{1, "sum:i64"},
                                 {2, "avg:fp64"},
                                 {3, "stddev:i64"},
                                 {4, "variance:i64"},
                                 {5, "min:fp64"},
                                 {6, "count"}};
  auto const integer_sum = measured(1, false);
  auto const float_sum   = measured(1, true);
  auto const untyped_sum = measured(1, false, /*declare_type=*/false);
  auto const float_avg   = measured(2, true);
  auto const integer_avg = measured(2, false);
  auto const stddev      = measured(3, true);
  auto const variance    = measured(4, true);
  auto const float_min   = measured(5, true);
  auto const count       = measured(6, false);
  EXPECT_TRUE(invariance.is_hoist_point(integer_sum, functions));
  EXPECT_FALSE(invariance.is_invariant(float_sum, functions));
  // No declared result type: the node manager checks the parsed relation's argument types.
  EXPECT_TRUE(invariance.is_hoist_point(untyped_sum, functions));
  EXPECT_FALSE(invariance.is_invariant(float_avg, functions));
  EXPECT_TRUE(invariance.is_hoist_point(integer_avg, functions));
  EXPECT_FALSE(invariance.is_invariant(stddev, functions));
  EXPECT_FALSE(invariance.is_invariant(variance, functions));
  // MIN and MAX of floating point, and COUNT, do not accumulate.
  EXPECT_TRUE(invariance.is_hoist_point(float_min, functions));
  EXPECT_TRUE(invariance.is_hoist_point(count, functions));
}

TEST(RecursiveInvarianceTest, UnknownFieldsInTheExtensionWrapperFailClosed)
{
  gqe::recursive_invariance invariance;
  functions_type const functions;
  auto in_multi_any = recursive_query(2, read_nation(), join(work_table(2), read_nation()));
  in_multi_any.mutable_extension_multi()
    ->mutable_detail()
    ->GetReflection()
    ->MutableUnknownFields(in_multi_any.mutable_extension_multi()->mutable_detail())
    ->AddVarint(999, 1);
  auto const unknown_multi_any = in_multi_any;
  EXPECT_FALSE(invariance.is_invariant(unknown_multi_any, functions));
  auto in_leaf_any = work_table(2);
  in_leaf_any.mutable_extension_leaf()
    ->mutable_detail()
    ->GetReflection()
    ->MutableUnknownFields(in_leaf_any.mutable_extension_leaf()->mutable_detail())
    ->AddVarint(999, 1);
  auto const unknown_leaf_any =
    recursive_query(2, read_nation(), join(std::move(in_leaf_any), read_nation()));
  EXPECT_FALSE(invariance.is_invariant(unknown_leaf_any, functions));
}

TEST(RecursiveInvarianceTest, FindsInternalTableReadsAnywhere)
{
  using gqe::recursive_invariance;
  substrait::Plan plain;
  *plain.add_relations()->mutable_root()->mutable_input() = heavy();
  EXPECT_FALSE(recursive_invariance::reads_internal_table(plain));
  // Deep in an expression subquery of another relation tree.
  auto stats = read_nation();
  stats.mutable_read()->mutable_named_table()->set_names(0, "_gqe_table_stats");
  substrait::Plan reading;
  *reading.add_relations()->mutable_root()->mutable_input() = heavy();
  *reading.add_relations()->mutable_root()->mutable_input() =
    aggregate(filter(read_nation(), subquery_over(project(stats))));
  EXPECT_TRUE(recursive_invariance::reads_internal_table(reading));
}

TEST(RecursiveInvarianceTest, EqualRelationsHaveEqualBytes)
{
  auto const first = heavy();
  substrait::Rel copy;
  copy.CopyFrom(first);
  auto const bytes = gqe::recursive_invariance::canonical_bytes(first);
  EXPECT_FALSE(bytes.empty());
  EXPECT_EQ(gqe::recursive_invariance::canonical_bytes(copy), bytes);
  auto const other = aggregate(join(read_nation(), project(read_nation())));
  EXPECT_NE(gqe::recursive_invariance::canonical_bytes(other), bytes);
  // FNV-1a 64 reference values.
  EXPECT_EQ(gqe::recursive_invariance::digest(""), "cbf29ce484222325");
  EXPECT_EQ(gqe::recursive_invariance::digest("a"), "af63dc4c8601ec8c");
  EXPECT_EQ(gqe::recursive_invariance::digest(bytes).size(), 16U);
}

/**
 * @brief The parser hands the maximal invariant subplans of a recursive term to the handler,
 * only while hoisting is on: in the term `(work table UNION ALL H) UNION ALL H'` with two equal
 * copies H, H' of `nation UNION ALL nation`, every parse offers H and H' (equal bytes), never the
 * unions with the work table, and the read the handler returns replaces each, with the same
 * column types.
 */
class SubstraitRecursiveInvariantTest : public ::testing::Test {
 protected:
  SubstraitRecursiveInvariantTest()
  {
    catalog_.register_table(
      "nation",
      {gqe::column_traits("n_nationkey", cudf::data_type(cudf::type_id::INT64)),
       gqe::column_traits("n_regionkey", cudf::data_type(cudf::type_id::INT64))},
      gqe::storage_kind::parquet_file{{"/nation"}},
      gqe::partitioning_schema_kind::automatic{});
  }

  gqe::task_manager_context task_manager_ctx{};
  gqe::catalog catalog_{&task_manager_ctx};
  gqe::optimization_parameters opt_params = gqe::make_optimization_parameters(true);
  gqe::substrait_parser parser{&catalog_, &opt_params};
};

TEST_F(SubstraitRecursiveInvariantTest, OffersMaximalInvariantSubplansOnlyWhileHoisting)
{
  auto const h = [] { return union_all({read_nation(), read_nation()}); };
  substrait::Plan plan;
  *plan.add_relations()->mutable_root()->mutable_input() =
    recursive_query(1, read_nation(), union_all({union_all({work_table(1), h()}), h()}));
  plan.mutable_relations(0)->mutable_root()->add_names("k");
  plan.mutable_relations(0)->mutable_root()->add_names("r");

  std::vector<std::string> offered;
  std::size_t offered_without_work_table = 0;
  parser.set_invariant_subplan_handler(
    [&](substrait::Rel const& rel,
        std::string const& bytes) -> std::unique_ptr<gqe::logical::relation> {
      offered.push_back(bytes);
      if (rel.has_set() && rel.set().inputs_size() == 2 && rel.set().inputs(0).has_read() &&
          rel.set().inputs(1).has_read()) {
        ++offered_without_work_table;
      }
      bool const was_hoisting = parser.set_hoist_invariants(false);
      std::shared_ptr<gqe::logical::relation> body = parser.parse_relation(rel);
      parser.set_hoist_invariants(was_hoisting);
      return std::make_unique<gqe::logical::read_relation>(
        std::vector<std::shared_ptr<gqe::logical::relation>>{},
        std::vector<std::string>{"c0", "c1"},
        body->data_types(),
        "__hoisted",
        nullptr);
    });
  std::size_t parses = 0;
  parser.set_recursive_query_handler(
    [&](gqe::recursive_query_command const& command) -> std::unique_ptr<gqe::logical::relation> {
      std::shared_ptr<gqe::logical::relation> static_term =
        parser.parse_relation(*command.static_term);
      auto const types = static_term->data_types();
      parser.bind_work_table(command.id, {"__work", {"n_nationkey", "n_regionkey"}, types});
      // The static term is parsed with hoisting off: nothing was offered.
      EXPECT_TRUE(offered.empty());
      for (int iteration = 1; iteration <= 2; ++iteration) {
        bool const was_hoisting = parser.set_hoist_invariants(true);
        std::shared_ptr<gqe::logical::relation> term =
          parser.parse_relation(*command.recursive_term);
        parser.set_hoist_invariants(was_hoisting);
        EXPECT_EQ(term->data_types(), types);
        ++parses;
      }
      // Hoisting off: the same term offers nothing.
      auto const offered_before = offered.size();
      std::shared_ptr<gqe::logical::relation> unhoisted =
        parser.parse_relation(*command.recursive_term);
      EXPECT_EQ(offered.size(), offered_before);
      EXPECT_EQ(unhoisted->data_types(), types);
      parser.unbind_work_table(command.id);
      return std::make_unique<gqe::logical::read_relation>(
        std::vector<std::shared_ptr<gqe::logical::relation>>{},
        std::vector<std::string>{"n_nationkey", "n_regionkey"},
        types,
        "__result",
        nullptr);
    });

  std::string binary;
  ASSERT_TRUE(plan.SerializeToString(&binary));
  auto const queries = parser.from_binary(binary.data(), binary.size());
  ASSERT_EQ(queries.size(), 1U);
  EXPECT_EQ(parses, 2U);
  // Two copies per parse, both offered, nothing else.
  ASSERT_EQ(offered.size(), 4U);
  EXPECT_EQ(offered_without_work_table, 4U);
  EXPECT_EQ(std::set<std::string>(offered.begin(), offered.end()).size(), 1U);
}

/**
 * @brief A plan that reads an internal table anywhere (here `_gqe_table_stats`, in another
 * relation tree) hoists nothing: the read could see the temporary tables of hoisted subplans. The
 * same plan without that read offers its hoist point.
 */
TEST_F(SubstraitRecursiveInvariantTest, HoistsNothingInAPlanThatReadsAnInternalTable)
{
  catalog_.register_table(
    "_gqe_table_stats",
    {gqe::column_traits("n_nationkey", cudf::data_type(cudf::type_id::INT64)),
     gqe::column_traits("n_regionkey", cudf::data_type(cudf::type_id::INT64))},
    gqe::storage_kind::parquet_file{{"/stats"}},
    gqe::partitioning_schema_kind::automatic{});
  for (bool const reads_stats : {false, true}) {
    substrait::Plan plan;
    auto* root = plan.add_relations()->mutable_root();
    *root->mutable_input() =
      recursive_query(1, read_nation(), union_all({work_table(1), heavy_union()}));
    root->add_names("k");
    root->add_names("r");
    if (reads_stats) {
      auto stats = read_nation();
      stats.mutable_read()->mutable_named_table()->set_names(0, "_gqe_table_stats");
      auto* stats_root             = plan.add_relations()->mutable_root();
      *stats_root->mutable_input() = std::move(stats);
      stats_root->add_names("k");
      stats_root->add_names("r");
    }
    std::size_t offered = 0;
    parser.set_invariant_subplan_handler(
      [&](substrait::Rel const& rel,
          std::string const&) -> std::unique_ptr<gqe::logical::relation> {
        ++offered;
        bool const was_hoisting = parser.set_hoist_invariants(false);
        std::shared_ptr<gqe::logical::relation> body = parser.parse_relation(rel);
        parser.set_hoist_invariants(was_hoisting);
        return std::make_unique<gqe::logical::read_relation>(
          std::vector<std::shared_ptr<gqe::logical::relation>>{},
          std::vector<std::string>{"c0", "c1"},
          body->data_types(),
          "__hoisted",
          nullptr);
      });
    parser.set_recursive_query_handler(
      [&](gqe::recursive_query_command const& command) -> std::unique_ptr<gqe::logical::relation> {
        std::shared_ptr<gqe::logical::relation> static_term =
          parser.parse_relation(*command.static_term);
        auto const types = static_term->data_types();
        parser.bind_work_table(command.id, {"__work", {"n_nationkey", "n_regionkey"}, types});
        bool const was_hoisting = parser.set_hoist_invariants(true);
        std::shared_ptr<gqe::logical::relation> term =
          parser.parse_relation(*command.recursive_term);
        parser.set_hoist_invariants(was_hoisting);
        parser.unbind_work_table(command.id);
        return std::make_unique<gqe::logical::read_relation>(
          std::vector<std::shared_ptr<gqe::logical::relation>>{},
          std::vector<std::string>{"n_nationkey", "n_regionkey"},
          types,
          "__result",
          nullptr);
      });
    std::string binary;
    ASSERT_TRUE(plan.SerializeToString(&binary));
    auto const queries = parser.from_binary(binary.data(), binary.size());
    EXPECT_EQ(queries.size(), reads_stats ? 2U : 1U);
    EXPECT_EQ(offered, reads_stats ? 0U : 1U) << "reads_stats " << reads_stats;
  }
}

