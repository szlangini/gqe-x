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

// Unit tests for Substrait JoinRels without an expression (cross joins, `ON TRUE`, uncorrelated
// scalar subqueries and EXISTS). The parser turns them into an equi-join on a constant key, which
// the existing join operators execute; a `literal_expression<bool>` condition reached no operator.

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/optimizer/statistics.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/storage/compression.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/tpch.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string const nation_base_schema =
  R"("baseSchema": {"names": ["n_nationkey", "n_name", "n_regionkey"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["nation"]})";

/** @brief Left input: `n_nationkey, n_regionkey`; right input: `n_name`. */
std::string const left_read =
  R"({"read": {)" + nation_base_schema +
  R"(, "projection": {"select": {"structItems": [{}, {"field": 2}]}}}})";
std::string const right_read = R"({"read": {)" + nation_base_schema +
                               R"(, "projection": {"select": {"structItems": [{"field": 1}]}}}})";

/** @brief `field(lhs) < field(rhs)`, with `lt` as extension function 0. */
std::string less_than(int lhs, int rhs)
{
  return R"({"scalarFunction": {"arguments": [
    {"value": {"selection": {"directReference": {"structField": {"field": )" +
         std::to_string(lhs) + R"(}}, "rootReference": {}}}},
    {"value": {"selection": {"directReference": {"structField": {"field": )" +
         std::to_string(rhs) + R"(}}, "rootReference": {}}}}],
    "outputType": {"bool": {"nullability": "NULLABILITY_NULLABLE"}}}})";
}

/**
 * @brief A JoinRel of `left_read` and `right_read` of type `type`, in the shape the
 * datafusion-substrait 52.5.0 producer emits for `FROM a, b` (no `expression`). `members` adds
 * further JoinRel fields.
 */
std::string join_plan(std::string const& type,
                      std::vector<std::string> const& names,
                      std::string const& members = "")
{
  std::string root_names;
  for (auto const& name : names) {
    root_names += (root_names.empty() ? "\"" : ", \"") + name + "\"";
  }
  return R"({"extensions": [{"extensionFunction": {"name": "lt"}}],
  "relations": [{"root": {"input": {"join": {"left": )" +
         left_read + R"(, "right": )" + right_read + R"(, "type": ")" + type + "\"" + members +
         R"(}}, "names": [)" + root_names + "]}}]}";
}

/** @brief The column index of `expression`, or -1 if it is no column reference. */
cudf::size_type column_index(gqe::expression const* expression)
{
  auto const* reference = dynamic_cast<gqe::column_reference_expression const*>(expression);
  return reference == nullptr ? -1 : reference->column_idx();
}

/**
 * @brief Check that `input` is `input_columns` forwarded columns plus the constant key, and return
 * the relation below the key project.
 */
gqe::logical::relation* expect_constant_key_input(gqe::logical::relation* input,
                                                  cudf::size_type input_columns)
{
  auto const* project = dynamic_cast<gqe::logical::project_relation const*>(input);
  EXPECT_NE(project, nullptr);
  if (project == nullptr) { return nullptr; }
  auto const expressions = project->const_output_expressions_unsafe();
  EXPECT_EQ(expressions.size(), static_cast<std::size_t>(input_columns) + 1);
  if (expressions.size() != static_cast<std::size_t>(input_columns) + 1) { return nullptr; }
  for (cudf::size_type column = 0; column < input_columns; ++column) {
    EXPECT_EQ(column_index(expressions[column]), column);
  }
  auto const* key = dynamic_cast<gqe::literal_expression<int32_t> const*>(expressions.back());
  EXPECT_NE(key, nullptr);
  if (key != nullptr) {
    EXPECT_EQ(key->value(), 0);
    EXPECT_FALSE(key->is_null());
  }
  auto const children = project->children_unsafe();
  EXPECT_EQ(children.size(), 1u);
  return children.empty() ? nullptr : children[0];
}

/**
 * @brief Check that `relation` is the constant-key equi-join of a 2-column left and a 1-column
 * right input, with the Substrait output columns `projection` and their types.
 */
void expect_constant_key_join(gqe::logical::relation const* relation,
                              gqe::join_type_type type,
                              std::vector<cudf::size_type> const& projection)
{
  auto const* join = dynamic_cast<gqe::logical::join_relation const*>(relation);
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->join_type(), type);

  // Joined layout: n_nationkey, n_regionkey, left key, n_name, right key.
  auto const* condition = dynamic_cast<gqe::binary_op_expression const*>(join->condition());
  ASSERT_NE(condition, nullptr) << "a keyless join must not keep a boolean literal condition";
  EXPECT_EQ(condition->binary_operator(), cudf::binary_operator::EQUAL);
  auto const operands = condition->children();
  ASSERT_EQ(operands.size(), 2u);
  EXPECT_EQ(column_index(operands[0]), 2);
  EXPECT_EQ(column_index(operands[1]), 4);
  EXPECT_EQ(join->projection_indices(), projection);

  auto const children = join->children_unsafe();
  ASSERT_EQ(children.size(), 2u);
  auto* const left  = expect_constant_key_input(children[0], 2);
  auto* const right = expect_constant_key_input(children[1], 1);
  ASSERT_NE(left, nullptr);
  ASSERT_NE(right, nullptr);
  EXPECT_NE(dynamic_cast<gqe::logical::read_relation const*>(left), nullptr);
  EXPECT_NE(dynamic_cast<gqe::logical::read_relation const*>(right), nullptr);

  // The keys do not reach the output: its types are those of the Substrait output columns.
  auto expected_types = left->data_types();
  if (type != gqe::join_type_type::left_semi && type != gqe::join_type_type::left_anti) {
    auto const right_types = right->data_types();
    expected_types.insert(expected_types.end(), right_types.begin(), right_types.end());
  }
  EXPECT_EQ(join->data_types(), expected_types);
}

/**
 * @brief A keyless JoinRel of type `type` with `region` (`r_regionkey, r_name`) on the left and
 * `nation` (`n_name`) on the right, as for `FROM region WHERE [NOT] EXISTS (... FROM nation)`.
 */
std::string region_nation_join_plan(std::string const& type)
{
  std::string const region_read = R"({"read": {"baseSchema": {
        "names": ["r_regionkey", "r_name", "r_comment"],
        "struct": {"nullability": "NULLABILITY_REQUIRED", "types": [
          {"i64": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}},
          {"string": {"nullability": "NULLABILITY_NULLABLE"}}]}},
      "namedTable": {"names": ["region"]},
      "projection": {"select": {"structItems": [{}, {"field": 1}]}}}})";
  return R"({"relations": [{"root": {"input": {"join": {"left": )" + region_read +
         R"(, "right": )" + right_read + R"(, "type": ")" + type +
         R"("}}, "names": ["k", "name"]}}]})";
}

}  // namespace

class SubstraitJoinTest : public gqe::test::BaseFixture {
 protected:
  SubstraitJoinTest()
  {
    auto const& table_definitions = gqe::utility::tpch::table_definitions(opms);
    for (auto const& [name, definition] : table_definitions) {
      catalog.register_table(name,
                             definition.columns,
                             gqe::storage_kind::parquet_file{{"/" + name}},
                             gqe::partitioning_schema_kind::automatic{},
                             definition.unique_keys);
    }
  }

  /** @brief Parse `plan`, which must hold one query, and return its root relation. */
  std::shared_ptr<gqe::logical::relation> parse(std::string const& plan)
  {
    gqe::substrait_parser parser(&catalog, &opms);
    auto parsed = parser.from_json(plan);
    EXPECT_EQ(parsed.size(), 1u);
    return parsed.empty() ? nullptr : parsed[0].relation;
  }

  gqe::optimization_parameters const opms = gqe::make_optimization_parameters(true);
  gqe::catalog catalog{get_task_manager_ctx()};
};

TEST_F(SubstraitJoinTest, KeylessInnerJoinIsAConstantKeyEquiJoin)
{
  auto const root = parse(join_plan("JOIN_TYPE_INNER", {"k", "r", "name"}));
  expect_constant_key_join(root.get(), gqe::join_type_type::inner, {0, 1, 3});
}

TEST_F(SubstraitJoinTest, KeylessLeftJoinIsAConstantKeyEquiJoin)
{
  auto const root = parse(join_plan("JOIN_TYPE_LEFT", {"k", "r", "name"}));
  expect_constant_key_join(root.get(), gqe::join_type_type::left, {0, 1, 3});
}

TEST_F(SubstraitJoinTest, KeylessSemiAndAntiJoinsAreConstantKeyEquiJoins)
{
  auto const semi = parse(join_plan("JOIN_TYPE_LEFT_SEMI", {"k", "r"}));
  expect_constant_key_join(semi.get(), gqe::join_type_type::left_semi, {0, 1});
  auto const anti = parse(join_plan("JOIN_TYPE_LEFT_ANTI", {"k", "r"}));
  expect_constant_key_join(anti.get(), gqe::join_type_type::left_anti, {0, 1});
}

TEST_F(SubstraitJoinTest, PostJoinFilterKeepsTheSubstraitColumnLayout)
{
  // `n_regionkey < n_nationkey` over the Substrait columns n_nationkey, n_regionkey, n_name.
  auto const root = parse(
    join_plan("JOIN_TYPE_INNER", {"k", "r", "name"}, R"(, "postJoinFilter": )" + less_than(1, 0)));
  auto const* filter = dynamic_cast<gqe::logical::filter_relation const*>(root.get());
  ASSERT_NE(filter, nullptr);
  auto const* condition = dynamic_cast<gqe::binary_op_expression const*>(filter->condition());
  ASSERT_NE(condition, nullptr);
  EXPECT_EQ(condition->binary_operator(), cudf::binary_operator::LESS);
  auto const operands = condition->children();
  ASSERT_EQ(operands.size(), 2u);
  EXPECT_EQ(column_index(operands[0]), 1);
  EXPECT_EQ(column_index(operands[1]), 0);
  auto const children = filter->children_unsafe();
  ASSERT_EQ(children.size(), 1u);
  expect_constant_key_join(children[0], gqe::join_type_type::inner, {0, 1, 3});
}

TEST_F(SubstraitJoinTest, PostJoinFilterReadsTheFirstRightColumn)
{
  // `n_name < n_name` over the Substrait columns n_nationkey, n_regionkey, n_name: field 2 is the
  // first right column. In the joined layout `left (2), left key, right (1), right key` it is
  // column 3, next to the INT32 left key at column 2; the join's projection must map the filter's
  // field 2 to n_name (STRING), not to the key.
  auto const root = parse(
    join_plan("JOIN_TYPE_INNER", {"k", "r", "name"}, R"(, "postJoinFilter": )" + less_than(2, 2)));
  auto const* filter = dynamic_cast<gqe::logical::filter_relation const*>(root.get());
  ASSERT_NE(filter, nullptr);
  auto const* condition = dynamic_cast<gqe::binary_op_expression const*>(filter->condition());
  ASSERT_NE(condition, nullptr);
  auto const operands = condition->children();
  ASSERT_EQ(operands.size(), 2u);
  EXPECT_EQ(column_index(operands[0]), 2);
  EXPECT_EQ(column_index(operands[1]), 2);

  auto const children = filter->children_unsafe();
  ASSERT_EQ(children.size(), 1u);
  expect_constant_key_join(children[0], gqe::join_type_type::inner, {0, 1, 3});
  auto const filter_input_types = children[0]->data_types();
  ASSERT_EQ(filter_input_types.size(), 3u);
  EXPECT_EQ(filter_input_types[2], cudf::data_type(cudf::type_id::STRING));
  EXPECT_EQ(condition->data_type(filter_input_types), cudf::data_type(cudf::type_id::BOOL8));
}

TEST_F(SubstraitJoinTest, JoinWithAnExpressionIsUnchanged)
{
  auto const root = parse(
    join_plan("JOIN_TYPE_INNER", {"k", "r", "name"}, R"(, "expression": )" + less_than(1, 0)));
  auto const* join = dynamic_cast<gqe::logical::join_relation const*>(root.get());
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->projection_indices(), (std::vector<cudf::size_type>{0, 1, 2}));
  auto const* condition = dynamic_cast<gqe::binary_op_expression const*>(join->condition());
  ASSERT_NE(condition, nullptr);
  EXPECT_EQ(condition->binary_operator(), cudf::binary_operator::LESS);
  for (auto* child : join->children_unsafe()) {
    EXPECT_NE(dynamic_cast<gqe::logical::read_relation const*>(child), nullptr);
  }
}

namespace {

/**
 * @brief Plan the keyless semi and anti joins of `region_nation_join_plan` with `region_rows` and
 * `nation_rows` as table statistics, and check the broadcast side and the mark join.
 */
void expect_keyless_semi_anti_policy(gqe::catalog& catalog,
                                     gqe::optimization_parameters const& opms,
                                     int region_rows,
                                     int nation_rows,
                                     bool is_broadcast_left)
{
  catalog.statistics("region")->add_rows(region_rows);
  catalog.statistics("nation")->add_rows(nation_rows);
  auto params               = opms;
  params.join_use_mark_join = true;
  for (auto const& [type, join_type] :
       {std::pair{"JOIN_TYPE_LEFT_SEMI", gqe::join_type_type::left_semi},
        std::pair{"JOIN_TYPE_LEFT_ANTI", gqe::join_type_type::left_anti}}) {
    gqe::substrait_parser parser(&catalog, &opms);
    auto const parsed = parser.from_json(region_nation_join_plan(type));
    ASSERT_EQ(parsed.size(), 1u);
    gqe::physical_plan_builder builder(&catalog, &params);
    auto const physical = builder.build(parsed[0].relation.get());
    auto const join =
      std::dynamic_pointer_cast<gqe::physical::broadcast_join_relation const>(physical);
    ASSERT_NE(join, nullptr) << type;
    EXPECT_EQ(join->join_type(), join_type);
    EXPECT_EQ(join->policy(),
              is_broadcast_left ? gqe::physical::broadcast_policy::left
                                : gqe::physical::broadcast_policy::right)
      << type;
    EXPECT_EQ(join->use_mark_join(), is_broadcast_left) << type;
    for (auto const* child : join->children_unsafe()) {
      EXPECT_NE(dynamic_cast<gqe::physical::project_relation const*>(child), nullptr)
        << type << ": each input carries the constant key";
    }
  }
}

}  // namespace

// The constant-key EXISTS join reaches the mark join: with the left input smaller than the right,
// plan_join broadcasts the left side and selects the mark join for semi and anti joins.
TEST_F(SubstraitJoinTest, KeylessSemiAndAntiJoinsUseTheMarkJoinWhenTheLeftIsSmaller)
{
  expect_keyless_semi_anti_policy(catalog, opms, 5, 25, /*is_broadcast_left=*/true);
}

// With the sizes swapped they broadcast the right side, without the mark join.
TEST_F(SubstraitJoinTest, KeylessSemiAndAntiJoinsBroadcastTheRightWhenItIsSmaller)
{
  expect_keyless_semi_anti_policy(catalog, opms, 25, 5, /*is_broadcast_left=*/false);
}

// H2 item 1: `from_plan` derives each relation's types once (`memoize_plan_types`). The parse with
// the memo serves stored types (it hits the store) and the parse without it does not; the parsed
// plan, its types and its printed form are the same.
TEST_F(SubstraitJoinTest, MemoizedPlanTypesParseTheSamePlan)
{
  std::size_t memoized_hits   = 0;
  std::size_t unmemoized_hits = 0;
  auto const parse_with       = [&](bool memoize, std::size_t& hits) {
    auto parameters               = gqe::make_optimization_parameters(true);
    parameters.memoize_plan_types = memoize;
    gqe::substrait_parser parser(&catalog, &parameters);
    auto const before = gqe::logical::data_types_memo_scope::hits_on_this_thread();
    auto parsed       = parser.from_json(join_plan(
      "JOIN_TYPE_INNER", {"k", "r", "name"}, R"(, "postJoinFilter": )" + less_than(1, 0)));
    hits              = gqe::logical::data_types_memo_scope::hits_on_this_thread() - before;
    EXPECT_EQ(parsed.size(), 1u);
    return parsed.empty() ? nullptr : parsed[0].relation;
  };
  EXPECT_TRUE(opms.memoize_plan_types);
  auto const memoized   = parse_with(true, memoized_hits);
  auto const unmemoized = parse_with(false, unmemoized_hits);
  ASSERT_NE(memoized, nullptr);
  ASSERT_NE(unmemoized, nullptr);
  // Observed during the parse: the memo served types; without it nothing was stored.
  EXPECT_GT(memoized_hits, 0u);
  EXPECT_EQ(unmemoized_hits, 0u);
  EXPECT_TRUE(*memoized == *unmemoized);
  EXPECT_EQ(memoized->data_types(), unmemoized->data_types());
  EXPECT_EQ(memoized->to_string(), unmemoized->to_string());

  // The parse's store ended with it: later requests derive the types afresh.
  gqe::logical::data_types_memo_scope const scope(/*enabled=*/true);
  EXPECT_TRUE(scope.owns_store());
  EXPECT_EQ(gqe::logical::data_types_of(*memoized), unmemoized->data_types());
  EXPECT_GT(scope.derivations(), 1u);
}
