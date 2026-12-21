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

#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/physical/aggregate.hpp>
#include <gqe/physical/bounded_hash_aggregate.hpp>
#include <gqe/physical/filter.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/project.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/sort.hpp>
#include <gqe/physical/top_k.hpp>
#include <gqe/physical/window.hpp>
#include <gqe/rpc/serialization/data_type.hpp>
#include <gqe/rpc/serialization/expression.hpp>
#include <gqe/rpc/serialization/physical_plan.hpp>
#include <gqe/types.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace gqe::rpc {
namespace {

std::shared_ptr<physical::read_relation> make_read(int num_columns           = 1,
                                                   cudf::type_id column_type = cudf::type_id::INT64)
{
  std::vector<std::string> column_names;
  std::vector<cudf::data_type> data_types;
  for (int i = 0; i < num_columns; ++i) {
    column_names.push_back("col" + std::to_string(i));
    data_types.emplace_back(column_type);
  }
  return std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::move(column_names),
    "t",
    nullptr,
    std::move(data_types));
}

std::shared_ptr<physical::broadcast_join_relation> make_broadcast_join(bool perfect_hashing,
                                                                       bool use_hash_map_cache,
                                                                       bool use_mark_join,
                                                                       bool use_like_shift_and)
{
  return std::make_shared<physical::broadcast_join_relation>(
    make_read(),
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    join_type_type::inner,
    nullptr,
    std::vector<cudf::size_type>{},
    physical::broadcast_policy::right,
    unique_keys_policy::none,
    perfect_hashing,
    nullptr,
    nullptr,
    use_hash_map_cache,
    use_mark_join,
    use_like_shift_and);
}

std::shared_ptr<physical::shuffle_join_relation> make_shuffle_join(bool perfect_hashing,
                                                                   bool use_like_shift_and)
{
  return std::make_shared<physical::shuffle_join_relation>(
    make_read(),
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    join_type_type::inner,
    nullptr,
    std::vector<cudf::size_type>{},
    unique_keys_policy::none,
    perfect_hashing,
    use_like_shift_and);
}

std::shared_ptr<physical::filter_relation> make_filter(bool use_like_shift_and)
{
  return std::make_shared<physical::filter_relation>(
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    nullptr,
    std::vector<cudf::size_type>{},
    use_like_shift_and);
}

proto::PhysicalRelation serialize_plan(std::shared_ptr<physical::relation> root)
{
  return serialize_physical_plan(physical::make_identified_plan(std::move(root)));
}

template <typename DecimalT>
std::shared_ptr<physical::filter_relation> make_decimal_filter(typename DecimalT::rep rep,
                                                               int32_t scale)
{
  using rep_t = typename DecimalT::rep;
  return std::make_shared<physical::filter_relation>(
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::make_unique<literal_expression<DecimalT>>(
      DecimalT{numeric::scaled_integer<rep_t>{rep, static_cast<numeric::scale_type>(scale)}}),
    std::vector<cudf::size_type>{});
}

template <typename DecimalT>
void expect_decimal_round_trip(typename DecimalT::rep rep, int32_t scale)
{
  auto original = make_decimal_filter<DecimalT>(rep, scale);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* f       = dynamic_cast<physical::filter_relation*>(restored.root().get());
  ASSERT_NE(f, nullptr);
  auto* lit = dynamic_cast<literal_expression<DecimalT>*>(f->condition_unsafe());
  ASSERT_NE(lit, nullptr);
  EXPECT_EQ(lit->value().value(), rep);
  EXPECT_EQ(lit->data_type({}).scale(), scale);
}

std::shared_ptr<physical::project_relation> make_project(bool use_like_shift_and)
{
  return std::make_shared<physical::project_relation>(
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::unique_ptr<expression>>{},
    use_like_shift_and);
}

std::shared_ptr<physical::concatenate_sort_relation> make_sort(bool use_like_shift_and)
{
  return std::make_shared<physical::concatenate_sort_relation>(
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::unique_ptr<expression>>{},
    std::vector<cudf::order>{},
    std::vector<cudf::null_order>{},
    use_like_shift_and);
}

std::shared_ptr<physical::concatenate_aggregate_relation> make_aggregate(bool perfect_hashing,
                                                                         bool use_like_shift_and)
{
  return std::make_shared<physical::concatenate_aggregate_relation>(
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::unique_ptr<expression>>{},
    std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<expression>>>{},
    nullptr,
    perfect_hashing,
    use_like_shift_and);
}

std::shared_ptr<physical::bounded_hash_aggregate_relation> make_bounded_hash_aggregate(
  std::vector<cudf::size_type> key_indices,
  std::vector<physical::bounded_hash_aggregate_relation::value_type> values,
  int64_t group_count_bound,
  std::optional<double> desired_load_factor = std::nullopt)
{
  return std::make_shared<physical::bounded_hash_aggregate_relation>(make_read(/*num_columns=*/4),
                                                                     std::move(key_indices),
                                                                     std::move(values),
                                                                     group_count_bound,
                                                                     desired_load_factor);
}

std::shared_ptr<physical::window_relation> make_window(bool use_like_shift_and)
{
  return std::make_shared<physical::window_relation>(
    make_read(),
    std::vector<std::shared_ptr<physical::relation>>{},
    cudf::aggregation::Kind::SUM,
    std::vector<std::unique_ptr<expression>>{},
    std::vector<std::unique_ptr<expression>>{},
    std::vector<std::unique_ptr<expression>>{},
    std::vector<std::unique_ptr<expression>>{},
    std::vector<cudf::order>{},
    window_frame_bound::type{window_frame_bound::unbounded{}},
    window_frame_bound::type{window_frame_bound::unbounded{}},
    use_like_shift_and);
}

}  // namespace

TEST(PhysicalPlanSerdesTest, BroadcastJoin_RoundTripUseHashMapCache_True)
{
  auto original = make_broadcast_join(false, true, false, false);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* j       = dynamic_cast<physical::broadcast_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);
  EXPECT_TRUE(j->use_hash_map_cache());
  EXPECT_FALSE(j->use_mark_join());
  EXPECT_FALSE(j->use_like_shift_and());
  EXPECT_FALSE(j->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, BroadcastJoin_RoundTripUseMarkJoin_True)
{
  auto original = make_broadcast_join(false, false, true, false);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* j       = dynamic_cast<physical::broadcast_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);
  EXPECT_FALSE(j->use_hash_map_cache());
  EXPECT_TRUE(j->use_mark_join());
  EXPECT_FALSE(j->use_like_shift_and());
  EXPECT_FALSE(j->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, BroadcastJoin_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_broadcast_join(false, false, false, true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* j       = dynamic_cast<physical::broadcast_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);
  EXPECT_FALSE(j->use_hash_map_cache());
  EXPECT_FALSE(j->use_mark_join());
  EXPECT_TRUE(j->use_like_shift_and());
  EXPECT_FALSE(j->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, BroadcastJoin_RoundTripPerfectHashing_True)
{
  auto original = make_broadcast_join(true, false, false, false);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* j       = dynamic_cast<physical::broadcast_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);
  EXPECT_FALSE(j->use_hash_map_cache());
  EXPECT_FALSE(j->use_mark_join());
  EXPECT_FALSE(j->use_like_shift_and());
  EXPECT_TRUE(j->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, BroadcastJoin_RoundTripAllFalseDefault)
{
  auto original = make_broadcast_join(false, false, false, false);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* j       = dynamic_cast<physical::broadcast_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);
  EXPECT_FALSE(j->use_hash_map_cache());
  EXPECT_FALSE(j->use_mark_join());
  EXPECT_FALSE(j->use_like_shift_and());
  EXPECT_FALSE(j->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, ShuffleJoin_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_shuffle_join(false, true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* j       = dynamic_cast<physical::shuffle_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);
  EXPECT_TRUE(j->use_like_shift_and());
  EXPECT_FALSE(j->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, Filter_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_filter(true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* f       = dynamic_cast<physical::filter_relation*>(restored.root().get());
  ASSERT_NE(f, nullptr);
  EXPECT_TRUE(f->use_like_shift_and());
}

TEST(PhysicalPlanSerdesTest, Project_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_project(true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_TRUE(p->use_like_shift_and());
}

// The task managers receive plans serialized: `abs` must come back as an `abs_expression` of its
// input's type, not fail as an unknown unary operator.
TEST(PhysicalPlanSerdesTest, Project_RoundTripAbs)
{
  std::vector<std::unique_ptr<expression>> output_expressions;
  output_expressions.push_back(
    std::make_unique<abs_expression>(std::make_shared<column_reference_expression>(0)));
  auto original = std::make_shared<physical::project_relation>(
    make_read(), std::vector<std::shared_ptr<physical::relation>>{}, std::move(output_expressions));
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  auto const expressions = p->output_expressions_unsafe();
  ASSERT_EQ(expressions.size(), 1u);
  auto const* abs = dynamic_cast<abs_expression const*>(expressions[0]);
  ASSERT_NE(abs, nullptr);
  EXPECT_EQ(abs->unary_operator(), cudf::unary_operator::ABS);
  EXPECT_EQ(p->output_data_types(),
            (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64)}));
}

// F37b (tgt085, Prod-DS query_62): DataFusion projects `Boolean(true) AS __always_true` for a
// decorrelated scalar COUNT subquery. The task managers receive plans serialized, so TRUE and FALSE
// must come back as BOOLEAN literals, not fail ("Visiting a generic literal_expression<T> is not
// implemented").
TEST(PhysicalPlanSerdesTest, Project_RoundTripBooleanLiterals)
{
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<column_reference_expression>(0));
  outputs.push_back(std::make_unique<literal_expression<bool>>(true));
  outputs.push_back(std::make_unique<literal_expression<bool>>(false));
  auto original = std::make_shared<physical::project_relation>(
    make_read(), std::vector<std::shared_ptr<physical::relation>>{}, std::move(outputs));
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  auto const expressions = p->output_expressions_unsafe();
  ASSERT_EQ(expressions.size(), 3u);
  for (std::size_t i = 1; i < 3; ++i) {
    auto const* literal = dynamic_cast<literal_expression<bool> const*>(expressions[i]);
    ASSERT_NE(literal, nullptr) << i;
    EXPECT_EQ(literal->value(), i == 1) << i;
    EXPECT_FALSE(literal->is_null()) << i;
  }
  EXPECT_EQ(p->output_data_types(),
            (std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                          cudf::data_type(cudf::type_id::BOOL8),
                                          cudf::data_type(cudf::type_id::BOOL8)}));
}

// F4'b: str_concat keeps all its arguments, the lengths keep their kind, over a STRING column
// (Codex F4'b r1 #4), with the output types STRING, INT64, INT64 before and after the round trip.
TEST(PhysicalPlanSerdesTest, Project_RoundTripStringFunctions)
{
  using kind        = scalar_function_expression::function_kind;
  auto const column = std::make_shared<column_reference_expression>(0);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(
    std::make_unique<str_concat_expression>(std::vector<std::shared_ptr<expression>>{
      column, std::make_shared<literal_expression<std::string>>("x"), column}));
  outputs.push_back(std::make_unique<string_length_expression>(kind::octet_length, column));
  outputs.push_back(std::make_unique<string_length_expression>(kind::character_length, column));
  std::vector<std::string> const expected{
    outputs[0]->to_string(), outputs[1]->to_string(), outputs[2]->to_string()};
  auto original =
    std::make_shared<physical::project_relation>(make_read(1, cudf::type_id::STRING),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::STRING),
                                                    cudf::data_type(cudf::type_id::INT64),
                                                    cudf::data_type(cudf::type_id::INT64)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(restored_outputs[i]->to_string(), expected[i]);
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]);
  }
}

// F43d: lower round-trips, and a date part keeps its ISO WEEK flag (WEEK and DAY stay distinct).
TEST(PhysicalPlanSerdesTest, Project_RoundTripLowerAndIsoWeek)
{
  auto const text = std::make_shared<column_reference_expression>(0);
  auto const date = std::make_shared<column_reference_expression>(1);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<lower_expression>(text));
  outputs.push_back(std::make_unique<datepart_expression>(
    date, cudf::datetime::datetime_component::DAY, false, true));
  outputs.push_back(
    std::make_unique<datepart_expression>(date, cudf::datetime::datetime_component::DAY));
  std::vector<std::string> expected;
  for (auto const& output : outputs) {
    expected.push_back(output->to_string());
  }
  auto original = std::make_shared<physical::project_relation>(
    make_read(2, cudf::type_id::STRING),
    std::vector<std::shared_ptr<physical::relation>>{},
    std::move(outputs));
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(restored_outputs[i]->to_string(), expected[i]);
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]);
  }
  auto const* week = dynamic_cast<datepart_expression const*>(restored_outputs[1]);
  ASSERT_NE(week, nullptr);
  EXPECT_TRUE(week->iso_week());
  EXPECT_FALSE(*restored_outputs[1] == *restored_outputs[2]);
}

// F21a: regexp_replace keeps its pattern, replacement and max_count (the grammar is checked again
// on deserialization), and CAST(VARCHAR AS BIGINT) of it is typed INT64.
TEST(PhysicalPlanSerdesTest, Project_RoundTripRegexpReplace)
{
  auto const column = std::make_shared<column_reference_expression>(0);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<regexp_replace_expression>(
    column, R"(^https?://([^/]+)/[a-z]*\Z)", R"(\1)", -1));
  outputs.push_back(std::make_unique<regexp_replace_expression>(column, "^[A-Z]", "_", 1));
  outputs.push_back(std::make_unique<cast_expression>(
    std::make_shared<regexp_replace_expression>(column, "[^0-9-]", "", -1),
    cudf::data_type(cudf::type_id::INT64)));
  std::vector<std::string> expected;
  for (auto const& output : outputs) {
    expected.push_back(output->to_string());
  }
  auto original =
    std::make_shared<physical::project_relation>(make_read(1, cudf::type_id::STRING),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::STRING),
                                                    cudf::data_type(cudf::type_id::STRING),
                                                    cudf::data_type(cudf::type_id::INT64)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(restored_outputs[i]->to_string(), expected[i]);
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]);
  }
  auto const* first = dynamic_cast<regexp_replace_expression const*>(restored_outputs[0]);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->replacement(), R"(\1)");
  EXPECT_EQ(first->max_count(), -1);
  auto const* second = dynamic_cast<regexp_replace_expression const*>(restored_outputs[1]);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->max_count(), 1);
}

// F22a: decimal_avg (FLOAT64) and decimal_range (INT64) keep their kind, inputs and parameter
// through the RPC plan (proto field `int64_parameter`).
TEST(PhysicalPlanSerdesTest, Project_RoundTripDecimalAverageAndRange)
{
  using kind     = scalar_function_expression::function_kind;
  auto const sum = std::make_shared<column_reference_expression>(0);
  auto const n   = std::make_shared<column_reference_expression>(1);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<decimal_function_expression>(
    kind::decimal_avg, std::vector<std::shared_ptr<expression>>{sum, n}, 2));
  outputs.push_back(std::make_unique<decimal_function_expression>(
    kind::decimal_range, std::vector<std::shared_ptr<expression>>{sum}, 10000000000000));
  auto original =
    std::make_shared<physical::project_relation>(make_read(2, cudf::type_id::INT64),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::FLOAT64),
                                                    cudf::data_type(cudf::type_id::INT64)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]) << i;
  }
}

// F33: date_add_days keeps its input and day count through the RPC plan (proto field
// `int64_parameter`); its type is the DATE's.
TEST(PhysicalPlanSerdesTest, Project_RoundTripDateAddDays)
{
  auto const date = std::make_shared<column_reference_expression>(0);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<date_add_days_expression>(date, 5));
  outputs.push_back(std::make_unique<date_add_days_expression>(date, -106751));
  auto original =
    std::make_shared<physical::project_relation>(make_read(1, cudf::type_id::TIMESTAMP_DAYS),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{
    cudf::data_type(cudf::type_id::TIMESTAMP_DAYS), cudf::data_type(cudf::type_id::TIMESTAMP_DAYS)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]) << i;
  }
  auto const* second = dynamic_cast<date_add_days_expression const*>(restored_outputs[1]);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->days(), -106751);
}

// F43c: margin_check keeps its four inputs and its literal and margin bit for bit (proto field
// `double_parameters`), tie_check its input; the types are the checked input's (FLOAT64, INT64).
TEST(PhysicalPlanSerdesTest, Project_RoundTripStddevChecks)
{
  auto const value = std::make_shared<column_reference_expression>(0);
  auto const count = std::make_shared<column_reference_expression>(1);
  auto const mean  = std::make_shared<column_reference_expression>(2);
  auto const sd    = std::make_shared<column_reference_expression>(3);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(
    std::make_unique<stddev_check_expression>(value, count, mean, sd, -0.1, 1e-9));
  outputs.push_back(std::make_unique<stddev_check_expression>(count));
  auto const read = std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::string>{"x", "n", "mean", "sd"},
    "t",
    nullptr,
    std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::FLOAT64),
                                 cudf::data_type(cudf::type_id::INT64),
                                 cudf::data_type(cudf::type_id::FLOAT64),
                                 cudf::data_type(cudf::type_id::FLOAT64)});
  auto original = std::make_shared<physical::project_relation>(
    read, std::vector<std::shared_ptr<physical::relation>>{}, std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::FLOAT64),
                                                    cudf::data_type(cudf::type_id::INT64)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]) << i;
  }
  auto const* margin = dynamic_cast<stddev_check_expression const*>(restored_outputs[0]);
  ASSERT_NE(margin, nullptr);
  ASSERT_EQ(margin->children().size(), 4u);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(margin->literal()), std::bit_cast<std::uint64_t>(-0.1));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(margin->margin()), std::bit_cast<std::uint64_t>(1e-9));
}

// F43e: date_diff_days keeps its two inputs in order through the RPC plan; it is BIGINT.
TEST(PhysicalPlanSerdesTest, Project_RoundTripDateDiffDays)
{
  auto const a = std::make_shared<column_reference_expression>(0);
  auto const b = std::make_shared<column_reference_expression>(1);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<date_diff_days_expression>(a, b));
  outputs.push_back(std::make_unique<date_diff_days_expression>(b, a));
  auto original =
    std::make_shared<physical::project_relation>(make_read(2, cudf::type_id::TIMESTAMP_DAYS),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::INT64),
                                                    cudf::data_type(cudf::type_id::INT64)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(*restored_outputs[i] == *original->output_expressions_unsafe()[i]) << i;
  }
  EXPECT_FALSE(*restored_outputs[0] == *restored_outputs[1]);
}

// Spatial S0/S1: the point functions keep their kind and geometry through the RPC plan, and
// st_distance / st_dwithin their constant point and distance bit for bit (proto field
// `double_parameters`), including POINT EMPTY's NaN coordinates, -0.0 and an infinite distance.
TEST(PhysicalPlanSerdesTest, Project_RoundTripSpatialPointFunctions)
{
  using kind     = scalar_function_expression::function_kind;
  auto const g   = std::make_shared<column_reference_expression>(0);
  double const n = std::bit_cast<double>(std::uint64_t{0x7FF8000000000000ULL});
  double const q = std::bit_cast<double>(std::uint64_t{0x7FF0000000000001ULL});  // other payload
  double const inf = std::numeric_limits<double>::infinity();
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<spatial_point_expression>(kind::st_geomfromwkb, g));
  outputs.push_back(std::make_unique<spatial_point_expression>(kind::st_x, g));
  outputs.push_back(std::make_unique<spatial_point_expression>(kind::st_y, g));
  outputs.push_back(
    std::make_unique<spatial_point_expression>(kind::st_distance, g, -111.7610, 34.8697));
  outputs.push_back(std::make_unique<spatial_point_expression>(kind::st_distance, g, n, q));
  outputs.push_back(
    std::make_unique<spatial_point_expression>(kind::st_dwithin, g, -111.7610, 34.8697, 0.45));
  outputs.push_back(std::make_unique<spatial_point_expression>(kind::st_dwithin, g, -0.0, n, inf));
  auto original =
    std::make_shared<physical::project_relation>(make_read(1, cudf::type_id::STRING),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::STRING),
                                                    cudf::data_type(cudf::type_id::FLOAT64),
                                                    cudf::data_type(cudf::type_id::FLOAT64),
                                                    cudf::data_type(cudf::type_id::FLOAT64),
                                                    cudf::data_type(cudf::type_id::FLOAT64),
                                                    cudf::data_type(cudf::type_id::BOOL8),
                                                    cudf::data_type(cudf::type_id::BOOL8)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* p       = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(p->output_data_types(), expected_types);
  auto const restored_outputs = p->output_expressions_unsafe();
  auto const originals        = original->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), originals.size());
  auto const bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (std::size_t i = 0; i < originals.size(); ++i) {
    // operator== compares the kind, the constants bit for bit and the geometry.
    EXPECT_TRUE(*restored_outputs[i] == *originals[i]) << i;
    auto const* before = dynamic_cast<spatial_point_expression const*>(originals[i]);
    auto const* after  = dynamic_cast<spatial_point_expression const*>(restored_outputs[i]);
    ASSERT_NE(after, nullptr) << i;
    EXPECT_EQ(after->fn_kind(), before->fn_kind()) << i;
    EXPECT_EQ(bits(after->constant_x()), bits(before->constant_x())) << i;
    EXPECT_EQ(bits(after->constant_y()), bits(before->constant_y())) << i;
    EXPECT_EQ(bits(after->limit()), bits(before->limit())) << i;
  }
  auto const* empty = dynamic_cast<spatial_point_expression const*>(restored_outputs[4]);
  EXPECT_EQ(bits(empty->constant_y()), 0x7FF0000000000001ULL);
  auto const* last = dynamic_cast<spatial_point_expression const*>(restored_outputs[6]);
  EXPECT_EQ(bits(last->constant_x()), 0x8000000000000000ULL);
  EXPECT_EQ(last->limit(), inf);
}

// Spatial S0/S1: a message with the wrong number of double parameters for its kind is rejected.
TEST(PhysicalPlanSerdesTest, SpatialPointFunctionsRejectWrongParameterCounts)
{
  using kind   = scalar_function_expression::function_kind;
  auto const g = std::make_shared<column_reference_expression>(0);
  spatial_point_expression const x(kind::st_x, g);
  spatial_point_expression const d(kind::st_distance, g, 1.0, 2.0);
  spatial_point_expression const w(kind::st_dwithin, g, 1.0, 2.0, 0.5);
  auto x_msg = serialize_expression(&x);
  EXPECT_EQ(x_msg.scalar_function().double_parameters_size(), 0);
  x_msg.mutable_scalar_function()->add_double_parameters(1.0);
  EXPECT_THROW((void)deserialize_expression(x_msg), std::invalid_argument);
  auto d_msg = serialize_expression(&d);
  EXPECT_EQ(d_msg.scalar_function().double_parameters_size(), 2);
  d_msg.mutable_scalar_function()->add_double_parameters(3.0);
  EXPECT_THROW((void)deserialize_expression(d_msg), std::invalid_argument);
  auto w_msg = serialize_expression(&w);
  EXPECT_EQ(w_msg.scalar_function().double_parameters_size(), 3);
  w_msg.mutable_scalar_function()->mutable_double_parameters()->RemoveLast();
  EXPECT_THROW((void)deserialize_expression(w_msg), std::invalid_argument);
}

// Spatial S2: st_within and st_intersects keep their kind and both geometries (in order)
// through the RPC plan, as a projection and as a broadcast join's condition.
TEST(PhysicalPlanSerdesTest, RoundTripSpatialPredicates)
{
  using kind   = scalar_function_expression::function_kind;
  auto const p = std::make_shared<column_reference_expression>(0);
  auto const g = std::make_shared<column_reference_expression>(1);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(std::make_unique<spatial_predicate_expression>(kind::st_within, p, g));
  outputs.push_back(std::make_unique<spatial_predicate_expression>(kind::st_intersects, g, p));
  auto original =
    std::make_shared<physical::project_relation>(make_read(2, cudf::type_id::STRING),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{cudf::data_type(cudf::type_id::BOOL8),
                                                    cudf::data_type(cudf::type_id::BOOL8)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* project = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(project, nullptr);
  EXPECT_EQ(project->output_data_types(), expected_types);
  auto const restored_outputs = project->output_expressions_unsafe();
  auto const originals        = original->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NE(dynamic_cast<spatial_predicate_expression const*>(restored_outputs[i]), nullptr);
    EXPECT_TRUE(*restored_outputs[i] == *originals[i]) << i;
  }
  EXPECT_FALSE(*restored_outputs[0] == *restored_outputs[1]);
  EXPECT_EQ(restored_outputs[1]->to_string(), originals[1]->to_string());
}

// Spatial S2: a predicate message needs exactly two arguments and no double parameters.
TEST(PhysicalPlanSerdesTest, SpatialPredicatesRejectWrongArguments)
{
  using kind   = scalar_function_expression::function_kind;
  auto const p = std::make_shared<column_reference_expression>(0);
  auto const g = std::make_shared<column_reference_expression>(1);
  spatial_predicate_expression const w(kind::st_within, p, g);
  auto msg = serialize_expression(&w);
  EXPECT_EQ(msg.scalar_function().arguments_size(), 2);
  EXPECT_EQ(msg.scalar_function().double_parameters_size(), 0);
  auto extra = msg;
  extra.mutable_scalar_function()->add_double_parameters(1.0);
  EXPECT_THROW((void)deserialize_expression(extra), std::invalid_argument);
  auto one = msg;
  one.mutable_scalar_function()->mutable_arguments()->RemoveLast();
  EXPECT_THROW((void)deserialize_expression(one), std::invalid_argument);
}

// Spatial T/S2b: the interval functions keep their kind, arguments and part, and
// st_polygon_dwithin its polygon and distance bit for bit, through the RPC plan.
TEST(PhysicalPlanSerdesTest, RoundTripIntervalsAndPolygonDistances)
{
  using kind   = scalar_function_expression::function_kind;
  auto const a = std::make_shared<column_reference_expression>(0);
  auto const b = std::make_shared<column_reference_expression>(1);
  auto const c = std::make_shared<column_reference_expression>(2);
  auto const d = std::make_shared<column_reference_expression>(3);
  auto const g = std::make_shared<column_reference_expression>(4);
  std::vector<std::unique_ptr<expression>> outputs;
  outputs.push_back(
    std::make_unique<interval_function_expression>(kind::ts_diff, std::vector<std::shared_ptr<expression>>{a, b}, 4));
  outputs.push_back(
    std::make_unique<interval_function_expression>(kind::ts_diff, std::vector<std::shared_ptr<expression>>{a, b}, 2));
  outputs.push_back(std::make_unique<interval_function_expression>(
    kind::interval_avg, std::vector<std::shared_ptr<expression>>{a, b, c, d}));
  outputs.push_back(std::make_unique<interval_function_expression>(
    kind::interval_micros, std::vector<std::shared_ptr<expression>>{a}));
  outputs.push_back(std::make_unique<spatial_polygon_dwithin_expression>(
    g,
    std::vector<std::int32_t>{5, 10},
    std::vector<double>{-112.3, -111.3, -111.3, -112.3, -112.3, -112.0, -111.6, -111.6, -112.0, -112.0},
    std::vector<double>{34.9, 34.9, 35.7, 35.7, 34.9, 35.1, 35.1, 35.5, 35.5, 35.1},
    0.045));
  auto original =
    std::make_shared<physical::project_relation>(make_read(5, cudf::type_id::INT64),
                                                 std::vector<std::shared_ptr<physical::relation>>{},
                                                 std::move(outputs));
  std::vector<cudf::data_type> const expected_types{
    cudf::data_type(cudf::type_id::INT64),
    cudf::data_type(cudf::type_id::INT64),
    cudf::data_type(cudf::type_id::INT64),
    cudf::data_type(cudf::type_id::DURATION_MICROSECONDS),
    cudf::data_type(cudf::type_id::BOOL8)};
  EXPECT_EQ(original->output_data_types(), expected_types);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* project = dynamic_cast<physical::project_relation*>(restored.root().get());
  ASSERT_NE(project, nullptr);
  EXPECT_EQ(project->output_data_types(), expected_types);
  auto const restored_outputs = project->output_expressions_unsafe();
  auto const originals        = original->output_expressions_unsafe();
  ASSERT_EQ(restored_outputs.size(), 5u);
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_TRUE(*restored_outputs[i] == *originals[i]) << i;
    EXPECT_EQ(restored_outputs[i]->to_string(), originals[i]->to_string()) << i;
  }
  EXPECT_FALSE(*restored_outputs[0] == *restored_outputs[1]);
  // A ts_diff part outside [0, 4] and an open ring are refused.
  auto bad_part = serialize_expression(originals[0]);
  bad_part.mutable_scalar_function()->set_int64_parameter(5);
  EXPECT_THROW((void)deserialize_expression(bad_part), std::invalid_argument);
  auto open_ring = serialize_expression(originals[4]);
  // Parameters: distance, 2 rings, ends 5 and 10, then x and y; the shell's end 5 -> 3 (a ring
  // of 3 vertices).
  open_ring.mutable_scalar_function()->set_double_parameters(2, 3.0);
  EXPECT_THROW((void)deserialize_expression(open_ring), std::invalid_argument);
}

// Spatial T/S2b r2: a serialized ring end must be a finite integer within the vertices, each
// ring of at least 4 vertices, the last the vertex count; anything else is refused before any
// conversion (no truncation of 4.5 to 4, no out-of-range conversion or overflowing difference).
TEST(PhysicalPlanSerdesTest, PolygonDistancesRejectInvalidRingEnds)
{
  auto const g = std::make_shared<column_reference_expression>(0);
  // One ring of 4 vertices then one of 5: parameters [limit, 2, 4, 9, x0..x8, y0..y8].
  spatial_polygon_dwithin_expression const polygon(
    g,
    std::vector<std::int32_t>{4, 9},
    std::vector<double>{0, 1, 1, 0, 0, 0, 2, 2, 0},
    std::vector<double>{0, 0, 1, 0, 0, 0, 0, 2, 0},
    0.5);
  auto const msg = serialize_expression(&polygon);
  ASSERT_EQ(msg.scalar_function().double_parameters_size(), 2 + 2 + 2 * 9);
  auto const restored = deserialize_expression(msg);
  EXPECT_TRUE(*restored == polygon);
  auto const with_end = [&](int ring, double end) {
    auto changed = msg;
    changed.mutable_scalar_function()->set_double_parameters(2 + ring, end);
    return changed;
  };
  for (double const end : {4.5,
                           3.999999,
                           std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           -1.0,
                           0.0,
                           9.0,
                           10.0,
                           2147483648.0,
                           -2147483648.0,
                           1e300}) {
    EXPECT_THROW((void)deserialize_expression(with_end(0, end)), std::invalid_argument) << end;
  }
  for (double const end : {8.5, 4.0, 3.0, 2147483647.0, -2147483648.0}) {
    EXPECT_THROW((void)deserialize_expression(with_end(1, end)), std::invalid_argument) << end;
  }
  // A ring count that is not an integer.
  auto rings = msg;
  rings.mutable_scalar_function()->set_double_parameters(1, 1.5);
  EXPECT_THROW((void)deserialize_expression(rings), std::invalid_argument);
  // The constructor refuses decreasing or overflowing ends as well.
  EXPECT_THROW(spatial_polygon_dwithin_expression(g,
                                                  std::vector<std::int32_t>{
                                                    std::numeric_limits<std::int32_t>::min(), 9},
                                                  std::vector<double>(9, 0.0),
                                                  std::vector<double>(9, 0.0),
                                                  0.5),
               std::invalid_argument);
}

TEST(PhysicalPlanSerdesTest, Sort_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_sort(true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* s       = dynamic_cast<physical::concatenate_sort_relation*>(restored.root().get());
  ASSERT_NE(s, nullptr);
  EXPECT_TRUE(s->use_like_shift_and());
}

TEST(PhysicalPlanSerdesTest, TopK_RoundTrip)
{
  auto original = std::make_shared<physical::top_k_relation>(
    make_read(), 0, cudf::order::DESCENDING, cudf::null_order::BEFORE, 7, 13);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* top_k   = dynamic_cast<physical::top_k_relation*>(restored.root().get());
  ASSERT_NE(top_k, nullptr);
  EXPECT_EQ(top_k->key_index(), 0);
  EXPECT_EQ(top_k->column_order(), cudf::order::DESCENDING);
  EXPECT_EQ(top_k->null_precedence(), cudf::null_order::BEFORE);
  EXPECT_EQ(top_k->offset(), 7);
  EXPECT_EQ(top_k->count(), 13);
}

TEST(PhysicalPlanSerdesTest, Aggregate_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_aggregate(false, true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* a       = dynamic_cast<physical::concatenate_aggregate_relation*>(restored.root().get());
  ASSERT_NE(a, nullptr);
  EXPECT_TRUE(a->use_like_shift_and());
  EXPECT_FALSE(a->perfect_hashing());
}

TEST(PhysicalPlanSerdesTest, BoundedHashAggregate_RoundTripDefaultLoadFactor)
{
  auto original =
    make_bounded_hash_aggregate({0}, {{cudf::aggregation::SUM, 1, gqe::nullability::nullable}}, 42);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* a       = dynamic_cast<physical::bounded_hash_aggregate_relation*>(restored.root().get());
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->group_count_bound(), 42);
  EXPECT_FALSE(a->desired_load_factor().has_value());
  EXPECT_EQ(a->key_indices(), std::vector<cudf::size_type>{0});
  ASSERT_EQ(a->values().size(), 1);
  EXPECT_EQ(a->values()[0].kind, cudf::aggregation::SUM);
  EXPECT_EQ(a->values()[0].value_index, 1);
}

TEST(PhysicalPlanSerdesTest, BoundedHashAggregate_RoundTripExplicitLoadFactor)
{
  auto original = make_bounded_hash_aggregate(
    {0}, {{cudf::aggregation::SUM, 1, gqe::nullability::nullable}}, 42, 0.7);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* a       = dynamic_cast<physical::bounded_hash_aggregate_relation*>(restored.root().get());
  ASSERT_NE(a, nullptr);
  ASSERT_TRUE(a->desired_load_factor().has_value());
  EXPECT_DOUBLE_EQ(*a->desired_load_factor(), 0.7);
}

TEST(PhysicalPlanSerdesTest, BoundedHashAggregate_RoundTripValueNotNull)
{
  auto original =
    make_bounded_hash_aggregate({0},
                                {{cudf::aggregation::SUM, 1, nullability::not_null},
                                 {cudf::aggregation::MIN, 2, gqe::nullability::nullable}},
                                42);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* a       = dynamic_cast<physical::bounded_hash_aggregate_relation*>(restored.root().get());
  ASSERT_NE(a, nullptr);
  ASSERT_EQ(a->values().size(), 2);
  EXPECT_EQ(a->values()[0].value_nullability, nullability::not_null);
  EXPECT_EQ(a->values()[1].value_nullability, nullability::nullable);
}

/**
 * The relation models grouped aggregation in general; only the QEP lowering restricts the
 * shape. Wider shapes must round-trip, so the planned composite-key and multi-aggregate
 * extensions need no wire-format change. COUNT_ALL covers the unset value-index arm.
 */
TEST(PhysicalPlanSerdesTest, BoundedHashAggregate_RoundTripMultiKeyMultiValue)
{
  auto original =
    make_bounded_hash_aggregate({0, 1},
                                {{cudf::aggregation::SUM, 2, gqe::nullability::nullable},
                                 {cudf::aggregation::MIN, 3, gqe::nullability::nullable},
                                 {cudf::aggregation::COUNT_ALL, {}, gqe::nullability::nullable}},
                                42);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* a       = dynamic_cast<physical::bounded_hash_aggregate_relation*>(restored.root().get());
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->key_indices(), (std::vector<cudf::size_type>{0, 1}));
  ASSERT_EQ(a->values().size(), 3);
  EXPECT_EQ(a->values()[0].kind, cudf::aggregation::SUM);
  EXPECT_EQ(a->values()[0].value_index, 2);
  EXPECT_EQ(a->values()[1].kind, cudf::aggregation::MIN);
  EXPECT_EQ(a->values()[1].value_index, 3);
  EXPECT_EQ(a->values()[2].kind, cudf::aggregation::COUNT_ALL);
  EXPECT_EQ(a->values()[2].value_index, std::nullopt);
}

TEST(PhysicalPlanSerdesTest, Window_RoundTripUseLikeShiftAnd_True)
{
  auto original = make_window(true);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* w       = dynamic_cast<physical::window_relation*>(restored.root().get());
  ASSERT_NE(w, nullptr);
  EXPECT_TRUE(w->use_like_shift_and());
}

/**
 * F19a: an ordered window keeps its kind, operands, directions, cuDF null precedences and kept
 * columns; a plain window stays a plain one.
 */
TEST(PhysicalPlanSerdesTest, OrderedWindow_RoundTrip)
{
  auto const column = [](cudf::size_type index) {
    std::vector<std::unique_ptr<expression>> out;
    out.push_back(std::make_unique<column_reference_expression>(index));
    return out;
  };
  auto original = std::make_shared<physical::window_relation>(
    make_read(2),
    cudf::aggregation::Kind::LAG,
    column(1),
    column(0),
    column(1),
    std::vector<cudf::order>{cudf::order::DESCENDING},
    std::vector<cudf::null_order>{cudf::null_order::BEFORE},
    1);
  auto restored = deserialize_physical_plan(serialize_plan(original));
  auto* w       = dynamic_cast<physical::window_relation*>(restored.root().get());
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(w->aggr_func(), cudf::aggregation::Kind::LAG);
  ASSERT_EQ(w->kept_columns(), std::optional<cudf::size_type>{1});
  EXPECT_EQ(w->order_dirs(), std::vector<cudf::order>{cudf::order::DESCENDING});
  EXPECT_EQ(w->null_precedences(), std::vector<cudf::null_order>{cudf::null_order::BEFORE});
  ASSERT_EQ(w->arguments_unsafe().size(), 1u);
  ASSERT_EQ(w->partition_by_unsafe().size(), 1u);
  ASSERT_EQ(w->order_by_unsafe().size(), 1u);
  EXPECT_EQ(w->output_data_types(), original->output_data_types());

  auto plain          = make_window(false);
  auto plain_restored = deserialize_physical_plan(serialize_plan(plain));
  auto* p             = dynamic_cast<physical::window_relation*>(plain_restored.root().get());
  ASSERT_NE(p, nullptr);
  EXPECT_FALSE(p->kept_columns().has_value());
}

// A relation reached from more than one parent must survive the round trip as one
// relation. `task_graph_builder` caches the tasks it generates against the relation
// pointer, so a relation restored once per parent generates its tasks once per parent
// and the work is done twice.
TEST(PhysicalPlanSerdesTest, SharedChild_RestoredAsOneRelation)
{
  auto shared   = make_read();
  auto original = std::make_shared<physical::broadcast_join_relation>(
    shared,
    shared,
    std::vector<std::shared_ptr<physical::relation>>{},
    join_type_type::inner,
    nullptr,
    std::vector<cudf::size_type>{},
    physical::broadcast_policy::right,
    unique_keys_policy::none,
    false,
    nullptr,
    nullptr,
    false,
    false,
    false);

  auto identified = physical::make_identified_plan(original);
  auto serialized = serialize_physical_plan(identified);
  EXPECT_NE(serialized.node_id(), 0);

  auto const& serialized_join = serialized.broadcast_join();
  EXPECT_NE(serialized_join.left().node_id(), 0);
  ASSERT_EQ(serialized_join.right().relation_case(), proto::PhysicalRelation::kReferenceRel);
  EXPECT_EQ(serialized_join.right().reference_rel().node_id(), serialized_join.left().node_id());

  EXPECT_EQ(identified.node_id(original.get()), serialized.node_id());
  EXPECT_EQ(identified.node_id(shared.get()), serialized_join.left().node_id());

  auto restored = deserialize_physical_plan(serialized);
  auto* j       = dynamic_cast<physical::broadcast_join_relation*>(restored.root().get());
  ASSERT_NE(j, nullptr);

  auto children = j->children_unsafe();
  ASSERT_EQ(children.size(), 2u);
  EXPECT_EQ(children[0], children[1]);
  ASSERT_EQ(restored.node_ids().size(), 2u);
  EXPECT_EQ(restored.node_id(restored.root().get()), serialized.node_id());
  EXPECT_EQ(restored.node_id(children[0]), serialized_join.left().node_id());
}

TEST(PhysicalPlanSerdesTest, SerializationPreservesIdentifiedPlanNodeIds)
{
  auto root   = make_filter(false);
  auto* child = root->children_unsafe().front();
  physical::identified_plan identified{root, {{root.get(), 17}, {child, 29}}};

  auto serialized = serialize_physical_plan(identified);

  EXPECT_EQ(serialized.node_id(), 17);
  EXPECT_EQ(serialized.filter().child().node_id(), 29);
}

TEST(PhysicalPlanSerdesTest, SerializationRejectsMissingNodeIds)
{
  auto root = make_filter(false);
  physical::identified_plan identified{root, {{root.get(), 17}}};

  EXPECT_THROW((void)serialize_physical_plan(identified), std::logic_error);
}

TEST(PhysicalPlanSerdesTest, DuplicateNodeIdRejected)
{
  proto::PhysicalRelation plan;
  plan.set_node_id(1);
  auto* union_all = plan.mutable_union_all();
  union_all->mutable_left()->set_node_id(2);
  union_all->mutable_left()->mutable_read();
  union_all->mutable_right()->set_node_id(2);
  union_all->mutable_right()->mutable_read();

  EXPECT_THROW((void)deserialize_physical_plan(plan), std::logic_error);
}

TEST(PhysicalPlanSerdesTest, NonPositiveNodeIdRejected)
{
  proto::PhysicalRelation missing_node_id;
  missing_node_id.mutable_read();
  EXPECT_THROW((void)deserialize_physical_plan(missing_node_id), std::logic_error);

  proto::PhysicalRelation negative_node_id;
  negative_node_id.set_node_id(-1);
  negative_node_id.mutable_read();
  EXPECT_THROW((void)deserialize_physical_plan(negative_node_id), std::logic_error);
}

TEST(PhysicalPlanSerdesTest, ReachableRelationWithoutNodeIdRejected)
{
  proto::PhysicalRelation plan;
  plan.set_node_id(1);
  plan.mutable_filter()->mutable_child()->mutable_read();

  EXPECT_THROW((void)deserialize_physical_plan(plan), std::logic_error);
}

TEST(PhysicalPlanSerdesTest, MissingNodeIdLookupRejected)
{
  auto original  = make_read();
  auto restored  = deserialize_physical_plan(serialize_plan(original));
  auto unrelated = make_read();

  EXPECT_THROW((void)restored.node_id(unrelated.get()), std::logic_error);
}

TEST(PhysicalPlanSerdesTest, InvalidIdentifiedPlanRejected)
{
  EXPECT_THROW((void)physical::identified_plan(nullptr, {}), std::invalid_argument);

  auto root = make_read();
  EXPECT_THROW((void)physical::identified_plan(root, {{root.get(), 0}}), std::invalid_argument);

  auto unrelated = make_read();
  EXPECT_THROW((void)physical::identified_plan(root, {{unrelated.get(), 1}}),
               std::invalid_argument);

  auto filter = make_filter(false);
  EXPECT_THROW((void)physical::identified_plan(
                 filter, {{filter.get(), 1}, {filter->children_unsafe().front(), 1}}),
               std::invalid_argument);
}

TEST(PhysicalPlanSerdesTest, Filter_RoundTripDecimal32Literal)
{
  expect_decimal_round_trip<numeric::decimal32>(12345, -2);
}

TEST(PhysicalPlanSerdesTest, Filter_RoundTripDecimal64Literal)
{
  expect_decimal_round_trip<numeric::decimal64>(-987654321012345, -6);
}

// The representation exceeds 64 bits, so an encoding that truncates to a narrower
// width fails here rather than silently returning a different value.
TEST(PhysicalPlanSerdesTest, Filter_RoundTripDecimal128Literal)
{
  expect_decimal_round_trip<numeric::decimal128>((static_cast<__int128_t>(1) << 80) + 7, -10);
}

// A scale of zero is stored in the protobuf `oneof`, where presence is tracked
// separately from the value.
TEST(PhysicalPlanSerdesTest, Filter_RoundTripDecimalScaleZero)
{
  expect_decimal_round_trip<numeric::decimal64>(42, 0);
}

TEST(PhysicalPlanSerdesTest, DataType_DecimalWithoutScaleRejected)
{
  proto::DataType dt;
  dt.set_type_id(static_cast<::proto::DataType>(static_cast<int>(cudf::type_id::DECIMAL64)));
  EXPECT_THROW((void)deserialize_data_type(dt), std::invalid_argument);
}

}  // namespace gqe::rpc
