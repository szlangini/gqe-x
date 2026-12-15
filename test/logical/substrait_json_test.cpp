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

// Unit tests for substrait_parser::from_json: a JSON plan imports the same as its binary form,
// and invalid JSON or unknown fields are rejected. Also from_binary on plans nested deeper than
// protobuf's default bound of 100 messages (KNOWN-GQE-LIMITS B-24).

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/rpc/serialization/plan_message.hpp>
#include <gqe/utility/tpch.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <google/protobuf/util/json_util.h>
#include <substrait/plan.pb.h>

#include <fstream>
#include <ios>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>

/**
 * @brief Fixture that loads a binary Substrait plan and parses it in binary and JSON form.
 *
 * The plan is `SELECT l_orderkey FROM lineitem WHERE l_quantity < 24`. All TPC-H tables are
 * registered in the catalog so the parser can resolve read-relation column types.
 */
class SubstraitJsonTest : public gqe::test::BaseFixture {
 protected:
  SubstraitJsonTest()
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

  void SetUp() override
  {
    std::ifstream stream(std::string(TEST_RESOURCE_DIR) +
                           "/substrait_plan/unittest/"
                           "substrait_SELECT_l_orderkey_FROM_lineitem_WHERE_l_quantity_lt_24.bin",
                         std::ios::binary);
    ASSERT_TRUE(plan.ParseFromIstream(&stream));
  }

  /**
   * @brief Serialize `plan` to protobuf JSON.
   *
   * @param use_proto_field_names Emit `snake_case` field names instead of `lowerCamelCase`.
   */
  std::string plan_json(bool use_proto_field_names = false) const
  {
    google::protobuf::util::JsonPrintOptions options;
    options.preserve_proto_field_names = use_proto_field_names;
    std::string json;
    EXPECT_TRUE(google::protobuf::util::MessageToJsonString(plan, &json, options).ok());
    return json;
  }

  /**
   * @brief Expect `json` to import to the same queries as the binary serialization of `plan`.
   */
  void expect_matches_binary(std::string const& json)
  {
    std::string binary;
    ASSERT_TRUE(plan.SerializeToString(&binary));

    gqe::substrait_parser binary_parser(&catalog, &opms);
    auto const from_binary = binary_parser.from_binary(binary.data(), binary.size());
    gqe::substrait_parser json_parser(&catalog, &opms);
    auto const from_json = json_parser.from_json(json);

    ASSERT_EQ(from_binary.size(), 1u);
    ASSERT_EQ(from_json.size(), 1u);
    EXPECT_EQ(from_json[0].relation->to_string(), from_binary[0].relation->to_string());
    EXPECT_EQ(from_json[0].output_column_names, from_binary[0].output_column_names);
  }

  gqe::optimization_parameters const opms = gqe::make_optimization_parameters(true);
  gqe::catalog catalog{get_task_manager_ctx()};
  substrait::Plan plan;
};

TEST_F(SubstraitJsonTest, CamelCaseJsonMatchesBinary) { expect_matches_binary(plan_json()); }

TEST_F(SubstraitJsonTest, SnakeCaseJsonMatchesBinary)
{
  expect_matches_binary(plan_json(/*use_proto_field_names=*/true));
}

TEST_F(SubstraitJsonTest, UnknownFieldIsRejected)
{
  auto json = plan_json();
  ASSERT_EQ(json.front(), '{');
  json.insert(1, R"("notAPlanField": 1,)");

  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_THAT(
    [&] { parser.from_json(json); },
    ::testing::ThrowsMessage<std::invalid_argument>(::testing::HasSubstr("notAPlanField")));
}

TEST_F(SubstraitJsonTest, MalformedJsonIsRejected)
{
  auto json = plan_json();
  json.pop_back();

  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_THROW(parser.from_json(json), std::invalid_argument);
}

namespace {

/**
 * @brief Wrap the root relation of `plan` in `num_filters` filters with the condition `true`; each
 * adds two nested messages (`Rel`, `FilterRel`).
 */
void wrap_in_filters(substrait::Plan& plan, int num_filters)
{
  auto* root = plan.mutable_relations(0)->mutable_root()->mutable_input();
  for (int i = 0; i < num_filters; ++i) {
    substrait::Rel wrapper;
    auto* filter = wrapper.mutable_filter();
    filter->mutable_condition()->mutable_literal()->set_boolean(true);
    filter->mutable_input()->Swap(root);
    root->Swap(&wrapper);
  }
}

}  // namespace

// 100 filters nest the plan about 200 messages deep: above protobuf's default bound of 100, where
// the decode failed before F7 (Prod-DS query_join_J200), and below the raised bound.
TEST_F(SubstraitJsonTest, BinaryPlanDeeperThanTheProtobufDefaultIsParsed)
{
  std::string shallow;
  ASSERT_TRUE(plan.SerializeToString(&shallow));
  gqe::substrait_parser shallow_parser(&catalog, &opms);
  auto const expected = shallow_parser.from_binary(shallow.data(), shallow.size());
  ASSERT_EQ(expected.size(), 1u);

  wrap_in_filters(plan, 100);
  std::string binary;
  ASSERT_TRUE(plan.SerializeToString(&binary));
  substrait::Plan default_parse;
  ASSERT_FALSE(default_parse.ParseFromString(binary));

  gqe::substrait_parser parser(&catalog, &opms);
  auto const queries = parser.from_binary(binary.data(), binary.size());
  ASSERT_EQ(queries.size(), 1u);
  EXPECT_EQ(queries[0].output_column_names, expected[0].output_column_names);
}

// Beyond `plan_message_recursion_limit` the decode fails with a named error, not a crash.
TEST_F(SubstraitJsonTest, BinaryPlanBeyondTheBoundIsRejected)
{
  wrap_in_filters(plan, gqe::rpc::plan_message_recursion_limit);
  std::string binary;
  ASSERT_TRUE(plan.SerializeToString(&binary));

  gqe::substrait_parser parser(&catalog, &opms);
  EXPECT_THAT([&] { parser.from_binary(binary.data(), binary.size()); },
              ::testing::ThrowsMessage<std::invalid_argument>(
                ::testing::HasSubstr("nested deeper than 1000 messages")));
}

namespace {

/** @brief Serves `data`, then fails the next read, as an I/O error would. */
class failing_after_data_buffer : public std::streambuf {
 public:
  explicit failing_after_data_buffer(std::string data) : _data(std::move(data)) {}

 protected:
  int_type underflow() override
  {
    if (_served) { throw std::ios_base::failure("simulated read error"); }
    _served = true;
    setg(_data.data(), _data.data(), _data.data() + _data.size());
    return traits_type::to_int_type(_data.front());
  }

 private:
  std::string _data;
  bool _served = false;
};

}  // namespace

// The stream overload accepts only a stream that is readable before the parse and ends at a clean
// end of file. Before F7 r2 an unopened file or a read error after a valid prefix parsed as an
// empty or partial plan.
TEST(PlanMessageStreamTest, StreamMustBeReadableAndEndCleanly)
{
  substrait::Plan plan;
  plan.add_relations()->mutable_root()->add_names("n_nationkey");
  plan.add_relations()->mutable_root()->add_names("n_name");
  auto const bytes = plan.SerializeAsString();
  substrait::Plan first_relation_only;
  *first_relation_only.add_relations() = plan.relations(0);
  auto const prefix                    = first_relation_only.SerializeAsString();
  ASSERT_EQ(bytes.compare(0, prefix.size(), prefix), 0);

  {
    std::istringstream input(bytes);
    substrait::Plan parsed;
    EXPECT_TRUE(gqe::rpc::parse_plan_message(parsed, input));
    EXPECT_EQ(parsed.relations_size(), 2);
  }
  {
    std::istringstream input(bytes);
    input.setstate(std::ios::failbit);
    substrait::Plan parsed;
    EXPECT_FALSE(gqe::rpc::parse_plan_message(parsed, input));
  }
  {
    std::ifstream input("/nonexistent/gqe-x/plan.bin", std::ios::binary);
    substrait::Plan parsed;
    EXPECT_FALSE(gqe::rpc::parse_plan_message(parsed, input));
  }
  {
    failing_after_data_buffer buffer(prefix);
    std::istream input(&buffer);
    substrait::Plan parsed;
    EXPECT_FALSE(gqe::rpc::parse_plan_message(parsed, input));
  }
}
