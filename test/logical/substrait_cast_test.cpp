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

// Unit tests for Substrait types in expressions: `precision_timestamp` cast targets map to the cuDF
// timestamp of the same precision, a precision without a cuDF type is rejected, and a typed NULL
// literal has the cuDF type of a column of its Substrait type.

#include <gqe/catalog.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <substrait/algebra.pb.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

/** @brief `CAST(<date literal> AS precision_timestamp(precision))`. */
substrait::Expression make_timestamp_cast(std::int32_t precision)
{
  substrait::Expression expr;
  auto* cast = expr.mutable_cast();
  cast->mutable_input()->mutable_literal()->set_date(10'000);
  auto* type = cast->mutable_type()->mutable_precision_timestamp();
  type->set_precision(precision);
  type->set_nullability(substrait::Type::NULLABILITY_NULLABLE);
  return expr;
}

}  // namespace

class SubstraitCastTest : public ::testing::Test {
 protected:
  SubstraitCastTest()
  {
    task_manager_ctx = std::make_unique<gqe::task_manager_context>();
    catalog          = std::make_unique<gqe::catalog>(task_manager_ctx.get());
    parser           = std::make_unique<gqe::substrait_parser>(catalog.get(), &opms);
  }

  gqe::optimization_parameters const opms = gqe::make_optimization_parameters(true);
  std::unique_ptr<gqe::task_manager_context> task_manager_ctx;
  std::unique_ptr<gqe::catalog> catalog;
  std::unique_ptr<gqe::substrait_parser> parser;
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
};

TEST_F(SubstraitCastTest, PrecisionTimestampMapsToTheSameCudfPrecision)
{
  struct expectation {
    std::int32_t precision;
    cudf::type_id type;
  };
  for (auto const [precision, type] : {expectation{0, cudf::type_id::TIMESTAMP_SECONDS},
                                       expectation{3, cudf::type_id::TIMESTAMP_MILLISECONDS},
                                       expectation{6, cudf::type_id::TIMESTAMP_MICROSECONDS},
                                       expectation{9, cudf::type_id::TIMESTAMP_NANOSECONDS}}) {
    auto const parsed =
      parser->parse_expression(make_timestamp_cast(precision), subquery_relations);
    auto const* cast = dynamic_cast<gqe::cast_expression const*>(parsed.get());
    ASSERT_NE(cast, nullptr);
    EXPECT_EQ(cast->out_type().id(), type) << "precision " << precision;
  }
}

TEST_F(SubstraitCastTest, PrecisionWithoutCudfTypeIsRejected)
{
  EXPECT_THROW(
    static_cast<void>(parser->parse_expression(make_timestamp_cast(12), subquery_relations)),
    std::invalid_argument);
}

namespace {

/** @brief A NULL literal of the Substrait type that `set` fills in. */
template <typename Set>
substrait::Expression make_null_literal(Set set)
{
  substrait::Expression expr;
  set(*expr.mutable_literal()->mutable_null());
  return expr;
}

}  // namespace

TEST_F(SubstraitCastTest, TypedNullLiteralsHaveTheirColumnType)
{
  using substrait_type = substrait::Type;
  struct expectation {
    substrait::Expression literal;
    cudf::data_type type;
  };
  std::vector<expectation> const expectations{
    {make_null_literal([](substrait_type& t) { t.mutable_i8(); }),
     cudf::data_type{cudf::type_id::INT8}},
    {make_null_literal([](substrait_type& t) { t.mutable_i32(); }),
     cudf::data_type{cudf::type_id::INT32}},
    {make_null_literal([](substrait_type& t) { t.mutable_i64(); }),
     cudf::data_type{cudf::type_id::INT64}},
    {make_null_literal([](substrait_type& t) { t.mutable_fp32(); }),
     cudf::data_type{cudf::type_id::FLOAT32}},
    {make_null_literal([](substrait_type& t) { t.mutable_fp64(); }),
     cudf::data_type{cudf::type_id::FLOAT64}},
    {make_null_literal([](substrait_type& t) { t.mutable_string(); }),
     cudf::data_type{cudf::type_id::STRING}},
    {make_null_literal([](substrait_type& t) { t.mutable_varchar()->set_length(10); }),
     cudf::data_type{cudf::type_id::STRING}},
    {make_null_literal([](substrait_type& t) { t.mutable_fixed_char()->set_length(1); }),
     cudf::data_type{cudf::type_id::STRING}},
    {make_null_literal([](substrait_type& t) { t.mutable_date(); }),
     cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}},
  };
  for (auto const& [literal, type] : expectations) {
    auto const parsed = parser->parse_expression(literal, subquery_relations);
    ASSERT_EQ(parsed->type(), gqe::expression::expression_type::literal) << parsed->to_string();
    EXPECT_EQ(parsed->data_type({}), type) << literal.DebugString();
  }
}

TEST_F(SubstraitCastTest, NullDecimalLiteralKeepsItsScale)
{
  auto const literal = make_null_literal([](substrait::Type& t) {
    t.mutable_decimal()->set_precision(15);
    t.mutable_decimal()->set_scale(2);
  });
  // `opms` uses the default FLOAT64 decimal representation.
  auto const parsed = parser->parse_expression(literal, subquery_relations);
  EXPECT_EQ(parsed->data_type({}), cudf::data_type{cudf::type_id::FLOAT64});

  auto decimal_opms         = opms;
  decimal_opms.decimal_type = gqe::decimal_type::decimal;
  gqe::substrait_parser decimal_parser(catalog.get(), &decimal_opms);
  auto const decimal = decimal_parser.parse_expression(literal, subquery_relations);
  EXPECT_EQ(decimal->data_type({}), (cudf::data_type{cudf::type_id::DECIMAL64, -2}));
}

TEST_F(SubstraitCastTest, NullLiteralsWithoutGqeLiteralTypeAreRejected)
{
  for (auto const& literal :
       {make_null_literal([](substrait::Type& t) { t.mutable_bool_(); }),
        make_null_literal([](substrait::Type& t) { t.mutable_i16(); }),
        make_null_literal([](substrait::Type& t) {
          t.mutable_precision_timestamp()->set_precision(6);
        })}) {
    EXPECT_THROW(static_cast<void>(parser->parse_expression(literal, subquery_relations)),
                 std::invalid_argument)
      << literal.DebugString();
  }
}
