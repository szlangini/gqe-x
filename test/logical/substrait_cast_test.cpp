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

// Unit tests for the Substrait cast target types: `precision_timestamp` maps to the cuDF timestamp
// of the same precision, and a precision without a cuDF type is rejected.

#include <gqe/catalog.hpp>
#include <gqe/expression/cast.hpp>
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
