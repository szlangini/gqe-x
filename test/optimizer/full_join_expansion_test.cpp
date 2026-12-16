/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/is_null.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/optimizer/logical_optimization.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/physical/set.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe/task_manager_context.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using rule_type = gqe::optimizer::logical_optimization_rule_type;

/** @brief Resolves every table to an unread Parquet file list (QEP lowering reads no data). */
class unread_table_provider final : public gqe::storage::table_provider {
 public:
  [[nodiscard]] std::shared_ptr<gqe::storage::table> get_table(
    std::string_view /*table_name*/) const override
  {
    return std::make_shared<gqe::storage::parquet_table>(
      std::vector<std::string>{"unused.parquet"});
  }
};

/**
 * @brief FULL OUTER joins (F9) over `l(k INT64, s STRING)` and
 * `r(k INT64, v INT64, s STRING)`.
 */
class FullJoinExpansionTest : public ::testing::Test {
 protected:
  FullJoinExpansionTest()
  {
    task_manager_context = std::make_unique<gqe::task_manager_context>();
    catalog              = std::make_unique<gqe::catalog>(task_manager_context.get());
    catalog->register_table(
      "l",
      {{"k", cudf::data_type(cudf::type_id::INT64)}, {"s", cudf::data_type(cudf::type_id::STRING)}},
      gqe::storage_kind::system_memory{},
      gqe::partitioning_schema_kind::none{});
    catalog->register_table("r",
                            {{"k", cudf::data_type(cudf::type_id::INT64)},
                             {"v", cudf::data_type(cudf::type_id::INT64)},
                             {"s", cudf::data_type(cudf::type_id::STRING)}},
                            gqe::storage_kind::system_memory{},
                            gqe::partitioning_schema_kind::none{});
    config    = gqe::optimizer::optimization_configuration({rule_type::full_join_expansion}, {});
    optimizer = std::make_unique<gqe::optimizer::logical_optimizer>(&config, catalog.get());
  }

  [[nodiscard]] static std::shared_ptr<gqe::logical::read_relation> read_l()
  {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"k", "s"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::STRING)},
      "l",
      nullptr);
  }

  [[nodiscard]] static std::shared_ptr<gqe::logical::read_relation> read_r()
  {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"k", "v", "s"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::INT64),
                                   cudf::data_type(cudf::type_id::STRING)},
      "r",
      nullptr);
  }

  /** @brief `l.k = r.k AND l.k < r.v` in [l, r] coordinates. */
  [[nodiscard]] static std::unique_ptr<gqe::expression> key_and_residual()
  {
    return std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::equal_expression>(
        std::make_shared<gqe::column_reference_expression>(0),
        std::make_shared<gqe::column_reference_expression>(2)),
      std::make_shared<gqe::less_expression>(
        std::make_shared<gqe::column_reference_expression>(0),
        std::make_shared<gqe::column_reference_expression>(3)));
  }

  /** @brief A FULL join of `l` and `r` on `l.k = r.k`, whose output is `[l.k, r.k]`. */
  [[nodiscard]] static std::shared_ptr<gqe::logical::join_relation> full_on_keys(
    std::shared_ptr<gqe::logical::relation> left, std::shared_ptr<gqe::logical::relation> right)
  {
    auto const num_left = static_cast<cudf::size_type>(left->num_columns());
    return std::make_shared<gqe::logical::join_relation>(
      std::move(left),
      std::move(right),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::make_unique<gqe::equal_expression>(
        std::make_shared<gqe::column_reference_expression>(0),
        std::make_shared<gqe::column_reference_expression>(num_left)),
      gqe::join_type_type::full,
      std::vector<cudf::size_type>{0, num_left});
  }

  std::unique_ptr<gqe::task_manager_context> task_manager_context;
  std::unique_ptr<gqe::catalog> catalog;
  gqe::optimizer::optimization_configuration config;
  std::unique_ptr<gqe::optimizer::logical_optimizer> optimizer;
  gqe::optimization_parameters params = gqe::make_optimization_parameters(true);
};

}  // namespace

/**
 * FULL(l, r, c) becomes LEFT(l, r, c) UNION ALL the NULL-padded right rows of
 * LEFT(r, l + [l.k IS NULL], c') whose marker is NULL, over the same two input relations, with the
 * same predicate in swapped coordinates. No anti join: a left-anti join can be planned as a mark
 * join, whose equality differs for NaN and which rejects STRING keys (Codex F9 r1).
 */
TEST_F(FullJoinExpansionTest, ExpandsIntoTwoLeftJoins)
{
  auto const l    = read_l();
  auto const r    = read_r();
  auto const full = std::make_shared<gqe::logical::join_relation>(
    l,
    r,
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    key_and_residual(),
    gqe::join_type_type::full,
    std::vector<cudf::size_type>{1, 3, 0});
  auto const root = optimizer->optimize(full);

  ASSERT_EQ(root->type(), gqe::logical::relation::relation_type::set) << root->to_string();
  EXPECT_EQ(static_cast<gqe::logical::set_relation const&>(*root).set_operator(),
            gqe::logical::set_relation::set_union_all);
  auto const branches = root->children_unsafe();
  ASSERT_EQ(branches.size(), 2u);

  auto const* left_join = dynamic_cast<gqe::logical::join_relation const*>(branches[0]);
  ASSERT_NE(left_join, nullptr);
  EXPECT_EQ(left_join->join_type(), gqe::join_type_type::left);
  EXPECT_EQ(left_join->condition()->to_string(), key_and_residual()->to_string());
  EXPECT_EQ(left_join->projection_indices(), (std::vector<cudf::size_type>{1, 3, 0}));
  EXPECT_EQ(left_join->children_unsafe()[0], l.get());
  EXPECT_EQ(left_join->children_unsafe()[1], r.get());

  auto const* padded = dynamic_cast<gqe::logical::project_relation const*>(branches[1]);
  ASSERT_NE(padded, nullptr);
  auto const outputs = padded->output_expressions_unsafe();
  ASSERT_EQ(outputs.size(), 3u);
  EXPECT_EQ(outputs[0]->to_string(), gqe::literal_expression<std::string>("", true).to_string());
  EXPECT_EQ(outputs[1]->to_string(), gqe::column_reference_expression(1).to_string());
  EXPECT_EQ(outputs[2]->to_string(), gqe::literal_expression<int64_t>(0, true).to_string());
  EXPECT_EQ(root->data_types(), left_join->data_types());
  EXPECT_EQ(padded->data_types(), left_join->data_types());

  // The right rows whose marker (column 3 of [r.k, r.v, r.s, m]) is NULL, as [r.k, r.v, r.s].
  auto const* unmatched =
    dynamic_cast<gqe::logical::filter_relation const*>(padded->children_unsafe()[0]);
  ASSERT_NE(unmatched, nullptr);
  EXPECT_EQ(
    unmatched->condition()->to_string(),
    gqe::is_null_expression(std::make_shared<gqe::column_reference_expression>(3)).to_string());
  EXPECT_EQ(unmatched->projection_indices(), (std::vector<cudf::size_type>{0, 1, 2}));

  auto const* probe =
    dynamic_cast<gqe::logical::join_relation const*>(unmatched->children_unsafe()[0]);
  ASSERT_NE(probe, nullptr);
  EXPECT_EQ(probe->join_type(), gqe::join_type_type::left);
  EXPECT_EQ(probe->children_unsafe()[0], r.get());
  // r has 3 columns and l + [m] 3: the marker is column 5 of the join's input.
  EXPECT_EQ(probe->projection_indices(), (std::vector<cudf::size_type>{0, 1, 2, 5}));
  // l.k -> 3, r.k -> 0, r.v -> 1.
  auto const swapped = gqe::logical_and_expression(
    std::make_shared<gqe::equal_expression>(std::make_shared<gqe::column_reference_expression>(3),
                                            std::make_shared<gqe::column_reference_expression>(0)),
    std::make_shared<gqe::less_expression>(std::make_shared<gqe::column_reference_expression>(3),
                                           std::make_shared<gqe::column_reference_expression>(1)));
  EXPECT_EQ(probe->condition()->to_string(), swapped.to_string());

  // l with a marker that is never NULL.
  auto const* marked =
    dynamic_cast<gqe::logical::project_relation const*>(probe->children_unsafe()[1]);
  ASSERT_NE(marked, nullptr);
  EXPECT_EQ(marked->children_unsafe()[0], l.get());
  auto const marked_outputs = marked->output_expressions_unsafe();
  ASSERT_EQ(marked_outputs.size(), 3u);
  EXPECT_EQ(marked_outputs[0]->to_string(), gqe::column_reference_expression(0).to_string());
  EXPECT_EQ(marked_outputs[1]->to_string(), gqe::column_reference_expression(1).to_string());
  EXPECT_EQ(
    marked_outputs[2]->to_string(),
    gqe::is_null_expression(std::make_shared<gqe::column_reference_expression>(0)).to_string());
}

/**
 * A FULL join whose condition casts to a type that the join AST computes in a wider type stays
 * and fails loudly in QEP lowering: `CAST(l.k AS REAL) < CAST(r.v AS REAL)` would compare in
 * FLOAT64 (Codex F9 r1: 16777216 and 16777217 are equal as REAL, not as DOUBLE). INT64 and FLOAT64
 * casts are exact in the AST and expand.
 */
TEST_F(FullJoinExpansionTest, WidenedCastsStay)
{
  auto const condition = [](cudf::type_id id) {
    return std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::equal_expression>(
        std::make_shared<gqe::column_reference_expression>(0),
        std::make_shared<gqe::column_reference_expression>(2)),
      std::make_shared<gqe::less_expression>(
        std::make_shared<gqe::cast_expression>(
          std::make_shared<gqe::column_reference_expression>(0), cudf::data_type(id)),
        std::make_shared<gqe::cast_expression>(
          std::make_shared<gqe::column_reference_expression>(3), cudf::data_type(id))));
  };
  for (auto const& [id, expands] : {std::pair{cudf::type_id::FLOAT32, false},
                                    std::pair{cudf::type_id::INT32, false},
                                    std::pair{cudf::type_id::FLOAT64, true},
                                    std::pair{cudf::type_id::INT64, true}}) {
    auto const full = std::make_shared<gqe::logical::join_relation>(
      read_l(),
      read_r(),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      condition(id),
      gqe::join_type_type::full,
      std::vector<cudf::size_type>{0, 2});
    auto const root = optimizer->optimize(full);
    EXPECT_EQ(root->type() == gqe::logical::relation::relation_type::set, expands)
      << static_cast<int>(id) << root->to_string();
  }
}

/**
 * A residual with an integer division or a DOUBLE-to-BIGINT cast keeps the FULL join unexpanded:
 * GQE truncates both, DuckDB divides as DOUBLE and rounds the cast (Codex F9 r2). The same
 * comparison in DOUBLE expands.
 */
TEST_F(FullJoinExpansionTest, TruncatingResidualsStay)
{
  auto const column = [](cudf::size_type index) {
    return std::make_shared<gqe::column_reference_expression>(index);
  };
  auto const as = [](std::shared_ptr<gqe::expression> value, cudf::type_id id) {
    return std::make_shared<gqe::cast_expression>(std::move(value), cudf::data_type(id));
  };
  auto const halved_double = [&] {
    return std::make_shared<gqe::divide_expression>(as(column(0), cudf::type_id::FLOAT64),
                                                    as(column(3), cudf::type_id::FLOAT64));
  };
  std::vector<std::pair<std::shared_ptr<gqe::expression>, bool>> residuals;
  // l.k / r.v > r.k
  residuals.emplace_back(
    std::make_shared<gqe::greater_expression>(
      std::make_shared<gqe::divide_expression>(column(0), column(3)), column(2)),
    false);
  // CAST(CAST(l.k AS DOUBLE) / CAST(r.v AS DOUBLE) AS BIGINT) > r.k
  residuals.emplace_back(
    std::make_shared<gqe::greater_expression>(as(halved_double(), cudf::type_id::INT64), column(2)),
    false);
  // CAST(l.k AS DOUBLE) / CAST(r.v AS DOUBLE) > CAST(r.k AS DOUBLE)
  residuals.emplace_back(std::make_shared<gqe::greater_expression>(
                           halved_double(), as(column(2), cudf::type_id::FLOAT64)),
                         true);
  for (auto const& [residual, expands] : residuals) {
    auto const full = std::make_shared<gqe::logical::join_relation>(
      read_l(),
      read_r(),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::make_unique<gqe::logical_and_expression>(
        std::make_shared<gqe::equal_expression>(column(0), column(2)), residual),
      gqe::join_type_type::full,
      std::vector<cudf::size_type>{0, 2});
    auto const root = optimizer->optimize(full);
    EXPECT_EQ(root->type() == gqe::logical::relation::relation_type::set, expands)
      << residual->to_string() << root->to_string();
  }
}

/**
 * Nested FULL joins expand up to `max_nesting` (3) along a path; a deeper one stays and fails
 * loudly in QEP lowering. Each expansion reads its inputs twice, so tree walks of the DAG (plan
 * printers, the table-name collector) visit the innermost inputs 2^n times.
 */
TEST_F(FullJoinExpansionTest, NestedExpansionIsBounded)
{
  std::shared_ptr<gqe::logical::relation> plan = read_l();
  for (int i = 0; i < 4; ++i) {
    plan = full_on_keys(plan, read_l());
  }
  auto const root = optimizer->optimize(plan);
  ASSERT_EQ(root->type(), gqe::logical::relation::relation_type::join) << root->to_string();
  EXPECT_EQ(static_cast<gqe::logical::join_relation const&>(*root).join_type(),
            gqe::join_type_type::full);
  // The three inner FULL joins expanded.
  auto const* inner = root->children_unsafe()[0];
  ASSERT_EQ(inner->type(), gqe::logical::relation::relation_type::set);

  std::shared_ptr<gqe::logical::relation> three = read_l();
  for (int i = 0; i < 3; ++i) {
    three = full_on_keys(three, read_l());
  }
  EXPECT_EQ(optimizer->optimize(three)->type(), gqe::logical::relation::relation_type::set);
}

/** A count-only FULL join (empty projection) stays and fails loudly in QEP lowering. */
TEST_F(FullJoinExpansionTest, CountOnlyFullJoinsStay)
{
  auto const full = std::make_shared<gqe::logical::join_relation>(
    read_l(),
    read_r(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    key_and_residual(),
    gqe::join_type_type::full,
    std::vector<cudf::size_type>{});
  auto const root = optimizer->optimize(full);
  ASSERT_EQ(root->type(), gqe::logical::relation::relation_type::join);
  EXPECT_EQ(static_cast<gqe::logical::join_relation const&>(*root).join_type(),
            gqe::join_type_type::full);
}

/**
 * The expansion lowers to QEP, and its two joins read one physical relation per input: the
 * physical builder keeps the shared logical inputs shared, so each input is evaluated once.
 */
TEST_F(FullJoinExpansionTest, ExpansionLowersToQepWithSharedInputs)
{
  auto const full = std::make_shared<gqe::logical::join_relation>(
    read_l(),
    read_r(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    key_and_residual(),
    gqe::join_type_type::full,
    std::vector<cudf::size_type>{1, 3, 0});
  auto const root = optimizer->optimize(full);
  gqe::physical_plan_builder builder(catalog.get(), &params);
  auto const physical = builder.build(root.get());
  ASSERT_EQ(physical->type(), gqe::physical::relation::relation_type::union_all);
  auto const branches = physical->children_unsafe();
  ASSERT_EQ(branches.size(), 2u);
  auto const left_inputs = branches[0]->children_unsafe();
  ASSERT_EQ(left_inputs.size(), 2u);
  // Below the padding project and the marker filter: the second join, over r and l + [m].
  auto const* probe = branches[1];
  while (probe->children_unsafe().size() == 1) {
    probe = probe->children_unsafe()[0];
  }
  auto const probe_inputs = probe->children_unsafe();
  ASSERT_EQ(probe_inputs.size(), 2u);
  EXPECT_EQ(left_inputs[1], probe_inputs[0]);
  ASSERT_EQ(probe_inputs[1]->children_unsafe().size(), 1u);
  EXPECT_EQ(left_inputs[0], probe_inputs[1]->children_unsafe()[0]);

  unread_table_provider const provider;
  auto const identified = gqe::physical::make_identified_plan(physical);
  EXPECT_NO_THROW(std::ignore =
                    gqe::qep::physical_qep_transformation(identified, &provider, params));
}

/**
 * Build 041 (GPU): `a FULL JOIN b ON a.name = b.name`, where `a.name` is `CASE WHEN ... THEN
 * 'AFRICA'
 * ... ELSE CAST(NULL AS VARCHAR) END` and `b.name` is `r_name`, reached QEP lowering unexpanded in
 * both join orders ("broadcast QEP lowering supports only inner, left, left-semi, and left-anti
 * joins"). DataFusion types the CASE as Utf8 and the column as Utf8View, so the Substrait condition
 * is `a.name = CAST(b.name AS STRING)`: a STRING-to-STRING cast, which the widened-cast check
 * rejected, and which keeps the key out of the equality keys. The expansion drops such identity
 * casts; it then expands into joins on bare STRING keys, which lower to QEP. A cast that changes
 * the type still keeps the join unexpanded (WidenedCastsStay).
 */
TEST_F(FullJoinExpansionTest, IdentityStringCastKeysExpandAndLower)
{
  using gqe::column_reference_expression;
  auto const string_type = cudf::data_type(cudf::type_id::STRING);
  // a: [id, CASE WHEN k = 0 THEN 'AFRICA' ELSE NULL END] over l.
  auto const case_side = [&] {
    std::vector<std::unique_ptr<gqe::expression>> columns;
    columns.push_back(std::make_unique<column_reference_expression>(0));
    columns.push_back(std::make_unique<gqe::if_then_else_expression>(
      std::make_shared<gqe::equal_expression>(
        std::make_shared<column_reference_expression>(0),
        std::make_shared<gqe::literal_expression<int64_t>>(0)),
      std::make_shared<gqe::literal_expression<std::string>>("AFRICA"),
      std::make_shared<gqe::literal_expression<std::string>>("", true)));
    return std::make_shared<gqe::logical::project_relation>(
      read_l(), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(columns));
  };
  // b: [rk, name] over r.
  auto const column_side = [&] {
    std::vector<std::unique_ptr<gqe::expression>> columns;
    columns.push_back(std::make_unique<column_reference_expression>(0));
    columns.push_back(std::make_unique<column_reference_expression>(2));
    return std::make_shared<gqe::logical::project_relation>(
      read_r(), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(columns));
  };
  for (bool const case_left : {true, false}) {
    SCOPED_TRACE(case_left);
    std::shared_ptr<gqe::logical::relation> left  = case_left ? case_side() : column_side();
    std::shared_ptr<gqe::logical::relation> right = case_left ? column_side() : case_side();
    // a.name = CAST(b.name AS STRING), with b on either side; output [a.id, b.rk].
    auto const case_name   = case_left ? 1 : 3;
    auto const column_name = case_left ? 3 : 1;
    auto condition         = std::make_unique<gqe::equal_expression>(
      std::make_shared<column_reference_expression>(case_name),
      std::make_shared<gqe::cast_expression>(
        std::make_shared<column_reference_expression>(column_name), string_type));
    auto const full = std::make_shared<gqe::logical::join_relation>(
      std::move(left),
      std::move(right),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(condition),
      gqe::join_type_type::full,
      case_left ? std::vector<cudf::size_type>{0, 2} : std::vector<cudf::size_type>{2, 0});
    auto const root = optimizer->optimize(full);
    ASSERT_EQ(root->type(), gqe::logical::relation::relation_type::set) << root->to_string();
    gqe::physical_plan_builder builder(catalog.get(), &params);
    auto const physical = builder.build(root.get());
    ASSERT_EQ(physical->type(), gqe::physical::relation::relation_type::union_all);
    unread_table_provider const provider;
    auto const identified = gqe::physical::make_identified_plan(physical);
    EXPECT_NO_THROW(std::ignore =
                      gqe::qep::physical_qep_transformation(identified, &provider, params));
  }
}
