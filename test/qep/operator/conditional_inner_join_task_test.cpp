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

#include "join_task_test_util.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/qep/operator/conditional_inner_join.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/sorting.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

using namespace gqe_test;
namespace qep = gqe::qep;

/** @brief Checks conditional pair multiplicity, orientation, and deferred ownership. */
class QepConditionalInnerJoinTaskTest : public QepJoinTaskTestBase {
 protected:
  static auto predicate()
  {
    return std::make_unique<gqe::less_expression>(
      std::make_shared<gqe::column_reference_expression>(1),
      std::make_shared<gqe::column_reference_expression>(3));
  }
  static auto make_probe(bool is_build_left, bool count = false)
  {
    return qep::conditional_inner_join_probe_task{
      2,
      2,
      predicate(),
      is_build_left,
      count ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{2, 0, 2},
      std::vector<cudf::data_type>(count ? 0 : 3, cudf::data_type{cudf::type_id::INT64})};
  }
};

TEST_F(QepConditionalInnerJoinTaskTest, DuplicateMatchesPreserveLogicalProjectionForBothBuildSides)
{
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    auto left  = two_int64_columns({100, 200, 300}, {1, 5, 20});
    auto right = two_int64_columns({10, 10, 30}, {10, 10, 2});
    qep::conditional_inner_join_build_task task{2, {1}, {0}};
    auto build    = fold(task, {is_build_left ? left : right});
    auto output   = probe(make_probe(is_build_left), build, is_build_left ? right : left);
    auto gathered = gather(output);
    auto sorted   = cudf::sort(*qep::to_table_view(gathered));
    int64_column_wrapper expected_right{10, 10, 10, 10, 30};
    int64_column_wrapper expected_left{100, 100, 200, 200, 100};
    cudf::table_view expected{{expected_right, expected_left, expected_right}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(sorted->view(), expected);
    EXPECT_EQ(qep::try_row_count(
                probe(make_probe(is_build_left, true), build, is_build_left ? right : left)),
              5);
  }
}

TEST_F(QepConditionalInnerJoinTaskTest, NullableResidualsAndMasksExcludeUnknownPairs)
{
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column_wrapper{1, 2, 3}.release());
    columns.push_back(int64_column_wrapper{{1, 2, 3}, {true, false, true}}.release());
    auto left = with_valid_mask(bool_column_wrapper{true, true, false}.release(),
                                table_state(std::move(columns)));
    columns.push_back(int64_column_wrapper{10, 20, 30}.release());
    columns.push_back(int64_column_wrapper{{10, 20, 30}, {true, false, true}}.release());
    auto right = with_valid_mask(bool_column_wrapper{true, true, false}.release(),
                                 table_state(std::move(columns)));
    qep::conditional_inner_join_build_task task{2, {1}, {}};
    auto build = fold(task, {is_build_left ? left : right});
    EXPECT_EQ(qep::try_row_count(
                probe(make_probe(is_build_left, true), build, is_build_left ? right : left)),
              1);
  }
}

TEST_F(QepConditionalInnerJoinTaskTest, EmptyBuildAndProbeProduceTypedEmptyAndZeroCount)
{
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    qep::conditional_inner_join_build_task task{2, {1}, {0}};
    for (auto chunks : {std::vector<qep::state_container>{},
                        std::vector<qep::state_container>{two_int64_columns({}, {})}}) {
      auto build  = fold(task, chunks);
      auto input  = two_int64_columns({1}, {10});
      auto output = gather(probe(make_probe(is_build_left), build, input));
      int64_column_wrapper empty{};
      cudf::table_view expected{{empty, empty, empty}};
      CUDF_TEST_EXPECT_TABLES_EQUAL(*qep::to_table_view(output), expected);
      EXPECT_EQ(qep::try_row_count(probe(make_probe(is_build_left, true), build, input)), 0);
    }
    auto build = fold(task, {two_int64_columns({1}, {10})});
    EXPECT_EQ(
      qep::try_row_count(probe(make_probe(is_build_left, true), build, two_int64_columns({}, {}))),
      0);
  }
}

TEST_F(QepConditionalInnerJoinTaskTest, PredicatesMustReferenceBothInputs)
{
  EXPECT_THROW((qep::conditional_inner_join_build_task{2, {}, {0}}), std::invalid_argument);
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    for (int side : {-1, 0, 1}) {
      std::shared_ptr<gqe::expression> operand =
        side < 0
          ? std::shared_ptr<gqe::expression>{std::make_shared<gqe::literal_expression<int64_t>>(1)}
          : std::shared_ptr<gqe::expression>{
              std::make_shared<gqe::column_reference_expression>(side * 2)};
      auto residual = std::make_unique<gqe::less_expression>(
        operand, std::make_shared<gqe::literal_expression<int64_t>>(2));
      EXPECT_THROW(
        (qep::conditional_inner_join_probe_task{2, 2, std::move(residual), is_build_left, {}, {}}),
        std::invalid_argument);
    }
  }
}

TEST_F(QepConditionalInnerJoinTaskTest, MaskedIndirectUtf8PayloadsSurviveInputsAndShareSelection)
{
  qep::conditional_inner_join_build_task task{2, {1}, {0}};
  auto clone = task.clone();
  auto build = fold(static_cast<qep::conditional_inner_join_build_task const&>(*clone),
                    {two_int64_columns({10}, {10}), two_int64_columns({20}, {20})});
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(string_column_wrapper{"café", "東京", "skip"}.release());
  columns.push_back(int64_column_wrapper{1, 15, 99}.release());
  auto input  = indirect_columns(table_state(std::move(columns)), {1, 2, 0, 0});
  auto source = std::get<qep::state_kind::indirect_column>(*input[0])
                  .state()
                  ->gather_source()
                  ->relation_source();
  input =
    with_valid_mask(bool_column_wrapper{true, false, true, false}.release(), std::move(input));
  qep::conditional_inner_join_probe_task task_probe{2,
                                                    2,
                                                    predicate(),
                                                    false,
                                                    {0, 2, 0},
                                                    {cudf::data_type{cudf::type_id::STRING},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::STRING}}};
  cudf::get_default_stream().sync();
  gqe::query_context stream_context{gqe::make_optimization_parameters(true)};
  auto const stream = stream_context.create_stream("test/stream");
  rmm::mr::tracking_resource_adaptor resource{cudf::get_current_device_resource_ref()};
  auto output = probe(task_probe, build, input, stream, resource);
  input.clear();
  build.clear();
  stream.ref().sync();
  auto selected = std::get<qep::state_kind::indirect_column>(*output[0]).state()->gather_source();
  EXPECT_EQ(selected->relation_source(), source);
  EXPECT_EQ(selected,
            std::get<qep::state_kind::indirect_column>(*output[2]).state()->gather_source());
  EXPECT_TRUE(resource.get_outstanding_allocations().contains(
    const_cast<void*>(selected->position_list()->column().view().head())));
  auto gathered = gather(output);
  auto sorted   = cudf::sort(*qep::to_table_view(gathered));
  string_column_wrapper expected_left{"café", "café", "東京"};
  int64_column_wrapper expected_right{10, 20, 20};
  cudf::table_view expected{{expected_left, expected_right, expected_left}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted->view(), expected);
}

TEST_F(QepConditionalInnerJoinTaskTest, InvalidMetadataIsRejected)
{
  EXPECT_THROW((qep::conditional_inner_join_build_task{0, {}, {}}), std::invalid_argument);
  EXPECT_THROW((qep::conditional_inner_join_build_task{2, {2}, {}}), std::invalid_argument);
  EXPECT_THROW((qep::conditional_inner_join_build_task{2, {0}, {2}}), std::invalid_argument);
  EXPECT_THROW((qep::conditional_inner_join_probe_task{2, 2, nullptr, false, {}, {}}),
               std::invalid_argument);
  EXPECT_THROW((qep::conditional_inner_join_probe_task{
                 2, 2, predicate(), false, {4}, {cudf::data_type{cudf::type_id::INT64}}}),
               std::invalid_argument);
}

TEST_F(QepConditionalInnerJoinTaskTest, IndirectBuildChunksKeepPayloadAndPredicateAlignment)
{
  qep::conditional_inner_join_build_task task{2, {1}, {0}};
  // Payload differs from the predicate operand. The masked-out row (110, 60) would match 25.
  auto first  = indirect_columns(two_int64_columns({110, 120, 130}, {60, 20, 30}), {2, 0, 1});
  first       = with_valid_mask(bool_column_wrapper{true, false, true}.release(), std::move(first));
  auto second = indirect_columns(two_int64_columns({140, 150}, {40, 50}), {1, 0});
  auto build  = fold(task, {first, second});
  auto output = probe(make_probe(false), build, two_int64_columns({100}, {25}));
  first.clear();
  second.clear();
  build.clear();
  auto gathered = gather(output);
  auto sorted   = cudf::sort(*qep::to_table_view(gathered));
  int64_column_wrapper expected_right{130, 140, 150};
  int64_column_wrapper expected_left{100, 100, 100};
  cudf::table_view expected{{expected_right, expected_left, expected_right}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted->view(), expected);
}

TEST_F(QepConditionalInnerJoinTaskTest, PredicateDoesNotMaterializeUnusedNestedPayload)
{
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::test::lists_column_wrapper<int64_t>{{1, 2}, {3}, {4, 5}}.release());
    columns.push_back(int64_column_wrapper{10, 10, 10}.release());
    auto left = indirect_columns(table_state(std::move(columns)), {2, 0, 1});
    left      = with_valid_mask(bool_column_wrapper{true, true, false}.release(), std::move(left));
    columns.push_back(int64_column_wrapper{20, 5, 30}.release());
    auto right = table_state(std::move(columns));
    qep::conditional_inner_join_build_task task{is_build_left ? 2 : 1, {is_build_left ? 1 : 0}, {}};
    auto build = fold(task, {is_build_left ? left : right});
    qep::conditional_inner_join_probe_task task_probe{
      2,
      1,
      std::make_unique<gqe::greater_expression>(
        std::make_shared<gqe::column_reference_expression>(2),
        std::make_shared<gqe::column_reference_expression>(1)),
      is_build_left,
      {},
      {}};
    EXPECT_EQ(qep::try_row_count(probe(task_probe, build, is_build_left ? right : left)), 4);
  }
}

TEST_F(QepConditionalInnerJoinTaskTest, SharedBuildAndProjectedCloneSurviveTwoProbeStreams)
{
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    gqe::query_context first_stream_context{gqe::make_optimization_parameters(true)};
    auto const first_stream = first_stream_context.create_stream("test/first_stream");
    gqe::query_context second_stream_context{gqe::make_optimization_parameters(true)};
    auto const second_stream = second_stream_context.create_stream("test/second_stream");
    rmm::mr::tracking_resource_adaptor resource{cudf::get_current_device_resource_ref()};
    auto left  = two_int64_columns({100, 200}, {1, 5});
    auto right = two_int64_columns({10, 20}, {10, 20});
    cudf::get_default_stream().sync();
    qep::conditional_inner_join_build_task task{2, {1}, {0}};
    auto build = fold(task, {is_build_left ? left : right}, first_stream, resource);
    // The executor establishes build readiness before independent consumer streams run.
    first_stream.ref().sync();
    auto clone               = make_probe(is_build_left).clone();
    auto const& cloned_probe = static_cast<qep::conditional_inner_join_probe_task const&>(*clone);
    auto first  = probe(cloned_probe, build, is_build_left ? right : left, first_stream, resource);
    auto second = probe(cloned_probe, build, is_build_left ? right : left, second_stream, resource);
    left.clear();
    right.clear();
    build.clear();
    clone.reset();
    first_stream.ref().sync();
    second_stream.ref().sync();
    auto first_values  = gather(first);
    auto second_values = gather(second);
    auto first_sorted  = cudf::sort(*qep::to_table_view(first_values));
    auto second_sorted = cudf::sort(*qep::to_table_view(second_values));
    int64_column_wrapper expected_right{10, 10, 20, 20};
    int64_column_wrapper expected_left{100, 200, 100, 200};
    cudf::table_view expected{{expected_right, expected_left, expected_right}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(first_sorted->view(), expected);
    CUDF_TEST_EXPECT_TABLES_EQUAL(second_sorted->view(), expected);
  }
}

TEST_F(QepConditionalInnerJoinTaskTest, UnequalInputWidthsPreserveLogicalCoordinates)
{
  for (bool is_build_left : {false, true}) {
    SCOPED_TRACE(is_build_left ? "Build left" : "Build right");
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column_wrapper{1, 3}.release());
    auto left  = table_state(std::move(columns));
    auto right = two_int64_columns({20, 40}, {2, 4});
    qep::conditional_inner_join_build_task task{
      is_build_left ? 1 : 2, {is_build_left ? 0 : 1}, {0}};
    auto build = fold(task, {is_build_left ? left : right});
    qep::conditional_inner_join_probe_task task_probe{
      1,
      2,
      std::make_unique<gqe::less_expression>(std::make_shared<gqe::column_reference_expression>(0),
                                             std::make_shared<gqe::column_reference_expression>(2)),
      is_build_left,
      {1, 0, 1},
      std::vector<cudf::data_type>(3, cudf::data_type{cudf::type_id::INT64})};
    auto clone    = task_probe.clone();
    auto output   = probe(static_cast<qep::conditional_inner_join_probe_task const&>(*clone),
                        build,
                        is_build_left ? right : left);
    auto gathered = gather(output);
    auto sorted   = cudf::sort(*qep::to_table_view(gathered));
    int64_column_wrapper expected_left{1, 1, 3};
    int64_column_wrapper expected_right{20, 40, 40};
    cudf::table_view expected{{expected_right, expected_left, expected_right}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(sorted->view(), expected);
  }
}

namespace {

/** @brief DuckDB's BLOB text of `bytes` (loader rule L3). */
std::string l3_text(std::vector<unsigned char> const& bytes)
{
  std::string text;
  for (auto const c : bytes) {
    if (c >= 0x20 && c <= 0x7E && c != 0x22 && c != 0x27 && c != 0x5C) {
      text.push_back(static_cast<char>(c));
    } else {
      char escape[5];
      std::snprintf(escape, sizeof(escape), "\\x%02X", c);
      text += escape;
    }
  }
  return text;
}

void put_u32(std::vector<unsigned char>& bytes, std::uint32_t v)
{
  for (int k = 0; k < 4; ++k) {
    bytes.push_back(static_cast<unsigned char>((v >> (8 * k)) & 0xFF));
  }
}

void put_double(std::vector<unsigned char>& bytes, double v)
{
  auto const bits = std::bit_cast<std::uint64_t>(v);
  for (int k = 0; k < 8; ++k) {
    bytes.push_back(static_cast<unsigned char>((bits >> (8 * k)) & 0xFF));
  }
}

/** @brief The L3 text of the WKB POINT (x y). */
std::string point_text(double x, double y)
{
  std::vector<unsigned char> bytes{1};
  put_u32(bytes, 1);
  put_double(bytes, x);
  put_double(bytes, y);
  return l3_text(bytes);
}

/** @brief The L3 text of the WKB POLYGON of the axis-parallel square [x0, x1] x [y0, y1]. */
std::string square_text(double x0, double y0, double x1, double y1)
{
  std::vector<unsigned char> bytes{1};
  put_u32(bytes, 3);
  put_u32(bytes, 1);
  put_u32(bytes, 5);
  for (auto const& [x, y] : {std::pair{x0, y0},
                            std::pair{x1, y0},
                            std::pair{x1, y1},
                            std::pair{x0, y1},
                            std::pair{x0, y0}}) {
    put_double(bytes, x);
    put_double(bytes, y);
  }
  return l3_text(bytes);
}

/** @brief A table of an INT64 key and an L3 geometry (NULL where `geometry` is empty). */
gqe::qep::state_container keyed_geometries(std::vector<int64_t> const& keys,
                                           std::vector<std::optional<std::string>> const& geometry)
{
  std::vector<std::string> texts;
  std::vector<bool> valid;
  for (auto const& g : geometry) {
    texts.push_back(g.value_or(""));
    valid.push_back(g.has_value());
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column_wrapper(keys.begin(), keys.end()).release());
  columns.push_back(string_column_wrapper(texts.begin(), texts.end(), valid.begin()).release());
  return table_state(std::move(columns));
}

using evidence_events = std::vector<std::pair<gqe::utility::detail::evidence_event, std::string>>;

evidence_events& recorded_events()
{
  static evidence_events events;
  return events;
}

void record_event(gqe::utility::detail::evidence_event event, std::string_view message) noexcept
{
  try {
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

}  // namespace

/**
 * Spatial S2b (q10): a LEFT join whose whole condition is ST_Within(build point, probe polygon),
 * the right input (the points) built. One probe row matching many build rows appears in many
 * pairs (q10's fixture zone 434037 matches 498 trips; the full data's zone 61858 2,051,595):
 * every pair is kept, and only the probe rows without a pair (a polygon without points, a NULL
 * polygon) are NULL-extended, once each; over several build chunks and several probe batches; as
 * a count; against a schema-bearing empty build (every probe row extended) and an empty probe.
 */
class QepSpatialLeftJoinTaskTest : public QepJoinTaskTestBase {
 protected:
  static constexpr int many = 3000;

  static auto make_probe(bool count = false)
  {
    auto residual = std::make_unique<gqe::spatial_predicate_expression>(
      gqe::scalar_function_expression::function_kind::st_within,
      std::make_shared<gqe::column_reference_expression>(3),
      std::make_shared<gqe::column_reference_expression>(1));
    return qep::conditional_inner_join_probe_task{
      2,
      2,
      std::move(residual),
      false,
      count ? std::vector<cudf::size_type>{} : std::vector<cudf::size_type>{0, 2},
      std::vector<cudf::data_type>(count ? 0 : 2, cudf::data_type{cudf::type_id::INT64}),
      true};
  }

  /** @brief Polygons 1 (many points), 2 (one point), 3 (none), 4 (NULL); in one or two batches. */
  static std::vector<gqe::qep::state_container> polygons(bool split)
  {
    std::vector<int64_t> keys{1, 2, 3, 4};
    std::vector<std::optional<std::string>> g{square_text(0, 0, 10, 10),
                                              square_text(20, 20, 21, 21),
                                              square_text(100, 100, 101, 101),
                                              std::nullopt};
    if (!split) { return {keyed_geometries(keys, g)}; }
    return {keyed_geometries({1, 3}, {g[0], g[2]}), keyed_geometries({2, 4}, {g[1], g[3]})};
  }

  /** @brief `many` points in polygon 1, one in polygon 2, 5 outside, one NULL; in two chunks. */
  static std::vector<gqe::qep::state_container> points()
  {
    std::vector<int64_t> first_keys;
    std::vector<std::optional<std::string>> first;
    for (int i = 0; i < many; ++i) {
      first_keys.push_back(1000 + i);
      first.push_back(point_text(1.0 + 0.002 * i, 5.0 + 0.001 * (i % 7)));
    }
    std::vector<int64_t> second_keys{900, 901, 902, 903, 904, 905, 906};
    std::vector<std::optional<std::string>> second{point_text(20.5, 20.5),
                                                   point_text(50, 50),
                                                   point_text(-1, -1),
                                                   point_text(10.5, 5),
                                                   point_text(99, 99),
                                                   point_text(30, 30),
                                                   std::nullopt};
    return {keyed_geometries(first_keys, first), keyed_geometries(second_keys, second)};
  }

  /** @brief The sorted (polygon key, point key) rows that DuckDB returns. */
  static std::pair<std::vector<int64_t>, std::vector<std::optional<int64_t>>> expected()
  {
    std::vector<std::pair<int64_t, std::optional<int64_t>>> rows;
    for (int i = 0; i < many; ++i) {
      rows.emplace_back(1, 1000 + i);
    }
    rows.emplace_back(2, 900);
    rows.emplace_back(3, std::nullopt);
    rows.emplace_back(4, std::nullopt);
    std::sort(rows.begin(), rows.end());
    std::pair<std::vector<int64_t>, std::vector<std::optional<int64_t>>> out;
    for (auto const& [l, r] : rows) {
      out.first.push_back(l);
      out.second.push_back(r);
    }
    return out;
  }

  /** @brief The output rows, sorted (NULL point keys first, as std::optional orders). */
  std::pair<std::vector<int64_t>, std::vector<std::optional<int64_t>>> rows_of(
    std::vector<gqe::qep::state_container> const& outputs)
  {
    std::vector<std::pair<int64_t, std::optional<int64_t>>> rows;
    for (auto const& output : outputs) {
      auto gathered = gather(output);
      auto table    = qep::to_table_view(gathered);
      EXPECT_TRUE(table.has_value());
      if (!table.has_value()) { return {}; }
      auto const [lv, lm] = cudf::test::to_host<int64_t>(table->column(0));
      auto const [rv, rm] = cudf::test::to_host<int64_t>(table->column(1));
      for (cudf::size_type i = 0; i < table->num_rows(); ++i) {
        bool const valid = !table->column(1).nullable() || cudf::bit_is_set(rm.data(), i);
        rows.emplace_back(lv[i], valid ? std::optional<int64_t>(rv[i]) : std::nullopt);
      }
    }
    std::sort(rows.begin(), rows.end());
    std::pair<std::vector<int64_t>, std::vector<std::optional<int64_t>>> out;
    for (auto const& [l, r] : rows) {
      out.first.push_back(l);
      out.second.push_back(r);
    }
    return out;
  }
};

TEST_F(QepSpatialLeftJoinTaskTest, EveryPairIsKeptAndOnlyUnmatchedRowsAreExtended)
{
  qep::conditional_inner_join_build_task build_task{2, {1}, {0}};
  auto const build = fold(build_task, points());
  for (bool split : {false, true}) {
    SCOPED_TRACE(split ? "Two probe batches" : "One probe batch");
    std::vector<gqe::qep::state_container> outputs;
    cudf::size_type count = 0;
    for (auto const& batch : polygons(split)) {
      outputs.push_back(probe(make_probe(), build, batch));
      count += qep::try_row_count(probe(make_probe(true), build, batch)).value_or(-1);
    }
    auto const got = rows_of(outputs);
    auto const want = expected();
    EXPECT_EQ(got.first, want.first);
    EXPECT_EQ(got.second, want.second);
    EXPECT_EQ(count, many + 3);
  }
}

TEST_F(QepSpatialLeftJoinTaskTest, EmptyBuildExtendsEveryRowAndEmptyProbeHasNone)
{
  qep::conditional_inner_join_build_task build_task{2, {1}, {0}};
  auto const empty_build = fold(build_task, {keyed_geometries({}, {})});
  auto const input       = polygons(false);
  auto const got         = rows_of({probe(make_probe(), empty_build, input[0])});
  EXPECT_EQ(got.first, (std::vector<int64_t>{1, 2, 3, 4}));
  EXPECT_EQ(got.second, (std::vector<std::optional<int64_t>>(4, std::nullopt)));
  EXPECT_EQ(qep::try_row_count(probe(make_probe(true), empty_build, input[0])), 4);
  auto const build = fold(build_task, points());
  EXPECT_EQ(qep::try_row_count(probe(make_probe(true), build, keyed_geometries({}, {}))), 0);
  EXPECT_TRUE(rows_of({probe(make_probe(), build, keyed_geometries({}, {}))}).first.empty());
  // A build without any chunk has no schema to NULL-extend: refused loudly.
  auto const no_chunks = fold(build_task, {});
  EXPECT_ANY_THROW((void)probe(make_probe(), no_chunks, input[0]));
}

// Run with GQE_EVIDENCE=1 (ctest qep_conditional_inner_join_evidence). A plain probe batch has no
// materialization or output gather site, so the LEFT join's inventory is exactly its two sites:
// 0, the typed memset of the row marks (4 bytes per probe row and two words: the error word and
// cub's selected count), and 1, `left_join_extend`, whose compute stages are marked in order
// (`mark`, `select`, `append`; the 8-byte read of the count belongs to `select`) and counted when
// the range closes. A skipped stage is an `op_dispatch_outcome` (`mark` without pairs, `append`
// for a count); an empty probe batch skips both sites (`op_outcome ... skipped_empty`). The label
// is a valid adapter label (as the verifier requires: `<key>#<adapter>`), and no record is lost.
TEST_F(QepSpatialLeftJoinTaskTest, LeftJoinExtensionIsOneInventoriedSite)
{
  namespace evidence = gqe::utility;
  if (!evidence::evidence_enabled()) { GTEST_SKIP() << "GQE_EVIDENCE is not 1"; }
  qep::conditional_inner_join_build_task build_task{2, {1}, {0}};
  auto const build       = fold(build_task, points());
  auto const empty_build = fold(build_task, {keyed_geometries({}, {})});
  auto const input       = polygons(false);
  auto const no_rows     = keyed_geometries({}, {});
  std::string const l    = "r3.join#0";
  std::string const op   = "gqe_evidence:op_";
  struct evidence_case {
    char const* name;
    gqe::qep::state_container const* build;
    gqe::qep::state_container const* probe;
    bool count;
    std::vector<std::string> expected;
  };
  std::string const inventory = op + "inventory:" + l + ":2";
  std::string const memset    = "gqe_op:" + l + ":0:memset:bytes=24";
  std::string const extend    = "gqe_op:" + l + ":1:left_join_extend";
  std::string const marked    = op + "dispatch:" + l + ":1:0:mark";
  std::string const unmarked  = op + "dispatch_outcome:" + l + ":1:0:mark:skipped_empty";
  std::string const select    = op + "dispatch:" + l + ":1:1:select";
  std::string const append    = op + "dispatch:" + l + ":1:2:append";
  std::string const counted   = op + "dispatch_outcome:" + l + ":1:2:append:count_only";
  std::string const closed    = op + "dispatches:" + l + ":1:3";
  std::vector<evidence_case> const cases{
    {"pairs", &build, &input[0], false,
     {inventory, memset, extend, marked, select, append, closed}},
    {"pairs, count", &build, &input[0], true,
     {inventory, memset, extend, marked, select, counted, closed}},
    {"empty build", &empty_build, &input[0], false,
     {inventory, memset, extend, unmarked, select, append, closed}},
    {"empty build, count", &empty_build, &input[0], true,
     {inventory, memset, extend, unmarked, select, counted, closed}},
    {"empty probe", &build, &no_rows, false,
     {inventory,
      op + "outcome:" + l + ":0:memset:skipped_empty",
      op + "outcome:" + l + ":1:left_join_extend:skipped_empty"}},
  };
  for (auto const& c : cases) {
    SCOPED_TRACE(c.name);
    auto const task  = make_probe(c.count);
    auto accumulator = task.initialize(*c.build, ctx_ref);
    recorded_events().clear();
    auto const before = evidence::evidence_counter_snapshot();
    {
      evidence::detail::set_evidence_sink(&record_event);
      evidence::evidence_task_call const call{
        l, "next", "gqe::qep::conditional_inner_join_probe_task"};
      std::ignore = task.next(*c.probe, accumulator, ctx_ref);
      evidence::detail::set_evidence_sink(nullptr);
    }
    auto const after = evidence::evidence_counter_snapshot();
    EXPECT_EQ(after.lost, before.lost);
    // The operator records in order: operator ranges, inventories, outcomes and dispatch marks.
    std::vector<std::string> got;
    for (auto const& [kind, message] : recorded_events()) {
      bool const site = kind == evidence::detail::evidence_event::range_open &&
                        message.starts_with("gqe_op:");
      bool const mark = kind == evidence::detail::evidence_event::mark &&
                        (message.starts_with(op + "inventory:") ||
                         message.starts_with(op + "outcome:") ||
                         message.starts_with(op + "dispatch:") ||
                         message.starts_with(op + "dispatch_outcome:") ||
                         message.starts_with(op + "dispatches:"));
      if (site || mark) { got.push_back(message); }
    }
    EXPECT_EQ(got, c.expected);
  }
}
