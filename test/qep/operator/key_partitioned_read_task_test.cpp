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

// UC08 E1 (experiment/design/UC08-OOM.md, E1 r4): the key-partitioned reader of a fold result.

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/operator/hash_aggregate.hpp>
#include <gqe/qep/operator/key_partitioned_read.hpp>
#include <gqe/qep/operator/project.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/concatenate.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include <bit>
#include <cstdint>
#include <limits>
#include <string>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace qep = gqe::qep;

using bool_column_wrapper  = cudf::test::fixed_width_column_wrapper<bool>;
using int32_column_wrapper = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64_column_wrapper = cudf::test::fixed_width_column_wrapper<int64_t>;

constexpr auto splits = qep::key_partitioned_read_task::split_count;

/** @brief Set an environment variable for one scope. */
class scoped_environment {
 public:
  scoped_environment(char const* name, char const* value) : _name(name)
  {
    setenv(name, value, /*overwrite=*/1);
  }
  ~scoped_environment() { unsetenv(_name); }
  scoped_environment(scoped_environment const&)            = delete;
  scoped_environment& operator=(scoped_environment const&) = delete;

 private:
  char const* _name;
};

/** @brief W_in 16, W_proj 88, A 80: the fixture plan's 10-column pivot of one INT64 key. */
[[nodiscard]] qep::key_partition_spec pivot_spec()
{
  return qep::key_partition_spec{{0}, 16, 88, 80};
}

/** @brief [k, v]: `rows` rows, k = r % keys (NULL for every `null_every`-th row), v = r. */
[[nodiscard]] qep::state_container key_value_table(int64_t rows,
                                                   int64_t keys,
                                                   int64_t null_every = 0)
{
  std::vector<int64_t> k(static_cast<std::size_t>(rows));
  std::vector<int64_t> v(static_cast<std::size_t>(rows));
  std::vector<bool> valid(static_cast<std::size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) {
    k[static_cast<std::size_t>(r)]     = r % keys;
    v[static_cast<std::size_t>(r)]     = r;
    valid[static_cast<std::size_t>(r)] = null_every == 0 || r % null_every != 0;
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column_wrapper(k.begin(), k.end(), valid.begin()).release());
  columns.push_back(int64_column_wrapper(v.begin(), v.end()).release());
  return qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

[[nodiscard]] std::unique_ptr<cudf::table> sorted(cudf::table_view table)
{
  return cudf::sort(table);
}

class KeyPartitionedReadTaskTest : public gqe::test::BaseFixture {
 protected:
  KeyPartitionedReadTaskTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()} {}

  /** @brief Run all 16 splits of `reader` on `input`; one emitted chunk per split. */
  std::vector<qep::state_container> run_splits(qep::key_partitioned_read_task const& reader,
                                               qep::state_container const& input)
  {
    std::vector<qep::state_container> chunks;
    for (cudf::size_type i = 0; i < splits; ++i) {
      auto split    = reader.split(i, splits);
      auto iterator = split->initialize(input, ctx_ref);
      auto chunk    = split->next(iterator, ctx_ref);
      EXPECT_TRUE(chunk.has_value()) << "split " << i;
      EXPECT_FALSE(split->next(iterator, ctx_ref).has_value()) << "split " << i;
      if (chunk.has_value()) { chunks.push_back(std::move(*chunk)); }
    }
    return chunks;
  }

  gqe::context_reference ctx_ref;
};

}  // namespace

/** R4 boundary: E * m == B stays unpartitioned, one byte less of budget partitions. */
TEST(KeyPartitionDecisionTest, BudgetBoundaryDecidesThePartitionCount)
{
  auto const spec = pivot_spec();
  // E = R * (88 + 80 + 12) + 5 * R * m = 1000 * 180 + 5 * 1000 * 2 = 190000; E * m = 380000.
  auto const at = qep::decide_key_partitions(1000, 380000, 2, spec, splits);
  EXPECT_EQ(at.estimate_bytes, 190000u);
  EXPECT_EQ(at.partitions, 1);
  EXPECT_FALSE(at.bound_exceeded);

  auto const below = qep::decide_key_partitions(1000, 379999, 2, spec, splits);
  EXPECT_EQ(below.partitions, 2);  // ceil(380000 / 379999) = 2.

  auto const twelve = qep::decide_key_partitions(1000, 380000 / 12, 2, spec, splits);
  EXPECT_EQ(twelve.partitions, 13);  // ceil(380000 / 31666) = 13.
  EXPECT_FALSE(twelve.bound_exceeded);

  // R3: more than 16 chunks needed: P = 16 and the bound is marked.
  auto const capped = qep::decide_key_partitions(1000, 1, 2, spec, splits);
  EXPECT_EQ(capped.partitions, splits);
  EXPECT_TRUE(capped.bound_exceeded);

  // Fewer rows than partitions: one row per partition at most; one row is never partitioned.
  EXPECT_EQ(qep::decide_key_partitions(5, 1, 2, spec, splits).partitions, 5);
  EXPECT_EQ(qep::decide_key_partitions(1, 1, 2, spec, splits).partitions, 1);
  EXPECT_EQ(qep::decide_key_partitions(0, 1, 2, spec, splits).partitions, 1);
}

/** R1: one decision per plan; a split that sees another R, shape or m throws. */
TEST(KeyPartitionDecisionTest, OneDecisionPerPlanAndMismatchThrows)
{
  qep::key_partition_decision decision;
  int budget_calls  = 0;
  auto const budget = [&] {
    ++budget_calls;
    return std::uint64_t{1};
  };
  auto const first = decision.decide(1000, true, budget, 2, pivot_spec(), splits);
  auto const again = decision.decide(1000, true, budget, 2, pivot_spec(), splits);
  EXPECT_EQ(budget_calls, 1);
  EXPECT_EQ(first.partitions, again.partitions);
  EXPECT_EQ(first.partitions, splits);
  EXPECT_THROW((void)decision.decide(999, true, budget, 2, pivot_spec(), splits), std::logic_error);
  EXPECT_THROW((void)decision.decide(1000, false, budget, 2, pivot_spec(), splits),
               std::logic_error);
  EXPECT_THROW((void)decision.decide(1000, true, budget, 3, pivot_spec(), splits),
               std::logic_error);
  EXPECT_EQ(budget_calls, 1);

  // A non-partitionable input is never partitioned.
  qep::key_partition_decision masked;
  EXPECT_EQ(masked.decide(1000, false, budget, 2, pivot_spec(), splits).partitions, 1);
}

/** R2: the reader asks for 16 splits, whatever the query's partition count. */
TEST(KeyPartitionDecisionTest, ReaderHasAFixedSplitCount)
{
  qep::key_partitioned_read_task reader{pivot_spec()};
  ASSERT_TRUE(reader.fixed_split_count().has_value());
  EXPECT_EQ(*reader.fixed_split_count(), 16);
  EXPECT_EQ(reader.max_splits(), 16);
  EXPECT_EQ(reader.required_split_count_from_fold_input(), std::nullopt);
  EXPECT_THROW(qep::key_partitioned_read_task(qep::key_partition_spec{{}, 16, 88, 80}),
               std::invalid_argument);
  EXPECT_THROW((void)reader.split(16, 16), std::invalid_argument);
}

/** Unpartitioned: split 0 passes the input through, the others emit zero rows of its schema. */
TEST_F(KeyPartitionedReadTaskTest, WithinTheBudgetSplitZeroReadsEverything)
{
  scoped_environment budget{"GQE_TEST_KEY_PARTITION_BUDGET_BYTES", "1000000000000"};
  auto const input = key_value_table(300, 100);
  qep::key_partitioned_read_task reader{pivot_spec()};
  auto const chunks = run_splits(reader, input);
  ASSERT_EQ(chunks.size(), static_cast<std::size_t>(splits));
  CUDF_TEST_EXPECT_TABLES_EQUAL(*qep::to_table_view(chunks.front()), *qep::to_table_view(input));
  for (std::size_t i = 1; i < chunks.size(); ++i) {
    auto const table = qep::to_table_view(chunks[i]);
    ASSERT_TRUE(table.has_value());
    EXPECT_EQ(table->num_rows(), 0);
    EXPECT_EQ(table->num_columns(), 2);
    EXPECT_EQ(table->column(0).type(), cudf::data_type{cudf::type_id::INT64});
  }
}

/**
 * Partitioned: the 16 chunks are an exact, key-disjoint partition of the input. NULL keys all
 * land in one chunk, as the groupby groups them together.
 */
TEST_F(KeyPartitionedReadTaskTest, PartitionsAreExhaustiveAndKeyDisjoint)
{
  scoped_environment budget{"GQE_TEST_KEY_PARTITION_BUDGET_BYTES", "1"};
  auto const input = key_value_table(5000, 997, /*null_every=*/7);
  qep::key_partitioned_read_task reader{pivot_spec()};
  auto const chunks = run_splits(reader, input);
  ASSERT_EQ(chunks.size(), static_cast<std::size_t>(splits));

  std::vector<cudf::table_view> views;
  std::size_t non_empty  = 0;
  std::size_t with_nulls = 0;
  std::vector<std::unique_ptr<cudf::table>> distinct_keys;
  for (auto const& chunk : chunks) {
    auto const table = qep::to_table_view(chunk);
    ASSERT_TRUE(table.has_value());
    views.push_back(*table);
    non_empty += table->num_rows() > 0 ? 1 : 0;
    with_nulls += table->column(0).null_count() > 0 ? 1 : 0;
    distinct_keys.push_back(cudf::distinct(cudf::table_view{{table->column(0)}},
                                           {0},
                                           cudf::duplicate_keep_option::KEEP_ANY,
                                           cudf::null_equality::EQUAL));
  }
  EXPECT_EQ(non_empty, static_cast<std::size_t>(splits));
  EXPECT_EQ(with_nulls, 1u);

  // Exhaustive: the union is the input.
  auto const all = cudf::concatenate(views);
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted(all->view())->view(),
                                sorted(*qep::to_table_view(input))->view());
  // Disjoint: the per-chunk distinct keys never repeat across chunks.
  std::vector<cudf::table_view> key_views;
  std::size_t key_count = 0;
  for (auto const& keys : distinct_keys) {
    key_views.push_back(keys->view());
    key_count += static_cast<std::size_t>(keys->num_rows());
  }
  auto const keys = cudf::concatenate(key_views);
  auto const unique =
    cudf::distinct(keys->view(), {0}, cudf::duplicate_keep_option::KEEP_ANY,
                   cudf::null_equality::EQUAL);
  EXPECT_EQ(static_cast<std::size_t>(unique->num_rows()), key_count);
  EXPECT_EQ(key_count, 998u);  // 997 keys and NULL.
}

/** A masked fold result is never partitioned: split 0 passes it through unchanged. */
TEST_F(KeyPartitionedReadTaskTest, MaskedInputStaysUnpartitioned)
{
  scoped_environment budget{"GQE_TEST_KEY_PARTITION_BUDGET_BYTES", "1"};
  auto const data = key_value_table(4, 2);
  qep::state_container_builder builder;
  builder.add_state(
    qep::state_kind::valid_mask{bool_column_wrapper{true, false, true, true}.release()},
    gqe::query_stream::default_stream());
  for (auto const& state : data) {
    builder.add_state(state);
  }
  auto const input = builder.build();
  qep::key_partitioned_read_task reader{pivot_spec()};
  auto const chunks = run_splits(reader, input);
  ASSERT_EQ(chunks.size(), static_cast<std::size_t>(splits));
  auto const first = qep::masked_table_view::try_from(chunks.front());
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->row_count, 4);
  for (std::size_t i = 1; i < chunks.size(); ++i) {
    auto const masked = qep::masked_table_view::try_from(chunks[i]);
    ASSERT_TRUE(masked.has_value());
    EXPECT_EQ(masked->row_count, 0);
  }
}

/** The unsplit reader's clone decides afresh: another plan may see another R. */
TEST_F(KeyPartitionedReadTaskTest, ClonesDecideAfresh)
{
  scoped_environment budget{"GQE_TEST_KEY_PARTITION_BUDGET_BYTES", "1"};
  qep::key_partitioned_read_task reader{pivot_spec()};
  auto const small = key_value_table(100, 10);
  auto const large = key_value_table(200, 10);
  (void)run_splits(reader, small);
  auto const clone = reader.clone();
  auto const* cloned = dynamic_cast<qep::key_partitioned_read_task const*>(clone.get());
  ASSERT_NE(cloned, nullptr);
  EXPECT_NO_THROW((void)run_splits(*cloned, large));
  // The original's splits share the first decision: another R throws.
  auto split = reader.split(3, splits);
  EXPECT_THROW((void)split->initialize(large, ctx_ref), std::logic_error);
}

/**
 * R6: an empty split chunk passes through a project and a hash partial aggregate, and the
 * key-disjoint final aggregate drops it; the result equals the unpartitioned aggregate.
 */
TEST_F(KeyPartitionedReadTaskTest, EmptySplitChunksFlowThroughProjectAndPartial)
{
  scoped_environment budget{"GQE_TEST_KEY_PARTITION_BUDGET_BYTES", "1"};
  scoped_environment check{"GQE_TEST_CHECK_KEY_DISJOINT", "1"};
  // 3 rows, 3 keys: P = 3, so at least 13 splits emit zero rows.
  auto const input = key_value_table(3, 3);
  qep::key_partitioned_read_task reader{pivot_spec()};
  auto const chunks = run_splits(reader, input);
  ASSERT_EQ(chunks.size(), static_cast<std::size_t>(splits));

  std::vector<std::unique_ptr<gqe::expression>> expressions;
  expressions.push_back(std::make_unique<gqe::column_reference_expression>(0));
  expressions.push_back(std::make_unique<gqe::multiply_expression>(
    std::make_shared<gqe::column_reference_expression>(1),
    std::make_shared<gqe::literal_expression<int64_t>>(2)));
  qep::project_task project{std::move(expressions)};
  ASSERT_EQ(project.passthrough_input_column(0), std::optional<cudf::size_type>{0});
  ASSERT_EQ(project.passthrough_input_column(1), std::nullopt);
  ASSERT_EQ(project.passthrough_input_column(2), std::nullopt);

  qep::hash_partial_aggregate_task partial{
    {0}, {{cudf::aggregation::MAX, 1}, {cudf::aggregation::COUNT_ALL, 1}}};
  qep::hash_aggregate_task final_task{
    {0},
    {{cudf::aggregation::MAX, 1}, {cudf::aggregation::SUM, 2}},
    {cudf::data_type{cudf::type_id::INT64},
     cudf::data_type{cudf::type_id::INT64},
     cudf::data_type{cudf::type_id::INT64}}};
  final_task.set_key_disjoint_partials(true);

  auto accumulator = final_task.initialize(ctx_ref);
  std::size_t empty_partials = 0;
  for (auto const& chunk : chunks) {
    auto projected = project.next(chunk, ctx_ref);
    ASSERT_TRUE(projected.has_value());
    auto partial_chunk = partial.next(*projected, ctx_ref);
    ASSERT_TRUE(partial_chunk.has_value());
    auto const partial_table = qep::to_table_view(*partial_chunk);
    ASSERT_TRUE(partial_table.has_value());
    ASSERT_EQ(partial_table->num_columns(), 3);
    empty_partials += partial_table->num_rows() == 0 ? 1 : 0;
    final_task.next(*partial_chunk, accumulator, ctx_ref);
  }
  EXPECT_GE(empty_partials, 13u);
  auto const result = final_task.finalize(std::move(accumulator), ctx_ref);
  auto const table  = qep::to_table_view(result);
  ASSERT_TRUE(table.has_value());
  auto const expected = [] {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column_wrapper{0, 1, 2}.release());
    columns.push_back(int64_column_wrapper{0, 2, 4}.release());
    columns.push_back(int64_column_wrapper{1, 1, 1}.release());
    return cudf::table{std::move(columns)};
  }();
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted(*table)->view(), expected.view());
}

/**
 * FLOAT64 and nullable STRING keys partition like the groupby groups them: -0.0 and +0.0, and
 * NaNs of different payloads and signs, are one group each, so each must land in one split. The
 * chunks are exhaustive and key-disjoint under the groupby's equality, and the flagged concat
 * finalize of their partials equals the regroup of the unpartitioned input.
 */
TEST_F(KeyPartitionedReadTaskTest, FloatAndNullableStringKeysPartitionLikeTheGroupby)
{
  scoped_environment budget{"GQE_TEST_KEY_PARTITION_BUDGET_BYTES", "1"};
  scoped_environment check{"GQE_TEST_CHECK_KEY_DISJOINT", "1"};
  auto const quiet_nan    = std::numeric_limits<double>::quiet_NaN();
  auto const payload_nan  = std::bit_cast<double>(std::uint64_t{0x7FF8000000000123ULL});
  auto const negative_nan = std::bit_cast<double>(std::uint64_t{0xFFF8000000000000ULL});
  std::vector<double> const floats{-0.0, 0.0, quiet_nan, payload_nan, negative_nan, 1.5, -2.25};

  constexpr int rows = 4000;
  std::vector<double> f(rows);
  std::vector<std::string> s(rows);
  std::vector<bool> s_valid(rows);
  std::vector<int64_t> v(rows);
  for (int r = 0; r < rows; ++r) {
    auto const index = static_cast<std::size_t>(r);
    // Mix the special values with 31 ordinary ones, cycling independently of the strings.
    f[index]       = r % 3 == 0 ? floats[static_cast<std::size_t>(r / 3) % floats.size()]
                                : static_cast<double>(r % 31) * 0.5;
    s[index]       = "key" + std::to_string(r % 11);
    s_valid[index] = r % 13 != 0;
    v[index]       = r;
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(cudf::test::fixed_width_column_wrapper<double>(f.begin(), f.end()).release());
  columns.push_back(
    cudf::test::strings_column_wrapper(s.begin(), s.end(), s_valid.begin()).release());
  columns.push_back(int64_column_wrapper(v.begin(), v.end()).release());
  auto const input =
    qep::state_container_builder()
      .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
      .build();
  auto const input_table = *qep::to_table_view(input);

  qep::key_partitioned_read_task reader{qep::key_partition_spec{{0, 1}, 32, 256, 256}};
  auto const chunks = run_splits(reader, input);
  ASSERT_EQ(chunks.size(), static_cast<std::size_t>(splits));

  // Exhaustive: the union is the input (v is unique, so sorting identifies every row).
  std::vector<cudf::table_view> views;
  for (auto const& chunk : chunks) {
    auto const table = qep::to_table_view(chunk);
    ASSERT_TRUE(table.has_value());
    views.push_back(*table);
  }
  auto const all = cudf::concatenate(views);
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted(all->view())->view(), sorted(input_table)->view());

  // Disjoint under the groupby's equality (NULLs equal, NaNs equal, -0.0 == +0.0).
  auto const distinct_keys = [](cudf::table_view table) {
    return cudf::distinct(table.select({0, 1}),
                          {0, 1},
                          cudf::duplicate_keep_option::KEEP_ANY,
                          cudf::null_equality::EQUAL,
                          cudf::nan_equality::ALL_EQUAL);
  };
  std::vector<std::unique_ptr<cudf::table>> per_chunk;
  std::vector<cudf::table_view> per_chunk_views;
  std::size_t key_count = 0;
  for (auto const& view : views) {
    per_chunk.push_back(distinct_keys(view));
    per_chunk_views.push_back(per_chunk.back()->view());
    key_count += static_cast<std::size_t>(per_chunk.back()->num_rows());
  }
  auto const union_keys = cudf::concatenate(per_chunk_views);
  EXPECT_EQ(static_cast<std::size_t>(distinct_keys(union_keys->view())->num_rows()), key_count);
  EXPECT_EQ(static_cast<std::size_t>(distinct_keys(input_table)->num_rows()), key_count);

  // The flagged concat finalize of the per-split partials equals the regroup of the input.
  qep::hash_partial_aggregate_task partial{
    {0, 1}, {{cudf::aggregation::SUM, 2}, {cudf::aggregation::COUNT_ALL, 2}}};
  std::vector<cudf::data_type> const final_types{cudf::data_type{cudf::type_id::FLOAT64},
                                                 cudf::data_type{cudf::type_id::STRING},
                                                 cudf::data_type{cudf::type_id::INT64},
                                                 cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::pair<cudf::aggregation::Kind, cudf::size_type>> const final_values{
    {cudf::aggregation::SUM, 2}, {cudf::aggregation::SUM, 3}};
  qep::hash_aggregate_task disjoint{{0, 1}, final_values, final_types};
  disjoint.set_key_disjoint_partials(true);
  qep::hash_aggregate_task regroup{{0, 1}, final_values, final_types};

  auto disjoint_accumulator = disjoint.initialize(ctx_ref);
  for (auto const& chunk : chunks) {
    auto partial_chunk = partial.next(chunk, ctx_ref);
    ASSERT_TRUE(partial_chunk.has_value());
    disjoint.next(*partial_chunk, disjoint_accumulator, ctx_ref);
  }
  auto const concatenated = disjoint.finalize(std::move(disjoint_accumulator), ctx_ref);

  auto regroup_accumulator = regroup.initialize(ctx_ref);
  auto whole_partial       = partial.next(input, ctx_ref);
  ASSERT_TRUE(whole_partial.has_value());
  regroup.next(*whole_partial, regroup_accumulator, ctx_ref);
  auto const regrouped = regroup.finalize(std::move(regroup_accumulator), ctx_ref);

  auto const concatenated_table = *qep::to_table_view(concatenated);
  auto const regrouped_table    = *qep::to_table_view(regrouped);
  EXPECT_EQ(static_cast<std::size_t>(regrouped_table.num_rows()), key_count);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(sorted(concatenated_table)->view(),
                                     sorted(regrouped_table)->view());
}
