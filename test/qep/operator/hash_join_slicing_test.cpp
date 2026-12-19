/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * F41 (Prod-DS query_87): an equi-join with a residual whose candidate pairs exceed
 * cudf::size_type in one probe batch. The tasks come from QEP lowering of a physical broadcast
 * join, so the test exercises the probe and residual tasks the engine runs, with default
 * optimization parameters. Before F41 the probe wrapped all 2^31 + 2^16 candidate pairs in one
 * cudf::column and failed ("The device_uvector size exceeds the column size limit") before the
 * residual kept 15 of them.
 *
 * GPU: the base allocates about 17 GiB of match positions before it fails; the fixed probe holds
 * at most `join_probe_max_pairs` (2^28) candidates, about 6 GiB with the residual operands.
 */

#include "../../utility.hpp"
#include "join_task_test_util.hpp"

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/physical/join.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/qep/operator/filter_join_indices.hpp>
#include <gqe/qep/operator/hash_join.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/query_execution_plan.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gqe_test {
namespace {

namespace physical = gqe::physical;
namespace qep      = gqe::qep;

/** @brief Minimal table provider; lowering only needs the table to exist. */
class single_table_provider : public gqe::storage::table_provider {
 public:
  [[nodiscard]] std::shared_ptr<gqe::storage::table> get_table(std::string_view) const override
  {
    return _table;
  }

 private:
  std::shared_ptr<gqe::storage::table> _table = std::make_shared<gqe::storage::parquet_table>(
    std::vector<std::string>{"unused.parquet"});
};

std::shared_ptr<physical::read_relation> make_read()
{
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  return std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::string>{"k", "v"},
    "t",
    nullptr,
    std::vector<cudf::data_type>{int64, int64});
}

template <typename TaskType>
TaskType const* single_task(qep::query_execution_plan const& plan)
{
  TaskType const* found = nullptr;
  for (auto const* task : plan.tasks()) {
    if (auto const* typed = dynamic_cast<TaskType const*>(task); typed != nullptr) {
      EXPECT_EQ(found, nullptr) << "more than one task of the requested type";
      found = typed;
    }
  }
  return found;
}

// 2^16 build rows and 2^15 + 1 probe rows share one key: 2^31 + 2^16 candidate pairs.
constexpr int64_t build_rows = int64_t{1} << 16;
constexpr int64_t probe_rows = (int64_t{1} << 15) + 1;
// probe.v < build.v keeps 5 + 4 + 3 + 2 + 1 = 15 pairs (probe rows 0 to 4).
constexpr int64_t probe_first_value = build_rows - 6;

gqe::qep::state_container key_value_columns(int64_t rows, int64_t first_value)
{
  std::vector<int64_t> keys(static_cast<std::size_t>(rows), 0);
  std::vector<int64_t> values(static_cast<std::size_t>(rows));
  for (int64_t i = 0; i < rows; ++i) {
    values[static_cast<std::size_t>(i)] = first_value + i;
  }
  return two_int64_columns(keys, values);
}

}  // namespace

class QepHashJoinSlicingTest : public QepJoinTaskTestBase {
 protected:
  /**
   * @brief Lower `t AS l <join_type> JOIN t AS r ON l.k = r.k AND l.v < r.v` (projecting l.v, r.v)
   * and run its build, probe and residual tasks on the inputs above.
   */
  gqe::qep::state_container run_join(gqe::join_type_type join_type)
  {
    auto condition = std::make_unique<gqe::logical_and_expression>(
      std::make_shared<gqe::equal_expression>(
        std::make_shared<gqe::column_reference_expression>(0),
        std::make_shared<gqe::column_reference_expression>(2)),
      std::make_shared<gqe::less_expression>(
        std::make_shared<gqe::column_reference_expression>(1),
        std::make_shared<gqe::column_reference_expression>(3)));
    physical::broadcast_join_relation join{make_read(),
                                           make_read(),
                                           {},
                                           join_type,
                                           std::move(condition),
                                           {1, 3},
                                           physical::broadcast_policy::right,
                                           gqe::unique_keys_policy::none,
                                           /*perfect_hashing=*/false};
    single_table_provider const provider;
    auto identified = make_borrowed_identified_plan(&join);
    auto lowered    = qep::physical_qep_transformation(
      identified, &provider, gqe::make_optimization_parameters(/*only_defaults=*/true));

    auto const* build_task = single_task<qep::hash_join_build_task>(lowered.plan);
    auto const* probe_task = single_task<qep::hash_join_probe_task>(lowered.plan);
    auto const* filter     = single_task<qep::filter_join_indices_task>(lowered.plan);
    if (build_task == nullptr || probe_task == nullptr || filter == nullptr) {
      ADD_FAILURE() << "the join did not lower to a hash probe with a residual filter";
      return {};
    }
    EXPECT_EQ(lowered.plan.predecessors(filter), std::vector<qep::task const*>{probe_task});

    auto build      = fold(*build_task, {key_value_columns(build_rows, 0)});
    auto candidates = probe(*probe_task, build, key_value_columns(probe_rows, probe_first_value));
    auto filtered   = filter->next(candidates, ctx_ref);
    candidates.clear();
    if (!filtered.has_value()) {
      ADD_FAILURE() << "the residual filter returned no result";
      return {};
    }
    return gather(*filtered);
  }

  /** @brief The 15 pairs (probe.v, build.v) the residual keeps. */
  static std::pair<std::vector<int64_t>, std::vector<int64_t>> kept_pairs()
  {
    std::vector<int64_t> probe_values;
    std::vector<int64_t> build_values;
    for (int64_t row = 0; row < 5; ++row) {
      for (int64_t build_value = probe_first_value + row + 1; build_value < build_rows;
           ++build_value) {
        probe_values.push_back(probe_first_value + row);
        build_values.push_back(build_value);
      }
    }
    return {probe_values, build_values};
  }
};

TEST_F(QepHashJoinSlicingTest, InnerResidualJoinAboveSizeTypeCandidates)
{
  gqe::qep::state_container output;
  ASSERT_NO_THROW(output = run_join(gqe::join_type_type::inner));
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  auto const sorted         = cudf::sort(*table);
  auto const [probe, build] = kept_pairs();
  int64_column_wrapper expected_probe(probe.begin(), probe.end());
  int64_column_wrapper expected_build(build.begin(), build.end());
  CUDF_TEST_EXPECT_TABLES_EQUAL(sorted->view(), cudf::table_view({expected_probe, expected_build}));
}

TEST_F(QepHashJoinSlicingTest, LeftResidualJoinAboveSizeTypeCandidates)
{
  gqe::qep::state_container output;
  ASSERT_NO_THROW(output = run_join(gqe::join_type_type::left));
  auto const table = gqe::qep::to_table_view(output);
  ASSERT_TRUE(table.has_value());
  // Probe rows 5 and later keep no candidate and appear once with a NULL build value.
  auto [probe, build] = kept_pairs();
  std::vector<bool> valid(build.size(), true);
  for (int64_t row = 5; row < probe_rows; ++row) {
    probe.push_back(probe_first_value + row);
    build.push_back(0);
    valid.push_back(false);
  }
  int64_column_wrapper expected_probe(probe.begin(), probe.end());
  int64_column_wrapper expected_build(build.begin(), build.end(), valid.begin());
  auto const expected = cudf::table_view({expected_probe, expected_build});
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::sort(*table)->view(), cudf::sort(expected)->view());
}

}  // namespace gqe_test
