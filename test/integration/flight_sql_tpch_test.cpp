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

#include "flight_sql_test_harness.hpp"
#include "flight_sql_test_utils.hpp"
#include "tpch_query_sets.hpp"

#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe_test {

namespace {

/** @brief Remove leading and trailing ASCII whitespace from a borrowed string. */
[[nodiscard]] std::string_view trim_ascii_whitespace(std::string_view value)
{
  constexpr std::string_view whitespace = " \t\r\n\v\f";
  auto const first                      = value.find_first_not_of(whitespace);
  if (first == std::string_view::npos) { return {}; }
  auto const last = value.find_last_not_of(whitespace);
  return value.substr(first, last - first + 1);
}

/** @brief Extract the value row printed by `gqe-cli SHOW execution_backend`. */
[[nodiscard]] std::optional<std::string> parse_execution_backend(std::string_view output)
{
  for (std::size_t line_start = 0; line_start < output.size();) {
    auto const line_end = output.find('\n', line_start);
    auto const line     = output.substr(line_start, line_end - line_start);
    auto const first    = line.find('|');
    auto const second   = first == std::string_view::npos ? first : line.find('|', first + 1);
    auto const third    = second == std::string_view::npos ? second : line.find('|', second + 1);
    if (third != std::string_view::npos) {
      auto const name = trim_ascii_whitespace(line.substr(first + 1, second - first - 1));
      if (name == "execution_backend") {
        auto const value = trim_ascii_whitespace(line.substr(second + 1, third - second - 1));
        if (!value.empty()) { return std::string(value); }
      }
    }
    if (line_end == std::string_view::npos) { break; }
    line_start = line_end + 1;
  }
  return std::nullopt;
}

/** @brief Set the execution backend through the `gqe-cli` Flight SQL interface. */
[[nodiscard]] std::pair<int, std::string> set_execution_backend(std::string_view backend)
{
  return run_sql(
    g_config.client_bin, g_server.port(), std::format("SET execution_backend TO '{}'", backend));
}

}  // namespace

/** @brief Base fixture that starts the configured Flight SQL server for TPC-H tests. */
class FlightSqlTpchTest : public ::testing::Test {
 protected:
  void SetUp() override final
  {
    if (!g_config.data_path || !g_config.queries_dir || !g_config.ref_results) {
      GTEST_SKIP() << "TPCH_DATA_PATH, TPCH_QUERIES, and TPCH_REF_RESULTS must be set";
    }
    auto const& server_config = server_configuration();
    if (server_config.num_gpus > g_config.host_gpu_count) {
      GTEST_SKIP() << "Test requires " << server_config.num_gpus << " GPUs but host has "
                   << g_config.host_gpu_count;
    }
    ASSERT_TRUE(g_server.start(server_config,
                               g_config.node_manager_bin,
                               g_config.task_manager_bin,
                               g_config.load_script,
                               g_config.data_path))
      << "Failed to start server config " << server_config.name << ": " << g_server.load_error();
    ASSERT_TRUE(g_server.ready()) << "Server is not ready";
    server_started();
  }

  /** @brief Return the server configuration required by this fixture. */
  [[nodiscard]] virtual ServerConfiguration const& server_configuration() const = 0;

  /** @brief Perform fixture-specific setup after the server is ready. */
  virtual void server_started() {}
};

/** @brief TPC-H query test parameterized by server configuration and query number. */
class TpchQueryTest : public FlightSqlTpchTest,
                      public ::testing::WithParamInterface<std::tuple<ServerConfiguration, int>> {
 protected:
  [[nodiscard]] ServerConfiguration const& server_configuration() const override
  {
    return std::get<0>(GetParam());
  }
};

TEST_P(TpchQueryTest, ExecuteQuery)
{
  auto const query_num     = std::get<1>(GetParam());
  auto [exit_code, output] = run_tpch_query(g_config.run_script,
                                            InputFormat::Sql,
                                            g_server.port(),
                                            g_config.queries_dir,
                                            query_num,
                                            g_config.ref_results);
  ASSERT_EQ(exit_code, 0) << "TPC-H Q" << query_num << " failed. Output:\n" << output;
}

/** @brief Exercises QEP backend selection and restores the server's prior backend after the test.
 */
class QepFlightSqlTpchTest : public FlightSqlTpchTest {
 protected:
  [[nodiscard]] ServerConfiguration const& server_configuration() const override
  {
    return kLocalContiguousTableSingleGPU;
  }

  void server_started() override
  {
    auto [exit_code, output] =
      run_sql(g_config.client_bin, g_server.port(), "SHOW execution_backend");
    ASSERT_EQ(exit_code, 0) << "SHOW execution_backend failed. Output:\n" << output;
    initial_backend_ = parse_execution_backend(output);
    ASSERT_TRUE(initial_backend_.has_value())
      << "SHOW execution_backend returned an unknown value. Output:\n"
      << output;
  }

  void TearDown() override
  {
    if (!initial_backend_.has_value() || !g_server.ready()) { return; }

    auto [restore_exit_code, restore_output] = set_execution_backend(*initial_backend_);
    EXPECT_EQ(restore_exit_code, 0) << "Failed to restore execution_backend. Output:\n"
                                    << restore_output;
    if (restore_exit_code != 0) { return; }

    auto [show_exit_code, show_output] =
      run_sql(g_config.client_bin, g_server.port(), "SHOW execution_backend");
    EXPECT_EQ(show_exit_code, 0) << "SHOW execution_backend after restoration failed. Output:\n"
                                 << show_output;
    if (show_exit_code == 0) {
      EXPECT_EQ(parse_execution_backend(show_output), initial_backend_)
        << "execution_backend was not restored. Output:\n"
        << show_output;
    }
  }

 private:
  std::optional<std::string> initial_backend_;
};

/** @brief One SQL query and the exact gqe-cli output it must print (banner and table). */
struct exact_case {
  std::string_view sql;
  std::string_view expected;
};

/**
 * @brief Sets `backend` and checks with `SHOW execution_backend` that the server reports it. Call
 * through ASSERT_NO_FATAL_FAILURE: a failed assertion only returns from this function.
 */
void select_execution_backend(gqe::execution_backend_type backend)
{
  auto const name                  = gqe::to_string(backend);
  auto [set_exit_code, set_output] = set_execution_backend(name);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;
  auto [show_exit_code, show_output] =
    run_sql(g_config.client_bin, g_server.port(), "SHOW execution_backend");
  ASSERT_EQ(show_exit_code, 0) << "SHOW execution_backend failed. Output:\n" << show_output;
  ASSERT_EQ(parse_execution_backend(show_output), name)
    << "execution_backend was not set to " << name << ". Output:\n"
    << show_output;
}

/**
 * @brief Runs each case with `backend` (QEP unless given) and compares gqe-cli's complete result
 * table. The selected backend is checked with `SHOW execution_backend` before the first case.
 *
 * The expected tables come from DuckDB 1.5.6 over the fixture `test/resource/gqex_tpch_sf0.01`
 * (generated by its `generate.py`), printed as arrow's pretty format. Every ORDER BY is total.
 */
template <std::size_t N>
void expect_exact_results(
  std::array<exact_case, N> const& cases,
  gqe::execution_backend_type backend = gqe::execution_backend_type::qep_task_graph)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(backend));
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    // Non-fatal, so one run reports every failing case.
    EXPECT_EQ(exit_code, 0) << "Query failed: " << query.sql << "\nOutput:\n" << output;
    if (exit_code != 0) { continue; }
    EXPECT_NE(output.find(query.expected), std::string::npos)
      << "Expected:\n"
      << query.expected << "for: " << query.sql << "\nOutput:\n"
      << output;
  }
}

/**
 * @brief The cells of the printed table that starts at `text` (from "Results (" on): one vector
 * per line between the borders, each cell trimmed; the first line is the header.
 */
std::vector<std::vector<std::string>> printed_cells(std::string_view text, std::size_t lines)
{
  std::vector<std::vector<std::string>> rows;
  std::size_t at = 0;
  for (std::size_t line = 0; line < lines && at < text.size(); ++line) {
    auto const end   = std::min(text.find('\n', at), text.size());
    auto const whole = text.substr(at, end - at);
    at               = end + 1;
    if (whole.empty() || whole.front() != '|') { continue; }
    std::vector<std::string> cells;
    std::size_t from = 1;
    while (from < whole.size()) {
      auto const bar = whole.find('|', from);
      if (bar == std::string_view::npos) { break; }
      auto cell        = whole.substr(from, bar - from);
      auto const first = cell.find_first_not_of(' ');
      auto const last  = cell.find_last_not_of(' ');
      cells.emplace_back(first == std::string_view::npos ? std::string_view{}
                                                         : cell.substr(first, last - first + 1));
      from = bar + 1;
    }
    rows.push_back(std::move(cells));
  }
  return rows;
}

/**
 * @brief As `expect_exact_results`, but a DOUBLE cell (with a decimal point) matches within the
 * comparator's tolerance (relative 1e-6 or absolute 1e-9): DuckDB averages DECIMAL columns
 * exactly, GQE their loaded DOUBLEs (rule L1).
 */
template <std::size_t N>
void expect_close_results(std::array<exact_case, N> const& cases)
{
  auto const close = [](std::string const& got, std::string const& want) {
    if (got == want) { return true; }
    if (got.find('.') == std::string::npos || want.find('.') == std::string::npos) {
      return false;
    }
    char* got_end  = nullptr;
    char* want_end = nullptr;
    double const g = std::strtod(got.c_str(), &got_end);
    double const w = std::strtod(want.c_str(), &want_end);
    if (*got_end != '\0' || *want_end != '\0') { return false; }
    return std::abs(g - w) <= 1e-9 || std::abs(g - w) <= 1e-6 * std::abs(w);
  };
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_EQ(exit_code, 0) << "Query failed: " << query.sql << "\nOutput:\n" << output;
    if (exit_code != 0) { continue; }
    auto const expected_view = std::string_view(query.expected);
    auto const lines =
      static_cast<std::size_t>(std::count(expected_view.begin(), expected_view.end(), '\n')) + 1;
    auto const start = output.find("Results (");
    ASSERT_NE(start, std::string::npos) << query.sql << "\nOutput:\n" << output;
    auto const title_end = expected_view.find('\n');
    EXPECT_EQ(std::string_view(output).substr(start, title_end), expected_view.substr(0, title_end))
      << query.sql << "\nOutput:\n" << output;
    auto const got  = printed_cells(std::string_view(output).substr(start), lines);
    auto const want = printed_cells(expected_view, lines);
    bool same       = got.size() == want.size();
    for (std::size_t r = 0; same && r < got.size(); ++r) {
      same = got[r].size() == want[r].size();
      for (std::size_t c = 0; same && c < got[r].size(); ++c) {
        same = close(got[r][c], want[r][c]);
      }
    }
    EXPECT_TRUE(same) << "Expected:\n"
                      << query.expected << "for: " << query.sql << "\nOutput:\n"
                      << output;
  }
}

TEST_F(QepFlightSqlTpchTest, SetsExecutionBackendWithGqeCli)
{
  auto const query_path     = std::filesystem::path(g_config.queries_dir) / "q06.sql";
  auto const reference_path = std::filesystem::path(g_config.ref_results) / "q6.parquet";
  ASSERT_TRUE(std::filesystem::is_regular_file(query_path))
    << "TPC-H Q6 input is missing: " << query_path;
  ASSERT_TRUE(std::filesystem::is_regular_file(reference_path))
    << "TPC-H Q6 reference result is missing: " << reference_path;

  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  auto [show_exit_code, show_output] =
    run_sql(g_config.client_bin, g_server.port(), "SHOW execution_backend");
  ASSERT_EQ(show_exit_code, 0) << "SHOW execution_backend failed. Output:\n" << show_output;
  ASSERT_EQ(parse_execution_backend(show_output), qep_backend)
    << "execution_backend was not set to qep_task_graph. Output:\n"
    << show_output;

  auto [exit_code, output] = run_tpch_query(g_config.run_script,
                                            InputFormat::Sql,
                                            g_server.port(),
                                            g_config.queries_dir,
                                            6,
                                            g_config.ref_results);
  ASSERT_EQ(exit_code, 0) << "TPC-H Q6 with qep_task_graph failed. Output:\n" << output;
}

/**
 * @brief End-to-end SQL fetch (`LIMIT`/`OFFSET`) through the QEP backend.
 *
 * A `LIMIT` without `ORDER BY` returns arbitrary rows (an ordered limit is instead rewritten to
 * top-K), so the assertions check row counts only. The TPC-H region table has exactly 5 rows at
 * every scale factor, and lineitem has far more than three, so the lineitem query exercises the
 * fetch early exit over a larger scan. The expected patterns include the parentheses of the
 * gqe-cli `Results (N rows):` banner so they cannot match inside a larger count.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSqlFetchQueries)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  // Verify the backend actually changed, so the fetch assertions below cannot silently pass on a
  // different backend.
  auto [show_exit_code, show_output] =
    run_sql(g_config.client_bin, g_server.port(), "SHOW execution_backend");
  ASSERT_EQ(show_exit_code, 0) << "SHOW execution_backend failed. Output:\n" << show_output;
  ASSERT_EQ(parse_execution_backend(show_output), qep_backend)
    << "execution_backend was not set to qep_task_graph. Output:\n"
    << show_output;

  struct fetch_case {
    std::string_view sql;
    std::string_view expected;
  };
  constexpr std::array<fetch_case, 3> cases{{
    // Early-exits the scan once three rows are emitted.
    {"SELECT l_orderkey FROM lineitem LIMIT 3", "(3 rows)"},
    // The window [3, 6) clamps to the two remaining rows.
    {"SELECT r_regionkey FROM region LIMIT 3 OFFSET 3", "(2 rows)"},
    // A count larger than the table returns every row.
    {"SELECT r_regionkey FROM region LIMIT 10", "(5 rows)"},
  }};
  for (auto const& fetch : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), fetch.sql);
    ASSERT_EQ(exit_code, 0) << "Query failed: " << fetch.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(fetch.expected), std::string::npos)
      << "Expected " << fetch.expected << " for: " << fetch.sql << "\nOutput:\n"
      << output;
  }
}

/**
 * @brief End-to-end `ANY_VALUE` (planned by gqe-cli) through the QEP backend.
 *
 * `ANY_VALUE` may return any qualifying non-NULL value of its group, so each query joins the
 * result back to the group's qualifying rows and counts the groups whose value is a member. The
 * `CASE` inputs add NULLs that must not be returned while a group has a non-NULL value; a group
 * without one, and an empty input without grouping keys, return NULL. Strings, decimals and dates
 * are covered.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesAnyValueAggregates)
{
  constexpr std::array<exact_case, 8> cases{{
    // any_strings
    {"SELECT count(DISTINCT a.k) AS member_groups FROM (SELECT n_regionkey AS k, "
     "any_value(n_name) AS v FROM nation GROUP BY n_regionkey) a JOIN nation n ON "
     "n.n_regionkey = a.k AND n.n_name = a.v",
     "Results (1 rows):\n"
     "+---------------+\n"
     "| member_groups |\n"
     "+---------------+\n"
     "| 5             |\n"
     "+---------------+\n"},
    // any_filtered
    {"SELECT count(DISTINCT a.k) AS member_groups FROM (SELECT n_regionkey AS k, "
     "any_value(CASE WHEN n_nationkey IN (0, 5, 10, 15, 20) THEN NULL ELSE n_name END) AS v "
     "FROM nation GROUP BY n_regionkey) a JOIN nation n ON n.n_regionkey = a.k AND n.n_name = "
     "a.v AND n.n_nationkey NOT IN (0, 5, 10, 15, 20)",
     "Results (1 rows):\n"
     "+---------------+\n"
     "| member_groups |\n"
     "+---------------+\n"
     "| 5             |\n"
     "+---------------+\n"},
    // any_all_null
    {"SELECT n_regionkey AS k, count(*) AS c FROM nation GROUP BY n_regionkey HAVING "
     "any_value(CASE WHEN n_regionkey = 0 THEN NULL ELSE n_name END) IS NULL ORDER BY k",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| k | c |\n"
     "+---+---+\n"
     "| 0 | 5 |\n"
     "+---+---+\n"},
    // any_reduce
    {"SELECT count(*) AS members FROM (SELECT any_value(r_name) AS v FROM region) a JOIN "
     "region r ON r.r_name = a.v",
     "Results (1 rows):\n"
     "+---------+\n"
     "| members |\n"
     "+---------+\n"
     "| 1       |\n"
     "+---------+\n"},
    // any_reduce_empty
    {"SELECT any_value(n_name) AS v, count(*) AS c FROM nation WHERE n_nationkey < 0",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| v | c |\n"
     "+---+---+\n"
     "|   | 0 |\n"
     "+---+---+\n"},
    // any_grouped_empty
    {"SELECT n_regionkey AS k, any_value(n_name) AS v FROM nation WHERE n_nationkey < 0 GROUP "
     "BY n_regionkey",
     "Results (0 rows):\n"},
    // any_decimal
    {"SELECT count(DISTINCT a.k) AS member_groups FROM (SELECT s_nationkey AS k, "
     "any_value(s_acctbal) AS v FROM supplier GROUP BY s_nationkey) a JOIN supplier s ON "
     "s.s_nationkey = a.k AND s.s_acctbal = a.v",
     "Results (1 rows):\n"
     "+---------------+\n"
     "| member_groups |\n"
     "+---------------+\n"
     "| 25            |\n"
     "+---------------+\n"},
    // any_date
    {"SELECT count(DISTINCT a.k) AS member_groups FROM (SELECT o_orderpriority AS k, "
     "any_value(o_orderdate) AS v FROM orders GROUP BY o_orderpriority) a JOIN orders o ON "
     "o.o_orderpriority = a.k AND o.o_orderdate = a.v",
     "Results (1 rows):\n"
     "+---------------+\n"
     "| member_groups |\n"
     "+---------------+\n"
     "| 5             |\n"
     "+---------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief End-to-end DISTINCT aggregates (rewritten by gqe-cli) through the QEP backend.
 *
 * Each query has DISTINCT aggregates over at least two arguments, which DataFusion's own rewrite
 * leaves alone. The cases cover duplicate arguments, NULL arguments, composite grouping keys with
 * every NULL combination (joined null-safely), no grouping keys and empty input.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDistinctAggregates)
{
  constexpr std::array<exact_case, 5> cases{{
    // distinct_grouped
    {"SELECT n_regionkey AS k, count(DISTINCT n_name) AS names, count(DISTINCT n_regionkey) AS "
     "regions, sum(DISTINCT n_regionkey) AS s, count(*) AS c FROM nation GROUP BY n_regionkey "
     "ORDER BY k",
     "Results (5 rows):\n"
     "+---+-------+---------+---+---+\n"
     "| k | names | regions | s | c |\n"
     "+---+-------+---------+---+---+\n"
     "| 0 | 5     | 1       | 0 | 5 |\n"
     "| 1 | 5     | 1       | 1 | 5 |\n"
     "| 2 | 5     | 1       | 2 | 5 |\n"
     "| 3 | 5     | 1       | 3 | 5 |\n"
     "| 4 | 5     | 1       | 4 | 5 |\n"
     "+---+-------+---------+---+---+\n"},
    // distinct_duplicates
    {"SELECT c_nationkey AS k, count(DISTINCT c_mktsegment) AS segments, count(DISTINCT "
     "c_nationkey) AS nations, sum(DISTINCT c_nationkey) AS s, count(*) AS c FROM customer "
     "WHERE c_nationkey IN (1, 2, 3) GROUP BY c_nationkey ORDER BY k",
     "Results (3 rows):\n"
     "+---+----------+---------+---+----+\n"
     "| k | segments | nations | s | c  |\n"
     "+---+----------+---------+---+----+\n"
     "| 1 | 5        | 1       | 1 | 59 |\n"
     "| 2 | 5        | 1       | 2 | 68 |\n"
     "| 3 | 5        | 1       | 3 | 69 |\n"
     "+---+----------+---------+---+----+\n"},
    // distinct_null_keys
    {"SELECT k, f, count(DISTINCT seg) AS segments, count(DISTINCT nk) AS nations, count(*) AS "
     "c FROM (SELECT CASE WHEN c_nationkey IN (1, 2) THEN NULL ELSE c_nationkey END AS k, CASE "
     "WHEN c_custkey < 700 THEN NULL ELSE c_mktsegment END AS seg, CASE WHEN c_custkey < 300 "
     "THEN NULL ELSE 'x' END AS f, c_nationkey AS nk FROM customer WHERE c_nationkey IN (1, 2, "
     "3, 4)) s GROUP BY k, f ORDER BY k NULLS LAST, f NULLS LAST",
     "Results (6 rows):\n"
     "+---+---+----------+---------+-----+\n"
     "| k | f | segments | nations | c   |\n"
     "+---+---+----------+---------+-----+\n"
     "| 3 | x | 5        | 1       | 51  |\n"
     "| 3 |   | 0        | 1       | 18  |\n"
     "| 4 | x | 5        | 1       | 51  |\n"
     "| 4 |   | 0        | 1       | 15  |\n"
     "|   | x | 5        | 2       | 100 |\n"
     "|   |   | 0        | 2       | 27  |\n"
     "+---+---+----------+---------+-----+\n"},
    // distinct_ungrouped
    {"SELECT count(DISTINCT p_size) AS sizes, count(DISTINCT p_brand) AS brands, avg(DISTINCT "
     "p_size) AS a, sum(DISTINCT p_size) AS s, count(*) AS c FROM part",
     "Results (1 rows):\n"
     "+-------+--------+------+------+------+\n"
     "| sizes | brands | a    | s    | c    |\n"
     "+-------+--------+------+------+------+\n"
     "| 50    | 25     | 25.5 | 1275 | 2000 |\n"
     "+-------+--------+------+------+------+\n"},
    // distinct_empty
    {"SELECT count(DISTINCT n_regionkey) AS regions, count(DISTINCT n_name) AS names, "
     "sum(DISTINCT n_regionkey) AS s FROM nation WHERE n_nationkey < 0",
     "Results (1 rows):\n"
     "+---------+-------+---+\n"
     "| regions | names | s |\n"
     "+---------+-------+---+\n"
     "| 0       | 0     |   |\n"
     "+---------+-------+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief A partition-only window over NULL partition keys keeps every row (Prod-DS query_32).
 *
 * GQE lowers `SUM(x) OVER (PARTITION BY k)` to an aggregate joined back on `k`, null-safely.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesWindowsWithNullPartitions)
{
  constexpr std::array<exact_case, 1> cases{{
    // window_null_partition
    {"SELECT n_nationkey AS id, k, sum(n_regionkey) OVER (PARTITION BY k) AS s FROM (SELECT "
     "n_nationkey, n_regionkey, CASE WHEN n_regionkey IN (0, 1) THEN NULL ELSE n_regionkey END "
     "AS k FROM nation WHERE n_nationkey IN (0, 1, 2, 3, 4, 5, 6, 7)) w ORDER BY id",
     "Results (8 rows):\n"
     "+----+---+---+\n"
     "| id | k | s |\n"
     "+----+---+---+\n"
     "| 0  |   | 3 |\n"
     "| 1  |   | 3 |\n"
     "| 2  |   | 3 |\n"
     "| 3  |   | 3 |\n"
     "| 4  | 4 | 4 |\n"
     "| 5  |   | 3 |\n"
     "| 6  | 3 | 6 |\n"
     "| 7  | 3 | 6 |\n"
     "+----+---+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief gqe-cli rejects, before serialization, a DISTINCT that GQE would compare in another
 * domain: `AVG(DISTINCT bigint)` is coerced to DOUBLE, which merges BIGINT values.
 */
TEST_F(QepFlightSqlTpchTest, RejectsDistinctOverLossyCasts)
{
  auto [exit_code, output] =
    run_sql(g_config.client_bin,
            g_server.port(),
            "SELECT avg(DISTINCT n_regionkey) AS a, count(DISTINCT n_name) AS n FROM nation");
  EXPECT_NE(exit_code, 0) << "Output:\n" << output;
  EXPECT_NE(output.find("GQE does not support DISTINCT over a cast from Int64 to Float64"),
            std::string::npos)
    << output;
}

/**
 * F24: DISTINCT aggregates over an input with a DOUBLE aggregate that only a plain aggregate of
 * the rewrite reads (Prod-DS query_92, query_69); before F24 gqe-cli refused any floating-point
 * aggregate below the rewrite. Every branch reads the same rows and keys, so the branches join
 * exactly on the grouping keys; NULL keys and an empty input are covered. The DOUBLE sums add
 * integers, so every order gives one value. Expected tables: DuckDB 1.5.6 over the fixture
 * (test/resource/gqex_tpch_sf0.01/f24_guard_batch_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDistinctNextToFloatAggregates)
{
  constexpr std::array<exact_case, 4> cases{{
    // distinct_query92_shape
    {"WITH s AS (SELECT c_mktsegment AS seg, c_nationkey AS nk, c_name AS nm, sum(CAST(c_custkey "
     "AS DOUBLE)) AS paid FROM customer GROUP BY c_mktsegment, c_nationkey, c_name) SELECT seg, "
     "sum(paid) AS p, count(DISTINCT nk) AS dn, count(DISTINCT nm) AS dm FROM s GROUP BY seg "
     "HAVING sum(paid) > 0 ORDER BY seg",
     "Results (5 rows):\n"
     "+------------+----------+----+-----+\n"
     "| seg        | p        | dn | dm  |\n"
     "+------------+----------+----+-----+\n"
     "| AUTOMOBILE | 229056.0 | 25 | 302 |\n"
     "| BUILDING   | 263007.0 | 25 | 337 |\n"
     "| FURNITURE  | 197324.0 | 25 | 279 |\n"
     "| HOUSEHOLD  | 211697.0 | 25 | 294 |\n"
     "| MACHINERY  | 224666.0 | 25 | 288 |\n"
     "+------------+----------+----+-----+\n"},
    // distinct_query69_shape
    {"SELECT ch, nk, sum(sales) AS s, sum(cnt) AS n, any_value(nn) AS name, count(DISTINCT seg) AS "
     "ds FROM (SELECT 'c' AS ch, c_nationkey AS nk, n_name AS nn, c_mktsegment AS seg, "
     "sum(CAST(c_custkey AS DOUBLE)) AS sales, count(*) AS cnt FROM customer, nation WHERE "
     "c_nationkey = n_nationkey GROUP BY c_nationkey, n_name, c_mktsegment UNION ALL SELECT 's' AS "
     "ch, s_nationkey AS nk, n_name AS nn, substr(s_phone, 1, 2) AS seg, sum(CAST(s_suppkey AS "
     "DOUBLE)) AS sales, count(*) AS cnt FROM supplier, nation WHERE s_nationkey = n_nationkey "
     "GROUP BY s_nationkey, n_name, substr(s_phone, 1, 2)) y WHERE nk < 4 GROUP BY ch, nk ORDER BY "
     "ch, nk",
     "Results (8 rows):\n"
     "+----+----+---------+----+-----------+----+\n"
     "| ch | nk | s       | n  | name      | ds |\n"
     "+----+----+---------+----+-----------+----+\n"
     "| c  | 0  | 47169.0 | 61 | ALGERIA   | 5  |\n"
     "| c  | 1  | 39392.0 | 59 | ARGENTINA | 5  |\n"
     "| c  | 2  | 45234.0 | 68 | BRAZIL    | 5  |\n"
     "| c  | 3  | 52147.0 | 69 | CANADA    | 5  |\n"
     "| s  | 0  | 89.0    | 3  | ALGERIA   | 1  |\n"
     "| s  | 1  | 103.0   | 3  | ARGENTINA | 1  |\n"
     "| s  | 2  | 113.0   | 2  | BRAZIL    | 1  |\n"
     "| s  | 3  | 124.0   | 3  | CANADA    | 1  |\n"
     "+----+----+---------+----+-----------+----+\n"},
    // distinct_null_keys
    {"WITH s AS (SELECT CASE WHEN c_nationkey < 3 THEN NULL ELSE c_mktsegment END AS seg, "
     "c_nationkey AS nk, c_name AS nm, sum(CAST(c_custkey AS DOUBLE)) AS paid FROM customer GROUP "
     "BY 1, c_nationkey, c_name) SELECT seg, sum(paid) AS p, count(DISTINCT nk) AS dn, "
     "count(DISTINCT nm) AS dm FROM s GROUP BY seg ORDER BY seg NULLS LAST",
     "Results (6 rows):\n"
     "+------------+----------+----+-----+\n"
     "| seg        | p        | dn | dm  |\n"
     "+------------+----------+----+-----+\n"
     "| AUTOMOBILE | 205654.0 | 22 | 270 |\n"
     "| BUILDING   | 224487.0 | 22 | 288 |\n"
     "| FURNITURE  | 173316.0 | 22 | 243 |\n"
     "| HOUSEHOLD  | 187243.0 | 22 | 259 |\n"
     "| MACHINERY  | 203255.0 | 22 | 252 |\n"
     "|            | 131795.0 | 3  | 188 |\n"
     "+------------+----------+----+-----+\n"},
    // distinct_empty_input
    {"WITH s AS (SELECT c_mktsegment AS seg, c_nationkey AS nk, c_name AS nm, sum(CAST(c_custkey "
     "AS DOUBLE)) AS paid FROM customer WHERE c_custkey < 0 GROUP BY c_mktsegment, c_nationkey, "
     "c_name) SELECT sum(paid) AS p, count(DISTINCT nk) AS dn, count(DISTINCT nm) AS dm FROM s",
     "Results (1 rows):\n"
     "+---+----+----+\n"
     "| p | dn | dm |\n"
     "+---+----+----+\n"
     "|   | 0  | 0  |\n"
     "+---+----+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F24: a DOUBLE aggregate that selects rows or forms keys below a rewritten DISTINCT aggregate
 * (WHERE, HAVING, a join key, a grouping key, a window order, a COUNT whose argument's NULLs
 * depend on it, a subquery in a plain aggregate) keeps the refusal: two reads of the input could
 * round it differently and select different rows (the DuckDB row counts are in
 * f24_guard_batch_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, RejectsDistinctOverFloatSelections)
{
  constexpr std::string_view message =
    "GQE does not support DISTINCT aggregates over an input with a floating-point aggregate";
  constexpr std::array<std::string_view, 8> cases{{
    // distinct_float_in_where (DuckDB 1.5.6: 1 rows)
    "SELECT count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT c_mktsegment AS seg, "
    "c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY c_mktsegment, "
    "c_nationkey) q WHERE s > 50000",
    // distinct_float_in_having_below (DuckDB 1.5.6: 1 rows)
    "SELECT count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT c_mktsegment AS seg, "
    "c_nationkey AS nk FROM customer GROUP BY c_mktsegment, c_nationkey HAVING sum(CAST(c_acctbal "
    "AS DOUBLE)) > 50000) q",
    // distinct_float_join_key (DuckDB 1.5.6: 1 rows)
    "SELECT count(DISTINCT q.nk) AS dn, count(DISTINCT c.c_name) AS dc FROM (SELECT c_nationkey "
    "AS nk, max(c_custkey) AS m, sum(CAST(c_custkey AS DOUBLE)) AS s FROM customer GROUP BY "
    "c_nationkey) q JOIN customer c ON CAST(c.c_custkey AS DOUBLE) = q.s",
    // distinct_float_grouping_key (DuckDB 1.5.6: 125 rows)
    "SELECT s, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT c_mktsegment AS "
    "seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY "
    "c_mktsegment, c_nationkey) q GROUP BY s",
    // distinct_float_window_order (DuckDB 1.5.6: 1 rows)
    "SELECT count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT seg, nk, rank() OVER "
    "(ORDER BY s) AS r FROM (SELECT c_mktsegment AS seg, c_nationkey AS nk, sum(CAST(c_acctbal AS "
    "DOUBLE)) AS s FROM customer GROUP BY c_mktsegment, c_nationkey) q) w WHERE r < 20",
    // distinct_float_count_key (DuckDB 1.5.6: 2 rows)
    "SELECT n, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT seg, nk, "
    "count(CASE WHEN s > 50000 THEN 1 END) AS n FROM (SELECT c_mktsegment AS seg, c_nationkey AS "
    "nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY c_mktsegment, c_nationkey) q "
    "GROUP BY seg, nk) w GROUP BY n",
    // distinct_float_window_count_key (DuckDB 1.5.6: 6 rows)
    "SELECT n, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT seg, nk, "
    "count(CASE WHEN s > 50000 THEN 1 END) OVER (PARTITION BY nk) AS n FROM (SELECT c_mktsegment "
    "AS seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY "
    "c_mktsegment, c_nationkey) q) w GROUP BY n",
    // distinct_float_subquery_in_plain_aggregate (DuckDB 1.5.6: 1 rows)
    "SELECT sum(CASE WHEN EXISTS (SELECT 1 FROM customer u WHERE CAST(u.c_acctbal AS DOUBLE) = "
    "q.s) THEN 1 ELSE 0 END) AS e, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM "
    "(SELECT c_mktsegment AS seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM "
    "customer GROUP BY c_mktsegment, c_nationkey) q",
  }};
  for (auto const& sql : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief End-to-end `CAST(date AS TIMESTAMP)` through the QEP backend.
 *
 * DataFusion plans the cast as a Substrait `precision_timestamp` with precision 9, which GQE maps
 * to `TIMESTAMP_NANOSECONDS`. Each query aggregates the cast value and checks it against the same
 * aggregate of the date, so a wrong conversion returns no rows.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesTimestampCasts)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  struct timestamp_case {
    std::string_view sql;
    std::string_view expected;
  };
  constexpr std::array<timestamp_case, 3> cases{{
    // Grouped maximum of a timestamp cast.
    // DataFusion names an aggregate of a cast like the aggregate of its input, so the date is
    // aggregated under a second name.
    {"SELECT p FROM (SELECT p, max(CAST(d1 AS TIMESTAMP)) AS t, max(d2) AS d FROM (SELECT "
     "o_orderpriority AS p, o_orderdate AS d1, o_orderdate AS d2 FROM orders) s GROUP BY p) x "
     "WHERE CAST(t AS DATE) = d",
     "(5 rows)"},
    // Ungrouped minimum.
    {"SELECT * FROM (SELECT min(CAST(d1 AS TIMESTAMP)) AS t, min(d2) AS d FROM (SELECT "
     "o_orderdate AS d1, o_orderdate AS d2 FROM orders) s) x WHERE CAST(t AS DATE) = d",
     "(1 rows)"},
    // The last day that nanoseconds since 1970 represent (up to 2262-04-11T23:47:16). The CASE
    // keeps DataFusion from folding the cast into a literal.
    {"SELECT * FROM (SELECT max(CAST(CASE WHEN o_orderkey > 0 THEN DATE '2262-04-10' ELSE "
     "o_orderdate END AS TIMESTAMP)) AS t FROM orders) x WHERE CAST(t AS DATE) = DATE '2262-04-10'",
     "(1 rows)"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    ASSERT_EQ(exit_code, 0) << "Query failed: " << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.expected), std::string::npos)
      << "Expected " << query.expected << " for: " << query.sql << "\nOutput:\n"
      << output;
  }
}

/**
 * @brief A `CAST(date AS TIMESTAMP)` beyond the range of nanoseconds since 1970 fails.
 *
 * DuckDB 1.5.6 returns 2500-01-01 00:00:00. As nanoseconds, the date (16725225600000000000) is
 * beyond INT64; an unchecked `cudf::cast` wraps it to 1915-06-14. GQE fails instead.
 */
TEST_F(QepFlightSqlTpchTest, RejectsTimestampCastOverflow)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  auto [exit_code, output] =
    run_sql(g_config.client_bin,
            g_server.port(),
            "SELECT max(CAST(CASE WHEN o_orderkey > 0 THEN DATE '2500-01-01' ELSE o_orderdate END "
            "AS TIMESTAMP)) AS t FROM orders");
  EXPECT_NE(exit_code, 0) << "Output:\n" << output;
  EXPECT_NE(output.find("outside the range of the target type"), std::string::npos) << output;
  EXPECT_EQ(output.find("1915-06-14"), std::string::npos) << output;
}

/**
 * @brief UNION ALL (and UNION, an aggregate over UNION ALL) runs on the QEP backend.
 *
 * The cases cover strings, duplicate rows, empty branches, INT32/INT64 unification with NULLs,
 * column naming from the first branch, Top-K branches, a union under COUNT(*) over column-less
 * scans, as a join input, under grouped and DISTINCT aggregates, and as the query root. The root
 * union has no ORDER BY, so its rows are compared as a multiset.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesUnionAll)
{
  constexpr std::array<exact_case, 12> cases{{
    // union_strings
    {"SELECT r_name AS name, r_regionkey AS k FROM region UNION ALL SELECT n_name, n_nationkey "
     "FROM nation WHERE n_nationkey < 3 ORDER BY name, k",
     "Results (8 rows):\n"
     "+-------------+---+\n"
     "| name        | k |\n"
     "+-------------+---+\n"
     "| AFRICA      | 0 |\n"
     "| ALGERIA     | 0 |\n"
     "| AMERICA     | 1 |\n"
     "| ARGENTINA   | 1 |\n"
     "| ASIA        | 2 |\n"
     "| BRAZIL      | 2 |\n"
     "| EUROPE      | 3 |\n"
     "| MIDDLE EAST | 4 |\n"
     "+-------------+---+\n"},
    // union_duplicates
    {"SELECT k, name FROM (SELECT r_regionkey AS k, r_name AS name FROM region UNION ALL "
     "SELECT r_regionkey, r_name FROM region WHERE r_regionkey < 3) u ORDER BY k, name",
     "Results (8 rows):\n"
     "+---+-------------+\n"
     "| k | name        |\n"
     "+---+-------------+\n"
     "| 0 | AFRICA      |\n"
     "| 0 | AFRICA      |\n"
     "| 1 | AMERICA     |\n"
     "| 1 | AMERICA     |\n"
     "| 2 | ASIA        |\n"
     "| 2 | ASIA        |\n"
     "| 3 | EUROPE      |\n"
     "| 4 | MIDDLE EAST |\n"
     "+---+-------------+\n"},
    // union_empty_branch
    {"SELECT n_name AS name FROM nation WHERE n_nationkey < 2 UNION ALL SELECT r_name FROM "
     "region WHERE r_regionkey < 0 ORDER BY name",
     "Results (2 rows):\n"
     "+-----------+\n"
     "| name      |\n"
     "+-----------+\n"
     "| ALGERIA   |\n"
     "| ARGENTINA |\n"
     "+-----------+\n"},
    // union_both_empty
    {"SELECT count(*) AS c, count(k) AS ck, sum(k) AS s FROM (SELECT n_nationkey AS k FROM "
     "nation WHERE n_nationkey < 0 UNION ALL SELECT r_regionkey FROM region WHERE r_regionkey "
     "< 0) u",
     "Results (1 rows):\n"
     "+---+----+---+\n"
     "| c | ck | s |\n"
     "+---+----+---+\n"
     "| 0 | 0  |   |\n"
     "+---+----+---+\n"},
    // union_count_star
    {"SELECT count(*) AS c FROM (SELECT o_orderkey AS k FROM orders UNION ALL SELECT "
     "o_orderkey FROM orders UNION ALL SELECT c_custkey FROM customer) u",
     "Results (1 rows):\n"
     "+-------+\n"
     "| c     |\n"
     "+-------+\n"
     "| 31500 |\n"
     "+-------+\n"},
    // union_aggregates
    {"SELECT count(*) AS c, count(DISTINCT k) AS d, sum(k) AS s, min(k) AS lo, max(k) AS hi "
     "FROM (SELECT o_custkey AS k FROM orders UNION ALL SELECT c_custkey FROM customer) u",
     "Results (1 rows):\n"
     "+-------+------+----------+----+------+\n"
     "| c     | d    | s        | lo | hi   |\n"
     "+-------+------+----------+----+------+\n"
     "| 16500 | 1500 | 12457496 | 1  | 1500 |\n"
     "+-------+------+----------+----+------+\n"},
    // union_types_nulls
    // Both CASEs have an ELSE: the server's Substrait consumer rejects an IfThen without one
    // (KNOWN-GQE-LIMITS B-19). Equalities replace `%`, which the consumer does not parse (B-20).
    {"SELECT k, v FROM (SELECT p_size AS k, CASE WHEN p_size >= 0 THEN NULL ELSE p_partkey END "
     "AS v FROM part WHERE p_partkey <= 3 UNION ALL SELECT n_nationkey, CASE WHEN n_nationkey = "
     "0 OR n_nationkey = 2 THEN NULL ELSE n_regionkey END FROM nation WHERE n_nationkey < 4) u "
     "ORDER BY k NULLS LAST, v NULLS LAST",
     "Results (7 rows):\n"
     "+----+---+\n"
     "| k  | v |\n"
     "+----+---+\n"
     "| 0  |   |\n"
     "| 1  | 1 |\n"
     "| 1  |   |\n"
     "| 2  |   |\n"
     "| 3  | 1 |\n"
     "| 7  |   |\n"
     "| 21 |   |\n"
     "+----+---+\n"},
    // union_grouped
    {"SELECT k, count(*) AS c, sum(t) AS s FROM (SELECT n_regionkey AS k, 1 AS t FROM nation "
     "UNION ALL SELECT r_regionkey, 10 FROM region) u GROUP BY k ORDER BY k",
     "Results (5 rows):\n"
     "+---+---+----+\n"
     "| k | c | s  |\n"
     "+---+---+----+\n"
     "| 0 | 6 | 15 |\n"
     "| 1 | 6 | 15 |\n"
     "| 2 | 6 | 15 |\n"
     "| 3 | 6 | 15 |\n"
     "| 4 | 6 | 15 |\n"
     "+---+---+----+\n"},
    // union_top_k_branches
    {"SELECT k FROM (SELECT * FROM (SELECT o_orderkey AS k FROM orders ORDER BY o_orderkey "
     "DESC LIMIT 3) a UNION ALL SELECT * FROM (SELECT c_custkey FROM customer ORDER BY "
     "c_custkey LIMIT 2) b) u ORDER BY k",
     "Results (5 rows):\n"
     "+-------+\n"
     "| k     |\n"
     "+-------+\n"
     "| 1     |\n"
     "| 2     |\n"
     "| 59974 |\n"
     "| 59975 |\n"
     "| 60000 |\n"
     "+-------+\n"},
    // union_join
    {"SELECT n.n_name AS name, count(*) AS c FROM (SELECT c_nationkey AS k FROM customer WHERE "
     "c_custkey <= 10 UNION ALL SELECT s_nationkey FROM supplier WHERE s_suppkey <= 10) u JOIN "
     "nation n ON n.n_nationkey = u.k GROUP BY n.n_name ORDER BY c DESC, name",
     "Results (15 rows):\n"
     "+----------------+---+\n"
     "| name           | c |\n"
     "+----------------+---+\n"
     "| PERU           | 3 |\n"
     "| ARGENTINA      | 2 |\n"
     "| ETHIOPIA       | 2 |\n"
     "| MOROCCO        | 2 |\n"
     "| CANADA         | 1 |\n"
     "| CHINA          | 1 |\n"
     "| EGYPT          | 1 |\n"
     "| INDIA          | 1 |\n"
     "| IRAN           | 1 |\n"
     "| IRAQ           | 1 |\n"
     "| JORDAN         | 1 |\n"
     "| KENYA          | 1 |\n"
     "| SAUDI ARABIA   | 1 |\n"
     "| UNITED KINGDOM | 1 |\n"
     "| UNITED STATES  | 1 |\n"
     "+----------------+---+\n"},
    // union_cte_branches
    {"WITH base AS (SELECT n_nationkey AS k, n_regionkey AS r FROM nation) SELECT b, count(*) "
     "AS c, sum(k) AS s FROM (SELECT k, 1 AS b FROM base WHERE r = 0 UNION ALL SELECT k, 2 AS "
     "b FROM base WHERE r = 1 UNION ALL SELECT k, 3 AS b FROM base WHERE k < 3 UNION ALL "
     "SELECT k, 4 AS b FROM base WHERE r = 0) u GROUP BY b ORDER BY b",
     "Results (4 rows):\n"
     "+---+---+----+\n"
     "| b | c | s  |\n"
     "+---+---+----+\n"
     "| 1 | 5 | 50 |\n"
     "| 2 | 5 | 47 |\n"
     "| 3 | 3 | 3  |\n"
     "| 4 | 5 | 50 |\n"
     "+---+---+----+\n"},
    // union_distinct
    {"SELECT k FROM (SELECT n_regionkey AS k FROM nation UNION SELECT r_regionkey FROM region) "
     "u ORDER BY k",
     "Results (5 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "| 0 |\n"
     "| 1 |\n"
     "| 2 |\n"
     "| 3 |\n"
     "| 4 |\n"
     "+---+\n"},
  }};
  expect_exact_results(cases);

  // union_root: a root UNION ALL without ORDER BY. Its row order is unspecified, so the rows are
  // compared as a multiset; the column widths do not depend on the order.
  constexpr std::string_view root_sql =
    "SELECT r_name AS name, 1 AS branch FROM region UNION ALL SELECT n_name, 2 FROM nation WHERE "
    "n_nationkey < 3";
  constexpr std::string_view root_head =
    "Results (8 rows):\n"
    "+-------------+--------+\n"
    "| name        | branch |\n"
    "+-------------+--------+\n";
  constexpr std::string_view root_separator = "+-------------+--------+";
  std::vector<std::string> expected_rows{"| AFRICA      | 1      |",
                                         "| AMERICA     | 1      |",
                                         "| ASIA        | 1      |",
                                         "| EUROPE      | 1      |",
                                         "| MIDDLE EAST | 1      |",
                                         "| ALGERIA     | 2      |",
                                         "| ARGENTINA   | 2      |",
                                         "| BRAZIL      | 2      |"};
  auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), root_sql);
  ASSERT_EQ(exit_code, 0) << "Query failed: " << root_sql << "\nOutput:\n" << output;
  auto const head = output.find(root_head);
  ASSERT_NE(head, std::string::npos) << "Expected:\n" << root_head << "Output:\n" << output;
  std::vector<std::string> rows;
  std::size_t line_begin = head + root_head.size();
  for (std::size_t i = 0; i <= expected_rows.size(); ++i) {
    auto const line_end = output.find('\n', line_begin);
    ASSERT_NE(line_end, std::string::npos) << "Truncated table:\n" << output;
    rows.push_back(output.substr(line_begin, line_end - line_begin));
    line_begin = line_end + 1;
  }
  EXPECT_EQ(rows.back(), root_separator) << output;
  rows.pop_back();
  std::ranges::sort(rows);
  std::ranges::sort(expected_rows);
  EXPECT_EQ(rows, expected_rows) << output;
}

/**
 * F19a: RANK and ROW_NUMBER over integer and string keys (Codex F19 design review #1, #3, #8,
 * #12), lowered to a merge sort by (partition keys, order keys) and qep::ordered_window_task. Peers
 * share the minimum rank, descending string keys, two order keys, a repeated key, a filter on the
 * rank, a window without PARTITION BY (a constant partition key), BIGINT results. The expected
 * tables come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesOrderedWindows)
{
  constexpr std::array<exact_case, 7> cases{{
    // rank_desc: PARTITION BY an integer, ORDER BY a string DESC
    {"SELECT n_regionkey AS g, n_name, rank() OVER (PARTITION BY n_regionkey ORDER BY n_name "
     "DESC) AS r FROM nation WHERE n_regionkey < 2 ORDER BY g, r",
     "Results (10 rows):\n"
     "+---+---------------+---+\n"
     "| g | n_name        | r |\n"
     "+---+---------------+---+\n"
     "| 0 | MOZAMBIQUE    | 1 |\n"
     "| 0 | MOROCCO       | 2 |\n"
     "| 0 | KENYA         | 3 |\n"
     "| 0 | ETHIOPIA      | 4 |\n"
     "| 0 | ALGERIA       | 5 |\n"
     "| 1 | UNITED STATES | 1 |\n"
     "| 1 | PERU          | 2 |\n"
     "| 1 | CANADA        | 3 |\n"
     "| 1 | BRAZIL        | 4 |\n"
     "| 1 | ARGENTINA     | 5 |\n"
     "+---+---------------+---+\n"},
    // rank_peers: peers share the minimum rank, the next rank skips them
    {"SELECT c_nationkey AS k, c_mktsegment AS s, r, count(*) AS c FROM (SELECT c_nationkey, "
     "c_mktsegment, rank() OVER (PARTITION BY c_nationkey ORDER BY c_mktsegment) AS r FROM "
     "customer WHERE c_nationkey < 2) AS t GROUP BY c_nationkey, c_mktsegment, r ORDER BY k, r",
     "Results (10 rows):\n"
     "+---+------------+----+----+\n"
     "| k | s          | r  | c  |\n"
     "+---+------------+----+----+\n"
     "| 0 | AUTOMOBILE | 1  | 11 |\n"
     "| 0 | BUILDING   | 12 | 18 |\n"
     "| 0 | FURNITURE  | 30 | 12 |\n"
     "| 0 | HOUSEHOLD  | 42 | 10 |\n"
     "| 0 | MACHINERY  | 52 | 10 |\n"
     "| 1 | AUTOMOBILE | 1  | 10 |\n"
     "| 1 | BUILDING   | 11 | 18 |\n"
     "| 1 | FURNITURE  | 29 | 12 |\n"
     "| 1 | HOUSEHOLD  | 41 | 8  |\n"
     "| 1 | MACHINERY  | 49 | 11 |\n"
     "+---+------------+----+----+\n"},
    // rank_two_keys: a DESC string key and an integer key
    {"SELECT o_orderstatus AS st, o_orderpriority AS p, o_shippriority AS sp, r, count(*) AS c "
     "FROM (SELECT o_orderstatus, o_orderpriority, o_shippriority, rank() OVER (PARTITION BY "
     "o_orderstatus ORDER BY o_orderpriority DESC, o_shippriority) AS r FROM orders) AS t "
     "GROUP BY o_orderstatus, o_orderpriority, o_shippriority, r ORDER BY st, r",
     "Results (15 rows):\n"
     "+----+-----------------+----+------+------+\n"
     "| st | p               | sp | r    | c    |\n"
     "+----+-----------------+----+------+------+\n"
     "| F  | 5-LOW           | 0  | 1    | 1443 |\n"
     "| F  | 4-NOT SPECIFIED | 0  | 1444 | 1465 |\n"
     "| F  | 3-MEDIUM        | 0  | 2909 | 1445 |\n"
     "| F  | 2-HIGH          | 0  | 4354 | 1483 |\n"
     "| F  | 1-URGENT        | 0  | 5837 | 1468 |\n"
     "| O  | 5-LOW           | 0  | 1    | 1436 |\n"
     "| O  | 4-NOT SPECIFIED | 0  | 1437 | 1482 |\n"
     "| O  | 3-MEDIUM        | 0  | 2919 | 1421 |\n"
     "| O  | 2-HIGH          | 0  | 4340 | 1506 |\n"
     "| O  | 1-URGENT        | 0  | 5846 | 1488 |\n"
     "| P  | 5-LOW           | 0  | 1    | 71   |\n"
     "| P  | 4-NOT SPECIFIED | 0  | 72   | 77   |\n"
     "| P  | 3-MEDIUM        | 0  | 149  | 75   |\n"
     "| P  | 2-HIGH          | 0  | 224  | 76   |\n"
     "| P  | 1-URGENT        | 0  | 300  | 64   |\n"
     "+----+-----------------+----+------+------+\n"},
    // rank_repeated_key: an order key repeating the partition key (#12)
    {"SELECT n_nationkey AS k, rank() OVER (PARTITION BY n_regionkey ORDER BY n_regionkey, "
     "n_nationkey) AS r FROM nation WHERE n_regionkey = 3 ORDER BY k",
     "Results (5 rows):\n"
     "+----+---+\n"
     "| k  | r |\n"
     "+----+---+\n"
     "| 6  | 1 |\n"
     "| 7  | 2 |\n"
     "| 19 | 3 |\n"
     "| 22 | 4 |\n"
     "| 23 | 5 |\n"
     "+----+---+\n"},
    // rank_top1: a filter on the rank above the window
    {"SELECT g, n_name FROM (SELECT n_regionkey AS g, n_name, rank() OVER (PARTITION BY "
     "n_regionkey ORDER BY n_nationkey DESC) AS r FROM nation) AS t WHERE r = 1 ORDER BY g",
     "Results (5 rows):\n"
     "+---+----------------+\n"
     "| g | n_name         |\n"
     "+---+----------------+\n"
     "| 0 | MOZAMBIQUE     |\n"
     "| 1 | UNITED STATES  |\n"
     "| 2 | VIETNAM        |\n"
     "| 3 | UNITED KINGDOM |\n"
     "| 4 | SAUDI ARABIA   |\n"
     "+---+----------------+\n"},
    // row_number_global: no PARTITION BY (#9)
    {"SELECT n_name, row_number() OVER (ORDER BY n_nationkey) AS rn FROM nation WHERE "
     "n_regionkey = 1 ORDER BY rn",
     "Results (5 rows):\n"
     "+---------------+----+\n"
     "| n_name        | rn |\n"
     "+---------------+----+\n"
     "| ARGENTINA     | 1  |\n"
     "| BRAZIL        | 2  |\n"
     "| CANADA        | 3  |\n"
     "| PERU          | 4  |\n"
     "| UNITED STATES | 5  |\n"
     "+---------------+----+\n"},
    // row_number_partition: unique (partition, order) values (#1)
    {"SELECT n_regionkey AS g, n_name, row_number() OVER (PARTITION BY n_regionkey ORDER BY "
     "n_name) AS rn FROM nation WHERE n_regionkey > 2 ORDER BY g, rn",
     "Results (10 rows):\n"
     "+---+----------------+----+\n"
     "| g | n_name         | rn |\n"
     "+---+----------------+----+\n"
     "| 3 | FRANCE         | 1  |\n"
     "| 3 | GERMANY        | 2  |\n"
     "| 3 | ROMANIA        | 3  |\n"
     "| 3 | RUSSIA         | 4  |\n"
     "| 3 | UNITED KINGDOM | 5  |\n"
     "| 4 | EGYPT          | 1  |\n"
     "| 4 | IRAN           | 2  |\n"
     "| 4 | IRAQ           | 3  |\n"
     "| 4 | JORDAN         | 4  |\n"
     "| 4 | SAUDI ARABIA   | 5  |\n"
     "+---+----------------+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F19a: ordered windows outside the scope fail loudly, before execution (the guard framework's
 * OrderedWindow, Ln and Stddev policies) or on the GPU: RANK over a stored DECIMAL (exact numeric
 * ranking comes later, Codex F19 design review #4), LAG of a stored DECIMAL or with the offset 2
 * (#10, #11), ln and STDDEV of a stored DECIMAL, ROW_NUMBER over tied order values (#1; DuckDB
 * numbers peers in an arbitrary order) and ROW_NUMBER ordered only by its partition key. A window
 * over no rows gives an empty result (#9).
 */
TEST_F(QepFlightSqlTpchTest, RejectsOrderedWindowsOutsideTheScope)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::array<rejected_case, 7> cases{{
    {"SELECT c_custkey, rank() OVER (PARTITION BY c_nationkey ORDER BY c_acctbal DESC) AS r FROM "
     "customer",
     "GQE supports ordered windows only"},
    {"SELECT o_orderkey, lag(o_totalprice) OVER (ORDER BY o_orderkey) AS p FROM orders",
     "GQE supports ordered windows only"},
    {"SELECT n_nationkey, lag(n_nationkey, 2) OVER (ORDER BY n_nationkey) AS p FROM nation",
     "GQE supports ordered windows only"},
    {"SELECT ln(c_acctbal) AS l FROM customer", "GQE supports ln only"},
    {"SELECT c_nationkey, stddev(c_acctbal) AS s FROM customer GROUP BY c_nationkey",
     "GQE supports STDDEV only"},
    {"SELECT n_name, row_number() OVER (ORDER BY n_regionkey) AS rn FROM nation",
     "need unique (PARTITION BY, ORDER BY) values"},
    {"SELECT n_name, row_number() OVER (PARTITION BY n_regionkey ORDER BY n_regionkey) AS rn FROM "
     "nation",
     "have no defined order"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }

  auto [exit_code, output] = run_sql(
    g_config.client_bin,
    g_server.port(),
    "SELECT n_name, row_number() OVER (ORDER BY n_nationkey) AS rn FROM nation WHERE n_nationkey "
    "< 0");
  EXPECT_EQ(exit_code, 0) << output;
  EXPECT_NE(output.find("Results (0 rows):\n"), std::string::npos) << output;
}

/**
 * F21a: regexp_replace of the closed grammar (gqe-cli `regexp.rs`) on cuDF's replace_re and
 * replace_with_backrefs, and CAST(VARCHAR AS BIGINT) of [+-]digits within range. The expected
 * tables are DuckDB 1.5.6's on the fixture. re_url is a back-reference with `$` (cuDF `\Z`) over
 * a deterministic pattern; re_url_newline checks that `$` does not match before a final newline.
 * F43a (f43a_anchored_regexp_duckdb.py): patterns anchored at both ends, ClickBench q28's optional
 * group (taken, absent, skipped by backtracking, taken once of two, no match, a final newline), a
 * greedy capture over an overlapping `.`, a greedy capture before an optional group, a non-ASCII
 * host, and q28's shape as a group key.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRegexpReplace)
{
  constexpr std::array<exact_case, 13> cases{{
    // re_prodds
    {"SELECT o_orderkey AS k, CAST(regexp_replace(CAST(o_orderkey - 3 AS TEXT), "
     "'[^0-9-]', '', 'g') AS BIGINT) AS v FROM orders WHERE o_orderkey < 6 ORDER BY k",
     "Results (5 rows):\n"
     "+---+----+\n"
     "| k | v  |\n"
     "+---+----+\n"
     "| 1 | -2 |\n"
     "| 2 | -1 |\n"
     "| 3 | 0  |\n"
     "| 4 | 1  |\n"
     "| 5 | 2  |\n"
     "+---+----+\n"},
    // re_phone
    {"SELECT c_custkey AS k, regexp_replace(c_phone, '[^0-9]', '', 'g') AS d, "
     "CAST(regexp_replace(c_phone, '[^0-9]', '', 'g') AS BIGINT) AS v FROM customer "
     "WHERE c_custkey <= 3 ORDER BY k",
     "Results (3 rows):\n"
     "+---+--------------+--------------+\n"
     "| k | d            | v            |\n"
     "+---+--------------+--------------+\n"
     "| 1 | 259897412988 | 259897412988 |\n"
     "| 2 | 237686873665 | 237686873665 |\n"
     "| 3 | 117197483364 | 117197483364 |\n"
     "+---+--------------+--------------+\n"},
    // re_first
    {"SELECT n_nationkey AS k, regexp_replace(n_name, '^[A-Z]', '_') AS r FROM nation "
     "WHERE n_nationkey < 4 ORDER BY k",
     "Results (4 rows):\n"
     "+---+-----------+\n"
     "| k | r         |\n"
     "+---+-----------+\n"
     "| 0 | _LGERIA   |\n"
     "| 1 | _RGENTINA |\n"
     "| 2 | _RAZIL    |\n"
     "| 3 | _ANADA    |\n"
     "+---+-----------+\n"},
    // re_class_plus
    {"SELECT n_nationkey AS k, regexp_replace(n_name, '[^A-Z0-9_]+', '_', 'g') AS r "
     "FROM nation WHERE n_nationkey IN (20, 23, 24) ORDER BY k",
     "Results (3 rows):\n"
     "+----+----------------+\n"
     "| k  | r              |\n"
     "+----+----------------+\n"
     "| 20 | SAUDI_ARABIA   |\n"
     "| 23 | UNITED_KINGDOM |\n"
     "| 24 | UNITED_STATES  |\n"
     "+----+----------------+\n"},
    // re_null
    {"SELECT count(*) AS c, count(regexp_replace(CASE WHEN n_nationkey < 3 THEN NULL "
     "ELSE n_name END, '[^A-Z]+', '_', 'g')) AS nn FROM nation",
     "Results (1 rows):\n"
     "+----+----+\n"
     "| c  | nn |\n"
     "+----+----+\n"
     "| 25 | 22 |\n"
     "+----+----+\n"},
    // re_url
    {"SELECT n_nationkey AS k, regexp_replace(CASE WHEN n_regionkey = 0 THEN "
     "'http://www.' || n_name || '/p/q' WHEN n_regionkey = 1 THEN 'https://' || n_name "
     "|| '/' WHEN n_regionkey = 2 THEN 'https://www.www.' || n_name || '/x' ELSE "
     "'ftp://' || n_name || '/x' END, '^https?://([^/]+)/[a-z]*$', '\\1') AS h FROM "
     "nation WHERE n_nationkey < 10 ORDER BY k",
     "Results (10 rows):\n"
     "+---+-------------------------+\n"
     "| k | h                       |\n"
     "+---+-------------------------+\n"
     "| 0 | http://www.ALGERIA/p/q  |\n"
     "| 1 | ARGENTINA               |\n"
     "| 2 | BRAZIL                  |\n"
     "| 3 | CANADA                  |\n"
     "| 4 | ftp://EGYPT/x           |\n"
     "| 5 | http://www.ETHIOPIA/p/q |\n"
     "| 6 | ftp://FRANCE/x          |\n"
     "| 7 | ftp://GERMANY/x         |\n"
     "| 8 | www.www.INDIA           |\n"
     "| 9 | www.www.INDONESIA       |\n"
     "+---+-------------------------+\n"},
    // re_url_newline
    {"SELECT n_nationkey AS k, strlen(regexp_replace('http://' || n_name || '/p' || "
     "'\n', '^https?://([^/]+)/[a-z]*$', '\\1')) AS l, strlen(regexp_replace('http://' "
     "|| n_name || '/p', '^https?://([^/]+)/[a-z]*$', '\\1')) AS m FROM nation WHERE "
     "n_nationkey < 3 ORDER BY k",
     "Results (3 rows):\n"
     "+---+----+---+\n"
     "| k | l  | m |\n"
     "+---+----+---+\n"
     "| 0 | 17 | 7 |\n"
     "| 1 | 19 | 9 |\n"
     "| 2 | 16 | 6 |\n"
     "+---+----+---+\n"},
    // re_url_optional
    {"SELECT n_nationkey AS k, regexp_replace(CASE WHEN n_regionkey = 0 THEN 'http://www.' || "
     "n_name || '/p/q' WHEN n_regionkey = 1 THEN 'https://' || n_name || '/' WHEN n_regionkey = 2 "
     "THEN 'https://www.www.' || n_name || '/x' WHEN n_regionkey = 3 THEN 'http://www./' || n_name "
     "ELSE 'http://www.' || n_name || '.com' END, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS h "
     "FROM nation WHERE n_nationkey < 12 ORDER BY k",
     "Results (12 rows):\n"
     "+----+----------------------+\n"
     "| k  | h                    |\n"
     "+----+----------------------+\n"
     "| 0  | ALGERIA              |\n"
     "| 1  | ARGENTINA            |\n"
     "| 2  | BRAZIL               |\n"
     "| 3  | CANADA               |\n"
     "| 4  | http://www.EGYPT.com |\n"
     "| 5  | ETHIOPIA             |\n"
     "| 6  | www.                 |\n"
     "| 7  | www.                 |\n"
     "| 8  | www.INDIA            |\n"
     "| 9  | www.INDONESIA        |\n"
     "| 10 | http://www.IRAN.com  |\n"
     "| 11 | http://www.IRAQ.com  |\n"
     "+----+----------------------+\n"},
    // re_url_optional_newline
    {"SELECT n_nationkey AS k, strlen(regexp_replace('http://www.' || n_name || '/p' || '\n', "
     "'^https?://(?:www\\.)?([^/]+)/.*$', '\\1')) AS l, strlen(regexp_replace('http://www.' || "
     "n_name || '/p', '^https?://(?:www\\.)?([^/]+)/.*$', '\\1')) AS m FROM nation WHERE "
     "n_nationkey < 3 ORDER BY k",
     "Results (3 rows):\n"
     "+---+----+---+\n"
     "| k | l  | m |\n"
     "+---+----+---+\n"
     "| 0 | 21 | 7 |\n"
     "| 1 | 23 | 9 |\n"
     "| 2 | 20 | 6 |\n"
     "+---+----+---+\n"},
    // re_greedy_capture
    {"SELECT n_nationkey AS k, regexp_replace('a/' || n_name || '/b/c', '^(.+)/.*$', '\\1') AS h "
     "FROM nation WHERE n_nationkey < 4 ORDER BY k",
     "Results (4 rows):\n"
     "+---+---------------+\n"
     "| k | h             |\n"
     "+---+---------------+\n"
     "| 0 | a/ALGERIA/b   |\n"
     "| 1 | a/ARGENTINA/b |\n"
     "| 2 | a/BRAZIL/b    |\n"
     "| 3 | a/CANADA/b    |\n"
     "+---+---------------+\n"},
    // re_greedy_optional
    {"SELECT n_nationkey AS k, regexp_replace('x' || n_name || 'abb', '^(.+)(?:ab)?b$', '\\1') AS "
     "h FROM nation WHERE n_nationkey < 3 ORDER BY k",
     "Results (3 rows):\n"
     "+---+--------------+\n"
     "| k | h            |\n"
     "+---+--------------+\n"
     "| 0 | xALGERIAab   |\n"
     "| 1 | xARGENTINAab |\n"
     "| 2 | xBRAZILab    |\n"
     "+---+--------------+\n"},
    // re_url_non_ascii
    {"SELECT n_nationkey AS k, regexp_replace('http://www.ä' || n_name || '.de/x', "
     "'^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS h FROM nation WHERE n_nationkey < 3 ORDER BY k",
     "Results (3 rows):\n"
     "+---+---------------+\n"
     "| k | h             |\n"
     "+---+---------------+\n"
     "| 0 | äALGERIA.de   |\n"
     "| 1 | äARGENTINA.de |\n"
     "| 2 | äBRAZIL.de    |\n"
     "+---+---------------+\n"},
    // re_url_group
    {"SELECT regexp_replace('https://www.r' || CAST(n_regionkey AS TEXT) || '.com/' || n_name, "
     "'^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS h, count(*) AS c, sum(strlen('https://www.r' "
     "|| CAST(n_regionkey AS TEXT) || '.com/' || n_name)) AS l, min(n_name) AS m FROM nation GROUP "
     "BY h ORDER BY h",
     "Results (5 rows):\n"
     "+--------+---+-----+-----------+\n"
     "| h      | c | l   | m         |\n"
     "+--------+---+-----+-----------+\n"
     "| r0.com | 5 | 132 | ALGERIA   |\n"
     "| r1.com | 5 | 133 | ARGENTINA |\n"
     "| r2.com | 5 | 126 | CHINA     |\n"
     "| r3.com | 5 | 135 | FRANCE    |\n"
     "| r4.com | 5 | 126 | EGYPT     |\n"
     "+--------+---+-----+-----------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * P-STRING fixture (perf phase H4 #8, pstring_in_list_duckdb.py): long IN lists (17 to 20 options,
 * a Substrait SingularOrList) equal DuckDB 1.5.6: a substring as the value in a filter (Prod-DS
 * query_63's shape) and under COUNT(*), a VARCHAR column in a projection, and SQL's three-valued
 * result (a NULL value, no match against a list with a NULL option, NOT IN). Codex CP1 r1: two
 * CASE values that differ only in a NULL against a '' branch are not one IN list.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesLongInLists)
{
  constexpr std::array<exact_case, 5> cases{{
    // in_substr_filter
    {"SELECT n_nationkey AS k, n_name AS n FROM nation WHERE substr(n_name, 1, 3) IN ('ALG', "
     "'ARG', 'BRA', 'CAN', 'EGY', 'ETH', 'FRA', 'GER', 'IND', 'IDN', 'IRA', 'IRQ', 'JAP', "
     "'JOR', 'KEN', 'MOR', 'XYZ', 'ABC', 'PER', 'ROM') ORDER BY k",
     "Results (18 rows):\n"
     "+----+-----------+\n"
     "| k  | n         |\n"
     "+----+-----------+\n"
     "| 0  | ALGERIA   |\n"
     "| 1  | ARGENTINA |\n"
     "| 2  | BRAZIL    |\n"
     "| 3  | CANADA    |\n"
     "| 4  | EGYPT     |\n"
     "| 5  | ETHIOPIA  |\n"
     "| 6  | FRANCE    |\n"
     "| 7  | GERMANY   |\n"
     "| 8  | INDIA     |\n"
     "| 9  | INDONESIA |\n"
     "| 10 | IRAN      |\n"
     "| 11 | IRAQ      |\n"
     "| 12 | JAPAN     |\n"
     "| 13 | JORDAN    |\n"
     "| 14 | KENYA     |\n"
     "| 15 | MOROCCO   |\n"
     "| 17 | PERU      |\n"
     "| 19 | ROMANIA   |\n"
     "+----+-----------+\n"
    },
    // in_substr_count
    {"SELECT count(*) AS c, count(DISTINCT c_nationkey) AS d FROM customer WHERE "
     "substr(c_phone, 1, 2) IN ('10', '11', '12', '13', '14', '15', '16', '17', '18', '19', "
     "'20', '21', '22', '23', '24', '25', '26', '27', '28', '29')",
     "Results (1 rows):\n"
     "+------+----+\n"
     "| c    | d  |\n"
     "+------+----+\n"
     "| 1212 | 20 |\n"
     "+------+----+\n"
    },
    // in_column_projection
    {"SELECT n_nationkey AS k, n_name IN ('ALGERIA', 'BRAZIL', 'EGYPT', 'FRANCE', 'INDIA', "
     "'IRAN', 'JAPAN', 'KENYA', 'PERU', 'CHINA', 'ROMANIA', 'RUSSIA', 'VIETNAM', 'algeria', "
     "'BRAZI', 'BRAZIL ', 'UNITED STATES', 'GERMANY', 'ATLANTIS', 'MOZAMBIQUE') AS m FROM "
     "nation ORDER BY k",
     "Results (25 rows):\n"
     "+----+-------+\n"
     "| k  | m     |\n"
     "+----+-------+\n"
     "| 0  | true  |\n"
     "| 1  | false |\n"
     "| 2  | true  |\n"
     "| 3  | false |\n"
     "| 4  | true  |\n"
     "| 5  | false |\n"
     "| 6  | true  |\n"
     "| 7  | true  |\n"
     "| 8  | true  |\n"
     "| 9  | false |\n"
     "| 10 | true  |\n"
     "| 11 | false |\n"
     "| 12 | true  |\n"
     "| 13 | false |\n"
     "| 14 | true  |\n"
     "| 15 | false |\n"
     "| 16 | true  |\n"
     "| 17 | true  |\n"
     "| 18 | true  |\n"
     "| 19 | true  |\n"
     "| 20 | false |\n"
     "| 21 | true  |\n"
     "| 22 | true  |\n"
     "| 23 | false |\n"
     "| 24 | true  |\n"
     "+----+-------+\n"
    },
    // in_three_valued
    {"SELECT n_nationkey AS k, CASE WHEN n_nationkey IN (0, 4, 8) THEN NULL ELSE n_nationkey "
     "END IN (1, 2, 3, 5, 7, 9, 10, 13, 14, 15, 17, 18, 19, NULL, 21, 22, 23) AS m, CASE WHEN "
     "n_nationkey IN (0, 4, 8) THEN NULL ELSE n_nationkey END NOT IN (1, 2, 3, 5, 7, 9, 10, "
     "13, 14, 15, 17, 18, 19, NULL, 21, 22, 23) AS o, CASE WHEN n_nationkey IN (0, 4, 8) THEN "
     "NULL ELSE n_nationkey END IN (1, 2, 3, 5, 7, 9, 10, 13, 14, 15, 17, 18, 19, 20, 21, 22, "
     "23) AS p FROM nation WHERE n_nationkey < 12 ORDER BY k",
     "Results (12 rows):\n"
     "+----+------+-------+-------+\n"
     "| k  | m    | o     | p     |\n"
     "+----+------+-------+-------+\n"
     "| 0  |      |       |       |\n"
     "| 1  | true | false | true  |\n"
     "| 2  | true | false | true  |\n"
     "| 3  | true | false | true  |\n"
     "| 4  |      |       |       |\n"
     "| 5  | true | false | true  |\n"
     "| 6  |      |       | false |\n"
     "| 7  | true | false | true  |\n"
     "| 8  |      |       |       |\n"
     "| 9  | true | false | true  |\n"
     "| 10 | true | false | true  |\n"
     "| 11 |      |       | false |\n"
     "+----+------+-------+-------+\n"
    },
    // in_null_vs_empty_case
    {"SELECT n_nationkey AS k, CASE WHEN n_regionkey = 1 THEN NULL ELSE substr(n_name, 1, 1) "
     "END IN ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O') OR "
     "CASE WHEN n_regionkey = 1 THEN '' ELSE substr(n_name, 1, 1) END = '' AS m FROM nation "
     "ORDER BY k",
     "Results (25 rows):\n"
     "+----+-------+\n"
     "| k  | m     |\n"
     "+----+-------+\n"
     "| 0  | true  |\n"
     "| 1  | true  |\n"
     "| 2  | true  |\n"
     "| 3  | true  |\n"
     "| 4  | true  |\n"
     "| 5  | true  |\n"
     "| 6  | true  |\n"
     "| 7  | true  |\n"
     "| 8  | true  |\n"
     "| 9  | true  |\n"
     "| 10 | true  |\n"
     "| 11 | true  |\n"
     "| 12 | true  |\n"
     "| 13 | true  |\n"
     "| 14 | true  |\n"
     "| 15 | true  |\n"
     "| 16 | true  |\n"
     "| 17 | true  |\n"
     "| 18 | true  |\n"
     "| 19 | false |\n"
     "| 20 | false |\n"
     "| 21 | false |\n"
     "| 22 | false |\n"
     "| 23 | false |\n"
     "| 24 | true  |\n"
     "+----+-------+\n"
    },
  }};
  expect_exact_results(cases);
}

/**
 * F21a: a regexp_replace outside the grammar keeps the base error (gqe-cli sends it as written);
 * CAST(VARCHAR AS BIGINT) fails loudly on any string other than [+-]digits within the BIGINT
 * range (GQE's own range check, also one digit beyond INT64_MIN). DuckDB 1.5.6 fails on every
 * cast here except ' 0', which it accepts (KNOWN-GQE-LIMITS B-42).
 */
TEST_F(QepFlightSqlTpchTest, RejectsRegexpAndCastsOutsideTheGrammar)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::array<rejected_case, 9> cases{{
    // Codex F21a r1 / F43a: an optional group before an overlapping class in a pattern anchored
    // at one end only, and an ambiguous quantified group, stay outside the grammar.
    {"SELECT regexp_replace('http://www.' || n_name || '/', '^https?://(?:www\\.)?([^/]+)/', "
     "'\\1') AS h FROM nation",
     "Cannot find matching multi-argument scalar function \\\"regexp_replace\\\" with 3 arguments"},
    {"SELECT regexp_replace(CAST(n_nationkey + 2451000 AS TEXT), '24?(?:[0-9][0-9])+', '0', 'g') "
     "AS r FROM nation",
     "Cannot find matching multi-argument scalar function \\\"regexp_replace\\\" with 4 arguments"},
    // Codex F21a r1: beyond INT64_MIN by one digit and by one.
    {"SELECT CAST('-9223372036854775808' || CAST(n_nationkey - n_nationkey AS TEXT) AS BIGINT) AS "
     "v FROM nation",
     "Conversion Error"},
    {"SELECT CAST('-922337203685477580' || CAST(n_nationkey - n_nationkey + 9 AS TEXT) AS BIGINT) "
     "AS v FROM nation",
     "Conversion Error"},
    {"SELECT regexp_replace(n_name, 'A|B', '_', 'g') AS r FROM nation",
     "Cannot find matching multi-argument scalar function \\\"regexp_replace\\\" with 4 arguments"},
    {"SELECT regexp_replace(n_name, 'A*', '_', 'g') AS r FROM nation",
     "Cannot find matching multi-argument scalar function \\\"regexp_replace\\\" with 4 arguments"},
    {"SELECT CAST(regexp_replace(c_phone, '[^0-9-]', '', 'g') AS BIGINT) AS v FROM customer",
     "Conversion Error"},
    {"SELECT CAST(regexp_replace(c_phone, '[^0-9]', '', 'g') || '00000000' AS BIGINT) AS v FROM "
     "customer",
     "Conversion Error"},
    {"SELECT CAST(' ' || CAST(n_nationkey AS TEXT) AS BIGINT) AS v FROM nation",
     "Conversion Error"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

namespace {

/**
 * @brief Points gqe-cli at the fixture's F22 load manifest (`load_manifest_f22.json`: o_totalprice,
 * c_acctbal, s_acctbal and p_retailprice as rule-L1 DECIMAL(15,2) sources, stored as DOUBLE) for
 * one scope, and restores the previous manifest afterwards.
 */
class scoped_f22_manifest {
 public:
  /// `file`: a manifest of the fixture directory (F43b: `load_manifest_f43b.json`).
  explicit scoped_f22_manifest(char const* file = "load_manifest_f22.json")
  {
    if (auto const* previous = std::getenv("GQEX_LOAD_MANIFEST")) { _previous = previous; }
    auto const manifest = std::filesystem::path(g_config.data_path) / file;
    setenv("GQEX_LOAD_MANIFEST", manifest.c_str(), 1);
  }
  ~scoped_f22_manifest()
  {
    if (_previous.has_value()) {
      setenv("GQEX_LOAD_MANIFEST", _previous->c_str(), 1);
    } else {
      unsetenv("GQEX_LOAD_MANIFEST");
    }
  }
  scoped_f22_manifest(scoped_f22_manifest const&)            = delete;
  scoped_f22_manifest& operator=(scoped_f22_manifest const&) = delete;

 private:
  std::optional<std::string> _previous;
};

}  // namespace

/**
 * F22a (experiment/design/F22-DECIMAL-RANK.md): RANK over exact DOUBLE values of rule-L1 DECIMAL
 * sources (the fixture's F22 manifest). gqe-cli lowers AVG to `gqe_decimal_avg` (DuckDB's x87
 * double rounding of the exact sum of cents over 100 N) and `CAST(CAST(SUM(x) AS DECIMAL(15,4))
 * AS DOUBLE)` to a checked SUM of scaled integers behind `gqe_decimal_range` and an exact unscale.
 * The expected tables come from the DuckDB oracle over the fixture's DECIMAL(15,2) columns.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesExactDecimalRanks)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 3> cases{{
    // f22_q4: Prod-DS query_4's shape: AVG of an L1 DECIMAL ranked ASC and DESC, joined on the rank
    {"SELECT asceding.rnk, n1.n_name AS best_performing, n2.n_name AS worst_performing FROM "
     "(SELECT * FROM (SELECT k, rank() OVER (ORDER BY a ASC) AS rnk FROM (SELECT c_nationkey "
     "AS k, avg(c_acctbal) AS a FROM customer GROUP BY c_nationkey HAVING avg(c_acctbal) > 0) "
     "AS v1) AS v11 WHERE rnk < 11) AS asceding, (SELECT * FROM (SELECT k, rank() OVER (ORDER "
     "BY a DESC) AS rnk FROM (SELECT c_nationkey AS k, avg(c_acctbal) AS a FROM customer GROUP "
     "BY c_nationkey HAVING avg(c_acctbal) > 0) AS v2) AS v21 WHERE rnk < 11) AS descending, "
     "nation AS n1, nation AS n2 WHERE asceding.rnk = descending.rnk AND n1.n_nationkey = "
     "asceding.k AND n2.n_nationkey = descending.k GROUP BY asceding.rnk, n1.n_name, n2.n_name "
     "ORDER BY 1, 2, 3",
     "Results (10 rows):\n"
     "+-----+-----------------+------------------+\n"
     "| rnk | best_performing | worst_performing |\n"
     "+-----+-----------------+------------------+\n"
     "| 1   | ETHIOPIA        | SAUDI ARABIA     |\n"
     "| 2   | BRAZIL          | MOROCCO          |\n"
     "| 3   | UNITED KINGDOM  | CHINA            |\n"
     "| 4   | FRANCE          | INDONESIA        |\n"
     "| 5   | ROMANIA         | JAPAN            |\n"
     "| 6   | ALGERIA         | KENYA            |\n"
     "| 7   | CANADA          | ARGENTINA        |\n"
     "| 8   | EGYPT           | VIETNAM          |\n"
     "| 9   | JORDAN          | IRAQ             |\n"
     "| 10  | IRAN            | MOZAMBIQUE       |\n"
     "+-----+-----------------+------------------+\n"},
    // f22_averages: the AVGs themselves; DuckDB's 3-MEDIUM value 141279.31552533153 is not the
    // correctly rounded quotient (x87 double rounding)
    {"SELECT o_orderpriority AS p, a, r FROM (SELECT o_orderpriority, a, rank() OVER (ORDER BY "
     "a DESC) AS r FROM (SELECT o_orderpriority, avg(o_totalprice) AS a FROM orders GROUP BY "
     "o_orderpriority HAVING avg(o_totalprice) > 0) AS v) AS w ORDER BY r, p",
     "Results (5 rows):\n"
     "+-----------------+--------------------+---+\n"
     "| p               | a                  | r |\n"
     "+-----------------+--------------------+---+\n"
     "| 5-LOW           | 143451.75408813558 | 1 |\n"
     "| 2-HIGH          | 141659.93861990212 | 2 |\n"
     "| 4-NOT SPECIFIED | 141592.31847222222 | 3 |\n"
     "| 3-MEDIUM        | 141279.31552533153 | 4 |\n"
     "| 1-URGENT        | 141175.1011821192  | 5 |\n"
     "+-----------------+--------------------+---+\n"},
    // f22_q48: Prod-DS query_48's shape: RANK of quotients of INTEGER and DECIMAL SUMs cast through
    // DECIMAL(15,4), peers (0.0, 1.0), UNION DISTINCT, the rank filter
    {"SELECT channel, item, return_ratio, return_rank, currency_rank FROM (SELECT 'supplier' "
     "AS channel, sup.item, sup.return_ratio, sup.return_rank, sup.currency_rank FROM (SELECT "
     "item, return_ratio, currency_ratio, RANK() OVER (ORDER BY return_ratio) AS return_rank, "
     "RANK() OVER (ORDER BY currency_ratio) AS currency_rank FROM (SELECT s.s_nationkey AS "
     "item, (CAST(CAST(SUM(COALESCE(p.p_size, 0)) AS DECIMAL(15,4)) AS DOUBLE) / "
     "CAST(CAST(SUM(COALESCE(p.p_size, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS return_ratio, "
     "(CAST(CAST(SUM(COALESCE(s.s_acctbal, 0)) AS DECIMAL(15,4)) AS DOUBLE) / "
     "CAST(CAST(SUM(COALESCE(p.p_retailprice, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS "
     "currency_ratio FROM supplier AS s LEFT OUTER JOIN part AS p ON (s.s_suppkey = "
     "p.p_partkey AND p.p_size < 25) WHERE s.s_acctbal > 0 GROUP BY s.s_nationkey) AS in_sup) "
     "AS sup WHERE (sup.return_rank <= 10 OR sup.currency_rank <= 10) UNION SELECT 'customer' "
     "AS channel, cus.item, cus.return_ratio, cus.return_rank, cus.currency_rank FROM (SELECT "
     "item, return_ratio, currency_ratio, RANK() OVER (ORDER BY return_ratio) AS return_rank, "
     "RANK() OVER (ORDER BY currency_ratio) AS currency_rank FROM (SELECT c.c_nationkey AS "
     "item, (CAST(CAST(SUM(COALESCE(o.o_shippriority, 0)) AS DECIMAL(15,4)) AS DOUBLE) / "
     "CAST(CAST(SUM(COALESCE(o.o_shippriority, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS "
     "return_ratio, (CAST(CAST(SUM(COALESCE(o.o_totalprice, 0)) AS DECIMAL(15,4)) AS DOUBLE) / "
     "CAST(CAST(SUM(COALESCE(c.c_acctbal, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS currency_ratio "
     "FROM customer AS c LEFT OUTER JOIN orders AS o ON (c.c_custkey = o.o_custkey AND "
     "o.o_orderpriority = '1-URGENT') WHERE c.c_acctbal > 0 GROUP BY c.c_nationkey) AS in_cus) "
     "AS cus WHERE (cus.return_rank <= 10 OR cus.currency_rank <= 10)) ORDER BY 1, 4, 5, 2",
     "Results (45 rows):\n"
     "+----------+------+--------------------+-------------+---------------+\n"
     "| channel  | item | return_ratio       | return_rank | currency_rank |\n"
     "+----------+------+--------------------+-------------+---------------+\n"
     "| customer | 15   | 0.0                | 1           | 1             |\n"
     "| customer | 18   | 0.0                | 1           | 2             |\n"
     "| customer | 20   | 0.0                | 1           | 3             |\n"
     "| customer | 22   | 0.0                | 1           | 4             |\n"
     "| customer | 1    | 0.0                | 1           | 5             |\n"
     "| customer | 9    | 0.0                | 1           | 6             |\n"
     "| customer | 16   | 0.0                | 1           | 7             |\n"
     "| customer | 14   | 0.0                | 1           | 8             |\n"
     "| customer | 12   | 0.0                | 1           | 9             |\n"
     "| customer | 7    | 0.0                | 1           | 10            |\n"
     "| customer | 11   | 0.0                | 1           | 11            |\n"
     "| customer | 3    | 0.0                | 1           | 12            |\n"
     "| customer | 8    | 0.0                | 1           | 13            |\n"
     "| customer | 17   | 0.0                | 1           | 14            |\n"
     "| customer | 6    | 0.0                | 1           | 15            |\n"
     "| customer | 2    | 0.0                | 1           | 16            |\n"
     "| customer | 4    | 0.0                | 1           | 17            |\n"
     "| customer | 13   | 0.0                | 1           | 18            |\n"
     "| customer | 19   | 0.0                | 1           | 19            |\n"
     "| customer | 10   | 0.0                | 1           | 20            |\n"
     "| customer | 21   | 0.0                | 1           | 21            |\n"
     "| customer | 24   | 0.0                | 1           | 22            |\n"
     "| customer | 5    | 0.0                | 1           | 23            |\n"
     "| customer | 23   | 0.0                | 1           | 24            |\n"
     "| customer | 0    | 0.0                | 1           | 25            |\n"
     "| supplier | 20   | 0.0                | 1           | 22            |\n"
     "| supplier | 23   | 0.0                | 1           | 23            |\n"
     "| supplier | 2    | 0.0                | 1           | 24            |\n"
     "| supplier | 6    | 0.0                | 1           | 25            |\n"
     "| supplier | 3    | 0.3333333333333333 | 5           | 19            |\n"
     "| supplier | 24   | 0.625              | 6           | 21            |\n"
     "| supplier | 19   | 0.8                | 7           | 18            |\n"
     "| supplier | 4    | 0.8125             | 8           | 14            |\n"
     "| supplier | 8    | 0.8181818181818182 | 9           | 20            |\n"
     "| supplier | 22   | 0.8333333333333334 | 10          | 11            |\n"
     "| supplier | 17   | 0.9                | 12          | 8             |\n"
     "| supplier | 16   | 0.90625            | 13          | 10            |\n"
     "| supplier | 18   | 0.95               | 15          | 9             |\n"
     "| supplier | 14   | 0.9607843137254902 | 19          | 5             |\n"
     "| supplier | 12   | 0.9782608695652174 | 20          | 7             |\n"
     "| supplier | 21   | 0.9803921568627451 | 21          | 6             |\n"
     "| supplier | 13   | 1.0                | 22          | 1             |\n"
     "| supplier | 10   | 1.0                | 22          | 2             |\n"
     "| supplier | 11   | 1.0                | 22          | 3             |\n"
     "| supplier | 5    | 1.0                | 22          | 4             |\n"
     "+----------+------+--------------------+-------------+---------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F22a: outside the lineage or the exact range the ranks fail loudly: a ROW_NUMBER over a DECIMAL
 * SUM is refused by gqe-cli (a RANK over it is F28a, ExecutesRanksOverRollups); a SUM beyond the
 * precision of its DECIMAL cast fails on the GPU as DuckDB's CAST fails, and a group beyond the
 * static count limit of the exact sum fails before that check (fail closed); a NaN (0 / 0) or -0.0
 * (0 / negative) quotient fails the ordered window's check (DuckDB orders NaN last and -0.0 as
 * 0.0).
 */
TEST_F(QepFlightSqlTpchTest, RejectsDecimalRanksOutsideTheLineage)
{
  scoped_f22_manifest const manifest;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::array<rejected_case, 5> cases{{
    {"SELECT k, row_number() OVER (ORDER BY s DESC) AS r FROM (SELECT c_nationkey AS k, "
     "sum(c_acctbal) AS s FROM customer GROUP BY c_nationkey) AS t",
     "GQE supports ordered windows only"},
    // the range check of the cast (DuckDB: "Casting value 32617461.45 to type DECIMAL(15,9)
    // failed"); at most 244 values per group
    {"SELECT x, rank() OVER (ORDER BY x) AS r FROM (SELECT o_orderstatus, CAST(CAST(SUM("
     "o_totalprice) AS DECIMAL(15,9)) AS DOUBLE) AS x FROM orders WHERE o_orderkey < 2000 GROUP BY "
     "o_orderstatus) AS t",
     "outside the precision of a DECIMAL cast"},
    // the static count limit of an exact sum: (2^62 - 1) / (10^15 - 1) = 4611 values of a
    // DECIMAL(15,2) source per group; the F group has 7333
    {"SELECT x, rank() OVER (ORDER BY x) AS r FROM (SELECT o_orderstatus, CAST(CAST(SUM("
     "o_totalprice) AS DECIMAL(15,9)) AS DOUBLE) AS x FROM orders GROUP BY o_orderstatus) AS t",
     "more than 4611 values in a group"},
    {"SELECT k, x, rank() OVER (ORDER BY x) AS r FROM (SELECT c.c_nationkey AS k, CAST(CAST(SUM("
     "COALESCE(o.o_shippriority, 0)) AS DECIMAL(15,4)) AS DOUBLE) / CAST(CAST(SUM(COALESCE("
     "o.o_shippriority, 0)) AS DECIMAL(15,4)) AS DOUBLE) AS x FROM customer AS c LEFT OUTER JOIN "
     "orders AS o ON (c.c_custkey = o.o_custkey) GROUP BY c.c_nationkey) AS t",
     "holds a NaN, an infinity or -0.0"},
    {"SELECT k, x, rank() OVER (ORDER BY x) AS r FROM (SELECT c.c_nationkey AS k, CAST(CAST(SUM("
     "COALESCE(o.o_shippriority, 0)) AS DECIMAL(15,4)) AS DOUBLE) / CAST(CAST(SUM(c.c_acctbal) AS "
     "DECIMAL(15,4)) AS DOUBLE) AS x FROM customer AS c LEFT OUTER JOIN orders AS o ON "
     "(c.c_custkey "
     "= o.o_custkey) WHERE c.c_acctbal < 0 GROUP BY c.c_nationkey) AS t",
     "holds a NaN, an infinity or -0.0"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F28a (experiment/design/F28-RANK-GROUPING.md): RANK over the outputs of a ROLLUP (Prod-DS
 * query_11 and query_21), the fixture's F22 manifest. gqe-cli expands the ROLLUP into a UNION ALL
 * of plain aggregates (F12), projects GROUPING() as a BIGINT per branch (F13), and lowers each
 * branch's DECIMAL SUM to the checked SUM of its integers K: the RANK orders by K (a bare SUM) or
 * by the quotient of the exact unscaled sums, and a SUM output is K / 100 rounded once. The cases
 * hold a data NULL key next to the padding NULLs (the LEFT JOIN), tied sums (the UNION ALL) and a
 * bare SUM ranked outside grouping sets. The expected tables come from
 * test/resource/gqex_tpch_sf0.01/f28_rollup_rank_duckdb.py (DuckDB 1.5.6 over the DECIMAL(15,2)
 * columns).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRanksOverRollups)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 4> cases{{
    // f28_query11_shape
    {"SELECT sum(c_acctbal) AS total_sum, n_regionkey, c_mktsegment, grouping(n_regionkey) + "
     "grouping(c_mktsegment) AS lochierarchy, rank() OVER (PARTITION BY grouping(n_regionkey) + "
     "grouping(c_mktsegment), CASE WHEN grouping(c_mktsegment) = 0 THEN n_regionkey END ORDER BY "
     "sum(c_acctbal) DESC) AS rank_within_parent FROM customer LEFT JOIN nation ON c_nationkey = "
     "n_nationkey AND n_regionkey < 3 GROUP BY ROLLUP (n_regionkey, c_mktsegment) ORDER BY "
     "grouping(n_regionkey) + grouping(c_mktsegment) DESC, CASE WHEN grouping(n_regionkey) + "
     "grouping(c_mktsegment) = 0 THEN n_regionkey END, rank_within_parent, n_regionkey, "
     "c_mktsegment",
     "Results (25 rows):\n"
     "+------------+-------------+--------------+--------------+--------------------+\n"
     "| total_sum  | n_regionkey | c_mktsegment | lochierarchy | rank_within_parent |\n"
     "+------------+-------------+--------------+--------------+--------------------+\n"
     "| 6681865.59 |             |              | 2            | 1                  |\n"
     "| 2543395.24 |             |              | 1            | 1                  |\n"
     "| 1499764.89 | 2           |              | 1            | 2                  |\n"
     "| 1374136.54 | 0           |              | 1            | 3                  |\n"
     "| 1264568.92 | 1           |              | 1            | 4                  |\n"
     "| 384993.06  | 0           | BUILDING     | 0            | 1                  |\n"
     "| 273872.46  | 0           | FURNITURE    | 0            | 2                  |\n"
     "| 252625.25  | 0           | HOUSEHOLD    | 0            | 3                  |\n"
     "| 235689.1   | 0           | MACHINERY    | 0            | 4                  |\n"
     "| 226956.67  | 0           | AUTOMOBILE   | 0            | 5                  |\n"
     "| 311445.42  | 1           | BUILDING     | 0            | 1                  |\n"
     "| 275469.74  | 1           | MACHINERY    | 0            | 2                  |\n"
     "| 262374.28  | 1           | AUTOMOBILE   | 0            | 3                  |\n"
     "| 242787.64  | 1           | HOUSEHOLD    | 0            | 4                  |\n"
     "| 172491.84  | 1           | FURNITURE    | 0            | 5                  |\n"
     "| 366925.06  | 2           | AUTOMOBILE   | 0            | 1                  |\n"
     "| 320482.29  | 2           | MACHINERY    | 0            | 2                  |\n"
     "| 300184.88  | 2           | HOUSEHOLD    | 0            | 3                  |\n"
     "| 292201.5   | 2           | FURNITURE    | 0            | 4                  |\n"
     "| 219971.16  | 2           | BUILDING     | 0            | 5                  |\n"
     "| 539439.71  |             | AUTOMOBILE   | 0            | 1                  |\n"
     "| 528178.16  |             | BUILDING     | 0            | 2                  |\n"
     "| 526717.0   |             | FURNITURE    | 0            | 3                  |\n"
     "| 483742.89  |             | HOUSEHOLD    | 0            | 4                  |\n"
     "| 465317.48  |             | MACHINERY    | 0            | 5                  |\n"
     "+------------+-------------+--------------+--------------+--------------------+\n"},
    // f28_query21_shape
    {"SELECT CAST(SUM(s_acctbal) AS DOUBLE) / CAST(SUM(p_retailprice) AS DOUBLE) AS margin, "
     "p_mfgr, p_brand, grouping(p_mfgr) + grouping(p_brand) AS lochierarchy, rank() OVER "
     "(PARTITION BY grouping(p_mfgr) + grouping(p_brand), CASE WHEN grouping(p_brand) = 0 THEN "
     "p_mfgr END ORDER BY CAST(SUM(s_acctbal) AS DOUBLE) / CAST(SUM(p_retailprice) AS DOUBLE) ASC) "
     "AS rank_within_parent FROM part, supplier WHERE p_size = s_suppkey GROUP BY ROLLUP (p_mfgr, "
     "p_brand) ORDER BY grouping(p_mfgr) + grouping(p_brand) DESC, CASE WHEN grouping(p_mfgr) + "
     "grouping(p_brand) = 0 THEN p_mfgr END, rank_within_parent, p_mfgr, p_brand",
     "Results (31 rows):\n"
     "+--------------------+----------------+----------+--------------+--------------------+\n"
     "| margin             | p_mfgr         | p_brand  | lochierarchy | rank_within_parent |\n"
     "+--------------------+----------------+----------+--------------+--------------------+\n"
     "| 3.2564539348916384 |                |          | 2            | 1                  |\n"
     "| 3.1492694900173723 | Manufacturer#2 |          | 1            | 1                  |\n"
     "| 3.2020152124816033 | Manufacturer#1 |          | 1            | 2                  |\n"
     "| 3.2254462500088144 | Manufacturer#4 |          | 1            | 3                  |\n"
     "| 3.3456781195047087 | Manufacturer#5 |          | 1            | 4                  |\n"
     "| 3.350382576194916  | Manufacturer#3 |          | 1            | 5                  |\n"
     "| 2.7801792872677265 | Manufacturer#1 | Brand#13 | 0            | 1                  |\n"
     "| 3.0532271218395333 | Manufacturer#1 | Brand#15 | 0            | 2                  |\n"
     "| 3.0903873170709057 | Manufacturer#1 | Brand#11 | 0            | 3                  |\n"
     "| 3.2936141261008034 | Manufacturer#1 | Brand#12 | 0            | 4                  |\n"
     "| 3.8686474988845054 | Manufacturer#1 | Brand#14 | 0            | 5                  |\n"
     "| 2.8719865240669957 | Manufacturer#2 | Brand#24 | 0            | 1                  |\n"
     "| 2.890278758561407  | Manufacturer#2 | Brand#22 | 0            | 2                  |\n"
     "| 2.934210743587646  | Manufacturer#2 | Brand#23 | 0            | 3                  |\n"
     "| 3.4978887026872707 | Manufacturer#2 | Brand#21 | 0            | 4                  |\n"
     "| 3.5074760285508315 | Manufacturer#2 | Brand#25 | 0            | 5                  |\n"
     "| 2.9927265431856465 | Manufacturer#3 | Brand#34 | 0            | 1                  |\n"
     "| 3.126057240221889  | Manufacturer#3 | Brand#32 | 0            | 2                  |\n"
     "| 3.4427605987475784 | Manufacturer#3 | Brand#31 | 0            | 3                  |\n"
     "| 3.5640544075098104 | Manufacturer#3 | Brand#33 | 0            | 4                  |\n"
     "| 3.619563311054402  | Manufacturer#3 | Brand#35 | 0            | 5                  |\n"
     "| 3.0142311695770396 | Manufacturer#4 | Brand#41 | 0            | 1                  |\n"
     "| 3.084852315467842  | Manufacturer#4 | Brand#44 | 0            | 2                  |\n"
     "| 3.1689932974207022 | Manufacturer#4 | Brand#45 | 0            | 3                  |\n"
     "| 3.178529526770607  | Manufacturer#4 | Brand#42 | 0            | 4                  |\n"
     "| 3.6373427854473306 | Manufacturer#4 | Brand#43 | 0            | 5                  |\n"
     "| 3.0757144419027114 | Manufacturer#5 | Brand#55 | 0            | 1                  |\n"
     "| 3.208819074245396  | Manufacturer#5 | Brand#53 | 0            | 2                  |\n"
     "| 3.3741865231486234 | Manufacturer#5 | Brand#51 | 0            | 3                  |\n"
     "| 3.468226356908922  | Manufacturer#5 | Brand#54 | 0            | 4                  |\n"
     "| 3.558060945461656  | Manufacturer#5 | Brand#52 | 0            | 5                  |\n"
     "+--------------------+----------------+----------+--------------+--------------------+\n"},
    // f28_tied_sums
    {"SELECT sum(s_acctbal) AS s, r_name, s_nationkey, rank() OVER (PARTITION BY grouping(r_name) "
     "+ grouping(s_nationkey) ORDER BY sum(s_acctbal) DESC) AS r FROM supplier, region WHERE "
     "r_regionkey < 2 GROUP BY ROLLUP (r_name, s_nationkey) ORDER BY grouping(r_name) + "
     "grouping(s_nationkey), r, r_name, s_nationkey",
     "Results (53 rows):\n"
     "+----------+---------+-------------+----+\n"
     "| s        | r_name  | s_nationkey | r  |\n"
     "+----------+---------+-------------+----+\n"
     "| 41537.32 | AFRICA  | 24          | 1  |\n"
     "| 41537.32 | AMERICA | 24          | 1  |\n"
     "| 35862.54 | AFRICA  | 7           | 3  |\n"
     "| 35862.54 | AMERICA | 7           | 3  |\n"
     "| 24660.04 | AFRICA  | 16          | 5  |\n"
     "| 24660.04 | AMERICA | 16          | 5  |\n"
     "| 22998.28 | AFRICA  | 4           | 7  |\n"
     "| 22998.28 | AMERICA | 4           | 7  |\n"
     "| 22265.93 | AFRICA  | 9           | 9  |\n"
     "| 22265.93 | AMERICA | 9           | 9  |\n"
     "| 21960.06 | AFRICA  | 18          | 11 |\n"
     "| 21960.06 | AMERICA | 18          | 11 |\n"
     "| 18546.29 | AFRICA  | 21          | 13 |\n"
     "| 18546.29 | AMERICA | 21          | 13 |\n"
     "| 18469.28 | AFRICA  | 8           | 15 |\n"
     "| 18469.28 | AMERICA | 8           | 15 |\n"
     "| 17481.83 | AFRICA  | 22          | 17 |\n"
     "| 17481.83 | AMERICA | 22          | 17 |\n"
     "| 15893.91 | AFRICA  | 3           | 19 |\n"
     "| 15893.91 | AMERICA | 3           | 19 |\n"
     "| 15710.14 | AFRICA  | 6           | 21 |\n"
     "| 15710.14 | AMERICA | 6           | 21 |\n"
     "| 15649.74 | AFRICA  | 19          | 23 |\n"
     "| 15649.74 | AMERICA | 19          | 23 |\n"
     "| 15585.31 | AFRICA  | 14          | 25 |\n"
     "| 15585.31 | AMERICA | 14          | 25 |\n"
     "| 14110.66 | AFRICA  | 12          | 27 |\n"
     "| 14110.66 | AMERICA | 12          | 27 |\n"
     "| 13830.9  | AFRICA  | 15          | 29 |\n"
     "| 13830.9  | AMERICA | 15          | 29 |\n"
     "| 13138.88 | AFRICA  | 17          | 31 |\n"
     "| 13138.88 | AMERICA | 17          | 31 |\n"
     "| 12832.8  | AFRICA  | 23          | 33 |\n"
     "| 12832.8  | AMERICA | 23          | 33 |\n"
     "| 11836.64 | AFRICA  | 2           | 35 |\n"
     "| 11836.64 | AMERICA | 2           | 35 |\n"
     "| 11560.46 | AFRICA  | 1           | 37 |\n"
     "| 11560.46 | AMERICA | 1           | 37 |\n"
     "| 11296.19 | AFRICA  | 0           | 39 |\n"
     "| 11296.19 | AMERICA | 0           | 39 |\n"
     "| 10818.81 | AFRICA  | 5           | 41 |\n"
     "| 10818.81 | AMERICA | 5           | 41 |\n"
     "| 5539.68  | AFRICA  | 10          | 43 |\n"
     "| 5539.68  | AMERICA | 10          | 43 |\n"
     "| 4170.51  | AFRICA  | 20          | 45 |\n"
     "| 4170.51  | AMERICA | 20          | 45 |\n"
     "| 2802.29  | AFRICA  | 11          | 47 |\n"
     "| 2802.29  | AMERICA | 11          | 47 |\n"
     "| 2371.51  | AFRICA  | 13          | 49 |\n"
     "| 2371.51  | AMERICA | 13          | 49 |\n"
     "| 400930.0 | AFRICA  |             | 1  |\n"
     "| 400930.0 | AMERICA |             | 1  |\n"
     "| 801860.0 |         |             | 1  |\n"
     "+----------+---------+-------------+----+\n"},
    // f28_plain_sum
    {"SELECT k, rank() OVER (ORDER BY s DESC) AS r FROM (SELECT c_nationkey AS k, sum(c_acctbal) "
     "AS s FROM customer GROUP BY c_nationkey) AS t ORDER BY r, k",
     "Results (25 rows):\n"
     "+----+----+\n"
     "| k  | r  |\n"
     "+----+----+\n"
     "| 15 | 1  |\n"
     "| 20 | 2  |\n"
     "| 12 | 3  |\n"
     "| 9  | 4  |\n"
     "| 10 | 5  |\n"
     "| 18 | 6  |\n"
     "| 1  | 7  |\n"
     "| 16 | 8  |\n"
     "| 3  | 9  |\n"
     "| 8  | 10 |\n"
     "| 21 | 11 |\n"
     "| 4  | 12 |\n"
     "| 11 | 13 |\n"
     "| 22 | 14 |\n"
     "| 19 | 15 |\n"
     "| 0  | 16 |\n"
     "| 2  | 17 |\n"
     "| 14 | 18 |\n"
     "| 7  | 19 |\n"
     "| 17 | 20 |\n"
     "| 13 | 21 |\n"
     "| 23 | 22 |\n"
     "| 24 | 23 |\n"
     "| 5  | 24 |\n"
     "| 6  | 25 |\n"
     "+----+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F43b (experiment/design/F43-HARD-SINGLES.md): RANK over the SUM of a DECIMAL(7,2) times an
 * INTEGER (Prod-DS query_35's `sum(coalesce(ss_sales_price * ss_quantity, 0))`), the fixture's
 * F43b manifest (load_manifest_f43b.json: the F22 manifest with p_retailprice declared
 * DECIMAL(7,2); its values fit). gqe-cli sums the exact row integers K(p_retailprice) * p_size
 * (|K| < 10^7, the factor < 2^31: below 2^62 per row) and checks per group at run time that
 * N * max |K| stays below 2^62 (`gqe_decimal_checked_sum` over N - (2^62 - 1) / (max |K| + 1), at
 * most 0); the RANK, its filter and the final ORDER BY use K, the output is K / 100 rounded once.
 * The cases hold the ROLLUP's padding NULLs, NULL products under COALESCE (a LEFT join on the
 * keys; a LEFT join on a computed key: ExecutesComputedKeyLeftJoins), ties at 0
 * and both factor orders. The expected tables come from
 * test/resource/gqex_tpch_sf0.01/f43b_product_rank_duckdb.py (DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesProductSumRanks)
{
  scoped_f22_manifest const manifest("load_manifest_f43b.json");
  constexpr std::array<exact_case, 2> cases{{
    // f43b_query35_shape
    {"SELECT * FROM (SELECT p_mfgr, p_brand, sumsales, rank() OVER (PARTITION BY p_mfgr ORDER BY "
     "sumsales DESC) AS rk FROM (SELECT p_mfgr, p_brand, sum(coalesce(p_retailprice * p_size, 0)) "
     "AS sumsales FROM part GROUP BY ROLLUP (p_mfgr, p_brand)) AS dw1) AS dw2 WHERE rk <= 3 ORDER "
     "BY p_mfgr, p_brand, sumsales, rk",
     "Results (16 rows):\n"
     "+----------------+----------+-------------+----+\n"
     "| p_mfgr         | p_brand  | sumsales    | rk |\n"
     "+----------------+----------+-------------+----+\n"
     "| Manufacturer#1 | Brand#11 | 3139698.74  | 2  |\n"
     "| Manufacturer#1 | Brand#12 | 3000758.47  | 3  |\n"
     "| Manufacturer#1 |          | 14091407.75 | 1  |\n"
     "| Manufacturer#2 | Brand#24 | 2919159.44  | 3  |\n"
     "| Manufacturer#2 | Brand#25 | 2962672.62  | 2  |\n"
     "| Manufacturer#2 |          | 13870149.28 | 1  |\n"
     "| Manufacturer#3 | Brand#32 | 3148271.07  | 3  |\n"
     "| Manufacturer#3 | Brand#35 | 3148433.81  | 2  |\n"
     "| Manufacturer#3 |          | 15005934.95 | 1  |\n"
     "| Manufacturer#4 | Brand#43 | 3095289.15  | 2  |\n"
     "| Manufacturer#4 | Brand#45 | 2855501.07  | 3  |\n"
     "| Manufacturer#4 |          | 13784197.72 | 1  |\n"
     "| Manufacturer#5 | Brand#51 | 3190454.89  | 2  |\n"
     "| Manufacturer#5 | Brand#52 | 3006722.38  | 3  |\n"
     "| Manufacturer#5 |          | 14140357.27 | 1  |\n"
     "|                |          | 70892046.97 | 1  |\n"
     "+----------------+----------+-------------+----+\n"},
    // f43b_null_products
    {"SELECT n_name, sum(coalesce(p_size * p_retailprice, 0)) AS s, rank() OVER (ORDER BY "
     "sum(coalesce(p_size * p_retailprice, 0)) DESC) AS r FROM nation LEFT JOIN (SELECT p_partkey, "
     "p_size, p_retailprice FROM part WHERE p_size < 25) AS p ON p_partkey = n_nationkey GROUP BY "
     "n_name ORDER BY s DESC, n_name",
     "Results (25 rows):\n"
     "+----------------+----------+----+\n"
     "| n_name         | s        | r  |\n"
     "+----------------+----------+----+\n"
     "| CANADA         | 18963.0  | 1  |\n"
     "| UNITED STATES  | 18480.4  | 2  |\n"
     "| RUSSIA         | 17518.38 | 3  |\n"
     "| PERU           | 14672.16 | 4  |\n"
     "| ETHIOPIA       | 13575.0  | 5  |\n"
     "| EGYPT          | 12656.0  | 6  |\n"
     "| INDONESIA      | 10908.0  | 7  |\n"
     "| ARGENTINA      | 6307.0   | 8  |\n"
     "| FRANCE         | 3624.0   | 9  |\n"
     "| MOZAMBIQUE     | 1832.02  | 10 |\n"
     "| JORDAN         | 913.01   | 11 |\n"
     "| BRAZIL         | 902.0    | 12 |\n"
     "| ALGERIA        | 0.0      | 13 |\n"
     "| CHINA          | 0.0      | 13 |\n"
     "| GERMANY        | 0.0      | 13 |\n"
     "| INDIA          | 0.0      | 13 |\n"
     "| IRAN           | 0.0      | 13 |\n"
     "| IRAQ           | 0.0      | 13 |\n"
     "| JAPAN          | 0.0      | 13 |\n"
     "| KENYA          | 0.0      | 13 |\n"
     "| MOROCCO        | 0.0      | 13 |\n"
     "| ROMANIA        | 0.0      | 13 |\n"
     "| SAUDI ARABIA   | 0.0      | 13 |\n"
     "| UNITED KINGDOM | 0.0      | 13 |\n"
     "| VIETNAM        | 0.0      | 13 |\n"
     "+----------------+----------+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * b093: build-093 ran the plain computed-key LEFT join of RejectsComputedKeyLeftJoins on
 * legacy_task_graph (that test did not select its backend), which evaluates the computed key as
 * a join key and returned DuckDB 1.5.6's rows (f43b_product_rank_duckdb.py, LEGACY_CASES). The
 * rows are checked here on legacy_task_graph. Since F27e gqe-cli projects the computed key below
 * the join (crate::join_keys), and qep_task_graph executes both former RejectsComputedKeyLeftJoins
 * queries (ExecutesComputedKeyLeftJoins).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesComputedKeyLeftJoinsOnTheLegacyBackend)
{
  scoped_f22_manifest const manifest("load_manifest_f43b.json");
  constexpr std::array<exact_case, 1> cases{{
    // b093_computed_key_left_join
    {"SELECT n_name, p_size FROM nation LEFT JOIN part ON p_partkey = n_nationkey + 1990 ORDER BY "
     "n_name",
     "Results (25 rows):\n"
     "+----------------+--------+\n"
     "| n_name         | p_size |\n"
     "+----------------+--------+\n"
     "| ALGERIA        | 31     |\n"
     "| ARGENTINA      | 47     |\n"
     "| BRAZIL         | 14     |\n"
     "| CANADA         | 4      |\n"
     "| CHINA          |        |\n"
     "| EGYPT          | 36     |\n"
     "| ETHIOPIA       | 31     |\n"
     "| FRANCE         | 22     |\n"
     "| GERMANY        | 15     |\n"
     "| INDIA          | 37     |\n"
     "| INDONESIA      | 35     |\n"
     "| IRAN           | 46     |\n"
     "| IRAQ           |        |\n"
     "| JAPAN          |        |\n"
     "| JORDAN         |        |\n"
     "| KENYA          |        |\n"
     "| MOROCCO        |        |\n"
     "| MOZAMBIQUE     |        |\n"
     "| PERU           |        |\n"
     "| ROMANIA        |        |\n"
     "| RUSSIA         |        |\n"
     "| SAUDI ARABIA   |        |\n"
     "| UNITED KINGDOM |        |\n"
     "| UNITED STATES  |        |\n"
     "| VIETNAM        |        |\n"
     "+----------------+--------+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::legacy_task_graph);
}

/**
 * F31 (experiment/design/F31-SUM-MINUS-WINDOW-AVG.md): `sum_sales - avg_monthly_sales`, a DECIMAL
 * SUM minus the partition-only window AVG of such SUMs (Prod-DS query_42, query_56, query_70), as a
 * sort key and in the filter `CASE WHEN avg <> 0 (avg > 0) THEN CAST(ABS(sum - avg) AS DOUBLE) /
 * CAST(avg AS DOUBLE) ELSE NULL END > 0.1`, the fixture's F22 manifest. gqe-cli lowers each SUM to
 * the checked SUM of its integers K and the window AVG to the AVG of the exact sum of the K over
 * the partition's non-NULL sums: the difference is RN(K / 100) minus DuckDB's x87 quotient, bit for
 * bit. The script checks that this exact form reproduces DuckDB's bits in every row, and counts the
 * keys that FLOAT64 sums and a FLOAT64 mean would change (31, 31 and 5; at least one asserted): the
 * expected tables check the exact arithmetic and IEEE rounding of the build (no fast math). The
 * ratios of the two forms differ by a few ulps, below the 15 significant digits of a threshold
 * literal that GQE accepts, so no filter boundary is tested here (gqe-cli's window_avg.rs tests two
 * on its own rows). The third case holds NULL group sums (nations without customers) and an
 * all-NULL partition (region 4): a NULL AVG and NULL keys, sorted last. The query_42 shape outputs
 * the neighbours' segments instead of their sums: those SUMs are outside the F31 lineage and stay
 * FLOAT64. The thresholds are written `CAST(.. AS DOUBLE)`: gqe-cli's client parses `0.1` as a
 * DECIMAL, and DataFusion would compare the DOUBLE ratio as `CAST(.. AS DECIMAL(30,15))`, which GQE
 * refuses; DuckDB compares with the DOUBLE of the literal either way (the campaign's batch client,
 * which plans Prod-DS, parses `0.1` as a DOUBLE: the same plan as the written cast). The expected
 * tables come from test/resource/gqex_tpch_sf0.01/f31_sum_minus_window_avg_duckdb.py (DuckDB 1.5.6
 * over the DECIMAL(15,2) columns).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSumMinusWindowAvg)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 3> cases{{
    // f31_query56_shape (31 keys differ in FLOAT64)
    {"SELECT c_nationkey, c_mktsegment, sum_sales, avg_monthly_sales, sum_sales - "
     "avg_monthly_sales AS d FROM (SELECT c_nationkey, c_mktsegment, SUM(c_acctbal) AS sum_sales, "
     "AVG(SUM(c_acctbal)) OVER (PARTITION BY c_nationkey) AS avg_monthly_sales FROM customer GROUP "
     "BY c_nationkey, c_mktsegment) AS tmp1 WHERE CASE WHEN (avg_monthly_sales <> 0) THEN "
     "(CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE)) "
     "ELSE NULL END > CAST(0.1 AS DOUBLE) ORDER BY sum_sales - avg_monthly_sales, c_nationkey, "
     "c_mktsegment",
     "Results (97 rows):\n"
     "+-------------+--------------+-----------+-------------------+---------------------+\n"
     "| c_nationkey | c_mktsegment | sum_sales | avg_monthly_sales | d                   |\n"
     "+-------------+--------------+-----------+-------------------+---------------------+\n"
     "| 1           | HOUSEHOLD    | 15997.69  | 57240.668         | -41242.977999999996 |\n"
     "| 20          | AUTOMOBILE   | 36814.13  | 73642.272         | -36828.142          |\n"
     "| 22          | MACHINERY    | 15013.74  | 50994.184         | -35980.444          |\n"
     "| 8           | BUILDING     | 20468.18  | 54800.364         | -34332.184          |\n"
     "| 3           | FURNITURE    | 23112.84  | 56802.398         | -33689.558000000005 |\n"
     "| 10          | HOUSEHOLD    | 30565.05  | 60577.274         | -30012.224          |\n"
     "| 16          | FURNITURE    | 29576.1   | 56851.61          | -27275.510000000002 |\n"
     "| 4           | BUILDING     | 27728.93  | 54496.028         | -26767.097999999998 |\n"
     "| 2           | FURNITURE    | 23004.41  | 49440.054         | -26435.643999999997 |\n"
     "| 24          | AUTOMOBILE   | 16535.51  | 41256.344         | -24720.834          |\n"
     "| 18          | HOUSEHOLD    | 34134.46  | 58372.61          | -24238.15           |\n"
     "| 13          | MACHINERY    | 23495.04  | 45208.796         | -21713.756          |\n"
     "| 6           | FURNITURE    | 7126.12   | 28132.64          | -21006.52           |\n"
     "| 18          | BUILDING     | 38851.78  | 58372.61          | -19520.83           |\n"
     "| 15          | AUTOMOBILE   | 59818.48  | 78976.366         | -19157.88599999999  |\n"
     "| 11          | FURNITURE    | 34709.93  | 53512.61          | -18802.68           |\n"
     "| 12          | AUTOMOBILE   | 47773.1   | 66497.016         | -18723.916000000005 |\n"
     "| 19          | HOUSEHOLD    | 32321.06  | 50445.264         | -18124.204          |\n"
     "| 5           | MACHINERY    | 22501.59  | 40352.194         | -17850.604000000003 |\n"
     "| 0           | MACHINERY    | 32622.2   | 49636.038         | -17013.838          |\n"
     "| 12          | FURNITURE    | 50419.77  | 66497.016         | -16077.246000000006 |\n"
     "| 7           | MACHINERY    | 33290.23  | 48793.132         | -15502.901999999995 |\n"
     "| 17          | HOUSEHOLD    | 33835.06  | 48174.32          | -14339.260000000002 |\n"
     "| 12          | BUILDING     | 52704.42  | 66497.016         | -13792.596000000005 |\n"
     "| 21          | MACHINERY    | 41008.25  | 54660.362         | -13652.112000000001 |\n"
     "| 15          | MACHINERY    | 65794.76  | 78976.366         | -13181.606          |\n"
     "| 14          | MACHINERY    | 36189.6   | 49011.1           | -12821.5            |\n"
     "| 19          | MACHINERY    | 38070.56  | 50445.264         | -12374.704000000005 |\n"
     "| 16          | HOUSEHOLD    | 44722.42  | 56851.61          | -12129.190000000002 |\n"
     "| 0           | AUTOMOBILE   | 38266.45  | 49636.038         | -11369.588000000003 |\n"
     "| 17          | AUTOMOBILE   | 37023.07  | 48174.32          | -11151.25           |\n"
     "| 5           | AUTOMOBILE   | 29226.01  | 40352.194         | -11126.184000000005 |\n"
     "| 6           | HOUSEHOLD    | 17008.0   | 28132.64          | -11124.64           |\n"
     "| 15          | FURNITURE    | 69149.6   | 78976.366         | -9826.765999999989  |\n"
     "| 18          | MACHINERY    | 48729.58  | 58372.61          | -9643.029999999999  |\n"
     "| 13          | AUTOMOBILE   | 35634.18  | 45208.796         | -9574.616000000002  |\n"
     "| 8           | MACHINERY    | 45307.5   | 54800.364         | -9492.864000000001  |\n"
     "| 23          | HOUSEHOLD    | 33833.45  | 42876.848         | -9043.398000000001  |\n"
     "| 24          | FURNITURE    | 32652.33  | 41256.344         | -8604.013999999996  |\n"
     "| 1           | FURNITURE    | 48772.01  | 57240.668         | -8468.657999999996  |\n"
     "| 5           | FURNITURE    | 31919.14  | 40352.194         | -8433.054000000004  |\n"
     "| 2           | MACHINERY    | 41457.8   | 49440.054         | -7982.2539999999935 |\n"
     "| 9           | BUILDING     | 57901.4   | 65622.626         | -7721.226000000002  |\n"
     "| 10          | BUILDING     | 53513.93  | 60577.274         | -7063.343999999997  |\n"
     "| 7           | FURNITURE    | 41781.76  | 48793.132         | -7011.371999999996  |\n"
     "| 4           | HOUSEHOLD    | 47632.92  | 54496.028         | -6863.108           |\n"
     "| 11          | HOUSEHOLD    | 47262.61  | 53512.61          | -6250.0             |\n"
     "| 2           | BUILDING     | 43284.16  | 49440.054         | -6155.893999999993  |\n"
     "| 3           | BUILDING     | 51065.07  | 56802.398         | -5737.328000000001  |\n"
     "| 19          | BUILDING     | 45327.12  | 50445.264         | -5118.144           |\n"
     "| 7           | HOUSEHOLD    | 54255.23  | 48793.132         | 5462.098000000005   |\n"
     "| 22          | HOUSEHOLD    | 56683.87  | 50994.184         | 5689.6860000000015  |\n"
     "| 11          | BUILDING     | 59266.78  | 53512.61          | 5754.169999999998   |\n"
     "| 22          | FURNITURE    | 56774.32  | 50994.184         | 5780.135999999999   |\n"
     "| 10          | MACHINERY    | 66913.3   | 60577.274         | 6336.026000000005   |\n"
     "| 6           | AUTOMOBILE   | 35044.17  | 28132.64          | 6911.529999999999   |\n"
     "| 0           | BUILDING     | 56685.62  | 49636.038         | 7049.582000000002   |\n"
     "| 6           | BUILDING     | 35688.72  | 28132.64          | 7556.080000000002   |\n"
     "| 8           | FURNITURE    | 63744.1   | 54800.364         | 8943.735999999997   |\n"
     "| 4           | AUTOMOBILE   | 63671.05  | 54496.028         | 9175.022000000004   |\n"
     "| 20          | FURNITURE    | 83150.59  | 73642.272         | 9508.318            |\n"
     "| 12          | HOUSEHOLD    | 76098.27  | 66497.016         | 9601.254            |\n"
     "| 3           | HOUSEHOLD    | 66421.58  | 56802.398         | 9619.182            |\n"
     "| 13          | BUILDING     | 55714.87  | 45208.796         | 10506.074           |\n"
     "| 22          | AUTOMOBILE   | 62328.83  | 50994.184         | 11334.646           |\n"
     "| 4           | FURNITURE    | 66418.29  | 54496.028         | 11922.261999999995  |\n"
     "| 1           | AUTOMOBILE   | 69411.16  | 57240.668         | 12170.492000000006  |\n"
     "| 1           | MACHINERY    | 69508.33  | 57240.668         | 12267.662000000004  |\n"
     "| 4           | MACHINERY    | 67028.95  | 54496.028         | 12532.921999999999  |\n"
     "| 21          | AUTOMOBILE   | 67795.06  | 54660.362         | 13134.697999999997  |\n"
     "| 22          | BUILDING     | 64170.16  | 50994.184         | 13175.976000000002  |\n"
     "| 24          | MACHINERY    | 55420.33  | 41256.344         | 14163.986000000004  |\n"
     "| 9           | MACHINERY    | 79947.44  | 65622.626         | 14324.813999999998  |\n"
     "| 10          | FURNITURE    | 75722.12  | 60577.274         | 15144.845999999998  |\n"
     "| 7           | AUTOMOBILE   | 63943.84  | 48793.132         | 15150.707999999999  |\n"
     "| 10          | AUTOMOBILE   | 76171.97  | 60577.274         | 15594.696000000004  |\n"
     "| 8           | HOUSEHOLD    | 70803.19  | 54800.364         | 16002.826000000001  |\n"
     "| 11          | AUTOMOBILE   | 70720.06  | 53512.61          | 17207.449999999997  |\n"
     "| 6           | MACHINERY    | 45796.19  | 28132.64          | 17663.550000000003  |\n"
     "| 8           | AUTOMOBILE   | 73678.85  | 54800.364         | 18878.486000000004  |\n"
     "| 23          | BUILDING     | 61802.89  | 42876.848         | 18926.042           |\n"
     "| 16          | BUILDING     | 75951.27  | 56851.61          | 19099.660000000003  |\n"
     "| 24          | BUILDING     | 60504.2   | 41256.344         | 19247.856           |\n"
     "| 0           | FURNITURE    | 68935.24  | 49636.038         | 19299.202000000005  |\n"
     "| 20          | HOUSEHOLD    | 94303.47  | 73642.272         | 20661.198000000004  |\n"
     "| 16          | MACHINERY    | 78580.95  | 56851.61          | 21729.339999999997  |\n"
     "| 13          | HOUSEHOLD    | 69877.23  | 45208.796         | 24668.433999999994  |\n"
     "| 1           | BUILDING     | 82514.15  | 57240.668         | 25273.481999999996  |\n"
     "| 14          | FURNITURE    | 74292.38  | 49011.1           | 25281.280000000006  |\n"
     "| 17          | BUILDING     | 74077.84  | 48174.32          | 25903.519999999997  |\n"
     "| 3           | AUTOMOBILE   | 85314.6   | 56802.398         | 28512.202000000005  |\n"
     "| 19          | FURNITURE    | 81052.56  | 50445.264         | 30607.295999999995  |\n"
     "| 2           | HOUSEHOLD    | 85363.96  | 49440.054         | 35923.90600000001   |\n"
     "| 12          | MACHINERY    | 105489.52 | 66497.016         | 38992.504           |\n"
     "| 5           | BUILDING     | 80738.13  | 40352.194         | 40385.936           |\n"
     "| 15          | BUILDING     | 127428.48 | 78976.366         | 48452.114           |\n"
     "| 18          | AUTOMOBILE   | 111013.39 | 58372.61          | 52640.78            |\n"
     "+-------------+--------------+-----------+-------------------+---------------------+\n"},
    // f31_query42_shape (31 keys differ in FLOAT64)
    {"WITH v1 AS (SELECT c_nationkey, c_mktsegment, SUM(c_acctbal) AS sum_sales, "
     "AVG(SUM(c_acctbal)) OVER (PARTITION BY c_nationkey) AS avg_monthly_sales, RANK() OVER "
     "(PARTITION BY c_nationkey ORDER BY c_mktsegment) AS rn FROM customer GROUP BY c_nationkey, "
     "c_mktsegment), v2 AS (SELECT v1.c_nationkey, v1.c_mktsegment, v1.avg_monthly_sales, "
     "v1.sum_sales, v1_lag.c_mktsegment AS pseg, v1_lead.c_mktsegment AS nseg FROM v1, v1 AS "
     "v1_lag, v1 AS v1_lead WHERE v1.c_nationkey = v1_lag.c_nationkey AND v1.c_nationkey = "
     "v1_lead.c_nationkey AND v1.rn = v1_lag.rn + 1 AND v1.rn = v1_lead.rn - 1) SELECT * FROM v2 "
     "WHERE avg_monthly_sales > 0 AND CASE WHEN avg_monthly_sales > 0 THEN CAST(ABS(sum_sales - "
     "avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE) ELSE NULL END > CAST(0.1 "
     "AS DOUBLE) ORDER BY sum_sales - avg_monthly_sales, avg_monthly_sales, c_nationkey, "
     "c_mktsegment",
     "Results (58 rows):\n"
     "+-------------+--------------+-------------------+-----------+------------+-----------+\n"
     "| c_nationkey | c_mktsegment | avg_monthly_sales | sum_sales | pseg       | nseg      |\n"
     "+-------------+--------------+-------------------+-----------+------------+-----------+\n"
     "| 1           | HOUSEHOLD    | 57240.668         | 15997.69  | FURNITURE  | MACHINERY |\n"
     "| 8           | BUILDING     | 54800.364         | 20468.18  | AUTOMOBILE | FURNITURE |\n"
     "| 3           | FURNITURE    | 56802.398         | 23112.84  | BUILDING   | HOUSEHOLD |\n"
     "| 10          | HOUSEHOLD    | 60577.274         | 30565.05  | FURNITURE  | MACHINERY |\n"
     "| 16          | FURNITURE    | 56851.61          | 29576.1   | BUILDING   | HOUSEHOLD |\n"
     "| 4           | BUILDING     | 54496.028         | 27728.93  | AUTOMOBILE | FURNITURE |\n"
     "| 2           | FURNITURE    | 49440.054         | 23004.41  | BUILDING   | HOUSEHOLD |\n"
     "| 18          | HOUSEHOLD    | 58372.61          | 34134.46  | FURNITURE  | MACHINERY |\n"
     "| 6           | FURNITURE    | 28132.64          | 7126.12   | BUILDING   | HOUSEHOLD |\n"
     "| 18          | BUILDING     | 58372.61          | 38851.78  | AUTOMOBILE | FURNITURE |\n"
     "| 11          | FURNITURE    | 53512.61          | 34709.93  | BUILDING   | HOUSEHOLD |\n"
     "| 19          | HOUSEHOLD    | 50445.264         | 32321.06  | FURNITURE  | MACHINERY |\n"
     "| 12          | FURNITURE    | 66497.016         | 50419.77  | BUILDING   | HOUSEHOLD |\n"
     "| 17          | HOUSEHOLD    | 48174.32          | 33835.06  | FURNITURE  | MACHINERY |\n"
     "| 12          | BUILDING     | 66497.016         | 52704.42  | AUTOMOBILE | FURNITURE |\n"
     "| 16          | HOUSEHOLD    | 56851.61          | 44722.42  | FURNITURE  | MACHINERY |\n"
     "| 6           | HOUSEHOLD    | 28132.64          | 17008.0   | FURNITURE  | MACHINERY |\n"
     "| 15          | FURNITURE    | 78976.366         | 69149.6   | BUILDING   | HOUSEHOLD |\n"
     "| 23          | HOUSEHOLD    | 42876.848         | 33833.45  | FURNITURE  | MACHINERY |\n"
     "| 24          | FURNITURE    | 41256.344         | 32652.33  | BUILDING   | HOUSEHOLD |\n"
     "| 1           | FURNITURE    | 57240.668         | 48772.01  | BUILDING   | HOUSEHOLD |\n"
     "| 5           | FURNITURE    | 40352.194         | 31919.14  | BUILDING   | HOUSEHOLD |\n"
     "| 9           | BUILDING     | 65622.626         | 57901.4   | AUTOMOBILE | FURNITURE |\n"
     "| 10          | BUILDING     | 60577.274         | 53513.93  | AUTOMOBILE | FURNITURE |\n"
     "| 7           | FURNITURE    | 48793.132         | 41781.76  | BUILDING   | HOUSEHOLD |\n"
     "| 4           | HOUSEHOLD    | 54496.028         | 47632.92  | FURNITURE  | MACHINERY |\n"
     "| 11          | HOUSEHOLD    | 53512.61          | 47262.61  | FURNITURE  | MACHINERY |\n"
     "| 2           | BUILDING     | 49440.054         | 43284.16  | AUTOMOBILE | FURNITURE |\n"
     "| 3           | BUILDING     | 56802.398         | 51065.07  | AUTOMOBILE | FURNITURE |\n"
     "| 19          | BUILDING     | 50445.264         | 45327.12  | AUTOMOBILE | FURNITURE |\n"
     "| 7           | HOUSEHOLD    | 48793.132         | 54255.23  | FURNITURE  | MACHINERY |\n"
     "| 22          | HOUSEHOLD    | 50994.184         | 56683.87  | FURNITURE  | MACHINERY |\n"
     "| 11          | BUILDING     | 53512.61          | 59266.78  | AUTOMOBILE | FURNITURE |\n"
     "| 22          | FURNITURE    | 50994.184         | 56774.32  | BUILDING   | HOUSEHOLD |\n"
     "| 0           | BUILDING     | 49636.038         | 56685.62  | AUTOMOBILE | FURNITURE |\n"
     "| 6           | BUILDING     | 28132.64          | 35688.72  | AUTOMOBILE | FURNITURE |\n"
     "| 8           | FURNITURE    | 54800.364         | 63744.1   | BUILDING   | HOUSEHOLD |\n"
     "| 20          | FURNITURE    | 73642.272         | 83150.59  | BUILDING   | HOUSEHOLD |\n"
     "| 12          | HOUSEHOLD    | 66497.016         | 76098.27  | FURNITURE  | MACHINERY |\n"
     "| 3           | HOUSEHOLD    | 56802.398         | 66421.58  | FURNITURE  | MACHINERY |\n"
     "| 13          | BUILDING     | 45208.796         | 55714.87  | AUTOMOBILE | FURNITURE |\n"
     "| 4           | FURNITURE    | 54496.028         | 66418.29  | BUILDING   | HOUSEHOLD |\n"
     "| 22          | BUILDING     | 50994.184         | 64170.16  | AUTOMOBILE | FURNITURE |\n"
     "| 10          | FURNITURE    | 60577.274         | 75722.12  | BUILDING   | HOUSEHOLD |\n"
     "| 8           | HOUSEHOLD    | 54800.364         | 70803.19  | FURNITURE  | MACHINERY |\n"
     "| 23          | BUILDING     | 42876.848         | 61802.89  | AUTOMOBILE | FURNITURE |\n"
     "| 16          | BUILDING     | 56851.61          | 75951.27  | AUTOMOBILE | FURNITURE |\n"
     "| 24          | BUILDING     | 41256.344         | 60504.2   | AUTOMOBILE | FURNITURE |\n"
     "| 0           | FURNITURE    | 49636.038         | 68935.24  | BUILDING   | HOUSEHOLD |\n"
     "| 20          | HOUSEHOLD    | 73642.272         | 94303.47  | FURNITURE  | MACHINERY |\n"
     "| 13          | HOUSEHOLD    | 45208.796         | 69877.23  | FURNITURE  | MACHINERY |\n"
     "| 1           | BUILDING     | 57240.668         | 82514.15  | AUTOMOBILE | FURNITURE |\n"
     "| 14          | FURNITURE    | 49011.1           | 74292.38  | BUILDING   | HOUSEHOLD |\n"
     "| 17          | BUILDING     | 48174.32          | 74077.84  | AUTOMOBILE | FURNITURE |\n"
     "| 19          | FURNITURE    | 50445.264         | 81052.56  | BUILDING   | HOUSEHOLD |\n"
     "| 2           | HOUSEHOLD    | 49440.054         | 85363.96  | FURNITURE  | MACHINERY |\n"
     "| 5           | BUILDING     | 40352.194         | 80738.13  | AUTOMOBILE | FURNITURE |\n"
     "| 15          | BUILDING     | 78976.366         | 127428.48 | AUTOMOBILE | FURNITURE |\n"
     "+-------------+--------------+-------------------+-----------+------------+-----------+\n"},
    // f31_null_partition (5 keys differ in FLOAT64)
    {"SELECT n_regionkey, n_nationkey, sum_sales - avg_monthly_sales AS d, avg_monthly_sales FROM "
     "(SELECT n_regionkey, n_nationkey, SUM(c_acctbal) AS sum_sales, AVG(SUM(c_acctbal)) OVER "
     "(PARTITION BY n_regionkey) AS avg_monthly_sales FROM nation LEFT JOIN customer ON "
     "c_nationkey = n_nationkey AND c_nationkey NOT IN (4, 10, 11, 13, 20) AND c_nationkey <> 7 "
     "GROUP BY n_regionkey, n_nationkey) AS t ORDER BY sum_sales - avg_monthly_sales, n_nationkey",
     "Results (25 rows):\n"
     "+-------------+-------------+---------------------+-------------------+\n"
     "| n_regionkey | n_nationkey | d                   | avg_monthly_sales |\n"
     "+-------------+-------------+---------------------+-------------------+\n"
     "| 3           | 6           | -74897.97           | 215561.17         |\n"
     "| 0           | 5           | -73066.33800000002  | 274827.308        |\n"
     "| 1           | 24          | -46632.06400000001  | 252913.784        |\n"
     "| 0           | 14          | -29771.80800000002  | 274827.308        |\n"
     "| 2           | 21          | -26651.168000000005 | 299952.978        |\n"
     "| 0           | 0           | -26647.118000000017 | 274827.308        |\n"
     "| 2           | 8           | -25951.157999999996 | 299952.978        |\n"
     "| 1           | 17          | -12042.184000000008 | 252913.784        |\n"
     "| 2           | 18          | -8089.928000000014  | 299952.978        |\n"
     "| 1           | 2           | -5713.514000000025  | 252913.784        |\n"
     "| 3           | 23          | -1176.9300000000221 | 215561.17         |\n"
     "| 0           | 16          | 9430.74199999997    | 274827.308        |\n"
     "| 2           | 9           | 28160.152000000002  | 299952.978        |\n"
     "| 1           | 3           | 31098.205999999976  | 252913.784        |\n"
     "| 2           | 12          | 32532.102000000014  | 299952.978        |\n"
     "| 1           | 1           | 33289.55600000001   | 252913.784        |\n"
     "| 3           | 19          | 36665.149999999994  | 215561.17         |\n"
     "| 3           | 22          | 39409.75            | 215561.17         |\n"
     "| 0           | 15          | 120054.522          | 274827.308        |\n"
     "| 4           | 4           |                     |                   |\n"
     "| 3           | 7           |                     | 215561.17         |\n"
     "| 4           | 10          |                     |                   |\n"
     "| 4           | 11          |                     |                   |\n"
     "| 4           | 13          |                     |                   |\n"
     "| 4           | 20          |                     |                   |\n"
     "+-------------+-------------+---------------------+-------------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F32 (experiment/design/F32-Q10-EXACT-SUMS.md): Prod-DS query_10's plan shape on TPC-H tables, the
 * fixture's F22 manifest. The final sort orders by COALESCE(S1, 0) + COALESCE(S2, 0) (or minus) of
 * two DECIMAL SUMs reached through LEFT joins (NULL-extended sums included) and by a bare DECIMAL
 * SUM. The trigger is this plan shape, never a query's identity or text. gqe-cli lowers the sums to
 * the checked exact sums K of the cents (`gqe_decimal_checked_sum`), the sum of two to INT64
 * `coalesce(K1, 0) +/- coalesce(K2, 0)`, sorts by these integers (DuckDB's DECIMAL order, ties
 * included) and outputs RN(K / 100) (`gqe_decimal_unscale`). The script checks every printed value
 * against the exact cents and counts the values that FLOAT64 sums of the stored DOUBLEs would
 * change (at least one per case). The expected tables come from
 * test/resource/gqex_tpch_sf0.01/f32_exact_sort_sums_duckdb.py (DuckDB 1.5.6 over the
 * DECIMAL(15,2) columns).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesExactSortSums)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 2> cases{{
    // f32_nation_channels: FLOAT64 sums change 8 printed values
    {"WITH cb AS (SELECT c_nationkey AS cn, SUM(c_acctbal) AS c_bal FROM customer WHERE "
     "c_mktsegment = 'BUILDING' AND c_nationkey NOT IN (4, 10) GROUP BY c_nationkey), sb AS "
     "(SELECT s_nationkey AS sn, SUM(s_acctbal) AS s_bal FROM supplier GROUP BY s_nationkey) "
     "SELECT n_nationkey, n_name, c_bal, s_bal, COALESCE(c_bal, 0) + COALESCE(s_bal, 0) AS total "
     "FROM nation LEFT JOIN cb ON cn = n_nationkey LEFT JOIN sb ON sn = n_nationkey ORDER BY total "
     "DESC, c_bal DESC NULLS LAST, n_nationkey",
     "Results (25 rows):\n"
     "+-------------+----------------+-----------+----------+-----------+\n"
     "| n_nationkey | n_name         | c_bal     | s_bal    | total     |\n"
     "+-------------+----------------+-----------+----------+-----------+\n"
     "| 15          | MOROCCO        | 127428.48 | 13830.9  | 141259.38 |\n"
     "| 24          | UNITED STATES  | 60504.2   | 41537.32 | 102041.52 |\n"
     "| 16          | MOZAMBIQUE     | 75951.27  | 24660.04 | 100611.31 |\n"
     "| 1           | ARGENTINA      | 82514.15  | 11560.46 | 94074.61  |\n"
     "| 5           | ETHIOPIA       | 80738.13  | 10818.81 | 91556.94  |\n"
     "| 17          | PERU           | 74077.84  | 13138.88 | 87216.72  |\n"
     "| 7           | GERMANY        | 50694.6   | 35862.54 | 86557.14  |\n"
     "| 22          | RUSSIA         | 64170.16  | 17481.83 | 81651.99  |\n"
     "| 9           | INDONESIA      | 57901.4   | 22265.93 | 80167.33  |\n"
     "| 20          | SAUDI ARABIA   | 74270.16  | 4170.51  | 78440.67  |\n"
     "| 23          | UNITED KINGDOM | 61802.89  | 12832.8  | 74635.69  |\n"
     "| 21          | VIETNAM        | 50045.38  | 18546.29 | 68591.67  |\n"
     "| 0           | ALGERIA        | 56685.62  | 11296.19 | 67981.81  |\n"
     "| 3           | CANADA         | 51065.07  | 15893.91 | 66958.98  |\n"
     "| 12          | JAPAN          | 52704.42  | 14110.66 | 66815.08  |\n"
     "| 11          | IRAQ           | 59266.78  | 2802.29  | 62069.07  |\n"
     "| 19          | ROMANIA        | 45327.12  | 15649.74 | 60976.86  |\n"
     "| 18          | CHINA          | 38851.78  | 21960.06 | 60811.84  |\n"
     "| 14          | KENYA          | 44189.56  | 15585.31 | 59774.87  |\n"
     "| 13          | JORDAN         | 55714.87  | 2371.51  | 58086.38  |\n"
     "| 2           | BRAZIL         | 43284.16  | 11836.64 | 55120.8   |\n"
     "| 6           | FRANCE         | 35688.72  | 15710.14 | 51398.86  |\n"
     "| 8           | INDIA          | 20468.18  | 18469.28 | 38937.46  |\n"
     "| 4           | EGYPT          |           | 22998.28 | 22998.28  |\n"
     "| 10          | IRAN           |           | 5539.68  | 5539.68   |\n"
     "+-------------+----------------+-----------+----------+-----------+\n"},
    // f32_customer_orders: FLOAT64 sums change 5 printed values
    {"WITH o AS (SELECT o_custkey AS ok, SUM(o_totalprice) AS spent FROM orders GROUP BY "
     "o_custkey), c AS (SELECT c_custkey AS ck, SUM(c_acctbal) AS bal FROM customer WHERE "
     "c_nationkey = 1 AND c_custkey < 400 GROUP BY c_custkey) SELECT ck, bal, spent, "
     "COALESCE(spent, 0) - COALESCE(bal, 0) AS net FROM c LEFT JOIN o ON ok = ck ORDER BY net "
     "DESC, spent DESC NULLS LAST, ck",
     "Results (18 rows):\n"
     "+-----+---------+------------+------------+\n"
     "| ck  | bal     | spent      | net        |\n"
     "+-----+---------+------------+------------+\n"
     "| 229 | 7568.07 | 2498639.98 | 2491071.91 |\n"
     "| 106 | 3288.42 | 1850889.89 | 1847601.47 |\n"
     "| 14  | 5266.3  | 1787359.08 | 1782092.78 |\n"
     "| 347 | 7348.92 | 1493451.85 | 1486102.93 |\n"
     "| 59  | 3458.6  | 1454536.43 | 1451077.83 |\n"
     "| 260 | 9196.11 | 1423735.74 | 1414539.63 |\n"
     "| 197 | 9860.22 | 1354449.3  | 1344589.08 |\n"
     "| 310 | 3186.57 | 1290641.85 | 1287455.28 |\n"
     "| 254 | 1915.35 | 960341.16  | 958425.81  |\n"
     "| 263 | 1162.03 | 912026.08  | 910864.05  |\n"
     "| 203 | 7960.63 | 825918.8   | 817958.17  |\n"
     "| 198 | 3824.76 |            | -3824.76   |\n"
     "| 144 | 6417.31 |            | -6417.31   |\n"
     "| 141 | 6706.14 |            | -6706.14   |\n"
     "| 177 | 7457.5  |            | -7457.5    |\n"
     "| 3   | 7498.12 |            | -7498.12   |\n"
     "| 222 | 8893.76 |            | -8893.76   |\n"
     "| 30  | 9321.01 |            | -9321.01   |\n"
     "+-----+---------+------------+------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F34 (experiment/design/F34-Q46-RUNNING-WINDOWS.md): Prod-DS query_46's plan shape on TPC-H
 * orders, the fixture's F22 manifest. Two channels (URGENT and HIGH orders) are summed per
 * (customer, date) of the DECIMAL(15,2) prices with a running SUM(SUM(price)) per customer ordered
 * by date, FULL joined on (customer, date) (NULL-extended sums), then the running MAX of both and
 * the filter `web_cumulative > store_cumulative`. gqe-cli lowers the sums to the checked exact
 * sums K of the cents, runs the running windows and the comparison over K (INT64, DuckDB's exact
 * DECIMAL order) and outputs RN(K / 100); the engine computes running SUM, MIN and MAX in
 * qep::ordered_window_task. The COUNT(*) case runs the shape over every customer (full fetch). The
 * integer cases: a running SUM of BIGINT (default RANGE frame) and MAX of a DATE over
 * NULL-extended rows (an all-NULL prefix, a NULL carried forward, an all-NULL partition), and
 * windows without PARTITION BY, one descending. The script counts the printed values and,
 * separately, the rows whose membership FLOAT64 running sums of the stored DOUBLEs would change.
 * r2 (Codex review-f34-r1): the same shape over part prices (CAN and JAR containers per brand,
 * ordered by size), whose running sums tie exactly for Brand#51 at size 9; FLOAT64 sums change
 * that row's membership for >, >= and = and the COUNT(*) over every brand. The expected tables
 * come from test/resource/gqex_tpch_sf0.01/f34_running_windows_duckdb.py (DuckDB
 * 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRunningWindows)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 8> cases{{
    // f34_q46_orders: FLOAT64 running sums change 7 printed values and the membership of 0 rows
    {"WITH web_v1 AS (SELECT o_custkey AS item, o_orderdate AS d, sum(sum(o_totalprice)) OVER "
     "(PARTITION BY o_custkey ORDER BY o_orderdate ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT "
     "ROW) AS cume FROM orders WHERE o_orderpriority = '1-URGENT' AND o_custkey < 20 GROUP BY "
     "o_custkey, o_orderdate), store_v1 AS (SELECT o_custkey AS item, o_orderdate AS d, "
     "sum(sum(o_totalprice)) OVER (PARTITION BY o_custkey ORDER BY o_orderdate ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM orders WHERE o_orderpriority = '2-HIGH' "
     "AND o_custkey < 20 GROUP BY o_custkey, o_orderdate) SELECT * FROM (SELECT item, d, "
     "web_sales, store_sales, max(web_sales) OVER (PARTITION BY item ORDER BY d ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS web_cumulative, max(store_sales) OVER (PARTITION BY "
     "item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS store_cumulative FROM "
     "(SELECT CASE WHEN web.item IS NOT NULL THEN web.item ELSE store.item END AS item, CASE WHEN "
     "web.d IS NOT NULL THEN web.d ELSE store.d END AS d, web.cume AS web_sales, store.cume AS "
     "store_sales FROM web_v1 AS web FULL JOIN store_v1 AS store ON (web.item = store.item AND "
     "web.d = store.d)) AS x) AS y WHERE web_cumulative > store_cumulative ORDER BY item, d",
     "Results (39 rows):\n"
     "+------+------------+------------+-------------+----------------+------------------+\n"
     "| item | d          | web_sales  | store_sales | web_cumulative | store_cumulative |\n"
     "+------+------------+------------+-------------+----------------+------------------+\n"
     "| 4    | 1995-12-11 |            | 123722.52   | 702684.37      | 123722.52        |\n"
     "| 4    | 1996-02-18 | 831916.58  |             | 831916.58      | 123722.52        |\n"
     "| 4    | 1997-02-24 | 988598.14  |             | 988598.14      | 123722.52        |\n"
     "| 4    | 1997-04-06 |            | 316238.94   | 988598.14      | 316238.94        |\n"
     "| 4    | 1997-09-16 | 1139293.35 |             | 1139293.35     | 316238.94        |\n"
     "| 4    | 1997-11-21 |            | 366441.54   | 1139293.35     | 366441.54        |\n"
     "| 4    | 1998-06-24 |            | 416864.1    | 1139293.35     | 416864.1         |\n"
     "| 7    | 1994-08-10 |            | 151012.65   | 330102.61      | 151012.65        |\n"
     "| 7    | 1996-03-31 | 503124.58  |             | 503124.58      | 339672.3         |\n"
     "| 7    | 1997-03-17 | 640458.68  |             | 640458.68      | 339672.3         |\n"
     "| 7    | 1997-04-17 | 911210.09  |             | 911210.09      | 339672.3         |\n"
     "| 7    | 1997-08-30 | 1016472.6  |             | 1016472.6      | 339672.3         |\n"
     "| 7    | 1997-10-16 | 1137749.69 |             | 1137749.69     | 339672.3         |\n"
     "| 7    | 1997-12-20 | 1207726.12 |             | 1207726.12     | 339672.3         |\n"
     "| 8    | 1997-05-09 |            | 184806.58   | 193893.24      | 184806.58        |\n"
     "| 10   | 1992-08-02 |            | 230289.6    | 401820.85      | 230289.6         |\n"
     "| 10   | 1993-12-25 | 441049.24  |             | 441049.24      | 230289.6         |\n"
     "| 10   | 1994-09-06 |            | 439552.78   | 441049.24      | 439552.78        |\n"
     "| 10   | 1994-10-11 | 483628.12  |             | 483628.12      | 439552.78        |\n"
     "| 10   | 1995-09-20 | 671595.0   |             | 671595.0       | 439552.78        |\n"
     "| 10   | 1997-04-26 | 824294.84  |             | 824294.84      | 439552.78        |\n"
     "| 10   | 1997-07-06 | 893536.09  |             | 893536.09      | 439552.78        |\n"
     "| 10   | 1997-10-10 |            | 632568.61   | 893536.09      | 632568.61        |\n"
     "| 10   | 1998-02-21 | 1074320.41 |             | 1074320.41     | 632568.61        |\n"
     "| 10   | 1998-08-02 | 1173388.34 |             | 1173388.34     | 632568.61        |\n"
     "| 11   | 1993-11-05 |            | 227188.36   | 275245.06      | 227188.36        |\n"
     "| 13   | 1995-02-13 | 358734.41  |             | 358734.41      | 78070.19         |\n"
     "| 13   | 1995-08-17 |            | 316710.61   | 358734.41      | 316710.61        |\n"
     "| 14   | 1994-05-08 | 329401.95  |             | 329401.95      | 248409.17        |\n"
     "| 14   | 1996-07-21 | 556046.35  |             | 556046.35      | 343957.34        |\n"
     "| 14   | 1996-11-12 |            | 502980.49   | 556046.35      | 502980.49        |\n"
     "| 16   | 1994-07-30 | 172327.66  |             | 172327.66      | 73348.55         |\n"
     "| 16   | 1996-09-07 | 214613.25  |             | 214613.25      | 73348.55         |\n"
     "| 17   | 1997-04-02 |            | 85925.77    | 668338.21      | 85925.77         |\n"
     "| 17   | 1997-10-27 |            | 239946.99   | 668338.21      | 239946.99        |\n"
     "| 17   | 1998-07-03 |            | 314347.71   | 668338.21      | 314347.71        |\n"
     "| 19   | 1995-08-31 | 117067.03  |             | 117067.03      | 103084.77        |\n"
     "| 19   | 1997-06-14 | 438152.55  |             | 438152.55      | 310481.17        |\n"
     "| 19   | 1998-07-24 | 844589.73  |             | 844589.73      | 686675.48        |\n"
     "+------+------------+------------+-------------+----------------+------------------+\n"},
    // f34_q46_count
    {"WITH web_v1 AS (SELECT o_custkey AS item, o_orderdate AS d, sum(sum(o_totalprice)) OVER "
     "(PARTITION BY o_custkey ORDER BY o_orderdate ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT "
     "ROW) AS cume FROM orders WHERE o_orderpriority = '1-URGENT' GROUP BY o_custkey, "
     "o_orderdate), store_v1 AS (SELECT o_custkey AS item, o_orderdate AS d, "
     "sum(sum(o_totalprice)) OVER (PARTITION BY o_custkey ORDER BY o_orderdate ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM orders WHERE o_orderpriority = '2-HIGH' "
     "GROUP BY o_custkey, o_orderdate) SELECT count(*) AS c FROM (SELECT item, d, web_sales, "
     "store_sales, max(web_sales) OVER (PARTITION BY item ORDER BY d ROWS BETWEEN UNBOUNDED "
     "PRECEDING AND CURRENT ROW) AS web_cumulative, max(store_sales) OVER (PARTITION BY item ORDER "
     "BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS store_cumulative FROM (SELECT CASE "
     "WHEN web.item IS NOT NULL THEN web.item ELSE store.item END AS item, CASE WHEN web.d IS NOT "
     "NULL THEN web.d ELSE store.d END AS d, web.cume AS web_sales, store.cume AS store_sales FROM "
     "web_v1 AS web FULL JOIN store_v1 AS store ON (web.item = store.item AND web.d = store.d)) AS "
     "x) AS y WHERE web_cumulative > store_cumulative",
     "Results (1 rows):\n"
     "+------+\n"
     "| c    |\n"
     "+------+\n"
     "| 2058 |\n"
     "+------+\n"},
    // f34_integer_running
    {"SELECT c.c_mktsegment AS g, c.c_custkey AS ck, o.o_orderkey AS ok, sum(o.o_orderkey) OVER "
     "(PARTITION BY c.c_mktsegment ORDER BY c.c_custkey, o.o_orderkey) AS s, max(o.o_orderdate) "
     "OVER (PARTITION BY c.c_mktsegment ORDER BY c.c_custkey, o.o_orderkey ROWS BETWEEN UNBOUNDED "
     "PRECEDING AND CURRENT ROW) AS m FROM customer AS c LEFT JOIN orders AS o ON o.o_custkey = "
     "c.c_custkey AND o.o_orderdate < DATE '1993-01-01' WHERE c.c_custkey < 12 ORDER BY g, ck, ok",
     "Results (29 rows):\n"
     "+------------+----+-------+--------+------------+\n"
     "| g          | ck | ok    | s      | m          |\n"
     "+------------+----+-------+--------+------------+\n"
     "| AUTOMOBILE | 2  |       |        |            |\n"
     "| AUTOMOBILE | 3  |       |        |            |\n"
     "| AUTOMOBILE | 6  |       |        |            |\n"
     "| AUTOMOBILE | 7  | 13031 | 13031  | 1992-12-05 |\n"
     "| AUTOMOBILE | 7  | 33443 | 46474  | 1992-12-05 |\n"
     "| AUTOMOBILE | 7  | 37634 | 84108  | 1992-12-05 |\n"
     "| AUTOMOBILE | 7  | 54855 | 138963 | 1992-12-05 |\n"
     "| AUTOMOBILE | 7  | 57767 | 196730 | 1992-12-05 |\n"
     "| BUILDING   | 1  |       |        |            |\n"
     "| BUILDING   | 8  | 164   | 164    | 1992-10-21 |\n"
     "| BUILDING   | 8  | 8294  | 8458   | 1992-10-21 |\n"
     "| BUILDING   | 8  | 13601 | 22059  | 1992-10-21 |\n"
     "| BUILDING   | 8  | 17862 | 39921  | 1992-10-21 |\n"
     "| BUILDING   | 8  | 54630 | 94551  | 1992-10-21 |\n"
     "| BUILDING   | 11 |       | 94551  | 1992-10-21 |\n"
     "| FURNITURE  | 9  |       |        |            |\n"
     "| HOUSEHOLD  | 5  | 18725 | 18725  | 1992-11-22 |\n"
     "| HOUSEHOLD  | 5  | 52673 | 71398  | 1992-11-22 |\n"
     "| HOUSEHOLD  | 5  | 54886 | 126284 | 1992-11-22 |\n"
     "| HOUSEHOLD  | 10 | 11431 | 137715 | 1992-11-22 |\n"
     "| HOUSEHOLD  | 10 | 16548 | 154263 | 1992-11-22 |\n"
     "| HOUSEHOLD  | 10 | 20964 | 175227 | 1992-11-22 |\n"
     "| HOUSEHOLD  | 10 | 21729 | 196956 | 1992-12-07 |\n"
     "| HOUSEHOLD  | 10 | 50086 | 247042 | 1992-12-07 |\n"
     "| HOUSEHOLD  | 10 | 55749 | 302791 | 1992-12-07 |\n"
     "| MACHINERY  | 4  | 10688 | 10688  | 1992-05-13 |\n"
     "| MACHINERY  | 4  | 22466 | 33154  | 1992-05-13 |\n"
     "| MACHINERY  | 4  | 26407 | 59561  | 1992-06-20 |\n"
     "| MACHINERY  | 4  | 44486 | 104047 | 1992-07-10 |\n"
     "+------------+----+-------+--------+------------+\n"},
    // f34_whole_input
    {"SELECT n_nationkey, n_regionkey, sum(n_nationkey) OVER (ORDER BY n_nationkey) AS s, "
     "min(n_regionkey) OVER (ORDER BY n_nationkey DESC) AS lo FROM nation WHERE n_nationkey < 8 "
     "ORDER BY n_nationkey",
     "Results (8 rows):\n"
     "+-------------+-------------+----+----+\n"
     "| n_nationkey | n_regionkey | s  | lo |\n"
     "+-------------+-------------+----+----+\n"
     "| 0           | 0           | 0  | 0  |\n"
     "| 1           | 1           | 1  | 0  |\n"
     "| 2           | 1           | 3  | 0  |\n"
     "| 3           | 1           | 6  | 0  |\n"
     "| 4           | 4           | 10 | 0  |\n"
     "| 5           | 0           | 15 | 0  |\n"
     "| 6           | 3           | 21 | 3  |\n"
     "| 7           | 3           | 28 | 3  |\n"
     "+-------------+-------------+----+----+\n"},
    // f34_r2_greater: FLOAT64 running sums change the membership of 1 rows
    {"WITH web_v1 AS (SELECT p_brand AS item, p_size AS d, sum(sum(p_retailprice)) OVER (PARTITION "
     "BY p_brand ORDER BY p_size ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM "
     "part WHERE p_container IN ('SM CAN', 'LG CAN', 'MED CAN', 'JUMBO CAN', 'WRAP CAN') AND "
     "p_brand = 'Brand#51' GROUP BY p_brand, p_size), store_v1 AS (SELECT p_brand AS item, p_size "
     "AS d, sum(sum(p_retailprice)) OVER (PARTITION BY p_brand ORDER BY p_size ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM part WHERE p_container IN ('SM JAR', 'LG "
     "JAR', 'MED JAR', 'JUMBO JAR', 'WRAP JAR') AND p_brand = 'Brand#51' GROUP BY p_brand, p_size) "
     "SELECT * FROM (SELECT item, d, web_sales, store_sales, max(web_sales) OVER (PARTITION BY "
     "item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS web_cumulative, "
     "max(store_sales) OVER (PARTITION BY item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND "
     "CURRENT ROW) AS store_cumulative FROM (SELECT CASE WHEN web.item IS NOT NULL THEN web.item "
     "ELSE store.item END AS item, CASE WHEN web.d IS NOT NULL THEN web.d ELSE store.d END AS d, "
     "web.cume AS web_sales, store.cume AS store_sales FROM web_v1 AS web FULL JOIN store_v1 AS "
     "store ON (web.item = store.item AND web.d = store.d)) AS x) AS y WHERE web_cumulative > "
     "store_cumulative ORDER BY item, d",
     "Results (13 rows):\n"
     "+----------+----+-----------+-------------+----------------+------------------+\n"
     "| item     | d  | web_sales | store_sales | web_cumulative | store_cumulative |\n"
     "+----------+----+-----------+-------------+----------------+------------------+\n"
     "| Brand#51 | 8  | 4386.68   | 3165.36     | 4386.68        | 3165.36          |\n"
     "| Brand#51 | 10 | 7465.94   |             | 7465.94        | 4386.68          |\n"
     "| Brand#51 | 11 |           | 5676.06     | 7465.94        | 5676.06          |\n"
     "| Brand#51 | 13 |           | 6979.46     | 7465.94        | 6979.46          |\n"
     "| Brand#51 | 15 | 9166.73   |             | 9166.73        | 6979.46          |\n"
     "| Brand#51 | 17 |           | 8262.84     | 9166.73        | 8262.84          |\n"
     "| Brand#51 | 26 | 12679.43  |             | 12679.43       | 12532.39         |\n"
     "| Brand#51 | 28 | 15543.48  |             | 15543.48       | 12532.39         |\n"
     "| Brand#51 | 29 | 16719.75  |             | 16719.75       | 12532.39         |\n"
     "| Brand#51 | 35 |           | 13636.59    | 16719.75       | 13636.59         |\n"
     "| Brand#51 | 42 |           | 15291.34    | 16719.75       | 15291.34         |\n"
     "| Brand#51 | 49 | 17709.84  | 16826.97    | 17709.84       | 16826.97         |\n"
     "| Brand#51 | 50 | 19406.63  |             | 19406.63       | 16826.97         |\n"
     "+----------+----+-----------+-------------+----------------+------------------+\n"},
    // f34_r2_at_least: FLOAT64 running sums change the membership of 1 rows
    {"WITH web_v1 AS (SELECT p_brand AS item, p_size AS d, sum(sum(p_retailprice)) OVER (PARTITION "
     "BY p_brand ORDER BY p_size ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM "
     "part WHERE p_container IN ('SM CAN', 'LG CAN', 'MED CAN', 'JUMBO CAN', 'WRAP CAN') AND "
     "p_brand = 'Brand#51' GROUP BY p_brand, p_size), store_v1 AS (SELECT p_brand AS item, p_size "
     "AS d, sum(sum(p_retailprice)) OVER (PARTITION BY p_brand ORDER BY p_size ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM part WHERE p_container IN ('SM JAR', 'LG "
     "JAR', 'MED JAR', 'JUMBO JAR', 'WRAP JAR') AND p_brand = 'Brand#51' GROUP BY p_brand, p_size) "
     "SELECT * FROM (SELECT item, d, web_sales, store_sales, max(web_sales) OVER (PARTITION BY "
     "item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS web_cumulative, "
     "max(store_sales) OVER (PARTITION BY item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND "
     "CURRENT ROW) AS store_cumulative FROM (SELECT CASE WHEN web.item IS NOT NULL THEN web.item "
     "ELSE store.item END AS item, CASE WHEN web.d IS NOT NULL THEN web.d ELSE store.d END AS d, "
     "web.cume AS web_sales, store.cume AS store_sales FROM web_v1 AS web FULL JOIN store_v1 AS "
     "store ON (web.item = store.item AND web.d = store.d)) AS x) AS y WHERE store_cumulative >= "
     "web_cumulative ORDER BY item, d",
     "Results (6 rows):\n"
     "+----------+----+-----------+-------------+----------------+------------------+\n"
     "| item     | d  | web_sales | store_sales | web_cumulative | store_cumulative |\n"
     "+----------+----+-----------+-------------+----------------+------------------+\n"
     "| Brand#51 | 7  | 1094.19   |             | 1094.19        | 1401.5           |\n"
     "| Brand#51 | 9  |           | 4386.68     | 4386.68        | 4386.68          |\n"
     "| Brand#51 | 19 |           | 9946.62     | 9166.73        | 9946.62          |\n"
     "| Brand#51 | 20 |           | 11036.8     | 9166.73        | 11036.8          |\n"
     "| Brand#51 | 22 | 10793.45  |             | 10793.45       | 11036.8          |\n"
     "| Brand#51 | 23 |           | 12532.39    | 10793.45       | 12532.39         |\n"
     "+----------+----+-----------+-------------+----------------+------------------+\n"},
    // f34_r2_equal: FLOAT64 running sums change the membership of 1 rows
    {"WITH web_v1 AS (SELECT p_brand AS item, p_size AS d, sum(sum(p_retailprice)) OVER (PARTITION "
     "BY p_brand ORDER BY p_size ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM "
     "part WHERE p_container IN ('SM CAN', 'LG CAN', 'MED CAN', 'JUMBO CAN', 'WRAP CAN') AND "
     "p_brand = 'Brand#51' GROUP BY p_brand, p_size), store_v1 AS (SELECT p_brand AS item, p_size "
     "AS d, sum(sum(p_retailprice)) OVER (PARTITION BY p_brand ORDER BY p_size ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM part WHERE p_container IN ('SM JAR', 'LG "
     "JAR', 'MED JAR', 'JUMBO JAR', 'WRAP JAR') AND p_brand = 'Brand#51' GROUP BY p_brand, p_size) "
     "SELECT * FROM (SELECT item, d, web_sales, store_sales, max(web_sales) OVER (PARTITION BY "
     "item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS web_cumulative, "
     "max(store_sales) OVER (PARTITION BY item ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND "
     "CURRENT ROW) AS store_cumulative FROM (SELECT CASE WHEN web.item IS NOT NULL THEN web.item "
     "ELSE store.item END AS item, CASE WHEN web.d IS NOT NULL THEN web.d ELSE store.d END AS d, "
     "web.cume AS web_sales, store.cume AS store_sales FROM web_v1 AS web FULL JOIN store_v1 AS "
     "store ON (web.item = store.item AND web.d = store.d)) AS x) AS y WHERE web_cumulative = "
     "store_cumulative ORDER BY item, d",
     "Results (1 rows):\n"
     "+----------+---+-----------+-------------+----------------+------------------+\n"
     "| item     | d | web_sales | store_sales | web_cumulative | store_cumulative |\n"
     "+----------+---+-----------+-------------+----------------+------------------+\n"
     "| Brand#51 | 9 |           | 4386.68     | 4386.68        | 4386.68          |\n"
     "+----------+---+-----------+-------------+----------------+------------------+\n"},
    // f34_r2_greater_count: FLOAT64 running sums change the membership of 1 rows
    {"WITH web_v1 AS (SELECT p_brand AS item, p_size AS d, sum(sum(p_retailprice)) OVER (PARTITION "
     "BY p_brand ORDER BY p_size ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume FROM "
     "part WHERE p_container IN ('SM CAN', 'LG CAN', 'MED CAN', 'JUMBO CAN', 'WRAP CAN') GROUP BY "
     "p_brand, p_size), store_v1 AS (SELECT p_brand AS item, p_size AS d, sum(sum(p_retailprice)) "
     "OVER (PARTITION BY p_brand ORDER BY p_size ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
     "AS cume FROM part WHERE p_container IN ('SM JAR', 'LG JAR', 'MED JAR', 'JUMBO JAR', 'WRAP "
     "JAR') GROUP BY p_brand, p_size) SELECT count(*) AS c FROM (SELECT item, d, web_sales, "
     "store_sales, max(web_sales) OVER (PARTITION BY item ORDER BY d ROWS BETWEEN UNBOUNDED "
     "PRECEDING AND CURRENT ROW) AS web_cumulative, max(store_sales) OVER (PARTITION BY item ORDER "
     "BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS store_cumulative FROM (SELECT CASE "
     "WHEN web.item IS NOT NULL THEN web.item ELSE store.item END AS item, CASE WHEN web.d IS NOT "
     "NULL THEN web.d ELSE store.d END AS d, web.cume AS web_sales, store.cume AS store_sales FROM "
     "web_v1 AS web FULL JOIN store_v1 AS store ON (web.item = store.item AND web.d = store.d)) AS "
     "x) AS y WHERE web_cumulative > store_cumulative",
     "Results (1 rows):\n"
     "+-----+\n"
     "| c   |\n"
     "+-----+\n"
     "| 126 |\n"
     "+-----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F35 (experiment/design/F35-Q34.md): Prod-DS query_34's RANK over a SUM of a rule-L1 DECIMAL
 * (the fixture's F22 manifest) whose aggregate reads a semi join (`IN (SELECT ...)`) or an anti
 * join (`NOT EXISTS`). gqe-cli ranks the checked exact sums K of the cents and outputs RN(K / 100).
 * Each case has groups whose exact sums tie and whose sequential FLOAT64 sums do not
 * (f35_rank_semi_anti_duckdb.py); the COUNT(*) case ranks every group (full fetch).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRanksAboveSemiAntiJoins)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 3> cases{{
    // f35_semi: FLOAT64 sums change the rank of 2 groups
    {"SELECT * FROM (SELECT p_container, p_mfgr, sum(p_retailprice) AS total, rank() OVER (ORDER "
     "BY sum(p_retailprice) DESC) AS r FROM part WHERE p_partkey IN (SELECT o_custkey FROM orders "
     "WHERE o_orderpriority = '4-NOT SPECIFIED') GROUP BY p_container, p_mfgr) AS v WHERE r "
     "BETWEEN 119 AND 126 ORDER BY r, p_container, p_mfgr",
     "Results (8 rows):\n"
     "+-------------+----------------+---------+-----+\n"
     "| p_container | p_mfgr         | total   | r   |\n"
     "+-------------+----------------+---------+-----+\n"
     "| LG PACK     | Manufacturer#3 | 5212.59 | 119 |\n"
     "| SM BAG      | Manufacturer#2 | 5199.57 | 120 |\n"
     "| SM CASE     | Manufacturer#2 | 5182.56 | 121 |\n"
     "| JUMBO BAG   | Manufacturer#4 | 5164.54 | 122 |\n"
     "| WRAP BOX    | Manufacturer#3 | 5164.54 | 122 |\n"
     "| WRAP BOX    | Manufacturer#5 | 5164.54 | 122 |\n"
     "| JUMBO CAN   | Manufacturer#2 | 5137.51 | 125 |\n"
     "| WRAP JAR    | Manufacturer#4 | 5119.4  | 126 |\n"
     "+-------------+----------------+---------+-----+\n"},
    // f35_anti: FLOAT64 sums change the rank of 2 groups
    {"SELECT * FROM (SELECT p_brand, p_container, sum(p_retailprice) AS total, rank() OVER (ORDER "
     "BY sum(p_retailprice) DESC) AS r FROM part WHERE NOT EXISTS (SELECT 1 FROM orders WHERE "
     "o_custkey = p_partkey) GROUP BY p_brand, p_container) AS v WHERE r BETWEEN 173 AND 186 ORDER "
     "BY r, p_brand, p_container",
     "Results (15 rows):\n"
     "+----------+-------------+---------+-----+\n"
     "| p_brand  | p_container | total   | r   |\n"
     "+----------+-------------+---------+-----+\n"
     "| Brand#13 | JUMBO CASE  | 2974.16 | 173 |\n"
     "| Brand#55 | LG CAN      | 2957.14 | 174 |\n"
     "| Brand#33 | LG CASE     | 2956.15 | 175 |\n"
     "| Brand#42 | SM JAR      | 2956.15 | 175 |\n"
     "| Brand#52 | SM BAG      | 2948.13 | 177 |\n"
     "| Brand#52 | SM DRUM     | 2940.13 | 178 |\n"
     "| Brand#32 | WRAP DRUM   | 2917.1  | 179 |\n"
     "| Brand#14 | WRAP CASE   | 2913.11 | 180 |\n"
     "| Brand#12 | SM PKG      | 2886.08 | 181 |\n"
     "| Brand#54 | JUMBO JAR   | 2881.07 | 182 |\n"
     "| Brand#23 | WRAP DRUM   | 2880.07 | 183 |\n"
     "| Brand#11 | JUMBO PKG   | 2872.06 | 184 |\n"
     "| Brand#43 | WRAP DRUM   | 2872.06 | 184 |\n"
     "| Brand#34 | JUMBO PKG   | 2868.05 | 186 |\n"
     "| Brand#45 | JUMBO CAN   | 2868.05 | 186 |\n"
     "+----------+-------------+---------+-----+\n"},
    // f35_anti_count
    {"SELECT count(*) AS c, sum(r) AS s FROM (SELECT p_brand, p_container, sum(p_retailprice) AS "
     "total, rank() OVER (ORDER BY sum(p_retailprice) DESC) AS r FROM part WHERE NOT EXISTS "
     "(SELECT 1 FROM orders WHERE o_custkey = p_partkey) GROUP BY p_brand, p_container) AS v",
     "Results (1 rows):\n"
     "+-----+--------+\n"
     "| c   | s      |\n"
     "+-----+--------+\n"
     "| 630 | 198718 |\n"
     "+-----+--------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F36 (Prod-DS query_81): a GROUP BY key `CAST(CAST(SUM(x) AS DOUBLE) / CAST(L AS DOUBLE) AS INT)`
 * of a rule-L1 DECIMAL (the fixture's F22 manifest: o_totalprice). DuckDB 1.5.6 rounds the DOUBLE
 * quotient to INT half to even; gqe-cli computes the key from the checked exact sum K of the
 * cents, rounding K / (100 L) half to even in INT64. Truncation changes 6 keys of the q81 case;
 * the L = 1 case lists 16 keys, among them 2 exact ties with an odd and an even quotient (r3: a
 * SUM of the keys is refused, the keys are listed); F36 r2: the key grouped directly. Every segment plan uses only functions that GQE's Substrait
 * consumer parses (r1: `%` became the unparsed `modulus`). The expected tables come from
 * f36_segment_keys_duckdb.py (DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSegmentKeys)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 3> cases{{
    // f36_q81: truncation changes the key of 6 listed customers
    {"SELECT seg, count(*) AS n, seg * 50 AS base FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 "
     "AS DOUBLE) AS INT) AS seg FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP "
     "BY o_custkey) AS r) AS s GROUP BY seg ORDER BY seg LIMIT 12",
     "Results (12 rows):\n"
     "+-------+---+--------+\n"
     "| seg   | n | base   |\n"
     "+-------+---+--------+\n"
     "| 3269  | 1 | 163450 |\n"
     "| 3391  | 1 | 169550 |\n"
     "| 4688  | 1 | 234400 |\n"
     "| 5650  | 1 | 282500 |\n"
     "| 5787  | 1 | 289350 |\n"
     "| 8370  | 1 | 418500 |\n"
     "| 9193  | 1 | 459650 |\n"
     "| 9211  | 1 | 460550 |\n"
     "| 9415  | 1 | 470750 |\n"
     "| 9677  | 1 | 483850 |\n"
     "| 9889  | 1 | 494450 |\n"
     "| 10206 | 1 | 510300 |\n"
     "+-------+---+--------+\n"},
    // f36_ties: 2 exact ties, even and odd quotients
    {"SELECT seg, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(1 AS DOUBLE) AS INT) "
     "AS seg FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY o_custkey) AS "
     "r) AS s GROUP BY seg ORDER BY seg LIMIT 16 OFFSET 516",
     "Results (16 rows):\n"
     "+---------+---+\n"
     "| seg     | n |\n"
     "+---------+---+\n"
     "| 2089992 | 1 |\n"
     "| 2091297 | 1 |\n"
     "| 2092523 | 1 |\n"
     "| 2100676 | 1 |\n"
     "| 2104269 | 1 |\n"
     "| 2107998 | 1 |\n"
     "| 2110343 | 1 |\n"
     "| 2113194 | 1 |\n"
     "| 2114518 | 1 |\n"
     "| 2116340 | 1 |\n"
     "| 2116455 | 1 |\n"
     "| 2118524 | 1 |\n"
     "| 2120044 | 1 |\n"
     "| 2130110 | 1 |\n"
     "| 2131304 | 1 |\n"
     "| 2134656 | 1 |\n"
     "+---------+---+\n"},
    // f36_direct: truncation changes the key of 8 listed customers
    {"SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, count(*) AS n FROM "
     "(SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY o_custkey) AS r GROUP BY "
     "CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) ORDER BY seg DESC LIMIT 12",
     "Results (12 rows):\n"
     "+--------+---+\n"
     "| seg    | n |\n"
     "+--------+---+\n"
     "| 108179 | 1 |\n"
     "| 93498  | 1 |\n"
     "| 92899  | 1 |\n"
     "| 92859  | 1 |\n"
     "| 92776  | 1 |\n"
     "| 91116  | 1 |\n"
     "| 90411  | 1 |\n"
     "| 90322  | 1 |\n"
     "| 89201  | 1 |\n"
     "| 88643  | 1 |\n"
     "| 88251  | 1 |\n"
     "| 87350  | 1 |\n"
     "+--------+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F36: only query_81's shape is lowered. A BIGINT target or a column divisor keeps the base refusal
 * of the computed DECIMAL key; the cast without a GROUP BY key and the cast of a stored value keep
 * G-CF's refusal of a rounding DOUBLE-to-INT cast. F36 r2: a cast whose quotient the optimizer
 * shares with another column (common subexpression elimination) keeps it too; the key times an
 * INT32 literal fails on an INT32 overflow as in DuckDB ("Overflow in multiplication of INT32",
 * checked by f36_segment_keys_duckdb.py) at run time. F36 r3: consumers beyond query_81's are
 * refused: a MAX of the key times 50 and a product of the product (Codex F36 r2).
 */
TEST_F(QepFlightSqlTpchTest, RejectsSegmentKeysOutsideTheShape)
{
  scoped_f22_manifest const manifest;
  constexpr std::string_view key      = "grouping key over a computed DECIMAL value";
  constexpr std::string_view cast     = "DuckDB rounds to an integer";
  constexpr std::string_view overflow = "(limit 4294967296)";
  constexpr std::array<std::pair<std::string_view, std::string_view>, 8> cases{{
    {"SELECT seg, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS "
     "BIGINT) AS seg FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY "
     "o_custkey) AS r) AS s GROUP BY seg",
     key},
    {"SELECT seg, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(o_custkey AS DOUBLE) "
     "AS INT) AS seg FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY "
     "o_custkey) AS r) AS s GROUP BY seg",
     key},
    {"SELECT seg FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg FROM "
     "(SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY o_custkey) AS r) AS s ORDER "
     "BY seg LIMIT 3",
     cast},
    {"SELECT seg, count(*) AS n FROM (SELECT CAST(CAST(o_totalprice AS DOUBLE) / CAST(50 AS "
     "DOUBLE) AS INT) AS seg FROM orders) AS s GROUP BY seg",
     cast},
    {"SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, CAST(rev AS DOUBLE) / "
     "CAST(50 AS DOUBLE) AS units FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders "
     "GROUP BY o_custkey) AS r",
     cast},
    {"SELECT seg, count(*) AS n, seg * 2000000 AS base FROM (SELECT CAST(CAST(rev AS DOUBLE) / "
     "CAST(1 AS DOUBLE) AS INT) AS seg FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM "
     "orders GROUP BY o_custkey) AS r) AS s GROUP BY seg",
     overflow},
    {"SELECT seg, count(*) AS n, max(seg) * 50 AS m FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 "
     "AS DOUBLE) AS INT) AS seg FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP "
     "BY o_custkey) AS r) AS s GROUP BY seg",
     key},
    {"SELECT seg, n, b * 25 AS c FROM (SELECT seg, count(*) AS n, seg * 2 AS b FROM (SELECT "
     "CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg FROM (SELECT o_custkey, "
     "sum(o_totalprice) AS rev FROM orders GROUP BY o_custkey) AS r) AS s GROUP BY seg) AS t",
     key},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F35 r2 (Codex review-f34r2-f35-r1): the ranked exact sums pass a semi or anti join only in a
 * query whose semi/anti joins GQE runs with their SQL semantics. NOT IN and a negated IN become an
 * anti join without NULL awareness, a correlated EXISTS over an ungrouped aggregate loses the row
 * of COUNT(*) = 0 in decorrelation, and a DOUBLE quotient of the ranked sums read by a later filter
 * is NaN for 0 / 0 (DuckDB's `> 0` keeps it, cuDF's comparison does not). The first three keep
 * the base refusal of the FLOAT64 RANK key; r4: the quotient's failed lowering is refused loudly.
 * The positive IN of ExecutesRanksAboveSemiAntiJoins runs.
 */
TEST_F(QepFlightSqlTpchTest, RejectsRanksAboveUnsoundSemiAntiJoins)
{
  scoped_f22_manifest const manifest;
  constexpr std::string_view base = "GQE supports ordered windows only";
  // r4 (Codex review-f35-r3): the failed lowering of a quotient after the semi join is refused
  // loudly, not planned again without F22a.
  constexpr std::string_view loud = "exact sums whose lineage passes a semi or anti join";
  constexpr std::array<std::pair<std::string_view, std::string_view>, 4> cases{{
    {"SELECT p_container, p_mfgr, sum(p_retailprice) AS total, rank() OVER (ORDER BY "
     "sum(p_retailprice) DESC) AS r FROM part WHERE p_partkey NOT IN (SELECT o_custkey FROM orders "
     "WHERE o_orderpriority = '4-NOT SPECIFIED') GROUP BY p_container, p_mfgr",
     base},
    {"SELECT p_container, p_mfgr, sum(p_retailprice) AS total, rank() OVER (ORDER BY "
     "sum(p_retailprice) DESC) AS r FROM part WHERE (p_partkey IN (SELECT o_custkey FROM orders "
     "WHERE o_orderpriority = '4-NOT SPECIFIED')) = FALSE GROUP BY p_container, p_mfgr",
     base},
    {"SELECT p_container, p_mfgr, sum(p_retailprice) AS total, rank() OVER (ORDER BY "
     "sum(p_retailprice) DESC) AS r FROM part WHERE EXISTS (SELECT count(*) FROM orders WHERE "
     "o_custkey = p_partkey HAVING count(*) = 0) GROUP BY p_container, p_mfgr",
     base},
    {"SELECT p_container FROM (SELECT p_container, rank() OVER (ORDER BY sum(p_retailprice)) AS r, "
     "CAST(sum(p_retailprice) AS DOUBLE) / CAST(sum(p_retailprice) AS DOUBLE) AS v FROM part WHERE "
     "p_partkey IN (SELECT o_custkey FROM orders) GROUP BY p_container ORDER BY r, p_container "
     "LIMIT 10) AS x WHERE v > 0",
     loud},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F34: every other running window is refused loudly: ties of the ORDER BY (no defined order, the
 * engine's uniqueness check), a running SUM or MAX of a DECIMAL value that is no SUM of stored
 * DECIMALs (decision (b): no FLOAT64 running windows), a frame other than UNBOUNDED PRECEDING to
 * CURRENT ROW (gqe-cli's RunningWindow policy), and a running AVG, which keeps the base route that
 * the QEP lowering does not support. r2 (Codex review-f34-r1): an integer argument computed by an
 * aggregate, and a running DECIMAL sum read by a projection (a DOUBLE quotient). r3: an integer
 * argument computed by a partition-only SUM window; r3b: such an integer as an ORDER BY key.
 */
TEST_F(QepFlightSqlTpchTest, RejectsRunningWindowsOutsideTheShape)
{
  // r2: the F22 manifest makes o_totalprice an exact DECIMAL source (the quotient case's sums are
  // lowered before r2; the other cases are refused under either manifest).
  scoped_f22_manifest const manifest;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<std::pair<std::string_view, std::string_view>, 9> cases{{
    {"SELECT n_name, sum(n_nationkey) OVER (ORDER BY n_regionkey ROWS BETWEEN UNBOUNDED PRECEDING "
     "AND CURRENT ROW) AS s FROM nation",
     "need unique (PARTITION BY, ORDER BY) values"},
    {"SELECT o_orderkey, sum(o_totalprice) OVER (PARTITION BY o_custkey ORDER BY o_orderkey) AS s "
     "FROM orders WHERE o_custkey < 5",
     "GQE supports running windows only"},
    {"SELECT o_orderkey, max(o_totalprice) OVER (PARTITION BY o_custkey ORDER BY o_orderkey) AS m "
     "FROM orders WHERE o_custkey < 5",
     "GQE supports running windows only"},
    {"SELECT o_orderkey, sum(o_orderkey) OVER (PARTITION BY o_custkey ORDER BY o_orderkey ROWS "
     "BETWEEN 1 PRECEDING AND CURRENT ROW) AS s FROM orders WHERE o_custkey < 5",
     "GQE supports running windows only"},
    {"SELECT o_orderkey, avg(o_orderkey) OVER (PARTITION BY o_custkey ORDER BY o_orderkey) AS a "
     "FROM orders WHERE o_custkey < 5",
     "not yet supported in QEP lowering"},
    // r2: an integer computed by an aggregate (an unchecked grouped SUM can wrap in INT64)
    {"SELECT o_custkey, o_orderdate, min(sum(o_orderkey)) OVER (PARTITION BY o_custkey ORDER BY "
     "o_orderdate ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS m FROM orders WHERE "
     "o_custkey < 5 GROUP BY o_custkey, o_orderdate",
     "GQE supports running windows only"},
    // r3: an integer from a partition-only SUM window (an unchecked INT64 aggregate)
    {"SELECT o_orderkey, min(d) OVER (PARTITION BY o_custkey ORDER BY o_orderkey ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS lo FROM (SELECT o_custkey, o_orderkey, "
     "sum(o_orderkey) OVER (PARTITION BY o_custkey, o_orderdate) AS d FROM orders WHERE o_custkey "
     "< 5) AS x",
     "GQE supports running windows only"},
    // r3b: the partition-only SUM window as the ORDER BY key of a running MIN
    {"SELECT o_orderkey, min(o_orderkey) OVER (PARTITION BY o_custkey ORDER BY d, o_orderkey ROWS "
     "BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS lo FROM (SELECT o_custkey, o_orderkey, "
     "sum(o_orderkey) OVER (PARTITION BY o_custkey, o_orderdate) AS d FROM orders WHERE o_custkey "
     "< 5) AS x",
     "GQE supports running windows only"},
    // r2: a DOUBLE quotient of running DECIMAL sums (DuckDB keeps 0 / 0 = NaN for > 0)
    {"SELECT d FROM (SELECT o_orderdate AS d, CAST(sum(sum(o_totalprice)) OVER (PARTITION BY "
     "o_custkey ORDER BY o_orderdate ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS DOUBLE) / "
     "CAST(sum(sum(o_totalprice)) OVER (PARTITION BY o_custkey ORDER BY o_orderdate ROWS BETWEEN "
     "UNBOUNDED PRECEDING AND CURRENT ROW) AS DOUBLE) AS r FROM orders WHERE o_custkey = 4 GROUP "
     "BY o_custkey, o_orderdate ORDER BY d LIMIT 2) AS a WHERE r > 0",
     "GQE supports running windows only"},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * review-gcf-f32 r2 (Codex r1): the written NULL placement of sort keys holds on the GPU. cuDF's
 * null order says whether a NULL compares below (BEFORE) or above (AFTER) every value and a
 * DESCENDING key reverses it; the Substrait parser passed the SQL placement, so a written DESC
 * NULLS LAST sorted NULLs first and DESC NULLS FIRST last (a plain DESC, planned DESC NULLS FIRST,
 * came out right by the double inversion). gqe-cli now plans a plain DESC as DESC NULLS LAST
 * (DuckDB's default) and the parser translates the placement into cuDF's order. NULL keys come
 * from nations of region 2 without their region: every direction and placement, with and without
 * LIMIT (one key with LIMIT is the top-k), and Codex's F32 case, exact sums that tie (S - S = 0,
 * F32's lowered keys) ordered next by a SUM DESC NULLS LAST/FIRST with NULL sums (nations 4 and
 * 10 without customers). The expected tables come from
 * test/resource/gqex_tpch_sf0.01/r2_null_placement_duckdb.py (DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, KeepsWrittenNullPlacement)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 10> cases{{
    // null_desc_nulls_last
    {"SELECT t.n_name, t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN "
     "(SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = "
     "n.n_regionkey) AS t ORDER BY t.k DESC NULLS LAST, t.n_name LIMIT 12",
     "Results (12 rows):\n"
     "+----------------+---+\n"
     "| n_name         | k |\n"
     "+----------------+---+\n"
     "| EGYPT          | 4 |\n"
     "| IRAN           | 4 |\n"
     "| IRAQ           | 4 |\n"
     "| JORDAN         | 4 |\n"
     "| SAUDI ARABIA   | 4 |\n"
     "| FRANCE         | 3 |\n"
     "| GERMANY        | 3 |\n"
     "| ROMANIA        | 3 |\n"
     "| RUSSIA         | 3 |\n"
     "| UNITED KINGDOM | 3 |\n"
     "| ARGENTINA      | 1 |\n"
     "| BRAZIL         | 1 |\n"
     "+----------------+---+\n"},
    // null_desc_nulls_first
    {"SELECT t.n_name, t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN "
     "(SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = "
     "n.n_regionkey) AS t ORDER BY t.k DESC NULLS FIRST, t.n_name LIMIT 8",
     "Results (8 rows):\n"
     "+-----------+---+\n"
     "| n_name    | k |\n"
     "+-----------+---+\n"
     "| CHINA     |   |\n"
     "| INDIA     |   |\n"
     "| INDONESIA |   |\n"
     "| JAPAN     |   |\n"
     "| VIETNAM   |   |\n"
     "| EGYPT     | 4 |\n"
     "| IRAN      | 4 |\n"
     "| IRAQ      | 4 |\n"
     "+-----------+---+\n"},
    // null_desc_default
    {"SELECT t.n_name, t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN "
     "(SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = "
     "n.n_regionkey) AS t ORDER BY t.k DESC, t.n_name DESC",
     "Results (25 rows):\n"
     "+----------------+---+\n"
     "| n_name         | k |\n"
     "+----------------+---+\n"
     "| SAUDI ARABIA   | 4 |\n"
     "| JORDAN         | 4 |\n"
     "| IRAQ           | 4 |\n"
     "| IRAN           | 4 |\n"
     "| EGYPT          | 4 |\n"
     "| UNITED KINGDOM | 3 |\n"
     "| RUSSIA         | 3 |\n"
     "| ROMANIA        | 3 |\n"
     "| GERMANY        | 3 |\n"
     "| FRANCE         | 3 |\n"
     "| UNITED STATES  | 1 |\n"
     "| PERU           | 1 |\n"
     "| CANADA         | 1 |\n"
     "| BRAZIL         | 1 |\n"
     "| ARGENTINA      | 1 |\n"
     "| MOZAMBIQUE     | 0 |\n"
     "| MOROCCO        | 0 |\n"
     "| KENYA          | 0 |\n"
     "| ETHIOPIA       | 0 |\n"
     "| ALGERIA        | 0 |\n"
     "| VIETNAM        |   |\n"
     "| JAPAN          |   |\n"
     "| INDONESIA      |   |\n"
     "| INDIA          |   |\n"
     "| CHINA          |   |\n"
     "+----------------+---+\n"},
    // null_asc_nulls_first
    {"SELECT t.n_name, t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN "
     "(SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = "
     "n.n_regionkey) AS t ORDER BY t.k ASC NULLS FIRST, t.n_name DESC LIMIT 8",
     "Results (8 rows):\n"
     "+------------+---+\n"
     "| n_name     | k |\n"
     "+------------+---+\n"
     "| VIETNAM    |   |\n"
     "| JAPAN      |   |\n"
     "| INDONESIA  |   |\n"
     "| INDIA      |   |\n"
     "| CHINA      |   |\n"
     "| MOZAMBIQUE | 0 |\n"
     "| MOROCCO    | 0 |\n"
     "| KENYA      | 0 |\n"
     "+------------+---+\n"},
    // null_asc_nulls_last
    {"SELECT t.n_name, t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN "
     "(SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = "
     "n.n_regionkey) AS t ORDER BY t.k ASC NULLS LAST, t.n_name",
     "Results (25 rows):\n"
     "+----------------+---+\n"
     "| n_name         | k |\n"
     "+----------------+---+\n"
     "| ALGERIA        | 0 |\n"
     "| ETHIOPIA       | 0 |\n"
     "| KENYA          | 0 |\n"
     "| MOROCCO        | 0 |\n"
     "| MOZAMBIQUE     | 0 |\n"
     "| ARGENTINA      | 1 |\n"
     "| BRAZIL         | 1 |\n"
     "| CANADA         | 1 |\n"
     "| PERU           | 1 |\n"
     "| UNITED STATES  | 1 |\n"
     "| FRANCE         | 3 |\n"
     "| GERMANY        | 3 |\n"
     "| ROMANIA        | 3 |\n"
     "| RUSSIA         | 3 |\n"
     "| UNITED KINGDOM | 3 |\n"
     "| EGYPT          | 4 |\n"
     "| IRAN           | 4 |\n"
     "| IRAQ           | 4 |\n"
     "| JORDAN         | 4 |\n"
     "| SAUDI ARABIA   | 4 |\n"
     "| CHINA          |   |\n"
     "| INDIA          |   |\n"
     "| INDONESIA      |   |\n"
     "| JAPAN          |   |\n"
     "| VIETNAM        |   |\n"
     "+----------------+---+\n"},
    // null_top_k_desc_nulls_last
    {"SELECT t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN (SELECT "
     "r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = n.n_regionkey) AS t "
     "ORDER BY t.k DESC NULLS LAST LIMIT 6",
     "Results (6 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "| 4 |\n"
     "| 4 |\n"
     "| 4 |\n"
     "| 4 |\n"
     "| 4 |\n"
     "| 3 |\n"
     "+---+\n"},
    // null_top_k_desc_nulls_first
    {"SELECT t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN (SELECT "
     "r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = n.n_regionkey) AS t "
     "ORDER BY t.k DESC NULLS FIRST LIMIT 6",
     "Results (6 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "|   |\n"
     "|   |\n"
     "|   |\n"
     "|   |\n"
     "|   |\n"
     "| 4 |\n"
     "+---+\n"},
    // null_top_k_asc_nulls_first
    {"SELECT t.k FROM (SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN (SELECT "
     "r_regionkey FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = n.n_regionkey) AS t "
     "ORDER BY t.k NULLS FIRST LIMIT 6",
     "Results (6 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "|   |\n"
     "|   |\n"
     "|   |\n"
     "|   |\n"
     "|   |\n"
     "| 0 |\n"
     "+---+\n"},
    // f32_tie_then_sum_desc_nulls_last
    {"WITH a AS (SELECT c_nationkey AS an, SUM(c_acctbal) AS s1 FROM customer WHERE c_nationkey "
     "NOT IN (4, 10) GROUP BY c_nationkey), b AS (SELECT c_nationkey AS bn, SUM(c_acctbal) AS s2 "
     "FROM customer WHERE c_nationkey NOT IN (4, 10) GROUP BY c_nationkey) SELECT n_nationkey, s1, "
     "COALESCE(s1, 0) - COALESCE(s2, 0) AS net FROM nation LEFT JOIN a ON an = n_nationkey LEFT "
     "JOIN b ON bn = n_nationkey ORDER BY net DESC, s1 DESC NULLS LAST, n_nationkey",
     "Results (25 rows):\n"
     "+-------------+-----------+-----+\n"
     "| n_nationkey | s1        | net |\n"
     "+-------------+-----------+-----+\n"
     "| 15          | 394881.83 | 0.0 |\n"
     "| 20          | 368211.36 | 0.0 |\n"
     "| 12          | 332485.08 | 0.0 |\n"
     "| 9           | 328113.13 | 0.0 |\n"
     "| 18          | 291863.05 | 0.0 |\n"
     "| 1           | 286203.34 | 0.0 |\n"
     "| 16          | 284258.05 | 0.0 |\n"
     "| 3           | 284011.99 | 0.0 |\n"
     "| 8           | 274001.82 | 0.0 |\n"
     "| 21          | 273301.81 | 0.0 |\n"
     "| 11          | 267563.05 | 0.0 |\n"
     "| 22          | 254970.92 | 0.0 |\n"
     "| 19          | 252226.32 | 0.0 |\n"
     "| 0           | 248180.19 | 0.0 |\n"
     "| 2           | 247200.27 | 0.0 |\n"
     "| 14          | 245055.5  | 0.0 |\n"
     "| 7           | 243965.66 | 0.0 |\n"
     "| 17          | 240871.6  | 0.0 |\n"
     "| 13          | 226043.98 | 0.0 |\n"
     "| 23          | 214384.24 | 0.0 |\n"
     "| 24          | 206281.72 | 0.0 |\n"
     "| 5           | 201760.97 | 0.0 |\n"
     "| 6           | 140663.2  | 0.0 |\n"
     "| 4           |           | 0.0 |\n"
     "| 10          |           | 0.0 |\n"
     "+-------------+-----------+-----+\n"},
    // f32_tie_then_sum_desc_nulls_first
    {"WITH a AS (SELECT c_nationkey AS an, SUM(c_acctbal) AS s1 FROM customer WHERE c_nationkey "
     "NOT IN (4, 10) GROUP BY c_nationkey), b AS (SELECT c_nationkey AS bn, SUM(c_acctbal) AS s2 "
     "FROM customer WHERE c_nationkey NOT IN (4, 10) GROUP BY c_nationkey) SELECT n_nationkey, s1, "
     "COALESCE(s1, 0) - COALESCE(s2, 0) AS net FROM nation LEFT JOIN a ON an = n_nationkey LEFT "
     "JOIN b ON bn = n_nationkey ORDER BY net DESC, s1 DESC NULLS FIRST, n_nationkey LIMIT 4",
     "Results (4 rows):\n"
     "+-------------+-----------+-----+\n"
     "| n_nationkey | s1        | net |\n"
     "+-------------+-----------+-----+\n"
     "| 4           |           | 0.0 |\n"
     "| 10          |           | 0.0 |\n"
     "| 15          | 394881.83 | 0.0 |\n"
     "| 20          | 368211.36 | 0.0 |\n"
     "+-------------+-----------+-----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F33 (experiment/design/F33-Q87-DATE-DAYS.md): DATE ± INTEGER days. DuckDB adds an INTEGER number
 * of days to a DATE with a DATE result; DataFusion coerces the count to an interval literal, which
 * GQE's Substrait parser could not read (Prod-DS query_87, `d3.d_date > d1.d_date + 5`: "cannot
 * parse literal expression with type 36"). gqe-cli now sends `gqe_date_add_days(d, n)` for a DATE
 * column and a constant INTEGER n, |n| <= 106751, which GQE evaluates with DuckDB's range check
 * (`cudf::minmax`, then `cudf::binary_operation` with a duration_D scalar). The cases shift
 * o_orderdate in query_87's inner-join residual form (F8 filters it after the join), as DATE
 * outputs, in WHERE with the count first, in BETWEEN bounds (one reached exactly), in a CASE and a
 * GROUP BY key, in aggregates, over NULL dates from a LEFT join, and by the largest count. The
 * expected tables come from test/resource/gqex_tpch_sf0.01/f33_date_days_duckdb.py (DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDateDays)
{
  constexpr std::array<exact_case, 9> cases{{
    // date_days_join_residual
    {"SELECT a.o_orderkey AS ak, b.o_orderkey AS bk, b.o_orderdate AS bd FROM orders AS a JOIN "
     "orders AS b ON a.o_custkey = b.o_custkey AND b.o_orderdate > a.o_orderdate + 5 WHERE "
     "a.o_custkey < 20 ORDER BY ak, bk LIMIT 40",
     "Results (40 rows):\n"
     "+-----+-------+------------+\n"
     "| ak  | bk    | bd         |\n"
     "+-----+-------+------------+\n"
     "| 102 | 30242 | 1998-04-21 |\n"
     "| 102 | 44803 | 1998-07-27 |\n"
     "| 102 | 50369 | 1998-02-07 |\n"
     "| 164 | 102   | 1997-05-09 |\n"
     "| 164 | 22625 | 1994-10-01 |\n"
     "| 164 | 28288 | 1996-03-16 |\n"
     "| 164 | 30242 | 1998-04-21 |\n"
     "| 164 | 35429 | 1996-10-28 |\n"
     "| 164 | 44803 | 1998-07-27 |\n"
     "| 164 | 50369 | 1998-02-07 |\n"
     "| 164 | 53153 | 1994-09-24 |\n"
     "| 164 | 59328 | 1997-03-31 |\n"
     "| 320 | 739   | 1998-05-31 |\n"
     "| 320 | 28417 | 1998-01-25 |\n"
     "| 320 | 54018 | 1998-06-24 |\n"
     "| 320 | 54404 | 1998-02-13 |\n"
     "| 353 | 1669  | 1997-06-09 |\n"
     "| 353 | 8193  | 1997-08-09 |\n"
     "| 353 | 9954  | 1994-06-20 |\n"
     "| 353 | 14885 | 1997-09-21 |\n"
     "| 353 | 17056 | 1998-07-24 |\n"
     "| 353 | 25665 | 1996-08-01 |\n"
     "| 353 | 38561 | 1995-08-31 |\n"
     "| 353 | 39174 | 1997-06-14 |\n"
     "| 353 | 47206 | 1996-01-26 |\n"
     "| 353 | 48705 | 1996-03-17 |\n"
     "| 353 | 53701 | 1998-02-23 |\n"
     "| 353 | 54533 | 1995-12-19 |\n"
     "| 353 | 54723 | 1994-01-16 |\n"
     "| 353 | 55043 | 1997-02-26 |\n"
     "| 353 | 55975 | 1998-02-10 |\n"
     "| 353 | 56964 | 1998-01-12 |\n"
     "| 353 | 57702 | 1996-10-08 |\n"
     "| 353 | 58246 | 1994-07-23 |\n"
     "| 353 | 59011 | 1998-06-02 |\n"
     "| 739 | 54018 | 1998-06-24 |\n"
     "| 896 | 5507  | 1998-05-28 |\n"
     "| 896 | 7621  | 1997-04-02 |\n"
     "| 896 | 16228 | 1997-10-27 |\n"
     "| 896 | 24678 | 1997-07-27 |\n"
     "+-----+-------+------------+\n"},
    // date_days_outputs
    {"SELECT o_orderkey, o_orderdate, o_orderdate + 5 AS plus5, o_orderdate - 30 AS minus30, "
     "o_orderdate + (-1) AS minus1 FROM orders WHERE 5 + o_orderdate < DATE '1992-01-08' ORDER BY "
     "o_orderkey",
     "Results (14 rows):\n"
     "+------------+-------------+------------+------------+------------+\n"
     "| o_orderkey | o_orderdate | plus5      | minus30    | minus1     |\n"
     "+------------+-------------+------------+------------+------------+\n"
     "| 1248       | 1992-01-02  | 1992-01-07 | 1991-12-03 | 1992-01-01 |\n"
     "| 3139       | 1992-01-02  | 1992-01-07 | 1991-12-03 | 1992-01-01 |\n"
     "| 3271       | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 3712       | 1992-01-02  | 1992-01-07 | 1991-12-03 | 1992-01-01 |\n"
     "| 5607       | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 20742      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 23010      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 27015      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 27137      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 37543      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 45697      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "| 51648      | 1992-01-02  | 1992-01-07 | 1991-12-03 | 1992-01-01 |\n"
     "| 53988      | 1992-01-02  | 1992-01-07 | 1991-12-03 | 1992-01-01 |\n"
     "| 59718      | 1992-01-01  | 1992-01-06 | 1991-12-02 | 1991-12-31 |\n"
     "+------------+-------------+------------+------------+------------+\n"},
    // date_days_between
    {"SELECT count(*) AS c, min(b.o_orderdate) AS lo, max(b.o_orderdate) AS hi FROM orders AS a "
     "JOIN orders AS b ON a.o_custkey = b.o_custkey AND b.o_orderdate BETWEEN a.o_orderdate AND "
     "a.o_orderdate + 30 WHERE a.o_orderkey <> b.o_orderkey",
     "Results (1 rows):\n"
     "+------+------------+------------+\n"
     "| c    | lo         | hi         |\n"
     "+------+------------+------------+\n"
     "| 3085 | 1992-01-04 | 1998-07-31 |\n"
     "+------+------------+------------+\n"},
    // date_days_between_exact
    {"SELECT o_orderkey, o_orderdate FROM orders WHERE DATE '1992-01-31' BETWEEN o_orderdate AND "
     "o_orderdate + 30 AND o_orderdate < DATE '1992-01-02' ORDER BY o_orderkey",
     "Results (9 rows):\n"
     "+------------+-------------+\n"
     "| o_orderkey | o_orderdate |\n"
     "+------------+-------------+\n"
     "| 3271       | 1992-01-01  |\n"
     "| 5607       | 1992-01-01  |\n"
     "| 20742      | 1992-01-01  |\n"
     "| 23010      | 1992-01-01  |\n"
     "| 27015      | 1992-01-01  |\n"
     "| 27137      | 1992-01-01  |\n"
     "| 37543      | 1992-01-01  |\n"
     "| 45697      | 1992-01-01  |\n"
     "| 59718      | 1992-01-01  |\n"
     "+------------+-------------+\n"},
    // date_days_case_group
    {"SELECT CASE WHEN o_orderdate + 5 > DATE '1998-08-01' THEN 'late' ELSE 'early' END AS k, "
     "count(*) AS c FROM orders GROUP BY k ORDER BY k",
     "Results (2 rows):\n"
     "+-------+-------+\n"
     "| k     | c     |\n"
     "+-------+-------+\n"
     "| early | 14957 |\n"
     "| late  | 43    |\n"
     "+-------+-------+\n"},
    // date_days_group_key
    {"SELECT o_orderdate + 7 AS w, count(*) AS c FROM orders WHERE o_orderdate < DATE '1992-01-06' "
     "GROUP BY o_orderdate + 7 ORDER BY w",
     "Results (5 rows):\n"
     "+------------+----+\n"
     "| w          | c  |\n"
     "+------------+----+\n"
     "| 1992-01-08 | 9  |\n"
     "| 1992-01-09 | 5  |\n"
     "| 1992-01-10 | 8  |\n"
     "| 1992-01-11 | 11 |\n"
     "| 1992-01-12 | 7  |\n"
     "+------------+----+\n"},
    // date_days_aggregates
    {"SELECT min(o_orderdate - 3) AS lo, max(o_orderdate + 3) AS hi, count(DISTINCT o_orderdate + "
     "1) AS days FROM orders",
     "Results (1 rows):\n"
     "+------------+------------+------+\n"
     "| lo         | hi         | days |\n"
     "+------------+------------+------+\n"
     "| 1991-12-29 | 1998-08-05 | 2401 |\n"
     "+------------+------------+------+\n"},
    // date_days_left_join_nulls
    {"SELECT c.c_custkey, o.o_orderkey, o.o_orderdate + 5 AS shipped FROM customer AS c LEFT JOIN "
     "orders AS o ON o.o_custkey = c.c_custkey AND o.o_orderdate < DATE '1992-06-01' WHERE "
     "c.c_custkey < 30 ORDER BY c.c_custkey, o.o_orderkey",
     "Results (38 rows):\n"
     "+-----------+------------+------------+\n"
     "| c_custkey | o_orderkey | shipped    |\n"
     "+-----------+------------+------------+\n"
     "| 1         |            |            |\n"
     "| 2         |            |            |\n"
     "| 3         |            |            |\n"
     "| 4         | 10688      | 1992-05-18 |\n"
     "| 4         | 22466      | 1992-04-03 |\n"
     "| 5         | 52673      | 1992-05-14 |\n"
     "| 6         |            |            |\n"
     "| 7         | 33443      | 1992-05-09 |\n"
     "| 7         | 37634      | 1992-05-27 |\n"
     "| 7         | 57767      | 1992-04-17 |\n"
     "| 8         | 17862      | 1992-05-13 |\n"
     "| 9         |            |            |\n"
     "| 10        | 16548      | 1992-02-11 |\n"
     "| 10        | 20964      | 1992-04-05 |\n"
     "| 10        | 55749      | 1992-05-09 |\n"
     "| 11        |            |            |\n"
     "| 12        |            |            |\n"
     "| 13        | 16257      | 1992-05-11 |\n"
     "| 13        | 57157      | 1992-03-03 |\n"
     "| 14        | 11011      | 1992-05-19 |\n"
     "| 14        | 15616      | 1992-03-29 |\n"
     "| 15        |            |            |\n"
     "| 16        |            |            |\n"
     "| 17        |            |            |\n"
     "| 18        |            |            |\n"
     "| 19        | 16064      | 1992-01-10 |\n"
     "| 20        | 15367      | 1992-03-21 |\n"
     "| 20        | 56358      | 1992-03-07 |\n"
     "| 21        |            |            |\n"
     "| 22        | 36644      | 1992-05-19 |\n"
     "| 23        |            |            |\n"
     "| 24        |            |            |\n"
     "| 25        | 56453      | 1992-04-17 |\n"
     "| 26        |            |            |\n"
     "| 27        |            |            |\n"
     "| 28        | 45415      | 1992-03-12 |\n"
     "| 29        | 19044      | 1992-04-17 |\n"
     "| 29        | 42212      | 1992-04-28 |\n"
     "+-----------+------------+------------+\n"},
    // date_days_largest_count
    {"SELECT o_orderkey, o_orderdate + 106751 AS far, o_orderdate - 106751 AS near FROM orders "
     "WHERE o_orderkey < 5 ORDER BY o_orderkey",
     "Results (4 rows):\n"
     "+------------+------------+------------+\n"
     "| o_orderkey | far        | near       |\n"
     "+------------+------------+------------+\n"
     "| 1          | 2288-04-11 | 1703-09-24 |\n"
     "| 2          | 2289-03-11 | 1704-08-23 |\n"
     "| 3          | 2286-01-22 | 1701-07-06 |\n"
     "| 4          | 2288-01-19 | 1703-07-03 |\n"
     "+------------+------------+------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F33: every other DATE arithmetic over a column is refused before GQE sees it: an INTERVAL
 * (DuckDB's result is a TIMESTAMP), a BIGINT count (DuckDB has no DATE + BIGINT), a day count from
 * a column, a count beyond 106751 days, a fractional interval count (G-CF r2) and a written call of
 * the internal function. F33 r1 (Codex review-f33-r1): also a BIGINT cast of an INTEGER count in
 * query_87's join residual, and a CASE or COALESCE that merges DATE + 5 with a DATE + INTERVAL
 * (a TIMESTAMP in DuckDB). F33 r2 (Codex review-f33-r2): a constant DATE + INTERVAL anywhere but as
 * a comparison operand, also beneath the DATE operand of a shift.
 */
TEST_F(QepFlightSqlTpchTest, RejectsDateArithmeticOutsideDays)
{
  constexpr std::array<std::pair<std::string_view, std::string_view>, 10> cases{{
    {"SELECT o_orderkey, o_orderdate + INTERVAL '5 days' AS p FROM orders WHERE o_orderkey < 5",
     "DuckDB's DATE ± INTERVAL is a TIMESTAMP"},
    // F33 r1 (Codex review-f33-r1): a BIGINT cast of an INTEGER count is a BIGINT in DuckDB.
    {"SELECT a.o_orderkey AS ak FROM orders AS a JOIN orders AS b ON a.o_custkey = b.o_custkey AND "
     "b.o_orderdate > a.o_orderdate + 5::INTEGER::BIGINT WHERE a.o_orderkey < 5",
     "DuckDB adds only an INTEGER number of days to a DATE"},
    // F33 r1: DuckDB's CASE and COALESCE of DATE + 5 and DATE + INTERVAL are TIMESTAMPs.
    {"SELECT o_orderkey, CASE WHEN o_orderkey = 1 THEN o_orderdate + 5 ELSE DATE '1999-01-01' + "
     "INTERVAL '1 day' END AS p FROM orders WHERE o_orderkey < 5",
     "DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP"},
    {"SELECT o_orderkey, COALESCE(o_orderdate + 5, DATE '1999-01-01' + INTERVAL '1 day') AS p "
     "FROM orders WHERE o_orderkey < 5",
     "DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP"},
    // F33 r2 (Codex review-f33-r2): a TIMESTAMP in DuckDB beneath the shifted DATE operand.
    {"SELECT o_orderkey, COALESCE(o_orderdate, DATE '1999-01-01' + INTERVAL '1 day') + 5 AS p FROM "
     "orders WHERE o_orderkey < 5",
     "DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP"},
    {"SELECT o_orderkey, o_orderdate + CAST(5 AS BIGINT) AS p FROM orders WHERE o_orderkey < 5",
     "DuckDB adds only an INTEGER number of days to a DATE"},
    {"SELECT o_orderkey, o_orderdate + o_shippriority AS p FROM orders WHERE o_orderkey < 5",
     "a day count that is not a constant"},
    {"SELECT o_orderkey, o_orderdate + 106752 AS p FROM orders WHERE o_orderkey < 5",
     "at most 106751 days"},
    {"SELECT o_orderkey, o_orderdate + INTERVAL '0.5' MONTH AS p FROM orders WHERE o_orderkey < 5",
     "it accepts only a written integer count of each unit"},
    {"SELECT o_orderkey, gqe_date_add_days(o_orderdate, 5) AS p FROM orders WHERE o_orderkey < 5",
     "GQE plans gqe_date_add_days only for DATE ± INTEGER"},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

namespace {

/** @brief Sets an environment variable for gqe-cli for one scope and removes it afterwards. */
class scoped_client_env {
 public:
  explicit scoped_client_env(char const* name) : _name(name) { setenv(_name, "1", 1); }
  ~scoped_client_env() { unsetenv(_name); }
  scoped_client_env(scoped_client_env const&)            = delete;
  scoped_client_env& operator=(scoped_client_env const&) = delete;

 private:
  char const* _name;
};

/** @brief The record batch count that gqe-cli printed (`gqe_result_batches: <n>`), or -1. */
[[nodiscard]] long result_batches(std::string const& output)
{
  constexpr std::string_view prefix = "gqe_result_batches: ";
  auto const at                     = output.find(prefix);
  if (at == std::string::npos) { return -1; }
  long count       = -1;
  auto const first = output.data() + at + prefix.size();
  std::from_chars(first, output.data() + output.size(), count);
  return count;
}

/** @brief The trimmed cells of gqe-cli's printed result rows (without the header row). */
[[nodiscard]] std::vector<std::vector<std::string>> printed_rows(std::string const& output)
{
  std::vector<std::vector<std::string>> rows;
  std::istringstream lines(output);
  std::string line;
  bool header = true;
  while (std::getline(lines, line)) {
    if (!line.starts_with('|')) { continue; }
    if (header) {
      header = false;
      continue;
    }
    std::vector<std::string> cells;
    std::istringstream parts(line.substr(1));
    std::string cell;
    while (std::getline(parts, cell, '|')) {
      auto const first = cell.find_first_not_of(' ');
      auto const last  = cell.find_last_not_of(' ');
      cells.push_back(first == std::string::npos ? "" : cell.substr(first, last - first + 1));
    }
    rows.push_back(std::move(cells));
  }
  return rows;
}

}  // namespace

/**
 * F15: the node manager serves a result as zero-copy slices of the merged batch, one Flight
 * message each, instead of one message (KNOWN-GQE-LIMITS B-17: J50/J100 exceeded the client's 512
 * MiB). The test harness sets the internal hook GQE_TEST_RESULT_SLICE_BYTES=1024, so fixture
 * results of a few KiB arrive in several messages; gqe-cli reports the count with
 * GQE_CLI_PRINT_RESULT_BATCHES. Rows and order are exactly DuckDB 1.5.6's.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesResultsInSeveralMessages)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  scoped_client_env const print_batches("GQE_CLI_PRINT_RESULT_BATCHES");
  struct sliced_case {
    std::string_view sql;
    std::string_view expected;
    long min_batches;
    long max_batches;
  };
  std::array<sliced_case, 3> const cases{{
    // customer_multi: about 2.5 KiB, several messages
    {"SELECT c_custkey, c_name, c_nationkey FROM customer WHERE c_custkey <= 60 ORDER BY "
     "c_custkey",
     "Results (60 rows):\n"
     "+-----------+--------------------+-------------+\n"
     "| c_custkey | c_name             | c_nationkey |\n"
     "+-----------+--------------------+-------------+\n"
     "| 1         | Customer#000000001 | 15          |\n"
     "| 2         | Customer#000000002 | 13          |\n"
     "| 3         | Customer#000000003 | 1           |\n"
     "| 4         | Customer#000000004 | 4           |\n"
     "| 5         | Customer#000000005 | 3           |\n"
     "| 6         | Customer#000000006 | 20          |\n"
     "| 7         | Customer#000000007 | 18          |\n"
     "| 8         | Customer#000000008 | 17          |\n"
     "| 9         | Customer#000000009 | 8           |\n"
     "| 10        | Customer#000000010 | 5           |\n"
     "| 11        | Customer#000000011 | 23          |\n"
     "| 12        | Customer#000000012 | 13          |\n"
     "| 13        | Customer#000000013 | 3           |\n"
     "| 14        | Customer#000000014 | 1           |\n"
     "| 15        | Customer#000000015 | 23          |\n"
     "| 16        | Customer#000000016 | 10          |\n"
     "| 17        | Customer#000000017 | 2           |\n"
     "| 18        | Customer#000000018 | 6           |\n"
     "| 19        | Customer#000000019 | 18          |\n"
     "| 20        | Customer#000000020 | 22          |\n"
     "| 21        | Customer#000000021 | 8           |\n"
     "| 22        | Customer#000000022 | 3           |\n"
     "| 23        | Customer#000000023 | 3           |\n"
     "| 24        | Customer#000000024 | 13          |\n"
     "| 25        | Customer#000000025 | 12          |\n"
     "| 26        | Customer#000000026 | 22          |\n"
     "| 27        | Customer#000000027 | 3           |\n"
     "| 28        | Customer#000000028 | 8           |\n"
     "| 29        | Customer#000000029 | 0           |\n"
     "| 30        | Customer#000000030 | 1           |\n"
     "| 31        | Customer#000000031 | 23          |\n"
     "| 32        | Customer#000000032 | 15          |\n"
     "| 33        | Customer#000000033 | 17          |\n"
     "| 34        | Customer#000000034 | 15          |\n"
     "| 35        | Customer#000000035 | 17          |\n"
     "| 36        | Customer#000000036 | 21          |\n"
     "| 37        | Customer#000000037 | 8           |\n"
     "| 38        | Customer#000000038 | 12          |\n"
     "| 39        | Customer#000000039 | 2           |\n"
     "| 40        | Customer#000000040 | 3           |\n"
     "| 41        | Customer#000000041 | 10          |\n"
     "| 42        | Customer#000000042 | 5           |\n"
     "| 43        | Customer#000000043 | 19          |\n"
     "| 44        | Customer#000000044 | 16          |\n"
     "| 45        | Customer#000000045 | 9           |\n"
     "| 46        | Customer#000000046 | 6           |\n"
     "| 47        | Customer#000000047 | 2           |\n"
     "| 48        | Customer#000000048 | 0           |\n"
     "| 49        | Customer#000000049 | 10          |\n"
     "| 50        | Customer#000000050 | 6           |\n"
     "| 51        | Customer#000000051 | 12          |\n"
     "| 52        | Customer#000000052 | 11          |\n"
     "| 53        | Customer#000000053 | 15          |\n"
     "| 54        | Customer#000000054 | 4           |\n"
     "| 55        | Customer#000000055 | 10          |\n"
     "| 56        | Customer#000000056 | 10          |\n"
     "| 57        | Customer#000000057 | 21          |\n"
     "| 58        | Customer#000000058 | 13          |\n"
     "| 59        | Customer#000000059 | 1           |\n"
     "| 60        | Customer#000000060 | 12          |\n"
     "+-----------+--------------------+-------------+\n",
     2,
     1000},
    // region_single: under 1 KiB, one message
    {"SELECT r_regionkey, r_name FROM region ORDER BY r_regionkey",
     "Results (5 rows):\n"
     "+-------------+-------------+\n"
     "| r_regionkey | r_name      |\n"
     "+-------------+-------------+\n"
     "| 0           | AFRICA      |\n"
     "| 1           | AMERICA     |\n"
     "| 2           | ASIA        |\n"
     "| 3           | EUROPE      |\n"
     "| 4           | MIDDLE EAST |\n"
     "+-------------+-------------+\n",
     1,
     1},
    // empty: no rows (at most one message, which carries the schema)
    {"SELECT n_nationkey, n_name FROM nation WHERE n_nationkey < 0", "Results (0 rows):\n", 0, 1},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_EQ(exit_code, 0) << "Query failed: " << query.sql << "\nOutput:\n" << output;
    if (exit_code != 0) { continue; }
    EXPECT_NE(output.find(query.expected), std::string::npos)
      << "Expected:\n"
      << query.expected << "for: " << query.sql << "\nOutput:\n"
      << output;
    auto const batches = result_batches(output);
    EXPECT_GE(batches, query.min_batches) << query.sql << "\nOutput:\n" << output;
    EXPECT_LE(batches, query.max_batches) << query.sql << "\nOutput:\n" << output;
  }

  // All 15,000 orders (about 1 MiB) in hundreds of messages: count, order, sums and the first and
  // last rows as in DuckDB 1.5.6 (count 15000, sum(o_orderkey) 449872500, sum(o_custkey)
  // 11331746; o_orderkey is unique).
  auto const sql = "SELECT o_orderkey, o_custkey, o_comment FROM orders ORDER BY o_orderkey";
  auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
  ASSERT_EQ(exit_code, 0) << output.substr(0, 2000);
  EXPECT_NE(output.find("Results (15000 rows):"), std::string::npos) << output.substr(0, 2000);
  EXPECT_GE(result_batches(output), 100) << output.substr(0, 2000);
  auto const rows = printed_rows(output);
  ASSERT_EQ(rows.size(), 15000u);
  std::int64_t key_sum = 0, customer_sum = 0, previous = 0;
  bool ordered = true;
  for (auto const& row : rows) {
    ASSERT_EQ(row.size(), 3u);
    auto const key = std::stoll(row[0]);
    ordered        = ordered && key > previous;
    previous       = key;
    key_sum += key;
    customer_sum += std::stoll(row[1]);
  }
  EXPECT_TRUE(ordered);
  EXPECT_EQ(key_sum, 449872500);
  EXPECT_EQ(customer_sum, 11331746);
  EXPECT_EQ(rows.front(),
            (std::vector<std::string>{"1", "370", "ly express platelets. deposits acc"}));
  EXPECT_EQ(rows[rows.size() - 2],
            (std::vector<std::string>{"59975", "706", "auternes doze ruthlessly quickly expres"}));
  EXPECT_EQ(rows.back(),
            (std::vector<std::string>{"60000", "1426", "s affix furiously along the carefully b"}));
}

/**
 * CP7 result path v3 (experiment/design/PERF-CP7-RESULTPATH.md): results travel from the task
 * managers through a region of the shared segment by default (`use_shared_memory_results`), and
 * over gRPC with the switch off, exactly as before. Every case prints byte-identical output on both
 * paths; the harness's GQE_TEST_TASK_RESULT_SLICE_BYTES=1024 cuts each result into many slices.
 * The segment's memory returning after each result, the fault cases (error mid-stream, cancel,
 * failed region allocation) need their own node manager and are in flight_sql_lifecycle_test.
 */
class FlightSqlResultPath : public QepFlightSqlTpchTest {
 protected:
  /// gqe-cli's output for @p sql with the shared-memory result path on or off.
  [[nodiscard]] std::string output_with(std::string_view sql, bool shared_memory)
  {
    scoped_session_option const option(g_config.client_bin,
                                       g_server.port(),
                                       "use_shared_memory_results",
                                       shared_memory ? "true" : "false");
    EXPECT_TRUE(option.is_set()) << option.error_output();
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_EQ(exit_code, 0) << sql << "\nOutput:\n" << output.substr(0, 2000);
    return output;
  }

  /// Checks that @p sql prints the same on both paths and returns the output.
  std::string expect_same_on_both_paths(std::string_view sql)
  {
    auto const shared = output_with(sql, true);
    auto const grpc   = output_with(sql, false);
    EXPECT_EQ(shared, grpc) << sql;
    return shared;
  }
};

// All 15,000 orders in many slices: identical on both paths, and the fetched rows are exactly
// COUNT(*) (q00: full fetch).
TEST_F(FlightSqlResultPath, LargeResultManySlices)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  auto const output = expect_same_on_both_paths(
    "SELECT o_orderkey, o_custkey, o_totalprice, o_orderdate, o_comment "
    "FROM orders ORDER BY o_orderkey");
  auto const rows  = printed_rows(output);
  auto const count = output_with("SELECT COUNT(*) AS n FROM orders", true);
  EXPECT_NE(count.find("| 15000 |"), std::string::npos) << count;
  EXPECT_EQ(rows.size(), 15000U);
  // An aggregate (its own result views), with exact aggregates only: a DOUBLE SUM may differ in
  // its last digits from run to run (accumulation order), whatever the result path.
  std::ignore = expect_same_on_both_paths(
    "SELECT o_custkey, COUNT(*) AS n, MIN(o_totalprice) AS lo, MAX(o_totalprice) AS hi, "
    "SUM(o_orderkey) AS keys FROM orders GROUP BY o_custkey ORDER BY o_custkey");
  // An unordered scan (several partitions' views): every row is fetched, exactly COUNT(*).
  auto const unordered =
    printed_rows(output_with("SELECT o_orderkey, o_comment FROM orders WHERE o_custkey > 0", true));
  auto const unordered_count =
    output_with("SELECT COUNT(*) AS n FROM orders WHERE o_custkey > 0", true);
  EXPECT_NE(unordered_count.find("| 15000 |"), std::string::npos) << unordered_count;
  EXPECT_EQ(unordered.size(), 15000U);
}

// No rows, on an empty and a non-empty input: the schema-only slice, identical on both paths.
TEST_F(FlightSqlResultPath, EmptyResult)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  auto const output =
    expect_same_on_both_paths("SELECT n_nationkey, n_name FROM nation WHERE n_nationkey < 0");
  EXPECT_NE(output.find("Results (0 rows):"), std::string::npos) << output;
  std::ignore = expect_same_on_both_paths("SELECT COUNT(*) AS n FROM nation WHERE n_nationkey < 0");
}

// A region bound below the smallest region gives none: the result takes the gRPC path, identical.
TEST_F(FlightSqlResultPath, RegionBoundBelowMinimumFallsBack)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  auto const sql      = "SELECT o_orderkey, o_comment FROM orders ORDER BY o_orderkey";
  auto const expected = output_with(sql, false);
  scoped_session_option const bound(
    g_config.client_bin, g_server.port(), "result_region_max_bytes", "1048576");
  ASSERT_TRUE(bound.is_set()) << bound.error_output();
  EXPECT_EQ(output_with(sql, true), expected);
}

// Concurrent clients: every result is exactly the one each query prints alone.
TEST_F(FlightSqlResultPath, ConcurrentRequests)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  std::array<std::string_view, 4> const queries{
    "SELECT o_orderkey, o_comment FROM orders ORDER BY o_orderkey",
    "SELECT c_custkey, c_name, c_address FROM customer ORDER BY c_custkey",
    "SELECT p_partkey, p_name, p_comment FROM part ORDER BY p_partkey",
    "SELECT n_nationkey, n_name FROM nation WHERE n_nationkey < 0"};
  std::vector<std::string> alone;
  for (auto const sql : queries) {
    alone.push_back(output_with(sql, false));
  }
  for (int round = 0; round < 3; ++round) {
    std::vector<std::future<std::pair<int, std::string>>> runs;
    for (auto const sql : queries) {
      runs.push_back(std::async(
        std::launch::async, [sql] { return run_sql(g_config.client_bin, g_server.port(), sql); }));
    }
    for (std::size_t i = 0; i < runs.size(); ++i) {
      auto [exit_code, output] = runs[i].get();
      EXPECT_EQ(exit_code, 0) << queries[i] << "\nOutput:\n" << output.substr(0, 2000);
      EXPECT_EQ(output, alone[i]) << "round " << round << ": " << queries[i];
    }
  }
}

/**
 * F14: casts to VARCHAR on the GPU as in DuckDB 1.5.6: a signed integer becomes its decimal text
 * (cuDF from_integers), including the BIGINT and INTEGER extremes and NULL, and a string is copied.
 * The shapes of Prod-DS query_join_J50/J100/J200 (LENGTH(CAST(x AS VARCHAR))), query_1 (min over
 * VARCHAR(8)) and query_78 (UNION ALL of VARCHAR and INTEGER coerces the INTEGER to VARCHAR).
 * Before F14 cuDF refused the cast ("Unary cast type must be fixed-width"). The expected tables
 * come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesCastsToVarchar)
{
  constexpr std::array<exact_case, 6> cases{{
    // int_to_varchar: BIGINT, INTEGER and negative values
    {"SELECT n_nationkey, CAST(n_nationkey AS VARCHAR) AS b, CAST(CAST(n_regionkey AS INTEGER) "
     "AS VARCHAR) AS i, CAST(n_nationkey - 12 AS VARCHAR) AS neg FROM nation ORDER BY "
     "n_nationkey",
     "Results (25 rows):\n"
     "+-------------+----+---+-----+\n"
     "| n_nationkey | b  | i | neg |\n"
     "+-------------+----+---+-----+\n"
     "| 0           | 0  | 0 | -12 |\n"
     "| 1           | 1  | 1 | -11 |\n"
     "| 2           | 2  | 1 | -10 |\n"
     "| 3           | 3  | 1 | -9  |\n"
     "| 4           | 4  | 4 | -8  |\n"
     "| 5           | 5  | 0 | -7  |\n"
     "| 6           | 6  | 3 | -6  |\n"
     "| 7           | 7  | 3 | -5  |\n"
     "| 8           | 8  | 2 | -4  |\n"
     "| 9           | 9  | 2 | -3  |\n"
     "| 10          | 10 | 4 | -2  |\n"
     "| 11          | 11 | 4 | -1  |\n"
     "| 12          | 12 | 2 | 0   |\n"
     "| 13          | 13 | 4 | 1   |\n"
     "| 14          | 14 | 0 | 2   |\n"
     "| 15          | 15 | 0 | 3   |\n"
     "| 16          | 16 | 0 | 4   |\n"
     "| 17          | 17 | 1 | 5   |\n"
     "| 18          | 18 | 2 | 6   |\n"
     "| 19          | 19 | 3 | 7   |\n"
     "| 20          | 20 | 4 | 8   |\n"
     "| 21          | 21 | 2 | 9   |\n"
     "| 22          | 22 | 3 | 10  |\n"
     "| 23          | 23 | 3 | 11  |\n"
     "| 24          | 24 | 1 | 12  |\n"
     "+-------------+----+---+-----+\n"},
    // int_to_varchar_extremes_null: BIGINT and INTEGER extremes and NULL
    {"SELECT n_nationkey, CAST(CASE WHEN n_nationkey = 0 THEN 9223372036854775807 WHEN "
     "n_nationkey = 1 THEN -9223372036854775807 - 1 WHEN n_nationkey = 2 THEN NULL ELSE "
     "n_nationkey END AS VARCHAR) AS v, CAST(CASE WHEN n_nationkey = 3 THEN 2147483647 WHEN "
     "n_nationkey = 4 THEN -2147483647 - 1 WHEN n_nationkey = 5 THEN NULL ELSE "
     "CAST(n_nationkey AS INTEGER) END AS VARCHAR) AS w FROM nation WHERE n_nationkey < 8 "
     "ORDER BY n_nationkey",
     "Results (8 rows):\n"
     "+-------------+----------------------+-------------+\n"
     "| n_nationkey | v                    | w           |\n"
     "+-------------+----------------------+-------------+\n"
     "| 0           | 9223372036854775807  | 0           |\n"
     "| 1           | -9223372036854775808 | 1           |\n"
     "| 2           |                      | 2           |\n"
     "| 3           | 3                    | 2147483647  |\n"
     "| 4           | 4                    | -2147483648 |\n"
     "| 5           | 5                    |             |\n"
     "| 6           | 6                    | 6           |\n"
     "| 7           | 7                    | 7           |\n"
     "+-------------+----------------------+-------------+\n"},
    // j_query_fingerprint: the J-queries' LENGTH(CAST(x AS VARCHAR)) sum
    {"SELECT n_nationkey, COALESCE(LENGTH(CAST(n_regionkey AS VARCHAR)), 0) * 1 + "
     "COALESCE(LENGTH(CAST(n_nationkey AS VARCHAR)), 0) * 2 + COALESCE(LENGTH(CAST(n_name AS "
     "VARCHAR)), 0) * 3 AS fp FROM nation ORDER BY n_nationkey",
     "Results (25 rows):\n"
     "+-------------+----+\n"
     "| n_nationkey | fp |\n"
     "+-------------+----+\n"
     "| 0           | 24 |\n"
     "| 1           | 30 |\n"
     "| 2           | 21 |\n"
     "| 3           | 21 |\n"
     "| 4           | 18 |\n"
     "| 5           | 27 |\n"
     "| 6           | 21 |\n"
     "| 7           | 24 |\n"
     "| 8           | 18 |\n"
     "| 9           | 30 |\n"
     "| 10          | 17 |\n"
     "| 11          | 17 |\n"
     "| 12          | 20 |\n"
     "| 13          | 23 |\n"
     "| 14          | 20 |\n"
     "| 15          | 26 |\n"
     "| 16          | 35 |\n"
     "| 17          | 17 |\n"
     "| 18          | 20 |\n"
     "| 19          | 26 |\n"
     "| 20          | 41 |\n"
     "| 21          | 26 |\n"
     "| 22          | 23 |\n"
     "| 23          | 47 |\n"
     "| 24          | 44 |\n"
     "+-------------+----+\n"},
    // q1_min_varchar8: query_1's min over CAST(INTEGER AS VARCHAR(8))
    {"SELECT min(CAST(CAST(n_nationkey AS INTEGER) AS VARCHAR(8))) AS lo, max(CAST(n_nationkey "
     "AS VARCHAR)) AS hi, count(*) AS c FROM nation",
     "Results (1 rows):\n"
     "+----+----+----+\n"
     "| lo | hi | c  |\n"
     "+----+----+----+\n"
     "| 0  | 9  | 25 |\n"
     "+----+----+----+\n"},
    // q78_union_coercion: query_78's UNION ALL of VARCHAR and INTEGER
    {"SELECT channel, id, count(*) AS c FROM (SELECT 'nation' AS channel, n_name AS id FROM "
     "nation WHERE n_nationkey < 3 UNION ALL SELECT 'region' AS channel, CAST(r_regionkey AS "
     "INTEGER) AS id FROM region) AS x GROUP BY channel, id ORDER BY channel, id",
     "Results (8 rows):\n"
     "+---------+-----------+---+\n"
     "| channel | id        | c |\n"
     "+---------+-----------+---+\n"
     "| nation  | ALGERIA   | 1 |\n"
     "| nation  | ARGENTINA | 1 |\n"
     "| nation  | BRAZIL    | 1 |\n"
     "| region  | 0         | 1 |\n"
     "| region  | 1         | 1 |\n"
     "| region  | 2         | 1 |\n"
     "| region  | 3         | 1 |\n"
     "| region  | 4         | 1 |\n"
     "+---------+-----------+---+\n"},
    // varchar_to_varchar: a cast of VARCHAR to VARCHAR/TEXT, also NULL (IN, not `%`: B-20)
    {"SELECT n_nationkey, CAST(n_name AS VARCHAR) AS name, CAST(CASE WHEN n_nationkey IN (0, 4) "
     "THEN NULL ELSE n_name END AS TEXT) AS maybe_name FROM nation WHERE n_nationkey < 6 ORDER "
     "BY n_nationkey",
     "Results (6 rows):\n"
     "+-------------+-----------+------------+\n"
     "| n_nationkey | name      | maybe_name |\n"
     "+-------------+-----------+------------+\n"
     "| 0           | ALGERIA   |            |\n"
     "| 1           | ARGENTINA | ARGENTINA  |\n"
     "| 2           | BRAZIL    | BRAZIL     |\n"
     "| 3           | CANADA    | CANADA     |\n"
     "| 4           | EGYPT     |            |\n"
     "| 5           | ETHIOPIA  | ETHIOPIA   |\n"
     "+-------------+-----------+------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F14: a cast to VARCHAR of anything but a signed integer or a string (DOUBLE, DECIMAL, DATE,
 * BOOLEAN), also an implicit one (a UNION of VARCHAR and DOUBLE) or one that DataFusion would fold
 * on the client, is refused before execution: its text could differ from DuckDB's.
 */
TEST_F(QepFlightSqlTpchTest, RejectsOtherCastsToVarchar)
{
  constexpr std::string_view message = "GQE casts to a string only signed integers and strings";
  for (auto const* sql :
       {"SELECT CAST(o_totalprice AS VARCHAR) AS x FROM orders LIMIT 3",
        "SELECT CAST(o_orderdate AS VARCHAR) AS x FROM orders LIMIT 3",
        "SELECT CAST(n_nationkey * 1.5 AS VARCHAR) AS x FROM nation",
        "SELECT CAST(n_nationkey > 3 AS VARCHAR) AS x FROM nation",
        "SELECT id FROM (SELECT n_name AS id FROM nation UNION ALL SELECT CAST(r_regionkey AS "
        "DOUBLE) AS id FROM region) AS x",
        "SELECT CAST(1.5 AS VARCHAR) AS x FROM nation"}) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F13: GROUPING() as in DuckDB 1.5.6 (BIGINT; GROUPING(a, b) has a as the most significant bit, set
 * when a is outside the grouping set) in SELECT and ORDER BY over ROLLUP, CUBE and explicit
 * grouping sets, and the Prod-DS query_16 shape (ROLLUP over a join with AVG, COUNT(DISTINCT) and
 * MAX). gqe-cli gives every branch of the grouping-set expansion its GROUPING() values as literals,
 * so GQE evaluates no grouping id and no bit operations. The expected tables come from the DuckDB
 * oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesGroupingFunction)
{
  constexpr std::array<exact_case, 4> cases{{
    // grouping_rollup_select: GROUPING of one key, of both keys and in reverse order
    {"SELECT r_name, n_name, grouping(r_name) AS gr, grouping(r_name, n_name) AS g, "
     "grouping(n_name, r_name) AS g_rev, count(*) AS c FROM nation JOIN region ON n_regionkey "
     "= r_regionkey WHERE n_nationkey < 8 GROUP BY ROLLUP(r_name, n_name) ORDER BY g, r_name, "
     "n_name",
     "Results (13 rows):\n"
     "+-------------+-----------+----+---+-------+---+\n"
     "| r_name      | n_name    | gr | g | g_rev | c |\n"
     "+-------------+-----------+----+---+-------+---+\n"
     "| AFRICA      | ALGERIA   | 0  | 0 | 0     | 1 |\n"
     "| AFRICA      | ETHIOPIA  | 0  | 0 | 0     | 1 |\n"
     "| AMERICA     | ARGENTINA | 0  | 0 | 0     | 1 |\n"
     "| AMERICA     | BRAZIL    | 0  | 0 | 0     | 1 |\n"
     "| AMERICA     | CANADA    | 0  | 0 | 0     | 1 |\n"
     "| EUROPE      | FRANCE    | 0  | 0 | 0     | 1 |\n"
     "| EUROPE      | GERMANY   | 0  | 0 | 0     | 1 |\n"
     "| MIDDLE EAST | EGYPT     | 0  | 0 | 0     | 1 |\n"
     "| AFRICA      |           | 0  | 1 | 2     | 2 |\n"
     "| AMERICA     |           | 0  | 1 | 2     | 3 |\n"
     "| EUROPE      |           | 0  | 1 | 2     | 2 |\n"
     "| MIDDLE EAST |           | 0  | 1 | 2     | 1 |\n"
     "|             |           | 1  | 3 | 3     | 8 |\n"
     "+-------------+-----------+----+---+-------+---+\n"},
    // grouping_cube_select: CUBE with GROUPING() of both keys in reverse order
    {"SELECT n_regionkey, half, grouping(half, n_regionkey) AS g, sum(n_nationkey) AS s FROM "
     "(SELECT n_regionkey, CASE WHEN n_nationkey < 10 THEN 'lo' ELSE 'hi' END AS half, "
     "n_nationkey FROM nation WHERE n_regionkey < 2) AS x GROUP BY CUBE(n_regionkey, half) "
     "ORDER BY g, n_regionkey, half",
     "Results (9 rows):\n"
     "+-------------+------+---+----+\n"
     "| n_regionkey | half | g | s  |\n"
     "+-------------+------+---+----+\n"
     "| 0           | hi   | 0 | 45 |\n"
     "| 0           | lo   | 0 | 5  |\n"
     "| 1           | hi   | 0 | 41 |\n"
     "| 1           | lo   | 0 | 6  |\n"
     "|             | hi   | 1 | 86 |\n"
     "|             | lo   | 1 | 11 |\n"
     "| 0           |      | 2 | 50 |\n"
     "| 1           |      | 2 | 47 |\n"
     "|             |      | 3 | 97 |\n"
     "+-------------+------+---+----+\n"},
    // grouping_sets_order_by: ORDER BY GROUPING(...) DESC over explicit sets with ()
    {"SELECT n_regionkey, n_name, sum(n_nationkey) AS s FROM nation WHERE n_nationkey < 6 "
     "GROUP BY GROUPING SETS ((n_regionkey), (n_regionkey, n_name), ()) ORDER BY "
     "grouping(n_regionkey, n_name) DESC, n_regionkey, n_name",
     "Results (10 rows):\n"
     "+-------------+-----------+----+\n"
     "| n_regionkey | n_name    | s  |\n"
     "+-------------+-----------+----+\n"
     "|             |           | 15 |\n"
     "| 0           |           | 5  |\n"
     "| 1           |           | 6  |\n"
     "| 4           |           | 4  |\n"
     "| 0           | ALGERIA   | 0  |\n"
     "| 0           | ETHIOPIA  | 5  |\n"
     "| 1           | ARGENTINA | 1  |\n"
     "| 1           | BRAZIL    | 2  |\n"
     "| 1           | CANADA    | 3  |\n"
     "| 4           | EGYPT     | 4  |\n"
     "+-------------+-----------+----+\n"},
    // grouping_query16_shape: query_16: ROLLUP over a join with AVG, COUNT(DISTINCT), MAX
    {"SELECT r_name, n_name, grouping(n_name) AS g_name, avg(n_nationkey) AS a, count(DISTINCT "
     "n_regionkey) AS dr, max(n_name) AS mx FROM nation JOIN region ON n_regionkey = "
     "r_regionkey GROUP BY ROLLUP(r_name, n_name) ORDER BY g_name, a DESC, r_name, n_name",
     "Results (31 rows):\n"
     "+-------------+----------------+--------+------+----+----------------+\n"
     "| r_name      | n_name         | g_name | a    | dr | mx             |\n"
     "+-------------+----------------+--------+------+----+----------------+\n"
     "| AMERICA     | UNITED STATES  | 0      | 24.0 | 1  | UNITED STATES  |\n"
     "| EUROPE      | UNITED KINGDOM | 0      | 23.0 | 1  | UNITED KINGDOM |\n"
     "| EUROPE      | RUSSIA         | 0      | 22.0 | 1  | RUSSIA         |\n"
     "| ASIA        | VIETNAM        | 0      | 21.0 | 1  | VIETNAM        |\n"
     "| MIDDLE EAST | SAUDI ARABIA   | 0      | 20.0 | 1  | SAUDI ARABIA   |\n"
     "| EUROPE      | ROMANIA        | 0      | 19.0 | 1  | ROMANIA        |\n"
     "| ASIA        | CHINA          | 0      | 18.0 | 1  | CHINA          |\n"
     "| AMERICA     | PERU           | 0      | 17.0 | 1  | PERU           |\n"
     "| AFRICA      | MOZAMBIQUE     | 0      | 16.0 | 1  | MOZAMBIQUE     |\n"
     "| AFRICA      | MOROCCO        | 0      | 15.0 | 1  | MOROCCO        |\n"
     "| AFRICA      | KENYA          | 0      | 14.0 | 1  | KENYA          |\n"
     "| MIDDLE EAST | JORDAN         | 0      | 13.0 | 1  | JORDAN         |\n"
     "| ASIA        | JAPAN          | 0      | 12.0 | 1  | JAPAN          |\n"
     "| MIDDLE EAST | IRAQ           | 0      | 11.0 | 1  | IRAQ           |\n"
     "| MIDDLE EAST | IRAN           | 0      | 10.0 | 1  | IRAN           |\n"
     "| ASIA        | INDONESIA      | 0      | 9.0  | 1  | INDONESIA      |\n"
     "| ASIA        | INDIA          | 0      | 8.0  | 1  | INDIA          |\n"
     "| EUROPE      | GERMANY        | 0      | 7.0  | 1  | GERMANY        |\n"
     "| EUROPE      | FRANCE         | 0      | 6.0  | 1  | FRANCE         |\n"
     "| AFRICA      | ETHIOPIA       | 0      | 5.0  | 1  | ETHIOPIA       |\n"
     "| MIDDLE EAST | EGYPT          | 0      | 4.0  | 1  | EGYPT          |\n"
     "| AMERICA     | CANADA         | 0      | 3.0  | 1  | CANADA         |\n"
     "| AMERICA     | BRAZIL         | 0      | 2.0  | 1  | BRAZIL         |\n"
     "| AMERICA     | ARGENTINA      | 0      | 1.0  | 1  | ARGENTINA      |\n"
     "| AFRICA      | ALGERIA        | 0      | 0.0  | 1  | ALGERIA        |\n"
     "| EUROPE      |                | 1      | 15.4 | 1  | UNITED KINGDOM |\n"
     "| ASIA        |                | 1      | 13.6 | 1  | VIETNAM        |\n"
     "|             |                | 1      | 12.0 | 5  | VIETNAM        |\n"
     "| MIDDLE EAST |                | 1      | 11.6 | 1  | SAUDI ARABIA   |\n"
     "| AFRICA      |                | 1      | 10.0 | 1  | MOZAMBIQUE     |\n"
     "| AMERICA     |                | 1      | 9.4  | 1  | UNITED STATES  |\n"
     "+-------------+----------------+--------+------+----+----------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F12 precondition: an aggregate without grouping keys returns one row over empty input (COUNT 0,
 * other aggregates NULL), also over a join and as the NULL-padded branch of a UNION ALL, the shape
 * gqe-cli gives the empty grouping set. Plain SQL without grouping sets, so it runs on the base as
 * well. The expected tables come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesKeylessAggregatesOverEmptyInput)
{
  constexpr std::array<exact_case, 3> cases{{
    // empty_keyless: COUNT 0, SUM/MIN/AVG NULL
    {"SELECT count(*) AS c, sum(n_nationkey) AS s, min(n_name) AS m, avg(n_nationkey) AS a "
     "FROM nation WHERE n_nationkey < 0",
     "Results (1 rows):\n"
     "+---+---+---+---+\n"
     "| c | s | m | a |\n"
     "+---+---+---+---+\n"
     "| 0 |   |   |   |\n"
     "+---+---+---+---+\n"},
    // empty_keyless_join: over an empty join
    {"SELECT count(*) AS c, sum(r_regionkey) AS s FROM nation JOIN region ON n_regionkey = "
     "r_regionkey WHERE n_nationkey < 0",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| c | s |\n"
     "+---+---+\n"
     "| 0 |   |\n"
     "+---+---+\n"},
    // empty_padded_union: the NULL-padded keyless branch of a UNION ALL
    {"SELECT k, c, s FROM (SELECT n_regionkey AS k, count(*) AS c, sum(n_nationkey) AS s FROM "
     "nation WHERE n_nationkey < 0 GROUP BY n_regionkey UNION ALL SELECT CAST(NULL AS BIGINT) "
     "AS k, count(*) AS c, sum(n_nationkey) AS s FROM nation WHERE n_nationkey < 0) AS u ORDER "
     "BY k",
     "Results (1 rows):\n"
     "+---+---+---+\n"
     "| k | c | s |\n"
     "+---+---+---+\n"
     "|   | 0 |   |\n"
     "+---+---+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F12: GROUP BY ROLLUP, CUBE and GROUPING SETS (Prod-DS query_55, query_6, query_78: "Does not
 * support groupby with multiple keys"). gqe-cli expands an aggregate over grouping sets into a
 * UNION ALL of plain aggregates, one per set over the same input, with the excluded keys as typed
 * NULLs; GQE's Substrait consumer still refuses several groupings. Real NULL keys (CASE ... THEN
 * NULL) next to the NULLs of excluded keys, ascending and descending order, a duplicate grouping
 * set, the empty grouping set over empty input (one row), and the query_55 (ROLLUP over a join,
 * AVG) and query_6 (ROLLUP over UNION ALL with ||) shapes. The expected tables come from the DuckDB
 * oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesGroupingSets)
{
  constexpr std::array<exact_case, 7> cases{{
    // rollup_null_keys: ROLLUP(k, s) with real NULL keys; ties broken by sv, c
    {"SELECT k, s, sum(v) AS sv, count(*) AS c FROM (SELECT CASE WHEN n_regionkey = 1 THEN "
     "NULL ELSE n_regionkey END AS k, CASE WHEN n_nationkey IN (0, 3, 6, 9) THEN NULL ELSE "
     "substr(n_name, 1, 1) END AS s, n_nationkey AS v FROM nation WHERE n_nationkey < 12) AS t "
     "GROUP BY ROLLUP(k, s) ORDER BY k, s, sv, c",
     "Results (17 rows):\n"
     "+---+---+----+----+\n"
     "| k | s | sv | c  |\n"
     "+---+---+----+----+\n"
     "| 0 | E | 5  | 1  |\n"
     "| 0 |   | 0  | 1  |\n"
     "| 0 |   | 5  | 2  |\n"
     "| 2 | I | 8  | 1  |\n"
     "| 2 |   | 9  | 1  |\n"
     "| 2 |   | 17 | 2  |\n"
     "| 3 | G | 7  | 1  |\n"
     "| 3 |   | 6  | 1  |\n"
     "| 3 |   | 13 | 2  |\n"
     "| 4 | E | 4  | 1  |\n"
     "| 4 | I | 21 | 2  |\n"
     "| 4 |   | 25 | 3  |\n"
     "|   | A | 1  | 1  |\n"
     "|   | B | 2  | 1  |\n"
     "|   |   | 3  | 1  |\n"
     "|   |   | 6  | 3  |\n"
     "|   |   | 66 | 12 |\n"
     "+---+---+----+----+\n"},
    // rollup_null_keys_desc: the same, descending (NULLs last as in DuckDB)
    {"SELECT k, s, sum(v) AS sv, count(*) AS c FROM (SELECT CASE WHEN n_regionkey = 1 THEN "
     "NULL ELSE n_regionkey END AS k, CASE WHEN n_nationkey IN (0, 3, 6, 9) THEN NULL ELSE "
     "substr(n_name, 1, 1) END AS s, n_nationkey AS v FROM nation WHERE n_nationkey < 12) AS t "
     "GROUP BY ROLLUP(k, s) ORDER BY k DESC, s DESC, sv DESC, c DESC",
     "Results (17 rows):\n"
     "+---+---+----+----+\n"
     "| k | s | sv | c  |\n"
     "+---+---+----+----+\n"
     "| 4 | I | 21 | 2  |\n"
     "| 4 | E | 4  | 1  |\n"
     "| 4 |   | 25 | 3  |\n"
     "| 3 | G | 7  | 1  |\n"
     "| 3 |   | 13 | 2  |\n"
     "| 3 |   | 6  | 1  |\n"
     "| 2 | I | 8  | 1  |\n"
     "| 2 |   | 17 | 2  |\n"
     "| 2 |   | 9  | 1  |\n"
     "| 0 | E | 5  | 1  |\n"
     "| 0 |   | 5  | 2  |\n"
     "| 0 |   | 0  | 1  |\n"
     "|   | B | 2  | 1  |\n"
     "|   | A | 1  | 1  |\n"
     "|   |   | 66 | 12 |\n"
     "|   |   | 6  | 3  |\n"
     "|   |   | 3  | 1  |\n"
     "+---+---+----+----+\n"},
    // cube_null_keys: CUBE(k, s)
    {"SELECT k, s, min(v) AS lo FROM (SELECT CASE WHEN n_regionkey = 1 THEN NULL ELSE "
     "n_regionkey END AS k, CASE WHEN n_nationkey IN (0, 3, 6, 9) THEN NULL ELSE "
     "substr(n_name, 1, 1) END AS s, n_nationkey AS v FROM nation WHERE n_nationkey < 12) AS t "
     "GROUP BY CUBE(k, s) ORDER BY k, s, lo",
     "Results (23 rows):\n"
     "+---+---+----+\n"
     "| k | s | lo |\n"
     "+---+---+----+\n"
     "| 0 | E | 5  |\n"
     "| 0 |   | 0  |\n"
     "| 0 |   | 0  |\n"
     "| 2 | I | 8  |\n"
     "| 2 |   | 8  |\n"
     "| 2 |   | 9  |\n"
     "| 3 | G | 7  |\n"
     "| 3 |   | 6  |\n"
     "| 3 |   | 6  |\n"
     "| 4 | E | 4  |\n"
     "| 4 | I | 10 |\n"
     "| 4 |   | 4  |\n"
     "|   | A | 1  |\n"
     "|   | A | 1  |\n"
     "|   | B | 2  |\n"
     "|   | B | 2  |\n"
     "|   | E | 4  |\n"
     "|   | G | 7  |\n"
     "|   | I | 8  |\n"
     "|   |   | 0  |\n"
     "|   |   | 0  |\n"
     "|   |   | 1  |\n"
     "|   |   | 3  |\n"
     "+---+---+----+\n"},
    // grouping_sets_duplicate_and_empty: a duplicate set yields its rows twice; () is the total
    {"SELECT k, sum(v) AS sv FROM (SELECT CASE WHEN n_regionkey = 1 THEN NULL ELSE n_regionkey "
     "END AS k, CASE WHEN n_nationkey IN (0, 3, 6, 9) THEN NULL ELSE substr(n_name, 1, 1) END "
     "AS s, n_nationkey AS v FROM nation WHERE n_nationkey < 12) AS t GROUP BY GROUPING SETS "
     "((k), (k), ()) ORDER BY k, sv",
     "Results (11 rows):\n"
     "+---+----+\n"
     "| k | sv |\n"
     "+---+----+\n"
     "| 0 | 5  |\n"
     "| 0 | 5  |\n"
     "| 2 | 17 |\n"
     "| 2 | 17 |\n"
     "| 3 | 13 |\n"
     "| 3 | 13 |\n"
     "| 4 | 25 |\n"
     "| 4 | 25 |\n"
     "|   | 6  |\n"
     "|   | 6  |\n"
     "|   | 66 |\n"
     "+---+----+\n"},
    // rollup_empty_input: the empty grouping set over empty input is one row
    {"SELECT n_regionkey AS k, count(*) AS c, sum(n_nationkey) AS s FROM nation WHERE "
     "n_nationkey < 0 GROUP BY ROLLUP(n_regionkey)",
     "Results (1 rows):\n"
     "+---+---+---+\n"
     "| k | c | s |\n"
     "+---+---+---+\n"
     "|   | 0 |   |\n"
     "+---+---+---+\n"},
    // rollup_query55_shape: query_55: ROLLUP over a join, ordered by AVG and the keys
    {"SELECT r_name, n_name, avg(n_nationkey) AS a FROM nation JOIN region ON n_regionkey = "
     "r_regionkey GROUP BY ROLLUP(r_name, n_name) ORDER BY a, r_name, n_name",
     "Results (31 rows):\n"
     "+-------------+----------------+------+\n"
     "| r_name      | n_name         | a    |\n"
     "+-------------+----------------+------+\n"
     "| AFRICA      | ALGERIA        | 0.0  |\n"
     "| AMERICA     | ARGENTINA      | 1.0  |\n"
     "| AMERICA     | BRAZIL         | 2.0  |\n"
     "| AMERICA     | CANADA         | 3.0  |\n"
     "| MIDDLE EAST | EGYPT          | 4.0  |\n"
     "| AFRICA      | ETHIOPIA       | 5.0  |\n"
     "| EUROPE      | FRANCE         | 6.0  |\n"
     "| EUROPE      | GERMANY        | 7.0  |\n"
     "| ASIA        | INDIA          | 8.0  |\n"
     "| ASIA        | INDONESIA      | 9.0  |\n"
     "| AMERICA     |                | 9.4  |\n"
     "| AFRICA      |                | 10.0 |\n"
     "| MIDDLE EAST | IRAN           | 10.0 |\n"
     "| MIDDLE EAST | IRAQ           | 11.0 |\n"
     "| MIDDLE EAST |                | 11.6 |\n"
     "| ASIA        | JAPAN          | 12.0 |\n"
     "|             |                | 12.0 |\n"
     "| MIDDLE EAST | JORDAN         | 13.0 |\n"
     "| ASIA        |                | 13.6 |\n"
     "| AFRICA      | KENYA          | 14.0 |\n"
     "| AFRICA      | MOROCCO        | 15.0 |\n"
     "| EUROPE      |                | 15.4 |\n"
     "| AFRICA      | MOZAMBIQUE     | 16.0 |\n"
     "| AMERICA     | PERU           | 17.0 |\n"
     "| ASIA        | CHINA          | 18.0 |\n"
     "| EUROPE      | ROMANIA        | 19.0 |\n"
     "| MIDDLE EAST | SAUDI ARABIA   | 20.0 |\n"
     "| ASIA        | VIETNAM        | 21.0 |\n"
     "| EUROPE      | RUSSIA         | 22.0 |\n"
     "| EUROPE      | UNITED KINGDOM | 23.0 |\n"
     "| AMERICA     | UNITED STATES  | 24.0 |\n"
     "+-------------+----------------+------+\n"},
    // rollup_query6_shape: query_6/query_78: ROLLUP(channel, id) over UNION ALL with ||
    {"SELECT channel, id, sum(v) AS s FROM (SELECT 'region' AS channel, 'r' || r_name AS id, "
     "r_regionkey AS v FROM region UNION ALL SELECT 'nation' AS channel, 'n' || n_name AS id, "
     "n_nationkey AS v FROM nation WHERE n_nationkey < 4) AS x GROUP BY ROLLUP(channel, id) "
     "ORDER BY channel, id, s",
     "Results (12 rows):\n"
     "+---------+--------------+----+\n"
     "| channel | id           | s  |\n"
     "+---------+--------------+----+\n"
     "| nation  | nALGERIA     | 0  |\n"
     "| nation  | nARGENTINA   | 1  |\n"
     "| nation  | nBRAZIL      | 2  |\n"
     "| nation  | nCANADA      | 3  |\n"
     "| nation  |              | 6  |\n"
     "| region  | rAFRICA      | 0  |\n"
     "| region  | rAMERICA     | 1  |\n"
     "| region  | rASIA        | 2  |\n"
     "| region  | rEUROPE      | 3  |\n"
     "| region  | rMIDDLE EAST | 4  |\n"
     "| region  |              | 10 |\n"
     "|         |              | 16 |\n"
     "+---------+--------------+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F12 r2 (Codex F12 r1): grouping sets that the expansion would get wrong are refused before
 * execution: a constant-only set (DuckDB returns no row over empty input), an input that each
 * grouping set would read again (LIMIT), and the empty set () without aggregates over empty and
 * non-empty input.
 */
TEST_F(QepFlightSqlTpchTest, RejectsUnsupportedGroupingSets)
{
  constexpr std::array<std::pair<std::string_view, std::string_view>, 11> cases{{
    // Codex F12 r2: a key that the optimizer folds to a constant, a BOOLEAN key (no NULL
    // literal), a HAVING (refused over several sets, F13 r8).
    {"SELECT n_regionkey, count(*) AS c FROM nation WHERE n_nationkey < 0 GROUP BY GROUPING SETS "
     "((n_regionkey), (CASE WHEN FALSE THEN n_nationkey ELSE 1 END))",
     "GQE supports only columns as grouping keys of grouping sets"},
    // Codex F12 r3/r4: a key computed from INT32 values in a subquery (INT32 in DataFusion, INT64
    // in GQE's addition; the nation columns are BIGINT, hence the casts) and a key twice in a set.
    {"SELECT kv, count(*) AS c FROM (SELECT CAST(n_nationkey AS INTEGER) + CAST(n_regionkey AS "
     "INTEGER) AS kv FROM nation) AS x GROUP BY ROLLUP(kv)",
     "computed below the aggregate"},
    {"SELECT n_regionkey, count(*) AS c FROM nation GROUP BY n_regionkey, ROLLUP(n_regionkey)",
     "the same grouping key twice"},
    {"SELECT b, count(*) AS c FROM (SELECT n_nationkey > 10 AS b FROM nation) AS x GROUP BY "
     "ROLLUP(b)",
     "GQE has no NULL literal of type Boolean"},
    {"SELECT n_regionkey, count(*) AS c FROM nation GROUP BY ROLLUP(n_regionkey) HAVING "
     "n_regionkey IS NOT NULL",
     "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets"},
    // F13 r9/r10: a filter above ROLLUP that DataFusion pushes into the branch of () (the cast
    // keeps the optimizer from proving the BIGINT predicate false; Codex F12 r9).
    {"SELECT * FROM (SELECT n_regionkey AS k, grouping(n_regionkey) AS g, count(*) AS c FROM "
     "nation GROUP BY ROLLUP(n_regionkey)) AS x WHERE coalesce(CAST(k AS INTEGER), 0) = g",
     "filter pushed into a grouping-set branch"},
    // F13 r8: a window function below the expansion (the branches could see different rows).
    {"SELECT s, count(*) AS c FROM (SELECT n_name AS s, row_number() OVER () AS rn FROM nation) "
     "AS x WHERE rn = 1 GROUP BY ROLLUP(s)",
     "window function"},
    {"SELECT n_regionkey, count(*) AS c FROM nation WHERE n_nationkey < 0 GROUP BY GROUPING SETS "
     "((n_regionkey), ('x'))",
     "GQE does not support grouping by constants only"},
    {"SELECT n_regionkey, count(*) AS c FROM (SELECT n_regionkey FROM nation LIMIT 3) AS x GROUP "
     "BY ROLLUP(n_regionkey)",
     "could see different rows"},
    {"SELECT n_regionkey FROM nation GROUP BY ROLLUP(n_regionkey)", "the empty grouping set ()"},
    {"SELECT n_regionkey FROM nation WHERE n_nationkey < 0 GROUP BY ROLLUP(n_regionkey)",
     "the empty grouping set ()"},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F4'b: SQL `||` (Substrait str_concat, Prod-DS query_6, query_80 and query_98: "SubstraitParser
 * cannot parse binary scalar function"). A NULL operand makes the result NULL (DuckDB), a literal
 * operand is filled to a column. The expected tables come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesStringConcatenation)
{
  constexpr std::array<exact_case, 3> cases{{
    // concat_nulls_literals: NULL || x is NULL; literal operands on either side
    {"SELECT n_nationkey, CASE WHEN n_regionkey = 1 THEN NULL ELSE n_name END || ' / ' || "
     "r_name AS label, 'n' || n_name AS prefixed FROM nation JOIN region ON n_regionkey = "
     "r_regionkey WHERE n_nationkey < 8 ORDER BY n_nationkey",
     "Results (8 rows):\n"
     "+-------------+---------------------+------------+\n"
     "| n_nationkey | label               | prefixed   |\n"
     "+-------------+---------------------+------------+\n"
     "| 0           | ALGERIA / AFRICA    | nALGERIA   |\n"
     "| 1           |                     | nARGENTINA |\n"
     "| 2           |                     | nBRAZIL    |\n"
     "| 3           |                     | nCANADA    |\n"
     "| 4           | EGYPT / MIDDLE EAST | nEGYPT     |\n"
     "| 5           | ETHIOPIA / AFRICA   | nETHIOPIA  |\n"
     "| 6           | FRANCE / EUROPE     | nFRANCE    |\n"
     "| 7           | GERMANY / EUROPE    | nGERMANY   |\n"
     "+-------------+---------------------+------------+\n"},
    // concat_coalesce_query80_shape: query_80: coalesce(a, '') || ', ' || coalesce(b, '')
    {"SELECT c_custkey, coalesce(CASE WHEN c_custkey < 4 THEN NULL ELSE c_name END, '') || ', "
     "' || coalesce(c_mktsegment, '') AS customername FROM customer WHERE c_custkey <= 6 ORDER "
     "BY c_custkey",
     "Results (6 rows):\n"
     "+-----------+--------------------------------+\n"
     "| c_custkey | customername                   |\n"
     "+-----------+--------------------------------+\n"
     "| 1         | , BUILDING                     |\n"
     "| 2         | , AUTOMOBILE                   |\n"
     "| 3         | , AUTOMOBILE                   |\n"
     "| 4         | Customer#000000004, MACHINERY  |\n"
     "| 5         | Customer#000000005, HOUSEHOLD  |\n"
     "| 6         | Customer#000000006, AUTOMOBILE |\n"
     "+-----------+--------------------------------+\n"},
    // concat_union_query6_shape: query_6/query_98: 'prefix' || id in UNION ALL branches
    {"SELECT channel, id FROM (SELECT 'region channel' AS channel, 'region' || r_name AS id "
     "FROM region UNION ALL SELECT 'nation channel' AS channel, 'nation' || n_name AS id FROM "
     "nation WHERE n_nationkey < 3) AS x ORDER BY channel, id",
     "Results (8 rows):\n"
     "+----------------+-------------------+\n"
     "| channel        | id                |\n"
     "+----------------+-------------------+\n"
     "| nation channel | nationALGERIA     |\n"
     "| nation channel | nationARGENTINA   |\n"
     "| nation channel | nationBRAZIL      |\n"
     "| region channel | regionAFRICA      |\n"
     "| region channel | regionAMERICA     |\n"
     "| region channel | regionASIA        |\n"
     "| region channel | regionEUROPE      |\n"
     "| region channel | regionMIDDLE EAST |\n"
     "+----------------+-------------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F4'b: strlen / octet_length count bytes, length / character_length count UTF-8 characters (code
 * points), as in DuckDB (ClickBench q27/q28 STRLEN, Prod-DS J50/J100/J200 character_length).
 * Multibyte and combining characters, NULL inputs, a filter and aggregates. The expected tables
 * come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesStringLengths)
{
  constexpr std::array<exact_case, 3> cases{{
    // lengths_multibyte: U+00E4 U+20AC U+1D11E add 9 bytes and 3 characters; 'e' + U+0301 adds
    // 3 bytes and 2 characters
    {"SELECT n_name, strlen(n_name || '\303\244\342\202\254\360\235\204\236') AS bytes, "
     "length(n_name || '\303\244\342\202\254\360\235\204\236') AS chars, "
     "character_length(n_name || 'e\314\201') AS combining_chars, strlen(n_name || 'e\314\201') AS "
     "combining_bytes FROM nation WHERE n_nationkey < 6 ORDER BY n_name",
     "Results (6 rows):\n"
     "+-----------+-------+-------+-----------------+-----------------+\n"
     "| n_name    | bytes | chars | combining_chars | combining_bytes |\n"
     "+-----------+-------+-------+-----------------+-----------------+\n"
     "| ALGERIA   | 16    | 10    | 9               | 10              |\n"
     "| ARGENTINA | 18    | 12    | 11              | 12              |\n"
     "| BRAZIL    | 15    | 9     | 8               | 9               |\n"
     "| CANADA    | 15    | 9     | 8               | 9               |\n"
     "| EGYPT     | 14    | 8     | 7               | 8               |\n"
     "| ETHIOPIA  | 17    | 11    | 10              | 11              |\n"
     "+-----------+-------+-------+-----------------+-----------------+\n"},
    // lengths_nulls: NULL strings have NULL lengths; x || NULL is NULL
    {"SELECT n_name, strlen(CASE WHEN n_regionkey = 2 THEN NULL ELSE n_name END) AS bytes, "
     "length(CASE WHEN n_regionkey = 2 THEN NULL ELSE n_name END) AS chars, strlen(n_name || "
     "NULL) AS null_concat FROM nation WHERE n_nationkey < 10 ORDER BY n_name",
     "Results (10 rows):\n"
     "+-----------+-------+-------+-------------+\n"
     "| n_name    | bytes | chars | null_concat |\n"
     "+-----------+-------+-------+-------------+\n"
     "| ALGERIA   | 7     | 7     |             |\n"
     "| ARGENTINA | 9     | 9     |             |\n"
     "| BRAZIL    | 6     | 6     |             |\n"
     "| CANADA    | 6     | 6     |             |\n"
     "| EGYPT     | 5     | 5     |             |\n"
     "| ETHIOPIA  | 8     | 8     |             |\n"
     "| FRANCE    | 6     | 6     |             |\n"
     "| GERMANY   | 7     | 7     |             |\n"
     "| INDIA     |       |       |             |\n"
     "| INDONESIA |       |       |             |\n"
     "+-----------+-------+-------+-------------+\n"},
    // lengths_filter_aggregate_q27_shape: ClickBench q27: AVG(STRLEN(x)), a length filter, SUM of
    // lengths
    {"SELECT n_regionkey, AVG(STRLEN(n_name)) AS l, COUNT(*) AS c, sum(length(n_name || "
     "r_name)) AS total_chars FROM nation JOIN region ON n_regionkey = r_regionkey WHERE "
     "n_name <> '' AND strlen(n_name) > 4 GROUP BY n_regionkey HAVING COUNT(*) > 2 ORDER BY l "
     "DESC, n_regionkey LIMIT 4",
     "Results (4 rows):\n"
     "+-------------+-------------------+---+-------------+\n"
     "| n_regionkey | l                 | c | total_chars |\n"
     "+-------------+-------------------+---+-------------+\n"
     "| 1           | 8.5               | 4 | 62          |\n"
     "| 3           | 8.0               | 5 | 70          |\n"
     "| 4           | 7.666666666666667 | 3 | 56          |\n"
     "| 0           | 7.4               | 5 | 67          |\n"
     "+-------------+-------------------+---+-------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F13: round(DOUBLE, n) as DuckDB 1.5.6 computes it: std::round(x * 10^n) / 10^n (n < 0:
 * std::round(x / 10^-n) * 10^-n), halves away from zero. Prod-DS query_84 failed with "Unable to
 * evaluate scalar_function_expression round". gqe-cli accepts round only under the guard
 * framework's Round policy (rust/gqe-cli/src/guard.rs, experiment/design/NUMERIC-DOMAIN-POLICY.md):
 * DOUBLE values of the verified grammar over load-manifest columns, literal places. The fixture's
 * DECIMAL columns are native DECIMALs, outside the grammar, so the values are quotients and DOUBLE
 * casts of BIGINT columns and of their SUM, MIN and MAX. Zero, positive and negative places,
 * halves, negative values, -0.0 and NULLs. The expected tables come from the DuckDB oracle over the
 * same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRound)
{
  constexpr std::array<exact_case, 4> cases{{
    // round_halves: halves (13/2 at 0 places, 1/2 at 1 place), round without places, -1 places,
    // negative values and -0.0
    {"SELECT c_custkey, round(CAST(c_nationkey AS DOUBLE) / CAST(c_custkey AS DOUBLE)) AS r0, "
     "round(CAST(c_nationkey AS DOUBLE) / CAST(c_custkey AS DOUBLE), 1) AS r1, "
     "round(CAST(c_nationkey AS DOUBLE) / CAST(c_custkey AS DOUBLE), 2) AS r2, "
     "round(CAST(c_custkey - c_nationkey AS DOUBLE) / CAST(c_custkey AS DOUBLE), 0) AS r_neg, "
     "round(CAST(c_custkey + c_nationkey AS DOUBLE), -1) AS r_m1, round(CAST(c_custkey - "
     "c_nationkey - c_nationkey AS DOUBLE) / CAST(c_nationkey + c_nationkey + c_nationkey + "
     "c_custkey AS DOUBLE)) AS r_mz FROM customer WHERE c_custkey <= 12 ORDER BY c_custkey",
     "Results (12 rows):\n"
     "+-----------+------+------+------+-------+------+------+\n"
     "| c_custkey | r0   | r1   | r2   | r_neg | r_m1 | r_mz |\n"
     "+-----------+------+------+------+-------+------+------+\n"
     "| 1         | 15.0 | 15.0 | 15.0 | -14.0 | 20.0 | -1.0 |\n"
     "| 2         | 7.0  | 6.5  | 6.5  | -6.0  | 20.0 | -1.0 |\n"
     "| 3         | 0.0  | 0.3  | 0.33 | 1.0   | 0.0  | 0.0  |\n"
     "| 4         | 1.0  | 1.0  | 1.0  | 0.0   | 10.0 | -0.0 |\n"
     "| 5         | 1.0  | 0.6  | 0.6  | 0.0   | 10.0 | -0.0 |\n"
     "| 6         | 3.0  | 3.3  | 3.33 | -2.0  | 30.0 | -1.0 |\n"
     "| 7         | 3.0  | 2.6  | 2.57 | -2.0  | 30.0 | -0.0 |\n"
     "| 8         | 2.0  | 2.1  | 2.13 | -1.0  | 30.0 | -0.0 |\n"
     "| 9         | 1.0  | 0.9  | 0.89 | 0.0   | 20.0 | -0.0 |\n"
     "| 10        | 1.0  | 0.5  | 0.5  | 1.0   | 20.0 | 0.0  |\n"
     "| 11        | 2.0  | 2.1  | 2.09 | -1.0  | 30.0 | -0.0 |\n"
     "| 12        | 1.0  | 1.1  | 1.08 | -0.0  | 30.0 | -0.0 |\n"
     "+-----------+------+------+------+-------+------+------+\n"},
    // round_nulls: NULLs from a one-branch CASE on a VARCHAR, -1 places
    {"SELECT c_custkey, round(CASE WHEN c_mktsegment = 'BUILDING' THEN NULL ELSE "
     "CAST(c_custkey AS DOUBLE) / CAST(c_nationkey + c_custkey AS DOUBLE) END, 2) AS r_null, "
     "round(CAST(c_custkey + c_nationkey AS DOUBLE), -1) AS r_m1 FROM customer WHERE c_custkey "
     "<= 20 ORDER BY c_custkey",
     "Results (20 rows):\n"
     "+-----------+--------+------+\n"
     "| c_custkey | r_null | r_m1 |\n"
     "+-----------+--------+------+\n"
     "| 1         |        | 20.0 |\n"
     "| 2         | 0.13   | 20.0 |\n"
     "| 3         | 0.75   | 0.0  |\n"
     "| 4         | 0.5    | 10.0 |\n"
     "| 5         | 0.63   | 10.0 |\n"
     "| 6         | 0.23   | 30.0 |\n"
     "| 7         | 0.28   | 30.0 |\n"
     "| 8         |        | 30.0 |\n"
     "| 9         | 0.53   | 20.0 |\n"
     "| 10        | 0.67   | 20.0 |\n"
     "| 11        |        | 30.0 |\n"
     "| 12        | 0.48   | 30.0 |\n"
     "| 13        |        | 20.0 |\n"
     "| 14        | 0.93   | 20.0 |\n"
     "| 15        | 0.39   | 40.0 |\n"
     "| 16        | 0.62   | 30.0 |\n"
     "| 17        | 0.89   | 20.0 |\n"
     "| 18        |        | 20.0 |\n"
     "| 19        | 0.51   | 40.0 |\n"
     "| 20        | 0.48   | 40.0 |\n"
     "+-----------+--------+------+\n"},
    // round_query84_shape: query_84's shape: SUM of a CASE over a UNION ALL, MAX and MIN, cast to
    // DOUBLE after the aggregate
    {"WITH u AS (SELECT c_nationkey AS k, c_mktsegment AS seg, c_custkey AS p FROM customer "
     "UNION ALL SELECT s_nationkey AS k, s_name AS seg, s_suppkey AS p FROM supplier), w AS "
     "(SELECT k, sum(CASE WHEN seg = 'BUILDING' THEN p ELSE NULL END) AS s1, sum(p) AS s2, "
     "max(p) AS hi, min(p) AS lo FROM u GROUP BY k) SELECT k, round(CAST(s1 AS DOUBLE) / "
     "CAST(s2 AS DOUBLE), 2) AS ratio, round(CAST(hi AS DOUBLE) / CAST(lo AS DOUBLE), 3) AS "
     "spread FROM w ORDER BY k",
     "Results (25 rows):\n"
     "+----+-------+---------+\n"
     "| k  | ratio | spread  |\n"
     "+----+-------+---------+\n"
     "| 0  | 0.36  | 61.458  |\n"
     "| 1  | 0.33  | 497.333 |\n"
     "| 2  | 0.19  | 85.353  |\n"
     "| 3  | 0.15  | 299.8   |\n"
     "| 4  | 0.17  | 372.75  |\n"
     "| 5  | 0.28  | 750.0   |\n"
     "| 6  | 0.14  | 82.056  |\n"
     "| 7  | 0.28  | 44.939  |\n"
     "| 8  | 0.14  | 162.778 |\n"
     "| 9  | 0.2   | 64.739  |\n"
     "| 10 | 0.24  | 166.111 |\n"
     "| 11 | 0.22  | 298.8   |\n"
     "| 12 | 0.15  | 59.24   |\n"
     "| 13 | 0.27  | 728.0   |\n"
     "| 14 | 0.27  | 249.5   |\n"
     "| 15 | 0.27  | 1428.0  |\n"
     "| 16 | 0.2   | 82.167  |\n"
     "| 17 | 0.27  | 1487.0  |\n"
     "| 18 | 0.21  | 212.0   |\n"
     "| 19 | 0.19  | 88.118  |\n"
     "| 20 | 0.24  | 248.333 |\n"
     "| 21 | 0.2   | 55.577  |\n"
     "| 22 | 0.27  | 90.563  |\n"
     "| 23 | 0.29  | 208.143 |\n"
     "| 24 | 0.28  | 149.3   |\n"
     "+----+-------+---------+\n"},
    // round_where: round in a WHERE predicate; the Flight client also pushes it into the scan,
    // where the zone map ignores it instead of failing the query (Codex policies r1)
    {"SELECT n_nationkey, n_name FROM nation WHERE round(CAST(n_nationkey AS DOUBLE), -1) = 0 "
     "ORDER BY n_nationkey",
     "Results (5 rows):\n"
     "+-------------+-----------+\n"
     "| n_nationkey | n_name    |\n"
     "+-------------+-----------+\n"
     "| 0           | ALGERIA   |\n"
     "| 1           | ARGENTINA |\n"
     "| 2           | BRAZIL    |\n"
     "| 3           | CANADA    |\n"
     "| 4           | EGYPT     |\n"
     "+-------------+-----------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F13: round outside the guard framework's Round policy fails before execution with the policy's
 * reason: a native DECIMAL column (not a load-manifest DOUBLE or rule-L1 source), `*`, a SUM of
 * DOUBLE values (whose result depends on the order of the rows) and non-literal places.
 */
TEST_F(QepFlightSqlTpchTest, RejectsRoundOutsideTheGrammar)
{
  constexpr std::string_view grammar =
    "GQE supports round only of DOUBLE values in the verified grammar";
  constexpr std::array<std::pair<std::string_view, std::string_view>, 4> cases{{
    {"SELECT round(CAST(c_acctbal AS DOUBLE), 1) AS r FROM customer", grammar},
    {"SELECT round(CAST(c_custkey AS DOUBLE) * CAST(c_custkey AS DOUBLE), -2) AS r FROM customer",
     grammar},
    {"SELECT round(sum(CAST(c_custkey AS DOUBLE)), 0) AS r FROM customer", grammar},
    {"SELECT round(CAST(c_custkey AS DOUBLE), c_nationkey) AS r FROM customer",
     "GQE supports round only with literal integer places within INTEGER"},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F24: round of a quotient of INTEGER sums (Prod-DS query_10). The analyzer widens each SUM
 * argument to BIGINT; gqe-cli admits that widening of a bare INTEGER column as the whole SUM
 * argument under the Round policy (before F24 the query failed with the policy's reason). DuckDB
 * sums in HUGEINT and GQE in INT64, and both cast the sum to DOUBLE exactly below 2^53, so the
 * quotient is bit-identical; a zero denominator gives inf, -inf and NaN in both. Expected tables:
 * DuckDB 1.5.6 over the fixture (test/resource/gqex_tpch_sf0.01/f24_guard_batch_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRoundOfIntegerSumRatios)
{
  constexpr std::array<exact_case, 3> cases{{
    // round_query10_shape
    {"WITH a AS (SELECT p_brand AS b, sum(p_size) AS q FROM part GROUP BY p_brand), w AS (SELECT "
     "p_brand AS b, sum(p_size) AS q FROM part WHERE p_size < 2 GROUP BY p_brand), c AS (SELECT "
     "p_brand AS b, sum(p_size) AS q FROM part WHERE p_size > 49 GROUP BY p_brand) SELECT a.b, "
     "a.q, coalesce(w.q, 0) + coalesce(c.q, 0) AS other, round(CAST(a.q AS DOUBLE) / "
     "CAST(coalesce(w.q, 0) + coalesce(c.q, 0) AS DOUBLE), 2) AS ratio FROM a LEFT JOIN w ON w.b = "
     "a.b LEFT JOIN c ON c.b = a.b ORDER BY a.b",
     "Results (25 rows):\n"
     "+----------+------+-------+--------+\n"
     "| b        | q    | other | ratio  |\n"
     "+----------+------+-------+--------+\n"
     "| Brand#11 | 2251 | 2     | 1125.5 |\n"
     "| Brand#12 | 2142 | 51    | 42.0   |\n"
     "| Brand#13 | 1947 | 54    | 36.06  |\n"
     "| Brand#14 | 1931 | 51    | 37.86  |\n"
     "| Brand#15 | 1837 | 101   | 18.19  |\n"
     "| Brand#21 | 2124 | 4     | 531.0  |\n"
     "| Brand#22 | 1756 | 53    | 33.13  |\n"
     "| Brand#23 | 1896 | 52    | 36.46  |\n"
     "| Brand#24 | 2078 | 301   | 6.9    |\n"
     "| Brand#25 | 2061 | 203   | 10.15  |\n"
     "| Brand#31 | 1816 | 2     | 908.0  |\n"
     "| Brand#32 | 2195 | 2     | 1097.5 |\n"
     "| Brand#33 | 2131 | 51    | 41.78  |\n"
     "| Brand#34 | 2156 | 50    | 43.12  |\n"
     "| Brand#35 | 2307 | 2     | 1153.5 |\n"
     "| Brand#41 | 1863 | 100   | 18.63  |\n"
     "| Brand#42 | 1782 | 3     | 594.0  |\n"
     "| Brand#43 | 2190 | 1     | 2190.0 |\n"
     "| Brand#44 | 1937 | 53    | 36.55  |\n"
     "| Brand#45 | 2174 | 51    | 42.63  |\n"
     "| Brand#51 | 2104 | 103   | 20.43  |\n"
     "| Brand#52 | 2186 | 102   | 21.43  |\n"
     "| Brand#53 | 2065 | 103   | 20.05  |\n"
     "| Brand#54 | 1925 | 51    | 37.75  |\n"
     "| Brand#55 | 1657 | 53    | 31.26  |\n"
     "+----------+------+-------+--------+\n"},
    // round_division_by_zero
    {"WITH a AS (SELECT o_custkey AS k, sum(o_shippriority) AS z, count(*) AS n FROM orders GROUP "
     "BY o_custkey) SELECT k, z, round(CAST(n AS DOUBLE) / CAST(z AS DOUBLE), 2) AS r_inf, "
     "round(CAST(z - n AS DOUBLE) / CAST(z AS DOUBLE), 2) AS r_minf, round(CAST(z AS DOUBLE) / "
     "CAST(z AS DOUBLE), 2) AS r_nan FROM a WHERE k < 8 ORDER BY k",
     "Results (5 rows):\n"
     "+---+---+-------+--------+-------+\n"
     "| k | z | r_inf | r_minf | r_nan |\n"
     "+---+---+-------+--------+-------+\n"
     "| 1 | 0 | inf   | -inf   | NaN   |\n"
     "| 2 | 0 | inf   | -inf   | NaN   |\n"
     "| 4 | 0 | inf   | -inf   | NaN   |\n"
     "| 5 | 0 | inf   | -inf   | NaN   |\n"
     "| 7 | 0 | inf   | -inf   | NaN   |\n"
     "+---+---+-------+--------+-------+\n"},
    // round_empty_input
    {"SELECT round(CAST(sum(p_size) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM part WHERE "
     "p_size < 0",
     "Results (1 rows):\n"
     "+---+\n"
     "| r |\n"
     "+---+\n"
     "|   |\n"
     "+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F24: other integer casts under round keep the Round policy's refusal: a widening written in the
 * SQL, the widening of a computed integer (also through a subquery column), a cast to DECIMAL, a
 * widening outside SUM and AVG of an INTEGER (the DuckDB row counts are in
 * f24_guard_batch_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, RejectsRoundOfOtherIntegerCasts)
{
  constexpr std::string_view grammar =
    "GQE supports round only of DOUBLE values in the verified grammar";
  constexpr std::array<std::string_view, 6> cases{{
    // round_written_bigint_cast (DuckDB 1.5.6: 1 rows)
    "SELECT round(CAST(sum(CAST(p_size AS BIGINT)) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r "
    "FROM part",
    // round_sum_of_computed_integer (DuckDB 1.5.6: 1 rows)
    "SELECT round(CAST(sum(p_size + p_size) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM "
    "part",
    // round_sum_of_decimal_cast (DuckDB 1.5.6: 1 rows)
    "SELECT round(CAST(sum(CAST(p_size AS DECIMAL(10, 0))) AS DOUBLE) / CAST(count(*) AS DOUBLE), "
    "2) AS r FROM part",
    // round_widening_outside_sum (DuckDB 1.5.6: 2 rows)
    "SELECT round(CAST(coalesce(p_size, p_partkey) AS DOUBLE), 1) AS r FROM part WHERE p_partkey "
    "< 3",
    // round_avg_of_integer (DuckDB 1.5.6: 1 rows)
    "SELECT round(avg(p_size), 2) AS r FROM part",
    // round_sum_of_projected_integer (DuckDB 1.5.6: 1 rows)
    "SELECT round(CAST(sum(q) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM (SELECT p_size "
    "+ p_size AS q FROM part) s",
  }};
  for (auto const& sql : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(grammar), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief `abs` and partition-only MIN and MAX windows run on the QEP backend (F4'a).
 *
 * `abs` covers zero, negative and positive integers, NULLs (also through a CASE operand), the
 * largest INT64 result, doubles and a filter. An integer `abs` always runs as
 * `cudf::unary_operation` after the overflow check (`check_abs_range`, RejectsAbsOverflow), a
 * double `abs` in the cuDF AST. The windows cover a NULL partition key, NULL arguments, an
 * all-NULL partition, two partition keys over all orders, and the shape of Prod-DS
 * query_27/56/88: a window over an aggregate output partitioned by a column, filtered on `ABS`.
 * gqe-cli accepts these windows only under the guard framework's WindowArgument and WindowKey
 * policies (rust/gqe-cli/src/guard.rs): AVG only of stored DECIMALs (rule L1), which the fixture
 * does not have (its DECIMALs are native), so the AVG windows of Prod-DS query_27/88 are covered
 * by the corpus and by PlanJoinHashMapCacheTest; here MIN and MAX of INTEGER arguments, and
 * RejectsAvgWindowsOutsideTheGrammar and RejectsInexactWindowDomains for the refusals.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesAbsAndPartitionWindows)
{
  constexpr std::array<exact_case, 8> cases{{
    // abs_int64_max: the largest absolute value of an INT64, without overflow.
    {"SELECT n_nationkey AS k, abs(n_nationkey - 9223372036854775807) AS a, "
     "abs(9223372036854775807 "
     "- n_nationkey) AS b FROM nation WHERE n_nationkey < 2 ORDER BY k",
     "Results (2 rows):\n"
     "+---+---------------------+---------------------+\n"
     "| k | a                   | b                   |\n"
     "+---+---------------------+---------------------+\n"
     "| 0 | 9223372036854775807 | 9223372036854775807 |\n"
     "| 1 | 9223372036854775806 | 9223372036854775806 |\n"
     "+---+---------------------+---------------------+\n"},
    // abs_integers
    {"SELECT n_nationkey AS k, abs(n_nationkey - 12) AS d, abs(n_regionkey - n_nationkey) AS e "
     "FROM nation WHERE n_nationkey IN (0, 5, 12, 13, 24) ORDER BY k",
     "Results (5 rows):\n"
     "+----+----+----+\n"
     "| k  | d  | e  |\n"
     "+----+----+----+\n"
     "| 0  | 12 | 0  |\n"
     "| 5  | 7  | 5  |\n"
     "| 12 | 0  | 10 |\n"
     "| 13 | 1  | 9  |\n"
     "| 24 | 12 | 23 |\n"
     "+----+----+----+\n"},
    // abs_nulls
    {"SELECT id, k, abs(k) AS a, abs(CASE WHEN id = 4 THEN NULL ELSE id - 5 END) AS b FROM "
     "(SELECT n_nationkey AS id, CASE WHEN n_nationkey = 3 THEN NULL ELSE n_nationkey - 5 END "
     "AS k FROM nation WHERE n_nationkey < 7) t ORDER BY id",
     "Results (7 rows):\n"
     "+----+----+---+---+\n"
     "| id | k  | a | b |\n"
     "+----+----+---+---+\n"
     "| 0  | -5 | 5 | 5 |\n"
     "| 1  | -4 | 4 | 4 |\n"
     "| 2  | -3 | 3 | 3 |\n"
     "| 3  |    |   | 2 |\n"
     "| 4  | -1 | 1 |   |\n"
     "| 5  | 0  | 0 | 0 |\n"
     "| 6  | 1  | 1 | 1 |\n"
     "+----+----+---+---+\n"},
    // abs_doubles
    {"SELECT c_custkey AS id, CAST(c_acctbal AS DOUBLE) AS b, abs(CAST(c_acctbal AS DOUBLE)) "
     "AS a FROM customer WHERE c_acctbal < 0 AND c_custkey < 120 ORDER BY id",
     "Results (9 rows):\n"
     "+-----+---------+--------+\n"
     "| id  | b       | a      |\n"
     "+-----+---------+--------+\n"
     "| 11  | -272.6  | 272.6  |\n"
     "| 33  | -78.56  | 78.56  |\n"
     "| 37  | -917.75 | 917.75 |\n"
     "| 64  | -646.64 | 646.64 |\n"
     "| 71  | -611.19 | 611.19 |\n"
     "| 72  | -362.86 | 362.86 |\n"
     "| 98  | -551.37 | 551.37 |\n"
     "| 104 | -588.38 | 588.38 |\n"
     "| 109 | -716.1  | 716.1  |\n"
     "+-----+---------+--------+\n"},
    // abs_filter
    {"SELECT n_name, n_nationkey AS k FROM nation WHERE abs(n_nationkey - 10) <= 1 ORDER BY k",
     "Results (3 rows):\n"
     "+-----------+----+\n"
     "| n_name    | k  |\n"
     "+-----------+----+\n"
     "| INDONESIA | 9  |\n"
     "| IRAN      | 10 |\n"
     "| IRAQ      | 11 |\n"
     "+-----------+----+\n"},
    // window_null_partitions: NULL partition keys and NULL INTEGER arguments from LEFT joins;
    // partition k = 4 has only NULL arguments, so MIN and MAX are NULL there
    {"SELECT id, k, x, min(x) OVER (PARTITION BY k) AS lo, max(x) OVER (PARTITION BY k) AS hi FROM "
     "(SELECT n.n_nationkey AS id, r.r_regionkey AS k, p.p_size AS x FROM nation AS n LEFT JOIN "
     "(SELECT r_regionkey FROM region WHERE r_regionkey > 0) AS r ON r.r_regionkey = n.n_regionkey "
     "LEFT JOIN (SELECT p_partkey, p_size FROM part WHERE p_partkey NOT IN (1, 4, 9, 10, 11)) AS p "
     "ON p.p_partkey = n.n_nationkey WHERE n.n_nationkey < 12) AS w ORDER BY id",
     "Results (12 rows):\n"
     "+----+---+----+----+----+\n"
     "| id | k | x  | lo | hi |\n"
     "+----+---+----+----+----+\n"
     "| 0  |   |    | 15 | 15 |\n"
     "| 1  | 1 |    | 1  | 21 |\n"
     "| 2  | 1 | 1  | 1  | 21 |\n"
     "| 3  | 1 | 21 | 1  | 21 |\n"
     "| 4  | 4 |    |    |    |\n"
     "| 5  |   | 15 | 15 | 15 |\n"
     "| 6  | 3 | 4  | 4  | 45 |\n"
     "| 7  | 3 | 45 | 4  | 45 |\n"
     "| 8  | 2 | 41 | 41 | 41 |\n"
     "| 9  | 2 |    | 41 | 41 |\n"
     "| 10 | 4 |    |    |    |\n"
     "| 11 | 4 |    |    |    |\n"
     "+----+---+----+----+----+\n"},
    // window_two_keys: INTEGER argument, two partition keys
    {"SELECT m, b, max(lo) AS lo, max(hi) AS hi FROM (SELECT p_mfgr AS m, p_brand AS b, "
     "min(p_size) OVER (PARTITION BY p_mfgr, p_brand) AS lo, max(p_size) OVER (PARTITION BY "
     "p_mfgr, p_brand) AS hi FROM part) AS w GROUP BY m, b ORDER BY m, b",
     "Results (25 rows):\n"
     "+----------------+----------+----+----+\n"
     "| m              | b        | lo | hi |\n"
     "+----------------+----------+----+----+\n"
     "| Manufacturer#1 | Brand#11 | 1  | 49 |\n"
     "| Manufacturer#1 | Brand#12 | 1  | 50 |\n"
     "| Manufacturer#1 | Brand#13 | 1  | 50 |\n"
     "| Manufacturer#1 | Brand#14 | 1  | 50 |\n"
     "| Manufacturer#1 | Brand#15 | 1  | 50 |\n"
     "| Manufacturer#2 | Brand#21 | 1  | 49 |\n"
     "| Manufacturer#2 | Brand#22 | 1  | 50 |\n"
     "| Manufacturer#2 | Brand#23 | 1  | 50 |\n"
     "| Manufacturer#2 | Brand#24 | 1  | 50 |\n"
     "| Manufacturer#2 | Brand#25 | 1  | 50 |\n"
     "| Manufacturer#3 | Brand#31 | 1  | 48 |\n"
     "| Manufacturer#3 | Brand#32 | 1  | 49 |\n"
     "| Manufacturer#3 | Brand#33 | 1  | 50 |\n"
     "| Manufacturer#3 | Brand#34 | 2  | 50 |\n"
     "| Manufacturer#3 | Brand#35 | 1  | 49 |\n"
     "| Manufacturer#4 | Brand#41 | 2  | 50 |\n"
     "| Manufacturer#4 | Brand#42 | 1  | 49 |\n"
     "| Manufacturer#4 | Brand#43 | 1  | 49 |\n"
     "| Manufacturer#4 | Brand#44 | 1  | 50 |\n"
     "| Manufacturer#4 | Brand#45 | 1  | 50 |\n"
     "| Manufacturer#5 | Brand#51 | 1  | 50 |\n"
     "| Manufacturer#5 | Brand#52 | 1  | 50 |\n"
     "| Manufacturer#5 | Brand#53 | 1  | 50 |\n"
     "| Manufacturer#5 | Brand#54 | 1  | 50 |\n"
     "| Manufacturer#5 | Brand#55 | 1  | 50 |\n"
     "+----------------+----------+----+----+\n"},
    // window_aggregate_q27_shape: a window over an aggregate output partitioned by a column,
    // filtered on ABS, as Prod-DS query_27/56/88 (there AVG of a SUM of stored DECIMALs)
    {"SELECT * FROM (SELECT p_mfgr AS m, p_brand AS b, MAX(p_size) AS s, MIN(MAX(p_size)) OVER "
     "(PARTITION BY p_mfgr) AS a FROM part GROUP BY p_mfgr, p_brand) AS t WHERE abs(s - a) > 0 "
     "ORDER BY m, a, s, b",
     "Results (15 rows):\n"
     "+----------------+----------+----+----+\n"
     "| m              | b        | s  | a  |\n"
     "+----------------+----------+----+----+\n"
     "| Manufacturer#1 | Brand#12 | 50 | 49 |\n"
     "| Manufacturer#1 | Brand#13 | 50 | 49 |\n"
     "| Manufacturer#1 | Brand#14 | 50 | 49 |\n"
     "| Manufacturer#1 | Brand#15 | 50 | 49 |\n"
     "| Manufacturer#2 | Brand#22 | 50 | 49 |\n"
     "| Manufacturer#2 | Brand#23 | 50 | 49 |\n"
     "| Manufacturer#2 | Brand#24 | 50 | 49 |\n"
     "| Manufacturer#2 | Brand#25 | 50 | 49 |\n"
     "| Manufacturer#3 | Brand#32 | 49 | 48 |\n"
     "| Manufacturer#3 | Brand#35 | 49 | 48 |\n"
     "| Manufacturer#3 | Brand#33 | 50 | 48 |\n"
     "| Manufacturer#3 | Brand#34 | 50 | 48 |\n"
     "| Manufacturer#4 | Brand#41 | 50 | 49 |\n"
     "| Manufacturer#4 | Brand#44 | 50 | 49 |\n"
     "| Manufacturer#4 | Brand#45 | 50 | 49 |\n"
     "+----------------+----------+----+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief `abs` of the smallest INT64 fails, in a projection and in a filter.
 *
 * DuckDB 1.5.6 raises "Overflow on abs(-9223372036854775808)". cuDF's `ABS` does not check
 * overflow and would return the input; GQE checks the input's minimum and fails instead.
 */
TEST_F(QepFlightSqlTpchTest, RejectsAbsOverflow)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  for (auto const* sql :
       {"SELECT abs(n_nationkey - 9223372036854775807 - 1) AS a FROM nation WHERE n_nationkey = 0",
        "SELECT count(n_name) AS c FROM nation WHERE abs(n_nationkey - 9223372036854775807 - 1) > "
        "0"}) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("Overflow on abs"), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("-9223372036854775808"), std::string::npos) << output;
  }
}

/**
 * @brief Class B (KNOWN-GQE-LIMITS B-25): the overflow check of `abs` reduces every row of its
 * operand, also rows that an unselected CASE branch or another conjunct of the same filter
 * excludes. DuckDB 1.5.6 returns rows 0 / 9223372036854775807 / 9223372036854775806 and count 2;
 * GQE fails loudly with the overflow error. The test pins the loud failure: it must never become a
 * wrong value.
 */
TEST_F(QepFlightSqlTpchTest, RejectsAbsOverflowInUnselectedRows)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  for (auto const* sql :
       {"SELECT k, CASE WHEN v < -9223372036854775807 THEN 0 ELSE abs(v) END AS a FROM (SELECT "
        "n_nationkey AS k, n_nationkey - 9223372036854775807 - 1 AS v FROM nation WHERE "
        "n_nationkey < 3) t ORDER BY k",
        "SELECT count(*) AS c FROM (SELECT n_nationkey - 9223372036854775807 - 1 AS v FROM nation "
        "WHERE n_nationkey < 3) t WHERE v > -9223372036854775808 AND abs(v) > 0"}) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("Overflow on abs"), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief AVG windows outside the guard framework's WindowArgument policy fail before execution.
 *
 * GQE averages a FLOAT64 sum. The policy accepts AVG only of stored DECIMALs (rule L1, FLOAT64 in
 * GQE): DataFusion casts an integer argument to FLOAT64, which is not exact above 2^53 (DuckDB
 * 1.5.6 averages 9007199254740993 and -9007199254740992 to 0.5, the cast values to 0.0, Codex
 * F4'a r2), so BIGINT and INTEGER arguments, also of aggregates, are refused; plan_window's check
 * of a 64-bit integer cast stays behind it.
 */
TEST_F(QepFlightSqlTpchTest, RejectsAvgWindowsOutsideTheGrammar)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  for (auto const* sql : {"SELECT o_orderkey AS id, avg(o_custkey) OVER (PARTITION BY "
                          "o_orderpriority) AS a FROM orders",
                          "SELECT p, AVG(SUM(o_custkey)) OVER (PARTITION BY p) AS a FROM "
                          "(SELECT o_orderpriority AS p, o_custkey FROM orders) t GROUP BY p",
                          "SELECT p_partkey, avg(p_size) OVER (PARTITION BY p_mfgr) AS a FROM part",
                          "SELECT p_mfgr AS m, p_brand AS b, AVG(MAX(p_size)) OVER (PARTITION BY "
                          "p_mfgr) AS a FROM part GROUP BY p_mfgr, p_brand"}) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("GQE does not support avg as a window function over a value outside "
                          "the verified grammar"),
              std::string::npos)
      << sql << "\nOutput:\n"
      << output;
  }
}

/**
 * @brief gqe-cli rejects windows whose partition key or AVG/MIN/MAX argument is outside the guard
 * framework's grammar (WindowKey and WindowArgument policies; F4'a r5, Codex F4'a r3 and r4),
 * before serialization.
 *
 * GQE stores DECIMAL as FLOAT64 and computes a BIGINT through FLOAT64. DuckDB 1.5.6 partitions the
 * keys 9007199254740992 and 9007199254740993 apart (minima 0 and 1), FLOAT64 merges them (0 and 0),
 * also when `+ 0.0` lifts the key to DOUBLE; it averages the DECIMAL(19, 0) values
 * 9007199254740993 and -9007199254740992 to 0.5, their FLOAT64 sum gives 0, also when a CASE typed
 * INTEGER by its first THEN hides the BIGINT branches; and its MAX over DECIMAL(19, 0) keeps 2^53 +
 * 5 (5, FLOAT64 4). An explicit DOUBLE cast of a BIGINT is rejected like the implicit one.
 * Constant arithmetic is rejected before DataFusion folds it in FLOAT64 (Codex F4'a r5: DuckDB
 * computes `1000000000000.1 - 1000000000000.0` as 0.1, DataFusion as 0.0999755859375).
 */
TEST_F(QepFlightSqlTpchTest, RejectsInexactWindowDomains)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;

  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::string_view key_error =
    "GQE does not support a window partition key outside the verified grammar";
  constexpr std::string_view argument_error =
    "as a window function over a value outside the verified grammar";
  constexpr std::array<rejected_case, 7> cases{{
    {"SELECT n_nationkey, min(n_nationkey) OVER (PARTITION BY CAST(n_nationkey + "
     "9007199254740992 AS DECIMAL(19,0))) AS m FROM nation WHERE n_nationkey < 2",
     key_error},
    {"SELECT n_nationkey, avg(CASE WHEN n_nationkey = 0 THEN CAST(n_nationkey + "
     "9007199254740993 AS DECIMAL(19,0)) ELSE CAST(n_nationkey - 9007199254740997 AS "
     "DECIMAL(19,0)) END) OVER (PARTITION BY n_regionkey) AS a FROM nation WHERE n_nationkey IN "
     "(0, 5)",
     argument_error},
    {"SELECT n_nationkey, avg(CASE WHEN n_nationkey = 1 THEN CAST(0 AS INTEGER) WHEN n_nationkey "
     "= 0 THEN n_nationkey + 9007199254740993 ELSE n_nationkey - 9007199254740997 END) OVER "
     "(PARTITION BY n_regionkey) AS r, avg(CASE WHEN n_nationkey = 1 THEN CAST(0 AS INTEGER) WHEN "
     "n_nationkey = 0 THEN n_nationkey + 9007199254740993 ELSE n_nationkey - 9007199254740997 "
     "END) OVER (PARTITION BY n_nationkey) AS n FROM nation WHERE n_nationkey IN (0, 5)",
     argument_error},
    {"SELECT n_nationkey, min(n_nationkey) OVER (PARTITION BY (n_nationkey + 9007199254740992) + "
     "0.0) AS m FROM nation WHERE n_nationkey < 2",
     key_error},
    {"SELECT n_nationkey, CAST(max(CAST(n_nationkey + 9007199254740992 AS DECIMAL(19,0))) OVER "
     "(PARTITION BY n_regionkey) AS BIGINT) - 9007199254740992 AS m FROM nation WHERE n_nationkey "
     "IN (0, 5)",
     argument_error},
    {"SELECT n_nationkey, avg(CAST(n_nationkey AS DOUBLE)) OVER (PARTITION BY n_regionkey) AS a "
     "FROM nation",
     argument_error},
    // G-CF r3: constant DECIMAL arithmetic is outside the reviewed grammar of constants.
    {"SELECT n_nationkey, max(1000000000000.1 - 1000000000000.0) OVER (PARTITION BY n_regionkey) "
     "AS m FROM nation",
     "outside the reviewed grammar of constant expressions"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F17: MIN and MAX of a VARCHAR column over the whole input, `OVER ()` (Prod-DS query_30; query_62,
 * query_12 and query_93 also need ANY_VALUE windows): "GQE currently doesn't support frame-only
 * window functions" in plan_window.cpp and "not a value that max computes as DuckDB does" in
 * gqe-cli. The window aggregates on a constant key and joins back on it. DuckDB 1.5.6 compares
 * VARCHAR bytewise (no collation by default), as cuDF does. Only MIN/MAX of one bare VARCHAR column
 * without PARTITION BY and ORDER BY changes; other frame-only windows keep the base refusals
 * (RejectsFrameOnlyWindowsOutsideTheShape). The expected tables come from the DuckDB oracle over
 * the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesGlobalStringWindows)
{
  constexpr std::array<exact_case, 5> cases{{
    // w_join_desc: three windows over a join, then a descending ORDER BY (Prod-DS query_30)
    {"SELECT n_nationkey AS k, r_name AS r, max(n_name) OVER () AS max_name, min(n_name) OVER "
     "() AS min_name, min(r_name) OVER () AS min_region FROM nation JOIN region ON n_regionkey "
     "= r_regionkey WHERE n_regionkey IN (1, 3) ORDER BY k DESC",
     "Results (10 rows):\n"
     "+----+---------+---------------+-----------+------------+\n"
     "| k  | r       | max_name      | min_name  | min_region |\n"
     "+----+---------+---------------+-----------+------------+\n"
     "| 24 | AMERICA | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 23 | EUROPE  | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 22 | EUROPE  | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 19 | EUROPE  | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 17 | AMERICA | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 7  | EUROPE  | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 6  | EUROPE  | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 3  | AMERICA | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 2  | AMERICA | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "| 1  | AMERICA | UNITED STATES | ARGENTINA | AMERICA    |\n"
     "+----+---------+---------------+-----------+------------+\n"},
    // w_nulls: NULL arguments are ignored; an all-NULL argument is NULL on every row, checked
    // with IS NULL (a blank cell would also print for an empty string; the empty string itself is
    // LogicalToExecution.GlobalStringWindowKeepsEmptyStringsAndNulls, since VARCHAR literals are
    // outside gqe-cli's verified grammar and the fixture data has no empty string)
    {"SELECT k, mx, mn, all_null, CASE WHEN all_null IS NULL THEN 1 ELSE 0 END AS "
     "all_null_is_null FROM (SELECT k, max(v) OVER () AS mx, min(v) OVER () AS mn, max(w) OVER "
     "() AS all_null FROM (SELECT n_nationkey AS k, CASE WHEN n_name = 'BRAZIL' THEN NULL ELSE "
     "n_name END AS v, CASE WHEN n_name = 'NOWHERE' THEN n_name ELSE NULL END AS w FROM nation "
     "WHERE n_nationkey < 4) AS t) AS u ORDER BY k",
     "Results (4 rows):\n"
     "+---+--------+---------+----------+------------------+\n"
     "| k | mx     | mn      | all_null | all_null_is_null |\n"
     "+---+--------+---------+----------+------------------+\n"
     "| 0 | CANADA | ALGERIA |          | 1                |\n"
     "| 1 | CANADA | ALGERIA |          | 1                |\n"
     "| 2 | CANADA | ALGERIA |          | 1                |\n"
     "| 3 | CANADA | ALGERIA |          | 1                |\n"
     "+---+--------+---------+----------+------------------+\n"},
    // w_empty: a filter that selects no row at run time: no rows
    {"SELECT n_nationkey AS k, max(n_name) OVER () AS m FROM nation WHERE n_nationkey < "
     "n_regionkey - 100 ORDER BY k",
     "Results (0 rows):\n"},
    // w_byte_order: bytewise order: upper case before lower case (a case-insensitive order gives
    // "blush ..." and "STANDARD ..."); DISTINCT over the window outputs (Prod-DS query_62)
    {"SELECT DISTINCT max(s) OVER () AS mx, min(s) OVER () AS mn FROM (SELECT p_mfgr AS s FROM "
     "part WHERE p_partkey < 4 UNION ALL SELECT p_type AS s FROM part WHERE p_partkey < 4 "
     "UNION ALL SELECT p_name AS s FROM part WHERE p_partkey < 4) AS u",
     "Results (1 rows):\n"
     "+-------------------------------------+---------------------+\n"
     "| mx                                  | mn                  |\n"
     "+-------------------------------------+---------------------+\n"
     "| spring green yellow purple cornsilk | LARGE BRUSHED BRASS |\n"
     "+-------------------------------------+---------------------+\n"},
    // w_distinct_desc: DISTINCT over the window outputs and a key, descending
    {"SELECT DISTINCT n_regionkey AS r, max(n_name) OVER () AS m, min(n_name) OVER () AS n "
     "FROM nation ORDER BY r DESC",
     "Results (5 rows):\n"
     "+---+---------+---------+\n"
     "| r | m       | n       |\n"
     "+---+---------+---------+\n"
     "| 4 | VIETNAM | ALGERIA |\n"
     "| 3 | VIETNAM | ALGERIA |\n"
     "| 2 | VIETNAM | ALGERIA |\n"
     "| 1 | VIETNAM | ALGERIA |\n"
     "| 0 | VIETNAM | ALGERIA |\n"
     "+---+---------+---------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F17: frame-only windows other than MIN/MAX of a bare VARCHAR column keep the base behavior:
 * RANK() OVER () and SUM/MIN of an integer OVER () fail in plan_window.cpp; MAX of VARCHAR with a
 * partition or of a computed VARCHAR fails in gqe-cli's WindowArgument policy.
 */
TEST_F(QepFlightSqlTpchTest, RejectsFrameOnlyWindowsOutsideTheShape)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::string_view frame_only = "GQE currently doesn't support frame-only window";
  constexpr std::string_view argument_error =
    "as a window function over a value outside the verified grammar";
  constexpr std::array<rejected_case, 5> cases{{
    {"SELECT n_nationkey, rank() OVER () AS r FROM nation", frame_only},
    {"SELECT n_nationkey, sum(n_nationkey) OVER () AS s FROM nation", frame_only},
    {"SELECT n_nationkey, min(n_nationkey) OVER () AS m FROM nation", frame_only},
    {"SELECT n_nationkey, max(n_name) OVER (PARTITION BY n_regionkey) AS m FROM nation",
     argument_error},
    {"SELECT n_nationkey, max(CASE WHEN n_name = 'BRAZIL' THEN NULL ELSE n_name END) OVER () AS m "
     "FROM nation",
     argument_error},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F37 (Prod-DS query_62): `ANY_VALUE(x) OVER ()` of a bare VARCHAR column ("GQE does not support
 * ANY_VALUE as a window function"). DuckDB may return any non-null value of the input, NULL if
 * there is none, the same on every row. GQE computes the MIN once on F17's constant key and joins
 * it back, so every row gets one value of the input. Each case is deterministic in DuckDB: one
 * non-null value, none, no rows, or (a_member) only the constant value's membership. The expected
 * tables come from f37_any_value_windows_duckdb.py (DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesAnyValueWindows)
{
  constexpr std::array<exact_case, 5> cases{{
    // a_q62
    {"SELECT DISTINCT n_regionkey AS k, r_name AS r, any_value(r_name) OVER () AS a, max(n_name) "
     "OVER () AS m FROM nation JOIN region ON n_regionkey = r_regionkey WHERE n_regionkey = 1 "
     "ORDER BY k DESC",
     "Results (1 rows):\n"
     "+---+---------+---------+---------------+\n"
     "| k | r       | a       | m             |\n"
     "+---+---------+---------+---------------+\n"
     "| 1 | AMERICA | AMERICA | UNITED STATES |\n"
     "+---+---------+---------+---------------+\n"},
    // a_nulls
    {"SELECT n_nationkey AS k, any_value(r_name) OVER () AS a FROM nation LEFT JOIN (SELECT "
     "r_regionkey, r_name FROM region WHERE r_regionkey = 1) AS r ON n_regionkey = r_regionkey "
     "WHERE n_nationkey < 4 ORDER BY k",
     "Results (4 rows):\n"
     "+---+---------+\n"
     "| k | a       |\n"
     "+---+---------+\n"
     "| 0 | AMERICA |\n"
     "| 1 | AMERICA |\n"
     "| 2 | AMERICA |\n"
     "| 3 | AMERICA |\n"
     "+---+---------+\n"},
    // a_all_null
    {"SELECT k, CASE WHEN a IS NULL THEN 1 ELSE 0 END AS a_is_null FROM (SELECT n_nationkey AS k, "
     "any_value(r_name) OVER () AS a FROM nation LEFT JOIN (SELECT r_regionkey, r_name FROM region "
     "WHERE r_regionkey = 9) AS r ON n_regionkey = r_regionkey WHERE n_nationkey < 3) AS t ORDER "
     "BY k",
     "Results (3 rows):\n"
     "+---+-----------+\n"
     "| k | a_is_null |\n"
     "+---+-----------+\n"
     "| 0 | 1         |\n"
     "| 1 | 1         |\n"
     "| 2 | 1         |\n"
     "+---+-----------+\n"},
    // a_empty
    {"SELECT n_nationkey AS k, any_value(n_name) OVER () AS a FROM nation WHERE n_nationkey < "
     "n_regionkey - 100 ORDER BY k",
     "Results (0 rows):\n"},
    // a_member
    {"SELECT count(*) AS c FROM (SELECT DISTINCT any_value(n_name) OVER () AS a FROM nation) AS d "
     "JOIN nation ON a = n_name",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 1 |\n"
     "+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F37: other ANY_VALUE windows keep the base refusal: with PARTITION BY, ORDER BY or a bounded
 * frame, and of a computed value; an integer argument keeps WindowArgument's refusal.
 */
TEST_F(QepFlightSqlTpchTest, RejectsAnyValueWindowsOutsideTheShape)
{
  constexpr std::string_view any_value = "GQE does not support ANY_VALUE as a window function";
  constexpr std::string_view argument =
    "as a window function over a value outside the verified grammar";
  constexpr std::array<std::pair<std::string_view, std::string_view>, 5> cases{{
    {"SELECT n_nationkey, any_value(n_name) OVER (PARTITION BY n_regionkey) AS a FROM nation",
     any_value},
    {"SELECT n_nationkey, any_value(n_name) OVER (ORDER BY n_nationkey) AS a FROM nation",
     any_value},
    {"SELECT n_nationkey, any_value(n_name) OVER (ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS a "
     "FROM nation",
     any_value},
    {"SELECT n_nationkey, any_value(CASE WHEN n_nationkey = 1 THEN NULL ELSE n_name END) OVER () "
     "AS a FROM nation",
     any_value},
    {"SELECT n_name, any_value(n_nationkey) OVER () AS a FROM nation", argument},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F37b (tgt085, build-089: Prod-DS query_62 failed with "Visiting a generic literal_expression<T>
 * is not implemented"). DataFusion decorrelates a scalar COUNT subquery into a LEFT join whose
 * right side projects `Boolean(true) AS __always_true` (`CASE WHEN __always_true IS NULL THEN 0
 * ELSE cnt END`), so the plan carries a BOOLEAN literal, which the server's plan serialization and
 * the evaluator did not handle. query_62's shape, the COUNT > 0 filter alone, the COUNT as an
 * output (0 through the IS NULL branch) and TRUE and FALSE projected
 * (f37b_boolean_literals_duckdb.py, DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesBooleanLiterals)
{
  constexpr std::array<exact_case, 4> cases{{
    // b_q62
    {"SELECT DISTINCT (p_mfgr), max(p_brand) OVER () AS max_brand, any_value(p_container) OVER () "
     "AS any_container FROM part AS p1 WHERE p_size <= 4 AND p_container = 'LG BOX' AND (SELECT "
     "count(*) AS c FROM part AS p2 WHERE p2.p_mfgr = p1.p_mfgr AND p2.p_container = 'SM BOX' AND "
     "p2.p_size > 45) > 0 ORDER BY p_mfgr",
     "Results (2 rows):\n"
     "+----------------+-----------+---------------+\n"
     "| p_mfgr         | max_brand | any_container |\n"
     "+----------------+-----------+---------------+\n"
     "| Manufacturer#3 | Brand#54  | LG BOX        |\n"
     "| Manufacturer#5 | Brand#54  | LG BOX        |\n"
     "+----------------+-----------+---------------+\n"},
    // b_filter
    {"SELECT n_name FROM nation AS n1 WHERE (SELECT count(*) AS c FROM nation AS n2 WHERE "
     "n2.n_regionkey = n1.n_regionkey AND n2.n_name < 'C') > 0 ORDER BY n_name",
     "Results (10 rows):\n"
     "+---------------+\n"
     "| n_name        |\n"
     "+---------------+\n"
     "| ALGERIA       |\n"
     "| ARGENTINA     |\n"
     "| BRAZIL        |\n"
     "| CANADA        |\n"
     "| ETHIOPIA      |\n"
     "| KENYA         |\n"
     "| MOROCCO       |\n"
     "| MOZAMBIQUE    |\n"
     "| PERU          |\n"
     "| UNITED STATES |\n"
     "+---------------+\n"},
    // b_count
    {"SELECT r_name, (SELECT count(*) AS c FROM nation AS n WHERE n.n_regionkey = r.r_regionkey "
     "AND n.n_name < 'C') AS c FROM region AS r ORDER BY r_name",
     "Results (5 rows):\n"
     "+-------------+---+\n"
     "| r_name      | c |\n"
     "+-------------+---+\n"
     "| AFRICA      | 1 |\n"
     "| AMERICA     | 2 |\n"
     "| ASIA        | 0 |\n"
     "| EUROPE      | 0 |\n"
     "| MIDDLE EAST | 0 |\n"
     "+-------------+---+\n"},
    // b_project
    {"SELECT n_name, true AS t, false AS f FROM nation WHERE n_nationkey < 3 ORDER BY n_name",
     "Results (3 rows):\n"
     "+-----------+------+-------+\n"
     "| n_name    | t    | f     |\n"
     "+-----------+------+-------+\n"
     "| ALGERIA   | true | false |\n"
     "| ARGENTINA | true | false |\n"
     "| BRAZIL    | true | false |\n"
     "+-----------+------+-------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F38 (MLFE uc08): `ROW_NUMBER() OVER (ORDER BY department COLLATE "C")`. DuckDB 1.5.6 orders a
 * VARCHAR under the collation C by its bytes, as without a collation under the campaign database's
 * binary default and as GQE sorts strings, so gqe-cli plans the ORDER BY item `<column> COLLATE
 * "C"` as `<column>` when the column is a plain VARCHAR table column (F38 r2). The keys mix upper
 * and lower case, which NOCASE orders differently; the cases cover a window over a DISTINCT
 * derived table (uc08's shape), a descending query ORDER BY, a sort after a join (customer is one
 * parquet file of one row group, so one input partition) and empty input
 * (f38_collate_c_duckdb.py, DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesCollateC)
{
  constexpr std::array<exact_case, 4> cases{{
    // c_ranks
    {"SELECT s_address, row_number() OVER (ORDER BY s_address COLLATE \"C\") AS r FROM (SELECT "
     "DISTINCT s_address FROM supplier WHERE s_suppkey <= 12) AS u ORDER BY r",
     "Results (12 rows):\n"
     "+-------------------------------------+----+\n"
     "| s_address                           | r  |\n"
     "+-------------------------------------+----+\n"
     "|  0W7IPdkpWycUbQ9Adp6B               | 1  |\n"
     "| ,gJ6K2MKveYxQTN 2EMG3pzg            | 2  |\n"
     "| 9QtKQKXK24fBTYIsb2                  | 3  |\n"
     "| BZ0kXcHUcHjx62L7CjZSql7gbWQ6RPn5X   | 4  |\n"
     "| Rfi4rsA,j2O                         | 5  |\n"
     "| S8AWPqjYlanEQlcDO2WV 97uCVtxCk      | 6  |\n"
     "| TRMhVHz3XiFuhapxucPo1               | 7  |\n"
     "| iLv7z1f1 51re0Rp                    | 8  |\n"
     "| lONEYAh9sFWAF75tO                   | 9  |\n"
     "| qGTQJXogS83a7MBnEweGHKevK           | 10 |\n"
     "| sdrGnXCDRcfriBvY0KL,ipCanOTyK t NN1 | 11 |\n"
     "| zaux5FTzToEg                        | 12 |\n"
     "+-------------------------------------+----+\n"},
    // c_desc
    {"SELECT s_suppkey, s_address FROM supplier WHERE s_suppkey <= 12 ORDER BY s_address COLLATE "
     "\"C\" DESC LIMIT 6",
     "Results (6 rows):\n"
     "+-----------+-------------------------------------+\n"
     "| s_suppkey | s_address                           |\n"
     "+-----------+-------------------------------------+\n"
     "| 6         | zaux5FTzToEg                        |\n"
     "| 1         | sdrGnXCDRcfriBvY0KL,ipCanOTyK t NN1 |\n"
     "| 4         | qGTQJXogS83a7MBnEweGHKevK           |\n"
     "| 5         | lONEYAh9sFWAF75tO                   |\n"
     "| 11        | iLv7z1f1 51re0Rp                    |\n"
     "| 2         | TRMhVHz3XiFuhapxucPo1               |\n"
     "+-----------+-------------------------------------+\n"},
    // c_join
    {"SELECT c_custkey, c_address FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE "
     "c_custkey <= 40 ORDER BY c_address COLLATE \"C\" LIMIT 8",
     "Results (8 rows):\n"
     "+-----------+----------------------------------------+\n"
     "| c_custkey | c_address                              |\n"
     "+-----------+----------------------------------------+\n"
     "| 6         |  g1s,pzDenUEBW3O,2 pxu0f9n2g64rJrt5E   |\n"
     "| 29        |  hVQNzLtqGpgUXNMY0wlZVstaf52mXXxJ      |\n"
     "| 15        | 3y4KK4CcfNwNCTP0u0p1Rk6aeghe3Z30mo0VnD |\n"
     "| 21        | 42E5BARtqjomD                          |\n"
     "| 2         | 487LW1dovn6Q4dMVymKwwLE9OKf3QG         |\n"
     "| 4         | 4u58h fqkyE                            |\n"
     "| 7         | 8OkMVLQ1dK6Mbu6WG9 w4pLGQ n7MQ         |\n"
     "| 35        | 8mH4knWDpsifY                          |\n"
     "+-----------+----------------------------------------+\n"},
    // c_empty
    {"SELECT s_address, row_number() OVER (ORDER BY s_address COLLATE \"C\") AS r FROM supplier "
     "WHERE s_suppkey < 0",
     "Results (0 rows):\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F38: other collations, positions and spellings stay refused, as does COLLATE "C" on a value that
 * is not a plain VARCHAR table column (DuckDB: "COLLATE can only be applied to varchar columns";
 * a UNION or CASE may coerce it, Codex review-f38-r1).
 */
TEST_F(QepFlightSqlTpchTest, RejectsOtherCollations)
{
  constexpr std::string_view collate = "Unsupported ast node in sqltorel: Collate";
  // build-091: gqe-cli prints the planning error in Rust's debug form, which escapes the quotes
  // of "C" (`Plan("... COLLATE \"C\" ...")`); the substring avoids them.
  constexpr std::string_view varchar = "only on a plain VARCHAR table column";
  constexpr std::array<std::pair<std::string_view, std::string_view>, 8> cases{{
    {"SELECT n_name FROM nation ORDER BY n_name COLLATE NOCASE", collate},
    {"SELECT n_name FROM nation WHERE n_name COLLATE \"C\" < 'B' ORDER BY n_name", collate},
    {"SELECT n_name, count(*) AS n FROM nation GROUP BY n_name COLLATE \"C\"", collate},
    {"SELECT n_nationkey FROM nation ORDER BY n_nationkey COLLATE \"C\"", varchar},
    {"SELECT n_name FROM nation ORDER BY n_name COLLATE 'C'", varchar},
    {"SELECT n.n_name FROM nation AS n ORDER BY n.n_name COLLATE \"C\"", varchar},
    {"SELECT s FROM (SELECT r_name AS s FROM region UNION ALL SELECT p_mfgr AS s FROM part) AS a "
     "ORDER BY s COLLATE \"C\"",
     varchar},
    {"SELECT n_comment AS \"N_Name\", n_name FROM nation ORDER BY n_name COLLATE \"C\"", varchar},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F38b (MLFE uc08: `EXTRACT(DOW FROM date)`, "Unsupported datetime component string: dow").
 * DuckDB 1.5.6 numbers the days of the week from Sunday = 0 to Saturday = 6 for DOW and its alias
 * WEEKDAY, and from Monday = 1 to Sunday = 7 for ISODOW, for a DATE and a TIMESTAMP alike, as
 * BIGINT. Before F38b GQE rejected DOW and ISODOW and computed WEEKDAY as ISODOW. The cases cover
 * all seven days over every partition of orders with exact counts, a TIMESTAMP, uc08's
 * weekday_number (also with an INTEGER THEN branch, F38b r2: DataFusion typed the part INT32), an
 * ISODOW that DataFusion's optimizer folds (F38b r2: DataFusion counts it from Monday = 0), Codex's
 * G-CF r2 counterexample `2147483647::INTEGER + EXTRACT(MONTH ...)` (F38b r2: DuckDB's BIGINT
 * 2147483648; refused before, when DataFusion's INT32 EXTRACT wrapped), a filter and an empty
 * input (f38b_extract_dow_duckdb.py, DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesExtractDayOfWeek)
{
  constexpr std::array<exact_case, 10> cases{{
    // e_dow
    {"SELECT EXTRACT(DOW FROM o_orderdate) AS d, count(*) AS n, min(o_orderdate) AS f FROM orders "
     "GROUP BY d ORDER BY d",
     "Results (7 rows):\n"
     "+---+------+------------+\n"
     "| d | n    | f          |\n"
     "+---+------+------------+\n"
     "| 0 | 2115 | 1992-01-05 |\n"
     "| 1 | 2226 | 1992-01-06 |\n"
     "| 2 | 2067 | 1992-01-07 |\n"
     "| 3 | 2145 | 1992-01-01 |\n"
     "| 4 | 2165 | 1992-01-02 |\n"
     "| 5 | 2084 | 1992-01-03 |\n"
     "| 6 | 2198 | 1992-01-04 |\n"
     "+---+------+------------+\n"},
    // e_dow_ts
    {"SELECT EXTRACT(DOW FROM CAST(o_orderdate AS TIMESTAMP)) AS d, count(*) AS n FROM orders "
     "GROUP BY d ORDER BY d",
     "Results (7 rows):\n"
     "+---+------+\n"
     "| d | n    |\n"
     "+---+------+\n"
     "| 0 | 2115 |\n"
     "| 1 | 2226 |\n"
     "| 2 | 2067 |\n"
     "| 3 | 2145 |\n"
     "| 4 | 2165 |\n"
     "| 5 | 2084 |\n"
     "| 6 | 2198 |\n"
     "+---+------+\n"},
    // e_uc08
    {"SELECT CASE WHEN EXTRACT(DOW FROM o_orderdate) = 0 THEN 7 ELSE EXTRACT(DOW FROM o_orderdate) "
     "END AS w, count(*) AS n FROM orders GROUP BY w ORDER BY w",
     "Results (7 rows):\n"
     "+---+------+\n"
     "| w | n    |\n"
     "+---+------+\n"
     "| 1 | 2226 |\n"
     "| 2 | 2067 |\n"
     "| 3 | 2145 |\n"
     "| 4 | 2165 |\n"
     "| 5 | 2084 |\n"
     "| 6 | 2198 |\n"
     "| 7 | 2115 |\n"
     "+---+------+\n"},
    // e_uc08_int
    {"SELECT CASE WHEN EXTRACT(DOW FROM o_orderdate) = 0 THEN 7::INTEGER ELSE EXTRACT(DOW FROM "
     "o_orderdate) END AS w, count(*) AS n FROM orders GROUP BY w ORDER BY w",
     "Results (7 rows):\n"
     "+---+------+\n"
     "| w | n    |\n"
     "+---+------+\n"
     "| 1 | 2226 |\n"
     "| 2 | 2067 |\n"
     "| 3 | 2145 |\n"
     "| 4 | 2165 |\n"
     "| 5 | 2084 |\n"
     "| 6 | 2198 |\n"
     "| 7 | 2115 |\n"
     "+---+------+\n"},
    // e_isodow_folded
    {"SELECT EXTRACT(ISODOW FROM CASE WHEN TRUE THEN DATE '2024-06-02' ELSE o_orderdate END) AS i, "
     "count(*) AS n FROM orders GROUP BY i",
     "Results (1 rows):\n"
     "+---+-------+\n"
     "| i | n     |\n"
     "+---+-------+\n"
     "| 7 | 15000 |\n"
     "+---+-------+\n"},
    // e_gcf_sum
    {"SELECT count(*) AS c FROM orders WHERE o_orderkey < 2147483647::INTEGER + EXTRACT(MONTH FROM "
     "DATE '2000-01-01')",
     "Results (1 rows):\n"
     "+-------+\n"
     "| c     |\n"
     "+-------+\n"
     "| 15000 |\n"
     "+-------+\n"},
    // e_weekday
    {"SELECT EXTRACT(WEEKDAY FROM o_orderdate) AS d, count(*) AS n FROM orders GROUP BY d ORDER BY "
     "d",
     "Results (7 rows):\n"
     "+---+------+\n"
     "| d | n    |\n"
     "+---+------+\n"
     "| 0 | 2115 |\n"
     "| 1 | 2226 |\n"
     "| 2 | 2067 |\n"
     "| 3 | 2145 |\n"
     "| 4 | 2165 |\n"
     "| 5 | 2084 |\n"
     "| 6 | 2198 |\n"
     "+---+------+\n"},
    // e_isodow
    {"SELECT EXTRACT(ISODOW FROM o_orderdate) AS d, count(*) AS n FROM orders GROUP BY d ORDER BY "
     "d",
     "Results (7 rows):\n"
     "+---+------+\n"
     "| d | n    |\n"
     "+---+------+\n"
     "| 1 | 2226 |\n"
     "| 2 | 2067 |\n"
     "| 3 | 2145 |\n"
     "| 4 | 2165 |\n"
     "| 5 | 2084 |\n"
     "| 6 | 2198 |\n"
     "| 7 | 2115 |\n"
     "+---+------+\n"},
    // e_sunday
    {"SELECT o_orderkey, o_orderdate FROM orders WHERE EXTRACT(DOW FROM o_orderdate) = 0 ORDER BY "
     "o_orderkey LIMIT 5",
     "Results (5 rows):\n"
     "+------------+-------------+\n"
     "| o_orderkey | o_orderdate |\n"
     "+------------+-------------+\n"
     "| 2          | 1996-12-01  |\n"
     "| 32         | 1995-07-16  |\n"
     "| 96         | 1994-04-17  |\n"
     "| 98         | 1994-09-25  |\n"
     "| 99         | 1994-03-13  |\n"
     "+------------+-------------+\n"},
    // e_empty
    {"SELECT EXTRACT(DOW FROM o_orderdate) AS d, count(*) AS n FROM orders WHERE o_orderkey < 0 "
     "GROUP BY d",
     "Results (0 rows):\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F38b: DuckDB's EXTRACT(MILLISECOND) counts the seconds in (12.345 s is 12345 milliseconds),
 * cuDF's component only the fraction, and DuckDB 1.5.6 has no NANOSECOND part (it rejects the
 * query), so GQE refuses both.
 */
TEST_F(QepFlightSqlTpchTest, RejectsExtractOfSubsecondParts)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;
  for (auto const* sql :
       {"SELECT EXTRACT(MILLISECOND FROM CAST(o_orderdate AS TIMESTAMP)) AS m FROM orders LIMIT 1",
        "SELECT EXTRACT(NANOSECOND FROM CAST(o_orderdate AS TIMESTAMP)) AS m FROM orders LIMIT 1"}) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("counts the seconds in"), std::string::npos)
      << sql << "\nOutput:\n"
      << output;
  }
}

/**
 * F17: `nullif` (Prod-DS query_40: "SubstraitParser cannot parse binary scalar function
 * \"nullif\""), DuckDB 1.5.6's macro `CASE WHEN a = b THEN NULL ELSE a END`, in query_40's shape
 * only: an integer COUNT cast to DECIMAL, compared with a zero, read at once as DOUBLE. A NULLIF of
 * a zero count is NULL. Other operands are refused (RejectsNullIfOutsideTheShape). The expected
 * tables come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesNullIf)
{
  constexpr std::array<exact_case, 4> cases{{
    // n_q40: Prod-DS query_40: a ratio of two keyless COUNTs
    {"SELECT CAST(CAST(amc AS DECIMAL(15, 4)) AS DOUBLE) / CAST(NULLIF(CAST(pmc AS DECIMAL(15, "
     "4)), 0) AS DOUBLE) AS ratio FROM (SELECT count(*) AS amc FROM nation WHERE n_regionkey = "
     "1) AS a, (SELECT count(*) AS pmc FROM nation WHERE n_regionkey < 2) AS p",
     "Results (1 rows):\n"
     "+-------+\n"
     "| ratio |\n"
     "+-------+\n"
     "| 0.5   |\n"
     "+-------+\n"},
    // n_q40_zero: the COUNT of a filter that selects no row at run time is 0: NULL ratio
    {"SELECT CAST(CAST(amc AS DECIMAL(15, 4)) AS DOUBLE) / CAST(NULLIF(CAST(pmc AS DECIMAL(15, "
     "4)), 0) AS DOUBLE) AS ratio FROM (SELECT count(*) AS amc FROM nation WHERE n_regionkey = "
     "1) AS a, (SELECT count(*) AS pmc FROM nation WHERE n_nationkey < n_regionkey - 100) AS p",
     "Results (1 rows):\n"
     "+-------+\n"
     "| ratio |\n"
     "+-------+\n"
     "|       |\n"
     "+-------+\n"},
    // n_grouped: grouped COUNTs, 0 except in one group
    {"SELECT n_regionkey AS r, CAST(NULLIF(CAST(count(CASE WHEN n_name = 'CHINA' THEN n_name "
     "ELSE NULL END) AS DECIMAL(15, 4)), 0) AS DOUBLE) AS c FROM nation GROUP BY n_regionkey "
     "ORDER BY r",
     "Results (5 rows):\n"
     "+---+-----+\n"
     "| r | c   |\n"
     "+---+-----+\n"
     "| 0 |     |\n"
     "| 1 |     |\n"
     "| 2 | 1.0 |\n"
     "| 3 |     |\n"
     "| 4 |     |\n"
     "+---+-----+\n"},
    // n_having: in HAVING, consumed by IS NULL after the DOUBLE cast
    {"SELECT n_regionkey AS r FROM nation GROUP BY n_regionkey HAVING "
     "CAST(NULLIF(CAST(count(CASE WHEN n_name = 'CHINA' THEN n_name ELSE NULL END) AS "
     "DECIMAL(15, 4)), 0) AS DOUBLE) IS NULL ORDER BY r",
     "Results (4 rows):\n"
     "+---+\n"
     "| r |\n"
     "+---+\n"
     "| 0 |\n"
     "| 1 |\n"
     "| 3 |\n"
     "| 4 |\n"
     "+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F17: `nullif` outside query_40's shape fails in gqe-cli's NullIf policy: a SUM (its FLOAT64
 * equality classes differ from DuckDB's DECIMAL), a value not read as DOUBLE (the result type would
 * be DataFusion's coerced type), a non-zero literal, a COUNT without the DECIMAL cast, an integer,
 * a VARCHAR and a DOUBLE (DuckDB's NaN = NaN is true).
 */
TEST_F(QepFlightSqlTpchTest, RejectsNullIfOutsideTheShape)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::string_view error = "GQE supports nullif only";
  constexpr std::array<std::string_view, 7> cases{{
    "SELECT CAST(NULLIF(CAST(sum(n_nationkey) AS DECIMAL(15, 4)), 0) AS DOUBLE) AS s FROM nation",
    "SELECT NULLIF(CAST(count(*) AS DECIMAL(15, 4)), 0) AS c FROM nation",
    "SELECT CAST(NULLIF(CAST(count(*) AS DECIMAL(15, 4)), 25) AS DOUBLE) AS c FROM nation",
    "SELECT CAST(NULLIF(count(*), 0) AS DOUBLE) AS c FROM nation",
    "SELECT CAST(NULLIF(n_nationkey, 0) AS DOUBLE) AS k FROM nation",
    "SELECT NULLIF(n_name, 'CHINA') AS n FROM nation",
    "SELECT CAST(NULLIF(CAST(c_acctbal AS DOUBLE), 0) AS DOUBLE) AS b FROM customer",
  }};
  for (auto const sql : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F9: FULL OUTER joins (SNB bi-8, Prod-DS query_38 and query_46: "broadcast QEP lowering supports
 * only inner, left, left-semi, and left-anti joins"). gqe-cli accepts them only under the guard
 * framework's FullJoin policy (rust/gqe-cli/src/guard.rs): equalities of grammar keys (integers,
 * DATE, TIMESTAMP, VARCHAR) over load-manifest columns, without a residual. NULL keys (from LEFT
 * joins), duplicates, empty sides, VARCHAR keys in both orientations. Residuals, DOUBLE keys and
 * CASE keys with an integer predicate are refused (RejectsTruncatingSortKeysAndFullResiduals). The
 * expected tables come from the DuckDB oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesFullOuterJoins)
{
  constexpr std::array<exact_case, 7> cases{{
    // full_null_keys_duplicates: NULL keys from LEFT joins on both sides stay unmatched (each row
    // once), a region with a NULL key, nations whose key is NULL, duplicate left keys
    {"WITH a AS (SELECT n.n_nationkey, r.r_regionkey AS rk FROM nation AS n LEFT JOIN (SELECT "
     "r_regionkey FROM region WHERE r_regionkey <> 1) AS r ON r.r_regionkey = n.n_regionkey "
     "WHERE n.n_nationkey < 10), b AS (SELECT r.r_name, x.n_regionkey AS rk FROM region AS r "
     "LEFT JOIN (SELECT DISTINCT n_regionkey FROM nation WHERE n_regionkey <> 2) AS x ON "
     "x.n_regionkey = r.r_regionkey WHERE r.r_regionkey <> 3) SELECT a.n_nationkey, a.rk AS "
     "a_rk, b.r_name, b.rk AS b_rk FROM a FULL JOIN b ON a.rk = b.rk ORDER BY a.n_nationkey "
     "NULLS FIRST, b.r_name",
     "Results (12 rows):\n"
     "+-------------+------+-------------+------+\n"
     "| n_nationkey | a_rk | r_name      | b_rk |\n"
     "+-------------+------+-------------+------+\n"
     "|             |      | AMERICA     | 1    |\n"
     "|             |      | ASIA        |      |\n"
     "| 0           | 0    | AFRICA      | 0    |\n"
     "| 1           |      |             |      |\n"
     "| 2           |      |             |      |\n"
     "| 3           |      |             |      |\n"
     "| 4           | 4    | MIDDLE EAST | 4    |\n"
     "| 5           | 0    | AFRICA      | 0    |\n"
     "| 6           | 3    |             |      |\n"
     "| 7           | 3    |             |      |\n"
     "| 8           | 2    |             |      |\n"
     "| 9           | 2    |             |      |\n"
     "+-------------+------+-------------+------+\n"},
    // full_empty_right: every left row, NULL-padded
    {"SELECT n.n_nationkey, n.n_regionkey, r.r_name FROM (SELECT n_nationkey, n_regionkey FROM "
     "nation WHERE n_nationkey < 5) AS n FULL JOIN (SELECT r_regionkey, r_name FROM region "
     "WHERE r_regionkey < 0) AS r ON n.n_regionkey = r.r_regionkey ORDER BY n.n_nationkey",
     "Results (5 rows):\n"
     "+-------------+-------------+--------+\n"
     "| n_nationkey | n_regionkey | r_name |\n"
     "+-------------+-------------+--------+\n"
     "| 0           | 0           |        |\n"
     "| 1           | 1           |        |\n"
     "| 2           | 1           |        |\n"
     "| 3           | 1           |        |\n"
     "| 4           | 4           |        |\n"
     "+-------------+-------------+--------+\n"},
    // full_empty_left: every right row, NULL-padded
    {"SELECT n.n_nationkey, r.r_regionkey, r.r_name FROM (SELECT n_nationkey, n_regionkey FROM "
     "nation WHERE n_nationkey < 0) AS n FULL JOIN region AS r ON n.n_regionkey = "
     "r.r_regionkey ORDER BY r.r_regionkey",
     "Results (5 rows):\n"
     "+-------------+-------------+-------------+\n"
     "| n_nationkey | r_regionkey | r_name      |\n"
     "+-------------+-------------+-------------+\n"
     "|             | 0           | AFRICA      |\n"
     "|             | 1           | AMERICA     |\n"
     "|             | 2           | ASIA        |\n"
     "|             | 3           | EUROPE      |\n"
     "|             | 4           | MIDDLE EAST |\n"
     "+-------------+-------------+-------------+\n"},
    // full_both_empty: no rows; exact COUNT(*) of the join
    {"SELECT count(n.n_nationkey) AS nations, count(r.r_name) AS regions, count(*) AS "
     "total_rows FROM (SELECT n_nationkey, n_regionkey FROM nation WHERE n_nationkey < 0) AS n "
     "FULL JOIN (SELECT r_regionkey, r_name FROM region WHERE r_regionkey < 0) AS r ON "
     "n.n_regionkey = r.r_regionkey",
     "Results (1 rows):\n"
     "+---------+---------+------------+\n"
     "| nations | regions | total_rows |\n"
     "+---------+---------+------------+\n"
     "| 0       | 0       | 0          |\n"
     "+---------+---------+------------+\n"},
    // full_duplicates_both_sides: duplicate keys on both sides (pair counts), unmatched left keys
    {"SELECT a.k AS a_k, b.k AS b_k, count(*) AS pairs FROM (SELECT n_regionkey AS k FROM "
     "nation WHERE n_nationkey < 10) AS a FULL JOIN (SELECT n_regionkey AS k FROM nation WHERE "
     "n_nationkey >= 18 AND n_regionkey <> 0) AS b ON a.k = b.k GROUP BY a.k, b.k ORDER BY a.k "
     "NULLS FIRST, b.k NULLS FIRST",
     "Results (5 rows):\n"
     "+-----+-----+-------+\n"
     "| a_k | b_k | pairs |\n"
     "+-----+-----+-------+\n"
     "| 0   |     | 2     |\n"
     "| 1   | 1   | 3     |\n"
     "| 2   | 2   | 4     |\n"
     "| 3   | 3   | 6     |\n"
     "| 4   | 4   | 1     |\n"
     "+-----+-----+-------+\n"},
    // full_string_keys_left_larger: VARCHAR keys with NULLs, the larger input on the left
    {"SELECT a.id, b.rk FROM (SELECT n.n_nationkey AS id, x.n_name AS name FROM nation AS n "
     "LEFT JOIN (SELECT n_nationkey, n_name FROM nation WHERE n_regionkey <> 2) AS x ON "
     "x.n_nationkey = n.n_nationkey WHERE n.n_nationkey < 12) AS a FULL JOIN (SELECT "
     "n_regionkey AS rk, n_name AS name FROM nation WHERE n_nationkey >= 8 AND n_nationkey < "
     "16) AS b ON a.name = b.name ORDER BY a.id NULLS FIRST, b.rk, b.name",
     "Results (18 rows):\n"
     "+----+----+\n"
     "| id | rk |\n"
     "+----+----+\n"
     "|    | 0  |\n"
     "|    | 0  |\n"
     "|    | 2  |\n"
     "|    | 2  |\n"
     "|    | 2  |\n"
     "|    | 4  |\n"
     "| 0  |    |\n"
     "| 1  |    |\n"
     "| 2  |    |\n"
     "| 3  |    |\n"
     "| 4  |    |\n"
     "| 5  |    |\n"
     "| 6  |    |\n"
     "| 7  |    |\n"
     "| 8  |    |\n"
     "| 9  |    |\n"
     "| 10 | 4  |\n"
     "| 11 | 4  |\n"
     "+----+----+\n"},
    // full_string_keys_right_larger: VARCHAR keys, the smaller input on the left (Codex F9 r1: a
    // mark anti join rejects STRING keys)
    {"SELECT a.id, b.rk FROM (SELECT n_regionkey AS rk, n_name AS name FROM nation WHERE "
     "n_nationkey >= 8 AND n_nationkey < 16) AS b FULL JOIN (SELECT n.n_nationkey AS id, "
     "x.n_name AS name FROM nation AS n LEFT JOIN (SELECT n_nationkey, n_name FROM nation "
     "WHERE n_regionkey <> 2) AS x ON x.n_nationkey = n.n_nationkey WHERE n.n_nationkey < 12) "
     "AS a ON b.name = a.name ORDER BY a.id NULLS FIRST, b.rk, b.name",
     "Results (18 rows):\n"
     "+----+----+\n"
     "| id | rk |\n"
     "+----+----+\n"
     "|    | 0  |\n"
     "|    | 0  |\n"
     "|    | 2  |\n"
     "|    | 2  |\n"
     "|    | 2  |\n"
     "|    | 4  |\n"
     "| 0  |    |\n"
     "| 1  |    |\n"
     "| 2  |    |\n"
     "| 3  |    |\n"
     "| 4  |    |\n"
     "| 5  |    |\n"
     "| 6  |    |\n"
     "| 7  |    |\n"
     "| 8  |    |\n"
     "| 9  |    |\n"
     "| 10 | 4  |\n"
     "| 11 | 4  |\n"
     "+----+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F9: ORDER BY over computed keys (SNB bi-8: "concatenate_sort_relation keys must be bare column
 * references"), with ties, NULLs, ASC null orders, plain DESC and LIMIT, and the bi-8 shape with
 * its FULL join. gqe-cli accepts them only under the guard framework's SortKey policy: grammar keys
 * (+ and - of integers, one-branch CASE, coalesce, abs). The cases use plain DESC, whose NULLs
 * come last as in DuckDB (written DESC NULLS FIRST/LAST: KeepsWrittenNullPlacement, fixed in
 * review-gcf-f32 r2, KNOWN-GQE-LIMITS B-11). The expected tables come from the DuckDB oracle over
 * the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesComputedSortKeys)
{
  constexpr std::array<exact_case, 5> cases{{
    // sort_computed_ties_limit: integer addition and a one-branch CASE; IRAN, EGYPT and JORDAN tie
    // on the computed key at the LIMIT boundary and are ordered by n_name
    {"SELECT n_name, n_regionkey, n_nationkey FROM nation WHERE n_regionkey >= 3 ORDER BY "
     "n_regionkey + n_regionkey + CASE WHEN n_name = 'IRAQ' THEN 1 ELSE 0 END DESC, n_name "
     "LIMIT 4",
     "Results (4 rows):\n"
     "+--------+-------------+-------------+\n"
     "| n_name | n_regionkey | n_nationkey |\n"
     "+--------+-------------+-------------+\n"
     "| IRAQ   | 4           | 11          |\n"
     "| EGYPT  | 4           | 4           |\n"
     "| IRAN   | 4           | 10          |\n"
     "| JORDAN | 4           | 13          |\n"
     "+--------+-------------+-------------+\n"},
    // sort_computed_nulls_last_asc: computed key with NULLs (a LEFT join), ASC NULLS LAST, DESC
    // tie-breaker
    {"SELECT t.n_name, t.n_regionkey FROM (SELECT n.n_name, n.n_regionkey, r.r_regionkey AS k "
     "FROM nation AS n LEFT JOIN (SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r "
     "ON r.r_regionkey = n.n_regionkey) AS t ORDER BY t.k + t.n_regionkey ASC NULLS LAST, "
     "t.n_name DESC",
     "Results (25 rows):\n"
     "+----------------+-------------+\n"
     "| n_name         | n_regionkey |\n"
     "+----------------+-------------+\n"
     "| MOZAMBIQUE     | 0           |\n"
     "| MOROCCO        | 0           |\n"
     "| KENYA          | 0           |\n"
     "| ETHIOPIA       | 0           |\n"
     "| ALGERIA        | 0           |\n"
     "| UNITED STATES  | 1           |\n"
     "| PERU           | 1           |\n"
     "| CANADA         | 1           |\n"
     "| BRAZIL         | 1           |\n"
     "| ARGENTINA      | 1           |\n"
     "| UNITED KINGDOM | 3           |\n"
     "| RUSSIA         | 3           |\n"
     "| ROMANIA        | 3           |\n"
     "| GERMANY        | 3           |\n"
     "| FRANCE         | 3           |\n"
     "| SAUDI ARABIA   | 4           |\n"
     "| JORDAN         | 4           |\n"
     "| IRAQ           | 4           |\n"
     "| IRAN           | 4           |\n"
     "| EGYPT          | 4           |\n"
     "| VIETNAM        | 2           |\n"
     "| JAPAN          | 2           |\n"
     "| INDONESIA      | 2           |\n"
     "| INDIA          | 2           |\n"
     "| CHINA          | 2           |\n"
     "+----------------+-------------+\n"},
    // sort_computed_desc_default_nulls: DESC without NULLS FIRST/LAST sorts NULLs last (DuckDB)
    {"SELECT t.n_name, t.n_regionkey FROM (SELECT n.n_name, n.n_regionkey, r.r_regionkey AS k "
     "FROM nation AS n LEFT JOIN (SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r "
     "ON r.r_regionkey = n.n_regionkey WHERE n.n_nationkey < 14) AS t ORDER BY t.k + "
     "t.n_regionkey DESC, t.n_name",
     "Results (14 rows):\n"
     "+-----------+-------------+\n"
     "| n_name    | n_regionkey |\n"
     "+-----------+-------------+\n"
     "| EGYPT     | 4           |\n"
     "| IRAN      | 4           |\n"
     "| IRAQ      | 4           |\n"
     "| JORDAN    | 4           |\n"
     "| FRANCE    | 3           |\n"
     "| GERMANY   | 3           |\n"
     "| ARGENTINA | 1           |\n"
     "| BRAZIL    | 1           |\n"
     "| CANADA    | 1           |\n"
     "| ALGERIA   | 0           |\n"
     "| ETHIOPIA  | 0           |\n"
     "| INDIA     | 2           |\n"
     "| INDONESIA | 2           |\n"
     "| JAPAN     | 2           |\n"
     "+-----------+-------------+\n"},
    // sort_computed_asc_nulls_first: written ASC NULLS FIRST; LIMIT
    {"SELECT t.n_name, t.n_regionkey FROM (SELECT n.n_name, n.n_regionkey, r.r_regionkey AS k "
     "FROM nation AS n LEFT JOIN (SELECT r_regionkey FROM region WHERE r_regionkey <> 2) AS r "
     "ON r.r_regionkey = n.n_regionkey WHERE n.n_nationkey < 14) AS t ORDER BY t.k + "
     "t.n_regionkey ASC NULLS FIRST, t.n_name LIMIT 10",
     "Results (10 rows):\n"
     "+-----------+-------------+\n"
     "| n_name    | n_regionkey |\n"
     "+-----------+-------------+\n"
     "| INDIA     | 2           |\n"
     "| INDONESIA | 2           |\n"
     "| JAPAN     | 2           |\n"
     "| ALGERIA   | 0           |\n"
     "| ETHIOPIA  | 0           |\n"
     "| ARGENTINA | 1           |\n"
     "| BRAZIL    | 1           |\n"
     "| CANADA    | 1           |\n"
     "| FRANCE    | 3           |\n"
     "| GERMANY   | 3           |\n"
     "+-----------+-------------+\n"},
    // bi8_shape: SNB bi-8: FULL join of an interest list and per-person counts, two LEFT joins,
    // ORDER BY score + coalesce(sum(...), 0) DESC, id LIMIT
    {"WITH interested AS (SELECT c_custkey AS id FROM customer WHERE c_mktsegment = 'BUILDING' "
     "AND c_custkey < 120), messages AS (SELECT o_custkey AS id, count(*) AS cnt FROM orders "
     "WHERE o_orderpriority = '1-URGENT' AND o_custkey < 150 GROUP BY o_custkey), score AS "
     "(SELECT coalesce(interested.id, messages.id) AS id, CASE WHEN interested.id IS NULL THEN "
     "0 ELSE 100 END + coalesce(messages.cnt, 0) AS score FROM interested FULL JOIN messages "
     "ON interested.id = messages.id), knows AS (SELECT o_custkey AS p1, o_custkey + CASE WHEN "
     "o_orderkey < 1500 THEN 1 ELSE 4 END AS p2 FROM orders WHERE o_orderkey < 3000) SELECT "
     "p.id, p.score, coalesce(sum(f.score), 0) AS friends_score FROM score AS p LEFT JOIN "
     "knows ON knows.p1 = p.id LEFT JOIN score AS f ON f.id = knows.p2 GROUP BY p.id, p.score "
     "ORDER BY p.score + coalesce(sum(f.score), 0) DESC, p.id LIMIT 20",
     "Results (20 rows):\n"
     "+-----+-------+---------------+\n"
     "| id  | score | friends_score |\n"
     "+-----+-------+---------------+\n"
     "| 38  | 1     | 200           |\n"
     "| 13  | 102   | 6             |\n"
     "| 73  | 108   | 0             |\n"
     "| 40  | 104   | 3             |\n"
     "| 64  | 101   | 6             |\n"
     "| 109 | 106   | 1             |\n"
     "| 79  | 4     | 101           |\n"
     "| 17  | 3     | 100           |\n"
     "| 44  | 3     | 100           |\n"
     "| 98  | 102   | 0             |\n"
     "| 103 | 102   | 0             |\n"
     "| 113 | 102   | 0             |\n"
     "| 116 | 102   | 0             |\n"
     "| 1   | 101   | 0             |\n"
     "| 8   | 101   | 0             |\n"
     "| 11  | 101   | 0             |\n"
     "| 26  | 1     | 100           |\n"
     "| 32  | 101   | 0             |\n"
     "| 47  | 101   | 0             |\n"
     "| 77  | 101   | 0             |\n"
     "+-----+-------+---------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F9 r2: a FULL join whose residual casts to REAL fails loudly instead of comparing in DOUBLE.
 * gqe-cli refuses it (FullJoin policy: equalities of grammar keys only); behind it, the expansion
 * does not expand it and QEP lowering rejects it. The join AST has only INT64 and FLOAT64 casts.
 * REAL (and DuckDB 1.5.6) holds 16777216 and 16777217 as 16777216, so DuckDB matches nations 1 and
 * 2 and returns 3 rows; the DOUBLE comparison matches none and returns 4 (Codex F9 r1).
 */
TEST_F(QepFlightSqlTpchTest, RejectsFullJoinsWithWidenedCasts)
{
  // The QEP backend, where FULL joins are new; the default backend is the legacy one (Codex F9 r3).
  auto [set_exit_code, set_output] =
    set_execution_backend(gqe::to_string(gqe::execution_backend_type::qep_task_graph));
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;
  auto [exit_code, output] = run_sql(
    g_config.client_bin,
    g_server.port(),
    "SELECT a.n_nationkey AS a_key, b.n_nationkey AS b_key FROM (SELECT n_nationkey, n_regionkey, "
    "n_nationkey + 16777215 AS x FROM nation WHERE n_nationkey IN (1, 2)) AS a FULL JOIN (SELECT "
    "n_nationkey, n_regionkey, n_nationkey + 16777215 AS x FROM nation WHERE n_nationkey IN (1, "
    "2)) AS b ON a.n_regionkey = b.n_regionkey AND CAST(a.x AS REAL) >= CAST(b.x AS REAL) AND "
    "a.n_nationkey < b.n_nationkey");
  EXPECT_NE(exit_code, 0) << "Output:\n" << output;
  EXPECT_NE(output.find("GQE does not support a FULL OUTER join condition over"), std::string::npos)
    << output;
}

/**
 * F9 (Codex F9 r2, r3): computed sort keys and FULL join conditions outside the guard framework's
 * SortKey and FullJoin policies fail before execution. Integer division and casts from DOUBLE to
 * an integer: GQE truncates both, DuckDB 1.5.6 divides as DOUBLE and rounds the cast: it sorts
 * nation 0 first (GQE ties 0 and 1 and returns 1), sorts nation 2 before 3 (1.0 rounds to 1, 1.5
 * to 2; GQE ties both at 1 and returns 3), and its FULL joins return the rows (2, NULL) and
 * (3, 1) (GQE: three unmatched rows). The policies are decided on the written and the coerced
 * plan, so they also see a division that the optimizer extracts as a common expression
 * (`n / 2 + n / 2`) or folds (`1 / 2`), and trace operands through projections and CTEs. Also
 * refused: `*`, FULL residuals that are no equality (also DOUBLE comparisons), DOUBLE keys (NaN
 * matches NaN in DuckDB) and CASE keys with an integer predicate. G-CF: gqe-cli now refuses every
 * integer division and every cast of a DOUBLE to an integer before the policies decide
 * (crate::folding, R1 and R3), so those cases fail with its reasons. F27c (crate::division): an
 * integer divided by a positive integer literal is DuckDB's DOUBLE division, so the `*_int_div`
 * cases no longer truncate; they stay refused by the SortKey policy (a computed DOUBLE sort key)
 * and the FullJoin policy (a residual that is no equality), whose reasons they now expect
 * (build-094).
 */
TEST_F(QepFlightSqlTpchTest, RejectsTruncatingSortKeysAndFullResiduals)
{
  struct rejected_case {
    std::string_view sql;
    std::string_view message;
  };
  constexpr std::string_view sort_message = "GQE does not support a computed sort key over";
  constexpr std::string_view full_message = "GQE does not support a FULL OUTER join condition over";
  constexpr std::string_view cast_message =
    "DuckDB rounds to an integer, DataFusion and GQE truncate";
  constexpr std::array<rejected_case, 16> cases{{
    // sort_int_div
    {"SELECT n_nationkey FROM nation ORDER BY n_nationkey / 2, n_nationkey DESC LIMIT 1",
     sort_message},
    // sort_double_to_bigint
    {"SELECT n_nationkey FROM nation WHERE n_nationkey IN (2, 3) ORDER BY CAST(CAST(n_nationkey "
     "AS DOUBLE) / 2 AS BIGINT), n_nationkey DESC LIMIT 1",
     cast_message},
    // sort_repeated_int_div: DataFusion extracts the common `n_nationkey / 2` into a projection
    {"SELECT n_nationkey FROM nation ORDER BY n_nationkey / 2 + n_nationkey / 2, n_nationkey DESC "
     "LIMIT 1",
     sort_message},
    // sort_repeated_double_to_bigint
    {"SELECT n_nationkey FROM nation WHERE n_nationkey IN (2, 3) ORDER BY CAST(CAST(n_nationkey "
     "AS DOUBLE) / 2 AS BIGINT) + CAST(CAST(n_nationkey AS DOUBLE) / 2 AS BIGINT), n_nationkey "
     "DESC LIMIT 1",
     cast_message},
    // sort_projected_int_div
    {"SELECT n_nationkey FROM (SELECT n_nationkey / 2 AS h, n_nationkey FROM nation) AS t ORDER BY "
     "h * 2, n_nationkey DESC LIMIT 1",
     sort_message},
    // sort_cte_int_div
    {"WITH t AS (SELECT n_nationkey / 2 AS h, n_nationkey FROM nation) SELECT n_nationkey FROM t "
     "ORDER BY h * 2, n_nationkey DESC LIMIT 1",
     sort_message},
    // full_int_div
    {"SELECT a.id, b.rk FROM (SELECT n_nationkey AS id, n_regionkey AS rk FROM nation WHERE "
     "n_nationkey IN (2, 3)) AS a FULL JOIN (SELECT r_regionkey AS rk FROM region WHERE "
     "r_regionkey = 1) AS b ON a.rk = b.rk AND a.id / 2 > b.rk ORDER BY a.id",
     full_message},
    // full_double_to_bigint
    {"SELECT a.id, b.rk FROM (SELECT n_nationkey AS id, n_regionkey AS rk FROM nation WHERE "
     "n_nationkey IN (2, 3)) AS a FULL JOIN (SELECT r_regionkey AS rk FROM region WHERE "
     "r_regionkey = 1) AS b ON a.rk = b.rk AND CAST(CAST(a.id AS DOUBLE) / 2 AS BIGINT) > b.rk "
     "ORDER BY a.id",
     cast_message},
    // full_constant_int_div: F27c folds `1 / 2` to DuckDB's 0.5
    {"SELECT a.id, b.rk FROM (SELECT n_nationkey AS id, n_regionkey AS rk FROM nation WHERE "
     "n_nationkey IN (2, 3)) AS a FULL JOIN (SELECT r_regionkey AS rk FROM region WHERE "
     "r_regionkey = 1) AS b ON a.rk = b.rk AND a.id * (1 / 2) > b.rk ORDER BY a.id",
     full_message},
    // full_projected_int_div
    {"SELECT a.id, b.rk FROM (SELECT n_nationkey AS id, n_regionkey AS rk, n_nationkey / 2 AS h "
     "FROM nation WHERE n_nationkey IN (2, 3)) AS a FULL JOIN (SELECT r_regionkey AS rk FROM "
     "region WHERE r_regionkey = 1) AS b ON a.rk = b.rk AND a.h > b.rk ORDER BY a.id",
     full_message},
    // full_residual: a non-equality residual
    {"SELECT n.n_name, r.r_name FROM (SELECT n_name, n_regionkey, n_nationkey FROM nation "
     "WHERE n_nationkey < 12) AS n FULL JOIN region AS r ON n.n_regionkey = r.r_regionkey AND "
     "n.n_nationkey > r.r_regionkey * 3 ORDER BY n.n_name NULLS FIRST, r.r_name",
     full_message},
    // full_nan_keys: DOUBLE keys
    {"SELECT a.id, b.name FROM (SELECT n_nationkey AS id, CASE WHEN n_nationkey < 3 THEN "
     "CAST('NaN' AS DOUBLE) ELSE CAST(n_regionkey AS DOUBLE) END AS k FROM nation WHERE "
     "n_nationkey < 12) AS a FULL JOIN (SELECT r_name AS name, CASE WHEN r_regionkey = 0 THEN "
     "CAST('NaN' AS DOUBLE) ELSE CAST(r_regionkey AS DOUBLE) END AS k FROM region WHERE "
     "r_regionkey <> 2) AS b ON a.k = b.k ORDER BY a.id NULLS FIRST, b.name",
     full_message},
    // full_double_division: a DOUBLE comparison in the residual
    {"SELECT a.id, b.rk FROM (SELECT n_nationkey AS id, n_regionkey AS rk FROM nation WHERE "
     "n_nationkey IN (2, 3)) AS a FULL JOIN (SELECT r_regionkey AS rk FROM region WHERE "
     "r_regionkey = 1) AS b ON a.rk = b.rk AND CAST(a.id AS DOUBLE) / 2 > b.rk ORDER BY a.id",
     full_message},
    // full_case_integer_predicate: a CASE key with an integer predicate
    {"WITH a AS (SELECT n_nationkey, CASE WHEN n_regionkey = 1 THEN NULL ELSE n_regionkey END "
     "AS rk FROM nation WHERE n_nationkey < 10), b AS (SELECT r_name, CASE WHEN r_regionkey = "
     "2 THEN NULL ELSE r_regionkey END AS rk FROM region WHERE r_regionkey <> 3) SELECT "
     "a.n_nationkey, a.rk AS a_rk, b.r_name, b.rk AS b_rk FROM a FULL JOIN b ON a.rk = b.rk "
     "ORDER BY a.n_nationkey NULLS FIRST, b.r_name",
     full_message},
    // sort_multiplication
    {"SELECT n_name, n_regionkey, n_nationkey FROM nation WHERE n_regionkey >= 3 ORDER BY "
     "n_regionkey * 2 + CASE WHEN n_nationkey > 12 THEN 1 ELSE 0 END DESC, n_name LIMIT 4",
     sort_message},
    // sort_case_between: a CASE key with a BETWEEN predicate
    {"SELECT n_name, n_regionkey FROM nation ORDER BY CASE WHEN n_nationkey BETWEEN 6 AND 11 "
     "THEN NULL ELSE n_regionkey + 1 END ASC NULLS LAST, n_name DESC",
     sort_message},
  }};
  // gqe-cli rejects the plans before any backend runs them; the QEP backend is selected so that a
  // plan that passed would run where computed sort keys and FULL joins are new (Codex F9 r3).
  auto [set_exit_code, set_output] =
    set_execution_backend(gqe::to_string(gqe::execution_backend_type::qep_task_graph));
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

namespace {

/**
 * @brief `num_branches` UNION ALL branches `SELECT <select> FROM nation WHERE n_nationkey = i %
 * 25`; with `empty_every` > 0, every `empty_every`-th branch selects no row instead.
 */
std::string nation_union_branches(int num_branches, std::string_view select, int empty_every = 0)
{
  std::string sql;
  for (int i = 0; i < num_branches; ++i) {
    if (i > 0) { sql += " UNION ALL "; }
    bool const is_empty = empty_every > 0 && i % empty_every == empty_every - 1;
    sql += std::format(
      "SELECT {} FROM nation WHERE {}",
      select,
      is_empty ? std::string("n_nationkey < 0") : std::format("n_nationkey = {}", i % 25));
  }
  return sql;
}

/** @brief `n_nationkey + n_regionkey + n_nationkey + ...` with `num_terms` terms. */
std::string nested_sum(int num_terms)
{
  std::string sql;
  for (int i = 0; i < num_terms; ++i) {
    if (i > 0) { sql += " + "; }
    sql += i % 2 == 0 ? "n_nationkey" : "n_regionkey";
  }
  return sql;
}

}  // namespace

/**
 * @brief Plans nested deeper than protobuf's default bound of 100 messages (KNOWN-GQE-LIMITS B-24)
 * run end to end. Before F7 the task manager's gRPC parse of an 80-branch UNION ALL (79 nested
 * binary unions in the physical plan) failed with an empty INTERNAL error and the task manager was
 * restarted (Prod-DS query_union_U200), and the node manager rejected the 40-term sum's Substrait
 * plan (depth 128: "Failed to parse Substrait plan from binary data", as Prod-DS query_join_J200).
 * The SQL is the same as in the DuckDB oracle cases that produced the expected tables.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDeepPlans)
{
  auto const union_grouped_sql = "SELECT k, name, count(*) AS c FROM (" +
                                 nation_union_branches(80, "n_nationkey AS k, n_name AS name") +
                                 ") u GROUP BY k, name ORDER BY k";
  auto const union_aggregates_sql =
    "SELECT count(*) AS c, sum(k) AS s, min(k) AS lo, max(k) AS hi FROM (" +
    nation_union_branches(80, "n_nationkey AS k", 10) + ") u";
  auto const expression_sql = "SELECT n_nationkey AS k, " + nested_sum(40) +
                              " AS e FROM nation WHERE n_nationkey < 4 ORDER BY k";
  std::array<exact_case, 3> const cases{{
    // deep_union_grouped
    {union_grouped_sql,
     "Results (25 rows):\n"
     "+----+----------------+---+\n"
     "| k  | name           | c |\n"
     "+----+----------------+---+\n"
     "| 0  | ALGERIA        | 4 |\n"
     "| 1  | ARGENTINA      | 4 |\n"
     "| 2  | BRAZIL         | 4 |\n"
     "| 3  | CANADA         | 4 |\n"
     "| 4  | EGYPT          | 4 |\n"
     "| 5  | ETHIOPIA       | 3 |\n"
     "| 6  | FRANCE         | 3 |\n"
     "| 7  | GERMANY        | 3 |\n"
     "| 8  | INDIA          | 3 |\n"
     "| 9  | INDONESIA      | 3 |\n"
     "| 10 | IRAN           | 3 |\n"
     "| 11 | IRAQ           | 3 |\n"
     "| 12 | JAPAN          | 3 |\n"
     "| 13 | JORDAN         | 3 |\n"
     "| 14 | KENYA          | 3 |\n"
     "| 15 | MOROCCO        | 3 |\n"
     "| 16 | MOZAMBIQUE     | 3 |\n"
     "| 17 | PERU           | 3 |\n"
     "| 18 | CHINA          | 3 |\n"
     "| 19 | ROMANIA        | 3 |\n"
     "| 20 | SAUDI ARABIA   | 3 |\n"
     "| 21 | VIETNAM        | 3 |\n"
     "| 22 | RUSSIA         | 3 |\n"
     "| 23 | UNITED KINGDOM | 3 |\n"
     "| 24 | UNITED STATES  | 3 |\n"
     "+----+----------------+---+\n"},
    // deep_union_aggregates: 8 of the 80 branches are empty.
    {union_aggregates_sql,
     "Results (1 rows):\n"
     "+----+-----+----+----+\n"
     "| c  | s   | lo | hi |\n"
     "+----+-----+----+----+\n"
     "| 72 | 808 | 0  | 24 |\n"
     "+----+-----+----+----+\n"},
    // deep_expression
    {expression_sql,
     "Results (4 rows):\n"
     "+---+----+\n"
     "| k | e  |\n"
     "+---+----+\n"
     "| 0 | 0  |\n"
     "| 1 | 40 |\n"
     "| 2 | 60 |\n"
     "| 3 | 80 |\n"
     "+---+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F8 r4 (Codex F8 r3): join residuals with casts that the base engine executed keep the base
 * path. r3 accepted only INT64 and FLOAT64 casts in the join AST, so LEFT, semi/anti and keyless
 * joins with INTEGER casts failed in QEP lowering, and an inner join moved a TRY_CAST into the
 * regular evaluator, which wraps (65 / 910 instead of 30 / 175). The AST computes an integer cast
 * in INT64, as the base did. F8 r5 (Codex F8 r4): the keyless case is an inner join, which QEP
 * lowers on base and candidate (QEP rejects a keyless LEFT join), and a BOOLEAN cast in a split
 * residual runs in the regular filter: the AST lowers a cast to BOOLEAN as an INT64 cast, which
 * compares the keys instead of their truth values (92 / 1090 instead of 8 / 50). The SQL is the
 * same as in the DuckDB oracle cases that produced the expected tables.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesJoinResidualsWithIntegerCasts)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;
  constexpr std::array<exact_case, 6> cases{{
    // left_integer_cast_residual: LEFT join, INTEGER casts in the residual
    {"SELECT a.n_nationkey AS k, b.n_nationkey AS m FROM nation AS a LEFT JOIN nation AS b ON "
     "a.n_regionkey = b.n_regionkey AND CAST(a.n_nationkey AS INTEGER) > CAST(b.n_nationkey AS "
     "INTEGER) + 15 ORDER BY k, m",
     "Results (28 rows):\n"
     "+----+---+\n"
     "| k  | m |\n"
     "+----+---+\n"
     "| 0  |   |\n"
     "| 1  |   |\n"
     "| 2  |   |\n"
     "| 3  |   |\n"
     "| 4  |   |\n"
     "| 5  |   |\n"
     "| 6  |   |\n"
     "| 7  |   |\n"
     "| 8  |   |\n"
     "| 9  |   |\n"
     "| 10 |   |\n"
     "| 11 |   |\n"
     "| 12 |   |\n"
     "| 13 |   |\n"
     "| 14 |   |\n"
     "| 15 |   |\n"
     "| 16 | 0 |\n"
     "| 17 | 1 |\n"
     "| 18 |   |\n"
     "| 19 |   |\n"
     "| 20 | 4 |\n"
     "| 21 |   |\n"
     "| 22 | 6 |\n"
     "| 23 | 6 |\n"
     "| 23 | 7 |\n"
     "| 24 | 1 |\n"
     "| 24 | 2 |\n"
     "| 24 | 3 |\n"
     "+----+---+\n"},
    // semi_anti_integer_cast_residual: semi and anti joins, INTEGER casts in the residual
    {"SELECT a.n_nationkey AS k FROM nation AS a WHERE EXISTS (SELECT 1 FROM nation AS b WHERE "
     "b.n_regionkey = a.n_regionkey AND CAST(b.n_nationkey AS INTEGER) > CAST(a.n_nationkey AS "
     "INTEGER) + 10) AND NOT EXISTS (SELECT 1 FROM nation AS c WHERE c.n_regionkey = "
     "a.n_regionkey AND CAST(c.n_nationkey AS INTEGER) < CAST(a.n_nationkey AS INTEGER) - 12) "
     "ORDER BY k",
     "Results (10 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "| 0 |\n"
     "| 1 |\n"
     "| 2 |\n"
     "| 3 |\n"
     "| 4 |\n"
     "| 5 |\n"
     "| 6 |\n"
     "| 7 |\n"
     "| 8 |\n"
     "| 9 |\n"
     "+---+\n"},
    // keyless_inner_integer_cast: a keyless inner join on INTEGER casts
    {"SELECT r.r_regionkey AS k, count(n.n_nationkey) AS c FROM region AS r JOIN nation AS n "
     "ON CAST(n.n_nationkey AS INTEGER) < CAST(r.r_regionkey AS INTEGER) GROUP BY "
     "r.r_regionkey ORDER BY k",
     "Results (4 rows):\n"
     "+---+---+\n"
     "| k | c |\n"
     "+---+---+\n"
     "| 1 | 1 |\n"
     "| 2 | 2 |\n"
     "| 3 | 3 |\n"
     "| 4 | 4 |\n"
     "+---+---+\n"},
    // inner_try_cast_boundary: TRY_CAST at the INT32 boundary in an AST residual (base: 30 / 175)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation AS a JOIN nation AS b ON "
     "a.n_regionkey = b.n_regionkey AND TRY_CAST(a.n_nationkey + 2147483630 AS INTEGER) <= "
     "CAST(b.n_nationkey + 2147483623 AS INTEGER)",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| c  | s   |\n"
     "+----+-----+\n"
     "| 30 | 175 |\n"
     "+----+-----+\n"},
    // inner_boolean_cast_non_ast: BOOLEAN casts in a residual with a non-AST conjunct (DuckDB: 8 /
    // 50)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation AS a JOIN nation AS b ON "
     "a.n_regionkey = b.n_regionkey AND CAST(a.n_nationkey AS BOOLEAN) <> CAST(b.n_nationkey AS "
     "BOOLEAN) AND substr(a.n_name, 1, 1) <> substr(b.n_name, 1, 1)",
     "Results (1 rows):\n"
     "+---+----+\n"
     "| c | s  |\n"
     "+---+----+\n"
     "| 8 | 50 |\n"
     "+---+----+\n"},
    // typed_case_identity_casts_non_ast (Codex F8a r4): INTEGER casts of the INTEGER column p_size
    // in both branches of a CASE, in an OR with a REAL comparison that moves after the join; the
    // casts are exact, so the split join runs (DuckDB 1.5.6: 89052 / 79464437)
    {"SELECT count(*) AS c, sum(a.p_partkey) AS s FROM part a JOIN part b ON a.p_brand = "
     "b.p_brand AND substr(a.p_name, 1, 1) <> substr(b.p_name, 1, 1) AND (CASE WHEN a.p_partkey "
     "< b.p_partkey THEN CAST(a.p_size AS INTEGER) ELSE CAST(b.p_size AS INTEGER) END <= 10 OR "
     "CAST(a.p_retailprice AS REAL) < CAST(b.p_retailprice AS REAL))",
     "Results (1 rows):\n"
     "+-------+----------+\n"
     "| c     | s        |\n"
     "+-------+----------+\n"
     "| 89052 | 79464437 |\n"
     "+-------+----------+\n"},
  }};
  expect_exact_results(cases);
}

// Codex F8a r1: an OR that mixes a narrowing integer cast with a cast the join AST widens. The
// AST computes the TRY_CAST in INT64 without wrapping; the regular evaluator wraps it. With a
// substring key (a non-AST residual) QEP would have to move the OR into a filter after the join, so
// it refuses the join; DuckDB 1.5.6 returns (4, 52) for equal substrings and (46, 326) for unequal
// ones, the filter would give (12, 221) and (69, 814). With DOUBLE instead of REAL the OR stays in
// the join's AST, which computes the TRY_CAST in INT64 too, so QEP refuses that split join as well
// (Codex F8a r6); a split join with only exact integer casts runs (typed_case_integer_double).
// legacy_task_graph is unchanged: it keeps the substring key and returns (4, 52).
TEST_F(QepFlightSqlTpchTest, RefusesMixedCastResidualsAfterTheJoin)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<std::string_view, 8> refused{
    // mixed_cast_or_eq_real
    "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
    "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)=substr(b.n_name,1,1) AND "
    "(TRY_CAST(a.n_nationkey+2147483630 AS INTEGER)<=CAST(b.n_nationkey+2147483623 AS "
    "INTEGER) OR CAST(a.n_nationkey AS REAL)<CAST(b.n_nationkey AS REAL))",
    // mixed_cast_or_ne_real
    "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
    "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND "
    "(TRY_CAST(a.n_nationkey+2147483630 AS INTEGER)<=CAST(b.n_nationkey+2147483623 AS "
    "INTEGER) OR CAST(a.n_nationkey AS REAL)<CAST(b.n_nationkey AS REAL))",
    // typed_case_smallint_real (Codex F8a r4): a CASE over the INTEGER column p_size directly
    // beneath a SMALLINT cast; the CASE is typed INTEGER, so the cast narrows (DuckDB 1.5.6:
    // 138307 / 141129707)
    "SELECT count(*) AS c, sum(a.p_partkey) AS s FROM part a JOIN part b ON a.p_brand = b.p_brand "
    "AND substr(a.p_name, 1, 1) <> substr(b.p_name, 1, 1) AND (CAST(CASE WHEN a.p_partkey < "
    "b.p_partkey THEN a.p_size ELSE b.p_size END AS SMALLINT) <= CAST(b.p_size AS SMALLINT) OR "
    "CAST(a.p_retailprice AS REAL) < CAST(b.p_retailprice AS REAL))",
    // typed_case_smallint_double (Codex F8a r5): with DOUBLE the OR still holds a CASE, which the
    // join AST cannot evaluate, so it moves after the join and the SMALLINT cast is refused too
    "SELECT count(*) AS c, sum(a.p_partkey) AS s FROM part a JOIN part b ON a.p_brand = b.p_brand "
    "AND substr(a.p_name, 1, 1) <> substr(b.p_name, 1, 1) AND (CAST(CASE WHEN a.p_partkey < "
    "b.p_partkey THEN a.p_size ELSE b.p_size END AS SMALLINT) <= CAST(b.p_size AS SMALLINT) OR "
    "CAST(a.p_retailprice AS DOUBLE) < CAST(b.p_retailprice AS DOUBLE))",
    // Codex F8a r6: a split join keeps its AST conjuncts in the join, where a narrowing TRY_CAST
    // is computed in INT64 (no NULL on overflow), so a split join with a narrowing cast in either
    // conjunct list is refused. inner_try_cast_boundary_non_ast (DuckDB 1.5.6: 30 / 175; with >
    // 36 / 368, the INT64 cast would give 62 / 915)
    "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation AS a JOIN nation AS b ON "
    "a.n_regionkey = b.n_regionkey AND TRY_CAST(a.n_nationkey + 2147483630 AS INTEGER) <= "
    "CAST(b.n_nationkey + 2147483623 AS INTEGER) AND substr(a.n_name, 1, 1) <> "
    "substr(b.n_name, 1, 1)",
    "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation AS a JOIN nation AS b ON "
    "a.n_regionkey = b.n_regionkey AND TRY_CAST(a.n_nationkey + 2147483630 AS INTEGER) > "
    "CAST(b.n_nationkey + 2147483623 AS INTEGER) AND substr(a.n_name, 1, 1) <> "
    "substr(b.n_name, 1, 1)",
    // mixed_cast_or_eq_double and mixed_cast_or_ne_double: the OR stays in the split join's AST
    // with its narrowing TRY_CAST (DuckDB 1.5.6: 4 / 52 and 46 / 326)
    "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
    "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)=substr(b.n_name,1,1) AND "
    "(TRY_CAST(a.n_nationkey+2147483630 AS INTEGER)<=CAST(b.n_nationkey+2147483623 AS "
    "INTEGER) OR CAST(a.n_nationkey AS DOUBLE)<CAST(b.n_nationkey AS DOUBLE))",
    "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
    "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND "
    "(TRY_CAST(a.n_nationkey+2147483630 AS INTEGER)<=CAST(b.n_nationkey+2147483623 AS "
    "INTEGER) OR CAST(a.n_nationkey AS DOUBLE)<CAST(b.n_nationkey AS DOUBLE))",
  };
  for (auto const sql : refused) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(
      output.find("GQE does not support an inner join residual that needs a filter after "
                  "the join and contains a cast to an integer type that can change its value"),
      std::string::npos)
      << sql << "\nOutput:\n"
      << output;
  }
  constexpr std::array<exact_case, 1> controls{{
    // typed_case_integer_double (Codex F8a r5): an INTEGER cast directly above a CASE over the
    // INTEGER column p_size (DataFusion keeps it, as the offline plan shows); the OR moves after
    // the join with the CASE, and the cast is exact, so the split join runs
    {"SELECT count(*) AS c, sum(a.p_partkey) AS s FROM part a JOIN part b ON a.p_brand = "
     "b.p_brand AND substr(a.p_name, 1, 1) <> substr(b.p_name, 1, 1) AND (CAST(CASE WHEN "
     "a.p_partkey < b.p_partkey THEN a.p_size ELSE b.p_size END AS INTEGER) <= CAST(b.p_size AS "
     "INTEGER) OR CAST(a.p_retailprice AS DOUBLE) < CAST(b.p_retailprice AS DOUBLE))",
     "Results (1 rows):\n"
     "+--------+-----------+\n"
     "| c      | s         |\n"
     "+--------+-----------+\n"
     "| 138307 | 141129707 |\n"
     "+--------+-----------+\n"},
  }};
  ASSERT_NO_FATAL_FAILURE(expect_exact_results(controls));

  // Codex F8a r2: the legacy control runs on legacy_task_graph (checked with SHOW before it).
  constexpr std::array<exact_case, 1> legacy{{
    // mixed_cast_or_eq_real
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)=substr(b.n_name,1,1) AND "
     "(TRY_CAST(a.n_nationkey+2147483630 AS INTEGER)<=CAST(b.n_nationkey+2147483623 AS "
     "INTEGER) OR CAST(a.n_nationkey AS REAL)<CAST(b.n_nationkey AS REAL))",
     "Results (1 rows):\n"
     "+---+----+\n"
     "| c | s  |\n"
     "+---+----+\n"
     "| 4 | 52 |\n"
     "+---+----+\n"},
  }};
  ASSERT_NO_FATAL_FAILURE(
    expect_exact_results(legacy, gqe::execution_backend_type::legacy_task_graph));
}

// Codex F8a r7: a split join computes an integer cast in INT64 in its AST and in the target type
// after the join, which truncates a fractional DOUBLE and loses TRY_CAST's NULL on overflow, for
// BIGINT targets too; and gqe divides integers in INT64 with truncation, DuckDB's `/` does not.
// On the equal-region, unequal-prefix nation self-join DuckDB 1.5.6 returns (46, 764) for the
// fractional BIGINT cast (truncated: (41, 714)), (92, 1090) for the overflowing TRY_CAST, and
// (27, 463) for the integer division, plain or inside a CASE (truncated: (26, 460)). QEP refuses
// these split joins; an explicit DOUBLE division (inner_case_residual, Prod-DS query_50) runs.
// G-CF: gqe-cli now refuses every integer division and every cast of a DOUBLE to an integer
// before it plans (crate::folding, R1 and R3), so these statements fail there; QEP's refusal of
// such split joins stays as the second line. F27c (crate::division, build-094): the integer
// divisions by 2 are DuckDB's DOUBLE divisions and return DuckDB's (27, 463).
TEST_F(QepFlightSqlTpchTest, RefusesInexactCastsAndIntegerDivisionAfterTheJoin)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refused_case {
    std::string_view sql;
    std::string_view message;
  };
  constexpr std::string_view cast_message =
    "DuckDB rounds to an integer, DataFusion and GQE truncate";
  constexpr std::array<refused_case, 2> refused{{
    // fractional_bigint_cast_non_ast (DuckDB 1.5.6: 46 / 764)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND "
     "CAST((CAST(a.n_nationkey AS DOUBLE) - CAST(b.n_nationkey AS DOUBLE)) * 0.75 AS BIGINT) > 0",
     cast_message},
    // overflowing_bigint_try_cast_non_ast (DuckDB 1.5.6: 92 / 1090)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND "
     "TRY_CAST((CAST(a.n_nationkey AS DOUBLE) + CAST(b.n_nationkey AS DOUBLE)) * 1e10 * 1e9 AS "
     "BIGINT) IS NULL",
     cast_message},
  }};
  for (auto const& [sql, message] : refused) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
  // F27c (build-094): the integer divisions are DuckDB's DOUBLE divisions, which give DuckDB's
  // rows (`test/resource/gqex_tpch_sf0.01/b094_duckdb_division_duckdb.py`).
  constexpr std::array<exact_case, 2> divisions{{
    // integer_division_non_ast
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND "
     "a.n_nationkey / 2 > b.n_nationkey",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| c  | s   |\n"
     "+----+-----+\n"
     "| 27 | 463 |\n"
     "+----+-----+\n"},
    // integer_division_case_non_ast: the division stays inside the CASE (Codex F8a r8: a Boolean
    // CASE is simplified into conjuncts, this integer CASE is not)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND CASE WHEN "
     "a.n_nationkey > b.n_nationkey THEN a.n_nationkey / 2 ELSE 0 END > b.n_nationkey",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| c  | s   |\n"
     "+----+-----+\n"
     "| 27 | 463 |\n"
     "+----+-----+\n"},
  }};
  expect_exact_results(divisions, gqe::execution_backend_type::qep_task_graph);
}

/**
 * G-CF: DataFusion's optimizer folds column-free expressions on the client with DataFusion's
 * semantics, so before G-CF GQE received `> 0` for `> 1/10` (DuckDB 1.5.6: 0.1), `> -11` for
 * `> 10 ^ (-1)` (`^` is XOR in DataFusion, a power in DuckDB: 0.1), `< 1995-01-02` for
 * `< DATE '1995-01-01' + INTERVAL '36 hours'` (DuckDB: the TIMESTAMP 1995-01-02 12:00, which keeps
 * the orders of 1995-01-02) and a truncating cast of a DOUBLE to INTEGER (DuckDB rounds 1.5 to 2).
 * gqe-cli refuses each form before it plans (crate::folding); since F27c (crate::division) `1/10`
 * is DuckDB's 0.1 and returns DuckDB's rows (build-094). G-CF r3 (Codex review-gcf-f32 r2):
 * the reviewed grammar of constants holds only the campaign's forms; Codex's counterexamples are
 * refused (`2147483647::INTEGER + EXTRACT(...)`, DuckDB 2147483648, was refused while DataFusion's
 * INT32 EXTRACT wrapped; since F38b r2 EXTRACT is BIGINT and ExecutesExtractDayOfWeek checks
 * DuckDB's result): a character class the regex engines read differently (DuckDB keeps 30, DataFusion folds 3), a
 * fractional timestamp cast to TIMESTAMP(3) (DuckDB rounds to midnight), signed zeros (DuckDB:
 * `-0.0 < 0.0` is false) and a DECIMAL(18, 18) sum that overflows in DuckDB.
 */
TEST_F(QepFlightSqlTpchTest, RejectsConstantsFoldedUnlikeDuckDB)
{
  constexpr std::string_view grammar = "outside the reviewed grammar of constant expressions";
  constexpr std::array<std::pair<std::string_view, std::string_view>, 7> cases{{
    {"SELECT count(*) AS c FROM orders WHERE o_orderkey > CAST(regexp_replace(CAST(30 AS TEXT), "
     "'[^0-9--0-]', '', 'g') AS BIGINT)",
     grammar},
    {"SELECT n_nationkey, CAST('1999-12-31 23:59:59.999999' AS TIMESTAMP(3)) AS t FROM nation",
     grammar},
    {"SELECT count(*) AS c FROM nation WHERE -0.0::DOUBLE < 0.0::DOUBLE", grammar},
    {"SELECT n_nationkey, CAST(0.9 AS DECIMAL(18,18)) + CAST(0.9 AS DECIMAL(18,18)) AS v FROM "
     "nation",
     grammar},
    {"SELECT n_nationkey FROM nation WHERE CAST(n_nationkey AS DOUBLE) > 10 ^ (-1) ORDER BY "
     "n_nationkey",
     "GQE does not support the bitwise operator"},
    {"SELECT count(*) AS c FROM orders WHERE o_orderdate < DATE '1995-01-01' + INTERVAL '36 hours'",
     "DuckDB returns a TIMESTAMP with the time of day, DataFusion a DATE without it"},
    {"SELECT CAST(CAST(n_nationkey AS DOUBLE) / 2 AS INTEGER) AS h FROM nation ORDER BY h",
     "DuckDB rounds to an integer, DataFusion and GQE truncate"},
  }};
  for (auto const& [sql, message] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(message), std::string::npos) << sql << "\nOutput:\n" << output;
  }
  // F27c (build-094): `1/10` folds to DuckDB's DOUBLE 0.1, which keeps nations 1 to 24
  // (`test/resource/gqex_tpch_sf0.01/b094_duckdb_division_duckdb.py`).
  constexpr std::array<exact_case, 1> folded{{
    {"SELECT n_nationkey FROM nation WHERE CAST(n_nationkey AS DOUBLE) > 1/10 ORDER BY n_nationkey",
     "Results (24 rows):\n"
     "+-------------+\n"
     "| n_nationkey |\n"
     "+-------------+\n"
     "| 1           |\n"
     "| 2           |\n"
     "| 3           |\n"
     "| 4           |\n"
     "| 5           |\n"
     "| 6           |\n"
     "| 7           |\n"
     "| 8           |\n"
     "| 9           |\n"
     "| 10          |\n"
     "| 11          |\n"
     "| 12          |\n"
     "| 13          |\n"
     "| 14          |\n"
     "| 15          |\n"
     "| 16          |\n"
     "| 17          |\n"
     "| 18          |\n"
     "| 19          |\n"
     "| 20          |\n"
     "| 21          |\n"
     "| 22          |\n"
     "| 23          |\n"
     "| 24          |\n"
     "+-------------+\n"},
  }};
  expect_exact_results(folded);
}

/**
 * @brief Inner equi-joins whose residual the cuDF join AST cannot evaluate (SUBSTR, IN lists, CASE)
 * filter the residual after the join (F8). Before F8 QEP lowering rejected them ("mixed join
 * residual is not supported by the cuDF AST", Prod-DS query_8, query_18 and query_50). A cast the
 * join AST would widen (to FLOAT32) is filtered after the join too (r2); its case compares operands
 * from both inputs, so no prefilter can compute it first (r3). The SQL is the same as in
 * the DuckDB oracle cases that produced the expected tables.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesInnerJoinsWithNonAstResiduals)
{
  auto const qep_backend           = gqe::to_string(gqe::execution_backend_type::qep_task_graph);
  auto [set_exit_code, set_output] = set_execution_backend(qep_backend);
  ASSERT_EQ(set_exit_code, 0) << "SET execution_backend failed. Output:\n" << set_output;
  constexpr std::array<exact_case, 7> cases{{
    // inner_substr_residual
    {"SELECT n_name, r_name FROM nation JOIN region ON n_regionkey = r_regionkey AND "
     "substr(n_name, 1, 1) <> substr(r_name, 1, 1) ORDER BY n_name",
     "Results (23 rows):\n"
     "+----------------+-------------+\n"
     "| n_name         | r_name      |\n"
     "+----------------+-------------+\n"
     "| BRAZIL         | AMERICA     |\n"
     "| CANADA         | AMERICA     |\n"
     "| CHINA          | ASIA        |\n"
     "| EGYPT          | MIDDLE EAST |\n"
     "| ETHIOPIA       | AFRICA      |\n"
     "| FRANCE         | EUROPE      |\n"
     "| GERMANY        | EUROPE      |\n"
     "| INDIA          | ASIA        |\n"
     "| INDONESIA      | ASIA        |\n"
     "| IRAN           | MIDDLE EAST |\n"
     "| IRAQ           | MIDDLE EAST |\n"
     "| JAPAN          | ASIA        |\n"
     "| JORDAN         | MIDDLE EAST |\n"
     "| KENYA          | AFRICA      |\n"
     "| MOROCCO        | AFRICA      |\n"
     "| MOZAMBIQUE     | AFRICA      |\n"
     "| PERU           | AMERICA     |\n"
     "| ROMANIA        | EUROPE      |\n"
     "| RUSSIA         | EUROPE      |\n"
     "| SAUDI ARABIA   | MIDDLE EAST |\n"
     "| UNITED KINGDOM | EUROPE      |\n"
     "| UNITED STATES  | AMERICA     |\n"
     "| VIETNAM        | ASIA        |\n"
     "+----------------+-------------+\n"},
    // inner_or_in_residual
    {"SELECT n_name, r_name FROM nation JOIN region ON n_regionkey = r_regionkey AND "
     "(substr(n_name, 1, 2) IN ('AL', 'AR', 'BR', 'CH') OR r_name = 'ASIA') ORDER BY n_name",
     "Results (8 rows):\n"
     "+-----------+---------+\n"
     "| n_name    | r_name  |\n"
     "+-----------+---------+\n"
     "| ALGERIA   | AFRICA  |\n"
     "| ARGENTINA | AMERICA |\n"
     "| BRAZIL    | AMERICA |\n"
     "| CHINA     | ASIA    |\n"
     "| INDIA     | ASIA    |\n"
     "| INDONESIA | ASIA    |\n"
     "| JAPAN     | ASIA    |\n"
     "| VIETNAM   | ASIA    |\n"
     "+-----------+---------+\n"},
    // inner_case_residual
    {"SELECT n_name, r_name FROM nation JOIN region ON n_regionkey = r_regionkey AND CASE WHEN "
     "r_regionkey > 0 THEN CAST(n_nationkey AS DOUBLE) / CAST(r_regionkey AS DOUBLE) ELSE NULL "
     "END > 5 ORDER BY n_name",
     "Results (8 rows):\n"
     "+----------------+---------+\n"
     "| n_name         | r_name  |\n"
     "+----------------+---------+\n"
     "| CHINA          | ASIA    |\n"
     "| JAPAN          | ASIA    |\n"
     "| PERU           | AMERICA |\n"
     "| ROMANIA        | EUROPE  |\n"
     "| RUSSIA         | EUROPE  |\n"
     "| UNITED KINGDOM | EUROPE  |\n"
     "| UNITED STATES  | AMERICA |\n"
     "| VIETNAM        | ASIA    |\n"
     "+----------------+---------+\n"},
    // inner_residual_count
    {"SELECT count(*) AS c, count(DISTINCT c_custkey) AS d FROM orders JOIN customer ON "
     "o_custkey = c_custkey AND substr(o_orderstatus, 1, 1) <> substr(c_mktsegment, 1, 1)",
     "Results (1 rows):\n"
     "+-------+------+\n"
     "| c     | d    |\n"
     "+-------+------+\n"
     "| 13529 | 1000 |\n"
     "+-------+------+\n"},
    // inner_residual_empty
    {"SELECT count(*) AS c FROM orders JOIN customer ON o_custkey = c_custkey AND "
     "substr(o_orderstatus, 1, 1) <> substr(c_mktsegment, 1, 1) WHERE c_custkey < 0",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // inner_real_cast_residual: the FLOAT32 comparison runs in FLOAT32 (37 rows, sum 657). Its
    // operands come from both inputs, so DataFusion cannot move it into a prefilter; computed in
    // FLOAT64 it keeps 46 rows, sum 764 (Codex F8 r2)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation AS a JOIN nation AS b ON "
     "a.n_regionkey = b.n_regionkey AND CAST(a.n_nationkey + 67108864 AS REAL) > "
     "CAST(b.n_nationkey + 67108864 AS REAL) AND substr(a.n_name, 1, 1) <> substr(b.n_name, 1, 1)",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| c  | s   |\n"
     "+----+-----+\n"
     "| 37 | 657 |\n"
     "+----+-----+\n"},
    // inner_double_cast_residual: the same in FLOAT64 (46 rows, sum 764)
    {"SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation AS a JOIN nation AS b ON "
     "a.n_regionkey = b.n_regionkey AND CAST(a.n_nationkey + 67108864 AS DOUBLE) > "
     "CAST(b.n_nationkey + 67108864 AS DOUBLE) AND substr(a.n_name, 1, 1) <> "
     "substr(b.n_name, 1, 1)",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| c  | s   |\n"
     "+----+-----+\n"
     "| 46 | 764 |\n"
     "+----+-----+\n"},
  }};
  expect_exact_results(cases);
}

/** @brief The value row of `name` in the output of `gqe-cli SHOW <name>`. */
[[nodiscard]] std::optional<std::string> parse_shown_value(std::string_view output,
                                                           std::string_view name)
{
  for (std::size_t line_start = 0; line_start < output.size();) {
    auto const line_end = output.find('\n', line_start);
    auto const line     = output.substr(line_start, line_end - line_start);
    auto const first    = line.find('|');
    auto const second   = first == std::string_view::npos ? first : line.find('|', first + 1);
    auto const third    = second == std::string_view::npos ? second : line.find('|', second + 1);
    if (third != std::string_view::npos &&
        trim_ascii_whitespace(line.substr(first + 1, second - first - 1)) == name) {
      auto const value = trim_ascii_whitespace(line.substr(second + 1, third - second - 1));
      if (!value.empty()) { return std::string(value); }
    }
    if (line_end == std::string_view::npos) { break; }
    line_start = line_end + 1;
  }
  return std::nullopt;
}

/**
 * @brief Sets an optimization parameter for one scope and restores the server's previous value
 * afterwards (F41 r2, Codex review-f41-r1: SET changes the shared node-manager configuration, so
 * later tests must see the value the server had). The previous value is read with SHOW before the
 * SET; the restore is checked with SHOW.
 */
class scoped_parameter {
 public:
  scoped_parameter(std::string name, std::size_t value) : name{std::move(name)}
  {
    auto [show_code, show_output] =
      run_sql(g_config.client_bin, g_server.port(), "SHOW " + this->name);
    previous = parse_shown_value(show_output, this->name);
    if (show_code != 0 || !previous.has_value()) {
      output = "SHOW " + this->name + " failed:\n" + show_output;
      return;
    }
    std::tie(exit_code, output) = run_sql(
      g_config.client_bin, g_server.port(), std::format("SET {} TO {}", this->name, value));
  }
  ~scoped_parameter()
  {
    if (!previous.has_value()) { return; }
    auto [set_code, set_output] =
      run_sql(g_config.client_bin, g_server.port(), "SET " + name + " TO " + *previous);
    EXPECT_EQ(set_code, 0) << "restoring " << name << " failed:\n" << set_output;
    auto [show_code, show_output] = run_sql(g_config.client_bin, g_server.port(), "SHOW " + name);
    EXPECT_EQ(show_code, 0) << show_output;
    EXPECT_EQ(parse_shown_value(show_output, name), previous) << show_output;
  }
  scoped_parameter(scoped_parameter const&)            = delete;
  scoped_parameter& operator=(scoped_parameter const&) = delete;

  std::string name;                     ///< The parameter.
  int exit_code = -1;                   ///< Exit code of the SET statement (-1: not run).
  std::string output;                   ///< Output of the SET statement or the failed SHOW.
  std::optional<std::string> previous;  ///< The server's value before the scope.
};

/**
 * @brief Equi-joins with a residual whose candidate pairs exceed cudf::size_type in one probe batch
 * (F41, Prod-DS query_87: 2.9e9 candidates per probe partition before the residual keeps 2.0e8).
 * The probe slices such a batch by its rows, at most `join_probe_max_pairs` candidates per slice,
 * and applies the residual per slice. It slices only above `join_probe_slice_above` candidates
 * (default 2^31 - 1, where the unsliced probe fails; F41 r3), and only a batch it can slice (a
 * nonempty build, direct probe columns, no probe row above `join_probe_max_pairs`); any other
 * batch runs unsliced as before. The test lowers both values to 1024: each of the 8 probe
 * partitions of `orders` has about 33,000 candidates on `o_custkey` (at most 32 per row). The cases
 * cover INNER and LEFT joins (probe rows whose candidates all fail the residual, many passing
 * candidates per probe row), a filtered LEFT probe input, probe columns inherited from an earlier
 * join (LEFT: the lowering gathers them before the probe, so the batch is sliced; INNER,
 * s_inner_indirect_probe, Prod-DS query_71's shape: they reach the probe, which runs unsliced),
 * an empty probe input, an empty LEFT build input and exact COUNT(*) over the full result.
 * Probe rows with more candidates than the bound (about 1,200 on `o_orderstatus` among the orders
 * below key 10000) run unsliced; build-091: over all orders, the unsliced probe's 107 million
 * candidate positions exceed the test server's 1 GiB memory pool. The expected tables come from
 * test/resource/gqex_tpch_sf0.01/f41_sliced_residual_join_duckdb.py.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSlicedResidualJoin)
{
  scoped_parameter const slice_above{"join_probe_slice_above", 1024};
  ASSERT_EQ(slice_above.exit_code, 0) << "SET join_probe_slice_above failed. Output:\n"
                                      << slice_above.output;
  scoped_parameter const bound{"join_probe_max_pairs", 1024};
  ASSERT_EQ(bound.exit_code, 0) << "SET join_probe_max_pairs failed. Output:\n" << bound.output;
  constexpr std::array<exact_case, 10> cases{{
    // s_inner
    {"SELECT count(*) AS c, sum(o1.o_orderkey) AS s1, sum(o2.o_orderkey) AS s2 FROM orders AS o1 "
     "JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+--------+------------+------------+\n"
     "| c      | s1         | s2         |\n"
     "+--------+------------+------------+\n"
     "| 124210 | 2477769556 | 4954912476 |\n"
     "+--------+------------+------------+\n"},
    // s_inner_groups
    {"SELECT o1.o_orderpriority AS p, count(*) AS c, sum(o2.o_orderkey - o1.o_orderkey) AS d FROM "
     "orders AS o1 JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < "
     "o2.o_orderkey GROUP BY o1.o_orderpriority ORDER BY p",
     "Results (5 rows):\n"
     "+-----------------+-------+-----------+\n"
     "| p               | c     | d         |\n"
     "+-----------------+-------+-----------+\n"
     "| 1-URGENT        | 24901 | 499404028 |\n"
     "| 2-HIGH          | 25215 | 500604248 |\n"
     "| 3-MEDIUM        | 24180 | 479428944 |\n"
     "| 4-NOT SPECIFIED | 25345 | 508509342 |\n"
     "| 5-LOW           | 24569 | 489196358 |\n"
     "+-----------------+-------+-----------+\n"},
    // s_left
    {"SELECT count(*) AS c, count(o2.o_orderkey) AS m, sum(o2.o_orderkey) AS s2 FROM orders AS o1 "
     "LEFT JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+--------+--------+------------+\n"
     "| c      | m      | s2         |\n"
     "+--------+--------+------------+\n"
     "| 125210 | 124210 | 4954912476 |\n"
     "+--------+--------+------------+\n"},
    // s_left_groups
    {"SELECT o1.o_orderpriority AS p, count(*) AS c, count(o2.o_orderkey) AS m FROM orders AS o1 "
     "LEFT JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey + 40000 < "
     "o2.o_orderkey GROUP BY o1.o_orderpriority ORDER BY p",
     "Results (5 rows):\n"
     "+-----------------+------+------+\n"
     "| p               | c    | m    |\n"
     "+-----------------+------+------+\n"
     "| 1-URGENT        | 5032 | 2834 |\n"
     "| 2-HIGH          | 5004 | 2735 |\n"
     "| 3-MEDIUM        | 4821 | 2667 |\n"
     "| 4-NOT SPECIFIED | 5068 | 2893 |\n"
     "| 5-LOW           | 4897 | 2749 |\n"
     "+-----------------+------+------+\n"},
    // s_empty_probe
    {"SELECT count(*) AS c FROM orders AS o1 JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND "
     "o1.o_orderkey < o2.o_orderkey WHERE o1.o_orderkey < 0",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // s_masked_left
    {"SELECT count(*) AS c, count(o2.o_orderkey) AS m, sum(o2.o_orderkey) AS s2 FROM (SELECT "
     "o_custkey, o_orderkey FROM orders WHERE o_orderdate < DATE '1995-01-01') AS o1 LEFT JOIN "
     "orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+-------+-------+------------+\n"
     "| c     | m     | s2         |\n"
     "+-------+-------+------------+\n"
     "| 57214 | 56740 | 2265078590 |\n"
     "+-------+-------+------------+\n"},
    // s_indirect_probe
    {"SELECT count(*) AS c, count(o2.o_orderkey) AS m, sum(o2.o_orderkey) AS s2 FROM (SELECT "
     "o.o_custkey, o.o_orderkey FROM orders AS o JOIN customer AS c ON o.o_custkey = c.c_custkey "
     "WHERE c.c_mktsegment = 'BUILDING') AS o1 LEFT JOIN orders AS o2 ON o1.o_custkey = "
     "o2.o_custkey AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+-------+-------+------------+\n"
     "| c     | m     | s2         |\n"
     "+-------+-------+------------+\n"
     "| 31340 | 31093 | 1245646531 |\n"
     "+-------+-------+------------+\n"},
    // s_inner_indirect_probe
    {"SELECT count(*) AS c, sum(o1.o_orderkey) AS s1, sum(o2.o_orderkey) AS s2 FROM (SELECT "
     "o.o_custkey, o.o_orderkey FROM orders AS o JOIN customer AS c ON o.o_custkey = c.c_custkey) "
     "AS o1 JOIN (SELECT o_custkey, o_orderkey FROM orders WHERE o_orderpriority = '1-URGENT') AS "
     "o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+-------+-----------+------------+\n"
     "| c     | s1        | s2         |\n"
     "+-------+-----------+------------+\n"
     "| 25493 | 514768818 | 1023654021 |\n"
     "+-------+-----------+------------+\n"},
    // s_skew
    {"SELECT count(*) AS c FROM (SELECT o_orderstatus, o_orderkey FROM orders WHERE o_orderkey < "
     "10000) AS o1 JOIN (SELECT o_orderstatus, o_orderkey FROM orders WHERE o_orderkey < 10000) AS "
     "o2 ON o1.o_orderstatus = o2.o_orderstatus AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+---------+\n"
     "| c       |\n"
     "+---------+\n"
     "| 1483549 |\n"
     "+---------+\n"},
    // s_empty_build
    {"SELECT count(*) AS c, count(o2.o_orderkey) AS m FROM orders AS o1 LEFT JOIN (SELECT "
     "o_custkey, o_orderkey FROM orders WHERE o_orderkey < 0) AS o2 ON o1.o_custkey = o2.o_custkey "
     "AND o1.o_orderkey < o2.o_orderkey",
     "Results (1 rows):\n"
     "+-------+---+\n"
     "| c     | m |\n"
     "+-------+---+\n"
     "| 15000 | 0 |\n"
     "+-------+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F42a (Prod-DS query_7): a scalar subquery whose root is LIMIT n (n >= 1, no OFFSET) over
 * an aggregate without grouping keys has one row per evaluation, and gqe-cli removes the LIMIT.
 * query_7's correlated `1.3 * avg(...)` LIMIT 100 compared with a stored DECIMAL, the same table
 * correlated on an integer key with LIMIT 1, a correlated COUNT in the select list (0 through the
 * count-bug CASE) and an uncorrelated LIMIT 5 OFFSET 0. Exact COUNT(*) and integer sums over the
 * full result; no comparison has a near tie. The expected tables come from
 * test/resource/gqex_tpch_sf0.01/f42_one_row_limits_duckdb.py (DuckDB 1.5.6), which also checks
 * that each case equals the case without its LIMIT.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesOneRowSubqueryLimits)
{
  constexpr std::array<exact_case, 4> cases{{
    // q7_shape
    {"SELECT count(*) AS c, sum(o_orderkey) AS s FROM orders, customer WHERE c_custkey = o_custkey "
     "AND c_nationkey < 10 AND o_totalprice > (SELECT 1.3 * avg(o2.o_totalprice) FROM orders AS o2 "
     "WHERE o2.o_custkey = c_custkey AND o2.o_orderdate < DATE '1997-01-01' LIMIT 100)",
     "Results (1 rows):\n"
     "+------+----------+\n"
     "| c    | s        |\n"
     "+------+----------+\n"
     "| 1846 | 54831010 |\n"
     "+------+----------+\n"},
    // same_table
    {"SELECT count(*) AS c, sum(p_partkey) AS s FROM part WHERE p_retailprice > (SELECT "
     "avg(p2.p_retailprice) * 1.03 FROM part AS p2 WHERE p2.p_size = part.p_size LIMIT 1)",
     "Results (1 rows):\n"
     "+-----+---------+\n"
     "| c   | s       |\n"
     "+-----+---------+\n"
     "| 907 | 1150548 |\n"
     "+-----+---------+\n"},
    // count_projection
    {"SELECT n_nationkey AS n, (SELECT count(*) FROM supplier WHERE s_nationkey = n_nationkey AND "
     "s_acctbal > 9000 LIMIT 1) AS c FROM nation WHERE n_nationkey < 8 ORDER BY n",
     "Results (8 rows):\n"
     "+---+---+\n"
     "| n | c |\n"
     "+---+---+\n"
     "| 0 | 1 |\n"
     "| 1 | 0 |\n"
     "| 2 | 1 |\n"
     "| 3 | 1 |\n"
     "| 4 | 0 |\n"
     "| 5 | 0 |\n"
     "| 6 | 1 |\n"
     "| 7 | 1 |\n"
     "+---+---+\n"},
    // uncorrelated
    {"SELECT count(*) AS c FROM orders WHERE o_totalprice > (SELECT 1.3 * avg(o_totalprice) FROM "
     "orders LIMIT 5 OFFSET 0)",
     "Results (1 rows):\n"
     "+------+\n"
     "| c    |\n"
     "+------+\n"
     "| 4575 |\n"
     "+------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief Joins without a join condition (F6): cross joins, `ON TRUE` and uncorrelated scalar
 * subqueries, which DataFusion plans as JoinRels without an expression.
 *
 * The parser executes them as equi-joins on a constant key. The cases cover inner and left joins,
 * a left join with an empty right input (NULL padding), NULLs in both inputs, chains of joins with
 * one-row inputs and a CASE over scalar subqueries (the shape of Prod-DS query_49).
 * `query_49_shape` is Prod-DS query_49 as written, with store_sales/ss_quantity/ss_ext_list_price/
 * ss_net_profit replaced by part/p_size/p_partkey/p_size, reason/r_reason_sk by region/r_regionkey
 * and thresholds that take both CASE branches. Its unreferenced `FROM region WHERE ... LIMIT 100`
 * is an empty ProjectRel above a FetchRel, below the key project (projection_pushdown).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesKeylessJoins)
{
  constexpr std::array<exact_case, 11> cases{{
    // cross_scalar_aggregates
    {"SELECT a.c, b.m, a.c * b.m AS p FROM (SELECT count(*) AS c FROM nation) a, (SELECT "
     "max(r_regionkey) AS m FROM region) b",
     "Results (1 rows):\n"
     "+----+---+-----+\n"
     "| c  | m | p   |\n"
     "+----+---+-----+\n"
     "| 25 | 4 | 100 |\n"
     "+----+---+-----+\n"},
    // cross_rows
    {"SELECT n_nationkey AS n, r_regionkey AS r FROM nation, region WHERE n_nationkey < 3 AND "
     "r_regionkey < 2 ORDER BY n, r",
     "Results (6 rows):\n"
     "+---+---+\n"
     "| n | r |\n"
     "+---+---+\n"
     "| 0 | 0 |\n"
     "| 0 | 1 |\n"
     "| 1 | 0 |\n"
     "| 1 | 1 |\n"
     "| 2 | 0 |\n"
     "| 2 | 1 |\n"
     "+---+---+\n"},
    // cross_join_keyword
    {"SELECT n_name, r_name FROM nation CROSS JOIN region WHERE n_nationkey = 1 ORDER BY "
     "r_name",
     "Results (5 rows):\n"
     "+-----------+-------------+\n"
     "| n_name    | r_name      |\n"
     "+-----------+-------------+\n"
     "| ARGENTINA | AFRICA      |\n"
     "| ARGENTINA | AMERICA     |\n"
     "| ARGENTINA | ASIA        |\n"
     "| ARGENTINA | EUROPE      |\n"
     "| ARGENTINA | MIDDLE EAST |\n"
     "+-----------+-------------+\n"},
    // cross_nulls
    {"SELECT k, v FROM (SELECT CASE WHEN n_nationkey = 0 THEN NULL ELSE n_nationkey END AS k "
     "FROM nation WHERE n_nationkey < 2) a, (SELECT CASE WHEN r_regionkey = 1 THEN NULL ELSE "
     "r_name END AS v FROM region WHERE r_regionkey < 2) b ORDER BY k NULLS FIRST, v NULLS "
     "FIRST",
     "Results (4 rows):\n"
     "+---+--------+\n"
     "| k | v      |\n"
     "+---+--------+\n"
     "|   |        |\n"
     "|   | AFRICA |\n"
     "| 1 |        |\n"
     "| 1 | AFRICA |\n"
     "+---+--------+\n"},
    // left_on_true
    {"SELECT n_nationkey AS n, r_regionkey AS r FROM nation LEFT JOIN region ON TRUE WHERE "
     "n_nationkey < 2 AND (r_regionkey IS NULL OR r_regionkey < 2) ORDER BY n, r",
     "Results (4 rows):\n"
     "+---+---+\n"
     "| n | r |\n"
     "+---+---+\n"
     "| 0 | 0 |\n"
     "| 0 | 1 |\n"
     "| 1 | 0 |\n"
     "| 1 | 1 |\n"
     "+---+---+\n"},
    // left_on_true_empty_right
    {"SELECT n_nationkey AS n, e.r FROM nation LEFT JOIN (SELECT r_regionkey AS r FROM region "
     "WHERE r_regionkey < 0) e ON TRUE WHERE n_nationkey < 3 ORDER BY n",
     "Results (3 rows):\n"
     "+---+---+\n"
     "| n | r |\n"
     "+---+---+\n"
     "| 0 |   |\n"
     "| 1 |   |\n"
     "| 2 |   |\n"
     "+---+---+\n"},
    // inner_on_true
    {"SELECT n_nationkey AS n, r_regionkey AS r FROM nation JOIN region ON TRUE WHERE "
     "n_nationkey = 4 ORDER BY r",
     "Results (5 rows):\n"
     "+---+---+\n"
     "| n | r |\n"
     "+---+---+\n"
     "| 4 | 0 |\n"
     "| 4 | 1 |\n"
     "| 4 | 2 |\n"
     "| 4 | 3 |\n"
     "| 4 | 4 |\n"
     "+---+---+\n"},
    // scalar_subquery_select
    {"SELECT (SELECT count(*) FROM nation) AS a, (SELECT max(r_regionkey) FROM region) AS b, "
     "(SELECT min(o_orderkey) FROM orders) AS c",
     "Results (1 rows):\n"
     "+----+---+---+\n"
     "| a  | b | c |\n"
     "+----+---+---+\n"
     "| 25 | 4 | 1 |\n"
     "+----+---+---+\n"},
    // scalar_subquery_case
    {"SELECT CASE WHEN (SELECT count(*) FROM nation WHERE n_regionkey = 1) > 4 THEN (SELECT "
     "max(n_nationkey) FROM nation) ELSE (SELECT min(n_nationkey) FROM nation) END AS bucket "
     "FROM region WHERE r_regionkey = 1",
     "Results (1 rows):\n"
     "+--------+\n"
     "| bucket |\n"
     "+--------+\n"
     "| 24     |\n"
     "+--------+\n"},
    // cross_three_way
    {"SELECT x.c, y.s, z.m FROM (SELECT count(*) AS c FROM customer) x, (SELECT "
     "sum(o_shippriority) AS s FROM orders) y, (SELECT max(p_size) AS m FROM part) z",
     "Results (1 rows):\n"
     "+------+---+----+\n"
     "| c    | s | m  |\n"
     "+------+---+----+\n"
     "| 1500 | 0 | 50 |\n"
     "+------+---+----+\n"},
    // query_49_shape
    {"SELECT CASE WHEN (SELECT count(*) FROM part WHERE p_size BETWEEN 1 AND 10) > 400 THEN "
     "(SELECT avg(p_partkey) FROM part WHERE p_size BETWEEN 1 AND 10) ELSE (SELECT avg(p_size) "
     "FROM part WHERE p_size BETWEEN 1 AND 10) END AS bucket1, CASE WHEN (SELECT count(*) FROM "
     "part WHERE p_size BETWEEN 11 AND 20) > 400 THEN (SELECT avg(p_partkey) FROM part WHERE "
     "p_size BETWEEN 11 AND 20) ELSE (SELECT avg(p_size) FROM part WHERE p_size BETWEEN 11 AND "
     "20) END AS bucket2, CASE WHEN (SELECT count(*) FROM part WHERE p_size BETWEEN 21 AND 30) "
     "> 399 THEN (SELECT avg(p_partkey) FROM part WHERE p_size BETWEEN 21 AND 30) ELSE (SELECT "
     "avg(p_size) FROM part WHERE p_size BETWEEN 21 AND 30) END AS bucket3, CASE WHEN (SELECT "
     "count(*) FROM part WHERE p_size BETWEEN 31 AND 40) > 400 THEN (SELECT avg(p_partkey) "
     "FROM part WHERE p_size BETWEEN 31 AND 40) ELSE (SELECT avg(p_size) FROM part WHERE "
     "p_size BETWEEN 31 AND 40) END AS bucket4, CASE WHEN (SELECT count(*) FROM part WHERE "
     "p_size BETWEEN 41 AND 50) > 394 THEN (SELECT avg(p_partkey) FROM part WHERE p_size "
     "BETWEEN 41 AND 50) ELSE (SELECT avg(p_size) FROM part WHERE p_size BETWEEN 41 AND 50) "
     "END AS bucket5 FROM region WHERE r_regionkey = 1 LIMIT 100",
     "Results (1 rows):\n"
     "+------------------+--------------------+---------+--------------------+--------------------+"
     "\n"
     "| bucket1          | bucket2            | bucket3 | bucket4            | bucket5            "
     "|\n"
     "+------------------+--------------------+---------+--------------------+--------------------+"
     "\n"
     "| 997.476076555024 | 15.686075949367089 | 996.965 | 35.482142857142854 | 1001.5645569620253 "
     "|\n"
     "+------------------+--------------------+---------+--------------------+--------------------+"
     "\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief Uncorrelated EXISTS and NOT EXISTS over column-bearing inputs (F6): keyless left-semi and
 * left-anti joins on the constant key, with an empty and a nonempty subquery each, duplicate left
 * keys (customer, 1500 rows), string columns and an empty result under an ungrouped aggregate.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesKeylessExistsJoins)
{
  constexpr std::array<exact_case, 13> cases{{
    // exists_nonempty
    {"SELECT c_nationkey AS k, count(c_custkey) AS c, max(c_custkey) AS m FROM customer WHERE "
     "EXISTS (SELECT 1 FROM region WHERE r_regionkey = 2) AND c_nationkey < 4 GROUP BY "
     "c_nationkey ORDER BY k",
     "Results (4 rows):\n"
     "+---+----+------+\n"
     "| k | c  | m    |\n"
     "+---+----+------+\n"
     "| 0 | 61 | 1475 |\n"
     "| 1 | 59 | 1492 |\n"
     "| 2 | 68 | 1451 |\n"
     "| 3 | 69 | 1499 |\n"
     "+---+----+------+\n"},
    // exists_empty
    {"SELECT max(c_custkey) AS m, sum(c_nationkey) AS s FROM customer WHERE EXISTS (SELECT 1 "
     "FROM region WHERE r_regionkey < 0)",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| m | s |\n"
     "+---+---+\n"
     "|   |   |\n"
     "+---+---+\n"},
    // not_exists_empty
    {"SELECT c_nationkey AS k, count(c_custkey) AS c, max(c_custkey) AS m FROM customer WHERE "
     "NOT EXISTS (SELECT 1 FROM region WHERE r_regionkey < 0) AND c_nationkey < 4 GROUP BY "
     "c_nationkey ORDER BY k",
     "Results (4 rows):\n"
     "+---+----+------+\n"
     "| k | c  | m    |\n"
     "+---+----+------+\n"
     "| 0 | 61 | 1475 |\n"
     "| 1 | 59 | 1492 |\n"
     "| 2 | 68 | 1451 |\n"
     "| 3 | 69 | 1499 |\n"
     "+---+----+------+\n"},
    // not_exists_nonempty
    {"SELECT max(c_custkey) AS m, sum(c_nationkey) AS s FROM customer WHERE NOT EXISTS (SELECT "
     "1 FROM region WHERE r_regionkey = 2)",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| m | s |\n"
     "+---+---+\n"
     "|   |   |\n"
     "+---+---+\n"},
    // exists_strings
    {"SELECT n_name, n_regionkey AS r FROM nation WHERE EXISTS (SELECT r_name FROM region "
     "WHERE r_name = 'ASIA') AND n_regionkey = 2 ORDER BY n_name",
     "Results (5 rows):\n"
     "+-----------+---+\n"
     "| n_name    | r |\n"
     "+-----------+---+\n"
     "| CHINA     | 2 |\n"
     "| INDIA     | 2 |\n"
     "| INDONESIA | 2 |\n"
     "| JAPAN     | 2 |\n"
     "| VIETNAM   | 2 |\n"
     "+-----------+---+\n"},
    // not_exists_rows
    {"SELECT c_custkey AS id, c_nationkey AS k, c_mktsegment AS seg FROM customer WHERE NOT "
     "EXISTS (SELECT 1 FROM nation WHERE n_nationkey > 100) AND c_custkey < 6 ORDER BY id",
     "Results (5 rows):\n"
     "+----+----+------------+\n"
     "| id | k  | seg        |\n"
     "+----+----+------------+\n"
     "| 1  | 15 | BUILDING   |\n"
     "| 2  | 13 | AUTOMOBILE |\n"
     "| 3  | 1  | AUTOMOBILE |\n"
     "| 4  | 4  | MACHINERY  |\n"
     "| 5  | 3  | HOUSEHOLD  |\n"
     "+----+----+------------+\n"},
    // exists_left_smaller: 14994 matching right rows; the left input (nation) is smaller than the
    // right (orders), so the join broadcasts the left side and uses the mark join.
    {"SELECT n_nationkey AS k, n_name FROM nation WHERE EXISTS (SELECT 1 FROM orders WHERE "
     "o_totalprice > 1000) AND n_regionkey = 3 ORDER BY k",
     "Results (5 rows):\n"
     "+----+----------------+\n"
     "| k  | n_name         |\n"
     "+----+----------------+\n"
     "| 6  | FRANCE         |\n"
     "| 7  | GERMANY        |\n"
     "| 19 | ROMANIA        |\n"
     "| 22 | RUSSIA         |\n"
     "| 23 | UNITED KINGDOM |\n"
     "+----+----------------+\n"},
    // not_exists_left_smaller_nonempty (mark join)
    {"SELECT count(n_nationkey) AS c, max(n_name) AS m FROM nation WHERE NOT EXISTS (SELECT 1 "
     "FROM orders WHERE o_totalprice > 1000)",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| c | m |\n"
     "+---+---+\n"
     "| 0 |   |\n"
     "+---+---+\n"},
    // not_exists_left_smaller_empty (mark join, empty right side)
    {"SELECT n_regionkey AS r, count(n_nationkey) AS c, min(n_name) AS m FROM nation WHERE NOT "
     "EXISTS (SELECT 1 FROM orders WHERE o_totalprice < 0) GROUP BY n_regionkey ORDER BY r",
     "Results (5 rows):\n"
     "+---+---+-----------+\n"
     "| r | c | m         |\n"
     "+---+---+-----------+\n"
     "| 0 | 5 | ALGERIA   |\n"
     "| 1 | 5 | ARGENTINA |\n"
     "| 2 | 5 | CHINA     |\n"
     "| 3 | 5 | FRANCE    |\n"
     "| 4 | 5 | EGYPT     |\n"
     "+---+---+-----------+\n"},
    // exists_left_smaller_empty (mark join, empty right side)
    {"SELECT count(n_nationkey) AS c, max(n_name) AS m FROM nation WHERE EXISTS (SELECT 1 FROM "
     "orders WHERE o_totalprice < 0)",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| c | m |\n"
     "+---+---+\n"
     "| 0 |   |\n"
     "+---+---+\n"},
    // exists_several_right_rows: 5 matching right rows, broadcast right
    {"SELECT c_nationkey AS k, count(c_custkey) AS c, sum(c_custkey) AS s FROM customer WHERE "
     "EXISTS (SELECT 1 FROM nation WHERE n_regionkey = 1) AND c_nationkey < 3 GROUP BY "
     "c_nationkey ORDER BY k",
     "Results (3 rows):\n"
     "+---+----+-------+\n"
     "| k | c  | s     |\n"
     "+---+----+-------+\n"
     "| 0 | 61 | 47169 |\n"
     "| 1 | 59 | 39392 |\n"
     "| 2 | 68 | 45234 |\n"
     "+---+----+-------+\n"},
    // not_exists_several_right_rows
    {"SELECT count(c_custkey) AS c, max(c_name) AS m FROM customer WHERE NOT EXISTS (SELECT 1 "
     "FROM nation WHERE n_regionkey = 1)",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| c | m |\n"
     "+---+---+\n"
     "| 0 |   |\n"
     "+---+---+\n"},
    // exists_strings_left_smaller: 337 matching right rows (mark join)
    {"SELECT r_regionkey AS k, r_name FROM region WHERE EXISTS (SELECT c_name FROM customer "
     "WHERE c_mktsegment = 'BUILDING') ORDER BY k",
     "Results (5 rows):\n"
     "+---+-------------+\n"
     "| k | r_name      |\n"
     "+---+-------------+\n"
     "| 0 | AFRICA      |\n"
     "| 1 | AMERICA     |\n"
     "| 2 | ASIA        |\n"
     "| 3 | EUROPE      |\n"
     "| 4 | MIDDLE EAST |\n"
     "+---+-------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief build-095 (SNB bi-15a/b out of device memory): gqe-cli moves a semi or anti join whose
 * condition reads one input of an INNER join onto that input (rust/gqe-cli/src/semi_pushdown.rs).
 *
 * Inside a recursive term over the join of the work table with nation, an EXISTS over one input of
 * a grouped join, a NOT EXISTS on a computed key below a join with a filter over both inputs, and
 * an EXISTS below a cross join. Expected tables: DuckDB 1.5.6 at 1 and 4 threads over the fixture
 * (test/resource/gqex_tpch_sf0.01/b095_semi_pushdown_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSemiJoinsBelowInnerJoins)
{
  constexpr std::array<exact_case, 4> cases{{
    // recursive
    {"WITH RECURSIVE t(k, d) AS (SELECT CAST(0 AS BIGINT), 0 UNION ALL SELECT n.n_nationkey, t.d + "
     "1 FROM t JOIN nation AS n ON n.n_regionkey = t.k WHERE t.d < 2 AND EXISTS (SELECT 1 FROM "
     "supplier AS s WHERE s.s_nationkey = n.n_nationkey AND s.s_suppkey < 40)) SELECT k, d, "
     "count(*) AS c FROM t GROUP BY k, d ORDER BY k, d",
     "Results (11 rows):\n"
     "+----+---+---+\n"
     "| k  | d | c |\n"
     "+----+---+---+\n"
     "| 0  | 0 | 1 |\n"
     "| 0  | 1 | 1 |\n"
     "| 0  | 2 | 1 |\n"
     "| 5  | 1 | 1 |\n"
     "| 5  | 2 | 1 |\n"
     "| 14 | 1 | 1 |\n"
     "| 14 | 2 | 1 |\n"
     "| 15 | 1 | 1 |\n"
     "| 15 | 2 | 1 |\n"
     "| 16 | 1 | 1 |\n"
     "| 16 | 2 | 1 |\n"
     "+----+---+---+\n"},
    // exists_one_side
    {"SELECT c.c_nationkey AS k, count(*) AS c, sum(o.o_orderkey) AS s FROM customer AS c JOIN "
     "orders AS o ON c.c_custkey = o.o_custkey WHERE EXISTS (SELECT 1 FROM nation AS n WHERE "
     "n.n_nationkey = c.c_nationkey AND n.n_regionkey = 1) GROUP BY c.c_nationkey ORDER BY k",
     "Results (5 rows):\n"
     "+----+-----+----------+\n"
     "| k  | c   | s        |\n"
     "+----+-----+----------+\n"
     "| 1  | 527 | 15886353 |\n"
     "| 2  | 700 | 20768412 |\n"
     "| 3  | 775 | 22693016 |\n"
     "| 17 | 464 | 13585603 |\n"
     "| 24 | 456 | 14052576 |\n"
     "+----+-----+----------+\n"},
    // not_exists_both_filter
    {"SELECT count(*) AS c, sum(o.o_orderkey) AS s FROM customer AS c JOIN orders AS o ON "
     "c.c_custkey = o.o_custkey AND c.c_nationkey + 1000 < o.o_custkey WHERE NOT EXISTS (SELECT 1 "
     "FROM supplier AS s WHERE s.s_suppkey = o.o_custkey - 1400)",
     "Results (1 rows):\n"
     "+------+-----------+\n"
     "| c    | s         |\n"
     "+------+-----------+\n"
     "| 3917 | 117671314 |\n"
     "+------+-----------+\n"},
    // cross_semi
    {"SELECT count(*) AS c, sum(r.r_regionkey) AS s FROM region AS r CROSS JOIN nation AS n WHERE "
     "EXISTS (SELECT 1 FROM supplier AS s WHERE s.s_nationkey = n.n_nationkey AND s.s_suppkey < "
     "20)",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| c  | s   |\n"
     "+----+-----+\n"
     "| 75 | 150 |\n"
     "+----+-----+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
}

/**
 * @brief build-094: a project whose expressions reference no column over a count-only input (a
 * scan or join without output columns) fills each value to the row count.
 *
 * The constant key of a keyless join (F6) over an input without columns (`count(*) FROM a, b`, an
 * uncorrelated [NOT] EXISTS under `count(*)`) and the literal output of a semi join without output
 * columns (`SELECT 1 WHERE EXISTS (...)`, SNB bi-15/19/20) are such projects. Before, they failed
 * with "input is not a column-bearing logical relation" (RejectsKeylessJoinsOverCountOnlyInputs
 * pinned the first four). Review follow-up: the B-38 shape (an aggregate-argument subquery hoisted
 * into a keyless LEFT join over a scan without columns), and NULL and VARCHAR literals over an
 * empty and a nonempty count-only semi join. Expected tables: DuckDB 1.5.6 at 1 and 4 threads over
 * the fixture (test/resource/gqex_tpch_sf0.01/b094_count_only_project_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesProjectsOverCountOnlyInputs)
{
  constexpr std::array<exact_case, 12> cases{{
    // cross_empty_side
    {"SELECT count(*) AS c FROM nation, (SELECT r_regionkey FROM region WHERE r_regionkey < 0) e",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // cross_count_star
    {"SELECT count(*) AS c FROM nation, region",
     "Results (1 rows):\n"
     "+-----+\n"
     "| c   |\n"
     "+-----+\n"
     "| 125 |\n"
     "+-----+\n"},
    // exists_uncorrelated
    {"SELECT count(*) AS c FROM nation WHERE EXISTS (SELECT 1 FROM region WHERE r_regionkey = 2)",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 25 |\n"
     "+----+\n"},
    // not_exists_uncorrelated
    {"SELECT count(*) AS c FROM nation WHERE NOT EXISTS (SELECT 1 FROM region WHERE r_regionkey = "
     "2)",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // not_exists_empty
    {"SELECT count(*) AS c FROM nation WHERE NOT EXISTS (SELECT 1 FROM region WHERE r_regionkey < "
     "0)",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 25 |\n"
     "+----+\n"},
    // literals_over_cross
    {"SELECT count(*) AS c, sum(x) AS s, min(t) AS t FROM (SELECT 2 AS x, 'y' AS t FROM nation, "
     "region) AS u",
     "Results (1 rows):\n"
     "+-----+-----+---+\n"
     "| c   | s   | t |\n"
     "+-----+-----+---+\n"
     "| 125 | 250 | y |\n"
     "+-----+-----+---+\n"},
    // literal_over_semi
    {"SELECT 1 AS one WHERE EXISTS (SELECT 1 FROM nation AS a, region AS b WHERE a.n_regionkey = "
     "b.r_regionkey AND b.r_regionkey = 3)",
     "Results (1 rows):\n"
     "+-----+\n"
     "| one |\n"
     "+-----+\n"
     "| 1   |\n"
     "+-----+\n"},
    // literal_over_empty_semi
    {"SELECT count(*) AS c FROM (SELECT 1 AS one WHERE EXISTS (SELECT 1 FROM nation AS a, region "
     "AS b WHERE a.n_regionkey = b.r_regionkey AND b.r_regionkey < 0)) AS u",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // b38_hoisted_subquery
    {"SELECT max((SELECT max(r_regionkey) FROM region)) AS m FROM nation",
     "Results (1 rows):\n"
     "+---+\n"
     "| m |\n"
     "+---+\n"
     "| 4 |\n"
     "+---+\n"},
    // null_varchar_over_empty
    {"SELECT CAST(NULL AS BIGINT) AS v, 'z' AS s FROM nation WHERE EXISTS (SELECT 1 FROM region "
     "WHERE r_regionkey < 0)",

     "Results (0 rows):\n"},
    // null_varchar_over_empty_agg
    {"SELECT count(*) AS c, count(v) AS cv, min(s) AS ms FROM (SELECT CAST(NULL AS BIGINT) AS v, "
     "'z' AS s FROM orders WHERE EXISTS (SELECT 1 FROM region WHERE r_regionkey < 0)) AS u",
     "Results (1 rows):\n"
     "+---+----+----+\n"
     "| c | cv | ms |\n"
     "+---+----+----+\n"
     "| 0 | 0  |    |\n"
     "+---+----+----+\n"},
    // null_varchar_over_rows
    {"SELECT CAST(NULL AS BIGINT) AS v, 'z' AS s FROM region WHERE EXISTS (SELECT 1 FROM nation "
     "WHERE n_nationkey = 3)",
     "Results (5 rows):\n"
     "+---+---+\n"
     "| v | s |\n"
     "+---+---+\n"
     "|   | z |\n"
     "|   | z |\n"
     "|   | z |\n"
     "|   | z |\n"
     "|   | z |\n"
     "+---+---+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
}

/**
 * @brief build-094 review follow-up: the project runs once per count-only chunk.
 *
 * A UNION ALL emits one count-only chunk per input, and a count-only semi join one per probe chunk
 * of `orders`; the cases run at the server's num_partitions and again at 4, which splits the
 * reads. Expected tables: as ExecutesProjectsOverCountOnlyInputs.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesProjectsOverCountOnlyChunks)
{
  constexpr std::array<exact_case, 3> cases{{
    // literal_over_chunked_read
    {"SELECT count(*) AS c, sum(x) AS s FROM (SELECT 2 AS x FROM orders) AS u",
     "Results (1 rows):\n"
     "+-------+-------+\n"
     "| c     | s     |\n"
     "+-------+-------+\n"
     "| 15000 | 30000 |\n"
     "+-------+-------+\n"},
    // literal_over_chunked_semi
    {"SELECT count(*) AS c, sum(x) AS s FROM (SELECT 2 AS x FROM orders WHERE EXISTS (SELECT 1 "
     "FROM nation WHERE n_nationkey = 3)) AS u",
     "Results (1 rows):\n"
     "+-------+-------+\n"
     "| c     | s     |\n"
     "+-------+-------+\n"
     "| 15000 | 30000 |\n"
     "+-------+-------+\n"},
    // literal_over_union
    {"SELECT count(*) AS c, sum(x) AS s FROM (SELECT 2 AS x FROM (SELECT o_orderkey AS k FROM "
     "orders UNION ALL SELECT n_nationkey FROM nation UNION ALL SELECT r_regionkey FROM region) AS "
     "t) AS u",
     "Results (1 rows):\n"
     "+-------+-------+\n"
     "| c     | s     |\n"
     "+-------+-------+\n"
     "| 15030 | 30060 |\n"
     "+-------+-------+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
  scoped_parameter const partitions{"num_partitions", 4};
  ASSERT_EQ(partitions.exit_code, 0) << "SET num_partitions failed. Output:\n" << partitions.output;
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
}

/**
 * F23a: semi and anti joins with a non-numeric key whose left input is smaller build the larger
 * (right) input with the regular semi/anti hash join; before F23a QEP lowering failed with "mark
 * join keys must be numeric" (Prod-DS query_28, query_63, query_68). VARCHAR and composite keys,
 * empty right inputs, NULLs on the right (Codex F8 r6, r7 controls), INTERSECT and EXCEPT (NULL =
 * NULL keys) and the query_68 shape. Expected tables: DuckDB 1.5.6 over the fixture
 * (test/resource/gqex_tpch_sf0.01/f23_semi_anti_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSemiAntiJoinsOnStringKeys)
{
  constexpr std::array<exact_case, 13> cases{{
    // semi_string_key_small_left
    {"SELECT c_mktsegment AS seg, count(*) AS c FROM customer WHERE c_mktsegment IN (SELECT CASE "
     "WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END FROM orders) GROUP BY "
     "c_mktsegment ORDER BY seg",
     "Results (2 rows):\n"
     "+-----------+-----+\n"
     "| seg       | c   |\n"
     "+-----------+-----+\n"
     "| BUILDING  | 337 |\n"
     "| MACHINERY | 288 |\n"
     "+-----------+-----+\n"},
    // anti_string_key_small_left
    {"SELECT c_mktsegment AS seg, count(*) AS c FROM customer WHERE NOT EXISTS (SELECT 1 FROM "
     "(SELECT CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS seg FROM "
     "orders) o WHERE o.seg = c_mktsegment) GROUP BY c_mktsegment ORDER BY seg",
     "Results (3 rows):\n"
     "+------------+-----+\n"
     "| seg        | c   |\n"
     "+------------+-----+\n"
     "| AUTOMOBILE | 302 |\n"
     "| FURNITURE  | 279 |\n"
     "| HOUSEHOLD  | 294 |\n"
     "+------------+-----+\n"},
    // semi_mixed_keys_small_left
    {"SELECT count(*) AS c, sum(c_custkey) AS s FROM customer WHERE EXISTS (SELECT 1 FROM (SELECT "
     "o_custkey, CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS seg FROM "
     "orders) o WHERE o.o_custkey = c_custkey AND o.seg = c_mktsegment)",
     "Results (1 rows):\n"
     "+-----+--------+\n"
     "| c   | s      |\n"
     "+-----+--------+\n"
     "| 423 | 325881 |\n"
     "+-----+--------+\n"},
    // anti_mixed_keys_small_left
    {"SELECT count(*) AS c, sum(c_custkey) AS s FROM customer WHERE NOT EXISTS (SELECT 1 FROM "
     "(SELECT o_custkey, CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS seg "
     "FROM orders) o WHERE o.o_custkey = c_custkey AND o.seg = c_mktsegment)",
     "Results (1 rows):\n"
     "+------+--------+\n"
     "| c    | s      |\n"
     "+------+--------+\n"
     "| 1077 | 799869 |\n"
     "+------+--------+\n"},
    // semi_string_key_empty_right
    {"SELECT count(*) AS c FROM customer WHERE c_mktsegment IN (SELECT o_orderstatus FROM orders "
     "WHERE o_orderkey < 0)",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // anti_string_key_empty_right
    {"SELECT count(*) AS c FROM customer WHERE NOT EXISTS (SELECT 1 FROM orders WHERE o_orderkey < "
     "0 AND o_orderstatus = c_mktsegment)",
     "Results (1 rows):\n"
     "+------+\n"
     "| c    |\n"
     "+------+\n"
     "| 1500 |\n"
     "+------+\n"},
    // semi_string_key_region_nation
    {"SELECT r_name FROM (SELECT r_name, substr(r_name, 1, 1) AS f FROM region) r WHERE f IN "
     "(SELECT substr(n_name, 1, 1) FROM nation WHERE n_nationkey < 10) ORDER BY r_name",
     "Results (4 rows):\n"
     "+---------+\n"
     "| r_name  |\n"
     "+---------+\n"
     "| AFRICA  |\n"
     "| AMERICA |\n"
     "| ASIA    |\n"
     "| EUROPE  |\n"
     "+---------+\n"},
    // anti_string_key_region_nation
    {"SELECT r_name FROM (SELECT r_name, substr(r_name, 1, 1) AS f FROM region) r WHERE NOT EXISTS "
     "(SELECT 1 FROM (SELECT substr(n_name, 1, 1) AS f FROM nation WHERE n_nationkey < 10) n WHERE "
     "n.f = r.f) ORDER BY r_name",
     "Results (1 rows):\n"
     "+-------------+\n"
     "| r_name      |\n"
     "+-------------+\n"
     "| MIDDLE EAST |\n"
     "+-------------+\n"},
    // anti_string_not_exists_null
    {"SELECT r_regionkey AS k FROM region WHERE NOT EXISTS (SELECT 1 FROM (SELECT CASE WHEN "
     "n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey < 1) n WHERE "
     "n.m = r_name) ORDER BY k",
     "Results (5 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "| 0 |\n"
     "| 1 |\n"
     "| 2 |\n"
     "| 3 |\n"
     "| 4 |\n"
     "+---+\n"},
    // anti_not_exists_correlated_varchar
    {"SELECT r.k FROM (SELECT r_regionkey AS k, substr(r_name, 1, 1) AS f FROM region) r WHERE NOT "
     "EXISTS (SELECT 1 FROM (SELECT CASE WHEN n_nationkey = 0 THEN NULL ELSE n_nationkey END AS m, "
     "substr(n_name, 1, 1) AS f FROM nation) n WHERE n.m = r.k AND n.f = r.f) ORDER BY k",
     "Results (4 rows):\n"
     "+---+\n"
     "| k |\n"
     "+---+\n"
     "| 0 |\n"
     "| 2 |\n"
     "| 3 |\n"
     "| 4 |\n"
     "+---+\n"},
    // intersect_string_nulls
    {"SELECT CASE WHEN r_regionkey = 0 THEN NULL ELSE substr(r_name, 1, 1) END AS f FROM region "
     "INTERSECT SELECT CASE WHEN n_nationkey < 3 THEN NULL ELSE substr(n_name, 1, 1) END FROM "
     "nation ORDER BY f",
     "Results (3 rows):\n"
     "+---+\n"
     "| f |\n"
     "+---+\n"
     "| E |\n"
     "| M |\n"
     "|   |\n"
     "+---+\n"},
    // except_string_nulls
    {"SELECT CASE WHEN r_regionkey = 0 THEN NULL ELSE substr(r_name, 1, 1) END AS f FROM region "
     "EXCEPT SELECT CASE WHEN n_nationkey < 3 THEN NULL ELSE substr(n_name, 1, 1) END FROM nation "
     "WHERE n_nationkey < 20 ORDER BY f",
     "Results (1 rows):\n"
     "+---+\n"
     "| f |\n"
     "+---+\n"
     "| A |\n"
     "+---+\n"},
    // semi_string_in_union_all
    {"SELECT count(*) AS c, sum(k) AS s FROM (SELECT c_custkey AS k FROM customer WHERE "
     "c_mktsegment IN (SELECT CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'HOUSEHOLD' END "
     "FROM orders) AND c_name IN (SELECT c_name FROM customer WHERE c_nationkey < 5) UNION ALL "
     "SELECT c_custkey AS k FROM customer WHERE c_mktsegment IN (SELECT CASE WHEN o_orderstatus = "
     "'P' THEN 'AUTOMOBILE' ELSE 'MACHINERY' END FROM orders))",
     "Results (1 rows):\n"
     "+-----+--------+\n"
     "| c   | s      |\n"
     "+-----+--------+\n"
     "| 723 | 550294 |\n"
     "+-----+--------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F23a: DataFusion emits NOT IN, `(x IN (SELECT ...)) = FALSE` and `<> TRUE`, IN lists whose CASE
 * or COALESCE becomes a subquery, IN subqueries inside expressions, and correlated subqueries over
 * an ungrouped aggregate or a LIMIT as plain semi/anti joins, which ignore NULLs and lose the empty
 * input's aggregate row (Codex F8 r6-r8). gqe-cli refuses such a query when a semi, anti or mark
 * join of its plan has a non-numeric key (KNOWN-GQE-LIMITS B-27); anti_not_in_is_not_null (Codex
 * F8 r7 #3) is safe and refused since F23a (fail closed).
 */
TEST_F(QepFlightSqlTpchTest, RefusesUnsoundSubqueriesOnStringKeys)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<std::string_view, 20> queries{{
    // anti_not_in_null (DuckDB 1.5.6: no row)
    "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (SELECT CASE WHEN n_nationkey = 0 "
    "THEN NULL ELSE n_name END FROM nation) ORDER BY k",
    // anti_in_eq_false (DuckDB 1.5.6: no row)
    "SELECT r_regionkey AS k FROM region WHERE (r_name IN (SELECT CASE WHEN n_nationkey = 0 THEN "
    "NULL ELSE n_name END FROM nation)) = FALSE ORDER BY k",
    // anti_in_ne_true (DuckDB 1.5.6: no row)
    "SELECT r_regionkey AS k FROM region WHERE (r_name IN (SELECT CASE WHEN n_nationkey = 0 THEN "
    "NULL ELSE n_name END FROM nation)) <> TRUE ORDER BY k",
    // anti_not_in_correlated_varchar (DuckDB 1.5.6: 3, 4)
    "SELECT r.k FROM (SELECT r_regionkey AS k, substr(r_name, 1, 1) AS f FROM region) r WHERE r.k "
    "NOT IN (SELECT n.m FROM (SELECT CASE WHEN n_nationkey = 0 THEN NULL ELSE n_nationkey END AS "
    "m, substr(n_name, 1, 1) AS f FROM nation) n WHERE n.f = r.f) ORDER BY k",
    // anti_not_in_is_not_null (DuckDB 1.5.6: 25 rows, 0 to 24)
    "SELECT n_nationkey AS k FROM nation WHERE n_name IS NOT NULL AND n_name NOT IN (SELECT r_name "
    "FROM region WHERE r_name IS NOT NULL) ORDER BY k",
    // anti_not_in_list_case_subquery (DuckDB 1.5.6: no row)
    "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (CASE WHEN true THEN (SELECT CASE "
    "WHEN n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey = 0) ELSE "
    "r_name END) ORDER BY k",
    // semi_in_ungrouped_count (DuckDB 1.5.6: 0)
    "SELECT r_regionkey AS k FROM region WHERE r_regionkey IN (SELECT count(*) FROM nation WHERE "
    "n_name = r_name) ORDER BY k",
    // semi_zero_in_ungrouped_count (DuckDB 1.5.6: 0, 1, 2, 3, 4)
    "SELECT r_regionkey AS k FROM region WHERE 0 IN (SELECT count(*) FROM nation WHERE n_name = "
    "r_name) ORDER BY k",
    // semi_exists_ungrouped_count (DuckDB 1.5.6: 0, 1, 2, 3, 4)
    "SELECT r_regionkey AS k FROM region WHERE EXISTS (SELECT count(*) FROM nation WHERE n_name = "
    "r_name) ORDER BY k",
    // anti_not_exists_ungrouped_count (DuckDB 1.5.6: no row)
    "SELECT r_regionkey AS k FROM region WHERE NOT EXISTS (SELECT count(*) FROM nation WHERE "
    "n_name = r_name) ORDER BY k",
    // exists_grouping_sets_empty (DuckDB 1.5.6: 1500)
    "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE "
    "o_orderstatus = c_mktsegment GROUP BY GROUPING SETS (()))",
    // not_exists_grouping_sets_with_empty (DuckDB 1.5.6: 0)
    "SELECT count(*) AS c FROM customer WHERE NOT EXISTS (SELECT count(*) FROM orders WHERE "
    "o_orderstatus = c_mktsegment GROUP BY GROUPING SETS ((o_custkey), ()))",
    // exists_rollup (DuckDB 1.5.6: 1500)
    "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE "
    "o_orderstatus = c_mktsegment GROUP BY ROLLUP (o_custkey))",
    // exists_cube (DuckDB 1.5.6: 1500)
    "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE "
    "o_orderstatus = c_mktsegment GROUP BY CUBE (o_custkey))",
    // intersect_all_string (DuckDB 1.5.6: A)
    "SELECT substr(r_name, 1, 1) AS f FROM region INTERSECT ALL SELECT substr(n_name, 1, 1) FROM "
    "nation WHERE n_nationkey < 1 ORDER BY f",
    // except_all_string (DuckDB 1.5.6: 21 rows, B to V)
    "SELECT substr(n_name, 1, 1) AS f FROM nation EXCEPT ALL SELECT substr(r_name, 1, 1) FROM "
    "region ORDER BY f",
    // in_subquery_in_case (DuckDB 1.5.6: 0, 1, 2, 3, 4)
    "SELECT r_regionkey AS k FROM region WHERE CASE WHEN r_name IN (SELECT n_name FROM nation) "
    "THEN false ELSE true END ORDER BY k",
    // having_not_in_subquery (DuckDB 1.5.6: 25 rows, ALGERIA to VIETNAM)
    "SELECT n_name AS k, count(*) AS c FROM nation GROUP BY n_name HAVING NOT (n_name IN (SELECT "
    "r_name FROM region)) ORDER BY k",
    // in_subquery_in_or (DuckDB 1.5.6: 1, 2, 3, 4)
    "SELECT r_regionkey AS k FROM region WHERE r_regionkey > 0 OR r_name IN (SELECT n_name FROM "
    "nation) ORDER BY k",
    // semi_constant_key: the right key is a literal over a read without columns, which GQE's
    // projection cannot consume (build-075: project.cpp "input is not a column-bearing logical
    // relation"; DuckDB 1.5.5: 302, 229056)
    "SELECT count(*) AS c, sum(c_custkey) AS s FROM customer WHERE c_mktsegment IN (SELECT "
    "'AUTOMOBILE' FROM orders)",
  }};
  for (auto const sql : queries) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    // F25a r2 refuses a mark of an IN subquery (in_subquery_in_case, in_subquery_in_or) before
    // F23a's check sees its join; semi_constant_key has the F23a prefix as well.
    EXPECT_TRUE(output.find("GQE does not support a semi or anti join on a non-numeric key") !=
                  std::string::npos ||
                output.find("only for EXISTS and NOT EXISTS") != std::string::npos)
      << sql << "\nOutput:\n"
      << output;
  }
}

/**
 * F23a takes the regular semi/anti join only for a pure equality condition. With a residual the
 * join keeps the base mark join, which fails loudly in QEP lowering (Codex F8 r5: the mixed
 * semi/anti join's AST computes BOOLEAN and REAL casts in a wider type).
 */
TEST_F(QepFlightSqlTpchTest, RejectsStringSemiAntiResidualsWithCasts)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<std::string_view, 2> queries{{
    // semi_string_key_boolean_cast (DuckDB 1.5.6: 2)
    "SELECT r.r_regionkey AS k FROM (SELECT r_regionkey, substr(r_name, 1, 1) AS f FROM region) r "
    "WHERE EXISTS (SELECT 1 FROM (SELECT n_nationkey, substr(n_name, 1, 1) AS f FROM nation) n "
    "WHERE n.f = r.f AND CAST(n.n_nationkey - 8 AS BOOLEAN) <> CAST(r.r_regionkey - 2 AS BOOLEAN)) "
    "ORDER BY k",
    // anti_string_key_real_cast (DuckDB 1.5.6: 1, 2, 3)
    "SELECT r.r_regionkey AS k FROM (SELECT r_regionkey, substr(r_name, 1, 1) AS f FROM region) r "
    "WHERE NOT EXISTS (SELECT 1 FROM (SELECT n_nationkey, substr(n_name, 1, 1) AS f FROM nation) n "
    "WHERE n.f = r.f AND CAST(n.n_nationkey AS REAL) / 3 > CAST(r.r_regionkey AS REAL)) ORDER BY k",
  }};
  for (auto const sql : queries) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("mark join keys must be numeric"), std::string::npos)
      << sql << "\nOutput:\n"
      << output;
  }
}

/**
 * @brief F25a: an EXISTS or NOT EXISTS subquery inside an expression of a filter (Prod-DS
 * query_26, query_47), which DataFusion plans as a LeftMark join (Substrait join type 11).
 * gqe-cli lowers it to a left join with the distinct right keys and a constant marker; the mark is
 * `marker IS NOT NULL` and never NULL. The cases cover NULL keys on both sides, duplicate keys on
 * both sides, an empty right input and one with only NULL keys, NOT and CASE above the mark
 * (three-valued logic), a VARCHAR key, two keys and query_26's shape. Expected rows from DuckDB
 * 1.5.5 over gqex_tpch_sf0.01.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesMarkJoins)
{
  constexpr std::array<exact_case, 10> cases{{
    // f25_exists_or: NULL keys on both sides (BUILDING customers, 5-LOW orders), duplicate
    // right keys
    {"SELECT count(*) AS n, count(c.k) AS nk, sum(c.c_nationkey) AS s FROM (SELECT CASE WHEN "
     "c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey FROM customer) "
     "AS c WHERE c.c_nationkey < 3 OR EXISTS (SELECT 1 FROM (SELECT CASE WHEN o_orderpriority = "
     "'5-LOW' THEN NULL ELSE o_custkey END AS ck FROM orders) AS o WHERE o.ck = c.k)",
     "Results (1 rows):\n"
     "+-----+-----+------+\n"
     "| n   | nk  | s    |\n"
     "+-----+-----+------+\n"
     "| 846 | 797 | 8780 |\n"
     "+-----+-----+------+\n"},
    // f25_not_exists_or: the negated mark: a NULL key has no match, so NOT EXISTS holds
    {"SELECT count(*) AS n, count(c.k) AS nk, sum(c.c_nationkey) AS s FROM (SELECT CASE WHEN "
     "c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey FROM customer) "
     "AS c WHERE c.c_nationkey < 3 OR NOT EXISTS (SELECT 1 FROM (SELECT CASE WHEN "
     "o_orderpriority = '5-LOW' THEN NULL ELSE o_custkey END AS ck FROM orders) AS o WHERE o.ck "
     "= c.k)",
     "Results (1 rows):\n"
     "+-----+-----+------+\n"
     "| n   | nk  | s    |\n"
     "+-----+-----+------+\n"
     "| 842 | 505 | 9199 |\n"
     "+-----+-----+------+\n"},
    // f25_not_of_or: NOT ((NULL OR false) AND true) is NULL and filters the row
    {"SELECT count(*) AS n, count(c.k) AS nk, sum(c.c_nationkey) AS s FROM (SELECT CASE WHEN "
     "c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey FROM customer) "
     "AS c WHERE NOT ((c.k > 1400 OR EXISTS (SELECT 1 FROM (SELECT CASE WHEN o_orderpriority = "
     "'5-LOW' THEN NULL ELSE o_custkey END AS ck FROM orders) AS o WHERE o.ck = c.k)) AND "
     "c.c_nationkey < 20)",
     "Results (1 rows):\n"
     "+-----+-----+------+\n"
     "| n   | nk  | s    |\n"
     "+-----+-----+------+\n"
     "| 596 | 526 | 9400 |\n"
     "+-----+-----+------+\n"},
    // f25_case_mark: the mark as a CASE condition inside the filter
    {"SELECT count(*) AS n, count(c.k) AS nk, sum(c.c_nationkey) AS s FROM (SELECT CASE WHEN "
     "c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey FROM customer) "
     "AS c WHERE CASE WHEN EXISTS (SELECT 1 FROM (SELECT CASE WHEN o_orderpriority = '5-LOW' "
     "THEN NULL ELSE o_custkey END AS ck FROM orders) AS o WHERE o.ck = c.k) THEN c.c_nationkey "
     "< 10 ELSE c.c_nationkey >= 20 END",
     "Results (1 rows):\n"
     "+-----+-----+------+\n"
     "| n   | nk  | s    |\n"
     "+-----+-----+------+\n"
     "| 464 | 394 | 4648 |\n"
     "+-----+-----+------+\n"},
    // f25_varchar_key: a VARCHAR key with NULLs on the right
    {"SELECT count(*) AS n, sum(n.n_nationkey) AS s FROM nation AS n WHERE n.n_regionkey = 1 OR "
     "EXISTS (SELECT 1 FROM (SELECT CASE WHEN n_nationkey < 6 THEN NULL ELSE n_name END AS nm "
     "FROM nation WHERE n_regionkey <> 2) AS x WHERE x.nm = n.n_name)",
     "Results (1 rows):\n"
     "+----+-----+\n"
     "| n  | s   |\n"
     "+----+-----+\n"
     "| 17 | 223 |\n"
     "+----+-----+\n"},
    // f25_two_keys: two keys, the second NULL for the nations 16 to 24, many orders per key
    {"SELECT count(*) AS n, count(c.p) AS np, sum(c.c_custkey) AS s FROM (SELECT c_custkey, "
     "c_nationkey, CASE WHEN c_nationkey < 8 THEN '1-URGENT' WHEN c_nationkey < 16 THEN "
     "'2-HIGH' ELSE NULL END AS p FROM customer) AS c WHERE c.c_nationkey = 8 OR EXISTS (SELECT "
     "1 FROM orders AS o WHERE o.o_custkey = c.c_custkey AND o.o_orderpriority = c.p)",
     "Results (1 rows):\n"
     "+-----+-----+--------+\n"
     "| n   | np  | s      |\n"
     "+-----+-----+--------+\n"
     "| 636 | 636 | 467628 |\n"
     "+-----+-----+--------+\n"},
    // f25_q26_shape: Prod-DS query_26's shape: a semi join and two marks under OR
    {"SELECT count(*) AS n, sum(c.c_custkey) AS s FROM customer AS c WHERE EXISTS (SELECT 1 "
     "FROM orders WHERE o_custkey = c.c_custkey AND o_orderstatus = 'F') AND (EXISTS (SELECT 1 "
     "FROM orders WHERE o_custkey = c.c_custkey AND o_orderpriority = '1-URGENT') OR EXISTS "
     "(SELECT 1 FROM orders WHERE o_custkey = c.c_custkey AND o_orderpriority = '2-HIGH'))",
     "Results (1 rows):\n"
     "+-----+--------+\n"
     "| n   | s      |\n"
     "+-----+--------+\n"
     "| 990 | 742321 |\n"
     "+-----+--------+\n"},
    // f25_empty_right: an empty right input: no row is marked
    {"SELECT count(*) AS n, sum(c.c_custkey) AS s FROM customer AS c WHERE c.c_nationkey < 3 OR "
     "EXISTS (SELECT 1 FROM orders WHERE o_custkey = c.c_custkey AND o_orderpriority = 'NONE')",
     "Results (1 rows):\n"
     "+-----+--------+\n"
     "| n   | s      |\n"
     "+-----+--------+\n"
     "| 188 | 131795 |\n"
     "+-----+--------+\n"},
    // f25_all_null_right: only NULL right keys: no row is marked, NOT EXISTS holds everywhere
    {"SELECT count(*) AS n, sum(c.c_custkey) AS s FROM customer AS c WHERE c.c_nationkey < 3 OR "
     "NOT EXISTS (SELECT 1 FROM (SELECT CASE WHEN o_orderkey > 0 THEN NULL ELSE o_custkey END "
     "AS ck FROM orders) AS o WHERE o.ck = c.c_custkey)",
     "Results (1 rows):\n"
     "+------+---------+\n"
     "| n    | s       |\n"
     "+------+---------+\n"
     "| 1500 | 1125750 |\n"
     "+------+---------+\n"},
    // f25_duplicate_left: duplicate left keys (many orders per customer), a smaller right input
    {"SELECT count(*) AS n, sum(o.o_orderkey) AS s FROM orders AS o WHERE o.o_totalprice < 5000 "
     "OR EXISTS (SELECT 1 FROM customer WHERE c_custkey = o.o_custkey AND c_mktsegment = "
     "'BUILDING')",
     "Results (1 rows):\n"
     "+------+-----------+\n"
     "| n    | s         |\n"
     "+------+-----------+\n"
     "| 3795 | 114239452 |\n"
     "+------+-----------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F25a: marks that DataFusion computes differently from DuckDB, or that the lowering cannot
 * express, are refused while planning: a mark of an IN subquery or of an IN list with a subquery
 * (DataFusion's mark is false where SQL's IN is NULL), a mark join with a further condition or a
 * computed key, and a mark in a query with a correlated subquery over an ungrouped aggregate or
 * with a LIMIT (decorrelation loses the aggregate's row over an empty input, or the limit).
 */
TEST_F(QepFlightSqlTpchTest, RejectsMarkJoinsOutsideExistsSemantics)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 7> cases{{
    // f25_not_in: an IN subquery (DuckDB: NULL where DataFusion's mark is false)
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR c.c_custkey NOT IN "
     "(SELECT o_custkey FROM orders WHERE o_orderpriority = '1-URGENT')",
     "only for EXISTS and NOT EXISTS"},
    // f25_in
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR c.c_custkey IN (SELECT "
     "o_custkey FROM orders WHERE o_orderpriority = '1-URGENT')",
     "only for EXISTS and NOT EXISTS"},
    // f25_in_list: an IN list with a subquery, which the simplifier turns into an IN subquery
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR c.c_name NOT IN (CASE "
     "WHEN 1 < 2 THEN (SELECT n_name FROM nation WHERE n_nationkey = 7) ELSE 'X' END)",
     "only for EXISTS and NOT EXISTS"},
    // f25_residual
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR EXISTS (SELECT 1 FROM "
     "orders WHERE o_custkey = c.c_custkey AND o_totalprice > c.c_acctbal)",
     "only on equality keys"},
    // f25_computed_key: a left key that is not a column
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR EXISTS (SELECT 1 FROM "
     "orders WHERE o_custkey = c.c_custkey + 1)",
     "only on plain column keys"},
    // f25_correlated_count: DuckDB keeps every customer (count(*) has a row), decorrelation not
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR EXISTS (SELECT count(*) "
     "FROM orders WHERE o_custkey = c.c_custkey)",
     "a correlated subquery over an ungrouped aggregate"},
    // f25_correlated_offset: decorrelation loses LIMIT and OFFSET
    {"SELECT count(*) AS n FROM customer AS c WHERE c.c_nationkey < 3 OR EXISTS (SELECT 1 FROM "
     "orders WHERE o_custkey = c.c_custkey LIMIT 1 OFFSET 50)",
     "a correlated subquery with a LIMIT"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}

/**
 * F43d (MLFE uc03): `lower` of ASCII text, the ISO WEEK of a DATE (DuckDB's EXTRACT(WEEK), BIGINT:
 * the day of the year of the week's Thursday, divided into weeks) around three ISO year boundaries,
 * and uc03's shape: normalized text keys, the week-based year `CASE WHEN week > 51 AND month = 1
 * THEN year - 1 ELSE year END` and the week as grouping keys, and a ROW_NUMBER over them. The
 * expected tables come from f43d_lower_iso_week_duckdb.py (DuckDB 1.5.6, equal at 1, 4 and 16
 * threads); the DOUBLE totals are cast DECIMAL sums.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesLowerAndIsoWeek)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 3> cases{{
    // iso_week_boundaries
    {"SELECT DISTINCT o_orderdate, EXTRACT(WEEK FROM o_orderdate) AS w, EXTRACT(YEAR FROM "
     "o_orderdate) AS y FROM orders WHERE o_orderdate BETWEEN DATE '1992-12-25' AND DATE "
     "'1993-01-05' OR o_orderdate BETWEEN DATE '1996-12-27' AND DATE '1997-01-06' OR o_orderdate "
     "BETWEEN DATE '1997-12-26' AND DATE '1998-01-05' ORDER BY o_orderdate",
     "Results (34 rows):\n"
     "+-------------+----+------+\n"
     "| o_orderdate | w  | y    |\n"
     "+-------------+----+------+\n"
     "| 1992-12-25  | 52 | 1992 |\n"
     "| 1992-12-26  | 52 | 1992 |\n"
     "| 1992-12-27  | 52 | 1992 |\n"
     "| 1992-12-28  | 53 | 1992 |\n"
     "| 1992-12-29  | 53 | 1992 |\n"
     "| 1992-12-30  | 53 | 1992 |\n"
     "| 1992-12-31  | 53 | 1992 |\n"
     "| 1993-01-01  | 53 | 1993 |\n"
     "| 1993-01-02  | 53 | 1993 |\n"
     "| 1993-01-03  | 53 | 1993 |\n"
     "| 1993-01-04  | 1  | 1993 |\n"
     "| 1993-01-05  | 1  | 1993 |\n"
     "| 1996-12-27  | 52 | 1996 |\n"
     "| 1996-12-28  | 52 | 1996 |\n"
     "| 1996-12-29  | 52 | 1996 |\n"
     "| 1996-12-30  | 1  | 1996 |\n"
     "| 1996-12-31  | 1  | 1996 |\n"
     "| 1997-01-01  | 1  | 1997 |\n"
     "| 1997-01-02  | 1  | 1997 |\n"
     "| 1997-01-03  | 1  | 1997 |\n"
     "| 1997-01-04  | 1  | 1997 |\n"
     "| 1997-01-05  | 1  | 1997 |\n"
     "| 1997-01-06  | 2  | 1997 |\n"
     "| 1997-12-26  | 52 | 1997 |\n"
     "| 1997-12-27  | 52 | 1997 |\n"
     "| 1997-12-28  | 52 | 1997 |\n"
     "| 1997-12-29  | 1  | 1997 |\n"
     "| 1997-12-30  | 1  | 1997 |\n"
     "| 1997-12-31  | 1  | 1997 |\n"
     "| 1998-01-01  | 1  | 1998 |\n"
     "| 1998-01-02  | 1  | 1998 |\n"
     "| 1998-01-03  | 1  | 1998 |\n"
     "| 1998-01-04  | 1  | 1998 |\n"
     "| 1998-01-05  | 2  | 1998 |\n"
     "+-------------+----+------+\n"},
    // lower_ascii
    {"SELECT n_name, lower(n_name) AS l, lower(n_comment) = n_comment AS same FROM nation WHERE "
     "n_nationkey < 6 ORDER BY n_name",
     "Results (6 rows):\n"
     "+-----------+-----------+------+\n"
     "| n_name    | l         | same |\n"
     "+-----------+-----------+------+\n"
     "| ALGERIA   | algeria   | true |\n"
     "| ARGENTINA | argentina | true |\n"
     "| BRAZIL    | brazil    | true |\n"
     "| CANADA    | canada    | true |\n"
     "| EGYPT     | egypt     | true |\n"
     "| ETHIOPIA  | ethiopia  | true |\n"
     "+-----------+-----------+------+\n"},
    // uc03_shape
    {"WITH c AS (SELECT o_orderstatus AS store, regexp_replace(lower(o_orderpriority), "
     "'[^a-z0-9_]+', '_', 'g') AS prio, o_orderdate AS d, o_totalprice AS price FROM orders WHERE "
     "o_orderdate BETWEEN DATE '1992-12-21' AND DATE '1993-01-10'), g AS (SELECT store, prio, CASE "
     "WHEN EXTRACT(WEEK FROM d) > 51 AND EXTRACT(MONTH FROM d) = 1 THEN EXTRACT(YEAR FROM d) - 1 "
     "ELSE EXTRACT(YEAR FROM d) END AS year, EXTRACT(WEEK FROM d) AS week, SUM(price) AS total "
     "FROM c GROUP BY store, prio, year, week) SELECT ROW_NUMBER() OVER (PARTITION BY store, prio "
     "ORDER BY year, week) AS week_index, store, prio, year, week, CAST(total AS DOUBLE PRECISION) "
     "AS total FROM g ORDER BY store, prio, week_index",
     "Results (15 rows):\n"
     "+------------+-------+-----------------+------+------+------------+\n"
     "| week_index | store | prio            | year | week | total      |\n"
     "+------------+-------+-----------------+------+------+------------+\n"
     "| 1          | F     | 1_urgent        | 1992 | 52   | 1159482.27 |\n"
     "| 2          | F     | 1_urgent        | 1992 | 53   | 1133689.63 |\n"
     "| 3          | F     | 1_urgent        | 1993 | 1    | 488342.85  |\n"
     "| 1          | F     | 2_high          | 1992 | 52   | 1658508.95 |\n"
     "| 2          | F     | 2_high          | 1992 | 53   | 1108308.32 |\n"
     "| 3          | F     | 2_high          | 1993 | 1    | 1839377.68 |\n"
     "| 1          | F     | 3_medium        | 1992 | 52   | 1086046.54 |\n"
     "| 2          | F     | 3_medium        | 1992 | 53   | 1915741.93 |\n"
     "| 3          | F     | 3_medium        | 1993 | 1    | 1103240.84 |\n"
     "| 1          | F     | 4_not_specified | 1992 | 52   | 1404923.48 |\n"
     "| 2          | F     | 4_not_specified | 1992 | 53   | 1494043.6  |\n"
     "| 3          | F     | 4_not_specified | 1993 | 1    | 861608.96  |\n"
     "| 1          | F     | 5_low           | 1992 | 52   | 645539.64  |\n"
     "| 2          | F     | 5_low           | 1992 | 53   | 1240892.65 |\n"
     "| 3          | F     | 5_low           | 1993 | 1    | 1503542.51 |\n"
     "+------------+-------+-----------------+------+------+------------+\n"},
  }};
  expect_close_results(cases);
}

/**
 * F43d: GQE computes `lower` only over ASCII text (cuDF's and DuckDB's case mappings of other
 * characters are not shown to agree) and fails on any other byte instead of answering; DuckDB
 * answers 25 rows. The ISO WEEK is GQE's for a DATE only; the week of a TIMESTAMP is refused.
 */
TEST_F(QepFlightSqlTpchTest, RejectsLowerOfNonAsciiAndWeekOfTimestamps)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::array<rejected_case, 2> cases{{
    {"SELECT n_name, lower(n_name || '\xc3\x89') AS l FROM nation ORDER BY n_name",
     "lower() of non-ASCII text"},
    {"SELECT EXTRACT(WEEK FROM CAST(o_orderdate AS TIMESTAMP)) AS w FROM orders LIMIT 1",
     "WEEK"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), std::string(sql));
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F43c (port of F10 B-19): simple CASE (`CASE x WHEN a THEN ...`, Prod-DS query_5) compares the operand with
 * each WHEN value by SQL equality: a NULL operand and a NULL WHEN value match nothing, the operand
 * and the WHEN values have DataFusion's coerced types. The expected tables come from the DuckDB
 * oracle over the same SQL.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSimpleCase)
{
  constexpr std::array<exact_case, 6> cases{{
    // case_operand_strings: INT64 operand, STRING results, ELSE
    {"SELECT n_name, CASE n_regionkey WHEN 0 THEN 'africa' WHEN 1 THEN 'america' WHEN 2 THEN "
     "'asia' ELSE 'other' END AS region FROM nation WHERE n_nationkey < 10 ORDER BY n_name",
     "Results (10 rows):\n"
     "+-----------+---------+\n"
     "| n_name    | region  |\n"
     "+-----------+---------+\n"
     "| ALGERIA   | africa  |\n"
     "| ARGENTINA | america |\n"
     "| BRAZIL    | america |\n"
     "| CANADA    | america |\n"
     "| EGYPT     | other   |\n"
     "| ETHIOPIA  | africa  |\n"
     "| FRANCE    | other   |\n"
     "| GERMANY   | other   |\n"
     "| INDIA     | asia    |\n"
     "| INDONESIA | asia    |\n"
     "+-----------+---------+\n"},
    // case_operand_null_operand: a NULL operand matches no WHEN (and no ELSE: NULL)
    {"WITH t AS (SELECT n_name, CASE WHEN n_nationkey > 18 THEN NULL ELSE n_regionkey END AS "
     "rk FROM nation) SELECT n_name, rk, CASE rk WHEN 0 THEN 'zero' WHEN 4 THEN 'four' END AS "
     "v FROM t WHERE n_name > 'P' ORDER BY n_name",
     "Results (7 rows):\n"
     "+----------------+----+---+\n"
     "| n_name         | rk | v |\n"
     "+----------------+----+---+\n"
     "| PERU           | 1  |   |\n"
     "| ROMANIA        |    |   |\n"
     "| RUSSIA         |    |   |\n"
     "| SAUDI ARABIA   |    |   |\n"
     "| UNITED KINGDOM |    |   |\n"
     "| UNITED STATES  |    |   |\n"
     "| VIETNAM        |    |   |\n"
     "+----------------+----+---+\n"},
    // case_operand_null_operand_else (F43c r1): a NULL operand matches no WHEN; the ELSE applies
    {"WITH t AS (SELECT n_name, CASE WHEN n_nationkey > 18 THEN NULL ELSE n_regionkey END AS rk "
     "FROM nation) SELECT n_name, rk, CASE rk WHEN 0 THEN 'zero' WHEN 4 THEN 'four' ELSE 'other' "
     "END AS v FROM t WHERE n_name > 'J' ORDER BY n_name",
     "Results (12 rows):\n"
     "+----------------+----+-------+\n"
     "| n_name         | rk | v     |\n"
     "+----------------+----+-------+\n"
     "| JAPAN          | 2  | other |\n"
     "| JORDAN         | 4  | four  |\n"
     "| KENYA          | 0  | zero  |\n"
     "| MOROCCO        | 0  | zero  |\n"
     "| MOZAMBIQUE     | 0  | zero  |\n"
     "| PERU           | 1  | other |\n"
     "| ROMANIA        |    | other |\n"
     "| RUSSIA         |    | other |\n"
     "| SAUDI ARABIA   |    | other |\n"
     "| UNITED KINGDOM |    | other |\n"
     "| UNITED STATES  |    | other |\n"
     "| VIETNAM        |    | other |\n"
     "+----------------+----+-------+\n"},
    // case_operand_null_when: a column WHEN value, NULL in one row, matches nothing there
    {"WITH t AS (SELECT r_name, r_regionkey, CASE WHEN r_regionkey = 2 THEN NULL WHEN "
     "r_regionkey = 4 THEN 3 ELSE r_regionkey END AS w FROM region) SELECT r_name, "
     "r_regionkey, w, CASE r_regionkey WHEN w THEN 'same' WHEN 4 THEN 'four' ELSE 'different' "
     "END AS cmp FROM t ORDER BY r_name",
     "Results (5 rows):\n"
     "+-------------+-------------+---+-----------+\n"
     "| r_name      | r_regionkey | w | cmp       |\n"
     "+-------------+-------------+---+-----------+\n"
     "| AFRICA      | 0           | 0 | same      |\n"
     "| AMERICA     | 1           | 1 | same      |\n"
     "| ASIA        | 2           |   | different |\n"
     "| EUROPE      | 3           | 3 | same      |\n"
     "| MIDDLE EAST | 4           | 3 | four      |\n"
     "+-------------+-------------+---+-----------+\n"},
    // case_operand_coercion: INTEGER operand cast to DOUBLE for a DOUBLE WHEN; STRING operand
    // without ELSE
    {"SELECT p_partkey, p_size, CASE p_size WHEN 1 THEN 'one' WHEN 2.0 THEN 'two' WHEN 50 THEN "
     "'fifty' ELSE 'many' END AS sz, CASE p_mfgr WHEN 'Manufacturer#1' THEN 1 WHEN "
     "'Manufacturer#2' THEN 2 END AS m FROM part WHERE p_size IN (1, 2, 50, 7) AND p_partkey < "
     "400 ORDER BY p_partkey",
     "Results (35 rows):\n"
     "+-----------+--------+-------+---+\n"
     "| p_partkey | p_size | sz    | m |\n"
     "+-----------+--------+-------+---+\n"
     "| 1         | 7      | many  | 1 |\n"
     "| 2         | 1      | one   | 1 |\n"
     "| 13        | 1      | one   |   |\n"
     "| 16        | 2      | two   |   |\n"
     "| 29        | 7      | many  |   |\n"
     "| 41        | 7      | many  | 2 |\n"
     "| 59        | 2      | two   |   |\n"
     "| 64        | 1      | one   | 2 |\n"
     "| 69        | 2      | two   |   |\n"
     "| 89        | 7      | many  |   |\n"
     "| 93        | 2      | two   | 2 |\n"
     "| 124       | 1      | one   |   |\n"
     "| 132       | 2      | two   |   |\n"
     "| 136       | 2      | two   | 2 |\n"
     "| 139       | 7      | many  |   |\n"
     "| 154       | 1      | one   | 1 |\n"
     "| 156       | 2      | two   |   |\n"
     "| 180       | 7      | many  |   |\n"
     "| 194       | 7      | many  |   |\n"
     "| 205       | 2      | two   |   |\n"
     "| 221       | 7      | many  |   |\n"
     "| 226       | 7      | many  |   |\n"
     "| 232       | 50     | fifty |   |\n"
     "| 240       | 1      | one   |   |\n"
     "| 256       | 2      | two   |   |\n"
     "| 273       | 50     | fifty | 2 |\n"
     "| 281       | 7      | many  | 1 |\n"
     "| 286       | 1      | one   |   |\n"
     "| 292       | 2      | two   | 1 |\n"
     "| 300       | 1      | one   |   |\n"
     "| 303       | 7      | many  |   |\n"
     "| 333       | 1      | one   | 2 |\n"
     "| 343       | 7      | many  |   |\n"
     "| 367       | 2      | two   | 2 |\n"
     "| 384       | 2      | two   |   |\n"
     "+-----------+--------+-------+---+\n"},
    // case_operand_query5_shape: query_5: simple CASE in a projection and in a filter over
    // aggregates, two CTE references joined
    {"WITH s AS (SELECT c_nationkey, count(*) AS cnt, sum(CASE WHEN c_mktsegment = 'BUILDING' "
     "AND c_custkey < 300 THEN 1 ELSE 0 END) AS building FROM customer GROUP BY c_nationkey), "
     "v AS (SELECT c_nationkey, building, CASE building WHEN 0 THEN NULL ELSE CAST(cnt AS "
     "DOUBLE) / CAST(building AS DOUBLE) END AS ratio FROM s WHERE CASE building WHEN 0 THEN 0 "
     "ELSE CAST(cnt AS DOUBLE) / CAST(building AS DOUBLE) END < 40) SELECT a.c_nationkey, "
     "a.building, a.ratio, b.c_nationkey AS next_nation, b.ratio AS next_ratio FROM v AS a "
     "JOIN v AS b ON a.c_nationkey + 1 = b.c_nationkey ORDER BY a.c_nationkey",
     "Results (10 rows):\n"
     "+-------------+----------+--------------------+-------------+--------------------+\n"
     "| c_nationkey | building | ratio              | next_nation | next_ratio         |\n"
     "+-------------+----------+--------------------+-------------+--------------------+\n"
     "| 0           | 2        | 30.5               | 1           | 14.75              |\n"
     "| 3           | 5        | 13.8               | 4           |                    |\n"
     "| 4           | 0        |                    | 5           | 11.4               |\n"
     "| 5           | 5        | 11.4               | 6           | 12.0               |\n"
     "| 11          | 2        | 29.0               | 12          | 22.333333333333332 |\n"
     "| 14          | 0        |                    | 15          | 12.0               |\n"
     "| 15          | 6        | 12.0               | 16          | 8.857142857142858  |\n"
     "| 16          | 7        | 8.857142857142858  | 17          | 18.666666666666668 |\n"
     "| 20          | 3        | 22.333333333333332 | 21          | 29.0               |\n"
     "| 23          | 2        | 28.0               | 24          |                    |\n"
     "+-------------+----------+--------------------+-------------+--------------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F43c (gqe-cli `stddev_checks.rs`): STDDEV_SAMP of an INTEGER column, the coefficient of
 * variation compared with literals (each comparison under gqe_margin_check), two groups joined and
 * sorted by exact keys and then the coefficients (under gqe_tie_check), and STDDEV results as
 * plain outputs of two aggregates joined: Prod-DS query_5's shape on the fixture's part table. The
 * expected tables come from f43c_stddev_checks_duckdb.py (DuckDB 1.5.6, equal at 1, 4 and 16
 * threads); GQE's two-pass STDDEV may differ in the last bits, so DOUBLE cells match within the
 * strict-pass tolerance. r1: each gqe_margin_check also bounds the two engines' difference from
 * its group's COUNT(*), mean and standard deviation (part's groups are far inside); a NULL exact
 * sort key is one value of the run; a coefficient over a COUNT(*) or an INTEGER SUM of its own
 * aggregate is compared under the checks.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesStddevComparisons)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 5> cases{{
    // sd_query5_shape
    {"WITH s AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, avg(p_size) AS mean FROM "
     "part GROUP BY p_mfgr, p_container), c AS (SELECT p_mfgr, p_container, mean, CASE mean WHEN 0 "
     "THEN NULL ELSE sd / mean END AS cov FROM s WHERE CASE mean WHEN 0 THEN 0 ELSE sd / mean END "
     "> 0.4) SELECT a.p_mfgr, a.mean, a.cov, b.mean AS mean2, b.cov AS cov2 FROM c AS a JOIN c AS "
     "b ON a.p_mfgr = b.p_mfgr WHERE a.p_container = 'SM BOX' AND b.p_container = 'LG BOX' ORDER "
     "BY a.p_mfgr, a.p_container, a.mean, a.cov, b.mean, b.cov",
     "Results (3 rows):\n"
     "+----------------+--------------------+--------------------+--------------------+---------------------+\n"
     "| p_mfgr         | mean               | cov                | mean2              | cov2                |\n"
     "+----------------+--------------------+--------------------+--------------------+---------------------+\n"
     "| Manufacturer#3 | 26.0               | 0.5771061980439949 | 27.571428571428573 | 0.6890737190719318  |\n"
     "| Manufacturer#4 | 24.555555555555557 | 0.5694485192361792 | 19.666666666666668 | 0.48416463922324404 |\n"
     "| Manufacturer#5 | 22.5               | 0.8278419893895413 | 33.5               | 0.4349262072802768  |\n"
     "+----------------+--------------------+--------------------+--------------------+---------------------+\n"},
    // sd_sorted
    {"WITH s AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, avg(p_size) AS mean FROM "
     "part GROUP BY p_mfgr, p_container), c AS (SELECT p_mfgr, p_container, mean, CASE mean WHEN 0 "
     "THEN NULL ELSE sd / mean END AS cov FROM s WHERE CASE mean WHEN 0 THEN 0 ELSE sd / mean END "
     "> 0.4) SELECT p_mfgr, p_container, cov FROM c WHERE cov < 0.45 ORDER BY p_mfgr, p_container, "
     "cov DESC",
     "Results (16 rows):\n"
     "+----------------+-------------+---------------------+\n"
     "| p_mfgr         | p_container | cov                 |\n"
     "+----------------+-------------+---------------------+\n"
     "| Manufacturer#1 | JUMBO BOX   | 0.42480560268856005 |\n"
     "| Manufacturer#1 | WRAP CAN    | 0.4456583743515171  |\n"
     "| Manufacturer#1 | WRAP JAR    | 0.4425263138243205  |\n"
     "| Manufacturer#2 | JUMBO BAG   | 0.43541002390579403 |\n"
     "| Manufacturer#2 | SM DRUM     | 0.43542666339207853 |\n"
     "| Manufacturer#3 | MED CAN     | 0.4053381794975213  |\n"
     "| Manufacturer#3 | SM CAN      | 0.4280243289806877  |\n"
     "| Manufacturer#4 | LG CASE     | 0.4216136605574989  |\n"
     "| Manufacturer#4 | SM CASE     | 0.4372792844762847  |\n"
     "| Manufacturer#5 | JUMBO BOX   | 0.4160032558674678  |\n"
     "| Manufacturer#5 | JUMBO CASE  | 0.4416021522756187  |\n"
     "| Manufacturer#5 | JUMBO JAR   | 0.4235378628796637  |\n"
     "| Manufacturer#5 | LG BOX      | 0.4349262072802768  |\n"
     "| Manufacturer#5 | LG CAN      | 0.4322565020677227  |\n"
     "| Manufacturer#5 | MED CASE    | 0.44470178583330694 |\n"
     "| Manufacturer#5 | MED DRUM    | 0.4197681999127556  |\n"
     "+----------------+-------------+---------------------+\n"},
    // sd_output
    {"SELECT a.p_mfgr, a.sd, b.sd AS sd2 FROM (SELECT p_mfgr, stddev_samp(p_size) AS sd FROM part "
     "WHERE p_container = 'SM BOX' GROUP BY p_mfgr) AS a JOIN (SELECT p_mfgr, stddev_samp(p_size) "
     "AS sd FROM part WHERE p_container = 'LG BOX' GROUP BY p_mfgr) AS b ON a.p_mfgr = b.p_mfgr "
     "ORDER BY a.p_mfgr",
     "Results (5 rows):\n"
     "+----------------+--------------------+--------------------+\n"
     "| p_mfgr         | sd                 | sd2                |\n"
     "+----------------+--------------------+--------------------+\n"
     "| Manufacturer#1 | 9.93310961716756   | 5.315072906367325  |\n"
     "| Manufacturer#2 | 11.423659658795863 | 14.821360506806629 |\n"
     "| Manufacturer#3 | 15.004761149143865 | 18.998746825840406 |\n"
     "| Manufacturer#4 | 13.983124750132847 | 9.521904571390467  |\n"
     "| Manufacturer#5 | 18.62644476126468  | 14.570027943889274 |\n"
     "+----------------+--------------------+--------------------+\n"},
    // sd_null_run (r1): a NULL exact sort key, unique, before the coefficient
    {"WITH s AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, avg(p_size) AS mean FROM "
     "part GROUP BY p_mfgr, p_container), c AS (SELECT p_mfgr, p_container, mean, CASE mean WHEN 0 "
     "THEN NULL ELSE sd / mean END AS cov FROM s WHERE CASE mean WHEN 0 THEN 0 ELSE sd / mean END "
     "> 0.4) SELECT k, cov FROM (SELECT CASE WHEN p_mfgr = 'Manufacturer#3' THEN NULL ELSE p_mfgr "
     "END AS k, cov FROM c WHERE p_container = 'SM BOX') AS t ORDER BY k NULLS FIRST, cov",
     "Results (4 rows):\n"
     "+----------------+--------------------+\n"
     "| k              | cov                |\n"
     "+----------------+--------------------+\n"
     "|                | 0.5771061980439949 |\n"
     "| Manufacturer#1 | 0.7095078297976828 |\n"
     "| Manufacturer#4 | 0.5694485192361792 |\n"
     "| Manufacturer#5 | 0.8278419893895413 |\n"
     "+----------------+--------------------+\n"},
    // sd_divisors (r1): coefficients over a COUNT(*) and an INTEGER SUM of their aggregate
    {"WITH d AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, count(*) AS n, sum(p_size) "
     "AS t FROM part GROUP BY p_mfgr, p_container) SELECT p_mfgr, p_container, sd / CAST(n AS "
     "DOUBLE) AS r FROM d WHERE sd / CAST(n AS DOUBLE) > 2.3 AND sd / CAST(t AS DOUBLE) > 0.08 "
     "ORDER BY p_mfgr, p_container",
     "Results (18 rows):\n"
     "+----------------+-------------+--------------------+\n"
     "| p_mfgr         | p_container | r                  |\n"
     "+----------------+-------------+--------------------+\n"
     "| Manufacturer#1 | MED DRUM    | 4.249387210724232  |\n"
     "| Manufacturer#1 | SM BOX      | 2.48327740429189   |\n"
     "| Manufacturer#1 | SM CASE     | 3.9934947101504967 |\n"
     "| Manufacturer#2 | JUMBO DRUM  | 2.3199202956839864 |\n"
     "| Manufacturer#2 | LG BAG      | 2.665364265286579  |\n"
     "| Manufacturer#2 | MED BAG     | 2.7121127475743987 |\n"
     "| Manufacturer#2 | MED BOX     | 6.363961030678928  |\n"
     "| Manufacturer#3 | JUMBO PACK  | 7.5006172585500765 |\n"
     "| Manufacturer#3 | LG BAG      | 3.76988063471511   |\n"
     "| Manufacturer#3 | LG BOX      | 2.714106689405772  |\n"
     "| Manufacturer#4 | LG BAG      | 2.5416894352349946 |\n"
     "| Manufacturer#4 | SM PKG      | 2.597374767939967  |\n"
     "| Manufacturer#4 | WRAP BOX    | 2.9033824463252564 |\n"
     "| Manufacturer#5 | MED BOX     | 3.43394816501356   |\n"
     "| Manufacturer#5 | MED CAN     | 2.3420472209554584 |\n"
     "| Manufacturer#5 | MED PACK    | 2.617604219864388  |\n"
     "| Manufacturer#5 | SM CASE     | 2.566161566461704  |\n"
     "| Manufacturer#5 | WRAP PKG    | 2.8305476501906837 |\n"
     "+----------------+-------------+--------------------+\n"},
  }};
  expect_close_results(cases);
}

/**
 * F43c: the run-time checks fail the query instead of answering. A coefficient within 1e-9
 * relative of its literal (the literal is Manufacturer#3 / SM BOX's coefficient to 15 digits;
 * DuckDB answers 96 rows) fails in gqe_margin_check on the GPU; exact sort keys that several rows
 * share before a coefficient fail in gqe_tie_check, also two NULL keys (r1). A coefficient sort key
 * without exact keys before it, an equality, a join on a coefficient and (r1) a coefficient divided
 * by the other join side's mean, a DECIMAL sum or a difference of averages are refused before
 * execution.
 */
TEST_F(QepFlightSqlTpchTest, RejectsStddevComparisonsOutsideTheChecks)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::string_view coefficients =
    "WITH s AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, avg(p_size) AS mean FROM "
    "part GROUP BY p_mfgr, p_container), c AS (SELECT p_mfgr, p_container, mean, CASE mean WHEN 0 "
    "THEN NULL ELSE sd / mean END AS cov FROM s WHERE CASE mean WHEN 0 THEN 0 ELSE sd / mean END "
    "> ";
  constexpr std::array<rejected_case, 9> cases{{
    {"0.577106198043995) SELECT p_mfgr, p_container, cov FROM c",
     "a STDDEV-derived value is NaN or within the comparison margin of 0.577106198043995"},
    {"0.4) SELECT p_mfgr, cov FROM c ORDER BY p_mfgr, cov",
     "rows share the sort keys before a STDDEV-derived sort key"},
    {"0.4) SELECT p_mfgr, cov FROM c ORDER BY cov, p_mfgr", "GQE supports STDDEV only"},
    {"0.4) SELECT p_mfgr, cov FROM c WHERE cov = 0.5", "GQE supports STDDEV only"},
    {"0.4) SELECT a.p_mfgr FROM c AS a JOIN c AS b ON a.cov = b.cov", "GQE supports STDDEV only"},
    // r1: two NULL exact sort keys tie (a NULL key is one value of the run)
    {"0.4) SELECT k, cov FROM (SELECT CASE WHEN p_mfgr IN ('Manufacturer#3', 'Manufacturer#4') "
     "THEN NULL ELSE p_mfgr END AS k, cov FROM c WHERE p_container = 'SM BOX') AS t ORDER BY k "
     "NULLS FIRST, cov",
     "rows share the sort keys before a STDDEV-derived sort key"},
    // r1: divisors other than a COUNT, an INTEGER SUM or AVG or an INTEGER key of the same
    // aggregate: the other join side's mean, a DECIMAL sum, a difference of averages
    {"0.4) SELECT a.p_mfgr, a.cov / b.mean AS r FROM c AS a JOIN c AS b ON a.p_mfgr = b.p_mfgr "
     "AND a.p_container = b.p_container",
     "GQE supports STDDEV only"},
    {"0.4), d AS (SELECT p_mfgr, stddev_samp(p_size) AS sd, sum(p_retailprice) AS t FROM part "
     "GROUP BY p_mfgr) SELECT p_mfgr FROM d WHERE sd / CAST(t AS DOUBLE) > 0.001",
     "GQE supports STDDEV only"},
    {"0.4), d AS (SELECT p_mfgr, stddev_samp(p_size) AS sd, avg(p_size) AS a, avg(p_partkey) AS "
     "b FROM part GROUP BY p_mfgr) SELECT p_mfgr FROM d WHERE sd / (a - b) < -0.001",
     "GQE supports STDDEV only"},
  }};
  for (auto const& [tail, error] : cases) {
    auto const sql           = std::string(coefficients) + std::string(tail);
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief F29r (Prod-DS q51, q93, q12, q76): `WITH t AS MATERIALIZED (...)`, which gqe-cli admits
 * only for a deterministic body and then plans as any CTE (one inlined copy per reference; DuckDB
 * evaluates the body once, which gives the same rows for a deterministic body): q51's shape (an
 * aggregating body read twice, slices on a key column), a UNION ALL body with one reference, a
 * lower-case keyword after a plain CTE the body reads, and an empty body. Expected rows from
 * DuckDB 1.5.6 over gqex_tpch_sf0.01 (test/resource/gqex_tpch_sf0.01/f29r_materialized_duckdb.py,
 * which also checks DuckDB's rows without the keyword).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesMaterializedCtes)
{
  constexpr std::array<exact_case, 4> cases{{
    // m_two_slices
    {"WITH t AS MATERIALIZED (SELECT o_custkey AS k, o_orderstatus AS st, count(*) AS n, "
     "max(o_orderkey) AS m FROM orders GROUP BY o_custkey, o_orderstatus) SELECT count(*) AS c, "
     "sum(a.n) AS na, sum(b.n) AS nb, sum(b.m) AS mb FROM t AS a, t AS b WHERE a.k = b.k AND a.st "
     "= 'F' AND b.st = 'O'",
     "Results (1 rows):\n"
     "+-----+------+------+----------+\n"
     "| c   | na   | nb   | mb       |\n"
     "+-----+------+------+----------+\n"
     "| 994 | 7295 | 7315 | 50893395 |\n"
     "+-----+------+------+----------+\n"},
    // m_union_one_ref
    {"WITH t AS MATERIALIZED (SELECT c_nationkey AS k, count(*) AS n, 'c' AS src FROM customer "
     "GROUP BY c_nationkey UNION ALL SELECT s_nationkey AS k, count(*) AS n, 's' AS src FROM "
     "supplier GROUP BY s_nationkey) SELECT src, count(*) AS g, sum(n) AS n, min(k) AS lo, max(k) "
     "AS hi FROM t GROUP BY src ORDER BY src",
     "Results (2 rows):\n"
     "+-----+----+------+----+----+\n"
     "| src | g  | n    | lo | hi |\n"
     "+-----+----+------+----+----+\n"
     "| c   | 25 | 1500 | 0  | 24 |\n"
     "| s   | 25 | 100  | 0  | 24 |\n"
     "+-----+----+------+----+----+\n"},
    // m_chain_lower
    {"with a as (select o_custkey, o_orderkey from orders where o_orderpriority = '1-URGENT'), b "
     "as materialized (select o_custkey, count(*) as n, max(o_orderkey) as m from a group by "
     "o_custkey) select count(*) as c, sum(n) as sn, sum(m) as sm from b",
     "Results (1 rows):\n"
     "+-----+------+----------+\n"
     "| c   | sn   | sm       |\n"
     "+-----+------+----------+\n"
     "| 923 | 3020 | 39486630 |\n"
     "+-----+------+----------+\n"},
    // m_empty
    {"WITH t AS MATERIALIZED (SELECT o_custkey AS k, count(*) AS n FROM orders WHERE o_orderkey < "
     "0 GROUP BY o_custkey) SELECT count(*) AS c, count(t.n) AS m FROM customer LEFT JOIN t ON t.k "
     "= c_custkey",
     "Results (1 rows):\n"
     "+------+---+\n"
     "| c    | m |\n"
     "+------+---+\n"
     "| 1500 | 0 |\n"
     "+------+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F29r: a MATERIALIZED CTE whose body is not deterministic (a LIMIT, an order-dependent
 * aggregate, TABLESAMPLE, which the planner would otherwise drop) is refused while planning, as is
 * NOT MATERIALIZED: one inlined copy per reference could read other rows than DuckDB's single
 * evaluation.
 */
TEST_F(QepFlightSqlTpchTest, RejectsMaterializedCtesOutsideDeterminism)
{
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 4> cases{{
    // m_limit
    {"WITH t AS MATERIALIZED (SELECT o_orderkey FROM orders ORDER BY o_totalprice LIMIT 10) SELECT "
     "count(*) AS c FROM t AS a, t AS b WHERE a.o_orderkey = b.o_orderkey",
     "MATERIALIZED CTE only if its body is deterministic"},
    // m_any_value
    {"WITH t AS MATERIALIZED (SELECT o_custkey, any_value(o_orderkey) AS k FROM orders GROUP BY "
     "o_custkey) SELECT count(*) AS c FROM t",
     "MATERIALIZED CTE only if its body is deterministic"},
    // m_tablesample
    {"WITH t AS MATERIALIZED (SELECT o_orderkey FROM orders TABLESAMPLE (10 ROWS)) SELECT count(*) "
     "AS c FROM t",
     "TABLESAMPLE"},
    // m_not_materialized
    {"WITH t AS NOT MATERIALIZED (SELECT o_orderkey FROM orders) SELECT count(*) AS c FROM t",
     "NOT MATERIALIZED"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief F30 (Prod-DS query_76): `CAST(NULLIF(x, 0) AS DOUBLE)` of an exact DECIMAL x (a stored
 * DECIMAL or its MIN/MAX, here MAX/MIN of a CASE over c_acctbal), which DuckDB compares with zero
 * exactly and GQE as FLOAT64 (0 exactly when the DECIMAL is): query_76's HAVING comparison of two
 * ratios, also over its UNION ALL CTE with text constant columns and CASE predicates with AND and
 * an INTEGER key (over part, split by p_partkey <= 1000; the engine has no `%`), with no near-tie
 * (smallest relative gap 0.00694), and NULL groups of a MIN. The DECIMALs are rule-L1 sources (the
 * fixture's F22 manifest). Expected rows from
 * DuckDB 1.5.6 (test/resource/gqex_tpch_sf0.01/f30_nullif_decimal_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesNullIfOfExactDecimals)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<exact_case, 3> cases{{
    // n_q76_cte
    {"WITH yt AS (SELECT p_mfgr AS mfgr, p_size AS size, max(p_retailprice) AS m, 's' AS t FROM "
     "part WHERE p_partkey <= 1000 GROUP BY p_mfgr, p_size UNION ALL SELECT p_mfgr AS mfgr, p_size "
     "AS size, max(p_retailprice) AS m, 'w' AS t FROM part WHERE p_partkey > 1000 GROUP BY p_mfgr, "
     "p_size) SELECT mfgr FROM yt GROUP BY mfgr HAVING max(CASE WHEN t = 's' AND size = 1 THEN m "
     "END) > 0 AND CAST(max(CASE WHEN t = 'w' AND size = 2 THEN m END) AS DOUBLE) / "
     "CAST(NULLIF(max(CASE WHEN t = 'w' AND size = 1 THEN m END), 0) AS DOUBLE) > CAST(max(CASE "
     "WHEN t = 's' AND size = 2 THEN m END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN t = 's' AND "
     "size = 1 THEN m END), 0) AS DOUBLE) ORDER BY mfgr",
     "Results (3 rows):\n"
     "+----------------+\n"
     "| mfgr           |\n"
     "+----------------+\n"
     "| Manufacturer#1 |\n"
     "| Manufacturer#2 |\n"
     "| Manufacturer#3 |\n"
     "+----------------+\n"},
    // n_q76_shape
    {"SELECT c_nationkey FROM customer GROUP BY c_nationkey HAVING max(CASE WHEN c_mktsegment = "
     "'BUILDING' THEN c_acctbal END) > 0 AND CAST(max(CASE WHEN c_mktsegment = 'MACHINERY' THEN "
     "c_acctbal END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN c_mktsegment = 'BUILDING' THEN "
     "c_acctbal END), 0) AS DOUBLE) > CAST(max(CASE WHEN c_mktsegment = 'HOUSEHOLD' THEN c_acctbal "
     "END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN c_mktsegment = 'AUTOMOBILE' THEN c_acctbal END), "
     "0) AS DOUBLE) ORDER BY c_nationkey",
     "Results (16 rows):\n"
     "+-------------+\n"
     "| c_nationkey |\n"
     "+-------------+\n"
     "| 1           |\n"
     "| 2           |\n"
     "| 4           |\n"
     "| 6           |\n"
     "| 7           |\n"
     "| 8           |\n"
     "| 9           |\n"
     "| 10          |\n"
     "| 11          |\n"
     "| 14          |\n"
     "| 15          |\n"
     "| 16          |\n"
     "| 17          |\n"
     "| 18          |\n"
     "| 19          |\n"
     "| 21          |\n"
     "+-------------+\n"},
    // n_counts
    {"SELECT count(*) AS n, count(r) AS m FROM (SELECT c_nationkey, CAST(NULLIF(min(CASE WHEN "
     "c_mktsegment = 'BUILDING' AND c_nationkey <> 3 THEN c_acctbal END), 0) AS DOUBLE) AS r FROM "
     "customer GROUP BY c_nationkey) AS x",
     "Results (1 rows):\n"
     "+----+----+\n"
     "| n  | m  |\n"
     "+----+----+\n"
     "| 25 | 24 |\n"
     "+----+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F30: NULLIF of a FLOAT64 result that may miss DuckDB's exact zero (a SUM or AVG of a
 * rule-L1 DECIMAL, the fixture's F22 manifest) stays refused while planning.
 */
TEST_F(QepFlightSqlTpchTest, RejectsNullIfOfInexactDecimals)
{
  scoped_f22_manifest const manifest;
  constexpr std::array<std::string_view, 2> refused{{
    "SELECT c_nationkey, CAST(NULLIF(sum(c_acctbal), 0) AS DOUBLE) AS s FROM customer GROUP BY "
    "c_nationkey",
    "SELECT c_nationkey, CAST(NULLIF(avg(c_acctbal), 0) AS DOUBLE) AS s FROM customer GROUP BY "
    "c_nationkey",
  }};
  for (auto const sql : refused) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("GQE supports nullif only"), std::string::npos)
      << sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief F45: TABLESAMPLE is refused in every statement (DataFusion drops the sample while
 * planning, so the engine would read every row where DuckDB reads a sample), also in a derived
 * table and a CTE; the word in a string literal or a comment is no sample (the plain COUNT(*) of
 * the fixture's 15000 orders, DuckDB 1.5.6).
 */
TEST_F(QepFlightSqlTpchTest, RejectsTableSample)
{
  constexpr std::array<std::string_view, 3> refused{{
    "SELECT count(*) AS c FROM orders TABLESAMPLE (10 ROWS)",
    "SELECT count(*) AS c FROM (SELECT o_orderkey FROM orders TABLESAMPLE SYSTEM (10 PERCENT)) AS s",
    "WITH t AS (SELECT o_orderkey FROM orders TABLESAMPLE BERNOULLI (10)) SELECT count(*) AS c "
    "FROM t",
  }};
  for (auto const sql : refused) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), std::string(sql));
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("GQE does not support TABLESAMPLE"), std::string::npos)
      << sql << "\nOutput:\n" << output;
  }
  constexpr std::array<exact_case, 2> cases{{
    {"SELECT count(*) AS c FROM orders WHERE o_comment <> 'TABLESAMPLE (10 ROWS)'",
     "Results (1 rows):\n"
     "+-------+\n"
     "| c     |\n"
     "+-------+\n"
     "| 15000 |\n"
     "+-------+\n"},
    {"SELECT count(*) AS c FROM orders /* TABLESAMPLE (10 ROWS) */",
     "Results (1 rows):\n"
     "+-------+\n"
     "| c     |\n"
     "+-------+\n"
     "| 15000 |\n"
     "+-------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F25b: an EXISTS or NOT EXISTS subquery in a SELECT list or an aggregate (SNB bi-13
 * `sum(CASE WHEN EXISTS ...)`, bi-14 `CASE WHEN EXISTS ...`), which DataFusion leaves as an
 * expression and gqe-cli plans as F25a's LeftMark join (lowered to a left join with the distinct
 * right keys). The cases cover NULL keys on both sides, duplicate right keys, NOT, the mark in a
 * grouping key, a VARCHAR key, two outer columns with a nested EXISTS, and an empty right input.
 * Expected rows from DuckDB 1.5.6 over gqex_tpch_sf0.01
 * (test/resource/gqex_tpch_sf0.01/f25b_exists_expressions_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesExistsInExpressions)
{
  constexpr std::array<exact_case, 6> cases{{
    // f25b_sum_exists
    {"SELECT count(*) AS n, sum(CASE WHEN EXISTS (SELECT 1 FROM (SELECT CASE WHEN o_orderpriority "
     "= '5-LOW' THEN NULL ELSE o_custkey END AS ck, o_orderkey, o_orderstatus FROM orders) AS o "
     "WHERE o.ck = c.k) THEN 1 ELSE 0 END) AS m, sum(c.c_nationkey) AS s FROM (SELECT CASE WHEN "
     "c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey, c_mktsegment FROM "
     "customer) AS c",
     "Results (1 rows):\n"
     "+------+-----+-------+\n"
     "| n    | m   | s     |\n"
     "+------+-----+-------+\n"
     "| 1500 | 753 | 17784 |\n"
     "+------+-----+-------+\n"},
    // f25b_grouped_not_exists
    {"SELECT c.c_mktsegment, count(*) AS n, sum(CASE WHEN NOT EXISTS (SELECT 1 FROM (SELECT CASE "
     "WHEN o_orderpriority = '5-LOW' THEN NULL ELSE o_custkey END AS ck, o_orderkey, o_orderstatus "
     "FROM orders) AS o WHERE o.ck = c.k) THEN c.c_nationkey ELSE 0 END) AS s FROM (SELECT CASE "
     "WHEN c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey, c_mktsegment "
     "FROM customer) AS c GROUP BY c.c_mktsegment ORDER BY c.c_mktsegment",
     "Results (5 rows):\n"
     "+--------------+-----+------+\n"
     "| c_mktsegment | n   | s    |\n"
     "+--------------+-----+------+\n"
     "| AUTOMOBILE   | 302 | 1288 |\n"
     "| BUILDING     | 337 | 4061 |\n"
     "| FURNITURE    | 279 | 1102 |\n"
     "| HOUSEHOLD    | 294 | 1294 |\n"
     "| MACHINERY    | 288 | 1353 |\n"
     "+--------------+-----+------+\n"},
    // f25b_exists_key
    {"SELECT CASE WHEN EXISTS (SELECT 1 FROM (SELECT CASE WHEN o_orderpriority = '5-LOW' THEN NULL "
     "ELSE o_custkey END AS ck, o_orderkey, o_orderstatus FROM orders) AS o WHERE o.ck = c.k) THEN "
     "1 ELSE 0 END AS e, count(*) AS n, sum(c.c_nationkey) AS s FROM (SELECT CASE WHEN "
     "c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey, c_mktsegment FROM "
     "customer) AS c GROUP BY e ORDER BY e",
     "Results (2 rows):\n"
     "+---+-----+------+\n"
     "| e | n   | s    |\n"
     "+---+-----+------+\n"
     "| 0 | 747 | 9098 |\n"
     "| 1 | 753 | 8686 |\n"
     "+---+-----+------+\n"},
    // f25b_varchar_select
    {"SELECT count(*) AS n, sum(x.m) AS s FROM (SELECT CASE WHEN EXISTS (SELECT 1 FROM (SELECT "
     "CASE WHEN n_nationkey < 6 THEN NULL ELSE n_name END AS nm FROM nation WHERE n_regionkey <> "
     "2) AS y WHERE y.nm = n.n_name) THEN n.n_nationkey ELSE 100 END AS m FROM nation AS n) AS x",
     "Results (1 rows):\n"
     "+----+------+\n"
     "| n  | s    |\n"
     "+----+------+\n"
     "| 25 | 1317 |\n"
     "+----+------+\n"},
    // f25b_nested
    {"SELECT count(*) AS n, sum(x.score) AS s FROM (SELECT CASE WHEN EXISTS (SELECT 1 FROM orders "
     "AS o WHERE o.o_custkey = c.c_custkey AND o.o_orderpriority = c.p AND EXISTS (SELECT 1 FROM "
     "customer AS c2 WHERE c2.c_custkey = o.o_custkey AND c2.c_mktsegment = 'MACHINERY')) THEN 4 "
     "ELSE 0 END + CASE WHEN EXISTS (SELECT 1 FROM orders AS o WHERE o.o_custkey = c.c_custkey AND "
     "o.o_orderstatus = 'P') THEN 10 ELSE 0 END AS score FROM (SELECT c_custkey, CASE WHEN "
     "c_nationkey < 8 THEN '1-URGENT' WHEN c_nationkey < 16 THEN '2-HIGH' ELSE NULL END AS p FROM "
     "customer) AS c) AS x",
     "Results (1 rows):\n"
     "+------+------+\n"
     "| n    | s    |\n"
     "+------+------+\n"
     "| 1500 | 3492 |\n"
     "+------+------+\n"},
    // f25b_empty_right
    {"SELECT count(*) AS n, sum(CASE WHEN EXISTS (SELECT 1 FROM orders WHERE o_custkey = "
     "c.c_custkey AND o_orderpriority = 'NONE') THEN 1 ELSE 0 END) AS m FROM customer AS c",
     "Results (1 rows):\n"
     "+------+---+\n"
     "| n    | m |\n"
     "+------+---+\n"
     "| 1500 | 0 |\n"
     "+------+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F25b: an EXISTS in a SELECT list or an aggregate outside F25a's mark guards is refused
 * while planning, as inside a filter: without an equality key, with a further condition, or over an
 * ungrouped aggregate (DuckDB: every row has a count(*) row, decorrelation loses it).
 */
TEST_F(QepFlightSqlTpchTest, RejectsExistsInExpressionsOutsideMarks)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 3> cases{{
    // f25b_uncorrelated
    {"SELECT count(*) AS n, sum(CASE WHEN EXISTS (SELECT 1 FROM orders WHERE o_totalprice > "
     "500000) THEN 1 ELSE 0 END) AS m FROM customer AS c",
     "only on equality keys"},
    // f25b_residual
    {"SELECT count(*) AS n, sum(CASE WHEN EXISTS (SELECT 1 FROM orders WHERE o_custkey = "
     "c.c_custkey AND o_totalprice > c.c_acctbal) THEN 1 ELSE 0 END) AS m FROM customer AS c",
     "only on equality keys"},
    // f25b_correlated_count
    {"SELECT count(*) AS n, sum(CASE WHEN EXISTS (SELECT count(*) FROM orders WHERE o_custkey = "
     "c.c_custkey) THEN 1 ELSE 0 END) AS m FROM customer AS c",
     "a correlated subquery over an ungrouped aggregate"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief F23b: `SELECT DISTINCT ON (k) ... ORDER BY k, o` (SNB bi-14a/b), which DataFusion plans as
 * ordered `first_value` aggregates and gqe-cli as F19a's ordered `ROW_NUMBER() OVER (PARTITION BY
 * k ORDER BY k, o) = 1`. Every case has unique (ON, ORDER BY) tuples: the latest order per
 * customer (exact COUNT(*) at full fetch), a VARCHAR ON key, a NULL ON key, and bi-14's shape (a
 * count as a DESC key in a CTE under an outer ORDER BY ... LIMIT), and bi-14's keys through
 * CASE WHEN <boolean literal column of a UNION ALL> and CASE WHEN EXISTS. Expected rows from
 * DuckDB 1.5.6 over gqex_tpch_sf0.01 (test/resource/gqex_tpch_sf0.01/f23b_distinct_on_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDistinctOn)
{
  constexpr std::array<exact_case, 5> cases{{
    // d_latest_order
    {"SELECT count(*) AS n, sum(x.o_orderkey) AS s, sum(x.o_custkey) AS c FROM (SELECT DISTINCT ON "
     "(o_custkey) o_custkey, o_orderkey FROM orders ORDER BY o_custkey, o_orderdate DESC, "
     "o_orderkey) AS x",
     "Results (1 rows):\n"
     "+------+----------+--------+\n"
     "| n    | s        | c      |\n"
     "+------+----------+--------+\n"
     "| 1000 | 29889782 | 750000 |\n"
     "+------+----------+--------+\n"},
    // d_varchar_on
    {"SELECT DISTINCT ON (c_mktsegment) c_mktsegment, c_custkey, c_nationkey FROM customer ORDER "
     "BY c_mktsegment, c_nationkey DESC, c_custkey",
     "Results (5 rows):\n"
     "+--------------+-----------+-------------+\n"
     "| c_mktsegment | c_custkey | c_nationkey |\n"
     "+--------------+-----------+-------------+\n"
     "| AUTOMOBILE   | 641       | 24          |\n"
     "| BUILDING     | 386       | 24          |\n"
     "| FURNITURE    | 117       | 24          |\n"
     "| HOUSEHOLD    | 213       | 24          |\n"
     "| MACHINERY    | 581       | 24          |\n"
     "+--------------+-----------+-------------+\n"},
    // d_null_on
    {"SELECT DISTINCT ON (p) p, o_orderkey FROM (SELECT CASE WHEN o_orderpriority = '5-LOW' THEN "
     "NULL ELSE o_orderpriority END AS p, o_orderkey FROM orders) AS o ORDER BY p, o_orderkey",
     "Results (5 rows):\n"
     "+-----------------+------------+\n"
     "| p               | o_orderkey |\n"
     "+-----------------+------------+\n"
     "| 1-URGENT        | 2          |\n"
     "| 2-HIGH          | 7          |\n"
     "| 3-MEDIUM        | 33         |\n"
     "| 4-NOT SPECIFIED | 6          |\n"
     "|                 | 1          |\n"
     "+-----------------+------------+\n"},
    // d_bi14_shape
    {"WITH s AS (SELECT o_custkey AS k, count(*) AS n FROM orders WHERE o_orderpriority = "
     "'1-URGENT' GROUP BY o_custkey), c AS (SELECT c_custkey, c_nationkey, s.n FROM customer JOIN "
     "s ON s.k = c_custkey), x AS (SELECT DISTINCT ON (c_nationkey) c_nationkey, c_custkey, n FROM "
     "c ORDER BY c_nationkey, n DESC, c_custkey) SELECT x.c_nationkey, x.c_custkey, x.n FROM x "
     "ORDER BY x.n DESC, x.c_custkey LIMIT 10",
     "Results (10 rows):\n"
     "+-------------+-----------+----+\n"
     "| c_nationkey | c_custkey | n  |\n"
     "+-------------+-----------+----+\n"
     "| 6           | 712       | 10 |\n"
     "| 4           | 4         | 9  |\n"
     "| 18          | 7         | 9  |\n"
     "| 5           | 10        | 9  |\n"
     "| 15          | 244       | 9  |\n"
     "| 11          | 391       | 9  |\n"
     "| 9           | 598       | 9  |\n"
     "| 19          | 1078      | 9  |\n"
     "| 14          | 1156      | 9  |\n"
     "| 1           | 1183      | 9  |\n"
     "+-------------+-----------+----+\n"},
    // d_flipped_exists
    {"WITH p AS (SELECT o_custkey AS a, o_orderkey AS b, false AS f FROM orders WHERE o_orderkey < "
     "200 UNION ALL SELECT o_orderkey AS a, o_custkey AS b, true AS f FROM orders WHERE o_orderkey "
     "< 200), s AS (SELECT CASE WHEN f THEN b ELSE a END AS c, CASE WHEN f THEN a ELSE b END AS o, "
     "sum(CASE WHEN EXISTS (SELECT 1 FROM orders AS q WHERE q.o_custkey = a AND q.o_orderpriority "
     "= '1-URGENT') THEN (CASE WHEN f THEN 1 ELSE 4 END) ELSE 0 END) AS score FROM p GROUP BY 1, "
     "2), x AS (SELECT DISTINCT ON (c) c, o, score FROM s ORDER BY c, score DESC, o) SELECT "
     "count(*) AS n, sum(x.o) AS so, sum(x.score) AS ss, sum(x.c) AS sc FROM x",
     "Results (1 rows):\n"
     "+----+------+-----+-------+\n"
     "| n  | so   | ss  | sc    |\n"
     "+----+------+-----+-------+\n"
     "| 52 | 5086 | 232 | 36203 |\n"
     "+----+------+-----+-------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F23b: a DISTINCT ON whose winner DuckDB does not define fails instead of returning an
 * arbitrary row: without ORDER BY it is refused while planning; with ties in (ON, ORDER BY), or a
 * NULL in a DESC order key (whose placement differs between DataFusion's plan and DuckDB), the
 * engine's ordered window raises.
 */
TEST_F(QepFlightSqlTpchTest, RejectsDistinctOnWithoutAUniqueOrder)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 3> cases{{
    // d_no_order_by
    {"SELECT count(*) AS n FROM (SELECT DISTINCT ON (o_custkey) o_custkey, o_orderkey FROM orders) "
     "AS x",
     "DISTINCT ON only with an ORDER BY"},
    // d_ties: many orders per customer share an o_orderstatus
    {"SELECT count(*) AS n, sum(x.o_orderkey) AS s FROM (SELECT DISTINCT ON (o_custkey) o_custkey, "
     "o_orderkey FROM orders ORDER BY o_custkey, o_orderstatus) AS x",
     "need unique (PARTITION BY, ORDER BY) values"},
    // d_null_desc: customers without an urgent order have a NULL count
    {"WITH s AS (SELECT o_custkey AS k, count(*) AS n FROM orders WHERE o_orderpriority = "
     "'1-URGENT' GROUP BY o_custkey) SELECT count(*) AS n FROM (SELECT DISTINCT ON (c_nationkey) "
     "c_nationkey, c_custkey FROM customer LEFT JOIN s ON s.k = c_custkey ORDER BY c_nationkey, "
     "s.n DESC, c_custkey) AS x",
     "a descending order key holds NULL"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief build-092: `SELECT count(*) FROM (SELECT ... ORDER BY ... [LIMIT n]) AS x` reads no column
 * of the subquery, which DataFusion plans as an ungrouped COUNT(*) over a project without output
 * expressions above the subquery's SortRel. The aggregate reads the sort instead (a project task
 * needs an output expression): a top-n subquery, F23b's DISTINCT ON, an empty subquery (COUNT over
 * no rows is 0), and as a control two counts over a subquery whose ORDER BY DataFusion drops (an
 * empty project above a filter, which stays count-only). Expected rows from DuckDB 1.5.6 over gqex_tpch_sf0.01
 * (test/resource/gqex_tpch_sf0.01/b092_count_over_ordered_subqueries_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesCountOverOrderedSubqueries)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 4> cases{{
    // top_n
    {"SELECT count(*) AS n FROM (SELECT o_custkey FROM orders ORDER BY o_totalprice DESC LIMIT "
     "100) AS x",
     "Results (1 rows):\n"
     "+-----+\n"
     "| n   |\n"
     "+-----+\n"
     "| 100 |\n"
     "+-----+\n"},
    // distinct_on
    {"SELECT count(*) AS n FROM (SELECT DISTINCT ON (o_custkey) o_custkey, o_orderkey FROM orders "
     "ORDER BY o_custkey, o_orderkey DESC) AS x",
     "Results (1 rows):\n"
     "+------+\n"
     "| n    |\n"
     "+------+\n"
     "| 1000 |\n"
     "+------+\n"},
    // two_counts
    {"SELECT count(*) + 1 AS n, count(*) AS m FROM (SELECT c_custkey FROM customer WHERE "
     "c_nationkey = 7 ORDER BY c_acctbal) AS x",
     "Results (1 rows):\n"
     "+----+----+\n"
     "| n  | m  |\n"
     "+----+----+\n"
     "| 58 | 57 |\n"
     "+----+----+\n"},
    // empty
    {"SELECT count(*) AS n FROM (SELECT o_custkey FROM orders WHERE o_custkey < 0 ORDER BY "
     "o_totalprice LIMIT 10) AS x",
     "Results (1 rows):\n"
     "+---+\n"
     "| n |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F44 (TSBS lastpoint): a correlated top-1 LATERAL subquery `JOIN LATERAL (SELECT ... FROM
 * orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY o LIMIT 1) ON true`, which DataFusion
 * leaves correlated and gqe-cli plans as F19a's ordered `ROW_NUMBER() OVER (PARTITION BY
 * o_custkey ORDER BY o) = 1` joined on the key: the latest order per customer (INNER: customers
 * without orders drop out), the last urgent order per customer (LEFT: customers without one are
 * NULL-padded, not counted by count(b.o_orderkey)), and lastpoint's shape (a DISTINCT ON over the
 * LATERAL). Every case has unique (key, ORDER BY) tuples. Expected rows from DuckDB 1.5.6 over
 * gqex_tpch_sf0.01 (test/resource/gqex_tpch_sf0.01/f44_lateral_top1_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesLateralTopOne)
{
  constexpr std::array<exact_case, 3> cases{{
    // l_latest_inner
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s, sum(c.c_custkey) AS k FROM customer AS c JOIN "
     "LATERAL (SELECT o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY "
     "o_orderdate DESC, o_orderkey LIMIT 1) AS b ON true",
     "Results (1 rows):\n"
     "+------+----------+--------+\n"
     "| n    | s        | k      |\n"
     "+------+----------+--------+\n"
     "| 1000 | 29889782 | 750000 |\n"
     "+------+----------+--------+\n"},
    // l_urgent_left
    {"SELECT count(*) AS n, count(b.o_orderkey) AS m, sum(b.o_orderkey) AS s, sum(b.k) AS k FROM "
     "customer AS c LEFT JOIN LATERAL (SELECT o_orderkey, o_custkey AS k FROM orders AS o WHERE "
     "o.o_custkey = c.c_custkey AND o.o_orderpriority = '1-URGENT' ORDER BY o_orderkey DESC LIMIT "
     "1) AS b ON true",
     "Results (1 rows):\n"
     "+------+-----+----------+--------+\n"
     "| n    | m   | s        | k      |\n"
     "+------+-----+----------+--------+\n"
     "| 1500 | 923 | 39486630 | 693631 |\n"
     "+------+-----+----------+--------+\n"},
    // l_lastpoint_shape
    {"SELECT DISTINCT ON (c.c_nationkey) c.c_nationkey, c.c_custkey, b.o_orderdate, b.o_orderkey "
     "FROM customer AS c INNER JOIN LATERAL (SELECT * FROM orders AS o WHERE o.o_custkey = "
     "c.c_custkey ORDER BY o_orderkey DESC LIMIT 1) AS b ON true ORDER BY c.c_nationkey, "
     "b.o_orderkey DESC",
     "Results (25 rows):\n"
     "+-------------+-----------+-------------+------------+\n"
     "| c_nationkey | c_custkey | o_orderdate | o_orderkey |\n"
     "+-------------+-----------+-------------+------------+\n"
     "| 0           | 1453      | 1995-02-14  | 59843      |\n"
     "| 1           | 229       | 1995-11-16  | 59973      |\n"
     "| 2           | 340       | 1993-06-10  | 59943      |\n"
     "| 3           | 898       | 1997-10-12  | 59968      |\n"
     "| 4           | 140       | 1995-12-19  | 59911      |\n"
     "| 5           | 358       | 1992-03-17  | 59842      |\n"
     "| 6           | 667       | 1993-05-26  | 59877      |\n"
     "| 7           | 1480      | 1994-11-01  | 59972      |\n"
     "| 8           | 1171      | 1994-12-23  | 59845      |\n"
     "| 9           | 1229      | 1997-10-22  | 59265      |\n"
     "| 10          | 55        | 1995-03-09  | 59809      |\n"
     "| 11          | 1409      | 1993-10-23  | 59655      |\n"
     "| 12          | 799       | 1995-08-29  | 59846      |\n"
     "| 13          | 826       | 1995-06-01  | 59971      |\n"
     "| 14          | 970       | 1998-07-15  | 59970      |\n"
     "| 15          | 1426      | 1995-04-21  | 60000      |\n"
     "| 16          | 1210      | 1992-01-12  | 59969      |\n"
     "| 17          | 1166      | 1994-03-10  | 59776      |\n"
     "| 18          | 709       | 1996-06-25  | 59876      |\n"
     "| 19          | 706       | 1993-12-22  | 59975      |\n"
     "| 20          | 1414      | 1992-10-22  | 59941      |\n"
     "| 21          | 928       | 1997-06-13  | 59778      |\n"
     "| 22          | 1337      | 1998-01-19  | 59751      |\n"
     "| 23          | 985       | 1994-12-29  | 59937      |\n"
     "| 24          | 581       | 1994-02-09  | 59942      |\n"
     "+-------------+-----------+-------------+------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F44: a top-1 LATERAL whose row DuckDB does not define fails instead of returning an
 * arbitrary row: with ties in (key, ORDER BY) the engine's ordered window raises (also for ties
 * below the first row: the check covers the whole partition). Outside the top-1 shape (LIMIT 2, no
 * ORDER BY) the subquery stays correlated and the planner refuses it.
 */
TEST_F(QepFlightSqlTpchTest, RejectsLateralTopOneWithoutAUniqueOrder)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 3> cases{{
    // l_ties: many orders per customer share an o_orderstatus
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY o_orderstatus LIMIT 1) "
     "AS b ON true",
     "need unique (PARTITION BY, ORDER BY) values"},
    // l_limit_2
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY o_orderkey LIMIT 2) AS "
     "b ON true",
     "Unsupported plan type: <subquery>"},
    // l_no_order_by
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey LIMIT 1) AS b ON true",
     "Unsupported plan type: <subquery>"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief F27: WITH RECURSIVE (SNB bi-15, bi-19, bi-20). gqe-cli sends each recursive CTE as an
 * extension relation; the node manager writes the static term and then each iteration of the
 * recursive term over the last iteration's rows into temporary tables on the task managers, until
 * an iteration is empty, and the query reads the CTE's table. The cases: UNION ALL, UNION
 * (distinct) whose iterations end only because the rows found again are not new, a VARCHAR column
 * with a NULL (UNION matches NULL with NULL), duplicates in the static term, a CTE read twice (one
 * computation), a CTE that reads another one in both terms, and a sort with a fetch in the
 * recursive term. Expected rows from DuckDB 1.5.6 over gqex_tpch_sf0.01
 * (test/resource/gqex_tpch_sf0.01/f27_recursive_cte_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRecursiveCtes)
{
  constexpr std::array<exact_case, 6> cases{{
    // f27_union_all_chain
    {"WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 3 UNION ALL "
     "SELECT n.n_nationkey, t.d + 1 FROM t JOIN nation AS n ON n.n_nationkey = t.k + 5) SELECT "
     "count(*) AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t",
     "Results (1 rows):\n"
     "+----+-----+----+----+\n"
     "| n  | sk  | sd | md |\n"
     "+----+-----+----+----+\n"
     "| 15 | 165 | 30 | 4  |\n"
     "+----+-----+----+----+\n"},
    // f27_union_reachable
    {"WITH RECURSIVE r(k) AS (SELECT n_regionkey FROM nation WHERE n_nationkey IN (1, 2, 3) UNION "
     "SELECT n.n_nationkey FROM r JOIN nation AS n ON n.n_regionkey = r.k) SELECT k FROM r ORDER "
     "BY k",
     "Results (15 rows):\n"
     "+----+\n"
     "| k  |\n"
     "+----+\n"
     "| 1  |\n"
     "| 2  |\n"
     "| 3  |\n"
     "| 6  |\n"
     "| 7  |\n"
     "| 8  |\n"
     "| 9  |\n"
     "| 12 |\n"
     "| 17 |\n"
     "| 18 |\n"
     "| 19 |\n"
     "| 21 |\n"
     "| 22 |\n"
     "| 23 |\n"
     "| 24 |\n"
     "+----+\n"},
    // f27_union_null_varchar
    {"WITH RECURSIVE w(k, nm) AS (SELECT n_nationkey, CASE WHEN n_nationkey = 0 THEN NULL ELSE "
     "n_name END FROM nation WHERE n_nationkey < 2 UNION SELECT n.n_regionkey, CASE WHEN "
     "n.n_regionkey = 0 THEN NULL ELSE r.r_name END FROM w JOIN nation AS n ON n.n_nationkey = w.k "
     "JOIN region AS r ON r.r_regionkey = n.n_regionkey) SELECT k, nm FROM w ORDER BY k, nm NULLS "
     "FIRST",
     "Results (3 rows):\n"
     "+---+-----------+\n"
     "| k | nm        |\n"
     "+---+-----------+\n"
     "| 0 |           |\n"
     "| 1 | AMERICA   |\n"
     "| 1 | ARGENTINA |\n"
     "+---+-----------+\n"},
    // f27_read_twice
    {"WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 3 UNION ALL "
     "SELECT n.n_nationkey, t.d + 1 FROM t JOIN nation AS n ON n.n_nationkey = t.k + 5) SELECT "
     "count(*) AS n, sum(a.d + b.d) AS s FROM t AS a JOIN t AS b ON a.k = b.k",
     "Results (1 rows):\n"
     "+----+----+\n"
     "| n  | s  |\n"
     "+----+----+\n"
     "| 15 | 60 |\n"
     "+----+----+\n"},
    // f27_two_ctes
    {"WITH RECURSIVE a(k) AS (SELECT n_nationkey FROM nation WHERE n_nationkey < 3 UNION ALL "
     "SELECT k + 5 FROM a WHERE k + 5 < 25), b(k, d) AS (SELECT k, 0 FROM a WHERE k < 5 UNION ALL "
     "SELECT b.k + 1, b.d + 1 FROM b JOIN a ON a.k = b.k + 1 WHERE b.d < 3) SELECT count(*) AS n, "
     "sum(k) AS sk, sum(d) AS sd FROM b",
     "Results (1 rows):\n"
     "+---+----+----+\n"
     "| n | sk | sd |\n"
     "+---+----+----+\n"
     "| 6 | 8  | 4  |\n"
     "+---+----+----+\n"},
    // f27_sorted_fetch
    {"WITH RECURSIVE p(k, r) AS (SELECT n_nationkey, n_regionkey FROM nation WHERE n_nationkey = 0 "
     "UNION ALL SELECT x.k, x.r FROM (SELECT n.n_nationkey AS k, n.n_regionkey AS r FROM p JOIN "
     "nation AS n ON n.n_regionkey = p.r AND n.n_nationkey > p.k ORDER BY n.n_nationkey LIMIT 1) "
     "AS x) SELECT k, r FROM p ORDER BY k",
     "Results (5 rows):\n"
     "+----+---+\n"
     "| k  | r |\n"
     "+----+---+\n"
     "| 0  | 0 |\n"
     "| 5  | 0 |\n"
     "| 14 | 0 |\n"
     "| 15 | 0 |\n"
     "| 16 | 0 |\n"
     "+----+---+\n"},
  }};
  expect_exact_results(cases);
  // Run once more: the temporary tables of the first runs are gone, and a CTE is computed anew.
  expect_exact_results(cases);
}

/** @brief P-CACHE: the cache counters of one client request, summed over the task managers. */
struct device_column_cache_counters {
  std::set<std::string> requests;  ///< The distinct `request=` ids of the lines.
  std::set<std::string> ranks;     ///< The distinct `rank=` values of the lines.
  std::uint64_t lines       = 0;   ///< `GQE_DEVICE_COLUMN_CACHE` lines, one per task manager.
  std::uint64_t fills       = 0;
  std::uint64_t hits        = 0;
  std::uint64_t string_hits = 0;  ///< Hits that copied a STRING column.
  std::uint64_t all_lines   = 0;  ///< Counter lines of any request, also of other queries.
  std::uint64_t bypasses    = 0;  ///< The node manager's `bypassed recursive` lines of the query.
  std::set<std::string>
    children;  ///< The query's recursive-step executions (`gqe_recursive_step`).
  std::uint64_t executions     = 0;   ///< `GQE_DEVICE_COLUMN_CACHE_EXECUTION` lines of the query.
  std::uint64_t all_executions = 0;   ///< Such lines of any execution: one per scoped execution.
  std::set<std::string> scoped;       ///< The query ids of all scoped executions.
  std::uint64_t execution_fills = 0;  ///< Fills of all scoped executions.
  std::uint64_t execution_hits  = 0;  ///< Hits of all scoped executions.

  /// Whether any count differs from `other`'s.
  [[nodiscard]] bool differs(device_column_cache_counters const& other) const
  {
    return lines != other.lines || all_lines != other.all_lines || bypasses != other.bypasses ||
           children != other.children || executions != other.executions ||
           all_executions != other.all_executions;
  }
};

/** @brief The text of `GQE_LOG_FILE` from byte `offset` on; empty without the file. */
std::string cache_log_from(std::size_t offset)
{
  auto const* path = std::getenv("GQE_LOG_FILE");
  if (path == nullptr) { return {}; }
  std::ifstream file(path, std::ios::binary);
  if (!file) { return {}; }
  file.seekg(static_cast<std::streamoff>(offset));
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

/** @brief The text after `name=` in `line`, up to the next space. */
std::string_view log_text(std::string_view line, std::string_view name)
{
  auto const key = std::string(" ") + std::string(name) + "=";
  auto const at  = line.find(key);
  if (at == std::string_view::npos) { return {}; }
  auto value     = line.substr(at + key.size());
  auto const end = value.find(' ');
  return end == std::string_view::npos ? value : value.substr(0, end);
}

/** @brief The unsigned value after `name=` in `line`, or 0. */
std::uint64_t log_field(std::string_view line, std::string_view name)
{
  auto const text     = log_text(line, name);
  std::uint64_t value = 0;
  std::from_chars(text.data(), text.data() + text.size(), value);
  return value;
}

/**
 * @brief The reply's query id that gqe-cli prints with `GQE_CLI_PRINT_QUERY_ID`
 * (`gqe_query_id_metadata: {"gqe_query_id":"<uuid>"}`), or empty.
 */
std::string reply_query_id(std::string const& output)
{
  constexpr std::string_view key = "\"gqe_query_id\":\"";
  auto const at                  = output.find(key);
  if (at == std::string::npos) { return {}; }
  auto const start = at + key.size();
  auto const end   = output.find('"', start);
  return end == std::string::npos ? std::string{} : output.substr(start, end - start);
}

/**
 * @brief The cache counters that the task managers logged after byte `offset` for the request
 * whose final execution has the query id `query_id` (the reply's query id; every line of a
 * request is logged by its final execution). The lines arrive asynchronously: waits until a line
 * arrived and none followed for 2 s, at most 60 s.
 */
device_column_cache_counters cache_counters_after(std::size_t offset, std::string const& query_id)
{
  constexpr std::string_view marker = "GQE_DEVICE_COLUMN_CACHE";
  auto const parse                  = [&] {
    device_column_cache_counters counters;
    std::istringstream text(cache_log_from(offset));
    for (std::string line; std::getline(text, line);) {
      // gqe_recursive_step:<parent>:<child>:<cte>:<iteration>:<kind>:<rows> (node manager).
      constexpr std::string_view step = "gqe_recursive_step:";
      if (auto const s = line.find(step); s != std::string::npos) {
        std::string_view rest = std::string_view(line).substr(s + step.size());
        auto const colon      = rest.find(':');
        if (colon != std::string_view::npos && rest.substr(0, colon) == query_id) {
          auto child = rest.substr(colon + 1);
          counters.children.emplace(child.substr(0, child.find(':')));
        }
        continue;
      }
      auto const at = line.find(marker);
      if (at == std::string::npos) { continue; }
      auto const fields = std::string_view(line).substr(at);
      if (fields.starts_with("GQE_DEVICE_COLUMN_CACHE_EXECUTION ")) {
        ++counters.all_executions;
        auto const execution = std::string(log_text(fields, "query"));
        counters.scoped.insert(execution);
        counters.execution_fills += log_field(fields, "fills");
        counters.execution_hits += log_field(fields, "hits");
        if (execution == query_id) { ++counters.executions; }
        continue;
      }
      if (fields.find(" bypassed recursive ") != std::string_view::npos) {
        if (log_text(fields, "query") == query_id) { ++counters.bypasses; }
        continue;
      }
      if (fields.find(" request=") == std::string_view::npos) { continue; }
      ++counters.all_lines;
      if (log_text(fields, "query") != query_id) { continue; }
      ++counters.lines;
      counters.requests.emplace(log_text(fields, "request"));
      counters.ranks.emplace(log_text(fields, "rank"));
      counters.fills += log_field(fields, "fills");
      counters.hits += log_field(fields, "hits");
      counters.string_hits += log_field(fields, "string_hits");
    }
    return counters;
  };
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  auto last           = parse();
  auto quiet_since    = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto now           = parse();
    bool const changed = now.differs(last);
    last               = std::move(now);  // Always the latest parse.
    if (changed) {
      quiet_since = std::chrono::steady_clock::now();
      continue;
    }
    if (last.lines + last.bypasses > 0 &&
        std::chrono::steady_clock::now() - quiet_since > std::chrono::seconds(2)) {
      break;
    }
  }
  return last;
}

/**
 * @brief P-CACHE: reads within one client query share device columns (the task managers'
 * request-scoped device column cache, on by default), and the results stay exact. One plan scans
 * orders three times and string columns are scanned three times. Several read nodes of one plan
 * prove their repeat, so their first read fills and the later ones hit. A recursive CTE reads
 * orders in its static term and in each of its eight iterations, each its own execution on the
 * task managers: a recursive request bypasses the cache (CP2), so it must log no cache counters
 * at all, only the node manager's `bypassed recursive` line, and return the cache-off result.
 *
 * Each non-recursive request must fill and hit, as the task managers' per-request
 * `GQE_DEVICE_COLUMN_CACHE` log lines report (the ctest entry sets `GQE_LOG_FILE`). The lines are
 * bound to the request by the reply's query id: one line per task manager, all of one request, and
 * the string case must hit a STRING column. The second run is a new set of requests, which must
 * start cold: they fill exactly as many columns as the first run did, which they could not if an
 * entry of an earlier request had survived it. Expected rows from DuckDB 1.5.6 over
 * gqex_tpch_sf0.01 (test/resource/gqex_tpch_sf0.01/p_cache_device_columns_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, SharesDeviceColumnsWithinARequest)
{
  ASSERT_NE(std::getenv("GQE_LOG_FILE"), nullptr)
    << "GQE_LOG_FILE is required: the test reads the task managers' cache counters from it";
  constexpr std::array<exact_case, 3> cases{{
    // pcache_three_scans
    {"SELECT count(*) AS n, sum(o1.o_orderkey) AS sk, sum(o2.o_custkey) AS sc, min(o3.o_orderdate) "
     "AS md FROM orders AS o1 JOIN orders AS o2 ON o1.o_orderkey = o2.o_orderkey JOIN orders AS o3 "
     "ON o3.o_orderkey = o2.o_orderkey WHERE o3.o_orderpriority <> '5-LOW'",
     "Results (1 rows):\n"
     "+-------+-----------+---------+------------+\n"
     "| n     | sk        | sc      | md         |\n"
     "+-------+-----------+---------+------------+\n"
     "| 12050 | 361479635 | 9082653 | 1992-01-01 |\n"
     "+-------+-----------+---------+------------+\n"},
    // pcache_strings_thrice
    {"SELECT count(*) AS n, min(c1.c_name) AS lo, max(c2.c_name) AS hi, sum(c2.c_nationkey) AS sn, "
     "min(c3.c_name) AS l3 FROM customer AS c1 JOIN customer AS c2 ON c1.c_custkey = c2.c_custkey "
     "JOIN customer AS c3 ON c3.c_custkey = c2.c_custkey WHERE c1.c_name <> c2.c_address",
     "Results (1 rows):\n"
     "+------+--------------------+--------------------+-------+--------------------+\n"
     "| n    | lo                 | hi                 | sn    | l3                 |\n"
     "+------+--------------------+--------------------+-------+--------------------+\n"
     "| 1500 | Customer#000000001 | Customer#000001500 | 17784 | Customer#000000001 |\n"
     "+------+--------------------+--------------------+-------+--------------------+\n"},
    // pcache_recursive_iterations
    {"WITH RECURSIVE t(k, d) AS (SELECT o_orderkey, 0 FROM orders WHERE o_orderkey < 10 UNION ALL "
     "SELECT o.o_orderkey, t.d + 1 FROM t JOIN orders AS o ON o.o_orderkey = t.k + 32 WHERE t.d < "
     "7) SELECT count(*) AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t",
     "Results (1 rows):\n"
     "+----+------+-----+----+\n"
     "| n  | sk   | sd  | md |\n"
     "+----+------+-----+----+\n"
     "| 56 | 6496 | 196 | 7  |\n"
     "+----+------+-----+----+\n"},
  }};
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  // gqe-cli prints the reply's query id, which binds the log lines to the request.
  struct print_query_id {
    print_query_id() { setenv("GQE_CLI_PRINT_QUERY_ID", "1", /*overwrite=*/1); }
    ~print_query_id() { unsetenv("GQE_CLI_PRINT_QUERY_ID"); }
    print_query_id(print_query_id const&)            = delete;
    print_query_id& operator=(print_query_id const&) = delete;
  } const query_ids;
  std::array<device_column_cache_counters, cases.size()> first_run{};
  for (int run = 0; run < 2; ++run) {
    for (std::size_t i = 0; i < cases.size(); ++i) {
      auto const& query        = cases[i];
      auto const offset        = cache_log_from(0).size();
      auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
      EXPECT_EQ(exit_code, 0) << "Query failed: " << query.sql << "\nOutput:\n" << output;
      if (exit_code != 0) { continue; }
      EXPECT_NE(output.find(query.expected), std::string::npos)
        << "Expected:\n"
        << query.expected << "for: " << query.sql << "\nOutput:\n"
        << output;
      auto const query_id = reply_query_id(output);
      ASSERT_FALSE(query_id.empty()) << "No reply query id for: " << query.sql << "\n" << output;
      auto const counters = cache_counters_after(offset, query_id);
      if (query.sql.starts_with("WITH RECURSIVE")) {
        // Bypassed: no execution of the request, neither the final plan nor any of its linked
        // recursive-step children, had a cache scope, so none logged counters or a scoped
        // execution, and none filled or hit.
        EXPECT_EQ(counters.bypasses, 1U) << "run " << run << ": " << query.sql;
        EXPECT_FALSE(counters.children.empty()) << "No linked recursive steps: " << query.sql;
        for (auto const& child : counters.children) {
          EXPECT_FALSE(counters.scoped.contains(child)) << "A child had a cache scope: " << child;
        }
        EXPECT_EQ(counters.all_executions, 0U) << "run " << run << ": " << query.sql;
        EXPECT_EQ(counters.execution_fills + counters.execution_hits, 0U) << query.sql;
        EXPECT_EQ(counters.all_lines, 0U) << "run " << run << ": " << query.sql;
        continue;
      }
      EXPECT_EQ(counters.bypasses, 0U) << query.sql;
      EXPECT_GT(counters.lines, 0U) << "No cache counters logged for: " << query.sql;
      // The per-execution signal works: the scoped final execution logged it on every rank.
      EXPECT_EQ(counters.executions, counters.lines) << query.sql;
      // One client request, one line per task manager.
      EXPECT_EQ(counters.requests.size(), 1U) << query.sql;
      EXPECT_EQ(counters.ranks.size(), counters.lines) << query.sql;
      EXPECT_GT(counters.fills, 0U) << "run " << run << ": " << query.sql;
      EXPECT_GT(counters.hits, 0U) << "run " << run << ": " << query.sql;
      if (cases[i].sql.find("customer") != std::string_view::npos) {
        // c_name is the only string column that several scans read (c_address is read once).
        EXPECT_GT(counters.string_hits, 0U) << "run " << run << ": the string column never hit";
      }
      if (run == 0) {
        first_run[i] = counters;
      } else {
        // A new request, which starts cold: a surviving entry would turn a fill into a hit.
        EXPECT_NE(counters.requests, first_run[i].requests) << query.sql;
        EXPECT_EQ(counters.fills, first_run[i].fills) << query.sql;
      }
    }
  }
}

/** @brief CP5a: the node manager's recursive-CTE log lines of one request. */
struct recursive_request_log {
  /// One `gqe_recursive_step:<parent>:<child>:<cte>:<k>:<kind>:<rows>` line.
  struct step {
    std::string child;
    std::string cte;
    std::uint64_t k = 0;
    std::string kind;
    std::uint64_t rows = 0;
  };
  /// One `gqe_recursive_invariant:<parent>:<child>:<key>:<cte>:<k>:<rows>:<bytes>:<reads>` line.
  struct invariant {
    std::string child;
    std::string key;
    std::string cte;
    std::uint64_t k     = 0;
    std::uint64_t rows  = 0;
    std::uint64_t bytes = 0;
    std::uint64_t reads = 0;
  };
  /// One `gqe_recursive_invariant_fallback:<parent>:<child|none>:<key>:<cte>:<k>:<reason>:<bytes>`.
  struct fallback {
    std::string child;
    std::string key;
    std::string cte;
    std::uint64_t k = 0;
    std::string reason;
    std::uint64_t bytes = 0;
  };
  std::vector<step> steps;
  std::vector<invariant> invariants;
  std::vector<fallback> fallbacks;
  std::size_t malformed = 0;  ///< Lines of the request with another number of fields.

  /// The `term` steps of `cte` with iteration `k`.
  [[nodiscard]] std::size_t terms(std::string_view cte, std::uint64_t k) const
  {
    return static_cast<std::size_t>(std::ranges::count_if(
      steps, [&](step const& s) { return s.kind == "term" && s.cte == cte && s.k == k; }));
  }

  /// The recursive term parses of `cte`: its `term` steps after the static term.
  [[nodiscard]] std::size_t term_parses(std::string_view cte) const
  {
    return static_cast<std::size_t>(std::ranges::count_if(
      steps, [&](step const& s) { return s.kind == "term" && s.cte == cte && s.k > 0; }));
  }

  /// The most static-term (`k = 0`) computations of any one CTE.
  [[nodiscard]] std::size_t max_static_terms() const
  {
    std::size_t most = 0;
    for (auto const& s : steps) {
      most = std::max(most, terms(s.cte, 0));
    }
    return most;
  }

  /// Per CTE, sorted: its static-term computations (`k = 0`) and its recursive-term parses.
  [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> term_counts() const
  {
    std::set<std::string> ctes;
    for (auto const& s : steps) {
      ctes.insert(s.cte);
    }
    std::vector<std::pair<std::size_t, std::size_t>> counts;
    for (auto const& cte : ctes) {
      counts.emplace_back(terms(cte, 0), term_parses(cte));
    }
    std::ranges::sort(counts);
    return counts;
  }
};

/** @brief The `:`-separated fields of `text`. */
std::vector<std::string> colon_fields(std::string_view text)
{
  std::vector<std::string> fields;
  for (std::size_t at = 0;;) {
    auto const end = text.find(':', at);
    fields.emplace_back(text.substr(at, end == std::string_view::npos ? text.npos : end - at));
    if (end == std::string_view::npos) { break; }
    at = end + 1;
  }
  return fields;
}

/** @brief The unsigned decimal `text`, or 0. */
std::uint64_t log_number(std::string_view text)
{
  std::uint64_t value = 0;
  std::from_chars(text.data(), text.data() + text.size(), value);
  return value;
}

/**
 * @brief The recursive-CTE lines that the node manager logged after byte `offset` for the request
 * whose final execution is `query_id`. The node manager logs them before it replies; the file may
 * lag: waits until a step line arrived and nothing changed for 1 s, at most 30 s.
 */
recursive_request_log recursive_log_after(std::size_t offset, std::string const& query_id)
{
  auto const parse = [&] {
    recursive_request_log got;
    std::istringstream text(cache_log_from(offset));
    for (std::string line; std::getline(text, line);) {
      for (std::string_view const marker : {"gqe_recursive_step:",
                                            "gqe_recursive_invariant:",
                                            "gqe_recursive_invariant_fallback:"}) {
        auto const at = line.find(marker);
        if (at == std::string::npos) { continue; }
        auto rest = std::string_view(line).substr(at + marker.size());
        if (auto const end = rest.find_first_of(" \r"); end != std::string_view::npos) {
          rest = rest.substr(0, end);
        }
        auto const f = colon_fields(rest);
        if (f.empty() || f[0] != query_id) { break; }
        if (marker == "gqe_recursive_step:" && f.size() == 6) {
          got.steps.push_back({f[1], f[2], log_number(f[3]), f[4], log_number(f[5])});
        } else if (marker == "gqe_recursive_invariant:" && f.size() == 8) {
          got.invariants.push_back({f[1],
                                    f[2],
                                    f[3],
                                    log_number(f[4]),
                                    log_number(f[5]),
                                    log_number(f[6]),
                                    log_number(f[7])});
        } else if (marker == "gqe_recursive_invariant_fallback:" && f.size() == 7) {
          got.fallbacks.push_back({f[1], f[2], f[3], log_number(f[4]), f[5], log_number(f[6])});
        } else {
          ++got.malformed;
        }
        break;
      }
    }
    return got;
  };
  auto const size_of = [](recursive_request_log const& got) {
    return got.steps.size() + got.invariants.size() + got.fallbacks.size() + got.malformed;
  };
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  auto last           = parse();
  auto quiet_since    = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto now = parse();
    if (size_of(now) != size_of(last)) {
      last        = std::move(now);
      quiet_since = std::chrono::steady_clock::now();
      continue;
    }
    last = std::move(now);
    if (!last.steps.empty() &&
        std::chrono::steady_clock::now() - quiet_since > std::chrono::seconds(1)) {
      break;
    }
  }
  return last;
}

/// CP5a: the recursive CTEs over subplans that read no work table, with the expected rows from
/// DuckDB 1.5.6 over gqex_tpch_sf0.01 (test/resource/gqex_tpch_sf0.01/
/// cp5a_recursive_invariant_duckdb.py).
constexpr exact_case cp5a_invariant_twice{
  "WITH RECURSIVE inv(rk, c) AS (SELECT n.n_regionkey, count(*) FROM nation AS n JOIN region "
  "AS r ON r.r_regionkey = n.n_regionkey GROUP BY n.n_regionkey), t(k, r, d) AS (SELECT "
  "n_nationkey, n_regionkey, 0 FROM nation WHERE n_nationkey < 3 UNION ALL SELECT t.k + a.c + "
  "b.c, b.rk, t.d + 1 FROM t JOIN inv AS a ON a.rk = t.r JOIN inv AS b ON b.rk = a.rk WHERE "
  "t.d < 6) SELECT count(*) AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t",
  "Results (1 rows):\n"
  "+----+-----+----+----+\n"
  "| n  | sk  | sd | md |\n"
  "+----+-----+----+----+\n"
  "| 21 | 651 | 63 | 6  |\n"
  "+----+-----+----+----+\n"};

constexpr exact_case cp5a_variant_aggregate{
  "WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 3 UNION "
  "ALL SELECT t.k + m.mk, t.d + 1 FROM t CROSS JOIN (SELECT max(k) AS mk FROM t) AS m WHERE "
  "t.d < 4) SELECT count(*) AS n, sum(k) AS sk, max(k) AS mk, max(d) AS md FROM t",
  "Results (1 rows):\n"
  "+----+-----+----+----+\n"
  "| n  | sk  | mk | md |\n"
  "+----+-----+----+----+\n"
  "| 15 | 171 | 32 | 4  |\n"
  "+----+-----+----+----+\n"};

constexpr exact_case cp5a_nested_invariant{
  "WITH RECURSIVE ch(k) AS (SELECT n_nationkey FROM nation WHERE n_nationkey < 2 UNION ALL "
  "SELECT k + 5 FROM ch WHERE k + 5 < 25), t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE "
  "n_nationkey < 3 UNION ALL SELECT ch.k, t.d + 1 FROM t JOIN ch ON ch.k = t.k + 5) SELECT "
  "count(*) AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t",
  "Results (1 rows):\n"
  "+----+-----+----+----+\n"
  "| n  | sk  | sd | md |\n"
  "+----+-----+----+----+\n"
  "| 11 | 107 | 20 | 4  |\n"
  "+----+-----+----+----+\n"};

constexpr exact_case cp5a_union_distinct{
  "WITH RECURSIVE e(s, d) AS (SELECT n.n_nationkey, m.n_nationkey FROM nation AS n JOIN nation "
  "AS m ON m.n_regionkey = n.n_regionkey AND m.n_nationkey > n.n_nationkey), r(k) AS (SELECT "
  "n_nationkey FROM nation WHERE n_nationkey < 2 UNION SELECT e.d FROM r JOIN e ON e.s = r.k) "
  "SELECT count(*) AS n, sum(k) AS sk, min(k) AS lo, max(k) AS hi FROM r",
  "Results (1 rows):\n"
  "+----+----+----+----+\n"
  "| n  | sk | lo | hi |\n"
  "+----+----+----+----+\n"
  "| 10 | 97 | 0  | 24 |\n"
  "+----+----+----+----+\n"};

constexpr exact_case cp5a_nested_variant{
  "WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 2 UNION "
  "ALL SELECT u.k, u.d FROM (WITH RECURSIVE u(k, d) AS (SELECT k + 5, d + 1 FROM t WHERE d < 3 "
  "UNION ALL SELECT u.k + 1, u.d FROM u WHERE u.k < 3 * u.d + 5) SELECT k, d FROM u) AS u) "
  "SELECT count(*) AS n, sum(k) AS sk, sum(d) AS sd FROM t",
  "Results (1 rows):\n"
  "+----+-----+----+\n"
  "| n  | sk  | sd |\n"
  "+----+-----+----+\n"
  "| 25 | 274 | 47 |\n"
  "+----+-----+----+\n"};

/// CP5a: the expected log of a request in a mode of `GQE_RECURSIVE_INVARIANT_MAX_BYTES`.
enum class cp5a_mode { hoist, disabled, too_large };

/**
 * @brief The mode that the ctest entry selects: unset or `4294967296` (the default bound, the
 * semantics entry) hoists, `0` turns hoisting off, `1` makes every computed subplan too large.
 */
std::optional<cp5a_mode> cp5a_mode_of_environment()
{
  auto const* const max_bytes = std::getenv("GQE_RECURSIVE_INVARIANT_MAX_BYTES");
  if (max_bytes == nullptr || std::string_view(max_bytes) == "4294967296") {
    return cp5a_mode::hoist;
  }
  if (std::string_view(max_bytes) == "0") { return cp5a_mode::disabled; }
  if (std::string_view(max_bytes) == "1") { return cp5a_mode::too_large; }
  return std::nullopt;
}

/**
 * @brief CP5a: a subplan of a recursive term that reads no work table (of this or an enclosing
 * recursive CTE) is computed once per request into a temporary table, which every later
 * occurrence reads, in this iteration and all later ones; a subplan that reads a work table is
 * still computed in every iteration. Results stay exact (see the cases above).
 *
 * The node manager logs one `gqe_recursive_invariant` line per computed subplan (the ctest entry
 * sets `GQE_LOG_FILE`), bound to the request by the reply's query id: its own execution (not one
 * of the CTE's steps), its rows, its retained shared-memory bytes, and the number of occurrences
 * that read it. Every CTE's static-term computations and recursive-term parses are checked
 * exactly, per mode. With `GQE_RECURSIVE_INVARIANT_MAX_BYTES` `0` (hoisting off) or `1` (every
 * computed subplan too large; the fallback entries), each subplan logs one
 * `gqe_recursive_invariant_fallback` line (`disabled`, or `bytes` with the dropped execution) and
 * is computed in every iteration, as before, with the same results. Every case runs twice: each
 * request computes its subplans anew. A failed check does not stop the other cases.
 */
TEST_F(QepFlightSqlTpchTest, HoistsRecursiveInvariantSubplans)
{
  ASSERT_NE(std::getenv("GQE_LOG_FILE"), nullptr)
    << "GQE_LOG_FILE is required: the test reads the node manager's recursive-CTE lines from it";
  auto const mode_or = cp5a_mode_of_environment();
  ASSERT_TRUE(mode_or.has_value()) << "GQE_RECURSIVE_INVARIANT_MAX_BYTES must be unset, "
                                      "4294967296, 0 or 1";
  auto const expected_mode = *mode_or;
  using term_counts_type   = std::vector<std::pair<std::size_t, std::size_t>>;
  struct hoist_case {
    exact_case query;
    std::size_t subplans;  ///< Distinct subplans that read no work table (0 or 1).
    std::uint64_t copies;  ///< Their occurrences per parse of the recursive term.
    std::uint64_t rows;    ///< Their rows.
    /// Per CTE, sorted: static-term computations and recursive-term parses, by mode.
    term_counts_type hoisted;
    term_counts_type disabled;
    term_counts_type too_large;
  };
  // The parses of a CTE include the last one, which finds no new row. cp5a_nested_invariant: the
  // nested CTE ch (1 static term, 5 parses) is computed once when hoisted; inline, in each of the
  // 5 iterations of t; after the `bytes` fallback, once more for the dropped table. Its
  // cp5a_nested_variant: u reads t's work table, so it is computed in each of t's 4 iterations
  // (4 + 2 + 1 + 0 parses).
  std::array<hoist_case, 5> const cases{{
    {cp5a_invariant_twice, 1, 2, 5, {{1, 7}}, {{1, 7}}, {{1, 7}}},
    {cp5a_variant_aggregate, 0, 0, 0, {{1, 5}}, {{1, 5}}, {{1, 5}}},
    {cp5a_nested_invariant, 1, 1, 10, {{1, 5}, {1, 5}}, {{1, 5}, {5, 25}}, {{1, 5}, {6, 30}}},
    {cp5a_union_distinct, 1, 1, 50, {{1, 2}}, {{1, 2}}, {{1, 2}}},
    {cp5a_nested_variant, 0, 0, 0, {{1, 4}, {4, 7}}, {{1, 4}, {4, 7}}, {{1, 4}, {4, 7}}},
  }};
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  // gqe-cli prints the reply's query id, which binds the log lines to the request.
  struct print_query_id {
    print_query_id() { setenv("GQE_CLI_PRINT_QUERY_ID", "1", /*overwrite=*/1); }
    ~print_query_id() { unsetenv("GQE_CLI_PRINT_QUERY_ID"); }
    print_query_id(print_query_id const&)            = delete;
    print_query_id& operator=(print_query_id const&) = delete;
  } const query_ids;
  std::array<std::string, cases.size()> first_children{};
  for (int run = 0; run < 2; ++run) {
    for (std::size_t i = 0; i < cases.size(); ++i) {
      auto const& c            = cases[i];
      auto const& query        = c.query;
      auto const offset        = cache_log_from(0).size();
      auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
      EXPECT_EQ(exit_code, 0) << "Query failed: " << query.sql << "\nOutput:\n" << output;
      if (exit_code != 0) { continue; }
      EXPECT_NE(output.find(query.expected), std::string::npos)
        << "Expected:\n"
        << query.expected << "for: " << query.sql << "\nOutput:\n"
        << output;
      auto const query_id = reply_query_id(output);
      EXPECT_FALSE(query_id.empty()) << "No reply query id for: " << query.sql << "\n" << output;
      if (query_id.empty()) { continue; }
      auto const got = recursive_log_after(offset, query_id);
      auto const at  = std::format("run {}: {}", run, query.sql);
      EXPECT_FALSE(got.steps.empty()) << "No recursive steps logged for " << at;
      if (got.steps.empty()) { continue; }
      EXPECT_EQ(got.malformed, 0U) << at;
      auto const& counts = expected_mode == cp5a_mode::hoist      ? c.hoisted
                           : expected_mode == cp5a_mode::disabled ? c.disabled
                                                                  : c.too_large;
      EXPECT_EQ(got.term_counts(), counts) << at;
      std::set<std::string> step_children;
      for (auto const& s : got.steps) {
        step_children.insert(s.child);
      }
      if (c.subplans == 0) {
        // Every subplan of the recursive term reads a work table: nothing is hoisted, nothing
        // falls back.
        EXPECT_TRUE(got.invariants.empty()) << at;
        EXPECT_TRUE(got.fallbacks.empty()) << at;
        continue;
      }
      if (expected_mode == cp5a_mode::hoist) {
        EXPECT_TRUE(got.fallbacks.empty()) << at;
        EXPECT_EQ(got.invariants.size(), c.subplans) << at;
        if (got.invariants.size() != c.subplans) { continue; }
        auto const& inv = got.invariants.front();
        EXPECT_EQ(inv.key.size(), 16U) << at;
        EXPECT_EQ(inv.rows, c.rows) << at;
        EXPECT_GT(inv.bytes, 0U) << at;
        EXPECT_LE(inv.bytes, std::uint64_t{4} << 30) << at;
        // Read by every occurrence of every parse of the recursive term that met it.
        EXPECT_EQ(inv.k, 1U) << at;
        EXPECT_EQ(inv.reads, c.copies * got.term_parses(inv.cte)) << at;
        EXPECT_GE(got.term_parses(inv.cte), 2U) << "A loop of one parse proves no reuse: " << at;
        // Its own execution, not a step of any CTE.
        EXPECT_FALSE(step_children.contains(inv.child)) << at;
        // A new request computes it anew.
        if (run == 0) {
          first_children[i] = inv.child;
        } else {
          EXPECT_NE(inv.child, first_children[i]) << at;
        }
        continue;
      }
      // Fallback: no subplan is kept, each logs one fallback and is computed in every iteration.
      EXPECT_TRUE(got.invariants.empty()) << at;
      EXPECT_EQ(got.fallbacks.size(), c.subplans) << at;
      if (got.fallbacks.size() != c.subplans) { continue; }
      auto const& fb = got.fallbacks.front();
      EXPECT_EQ(fb.key.size(), 16U) << at;
      EXPECT_EQ(fb.k, 1U) << at;
      if (expected_mode == cp5a_mode::disabled) {
        EXPECT_EQ(fb.reason, "disabled") << at;
        EXPECT_EQ(fb.child, "none") << at;
        EXPECT_EQ(fb.bytes, 0U) << at;
      } else {
        EXPECT_EQ(fb.reason, "bytes") << at;
        EXPECT_NE(fb.child, "none") << at;
        EXPECT_FALSE(step_children.contains(fb.child)) << at;
        EXPECT_GT(fb.bytes, 1U) << at;
      }
    }
  }
}

/**
 * @brief CP5a: the bound counts the retained shared-memory bytes of a kept subplan (row groups,
 * null masks, zone maps, table structures), not only its column payload, and a kept subplan
 * never retains more than the bound. cp5a_invariant_twice keeps 5 rows of two integer columns: a
 * payload of at most 80 bytes. Under the default bound it is kept with its retained bytes R; a
 * bound of 80 bytes (enough for the payload alone), of R / 2 and of R - 1 drops it (`bytes`),
 * with the same results; a bound of 2 R keeps it. Every kept subplan retains at most the bound,
 * every dropped one more. Run in the semantics entry only (the default bound).
 */
TEST_F(QepFlightSqlTpchTest, BoundsRecursiveInvariantsByRetainedBytes)
{
  ASSERT_NE(std::getenv("GQE_LOG_FILE"), nullptr)
    << "GQE_LOG_FILE is required: the test reads the node manager's recursive-CTE lines from it";
  ASSERT_EQ(cp5a_mode_of_environment(), cp5a_mode::hoist)
    << "Runs under the default bound (the semantics entry)";
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct print_query_id {
    print_query_id() { setenv("GQE_CLI_PRINT_QUERY_ID", "1", /*overwrite=*/1); }
    ~print_query_id() { unsetenv("GQE_CLI_PRINT_QUERY_ID"); }
    print_query_id(print_query_id const&)            = delete;
    print_query_id& operator=(print_query_id const&) = delete;
  } const query_ids;
  auto const& query = cp5a_invariant_twice;
  // Runs the query; the request's log, or nothing after a failed check.
  auto const run = [&](std::string const& at) -> std::optional<recursive_request_log> {
    auto const offset        = cache_log_from(0).size();
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_EQ(exit_code, 0) << at << "\nOutput:\n" << output;
    if (exit_code != 0) { return std::nullopt; }
    EXPECT_NE(output.find(query.expected), std::string::npos)
      << at << "\nExpected:\n"
      << query.expected << "Output:\n"
      << output;
    auto const query_id = reply_query_id(output);
    EXPECT_FALSE(query_id.empty()) << at << "\n" << output;
    if (query_id.empty()) { return std::nullopt; }
    auto got = recursive_log_after(offset, query_id);
    EXPECT_FALSE(got.steps.empty()) << at;
    EXPECT_EQ(got.malformed, 0U) << at;
    EXPECT_EQ(got.invariants.size() + got.fallbacks.size(), 1U) << at;
    if (got.steps.empty() || got.invariants.size() + got.fallbacks.size() != 1) {
      return std::nullopt;
    }
    return got;
  };

  auto const unbounded = run("default bound");
  ASSERT_TRUE(unbounded.has_value());
  ASSERT_EQ(unbounded->invariants.size(), 1U) << "Not kept under the default bound";
  auto const retained = unbounded->invariants.front().bytes;
  constexpr std::uint64_t payload_at_most = 5 * 2 * 8;
  EXPECT_GT(retained, payload_at_most) << "The retained bytes count only the column payload";

  struct bound_case {
    std::uint64_t bound;
    std::optional<bool> is_kept;  ///< Whether it must be kept; either way at the very boundary.
  };
  std::array<bound_case, 4> const bounds{{{payload_at_most, false},
                                          {retained / 2, false},
                                          {retained - 1, std::nullopt},
                                          {2 * retained, true}}};
  for (auto const& [bound, is_kept] : bounds) {
    auto const at = std::format("bound {} (retained {} under the default bound)", bound, retained);
    scoped_session_option const option(
      g_config.client_bin, g_server.port(), "recursive_invariant_max_bytes", std::to_string(bound));
    EXPECT_TRUE(option.is_set()) << at << ": " << option.error_output();
    if (!option.is_set()) { continue; }
    auto const got = run(at);
    if (!got) { continue; }
    for (auto const& inv : got->invariants) {
      EXPECT_LE(inv.bytes, bound) << at;
      EXPECT_GT(inv.bytes, payload_at_most) << at;
    }
    for (auto const& fb : got->fallbacks) {
      EXPECT_EQ(fb.reason, "bytes") << at;
      EXPECT_GT(fb.bytes, bound) << at;
      EXPECT_NE(fb.child, "none") << at;
    }
    if (is_kept) { EXPECT_EQ(got->invariants.size(), *is_kept ? 1U : 0U) << at; }
  }
  // The bound is restored: kept again.
  auto const restored = run("restored bound");
  ASSERT_TRUE(restored.has_value());
  EXPECT_EQ(restored->invariants.size(), 1U);
}

/**
 * @brief F27: a LIMIT without ORDER BY inside a recursive term is refused while planning: gqe-cli
 * may inline a CTE that the recursive term reads several times, and the evaluations could keep
 * different rows.
 */
TEST_F(QepFlightSqlTpchTest, RejectsRecursiveCtesOutsideTheScope)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 1> cases{{
    // f27_limit_unsorted
    {"WITH RECURSIVE p(k, r) AS (SELECT n_nationkey, n_regionkey FROM nation WHERE n_nationkey = 0 "
     "UNION ALL SELECT x.k, x.r FROM (SELECT n.n_nationkey AS k, n.n_regionkey AS r FROM p JOIN "
     "nation AS n ON n.n_regionkey = p.r AND n.n_nationkey > p.k LIMIT 1) AS x) SELECT k, r FROM p "
     "ORDER BY k",
     "a LIMIT without ORDER BY inside a recursive CTE"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}

/**
 * F43e (MLFE uc06, `MAX(date) FILTER (WHERE failure = 1) OVER (PARTITION BY serial_number,
 * model)`): a MIN or MAX window FILTER is the argument `CASE WHEN p THEN x END` (gqe-cli
 * window_filter.rs; the Substrait producer drops a FILTER), and MIN/MAX windows of a DATE are a
 * grouped MIN/MAX joined back on the partition keys. Partitions without a passing row are NULL.
 * The expected tables come from f43e_window_filters_duckdb.py (DuckDB 1.5.6, equal at 1, 4 and 16
 * threads).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesMinMaxWindowFilters)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 2> cases{{
    // max_filter
    {"SELECT o_orderkey, o_orderstatus, o_orderpriority, o_orderdate, MAX(o_orderdate) FILTER "
     "(WHERE c_nationkey = 3) OVER (PARTITION BY o_orderstatus, o_orderpriority) AS m FROM orders "
     "JOIN customer ON o_custkey = c_custkey WHERE o_custkey IN (1, 5, 26) ORDER BY o_orderkey",
     "Results (21 rows):\n"
     "+------------+---------------+-----------------+-------------+------------+\n"
     "| o_orderkey | o_orderstatus | o_orderpriority | o_orderdate | m          |\n"
     "+------------+---------------+-----------------+-------------+------------+\n"
     "| 865        | F             | 3-MEDIUM        | 1993-05-04  | 1992-05-09 |\n"
     "| 4451       | F             | 1-URGENT        | 1994-10-01  | 1992-08-05 |\n"
     "| 7141       | O             | 5-LOW           | 1996-07-19  | 1996-07-19 |\n"
     "| 8260       | F             | 2-HIGH          | 1993-05-09  | 1993-05-09 |\n"
     "| 9154       | O             | 4-NOT SPECIFIED | 1997-06-23  |            |\n"
     "| 10149      | F             | 2-HIGH          | 1994-09-24  | 1993-05-09 |\n"
     "| 11682      | F             | 5-LOW           | 1993-07-05  | 1993-07-05 |\n"
     "| 11746      | O             | 3-MEDIUM        | 1998-04-29  | 1998-04-29 |\n"
     "| 14308      | O             | 3-MEDIUM        | 1997-08-11  | 1998-04-29 |\n"
     "| 14656      | O             | 2-HIGH          | 1997-11-18  |            |\n"
     "| 18725      | F             | 2-HIGH          | 1992-11-22  | 1993-05-09 |\n"
     "| 24322      | O             | 1-URGENT        | 1997-01-29  |            |\n"
     "| 31653      | F             | 2-HIGH          | 1993-06-05  | 1993-05-09 |\n"
     "| 34019      | O             | 5-LOW           | 1998-03-29  | 1996-07-19 |\n"
     "| 36422      | O             | 3-MEDIUM        | 1997-03-04  | 1998-04-29 |\n"
     "| 43879      | F             | 2-HIGH          | 1993-08-13  | 1993-05-09 |\n"
     "| 44129      | O             | 3-MEDIUM        | 1998-03-14  | 1998-04-29 |\n"
     "| 52263      | F             | 4-NOT SPECIFIED | 1994-05-08  |            |\n"
     "| 52673      | F             | 3-MEDIUM        | 1992-05-09  | 1992-05-09 |\n"
     "| 53283      | O             | 2-HIGH          | 1995-10-29  |            |\n"
     "| 54886      | F             | 1-URGENT        | 1992-08-05  | 1992-08-05 |\n"
     "+------------+---------------+-----------------+-------------+------------+\n"},
    // min_case_plain
    {"SELECT o_orderkey, MIN(o_orderdate) FILTER (WHERE c_nationkey <> 3) OVER (PARTITION BY "
     "o_orderstatus) AS a, MIN(o_custkey) FILTER (WHERE c_nationkey = 22) OVER (PARTITION BY "
     "o_orderpriority) AS b, MAX(CASE WHEN c_nationkey = 15 THEN o_orderdate END) OVER (PARTITION "
     "BY o_orderstatus) AS c, MAX(o_orderdate) OVER (PARTITION BY c_name) AS d FROM orders JOIN "
     "customer ON o_custkey = c_custkey WHERE o_custkey IN (1, 5, 26) ORDER BY o_orderkey",
     "Results (21 rows):\n"
     "+------------+------------+----+------------+------------+\n"
     "| o_orderkey | a          | b  | c          | d          |\n"
     "+------------+------------+----+------------+------------+\n"
     "| 865        | 1993-05-04 | 26 | 1994-05-08 | 1994-10-01 |\n"
     "| 4451       | 1993-05-04 | 26 | 1994-05-08 | 1994-10-01 |\n"
     "| 7141       | 1995-10-29 |    | 1998-03-29 | 1998-04-29 |\n"
     "| 8260       | 1993-05-04 | 26 | 1994-05-08 | 1998-04-29 |\n"
     "| 9154       | 1995-10-29 |    | 1998-03-29 | 1998-03-29 |\n"
     "| 10149      | 1993-05-04 | 26 | 1994-05-08 | 1994-10-01 |\n"
     "| 11682      | 1993-05-04 |    | 1994-05-08 | 1998-04-29 |\n"
     "| 11746      | 1995-10-29 | 26 | 1998-03-29 | 1998-04-29 |\n"
     "| 14308      | 1995-10-29 | 26 | 1998-03-29 | 1998-04-29 |\n"
     "| 14656      | 1995-10-29 | 26 | 1998-03-29 | 1998-03-29 |\n"
     "| 18725      | 1993-05-04 | 26 | 1994-05-08 | 1998-04-29 |\n"
     "| 24322      | 1995-10-29 | 26 | 1998-03-29 | 1998-03-29 |\n"
     "| 31653      | 1993-05-04 | 26 | 1994-05-08 | 1998-03-29 |\n"
     "| 34019      | 1995-10-29 |    | 1998-03-29 | 1998-03-29 |\n"
     "| 36422      | 1995-10-29 | 26 | 1998-03-29 | 1998-03-29 |\n"
     "| 43879      | 1993-05-04 | 26 | 1994-05-08 | 1998-03-29 |\n"
     "| 44129      | 1995-10-29 | 26 | 1998-03-29 | 1998-04-29 |\n"
     "| 52263      | 1993-05-04 |    | 1994-05-08 | 1998-03-29 |\n"
     "| 52673      | 1993-05-04 | 26 | 1994-05-08 | 1998-04-29 |\n"
     "| 53283      | 1995-10-29 | 26 | 1998-03-29 | 1998-03-29 |\n"
     "| 54886      | 1993-05-04 | 26 | 1994-05-08 | 1998-04-29 |\n"
     "+------------+------------+----+------------+------------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F43e: a FILTER of another window function (SUM, COUNT) keeps the base refusal, and a MIN/MAX
 * FILTER whose predicate is outside the verified grammar (a DECIMAL comparison) is refused.
 */
TEST_F(QepFlightSqlTpchTest, RejectsWindowFiltersOutsideMinMax)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::array<rejected_case, 3> cases{{
    {"SELECT SUM(o_custkey) FILTER (WHERE o_shippriority = 0) OVER (PARTITION BY o_orderstatus) "
     "AS s FROM orders",
     "FILTER in window function sum"},
    {"SELECT COUNT(o_custkey) FILTER (WHERE o_shippriority = 0) OVER (PARTITION BY "
     "o_orderstatus) AS s FROM orders",
     "FILTER in window function count"},
    {"SELECT MAX(o_orderdate) FILTER (WHERE o_totalprice > 1000) OVER (PARTITION BY "
     "o_orderstatus) AS s FROM orders",
     "the predicate"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), std::string(sql));
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * F43e (MLFE uc06, `MAX(date) FILTER (...) OVER (...) - date AS ttf_int`): DuckDB's DATE - DATE is
 * the BIGINT difference of the day numbers. gqe-cli plans it as gqe_date_diff_days (DataFusion's
 * Duration failed a comparison with an integer, and gqe-cli refused it), which GQE computes as the
 * INT64 difference of the INT32 day numbers. The cases subtract a DATE literal and a column, two
 * columns, in WHERE, SUM and MIN, and uc06's shape. The expected tables come from
 * f43e_date_diff_duckdb.py (DuckDB 1.5.6, equal at 1, 4 and 16 threads).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDateDifferences)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 4> cases{{
    // literals
    {"SELECT o_orderkey, o_orderdate - DATE '1992-01-01' AS d, DATE '1998-12-31' - o_orderdate AS "
     "r FROM orders WHERE o_orderkey < 70 ORDER BY o_orderkey",
     "Results (21 rows):\n"
     "+------------+------+------+\n"
     "| o_orderkey | d    | r    |\n"
     "+------------+------+------+\n"
     "| 1          | 1462 | 1094 |\n"
     "| 2          | 1796 | 760  |\n"
     "| 3          | 652  | 1904 |\n"
     "| 4          | 1379 | 1177 |\n"
     "| 5          | 941  | 1615 |\n"
     "| 6          | 51   | 2505 |\n"
     "| 7          | 1470 | 1086 |\n"
     "| 32         | 1292 | 1264 |\n"
     "| 33         | 665  | 1891 |\n"
     "| 34         | 2393 | 163  |\n"
     "| 35         | 1391 | 1165 |\n"
     "| 36         | 1402 | 1154 |\n"
     "| 37         | 154  | 2402 |\n"
     "| 38         | 1694 | 862  |\n"
     "| 39         | 1724 | 832  |\n"
     "| 64         | 927  | 1629 |\n"
     "| 65         | 1172 | 1384 |\n"
     "| 66         | 750  | 1806 |\n"
     "| 67         | 1814 | 742  |\n"
     "| 68         | 2299 | 257  |\n"
     "| 69         | 885  | 1671 |\n"
     "+------------+------+------+\n"},
    // columns
    {"SELECT a.o_orderkey, b.o_orderkey AS k2, a.o_orderdate - b.o_orderdate AS d, b.o_orderdate - "
     "a.o_orderdate AS e FROM orders AS a JOIN orders AS b ON a.o_custkey = b.o_custkey WHERE "
     "a.o_custkey = 26 AND a.o_orderkey <> b.o_orderkey ORDER BY 1, 2",
     "Results (6 rows):\n"
     "+------------+-------+------+------+\n"
     "| o_orderkey | k2    | d    | e    |\n"
     "+------------+-------+------+------+\n"
     "| 865        | 4451  | -515 | 515  |\n"
     "| 865        | 10149 | -508 | 508  |\n"
     "| 4451       | 865   | 515  | -515 |\n"
     "| 4451       | 10149 | 7    | -7   |\n"
     "| 10149      | 865   | 508  | -508 |\n"
     "| 10149      | 4451  | -7   | 7    |\n"
     "+------------+-------+------+------+\n"},
    // aggregates
    {"SELECT o_orderstatus, count(*) AS n, sum(o_orderdate - DATE '1992-01-01') AS s, min(DATE "
     "'1998-08-02' - o_orderdate) AS m FROM orders WHERE o_orderdate - DATE '1995-01-01' > 30 "
     "GROUP BY o_orderstatus ORDER BY o_orderstatus",
     "Results (3 rows):\n"
     "+---------------+------+----------+------+\n"
     "| o_orderstatus | n    | s        | m    |\n"
     "+---------------+------+----------+------+\n"
     "| F             | 273  | 315895   | 1163 |\n"
     "| O             | 7333 | 13349384 | 0    |\n"
     "| P             | 363  | 436633   | 1148 |\n"
     "+---------------+------+----------+------+\n"},
    // uc06_shape
    {"WITH w AS (SELECT o_orderkey, o_shippriority, MAX(o_orderdate) FILTER (WHERE c_nationkey = "
     "3) OVER (PARTITION BY o_orderstatus, o_orderpriority) - o_orderdate AS ttf FROM orders JOIN "
     "customer ON o_custkey = c_custkey WHERE o_custkey IN (1, 5, 26)) SELECT o_orderkey, CASE "
     "WHEN ttf = 0 THEN 1 ELSE o_shippriority END AS f, ttf FROM w ORDER BY o_orderkey",
     "Results (21 rows):\n"
     "+------------+---+------+\n"
     "| o_orderkey | f | ttf  |\n"
     "+------------+---+------+\n"
     "| 865        | 0 | -360 |\n"
     "| 4451       | 0 | -787 |\n"
     "| 7141       | 1 | 0    |\n"
     "| 8260       | 1 | 0    |\n"
     "| 9154       | 0 |      |\n"
     "| 10149      | 0 | -503 |\n"
     "| 11682      | 1 | 0    |\n"
     "| 11746      | 1 | 0    |\n"
     "| 14308      | 0 | 261  |\n"
     "| 14656      | 0 |      |\n"
     "| 18725      | 0 | 168  |\n"
     "| 24322      | 0 |      |\n"
     "| 31653      | 0 | -27  |\n"
     "| 34019      | 0 | -618 |\n"
     "| 36422      | 0 | 421  |\n"
     "| 43879      | 0 | -96  |\n"
     "| 44129      | 0 | 46   |\n"
     "| 52263      | 0 |      |\n"
     "| 52673      | 1 | 0    |\n"
     "| 53283      | 0 |      |\n"
     "| 54886      | 1 | 0    |\n"
     "+------------+---+------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F43e e1 (MLFE uc06, `WHERE (serial_number, model) IN (SELECT ... GROUP BY ...)` in a CTE): a
 * row-value IN that is a top-level, non-negated WHERE conjunct with an uncorrelated subquery, which
 * DataFusion's SQL planner refuses ("Too many columns!"), is planned by gqe-cli as an EXISTS (a
 * semi join; Jan 2026-12-21: allowed, planner-internal, SQL text unchanged). NULL keys on both
 * sides match nothing, duplicates in the subquery do not duplicate rows. The expected tables come
 * from f43e_row_in_duckdb.py (DuckDB 1.5.6, equal at 1, 4 and 16 threads).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRowValueIn)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 3> cases{{
    // nulls
    {"SELECT c_custkey, c_nationkey, n_name FROM customer LEFT JOIN nation ON c_nationkey = "
     "n_nationkey AND n_regionkey IN (1, 2) WHERE (c_nationkey, n_name) IN (SELECT s_nationkey, "
     "n_name FROM supplier LEFT JOIN nation ON s_nationkey = n_nationkey AND n_regionkey = 1) AND "
     "c_custkey < 60 ORDER BY c_custkey",
     "Results (16 rows):\n"
     "+-----------+-------------+-----------+\n"
     "| c_custkey | c_nationkey | n_name    |\n"
     "+-----------+-------------+-----------+\n"
     "| 3         | 1           | ARGENTINA |\n"
     "| 5         | 3           | CANADA    |\n"
     "| 8         | 17          | PERU      |\n"
     "| 13        | 3           | CANADA    |\n"
     "| 14        | 1           | ARGENTINA |\n"
     "| 17        | 2           | BRAZIL    |\n"
     "| 22        | 3           | CANADA    |\n"
     "| 23        | 3           | CANADA    |\n"
     "| 27        | 3           | CANADA    |\n"
     "| 30        | 1           | ARGENTINA |\n"
     "| 33        | 17          | PERU      |\n"
     "| 35        | 17          | PERU      |\n"
     "| 39        | 2           | BRAZIL    |\n"
     "| 40        | 3           | CANADA    |\n"
     "| 47        | 2           | BRAZIL    |\n"
     "| 59        | 1           | ARGENTINA |\n"
     "+-----------+-------------+-----------+\n"},
    // duplicates
    {"SELECT o_orderkey, o_custkey, o_orderpriority FROM orders WHERE (o_custkey, o_orderpriority) "
     "IN (SELECT o_custkey, o_orderpriority FROM orders WHERE o_custkey < 6) AND o_orderstatus = "
     "'F' ORDER BY o_orderkey",
     "Results (23 rows):\n"
     "+------------+-----------+-----------------+\n"
     "| o_orderkey | o_custkey | o_orderpriority |\n"
     "+------------+-----------+-----------------+\n"
     "| 6980       | 2         | 4-NOT SPECIFIED |\n"
     "| 8260       | 5         | 2-HIGH          |\n"
     "| 10563      | 2         | 1-URGENT        |\n"
     "| 10688      | 4         | 3-MEDIUM        |\n"
     "| 11682      | 5         | 5-LOW           |\n"
     "| 18725      | 5         | 2-HIGH          |\n"
     "| 20386      | 4         | 1-URGENT        |\n"
     "| 22466      | 4         | 5-LOW           |\n"
     "| 26407      | 4         | 1-URGENT        |\n"
     "| 26852      | 4         | 1-URGENT        |\n"
     "| 29408      | 2         | 4-NOT SPECIFIED |\n"
     "| 29956      | 2         | 1-URGENT        |\n"
     "| 31653      | 1         | 2-HIGH          |\n"
     "| 36386      | 4         | 3-MEDIUM        |\n"
     "| 38117      | 4         | 5-LOW           |\n"
     "| 43879      | 1         | 2-HIGH          |\n"
     "| 44486      | 4         | 1-URGENT        |\n"
     "| 44962      | 2         | 3-MEDIUM        |\n"
     "| 52263      | 1         | 4-NOT SPECIFIED |\n"
     "| 52673      | 5         | 3-MEDIUM        |\n"
     "| 54722      | 4         | 5-LOW           |\n"
     "| 54886      | 5         | 1-URGENT        |\n"
     "| 56196      | 4         | 1-URGENT        |\n"
     "+------------+-----------+-----------------+\n"},
    // uc06_shape
    {"WITH f AS (SELECT o_orderkey, o_custkey, o_orderstatus, o_orderdate FROM orders WHERE "
     "(o_custkey, o_orderstatus) IN (SELECT o_custkey, o_orderstatus FROM orders WHERE "
     "o_orderpriority = '1-URGENT' AND o_custkey < 40 GROUP BY o_custkey, o_orderstatus)) SELECT "
     "o_orderstatus, count(*) AS n, min(o_orderdate) AS d, sum(o_orderkey) AS k FROM f GROUP BY "
     "o_orderstatus ORDER BY o_orderstatus",
     "Results (2 rows):\n"
     "+---------------+-----+------------+---------+\n"
     "| o_orderstatus | n   | d          | k       |\n"
     "+---------------+-----+------------+---------+\n"
     "| F             | 140 | 1992-01-03 | 4157764 |\n"
     "| O             | 169 | 1995-05-03 | 5467752 |\n"
     "+---------------+-----+------------+---------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F43e e1: a row-value IN outside the admitted shape keeps DataFusion's refusal: under OR, NOT IN,
 * a correlated subquery.
 */
TEST_F(QepFlightSqlTpchTest, RejectsRowValueInOutsideWhereConjuncts)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<std::string_view, 3> cases{{
    "SELECT o_orderkey FROM orders WHERE (o_custkey, o_orderstatus) IN (SELECT c_custkey, "
    "c_mktsegment FROM customer) OR o_orderkey = 1",
    "SELECT o_orderkey FROM orders WHERE (o_custkey, o_orderstatus) NOT IN (SELECT c_custkey, "
    "c_mktsegment FROM customer)",
    "SELECT o_orderkey FROM orders WHERE (o_custkey, o_orderstatus) IN (SELECT c_custkey, "
    "c_mktsegment FROM customer WHERE c_nationkey = o_shippriority)",
  }};
  for (auto const sql : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), std::string(sql));
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("Too many columns"), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

INSTANTIATE_TEST_SUITE_P(
  LocalContiguousTableSingleGPU,
  TpchQueryTest,
  ::testing::Combine(::testing::Values(kLocalContiguousTableSingleGPU),
                     ::testing::ValuesIn(kTpchSqlQueries)),
  [](::testing::TestParamInfo<std::tuple<ServerConfiguration, int>> const& info) {
    return std::format("Q{}", std::get<1>(info.param));
  });

INSTANTIATE_TEST_SUITE_P(
  LocalContiguousTableMultiGPU,
  TpchQueryTest,
  ::testing::Combine(::testing::Values(kLocalContiguousTableMultiGPU),
                     ::testing::ValuesIn(kTpchSqlQueries)),
  [](::testing::TestParamInfo<std::tuple<ServerConfiguration, int>> const& info) {
    return std::format("Q{}", std::get<1>(info.param));
  });

INSTANTIATE_TEST_SUITE_P(
  SharedContiguousTableSingleGPU,
  TpchQueryTest,
  ::testing::Combine(::testing::Values(kSharedContiguousTableSingleGPU),
                     ::testing::ValuesIn(kTpchSqlQueries)),
  [](::testing::TestParamInfo<std::tuple<ServerConfiguration, int>> const& info) {
    return std::format("Q{}", std::get<1>(info.param));
  });

INSTANTIATE_TEST_SUITE_P(
  SharedCompressedTableSingleGPU,
  TpchQueryTest,
  ::testing::Combine(::testing::Values(kSharedCompressedTableSingleGPU),
                     ::testing::ValuesIn(kTpchSqlQueries)),
  [](::testing::TestParamInfo<std::tuple<ServerConfiguration, int>> const& info) {
    return std::format("Q{}", std::get<1>(info.param));
  });

/**
 * @brief Sets GQEX_LOAD_MANIFEST to the fixture's spatial manifest (the TPC-H tables and the
 * spatial tables, whose geometries are DuckDB BLOBs loaded as their VARCHAR by rule L3: the S1
 * point and line tables, and S2's `trip`, `zone` and `gqex_spatial_badzone`,
 * spatial_polygons_duckdb.py) and creates and loads the spatial tables. On any exit it stops the
 * server and restores the manifest.
 *
 * The server keeps the parquet staging table `__pq_<table>_<n>` of every COPY, also after a DROP
 * TABLE, and gqe-cli refuses a staging table whose target is not in its load manifest (l2.rs
 * `server_table`). Under the default manifest every later gqe-cli call would fail, so the test
 * ends this server session: the fixture's TearDown skips the backend restore of a stopped server,
 * and the next test starts a fresh server that loads the TPC-H fixture again.
 */
class scoped_spatial_tables {
 public:
  scoped_spatial_tables()
  {
    if (auto const* previous = std::getenv("GQEX_LOAD_MANIFEST")) { _previous = previous; }
    // The manifest lists the parts of trip, gqex_temporal and gqex_temporal_bad under @DATA@
    // (their data bounds prove DATE_TRUNC's range, rust/gqe-cli/src/data_bounds.rs): a copy with
    // the data directory.
    auto const source =
      std::filesystem::path(g_config.data_path) / "load_manifest_spatial.json";
    std::ifstream in(source);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto const data = std::filesystem::canonical(g_config.data_path).string();
    for (auto at = text.find("@DATA@"); at != std::string::npos; at = text.find("@DATA@", at)) {
      text.replace(at, 6, data);
      at += data.size();
    }
    _manifest = std::filesystem::temp_directory_path() /
                std::format("gqex_spatial_manifest_{}.json", static_cast<long>(getpid()));
    std::ofstream(_manifest) << text;
    setenv("GQEX_LOAD_MANIFEST", _manifest.c_str(), 1);
    constexpr std::array<std::pair<char const*, char const*>, 7> tables{{
      {"gqex_spatial_points", "k BIGINT NOT NULL, g VARCHAR"},
      {"gqex_spatial_line", "k BIGINT NOT NULL, g VARCHAR"},
      {"gqex_spatial_badzone", "k BIGINT NOT NULL, g VARCHAR"},
      {"trip",
       "t_tripkey BIGINT NOT NULL, t_tip DOUBLE, t_pickuploc VARCHAR, t_pickuptime BIGINT, "
       "t_dropofftime BIGINT, t_distance DOUBLE, t_fare DOUBLE"},
      {"zone", "z_zonekey BIGINT NOT NULL, z_name VARCHAR, z_boundary VARCHAR"},
      {"gqex_temporal", "k BIGINT NOT NULL, g BIGINT, a BIGINT, b BIGINT, z BIGINT, d DATE"},
      {"gqex_temporal_bad", "k BIGINT NOT NULL, a BIGINT, b BIGINT"},
    }};
    for (auto const& [table, columns] : tables) {
      auto [create_code, create_output] =
        run_sql(g_config.client_bin,
                g_server.port(),
                std::format("CREATE OR REPLACE TABLE {}({})", table, columns));
      EXPECT_EQ(create_code, 0) << "CREATE TABLE " << table << " failed:\n" << create_output;
      auto [copy_code, copy_output] =
        run_sql(g_config.client_bin,
                g_server.port(),
                std::format("COPY {} FROM '{}/{}' (FORMAT parquet)", table, g_config.data_path, table));
      EXPECT_EQ(copy_code, 0) << "COPY " << table << " failed:\n" << copy_output;
    }
  }
  ~scoped_spatial_tables()
  {
    g_server.stop();
    std::error_code ignored;
    std::filesystem::remove(_manifest, ignored);
    if (_previous.has_value()) {
      setenv("GQEX_LOAD_MANIFEST", _previous->c_str(), 1);
    } else {
      unsetenv("GQEX_LOAD_MANIFEST");
    }
  }
  scoped_spatial_tables(scoped_spatial_tables const&)            = delete;
  scoped_spatial_tables& operator=(scoped_spatial_tables const&) = delete;

 private:
  std::optional<std::string> _previous;
  std::filesystem::path _manifest;
};

/**
 * Spatial S0/S1 (experiment/design/SPATIAL-DESIGN.md): DuckDB spatial's ST_GeomFromWKB, ST_X,
 * ST_Y, ST_Distance and ST_DWithin of 2D POINT values, carried as the rule-L3 text of their WKB
 * and decoded on the GPU. gqe-cli lowers the calls to `gqe_st_*` with the constant point as its
 * L3 text. The fixture (spatial_points_duckdb.py) has points of both byte orders in 3 files,
 * POINT EMPTY of both orders and another NaN payload, a NULL, a point with the L3 escapes \x22,
 * \x27 and \x5C, and 32 seeded points around SpatialBench q01's center; the expected tables are
 * DuckDB 1.5.6's (spatial 04270fe). The first case is q01's shape.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSpatialPointFunctions)
{
  scoped_spatial_tables const tables;
  constexpr std::array<exact_case, 7> cases{{
    // q01 shape: ST_X, ST_Y, ST_Distance, ST_DWithin filter, ORDER BY distance
    {"SELECT k, ST_X(ST_GeomFromWKB(g)) AS lon, ST_Y(ST_GeomFromWKB(g)) AS lat, "
     "ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS d FROM "
     "gqex_spatial_points WHERE ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('POINT (-111.7610 "
     "34.8697)'), 0.45) ORDER BY d, k",
     "Results (23 rows):\n"
     "+----+---------------------+--------------------+----------------------+\n"
     "| k  | lon                 | lat                | d                    |\n"
     "+----+---------------------+--------------------+----------------------+\n"
     "| 1  | -111.761            | 34.8697            | 0.0                  |\n"
     "| 2  | -111.75             | 34.87              | 0.011004090148663014 |\n"
     "| 25 | -111.7678008058048  | 34.82206623103789  | 0.048116804810073716 |\n"
     "| 40 | -111.75105666187838 | 34.80703516045329  | 0.06344881471245975  |\n"
     "| 30 | -111.84860943067922 | 34.86391415852552  | 0.08780027508786839  |\n"
     "| 26 | -111.87290993508759 | 34.87922237155699  | 0.11231433181646605  |\n"
     "| 22 | -111.8736622458444  | 34.800803526857486 | 0.13205872046246128  |\n"
     "| 7  | -111.6609998607569  | 34.96969999473251  | 0.14142145097240147  |\n"
     "| 37 | -111.7466728002058  | 35.03895343219417  | 0.16985874414774346  |\n"
     "| 19 | -111.61525877233329 | 34.9705702624258   | 0.17724366077140255  |\n"
     "| 11 | -111.56018605374054 | 34.73142930304925  | 0.2438135079267436   |\n"
     "| 20 | -111.59796044268502 | 35.05186650260726  | 0.24447194506041664  |\n"
     "| 3  | -111.9              | 34.6               | 0.3034124091068177   |\n"
     "| 28 | -111.44229537815835 | 34.92028618629112  | 0.3226942798171469   |\n"
     "| 16 | -111.97857718210211 | 34.60653097326237  | 0.3414641515672313   |\n"
     "| 14 | -111.95918524538482 | 34.54577676901343  | 0.37974155824853045  |\n"
     "| 36 | -111.68971929850929 | 34.486471443191725 | 0.3898013149777228   |\n"
     "| 32 | -112.03179559100589 | 35.15630792758029  | 0.3943023665413391   |\n"
     "| 18 | -112.08636037579592 | 34.64308057041298  | 0.3965044009899682   |\n"
     "| 31 | -112.13739987919398 | 34.71643856261338  | 0.4064061235353857   |\n"
     "| 10 | -111.33157493238653 | 34.83565286072975  | 0.43077267367756394  |\n"
     "| 12 | -111.41107428283905 | 35.14138505977722  | 0.4430132946501171   |\n"
     "| 17 | -111.58905958933623 | 34.45819312472795  | 0.4459836468026529   |\n"
     "+----+---------------------+--------------------+----------------------+\n"},
    // every row (NULL, POINT EMPTY of both orders, NaN payloads), the constant first
    {"SELECT k, ST_X(ST_GeomFromWKB(g)) AS x, ST_Y(ST_GeomFromWKB(g)) AS y, "
     "ST_Distance(ST_GeomFromText('POINT (0 0)'), ST_GeomFromWKB(g)) AS d0, "
     "ST_DWithin(ST_GeomFromText('POINT (-111.7610 34.8697)'), ST_GeomFromWKB(g), 0.45) AS w FROM "
     "gqex_spatial_points WHERE k <= 41 ORDER BY k",
     "Results (41 rows):\n"
     "+----+---------------------+--------------------+--------------------+-------+\n"
     "| k  | x                   | y                  | d0                 | w     |\n"
     "+----+---------------------+--------------------+--------------------+-------+\n"
     "| 1  | -111.761            | 34.8697            | 117.07440838667519 | true  |\n"
     "| 2  | -111.75             | 34.87              | 117.06399702726709 | true  |\n"
     "| 3  | -111.9              | 34.6               | 117.12715312855512 | true  |\n"
     "| 4  | -112.3              | 34.8697            | 117.58905552001853 | false |\n"
     "| 5  |                     |                    | 0.0                | false |\n"
     "| 6  |                     |                    |                    |       |\n"
     "| 7  | -111.6609998607569  | 34.96969999473251  | 117.00879799239691 | true  |\n"
     "| 8  |                     |                    | 0.0                | false |\n"
     "| 9  |                     |                    | 0.0                | false |\n"
     "| 10 | -111.33157493238653 | 34.83565286072975  | 116.65437105894861 | true  |\n"
     "| 11 | -111.56018605374054 | 34.73142930304925  | 116.84154780632578 | true  |\n"
     "| 12 | -111.41107428283905 | 35.14138505977722  | 116.8218490556275  | true  |\n"
     "| 13 | -111.21738810794909 | 35.235155977634534 | 116.66543461678103 | false |\n"
     "| 14 | -111.95918524538482 | 34.54577676901343  | 117.16769970168784 | true  |\n"
     "| 15 | -111.95883338270102 | 35.3519419312417   | 117.40758140224716 | false |\n"
     "| 16 | -111.97857718210211 | 34.60653097326237  | 117.20415408052467 | true  |\n"
     "| 17 | -111.58905958933623 | 34.45819312472795  | 116.78820699648351 | true  |\n"
     "| 18 | -112.08636037579592 | 34.64308057041298  | 117.3179236677027  | true  |\n"
     "| 19 | -111.61525877233329 | 34.9705702624258   | 116.96540845606526 | true  |\n"
     "| 20 | -111.59796044268502 | 35.05186650260726  | 116.97323676928707 | true  |\n"
     "| 21 | -111.53705531426245 | 34.4521442060309   | 116.73673350137047 | false |\n"
     "| 22 | -111.8736622458444  | 34.800803526857486 | 117.16147929422966 | true  |\n"
     "| 23 | -111.5787437159147  | 35.433158248837955 | 117.06974311370539 | false |\n"
     "| 24 | -111.27816349356367 | 35.17252124896956  | 116.70448115436484 | false |\n"
     "| 25 | -111.7678008058048  | 34.82206623103789  | 117.06672282747496 | true  |\n"
     "| 26 | -111.87290993508759 | 34.87922237155699  | 117.18407797388151 | true  |\n"
     "| 27 | -111.53380186483368 | 34.42023236480131  | 116.72421066116014 | false |\n"
     "| 28 | -111.44229537815835 | 34.92028618629112  | 116.78532265008805 | true  |\n"
     "| 29 | -111.26819504832986 | 35.2648166778995   | 116.72282777862708 | false |\n"
     "| 30 | -111.84860943067922 | 34.86391415852552  | 117.15632267201656 | true  |\n"
     "| 31 | -112.13739987919398 | 34.71643856261338  | 117.38836210688845 | true  |\n"
     "| 32 | -112.03179559100589 | 35.15630792758029  | 117.41843641627908 | true  |\n"
     "| 33 | -111.24948853800187 | 35.05823119802646  | 116.64273777094434 | false |\n"
     "| 34 | -111.20833826891895 | 34.78732341429068  | 116.52232563275057 | false |\n"
     "| 35 | -111.41947712842497 | 34.46120977207585  | 116.6270760266527  | false |\n"
     "| 36 | -111.68971929850929 | 34.486471443191725 | 116.89272907063928 | true  |\n"
     "| 37 | -111.7466728002058  | 35.03895343219417  | 117.11125966165562 | true  |\n"
     "| 38 | -112.21859149148635 | 35.13121830503902  | 117.58917797114411 | false |\n"
     "| 39 | -112.11363054480455 | 35.447316269144686 | 117.58392060405922 | false |\n"
     "| 40 | -111.75105666187838 | 34.80703516045329  | 117.04626590245151 | true  |\n"
     "| 41 | -112.28411512873261 | 34.453610573603136 | 117.45115491897036 | false |\n"
     "+----+---------------------+--------------------+--------------------+-------+\n"},
    // POINT EMPTY constant: distance 0.0, never within
    {"SELECT k, ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('POINT EMPTY')) AS d, "
     "ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('POINT EMPTY'), 1.5) AS w FROM "
     "gqex_spatial_points WHERE k <= 9 ORDER BY k",
     "Results (9 rows):\n"
     "+---+-----+-------+\n"
     "| k | d   | w     |\n"
     "+---+-----+-------+\n"
     "| 1 | 0.0 | false |\n"
     "| 2 | 0.0 | false |\n"
     "| 3 | 0.0 | false |\n"
     "| 4 | 0.0 | false |\n"
     "| 5 | 0.0 | false |\n"
     "| 6 |     |       |\n"
     "| 7 | 0.0 | false |\n"
     "| 8 | 0.0 | false |\n"
     "| 9 | 0.0 | false |\n"
     "+---+-----+-------+\n"},
    // COUNT(*) under the q01 filter
    {"SELECT count(*) AS c FROM gqex_spatial_points WHERE ST_DWithin(ST_GeomFromWKB(g), "
     "ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 23 |\n"
     "+----+\n"},
    // empty input (gqe-cli prints an empty result without columns)
    {"SELECT k, ST_X(ST_GeomFromWKB(g)) AS x, ST_Distance(ST_GeomFromWKB(g), "
     "ST_GeomFromText('POINT (-111.7610 34.8697)')) AS d FROM gqex_spatial_points WHERE k < 0 "
     "ORDER BY k",
     "Results (0 rows):\n"
     "++\n"
     "++\n"
     "++\n"},
    // a projected geometry (ST_GeomFromWKB alone) under a CTE
    {"WITH p AS (SELECT k, ST_GeomFromWKB(g) AS geom FROM gqex_spatial_points WHERE k > 1) SELECT "
     "k, ST_X(geom) AS x, ST_Distance(geom, ST_GeomFromText('POINT (-111.7610 34.8697)')) AS d "
     "FROM p WHERE k <= 12 ORDER BY k",
     "Results (11 rows):\n"
     "+----+---------------------+----------------------+\n"
     "| k  | x                   | d                    |\n"
     "+----+---------------------+----------------------+\n"
     "| 2  | -111.75             | 0.011004090148663014 |\n"
     "| 3  | -111.9              | 0.3034124091068177   |\n"
     "| 4  | -112.3              | 0.5390000000000015   |\n"
     "| 5  |                     | 0.0                  |\n"
     "| 6  |                     |                      |\n"
     "| 7  | -111.6609998607569  | 0.14142145097240147  |\n"
     "| 8  |                     | 0.0                  |\n"
     "| 9  |                     | 0.0                  |\n"
     "| 10 | -111.33157493238653 | 0.43077267367756394  |\n"
     "| 11 | -111.56018605374054 | 0.2438135079267436   |\n"
     "| 12 | -111.41107428283905 | 0.4430132946501171   |\n"
     "+----+---------------------+----------------------+\n"},
    // the geometry string through a join
    {"SELECT n_name, ST_Y(ST_GeomFromWKB(g)) AS y FROM gqex_spatial_points JOIN nation ON "
     "n_nationkey = k WHERE k BETWEEN 1 AND 4 ORDER BY n_name",
     "Results (4 rows):\n"
     "+-----------+---------+\n"
     "| n_name    | y       |\n"
     "+-----------+---------+\n"
     "| ARGENTINA | 34.8697 |\n"
     "| BRAZIL    | 34.87   |\n"
     "| CANADA    | 34.6    |\n"
     "| EGYPT     | 34.8697 |\n"
     "+-----------+---------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * F38b: EXTRACT(DOW | WEEKDAY | ISODOW) of a TIMESTAMP column (Int64 microseconds, rule L2) as
 * DuckDB 1.5.6 computes it, Sunday = 0 (ISODOW Sunday = 7), for every Int64 including values
 * before 1970, -1 and 0. The cases cover all seven days and NULLs (f38b_extract_dow_duckdb.py).
 * A DATE part in the same query (DOW of gqex_temporal.d) stays refused by the timestamp lowering,
 * a scope limit older than F38b (F25b admits YEAR and MONTH of a DATE there).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesExtractDayOfWeekOfTimestamps)
{
  scoped_spatial_tables const tables;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 3> cases{{
    // t_rows
    {"SELECT k, EXTRACT(DOW FROM a) AS dow, EXTRACT(WEEKDAY FROM a) AS wd, EXTRACT(ISODOW FROM a) "
     "AS iso FROM gqex_temporal ORDER BY k",
     "Results (29 rows):\n"
     "+----+-----+----+-----+\n"
     "| k  | dow | wd | iso |\n"
     "+----+-----+----+-----+\n"
     "| 1  | 5   | 5  | 5   |\n"
     "| 2  | 5   | 5  | 5   |\n"
     "| 3  | 5   | 5  | 5   |\n"
     "| 4  | 2   | 2  | 2   |\n"
     "| 5  | 2   | 2  | 2   |\n"
     "| 6  | 1   | 1  | 1   |\n"
     "| 7  | 2   | 2  | 2   |\n"
     "| 8  | 6   | 6  | 6   |\n"
     "| 9  | 1   | 1  | 1   |\n"
     "| 10 | 3   | 3  | 3   |\n"
     "| 11 | 3   | 3  | 3   |\n"
     "| 12 | 2   | 2  | 2   |\n"
     "| 13 |     |    |     |\n"
     "| 14 | 2   | 2  | 2   |\n"
     "| 15 |     |    |     |\n"
     "| 16 | 2   | 2  | 2   |\n"
     "| 17 | 4   | 4  | 4   |\n"
     "| 18 | 5   | 5  | 5   |\n"
     "| 19 | 6   | 6  | 6   |\n"
     "| 20 | 4   | 4  | 4   |\n"
     "| 21 | 6   | 6  | 6   |\n"
     "| 22 | 0   | 0  | 7   |\n"
     "| 23 | 2   | 2  | 2   |\n"
     "| 24 | 3   | 3  | 3   |\n"
     "| 25 | 4   | 4  | 4   |\n"
     "| 26 | 3   | 3  | 3   |\n"
     "| 27 | 4   | 4  | 4   |\n"
     "| 28 | 2   | 2  | 2   |\n"
     "| 29 | 2   | 2  | 2   |\n"
     "+----+-----+----+-----+\n"},
    // t_trip
    {"SELECT EXTRACT(DOW FROM t_pickuptime) AS d, count(*) AS n FROM trip GROUP BY d ORDER BY d "
     "NULLS LAST",
     "Results (8 rows):\n"
     "+---+-----+\n"
     "| d | n   |\n"
     "+---+-----+\n"
     "| 0 | 175 |\n"
     "| 1 | 181 |\n"
     "| 2 | 157 |\n"
     "| 3 | 142 |\n"
     "| 4 | 163 |\n"
     "| 5 | 169 |\n"
     "| 6 | 163 |\n"
     "|   | 14  |\n"
     "+---+-----+\n"},
    // t_uc08
    {"SELECT CASE WHEN EXTRACT(DOW FROM t_pickuptime) = 0 THEN 7 ELSE EXTRACT(DOW FROM "
     "t_pickuptime) END AS w, count(*) AS n FROM trip GROUP BY w ORDER BY w NULLS LAST",
     "Results (8 rows):\n"
     "+---+-----+\n"
     "| w | n   |\n"
     "+---+-----+\n"
     "| 1 | 181 |\n"
     "| 2 | 157 |\n"
     "| 3 | 142 |\n"
     "| 4 | 163 |\n"
     "| 5 | 169 |\n"
     "| 6 | 163 |\n"
     "| 7 | 175 |\n"
     "|   | 14  |\n"
     "+---+-----+\n"},
  }};
  expect_exact_results(cases);

  // A DATE part beside timestamp columns other than YEAR and MONTH (F25b, dd794cd: those pass to
  // F38b's date_part) stays refused by the timestamp lowering (a scope limit older than F38b):
  // loudly, before execution, with F25b's message (timestamps_oracle.rs has the same case).
  auto const* mixed =
    "SELECT k, EXTRACT(DOW FROM a) AS dow, EXTRACT(DOW FROM d) AS ddow FROM gqex_temporal ORDER BY k";
  auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), mixed);
  EXPECT_NE(exit_code, 0) << mixed << "\nOutput:\n" << output;
  EXPECT_EQ(output.find("Results ("), std::string::npos) << mixed << "\nOutput:\n" << output;
  // gqe-cli prints the planning error with Rust's Debug formatting, which escapes the quotes of
  // the unit list (build-093: `[\"year\", \"month\"]`, a backslash before each quote).
  EXPECT_NE(output.find(R"(GQE supports date_part of a DATE in a query on timestamp columns only )"
                        R"(with the units [\"year\", \"month\"], not 'dow')"),
            std::string::npos)
    << mixed << "\nOutput:\n"
    << output;
}

/**
 * Spatial S0/S1: gqe-cli refuses the spatial calls outside the point scope before execution, and
 * the GPU fails loudly on a geometry that is not a 2D POINT (DuckDB fails on ST_X of the
 * fixture's LINESTRING and returns 0.0 for its ST_Distance; GQE fails on both).
 */
TEST_F(QepFlightSqlTpchTest, RejectsSpatialOutsideTheScope)
{
  scoped_spatial_tables const tables;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string_view sql;
    std::string_view error;
  };
  constexpr std::array<rejected_case, 8> cases{{
    {"SELECT ST_GeomFromWKB(g) AS geom FROM gqex_spatial_points", "GQE does not output geometry"},
    {"SELECT ST_Distance(ST_GeomFromWKB(g), ST_GeomFromWKB(g)) AS d FROM gqex_spatial_points",
     "only between a geometry and a constant POINT"},
    {"SELECT ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('LINESTRING (0 0, 1 1)')) AS d FROM "
     "gqex_spatial_points",
     "GQE does not support the constant expression"},
    {"SELECT ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('POINT (0 0)'), CAST(k AS DOUBLE)) AS "
     "w FROM gqex_spatial_points",
     "GQE supports ST_DWithin only with a constant non-NULL distance"},
    {"SELECT count(*) AS c FROM gqex_spatial_points GROUP BY ST_GeomFromWKB(g)",
     "GQE passes a geometry only through projections, filters, sorts, limits and joins"},
    {"SELECT gqe_st_x(g) AS x FROM gqex_spatial_points",
     "GQE plans gqe_st_x only for the spatial functions"},
    // the GPU decoder: DuckDB "ST_X only supports POINT geometries"
    {"SELECT ST_X(ST_GeomFromWKB(g)) AS x FROM gqex_spatial_line", "only 2D POINT geometries"},
    // DuckDB returns 0.0; GQE fails loudly rather than compute a non-point distance
    {"SELECT ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('POINT (0 0)')) AS d FROM "
     "gqex_spatial_line",
     "only 2D POINT geometries"},
  }};
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * Spatial S2 (experiment/design/SPATIAL-DESIGN.md): DuckDB spatial's ST_Within and ST_Intersects
 * of a 2D point and a POLYGON or MULTIPOLYGON, evaluated as GEOS 3.14.1 does for DuckDB 1.5.6
 * (SimplePointInAreaLocator, RayCrossingCounter, the orientation filter and double-double
 * arithmetic) on the GPU. A predicate that joins two inputs runs as a spatial join (the smaller
 * input built); as a value it is evaluated row by row. The fixture (spatial_polygons_duckdb.py):
 * `zone` has a 24-vertex 'Coconino County' polygon with a hole (big endian, like SpatialBench's
 * zones), a rectangle, a MULTIPOLYGON with a hole, an empty part and parts that share an edge, an
 * L shape, a diamond, a dyadic triangle, a 3-point ring, a hole that touches its shell, POLYGON
 * EMPTY, MULTIPOLYGON EMPTY and a NULL boundary; `trip` has 64 designed points (vertices, edges,
 * horizontal edges and their lines, rays through vertices, holes and their boundaries, POINT
 * EMPTY of both orders, NULL, and 16 points next to edges where only the double-double
 * orientation gives DuckDB's answer) and 1,100 seeded ones. The expected tables are DuckDB's. The
 * first two cases are SpatialBench q02 and q04 verbatim. q02's scalar subquery has LIMIT 1
 * without ORDER BY: GQE runs it as written (one 'Coconino County' row here, as in SpatialBench's
 * data); its answer is checked against the legal answers of that LIMIT (Jan Q7).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSpatialPolygonPredicates)
{
  scoped_spatial_tables const tables;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 7> cases{{
    // SpatialBench q02 (verbatim): ST_Intersects with a scalar subquery, LIMIT 1 without ORDER BY
    // (one 'Coconino County' row)
    {"SELECT COUNT(*) AS trip_count_in_coconino_county FROM trip AS t WHERE "
     "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone "
     "AS z WHERE z.z_name = 'Coconino County' LIMIT 1))",
     "Results (1 rows):\n"
     "+-------------------------------+\n"
     "| trip_count_in_coconino_county |\n"
     "+-------------------------------+\n"
     "| 504                           |\n"
     "+-------------------------------+\n"},
    // SpatialBench q04 (verbatim): the top 1,000 trips by tip within the zones
    {"SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM zone AS z JOIN (SELECT "
     "t.t_pickuploc FROM trip AS t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) AS top_trips "
     "ON ST_Within(ST_GeomFromWKB(top_trips.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY "
     "z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC",
     "Results (9 rows):\n"
     "+-----------+------------------+------------+\n"
     "| z_zonekey | z_name           | trip_count |\n"
     "+-----------+------------------+------------+\n"
     "| 434037    | Coconino County  | 430        |\n"
     "| 2         | Rectangle        | 232        |\n"
     "| 7         | Triangle         | 6          |\n"
     "| 13        | Square rectangle | 4          |\n"
     "| 4         | Multi            | 3          |\n"
     "| 6         | Diamond          | 2          |\n"
     "| 3         | Square with hole | 1          |\n"
     "| 5         | L shape          | 1          |\n"
     "| 9         | Touching hole    | 1          |\n"
     "+-----------+------------------+------------+\n"},
    // q02's shape without a matching zone: the subquery is empty, so no trip intersects NULL
    {"SELECT COUNT(*) AS trip_count_in_coconino_county FROM trip AS t WHERE "
     "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone "
     "AS z WHERE z.z_name = 'Nowhere' LIMIT 1))",
     "Results (1 rows):\n"
     "+-------------------------------+\n"
     "| trip_count_in_coconino_county |\n"
     "+-------------------------------+\n"
     "| 0                             |\n"
     "+-------------------------------+\n"},
    // ST_Within join, zones built (the smaller input), per zone the count and the sum of the trip
    // keys
    {"SELECT z.z_zonekey, COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip AS t JOIN zone AS z ON "
     "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey "
     "ORDER BY z.z_zonekey",
     "Results (9 rows):\n"
     "+-----------+-----+--------+\n"
     "| z_zonekey | n   | keys   |\n"
     "+-----------+-----+--------+\n"
     "| 2         | 270 | 158730 |\n"
     "| 3         | 1   | 21     |\n"
     "| 4         | 3   | 79     |\n"
     "| 5         | 1   | 33     |\n"
     "| 6         | 2   | 73     |\n"
     "| 7         | 6   | 335    |\n"
     "| 9         | 1   | 48     |\n"
     "| 13        | 4   | 99     |\n"
     "| 434037    | 498 | 298553 |\n"
     "+-----------+-----+--------+\n"},
    // ST_Intersects join, zones built
    {"SELECT z.z_zonekey, COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip AS t JOIN zone AS z ON "
     "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY "
     "z.z_zonekey ORDER BY z.z_zonekey",
     "Results (10 rows):\n"
     "+-----------+-----+--------+\n"
     "| z_zonekey | n   | keys   |\n"
     "+-----------+-----+--------+\n"
     "| 2         | 272 | 158769 |\n"
     "| 3         | 7   | 172    |\n"
     "| 4         | 9   | 230    |\n"
     "| 5         | 2   | 65     |\n"
     "| 6         | 4   | 150    |\n"
     "| 7         | 8   | 416    |\n"
     "| 8         | 1   | 44     |\n"
     "| 9         | 2   | 94     |\n"
     "| 13        | 8   | 197    |\n"
     "| 434037    | 504 | 298598 |\n"
     "+-----------+-----+--------+\n"},
    // ST_Intersects join, the 8 points built (the smaller input), the pairs
    {"SELECT t.t_tripkey, z.z_zonekey FROM zone AS z JOIN (SELECT t_tripkey, t_pickuploc FROM trip "
     "ORDER BY t_tripkey LIMIT 8) AS t ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromWKB(z.z_boundary)) ORDER BY t.t_tripkey, z.z_zonekey",
     "Results (8 rows):\n"
     "+-----------+-----------+\n"
     "| t_tripkey | z_zonekey |\n"
     "+-----------+-----------+\n"
     "| 1         | 2         |\n"
     "| 1         | 434037    |\n"
     "| 2         | 2         |\n"
     "| 2         | 434037    |\n"
     "| 3         | 434037    |\n"
     "| 4         | 434037    |\n"
     "| 5         | 434037    |\n"
     "| 8         | 434037    |\n"
     "+-----------+-----------+\n"},
    // ST_Within and ST_Intersects as values over every designed (trip, zone) pair, grouped: NULL
    // for a NULL point or boundary
    {"SELECT z.z_zonekey, ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) "
     "AS w, ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AS i, "
     "COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip AS t CROSS JOIN zone AS z WHERE "
     "t.t_tripkey <= 64 GROUP BY z.z_zonekey, w, i ORDER BY z.z_zonekey, w, i",
     "Results (44 rows):\n"
     "+-----------+-------+-------+----+------+\n"
     "| z_zonekey | w     | i     | n  | keys |\n"
     "+-----------+-------+-------+----+------+\n"
     "| 2         | false | false | 50 | 1685 |\n"
     "| 2         | false | true  | 2  | 39   |\n"
     "| 2         | true  | true  | 11 | 338  |\n"
     "| 2         |       |       | 1  | 18   |\n"
     "| 3         | false | false | 56 | 1890 |\n"
     "| 3         | false | true  | 6  | 151  |\n"
     "| 3         | true  | true  | 1  | 21   |\n"
     "| 3         |       |       | 1  | 18   |\n"
     "| 4         | false | false | 54 | 1832 |\n"
     "| 4         | false | true  | 6  | 151  |\n"
     "| 4         | true  | true  | 3  | 79   |\n"
     "| 4         |       |       | 1  | 18   |\n"
     "| 5         | false | false | 61 | 1997 |\n"
     "| 5         | false | true  | 1  | 32   |\n"
     "| 5         | true  | true  | 1  | 33   |\n"
     "| 5         |       |       | 1  | 18   |\n"
     "| 6         | false | false | 59 | 1912 |\n"
     "| 6         | false | true  | 2  | 77   |\n"
     "| 6         | true  | true  | 2  | 73   |\n"
     "| 6         |       |       | 1  | 18   |\n"
     "| 7         | false | false | 55 | 1646 |\n"
     "| 7         | false | true  | 2  | 81   |\n"
     "| 7         | true  | true  | 6  | 335  |\n"
     "| 7         |       |       | 1  | 18   |\n"
     "| 8         | false | false | 62 | 2018 |\n"
     "| 8         | false | true  | 1  | 44   |\n"
     "| 8         |       |       | 1  | 18   |\n"
     "| 9         | false | false | 61 | 1968 |\n"
     "| 9         | false | true  | 1  | 46   |\n"
     "| 9         | true  | true  | 1  | 48   |\n"
     "| 9         |       |       | 1  | 18   |\n"
     "| 10        | false | false | 63 | 2062 |\n"
     "| 10        |       |       | 1  | 18   |\n"
     "| 11        | false | false | 63 | 2062 |\n"
     "| 11        |       |       | 1  | 18   |\n"
     "| 12        |       |       | 64 | 2080 |\n"
     "| 13        | false | false | 55 | 1865 |\n"
     "| 13        | false | true  | 4  | 98   |\n"
     "| 13        | true  | true  | 4  | 99   |\n"
     "| 13        |       |       | 1  | 18   |\n"
     "| 434037    | false | false | 46 | 1682 |\n"
     "| 434037    | false | true  | 6  | 45   |\n"
     "| 434037    | true  | true  | 11 | 335  |\n"
     "| 434037    |       |       | 1  | 18   |\n"
     "+-----------+-------+-------+----+------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * Spatial S2: gqe-cli refuses the spatial predicates outside the S2 scope before execution (a
 * constant geometry argument, a spatial predicate in a join condition that is not the whole
 * condition of an inner join without equality keys), and the GPU fails loudly on a geometry that
 * is not a 2D POINT (the first argument) and a POLYGON or MULTIPOLYGON of closed rings of at least
 * 3 finite points (the second). DuckDB fails on some of these values (an unclosed ring, a ring of
 * 2 points, trailing or missing bytes) and returns a value for the others (LINESTRING 0, POINT 1,
 * POLYGON Z 2, NaN coordinate 0, infinite coordinate 29, empty ring 0, a LINESTRING part 0,
 * GEOMETRYCOLLECTION 4; a polygon as the point 1; a point with one NaN coordinate 0).
 */
TEST_F(QepFlightSqlTpchTest, RejectsSpatialPolygonsOutsideTheScope)
{
  scoped_spatial_tables const tables;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string sql;
    std::string error;
  };
  std::string const within =
    "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
  std::vector<rejected_case> cases{
    {"SELECT count(*) AS c FROM trip AS t WHERE ST_Within(ST_GeomFromText('POINT (1 1)'), "
     "ST_GeomFromWKB(t.t_pickuploc))",
     "GQE supports ST_Within and ST_Intersects only of two geometry columns"},
    {"SELECT count(*) AS c FROM zone AS z RIGHT JOIN trip AS t ON " + within, "in a join condition"},
    {"SELECT count(*) AS c FROM zone AS z JOIN trip AS t ON " + within +
       " AND z.z_zonekey = t.t_tripkey",
     "in a join condition"},
    {"SELECT count(*) AS c FROM zone AS z JOIN trip AS t ON " + within +
       " OR z.z_zonekey = t.t_tripkey",
     "in a join condition"},
    {"SELECT gqe_st_within(t_pickuploc, t_pickuploc) AS w FROM trip",
     "GQE plans gqe_st_within only for the spatial functions"},
    {"SELECT COUNT(*) AS n FROM zone AS z JOIN zone AS y ON "
     "ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(y.z_boundary)) WHERE "
     "z.z_zonekey = 2 AND y.z_zonekey = 2",
     "only of a 2D POINT and a POLYGON or MULTIPOLYGON"},
    {"SELECT COUNT(*) AS n FROM gqex_spatial_points AS p JOIN zone AS z ON "
     "ST_Within(ST_GeomFromWKB(p.g), ST_GeomFromWKB(z.z_boundary)) WHERE p.k = 42",
     "only of a 2D POINT and a POLYGON or MULTIPOLYGON"},
    {"SELECT k, ST_Within(ST_GeomFromWKB(g), ST_GeomFromWKB(g)) AS w FROM gqex_spatial_badzone "
     "WHERE k = 3",
     "only of a 2D POINT and a POLYGON or MULTIPOLYGON"},
    // Codex review-spatial-r1 F2: DuckDB 1.5.6 fails ("More than one row returned by a subquery
    // used as an expression"); without a proof of at most one row GQE refuses.
    {"SELECT COUNT(*) AS n FROM trip AS t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), "
     "(SELECT ST_GeomFromWKB(z.z_boundary) FROM zone AS z WHERE z.z_zonekey < 5 LIMIT 2))",
     "GQE supports a scalar subquery of a geometry only when it returns at most one row"},
    // F4: DuckDB returns the 21-byte BLOB; GQE holds its L3 text.
    {"SELECT t_pickuploc FROM trip WHERE t_tripkey = 1",
     "only as the argument of ST_GeomFromWKB"},
    {"SELECT octet_length(p) AS n FROM (SELECT t_pickuploc AS p FROM trip) AS x",
     "only as the argument of ST_GeomFromWKB"},
  };
  for (int k = 1; k <= 12; ++k) {
    cases.push_back({std::format("SELECT COUNT(*) AS n FROM trip AS t JOIN gqex_spatial_badzone AS "
                                 "b ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), "
                                 "ST_GeomFromWKB(b.g)) WHERE b.k = {}",
                                 k),
                     "only of a 2D POINT and a POLYGON or MULTIPOLYGON"});
  }
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}

/**
 * Spatial T and S2b (experiment/design/SPATIAL-T-INTERVAL.md): SpatialBench q03 and q10.
 * DATE_TRUNC('month', TIMESTAMP) on the L2 microseconds; AVG(TIMESTAMP - TIMESTAMP) as DuckDB's
 * AVG of an INTERVAL (avg.cpp:181-212: parts summed apart, the micros remainder added undivided),
 * ordered as DuckDB orders intervals and returned as a Duration(Microsecond) (DuckDB's client
 * gives Interval::GetMicro); ST_DWithin of a point and a constant POLYGON (DuckDB's sgl
 * distance); LEFT joins on ST_Within and ST_Intersects with the unmatched rows NULL-extended.
 * The expected tables are DuckDB 1.5.6's (spatial_temporal_duckdb.py; spatial 04270fe).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesSpatialTemporal)
{
  scoped_spatial_tables const tables;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  // SpatialBench q03 and q10 as packaged for the campaign (byte copies of the request's SQL,
  // spatialbench/), with their comments and terminators; the other queries are semantic fixtures.
  auto const packaged = [](char const* name) {
    std::ifstream in(std::filesystem::path(g_config.data_path) / "spatialbench" / name,
                     std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  std::string const q03 = packaged("q03.sql");
  std::string const q10 = packaged("q10.sql");
  ASSERT_TRUE(q03.starts_with("-- SpatialBench Q3:") && q03.ends_with("ORDER BY pickup_month;\n"))
    << q03;
  ASSERT_TRUE(q10.starts_with("-- SpatialBench Q10:") && q10.ends_with("z.z_zonekey ASC;\n"))
    << q10;
  std::array<exact_case, 18> const cases{{
    // SpatialBench q03 (the packaged SQL): ST_DWithin of the pickups and a constant POLYGON, per
    // pickup month (NULL pickups last) the AVG of the trip durations (an INTERVAL, returned as a
    // duration)
    {q03,
     "Results (6 rows):\n"
     "+------------------+-------------+--------------------+-----------------+--------------------+\n"
     "| pickup_month     | total_trips | avg_distance       | avg_duration    | avg_fare           |\n"
     "+------------------+-------------+--------------------+-----------------+--------------------+\n"
     "| 1572566400000000 | 4           | 27.4436325         | PT11390.816967S | 60.991325          |\n"
     "| 1575158400000000 | 3           | 42.012526666666666 | PT8891.929105S  | 45.392633333333336 |\n"
     "| 1577836800000000 | 7           | 22.897031428571427 | PT9570.335337S  | 48.05621571428571  |\n"
     "| 1580515200000000 | 9           | 27.16178111111111  | PT6841.855489S  | 51.39887777777778  |\n"
     "| 1583020800000000 | 9           | 23.564024444444446 | PT4225.901013S  | 46.17704555555556  |\n"
     "| 1585699200000000 | 2           | 9.10836            | PT4274.891806S  | 71.95073           |\n"
     "+------------------+-------------+--------------------+-----------------+--------------------+\n"},
    // SpatialBench q10 (the packaged SQL): every zone with the trips within it (LEFT join on
    // ST_Within), zones without trips NULL-extended (AVG NULL, COUNT 0, last)
    {q10,
     "Results (13 rows):\n"
     "+-----------+--------------------+-----------------+--------------------+-----------+\n"
     "| z_zonekey | pickup_zone        | avg_duration    | avg_distance       | num_trips |\n"
     "+-----------+--------------------+-----------------+--------------------+-----------+\n"
     "| 434037    | Coconino County    | PT10081.012926S | 25.017756365461846 | 498       |\n"
     "| 5         | L shape            | PT9916.948445S  | 15.32103           | 1         |\n"
     "| 4         | Multi              | PT9800.164488S  | 27.312816666666667 | 3         |\n"
     "| 2         | Rectangle          | PT9760.411611S  | 26.759874666666665 | 270       |\n"
     "| 7         | Triangle           | PT5501.858303S  | 32.2983            | 6         |\n"
     "| 6         | Diamond            | PT5348.035422S  | 8.380405           | 2         |\n"
     "| 13        | Square rectangle   | PT3867.809259S  | 29.7491075         | 4         |\n"
     "| 9         | Touching hole      | PT2739.921446S  | 44.84539           | 1         |\n"
     "| 3         | Square with hole   | PT2354.687805S  | 30.05908           | 1         |\n"
     "| 8         | Sliver             |                 |                    | 0         |\n"
     "| 10        | Polygon empty      |                 |                    | 0         |\n"
     "| 11        | Multipolygon empty |                 |                    | 0         |\n"
     "| 12        | No boundary        |                 |                    | 0         |\n"
     "+-----------+--------------------+-----------------+--------------------+-----------+\n"},
    // AVG(TIMESTAMP - TIMESTAMP) per group, ordered by it as DuckDB orders intervals
    // (normalized months, days, micros: group 3 above group 4), NULL last
    {"SELECT g, AVG(a - b) AS m, COUNT(a - b) AS n FROM gqex_temporal GROUP BY g ORDER BY m DESC "
     "NULLS LAST, g",
     "Results (10 rows):\n"
     "+----+------------------+---+\n"
     "| g  | m                | n |\n"
     "+----+------------------+---+\n"
     "| 8  | PT2646000S       | 2 |\n"
     "| 1  | PT196200.000032S | 4 |\n"
     "| 3  | PT129600S        | 2 |\n"
     "| 4  | PT133200S        | 1 |\n"
     "| 5  | PT129600S        | 1 |\n"
     "| 6  | PT90S            | 1 |\n"
     "| 10 | PT0.000001S      | 9 |\n"
     "| 2  | -PT30000.000003S | 3 |\n"
     "| 9  | -PT43199.999996S | 2 |\n"
     "| 7  |                  | 0 |\n"
     "+----+------------------+---+\n"},
    // The same ascending: the order is not the order of the totals
    {"SELECT g, AVG(a - b) AS m FROM gqex_temporal WHERE g <> 7 GROUP BY g ORDER BY m, g",
     "Results (9 rows):\n"
     "+----+------------------+\n"
     "| g  | m                |\n"
     "+----+------------------+\n"
     "| 9  | -PT43199.999996S |\n"
     "| 2  | -PT30000.000003S |\n"
     "| 10 | PT0.000001S      |\n"
     "| 6  | PT90S            |\n"
     "| 5  | PT129600S        |\n"
     "| 4  | PT133200S        |\n"
     "| 3  | PT129600S        |\n"
     "| 1  | PT196200.000032S |\n"
     "| 8  | PT2646000S       |\n"
     "+----+------------------+\n"},
    // AVG over all rows (one group)
    {"SELECT AVG(a - b) AS m, COUNT(*) AS n FROM gqex_temporal",
     "Results (1 rows):\n"
     "+------------------+----+\n"
     "| m                | n  |\n"
     "+------------------+----+\n"
     "| PT256899.600018S | 29 |\n"
     "+------------------+----+\n"},
    // AVG over no rows: NULL
    {"SELECT AVG(a - b) AS m FROM gqex_temporal WHERE k < 0",
     "Results (1 rows):\n"
     "+---+\n"
     "| m |\n"
     "+---+\n"
     "|   |\n"
     "+---+\n"},
    // No groups
    {"SELECT g, AVG(a - b) AS m FROM gqex_temporal WHERE k < 0 GROUP BY g",
     "Results (0 rows):\n"
     "++\n"
     "++\n"
     "++\n"},
    // TIMESTAMP - TIMESTAMP as an output and an ORDER BY key
    {"SELECT k, a - b AS d FROM gqex_temporal WHERE g IN (2, 3, 8, 9) ORDER BY d DESC, k",
     "Results (9 rows):\n"
     "+----+------------------+\n"
     "| k  | d                |\n"
     "+----+------------------+\n"
     "| 18 | PT2678400S       |\n"
     "| 17 | PT2613600S       |\n"
     "| 8  | PT345600S        |\n"
     "| 20 | PT172800.000007S |\n"
     "| 5  | -PT0.000005S     |\n"
     "| 7  | -PT3600.000001S  |\n"
     "| 9  | -PT86399.999999S |\n"
     "| 6  | -PT86400.000001S |\n"
     "| 19 | -PT259200S       |\n"
     "+----+------------------+\n"},
    // DATE_TRUNC('month', TIMESTAMP): month boundaries, leap days, dates before 1970
    {"SELECT k, DATE_TRUNC('month', a) AS mo FROM gqex_temporal WHERE g = 10 ORDER BY k",
     "Results (9 rows):\n"
     "+----+--------------------+\n"
     "| k  | mo                 |\n"
     "+----+--------------------+\n"
     "| 21 | 1580515200000000   |\n"
     "| 22 | 1583020800000000   |\n"
     "| 23 | 949363200000000    |\n"
     "| 24 | -2206310400000000  |\n"
     "| 25 | -2203891200000000  |\n"
     "| 26 | -2678400000000     |\n"
     "| 27 | 0                  |\n"
     "| 28 | 1733011200000000   |\n"
     "| 29 | -11673417600000000 |\n"
     "+----+--------------------+\n"},
    // DATE_TRUNC('month', TIMESTAMP) as a grouping key, NULL first
    {"SELECT DATE_TRUNC('month', a) AS mo, COUNT(*) AS n FROM gqex_temporal GROUP BY mo ORDER BY "
     "mo NULLS FIRST",
     "Results (12 rows):\n"
     "+--------------------+----+\n"
     "| mo                 | n  |\n"
     "+--------------------+----+\n"
     "|                    | 2  |\n"
     "| -11673417600000000 | 1  |\n"
     "| -2206310400000000  | 1  |\n"
     "| -2203891200000000  | 1  |\n"
     "| -2678400000000     | 1  |\n"
     "| 0                  | 1  |\n"
     "| 949363200000000    | 1  |\n"
     "| 1580515200000000   | 1  |\n"
     "| 1583020800000000   | 1  |\n"
     "| 1622505600000000   | 16 |\n"
     "| 1625097600000000   | 2  |\n"
     "| 1733011200000000   | 1  |\n"
     "+--------------------+----+\n"},
    // ST_DWithin(point, constant POLYGON) as a value; the polygon as the first argument
    {"SELECT t.t_tripkey, ST_DWithin(ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 "
     "34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'), "
     "ST_GeomFromWKB(t.t_pickuploc), 0.02) AS w FROM trip AS t WHERE t.t_tripkey <= 12 ORDER BY "
     "t.t_tripkey",
     "Results (12 rows):\n"
     "+-----------+-------+\n"
     "| t_tripkey | w     |\n"
     "+-----------+-------+\n"
     "| 1         | false |\n"
     "| 2         | false |\n"
     "| 3         | false |\n"
     "| 4         | false |\n"
     "| 5         | false |\n"
     "| 6         | false |\n"
     "| 7         | false |\n"
     "| 8         | false |\n"
     "| 9         | true  |\n"
     "| 10        | false |\n"
     "| 11        | false |\n"
     "| 12        | false |\n"
     "+-----------+-------+\n"},
    // ST_DWithin with a POLYGON with a hole: inside the hole only within the distance of its
    // ring
    {"SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromText('POLYGON ((-112.3 34.9, -111.3 34.9, -111.3 35.7, -112.3 35.7, -112.3 34.9), "
     "(-112.0 35.1, -111.6 35.1, -111.6 35.5, -112.0 35.5, -112.0 35.1))'), 0.01)",
     "Results (1 rows):\n"
     "+-----+\n"
     "| n   |\n"
     "+-----+\n"
     "| 243 |\n"
     "+-----+\n"},
    // A LEFT join on ST_Within with the points preserved: points outside every zone NULL-
    // extended
    {"SELECT t.t_tripkey, z.z_zonekey FROM trip AS t LEFT JOIN zone AS z ON "
     "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) WHERE t.t_tripkey <= "
     "20 ORDER BY t.t_tripkey, z.z_zonekey",
     "Results (23 rows):\n"
     "+-----------+-----------+\n"
     "| t_tripkey | z_zonekey |\n"
     "+-----------+-----------+\n"
     "| 1         | 2         |\n"
     "| 1         | 434037    |\n"
     "| 2         | 2         |\n"
     "| 2         | 434037    |\n"
     "| 3         |           |\n"
     "| 4         |           |\n"
     "| 5         |           |\n"
     "| 6         |           |\n"
     "| 7         |           |\n"
     "| 8         |           |\n"
     "| 9         | 434037    |\n"
     "| 10        | 434037    |\n"
     "| 11        | 2         |\n"
     "| 12        | 2         |\n"
     "| 13        | 2         |\n"
     "| 14        | 2         |\n"
     "| 14        | 434037    |\n"
     "| 15        |           |\n"
     "| 16        |           |\n"
     "| 17        |           |\n"
     "| 18        |           |\n"
     "| 19        |           |\n"
     "| 20        | 434037    |\n"
     "+-----------+-----------+\n"},
    // Semantic fixture: q10's LEFT join counted. Zone 434037 matches 498 trips, zone 2 270 (one
    // probe row repeated in many pairs); every pair is kept and only the 4 zones without a trip
    // are NULL-extended
    {"SELECT COUNT(*) AS n, COUNT(t.t_tripkey) AS trips, COUNT(DISTINCT z.z_zonekey) AS zones FROM "
     "zone AS z LEFT JOIN trip AS t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromWKB(z.z_boundary))",
     "Results (1 rows):\n"
     "+-----+-------+-------+\n"
     "| n   | trips | zones |\n"
     "+-----+-------+-------+\n"
     "| 790 | 786   | 13    |\n"
     "+-----+-------+-------+\n"},
    // Semantic fixture: q10's LEFT join, count only
    {"SELECT COUNT(*) AS n FROM zone AS z LEFT JOIN trip AS t ON "
     "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
     "Results (1 rows):\n"
     "+-----+\n"
     "| n   |\n"
     "+-----+\n"
     "| 790 |\n"
     "+-----+\n"},
    // Semantic fixture: the matches per zone of q10's LEFT join (NULL-extended zones count 1
    // row, 0 trips)
    {"SELECT z.z_zonekey, COUNT(*) AS n, COUNT(t.t_tripkey) AS trips FROM zone AS z LEFT JOIN trip "
     "AS t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY "
     "z.z_zonekey ORDER BY z.z_zonekey",
     "Results (13 rows):\n"
     "+-----------+-----+-------+\n"
     "| z_zonekey | n   | trips |\n"
     "+-----------+-----+-------+\n"
     "| 2         | 270 | 270   |\n"
     "| 3         | 1   | 1     |\n"
     "| 4         | 3   | 3     |\n"
     "| 5         | 1   | 1     |\n"
     "| 6         | 2   | 2     |\n"
     "| 7         | 6   | 6     |\n"
     "| 8         | 1   | 0     |\n"
     "| 9         | 1   | 1     |\n"
     "| 10        | 1   | 0     |\n"
     "| 11        | 1   | 0     |\n"
     "| 12        | 1   | 0     |\n"
     "| 13        | 4   | 4     |\n"
     "| 434037    | 498 | 498   |\n"
     "+-----------+-----+-------+\n"},
    // Semantic fixture: a LEFT join without probe rows
    {"SELECT COUNT(*) AS n FROM (SELECT * FROM zone WHERE z_zonekey < 0) AS z LEFT JOIN trip AS t "
     "ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
     "Results (1 rows):\n"
     "+---+\n"
     "| n |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // A LEFT join on ST_Intersects of the zones with no trip: every zone NULL-extended
    {"SELECT z.z_zonekey, COUNT(t.t_tripkey) AS n FROM zone AS z LEFT JOIN (SELECT * FROM trip "
     "WHERE t_tripkey < 0) AS t ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey ORDER BY z.z_zonekey",
     "Results (13 rows):\n"
     "+-----------+---+\n"
     "| z_zonekey | n |\n"
     "+-----------+---+\n"
     "| 2         | 0 |\n"
     "| 3         | 0 |\n"
     "| 4         | 0 |\n"
     "| 5         | 0 |\n"
     "| 6         | 0 |\n"
     "| 7         | 0 |\n"
     "| 8         | 0 |\n"
     "| 9         | 0 |\n"
     "| 10        | 0 |\n"
     "| 11        | 0 |\n"
     "| 12        | 0 |\n"
     "| 13        | 0 |\n"
     "| 434037    | 0 |\n"
     "+-----------+---+\n"},
  }};
  expect_close_results(cases);
}

/**
 * Spatial T and S2b outside the scope: refused at planning (DuckDB returns a value for most), or
 * failing at execution as DuckDB fails ("Timestamp difference is out of bounds"; the INT32 sum of
 * the days, "Overflow in addition of INT32").
 */
TEST_F(QepFlightSqlTpchTest, RejectsSpatialTemporalOutsideTheScope)
{
  scoped_spatial_tables const tables;
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct rejected_case {
    std::string sql;
    std::string error;
  };
  std::string const interval =
    "(an INTERVAL) only as an output column, an ORDER BY key or the argument of AVG";
  std::string const trunc = "GQE supports date_trunc('month') only of a TIMESTAMP";
  std::vector<rejected_case> const cases{
    {"SELECT DATE_TRUNC('month', z) AS mo FROM gqex_temporal", trunc},
    {"SELECT DATE_TRUNC('month', d) AS mo FROM gqex_temporal", trunc},
    {"SELECT AVG(z - z) AS m FROM gqex_temporal", interval},
    {"SELECT AVG(DISTINCT a - b) AS m FROM gqex_temporal", interval},
    {"SELECT a - b AS iv, COUNT(*) AS n FROM gqex_temporal GROUP BY iv", interval},
    {"SELECT MIN(a - b) AS m FROM gqex_temporal", interval},
    {"SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromText('MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))'), 1.0)",
     "GQE does not support the constant expression"},
    {"SELECT COUNT(*) AS n FROM trip AS t WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, "
     "-111.9060 35.0047, -111.9060 34.7347))'))",
     "GQE supports ST_Within and ST_Intersects only of two geometry columns"},
    {"SELECT COUNT(*) AS n FROM zone AS z LEFT JOIN trip AS t ON "
     "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AND z.z_zonekey > 2",
     "in a join condition"},
    {"SELECT AVG(a - b) AS m FROM gqex_temporal_bad WHERE k = 1",
     "Timestamp difference is out of bounds"},
    {"SELECT AVG(a - b) AS m FROM gqex_temporal_bad WHERE k > 1", "Overflow in addition of INT32"},
    {"SELECT k, a - b AS d FROM gqex_temporal_bad ORDER BY k",
     "Timestamp difference is out of bounds"},
  };
  for (auto const& [sql, error] : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(error), std::string::npos) << sql << "\nOutput:\n" << output;
  }
}
/**
 * UC08 E1 (experiment/design/UC08-OOM.md, E1 r4): uc08_train's pivot shape within the harness's
 * pinned 1 GiB query pool (GQE_MAX_QUERY_MEMORY). The fold `c` has 1,875,000 groups (every
 * (order, nation, region) of the cross join); the pivot `p` projects 50 MAX(CASE ...) columns per
 * fold row (1.875M x 408 B) and its hash partial aggregate allocates one sparse INT64 column per
 * aggregate and input row (1.875M x 400 B). Together they exceed the pool, so the single-chunk
 * reader runs out of memory (06b13cf: expected in `aggregate_partial`, a GPU check). The
 * key-partitioned reader runs the pivot in key-disjoint chunks and concatenates the partials.
 * The outer query reads every pivot column (DataFusion drops unread aggregates); `orders` would
 * exceed 15000 if a key reached two partials. Rows: DuckDB 1.5.6, e1_wide_pivot_duckdb.py.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesWidePivotsWithinTheQueryPool)
{
  constexpr std::array<exact_case, 1> cases{{
    // e1_pivot_summary
    {"WITH c AS (SELECT o_orderkey, n_nationkey, r_regionkey, max(o_custkey) AS v FROM orders, "
     "nation, region GROUP BY o_orderkey, n_nationkey, r_regionkey), p AS (SELECT o_orderkey, "
     "max(CASE WHEN n_nationkey = 0 AND r_regionkey = 0 THEN v ELSE 0 END) AS m0, max(CASE WHEN "
     "n_nationkey = 0 AND r_regionkey = 1 THEN v ELSE 0 END) AS m1, max(CASE WHEN n_nationkey = 1 "
     "AND r_regionkey = 0 THEN v ELSE 0 END) AS m2, max(CASE WHEN n_nationkey = 1 AND r_regionkey "
     "= 1 THEN v ELSE 0 END) AS m3, max(CASE WHEN n_nationkey = 2 AND r_regionkey = 0 THEN v ELSE "
     "0 END) AS m4, max(CASE WHEN n_nationkey = 2 AND r_regionkey = 1 THEN v ELSE 0 END) AS m5, "
     "max(CASE WHEN n_nationkey = 3 AND r_regionkey = 0 THEN v ELSE 0 END) AS m6, max(CASE WHEN "
     "n_nationkey = 3 AND r_regionkey = 1 THEN v ELSE 0 END) AS m7, max(CASE WHEN n_nationkey = 4 "
     "AND r_regionkey = 0 THEN v ELSE 0 END) AS m8, max(CASE WHEN n_nationkey = 4 AND r_regionkey "
     "= 1 THEN v ELSE 0 END) AS m9, max(CASE WHEN n_nationkey = 5 AND r_regionkey = 0 THEN v ELSE "
     "0 END) AS m10, max(CASE WHEN n_nationkey = 5 AND r_regionkey = 1 THEN v ELSE 0 END) AS m11, "
     "max(CASE WHEN n_nationkey = 6 AND r_regionkey = 0 THEN v ELSE 0 END) AS m12, max(CASE WHEN "
     "n_nationkey = 6 AND r_regionkey = 1 THEN v ELSE 0 END) AS m13, max(CASE WHEN n_nationkey = 7 "
     "AND r_regionkey = 0 THEN v ELSE 0 END) AS m14, max(CASE WHEN n_nationkey = 7 AND r_regionkey "
     "= 1 THEN v ELSE 0 END) AS m15, max(CASE WHEN n_nationkey = 8 AND r_regionkey = 0 THEN v ELSE "
     "0 END) AS m16, max(CASE WHEN n_nationkey = 8 AND r_regionkey = 1 THEN v ELSE 0 END) AS m17, "
     "max(CASE WHEN n_nationkey = 9 AND r_regionkey = 0 THEN v ELSE 0 END) AS m18, max(CASE WHEN "
     "n_nationkey = 9 AND r_regionkey = 1 THEN v ELSE 0 END) AS m19, max(CASE WHEN n_nationkey = "
     "10 AND r_regionkey = 0 THEN v ELSE 0 END) AS m20, max(CASE WHEN n_nationkey = 10 AND "
     "r_regionkey = 1 THEN v ELSE 0 END) AS m21, max(CASE WHEN n_nationkey = 11 AND r_regionkey = "
     "0 THEN v ELSE 0 END) AS m22, max(CASE WHEN n_nationkey = 11 AND r_regionkey = 1 THEN v ELSE "
     "0 END) AS m23, max(CASE WHEN n_nationkey = 12 AND r_regionkey = 0 THEN v ELSE 0 END) AS m24, "
     "max(CASE WHEN n_nationkey = 12 AND r_regionkey = 1 THEN v ELSE 0 END) AS m25, max(CASE WHEN "
     "n_nationkey = 13 AND r_regionkey = 0 THEN v ELSE 0 END) AS m26, max(CASE WHEN n_nationkey = "
     "13 AND r_regionkey = 1 THEN v ELSE 0 END) AS m27, max(CASE WHEN n_nationkey = 14 AND "
     "r_regionkey = 0 THEN v ELSE 0 END) AS m28, max(CASE WHEN n_nationkey = 14 AND r_regionkey = "
     "1 THEN v ELSE 0 END) AS m29, max(CASE WHEN n_nationkey = 15 AND r_regionkey = 0 THEN v ELSE "
     "0 END) AS m30, max(CASE WHEN n_nationkey = 15 AND r_regionkey = 1 THEN v ELSE 0 END) AS m31, "
     "max(CASE WHEN n_nationkey = 16 AND r_regionkey = 0 THEN v ELSE 0 END) AS m32, max(CASE WHEN "
     "n_nationkey = 16 AND r_regionkey = 1 THEN v ELSE 0 END) AS m33, max(CASE WHEN n_nationkey = "
     "17 AND r_regionkey = 0 THEN v ELSE 0 END) AS m34, max(CASE WHEN n_nationkey = 17 AND "
     "r_regionkey = 1 THEN v ELSE 0 END) AS m35, max(CASE WHEN n_nationkey = 18 AND r_regionkey = "
     "0 THEN v ELSE 0 END) AS m36, max(CASE WHEN n_nationkey = 18 AND r_regionkey = 1 THEN v ELSE "
     "0 END) AS m37, max(CASE WHEN n_nationkey = 19 AND r_regionkey = 0 THEN v ELSE 0 END) AS m38, "
     "max(CASE WHEN n_nationkey = 19 AND r_regionkey = 1 THEN v ELSE 0 END) AS m39, max(CASE WHEN "
     "n_nationkey = 20 AND r_regionkey = 0 THEN v ELSE 0 END) AS m40, max(CASE WHEN n_nationkey = "
     "20 AND r_regionkey = 1 THEN v ELSE 0 END) AS m41, max(CASE WHEN n_nationkey = 21 AND "
     "r_regionkey = 0 THEN v ELSE 0 END) AS m42, max(CASE WHEN n_nationkey = 21 AND r_regionkey = "
     "1 THEN v ELSE 0 END) AS m43, max(CASE WHEN n_nationkey = 22 AND r_regionkey = 0 THEN v ELSE "
     "0 END) AS m44, max(CASE WHEN n_nationkey = 22 AND r_regionkey = 1 THEN v ELSE 0 END) AS m45, "
     "max(CASE WHEN n_nationkey = 23 AND r_regionkey = 0 THEN v ELSE 0 END) AS m46, max(CASE WHEN "
     "n_nationkey = 23 AND r_regionkey = 1 THEN v ELSE 0 END) AS m47, max(CASE WHEN n_nationkey = "
     "24 AND r_regionkey = 0 THEN v ELSE 0 END) AS m48, max(CASE WHEN n_nationkey = 24 AND "
     "r_regionkey = 1 THEN v ELSE 0 END) AS m49 FROM c GROUP BY o_orderkey) SELECT count(*) AS "
     "orders, min(o_orderkey) AS lo, max(o_orderkey) AS hi, max(m0) AS max0, max(m1) AS max1, "
     "max(m2) AS max2, max(m3) AS max3, max(m4) AS max4, max(m5) AS max5, max(m6) AS max6, max(m7) "
     "AS max7, max(m8) AS max8, max(m9) AS max9, max(m10) AS max10, max(m11) AS max11, max(m12) AS "
     "max12, max(m13) AS max13, max(m14) AS max14, max(m15) AS max15, max(m16) AS max16, max(m17) "
     "AS max17, max(m18) AS max18, max(m19) AS max19, max(m20) AS max20, max(m21) AS max21, "
     "max(m22) AS max22, max(m23) AS max23, max(m24) AS max24, max(m25) AS max25, max(m26) AS "
     "max26, max(m27) AS max27, max(m28) AS max28, max(m29) AS max29, max(m30) AS max30, max(m31) "
     "AS max31, max(m32) AS max32, max(m33) AS max33, max(m34) AS max34, max(m35) AS max35, "
     "max(m36) AS max36, max(m37) AS max37, max(m38) AS max38, max(m39) AS max39, max(m40) AS "
     "max40, max(m41) AS max41, max(m42) AS max42, max(m43) AS max43, max(m44) AS max44, max(m45) "
     "AS max45, max(m46) AS max46, max(m47) AS max47, max(m48) AS max48, max(m49) AS max49 FROM p",
     "Results (1 rows):\n"
     "+--------+----+-------+------+------+------+------+------+------+------+------+------+----"
     "--+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------"
     "+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-"
     "------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+---"
     "----+-------+-------+-------+-------+-------+-------+\n"
     "| orders | lo | hi    | max0 | max1 | max2 | max3 | max4 | max5 | max6 | max7 | max8 | max"
     "9 | max10 | max11 | max12 | max13 | max14 | max15 | max16 | max17 | max18 | max19 | max20 "
     "| max21 | max22 | max23 | max24 | max25 | max26 | max27 | max28 | max29 | max30 | max31 | "
     "max32 | max33 | max34 | max35 | max36 | max37 | max38 | max39 | max40 | max41 | max42 | ma"
     "x43 | max44 | max45 | max46 | max47 | max48 | max49 |\n"
     "+--------+----+-------+------+------+------+------+------+------+------+------+------+----"
     "--+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------"
     "+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-"
     "------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+---"
     "----+-------+-------+-------+-------+-------+-------+\n"
     "| 15000  | 1  | 60000 | 1499 | 1499 | 1499 | 1499 | 1499 | 1499 | 1499 | 1499 | 1499 | 149"
     "9 | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  "
     "| 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | "
     "1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  | 14"
     "99  | 1499  | 1499  | 1499  | 1499  | 1499  | 1499  |\n"
     "+--------+----+-------+------+------+------+------+------+------+------+------+------+----"
     "--+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------"
     "+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-"
     "------+-------+-------+-------+-------+-------+-------+-------+-------+-------+-------+---"
     "----+-------+-------+-------+-------+-------+-------+\n"},
  }};
  expect_exact_results(cases);
}


/**
 * @brief F27b: the bidirectional shortest-path searches of SNB bi-19 and bi-20, verbatim over a
 * graph of the nations, pass gqe-cli's guard: its DISTINCT ON keys come through the work table of
 * the recursive CTE (truth values `dir` and `dead`, the BIGINT ends, the path weight `w`, a DOUBLE
 * in bi-19), and bi-20's FROM-less source and `SELECT 1 WHERE EXISTS (...)` are literal sources.
 * No iteration has a tie in the DISTINCT ON (checked by the script). Expected rows from DuckDB
 * 1.5.6 over gqex_tpch_sf0.01 (test/resource/gqex_tpch_sf0.01/f27b_recursive_guard_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesRecursiveSearches)
{
  constexpr std::array<exact_case, 6> cases{{
    // f27b_bi19_one_pair
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, CAST(a.n_nationkey "
     "+ b.n_nationkey AS DOUBLE) / 7 FROM nation AS a JOIN nation AS b ON a.n_regionkey = "
     "b.n_regionkey AND a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, "
     "b.n_nationkey, CAST(b.n_nationkey AS DOUBLE) / 3 FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey = 0), dsts (t) AS (SELECT n_nationkey FROM nation "
     "WHERE n_nationkey = 24), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, "
     "0::DOUBLE PRECISION, false, 0 FROM srcs UNION ALL SELECT true, t, t, 0::DOUBLE PRECISION, "
     "false, 0 FROM dsts) UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * "
     "FROM ss WHERE dead = false ORDER BY w LIMIT 3), newPoints (dir, gsrc, dst, w, dead) AS "
     "(SELECT e.dir, e.gsrc AS gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN "
     "toExplore AS e ON (e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT "
     "* FROM toExplore AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS "
     "o), fullTable AS (SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints "
     "ORDER BY dir, gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable "
     "AS l, fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, "
     "gsrc, dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 "
     "AS iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, "
     "dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) "
     "FROM shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss "
     "AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT "
     "* FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY f, t",
     "Results (1 rows):\n"
     "+---+----+-------------------+\n"
     "| f | t  | w                 |\n"
     "+---+----+-------------------+\n"
     "| 0 | 24 | 3.904761904761905 |\n"
     "+---+----+-------------------+\n"},
    // f27b_bi19_region
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, CAST(a.n_nationkey "
     "+ b.n_nationkey AS DOUBLE) / 7 FROM nation AS a JOIN nation AS b ON a.n_regionkey = "
     "b.n_regionkey AND a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, "
     "b.n_nationkey, CAST(b.n_nationkey AS DOUBLE) / 3 FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT "
     "n_nationkey FROM nation WHERE n_regionkey = 1), dsts (t) AS (SELECT n_nationkey FROM nation "
     "WHERE n_nationkey IN (12, 20)), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, "
     "f, 0::DOUBLE PRECISION, false, 0 FROM srcs UNION ALL SELECT true, t, t, 0::DOUBLE PRECISION, "
     "false, 0 FROM dsts) UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * "
     "FROM ss WHERE dead = false ORDER BY w LIMIT 4), newPoints (dir, gsrc, dst, w, dead) AS "
     "(SELECT e.dir, e.gsrc AS gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN "
     "toExplore AS e ON (e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT "
     "* FROM toExplore AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS "
     "o), fullTable AS (SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints "
     "ORDER BY dir, gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable "
     "AS l, fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, "
     "gsrc, dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 "
     "AS iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, "
     "dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) "
     "FROM shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss "
     "AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT "
     "* FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY f, t",
     "Results (1 rows):\n"
     "+---+----+-------------------+\n"
     "| f | t  | w                 |\n"
     "+---+----+-------------------+\n"
     "| 3 | 20 | 4.761904761904762 |\n"
     "+---+----+-------------------+\n"},
    // f27b_bi20_region
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_nationkey + "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_nationkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 0::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_regionkey = 3), anyPath (pos) AS (SELECT f FROM srcs UNION "
     "(WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT EXISTS "
     "(SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE EXISTS "
     "(SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, w, dead, "
     "iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathExists) "
     "UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathExists)) "
     "UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = "
     "false ORDER BY w LIMIT 3), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS "
     "gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN toExplore AS e ON (e.dst "
     "= p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e "
     "WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS "
     "(SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, "
     "gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, "
     "fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, "
     "dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS "
     "iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, "
     "w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM "
     "shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r "
     "WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT t, w "
     "FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (1 rows):\n"
     "+---+----+\n"
     "| t | w  |\n"
     "+---+----+\n"
     "| 6 | 11 |\n"
     "+---+----+\n"},
    // f27b_bi20_two
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_nationkey + "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_nationkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 7::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey IN (2, 21)), anyPath (pos) AS (SELECT f FROM srcs "
     "UNION (WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT "
     "EXISTS (SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE "
     "EXISTS (SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, "
     "w, dead, iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM "
     "pathExists) UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM "
     "pathExists)) UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss "
     "WHERE dead = false ORDER BY w LIMIT 1000), newPoints (dir, gsrc, dst, w, dead) AS (SELECT "
     "e.dir, e.gsrc AS gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN "
     "toExplore AS e ON (e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT "
     "* FROM toExplore AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS "
     "o), fullTable AS (SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints "
     "ORDER BY dir, gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable "
     "AS l, fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, "
     "gsrc, dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 "
     "AS iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, "
     "dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) "
     "FROM shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss "
     "AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT "
     "t, w FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (1 rows):\n"
     "+---+----+\n"
     "| t | w  |\n"
     "+---+----+\n"
     "| 2 | 38 |\n"
     "+---+----+\n"},
    // f27b_bi20_same
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_nationkey + "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_nationkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 5::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey = 5), anyPath (pos) AS (SELECT f FROM srcs UNION "
     "(WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT EXISTS "
     "(SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE EXISTS "
     "(SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, w, dead, "
     "iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathExists) "
     "UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathExists)) "
     "UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = "
     "false ORDER BY w LIMIT 2), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS "
     "gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN toExplore AS e ON (e.dst "
     "= p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e "
     "WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS "
     "(SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, "
     "gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, "
     "fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, "
     "dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS "
     "iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, "
     "w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM "
     "shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r "
     "WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT t, w "
     "FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| t | w |\n"
     "+---+---+\n"
     "| 5 | 0 |\n"
     "+---+---+\n"},
    // f27b_bi20_no_path
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_nationkey + "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_nationkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 3::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey > 30), anyPath (pos) AS (SELECT f FROM srcs UNION "
     "(WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT EXISTS "
     "(SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE EXISTS "
     "(SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, w, dead, "
     "iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathExists) "
     "UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathExists)) "
     "UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = "
     "false ORDER BY w LIMIT 1000), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc "
     "AS gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN toExplore AS e ON "
     "(e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore "
     "AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS "
     "(SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, "
     "gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, "
     "fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, "
     "dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS "
     "iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, "
     "w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM "
     "shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r "
     "WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT t, w "
     "FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (0 rows):\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F27-U: a DISTINCT ON whose select items are all ON or ORDER BY expressions, over rows
 * that tie on all of them (identical output rows, whichever DuckDB keeps; F23b's ROW_NUMBER raised
 * on them). gqe-cli plans the window over the distinct rows of the keys. VARCHAR ties, a DOUBLE
 * order key, and SNB bi-20's search over a nation graph with identical newPoints rows in several
 * iterations (bi-20b's case). Expected rows from DuckDB 1.5.6 over gqex_tpch_sf0.01
 * (test/resource/gqex_tpch_sf0.01/f27u_distinct_keys_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesDistinctOnOverIdenticalRows)
{
  constexpr std::array<exact_case, 5> cases{{
    // f27u_varchar_ties
    {"SELECT count(*) AS n, sum(x.o_custkey) AS c, sum(CASE WHEN x.o_orderstatus = 'F' THEN 1 ELSE "
     "0 END) AS f FROM (SELECT DISTINCT ON (o_custkey) o_custkey, o_orderstatus FROM orders ORDER "
     "BY o_custkey, o_orderstatus DESC) AS x",
     "Results (1 rows):\n"
     "+------+--------+---+\n"
     "| n    | c      | f |\n"
     "+------+--------+---+\n"
     "| 1000 | 750000 | 2 |\n"
     "+------+--------+---+\n"},
    // f27u_double_ties
    {"SELECT count(*) AS n, sum(c_nationkey) AS k, sum(x) AS sx FROM (SELECT DISTINCT ON "
     "(c_nationkey) c_nationkey, x FROM (SELECT c_nationkey, CAST(c_nationkey AS DOUBLE) / 4 AS x "
     "FROM customer) AS s ORDER BY c_nationkey, x DESC) AS d",
     "Results (1 rows):\n"
     "+----+-----+------+\n"
     "| n  | k   | sx   |\n"
     "+----+-----+------+\n"
     "| 25 | 300 | 75.0 |\n"
     "+----+-----+------+\n"},
    // f27u_bi20_region (groups of identical newPoints rows per iteration: [0, 5, 0, 3, 0])
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_regionkey + "
     "b.n_regionkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_regionkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 0::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_regionkey = 3), anyPath (pos) AS (SELECT f FROM srcs UNION "
     "(WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT EXISTS "
     "(SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE EXISTS "
     "(SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, w, dead, "
     "iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathExists) "
     "UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathExists)) "
     "UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = "
     "false ORDER BY w LIMIT 3), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS "
     "gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN toExplore AS e ON (e.dst "
     "= p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e "
     "WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS "
     "(SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, "
     "gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, "
     "fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, "
     "dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS "
     "iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, "
     "w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM "
     "shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r "
     "WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT t, w "
     "FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (1 rows):\n"
     "+---+---+\n"
     "| t | w |\n"
     "+---+---+\n"
     "| 6 | 3 |\n"
     "+---+---+\n"},
    // f27u_bi20_two (groups of identical newPoints rows per iteration: [0, 5, 5, 0])
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_regionkey + "
     "b.n_regionkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_regionkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 7::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey IN (2, 21)), anyPath (pos) AS (SELECT f FROM srcs "
     "UNION (WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT "
     "EXISTS (SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE "
     "EXISTS (SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, "
     "w, dead, iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM "
     "pathExists) UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM "
     "pathExists)) UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss "
     "WHERE dead = false ORDER BY w LIMIT 4), newPoints (dir, gsrc, dst, w, dead) AS (SELECT "
     "e.dir, e.gsrc AS gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN "
     "toExplore AS e ON (e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT "
     "* FROM toExplore AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS "
     "o), fullTable AS (SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints "
     "ORDER BY dir, gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable "
     "AS l, fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, "
     "gsrc, dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 "
     "AS iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, "
     "dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) "
     "FROM shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss "
     "AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT "
     "t, w FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (1 rows):\n"
     "+----+---+\n"
     "| t  | w |\n"
     "+----+---+\n"
     "| 21 | 9 |\n"
     "+----+---+\n"},
    // f27u_bi20_one (groups of identical newPoints rows per iteration: [0, 3, 3, 0])
    {"WITH RECURSIVE pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, a.n_regionkey + "
     "b.n_regionkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey, b.n_regionkey "
     "+ a.n_regionkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND "
     "a.n_regionkey <> b.n_regionkey), srcs (f) AS (SELECT 1::BIGINT), dsts (t) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey = 23), anyPath (pos) AS (SELECT f FROM srcs UNION "
     "(WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND NOT EXISTS "
     "(SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE EXISTS "
     "(SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), shorts (dir, gsrc, dst, w, dead, "
     "iter) AS ((SELECT false, f, f, 0, false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathExists) "
     "UNION ALL SELECT true, t, t, 0, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathExists)) "
     "UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = "
     "false ORDER BY w LIMIT 2), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS "
     "gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN toExplore AS e ON (e.dst "
     "= p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e "
     "WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS "
     "(SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, "
     "gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, "
     "fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, "
     "dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS "
     "iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, "
     "w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM "
     "shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r "
     "WHERE l.dir = false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT t, w "
     "FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY t LIMIT 20",
     "Results (1 rows):\n"
     "+----+---+\n"
     "| t  | w |\n"
     "+----+---+\n"
     "| 23 | 6 |\n"
     "+----+---+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F27-U: GQE's DISTINCT compares DOUBLE keys by their bits, DuckDB's takes -0.0 as 0.0 and
 * NaN as NaN. The ordered window over the distinct rows orders by every DOUBLE key, and the engine
 * refuses a NaN, an infinity or -0.0 in a FLOAT64 order key on the GPU, so such keys fail instead
 * of being kept twice (DuckDB 1.5.6 returns 25 rows for each case;
 * test/resource/gqex_tpch_sf0.01/f27u_distinct_keys_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, RejectsDistinctOnOverNonFiniteDoubles)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<std::string_view, 2> cases{{
    // f27u_negative_zero (DuckDB 1.5.6: [(25,)])
    "SELECT count(*) AS n FROM (SELECT DISTINCT ON (c_nationkey) c_nationkey, z FROM (SELECT "
    "c_nationkey, CAST(c_nationkey - c_nationkey AS DOUBLE) / CAST(c_nationkey - c_custkey AS "
    "DOUBLE) AS z FROM customer WHERE c_custkey > 30) AS s ORDER BY c_nationkey, z) AS d",
    // f27u_nan (DuckDB 1.5.6: [(25,)])
    "SELECT count(*) AS n FROM (SELECT DISTINCT ON (c_nationkey) c_nationkey, z FROM (SELECT "
    "c_nationkey, CAST(c_nationkey - c_nationkey AS DOUBLE) / CAST(c_custkey - c_custkey AS "
    "DOUBLE) AS z FROM customer) AS s ORDER BY c_nationkey, z) AS d",
  }};
  for (auto const& sql : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("holds a NaN, an infinity or -0.0"), std::string::npos)
      << sql << "\nOutput:\n" << output;
  }
}

/**
 * @brief F27d: literal rows, which gqe-cli sends as a Substrait VirtualTable (VALUES, a FROM-less
 * SELECT; SNB bi-15/bi-20's `srcs (f) AS (SELECT 15393162811012::BIGINT)` and
 * `SELECT 1 WHERE EXISTS (...)`). GQE computes each row on the task managers as a projection of
 * the literals over a keyless COUNT(*) of an empty temporary table; no row is made on the host.
 * Expected rows from DuckDB 1.5.6 over gqex_tpch_sf0.01
 * (test/resource/gqex_tpch_sf0.01/f27d_virtual_tables_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesVirtualTables)
{
  constexpr std::array<exact_case, 8> cases{{
    // f27d_select_literals
    {"SELECT 1 AS a, CAST(15393162811012 AS BIGINT) AS b, 'x' AS c",
     "Results (1 rows):\n"
     "+---+----------------+---+\n"
     "| a | b              | c |\n"
     "+---+----------------+---+\n"
     "| 1 | 15393162811012 | x |\n"
     "+---+----------------+---+\n"},
    // f27d_values
    {"SELECT k, s FROM (VALUES (1, 'a'), (2, 'b'), (3, NULL)) AS t(k, s) ORDER BY k",
     "Results (3 rows):\n"
     "+---+---+\n"
     "| k | s |\n"
     "+---+---+\n"
     "| 1 | a |\n"
     "| 2 | b |\n"
     "| 3 |   |\n"
     "+---+---+\n"},
    // f27d_values_date
    {"SELECT k + 1 AS k1, d FROM (VALUES (1, DATE '2020-01-02'), (5, NULL)) AS t(k, d) ORDER BY k1",
     "Results (2 rows):\n"
     "+----+------------+\n"
     "| k1 | d          |\n"
     "+----+------------+\n"
     "| 2  | 2020-01-02 |\n"
     "| 6  |            |\n"
     "+----+------------+\n"},
    // f27d_cte_join
    {"WITH s(f) AS (SELECT CAST(7 AS BIGINT)) SELECT n_name FROM nation, s WHERE n_nationkey = s.f",
     "Results (1 rows):\n"
     "+---------+\n"
     "| n_name  |\n"
     "+---------+\n"
     "| GERMANY |\n"
     "+---------+\n"},
    // f27d_exists_right
    {"SELECT count(*) AS n FROM nation WHERE EXISTS (SELECT 1 WHERE 1 = 1)",
     "Results (1 rows):\n"
     "+----+\n"
     "| n  |\n"
     "+----+\n"
     "| 25 |\n"
     "+----+\n"},
    // f27d_exists_left
    {"SELECT 1 AS one WHERE EXISTS (SELECT 1 FROM nation WHERE n_nationkey = 3)",
     "Results (1 rows):\n"
     "+-----+\n"
     "| one |\n"
     "+-----+\n"
     "| 1   |\n"
     "+-----+\n"},
    // f27d_union
    {"SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 2) AS u ORDER BY x",
     "Results (2 rows):\n"
     "+---+\n"
     "| x |\n"
     "+---+\n"
     "| 1 |\n"
     "| 2 |\n"
     "+---+\n"},
    // f27d_recursive
    {"WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT count(*) "
     "AS c, sum(n) AS s FROM t",
     "Results (1 rows):\n"
     "+---+----+\n"
     "| c | s  |\n"
     "+---+----+\n"
     "| 5 | 15 |\n"
     "+---+----+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F27d: a VirtualTable of more than 64 rows is refused (each row is one projection under a
 * UNION ALL).
 */
TEST_F(QepFlightSqlTpchTest, RejectsLargeVirtualTables)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  std::string sql = "SELECT count(*) AS n, sum(k) AS s FROM (VALUES ";
  for (int i = 0; i < 65; ++i) {
    sql += std::format("{}({})", i == 0 ? "" : ", ", i);
  }
  sql += ") AS t(k)";
  auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
  EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
  EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
  EXPECT_NE(output.find("of at most 64 rows, not 65"), std::string::npos) << sql << "\nOutput:\n"
                                                                          << output;
}

/**
 * @brief F27e (SNB bi-15a/b): `least` and `greatest` of integer and VARCHAR keys, which gqe-cli
 * writes as nested CASEs (the smallest/largest non-NULL argument, as DuckDB), a LEFT join on
 * `least(...) = lo AND greatest(...) = hi` over an aggregate grouped by them (bi-15's `path`
 * over `mm`), whose computed keys gqe-cli projects below the join, and a semi and an anti join on
 * computed keys. Expected rows from DuckDB 1.5.6 over gqex_tpch_sf0.01
 * (test/resource/gqex_tpch_sf0.01/f27e_least_greatest_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesLeastGreatest)
{
  constexpr std::array<exact_case, 3> cases{{
    // f27e_least_greatest
    {"SELECT n_nationkey, least(n_nationkey, n_regionkey) AS l, greatest(n_nationkey, n_regionkey) "
     "AS g, least(n_name, r_name) AS ln, greatest(n_name, r_name) AS gn FROM nation JOIN region ON "
     "n_regionkey = r_regionkey ORDER BY n_nationkey",
     "Results (25 rows):\n"
     "+-------------+---+----+-------------+----------------+\n"
     "| n_nationkey | l | g  | ln          | gn             |\n"
     "+-------------+---+----+-------------+----------------+\n"
     "| 0           | 0 | 0  | AFRICA      | ALGERIA        |\n"
     "| 1           | 1 | 1  | AMERICA     | ARGENTINA      |\n"
     "| 2           | 1 | 2  | AMERICA     | BRAZIL         |\n"
     "| 3           | 1 | 3  | AMERICA     | CANADA         |\n"
     "| 4           | 4 | 4  | EGYPT       | MIDDLE EAST    |\n"
     "| 5           | 0 | 5  | AFRICA      | ETHIOPIA       |\n"
     "| 6           | 3 | 6  | EUROPE      | FRANCE         |\n"
     "| 7           | 3 | 7  | EUROPE      | GERMANY        |\n"
     "| 8           | 2 | 8  | ASIA        | INDIA          |\n"
     "| 9           | 2 | 9  | ASIA        | INDONESIA      |\n"
     "| 10          | 4 | 10 | IRAN        | MIDDLE EAST    |\n"
     "| 11          | 4 | 11 | IRAQ        | MIDDLE EAST    |\n"
     "| 12          | 2 | 12 | ASIA        | JAPAN          |\n"
     "| 13          | 4 | 13 | JORDAN      | MIDDLE EAST    |\n"
     "| 14          | 0 | 14 | AFRICA      | KENYA          |\n"
     "| 15          | 0 | 15 | AFRICA      | MOROCCO        |\n"
     "| 16          | 0 | 16 | AFRICA      | MOZAMBIQUE     |\n"
     "| 17          | 1 | 17 | AMERICA     | PERU           |\n"
     "| 18          | 2 | 18 | ASIA        | CHINA          |\n"
     "| 19          | 3 | 19 | EUROPE      | ROMANIA        |\n"
     "| 20          | 4 | 20 | MIDDLE EAST | SAUDI ARABIA   |\n"
     "| 21          | 2 | 21 | ASIA        | VIETNAM        |\n"
     "| 22          | 3 | 22 | EUROPE      | RUSSIA         |\n"
     "| 23          | 3 | 23 | EUROPE      | UNITED KINGDOM |\n"
     "| 24          | 1 | 24 | AMERICA     | UNITED STATES  |\n"
     "+-------------+---+----+-------------+----------------+\n"},
    // f27e_least_join
    {"SELECT n.n_nationkey, x.c FROM nation AS n LEFT JOIN (SELECT least(c_nationkey, s_nationkey) "
     "AS lo, greatest(c_nationkey, s_nationkey) AS hi, count(*) AS c FROM customer JOIN supplier "
     "ON c_custkey = s_suppkey GROUP BY lo, hi) AS x ON least(n.n_nationkey, n.n_regionkey) = x.lo "
     "AND greatest(n.n_nationkey, n.n_regionkey) = x.hi ORDER BY n.n_nationkey",
     "Results (25 rows):\n"
     "+-------------+---+\n"
     "| n_nationkey | c |\n"
     "+-------------+---+\n"
     "| 0           |   |\n"
     "| 1           | 1 |\n"
     "| 2           |   |\n"
     "| 3           |   |\n"
     "| 4           |   |\n"
     "| 5           |   |\n"
     "| 6           |   |\n"
     "| 7           |   |\n"
     "| 8           | 2 |\n"
     "| 9           |   |\n"
     "| 10          |   |\n"
     "| 11          |   |\n"
     "| 12          |   |\n"
     "| 13          |   |\n"
     "| 14          | 2 |\n"
     "| 15          |   |\n"
     "| 16          | 1 |\n"
     "| 17          | 1 |\n"
     "| 18          | 1 |\n"
     "| 19          |   |\n"
     "| 20          | 1 |\n"
     "| 21          |   |\n"
     "| 22          | 2 |\n"
     "| 23          |   |\n"
     "| 24          |   |\n"
     "+-------------+---+\n"},
    // f27e_semi_anti
    {"SELECT n_nationkey, n_name FROM nation WHERE EXISTS (SELECT 1 FROM region WHERE r_regionkey "
     "= least(n_nationkey, n_regionkey)) AND NOT EXISTS (SELECT 1 FROM supplier WHERE s_suppkey = "
     "greatest(n_nationkey, n_regionkey)) ORDER BY n_nationkey",
     "Results (1 rows):\n"
     "+-------------+---------+\n"
     "| n_nationkey | n_name  |\n"
     "+-------------+---------+\n"
     "| 0           | ALGERIA |\n"
     "+-------------+---------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F27e: SNB bi-15's search, verbatim from `mm` on (its last SELECT aliased `w`), over a
 * graph of the nations: Person_knows_Person, Message and Forum are CTEs over nation, orders and
 * customer. The path weights 10.0 / (coalesce(w, 0) + 10) come from a LEFT join on least/greatest
 * keys and an INT64 SUM plus a literal. toExplore's `ORDER BY w LIMIT n` cuts through equal weights
 * in several iterations (counted per case): the script replays every case with three total orders
 * of those rows and with DuckDB at 1 and 4 threads, and asserts one result (bi-15's result is the
 * shortest path weight, which no tie order changes: design F27-RECURSIVE-CTE.md §12).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesWeightedSearches)
{
  constexpr std::array<exact_case, 5> cases{{
    // 23 iterations, 1 with toExplore ties at its limit
    // f27e_bi15_long
    {"WITH RECURSIVE Person_knows_Person (person1id, person2id) AS (SELECT a.n_nationkey, "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey FROM nation AS "
     "a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey "
     "UNION ALL SELECT b.n_nationkey, a.n_nationkey FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), Forum (id, "
     "creationDate) AS (SELECT o_orderkey, o_orderdate FROM orders), Message (MessageId, "
     "CreatorPersonId, ParentMessageId, containerforumid) AS (SELECT o_orderkey, c_nationkey, CASE "
     "WHEN o_orderstatus = 'F' THEN NULL ELSE o_custkey END, o_orderkey FROM orders JOIN customer "
     "ON o_custkey = c_custkey), srcs (f) AS (SELECT 7::BIGINT), dsts (t) AS (SELECT 21::BIGINT), "
     "myForums (id) AS (SELECT id FROM Forum AS f WHERE f.creationDate BETWEEN '1992-01-01'::DATE "
     "AND '1998-12-31'::DATE), mm AS (SELECT least(msg.CreatorPersonId, reply.CreatorPersonId) AS "
     "src, greatest(msg.CreatorPersonId, reply.CreatorPersonId) AS dst, sum(CASE WHEN "
     "msg.ParentMessageId IS NULL THEN 10 ELSE 5 END) AS w FROM Person_knows_Person AS pp, Message "
     "AS msg, Message AS reply WHERE true AND pp.person1id = msg.CreatorPersonId AND pp.person2id "
     "= reply.CreatorPersonId AND reply.ParentMessageId = msg.MessageId AND EXISTS (SELECT * FROM "
     "myForums AS f WHERE f.id = msg.containerforumid) AND EXISTS (SELECT * FROM myForums AS f "
     "WHERE f.id = reply.containerforumid) GROUP BY src, dst), path (src, dst, w) AS (SELECT "
     "pp.person1id, pp.person2id, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM "
     "Person_knows_Person AS pp LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND "
     "greatest(pp.person1id, pp.person2id) = mm.dst), pexists (src, dir) AS ((SELECT f, true FROM "
     "srcs UNION ALL SELECT t, false FROM dsts) UNION (WITH ss (src, dir) AS (SELECT src, dir FROM "
     "pexists), ns (src, dir) AS (SELECT p.dst, ss.dir FROM ss, path AS p WHERE ss.src = p.src), "
     "bb (src, dir) AS (SELECT src, dir FROM ns UNION ALL SELECT src, dir FROM ss), found AS "
     "(SELECT 1 FROM bb AS b1, bb AS b2 WHERE b1.dir AND (NOT b2.dir) AND b1.src = b2.src) SELECT "
     "src, dir FROM ns WHERE NOT EXISTS (SELECT 1 FROM found) UNION ALL SELECT -1, true WHERE "
     "EXISTS (SELECT 1 FROM found))), pathfound (c) AS (SELECT 1 FROM pexists WHERE src = -1 AND "
     "dir), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE PRECISION, "
     "false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathfound) UNION ALL SELECT true, t, t, "
     "0::DOUBLE PRECISION, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathfound)) UNION ALL "
     "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false ORDER "
     "BY w LIMIT 1), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, p.dst "
     "AS dst, e.w + p.w AS w, false AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = p.src) "
     "UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE e.dir "
     "= o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT DISTINCT "
     "ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, w, dead "
     "DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS r WHERE l.dir "
     "= false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w "
     "> (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT "
     "iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, "
     "w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM shorts)), results (f, t, w) AS "
     "(SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = "
     "true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) AS w FROM "
     "results",
     "Results (1 rows):\n"
     "+--------------------+\n"
     "| w                  |\n"
     "+--------------------+\n"
     "| 1.0118596203546142 |\n"
     "+--------------------+\n"},
    // 10 iterations, 1 with toExplore ties at its limit
    // f27e_bi15_mid
    {"WITH RECURSIVE Person_knows_Person (person1id, person2id) AS (SELECT a.n_nationkey, "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey FROM nation AS "
     "a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey "
     "UNION ALL SELECT b.n_nationkey, a.n_nationkey FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), Forum (id, "
     "creationDate) AS (SELECT o_orderkey, o_orderdate FROM orders), Message (MessageId, "
     "CreatorPersonId, ParentMessageId, containerforumid) AS (SELECT o_orderkey, c_nationkey, CASE "
     "WHEN o_orderstatus = 'F' THEN NULL ELSE o_custkey END, o_orderkey FROM orders JOIN customer "
     "ON o_custkey = c_custkey), srcs (f) AS (SELECT 1::BIGINT), dsts (t) AS (SELECT 12::BIGINT), "
     "myForums (id) AS (SELECT id FROM Forum AS f WHERE f.creationDate BETWEEN '1994-01-01'::DATE "
     "AND '1996-12-31'::DATE), mm AS (SELECT least(msg.CreatorPersonId, reply.CreatorPersonId) AS "
     "src, greatest(msg.CreatorPersonId, reply.CreatorPersonId) AS dst, sum(CASE WHEN "
     "msg.ParentMessageId IS NULL THEN 10 ELSE 5 END) AS w FROM Person_knows_Person AS pp, Message "
     "AS msg, Message AS reply WHERE true AND pp.person1id = msg.CreatorPersonId AND pp.person2id "
     "= reply.CreatorPersonId AND reply.ParentMessageId = msg.MessageId AND EXISTS (SELECT * FROM "
     "myForums AS f WHERE f.id = msg.containerforumid) AND EXISTS (SELECT * FROM myForums AS f "
     "WHERE f.id = reply.containerforumid) GROUP BY src, dst), path (src, dst, w) AS (SELECT "
     "pp.person1id, pp.person2id, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM "
     "Person_knows_Person AS pp LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND "
     "greatest(pp.person1id, pp.person2id) = mm.dst), pexists (src, dir) AS ((SELECT f, true FROM "
     "srcs UNION ALL SELECT t, false FROM dsts) UNION (WITH ss (src, dir) AS (SELECT src, dir FROM "
     "pexists), ns (src, dir) AS (SELECT p.dst, ss.dir FROM ss, path AS p WHERE ss.src = p.src), "
     "bb (src, dir) AS (SELECT src, dir FROM ns UNION ALL SELECT src, dir FROM ss), found AS "
     "(SELECT 1 FROM bb AS b1, bb AS b2 WHERE b1.dir AND (NOT b2.dir) AND b1.src = b2.src) SELECT "
     "src, dir FROM ns WHERE NOT EXISTS (SELECT 1 FROM found) UNION ALL SELECT -1, true WHERE "
     "EXISTS (SELECT 1 FROM found))), pathfound (c) AS (SELECT 1 FROM pexists WHERE src = -1 AND "
     "dir), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE PRECISION, "
     "false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathfound) UNION ALL SELECT true, t, t, "
     "0::DOUBLE PRECISION, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathfound)) UNION ALL "
     "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false ORDER "
     "BY w LIMIT 1), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, p.dst "
     "AS dst, e.w + p.w AS w, false AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = p.src) "
     "UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE e.dir "
     "= o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT DISTINCT "
     "ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, w, dead "
     "DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS r WHERE l.dir "
     "= false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w "
     "> (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT "
     "iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, "
     "w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM shorts)), results (f, t, w) AS "
     "(SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = "
     "true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) AS w FROM "
     "results",
     "Results (1 rows):\n"
     "+------------------+\n"
     "| w                |\n"
     "+------------------+\n"
     "| 1.53015873015873 |\n"
     "+------------------+\n"},
    // 20 iterations, 7 with toExplore ties at its limit
    // f27e_bi15_ties
    {"WITH RECURSIVE Person_knows_Person (person1id, person2id) AS (SELECT a.n_nationkey, "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey FROM nation AS "
     "a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey "
     "UNION ALL SELECT b.n_nationkey, a.n_nationkey FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), Forum (id, "
     "creationDate) AS (SELECT o_orderkey, o_orderdate FROM orders), Message (MessageId, "
     "CreatorPersonId, ParentMessageId, containerforumid) AS (SELECT o_orderkey, c_nationkey, CASE "
     "WHEN o_orderstatus = 'F' THEN NULL ELSE o_custkey END, o_orderkey FROM orders JOIN customer "
     "ON o_custkey = c_custkey), srcs (f) AS (SELECT 5::BIGINT), dsts (t) AS (SELECT 22::BIGINT), "
     "myForums (id) AS (SELECT id FROM Forum AS f WHERE f.creationDate BETWEEN '1994-01-01'::DATE "
     "AND '1996-12-31'::DATE), mm AS (SELECT least(msg.CreatorPersonId, reply.CreatorPersonId) AS "
     "src, greatest(msg.CreatorPersonId, reply.CreatorPersonId) AS dst, sum(CASE WHEN "
     "msg.ParentMessageId IS NULL THEN 10 ELSE 5 END) AS w FROM Person_knows_Person AS pp, Message "
     "AS msg, Message AS reply WHERE true AND pp.person1id = msg.CreatorPersonId AND pp.person2id "
     "= reply.CreatorPersonId AND reply.ParentMessageId = msg.MessageId AND EXISTS (SELECT * FROM "
     "myForums AS f WHERE f.id = msg.containerforumid) AND EXISTS (SELECT * FROM myForums AS f "
     "WHERE f.id = reply.containerforumid) GROUP BY src, dst), path (src, dst, w) AS (SELECT "
     "pp.person1id, pp.person2id, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM "
     "Person_knows_Person AS pp LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND "
     "greatest(pp.person1id, pp.person2id) = mm.dst), pexists (src, dir) AS ((SELECT f, true FROM "
     "srcs UNION ALL SELECT t, false FROM dsts) UNION (WITH ss (src, dir) AS (SELECT src, dir FROM "
     "pexists), ns (src, dir) AS (SELECT p.dst, ss.dir FROM ss, path AS p WHERE ss.src = p.src), "
     "bb (src, dir) AS (SELECT src, dir FROM ns UNION ALL SELECT src, dir FROM ss), found AS "
     "(SELECT 1 FROM bb AS b1, bb AS b2 WHERE b1.dir AND (NOT b2.dir) AND b1.src = b2.src) SELECT "
     "src, dir FROM ns WHERE NOT EXISTS (SELECT 1 FROM found) UNION ALL SELECT -1, true WHERE "
     "EXISTS (SELECT 1 FROM found))), pathfound (c) AS (SELECT 1 FROM pexists WHERE src = -1 AND "
     "dir), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE PRECISION, "
     "false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathfound) UNION ALL SELECT true, t, t, "
     "0::DOUBLE PRECISION, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathfound)) UNION ALL "
     "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false ORDER "
     "BY w LIMIT 1), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, p.dst "
     "AS dst, e.w + p.w AS w, false AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = p.src) "
     "UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE e.dir "
     "= o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT DISTINCT "
     "ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, w, dead "
     "DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS r WHERE l.dir "
     "= false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w "
     "> (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT "
     "iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, "
     "w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM shorts)), results (f, t, w) AS "
     "(SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = "
     "true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) AS w FROM "
     "results",
     "Results (1 rows):\n"
     "+-----+\n"
     "| w   |\n"
     "+-----+\n"
     "| 2.0 |\n"
     "+-----+\n"},
    // 4 iterations, 0 with toExplore ties at its limit
    // f27e_bi15_short
    {"WITH RECURSIVE Person_knows_Person (person1id, person2id) AS (SELECT a.n_nationkey, "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey FROM nation AS "
     "a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey "
     "UNION ALL SELECT b.n_nationkey, a.n_nationkey FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), Forum (id, "
     "creationDate) AS (SELECT o_orderkey, o_orderdate FROM orders), Message (MessageId, "
     "CreatorPersonId, ParentMessageId, containerforumid) AS (SELECT o_orderkey, c_nationkey, CASE "
     "WHEN o_orderstatus = 'F' THEN NULL ELSE o_custkey END, o_orderkey FROM orders JOIN customer "
     "ON o_custkey = c_custkey), srcs (f) AS (SELECT 3::BIGINT), dsts (t) AS (SELECT 18::BIGINT), "
     "myForums (id) AS (SELECT id FROM Forum AS f WHERE f.creationDate BETWEEN '1992-01-01'::DATE "
     "AND '1998-12-31'::DATE), mm AS (SELECT least(msg.CreatorPersonId, reply.CreatorPersonId) AS "
     "src, greatest(msg.CreatorPersonId, reply.CreatorPersonId) AS dst, sum(CASE WHEN "
     "msg.ParentMessageId IS NULL THEN 10 ELSE 5 END) AS w FROM Person_knows_Person AS pp, Message "
     "AS msg, Message AS reply WHERE true AND pp.person1id = msg.CreatorPersonId AND pp.person2id "
     "= reply.CreatorPersonId AND reply.ParentMessageId = msg.MessageId AND EXISTS (SELECT * FROM "
     "myForums AS f WHERE f.id = msg.containerforumid) AND EXISTS (SELECT * FROM myForums AS f "
     "WHERE f.id = reply.containerforumid) GROUP BY src, dst), path (src, dst, w) AS (SELECT "
     "pp.person1id, pp.person2id, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM "
     "Person_knows_Person AS pp LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND "
     "greatest(pp.person1id, pp.person2id) = mm.dst), pexists (src, dir) AS ((SELECT f, true FROM "
     "srcs UNION ALL SELECT t, false FROM dsts) UNION (WITH ss (src, dir) AS (SELECT src, dir FROM "
     "pexists), ns (src, dir) AS (SELECT p.dst, ss.dir FROM ss, path AS p WHERE ss.src = p.src), "
     "bb (src, dir) AS (SELECT src, dir FROM ns UNION ALL SELECT src, dir FROM ss), found AS "
     "(SELECT 1 FROM bb AS b1, bb AS b2 WHERE b1.dir AND (NOT b2.dir) AND b1.src = b2.src) SELECT "
     "src, dir FROM ns WHERE NOT EXISTS (SELECT 1 FROM found) UNION ALL SELECT -1, true WHERE "
     "EXISTS (SELECT 1 FROM found))), pathfound (c) AS (SELECT 1 FROM pexists WHERE src = -1 AND "
     "dir), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE PRECISION, "
     "false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathfound) UNION ALL SELECT true, t, t, "
     "0::DOUBLE PRECISION, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathfound)) UNION ALL "
     "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false ORDER "
     "BY w LIMIT 2), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, p.dst "
     "AS dst, e.w + p.w AS w, false AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = p.src) "
     "UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE e.dir "
     "= o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT DISTINCT "
     "ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, w, dead "
     "DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS r WHERE l.dir "
     "= false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w "
     "> (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT "
     "iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, "
     "w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM shorts)), results (f, t, w) AS "
     "(SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = "
     "true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) AS w FROM "
     "results",
     "Results (1 rows):\n"
     "+--------------------+\n"
     "| w                  |\n"
     "+--------------------+\n"
     "| 0.3055555555555555 |\n"
     "+--------------------+\n"},
    // 0 iterations, 0 with toExplore ties at its limit
    // f27e_bi15_none
    {"WITH RECURSIVE Person_knows_Person (person1id, person2id) AS (SELECT a.n_nationkey, "
     "b.n_nationkey FROM nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND "
     "a.n_nationkey <> b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey FROM nation AS "
     "a JOIN nation AS b ON b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey "
     "UNION ALL SELECT b.n_nationkey, a.n_nationkey FROM nation AS a JOIN nation AS b ON "
     "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), Forum (id, "
     "creationDate) AS (SELECT o_orderkey, o_orderdate FROM orders), Message (MessageId, "
     "CreatorPersonId, ParentMessageId, containerforumid) AS (SELECT o_orderkey, c_nationkey, CASE "
     "WHEN o_orderstatus = 'F' THEN NULL ELSE o_custkey END, o_orderkey FROM orders JOIN customer "
     "ON o_custkey = c_custkey), srcs (f) AS (SELECT 0::BIGINT), dsts (t) AS (SELECT 99::BIGINT), "
     "myForums (id) AS (SELECT id FROM Forum AS f WHERE f.creationDate BETWEEN '1995-01-01'::DATE "
     "AND '1996-12-31'::DATE), mm AS (SELECT least(msg.CreatorPersonId, reply.CreatorPersonId) AS "
     "src, greatest(msg.CreatorPersonId, reply.CreatorPersonId) AS dst, sum(CASE WHEN "
     "msg.ParentMessageId IS NULL THEN 10 ELSE 5 END) AS w FROM Person_knows_Person AS pp, Message "
     "AS msg, Message AS reply WHERE true AND pp.person1id = msg.CreatorPersonId AND pp.person2id "
     "= reply.CreatorPersonId AND reply.ParentMessageId = msg.MessageId AND EXISTS (SELECT * FROM "
     "myForums AS f WHERE f.id = msg.containerforumid) AND EXISTS (SELECT * FROM myForums AS f "
     "WHERE f.id = reply.containerforumid) GROUP BY src, dst), path (src, dst, w) AS (SELECT "
     "pp.person1id, pp.person2id, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM "
     "Person_knows_Person AS pp LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND "
     "greatest(pp.person1id, pp.person2id) = mm.dst), pexists (src, dir) AS ((SELECT f, true FROM "
     "srcs UNION ALL SELECT t, false FROM dsts) UNION (WITH ss (src, dir) AS (SELECT src, dir FROM "
     "pexists), ns (src, dir) AS (SELECT p.dst, ss.dir FROM ss, path AS p WHERE ss.src = p.src), "
     "bb (src, dir) AS (SELECT src, dir FROM ns UNION ALL SELECT src, dir FROM ss), found AS "
     "(SELECT 1 FROM bb AS b1, bb AS b2 WHERE b1.dir AND (NOT b2.dir) AND b1.src = b2.src) SELECT "
     "src, dir FROM ns WHERE NOT EXISTS (SELECT 1 FROM found) UNION ALL SELECT -1, true WHERE "
     "EXISTS (SELECT 1 FROM found))), pathfound (c) AS (SELECT 1 FROM pexists WHERE src = -1 AND "
     "dir), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE PRECISION, "
     "false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathfound) UNION ALL SELECT true, t, t, "
     "0::DOUBLE PRECISION, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathfound)) UNION ALL "
     "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false ORDER "
     "BY w LIMIT 2), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, p.dst "
     "AS dst, e.w + p.w AS w, false AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = p.src) "
     "UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE e.dir "
     "= o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT DISTINCT "
     "ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, w, dead "
     "DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS r WHERE l.dir "
     "= false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w "
     "> (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT "
     "iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, "
     "w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM shorts)), results (f, t, w) AS "
     "(SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = "
     "true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) AS w FROM "
     "results",
     "Results (1 rows):\n"
     "+------+\n"
     "| w    |\n"
     "+------+\n"
     "| -1.0 |\n"
     "+------+\n"},
  }};
  expect_exact_results(cases);
}

/**
 * @brief F43b r2 / F27e: a LEFT join on a computed key (`p_partkey = n_nationkey + 1990`, the
 * former f43b_null_products case), which GQE's join analysis leaves as a residual and its keyless
 * broadcast join refused (RejectsComputedKeyLeftJoins, build-092). gqe-cli now projects the key
 * below the join (`__gqe_join_key_0`), and GQE hashes it; the test selects qep_task_graph
 * (ExecutesComputedKeyLeftJoinsOnTheLegacyBackend covers legacy_task_graph). The F43b manifest
 * (load_manifest_f43b.json). Expected rows from DuckDB 1.5.6
 * (test/resource/gqex_tpch_sf0.01/f27e_least_greatest_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesComputedKeyLeftJoins)
{
  scoped_f22_manifest const manifest("load_manifest_f43b.json");
  constexpr std::array<exact_case, 2> cases{{
    // f27e_f43b_null_products
    {"SELECT n_name, sum(coalesce(p_size * p_retailprice, 0)) AS s, rank() OVER (ORDER BY "
     "sum(coalesce(p_size * p_retailprice, 0)) DESC) AS r FROM nation LEFT JOIN part ON p_partkey "
     "= n_nationkey + 1990 GROUP BY n_name ORDER BY s DESC, n_name",
     "Results (25 rows):\n"
     "+----------------+----------+----+\n"
     "| n_name         | s        | r  |\n"
     "+----------------+----------+----+\n"
     "| ARGENTINA      | 88970.53 | 1  |\n"
     "| INDIA          | 70299.63 | 2  |\n"
     "| EGYPT          | 68255.64 | 3  |\n"
     "| INDONESIA      | 66534.65 | 4  |\n"
     "| ETHIOPIA       | 58806.69 | 5  |\n"
     "| ALGERIA        | 58651.69 | 6  |\n"
     "| FRANCE         | 41755.78 | 7  |\n"
     "| IRAN           | 41492.0  | 8  |\n"
     "| GERMANY        | 28484.85 | 9  |\n"
     "| BRAZIL         | 26515.86 | 10 |\n"
     "| CANADA         | 7579.96  | 11 |\n"
     "| CHINA          | 0.0      | 12 |\n"
     "| IRAQ           | 0.0      | 12 |\n"
     "| JAPAN          | 0.0      | 12 |\n"
     "| JORDAN         | 0.0      | 12 |\n"
     "| KENYA          | 0.0      | 12 |\n"
     "| MOROCCO        | 0.0      | 12 |\n"
     "| MOZAMBIQUE     | 0.0      | 12 |\n"
     "| PERU           | 0.0      | 12 |\n"
     "| ROMANIA        | 0.0      | 12 |\n"
     "| RUSSIA         | 0.0      | 12 |\n"
     "| SAUDI ARABIA   | 0.0      | 12 |\n"
     "| UNITED KINGDOM | 0.0      | 12 |\n"
     "| UNITED STATES  | 0.0      | 12 |\n"
     "| VIETNAM        | 0.0      | 12 |\n"
     "+----------------+----------+----+\n"},
    // f27e_f43b_left_rows
    {"SELECT n_name, p_size FROM nation LEFT JOIN part ON p_partkey = n_nationkey + 1990 ORDER BY "
     "n_name",
     "Results (25 rows):\n"
     "+----------------+--------+\n"
     "| n_name         | p_size |\n"
     "+----------------+--------+\n"
     "| ALGERIA        | 31     |\n"
     "| ARGENTINA      | 47     |\n"
     "| BRAZIL         | 14     |\n"
     "| CANADA         | 4      |\n"
     "| CHINA          |        |\n"
     "| EGYPT          | 36     |\n"
     "| ETHIOPIA       | 31     |\n"
     "| FRANCE         | 22     |\n"
     "| GERMANY        | 15     |\n"
     "| INDIA          | 37     |\n"
     "| INDONESIA      | 35     |\n"
     "| IRAN           | 46     |\n"
     "| IRAQ           |        |\n"
     "| JAPAN          |        |\n"
     "| JORDAN         |        |\n"
     "| KENYA          |        |\n"
     "| MOROCCO        |        |\n"
     "| MOZAMBIQUE     |        |\n"
     "| PERU           |        |\n"
     "| ROMANIA        |        |\n"
     "| RUSSIA         |        |\n"
     "| SAUDI ARABIA   |        |\n"
     "| UNITED KINGDOM |        |\n"
     "| UNITED STATES  |        |\n"
     "| VIETNAM        |        |\n"
     "+----------------+--------+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
}

/**
 * @brief F27e review: computed join keys on both sides (`x.k + 1 = z.s_nationkey + 1`), a join
 * filter, and a USING join whose keys differ in type (INTEGER `CAST(r_regionkey AS INTEGER)` with
 * the BIGINT `n_nationkey`: the analyzer casts one, a computed key). gqe-cli projects the keys
 * below the joins; `SELECT *` prints the written columns only (no `__gqe_join_key_<n>`). Expected
 * rows from DuckDB 1.5.6 (test/resource/gqex_tpch_sf0.01/f27e_least_greatest_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesComputedKeyJoinShapes)
{
  constexpr std::array<exact_case, 1> cases{{
    // f27e_computed_key_shapes
    {"SELECT * FROM (SELECT n_nationkey AS k, n_name FROM nation) AS x LEFT JOIN (SELECT "
     "CAST(r_regionkey AS INTEGER) AS k, r_name FROM region) AS y USING (k) LEFT JOIN (SELECT "
     "s_suppkey, s_nationkey FROM supplier) AS z ON x.k + 1 = z.s_nationkey + 1 AND z.s_suppkey < "
     "30 ORDER BY k, s_suppkey",
     "Results (34 rows):\n"
     "+----+----------------+-------------+-----------+-------------+\n"
     "| k  | n_name         | r_name      | s_suppkey | s_nationkey |\n"
     "+----+----------------+-------------+-----------+-------------+\n"
     "| 0  | ALGERIA        | AFRICA      | 24        | 0           |\n"
     "| 0  | ALGERIA        | AFRICA      | 28        | 0           |\n"
     "| 1  | ARGENTINA      | AMERICA     | 3         | 1           |\n"
     "| 1  | ARGENTINA      | AMERICA     | 29        | 1           |\n"
     "| 2  | BRAZIL         | ASIA        | 21        | 2           |\n"
     "| 3  | CANADA         | EUROPE      | 13        | 3           |\n"
     "| 3  | CANADA         | EUROPE      | 20        | 3           |\n"
     "| 4  | EGYPT          | MIDDLE EAST | 22        | 4           |\n"
     "| 5  | ETHIOPIA       |             | 2         | 5           |\n"
     "| 6  | FRANCE         |             |           |             |\n"
     "| 7  | GERMANY        |             |           |             |\n"
     "| 8  | INDIA          |             | 12        | 8           |\n"
     "| 8  | INDIA          |             | 15        | 8           |\n"
     "| 9  | INDONESIA      |             | 23        | 9           |\n"
     "| 10 | IRAN           |             | 9         | 10          |\n"
     "| 11 | IRAQ           |             | 5         | 11          |\n"
     "| 12 | JAPAN          |             |           |             |\n"
     "| 13 | JORDAN         |             |           |             |\n"
     "| 14 | KENYA          |             | 6         | 14          |\n"
     "| 15 | MOROCCO        |             | 4         | 15          |\n"
     "| 15 | MOROCCO        |             | 14        | 15          |\n"
     "| 16 | MOZAMBIQUE     |             | 18        | 16          |\n"
     "| 17 | PERU           |             | 1         | 17          |\n"
     "| 17 | PERU           |             | 8         | 17          |\n"
     "| 18 | CHINA          |             | 11        | 18          |\n"
     "| 18 | CHINA          |             | 27        | 18          |\n"
     "| 19 | ROMANIA        |             | 17        | 19          |\n"
     "| 20 | SAUDI ARABIA   |             |           |             |\n"
     "| 21 | VIETNAM        |             | 26        | 21          |\n"
     "| 22 | RUSSIA         |             | 16        | 22          |\n"
     "| 22 | RUSSIA         |             | 25        | 22          |\n"
     "| 23 | UNITED KINGDOM |             | 7         | 23          |\n"
     "| 24 | UNITED STATES  |             | 10        | 24          |\n"
     "| 24 | UNITED STATES  |             | 19        | 24          |\n"
     "+----+----------------+-------------+-----------+-------------+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
}

/**
 * @brief F27e review: a computed DOUBLE key of a LEFT and of an anti join (here -0.0 for region 0)
 * is refused by gqe-cli: GQE's hash join compares bits, where DuckDB takes -0.0 as 0.0 and NaN as
 * equal to NaN.
 */
TEST_F(QepFlightSqlTpchTest, RejectsComputedDoubleKeyJoins)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  for (auto const* sql : {
         "SELECT n_nationkey, x.d FROM nation LEFT JOIN (SELECT CAST(r_regionkey AS DOUBLE) * -1.0 "
         "AS d FROM region) AS x ON CAST(n_regionkey AS DOUBLE) * -1.0 = x.d ORDER BY n_nationkey",
         "SELECT n_nationkey FROM nation WHERE NOT EXISTS (SELECT 1 FROM region WHERE "
         "CAST(r_regionkey AS DOUBLE) * -1.0 = CAST(n_regionkey AS DOUBLE) * -1.0) ORDER BY "
         "n_nationkey"}) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_NE(exit_code, 0) << sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find("its hash join compares bits"), std::string::npos)
      << sql << "\nOutput:\n"
      << output;
  }
}

/**
 * @brief F27e review (F44 replacement): top-1 LATERAL subqueries ordered by a row-wise DOUBLE
 * (F27b admits it as a ROW_NUMBER order key), INNER and LEFT, unique per customer. Expected rows
 * from DuckDB 1.5.6 (test/resource/gqex_tpch_sf0.01/f27e_least_greatest_duckdb.py).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesLateralTopOneOverDoubles)
{
  constexpr std::array<exact_case, 2> cases{{
    // f27e_lateral_double
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey, CAST(o_orderkey AS DOUBLE) / 7 AS x FROM orders AS o WHERE o.o_custkey = "
     "c.c_custkey ORDER BY x DESC LIMIT 1) AS b ON true",
     "Results (1 rows):\n"
     "+------+----------+\n"
     "| n    | s        |\n"
     "+------+----------+\n"
     "| 1000 | 55614903 |\n"
     "+------+----------+\n"},
    // f27e_lateral_double_left
    {"SELECT count(*) AS n, count(b.o_orderkey) AS m, sum(b.o_orderkey) AS s FROM customer AS c "
     "LEFT JOIN LATERAL (SELECT o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey AND "
     "o.o_orderpriority = '1-URGENT' ORDER BY CAST(o_orderkey AS DOUBLE) / 3 LIMIT 1) AS b ON true",
     "Results (1 rows):\n"
     "+------+-----+----------+\n"
     "| n    | m   | s        |\n"
     "+------+-----+----------+\n"
     "| 1500 | 923 | 15990155 |\n"
     "+------+-----+----------+\n"},
  }};
  expect_exact_results(cases, gqe::execution_backend_type::qep_task_graph);
}

/**
 * @brief F27e review (F44 replacement): a DOUBLE top-1 order that DuckDB does not define fails in
 * the engine's ordered window: ties (one value per customer) and -0.0 in every row (0.0 divided by
 * a negative value), which DuckDB orders as 0.0.
 */
TEST_F(QepFlightSqlTpchTest, RejectsLateralTopOneOverTiedOrNonFiniteDoubles)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  struct refusal {
    std::string_view sql;
    std::string_view reason;
  };
  constexpr std::array<refusal, 2> cases{{
    // f27e_lateral_double_ties
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY CAST(o_custkey AS "
     "DOUBLE) / 7 LIMIT 1) AS b ON true",
     "need unique (PARTITION BY, ORDER BY) values"},
    // f27e_lateral_negative_zero
    {"SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey AND o.o_orderkey > o.o_custkey "
     "ORDER BY CAST(o_orderkey - o_orderkey AS DOUBLE) / CAST(o_custkey - o_orderkey AS DOUBLE), "
     "o_orderkey LIMIT 1) AS b ON true",
     "holds a NaN, an infinity or -0.0"},
  }};
  for (auto const& query : cases) {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), query.sql);
    EXPECT_NE(exit_code, 0) << query.sql << "\nOutput:\n" << output;
    EXPECT_EQ(output.find("Results ("), std::string::npos) << query.sql << "\nOutput:\n" << output;
    EXPECT_NE(output.find(query.reason), std::string::npos) << query.sql << "\nOutput:\n" << output;
  }
}


/**
 * @brief b094 triage (SNB bi-13): a CASE whose THEN and ELSE values GQE types differently. The
 * producer (DataFusion) coerces them to one type, then GQE widens FLOAT32 arithmetic to FLOAT64
 * and integer arithmetic to INT64 (`arithmetic_output_type`): bi-13's `CASE WHEN t > 0 THEN
 * z::float / t ELSE 0 END` failed with "Column types of cast(...) / cast(...) and literal(float
 * 0.000000) must be equal". The cases are bi-13's shape over columns and over an aggregate, an
 * INT32 sum against an INT32 literal, and a CASE without ELSE whose THEN values differ. DuckDB's
 * FLOAT is 32-bit; GQE's widened quotients are within the comparator's tolerance (rows from
 * `test/resource/gqex_tpch_sf0.01/b094_case_branch_types_duckdb.py`). build-094: the parser's casts
 * of only the narrower branches left cuDF a FLOAT32 THEN (GQE types the FLOAT32 quotient FLOAT64,
 * but cuDF's AST divides two FLOAT32 columns in FLOAT32) against a FLOAT64 ELSE ("Both inputs
 * must be of the same type"); the aggregate case counted even keys with `%`, which GQE's
 * Substrait parser does not read, and now counts the keys below 10.
 */
TEST_F(QepFlightSqlTpchTest, ExecutesCaseOverWidenedArithmetic)
{
  ASSERT_NO_FATAL_FAILURE(select_execution_backend(gqe::execution_backend_type::qep_task_graph));
  constexpr std::array<exact_case, 4> cases{{
    // b094_case_float_quotient
    {"SELECT n_nationkey, CASE WHEN n_regionkey > 0 THEN CAST(n_nationkey AS FLOAT) / "
     "CAST(n_regionkey AS FLOAT) ELSE 0 END AS s FROM nation WHERE n_regionkey IN (0, 1, 2, 4) "
     "ORDER BY n_nationkey",
     "Results (20 rows):\n"
     "+-------------+------+\n"
     "| n_nationkey | s    |\n"
     "+-------------+------+\n"
     "| 0           | 0.0  |\n"
     "| 1           | 1.0  |\n"
     "| 2           | 2.0  |\n"
     "| 3           | 3.0  |\n"
     "| 4           | 1.0  |\n"
     "| 5           | 0.0  |\n"
     "| 8           | 4.0  |\n"
     "| 9           | 4.5  |\n"
     "| 10          | 2.5  |\n"
     "| 11          | 2.75 |\n"
     "| 12          | 6.0  |\n"
     "| 13          | 3.25 |\n"
     "| 14          | 0.0  |\n"
     "| 15          | 0.0  |\n"
     "| 16          | 0.0  |\n"
     "| 17          | 17.0 |\n"
     "| 18          | 9.0  |\n"
     "| 20          | 5.0  |\n"
     "| 21          | 10.5 |\n"
     "| 24          | 24.0 |\n"
     "+-------------+------+\n"},
    // b094_case_aggregate_quotient
    {"SELECT n_regionkey, CASE WHEN count(*) > 0 THEN CAST(sum(CASE WHEN n_nationkey < 10 THEN 1 "
     "ELSE 0 END) AS FLOAT) / count(*) ELSE 0 END AS score FROM nation GROUP BY n_regionkey ORDER "
     "BY score DESC, n_regionkey",
     "Results (5 rows):\n"
     "+-------------+---------------------+\n"
     "| n_regionkey | score               |\n"
     "+-------------+---------------------+\n"
     "| 1           | 0.6000000238418579  |\n"
     "| 0           | 0.4000000059604645  |\n"
     "| 2           | 0.4000000059604645  |\n"
     "| 3           | 0.4000000059604645  |\n"
     "| 4           | 0.20000000298023224 |\n"
     "+-------------+---------------------+\n"},
    // b094_case_int_sum
    {"SELECT n_nationkey, CASE WHEN n_regionkey > 1 THEN CAST(n_nationkey AS INTEGER) + "
     "CAST(n_regionkey AS INTEGER) ELSE 0 END AS t FROM nation ORDER BY n_nationkey",
     "Results (25 rows):\n"
     "+-------------+----+\n"
     "| n_nationkey | t  |\n"
     "+-------------+----+\n"
     "| 0           | 0  |\n"
     "| 1           | 0  |\n"
     "| 2           | 0  |\n"
     "| 3           | 0  |\n"
     "| 4           | 8  |\n"
     "| 5           | 0  |\n"
     "| 6           | 9  |\n"
     "| 7           | 10 |\n"
     "| 8           | 10 |\n"
     "| 9           | 11 |\n"
     "| 10          | 14 |\n"
     "| 11          | 15 |\n"
     "| 12          | 14 |\n"
     "| 13          | 17 |\n"
     "| 14          | 0  |\n"
     "| 15          | 0  |\n"
     "| 16          | 0  |\n"
     "| 17          | 0  |\n"
     "| 18          | 20 |\n"
     "| 19          | 22 |\n"
     "| 20          | 24 |\n"
     "| 21          | 23 |\n"
     "| 22          | 25 |\n"
     "| 23          | 26 |\n"
     "| 24          | 0  |\n"
     "+-------------+----+\n"},
    // b094_case_without_else
    {"SELECT n_nationkey, CASE WHEN n_regionkey = 1 THEN CAST(n_nationkey AS FLOAT) / CAST(2 AS "
     "FLOAT) WHEN n_regionkey = 2 THEN CAST(n_nationkey AS FLOAT) END AS h FROM nation ORDER BY "
     "n_nationkey",
     "Results (25 rows):\n"
     "+-------------+------+\n"
     "| n_nationkey | h    |\n"
     "+-------------+------+\n"
     "| 0           |      |\n"
     "| 1           | 0.5  |\n"
     "| 2           | 1.0  |\n"
     "| 3           | 1.5  |\n"
     "| 4           |      |\n"
     "| 5           |      |\n"
     "| 6           |      |\n"
     "| 7           |      |\n"
     "| 8           | 8.0  |\n"
     "| 9           | 9.0  |\n"
     "| 10          |      |\n"
     "| 11          |      |\n"
     "| 12          | 12.0 |\n"
     "| 13          |      |\n"
     "| 14          |      |\n"
     "| 15          |      |\n"
     "| 16          |      |\n"
     "| 17          | 8.5  |\n"
     "| 18          | 18.0 |\n"
     "| 19          |      |\n"
     "| 20          |      |\n"
     "| 21          | 21.0 |\n"
     "| 22          |      |\n"
     "| 23          |      |\n"
     "| 24          | 12.0 |\n"
     "+-------------+------+\n"},
  }};
  expect_close_results(cases);
}


/**
 * @brief b094 triage (SNB bi-14a/b): correlated subqueries whose correlation runs through two
 * inner columns of one name (bi-14's `Message m, Message r ... Person1Id = r.CreatorPersonId AND
 * Person2Id = m.CreatorPersonId`), or through an inner column with the name of an IN's output
 * column. DataFusion's decorrelation and GQE's F25b marks re-qualified the pulled-up columns by the
 * subquery alias only, so both join keys named one column: bi-14's reply scores were 0 (11 for 16).
 * A self-join of nation correlated through two n_nationkey columns: a mark in an aggregate's CASE
 * with a nested EXISTS (bi-14's shape), semi, anti, a mark from a filter, an IN, a derived table, a
 * scalar subquery; b094 r2: a depth-2 predicate that tells r from m, a nested subquery that binds r
 * again, an aggregate over both renamed columns, an EXISTS and a scalar subquery whose output
 * column has a correlated column's name; b094 r3: a derived table in a nested subquery that binds r
 * again only within itself, in a mark and a semi join (rows from
 * `test/resource/gqex_tpch_sf0.01/b094_correlated_name_collisions_duckdb.py`).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesCorrelatedSubqueriesOverSelfJoins)
{
  constexpr std::array<exact_case, 14> cases{{
    // b094_mark_in_aggregate
    {"SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = "
     "m.n_nationkey AND EXISTS (SELECT 1 FROM nation x WHERE x.n_nationkey = r.n_nationkey AND "
     "x.n_regionkey < 5)) THEN 4 ELSE 0 END) AS score, count(*) AS pairs FROM nation a JOIN nation "
     "b ON a.n_regionkey = b.n_regionkey GROUP BY a.n_regionkey ORDER BY g",
     "Results (5 rows):\n"
     "+---+-------+-------+\n"
     "| g | score | pairs |\n"
     "+---+-------+-------+\n"
     "| 0 | 20    | 25    |\n"
     "| 1 | 20    | 25    |\n"
     "| 2 | 0     | 25    |\n"
     "| 3 | 0     | 25    |\n"
     "| 4 | 20    | 25    |\n"
     "+---+-------+-------+\n"},
    // b094_semi
    {"SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE m.n_nationkey = "
     "r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY "
     "a.n_regionkey ORDER BY g",
     "Results (3 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 5    |\n"
     "| 1 | 5    |\n"
     "| 4 | 5    |\n"
     "+---+------+\n"},
    // b094_anti
    {"SELECT a.n_regionkey AS g, count(*) AS misses FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE NOT EXISTS (SELECT 1 FROM nation m, nation r WHERE m.n_nationkey = "
     "r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY "
     "a.n_regionkey ORDER BY g",
     "Results (5 rows):\n"
     "+---+--------+\n"
     "| g | misses |\n"
     "+---+--------+\n"
     "| 0 | 20     |\n"
     "| 1 | 20     |\n"
     "| 2 | 25     |\n"
     "| 3 | 25     |\n"
     "| 4 | 20     |\n"
     "+---+--------+\n"},
    // b094_mark_in_filter
    {"SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE a.n_nationkey < 0 OR EXISTS (SELECT 1 FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = "
     "m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
     "Results (3 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 5    |\n"
     "| 1 | 5    |\n"
     "| 4 | 5    |\n"
     "+---+------+\n"},
    // b094_in_output_name
    {"SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE a.n_nationkey IN (SELECT r.n_nationkey FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey "
     "ORDER BY g",
     "Results (3 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 5    |\n"
     "| 1 | 5    |\n"
     "| 4 | 5    |\n"
     "+---+------+\n"},
    // b094_derived_table
    {"SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE EXISTS (SELECT 1 FROM (SELECT n_nationkey FROM nation) m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = "
     "m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
     "Results (3 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 5    |\n"
     "| 1 | 5    |\n"
     "| 4 | 5    |\n"
     "+---+------+\n"},
    // b094_scalar
    {"SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND a.n_nationkey = "
     "r.n_nationkey) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k",
     "Results (8 rows):\n"
     "+---+---+\n"
     "| k | v |\n"
     "+---+---+\n"
     "| 0 | 0 |\n"
     "| 1 | 1 |\n"
     "| 2 | 1 |\n"
     "| 3 | 1 |\n"
     "| 4 | 4 |\n"
     "| 5 | 0 |\n"
     "| 6 | 3 |\n"
     "| 7 | 3 |\n"
     "+---+---+\n"},
    // b094_nested_binding
    {"SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = "
     "m.n_nationkey AND EXISTS (SELECT 1 FROM nation x WHERE x.n_nationkey = r.n_nationkey AND "
     "x.n_nationkey > 4)) THEN 1 ELSE 0 END) AS hits FROM nation a JOIN nation b ON "
     "a.n_regionkey = b.n_regionkey GROUP BY a.n_regionkey ORDER BY g",
     "Results (5 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 4    |\n"
     "| 1 | 2    |\n"
     "| 2 | 0    |\n"
     "| 3 | 0    |\n"
     "| 4 | 4    |\n"
     "+---+------+\n"},
    // b094_shadowed_binding
    {"SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE m.n_nationkey = "
     "r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = m.n_nationkey AND "
     "EXISTS (SELECT 1 FROM nation r WHERE r.n_regionkey = m.n_regionkey AND EXISTS (SELECT 1 "
     "FROM nation y WHERE y.n_regionkey = r.n_nationkey))) GROUP BY a.n_regionkey ORDER BY g",
     "Results (3 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 5    |\n"
     "| 1 | 5    |\n"
     "| 4 | 5    |\n"
     "+---+------+\n"},
    // b094_scalar_aggregate
    {"SELECT a.n_nationkey AS k, (SELECT sum(m.n_nationkey * 100 + r.n_nationkey) FROM nation m, "
     "nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND "
     "a.n_nationkey = r.n_nationkey) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k",
     "Results (8 rows):\n"
     "+---+-----+\n"
     "| k | v   |\n"
     "+---+-----+\n"
     "| 0 | 0   |\n"
     "| 1 | 101 |\n"
     "| 2 | 102 |\n"
     "| 3 | 103 |\n"
     "| 4 | 404 |\n"
     "| 5 | 5   |\n"
     "| 6 | 306 |\n"
     "| 7 | 307 |\n"
     "+---+-----+\n"},
    // b094_exists_output_name
    {"SELECT count(*) AS c FROM nation a WHERE EXISTS (SELECT r.n_nationkey FROM nation m, "
     "nation r WHERE m.n_nationkey = a.n_nationkey AND m.n_regionkey = r.n_nationkey)",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 25 |\n"
     "+----+\n"},
    // b094_scalar_output_name
    {"SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) AS n_nationkey FROM nation r WHERE "
     "r.n_nationkey = a.n_nationkey + 1) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k",
     "Results (8 rows):\n"
     "+---+---+\n"
     "| k | v |\n"
     "+---+---+\n"
     "| 0 | 1 |\n"
     "| 1 | 1 |\n"
     "| 2 | 1 |\n"
     "| 3 | 4 |\n"
     "| 4 | 0 |\n"
     "| 5 | 3 |\n"
     "| 6 | 3 |\n"
     "| 7 | 2 |\n"
     "+---+---+\n"},
    // b094_derived_table_rebinding
    {"SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = "
     "m.n_nationkey AND EXISTS (SELECT 1 FROM (SELECT r.n_nationkey FROM nation r WHERE "
     "r.n_nationkey > 4) x WHERE x.n_nationkey = r.n_nationkey)) THEN 1 ELSE 0 END) AS hits FROM "
     "nation a JOIN nation b ON a.n_regionkey = b.n_regionkey GROUP BY a.n_regionkey ORDER BY g",
     "Results (5 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 4    |\n"
     "| 1 | 2    |\n"
     "| 2 | 0    |\n"
     "| 3 | 0    |\n"
     "| 4 | 4    |\n"
     "+---+------+\n"},
    // b094_derived_table_rebinding_semi
    {"SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON a.n_regionkey = "
     "b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE m.n_nationkey = "
     "r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = m.n_nationkey AND EXISTS "
     "(SELECT 1 FROM (SELECT r.n_nationkey FROM nation r WHERE r.n_nationkey > 4) x WHERE "
     "x.n_nationkey = r.n_nationkey)) GROUP BY a.n_regionkey ORDER BY g",
     "Results (3 rows):\n"
     "+---+------+\n"
     "| g | hits |\n"
     "+---+------+\n"
     "| 0 | 4    |\n"
     "| 1 | 2    |\n"
     "| 4 | 4    |\n"
     "+---+------+\n"},
  }};
  expect_exact_results(cases);
}


/**
 * @brief b094 r2 audit: GQE types integer `+`, `-`, `*` and `/` INT64 (`arithmetic_output_type`),
 * but for two operands of one narrower type (INT32 * INT32) the evaluator ran cuDF's AST, which
 * computes in the operands' C++ type: INT32 wrapped. DuckDB 1.5.6 moves the constant of these
 * filters into the comparison (`n_nationkey > 0`) and keeps 24, 0 and 19 rows; the wrapped products
 * kept 12, 12 and 2. A SMALLINT product (cuDF promotes it to INT32) and a product at the INT32
 * bound do not change (rows from
 * `test/resource/gqex_tpch_sf0.01/b094_narrow_integer_arithmetic_duckdb.py`).
 */
TEST_F(QepFlightSqlTpchTest, ExecutesNarrowIntegerArithmeticInInt64)
{
  constexpr std::array<exact_case, 5> cases{{
    // product_above_zero
    {"SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS INTEGER) * CAST(2000000000 AS "
     "INTEGER) > 0",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 24 |\n"
     "+----+\n"},
    // product_below_zero
    {"SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS INTEGER) * CAST(2000000000 AS "
     "INTEGER) < 0",
     "Results (1 rows):\n"
     "+---+\n"
     "| c |\n"
     "+---+\n"
     "| 0 |\n"
     "+---+\n"},
    // sum_above_bound
    {"SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS INTEGER) + CAST(2147483640 AS "
     "INTEGER) > 2147483645",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 19 |\n"
     "+----+\n"},
    // smallint_product
    {"SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS SMALLINT) * CAST(30000 AS "
     "SMALLINT) > 0",
     "Results (1 rows):\n"
     "+----+\n"
     "| c  |\n"
     "+----+\n"
     "| 24 |\n"
     "+----+\n"},
    // product_at_the_bound
    {"SELECT n_nationkey, CAST(n_nationkey AS INTEGER) * CAST(2147483647 AS INTEGER) AS t FROM "
     "nation WHERE n_nationkey < 2 ORDER BY n_nationkey",
     "Results (2 rows):\n"
     "+-------------+------------+\n"
     "| n_nationkey | t          |\n"
     "+-------------+------------+\n"
     "| 0           | 0          |\n"
     "| 1           | 2147483647 |\n"
     "+-------------+------------+\n"},
  }};
  expect_exact_results(cases);
}

}  // namespace gqe_test
