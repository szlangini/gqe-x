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

/**
 * @file The query id in a Flight reply (E1) is the id of the query's evidence marks.
 *
 * A Substrait SELECT returns `app_metadata = {"gqe_query_id":"<uuid>"}` in its endpoint, and an
 * error after the query began carries the trailer `gqe-query-id: <uuid>`. The task manager brackets
 * the query with the marks `gqe_evidence:query:<uuid>` and `gqe_evidence:query_end:<uuid>:...`,
 * and writes the same `<uuid>` text into the log lines `GQE_EVIDENCE query=<uuid> backend=...` and
 * `GQE_EVIDENCE query_end=<uuid>:<status>:...` (plan_executor.cpp, `query_evidence_guard`: one
 * string for the mark and the log line). The test reads the reply through gqe-cli
 * (`GQE_CLI_PRINT_QUERY_ID`) and the log lines from `GQE_LOG_FILE`, to which the node manager
 * writes every task manager's log directly.
 *
 * ctest entry: `flight_sql_query_id_test` (needs a GPU; sets GQE_EVIDENCE=1, GQE_LOG_FILE and the
 * committed SF0.01 fixture).
 */

#include "flight_sql_test_harness.hpp"
#include "flight_sql_test_utils.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <format>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

namespace gqe_test {

namespace {

/** @brief The text of `utility::uuid::to_string`: lowercase, hyphenated. */
bool is_canonical_uuid(std::string const& text)
{
  static std::regex const pattern(
    "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$");
  return std::regex_match(text, pattern);
}

/** @brief The rest of the first line of @p output that starts with @p prefix. */
std::optional<std::string> line_after(std::string const& output, std::string_view prefix)
{
  std::istringstream lines(output);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.starts_with(prefix)) { return line.substr(prefix.size()); }
  }
  return std::nullopt;
}

/** @brief The number of lines of the log file that contain @p needle. */
std::size_t count_log_lines(std::string_view needle)
{
  std::ifstream file(std::getenv("GQE_LOG_FILE"));
  std::size_t count = 0;
  std::string line;
  while (std::getline(file, line)) {
    if (line.find(needle) != std::string::npos) { ++count; }
  }
  return count;
}

/**
 * @brief Wait until the log has @p expected lines with @p needle (the task managers' logs arrive
 * asynchronously), and return the final count.
 */
std::size_t wait_for_log_lines(std::string_view needle, std::size_t expected)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  auto count          = count_log_lines(needle);
  while (count < expected && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    count = count_log_lines(needle);
  }
  // Give a duplicate the chance to arrive too.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  return count_log_lines(needle);
}

}  // namespace

class FlightSqlQueryIdTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    // This binary only runs in its own ctest entry, which sets all of these.
    auto const* evidence = std::getenv("GQE_EVIDENCE");
    ASSERT_TRUE(evidence != nullptr && std::string_view(evidence) == "1")
      << "GQE_EVIDENCE=1 is required";
    ASSERT_NE(std::getenv("GQE_LOG_FILE"), nullptr) << "GQE_LOG_FILE is required";
    ASSERT_TRUE(g_config.data_path && g_config.queries_dir && g_config.ref_results)
      << "TPCH_DATA_PATH, TPCH_QUERIES, and TPCH_REF_RESULTS must be set";
    ASSERT_TRUE(g_server.start(kLocalContiguousTableSingleGPU,
                               g_config.node_manager_bin,
                               g_config.task_manager_bin,
                               g_config.load_script,
                               g_config.data_path))
      << "Failed to start the server: " << g_server.load_error();
    // gqe-cli prints the reply's query id (rust/gqe-cli/src/client.rs, report_query_id).
    setenv("GQE_CLI_PRINT_QUERY_ID", "1", /*overwrite=*/1);
  }

  /** @brief Run @p sql, which must succeed, and return the query id of its reply. */
  std::string successful_query_id(std::string_view sql)
  {
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    EXPECT_EQ(exit_code, 0) << sql << " failed. Output:\n" << output;
    auto const metadata = line_after(output, "gqe_query_id_metadata: ");
    EXPECT_TRUE(metadata.has_value()) << "No app_metadata. Output:\n" << output;
    if (!metadata) { return {}; }
    // The exact JSON text, with the id in `utility::uuid::to_string` form.
    static std::regex const json(R"re(^\{"gqe_query_id":"([^"]*)"\}$)re");
    std::smatch match;
    EXPECT_TRUE(std::regex_match(*metadata, match, json)) << "app_metadata: " << *metadata;
    if (match.size() != 2) { return {}; }
    auto id = match[1].str();
    EXPECT_TRUE(is_canonical_uuid(id)) << id;
    EXPECT_EQ(line_after(output, "gqe_query_id_trailer: "), std::nullopt) << output;
    return id;
  }
};

TEST_F(FlightSqlQueryIdTest, ReplyCarriesTheUuidOfTheQueryMarks)
{
  auto const first  = successful_query_id("SELECT count(*) AS n FROM region");
  auto const second = successful_query_id("SELECT r_name FROM region ORDER BY r_name");
  ASSERT_FALSE(first.empty());
  ASSERT_FALSE(second.empty());
  EXPECT_NE(first, second);

  for (auto const& id : {first, second}) {
    // One rank: exactly one opening and one successful closing mark with this id.
    EXPECT_EQ(wait_for_log_lines(std::format("GQE_EVIDENCE query={} backend=", id), 1), 1U) << id;
    EXPECT_EQ(wait_for_log_lines(std::format("GQE_EVIDENCE query_end={}:ok:", id), 1), 1U) << id;
  }
}

TEST_F(FlightSqlQueryIdTest, ErrorTrailerCarriesTheUuidOfTheQueryMarks)
{
  // The overflow is found while the task manager executes the query (eval.cpp), after the id
  // exists (as in QepFlightSqlTpchTest.RejectsTimestampCastOverflow).
  scoped_session_option const backend(
    g_config.client_bin, g_server.port(), "execution_backend", "'qep_task_graph'");
  ASSERT_TRUE(backend.is_set()) << backend.error_output();

  auto [exit_code, output] =
    run_sql(g_config.client_bin,
            g_server.port(),
            "SELECT max(CAST(CASE WHEN o_orderkey > 0 THEN DATE '2500-01-01' ELSE o_orderdate END "
            "AS TIMESTAMP)) AS t FROM orders");
  ASSERT_NE(exit_code, 0) << "Output:\n" << output;
  ASSERT_NE(output.find("outside the range of the target type"), std::string::npos) << output;
  EXPECT_EQ(line_after(output, "gqe_query_id_metadata: "), std::nullopt) << output;

  auto const trailer = line_after(output, "gqe_query_id_trailer: ");
  ASSERT_TRUE(trailer.has_value()) << "No gqe-query-id trailer. Output:\n" << output;
  EXPECT_TRUE(is_canonical_uuid(*trailer)) << *trailer;
  EXPECT_EQ(wait_for_log_lines(std::format("GQE_EVIDENCE query={} backend=", *trailer), 1), 1U);
  EXPECT_EQ(wait_for_log_lines(std::format("GQE_EVIDENCE query_end={}:error:", *trailer), 1), 1U);
}

}  // namespace gqe_test
