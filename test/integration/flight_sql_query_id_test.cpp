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
#include <cstddef>
#include <cstdlib>
#include <format>
#include <memory>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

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

/** @brief The cells of gqe-cli's printed result table (header first), from the `|` lines. */
std::vector<std::vector<std::string>> result_table(std::string const& output)
{
  std::vector<std::vector<std::string>> rows;
  std::istringstream lines(output);
  std::string line;
  while (std::getline(lines, line)) {
    if (!line.starts_with('|')) { continue; }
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

using table = std::vector<std::vector<std::string>>;

/** @brief One evidence log line of a query: `query=<id> backend=<b>` or `query_end=<id>:<status>:…`. */
struct query_event {
  bool is_end;
  std::string id;
  std::string detail;  ///< The backend, or the status of a query_end.
  bool operator==(query_event const&) const = default;
};

/** @brief The query events in @p text, in order. */
std::vector<query_event> query_events(std::string const& text)
{
  static std::regex const opening(R"re(GQE_EVIDENCE query=([^ ]+) backend=([^ \r\n]+))re");
  static std::regex const closing(R"re(GQE_EVIDENCE query_end=([^:]+):([^:]+):)re");
  std::vector<query_event> events;
  std::istringstream lines(text);
  std::string line;
  std::smatch match;
  while (std::getline(lines, line)) {
    if (std::regex_search(line, match, opening)) {
      events.push_back({false, match[1].str(), match[2].str()});
    } else if (std::regex_search(line, match, closing)) {
      events.push_back({true, match[1].str(), match[2].str()});
    }
  }
  return events;
}

/**
 * @brief Whether @p events are exactly one query's pair: `query=<id> backend=<backend>`, then
 * `query_end=<id>:<status>`. Returns the reason if not.
 */
std::optional<std::string> pair_mismatch(std::vector<query_event> const& events,
                                         std::string const& id,
                                         std::string_view backend,
                                         std::string_view status)
{
  if (events.size() != 2) { return std::format("{} query events, not 2", events.size()); }
  if (events[0] != query_event{false, id, std::string(backend)}) {
    return std::format("first event is not query={} backend={}", id, backend);
  }
  if (events[1] != query_event{true, id, std::string(status)}) {
    return std::format("second event is not query_end={}:{}", id, status);
  }
  return std::nullopt;
}

/** @brief The log file's text from byte @p offset on. */
std::string log_from(std::size_t offset)
{
  std::ifstream file(std::getenv("GQE_LOG_FILE"), std::ios::binary);
  file.seekg(static_cast<std::streamoff>(offset));
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

/** @brief The log file's size. */
std::size_t log_size() { return log_from(0).size(); }

/**
 * @brief Wait until every query in the log is closed and no query event arrived for 2 s (the task
 * managers' logs arrive asynchronously); return the log size then.
 */
std::size_t drained_log_size()
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  auto last           = query_events(log_from(0)).size();
  auto quiet_since    = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto const events = query_events(log_from(0));
    if (events.size() != last) {
      last        = events.size();
      quiet_since = std::chrono::steady_clock::now();
      continue;
    }
    std::ptrdiff_t open = 0;  // Opened minus closed queries.
    for (auto const& event : events) {
      open += event.is_end ? -1 : 1;
    }
    if (open == 0 && std::chrono::steady_clock::now() - quiet_since >= std::chrono::seconds(2)) {
      return log_size();
    }
  }
  ADD_FAILURE() << "The log did not drain";
  return log_size();
}

/**
 * @brief The query events after byte @p offset, once a query_end arrived and nothing more for 2 s.
 */
std::vector<query_event> events_after(std::size_t offset)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  std::vector<query_event> events;
  auto quiet_since = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto current = query_events(log_from(offset));
    if (current != events) {
      events      = std::move(current);
      quiet_since = std::chrono::steady_clock::now();
      continue;
    }
    bool const closed = !events.empty() && events.back().is_end;
    if (closed && std::chrono::steady_clock::now() - quiet_since >= std::chrono::seconds(2)) {
      break;
    }
  }
  return events;
}

constexpr std::string_view qep_backend = "qep_task_graph";

}  // namespace

/** @brief The pair check rejects stale, swapped and extra events (no server needed). */
TEST(QueryIdPairTest, RejectsWrongPairs)
{
  std::string const a = "11111111-2222-4333-8444-555555555555";
  std::string const b = "66666666-7777-4888-9999-aaaaaaaaaaaa";
  auto const log      = std::format(
    "[t] [gpu0] [info] [thread 1] GQE_EVIDENCE query={} backend=qep_task_graph\n"
         "[t] [gpu0] [info] [thread 1] GQE_EVIDENCE query_end={}:ok:lost=0:emitted=9\n",
    a,
    a);
  auto const events = query_events(log);
  // The cases below index events[0] and events[1] (Codex E1 r3).
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(pair_mismatch(events, a, qep_backend, "ok"), std::nullopt);
  // Another request's id (swapped or stale), another backend or status.
  EXPECT_NE(pair_mismatch(events, b, qep_backend, "ok"), std::nullopt);
  EXPECT_NE(pair_mismatch(events, a, "legacy_task_graph", "ok"), std::nullopt);
  EXPECT_NE(pair_mismatch(events, a, qep_backend, "error"), std::nullopt);
  // An earlier query's pair still in the window, or an open query.
  auto const two = query_events(
    log + std::format("[t] [gpu0] [info] [thread 1] GQE_EVIDENCE query={} backend=qep_task_graph\n"
                      "[t] [gpu0] [info] [thread 1] GQE_EVIDENCE query_end={}:ok:lost=0\n",
                      b,
                      b));
  EXPECT_NE(pair_mismatch(two, b, qep_backend, "ok"), std::nullopt);
  EXPECT_NE(pair_mismatch({events[0]}, a, qep_backend, "ok"), std::nullopt);
  // A swapped order.
  EXPECT_NE(pair_mismatch({events[1], events[0]}, a, qep_backend, "ok"), std::nullopt);

  // The result table parser (arrow pretty-print, as gqe-cli prints it).
  auto const printed =
    "gqe_query_id_metadata: x\nResults (2 rows):\n+-------------+\n| r_name      |\n"
    "+-------------+\n| AFRICA      |\n| MIDDLE EAST |\n+-------------+\n";
  EXPECT_EQ(result_table(printed), (table{{"r_name"}, {"AFRICA"}, {"MIDDLE EAST"}}));
  EXPECT_NE(result_table(printed), (table{{"r_name"}, {"MIDDLE EAST"}, {"AFRICA"}}));
}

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
    // Both tests run on the QEP backend, and check it in the marks' log lines.
    _backend = std::make_unique<scoped_session_option>(
      g_config.client_bin, g_server.port(), "execution_backend", std::format("'{}'", qep_backend));
    ASSERT_TRUE(_backend->is_set()) << _backend->error_output();
    // gqe-cli prints the reply's query id (rust/gqe-cli/src/client.rs, report_query_id).
    setenv("GQE_CLI_PRINT_QUERY_ID", "1", /*overwrite=*/1);
    // gqe-cli prints how many record batches (Flight messages) the reply had (F15).
    setenv("GQE_CLI_PRINT_RESULT_BATCHES", "1", /*overwrite=*/1);
  }

  void TearDown() override { _backend.reset(); }

  /**
   * @brief Run @p sql alone and check that the evidence after it is exactly one pair with the
   * reply's id; return the id. @p expected is the result table of a successful query (header
   * first); empty for a query that must fail. A successful reply arrives in at least
   * @p min_batches record batches (Flight messages; F15).
   */
  std::string checked_query_id(std::string_view sql,
                               table const& expected = {},
                               long min_batches      = 0)
  {
    auto const offset        = drained_log_size();
    auto [exit_code, output] = run_sql(g_config.client_bin, g_server.port(), sql);
    std::optional<std::string> id;
    bool const succeeds = !expected.empty();
    if (succeeds) {
      // The query's own result: the exact rows, in order (header first).
      EXPECT_NE(output.find(std::format("Results ({} rows):", expected.size() - 1)), std::string::npos)
        << output;
      EXPECT_EQ(result_table(output), expected) << output;
      auto const batches = line_after(output, "gqe_result_batches: ");
      EXPECT_TRUE(batches.has_value()) << output;
      if (batches) { EXPECT_GE(std::stol(*batches), min_batches) << output; }
      EXPECT_EQ(exit_code, 0) << sql << " failed. Output:\n" << output;
      auto const metadata = line_after(output, "gqe_query_id_metadata: ");
      EXPECT_TRUE(metadata.has_value()) << "No app_metadata. Output:\n" << output;
      // The exact JSON text.
      static std::regex const json(R"re(^\{"gqe_query_id":"([^"]*)"\}$)re");
      std::smatch match;
      if (metadata && std::regex_match(*metadata, match, json)) { id = match[1].str(); }
      EXPECT_TRUE(id.has_value()) << "app_metadata: " << metadata.value_or("<none>");
      EXPECT_EQ(line_after(output, "gqe_query_id_trailer: "), std::nullopt) << output;
    } else {
      EXPECT_NE(exit_code, 0) << "Output:\n" << output;
      EXPECT_NE(output.find("outside the range of the target type"), std::string::npos) << output;
      EXPECT_EQ(line_after(output, "gqe_query_id_metadata: "), std::nullopt) << output;
      id = line_after(output, "gqe_query_id_trailer: ");
      EXPECT_TRUE(id.has_value()) << "No gqe-query-id trailer. Output:\n" << output;
    }
    if (!id) { return {}; }
    EXPECT_TRUE(is_canonical_uuid(*id)) << *id;
    auto const events = events_after(offset);
    auto const reason = pair_mismatch(events, *id, qep_backend, succeeds ? "ok" : "error");
    EXPECT_EQ(reason, std::nullopt) << sql << ": " << reason.value_or("") << "\nLog after it:\n"
                                    << log_from(offset);
    return *id;
  }

 private:
  std::unique_ptr<scoped_session_option> _backend;
};

TEST_F(FlightSqlQueryIdTest, ReplyCarriesTheUuidOfTheQueryMarks)
{
  // The fixture's region table (test/resource/gqex_tpch_sf0.01/region) has these 5 rows.
  auto const first  = checked_query_id("SELECT count(*) AS n FROM region", {{"n"}, {"5"}});
  auto const second = checked_query_id(
    "SELECT r_name FROM region ORDER BY r_name",
    {{"r_name"}, {"AFRICA"}, {"AMERICA"}, {"ASIA"}, {"EUROPE"}, {"MIDDLE EAST"}});
  ASSERT_FALSE(first.empty());
  ASSERT_FALSE(second.empty());
  EXPECT_NE(first, second);
}

/**
 * F15: a reply in several Flight messages (the test harness sets the node manager's slice hook to
 * 1024 bytes) carries the same `app_metadata` id as the query's evidence marks, and its rows arrive
 * complete and in order (DuckDB 1.5.6 over the fixture's customer table).
 */
TEST_F(FlightSqlQueryIdTest, MultiMessageReplyCarriesTheUuidOfTheQueryMarks)
{
  auto const id = checked_query_id(
    "SELECT c_name, c_nationkey FROM customer WHERE c_custkey <= 60 ORDER BY c_custkey",
    table{{"c_name", "c_nationkey"},    {"Customer#000000001", "15"}, {"Customer#000000002", "13"},
          {"Customer#000000003", "1"},  {"Customer#000000004", "4"},  {"Customer#000000005", "3"},
          {"Customer#000000006", "20"}, {"Customer#000000007", "18"}, {"Customer#000000008", "17"},
          {"Customer#000000009", "8"},  {"Customer#000000010", "5"},  {"Customer#000000011", "23"},
          {"Customer#000000012", "13"}, {"Customer#000000013", "3"},  {"Customer#000000014", "1"},
          {"Customer#000000015", "23"}, {"Customer#000000016", "10"}, {"Customer#000000017", "2"},
          {"Customer#000000018", "6"},  {"Customer#000000019", "18"}, {"Customer#000000020", "22"},
          {"Customer#000000021", "8"},  {"Customer#000000022", "3"},  {"Customer#000000023", "3"},
          {"Customer#000000024", "13"}, {"Customer#000000025", "12"}, {"Customer#000000026", "22"},
          {"Customer#000000027", "3"},  {"Customer#000000028", "8"},  {"Customer#000000029", "0"},
          {"Customer#000000030", "1"},  {"Customer#000000031", "23"}, {"Customer#000000032", "15"},
          {"Customer#000000033", "17"}, {"Customer#000000034", "15"}, {"Customer#000000035", "17"},
          {"Customer#000000036", "21"}, {"Customer#000000037", "8"},  {"Customer#000000038", "12"},
          {"Customer#000000039", "2"},  {"Customer#000000040", "3"},  {"Customer#000000041", "10"},
          {"Customer#000000042", "5"},  {"Customer#000000043", "19"}, {"Customer#000000044", "16"},
          {"Customer#000000045", "9"},  {"Customer#000000046", "6"},  {"Customer#000000047", "2"},
          {"Customer#000000048", "0"},  {"Customer#000000049", "10"}, {"Customer#000000050", "6"},
          {"Customer#000000051", "12"}, {"Customer#000000052", "11"}, {"Customer#000000053", "15"},
          {"Customer#000000054", "4"},  {"Customer#000000055", "10"}, {"Customer#000000056", "10"},
          {"Customer#000000057", "21"}, {"Customer#000000058", "13"}, {"Customer#000000059", "1"},
          {"Customer#000000060", "12"}},
    2);
  EXPECT_FALSE(id.empty());
}

TEST_F(FlightSqlQueryIdTest, ErrorTrailerCarriesTheUuidOfTheQueryMarks)
{
  // The overflow is found while the task manager executes the query (eval.cpp), after the id
  // exists (as in QepFlightSqlTpchTest.RejectsTimestampCastOverflow).
  auto const id = checked_query_id(
    "SELECT max(CAST(CASE WHEN o_orderkey > 0 THEN DATE '2500-01-01' ELSE o_orderdate END "
    "AS TIMESTAMP)) AS t FROM orders");
  EXPECT_FALSE(id.empty());
}

}  // namespace gqe_test
