/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Tests for the fault boundary between the node manager and the task managers. The task-manager
// service's own poisoning tests cover respond_to_operation through real RPCs.

#include <gqe/node_manager/fault_boundary.hpp>

#include <gqe/rpc/result_stream.hpp>
#include <gqe/storage/shared_memory_poison.hpp>
#include <gqe/utility/evidence.hpp>

#include <gtest/gtest.h>

#include <boost/interprocess/exceptions.hpp>
#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <arrow/api.h>
#include <arrow/flight/server.h>
#include <arrow/flight/server_middleware.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using gqe::node_manager::rank_outcome;

/** @brief Reset the poisoned flag around each test. */
class FaultBoundaryTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
#ifdef GQE_ENABLE_FAULT_INJECTION
    gqe::detail::reset_shared_memory_poisoned_for_testing();
#endif
  }
  void TearDown() override
  {
#ifdef GQE_ENABLE_FAULT_INJECTION
    gqe::detail::reset_shared_memory_poisoned_for_testing();
#endif
  }
};

/**
 * @brief A fixture for the tests that poison the segment.
 *
 * Poisoning is sticky for the process, and only a build with the CMake option
 * `GQE_ENABLE_FAULT_INJECTION` can clear it between tests, so without the option these tests skip.
 */
class FaultBoundaryPoisoningTest : public FaultBoundaryTest {
 protected:
  void SetUp() override
  {
#ifndef GQE_ENABLE_FAULT_INJECTION
    GTEST_SKIP() << "Needs a build configured with -DGQE_ENABLE_FAULT_INJECTION=ON";
#endif
    FaultBoundaryTest::SetUp();
  }
};

// ----- respond_to_operation -----

TEST_F(FaultBoundaryTest, RespondToOperationReportsSuccess)
{
  gqe::proto::ExecutePlanResponse response;
  gqe::node_manager::respond_to_operation(
    response, 3, "test", [&] { response.set_arrow_ipc_result("result"); });
  EXPECT_TRUE(response.success());
  EXPECT_EQ(response.rank(), 3);
  EXPECT_EQ(response.arrow_ipc_result(), "result");
  EXPECT_FALSE(response.rank_fatal());
  EXPECT_FALSE(response.node_fatal());
}

TEST_F(FaultBoundaryTest, RespondToOperationReportsError)
{
  gqe::proto::ExecutePlanResponse response;
  gqe::node_manager::respond_to_operation(
    response, 0, "test", [] { throw std::runtime_error("original failure"); });
  EXPECT_FALSE(response.success());
  EXPECT_EQ(response.error_message(), "original failure");
  EXPECT_FALSE(response.rank_fatal());
  EXPECT_FALSE(response.node_fatal());
}

TEST_F(FaultBoundaryPoisoningTest, RespondToOperationSkipsOperationOnPoisonedSegment)
{
  gqe::mark_shared_memory_poisoned("earlier operation");
  bool ran = false;
  gqe::proto::RefreshStatsResponse response;
  gqe::node_manager::respond_to_operation(response, 0, "test", [&] { ran = true; });
  EXPECT_FALSE(ran);
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_NE(response.error_message().find("earlier operation"), std::string::npos);
}

TEST_F(FaultBoundaryPoisoningTest, RespondToOperationDiscardsResultsOfPoisonedSuccess)
{
  gqe::proto::ExecutePlanResponse response;
  gqe::node_manager::respond_to_operation(response, 0, "test", [&] {
    response.set_arrow_ipc_result("result");
    gqe::mark_shared_memory_poisoned("cleanup in test");
  });
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_TRUE(response.arrow_ipc_result().empty());
}

TEST_F(FaultBoundaryPoisoningTest, RespondToOperationRecordsLockException)
{
  gqe::proto::RefreshStatsResponse response;
  gqe::node_manager::respond_to_operation(response, 0, "test", [] {
    throw boost::interprocess::lock_exception(boost::interprocess::not_recoverable);
  });
  EXPECT_TRUE(gqe::is_shared_memory_poisoned());
  EXPECT_TRUE(response.node_fatal());
}

// ----- task_manager_client -----

/**
 * @brief A task manager that answers every operation with a scripted status and response. Its
 * ExecutePlan stream sends @ref slices, then @ref execute_response unless @ref omit_status.
 */
class scripted_task_manager final : public gqe::proto::TaskManagerService::Service {
 public:
  grpc::Status status = grpc::Status::OK;
  std::vector<std::string> slices;
  bool omit_status = false;
  /// The slice count of the status message; by default the number of slices sent.
  std::optional<std::int64_t> reported_slices;
  gqe::proto::ExecutePlanResponse execute_response;
  gqe::proto::RefreshStatsResponse refresh_response;

  grpc::Status ExecutePlan(grpc::ServerContext*,
                           gqe::proto::ExecutePlanRequest const*,
                           grpc::ServerWriter<gqe::proto::ExecutePlanResponse>* writer) override
  {
    for (auto const& slice : slices) {
      gqe::proto::ExecutePlanResponse message;
      message.set_arrow_ipc_result(slice);
      if (!writer->Write(message)) { return grpc::Status(grpc::StatusCode::CANCELLED, "write"); }
    }
    if (!omit_status) {
      auto status_message = execute_response;
      status_message.set_result_slices(
        reported_slices.value_or(static_cast<std::int64_t>(slices.size())));
      writer->Write(status_message);
    }
    return status;
  }

  grpc::Status RefreshStatsTables(grpc::ServerContext*,
                                  gqe::proto::RefreshStatsRequest const*,
                                  gqe::proto::RefreshStatsResponse* response) override
  {
    *response = refresh_response;
    return status;
  }
};

/** @brief One result slice: an Arrow IPC stream of one int64 batch with @p values. */
std::string int64_slice(std::vector<std::int64_t> const& values)
{
  arrow::Int64Builder builder;
  EXPECT_TRUE(builder.AppendValues(values).ok());
  auto const array  = builder.Finish().ValueOrDie();
  auto const schema = arrow::schema({arrow::field("column_0", arrow::int64())});
  return gqe::rpc::to_arrow_ipc(
    *arrow::RecordBatch::Make(schema, static_cast<std::int64_t>(values.size()), {array}));
}

/** @brief The int64 values of @p batches, concatenated in order. */
std::vector<std::int64_t> values_of(std::vector<std::shared_ptr<arrow::RecordBatch>> const& batches)
{
  std::vector<std::int64_t> values;
  for (auto const& batch : batches) {
    auto const& column = static_cast<arrow::Int64Array const&>(*batch->column(0));
    for (std::int64_t i = 0; i < column.length(); ++i) {
      values.push_back(column.Value(i));
    }
  }
  return values;
}

class TaskManagerClientTest : public FaultBoundaryTest {
 protected:
  void SetUp() override
  {
    FaultBoundaryTest::SetUp();
    grpc::ServerBuilder builder;
    builder.RegisterService(&task_manager);
    server = builder.BuildAndStart();
    client =
      std::make_unique<gqe::node_manager::task_manager_client>(server->InProcessChannel({}), 2);
  }

  void TearDown() override
  {
    server->Shutdown();
    FaultBoundaryTest::TearDown();
  }

  gqe::node_manager::execute_plan_result execute()
  {
    grpc::ClientContext context;
    return client->execute_plan(context, gqe::proto::ExecutePlanRequest{});
  }

  scripted_task_manager task_manager;
  std::unique_ptr<grpc::Server> server;
  std::unique_ptr<gqe::node_manager::task_manager_client> client;
};

TEST_F(TaskManagerClientTest, ClassifiesSuccess)
{
  task_manager.execute_response.set_success(true);
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::success);
  EXPECT_TRUE(result.is_confirmed());
  EXPECT_TRUE(result.message.empty());
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(TaskManagerClientTest, ClassifiesError)
{
  task_manager.execute_response.set_error_message("original failure");
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.is_confirmed());
  EXPECT_EQ(result.message, "Task manager rank 2 failed: original failure");
}

TEST_F(TaskManagerClientTest, ClassifiesRankFatal)
{
  task_manager.execute_response.set_rank_fatal(true);
  EXPECT_EQ(execute().outcome, rank_outcome::rank_fatal);
}

TEST_F(TaskManagerClientTest, NodeFatalTakesPrecedenceOverRankFatal)
{
  task_manager.execute_response.set_rank_fatal(true);
  task_manager.execute_response.set_node_fatal(true);
  EXPECT_EQ(execute().outcome, rank_outcome::node_fatal);
}

TEST_F(TaskManagerClientTest, ClassifiesTransportFailureAsUnconfirmed)
{
  task_manager.status = grpc::Status(grpc::StatusCode::UNAVAILABLE, "busy");
  auto const result   = execute();
  EXPECT_EQ(result.outcome, rank_outcome::transport_failure);
  EXPECT_FALSE(result.is_confirmed());
  EXPECT_EQ(result.message, "Task manager rank 2 failed: busy");
}

// ----- the ExecutePlan result stream (UC08 E2, design review F4) -----

TEST_F(TaskManagerClientTest, CollectsEverySliceInStreamOrder)
{
  task_manager.slices = {int64_slice({1, 2}), int64_slice({3}), int64_slice({4, 5, 6})};
  task_manager.execute_response.set_success(true);
  auto const result = execute();
  ASSERT_EQ(result.outcome, rank_outcome::success);
  EXPECT_EQ(result.batches.size(), 3U);
  EXPECT_EQ(values_of(result.batches), (std::vector<std::int64_t>{1, 2, 3, 4, 5, 6}));
}

TEST_F(TaskManagerClientTest, KeepsAnEmptyResultsSchema)
{
  task_manager.slices = {int64_slice({})};
  task_manager.execute_response.set_success(true);
  auto const result = execute();
  ASSERT_EQ(result.outcome, rank_outcome::success);
  ASSERT_EQ(result.batches.size(), 1U);
  EXPECT_EQ(result.batches[0]->num_rows(), 0);
}

TEST_F(TaskManagerClientTest, DiscardsSlicesOfAFailedRank)
{
  task_manager.slices = {int64_slice({1, 2}), int64_slice({3})};
  task_manager.execute_response.set_error_message("failed after two slices");
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_EQ(result.message, "Task manager rank 2 failed: failed after two slices");
}

TEST_F(TaskManagerClientTest, DiscardsSlicesOfANodeFatalRank)
{
  task_manager.slices = {int64_slice({1})};
  task_manager.execute_response.set_node_fatal(true);
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::node_fatal);
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(TaskManagerClientTest, DiscardsSlicesOfABrokenStream)
{
  task_manager.slices = {int64_slice({1}), int64_slice({2})};
  task_manager.execute_response.set_success(true);
  task_manager.status = grpc::Status(grpc::StatusCode::CANCELLED, "cancelled");
  auto const result   = execute();
  EXPECT_EQ(result.outcome, rank_outcome::transport_failure);
  EXPECT_FALSE(result.is_confirmed());
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(TaskManagerClientTest, RejectsAStreamWithoutStatus)
{
  task_manager.slices      = {int64_slice({1})};
  task_manager.omit_status = true;
  auto const result        = execute();
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("without a status"), std::string::npos) << result.message;
}

TEST_F(TaskManagerClientTest, RejectsAMalformedSlice)
{
  task_manager.slices = {int64_slice({1}), std::string("not arrow ipc")};
  task_manager.execute_response.set_success(true);
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("result slice 2 is malformed"), std::string::npos)
    << result.message;
}

TEST_F(FaultBoundaryTest, ExecutePlanStreamRejectsAMessageAfterTheStatus)
{
  gqe::node_manager::execute_plan_stream stream(1);
  gqe::proto::ExecutePlanResponse slice;
  slice.set_arrow_ipc_result(int64_slice({1}));
  gqe::proto::ExecutePlanResponse status;
  status.set_success(true);
  stream.add(slice);
  stream.add(status);
  stream.add(slice);
  auto const result = std::move(stream).finish(grpc::Status::OK);
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("after the status message"), std::string::npos) << result.message;
}

TEST_F(FaultBoundaryTest, ExecutePlanStreamReadsEveryBatchOfASlice)
{
  // A slice with two record batches (a task manager writes one; the node manager reads all).
  auto const schema = arrow::schema({arrow::field("column_0", arrow::int64())});
  auto sink         = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer       = arrow::ipc::MakeStreamWriter(sink, schema).ValueOrDie();
  for (std::int64_t value : {7, 8}) {
    arrow::Int64Builder builder;
    ASSERT_TRUE(builder.Append(value).ok());
    auto const batch = arrow::RecordBatch::Make(schema, 1, {builder.Finish().ValueOrDie()});
    ASSERT_TRUE(writer->WriteRecordBatch(*batch).ok());
  }
  ASSERT_TRUE(writer->Close().ok());
  auto const buffer = sink->Finish().ValueOrDie();

  gqe::node_manager::execute_plan_stream stream(0);
  gqe::proto::ExecutePlanResponse slice;
  slice.set_arrow_ipc_result(buffer->ToString());
  gqe::proto::ExecutePlanResponse status;
  status.set_success(true);
  status.set_result_slices(1);
  stream.add(slice);
  stream.add(status);
  auto const result = std::move(stream).finish(grpc::Status::OK);
  ASSERT_EQ(result.outcome, rank_outcome::success);
  EXPECT_EQ(values_of(result.batches), (std::vector<std::int64_t>{7, 8}));
}

TEST_F(TaskManagerClientTest, RejectsAStatusThatCountsMoreSlicesThanArrived)
{
  // A lost slice: the status counts 3, two arrived (N-1).
  task_manager.slices = {int64_slice({1}), int64_slice({2})};
  task_manager.reported_slices = 3;
  task_manager.execute_response.set_success(true);
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("reports 3 result slices, 2 arrived"), std::string::npos)
    << result.message;
}

// ----- execute_plan_stream alone (no gRPC; the stream's whole contract) -----

namespace {

/// A slice message with the int64 @p values.
gqe::proto::ExecutePlanResponse slice_message(std::vector<std::int64_t> const& values)
{
  gqe::proto::ExecutePlanResponse message;
  message.set_arrow_ipc_result(int64_slice(values));
  return message;
}

/// A status message: success or the given failure, counting @p slices.
gqe::proto::ExecutePlanResponse status_message(std::int64_t slices,
                                               bool success     = true,
                                               bool node_fatal  = false,
                                               bool rank_fatal  = false)
{
  gqe::proto::ExecutePlanResponse message;
  message.set_success(success);
  message.set_node_fatal(node_fatal);
  message.set_rank_fatal(rank_fatal);
  if (!success) { message.set_error_message("scripted failure"); }
  message.set_result_slices(slices);
  return message;
}

/// Feeds @p messages to a stream of rank 4 and finishes it with @p status.
gqe::node_manager::execute_plan_result run_stream(
  std::vector<gqe::proto::ExecutePlanResponse> const& messages,
  grpc::Status const& status = grpc::Status())
{
  gqe::node_manager::execute_plan_stream stream(4);
  for (auto const& message : messages) {
    stream.add(message);
  }
  return std::move(stream).finish(status);
}

}  // namespace

TEST_F(FaultBoundaryTest, StreamKeepsTheSlicesOfASuccessInOrder)
{
  auto const result =
    run_stream({slice_message({1, 2}), slice_message({}), slice_message({3}), status_message(3)});
  ASSERT_EQ(result.outcome, rank_outcome::success) << result.message;
  EXPECT_EQ(result.batches.size(), 3U);
  EXPECT_EQ(values_of(result.batches), (std::vector<std::int64_t>{1, 2, 3}));
  EXPECT_EQ(result.response.rank(), 0);
  EXPECT_TRUE(result.message.empty());
}

TEST_F(FaultBoundaryTest, StreamWithoutSlicesIsAnEmptySuccess)
{
  auto const result = run_stream({status_message(0)});
  ASSERT_EQ(result.outcome, rank_outcome::success) << result.message;
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(FaultBoundaryTest, StreamDiscardsTheSlicesOfAnErrorStatus)
{
  auto const result = run_stream({slice_message({1}), slice_message({2}), status_message(2, false)});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_EQ(result.message, "Task manager rank 4 failed: scripted failure");
}

TEST_F(FaultBoundaryTest, StreamDiscardsTheSlicesOfARankFatalStatus)
{
  auto const result = run_stream({slice_message({1}), status_message(1, false, false, true)});
  EXPECT_EQ(result.outcome, rank_outcome::rank_fatal);
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(FaultBoundaryTest, StreamDiscardsTheSlicesOfANodeFatalStatus)
{
  auto const result = run_stream({slice_message({1}), status_message(1, false, true)});
  EXPECT_EQ(result.outcome, rank_outcome::node_fatal);
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(FaultBoundaryTest, StreamDiscardsTheSlicesOfABrokenStream)
{
  auto const result = run_stream({slice_message({1}), slice_message({2})},
                                 grpc::Status(grpc::StatusCode::UNAVAILABLE, "connection lost"));
  EXPECT_EQ(result.outcome, rank_outcome::transport_failure);
  EXPECT_FALSE(result.is_confirmed());
  EXPECT_TRUE(result.batches.empty());
  EXPECT_EQ(result.message, "Task manager rank 4 failed: connection lost");

  // Also with a success status that arrived before the stream broke.
  auto const late = run_stream({slice_message({1}), status_message(1)},
                               grpc::Status(grpc::StatusCode::CANCELLED, "cancelled"));
  EXPECT_EQ(late.outcome, rank_outcome::transport_failure);
  EXPECT_TRUE(late.batches.empty());
}

TEST_F(FaultBoundaryTest, StreamWithoutStatusIsAnError)
{
  auto const result = run_stream({slice_message({1}), slice_message({2})});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("ended after 2 slices without a status"), std::string::npos)
    << result.message;
}

TEST_F(FaultBoundaryTest, StreamRejectsASliceAfterTheStatus)
{
  auto const result = run_stream({slice_message({1}), status_message(1), slice_message({2})});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("a message after the status message"), std::string::npos)
    << result.message;
}

TEST_F(FaultBoundaryTest, StreamRejectsASecondStatus)
{
  auto const result = run_stream({slice_message({1}), status_message(1), status_message(1)});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
}

TEST_F(FaultBoundaryTest, StreamRejectsAMalformedSlice)
{
  gqe::proto::ExecutePlanResponse bad;
  bad.set_arrow_ipc_result("not arrow ipc");
  auto const result = run_stream({slice_message({1}), bad, slice_message({2}), status_message(3)});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("result slice 2 is malformed"), std::string::npos)
    << result.message;
}

TEST_F(FaultBoundaryTest, StreamPrefersAFailureStatusOverAMalformedSlice)
{
  gqe::proto::ExecutePlanResponse bad;
  bad.set_arrow_ipc_result("not arrow ipc");
  auto const result = run_stream({bad, status_message(1, false, true)});
  EXPECT_EQ(result.outcome, rank_outcome::node_fatal);
  EXPECT_TRUE(result.batches.empty());
}

// UC08 E2 r2: the status counts the slices the task manager sent; a different count arrived means
// a lost or duplicated slice, and the rank's answer is rejected.
TEST_F(FaultBoundaryTest, StreamRejectsASliceCountMismatch)
{
  auto const fewer = run_stream({slice_message({1}), slice_message({2}), status_message(3)});
  EXPECT_EQ(fewer.outcome, rank_outcome::error);
  EXPECT_TRUE(fewer.batches.empty());
  EXPECT_NE(fewer.message.find("reports 3 result slices, 2 arrived"), std::string::npos)
    << fewer.message;

  auto const more = run_stream({slice_message({1}), slice_message({2}), status_message(1)});
  EXPECT_EQ(more.outcome, rank_outcome::error);
  EXPECT_TRUE(more.batches.empty());

  auto const none = run_stream({status_message(1)});
  EXPECT_EQ(none.outcome, rank_outcome::error);

  auto const exact = run_stream({slice_message({1}), slice_message({2}), status_message(2)});
  EXPECT_EQ(exact.outcome, rank_outcome::success) << exact.message;
}

TEST_F(TaskManagerClientTest, ClassifiesStatsRefreshNodeFatal)
{
  task_manager.refresh_response.set_node_fatal(true);
  task_manager.refresh_response.set_error_message("unrecoverable");
  grpc::ClientContext context;
  auto const result = client->refresh_stats(context, gqe::proto::RefreshStatsRequest{});
  EXPECT_EQ(result.outcome, rank_outcome::node_fatal);
  EXPECT_EQ(result.message, "Task manager rank 2 stats refresh failed: unrecoverable");
}

TEST_F(TaskManagerClientTest, ClassifiesStatsRefreshRankFatal)
{
  task_manager.refresh_response.set_rank_fatal(true);
  grpc::ClientContext context;
  EXPECT_EQ(client->refresh_stats(context, gqe::proto::RefreshStatsRequest{}).outcome,
            rank_outcome::rank_fatal);
}

// ----- teardown_state -----

TEST_F(FaultBoundaryTest, TeardownKeepsFirstCause)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_FALSE(teardown.has_begun());
  EXPECT_FALSE(teardown.error().has_value());

  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "first");
  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "second");
  EXPECT_TRUE(teardown.has_begun());
  EXPECT_EQ(teardown.cause(), "first");
  EXPECT_NE(std::string(teardown.error()->what()).find("first"), std::string::npos);
  EXPECT_NE(std::string(teardown.error()->what())
              .find("shutting down because the shared memory is unrecoverable"),
            std::string::npos);
  EXPECT_THROW(teardown.throw_error(), gqe::shared_memory_unrecoverable_error);
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::shared_memory_unrecoverable);
}

TEST_F(FaultBoundaryTest, TeardownForTaskManagersReportsItsOwnErrorAndExitStatus)
{
  using gqe::node_manager::teardown_reason;
  gqe::node_manager::teardown_state teardown;

  EXPECT_THROW(teardown.begin_and_throw(teardown_reason::task_managers_unavailable, "no bootstrap"),
               gqe::node_manager::task_managers_unavailable_error);
  EXPECT_EQ(teardown.reason(), teardown_reason::task_managers_unavailable);
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::task_managers_unavailable);
  EXPECT_NE(std::string(teardown.error()->what())
              .find("shutting down because the task managers could not be restarted"),
            std::string::npos);
  EXPECT_NE(std::string(teardown.error()->what()).find("no bootstrap"), std::string::npos);

  // Later operations get the same error, not a shared-memory one.
  EXPECT_THROW(teardown.throw_if_begun(), gqe::node_manager::task_managers_unavailable_error);
  EXPECT_THROW(teardown.guard([] { return 7; }),
               gqe::node_manager::task_managers_unavailable_error);
}

TEST_F(FaultBoundaryPoisoningTest, FirstTeardownReasonWinsAcrossReasons)
{
  using gqe::node_manager::teardown_reason;
  gqe::node_manager::teardown_state teardown;

  teardown.begin(teardown_reason::task_managers_unavailable, "first");
  // Poisoning observed afterwards does not change the reason, the exit status or the error type.
  gqe::mark_shared_memory_poisoned("in test");
  EXPECT_THROW(teardown.throw_if_poisoned("node manager"),
               gqe::node_manager::task_managers_unavailable_error);
  EXPECT_EQ(teardown.reason(), teardown_reason::task_managers_unavailable);
  EXPECT_EQ(teardown.cause(), "first");
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::task_managers_unavailable);
}

TEST_F(FaultBoundaryTest, ThrowErrorBeforeTeardownIsALogicError)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_THROW(teardown.throw_error(), std::logic_error);
  EXPECT_FALSE(teardown.reason().has_value());
}

TEST_F(FaultBoundaryPoisoningTest, ThrowIfBegunBeginsTeardownOnPoisonedSegment)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_NO_THROW(teardown.throw_if_begun());

  gqe::mark_shared_memory_poisoned("in test");
  EXPECT_THROW(teardown.throw_if_begun(), gqe::shared_memory_unrecoverable_error);
  EXPECT_TRUE(teardown.has_begun());
}

TEST_F(FaultBoundaryTest, GuardPassesThroughResultAndError)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_EQ(teardown.guard([] { return 7; }), 7);
  EXPECT_THROW(teardown.guard([]() -> int { throw std::invalid_argument("bad"); }),
               std::invalid_argument);
  EXPECT_FALSE(teardown.has_begun());
}

TEST_F(FaultBoundaryPoisoningTest, GuardFailsOperationThatPoisonedTheSegment)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_THROW(teardown.guard([] {
    gqe::mark_shared_memory_poisoned("cleanup in test");
    return 7;
  }),
               gqe::shared_memory_unrecoverable_error);
  EXPECT_TRUE(teardown.has_begun());
  EXPECT_THROW(teardown.guard([] { return 7; }), gqe::shared_memory_unrecoverable_error);
}

TEST_F(FaultBoundaryPoisoningTest, GuardBeginsTeardownOnLockException)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_THROW(teardown.guard([]() -> int {
    throw boost::interprocess::lock_exception(boost::interprocess::not_recoverable);
  }),
               gqe::shared_memory_unrecoverable_error);
  EXPECT_TRUE(teardown.has_begun());
}

TEST_F(FaultBoundaryTest, WaitReturnsWhenTeardownBegins)
{
  gqe::node_manager::teardown_state teardown;
  std::stop_source stop;
  auto waiter = std::async(std::launch::async, [&] {
    auto const start = std::chrono::steady_clock::now();
    teardown.wait(stop.get_token(), std::chrono::minutes(1));
    return std::chrono::steady_clock::now() - start;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "in test");
  EXPECT_LT(waiter.get(), std::chrono::seconds(30));
}

// ----- teardown_gate -----

/** @brief A call context for middleware that does not read it. */
class unused_call_context final : public arrow::flight::ServerCallContext {
 public:
  std::string const& peer_identity() const override { return _empty; }
  std::string const& peer() const override { return _empty; }
  void AddHeader(std::string const&, std::string const&) const override {}
  void AddTrailer(std::string const&, std::string const&) const override {}
  arrow::flight::ServerMiddleware* GetMiddleware(std::string const&) const override
  {
    return nullptr;
  }
  bool is_cancelled() const override { return false; }
  arrow::flight::CallHeaders const& incoming_headers() const override { return _headers; }

 private:
  std::string _empty;
  arrow::flight::CallHeaders _headers;
};

TEST_F(FaultBoundaryTest, GateRejectsCallsOnceTeardownBegins)
{
  gqe::node_manager::teardown_state teardown;
  gqe::node_manager::teardown_gate gate(teardown);
  arrow::flight::CallInfo const info{arrow::flight::FlightMethod::DoAction};
  unused_call_context const context;
  std::shared_ptr<arrow::flight::ServerMiddleware> middleware;

  EXPECT_TRUE(gate.StartCall(info, context, &middleware).ok());

  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "in test");
  auto const status = gate.StartCall(info, context, &middleware);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("in test"), std::string::npos);
}

TEST_F(FaultBoundaryTest, GateReportsMissingTaskManagersAsPlainError)
{
  gqe::node_manager::teardown_state teardown;
  gqe::node_manager::teardown_gate gate(teardown);
  arrow::flight::CallInfo const info{arrow::flight::FlightMethod::DoAction};
  unused_call_context const context;
  std::shared_ptr<arrow::flight::ServerMiddleware> middleware;

  teardown.begin(gqe::node_manager::teardown_reason::task_managers_unavailable, "in test");
  auto const status = gate.StartCall(info, context, &middleware);
  ASSERT_FALSE(status.ok());
  // The node exits and does not come back by itself, so the status is not `Unavailable`, which
  // would invite the client to retry against it. The same holds for a shared-memory teardown.
  EXPECT_EQ(arrow::flight::FlightStatusDetail::UnwrapStatus(status), nullptr);

  gqe::node_manager::teardown_state memory_teardown;
  gqe::node_manager::teardown_gate memory_gate(memory_teardown);
  memory_teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "in test");
  auto const memory_status = memory_gate.StartCall(info, context, &middleware);
  ASSERT_FALSE(memory_status.ok());
  EXPECT_EQ(arrow::flight::FlightStatusDetail::UnwrapStatus(memory_status), nullptr);
}

TEST_F(FaultBoundaryPoisoningTest, GateBeginsTeardownOnPoisonedSegment)
{
  gqe::node_manager::teardown_state teardown;
  gqe::node_manager::teardown_gate gate(teardown);
  arrow::flight::CallInfo const info{arrow::flight::FlightMethod::DoAction};
  unused_call_context const context;
  std::shared_ptr<arrow::flight::ServerMiddleware> middleware;

  gqe::mark_shared_memory_poisoned("in test");
  EXPECT_FALSE(gate.StartCall(info, context, &middleware).ok());
  EXPECT_TRUE(teardown.has_begun());
}

// ----- CP7 result path v3: shared slices in the request's result region -----

namespace {

/// Counts the releases and shrinks of a region over host memory.
class counting_owner final : public gqe::node_manager::result_region::owner {
 public:
  void release(std::byte*, std::int64_t) noexcept override { ++releases; }
  std::int64_t shrink(std::byte*, std::int64_t, std::int64_t used) noexcept override
  {
    shrunk_to = used;
    return used;
  }
  int releases           = 0;
  std::int64_t shrunk_to = -1;
};

/// A result region over 64-byte aligned host memory.
struct host_region {
  static constexpr std::int64_t bytes = 1 << 20;
  host_region()
    : memory(static_cast<std::byte*>(::operator new(bytes, std::align_val_t{64}))),
      owner(std::make_shared<counting_owner>()),
      region(std::make_shared<gqe::node_manager::result_region>(owner, memory, bytes, 4096))
  {
  }
  ~host_region()
  {
    region.reset();
    ::operator delete(memory, std::align_val_t{64});
  }
  host_region(host_region const&)            = delete;
  host_region& operator=(host_region const&) = delete;

  /// Writes @p values at byte @p at as a task manager would and returns the slice's message.
  gqe::proto::ExecutePlanResponse shared_slice(std::int64_t at,
                                               std::vector<std::int64_t> const& values)
  {
    auto const data_bytes = static_cast<std::int64_t>(values.size() * sizeof(std::int64_t));
    std::memcpy(memory + at, values.data(), static_cast<std::size_t>(data_bytes));
    gqe::rpc::flat_column_layout layout{
      .null_count = 0, .validity = -1, .data = at, .data_bytes = data_bytes};
    auto const schema = arrow::schema({arrow::field("column_0", arrow::int64())});
    gqe::proto::ExecutePlanResponse message;
    *message.mutable_shared_slice() =
      gqe::rpc::describe_shared_slice(at,
                                      (data_bytes + 63) / 64 * 64,
                                      static_cast<std::int64_t>(values.size()),
                                      *schema,
                                      std::span(&layout, 1));
    return message;
  }

  std::byte* memory;
  std::shared_ptr<counting_owner> owner;
  std::shared_ptr<gqe::node_manager::result_region> region;
};

gqe::node_manager::execute_plan_result run_shared_stream(
  std::shared_ptr<gqe::node_manager::result_region> region,
  std::vector<gqe::proto::ExecutePlanResponse> const& messages,
  grpc::Status const& status = grpc::Status())
{
  gqe::node_manager::execute_plan_stream stream(4, std::move(region));
  for (auto const& message : messages) {
    stream.add(message);
  }
  return std::move(stream).finish(status);
}

gqe::proto::ExecutePlanResponse ipc_message(std::vector<std::int64_t> const& values)
{
  gqe::proto::ExecutePlanResponse message;
  message.set_arrow_ipc_result(int64_slice(values));
  return message;
}

gqe::proto::ExecutePlanResponse status_of(std::int64_t slices, bool success = true)
{
  gqe::proto::ExecutePlanResponse message;
  message.set_success(success);
  if (!success) { message.set_error_message("scripted failure"); }
  message.set_result_slices(slices);
  return message;
}

class ExecutePlanStream : public FaultBoundaryTest {};

}  // namespace

// The shared slices come first, then the IPC slices (the region filled up); the status counts both.
// The batches hold the region, which is shrunk to its used bytes and released once, after them.
TEST_F(ExecutePlanStream, MixedSharedThenIpcSlices)
{
  host_region host;
  auto const owner = host.owner;
  {
    auto result = run_shared_stream(host.region,
                                    {host.shared_slice(0, {1, 2}),
                                     host.shared_slice(64, {3}),
                                     ipc_message({4, 5}),
                                     status_of(3)});
    ASSERT_EQ(result.outcome, rank_outcome::success) << result.message;
    EXPECT_TRUE(result.is_region_confirmed());
    EXPECT_EQ(values_of(result.batches), (std::vector<std::int64_t>{1, 2, 3, 4, 5}));
    EXPECT_EQ(owner->shrunk_to, 128);
    EXPECT_EQ(host.region->bytes(), 128);
    host.region.reset();
    EXPECT_EQ(owner->releases, 0) << "The region was released while its batches live";
  }
  EXPECT_EQ(owner->releases, 1);
}

// A shared slice counts for the status like an IPC slice: one too few is a protocol error.
TEST_F(ExecutePlanStream, SharedSlicesCountInTheStatus)
{
  host_region host;
  auto const result =
    run_shared_stream(host.region, {host.shared_slice(0, {1}), ipc_message({2}), status_of(1)});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("reports 1 result slices, 2 arrived"), std::string::npos)
    << result.message;
}

TEST_F(ExecutePlanStream, SharedSliceWithoutRegionIsProtocolError)
{
  host_region host;
  auto const result = run_shared_stream(nullptr, {host.shared_slice(0, {1}), status_of(1)});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_NE(result.message.find("no result region"), std::string::npos) << result.message;
}

TEST_F(ExecutePlanStream, BothSliceKindsInOneMessageIsProtocolError)
{
  host_region host;
  auto message = host.shared_slice(0, {1});
  message.set_arrow_ipc_result(int64_slice({1}));
  auto const result = run_shared_stream(host.region, {message, status_of(1)});
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_NE(result.message.find("both"), std::string::npos) << result.message;
}

// A failure after shared slices discards them; the region is not shrunk and is released once,
// when the stream's result and the caller's handle are gone (the rank confirmed: it is fenced).
TEST_F(ExecutePlanStream, FailureStatusReleasesRegion)
{
  host_region host;
  auto const owner = host.owner;
  {
    auto const result =
      run_shared_stream(host.region, {host.shared_slice(0, {1, 2}), status_of(1, false)});
    EXPECT_EQ(result.outcome, rank_outcome::error);
    EXPECT_TRUE(result.batches.empty());
  }
  EXPECT_EQ(owner->shrunk_to, -1);
  EXPECT_EQ(owner->releases, 0);
  host.region.reset();
  EXPECT_EQ(owner->releases, 1);
}

// Descriptors outside the region, or overlapping an earlier slice, are protocol errors; the
// region is released once all the same.
TEST_F(ExecutePlanStream, MalformedReleasesRegion)
{
  host_region host;
  auto const owner = host.owner;
  for (auto const& messages :
       {std::vector{host.shared_slice(0, {1}), host.shared_slice(32, {2}), status_of(2)},
        std::vector{host.shared_slice(64, {1}), host.shared_slice(0, {2}), status_of(2)}}) {
    auto const result = run_shared_stream(host.region, messages);
    EXPECT_EQ(result.outcome, rank_outcome::error);
    EXPECT_TRUE(result.batches.empty());
    EXPECT_NE(result.message.find("malformed"), std::string::npos) << result.message;
  }
  {
    auto beyond = host.shared_slice(0, {1});
    beyond.mutable_shared_slice()->set_offset(host_region::bytes - 32);
    auto const result = run_shared_stream(host.region, {beyond, status_of(1)});
    EXPECT_EQ(result.outcome, rank_outcome::error);
  }
  EXPECT_EQ(owner->releases, 0);
  host.region.reset();
  EXPECT_EQ(owner->releases, 1);
}

// The node manager reads a region's bytes only after the task manager's descriptor of the slice
// that holds them arrived: the region refuses any read beyond the published extent.
TEST_F(ExecutePlanStream, ReadsRegionOnlyAfterSliceDescriptor)
{
  host_region host;
  auto& region = *host.region;
  EXPECT_EQ(region.published(), 0);
  EXPECT_THROW(std::ignore = region.view(0, 8), std::logic_error);

  gqe::node_manager::execute_plan_stream stream(4, host.region);
  stream.add(host.shared_slice(0, {1, 2}));
  EXPECT_EQ(region.published(), 64);
  EXPECT_NO_THROW(std::ignore = region.view(0, 64));
  EXPECT_THROW(std::ignore = region.view(64, 1), std::logic_error);
  EXPECT_THROW(std::ignore = region.view(60, 8), std::logic_error);
  EXPECT_THROW(std::ignore = region.view(-1, 1), std::logic_error);
  EXPECT_THROW(region.publish(32), std::logic_error) << "the extent never shrinks";
  EXPECT_THROW(region.publish(host_region::bytes + 1), std::logic_error);

  stream.add(host.shared_slice(128, {3}));
  EXPECT_EQ(region.published(), 192);
  EXPECT_NO_THROW(std::ignore = region.view(64, 128));
  stream.add(status_of(2));
  auto const result = std::move(stream).finish(grpc::Status());
  ASSERT_EQ(result.outcome, rank_outcome::success) << result.message;
  EXPECT_EQ(values_of(result.batches), (std::vector<std::int64_t>{1, 2, 3}));
}

// A broken stream (cancelled, deadline, crash) leaves the rank unconfirmed: no batches, and the
// region stays with the caller, which hands it to the group's quarantine.
TEST_F(ExecutePlanStream, BrokenStreamKeepsRegionForQuarantine)
{
  host_region host;
  auto const owner  = host.owner;
  auto const result = run_shared_stream(
    host.region, {host.shared_slice(0, {1})}, grpc::Status(grpc::StatusCode::CANCELLED, "gone"));
  EXPECT_EQ(result.outcome, rank_outcome::transport_failure);
  EXPECT_FALSE(result.is_confirmed());
  EXPECT_TRUE(result.batches.empty());
  EXPECT_EQ(owner->shrunk_to, -1);
  EXPECT_EQ(owner->releases, 0);
}

// Review r1 (B): a stream that ends OK without its final status is confirmed for the group (the
// rank's handler returned), but not for the region: only the status says the rank stopped
// writing it. A failure status confirms the region (the rank finished, unsuccessfully).
TEST_F(ExecutePlanStream, RegionConfirmedOnlyByTheFinalStatus)
{
  {
    host_region host;
    auto const owner  = host.owner;
    auto const result = run_shared_stream(host.region, {host.shared_slice(0, {1})});
    EXPECT_EQ(result.outcome, rank_outcome::error);
    EXPECT_TRUE(result.is_confirmed());
    EXPECT_FALSE(result.has_final_status);
    EXPECT_FALSE(result.is_region_confirmed());
    EXPECT_TRUE(result.batches.empty());
    EXPECT_EQ(owner->shrunk_to, -1);
  }
  {
    host_region host;
    auto const result =
      run_shared_stream(host.region, {host.shared_slice(0, {1}), status_of(1, false)});
    EXPECT_NE(result.outcome, rank_outcome::success);
    EXPECT_TRUE(result.has_final_status);
    EXPECT_TRUE(result.is_region_confirmed());
  }
  {
    // A status, then the stream broke: not confirmed at all.
    host_region host;
    auto const result = run_shared_stream(host.region,
                                          {host.shared_slice(0, {1}), status_of(1)},
                                          grpc::Status(grpc::StatusCode::UNAVAILABLE, "gone"));
    EXPECT_FALSE(result.is_confirmed());
    EXPECT_FALSE(result.is_region_confirmed());
  }
}

namespace {

std::mutex e6_mutex;
std::vector<std::string> e6_marks;

void record_e6(gqe::utility::detail::evidence_event event, std::string_view message) noexcept
{
  if (event != gqe::utility::detail::evidence_event::mark) { return; }
  if (message.find("result_handoff") == std::string_view::npos) { return; }
  try {
    std::scoped_lock guard(e6_mutex);
    e6_marks.emplace_back(message);
  } catch (...) {
  }
}

/// The `result_handoff` marks of one stream with query "q-e6".
std::vector<std::string> handoff_marks(std::shared_ptr<gqe::node_manager::result_region> region,
                                       std::vector<gqe::proto::ExecutePlanResponse> const& messages)
{
  {
    std::scoped_lock guard(e6_mutex);
    e6_marks.clear();
  }
  gqe::utility::detail::set_evidence_sink(&record_e6);
  {
    gqe::node_manager::execute_plan_stream stream(4, std::move(region), "q-e6");
    for (auto const& message : messages) {
      stream.add(message);
    }
    std::ignore = std::move(stream).finish(grpc::Status());
  }
  gqe::utility::detail::set_evidence_sink(nullptr);
  std::scoped_lock guard(e6_mutex);
  return e6_marks;
}

}  // namespace

// Review r1 (B): E6 counts the slice messages of each transport as they arrive, also a rejected
// or drained shared slice (not as total minus decoded shared slices). Runs in the ctest entry
// fault_boundary_evidence (GQE_EVIDENCE=1).
TEST_F(ExecutePlanStream, E6CountsTransportsOnArrival)
{
  if (!gqe::utility::evidence_enabled()) { GTEST_SKIP() << "Needs GQE_EVIDENCE=1"; }
  {
    host_region host;
    auto const marks = handoff_marks(
      host.region,
      {host.shared_slice(0, {1}), host.shared_slice(64, {2}), ipc_message({3}), status_of(3)});
    ASSERT_EQ(marks.size(), 1U);
    EXPECT_NE(marks[0].find("result_handoff:q-e6:4:ok:2:1:128"), std::string::npos) << marks[0];
  }
  {
    // An out-of-range shared descriptor, then a failure status: one shared slice arrived, none
    // over IPC.
    host_region host;
    auto beyond = host.shared_slice(0, {1});
    beyond.mutable_shared_slice()->set_offset(host.region->bytes());
    auto const marks = handoff_marks(host.region, {beyond, status_of(1, false)});
    ASSERT_EQ(marks.size(), 1U);
    EXPECT_NE(marks[0].find("result_handoff:q-e6:4:discarded:1:0:0"), std::string::npos)
      << marks[0];
  }
  {
    // Review r2: a shared slice after the status still counts as arrived.
    host_region host;
    auto const marks = handoff_marks(host.region, {status_of(0), host.shared_slice(0, {1})});
    ASSERT_EQ(marks.size(), 1U);
    EXPECT_NE(marks[0].find("result_handoff:q-e6:4:discarded:1:0:"), std::string::npos)
      << marks[0];
  }
}

}  // namespace
