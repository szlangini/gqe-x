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

#include <gqe/task_manager/service.hpp>

#include <gqe/node_manager/fault_boundary.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/set.hpp>
#include <gqe/rpc/result_stream.hpp>
#include <gqe/rpc/serialization/physical_plan.hpp>
#include <gqe/rpc/serialization/plan_message.hpp>
#include <gqe/rpc/serialization/uuid.hpp>
#include <gqe/storage/shared_memory.hpp>
#include <gqe/task_manager/owner_thread.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/uuid.hpp>

#include <gtest/gtest.h>

#include <boost/interprocess/exceptions.hpp>
#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <arrow/api.h>

#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using gqe::task_manager::owner_thread;
using gqe::task_manager::service;
using gqe::task_manager::task_manager_state;

constexpr int test_rank = 3;

/// Deadline for each RPC and wait, so that a regression that blocks fails instead of hanging.
constexpr auto test_timeout = std::chrono::seconds(30);

/** @brief Sets a deadline of `test_timeout` on a client context. */
void set_test_deadline(grpc::ClientContext& ctx)
{
  ctx.set_deadline(std::chrono::system_clock::now() + test_timeout);
}

/**
 * @brief Runs a task-manager service with stub callbacks on an in-process gRPC server.
 *
 * No callback does GPU work, so these tests need no GPU and no NVSHMEM.
 */
class TaskManagerServiceTest : public ::testing::Test {
 protected:
  TaskManagerServiceTest()
    : svc(owner, [](auto&&...) -> service::execution_result {
        throw std::logic_error("ExecutePlan is not used by these tests");
      })
  {
    svc.on_init_nvshmem([this](int, int, std::string_view) -> service::init_nvshmem_result {
      record_callback_thread();
      if (is_init_failing) { throw std::runtime_error("injected InitNvshmem failure"); }
      return {nullptr, "localhost:1"};
    });
    svc.on_set_peer_info([this](std::vector<gqe::peer_info>) {
      record_callback_thread();
      if (is_set_peer_info_failing) { throw std::runtime_error("injected SetPeerInfo failure"); }
    });
    svc.on_refresh_stats([this](auto&&...) {
      record_callback_thread();
      refresh_started.set_value();
      refresh_release.wait();
    });
    svc.on_fail_stop([this](std::string_view reason) {
      std::scoped_lock guard(mutex);
      fail_stop_reasons.emplace_back(reason);
    });
  }

  void SetUp() override
  {
    grpc::ServerBuilder builder;
    builder.RegisterService(&svc);
    server = builder.BuildAndStart();
    ASSERT_NE(server, nullptr);
    stub = gqe::proto::TaskManagerService::NewStub(server->InProcessChannel({}));
  }

  void TearDown() override
  {
    release_refreshes();  // `Shutdown` waits for running handlers.
    server->Shutdown();
    owner.stop();
  }

  void record_callback_thread()
  {
    std::scoped_lock guard(mutex);
    callback_threads.push_back(std::this_thread::get_id());
  }

  grpc::Status init_nvshmem(gqe::proto::InitNvshmemResponse& response)
  {
    grpc::ClientContext ctx;
    set_test_deadline(ctx);
    gqe::proto::InitNvshmemRequest request;
    request.set_rank(test_rank);
    request.set_num_ranks(test_rank + 1);
    return stub->InitNvshmem(&ctx, request, &response);
  }

  grpc::Status set_peer_info(gqe::proto::SetPeerInfoResponse& response)
  {
    grpc::ClientContext ctx;
    set_test_deadline(ctx);
    gqe::proto::SetPeerInfoRequest request;
    return stub->SetPeerInfo(&ctx, request, &response);
  }

  grpc::Status refresh_stats(gqe::proto::RefreshStatsResponse& response)
  {
    grpc::ClientContext ctx;
    set_test_deadline(ctx);
    gqe::proto::RefreshStatsRequest request;
    *request.mutable_query_id() = gqe::rpc::serialize_uuid(gqe::utility::uuid::generate());
    return stub->RefreshStatsTables(&ctx, request, &response);
  }

  gqe::proto::HealthCheckResponse health_check()
  {
    grpc::ClientContext ctx;
    set_test_deadline(ctx);
    gqe::proto::HealthCheckRequest request;
    gqe::proto::HealthCheckResponse response;
    EXPECT_TRUE(stub->HealthCheck(&ctx, request, &response).ok());
    return response;
  }

  /** @brief Bootstrap the service to `ready`. */
  void bootstrap()
  {
    gqe::proto::InitNvshmemResponse init_response;
    ASSERT_TRUE(init_nvshmem(init_response).ok());
    ASSERT_TRUE(init_response.success());
    gqe::proto::SetPeerInfoResponse peer_response;
    ASSERT_TRUE(set_peer_info(peer_response).ok());
    ASSERT_TRUE(peer_response.success());
    ASSERT_EQ(svc.state(), task_manager_state::ready);
  }

  /** @brief Let refresh callbacks return immediately. Can be called more than once. */
  void release_refreshes()
  {
    std::call_once(release_once, [this] { release_promise.set_value(); });
  }

  owner_thread owner;
  service svc;
  std::unique_ptr<grpc::Server> server;
  std::unique_ptr<gqe::proto::TaskManagerService::Stub> stub;

  bool is_init_failing          = false;
  bool is_set_peer_info_failing = false;

  std::promise<void> refresh_started;
  std::promise<void> release_promise;
  std::once_flag release_once;
  std::shared_future<void> refresh_release = release_promise.get_future().share();

  std::mutex mutex;
  std::vector<std::thread::id> callback_threads;  ///< Protected by `mutex`.
  std::vector<std::string> fail_stop_reasons;     ///< Protected by `mutex`.
};

}  // namespace

/**
 * @brief Test the state transitions of a successful bootstrap, and that every callback runs on the
 * owner thread.
 */
TEST_F(TaskManagerServiceTest, BootstrapRunsCallbacksOnOwnerThread)
{
  EXPECT_EQ(svc.state(), task_manager_state::starting);
  EXPECT_FALSE(health_check().healthy());

  gqe::proto::InitNvshmemResponse init_response;
  ASSERT_TRUE(init_nvshmem(init_response).ok());
  EXPECT_TRUE(init_response.success());
  EXPECT_EQ(init_response.grpc_address(), "localhost:1");
  EXPECT_EQ(svc.state(), task_manager_state::nvshmem_ready);
  auto health = health_check();
  EXPECT_TRUE(health.healthy());
  EXPECT_EQ(health.rank(), test_rank);

  gqe::proto::SetPeerInfoResponse peer_response;
  ASSERT_TRUE(set_peer_info(peer_response).ok());
  EXPECT_TRUE(peer_response.success());
  EXPECT_EQ(svc.state(), task_manager_state::ready);

  release_refreshes();
  gqe::proto::RefreshStatsResponse refresh_response;
  ASSERT_TRUE(refresh_stats(refresh_response).ok());
  EXPECT_TRUE(refresh_response.success());
  EXPECT_EQ(refresh_response.rank(), test_rank);

  auto const owner_id = [&] {
    std::thread::id id;
    owner.submit([&id] { id = std::this_thread::get_id(); }).get();
    return id;
  }();
  std::scoped_lock guard(mutex);
  ASSERT_EQ(callback_threads.size(), 3);
  for (auto const& id : callback_threads) {
    EXPECT_EQ(id, owner_id);
  }
  EXPECT_TRUE(fail_stop_reasons.empty());
}

/**
 * @brief Test that RPCs sent in the wrong state are rejected without running their callbacks.
 */
TEST_F(TaskManagerServiceTest, RejectsRequestsInWrongState)
{
  gqe::proto::RefreshStatsResponse refresh_response;
  EXPECT_EQ(refresh_stats(refresh_response).error_code(), grpc::StatusCode::UNAVAILABLE);

  gqe::proto::SetPeerInfoResponse peer_response;
  EXPECT_EQ(set_peer_info(peer_response).error_code(), grpc::StatusCode::FAILED_PRECONDITION);

  bootstrap();

  gqe::proto::InitNvshmemResponse init_response;
  EXPECT_EQ(init_nvshmem(init_response).error_code(), grpc::StatusCode::FAILED_PRECONDITION);
  EXPECT_EQ(set_peer_info(peer_response).error_code(), grpc::StatusCode::FAILED_PRECONDITION);

  grpc::ClientContext ctx;
  set_test_deadline(ctx);
  gqe::proto::GenerateUidRequest uid_request;
  gqe::proto::GenerateUidResponse uid_response;
  EXPECT_EQ(stub->GenerateNvshmemUid(&ctx, uid_request, &uid_response).error_code(),
            grpc::StatusCode::FAILED_PRECONDITION);

  std::scoped_lock guard(mutex);
  EXPECT_EQ(callback_threads.size(), 2);  // Only the bootstrap callbacks ran.
}

/**
 * @brief Test that a second operation is rejected while one is running, that `HealthCheck` still
 * answers, and that the task manager accepts operations again afterwards.
 */
TEST_F(TaskManagerServiceTest, RejectsOperationWhileBusy)
{
  bootstrap();

  gqe::proto::RefreshStatsResponse first_response;
  auto first = std::async(std::launch::async, [&] { return refresh_stats(first_response); });
  // Release the first callback on every exit path, before `first` waits for it in its destructor.
  // Otherwise a failed assertion below would hang the test.
  struct release_guard {
    std::function<void()> release;
    ~release_guard() { release(); }
  } guard{[this] { release_refreshes(); }};
  ASSERT_EQ(refresh_started.get_future().wait_for(test_timeout), std::future_status::ready)
    << "The first RefreshStatsTables callback did not start";

  gqe::proto::RefreshStatsResponse second_response;
  auto const second = refresh_stats(second_response);
  EXPECT_EQ(second.error_code(), grpc::StatusCode::FAILED_PRECONDITION);
  EXPECT_NE(second.error_message().find("still running another operation"), std::string::npos);
  EXPECT_TRUE(health_check().healthy());

  release_refreshes();
  auto const first_status = first.get();
  ASSERT_TRUE(first_status.ok());
  EXPECT_TRUE(first_response.success());

  // `refresh_started` is satisfied, so later refresh callbacks must not set it again.
  svc.on_refresh_stats([](auto&&...) {});
  gqe::proto::RefreshStatsResponse third_response;
  ASSERT_TRUE(refresh_stats(third_response).ok());
  EXPECT_TRUE(third_response.success());
}

/**
 * @brief Test that a failed `InitNvshmem` answers with the error, then fails stop.
 */
TEST_F(TaskManagerServiceTest, FailedInitNvshmemFailsStop)
{
  is_init_failing = true;
  gqe::proto::InitNvshmemResponse response;
  ASSERT_TRUE(init_nvshmem(response).ok());
  EXPECT_FALSE(response.success());
  EXPECT_NE(response.error_message().find("injected InitNvshmem failure"), std::string::npos);

  EXPECT_EQ(svc.state(), task_manager_state::stopping);
  EXPECT_FALSE(health_check().healthy());
  {
    std::scoped_lock guard(mutex);
    ASSERT_EQ(fail_stop_reasons.size(), 1);
    EXPECT_NE(fail_stop_reasons.front().find("injected InitNvshmem failure"), std::string::npos);
  }

  // A retry is rejected: NVSHMEM cannot be initialized again in this process.
  is_init_failing = false;
  EXPECT_EQ(init_nvshmem(response).error_code(), grpc::StatusCode::FAILED_PRECONDITION);
}

/**
 * @brief Test that a failed `SetPeerInfo` fails stop.
 */
TEST_F(TaskManagerServiceTest, FailedSetPeerInfoFailsStop)
{
  gqe::proto::InitNvshmemResponse init_response;
  ASSERT_TRUE(init_nvshmem(init_response).ok());

  is_set_peer_info_failing = true;
  gqe::proto::SetPeerInfoResponse response;
  ASSERT_TRUE(set_peer_info(response).ok());
  EXPECT_FALSE(response.success());
  // The reason reaches the node manager in the response, so that it can report why bootstrap
  // failed.
  EXPECT_NE(response.error_message().find("injected SetPeerInfo failure"), std::string::npos);

  EXPECT_EQ(svc.state(), task_manager_state::stopping);
  std::scoped_lock guard(mutex);
  ASSERT_EQ(fail_stop_reasons.size(), 1);
  EXPECT_NE(fail_stop_reasons.front().find("injected SetPeerInfo failure"), std::string::npos);
}

/**
 * @brief Test that an operation is answered with `UNAVAILABLE` once the owner thread has stopped.
 */
TEST_F(TaskManagerServiceTest, RejectsOperationAfterOwnerStops)
{
  bootstrap();
  owner.stop();

  gqe::proto::RefreshStatsResponse response;
  EXPECT_EQ(refresh_stats(response).error_code(), grpc::StatusCode::UNAVAILABLE);
}

// ----- Unrecoverable shared memory -----

namespace {

/**
 * @brief Runs operations on a bootstrapped service, to test that their responses report an
 * unrecoverable shared memory as `node_fatal`, taking precedence over success and over the
 * operation's own error.
 */
class TaskManagerServicePoisoningTest : public TaskManagerServiceTest {
 protected:
  // Poisoning is sticky for the process, and only a build with the CMake option
  // `GQE_ENABLE_FAULT_INJECTION` can clear it between tests, so without the option these tests
  // skip.
  void SetUp() override
  {
#ifndef GQE_ENABLE_FAULT_INJECTION
    GTEST_SKIP() << "Needs a build configured with -DGQE_ENABLE_FAULT_INJECTION=ON";
#else
    gqe::detail::reset_shared_memory_poisoned_for_testing();
    TaskManagerServiceTest::SetUp();
    bootstrap();
    release_refreshes();
    svc.on_refresh_stats([this](auto&&...) { refresh_behavior(); });
#endif
  }

  void TearDown() override
  {
#ifdef GQE_ENABLE_FAULT_INJECTION
    gqe::detail::reset_shared_memory_poisoned_for_testing();
    TaskManagerServiceTest::TearDown();
#endif
  }

  /// Call RefreshStatsTables with an empty, well-formed request.
  gqe::proto::RefreshStatsResponse call_refresh_stats()
  {
    gqe::proto::RefreshStatsResponse response;
    EXPECT_TRUE(refresh_stats(response).ok());
    return response;
  }

  /// Behavior of the stubbed refresh-stats operation.
  std::function<void()> refresh_behavior = [] {};
};

}  // namespace

TEST_F(TaskManagerServicePoisoningTest, HealthySuccessIsNotNodeFatal)
{
  auto const response = call_refresh_stats();
  EXPECT_TRUE(response.success());
  EXPECT_FALSE(response.node_fatal());
}

TEST_F(TaskManagerServicePoisoningTest, PoisoningDuringSuccessfulOperationIsNodeFatal)
{
  // Models a noexcept cleanup that swallowed a lock failure.
  refresh_behavior = [] { gqe::mark_shared_memory_poisoned("cleanup in test"); };

  auto const response = call_refresh_stats();
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_NE(response.error_message().find("cleanup in test"), std::string::npos);
}

TEST_F(TaskManagerServicePoisoningTest, LockExceptionIsNodeFatal)
{
  refresh_behavior = [] {
    throw boost::interprocess::lock_exception(boost::interprocess::not_recoverable);
  };

  auto const response = call_refresh_stats();
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_TRUE(gqe::is_shared_memory_poisoned());
}

TEST_F(TaskManagerServicePoisoningTest, PoisoningTakesPrecedenceOverOperationError)
{
  // Cleanup while the operation was already failing poisoned the segment.
  refresh_behavior = [] {
    gqe::mark_shared_memory_poisoned("cleanup in test");
    throw std::runtime_error("original failure");
  };

  auto const response = call_refresh_stats();
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_NE(response.error_message().find("cleanup in test"), std::string::npos);
  EXPECT_NE(response.error_message().find("original failure"), std::string::npos);
}

TEST_F(TaskManagerServicePoisoningTest, OrdinaryErrorIsNotNodeFatal)
{
  refresh_behavior = [] { throw std::runtime_error("original failure"); };

  auto const response = call_refresh_stats();
  EXPECT_FALSE(response.success());
  EXPECT_FALSE(response.node_fatal());
  EXPECT_EQ(response.error_message(), "original failure");
}

TEST_F(TaskManagerServicePoisoningTest, ExecutePlanReportsNodeFatalInsteadOfFatal)
{
  gqe::mark_shared_memory_poisoned("earlier operation");

  grpc::ClientContext ctx;
  set_test_deadline(ctx);
  gqe::proto::ExecutePlanRequest request;
  *request.mutable_query_id() = gqe::rpc::serialize_uuid(gqe::utility::uuid::generate());
  // UC08 E2: the stream holds only the status message.
  auto reader = stub->ExecutePlan(&ctx, request);
  gqe::proto::ExecutePlanResponse response;
  ASSERT_TRUE(reader->Read(&response));
  gqe::proto::ExecutePlanResponse extra;
  EXPECT_FALSE(reader->Read(&extra));
  ASSERT_TRUE(reader->Finish().ok());
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_FALSE(response.rank_fatal());
  EXPECT_TRUE(response.arrow_ipc_result().empty());
  EXPECT_EQ(response.result_slices(), 0);
  EXPECT_NE(response.error_message().find("earlier operation"), std::string::npos);
}

namespace {

/**
 * @brief A left-deep chain of `num_unions` binary UNION ALLs over one-column reads, as the
 * Substrait parser builds a (num_unions + 1)-input UNION ALL; about two messages per union.
 */
std::shared_ptr<gqe::physical::relation> make_union_chain(int num_unions)
{
  auto const make_read = [] {
    return std::make_shared<gqe::physical::read_relation>(
      std::vector<std::shared_ptr<gqe::physical::relation>>{},
      std::vector<std::string>{"k"},
      "t",
      nullptr,
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT64)});
  };
  std::shared_ptr<gqe::physical::relation> root = make_read();
  for (int i = 0; i < num_unions; ++i) {
    root = std::make_shared<gqe::physical::union_all_relation>(std::move(root), make_read());
  }
  return root;
}

/** @brief Number of UNION ALLs on the left spine of `root`. */
int union_depth(gqe::physical::relation const* root)
{
  int depth = 0;
  while (root->type() == gqe::physical::relation::relation_type::union_all) {
    ++depth;
    root = root->children_unsafe()[0];
  }
  return depth;
}

/**
 * @brief The service with an execute callback that records the depth of the plan it receives
 * (KNOWN-GQE-LIMITS B-24: plans nested deeper than protobuf's default bound of 100 messages).
 */
class TaskManagerServiceDeepPlanTest : public ::testing::Test {
 protected:
  TaskManagerServiceDeepPlanTest()
    : svc(owner,
          [this](gqe::physical::identified_plan plan,
                 gqe::utility::uuid,
                 std::vector<gqe::storage::descriptor>,
                 gqe::optimization_parameters,
                 service::result_transport const& results,
                 std::optional<gqe::storage::device_cache_scope>) -> service::execution_result {
            received_union_depth  = union_depth(plan.root().get());
            received_region_bytes = results.region_bytes;
            if (transport_behavior) {
              transport_behavior(results);
            } else {
              execute_behavior(results.send_ipc);
            }
            return {false, {}};
          })
  {
    svc.on_init_nvshmem([](int, int, std::string_view) -> service::init_nvshmem_result {
      return {nullptr, "localhost:1"};
    });
    svc.on_set_peer_info([](std::vector<gqe::peer_info>) {});
    svc.on_fail_stop([](std::string_view) {});
  }

  void SetUp() override
  {
    grpc::ServerBuilder builder;
    builder.RegisterService(&svc);
    server = builder.BuildAndStart();
    ASSERT_NE(server, nullptr);
    stub = gqe::proto::TaskManagerService::NewStub(server->InProcessChannel({}));

    grpc::ClientContext init_ctx;
    set_test_deadline(init_ctx);
    gqe::proto::InitNvshmemRequest init_request;
    init_request.set_rank(0);
    init_request.set_num_ranks(1);
    gqe::proto::InitNvshmemResponse init_response;
    ASSERT_TRUE(stub->InitNvshmem(&init_ctx, init_request, &init_response).ok());
    ASSERT_TRUE(init_response.success());
    grpc::ClientContext peer_ctx;
    set_test_deadline(peer_ctx);
    gqe::proto::SetPeerInfoRequest peer_request;
    gqe::proto::SetPeerInfoResponse peer_response;
    ASSERT_TRUE(stub->SetPeerInfo(&peer_ctx, peer_request, &peer_response).ok());
    ASSERT_TRUE(peer_response.success());
    ASSERT_EQ(svc.state(), task_manager_state::ready);
  }

  void TearDown() override
  {
    // SetUp asserts that the server started; a failed start must not crash here as well.
    if (server != nullptr) { server->Shutdown(); }
    owner.stop();
  }

  /** @brief An ExecutePlan request for `plan`, as bytes (`as_bytes`) or as the message field. */
  static gqe::proto::ExecutePlanRequest make_request(std::shared_ptr<gqe::physical::relation> plan,
                                                     bool as_bytes)
  {
    gqe::proto::ExecutePlanRequest request;
    *request.mutable_query_id() = gqe::rpc::serialize_uuid(gqe::utility::uuid::generate());
    auto serialized =
      gqe::rpc::serialize_physical_plan(gqe::physical::make_identified_plan(std::move(plan)));
    if (as_bytes) {
      request.set_physical_plan_bytes(serialized.SerializeAsString());
    } else {
      *request.mutable_physical_plan() = std::move(serialized);
    }
    return request;
  }

  /**
   * @brief Calls ExecutePlan and reads its stream (UC08 E2): the slices into @ref received_slices,
   * the last message into @p response.
   */
  grpc::Status execute(gqe::proto::ExecutePlanRequest const& request,
                       gqe::proto::ExecutePlanResponse& response)
  {
    grpc::ClientContext ctx;
    set_test_deadline(ctx);
    received_slices.clear();
    auto reader = stub->ExecutePlan(&ctx, request);
    gqe::proto::ExecutePlanResponse message;
    while (reader->Read(&message)) {
      if (!message.arrow_ipc_result().empty()) {
        received_slices.push_back(message.arrow_ipc_result());
      }
      response = message;
    }
    return reader->Finish();
  }

  int received_union_depth = -1;  ///< Written by the execute callback on the owner thread.
  /// CP7: the region bytes the execute callback's transport carried; -1 before any call.
  std::int64_t received_region_bytes = -1;
  /// CP7: if set, what the execute callback does with its whole transport instead.
  std::function<void(service::result_transport const&)> transport_behavior;
  /// What the execute callback does with its slice sink; by default it sends one slice.
  std::function<void(service::result_sink const&)> execute_behavior =
    [](service::result_sink const& send_slice) { send_slice("result"); };
  std::vector<std::string> received_slices;  ///< The slices of the last `execute`.
  owner_thread owner;
  service svc;
  std::unique_ptr<grpc::Server> server;
  std::unique_ptr<gqe::proto::TaskManagerService::Stub> stub;
};

}  // namespace

// A 300-union chain (about 600 nested messages) arrives intact as bytes; before F7 the node
// manager sent the message field, which gRPC rejected (INTERNAL, empty message: Prod-DS U200).
TEST_F(TaskManagerServiceDeepPlanTest, DeepPlanAsBytesIsExecuted)
{
  gqe::proto::ExecutePlanResponse response;
  ASSERT_TRUE(execute(make_request(make_union_chain(300), /*as_bytes=*/true), response).ok());
  EXPECT_TRUE(response.success()) << response.error_message();
  EXPECT_TRUE(response.arrow_ipc_result().empty());
  EXPECT_EQ(received_slices, std::vector<std::string>{"result"});
  EXPECT_EQ(response.result_slices(), 1);
  EXPECT_EQ(received_union_depth, 300);
}

// UC08 E2: every slice the execute callback sends arrives in order, before the status message,
// which carries no slice.
TEST_F(TaskManagerServiceDeepPlanTest, ExecutePlanStreamsSlicesBeforeTheStatus)
{
  execute_behavior = [](service::result_sink const& send_slice) {
    send_slice("first");
    send_slice("second");
    send_slice("third");
  };
  gqe::proto::ExecutePlanResponse response;
  ASSERT_TRUE(execute(make_request(make_union_chain(1), /*as_bytes=*/true), response).ok());
  EXPECT_TRUE(response.success()) << response.error_message();
  EXPECT_TRUE(response.arrow_ipc_result().empty());
  EXPECT_EQ(response.rank(), 0);
  EXPECT_EQ(received_slices, (std::vector<std::string>{"first", "second", "third"}));
  // UC08 E2 r2: the status counts the slices sent, for the node manager's cross-check.
  EXPECT_EQ(response.result_slices(), 3);
}

// UC08 E2 (design review F4a): a failure after some slices went out is reported in the status
// message, and the node manager's client discards the slices, so the partial result never counts.
TEST_F(TaskManagerServiceDeepPlanTest, ExecutePlanFailureAfterSlicesDiscardsThem)
{
  auto const slice = [] {
    arrow::Int64Builder builder;
    EXPECT_TRUE(builder.AppendValues({1, 2, 3}).ok());
    auto const schema = arrow::schema({arrow::field("column_0", arrow::int64())});
    auto const batch = arrow::RecordBatch::Make(schema, 3, {builder.Finish().ValueOrDie()});
    return gqe::rpc::to_arrow_ipc(*batch);
  }();
  execute_behavior = [&](service::result_sink const& send_slice) {
    send_slice(slice);
    throw std::runtime_error("failed after one slice");
  };
  gqe::proto::ExecutePlanResponse response;
  ASSERT_TRUE(execute(make_request(make_union_chain(1), /*as_bytes=*/true), response).ok());
  EXPECT_FALSE(response.success());
  EXPECT_EQ(response.error_message(), "failed after one slice");
  EXPECT_EQ(received_slices, std::vector<std::string>{slice});
  EXPECT_EQ(response.result_slices(), 1);

  gqe::node_manager::task_manager_client client(server->InProcessChannel({}), 0);
  grpc::ClientContext ctx;
  set_test_deadline(ctx);
  auto const result = client.execute_plan(ctx, make_request(make_union_chain(1), true));
  EXPECT_EQ(result.outcome, gqe::node_manager::rank_outcome::error);
  EXPECT_TRUE(result.batches.empty());
  EXPECT_EQ(svc.state(), task_manager_state::ready);

  // The same slice with a success status is the rank's result.
  execute_behavior = [&](service::result_sink const& send_slice) { send_slice(slice); };
  grpc::ClientContext next_ctx;
  set_test_deadline(next_ctx);
  auto const next = client.execute_plan(next_ctx, make_request(make_union_chain(1), true));
  ASSERT_EQ(next.outcome, gqe::node_manager::rank_outcome::success) << next.message;
  ASSERT_EQ(next.batches.size(), 1U);
  EXPECT_EQ(next.batches[0]->num_rows(), 3);
}

// CP7 result path v3: a request's result region reaches the execute callback, whose shared slices
// and IPC slices go out in order before the status, which counts both. Without a region, the
// callback has no shared transport.
TEST_F(TaskManagerServiceDeepPlanTest, ExecutePlanForwardsResultRegionAndSharedSlices)
{
  auto request = make_request(make_union_chain(1), /*as_bytes=*/true);
  request.mutable_result_region()->set_handle(8192);
  request.mutable_result_region()->set_bytes(std::int64_t{1} << 20);
  bool had_region    = false;
  transport_behavior = [&](service::result_transport const& results) {
    had_region = results.has_region();
    EXPECT_EQ(results.region_handle, 8192);
    gqe::proto::SharedResultSlice shared;
    shared.set_offset(0);
    shared.set_bytes(64);
    shared.set_num_rows(1);
    results.send_shared(shared);
    results.send_ipc("after");
  };
  grpc::ClientContext ctx;
  set_test_deadline(ctx);
  auto reader = stub->ExecutePlan(&ctx, request);
  std::vector<gqe::proto::ExecutePlanResponse> messages;
  gqe::proto::ExecutePlanResponse message;
  while (reader->Read(&message)) {
    messages.push_back(message);
  }
  ASSERT_TRUE(reader->Finish().ok());
  EXPECT_TRUE(had_region);
  EXPECT_EQ(received_region_bytes, std::int64_t{1} << 20);
  ASSERT_EQ(messages.size(), 3U);
  EXPECT_TRUE(messages[0].has_shared_slice());
  EXPECT_TRUE(messages[0].arrow_ipc_result().empty());
  EXPECT_EQ(messages[0].shared_slice().bytes(), 64);
  EXPECT_FALSE(messages[1].has_shared_slice());
  EXPECT_EQ(messages[1].arrow_ipc_result(), "after");
  EXPECT_TRUE(messages[2].success()) << messages[2].error_message();
  EXPECT_FALSE(messages[2].has_shared_slice());
  EXPECT_TRUE(messages[2].arrow_ipc_result().empty());
  EXPECT_EQ(messages[2].result_slices(), 2);

  // Without a region (GQE_RESULT_SHARED_MEMORY off, a write plan, no room): no shared transport.
  transport_behavior = [&](service::result_transport const& results) {
    had_region = results.has_region();
    EXPECT_FALSE(static_cast<bool>(results.send_shared));
    results.send_ipc("only");
  };
  gqe::proto::ExecutePlanResponse response;
  ASSERT_TRUE(execute(make_request(make_union_chain(1), /*as_bytes=*/true), response).ok());
  EXPECT_FALSE(had_region);
  EXPECT_EQ(received_region_bytes, 0);
  EXPECT_EQ(received_slices, std::vector<std::string>{"only"});
  EXPECT_EQ(response.result_slices(), 1);
}

// The old transport: the same plan as the message field fails in gRPC's own parse, before the
// handler, with an empty message. A shallow plan in the message field still works.
TEST_F(TaskManagerServiceDeepPlanTest, DeepPlanAsMessageFieldFailsInGrpcParse)
{
  gqe::proto::ExecutePlanResponse response;
  auto const status = execute(make_request(make_union_chain(300), /*as_bytes=*/false), response);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  EXPECT_EQ(received_union_depth, -1);

  gqe::proto::ExecutePlanResponse shallow_response;
  ASSERT_TRUE(
    execute(make_request(make_union_chain(10), /*as_bytes=*/false), shallow_response).ok());
  EXPECT_TRUE(shallow_response.success()) << shallow_response.error_message();
  EXPECT_EQ(received_union_depth, 10);
}

// Beyond `plan_message_recursion_limit` the task manager answers with an error and stays healthy.
TEST_F(TaskManagerServiceDeepPlanTest, PlanBeyondTheBoundFailsLoudly)
{
  gqe::proto::ExecutePlanResponse response;
  ASSERT_TRUE(execute(make_request(make_union_chain(gqe::rpc::plan_message_recursion_limit),
                                   /*as_bytes=*/true),
                      response)
                .ok());
  EXPECT_FALSE(response.success());
  EXPECT_NE(response.error_message().find("nested deeper than 1000 messages"), std::string::npos)
    << response.error_message();
  EXPECT_EQ(received_union_depth, -1);
  EXPECT_EQ(svc.state(), task_manager_state::ready);

  gqe::proto::ExecutePlanResponse next_response;
  ASSERT_TRUE(execute(make_request(make_union_chain(5), /*as_bytes=*/true), next_response).ok());
  EXPECT_TRUE(next_response.success()) << next_response.error_message();
  EXPECT_EQ(received_union_depth, 5);
}
