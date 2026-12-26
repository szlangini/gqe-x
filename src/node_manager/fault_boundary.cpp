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

#include <gqe/node_manager/fault_boundary.hpp>

#include <gqe/rpc/result_stream.hpp>
#include <gqe/rpc/serialization/uuid.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cuda_runtime_api.h>

#include <arrow/flight/types.h>
#include <arrow/record_batch.h>

#include <format>
#include <tuple>

namespace gqe::node_manager {

// ============================================================================
// Task manager side
// ============================================================================

namespace detail {

std::optional<std::string> node_fatal_message(std::string_view operation_error, int rank)
{
  if (!is_shared_memory_poisoned()) { return std::nullopt; }
  auto message = std::format("Shared memory is unrecoverable: {}", shared_memory_poison_cause());
  if (!operation_error.empty()) {
    message += std::format(" (operation error: {})", operation_error);
  }
  GQE_LOG_CRITICAL("Task manager rank {}: reporting node-fatal error: {}", rank, message);
  return message;
}

std::optional<std::string> record_operation_error(std::string_view operation_name,
                                                  std::string_view error,
                                                  int rank)
{
  record_if_shared_memory_unrecoverable(std::current_exception(), operation_name);
  GQE_LOG_ERROR("Task manager rank {}: {} failed: {}", rank, operation_name, error);
  auto const sticky = utility::cuda_context_is_unrecoverable();
  if (!sticky) { return std::nullopt; }
  auto message =
    std::format("{}: {} {}", error, cudaGetErrorName(*sticky), cudaGetErrorString(*sticky));
  GQE_LOG_CRITICAL(
    "Task manager rank {}: CUDA context is unrecoverable (sticky error): {}", rank, message);
  return message;
}

}  // namespace detail

// ============================================================================
// Node manager side: calls to task managers
// ============================================================================

namespace {

/**
 * @brief Classify a task manager's answer to an operation.
 *
 * @param status Status of the call.
 * @param response The response, meaningful only if @p status is OK.
 * @param prefix Start of the failure message, naming the rank and the operation.
 */
template <typename Response>
rank_result<Response> classify(grpc::Status const& status,
                               Response response,
                               std::string_view prefix)
{
  if (!status.ok()) {
    return {rank_outcome::transport_failure,
            std::format("{}: {}", prefix, status.error_message()),
            std::move(response)};
  }
  if (response.success()) { return {rank_outcome::success, {}, std::move(response)}; }

  auto outcome = rank_outcome::error;
  if (response.node_fatal()) {
    outcome = rank_outcome::node_fatal;
  } else if (response.rank_fatal()) {
    outcome = rank_outcome::rank_fatal;
  }
  return {outcome, std::format("{}: {}", prefix, response.error_message()), std::move(response)};
}

}  // namespace

task_manager_client::task_manager_client(std::shared_ptr<grpc::Channel> channel, int rank)
  : _stub(proto::TaskManagerService::NewStub(std::move(channel))), _rank(rank)
{
}

execute_plan_stream::execute_plan_stream(int rank,
                                         std::shared_ptr<result_region> region,
                                         std::string query)
  : _rank(rank), _region(std::move(region)), _query(std::move(query))
{
}

void execute_plan_stream::add_shared_slice(proto::SharedResultSlice const& slice)
{
  if (_region == nullptr) {
    throw std::runtime_error("a shared slice, but the request carried no result region");
  }
  auto const offset = slice.offset();
  auto const bytes  = slice.bytes();
  if (offset < _shared_end || bytes <= 0 || bytes > _region->bytes() ||
      offset > _region->bytes() - bytes) {
    throw std::runtime_error(std::format(
      "a shared slice at [{}, {} + {}) outside the result region's unused bytes [{}, {})",
      offset,
      offset,
      bytes,
      _shared_end,
      _region->bytes()));
  }
  // The descriptor is the task manager's statement that the slice's copies completed: only now
  // may its bytes be read (result_region::view refuses anything beyond).
  _region->publish(offset + bytes);
  _shared_end = offset + bytes;
  _batches.push_back(rpc::read_shared_slice(
    slice, offset, _region->bytes(), [&](std::int64_t at, std::int64_t size) {
      return _region->view(at, size);
    }));
  ++_shared_slices;
  _shared_bytes += bytes;
}

void execute_plan_stream::add(proto::ExecutePlanResponse message)
{
  auto const fail = [&](std::string error) {
    if (_protocol_error.empty()) { _protocol_error = std::move(error); }
    _batches.clear();
  };
  if (_status.has_value()) {
    // Nothing may follow the status message, neither a slice nor a second status. E6 still
    // counts a slice that arrives there (review r2).
    if (message.has_shared_slice()) {
      ++_shared_messages;
    } else if (!message.arrow_ipc_result().empty()) {
      ++_ipc_messages;
    }
    fail("a message after the status message");
    return;
  }
  if (message.has_shared_slice()) {
    ++_slices;
    ++_shared_messages;
    if (!_protocol_error.empty()) { return; }  // Already rejected; only count and drain.
    if (!message.arrow_ipc_result().empty()) {
      fail(std::format("result slice {} carries both an IPC and a shared slice", _slices));
      return;
    }
    try {
      add_shared_slice(message.shared_slice());
    } catch (std::exception const& error) {
      fail(std::format("result slice {} is malformed: {}", _slices, error.what()));
    }
    return;
  }
  if (message.arrow_ipc_result().empty()) {
    // The status is kept even after a malformed slice: a failure status (node-fatal, rank-fatal)
    // is the more specific diagnosis and must reach the node manager.
    _status = std::move(message);
    return;
  }
  ++_slices;
  ++_ipc_messages;
  if (!_protocol_error.empty()) { return; }  // Already rejected; only count and drain.
  try {
    for (auto& batch : rpc::read_result_slice(std::move(*message.mutable_arrow_ipc_result()))) {
      _batches.push_back(std::move(batch));
    }
  } catch (std::exception const& error) {
    fail(std::format("result slice {} is malformed: {}", _slices, error.what()));
  }
}

execute_plan_result execute_plan_stream::finish(grpc::Status const& status) &&
{
  bool const has_final_status = status.ok() && _status.has_value();
  auto result                 = std::move(*this).classify_stream(status);
  result.has_final_status     = has_final_status;
  if (!_query.empty() && utility::evidence_enabled()) {
    // CP7 E6: whether the node manager kept (ok) or discarded the rank's slices, and the slice
    // messages of each transport as they arrived (review r1: also those rejected or drained).
    auto const rank = utility::evidence_number(static_cast<std::uint64_t>(_rank));
    auto const shared_slices =
      utility::evidence_number(static_cast<std::uint64_t>(_shared_messages));
    auto const ipc_slices   = utility::evidence_number(static_cast<std::uint64_t>(_ipc_messages));
    auto const shared_bytes = utility::evidence_number(static_cast<std::uint64_t>(_shared_bytes));
    utility::evidence_mark("result_handoff",
                           _query,
                           rank,
                           result.outcome == rank_outcome::success ? "ok" : "discarded",
                           shared_slices,
                           ipc_slices,
                           shared_bytes);
  }
  if (result.outcome == rank_outcome::success && _region != nullptr) {
    // Confirmed: the rank no longer writes the region, so its unused bytes go back.
    _region->shrink_to_published();
  }
  return result;
}

execute_plan_result execute_plan_stream::classify_stream(grpc::Status const& status) &&
{
  auto const prefix = std::format("Task manager rank {} failed", _rank);
  if (!status.ok()) {
    // The stream broke: whatever arrived is not the rank's whole result.
    return {classify(status, _status.value_or(proto::ExecutePlanResponse{}), prefix), {}};
  }
  if (_protocol_error.empty() && !_status.has_value()) {
    _protocol_error = std::format("the stream ended after {} slices without a status", _slices);
  }
  if (!_protocol_error.empty()) {
    if (_status.has_value() && !_status->success()) {
      // A failure status is the more specific diagnosis (and may be fatal).
      return {classify(status, std::move(*_status), prefix), {}};
    }
    return {{rank_outcome::error,
             std::format("{}: malformed ExecutePlan stream: {}", prefix, _protocol_error),
             _status.value_or(proto::ExecutePlanResponse{})},
            {}};
  }
  auto result = classify(status, std::move(*_status), prefix);
  if (result.outcome != rank_outcome::success) { return {std::move(result), {}}; }
  if (result.response.result_slices() != _slices) {
    // A lost or duplicated slice: the rows are not the rank's result.
    auto message = std::format("{}: malformed ExecutePlan stream: the status reports {} result "
                               "slices, {} arrived",
                               prefix,
                               result.response.result_slices(),
                               _slices);
    return {{rank_outcome::error, std::move(message), std::move(result.response)}, {}};
  }
  return {std::move(result), std::move(_batches)};
}

execute_plan_result task_manager_client::execute_plan(grpc::ClientContext& context,
                                                      proto::ExecutePlanRequest const& request,
                                                      std::shared_ptr<result_region> region)
{
  std::string query;
  if (utility::evidence_enabled() && request.has_query_id()) {
    try {
      query = rpc::deserialize_uuid(request.query_id()).to_string();
    } catch (...) {
      query.clear();  // Without the id, the evidence mark is not emitted.
    }
  }
  execute_plan_stream stream(_rank, std::move(region), std::move(query));
  auto reader = _stub->ExecutePlan(&context, request);
  proto::ExecutePlanResponse message;
  while (reader->Read(&message)) {
    stream.add(std::move(message));
    message.Clear();
  }
  return std::move(stream).finish(reader->Finish());
}

rank_result<proto::RefreshStatsResponse> task_manager_client::refresh_stats(
  grpc::ClientContext& context, proto::RefreshStatsRequest const& request)
{
  proto::RefreshStatsResponse response;
  auto const status = _stub->RefreshStatsTables(&context, request, &response);
  return classify(
    status, std::move(response), std::format("Task manager rank {} stats refresh failed", _rank));
}

rank_result<proto::EndCacheScopeResponse> task_manager_client::end_cache_scope(
  grpc::ClientContext& context, proto::EndCacheScopeRequest const& request)
{
  proto::EndCacheScopeResponse response;
  auto const status = _stub->EndCacheScope(&context, request, &response);
  return classify(
    status, std::move(response), std::format("Task manager rank {} cache scope end failed", _rank));
}

// ============================================================================
// Node manager side: node teardown
// ============================================================================

std::string_view teardown_reason_description(teardown_reason reason) noexcept
{
  switch (reason) {
    case teardown_reason::shared_memory_unrecoverable: return "the shared memory is unrecoverable";
    case teardown_reason::task_managers_unavailable:
      return "the task managers could not be restarted";
  }
  return "of an unknown reason";
}

std::string teardown_state::make_message(teardown_reason reason, std::string const& cause)
{
  return std::format(
    "The node manager is shutting down because {}. Restart it and reload every table. Cause: {}",
    teardown_reason_description(reason),
    cause);
}

void teardown_state::begin(teardown_reason reason, std::string cause)
{
  {
    std::scoped_lock guard(_mutex);
    if (!_has_begun.load(std::memory_order_relaxed)) {
      _reason = reason;
      _cause  = std::move(cause);
      _has_begun.store(true, std::memory_order_release);
      GQE_LOG_CRITICAL("Node manager: beginning node teardown: {}", _cause);
    }
  }
  _cv.notify_all();
}

void teardown_state::begin_and_throw(teardown_reason reason, std::string cause)
{
  begin(reason, std::move(cause));
  throw_error();
}

bool teardown_state::begin_if_poisoned(std::string_view observer)
{
  if (!has_begun() && is_shared_memory_poisoned()) {
    begin(teardown_reason::shared_memory_unrecoverable,
          std::format("{}: {}", observer, shared_memory_poison_cause()));
  }
  return has_begun();
}

bool teardown_state::has_begun() const noexcept
{
  return _has_begun.load(std::memory_order_acquire);
}

std::optional<std::string> teardown_state::cause() const
{
  if (!has_begun()) { return std::nullopt; }
  std::scoped_lock guard(_mutex);
  return _cause;
}

std::optional<teardown_reason> teardown_state::reason() const
{
  if (!has_begun()) { return std::nullopt; }
  std::scoped_lock guard(_mutex);
  return _reason;
}

exit_code::value teardown_state::exit_status() const
{
  auto const first_reason = reason();
  if (!first_reason) { return exit_code::failure; }
  switch (*first_reason) {
    case teardown_reason::shared_memory_unrecoverable:
      return exit_code::shared_memory_unrecoverable;
    case teardown_reason::task_managers_unavailable: return exit_code::task_managers_unavailable;
  }
  return exit_code::failure;
}

std::optional<std::runtime_error> teardown_state::error() const
{
  if (!has_begun()) { return std::nullopt; }
  std::scoped_lock guard(_mutex);
  return std::runtime_error(make_message(_reason, _cause));
}

void teardown_state::throw_error() const
{
  if (!has_begun()) { throw std::logic_error("Node teardown has not begun"); }
  teardown_reason reason{};
  std::string message;
  {
    std::scoped_lock guard(_mutex);
    reason  = _reason;
    message = make_message(_reason, _cause);
  }
  switch (reason) {
    case teardown_reason::shared_memory_unrecoverable:
      throw shared_memory_unrecoverable_error(message);
    case teardown_reason::task_managers_unavailable: throw task_managers_unavailable_error(message);
  }
  throw std::logic_error("Unknown teardown reason");
}

void teardown_state::throw_if_begun()
{
  if (!begin_if_poisoned("node manager")) { return; }
  throw_error();
}

void teardown_state::throw_if_poisoned(std::string_view observer)
{
  if (!is_shared_memory_poisoned()) { return; }
  begin_and_throw(teardown_reason::shared_memory_unrecoverable,
                  std::format("{}: {}", observer, shared_memory_poison_cause()));
}

void teardown_state::wait(std::stop_token const& token, std::chrono::milliseconds timeout)
{
  std::unique_lock lock(_mutex);
  _cv.wait_for(lock, token, timeout, [this] { return has_begun(); });
}

teardown_gate::teardown_gate(teardown_state& teardown) : _teardown(teardown) {}

arrow::Status teardown_gate::StartCall(arrow::flight::CallInfo const& info,
                                       arrow::flight::ServerCallContext const& context,
                                       std::shared_ptr<arrow::flight::ServerMiddleware>* middleware)
{
  if (!_teardown.begin_if_poisoned("node manager")) { return arrow::Status::OK(); }
  // Whatever the reason, the node is exiting and does not come back by itself, so the status is not
  // `Unavailable`, which would invite the client to retry against it.
  return arrow::Status::UnknownError(_teardown.error()->what());
}

}  // namespace gqe::node_manager
