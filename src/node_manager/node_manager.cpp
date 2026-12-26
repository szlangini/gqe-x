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

#include <gqe/node_manager/node_manager.hpp>

#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/logical/write.hpp>
#include <gqe/node_manager/log_drain.hpp>
#include <gqe/node_manager/log_stream_service.hpp>
#include <gqe/node_manager/nvshmem_bootstrap.hpp>
#include <gqe/node_manager/result_slices.hpp>
#include <gqe/node_manager/service.hpp>
#include <gqe/node_manager/spawn.hpp>
#include <gqe/node_manager/stats_tables.hpp>
#include <gqe/optimizer/logical_optimization.hpp>
#include <gqe/optimizer/optimization_configuration.hpp>
#include <gqe/optimizer/physical_transformation.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/write.hpp>
#include <gqe/rpc/serialization/optimization_parameters.hpp>
#include <gqe/rpc/serialization/physical_plan.hpp>
#include <gqe/rpc/serialization/plan_message.hpp>
#include <gqe/rpc/serialization/statistics.hpp>
#include <gqe/rpc/serialization/storage.hpp>
#include <gqe/rpc/serialization/uuid.hpp>
#include <gqe/rpc/task_migration.hpp>
#include <gqe/storage/shared_segment.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/fault_injection.hpp>
#include <gqe/utility/logger.hpp>
#include <gqe/utility/serialization.hpp>
#include <gqe/utility/uuid.hpp>

#include <boost/interprocess/shared_memory_object.hpp>
#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <arrow/flight/types.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <format>
#include <functional>
#include <future>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace gqe::node_manager {

namespace {

/// F27: the name prefix of the temporary tables of recursive CTEs (see recursive_cte_tables).
constexpr std::string_view recursive_cte_table_prefix = "__gqe_recursive_";

/// Whether `name` is a temporary table of a recursive CTE, or the F27d empty table.
[[nodiscard]] bool is_recursive_cte_table(std::string_view name)
{
  return name.starts_with(recursive_cte_table_prefix);
}

/**
 * Collects the table names of the read and write relations of a physical plan, its subqueries
 * included. A plan is a DAG: an expanded FULL join reads each input twice (F9), so the walk
 * visits each relation once; a tree walk visits the inputs below n such joins 2^n times.
 */
struct table_name_collector {
  std::unordered_set<std::string> table_names;

  void collect(physical::relation* root)
  {
    std::unordered_set<physical::relation const*> visited;
    std::vector<physical::relation*> pending{root};
    while (!pending.empty()) {
      auto* relation = pending.back();
      pending.pop_back();
      if (!visited.insert(relation).second) { continue; }
      if (auto const* read = dynamic_cast<physical::read_relation const*>(relation)) {
        table_names.insert(read->table_name());
      } else if (auto const* write = dynamic_cast<physical::write_relation const*>(relation)) {
        table_names.insert(write->table_name());
      }
      for (auto* child : relation->children_unsafe()) {
        pending.push_back(child);
      }
      for (auto* subquery : relation->subqueries_unsafe()) {
        pending.push_back(subquery);
      }
    }
  }
};

/**
 * @brief Error from a plan execution in which some rank did not confirm that it finished.
 *
 * A rank confirms by returning a response, successful or not. A transport failure, such as an
 * expired deadline or a cancelled RPC, confirms nothing, and the rank may still be executing the
 * plan after the error is reported. The node manager therefore terminates the group before it
 * reports the error, see @ref node_manager::fail_group_unconfirmed.
 */
class unconfirmed_completion_error : public task_manager_group_failed_error {
 public:
  using task_manager_group_failed_error::task_manager_group_failed_error;
};

/**
 * @brief Return the revision of the table's published row groups, if its storage tracks one.
 *
 * Only shared-segment tables advance their revision on every publication. Other storage kinds
 * report a constant revision, so it cannot show whether a write published anything.
 */
std::optional<std::uint64_t> published_revision(gqe::catalog const& catalog,
                                                std::string const& table_name)
{
  if (!std::holds_alternative<gqe::storage_kind::shared_segment_memory>(
        catalog.storage_kind(table_name))) {
    return std::nullopt;
  }
  return catalog.table_storage(table_name)->storage_revision();
}

/// Flag a table whose failed write may have left published row groups, see catalog::mark_unusable.
void mark_unusable_after_failed_write(gqe::catalog& catalog, std::string const& table_name) noexcept
{
  try {
    if (catalog.is_unusable(table_name)) { return; }
    catalog.mark_unusable(table_name);
    GQE_LOG_ERROR(
      "A write to table '{}' failed after it may have published data. The table is unusable until "
      "it is dropped.",
      table_name);
  } catch (std::exception const& error) {
    GQE_LOG_ERROR("Cannot flag table '{}' as unusable: {}", table_name, error.what());
  } catch (...) {
    GQE_LOG_ERROR("Cannot flag table '{}' as unusable", table_name);
  }
}

/// Serialize a record batch to an Arrow IPC stream buffer.
std::string serialize_record_batch_to_ipc(arrow::RecordBatch const& batch)
{
  auto sink   = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer = arrow::ipc::MakeStreamWriter(sink, batch.schema()).ValueOrDie();
  auto status = writer->WriteRecordBatch(batch);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to write stats Arrow IPC: {}", status.ToString()));
  }
  status = writer->Close();
  if (!status.ok()) {
    throw std::runtime_error(
      std::format("Failed to close stats Arrow IPC writer: {}", status.ToString()));
  }
  auto buffer = sink->Finish().ValueOrDie();
  return std::string(reinterpret_cast<char const*>(buffer->data()), buffer->size());
}

/**
 * @brief Return a copy of `batch` with its columns renamed to `names`.
 *
 * Column types and data are preserved; only the schema field names change. `names` are the
 * query's real output column names (the Substrait RelRoot.names captured during parsing).
 *
 * The rename is guarded:
 * - If `names` is empty or its size doesn't match the column count, `batch` is returned
 *   unchanged, keeping the placeholder names the executor emits (column_0, column_1, ...).
 * - Count and names always match for the flat output schemas GQE supports; nested structs, which
 *   could make the flattened name count differ from the column count, are rejected upstream.
 *
 * @param batch The result batch whose columns to relabel.
 * @param names The output column names to apply, one per column.
 * @return A copy of `batch` with `names` applied, or `batch` unchanged if the guard trips.
 */
std::shared_ptr<arrow::RecordBatch> relabel_batch_columns(std::shared_ptr<arrow::RecordBatch> batch,
                                                          std::vector<std::string> const& names)
{
  if (!batch || names.size() != static_cast<std::size_t>(batch->num_columns())) { return batch; }

  arrow::FieldVector fields;
  fields.reserve(names.size());
  for (int i = 0; i < batch->num_columns(); ++i) {
    fields.push_back(batch->schema()->field(i)->WithName(names[i]));
  }
  return arrow::RecordBatch::Make(
    arrow::schema(std::move(fields)), batch->num_rows(), batch->columns());
}

}  // namespace

// ============================================================================
// Construction / destruction
// ============================================================================

node_manager::node_manager(configuration config, std::shared_ptr<log_drain> drain)
  : _config(std::move(config)), _log_drain(std::move(drain))
{
  if (!_log_drain) { throw std::invalid_argument("Node manager log drain cannot be null"); }
  if (_config.task_manager_base_port == 0) { _config.task_manager_base_port = _config.port + 1000; }

  _ctx                 = std::make_unique<context>(_config.opt_params, _config.shmem_policy);
  _result_regions.pool = std::make_shared<result_region_pool>(_ctx->shared_memory_segment());
  _catalog             = std::make_unique<gqe::catalog>(_ctx.get());

  // Always-present system tables that expose statistics to SQL clients; populated lazily on read.
  register_stats_tables(*_catalog);
}

node_manager::~node_manager() { shutdown(); }

// ============================================================================
// Serve / shutdown
// ============================================================================

exit_code::value node_manager::serve()
{
  auto code = exit_code::success;
  try {
    auto const status = serve_impl();
    if (!status.ok()) {
      GQE_LOG_ERROR(failure_log_format, status.ToString());
      code = exit_code::failure;
    }
  } catch (std::exception const& e) {
    GQE_LOG_ERROR(failure_log_format, e.what());
    code = exit_code::failure;
  }
  if (auto const cause = _teardown.cause()) {
    GQE_LOG_CRITICAL("Node manager stopped because {}: {}",
                     teardown_reason_description(_teardown.reason().value()),
                     *cause);
    return _teardown.exit_status();
  }
  return code;
}

arrow::Status node_manager::serve_impl()
{
  _log_stream_service = std::make_unique<log_stream_service>(_log_drain);
  grpc::ServerBuilder log_server_builder;
  apply_default_server_args(log_server_builder);
  int log_port = 0;
  log_server_builder.AddListeningPort(
    std::format("{}:0", grpc_localhost_addr), grpc::InsecureServerCredentials(), &log_port);
  log_server_builder.RegisterService(_log_stream_service.get());
  _log_server = log_server_builder.BuildAndStart();
  if (!_log_server || log_port == 0) {
    return arrow::Status::IOError("Failed to start node-manager log server");
  }
  _log_address = std::format("{}:{}", grpc_localhost_addr, log_port);
  GQE_LOG_INFO("Log server listening on {}", _log_address);

  {
    auto group = bring_up_group(std::stop_token{});
    // No group means node teardown began, for example because every start attempt failed.
    if (!group) { _teardown.throw_error(); }
    install_group(std::move(group));
  }

  // Create the Flight service with execution callbacks.
  _service = std::make_unique<service>(
    _catalog.get(),
    [this](void const* data, std::size_t size, std::optional<utility::uuid>* query_id) {
      return _teardown.guard([&] { return execute_substrait_query(data, size, query_id); });
    },
    [this](void const* data, std::size_t size) {
      return _teardown.guard([&] { return execute_substrait_statement(data, size); });
    },
    [this](void const* data, std::size_t size) {
      return _teardown.guard([&] { return execute_physical_plan_query(data, size); });
    },
    [this](std::string const& name, arrow::flight::SessionOptionValue const& value) {
      std::scoped_lock guard(_execute_mutex);
      auto status = rpc::apply_session_option(_config.opt_params, name, value);
      if (status.ok()) {
        // Keep the node-manager context in sync with the session-updated parameters. Without this,
        // options set via SET (such as the compression format) never reach the serialize path.
        _ctx->set_optimization_parameters(_config.opt_params);
      }
      return status;
    },
    [this]() -> arrow::Result<std::map<std::string, arrow::flight::SessionOptionValue>> {
      std::scoped_lock guard(_execute_mutex);
      return rpc::optimization_parameters_to_session_options(_config.opt_params);
    });

  // Start the monitor only once _service exists, because node teardown stops it from the monitor
  // thread.
  _monitor_thread =
    std::jthread([this](std::stop_token token) { monitor_task_managers(std::move(token)); });

  // Start Flight SQL server
  auto location = arrow::flight::Location::ForGrpcTcp(_config.listen_address, _config.port);
  if (!location.ok()) { return location.status(); }

  arrow::flight::FlightServerOptions options(*location);
  options.middleware.emplace_back("teardown_gate", std::make_shared<teardown_gate>(_teardown));

  GQE_LOG_INFO("Node manager starting on {}:{} with {} GPU(s)",
               _config.listen_address,
               _config.port,
               _config.num_gpus);

  {
    std::scoped_lock guard(_server_mutex);
    ARROW_RETURN_NOT_OK(_service->Init(options));
    _server_initialized = true;
  }
  // Teardown that began before Init() found no server to stop. Teardown that begins from here on
  // stops the server, so Serve() returns.
  if (_teardown.has_begun()) {
    shutdown();
    return arrow::Status::OK();
  }
  ARROW_RETURN_NOT_OK(_service->SetShutdownOnSignals({SIGINT, SIGTERM, SIGHUP}));
  ARROW_RETURN_NOT_OK(_service->Serve());

  // Serve() returned — either a signal was received or Shutdown() was called.
  shutdown();
  return arrow::Status::OK();
}

void node_manager::shutdown()
{
  // The log server starts before the task-manager monitor. Keep shutdown idempotence independent
  // of the monitor's stop state so an early launch or bootstrap failure still releases the server.
  if (_shutdown_started.exchange(true, std::memory_order_acq_rel)) { return; }

  if (_monitor_thread.joinable()) {
    _monitor_thread.request_stop();
    _monitor_thread.join();
  }

  constexpr auto task_manager_shutdown_timeout = std::chrono::seconds(5);

  GQE_LOG_CRITICAL("Node manager shutting down");

  if (_service) {
    auto status = stop_flight_server();
    if (!status.ok()) { GQE_LOG_WARN("Flight SQL server shutdown failed: {}", status.ToString()); }
  } else {
    cancel_in_flight_rpcs();
  }

  {
    std::shared_ptr<task_manager_group> group;
    {
      std::scoped_lock guard(_task_manager_mutex);
      group = std::move(_group);
    }
    if (group) {
      GQE_LOG_INFO("Terminating task managers");
      group->terminate(task_manager_shutdown_timeout);
      GQE_LOG_INFO("All task managers terminated");
    }
  }

  if (_log_server) {
    _log_server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds{1});
    _log_server->Wait();
    _log_server.reset();
  }
}

// ============================================================================
// In-flight RPC cancellation
// ============================================================================

void node_manager::cancel_in_flight_rpcs()
{
  std::scoped_lock guard(_in_flight_mutex);
  for (auto* ctx : _in_flight_rpcs) {
    ctx->TryCancel();
  }
}

void node_manager::register_in_flight_rpc(grpc::ClientContext& ctx, [[maybe_unused]] int rank)
{
#ifdef GQE_ENABLE_FAULT_INJECTION
  // Test-only: hold the handler here, so that a test can have the server stop before this RPC is
  // registered. The trigger file lists the rank and the pause in seconds.
  if (auto const trigger = utility::fault_injection::find_trigger(
        "GQE_TEST_PAUSE_BEFORE_RPC_REGISTRATION_FILE", rank)) {
    std::this_thread::sleep_for(trigger->delay);
  }
#endif
  std::scoped_lock guard(_in_flight_mutex);
  // Teardown can begin before the monitor thread reaches `stop_flight_server`, for example while it
  // brings up a group, so the server can still be serving when it has begun. `has_begun` is a
  // lock-free atomic read, and nothing that holds `_in_flight_mutex` begins teardown.
  if (_teardown.has_begun() || _is_server_stopping.load()) {
    ctx.TryCancel();
    return;
  }
  _in_flight_rpcs.push_back(&ctx);
}

arrow::Status node_manager::stop_flight_server()
{
  std::scoped_lock guard(_server_mutex);
  {
    std::scoped_lock in_flight_guard(_in_flight_mutex);
    _is_server_stopping.store(true);
  }
  // Operations that wait for a group notice that the server is stopping.
  _group_cv.notify_all();
  cancel_in_flight_rpcs();
  if (!_server_initialized) { return arrow::Status::OK(); }
  return _service->Shutdown();
}

// ============================================================================
// Task manager subprocess management
// ============================================================================

std::shared_ptr<task_manager_group> node_manager::start_group()
{
  auto group = std::make_shared<task_manager_group>(
    _next_generation++,
    spawn_task_managers(
      _config.task_manager_binary, _config.task_manager_base_port, _config.num_gpus, _log_address));
  GQE_LOG_INFO("Bootstrapping task manager group {}", group->generation());

  try {
    bootstrap_nvshmem(group->channels());
  } catch (...) {
    // The ranks that did not fail are stuck in the NVSHMEM collective, and do not react to SIGTERM
    // until it ends, so a graceful stop would only add the grace period to every failed attempt.
    // A group that never served an operation has nothing to save.
    group->terminate(std::chrono::seconds(0));
    throw;
  }
  group->mark_ready();
  return group;
}

std::shared_ptr<task_manager_group> node_manager::bring_up_group(std::stop_token const& token)
{
  constexpr int max_attempts = 3;
  auto backoff               = std::chrono::seconds(1);
  std::string last_error;

  for (int attempt = 1; attempt <= max_attempts; ++attempt) {
    // A task manager that poisoned the segment may have died right after. Starting task managers
    // on a segment that is no longer trusted would be pointless.
    if (_teardown.begin_if_poisoned("detected before starting task managers") ||
        token.stop_requested()) {
      return nullptr;
    }
    try {
      return start_group();
    } catch (std::exception const& e) {
      last_error = e.what();
    } catch (...) {
      last_error = "unknown error";
    }
    GQE_LOG_ERROR("Starting the task managers failed (attempt {} of {}): {}",
                  attempt,
                  max_attempts,
                  last_error);
    if (attempt < max_attempts) {
      _teardown.wait(token, backoff);
      backoff *= 2;
    }
  }

  _teardown.begin(teardown_reason::task_managers_unavailable,
                  std::format("the task managers failed to start after {} attempts, last error: {}",
                              max_attempts,
                              last_error));
  return nullptr;
}

void node_manager::install_group(std::shared_ptr<task_manager_group> group)
{
  std::shared_ptr<task_manager_group> previous;
  {
    std::scoped_lock guard(_task_manager_mutex);
    previous = std::exchange(_group, std::move(group));
  }
  _group_cv.notify_all();
  // `previous` is released here, outside the lock. Operations that still hold it keep it alive.
}

void node_manager::restart_after_rank_fatal(task_manager_group& group, std::string message)
{
  _teardown.throw_if_poisoned(message);
  // The monitor thread replaces the group. Replacing it here would hold the caller's
  // _execute_mutex for the whole restart.
  group.mark_failed();
  throw task_manager_group_failed_error(std::format(
    "A task manager reported a fatal error, and the task managers are being restarted: {}",
    message));
}

void node_manager::fail_group_unconfirmed(task_manager_group& group, std::string const& error)
{
  GQE_LOG_ERROR(
    "An operation did not finish on every task manager of group {}. Terminating the group, "
    "because a rank that did not confirm may still be running it: {}",
    group.generation(),
    error);
  // Done before the caller releases _execute_mutex. Otherwise the next operation could meet a rank
  // that is still running this one, or appends of this one could race a recovery of its table. The
  // monitor thread starts the replacement.
  //
  // The ranks get no grace period: a rank that is stalled or still running the operation would use
  // it to finish the operation, and publish what the node manager has just given up on. Killing a
  // rank is safe for the shared memory, because a kill cannot write to the segment, and a lock it
  // held is reported as unrecoverable, see shared_memory_unrecoverable_error.
  group.terminate(std::chrono::seconds(0));
  throw unconfirmed_completion_error(std::format(
    "The task managers failed during this operation and are being restarted (group {}): {}",
    group.generation(),
    error));
}

void node_manager::stop_for_teardown()
{
  // Teardown runs here rather than on the Flight SQL handler thread that began it, because
  // Shutdown() waits for every in-progress handler to return. serve() then calls shutdown(), which
  // terminates the task managers instead of restarting them.
  //
  // A handler can still be waiting for a task manager, for example for a rank blocked in a
  // collective with a rank that reported node_fatal, which the handler reads only later.
  // Shutdown() would wait for that RPC's deadline (query_timeout), and a deadline passed to
  // Shutdown() would not help, because Arrow still waits for running handlers. Cancelling the RPCs
  // makes the handler return. A handler that waits for a group notices that the server is stopping
  // or that teardown began.
  GQE_LOG_CRITICAL("Node manager: stopping the Flight SQL server for node teardown");
  auto status = stop_flight_server();
  if (status.ok()) { return; }

  // serve() would never return, so finish the teardown here instead.
  int const exit_status = _teardown.exit_status();
  GQE_LOG_CRITICAL(
    "Flight SQL server shutdown for node teardown failed: {}. Terminating task managers, removing "
    "the shared memory, and exiting with status {}",
    status.ToString(),
    exit_status);
  {
    std::shared_ptr<task_manager_group> group;
    {
      std::scoped_lock guard(_task_manager_mutex);
      group = _group;
    }
    if (group) { group->terminate(); }
  }
  boost::interprocess::shared_memory_object::remove(shared_memory_name);
  std::_Exit(exit_status);
}

void node_manager::supervise_task_managers(std::stop_token const& token)
{
  std::shared_ptr<task_manager_group> group;
  {
    std::scoped_lock guard(_task_manager_mutex);
    group = _group;
  }

  if (group && group->is_ready()) {
    auto const status = group->try_wait_any();
    if (!status) { return; }
    switch (status->kind) {
      case exit_kind::exited:
        GQE_LOG_ERROR("Task manager rank {} (pid {}) exited with status {}",
                      status->rank,
                      status->pid,
                      status->code);
        break;
      case exit_kind::signaled:
        GQE_LOG_ERROR("Task manager rank {} (pid {}) killed by signal {}",
                      status->rank,
                      status->pid,
                      status->code);
        break;
    }
    group->mark_failed();
    // The operation that was running on the group cannot complete.
    cancel_in_flight_rpcs();
  }

  // The group failed: a rank exited, a rank reported a rank-fatal error, or no group was ever
  // installed. Replace it. Dispatch waits for the replacement.
  if (group) {
    GQE_LOG_WARN("Restarting all task managers (group {} failed)", group->generation());
    group->terminate();
  }
  if (auto replacement = bring_up_group(token)) { install_group(std::move(replacement)); }
}

void node_manager::monitor_task_managers(std::stop_token token)
{
  // An exception escaping this thread calls `std::terminate`, so nothing is allowed to escape. A
  // failed start is retried inside bring_up_group, and a group that could not be started tears the
  // node down.
  while (!token.stop_requested()) {
    // Catches poisoning recorded in the segment between operations, by any process, and teardown
    // that began elsewhere, including because no group could be started.
    if (_teardown.begin_if_poisoned("detected by the monitor")) {
      stop_for_teardown();
      return;
    }
    try {
      supervise_task_managers(token);
    } catch (std::exception const& e) {
      GQE_LOG_ERROR("Failed to supervise the task managers, retrying: {}", e.what());
    } catch (...) {
      GQE_LOG_ERROR("Failed to supervise the task managers with an unknown error, retrying");
    }
    _teardown.wait(token, std::chrono::seconds(1));
  }
}

std::shared_ptr<task_manager_group> node_manager::acquire_ready_group()
{
  std::unique_lock lock(_task_manager_mutex);
  while (true) {
    // Teardown and server stop are not signalled to this wait, so poll for them.
    _teardown.throw_if_begun();
    if (_is_server_stopping.load()) {
      throw std::runtime_error("The node manager is shutting down");
    }
    if (_group && _group->is_ready()) { return _group; }
    _group_cv.wait_for(lock, std::chrono::milliseconds(500));
  }
}

// ============================================================================
// Multi-GPU query execution
// ============================================================================

node_manager::execution_result node_manager::execute_on_task_managers(
  std::shared_ptr<gqe::physical::relation> physical_plan,
  bool* is_dispatched,
  std::optional<utility::uuid>* query_id_out,
  storage::device_cache_scope const* cache_scope)
{
  if (is_dispatched != nullptr) { *is_dispatched = false; }
  auto identified_plan = physical::make_identified_plan(physical_plan);
  // Sent as bytes: the task manager parses them with `rpc::plan_message_recursion_limit`, while
  // gRPC would parse a message field with protobuf's default bound of 100 (KNOWN-GQE-LIMITS B-24).
  // `SerializeAsString` returns an empty string on failure, which the task manager would take for a
  // legacy request without field 5 and reject with a misleading node-ID error. Fail here instead,
  // before anything is dispatched.
  std::string serialized_plan;
  {
    auto const plan_message = rpc::serialize_physical_plan(identified_plan);
    if (!plan_message.SerializeToString(&serialized_plan)) {
      throw std::runtime_error(std::format(
        "Node manager: cannot serialize the physical plan ({} bytes; protobuf serializes at most "
        "2 GiB)",
        plan_message.ByteSizeLong()));
    }
  }
  auto serialized_opt_params = rpc::serialize_optimization_parameters(_config.opt_params);
  auto query_id              = utility::uuid::generate();
  // Reported to the Flight client (E1): the same id as in the task managers' query marks.
  if (query_id_out != nullptr) { *query_id_out = query_id; }

  // Build the table catalog: only the tables referenced by this plan.
  table_name_collector collector;
  collector.collect(physical_plan.get());
  auto const& referenced_tables = collector.table_names;
  for (auto const& name : referenced_tables) {
    if (_catalog->is_unusable(name)) {
      throw std::runtime_error(std::format(
        "Table '{}' is incomplete after a failed write. DROP it and load it again.", name));
    }
  }
  google::protobuf::RepeatedPtrField<proto::StorageDescriptor> table_catalog;
  for (auto const& name : referenced_tables) {
    auto descriptor = _catalog->storage_descriptor(name);
    // P-CACHE: reads of shared in-memory tables may share device columns within a request, except
    // statistics tables and the work tables of recursive CTEs, which are small or read once.
    if (auto* shared = std::get_if<storage::shared_memory_descriptor>(&descriptor);
        shared != nullptr) {
      shared->device_cacheable = !is_stats_table(name) && !is_recursive_cte_table(name);
    }
    *table_catalog.Add() = rpc::serialize_storage_descriptor(descriptor);
  }

  // F27 / CP5a: the tables dropped since the last execution leave every task manager's remote
  // table cache. Sent once: a rank that does not receive them (a failed RPC) keeps their
  // descriptors, which are never read again, until it is replaced.
  auto const evicted_tables = std::exchange(_evicted_remote_tables, {});

  // The group stays alive for the whole operation, also if it fails and is replaced meanwhile.
  auto const group     = acquire_ready_group();
  auto const& channels = group->channels();

  // CP7 result path v3: each rank's result region, if any. Declared before `rpcs`, so the guard
  // below runs after every future was joined: then only it and the ranks' results hold regions.
  // A rank that did not confirm the request may still write its region, so its region goes to
  // the group's quarantine, which releases it once the group's processes were stopped. A
  // confirmed rank's region is held by its batches (success) or released with this frame, and so
  // is the region of a rank the request never reached (review r1: not dispatched).
  struct result_region_fence {
    task_manager_group& group;
    std::vector<std::shared_ptr<result_region>> regions;
    std::vector<bool> dispatched;
    std::vector<bool> confirmed;
    result_region_fence(task_manager_group& group,
                        std::vector<std::shared_ptr<result_region>> regions)
      : group(group),
        regions(std::move(regions)),
        dispatched(this->regions.size(), false),
        confirmed(this->regions.size(), false)
    {
    }
    result_region_fence(result_region_fence const&)            = delete;
    result_region_fence& operator=(result_region_fence const&) = delete;
    ~result_region_fence()
    {
      for (std::size_t i = 0; i < regions.size(); ++i) {
        if (regions[i] == nullptr || confirmed[i] || !dispatched[i]) { continue; }
        try {
          // By reference: `regions[i]` keeps the region until the entry is stored.
          group.quarantine(regions[i]);
        } catch (...) {
          // Out of memory for the quarantine entry. The rank may still write the block, so it is
          // kept for good. Should even that allocation fail, the exception leaves this noexcept
          // destructor and terminates the node manager, which is still safe.
          static_cast<void>(new std::shared_ptr<result_region>(regions[i]));
        }
      }
    }
  } region_fence{*group, allocate_result_regions(*physical_plan, channels.size())};

  struct in_flight_rpc {
    grpc::ClientContext ctx;
    std::future<execute_plan_result> future;
  };
  std::vector<in_flight_rpc> rpcs(channels.size());

  // Unregisters the RPCs on every exit, including exceptions, before `rpcs` is destroyed, so that
  // cancel_in_flight_rpcs() never uses a destroyed context.
  struct in_flight_registration {
    node_manager& self;
    std::vector<in_flight_rpc>& rpcs;
    in_flight_registration(node_manager& self, std::vector<in_flight_rpc>& rpcs)
      : self(self), rpcs(rpcs)
    {
    }
    in_flight_registration(in_flight_registration const&)            = delete;
    in_flight_registration& operator=(in_flight_registration const&) = delete;
    ~in_flight_registration()
    {
      std::scoped_lock guard(self._in_flight_mutex);
      for (auto& rpc : rpcs) {
        std::erase(self._in_flight_rpcs, &rpc.ctx);
      }
    }
  } const registration{*this, rpcs};

  // Collect results from all ranks
  std::vector<std::shared_ptr<arrow::RecordBatch>> partial_results;
  gqe::table_statistics aggregated_write_stats;
  bool has_write_stats = false;

  // See the task manager error contract in the execute_on_task_managers() Doxygen. Each holds the
  // first error of its kind (see rank_outcome).
  std::string first_error;
  std::string rank_fatal_error;
  std::string node_fatal_error;
  std::size_t num_dispatched = 0;
  std::size_t num_confirmed  = 0;
  auto const cancel_after    = [&](std::size_t rank) {
    for (std::size_t j = rank + 1; j < rpcs.size(); ++j) {
      rpcs[j].ctx.TryCancel();
    }
  };

  try {
    for (std::size_t i = 0; i < channels.size(); ++i) {
      rpcs[i].ctx.set_deadline(std::chrono::system_clock::now() + _config.query_timeout);

      register_in_flight_rpc(rpcs[i].ctx, static_cast<int>(i));

      rpcs[i].future = std::async(std::launch::async, [&, i]() {
        proto::ExecutePlanRequest request;
        // Only field 5 is set, so the task managers must come from the same build (see
        // ExecutePlanRequest.physical_plan_bytes).
        request.set_physical_plan_bytes(serialized_plan);
        *request.mutable_query_id()                = rpc::serialize_uuid(query_id);
        *request.mutable_table_catalog()           = table_catalog;
        *request.mutable_optimization_parameters() = serialized_opt_params;
        for (auto const& name : evicted_tables) {
          request.add_evicted_tables(name);
        }
        if (cache_scope != nullptr) {
          *request.mutable_cache_scope() = rpc::serialize_uuid(cache_scope->id);
          request.set_cache_scope_final(cache_scope->is_final);
          request.set_cache_scope_repeating(cache_scope->is_repeating_plan);
        }
        auto const& region = region_fence.regions[i];
        if (region != nullptr) {
          request.mutable_result_region()->set_handle(region->handle());
          request.mutable_result_region()->set_bytes(region->bytes());
        }

        GQE_LOG_TRACE("Node manager: submitting query {} to rank {}", query_id, i);
        task_manager_client client(channels[i], static_cast<int>(i));
        auto result = client.execute_plan(rpcs[i].ctx, request, region);
        GQE_LOG_TRACE("Node manager: received response for query {} from rank {} (success={})",
                      query_id,
                      i,
                      result.outcome == rank_outcome::success);
        return result;
      });
      ++num_dispatched;
      // CP7: the request may reach the rank from here on (std::async threw before otherwise).
      region_fence.dispatched[i] = true;
      if (is_dispatched != nullptr) { *is_dispatched = true; }
    }

    for (std::size_t i = 0; i < rpcs.size(); ++i) {
      auto result = rpcs[i].future.get();
      if (result.is_confirmed()) { ++num_confirmed; }
      // CP7: the region only after the rank's final status (review r1).
      if (result.is_region_confirmed()) { region_fence.confirmed[i] = true; }
      switch (result.outcome) {
        case rank_outcome::success: break;
        case rank_outcome::node_fatal:
          if (node_fatal_error.empty()) {
            node_fatal_error = std::move(result.message);
            cancel_after(i);
          }
          continue;
        case rank_outcome::rank_fatal:
          if (rank_fatal_error.empty()) {
            rank_fatal_error = std::move(result.message);
            cancel_after(i);
          }
          continue;
        case rank_outcome::error:
        case rank_outcome::transport_failure:
          if (first_error.empty()) { first_error = std::move(result.message); }
          continue;
      }
      // Keep reading after a fatal error only to find a node-fatal error. Results are discarded.
      if (!rank_fatal_error.empty() || !node_fatal_error.empty()) { continue; }
      auto& response = result.response;
      if (response.has_write_statistics()) {
        has_write_stats = true;
        aggregated_write_stats.append_table_statistics(
          rpc::deserialize_table_statistics(response.write_statistics()));
      }
      // UC08 E2: every batch of every slice the rank streamed, in order; the client kept them only
      // because the rank's status is success (execute_plan_stream). Ranks in rank order, so the
      // rows are rank 0's, then rank 1's, and so on. A later failure of any rank fails the query.
      for (auto& batch : result.batches) {
        partial_results.push_back(std::move(batch));
      }
    }
  } catch (std::exception const& error) {
    // A rank whose response was not collected may still be executing the plan.
    if (num_confirmed < num_dispatched) { fail_group_unconfirmed(*group, error.what()); }
    throw;
  }

  if (!node_fatal_error.empty()) {
    _teardown.begin_and_throw(teardown_reason::shared_memory_unrecoverable,
                              std::move(node_fatal_error));
  }

  if (!rank_fatal_error.empty()) { restart_after_rank_fatal(*group, std::move(rank_fatal_error)); }

  // A rank may have poisoned the segment and then been cancelled. The flag in the segment still
  // records it.
  _teardown.throw_if_poisoned("node manager");

  if (!first_error.empty()) {
    if (num_confirmed < num_dispatched) { fail_group_unconfirmed(*group, first_error); }
    throw std::runtime_error(first_error);
  }

  auto write_stats = has_write_stats ? std::optional{aggregated_write_stats} : std::nullopt;

  // Every batch of the combined table: a STRING column over 2 GiB stays in several chunks
  // (Codex F15 r3; before, only the first batch was read). Rows are checked; none: empty result.
  return {merge_partial_results(std::move(partial_results)), write_stats};
}

std::vector<std::shared_ptr<result_region>> node_manager::allocate_result_regions(
  gqe::physical::relation const& root, std::size_t num_ranks)
{
  std::vector<std::shared_ptr<result_region>> regions(num_ranks);
  auto const& params = _config.opt_params;
  auto const& pool   = _result_regions.pool;
  // A write plan returns no rows; its executions (COPY, recursive-CTE steps, CP5a invariant
  // tables) also keep the segment's free-memory measurements free of result regions.
  if (!params.use_shared_memory_results || num_ranks == 0 || pool == nullptr ||
      root.type() == physical::relation::relation_type::write) {
    return regions;
  }
  auto const as_bytes = [](std::size_t value) {
    return static_cast<std::int64_t>(
      std::min<std::uint64_t>(value, std::numeric_limits<std::int64_t>::max()));
  };
  auto const total    = std::min(as_bytes(params.result_region_max_bytes), pool->free_memory() / 4);
  auto const per_rank = total / static_cast<std::int64_t>(num_ranks);
  for (std::size_t i = 0; i < num_ranks; ++i) {
#ifdef GQE_ENABLE_FAULT_INJECTION
    // Test hook: the listed rank gets no region, as if the segment had no room.
    if (utility::fault_injection::find_trigger("GQE_TEST_FAIL_RESULT_REGION_FILE",
                                               static_cast<int>(i))) {
      continue;
    }
#endif
    regions[i] = pool->allocate(per_rank, as_bytes(params.result_region_budget_bytes));
  }
  return regions;
}

void node_manager::end_cache_scope_on_task_managers(utility::uuid const& scope) noexcept
{
  try {
    std::shared_ptr<task_manager_group> group;
    {
      std::scoped_lock lock(_task_manager_mutex);
      if (_group && _group->is_ready()) { group = _group; }
    }
    if (!group) { return; }
    auto const& channels = group->channels();

    proto::EndCacheScopeRequest request;
    *request.mutable_cache_scope() = rpc::serialize_uuid(scope);
    struct in_flight_rpc {
      grpc::ClientContext ctx;
      std::future<rank_result<proto::EndCacheScopeResponse>> future;
    };
    std::vector<in_flight_rpc> rpcs(channels.size());
    // Unregisters the RPCs on every exit before `rpcs` is destroyed (see execute_on_task_managers).
    struct in_flight_registration {
      node_manager& self;
      std::vector<in_flight_rpc>& rpcs;
      in_flight_registration(node_manager& self, std::vector<in_flight_rpc>& rpcs)
        : self(self), rpcs(rpcs)
      {
      }
      in_flight_registration(in_flight_registration const&)            = delete;
      in_flight_registration& operator=(in_flight_registration const&) = delete;
      ~in_flight_registration()
      {
        std::scoped_lock guard(self._in_flight_mutex);
        for (auto& rpc : rpcs) {
          std::erase(self._in_flight_rpcs, &rpc.ctx);
        }
      }
    } const registration{*this, rpcs};

    for (std::size_t i = 0; i < channels.size(); ++i) {
      rpcs[i].ctx.set_deadline(std::chrono::system_clock::now() +
                               std::min<std::chrono::system_clock::duration>(
                                 _config.query_timeout, std::chrono::seconds{30}));
      register_in_flight_rpc(rpcs[i].ctx, static_cast<int>(i));
      rpcs[i].future = std::async(std::launch::async, [&, i]() {
        task_manager_client client(channels[i], static_cast<int>(i));
        return client.end_cache_scope(rpcs[i].ctx, request);
      });
    }
    for (auto& rpc : rpcs) {
      auto const result = rpc.future.get();
      if (result.outcome != rank_outcome::success) {
        GQE_LOG_WARN(
          "Node manager: the device column cache of request {} stays until the next request: {}",
          scope,
          result.message);
      }
    }
  } catch (std::exception const& error) {
    GQE_LOG_WARN(
      "Node manager: cannot end the device column cache scope {}: {}", scope, error.what());
  } catch (...) {
    GQE_LOG_WARN("Node manager: cannot end the device column cache scope {}", scope);
  }
}

void node_manager::refresh_stats_tables_if_stale(
  std::unordered_set<std::string> const& referenced_tables)
{
  bool touches_stats = false;
  for (auto const& name : referenced_tables) {
    if (is_stats_table(name)) {
      touches_stats = true;
      break;
    }
  }
  if (!touches_stats) { return; }

  // The catalog statistics version only advances on a statistics change (write) or a table being
  // registered/unregistered. If nothing changed since the last materialization, the shared tables
  // are already current.
  auto const current_version = _catalog->stats_version();
  if (_materialized_stats_version == current_version) { return; }

  GQE_LOG_TRACE("Refreshing statistics tables (version {} -> {})",
                _materialized_stats_version.value_or(0),
                current_version);

  // Project the current statistics into Arrow batches and build the refresh request once; it is
  // identical for every rank (rank 0 writes the shared copy, others update local references).
  proto::RefreshStatsRequest request;
  *request.mutable_query_id() = rpc::serialize_uuid(utility::uuid::generate());
  request.set_epoch(current_version);

  auto const table_stats_name  = std::string{table_stats_table_name};
  auto const column_stats_name = std::string{column_stats_table_name};

  auto* table_write = request.add_writes();
  table_write->set_table_name(table_stats_name);
  table_write->set_arrow_ipc(serialize_record_batch_to_ipc(*project_table_stats(*_catalog)));

  auto* column_write = request.add_writes();
  column_write->set_table_name(column_stats_name);
  column_write->set_arrow_ipc(serialize_record_batch_to_ipc(*project_column_stats(*_catalog)));

  *request.add_table_catalog() =
    rpc::serialize_storage_descriptor(_catalog->storage_descriptor(table_stats_name));
  *request.add_table_catalog() =
    rpc::serialize_storage_descriptor(_catalog->storage_descriptor(column_stats_name));

  auto const group     = acquire_ready_group();
  auto const& channels = group->channels();
  if (channels.empty()) {
    _materialized_stats_version = current_version;
    return;
  }

  // Only rank 0 publishes the shared statistics row groups; every other rank reattaches to the
  // shared contents on its next read of the table (that read's descriptor carries the bumped
  // storage_revision — see remote_table_cache::update). So the data-carrying refresh only needs to
  // reach rank 0. Channel index matches task-manager rank throughout the node manager (see
  // execute_on_task_managers), so channels[0] is rank 0; the task-manager side additionally guards
  // the write on nvshmem_rank_zero().
  struct in_flight_rpc {
    grpc::ClientContext ctx;
    std::future<rank_result<proto::RefreshStatsResponse>> future;
  };
  in_flight_rpc rpc;
  rpc.ctx.set_deadline(std::chrono::system_clock::now() + _config.query_timeout);
  register_in_flight_rpc(rpc.ctx, 0);
  rpc.future = std::async(std::launch::async, [&]() {
    task_manager_client client(channels[0], 0);
    return client.refresh_stats(rpc.ctx, request);
  });

  // Barrier on rank 0's write before the caller's dependent read.
  auto result = rpc.future.get();
  {
    std::scoped_lock guard(_in_flight_mutex);
    std::erase(_in_flight_rpcs, &rpc.ctx);
  }
  switch (result.outcome) {
    case rank_outcome::success: break;
    case rank_outcome::node_fatal:
      _teardown.begin_and_throw(teardown_reason::shared_memory_unrecoverable,
                                std::move(result.message));
    case rank_outcome::rank_fatal: restart_after_rank_fatal(*group, std::move(result.message));
    // Rank 0 may still be writing the statistics tables after a transport failure.
    case rank_outcome::transport_failure: fail_group_unconfirmed(*group, result.message);
    case rank_outcome::error: throw std::runtime_error(result.message);
  }

  _materialized_stats_version = current_version;
}

// ============================================================================
// Substrait execution — delegates to task managers
// ============================================================================

namespace {

/// F27: the most iterations of one recursive CTE; more fail the query, never truncate it (gqe-cli's
/// `recursive::MAX_ITERATIONS`).
constexpr std::size_t max_recursive_iterations = 10'000;

/**
 * @brief F27: the temporary tables of one query's recursive CTEs.
 *
 * They are in-memory tables (`shared_segment_memory`, the default of CREATE TABLE) that the
 * iterations write on the task managers. Every table is dropped when the query ends. After a write
 * whose completion is unconfirmed, a rank may still publish rows: the tables are then flagged
 * unusable instead (as a failed COPY's table), and stay until the node restarts.
 */
class recursive_cte_tables {
 public:
  /// `dropped` collects the name of every table dropped, for the task managers' remote table
  /// caches (`node_manager::_evicted_remote_tables`).
  recursive_cte_tables(gqe::catalog& catalog, std::vector<std::string>& dropped)
    : _catalog(catalog), _dropped(dropped)
  {
  }
  recursive_cte_tables(recursive_cte_tables const&)            = delete;
  recursive_cte_tables& operator=(recursive_cte_tables const&) = delete;

  ~recursive_cte_tables()
  {
    for (auto const& name : _names) {
      if (_keep) {
        mark_unusable_after_failed_write(_catalog, name);
      } else {
        drop(name);
      }
    }
  }

  /// Register a new empty table with `types`, named `c0, c1, ...`.
  [[nodiscard]] gqe::work_table_binding create(std::vector<cudf::data_type> const& types)
  {
    static std::atomic<std::uint64_t> counter{0};
    gqe::work_table_binding table;
    do {
      table.table_name = std::format("{}{}", recursive_cte_table_prefix, counter.fetch_add(1));
    } while (_catalog.has_table(table.table_name));
    std::vector<gqe::column_traits> columns;
    for (std::size_t i = 0; i < types.size(); ++i) {
      table.column_names.push_back(std::format("c{}", i));
      columns.emplace_back(table.column_names.back(), types[i]);
    }
    table.column_types = types;
    _catalog.register_table(table.table_name,
                            columns,
                            gqe::storage_kind::shared_segment_memory{},
                            gqe::partitioning_schema_kind::none{});
    _names.push_back(table.table_name);
    return table;
  }

  /// Drop a table of this query before the query ends.
  void release(std::string const& name)
  {
    if (_keep) { return; }
    drop(name);
    std::erase(_names, name);
  }

  /// Keep every table (flagged unusable) instead of dropping it, see the class.
  void keep_unusable() noexcept { _keep = true; }

 private:
  void drop(std::string const& name) noexcept
  {
    try {
      if (_catalog.has_table(name)) {
        _catalog.unregister_table(name);
        _dropped.push_back(name);
      }
    } catch (std::exception const& error) {
      GQE_LOG_ERROR("Cannot drop the recursive CTE table '{}': {}", name, error.what());
    } catch (...) {
      GQE_LOG_ERROR("Cannot drop the recursive CTE table '{}'", name);
    }
  }

  gqe::catalog& _catalog;
  std::vector<std::string>& _dropped;
  std::vector<std::string> _names;
  bool _keep = false;
};

/// F27: one write of a recursive CTE's iteration, linked to the query in an evidence mark.
struct recursive_cte_step {
  utility::uuid query_id;  ///< The id of the write's own execution on the task managers.
  uint32_t cte_id;         ///< The recursive CTE's id in the plan.
  std::size_t iteration;   ///< 0 for the static term.
  char const* kind;        ///< "term" (the iteration's rows) or "append" (to the CTE's result).
  int64_t rows;            ///< Rows written.
};

/// F27: a read of all columns of `table`.
std::unique_ptr<gqe::logical::relation> read_all(gqe::work_table_binding const& table)
{
  return std::make_unique<gqe::logical::read_relation>(
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    table.column_names,
    table.column_types,
    table.table_name,
    nullptr);
}

/// CP5a: the column payload a write stored, by its statistics (an in-memory column's data
/// buffers; for a STRING column its offsets and chars). Null masks, zone maps and the table's and
/// row groups' own structures are not included: this is a lower bound of the retained bytes.
std::uint64_t payload_bytes(gqe::table_statistics const& statistics)
{
  auto const bytes_of = [](int64_t size) {
    return static_cast<std::uint64_t>(std::max<int64_t>(size, 0));
  };
  std::uint64_t bytes = 0;
  for (auto const& column : statistics.column_stats) {
    std::visit(
      [&](auto const& stats) {
        using stats_type = std::decay_t<decltype(stats)>;
        if constexpr (std::is_same_v<stats_type, gqe::fixed_width_compression_statistics>) {
          bytes += bytes_of(stats.compressed_size);
        } else {
          bytes += bytes_of(stats.offsets_stats.compressed_size) +
                   bytes_of(stats.chars_stats.compressed_size);
        }
      },
      column.compression_stats);
  }
  return bytes;
}

/**
 * @brief CP5a: whether `root` aggregates in floating point (SUM, AVG or SUM_OF_SQUARES of a FLOAT
 * or DOUBLE value, or any STD or VARIANCE), whose result depends on the order of its rows. The
 * Substrait plan does not carry the argument types, so the parsed relation is checked.
 */
bool accumulates_in_floating_point(gqe::logical::relation const& root)
{
  std::unordered_set<gqe::logical::relation const*> seen;
  std::vector<gqe::logical::relation const*> pending{&root};
  while (!pending.empty()) {
    auto const* relation = pending.back();
    pending.pop_back();
    if (!seen.insert(relation).second) { continue; }
    if (auto const* aggregate = dynamic_cast<gqe::logical::aggregate_relation const*>(relation);
        aggregate != nullptr) {
      auto const inputs      = aggregate->children_unsafe();
      auto const input_types = inputs.empty() ? std::vector<cudf::data_type>{}
                                              : inputs.front()->data_types();
      for (auto const& [kind, expression] : aggregate->measures_unsafe()) {
        if (kind == cudf::aggregation::Kind::STD || kind == cudf::aggregation::Kind::VARIANCE) {
          return true;
        }
        if (kind != cudf::aggregation::Kind::SUM && kind != cudf::aggregation::Kind::MEAN &&
            kind != cudf::aggregation::Kind::SUM_OF_SQUARES) {
          continue;
        }
        auto const type = expression->data_type(input_types).id();
        if (type == cudf::type_id::FLOAT32 || type == cudf::type_id::FLOAT64) { return true; }
      }
    }
    for (auto* child : relation->children_unsafe()) {
      pending.push_back(child);
    }
    for (auto* subquery : relation->subqueries_unsafe()) {
      pending.push_back(subquery);
    }
  }
  return false;
}

/// CP5a: `a - b`, or 0 if `b` is larger.
constexpr std::uint64_t saturating_sub(std::uint64_t a, std::uint64_t b) noexcept
{
  return a > b ? a - b : 0;
}

/**
 * @brief CP5a: one subplan of a recursive term that reads no work table, computed once per
 * request (`execute_substrait_query`).
 */
struct invariant_subplan {
  std::string key;          ///< The digest of its canonical bytes.
  uint32_t cte_id = 0;      ///< The recursive CTE whose term met it first.
  std::size_t iteration = 0;  ///< That term's iteration.
  std::optional<gqe::work_table_binding> table;  ///< Its rows; empty after a fallback.
  std::optional<utility::uuid> child;  ///< The write's execution (also of a dropped table).
  int64_t rows        = 0;
  std::uint64_t bytes = 0;  ///< Retained shared-segment bytes (also of a dropped table).
  std::uint64_t reads = 0;  ///< Occurrences that read `table`.
  char const* fallback = nullptr;  ///< Why it is computed inline: disabled, budget, segment, bytes.
  /// It aggregates in floating point (`accumulates_in_floating_point`): not invariant after all,
  /// computed inline at each occurrence, and no mark.
  bool is_floating_point = false;
};

/**
 * @brief F27: the rows of `term` that are not in `accumulated`, each once (UNION between the
 * terms of a recursive CTE).
 *
 * Only operators that GQE already runs: `Filter(min(tag) = 1)` over `Aggregate(all columns;
 * min(tag))` over `Union ALL(accumulated with tag 0, term with tag 1)`. A grouping key matches
 * NULL with NULL, as UNION's duplicate test does.
 */
std::shared_ptr<gqe::logical::relation> new_distinct_rows(
  std::shared_ptr<gqe::logical::relation> term, gqe::work_table_binding const& accumulated)
{
  auto const width  = static_cast<cudf::size_type>(accumulated.column_types.size());
  auto const tagged = [width](std::shared_ptr<gqe::logical::relation> input, int32_t tag) {
    std::vector<std::unique_ptr<gqe::expression>> outputs;
    for (cudf::size_type i = 0; i < width; ++i) {
      outputs.push_back(std::make_unique<gqe::column_reference_expression>(i));
    }
    outputs.push_back(std::make_unique<gqe::literal_expression<int32_t>>(tag));
    return std::make_shared<gqe::logical::project_relation>(
      std::move(input), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(outputs));
  };
  auto both =
    std::make_shared<gqe::logical::set_relation>(tagged(read_all(accumulated), 0),
                                                 tagged(std::move(term), 1),
                                                 gqe::logical::set_relation::set_union_all);
  std::vector<std::unique_ptr<gqe::expression>> keys;
  for (cudf::size_type i = 0; i < width; ++i) {
    keys.push_back(std::make_unique<gqe::column_reference_expression>(i));
  }
  std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> measures;
  measures.emplace_back(cudf::aggregation::Kind::MIN,
                        std::make_unique<gqe::column_reference_expression>(width));
  auto grouped = std::make_shared<gqe::logical::aggregate_relation>(
    std::move(both),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(keys),
    std::move(measures));
  std::vector<cudf::size_type> columns(width);
  std::iota(columns.begin(), columns.end(), 0);
  auto only_new = std::make_unique<gqe::equal_expression>(
    std::make_shared<gqe::column_reference_expression>(width),
    std::make_shared<gqe::literal_expression<int32_t>>(1));
  return std::make_shared<gqe::logical::filter_relation>(
    std::move(grouped),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(only_new),
    std::move(columns));
}

}  // namespace

std::vector<std::shared_ptr<arrow::RecordBatch>> node_manager::execute_substrait_query(
  void const* data, std::size_t size, std::optional<utility::uuid>* query_id)
{
  std::scoped_lock guard(_execute_mutex);
  _teardown.throw_if_begun();

  gqe::substrait_parser parser(_catalog.get(), &_config.opt_params);
  // P-CACHE: the final plan of a non-recursive query carries its device column cache scope to the
  // task managers, and ends it.
  storage::device_cache_scope cache_scope{.id = utility::uuid::generate(), .is_final = false};
  // P-CACHE (CP2): a recursive request bypasses the device column cache entirely. None of its
  // executions, neither the recursive steps (static term, iterations, appends) nor the final plan,
  // carries the scope, so the task managers neither fill nor hit, apply no plan hint, and emit no
  // cache mark for it. The decision is made once, before the request's first execution: a request
  // runs executions before its final plan only to compute recursive CTEs (`materialize`, called
  // while the plan is parsed), and `materialize` sets this before it dispatches anything. A request
  // whose final plan is dispatched with it still false has no recursive CTE.
  bool is_recursive = false;
  // A request that dispatched an execution of its scope and then fails before its final execution
  // succeeds, by an error of any execution, the recursion limit or planning, ends the scope on
  // every task manager. A successful final execution ends it there itself.
  struct cache_scope_guard {
    node_manager& self;
    utility::uuid const& scope;
    bool is_dispatched = false;  ///< An execution of the scope may have reached a task manager.
    bool is_ended      = false;  ///< The final execution succeeded.
    ~cache_scope_guard()
    {
      if (is_dispatched && !is_ended) { self.end_cache_scope_on_task_managers(scope); }
    }
  } scope_guard{.self = *this, .scope = cache_scope.id, .is_dispatched = false, .is_ended = false};
  // F27: recursive CTEs are computed while the plan is parsed, each once per id, into temporary
  // tables that live until this query ends; the plan reads their rows.
  recursive_cte_tables recursive_tables(*_catalog, _evicted_remote_tables);
  // The computed CTEs by id, one level per bound work table: a CTE computed in an iteration's
  // recursive term may read that iteration's work table, so it is only reused within the
  // iteration, and its tables are dropped after it.
  std::vector<std::unordered_map<uint32_t, gqe::work_table_binding>> recursive_results(1);
  std::vector<recursive_cte_step> recursive_steps;
  // F27 / CP5a: writes `input` into `table` on the task managers, as COPY does; returns the
  // write's own execution, the rows it stored, and their column payload (`payload_bytes`).
  struct written_table {
    std::optional<utility::uuid> id;
    int64_t rows                = 0;
    std::uint64_t payload_bytes = 0;
  };
  auto const write_table = [&](std::shared_ptr<gqe::logical::relation> input,
                               gqe::work_table_binding const& table) -> written_table {
    std::shared_ptr<gqe::logical::relation> plan = std::make_shared<gqe::logical::write_relation>(
      std::move(input), table.column_names, table.column_types, table.table_name);
    auto rule_config =
      gqe::optimizer::default_optimizer_rules(_config.opt_params.use_partition_pruning);
    gqe::optimizer::logical_optimizer optimizer(&rule_config, _catalog.get());
    auto optimized = optimizer.optimize(plan);
    gqe::physical_plan_builder plan_builder(_catalog.get(), &_config.opt_params);
    auto physical_plan = plan_builder.build(optimized.get());
    table_name_collector collector;
    collector.collect(physical_plan.get());
    refresh_stats_tables_if_stale(collector.table_names);
    written_table written;
    execution_result result;
    // P-CACHE: no cache scope, the request is recursive (see `is_recursive`).
    try {
      result = execute_on_task_managers(physical_plan, nullptr, &written.id, nullptr);
    } catch (unconfirmed_completion_error const&) {
      recursive_tables.keep_unusable();
      throw;
    }
    if (result.write_stats) {
      written.rows          = result.write_stats->num_rows;
      written.payload_bytes = payload_bytes(*result.write_stats);
      _catalog->append_table_statistics(table.table_name, *result.write_stats);
    }
    return written;
  };
  // CP5a: the subplans of recursive terms that read no work table, each computed once per request
  // into a temporary table (`recursive_tables`), by canonical bytes, in first-occurrence order.
  std::unordered_map<std::string, std::size_t> invariant_index;
  std::vector<invariant_subplan> invariant_subplans;
  std::uint64_t invariant_bytes_left = _config.opt_params.recursive_invariant_max_bytes;
  // The recursive CTEs whose terms are being parsed (innermost last): id and iteration.
  std::vector<std::pair<uint32_t, std::size_t>> parsing_terms;
  // F27: computes one recursive CTE into a temporary table (see recursive_cte_tables): the static
  // term, then the recursive term over the last iteration's rows until an iteration is empty.
  std::function<gqe::work_table_binding(gqe::recursive_query_command const&)> materialize =
    [&](gqe::recursive_query_command const& command) -> gqe::work_table_binding {
    is_recursive = true;
    auto& tables = recursive_tables;
    auto& steps  = recursive_steps;
    // The static term first: a recursive CTE that it reads is materialized while it is parsed.
    std::shared_ptr<gqe::logical::relation> static_term =
      parser.parse_relation(*command.static_term);
    auto const types = static_term->data_types();

    // Writes `input` into `table` on the task managers, as COPY does; returns the rows written.
    std::size_t iteration = 0;
    auto const write      = [&](std::shared_ptr<gqe::logical::relation> input,
                           gqe::work_table_binding const& table,
                           char const* kind) -> int64_t {
      auto const written = write_table(std::move(input), table);
      if (written.id) { steps.push_back({*written.id, command.id, iteration, kind, written.rows}); }
      GQE_LOG_INFO("Recursive CTE {} (id {}): iteration {} {} wrote {} rows as query {}",
                   command.name,
                   command.id,
                   iteration,
                   kind,
                   written.rows,
                   written.id ? written.id->to_string() : std::string("<none>"));
      return written.rows;
    };

    auto const result                             = tables.create(types);
    auto work                                     = tables.create(types);
    std::shared_ptr<gqe::logical::relation> first = std::move(static_term);
    if (command.is_distinct) { first = new_distinct_rows(std::move(first), result); }
    auto rows = write(std::move(first), work, "term");
    if (rows > 0) { write(read_all(work), result, "append"); }

    while (rows > 0) {
      if (++iteration > max_recursive_iterations) {
        throw std::runtime_error(std::format(
          "The recursive CTE {} did not end within {} iterations; GQE does not truncate it",
          command.name,
          max_recursive_iterations));
      }
      parser.bind_work_table(command.id, work);
      recursive_results.emplace_back();
      std::shared_ptr<gqe::logical::relation> term;
      // CP5a: the term's subplans that read no work table go to the invariant subplan handler.
      parsing_terms.emplace_back(command.id, iteration);
      bool const was_hoisting = parser.set_hoist_invariants(true);
      try {
        term = parser.parse_relation(*command.recursive_term);
      } catch (...) {
        parser.set_hoist_invariants(was_hoisting);
        parsing_terms.pop_back();
        parser.unbind_work_table(command.id);
        throw;
      }
      parser.set_hoist_invariants(was_hoisting);
      parsing_terms.pop_back();
      parser.unbind_work_table(command.id);
      if (term->data_types() != types) {
        throw std::invalid_argument(std::format(
          "The recursive term of the CTE {} has other column types than its static term",
          command.name));
      }
      if (command.is_distinct) { term = new_distinct_rows(std::move(term), result); }
      auto next = tables.create(types);
      rows      = write(std::move(term), next, "term");
      for (auto const& [id, inner] : recursive_results.back()) {
        tables.release(inner.table_name);
      }
      recursive_results.pop_back();
      if (rows > 0) { write(read_all(next), result, "append"); }
      tables.release(work.table_name);
      work = std::move(next);
    }
    tables.release(work.table_name);
    return result;
  };
  // F27d: the one-row relation below the literal rows of a VirtualTable (VALUES, a FROM-less
  // SELECT): an aggregate without grouping keys over an empty temporary table, which GQE computes
  // on the task managers as one row (COUNT(*) = 0), as for any empty input. No row is made on the
  // host; the table is registered empty and never written.
  std::optional<gqe::work_table_binding> empty_table;
  parser.set_one_row_handler([&]() -> std::unique_ptr<gqe::logical::relation> {
    if (!empty_table) {
      empty_table = recursive_tables.create({cudf::data_type(cudf::type_id::INT64)});
    }
    std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> measures;
    measures.emplace_back(cudf::aggregation::Kind::COUNT_ALL,
                          std::make_unique<gqe::literal_expression<int64_t>>(1));
    return std::make_unique<gqe::logical::aggregate_relation>(
      read_all(*empty_table),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::unique_ptr<gqe::expression>>{},
      std::move(measures));
  });
  // CP5a: a subplan of a recursive term that reads no work table (see
  // gqe::recursive_invariance), computed once per request into a temporary table that every later
  // occurrence reads, in this and every later iteration and in every recursive CTE. The tables
  // live until the request ends. Their retained shared-segment bytes stay within
  // `recursive_invariant_max_bytes`, and each within half the segment's free memory: a subplan
  // beyond them is computed inline at each occurrence, as before (a fallback). A failed write
  // fails the request, as any write.
  parser.set_invariant_subplan_handler(
    [&](substrait::Rel const& relation,
        std::string const& bytes) -> std::unique_ptr<gqe::logical::relation> {
      // Parses the subplan itself, without hoisting it again.
      auto const parse_inline = [&]() -> std::unique_ptr<gqe::logical::relation> {
        bool const was_hoisting = parser.set_hoist_invariants(false);
        try {
          auto parsed = parser.parse_relation(relation);
          parser.set_hoist_invariants(was_hoisting);
          return parsed;
        } catch (...) {
          parser.set_hoist_invariants(was_hoisting);
          throw;
        }
      };
      if (auto const found = invariant_index.find(bytes); found != invariant_index.end()) {
        auto& known = invariant_subplans[found->second];
        if (!known.table) { return parse_inline(); }
        ++known.reads;
        return read_all(*known.table);
      }
      // Elements are addressed by index: parsing the subplan may add others.
      auto const index = invariant_subplans.size();
      {
        invariant_subplan subplan;
        subplan.key = gqe::recursive_invariance::digest(bytes);
        if (!parsing_terms.empty()) {
          subplan.cte_id    = parsing_terms.back().first;
          subplan.iteration = parsing_terms.back().second;
        }
        invariant_subplans.push_back(std::move(subplan));
        invariant_index.emplace(bytes, index);
      }
      // Computes the subplan inline at each occurrence: `parsed` is this occurrence's, if parsed.
      auto const fall_back = [&](char const* reason,
                                 std::unique_ptr<gqe::logical::relation> parsed = nullptr)
        -> std::unique_ptr<gqe::logical::relation> {
        auto& subplan    = invariant_subplans[index];
        subplan.fallback = reason;
        GQE_LOG_INFO(
          "Recursive CTE id {}: iteration {} computes the subplan {} inline at each occurrence "
          "({})",
          subplan.cte_id,
          subplan.iteration,
          subplan.key,
          reason);
        return parsed ? std::move(parsed) : parse_inline();
      };
      // A recursive CTE computed for the subplan is only read by its write: its own level.
      recursive_results.emplace_back();
      auto const release_level = [&] {
        for (auto const& [id, inner] : recursive_results.back()) {
          recursive_tables.release(inner.table_name);
        }
        recursive_results.pop_back();
      };
      // The subplan runs inline after all: its recursive CTEs belong to the enclosing level, as if
      // it had been parsed inline.
      auto const merge_level = [&] {
        auto level = std::move(recursive_results.back());
        recursive_results.pop_back();
        for (auto& [id, inner] : level) {
          if (!recursive_results.back().emplace(id, inner).second) {
            recursive_tables.release(inner.table_name);
          }
        }
      };
      auto body = parse_inline();
      if (accumulates_in_floating_point(*body)) {
        invariant_subplans[index].is_floating_point = true;
        merge_level();
        return body;
      }
      if (_config.opt_params.recursive_invariant_max_bytes == 0) {
        merge_level();
        return fall_back("disabled", std::move(body));
      }
      // Checked after parsing: the recursive CTEs computed meanwhile hold shared memory, and their
      // own invariant subplans may have used the bound.
      if (invariant_bytes_left == 0) {
        merge_level();
        return fall_back("budget", std::move(body));
      }
      // At most half the shared segment's free memory, which the work tables need as well.
      auto& segment = _ctx->shared_memory_segment();
      // CP7: a DoGet may release a result region at any time (outside `_execute_mutex`), which
      // would add to the free memory measured below. The hold defers those releases (and region
      // shrinks) until `free_after` was read, so the delta is the table's alone.
      std::optional<result_region_pool::release_hold> region_hold;
      if (_result_regions.pool != nullptr) { region_hold = _result_regions.pool->hold_releases(); }
      std::uint64_t const free_before = segment.get_free_memory();
      auto const limit                = std::min(invariant_bytes_left, free_before / 2);
      if (limit == 0) {
        merge_level();
        return fall_back("segment", std::move(body));
      }
      auto const table   = recursive_tables.create(body->data_types());
      auto const written = write_table(std::move(body), table);
      // The retained bytes: what the table took of the shared segment (its row groups, column
      // buffers, null masks, zone maps and structures, with the allocator's overhead), measured
      // before the level's tables are dropped. The node manager runs one operation at a time
      // (`_execute_mutex`), the task managers free an execution's other shared allocations
      // before they reply, and the result regions' releases are held (above), so nothing else
      // allocates or frees meanwhile; the column payload is a lower bound in any case.
      std::uint64_t const free_after = segment.get_free_memory();
      region_hold.reset();
      release_level();
      std::uint64_t const retained =
        std::max(saturating_sub(free_before, free_after), written.payload_bytes);
      {
        auto& subplan = invariant_subplans[index];
        subplan.child = written.id;
        subplan.rows  = written.rows;
        subplan.bytes = retained;
      }
      if (retained > limit) {
        recursive_tables.release(table.table_name);
        return fall_back(retained > invariant_bytes_left ? "bytes" : "segment");
      }
      invariant_bytes_left = saturating_sub(invariant_bytes_left, retained);
      auto& subplan        = invariant_subplans[index];
      subplan.table        = table;
      subplan.reads        = 1;
      GQE_LOG_INFO(
        "Recursive CTE id {}: iteration {} computed the subplan {} once: {} rows, {} retained "
        "bytes ({} payload) as query {}",
        subplan.cte_id,
        subplan.iteration,
        subplan.key,
        subplan.rows,
        subplan.bytes,
        written.payload_bytes,
        subplan.child ? subplan.child->to_string() : std::string("<none>"));
      return read_all(table);
    });
  parser.set_recursive_query_handler(
    [&](gqe::recursive_query_command const& command) -> std::unique_ptr<gqe::logical::relation> {
      for (auto const& level : recursive_results) {
        if (auto const found = level.find(command.id); found != level.end()) {
          return read_all(found->second);
        }
      }
      auto result = materialize(command);
      auto& level = recursive_results.back();
      return read_all(level.emplace(command.id, std::move(result)).first->second);
    });
  auto queries = parser.from_binary(data, size);

  if (queries.empty()) { return {}; }

  GQE_EXPECTS(queries.size() == 1,
              std::format("Expected exactly one parsed query relation, got {}", queries.size()));
  auto const& query = queries.front();

  if (query.relation->type() == gqe::logical::relation::relation_type::write) {
    throw std::logic_error("execute_substrait_query called with a write plan");
  }

  auto rule_config =
    gqe::optimizer::default_optimizer_rules(_config.opt_params.use_partition_pruning);
  gqe::optimizer::logical_optimizer optimizer(&rule_config, _catalog.get());

  GQE_LOG_TRACE("Catalog statistics before optimization:\n{}", _catalog->to_string());

  auto optimized = optimizer.optimize(query.relation);
  // The plan strings are built only when traced: a plan is a DAG, which to_string() prints as a
  // tree (an input below n expanded FULL joins 2^n times, F9).
  bool const trace_plans = gqe::utility::logger()->should_log(spdlog::level::trace);
  if (trace_plans) { GQE_LOG_TRACE("Optimized logical plan:\n{}", optimized->to_string()); }

  gqe::physical_plan_builder plan_builder(_catalog.get(), &_config.opt_params);
  auto physical_plan = plan_builder.build(optimized.get());
  if (trace_plans) { GQE_LOG_TRACE("Physical plan:\n{}", physical_plan->to_string()); }

  // If this query reads a statistics table, lazily re-materialize it from the catalog before the
  // read is dispatched (no-op if already current).
  table_name_collector collector;
  collector.collect(physical_plan.get());
  refresh_stats_tables_if_stale(collector.table_names);

  std::optional<utility::uuid> own_id;
  auto* const id_out   = query_id != nullptr ? query_id : &own_id;
  cache_scope.is_final = true;
  // P-CACHE: a recursive request's final plan carries no scope either (see `is_recursive`).
  auto* const final_scope   = is_recursive ? nullptr : &cache_scope;
  scope_guard.is_dispatched = final_scope != nullptr;
  auto batches = execute_on_task_managers(physical_plan, nullptr, id_out, final_scope).batches;
  scope_guard.is_ended = true;
  auto const final_id  = *id_out;
  if (is_recursive) {
    GQE_LOG_INFO("GQE_DEVICE_COLUMN_CACHE bypassed recursive query={}",
                 final_id ? final_id->to_string() : std::string("none"));
  }
  // F27: every iteration of a recursive CTE ran as its own plan; each is linked to the query.
  for (auto const& step : recursive_steps) {
    auto const parent = final_id ? final_id->to_string() : std::string("none");
    auto const child  = step.query_id.to_string();
    auto const id     = std::to_string(step.cte_id);
    auto const k      = std::to_string(step.iteration);
    auto const rows   = std::to_string(step.rows);
    utility::evidence_mark("recursive_step", parent, child, id, k, step.kind, rows);
    GQE_LOG_INFO("gqe_recursive_step:{}:{}:{}:{}:{}:{}", parent, child, id, k, step.kind, rows);
  }
  // CP5a: every subplan computed once per request, or computed inline after a fallback.
  for (auto const& subplan : invariant_subplans) {
    if (subplan.is_floating_point) { continue; }
    auto const parent = final_id ? final_id->to_string() : std::string("none");
    auto const id     = std::to_string(subplan.cte_id);
    auto const k      = std::to_string(subplan.iteration);
    auto const bytes  = std::to_string(subplan.bytes);
    if (subplan.table) {
      auto const child = subplan.child ? subplan.child->to_string() : std::string("none");
      auto const rows  = std::to_string(subplan.rows);
      auto const reads = std::to_string(subplan.reads);
      utility::evidence_mark(
        "recursive_invariant", parent, child, subplan.key, id, k, rows, bytes, reads);
      GQE_LOG_INFO("gqe_recursive_invariant:{}:{}:{}:{}:{}:{}:{}:{}",
                   parent,
                   child,
                   subplan.key,
                   id,
                   k,
                   rows,
                   bytes,
                   reads);
      continue;
    }
    // A written and dropped table names its execution and bytes; otherwise none and 0.
    std::string_view const reason = subplan.fallback != nullptr ? subplan.fallback : "none";
    bool const was_written = reason == "bytes" || (reason == "segment" && subplan.child);
    auto const child =
      was_written && subplan.child ? subplan.child->to_string() : std::string("none");
    auto const written_bytes = was_written ? bytes : std::string("0");
    utility::evidence_mark("recursive_invariant_fallback",
                           parent,
                           child,
                           subplan.key,
                           id,
                           k,
                           reason,
                           written_bytes);
    GQE_LOG_INFO("gqe_recursive_invariant_fallback:{}:{}:{}:{}:{}:{}:{}",
                 parent,
                 child,
                 subplan.key,
                 id,
                 k,
                 reason,
                 written_bytes);
  }
  for (auto& batch : batches) {
    batch = relabel_batch_columns(std::move(batch), query.output_column_names);
  }
  return batches;
}

std::optional<gqe::table_statistics> node_manager::execute_substrait_statement(void const* data,
                                                                               std::size_t size)
{
  std::scoped_lock guard(_execute_mutex);
  _teardown.throw_if_begun();

  gqe::substrait_parser parser(_catalog.get(), &_config.opt_params);
  auto queries = parser.from_binary(data, size);

  if (queries.empty()) { return {}; }

  GQE_EXPECTS(queries.size() == 1,
              std::format("Expected exactly one parsed query relation, got {}", queries.size()));
  auto const& query = queries.front();

  if (query.relation->type() != gqe::logical::relation::relation_type::write) {
    throw std::logic_error("execute_substrait_statement called with a non-write plan");
  }

  auto rule_config =
    gqe::optimizer::default_optimizer_rules(_config.opt_params.use_partition_pruning);
  gqe::optimizer::logical_optimizer optimizer(&rule_config, _catalog.get());
  auto optimized = optimizer.optimize(query.relation);

  gqe::physical_plan_builder plan_builder(_catalog.get(), &_config.opt_params);
  auto physical_plan = plan_builder.build(optimized.get());

  // The plan builder emits the write relation as the root of a write plan.
  auto const table_name =
    static_cast<gqe::physical::write_relation*>(physical_plan.get())->table_name();
  auto const revision_before_write = published_revision(*_catalog, table_name);

  // The catalog's shared-memory facade intentionally remains stale after a write. Publication
  // increments the storage revision, causing task managers to replace stale facades before the
  // next query.
  // TODO: Separate shared-storage ownership from process-local snapshots.

  execution_result result;
  bool is_dispatched = false;
  try {
    result = execute_on_task_managers(physical_plan, &is_dispatched);
    // Commit point. Appending the statistics has a strong exception guarantee, so the write either
    // commits here or leaves the catalog statistics unchanged.
    if (result.write_stats.has_value()) {
      _catalog->append_table_statistics(table_name, result.write_stats.value());
    }
  } catch (unconfirmed_completion_error const&) {
    // A rank may still publish row groups, so an unchanged revision proves nothing.
    mark_unusable_after_failed_write(*_catalog, table_name);
    throw;
  } catch (...) {
    // A plan that reached no task manager published nothing, whatever the storage kind. Otherwise,
    // an unchanged revision proves that the write published nothing. Either way the table stays
    // usable.
    bool is_unpublished = !is_dispatched;
    if (!is_unpublished && revision_before_write.has_value()) {
      try {
        is_unpublished = published_revision(*_catalog, table_name) == revision_before_write;
      } catch (...) {
        GQE_LOG_ERROR("Cannot read the storage revision of table '{}'", table_name);
      }
    }
    if (!is_unpublished) { mark_unusable_after_failed_write(*_catalog, table_name); }
    throw;
  }

  // Serialization runs after the commit and is not part of the statement's outcome. A failure
  // may leave the previous snapshot loadable, which can hold fewer rows than the table, see
  // catalog::serialize_table.
  // File-backed tables already own their files on disk and have no snapshot representation.
  if (_config.opt_params.serialize_tables_to_disk &&
      !gqe::storage_kind::is_file_backed(_catalog->storage_kind(table_name))) {
    try {
      _catalog->serialize_table(table_name,
                                gqe::utility::serialized_data_root(_config.opt_params, table_name));
      GQE_LOG_INFO("Serialized table '{}' to snapshot after write", table_name);
    } catch (std::exception const& error) {
      // An unrecoverable shared-memory error sets the poisoned flag, and the check below tears the
      // node down.
      gqe::record_if_shared_memory_unrecoverable(std::current_exception(),
                                                 "post-commit snapshot serialization");
      GQE_LOG_ERROR(
        "The write to table '{}' committed, but refreshing its snapshot failed: {}. A previous "
        "snapshot may remain loadable.",
        table_name,
        error.what());
    }
  }

  // Shared-memory poisoning takes precedence over the committed write, including poisoning during
  // serialization. The error says that the write had committed before the node began shutting down.
  _teardown.throw_if_poisoned(
    std::format("node manager, after the write to table '{}' committed", table_name));
  return result.write_stats;
}

std::vector<std::shared_ptr<arrow::RecordBatch>> node_manager::execute_physical_plan_query(
  void const* data, std::size_t size)
{
  std::lock_guard guard(_execute_mutex);
  _teardown.throw_if_begun();

  proto::PhysicalRelation pr;
  if (!rpc::parse_plan_message(pr, data, size)) {
    throw std::runtime_error(
      std::format("Failed to parse PhysicalRelation from binary data (malformed, or nested deeper "
                  "than {} messages)",
                  rpc::plan_message_recursion_limit));
  }

  auto physical_plan = gqe::rpc::deserialize_physical_plan(pr).root();
  if (physical_plan->type() == gqe::physical::relation::relation_type::write) {
    throw std::logic_error("execute_physical_plan_query called with a write plan");
  }

  // Re-materialize statistics tables on demand if this plan reads one (no-op otherwise).
  table_name_collector collector;
  collector.collect(physical_plan.get());
  refresh_stats_tables_if_stale(collector.table_names);

  return execute_on_task_managers(physical_plan).batches;
}

}  // namespace gqe::node_manager
