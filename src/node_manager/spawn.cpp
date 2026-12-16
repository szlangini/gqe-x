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

#include <gqe/node_manager/spawn.hpp>

#include <gqe/rpc/task_migration.hpp>
#include <gqe/utility/logger.hpp>

#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <thread>

extern char** environ;

namespace gqe::node_manager {

// ============================================================================
// process_group
// ============================================================================

process_group::~process_group()
{
  if (!_pids.empty()) { terminate_all(); }
}

void process_group::reserve(std::size_t n) { _pids.reserve(n); }

void process_group::add(pid_t pid)
{
  if (pid <= 0) { throw std::invalid_argument(std::format("Invalid child PID: {}", pid)); }
  _pids.push_back(pid);
}

std::size_t process_group::size() const { return _pids.size(); }

pid_t process_group::pid(std::size_t rank) const { return _pids[rank]; }

std::optional<exit_status> process_group::try_wait_any()
{
  for (std::size_t i = 0; i < _pids.size(); ++i) {
    if (_pids[i] <= 0) { continue; }
    int status;
    pid_t result = waitpid(_pids[i], &status, WNOHANG);
    if (result > 0) {
      if (WIFEXITED(status)) {
        auto pid = _pids[i];
        _pids[i] = -1;
        return exit_status{
          .rank = i, .pid = pid, .kind = exit_kind::exited, .code = WEXITSTATUS(status)};
      } else if (WIFSIGNALED(status)) {
        auto pid = _pids[i];
        _pids[i] = -1;
        return exit_status{
          .rank = i, .pid = pid, .kind = exit_kind::signaled, .code = WTERMSIG(status)};
      }
      // Stopped or continued — not a terminal state, skip.
    }
  }
  return std::nullopt;
}

void process_group::signal_all(int sig)
{
  for (auto pid : _pids) {
    if (pid > 0) { kill(pid, sig); }
  }
}

void process_group::wait_all()
{
  for (auto pid : _pids) {
    if (pid > 0) {
      int status;
      waitpid(pid, &status, 0);
    }
  }
  _pids.clear();
}

namespace {

/// The result of one `waitpid`: the pid it returned (0: still running with WNOHANG, -1: failed),
/// the status (valid only for a positive pid) and the errno of a failure.
struct wait_result {
  pid_t returned;
  int status;
  int error;
};

/// `waitpid(pid, &status, options)`, retried while a signal interrupts it (EINTR).
wait_result wait_for(pid_t pid, int options) noexcept
{
  int status = 0;
  pid_t returned;
  do {
    returned = waitpid(pid, &status, options);
  } while (returned < 0 && errno == EINTR);
  return {.returned = returned, .status = status, .error = returned < 0 ? errno : 0};
}

/// The @ref termination of @p pid from a finished `wait_for`: decoded only after a successful
/// wait, otherwise the status is unknown with the wait's errno.
termination ended_from_wait(pid_t pid,
                            wait_result const& waited,
                            bool exited_before_terminate,
                            bool killed) noexcept
{
  termination ended{.pid                     = pid,
                    .status_known            = waited.returned == pid,
                    .wait_errno              = waited.error,
                    .kind                    = exit_kind::exited,
                    .code                    = 0,
                    .core_dumped             = false,
                    .exited_before_terminate = exited_before_terminate,
                    .killed                  = killed,
                    .kill_result             = 0,
                    .kill_errno              = 0};
  if (!ended.status_known) { return ended; }
  if (WIFSIGNALED(waited.status)) {
    ended.kind        = exit_kind::signaled;
    ended.code        = WTERMSIG(waited.status);
    ended.core_dumped = WCOREDUMP(waited.status);
  } else if (WIFEXITED(waited.status)) {
    ended.code = WEXITSTATUS(waited.status);
  }
  return ended;
}

/// Whether @p ended is the expected end of a terminated process: by the SIGTERM, or status 0.
bool ended_as_terminated(termination const& ended) noexcept
{
  if (!ended.status_known || ended.exited_before_terminate || ended.killed) { return false; }
  return ended.kind == exit_kind::signaled ? ended.code == SIGTERM : ended.code == 0;
}

}  // namespace

std::string describe(termination const& ended)
{
  std::string text;
  if (!ended.status_known) {
    text = std::format("ended with status unknown: waitpid failed with errno {} ({})",
                       ended.wait_errno,
                       strerror(ended.wait_errno));
  } else if (ended.kind == exit_kind::exited) {
    text = std::format("exited with status {}", ended.code);
  } else {
    text = std::format("was terminated by signal {} ({}){}",
                       ended.code,
                       strsignal(ended.code),
                       ended.core_dumped ? ", core dumped" : "");
  }
  if (ended.exited_before_terminate) {
    text += " before it was terminated";
  } else if (ended.killed) {
    // What waitpid observed and what the node manager did, side by side: a SIGKILL from elsewhere
    // (the kernel's OOM killer) looks the same to waitpid.
    text += std::format("; the node manager had sent SIGKILL (kill rc={}", ended.kill_result);
    if (ended.kill_result != 0) {
      text += std::format(", errno {} ({})", ended.kill_errno, strerror(ended.kill_errno));
    }
    text += ")";
  } else {
    text += " after SIGTERM";
  }
  return text;
}

std::vector<termination> process_group::terminate_all(std::chrono::seconds timeout)
{
  std::vector<termination> ended;
  ended.reserve(_pids.size());
  // A process that already ended (a crash) is reaped first, so that it keeps its own status. A
  // failed wait (for example ECHILD) is reported now and the process is not signalled.
  std::vector<bool> done(_pids.size(), false);
  for (std::size_t i = 0; i < _pids.size(); ++i) {
    if (_pids[i] <= 0) { continue; }
    auto const waited = wait_for(_pids[i], WNOHANG);
    if (waited.returned != 0) {
      ended.push_back(ended_from_wait(_pids[i], waited, /*exited_before_terminate=*/true, false));
      done[i] = true;
    }
  }
  for (std::size_t i = 0; i < _pids.size(); ++i) {
    if (_pids[i] > 0 && !done[i]) { kill(_pids[i], SIGTERM); }
  }

  auto deadline = std::chrono::steady_clock::now() + timeout;
  for (std::size_t i = 0; i < _pids.size(); ++i) {
    auto const pid = _pids[i];
    if (pid <= 0 || done[i]) { continue; }
    wait_result waited{.returned = 0, .status = 0, .error = 0};
    while (std::chrono::steady_clock::now() < deadline) {
      waited = wait_for(pid, WNOHANG);
      if (waited.returned != 0) { break; }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // An earlier process may have used up the deadline: one last look before the SIGKILL, so that
    // a process that has ended meanwhile is not reported as killed.
    if (waited.returned == 0) { waited = wait_for(pid, WNOHANG); }
    bool const killed = waited.returned == 0;
    int kill_result   = 0;
    int kill_errno    = 0;
    if (killed) {
      GQE_LOG_WARN("Child process pid {} did not exit in time, sending SIGKILL", pid);
      kill_result = kill(pid, SIGKILL);
      kill_errno  = kill_result != 0 ? errno : 0;
      waited      = wait_for(pid, 0);
    }
    auto process        = ended_from_wait(pid, waited, false, killed);
    process.kill_result = kill_result;
    process.kill_errno  = kill_errno;
    ended.push_back(process);
  }
  for (auto const& process : ended) {
    if (ended_as_terminated(process)) {
      GQE_LOG_INFO("Child process pid {} {}", process.pid, describe(process));
    } else {
      GQE_LOG_WARN("Child process pid {} {}", process.pid, describe(process));
    }
  }
  _pids.clear();
  return ended;
}

// ============================================================================
// spawn_task_managers
// ============================================================================

namespace {

/// Describe how a task manager that exited during startup terminated.
std::string describe_startup_exit(exit_status const& exited)
{
  if (exited.kind == exit_kind::exited) {
    return std::format("exited with status {}", exited.code);
  }
  return std::format("was killed by signal {} ({})", exited.code, strsignal(exited.code));
}

/// Fail the start attempt if any task manager has exited, including one that has answered already.
void throw_if_exited(process_group& processes)
{
  if (auto const exited = processes.try_wait_any()) {
    throw std::runtime_error(
      std::format("Task manager rank {} (pid {}) {} before the task managers were reachable",
                  exited->rank,
                  exited->pid,
                  describe_startup_exit(*exited)));
  }
}

}  // namespace

spawn_result spawn_task_managers(std::string_view binary,
                                 int base_port,
                                 int num_ranks,
                                 std::string const& log_address)
{
  spawn_result result;
  result.processes.reserve(num_ranks);
  result.channels.reserve(num_ranks);

  grpc::ChannelArguments args;
  apply_default_channel_args(args);

  // Fork each task manager process.
  for (int rank = 0; rank < num_ranks; ++rank) {
    int grpc_port = base_port + rank;
    auto port_str = std::to_string(grpc_port);
    auto rank_str = std::to_string(rank);

    std::string binary_str{binary};
    char* argv[] = {binary_str.data(),
                    const_cast<char*>("--grpc-port"),
                    port_str.data(),
                    const_cast<char*>("--rank"),
                    rank_str.data(),
                    const_cast<char*>("--log-address"),
                    const_cast<char*>(log_address.c_str()),
                    nullptr};

    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);

    pid_t pid;
    int err = posix_spawn(&pid, binary_str.c_str(), nullptr, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);

    if (err != 0) {
      throw std::runtime_error(
        std::format("posix_spawn failed for rank {}: {}", rank, strerror(err)));
    }

    GQE_LOG_INFO("Launched task manager rank {} (pid {}) on port {}", rank, pid, grpc_port);
    result.processes.add(pid);
    result.channels.push_back(
      grpc::CreateCustomChannel(std::format("{}:{}", grpc_localhost_addr, grpc_port),
                                grpc::InsecureChannelCredentials(),
                                args));
  }

  // Wait for each task manager's gRPC server to become reachable.
  for (int rank = 0; rank < num_ranks; ++rank) {
    auto stub    = proto::TaskManagerService::NewStub(result.channels[rank]);
    bool healthy = false;
    for (int attempt = 0; attempt < 300 && !healthy; ++attempt) {
      grpc::ClientContext ctx;
      ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(1));
      proto::HealthCheckRequest req;
      proto::HealthCheckResponse resp;
      auto status = stub->HealthCheck(&ctx, req, &resp);
      if (status.ok()) {
        healthy = true;
        GQE_LOG_INFO("Task manager rank {} is reachable", rank);
      } else {
        // A task manager that has exited never answers, so waiting would only delay the failure of
        // this attempt by the rest of the polls. This notices a death of any rank, including one
        // that has answered already.
        throw_if_exited(result.processes);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
    if (!healthy) {
      throw std::runtime_error(std::format("Task manager rank {} failed to become healthy", rank));
    }
  }

  // A rank can exit after it answered while a later rank answers on its first poll, so no failed
  // health check made the loop above look.
  throw_if_exited(result.processes);

  return result;
}

}  // namespace gqe::node_manager
