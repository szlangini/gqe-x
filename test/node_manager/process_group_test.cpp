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

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

extern char** environ;

namespace gqe::node_manager {
namespace {

/// Sleep duration for child processes that are expected to be killed before they exit.
constexpr int sleeper_seconds = 3;

/// Grace period for a process to exit or receive a signal before we check its status.
constexpr auto reap_grace_period = std::chrono::milliseconds(50);

/// Spawn a child process that sleeps for @p seconds.
pid_t spawn_sleeper(int seconds)
{
  auto sec_str = std::to_string(seconds);
  char* argv[] = {const_cast<char*>("/bin/sleep"), sec_str.data(), nullptr};

  pid_t pid;
  int err = posix_spawn(&pid, "/bin/sleep", nullptr, nullptr, argv, environ);
  if (err != 0) { throw std::runtime_error("posix_spawn failed"); }
  return pid;
}

/// A TCP port that was free a moment ago, so that no task manager answers on it.
int unused_port()
{
  int const fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) { throw std::runtime_error("socket failed"); }
  sockaddr_in address{};
  address.sin_family      = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t length        = sizeof(address);
  if (bind(fd, reinterpret_cast<sockaddr*>(&address), length) != 0 ||
      getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
    close(fd);
    throw std::runtime_error("Could not find an unused port");
  }
  close(fd);
  return ntohs(address.sin_port);
}

TEST(ProcessGroupTest, EmptyGroupIsValid)
{
  process_group group;
  EXPECT_EQ(group.size(), 0);
  EXPECT_FALSE(group.try_wait_any().has_value());
}

TEST(ProcessGroupTest, AddAndSize)
{
  process_group group;
  group.add(spawn_sleeper(sleeper_seconds));
  EXPECT_EQ(group.size(), 1);

  group.add(spawn_sleeper(sleeper_seconds));
  EXPECT_EQ(group.size(), 2);
  // Destructor cleans up.
}

TEST(ProcessGroupTest, AddInvalidPidThrows)
{
  process_group group;
  EXPECT_THROW(group.add(0), std::invalid_argument);
  EXPECT_THROW(group.add(-1), std::invalid_argument);
}

TEST(ProcessGroupTest, PidReturnsCorrectValue)
{
  process_group group;
  auto pid = spawn_sleeper(sleeper_seconds);
  group.add(pid);
  EXPECT_EQ(group.pid(0), pid);
}

TEST(ProcessGroupTest, TryWaitAnyDetectsExitedProcess)
{
  process_group group;
  // Spawn a process that exits immediately.
  group.add(spawn_sleeper(0));
  // Give it a moment to exit.
  std::this_thread::sleep_for(reap_grace_period);

  auto status = group.try_wait_any();
  ASSERT_TRUE(status.has_value());
  EXPECT_EQ(status->rank, 0);
  EXPECT_EQ(status->kind, exit_kind::exited);
  EXPECT_EQ(status->code, 0);
}

TEST(ProcessGroupTest, TryWaitAnyReturnsNulloptForRunningProcesses)
{
  process_group group;
  group.add(spawn_sleeper(sleeper_seconds));

  auto status = group.try_wait_any();
  EXPECT_FALSE(status.has_value());
}

TEST(ProcessGroupTest, SignalAllSendsSignal)
{
  process_group group;
  group.add(spawn_sleeper(sleeper_seconds));
  group.add(spawn_sleeper(sleeper_seconds));

  group.signal_all(SIGTERM);

  // Give processes time to receive the signal.
  std::this_thread::sleep_for(reap_grace_period);

  // Both should have exited via signal.
  auto s1 = group.try_wait_any();
  ASSERT_TRUE(s1.has_value());
  EXPECT_EQ(s1->kind, exit_kind::signaled);
  EXPECT_EQ(s1->code, SIGTERM);

  auto s2 = group.try_wait_any();
  ASSERT_TRUE(s2.has_value());
  EXPECT_EQ(s2->kind, exit_kind::signaled);
  EXPECT_EQ(s2->code, SIGTERM);
}

TEST(ProcessGroupTest, TryWaitAnyReportsExited)
{
  process_group group;
  group.add(spawn_sleeper(0));
  std::this_thread::sleep_for(reap_grace_period);

  auto status = group.try_wait_any();
  ASSERT_TRUE(status.has_value());
  EXPECT_EQ(status->kind, exit_kind::exited);
  EXPECT_EQ(status->code, 0);
}

TEST(ProcessGroupTest, TryWaitAnyReportsSignaled)
{
  process_group group;
  auto pid = spawn_sleeper(sleeper_seconds);
  group.add(pid);

  kill(pid, SIGKILL);
  std::this_thread::sleep_for(reap_grace_period);

  auto status = group.try_wait_any();
  ASSERT_TRUE(status.has_value());
  EXPECT_EQ(status->kind, exit_kind::signaled);
  EXPECT_EQ(status->code, SIGKILL);
}

TEST(ProcessGroupTest, WaitAllBlocksUntilExit)
{
  process_group group;
  group.add(spawn_sleeper(sleeper_seconds));

  group.signal_all(SIGTERM);
  group.wait_all();

  EXPECT_EQ(group.size(), 0);
}

TEST(ProcessGroupTest, TerminateAllKillsRunningProcesses)
{
  process_group group;
  auto pid1 = spawn_sleeper(sleeper_seconds);
  auto pid2 = spawn_sleeper(sleeper_seconds);
  group.add(pid1);
  group.add(pid2);

  group.terminate_all(std::chrono::seconds(2));
  EXPECT_EQ(group.size(), 0);

  // Both processes should have been reaped — waitpid must fail with ECHILD.
  int status;
  EXPECT_EQ(waitpid(pid1, &status, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
  EXPECT_EQ(waitpid(pid2, &status, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

TEST(ProcessGroupTest, DestructorCleansUpProcesses)
{
  pid_t pid;
  {
    process_group group;
    pid = spawn_sleeper(sleeper_seconds);
    group.add(pid);
    // group goes out of scope here.
  }
  // The process should have been reaped. waitpid should fail with ECHILD.
  int status;
  EXPECT_EQ(waitpid(pid, &status, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

TEST(ProcessGroupTest, MoveTransfersOwnership)
{
  pid_t pid;
  {
    process_group group;
    pid = spawn_sleeper(sleeper_seconds);
    group.add(pid);

    process_group moved = std::move(group);
    EXPECT_EQ(moved.size(), 1);
    EXPECT_EQ(moved.pid(0), pid);
    // moved goes out of scope and cleans up.
  }
  int status;
  EXPECT_EQ(waitpid(pid, &status, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

/// Spawn `/bin/sh -c <script>`.
pid_t spawn_shell(char const* script)
{
  char* argv[] = {
    const_cast<char*>("/bin/sh"), const_cast<char*>("-c"), const_cast<char*>(script), nullptr};
  pid_t pid;
  int err = posix_spawn(&pid, "/bin/sh", nullptr, nullptr, argv, environ);
  if (err != 0) { throw std::runtime_error("posix_spawn failed"); }
  return pid;
}

// F15: a crash keeps its own signal in terminate_all's result (and log), also with the zero
// timeout of a failed group (the node manager's J200 log only said "did not exit in time").
TEST(ProcessGroupTest, TerminateAllReportsHowEachProcessEnded)
{
  process_group group;
  auto const crashed = spawn_shell("kill -SEGV $$");
  auto const failed  = spawn_shell("exit 3");
  auto const running = spawn_sleeper(sleeper_seconds);
  group.add(crashed);
  group.add(failed);
  group.add(running);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  auto const ended = group.terminate_all(std::chrono::seconds(2));
  ASSERT_EQ(ended.size(), 3u);
  EXPECT_EQ(group.size(), 0);
  // Those that had ended come first, in rank order.
  EXPECT_EQ(ended[0].pid, crashed);
  EXPECT_EQ(ended[0].kind, exit_kind::signaled);
  EXPECT_EQ(ended[0].code, SIGSEGV);
  EXPECT_TRUE(ended[0].exited_before_terminate);
  EXPECT_FALSE(ended[0].killed);
  EXPECT_NE(describe(ended[0]).find("was terminated by signal 11"), std::string::npos)
    << describe(ended[0]);
  EXPECT_NE(describe(ended[0]).find("before it was terminated"), std::string::npos);
  EXPECT_EQ(ended[1].pid, failed);
  EXPECT_EQ(ended[1].kind, exit_kind::exited);
  EXPECT_EQ(ended[1].code, 3);
  EXPECT_TRUE(ended[1].exited_before_terminate);
  EXPECT_EQ(describe(ended[1]), "exited with status 3 before it was terminated");
  EXPECT_EQ(ended[2].pid, running);
  EXPECT_EQ(ended[2].kind, exit_kind::signaled);
  EXPECT_EQ(ended[2].code, SIGTERM);
  EXPECT_FALSE(ended[2].exited_before_terminate);
  EXPECT_FALSE(ended[2].killed);
  EXPECT_NE(describe(ended[2]).find("after SIGTERM"), std::string::npos) << describe(ended[2]);
}

// F15: with the zero timeout of a failed group, a process that ignores SIGTERM is killed, and the
// result says so (its SIGKILL may be the node manager's own).
TEST(ProcessGroupTest, TerminateAllReportsTheKill)
{
  process_group group;
  auto const stubborn = spawn_shell("trap '' TERM; while :; do sleep 1; done");
  group.add(stubborn);
  std::this_thread::sleep_for(reap_grace_period);

  auto const ended = group.terminate_all(std::chrono::seconds(0));
  ASSERT_EQ(ended.size(), 1u);
  EXPECT_EQ(ended[0].pid, stubborn);
  EXPECT_EQ(ended[0].kind, exit_kind::signaled);
  EXPECT_EQ(ended[0].code, SIGKILL);
  EXPECT_TRUE(ended[0].killed);
  // Codex F15 r3: the report gives the observed signal and the node manager's kill call with its
  // result, without claiming that the call caused the end.
  EXPECT_EQ(describe(ended[0]),
            "was terminated by signal 9 (Killed); the node manager had sent SIGKILL (kill rc=0)");
}

// Codex F15 r2: the first process uses up the shared deadline; the second has exited by itself
// meanwhile. One last non-blocking wait before the SIGKILL finds it, so it is not reported as
// killed. The first one's report says that the SIGKILL ended it.
TEST(ProcessGroupTest, TerminateAllWaitsOnceMoreBeforeTheKill)
{
  process_group group;
  auto const stubborn = spawn_shell("trap '' TERM; while :; do sleep 1; done");
  auto const leaving  = spawn_shell("trap '' TERM; sleep 0.5; exit 0");
  group.add(stubborn);
  group.add(leaving);
  // The shells must have set their traps before the SIGTERM; the second exits after 0.5 s, before
  // the deadline of the first.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));

  auto const ended = group.terminate_all(std::chrono::seconds(1));
  ASSERT_EQ(ended.size(), 2u);
  EXPECT_EQ(ended[0].pid, stubborn);
  EXPECT_TRUE(ended[0].killed);
  EXPECT_EQ(ended[0].kind, exit_kind::signaled);
  EXPECT_EQ(ended[0].code, SIGKILL);
  // Codex F15 r3: the report gives the observed signal and the node manager's kill call with its
  // result, without claiming that the call caused the end.
  EXPECT_EQ(describe(ended[0]),
            "was terminated by signal 9 (Killed); the node manager had sent SIGKILL (kill rc=0)");
  EXPECT_EQ(ended[1].pid, leaving);
  EXPECT_FALSE(ended[1].killed);
  EXPECT_EQ(ended[1].kind, exit_kind::exited);
  EXPECT_EQ(ended[1].code, 0);
  EXPECT_EQ(describe(ended[1]), "exited with status 0 after SIGTERM");
}

// Codex F15 r1: a failed waitpid (here ECHILD: the process was reaped elsewhere) leaves the status
// unknown instead of decoding an uninitialized one.
TEST(ProcessGroupTest, TerminateAllReportsAnUnknownStatus)
{
  process_group group;
  auto const pid = spawn_sleeper(0);
  group.add(pid);
  int status;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  auto const ended = group.terminate_all(std::chrono::seconds(0));
  ASSERT_EQ(ended.size(), 1u);
  EXPECT_EQ(ended[0].pid, pid);
  EXPECT_NE(describe(ended[0]).find("status unknown"), std::string::npos) << describe(ended[0]);
  EXPECT_NE(describe(ended[0]).find(strerror(ECHILD)), std::string::npos) << describe(ended[0]);
}

// A task manager that has exited never answers its health check. The start must fail when the exit
// is noticed, not after every poll of the health check has run out, which takes about 30 s per
// rank.
TEST(SpawnTaskManagersTest, FailsAtOnceWhenATaskManagerExitsDuringStartup)
{
  auto const start = std::chrono::steady_clock::now();
  try {
    [[maybe_unused]] auto const spawned =
      spawn_task_managers("/bin/false", unused_port(), 1, "127.0.0.1:1");
    FAIL() << "The start succeeded although the task manager exited";
  } catch (std::runtime_error const& error) {
    std::string const message = error.what();
    EXPECT_NE(message.find("rank 0"), std::string::npos) << message;
    EXPECT_NE(message.find("exited with status 1"), std::string::npos) << message;
  }
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
}

}  // namespace
}  // namespace gqe::node_manager
