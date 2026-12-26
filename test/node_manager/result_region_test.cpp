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

/**
 * CP7 result path v3 (experiment/design/PERF-CP7-RESULTPATH.md section 1.4/1.5): the node
 * manager's result regions over a real shared-memory segment (no CUDA). CPU only.
 */

#include <gqe/node_manager/result_region.hpp>

#include <gqe/node_manager/task_manager_group.hpp>
#include <gqe/storage/segment_layout.hpp>
#include <gqe/storage/shared_segment.hpp>

#include <gtest/gtest.h>

#include <boost/interprocess/shared_memory_object.hpp>

#include <arrow/buffer.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using gqe::node_manager::result_region;
using gqe::node_manager::result_region_pool;

constexpr std::int64_t mib = std::int64_t{1} << 20;

/// A fresh segment of 16 MiB under a name of this process, removed on scope exit.
class ResultRegion : public ::testing::Test {
 protected:
  ResultRegion()
    : name(std::format("gqe_result_region_test_{}", getpid())),
      remover(name),
      segment(
        gqe::create_only, name, 16 * mib, gqe::segment_layout_policy_type::single_arena_unplaced),
      baseline(static_cast<std::int64_t>(segment.get_free_memory()))
  {
  }

  [[nodiscard]] std::shared_ptr<result_region_pool> make_pool(std::int64_t min_bytes = mib)
  {
    return std::make_shared<result_region_pool>(segment, min_bytes);
  }

  [[nodiscard]] std::int64_t free_memory() const
  {
    return static_cast<std::int64_t>(segment.get_free_memory());
  }

  struct name_remover {
    explicit name_remover(std::string const& name) : name(name)
    {
      boost::interprocess::shared_memory_object::remove(name.c_str());
    }
    ~name_remover() { boost::interprocess::shared_memory_object::remove(name.c_str()); }
    std::string name;
  };

  std::string name;
  name_remover remover;
  gqe::shared_segment segment;
  std::int64_t baseline;
};

}  // namespace

// A request larger than the segment is halved until it fits, on a page boundary, and its handle
// resolves to its first byte; a request below the minimum gives no region (the execution falls
// back to gRPC). Every byte returns.
TEST_F(ResultRegion, AllocateHalvesThenFallsBack)
{
  auto const pool = make_pool();
  {
    auto const region = pool->allocate(64 * mib, 1024 * mib);
    ASSERT_NE(region, nullptr);
    EXPECT_LT(region->bytes(), 16 * mib);
    EXPECT_GE(region->bytes(), mib);
    EXPECT_EQ(region->bytes() % result_region_pool::region_alignment, 0);
    auto* const first = segment.get_address_from_handle(region->handle());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(first) % result_region_pool::region_alignment, 0U);
    EXPECT_EQ(pool->live_bytes(), region->bytes());
    // A second large request gets what is left, or nothing.
    auto const second = pool->allocate(64 * mib, 1024 * mib);
    if (second != nullptr) { EXPECT_LE(second->bytes(), region->bytes()); }
  }
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(free_memory(), baseline);
  EXPECT_EQ(pool->allocate(mib - 4096, 1024 * mib), nullptr) << "below the minimum";
  EXPECT_EQ(pool->allocate(0, 1024 * mib), nullptr);
  EXPECT_EQ(pool->allocate(-1, 1024 * mib), nullptr);
  EXPECT_EQ(free_memory(), baseline);
}

// The budget bounds every live region together: an allocation is cut to what is left of it, and
// none is given once less than the minimum is left.
TEST_F(ResultRegion, BudgetExhaustedGivesNone)
{
  auto const pool  = make_pool();
  auto const first = pool->allocate(3 * mib, 4 * mib);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->bytes(), 3 * mib);
  auto const second = pool->allocate(3 * mib, 4 * mib);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->bytes(), mib) << "cut to the budget left";
  EXPECT_EQ(pool->allocate(3 * mib, 4 * mib), nullptr) << "the budget is exhausted";
  EXPECT_EQ(pool->live_bytes(), 4 * mib);
}

// After a confirmed success, a region gives back the bytes its slices did not use.
// Review r1 (major): while the pool is held (the recursive invariant measurement), a region
// released by a DoGet stays allocated and shrinks do nothing, so the segment's free memory does
// not move; the last hold frees the deferred regions. Holds nest. A region allocated during a hold
// is deferred as well.
TEST_F(ResultRegion, HoldDefersReleasesAndShrinks)
{
  auto const pool = make_pool();
  auto first      = pool->allocate(2 * mib, 1024 * mib);
  auto second     = pool->allocate(2 * mib, 1024 * mib);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  auto const free_with_regions = free_memory();
  {
    auto const outer = pool->hold_releases();
    second->publish(100);
    second->shrink_to_published();
    EXPECT_EQ(second->bytes(), 2 * mib) << "shrunk during a hold";
    {
      auto const inner = pool->hold_releases();
      first.reset();
      auto during = pool->allocate(2 * mib, 1024 * mib);
      ASSERT_NE(during, nullptr);
      during.reset();
    }
    EXPECT_EQ(pool->deferred_releases(), 2U) << "the inner hold freed while the outer one holds";
    second.reset();
    EXPECT_EQ(pool->deferred_releases(), 3U);
    EXPECT_LE(free_memory(), free_with_regions) << "a region was freed during the hold";
    // Review r2: the deferred regions still count against the budget until they are freed.
    EXPECT_EQ(pool->live_bytes(), 6 * mib);
    EXPECT_EQ(pool->allocate(2 * mib, 6 * mib), nullptr) << "the budget forgot deferred regions";
  }
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(pool->deferred_releases(), 0U);
  EXPECT_EQ(free_memory(), baseline);
}

TEST_F(ResultRegion, ShrinkToUsed)
{
  auto const pool = make_pool();
  {
    auto const region = pool->allocate(4 * mib, 1024 * mib);
    ASSERT_NE(region, nullptr);
    ASSERT_EQ(region->bytes(), 4 * mib);
    auto const free_with_region = free_memory();
    region->publish(100);
    auto const view = region->view(0, 100);
    region->shrink_to_published();
    EXPECT_GE(region->bytes(), 100);
    EXPECT_LT(region->bytes(), 4 * mib);
    EXPECT_EQ(pool->live_bytes(), region->bytes());
    EXPECT_GT(free_memory(), free_with_region + 3 * mib);
    EXPECT_EQ(view->size(), 100);
  }
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(free_memory(), baseline);

  // Nothing published: nothing to keep, the region stays as it is until released.
  auto const unused = pool->allocate(2 * mib, 1024 * mib);
  ASSERT_NE(unused, nullptr);
  unused->shrink_to_published();
  EXPECT_EQ(unused->bytes(), 2 * mib);
}

// A buffer of a region keeps the region alive; the region returns its bytes with the last one.
TEST_F(ResultRegion, BuffersOwnTheRegion)
{
  auto const pool = make_pool();
  std::shared_ptr<arrow::Buffer> buffer;
  {
    auto region = pool->allocate(2 * mib, 1024 * mib);
    ASSERT_NE(region, nullptr);
    region->publish(4096);
    buffer = region->view(64, 128);
  }
  EXPECT_EQ(pool->live_bytes(), 2 * mib);
  buffer.reset();
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(free_memory(), baseline);
}

// The region of an unconfirmed rank is released only once the group's processes were stopped; a
// region quarantined after that is released at once.
TEST_F(ResultRegion, QuarantineReleasedOnlyAfterTerminate)
{
  auto const pool = make_pool();
  gqe::node_manager::task_manager_group group(1, gqe::node_manager::spawn_result{});
  {
    auto region = pool->allocate(2 * mib, 1024 * mib);
    ASSERT_NE(region, nullptr);
    group.quarantine(std::move(region));
  }
  EXPECT_EQ(group.quarantined(), 1U);
  EXPECT_EQ(pool->live_bytes(), 2 * mib) << "released before the group was terminated";
  group.terminate(std::chrono::seconds(0));
  EXPECT_EQ(group.quarantined(), 0U);
  EXPECT_EQ(pool->live_bytes(), 0);

  group.quarantine(pool->allocate(2 * mib, 1024 * mib));
  EXPECT_EQ(group.quarantined(), 0U);
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(free_memory(), baseline);
}

// The group's destructor terminates it and releases its quarantine.
TEST_F(ResultRegion, QuarantineReleasedByGroupDestructor)
{
  auto const pool = make_pool();
  {
    gqe::node_manager::task_manager_group group(2, gqe::node_manager::spawn_result{});
    group.quarantine(pool->allocate(2 * mib, 1024 * mib));
    EXPECT_EQ(pool->live_bytes(), 2 * mib);
  }
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(free_memory(), baseline);
}

// Concurrent executions share the budget: the live bytes never exceed it, and all return.
TEST_F(ResultRegion, ConcurrentRegionsAccountBudget)
{
  auto const pool               = make_pool();
  constexpr std::int64_t budget = 6 * mib;
  std::atomic<bool> over_budget{false};
  std::atomic<int> granted{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 200; ++i) {
        auto const region = pool->allocate((1 + (t + i) % 3) * mib, budget);
        if (region == nullptr) { continue; }
        ++granted;
        if (pool->live_bytes() > budget) { over_budget = true; }
        region->publish(64);
        if (i % 2 == 0) { region->shrink_to_published(); }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_FALSE(over_budget.load());
  EXPECT_GT(granted.load(), 0);
  EXPECT_EQ(pool->live_bytes(), 0);
  EXPECT_EQ(free_memory(), baseline);
}

// After close (the node manager is shutting down), no region is given and a late release does not
// touch the segment.
TEST_F(ResultRegion, CloseStopsUsingTheSegment)
{
  auto const pool = make_pool();
  auto region     = pool->allocate(2 * mib, 1024 * mib);
  ASSERT_NE(region, nullptr);
  auto const before = free_memory();
  pool->close();
  EXPECT_EQ(pool->allocate(2 * mib, 1024 * mib), nullptr);
  EXPECT_EQ(pool->free_memory(), 0);
  region.reset();
  EXPECT_EQ(free_memory(), before) << "a release after close returned the block";
  EXPECT_EQ(pool->live_bytes(), 0);
}

// The region refuses reads beyond what the task manager completed and malformed construction.
TEST_F(ResultRegion, RefusesReadsBeyondThePublishedBytes)
{
  auto const pool   = make_pool();
  auto const region = pool->allocate(2 * mib, 1024 * mib);
  ASSERT_NE(region, nullptr);
  EXPECT_THROW(std::ignore = region->view(0, 1), std::logic_error);
  region->publish(4096);
  EXPECT_NO_THROW(std::ignore = region->view(0, 4096));
  EXPECT_NO_THROW(std::ignore = region->view(4096, 0));
  EXPECT_THROW(std::ignore = region->view(0, 4097), std::logic_error);
  EXPECT_THROW(region->publish(1024), std::logic_error);
  EXPECT_THROW(result_region(nullptr, nullptr, 1, 0), std::invalid_argument);
}
