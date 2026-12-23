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
 * @file
 * @brief Host-side tests of the device column cache's bookkeeping (no GPU needed).
 *
 * The device layer is covered by `device_column_cache_test.cpp`. These tests check read counting,
 * scope teardown, invalidation, the budget, publication order, exception safety and single-flight
 * fills under concurrency. They also run under ThreadSanitizer.
 */

#include <gqe/storage/column_cache_index.hpp>

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <thread>
#include <vector>

using gqe::storage::detail::column_cache_evict_reason;
using gqe::storage::detail::column_cache_evictions;
using gqe::storage::detail::column_cache_index;
using gqe::storage::detail::column_cache_key;
using gqe::storage::detail::column_cache_limits;
using gqe::storage::detail::column_cache_lookup;
using gqe::storage::detail::column_cache_lookup_kind;
using gqe::storage::detail::column_cache_payload;
using gqe::storage::detail::column_cache_request;
using gqe::storage::detail::column_cache_uuid;

// Fails the host allocation numbered `fail_allocation_after` (0 the next one) with
// std::bad_alloc, once; -1 disables it. Only the test that sets it allocates meanwhile.
std::atomic<int> fail_allocation_after{-1};

void* operator new(std::size_t bytes)
{
  if (fail_allocation_after.load(std::memory_order_relaxed) >= 0 &&
      fail_allocation_after.fetch_sub(1, std::memory_order_relaxed) == 0) {
    throw std::bad_alloc();
  }
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes); pointer != nullptr) { return pointer; }
  throw std::bad_alloc();
}

// The replacement pair allocates with malloc and frees with free. GCC cannot see that through
// inlining and reports a mismatch.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
void operator delete(void* pointer) noexcept { std::free(pointer); }

void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }

void* operator new(std::size_t bytes, std::nothrow_t const&) noexcept
{
  return std::malloc(bytes == 0 ? 1 : bytes);
}

void* operator new[](std::size_t bytes, std::nothrow_t const&) noexcept
{
  return std::malloc(bytes == 0 ? 1 : bytes);
}

void operator delete[](void* pointer) noexcept { std::free(pointer); }

void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
#pragma GCC diagnostic pop

namespace {

/** Counts live payloads so that tests see when device data would be released. */
struct counted_payload : column_cache_payload {
  explicit counted_payload(std::atomic<int>& live) : live(live) { ++live; }
  ~counted_payload() override { --live; }
  std::atomic<int>& live;
};

column_cache_uuid make_uuid(std::uint8_t tag)
{
  column_cache_uuid id{};
  id[0] = std::byte{tag};
  return id;
}

column_cache_key make_key(std::uint8_t table,
                          std::int32_t column,
                          std::uint64_t revision          = 0,
                          std::vector<std::uint64_t> rows = {16, 32})
{
  column_cache_key key;
  key.table_id         = make_uuid(table);
  key.storage_revision = revision;
  key.column_index     = column;
  key.type_id          = 3;
  key.row_groups       = std::move(rows);
  return key;
}

constexpr column_cache_limits default_limits{
  .is_enabled = true, .budget_bytes = 1000, .max_entry_bytes = 400, .fill_on_read = 2};

class ColumnCacheIndexTest : public ::testing::Test {
 protected:
  void SetUp() override { std::ignore = index.begin_execution(scope_a, default_limits); }

  /** Count one read of each key, as a first read call of the keys does: every key misses. */
  void count_read(std::vector<column_cache_key> const& keys, std::uint64_t bytes = 100)
  {
    std::vector<column_cache_request> requests;
    for (auto const& key : keys) {
      requests.push_back({.key = &key, .is_fillable = true, .estimated_bytes = bytes});
    }
    column_cache_evictions evictions;
    for (auto const& lookup : index.acquire(requests, evictions)) {
      EXPECT_EQ(lookup.kind, column_cache_lookup_kind::miss);
    }
    EXPECT_TRUE(evictions.empty());
  }

  /**
   * Claim and publish `key` with `bytes`, as a read call that fills it does. A key not read before
   * in the scope is read twice: the first read counts, the second fills.
   */
  std::uint64_t fill(column_cache_key const& key, std::uint64_t bytes)
  {
    column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = bytes};
    column_cache_evictions evictions;
    auto lookups = index.acquire({&request, 1}, evictions);
    if (lookups.at(0).kind == column_cache_lookup_kind::miss) {
      lookups = index.acquire({&request, 1}, evictions);
    }
    EXPECT_EQ(lookups.at(0).kind, column_cache_lookup_kind::fill);
    std::shared_ptr<column_cache_payload> payload = std::make_shared<counted_payload>(live);
    EXPECT_TRUE(index.publish(lookups[0].entry_id, payload, bytes, evictions));
    EXPECT_EQ(payload, nullptr);
    released += evictions.size();
    return lookups[0].entry_id;
  }

  column_cache_lookup lookup(column_cache_key const& key, bool is_fillable = false)
  {
    column_cache_request const request{
      .key = &key, .is_fillable = is_fillable, .estimated_bytes = 100};
    column_cache_evictions evictions;
    auto lookups = index.acquire({&request, 1}, evictions);
    released += evictions.size();
    return lookups.at(0);
  }

  column_cache_uuid const scope_a = make_uuid(0xa);
  column_cache_uuid const scope_b = make_uuid(0xb);
  std::atomic<int> live{0};
  std::size_t released = 0;
  column_cache_index index;
};

}  // namespace

TEST_F(ColumnCacheIndexTest, MissThenFillThenHit)
{
  auto const key = make_key(1, 0);
  EXPECT_EQ(lookup(key).kind, column_cache_lookup_kind::miss);
  auto const id  = fill(key, 100);
  auto const hit = lookup(key);
  ASSERT_EQ(hit.kind, column_cache_lookup_kind::hit);
  EXPECT_EQ(hit.entry_id, id);
  EXPECT_EQ(hit.bytes, 100U);
  // The lookup does not own the payload, so an eviction before the pin frees it.
  EXPECT_EQ(hit.payload.use_count(), 1);
  auto const stats = index.statistics();
  EXPECT_EQ(stats.entries, 1U);
  EXPECT_EQ(stats.used_bytes, 100U);
  EXPECT_EQ(stats.hit_lookups, 1U);
  EXPECT_EQ(stats.hits, 0U) << "A lookup is not a completed hit";
  index.record_hits(1);
  EXPECT_EQ(index.statistics().hits, 1U);
  EXPECT_EQ(stats.fills, 1U);
}

TEST_F(ColumnCacheIndexTest, KeysDifferInEveryField)
{
  std::ignore = fill(make_key(1, 0), 10);
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::hit);
  // Another revision (append, replace, clear), table id (DROP and CREATE), column or row-group
  // list misses.
  EXPECT_EQ(lookup(make_key(1, 0, 1)).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(make_key(2, 0)).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(make_key(1, 1)).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(make_key(1, 0, 0, {16})).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(make_key(1, 0, 0, {32, 16})).kind, column_cache_lookup_kind::miss);
  auto typed        = make_key(1, 0);
  typed.type_id     = 4;
  auto scaled       = make_key(1, 0);
  scaled.type_scale = -2;
  auto nulls        = make_key(1, 0);
  nulls.null_count  = 3;
  EXPECT_EQ(lookup(typed).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(scaled).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(nulls).kind, column_cache_lookup_kind::miss);
}

TEST_F(ColumnCacheIndexTest, ChildExecutionsShareAndTheFinalExecutionDrops)
{
  std::ignore = fill(make_key(1, 0), 100);
  // A child execution of the same request keeps the entry.
  EXPECT_TRUE(index.end_execution(false).empty());
  EXPECT_TRUE(index.begin_execution(scope_a, default_limits).empty());
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::hit);
  // The final execution drops it, also when it failed: the caller ends it either way.
  auto dropped = index.end_execution(true);
  ASSERT_EQ(dropped.size(), 1U);
  EXPECT_EQ(dropped[0].reason, column_cache_evict_reason::scope_end);
  // The caller releases the device data, outside the index's mutex.
  EXPECT_EQ(live.load(), 1);
  dropped.clear();
  EXPECT_EQ(live.load(), 0);
  EXPECT_FALSE(index.is_active());
  // The next request misses.
  std::ignore = index.begin_execution(scope_b, default_limits);
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(index.statistics().entries, 0U);
}

TEST_F(ColumnCacheIndexTest, ScopeMismatchAtStartDrops)
{
  std::ignore        = fill(make_key(1, 0), 100);
  auto const dropped = index.begin_execution(scope_b, default_limits);
  ASSERT_EQ(dropped.size(), 1U);
  EXPECT_EQ(dropped[0].reason, column_cache_evict_reason::scope_end);
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::miss);
}

TEST_F(ColumnCacheIndexTest, ExecutionWithoutScopeDropsAndDisables)
{
  std::ignore        = fill(make_key(1, 0), 100);
  auto const dropped = index.begin_execution(std::nullopt, default_limits);
  EXPECT_EQ(dropped.size(), 1U);
  EXPECT_FALSE(index.is_active());
  EXPECT_EQ(lookup(make_key(1, 0), true).kind, column_cache_lookup_kind::miss);
}

TEST_F(ColumnCacheIndexTest, DisabledCacheNeverClaims)
{
  std::ignore = index.begin_execution(
    scope_a, {.is_enabled = false, .budget_bytes = 1000, .max_entry_bytes = 400});
  EXPECT_FALSE(index.is_active());
  EXPECT_EQ(lookup(make_key(1, 0), true).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(index.statistics().claims, 0U);
}

TEST_F(ColumnCacheIndexTest, InvalidateTableRemovesOnlyThatTable)
{
  std::ignore        = fill(make_key(1, 0), 100);
  std::ignore        = fill(make_key(1, 1), 100);
  std::ignore        = fill(make_key(2, 0), 100);
  auto const dropped = index.invalidate_table(make_uuid(1));
  EXPECT_EQ(dropped.size(), 2U);
  for (auto const& eviction : dropped) {
    EXPECT_EQ(eviction.reason, column_cache_evict_reason::invalidate);
  }
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookup(make_key(2, 0)).kind, column_cache_lookup_kind::hit);
}

TEST_F(ColumnCacheIndexTest, BudgetEvictsLeastRecentlyUsed)
{
  auto const first  = fill(make_key(1, 0), 400);
  auto const second = fill(make_key(1, 1), 400);
  // Touch the first entry, so the second is the LRU one.
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::hit);
  auto const third_key = make_key(1, 2);
  count_read({third_key}, 400);
  column_cache_request const request{
    .key = &third_key, .is_fillable = true, .estimated_bytes = 400};
  column_cache_evictions evictions;
  auto const lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  ASSERT_EQ(evictions.size(), 1U);
  EXPECT_EQ(evictions[0].entry_id, second);
  EXPECT_EQ(evictions[0].reason, column_cache_evict_reason::budget);
  index.abandon(lookups[0].entry_id);
  EXPECT_EQ(lookup(make_key(1, 0)).kind, column_cache_lookup_kind::hit);
  EXPECT_NE(first, second);
}

TEST_F(ColumnCacheIndexTest, OversizedOrUnfittableColumnsAreNotClaimed)
{
  auto const key = make_key(1, 0);
  column_cache_request const oversized{.key = &key, .is_fillable = true, .estimated_bytes = 401};
  column_cache_evictions evictions;
  EXPECT_EQ(index.acquire({&oversized, 1}, evictions).at(0).kind, column_cache_lookup_kind::miss);

  // Pinned entries cannot make room.
  auto const a = fill(make_key(2, 0), 400);
  auto const b = fill(make_key(2, 1), 400);
  ASSERT_NE(index.pin(a), nullptr);
  ASSERT_NE(index.pin(b), nullptr);
  count_read({key}, 300);
  column_cache_request const fits_alone{.key = &key, .is_fillable = true, .estimated_bytes = 300};
  EXPECT_EQ(index.acquire({&fits_alone, 1}, evictions).at(0).kind, column_cache_lookup_kind::miss);
  EXPECT_TRUE(evictions.empty());
  index.unpin(a);
  index.unpin(b);
}

TEST_F(ColumnCacheIndexTest, ReservationsCountAgainstTheBudget)
{
  auto const k0 = make_key(1, 0);
  auto const k1 = make_key(1, 1);
  auto const k2 = make_key(1, 2);
  std::vector<column_cache_request> const requests{
    {.key = &k0, .is_fillable = true, .estimated_bytes = 400},
    {.key = &k1, .is_fillable = true, .estimated_bytes = 400},
    {.key = &k2, .is_fillable = true, .estimated_bytes = 400}};
  count_read({k0, k1, k2}, 400);
  column_cache_evictions evictions;
  auto const lookups = index.acquire(requests, evictions);
  EXPECT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  EXPECT_EQ(lookups[1].kind, column_cache_lookup_kind::fill);
  EXPECT_EQ(lookups[2].kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(index.statistics().reserved_bytes, 800U);
  index.abandon(lookups[0].entry_id);
  index.abandon(lookups[1].entry_id);
  EXPECT_EQ(index.statistics().reserved_bytes, 0U);
}

TEST_F(ColumnCacheIndexTest, DuplicateKeyInOneCallCountsAndFillsOnce)
{
  auto const key = make_key(1, 0);
  std::vector<column_cache_request> const requests{
    {.key = &key, .is_fillable = true, .estimated_bytes = 100},
    {.key = &key, .is_fillable = true, .estimated_bytes = 100}};
  column_cache_evictions evictions;
  // One call is one read: requesting a key twice does not reach the second read.
  auto lookups = index.acquire(requests, evictions);
  EXPECT_EQ(lookups[0].kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(lookups[1].kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(index.statistics().counted_reads, 1U);
  EXPECT_EQ(index.statistics().claims, 0U);
  lookups = index.acquire(requests, evictions);
  EXPECT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  EXPECT_EQ(lookups[1].kind, column_cache_lookup_kind::miss);
  index.abandon(lookups[0].entry_id);
}

TEST_F(ColumnCacheIndexTest, PublishTooLargeAbandonsAndKeepsThePayload)
{
  auto const key = make_key(1, 0);
  column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = 100};
  column_cache_evictions evictions;
  count_read({key});
  auto const lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  std::shared_ptr<column_cache_payload> payload = std::make_shared<counted_payload>(live);
  EXPECT_FALSE(index.publish(lookups[0].entry_id, payload, 401, evictions));
  EXPECT_NE(payload, nullptr);
  EXPECT_EQ(index.statistics().claims, 0U);
  EXPECT_EQ(lookup(key).kind, column_cache_lookup_kind::miss);
}

TEST_F(ColumnCacheIndexTest, PinnedEntriesAreNotEvictedForTheBudget)
{
  auto const id = fill(make_key(1, 0), 400);
  std::ignore   = fill(make_key(1, 1), 400);
  auto payload  = index.pin(id);
  ASSERT_NE(payload, nullptr);
  EXPECT_FALSE(index.evict(id, column_cache_evict_reason::bypass).has_value());
  // The budget takes the unpinned entry, not the pinned LRU one.
  auto const third = make_key(1, 2);
  count_read({third}, 400);
  column_cache_request const request{.key = &third, .is_fillable = true, .estimated_bytes = 400};
  column_cache_evictions evictions;
  auto const lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  ASSERT_EQ(evictions.size(), 1U);
  EXPECT_NE(evictions[0].entry_id, id);
  index.abandon(lookups[0].entry_id);
  payload.reset();
  index.unpin(id);
  EXPECT_EQ(index.statistics().pins, 0U);
}

TEST_F(ColumnCacheIndexTest, ScopeEndRemovesPinnedEntriesAndTheirMemoryLivesUntilUnpin)
{
  auto const id = fill(make_key(1, 0), 100);
  auto pinned   = index.pin(id);
  ASSERT_NE(pinned, nullptr);
  auto evicted = index.end_execution(true);
  ASSERT_EQ(evicted.size(), 1U);
  EXPECT_EQ(evicted[0].entry_id, id);
  evicted.clear();
  // The hit still holds the data; the index no longer knows the entry.
  EXPECT_EQ(live.load(), 1);
  auto const stats = index.statistics();
  EXPECT_EQ(stats.entries, 0U);
  EXPECT_EQ(stats.pins, 0U);
  EXPECT_EQ(stats.used_bytes, 0U);
  pinned.reset();
  index.unpin(id);  // A no-op on a removed entry.
  EXPECT_EQ(live.load(), 0);
}

TEST_F(ColumnCacheIndexTest, ScopeEndRemovesClaimsAndTheirPublishFails)
{
  auto const key = make_key(1, 0);
  count_read({key});
  column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = 100};
  column_cache_evictions evictions;
  auto const lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  std::ignore = index.end_scope(scope_a);
  auto stats  = index.statistics();
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.reserved_bytes, 0U);
  EXPECT_FALSE(index.is_active());
  std::shared_ptr<column_cache_payload> payload = std::make_shared<counted_payload>(live);
  EXPECT_FALSE(index.publish(lookups[0].entry_id, payload, 100, evictions));
  EXPECT_NE(payload, nullptr) << "A failed publication leaves the payload with the caller";
  index.abandon(lookups[0].entry_id);  // A no-op on a removed claim.
  EXPECT_EQ(index.statistics().claims, 0U);
}

TEST_F(ColumnCacheIndexTest, EndScopeIgnoresOtherScopes)
{
  std::ignore = fill(make_key(1, 0), 100);
  EXPECT_TRUE(index.end_scope(scope_b).empty());
  EXPECT_TRUE(index.is_active());
  EXPECT_EQ(index.statistics().entries, 1U);
  EXPECT_EQ(index.end_scope(scope_a).size(), 1U);
  EXPECT_FALSE(index.is_active());
  EXPECT_EQ(index.statistics().counted_keys, 0U);
}

TEST_F(ColumnCacheIndexTest, InvalidationWakesAWaiterForARemovedClaim)
{
  auto const key = make_key(1, 0);
  count_read({key});
  column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = 100};
  column_cache_evictions evictions;
  auto const claim = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(claim[0].kind, column_cache_lookup_kind::fill);
  std::atomic<bool> returned{false};
  std::thread waiter([&] {
    column_cache_evictions none;
    auto const lookups = index.acquire({&request, 1}, none);
    returned           = true;
    // The key was read twice before its invalidation reset the count: this read counts again.
    EXPECT_EQ(lookups[0].kind, column_cache_lookup_kind::miss);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_FALSE(returned.load()) << "Single flight: the waiter waits for the claim";
  std::ignore = index.invalidate_table(make_uuid(1));
  waiter.join();
  EXPECT_TRUE(returned.load());
}

TEST_F(ColumnCacheIndexTest, TheFillMarkPrecedesVisibility)
{
  auto const key = make_key(1, 0);
  count_read({key});
  column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = 100};
  column_cache_evictions evictions;
  auto const lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  std::shared_ptr<column_cache_payload> payload = std::make_shared<counted_payload>(live);
  int calls                                     = 0;
  std::atomic<bool> looked_up{false};
  column_cache_lookup_kind seen = column_cache_lookup_kind::miss;
  std::thread reader;
  EXPECT_TRUE(index.publish(lookups[0].entry_id, payload, 100, evictions, [&] {
    ++calls;
    // A lookup started now cannot see the entry before the callback returns: it waits for the
    // index, and then finds the entry published.
    reader = std::thread([&] {
      seen      = lookup(key).kind;
      looked_up = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(looked_up.load());
  }));
  reader.join();
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(seen, column_cache_lookup_kind::hit);
  EXPECT_EQ(index.statistics().entries, 1U);

  // A failed publication never calls it.
  auto const other = make_key(1, 1);
  count_read({other});
  column_cache_request const big{.key = &other, .is_fillable = true, .estimated_bytes = 100};
  auto const claim = index.acquire({&big, 1}, evictions);
  ASSERT_EQ(claim[0].kind, column_cache_lookup_kind::fill);
  std::shared_ptr<column_cache_payload> too_large = std::make_shared<counted_payload>(live);
  EXPECT_FALSE(index.publish(claim[0].entry_id, too_large, 401, evictions, [&] { ++calls; }));
  EXPECT_EQ(calls, 1);
}

TEST_F(ColumnCacheIndexTest, AFailedAcquireLeavesNoClaim)
{
  // Fail every host allocation of a two-column claim in turn: whichever fails, no claim of the
  // call stays behind, and the keys can be claimed again.
  auto const k0 = make_key(1, 0);
  auto const k1 = make_key(1, 1);
  count_read({k0, k1});
  std::vector<column_cache_request> const requests{
    {.key = &k0, .is_fillable = true, .estimated_bytes = 100},
    {.key = &k1, .is_fillable = true, .estimated_bytes = 100}};
  int failures = 0;
  for (int allocation = 0; allocation < 200; ++allocation) {
    column_cache_evictions evictions;
    std::vector<column_cache_lookup> lookups;
    fail_allocation_after.store(allocation);
    try {
      lookups = index.acquire(requests, evictions);
    } catch (std::bad_alloc const&) {
      fail_allocation_after.store(-1);
      ++failures;
      auto const stats = index.statistics();
      EXPECT_EQ(stats.claims, 0U) << "allocation " << allocation;
      EXPECT_EQ(stats.reserved_bytes, 0U) << "allocation " << allocation;
      continue;
    }
    fail_allocation_after.store(-1);
    // Every allocation of the call succeeded: both keys are claimed.
    ASSERT_EQ(lookups.size(), 2U);
    EXPECT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
    EXPECT_EQ(lookups[1].kind, column_cache_lookup_kind::fill);
    index.abandon(lookups[0].entry_id);
    index.abandon(lookups[1].entry_id);
    break;
  }
  EXPECT_GT(failures, 2) << "Allocations inside the claim loop were exercised";
  EXPECT_EQ(index.statistics().claims, 0U);
}

TEST_F(ColumnCacheIndexTest, ConcurrentReadsOfOneKeyFillOnce)
{
  constexpr int num_threads = 8;
  constexpr int rounds      = 50;
  for (int round = 0; round < rounds; ++round) {
    std::ignore =
      index.begin_execution(make_uuid(static_cast<std::uint8_t>(round)), default_limits);
    auto const key = make_key(7, round % 3);
    std::atomic<int> misses{0};
    std::atomic<int> fills{0};
    std::atomic<int> hits{0};
    std::barrier start(num_threads);
    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; ++t) {
      threads.emplace_back([&] {
        start.arrive_and_wait();
        column_cache_request const request{
          .key = &key, .is_fillable = true, .estimated_bytes = 100};
        column_cache_evictions evictions;
        auto const lookups = index.acquire({&request, 1}, evictions);
        if (lookups[0].kind == column_cache_lookup_kind::fill) {
          ++fills;
          std::shared_ptr<column_cache_payload> payload = std::make_shared<counted_payload>(live);
          EXPECT_TRUE(index.publish(lookups[0].entry_id, payload, 100, evictions));
        } else if (lookups[0].kind == column_cache_lookup_kind::hit) {
          if (auto pinned = index.pin(lookups[0].entry_id); pinned != nullptr) {
            ++hits;
            index.unpin(lookups[0].entry_id);
          }
        } else {
          ++misses;
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    // The first call counts the key's first read and misses, the next one fills it, and every
    // other call waits for the fill (single flight) and hits.
    EXPECT_EQ(misses.load(), 1);
    EXPECT_EQ(fills.load(), 1);
    EXPECT_EQ(hits.load(), num_threads - 2);
    std::ignore = index.end_execution(true);
  }
  EXPECT_EQ(live.load(), 0);
}

TEST_F(ColumnCacheIndexTest, ConcurrentFillsHitsAndInvalidationsStayConsistent)
{
  // Several read calls over overlapping keys race with invalidations of their table.
  constexpr int num_threads = 6;
  constexpr int iterations  = 400;
  std::atomic<bool> done{false};
  std::thread yielder([&] {
    while (!done.load()) {
      // Invalidation removes entries, pinned or not, and claims, as an append would.
      std::ignore = index.invalidate_table(make_uuid(3));
      std::this_thread::yield();
    }
  });
  std::vector<std::thread> readers;
  for (int t = 0; t < num_threads; ++t) {
    readers.emplace_back([&, t] {
      for (int i = 0; i < iterations; ++i) {
        auto const k0 = make_key(3, (t + i) % 5);
        auto const k1 = make_key(3, (t + 2 * i) % 5);
        std::vector<column_cache_request> const requests{
          {.key = &k0, .is_fillable = true, .estimated_bytes = 150},
          {.key = &k1, .is_fillable = true, .estimated_bytes = 150}};
        column_cache_evictions evictions;
        auto const lookups = index.acquire(requests, evictions);
        for (auto const& lookup : lookups) {
          if (lookup.kind == column_cache_lookup_kind::hit) {
            if (index.pin(lookup.entry_id) != nullptr) { index.unpin(lookup.entry_id); }
          } else if (lookup.kind == column_cache_lookup_kind::fill) {
            std::shared_ptr<column_cache_payload> payload = std::make_shared<counted_payload>(live);
            std::ignore = index.publish(lookup.entry_id, payload, 120, evictions);
          }
        }
      }
    });
  }
  for (auto& reader : readers) {
    reader.join();
  }
  done = true;
  yielder.join();
  auto const stats = index.statistics();
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.pins, 0U);
  EXPECT_EQ(stats.reserved_bytes, 0U);
  EXPECT_LE(stats.used_bytes, default_limits.budget_bytes);
  EXPECT_EQ(stats.used_bytes, stats.entries * 120);
  std::ignore = index.end_execution(true);
  EXPECT_EQ(live.load(), 0);
}

TEST_F(ColumnCacheIndexTest, ASingleReadNeverFills)
{
  // A scan that runs once in its request: it misses, reserves nothing and claims nothing.
  auto const key = make_key(1, 0);
  count_read({key});
  auto stats = index.statistics();
  EXPECT_EQ(stats.claims, 0U);
  EXPECT_EQ(stats.reserved_bytes, 0U);
  EXPECT_EQ(stats.entries, 0U);
  EXPECT_EQ(stats.fills, 0U);
  EXPECT_EQ(stats.counted_reads, 1U);
  EXPECT_EQ(stats.counted_keys, 1U);
  std::ignore = index.end_execution(true);
  stats       = index.statistics();
  EXPECT_EQ(stats.counted_keys, 0U);
  EXPECT_EQ(stats.claims, 0U);
}

// A read whose repeat the plan proves fills on its first read; the other keys of the same call
// only count.
TEST_F(ColumnCacheIndexTest, AnExpectedRepeatFillsOnTheFirstRead)
{
  auto const hinted = make_key(1, 0);
  auto const plain  = make_key(1, 1);
  std::array<column_cache_request, 2> const requests{{
    {.key = &hinted, .is_fillable = true, .is_repeat_expected = true, .estimated_bytes = 100},
    {.key = &plain, .is_fillable = true, .estimated_bytes = 100},
  }};
  column_cache_evictions evictions;
  auto const lookups = index.acquire(requests, evictions);
  ASSERT_EQ(lookups.size(), 2U);
  EXPECT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  EXPECT_EQ(lookups[1].kind, column_cache_lookup_kind::miss);
  EXPECT_EQ(index.statistics().counted_reads, 1U);
  index.abandon(lookups[0].entry_id);
  EXPECT_EQ(index.statistics().claims, 0U);
}

TEST_F(ColumnCacheIndexTest, SecondReadFillsAndLaterReadsHit)
{
  auto const key = make_key(1, 0);
  count_read({key});
  auto const id = fill(key, 100);
  for (int read = 3; read <= 5; ++read) {
    auto const hit = lookup(key, true);
    EXPECT_EQ(hit.kind, column_cache_lookup_kind::hit) << "read " << read;
    EXPECT_EQ(hit.entry_id, id);
  }
  auto const stats = index.statistics();
  EXPECT_EQ(stats.counted_reads, 1U);
  EXPECT_EQ(stats.fills, 1U);
  EXPECT_EQ(stats.hit_lookups, 3U);
}

TEST_F(ColumnCacheIndexTest, ReadCountsAreExactPerKey)
{
  // Reads of different row-group sets (e.g. a read with whole row groups pruned) or different
  // columns count separately: none of them is a second read of another.
  count_read({make_key(1, 0, 0, {16, 32}), make_key(1, 0, 0, {16}), make_key(1, 1, 0, {16, 32})});
  count_read({make_key(1, 0, 1, {16, 32}), make_key(2, 0, 0, {16, 32})});
  EXPECT_EQ(index.statistics().counted_keys, 5U);
  EXPECT_EQ(index.statistics().claims, 0U);
}

TEST_F(ColumnCacheIndexTest, ReadCountsSurviveEvictionsAndAbandonedFills)
{
  auto const key     = make_key(1, 0);
  auto const id      = fill(key, 100);
  auto const evicted = index.evict(id, column_cache_evict_reason::budget);
  ASSERT_TRUE(evicted.has_value());
  EXPECT_EQ(evicted->entry_id, id);
  // The key is known to repeat, so its next read fills again at once.
  column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = 100};
  column_cache_evictions evictions;
  auto lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  index.abandon(lookups[0].entry_id);
  lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  index.abandon(lookups[0].entry_id);
}

TEST_F(ColumnCacheIndexTest, ReadCountsEndWithTheScopeAndTheTable)
{
  count_read({make_key(1, 0), make_key(2, 0)});
  std::ignore = index.invalidate_table(make_uuid(1));
  EXPECT_EQ(index.statistics().counted_keys, 1U);
  // Table 1 starts over, table 2 is on its second read.
  count_read({make_key(1, 0)});
  column_cache_evictions evictions;
  auto const k2 = make_key(2, 0);
  column_cache_request const request{.key = &k2, .is_fillable = true, .estimated_bytes = 100};
  auto const lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  index.abandon(lookups[0].entry_id);

  // Another request starts over.
  std::ignore = index.begin_execution(scope_b, default_limits);
  EXPECT_EQ(index.statistics().counted_keys, 0U);
  count_read({make_key(1, 0), make_key(2, 0)});
}

TEST_F(ColumnCacheIndexTest, FillOnReadIsConfigurable)
{
  auto limits         = default_limits;
  limits.fill_on_read = 1;
  std::ignore         = index.begin_execution(scope_b, limits);
  auto const key      = make_key(1, 0);
  column_cache_request const request{.key = &key, .is_fillable = true, .estimated_bytes = 100};
  column_cache_evictions evictions;
  auto lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  index.abandon(lookups[0].entry_id);

  limits.fill_on_read = 3;
  std::ignore         = index.begin_execution(scope_a, limits);
  count_read({key});
  count_read({key});
  lookups = index.acquire({&request, 1}, evictions);
  ASSERT_EQ(lookups[0].kind, column_cache_lookup_kind::fill);
  index.abandon(lookups[0].entry_id);
}
