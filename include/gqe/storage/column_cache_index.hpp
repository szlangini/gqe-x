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

#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

/**
 * @file
 * @brief Host-side bookkeeping of the device column cache.
 *
 * This header has no CUDA dependency. It holds the map, the LRU order, the byte budget, the pins,
 * the in-flight fills and the request scope of `gqe::storage::device_column_cache`, which owns the
 * device buffers. Keeping the bookkeeping free of CUDA lets it be tested on any host.
 */

namespace gqe::storage::detail {

/** @brief The 16 bytes of a UUID. */
using column_cache_uuid = std::array<std::byte, 16>;

/**
 * @brief Key of one cached column: one projected column of one read-task work range.
 *
 * Two reads with equal keys return byte-identical columns. `table_id` and `storage_revision`
 * name the table contents, `row_groups` the shared storage of the row groups the read covers,
 * in read order, and `column_index`, the type and the null count the column built from them.
 * Only reads that cover every row of each listed row group are keyed (see
 * `output_table_builder::build`).
 */
struct column_cache_key {
  column_cache_uuid table_id{};  ///< Catalog registration of the table.

  std::uint64_t storage_revision = 0;  ///< Revision of the table's reader-visible storage.

  std::int32_t column_index = 0;  ///< Storage column index within each row group.

  std::int32_t type_id = 0;  ///< `cudf::type_id` of the output column.

  std::int32_t type_scale = 0;  ///< Scale of a fixed-point output column, else zero.

  std::int64_t null_count = 0;  ///< Null count the row groups' metadata reports for the column.

  std::vector<std::uint64_t> row_groups;  ///< Shared storage handles of the row groups, in order.

  bool operator==(column_cache_key const&) const = default;

  /** @brief A 64-bit FNV-1a digest of `row_groups`, reported in the evidence marks. */
  [[nodiscard]] std::uint64_t row_group_digest() const noexcept;
};

/**
 * @brief The budget bytes of one entry buffer: its size rounded up to the arena's 256-byte
 * allocation granularity. Estimates and published entries use the same rule.
 */
[[nodiscard]] constexpr std::uint64_t column_cache_buffer_bytes(std::uint64_t bytes) noexcept
{
  constexpr std::uint64_t granularity = 256;
  return (bytes + granularity - 1) / granularity * granularity;
}

/** @brief Hash of a `column_cache_key`. */
struct column_cache_key_hash {
  [[nodiscard]] std::size_t operator()(column_cache_key const& key) const noexcept;
};

/**
 * @brief Device data of one cache entry, owned by the entry.
 *
 * The device layer derives from this type. Destroying the last reference releases the device
 * buffers. The index never destroys a payload under its mutex: every operation that drops an
 * entry hands its payload to the caller in a `column_cache_eviction`.
 */
class column_cache_payload {
 public:
  virtual ~column_cache_payload() = default;
};

/** @brief Why an entry left the cache, as reported in the `cache_evict` evidence mark. */
enum class column_cache_evict_reason : std::uint8_t {
  budget,      ///< Admitting another entry needed its bytes.
  invalidate,  ///< The table's descriptor changed.
  scope_end,   ///< The request ended, or another request began.
  bypass,      ///< A hit could not allocate its output, so the read took the host path.
};

/** @brief The text of an eviction reason. */
[[nodiscard]] char const* to_string(column_cache_evict_reason reason) noexcept;

/** @brief One entry removed from the cache. */
struct column_cache_eviction {
  std::uint64_t entry_id = 0;  ///< Process-unique id of the removed entry.

  column_cache_evict_reason reason = column_cache_evict_reason::scope_end;  ///< Why it left.

  /// The index's reference to the entry's device data, to be dropped outside the mutex. A hit
  /// that pinned the entry holds another reference until its copy is ordered.
  std::shared_ptr<column_cache_payload> payload;
};

/** @brief Entries removed by one operation. */
using column_cache_evictions = std::vector<column_cache_eviction>;

/** @brief Limits of the cache during one execution. */
struct column_cache_limits {
  bool is_enabled = false;  ///< Whether reads may use the cache.

  std::uint64_t budget_bytes = 0;  ///< Hard bound on the bytes of all entries and reservations.

  std::uint64_t max_entry_bytes = 0;  ///< Bound on the bytes of one entry.

  /// The read of a key, counted within the scope, that may fill it. A key's earlier reads miss and
  /// only count, so a column read once per request is never copied into the cache. 1 fills on the
  /// first read. 0 behaves as 1. A request with `is_repeat_expected` fills on its first read.
  std::uint32_t fill_on_read = 2;
};

/** @brief One column of a read call, as presented to `column_cache_index::acquire`. */
struct column_cache_request {
  column_cache_key const* key = nullptr;  ///< The column's key. Null for an uncacheable column.

  bool is_fillable = false;  ///< Whether a miss may fill an entry.

  /// Whether the plan reads this column again in the request (several read nodes of the table
  /// project it), so that its first read may fill.
  bool is_repeat_expected = false;

  std::uint64_t estimated_bytes = 0;  ///< Upper bound on the entry's bytes, reserved for a fill.
};

/** @brief What a read does with one column. */
enum class column_cache_lookup_kind : std::uint8_t {
  miss,  ///< Build the column from the host table without the cache.
  hit,   ///< Copy the column from the returned entry.
  fill,  ///< Build the column from the host table, then fill the claimed entry.
};

/** @brief The decision for one requested column. */
struct column_cache_lookup {
  column_cache_lookup_kind kind = column_cache_lookup_kind::miss;  ///< The decision.

  std::uint64_t entry_id = 0;  ///< For a hit the entry, for a fill the claimed entry's id.

  std::uint64_t bytes = 0;  ///< For a hit the entry's bytes, for a fill the reserved bytes.

  /**
   * @brief For a hit the entry's device data, observed without ownership.
   *
   * The lookup does not keep the entry alive, so an eviction before `pin` frees its memory.
   */
  std::weak_ptr<column_cache_payload> payload;
};

/** @brief Counters of a `column_cache_index`. */
struct column_cache_statistics {
  std::uint64_t used_bytes     = 0;  ///< Bytes of published entries.
  std::uint64_t reserved_bytes = 0;  ///< Bytes reserved by claimed fills.
  std::uint64_t entries        = 0;  ///< Published entries.
  std::uint64_t claims         = 0;  ///< Claimed, unpublished fills.
  std::uint64_t pins           = 0;  ///< Pins held on published entries.
  std::uint64_t hit_lookups    = 0;  ///< Lookups that found a published entry, since construction.
  std::uint64_t hits           = 0;  ///< Hits whose copy was enqueued, since construction.
  std::uint64_t string_hits    = 0;  ///< Those of `hits` that copied a STRING column.
  std::uint64_t fills          = 0;  ///< Entries published since construction.
  std::uint64_t counted_reads  = 0;  ///< Misses that only counted a read, since construction.
  std::uint64_t counted_keys   = 0;  ///< Keys with a read count in the current scope.
  std::uint64_t evictions      = 0;  ///< Entries removed since construction.
};

/**
 * @brief Host-side index of the device column cache.
 *
 * # Design
 *
 * A key is filled only once it is known to repeat. The index counts the reads of absent keys within
 * the scope, and a miss below `column_cache_limits::fill_on_read` only counts. A column read once
 * per request therefore costs one hash-map insertion and no device work or memory. A count
 * survives evictions and abandoned fills, and ends with the scope or the table's invalidation. A
 * request the plan marks `is_repeat_expected` fills on its first read.
 *
 * An entry is first *claimed* by the read call that misses it on its `fill_on_read`-th read. The
 * claim reserves an upper bound of its bytes and makes the key *in flight*. The claimant builds the
 * column from the host table as without the cache, then copies it into cache-owned buffers and
 * *publishes* the entry, or *abandons* the claim. `publish` runs the caller's `before_visible`
 * callback, which emits the `cache_fill` mark, under the mutex before the entry becomes visible, so
 * no hit, budget eviction or removal of the entry can precede it.
 *
 * A published entry is evictable for the budget unless it is *pinned*. A hit pins its entry only
 * while it enqueues its device-to-device copy, and holds its own reference to the device data
 * meanwhile. Removal at the end of a scope or for an invalidation therefore takes pinned entries
 * and claims too: a removed entry's memory lives on until its last hit drops its reference, a
 * removed claim makes the claimant's `publish` fail, and a claim never outlives its scope.
 *
 * The byte budget covers published entries and reservations. Admission evicts unpinned entries
 * in LRU order until the reservation fits, and skips the fill if it cannot.
 *
 * The cache lives within one *scope*, the request of one client query. `begin_execution` drops
 * every entry when the incoming scope differs from the current one, and `end_execution` or
 * `end_scope` drop every entry after the scope's final execution or when its request ends
 * otherwise. No entry therefore outlives its request.
 *
 * ## Single flight
 *
 * `acquire` waits while a requested key is in flight in another call, so concurrent reads of the
 * same column within a request fill it once. A call waits only before it claims anything, and a
 * claimant never waits for another claim, so waits cannot form a cycle. A claim ends by `publish`,
 * `abandon`, or its removal with the scope or table, all of which wake the waiters.
 *
 * ## Exception safety
 *
 * `acquire` either returns its decisions or throws with none of its claims left behind. `publish`
 * either publishes or leaves the entry unpublished and the payload with the caller.
 *
 * ## Thread Safety
 *
 * Every member function is thread-safe. One mutex guards all state. No member allocates device
 * memory, calls CUDA, or destroys a payload while holding it.
 *
 * ## Complexity
 *
 * Lookups and claims cost O(k) expected time for k requested columns, plus O(e) for each evicted
 * entry when pinned entries precede it in LRU order, where e is the number of entries.
 */
class column_cache_index {
 public:
  column_cache_index() = default;

  column_cache_index(column_cache_index const&)            = delete;
  column_cache_index& operator=(column_cache_index const&) = delete;
  column_cache_index(column_cache_index&&)                 = delete;
  column_cache_index& operator=(column_cache_index&&)      = delete;

  /**
   * @brief Start one execution of a request.
   *
   * Drops every entry if `scope` is empty or differs from the current scope, then applies
   * `limits` and evicts LRU entries above a lowered budget. The cache is active only with a
   * scope, `limits.is_enabled`, and nonzero bounds.
   *
   * @param[in] scope The request's scope id, or empty for an execution outside a request.
   * @param[in] limits The limits of this execution.
   * @return The dropped entries.
   */
  [[nodiscard]] column_cache_evictions begin_execution(std::optional<column_cache_uuid> scope,
                                                       column_cache_limits limits);

  /**
   * @brief End one execution of a request.
   *
   * After the final execution of the scope, drops every entry and deactivates the cache. The
   * caller ends every execution, successful or not.
   *
   * @param[in] is_final Whether this was the request's final execution.
   * @return The dropped entries.
   */
  [[nodiscard]] column_cache_evictions end_execution(bool is_final);

  /**
   * @brief End a request that did not reach its final execution.
   *
   * If `scope` is the current scope, drops every entry, claim and read count and deactivates the
   * cache. Otherwise does nothing: the scope already ended, or another one began.
   *
   * @param[in] scope The request's scope id.
   * @return The dropped entries.
   */
  [[nodiscard]] column_cache_evictions end_scope(column_cache_uuid const& scope);

  /** @brief Whether reads of the current execution may use the cache. */
  [[nodiscard]] bool is_active() const;

  /**
   * @brief Decide hit, fill or miss for every column of one read call.
   *
   * Waits while another call has a requested key in flight. Then, atomically for all columns, a
   * published key is a hit. An absent fillable key whose estimate fits the bounds counts one read,
   * once per call however often the call requests it, and is claimed as a fill when this read is
   * at least its `fill_on_read`-th, or on any read if `is_repeat_expected`. Evictions made to fit a
   * reservation are appended to `evictions`.
   *
   * @param[in] requests The call's columns in output order.
   * @param[in,out] evictions Receives entries evicted for the budget.
   * @return One decision per request.
   * @throws std::bad_alloc If host memory runs out. No claim of the call remains.
   */
  [[nodiscard]] std::vector<column_cache_lookup> acquire(
    std::span<column_cache_request const> requests, column_cache_evictions& evictions);

  /**
   * @brief Pin a published entry for the duration of a hit's copy.
   *
   * @return The entry's device data, or null if it was evicted since the lookup.
   */
  [[nodiscard]] std::shared_ptr<column_cache_payload> pin(std::uint64_t entry_id);

  /**
   * @brief Release one pin taken with `pin`. No-op if the entry was removed meanwhile.
   *
   * The caller drops its reference to the device data before, so that a removed entry's memory is
   * freed when the last pin ends.
   */
  void unpin(std::uint64_t entry_id) noexcept;

  /**
   * @brief Count `copies` hits whose device-to-device copy was enqueued, `string_copies` of which
   * copied a STRING column.
   */
  void record_hits(std::uint64_t copies, std::uint64_t string_copies = 0) noexcept;

  /**
   * @brief Publish a claimed fill.
   *
   * Releases the reservation and admits `bytes`, evicting unpinned entries in LRU order if the
   * actual size needs more room than the reservation left. If the claim was removed, the entry
   * does not fit, or the cache was deactivated meanwhile, the claim is abandoned and `payload`
   * stays with the caller. Otherwise `before_visible` runs under the mutex, then the entry becomes
   * visible to lookups and evictions.
   *
   * @param[in] entry_id The claimed entry.
   * @param[in,out] payload The entry's device data. Moved into the entry on success.
   * @param[in] bytes The entry's actual bytes.
   * @param[in,out] evictions Receives entries evicted to fit `bytes`.
   * @param[in] before_visible Called once on success, before the entry is visible. Must not
   * call into the index. Exceptions it throws are ignored.
   * @return Whether the entry was published.
   */
  [[nodiscard]] bool publish(std::uint64_t entry_id,
                             std::shared_ptr<column_cache_payload>& payload,
                             std::uint64_t bytes,
                             column_cache_evictions& evictions,
                             std::function<void()> const& before_visible = {});

  /** @brief Give up a claimed fill and wake calls waiting for its key. No-op if it was removed. */
  void abandon(std::uint64_t entry_id) noexcept;

  /**
   * @brief Remove one unpinned published entry.
   *
   * @return The removed entry, or empty if it is absent or pinned.
   */
  [[nodiscard]] std::optional<column_cache_eviction> evict(std::uint64_t entry_id,
                                                           column_cache_evict_reason reason);

  /** @brief Remove every entry, claim and read count of one table. */
  [[nodiscard]] column_cache_evictions invalidate_table(column_cache_uuid const& table_id);

  /** @brief Remove every entry, claim and read count. */
  [[nodiscard]] column_cache_evictions clear(column_cache_evict_reason reason);

  /** @brief The current counters. */
  [[nodiscard]] column_cache_statistics statistics() const;

 private:
  /** @brief A claimed or published entry. */
  struct slot {
    column_cache_key key;                           ///< The entry's key.
    bool is_published   = false;                    ///< Published, else claimed.
    std::uint64_t bytes = 0;                        ///< Published bytes, or the reservation.
    std::uint32_t pins  = 0;                        ///< Pins on a published entry.
    std::shared_ptr<column_cache_payload> payload;  ///< Device data of a published entry.
    std::list<std::uint64_t>::iterator lru;         ///< Position in `_lru` when published.
  };

  using slot_iterator = std::unordered_map<std::uint64_t, slot>::iterator;

  /** @brief Remove a published slot, pinned or not. Requires the mutex. */
  column_cache_eviction remove_published(slot_iterator it, column_cache_evict_reason reason);

  /** @brief Remove a claimed slot and its reservation. Requires the mutex. */
  void remove_claim(slot_iterator it) noexcept;

  /** @brief The LRU published slot without pins, or `_slots.end()`. Requires the mutex. */
  slot_iterator lru_unpinned();

  /**
   * @brief Evict LRU unpinned entries until `bytes` more fit the budget. Requires the mutex.
   *
   * @return Whether `bytes` fit.
   */
  bool make_room(std::uint64_t bytes, column_cache_evictions& evictions);

  /**
   * @brief Remove every slot and read count, or those of one table. Requires the mutex.
   *
   * Wakes calls waiting for a removed claim.
   */
  column_cache_evictions remove_all_locked(column_cache_evict_reason reason,
                                           column_cache_uuid const* table_id);

  mutable std::mutex _mutex;
  std::condition_variable _changed;  ///< Signalled when a claim ends.
  std::unordered_map<std::uint64_t, slot> _slots;
  std::unordered_map<column_cache_key, std::uint64_t, column_cache_key_hash> _ids;
  std::list<std::uint64_t> _lru;  ///< Published entry ids, least recently used first.
  /// Reads counted per absent key within the scope (see `column_cache_limits::fill_on_read`).
  std::unordered_map<column_cache_key, std::uint32_t, column_cache_key_hash> _reads;
  std::optional<column_cache_uuid> _scope;
  column_cache_limits _limits;
  bool _is_active               = false;
  std::uint64_t _used_bytes     = 0;
  std::uint64_t _reserved_bytes = 0;
  std::uint64_t _pins           = 0;
  std::uint64_t _claims         = 0;
  std::uint64_t _hit_lookups    = 0;
  std::uint64_t _hits           = 0;
  std::uint64_t _string_hits    = 0;
  std::uint64_t _fills          = 0;
  std::uint64_t _counted_reads  = 0;
  std::uint64_t _evictions      = 0;
};

}  // namespace gqe::storage::detail
