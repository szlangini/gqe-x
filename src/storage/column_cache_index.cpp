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

#include <gqe/storage/column_cache_index.hpp>

#include <algorithm>
#include <atomic>
#include <iterator>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe::storage::detail {

namespace {

/**
 * @brief The next entry id. Ids are unique in the process and never reused, also across caches,
 * because the evidence marks link a hit to its fill by id.
 */
std::uint64_t next_entry_id() noexcept
{
  static std::atomic<std::uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

void hash_combine(std::size_t& seed, std::uint64_t value) noexcept
{
  // The 64-bit variant of boost::hash_combine's mixing step.
  seed ^= static_cast<std::size_t>(value) + 0x9e3779b97f4a7c15ULL + (seed << 12U) + (seed >> 4U);
}

}  // namespace

std::uint64_t column_cache_key::row_group_digest() const noexcept
{
  std::uint64_t digest = 0xcbf29ce484222325ULL;
  for (auto const handle : row_groups) {
    for (int byte = 0; byte < 8; ++byte) {
      digest ^= (handle >> (8 * byte)) & 0xffU;
      digest *= 0x100000001b3ULL;
    }
  }
  return digest;
}

std::size_t column_cache_key_hash::operator()(column_cache_key const& key) const noexcept
{
  std::size_t seed = 0;
  for (auto const byte : key.table_id) {
    hash_combine(seed, static_cast<std::uint64_t>(byte));
  }
  hash_combine(seed, key.storage_revision);
  hash_combine(seed, static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.column_index)));
  hash_combine(seed, static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.type_id)));
  hash_combine(seed, static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.type_scale)));
  hash_combine(seed, static_cast<std::uint64_t>(key.null_count));
  for (auto const handle : key.row_groups) {
    hash_combine(seed, handle);
  }
  return seed;
}

char const* to_string(column_cache_evict_reason reason) noexcept
{
  switch (reason) {
    case column_cache_evict_reason::oom: return "oom";
    case column_cache_evict_reason::budget: return "budget";
    case column_cache_evict_reason::invalidate: return "invalidate";
    case column_cache_evict_reason::scope_end: return "scope_end";
    case column_cache_evict_reason::bypass: return "bypass";
  }
  return "unknown";
}

column_cache_evictions column_cache_index::begin_execution(std::optional<column_cache_uuid> scope,
                                                           column_cache_limits limits)
{
  std::lock_guard guard(_mutex);
  column_cache_evictions evictions;
  bool const is_same_scope = scope.has_value() && _scope.has_value() && *scope == *_scope;
  if (!is_same_scope) { evictions = clear_locked(column_cache_evict_reason::scope_end); }
  _scope  = scope;
  _limits = limits;
  _is_active =
    scope.has_value() && limits.is_enabled && limits.budget_bytes > 0 && limits.max_entry_bytes > 0;
  if (!_is_active) {
    auto dropped = clear_locked(column_cache_evict_reason::scope_end);
    evictions.insert(evictions.end(),
                     std::make_move_iterator(dropped.begin()),
                     std::make_move_iterator(dropped.end()));
    return evictions;
  }
  // A lowered budget applies at once.
  std::ignore = make_room(0, evictions);
  return evictions;
}

column_cache_evictions column_cache_index::end_execution(bool is_final)
{
  std::lock_guard guard(_mutex);
  if (!is_final) { return {}; }
  auto evictions = clear_locked(column_cache_evict_reason::scope_end);
  _scope.reset();
  _is_active = false;
  _changed.notify_all();
  return evictions;
}

bool column_cache_index::is_active() const
{
  std::lock_guard guard(_mutex);
  return _is_active;
}

std::vector<column_cache_lookup> column_cache_index::acquire(
  std::span<column_cache_request const> requests, column_cache_evictions& evictions)
{
  std::unique_lock guard(_mutex);
  std::vector<column_cache_lookup> lookups(requests.size());

  // Single flight: wait until no requested key is claimed by another call. This call has claimed
  // nothing yet, so it cannot be part of a wait cycle.
  _changed.wait(guard, [&] {
    if (!_is_active) { return true; }
    for (auto const& request : requests) {
      if (request.key == nullptr) { continue; }
      auto const id = _ids.find(*request.key);
      if (id != _ids.end() && !_slots.at(id->second).is_published) { return false; }
    }
    return true;
  });
  if (!_is_active) { return lookups; }

  // Keys whose read this call has counted: a call counts one read per key, however often it
  // requests the key, so that one scan never fills its own columns.
  std::vector<column_cache_key const*> counted;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto const& request = requests[i];
    if (request.key == nullptr) { continue; }

    if (auto const id = _ids.find(*request.key); id != _ids.end()) {
      auto& entry = _slots.at(id->second);
      // An unpublished slot here was claimed by an earlier column of this call with the same key.
      // That column fills it, and this one reads the host table.
      if (entry.is_published) {
        _lru.splice(_lru.end(), _lru, entry.lru);
        ++_hits;
        lookups[i] = {.kind     = column_cache_lookup_kind::hit,
                      .entry_id = id->second,
                      .bytes    = entry.bytes,
                      .payload  = entry.payload};
      }
      continue;
    }

    auto const estimate = request.estimated_bytes;
    if (!request.is_fillable || estimate == 0 || estimate > _limits.max_entry_bytes ||
        estimate > _limits.budget_bytes) {
      continue;
    }

    // Fill only a key that repeats: the reads before `fill_on_read` only count.
    // A duplicate in this call after its first occurrence reads the host table: had that
    // occurrence claimed the key, the lookup above would have found it.
    if (std::ranges::any_of(
          counted, [&](column_cache_key const* other) { return *other == *request.key; })) {
      continue;
    }
    counted.push_back(request.key);
    auto& reads = _reads.try_emplace(*request.key, 0).first->second;
    if (reads < std::numeric_limits<std::uint32_t>::max()) { ++reads; }
    if (reads < std::max<std::uint32_t>(_limits.fill_on_read, 1)) {
      ++_counted_reads;
      continue;
    }
    if (!make_room(estimate, evictions)) { continue; }

    auto const entry_id = next_entry_id();
    slot claimed;
    claimed.key   = *request.key;
    claimed.bytes = estimate;
    _slots.emplace(entry_id, std::move(claimed));
    _ids.emplace(*request.key, entry_id);
    _reserved_bytes += estimate;
    ++_claims;
    lookups[i] = {.kind     = column_cache_lookup_kind::fill,
                  .entry_id = entry_id,
                  .bytes    = estimate,
                  .payload  = {}};
  }
  return lookups;
}

std::shared_ptr<column_cache_payload> column_cache_index::pin(std::uint64_t entry_id)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || !it->second.is_published) { return nullptr; }
  ++it->second.pins;
  ++_pins;
  return it->second.payload;
}

void column_cache_index::unpin(std::uint64_t entry_id)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || !it->second.is_published || it->second.pins == 0) { return; }
  --it->second.pins;
  --_pins;
  _changed.notify_all();
}

void column_cache_index::begin_fill_window(std::uint64_t entry_id)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || it->second.is_published || it->second.is_in_window) { return; }
  it->second.is_in_window = true;
  ++_windows;
}

bool column_cache_index::publish(std::uint64_t entry_id,
                                 std::shared_ptr<column_cache_payload>& payload,
                                 std::uint64_t bytes,
                                 column_cache_evictions& evictions)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || it->second.is_published) { return false; }
  auto& entry = it->second;

  // The reservation ends either way.
  _reserved_bytes -= entry.bytes;
  if (entry.is_in_window) {
    entry.is_in_window = false;
    --_windows;
  }
  --_claims;

  bool const fits = _is_active && payload != nullptr && bytes > 0 &&
                    bytes <= _limits.max_entry_bytes && bytes <= _limits.budget_bytes &&
                    make_room(bytes, evictions);
  if (!fits) {
    _ids.erase(entry.key);
    _slots.erase(it);
    _changed.notify_all();
    return false;
  }

  entry.is_published = true;
  entry.bytes        = bytes;
  entry.payload      = std::move(payload);
  entry.lru          = _lru.insert(_lru.end(), entry_id);
  _used_bytes += bytes;
  ++_fills;
  _changed.notify_all();
  return true;
}

void column_cache_index::abandon(std::uint64_t entry_id)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || it->second.is_published) { return; }
  _reserved_bytes -= it->second.bytes;
  if (it->second.is_in_window) { --_windows; }
  --_claims;
  _ids.erase(it->second.key);
  _slots.erase(it);
  _changed.notify_all();
}

std::optional<column_cache_eviction> column_cache_index::evict_for_allocation(
  bool may_wait, column_cache_evict_reason reason)
{
  std::unique_lock guard(_mutex);
  while (true) {
    if (auto const victim = lru_unpinned(); victim != _slots.end()) {
      return remove_published(victim, reason);
    }
    // Pins and fill windows only enqueue device work, so their holders end them without waiting.
    if (!may_wait || (_pins == 0 && _windows == 0)) { return std::nullopt; }
    _changed.wait(guard);
  }
}

std::optional<column_cache_eviction> column_cache_index::evict(std::uint64_t entry_id,
                                                               column_cache_evict_reason reason)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || !it->second.is_published || it->second.pins > 0) {
    return std::nullopt;
  }
  return remove_published(it, reason);
}

column_cache_evictions column_cache_index::invalidate_table(column_cache_uuid const& table_id)
{
  std::lock_guard guard(_mutex);
  std::erase_if(_reads, [&](auto const& read) { return read.first.table_id == table_id; });
  column_cache_evictions evictions;
  for (auto it = _slots.begin(); it != _slots.end();) {
    auto const next = std::next(it);
    if (it->second.is_published && it->second.pins == 0 && it->second.key.table_id == table_id) {
      evictions.push_back(remove_published(it, column_cache_evict_reason::invalidate));
    }
    it = next;
  }
  return evictions;
}

column_cache_evictions column_cache_index::clear(column_cache_evict_reason reason)
{
  std::lock_guard guard(_mutex);
  return clear_locked(reason);
}

column_cache_statistics column_cache_index::statistics() const
{
  std::lock_guard guard(_mutex);
  return {.used_bytes     = _used_bytes,
          .reserved_bytes = _reserved_bytes,
          .entries        = _lru.size(),
          .claims         = _claims,
          .pins           = _pins,
          .hits           = _hits,
          .fills          = _fills,
          .counted_reads  = _counted_reads,
          .counted_keys   = _reads.size(),
          .evictions      = _evictions};
}

column_cache_eviction column_cache_index::remove_published(
  std::unordered_map<std::uint64_t, slot>::iterator it, column_cache_evict_reason reason)
{
  auto& entry = it->second;
  column_cache_eviction eviction{
    .entry_id = it->first, .reason = reason, .payload = std::move(entry.payload)};
  _used_bytes -= entry.bytes;
  _lru.erase(entry.lru);
  _ids.erase(entry.key);
  _slots.erase(it);
  ++_evictions;
  return eviction;
}

std::unordered_map<std::uint64_t, column_cache_index::slot>::iterator
column_cache_index::lru_unpinned()
{
  for (auto const entry_id : _lru) {
    auto const it = _slots.find(entry_id);
    if (it != _slots.end() && it->second.pins == 0) { return it; }
  }
  return _slots.end();
}

bool column_cache_index::make_room(std::uint64_t bytes, column_cache_evictions& evictions)
{
  while (_used_bytes + _reserved_bytes + bytes > _limits.budget_bytes) {
    auto const victim = lru_unpinned();
    if (victim == _slots.end()) { return false; }
    evictions.push_back(remove_published(victim, column_cache_evict_reason::budget));
  }
  return true;
}

column_cache_evictions column_cache_index::clear_locked(column_cache_evict_reason reason)
{
  _reads.clear();
  column_cache_evictions evictions;
  for (auto it = _slots.begin(); it != _slots.end();) {
    auto const next = std::next(it);
    if (it->second.is_published && it->second.pins == 0) {
      evictions.push_back(remove_published(it, reason));
    }
    it = next;
  }
  return evictions;
}

}  // namespace gqe::storage::detail
