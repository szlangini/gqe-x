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
#include <unordered_set>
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
  if (!is_same_scope) {
    evictions = remove_all_locked(column_cache_evict_reason::scope_end, nullptr);
  }
  _scope  = scope;
  _limits = limits;
  _is_active =
    scope.has_value() && limits.is_enabled && limits.budget_bytes > 0 && limits.max_entry_bytes > 0;
  if (!_is_active) {
    auto dropped = remove_all_locked(column_cache_evict_reason::scope_end, nullptr);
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
  auto evictions = remove_all_locked(column_cache_evict_reason::scope_end, nullptr);
  _scope.reset();
  _is_active = false;
  _changed.notify_all();
  return evictions;
}

column_cache_evictions column_cache_index::end_scope(column_cache_uuid const& scope)
{
  std::lock_guard guard(_mutex);
  if (!_scope.has_value() || *_scope != scope) { return {}; }
  auto evictions = remove_all_locked(column_cache_evict_reason::scope_end, nullptr);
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

namespace {

/** @brief Hash and equality of keys by pointer target, for the keys of one call. */
struct key_pointer_hash {
  std::size_t operator()(column_cache_key const* key) const noexcept
  {
    return column_cache_key_hash{}(*key);
  }
};

struct key_pointer_equal {
  bool operator()(column_cache_key const* lhs, column_cache_key const* rhs) const noexcept
  {
    return *lhs == *rhs;
  }
};

}  // namespace

std::vector<column_cache_lookup> column_cache_index::acquire(
  std::span<column_cache_request const> requests, column_cache_evictions& evictions)
{
  // Host allocations that do not depend on the state come first.
  std::vector<column_cache_lookup> lookups(requests.size());
  std::vector<std::uint64_t> claimed;
  claimed.reserve(requests.size());
  // Keys whose read this call has counted: a call counts one read per key, however often it
  // requests the key, so that one scan never fills its own columns.
  std::unordered_set<column_cache_key const*, key_pointer_hash, key_pointer_equal> counted;
  counted.reserve(requests.size());

  std::unique_lock guard(_mutex);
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

  try {
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto const& request = requests[i];
      if (request.key == nullptr) { continue; }

      if (auto const id = _ids.find(*request.key); id != _ids.end()) {
        auto& entry = _slots.at(id->second);
        // An unpublished slot here was claimed by an earlier column of this call with the same
        // key. That column fills it, and this one reads the host table.
        if (entry.is_published) {
          _lru.splice(_lru.end(), _lru, entry.lru);
          ++_hit_lookups;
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

      // A duplicate in this call after its first occurrence reads the host table: had that
      // occurrence claimed the key, the lookup above would have found it.
      if (!counted.insert(request.key).second) { continue; }
      // Fill only a key that repeats: the reads before `fill_on_read` only count.
      auto& reads = _reads.try_emplace(*request.key, 0).first->second;
      if (reads < std::numeric_limits<std::uint32_t>::max()) { ++reads; }
      if (!request.is_repeat_expected && reads < std::max<std::uint32_t>(_limits.fill_on_read, 1)) {
        ++_counted_reads;
        continue;
      }
      if (!make_room(estimate, evictions)) { continue; }

      auto const entry_id = next_entry_id();
      auto const slot_it  = _slots
                             .emplace(entry_id,
                                      slot{.key          = *request.key,
                                           .is_published = false,
                                           .bytes        = estimate,
                                           .pins         = 0,
                                           .payload      = {},
                                           .lru          = {}})
                             .first;
      try {
        _ids.emplace(*request.key, entry_id);
      } catch (...) {
        _slots.erase(slot_it);
        throw;
      }
      claimed.push_back(entry_id);  // Within the reserved capacity: cannot throw.
      _reserved_bytes += estimate;
      ++_claims;
      lookups[i] = {.kind     = column_cache_lookup_kind::fill,
                    .entry_id = entry_id,
                    .bytes    = estimate,
                    .payload  = {}};
    }
  } catch (...) {
    // No claim of a failed call stays behind: its caller never learns of them.
    for (auto const entry_id : claimed) {
      if (auto const it = _slots.find(entry_id); it != _slots.end()) { remove_claim(it); }
    }
    _changed.notify_all();
    throw;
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

void column_cache_index::unpin(std::uint64_t entry_id) noexcept
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || !it->second.is_published || it->second.pins == 0) { return; }
  --it->second.pins;
  --_pins;
}

void column_cache_index::record_hits(std::uint64_t copies, std::uint64_t string_copies) noexcept
{
  std::lock_guard guard(_mutex);
  _hits += copies;
  _string_hits += string_copies;
}

bool column_cache_index::publish(std::uint64_t entry_id,
                                 std::shared_ptr<column_cache_payload>& payload,
                                 std::uint64_t bytes,
                                 column_cache_evictions& evictions,
                                 std::function<void()> const& before_visible)
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || it->second.is_published) { return false; }
  auto& entry = it->second;

  // The reservation ends either way.
  _reserved_bytes -= entry.bytes;
  entry.bytes = 0;

  bool fits = _is_active && payload != nullptr && bytes > 0 && bytes <= _limits.max_entry_bytes &&
              bytes <= _limits.budget_bytes;
  // The LRU node is allocated apart and spliced in once the entry is visible, which cannot throw.
  std::list<std::uint64_t> node;
  try {
    if (fits) {
      node.push_back(entry_id);
      fits = make_room(bytes, evictions);
    }
  } catch (...) {
    --_claims;
    _ids.erase(entry.key);
    _slots.erase(it);
    _changed.notify_all();
    throw;
  }
  --_claims;
  if (!fits) {
    _ids.erase(entry.key);
    _slots.erase(it);
    _changed.notify_all();
    return false;
  }

  // The fill's evidence comes before the entry is visible: no hit or removal can precede it.
  if (before_visible) {
    try {
      before_visible();
    } catch (...) {
    }
  }
  entry.is_published = true;
  entry.bytes        = bytes;
  entry.payload      = std::move(payload);
  entry.lru          = node.begin();
  _lru.splice(_lru.end(), node);
  _used_bytes += bytes;
  ++_fills;
  _changed.notify_all();
  return true;
}

void column_cache_index::abandon(std::uint64_t entry_id) noexcept
{
  std::lock_guard guard(_mutex);
  auto const it = _slots.find(entry_id);
  if (it == _slots.end() || it->second.is_published) { return; }
  remove_claim(it);
  _changed.notify_all();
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
  return remove_all_locked(column_cache_evict_reason::invalidate, &table_id);
}

column_cache_evictions column_cache_index::clear(column_cache_evict_reason reason)
{
  std::lock_guard guard(_mutex);
  return remove_all_locked(reason, nullptr);
}

column_cache_statistics column_cache_index::statistics() const
{
  std::lock_guard guard(_mutex);
  return {.used_bytes     = _used_bytes,
          .reserved_bytes = _reserved_bytes,
          .entries        = _lru.size(),
          .claims         = _claims,
          .pins           = _pins,
          .hit_lookups    = _hit_lookups,
          .hits           = _hits,
          .string_hits    = _string_hits,
          .fills          = _fills,
          .counted_reads  = _counted_reads,
          .counted_keys   = _reads.size(),
          .evictions      = _evictions};
}

column_cache_eviction column_cache_index::remove_published(slot_iterator it,
                                                           column_cache_evict_reason reason)
{
  auto& entry = it->second;
  column_cache_eviction eviction{
    .entry_id = it->first, .reason = reason, .payload = std::move(entry.payload)};
  _used_bytes -= entry.bytes;
  _pins -= entry.pins;
  _lru.erase(entry.lru);
  _ids.erase(entry.key);
  _slots.erase(it);
  ++_evictions;
  return eviction;
}

void column_cache_index::remove_claim(slot_iterator it) noexcept
{
  _reserved_bytes -= it->second.bytes;
  --_claims;
  _ids.erase(it->second.key);
  _slots.erase(it);
}

column_cache_index::slot_iterator column_cache_index::lru_unpinned()
{
  for (auto const entry_id : _lru) {
    auto const it = _slots.find(entry_id);
    if (it != _slots.end() && it->second.is_published && it->second.pins == 0) { return it; }
  }
  return _slots.end();
}

bool column_cache_index::make_room(std::uint64_t bytes, column_cache_evictions& evictions)
{
  if (_used_bytes + _reserved_bytes + bytes <= _limits.budget_bytes) { return true; }
  // Every eviction below then appends without allocating, so none is lost to an exception.
  evictions.reserve(evictions.size() + _lru.size());
  while (_used_bytes + _reserved_bytes + bytes > _limits.budget_bytes) {
    auto const victim = lru_unpinned();
    if (victim == _slots.end()) { return false; }
    evictions.push_back(remove_published(victim, column_cache_evict_reason::budget));
  }
  return true;
}

column_cache_evictions column_cache_index::remove_all_locked(column_cache_evict_reason reason,
                                                             column_cache_uuid const* table_id)
{
  column_cache_evictions evictions;
  evictions.reserve(_lru.size());
  if (table_id == nullptr) {
    _reads.clear();
  } else {
    std::erase_if(_reads, [&](auto const& read) { return read.first.table_id == *table_id; });
  }
  bool removed_claim = false;
  for (auto it = _slots.begin(); it != _slots.end();) {
    auto const next = std::next(it);
    if (table_id == nullptr || it->second.key.table_id == *table_id) {
      if (it->second.is_published) {
        evictions.push_back(remove_published(it, reason));
      } else {
        remove_claim(it);
        removed_claim = true;
      }
    }
    it = next;
  }
  if (removed_claim) { _changed.notify_all(); }
  return evictions;
}

}  // namespace gqe::storage::detail
