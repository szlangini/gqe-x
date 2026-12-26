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

#include <gqe/node_manager/result_region.hpp>

#include <gqe/storage/shared_memory_poison.hpp>
#include <gqe/storage/shared_segment.hpp>
#include <gqe/utility/logger.hpp>

#include <boost/interprocess/containers/allocation_type.hpp>

#include <arrow/buffer.h>

#include <algorithm>
#include <exception>
#include <format>
#include <new>
#include <stdexcept>
#include <utility>

namespace gqe::node_manager {

namespace {

/// A view of a region's bytes that keeps the region alive.
class region_buffer final : public arrow::Buffer {
 public:
  region_buffer(std::shared_ptr<result_region> region, std::uint8_t const* data, std::int64_t size)
    : arrow::Buffer(data, size), _region(std::move(region))
  {
  }

 private:
  std::shared_ptr<result_region> _region;
};

constexpr std::int64_t round_down(std::int64_t bytes, std::int64_t alignment)
{
  return bytes / alignment * alignment;
}

/// Records a failure of the segment's allocator as poisoning, as the segment's containers do.
void record_allocator_failure(std::string_view operation) noexcept
{
  if (!record_if_shared_memory_unrecoverable(std::current_exception(), operation)) {
    mark_shared_memory_poisoned(operation);
  }
}

}  // namespace

// ----- result_region -----

result_region::result_region(std::shared_ptr<owner> owner,
                             std::byte* base,
                             std::int64_t bytes,
                             std::int64_t handle)
  : _owner(std::move(owner)), _base(base), _bytes(bytes), _handle(handle)
{
  if (_owner == nullptr || _base == nullptr || _bytes <= 0) {
    throw std::invalid_argument("result_region: needs an owner and a non-empty block");
  }
}

result_region::~result_region() { _owner->release(_base, _bytes); }

void result_region::publish(std::int64_t end)
{
  if (end < _published || end > _bytes) {
    throw std::logic_error(std::format(
      "result_region::publish: extent {} is below the published {} or beyond the region's {} bytes",
      end,
      _published,
      _bytes));
  }
  _published = end;
}

std::shared_ptr<arrow::Buffer> result_region::view(std::int64_t offset, std::int64_t size)
{
  if (offset < 0 || size < 0 || offset > _published || size > _published - offset) {
    throw std::logic_error(std::format(
      "result_region::view: bytes [{}, {} + {}) are not within the {} bytes the task manager "
      "completed",
      offset,
      offset,
      size,
      _published));
  }
  return std::make_shared<region_buffer>(
    shared_from_this(), reinterpret_cast<std::uint8_t const*>(_base) + offset, size);
}

void result_region::shrink_to_published() noexcept
{
  if (_published <= 0 || _published >= _bytes) { return; }
  _bytes = std::max(_published, _owner->shrink(_base, _bytes, _published));
}

// ----- result_region_pool -----

result_region_pool::result_region_pool(shared_segment& segment, std::int64_t min_bytes)
  : _segment(&segment), _min_bytes(std::max(min_bytes, region_alignment))
{
}

std::shared_ptr<result_region> result_region_pool::allocate(std::int64_t bytes,
                                                            std::int64_t budget_bytes) noexcept
{
  try {
    std::scoped_lock guard(_mutex);
    if (_segment == nullptr) { return nullptr; }
    auto size = round_down(std::min(bytes, budget_bytes - _live), region_alignment);
    for (; size >= _min_bytes; size = round_down(size / 2, region_alignment)) {
      void* block = nullptr;
      try {
        block = _segment->get_segment_manager()->allocate_aligned(
          static_cast<shared_segment::size_type>(size),
          static_cast<shared_segment::size_type>(region_alignment),
          std::nothrow);
      } catch (...) {
        record_allocator_failure("result region allocation");
        return nullptr;
      }
      if (block == nullptr) { continue; }
      auto* const base  = static_cast<std::byte*>(block);
      auto const handle = static_cast<std::int64_t>(_segment->get_handle_from_address(block));
      try {
        if (_holds > 0) { _deferred.reserve(_deferred.size() + _regions + 1); }
        auto region = std::make_shared<result_region>(shared_from_this(), base, size, handle);
        _live += size;
        ++_regions;
        return region;
      } catch (...) {
        // Out of host memory for the region object: give the block back.
        try {
          _segment->deallocate(block);
        } catch (...) {
          record_allocator_failure("result region allocation");
        }
        return nullptr;
      }
    }
  } catch (...) {
    // Only the pool's lock can throw here (std::system_error).
  }
  return nullptr;
}

std::int64_t result_region_pool::live_bytes() const noexcept
{
  std::scoped_lock guard(_mutex);
  return _live;
}

std::int64_t result_region_pool::free_memory() const noexcept
{
  std::scoped_lock guard(_mutex);
  if (_segment == nullptr) { return 0; }
  return static_cast<std::int64_t>(_segment->get_free_memory());
}

void result_region_pool::close() noexcept
{
  std::scoped_lock guard(_mutex);
  _segment = nullptr;
}

result_region_pool::release_hold::release_hold(std::shared_ptr<result_region_pool> pool) noexcept
  : _pool(std::move(pool))
{
}

result_region_pool::release_hold::release_hold(release_hold&& other) noexcept
  : _pool(std::move(other._pool))
{
}

result_region_pool::release_hold& result_region_pool::release_hold::operator=(
  release_hold&& other) noexcept
{
  if (this != &other) {
    if (_pool != nullptr) { _pool->end_hold(); }
    _pool = std::move(other._pool);
  }
  return *this;
}

result_region_pool::release_hold::~release_hold()
{
  if (_pool != nullptr) { _pool->end_hold(); }
}

result_region_pool::release_hold result_region_pool::hold_releases()
{
  auto self = shared_from_this();
  std::scoped_lock guard(_mutex);
  _deferred.reserve(_deferred.size() + _regions);
  ++_holds;
  return release_hold(std::move(self));
}

std::size_t result_region_pool::deferred_releases() const noexcept
{
  std::scoped_lock guard(_mutex);
  return _deferred.size();
}

void result_region_pool::end_hold() noexcept
{
  std::scoped_lock guard(_mutex);
  if (--_holds > 0) { return; }
  for (auto const& [base, bytes] : _deferred) {
    _live -= bytes;
    deallocate_locked(base);
  }
  _deferred.clear();
}

void result_region_pool::deallocate_locked(std::byte* base) noexcept
{
  if (_segment == nullptr) { return; }
  try {
    _segment->deallocate(base);
  } catch (...) {
    record_allocator_failure("result region release");
  }
}

void result_region_pool::release(std::byte* base, std::int64_t bytes) noexcept
{
  std::scoped_lock guard(_mutex);
  --_regions;
  if (_holds > 0) {
    // Cannot throw: the hold reserved room for every live region, and a region allocated during
    // the hold reserved its own. The bytes count against the budget until they are freed.
    _deferred.emplace_back(base, bytes);
    return;
  }
  _live -= bytes;
  deallocate_locked(base);
}

std::int64_t result_region_pool::shrink(std::byte* base,
                                        std::int64_t bytes,
                                        std::int64_t used) noexcept
{
  std::scoped_lock guard(_mutex);
  // A hold measures the segment's free memory: a shrink would add to it.
  if (_segment == nullptr || _holds > 0) { return bytes; }
  auto const wanted =
    std::min(bytes, (used + region_alignment - 1) / region_alignment * region_alignment);
  auto received = static_cast<shared_segment::size_type>(wanted);
  auto* reuse   = base;
  try {
    auto* const result = _segment->get_segment_manager()->allocation_command<std::byte>(
      boost::interprocess::shrink_in_place | boost::interprocess::nothrow_allocation,
      static_cast<shared_segment::size_type>(bytes),
      received,
      reuse);
    if (result != base) { return bytes; }
  } catch (...) {
    record_allocator_failure("result region shrink");
    return bytes;
  }
  auto const shrunk = std::clamp(static_cast<std::int64_t>(received), used, bytes);
  _live -= bytes - shrunk;
  return shrunk;
}

}  // namespace gqe::node_manager
