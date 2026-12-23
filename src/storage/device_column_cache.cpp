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

#include <gqe/storage/device_column_cache.hpp>

#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <exception>
#include <new>
#include <string>
#include <utility>

namespace gqe::storage {

namespace {

/** @brief Enqueue one device-to-device copy of `bytes`, if any. */
void copy_d2d(void* destination, void const* source, std::size_t bytes, cuda::stream_ref stream)
{
  if (bytes == 0) { return; }
  GQE_CUDA_TRY(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream.get()));
}

/// The physical granularity of the arena's pool. The reserve check counts every buffer in whole
/// pages, an upper bound of what the allocation can map.
constexpr std::size_t arena_page_bytes = std::size_t{2} << 20;

[[nodiscard]] std::size_t arena_pages_bytes(std::size_t bytes) noexcept
{
  return bytes == 0 ? 0 : (bytes + arena_page_bytes - 1) / arena_page_bytes * arena_page_bytes;
}

}  // namespace

device_column_payload::~device_column_payload()
{
  // The buffers free themselves on the cache stream, after every copy that read them.
  if (ready != nullptr) { std::ignore = cudaEventDestroy(ready); }
}

std::uint64_t device_column_payload::bytes() const noexcept
{
  return detail::column_cache_buffer_bytes(data.size()) +
         detail::column_cache_buffer_bytes(null_mask.size()) +
         detail::column_cache_buffer_bytes(offsets.size());
}

utility::evidence_payload device_column_payload::parts() const noexcept
{
  utility::evidence_payload payload;
  if (type.id() == cudf::type_id::STRING) {
    payload.chars   = data.size();
    payload.offsets = offsets.size();
  } else {
    payload.values = data.size();
  }
  payload.validity = null_mask.size();
  return payload;
}

device_column_cache::device_column_cache() : _stream(rmm::cuda_stream::flags::non_blocking) {}

device_column_cache::~device_column_cache()
{
  release(_index.clear(detail::column_cache_evict_reason::scope_end));
  // Freed buffers are stream ordered on the cache stream. Let that work finish before the stream
  // goes away.
  std::ignore = cudaStreamSynchronize(_stream.value());
}

void device_column_cache::begin_execution(std::optional<utility::uuid> scope,
                                          optimization_parameters const& params,
                                          bool is_repeating_plan,
                                          std::optional<utility::uuid> execution)
{
  std::optional<detail::column_cache_uuid> scope_bytes;
  if (scope.has_value()) { scope_bytes = detail::to_column_cache_uuid(*scope); }
  {
    // A new execution has no mark yet; entries of another scope dropped below are released
    // without marks, because they belong to no execution of this one.
    std::lock_guard guard(_mark_mutex);
    _is_marked.store(false, std::memory_order_release);
    _scope_text     = scope.has_value() ? scope->to_string() : std::string{};
    _execution_text = execution.value_or(utility::uuid{}).to_string();
  }
  _min_free_bytes.store(params.device_column_cache_min_free_bytes, std::memory_order_relaxed);

  std::uint64_t const budget = params.device_column_cache_bytes;
  detail::column_cache_limits const limits{
    .is_enabled      = params.use_device_column_cache,
    .budget_bytes    = budget,
    .max_entry_bytes = std::min<std::uint64_t>(params.device_column_cache_max_entry_bytes, budget),
    // Fill a column on its second read in the request, so that a scan that runs once pays
    // nothing; in a plan the node manager runs repeatedly, on its first.
    .fill_on_read = is_repeating_plan ? 1U : 2U};
  auto evictions        = _index.begin_execution(scope_bytes, limits);
  bool const is_dropped = !evictions.empty();
  release(std::move(evictions));
  if (is_dropped) { trim_arena(); }
  if (_peak_scope != scope) {
    // A request boundary: the arena peak starts anew, after the old request's memory went back.
    reset_arena_peak();
    _peak_scope = scope;
  }
}

void device_column_cache::end_execution(bool is_final) noexcept
{
  try {
    release(_index.end_execution(is_final));
    if (is_final) { trim_arena(); }
  } catch (std::exception const& error) {
    GQE_LOG_ERROR("Failed to end a device column cache execution: {}", error.what());
  } catch (...) {
    GQE_LOG_ERROR("Failed to end a device column cache execution: unknown error");
  }
}

void device_column_cache::end_scope(utility::uuid const& scope) noexcept
{
  try {
    auto evictions = _index.end_scope(detail::to_column_cache_uuid(scope));
    GQE_LOG_DEBUG(
      "Device column cache: request {} ended without its final execution; {} entries "
      "dropped",
      scope,
      evictions.size());
    release(std::move(evictions));
    trim_arena();
    if (_peak_scope == scope) {
      reset_arena_peak();
      _peak_scope.reset();
    }
  } catch (std::exception const& error) {
    GQE_LOG_ERROR("Failed to end a device column cache scope: {}", error.what());
  } catch (...) {
    GQE_LOG_ERROR("Failed to end a device column cache scope: unknown error");
  }
}

void device_column_cache::invalidate_table(utility::uuid const& table_id) noexcept
{
  try {
    release(_index.invalidate_table(detail::to_column_cache_uuid(table_id)));
  } catch (std::exception const& error) {
    GQE_LOG_ERROR("Failed to invalidate device column cache entries: {}", error.what());
  } catch (...) {
    GQE_LOG_ERROR("Failed to invalidate device column cache entries: unknown error");
  }
}

void device_column_cache::clear() noexcept
{
  try {
    release(_index.clear(detail::column_cache_evict_reason::scope_end));
    trim_arena();
  } catch (std::exception const& error) {
    GQE_LOG_ERROR("Failed to clear the device column cache: {}", error.what());
  } catch (...) {
    GQE_LOG_ERROR("Failed to clear the device column cache: unknown error");
  }
}

bool device_column_cache::is_active() const noexcept
{
  try {
    return _index.is_active();
  } catch (...) {
    return false;
  }
}

bool device_column_cache::allocate_entry(device_column_payload& payload,
                                         std::size_t data_bytes,
                                         std::size_t mask_bytes,
                                         std::size_t offsets_bytes) noexcept
{
  try {
    std::lock_guard guard(_arena_mutex);
    if (!_arena.has_value()) {
      if (_is_arena_unavailable) { return false; }
      try {
        // Release threshold 0: freed arena memory returns to the device at the next
        // synchronization instead of staying reserved by the arena.
        _arena.emplace(std::nullopt, std::optional<std::size_t>{0});
      } catch (std::exception const& error) {
        _is_arena_unavailable = true;
        GQE_LOG_WARN("Device column cache disabled: cannot create its memory pool: {}",
                     error.what());
        return false;
      }
    }

    // Only memory that is free outside every pool, beyond the reserve, may hold an entry. The
    // query pool is preallocated, so its capacity is never part of the free memory.
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
      std::ignore = cudaGetLastError();
      return false;
    }
    auto const needed = arena_pages_bytes(data_bytes) + arena_pages_bytes(mask_bytes) +
                        arena_pages_bytes(offsets_bytes);
    auto const reserve = _min_free_bytes.load(std::memory_order_relaxed);
    if (free_bytes < needed || free_bytes - needed < reserve) { return false; }

    cuda::mr::any_resource<cuda::mr::device_accessible> arena{*_arena};
    try {
      payload.data      = rmm::device_buffer(data_bytes, stream(), arena);
      payload.null_mask = rmm::device_buffer(mask_bytes, stream(), arena);
      payload.offsets   = rmm::device_buffer(offsets_bytes, stream(), arena);
    } catch (...) {
      payload.data      = rmm::device_buffer{};
      payload.null_mask = rmm::device_buffer{};
      payload.offsets   = rmm::device_buffer{};
      return false;
    }
    return true;
  } catch (...) {
    return false;
  }
}

void device_column_cache::mark_execution() noexcept
{
  if (!utility::evidence_enabled() || _is_marked.load(std::memory_order_acquire)) { return; }
  try {
    std::lock_guard guard(_mark_mutex);
    if (_is_marked.load(std::memory_order_relaxed)) { return; }
    utility::evidence_mark("cache_scope", _scope_text, _execution_text);
    _is_marked.store(true, std::memory_order_release);
  } catch (...) {
    utility::evidence_record_loss();
  }
}

void device_column_cache::release(detail::column_cache_evictions evictions) noexcept
{
  bool const is_marked = utility::evidence_enabled() && _is_marked.load(std::memory_order_acquire);
  for (auto& eviction : evictions) {
    if (is_marked) {
      try {
        auto const entry = std::to_string(eviction.entry_id);
        utility::evidence_mark("cache_evict", entry, detail::to_string(eviction.reason));
      } catch (...) {
        utility::evidence_record_loss();
      }
    }
    eviction.payload.reset();
  }
}

detail::column_cache_statistics device_column_cache::statistics() const
{
  return _index.statistics();
}

std::uint64_t device_column_cache::arena_reserved_bytes() const noexcept
{
  std::lock_guard guard(_arena_mutex);
  if (!_arena.has_value()) { return 0; }
  std::uint64_t bytes = 0;
  if (cudaMemPoolGetAttribute(_arena->pool_handle(), cudaMemPoolAttrReservedMemCurrent, &bytes) !=
      cudaSuccess) {
    std::ignore = cudaGetLastError();
    return 0;
  }
  return bytes;
}

std::uint64_t device_column_cache::take_arena_peak_bytes() noexcept
{
  std::lock_guard guard(_arena_mutex);
  if (!_arena.has_value()) { return 0; }
  std::uint64_t bytes = 0;
  if (cudaMemPoolGetAttribute(_arena->pool_handle(), cudaMemPoolAttrReservedMemHigh, &bytes) !=
      cudaSuccess) {
    std::ignore = cudaGetLastError();
    return 0;
  }
  std::uint64_t zero = 0;
  std::ignore =
    cudaMemPoolSetAttribute(_arena->pool_handle(), cudaMemPoolAttrReservedMemHigh, &zero);
  return bytes;
}

void device_column_cache::reset_arena_peak() noexcept
{
  std::lock_guard guard(_arena_mutex);
  if (!_arena.has_value()) { return; }
  std::uint64_t zero = 0;
  if (cudaMemPoolSetAttribute(_arena->pool_handle(), cudaMemPoolAttrReservedMemHigh, &zero) !=
      cudaSuccess) {
    std::ignore = cudaGetLastError();
  }
}

void device_column_cache::trim_arena() noexcept
{
  std::lock_guard guard(_arena_mutex);
  if (!_arena.has_value()) { return; }
  // The frees of the released entries are enqueued on the cache stream; only completed frees
  // can be returned.
  if (cudaStreamSynchronize(_stream.value()) != cudaSuccess ||
      cudaMemPoolTrimTo(_arena->pool_handle(), 0) != cudaSuccess) {
    std::ignore = cudaGetLastError();
    GQE_LOG_WARN("Device column cache: cannot return the arena's memory to the device");
  }
}

namespace detail {

column_cache_uuid to_column_cache_uuid(utility::uuid const& id) noexcept
{
  column_cache_uuid bytes{};
  auto const source = id.bytes();
  std::copy(source.begin(), source.end(), bytes.begin());
  return bytes;
}

device_column_hit_buffers allocate_hit_buffers(device_column_payload const& payload,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  return {.data      = rmm::device_buffer(payload.data.size(), stream, mr),
          .null_mask = rmm::device_buffer(payload.null_mask.size(), stream, mr),
          .offsets   = rmm::device_buffer(payload.offsets.size(), stream, mr)};
}

std::unique_ptr<cudf::column> copy_hit(device_column_payload const& payload,
                                       device_column_hit_buffers&& buffers,
                                       cuda::stream_ref stream)
{
  GQE_CUDA_TRY(cudaStreamWaitEvent(stream.get(), payload.ready, 0));
  copy_d2d(buffers.data.data(), payload.data.data(), payload.data.size(), stream);
  copy_d2d(buffers.null_mask.data(), payload.null_mask.data(), payload.null_mask.size(), stream);
  copy_d2d(buffers.offsets.data(), payload.offsets.data(), payload.offsets.size(), stream);

  std::vector<std::unique_ptr<cudf::column>> children;
  if (payload.type.id() == cudf::type_id::STRING) {
    children.push_back(std::make_unique<cudf::column>(payload.offsets_type,
                                                      payload.offsets_size,
                                                      std::move(buffers.offsets),
                                                      rmm::device_buffer{},
                                                      0));
  }
  return std::make_unique<cudf::column>(payload.type,
                                        payload.size,
                                        std::move(buffers.data),
                                        std::move(buffers.null_mask),
                                        payload.null_count,
                                        std::move(children));
}

void order_after(cuda::stream_ref waiter, cuda::stream_ref producer)
{
  cudaEvent_t event = nullptr;
  GQE_CUDA_TRY(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  auto const recorded = cudaEventRecord(event, producer.get());
  auto const waited =
    recorded == cudaSuccess ? cudaStreamWaitEvent(waiter.get(), event, 0) : recorded;
  // Destroying a recorded event is legal: the wait above already captured it.
  std::ignore = cudaEventDestroy(event);
  GQE_CUDA_TRY(waited);
}

bool is_cacheable_column(cudf::column const& column) noexcept
{
  auto const type = column.type();
  if (type.id() == cudf::type_id::STRING) {
    if (column.num_children() != 1) { return false; }
    auto const& offsets   = column.child(0);
    auto const offsets_id = offsets.type().id();
    return (offsets_id == cudf::type_id::INT32 || offsets_id == cudf::type_id::INT64) &&
           !offsets.nullable() && offsets.num_children() == 0;
  }
  return cudf::is_fixed_width(type) && column.num_children() == 0;
}

std::shared_ptr<device_column_payload> allocate_fill(std::unique_ptr<cudf::column>& column,
                                                     device_column_cache& cache)
{
  auto payload              = std::make_shared<device_column_payload>();
  payload->type             = column->type();
  payload->size             = column->size();
  payload->null_count       = column->null_count();
  std::size_t data_bytes    = 0;
  std::size_t mask_bytes    = 0;
  std::size_t offsets_bytes = 0;
  {
    // Releasing and reassembling reads the exact buffer sizes. It moves ownership only.
    auto const type       = column->type();
    auto const size       = column->size();
    auto const null_count = column->null_count();
    auto contents         = column->release();
    data_bytes            = contents.data->size();
    mask_bytes            = contents.null_mask->size();
    if (type.id() == cudf::type_id::STRING) {
      auto const& offsets   = *contents.children.at(0);
      payload->offsets_type = offsets.type();
      payload->offsets_size = offsets.size();
      offsets_bytes         = offsets.alloc_size();
    }
    column = std::make_unique<cudf::column>(type,
                                            size,
                                            std::move(*contents.data),
                                            std::move(*contents.null_mask),
                                            null_count,
                                            std::move(contents.children));
  }

  if (!cache.allocate_entry(*payload, data_bytes, mask_bytes, offsets_bytes)) { return nullptr; }
  GQE_CUDA_TRY(cudaEventCreateWithFlags(&payload->ready, cudaEventDisableTiming));
  return payload;
}

void copy_fill(cudf::column const& column,
               device_column_payload& payload,
               cuda::stream_ref stream,
               cuda::stream_ref cache_stream)
{
  order_after(cache_stream, stream);
  auto const view = column.view();
  copy_d2d(payload.data.data(), view.head(), payload.data.size(), cache_stream);
  copy_d2d(payload.null_mask.data(), view.null_mask(), payload.null_mask.size(), cache_stream);
  if (payload.type.id() == cudf::type_id::STRING) {
    copy_d2d(payload.offsets.data(), view.child(0).head(), payload.offsets.size(), cache_stream);
  }
  GQE_CUDA_TRY(cudaEventRecord(payload.ready, cache_stream.get()));
  // The source column may be freed on `stream` once the copies are done.
  GQE_CUDA_TRY(cudaStreamWaitEvent(stream.get(), payload.ready, 0));
}

}  // namespace detail

}  // namespace gqe::storage
