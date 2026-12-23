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

/** @brief Pins and fill windows the calling thread holds, see `begin_thread_hold`. */
thread_local std::uint32_t thread_hold_depth = 0;

}  // namespace

void device_column_cache::begin_thread_hold() noexcept { ++thread_hold_depth; }

void device_column_cache::end_thread_hold() noexcept
{
  if (thread_hold_depth > 0) { --thread_hold_depth; }
}

bool device_column_cache::thread_holds() noexcept { return thread_hold_depth > 0; }

device_column_payload::~device_column_payload()
{
  // The buffers free themselves on the cache stream, after every copy that read them.
  if (ready != nullptr) { std::ignore = cudaEventDestroy(ready); }
}

std::uint64_t device_column_payload::bytes() const noexcept
{
  return data.size() + null_mask.size() + offsets.size();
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

device_column_cache::device_column_cache(
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream)
  : _upstream(std::move(upstream)), _stream(rmm::cuda_stream::flags::non_blocking)
{
}

device_column_cache::~device_column_cache()
{
  release(_index.clear(detail::column_cache_evict_reason::scope_end));
  // Freed buffers are stream ordered on the cache stream. Let that work finish before the stream
  // goes away.
  std::ignore = cudaStreamSynchronize(_stream.value());
}

void device_column_cache::begin_execution(std::optional<utility::uuid> scope,
                                          optimization_parameters const& params,
                                          std::optional<std::size_t> pool_bytes)
{
  std::optional<detail::column_cache_uuid> scope_bytes;
  if (scope.has_value()) { scope_bytes = detail::to_column_cache_uuid(*scope); }

  std::uint64_t budget = params.device_column_cache_bytes;
  // The cache shares the fixed query pool with the query. Keeping it to half the pool leaves
  // room for fragmentation, and yielding (see `yield_for_allocation`) keeps queries whole.
  if (pool_bytes.has_value()) { budget = std::min<std::uint64_t>(budget, *pool_bytes / 2); }
  detail::column_cache_limits const limits{
    .is_enabled      = params.use_device_column_cache,
    .budget_bytes    = budget,
    .max_entry_bytes = std::min<std::uint64_t>(params.device_column_cache_max_entry_bytes, budget),
    // Fill a column on its second read in the request: a scan that runs once pays nothing.
    .fill_on_read = 2};
  release(_index.begin_execution(scope_bytes, limits));
}

void device_column_cache::end_execution(bool is_final) noexcept
{
  try {
    release(_index.end_execution(is_final));
  } catch (std::exception const& error) {
    GQE_LOG_ERROR("Failed to end a device column cache execution: {}", error.what());
  } catch (...) {
    GQE_LOG_ERROR("Failed to end a device column cache execution: unknown error");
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

bool device_column_cache::yield_for_allocation(std::size_t bytes) noexcept
{
  try {
    // A thread that holds pins only takes unpinned entries: waiting could wait for itself. Other
    // threads wait for pins and fill windows to end, which their holders do without waiting.
    auto eviction = _index.evict_for_allocation(!thread_holds());
    if (!eviction.has_value()) { return false; }
    GQE_LOG_DEBUG("Device column cache yields entry {} to a failed allocation of {} bytes",
                  eviction->entry_id,
                  bytes);
    detail::column_cache_evictions evictions;
    evictions.push_back(std::move(*eviction));
    release(std::move(evictions));
    return true;
  } catch (...) {
    return false;
  }
}

bool device_column_cache::on_allocation_failure(std::size_t bytes, void* cache) noexcept
{
  if (cache == nullptr) { return false; }
  return static_cast<device_column_cache*>(cache)->yield_for_allocation(bytes);
}

void device_column_cache::release(detail::column_cache_evictions evictions) noexcept
{
  for (auto& eviction : evictions) {
    if (utility::evidence_enabled()) {
      auto const entry = std::to_string(eviction.entry_id);
      utility::evidence_mark("cache_evict", entry, detail::to_string(eviction.reason));
    }
    eviction.payload.reset();
  }
}

detail::column_cache_statistics device_column_cache::statistics() const
{
  return _index.statistics();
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

  while (true) {
    try {
      payload->data      = rmm::device_buffer(data_bytes, cache.stream(), cache.upstream());
      payload->null_mask = rmm::device_buffer(mask_bytes, cache.stream(), cache.upstream());
      payload->offsets   = rmm::device_buffer(offsets_bytes, cache.stream(), cache.upstream());
      break;
    } catch (std::bad_alloc const&) {
      payload->data      = rmm::device_buffer{};
      payload->null_mask = rmm::device_buffer{};
      payload->offsets   = rmm::device_buffer{};
      // Never wait here: the caller holds a fill window.
      auto eviction = cache.index().evict_for_allocation(false);
      if (!eviction.has_value()) { return nullptr; }
      column_cache_evictions evictions;
      evictions.push_back(std::move(*eviction));
      cache.release(std::move(evictions));
    }
  }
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
