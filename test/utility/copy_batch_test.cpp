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

#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/pinned_batch_arrays.hpp>

#include <gtest/gtest.h>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gqe::utility {
namespace {

/**
 * @brief One batch of `num_requests` copies from a source to a destination buffer.
 *
 * Request `i` copies `1 + (i * 7 + seed) % 13` bytes. The destination ranges are in reverse
 * request order, so a request that used another request's pointers or size would land in the
 * wrong place. The expected destination is computed on the host.
 */
class batch_fixture {
 public:
  batch_fixture(size_t num_requests, std::uint8_t seed, bool host_source, cuda::stream_ref stream)
  {
    std::vector<size_t> sizes(num_requests);
    size_t total = 0;
    for (size_t i = 0; i < num_requests; ++i) {
      sizes[i] = 1 + (i * 7 + seed) % 13;
      total += sizes[i];
    }
    _source.resize(total);
    for (size_t b = 0; b < total; ++b) {
      _source[b] = static_cast<std::byte>((b * 31 + seed) & 0xff);
    }

    std::byte const* src_base{};
    if (host_source) {
      void* pinned{};
      GQE_CUDA_TRY(cudaMallocHost(&pinned, total));
      _pinned_source.reset(static_cast<std::byte*>(pinned));
      std::copy(_source.begin(), _source.end(), _pinned_source.get());
      src_base = _pinned_source.get();
    } else {
      _device_source = std::make_unique<rmm::device_buffer>(total, stream);
      GQE_CUDA_TRY(cudaMemcpyAsync(
        _device_source->data(), _source.data(), total, cudaMemcpyHostToDevice, stream.get()));
      stream.sync();
      src_base = static_cast<std::byte const*>(_device_source->data());
    }
    _destination = std::make_unique<rmm::device_buffer>(total, stream);
    GQE_CUDA_TRY(cudaMemsetAsync(_destination->data(), 0, total, stream.get()));
    stream.sync();

    _expected.resize(total);
    auto* dst_base    = static_cast<std::byte*>(_destination->data());
    size_t src_offset = 0;
    size_t dst_offset = total;
    for (size_t i = 0; i < num_requests; ++i) {
      dst_offset -= sizes[i];
      _batch.add(dst_base + dst_offset, src_base + src_offset, sizes[i]);
      std::copy_n(_source.begin() + src_offset, sizes[i], _expected.begin() + dst_offset);
      src_offset += sizes[i];
    }
  }

  [[nodiscard]] copy_batch const& batch() const { return _batch; }

  /// The destination bytes, read back after the batch ran.
  [[nodiscard]] std::vector<std::byte> destination(cuda::stream_ref stream) const
  {
    std::vector<std::byte> out(_expected.size());
    GQE_CUDA_TRY(cudaMemcpyAsync(
      out.data(), _destination->data(), out.size(), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    return out;
  }

  [[nodiscard]] std::vector<std::byte> const& expected() const { return _expected; }

 private:
  struct pinned_deleter {
    void operator()(std::byte* ptr) const noexcept { static_cast<void>(cudaFreeHost(ptr)); }
  };

  std::vector<std::byte> _source;
  std::unique_ptr<std::byte, pinned_deleter> _pinned_source;
  std::unique_ptr<rmm::device_buffer> _device_source;
  std::unique_ptr<rmm::device_buffer> _destination;
  std::vector<std::byte> _expected;
  copy_batch _batch;
};

class CopyBatchTest : public ::testing::Test {
 protected:
  rmm::cuda_set_device_raii device_guard_{rmm::cuda_device_id{0}};
  rmm::cuda_stream stream_;
};

TEST_F(CopyBatchTest, EmptyBatchIsANoOp)
{
  copy_batch batch;
  EXPECT_NO_THROW(batch.execute(stream_));
}

/**
 * Consecutive batches of growing and shrinking size, across the pool's minimum capacity, from
 * device and from pinned host sources. Each batch reuses or grows the pinned arrays of the batches
 * before it, and must still copy exactly its own requests.
 */
TEST_F(CopyBatchTest, ConsecutiveBatchesCopyExactly)
{
  std::uint8_t seed = 0;
  for (size_t const num_requests :
       std::initializer_list<size_t>{1, 3, 4095, 4096, 4097, 10000, 2, 20000, 5}) {
    for (bool const host_source : {false, true}) {
      batch_fixture fixture(num_requests, ++seed, host_source, stream_);
      fixture.batch().execute(stream_);
      EXPECT_EQ(fixture.destination(stream_), fixture.expected())
        << num_requests << " requests, host_source=" << host_source;
    }
  }
}

/**
 * Dummy copies repeat the requests against the same buffers, so the result is unchanged.
 */
TEST_F(CopyBatchTest, DummyCopyMultiplierKeepsResult)
{
  for (double const multiplier : {1.0, 1.5, 2.0, 3.25}) {
    batch_fixture fixture(777, 42, false, stream_);
    fixture.batch().execute(stream_, multiplier);
    EXPECT_EQ(fixture.destination(stream_), fixture.expected()) << "multiplier=" << multiplier;
  }
}

/**
 * A multiplier below one is rejected, and the next batch still works.
 */
TEST_F(CopyBatchTest, InvalidMultiplierThrowsAndLaterBatchesWork)
{
  batch_fixture rejected(10, 1, false, stream_);
  EXPECT_THROW(rejected.batch().execute(stream_, 0.5), std::invalid_argument);

  batch_fixture fixture(10, 2, false, stream_);
  fixture.batch().execute(stream_);
  EXPECT_EQ(fixture.destination(stream_), fixture.expected());
}

/**
 * A call that fails before it submits a copy returns its arrays: the next acquisition gets the
 * same buffer and the pool does not grow.
 */
TEST_F(CopyBatchTest, LeaseReturnsArraysOnFailureBeforeSubmission)
{
  detail::pinned_batch_array_pool pool;
  void** first{};
  try {
    detail::pinned_batch_arrays_lease lease(pool, 10);
    first = lease.arrays().dst_ptrs;
    throw std::runtime_error("failure before submission");
  } catch (std::runtime_error const&) {
  }
  EXPECT_EQ(pool.free_count(), 1);

  detail::pinned_batch_arrays_lease again(pool, 10);
  EXPECT_EQ(again.arrays().dst_ptrs, first);
  EXPECT_EQ(pool.free_count(), 0);
}

/**
 * A call that fails after it submitted a copy cannot show that the copy finished, so its arrays
 * are never handed out again.
 */
TEST_F(CopyBatchTest, LeaseKeepsArraysOnFailureAfterSubmission)
{
  detail::pinned_batch_array_pool pool;
  void** first{};
  try {
    detail::pinned_batch_arrays_lease lease(pool, 10);
    first = lease.arrays().dst_ptrs;
    lease.mark_submitted();
    throw std::runtime_error("failure after submission");
  } catch (std::runtime_error const&) {
  }
  EXPECT_EQ(pool.free_count(), 0);

  detail::pinned_batch_arrays_lease next(pool, 10);
  EXPECT_NE(next.arrays().dst_ptrs, first);
}

/**
 * A synchronized call returns its arrays exactly once, and the smallest fitting buffer is reused.
 */
TEST_F(CopyBatchTest, LeaseReturnsArraysOnceAfterSync)
{
  detail::pinned_batch_array_pool pool;
  void** small{};
  void** large{};
  {
    detail::pinned_batch_arrays_lease small_lease(pool, 1);
    detail::pinned_batch_arrays_lease large_lease(pool, 5000);
    small = small_lease.arrays().dst_ptrs;
    large = large_lease.arrays().dst_ptrs;
    EXPECT_EQ(small_lease.arrays().capacity, detail::pinned_batch_array_pool::min_capacity);
    EXPECT_EQ(large_lease.arrays().capacity, 2 * detail::pinned_batch_array_pool::min_capacity);
    small_lease.mark_submitted();
    large_lease.mark_submitted();
    small_lease.release_after_sync();
    large_lease.release_after_sync();
    large_lease.release_after_sync();
  }
  EXPECT_EQ(pool.free_count(), 2);

  detail::pinned_batch_arrays_lease reuse(pool, 100);
  EXPECT_EQ(reuse.arrays().dst_ptrs, small);
  detail::pinned_batch_arrays_lease reuse_large(pool, 4097);
  EXPECT_EQ(reuse_large.arrays().dst_ptrs, large);
}

/**
 * Concurrent batches on separate streams. A pinned array handed to two callers at once, or
 * reused while a batched copy still reads it, shows up as a wrong destination.
 */
TEST_F(CopyBatchTest, ConcurrentBatchesOnSeparateStreamsCopyExactly)
{
  constexpr int num_threads    = 8;
  constexpr int num_iterations = 40;
  std::vector<int> failures(num_threads, 0);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([t, &failures] {
      rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{0}};
      rmm::cuda_stream stream;
      for (int it = 0; it < num_iterations; ++it) {
        // Vary the size per thread and iteration, across the minimum pool capacity.
        auto const num_requests = static_cast<size_t>(1 + (t * 977 + it * 1543) % 9000);
        auto const seed         = static_cast<std::uint8_t>(t * num_iterations + it);
        batch_fixture fixture(num_requests, seed, (it % 2) == 1, stream);
        fixture.batch().execute(stream);
        if (fixture.destination(stream) != fixture.expected()) { ++failures[t]; }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (int t = 0; t < num_threads; ++t) {
    EXPECT_EQ(failures[t], 0) << "thread " << t;
  }
}

}  // namespace
}  // namespace gqe::utility
