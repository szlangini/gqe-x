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
 * @file UC08 E2: a task manager's result travels as slices (gqe/rpc/result_stream.hpp). The rows
 * of the slices, in order, are exactly the result's rows; a slice over the message bound is halved;
 * one row over it fails loudly; a result without rows is one slice without rows. The exact-size IPC
 * encoding writes the bytes of one writer pass, and the pipelined sender keeps the slice order and
 * rethrows a failed send. CPU only.
 */

#include <gqe/rpc/result_stream.hpp>

#include <gtest/gtest.h>

#include <proto/node_task_manager.pb.h>

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe::rpc {
namespace {

/// A batch of @p rows rows: an INT64 key (0, 1, ...) and a STRING of @p width characters per row,
/// every fifth row NULL.
std::shared_ptr<arrow::RecordBatch> make_batch(std::int64_t rows, int width)
{
  arrow::Int64Builder keys;
  arrow::StringBuilder text;
  for (std::int64_t i = 0; i < rows; ++i) {
    EXPECT_TRUE(keys.Append(i).ok());
    if (i % 5 == 4) {
      EXPECT_TRUE(text.AppendNull().ok());
    } else {
      EXPECT_TRUE(text.Append(std::string(static_cast<std::size_t>(width), 'a' + i % 26)).ok());
    }
  }
  auto const schema = arrow::schema(
    {arrow::field("column_0", arrow::int64()), arrow::field("column_1", arrow::utf8())});
  return arrow::RecordBatch::Make(
    schema, rows, {keys.Finish().ValueOrDie(), text.Finish().ValueOrDie()});
}

/// Sends @p batch as slices and returns the decoded slices.
struct sent_slices {
  std::int64_t count = 0;
  std::vector<std::string> ipc;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
};

sent_slices send(std::shared_ptr<arrow::RecordBatch> const& batch,
                 std::int64_t slice_bytes,
                 std::int64_t max_message_bytes)
{
  sent_slices sent;
  // The estimate a task manager would make: the batch's buffer bytes.
  std::int64_t bytes = 0;
  for (auto const& column : batch->columns()) {
    for (auto const& buffer : column->data()->buffers) {
      if (buffer != nullptr) { bytes += buffer->size(); }
    }
  }
  sent.count = send_result_slices(
    batch->num_rows(),
    bytes,
    slice_bytes,
    max_message_bytes,
    [&](row_range range) { return batch->Slice(range.begin, range.end - range.begin); },
    [&](std::string ipc) {
      sent.ipc.push_back(ipc);
      for (auto& part : read_result_slice(std::move(ipc))) {
        sent.batches.push_back(std::move(part));
      }
    });
  return sent;
}

/// The rows of @p batches, concatenated, equal @p expected's.
void expect_same_rows(std::vector<std::shared_ptr<arrow::RecordBatch>> const& batches,
                      arrow::RecordBatch const& expected)
{
  auto const table = arrow::Table::FromRecordBatches(expected.schema(), batches).ValueOrDie();
  auto const combined = table->CombineChunksToBatch().ValueOrDie();
  EXPECT_TRUE(combined->Equals(expected))
    << combined->ToString() << "\nvs\n"
    << expected.ToString();
}

// ----- result_row_ranges -----

TEST(ResultRowRanges, NoRowsIsOneEmptyRange)
{
  EXPECT_EQ(result_row_ranges(0, 0, 1024), (std::vector<row_range>{{0, 0}}));
}

TEST(ResultRowRanges, CoversTheRowsExactlyAtTheAverageRowSize)
{
  // 10 rows of 10 bytes each, 25-byte slices: 2 rows per range (rounded down), 5 ranges.
  EXPECT_EQ(result_row_ranges(10, 100, 25),
            (std::vector<row_range>{{0, 2}, {2, 4}, {4, 6}, {6, 8}, {8, 10}}));
  // 7 rows, 3 rows per range: the last range has the remainder.
  EXPECT_EQ(result_row_ranges(7, 70, 30), (std::vector<row_range>{{0, 3}, {3, 6}, {6, 7}}));
}

TEST(ResultRowRanges, ASmallResultIsOneRange)
{
  EXPECT_EQ(result_row_ranges(10, 100, 100), (std::vector<row_range>{{0, 10}}));
  EXPECT_EQ(result_row_ranges(10, 100, std::int64_t{1} << 40), (std::vector<row_range>{{0, 10}}));
}

TEST(ResultRowRanges, AtLeastOneRowPerRange)
{
  auto const ranges = result_row_ranges(4, 4000, 1);
  EXPECT_EQ(ranges, (std::vector<row_range>{{0, 1}, {1, 2}, {2, 3}, {3, 4}}));
  // Rows without bytes (an estimate of zero) still advance.
  EXPECT_EQ(result_row_ranges(3, 0, 1), (std::vector<row_range>{{0, 1}, {1, 2}, {2, 3}}));
}

TEST(ResultRowRanges, LargeResultsDoNotOverflow)
{
  // uc08_train's scale: 28 million rows of 77 columns, about 17 GiB, in 64 MiB slices.
  std::int64_t const rows  = 28'000'000;
  std::int64_t const bytes = std::int64_t{17} << 30;
  auto const ranges        = result_row_ranges(rows, bytes, default_task_result_slice_bytes);
  ASSERT_FALSE(ranges.empty());
  EXPECT_EQ(ranges.front().begin, 0);
  EXPECT_EQ(ranges.back().end, rows);
  EXPECT_GE(ranges.size(), 272U);  // 17 GiB / 64 MiB
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    ASSERT_EQ(ranges[i].begin, ranges[i - 1].end);
  }
  // Bytes near the int64 bound.
  auto const huge = result_row_ranges(3, std::int64_t{1} << 62, 1);
  EXPECT_EQ(huge.size(), 3U);
}

TEST(ResultRowRanges, RejectsInvalidArguments)
{
  EXPECT_THROW(std::ignore = result_row_ranges(-1, 0, 1), std::invalid_argument);
  EXPECT_THROW(std::ignore = result_row_ranges(1, -1, 1), std::invalid_argument);
  EXPECT_THROW(std::ignore = result_row_ranges(1, 1, 0), std::invalid_argument);
}

// ----- send_result_slices -----

TEST(SendResultSlices, SeveralSlicesHoldExactlyTheRowsInOrder)
{
  auto const batch = make_batch(1000, 7);
  auto const sent  = send(batch, /*slice_bytes=*/1024, max_result_message_bytes);
  EXPECT_GT(sent.count, 5);
  EXPECT_EQ(sent.count, static_cast<std::int64_t>(sent.ipc.size()));
  EXPECT_EQ(sent.batches.size(), sent.ipc.size());  // One batch per slice.
  expect_same_rows(sent.batches, *batch);
}

TEST(SendResultSlices, OneSliceIfTheResultFits)
{
  auto const batch = make_batch(100, 3);
  auto const sent  = send(batch, default_task_result_slice_bytes, max_result_message_bytes);
  EXPECT_EQ(sent.count, 1);
  expect_same_rows(sent.batches, *batch);
}

TEST(SendResultSlices, AResultWithoutRowsIsOneSliceWithItsSchema)
{
  auto const batch = make_batch(0, 3);
  auto const sent  = send(batch, 1024, max_result_message_bytes);
  ASSERT_EQ(sent.count, 1);
  ASSERT_EQ(sent.batches.size(), 1U);
  EXPECT_EQ(sent.batches[0]->num_rows(), 0);
  EXPECT_TRUE(sent.batches[0]->schema()->Equals(*batch->schema()));
}

TEST(SendResultSlices, HalvesASliceOverTheMessageBound)
{
  // One range by size (a huge slice target), but each message holds only about 2 KiB: the range is
  // halved until every serialized slice fits.
  auto const batch          = make_batch(200, 40);
  std::int64_t const bound  = 2048;
  auto const sent           = send(batch, std::int64_t{1} << 40, bound);
  EXPECT_GT(sent.count, 2);
  for (auto const& ipc : sent.ipc) {
    EXPECT_LE(static_cast<std::int64_t>(ipc.size()), bound);
  }
  expect_same_rows(sent.batches, *batch);
}

TEST(SendResultSlices, ARowOverTheMessageBoundFailsLoudly)
{
  auto const batch = make_batch(4, 4096);
  try {
    std::ignore = send(batch, 1024, /*max_message_bytes=*/1024);
    FAIL() << "expected a failure";
  } catch (std::runtime_error const& error) {
    EXPECT_NE(std::string(error.what()).find("more than one result message holds"),
              std::string::npos)
      << error.what();
  }
}

TEST(SendResultSlices, RejectsAHostCopyWithOtherRows)
{
  auto const batch = make_batch(10, 3);
  EXPECT_THROW(std::ignore = send_result_slices(
                 10,
                 100,
                 1 << 20,
                 max_result_message_bytes,
                 [&](row_range) { return batch->Slice(0, 3); },
                 [](std::string) {}),
               std::runtime_error);
}

TEST(SendResultSlices, PropagatesAFailedSend)
{
  auto const batch = make_batch(100, 3);
  int calls        = 0;
  EXPECT_THROW(std::ignore = send_result_slices(
                 100,
                 1000,
                 100,
                 max_result_message_bytes,
                 [&](row_range range) {
                   return batch->Slice(range.begin, range.end - range.begin);
                 },
                 [&](std::string) {
                   if (++calls == 2) { throw std::runtime_error("the node manager left"); }
                 }),
               std::runtime_error);
  EXPECT_EQ(calls, 2);  // No slice after the failed one.
}

// ----- read_result_slice -----

TEST(ReadResultSlice, ReadsEveryBatchOfTheStream)
{
  // Design review F4b: the node manager reads all batches, not only the first.
  auto const first  = make_batch(3, 2);
  auto const second = make_batch(4, 2);
  auto sink         = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer       = arrow::ipc::MakeStreamWriter(sink, first->schema()).ValueOrDie();
  ASSERT_TRUE(writer->WriteRecordBatch(*first).ok());
  ASSERT_TRUE(writer->WriteRecordBatch(*second).ok());
  ASSERT_TRUE(writer->Close().ok());
  auto const batches = read_result_slice(sink->Finish().ValueOrDie()->ToString());
  ASSERT_EQ(batches.size(), 2U);
  EXPECT_TRUE(batches[0]->Equals(*first));
  EXPECT_TRUE(batches[1]->Equals(*second));
}

TEST(ReadResultSlice, RoundTripsOneBatch)
{
  auto const batch   = make_batch(17, 5);
  auto const batches = read_result_slice(to_arrow_ipc(*batch));
  ASSERT_EQ(batches.size(), 1U);
  EXPECT_TRUE(batches[0]->Equals(*batch));
}

TEST(ReadResultSlice, RejectsBytesThatAreNotArrowIpc)
{
  EXPECT_THROW(std::ignore = read_result_slice("not arrow ipc"), std::runtime_error);
}

// ----- to_arrow_ipc -----

/// @p batch written by one stream-writer pass into a growing buffer (the reference encoding).
std::string one_pass_ipc(arrow::RecordBatch const& batch)
{
  auto sink   = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer = arrow::ipc::MakeStreamWriter(sink, batch.schema()).ValueOrDie();
  EXPECT_TRUE(writer->WriteRecordBatch(batch).ok());
  EXPECT_TRUE(writer->Close().ok());
  return sink->Finish().ValueOrDie()->ToString();
}

// The exact-size encoding writes the bytes of a single pass, for whole and sliced batches (a
// slice rebases its string offsets and shifts its validity bits) and for a batch without rows.
TEST(ToArrowIpc, WritesTheBytesOfOnePass)
{
  auto const batch = make_batch(1000, 7);
  for (auto const& part : {batch,
                           batch->Slice(0, 1),
                           batch->Slice(3, 500),
                           batch->Slice(999, 1),
                           batch->Slice(13, 0),
                           make_batch(0, 1)}) {
    auto const ipc = to_arrow_ipc(*part);
    EXPECT_EQ(ipc, one_pass_ipc(*part)) << part->num_rows() << " rows";
    auto const decoded = read_result_slice(ipc);
    ASSERT_EQ(decoded.size(), 1U);
    EXPECT_TRUE(decoded[0]->Equals(*part));
  }
}

// ----- pipelined_slice_sender -----

// Slices arrive in hand-over order, on the sender thread, and each hand-over returns only after the
// previous slice was sent (so at most two serialized slices exist).
TEST(PipelinedSliceSender, SendsInOrderOnItsThreadOneAtATime)
{
  constexpr int count = 50;
  std::mutex mutex;
  std::vector<std::string> received;
  std::atomic<int> completed{0};
  std::atomic<bool> on_caller_thread{false};
  auto const caller = std::this_thread::get_id();
  pipelined_slice_sender sender([&](std::string slice) {
    if (std::this_thread::get_id() == caller) { on_caller_thread = true; }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    {
      std::lock_guard guard(mutex);
      received.push_back(std::move(slice));
    }
    ++completed;
  });
  for (int i = 0; i < count; ++i) {
    sender(std::to_string(i));
    EXPECT_GE(completed.load(), i)
      << "slice " << i << " was handed over before slice " << i - 1 << " was sent";
  }
  EXPECT_EQ(sender.finish(), count);
  EXPECT_FALSE(on_caller_thread.load());
  std::lock_guard guard(mutex);
  ASSERT_EQ(received.size(), static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    EXPECT_EQ(received[i], std::to_string(i));
  }
}

// A failed send is rethrown to the producer, and no slice is sent after it.
TEST(PipelinedSliceSender, RethrowsAFailedSendAndSendsNoMore)
{
  std::atomic<int> calls{0};
  pipelined_slice_sender sender([&](std::string) {
    if (++calls == 2) { throw std::runtime_error("the node manager left"); }
  });
  sender("0");
  sender("1");  // Fails on the sender thread.
  EXPECT_THROW(sender("2"), std::runtime_error);
  EXPECT_THROW(std::ignore = sender.finish(), std::runtime_error);
  EXPECT_EQ(calls.load(), 2);
}

TEST(PipelinedSliceSender, FinishRethrowsTheLastSendsFailure)
{
  pipelined_slice_sender sender([](std::string) { throw std::runtime_error("cancelled"); });
  sender("0");
  EXPECT_THROW(std::ignore = sender.finish(), std::runtime_error);
}

// A producer that fails destroys the sender while a send is in progress: the destructor waits for
// that send and joins, and no other slice is sent.
TEST(PipelinedSliceSender, DestructorJoinsAfterAProducerFailure)
{
  std::atomic<int> calls{0};
  std::atomic<bool> release{false};
  {
    std::optional<pipelined_slice_sender> sender;
    sender.emplace([&](std::string) {
      ++calls;
      while (!release.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });
    (*sender)("0");
    while (calls.load() == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::thread releaser([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      release = true;
    });
    sender.reset();
    releaser.join();
  }
  EXPECT_EQ(calls.load(), 1);
}

TEST(PipelinedSliceSender, NothingHandedOverFinishesAtOnce)
{
  pipelined_slice_sender sender([](std::string) { FAIL() << "nothing was handed over"; });
  EXPECT_EQ(sender.finish(), 0);
  EXPECT_THROW(pipelined_slice_sender{nullptr}, std::invalid_argument);
}

// ----- result_slice_pipeline -----

// Slices go to the sender only after `start_after_bytes` were handed over, and never one over
// `max_pipelined_bytes` (sent on the calling thread after the sender is idle). Order is kept.
TEST(ResultSlicePipeline, PipelinesOnlyAfterEnoughBytesAndOnlySmallSlices)
{
  auto const caller = std::this_thread::get_id();
  std::mutex mutex;
  std::vector<std::pair<std::string, bool>> received;  // (slice, on the calling thread)
  result_slice_pipeline pipeline(
    [&](std::string slice) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      std::lock_guard guard(mutex);
      received.emplace_back(std::move(slice), std::this_thread::get_id() == caller);
    },
    /*start_after_bytes=*/10,
    /*max_pipelined_bytes=*/8);
  std::vector<std::string> const sent{
    "a000", "b000", "c000", "d000", "e000", std::string(9, 'f'), "g000", "h000"};
  for (auto const& slice : sent) {
    pipeline(slice);
  }
  EXPECT_EQ(pipeline.finish(), static_cast<std::int64_t>(sent.size()));
  std::lock_guard guard(mutex);
  ASSERT_EQ(received.size(), sent.size());
  for (std::size_t i = 0; i < sent.size(); ++i) {
    EXPECT_EQ(received[i].first, sent[i]);
    // 0..2 before 10 bytes were handed over; 5 is over the bound.
    bool const on_caller = i < 3 || i == 5;
    EXPECT_EQ(received[i].second, on_caller) << "slice " << i;
  }
}

TEST(ResultSlicePipeline, RethrowsAFailedPipelinedSend)
{
  std::atomic<int> calls{0};
  result_slice_pipeline pipeline(
    [&](std::string) {
      if (++calls == 3) { throw std::runtime_error("cancelled"); }
    },
    0,
    100);
  pipeline("0");
  pipeline("1");
  pipeline("2");  // Fails on the sender thread.
  EXPECT_THROW(pipeline("3"), std::runtime_error);
  EXPECT_THROW(std::ignore = pipeline.finish(), std::runtime_error);
  EXPECT_EQ(calls.load(), 3);
  EXPECT_THROW((result_slice_pipeline{nullptr, 0, 1}), std::invalid_argument);
  EXPECT_THROW((result_slice_pipeline{[](std::string) {}, -1, 1}), std::invalid_argument);
}

TEST(TaskResultSliceBytes, DefaultsTo64MiB)
{
  // The ctest entry runs without the test hook (GQE_TEST_TASK_RESULT_SLICE_BYTES).
  EXPECT_EQ(task_result_slice_bytes(), std::int64_t{64} << 20);
  EXPECT_LT(max_result_message_bytes, std::int64_t{2} << 30);
}

}  // namespace
// ----- CP7 result path v3: shared slices -----

namespace {

constexpr std::int64_t bits_bytes(std::int64_t bits) { return (bits + 7) / 8; }

/// A host stand-in for a result region: 64-byte aligned, filled with a marker byte.
struct region_storage {
  explicit region_storage(std::int64_t bytes)
    : data(static_cast<std::byte*>(
        ::operator new(static_cast<std::size_t>(bytes), std::align_val_t{64}))),
      size(bytes)
  {
    std::memset(data, 0xCD, static_cast<std::size_t>(bytes));
  }
  ~region_storage() { ::operator delete(data, std::align_val_t{64}); }
  region_storage(region_storage const&)            = delete;
  region_storage& operator=(region_storage const&) = delete;

  [[nodiscard]] flat_buffer_factory buffers() const
  {
    return [this](std::int64_t offset, std::int64_t bytes) {
      return std::make_shared<arrow::Buffer>(reinterpret_cast<std::uint8_t const*>(data) + offset,
                                             bytes);
    };
  }

  std::byte* data;
  std::int64_t size;
};

/**
 * Lays @p batch out at byte @p at of @p region as the task manager's `pinned_result_slice` does
 * (each buffer at a 64-byte boundary: validity only with NULLs, the values, a string's offsets
 * and its characters up to the last offset) and returns its descriptor.
 */
gqe::proto::SharedResultSlice lay_out(arrow::RecordBatch const& batch,
                                      region_storage& region,
                                      std::int64_t at)
{
  std::int64_t total = 0;
  auto const place   = [&](void const* source, std::int64_t bytes) {
    auto const offset = total;
    total += (bytes + 63) / 64 * 64;
    EXPECT_LE(at + total, region.size);
    if (bytes > 0) {
      std::memcpy(region.data + at + offset, source, static_cast<std::size_t>(bytes));
    }
    return at + offset;
  };
  auto const rows = batch.num_rows();
  std::vector<flat_column_layout> columns;
  for (int i = 0; i < batch.num_columns(); ++i) {
    auto const& data = *batch.column(i)->data();
    EXPECT_EQ(data.offset, 0);
    flat_column_layout layout;
    layout.null_count = data.GetNullCount();
    if (layout.null_count > 0) {
      layout.validity = place(data.buffers[0]->data(), bits_bytes(rows));
    }
    auto const id = data.type->id();
    if (id == arrow::Type::STRING || id == arrow::Type::LARGE_STRING) {
      layout.offsets_width = id == arrow::Type::LARGE_STRING ? 8 : 4;
      layout.data_bytes    = (rows + 1) * layout.offsets_width;
      layout.data          = place(data.buffers[1]->data(), layout.data_bytes);
      std::int64_t last    = 0;
      auto const* end      = data.buffers[1]->data() + rows * layout.offsets_width;
      if (layout.offsets_width == 8) {
        std::memcpy(&last, end, 8);
      } else {
        std::int32_t value = 0;
        std::memcpy(&value, end, 4);
        last = value;
      }
      layout.chars_bytes = last;
      layout.chars =
        place(data.buffers[2] != nullptr ? data.buffers[2]->data() : nullptr, layout.chars_bytes);
    } else if (id == arrow::Type::BOOL) {
      layout.data_bytes = bits_bytes(rows);
      layout.data       = place(data.buffers[1]->data(), layout.data_bytes);
    } else {
      layout.data_bytes = rows * data.type->byte_width();
      layout.data       = place(data.buffers[1]->data(), layout.data_bytes);
    }
    columns.push_back(layout);
  }
  return describe_shared_slice(
    at, std::max<std::int64_t>(total, 1), rows, *batch.schema(), columns);
}

/// A fixed-width array of @p type with deterministic values; every @p null_every-th row NULL
/// (0: none, 1: all).
std::shared_ptr<arrow::Array> fixed_array(std::shared_ptr<arrow::DataType> type,
                                          std::int64_t rows,
                                          int null_every)
{
  auto const width = type->id() == arrow::Type::BOOL ? 0 : type->byte_width();
  auto const bytes = type->id() == arrow::Type::BOOL ? bits_bytes(rows) : rows * width;
  auto values      = arrow::AllocateBuffer(bytes).ValueOrDie();
  for (std::int64_t b = 0; b < bytes; ++b) {
    values->mutable_data()[b] = static_cast<std::uint8_t>((b * 131 + 7) & 0xFF);
  }
  std::shared_ptr<arrow::Buffer> validity;
  std::int64_t nulls = 0;
  if (null_every > 0) {
    auto bitmap = arrow::AllocateBuffer(bits_bytes(rows)).ValueOrDie();
    std::memset(bitmap->mutable_data(), 0, static_cast<std::size_t>(bits_bytes(rows)));
    for (std::int64_t r = 0; r < rows; ++r) {
      if (r % null_every == null_every - 1) {
        ++nulls;
      } else {
        arrow::bit_util::SetBit(bitmap->mutable_data(), r);
      }
    }
    validity = std::move(bitmap);
  }
  return arrow::MakeArray(
    arrow::ArrayData::Make(std::move(type), rows, {std::move(validity), std::move(values)}, nulls));
}

/// A string array of @p rows rows: empty strings, bytes over 0x7F, NULLs every @p null_every-th.
template <typename Builder>
std::shared_ptr<arrow::Array> string_array(std::int64_t rows, int null_every)
{
  Builder builder;
  for (std::int64_t r = 0; r < rows; ++r) {
    if (null_every > 0 && r % null_every == null_every - 1) {
      EXPECT_TRUE(builder.AppendNull().ok());
    } else if (r % 3 == 0) {
      EXPECT_TRUE(builder.Append("").ok());
    } else {
      std::string value(static_cast<std::size_t>(r % 11), static_cast<char>(0x80 + r % 0x7F));
      value += "x";
      EXPECT_TRUE(builder.Append(value).ok());
    }
  }
  return builder.Finish().ValueOrDie();
}

/// A batch of every flat type a task manager's result can have.
std::shared_ptr<arrow::RecordBatch> every_flat_type(std::int64_t rows)
{
  std::vector<std::shared_ptr<arrow::DataType>> const fixed{
    arrow::int8(),
    arrow::int16(),
    arrow::int32(),
    arrow::int64(),
    arrow::uint8(),
    arrow::uint16(),
    arrow::uint32(),
    arrow::uint64(),
    arrow::float32(),
    arrow::float64(),
    arrow::boolean(),
    arrow::decimal32(9, 2),
    arrow::decimal64(18, 3),
    arrow::decimal128(38, 4),
    arrow::date32(),
    arrow::timestamp(arrow::TimeUnit::SECOND),
    arrow::timestamp(arrow::TimeUnit::MILLI),
    arrow::timestamp(arrow::TimeUnit::MICRO),
    arrow::timestamp(arrow::TimeUnit::NANO),
    arrow::duration(arrow::TimeUnit::SECOND),
    arrow::duration(arrow::TimeUnit::MILLI),
    arrow::duration(arrow::TimeUnit::MICRO),
    arrow::duration(arrow::TimeUnit::NANO)};
  arrow::FieldVector fields;
  arrow::ArrayVector arrays;
  for (std::size_t i = 0; i < fixed.size(); ++i) {
    fields.push_back(arrow::field(std::format("column_{}", fields.size()), fixed[i]));
    arrays.push_back(fixed_array(fixed[i], rows, static_cast<int>(i % 4)));  // none, all, 1/2, 1/3
  }
  fields.push_back(arrow::field(std::format("column_{}", fields.size()), arrow::utf8()));
  arrays.push_back(string_array<arrow::StringBuilder>(rows, 5));
  fields.push_back(arrow::field(std::format("column_{}", fields.size()), arrow::large_utf8()));
  arrays.push_back(string_array<arrow::LargeStringBuilder>(rows, 0));
  fields.push_back(arrow::field(std::format("column_{}", fields.size()), arrow::utf8()));
  arrays.push_back(string_array<arrow::StringBuilder>(rows, 1));  // all NULL
  return arrow::RecordBatch::Make(arrow::schema(fields), rows, arrays);
}

std::shared_ptr<arrow::Buffer> serialized(arrow::RecordBatch const& batch)
{
  return arrow::ipc::SerializeRecordBatch(batch, arrow::ipc::IpcWriteOptions::Defaults())
    .ValueOrDie();
}

/// The batch that the IPC round trip of @p batch gives, as the node manager decoded it before.
std::shared_ptr<arrow::RecordBatch> ipc_round_trip(arrow::RecordBatch const& batch)
{
  auto batches = read_result_slice(to_arrow_ipc(batch));
  EXPECT_EQ(batches.size(), 1U);
  return batches.front();
}

void expect_same_buffers(arrow::RecordBatch const& shared, arrow::RecordBatch const& ipc)
{
  ASSERT_EQ(shared.num_columns(), ipc.num_columns());
  for (int i = 0; i < shared.num_columns(); ++i) {
    auto const& a = shared.column(i)->data()->buffers;
    auto const& b = ipc.column(i)->data()->buffers;
    ASSERT_EQ(a.size(), b.size()) << "column " << i;
    for (std::size_t k = 0; k < a.size(); ++k) {
      ASSERT_EQ(a[k] == nullptr, b[k] == nullptr) << "column " << i << " buffer " << k;
      if (a[k] != nullptr) {
        EXPECT_EQ(a[k]->size(), b[k]->size()) << "column " << i << " buffer " << k;
      }
    }
    EXPECT_EQ(shared.column(i)->null_count(), ipc.column(i)->null_count()) << "column " << i;
  }
}

}  // namespace

// The node manager's batch over the region equals the IPC round trip of the same rows, buffer by
// buffer, and its Arrow IPC encoding (what Flight writes to the client) is byte-identical.
TEST(SharedSlice, ByteIdenticalToIpcRoundTrip)
{
  region_storage region(std::int64_t{4} << 20);
  std::int64_t at = 0;
  for (std::int64_t const rows : {1, 7, 8, 9, 1000}) {
    SCOPED_TRACE(std::format("rows {}", rows));
    auto const batch      = every_flat_type(rows);
    auto const descriptor = lay_out(*batch, region, at);
    auto const shared     = read_shared_slice(descriptor, at, region.size, region.buffers());
    auto const ipc        = ipc_round_trip(*batch);
    ASSERT_TRUE(shared->schema()->Equals(*ipc->schema(), /*check_metadata=*/true));
    EXPECT_TRUE(shared->Equals(*ipc, /*check_metadata=*/true));
    expect_same_buffers(*shared, *ipc);
    EXPECT_TRUE(serialized(*shared)->Equals(*serialized(*ipc)));
    // The next slice of the stream starts after this one.
    at = (descriptor.offset() + descriptor.bytes() + 63) / 64 * 64;
  }
}

// Fail closed: every malformed descriptor is rejected before a batch is built.
TEST(SharedSlice, RejectsMalformedDescriptors)
{
  region_storage region(std::int64_t{1} << 20);
  auto const batch = every_flat_type(100);
  auto const valid = lay_out(*batch, region, 4096);
  ASSERT_NO_THROW(std::ignore = read_shared_slice(valid, 4096, region.size, region.buffers()));

  auto const rejects = [&](std::string const& what,
                           std::function<void(gqe::proto::SharedResultSlice&)> const& change,
                           std::int64_t min_offset = 4096) {
    auto slice = valid;
    change(slice);
    EXPECT_THROW(std::ignore = read_shared_slice(slice, min_offset, region.size, region.buffers()),
                 std::runtime_error)
      << what;
  };
  // Where the slice lies.
  rejects("before the previous slice's end", [](auto&) {}, 4097);
  rejects("beyond the region", [&](auto& s) { s.set_offset(region.size - s.bytes() + 64); });
  rejects("no bytes", [](auto& s) { s.set_bytes(0); });
  rejects("negative bytes", [](auto& s) { s.set_bytes(-64); });
  rejects("an overflowing extent",
          [](auto& s) { s.set_bytes(std::numeric_limits<std::int64_t>::max()); });
  rejects("no rows", [](auto& s) { s.set_num_rows(0); });
  rejects("more rows than bits", [](auto& s) { s.set_num_rows(s.bytes() * 8 + 1); });
  // The schema.
  rejects("an unreadable schema", [](auto& s) { s.set_schema("not a schema"); });
  rejects("a column too few", [](auto& s) { s.mutable_columns()->RemoveLast(); });
  rejects("no columns", [](auto& s) { s.clear_columns(); });
  rejects("an unsupported type", [](auto& s) {
    auto const schema = arrow::schema({arrow::field("column_0", arrow::list(arrow::int32()))});
    auto bytes        = arrow::ipc::SerializeSchema(*schema).ValueOrDie();
    s.set_schema(bytes->ToString());
    auto const first = s.columns(0);
    s.clear_columns();
    *s.add_columns() = first;
  });
  // Column 0 is INT8 without NULLs, column 2 INT32 with NULLs every other row, column 3 INT64
  // (800 data bytes) with NULLs every third row (see `every_flat_type`).
  rejects("a short data buffer", [](auto& s) { s.mutable_columns(3)->set_data_bytes(799); });
  rejects("a long data buffer", [](auto& s) { s.mutable_columns(3)->set_data_bytes(808); });
  rejects("data outside the slice", [](auto& s) { s.mutable_columns(3)->set_data_offset(0); });
  rejects("data past the slice",
          [](auto& s) { s.mutable_columns(3)->set_data_offset(s.offset() + s.bytes() - 64); });
  rejects("a validity bitmap without NULLs", [&](auto& s) {
    s.mutable_columns(0)->set_validity_offset(s.columns(2).validity_offset());
  });
  rejects("NULLs without a bitmap", [](auto& s) { s.mutable_columns(2)->set_validity_offset(-1); });
  rejects("more NULLs than rows", [](auto& s) { s.mutable_columns(2)->set_null_count(101); });
  rejects("a negative null count", [](auto& s) { s.mutable_columns(2)->set_null_count(-1); });
  rejects("a bitmap outside the slice",
          [](auto& s) { s.mutable_columns(2)->set_validity_offset(0); });
  rejects("string buffers on a fixed-width column",
          [](auto& s) { s.mutable_columns(3)->set_chars_bytes(8); });
  rejects("an offsets width on a fixed-width column",
          [](auto& s) { s.mutable_columns(3)->set_offsets_width(4); });
  // The string columns follow the 23 fixed-width ones: 23 is utf8, 24 large_utf8.
  rejects("a wrong offsets width", [](auto& s) { s.mutable_columns(23)->set_offsets_width(8); });
  rejects("characters shorter than the last offset",
          [](auto& s) { s.mutable_columns(24)->set_chars_bytes(s.columns(24).chars_bytes() - 1); });
  rejects("characters outside the slice",
          [](auto& s) { s.mutable_columns(24)->set_chars_offset(0); });
  rejects("offsets of the wrong length",
          [](auto& s) { s.mutable_columns(23)->set_data_bytes(s.columns(23).data_bytes() + 4); });

  // A last offset beyond the characters, written into the region itself.
  {
    auto slice              = valid;
    auto const& strings     = slice.columns(23);
    auto* const last_offset = region.data + strings.data_offset() + 100 * 4;
    std::int32_t original   = 0;
    std::memcpy(&original, last_offset, 4);
    std::int32_t const beyond = static_cast<std::int32_t>(strings.chars_bytes()) + 1;
    std::memcpy(last_offset, &beyond, 4);
    EXPECT_THROW(std::ignore = read_shared_slice(slice, 4096, region.size, region.buffers()),
                 std::runtime_error);
    std::memcpy(last_offset, &original, 4);
  }
  ASSERT_NO_THROW(std::ignore = read_shared_slice(valid, 4096, region.size, region.buffers()));
}

// `pinned_result_slice::finish` and the node manager build their batches with one function; it
// exposes a string column's characters up to its last offset and rejects one beyond them.
TEST(SharedSlice, MakeFlatBatchRejectsLastOffsetBeyondCharacters)
{
  region_storage region(4096);
  std::int32_t const offsets[] = {0, 2, 5};
  std::memcpy(region.data, offsets, sizeof(offsets));
  std::memcpy(region.data + 64, "abcde", 5);
  auto const schema = arrow::schema({arrow::field("column_0", arrow::utf8())});
  flat_column_layout layout{.null_count    = 0,
                            .validity      = -1,
                            .data          = 0,
                            .data_bytes    = 12,
                            .chars         = 64,
                            .chars_bytes   = 8,
                            .offsets_width = 4};
  auto const batch = make_flat_batch(schema, 2, std::span(&layout, 1), region.buffers());
  ASSERT_TRUE(batch->Validate().ok());
  EXPECT_EQ(batch->column(0)->data()->buffers[2]->size(), 5);
  layout.chars_bytes = 4;
  EXPECT_THROW(std::ignore = make_flat_batch(schema, 2, std::span(&layout, 1), region.buffers()),
               std::logic_error);
}

}  // namespace gqe::rpc
