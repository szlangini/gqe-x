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

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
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
}  // namespace gqe::rpc
