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

#include <gqe/rpc/result_stream.hpp>

#include <arrow/buffer.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string_view>

namespace gqe::rpc {

std::int64_t task_result_slice_bytes()
{
  static std::int64_t const bytes = [] {
    auto const* text = std::getenv("GQE_TEST_TASK_RESULT_SLICE_BYTES");
    if (text == nullptr) { return default_task_result_slice_bytes; }
    std::string_view const value(text);
    std::int64_t parsed     = 0;
    auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size() || parsed <= 0) {
      return default_task_result_slice_bytes;
    }
    return parsed;
  }();
  return bytes;
}

std::vector<row_range> result_row_ranges(std::int64_t num_rows,
                                         std::int64_t estimated_bytes,
                                         std::int64_t slice_bytes)
{
  if (num_rows < 0 || estimated_bytes < 0) {
    throw std::invalid_argument("result_row_ranges: negative rows or bytes");
  }
  if (slice_bytes <= 0) {
    throw std::invalid_argument("result_row_ranges: slice_bytes must be positive");
  }
  if (num_rows == 0) { return {{0, 0}}; }
  // Rows per range at the average row size (in double: rows * bytes can exceed 2^63).
  auto const average_row = std::max(1.0, static_cast<double>(estimated_bytes) / num_rows);
  auto const per_range   = static_cast<std::int64_t>(
    std::clamp(static_cast<double>(slice_bytes) / average_row, 1.0, static_cast<double>(num_rows)));
  std::vector<row_range> ranges;
  ranges.reserve(static_cast<std::size_t>((num_rows + per_range - 1) / per_range));
  for (std::int64_t begin = 0; begin < num_rows; begin += per_range) {
    ranges.push_back({begin, std::min(num_rows, begin + per_range)});
  }
  return ranges;
}

std::string to_arrow_ipc(arrow::RecordBatch const& batch)
{
  auto sink = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer_result = arrow::ipc::MakeStreamWriter(sink, batch.schema());
  if (!writer_result.ok()) {
    throw std::runtime_error(
      std::format("Failed to open the Arrow IPC writer: {}", writer_result.status().ToString()));
  }
  auto writer = std::move(writer_result).ValueOrDie();
  auto status = writer->WriteRecordBatch(batch);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to write Arrow IPC: {}", status.ToString()));
  }
  status = writer->Close();
  if (!status.ok()) {
    throw std::runtime_error(
      std::format("Failed to close Arrow IPC writer: {}", status.ToString()));
  }
  auto buffer = sink->Finish().ValueOrDie();
  return std::string(reinterpret_cast<char const*>(buffer->data()), buffer->size());
}

namespace {

using host_copy = std::function<std::shared_ptr<arrow::RecordBatch>(row_range)>;

/// Sends the rows @p range, halved until each serialized part fits @p max_message_bytes.
std::int64_t send_range(row_range range,
                        std::int64_t max_message_bytes,
                        host_copy const& to_host,
                        std::function<void(std::string)> const& send)
{
  auto ipc = [&] {
    auto const batch = to_host(range);
    if (batch == nullptr || batch->num_rows() != range.end - range.begin) {
      throw std::runtime_error(
        std::format("The host copy of result rows [{}, {}) has {} rows",
                    range.begin,
                    range.end,
                    batch == nullptr ? -1 : batch->num_rows()));
    }
    return to_arrow_ipc(*batch);
  }();
  if (static_cast<std::int64_t>(ipc.size()) <= max_message_bytes) {
    send(std::move(ipc));
    return 1;
  }
  auto const rows = range.end - range.begin;
  if (rows <= 1) {
    throw std::runtime_error(
      std::format("A result row needs {} bytes in Arrow IPC, more than one result message holds "
                  "({} bytes)",
                  ipc.size(),
                  max_message_bytes));
  }
  ipc.clear();
  ipc.shrink_to_fit();
  auto const middle = range.begin + rows / 2;
  return send_range({range.begin, middle}, max_message_bytes, to_host, send) +
         send_range({middle, range.end}, max_message_bytes, to_host, send);
}

}  // namespace

std::int64_t send_result_slices(
  std::int64_t num_rows,
  std::int64_t estimated_bytes,
  std::int64_t slice_bytes,
  std::int64_t max_message_bytes,
  std::function<std::shared_ptr<arrow::RecordBatch>(row_range)> const& to_host,
  std::function<void(std::string)> const& send)
{
  if (max_message_bytes <= 0) {
    throw std::invalid_argument("send_result_slices: max_message_bytes must be positive");
  }
  std::int64_t sent = 0;
  for (auto const range : result_row_ranges(num_rows, estimated_bytes, slice_bytes)) {
    sent += send_range(range, max_message_bytes, to_host, send);
  }
  return sent;
}

std::vector<std::shared_ptr<arrow::RecordBatch>> read_result_slice(std::string ipc)
{
  auto buffer = arrow::Buffer::FromString(std::move(ipc));
  auto reader_result =
    arrow::ipc::RecordBatchStreamReader::Open(std::make_shared<arrow::io::BufferReader>(buffer));
  if (!reader_result.ok()) {
    throw std::runtime_error(std::format("Failed to open a result slice: {}",
                                         reader_result.status().ToString()));
  }
  auto reader = std::move(reader_result).ValueOrDie();
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    auto const status = reader->ReadNext(&batch);
    if (!status.ok()) {
      throw std::runtime_error(std::format("Failed to read a result slice: {}", status.ToString()));
    }
    if (batch == nullptr) { break; }
    batches.push_back(std::move(batch));
  }
  return batches;
}

}  // namespace gqe::rpc
