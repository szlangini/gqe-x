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
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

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

namespace {

/**
 * @brief An output stream that appends to a `std::string` whose capacity holds a known size.
 *
 * The caller reserves the size once, so the stream neither grows nor copies the string, and no
 * byte is written twice: `resize` would first zero the whole string. A write past the reserved
 * size fails, which `to_arrow_ipc` reports as an error (the size comes from a first pass of the
 * same writer, so it does not happen).
 */
class fixed_string_output_stream final : public arrow::io::OutputStream {
 public:
  /// @p out must be empty, with a capacity of at least @p size bytes.
  fixed_string_output_stream(std::string* out, std::int64_t size) : _out(out), _size(size) {}

  arrow::Status Close() override
  {
    _is_closed = true;
    return arrow::Status::OK();
  }

  [[nodiscard]] bool closed() const override { return _is_closed; }

  [[nodiscard]] arrow::Result<std::int64_t> Tell() const override
  {
    return static_cast<std::int64_t>(_out->size());
  }

  arrow::Status Write(void const* data, std::int64_t nbytes) override
  {
    if (_is_closed) { return arrow::Status::IOError("The IPC output stream is closed"); }
    if (nbytes < 0 || nbytes > _size - static_cast<std::int64_t>(_out->size())) {
      return arrow::Status::IOError("The IPC output exceeds its measured size");
    }
    if (nbytes > 0) {
      // Within the reserved capacity: no reallocation, and only these bytes are written.
      _out->append(static_cast<char const*>(data), static_cast<std::size_t>(nbytes));
    }
    return arrow::Status::OK();
  }

 private:
  std::string* _out;
  std::int64_t _size;
  bool _is_closed = false;
};

/// Writes @p batch as an Arrow IPC stream (the schema, the batch, the end marker) to @p sink.
void write_arrow_ipc(arrow::RecordBatch const& batch,
                     std::shared_ptr<arrow::io::OutputStream> const& sink)
{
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
}

}  // namespace

std::string to_arrow_ipc(arrow::RecordBatch const& batch)
{
  // First pass: the exact size, without copying any data (a mock stream only counts bytes).
  auto const counter = std::make_shared<arrow::io::MockOutputStream>();
  write_arrow_ipc(batch, counter);
  auto const size = counter->GetExtentBytesWritten();

  // Second pass: the same writer on the same batch writes the same bytes, straight into the
  // string that the result message takes over. There is no growing sink and no copy of it.
  // The string is reserved, not resized: resizing would zero every byte before the writer
  // overwrites it, one more pass over the slice's memory.
  std::string ipc;
  ipc.reserve(static_cast<std::size_t>(size));
  auto const sink = std::make_shared<fixed_string_output_stream>(&ipc, size);
  write_arrow_ipc(batch, sink);
  auto const written = sink->Tell().ValueOrDie();
  if (written != size) {
    throw std::runtime_error(
      std::format("The Arrow IPC writer wrote {} bytes, {} were measured", written, size));
  }
  return ipc;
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
  // Two statements: the first half must be sent before the second (operands of `+` are unordered).
  auto const first = send_range({range.begin, middle}, max_message_bytes, to_host, send);
  return first + send_range({middle, range.end}, max_message_bytes, to_host, send);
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

pipelined_slice_sender::pipelined_slice_sender(std::function<void(std::string)> send)
  : _send(std::move(send))
{
  if (!_send) { throw std::invalid_argument("pipelined_slice_sender: no send function"); }
  _thread = std::thread([this] { run(); });
}

pipelined_slice_sender::~pipelined_slice_sender()
{
  {
    std::lock_guard guard(_mutex);
    _is_stopping = true;
  }
  _changed.notify_all();
  // A send in progress completes first; the thread never starts another one.
  if (_thread.joinable()) { _thread.join(); }
}

void pipelined_slice_sender::wait_until_idle(std::unique_lock<std::mutex>& guard)
{
  _changed.wait(guard, [this] { return !_is_busy; });
  if (_error) { std::rethrow_exception(_error); }
}

void pipelined_slice_sender::operator()(std::string slice)
{
  std::unique_lock guard(_mutex);
  wait_until_idle(guard);
  _pending = std::move(slice);
  _is_busy = true;
  guard.unlock();
  _changed.notify_all();
}

std::int64_t pipelined_slice_sender::finish()
{
  std::unique_lock guard(_mutex);
  wait_until_idle(guard);
  return _sent;
}

void pipelined_slice_sender::run()
{
  std::unique_lock guard(_mutex);
  while (true) {
    _changed.wait(guard, [this] { return _is_busy || _is_stopping; });
    // The destructor stops the thread when the producer failed. A slice handed over but not yet
    // started is then dropped, since the query fails and the node manager discards its slices.
    if (_is_stopping) { return; }
    auto slice = std::move(_pending);
    _pending   = std::string{};
    guard.unlock();
    std::exception_ptr error;
    try {
      _send(std::move(slice));
    } catch (...) {
      error = std::current_exception();
    }
    guard.lock();
    if (error) {
      _error = error;
    } else {
      ++_sent;
    }
    _is_busy = false;
    _changed.notify_all();
    if (_error) { return; }  // No slice after a failed one.
  }
}

result_slice_pipeline::result_slice_pipeline(std::function<void(std::string)> send,
                                             std::int64_t start_after_bytes,
                                             std::int64_t max_pipelined_bytes)
  : _send(std::move(send)),
    _start_after_bytes(start_after_bytes),
    _max_pipelined_bytes(max_pipelined_bytes)
{
  if (!_send) { throw std::invalid_argument("result_slice_pipeline: no send function"); }
  if (_start_after_bytes < 0) {
    throw std::invalid_argument("result_slice_pipeline: start_after_bytes must not be negative");
  }
}

void result_slice_pipeline::operator()(std::string slice)
{
  auto const bytes = static_cast<std::int64_t>(slice.size());
  if (_handed_bytes >= _start_after_bytes && bytes <= _max_pipelined_bytes) {
    if (!_sender.has_value()) { _sender.emplace(_send); }
    (*_sender)(std::move(slice));
  } else {
    // Sent on this thread, after every earlier slice (order), so the sender holds nothing then.
    if (_sender.has_value()) { _sent_by_sender = _sender->finish(); }
    _send(std::move(slice));
    ++_sent_here;
  }
  _handed_bytes += bytes;
}

std::int64_t result_slice_pipeline::finish()
{
  if (_sender.has_value()) { _sent_by_sender = _sender->finish(); }
  return _sent_here + _sent_by_sender;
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
