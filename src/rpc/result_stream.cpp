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

#include <proto/node_task_manager.pb.h>

#include <arrow/array/data.h>
#include <arrow/array/util.h>
#include <arrow/buffer.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>

#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <limits>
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

std::int64_t arrow_ipc_size(arrow::RecordBatch const& batch)
{
  // A mock stream only counts bytes.
  auto const counter = std::make_shared<arrow::io::MockOutputStream>();
  write_arrow_ipc(batch, counter);
  return counter->GetExtentBytesWritten();
}

std::string to_arrow_ipc(arrow::RecordBatch const& batch)
{
  // First pass: the exact size, without copying any data.
  auto const size = arrow_ipc_size(batch);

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
  std::function<void(std::string)> const& send,
  std::int64_t first_row)
{
  if (max_message_bytes <= 0) {
    throw std::invalid_argument("send_result_slices: max_message_bytes must be positive");
  }
  auto const ranges = result_row_ranges(num_rows, estimated_bytes, slice_bytes);
  auto const first  = std::ranges::find_if(
    ranges, [first_row](row_range const& range) { return range.begin == first_row; });
  if (first == ranges.end()) {
    throw std::invalid_argument("send_result_slices: first_row does not begin a range");
  }
  std::int64_t sent = 0;
  for (auto it = first; it != ranges.end(); ++it) {
    sent += send_range(*it, max_message_bytes, to_host, send);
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

namespace {

/// The bytes of @p bits bits (Arrow's `BytesForBits`).
constexpr std::int64_t bytes_for_bits(std::int64_t bits) { return (bits + 7) / 8; }

/// The value of the string offset at @p at, of @p width (4 or 8) bytes.
std::int64_t read_offset(std::uint8_t const* at, std::int32_t width)
{
  if (width == 8) {
    std::int64_t value = 0;
    std::memcpy(&value, at, sizeof(value));
    return value;
  }
  std::int32_t value = 0;
  std::memcpy(&value, at, sizeof(value));
  return value;
}

/// The data bytes per row of a fixed-width shared-slice type, or 0 for BOOL and strings.
std::int64_t fixed_width_bytes(arrow::DataType const& type)
{
  if (type.id() == arrow::Type::BOOL || type.id() == arrow::Type::STRING ||
      type.id() == arrow::Type::LARGE_STRING) {
    return 0;
  }
  return type.byte_width();
}

}  // namespace

std::shared_ptr<arrow::RecordBatch> make_flat_batch(std::shared_ptr<arrow::Schema> schema,
                                                    std::int64_t rows,
                                                    std::span<flat_column_layout const> columns,
                                                    flat_buffer_factory const& buffer_at)
{
  auto const buffer = [&](std::int64_t offset,
                          std::int64_t size) -> std::shared_ptr<arrow::Buffer> {
    if (offset < 0) { return nullptr; }
    return buffer_at(offset, size);
  };
  std::vector<std::shared_ptr<arrow::Array>> arrays;
  arrays.reserve(columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    auto const& layout = columns[i];
    auto const& type   = schema->field(static_cast<int>(i))->type();
    auto validity      = buffer(layout.validity, bytes_for_bits(rows));
    auto data          = buffer(layout.data, layout.data_bytes);
    std::shared_ptr<arrow::Buffer> chars;
    if (layout.offsets_width != 0) {
      // As Arrow's C-data import: the characters up to the last offset.
      auto const last =
        read_offset(data->data() + rows * layout.offsets_width, layout.offsets_width);
      if (last < 0 || last > layout.chars_bytes) {
        throw std::logic_error(
          "make_flat_batch: a STRING column's last offset exceeds its characters");
      }
      chars = buffer(layout.chars, last);
    }
    std::vector<std::shared_ptr<arrow::Buffer>> buffers{std::move(validity), std::move(data)};
    if (layout.offsets_width != 0) { buffers.push_back(std::move(chars)); }
    arrays.push_back(arrow::MakeArray(
      arrow::ArrayData::Make(type, rows, std::move(buffers), layout.null_count, /*offset=*/0)));
  }
  return arrow::RecordBatch::Make(std::move(schema), rows, std::move(arrays));
}

bool is_shared_slice_type(arrow::DataType const& type)
{
  switch (type.id()) {
    case arrow::Type::INT8:
    case arrow::Type::INT16:
    case arrow::Type::INT32:
    case arrow::Type::INT64:
    case arrow::Type::UINT8:
    case arrow::Type::UINT16:
    case arrow::Type::UINT32:
    case arrow::Type::UINT64:
    case arrow::Type::FLOAT:
    case arrow::Type::DOUBLE:
    case arrow::Type::BOOL:
    case arrow::Type::DECIMAL32:
    case arrow::Type::DECIMAL64:
    case arrow::Type::DECIMAL128:
    case arrow::Type::DATE32:
    case arrow::Type::TIMESTAMP:
    case arrow::Type::DURATION:
    case arrow::Type::STRING:
    case arrow::Type::LARGE_STRING: return true;
    default: return false;
  }
}

proto::SharedResultSlice describe_shared_slice(std::int64_t offset,
                                               std::int64_t bytes,
                                               std::int64_t rows,
                                               arrow::Schema const& schema,
                                               std::span<flat_column_layout const> columns)
{
  proto::SharedResultSlice slice;
  slice.set_offset(offset);
  slice.set_bytes(bytes);
  slice.set_num_rows(rows);
  auto serialized = arrow::ipc::SerializeSchema(schema);
  if (!serialized.ok()) {
    throw std::runtime_error(std::format("Failed to serialize a shared slice's schema: {}",
                                         serialized.status().ToString()));
  }
  auto const& schema_bytes = *serialized;
  slice.set_schema(schema_bytes->data(), static_cast<std::size_t>(schema_bytes->size()));
  for (auto const& layout : columns) {
    auto& column = *slice.add_columns();
    column.set_null_count(layout.null_count);
    column.set_validity_offset(layout.validity);
    column.set_data_offset(layout.data);
    column.set_data_bytes(layout.data_bytes);
    if (layout.offsets_width != 0) {
      column.set_chars_offset(layout.chars);
      column.set_chars_bytes(layout.chars_bytes);
    }
    column.set_offsets_width(layout.offsets_width);
  }
  return slice;
}

std::shared_ptr<arrow::RecordBatch> read_shared_slice(proto::SharedResultSlice const& slice,
                                                      std::int64_t min_offset,
                                                      std::int64_t region_bytes,
                                                      flat_buffer_factory const& buffer_at)
{
  auto const reject = [](std::string_view why) {
    throw std::runtime_error(std::format("shared result slice rejected: {}", why));
  };
  auto const begin = slice.offset();
  auto const bytes = slice.bytes();
  auto const rows  = slice.num_rows();
  if (min_offset < 0 || region_bytes < 0) { reject("negative region bounds"); }
  if (begin < min_offset) { reject("it starts before the end of the previous shared slice"); }
  if (bytes <= 0 || bytes > region_bytes || begin > region_bytes - bytes) {
    reject("it does not lie in the result region");
  }
  auto const end = begin + bytes;
  // Every column takes at least one bit per row, so rows <= 8 * bytes. That bound keeps
  // (rows + 1) * 8 and rows * 16 below from overflowing, since a region is below 2^56 bytes.
  // Strict (review r1): bytes < 2^56 gives rows < 2^59, so rows * 16 < 2^63.
  if (bytes >= (std::int64_t{1} << 56)) { reject("it is larger than any result region"); }
  if (rows <= 0 || rows > bytes * 8) {
    reject("its row count is not positive or exceeds a bit per byte");
  }
  // Whether [offset, offset + size) lies within the slice.
  auto const within = [&](std::int64_t offset, std::int64_t size) {
    return offset >= begin && size >= 0 && size <= end - offset;
  };

  auto schema_buffer =
    std::make_shared<arrow::Buffer>(reinterpret_cast<std::uint8_t const*>(slice.schema().data()),
                                    static_cast<std::int64_t>(slice.schema().size()));
  arrow::io::BufferReader schema_reader(schema_buffer);
  arrow::ipc::DictionaryMemo memo;
  auto schema_result = arrow::ipc::ReadSchema(&schema_reader, &memo);
  if (!schema_result.ok()) { reject(schema_result.status().ToString()); }
  auto schema = std::move(schema_result).ValueOrDie();
  if (slice.columns_size() == 0) { reject("it has no columns"); }
  if (schema->num_fields() != slice.columns_size()) {
    reject("its column count differs from its schema's fields");
  }

  std::vector<flat_column_layout> layouts;
  layouts.reserve(static_cast<std::size_t>(slice.columns_size()));
  for (int i = 0; i < slice.columns_size(); ++i) {
    auto const& column = slice.columns(i);
    auto const& type   = *schema->field(i)->type();
    if (!is_shared_slice_type(type)) {
      reject(std::format("column {} has type {}", i, type.ToString()));
    }
    flat_column_layout layout;
    layout.null_count    = column.null_count();
    layout.validity      = column.validity_offset();
    layout.data          = column.data_offset();
    layout.data_bytes    = column.data_bytes();
    layout.offsets_width = column.offsets_width();
    if (layout.null_count < 0 || layout.null_count > rows) {
      reject(std::format("column {} has a null count outside [0, rows]", i));
    }
    if ((layout.null_count > 0) != (layout.validity != -1)) {
      reject(std::format("column {} has a validity bitmap without NULLs or NULLs without one", i));
    }
    if (layout.validity != -1 && !within(layout.validity, bytes_for_bits(rows))) {
      reject(std::format("column {}'s validity bitmap is not within the slice", i));
    }
    bool const is_string =
      type.id() == arrow::Type::STRING || type.id() == arrow::Type::LARGE_STRING;
    std::int64_t expected_data = 0;
    if (is_string) {
      std::int32_t const width = type.id() == arrow::Type::LARGE_STRING ? 8 : 4;
      if (layout.offsets_width != width) {
        reject(std::format("column {}'s offsets width does not match its type", i));
      }
      expected_data      = (rows + 1) * width;
      layout.chars       = column.chars_offset();
      layout.chars_bytes = column.chars_bytes();
      if (!within(layout.chars, layout.chars_bytes)) {
        reject(std::format("column {}'s characters are not within the slice", i));
      }
    } else {
      if (layout.offsets_width != 0 || column.chars_offset() != 0 || column.chars_bytes() != 0) {
        reject(std::format("fixed-width column {} has string buffers", i));
      }
      expected_data =
        type.id() == arrow::Type::BOOL ? bytes_for_bits(rows) : rows * fixed_width_bytes(type);
    }
    if (layout.data_bytes != expected_data || !within(layout.data, layout.data_bytes)) {
      reject(
        std::format("column {}'s data buffer has the wrong size or is not within the slice", i));
    }
    if (is_string) {
      auto const offsets = buffer_at(layout.data, layout.data_bytes);
      if (offsets == nullptr || offsets->size() != layout.data_bytes) {
        reject(std::format("column {}'s offsets cannot be read", i));
      }
      auto const first = read_offset(offsets->data(), layout.offsets_width);
      auto const last =
        read_offset(offsets->data() + rows * layout.offsets_width, layout.offsets_width);
      if (first < 0 || first > last || last > layout.chars_bytes) {
        reject(std::format("column {}'s first or last offset is outside its characters", i));
      }
    }
    layouts.push_back(layout);
  }

  auto batch = make_flat_batch(schema, rows, layouts, buffer_at);
  if (auto const status = batch->Validate(); !status.ok()) { reject(status.ToString()); }
  return batch;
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
