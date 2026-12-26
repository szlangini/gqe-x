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

#include "in_memory_common.hpp"
#include "lightweight_decode.hpp"

#include <gqe/storage/lightweight_column.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gqe::storage {

namespace {

/// How the encoder compares values of `type`.
[[nodiscard]] lwc::value_kind kind_of(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::BOOL8: return lwc::value_kind::unsigned_integer;
    case cudf::type_id::FLOAT32: return lwc::value_kind::float32;
    case cudf::type_id::FLOAT64: return lwc::value_kind::float64;
    default: return lwc::value_kind::signed_integer;
  }
}

/// Copy `bytes` from the device (or any CUDA-known memory) at `source` into a host vector.
template <typename T>
[[nodiscard]] std::vector<T> to_host(void const* source, std::size_t count, cuda::stream_ref stream)
{
  std::vector<T> host(count);
  if (count > 0) {
    GQE_CUDA_TRY(cudaMemcpyAsync(
      host.data(), source, count * sizeof(T), cudaMemcpyDefault, stream.get()));
  }
  stream.sync();
  return host;
}

/// Allocate `target` from `mr` and copy `bytes` host bytes into it.
void store(buffer& target,
           void const* source,
           std::size_t bytes,
           cuda::stream_ref stream,
           rmm::device_async_resource_ref mr)
{
  if (bytes == 0) { return; }
  target.allocate(bytes, stream, mr);
  GQE_CUDA_TRY(
    cudaMemcpyAsync(target.data(), source, bytes, cudaMemcpyDefault, stream.get()));
}

}  // namespace

bool lightweight_supported_type(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::BOOL8:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_DAYS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::STRING: return true;
    default: return false;
  }
}

lightweight_column_storage::lightweight_column_storage(cudf::column_view const& source,
                                                       cudf::size_type partition_size,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
  : _type(source.type()),
    _size(source.size()),
    _null_count(source.null_count()),
    _partition_size(static_cast<std::uint64_t>(partition_size))
{
  GQE_EXPECTS(lightweight_supported_type(_type),
              "lightweight_column_storage: unsupported column type",
              std::invalid_argument);
  GQE_EXPECTS(partition_size > 0,
              "lightweight_column_storage: the partition size must be positive",
              std::invalid_argument);
  auto const rows = static_cast<std::uint64_t>(_size);

  lwc::encoded_column encoded;
  if (_type.id() == cudf::type_id::STRING) {
    if (rows > 0) {
      cudf::strings_column_view const strings{source};
      auto const offsets    = strings.offsets();
      bool const offsets64  = offsets.type().id() == cudf::type_id::INT64;
      auto const width      = offsets64 ? 8 : 4;
      auto const* first     = static_cast<std::byte const*>(offsets.head()) +
                          static_cast<std::size_t>(offsets.offset() + strings.offset()) * width;
      std::vector<std::int64_t> host_offsets(rows + 1);
      if (offsets64) {
        host_offsets = to_host<std::int64_t>(first, rows + 1, stream);
      } else {
        auto const narrow = to_host<std::int32_t>(first, rows + 1, stream);
        std::copy(narrow.begin(), narrow.end(), host_offsets.begin());
      }
      auto const base = host_offsets.front();
      for (auto& offset : host_offsets) {
        offset -= base;
      }
      auto const chars = to_host<std::byte>(
        static_cast<std::byte const*>(static_cast<void const*>(strings.chars_begin(stream))) + base,
        static_cast<std::size_t>(host_offsets.back()),
        stream);
      encoded = lwc::encode_strings(
        chars.data(), host_offsets.data(), true, rows, _partition_size);
      _plain_offsets_bytes = (rows + 1) * static_cast<std::uint64_t>(width);
    }
    _chars_bytes = encoded.chars_bytes;
    _plain_bytes = _chars_bytes + _plain_offsets_bytes;
  } else {
    auto const width  = static_cast<unsigned>(cudf::size_of(_type));
    auto const values = to_host<std::byte>(
      static_cast<std::byte const*>(source.head()) + static_cast<std::size_t>(source.offset()) * width,
      rows * width,
      stream);
    encoded      = lwc::encode_fixed(values.data(), rows, width, kind_of(_type), _partition_size);
    _plain_bytes = rows * width;
  }
  _num_partitions = encoded.headers.size();
  _scheme_counts  = encoded.scheme_counts;
  if (encoded.verify_fallbacks > 0) {
    GQE_LOG_WARN("lightweight_column_storage: {} partitions did not round-trip and stay plain",
                 encoded.verify_fallbacks);
  }

  try {
    store(_directory,
          encoded.headers.data(),
          encoded.headers.size() * sizeof(lwc::partition_header),
          stream,
          mr);
    store(_payload, encoded.payload.data(), encoded.payload.size(), stream, mr);
    if (_null_count > 0) {
      // The mask of the column's own rows, shifted to start at row 0.
      auto const mask = cudf::copy_bitmask(source, stream);
      store(_null_mask, mask.data(), mask.size(), stream, mr);
      stream.sync();
    }
    stream.sync();
  } catch (...) {
    try {
      stream.sync();
      deallocate(stream, mr);
    } catch (...) {
    }
    throw;
  }
}

void lightweight_column_storage::deallocate(cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  if (!_directory.empty()) { _directory.deallocate(stream, mr); }
  if (!_payload.empty()) { _payload.deallocate(stream, mr); }
  if (!_null_mask.empty()) { _null_mask.deallocate(stream, mr); }
}

template <class StorageHandle>
column_compression_statistics basic_lightweight_column<StorageHandle>::get_compression_stats() const
{
  auto const& s         = storage();
  auto const compressed = static_cast<int64_t>(s.directory_bytes() + s.payload_bytes());
  bool const smaller    = compressed < static_cast<int64_t>(s.plain_bytes());
  if (s.type().id() == cudf::type_id::STRING) {
    // The encoded strings are one payload: it is reported against the characters, the offsets as
    // not stored.
    string_compression_statistics stats;
    stats.offsets_stats.uncompressed_size = static_cast<int64_t>(s.plain_offsets_bytes());
    stats.offsets_stats.compressed_size   = 0;
    stats.chars_stats.uncompressed_size   = static_cast<int64_t>(s.chars_bytes());
    stats.chars_stats.compressed_size     = compressed;
    stats.chars_stats.primary_compressed_size           = compressed;
    stats.chars_stats.num_compressed_row_groups         = smaller ? 1 : 0;
    stats.chars_stats.num_primary_compressed_row_groups = smaller ? 1 : 0;
    return stats;
  }
  fixed_width_compression_statistics stats;
  stats.uncompressed_size                 = static_cast<int64_t>(s.plain_bytes());
  stats.compressed_size                   = compressed;
  stats.primary_compressed_size           = compressed;
  stats.num_compressed_row_groups         = smaller ? 1 : 0;
  stats.num_primary_compressed_row_groups = smaller ? 1 : 0;
  return stats;
}

template class basic_lightweight_column<local_storage_handle<lightweight_column_storage>>;
template class basic_lightweight_column<shared_storage_handle<lightweight_column_storage>>;

// ----- Output column builder -----

namespace {

/// Bytes rounded up to whole 64-bit words.
[[nodiscard]] std::uint64_t align8(std::uint64_t bytes) noexcept { return (bytes + 7) / 8 * 8; }

/// The offset value `i` of contiguous host offsets.
[[nodiscard]] std::int64_t host_offset(void const* offsets, bool offsets64, std::uint64_t i)
{
  return offsets64 ? static_cast<std::int64_t const*>(offsets)[i]
                   : static_cast<std::int64_t>(static_cast<std::int32_t const*>(offsets)[i]);
}

/// Null rows of the selected partitions, from the zone map.
[[nodiscard]] cudf::size_type selected_nulls(pruning_results_t const& pruning_results,
                                             cudf::size_type column_idx)
{
  cudf::size_type nulls = 0;
  for (auto const& [row_group, result] : pruning_results) {
    for (auto const& partition : result.consolidated_partitions()) {
      nulls += partition.null_counts[column_idx];
    }
  }
  return nulls;
}

}  // namespace

void lightweight_output_column_builder::plan(cuda::stream_ref)
{
  if (_planned) { return; }
  _planned             = true;
  bool const is_string = _cudf_type.id() == cudf::type_id::STRING;
  // The offsets child of a strings column holds `rows + 1` entries, a cuDF size as well.
  GQE_EXPECTS(!is_string || _num_rows < static_cast<std::uint64_t>(
                                          std::numeric_limits<cudf::size_type>::max()),
              "lightweight_output_column_builder: too many rows for a strings column",
              std::overflow_error);
  auto const width     = is_string ? 0 : static_cast<std::uint64_t>(cudf::size_of(_cudf_type));
  std::uint64_t out_row  = 0;
  std::uint64_t out_char = 0;
  for (auto const& [row_group, result] : *_pruning_results) {
    auto const& column = row_group->get_column(_column_idx);
    for (auto const& partition : result.consolidated_partitions()) {
      auto const start = static_cast<std::uint64_t>(partition.start);
      auto const end   = static_cast<std::uint64_t>(partition.end);
      if (end <= start) { continue; }
      if (column.layout() == column_layout::contiguous) {
        auto const view = dynamic_cast<contiguous_column_interface const&>(column).view();
        range r;
        r.contiguous = true;
        r.row_begin  = start;
        r.rows       = end - start;
        r.out_row    = out_row;
        if (is_string) {
          cudf::strings_column_view const strings{view};
          auto const offsets       = strings.offsets();
          r.contiguous_offsets64   = offsets.type().id() == cudf::type_id::INT64;
          auto const offset_width  = r.contiguous_offsets64 ? 8 : 4;
          r.contiguous_offsets     = static_cast<std::byte const*>(offsets.head()) +
                                 static_cast<std::size_t>(offsets.offset() + strings.offset() +
                                                          static_cast<cudf::size_type>(start)) *
                                   offset_width;
          auto const first = host_offset(r.contiguous_offsets, r.contiguous_offsets64, 0);
          auto const last  = host_offset(r.contiguous_offsets, r.contiguous_offsets64, r.rows);
          r.chars          = static_cast<std::uint64_t>(last - first);
          r.host_payload   = reinterpret_cast<std::byte const*>(strings.chars_begin(cudf::get_default_stream())) +
                           first;
          // The offsets are staged and read as a 32- or 64-bit "packed" stream (lengths only).
          r.header.scheme_id = static_cast<std::uint8_t>(lwc::scheme::s_for);
          r.header.bit_width = static_cast<std::uint8_t>(r.contiguous_offsets64 ? 64 : 32);
          r.header.num_rows  = static_cast<std::uint32_t>(r.rows);
          r.row_begin        = 0;
          r.staged           = true;
          r.staged_at        = _staged;
          _staged += align8((r.rows + 1) * offset_width);
          r.out_char = out_char;
          out_char += r.chars;
          _direct += r.chars;
        } else {
          r.host_payload = static_cast<std::byte const*>(view.head()) +
                           static_cast<std::size_t>(view.offset()) * width + start * width;
          _direct += r.rows * width;
        }
        _decoded += r.rows * width;
        out_row += r.rows;
        _ranges.push_back(r);
        continue;
      }
      GQE_EXPECTS(column.layout() == column_layout::lightweight,
                  "lightweight_output_column_builder: unsupported row-group layout",
                  std::logic_error);
      auto const& storage = dynamic_cast<lightweight_column_interface const&>(column).storage();
      auto const psize    = storage.partition_size();
      for (auto p = start / psize; p * psize < end && p < storage.num_partitions(); ++p) {
        auto const& h      = storage.headers()[p];
        auto const p_start = p * psize;
        auto const b       = std::max(start, p_start) - p_start;
        auto const e       = std::min<std::uint64_t>(end, p_start + h.num_rows) - p_start;
        if (e <= b) { continue; }
        range r;
        r.header       = h;
        r.host_payload = storage.payload() + h.payload_offset;
        r.row_begin    = b;
        r.rows         = e - b;
        r.out_row      = out_row;
        ++_parts;
        ++_schemes[h.scheme_id];
        if (is_string) {
          bool const whole = b == 0 && e == h.num_rows;
          if (h.kind() == lwc::scheme::s_for) {
            auto const* words = reinterpret_cast<std::uint64_t const*>(r.host_payload);
            auto const first  = lwc::unpack(words, b, h.bit_width);
            auto const last   = lwc::unpack(words, e, h.bit_width);
            r.chars           = last - first;
            r.staged          = true;
            r.staged_at       = _staged;
            _staged += lwc::staged_bytes(h);
            _encoded += lwc::staged_bytes(h);
            _direct += r.chars;
          } else {
            if (whole) {
              r.chars = h.chars_bytes;
            } else {
              for (auto row = b; row < e; ++row) {
                r.chars += lwc::string_length(h, r.host_payload, row);
              }
            }
            r.staged    = true;
            r.staged_at = _staged;
            _staged += lwc::staged_bytes(h);
            _encoded += lwc::staged_bytes(h);
          }
          r.out_char = out_char;
          out_char += r.chars;
        } else if (h.kind() == lwc::scheme::plain) {
          _direct += r.rows * width;
        } else {
          r.staged    = true;
          r.staged_at = _staged;
          _staged += lwc::staged_bytes(h);
          _encoded += lwc::staged_bytes(h);
        }
        _decoded += r.rows * width;
        out_row += r.rows;
        _ranges.push_back(r);
      }
    }
  }
  GQE_EXPECTS(out_row == _num_rows,
              "lightweight_output_column_builder: the selected partitions do not cover the "
              "pruned rows",
              std::logic_error);
  if (is_string) {
    _chars = out_char;
    if (_num_rows > 0) {
      _offsets64 = static_cast<std::int64_t>(_chars) >= cudf::strings::get_offset64_threshold();
      GQE_EXPECTS(!_offsets64 || cudf::strings::is_large_strings_enabled(),
                  "lightweight_output_column_builder: size of output exceeds the column size limit",
                  std::overflow_error);
      _decoded += (_num_rows + 1) * (_offsets64 ? 8 : 4) + _chars;
    }
  }
}

bool lightweight_output_column_builder::launches_decode() const noexcept
{
  if (_cudf_type.id() == cudf::type_id::STRING) { return _num_rows > 0; }
  return std::ranges::any_of(_ranges, [](range const& r) { return r.staged; });
}

void lightweight_output_column_builder::submit_materialization_requests(
  utility::copy_batch& c_batch,
  decompression_batch&,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  plan(stream);
  _allocation_stream   = stream;
  bool const is_string = _cudf_type.id() == cudf::type_id::STRING;
  if (is_string && _num_rows == 0) { return; }
  auto const width = is_string ? 0 : static_cast<std::uint64_t>(cudf::size_of(_cudf_type));
  if (_staged > 0) { _staging = rmm::device_buffer(_staged, stream, mr); }
  auto* staging = static_cast<std::byte*>(_staging.data());
  c_batch.reserve(c_batch.size() + 2 * _ranges.size());
  if (is_string) {
    _offsets      = rmm::device_buffer((_num_rows + 1) * (_offsets64 ? 8 : 4), stream, mr);
    _chars_buffer = rmm::device_buffer(_chars, stream, mr);
    auto* chars   = static_cast<std::byte*>(_chars_buffer.data());
    for (auto const& r : _ranges) {
      if (r.contiguous) {
        auto const offset_width = r.contiguous_offsets64 ? 8 : 4;
        c_batch.add(staging + r.staged_at,
                    static_cast<std::byte const*>(r.contiguous_offsets),
                    (r.rows + 1) * offset_width);
        if (r.chars > 0) { c_batch.add(chars + r.out_char, r.host_payload, r.chars); }
        continue;
      }
      if (lwc::staged_bytes(r.header) > 0) {
        c_batch.add(staging + r.staged_at, r.host_payload, lwc::staged_bytes(r.header));
      }
      if (r.header.kind() == lwc::scheme::s_for && r.chars > 0) {
        auto const* words = reinterpret_cast<std::uint64_t const*>(r.host_payload);
        auto const first  = lwc::unpack(words, r.row_begin, r.header.bit_width);
        c_batch.add(chars + r.out_char, r.host_payload + r.header.section1 + first, r.chars);
      }
    }
    return;
  }
  _values      = rmm::device_buffer(_num_rows * width, stream, mr);
  auto* values = static_cast<std::byte*>(_values.data());
  for (auto const& r : _ranges) {
    if (r.contiguous) {
      c_batch.add(values + r.out_row * width, r.host_payload, r.rows * width);
    } else if (r.staged) {
      if (lwc::staged_bytes(r.header) > 0) {
        c_batch.add(staging + r.staged_at, r.host_payload, lwc::staged_bytes(r.header));
      }
    } else {
      c_batch.add(values + r.out_row * width, r.host_payload + r.row_begin * width, r.rows * width);
    }
  }
}

utility::evidence_payload lightweight_output_column_builder::evidence_copy_payload(
  std::uint64_t queued_bytes) const noexcept
{
  utility::evidence_payload payload;
  if (_cudf_type.id() == cudf::type_id::STRING) {
    std::uint64_t contiguous_offsets = 0;
    for (auto const& r : _ranges) {
      if (r.contiguous) { contiguous_offsets += (r.rows + 1) * (r.contiguous_offsets64 ? 8 : 4); }
    }
    payload.offsets = contiguous_offsets;
    payload.chars   = _direct;
    payload.encoded = _encoded;
  } else {
    payload.values  = _direct;
    payload.encoded = _encoded;
  }
  if (payload.total() != queued_bytes) { utility::evidence_record_loss(); }
  return payload;
}

void lightweight_output_column_builder::set_evidence_position(std::size_t position) noexcept
{
  _evidence_position = position;
}

std::uint64_t lightweight_output_column_builder::evidence_op_count() const noexcept
{
  return (launches_decode() ? 1 : 0) + (selected_nulls(*_pruning_results, _column_idx) > 0 ? 1 : 0);
}

namespace {

/// Opt-in evidence: `lwc_decode` for one builder.
void mark_decode(std::size_t position,
                 std::uint64_t rows,
                 std::uint64_t parts,
                 std::uint64_t encoded,
                 std::uint64_t direct,
                 std::uint64_t decoded,
                 std::array<std::uint64_t, lwc::num_schemes> const& schemes) noexcept
{
  if (!utility::evidence_enabled()) { return; }
  try {
    std::string list;
    for (std::size_t s = 0; s < lwc::num_schemes; ++s) {
      if (schemes[s] == 0) { continue; }
      if (!list.empty()) { list += ','; }
      list += lwc::scheme_name(static_cast<lwc::scheme>(s));
      list += '=';
      list += std::to_string(schemes[s]);
    }
    utility::evidence_mark("lwc_decode",
                           std::string(utility::evidence_current_task_label()),
                           utility::evidence_number(position),
                           "rows=" + std::to_string(rows),
                           "parts=" + std::to_string(parts),
                           "encoded=" + std::to_string(encoded),
                           "direct=" + std::to_string(direct),
                           "decoded=" + std::to_string(decoded),
                           "schemes=" + list);
  } catch (...) {
    utility::evidence_record_loss();
  }
}

/// Upload `ranges` as device descriptors whose payloads point into `staging`.
[[nodiscard]] rmm::device_buffer upload_descriptors(std::vector<lwc::device_partition> const& ranges,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  rmm::device_buffer device(ranges.size() * sizeof(lwc::device_partition), stream, mr);
  if (!ranges.empty()) {
    GQE_CUDA_TRY(cudaMemcpyAsync(device.data(),
                                 ranges.data(),
                                 device.size(),
                                 cudaMemcpyHostToDevice,
                                 stream.get()));
  }
  return device;
}

}  // namespace

std::unique_ptr<cudf::column> lightweight_output_column_builder::make_cudf_column(
  cuda::stream_ref concatenation_stream, rmm::device_async_resource_ref mr)
{
  auto const stream    = concatenation_stream;
  bool const is_string = _cudf_type.id() == cudf::type_id::STRING;
  // The output and staging buffers were allocated (and are released) on the submit stream. If the
  // decode runs on another stream, (1) that allocation must be ordered before the decode, even
  // when no copy was queued on the submit stream (an all-constant column, an empty S_FOR range),
  // and (2) the decode must be complete before any owner of those buffers can be destroyed.
  bool const cross_stream =
    _allocation_stream.has_value() && _allocation_stream->get() != stream.get();
  // (1): `output_table_builder::build_columns` orders the allocations once per build (see
  // `set_allocation_ordered`); a builder used on its own synchronizes the submit stream here.
  if (cross_stream && !_allocation_ordered) { _allocation_stream->sync(); }
  if (_parts > 0) {
    mark_decode(_evidence_position, _num_rows, _parts, _encoded, _direct, _decoded, _schemes);
  }
  if (is_string && _num_rows == 0) { return cudf::make_empty_column(_cudf_type); }
  auto const* staging = static_cast<std::byte const*>(_staging.data());

  // Descriptors of the staged ranges (fixed width) or of every range (strings).
  std::vector<lwc::device_partition> staged;
  std::vector<lwc::device_partition> dictionary;
  std::uint64_t max_rows       = 0;
  std::uint64_t max_dict_rows  = 0;
  std::uint64_t max_exceptions = 0;
  for (auto const& r : _ranges) {
    if (!r.staged) { continue; }
    lwc::device_partition d{r.header, staging + r.staged_at, r.row_begin, r.rows, r.out_row};
    staged.push_back(d);
    max_rows = std::max(max_rows, r.rows);
    if (r.header.kind() == lwc::scheme::alp) {
      max_exceptions = std::max<std::uint64_t>(max_exceptions, r.header.num_exceptions);
    }
    if (r.header.kind() == lwc::scheme::s_dict) {
      dictionary.push_back(d);
      max_dict_rows = std::max(max_dict_rows, r.rows);
    }
  }

  std::unique_ptr<cudf::column> offsets_column;
  if (launches_decode()) {
    // (2), for an exception inside the decode: the buffers are still members of this builder,
    // which outlives the guard, and the guard waits for the enqueued kernels.
    utility::stream_sync_on_unwind decode_guard(stream);
    utility::evidence_op_range evidence_decode;
    if (utility::evidence_op_plan_active()) { evidence_decode.open("decompress"); }
    auto const descriptors = upload_descriptors(staged, stream, mr);
    auto const* device     = static_cast<lwc::device_partition const*>(descriptors.data());
    if (is_string) {
      lwc::string_lengths(
        device, staged.size(), max_rows, _num_rows, _offsets64, _offsets.data(), stream.get());
      lwc::exclusive_scan_offsets(_offsets.data(), _num_rows + 1, _offsets64, stream.get(), mr);
      if (!dictionary.empty()) {
        auto const dictionary_descriptors = upload_descriptors(dictionary, stream, mr);
        lwc::string_chars(static_cast<lwc::device_partition const*>(dictionary_descriptors.data()),
                          dictionary.size(),
                          max_dict_rows,
                          _offsets64,
                          _offsets.data(),
                          static_cast<std::byte*>(_chars_buffer.data()),
                          stream.get());
      }
    } else {
      lwc::decode_fixed(device,
                        staged.size(),
                        max_rows,
                        max_exceptions,
                        static_cast<unsigned>(cudf::size_of(_cudf_type)),
                        _values.data(),
                        stream.get());
    }
    // (2), for everything after the decode: once the buffers leave the builder (the offsets into
    // `offsets_column`, the values and characters into the result), any exception may destroy
    // them, with deallocations ordered on the submit stream only. So a decode on another stream
    // completes here, inside its site; later work on `stream` (the null mask) uses buffers
    // allocated on `stream` itself. The staging buffer stays with the builder.
    if (cross_stream) { stream.sync(); }
    evidence_decode.close();
  }
  if (is_string) {
    offsets_column = std::make_unique<cudf::column>(
      cudf::data_type{_offsets64 ? cudf::type_id::INT64 : cudf::type_id::INT32},
      static_cast<cudf::size_type>(_num_rows + 1),
      std::move(_offsets),
      rmm::device_buffer{},
      0);
  }

  // The null mask, merged from the partitions' masks as the contiguous builder does.
  auto const nulls = selected_nulls(*_pruning_results, _column_idx);
  rmm::device_buffer null_mask;
  if (nulls > 0) {
    std::vector<cudf::column_view> views;
    for (auto const& [row_group, result] : *_pruning_results) {
      auto const& column = row_group->get_column(_column_idx);
      for (auto const& partition : result.consolidated_partitions()) {
        auto const size   = partition.end - partition.start;
        auto const pnulls = partition.null_counts[_column_idx];
        if (column.layout() == column_layout::contiguous) {
          views.push_back(detail::slice_column(
            dynamic_cast<contiguous_column_interface const&>(column).view(),
            size,
            partition.start,
            pnulls));
          continue;
        }
        auto const& storage = dynamic_cast<lightweight_column_interface const&>(column).storage();
        // A view for its mask only: the data pointer is never read.
        views.emplace_back(cudf::data_type{cudf::type_id::INT8},
                           size,
                           static_cast<void const*>(storage.headers()),
                           storage.null_mask(),
                           storage.null_mask() == nullptr ? 0 : pnulls,
                           partition.start);
      }
    }
    utility::evidence_op_range evidence_masks;
    if (utility::evidence_op_plan_active()) {
      if (views.size() > 1) {
        evidence_masks.open("concatenate", _num_rows == 0);
      } else {
        detail::evidence_open_copy_bitmask(evidence_masks, views.front());
      }
    }
    null_mask = views.size() == 1 ? cudf::copy_bitmask(views.front(), stream, mr)
                                  : cudf::concatenate_masks(views, stream, mr);
    evidence_masks.close();
  }

  if (is_string) {
    return cudf::make_strings_column(static_cast<cudf::size_type>(_num_rows),
                                     std::move(offsets_column),
                                     std::move(_chars_buffer),
                                     nulls,
                                     std::move(null_mask));
  }
  return std::make_unique<cudf::column>(_cudf_type,
                                        static_cast<cudf::size_type>(_num_rows),
                                        std::move(_values),
                                        std::move(null_mask),
                                        nulls);
}

}  // namespace gqe::storage
