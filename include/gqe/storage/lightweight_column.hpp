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

#pragma once

/**
 * @file
 * @brief CP6: in-memory columns in the lightweight layout and their output builder.
 *
 * A lightweight column stores one row group's column as zone-map partitions encoded by
 * `gqe::storage::lwc` (see `lightweight_codec.hpp`), in host memory. The encoding runs on the host
 * when the row group is written. A read copies the encoded payloads to the device and decodes them
 * there, so the device receives fewer bytes than the plain column holds; the decoded column is
 * byte-identical to the contiguous one.
 */

#include <gqe/storage/buffer.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/lightweight_codec.hpp>
#include <gqe/storage/storage_handle.hpp>

#include <cuda/stream>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace gqe::storage {

/**
 * @brief Whether a column of `type` can be stored in the lightweight layout.
 *
 * Fixed-width types of 1, 2, 4 or 8 bytes (integers, BOOL8, timestamps, durations, DECIMAL32/64,
 * FLOAT32/64) and STRING. Other types keep the contiguous layout.
 */
[[nodiscard]] bool lightweight_supported_type(cudf::data_type type) noexcept;

/**
 * @brief Storage of one lightweight column (non-polymorphic, safe in the shared segment).
 *
 * Holds the partition directory, the encoded payloads and the null mask in buffers allocated from
 * the table's memory resource.
 */
class lightweight_column_storage {
 public:
  /**
   * @brief Encode the device column `source` into partitions of `partition_size` rows.
   *
   * Copies the column to the host, encodes it there (`lwc::encode_fixed` or
   * `lwc::encode_strings`), and copies the directory, the payloads and the null mask into buffers
   * from `mr`. Synchronizes `stream`.
   *
   * @throw std::invalid_argument If the type is not supported or `partition_size <= 0`.
   */
  lightweight_column_storage(cudf::column_view const& source,
                             cudf::size_type partition_size,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr);

  ~lightweight_column_storage() = default;

  lightweight_column_storage(lightweight_column_storage const&)            = delete;
  lightweight_column_storage& operator=(lightweight_column_storage const&) = delete;
  lightweight_column_storage(lightweight_column_storage&&)                 = delete;
  lightweight_column_storage& operator=(lightweight_column_storage&&)      = delete;

  /// Release the buffers.
  void deallocate(cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  [[nodiscard]] cudf::data_type type() const noexcept { return _type; }
  [[nodiscard]] std::int64_t size() const noexcept { return _size; }
  [[nodiscard]] cudf::size_type null_count() const noexcept { return _null_count; }
  [[nodiscard]] std::uint64_t partition_size() const noexcept { return _partition_size; }
  [[nodiscard]] std::uint64_t num_partitions() const noexcept { return _num_partitions; }

  /// The directory: one header per partition, in row order (host memory).
  [[nodiscard]] lwc::partition_header const* headers() const noexcept
  {
    return static_cast<lwc::partition_header const*>(_directory.data());
  }

  /// The payload buffer (host memory). Partition `p` starts at `headers()[p].payload_offset`.
  [[nodiscard]] std::byte const* payload() const noexcept
  {
    return static_cast<std::byte const*>(_payload.data());
  }

  /// The null mask over all rows, or null if the column has no null.
  [[nodiscard]] cudf::bitmask_type const* null_mask() const noexcept
  {
    return static_cast<cudf::bitmask_type const*>(_null_mask.data());
  }

  /// Bytes of the directory.
  [[nodiscard]] std::uint64_t directory_bytes() const noexcept { return _directory.size(); }

  /// Bytes of all payloads.
  [[nodiscard]] std::uint64_t payload_bytes() const noexcept { return _payload.size(); }

  /// Strings: the characters of the column.
  [[nodiscard]] std::uint64_t chars_bytes() const noexcept { return _chars_bytes; }

  /// Bytes the contiguous layout would store: values, or offsets plus characters.
  [[nodiscard]] std::uint64_t plain_bytes() const noexcept { return _plain_bytes; }

  /// Strings: bytes of the offsets the contiguous layout would store.
  [[nodiscard]] std::uint64_t plain_offsets_bytes() const noexcept { return _plain_offsets_bytes; }

  /// Partitions per scheme.
  [[nodiscard]] std::array<std::uint64_t, lwc::num_schemes> const& scheme_counts() const noexcept
  {
    return _scheme_counts;
  }

 private:
  cudf::data_type _type;
  std::int64_t _size                = 0;
  cudf::size_type _null_count       = 0;
  std::uint64_t _partition_size     = 0;
  std::uint64_t _num_partitions     = 0;
  std::uint64_t _chars_bytes        = 0;
  std::uint64_t _plain_bytes        = 0;
  std::uint64_t _plain_offsets_bytes = 0;
  std::array<std::uint64_t, lwc::num_schemes> _scheme_counts{};
  buffer _directory;
  buffer _payload;
  buffer _null_mask;
};

/**
 * @brief Process-local interface of lightweight column wrappers.
 */
class lightweight_column_interface : public column_base {
 public:
  [[nodiscard]] column_layout layout() const override { return column_layout::lightweight; }

  /// The column's storage.
  [[nodiscard]] virtual lightweight_column_storage const& storage() const = 0;

  /// The stored type.
  [[nodiscard]] cudf::data_type type() const { return storage().type(); }
};

/**
 * @brief Common implementation of the local and shared lightweight column wrappers.
 */
template <class StorageHandle>
class basic_lightweight_column : public lightweight_column_interface {
 public:
  [[nodiscard]] lightweight_column_storage const& storage() const override
  {
    return _storage_handle.get();
  }
  [[nodiscard]] int64_t size() const override { return storage().size(); }
  [[nodiscard]] cudf::size_type null_count() const override { return storage().null_count(); }
  /// Whether the encoding stores fewer bytes than the contiguous layout.
  [[nodiscard]] bool is_compressed() const override
  {
    return get_compressed_size() < get_uncompressed_size();
  }
  /// The directory plus the payloads.
  [[nodiscard]] int64_t get_compressed_size() const override
  {
    return static_cast<int64_t>(storage().directory_bytes() + storage().payload_bytes());
  }
  /// The bytes of the contiguous layout, as `basic_contiguous_column` reports them.
  [[nodiscard]] int64_t get_uncompressed_size() const override
  {
    return static_cast<int64_t>(storage().plain_bytes());
  }
  [[nodiscard]] column_compression_statistics get_compression_stats() const override;
  void deallocate(cuda::stream_ref stream, rmm::device_async_resource_ref mr) override
  {
    _storage_handle.deallocate(stream, mr);
  }

 protected:
  template <class... Args>
  explicit basic_lightweight_column(Args&&... args) : _storage_handle(std::forward<Args>(args)...)
  {
  }

  StorageHandle _storage_handle;
};

/**
 * @brief Lightweight column of a process-local table.
 */
class lightweight_column final
  : public basic_lightweight_column<local_storage_handle<lightweight_column_storage>> {
 public:
  using base_type = basic_lightweight_column<local_storage_handle<lightweight_column_storage>>;

  lightweight_column(cudf::column_view const& source,
                     cudf::size_type partition_size,
                     cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
    : base_type(source, partition_size, stream, mr)
  {
  }
};

/**
 * @brief Lightweight column in the inter-process shared segment.
 */
class shared_lightweight_column final
  : public basic_lightweight_column<shared_storage_handle<lightweight_column_storage>> {
 public:
  using storage_handle_type = shared_storage_handle<lightweight_column_storage>;
  using base_type           = basic_lightweight_column<storage_handle_type>;

  shared_lightweight_column(shared_segment& segment, typename storage_handle_type::handle_type handle)
    : base_type(segment, handle)
  {
  }
};

/**
 * @brief Output column builder for columns stored in the lightweight layout.
 *
 * Plain partitions are copied into the output directly with the copy batch. The payloads of
 * encoded partitions are copied into one device staging buffer with the same batch and decoded
 * into the output by `lwc::decode_fixed_kernel` (and `lwc::patch_exceptions_kernel`), or for
 * strings by `lwc::string_lengths_kernel`, an exclusive scan and `lwc::string_chars_kernel`. Row
 * groups of the column that are stored contiguously are copied as by the contiguous builders.
 */
class lightweight_output_column_builder : public output_column_builder {
 public:
  using output_column_builder::output_column_builder;

  /// @copydoc output_column_builder::submit_materialization_requests
  void submit_materialization_requests(utility::copy_batch& c_batch,
                                       decompression_batch& d_batch,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr) override;

  /// @copydoc output_column_builder::make_cudf_column
  [[nodiscard]] std::unique_ptr<cudf::column> make_cudf_column(
    cuda::stream_ref concatenation_stream, rmm::device_async_resource_ref mr) override;

  /// Opt-in evidence: plain parts as values/offsets/chars, staged encoded payloads as `encoded`.
  [[nodiscard]] utility::evidence_payload evidence_copy_payload(
    std::uint64_t queued_bytes) const noexcept override;

  /// Whether this builder launches the device decode (its `decompress` site).
  [[nodiscard]] bool launches_decode() const noexcept;

  /// Opt-in evidence: the sites of `make_cudf_column` (decompress, null mask). Valid after submit.
  [[nodiscard]] std::uint64_t evidence_op_count() const noexcept;

  /**
   * @brief Declare that the allocations of `submit_materialization_requests` are complete on the
   * submit stream (the caller synchronized it), so `make_cudf_column` on another stream need not.
   */
  void set_allocation_ordered() noexcept { _allocation_ordered = true; }

  /// Opt-in evidence: the output position named by the `lwc_decode` mark.
  void set_evidence_position(std::size_t position) noexcept;

 private:
  /// One range of rows of one partition (or of a contiguous row group) to materialize.
  struct range {
    lwc::partition_header header{};       ///< Lightweight: the partition's header.
    std::byte const* host_payload = nullptr;  ///< Lightweight: the partition's payload (host).
    std::uint64_t row_begin  = 0;         ///< First row within the partition.
    std::uint64_t rows       = 0;         ///< Rows of the range.
    std::uint64_t out_row    = 0;         ///< Output row of `row_begin`.
    std::uint64_t out_char   = 0;         ///< Strings: output character of `row_begin`.
    std::uint64_t chars      = 0;         ///< Strings: characters of the range.
    std::uint64_t staged_at  = 0;         ///< Offset of the staged payload, if staged.
    bool staged              = false;     ///< Whether the payload is decoded on the device.
    bool contiguous          = false;     ///< Whether the range is of a contiguous row group.
    void const* contiguous_offsets = nullptr;  ///< Contiguous strings: `rows + 1` offsets.
    bool contiguous_offsets64      = false;    ///< Contiguous strings: offset width.
  };

  void plan(cuda::stream_ref stream);

  std::vector<range> _ranges;
  std::size_t _evidence_position = 0;
  bool _planned            = false;
  bool _offsets64          = false;  ///< Strings: output offsets are 64 bits wide.
  std::uint64_t _chars     = 0;      ///< Strings: output characters.
  std::uint64_t _staged    = 0;      ///< Bytes of the staging buffer.
  std::uint64_t _direct    = 0;      ///< Bytes copied directly into the output.
  std::uint64_t _encoded   = 0;      ///< Encoded bytes of the selected partitions (mark only).
  std::uint64_t _decoded   = 0;      ///< Decoded bytes of the selected partitions (mark only).
  std::uint64_t _parts     = 0;      ///< Selected lightweight partitions.
  std::array<std::uint64_t, lwc::num_schemes> _schemes{};  ///< Selected partitions per scheme.
  rmm::device_buffer _values;   ///< Fixed width: the output values.
  rmm::device_buffer _offsets;  ///< Strings: the output offsets.
  rmm::device_buffer _chars_buffer;  ///< Strings: the output characters.
  rmm::device_buffer _staging;  ///< Staged payloads.
  std::optional<cuda::stream_ref> _allocation_stream;  ///< The stream of the buffers' allocation.
  bool _allocation_ordered = false;  ///< Whether the caller synchronized the allocation stream.
};


}  // namespace gqe::storage
