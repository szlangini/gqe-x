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

#include <gqe/task_manager/plan_executor.hpp>

#include <gqe/context_reference.hpp>
#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/shapes/write_statistics.hpp>
#include <gqe/query_context.hpp>
#include <gqe/rpc/result_stream.hpp>
#include <gqe/rpc/serialization/statistics.hpp>
#include <gqe/storage/device_column_cache.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/cudf_to_arrow.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>
#include <gqe/utility/multi_process_helpers.hpp>

#include <cudf/copying.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/interop.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe::task_manager {

namespace {

/**
 * @brief One query's counter frame on the query memory statistics adaptor.
 *
 * The constructor pushes a frame of zero counters and the destructor pops it, also when the query
 * throws, so frames never accumulate. RMM folds a popped frame into the one below it. The frame's
 * peak is the query's peak above the bytes allocated when it started. If the query frees
 * allocations that predate it and reuses the space, the peak understates the query's own
 * allocations by the freed bytes.
 *
 * The frames live on one stack shared by all queries on the resource. Concurrent queries therefore
 * read and pop each other's frames, so the peak is attributed to one query only while it runs
 * alone. Pushes and pops stay balanced, so a pop never underflows the stack.
 *
 * A null adaptor, which means tracking is off, makes the frame a no-op.
 */
class query_memory_frame {
 public:
  explicit query_memory_frame(rmm::mr::statistics_resource_adaptor* statistics)
    : _statistics{statistics}
  {
    if (_statistics != nullptr) {
      // The counters before the push are the pool's absolute ones.
      auto const outer = _statistics->push_counters().first.value;
      _start_bytes     = static_cast<std::uint64_t>(std::max<std::int64_t>(outer, 0));
    }
  }

  ~query_memory_frame()
  {
    if (_statistics != nullptr) { _statistics->pop_counters(); }
  }

  query_memory_frame(query_memory_frame const&)            = delete;
  query_memory_frame& operator=(query_memory_frame const&) = delete;
  query_memory_frame(query_memory_frame&&)                 = delete;
  query_memory_frame& operator=(query_memory_frame&&)      = delete;

  /**
   * @brief Return whether a frame was pushed, i.e. whether peak tracking is on.
   */
  [[nodiscard]] bool is_tracking() const noexcept { return _statistics != nullptr; }

  /**
   * @brief Return the peak bytes allocated since the frame was pushed.
   *
   * @pre `is_tracking()`, which the caller checks.
   */
  [[nodiscard]] std::uint64_t peak_bytes() const noexcept
  {
    return static_cast<std::uint64_t>(
      std::max<std::int64_t>(_statistics->get_bytes_counter().peak, 0));
  }

  /**
   * @brief Return the query pool's absolute peak during the frame: the bytes allocated when it was
   * pushed, which include what earlier executions left allocated, plus `peak_bytes`.
   *
   * @pre `is_tracking()`, which the caller checks.
   */
  [[nodiscard]] std::uint64_t absolute_peak_bytes() const noexcept
  {
    return _start_bytes + peak_bytes();
  }

 private:
  rmm::mr::statistics_resource_adaptor* _statistics;  ///< Null when peak tracking is off.
  std::uint64_t _start_bytes = 0;  ///< Absolute pool bytes when the frame was pushed.
};

/// The device bytes of @p column: its data, null mask, string characters and offsets, children.
std::int64_t device_bytes(cudf::column_view const& column, cuda::stream_ref stream)
{
  std::int64_t bytes = 0;
  if (column.nullable()) {
    bytes = static_cast<std::int64_t>(cudf::bitmask_allocation_size_bytes(column.size()));
  }
  if (cudf::is_fixed_width(column.type())) {
    return bytes + static_cast<std::int64_t>(cudf::size_of(column.type())) * column.size();
  }
  if (column.type().id() == cudf::type_id::STRING) {
    // The characters of the rows only: `chars_size` would count up to the end of the unsliced
    // offsets child for a slice.
    auto const [first, last] =
      cudf::strings::detail::get_first_and_last_offset(cudf::strings_column_view(column), stream);
    return bytes + (last - first) + std::int64_t{8} * (column.size() + 1);
  }
  for (auto child = column.child_begin(); child != column.child_end(); ++child) {
    bytes += device_bytes(*child, stream);
  }
  return bytes;
}

/// The device bytes of @p view (an estimate for sizing the result slices).
std::int64_t device_bytes(cudf::table_view const& view, cuda::stream_ref stream)
{
  std::int64_t bytes = 0;
  for (auto const& column : view) {
    bytes += device_bytes(column, stream);
  }
  return bytes;
}

/// Read the single record batch out of an Arrow IPC stream buffer.
std::shared_ptr<arrow::RecordBatch> deserialize_arrow_ipc(std::string const& bytes)
{
  auto buffer = arrow::Buffer::FromString(bytes);
  // Throw (rather than ValueOrDie's abort) on a malformed or incompatible payload, so the
  // RefreshStatsTables handler can report success=false instead of terminating the task manager.
  auto reader_result =
    arrow::ipc::RecordBatchStreamReader::Open(std::make_shared<arrow::io::BufferReader>(buffer));
  if (!reader_result.ok()) {
    throw std::runtime_error(
      std::format("Failed to open stats Arrow IPC stream: {}", reader_result.status().ToString()));
  }
  auto reader = std::move(reader_result).ValueOrDie();
  std::shared_ptr<arrow::RecordBatch> batch;
  auto status = reader->ReadNext(&batch);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to read stats Arrow IPC: {}", status.ToString()));
  }
  if (!batch) { throw std::runtime_error("Stats Arrow IPC stream contained no record batch"); }
  return batch;
}

/// Convert an Arrow record batch to a cuDF device table via the Arrow C data interface.
std::unique_ptr<cudf::table> arrow_batch_to_cudf(arrow::RecordBatch const& batch,
                                                 cuda::stream_ref stream)
{
  ArrowSchema c_schema;
  ArrowArray c_array;
  auto status = arrow::ExportRecordBatch(batch, &c_array, &c_schema);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to export record batch: {}", status.ToString()));
  }
  auto table = cudf::from_arrow(&c_schema, &c_array, stream);
  // cudf::from_arrow copies the data; release the C structures we exported.
  if (c_array.release != nullptr) { c_array.release(&c_array); }
  if (c_schema.release != nullptr) { c_schema.release(&c_schema); }
  return table;
}

/** @brief Extract the terminal write statistics emitted by a QEP task graph. */
table_statistics collect_qep_write_statistics(task_graph const& task_graph)
{
  GQE_EXPECTS(task_graph.root_tasks.size() == 1,
              "QEP write task graph must have exactly one root task",
              std::logic_error);

  auto state = task_graph.root_tasks.front()->qep_state_result();
  GQE_EXPECTS(state.has_value(), "QEP write root task did not emit a result", std::logic_error);

  auto statistics = qep::try_write_statistics(*state);
  GQE_EXPECTS(
    statistics.has_value(), "QEP write root task did not emit write statistics", std::logic_error);
  return std::move(*statistics);
}

/**
 * @brief Opt-in evidence marks that bracket one query execution.
 *
 * When evidence is enabled, the constructor emits `gqe_evidence:query:<uuid>` and the destructor
 * emits `gqe_evidence:query_end:<uuid>:<ok|error>:lost=<n>:emitted=<m>`. The status is `ok` after
 * `mark_succeeded` and `error` on any other exit, such as a propagating exception. `lost` and
 * `emitted` are the evidence counter deltas since the constructor, so `emitted` includes the
 * opening query mark and excludes the closing one. The guard is declared before the query's other
 * locals, so the closing mark follows their teardown. Every member is `noexcept`, so the guard
 * never replaces or adds an exception.
 */
/**
 * @brief Brackets one execution in the device column cache (P-CACHE).
 *
 * Begins the execution under the request's scope, which drops every entry of another scope, and
 * ends it on every exit path. After the request's final execution, ending drops every entry, so
 * no device column outlives its client query. The cache emits its evidence marks itself, and
 * only in an execution that fills or hits (see `storage::device_column_cache`).
 */
class device_column_cache_execution {
 public:
  device_column_cache_execution(storage::device_column_cache* cache,
                                std::optional<storage::device_cache_scope> const& scope,
                                gqe::optimization_parameters const& params,
                                utility::uuid const& query_id)
    : _cache(cache), _is_final(!scope.has_value() || scope->is_final)
  {
    if (_cache == nullptr) { return; }
    _cache->begin_execution(scope.has_value() ? std::optional{scope->id} : std::nullopt,
                            params,
                            scope.has_value() && scope->is_repeating_plan,
                            query_id);
  }

  ~device_column_cache_execution()
  {
    if (_cache != nullptr) { _cache->end_execution(_is_final); }
  }

  device_column_cache_execution(device_column_cache_execution const&)            = delete;
  device_column_cache_execution& operator=(device_column_cache_execution const&) = delete;
  device_column_cache_execution(device_column_cache_execution&&)                 = delete;
  device_column_cache_execution& operator=(device_column_cache_execution&&)      = delete;

 private:
  storage::device_column_cache* _cache;
  bool _is_final;
};

class query_evidence_guard {
 public:
  query_evidence_guard(utility::uuid const& query_id, execution_backend_type backend) noexcept
  {
    if (!utility::evidence_enabled()) { return; }
    _start = utility::evidence_begin_query();
    _began = true;
    try {
      _query_id = query_id.to_string();
    } catch (...) {
      _query_id.clear();
    }
    if (_query_id.empty()) {
      // Without an identity, neither query mark can be emitted.
      utility::evidence_record_loss();
      return;
    }
    utility::evidence_mark("query", _query_id);
    try {
      utility::evidence_log(std::format("query={} backend={}",
                                        _query_id,
                                        backend == execution_backend_type::qep_task_graph
                                          ? "qep_task_graph"
                                          : "legacy_task_graph"));
    } catch (...) {
      // A log line is a secondary copy of the marks, so its failure is not counted as lost.
    }
  }

  ~query_evidence_guard() noexcept
  {
    // Evidence requires serialized queries. Ending the scope first counts an overlap as lost.
    if (_began) { utility::evidence_end_query(_start); }
    if (_query_id.empty()) { return; }
    auto const end     = utility::evidence_counter_snapshot();
    auto const lost    = utility::evidence_number(end.lost - _start.lost);
    auto const emitted = utility::evidence_number(end.emitted - _start.emitted);
    try {
      std::string lost_field{"lost="};
      lost_field += std::string_view(lost);
      std::string emitted_field{"emitted="};
      emitted_field += std::string_view(emitted);
      char const* const status = _succeeded ? "ok" : "error";
      utility::evidence_mark("query_end", _query_id, status, lost_field, emitted_field);
      utility::evidence_log(
        std::format("query_end={}:{}:{}:{}", _query_id, status, lost_field, emitted_field));
    } catch (...) {
      // The closing mark itself is lost. Consumers treat a missing `query_end` as incomplete.
    }
  }

  query_evidence_guard(query_evidence_guard const&)            = delete;
  query_evidence_guard& operator=(query_evidence_guard const&) = delete;
  query_evidence_guard(query_evidence_guard&&)                 = delete;
  query_evidence_guard& operator=(query_evidence_guard&&)      = delete;

  /** @brief Record that the query collected its result successfully. */
  void mark_succeeded() noexcept { _succeeded = true; }

 private:
  std::string _query_id;               ///< Empty when evidence is disabled or unidentified.
  utility::evidence_counters _start;   ///< Evidence counters when the query started.
  bool _began = false;                 ///< Whether `evidence_begin_query` was called.
  bool _succeeded = false;             ///< Whether the query reached successful result collection.
};

}  // namespace

plan_executor::plan_executor(task_manager_context* ctx, int rank, bool multi_process)
  : _ctx(ctx), _cache(ctx), _rank(rank), _multi_process(multi_process)
{
}

compacted_result_view compact_sliced_strings(cudf::table_view view,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  compacted_result_view result;
  std::vector<cudf::column_view> columns;
  columns.reserve(static_cast<std::size_t>(view.num_columns()));
  for (auto const& column : view) {
    bool const is_sliced_string =
      column.type().id() == cudf::type_id::STRING && column.size() > 0 &&
      (column.offset() != 0 ||
       column.child(cudf::strings_column_view::offsets_column_index).size() != column.size() + 1);
    // CP7: `cudf::to_arrow_host` gives a sliced LIST column its unshifted offsets over the whole
    // child (array offset 0, first offset k > 0), and a sliced STRUCT its sliced children. Arrow's
    // IPC writer then cuts the child to [k, last) but rebases the offsets only for a non-zero
    // array offset, so the slice read back has offsets past its child ("Offset invariant failure";
    // concatenating it fails with "array slice would exceed array length"). The copy starts at
    // row 0, so its offsets start at 0.
    bool const is_sliced_nested =
      (column.type().id() == cudf::type_id::LIST || column.type().id() == cudf::type_id::STRUCT) &&
      column.size() > 0 && column.offset() != 0;
    if (!is_sliced_string && !is_sliced_nested) {
      columns.push_back(column);
      continue;
    }
    result.owned.push_back(std::make_unique<cudf::column>(column, stream, mr));
    columns.push_back(result.owned.back()->view());
  }
  result.view = cudf::table_view(columns);
  return result;
}

namespace {

/// The bytes of @p bits bits (Arrow's `BytesForBits`, nanoarrow's `_ArrowBytesForBits`).
constexpr std::int64_t bytes_for_bits(std::int64_t bits) { return (bits + 7) / 8; }

/// Pinned buffers start on 64-byte boundaries, Arrow's preferred alignment.
constexpr std::int64_t pinned_alignment = 64;

/// A view into a staged slice's pinned allocation that shares ownership of it.
class pinned_view_buffer final : public arrow::Buffer {
 public:
  pinned_view_buffer(std::shared_ptr<rmm::device_buffer> owner,
                     std::int64_t offset,
                     std::int64_t size)
    : arrow::Buffer(static_cast<std::uint8_t const*>(owner->data()) + offset, size),
      _owner(std::move(owner))
  {
  }

 private:
  std::shared_ptr<rmm::device_buffer> _owner;
};

/// Whether `pinned_result_slice` copies a column of @p column's type itself: the flat types that
/// `cudf::to_arrow_schema` maps (cuDF 26.10 interop/to_arrow_schema.cpp). An explicit list, so that
/// EMPTY (whose `is_fixed_width` dispatch is invalid), DURATION_DAYS (no Arrow duration unit),
/// DICTIONARY32 and nested types take the old host copy.
bool is_flat_result_column(cudf::column_view const& column)
{
  switch (column.type().id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64:
    case cudf::type_id::BOOL8:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DECIMAL128:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS: return true;
    case cudf::type_id::STRING: {
      // A STRING column with rows has its offsets child (INT32 or INT64 offsets).
      if (column.num_children() <= cudf::strings_column_view::offsets_column_index) {
        return false;
      }
      auto const offsets_id =
        column.child(cudf::strings_column_view::offsets_column_index).type().id();
      return offsets_id == cudf::type_id::INT32 || offsets_id == cudf::type_id::INT64;
    }
    default: return false;
  }
}

/// H2 item 4: whether the result path knows @p column's character bounds without reading them back
/// per slice: a STRING column with rows that `pinned_result_slice` copies itself.
bool has_batched_offsets(cudf::column_view const& column)
{
  return column.type().id() == cudf::type_id::STRING && column.size() > 0 &&
         is_flat_result_column(column);
}

/**
 * @brief H2 item 4: the character offsets of the rows @p rows (a row may be the view's row count:
 * the end of its last row) of the STRING columns @p columns of @p view, read with one batched copy
 * into pinned memory and one stream synchronization.
 *
 * The offset of row 0 of a column at offset 0 is 0 without a read, as `get_first_and_last_offset`
 * and `strings::detail::copy_slice` take it.
 *
 * @return The offset of `rows[j]` of `columns[i]` at index `i * rows.size() + j`.
 */
std::vector<std::int64_t> read_string_offsets(cudf::table_view const& view,
                                              std::span<cudf::size_type const> columns,
                                              std::span<cudf::size_type const> rows,
                                              cuda::stream_ref stream)
{
  std::vector<std::int64_t> values(columns.size() * rows.size(), 0);
  if (values.empty()) { return values; }
  constexpr std::size_t slot_bytes = sizeof(std::int64_t);
  rmm::device_buffer pinned(values.size() * slot_bytes,
                            stream,
                            rmm::device_async_resource_ref{cudf::get_pinned_memory_resource()});
  auto* const host = static_cast<std::uint8_t*>(pinned.data());
  std::vector<void*> destinations;
  std::vector<void const*> sources;
  std::vector<std::size_t> sizes;
  std::vector<std::size_t> slots;
  destinations.reserve(values.size());
  sources.reserve(values.size());
  sizes.reserve(values.size());
  slots.reserve(values.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    auto const column  = view.column(columns[i]);
    auto const offsets = cudf::strings_column_view(column).offsets();
    std::size_t const width =
      offsets.type().id() == cudf::type_id::INT64 ? sizeof(std::int64_t) : sizeof(std::int32_t);
    for (std::size_t j = 0; j < rows.size(); ++j) {
      auto const row = static_cast<std::int64_t>(column.offset()) + rows[j];
      if (row == 0) { continue; }
      auto const slot = i * rows.size() + j;
      destinations.push_back(host + slot * slot_bytes);
      sources.push_back(
        static_cast<std::uint8_t const*>(offsets.head()) +
        offsets_entry_byte(offsets.offset(), row, static_cast<std::int64_t>(width)));
      sizes.push_back(width);
      slots.push_back(slot);
    }
  }
  if (slots.empty()) { return values; }
  try {
    GQE_CUDA_TRY(cudf::detail::memcpy_batch_async(
      destinations.data(), sources.data(), sizes.data(), sizes.size(), stream));
    GQE_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  } catch (...) {
    // Copies already enqueued must finish before the pinned memory goes back to the pool.
    std::ignore = cudaStreamSynchronize(stream.get());
    throw;
  }
  for (std::size_t k = 0; k < slots.size(); ++k) {
    auto const* const at = host + slots[k] * slot_bytes;
    if (sizes[k] == sizeof(std::int64_t)) {
      std::int64_t value = 0;
      std::memcpy(&value, at, sizeof(value));
      values[slots[k]] = value;
    } else {
      std::int32_t value = 0;
      std::memcpy(&value, at, sizeof(value));
      values[slots[k]] = value;
    }
  }
  return values;
}

/// H2 item 4: whether `device_bytes(view, strings, stream)` needs no readback: every column is
/// fixed width or has batched offsets.
bool has_known_device_bytes(cudf::table_view const& view)
{
  return std::ranges::all_of(view, [](auto const& column) {
    return cudf::is_fixed_width(column.type()) || has_batched_offsets(column);
  });
}

/// H2 item 4: `device_bytes(view, stream)` with the character bounds of the STRING columns of
/// @ref has_batched_offsets known (@p strings, one per column): the same bytes, without reading
/// those columns' offsets back.
std::int64_t device_bytes(cudf::table_view const& view,
                          std::span<string_bounds const> strings,
                          cuda::stream_ref stream)
{
  std::int64_t bytes = 0;
  for (cudf::size_type c = 0; c < view.num_columns(); ++c) {
    auto const& column = view.column(c);
    if (!has_batched_offsets(column)) {
      bytes += device_bytes(column, stream);
      continue;
    }
    if (column.nullable()) {
      bytes += static_cast<std::int64_t>(cudf::bitmask_allocation_size_bytes(column.size()));
    }
    auto const& bounds = strings[static_cast<std::size_t>(c)];
    bytes += (bounds.last - bounds.first) +
             std::int64_t{8} * (static_cast<std::int64_t>(column.size()) + 1);
  }
  return bytes;
}

/// H2 item 4: subtracts @p first from the @p count offsets of type @p T at @p at.
template <typename T>
void rebase_offsets(std::uint8_t* at, std::int64_t count, std::int64_t first)
{
  auto* const offsets = reinterpret_cast<T*>(at);
  auto const shift    = static_cast<T>(first);
  for (std::int64_t i = 0; i < count; ++i) {
    offsets[i] = static_cast<T>(offsets[i] - shift);
  }
}

}  // namespace

bool pinned_result_slice::supports(cudf::table_view const& view)
{
  return view.num_rows() > 0 && view.num_columns() > 0 &&
         std::ranges::all_of(view,
                             [](auto const& column) { return is_flat_result_column(column); });
}

pinned_result_slice::pinned_result_slice(cudf::table_view view,
                                         std::span<std::string const> column_names,
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr)
  : pinned_result_slice(view, column_names, stream, mr, nullptr, {})
{
}

pinned_result_slice::pinned_result_slice(cudf::table_view view,
                                         std::span<std::string const> column_names,
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         result_region_writer* region,
                                         std::string_view evidence_slice)
  : pinned_result_slice(view, column_names, stream, mr, region, evidence_slice, {})
{
}

pinned_result_slice::pinned_result_slice(cudf::table_view view,
                                         std::span<std::string const> column_names,
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         result_region_writer* region,
                                         std::string_view evidence_slice,
                                         std::span<string_bounds const> known_bounds)
{
  GQE_EXPECTS(supports(view), "pinned_result_slice: unsupported view", std::invalid_argument);
  GQE_EXPECTS(static_cast<cudf::size_type>(column_names.size()) == view.num_columns(),
              "pinned_result_slice: one name per column",
              std::invalid_argument);
  GQE_EXPECTS(
    known_bounds.empty() || static_cast<cudf::size_type>(known_bounds.size()) == view.num_columns(),
    "pinned_result_slice: no string bounds, or one per column",
    std::invalid_argument);
  bool const known_strings = !known_bounds.empty();
  // The same rows as the old host copy: sliced STRING columns copied to their own rows first. H2
  // item 4: with their bounds known, they are copied as they lie and rebased on the host instead.
  if (known_strings) {
    _compacted.view = view;
  } else {
    _compacted = compact_sliced_strings(view, stream, mr);
  }
  auto const& table = _compacted.view;
  _rows             = table.num_rows();

  // The schema of `cudf_table_to_arrow` for the same names.
  std::vector<cudf::column_metadata> metadata;
  metadata.reserve(column_names.size());
  for (auto const& name : column_names) {
    metadata.emplace_back(name);
  }
  auto c_schema = cudf::to_arrow_schema(
    table, cudf::host_span<cudf::column_metadata const>(metadata.data(), metadata.size()));
  auto schema_result = arrow::ImportSchema(c_schema.get());
  if (!schema_result.ok()) {
    throw std::runtime_error(
      std::format("Failed to import Arrow schema: {}", schema_result.status().ToString()));
  }
  _schema = std::move(schema_result).ValueOrDie();

  // The source of each copy, and its place in the pinned allocation.
  struct copy {
    void const* source;
    std::int64_t offset;
    std::int64_t bytes;
  };
  std::vector<copy> copies;
  std::int64_t total = 0;
  auto const place   = [&](void const* source, std::int64_t bytes) {
    auto const offset = total;
    total += (bytes + pinned_alignment - 1) / pinned_alignment * pinned_alignment;
    if (bytes > 0) { copies.push_back({source, offset, bytes}); }
    return offset;
  };
  _columns.reserve(static_cast<std::size_t>(table.num_columns()));
  for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
    auto const& column = table.column(c);
    column_layout layout;
    auto const rows   = static_cast<std::int64_t>(column.size());
    layout.null_count = column.null_count();
    if (column.has_nulls()) {
      // As `to_arrow_host`: the column's own mask, or a copy shifted to the slice's first row.
      void const* mask = column.null_mask();
      if (column.offset() > 0) {
        _temporaries.push_back(cudf::copy_bitmask(column, stream, mr));
        mask = _temporaries.back().data();
      }
      layout.validity = place(mask, bytes_for_bits(rows));
    }
    auto const id = column.type().id();
    if (id == cudf::type_id::STRING) {
      auto const strings = cudf::strings_column_view(column);
      auto const offsets = strings.offsets();
      layout.offsets_width =
        offsets.type().id() == cudf::type_id::INT64 ? std::int32_t{8} : std::int32_t{4};
      // In 64 bits: a sliced column staged where it lies (H2 item 4) can start past row 2^31 /
      // width; the compacted one starts at row 0.
      auto const* first_offset =
        static_cast<std::uint8_t const*>(offsets.head()) +
        offsets_entry_byte(offsets.offset(), strings.offset(), layout.offsets_width);
      layout.data_bytes = (rows + 1) * layout.offsets_width;
      layout.data       = place(first_offset, layout.data_bytes);
      if (known_strings) {
        // H2 item 4: the characters of the rows where they lie; the offsets start at `first`
        // (the device copy's started at 0, as `copy_slice` subtracts a positive first offset).
        auto const bounds  = known_bounds[static_cast<std::size_t>(c)];
        layout.chars_bytes = bounds.last - bounds.first;
        layout.chars       = place(strings.chars_begin(stream) + bounds.first, layout.chars_bytes);
        if (bounds.first > 0) {
          _rebases.push_back({.offset = layout.data,
                              .count  = rows + 1,
                              .width  = layout.offsets_width,
                              .first  = bounds.first});
        }
      } else {
        layout.chars_bytes = strings.chars_size(stream);
        layout.chars       = place(strings.chars_begin(stream), layout.chars_bytes);
      }
    } else if (id == cudf::type_id::BOOL8) {
      // As `to_arrow_host`: the values bit-packed on the device (NULL rows as false).
      auto bits = cudf::bools_to_mask(column, stream, mr);
      _temporaries.push_back(std::move(*bits.first));
      layout.data_bytes = bytes_for_bits(rows);
      layout.data       = place(_temporaries.back().data(), layout.data_bytes);
    } else {
      auto const width = static_cast<std::int64_t>(cudf::size_of(column.type()));
      auto const* values =
        static_cast<std::uint8_t const*>(column.head()) + column.offset() * width;
      layout.data_bytes = rows * width;
      layout.data       = place(values, layout.data_bytes);
    }
    _columns.push_back(layout);
  }
  _total = std::max<std::int64_t>(total, 1);
  for (auto const& c : copies) {
    _payload += c.bytes;
  }

  std::uint8_t* host = nullptr;
  if (region != nullptr) {
    // CP7: straight into the result region, or not at all (the caller falls back).
    auto const offset = region->reserve(_total);
    if (!offset.has_value()) { return; }
    _region_offset = *offset;
    host           = reinterpret_cast<std::uint8_t*>(region->base()) + *offset;
  }
  GQE_CUDA_TRY(cudaEventCreateWithFlags(&_copied.event, cudaEventDisableTiming));
  if (host == nullptr) {
    // One allocation from cuDF's pinned pool. Its earlier users on this stream are ordered before
    // these copies, and the host reads it only after the event below.
    _pinned = std::make_shared<rmm::device_buffer>(
      static_cast<std::size_t>(_total),
      stream,
      rmm::device_async_resource_ref{cudf::get_pinned_memory_resource()});
    host = static_cast<std::uint8_t*>(_pinned->data());
  }
  _host = host;
  try {
    // CP7 E2: every copy in the range is from device memory to the host, `bytes` in total.
    utility::evidence_range copy_range;
    if (!evidence_slice.empty() && utility::evidence_enabled()) {
      std::string bytes_field{"bytes="};
      bytes_field +=
        std::string_view(utility::evidence_number(static_cast<std::uint64_t>(_payload)));
      copy_range.open("gqe_result_copy",
                      evidence_slice,
                      "dir=d2h",
                      bytes_field,
                      _region_offset >= 0 ? "dst=shm" : "dst=pinned");
    }
    for (auto const& c : copies) {
      GQE_CUDA_TRY(cudaMemcpyAsync(host + c.offset,
                                   c.source,
                                   static_cast<std::size_t>(c.bytes),
                                   cudaMemcpyDefault,
                                   stream.get()));
    }
    GQE_CUDA_TRY(cudaEventRecord(_copied.event, stream.get()));
  } catch (...) {
    // Copies already enqueued must finish before the members free their memory, and before the
    // region's bytes can be given up.
    std::ignore = cudaStreamSynchronize(stream.get());
    throw;
  }
}

pinned_result_slice::copy_event::~copy_event()
{
  if (event != nullptr) {
    // The pinned memory and the device sources must outlive the copies, also after a failure.
    std::ignore = cudaEventSynchronize(event);
    std::ignore = cudaEventDestroy(event);
  }
}

void pinned_result_slice::wait_for_copies()
{
  GQE_EXPECTS(!_finished, "pinned_result_slice::finish: called twice", std::logic_error);
  GQE_EXPECTS(is_staged(), "pinned_result_slice::finish: nothing was staged", std::logic_error);
  _finished = true;
  // Only this slice's copies: a slice staged after this one keeps copying.
  GQE_CUDA_TRY(cudaEventSynchronize(_copied.event));
  // H2 item 4: offsets copied as they lie start at 0 in the host copy, as a device copy's do.
  for (auto const& rebase : _rebases) {
    if (rebase.width == 8) {
      rebase_offsets<std::int64_t>(_host + rebase.offset, rebase.count, rebase.first);
    } else {
      rebase_offsets<std::int32_t>(_host + rebase.offset, rebase.count, rebase.first);
    }
  }
  // The device sources are no longer read (stream-ordered frees on their stream).
  _temporaries.clear();
  _compacted.owned.clear();
}

std::shared_ptr<arrow::RecordBatch> pinned_result_slice::finish()
{
  GQE_EXPECTS(!is_in_region(),
              "pinned_result_slice::finish: the slice is in a result region",
              std::logic_error);
  wait_for_copies();
  auto pinned = _pinned;
  return rpc::make_flat_batch(
    _schema, _rows, _columns, [&](std::int64_t offset, std::int64_t size) {
      return std::make_shared<pinned_view_buffer>(pinned, offset, size);
    });
}

shared_result_slice_layout pinned_result_slice::finish_shared()
{
  GQE_EXPECTS(is_in_region(),
              "pinned_result_slice::finish_shared: the slice is not in a result region",
              std::logic_error);
  wait_for_copies();
  shared_result_slice_layout layout{.offset        = _region_offset,
                                    .bytes         = _total,
                                    .rows          = _rows,
                                    .schema        = _schema,
                                    .columns       = _columns,
                                    .payload_bytes = _payload};
  // Relative to the region's first byte.
  for (auto& column : layout.columns) {
    for (auto* offset : {&column.validity, &column.data, &column.chars}) {
      if (*offset >= 0) { *offset += _region_offset; }
    }
  }
  return layout;
}

result_region_writer::result_region_writer(std::byte* base, std::int64_t bytes)
  : _base(base), _bytes(bytes)
{
  GQE_EXPECTS(
    base != nullptr && bytes > 0 && reinterpret_cast<std::uintptr_t>(base) % slice_alignment == 0,
    "result_region_writer: needs a non-empty region on a 64-byte boundary",
    std::invalid_argument);
}

std::optional<std::int64_t> result_region_writer::reserve(std::int64_t bytes) noexcept
{
  if (!_is_open || bytes <= 0) { return std::nullopt; }
  auto const offset = (_used + slice_alignment - 1) / slice_alignment * slice_alignment;
  if (offset > _bytes || bytes > _bytes - offset) {
    // Sticky: every later slice of the result takes the gRPC path, after this one.
    _is_open = false;
    return std::nullopt;
  }
  _used = offset + bytes;
  return offset;
}

namespace {

/**
 * @brief CP7: the evidence of one result's slices (experiment/design/PERF-CP7-RESULTPATH.md
 * section 1.7) and their totals for `result_end`.
 */
struct result_evidence {
  std::string_view query;       ///< Empty: no marks (counters only).
  std::int64_t slices     = 0;  ///< Slices sent, of both kinds.
  std::int64_t shm_slices = 0;
  std::int64_t rows       = 0;
  std::string current_id;         ///< The slice id of the IPC path's last host copy.
  std::int64_t current_rows = 0;  ///< Its rows.
  std::string range_id;           ///< The id of the IPC path's last in-order range.
  std::int64_t halves = 0;        ///< The halves of that range copied so far.

  [[nodiscard]] bool enabled() const noexcept
  {
    return !query.empty() && utility::evidence_enabled();
  }

  /// E4 for one slice handed to the transport.
  void sent(std::string_view id, char const* transport, std::int64_t num_rows, std::int64_t bytes)
  {
    ++slices;
    rows += num_rows;
    if (!enabled()) { return; }
    utility::evidence_mark("result_slice",
                           query,
                           id,
                           transport,
                           utility::evidence_number(static_cast<std::uint64_t>(num_rows)),
                           utility::evidence_number(static_cast<std::uint64_t>(bytes)));
  }

  /// E5 after the last slice.
  void end() const noexcept
  {
    if (!enabled()) { return; }
    utility::evidence_mark("result_end",
                           query,
                           utility::evidence_number(static_cast<std::uint64_t>(slices)),
                           utility::evidence_number(static_cast<std::uint64_t>(shm_slices)),
                           utility::evidence_number(static_cast<std::uint64_t>(rows)));
  }
};

/// The Arrow field names of a result's columns, as before.
std::vector<std::string> result_column_names(cudf::table_view const& view)
{
  std::vector<std::string> column_names;
  auto const num_cols = view.num_columns();
  column_names.reserve(num_cols);
  for (cudf::size_type i = 0; i < num_cols; ++i) {
    column_names.push_back(std::format("column_{}", i));
  }
  return column_names;
}

/// One range of one result view, in the order the ranges are sent.
struct planned_range {
  std::size_t view;
  rpc::row_range range;
  bool operator==(planned_range const&) const = default;
};

/// H2 item 4: a planned range, sliced when the plan was made, with its STRING columns' bounds.
struct planned_slice {
  cudf::table_view view;               ///< `cudf::slice` of the range (the same null counts).
  std::vector<string_bounds> strings;  ///< One per column, for @ref has_batched_offsets columns.
  std::optional<std::int64_t> bytes;   ///< `device_bytes(view)`, if known without a readback.
};

/// The ranges every view is sent in, in order, and each view's estimated device bytes.
struct result_plan {
  std::vector<std::int64_t> view_bytes;
  std::vector<planned_range> ranges;
  std::vector<planned_slice> slices;  ///< H2 item 4: one per range; empty without batching.
};

/**
 * @brief H2 item 4: plans @p view's ranges as `plan_result_ranges` does and slices them in advance:
 * the offsets of its STRING columns at its first and last row (for its device bytes) and then at
 * its ranges' inner boundaries are read back with one batched copy each, and one `cudf::slice` of
 * all ranges counts each nullable column's NULLs per range at once.
 */
void plan_view_slices(result_plan& plan,
                      std::size_t v,
                      cudf::table_view const& view,
                      std::int64_t slice_bytes,
                      cuda::stream_ref stream)
{
  auto const num_columns = static_cast<std::size_t>(view.num_columns());
  std::vector<cudf::size_type> strings;
  for (cudf::size_type c = 0; c < view.num_columns(); ++c) {
    if (has_batched_offsets(view.column(c))) { strings.push_back(c); }
  }
  // The view's bytes, from the first and last offset of each STRING column.
  std::array<cudf::size_type, 2> const ends{0, view.num_rows()};
  auto const end_offsets = read_string_offsets(view, strings, ends, stream);
  std::vector<string_bounds> whole(num_columns);
  for (std::size_t i = 0; i < strings.size(); ++i) {
    whole[static_cast<std::size_t>(strings[i])] = {end_offsets[2 * i], end_offsets[2 * i + 1]};
  }
  plan.view_bytes[v] = device_bytes(view, whole, stream);
  auto const ranges  = rpc::result_row_ranges(view.num_rows(), plan.view_bytes[v], slice_bytes);

  // The offsets at the inner boundaries, and the slices.
  std::vector<cudf::size_type> inner;
  std::vector<cudf::size_type> bounds;
  inner.reserve(ranges.size());
  bounds.reserve(2 * ranges.size());
  for (std::size_t k = 0; k < ranges.size(); ++k) {
    if (k > 0) { inner.push_back(static_cast<cudf::size_type>(ranges[k].begin)); }
    bounds.push_back(static_cast<cudf::size_type>(ranges[k].begin));
    bounds.push_back(static_cast<cudf::size_type>(ranges[k].end));
  }
  auto const inner_offsets = read_string_offsets(view, strings, inner, stream);
  auto const offset_at     = [&](std::size_t i, std::size_t boundary) {
    if (boundary == 0) { return end_offsets[2 * i]; }
    if (boundary == ranges.size()) { return end_offsets[2 * i + 1]; }
    return inner_offsets[i * inner.size() + boundary - 1];
  };
  auto sliced = cudf::slice(view, bounds, stream);
  for (std::size_t k = 0; k < ranges.size(); ++k) {
    planned_slice slice{.view = sliced[k], .strings = std::vector<string_bounds>(num_columns)};
    for (std::size_t i = 0; i < strings.size(); ++i) {
      slice.strings[static_cast<std::size_t>(strings[i])] = {offset_at(i, k), offset_at(i, k + 1)};
    }
    if (has_known_device_bytes(slice.view)) {
      slice.bytes = device_bytes(slice.view, slice.strings, stream);
    }
    plan.ranges.push_back({v, ranges[k]});
    plan.slices.push_back(std::move(slice));
  }
}

result_plan plan_result_ranges(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               cuda::stream_ref stream,
                               bool batch_readbacks)
{
  result_plan plan;
  plan.view_bytes.assign(views.size(), 0);
  for (std::size_t v = 0; v < views.size(); ++v) {
    if (views[v].num_rows() == 0) { continue; }
    if (batch_readbacks) {
      plan_view_slices(plan, v, views[v], slice_bytes, stream);
      continue;
    }
    plan.view_bytes[v] = device_bytes(views[v], stream);
    for (auto const range :
         rpc::result_row_ranges(views[v].num_rows(), plan.view_bytes[v], slice_bytes)) {
      plan.ranges.push_back({v, range});
    }
  }
  return plan;
}

/// Where a v3 result continues on the gRPC path: its plan, from the planned range `first` on.
struct ipc_resume {
  result_plan const& plan;
  std::size_t first;
};

/**
 * @brief The v2 result path (@ref send_result_views without a region). With @p evidence, also
 * the CP7 evidence of its slices; without, exactly the v2 path.
 *
 * With @p resume (CP7), only the planned ranges from `resume.first` on are sent, over the same
 * @p views: the ranges, their halving and so the batches are exactly those v2 sends for these
 * rows (the plan is the one v2 computes for @p views).
 */
std::int64_t send_ipc_result_views(std::span<cudf::table_view const> views,
                                   std::int64_t slice_bytes,
                                   std::int64_t max_message_bytes,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   service::result_sink const& send_slice,
                                   result_evidence* evidence,
                                   bool batch_readbacks,
                                   std::optional<ipc_resume> resume = std::nullopt)
{
  GQE_EXPECTS(!views.empty(), "send_result_views: no result view", std::invalid_argument);
  auto const column_names = result_column_names(views[0]);
  auto const to_host      = [&](cudf::table_view const& view, std::string_view id) {
    // CP7 E3: cuDF decides the copies.
    utility::evidence_range copy_range;
    if (evidence != nullptr && evidence->enabled()) {
      copy_range.open("gqe_result_copy", id, "dir=d2h", "bytes=0", "dst=cudf");
    }
    // The copies of sliced STRING columns live until the host copy is complete.
    auto const compacted = compact_sliced_strings(view, stream, mr);
    return gqe::utility::cudf_table_to_arrow(
      std::span<cudf::table_view const>(&compacted.view, 1), column_names, stream, mr);
  };
  auto const id_of = [&](std::size_t planned) {
    return evidence == nullptr
             ? std::string{}
             : std::to_string(planned);  // CP7: the index in the whole result's plan
  };
  bool const all_empty =
    std::ranges::all_of(views, [](auto const& view) { return view.num_rows() == 0; });
  if (all_empty) {
    // The schema of an empty result, as before (the node manager answers it as empty).
    auto const id    = id_of(0);
    auto ipc         = rpc::to_arrow_ipc(*to_host(views[0], id));
    auto const bytes = static_cast<std::int64_t>(ipc.size());
    send_slice(std::move(ipc));
    if (evidence != nullptr) { evidence->sent(id, "grpc", 0, bytes); }
    return 1;
  }

  // The slices go through the pipeline once `pipeline_start_slices` slices' worth of bytes were
  // sent, and the sender takes none over `pipeline_max_message_slices` slices (see there).
  auto const slices_of = [&](std::int64_t count) {
    // Saturating: a test hook may set a huge slice size.
    return slice_bytes > std::numeric_limits<std::int64_t>::max() / count
             ? std::numeric_limits<std::int64_t>::max()
             : count * slice_bytes;
  };
  rpc::result_slice_pipeline pipeline(
    send_slice, slices_of(pipeline_start_slices), slices_of(pipeline_max_message_slices));
  auto const send = [&](std::string ipc) {
    if (evidence == nullptr) {
      pipeline(std::move(ipc));
      return;
    }
    auto const bytes = static_cast<std::int64_t>(ipc.size());
    pipeline(std::move(ipc));
    evidence->sent(evidence->current_id, "grpc", evidence->current_rows, bytes);
  };

  // P-RESULT v2: the ranges every view is sent in, in order (`send_result_slices` cuts the same
  // ranges from the same arguments). While range i is encoded and sent, the copies of range i+1
  // into pinned memory already run (`pinned_result_slice`): at most two staged ranges exist.
  std::optional<result_plan> own_plan;
  if (!resume.has_value()) {
    own_plan = plan_result_ranges(views, slice_bytes, stream, batch_readbacks);
  }
  auto const& planned    = resume.has_value() ? resume->plan : *own_plan;
  auto const& view_bytes = planned.view_bytes;
  auto const& plan       = planned.ranges;
  auto const& slices     = planned.slices;  // H2 item 4: empty without batching.
  auto const slice_of    = [&](planned_range const& at) {
    std::array<cudf::size_type, 2> const bounds{static_cast<cudf::size_type>(at.range.begin),
                                                static_cast<cudf::size_type>(at.range.end)};
    return cudf::slice(views[at.view], bounds, stream).front();
  };
  // The planned range @p index: sliced in advance (H2 item 4), or now.
  auto const planned_view = [&](std::size_t index) {
    return slices.empty() ? slice_of(plan[index]) : slices[index].view;
  };
  auto const planned_bounds = [&](std::size_t index) -> std::span<string_bounds const> {
    if (slices.empty()) { return {}; }
    return slices[index].strings;
  };
  // Stages @p slice, or returns null if its columns need the old host copy.
  auto const stage_slice =
    [&](cudf::table_view const& slice,
        std::string_view id,
        std::span<string_bounds const> known_bounds) -> std::unique_ptr<pinned_result_slice> {
    if (!pinned_result_slice::supports(slice)) { return nullptr; }
    return std::make_unique<pinned_result_slice>(
      slice, column_names, stream, mr, nullptr, id, known_bounds);
  };
  // A range out of order (a halved range's half) is sliced and staged on its own, as before.
  auto const stage = [&](planned_range const& at, std::string_view id) {
    return stage_slice(slice_of(at), id, {});
  };
  auto const stage_planned = [&](std::size_t index, std::string_view id) {
    return stage_slice(planned_view(index), id, planned_bounds(index));
  };
  // Prefetching stages range i+1 while range i still holds its device temporaries and pinned
  // memory. It is skipped for a range over `prefetch_max_bytes` device bytes (the ranges are
  // `slice_bytes` on average, a range of long strings can be far larger), and given up for the rest
  // of the result after an allocation fails: the ranges are then sent one at a time, as each fits
  // on its own. Slicing (null counts) and sizing (string offsets read back) are part of the
  // speculative work, so they are inside the recovery too; the slice is reused for staging. H2 item
  // 4: with batched readbacks the plan sliced and sized the ranges, so only the staging is.
  bool prefetch             = true;
  auto const prefetch_stage = [&](std::size_t index,
                                  std::string_view id) -> std::unique_ptr<pinned_result_slice> {
    if (!prefetch) { return nullptr; }
    try {
      auto const slice = planned_view(index);
      auto const bytes = !slices.empty() && slices[index].bytes.has_value()
                           ? *slices[index].bytes
                           : device_bytes(slice, stream);
      if (bytes > prefetch_max_bytes) { return nullptr; }
      return stage_slice(slice, id, planned_bounds(index));
    } catch (rmm::bad_alloc const& error) {
      GQE_LOG_DEBUG("send_result_views: prefetch failed ({}); sending one range at a time",
                    error.what());
    } catch (std::bad_alloc const& error) {
      GQE_LOG_DEBUG("send_result_views: prefetch failed ({}); sending one range at a time",
                    error.what());
    }
    prefetch = false;
    return nullptr;
  };
  // The index in `plan` of the next range expected in order.
  std::size_t next_planned = resume.has_value() ? resume->first : 0;
  std::unique_ptr<pinned_result_slice> staged;
  std::optional<planned_range> staged_at;
  auto const host_copy_of = [&](planned_range const& at) {
    std::unique_ptr<pinned_result_slice> current;
    if (staged != nullptr && staged_at == at) {
      current = std::move(staged);
      staged_at.reset();
    }
    // A range out of order (a halved slice's half) is copied on its own; the staged one waits.
    bool const in_order = next_planned < plan.size() && plan[next_planned] == at;
    auto const index    = next_planned;  // The range's planned index, if in order.
    std::string id;
    if (evidence != nullptr) {
      // CP7: a range's id is its planned index; a half's is the range's id and its number.
      if (in_order) {
        id                 = id_of(next_planned);
        evidence->range_id = id;
        evidence->halves   = 0;
      } else {
        id = std::format("{}.{}", evidence->range_id, ++evidence->halves);
      }
    }
    if (in_order) { ++next_planned; }
    if (current == nullptr) { current = in_order ? stage_planned(index, id) : stage(at, id); }
    if (in_order && staged == nullptr && next_planned < plan.size()) {
      // Enqueued before this range is waited for: its copies overlap this range's encoding.
      staged = prefetch_stage(next_planned, id_of(next_planned));
      if (staged != nullptr) { staged_at = plan[next_planned]; }
    }
    auto batch = current != nullptr ? current->finish()
                                    : to_host(in_order ? planned_view(index) : slice_of(at), id);
    if (evidence != nullptr) {
      evidence->current_id   = std::move(id);
      evidence->current_rows = batch->num_rows();
    }
    return batch;
  };

  std::int64_t sent            = 0;
  std::size_t const first_view = resume.has_value() ? plan.at(resume->first).view : 0;
  for (std::size_t v = first_view; v < views.size(); ++v) {
    auto const& view = views[v];
    if (view.num_rows() == 0) { continue; }
    auto const first_row =
      resume.has_value() && v == first_view ? plan[resume->first].range.begin : 0;
    sent += rpc::send_result_slices(
      view.num_rows(),
      view_bytes[v],
      slice_bytes,
      max_message_bytes,
      [&](rpc::row_range range) { return host_copy_of({v, range}); },
      send,
      first_row);
  }
  std::ignore = pipeline.finish();
  return sent;
}

}  // namespace

std::int64_t send_result_views(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               std::int64_t max_message_bytes,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr,
                               service::result_sink const& send_slice,
                               bool batch_readbacks)
{
  return send_ipc_result_views(views,
                               slice_bytes,
                               max_message_bytes,
                               stream,
                               mr,
                               send_slice,
                               /*evidence=*/nullptr,
                               batch_readbacks);
}

std::int64_t send_result_views(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               std::int64_t max_message_bytes,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr,
                               result_region_writer& region,
                               service::result_transport const& transport,
                               std::string_view evidence_query,
                               bool batch_readbacks)
{
  GQE_EXPECTS(!views.empty(), "send_result_views: no result view", std::invalid_argument);
  GQE_EXPECTS(static_cast<bool>(transport.send_ipc) && static_cast<bool>(transport.send_shared),
              "send_result_views: a region needs both transports",
              std::invalid_argument);
  result_evidence evidence{.query = evidence_query};
  bool const all_empty =
    std::ranges::all_of(views, [](auto const& view) { return view.num_rows() == 0; });
  if (all_empty) {
    region.close();
    auto const sent = send_ipc_result_views(views,
                                            slice_bytes,
                                            max_message_bytes,
                                            stream,
                                            mr,
                                            transport.send_ipc,
                                            &evidence,
                                            batch_readbacks);
    evidence.end();
    return sent;
  }

  auto const column_names = result_column_names(views[0]);
  auto const planned      = plan_result_ranges(views, slice_bytes, stream, batch_readbacks);
  auto const& plan        = planned.ranges;
  auto const& slices      = planned.slices;  // H2 item 4: empty without batching.
  auto const slice_of     = [&](planned_range const& at) {
    std::array<cudf::size_type, 2> const bounds{static_cast<cudf::size_type>(at.range.begin),
                                                static_cast<cudf::size_type>(at.range.end)};
    return cudf::slice(views[at.view], bounds, stream).front();
  };
  // The planned range @p index: sliced in advance (H2 item 4), or now.
  auto const planned_view = [&](std::size_t index) {
    return slices.empty() ? slice_of(plan[index]) : slices[index].view;
  };
  auto const planned_bounds = [&](std::size_t index) -> std::span<string_bounds const> {
    if (slices.empty()) { return {}; }
    return slices[index].strings;
  };
  // Stages @p slice in the region, or returns null (and closes the region) if its columns are not
  // flat or it does not fit: from there on, every row takes the gRPC path.
  auto const stage =
    [&](cudf::table_view const& slice,
        std::string_view id,
        std::span<string_bounds const> known_bounds) -> std::unique_ptr<pinned_result_slice> {
    if (!region.is_open()) { return nullptr; }
    if (!pinned_result_slice::supports(slice)) {
      region.close();
      return nullptr;
    }
    auto staged = std::make_unique<pinned_result_slice>(
      slice, column_names, stream, mr, &region, id, known_bounds);
    if (!staged->is_staged()) { return nullptr; }
    return staged;
  };
  // As in v2: range i+1 is staged before range i is waited for, unless it is large or an
  // allocation failed before.
  bool prefetch             = true;
  auto const prefetch_stage = [&](std::size_t index,
                                  std::string_view id) -> std::unique_ptr<pinned_result_slice> {
    if (!prefetch) { return nullptr; }
    try {
      auto const slice = planned_view(index);
      auto const bytes = !slices.empty() && slices[index].bytes.has_value()
                           ? *slices[index].bytes
                           : device_bytes(slice, stream);
      if (bytes > prefetch_max_bytes) { return nullptr; }
      return stage(slice, id, planned_bounds(index));
    } catch (rmm::bad_alloc const& error) {
      GQE_LOG_DEBUG("send_result_views: prefetch failed ({}); sending one range at a time",
                    error.what());
    } catch (std::bad_alloc const& error) {
      GQE_LOG_DEBUG("send_result_views: prefetch failed ({}); sending one range at a time",
                    error.what());
    }
    prefetch = false;
    return nullptr;
  };

  std::int64_t sent = 0;
  std::size_t next  = 0;                        // The planned range to send next.
  std::unique_ptr<pinned_result_slice> staged;  // Range `next`, if staged ahead.
  for (; next < plan.size(); ++next) {
    auto const id = std::to_string(next);
    auto current  = std::move(staged);
    if (current == nullptr) { current = stage(planned_view(next), id, planned_bounds(next)); }
    if (current == nullptr) { break; }
    if (next + 1 < plan.size()) { staged = prefetch_stage(next + 1, std::to_string(next + 1)); }
    // The descriptor goes out only once the slice's copies completed: the node manager may read
    // the bytes as soon as it arrives.
    auto const layout = current->finish_shared();
    current.reset();
    // v2 halves a range whose IPC exceeds `max_message_bytes`, which a shared slice never is.
    // Such a range and the rest take the v2 path, so the batches stay those of v2 (review r1).
    auto const flat = rpc::make_flat_batch(
      layout.schema, layout.rows, layout.columns, [&](std::int64_t offset, std::int64_t size) {
        return std::make_shared<arrow::Buffer>(
          reinterpret_cast<std::uint8_t const*>(region.base()) + offset, size);
      });
    if (rpc::arrow_ipc_size(*flat) > max_message_bytes) {
      staged.reset();
      break;
    }
    transport.send_shared(rpc::describe_shared_slice(
      layout.offset, layout.bytes, layout.rows, *layout.schema, layout.columns));
    ++sent;
    ++evidence.shm_slices;
    evidence.sent(id, "shm", layout.rows, layout.bytes);
  }
  if (next < plan.size()) {
    // The rest, from the first range that did not go through the region, over the same views
    // and plan: cut and halved exactly as v2 cuts these rows (review r1: replanning the rest
    // changed the average row size and so the ranges).
    region.close();
    staged.reset();
    sent += send_ipc_result_views(views,
                                  slice_bytes,
                                  max_message_bytes,
                                  stream,
                                  mr,
                                  transport.send_ipc,
                                  &evidence,
                                  batch_readbacks,
                                  ipc_resume{planned, next});
  }
  evidence.end();
  return sent;
}

std::optional<result_region_writer> plan_executor::resolve_result_region(
  service::result_transport const& results)
{
  if (!results.has_region()) { return std::nullopt; }
  auto& segment      = _ctx->shared_memory_segment();
  auto const mapping = reinterpret_cast<std::uintptr_t>(segment.get_address());
  auto const size    = static_cast<std::uintptr_t>(segment.get_size());
  auto* const base   = static_cast<std::byte*>(
    results.region_handle < 0 ? nullptr : segment.get_address_from_handle(results.region_handle));
  auto const address = reinterpret_cast<std::uintptr_t>(base);
  auto const bytes   = static_cast<std::uintptr_t>(results.region_bytes);
  // Fail closed: a region outside this process's mapping of the segment is a protocol error.
  if (base == nullptr || address < mapping || address - mapping > size ||
      bytes > size - (address - mapping) || address % result_region_writer::slice_alignment != 0) {
    throw std::runtime_error(std::format(
      "ExecutePlan: the result region (handle {}, {} bytes) does not lie in the shared segment",
      results.region_handle,
      results.region_bytes));
  }
  return result_region_writer(base, results.region_bytes);
}

service::execution_result plan_executor::operator()(
  physical::identified_plan physical_plan,
  utility::uuid query_id,
  std::vector<storage::descriptor> descriptors,
  gqe::optimization_parameters opt_params,
  service::result_transport const& results,
  std::optional<storage::device_cache_scope> cache_scope)
{
  GQE_LOG_INFO("Task manager rank {} executing query {}", _rank, query_id);
  // Opt-in evidence (`GQE_EVIDENCE=1`): bracket the query with identity marks. The guard emits the
  // closing mark on every exit path and never alters the propagated exception.
  query_evidence_guard evidence_guard{query_id, opt_params.execution_backend};
  utility::nvtx_scoped_range execute_range("execute_plan");

  // Write plans (COPY) use ALL_TO_ALL so that every rank executes the write
  // task and populates its local in-memory table cache with row group references.
  // Only rank 0 actually writes data to shared memory (guarded by nvshmem_rank_zero()),
  // but all ranks create column_base references pointing to the shared objects.
  // Query plans use ROUND_ROBIN to distribute work across ranks.
  bool const is_write = physical_plan.root()->type() == physical::relation::relation_type::write;

  if (opt_params.execution_backend == execution_backend_type::qep_task_graph) {
    if (_multi_process) {
      throw std::invalid_argument(
        "QEP task-graph execution does not support multiple task manager processes");
    }
  }

  if (_multi_process) {
    auto* mp_ctx = dynamic_cast<multi_process_task_manager_context*>(_ctx);
    if (mp_ctx) {
      mp_ctx->update_scheduler(is_write ? SCHEDULER_TYPE::ALL_TO_ALL : SCHEDULER_TYPE::ROUND_ROBIN);
    }
  }

  _cache.update(std::move(descriptors));

  // P-CACHE: reads of this execution may share device columns with the other executions of the
  // same client request. Declared before the query state, so the final execution's entries are
  // dropped after every task that read them is gone, also when the execution fails.
  // Constructed after `evidence_guard` and destroyed before it, so that every cache mark of this
  // execution, including the final execution's `cache_evict` marks, lies within its `query` and
  // `query_end` marks.
  device_column_cache_execution cache_execution{
    _ctx->device_column_cache(), cache_scope, opt_params, query_id};
  if (auto* const cache = _ctx->device_column_cache();
      cache != nullptr && cache_scope.has_value() && _cache_request != cache_scope->id) {
    // The first execution of a request: its cache counters start here.
    _cache_request       = cache_scope->id;
    _cache_request_start = cache->statistics();
  }
  // P-CACHE: this execution's own counters start here (the per-execution log line below).
  std::optional<storage::detail::column_cache_statistics> cache_execution_start;
  if (auto* const cache = _ctx->device_column_cache();
      cache != nullptr && cache_scope.has_value()) {
    cache_execution_start = cache->statistics();
  }

  if (_multi_process) {
    // FIXME: Multi-GPU task migration doesn't work with zero-copy enabled.
    opt_params.read_use_zero_copy = false;
  }
  gqe::query_context query_ctx{query_id, opt_params, gqe::optimizer::optimization_configuration{}};
  gqe::context_reference ctx_ref{_ctx, &query_ctx};

  // RAII guard to unregister all tasks for this query on scope exit (success or exception).
  struct query_registration_guard {
    task_migration_service* service;
    utility::uuid query_id;
    ~query_registration_guard()
    {
      if (service) service->unregister_query(query_id);
    }
  };

  task_migration_service* migration_svc = nullptr;
  if (_multi_process) {
    auto* mp_ctx = dynamic_cast<multi_process_task_manager_context*>(_ctx);
    if (mp_ctx) migration_svc = mp_ctx->migration_service.get();
  }
  query_registration_guard guard{migration_svc, query_id};

  // Peak tracking is off unless `track_query_memory` was set when the context was created.
  // Declared before the task graph so that the graph's deallocations fall inside the frame.
  query_memory_frame memory_frame{_ctx->query_memory_statistics()};

  // Declared after `query_ctx` so the graph and all QEP-owned state are destroyed before the
  // query-owned streams they may rely on, including during exception unwinding.
  std::unique_ptr<gqe::task_graph> task_graph;
  {
    utility::nvtx_scoped_range build_range("build_task_graph");
    switch (query_ctx.parameters.execution_backend) {
      case execution_backend_type::legacy_task_graph: {
        gqe::task_graph_builder graph_builder(ctx_ref, &_cache);
        task_graph = graph_builder.build(physical_plan.root().get());
        break;
      }
      case execution_backend_type::qep_task_graph: {
        auto lowered = qep::physical_qep_transformation(
          physical_plan, &_cache, query_ctx.parameters, cache_scope.has_value());
        auto normalized = qep::pipeline_normalization(
          lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
        task_graph = qep_task_graph_transform(ctx_ref, normalized);
        break;
      }
      default: throw std::logic_error("Unsupported execution backend");
    }
  }

  {
    utility::nvtx_scoped_range exec_range("execute_task_graph");
    if (_multi_process) {
      gqe::execute_task_graph_multi_process(ctx_ref, task_graph.get());
    } else {
      gqe::execute_task_graph_single_gpu(ctx_ref, task_graph.get());
    }
  }

  if (memory_frame.is_tracking()) {
    // Profilers match the mark by name on the thread that pushed `execute_plan`. Under a CUPTI
    // NVTX subscriber, each distinct payload grows CUPTI's attribute intern table, and every later
    // GQE-domain NVTX event in the process pays for its size. See `track_query_memory`.
    auto const peak_bytes = memory_frame.peak_bytes();
    utility::nvtx_mark(
      nvtx3::event_attributes{"query_memory_peak_bytes", nvtx3::payload{peak_bytes}});
    GQE_LOG_DEBUG("Task manager rank {} query {} peak query memory {} bytes above its start",
                  _rank,
                  query_id,
                  peak_bytes);
  }

  service::execution_result result;

  {
    utility::nvtx_scoped_range output_range("collect_results");

    // QEP operations such as the Parquet writer can use dedicated query-owned streams. Drain
    // them before copying results to Arrow storage or publishing written storage through the
    // catalog.
    if (query_ctx.parameters.execution_backend == execution_backend_type::qep_task_graph) {
      query_ctx.close_and_synchronize_streams();
    }

    if (is_write) {
      // Queries that write their result to a table don't return any result rows.
      GQE_EXPECTS(
        query_ctx.parameters.execution_backend == execution_backend_type::qep_task_graph ||
          task_graph->write_statistics != nullptr,
        "Legacy write task graph did not provide a statistics manager",
        std::logic_error);
      auto statistics =
        query_ctx.parameters.execution_backend == execution_backend_type::qep_task_graph
          ? collect_qep_write_statistics(*task_graph)
          : task_graph->write_statistics->statistics();
      result.has_write_stats = true;
      result.write_stats     = rpc::serialize_table_statistics(statistics);
    } else {
      // Collect result rows for non-write queries.
      //
      // Both backends synchronize their producing streams before publishing results. Dedicated
      // query-owned streams were also drained above, so serialization can use this thread's
      // cuDF default stream.
      auto const result_stream = cudf::get_default_stream();
      auto const result_mr     = cudf::get_current_device_resource_ref();
      std::vector<cudf::table_view> result_views;
      for (auto const& root_task : task_graph->root_tasks) {
        if (root_task->result().has_value()) {
          result_views.push_back(root_task->result().value());
        }
      }

      if (!result_views.empty()) {
        // CP7 result path v3: the node manager's result region, if the request carried one.
        auto region = resolve_result_region(results);
        std::string evidence_query;
        if (utility::evidence_enabled()) {
          evidence_query = query_id.to_string();
          // CP7 E1: the region's bytes; 0 for none.
          utility::evidence_mark("result_region",
                                 evidence_query,
                                 utility::evidence_number(static_cast<std::uint64_t>(_rank)),
                                 utility::evidence_number(static_cast<std::uint64_t>(
                                   region.has_value() ? region->bytes() : 0)));
        }
        // UC08 E2: in slices, one host copy at a time (gqe/rpc/result_stream.hpp). Without a
        // region, exactly the v2 path.
        // H2 item 4: GQE_BATCH_RESULT_READBACKS.
        bool const batch_readbacks = query_ctx.parameters.batch_result_readbacks;
        auto const slices          = region.has_value() ? send_result_views(result_views,
                                                                   rpc::task_result_slice_bytes(),
                                                                   rpc::max_result_message_bytes,
                                                                   result_stream,
                                                                   result_mr,
                                                                   *region,
                                                                   results,
                                                                   evidence_query,
                                                                   batch_readbacks)
                                                        : send_result_views(result_views,
                                                                   rpc::task_result_slice_bytes(),
                                                                   rpc::max_result_message_bytes,
                                                                   result_stream,
                                                                   result_mr,
                                                                   results.send_ipc,
                                                                   batch_readbacks);
        GQE_LOG_DEBUG("Task manager rank {}: sent the result of query {} in {} slices",
                      _rank,
                      query_id,
                      slices);
      }
    }
  }

  if (memory_frame.is_tracking()) {
    // The peak through result collection, which allocates, e.g., the device copies of sliced
    // STRING columns (`compact_sliced_strings`). `query_memory_peak_bytes` above stays the peak of
    // task-graph construction and execution only.
    auto const peak_bytes = memory_frame.peak_bytes();
    utility::nvtx_mark(
      nvtx3::event_attributes{"query_memory_peak_with_results_bytes", nvtx3::payload{peak_bytes}});
    GQE_LOG_DEBUG(
      "Task manager rank {} query {} peak query memory through result collection {} bytes above "
      "its start",
      _rank,
      query_id,
      peak_bytes);
    // P-CACHE: the absolute pool peak, and its maximum over the client request's executions, for
    // the comparison with the cache on and off. Logs only: a mark per distinct payload would grow
    // CUPTI's intern table (see `track_query_memory`).
    auto const absolute_peak = memory_frame.absolute_peak_bytes();
    if (cache_scope.has_value()) {
      if (_request_scope != cache_scope->id) {
        _request_scope      = cache_scope->id;
        _request_peak_bytes = 0;
      }
      _request_peak_bytes = std::max(_request_peak_bytes, absolute_peak);
    }
    GQE_LOG_DEBUG("Task manager rank {} query {} absolute peak query memory {} bytes",
                  _rank,
                  query_id,
                  absolute_peak);
    if (cache_scope.has_value() && cache_scope->is_final) {
      auto* const cache = _ctx->device_column_cache();
      GQE_LOG_INFO(
        "Task manager rank {} request {} absolute peak query memory {} bytes; device column cache "
        "arena peak {} bytes",
        _rank,
        cache_scope->id,
        _request_peak_bytes,
        cache != nullptr ? cache->take_arena_peak_bytes() : 0);
      _request_scope.reset();
    }
  }

  if (auto* const cache = _ctx->device_column_cache();
      cache != nullptr && cache_execution_start.has_value()) {
    // P-CACHE: one line per execution that carries a cache scope, final or not, so that tests can
    // check which executions of a request had a scope (none of a recursive request's).
    auto const now = cache->statistics();
    GQE_LOG_INFO(
      "GQE_DEVICE_COLUMN_CACHE_EXECUTION query={} scope={} rank={} final={} fills={} hits={}",
      query_id,
      cache_scope->id,
      _rank,
      cache_scope->is_final,
      now.fills - cache_execution_start->fills,
      now.hits - cache_execution_start->hits);
  }
  if (auto* const cache = _ctx->device_column_cache();
      cache != nullptr && cache_scope.has_value() && cache_scope->is_final &&
      _cache_request == cache_scope->id) {
    // P-CACHE: what the client request did with the cache, over all its executions on this rank.
    // A log line, not an evidence mark: tests and A/B runs read it with the cache on and off.
    auto const now = cache->statistics();
    GQE_LOG_INFO(
      "GQE_DEVICE_COLUMN_CACHE request={} query={} rank={} fills={} hits={} string_hits={} "
      "counted_reads={} evictions={}",
      cache_scope->id,
      query_id,
      _rank,
      now.fills - _cache_request_start.fills,
      now.hits - _cache_request_start.hits,
      now.string_hits - _cache_request_start.string_hits,
      now.counted_reads - _cache_request_start.counted_reads,
      now.evictions - _cache_request_start.evictions);
    _cache_request.reset();
  }
  evidence_guard.mark_succeeded();
  return result;
}

void plan_executor::evict_tables(std::vector<std::string> const& table_names)
{
  _cache.evict(table_names);
}

void plan_executor::end_cache_scope(utility::uuid const& scope)
{
  if (auto* const cache = _ctx->device_column_cache(); cache != nullptr) {
    cache->end_scope(scope);
  }
  if (_request_scope == scope) { _request_scope.reset(); }
  if (_cache_request == scope) { _cache_request.reset(); }
}

void plan_executor::refresh_stats(std::vector<service::stats_table_write> writes,
                                  utility::uuid query_id,
                                  std::vector<storage::descriptor> descriptors,
                                  std::uint64_t epoch)
{
  // The node manager owns the statistics tables but cannot write shared row groups itself (the
  // shared write path requires a task manager's NVSHMEM rank-0 context and CUDA stream). So it
  // projects the current statistics into Arrow batches and ships them here; rank 0 publishes them
  // into the node-created shared segment via shared_in_memory_table::replace_contents(), which
  // advances the table's storage_revision. Every other rank simply reattaches to the new contents
  // on its next read of the table, when the read's descriptor carries the bumped revision (see
  // remote_table_cache::update) — so only rank 0 writes, and the data lives once in shared memory.
  //
  // (void)epoch: the previous implementation mixed `epoch` into per-refresh shared-object names to
  // avoid collisions; replace_contents now frees the prior row group before publishing, so the
  // epoch is no longer needed for naming.
  (void)epoch;
  GQE_LOG_INFO("Task manager rank {} refreshing {} stats table(s) (refresh {})",
               _rank,
               writes.size(),
               query_id);

  // Register the statistics-table descriptors so this rank can resolve them; on non-writer ranks
  // this also ensures a subsequent read reattaches to the contents rank 0 publishes below.
  _cache.update(std::move(descriptors));

  // Only rank 0 writes the shared contents; other ranks reattach via storage_revision on read.
  if (!gqe::utility::multi_process::nvshmem_rank_zero()) { return; }

  auto stream   = cudf::get_default_stream();
  auto const mr = _ctx->get_table_memory_resource(memory_kind::shared_segment{});

  for (auto const& write : writes) {
    auto table      = _cache.get_table(write.table_name);
    auto* in_memory = dynamic_cast<storage::shared_in_memory_table*>(table.get());
    if (in_memory == nullptr) {
      throw std::runtime_error(
        std::format("Stats refresh target '{}' is not a shared in-memory table", write.table_name));
    }

    if (write.arrow_ipc.empty()) {
      // Nothing to materialize (e.g. no source tables): leave the stats table empty.
      in_memory->clear_row_groups(stream, mr);
      continue;
    }

    auto batch      = deserialize_arrow_ipc(write.arrow_ipc);
    auto cudf_table = arrow_batch_to_cudf(*batch, stream);
    // replace_contents reads from this device table; make sure it is fully materialized first.
    stream.sync();
    in_memory->replace_contents(cudf_table->view(), mr, stream);
    stream.sync();
  }
}

}  // namespace gqe::task_manager
