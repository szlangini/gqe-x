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
#include <cudf/interop.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf/table/table.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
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
    if (!is_sliced_string) {
      columns.push_back(column);
      continue;
    }
    result.owned.push_back(std::make_unique<cudf::column>(column, stream, mr));
    columns.push_back(result.owned.back()->view());
  }
  result.view = cudf::table_view(columns);
  return result;
}

std::int64_t send_result_views(std::span<cudf::table_view const> views,
                               std::int64_t slice_bytes,
                               std::int64_t max_message_bytes,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr,
                               service::result_sink const& send_slice)
{
  GQE_EXPECTS(!views.empty(), "send_result_views: no result view", std::invalid_argument);
  std::vector<std::string> column_names;
  auto const num_cols = views[0].num_columns();
  column_names.reserve(num_cols);
  for (cudf::size_type i = 0; i < num_cols; ++i) {
    column_names.push_back(std::format("column_{}", i));
  }
  auto const to_host = [&](cudf::table_view const& view) {
    // The copies of sliced STRING columns live until the host copy is complete.
    auto const compacted = compact_sliced_strings(view, stream, mr);
    return gqe::utility::cudf_table_to_arrow(
      std::span<cudf::table_view const>(&compacted.view, 1), column_names, stream, mr);
  };
  bool const all_empty =
    std::ranges::all_of(views, [](auto const& view) { return view.num_rows() == 0; });
  if (all_empty) {
    // The schema of an empty result, as before (the node manager answers it as empty).
    send_slice(rpc::to_arrow_ipc(*to_host(views[0])));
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
  auto const send = [&](std::string ipc) { pipeline(std::move(ipc)); };

  std::int64_t sent = 0;
  for (auto const& view : views) {
    if (view.num_rows() == 0) { continue; }
    sent += rpc::send_result_slices(
      view.num_rows(),
      device_bytes(view, stream),
      slice_bytes,
      max_message_bytes,
      [&](rpc::row_range range) {
        std::array<cudf::size_type, 2> const bounds{static_cast<cudf::size_type>(range.begin),
                                                    static_cast<cudf::size_type>(range.end)};
        auto const slice = cudf::slice(view, bounds, stream).front();
        return to_host(slice);
      },
      send);
  }
  std::ignore = pipeline.finish();
  return sent;
}

service::execution_result plan_executor::operator()(
  physical::identified_plan physical_plan,
  utility::uuid query_id,
  std::vector<storage::descriptor> descriptors,
  gqe::optimization_parameters opt_params,
  service::result_sink const& send_slice,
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
        // UC08 E2: in slices, one host copy at a time (gqe/rpc/result_stream.hpp).
        auto const slices = send_result_views(result_views,
                                              rpc::task_result_slice_bytes(),
                                              rpc::max_result_message_bytes,
                                              result_stream,
                                              result_mr,
                                              send_slice);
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
