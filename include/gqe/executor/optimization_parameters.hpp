/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/types.hpp>

#include <cudf/types.hpp>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace gqe {

namespace detail {
/**
 * @brief Returns the default device memory pool size.
 *
 * @return 90% of free device memory.
 */
std::size_t default_device_memory_pool_size();

/**
 * @brief Aggregate storage for optimization parameters.
 *
 * Implementation note: Add a comment for each parameter that indicates the task subtype it affects.
 * Each paramter must have a default setting.
 *
 * @note When adding a new field:
 *       - Serialization is automatic via Boost PFR; no changes needed to
 *         @ref gqe::rpc::optimization_parameters_to_session_options or
 *         @ref gqe::rpc::apply_session_option.
 *       - Add a corresponding @c parse_env_variable call in the @c only_defaults==false
 *         branch of @ref gqe::make_optimization_parameters.
 *       - Enum-typed fields additionally require a @c to_string / @c from_string
 *         overload pair in @c gqe/types.hpp.
 */
struct optimization_parameters_data {
  // IMPORTANT: This storage type must remain a C++ aggregate (no user-provided constructors,
  // private non-static data members, base classes, or virtual functions). Boost PFR reflects it by
  // field name for optimization-parameter serialization.

  execution_backend_type execution_backend =
    execution_backend_type::legacy_task_graph;  ///< Query graph construction path. Both paths use
                                                ///< the legacy task-graph executor.
  std::size_t num_workers = 1;                  ///< Maximum number of worker threads per stage.
  int32_t num_partitions =
    8;  ///< The maximum number of read tasks that can be generated for a single table.
  std::string log_level = "info";  ///< Enable log messages for this level or higher.
  std::size_t initial_query_memory =
    10UL * 1024 * 1024 * 1024;  ///< Initial memory pool size for running queries (in bytes).
                                ///< Defaults to 10GB. In multi-GPU mode this parameter is ignored
                                ///< as symmetric memory region is not growable.
  std::optional<std::size_t> max_query_memory =
    std::nullopt;  ///< Maximum memory pool size for queries (in bytes). When nullopt, resolved to
                   ///< 90% of free device memory at allocation time. Can be set explicitly via
                   ///< GQE_MAX_QUERY_MEMORY env var.
  bool track_query_memory =
    false;  ///< Track the query memory pool's peak usage per query and report it as a GQE-domain
            ///< NVTX mark and a debug log line. Off by default because of the mark's cost under a
            ///< CUPTI NVTX subscriber, such as the gqe-bench plugin. The mark's payload differs
            ///< between queries, and CUPTI interns every distinct payload in a table that each
            ///< later NVTX event in the process scans. After tens of thousands of distinct values,
            ///< every query in that process runs measurably slower. Read when the task manager
            ///< context is created, so changing it in a session has no effect. Overridable via
            ///< GQE_TRACK_QUERY_MEMORY.
  std::size_t initial_task_manager_memory =
    10UL * 1024 * 1024 *
    1024;  ///< Initial memory pool size for task manager memory resources (in bytes). This memory
           ///< is used across queries, e.g., for in-memory tables. Defaults to 10GB.
  std::optional<std::size_t> max_task_manager_memory =
    std::nullopt;  ///< Maximum memory pool size for task manager memory resources (in bytes).
                   ///< When nullopt, each memory-resource boundary resolves its default limit.
  bool join_use_hash_map_cache =
    false;  ///< Allow multiple join tasks to reuse the same hash map. Enabling this option may
            ///< increase device-memory usage in some circumstances. Either this option or
            ///< the physical plan can enable caching. False does not override the plan.
  bool join_hash_table_once =
    true;  ///< CP8: let a QEP equality hash join (general or unique-key build) whose plan does
           ///< not request a cached hash table build its table once, in the build finalize, and
           ///< share it with every probe batch, when the table's estimate
           ///< (`qep::hash_table_once_bytes_per_row` bytes per build row) is at most
           ///< `join_hash_table_once_max_bytes`. Otherwise each probe batch builds its own table,
           ///< as before. Results are identical either way; only where and how often the table
           ///< is built changes. Overridable via GQE_JOIN_HASH_TABLE_ONCE.
  std::size_t join_hash_table_once_max_bytes =
    std::size_t{4} << 30;  ///< CP8: bound on the estimated bytes of one hash table built once per
                           ///< join (`join_hash_table_once`); a larger build keeps the per-batch
                           ///< table. 0 disables building once. Overridable via
                           ///< GQE_JOIN_HASH_TABLE_ONCE_MAX_BYTES (an unsigned decimal of at most
                           ///< INT64_MAX; another value is ignored with a warning).
  bool join_use_unique_keys = true;  ///< Allow inner join to be optimized for unique build-side
                                     ///< keys with a hashset instead of a hash multiset. Joins on
                                     ///< non-unique keys will always deactivate this optimization.
                                     ///< This selects the specialized unique-key algorithm. Use
                                     ///< join_use_perfect_hash to disable perfect hashing.
                                     ///< Disabling this option also clears optimizer-produced
                                     ///< uniqueness metadata, which QEP requires for perfect-hash
                                     ///< selection.
  // TODO: issue!340 is tracking this, we should enable this only when we know it's good for
  // performance. After adding the new rule, we can set this to true.
  bool join_use_perfect_hash =
    false;  ///< Allow inner join to be optimized for unique build-side keys with perfect hashing.
            ///< Perfect hashing requires that both sides have no nulls. Both this option
            ///< and the physical plan must enable it. False always disables perfect hashing.
  std::size_t join_probe_max_pairs =
    std::size_t{1}
    << 28;  ///< Bound on the candidate pairs of one probe slice of a QEP hash join with a residual
            ///< (F41, Prod-DS query_87); see join_probe_slice_above for when a batch is sliced.
            ///< Default 2^28: per slice two 4-byte match positions (2 GiB), and for a residual
            ///< whose operands are gathered two 8-byte operands (4 GiB) and a 1-byte mask
            ///< (0.25 GiB), 6.25 GiB; position compositions add scratch, and the surviving
            ///< positions of the batch are held besides. Must be in [1, 2^31 - 1]. Overridable via
            ///< GQE_JOIN_PROBE_MAX_PAIRS, which must be a decimal number.
  std::size_t join_probe_slice_above =
    (std::size_t{1} << 31) -
    1;  ///< A probe batch of a QEP hash join with a residual whose candidate pairs exceed this is
        ///< sliced by its probe rows, each slice probed and filtered on its own (F41). Default
        ///< 2^31 - 1: only batches whose candidates cannot become one column, which failed before
        ///< F41; any other batch, and one that cannot be sliced, runs unsliced. Lower values
        ///< exercise slicing in tests. Must be in [1, 2^31 - 1]. Overridable via
        ///< GQE_JOIN_PROBE_SLICE_ABOVE, which must be a decimal number.
  bool join_use_mark_join =
    true;  // Allow semi and anti left joins to be optimized with the mark join algorithm when the
           // LHS input is smaller than the RHS. If disabled, falls back to cuDF.
  bool use_late_materialization =
    true;  ///< Let QEP filter, aggregate-condition, join and non-terminal Top-K outputs stay
           ///< masked or indirect until a consumer materializes them. When disabled, QEP lowering
           ///< gathers each of these outputs, and every Top-K output, into an ordinary table at
           ///< the producing relation. Ignored by the legacy backend. Overridable via
           ///< GQE_USE_LATE_MATERIALIZATION.
  double join_materialization_threshold =
    0.1;  ///< QEP late materialization gathers the columns of a join output's gather source when
          ///< its output positions divided by its backing relation's rows is strictly below this
          ///< threshold, so the output stops pinning the backing relation. Duplicate positions
          ///< count, and the policy applies after residual filtering. Must be finite and in
          ///< [0, 1]. Zero disables it. Ignored by the legacy backend and by early
          ///< materialization. Overridable via GQE_JOIN_MATERIALIZATION_THRESHOLD.
  bool use_chain_tasks =
    true;  ///< CP9 C0: lower a run of QEP stateless transforms that share their partitions, where
           ///< each transform but the last has exactly one successor, into one executor task per
           ///< partition. The task calls every transform's `next` in plan order on the worker's
           ///< stream and publishes only the last result, so the intermediate task boundaries,
           ///< their stream synchronizations and their result copies go away. Results are the
           ///< same; every transform keeps its evidence ranges and marks. Ignored by the legacy
           ///< backend. Overridable via GQE_USE_CHAIN_TASKS.
  bool use_indirect_consumption =
    true;  ///< CP9 B-G3: let a QEP project whose computed operands are all indirect columns of
           ///< one gather source (a join output that late materialization left indirect) evaluate
           ///< its AST roots at the source's positions, and let a bounded hash aggregate insert
           ///< read its indirect key, value and payload columns at their positions, instead of
           ///< gathering those columns first. Only for positions without bounds checks (no outer
           ///< join null extension) and, in the project, an input without a valid mask. Results
           ///< are the same. Ignored by the legacy backend. Overridable via
           ///< GQE_USE_INDIRECT_CONSUMPTION.
  bool memoize_plan_types =
    true;  ///< H2 item 1: while one plan is parsed from Substrait (node manager) or lowered into a
           ///< task graph (QEP lowering and the legacy builder), compute each logical relation's
           ///< `data_types` and each physical relation's `output_data_types` once and reuse them
           ///< (`logical::data_types_memo_scope`, `physical::output_types_memo_scope`), instead of
           ///< deriving them again from the whole subtree at every request. The store lives on the
           ///< stack of that one parse or lowering and is gone when it returns. The plans and
           ///< therefore every result are the same. Overridable via GQE_MEMOIZE_PLAN_TYPES.
  bool cache_literal_scalars =
    true;  ///< H2 item 2: a QEP filter or project operator keeps the `cudf::scalar` of each literal
           ///< of its expressions that it built for its first batch on a worker thread, and its
           ///< later batches on that thread reuse it (`literal_scalar_cache`), instead of building
           ///< and freeing every literal scalar per batch. The scalars belong to that operator of
           ///< one query and are freed with it. Results are the same. Overridable via
           ///< GQE_CACHE_LITERAL_SCALARS.
  bool zone_map_bind_once =
    true;  ///< H2 item 3: the partition tasks split from one in-memory read share the zone-map
           ///< form of the read's partial filter and its Arrow bindings to the zone-map schema
           ///< (`zone_map_filter_memo`): it is transformed once per read and bound once per read
           ///< and equal schema, instead of once per task and row group. Each row group still
           ///< evaluates it on its own zone map. The memo belongs to that read of one query.
           ///< Pruning and results are the same. Overridable via GQE_ZONE_MAP_BIND_ONCE.
  bool batch_result_readbacks =
    true;  ///< H2 item 4: the task manager's result path reads the string offsets at a result
           ///< view's slice boundaries with one batched copy and one stream synchronization per
           ///< view (at most two), slices each view once into all its planned ranges (one null
           ///< count per nullable column and view), and copies a sliced STRING column's offsets and
           ///< characters to the host without a device copy of the slice first, rebasing the
           ///< offsets on the host. Before, each range read its offsets back one at a time, counted
           ///< its nulls and copied its sliced strings on the device. The slices' bytes, their
           ///< evidence ranges and marks are the same. Overridable via GQE_BATCH_RESULT_READBACKS.
  bool read_use_zero_copy = true;  ///< Enable zero-copy reads for in-memory table. When disabled,
                                   ///< read tasks copy input data to a temporary output buffer.
  source_reader_type source_reader =
    source_reader_type::oneshot;   ///< Storage reader family selected during QEP lowering,
                                   ///< independently of execution_backend. `legacy_task_graph`
                                   ///< ignores it, and qep_task_graph rejects deferred.
                                   ///< Overridable via GQE_SOURCE_READER.
  bool use_customized_io = false;  ///< Use the customized Parquet reader if supported.
  int32_t io_bounce_buffer_size =
    4;  ///< Size in GB per worker of the page-locked CPU memory bounce
        ///< buffer used by the customized Parquet reader. Default to 4 (GB).
  std::size_t io_auxiliary_threads =
    8;  ///< Number of auxiliary threads per worker launched by the customized Parquet reader.
  bool use_opt_type_for_single_char_col =
    true;  ///< Use optimized char type instead of string type to store single-char columns
           ///< Char type requires less memory to store and kernels on this type
           ///< are more efficient (ex. gather), but it cannot perform any string
           ///< operations (ex. `like` , `contains`).

  bool use_in_memory_table_multigpu =
    false;  ///< Restrict Parquet reads to rank zero; intended for shared-table loads.
  std::size_t io_block_size =
    2048;  ///< Size in KiB of the I/O block used by the customized Parquet reader.
  std::size_t parquet_chunk_read_size = 1ULL
                                        << 30;  ///< Size in bytes of one output chunk emitted by
                                                ///< the chunked_parquet_read_task. Splits land on
                                                ///< Parquet page boundaries. Defaults to 1 GiB.
  std::size_t parquet_pass_read_size =
    4ULL << 30;  ///< Size in bytes of compressed and decompressed data held in memory
                 ///< while chunked_parquet_read_task reads a pass of row groups.
                 ///< Defaults to 4 GiB.
  io_engine_type io_engine =
    io_engine_type::io_uring;       ///< I/O engine to use for the customized Parquet reader:
                                    ///< IO_URING or PSYNC or AUTO.
  bool io_pipelining       = true;  ///< Enable I/O pipelining for the customized Parquet reader.
  std::size_t io_alignment = 4096;  ///< Alignment in bytes for the I/O buffer used by the
                                    ///< customized Parquet reader for io_uring.
  bool use_overlap_mtx =
    true;  ///< Enable better overlap and pipelining by using locks in memory read task
  bool use_partition_pruning = true;  ///< Enable partition pruning for in-memory tables.
  bool use_runtime_join_filters =
    true;  ///< Let the completed build of an inner or (non-mark) left semi equality join pass the
           ///< min and max of one key to the oneshot in-memory read of its probe side, which then
           ///< skips the zone-map partitions outside that range (`qep::runtime_join_filter`).
           ///< Needs `use_partition_pruning`. Overridable via GQE_USE_RUNTIME_JOIN_FILTERS.
  bool use_device_column_cache =
    true;  ///< Let in-memory reads within one client query share their projected columns on the
           ///< device: the second read of the same table range (the first where the plan proves
           ///< the repeat) keeps its columns on the device, and later reads copy them device to
           ///< device instead of uploading them again (`gqe::storage::device_column_cache`). A
           ///< column read once costs nothing. No cache byte lives in the query pool: buffers
           ///< take device memory that is free beyond `device_column_cache_min_free_bytes`, so a
           ///< query that passes without the cache does not run out of memory because of it. They
           ///< add to the device's physical memory use, up to `device_column_cache_bytes`, and
           ///< never outlive the client query. A query with a recursive CTE bypasses the cache.
           ///< Overridable via GQE_USE_DEVICE_COLUMN_CACHE, which exists to turn the cache off for
           ///< tests.
  std::size_t device_column_cache_bytes =
    std::size_t{24} << 30;  ///< Hard bound on the device bytes the column cache holds, each
                            ///< buffer rounded up to 256 bytes. Not capped at half the query pool
                            ///< any more: the cache no longer lives in the pool. Overridable via
                            ///< GQE_DEVICE_COLUMN_CACHE_BYTES.
  std::size_t device_column_cache_max_entry_bytes =
    std::size_t{8} << 30;  ///< Bound on the device bytes of one cached column. Overridable via
                           ///< GQE_DEVICE_COLUMN_CACHE_MAX_ENTRY_BYTES.
  std::size_t device_column_cache_min_free_bytes =
    std::size_t{2} << 30;  ///< Device memory that stays free outside every pool after a cache
                           ///< fill, for the CUDA driver, kernels' local memory and libraries. A
                           ///< fill that would leave less is skipped. Overridable via
                           ///< GQE_DEVICE_COLUMN_CACHE_MIN_FREE_BYTES.
  std::size_t recursive_invariant_max_bytes =
    std::size_t{4} << 30;  ///< CP5a: bound on the retained shared-segment bytes (row groups,
                           ///< column buffers, null masks, zone maps, table structures and the
                           ///< allocator's overhead, measured as the segment's free-memory change)
                           ///< of the temporary tables that hold the subplans of recursive terms
                           ///< that read no work table, per client query. Each such subplan is
                           ///< computed once per query and read by every later occurrence; one
                           ///< beyond the remaining bound, or beyond half the shared segment's free
                           ///< memory, is computed at each occurrence as before. 0 computes every
                           ///< one at each occurrence. Node manager only. Overridable via
                           ///< GQE_RECURSIVE_INVARIANT_MAX_BYTES (an unsigned decimal of at most
                           ///< INT64_MAX; another value is ignored with a warning).
  bool use_shared_memory_results =
    true;  ///< CP7 result path v3: the node manager allocates one region of the node's shared
           ///< segment per execution and task manager, and each task manager copies its result
           ///< slices from the device straight into it and sends only their descriptors. The node
           ///< manager answers DoGet from the region without a copy. A result or a rest of a result
           ///< that does not fit, of a type outside the flat ones, or of a write plan takes the
           ///< gRPC path as before. Results are unchanged. Node manager only. Overridable via
           ///< GQE_RESULT_SHARED_MEMORY (false: every slice takes the gRPC path).
  std::size_t result_region_max_bytes =
    std::size_t{8} << 30;  ///< CP7: bound on the bytes of the result regions of one execution,
                           ///< over all its task managers; also at most a quarter of the
                           ///< segment's free memory and the remaining node budget. A region is
                           ///< halved until it can be allocated, down to 64 MiB; below that the
                           ///< execution gets none. Node manager only. Overridable via
                           ///< GQE_RESULT_REGION_MAX_BYTES (an unsigned decimal of at most
                           ///< INT64_MAX; another value is ignored with a warning).
  std::size_t result_region_budget_bytes =
    std::size_t{16} << 30;  ///< CP7: bound on the bytes of every live result region of the node
                            ///< (results awaiting or in DoGet, and regions held until their task
                            ///< managers are reaped). Node manager only. Overridable via
                            ///< GQE_RESULT_REGION_BUDGET_BYTES (as above).
  cudf::size_type zone_map_partition_size = 100'000;  ///< Number of rows per zone map partition.
  bool use_scan_late_materialization =
    true;  ///< Let a one-shot in-memory read with a partial filter upload the filter's columns
           ///< first, evaluate the filter on the device, and fetch its other columns only for the
           ///< surviving rows (`gqe::storage::detail::scan_late_materialization`). The read then
           ///< returns exactly the filter's survivors in their original order; the filter above the
           ///< read still runs. Overridable via GQE_USE_SCAN_LATE_MATERIALIZATION.
  double scan_gather_max_cost_ratio =
    0.5;  ///< A late-materialized column is gathered for its surviving rows by a device kernel
          ///< that reads the host row group in place when the estimated scattered PCIe bytes
          ///< (64 bytes per fixed-width value, see `scan_planning.hpp`) are at most this share of
          ///< the column's full upload; otherwise it is uploaded in full and compacted on the
          ///< device. Must be finite and in [0, 1]. Zero disables the gather. Overridable via
          ///< GQE_SCAN_GATHER_MAX_COST_RATIO.
  bool use_scan_topk_pruning =
    true;  ///< Let a one-shot in-memory read below a Top-K (or a Fetch over a Sort) on a signed
           ///< integer, date or timestamp key visit its zone-map partitions best bound first,
           ///< keep the running `offset + count`-th key of the filter's survivors, and skip the
           ///< partitions whose bound cannot reach it. Ties are kept. A read under a filter also
           ///< needs `use_scan_late_materialization`. Overridable via GQE_USE_SCAN_TOPK_PRUNING.
  bool use_lightweight_compression =
    true;  ///< CP6: writes into a catalog (non-internal) in-memory table in host memory store each
           ///< zone-map partition of a column in the smallest lightweight scheme its data allows
           ///< (`gqe::storage::lwc`: PLAIN, CONST, FOR, DICT, ALP, S_DICT, S_FOR), chosen on the
           ///< host when the table is loaded, and reads decode it on the device. The decoded
           ///< columns are byte-identical to the uncompressed ones. Needs
           ///< `zone_map_partition_size > 0`; ignored when `compression_format` is not `none`.
           ///< Only writes look at it. Overridable via GQE_USE_LIGHTWEIGHT_COMPRESSION.
  bool filter_use_like_shift_and =
    true;  ///< Allow like filter to be optimized for using shift_and in the middle patterns.
           ///< Like_shift_and requires that the max length of middle patterns is <= 64 chars.
  // TODO: issue!325 is tracking this, after adding the new rule, we can set this to true.
  bool aggregation_use_perfect_hash =
    false;                             ///< Allow aggregation to be optimized with perfect hashing.
  int32_t num_shuffle_partitions = 2;  ///< Number of shuffle partitions for shuffle join.
  bool use_ast_jit               = false;  ///< Enable JIT compilation for AST evaluation.
  double compression_ratio_threshold =
    1.0;  ///< Compression ratio threshold that determines whether to use the primary compression
          ///< algorithm to compress the columns. Below this threshold, the primary compression
          ///< algorithm will not be used. If the secondary compression is not used, the data will
          ///< be stored uncompressed. Higher ratio means better compression.
  gqe::compression_format compression_format =
    gqe::compression_format::none;       ///< Compression format for the in-memory table.
  int compression_chunk_size = 1 << 16;  ///< Size of each chunk for nvcomp Compression
  gqe::compression_format secondary_compression_format =
    gqe::compression_format::none;  ///< Compression format for the secondary compression algorithm
                                    ///< for the in-memory table.
  double secondary_compression_ratio_threshold =
    3.0;  ///< Compression ratio threshold to decide whether to use the secondary compression
          ///< algorithm to compress the columns. Below this threshold, the secondary compression
          ///< algorithm will not be considered. If the secondary compression is above this
          ///< threshold, and is at least secondary_compression_multiplier_threshold times better
          ///< than the primary compression algorithm, then the secondary compression algorithm will
          ///< be used.
  double secondary_compression_multiplier_threshold =
    1.5;  ///< This threshold is used to determine whether the secondary compression algorithm is
          ///< "better enough" to be used instead of the primary compression algorithm. If the
          ///< secondary compression ratio is at least secondary_compression_multiplier_threshold
          ///< times better than the primary compression ratio, then the secondary compression
          ///< algorithm will be used.
  gqe::decompression_backend decompression_backend =
    gqe::decompression_backend::auto_;  ///< nvCOMP decompress backend. Overridable via
                                        ///< GQE_DECOMPRESSION_BACKEND.
  bool use_cpu_compression = false;     ///< Use CPU compression for in-memory table compression.
  int compression_level    = 10;        ///< LZ4 CPU compression level (1-12). Higher values provide
                                        ///< better compression but slower compression speed.
  double in_memory_dummy_copy_multiplier =
    1.0;  ///< Target total copy multiplier for memcpy in in_memory_read_task.
          ///< Emulates slower interconnects or networks, assuming the experiment setup
          ///< uses a high-speed interconnect. Must be >= 1.0. A value of 1.0 disables
          ///< dummy memcpy work.
  gqe::decimal_type decimal_type =
    gqe::decimal_type::double_;  ///< Representation for DECIMAL values. Overridable via
                                 ///< GQE_DECIMAL_TYPE.

  // Serialization and deserialization of in-memory tables.
  bool serialize_tables_to_disk =
    false;  ///< Snapshot each in-memory table to disk after a COPY of it completes. Overridable
            ///< via GQE_SERIALIZE_TABLES_TO_DISK.
  bool deserialize_tables_from_disk =
    false;  ///< Reconstruct each in-memory table from its on-disk snapshot at CREATE TABLE time
            ///< instead of loading it from parquet. Overridable via
            ///< GQE_DESERIALIZE_TABLES_FROM_DISK.
  std::string serialized_dataset_location =
    "";  ///< Root directory for serialized snapshots. Session-only: set via SET.

  std::string sm_monitor_metric =
    "warps_active_elapsed";  ///< CUPTI PM metric SmIdleMonitor samples as the SM-utilization
                             ///< signal. One of: warps_active_elapsed, warps_active, dram.
  std::uint64_t sm_monitor_sample_interval_ns =
    1'000'000;  ///< SmIdleMonitor CUPTI PM sampling period, in nanoseconds (1 ms default).
  std::size_t sm_monitor_window_samples =
    1;  ///< Number of recent samples averaged by SmIdleMonitor::get_smoothed_sm_util().
        ///< 1 disables smoothing.
  bool sm_monitor_debug =
    false;  ///< Log the first few decoded CUPTI samples, for debugging metric selection.
  std::string sm_monitor_trace_json_file =
    "";  ///< If non-empty, append one JSON record per CUPTI sample to this file path.
  std::size_t sm_monitor_trace_max_entries =
    1'000'000;  ///< Maximum number of JSON trace records written.

  // Morsel executor specific parameters
  std::optional<cudf::size_type> morsel_max_rows =
    std::nullopt;  ///< Maximum rows per morsel. Currently this bounds table outputs emitted by
                   ///< inserted intermediate-state readers. `std::nullopt` selects
                   ///< `intermediate_state_read_task::single_output`, which emits each materialized
                   ///< input once. Count-only state emits one output regardless of the configured
                   ///< bound. A configured value must be positive.
};

}  // namespace detail

/**
 * @brief Parameters indicating which optimizations are enabled and their settings.
 *
 * Instances must be created with @ref make_optimization_parameters so the caller explicitly
 * chooses whether environment-variable overrides are loaded. Existing instances remain copyable
 * and movable.
 */
struct optimization_parameters : detail::optimization_parameters_data {
  optimization_parameters(optimization_parameters const&)            = default;
  optimization_parameters(optimization_parameters&&)                 = default;
  optimization_parameters& operator=(optimization_parameters const&) = default;
  optimization_parameters& operator=(optimization_parameters&&)      = default;

 private:
  optimization_parameters() = default;

  friend optimization_parameters make_optimization_parameters(bool only_defaults);
};

/**
 * @brief Build an @c optimization_parameters instance with in-struct defaults and optional
 *        environment variable overrides.
 *
 * @param[in] only_defaults When true, skips environment variable loading. Useful in tests.
 */
optimization_parameters make_optimization_parameters(bool only_defaults = false);

/**
 * @brief Validate cross-field constraints for a complete set of optimization parameters.
 *
 * @param[in] parameters Parameters to validate.
 *
 * @throws std::invalid_argument If a configured parameter value is invalid.
 */
void validate_optimization_parameters(optimization_parameters const& parameters);

/**
 * @brief Warn about configured optimization parameters ignored by the selected executor.
 *
 * @param[in] parameters Parameters to inspect.
 */
void warn_for_ignored_optimization_parameters(optimization_parameters const& parameters);

}  // namespace gqe
