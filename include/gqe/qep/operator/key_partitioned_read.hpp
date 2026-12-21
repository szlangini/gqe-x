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

#include <gqe/qep/task.hpp>
#include <gqe/qep/traits/static_iterate_split_trait.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace gqe {
namespace qep {

/**
 * @brief The static row widths of a key-partitioned read's stage (UC08 E1, E1 r4).
 *
 * Pipeline normalization computes them from the lowered output types: fixed-width columns by
 * their size, STRING columns as 16 bytes.
 */
struct key_partition_spec {
  std::vector<cudf::size_type> key_columns;  ///< Reader-input columns of the grouping keys.
  std::size_t input_row_bytes;               ///< W_in: the fold result's row.
  std::size_t projected_row_bytes;           ///< W_proj: the partial aggregate's input row.
  std::size_t sparse_row_bytes;  ///< A: the partial's sparse result bytes per input row.
};

/**
 * @brief The one partitioning decision of a key-partitioned read, shared by its splits (R1).
 *
 * The first split to initialize decides under `std::call_once`; the decision is a pure function of
 * the input row count R and per-query constants (the budget and the worker count). Every split
 * then checks that it saw the same R and budget, or throws `std::logic_error`.
 */
class key_partition_decision {
 public:
  /** @brief The decision for one plan. */
  struct outcome {
    cudf::size_type rows;           ///< R.
    std::uint64_t budget_bytes;     ///< B.
    cudf::size_type live_chains;    ///< m = min(num_workers, split count).
    std::uint64_t estimate_bytes;   ///< E.
    cudf::size_type partitions;     ///< P; 1 when unpartitioned.
    bool bound_exceeded;            ///< ceil(E * m / B) exceeded the split count.
  };

  /**
   * @brief Decide once, or check a later split's inputs against the decision.
   *
   * @param[in] rows R, as this split sees it.
   * @param[in] partitionable Whether the input shape can be partitioned (a plain table).
   * @param[in] budget_bytes Computes B; called once, by the deciding split only (the
   *   auto-derived pool size depends on the free memory at the time of the call).
   * @param[in] live_chains m, as this split computes it.
   * @param[in] spec The static widths.
   * @param[in] split_count The number of splits.
   *
   * @throws std::logic_error If a later split saw another R, shape, worker count or split count.
   */
  [[nodiscard]] outcome decide(cudf::size_type rows,
                               bool partitionable,
                               std::function<std::uint64_t()> const& budget_bytes,
                               cudf::size_type live_chains,
                               key_partition_spec const& spec,
                               cudf::size_type split_count);

 private:
  std::once_flag _once;
  outcome _outcome{};
  bool _partitionable           = false;
  cudf::size_type _split_count  = 0;
};

/**
 * @brief Compute P for a stage (exposed for tests): unpartitioned (1) when E * m <= B, otherwise
 * min(split_count, max(2, ceil(E * m / B))), with E = R * (W_proj + A + 12) + 5 * R * m.
 */
[[nodiscard]] key_partition_decision::outcome decide_key_partitions(cudf::size_type rows,
                                                                    std::uint64_t budget_bytes,
                                                                    cudf::size_type live_chains,
                                                                    key_partition_spec const& spec,
                                                                    cudf::size_type split_count);

/**
 * @brief Read a fold result for a byte-amplifying project and hash partial aggregate in
 * key-disjoint chunks (UC08 E1; experiment/design/UC08-OOM.md, E1 r4).
 *
 * Pipeline normalization inserts this reader instead of a `single_output`
 * `intermediate_state_read_task` only behind its static gate. The static task-graph builder lowers
 * it into `split_count` (16) chains (`fixed_split_count`), whatever `num_partitions` is.
 *
 * Each split emits exactly one chunk. The splits share one `key_partition_decision`:
 * - Unpartitioned (E * m <= B, or an input that is not a plain table): split 0 passes the whole
 *   input through, as `single_output` does; the other splits emit a zero-row chunk of the same
 *   shape.
 * - Partitioned: split i < P emits the rows whose key hash lands in partition i, an owned copy
 *   of those rows; splits >= P emit a zero-row chunk. The hash is cuDF's row hasher
 *   (`murmurhash3_x86_32`, the hasher family of GQE's hash groupby, so equal keys, NULLs included,
 *   hash equally) with its own seed; the partition comes from the hash's high bits,
 *   `(h * P) >> 32`.
 *
 * The budget B is `GQE_TEST_KEY_PARTITION_BUDGET_BYTES` (test only), or the query memory pool / 8:
 * the task manager's pool size, else `max_query_memory`, else the auto-derived default. With W
 * workers at most m = min(W, split_count) chains are live, so the stage holds about B (R3).
 */
class key_partitioned_read_task final : public iterate_task, public static_iterate_split_trait {
 public:
  /** @brief The number of splits a gated reader lowers into. */
  static constexpr cudf::size_type split_count = 16;

  /** @brief The hash seed (the groupby uses cuDF's default seed). */
  static constexpr std::uint32_t hash_seed = 0x2545F491u;

  /**
   * @brief Construct the unsplit reader with a fresh decision.
   *
   * @throws std::invalid_argument If `spec` has no key columns.
   */
  explicit key_partitioned_read_task(key_partition_spec spec);

  /** @brief Construct split `split_index` of `split_total`, sharing `decision`. */
  key_partitioned_read_task(key_partition_spec spec,
                            std::shared_ptr<key_partition_decision> decision,
                            cudf::size_type split_index,
                            cudf::size_type split_total);

  /** @brief The static widths and key columns. */
  [[nodiscard]] key_partition_spec const& spec() const noexcept { return _spec; }

  /** @copydoc iterate_task::initialize */
  [[nodiscard]] state_container initialize(
    state_container_view inputs,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /** @copydoc iterate_task::next */
  [[nodiscard]] std::optional<state_container> next(
    state_container_view iterator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @brief A copy. The unsplit reader's copy gets a fresh decision; a split's copy is the same
   * split, sharing its decision.
   */
  [[nodiscard]] std::unique_ptr<task> clone() const override;

  /** @copydoc static_iterate_split_trait::fixed_split_count */
  [[nodiscard]] std::optional<cudf::size_type> fixed_split_count() const noexcept override
  {
    return split_count;
  }

  /** @copydoc static_iterate_split_trait::max_splits */
  [[nodiscard]] cudf::size_type max_splits() const noexcept override { return split_count; }

  /** @copydoc static_iterate_split_trait::split */
  [[nodiscard]] std::unique_ptr<iterate_task> split(cudf::size_type split_idx,
                                                    cudf::size_type total_splits) const override;

 private:
  key_partition_spec _spec;
  std::shared_ptr<key_partition_decision> _decision;
  cudf::size_type _split_index = 0;
  cudf::size_type _split_total = 1;
  bool _is_split               = false;
};

}  // namespace qep
}  // namespace gqe
