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

#include <cuda/stream>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>

namespace gqe {

class expression;

namespace qep {

/**
 * @brief The bounds of one build-side join key, passed sideways to a probe-side read (CP3
 * runtime join filter).
 *
 * QEP lowering binds one filter to the build task of an eligible equality join (inner, or a
 * non-mark left semi join, with NULLs unequal) and to the oneshot in-memory read whose rows reach
 * only that join's probe, on its streaming side, with the key column unchanged
 * (`physical_qep_transformation`). The build task's `finalize`, which runs once per fold after
 * every `next`, publishes the minimum and maximum of the complete build's non-null keys. The read
 * consults the filter once, in `initialize`, and adds `key >= min AND key <= max` to its zone-map
 * partial filter. Partitions whose zone-map range is disjoint hold no row that can match, so
 * skipping them cannot change the join's result; rows are never filtered.
 *
 * Publication and consultation are synchronized by a mutex. A read that initializes before the
 * build publishes reads every partition, as without a filter. A build without a non-null key
 * publishes no bounds.
 *
 * # Single publication
 *
 * A filter is published at most once: lowering creates it per execution and binds it to one build
 * task, whose fold finalizes once, after every `next`. Reads take a snapshot of the bounds in
 * `initialize`, which a later publication cannot revoke, so the invariant is what makes the bounds
 * cover every build row a pruning read is joined with. As a safeguard, any second publication, with
 * or without bounds, withdraws them for every read that initializes afterwards.
 */
class runtime_join_filter {
 public:
  /** @brief One bound, of the C++ type of the key's `cudf::type_id`. */
  using bound = std::variant<std::int32_t, std::int64_t, cudf::timestamp_D, std::string>;

  /** @brief The inclusive range of the build's non-null keys. */
  struct bounds {
    bound min;  ///< Smallest non-null build key.
    bound max;  ///< Largest non-null build key.

    bool operator==(bounds const&) const = default;
  };

  /**
   * @brief Construct an unpublished filter.
   *
   * @param[in] key_type The key type, for which `supports` holds.
   * @param[in] build_key_position Position of the key among the build task's key columns.
   *
   * @throws std::invalid_argument If the type is unsupported or the position is negative.
   */
  runtime_join_filter(cudf::data_type key_type, cudf::size_type build_key_position);

  runtime_join_filter(runtime_join_filter const&)            = delete;
  runtime_join_filter& operator=(runtime_join_filter const&) = delete;

  /**
   * @brief Whether a key type has exact zone-map bounds and a zone-map literal: INT32, INT64,
   * TIMESTAMP_DAYS and STRING (bytewise order, as cuDF's `string_view::compare` and Arrow).
   */
  [[nodiscard]] static bool supports(cudf::data_type type) noexcept;

  /** @brief The key type. */
  [[nodiscard]] cudf::data_type key_type() const noexcept { return _key_type; }

  /** @brief Position of the key among the build task's key columns. */
  [[nodiscard]] cudf::size_type build_key_position() const noexcept { return _build_key_position; }

  /**
   * @brief Compute the bounds of the complete build's keys on the device and publish them.
   *
   * One opt-in evidence site of kind `minmax` (`cudf::minmax`, then the host reads of its two
   * scalars), skipped when `keys` is absent, empty or entirely NULL; then no bounds are published
   * (the publication still counts for the single-publication safeguard).
   *
   * @param[in] keys The build's key column, or `std::nullopt` for a build without a relation.
   * @param[in] stream Stream of the build's finalization.
   * @param[in] mr Resource of the two temporary scalars.
   *
   * @throws std::invalid_argument If the column type differs from `key_type()`.
   */
  void publish(std::optional<cudf::column_view> const& keys,
               cuda::stream_ref stream           = cudf::get_default_stream(),
               rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

  /** @brief How the reads bound to this filter used it (`record_use`), summed over the reads. */
  struct use_statistics {
    std::uint64_t applied_reads    = 0;  ///< Reads that pruned with the published bounds.
    std::uint64_t unapplied_reads  = 0;  ///< Reads without bounds or pruning: read everything.
    std::uint64_t partitions_total = 0;  ///< Partitions of the applied reads' row groups.
    std::uint64_t partitions_kept  = 0;  ///< Of those, the partitions the reads kept.
    std::uint64_t rows_total       = 0;  ///< Rows of the applied reads' row groups.
    std::uint64_t rows_kept        = 0;  ///< Of those, the rows the reads kept.

    bool operator==(use_statistics const&) const = default;
  };

  /**
   * @brief Record one read's use of the filter, in its `initialize`. A read applies the filter when
   * its published range became a conjunct of the read's zone-map filter (taken in the same
   * `initialize`, so a publication racing it is not counted) and pruning is on. Partitions are
   * counted in `zone_map_partition_size` rows (one per row group without a zone map); the kept
   * counts are those of the read's whole partial filter, of which this filter's range is a
   * conjunct.
   */
  void record_use(bool applied,
                  std::uint64_t partitions_total,
                  std::uint64_t partitions_kept,
                  std::uint64_t rows_total,
                  std::uint64_t rows_kept) const;

  /** @brief The recorded uses (for diagnostics and tests). */
  [[nodiscard]] use_statistics statistics() const;

  /** @brief The published bounds, or `std::nullopt` before or without a publication. */
  [[nodiscard]] std::optional<bounds> published() const;

  /**
   * @brief The zone-map predicate of the published bounds on a base-table column.
   *
   * @param[in] table_column_index Base-table column index of the probe key, as the column
   * references of a read's partial filter (`fix_partial_filter_column_references`).
   *
   * @return `column >= min AND column <= max`, or nullptr without published bounds.
   */
  [[nodiscard]] std::unique_ptr<gqe::expression> predicate(
    cudf::size_type table_column_index) const;

 private:
  cudf::data_type _key_type;
  cudf::size_type _build_key_position;
  mutable std::mutex _mutex;           ///< Guards the members below.
  bool _is_published = false;          ///< Whether `publish` ran.
  std::optional<bounds> _bounds;       ///< The bounds; withdrawn by a second publication.
  mutable use_statistics _statistics;  ///< See `record_use`.
};

/**
 * @brief A build task that can publish a runtime join filter. Clones share the bound filter.
 */
class runtime_join_filter_producer {
 public:
  virtual ~runtime_join_filter_producer() = default;

  /** @brief Bind the filter that `finalize` publishes, or clear it. */
  void bind_runtime_join_filter(std::shared_ptr<runtime_join_filter> filter) noexcept
  {
    _runtime_join_filter = std::move(filter);
  }

  /** @brief The bound filter, or nullptr. */
  [[nodiscard]] std::shared_ptr<runtime_join_filter> const& runtime_join_filter_binding()
    const noexcept
  {
    return _runtime_join_filter;
  }

 protected:
  runtime_join_filter_producer()                                               = default;
  runtime_join_filter_producer(runtime_join_filter_producer const&)            = default;
  runtime_join_filter_producer& operator=(runtime_join_filter_producer const&) = default;

 private:
  std::shared_ptr<runtime_join_filter> _runtime_join_filter;
};

}  // namespace qep
}  // namespace gqe
