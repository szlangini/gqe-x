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
 * @brief CP4 top-k threshold feedback: the hint QEP lowering gives a read below a Top-K.
 *
 * A read whose rows reach a Top-K (or a Fetch over a Sort) only through projections and at most
 * one filter may skip the zone-map partitions that cannot hold one of the first `limit` rows by
 * the first sort key: once `limit` surviving rows with a non-null key are known, a partition whose
 * best key bound is strictly worse than the `limit`-th best of them holds no row that the Top-K
 * keeps, except ties, which the rule keeps. Rows with a NULL key rank as `null_precedence` says;
 * a partition holding NULL keys is never skipped when NULLs rank first.
 *
 * The rows of the read's other partitions are emitted unchanged, so the operators above see a
 * subset of the plain read that holds every row of the result, in the plain read's row order.
 */

#include <gqe/expression/expression.hpp>
#include <gqe/storage/scan_planning.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace gqe::storage {

/**
 * @brief What a Top-K above a read needs of it.
 */
struct scan_topk_hint {
  std::size_t position = 0;  ///< The read output position of the first sort key.

  cudf::order order = cudf::order::ASCENDING;  ///< The key's sort order.

  cudf::null_order null_precedence = cudf::null_order::AFTER;  ///< Its NULL order.

  std::int64_t limit = 0;  ///< Rows the result needs from the start: offset + count. Positive.

  /// The condition of the filter between the read and the Top-K, over the read's output
  /// positions, or null without a filter. The read applies the hint only if it emits exactly this
  /// filter's survivors (its partial filter is the same condition).
  std::shared_ptr<gqe::expression const> filter;

  /// Whether NULL keys rank before every non-NULL key in the sorted output.
  [[nodiscard]] bool nulls_rank_first() const noexcept
  {
    return scan_planning::nulls_rank_first(order == cudf::order::DESCENDING,
                                           null_precedence == cudf::null_order::BEFORE);
  }
};

/**
 * @brief A source task that can apply a `scan_topk_hint`.
 */
class topk_prunable_source {
 public:
  virtual ~topk_prunable_source() = default;

  /**
   * @brief Set the hint, or clear it. Splits and clones keep it.
   */
  virtual void set_scan_topk_hint(std::optional<scan_topk_hint> hint) noexcept = 0;
};

}  // namespace gqe::storage
