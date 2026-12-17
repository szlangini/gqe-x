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

#include <gqe/optimizer/logical_optimization.hpp>

namespace gqe {
namespace optimizer {

/**
 * @brief F19a: rewrite each `STD(x)` (STDDEV_SAMP) measure of an `aggregate_relation` into two
 * aggregations of FLOAT64 sums, joined on the group keys, and a checked square root.
 *
 * The QEP aggregates compute SUM, COUNT, MIN and MAX only. For an aggregate over input `I` with
 * keys `K` and measures `M` (at least one `STD`):
 *
 * 1. `P0 = project(I)`: the keys (a constant INT32 key without GROUP BY), then every measure's
 *    argument.
 * 2. `A1 = aggregate(P0)` by the keys: `SUM(x)`, `COUNT_VALID(x)`, `MIN(x)` and `MAX(x)` of each
 *    `STD` argument.
 * 3. `J = P0 ⋈ A1` on the keys, null-safely: each input row with its group's sum and count.
 * 4. `P1 = project(J)`: the keys, `(x - sum / count)^2` for each `STD` (`x - x` in a group whose
 *    minimum equals its maximum, so a constant group has exactly 0, as DuckDB), the other
 *    arguments.
 * 5. `A2 = aggregate(P1)` by the keys (none without GROUP BY): `SUM` and `COUNT_VALID` of each
 *    squared deviation, the other measures as before.
 * 6. `P2 = project(A2)`: `stddev_sqrt(CASE WHEN n < 2 THEN NULL ELSE M2 / (n - 1) END)`.
 *
 * This is the two-pass sum of squared deviations from the group mean, numerically stable as
 * DuckDB 1.5.6's Welford update (both differ from the exact value by rounding only). DuckDB's
 * STDDEV_SAMP is NULL for fewer than two non-NULL values and raises "STDDEV_SAMP is out of range!"
 * for a non-finite result; `stddev_sqrt_expression` checks that on the device. Every row of `P0`
 * joins exactly its own group, so `A2` sees the rows of the original aggregate.
 *
 * Preconditions, checked (`std::invalid_argument` otherwise): every `STD` argument is FLOAT64 (the
 * producer casts integers to Float64), and no key is floating-point (NaN is not equal to itself in
 * the join). The rule runs after the rules that would rewrite a relation shared by two parents
 * (`P0` is the input of the join and of `A1`).
 */
class stddev_decomposition : public optimization_rule {
 public:
  stddev_decomposition(catalog const* cat) : optimization_rule(cat) {}

  [[nodiscard]] std::shared_ptr<logical::relation> apply(std::shared_ptr<logical::relation> root,
                                                         bool& rule_applied) const override;

  [[nodiscard]] logical_optimization_rule_type type() const noexcept override
  {
    return logical_optimization_rule_type::stddev_decomposition;
  }

 private:
  class apply_visitor;

  /**
   * @brief Build the replacement of `agg` (which has at least one `STD` measure).
   *
   * @throws std::invalid_argument If a `STD` argument is not FLOAT64 or a key is floating-point.
   */
  [[nodiscard]] std::shared_ptr<logical::relation> decompose(
    logical::aggregate_relation* agg) const;
};

}  // namespace optimizer
}  // namespace gqe
