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

#include <gqe/catalog.hpp>
#include <gqe/optimizer/logical_optimization.hpp>

namespace gqe {
namespace optimizer {

/**
 * @brief Copy the condition of a filter directly above a read into the read's partial filter.
 *
 * P-PRUNE. The partial filter is a pruning hint for zone-map partition pruning of in-memory
 * tables; the filter relation stays and still filters every row. A Substrait producer sets it
 * through `ReadRel.filter` only if its table source reports filter pushdown (gqe-cli's own client
 * does, the harness batch client does not), so this rule makes the engine set it itself.
 *
 * Applies to a filter whose input is a read relation that
 *
 * - has this filter as its only parent (a read shared by several parents keeps no partial filter),
 * - has no partial filter and no subqueries yet (a producer's `ReadRel.filter` is kept),
 * - projects at least one column (a zero-projection read is count-only), and
 * - whose condition contains no subquery expression (a partial filter with a subquery means
 *   partition-column pruning, which in-memory reads reject).
 *
 * The copied condition is rewritten from the read's projected columns to base-table column
 * positions, the positions of a producer's `ReadRel.filter`; a read whose projected column is not
 * in the catalog's schema of the table gets none. `fix_partial_filter_column_references` must not
 * run after it: it would replace a producer's `ReadRel.filter` by the parent filter's condition.
 *
 * `default_optimizer_rules` (optimization_configuration.hpp) runs the rule in the place of
 * `fix_partial_filter_column_references` when `use_partition_pruning` (GQE_USE_PARTITION_PRUNING)
 * is on, the default.
 */
class partial_filter_pushdown : public optimization_rule {
 public:
  explicit partial_filter_pushdown(catalog const* cat) : optimization_rule(cat) {}

  std::shared_ptr<logical::relation> apply(std::shared_ptr<logical::relation> root,
                                           bool& rule_applied) const override;

  [[nodiscard]] logical_optimization_rule_type type() const noexcept override
  {
    return logical_optimization_rule_type::partial_filter_pushdown;
  }

 private:
  class apply_visitor;
};

}  // namespace optimizer
}  // namespace gqe
