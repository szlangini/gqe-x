/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#pragma once

#include <gqe/optimizer/logical_optimization.hpp>

#include <memory>
#include <unordered_map>

namespace gqe::optimizer {

/**
 * @brief Expand each FULL OUTER join into a LEFT join and the NULL-padded unmatched right rows
 * under a UNION ALL.
 *
 *     FULL(L, R, c) = LEFT(L, R, c)
 *       UNION ALL PROJECT(NULL..., R.*)(FILTER(m IS NULL)(LEFT(R, L + [m], c')))
 *
 * where `c'` is `c` with its column references remapped to the swapped inputs and `m` is a marker
 * column of L that is never NULL (`L.0 IS NULL`), so a right row that no left row matches gets a
 * NULL marker. QEP lowers no FULL join; LEFT joins, filters and UNION ALL (F3) it lowers.
 *
 * - Equality: both branches are LEFT joins, so they compare keys alike whatever the input sizes.
 *   A left-anti join would be planned as a mark join when the right input is the smaller one,
 *   whose floating-point equality does not match NaN with NaN (DuckDB does) and which rejects
 *   STRING keys (Codex F9 r1).
 * - NULL keys: the second branch keeps exactly the right rows that match no left row under the
 *   same predicate `c`, so a right row with a NULL key (which matches nothing under `=`) appears
 *   once, NULL-padded; a left row with a NULL key appears once from the first LEFT join. A
 *   null-safe key (`IS NOT DISTINCT FROM`) matches NULLs in both branches alike.
 * - Residuals: both branches use the same predicate, so a right row is in the second branch iff
 *   no left row satisfies `c` with it, and it is in the first branch iff one does.
 * - Cost: L and R feed two joins each. The expansion shares the two input relations (one logical
 *   node each, a DAG); the physical builder, the plan serialization (node IDs) and QEP lowering
 *   keep the sharing, so each input is evaluated once and read by two joins. Each join builds its
 *   own hash table (the first R, the second L), and the second also emits the matched right rows,
 *   which the filter drops.
 * - Nesting: a pass that walks the DAG as a tree visits an input below n nested expansions 2^n
 *   times. The node manager's table-name collector keeps a visited set and builds the plan strings
 *   (`to_string()`, a tree walk) only when trace logging is on; other tree walks may remain, so at
 *   most `max_nesting` FULL joins are expanded along any path (the corpus nests at most 2).
 *
 * A FULL join stays unchanged, and fails loudly in QEP lowering, if its condition contains a
 * subquery or a cast that the join AST computes in a wider type (to FLOAT32, a narrower integer or
 * fixed point; Codex F9 r1: `CAST(x AS REAL)` compared as DOUBLE), its projection is empty, a left
 * output column has a type without a NULL literal, or `max_nesting` expanded FULL joins lie below
 * it.
 *
 * The rule must run after every rule that rewrites relations in place, since those could rewrite
 * the shared inputs for one parent only; it is the last default rule.
 */
class full_join_expansion : public optimization_rule {
 public:
  explicit full_join_expansion(catalog const* cat) : optimization_rule(cat) {}

  [[nodiscard]] std::shared_ptr<logical::relation> apply(std::shared_ptr<logical::relation> root,
                                                         bool& rule_applied) const override;

  [[nodiscard]] logical_optimization_rule_type type() const noexcept override
  {
    return logical_optimization_rule_type::full_join_expansion;
  }

 private:
  /** @brief The most FULL joins expanded along one path of the plan. */
  static constexpr int max_nesting = 3;

  /** @brief Per relation: its expansion, and the expanded FULL joins along its deepest path. */
  struct expansion_cache {
    std::unordered_map<logical::relation const*, std::shared_ptr<logical::relation>> expanded;
    std::unordered_map<logical::relation const*, int> nesting;
  };

  /** @brief Expand the FULL joins of `relation` and its inputs; shared inputs are expanded once. */
  [[nodiscard]] std::shared_ptr<logical::relation> expand(
    std::shared_ptr<logical::relation> const& relation,
    expansion_cache& cache,
    bool& rule_applied) const;

  /** @brief The expansion of the FULL join `join`, or `nullptr` if it stays unchanged. */
  [[nodiscard]] std::shared_ptr<logical::relation> expand_full_join(
    logical::join_relation const& join) const;
};

}  // namespace gqe::optimizer
