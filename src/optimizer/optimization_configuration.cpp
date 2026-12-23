/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/optimizer/optimization_configuration.hpp>

#include <algorithm>
#include <iterator>
#include <vector>

namespace gqe {
namespace optimizer {
optimization_configuration::optimization_configuration(
  std::vector<logical_optimization_rule_type> on_rules,
  std::vector<logical_optimization_rule_type> off_rules)
{
  // Enable and diable rules based on user-specified parameters
  // Make sure there is no rule overlap
  std::vector<logical_optimization_rule_type> overlap;
  std::set_intersection(on_rules.begin(),
                        on_rules.end(),
                        off_rules.begin(),
                        off_rules.end(),
                        std::back_inserter(overlap));
  if (overlap.empty()) {
    for (auto on_rule : on_rules) {
      _on_rules.push_back(on_rule);
    }
  } else {
    // If there are some overlap in on and off rules, the off rules take precedence
    GQE_LOG_WARN(
      "There are overlap in on and off optimization rules. The off-rules take precedence.");
    for (auto on_rule : on_rules) {
      if (std::find(overlap.begin(), overlap.end(), on_rule) != overlap.end())
        _on_rules.push_back(on_rule);
    }
  }
}

optimization_configuration default_optimizer_rules(bool use_partition_pruning)
{
  using rule = logical_optimization_rule_type;
  std::vector<rule> rules{
    rule::constant_folding,
    rule::projection_pushdown,
    rule::normalize_decimal_widths,
    rule::identity_project_elimination,
    rule::complex_expression_extraction_into_project,
    rule::join_predicate_extraction_into_project,
    rule::sort_fetch_to_top_k,
    rule::mean_decomposition,
    rule::string_to_int_literal,
    rule::uniqueness_propagation,
    rule::join_unique_keys,
    rule::aggregate_perfect_hash,
    rule::join_perfect_hash,
    rule::fix_partial_filter_column_references,
    // F19a: after every rule that rewrites relations in place; it shares a project between the
    // join of the group means and their aggregate (see the rule).
    rule::stddev_decomposition,
    // Last: it shares the inputs of each FULL join between two joins (see the rule).
    rule::full_join_expansion};
  if (use_partition_pruning) {
    // In the place of fix_partial_filter_column_references: after every rule that rewrites a
    // filter condition or a read's columns, before the rules that share relations (which share
    // whole filters, so a read keeps its one parent).
    *std::find(rules.begin(), rules.end(), rule::fix_partial_filter_column_references) =
      rule::partial_filter_pushdown;
  }
  return optimization_configuration(std::move(rules), {});
}
}  // namespace optimizer
}  // namespace gqe
