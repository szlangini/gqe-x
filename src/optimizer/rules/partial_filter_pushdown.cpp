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

#include <gqe/optimizer/rules/partial_filter_pushdown.hpp>

#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace gqe::optimizer {

namespace {

using parents_of_reads =
  std::unordered_map<logical::read_relation const*, std::unordered_set<logical::relation const*>>;

/// The distinct parents (through a child or a subquery edge) of every read relation in the plan.
/// The plan may be a DAG; every node is expanded once.
void collect_read_parents(logical::relation* rel,
                          parents_of_reads& parents,
                          std::unordered_set<logical::relation const*>& seen)
{
  if (!seen.insert(rel).second) { return; }
  auto const note = [&](logical::relation* input) {
    if (input->type() == logical::relation::relation_type::read) {
      parents[static_cast<logical::read_relation const*>(input)].insert(rel);
    }
    collect_read_parents(input, parents, seen);
  };
  for (auto* child : rel->children_unsafe()) {
    note(child);
  }
  for (auto* subquery : rel->subqueries_unsafe()) {
    note(subquery);
  }
}

}  // namespace

class partial_filter_pushdown::apply_visitor : public gqe::logical::relation_visitor {
 public:
  apply_visitor(partial_filter_pushdown const& rule,
                parents_of_reads const& parents,
                bool& rule_applied)
    : _rule{rule}, _parents{parents}, _rule_applied{rule_applied}
  {
  }

  void visit(gqe::logical::filter_relation* filter) override
  {
    auto const children = filter->children_unsafe();
    if (children.size() == 1 &&
        children[0]->type() == gqe::logical::relation::relation_type::read) {
      auto* const read      = static_cast<gqe::logical::read_relation*>(children[0]);
      auto const* condition = filter->condition();
      // A read shared by several parents would get one parent's condition and prune rows that the
      // others need: only a read whose only parent is this filter.
      auto const parents     = _parents.find(read);
      bool const only_parent = parents != _parents.end() && parents->second.size() == 1 &&
                               parents->second.contains(filter);
      if (only_parent && read->partial_filter_unsafe() == nullptr &&
          read->subqueries_unsafe().empty() && !read->column_names().empty() &&
          condition != nullptr && !gqe::contains_subquery(condition)) {
        auto hint = to_base_columns(*read, *condition);
        if (hint) {
          partial_filter_pushdown::set_partial_filter(read, std::move(hint));
          _rule_applied = true;
        }
      }
    }
    visit_children(filter);
  }

 private:
  /// The filter's condition over the read's projected columns, rewritten to base-table column
  /// positions (the positions of a producer's `ReadRel.filter`); nullptr if a projected column is
  /// not in the catalog's table schema, or the table is unknown.
  [[nodiscard]] std::unique_ptr<gqe::expression> to_base_columns(
    gqe::logical::read_relation const& read, gqe::expression const& condition) const
  {
    auto const* const catalog = _rule.get_catalog();
    if (catalog == nullptr) { return nullptr; }
    std::vector<std::string> base_columns;
    try {
      base_columns = catalog->column_names(read.table_name());
    } catch (std::exception const&) {
      return nullptr;
    }
    auto const projected = read.column_names();
    bool mapped          = true;
    // `clone()` copies the whole tree (expression copy construction clones every child), so the
    // hint is private to the read. It is remapped in place: a column reference is replaced by one
    // with the base position, every other node is kept (nullptr), so the work is linear in the
    // size of the condition and the filter's own condition is not modified.
    auto modifier = [&](gqe::expression* expression,
                        [[maybe_unused]] std::vector<cudf::data_type> const& column_types)
      -> std::unique_ptr<gqe::expression> {
      if (expression->type() != gqe::expression::expression_type::column_reference) {
        return nullptr;
      }
      auto const index = static_cast<gqe::column_reference_expression*>(expression)->column_idx();
      if (index < 0 || static_cast<std::size_t>(index) >= projected.size()) {
        mapped = false;
        return nullptr;
      }
      auto const it = std::find(base_columns.begin(), base_columns.end(), projected[index]);
      if (it == base_columns.end()) {
        mapped = false;
        return nullptr;
      }
      return std::make_unique<gqe::column_reference_expression>(
        static_cast<cudf::size_type>(std::distance(base_columns.begin(), it)));
    };
    auto hint = condition.clone();
    auto root = _rule.rewrite_expression(hint.get(), modifier, transform_direction::DOWN);
    if (root) { hint = std::move(root); }
    return mapped ? std::move(hint) : nullptr;
  }

  partial_filter_pushdown const& _rule;
  parents_of_reads const& _parents;
  bool& _rule_applied;
};

std::shared_ptr<gqe::logical::relation> partial_filter_pushdown::apply(
  std::shared_ptr<logical::relation> root, bool& rule_applied) const
{
  parents_of_reads parents;
  std::unordered_set<logical::relation const*> seen;
  collect_read_parents(root.get(), parents, seen);
  apply_visitor visitor{*this, parents, rule_applied};
  root->accept(visitor);
  return root;
}

}  // namespace gqe::optimizer
