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

#include <gqe/expression/expression.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>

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
  apply_visitor(parents_of_reads const& parents, bool& rule_applied)
    : _parents{parents}, _rule_applied{rule_applied}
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
        partial_filter_pushdown::set_partial_filter(read, condition->clone());
        _rule_applied = true;
      }
    }
    visit_children(filter);
  }

 private:
  parents_of_reads const& _parents;
  bool& _rule_applied;
};

std::shared_ptr<gqe::logical::relation> partial_filter_pushdown::apply(
  std::shared_ptr<logical::relation> root, bool& rule_applied) const
{
  parents_of_reads parents;
  std::unordered_set<logical::relation const*> seen;
  collect_read_parents(root.get(), parents, seen);
  apply_visitor visitor{parents, rule_applied};
  root->accept(visitor);
  return root;
}

}  // namespace gqe::optimizer
