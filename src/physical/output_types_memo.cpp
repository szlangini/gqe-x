/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <gqe/physical/relation.hpp>

namespace gqe::physical {

namespace {

/// H2 item 1: the scope that owns this thread's store, or null when none is active.
thread_local output_types_memo_scope* active_output_types_memo = nullptr;

}  // namespace

relation::~relation()
{
  if (auto* const memo = active_output_types_memo; memo != nullptr) { memo->_types.erase(this); }
}

output_types_memo_scope::output_types_memo_scope(bool enabled)
{
  if (enabled && active_output_types_memo == nullptr) {
    active_output_types_memo = this;
    _owns                    = true;
  }
}

output_types_memo_scope::~output_types_memo_scope()
{
  if (_owns && active_output_types_memo == this) { active_output_types_memo = nullptr; }
}

std::vector<cudf::data_type> output_types_of(relation const& rel)
{
  auto* const memo = active_output_types_memo;
  if (memo == nullptr) { return rel.output_data_types(); }
  if (auto const found = memo->_types.find(&rel); found != memo->_types.end()) {
    return found->second;
  }
  // Derive outside the store: the override asks for its children's types through this function,
  // which inserts them first. An exception leaves no entry, so the next request throws again.
  auto types = rel.output_data_types();
  ++memo->_derivations;
  memo->_types.emplace(&rel, types);
  return types;
}

}  // namespace gqe::physical
