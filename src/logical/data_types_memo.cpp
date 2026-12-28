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

#include <gqe/logical/relation.hpp>

namespace gqe::logical {

namespace {

/// H2 item 1: the scope that owns this thread's store, or null when none is active.
thread_local data_types_memo_scope* active_data_types_memo = nullptr;

/// H2 item 1: `data_types_memo_scope::hits_on_this_thread`.
thread_local std::size_t data_types_memo_hits = 0;

}  // namespace

relation::~relation()
{
  if (auto* const memo = active_data_types_memo; memo != nullptr) { memo->_types.erase(this); }
}

data_types_memo_scope::data_types_memo_scope(bool enabled)
{
  if (enabled && active_data_types_memo == nullptr) {
    active_data_types_memo = this;
    _owns                  = true;
  }
}

data_types_memo_scope::~data_types_memo_scope()
{
  if (_owns && active_data_types_memo == this) { active_data_types_memo = nullptr; }
}

std::size_t data_types_memo_scope::hits_on_this_thread() noexcept { return data_types_memo_hits; }

data_types_memo_suspension::data_types_memo_suspension() noexcept : _paused(active_data_types_memo)
{
  if (_paused != nullptr) {
    // Emptied first: a relation that changes or is destroyed while paused has no entry left.
    _paused->_types.clear();
    active_data_types_memo = nullptr;
  }
}

data_types_memo_suspension::~data_types_memo_suspension()
{
  if (_paused != nullptr) { active_data_types_memo = _paused; }
}

std::vector<cudf::data_type> data_types_of(relation const& rel)
{
  auto* const memo = active_data_types_memo;
  if (memo == nullptr) { return rel.data_types(); }
  if (auto const found = memo->_types.find(&rel); found != memo->_types.end()) {
    ++data_types_memo_hits;
    return found->second;
  }
  // Derive outside the store: the override asks for its children's types through this function,
  // which inserts them first. An exception leaves no entry, so the next request throws again.
  auto types = rel.data_types();
  ++memo->_derivations;
  memo->_types.emplace(&rel, types);
  return types;
}

}  // namespace gqe::logical
