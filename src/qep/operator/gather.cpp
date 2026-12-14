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

#include <gqe/qep/operator/gather.hpp>

#include <gqe/qep/column_materialization.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/types.hpp>

#include <algorithm>
#include <memory>
#include <utility>

namespace gqe {
namespace qep {
namespace {

/**
 * @brief Opt-in evidence: whether materialization forwards every column state unchanged.
 *
 * An unmasked relation whose columns are all direct needs no gather or compaction.
 */
[[nodiscard]] bool evidence_forwards_columns(logical_table_view const& logical) noexcept
{
  try {
    if (logical.valid_mask().has_value()) { return false; }
    for (cudf::size_type index = 0; index < logical.num_columns(); ++index) {
      if (!to_column_view(logical.column_state(index)).has_value()) { return false; }
    }
    return true;
  } catch (...) {
    utility::evidence_record_loss();
    return false;
  }
}

}  // namespace

std::unique_ptr<task> gather_task::clone() const { return std::make_unique<gather_task>(); }

std::optional<state_container> gather_task::next(state_container_view inputs,
                                                 context_reference,
                                                 query_stream const& stream_handle,
                                                 rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"qep::gather_task::next"};

  GQE_EXPECTS(std::ranges::none_of(inputs, [](auto const& slot) { return slot == nullptr; }),
              "qep::gather_task::next: input contains a null state slot");

  if (auto const evidence_rows = try_row_count(inputs); evidence_rows.has_value()) {
    // Opt-in evidence: count-only input is forwarded without device work.
    utility::evidence_op_inventory(0, "count_only_input");
    utility::evidence_op_input("count_only", static_cast<std::uint64_t>(*evidence_rows));
    utility::evidence_mark(
      "call_outcome", utility::evidence_current_task_label(), "next", "forward");
    return make_mutable_state_copy(inputs);
  }

  auto const logical = logical_table_view::try_from(inputs);
  GQE_EXPECTS(logical.has_value(),
              "qep::gather_task::next: input is not a supported relational shape");
  if (utility::evidence_enabled()) {
    // Opt-in evidence: the materialization's gather and compaction sites.
    utility::evidence_op_inventory(evidence_materialization_op_count(
      *logical, evidence_all_logical_indices(*logical), /*compacted=*/true), "view_only_input");
    evidence_logical_input(*logical);
    if (evidence_forwards_columns(*logical)) {
      utility::evidence_mark(
        "call_outcome", utility::evidence_current_task_label(), "next", "forward");
    }
  }
  column_materialization result = materialize_all_compacted_columns(*logical, stream_handle, mr);
  return std::move(result).release_column_states();
}

}  // namespace qep
}  // namespace gqe
