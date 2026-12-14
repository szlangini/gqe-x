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

#pragma once

#include <gqe/utility/evidence.hpp>

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <cstdint>

namespace gqe::utility {

/**
 * @brief Opt-in evidence: the per-column dispatch kind of a cuDF gather.
 *
 * `gather_strings` for strings, `gather_fixed` for fixed-width columns, `gather_other` otherwise.
 */
[[nodiscard]] inline char const* evidence_gather_kind(cudf::data_type type) noexcept
{
  if (type.id() == cudf::type_id::STRING) { return "gather_strings"; }
  return cudf::is_fixed_width(type) ? "gather_fixed" : "gather_other";
}

/**
 * @brief Opt-in evidence: one `op_dispatch` mark per column of one `cudf::gather` call.
 *
 * cuDF gathers a table column by column in order, then gathers null masks
 * (`cudf/detail/gather.cuh`, `gather` over `MapIterator`). The marks are therefore emitted
 * consecutively, in column order, immediately before the call: the k-th mark of the group
 * corresponds to the k-th column's gather launches after the last mark. A gather of zero rows
 * dispatches no column kernels, so each column then takes `op_dispatch_outcome` `skipped_empty`.
 * Inert outside an open `gqe_op` range.
 *
 * @param[in] source Gathered columns.
 * @param[in] rows Gather map size.
 */
inline void evidence_gather_dispatches(cudf::table_view const& source, std::uint64_t rows) noexcept
{
  if (!evidence_enabled()) { return; }
  for (auto const& column : source) {
    auto const* kind = evidence_gather_kind(column.type());
    if (rows == 0) {
      evidence_op_dispatch_skipped(kind, "skipped_empty");
    } else {
      evidence_op_dispatch(kind);
    }
  }
}

}  // namespace gqe::utility
