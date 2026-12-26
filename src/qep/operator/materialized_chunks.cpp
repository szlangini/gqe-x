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

#include "materialized_chunks.hpp"

#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/qep/column_materialization.hpp>

#include <cudf/concatenate.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/traits.hpp>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <utility>

namespace gqe::qep::detail {

namespace {

/**
 * @brief Opt-in evidence: open the site of one `cudf::concatenate` call over `tables`.
 *
 * cuDF 26.10 concatenates each column separately (copying/concatenate.cu:564-576). A fixed-width
 * column without nulls over at most four inputs takes `for_each_concatenate`
 * (concatenate.cu:55-57, 345-348), which copies with `memcpy_batch_async` (concatenate.cu:318-319).
 * When every column takes that path, the site is a device-to-device `copy` of `part=values`.
 * Otherwise it is a compute `concatenate` site: string offsets are written by a fused kernel and
 * characters by a kernel unless large (strings/copying/concatenate.cu), and nulls or more inputs
 * select the fused fixed-width kernel. Its `op_part` marks name the values, string offsets and
 * characters of the slices, and the output null mask when any input has nulls. Reading a string
 * slice's character extent is a metadata copy. Columns without rows are not concatenated
 * (concatenate.cu:518-522), so a call without rows is `skipped_empty`. Inert without a plan or
 * without tables.
 */
void evidence_open_concatenation(utility::evidence_op_range& range,
                                 std::vector<cudf::table_view> const& tables,
                                 cuda::stream_ref stream) noexcept
{
  if (!utility::evidence_op_plan_active() || tables.empty()) { return; }
  utility::evidence_payload payload;
  bool memcpy_only         = tables.size() <= 4;
  std::uint64_t total_rows = 0;
  try {
    auto const num_columns = tables.front().num_columns();
    for (cudf::size_type i = 0; i < num_columns; ++i) {
      bool has_nulls     = false;
      std::uint64_t rows = 0;
      auto const type    = tables.front().column(i).type();
      for (auto const& table : tables) {
        auto const& column = table.column(i);
        has_nulls         = has_nulls || column.has_nulls();
        rows += static_cast<std::uint64_t>(column.size());
        auto const part = evidence_column_payload(column, stream);
        payload.values += part.values;
        payload.offsets += part.offsets;
        payload.chars += part.chars;
      }
      total_rows += rows;
      if (has_nulls && rows > 0) { payload.validity += (rows + 511) / 512 * 64; }
      memcpy_only = memcpy_only && cudf::is_fixed_width(type) && !has_nulls;
    }
  } catch (...) {
    utility::evidence_record_loss();
  }
  if (memcpy_only) {
    range.open_copy(utility::evidence_copy_direction::d2d,
                    payload.values,
                    utility::evidence_copy_part::values,
                    payload.values == 0);
  } else {
    range.open("concatenate", payload, total_rows == 0);
  }
}

/**
 * @brief Opt-in evidence: `evidence_open_concatenation` for the concatenation of `masks`.
 *
 * The single-column tables are evidence-only temporaries, built inside this function's exception
 * boundary: an allocation failure is a lost record and never reaches the engine.
 */
void evidence_open_mask_concatenation(utility::evidence_op_range& range,
                                      std::vector<cudf::column_view> const& masks,
                                      cuda::stream_ref stream) noexcept
{
  if (!utility::evidence_op_plan_active()) { return; }
  try {
    std::vector<cudf::table_view> mask_tables;
    mask_tables.reserve(masks.size());
    for (auto const& mask : masks) {
      mask_tables.push_back(cudf::table_view{{mask}});
    }
    evidence_open_concatenation(range, mask_tables, stream);
  } catch (...) {
    utility::evidence_record_loss();
  }
}

}  // namespace

materialized_chunks_result concatenate_materialized_chunks(std::vector<state_container>& chunks,
                                                           query_stream const& stream_handle,
                                                           rmm::device_async_resource_ref mr)
{
  auto const stream = stream_handle.ref();
  if (chunks.empty()) { return {}; }

  std::vector<cudf::table_view> tables;
  std::vector<cudf::column_view> masks;
  tables.reserve(chunks.size());
  for (auto const& chunk : chunks) {
    if (auto const masked = masked_table_view::try_from(chunk)) {
      tables.push_back(masked->columns);
      masks.push_back(masked->mask);
    } else {
      auto const table = to_table_view(chunk);
      GQE_EXPECTS(table.has_value(),
                  "concatenate_materialized_chunks: chunk is not a materialized table");
      tables.push_back(*table);
    }
  }
  GQE_EXPECTS(masks.empty() || masks.size() == chunks.size(),
              "concatenate_materialized_chunks: mixed masked/unmasked chunks are unsupported");

  state_container release_batch;
  release_batch.reserve(std::accumulate(
    chunks.begin(), chunks.end(), std::size_t{0}, [](std::size_t size, auto const& chunk) {
      return size + chunk.size();
    }));
  for (auto& chunk : chunks) {
    release_batch.insert(release_batch.end(),
                         std::make_move_iterator(chunk.begin()),
                         std::make_move_iterator(chunk.end()));
  }
  chunks.clear();

  // Opt-in evidence: each `cudf::concatenate` call is one site, described by
  // `evidence_open_concatenation`.
  materialized_chunks_result result;
  try {
    {
      utility::evidence_op_range evidence_columns;
      evidence_open_concatenation(evidence_columns, tables, stream);
      result.table.emplace(std::move(*cudf::concatenate(tables, stream, mr)));
    }
    if (!masks.empty()) {
      utility::evidence_op_range evidence_masks;
      evidence_open_mask_concatenation(evidence_masks, masks, stream);
      result.mask.emplace(std::move(*cudf::concatenate(masks, stream, mr)));
    }
  } catch (...) {
    // Queued reads must finish before the retained source owners unwind.
    auto const synchronization_error = cudaStreamSynchronize(stream.get());
    if (synchronization_error != cudaSuccess) { GQE_CUDA_TRY_NO_THROW(synchronization_error); }
    throw;
  }
  order_deallocation_after_stream_use(release_batch, stream_handle);
  return result;
}

std::size_t materialized_chunks_row_count(std::vector<state_container> const& chunks)
{
  std::size_t rows = 0;
  for (auto const& chunk : chunks) {
    if (auto const masked = masked_table_view::try_from(chunk)) {
      rows += static_cast<std::size_t>(masked->columns.num_rows());
    } else {
      auto const table = to_table_view(chunk);
      GQE_EXPECTS(table.has_value(),
                  "materialized_chunks_row_count: chunk is not a materialized table");
      rows += static_cast<std::size_t>(table->num_rows());
    }
  }
  return rows;
}

std::size_t evidence_materialized_chunks_op_count(
  std::vector<state_container> const& chunks) noexcept
{
  try {
    if (chunks.empty()) { return 0; }
    bool const masked = masked_table_view::try_from(chunks.front()).has_value();
    return masked ? 2 : 1;
  } catch (...) {
    utility::evidence_record_loss();
    return 0;
  }
}

}  // namespace gqe::qep::detail
