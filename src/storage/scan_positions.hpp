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

/**
 * @file
 * @brief Device kernels that translate between read-space positions and row ids.
 *
 * See `gqe/storage/scan_planning.hpp` for the terms. Every function launches one kernel on
 * `stream`, after uploading its segment table when it takes one, and allocates its result from
 * `mr`. Each costs O(n log s) work for `n` rows and `s` segments.
 */

#include <gqe/storage/scan_planning.hpp>

#include <cuda/stream>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace gqe::storage::detail {

/**
 * @brief The INT64 row ids of INT32 `positions` of the read space `segments`.
 *
 * @param[in] positions Positions within the space, without nulls.
 * @param[in] segments The space, ordered and starting at position zero. Must not be empty when
 * `positions` is not.
 */
[[nodiscard]] std::unique_ptr<cudf::column> scan_positions_to_row_ids(
  cudf::column_view positions,
  std::span<scan_planning::scan_segment const> segments,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief The INT32 positions of INT64 `row_ids` in the read space `segments`.
 *
 * @param[in] row_ids Row ids that all lie in the space, without nulls.
 * @param[in] segments The space. Must not be empty when `row_ids` is not.
 */
[[nodiscard]] std::unique_ptr<cudf::column> scan_row_ids_to_positions(
  cudf::column_view row_ids,
  std::span<scan_planning::scan_segment const> segments,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief For ascending `row_ids`, the index of the first row id of every slot, on the device.
 *
 * Element `g` of the INT32 result is the index of the first row id whose slot is at least `g`,
 * for `g` in `[0, num_slots]`, so slot `g` holds `[result[g], result[g + 1])`.
 */
[[nodiscard]] std::unique_ptr<cudf::column> scan_slot_bounds(cudf::column_view row_ids,
                                                             std::int32_t num_slots,
                                                             cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr);

/// The INT32 rows within their row groups of INT64 `row_ids`.
[[nodiscard]] std::unique_ptr<cudf::column> scan_local_rows(cudf::column_view row_ids,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

}  // namespace gqe::storage::detail
