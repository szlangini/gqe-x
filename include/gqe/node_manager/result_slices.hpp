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

#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace gqe::node_manager {

/**
 * @brief The size of one result message that DoGet aims for: 64 MiB, well below the 512 MiB that
 * GQE's clients decode per Flight message (F15, KNOWN-GQE-LIMITS B-17).
 */
inline constexpr std::int64_t default_result_slice_bytes = std::int64_t{64} << 20;

/**
 * @brief The slice size of DoGet: @ref default_result_slice_bytes, or the positive integer in the
 * environment variable `GQE_TEST_RESULT_SLICE_BYTES`. The variable is an internal test hook (the
 * Flight test harness sets it so that small fixture results arrive in several messages), not a
 * configuration parameter. Read once per process.
 */
[[nodiscard]] std::int64_t result_slice_bytes();

/**
 * @brief Splits @p batch into consecutive zero-copy slices (`RecordBatch::Slice`) of at most
 * @p max_bytes referenced buffer bytes each, in row order; a single row larger than @p max_bytes
 * is a slice of its own.
 *
 * The rows of the slices, concatenated, are exactly the rows of @p batch in order. A batch without
 * rows, one that already fits, or one with a dictionary column (anywhere in its types) is returned
 * unchanged as the only slice (DoGet then sends one message, as before F15). Every slice of a
 * dictionary column would reference, and send, the whole dictionary; GQE's results hold no
 * dictionary columns (no engine path encodes a result column, the loader types are plain). The size
 * of a slice is `arrow::util::ReferencedBufferSize`, so a string column counts the characters its
 * rows reference; if Arrow cannot size a slice, the slice is cut at the batch's average row size.
 *
 * @param[in] batch The merged result batch. Must not be null.
 * @param[in] max_bytes The size limit of one slice. Must be positive.
 * @throws std::invalid_argument if @p batch is null or @p max_bytes is not positive.
 */
[[nodiscard]] std::vector<std::shared_ptr<arrow::RecordBatch>> slice_result(
  std::shared_ptr<arrow::RecordBatch> batch, std::int64_t max_bytes);

}  // namespace gqe::node_manager
