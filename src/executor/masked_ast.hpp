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
#include <cuda/stream>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
namespace gqe::detail {
/**
 * @brief Evaluate a Boolean AST into a nonnullable BOOL8 keep mask.
 *
 * Selection must be a row-aligned BOOL8 mask. False and null entries reject rows.
 * The result is an owning keep mask. Only selected rows with valid, true expression results
 * survive. `expected_type` must be BOOL8, which this function checks before evaluation.
 *
 * Returns null if the parser output type differs from `expected_type` or the plan has no
 * operators. Blocks use at most 128 threads and shrink to fit
 * the device shared-memory limit. Inputs, selection, and literal owners must survive stream work.
 * Work is O(n * k) and scratch is O(k) per thread
 * for n rows and k AST intermediates.
 *
 * @throws std::logic_error If `expected_type` or selection is not BOOL8, or selection row count
 * differs from the table.
 * @throws std::runtime_error If nonempty input requires more shared memory for one thread
 * than the device permits per block.
 */
[[nodiscard]] std::unique_ptr<cudf::column> masked_filter_ast(
  cudf::table_view table,
  cudf::ast::expression const& expression,
  cudf::column_view selection,
  cudf::data_type expected_type,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);
/**
 * @brief Evaluate a fixed-width AST into a column with rejected rows marked null.
 *
 * Selection must be a row-aligned BOOL8 mask. False and null entries reject rows. Selected
 * rows retain expression null semantics. The result owns its data; callers must retain the
 * upstream selection for subsequent operators.
 *
 * Returns null if the parser output type differs from `expected_type`, the output is not
 * fixed-width, or the plan has no operators. Blocks use at most 128 threads and shrink to fit
 * the device shared-memory limit. Inputs, selection, and literal owners must survive stream work.
 * Work is O(n * k) and scratch is O(k) per thread
 * for n rows and k AST intermediates.
 *
 * @throws std::logic_error If selection is not BOOL8 or its row count differs from the table.
 * @throws std::runtime_error If nonempty input requires more shared memory for one thread
 * than the device permits per block.
 */
[[nodiscard]] std::unique_ptr<cudf::column> masked_projection_ast(
  cudf::table_view table,
  cudf::ast::expression const& expression,
  cudf::column_view selection,
  cudf::data_type expected_type,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);
/**
 * @brief Evaluate an AST over every row, as `cudf::compute_column` does, without cuDF's context.
 *
 * The result is byte-identical to `cudf::compute_column(table, expression, stream, mr)`. That
 * covers the output type, nullability, null count, the validity bits and the data of every valid
 * row. The body is the non-JIT branch of cuDF's `compute_column`, using the same parser, evaluator
 * and output writer. The kernel is GQE's own `gqe_ast_compute_column_kernel`.
 *
 * `cudf::compute_column` first calls `cudf::get_context()`, which builds cuDF's process-wide
 * context, including `rtcx::initialize()` and `initialize_jit()`, only to read
 * `LIBCUDF_JIT_ENABLED`. This function never builds that context while cuDF's JIT is off.
 *
 * It delegates to `cudf::compute_column` in these cases.
 * - `LIBCUDF_JIT_ENABLED` holds one of cuDF's true values, read once per process.
 * - The expression uses an approximate math operator (POW, EXP, LOG, CBRT, trigonometric or
 *   hyperbolic functions). GQE never emits these, and their results may depend on the toolkit.
 * - Null analysis or parsing throws a `std::logic_error`. cuDF rethrows the same exception.
 * - One thread's AST scratch exceeds the device's shared memory per block.
 * - The parser output type is not fixed-width.
 *
 * Work is O(n * k) and scratch is O(k) per thread for n rows and k AST intermediates.
 *
 * @param table The input columns referenced by `expression`.
 * @param expression The AST to evaluate.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned column and the AST plan.
 *
 * @return The evaluated column.
 */
[[nodiscard]] std::unique_ptr<cudf::column> compute_ast_column(
  cudf::table_view const& table,
  cudf::ast::expression const& expression,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);
/**
 * @brief Evaluate an AST with GQE's kernel, or decline.
 *
 * This is the GQE path of `compute_ast_column`. It returns null in exactly the cases in which
 * `compute_ast_column` delegates to `cudf::compute_column`, and it never builds cuDF's context. A
 * non-null result therefore means that GQE handled the expression natively, which lets tests tell
 * the two paths apart. GQE's kernel runs only for nonempty inputs. An empty input returns an empty
 * column without a launch, as in cuDF. Declining costs no device work beyond the AST analysis that
 * cuDF repeats.
 *
 * @param table The input columns referenced by `expression`.
 * @param expression The AST to evaluate.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned column and the AST plan.
 *
 * @return The evaluated column, or null if the expression must be delegated to cuDF.
 */
#ifdef GQE_ENABLE_FAULT_INJECTION
/**
 * @brief Test support: the number of `compute_ast_column` results produced natively by GQE.
 *
 * Compiled only into builds with `GQE_ENABLE_FAULT_INJECTION`, so a regular build carries no
 * counter. Lets tests prove which path the production wrapper took.
 *
 * @return The process-wide count, read with relaxed ordering.
 */
[[nodiscard]] std::uint64_t compute_ast_column_native_results();
#endif
[[nodiscard]] std::unique_ptr<cudf::column> try_compute_ast_column(
  cudf::table_view const& table,
  cudf::ast::expression const& expression,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);
}  // namespace gqe::detail
