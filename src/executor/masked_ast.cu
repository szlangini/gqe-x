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

#include "masked_ast.hpp"

#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>

#include <cudf/ast/detail/expression_evaluator.cuh>
#include <cudf/ast/detail/expression_parser.hpp>
#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace gqe::detail {
namespace {
constexpr int masked_ast_max_threads_per_block = 128;
static_assert(masked_ast_max_threads_per_block % cudf::detail::warp_size == 0,
              "the maximum masked AST block size must contain whole warps");

enum class masked_ast_mode { filter, projection };

/** @brief Skip rejected rows before invoking the existing cuDF evaluator.
 * @tparam has_nulls Whether the expression can produce nulls.
 * @tparam has_complex_type Whether the plan references strings or fixed-point types.
 * @tparam selection_has_nulls Whether selection validity bits must be read.
 */
template <bool has_nulls, bool has_complex_type, bool selection_has_nulls>
__global__ void masked_filter_ast_kernel(cudf::table_device_view table,
                                         cudf::ast::detail::expression_device_view plan,
                                         bool const* selected,
                                         cudf::bitmask_type const* validity,
                                         cudf::size_type offset,
                                         bool* output)
{
  using intermediate = cudf::ast::detail::IntermediateDataType<has_nulls>;
  extern __shared__ __align__(16) unsigned char scratch[];
  auto* local = reinterpret_cast<intermediate*>(scratch) + threadIdx.x * plan.num_intermediates;
  cudf::ast::detail::expression_evaluator<has_nulls, has_complex_type> evaluator{table, plan};
  auto const row = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= table.num_rows()) return;
  bool keep = false;
  if ((!selection_has_nulls || cudf::bit_is_set(validity, offset + row)) && selected[row]) {
    cudf::ast::detail::value_expression_result<bool, has_nulls> result;
    evaluator.evaluate(result, row, local);
    keep = result.is_valid() && result.value();
  }
  output[row] = keep;
}

/** @brief Capture cuDF's typed scalar output without reimplementing any operator.
 * @tparam has_nulls Whether the AST can produce nulls.
 */
template <bool has_nulls>
struct projection_result
  : cudf::ast::detail::expression_result<projection_result<has_nulls>, bool, has_nulls> {
  // Borrowed output storage, sized and aligned for the parser's output type for all rows.
  // The owning column keeps it alive through the kernel invocation.
  void* output_data;

  bool valid = false;
  __device__ explicit projection_result(void* output) : output_data(output) {}
  [[nodiscard]] __device__ bool is_valid() const { return valid; }
  [[nodiscard]] __device__ bool value() const
  {
    CUDF_UNREACHABLE("masked projection writes through output_data");
  }
  /** @brief Store the output type selected by cuDF's operator dispatch.
   * @tparam Element The scalar type emitted by cuDF.
   */
  template <typename Element>
  __device__ void set_value(
    cudf::size_type row, cudf::ast::detail::possibly_null_value_t<Element, has_nulls> const& value)
  {
    if constexpr (cudf::is_fixed_width<Element>()) {
      if constexpr (has_nulls) {
        valid = value.has_value();
        if (valid) reinterpret_cast<Element*>(output_data)[row] = *value;
      } else {
        valid                                        = true;
        reinterpret_cast<Element*>(output_data)[row] = value;
      }
    } else {
      CUDF_UNREACHABLE("masked projection requires fixed-width output");
    }
  }
};
/** @brief Evaluate selected projection rows and write their validity bits.
 * @tparam has_nulls Whether the AST can produce nulls.
 * @tparam has_complex_type Whether the plan references strings or fixed-point types.
 * @tparam selection_has_nulls Whether selection validity bits must be read.
 * @tparam is_sub_warp_block Whether to atomically update an initially all-null output mask.
 */
template <bool has_nulls, bool has_complex_type, bool selection_has_nulls, bool is_sub_warp_block>
__global__ void masked_projection_ast_kernel(cudf::table_device_view table,
                                             cudf::ast::detail::expression_device_view plan,
                                             bool const* selected,
                                             cudf::bitmask_type const* validity,
                                             cudf::size_type offset,
                                             void* output,
                                             cudf::bitmask_type* output_validity)
{
  using intermediate = cudf::ast::detail::IntermediateDataType<has_nulls>;
  extern __shared__ __align__(16) unsigned char scratch[];
  auto* local = reinterpret_cast<intermediate*>(scratch) + threadIdx.x * plan.num_intermediates;
  cudf::ast::detail::expression_evaluator<has_nulls, has_complex_type> evaluator{table, plan};
  auto const row = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  projection_result<has_nulls> result{output};
  if (row < table.num_rows() &&
      (!selection_has_nulls || cudf::bit_is_set(validity, offset + row)) && selected[row]) {
    evaluator.evaluate(result, row, local);
  }
  // Sub-warp blocks may share an output word. The mask starts all-null for this path.
  if constexpr (is_sub_warp_block) {
    if (row < table.num_rows() && result.is_valid()) cudf::set_bit(output_validity, row);
    return;
  }
  // Every lane participates, including lanes beyond the final row. Only lane zero
  // writes each word, avoiding races between adjacent output validity bits.
  auto const bits = __ballot_sync(0xffffffffu, result.is_valid());
  if (threadIdx.x % cudf::detail::warp_size == 0 && row < table.num_rows()) {
    output_validity[cudf::word_index(row)] = bits;
  }
}
/** @brief Launch one specialization using the scratch-limited grid configuration.
 * @tparam mode Whether to produce a filter mask or a projection column.
 * @tparam has_nulls Whether the AST can produce nulls.
 * @tparam has_complex_type Whether the AST requires complex-type dispatch.
 * @tparam selection_has_nulls Whether selection validity bits must be read.
 */
template <masked_ast_mode mode, bool has_nulls, bool has_complex_type, bool selection_has_nulls>
void launch_masked_ast(cudf::table_device_view table,
                       cudf::ast::detail::expression_device_view plan,
                       cudf::column_view selection,
                       cudf::mutable_column_view output,
                       cudf::detail::grid_1d const& config,
                       size_t scratch_bytes,
                       bool is_sub_warp_block,
                       cuda::stream_ref stream)
{
  if constexpr (mode == masked_ast_mode::filter) {
    masked_filter_ast_kernel<has_nulls, has_complex_type, selection_has_nulls>
      <<<config.num_blocks, config.num_threads_per_block, scratch_bytes, stream.get()>>>(
        table,
        plan,
        selection.data<bool>(),
        selection.null_mask(),
        selection.offset(),
        output.data<bool>());
  } else {
    auto launch_projection = [&]<bool sub_warp>() {
      masked_projection_ast_kernel<has_nulls, has_complex_type, selection_has_nulls, sub_warp>
        <<<config.num_blocks, config.num_threads_per_block, scratch_bytes, stream.get()>>>(
          table,
          plan,
          selection.data<bool>(),
          selection.null_mask(),
          selection.offset(),
          output.head(),
          output.null_mask());
    };
    if (is_sub_warp_block)
      launch_projection.template operator()<true>();
    else
      launch_projection.template operator()<false>();
  }
  GQE_CUDA_TRY(cudaPeekAtLastError());
}
/** @brief Share parser preparation and allocation across the two output contracts.
 * @tparam mode Whether to produce a filter mask or a projection column.
 */
template <masked_ast_mode mode>
std::unique_ptr<cudf::column> masked_ast(cudf::table_view table,
                                         cudf::ast::expression const& expression,
                                         cudf::column_view selection,
                                         cudf::data_type expected_type,
                                         cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(selection.type().id() == cudf::type_id::BOOL8 && selection.size() == table.num_rows(),
              "masked_ast: selection must be BOOL8 with matching row count");
  if constexpr (mode == masked_ast_mode::filter) {
    GQE_EXPECTS(expected_type.id() == cudf::type_id::BOOL8,
                "masked_filter_ast: expected_type must be BOOL8");
  }
  if (!cudf::is_fixed_width(expected_type)) return nullptr;
  bool const has_nulls = expression.may_evaluate_null(table, stream);
  cudf::ast::detail::expression_parser parser{expression, table, has_nulls, stream, mr};
  if (parser.output_type() != expected_type || parser.device_expression_data.operators.empty())
    return nullptr;
  int block_size = masked_ast_max_threads_per_block;
  if (table.num_rows() != 0) {
    int device_id;
    GQE_CUDA_TRY(cudaGetDevice(&device_id));
    int shared_memory_limit;
    GQE_CUDA_TRY(
      cudaDeviceGetAttribute(&shared_memory_limit, cudaDevAttrMaxSharedMemoryPerBlock, device_id));
    if (parser.shmem_per_thread != 0) {
      block_size = std::min(block_size, shared_memory_limit / parser.shmem_per_thread);
    }
    GQE_EXPECTS(block_size > 0,
                "masked_ast: one thread's scratch exceeds the device shared-memory limit",
                std::runtime_error);
    // Whole warps own distinct validity words. Smaller blocks use atomic bit updates.
    if (block_size >= cudf::detail::warp_size) {
      block_size -= block_size % cudf::detail::warp_size;
    }
  }
  // Use one decision for mask initialization and the kernel's validity-write strategy.
  bool const is_sub_warp_block = block_size < cudf::detail::warp_size;
  auto const mask_state =
    mode == masked_ast_mode::filter
      ? cudf::mask_state::UNALLOCATED
      : (is_sub_warp_block ? cudf::mask_state::ALL_NULL : cudf::mask_state::UNINITIALIZED);
  auto output =
    cudf::make_fixed_width_column(expected_type, table.num_rows(), mask_state, stream, mr);
  if (table.num_rows() == 0) return output;
  cudf::detail::grid_1d const config{table.num_rows(), block_size};
  auto const scratch_bytes =
    static_cast<size_t>(parser.shmem_per_thread) * config.num_threads_per_block;
  auto device_table = cudf::table_device_view::create(table, stream);
  auto launch       = [&]<bool expression_has_nulls, bool has_complex_type>() {
    if (selection.has_nulls()) {
      launch_masked_ast<mode, expression_has_nulls, has_complex_type, true>(
        *device_table,
        parser.device_expression_data,
        selection,
        output->mutable_view(),
        config,
        scratch_bytes,
        is_sub_warp_block,
        stream);
    } else {
      launch_masked_ast<mode, expression_has_nulls, has_complex_type, false>(
        *device_table,
        parser.device_expression_data,
        selection,
        output->mutable_view(),
        config,
        scratch_bytes,
        is_sub_warp_block,
        stream);
    }
  };
  // Opt-in evidence: the masked AST kernel. Inert outside an expression dispatch scope.
  gqe::utility::evidence_expr_dispatch("masked_ast");
  if (has_nulls) {
    if (parser.has_complex_type())
      launch.template operator()<true, true>();
    else
      launch.template operator()<true, false>();
  } else {
    if (parser.has_complex_type())
      launch.template operator()<false, true>();
    else
      launch.template operator()<false, false>();
  }
  if constexpr (mode == masked_ast_mode::projection) {
    gqe::utility::evidence_expr_dispatch("null_count");
    output->set_null_count(
      cudf::null_count(output->view().null_mask(), 0, table.num_rows(), stream));
  }
  return output;
}
}  // namespace

// ----- Unmasked AST evaluation -----
//
// The kernel and the body of `try_compute_ast_column` below are adapted from cuDF v26.10.02
// (commit 2cd6c6c), files `cpp/src/transform/compute_column.cu` (`detail::compute_column`, the
// non-JIT branch) and `cpp/src/transform/compute_column_kernel.cuh` (`compute_column_kernel`).
// Re-diff both files on every cuDF version change: byte identity with `cudf::compute_column`
// depends on the same steps in the same order.
//
// SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights
// reserved. SPDX-License-Identifier: Apache-2.0

/** @brief Maximum block size of the unmasked AST kernel, as cuDF's `MAX_BLOCK_SIZE`. */
constexpr cudf::size_type ast_compute_column_max_block_size = 128;

/**
 * @brief Evaluate an AST for every row of a table into an output column.
 *
 * The kernel is a grid-stride loop that writes through cuDF's
 * `mutable_column_expression_result`. Each thread uses `num_intermediates` dynamic shared-memory
 * slots.
 *
 * @tparam has_nulls Whether the output column may contain nulls.
 * @tparam has_complex_type Whether the plan references strings or fixed-point types.
 */
template <bool has_nulls, bool has_complex_type>
__launch_bounds__(ast_compute_column_max_block_size) __global__ void gqe_ast_compute_column_kernel(
  cudf::table_device_view const table,
  cudf::ast::detail::expression_device_view device_expression_data,
  cudf::mutable_column_device_view output_column)
{
  // A char array avoids conflicting extern shared declarations between template instances.
  extern __shared__ char raw_intermediate_storage[];
  auto* const intermediate_storage =
    reinterpret_cast<cudf::ast::detail::IntermediateDataType<has_nulls>*>(raw_intermediate_storage);
  auto* const thread_intermediate_storage =
    &intermediate_storage[threadIdx.x * device_expression_data.num_intermediates];
  auto const start_idx = cudf::detail::grid_1d::global_thread_id();
  auto const stride    = cudf::detail::grid_1d::grid_stride();
  auto evaluator       = cudf::ast::detail::expression_evaluator<has_nulls, has_complex_type>(
    table, device_expression_data);
  for (cudf::thread_index_type row_index = start_idx; row_index < table.num_rows();
       row_index += stride) {
    auto output_dest =
      cudf::ast::detail::mutable_column_expression_result<has_nulls>(output_column);
    evaluator.evaluate(output_dest, row_index, thread_intermediate_storage);
  }
}

namespace {
/**
 * @brief Whether `LIBCUDF_JIT_ENABLED` requests cuDF's JIT evaluation.
 *
 * This restates cuDF's `get_bool_env_or` rule, which libcudf does not export. The value's first
 * whitespace-delimited token is compared with the true values ON, on, 1, true, TRUE and True.
 * The variable is read once per process, as cuDF reads it once into its context.
 */
bool is_cudf_jit_enabled()
{
  static bool const is_enabled = [] {
    char const* const value = std::getenv("LIBCUDF_JIT_ENABLED");
    if (value == nullptr) { return false; }
    std::stringstream tokens(value);
    std::string token;
    tokens >> token;
    return token == "ON" || token == "on" || token == "1" || token == "true" || token == "TRUE" ||
           token == "True";
  }();
  return is_enabled;
}

/**
 * @brief Find operators that cuDF evaluates with approximate device math functions.
 *
 * The trigonometric, hyperbolic, exponential, logarithmic, cube-root and power operators call
 * CUDA math library approximations. GQE's kernel and cuDF's kernel may be compiled by different
 * CUDA toolkits, whose approximations are not guaranteed to agree bit for bit. Every other AST
 * operator is exact or correctly rounded under the default `-prec-div` and `-prec-sqrt`, so its
 * result does not depend on the toolkit. The search visits each node once.
 */
class approximate_operator_finder final : public cudf::ast::detail::expression_transformer {
 public:
  /** @brief Whether a visited operation uses an approximate math function. */
  bool is_found = false;

  std::reference_wrapper<cudf::ast::expression const> visit(
    cudf::ast::literal const& expression) override
  {
    return expression;
  }

  std::reference_wrapper<cudf::ast::expression const> visit(
    cudf::ast::column_reference const& expression) override
  {
    return expression;
  }

  std::reference_wrapper<cudf::ast::expression const> visit(
    cudf::ast::column_name_reference const& expression) override
  {
    return expression;
  }

  std::reference_wrapper<cudf::ast::expression const> visit(
    cudf::ast::operation const& expression) override
  {
    is_found = is_found || is_approximate(expression.get_operator());
    for (auto const& operand : expression.get_operands()) {
      static_cast<void>(operand.get().accept(*this));
    }
    return expression;
  }

 private:
  [[nodiscard]] static bool is_approximate(cudf::ast::ast_operator op)
  {
    using cudf::ast::ast_operator;
    switch (op) {
      case ast_operator::POW:
      case ast_operator::SIN:
      case ast_operator::COS:
      case ast_operator::TAN:
      case ast_operator::ARCSIN:
      case ast_operator::ARCCOS:
      case ast_operator::ARCTAN:
      case ast_operator::SINH:
      case ast_operator::COSH:
      case ast_operator::TANH:
      case ast_operator::ARCSINH:
      case ast_operator::ARCCOSH:
      case ast_operator::ARCTANH:
      case ast_operator::EXP:
      case ast_operator::LOG:
      case ast_operator::CBRT: return true;
      default: return false;
    }
  }
};

/** @brief Whether `expression` contains an operator that uses an approximate math function. */
[[nodiscard]] bool has_approximate_operator(cudf::ast::expression const& expression)
{
  approximate_operator_finder finder;
  static_cast<void>(expression.accept(finder));
  return finder.is_found;
}

/**
 * @brief Launch one unmasked AST kernel specialization.
 *
 * @tparam has_nulls Whether the output column may contain nulls.
 * @tparam has_complex_type Whether the plan references strings or fixed-point types.
 */
template <bool has_nulls, bool has_complex_type>
void launch_ast_compute_column(cudf::table_device_view const& table,
                               cudf::ast::detail::expression_device_view device_expression_data,
                               cudf::mutable_column_device_view& output,
                               cudf::detail::grid_1d const& config,
                               size_t shmem_per_block,
                               cuda::stream_ref stream)
{
  gqe_ast_compute_column_kernel<has_nulls, has_complex_type>
    <<<config.num_blocks, config.num_threads_per_block, shmem_per_block, stream.get()>>>(
      table, device_expression_data, output);
  CUDF_CUDA_TRY(cudaGetLastError());
}
}  // namespace

std::unique_ptr<cudf::column> try_compute_ast_column(cudf::table_view const& table,
                                                     cudf::ast::expression const& expression,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  // cuDF would take `compute_column_jit` here, so keep cuDF's behavior.
  if (is_cudf_jit_enabled()) { return nullptr; }

  // If evaluating the expression may produce null outputs, create a nullable output column and
  // follow the null-supporting evaluation path. The parser lives in place, as in cuDF.
  bool has_nulls = false;
  std::optional<cudf::ast::detail::expression_parser> parser;
  try {
    // Byte identity with cuDF's kernel cannot be guaranteed for approximate math functions.
    if (has_approximate_operator(expression)) { return nullptr; }
    has_nulls = expression.may_evaluate_null(table, stream);
    parser.emplace(expression, table, has_nulls, stream, mr);
  } catch (std::logic_error const&) {
    // An unsupported expression. cuDF runs the same analysis and throws the same exception.
    return nullptr;
  }
  auto const has_complex_type = parser->has_complex_type();
  if (!cudf::is_fixed_width(parser->output_type())) { return nullptr; }

  // Configure kernel parameters. The device query launches and copies nothing, so doing it before
  // the allocation keeps cuDF's order of device work.
  int block_size = ast_compute_column_max_block_size;
  if (table.num_rows() != 0) {
    int device_id;
    CUDF_CUDA_TRY(cudaGetDevice(&device_id));
    int shmem_limit_per_block;
    CUDF_CUDA_TRY(cudaDeviceGetAttribute(
      &shmem_limit_per_block, cudaDevAttrMaxSharedMemoryPerBlock, device_id));
    if (parser->shmem_per_thread != 0) {
      block_size = std::min(ast_compute_column_max_block_size,
                            shmem_limit_per_block / parser->shmem_per_thread);
    }
    // One thread's scratch exceeds the block's shared memory. Keep cuDF's behavior.
    if (block_size <= 0) { return nullptr; }
  }

  auto const output_column_mask_state =
    has_nulls ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED;
  auto output_column = cudf::make_fixed_width_column(
    parser->output_type(), table.num_rows(), output_column_mask_state, stream, mr);
  // An empty input is handled natively without a kernel launch, as in cuDF.
  if (table.num_rows() == 0) { return output_column; }
  auto mutable_output_device =
    cudf::mutable_column_device_view::create(output_column->mutable_view(), stream, mr);

  auto const& device_expression_data = parser->device_expression_data;
  auto const config                  = cudf::detail::grid_1d{table.num_rows(), block_size};
  auto const shmem_per_block         = static_cast<size_t>(parser->shmem_per_thread) *
                               static_cast<size_t>(config.num_threads_per_block);

  auto table_device = cudf::table_device_view::create(table, stream, mr);

  // Execute the kernel with the appropriate template parameters.
  if (has_nulls) {
    if (has_complex_type) {
      launch_ast_compute_column<true, true>(*table_device,
                                            device_expression_data,
                                            *mutable_output_device,
                                            config,
                                            shmem_per_block,
                                            stream);
    } else {
      launch_ast_compute_column<true, false>(*table_device,
                                             device_expression_data,
                                             *mutable_output_device,
                                             config,
                                             shmem_per_block,
                                             stream);
    }
  } else {
    if (has_complex_type) {
      launch_ast_compute_column<false, true>(*table_device,
                                             device_expression_data,
                                             *mutable_output_device,
                                             config,
                                             shmem_per_block,
                                             stream);
    } else {
      launch_ast_compute_column<false, false>(*table_device,
                                              device_expression_data,
                                              *mutable_output_device,
                                              config,
                                              shmem_per_block,
                                              stream);
    }
  }

  CUDF_CHECK_CUDA(stream.get());
  output_column->set_null_count(
    cudf::null_count(mutable_output_device->null_mask(), 0, output_column->size(), stream));
  return output_column;
}

#ifdef GQE_ENABLE_FAULT_INJECTION
namespace {
/** @brief Test support: native `compute_ast_column` results in this process. */
std::atomic<std::uint64_t> native_results{0};
}  // namespace

std::uint64_t compute_ast_column_native_results()
{
  return native_results.load(std::memory_order_relaxed);
}
#endif

std::unique_ptr<cudf::column> compute_ast_column(cudf::table_view const& table,
                                                 cudf::ast::expression const& expression,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  if (auto result = try_compute_ast_column(table, expression, stream, mr)) {
#ifdef GQE_ENABLE_FAULT_INJECTION
    native_results.fetch_add(1, std::memory_order_relaxed);
#endif
    return result;
  }
  return cudf::compute_column(table, expression, stream, mr);
}

std::unique_ptr<cudf::column> masked_filter_ast(cudf::table_view table,
                                                cudf::ast::expression const& expression,
                                                cudf::column_view selection,
                                                cudf::data_type expected_type,
                                                cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  return masked_ast<masked_ast_mode::filter>(
    table, expression, selection, expected_type, stream, mr);
}

std::unique_ptr<cudf::column> masked_projection_ast(cudf::table_view table,
                                                    cudf::ast::expression const& expression,
                                                    cudf::column_view selection,
                                                    cudf::data_type expected_type,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  return masked_ast<masked_ast_mode::projection>(
    table, expression, selection, expected_type, stream, mr);
}

// ----- AST evaluation at gather positions (CP9 B-G3) -----
//
// The kernel is `gqe_ast_compute_column_kernel` with the input row read through the position
// list, and the host body is `try_compute_ast_column` with the output sized by the positions.
// Both follow the same cuDF v26.10.02 sources; re-diff them together.

/**
 * @brief Evaluate an AST for every gather position into an output column.
 *
 * Output row `i` is evaluated at input row `positions[i]`, or `positions[i] + source_rows` for a
 * negative position, as `cudf::gather` resolves a signed map. Each thread uses
 * `num_intermediates` dynamic shared-memory slots.
 *
 * @tparam has_nulls Whether the output column may contain nulls.
 * @tparam has_complex_type Whether the plan references strings or fixed-point types.
 */
template <bool has_nulls, bool has_complex_type>
__launch_bounds__(ast_compute_column_max_block_size) __global__ void gqe_ast_indirect_kernel(
  cudf::table_device_view const table,
  cudf::ast::detail::expression_device_view device_expression_data,
  cudf::size_type const* positions,
  cudf::size_type num_positions,
  cudf::mutable_column_device_view output_column)
{
  // A char array avoids conflicting extern shared declarations between template instances.
  extern __shared__ char raw_intermediate_storage[];
  auto* const intermediate_storage =
    reinterpret_cast<cudf::ast::detail::IntermediateDataType<has_nulls>*>(raw_intermediate_storage);
  auto* const thread_intermediate_storage =
    &intermediate_storage[threadIdx.x * device_expression_data.num_intermediates];
  auto const start_idx   = cudf::detail::grid_1d::global_thread_id();
  auto const stride      = cudf::detail::grid_1d::grid_stride();
  auto const source_rows = table.num_rows();
  auto evaluator         = cudf::ast::detail::expression_evaluator<has_nulls, has_complex_type>(
    table, device_expression_data);
  for (cudf::thread_index_type row_index = start_idx; row_index < num_positions;
       row_index += stride) {
    auto position = positions[row_index];
    if (position < 0) { position += source_rows; }
    auto output_dest =
      cudf::ast::detail::mutable_column_expression_result<has_nulls>(output_column);
    evaluator.evaluate(output_dest,
                       position,
                       position,
                       static_cast<cudf::size_type>(row_index),
                       thread_intermediate_storage);
  }
}

namespace {

/** @brief Launch one specialization of the indirect AST kernel. */
template <bool has_nulls, bool has_complex_type>
void launch_ast_indirect(cudf::table_device_view const& table,
                         cudf::ast::detail::expression_device_view device_expression_data,
                         cudf::column_view const& positions,
                         cudf::mutable_column_device_view& output,
                         cudf::detail::grid_1d const& config,
                         size_t shmem_per_block,
                         cuda::stream_ref stream)
{
  gqe_ast_indirect_kernel<has_nulls, has_complex_type>
    <<<config.num_blocks, config.num_threads_per_block, shmem_per_block, stream.get()>>>(
      table,
      device_expression_data,
      positions.data<cudf::size_type>(),
      positions.size(),
      output);
  CUDF_CUDA_TRY(cudaGetLastError());
}

/** @brief Whether the source row at a gather position is null. */
struct is_null_at_position {
  cudf::bitmask_type const* null_mask;  ///< Source null mask.
  cudf::size_type offset;               ///< Source offset in bits.
  cudf::size_type const* positions;     ///< Gather positions.
  cudf::size_type source_rows;          ///< Source row count, for negative positions.

  __device__ bool operator()(cudf::size_type index) const
  {
    auto position = positions[index];
    if (position < 0) { position += source_rows; }
    return !cudf::bit_is_set(null_mask, offset + position);
  }
};

}  // namespace

cudf::size_type count_nulls_at_positions(cudf::column_view const& source,
                                         cudf::column_view const& positions,
                                         cuda::stream_ref stream)
{
  GQE_EXPECTS(positions.type().id() == cudf::type_to_id<cudf::size_type>() && !positions.has_nulls(),
              "count_nulls_at_positions: positions must be INT32 without nulls");
  if (!source.has_nulls() || positions.is_empty()) { return 0; }
  // Codex r1 item 4: nulls without a mask (`type_id::EMPTY`) are every row; each position is one.
  if (source.null_mask() == nullptr) { return positions.size(); }
  auto const count = thrust::count_if(
    rmm::exec_policy_nosync(stream),
    thrust::make_counting_iterator<cudf::size_type>(0),
    thrust::make_counting_iterator<cudf::size_type>(positions.size()),
    is_null_at_position{
      source.null_mask(), source.offset(), positions.data<cudf::size_type>(), source.size()});
  return static_cast<cudf::size_type>(count);
}

std::unique_ptr<cudf::column> try_compute_ast_column_indirect(
  cudf::table_view const& source,
  cudf::column_view const& positions,
  cudf::ast::expression const& expression,
  cudf::data_type expected_type,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(positions.type().id() == cudf::type_to_id<cudf::size_type>() &&
                !positions.has_nulls() && !positions.is_empty(),
              "try_compute_ast_column_indirect: positions must be nonempty INT32 without nulls");
  // The cases in which `try_compute_ast_column` declines decline here, too.
  if (is_cudf_jit_enabled()) { return nullptr; }
  if (!cudf::is_fixed_width(expected_type)) { return nullptr; }

  // The source columns carry the gathered null counts, so the null analysis sees the gathered
  // table's nullability.
  bool has_nulls = false;
  std::optional<cudf::ast::detail::expression_parser> parser;
  try {
    if (has_approximate_operator(expression)) { return nullptr; }
    has_nulls = expression.may_evaluate_null(source, stream);
    parser.emplace(expression, source, has_nulls, stream, mr);
  } catch (std::logic_error const&) {
    // The general evaluator rethrows the same exception over the gathered table.
    return nullptr;
  }
  if (parser->output_type() != expected_type || parser->device_expression_data.operators.empty()) {
    return nullptr;
  }
  auto const has_complex_type = parser->has_complex_type();
  auto const num_rows         = positions.size();

  int block_size = ast_compute_column_max_block_size;
  int device_id;
  CUDF_CUDA_TRY(cudaGetDevice(&device_id));
  int shmem_limit_per_block;
  CUDF_CUDA_TRY(
    cudaDeviceGetAttribute(&shmem_limit_per_block, cudaDevAttrMaxSharedMemoryPerBlock, device_id));
  if (parser->shmem_per_thread != 0) {
    block_size =
      std::min(ast_compute_column_max_block_size, shmem_limit_per_block / parser->shmem_per_thread);
  }
  if (block_size <= 0) { return nullptr; }

  auto const output_column_mask_state =
    has_nulls ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED;
  auto output_column = cudf::make_fixed_width_column(
    parser->output_type(), num_rows, output_column_mask_state, stream, mr);
  auto mutable_output_device =
    cudf::mutable_column_device_view::create(output_column->mutable_view(), stream, mr);

  auto const& device_expression_data = parser->device_expression_data;
  // The grid of the gathered table, which has one row per position.
  auto const config          = cudf::detail::grid_1d{num_rows, block_size};
  auto const shmem_per_block = static_cast<size_t>(parser->shmem_per_thread) *
                               static_cast<size_t>(config.num_threads_per_block);

  auto table_device = cudf::table_device_view::create(source, stream, mr);

  // Opt-in evidence: one dispatch for the kernel and the null count of its output, as the
  // `compute_column` dispatch of `try_compute_ast_column` covers both.
  gqe::utility::evidence_expr_dispatch("indirect_ast");
  if (has_nulls) {
    if (has_complex_type) {
      launch_ast_indirect<true, true>(*table_device,
                                      device_expression_data,
                                      positions,
                                      *mutable_output_device,
                                      config,
                                      shmem_per_block,
                                      stream);
    } else {
      launch_ast_indirect<true, false>(*table_device,
                                       device_expression_data,
                                       positions,
                                       *mutable_output_device,
                                       config,
                                       shmem_per_block,
                                       stream);
    }
  } else {
    if (has_complex_type) {
      launch_ast_indirect<false, true>(*table_device,
                                       device_expression_data,
                                       positions,
                                       *mutable_output_device,
                                       config,
                                       shmem_per_block,
                                       stream);
    } else {
      launch_ast_indirect<false, false>(*table_device,
                                        device_expression_data,
                                        positions,
                                        *mutable_output_device,
                                        config,
                                        shmem_per_block,
                                        stream);
    }
  }

  CUDF_CHECK_CUDA(stream.get());
  output_column->set_null_count(
    cudf::null_count(mutable_output_device->null_mask(), 0, output_column->size(), stream));
  return output_column;
}
}  // namespace gqe::detail
