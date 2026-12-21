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

#include <gqe/qep/operator/project.hpp>

#include <gqe/executor/eval.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/utility.hpp>
#include <gqe/qep/column_materialization.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/qep/shapes/row_count.hpp>
#include <gqe/query_context.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/helpers.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

/** @brief Return borrowed views of the computed expressions in output order. */
[[nodiscard]] std::vector<gqe::expression const*> computed_expression_views(
  std::span<std::unique_ptr<gqe::expression> const> output_expressions)
{
  std::vector<gqe::expression const*> result;
  result.reserve(output_expressions.size());
  for (auto const& output_expression : output_expressions) {
    if (output_expression->type() != expression::expression_type::column_reference) {
      result.push_back(output_expression.get());
    }
  }
  return result;
}

}  // namespace

project_task::project_task(std::vector<std::unique_ptr<gqe::expression>> output_expressions)
  : stateless_transform_task(task_ordering::preserve),
    _output_expressions(std::move(output_expressions))
{
  GQE_EXPECTS(!_output_expressions.empty(),
              "qep::project_task: output expressions must not be empty",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_output_expressions,
                                  [](auto const& expression) { return expression != nullptr; }),
              "qep::project_task: output expression must not be null",
              std::invalid_argument);

  auto const roots          = utility::to_const_raw_ptrs(_output_expressions);
  _all_column_indices       = collect_column_references(roots);
  auto const computed_roots = computed_expression_views(_output_expressions);
  _computed_column_indices  = collect_column_references(computed_roots);
  _expression_binding       = expression_binding(_computed_column_indices);
}

std::optional<cudf::size_type> project_task::passthrough_input_column(
  std::size_t output_index) const noexcept
{
  if (output_index >= _output_expressions.size()) { return std::nullopt; }
  auto const* expression = _output_expressions[output_index].get();
  if (expression == nullptr ||
      expression->type() != gqe::expression::expression_type::column_reference) {
    return std::nullopt;
  }
  return static_cast<gqe::column_reference_expression const*>(expression)->column_idx();
}

std::unique_ptr<task> project_task::clone() const
{
  return std::make_unique<project_task>(clone_expressions(_output_expressions));
}

std::optional<state_container> project_task::next_over_row_count(
  cudf::size_type row_count,
  context_reference ctx_ref,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr) const
{
  // Opt-in evidence: as the other count-only paths, no materialization site and one count-only
  // input; each output is a `gqe_expr` range of its own (a `fill`, or `empty` for zero rows).
  utility::evidence_op_inventory(0, "count_only_input");
  utility::evidence_op_input("count_only", static_cast<std::uint64_t>(row_count));
  gqe::utility::evidence_expression_inventory(_output_expressions.size());

  // No expression references a column, so the binding has no physical column and the input
  // carries only the logical row geometry.
  expression_input const expression_columns(cudf::table_view{}, _expression_binding, row_count);
  state_container_builder builder;
  for (std::size_t i = 0; i < _output_expressions.size(); ++i) {
    expression_evaluator evaluator(expression_columns,
                                   _output_expressions[i].get(),
                                   ctx_ref._query_context->parameters.use_ast_jit,
                                   stream_handle.ref(),
                                   mr);
    if (gqe::utility::evidence_enabled()) { evaluator.set_evidence_ordinal(i); }
    auto [view, owner] =
      evaluator.evaluate(ctx_ref._query_context->parameters.filter_use_like_shift_and);
    GQE_EXPECTS(owner != nullptr,
                "qep::project_task::next: computed expression must own evaluation result");
    GQE_EXPECTS(owner->size() == row_count,
                "qep::project_task::next: a reference-free expression must fill the row count");
    builder.add_state(state_kind::cudf_column{std::move(owner)}, stream_handle);
  }
  return builder.build();
}

std::optional<state_container> project_task::next(state_container_view inputs,
                                                  context_reference ctx_ref,
                                                  query_stream const& stream_handle,
                                                  rmm::device_async_resource_ref mr) const
{
  auto const stream = stream_handle.ref();
  utility::nvtx_scoped_range range{"qep::project_task::next"};
  GQE_EXPECTS(ctx_ref._query_context != nullptr,
              "qep::project_task::next: query context must not be null");
  // build-094: a count-only input (a scan or join without output columns) has only a row count.
  // Expressions that reference no column (the F6 key project of a keyless join, the literal output
  // of `SELECT 1 WHERE EXISTS (...)`) fill each value to that count. A column reference over it
  // stays an error.
  if (auto const count_only = try_row_count(inputs); count_only.has_value()) {
    GQE_EXPECTS(_all_column_indices.empty(),
                "qep::project_task::next: input is not a column-bearing logical relation");
    return next_over_row_count(*count_only, ctx_ref, stream_handle, mr);
  }
  auto const logical = logical_table_view::try_from(inputs);
  GQE_EXPECTS(logical.has_value(),
              "qep::project_task::next: input is not a column-bearing logical relation");
  validate_column_references(_all_column_indices, logical->num_columns());

  // Opt-in evidence: the materialization sites, then one null-injection site when a masked input
  // may fall back to the general evaluator. Expression dispatches stay in their `gqe_expr` ranges.
  bool const evidence_has_injection_site =
    logical->valid_mask().has_value() && !_computed_column_indices.empty();
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(
      evidence_materialization_op_count(*logical, _computed_column_indices, /*compacted=*/false) +
      (evidence_has_injection_site ? 1 : 0), "expr_only");
  }
  column_materialization computed_operands =
    materialize_columns(*logical, _computed_column_indices, stream_handle, mr);

  auto const input_mask           = logical->valid_mask();
  auto const evaluation_table     = computed_operands.table_view();
  auto const computed_expressions = computed_expression_views(_output_expressions);
  expression_input const expression_columns(
    evaluation_table, _expression_binding, logical->row_count());
  std::vector<std::unique_ptr<cudf::column>> computed_results;
  computed_results.reserve(computed_expressions.size());
  std::optional<null_mask_injection> injection;

  // Opt-in evidence: every output root is counted, including forwarded column references, and
  // its output index is its ordinal.
  gqe::utility::evidence_expression_inventory(_output_expressions.size());
  std::size_t evidence_root_index = 0;
  for (auto const* expression : computed_expressions) {
    std::unique_ptr<cudf::column> output;
    expression_evaluator evaluator(
      expression_columns, expression, ctx_ref._query_context->parameters.use_ast_jit, stream, mr);
    if (gqe::utility::evidence_enabled()) {
      // Computed roots keep output order, so advance to this root's output index.
      while (evidence_root_index < _output_expressions.size() &&
             _output_expressions[evidence_root_index].get() != expression) {
        ++evidence_root_index;
      }
      evaluator.set_evidence_ordinal(evidence_root_index++);
    }
    if (input_mask) { output = evaluator.try_evaluate_masked_projection(*input_mask); }
    if (!output) {
      if (!injection && input_mask && !_computed_column_indices.empty()) {
        utility::evidence_op_range evidence_injection;
        if (utility::evidence_op_plan_active()) {
          evidence_injection.open("apply_mask", input_mask->size() == 0);
        }
        injection = inject_valid_mask_as_nulls(*input_mask, evaluation_table, stream_handle, mr);
        evidence_injection.close();
      }
      auto const table = injection ? std::make_optional(injection->as_table_view()) : std::nullopt;
      auto [view, owner] =
        evaluator.evaluate(ctx_ref._query_context->parameters.filter_use_like_shift_and, table);
      GQE_EXPECTS(owner != nullptr,
                  "qep::project_task::next: computed expression must own evaluation result");
      output = std::move(owner);
    }
    computed_results.push_back(std::move(output));
  }
  if (evidence_has_injection_site && !injection) {
    // Opt-in evidence: every masked evaluation succeeded, so the input columns were used as-is.
    utility::evidence_op_outcome("apply_mask", "view_only");
  }
  state_container_builder builder;
  if (auto const* mask_state = logical->valid_mask_state(); mask_state != nullptr) {
    builder.add_state(*mask_state);
  }

  std::size_t computed_index = 0;
  for (std::size_t i = 0; i < _output_expressions.size(); ++i) {
    auto const& expression = _output_expressions[i];
    if (expression->type() == expression::expression_type::column_reference) {
      // Opt-in evidence: the column state is forwarded without an evaluator or device work.
      gqe::utility::evidence_expression_outcome(i, "column_reference", "project", "forwarded");
      auto const index = static_cast<column_reference_expression const&>(*expression).column_idx();
      builder.add_state(logical->column_state(index));
    } else {
      builder.add_state(state_kind::cudf_column{std::move(computed_results[computed_index++])},
                        stream_handle);
    }
  }
  auto output = builder.build();
  order_deallocation_after_stream_use(inputs, stream_handle);
  return output;
}

}  // namespace qep
}  // namespace gqe
