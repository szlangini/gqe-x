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
#include <gqe/qep/shapes/indirect_table.hpp>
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

/**
 * @brief CP9 B-G3: the gather source of every computed operand, or null if the indirect path does
 *        not apply to `logical`.
 *
 * Requires rows, no valid mask, at least one operand, and every operand an indirect column of one
 * gather source whose positions need no bounds check.
 */
[[nodiscard]] indirect_gather_source_state const* shared_indirect_source(
  logical_table_view const& logical, std::span<cudf::size_type const> operand_indices)
{
  if (operand_indices.empty() || logical.valid_mask().has_value() || logical.row_count() == 0) {
    return nullptr;
  }
  indirect_gather_source_state const* shared = nullptr;
  for (auto const index : operand_indices) {
    auto const* indirect = try_get_indirect_column(logical.column_state(index));
    if (indirect == nullptr) { return nullptr; }
    auto const* source = indirect->gather_source().get();
    if (shared == nullptr) {
      shared = source;
    } else if (shared != source) {
      return nullptr;
    }
  }
  if (shared == nullptr || shared->bounds_policy() != cudf::out_of_bounds_policy::DONT_CHECK ||
      shared->position_list()->column().size() != logical.row_count()) {
    return nullptr;
  }
  // Codex r1 item 4: the indirect null count and the AST kernel read validity from the null mask.
  // A source column whose nulls are not in a mask (`type_id::EMPTY`: every row null, no mask)
  // keeps the gathered path.
  for (auto const index : operand_indices) {
    auto const* indirect = try_get_indirect_column(logical.column_state(index));
    auto const column    = shared->relation_source()->column(indirect->source_column_index());
    if (column.type().id() == cudf::type_id::EMPTY ||
        (column.has_nulls() && column.null_mask() == nullptr)) {
      return nullptr;
    }
  }
  return shared;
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
    expression_evaluator evaluator(
      expression_columns,
      _output_expressions[i].get(),
      ctx_ref._query_context->parameters.use_ast_jit,
      stream_handle.ref(),
      mr,
      ctx_ref._query_context->parameters.cache_literal_scalars ? _literal_scalars.get() : nullptr);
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

  // CP9 B-G3: evaluate at the positions of a join output instead of gathering the operands.
  if (auto output = try_next_over_indirect(inputs, *logical, ctx_ref, stream_handle, mr);
      output.has_value()) {
    return output;
  }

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
      expression_columns,
      expression,
      ctx_ref._query_context->parameters.use_ast_jit,
      stream,
      mr,
      ctx_ref._query_context->parameters.cache_literal_scalars ? _literal_scalars.get() : nullptr);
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
  auto output = build_output(*logical, std::move(computed_results), stream_handle);
  order_deallocation_after_stream_use(inputs, stream_handle);
  return output;
}

state_container project_task::build_output(
  logical_table_view const& logical,
  std::vector<std::unique_ptr<cudf::column>>&& computed_results,
  query_stream const& stream_handle) const
{
  state_container_builder builder;
  if (auto const* mask_state = logical.valid_mask_state(); mask_state != nullptr) {
    builder.add_state(*mask_state);
  }

  std::size_t computed_index = 0;
  for (std::size_t i = 0; i < _output_expressions.size(); ++i) {
    auto const& expression = _output_expressions[i];
    if (expression->type() == expression::expression_type::column_reference) {
      // Opt-in evidence: the column state is forwarded without an evaluator or device work.
      gqe::utility::evidence_expression_outcome(i, "column_reference", "project", "forwarded");
      auto const index = static_cast<column_reference_expression const&>(*expression).column_idx();
      builder.add_state(logical.column_state(index));
    } else {
      builder.add_state(state_kind::cudf_column{std::move(computed_results[computed_index++])},
                        stream_handle);
    }
  }
  return builder.build();
}

std::optional<state_container> project_task::try_next_over_indirect(
  state_container_view inputs,
  logical_table_view const& logical,
  context_reference ctx_ref,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr) const
{
  auto const& parameters = ctx_ref._query_context->parameters;
  if (!parameters.use_indirect_consumption || parameters.use_ast_jit) { return std::nullopt; }
  auto* const literal_scalars = parameters.cache_literal_scalars ? _literal_scalars.get() : nullptr;
  auto const* source = shared_indirect_source(logical, _computed_column_indices);
  if (source == nullptr) { return std::nullopt; }
  auto const stream = stream_handle.ref();

  // The operands in physical order (`_expression_binding`): the source columns behind the
  // indirect columns, ungathered. Their types are those of the gathered columns.
  auto const& relation = *source->relation_source();
  std::vector<cudf::column_view> source_columns;
  source_columns.reserve(_computed_column_indices.size());
  for (auto const index : _computed_column_indices) {
    auto const* indirect = try_get_indirect_column(logical.column_state(index));
    source_columns.push_back(relation.column(indirect->source_column_index()));
  }
  cudf::table_view const source_table(source_columns);
  expression_input const source_input(source_table, _expression_binding, source_table.num_rows());

  // Eligibility of every root, before any evidence of the path. First host-only on the
  // expression trees (Codex r1 item 1): a root that certainly does not lower to one AST task
  // (a CASE, a scalar function, a set-membership IN list, ...) rejects the projection before any
  // evaluator exists, so no literal scalar or IN-list copy is built twice. Then the evaluators,
  // whose type rules decide the rest; only a root rejected there is built again by the gathered
  // path.
  auto const computed_expressions = computed_expression_views(_output_expressions);
  for (auto const* expression : computed_expressions) {
    if (!expression_evaluator::may_evaluate_as_one_ast(*expression)) { return std::nullopt; }
  }
  std::vector<std::unique_ptr<expression_evaluator>> evaluators;
  evaluators.reserve(computed_expressions.size());
  for (auto const* expression : computed_expressions) {
    auto evaluator = std::make_unique<expression_evaluator>(
      source_input, expression, parameters.use_ast_jit, stream, mr, literal_scalars);
    if (!evaluator->can_try_evaluate_indirect()) { return std::nullopt; }
    evaluators.push_back(std::move(evaluator));
  }

  // Opt-in evidence: one `other:indirect_null_count` site per operand, then the operands' one
  // gather site, which runs only if a root declines below and is otherwise the outcome
  // `gather:indirect`. Expression dispatches stay in their `gqe_expr` ranges.
  if (utility::evidence_enabled()) {
    utility::evidence_op_inventory(source_columns.size() + 1, "expr_only");
  }
  auto const positions = source->position_list()->column().view();
  std::vector<cudf::column_view> counted_columns;
  counted_columns.reserve(source_columns.size());
  for (auto const& column : source_columns) {
    // Opt-in evidence: a source column without nulls gathers none, so nothing is counted.
    utility::evidence_op_range evidence_count;
    if (utility::evidence_op_plan_active()) {
      evidence_count.open("other:indirect_null_count", !column.has_nulls(), "no_source_nulls");
    }
    counted_columns.push_back(make_gathered_nullability_view(column, positions, stream));
    evidence_count.close();
  }
  cudf::table_view const counted_source(counted_columns);

  // Gathered lazily, for a root whose indirect evaluation declines.
  std::optional<column_materialization> gathered;
  std::optional<expression_input> gathered_input;

  gqe::utility::evidence_expression_inventory(_output_expressions.size());
  std::size_t evidence_root_index = 0;
  std::vector<std::unique_ptr<cudf::column>> computed_results;
  computed_results.reserve(computed_expressions.size());
  for (std::size_t root = 0; root < computed_expressions.size(); ++root) {
    auto const* expression = computed_expressions[root];
    auto& evaluator        = *evaluators[root];
    std::optional<std::uint64_t> ordinal;
    if (gqe::utility::evidence_enabled()) {
      // Computed roots keep output order, so advance to this root's output index.
      while (evidence_root_index < _output_expressions.size() &&
             _output_expressions[evidence_root_index].get() != expression) {
        ++evidence_root_index;
      }
      ordinal = evidence_root_index++;
      evaluator.set_evidence_ordinal(*ordinal);
    }
    auto output = evaluator.try_evaluate_indirect(counted_source, positions);
    if (!output) {
      if (!gathered.has_value()) {
        gathered = materialize_columns(logical, _computed_column_indices, stream_handle, mr);
        gathered_input.emplace(gathered->table_view(), _expression_binding, logical.row_count());
      }
      expression_evaluator fallback(
        *gathered_input, expression, parameters.use_ast_jit, stream, mr, literal_scalars);
      if (ordinal.has_value()) { fallback.set_evidence_ordinal(*ordinal); }
      auto [view, owner] = fallback.evaluate(parameters.filter_use_like_shift_and);
      GQE_EXPECTS(owner != nullptr,
                  "qep::project_task::next: computed expression must own evaluation result");
      output = std::move(owner);
    }
    computed_results.push_back(std::move(output));
  }
  if (!gathered.has_value()) {
    // Opt-in evidence: every root read the operands at their positions.
    utility::evidence_op_outcome("gather", "indirect");
  }

  auto output = build_output(logical, std::move(computed_results), stream_handle);
  order_deallocation_after_stream_use(inputs, stream_handle);
  return output;
}

}  // namespace qep
}  // namespace gqe
