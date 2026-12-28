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

#include <gqe/executor/qep_task_graph_transformation.hpp>

#include <gqe/executor/eval.hpp>
#include <gqe/executor/qep_adapter.hpp>
#include <gqe/executor/task.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/qep/algorithms.hpp>
#include <gqe/qep/query_execution_plan.hpp>
#include <gqe/qep/task.hpp>
#include <gqe/qep/task_metadata.hpp>
#include <gqe/qep/traits/splittable_source_trait.hpp>
#include <gqe/qep/traits/static_iterate_split_trait.hpp>
#include <gqe/query_context.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gqe {

namespace {

// ----- Evidence identities -----

/**
 * @brief Return the evidence name of a lowering role.
 *
 * Names match the enumerator identifiers. A value without a name maps to `unknown_role`.
 */
[[nodiscard]] char const* evidence_role_name(qep::lowering_role role) noexcept
{
  switch (role) {
    case qep::lowering_role::invalid: return "invalid";
    case qep::lowering_role::read: return "read";
    case qep::lowering_role::aggregate_reduce: return "aggregate_reduce";
    case qep::lowering_role::aggregate_partial: return "aggregate_partial";
    case qep::lowering_role::aggregate_final: return "aggregate_final";
    case qep::lowering_role::aggregate_build: return "aggregate_build";
    case qep::lowering_role::aggregate_scan: return "aggregate_scan";
    case qep::lowering_role::top_k: return "top_k";
    case qep::lowering_role::filter: return "filter";
    case qep::lowering_role::project: return "project";
    case qep::lowering_role::materialize_input: return "materialize_input";
    case qep::lowering_role::write: return "write";
    case qep::lowering_role::join_build: return "join_build";
    case qep::lowering_role::join_probe: return "join_probe";
    case qep::lowering_role::materialize_output: return "materialize_output";
    case qep::lowering_role::sort: return "sort";
    case qep::lowering_role::fetch: return "fetch";
    case qep::lowering_role::join_complete: return "join_complete";
    case qep::lowering_role::join_scan: return "join_scan";
    case qep::lowering_role::read_resolve: return "read_resolve";
    case qep::lowering_role::join_materialize: return "join_materialize";
    case qep::lowering_role::window: return "window";
  }
  return "unknown_role";
}

/**
 * @brief Evidence identity of one normalized QEP task.
 */
struct evidence_task_label {
  std::string key;     ///< Task key, such as `r12.join_probe` or `x7@r12.join_probe`.
  std::string anchor;  ///< Stable key of the task itself or of its nearest keyed ancestor.
  std::string type;    ///< Demangled dynamic type of the normalized QEP task.
};

/** @brief Evidence identities keyed by normalized QEP task. */
using evidence_task_labels = std::unordered_map<qep::task const*, evidence_task_label>;

/**
 * @brief Compute evidence identities for every task of a normalized QEP.
 *
 * A task cloned from the physical lowering has the stable key `r<relation id>.<lowering role>`.
 * A task inserted by normalization has no stable key. It is named `x<topological index>@<anchor>`,
 * where the anchor is the key inherited along first predecessors from the nearest keyed task.
 * This name is execution-local. The topological index depends on the plan builder's task order,
 * which is not reproducible across equivalent plan constructions, so consumers must not compare
 * `x` names across executions.
 *
 * Returns an empty map when evidence is disabled. Returns an empty map and counts a lost record
 * when building the identities fails.
 */
[[nodiscard]] evidence_task_labels make_evidence_task_labels(
  qep::pipeline_normalization_result const& normalized) noexcept
{
  evidence_task_labels labels;
  if (!utility::evidence_enabled()) { return labels; }
  try {
    auto const& plan        = normalized.plan();
    auto const& stable_keys = normalized.stable_keys();
    auto const& order       = normalized.metadata().topological_order;
    labels.reserve(order.size());
    for (std::size_t index = 0; index < order.size(); ++index) {
      auto const* current = order[index];
      evidence_task_label label;
      if (auto const found = stable_keys.find(current); found != stable_keys.end()) {
        label.key =
          std::format("r{}.{}", found->second.relation_id, evidence_role_name(found->second.role));
        label.anchor = label.key;
      } else {
        label.anchor            = "none";
        auto const predecessors = plan.predecessors(current);
        if (!predecessors.empty()) {
          if (auto const pred = labels.find(predecessors.front()); pred != labels.end()) {
            label.anchor = pred->second.anchor;
          }
        }
        label.key = std::format("x{}@{}", index, label.anchor);
      }
      label.type = utility::demangled_type_name(typeid(*current));
      labels.emplace(current, std::move(label));
    }
  } catch (...) {
    labels.clear();
    utility::evidence_record_loss();
  }
  return labels;
}

/**
 * @brief Mutable state carried across per-task lowering steps.
 *
 * The state collected as we walk the QEP is:
 *
 *   - output tasks per QEP task (for wiring dependencies),
 *   - the running task id,
 *   - each pipeline's depth-layered stage,
 *   - and the stage roots collected while lowering.
 *
 * See `qep_task_graph_transform` for the lowering algorithm and stage-root rules.
 */
struct transform_state {
  context_reference ctx_ref;  ///< Execution context shared by every adapter task.
  qep::pipeline_partition const* partition =
    nullptr;  ///< QEP pipeline partition (borrowed; owned by the driver).
  std::unordered_map<qep::pipeline_id, int32_t>
    pipeline_stage;  ///< Depth-layered stage of each pipeline.
  std::unordered_map<qep::task const*, std::vector<std::shared_ptr<task>>>
    outputs;  ///< Output adapter tasks per QEP task.
  std::unordered_map<qep::task const*, cudf::size_type>
    fold_input_adapter_counts;  ///< Static input-adapter count for each fold.
  int32_t current_task_id = 0;  ///< Running, globally-unique adapter task id.
  std::vector<std::shared_ptr<task>>
    stage_roots;  ///< Stage roots, in registration order; grouped by `build_stage_root_tasks`.
  std::vector<qep::task const*>
    chain_heads;  ///< CP9 C0: the first QEP task of each chain of two or more stateless
                  ///< transforms, in lowering order. Its outputs are the chain adapters.
  std::vector<std::shared_ptr<literal_scalar_cache>>
    literal_scalar_caches;  ///< H2 item 2: one per QEP operator whose clones share one; moved
                            ///< into the task graph.

  /** @brief The depth-layered stage of the pipeline that owns QEP task `qt`. */
  [[nodiscard]] int32_t stage_of(qep::task const* qt) const
  {
    return pipeline_stage.at(partition->task_to_pipeline.at(qt));
  }

  /** @brief Mark task `t` as a root of its own stage (`t->stage_id()`). */
  void register_root(std::shared_ptr<task> t) { stage_roots.push_back(std::move(t)); }

  /**
   * @brief Lay the registered roots out as the dense, stage-ordered `task_graph::stage_root_tasks`.
   *
   * Entry `s` lists stage `s`'s roots, each assigned a unique-within-stage pipeline id via
   * `assign_pipeline`. The executor walks the outer vector in order, so the index must equal the
   * stage id. Every stage has at least one root, so the layout is dense (no entry is empty).
   */
  [[nodiscard]] std::vector<std::vector<std::weak_ptr<task>>> build_stage_root_tasks() const
  {
    int32_t max_stage = -1;
    for (auto const& root : stage_roots) {
      max_stage = std::max(max_stage, root->stage_id());
    }

    std::vector<std::vector<std::weak_ptr<task>>> stage_root_tasks(
      static_cast<std::size_t>(max_stage + 1));
    for (auto const& root : stage_roots) {
      auto& stage_tasks = stage_root_tasks[static_cast<std::size_t>(root->stage_id())];
      root->assign_pipeline(static_cast<int32_t>(stage_tasks.size()));
      stage_tasks.push_back(root);
    }
    return stage_root_tasks;
  }
};

/**
 * @brief Decide the split count for a splittable iterate task.
 *
 * Clamps `static_iterate_split_trait::max_splits()` by
 * `query_context::parameters::num_partitions`.
 */
cudf::size_type decide_iterate_split_count(qep::static_iterate_split_trait const& splittable,
                                           query_context const& query_ctx)
{
  auto const max_supported = splittable.max_splits();
  auto const cap           = static_cast<cudf::size_type>(query_ctx.parameters.num_partitions);
  return std::max<cudf::size_type>(1, std::min(max_supported, cap));
}

/**
 * @brief Visitor that lowers one QEP task into its adapter(s) and wires dependencies.
 *
 * Driven once per QEP task in topological order so that every predecessor's adapters are
 * already registered in `_state->outputs` when this visitor lowers a task.
 */
class transform_visitor : public qep::qep_visitor {
 public:
  transform_visitor(qep::query_execution_plan const* qep,
                    transform_state* state,
                    query_context const* query_ctx,
                    evidence_task_labels const* evidence_labels)
    : _qep(qep), _state(state), _query_ctx(query_ctx), _evidence_labels(evidence_labels)
  {
  }

  void visit(qep::iterate_task const& qep_task) override
  {
    auto const preds = _qep->predecessors(&qep_task);

    // Per-partition adapters share the predecessor adapters as their dependencies. The
    // adapter concatenates each predecessor's qep_state container into a single `initialize`
    // input. The pipeline driver registers each predecessor as an exit of its own pipeline,
    // so no breaker is needed here.
    std::vector<std::shared_ptr<task>> shared_deps;
    for (auto const* pred : preds) {
      auto const& pred_adapters = _state->outputs.at(pred);
      GQE_EXPECTS(pred_adapters.size() == 1,
                  "qep_task_graph_transform: iterate predecessor must produce a single "
                  "adapter");
      shared_deps.push_back(pred_adapters.front());
    }

    auto const stage       = _state->stage_of(&qep_task);
    auto const* source     = dynamic_cast<qep::splittable_source_trait const*>(&qep_task);
    auto const* splittable = dynamic_cast<qep::static_iterate_split_trait const*>(&qep_task);
    GQE_EXPECTS(source == nullptr || splittable == nullptr,
                "qep_task_graph_transform: iterate task must not implement both source and "
                "static split traits");
    std::vector<std::shared_ptr<task>> adapters;
    if (source != nullptr) {
      auto const work_count = source->work_unit_count();
      auto const cap = static_cast<std::size_t>(std::max(1, _query_ctx->parameters.num_partitions));
      auto const count = cap;
      adapters.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        auto const range = qep::balanced_source_work_range({0, work_count}, i, count);
        adapters.push_back(std::make_shared<iterate_adapter_task>(
          _state->ctx_ref, _state->current_task_id++, stage, shared_deps, source->split(range)));
      }
    } else if (splittable != nullptr) {
      cudf::size_type N;
      if (auto const input = splittable->required_split_count_from_fold_input()) {
        GQE_EXPECTS(
          *input < preds.size(),
          "qep_task_graph_transform: required split-count fold input index is out of range");
        auto const count = _state->fold_input_adapter_counts.find(preds[*input]);
        GQE_EXPECTS(
          count != _state->fold_input_adapter_counts.end(),
          "qep_task_graph_transform: required split-count input must be a fold predecessor");
        N = count->second;
        GQE_EXPECTS(N > 0 && N <= splittable->max_splits(),
                    "qep_task_graph_transform: required fold input-adapter count exceeds scan "
                    "split capacity");
      } else if (auto const fixed = splittable->fixed_split_count()) {
        // UC08 E1: a fixed count (key-partitioned reads), not capped by `num_partitions`.
        N = *fixed;
        GQE_EXPECTS(N > 0 && N <= splittable->max_splits(),
                    "qep_task_graph_transform: fixed split count is outside [1, max_splits]");
      } else {
        N = decide_iterate_split_count(*splittable, *_query_ctx);
      }
      adapters.reserve(N);
      for (cudf::size_type i = 0; i < N; ++i) {
        adapters.push_back(std::make_shared<iterate_adapter_task>(
          _state->ctx_ref, _state->current_task_id++, stage, shared_deps, splittable->split(i, N)));
      }
    } else {
      adapters.push_back(std::make_shared<iterate_adapter_task>(
        _state->ctx_ref,
        _state->current_task_id++,
        stage,
        std::move(shared_deps),
        qep::clone_qep_task_as<qep::iterate_task>(qep_task)));
    }
    for (std::size_t index = 0; index < adapters.size(); ++index) {
      assign_evidence_identity(qep_task, adapters[index].get(), index);
    }
    GQE_LOG_TRACE(
      "qep_task_graph_transform: lowered iterate_task into {} adapter(s) (splittable={})",
      adapters.size(),
      source != nullptr || splittable != nullptr);
    _state->outputs[&qep_task] = std::move(adapters);
  }

  void visit(qep::stateless_transform_task const& qep_task) override
  {
    auto const preds = _qep->predecessors(&qep_task);
    GQE_EXPECTS(!preds.empty(),
                "qep_task_graph_transform: stateless_transform_task must have at least one "
                "predecessor");

    // Each predecessor must satisfy two preconditions:
    //
    //  1. It is pipelined, not a pipeline breaker. `stateless_transform_task` has no `initialize`,
    //     so it has no materialized inputs; a breaker's result would have nowhere to go.
    //  2. It has the same number of partitions as the others. The predecessors' outputs are zipped
    //     chunk-wise (chunk i of each goes to one adapter, whose `next` horizontally concatenates
    //     them), so the partition counts must match.
    auto const num_partitions = _state->outputs.at(preds.front()).size();
    for (auto const* pred : preds) {
      GQE_EXPECTS(
        !pred->is_pipeline_breaker(),
        "qep_task_graph_transform: stateless_transform_task predecessors must be pipelined "
        "(non-pipeline-breaker) inputs");
      GQE_EXPECTS(_state->outputs.at(pred).size() == num_partitions,
                  "qep_task_graph_transform: stateless_transform_task predecessors must share the "
                  "same number of partitions");
    }

    // CP9 C0: extend the predecessor's chain instead of lowering new adapters (see
    // `chain_predecessor`).
    if (auto const* chained = chain_predecessor(qep_task, preds)) {
      append_to_chain(qep_task, chained);
      return;
    }

    // Each adapter is a pure pipeline stage (not a pipeline breaker), so it stays in its
    // predecessors' stage.
    auto const stage           = _state->stage_of(&qep_task);
    auto const literal_scalars = literal_scalars_for(qep_task);
    std::vector<std::shared_ptr<task>> adapters;
    adapters.reserve(num_partitions);
    for (std::size_t chunk = 0; chunk < num_partitions; ++chunk) {
      // deps = [predecessor_0[chunk], predecessor_1[chunk], ...]
      std::vector<std::shared_ptr<task>> deps;
      deps.reserve(preds.size());
      for (auto const* pred : preds) {
        deps.push_back(_state->outputs.at(pred)[chunk]);
      }
      adapters.push_back(std::make_shared<stateless_transform_adapter_task>(
        _state->ctx_ref,
        _state->current_task_id++,
        stage,
        std::move(deps),
        clone_sharing_literal_scalars(qep_task, literal_scalars)));
    }
    for (std::size_t index = 0; index < adapters.size(); ++index) {
      assign_evidence_identity(qep_task, adapters[index].get(), index);
    }
    GQE_LOG_TRACE("qep_task_graph_transform: lowered stateless_transform_task into {} adapter(s)",
                  adapters.size());
    _state->outputs[&qep_task] = std::move(adapters);
  }

  void visit(qep::fold_task const& qep_task) override
  {
    auto const preds = _qep->predecessors(&qep_task);
    GQE_EXPECTS(!preds.empty(),
                "qep_task_graph_transform: fold_task must have at least one predecessor");

    // Each predecessor must satisfy two preconditions:
    //
    //  1. It is pipelined, not a pipeline breaker. `fold_task::initialize` takes no inputs, so the
    //     fold has no materialized inputs; a breaker's result would have nowhere to go.
    //  2. It has the same number of partitions as the others. The predecessors' outputs are zipped
    //     chunk-wise (chunk i of each goes to one accumulate adapter, whose `next` horizontally
    //     concatenates them), so the partition counts must match.
    auto const num_partitions                    = _state->outputs.at(preds.front()).size();
    _state->fold_input_adapter_counts[&qep_task] = static_cast<cudf::size_type>(num_partitions);
    for (auto const* pred : preds) {
      GQE_EXPECTS(!pred->is_pipeline_breaker(),
                  "qep_task_graph_transform: fold_task predecessors must be pipelined "
                  "(non-pipeline-breaker) inputs");
      GQE_EXPECTS(_state->outputs.at(pred).size() == num_partitions,
                  "qep_task_graph_transform: fold_task predecessors must share the same number of "
                  "partitions");
    }

    // The fold is a pipeline breaker: its N accumulate adapters are stage roots in the fold's own
    // stage; the single finalize is a root one stage deeper, after the fan-in barrier.
    auto const accumulate_stage = _state->stage_of(&qep_task);
    auto const finalize_stage   = accumulate_stage + 1;

    // One accumulate adapter per chunk, all sharing one accumulator. They stay in the predecessors'
    // stage: pipeline_id propagation through the dep edges keeps each accumulate adapter and its
    // predecessor chunks in one pipeline.
    auto const shared_accumulator = fold_accumulate_adapter_task::make_shared_accumulator();
    std::vector<std::shared_ptr<task>> accumulate_adapters;
    accumulate_adapters.reserve(num_partitions);
    for (std::size_t chunk = 0; chunk < num_partitions; ++chunk) {
      // deps = [predecessor_0[chunk], predecessor_1[chunk], ...]
      std::vector<std::shared_ptr<task>> deps;
      deps.reserve(preds.size());
      for (auto const* pred : preds) {
        deps.push_back(_state->outputs.at(pred)[chunk]);
      }
      auto accumulate = std::make_shared<fold_accumulate_adapter_task>(
        _state->ctx_ref,
        _state->current_task_id++,
        accumulate_stage,
        std::move(deps),
        shared_accumulator,
        qep::clone_qep_task_as<qep::fold_task>(qep_task));
      assign_evidence_identity(qep_task, accumulate.get(), chunk);
      _state->register_root(accumulate);
      accumulate_adapters.push_back(std::move(accumulate));
    }

    auto finalize_adapter = std::make_shared<fold_finalize_adapter_task>(
      _state->ctx_ref,
      _state->current_task_id++,
      finalize_stage,
      accumulate_adapters,
      qep::clone_qep_task_as<qep::fold_task>(qep_task));
    assign_evidence_identity(
      qep_task, finalize_adapter.get(), evidence_task_identity::finalize_adapter_index);
    _state->register_root(finalize_adapter);
    GQE_LOG_TRACE(
      "qep_task_graph_transform: lowered fold_task into {} accumulate adapter(s) + 1 "
      "finalize adapter",
      accumulate_adapters.size());
    _state->outputs[&qep_task] = {finalize_adapter};
  }

  void visit(qep::stateful_transform_task const& qep_task) override
  {
    auto preds = _qep->predecessors(&qep_task);

    // Per the QEP task contract, partition predecessors by pipeline-breaker-ness: materialized
    // inputs (breakers) are the arguments to `initialize`; pipelined inputs (data pipelines) are
    // the arguments to `next`. `stable_partition` groups them as `[materialized..., pipelined...]`
    // while preserving each group's positional order.
    auto const pipelined_begin =
      std::stable_partition(preds.begin(), preds.end(), [](qep::task const* pred) {
        return pred->is_pipeline_breaker();
      });
    auto const num_materialized =
      static_cast<std::size_t>(std::distance(preds.begin(), pipelined_begin));

    // Each materialized predecessor lowers to a single adapter (e.g. a fold finalize); they are
    // shared by every per-partition adapter.
    std::vector<std::shared_ptr<task>> materialized_adapters;
    materialized_adapters.reserve(num_materialized);
    for (auto it = preds.begin(); it != pipelined_begin; ++it) {
      auto const& pred_adapters = _state->outputs.at(*it);
      GQE_EXPECTS(pred_adapters.size() == 1,
                  "qep_task_graph_transform: stateful_transform materialized predecessor must "
                  "produce a single adapter");
      materialized_adapters.push_back(pred_adapters.front());
    }

    // The pipelined predecessors (the streaming side) fan out into partition adapters. Their
    // outputs are zipped chunk-wise: chunk i of each predecessor goes to one stateful_transform
    // adapter, whose `next` horizontally concatenates them (the contract's pipelined-argument
    // partition). One adapter is created per chunk, all sharing one accumulator; the pipelined
    // predecessors must therefore share the same number of partitions.
    GQE_EXPECTS(
      pipelined_begin != preds.end(),
      "qep_task_graph_transform: stateful_transform_task must have at least one pipelined "
      "predecessor");
    auto const num_partitions = _state->outputs.at(*pipelined_begin).size();
    for (auto it = pipelined_begin; it != preds.end(); ++it) {
      GQE_EXPECTS(_state->outputs.at(*it).size() == num_partitions,
                  "qep_task_graph_transform: stateful_transform pipelined predecessors must share "
                  "the same number of partitions");
    }

    auto const stage              = _state->stage_of(&qep_task);
    auto const shared_accumulator = stateful_transform_adapter_task::make_shared_accumulator();
    std::vector<std::shared_ptr<task>> adapters;
    adapters.reserve(num_partitions);
    for (std::size_t chunk = 0; chunk < num_partitions; ++chunk) {
      // deps = [materialized..., pipelined_0[chunk], pipelined_1[chunk], ...]
      std::vector<std::shared_ptr<task>> deps = materialized_adapters;
      for (auto it = pipelined_begin; it != preds.end(); ++it) {
        deps.push_back(_state->outputs.at(*it)[chunk]);
      }
      adapters.push_back(std::make_shared<stateful_transform_adapter_task>(
        _state->ctx_ref,
        _state->current_task_id++,
        stage,
        std::move(deps),
        num_materialized,
        shared_accumulator,
        qep::clone_qep_task_as<qep::stateful_transform_task>(qep_task)));
    }
    for (std::size_t index = 0; index < adapters.size(); ++index) {
      assign_evidence_identity(qep_task, adapters[index].get(), index);
    }
    GQE_LOG_TRACE(
      "qep_task_graph_transform: lowered stateful_transform_task into {} adapter(s) "
      "({} materialized input(s))",
      adapters.size(),
      num_materialized);
    _state->outputs[&qep_task] = std::move(adapters);
  }

 private:
  /**
   * @brief CP9 C0: return the predecessor whose chain adapters `qep_task` joins, or null.
   *
   * A stateless transform joins its predecessor's chain when all of the following hold.
   *
   *  - `use_chain_tasks` is set.
   *  - It has exactly one predecessor, a stateless transform in the same stage.
   *  - That predecessor has exactly one successor, this transform. No other consumer then reads
   *    the predecessor's per-partition output, which the chain no longer publishes.
   *  - Every adapter of the predecessor is a stateless adapter that has not run.
   *
   * The adapters of a stateless transform are one per partition, so the joining transform keeps
   * the predecessor's partitioning.
   */
  [[nodiscard]] qep::task const* chain_predecessor(qep::stateless_transform_task const& qep_task,
                                                   std::span<qep::task const* const> preds) const
  {
    if (!_query_ctx->parameters.use_chain_tasks || preds.size() != 1) { return nullptr; }
    auto const* pred = preds.front();
    if (dynamic_cast<qep::stateless_transform_task const*>(pred) == nullptr) { return nullptr; }
    if (_qep->successors_view(pred).size() != 1) { return nullptr; }
    if (_state->stage_of(pred) != _state->stage_of(&qep_task)) { return nullptr; }
    auto const& pred_adapters = _state->outputs.at(pred);
    if (pred_adapters.empty()) { return nullptr; }
    for (auto const& adapter : pred_adapters) {
      if (dynamic_cast<stateless_transform_adapter_task*>(adapter.get()) == nullptr) {
        return nullptr;
      }
    }
    return pred;
  }

  /**
   * @brief CP9 C0: append a clone of `qep_task` to every chain adapter of `pred`.
   *
   * The adapters become the outputs of `qep_task` as well. The predecessor's entry keeps them, so
   * the evidence manifest still lists one stateless adapter per partition for every member.
   */
  void append_to_chain(qep::stateless_transform_task const& qep_task, qep::task const* pred)
  {
    auto adapters              = _state->outputs.at(pred);
    auto const literal_scalars = literal_scalars_for(qep_task);
    for (std::size_t index = 0; index < adapters.size(); ++index) {
      auto* const chain = static_cast<stateless_transform_adapter_task*>(adapters[index].get());
      if (chain->chain_length() == 1 && index == 0) { record_chain_head(pred); }
      chain->append_chain_member(clone_sharing_literal_scalars(qep_task, literal_scalars));
      assign_chain_member_evidence_identity(qep_task, *chain, index);
    }
    GQE_LOG_TRACE(
      "qep_task_graph_transform: appended stateless_transform_task to {} chain adapter(s) "
      "(chain length {})",
      adapters.size(),
      static_cast<stateless_transform_adapter_task*>(adapters.front().get())->chain_length());
    _state->outputs[&qep_task] = std::move(adapters);
  }

  /**
   * @brief H2 item 2: the literal scalar cache all partition clones of `qep_task` share, kept by
   * the task graph; null unless `cache_literal_scalars` is set and the operator builds literal
   * scalars.
   */
  [[nodiscard]] std::shared_ptr<literal_scalar_cache> literal_scalars_for(
    qep::stateless_transform_task const& qep_task)
  {
    if (!_state->ctx_ref._query_context->parameters.cache_literal_scalars ||
        !qep_task.evaluates_literal_scalars()) {
      return nullptr;
    }
    auto cache = std::make_shared<literal_scalar_cache>();
    _state->literal_scalar_caches.push_back(cache);
    return cache;
  }

  /** @brief A clone of `qep_task` for one partition, given `literal_scalars` if not null. */
  [[nodiscard]] static std::unique_ptr<qep::stateless_transform_task> clone_sharing_literal_scalars(
    qep::stateless_transform_task const& qep_task,
    std::shared_ptr<literal_scalar_cache> const& literal_scalars)
  {
    auto clone = qep::clone_qep_task_as<qep::stateless_transform_task>(qep_task);
    if (literal_scalars != nullptr) { clone->share_literal_scalars(literal_scalars); }
    return clone;
  }

  /**
   * @brief Record `head`, the only member of adapters that are about to become a chain.
   */
  void record_chain_head(qep::task const* head) { _state->chain_heads.push_back(head); }

  /**
   * @brief Assign the evidence identity of `qep_task` to the last member of `chain`.
   *
   * A no-op when evidence is disabled. A missing identity is counted as a lost record.
   */
  void assign_chain_member_evidence_identity(qep::task const& qep_task,
                                             stateless_transform_adapter_task& chain,
                                             std::size_t adapter_index) const noexcept
  {
    if (_evidence_labels == nullptr || _evidence_labels->empty()) { return; }
    try {
      auto const label = _evidence_labels->find(&qep_task);
      if (label == _evidence_labels->end()) {
        utility::evidence_record_loss();
        return;
      }
      chain.set_chain_member_evidence_identity(
        chain.chain_length() - 1, label->second.key, adapter_index, label->second.type);
    } catch (...) {
      utility::evidence_record_loss();
    }
  }

  /**
   * @brief Assign the evidence identity of `qep_task` to one of its adapters.
   *
   * A no-op when evidence is disabled. A missing identity is counted as a lost record.
   */
  void assign_evidence_identity(qep::task const& qep_task,
                                task* adapter,
                                std::size_t adapter_index) const noexcept
  {
    if (_evidence_labels == nullptr || _evidence_labels->empty() || adapter == nullptr) { return; }
    try {
      auto const label = _evidence_labels->find(&qep_task);
      auto* const identity = dynamic_cast<evidence_task_identity*>(adapter);
      if (label == _evidence_labels->end() || identity == nullptr) {
        utility::evidence_record_loss();
        return;
      }
      identity->set_evidence_identity(label->second.key, adapter_index, label->second.type);
    } catch (...) {
      utility::evidence_record_loss();
    }
  }

  qep::query_execution_plan const* _qep;
  transform_state* _state;
  query_context const* _query_ctx;
  evidence_task_labels const* _evidence_labels;  ///< Empty when evidence is disabled.
};

/**
 * @brief ASAP upsweep: compute the earliest stage each pipeline can occupy.
 *
 * Walks the pipelines in topological order so every predecessor is final before it is read. A
 * pipeline's stage is the longest weighted path from a source; each cross-pipeline (breaker) edge
 * advances the stage by two (one boundary for the fan-in, one for the fan-out).
 *
 * @param[in] partition The QEP's pipeline partition, providing each pipeline's predecessors.
 * @param[in] pipeline_topo The pipelines in topological order.
 *
 * @return The earliest stage of each pipeline.
 */
[[nodiscard]] std::unordered_map<qep::pipeline_id, int32_t> stage_upsweep(
  qep::pipeline_partition const& partition, std::span<qep::pipeline_id const> pipeline_topo)
{
  std::unordered_map<qep::pipeline_id, int32_t> asap;
  asap.reserve(partition.num_pipelines);
  for (auto pid : pipeline_topo) {
    int32_t stage = 0;
    for (auto pred : partition.predecessors.at(pid)) {
      stage = std::max(stage, asap.at(pred) + 2);
    }
    asap[pid] = stage;
  }
  return asap;
}

/**
 * @brief ALAP downsweep: push each pipeline to the latest stage its successors allow.
 *
 * Walks the topological order in reverse so every successor is final before it is read. A terminal
 * pipeline (no successors) is anchored at its ASAP stage; otherwise its stage is two below the
 * earliest of its successors.
 *
 * @param[in] partition The QEP's pipeline partition, providing each pipeline's successors.
 * @param[in] pipeline_topo The pipelines in topological order.
 * @param[in] asap The earliest stage of each pipeline, from `stage_upsweep`.
 *
 * @return The final depth-layered stage of each pipeline.
 */
[[nodiscard]] std::unordered_map<qep::pipeline_id, int32_t> stage_downsweep(
  qep::pipeline_partition const& partition,
  std::span<qep::pipeline_id const> pipeline_topo,
  std::unordered_map<qep::pipeline_id, int32_t> const& asap)
{
  std::unordered_map<qep::pipeline_id, int32_t> pipeline_stage;
  pipeline_stage.reserve(partition.num_pipelines);
  for (auto pid : std::views::reverse(pipeline_topo)) {
    auto const& succs = partition.successors.at(pid);
    if (succs.empty()) {
      pipeline_stage[pid] = asap.at(pid);
    } else {
      int32_t consumer_stage = pipeline_stage.at(succs.front());
      for (auto succ : succs) {
        consumer_stage = std::min(consumer_stage, pipeline_stage.at(succ));
      }
      pipeline_stage[pid] = consumer_stage - 2;
    }
  }
  return pipeline_stage;
}

/**
 * @brief Collect the task graph's top-level root tasks and register the terminal sink roots.
 *
 * The QEP's terminal tasks supply the task graph's top-level root tasks; their output tasks anchor
 * the entire graph via shared_ptr deps. A non-breaker terminal is itself a sink stage root; a
 * breaker's output was already registered as a root when the breaker was lowered.
 *
 * @param[in] qep The query execution plan being lowered.
 * @param[in] all_tasks All tasks of the QEP, from which the terminals are computed.
 * @param[in,out] state The lowering state; each terminal sink root is registered into it.
 *
 * @return The task graph's top-level root tasks.
 */
[[nodiscard]] std::vector<std::shared_ptr<task>> collect_root_tasks(
  qep::query_execution_plan const& qep,
  std::span<qep::task const* const> all_tasks,
  transform_state& state)
{
  std::vector<std::shared_ptr<task>> root_tasks;
  for (auto* qep_task : qep::terminals(qep, all_tasks)) {
    for (auto const& t : state.outputs.at(qep_task)) {
      root_tasks.push_back(t);
      // A non-breaker terminal is itself a sink root; a breaker's output was already registered.
      if (!qep_task->is_pipeline_breaker()) { state.register_root(t); }
    }
  }
  return root_tasks;
}

/**
 * @brief Return the evidence family name of an adapter, after its class.
 */
[[nodiscard]] char const* evidence_adapter_family(task const* adapter) noexcept
{
  if (dynamic_cast<stateless_transform_adapter_task const*>(adapter) != nullptr) {
    return "stateless";
  }
  if (dynamic_cast<fold_accumulate_adapter_task const*>(adapter) != nullptr) {
    return "fold_accumulate";
  }
  if (dynamic_cast<fold_finalize_adapter_task const*>(adapter) != nullptr) {
    return "fold_finalize";
  }
  if (dynamic_cast<iterate_adapter_task const*>(adapter) != nullptr) { return "iterate"; }
  if (dynamic_cast<stateful_transform_adapter_task const*>(adapter) != nullptr) {
    return "stateful_transform";
  }
  return "unknown";
}

/**
 * @brief Emit the opt-in evidence manifest of a lowered QEP.
 *
 * Emits the NVTX mark `gqe_evidence:task_manifest:<query uuid>:<task count>`, then one mark
 * `gqe_evidence:task:<key>:<adapter count>:<type>:adapters=<index>/<family>,...` per task in
 * topological order, and one `GQE_EVIDENCE task_manifest ...` log line listing the same entries.
 * The adapter count of a fold is its number of accumulate adapters. Each fold has one finalize
 * adapter in addition, listed as `f/fold_finalize`. Families are `stateless`, `fold_accumulate`,
 * `fold_finalize`, `iterate`, and `stateful_transform`, after the adapter classes. Because `<type>`
 * may contain `:`, consumers split the adapter list at the last `:adapters=`.
 */
void emit_evidence_task_manifest(query_context const& query_ctx,
                                 std::span<qep::task const* const> order,
                                 evidence_task_labels const& labels,
                                 transform_state const& state) noexcept
{
  if (labels.empty()) { return; }
  try {
    auto const query_id = query_ctx.query_id.to_string();
    utility::evidence_mark("task_manifest", std::format("{}:{}", query_id, order.size()));
    auto log = std::format("task_manifest query={} tasks={}", query_id, order.size());
    for (auto const* current : order) {
      auto const label = labels.find(current);
      if (label == labels.end()) { continue; }
      std::size_t adapter_count = 0;
      std::string adapters{"adapters="};
      if (auto const fold = state.fold_input_adapter_counts.find(current);
          fold != state.fold_input_adapter_counts.end()) {
        adapter_count = static_cast<std::size_t>(fold->second);
        for (std::size_t index = 0; index < adapter_count; ++index) {
          adapters += std::format("{}/fold_accumulate,", index);
        }
        adapters += "f/fold_finalize";
      } else if (auto const outputs = state.outputs.find(current); outputs != state.outputs.end()) {
        adapter_count = outputs->second.size();
        for (std::size_t index = 0; index < adapter_count; ++index) {
          if (index > 0) { adapters += ','; }
          adapters += std::format(
            "{}/{}", index, evidence_adapter_family(outputs->second[index].get()));
        }
      }
      auto const detail = std::format(
        "{}:{}:{}:{}", label->second.key, adapter_count, label->second.type, adapters);
      utility::evidence_mark("task", detail);
      log += " [";
      log += detail;
      log += "]";
    }
    // CP9 C0: one `gqe_evidence:chain:<partition>:<label>,<label>,...` mark per chain adapter, in
    // the order of the chains' heads and then of the partitions. The labels are those of the
    // members' `gqe_task` ranges, in execution order.
    for (auto const* head : state.chain_heads) {
      auto const outputs = state.outputs.find(head);
      if (outputs == state.outputs.end()) { continue; }
      for (std::size_t partition = 0; partition < outputs->second.size(); ++partition) {
        auto const* chain =
          dynamic_cast<stateless_transform_adapter_task const*>(outputs->second[partition].get());
        if (chain == nullptr || chain->chain_length() < 2) {
          utility::evidence_record_loss();
          continue;
        }
        std::string members;
        for (auto const label : chain->evidence_chain_labels()) {
          if (!members.empty()) { members += ','; }
          members += label;
        }
        auto const detail = std::format("{}:{}", partition, members);
        utility::evidence_mark("chain", detail);
        log += " [chain:";
        log += detail;
        log += "]";
      }
    }
    utility::evidence_log(log);
  } catch (...) {
    utility::evidence_record_loss();
  }
}

}  // namespace

std::unique_ptr<task_graph> qep_task_graph_transform(
  context_reference ctx_ref, qep::pipeline_normalization_result const& normalized)
{
  GQE_EXPECTS(ctx_ref._query_context->parameters.source_reader != source_reader_type::deferred,
              "qep_task_graph_transform: source_reader=deferred is not supported by qep_task_graph",
              std::invalid_argument);

  auto const& qep           = normalized.plan();
  auto const& metadata      = normalized.metadata();
  auto const& partition     = metadata.pipelines;
  auto const& global_topo   = metadata.topological_order;
  auto const& pipeline_topo = metadata.pipeline_topological_order;
  auto const all_tasks      = qep.tasks();

  // Phase 1: assign each pipeline to a stage via depth-layered staging — a forward ASAP upsweep
  // followed by a reverse ALAP downsweep.
  auto const asap     = stage_upsweep(partition, pipeline_topo);
  auto pipeline_stage = stage_downsweep(partition, pipeline_topo, asap);

  transform_state state{
    .ctx_ref = ctx_ref, .partition = &partition, .pipeline_stage = std::move(pipeline_stage)};
  auto const evidence_labels = make_evidence_task_labels(normalized);
  transform_visitor visitor{&qep, &state, ctx_ref._query_context, &evidence_labels};

  // Phase 2: lower each QEP task in topological order, so every predecessor's adapters are already
  // in `state.outputs` when its consumer is lowered. A breaker's visitor also registers its fan-in
  // and output tasks as roots.
  for (auto* current : global_topo) {
    current->accept(visitor);
  }

  // Phase 3: register the terminal sink roots and collect the task graph's top-level root tasks.
  auto root_tasks = collect_root_tasks(qep, std::span<qep::task const* const>(all_tasks), state);
  GQE_EXPECTS(!root_tasks.empty(), "qep_task_graph_transform: QEP has no terminal tasks");

  // Opt-in evidence: enumerate the lowered tasks with their stable keys and adapter counts.
  emit_evidence_task_manifest(*ctx_ref._query_context,
                              std::span<qep::task const* const>(global_topo),
                              evidence_labels,
                              state);

  return std::make_unique<task_graph>(
    task_graph{.root_tasks            = std::move(root_tasks),
               .stage_root_tasks      = state.build_stage_root_tasks(),
               .write_statistics      = nullptr,
               .literal_scalar_caches = std::move(state.literal_scalar_caches)});
}

}  // namespace gqe
