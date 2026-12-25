/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/logical/relation.hpp>

#include <cudf/types.hpp>

#include <substrait/algebra.pb.h>
#include <substrait/plan.pb.h>

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gqe {

struct ddl_command {
  enum class operation { create_table, create_or_replace_table, drop_table, drop_table_if_exists };
  operation op;
  std::string table_name;
  std::vector<std::string> column_names;
  std::vector<cudf::data_type> column_types;
  // All UNIQUE / PRIMARY KEY constraints as key-sets (column index lists).
  // Size 1 = single-column, size >= 2 = composite. Indices are into column_names / column_types.
  std::vector<std::vector<std::size_t>> unique_keys;
  // Storage backend for the new table, parsed from the SQL WITH (...) clause.
  // Defaults to shared_segment_memory when no WITH clause is present.
  storage_kind::type storage = storage_kind::shared_segment_memory{};
};

struct write_command {
  std::string table_name;
  std::string file_path;
  std::vector<std::string> column_names;
  std::vector<cudf::data_type> column_types;
};

/**
 * @brief One parsed relation tree together with its output column names.
 *
 * @c output_column_names holds the query's output-schema field names (the Substrait
 * RelRoot.names, i.e. SELECT aliases / column names). It is empty for write statements,
 * which produce no result columns, and for plans that carried no names.
 */
struct parsed_query {
  std::shared_ptr<gqe::logical::relation> relation;
  std::vector<std::string> output_column_names;
};

/**
 * @brief F27: a recursive CTE as gqe-cli sends it, an `ExtensionMultiRel` whose detail (type URL
 * `gqe_recursive_query`) is a `gqe.proto.RecursiveQueryExtension`.
 */
struct recursive_query_command {
  std::string name;          ///< The CTE's name (diagnostics only).
  bool is_distinct = false;  ///< UNION (true) or UNION ALL (false) between the terms.
  uint32_t id      = 0;      ///< The query's id; equal ids compute the same rows.
  substrait::Rel const* static_term    = nullptr;  ///< The static term (input 0).
  substrait::Rel const* recursive_term = nullptr;  ///< The recursive term (input 1).
};

/**
 * @brief F27: the table that the work table of a recursive query currently is.
 */
struct work_table_binding {
  std::string table_name;
  std::vector<std::string> column_names;
  std::vector<cudf::data_type> column_types;
};

/**
 * @brief CP5a: which Substrait relations of a recursive term read no work table.
 *
 * A relation is *invariant* if every work table it reads (a `gqe_work_table` `ExtensionLeafRel`)
 * belongs to a recursive query inside the relation, and everything in it is known to compute the
 * same rows in every evaluation. The analysis fails closed: every extension relation in it must be
 * a well-formed `gqe_recursive_query` or `gqe_work_table`; every relation kind one that the parser
 * reads, except `Fetch` (without a total order, two evaluations may keep other rows); every
 * function one of a fixed list of deterministic functions (@ref is_deterministic_function), and no
 * aggregate one that accumulates in floating point (@ref accumulates_in_floating_point); every
 * named table read a client table, not an internal one (`_gqe_*` statistics, `__gqe_*` temporary
 * tables, which change during a request); and no message holds an outer reference, an advanced
 * extension, an extension-table read, a sort's custom comparison function or a field that this
 * Substrait version does not define (an unknown field). Every field of every message is visited
 * (protobuf reflection), so a work table read in an expression subquery counts too. Within one
 * plan, equal bytes of an invariant relation compute equal rows in every iteration of every
 * recursive CTE of the request: the parse of a relation depends only on its bytes, the work-table
 * bindings (none are free), the recursive query handler (equal ids compute equal rows) and the
 * one-row handler (constant).
 *
 * A *hoist point* is an invariant relation that joins, aggregates, combines sets or computes a
 * nested recursive CTE; a read, filter or projection of one table is not worth a temporary table.
 * The Sort below a Fetch (and the projections and filters between them) is no hoist point, so that
 * the ORDER BY stays with its LIMIT; the Sort's input may be one. The parser hoists nothing in a
 * plan that reads an internal table anywhere (@ref reads_internal_table): such a read could see
 * the temporary tables of hoisted subplans.
 *
 * The analysis is memoized by the relation's address, so the plan must outlive it, or @ref clear
 * must be called before another plan is analyzed. Callers must pass relations of the plan itself,
 * never copies: a temporary's address could be reused by another relation (the parser parses
 * every input by reference).
 */
class recursive_invariance {
 public:
  /// The function names of the plan by anchor (`SimpleExtensionDeclaration`).
  using function_names = std::unordered_map<uint32_t, std::string>;

  /// What the analysis found in one relation.
  struct facts {
    std::set<uint32_t> free_work_tables;  ///< Ids of the work tables read and not bound inside.
    bool is_known = true;   ///< Everything in it is known to be deterministic (see the class).
    bool is_heavy = false;  ///< Holds a join, aggregate, set or nested recursive CTE.
  };

  /// The facts of `relation` under the plan's `functions`.
  facts const& analyze(substrait::Rel const& relation, function_names const& functions);

  /// Whether `relation` reads no free work table and is known (see the class).
  [[nodiscard]] bool is_invariant(substrait::Rel const& relation, function_names const& functions);

  /// Whether `relation` is invariant and heavy (see the class).
  [[nodiscard]] bool is_hoist_point(substrait::Rel const& relation,
                                    function_names const& functions);

  /// Forget every memoized relation.
  void clear() noexcept
  {
    _memo.clear();
    _pinned.clear();
  }

  /**
   * @brief Whether the base name of a Substrait function (before any `:`) is one that GQE parses
   * and that computes the same result for the same input rows in every evaluation.
   *
   * Not listed: every name GQE does not parse (such as `random`), and `any_value`, `row_number`
   * and `lag`, whose result may depend on the order in which the rows arrive.
   */
  [[nodiscard]] static bool is_deterministic_function(std::string_view name);

  /// Whether `name` is an internal table of GQE (`_gqe_*` or `__gqe_*`), whose rows change.
  [[nodiscard]] static bool is_internal_table(std::string_view name);

  /// Whether `message` or any message in it reads an internal table (@ref is_internal_table).
  [[nodiscard]] static bool reads_internal_table(google::protobuf::Message const& message);

  /**
   * @brief Whether `aggregate` accumulates in floating point, so that its result depends on the
   * order of its rows: STDDEV and VARIANCE, SUM and AVG with a declared floating-point result, or
   * an undeclared function. Argument types are not in the plan: the node manager checks the
   * parsed relation of a hoist point too (SUM or AVG of a FLOAT or DOUBLE value).
   */
  [[nodiscard]] static bool accumulates_in_floating_point(
    substrait::AggregateFunction const& aggregate, function_names const& functions);

  /// The deterministic serialization of `relation`: its key within one plan.
  [[nodiscard]] static std::string canonical_bytes(substrait::Rel const& relation);

  /// The FNV-1a 64-bit digest of `bytes` as 16 lowercase hex digits (evidence and logs).
  [[nodiscard]] static std::string digest(std::string_view bytes);

 private:
  void visit_fields(google::protobuf::Message const& message,
                    function_names const& functions,
                    facts& into);
  static void merge(facts& into, facts const& from);

  std::unordered_map<substrait::Rel const*, facts> _memo;
  /// Relations that are no hoist points: a Fetch's Sort and what lies between them. Recorded when
  /// the Fetch is analyzed, which the parser does before it parses the Fetch's input (top-down).
  std::unordered_set<substrait::Rel const*> _pinned;
};

class substrait_parser {
 public:
  /**
   * @brief F27: computes a recursive CTE and returns the relation that reads its rows.
   *
   * The parser has no engine; whoever executes the plan installs the handler (the node manager).
   */
  using recursive_query_handler =
    std::function<std::unique_ptr<gqe::logical::relation>(recursive_query_command const&)>;

  /**
   * @brief F27d: returns a relation of exactly one row and no meaningful column, computed by GQE
   * operators on the task managers (the node manager installs it). The parser builds the literal
   * rows of a Substrait `VirtualTable` over it.
   */
  using one_row_handler = std::function<std::unique_ptr<gqe::logical::relation>()>;

  /**
   * @brief CP5a: returns the relation that reads the rows of a hoist point of a recursive term
   * (see @ref recursive_invariance), given the relation and its canonical bytes. The node manager
   * installs it; it computes each distinct relation once per request.
   */
  using invariant_subplan_handler = std::function<std::unique_ptr<gqe::logical::relation>(
    substrait::Rel const&, std::string const&)>;

  /// F27d: the most rows of a `VirtualTable` that GQE plans; more are refused.
  static constexpr int max_virtual_table_rows = 64;

  /**
   * @brief Construct a new substrait parser.
   *
   * @param tables_catalog Catalog containing input table metadata.
   */
  substrait_parser(catalog* tables_catalog, gqe::optimization_parameters const* opt_params)
    : _catalog(tables_catalog), _optimization_parameters(opt_params)
  {
    assert(tables_catalog);
    assert(opt_params);
  }

  /**
   * @brief Parse substrait binary file into logical plan
   *
   * @param substrait_file Substrait binary file path
   * @return A `std::vector` of `parsed_query`, one per relation tree in the plan. Each pairs the
   * parsed relation tree with its output column names (Substrait RelRoot.names).
   */
  std::vector<parsed_query> from_file(std::string substrait_file);

  /**
   * @brief Parse a Substrait plan from a binary protobuf buffer.
   *
   * @param data Pointer to the serialized protobuf bytes.
   * @param size Number of bytes.
   * @return A `std::vector` of `parsed_query`, one per relation tree in the plan. Each pairs the
   * parsed relation tree with its output column names (Substrait RelRoot.names).
   */
  std::vector<parsed_query> from_binary(const void* data, std::size_t size);

  /**
   * @brief Parse a Substrait plan from protobuf JSON text.
   *
   * Field names may use either `lowerCamelCase` or `snake_case`. Unknown fields are rejected
   * rather than ignored, so a plan that relies on fields this Substrait version does not define
   * fails instead of being partially imported.
   *
   * @param json_text UTF-8 encoded JSON representation of a `substrait::Plan`.
   * @return A `std::vector` of `parsed_query`, one per relation tree in the plan. Each pairs the
   * parsed relation tree with its output column names (Substrait RelRoot.names).
   * @throw std::invalid_argument If `json_text` is not a valid JSON `substrait::Plan`. The
   * message contains the protobuf parser's error description.
   */
  std::vector<parsed_query> from_json(std::string_view json_text);

  /**
   * @brief Parse substrait Expression message into gqe::expression.
   *
   * This function calls appropriate `parse_[expression_type]()` by check which `rex_type` field
   * is set.
   *
   * @param expression Substrait expression
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed expression
   */
  std::unique_ptr<gqe::expression> parse_expression(
    substrait::Expression const& expression,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse substrait Relation message into gqe::logical::relation
   *
   * @param relation Substrait relation
   * @return The parsed relation
   */
  std::unique_ptr<gqe::logical::relation> parse_relation(substrait::Rel const& relation) const;

  /**
   * @brief F27: install the handler of recursive CTEs. Without one, a plan with a recursive CTE is
   * rejected.
   */
  void set_recursive_query_handler(recursive_query_handler handler)
  {
    _recursive_query_handler = std::move(handler);
  }

  /**
   * @brief F27: read the work table of the recursive query `id` from `binding` until
   * @ref unbind_work_table. A work table that is not bound is rejected.
   */
  void bind_work_table(uint32_t id, work_table_binding binding) const
  {
    _work_tables[id] = std::move(binding);
  }

  /**
   * @brief F27d: install the handler of literal rows (`VirtualTable` reads). Without one, a plan
   * with a `VirtualTable` is rejected.
   */
  void set_one_row_handler(one_row_handler handler) { _one_row_handler = std::move(handler); }

  /// @brief F27: end the binding of @ref bind_work_table.
  void unbind_work_table(uint32_t id) const { _work_tables.erase(id); }

  /**
   * @brief CP5a: install the handler of hoist points. Without one, nothing is hoisted.
   */
  void set_invariant_subplan_handler(invariant_subplan_handler handler)
  {
    _invariant_subplan_handler = std::move(handler);
  }

  /**
   * @brief CP5a: whether @ref parse_relation hands hoist points to the handler (off by default).
   * The node manager turns it on while it parses a recursive term, and off while it parses a
   * hoisted relation itself. Returns the previous value.
   */
  bool set_hoist_invariants(bool hoist) const noexcept
  {
    return std::exchange(_hoist_invariants, hoist);
  }

  /**
   * @brief Parse a Substrait DdlRel into a ddl_command.
   */
  ddl_command parse_ddl_command(substrait::DdlRel const& ddl) const;

  /**
   * @brief Parse a Substrait WriteRel into a write_command.
   */
  write_command parse_write_command(substrait::WriteRel const& write) const;

 private:
  /**
   * @brief Sets how the input column types of the expressions parsed in its lifetime are resolved
   * and restores the previous resolver (subqueries nest). Nothing is resolved until an expression
   * needs its type (only `nullif` does).
   */
  class expression_input_scope;

  /**
   * @brief Resolves the input column types that `expression`'s column references need: a vector
   * indexed by input column, valid at least at the referenced columns.
   *
   * @throw std::invalid_argument if a reference is outside the input.
   */
  using input_types_resolver =
    std::function<std::vector<cudf::data_type>(gqe::expression const& expression)>;

  /// The resolver of the relation whose expressions are being parsed, or `nullptr`.
  mutable input_types_resolver const* _expression_input_types = nullptr;

  /**
   * @brief `nullif(value, other)` as `CASE WHEN value = other THEN NULL ELSE value END`, the NULL
   * typed as `value` over the input types of the enclosing relation (`expression_input_scope`).
   *
   * @throw std::invalid_argument if the type of `value` is unknown or has no GQE NULL literal.
   */
  std::unique_ptr<gqe::expression> parse_nullif(std::unique_ptr<gqe::expression> value,
                                                std::unique_ptr<gqe::expression> other) const;

  /**
   * @brief Shared logic for processing a deserialized Substrait Plan.
   *
   * Registers function references and parses relation trees.
   * DDL relations are executed directly (table registered/unregistered in catalog).
   * Write relations produce a read->write logical plan.
   *
   * @param query_plan The deserialized Substrait plan.
   * @return A vector of parsed relation trees paired with their output column names (empty for
   * DDL-only plans).
   */
  std::vector<parsed_query> from_plan(substrait::Plan& query_plan);

  void add_function_reference(uint32_t reference, std::string function_name);

  std::string get_function_name(uint32_t reference) const;

  /**
   * @brief Parse Substrait Cast expression message into `gqe::cast_expression`
   *
   * @param cast_expression Substrait Cast expression
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed cast expression
   */
  std::unique_ptr<gqe::expression> parse_cast_expression(
    substrait::Expression_Cast const& cast_expression,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait IfThen expression message into `gqe::if_then_else_expression`
   *
   * @param if_then_expression Substrait IfThen expression
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed if-then-else expression
   */
  std::unique_ptr<expression> parse_if_then_expression(
    substrait::Expression_IfThen const& if_then_expression,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait SingularOrList expression message into gqe expression
   *
   * @param singular_or_list Substrait SingularOrList expression
   * @param subquery_relations reference to store subquery relations
   * @return The parsed expression consisting of `logical_or_expression`s and `equal_expression`s
   */
  std::unique_ptr<expression> parse_in_list_expression(
    substrait::Expression_SingularOrList const& singular_or_list,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait Literal expression message into `gqe::literal_expression`
   *
   * @param literal_expression Substrait literal expression
   * @return The parsed lireral expression
   */
  std::unique_ptr<expression> parse_literal_expression(
    substrait::Expression_Literal const& literal_expression) const;

  /**
   * @brief Parse binary or multi-arg ScalarFunction expression from the specified function name and
   * list of Substrait arguments
   *
   * @param function_name Name of function to parse
   * @param arg_expressions List of argument expressions
   * @param subquery_relations Vector reference to store subquery relations
   * @return std::unique_ptr<gqe::expression>
   */
  std::unique_ptr<gqe::expression> _parse_scalar_function_expression(
    std::string function_name,
    std::vector<substrait::Expression> const& arg_expressions,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait ScalarFunction expression message into `gqe::scalar_function_expression`
   *
   * @param selection_expression Substrait scalar function expression
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed ScalarFunction expression
   */
  std::unique_ptr<gqe::expression> parse_scalar_function_expression(
    substrait::Expression_ScalarFunction const& selection_expression,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait FieldReference expression message into
   * `gqe::column_reference_expression`
   *
   * @param selection_expression Substrait field reference expression
   * @return The parsed FieldReference (select) expression
   */
  std::unique_ptr<gqe::expression> parse_selection_expression(
    substrait::Expression_FieldReference const& selection_expression) const;

  /**
   * @brief Parse Substrait Subquery expression message into `gqe::subquery_expression`
   *
   * @param subquery_expression Substrait subquery expression
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed Subquery expression
   */
  std::unique_ptr<gqe::expression> parse_subquery_expression(
    substrait::Expression_Subquery const& subquery_expression,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait SortFields into `expressions`, `columns_orders` and `null_precedences`
   *
   * @param sorts List of Substrait SortFields
   * @param expressions Parsed sort expressions
   * @param column_orders Parsed sort directions for all sort fields
   * @param null_precedences Parsed null orders for all sort fields
   * @param subquery_relations Vector reference to store subquery relations
   */
  void parse_sorts(google::protobuf::RepeatedPtrField<substrait::SortField> const& sorts,
                   std::vector<std::unique_ptr<gqe::expression>>& expressions,
                   std::vector<cudf::order>& column_orders,
                   std::vector<cudf::null_order>& null_precedences,
                   std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait WindowFunction expression into gqe window function relation
   *
   * @param window_function_expression Substrait WindowFunction to parse
   * @param input_relation Input relation for the parsed window function relation
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed window function relation
   */
  std::unique_ptr<gqe::logical::relation> parse_window_function_expression(
    substrait::Expression::WindowFunction const& window_function_expression,
    std::unique_ptr<gqe::logical::relation> input_relation,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  // TODO: Add more expressions

  /**
   * @brief Parse Substrait AggregateFunction message
   *
   * This function turns the Substrait AggregateFunction into a pair of cudf
   * aggregation operator kind and the value expression to apply the function to
   *
   * @param aggregate_function Substrait aggregate function
   * @param subquery_relations Vector reference to store subquery relations
   * @return The parsed aggregate function
   */
  std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>> parse_aggregate_function(
    substrait::AggregateFunction const& aggregate_function,
    std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const;

  /**
   * @brief Parse Substrait Aggregate relation into gqe::logical::aggregate_relation
   *
   * @param aggregate_relation Substrait aggregate relation
   * @return The parsed aggregate relation
   */
  std::unique_ptr<gqe::logical::relation> parse_aggregate_relation(
    substrait::AggregateRel const& aggregate_relation) const;

  /**
   * @brief Parse Substrait Fetch Relation into gqe::logical::fetch_relation
   *
   * @param fetch_relation Substrait fetch relation
   * @return The parsed fetch relation
   */
  std::unique_ptr<gqe::logical::relation> parse_fetch_relation(
    substrait::FetchRel const& fetch_relation) const;

  /**
   * @brief Parse Substrait Sort Relation into gqe::logical::sort_relation
   *
   * @param sort_relation Substrait sort relation
   * @return The parsed sort relation
   */
  std::unique_ptr<gqe::logical::relation> parse_sort_relation(
    substrait::SortRel const& sort_relation) const;

  /**
   * @brief Parse Substrait Filter Relation into gqe::logical::filter_relation
   *
   * @param filter_relation Substrait filter relation
   * @return The parsed filter relation
   */
  std::unique_ptr<gqe::logical::relation> parse_filter_relation(
    substrait::FilterRel const& filter_relation) const;

  /**
   * @brief Parse Substrait Join Relation into gqe::logical::join_relation
   *
   * @param join_relation Substrait join relation
   * @return The parsed join relation
   */
  std::unique_ptr<gqe::logical::relation> parse_join_relation(
    substrait::JoinRel const& join_relation) const;

  /**
   * @brief Parse Substrait Project Relation into gqe::logical::project_relation
   *
   * @param project_relation Substrait project relation
   * @return The parsed project relation
   */
  std::unique_ptr<gqe::logical::relation> parse_project_relation(
    substrait::ProjectRel const& project_relation) const;

  /**
   * @brief Parse Substrait Read relation
   *        - ReadRel should not contain any input Rel.
   *        - The only currently used field is the `NamedStruct base_schema`
   *
   * @param read_relation Substrait relation of type ReadRel
   * @return The parsed read logical relation
   */
  std::unique_ptr<gqe::logical::relation> parse_read_relation(
    substrait::ReadRel const& read_relation) const;

  /**
   * @brief Parse Substrait Set relation into gqe::logical::set_relation
   *
   * @param set_relation  Substrait set relation
   * @return The parsed set relation
   */
  std::unique_ptr<gqe::logical::relation> parse_set_relation(
    substrait::SetRel const& set_relation) const;

  /// F27: parse a recursive CTE (`ExtensionMultiRel`) through the handler.
  std::unique_ptr<gqe::logical::relation> parse_extension_multi_relation(
    substrait::ExtensionMultiRel const& relation) const;

  /// F27: parse a work-table read (`ExtensionLeafRel`) as a read of its bound table.
  std::unique_ptr<gqe::logical::relation> parse_extension_leaf_relation(
    substrait::ExtensionLeafRel const& relation) const;

  /// F27d: the literal rows of a `VirtualTable` read, each a projection of the one-row relation.
  std::unique_ptr<gqe::logical::relation> parse_virtual_table(
    substrait::ReadRel const& read_relation) const;

  catalog* _catalog;
  gqe::optimization_parameters const* _optimization_parameters;
  recursive_query_handler _recursive_query_handler;
  one_row_handler _one_row_handler;
  invariant_subplan_handler _invariant_subplan_handler;
  mutable bool _hoist_invariants = false;
  /// CP5a: false for a plan that reads an internal table anywhere (see from_plan).
  bool _hoisting_allowed = true;
  mutable recursive_invariance _invariance;
  mutable std::unordered_map<uint32_t, work_table_binding> _work_tables;
  std::unordered_map<uint32_t, std::string> function_reference_to_name;
};
}  // namespace gqe
