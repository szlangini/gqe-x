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

#include <gqe/logical/from_substrait.hpp>

#include <gqe/catalog.hpp>
#include <gqe/executor/spatial_points.hpp>
#include <gqe/executor/spatial_temporal.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/is_null.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/expression/unary_op.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/fetch.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/logical/sort.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/logical/write.hpp>
#include <gqe/rpc/serialization/plan_message.hpp>
#include <gqe/types.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/logger.hpp>
#include <gqe/utility/serialization.hpp>

#include <cudf/fixed_point/conv.hpp>
#include <cudf/utilities/traits.hpp>

#include <ddl_extension.pb.h>
#include <google/protobuf/any.pb.h>
#include <google/protobuf/descriptor.h>
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/message.h>
#include <google/protobuf/util/json_util.h>
#include <recursive_extension.pb.h>
#include <substrait/algebra.pb.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

void gqe::substrait_parser::add_function_reference(uint32_t reference, std::string function_name)
{
  auto search = function_reference_to_name.find(reference);
  if (search != function_reference_to_name.end())
    throw std::runtime_error("Cannot add function reference: key already exists");

  function_reference_to_name[reference] = function_name;
}

std::string gqe::substrait_parser::get_function_name(uint32_t reference) const
{
  auto search = function_reference_to_name.find(reference);
  if (search == function_reference_to_name.end())
    throw std::runtime_error("Cannot get function name: key does not exist");

  return search->second;
}

std::vector<gqe::parsed_query> gqe::substrait_parser::from_plan(substrait::Plan& query_plan)
{
  // H2 item 1: each logical relation's types are derived once while this request's plan is parsed
  // (and printed for the trace line below). The store is dropped when this function returns. The
  // parser's callbacks, and the optimizer they run, empty and pause it
  // (`data_types_memo_suspension`), since optimizer rules rewrite relations in place.
  gqe::logical::data_types_memo_scope const data_types_memo(
    _optimization_parameters->memoize_plan_types);

  // Register functions
  for (auto& extension : query_plan.extensions()) {
    assert(extension.mapping_type_case() ==
           substrait::extensions::SimpleExtensionDeclaration::MappingTypeCase::kExtensionFunction);
    auto function_extension = extension.extension_function();

    add_function_reference(function_extension.function_anchor(), function_extension.name());
  }

  // Atomic counter for unique temporary table names
  static std::atomic<uint64_t> temp_table_counter{0};

  // CP5a: a request that reads a statistics or temporary table anywhere could observe the
  // temporary tables of hoisted subplans (their rows enter the statistics): it hoists nothing.
  _hoisting_allowed = !recursive_invariance::reads_internal_table(query_plan);

  // Parse relation trees, each paired with its output column names.
  std::vector<gqe::parsed_query> queries;

  for (auto relation : query_plan.relations()) {
    // CP5a: the invariance memo is keyed by relation addresses, which are only valid in this copy.
    _invariance.clear();
    // Get the top-level Rel
    substrait::Rel const* top_rel = nullptr;
    if (!relation.has_root()) {
      if (!relation.has_rel()) throw std::invalid_argument("Top level PlanRel has no root or rel");
      top_rel = &relation.rel();
    } else {
      top_rel = &relation.root().input();
    }

    if (top_rel->has_ddl()) {
      // Handle DDL: parse and execute directly
      auto cmd = parse_ddl_command(top_rel->ddl());
      switch (cmd.op) {
        case ddl_command::operation::create_or_replace_table:
        case ddl_command::operation::create_table: {
          if (cmd.op == ddl_command::operation::create_or_replace_table &&
              _catalog->has_table(cmd.table_name)) {
            _catalog->unregister_table(cmd.table_name);
          }
          std::vector<column_traits> columns;
          columns.reserve(cmd.column_names.size());
          for (std::size_t i = 0; i < cmd.column_names.size(); ++i) {
            columns.emplace_back(cmd.column_names[i], cmd.column_types[i]);
          }
          // Translate key index-lists → column-name lists
          std::vector<std::vector<std::string>> unique_keys;
          unique_keys.reserve(cmd.unique_keys.size());
          for (auto const& key_indices : cmd.unique_keys) {
            std::vector<std::string> key_names;
            key_names.reserve(key_indices.size());
            for (auto idx : key_indices) {
              key_names.push_back(cmd.column_names[idx]);
            }
            unique_keys.push_back(std::move(key_names));
          }
          // File-backed storage supports partitioning inference; in-memory storage doesn't.
          partitioning_schema_kind::type partitioning =
            storage_kind::is_file_backed(cmd.storage)
              ? partitioning_schema_kind::type{partitioning_schema_kind::automatic{}}
              : partitioning_schema_kind::type{partitioning_schema_kind::none{}};
          _catalog->register_table(cmd.table_name, columns, cmd.storage, partitioning, unique_keys);
          GQE_LOG_INFO("DDL: Created table '{}'", cmd.table_name);
          // Parameter-driven deserialize: reconstruct the freshly registered in-memory table from
          // its on-disk snapshot instead of waiting for a COPY to populate it.
          if (_optimization_parameters->deserialize_tables_from_disk) {
            // A file-backed table has no snapshot representation. Reject the
            // combination rather than silently skipping it.
            if (storage_kind::is_file_backed(cmd.storage)) {
              throw std::invalid_argument(std::format(
                "table \"{}\" is file-backed and has no snapshot to deserialize. Create it as an "
                "in-memory table, or disable the deserialize_tables_from_disk optimization "
                "parameter.",
                cmd.table_name));
            }
            _catalog->deserialize_table(
              cmd.table_name,
              utility::serialized_data_root(*_optimization_parameters, cmd.table_name));
            GQE_LOG_INFO("DDL: Deserialized table '{}' from snapshot", cmd.table_name);
          }
          break;
        }
        case ddl_command::operation::drop_table:
          _catalog->unregister_table(cmd.table_name);
          GQE_LOG_INFO("DDL: Dropped table '{}'", cmd.table_name);
          break;
        case ddl_command::operation::drop_table_if_exists:
          if (_catalog->has_table(cmd.table_name)) {
            _catalog->unregister_table(cmd.table_name);
            GQE_LOG_INFO("DDL: Dropped table '{}'", cmd.table_name);
          } else {
            GQE_LOG_INFO("DDL: Table '{}' does not exist, skipping DROP", cmd.table_name);
          }
          break;
      }
      // DDL produces no relation tree
    } else if (top_rel->has_write()) {
      // Handle Write: register temp parquet source, build read->write plan
      auto cmd = parse_write_command(top_rel->write());

      if (!_catalog->is_writeable(cmd.table_name)) {
        throw std::logic_error(std::format("table \"{}\" is not writeable", cmd.table_name));
      }

      // Register temporary parquet source table
      auto temp_name  = std::format("__pq_{}_{}", cmd.table_name, temp_table_counter.fetch_add(1));
      auto file_paths = gqe::utility::get_parquet_files(cmd.file_path);
      std::vector<column_traits> pq_columns;
      pq_columns.reserve(cmd.column_names.size());
      for (std::size_t i = 0; i < cmd.column_names.size(); ++i) {
        pq_columns.emplace_back(cmd.column_names[i], cmd.column_types[i]);
      }
      _catalog->register_table(temp_name,
                               pq_columns,
                               storage_kind::parquet_file{file_paths},
                               partitioning_schema_kind::automatic{});

      // Build read_relation from temporary parquet source
      auto read = std::make_unique<gqe::logical::read_relation>(
        std::vector<std::shared_ptr<gqe::logical::relation>>{},
        cmd.column_names,
        cmd.column_types,
        temp_name,
        nullptr);

      // Build write_relation to destination table
      auto write = std::make_unique<gqe::logical::write_relation>(
        std::move(read), cmd.column_names, cmd.column_types, cmd.table_name);

      // Write statements produce no result columns, so there are no output names.
      queries.push_back(parsed_query{std::move(write), {}});
      GQE_LOG_INFO("Write: COPY into '{}' from '{}'", cmd.table_name, cmd.file_path);
    } else {
      // Normal query relation. Capture the root relation's output column names
      // (Substrait RelRoot.names) so results can be labelled with the query's real
      // column names / aliases instead of generic placeholders.
      std::vector<std::string> output_names;
      if (relation.has_root()) {
        output_names.assign(relation.root().names().begin(), relation.root().names().end());
      }
      queries.push_back(parsed_query{parse_relation(*top_rel), std::move(output_names)});
    }
  }

  for (auto const& query : queries) {
    GQE_LOG_TRACE("Imported a query plan: \n {}", query.relation->to_string());
  }

  return queries;
}

std::vector<gqe::parsed_query> gqe::substrait_parser::from_file(std::string substrait_file)
{
  const std::string file_ext = ".bin";
  assert(mismatch(file_ext.rbegin(), file_ext.rend(), substrait_file.rbegin()).first ==
         file_ext.rend());
  if (!std::filesystem::exists(substrait_file))
    throw std::runtime_error(std::format("Substrait file {} does not exist", substrait_file));
  std::ifstream query_plan_stream(substrait_file, std::ios::binary);
  substrait::Plan query_plan;
  if (!gqe::rpc::parse_plan_message(query_plan, query_plan_stream)) {
    throw std::invalid_argument(std::format(
      "Failed to parse Substrait plan from file {} (malformed, or nested deeper than {} "
      "messages)",
      substrait_file,
      gqe::rpc::plan_message_recursion_limit));
  }

  return from_plan(query_plan);
}

std::vector<gqe::parsed_query> gqe::substrait_parser::from_binary(const void* data,
                                                                  std::size_t size)
{
  substrait::Plan query_plan;
  if (!gqe::rpc::parse_plan_message(query_plan, data, size)) {
    throw std::invalid_argument(
      std::format("Failed to parse Substrait plan from binary data (malformed, or nested deeper "
                  "than {} messages)",
                  gqe::rpc::plan_message_recursion_limit));
  }

  return from_plan(query_plan);
}

std::vector<gqe::parsed_query> gqe::substrait_parser::from_json(std::string_view json_text)
{
  substrait::Plan query_plan;
  google::protobuf::util::JsonParseOptions options;
  options.ignore_unknown_fields = false;
  auto const status = google::protobuf::util::JsonStringToMessage(json_text, &query_plan, options);
  if (!status.ok()) {
    throw std::invalid_argument(
      std::format("Failed to parse Substrait plan from JSON: {}", status.message()));
  }

  return from_plan(query_plan);
}

namespace {

/** @brief A NULL decimal literal of `type`, whose scale it keeps. */
template <typename DecimalT>
std::unique_ptr<gqe::expression> null_decimal(cudf::data_type type)
{
  using rep = typename DecimalT::rep;
  return std::make_unique<gqe::literal_expression<DecimalT>>(
    DecimalT{numeric::scaled_integer<rep>{rep{0}, numeric::scale_type{type.scale()}}}, true);
}

/**
 * @brief A NULL literal of `type`, or `nullptr` for a type without a GQE literal.
 *
 * Uses a switch instead of cudf::type_dispatcher because the dispatcher instantiates the functor
 * for all type_ids, and literal_expression<T>(T{}, true) doesn't compile for non-literal types
 * like string_view.
 */
std::unique_ptr<gqe::expression> typed_null_literal(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::INT8: return std::make_unique<gqe::literal_expression<int8_t>>(0, true);
    case cudf::type_id::INT32: return std::make_unique<gqe::literal_expression<int32_t>>(0, true);
    case cudf::type_id::INT64: return std::make_unique<gqe::literal_expression<int64_t>>(0, true);
    case cudf::type_id::FLOAT32: return std::make_unique<gqe::literal_expression<float>>(0, true);
    case cudf::type_id::FLOAT64: return std::make_unique<gqe::literal_expression<double>>(0, true);
    case cudf::type_id::STRING:
      return std::make_unique<gqe::literal_expression<std::string>>("", true);
    case cudf::type_id::TIMESTAMP_DAYS:
      return std::make_unique<gqe::literal_expression<cudf::timestamp_D>>(
        cudf::timestamp_D{cudf::duration_D{0}}, true);
    case cudf::type_id::DECIMAL32: return null_decimal<numeric::decimal32>(type);
    case cudf::type_id::DECIMAL64: return null_decimal<numeric::decimal64>(type);
    case cudf::type_id::DECIMAL128: return null_decimal<numeric::decimal128>(type);
    default: return nullptr;
  }
}

/**
 * @brief The type that the branches of one CASE take when GQE types them differently (b094, SNB
 * bi-13), or `std::nullopt` when they agree or no lossless common type exists.
 *
 * The producer (DataFusion) coerces a CASE's THEN and ELSE values to one type. GQE then widens
 * FLOAT32 arithmetic to FLOAT64 and integer arithmetic to INT64 (`arithmetic_output_type`), so a
 * branch with arithmetic may be wider than a literal or a column branch of the producer's type.
 * The common type widens within one family only, where every value converts exactly: all
 * floating-point branches to FLOAT64; all signed (or all unsigned) integer branches to the widest
 * of them. Any other disagreement (mixed families, decimals, strings) is left to the evaluator,
 * which refuses it as before.
 */
[[nodiscard]] std::optional<cudf::data_type> widened_branch_type(
  std::vector<cudf::data_type> const& types)
{
  if (types.empty() ||
      std::ranges::all_of(types, [&](cudf::data_type type) { return type == types.front(); })) {
    return std::nullopt;
  }
  if (std::ranges::all_of(types, [](cudf::data_type type) {
        return type.id() == cudf::type_id::FLOAT32 || type.id() == cudf::type_id::FLOAT64;
      })) {
    return cudf::data_type{cudf::type_id::FLOAT64};
  }
  auto const is_signed_integer = [](cudf::data_type type) {
    return cudf::is_integral_not_bool(type) && cudf::is_signed(type);
  };
  auto const is_unsigned_integer = [](cudf::data_type type) {
    return cudf::is_integral_not_bool(type) && !cudf::is_signed(type);
  };
  if (std::ranges::all_of(types, is_signed_integer) ||
      std::ranges::all_of(types, is_unsigned_integer)) {
    return *std::ranges::max_element(types, {}, [](cudf::data_type type) {
      return cudf::size_of(type);
    });
  }
  return std::nullopt;
}

/**
 * @brief The input columns that `expression` references, each an index into `num_columns` input
 * columns (so `data_type` over the input types is defined).
 *
 * @throw std::invalid_argument if a reference is outside the input.
 */
void referenced_columns(gqe::expression const& expression,
                        std::size_t num_columns,
                        std::vector<std::size_t>& columns)
{
  if (auto const* column = dynamic_cast<gqe::column_reference_expression const*>(&expression)) {
    if (column->column_idx() < 0 || static_cast<std::size_t>(column->column_idx()) >= num_columns) {
      throw std::invalid_argument("SubstraitParser: the type of " + expression.to_string() +
                                  " is unknown (a column outside the " +
                                  std::to_string(num_columns) + " input columns)");
    }
    columns.push_back(static_cast<std::size_t>(column->column_idx()));
    return;
  }
  for (auto const* child : expression.children()) {
    referenced_columns(*child, num_columns, columns);
  }
}

/// The types of `relations`' output columns, concatenated, computed at the first call.
std::function<std::vector<cudf::data_type>(gqe::expression const&)> resolve_relation_types(
  std::vector<gqe::logical::relation const*> relations)
{
  auto cache = std::make_shared<std::optional<std::vector<cudf::data_type>>>();
  return [relations = std::move(relations), cache](gqe::expression const& expression) {
    if (!cache->has_value()) {
      std::vector<cudf::data_type> types;
      for (auto const* relation : relations) {
        auto const relation_types = gqe::logical::data_types_of(*relation);
        types.insert(types.end(), relation_types.begin(), relation_types.end());
      }
      *cache = std::move(types);
    }
    std::vector<std::size_t> columns;
    referenced_columns(expression, (*cache)->size(), columns);
    return **cache;
  };
}

}  // namespace

class gqe::substrait_parser::expression_input_scope {
 public:
  expression_input_scope(substrait_parser const& parser, input_types_resolver resolver)
    : _parser(parser), _resolver(std::move(resolver)), _previous(parser._expression_input_types)
  {
    _parser._expression_input_types = &_resolver;
  }
  /// The output columns of `relations` (not owned; they outlive the scope), concatenated.
  expression_input_scope(substrait_parser const& parser,
                         std::vector<gqe::logical::relation const*> relations)
    : expression_input_scope(parser, resolve_relation_types(std::move(relations)))
  {
  }
  expression_input_scope(expression_input_scope const&)            = delete;
  expression_input_scope& operator=(expression_input_scope const&) = delete;
  ~expression_input_scope() { _parser._expression_input_types = _previous; }

 private:
  substrait_parser const& _parser;
  input_types_resolver _resolver;
  input_types_resolver const* _previous;
};

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_nullif(
  std::unique_ptr<gqe::expression> value, std::unique_ptr<gqe::expression> other) const
{
  // DuckDB 1.5.6 defines `nullif(a, b)` as the macro `CASE WHEN a = b THEN NULL ELSE a END`
  // (duckdb_functions()): a NULL comparison (either operand NULL) takes the ELSE branch, a.
  // `cudf::copy_if_else` treats a NULL condition as false, which is that branch. The comparison
  // and the ELSE branch hold copies of `a` (optimizer rules rewrite expression nodes in place, so
  // no node is shared); GQE expressions are deterministic, so both copies give the same values.
  // The THEN NULL has the type of `a` as the producer coerced it (DataFusion
  // casts both operands to their common type); gqe-cli's NullIf policy admits only operands whose
  // coerced and written types are the same in GQE and a result that is cast to DOUBLE at once.
  if (_expression_input_types == nullptr) {
    throw std::invalid_argument("SubstraitParser: the type of nullif is unknown (" +
                                value->to_string() + " outside a relation)");
  }
  auto const type = value->data_type((*_expression_input_types)(*value));
  auto null_value = typed_null_literal(type);
  if (null_value == nullptr) {
    throw std::invalid_argument("SubstraitParser: nullif of type " +
                                gqe::utility::data_type_to_string(type) +
                                " is not supported (no NULL literal of that type)");
  }
  auto else_value = value->clone();
  return std::make_unique<gqe::if_then_else_expression>(
    std::make_shared<gqe::equal_expression>(std::move(value), std::move(other)),
    std::move(null_value),
    std::move(else_value));
}

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_expression(
  substrait::Expression const& expression,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subqueries) const
{
  if (expression.has_selection())
    return parse_selection_expression(expression.selection());
  else if (expression.has_scalar_function())
    return parse_scalar_function_expression(expression.scalar_function(), subqueries);
  else if (expression.has_literal())
    return parse_literal_expression(expression.literal());
  else if (expression.has_subquery())
    return parse_subquery_expression(expression.subquery(), subqueries);
  else if (expression.has_if_then())
    return parse_if_then_expression(expression.if_then(), subqueries);
  else if (expression.has_singular_or_list())
    return parse_in_list_expression(expression.singular_or_list(), subqueries);
  else if (expression.has_cast())
    return parse_cast_expression(expression.cast(), subqueries);
  else
    throw std::invalid_argument("SubstraitParser cannot parse expression with type " +
                                std::to_string(expression.rex_type_case()));
}

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_if_then_expression(
  substrait::Expression_IfThen const& if_then_expression,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  auto const num_ifs = if_then_expression.ifs_size();

  if (num_ifs == 0) {
    throw std::invalid_argument("IfThen expression must have at least one if clause");
  }

  // Simple CASE (F10 B-19, ported in F43c for Prod-DS query_5): DataFusion's producer
  // (datafusion-substrait 52, logical_plan/producer/expr/if_then.rs) encodes `CASE x WHEN a THEN
  // ...` with the operand `x` as a first clause without THEN. Each WHEN value is compared with the
  // operand by SQL equality, so a NULL operand or WHEN value matches nothing (the ELSE applies).
  // The conditions share the operand node; GQE expressions have no side effects and are
  // deterministic, so evaluating `x` once per WHEN gives the values of evaluating it once.
  // DataFusion's type coercion is already applied to `x` and the WHEN values (explicit casts).
  int const first_when = if_then_expression.ifs(0).has_then() ? 0 : 1;
  if (first_when == 1 && num_ifs < 2) {
    throw std::invalid_argument("IfThen expression with an operand must have a WHEN clause");
  }
  for (int i = first_when; i < num_ifs; ++i) {
    if (!if_then_expression.ifs(i).has_then()) {
      throw std::invalid_argument("IfThen clause " + std::to_string(i) + " has no THEN value");
    }
  }

  // The ELSE expression (default value), then the clauses from the last to the first and the
  // operand (the order in which subquery relations are collected).
  std::unique_ptr<gqe::expression> else_expr;
  if (if_then_expression.has_else_()) {
    else_expr = parse_expression(if_then_expression.else_(), subquery_relations);
  }
  auto const num_whens = static_cast<std::size_t>(num_ifs - first_when);
  std::vector<std::unique_ptr<gqe::expression>> conditions(num_whens);
  std::vector<std::unique_ptr<gqe::expression>> values(num_whens);
  for (int i = num_ifs - 1; i >= first_when; --i) {
    auto const k  = static_cast<std::size_t>(i - first_when);
    conditions[k] = parse_expression(if_then_expression.ifs(i).if_(), subquery_relations);
    values[k]     = parse_expression(if_then_expression.ifs(i).then(), subquery_relations);
  }
  if (first_when == 1) {
    std::shared_ptr<gqe::expression> const operand =
      parse_expression(if_then_expression.ifs(0).if_(), subquery_relations);
    for (auto& condition : conditions) {
      condition = std::make_unique<gqe::equal_expression>(
        operand, std::shared_ptr<gqe::expression>(std::move(condition)));
    }
  }

  // b094 (SNB bi-13): the producer coerced the THEN and ELSE values to one type, but GQE widens
  // arithmetic (FLOAT32 to FLOAT64, integers to INT64), so the branches may differ in GQE. Cast
  // every branch to the lossless common type (`widened_branch_type`); the evaluator requires
  // equal branch types. build-094: also a branch that GQE already types as the common type is
  // cast, since its column may be narrower: cuDF's AST computes an operation of two equal operand
  // types in that type (a FLOAT32 quotient GQE types FLOAT64 is a FLOAT32 column), and
  // `copy_if_else` compares the columns; a cast always yields its type. A branch whose type cannot
  // be resolved here leaves the CASE as written.
  if (_expression_input_types != nullptr) {
    std::vector<cudf::data_type> types;
    bool resolved = true;
    auto const branch_type = [&](gqe::expression const& branch) {
      try {
        types.push_back(branch.data_type((*_expression_input_types)(branch)));
      } catch (std::exception const&) {
        resolved = false;
      }
    };
    for (auto const& value : values) {
      branch_type(*value);
    }
    if (else_expr != nullptr) { branch_type(*else_expr); }
    if (auto const common = resolved ? widened_branch_type(types) : std::nullopt) {
      auto const widen = [&](std::unique_ptr<gqe::expression>& branch) {
        GQE_LOG_DEBUG("SubstraitParser: CASE branch {} cast to {} (GQE's arithmetic widening)",
                      branch->to_string(),
                      gqe::utility::data_type_to_string(*common));
        branch = std::make_unique<gqe::cast_expression>(
          std::shared_ptr<gqe::expression>(std::move(branch)), *common);
      };
      for (auto& value : values) {
        widen(value);
      }
      if (else_expr != nullptr) { widen(else_expr); }
    }
  }

  // Without an ELSE, SQL's CASE yields NULL: a NULL literal of the CASE's type, which is the type
  // of its THEN values (the producer coerces them to one type; F28a, Codex F28a r1 A1).
  if (else_expr == nullptr) {
    if (_expression_input_types == nullptr) {
      throw std::invalid_argument("SubstraitParser: the type of a CASE without ELSE is unknown (" +
                                  values.front()->to_string() + " outside a relation)");
    }
    auto const type = values.front()->data_type((*_expression_input_types)(*values.front()));
    for (auto const& value : values) {
      if (value->data_type((*_expression_input_types)(*value)) != type) {
        throw std::invalid_argument(
          "SubstraitParser: a CASE without ELSE whose THEN values differ in type (" +
          values.front()->to_string() + ", " + value->to_string() + ")");
      }
    }
    else_expr = typed_null_literal(type);
    if (else_expr == nullptr) {
      throw std::invalid_argument("SubstraitParser: a CASE without ELSE of type " +
                                  gqe::utility::data_type_to_string(type) +
                                  " is not supported (no NULL literal of that type)");
    }
  }

  // Build nested if_then_else expressions from right to left (innermost to outermost)
  // For CASE WHEN c1 THEN v1 WHEN c2 THEN v2 WHEN c3 THEN v3 ELSE default:
  // Build: IF c1 THEN v1 ELSE (IF c2 THEN v2 ELSE (IF c3 THEN v3 ELSE default))
  std::unique_ptr<gqe::expression> current_else = std::move(else_expr);
  for (auto k = num_whens; k-- > 0;) {
    current_else = std::make_unique<gqe::if_then_else_expression>(
      std::move(conditions[k]), std::move(values[k]), std::move(current_else));
  }

  return current_else;
}

namespace {
// Helper function for constructing an expression tree that OR() together EQUAL(value_expr,
// options[i]) expressions
std::unique_ptr<gqe::expression> construct_or_eq_list_expression(
  std::unique_ptr<gqe::expression> value_expr,
  std::vector<std::unique_ptr<gqe::expression>>& options)
{
  auto equal_expr =
    std::make_unique<gqe::equal_expression>(value_expr->clone(), std::move(options.back()));
  options.pop_back();
  // No more element to compare
  if (options.size() == 0) { return equal_expr; }
  // More element(s) to construct comparison(s) against
  return std::make_unique<gqe::logical_or_expression>(
    std::move(equal_expr), construct_or_eq_list_expression(std::move(value_expr), options));
}

// Helper function for translating Substrait decimal to C++ decimal
// Substrait encodes decimal value as 16-byte little-endian array
// source: https://substrait.io/types/type_classes/#compound-types
numeric::decimal128 from_substrait_decimal(substrait::Expression_Literal_Decimal decimal_expr)
{
  auto v_str = decimal_expr.value();
  assert(v_str.length() == 16);
  // Note: This implementation only works on little-endian machines. The bytes need to be reversed
  // on big-endian machines.
  auto const decimal_value = *reinterpret_cast<numeric::decimal128::rep const*>(v_str.c_str());
  auto const decimal_scale = static_cast<numeric::scale_type>(-decimal_expr.scale());
  numeric::scaled_integer<numeric::decimal128::rep> scaled_integer_value(decimal_value,
                                                                         decimal_scale);
  numeric::decimal128 fixed_point_value(scaled_integer_value);
  return fixed_point_value;
}

// Construct a decimal literal expression. Always produces DECIMAL64 when the literal value
// fits, falling back to DECIMAL128 only on int64 overflow.
std::unique_ptr<gqe::expression> make_decimal_literal(
  substrait::Expression_Literal_Decimal const& decimal_expr)
{
  auto const dec128 = from_substrait_decimal(decimal_expr);
  auto const scale  = static_cast<numeric::scale_type>(-decimal_expr.scale());
  auto const value  = dec128.value();

  if (value >= std::numeric_limits<int64_t>::min() &&
      value <= std::numeric_limits<int64_t>::max()) {
    auto const rep = static_cast<numeric::decimal64::rep>(value);
    return std::make_unique<gqe::literal_expression<numeric::decimal64>>(
      numeric::decimal64(numeric::scaled_integer<numeric::decimal64::rep>(rep, scale)));
  }
  return std::make_unique<gqe::literal_expression<numeric::decimal128>>(dec128);
}

cudf::data_type substrait_to_cudf_type(substrait::Type const& substrait_type,
                                       gqe::optimization_parameters const& opt_params);

cudf::data_type substrait_to_cudf_type_for_expression(
  substrait::Type const& substrait_type, gqe::optimization_parameters const& opt_params)
{
  if (substrait_type.kind_case() == substrait::Type::kDecimal &&
      opt_params.decimal_type == gqe::decimal_type::decimal) {
    auto const scale = substrait_type.decimal().scale();
    return cudf::data_type(cudf::type_id::DECIMAL64, -scale);
  }
  return substrait_to_cudf_type(substrait_type, opt_params);
}

// Helper function for translating Substrait data type to cudf data type
cudf::data_type substrait_to_cudf_type(substrait::Type const& substrait_type,
                                       gqe::optimization_parameters const& opt_params)
{
  switch (substrait_type.kind_case()) {
    case substrait::Type::kBool: return cudf::data_type(cudf::type_id::BOOL8);
    case substrait::Type::kI8: return cudf::data_type(cudf::type_id::INT8);
    case substrait::Type::kI16: return cudf::data_type(cudf::type_id::INT16);
    case substrait::Type::kI32: return cudf::data_type(cudf::type_id::INT32);
    case substrait::Type::kI64: return cudf::data_type(cudf::type_id::INT64);
    case substrait::Type::kFp32: return cudf::data_type(cudf::type_id::FLOAT32);
    case substrait::Type::kFp64: return cudf::data_type(cudf::type_id::FLOAT64);
    case substrait::Type::kString:
    case substrait::Type::kVarchar: return cudf::data_type(cudf::type_id::STRING);
    case substrait::Type::kDate: return cudf::data_type(cudf::type_id::TIMESTAMP_DAYS);
    case substrait::Type::kPrecisionTimestamp: {
      // A timestamp without time zone, counted in 10^-precision seconds since the UNIX epoch.
      // cuDF has exactly the precisions 0, 3, 6 and 9 (seconds to nanoseconds). Another
      // precision has no exact cuDF type and is rejected.
      switch (substrait_type.precision_timestamp().precision()) {
        case 0: return cudf::data_type(cudf::type_id::TIMESTAMP_SECONDS);
        case 3: return cudf::data_type(cudf::type_id::TIMESTAMP_MILLISECONDS);
        case 6: return cudf::data_type(cudf::type_id::TIMESTAMP_MICROSECONDS);
        case 9: return cudf::data_type(cudf::type_id::TIMESTAMP_NANOSECONDS);
        default:
          throw std::invalid_argument(
            "SubstraitParser cannot convert precision_timestamp with precision " +
            std::to_string(substrait_type.precision_timestamp().precision()) + " to cuDF type");
      }
    }
    case substrait::Type::kDecimal: {
      if (opt_params.decimal_type == gqe::decimal_type::decimal) {
        auto const precision = substrait_type.decimal().precision();
        auto const scale     = substrait_type.decimal().scale();

        constexpr decltype(precision) decimal32_precision_threshold  = 9;
        constexpr decltype(precision) decimal64_precision_threshold  = 18;
        constexpr decltype(precision) decimal128_precision_threshold = 38;

        if (precision < 1 || precision > decimal128_precision_threshold) {
          throw std::logic_error("Invalid decimal precision in the substrait plan");
        }

        // In cuDF, scale has opposite sign to Substrait.
        if (precision <= decimal32_precision_threshold) {
          return cudf::data_type(cudf::type_id::DECIMAL32, -scale);
        } else if (precision <= decimal64_precision_threshold) {
          return cudf::data_type(cudf::type_id::DECIMAL64, -scale);
        } else {
          return cudf::data_type(cudf::type_id::DECIMAL128, -scale);
        }
      } else {
        GQE_LOG_WARN("Use FLOAT64 to represent decimal type");
        return cudf::data_type(cudf::type_id::FLOAT64);
      }
    }
    default:
      throw std::invalid_argument("SubstraitParser cannot convert substrait type " +
                                  std::to_string(substrait_type.kind_case()) + " to cuDF type");
  }
}

}  // namespace

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_in_list_expression(
  substrait::Expression_SingularOrList const& singular_or_list,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  auto value = parse_expression(singular_or_list.value(), subquery_relations);
  std::vector<std::unique_ptr<expression>> options;
  options.reserve(singular_or_list.options_size());
  std::transform(singular_or_list.options().begin(),
                 singular_or_list.options().end(),
                 std::back_inserter(options),
                 [this, &subquery_relations](substrait::Expression option) {
                   return parse_expression(option, subquery_relations);
                 });
  // Make OR(value = options[0], value = options[1], ..., value = options[n-1])
  return construct_or_eq_list_expression(std::move(value), options);
}

namespace {

/**
 * @brief An unsigned integer literal (DataFusion's type variation 1) as the narrowest wider signed
 * literal: UINT8 and UINT16 as INT32, UINT32 and UINT64 as INT64.
 *
 * @throws std::invalid_argument For a UINT64 beyond INT64.
 */
std::unique_ptr<gqe::expression> parse_unsigned_literal(
  substrait::Expression_Literal const& literal)
{
  switch (literal.literal_type_case()) {
    case substrait::Expression_Literal::LiteralTypeCase::kI8:
      return std::make_unique<gqe::literal_expression<int32_t>>(static_cast<uint8_t>(literal.i8()));
    case substrait::Expression_Literal::LiteralTypeCase::kI16:
      return std::make_unique<gqe::literal_expression<int32_t>>(
        static_cast<uint16_t>(literal.i16()));
    case substrait::Expression_Literal::LiteralTypeCase::kI32:
      return std::make_unique<gqe::literal_expression<int64_t>>(
        static_cast<uint32_t>(literal.i32()));
    case substrait::Expression_Literal::LiteralTypeCase::kI64: {
      auto const value = static_cast<uint64_t>(literal.i64());
      if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::invalid_argument("SubstraitParser cannot represent the UINT64 literal " +
                                    std::to_string(value));
      }
      return std::make_unique<gqe::literal_expression<int64_t>>(static_cast<int64_t>(value));
    }
    default: throw std::logic_error("parse_unsigned_literal expects an integer literal");
  }
}

/**
 * @brief The type variation of an integer Substrait type, or 0 for other types.
 */
std::uint32_t integer_type_variation(substrait::Type const& type)
{
  switch (type.kind_case()) {
    case substrait::Type::kI8: return type.i8().type_variation_reference();
    case substrait::Type::kI16: return type.i16().type_variation_reference();
    case substrait::Type::kI32: return type.i32().type_variation_reference();
    case substrait::Type::kI64: return type.i64().type_variation_reference();
    default: return 0;
  }
}

}  // namespace

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_literal_expression(
  substrait::Expression_Literal const& literal_expression) const
{
  // TODO:
  // - Add unit test for all cases. For now, only i32, decimal, and NULL has been validated with
  // real plan
  // DataFusion marks unsigned integers with this type variation, with the unsigned value's bits
  // in the signed payload of the same width.
  constexpr std::uint32_t unsigned_integer_variation = 1;
  auto const variation = literal_expression.type_variation_reference();
  switch (literal_expression.literal_type_case()) {
    case substrait::Expression_Literal::LiteralTypeCase::kI8:
    case substrait::Expression_Literal::LiteralTypeCase::kI16:
    case substrait::Expression_Literal::LiteralTypeCase::kI32:
    case substrait::Expression_Literal::LiteralTypeCase::kI64:
      if (variation == unsigned_integer_variation) {
        return parse_unsigned_literal(literal_expression);
      }
      if (variation != 0) {
        throw std::invalid_argument(
          "SubstraitParser cannot parse an integer literal with type variation " +
          std::to_string(variation));
      }
      break;
    default: break;
  }
  switch (literal_expression.literal_type_case()) {
    case substrait::Expression_Literal::LiteralTypeCase::kBoolean:
      return std::make_unique<gqe::literal_expression<bool>>(literal_expression.boolean());
    case substrait::Expression_Literal::LiteralTypeCase::kI8:
      // INT8 like an i8 column and an i8 NULL, so that `CASE` branches have one type.
      return std::make_unique<gqe::literal_expression<int8_t>>(
        static_cast<int8_t>(literal_expression.i8()));
    case substrait::Expression_Literal::LiteralTypeCase::kI16:
      return std::make_unique<gqe::literal_expression<int32_t>>(literal_expression.i16());
    case substrait::Expression_Literal::LiteralTypeCase::kI32:
      return std::make_unique<gqe::literal_expression<int32_t>>(literal_expression.i32());
    case substrait::Expression_Literal::LiteralTypeCase::kI64:
      return std::make_unique<gqe::literal_expression<int64_t>>(literal_expression.i64());
    case substrait::Expression_Literal::LiteralTypeCase::kFp32:
      return std::make_unique<gqe::literal_expression<float>>(literal_expression.fp32());
    case substrait::Expression_Literal::LiteralTypeCase::kFp64:
      return std::make_unique<gqe::literal_expression<double>>(literal_expression.fp64());
    case substrait::Expression_Literal::LiteralTypeCase::kString:
      return std::make_unique<gqe::literal_expression<std::string>>(literal_expression.string());
    case substrait::Expression_Literal::LiteralTypeCase::kFixedChar:
      return std::make_unique<gqe::literal_expression<std::string>>(
        literal_expression.fixed_char());
    case substrait::Expression_Literal::LiteralTypeCase::kDate: {
      cudf::duration_D duration(literal_expression.date());
      cudf::timestamp_D date(duration);
      return std::make_unique<gqe::literal_expression<cudf::timestamp_D>>(date);
    }
    case substrait::Expression_Literal::LiteralTypeCase::kDecimal: {
      if (_optimization_parameters->decimal_type == gqe::decimal_type::decimal) {
        // Route through `make_decimal_literal` so the literal's cuDF type (DECIMAL32/64/128)
        // matches the column-side width picked by `substrait_to_cudf_type` for the same
        // Substrait precision.
        return make_decimal_literal(literal_expression.decimal());
      } else {
        GQE_LOG_WARN("Use FLOAT64 to represent a decimal literal");
        auto fixed_point_value = from_substrait_decimal(literal_expression.decimal());
        return std::make_unique<gqe::literal_expression<double>>(
          cudf::convert_fixed_to_floating<double>(fixed_point_value));
      }
    }
    case substrait::Expression_Literal::LiteralTypeCase::kNull: {
      // A typed NULL has the cuDF type of a column of its Substrait type, so that `CASE ... THEN
      // NULL ELSE <column>` gives both branches the same type. A type without a GQE literal is
      // rejected.
      auto const& null_type = literal_expression.null();
      auto const fail       = [&]() -> std::unique_ptr<gqe::expression> {
        throw std::invalid_argument(
          "SubstraitParser cannot parse null literal expression with type " +
          std::to_string(null_type.kind_case()));
      };
      cudf::data_type type{cudf::type_id::EMPTY};
      auto const null_variation = integer_type_variation(null_type);
      if (null_variation == unsigned_integer_variation) {
        // The widths of the unsigned literals of `parse_unsigned_literal`.
        if (null_type.has_i8() || null_type.has_i16()) {
          return std::make_unique<gqe::literal_expression<int32_t>>(0, true);
        }
        return std::make_unique<gqe::literal_expression<int64_t>>(0, true);
      }
      if (null_variation != 0) { return fail(); }
      try {
        type = null_type.has_fixed_char()
                 ? cudf::data_type{cudf::type_id::STRING}
                 : substrait_to_cudf_type_for_expression(null_type, *_optimization_parameters);
      } catch (std::invalid_argument const&) {
        return fail();
      }
      auto null_literal = typed_null_literal(type);
      if (null_literal == nullptr) { return fail(); }
      return null_literal;
    }
    default:
      throw std::invalid_argument("SubstraitParser cannot parse literal expression with type " +
                                  std::to_string(literal_expression.literal_type_case()));
  }
}

namespace {
/**
 * @brief The datepart expression of `input` for the datetime component string `s`, with DuckDB
 * 1.5.6's numbering.
 *
 * F43d: WEEK is the ISO 8601 week (DuckDB's WEEK), counted from the days of a DATE.
 *
 * F38b: cuDF's WEEKDAY is ISODOW (Monday = 1 to Sunday = 7); DuckDB's DOW and its alias WEEKDAY
 * number from Sunday = 0 to Saturday = 6. DuckDB's MILLISECOND counts the seconds in (12.345 s is
 * 12345), cuDF's only the fraction, and DuckDB has no NANOSECOND part: both are refused.
 */
std::unique_ptr<gqe::datepart_expression> datepart_from_str(std::shared_ptr<gqe::expression> input,
                                                            std::string s)
{
  using component = cudf::datetime::datetime_component;
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  auto const part = [&](component c, bool sunday_zero = false) {
    return std::make_unique<gqe::datepart_expression>(std::move(input), c, sunday_zero);
  };
  if (s == "year") return part(component::YEAR);
  if (s == "month") return part(component::MONTH);
  if (s == "day") return part(component::DAY);
  if (s == "dow" || s == "weekday") return part(component::WEEKDAY, true);
  if (s == "isodow") return part(component::WEEKDAY);
  // F43d (MLFE uc03): DuckDB's WEEK, the ISO 8601 week; the evaluation takes a DATE only.
  if (s == "week") {
    return std::make_unique<gqe::datepart_expression>(
      std::move(input), component::DAY, false, true);
  }
  if (s == "hour") return part(component::HOUR);
  if (s == "minute") return part(component::MINUTE);
  if (s == "second") return part(component::SECOND);
  if (s == "millisecond" || s == "nanosecond") {
    throw std::invalid_argument("GQE does not extract " + s +
                                ": DuckDB's MILLISECOND counts the seconds in (12.345 s is 12345), "
                                "cuDF's only the fraction, and DuckDB has no NANOSECOND");
  }
  throw std::invalid_argument("Unsupported datetime component string: " + s);
}

/**
 * @brief The value of a literal of the C++ type `U` as `T`, or nullopt if `expr` is not one.
 */
template <typename T, typename U>
std::optional<T> literal_value_as(gqe::expression const* expr)
{
  auto const* lit = dynamic_cast<gqe::literal_expression<U> const*>(expr);
  if (lit == nullptr) { return std::nullopt; }
  if (lit->is_null()) {
    // SQL functions return NULL for a NULL parameter, which a parameter baked into the expression
    // cannot express.
    throw std::invalid_argument(
      "SubstraitParser does not support a NULL literal as a scalar function parameter");
  }
  return static_cast<T>(lit->value());
}

/**
 * @brief The value of the non-NULL integral or string literal `expr`.
 *
 * @throws std::invalid_argument If `expr` is not a literal of a type convertible to `T`, or is
 * NULL.
 */
template <typename T>
T try_get_literal_value(std::shared_ptr<gqe::expression> expr)
{
  auto expr_type = expr->type();
  if (expr_type != gqe::expression::expression_type::literal) {
    throw std::invalid_argument(
      "try_get_literal_value() expects literal expression, but got expression type " +
      std::to_string(static_cast<int32_t>(expr_type)));
  }
  auto const data_type = expr->data_type({});
  std::optional<T> value;
  if constexpr (std::is_integral_v<T>) {
    // Integer literals of every width GQE parses, converted to `T` without loss.
    switch (data_type.id()) {
      case cudf::type_id::INT8: value = literal_value_as<T, int8_t>(expr.get()); break;
      case cudf::type_id::INT32: value = literal_value_as<T, int32_t>(expr.get()); break;
      case cudf::type_id::INT64: value = literal_value_as<T, int64_t>(expr.get()); break;
      default: break;
    }
  } else if constexpr (std::is_convertible_v<T, std::string>) {
    if (data_type.id() == cudf::type_id::STRING) {
      value = literal_value_as<T, std::string>(expr.get());
    }
  }
  if (!value.has_value()) {
    throw std::invalid_argument("The literal type " + cudf::type_to_name(data_type) +
                                " is not supported by try_get_literal_value() for this parameter");
  }
  return *value;
}

// Helper function to maintain the mapping between function names in Substrait (DataFusion) and
// GQE scalar function kinds
std::unordered_map<std::string, gqe::scalar_function_expression::function_kind>&
name_to_fkind_map() noexcept
{
  static std::unordered_map<std::string, gqe::scalar_function_expression::function_kind> map = {
    {"date_part", gqe::scalar_function_expression::function_kind::datepart},
    {"ilike", gqe::scalar_function_expression::function_kind::like},
    {"like", gqe::scalar_function_expression::function_kind::like},
    {"round", gqe::scalar_function_expression::function_kind::round},
    {"substring", gqe::scalar_function_expression::function_kind::substr},
    // SQL `||` over strings. DataFusion's `concat()` (NULL arguments skipped) is `concat` and stays
    // unsupported.
    {"str_concat", gqe::scalar_function_expression::function_kind::str_concat},
    // Bytes: `octet_length`, and DuckDB's `strlen` through the gqe-cli alias.
    {"octet_length", gqe::scalar_function_expression::function_kind::octet_length},
    // UTF-8 characters (code points): `character_length`, `char_length` and `length`.
    {"character_length", gqe::scalar_function_expression::function_kind::character_length},
    // F43d (MLFE uc03): lower of ASCII text (the evaluation fails on any other byte).
    {"lower", gqe::scalar_function_expression::function_kind::lower},
    // F16: exact DECIMAL keys as scaled integers (gqe-cli `decimal.rs`).
    {"gqe_decimal_scale", gqe::scalar_function_expression::function_kind::decimal_scale},
    {"gqe_decimal_unscale", gqe::scalar_function_expression::function_kind::decimal_unscale},
    {"gqe_decimal_checked_sum",
     gqe::scalar_function_expression::function_kind::decimal_checked_sum},
    // F21a: regexp_replace of the closed grammar (gqe-cli `regexp.rs`). DuckDB's own
    // `regexp_replace` stays unsupported.
    {"gqe_regexp_replace", gqe::scalar_function_expression::function_kind::regexp_replace},
    // F22a: exact DOUBLE ranking keys (gqe-cli `rank.rs`).
    {"gqe_decimal_avg", gqe::scalar_function_expression::function_kind::decimal_avg},
    {"gqe_decimal_range", gqe::scalar_function_expression::function_kind::decimal_range},
    // F33: DuckDB's DATE + INTEGER (gqe-cli `date_days.rs`; Prod-DS query_87).
    {"gqe_date_add_days", gqe::scalar_function_expression::function_kind::date_add_days},
    // Spatial S0/S1: DuckDB spatial's point functions over rule-L3 strings (gqe-cli
    // `spatial.rs`). The written ST_* names stay unsupported.
    {"gqe_st_geomfromwkb", gqe::scalar_function_expression::function_kind::st_geomfromwkb},
    {"gqe_st_x", gqe::scalar_function_expression::function_kind::st_x},
    {"gqe_st_y", gqe::scalar_function_expression::function_kind::st_y},
    {"gqe_st_distance", gqe::scalar_function_expression::function_kind::st_distance},
    {"gqe_st_dwithin", gqe::scalar_function_expression::function_kind::st_dwithin},
    // Spatial S2: ST_Within and ST_Intersects of a point and a polygonal geometry.
    {"gqe_st_within", gqe::scalar_function_expression::function_kind::st_within},
    {"gqe_st_intersects", gqe::scalar_function_expression::function_kind::st_intersects},
    // Spatial T: TIMESTAMP - TIMESTAMP and its AVG (gqe-cli `intervals.rs`).
    {"gqe_ts_diff", gqe::scalar_function_expression::function_kind::ts_diff},
    // F43e (gqe-cli `date_diff.rs`): DuckDB's DATE - DATE in days (BIGINT).
    {"gqe_date_diff_days", gqe::scalar_function_expression::function_kind::date_diff_days},
    {"gqe_interval_avg", gqe::scalar_function_expression::function_kind::interval_avg},
    {"gqe_interval_micros", gqe::scalar_function_expression::function_kind::interval_micros},
    // F43c: the run-time checks of a STDDEV-derived value (gqe-cli `stddev_checks.rs`).
    {"gqe_margin_check", gqe::scalar_function_expression::function_kind::margin_check},
    {"gqe_tie_check", gqe::scalar_function_expression::function_kind::tie_check}};
  return map;
}

/**
 * @brief Spatial S0/S1 (gqe-cli `spatial.rs`): `gqe_st_geomfromwkb(g)`, `gqe_st_x(g)`,
 * `gqe_st_y(g)`, `gqe_st_distance(g, c)` or `gqe_st_distance(c, g)` and `gqe_st_dwithin(g, c, r)`
 * or `gqe_st_dwithin(c, g, r)`, where `c` is the STRING literal of a constant point (the rule-L3
 * text of its WKB, decoded here on the host) and `r` a non-NULL DOUBLE literal. A geometry
 * argument `gqe_st_geomfromwkb(x)` is evaluated as `x`: every consumer checks each value itself.
 */
std::unique_ptr<gqe::expression> parse_spatial_point_function(
  std::string const& function_name,
  gqe::scalar_function_expression::function_kind fn_kind,
  std::vector<std::shared_ptr<gqe::expression>> const& arguments)
{
  using kind       = gqe::scalar_function_expression::function_kind;
  auto const nargs = arguments.size();
  std::size_t const expected =
    fn_kind == kind::st_distance ? 2 : (fn_kind == kind::st_dwithin ? 3 : 1);
  GQE_EXPECTS(nargs == expected,
              function_name + "() expects " + std::to_string(expected) + " arguments. Got " +
                std::to_string(nargs) + " arguments",
              std::invalid_argument);
  auto const geometry_of = [](std::shared_ptr<gqe::expression> const& argument) {
    auto const* wrapped = dynamic_cast<gqe::spatial_point_expression const*>(argument.get());
    if (wrapped != nullptr && wrapped->fn_kind() == kind::st_geomfromwkb) {
      return std::shared_ptr<gqe::expression>(wrapped->children()[0]->clone());
    }
    return argument;
  };
  if (fn_kind == kind::st_geomfromwkb) {
    return std::make_unique<gqe::spatial_point_expression>(fn_kind, arguments[0]);
  }
  if (fn_kind == kind::st_x || fn_kind == kind::st_y) {
    return std::make_unique<gqe::spatial_point_expression>(fn_kind, geometry_of(arguments[0]));
  }
  auto const is_text_literal = [](std::shared_ptr<gqe::expression> const& argument) {
    return dynamic_cast<gqe::literal_expression<std::string> const*>(argument.get()) != nullptr;
  };
  bool const first  = is_text_literal(arguments[0]);
  bool const second = is_text_literal(arguments[1]);
  GQE_EXPECTS(first != second,
              function_name + "() supports only a geometry and a constant POINT",
              std::invalid_argument);
  auto const text = try_get_literal_value<std::string>(arguments[first ? 0 : 1]);
  gqe::spatial::point constant{};
  if (fn_kind == kind::st_dwithin &&
      gqe::spatial::decode_l3_point(text.data(), static_cast<std::int64_t>(text.size()), constant) !=
        gqe::spatial::decoded) {
    // Spatial S2b: a constant POLYGON (gqe-cli folds `ST_GeomFromText('POLYGON ...')`).
    auto polygon =
      gqe::spatial::decode_l3_polygon(text.data(), static_cast<std::int64_t>(text.size()));
    GQE_EXPECTS(polygon.has_value(),
                function_name +
                  "() supports only the rule-L3 text of a 2D POINT or of a POLYGON (1 to 16 closed "
                  "rings, at most 64 vertices) as its constant",
                std::invalid_argument);
    auto const* distance = dynamic_cast<gqe::literal_expression<double> const*>(arguments[2].get());
    GQE_EXPECTS(distance != nullptr && !distance->is_null(),
                function_name + "() supports only a non-NULL DOUBLE literal distance",
                std::invalid_argument);
    return std::make_unique<gqe::spatial_polygon_dwithin_expression>(
      geometry_of(arguments[first ? 1 : 0]),
      std::move(polygon->ring_ends),
      std::move(polygon->x),
      std::move(polygon->y),
      distance->value());
  }
  GQE_EXPECTS(gqe::spatial::decode_l3_point(
                text.data(), static_cast<std::int64_t>(text.size()), constant) ==
                gqe::spatial::decoded,
              function_name + "() supports only the rule-L3 text of a 2D POINT as its constant",
              std::invalid_argument);
  double limit = 0.0;
  if (fn_kind == kind::st_dwithin) {
    auto const* distance = dynamic_cast<gqe::literal_expression<double> const*>(arguments[2].get());
    GQE_EXPECTS(distance != nullptr && !distance->is_null(),
                function_name + "() supports only a non-NULL DOUBLE literal distance",
                std::invalid_argument);
    limit = distance->value();
  }
  return std::make_unique<gqe::spatial_point_expression>(
    fn_kind, geometry_of(arguments[first ? 1 : 0]), constant.x, constant.y, limit);
}

// Return whether `function_name` has a corresponding `function_kind` supported by GQE
bool is_scalar_function(std::string function_name) noexcept
{
  auto map = name_to_fkind_map();
  return map.find(function_name) != map.end();
}

// Return scalar function kind enum from function name string
gqe::scalar_function_expression::function_kind fn_kind_from_str(std::string s)
{
  if (is_scalar_function(s)) return name_to_fkind_map()[s];
  throw std::invalid_argument(
    "Cannot find a corresponding supported scalar function for function name \"" + s + "\"");
}

}  // namespace

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_cast_expression(
  substrait::Expression_Cast const& cast_expression,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  auto input_expr = parse_expression(cast_expression.input(), subquery_relations);
  auto output_data_type =
    substrait_to_cudf_type_for_expression(cast_expression.type(), *_optimization_parameters);
  return std::make_unique<gqe::cast_expression>(std::move(input_expr), output_data_type);
}

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_selection_expression(
  substrait::Expression_FieldReference const& selection_expression) const
{
  if (!selection_expression.has_direct_reference())
    throw std::invalid_argument("Only direct reference is supported for selection expressions");

  if (!selection_expression.direct_reference().has_struct_field())
    throw std::invalid_argument("Only struct field is supported for selection expressions");

  auto struct_field = selection_expression.direct_reference().struct_field();

  if (struct_field.has_child())
    throw std::invalid_argument("Does not support struct field with child");

  return std::make_unique<gqe::column_reference_expression>(struct_field.field());
}

std::unique_ptr<gqe::expression> gqe::substrait_parser::_parse_scalar_function_expression(
  std::string function_name,
  std::vector<substrait::Expression> const& arg_expressions,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  int nargs = arg_expressions.size();
  if (is_scalar_function(function_name)) {
    // Get function kind and parse arguments
    gqe::scalar_function_expression::function_kind fn_kind = fn_kind_from_str(function_name);
    std::vector<std::shared_ptr<expression>> parsed_arguments;
    parsed_arguments.reserve(nargs);
    for (auto arg_expr : arg_expressions) {
      parsed_arguments.push_back(parse_expression(arg_expr, subquery_relations));
    }
    // Parse function
    switch (fn_kind) {
      case gqe::scalar_function_expression::function_kind::datepart: {
        GQE_EXPECTS(nargs == 2,
                    "datepart() expects 2 arguments. Got " + std::to_string(nargs) + " arguments",
                    std::invalid_argument);
        auto component_str = try_get_literal_value<std::string>(parsed_arguments[0]);
        return datepart_from_str(parsed_arguments[1], component_str);
      }
      case gqe::scalar_function_expression::function_kind::like: {
        GQE_EXPECTS(
          nargs >= 2 && nargs <= 3,
          "like/ilike() expects 2 or 3 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        auto input   = parsed_arguments[0];
        auto pattern = try_get_literal_value<std::string>(parsed_arguments[1]);
        // The datafusion-substrait producer encodes a LIKE without an ESCAPE clause with a NULL
        // escape argument, which therefore means no escape character.
        auto const* escape_literal =
          nargs == 3
            ? dynamic_cast<gqe::literal_expression<std::string> const*>(parsed_arguments[2].get())
            : nullptr;
        auto escape_char = nargs == 3 && !(escape_literal && escape_literal->is_null())
                             ? try_get_literal_value<std::string>(parsed_arguments[2])
                             : std::string{};
        return std::make_unique<gqe::like_expression>(
          std::move(input), pattern, escape_char, function_name == "ilike" ? true : false);
      }
      case gqe::scalar_function_expression::function_kind::round: {
        GQE_EXPECTS(nargs == 1 || nargs == 2,
                    "round() expects 1 or 2 arguments. Got " + std::to_string(nargs) + " arguments",
                    std::invalid_argument);
        auto input = parsed_arguments[0];
        // `round(x)` rounds to 0 places (DuckDB, DataFusion).
        auto decimal_places =
          nargs == 1 ? std::int64_t{0} : try_get_literal_value<std::int64_t>(parsed_arguments[1]);
        GQE_EXPECTS(decimal_places >= std::numeric_limits<cudf::size_type>::min() &&
                      decimal_places <= std::numeric_limits<cudf::size_type>::max(),
                    "round() precision " + std::to_string(decimal_places) + " is out of range",
                    std::invalid_argument);
        return std::make_unique<gqe::round_expression>(
          std::move(input), static_cast<cudf::size_type>(decimal_places));
      }
      case gqe::scalar_function_expression::function_kind::decimal_scale:
      case gqe::scalar_function_expression::function_kind::decimal_unscale:
      case gqe::scalar_function_expression::function_kind::decimal_checked_sum:
      case gqe::scalar_function_expression::function_kind::decimal_avg:
      case gqe::scalar_function_expression::function_kind::decimal_range: {
        // The integer parameter is the last argument, a literal; the others are the inputs.
        int const inputs =
          fn_kind == gqe::scalar_function_expression::function_kind::decimal_checked_sum ||
              fn_kind == gqe::scalar_function_expression::function_kind::decimal_avg
            ? 2
            : 1;
        GQE_EXPECTS(nargs == inputs + 1,
                    function_name + "() expects " + std::to_string(inputs + 1) +
                      " arguments. Got " + std::to_string(nargs) + " arguments",
                    std::invalid_argument);
        auto const parameter = try_get_literal_value<std::int64_t>(parsed_arguments[inputs]);
        parsed_arguments.pop_back();
        return std::make_unique<gqe::decimal_function_expression>(
          fn_kind, std::move(parsed_arguments), parameter);
      }
      case gqe::scalar_function_expression::function_kind::date_add_days: {
        // The day count is a literal (INT32 or INT64) second argument; the constructor checks
        // its range and `data_type` the DATE input.
        GQE_EXPECTS(
          nargs == 2,
          "gqe_date_add_days() expects 2 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        return std::make_unique<gqe::date_add_days_expression>(
          parsed_arguments[0], try_get_literal_value<std::int64_t>(parsed_arguments[1]));
      }
      case gqe::scalar_function_expression::function_kind::regexp_replace: {
        GQE_EXPECTS(
          nargs == 4,
          "gqe_regexp_replace() expects 4 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        // The constructor checks the grammar.
        return std::make_unique<gqe::regexp_replace_expression>(
          parsed_arguments[0],
          try_get_literal_value<std::string>(parsed_arguments[1]),
          try_get_literal_value<std::string>(parsed_arguments[2]),
          try_get_literal_value<std::int64_t>(parsed_arguments[3]));
      }
      case gqe::scalar_function_expression::function_kind::st_geomfromwkb:
      case gqe::scalar_function_expression::function_kind::st_x:
      case gqe::scalar_function_expression::function_kind::st_y:
      case gqe::scalar_function_expression::function_kind::st_distance:
      case gqe::scalar_function_expression::function_kind::st_dwithin:
        return parse_spatial_point_function(function_name, fn_kind, parsed_arguments);
      case gqe::scalar_function_expression::function_kind::margin_check: {
        // F43c: gqe_margin_check(x, n, mean, sd, c, m) with non-NULL DOUBLE literals c and m; the
        // constructor checks their range, data_type() the inputs' types.
        GQE_EXPECTS(
          nargs == 6,
          "gqe_margin_check() expects 6 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        auto const parameter = [&](std::size_t i) {
          auto const* value =
            dynamic_cast<gqe::literal_expression<double> const*>(parsed_arguments[i].get());
          GQE_EXPECTS(value != nullptr && !value->is_null(),
                      "gqe_margin_check() expects non-NULL DOUBLE literals as its literal and "
                      "margin",
                      std::invalid_argument);
          return value->value();
        };
        return std::make_unique<gqe::stddev_check_expression>(parsed_arguments[0],
                                                              parsed_arguments[1],
                                                              parsed_arguments[2],
                                                              parsed_arguments[3],
                                                              parameter(4),
                                                              parameter(5));
      }
      case gqe::scalar_function_expression::function_kind::tie_check:
        GQE_EXPECTS(
          nargs == 1,
          "gqe_tie_check() expects 1 argument. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        return std::make_unique<gqe::stddev_check_expression>(parsed_arguments[0]);
      case gqe::scalar_function_expression::function_kind::ts_diff:
      case gqe::scalar_function_expression::function_kind::interval_avg:
      case gqe::scalar_function_expression::function_kind::interval_micros: {
        // Spatial T (gqe-cli `intervals.rs`): ts_diff(a, b, part) with a literal part,
        // interval_avg(p, n, u, count), interval_micros(e); the constructor checks the arity.
        std::int64_t part = 0;
        if (fn_kind == gqe::scalar_function_expression::function_kind::ts_diff) {
          GQE_EXPECTS(nargs == 3,
                      "gqe_ts_diff() expects 3 arguments. Got " + std::to_string(nargs) +
                        " arguments",
                      std::invalid_argument);
          part = try_get_literal_value<std::int64_t>(parsed_arguments[2]);
          parsed_arguments.pop_back();
        }
        return std::make_unique<gqe::interval_function_expression>(
          fn_kind, std::move(parsed_arguments), part);
      }
      case gqe::scalar_function_expression::function_kind::date_diff_days:
        GQE_EXPECTS(
          nargs == 2,
          function_name + "() expects 2 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        return std::make_unique<gqe::date_diff_days_expression>(std::move(parsed_arguments[0]),
                                                                std::move(parsed_arguments[1]));
      case gqe::scalar_function_expression::function_kind::st_within:
      case gqe::scalar_function_expression::function_kind::st_intersects: {
        // Spatial S2 (gqe-cli `spatial.rs`): two geometries; `gqe_st_geomfromwkb(x)` is evaluated
        // as `x`, which the predicate checks itself. A constant geometry is not supported.
        GQE_EXPECTS(
          nargs == 2,
          function_name + "() expects 2 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        auto const geometry = [&](std::shared_ptr<gqe::expression> const& argument) {
          GQE_EXPECTS(
            dynamic_cast<gqe::literal_expression<std::string> const*>(argument.get()) == nullptr,
            function_name + "() supports only geometry columns, not a constant",
            std::invalid_argument);
          auto const* wrapped = dynamic_cast<gqe::spatial_point_expression const*>(argument.get());
          if (wrapped != nullptr &&
              wrapped->fn_kind() == gqe::scalar_function_expression::function_kind::st_geomfromwkb) {
            return std::shared_ptr<gqe::expression>(wrapped->children()[0]->clone());
          }
          return argument;
        };
        return std::make_unique<gqe::spatial_predicate_expression>(
          fn_kind, geometry(parsed_arguments[0]), geometry(parsed_arguments[1]));
      }
      case gqe::scalar_function_expression::function_kind::str_concat: {
        GQE_EXPECTS(
          nargs >= 2,
          "str_concat() expects at least 2 arguments. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        return std::make_unique<gqe::str_concat_expression>(std::move(parsed_arguments));
      }
      case gqe::scalar_function_expression::function_kind::octet_length:
      case gqe::scalar_function_expression::function_kind::character_length: {
        GQE_EXPECTS(
          nargs == 1,
          function_name + "() expects 1 argument. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        return std::make_unique<gqe::string_length_expression>(fn_kind,
                                                               std::move(parsed_arguments[0]));
      }
      case gqe::scalar_function_expression::function_kind::lower:
        GQE_EXPECTS(
          nargs == 1,
          function_name + "() expects 1 argument. Got " + std::to_string(nargs) + " arguments",
          std::invalid_argument);
        return std::make_unique<gqe::lower_expression>(std::move(parsed_arguments[0]));
      case gqe::scalar_function_expression::function_kind::substr: {
        GQE_EXPECTS(nargs == 3,
                    "substr() expects 3 arguments. Got " + std::to_string(nargs) + " arguments",
                    std::invalid_argument);
        auto input  = parsed_arguments[0];
        auto start  = try_get_literal_value<std::int64_t>(parsed_arguments[1]);
        auto length = try_get_literal_value<std::int64_t>(parsed_arguments[2]);
        // SQL counts from 1 and ends past a string's end at its end. A start before 1 or a negative
        // length has other semantics in SQL than in `cudf::strings::slice_strings`, and is
        // rejected. Positions beyond any string (cuDF's size type) are clamped, so that the
        // zero-based start plus the length cannot overflow.
        GQE_EXPECTS(start >= 1 && length >= 0,
                    "substr() supports only a start of at least 1 and a non-negative length, got " +
                      std::to_string(start) + " and " + std::to_string(length),
                    std::invalid_argument);
        constexpr std::int64_t max_position = std::numeric_limits<cudf::size_type>::max();
        auto const begin                    = std::min(start - 1, max_position);
        auto const count                    = std::min(length, max_position - begin);
        return std::make_unique<gqe::substr_expression>(std::move(input),
                                                        static_cast<cudf::size_type>(begin),
                                                        static_cast<cudf::size_type>(count));
      }
      default:
        throw std::invalid_argument("ScalarFunction " + function_name + "() is not supported");
    }
  } else {
    // If the function is not part of the supported scalar_function::function_kind types,
    // attempt to parse as a cudf supported operation
    if (nargs == 1) {
      auto input = parse_expression(arg_expressions[0], subquery_relations);
      if (function_name == "not")
        return std::make_unique<gqe::not_expression>(std::move(input));
      else if (function_name == "is_null")
        return std::make_unique<gqe::is_null_expression>(std::move(input));
      else if (function_name == "abs")
        return std::make_unique<gqe::abs_expression>(std::move(input));
      else if (function_name == "ln") {
        // F19a: `ln` of a FLOAT64 value (DataFusion casts the argument to Float64); the evaluator
        // checks its domain on the device (`gqe::ln_expression`).
        if (_expression_input_types == nullptr ||
            input->data_type((*_expression_input_types)(*input)).id() != cudf::type_id::FLOAT64) {
          throw std::invalid_argument(
            "SubstraitParser: ln is supported only of a FLOAT64 value, not of " +
            input->to_string());
        }
        return std::make_unique<gqe::ln_expression>(std::move(input));
      } else if (function_name == "is_not_null")
        return std::make_unique<gqe::not_expression>(
          std::move(std::make_unique<gqe::is_null_expression>(std::move(input))));
      else
        throw std::invalid_argument("SubstraitParser cannot parse unary scalar function \"" +
                                    function_name + "\"");
    } else if (nargs == 2) {  // Binary function base case
      auto lhs = parse_expression(arg_expressions[0], subquery_relations);
      auto rhs = parse_expression(arg_expressions[1], subquery_relations);

      if (function_name == "equal" || function_name == "equal:any_any")
        return std::make_unique<gqe::equal_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "not_equal")
        return std::make_unique<gqe::not_equal_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "and" || function_name == "and:bool")
        return std::make_unique<gqe::logical_and_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "or" || function_name == "or:bool")
        return std::make_unique<gqe::logical_or_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "gt" || function_name == "gt:any_any")
        return std::make_unique<gqe::greater_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "lt" || function_name == "lt:any_any")
        return std::make_unique<gqe::less_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "gte" || function_name == "gte:any_any")
        return std::make_unique<gqe::greater_equal_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "lte" || function_name == "lte:any_any")
        return std::make_unique<gqe::less_equal_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "is_not_distinct_from")
        return std::make_unique<gqe::nulls_equal_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "add")
        return std::make_unique<gqe::add_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "subtract")
        return std::make_unique<gqe::subtract_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "multiply")
        return std::make_unique<gqe::multiply_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "divide")
        return std::make_unique<gqe::divide_expression>(std::move(lhs), std::move(rhs));
      else if (function_name == "nullif")
        return parse_nullif(std::move(lhs), std::move(rhs));
      else
        throw std::invalid_argument("SubstraitParser cannot parse binary scalar function \"" +
                                    function_name + "\"");
    } else if (nargs > 2) {  // Multi-argument function recursive case
      // Only associative functions are implemented here
      auto output_expr = parse_expression(arg_expressions[0], subquery_relations);
      std::for_each(
        arg_expressions.begin() + 1,
        arg_expressions.end(),
        [&](substrait::Expression const& input_expr) {
          auto rhs = parse_expression(input_expr, subquery_relations);
          if (function_name == "and" || function_name == "and:bool")
            output_expr =
              std::make_unique<gqe::logical_and_expression>(std::move(output_expr), std::move(rhs));
          else if (function_name == "or" || function_name == "or:bool")
            output_expr =
              std::make_unique<gqe::logical_or_expression>(std::move(output_expr), std::move(rhs));
          else
            throw std::invalid_argument("Cannot find matching multi-argument scalar function \"" +
                                        function_name + "\"" + " with " + std::to_string(nargs) +
                                        " arguments");
        });
      return output_expr;
    } else {
      throw std::invalid_argument(
        "Cannot find matching ScalarFunction with less than 1 arguments: " + function_name);
    }
  }
}

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_scalar_function_expression(
  substrait::Expression_ScalarFunction const& scalar_function_expression,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  auto function_name = get_function_name(scalar_function_expression.function_reference());
  int nargs          = scalar_function_expression.arguments_size();
  // Get arguments
  std::vector<substrait::Expression> arg_expressions;
  arg_expressions.reserve(nargs);
  for (int arg_idx = 0; arg_idx < nargs; arg_idx++) {
    arg_expressions.push_back(scalar_function_expression.arguments().Get(arg_idx).value());
  }
  // Parse scalar function with extracted function name and arguments
  auto parsed =
    _parse_scalar_function_expression(function_name, arg_expressions, subquery_relations);
  // The string lengths are BIGINT (INT64) as in DuckDB; gqe-cli plans them as Int64
  // (`BigintLength`), and DataFusion's producer leaves the output type unset. A declared output
  // type must match the expression: signed i64 without a type variation (DataFusion's variation 1
  // is UInt64) for the lengths, string without a variation for str_concat (Codex F4'b r2 #2).
  auto const& output_type = scalar_function_expression.output_type();
  if (output_type.kind_case() != substrait::Type::KIND_NOT_SET) {
    if (function_name == "octet_length" || function_name == "character_length") {
      if (!output_type.has_i64() || output_type.i64().type_variation_reference() != 0) {
        throw std::invalid_argument("SubstraitParser: " + function_name +
                                    " with an output type other than signed i64 is not supported");
      }
    } else if (function_name == "str_concat" || function_name == "lower") {
      // F43d: lower is STRING as well.
      if (!output_type.has_string() || output_type.string().type_variation_reference() != 0) {
        throw std::invalid_argument("SubstraitParser: " + function_name +
                                    " with an output type other than string is not supported");
      }
    }
  }
  return parsed;
}

std::unique_ptr<gqe::expression> gqe::substrait_parser::parse_subquery_expression(
  substrait::Expression_Subquery const& subquery_expression,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subqueries) const
{
  throw std::logic_error("Subquery expression parser has not been implemented");
}

namespace {

/// CP5a: the Substrait functions (base names) that GQE parses and that compute the same result
/// for the same input rows in every evaluation (see recursive_invariance). Sorted.
constexpr std::string_view deterministic_function_names[]{
  "abs",
  "add",
  "and",
  "avg",
  "character_length",
  "count",
  "date_part",
  "divide",
  "equal",
  "gqe_date_add_days",
  "gqe_date_diff_days",
  "gqe_decimal_avg",
  "gqe_decimal_checked_sum",
  "gqe_decimal_range",
  "gqe_decimal_scale",
  "gqe_decimal_unscale",
  "gqe_interval_avg",
  "gqe_interval_micros",
  "gqe_margin_check",
  "gqe_regexp_replace",
  "gqe_st_distance",
  "gqe_st_dwithin",
  "gqe_st_geomfromwkb",
  "gqe_st_intersects",
  "gqe_st_within",
  "gqe_st_x",
  "gqe_st_y",
  "gqe_tie_check",
  "gqe_ts_diff",
  "gt",
  "gte",
  "ilike",
  "is_not_distinct_from",
  "is_not_null",
  "is_null",
  "like",
  "ln",
  "lower",
  "lt",
  "lte",
  "max",
  "median",
  "min",
  "multiply",
  "not",
  "not_equal",
  "nullif",
  "octet_length",
  "or",
  "round",
  "stddev",
  "str_concat",
  "substring",
  "subtract",
  "sum",
  "variance"};

}  // namespace

bool gqe::recursive_invariance::is_deterministic_function(std::string_view name)
{
  auto const base = name.substr(0, name.find(':'));
  if (base.empty()) { return false; }
  return std::ranges::binary_search(deterministic_function_names, base);
}

bool gqe::recursive_invariance::accumulates_in_floating_point(
  substrait::AggregateFunction const& aggregate, function_names const& functions)
{
  auto const name = functions.find(aggregate.function_reference());
  if (name == functions.end()) { return true; }
  std::string_view const base = std::string_view(name->second).substr(0, name->second.find(':'));
  // STDDEV and VARIANCE accumulate in DOUBLE, also over integers.
  if (base == "stddev" || base == "variance") { return true; }
  if (base != "sum" && base != "avg") { return false; }
  // SUM and AVG of floating-point values. The plan names no argument types and gqe-cli declares
  // no result type, so the node manager checks the parsed relation as well; here a declared
  // floating-point result counts (also AVG of integers, which is conservative).
  return aggregate.has_output_type() &&
         (aggregate.output_type().has_fp32() || aggregate.output_type().has_fp64());
}

bool gqe::recursive_invariance::is_internal_table(std::string_view name)
{
  return name.starts_with("_gqe_") || name.starts_with("__gqe_");
}

std::string gqe::recursive_invariance::canonical_bytes(substrait::Rel const& relation)
{
  std::string bytes;
  {
    // The stream writes its last bytes when it is destroyed.
    google::protobuf::io::StringOutputStream stream(&bytes);
    google::protobuf::io::CodedOutputStream coded(&stream);
    coded.SetSerializationDeterministic(true);
    if (!relation.SerializeToCodedStream(&coded)) {
      throw std::invalid_argument("Cannot serialize a Substrait relation of a recursive term");
    }
  }
  return bytes;
}

std::string gqe::recursive_invariance::digest(std::string_view bytes)
{
  std::uint64_t hash = 14695981039346656037ULL;
  for (unsigned char const byte : bytes) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return std::format("{:016x}", hash);
}

void gqe::recursive_invariance::merge(facts& into, facts const& from)
{
  into.free_work_tables.insert(from.free_work_tables.begin(), from.free_work_tables.end());
  into.is_known = into.is_known && from.is_known;
  into.is_heavy = into.is_heavy || from.is_heavy;
}

void gqe::recursive_invariance::visit_fields(google::protobuf::Message const& message,
                                             function_names const& functions,
                                             facts& into)
{
  auto const* descriptor = message.GetDescriptor();
  auto const* reflection = message.GetReflection();
  // A function call. proto3 lists no field at its default value (anchor 0), so it is read here.
  if (auto const* reference = descriptor->FindFieldByName("function_reference");
      reference != nullptr && !reference->is_repeated() &&
      reference->cpp_type() == google::protobuf::FieldDescriptor::CPPTYPE_UINT32) {
    auto const name = functions.find(reflection->GetUInt32(message, reference));
    if (name == functions.end() || !is_deterministic_function(name->second)) {
      into.is_known = false;
    }
  }
  // A field that this Substrait version does not define: its meaning is unknown.
  if (!reflection->GetUnknownFields(message).empty()) { into.is_known = false; }
  // An aggregate that accumulates in floating point depends on the order of its rows.
  if (auto const* aggregate = dynamic_cast<substrait::AggregateFunction const*>(&message);
      aggregate != nullptr && accumulates_in_floating_point(*aggregate, functions)) {
    into.is_known = false;
  }
  std::vector<google::protobuf::FieldDescriptor const*> fields;
  reflection->ListFields(message, &fields);
  for (auto const* field : fields) {
    // A reference to an enclosing query's row; an extension that may change the semantics; a
    // window function, whose frame may depend on the order of tied rows; a sort's custom
    // comparison function; a table that an extension reads.
    if (field->name() == "outer_reference" || field->name() == "advanced_extension" ||
        field->name() == "window_function" || field->name() == "comparison_function_reference" ||
        field->name() == "extension_table") {
      into.is_known = false;
    }
    if (field->cpp_type() != google::protobuf::FieldDescriptor::CPPTYPE_MESSAGE) { continue; }
    auto const visit = [&](google::protobuf::Message const& child) {
      if (child.GetDescriptor() != substrait::Rel::descriptor()) {
        visit_fields(child, functions, into);
        return;
      }
      auto const* relation = dynamic_cast<substrait::Rel const*>(&child);
      if (relation == nullptr) {
        into.is_known = false;
        return;
      }
      merge(into, analyze(*relation, functions));
    };
    if (field->is_repeated()) {
      for (int i = 0; i < reflection->FieldSize(message, field); ++i) {
        visit(reflection->GetRepeatedMessage(message, field, i));
      }
    } else {
      visit(reflection->GetMessage(message, field));
    }
  }
}

gqe::recursive_invariance::facts const& gqe::recursive_invariance::analyze(
  substrait::Rel const& relation, function_names const& functions)
{
  if (auto const found = _memo.find(&relation); found != _memo.end()) { return found->second; }
  facts result;
  // A field that this Substrait version does not define, such as a newer relation kind.
  if (!relation.GetReflection()->GetUnknownFields(relation).empty()) { result.is_known = false; }
  switch (relation.rel_type_case()) {
    case substrait::Rel::kExtensionLeaf: {
      auto const& leaf = relation.extension_leaf();
      gqe::proto::WorkTableExtension extension;
      if (leaf.has_detail() && leaf.detail().type_url() == "gqe_work_table" &&
          leaf.detail().GetReflection()->GetUnknownFields(leaf.detail()).empty() &&
          extension.ParseFromString(leaf.detail().value()) &&
          extension.GetReflection()->GetUnknownFields(extension).empty()) {
        visit_fields(relation, functions, result);
        result.free_work_tables.insert(extension.id());
      } else {
        result.is_known = false;
      }
      break;
    }
    case substrait::Rel::kExtensionMulti: {
      auto const& multi = relation.extension_multi();
      gqe::proto::RecursiveQueryExtension extension;
      if (multi.has_detail() && multi.detail().type_url() == "gqe_recursive_query" &&
          multi.detail().GetReflection()->GetUnknownFields(multi.detail()).empty() &&
          extension.ParseFromString(multi.detail().value()) &&
          extension.GetReflection()->GetUnknownFields(extension).empty() &&
          multi.inputs_size() == 2) {
        // Copies: the memo grows meanwhile (its elements stay valid, but the copies are edited).
        facts const static_term = analyze(multi.inputs(0), functions);
        facts recursive_term    = analyze(multi.inputs(1), functions);
        // The recursive term's own work table is bound inside this relation.
        recursive_term.free_work_tables.erase(extension.id());
        merge(result, static_term);
        merge(result, recursive_term);
        result.is_heavy = true;
        // Its own fields besides the inputs and the detail.
        if (multi.has_common()) { visit_fields(multi.common(), functions, result); }
        if (!multi.GetReflection()->GetUnknownFields(multi).empty()) { result.is_known = false; }
      } else {
        result.is_known = false;
      }
      break;
    }
    case substrait::Rel::kRead:
      visit_fields(relation, functions, result);
      // The statistics and temporary tables change during a request.
      if (relation.read().has_named_table()) {
        for (auto const& name : relation.read().named_table().names()) {
          if (is_internal_table(name)) { result.is_known = false; }
        }
      }
      break;
    case substrait::Rel::kProject:
    case substrait::Rel::kFilter:
    case substrait::Rel::kSort: visit_fields(relation, functions, result); break;
    case substrait::Rel::kFetch: {
      // Without a total order below it, two evaluations may keep other rows.
      visit_fields(relation, functions, result);
      result.is_known = false;
      // The ORDER BY stays with its LIMIT: the Sort below it, and the projections and filters in
      // between (which keep the order), are no hoist points; their inputs may be.
      std::vector<substrait::Rel const*> chain;
      for (auto const* below = &relation.fetch().input(); below != nullptr;) {
        chain.push_back(below);
        if (below->has_sort()) {
          _pinned.insert(chain.begin(), chain.end());
          break;
        }
        below = below->has_project() ? &below->project().input()
                : below->has_filter() ? &below->filter().input()
                                      : nullptr;
      }
      break;
    }
    case substrait::Rel::kJoin:
    case substrait::Rel::kAggregate:
    case substrait::Rel::kSet:
      visit_fields(relation, functions, result);
      result.is_heavy = true;
      break;
    default:
      // A relation kind that the parser does not read.
      result.is_known = false;
      break;
  }
  return _memo.emplace(&relation, std::move(result)).first->second;
}

bool gqe::recursive_invariance::is_invariant(substrait::Rel const& relation,
                                             function_names const& functions)
{
  auto const& found = analyze(relation, functions);
  return found.is_known && found.free_work_tables.empty();
}

bool gqe::recursive_invariance::is_hoist_point(substrait::Rel const& relation,
                                               function_names const& functions)
{
  return is_invariant(relation, functions) && analyze(relation, functions).is_heavy &&
         !_pinned.contains(&relation);
}

bool gqe::recursive_invariance::reads_internal_table(google::protobuf::Message const& message)
{
  if (auto const* named = dynamic_cast<substrait::ReadRel_NamedTable const*>(&message);
      named != nullptr) {
    for (auto const& name : named->names()) {
      if (is_internal_table(name)) { return true; }
    }
    return false;
  }
  auto const* reflection = message.GetReflection();
  std::vector<google::protobuf::FieldDescriptor const*> fields;
  reflection->ListFields(message, &fields);
  for (auto const* field : fields) {
    if (field->cpp_type() != google::protobuf::FieldDescriptor::CPPTYPE_MESSAGE) { continue; }
    if (field->is_repeated()) {
      for (int i = 0; i < reflection->FieldSize(message, field); ++i) {
        if (reads_internal_table(reflection->GetRepeatedMessage(message, field, i))) {
          return true;
        }
      }
    } else if (reads_internal_table(reflection->GetMessage(message, field))) {
      return true;
    }
  }
  return false;
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_relation(
  substrait::Rel const& relation) const
{
  // CP5a: inside a recursive term, a relation that reads no work table is computed once per
  // request by the handler, which returns a read of its rows.
  if (_hoist_invariants && _hoisting_allowed && _invariant_subplan_handler &&
      _invariance.is_hoist_point(relation, function_reference_to_name)) {
    // H2 item 1: the handler optimizes and runs plans; no parse types memo meanwhile.
    gqe::logical::data_types_memo_suspension const types_memo_paused;
    return _invariant_subplan_handler(relation, recursive_invariance::canonical_bytes(relation));
  }
  if (relation.has_read())
    return parse_read_relation(relation.read());
  else if (relation.has_project())
    return parse_project_relation(relation.project());
  else if (relation.has_join())
    return parse_join_relation(relation.join());
  else if (relation.has_fetch())
    return parse_fetch_relation(relation.fetch());
  else if (relation.has_filter())
    return parse_filter_relation(relation.filter());
  else if (relation.has_sort())
    return parse_sort_relation(relation.sort());
  else if (relation.has_aggregate())
    return parse_aggregate_relation(relation.aggregate());
  else if (relation.has_set())
    return parse_set_relation(relation.set());
  else if (relation.has_extension_multi())
    return parse_extension_multi_relation(relation.extension_multi());
  else if (relation.has_extension_leaf())
    return parse_extension_leaf_relation(relation.extension_leaf());
  else
    throw std::invalid_argument("Unsupported relation type");
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_extension_multi_relation(
  substrait::ExtensionMultiRel const& relation) const
{
  if (!relation.has_detail() || relation.detail().type_url() != "gqe_recursive_query") {
    throw std::invalid_argument(std::format(
      "Unsupported extension relation `{}`",
      relation.has_detail() ? relation.detail().type_url() : std::string("<no detail>")));
  }
  gqe::proto::RecursiveQueryExtension extension;
  if (!extension.ParseFromString(relation.detail().value())) {
    throw std::invalid_argument("Malformed RecursiveQueryExtension");
  }
  if (relation.inputs_size() != 2) {
    throw std::invalid_argument(
      std::format("The recursive CTE {} has {} inputs, not 2 (static and recursive term)",
                  extension.name(),
                  relation.inputs_size()));
  }
  if (!_recursive_query_handler) {
    throw std::invalid_argument(std::format(
      "The recursive CTE {} needs the node manager's recursive query handler", extension.name()));
  }
  recursive_query_command command;
  command.name           = extension.name();
  command.is_distinct    = extension.is_distinct();
  command.id             = extension.id();
  command.static_term    = &relation.inputs(0);
  command.recursive_term = &relation.inputs(1);
  // H2 item 1: the handler optimizes and runs plans; no parse types memo meanwhile.
  gqe::logical::data_types_memo_suspension const types_memo_paused;
  return _recursive_query_handler(command);
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_extension_leaf_relation(
  substrait::ExtensionLeafRel const& relation) const
{
  if (!relation.has_detail() || relation.detail().type_url() != "gqe_work_table") {
    throw std::invalid_argument(std::format(
      "Unsupported extension relation `{}`",
      relation.has_detail() ? relation.detail().type_url() : std::string("<no detail>")));
  }
  gqe::proto::WorkTableExtension extension;
  if (!extension.ParseFromString(relation.detail().value())) {
    throw std::invalid_argument("Malformed WorkTableExtension");
  }
  auto const binding = _work_tables.find(extension.id());
  if (binding == _work_tables.end()) {
    throw std::invalid_argument(std::format(
      "The work table of the recursive CTE {} (id {}) is read outside its recursive term",
      extension.name(),
      extension.id()));
  }
  return std::make_unique<gqe::logical::read_relation>(
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    binding->second.column_names,
    binding->second.column_types,
    binding->second.table_name,
    nullptr);
}

namespace {
gqe::window_frame_bound::type parse_window_bound(
  substrait::Expression_WindowFunction_Bound const& bound)
{
  if (bound.has_unbounded()) {
    return gqe::window_frame_bound::unbounded{};
  } else if (bound.has_preceding()) {
    auto offset = bound.preceding().offset();
    return gqe::window_frame_bound::bounded{-1 * offset};
  } else if (bound.has_following()) {
    auto offset = bound.following().offset();
    return gqe::window_frame_bound::bounded{offset};
  } else if (bound.has_current_row()) {
    return gqe::window_frame_bound::bounded{0};
  } else {
    throw std::invalid_argument("Unsupported bound type " + std::to_string(bound.kind_case()));
  }
}
}  // namespace

void gqe::substrait_parser::parse_sorts(
  google::protobuf::RepeatedPtrField<substrait::SortField> const& sorts,
  std::vector<std::unique_ptr<gqe::expression>>& expressions,
  std::vector<cudf::order>& column_orders,
  std::vector<cudf::null_order>& null_precedences,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  for (auto const& sort_order : sorts) {
    expressions.push_back(parse_expression(sort_order.expr(), subquery_relations));

    switch (sort_order.direction()) {
      case substrait::SortField_SortDirection::
        SortField_SortDirection_SORT_DIRECTION_ASC_NULLS_FIRST:
        column_orders.push_back(cudf::order::ASCENDING);
        null_precedences.push_back(cudf::null_order::BEFORE);
        break;
      case substrait::SortField_SortDirection::
        SortField_SortDirection_SORT_DIRECTION_ASC_NULLS_LAST:
        column_orders.push_back(cudf::order::ASCENDING);
        null_precedences.push_back(cudf::null_order::AFTER);
        break;
      case substrait::SortField_SortDirection::
        SortField_SortDirection_SORT_DIRECTION_DESC_NULLS_FIRST:
        column_orders.push_back(cudf::order::DESCENDING);
        null_precedences.push_back(cudf::null_order::BEFORE);
        break;
      case substrait::SortField_SortDirection::
        SortField_SortDirection_SORT_DIRECTION_DESC_NULLS_LAST:
        column_orders.push_back(cudf::order::DESCENDING);
        null_precedences.push_back(cudf::null_order::AFTER);
        break;
      default: throw std::invalid_argument("Unsupported SortField_SortDirection");
    }
  }
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_window_function_expression(
  substrait::Expression::WindowFunction const& window_function_expression,
  std::unique_ptr<gqe::logical::relation> input_relation,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  auto function_name         = get_function_name(window_function_expression.function_reference());
  [[maybe_unused]] int nargs = window_function_expression.arguments_size();
  cudf::aggregation::Kind aggr_func;
  std::vector<std::unique_ptr<expression>> arguments;
  std::vector<std::unique_ptr<expression>> order_by;
  std::vector<std::unique_ptr<expression>> partition_by;
  std::vector<cudf::order> order_dirs;
  // The SQL placement of NULL order keys (`parse_sorts`: BEFORE for NULLS FIRST, AFTER for NULLS
  // LAST, whatever the direction). The window relation keeps it; the physical planner translates
  // it into cuDF's null precedence for the F19a windows (Codex F19 design review #2).
  std::vector<cudf::null_order> null_precedences;

  window_frame_bound::type window_lower_bound =
    parse_window_bound(window_function_expression.lower_bound());
  window_frame_bound::type window_upper_bound =
    parse_window_bound(window_function_expression.upper_bound());

  // F19a: RANK, ROW_NUMBER and LAG with the offset 1 (the default, or a written integer 1). Their
  // frame does not change them (SQL, DuckDB 1.5.6), so the frame and its bounds type are not read.
  // DataFusion serializes LAG's offset and default value as arguments: a second argument must be
  // an integer literal 1 (an FP64 offset such as 1.5, which DuckDB rounds, is refused, Codex F19
  // design review #10), and a default value is refused.
  bool const is_distinct = window_function_expression.invocation() ==
                           substrait::AggregateFunction::AGGREGATION_INVOCATION_DISTINCT;
  if (function_name == "rank" || function_name == "row_number" || function_name == "lag") {
    if (is_distinct) {
      throw std::invalid_argument("SubstraitParser cannot parse window function \"" +
                                  function_name + "\" with DISTINCT");
    }
  }
  if (function_name == "rank" || function_name == "row_number") {
    if (nargs != 0) {
      throw std::invalid_argument("SubstraitParser: window function \"" + function_name +
                                  "\" takes no argument");
    }
    aggr_func =
      function_name == "rank" ? cudf::aggregation::Kind::RANK : cudf::aggregation::Kind::ROW_NUMBER;
  } else if (function_name == "lag") {
    auto const is_integer_one = [](substrait::Expression const& offset) {
      if (!offset.has_literal()) { return false; }
      auto const& literal = offset.literal();
      switch (literal.literal_type_case()) {
        case substrait::Expression_Literal::LiteralTypeCase::kI8: return literal.i8() == 1;
        case substrait::Expression_Literal::LiteralTypeCase::kI16: return literal.i16() == 1;
        case substrait::Expression_Literal::LiteralTypeCase::kI32: return literal.i32() == 1;
        case substrait::Expression_Literal::LiteralTypeCase::kI64: return literal.i64() == 1;
        default: return false;
      }
    };
    if (nargs < 1 || nargs > 2 ||
        (nargs == 2 && !is_integer_one(window_function_expression.arguments().Get(1).value()))) {
      throw std::invalid_argument(
        "SubstraitParser supports window function \"lag\" only with the offset 1 and without a "
        "default value");
    }
    aggr_func = cudf::aggregation::Kind::LAG;
    arguments.push_back(
      parse_expression(window_function_expression.arguments().Get(0).value(), subquery_relations));
  } else if (function_name == "sum") {
    assert(nargs == 1);
    // The window relation has no distinct mode. Reject `SUM(DISTINCT x) OVER (...)` instead of
    // summing duplicates.
    if (window_function_expression.invocation() ==
        substrait::AggregateFunction::AGGREGATION_INVOCATION_DISTINCT) {
      throw std::invalid_argument(
        "SubstraitParser cannot parse window function \"sum\" with DISTINCT");
    }
    aggr_func = cudf::aggregation::Kind::SUM;
    arguments.push_back(
      parse_expression(window_function_expression.arguments().Get(0).value(), subquery_relations));
  } else if (function_name == "avg" || function_name == "min" || function_name == "max") {
    // Like `sum`. A window with a partition and no ORDER BY becomes an aggregate joined back on
    // the partition keys (plan_window.cpp); an ordered or frame-only window fails there or in the
    // QEP lowering. `AVG(DISTINCT x) OVER (...)` is rejected: the window relation has no distinct
    // mode. MIN and MAX ignore duplicates, so DISTINCT does not change them.
    if (nargs != 1) {
      throw std::invalid_argument("SubstraitParser: window function \"" + function_name +
                                  "\" takes one argument");
    }
    if (function_name == "avg" && window_function_expression.invocation() ==
                                    substrait::AggregateFunction::AGGREGATION_INVOCATION_DISTINCT) {
      throw std::invalid_argument(
        "SubstraitParser cannot parse window function \"avg\" with DISTINCT");
    }
    aggr_func = function_name == "avg"   ? cudf::aggregation::Kind::MEAN
                : function_name == "min" ? cudf::aggregation::Kind::MIN
                                         : cudf::aggregation::Kind::MAX;
    arguments.push_back(
      parse_expression(window_function_expression.arguments().Get(0).value(), subquery_relations));
  } else if (function_name == "any_value") {
    // F37 (Prod-DS query_62): `ANY_VALUE(x) OVER ()` returns one non-null value of `x` of the
    // whole input, or NULL if it has none, the same on every row (DuckDB 1.5.6). The window MIN is
    // such a value; plan_window.cpp computes it once on a constant key and joins it back to every
    // row (F17). A partitioned, ordered or bounded ANY_VALUE window keeps the base refusal: an
    // ordered or bounded frame changes the value from row to row, and gqe-cli admits `OVER ()`
    // only. DISTINCT does not change the value.
    bool const whole_input =
      window_function_expression.partitions_size() == 0 &&
      window_function_expression.sorts_size() == 0 &&
      std::holds_alternative<window_frame_bound::unbounded>(window_lower_bound) &&
      std::holds_alternative<window_frame_bound::unbounded>(window_upper_bound);
    if (nargs != 1 || !whole_input) {
      throw std::invalid_argument(
        "SubstraitParser supports window function \"any_value\" only over the whole input "
        "(OVER ())");
    }
    aggr_func = cudf::aggregation::Kind::MIN;
    arguments.push_back(
      parse_expression(window_function_expression.arguments().Get(0).value(), subquery_relations));
  } else if (function_name == "count") {
    // b093: `COUNT(x) OVER (PARTITION BY k)`, F43c's tie check in gqe-cli
    // (rust/gqe-cli/src/stddev_checks.rs: `count(1)` over the exact sort keys, the whole partition
    // as its frame). It is the partition's count, which plan_window computes as an aggregate joined
    // back on the partition keys (NULL keys form one partition), as for SUM, AVG, MIN and MAX. The
    // argument reads as for the `count` aggregate (parse_aggregate_function): none or a non-null
    // literal counts every row (COUNT_ALL), anything else its non-null values (COUNT_VALID). An
    // ordered, running or bounded count, a count over the whole input (`OVER ()`, no partition
    // branch in plan_window) and `COUNT(DISTINCT x) OVER (...)` (the window relation has no
    // distinct mode) are rejected.
    bool const partition_only =
      window_function_expression.partitions_size() > 0 &&
      window_function_expression.sorts_size() == 0 && !is_distinct &&
      std::holds_alternative<window_frame_bound::unbounded>(window_lower_bound) &&
      std::holds_alternative<window_frame_bound::unbounded>(window_upper_bound);
    if (nargs > 1 || !partition_only) {
      throw std::invalid_argument(
        "SubstraitParser supports window function \"count\" only with at most one argument, a "
        "PARTITION BY, no ORDER BY, no DISTINCT and the whole partition as its frame");
    }
    if (nargs == 0 ||
        (window_function_expression.arguments().Get(0).value().has_literal() &&
         window_function_expression.arguments().Get(0).value().literal().literal_type_case() !=
           substrait::Expression_Literal::LiteralTypeCase::kNull)) {
      aggr_func = cudf::aggregation::Kind::COUNT_ALL;
      // Use int64_t, as the `count` aggregate does: expression evaluation specializes a fixed set
      // of literal types.
      arguments.push_back(std::make_unique<gqe::literal_expression<int64_t>>(1));
    } else {
      aggr_func = cudf::aggregation::Kind::COUNT_VALID;
      arguments.push_back(parse_expression(window_function_expression.arguments().Get(0).value(),
                                           subquery_relations));
    }
  } else {
    throw std::invalid_argument("SubstraitParser cannot parse aggr/window function \"" +
                                function_name + "\"");
  }

  for (auto partition_expr : window_function_expression.partitions()) {
    partition_by.push_back(parse_expression(partition_expr, subquery_relations));
  }

  parse_sorts(
    window_function_expression.sorts(), order_by, order_dirs, null_precedences, subquery_relations);

  return std::make_unique<gqe::logical::window_relation>(std::move(input_relation),
                                                         std::move(subquery_relations),
                                                         aggr_func,
                                                         std::move(arguments),
                                                         std::move(order_by),
                                                         std::move(partition_by),
                                                         std::move(order_dirs),
                                                         window_lower_bound,
                                                         window_upper_bound,
                                                         std::move(null_precedences));
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_filter_relation(
  substrait::FilterRel const& filter_relation) const
{
  auto input_relation = parse_relation(filter_relation.input());
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
  expression_input_scope const scope(*this, {input_relation.get()});
  auto condition = parse_expression(filter_relation.condition(), subquery_relations);

  auto const num_output_columns = input_relation->num_columns();
  std::vector<cudf::size_type> projection_indices(num_output_columns);
  std::iota(projection_indices.begin(), projection_indices.end(), 0);

  return std::make_unique<gqe::logical::filter_relation>(std::move(input_relation),
                                                         std::move(subquery_relations),
                                                         std::move(condition),
                                                         std::move(projection_indices));
}

std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>
gqe::substrait_parser::parse_aggregate_function(
  substrait::AggregateFunction const& aggregate_function,
  std::vector<std::shared_ptr<gqe::logical::relation>>& subquery_relations) const
{
  auto function_name = get_function_name(aggregate_function.function_reference());
  int nargs          = aggregate_function.arguments_size();
  // GQE aggregations have no distinct mode. `MIN`, `MAX` and `ANY_VALUE` give the same result with
  // and without DISTINCT. Every other DISTINCT aggregate is rejected, because ignoring the
  // invocation would silently aggregate duplicates (for example `COUNT(DISTINCT x)` as
  // `COUNT(x)`). The gqe-cli planner rewrites DISTINCT aggregates into plain ones before it
  // produces Substrait (`rust/gqe-cli/src/distinct.rs`).
  if (aggregate_function.invocation() ==
        substrait::AggregateFunction::AGGREGATION_INVOCATION_DISTINCT &&
      function_name != "min" && function_name != "max" && function_name != "any_value") {
    throw std::invalid_argument("SubstraitParser cannot parse aggregate function \"" +
                                function_name + "\" with DISTINCT");
  }
  // GQE aggregations ignore the order of their input. Only `MIN`, `MAX` and `COUNT` give the same
  // result for every order; an ordered `ANY_VALUE` returns the first non-null value in that order,
  // and a floating-point `SUM` depends on it.
  if (aggregate_function.sorts_size() > 0 && function_name != "min" && function_name != "max" &&
      function_name != "count") {
    throw std::invalid_argument("SubstraitParser cannot parse aggregate function \"" +
                                function_name + "\" with an ordering");
  }
  // We use DataFusion aggregate function naming standard for producer/consumer compatibility.
  // The producer uses the lowercase version of `Expr::AggregateFunction::to_string` in the file
  // https://github.com/apache/arrow-datafusion/blob/main/datafusion/expr/src/aggregate_function.rs
  // If in the future, other producer is used, we can add more naming options.
  if (function_name == "count") {
    // Different Substrait producer encode `count(*)` differently. Cases encountered so far:
    // - DataFusion encodes `count(*)` as `count(1)` in Substrait plan
    // - Isthmus encodes `count(*)` as `count()` in Substrait plan
    // According to https://www.postgresql.org/docs/current/functions-aggregate.html,
    // `count("any")` "computes the number of input rows which the input value is not null."
    //
    // We can think of `SELECT COUNT(<expression>) FROM table_name` as
    // ```
    // SELECT COUNT(*)
    // FROM (
    //         SELECT <expression>
    //         FROM table
    //         WHERE <expression> IS NOT NULL
    //      )
    // ```
    // `count(*)` is often `nargs == 1` (e.g. DataFusion encodes it as `count(1)`). Use `COUNT_ALL`
    // for that and for any other non-null literal: SQL `COUNT(<non-null constant>)` matches row
    // count, same as `COUNT(*)`. Only `count(null)` must use `COUNT_VALID` (Substrait encodes the
    // argument as a null literal).

    if (nargs == 0) {
      // Zero argument implies COUNT_ALL. Use int64_t: expression visitors/eval (eval.cpp, etc.)
      // only specialize a fixed set of literal types, not e.g. uint32_t.
      return std::make_pair(cudf::aggregation::COUNT_ALL,
                            std::make_unique<gqe::literal_expression<int64_t>>(1));
    } else if (nargs == 1) {
      substrait::Expression const& arg0 = aggregate_function.arguments().Get(0).value();
      if (arg0.has_literal() && arg0.literal().literal_type_case() !=
                                  substrait::Expression_Literal::LiteralTypeCase::kNull) {
        return std::make_pair(cudf::aggregation::COUNT_ALL,
                              std::make_unique<gqe::literal_expression<int64_t>>(1));
      }
      auto arg_expr = parse_expression(arg0, subquery_relations);
      return std::make_pair(cudf::aggregation::COUNT_VALID, std::move(arg_expr));
    } else {
      throw std::invalid_argument(
        "SubstraitParser cannot parse aggregate function \"count\" with " + std::to_string(nargs) +
        " arguments. Must have 0 or 1 argument.");
    }
  } else if (nargs == 1) {  // Aggregate functions with strictly 1 argument
    cudf::aggregation::Kind agg_kind;
    if (function_name == "any_value") {
      // `ANY_VALUE(x)` returns one non-null value of `x` per group, or null if the group has none
      // (DuckDB and the Substrait `any_value` default). `MIN` returns such a value, ignores nulls
      // like every cuDF aggregation here, and runs on all group-by and reduce paths for strings,
      // decimals, dates and numbers. cuDF's `NTH_ELEMENT` with excluded nulls would need the
      // sort-based group-by and is not supported by the GQE aggregate operators.
      agg_kind = cudf::aggregation::MIN;
    } else if (function_name == "avg") {
      agg_kind = cudf::aggregation::MEAN;
    } else if (function_name == "max") {
      agg_kind = cudf::aggregation::MAX;
    } else if (function_name == "median") {
      agg_kind = cudf::aggregation::MEDIAN;
    } else if (function_name == "min") {
      agg_kind = cudf::aggregation::MIN;
    } else if (function_name == "stddev") {
      agg_kind = cudf::aggregation::STD;
    } else if (function_name == "sum") {
      agg_kind = cudf::aggregation::SUM;
    } else if (function_name == "variance") {
      agg_kind = cudf::aggregation::VARIANCE;
    } else {
      throw std::invalid_argument("SubstraitParser cannot parse aggregate function \"" +
                                  function_name + "\"");
    }
    return std::make_pair(
      agg_kind,
      parse_expression(aggregate_function.arguments().Get(0).value(), subquery_relations));
  } else {  // Aggregate functions with more than 1 arguments
    throw std::invalid_argument(
      "Aggregated function with more than 1 arguments is not yet supported. " +
      std::to_string(nargs) + " arguments were passed.");
  }
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_aggregate_relation(
  substrait::AggregateRel const& aggregate_relation) const
{
  // Parse input relation
  auto input_relation = parse_relation(aggregate_relation.input());

  // Parse aggregation key(s)
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
  std::vector<std::unique_ptr<expression>> keys;
  expression_input_scope const scope(*this, {input_relation.get()});
  if (aggregate_relation.groupings_size() > 1)
    throw std::invalid_argument("Does not support groupby with multiple keys");

  auto grouping            = aggregate_relation.groupings(0);
  auto groupingExpressions = aggregate_relation.grouping_expressions();
  for (const auto expression_reference : grouping.expression_references()) {
    auto key_expression = groupingExpressions.at(expression_reference);
    keys.push_back(parse_expression(key_expression, subquery_relations));
  }

  // Parse value expressions
  // Translate measures to pairs of function name and value expression
  std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<expression>>> measures;
  for (auto& measure : aggregate_relation.measures()) {
    if (measure.has_filter())
      throw std::invalid_argument("Aggregate measure with filter not supported");
    measures.push_back(parse_aggregate_function(measure.measure(), subquery_relations));
  }

  return std::make_unique<gqe::logical::aggregate_relation>(
    std::move(input_relation), std::move(subquery_relations), std::move(keys), std::move(measures));
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_fetch_relation(
  substrait::FetchRel const& fetch_relation) const
{
  auto input_relation = parse_relation(fetch_relation.input());

  // Helper to retrieve the integer value from an OFFSET or LIMIT expression, or nullopt for NULL
  auto fold_expression = [this](const substrait::Expression& expression) -> std::optional<int64_t> {
    auto subquery_relations      = std::vector<std::shared_ptr<gqe::logical::relation>>{};
    const auto parsed_expression = parse_expression(expression, subquery_relations);
    if (const auto integer_literal_expression =
          dynamic_cast<gqe::literal_expression<int64_t>*>(parsed_expression.get())) {
      if (integer_literal_expression->is_null()) { return std::nullopt; }
      return integer_literal_expression->value();
    }
    throw std::invalid_argument(
      "FetchRel.offset_expr/FetchRel.count_expr is only supported for literal expressions");
  };

  int64_t offset = 0;   // Unset is treated as 0
  int64_t count  = -1;  // Unset is treated as ALL
  switch (fetch_relation.offset_mode_case()) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    case substrait::FetchRel::kOffset: offset = fetch_relation.offset(); break;
#pragma GCC diagnostic pop
    case substrait::FetchRel::kOffsetExpr:
      // A NULL offset skips no rows (Substrait; DuckDB 1.5.6 `OFFSET CAST(NULL AS BIGINT)`).
      offset = fold_expression(fetch_relation.offset_expr()).value_or(0);
      break;
    case substrait::FetchRel::OFFSET_MODE_NOT_SET: break;  // Use default
  }
  switch (fetch_relation.count_mode_case()) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    case substrait::FetchRel::kCount: count = fetch_relation.count(); break;
#pragma GCC diagnostic pop
    case substrait::FetchRel::kCountExpr:
      // A NULL count is ALL (Substrait; DuckDB 1.5.6 `LIMIT CAST(NULL AS BIGINT)`).
      count = fold_expression(fetch_relation.count_expr()).value_or(-1);
      break;
    case substrait::FetchRel::COUNT_MODE_NOT_SET: break;  // Use default
  }
  return std::make_unique<gqe::logical::fetch_relation>(std::move(input_relation), offset, count);
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_sort_relation(
  substrait::SortRel const& sort_relation) const
{
  auto input_relation = parse_relation(sort_relation.input());

  std::vector<cudf::order> column_orders;
  std::vector<cudf::null_order> null_precedences;
  std::vector<std::unique_ptr<expression>> expressions;
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;

  const size_t num_sorts = sort_relation.sorts_size();
  column_orders.reserve(num_sorts);
  null_precedences.reserve(num_sorts);
  expressions.reserve(num_sorts);

  expression_input_scope const scope(*this, {input_relation.get()});
  parse_sorts(
    sort_relation.sorts(), expressions, column_orders, null_precedences, subquery_relations);
  // `parse_sorts` gives the SQL placement of NULLs (BEFORE: NULLS FIRST in the output). The sort
  // relation holds cuDF's null order (as the physical sort, merge sort and top-k pass it to cuDF),
  // which says whether a NULL compares below (BEFORE) or above (AFTER) every value; DESCENDING
  // reverses that comparison, so a descending key with NULLS FIRST is AFTER (Codex
  // review-gcf-f32 r1: DESC NULLS LAST sorted NULLs first). plan_window translates its
  // placements the same way.
  for (std::size_t i = 0; i < null_precedences.size(); ++i) {
    bool const nulls_first = null_precedences[i] == cudf::null_order::BEFORE;
    bool const descending  = column_orders[i] == cudf::order::DESCENDING;
    null_precedences[i] =
      nulls_first != descending ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
  }

  return std::make_unique<gqe::logical::sort_relation>(std::move(input_relation),
                                                       std::move(subquery_relations),
                                                       std::move(column_orders),
                                                       std::move(null_precedences),
                                                       std::move(expressions));
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_project_relation(
  substrait::ProjectRel const& project_relation) const
{
  // Extract `input` field from Substrait ProjectRel
  // Recursively parse input relation into logical relations
  auto input_relation = parse_relation(project_relation.input());

  std::vector<std::unique_ptr<gqe::expression>> output_expressions;
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
  for (auto& expression : project_relation.expressions()) {
    // If the expression is WindowFunction, turn into a Window relation before returning and
    // replace the window expression with a column reference in this Projection's expression list.
    // Otherwise, add expression to the Projection's expression list.
    // TODO: Handle window functions nested in other expressions.
    //       For example, if the Substrait plan contains an expression in the form of `f(window0,
    //       window1)`. To handle relation nested in expression, we can most likely use the same
    //       logic as subquery relations.
    expression_input_scope const scope(*this, {input_relation.get()});
    if (expression.has_window_function()) {
      input_relation = parse_window_function_expression(
        expression.window_function(), std::move(input_relation), subquery_relations);
      // Replace window function expression with column reference
      output_expressions.push_back(std::make_unique<gqe::column_reference_expression>(
        gqe::logical::data_types_of(*input_relation).size() - 1));
    } else {
      output_expressions.push_back(parse_expression(expression, subquery_relations));
    }
  }

  return std::make_unique<gqe::logical::project_relation>(
    std::move(input_relation), std::move(subquery_relations), std::move(output_expressions));
}

namespace {

// Helper function for calculating the number of columns in the join result
cudf::size_type num_columns_join_result(cudf::size_type num_columns_left,
                                        cudf::size_type num_columns_right,
                                        gqe::join_type_type join_type)
{
  if (join_type == gqe::join_type_type::inner || join_type == gqe::join_type_type::full ||
      join_type == gqe::join_type_type::left || join_type == gqe::join_type_type::single) {
    return num_columns_left + num_columns_right;
  } else if (join_type == gqe::join_type_type::left_semi ||
             join_type == gqe::join_type_type::left_anti) {
    return num_columns_left;
  } else {
    throw std::invalid_argument("substrait_parser: Unsupported join type");
  }
}

/**
 * @brief Append the constant join key of a keyless join to `input`.
 *
 * Returns a project that forwards every column of `input` and appends the non-null INT32 literal
 * 0 as its last column.
 */
std::unique_ptr<gqe::logical::relation> append_constant_join_key(
  std::unique_ptr<gqe::logical::relation> input)
{
  auto const num_columns = input->num_columns();
  std::vector<std::unique_ptr<gqe::expression>> output_expressions;
  output_expressions.reserve(static_cast<std::size_t>(num_columns) + 1);
  for (cudf::size_type column = 0; column < num_columns; ++column) {
    output_expressions.push_back(std::make_unique<gqe::column_reference_expression>(column));
  }
  output_expressions.push_back(std::make_unique<gqe::literal_expression<int32_t>>(0));
  return std::make_unique<gqe::logical::project_relation>(
    std::move(input),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(output_expressions));
}

}  // namespace

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_join_relation(
  substrait::JoinRel const& join_relation) const
{
  // Parse children relations
  auto left_relation  = parse_relation(join_relation.left());
  auto right_relation = parse_relation(join_relation.right());

  // Parse the join relation for the join type
  join_type_type join_type;
  switch (join_relation.type()) {
    case substrait::JoinRel_JoinType::JoinRel_JoinType_JOIN_TYPE_INNER:
      join_type = join_type_type::inner;
      break;
    case substrait::JoinRel_JoinType::JoinRel_JoinType_JOIN_TYPE_OUTER:
      join_type = join_type_type::full;
      break;
    case substrait::JoinRel_JoinType::JoinRel_JoinType_JOIN_TYPE_LEFT:
      join_type = join_type_type::left;
      break;
    case substrait::JoinRel_JoinType::JoinRel_JoinType_JOIN_TYPE_LEFT_SINGLE:
      join_type = join_type_type::single;
      break;
    case substrait::JoinRel_JoinType::JoinRel_JoinType_JOIN_TYPE_LEFT_SEMI:
      join_type = join_type_type::left_semi;
      break;
    case substrait::JoinRel_JoinType::JoinRel_JoinType_JOIN_TYPE_LEFT_ANTI:
      join_type = join_type_type::left_anti;
      break;
    default:
      throw std::invalid_argument("SubstraitParser: unsupported join type " +
                                  std::to_string(join_relation.type()));
  }

  // Parse equi-join expression if exsits
  std::unique_ptr<gqe::expression> join_condition;
  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
  // The condition and the post-join filter reference the left columns, then the right columns.
  expression_input_scope const scope(*this, {left_relation.get(), right_relation.get()});
  // The Substrait output columns of the join: all columns of both inputs (left only for semi and
  // anti joins).
  auto const num_output_columns =
    num_columns_join_result(left_relation->num_columns(), right_relation->num_columns(), join_type);
  std::vector<cudf::size_type> projection_indices(num_output_columns);
  std::iota(projection_indices.begin(), projection_indices.end(), 0);
  if (join_relation.has_expression()) {
    join_condition = parse_expression(join_relation.expression(), subquery_relations);
  } else {
    // A JoinRel without an expression (a cross join, `ON TRUE`, an uncorrelated scalar subquery
    // or EXISTS) joins every left row with every right row. GQE executes it as an equi-join on a
    // constant key: each input gets the INT32 literal 0 as an extra last column, the condition is
    // `left_key = right_key`, and the projection drops both keys. Inner, left, left-semi and
    // left-anti joins then keep their SQL meaning (a left row of a left join is padded with NULLs
    // only if the right input is empty; a semi or anti join tests whether it is empty). All keys
    // of the build input are equal, so the join does output-sized work (KNOWN-GQE-LIMITS).
    auto const num_left_columns  = left_relation->num_columns();
    auto const num_right_columns = right_relation->num_columns();
    left_relation                = append_constant_join_key(std::move(left_relation));
    right_relation               = append_constant_join_key(std::move(right_relation));
    join_condition               = std::make_unique<gqe::equal_expression>(
      std::make_shared<gqe::column_reference_expression>(num_left_columns),
      std::make_shared<gqe::column_reference_expression>(num_left_columns + 1 + num_right_columns));
    // Skip the left key in the joined layout `left, left key, right, right key`.
    for (auto& index : projection_indices) {
      if (index >= num_left_columns) { ++index; }
    }
  }
  // Construct join relation
  auto join = std::make_unique<gqe::logical::join_relation>(std::move(left_relation),
                                                            std::move(right_relation),
                                                            std::move(subquery_relations),
                                                            std::move(join_condition),
                                                            join_type,
                                                            std::move(projection_indices));
  // Wrap `join` in a filter relation if `post_join_filter` is not empty
  // As of Datafusion version 27.0.0 and Substrait version 0.31.0, there is no projection pushdown
  // field in join relations. Thus, the input column indices of the join relation and
  // `post_join_filter` correspond to the same list of fields. Note: Once projection pushdown
  // (from parent relation) is implemented, the field indices used in `post_join_filter`
  //       will need to reflect the changes
  if (join_relation.has_post_join_filter()) {
    auto join_filter = parse_expression(join_relation.post_join_filter(), subquery_relations);
    std::vector<cudf::size_type> filter_projection_indices(num_output_columns);
    std::iota(filter_projection_indices.begin(), filter_projection_indices.end(), 0);
    return std::make_unique<gqe::logical::filter_relation>(std::move(join),
                                                           std::move(subquery_relations),
                                                           std::move(join_filter),
                                                           std::move(filter_projection_indices));
  }

  return join;
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_read_relation(
  substrait::ReadRel const& read_relation) const
{
  if (read_relation.read_type_case() == substrait::ReadRel::ReadTypeCase::kVirtualTable) {
    return parse_virtual_table(read_relation);
  }
  if (read_relation.read_type_case() != substrait::ReadRel::ReadTypeCase::kNamedTable)
    throw std::invalid_argument("Only named table is supported for read relation");

  std::vector<size_t> projection_indices;

  if (read_relation.has_projection()) {
    if (!read_relation.projection().has_select())
      throw std::invalid_argument("Read relation projection requires select field");
    auto select                  = read_relation.projection().select();
    auto const base_column_count = read_relation.base_schema().names_size();
    for (substrait::Expression_MaskExpression_StructItem struct_item : select.struct_items()) {
      if (struct_item.has_child())
        throw std::invalid_argument("Mask expression struct item with child is not supported");
      if (struct_item.field() < 0 || struct_item.field() >= base_column_count)
        throw std::invalid_argument(
          std::format("ReadRel: projection field {} out of range (base schema has {} columns)",
                      struct_item.field(),
                      base_column_count));
      projection_indices.push_back(struct_item.field());
    }
  } else {
    projection_indices.resize(read_relation.base_schema().names().size());
    std::iota(projection_indices.begin(), projection_indices.end(), 0);
  }

  auto named_table = read_relation.named_table();
  assert(named_table.names_size() == 1);
  const std::string table_name = named_table.names(0);

  std::vector<std::shared_ptr<gqe::logical::relation>> subquery_relations;
  std::unique_ptr<expression> partial_filter;
  if (read_relation.has_filter()) {
    // The filter references the base schema. Only the columns that a typed expression references
    // are looked up in the catalog (a base schema may name columns that the catalog lacks, e.g.
    // l_comment of the TPC-H test catalog); the others stay EMPTY, base-schema ordinals kept.
    auto const& names = read_relation.base_schema().names();
    expression_input_scope const scope(
      *this, [this, &names, &table_name](gqe::expression const& expression) {
        std::vector<std::size_t> columns;
        referenced_columns(expression, static_cast<std::size_t>(names.size()), columns);
        std::vector<cudf::data_type> types(static_cast<std::size_t>(names.size()));
        for (auto const column : columns) {
          types[column] = _catalog->column_type(table_name, names.at(static_cast<int>(column)));
        }
        return types;
      });
    partial_filter = parse_expression(read_relation.filter(), subquery_relations);
  }

  std::vector<std::string> column_names;
  std::vector<cudf::data_type> column_types;

  for (auto col_idx : projection_indices) {
    auto column_name = read_relation.base_schema().names()[col_idx];
    column_names.push_back(column_name);
    column_types.push_back(_catalog->column_type(table_name, column_name));
  }

  return std::make_unique<gqe::logical::read_relation>(std::move(subquery_relations),
                                                       std::move(column_names),
                                                       std::move(column_types),
                                                       std::move(table_name),
                                                       std::move(partial_filter));
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_virtual_table(
  substrait::ReadRel const& read_relation) const
{
  if (read_relation.has_filter() || read_relation.has_best_effort_filter() ||
      read_relation.has_projection()) {
    throw std::invalid_argument(
      "SubstraitParser supports a VirtualTable read only without a filter or projection");
  }
  auto const& table = read_relation.virtual_table();
  auto const& types = read_relation.base_schema().struct_().types();
  // The rows: literal structs (`values`, deprecated) or structs of literal expressions.
  std::vector<std::vector<substrait::Expression_Literal const*>> rows;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  for (auto const& row : table.values()) {
    auto& fields = rows.emplace_back();
    for (auto const& field : row.fields()) {
      fields.push_back(&field);
    }
  }
#pragma GCC diagnostic pop
  for (auto const& row : table.expressions()) {
    auto& fields = rows.emplace_back();
    for (auto const& field : row.fields()) {
      if (!field.has_literal()) {
        throw std::invalid_argument(
          "SubstraitParser supports a VirtualTable only with literal values");
      }
      fields.push_back(&field.literal());
    }
  }
  if (rows.empty()) {
    throw std::invalid_argument("SubstraitParser does not support a VirtualTable without rows");
  }
  if (rows.size() > static_cast<std::size_t>(max_virtual_table_rows)) {
    throw std::invalid_argument(
      std::format("GQE plans a VirtualTable (VALUES or a FROM-less SELECT) of at most {} rows, "
                  "not {}",
                  max_virtual_table_rows,
                  rows.size()));
  }
  if (!_one_row_handler) {
    throw std::invalid_argument("A VirtualTable read needs the node manager's one-row handler");
  }
  std::vector<cudf::data_type> column_types;
  for (auto const& type : types) {
    column_types.push_back(substrait_to_cudf_type_for_expression(type, *_optimization_parameters));
  }
  // One row each: a projection of the literals over a relation of one row. A row without fields
  // (DataFusion's one-row EmptyRelation) is a projection without columns that keeps the row.
  std::unique_ptr<gqe::logical::relation> result;
  for (auto const& row : rows) {
    if (row.size() != column_types.size()) {
      throw std::invalid_argument(std::format(
        "A VirtualTable row has {} values for {} columns", row.size(), column_types.size()));
    }
    std::vector<std::unique_ptr<gqe::expression>> values;
    for (std::size_t i = 0; i < row.size(); ++i) {
      auto value       = parse_literal_expression(*row[i]);
      auto const typed = value->data_type(std::vector<cudf::data_type>{});
      if (typed != column_types[i]) {
        throw std::invalid_argument(
          std::format("A VirtualTable literal of column {} has type {} where the schema has {}",
                      i,
                      static_cast<int>(typed.id()),
                      static_cast<int>(column_types[i].id())));
      }
      values.push_back(std::move(value));
    }
    std::unique_ptr<gqe::logical::relation> one_row;
    {
      // H2 item 1: foreign code called from the parse runs without the parse types memo.
      gqe::logical::data_types_memo_suspension const types_memo_paused;
      one_row = _one_row_handler();
    }
    std::unique_ptr<gqe::logical::relation> one = std::make_unique<gqe::logical::project_relation>(
      std::move(one_row),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::move(values));
    result = result == nullptr
               ? std::move(one)
               : std::make_unique<gqe::logical::set_relation>(
                   std::move(result), std::move(one), gqe::logical::set_relation::set_union_all);
  }
  return result;
}

std::unique_ptr<gqe::logical::relation> gqe::substrait_parser::parse_set_relation(
  substrait::SetRel const& set_relation) const
{
  assert(set_relation.inputs_size() > 1);
  // Parse inputs
  std::vector<std::unique_ptr<gqe::logical::relation>> inputs;
  inputs.reserve(set_relation.inputs_size());
  std::transform(set_relation.inputs().begin(),
                 set_relation.inputs().end(),
                 std::back_inserter(inputs),
                 // CP5a: by reference, so that every relation parsed has its address in the
                 // plan (recursive_invariance memoizes by address).
                 [this](substrait::Rel const& input) { return parse_relation(input); });
  // Parse set operation
  gqe::logical::set_relation::set_operator_type op;
  switch (set_relation.op()) {
    case substrait::SetRel::SetOp::SetRel_SetOp_SET_OP_INTERSECTION_PRIMARY:
      op = gqe::logical::set_relation::set_intersect;
      break;
    case substrait::SetRel::SetOp::SetRel_SetOp_SET_OP_UNION_ALL:
      op = gqe::logical::set_relation::set_union_all;
      break;
    case substrait::SetRel::SetOp::SetRel_SetOp_SET_OP_UNION_DISTINCT:
      op = gqe::logical::set_relation::set_union;
      break;
    case substrait::SetRel::SetOp::SetRel_SetOp_SET_OP_MINUS_PRIMARY:
      op = gqe::logical::set_relation::set_minus;
      break;
    default:
      throw std::invalid_argument("Set operation not supported: " +
                                  substrait::SetRel_SetOp_Name(set_relation.op()));
  }
  // Turn op and list of inputs into (nested) set relation
  auto set = std::move(inputs[0]);
  for (std::size_t input_idx = 1; input_idx < inputs.size(); input_idx++) {
    set = std::make_unique<gqe::logical::set_relation>(
      std::move(set), std::move(inputs[input_idx]), op);
  }
  return set;
}

namespace {

struct decoded_extension {
  std::vector<std::vector<std::size_t>> unique_keys;
  gqe::storage_kind::type storage = gqe::storage_kind::shared_segment_memory{};
};

// Parse a page_kind string into gqe::page_kind::type.
// Throws std::invalid_argument for unrecognised values.
gqe::page_kind::type parse_page_kind(std::string const& s)
{
  auto const lower = gqe::utility::to_lower(s);
  if (lower == "system_default") return gqe::page_kind::system_default;
  if (lower == "small") return gqe::page_kind::small;
  if (lower == "transparent_huge") return gqe::page_kind::transparent_huge;
  if (lower == "huge2mb") return gqe::page_kind::huge2mb;
  if (lower == "huge1gb") return gqe::page_kind::huge1gb;
  throw std::invalid_argument(
    std::format("WITH: unknown page_kind '{}'. Valid values: system_default, small, "
                "transparent_huge, huge2mb, huge1gb",
                s));
}

// Parse the typed storage_options map from a WITH (...) clause into a concrete
// storage_kind::type variant.  Validates that:
//   - "storage_kind" names a known variant
//   - no unrecognised keys appear alongside the chosen variant
//
// When an optional per-variant parameter is omitted, the variant's default constructor is used.
//
// Defaults to shared_segment_memory when the map is empty or has no "storage_kind" key.
gqe::storage_kind::type parse_storage_kind(
  google::protobuf::Map<std::string, gqe::proto::StorageOptionValue> const& opts)
{
  // Extract a string from a typed option value.
  auto get_string = [](gqe::proto::StorageOptionValue const& v,
                       std::string_view key) -> std::string {
    switch (v.value_case()) {
      case gqe::proto::StorageOptionValue::kStringVal: return v.string_val();
      case gqe::proto::StorageOptionValue::kIntVal: return std::to_string(v.int_val());
      default: throw std::invalid_argument(std::format("WITH: '{}' must be a string value", key));
    }
  };

  // Extract a non-negative integer that fits in int from a typed option value.
  // Only IntVal is accepted; quoted-integer SQL syntax (e.g. device_id = '3') is rejected
  // with a message pointing the user at the unquoted form.
  auto get_non_negative_int = [](gqe::proto::StorageOptionValue const& v,
                                 std::string_view key) -> int {
    switch (v.value_case()) {
      case gqe::proto::StorageOptionValue::kIntVal:
        return gqe::utility::checked_cast<int>(v.int_val(), std::format("WITH: '{}'", key), 0);
      case gqe::proto::StorageOptionValue::kStringVal:
        throw std::invalid_argument(std::format(
          "WITH: '{}' must be an unquoted integer (e.g. {} = 3, not {} = '3')", key, key, key));
      default: throw std::invalid_argument(std::format("WITH: '{}' must be an integer value", key));
    }
  };

  // Extract a cpu_set from a typed option value; only IntListVal (ARRAY[...]) is accepted.
  auto get_cpu_set = [](gqe::proto::StorageOptionValue const& v,
                        std::string_view key) -> gqe::cpu_set {
    if (v.value_case() != gqe::proto::StorageOptionValue::kIntListVal)
      throw std::invalid_argument(
        std::format("WITH: '{}' must be an integer list, e.g. ARRAY[0, 1]", key));
    gqe::cpu_set result;
    for (int64_t id : v.int_list_val().values()) {
      result.add(gqe::utility::checked_cast<int>(id, std::format("WITH: '{}'", key), 0));
    }
    return result;
  };

  auto const kind_it     = opts.find("storage_kind");
  std::string const kind = (kind_it != opts.end())
                             ? gqe::utility::to_lower(get_string(kind_it->second, "storage_kind"))
                             : "shared_segment_memory";

  // Validate that every key other than "storage_kind" belongs to `allowed`.
  auto check_extra_keys = [&](std::initializer_list<std::string_view> allowed) {
    for (auto const& [k, v] : opts) {
      if (k == "storage_kind") continue;
      bool found = false;
      for (auto a : allowed)
        if (k == a) {
          found = true;
          break;
        }
      if (!found)
        throw std::invalid_argument(
          std::format("WITH: option '{}' is not valid for storage_kind '{}'", k, kind));
    }
  };

  if (kind == "shared_segment_memory") {
    check_extra_keys({});
    return gqe::storage_kind::shared_segment_memory{};
  }
  if (kind == "system_memory") {
    check_extra_keys({});
    return gqe::storage_kind::system_memory{};
  }
  if (kind == "pinned_memory") {
    check_extra_keys({});
    return gqe::storage_kind::pinned_memory{};
  }
  if (kind == "managed_memory") {
    check_extra_keys({});
    return gqe::storage_kind::managed_memory{};
  }
  if (kind == "device_memory") {
    check_extra_keys({"device_id"});
    if (auto it = opts.find("device_id"); it != opts.end()) {
      return gqe::storage_kind::device_memory{
        rmm::cuda_device_id{get_non_negative_int(it->second, "device_id")}};
    }
    // device_id omitted: default-construct, which selects the current CUDA device.
    return gqe::storage_kind::device_memory{};
  }
  if (kind == "numa_pool_memory") {
    check_extra_keys({"numa_node_id"});
    if (auto it = opts.find("numa_node_id"); it != opts.end()) {
      return gqe::storage_kind::numa_pool_memory{get_non_negative_int(it->second, "numa_node_id")};
    }
    // numa_node_id omitted: use the constructor that auto-selects based on the current
    // CUDA device's memory affinity.
    return gqe::storage_kind::numa_pool_memory{};
  }
  if (kind == "shared_numa_pool_memory") {
    check_extra_keys({"numa_node_id"});
    if (auto it = opts.find("numa_node_id"); it != opts.end()) {
      return gqe::storage_kind::shared_numa_pool_memory{
        get_non_negative_int(it->second, "numa_node_id")};
    }
    // numa_node_id omitted: use the constructor that auto-selects based on the current
    // CUDA device's memory affinity.
    return gqe::storage_kind::shared_numa_pool_memory{};
  }
  if (kind == "numa_memory" || kind == "numa_pinned_memory") {
    check_extra_keys({"numa_node_set", "page_kind"});

    gqe::page_kind::type pk = gqe::page_kind::system_default;
    if (auto pk_it = opts.find("page_kind"); pk_it != opts.end())
      pk = parse_page_kind(get_string(pk_it->second, "page_kind"));

    if (auto ns_it = opts.find("numa_node_set"); ns_it != opts.end()) {
      gqe::cpu_set node_set = get_cpu_set(ns_it->second, "numa_node_set");
      if (kind == "numa_memory") return gqe::storage_kind::numa_memory{node_set, pk};
      return gqe::storage_kind::numa_pinned_memory{node_set, pk};
    }
    // numa_node_set omitted: use the constructor that auto-selects based on the current
    // CUDA device's memory affinity.
    if (kind == "numa_memory") return gqe::storage_kind::numa_memory{pk};
    return gqe::storage_kind::numa_pinned_memory{pk};
  }
  if (kind == "parquet_file") {
    check_extra_keys({"location"});
    auto it = opts.find("location");
    if (it == opts.end())
      throw std::invalid_argument(
        "storage_kind 'parquet_file' requires a 'location' "
        "(set via CREATE EXTERNAL TABLE ... LOCATION '...')");
    // A directory that the server recursively scans for the .parquet files under it.
    auto location = get_string(it->second, "location");
    return gqe::storage_kind::parquet_file{gqe::utility::get_parquet_files(std::move(location))};
  }

  throw std::invalid_argument(
    std::format("WITH: unknown storage_kind '{}'. Valid values: shared_segment_memory, "
                "system_memory, pinned_memory, managed_memory, device_memory, numa_pool_memory, "
                "shared_numa_pool_memory, numa_memory, numa_pinned_memory, parquet_file",
                kind));
}

// Decode the gqe.proto.CreateTableExtension from a google.protobuf.Any enhancement
// field. Returns decoded unique-key column-index lists and the resolved storage_kind.
// Returns defaults when the type_url doesn't match or the payload can't be parsed.
//
// Throws std::invalid_argument when the extension IS a CreateTableExtension, parses
// successfully, but contains a malformed UNIQUE/PRIMARY KEY (empty column_indices
// or an out-of-range index).
decoded_extension decode_create_table_extension(google::protobuf::Any const& any,
                                                std::size_t num_columns)
{
  constexpr std::string_view type_url = "type.googleapis.com/gqe.proto.CreateTableExtension";
  if (any.type_url() != type_url) return {};

  gqe::proto::CreateTableExtension ext;
  if (!ext.ParseFromString(any.value())) return {};

  decoded_extension result;

  result.unique_keys.reserve(ext.unique_keys_size());
  for (auto const& key : ext.unique_keys()) {
    if (key.column_indices_size() == 0) {
      throw std::invalid_argument(
        "DdlRel: CreateTableExtension contains a unique key with no column indices");
    }
    std::vector<std::size_t> key_indices;
    key_indices.reserve(key.column_indices_size());
    for (auto idx : key.column_indices()) {
      if (idx >= num_columns) {
        throw std::invalid_argument(
          std::format("DdlRel: CreateTableExtension unique-key column index {} out of range "
                      "(table has {} columns)",
                      idx,
                      num_columns));
      }
      key_indices.push_back(static_cast<std::size_t>(idx));
    }
    result.unique_keys.push_back(std::move(key_indices));
  }

  result.storage = parse_storage_kind(ext.storage_options());

  return result;
}

/**
 * @brief The cuDF type of a table column (CREATE TABLE or COPY schema) of `substrait_type`.
 *
 * Timestamps are expression and cast result types only. Loading a Parquet column into a timestamp
 * column converts it with an unchecked `cudf::cast`, so DATE '2500-01-01' would wrap to 1915-06-14
 * as nanoseconds. A timestamp column is rejected, as before timestamps were supported at all.
 */
cudf::data_type substrait_to_cudf_column_type(substrait::Type const& substrait_type,
                                              gqe::optimization_parameters const& opt_params)
{
  if (substrait_type.kind_case() == substrait::Type::kPrecisionTimestamp) {
    throw std::invalid_argument(
      "SubstraitParser cannot create a table column of type precision_timestamp(" +
      std::to_string(substrait_type.precision_timestamp().precision()) +
      "): timestamps are supported only as expression results");
  }
  return substrait_to_cudf_type(substrait_type, opt_params);
}

}  // namespace

gqe::ddl_command gqe::substrait_parser::parse_ddl_command(substrait::DdlRel const& ddl) const
{
  ddl_command cmd;

  // Extract table name
  if (!ddl.has_named_object())
    throw std::invalid_argument("DdlRel: only named_object write_type is supported");
  auto const& names = ddl.named_object().names();
  if (names.empty()) throw std::invalid_argument("DdlRel: named_object has no names");
  cmd.table_name = names[0];

  // Map operation
  switch (ddl.op()) {
    case substrait::DdlRel::DDL_OP_CREATE: cmd.op = ddl_command::operation::create_table; break;
    case substrait::DdlRel::DDL_OP_CREATE_OR_REPLACE:
      cmd.op = ddl_command::operation::create_or_replace_table;
      break;
    case substrait::DdlRel::DDL_OP_DROP: cmd.op = ddl_command::operation::drop_table; break;
    case substrait::DdlRel::DDL_OP_DROP_IF_EXIST:
      cmd.op = ddl_command::operation::drop_table_if_exists;
      break;
    default:
      throw std::invalid_argument(
        std::format("DdlRel: unsupported DDL operation {}", std::to_string(ddl.op())));
  }

  // For CREATE / CREATE OR REPLACE, parse table schema
  if ((cmd.op == ddl_command::operation::create_table ||
       cmd.op == ddl_command::operation::create_or_replace_table) &&
      ddl.has_table_schema()) {
    auto const& named_struct = ddl.table_schema();
    auto const& struct_type  = named_struct.struct_();
    for (int i = 0; i < named_struct.names_size(); ++i) {
      cmd.column_names.push_back(named_struct.names(i));
      cmd.column_types.push_back(
        substrait_to_cudf_column_type(struct_type.types(i), *_optimization_parameters));
    }

    // Decode GQE DDL extension carrying UNIQUE / PRIMARY KEY and storage_options (if present).
    if (ddl.has_advanced_extension() && ddl.advanced_extension().has_enhancement()) {
      auto ext        = decode_create_table_extension(ddl.advanced_extension().enhancement(),
                                               cmd.column_names.size());
      cmd.unique_keys = std::move(ext.unique_keys);
      cmd.storage     = ext.storage;
    }
  }

  return cmd;
}

gqe::write_command gqe::substrait_parser::parse_write_command(
  substrait::WriteRel const& write) const
{
  write_command cmd;

  // Extract table name
  if (!write.has_named_table())
    throw std::invalid_argument("WriteRel: only named_table write_type is supported");
  auto const& names = write.named_table().names();
  if (names.empty()) throw std::invalid_argument("WriteRel: named_table has no names");
  cmd.table_name = names[0];

  // Extract file path from the input ReadRel's LocalFiles
  if (!write.has_input() || !write.input().has_read())
    throw std::invalid_argument("WriteRel: expected input ReadRel");
  auto const& read_rel = write.input().read();
  if (!read_rel.has_local_files() || read_rel.local_files().items_size() == 0)
    throw std::invalid_argument("WriteRel: expected LocalFiles in input ReadRel");
  auto const& file_item = read_rel.local_files().items(0);
  cmd.file_path         = file_item.uri_path();

  // Validate file format is parquet
  if (!file_item.has_parquet())
    throw std::invalid_argument(
      std::format("WriteRel: only parquet format is supported, got file_format_case={}",
                  std::to_string(file_item.file_format_case())));

  // Parse table schema
  if (write.has_table_schema()) {
    auto const& named_struct = write.table_schema();
    auto const& struct_type  = named_struct.struct_();
    for (int i = 0; i < named_struct.names_size(); ++i) {
      cmd.column_names.push_back(named_struct.names(i));
      cmd.column_types.push_back(
        substrait_to_cudf_column_type(struct_type.types(i), *_optimization_parameters));
    }
  }

  return cmd;
}
