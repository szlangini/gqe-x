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

#include <gqe/utility/cudf_to_arrow.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/lists_column_view.hpp>

#include <arrow/array/util.h>
#include <arrow/c/bridge.h>
#include <arrow/table.h>

#include <algorithm>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// Whether @p column is or holds a STRUCT column.
bool holds_struct(cudf::column_view const& column)
{
  if (column.type().id() == cudf::type_id::STRUCT) { return true; }
  return std::any_of(column.child_begin(), column.child_end(), [](cudf::column_view const& child) {
    return holds_struct(child);
  });
}

/**
 * @brief The cuDF metadata of @p column named @p name. `cudf::to_arrow_schema` needs one entry
 * per child of a STRUCT column (and fails without), and takes a LIST's element name from its
 * children's metadata or else "element". Children are named only where a STRUCT needs them: a
 * STRUCT's children by their index, the elements of a LIST holding a STRUCT "element", so the
 * schemas of columns without a STRUCT are unchanged.
 */
cudf::column_metadata nested_metadata(std::string name, cudf::column_view const& column)
{
  cudf::column_metadata metadata(std::move(name));
  if (!holds_struct(column)) { return metadata; }
  if (column.type().id() == cudf::type_id::STRUCT) {
    for (cudf::size_type i = 0; i < column.num_children(); ++i) {
      metadata.children_meta.push_back(nested_metadata(std::to_string(i), column.child(i)));
    }
  } else if (column.type().id() == cudf::type_id::LIST) {
    metadata.children_meta.emplace_back("offsets");
    metadata.children_meta.push_back(
      nested_metadata("element", column.child(cudf::lists_column_view::child_column_index)));
  }
  return metadata;
}

/// The metadata of @p table's columns, named @p column_names.
std::vector<cudf::column_metadata> table_metadata(cudf::table_view const& table,
                                                  std::span<std::string const> column_names)
{
  std::vector<cudf::column_metadata> metadata;
  metadata.reserve(column_names.size());
  for (std::size_t i = 0; i < column_names.size(); ++i) {
    metadata.push_back(i < static_cast<std::size_t>(table.num_columns())
                         ? nested_metadata(column_names[i], table.column(i))
                         : cudf::column_metadata(column_names[i]));
  }
  return metadata;
}

std::shared_ptr<arrow::Schema> cudf_schema_to_arrow(cudf::table_view table,
                                                    std::span<std::string const> column_names)
{
  auto const metadata = table_metadata(table, column_names);

  auto arrow_schema = cudf::to_arrow_schema(
    table, cudf::host_span<cudf::column_metadata const>{metadata.data(), metadata.size()});
  return arrow::ImportSchema(arrow_schema.get()).ValueOrDie();
}

}  // namespace

namespace gqe::utility {

std::shared_ptr<arrow::Schema> build_arrow_schema(std::vector<std::string> const& column_names,
                                                  std::vector<cudf::data_type> const& column_types)
{
  // GQE internally represents Decimal columns as FLOAT64. Map them back to
  // Decimal128 so that Flight SQL clients see the original type and perform
  // exact decimal arithmetic when planning queries. Without this, DataFusion
  // on the client does float64 arithmetic (e.g., 0.06 + 0.01 = 0.06999...)
  // instead of exact decimal arithmetic, which causes TPC-H Q6 and Q15 to
  // return wrong results.
  // TODO: Remove this workaround once GQE has native decimal support.
  arrow::FieldVector fields;
  fields.reserve(column_names.size());
  for (std::size_t i = 0; i < column_names.size(); ++i) {
    auto const& name = column_names[i];
    auto const& type = column_types[i];
    if (type.id() == cudf::type_id::FLOAT64) {
      fields.push_back(arrow::field(name, arrow::decimal128(15, 2)));
    } else {
      cudf::column_view col(type, 0, nullptr, nullptr, 0);
      auto one_col_schema = cudf_schema_to_arrow(cudf::table_view{{col}}, {&name, 1});
      auto col_field      = one_col_schema->field(0);
      // Substrait has one decimal type, so clients decode every one as 128-bit.
      // cudf exports the narrow form, which those clients cannot encode.
      if (auto const* dec = dynamic_cast<arrow::DecimalType const*>(col_field->type().get());
          dec != nullptr && dec->precision() <= arrow::Decimal128Type::kMaxPrecision) {
        col_field = arrow::field(name, arrow::decimal128(dec->precision(), dec->scale()));
      }
      // cudf derives the flag from a column's null count, so an empty column says NOT NULL.
      // A catalog column can hold NULLs, and a client that trusts NOT NULL removes
      // `IS NOT NULL` filters and joins keys with plain equality.
      fields.push_back(col_field->WithNullable(true));
    }
  }
  return arrow::schema(std::move(fields));
}

std::vector<std::shared_ptr<arrow::RecordBatch>> with_common_nullability(
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches)
{
  if (batches.size() < 2) { return batches; }
  auto const& first = batches.front()->schema();
  std::vector<bool> nullable(static_cast<std::size_t>(first->num_fields()));
  bool same = true;
  for (auto const& batch : batches) {
    auto const& schema = batch->schema();
    if (schema->Equals(*first, /*check_metadata=*/false)) {
      for (int i = 0; i < first->num_fields(); ++i) {
        nullable[i] = nullable[i] || first->field(i)->nullable();
      }
      continue;
    }
    same = false;
    if (schema->num_fields() != first->num_fields()) { return batches; }
    for (int i = 0; i < first->num_fields(); ++i) {
      auto const& field = schema->field(i);
      if (field->name() != first->field(i)->name() ||
          !field->type()->Equals(*first->field(i)->type())) {
        return batches;
      }
      nullable[i] = nullable[i] || field->nullable();
    }
  }
  if (same) { return batches; }

  arrow::FieldVector fields;
  fields.reserve(nullable.size());
  for (int i = 0; i < first->num_fields(); ++i) {
    fields.push_back(first->field(i)->WithNullable(nullable[i]));
  }
  auto const common = arrow::schema(std::move(fields), first->metadata());
  for (auto& batch : batches) {
    if (!batch->schema()->Equals(*common, /*check_metadata=*/false)) {
      batch = arrow::RecordBatch::Make(common, batch->num_rows(), batch->columns());
    }
  }
  return batches;
}

std::shared_ptr<arrow::RecordBatch> cudf_table_to_arrow(std::span<cudf::table_view const> views,
                                                        std::span<std::string const> column_names,
                                                        cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr)
{
  if (views.empty()) { throw std::runtime_error("No table views provided for Arrow conversion"); }

  auto num_columns = views[0].num_columns();
  std::vector<std::string> default_names;
  if (column_names.empty()) {
    for (cudf::size_type i = 0; i < num_columns; ++i) {
      default_names.push_back(std::to_string(i));
    }
    column_names = default_names;
  }
  // The views share one schema, so the first view's column types name every view's children.
  auto const metadata = table_metadata(views[0], column_names);

  auto metadata_span =
    cudf::host_span<cudf::column_metadata const>(metadata.data(), metadata.size());

  // Convert each partition to an Arrow RecordBatch via the C Data Interface
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  batches.reserve(views.size());
  for (auto const& view : views) {
    auto c_schema      = cudf::to_arrow_schema(view, metadata_span);
    auto schema_result = arrow::ImportSchema(c_schema.get());
    if (!schema_result.ok()) {
      throw std::runtime_error(
        std::format("Failed to import Arrow schema: {}", schema_result.status().ToString()));
    }
    auto schema = schema_result.ValueOrDie();

    auto c_device_array = cudf::to_arrow_host(view, stream, mr);

    auto batch_result = arrow::ImportRecordBatch(&c_device_array->array, schema);
    if (!batch_result.ok()) {
      throw std::runtime_error(
        std::format("Failed to import Arrow RecordBatch: {}", batch_result.status().ToString()));
    }
    batches.push_back(batch_result.ValueOrDie());
  }

  // Concatenate all partitions into a single RecordBatch. Partitions can differ in null-mask
  // presence, hence in the nullable flags (Codex F15 r2).
  batches           = with_common_nullability(std::move(batches));
  auto table_result = arrow::Table::FromRecordBatches(batches);
  if (!table_result.ok()) {
    throw std::runtime_error(
      std::format("Failed to create Arrow Table: {}", table_result.status().ToString()));
  }

  auto table = table_result.ValueOrDie();

  // One chunk per view: a TableBatchReader yields one batch per chunk, so the table is combined
  // first (Codex F15 r1: only the first view's rows were returned when there were several).
  auto combined_result = table->CombineChunks();
  if (!combined_result.ok()) {
    throw std::runtime_error(
      std::format("Failed to combine Arrow chunks: {}", combined_result.status().ToString()));
  }
  auto const combined = combined_result.ValueOrDie();

  arrow::TableBatchReader reader(*combined);
  std::shared_ptr<arrow::RecordBatch> batch;
  auto read_status = reader.ReadNext(&batch);
  if (!read_status.ok()) {
    throw std::runtime_error(
      std::format("Failed to read Arrow RecordBatch: {}", read_status.ToString()));
  }

  // ReadNext returns null at end-of-stream (e.g. 0-row table).
  if (!batch) { batch = arrow::RecordBatch::MakeEmpty(table->schema()).ValueOrDie(); }
  if (batch->num_rows() != table->num_rows()) {
    throw std::runtime_error(std::format(
      "Arrow conversion returned {} of {} result rows", batch->num_rows(), table->num_rows()));
  }

  return batch;
}

}  // namespace gqe::utility
