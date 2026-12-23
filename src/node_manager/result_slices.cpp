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

#include <gqe/node_manager/result_slices.hpp>

#include <gqe/utility/cudf_to_arrow.hpp>

#include <arrow/record_batch.h>
#include <arrow/type.h>
#include <arrow/util/byte_size.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <format>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace gqe::node_manager {

namespace {

/// The referenced buffer bytes of @p batch, or -1 if Arrow cannot size it.
std::int64_t referenced_bytes(arrow::RecordBatch const& batch)
{
  auto const size = arrow::util::ReferencedBufferSize(batch);
  return size.ok() ? *size : -1;
}

/// Whether @p type is or contains a dictionary type.
bool has_dictionary(arrow::DataType const& type)
{
  if (type.id() == arrow::Type::DICTIONARY) { return true; }
  return std::ranges::any_of(type.fields(),
                             [](auto const& field) { return has_dictionary(*field->type()); });
}

/// Whether a column of @p schema is or contains a dictionary.
bool has_dictionary(arrow::Schema const& schema)
{
  return std::ranges::any_of(schema.fields(),
                             [](auto const& field) { return has_dictionary(*field->type()); });
}

}  // namespace

std::int64_t result_slice_bytes()
{
  static std::int64_t const bytes = [] {
    auto const* text = std::getenv("GQE_TEST_RESULT_SLICE_BYTES");
    if (text == nullptr) { return default_result_slice_bytes; }
    std::string_view const value(text);
    std::int64_t parsed     = 0;
    auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size() || parsed <= 0) {
      return default_result_slice_bytes;
    }
    return parsed;
  }();
  return bytes;
}

std::vector<std::shared_ptr<arrow::RecordBatch>> slice_result(
  std::shared_ptr<arrow::RecordBatch> batch, std::int64_t max_bytes)
{
  if (batch == nullptr) { throw std::invalid_argument("slice_result: the batch is null"); }
  if (max_bytes <= 0) { throw std::invalid_argument("slice_result: max_bytes must be positive"); }
  auto const rows  = batch->num_rows();
  auto const total = referenced_bytes(*batch);
  if (rows == 0 || (total >= 0 && total <= max_bytes) || has_dictionary(*batch->schema())) {
    return {std::move(batch)};
  }

  // A first guess at the batch's average row size; each slice is then sized exactly and halved
  // until it fits (strings can make some rows much larger than the average).
  auto const total_bytes =
    total > 0 ? total : static_cast<std::int64_t>(arrow::util::TotalBufferSize(*batch));
  auto const average_row  = std::max<std::int64_t>(1, total_bytes / rows);
  auto const guess_length = std::max<std::int64_t>(1, max_bytes / average_row);

  std::vector<std::shared_ptr<arrow::RecordBatch>> slices;
  for (std::int64_t offset = 0; offset < rows;) {
    auto length = std::min(guess_length, rows - offset);
    auto slice  = batch->Slice(offset, length);
    for (auto bytes = referenced_bytes(*slice); bytes > max_bytes && length > 1;
         bytes      = referenced_bytes(*slice)) {
      length /= 2;
      slice = batch->Slice(offset, length);
    }
    slices.push_back(std::move(slice));
    offset += length;
  }
  return slices;
}

std::vector<std::shared_ptr<arrow::RecordBatch>> slice_results(
  std::vector<std::shared_ptr<arrow::RecordBatch>> const& batches, std::int64_t max_bytes)
{
  if (batches.empty()) { throw std::invalid_argument("slice_results: no batch"); }
  std::vector<std::shared_ptr<arrow::RecordBatch>> slices;
  for (auto const& batch : batches) {
    auto batch_slices = slice_result(batch, max_bytes);
    slices.insert(slices.end(),
                  std::make_move_iterator(batch_slices.begin()),
                  std::make_move_iterator(batch_slices.end()));
  }
  return slices;
}

std::vector<std::shared_ptr<arrow::RecordBatch>> merge_partial_results(
  std::vector<std::shared_ptr<arrow::RecordBatch>> partials, std::int64_t max_batch_rows)
{
  if (partials.empty()) { return {}; }
  if (std::ranges::any_of(partials, [](auto const& batch) { return batch == nullptr; })) {
    throw std::runtime_error("Failed to join the partial results: a partial result is null");
  }
  partials          = utility::with_common_nullability(std::move(partials));
  auto const schema = partials.front()->schema();
  std::int64_t rows = 0;
  for (std::size_t i = 0; i < partials.size(); ++i) {
    auto const& other = partials[i]->schema();
    if (!other->Equals(*schema, /*check_metadata=*/false)) {
      throw std::runtime_error(std::format(
        "Failed to join the partial results: Schema at index {} was different: \n{}\nvs\n{}",
        i,
        schema->ToString(),
        other->ToString()));
    }
    rows += partials[i]->num_rows();
  }
  if (rows == 0) { return {}; }

  // The partial results are kept as they are, in order: no combined copy of the result. Every
  // batch gets the first batch's schema, as the batches of a combined table would.
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  batches.reserve(partials.size());
  std::int64_t kept = 0;
  for (auto& batch : partials) {
    auto const length = batch->num_rows();
    if (length == 0) { continue; }
    if (batch->schema() != schema) {
      batch = arrow::RecordBatch::Make(schema, length, batch->columns());
    }
    if (max_batch_rows <= 0 || length <= max_batch_rows) {
      batches.push_back(std::move(batch));
    } else {
      for (std::int64_t offset = 0; offset < length; offset += max_batch_rows) {
        batches.push_back(batch->Slice(offset, std::min(max_batch_rows, length - offset)));
      }
    }
  }
  // The rows of the returned batches themselves.
  for (auto const& batch : batches) {
    kept += batch->num_rows();
  }
  if (kept != rows) {
    throw std::runtime_error(
      std::format("The merged result has {} of the partial results' {} rows", kept, rows));
  }
  return batches;
}

}  // namespace gqe::node_manager
