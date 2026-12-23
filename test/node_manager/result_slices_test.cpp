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

/**
 * @file F15: DoGet serves the merged result batch as zero-copy slices of at most a given size,
 * whose rows together are the batch's rows in order (`gqe::node_manager::slice_result`). The
 * ranks' partial results are merged, without a combined copy, into their batches with rows in
 * order and with one common schema (`merge_partial_results`), and DoGet slices each
 * (`slice_results`).
 */

#include <gqe/node_manager/result_slices.hpp>

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/util/byte_size.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace gqe::node_manager {
namespace {

/// A batch of @p rows rows: an INT64 key (0, 1, ...), a STRING of @p width characters per row (the
/// row at @p wide_row, if any, has @p wide_width characters) with every seventh row NULL.
std::shared_ptr<arrow::RecordBatch> make_batch(std::int64_t rows,
                                               int width,
                                               std::int64_t wide_row = -1,
                                               int wide_width        = 0)
{
  arrow::Int64Builder keys;
  arrow::StringBuilder text;
  for (std::int64_t i = 0; i < rows; ++i) {
    EXPECT_TRUE(keys.Append(i).ok());
    if (i % 7 == 6) {
      EXPECT_TRUE(text.AppendNull().ok());
    } else {
      EXPECT_TRUE(text.Append(std::string(i == wide_row ? wide_width : width, 'a' + i % 26)).ok());
    }
  }
  auto schema =
    arrow::schema({arrow::field("k", arrow::int64()), arrow::field("s", arrow::utf8())});
  return arrow::RecordBatch::Make(
    schema, rows, {keys.Finish().ValueOrDie(), text.Finish().ValueOrDie()});
}

/// Checks that @p slices are consecutive, cover @p batch in order and are each at most @p max
/// referenced bytes (a single row may exceed it).
void expect_exact_cover(std::shared_ptr<arrow::RecordBatch> const& batch,
                        std::vector<std::shared_ptr<arrow::RecordBatch>> const& slices,
                        std::int64_t max)
{
  std::int64_t rows = 0;
  for (auto const& slice : slices) {
    ASSERT_GT(slice->num_rows(), 0);
    EXPECT_TRUE(slice->Equals(*batch->Slice(rows, slice->num_rows())));
    EXPECT_TRUE(slice->schema()->Equals(*batch->schema()));
    auto const bytes = arrow::util::ReferencedBufferSize(*slice).ValueOrDie();
    if (slice->num_rows() > 1) { EXPECT_LE(bytes, max) << "rows " << slice->num_rows(); }
    rows += slice->num_rows();
  }
  EXPECT_EQ(rows, batch->num_rows());
  auto const table = arrow::Table::FromRecordBatches(batch->schema(), slices).ValueOrDie();
  auto const whole = arrow::Table::FromRecordBatches({batch}).ValueOrDie();
  EXPECT_TRUE(table->Equals(*whole));
}

TEST(ResultSlicesTest, BatchThatFitsIsOneSlice)
{
  auto const batch  = make_batch(100, 10);
  auto const bytes  = arrow::util::ReferencedBufferSize(*batch).ValueOrDie();
  auto const slices = slice_result(batch, bytes);
  ASSERT_EQ(slices.size(), 1u);
  EXPECT_EQ(slices[0], batch);
}

TEST(ResultSlicesTest, EmptyBatchIsOneSlice)
{
  auto const batch  = make_batch(0, 10);
  auto const slices = slice_result(batch, 1);
  ASSERT_EQ(slices.size(), 1u);
  EXPECT_EQ(slices[0], batch);
}

TEST(ResultSlicesTest, LargeBatchIsCutIntoOrderedSlices)
{
  auto const batch = make_batch(10'000, 40);
  for (std::int64_t const max : {std::int64_t{1024}, std::int64_t{4096}, std::int64_t{65'536}}) {
    auto const slices = slice_result(batch, max);
    EXPECT_GT(slices.size(), 1u) << max;
    expect_exact_cover(batch, slices, max);
  }
}

TEST(ResultSlicesTest, SkewedRowsStayWithinTheLimit)
{
  // Row 5000 holds 100 KiB, far above the average; the slice around it is halved until it fits,
  // and the row alone is a slice.
  auto const batch  = make_batch(10'000, 8, 5000, 100 * 1024);
  auto const slices = slice_result(batch, 4096);
  expect_exact_cover(batch, slices, 4096);
  bool alone = false;
  for (auto const& slice : slices) {
    alone =
      alone || (slice->num_rows() == 1 &&
                std::static_pointer_cast<arrow::Int64Array>(slice->column(0))->Value(0) == 5000);
  }
  EXPECT_TRUE(alone);
}

TEST(ResultSlicesTest, EveryRowLargerThanTheLimitIsOneSlicePerRow)
{
  auto const batch  = make_batch(20, 100);
  auto const slices = slice_result(batch, 16);
  EXPECT_EQ(slices.size(), 20u);
  expect_exact_cover(batch, slices, 16);
}

// Codex F15 r1: a dictionary column references its whole dictionary from every slice, so slices
// would repeat it (and the size check would count it per slice). GQE's results hold no dictionary
// columns (no engine path encodes a result column; the loader types are plain); such a batch is
// sent unchanged as one message, as before F15.
TEST(ResultSlicesTest, DictionaryColumnsAreNotSliced)
{
  arrow::StringBuilder dictionary;
  ASSERT_TRUE(dictionary.AppendValues({std::string(4096, 'x'), std::string(4096, 'y')}).ok());
  arrow::Int32Builder indices;
  for (int i = 0; i < 1000; ++i) {
    ASSERT_TRUE(indices.Append(i % 2).ok());
  }
  auto const type  = arrow::dictionary(arrow::int32(), arrow::utf8());
  auto const array = arrow::DictionaryArray::FromArrays(
                       type, indices.Finish().ValueOrDie(), dictionary.Finish().ValueOrDie())
                       .ValueOrDie();
  auto const batch  = arrow::RecordBatch::Make(arrow::schema({arrow::field("d", type)}),
                                              1000,
                                              std::vector<std::shared_ptr<arrow::Array>>{array});
  auto const slices = slice_result(batch, 1024);
  ASSERT_EQ(slices.size(), 1u);
  EXPECT_EQ(slices[0], batch);
}

/// The keys of every batch of @p batches, in order.
std::vector<std::int64_t> keys_of(std::vector<std::shared_ptr<arrow::RecordBatch>> const& batches)
{
  std::vector<std::int64_t> keys;
  for (auto const& batch : batches) {
    auto const& column = static_cast<arrow::Int64Array const&>(*batch->column(0));
    for (std::int64_t i = 0; i < column.length(); ++i) {
      keys.push_back(column.Value(i));
    }
  }
  return keys;
}

/// A batch of @p rows rows with keys from @p first_key and a STRING of @p width bytes per row. The
/// character data is not written (only its size matters), so huge batches stay cheap.
std::shared_ptr<arrow::RecordBatch> make_wide_batch(std::int64_t first_key,
                                                    std::int32_t rows,
                                                    std::int32_t width)
{
  arrow::Int64Builder keys;
  arrow::Int32Builder offsets;
  for (std::int32_t i = 0; i < rows; ++i) {
    EXPECT_TRUE(keys.Append(first_key + i).ok());
    EXPECT_TRUE(offsets.Append(i * width).ok());
  }
  EXPECT_TRUE(offsets.Append(rows * width).ok());
  auto const offset_array = offsets.Finish().ValueOrDie();
  auto data               = arrow::AllocateBuffer(std::int64_t{rows} * width).ValueOrDie();
  auto const text         = std::make_shared<arrow::StringArray>(
    rows, offset_array->data()->buffers[1], std::shared_ptr<arrow::Buffer>(std::move(data)));
  auto schema =
    arrow::schema({arrow::field("k", arrow::int64()), arrow::field("s", arrow::utf8())});
  return arrow::RecordBatch::Make(schema, rows, {keys.Finish().ValueOrDie(), text});
}

// Codex F15 r3: the node manager read only the first batch of the combined table of the ranks'
// partial results. The batch-size hook (`max_batch_rows`) makes several batches from small inputs.
TEST(ResultSlicesTest, MergeReturnsEveryBatchInOrder)
{
  std::vector<std::shared_ptr<arrow::RecordBatch>> partials{
    make_wide_batch(0, 3, 4), make_wide_batch(3, 0, 4), make_wide_batch(3, 2, 4)};
  auto const merged = merge_partial_results(partials, /*max_batch_rows=*/2);
  ASSERT_GE(merged.size(), 3u);
  for (auto const& batch : merged) {
    EXPECT_LE(batch->num_rows(), 2);
  }
  EXPECT_EQ(keys_of(merged), (std::vector<std::int64_t>{0, 1, 2, 3, 4}));
}

// The merge keeps the partial results as they are: no combined copy of the result (the batches'
// buffers are the partial results' own), the rows in order, one schema object for every batch, and
// no batch without rows.
TEST(ResultSlicesTest, MergeKeepsThePartialResultsWithoutACopy)
{
  std::vector<std::shared_ptr<arrow::RecordBatch>> partials{
    make_wide_batch(0, 3, 4), make_wide_batch(3, 0, 4), make_wide_batch(3, 2, 4)};
  auto const merged = merge_partial_results(partials);
  ASSERT_EQ(merged.size(), 2u);
  EXPECT_EQ(keys_of(merged), (std::vector<std::int64_t>{0, 1, 2, 3, 4}));
  for (std::size_t i = 0; i < merged.size(); ++i) {
    auto const& partial = partials[i == 0 ? 0 : 2];
    for (int c = 0; c < partial->num_columns(); ++c) {
      auto const& want = partial->column(c)->data()->buffers;
      auto const& got  = merged[i]->column(c)->data()->buffers;
      ASSERT_EQ(got.size(), want.size());
      for (std::size_t b = 0; b < want.size(); ++b) {
        EXPECT_EQ(got[b] == nullptr ? nullptr : got[b]->data(),
                  want[b] == nullptr ? nullptr : want[b]->data())
          << "batch " << i << " column " << c << " buffer " << b;
      }
    }
    EXPECT_EQ(merged[i]->schema(), merged.front()->schema());
  }
}

/// @p batch with every field's nullability set to @p is_nullable.
std::shared_ptr<arrow::RecordBatch> with_nullability(
  std::shared_ptr<arrow::RecordBatch> const& batch, bool is_nullable)
{
  arrow::FieldVector fields;
  for (auto const& field : batch->schema()->fields()) {
    fields.push_back(field->WithNullable(is_nullable));
  }
  return arrow::RecordBatch::Make(arrow::schema(fields), batch->num_rows(), batch->columns());
}

// Partial results that differ only in nullability (a slice without NULLs says NOT NULL) all get
// the common nullability, as the combined table had.
TEST(ResultSlicesTest, MergeGivesEveryBatchTheCommonNullability)
{
  std::vector<std::shared_ptr<arrow::RecordBatch>> partials{
    with_nullability(make_wide_batch(0, 2, 4), false),
    with_nullability(make_wide_batch(2, 2, 4), true),
    with_nullability(make_wide_batch(4, 2, 4), false)};
  auto const merged = merge_partial_results(partials);
  ASSERT_FALSE(merged.empty());
  EXPECT_EQ(keys_of(merged), (std::vector<std::int64_t>{0, 1, 2, 3, 4, 5}));
  for (auto const& batch : merged) {
    for (auto const& field : batch->schema()->fields()) {
      EXPECT_TRUE(field->nullable()) << field->ToString();
    }
  }
}

// Partial results of other types cannot be one result.
TEST(ResultSlicesTest, MergeRejectsPartialResultsOfOtherTypes)
{
  auto const keys  = make_wide_batch(0, 2, 4);
  auto const other = arrow::RecordBatch::Make(
    arrow::schema({arrow::field("k", arrow::int32()), arrow::field("s", arrow::utf8())}),
    2,
    {arrow::MakeArrayOfNull(arrow::int32(), 2).ValueOrDie(), keys->column(1)});
  EXPECT_THROW(std::ignore = merge_partial_results({keys, other}), std::runtime_error);
}

// An empty result stays without a batch (B-34: the service supplies the schema-less batch).
TEST(ResultSlicesTest, EmptyMergeHasNoBatch)
{
  EXPECT_TRUE(merge_partial_results({}).empty());
  EXPECT_TRUE(merge_partial_results({make_wide_batch(0, 0, 4), make_wide_batch(0, 0, 4)}).empty());
}

// Two partial results of 1.2 GiB of characters each: one STRING column cannot hold both (32-bit
// offsets), so they stay two batches; all 6 rows must come back.
TEST(ResultSlicesTest, MergeOfStringsOver2GiBKeepsEveryRow)
{
  constexpr std::int32_t width = 400 << 20;
  std::vector<std::shared_ptr<arrow::RecordBatch>> partials{make_wide_batch(0, 3, width),
                                                            make_wide_batch(3, 3, width)};
  auto const merged = merge_partial_results(partials);
  ASSERT_GE(merged.size(), 2u);
  EXPECT_EQ(keys_of(merged), (std::vector<std::int64_t>{0, 1, 2, 3, 4, 5}));
}

// DoGet slices every merged batch, in order.
TEST(ResultSlicesTest, SliceResultsCoversEveryBatch)
{
  // Distinct sentinel keys per batch (1000..1099, then 5000..5049): the slices, concatenated, must
  // be exactly both batches' rows in order.
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches{make_wide_batch(1000, 100, 64),
                                                           make_wide_batch(5000, 50, 64)};
  auto const slices = slice_results(batches, 1024);
  ASSERT_GT(slices.size(), 2u);
  std::vector<std::int64_t> expected;
  for (std::int64_t key = 1000; key < 1100; ++key) {
    expected.push_back(key);
  }
  for (std::int64_t key = 5000; key < 5050; ++key) {
    expected.push_back(key);
  }
  EXPECT_EQ(keys_of(slices), expected);
  for (auto const& slice : slices) {
    EXPECT_TRUE(slice->schema()->Equals(*batches.front()->schema())) << slice->schema()->ToString();
  }
  EXPECT_THROW((void)slice_results({}, 1024), std::invalid_argument);
}

TEST(ResultSlicesTest, InvalidArgumentsThrow)
{
  EXPECT_THROW((void)slice_result(nullptr, 1024), std::invalid_argument);
  EXPECT_THROW((void)slice_result(make_batch(10, 1), 0), std::invalid_argument);
  EXPECT_THROW((void)slice_result(make_batch(10, 1), -1), std::invalid_argument);
}

TEST(ResultSlicesTest, DefaultSliceIs64MiB)
{
  EXPECT_EQ(default_result_slice_bytes, std::int64_t{64} * 1024 * 1024);
  // The ctest entry runs without the test hook (GQE_TEST_RESULT_SLICE_BYTES).
  EXPECT_EQ(result_slice_bytes(), default_result_slice_bytes);
}

}  // namespace
}  // namespace gqe::node_manager
