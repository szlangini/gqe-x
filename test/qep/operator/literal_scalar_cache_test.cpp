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

// H2 item 2: QEP filter and project operators reuse the literal scalars they built for their first
// batch on a thread (`cache_literal_scalars`). The results and the evidence events are those of
// building the scalars per batch; the operator builds each distinct literal once per thread.

#include <gqe/executor/eval.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/qep/operator/filter.hpp>
#include <gqe/qep/operator/project.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/tracking_resource_adaptor.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using int64_column_wrapper  = cudf::test::fixed_width_column_wrapper<int64_t>;
using string_column_wrapper = cudf::test::strings_column_wrapper;
using evidence_event        = gqe::utility::detail::evidence_event;

// ----- Evidence capture (as in qep_chain_task_test) -----

std::mutex& recorded_events_mutex()
{
  static std::mutex mutex;
  return mutex;
}

std::vector<std::pair<evidence_event, std::string>>& recorded_events()
{
  static std::vector<std::pair<evidence_event, std::string>> events;
  return events;
}

void record_event(evidence_event event, std::string_view message) noexcept
{
  try {
    std::lock_guard const lock{recorded_events_mutex()};
    recorded_events().emplace_back(event, std::string{message});
  } catch (...) {
  }
}

/** @brief Capture evidence events while in scope, and frame them as one query. */
class evidence_capture {
 public:
  evidence_capture()
  {
    recorded_events().clear();
    gqe::utility::detail::set_evidence_sink(&record_event);
    _start = gqe::utility::evidence_begin_query();
  }

  ~evidence_capture()
  {
    gqe::utility::evidence_end_query(_start);
    gqe::utility::detail::set_evidence_sink(nullptr);
  }

  evidence_capture(evidence_capture const&)            = delete;
  evidence_capture& operator=(evidence_capture const&) = delete;

  [[nodiscard]] std::vector<std::pair<evidence_event, std::string>> take()
  {
    std::lock_guard const lock{recorded_events_mutex()};
    return std::exchange(recorded_events(), {});
  }

 private:
  gqe::utility::evidence_counters _start{};
};

// ----- Expressions -----

std::shared_ptr<gqe::expression> column(cudf::size_type index)
{
  return std::make_shared<gqe::column_reference_expression>(index);
}

std::shared_ptr<gqe::expression> int64_literal(int64_t value, bool is_null = false)
{
  return std::make_shared<gqe::literal_expression<int64_t>>(value, is_null);
}

std::shared_ptr<gqe::expression> string_literal(std::string value)
{
  return std::make_shared<gqe::literal_expression<std::string>>(std::move(value));
}

/** @brief `col0 > 2 AND col0 < 100 AND col0 <> 2`: the distinct literals 2 and 100. */
std::unique_ptr<gqe::expression> filter_condition()
{
  auto const lower = std::make_shared<gqe::greater_expression>(column(0), int64_literal(2));
  auto const upper = std::make_shared<gqe::less_expression>(column(0), int64_literal(100));
  auto const other = std::make_shared<gqe::not_equal_expression>(column(0), int64_literal(2));
  return std::make_unique<gqe::logical_and_expression>(
    std::make_shared<gqe::logical_and_expression>(lower, upper), other);
}
constexpr std::size_t filter_distinct_literals = 2;

/**
 * @brief `col0, CASE WHEN col0 > 2 THEN 'big' ELSE 'small' END, col0 * 3,
 * CASE WHEN col0 > 2 THEN 5 ELSE NULL::BIGINT(5) END`: the distinct literals 2, 'big', 'small',
 * 3, 5 and NULL (5); the NULL shares type and value bytes with 5.
 */
std::vector<std::unique_ptr<gqe::expression>> project_expressions()
{
  std::vector<std::unique_ptr<gqe::expression>> outputs;
  outputs.push_back(std::make_unique<gqe::column_reference_expression>(0));
  outputs.push_back(std::make_unique<gqe::if_then_else_expression>(
    std::make_shared<gqe::greater_expression>(column(0), int64_literal(2)),
    string_literal("big"),
    string_literal("small")));
  outputs.push_back(std::make_unique<gqe::multiply_expression>(column(0), int64_literal(3)));
  outputs.push_back(std::make_unique<gqe::if_then_else_expression>(
    std::make_shared<gqe::greater_expression>(column(0), int64_literal(2)),
    int64_literal(5),
    int64_literal(5, /*is_null=*/true)));
  return outputs;
}
constexpr std::size_t project_distinct_literals = 6;

/** @brief Batch `batch` of an INT64 and a STRING column. */
gqe::qep::state_container make_batch(int batch)
{
  std::vector<int64_t> values;
  std::vector<std::string> strings;
  for (int row = 0; row < 7; ++row) {
    values.push_back(static_cast<int64_t>(batch * 3 + row - 2));
    strings.push_back("s" + std::to_string(batch) + "_" + std::to_string(row));
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column_wrapper(values.begin(), values.end()).release());
  columns.push_back(string_column_wrapper(strings.begin(), strings.end()).release());
  return gqe::qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

constexpr int num_batches = 4;

}  // namespace

class LiteralScalarCacheTest : public gqe::test::BaseFixture {
 protected:
  LiteralScalarCacheTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()} {}

  ~LiteralScalarCacheTest() override
  {
    get_query_ctx()->parameters.cache_literal_scalars = default_cache_literal_scalars;
  }

  void set_cache(bool on) { get_query_ctx()->parameters.cache_literal_scalars = on; }

  /// Gives `task` a cache of its own, as the lowering gives the clones of one operator.
  template <typename Task>
  static void share_cache(Task& task)
  {
    task.share_literal_scalars(std::make_shared<gqe::literal_scalar_cache>());
  }

  /** @brief The filter's mask of each batch, copied. */
  std::vector<std::unique_ptr<cudf::column>> run_filter(gqe::qep::filter_task const& task)
  {
    std::vector<std::unique_ptr<cudf::column>> masks;
    for (int batch = 0; batch < num_batches; ++batch) {
      auto const input = make_batch(batch);
      auto result      = task.next(input, ctx_ref);
      EXPECT_TRUE(result.has_value());
      if (!result.has_value()) { return masks; }
      auto const masked = gqe::qep::masked_table_view::try_from(*result);
      EXPECT_TRUE(masked.has_value());
      if (!masked.has_value()) { return masks; }
      masks.push_back(std::make_unique<cudf::column>(masked->mask));
    }
    return masks;
  }

  /** @brief The project's output table of each batch, copied. */
  std::vector<std::unique_ptr<cudf::table>> run_project(gqe::qep::project_task const& task)
  {
    std::vector<std::unique_ptr<cudf::table>> outputs;
    for (int batch = 0; batch < num_batches; ++batch) {
      auto const input = make_batch(batch);
      auto result      = task.next(input, ctx_ref);
      EXPECT_TRUE(result.has_value());
      if (!result.has_value()) { return outputs; }
      auto const view = gqe::qep::to_table_view(*result);
      EXPECT_TRUE(view.has_value());
      if (!view.has_value()) { return outputs; }
      outputs.push_back(std::make_unique<cudf::table>(*view));
    }
    return outputs;
  }

  bool const default_cache_literal_scalars =
    gqe::make_optimization_parameters(/*only_defaults=*/true).cache_literal_scalars;
  gqe::context_reference ctx_ref;
};

TEST_F(LiteralScalarCacheTest, IsOnByDefault) { EXPECT_TRUE(default_cache_literal_scalars); }

TEST_F(LiteralScalarCacheTest, FilterBuildsEachLiteralOncePerThreadWithTheSameMasks)
{
  gqe::qep::filter_task cached{filter_condition()};
  gqe::qep::filter_task uncached{filter_condition()};
  share_cache(cached);
  set_cache(true);
  auto const cached_masks = run_filter(cached);
  set_cache(false);
  auto const uncached_masks = run_filter(uncached);

  ASSERT_EQ(cached_masks.size(), static_cast<std::size_t>(num_batches));
  ASSERT_EQ(uncached_masks.size(), static_cast<std::size_t>(num_batches));
  for (int batch = 0; batch < num_batches; ++batch) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(cached_masks[batch]->view(), uncached_masks[batch]->view());
  }
  // Without the cache: one scalar per literal node and batch, and no cache object.
  ASSERT_NE(cached.literal_scalars(), nullptr);
  EXPECT_EQ(cached.literal_scalars()->created(), filter_distinct_literals);
  EXPECT_EQ(uncached.literal_scalars(), nullptr);
}

TEST_F(LiteralScalarCacheTest, ProjectBuildsEachLiteralOncePerThreadWithTheSameOutput)
{
  gqe::qep::project_task cached{project_expressions()};
  gqe::qep::project_task uncached{project_expressions()};
  share_cache(cached);
  set_cache(true);
  auto const cached_outputs = run_project(cached);
  set_cache(false);
  auto const uncached_outputs = run_project(uncached);

  ASSERT_EQ(cached_outputs.size(), static_cast<std::size_t>(num_batches));
  ASSERT_EQ(uncached_outputs.size(), static_cast<std::size_t>(num_batches));
  for (int batch = 0; batch < num_batches; ++batch) {
    CUDF_TEST_EXPECT_TABLES_EQUAL(cached_outputs[batch]->view(), uncached_outputs[batch]->view());
  }
  // The NULL literal is its own scalar: the last column is NULL where col0 <= 2.
  auto const& last = cached_outputs.front()->get_column(3);
  EXPECT_GT(last.null_count(), 0);
  ASSERT_NE(cached.literal_scalars(), nullptr);
  EXPECT_EQ(cached.literal_scalars()->created(), project_distinct_literals);
  EXPECT_EQ(uncached.literal_scalars(), nullptr);
}

TEST_F(LiteralScalarCacheTest, EachThreadBuildsItsOwnScalars)
{
  set_cache(true);
  gqe::qep::filter_task task{filter_condition()};
  share_cache(task);
  constexpr int num_threads = 2;
  std::vector<std::vector<std::unique_ptr<cudf::column>>> masks(num_threads);
  std::vector<std::thread> threads;
  for (int thread = 0; thread < num_threads; ++thread) {
    threads.emplace_back([&, thread] {
      masks[thread] = run_filter(task);
      // Hand the masks to the main thread only after this thread's stream finished them.
      cudf::get_default_stream().sync();
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  ASSERT_NE(task.literal_scalars(), nullptr);
  EXPECT_EQ(task.literal_scalars()->created(), num_threads * filter_distinct_literals);

  set_cache(false);
  gqe::qep::filter_task uncached{filter_condition()};
  auto const expected = run_filter(uncached);
  for (auto const& thread_masks : masks) {
    ASSERT_EQ(thread_masks.size(), expected.size());
    for (std::size_t batch = 0; batch < expected.size(); ++batch) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(thread_masks[batch]->view(), expected[batch]->view());
    }
  }
}

TEST_F(LiteralScalarCacheTest, EvaluatorUsesTheCacheOnlyOnTheDefaultStreamAndCurrentResource)
{
  auto const batch = make_batch(1);
  auto const table = *gqe::qep::to_table_view(batch);
  gqe::expression_input const input(table);
  auto const condition = filter_condition();
  auto const expected  = [&] {
    gqe::expression_evaluator evaluator(input, condition.get());
    auto [view, owner] = evaluator.evaluate(false);
    return std::make_unique<cudf::column>(view);
  }();

  gqe::literal_scalar_cache cache;
  {
    // Another stream: the scalars are built for this evaluator alone.
    rmm::cuda_stream stream;
    gqe::expression_evaluator evaluator(input,
                                        condition.get(),
                                        /*use_ast_jit=*/false,
                                        cuda::stream_ref{stream.value()},
                                        cudf::get_current_device_resource_ref(),
                                        &cache);
    auto [view, owner] = evaluator.evaluate(false);
    stream.synchronize();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(view, expected->view());
    EXPECT_EQ(cache.created(), 0u);
  }
  {
    // Another resource: likewise.
    rmm::mr::tracking_resource_adaptor tracking{cudf::get_current_device_resource_ref()};
    gqe::expression_evaluator evaluator(input,
                                        condition.get(),
                                        /*use_ast_jit=*/false,
                                        cudf::get_default_stream(),
                                        tracking,
                                        &cache);
    auto [view, owner] = evaluator.evaluate(false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(view, expected->view());
    EXPECT_EQ(cache.created(), 0u);
  }
  for (int repeat = 0; repeat < 3; ++repeat) {
    gqe::expression_evaluator evaluator(input,
                                        condition.get(),
                                        /*use_ast_jit=*/false,
                                        cudf::get_default_stream(),
                                        cudf::get_current_device_resource_ref(),
                                        &cache);
    auto [view, owner] = evaluator.evaluate(false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(view, expected->view());
    EXPECT_EQ(cache.created(), filter_distinct_literals);
  }
}

TEST_F(LiteralScalarCacheTest, EvidenceIsTheSameWithAndWithoutTheCache)
{
  auto const capture_run = [&](bool on) {
    set_cache(on);
    gqe::qep::filter_task filter{filter_condition()};
    gqe::qep::project_task project{project_expressions()};
    if (on) {
      share_cache(filter);
      share_cache(project);
    }
    evidence_capture capture;
    std::ignore = run_filter(filter);
    std::ignore = run_project(project);
    return capture.take();
  };
  auto const cached   = capture_run(true);
  auto const uncached = capture_run(false);
  EXPECT_EQ(cached, uncached);
  if (gqe::utility::evidence_enabled()) { EXPECT_FALSE(cached.empty()); }
}

// H2 item 2 (Codex r1 M2): `clone` does not copy the cache; only the lowering shares one between
// an operator's partition clones (`share_literal_scalars`). Without it there is none.
TEST_F(LiteralScalarCacheTest, ClonesGetTheCacheOnlyFromTheLowering)
{
  gqe::qep::filter_task filter{filter_condition()};
  gqe::qep::project_task project{project_expressions()};
  EXPECT_TRUE(filter.evaluates_literal_scalars());
  EXPECT_TRUE(project.evaluates_literal_scalars());
  EXPECT_EQ(filter.literal_scalars(), nullptr);
  EXPECT_EQ(project.literal_scalars(), nullptr);
  auto const cache = std::make_shared<gqe::literal_scalar_cache>();
  filter.share_literal_scalars(cache);
  project.share_literal_scalars(cache);
  EXPECT_EQ(filter.literal_scalars(), cache.get());
  auto const filter_clone  = filter.clone();
  auto const project_clone = project.clone();
  EXPECT_EQ(dynamic_cast<gqe::qep::filter_task const&>(*filter_clone).literal_scalars(), nullptr);
  EXPECT_EQ(dynamic_cast<gqe::qep::project_task const&>(*project_clone).literal_scalars(), nullptr);
}

// H2 item 2 (Codex r1 B2): a cache's entries belong to one device (in the key) and one memory
// resource. The cache binds to the resource of its first scalar; a scalar for another resource is
// built for the caller and not kept, so no entry is served under another allocation context.
TEST_F(LiteralScalarCacheTest, EntriesBelongToOneDeviceAndOneResource)
{
  auto const stream  = cudf::get_default_stream();
  auto const current = cudf::get_current_device_resource_ref();
  rmm::mr::tracking_resource_adaptor other{current};
  auto const build = [&](rmm::device_async_resource_ref mr) {
    return [stream, mr]() -> std::shared_ptr<cudf::scalar> {
      return std::make_shared<cudf::numeric_scalar<int64_t>>(5, true, stream, mr);
    };
  };
  gqe::literal_scalar_cache::key const five{.thread  = std::this_thread::get_id(),
                                            .device  = rmm::get_current_cuda_device().value(),
                                            .type    = cudf::type_id::INT64,
                                            .scale   = 0,
                                            .is_null = false,
                                            .value   = std::string(8, '\x05')};
  gqe::literal_scalar_cache cache;
  auto const first = cache.find_or_create(five, current, build(current));
  auto const again = cache.find_or_create(five, current, build(current));
  EXPECT_EQ(first, again);
  EXPECT_EQ(cache.created(), 1u);
  {
    auto const foreign = cache.find_or_create(five, other, build(other));
    EXPECT_NE(foreign, first);
    EXPECT_EQ(cache.created(), 1u);
    EXPECT_EQ(cache.unbound(), 1u);
    EXPECT_FALSE(other.get_outstanding_allocations().empty());  // built from `other`
  }
  EXPECT_EQ(other.get_outstanding_allocations().size(), 0u);
  // The same literal on another device is another entry.
  auto elsewhere_key   = five;
  elsewhere_key.device = five.device + 1;
  auto const elsewhere = cache.find_or_create(elsewhere_key, current, build(current));
  EXPECT_NE(elsewhere, first);
  EXPECT_EQ(cache.created(), 2u);
  EXPECT_EQ(cache.find_or_create(five, current, build(current)), first);
  stream.sync();
}
