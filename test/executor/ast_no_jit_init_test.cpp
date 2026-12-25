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

/**
 * @file
 * Checks that GQE's AST expression evaluation does not build cuDF's process-wide JIT context.
 *
 * # Design
 *
 * cuDF builds its context on the first `cudf::get_context()` call. Before it runs
 * `rtcx::initialize()` and `initialize_jit()`, it creates the kernel cache directory named by
 * `LIBCUDF_KERNEL_CACHE_PATH`, and `initialize_jit()` creates its `rtcx_cache` subdirectory. The
 * presence of that directory is therefore an observable probe for the initialization.
 *
 * Each test must run in its own process, because the context is a process-wide static. The
 * binary uses `GTest::gtest_main` and not `CUDF_TEST_PROGRAM_MAIN`, which would build the context
 * itself. The tests set the cache path before their first cuDF call.
 */

#include <gqe/executor/eval.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/ast/expressions.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace {

/**
 * @brief A fresh temporary directory that is removed with all its contents on destruction.
 *
 * Destruction runs on every exit from a test body, including failed assertions, so repeated runs
 * leave no cache directories or extracted JIT bundles behind.
 */
class owned_temporary_directory {
 public:
  owned_temporary_directory()
  {
    std::string pattern =
      (std::filesystem::temp_directory_path() / "gqe_ast_no_jit_init_XXXXXX").string();
    if (::mkdtemp(pattern.data()) != nullptr) { _path = pattern; }
  }

  owned_temporary_directory(owned_temporary_directory const&)            = delete;
  owned_temporary_directory& operator=(owned_temporary_directory const&) = delete;

  ~owned_temporary_directory()
  {
    if (_path.empty()) { return; }
    std::error_code error;
    std::filesystem::remove_all(_path, error);
  }

  /** @brief The directory, or an empty path if it could not be created. */
  [[nodiscard]] std::filesystem::path const& path() const { return _path; }

 private:
  std::filesystem::path _path;
};

/**
 * @brief Point cuDF's kernel cache at a not yet existing directory inside `owned`.
 *
 * @return The directory that cuDF creates when it builds its context.
 */
std::filesystem::path isolate_kernel_cache(owned_temporary_directory const& owned)
{
  auto const cache = owned.path() / "kernel_cache";
  EXPECT_EQ(::setenv("LIBCUDF_KERNEL_CACHE_PATH", cache.c_str(), 1), 0);
  return cache;
}

/** @brief Whether `path` exists. A failure to inspect it fails the test. */
bool path_exists(std::filesystem::path const& path)
{
  std::error_code error;
  bool const is_present = std::filesystem::exists(path, error);
  EXPECT_FALSE(error) << "cannot inspect " << path << ": " << error.message();
  return is_present;
}

/** @brief Evaluate `a + b` and `a < 5` through GQE's public expression entry point. */
void evaluate_gqe_ast_expressions()
{
  auto a = cudf::test::fixed_width_column_wrapper<int64_t>({1, 7, 3, 9}, {true, true, false, true});
  auto b = cudf::test::fixed_width_column_wrapper<int64_t>({10, 20, 30, 40});
  auto table = cudf::table_view{{a, b}};

  auto const column = [](cudf::size_type index) {
    return std::make_shared<gqe::column_reference_expression>(index);
  };
  auto sum = gqe::add_expression(column(0), column(1));
  auto less =
    gqe::less_expression(column(0), std::make_shared<gqe::literal_expression<int64_t>>(5));
  std::vector<gqe::expression const*> const expressions{&sum, &less};

  auto const parameters = gqe::make_optimization_parameters(true);
  auto const evaluated =
    gqe::evaluate_expressions(parameters, gqe::expression_input(table), expressions);

  std::vector<bool> const valid{true, true, false, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::test::fixed_width_column_wrapper<int64_t>({11, 27, 0, 49}, valid.begin()),
    evaluated.evaluated_result[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::test::fixed_width_column_wrapper<bool>({true, false, false, false}, valid.begin()),
    evaluated.evaluated_result[1]);
}

/** @brief Call `cudf::compute_column` once, which builds cuDF's context. */
void call_cudf_compute_column()
{
  auto a     = cudf::test::fixed_width_column_wrapper<int64_t>({1, 2, 3});
  auto table = cudf::table_view{{a}};
  cudf::ast::tree tree;
  auto const& reference = tree.push(cudf::ast::column_reference(0));
  tree.push(cudf::ast::operation(cudf::ast::ast_operator::ADD, reference, reference));
  auto const result = cudf::compute_column(table, tree.back());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::fixed_width_column_wrapper<int64_t>({2, 4, 6}),
                                 result->view());
}

}  // namespace

// Runs with `LIBCUDF_JIT_ENABLED` unset. GQE's AST evaluation must not reach cuDF's context.
// The positive control then shows that the probe observes the initialization.
TEST(AstNoJitInitTest, GqeAstEvaluationDoesNotInitializeCudfJitContext)
{
  ASSERT_EQ(std::getenv("LIBCUDF_JIT_ENABLED"), nullptr);
  owned_temporary_directory const owned;
  ASSERT_FALSE(owned.path().empty()) << "mkdtemp failed";
  auto const cache = isolate_kernel_cache(owned);
  ASSERT_FALSE(path_exists(cache));

  evaluate_gqe_ast_expressions();
  EXPECT_FALSE(path_exists(cache))
    << "GQE AST evaluation built cuDF's JIT context (created " << cache << ")";

  call_cudf_compute_column();
  EXPECT_TRUE(path_exists(cache / "rtcx_cache"))
    << "positive control: cudf::compute_column did not create " << cache / "rtcx_cache";
}

// Runs only with `LIBCUDF_JIT_ENABLED` set (separate ctest entry, label `nvrtc`). cuDF's JIT is
// requested, so GQE's evaluation must delegate to cuDF, which builds its context.
TEST(AstNoJitInitTest, JitEnabledEnvironmentDelegatesToCudf)
{
  if (std::getenv("LIBCUDF_JIT_ENABLED") == nullptr) {
    GTEST_SKIP() << "needs LIBCUDF_JIT_ENABLED (ctest ast_no_jit_init_jit_enabled)";
  }
  owned_temporary_directory const owned;
  ASSERT_FALSE(owned.path().empty()) << "mkdtemp failed";
  auto const cache = isolate_kernel_cache(owned);
  ASSERT_FALSE(path_exists(cache));

  evaluate_gqe_ast_expressions();
  EXPECT_TRUE(path_exists(cache / "rtcx_cache"))
    << "with LIBCUDF_JIT_ENABLED set, GQE did not delegate to cuDF's JIT path";
}
