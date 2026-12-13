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

#include <gqe/utility/evidence.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>

namespace gqe::utility {
namespace {

struct evidence_test_type {
  virtual ~evidence_test_type() = default;
};

struct evidence_test_derived : evidence_test_type {};

// ctest runs this binary once without `GQE_EVIDENCE` and once with `GQE_EVIDENCE=1`, so both the
// disabled and the enabled paths execute.
TEST(EvidenceTest, EnabledMatchesEnvironment)
{
  EXPECT_EQ(evidence_enabled(), detail::parse_evidence_flag(std::getenv("GQE_EVIDENCE")));
  // The value is cached, so repeated calls agree.
  EXPECT_EQ(evidence_enabled(), evidence_enabled());
}

TEST(EvidenceTest, ParseFlag)
{
  EXPECT_FALSE(detail::parse_evidence_flag(nullptr));
  EXPECT_FALSE(detail::parse_evidence_flag(""));
  EXPECT_FALSE(detail::parse_evidence_flag("0"));
  EXPECT_FALSE(detail::parse_evidence_flag("true"));
  EXPECT_FALSE(detail::parse_evidence_flag("11"));
  EXPECT_FALSE(detail::parse_evidence_flag(" 1"));
  EXPECT_TRUE(detail::parse_evidence_flag("1"));
}

TEST(EvidenceTest, JoinFields)
{
  std::array<std::string_view, 4> const task_fields{
    "gqe_task", "r12.join_probe", "next", "gqe::qep::hash_join_probe_task"};
  EXPECT_EQ(detail::join_evidence_fields(task_fields),
            "gqe_task:r12.join_probe:next:gqe::qep::hash_join_probe_task");

  std::array<std::string_view, 3> const empty_middle{"a", "", "c"};
  EXPECT_EQ(detail::join_evidence_fields(empty_middle), "a::c");

  std::array<std::string_view, 1> const single{"only"};
  EXPECT_EQ(detail::join_evidence_fields(single), "only");

  EXPECT_EQ(detail::join_evidence_fields(std::span<std::string_view const>{}), "");
}

TEST(EvidenceTest, NoexceptContract)
{
  static_assert(noexcept(evidence_enabled()));
  static_assert(noexcept(evidence_mark("category")));
  static_assert(noexcept(evidence_mark("category", std::string_view{"detail"})));
  static_assert(noexcept(evidence_log(std::string_view{"message"})));
  static_assert(noexcept(demangled_type_name(typeid(int))));
  static_assert(std::is_nothrow_constructible_v<evidence_range, char const*, std::string_view>);
  static_assert(std::is_nothrow_destructible_v<evidence_range>);
  static_assert(!std::is_copy_constructible_v<evidence_range>);
  static_assert(!std::is_move_constructible_v<evidence_range>);
  SUCCEED();
}

TEST(EvidenceTest, MarksAndRangesDoNotThrow)
{
  EXPECT_NO_THROW(evidence_mark("test"));
  EXPECT_NO_THROW(evidence_mark("test", "detail"));
  EXPECT_NO_THROW(evidence_mark("test", std::string(4096, 'x')));
  EXPECT_NO_THROW(evidence_mark(nullptr, "ignored"));
  EXPECT_NO_THROW(evidence_log("evidence_test"));

  // Construction and destruction are `noexcept`, so reaching the end of the scope is the check.
  std::string const key{"r1.read"};
  {
    evidence_range const outer{"gqe_task", key, "next", std::string_view{"type"}};
    {
      evidence_range const inner{"gqe_expr", "binary_op", "compute"};
    }
  }
  SUCCEED();
}

TEST(EvidenceTest, DemangledTypeName)
{
  evidence_test_derived const derived{};
  evidence_test_type const& base = derived;
  // The dynamic type is reported, not the static type of the reference.
  auto const name = demangled_type_name(typeid(base));
  EXPECT_NE(name.find("evidence_test_derived"), std::string::npos) << name;
  EXPECT_EQ(name.find("evidence_test_type"), std::string::npos) << name;
  EXPECT_EQ(demangled_type_name(typeid(int)), "int");
}

}  // namespace
}  // namespace gqe::utility
