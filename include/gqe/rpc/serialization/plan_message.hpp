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

#pragma once

#include <google/protobuf/message_lite.h>

#include <cstddef>
#include <istream>

namespace gqe::rpc {

/**
 * @brief Nesting bound, in protobuf messages, for parsing a query plan (a Substrait `Plan` or a
 * `PhysicalRelation`).
 *
 * Protobuf's default bound is 100. A plan nests about two messages per relation plus its
 * expressions, so a left-deep chain of 50 binary relations already exceeds it: the parser turns a
 * 200-input UNION ALL into 199 nested unions (Prod-DS query_union_U200), and 15 LEFT joins with
 * their key projects reach 103 (query_49 with F6). 1000 covers these with margin. The parse and
 * the plan passes after it (deserialization, lowering) recurse once per relation and use at most
 * about 2 KiB of stack per relation (-O3, `-fstack-usage`), so 1000 messages (about 500
 * relations) need about 1 MiB, well below a default thread stack. A deeper plan fails loudly.
 */
inline constexpr int plan_message_recursion_limit = 1000;

/**
 * @brief Parse a plan message from `size` bytes at `data`, nesting at most `recursion_limit`
 * messages deep.
 *
 * @return `false` if the bytes are malformed or nest deeper than `recursion_limit`.
 */
[[nodiscard]] bool parse_plan_message(google::protobuf::MessageLite& message,
                                      void const* data,
                                      std::size_t size,
                                      int recursion_limit = plan_message_recursion_limit);

/**
 * @brief `parse_plan_message` for a stream (a Substrait file).
 */
[[nodiscard]] bool parse_plan_message(google::protobuf::MessageLite& message,
                                      std::istream& input,
                                      int recursion_limit = plan_message_recursion_limit);

}  // namespace gqe::rpc
