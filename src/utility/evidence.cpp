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

#include <gqe/utility/cuda.hpp>
#include <gqe/utility/logger.hpp>

#include <nvtx3/nvtx3.hpp>

#include <cxxabi.h>

#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>

namespace gqe::utility {

namespace detail {

bool parse_evidence_flag(char const* value) noexcept
{
  return value != nullptr && std::string_view{value} == "1";
}

std::string join_evidence_fields(std::span<std::string_view const> parts) noexcept
{
  try {
    std::size_t length = parts.empty() ? 0 : parts.size() - 1;
    for (auto const part : parts) {
      length += part.size();
    }
    std::string message;
    message.reserve(length);
    for (std::size_t i = 0; i < parts.size(); ++i) {
      if (i > 0) { message.push_back(':'); }
      message.append(parts[i]);
    }
    return message;
  } catch (...) {
    return std::string{};
  }
}

}  // namespace detail

bool evidence_enabled() noexcept
{
  static bool const enabled = detail::parse_evidence_flag(std::getenv("GQE_EVIDENCE"));
  return enabled;
}

void evidence_mark(char const* category, std::string_view detail) noexcept
{
  if (!evidence_enabled() || category == nullptr) { return; }
  try {
    std::string message{"gqe_evidence:"};
    message.append(category);
    if (!detail.empty()) {
      message.push_back(':');
      message.append(detail);
    }
    nvtx_mark(nvtx3::event_attributes{nvtx3::message{message.c_str()}});
  } catch (...) {
    // Evidence is best effort and must never affect the instrumented code path.
  }
}

void evidence_log(std::string_view message) noexcept
{
  if (!evidence_enabled()) { return; }
  try {
    GQE_LOG_INFO("GQE_EVIDENCE {}", message);
  } catch (...) {
    // Evidence is best effort and must never affect the instrumented code path.
  }
}

std::string demangled_type_name(std::type_info const& type) noexcept
{
  try {
    int status = 0;
    // `__cxa_demangle` allocates the result with `malloc`, so release it with `free`.
    std::unique_ptr<char, decltype(&std::free)> const demangled{
      abi::__cxa_demangle(type.name(), nullptr, nullptr, &status), &std::free};
    if (demangled == nullptr || status != 0) { return std::string{type.name()}; }
    return std::string{demangled.get()};
  } catch (...) {
    return std::string{};
  }
}

void evidence_range::push(std::span<std::string_view const> fields) noexcept
{
  try {
    auto const message = detail::join_evidence_fields(fields);
    if (message.empty()) { return; }
    _range.emplace(nvtx3::event_attributes{nvtx3::message{message.c_str()}});
  } catch (...) {
    // Evidence is best effort and must never affect the instrumented code path.
  }
}

}  // namespace gqe::utility
