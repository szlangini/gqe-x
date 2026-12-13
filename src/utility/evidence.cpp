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

#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <typeinfo>

namespace gqe::utility {

namespace {

std::atomic<std::uint64_t> evidence_emitted{0};             ///< Marks emitted and ranges opened.
std::atomic<std::uint64_t> evidence_lost{0};                ///< Records dropped on failure.
std::atomic<std::uint64_t> evidence_expression_ordinal{0};  ///< Next expression ordinal.
std::atomic<detail::evidence_sink> evidence_test_sink{nullptr};  ///< Null in production.

/** @brief Label of the innermost active `evidence_task_call` on this thread. Empty if none. */
thread_local std::string_view current_task_label{};

/** @brief Count one emitted record and forward it to the test sink, if any. */
void notify_emitted(detail::evidence_event event, std::string_view message) noexcept
{
  if (event != detail::evidence_event::range_close) {
    evidence_emitted.fetch_add(1, std::memory_order_relaxed);
  }
  if (auto const sink = evidence_test_sink.load(std::memory_order_acquire); sink != nullptr) {
    sink(event, message);
  }
}

}  // namespace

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

void set_evidence_sink(evidence_sink sink) noexcept
{
  evidence_test_sink.store(sink, std::memory_order_release);
}

void emit_evidence_mark(std::span<std::string_view const> fields) noexcept
{
  if (!evidence_enabled()) { return; }
  try {
    auto const message = join_evidence_fields(fields);
    if (message.empty()) {
      evidence_record_loss();
      return;
    }
    nvtx_mark(nvtx3::event_attributes{nvtx3::message{message.c_str()}});
    notify_emitted(evidence_event::mark, message);
  } catch (...) {
    evidence_record_loss();
  }
}

}  // namespace detail

bool evidence_enabled() noexcept
{
  static bool const enabled = detail::parse_evidence_flag(std::getenv("GQE_EVIDENCE"));
  return enabled;
}

evidence_counters evidence_counter_snapshot() noexcept
{
  return evidence_counters{.emitted = evidence_emitted.load(std::memory_order_relaxed),
                           .lost    = evidence_lost.load(std::memory_order_relaxed)};
}

void evidence_record_loss() noexcept
{
  if (!evidence_enabled()) { return; }
  evidence_lost.fetch_add(1, std::memory_order_relaxed);
}

evidence_counters evidence_begin_query() noexcept
{
  evidence_expression_ordinal.store(0, std::memory_order_relaxed);
  return evidence_counter_snapshot();
}

std::uint64_t evidence_next_expression_ordinal() noexcept
{
  return evidence_expression_ordinal.fetch_add(1, std::memory_order_relaxed);
}

std::string_view evidence_current_task_label() noexcept
{
  return current_task_label.empty() ? std::string_view{"none"} : current_task_label;
}

evidence_number::evidence_number(std::uint64_t value) noexcept
{
  auto const [end, error] = std::to_chars(_digits.data(), _digits.data() + _digits.size(), value);
  _size = error == std::errc{} ? static_cast<std::size_t>(end - _digits.data()) : 0;
}

void evidence_log(std::string_view message) noexcept
{
  if (!evidence_enabled()) { return; }
  try {
    GQE_LOG_INFO("GQE_EVIDENCE {}", message);
  } catch (...) {
    // A log line is a secondary copy of the marks, so its failure is not counted as lost.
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
    if (message.empty()) {
      evidence_record_loss();
      return;
    }
    _range.emplace(nvtx3::event_attributes{nvtx3::message{message.c_str()}});
    notify_emitted(detail::evidence_event::range_open, message);
  } catch (...) {
    evidence_record_loss();
  }
}

void evidence_range::close() noexcept
{
  if (!_range.has_value()) { return; }
  _range.reset();
  notify_emitted(detail::evidence_event::range_close, {});
}

evidence_task_call::evidence_task_call(std::string_view label,
                                       char const* phase,
                                       std::string_view type) noexcept
{
  if (!evidence_enabled()) { return; }
  _previous_label    = current_task_label;
  current_task_label = label;
  _is_active         = true;
  _range.open("gqe_task", label, phase == nullptr ? "unknown" : phase, type);
}

void evidence_task_call::close() noexcept
{
  if (!_is_active) { return; }
  _range.close();
  current_task_label = _previous_label;
  _is_active         = false;
}

void evidence_expression_inventory(std::size_t root_count) noexcept
{
  if (!evidence_enabled()) { return; }
  evidence_mark("expr_inventory", evidence_current_task_label(), evidence_number(root_count));
}

void evidence_expression_outcome(std::uint64_t ordinal,
                                 std::string_view type,
                                 std::string_view mode,
                                 std::string_view outcome) noexcept
{
  if (!evidence_enabled()) { return; }
  evidence_mark(
    "expr_outcome", evidence_current_task_label(), evidence_number(ordinal), type, mode, outcome);
}

}  // namespace gqe::utility
