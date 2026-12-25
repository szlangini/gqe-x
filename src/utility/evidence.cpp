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

#include <algorithm>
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
#include <utility>

namespace gqe::utility {

namespace {

std::atomic<std::uint64_t> evidence_emitted{0};             ///< Marks emitted and ranges opened.
std::atomic<std::uint64_t> evidence_lost{0};                ///< Records dropped on failure.
std::atomic<std::uint64_t> evidence_expression_ordinal{0};  ///< Next expression ordinal.
std::atomic<std::uint64_t> evidence_active_queries{0};      ///< Queries between begin and end.
std::atomic<std::uint64_t> evidence_query_overlaps{0};      ///< Overlapping query starts.
std::atomic<detail::evidence_sink> evidence_test_sink{nullptr};  ///< Null in production.

/** @brief Label of the innermost active `evidence_task_call` on this thread. Empty if none. */
thread_local std::string_view current_task_label{};
/// Operator plan of the innermost task call on this thread.
thread_local detail::evidence_op_plan current_op_plan{};
/// Dispatch context of the open operator range on this thread.
thread_local detail::evidence_dispatch_context current_op_dispatch{};
/// Dispatch context of the open computing expression range on this thread.
thread_local detail::evidence_dispatch_context current_expr_dispatch{};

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
  return evidence_counters{.emitted  = evidence_emitted.load(std::memory_order_relaxed),
                           .lost     = evidence_lost.load(std::memory_order_relaxed),
                           .overlaps = evidence_query_overlaps.load(std::memory_order_relaxed)};
}

void evidence_record_loss() noexcept
{
  if (!evidence_enabled()) { return; }
  evidence_lost.fetch_add(1, std::memory_order_relaxed);
}

evidence_counters evidence_begin_query() noexcept
{
  // The snapshot keeps the overlap count from before this start, so a start that overlaps another
  // query also differs at its own end.
  auto const overlaps_before = evidence_query_overlaps.load(std::memory_order_acquire);
  if (evidence_active_queries.fetch_add(1, std::memory_order_acq_rel) != 0) {
    evidence_query_overlaps.fetch_add(1, std::memory_order_acq_rel);
  }
  evidence_expression_ordinal.store(0, std::memory_order_relaxed);
  auto counters     = evidence_counter_snapshot();
  counters.overlaps = overlaps_before;
  return counters;
}

void evidence_end_query(evidence_counters const& start) noexcept
{
  if (!evidence_enabled()) { return; }
  evidence_active_queries.fetch_sub(1, std::memory_order_acq_rel);
  if (evidence_query_overlaps.load(std::memory_order_acquire) != start.overlaps) {
    evidence_record_loss();
  }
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
  _previous_plan     = current_op_plan;
  current_op_plan    = {};
  _is_active         = true;
  _range.open("gqe_task", label, phase == nullptr ? "unknown" : phase, type);
}

void evidence_task_call::close() noexcept
{
  if (!_is_active) { return; }
  // A plan whose sites do not match its inventory invalidates the call's operator evidence.
  if (current_op_plan.active && current_op_plan.next != current_op_plan.count) {
    evidence_record_loss();
  }
  _range.close();
  current_task_label = _previous_label;
  current_op_plan    = _previous_plan;
  _is_active         = false;
}

namespace {

/** @brief Take the next site index of the active plan, or count a loss on overflow. */
[[nodiscard]] std::optional<std::size_t> take_op_index() noexcept
{
  if (!evidence_enabled() || !current_op_plan.active) { return std::nullopt; }
  if (current_op_plan.next >= current_op_plan.count) {
    evidence_record_loss();
    return std::nullopt;
  }
  return current_op_plan.next++;
}

[[nodiscard]] char const* copy_direction_field(evidence_copy_direction direction) noexcept
{
  switch (direction) {
    case evidence_copy_direction::h2d: return "dir=h2d";
    case evidence_copy_direction::d2h: return "dir=d2h";
    case evidence_copy_direction::d2d: return "dir=d2d";
  }
  return "dir=unknown";
}

[[nodiscard]] char const* copy_part_name(evidence_copy_part part) noexcept
{
  switch (part) {
    case evidence_copy_part::values: return "values";
    case evidence_copy_part::offsets: return "offsets";
    case evidence_copy_part::chars: return "chars";
    case evidence_copy_part::validity: return "validity";
    case evidence_copy_part::counts: return "counts";
    case evidence_copy_part::encoded: return "encoded";
  }
  return "unknown";
}

/** @brief Text `<prefix><value>` in a fixed buffer, such as `bytes=4096`. */
class evidence_prefixed_number {
 public:
  evidence_prefixed_number(std::string_view prefix, std::uint64_t value) noexcept
  {
    if (prefix.size() > 8) { return; }
    std::copy(prefix.begin(), prefix.end(), _text.begin());
    auto const [end, error] =
      std::to_chars(_text.data() + prefix.size(), _text.data() + _text.size(), value);
    if (error == std::errc{}) {
      _size  = static_cast<std::size_t>(end - _text.data());
      _valid = true;
    }
  }

  [[nodiscard]] bool valid() const noexcept { return _valid; }
  [[nodiscard]] std::string_view view() const noexcept { return {_text.data(), _size}; }

 private:
  std::array<char, 32> _text{};  ///< Prefix and at most 20 digits.
  std::size_t _size = 0;         ///< Number of valid characters.
  bool _valid       = false;     ///< Whether formatting succeeded.
};

/** @brief The nonzero parts of a payload with their bytes, in a fixed order. */
[[nodiscard]] std::array<std::pair<evidence_copy_part, std::uint64_t>, 6> payload_parts(
  evidence_payload const& payload) noexcept
{
  return {{{evidence_copy_part::values, payload.values},
           {evidence_copy_part::offsets, payload.offsets},
           {evidence_copy_part::chars, payload.chars},
           {evidence_copy_part::validity, payload.validity},
           {evidence_copy_part::counts, payload.counts},
           {evidence_copy_part::encoded, payload.encoded}}};
}

/** @brief Emit a dispatch mark in `context` and advance its count. */
void emit_dispatch_mark(char const* category,
                        detail::evidence_dispatch_context& context,
                        char const* kind) noexcept
{
  if (!evidence_enabled() || !context.active) { return; }
  if (kind == nullptr) {
    evidence_record_loss();
    return;
  }
  evidence_mark(
    category, context.label, evidence_number(context.id), evidence_number(context.count), kind);
  ++context.count;
}

}  // namespace

evidence_op_plan_suspension::evidence_op_plan_suspension() noexcept
  : _suspended{current_op_plan}, _suspended_dispatch{current_op_dispatch}
{
  current_op_plan     = {};
  current_op_dispatch = {};
}

evidence_op_plan_suspension::~evidence_op_plan_suspension()
{
  // A plan started inside the suspended scope ends with it.
  if (current_op_plan.active && current_op_plan.next != current_op_plan.count) {
    evidence_record_loss();
  }
  current_op_plan     = _suspended;
  current_op_dispatch = _suspended_dispatch;
}

void evidence_op_inventory(std::size_t count, char const* none_reason) noexcept
{
  if (!evidence_enabled()) { return; }
  if (current_op_plan.active && current_op_plan.next != current_op_plan.count) {
    evidence_record_loss();
  }
  current_op_plan = detail::evidence_op_plan{true, count, 0};
  evidence_mark("op_inventory", evidence_current_task_label(), evidence_number(count));
  if (count == 0) {
    evidence_mark("op_outcome",
                  evidence_current_task_label(),
                  "-",
                  "none",
                  none_reason == nullptr ? "unexplained" : none_reason);
  }
}

void evidence_op_inventory_extend(std::size_t count) noexcept
{
  if (!evidence_enabled()) { return; }
  if (!current_op_plan.active) {
    if (count == 0) { return; }
    evidence_op_inventory(count);
    return;
  }
  current_op_plan.count += count;
  evidence_mark("op_inventory_extend",
                evidence_current_task_label(),
                evidence_number(count),
                evidence_number(current_op_plan.count));
}

bool evidence_op_plan_active() noexcept { return evidence_enabled() && current_op_plan.active; }

void evidence_op_outcome(char const* kind, char const* reason) noexcept
{
  auto const index = take_op_index();
  if (!index.has_value()) { return; }
  if (kind == nullptr || reason == nullptr) {
    evidence_record_loss();
    return;
  }
  evidence_mark(
    "op_outcome", evidence_current_task_label(), evidence_number(*index), kind, reason);
}

std::uint64_t evidence_offset_span(std::int64_t first, std::int64_t last) noexcept
{
  if (last < first) {
    evidence_record_loss();
    return 0;
  }
  return static_cast<std::uint64_t>(last - first);
}

void evidence_op_dispatch(char const* kind) noexcept
{
  emit_dispatch_mark("op_dispatch", current_op_dispatch, kind);
}

void evidence_op_dispatch_skipped(char const* kind, char const* reason) noexcept
{
  if (!evidence_enabled() || !current_op_dispatch.active) { return; }
  if (kind == nullptr || reason == nullptr) {
    evidence_record_loss();
    return;
  }
  evidence_mark("op_dispatch_outcome",
                current_op_dispatch.label,
                evidence_number(current_op_dispatch.id),
                evidence_number(current_op_dispatch.count),
                kind,
                reason);
  ++current_op_dispatch.count;
}

void evidence_op_detail(char const* kind, std::uint64_t output_position) noexcept
{
  if (!evidence_enabled() || !current_op_plan.active ||
      current_op_plan.next >= current_op_plan.count) {
    return;
  }
  if (kind == nullptr) {
    evidence_record_loss();
    return;
  }
  evidence_mark("op_inventory_detail",
                evidence_current_task_label(),
                evidence_number(current_op_plan.next),
                kind,
                evidence_number(output_position));
}

void evidence_op_input(char const* shape, std::uint64_t rows) noexcept
{
  if (!evidence_enabled()) { return; }
  evidence_prefixed_number const rows_field{"rows=", rows};
  if (shape == nullptr || !rows_field.valid()) {
    evidence_record_loss();
    return;
  }
  evidence_mark("op_input", evidence_current_task_label(), shape, rows_field.view());
}

void evidence_op_range::open_site(std::size_t index,
                                  std::string_view kind,
                                  std::string_view direction,
                                  std::string_view bytes,
                                  std::string_view part) noexcept
{
  auto const label = evidence_current_task_label();
  auto const site  = evidence_number(index);
  if (part.empty() && bytes.empty()) {
    _range.open("gqe_op", label, site, kind);
  } else if (direction.empty()) {
    _range.open("gqe_op", label, site, kind, bytes);
  } else {
    _range.open("gqe_op", label, site, kind, direction, bytes, part);
  }
  _previous_context    = current_op_dispatch;
  current_op_dispatch  = detail::evidence_dispatch_context{true, label, index, 0};
  _owns_context        = true;
}

void evidence_op_range::mark_parts(evidence_payload const& payload) noexcept
{
  if (!_owns_context) { return; }
  for (auto const& [part, bytes] : payload_parts(payload)) {
    if (bytes == 0) { continue; }
    evidence_prefixed_number const bytes_field{"bytes=", bytes};
    if (!bytes_field.valid()) {
      evidence_record_loss();
      continue;
    }
    evidence_mark("op_part",
                  current_op_dispatch.label,
                  evidence_number(current_op_dispatch.id),
                  copy_part_name(part),
                  bytes_field.view());
  }
}

void evidence_op_range::close() noexcept
{
  if (_owns_context) {
    if (current_op_dispatch.active && current_op_dispatch.count > 0) {
      evidence_mark("op_dispatches",
                    current_op_dispatch.label,
                    evidence_number(current_op_dispatch.id),
                    evidence_number(current_op_dispatch.count));
    }
    current_op_dispatch = _previous_context;
    _owns_context       = false;
  }
  _range.close();
}

void evidence_op_range::open(char const* kind, bool skipped, char const* reason) noexcept
{
  if (skipped) {
    evidence_op_outcome(kind, reason);
    return;
  }
  auto const index = take_op_index();
  if (!index.has_value()) { return; }
  if (kind == nullptr) {
    evidence_record_loss();
    return;
  }
  open_site(*index, kind);
}

void evidence_op_range::open(char const* kind,
                             evidence_payload const& payload,
                             bool skipped,
                             char const* reason) noexcept
{
  open(kind, skipped, reason);
  mark_parts(payload);
}

void evidence_op_range::open_copy(evidence_copy_direction direction,
                                  std::uint64_t bytes,
                                  evidence_copy_part part,
                                  bool skipped,
                                  char const* reason) noexcept
{
  if (skipped) {
    evidence_op_outcome("copy", reason);
    return;
  }
  auto const index = take_op_index();
  if (!index.has_value()) { return; }
  evidence_prefixed_number const bytes_field{"bytes=", bytes};
  if (!bytes_field.valid()) {
    evidence_record_loss();
    return;
  }
  try {
    std::string part_field{"part="};
    part_field += copy_part_name(part);
    open_site(*index, "copy", copy_direction_field(direction), bytes_field.view(), part_field);
  } catch (...) {
    evidence_record_loss();
  }
}

void evidence_op_range::open_copy(evidence_copy_direction direction,
                                  evidence_payload const& payload,
                                  bool skipped,
                                  char const* reason) noexcept
{
  if (skipped) {
    evidence_op_outcome("copy", reason);
    return;
  }
  auto const index = take_op_index();
  if (!index.has_value()) { return; }
  evidence_prefixed_number const bytes_field{"bytes=", payload.total()};
  if (!bytes_field.valid()) {
    evidence_record_loss();
    return;
  }
  std::size_t nonzero_parts = 0;
  try {
    std::string part_field{"part="};
    for (auto const& [part, bytes] : payload_parts(payload)) {
      if (bytes == 0) { continue; }
      if (nonzero_parts++ > 0) { part_field += '+'; }
      part_field += copy_part_name(part);
    }
    // A copy without any payload part names `none`, which a verifier rejects.
    if (nonzero_parts == 0) { part_field += "none"; }
    open_site(*index, "copy", copy_direction_field(direction), bytes_field.view(), part_field);
  } catch (...) {
    evidence_record_loss();
    return;
  }
  if (nonzero_parts > 1) { mark_parts(payload); }
}

void evidence_op_range::open_memset(std::uint64_t bytes, bool skipped, char const* reason) noexcept
{
  if (skipped) {
    evidence_op_outcome("memset", reason);
    return;
  }
  auto const index = take_op_index();
  if (!index.has_value()) { return; }
  evidence_prefixed_number const bytes_field{"bytes=", bytes};
  if (!bytes_field.valid()) {
    evidence_record_loss();
    return;
  }
  open_site(*index, "memset", {}, bytes_field.view());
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

evidence_expr_dispatch_scope::evidence_expr_dispatch_scope(std::uint64_t ordinal) noexcept
{
  if (!evidence_enabled()) { return; }
  _previous             = current_expr_dispatch;
  current_expr_dispatch = detail::evidence_dispatch_context{
    true, evidence_current_task_label(), ordinal, 0};
  _is_active = true;
}

evidence_expr_dispatch_scope::~evidence_expr_dispatch_scope()
{
  if (!_is_active) { return; }
  evidence_mark("expr_dispatches",
                current_expr_dispatch.label,
                evidence_number(current_expr_dispatch.id),
                evidence_number(current_expr_dispatch.count));
  current_expr_dispatch = _previous;
}

void evidence_expr_dispatch(char const* kind) noexcept
{
  emit_dispatch_mark("expr_dispatch", current_expr_dispatch, kind);
}

void evidence_expr_plan(std::uint64_t ordinal, std::span<char const* const> kinds) noexcept
{
  if (!evidence_enabled()) { return; }
  try {
    std::uint64_t mandatory = 0;
    std::string sequence;
    for (auto const* kind : kinds) {
      if (kind == nullptr) {
        evidence_record_loss();
        return;
      }
      std::string_view const name{kind};
      if (name.empty() || name.back() != '?') { ++mandatory; }
      if (!sequence.empty()) { sequence += ':'; }
      sequence += name;
    }
    auto const label = evidence_current_task_label();
    if (sequence.empty()) {
      evidence_mark(
        "expr_plan", label, evidence_number(ordinal), evidence_number(mandatory));
    } else {
      evidence_mark(
        "expr_plan", label, evidence_number(ordinal), evidence_number(mandatory), sequence);
    }
  } catch (...) {
    evidence_record_loss();
  }
}

}  // namespace gqe::utility
