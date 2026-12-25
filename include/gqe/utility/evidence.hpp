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

#include <gqe/utility/cuda.hpp>

#include <nvtx3/nvtx3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>

/**
 * @file
 * @brief Opt-in execution-evidence markers and ranges in the GQE NVTX domain.
 *
 * # Purpose
 *
 * Evidence instrumentation lets an external trace parser attribute observed work to queries, QEP
 * task calls, expressions, join predicates, and host-side paths. It is disabled unless the
 * environment variable `GQE_EVIDENCE` equals `1` when `evidence_enabled` is first called. The
 * value is read once per process. When evidence is disabled, no message is built, no NVTX call is
 * made, and no counter changes.
 *
 * # Naming scheme
 *
 * Every message consists of fields separated by `:`. Only the last field may itself contain `:`
 * characters, for example a demangled C++ type name.
 *
 * - Marks have the form `gqe_evidence:<category>[:<field>...]`.
 * - Ranges have the form `<kind>:<field>...`, for example `gqe_task:<label>:<phase>:<type>`.
 *
 * # Failure isolation and loss accounting
 *
 * Every function in this header is `noexcept` and catches all exceptions internally. A failed
 * allocation drops the evidence record and never changes engine control flow. Each dropped record
 * increments a process-wide loss counter, and each emitted mark or opened range increments an
 * emission counter. The query executor reports both deltas in its closing query mark, so a
 * consumer can reject traces with lost records.
 *
 * # Thread-local task label
 *
 * `evidence_task_call` sets the calling thread's current task label for the duration of one QEP
 * task call. Code that runs inside that call, such as expression evaluation, reads it with
 * `evidence_current_task_label` instead of receiving it through engine interfaces.
 */

namespace gqe::utility {

// ----- Configuration and accounting -----

/**
 * @brief Whether evidence instrumentation is enabled for this process.
 *
 * Reads `GQE_EVIDENCE` once, on the first call, and caches the result. Initialization of the
 * cached value is thread-safe.
 */
[[nodiscard]] bool evidence_enabled() noexcept;

/**
 * @brief Process-wide evidence counters.
 */
struct evidence_counters {
  /** @brief Number of marks emitted and ranges opened. */
  std::uint64_t emitted = 0;

  /** @brief Number of marks or ranges dropped because building them failed. */
  std::uint64_t lost = 0;

  /** @brief Number of query starts that overlapped another active query. */
  std::uint64_t overlaps = 0;
};

/** @brief Return the current process-wide evidence counters. */
[[nodiscard]] evidence_counters evidence_counter_snapshot() noexcept;

/** @brief Record one dropped evidence record. A no-op when evidence is disabled. */
void evidence_record_loss() noexcept;

/**
 * @brief Start the evidence scope of one query.
 *
 * Resets the expression ordinal and returns the counters at the start of the query. Evidence
 * requires serialized queries: the counters, the expression ordinal and the overlap count are
 * process-wide, and the benchmark runner executes one query at a time. A query that starts while
 * another one is active is counted as an overlap, and `evidence_end_query` then records a loss for
 * every query whose lifetime saw an overlap.
 */
[[nodiscard]] evidence_counters evidence_begin_query() noexcept;

/**
 * @brief End the evidence scope of a query started with `evidence_begin_query`.
 *
 * Records one lost record if any query overlapped this one, so overlapping queries never report
 * complete evidence. Inert when evidence is disabled.
 *
 * @param[in] start The counters returned by `evidence_begin_query`.
 */
void evidence_end_query(evidence_counters const& start) noexcept;

/** @brief Return the next expression ordinal of the current query, starting at zero. */
[[nodiscard]] std::uint64_t evidence_next_expression_ordinal() noexcept;

/**
 * @brief Return the task label of the innermost active `evidence_task_call` on this thread.
 *
 * Returns `none` if no task call is active.
 */
[[nodiscard]] std::string_view evidence_current_task_label() noexcept;

/**
 * @brief Decimal text of an unsigned integer, viewable as a message field without allocation.
 */
class evidence_number {
 public:
  /** @brief Format `value` in decimal. */
  explicit evidence_number(std::uint64_t value) noexcept;

  /** @brief Return the decimal text. */
  operator std::string_view() const noexcept { return {_digits.data(), _size}; }

 private:
  std::array<char, 24> _digits{};  ///< Decimal digits, not null-terminated.
  std::size_t _size = 0;           ///< Number of valid digits.
};

namespace detail {

/**
 * @brief Whether an environment value enables evidence instrumentation.
 *
 * @param[in] value The value of `GQE_EVIDENCE`, or null when it is unset.
 *
 * @return True exactly when `value` is the string `1`.
 */
[[nodiscard]] bool parse_evidence_flag(char const* value) noexcept;

/**
 * @brief Join message fields with `:`.
 *
 * Empty fields are kept, so the field positions of a message are stable.
 *
 * @param[in] parts The fields in order.
 *
 * @return The joined message, or an empty string if allocation fails.
 */
[[nodiscard]] std::string join_evidence_fields(std::span<std::string_view const> parts) noexcept;

/** @brief Kind of an evidence event delivered to the test sink. */
enum class evidence_event : std::uint8_t {
  mark,         ///< A mark was emitted. The message is the full mark text.
  range_open,   ///< A range was pushed. The message is the full range text.
  range_close,  ///< A range was popped. The message is empty.
};

/** @brief Test observer of emitted evidence events. Must not throw. */
using evidence_sink = void (*)(evidence_event event, std::string_view message) noexcept;

/**
 * @brief Install a test observer, or remove it with null.
 *
 * The sink is null in production. It is only consulted after an event was emitted while evidence
 * is enabled, and it receives the same message that was passed to NVTX.
 */
void set_evidence_sink(evidence_sink sink) noexcept;

/** @brief Emit one mark whose message joins `fields`. Counts the mark or its loss. */
void emit_evidence_mark(std::span<std::string_view const> fields) noexcept;

/** @brief Thread-local dispatch context of an open operator range or expression range. */
struct evidence_dispatch_context {
  bool active            = false;  ///< Whether dispatch marks attach to this context.
  std::string_view label = {};     ///< Task label of the operator or expression.
  std::uint64_t id       = 0;      ///< Operator index or expression ordinal.
  std::uint64_t count    = 0;      ///< Dispatch marks emitted so far.
};

/** @brief Thread-local operator plan of the innermost task call. */
struct evidence_op_plan {
  bool active       = false;  ///< Whether an `op_inventory` was emitted in this call.
  std::size_t count = 0;      ///< Declared number of operator sites.
  std::size_t next  = 0;      ///< Index of the next operator site.
};

}  // namespace detail

// ----- Marks -----

/**
 * @brief Emit the NVTX mark `gqe_evidence:<category>[:<part>...]` in the GQE domain when enabled.
 *
 * @tparam Parts Types convertible to `std::string_view` without allocation, such as string
 * literals, `std::string`, `std::string_view`, and `evidence_number`.
 *
 * @param[in] category Evidence category. Must not contain `:`. A null category is counted as a
 * lost record.
 * @param[in] parts Detail fields in order.
 */
template <typename... Parts>
  requires(
    // Each field must be viewable as characters without allocation.
    (std::is_convertible_v<Parts const&, std::string_view> && ...))
void evidence_mark(char const* category, Parts const&... parts) noexcept
{
  if (!evidence_enabled()) { return; }
  if (category == nullptr) {
    evidence_record_loss();
    return;
  }
  std::array<std::string_view, sizeof...(Parts) + 2> const fields{
    std::string_view{"gqe_evidence"}, std::string_view{category}, std::string_view(parts)...};
  detail::emit_evidence_mark(std::span<std::string_view const>(fields));
}

/**
 * @brief Write the INFO log line `GQE_EVIDENCE <message>` when enabled.
 *
 * @param[in] message The log message.
 */
void evidence_log(std::string_view message) noexcept;

/**
 * @brief Return the demangled name of a dynamic type.
 *
 * Returns the mangled name if demangling fails and an empty string if allocation fails.
 *
 * @param[in] type The type whose name is returned.
 */
[[nodiscard]] std::string demangled_type_name(std::type_info const& type) noexcept;

// ----- Ranges -----

/**
 * @brief Thread-local NVTX range in the GQE domain whose message is built only when enabled.
 *
 * The message joins the fields passed to `open` with `:`. The range is pushed by `open` and
 * popped by `close` or the destructor on the same thread, as for `nvtx_scoped_range`. When
 * evidence is disabled the object is inert. A failed message build is counted as lost.
 *
 * NVTX copies the message during the push, so the fields only need to outlive the `open` call.
 */
class evidence_range {
 public:
  /** @brief Construct an inert range. */
  evidence_range() noexcept = default;

  /**
   * @brief Construct and open the range `<parts[0]>:<parts[1]>:...` when evidence is enabled.
   *
   * @tparam Parts Types convertible to `std::string_view` without allocation.
   *
   * @param[in] parts The message fields in order.
   */
  template <typename... Parts>
    requires(sizeof...(Parts) > 0 &&
             // Each field must be viewable as characters without allocation.
             (std::is_convertible_v<Parts const&, std::string_view> && ...))
  explicit evidence_range(Parts const&... parts) noexcept
  {
    open(parts...);
  }

  evidence_range(evidence_range const&)            = delete;
  evidence_range& operator=(evidence_range const&) = delete;
  evidence_range(evidence_range&&)                 = delete;
  evidence_range& operator=(evidence_range&&)      = delete;

  /** @brief Pop the range if it is open. */
  ~evidence_range() { close(); }

  /**
   * @brief Open the range when evidence is enabled and no range is open yet.
   *
   * @tparam Parts Types convertible to `std::string_view` without allocation.
   *
   * @param[in] parts The message fields in order.
   */
  template <typename... Parts>
    requires(sizeof...(Parts) > 0 &&
             // Each field must be viewable as characters without allocation.
             (std::is_convertible_v<Parts const&, std::string_view> && ...))
  void open(Parts const&... parts) noexcept
  {
    if (!evidence_enabled() || _range.has_value()) { return; }
    std::array<std::string_view, sizeof...(Parts)> const fields{std::string_view(parts)...};
    push(std::span<std::string_view const>(fields));
  }

  /** @brief Pop the range if it is open. Idempotent. */
  void close() noexcept;

 private:
  /** @brief Build the message and push the range. Counts the range or its loss. */
  void push(std::span<std::string_view const> fields) noexcept;

  std::optional<nvtx_scoped_range> _range;  ///< Engaged exactly while a range is open.
};

/**
 * @brief Evidence range around one call into a QEP task, which also sets the thread's task label.
 *
 * Opens `gqe_task:<label>:<phase>:<type>` and makes `label` the thread's current task label until
 * `close` or destruction, which restore the previous label. `label` must outlive this object.
 * Inert when evidence is disabled.
 */
class evidence_task_call {
 public:
  /**
   * @param[in] label Adapter label `<stable key>#<adapter index>`. Must outlive this object.
   * @param[in] phase Call phase, such as `initialize`, `next`, or `finalize`.
   * @param[in] type Name of the QEP task's dynamic type.
   */
  evidence_task_call(std::string_view label, char const* phase, std::string_view type) noexcept;

  evidence_task_call(evidence_task_call const&)            = delete;
  evidence_task_call& operator=(evidence_task_call const&) = delete;
  evidence_task_call(evidence_task_call&&)                 = delete;
  evidence_task_call& operator=(evidence_task_call&&)      = delete;

  /** @brief Close the call if it is open. */
  ~evidence_task_call() { close(); }

  /** @brief Pop the range and restore the previous task label. Idempotent. */
  void close() noexcept;

 private:
  evidence_range _range;                  ///< The `gqe_task` range.
  std::string_view _previous_label;       ///< Label restored by `close`.
  detail::evidence_op_plan _previous_plan;  ///< Operator plan restored by `close`.
  bool _is_active = false;                ///< Whether the label must be restored.
};

// ----- Operators -----

/**
 * @brief Suspend the thread's operator plan and operator dispatch context for a scope.
 *
 * Shared code that runs nested inside another call's operator site, such as deferred source
 * materialization, uses it so that its own sites and dispatch marks stay inert. Restores both on
 * destruction.
 */
class evidence_op_plan_suspension {
 public:
  evidence_op_plan_suspension() noexcept;
  ~evidence_op_plan_suspension();

  evidence_op_plan_suspension(evidence_op_plan_suspension const&)            = delete;
  evidence_op_plan_suspension& operator=(evidence_op_plan_suspension const&) = delete;
  evidence_op_plan_suspension(evidence_op_plan_suspension&&)                 = delete;
  evidence_op_plan_suspension& operator=(evidence_op_plan_suspension&&)      = delete;

 private:
  detail::evidence_op_plan _suspended;                     ///< Plan restored on destruction.
  detail::evidence_dispatch_context _suspended_dispatch;  ///< Dispatch context restored.
};

/**
 * @brief Declare the device dispatch sites of the current task call.
 *
 * Emits `gqe_evidence:op_inventory:<task label>:<count>` and starts the thread's operator plan.
 * The sites then take the indices `0` to `count - 1` in execution order, each through exactly one
 * `evidence_op_range` or `evidence_op_outcome`. Sites outside a plan are inert, so shared helpers
 * can be instrumented unconditionally. When the call closes with a different number of sites, or a
 * site exceeds `count`, the mismatch is counted as a lost record. Inert when evidence is disabled.
 *
 * A zero inventory must be explained: it also emits
 * `gqe_evidence:op_outcome:<task label>:-:none:<none_reason>` inside the call, where the reason
 * names the code-proven branch without device work, such as `count_only_input`, `empty_input`,
 * `end_of_stream`, `replay`, or `initialize_host_only`. A missing reason is emitted as
 * `unexplained`, which a verifier must reject.
 *
 * @param[in] count Number of dispatch sites the call executes or explicitly skips.
 * @param[in] none_reason Reason of a zero inventory. Ignored when `count` is nonzero.
 */
void evidence_op_inventory(std::size_t count, char const* none_reason = nullptr) noexcept;

/**
 * @brief Declare `count` further device dispatch sites of the current task call.
 *
 * For a call whose sites are only known step by step, such as a scan whose later fetches depend on
 * the survivors of its predicate. The first call within a task call that has no operator plan yet
 * starts one, exactly as `evidence_op_inventory(count)` does. Every later call adds `count` sites
 * to the active plan and emits `gqe_evidence:op_inventory_extend:<task label>:<count>:<total>`.
 * Site indices continue from the sites declared before. The call's sites must still match the
 * final total when the call closes. A call that would start a plan with zero sites does nothing,
 * so a caller can extend unconditionally. Inert when evidence is disabled.
 *
 * @param[in] count Number of further dispatch sites.
 */
void evidence_op_inventory_extend(std::size_t count) noexcept;

/** @brief Whether the current task call has an active operator plan. */
[[nodiscard]] bool evidence_op_plan_active() noexcept;

/** @brief Direction of a payload copy operator. */
enum class evidence_copy_direction : std::uint8_t {
  h2d,  ///< Host to device.
  d2h,  ///< Device to host.
  d2d,  ///< Device to device.
};

/** @brief Payload part of a copy or payload-moving operator. */
enum class evidence_copy_part : std::uint8_t {
  values,    ///< Fixed-width element data.
  offsets,   ///< Offsets of variable-width data.
  chars,     ///< Characters of string data.
  validity,  ///< Null masks.
  counts,    ///< Row counts or other per-row integer bookkeeping.
  encoded,   ///< CP6: lightweight-compressed column payloads (decoded on the device).
};

/** @brief Payload bytes per part of one operator. */
struct evidence_payload {
  std::uint64_t values   = 0;  ///< Fixed-width element bytes.
  std::uint64_t offsets  = 0;  ///< Offset bytes.
  std::uint64_t chars    = 0;  ///< Character bytes.
  std::uint64_t validity = 0;  ///< Null-mask bytes.
  std::uint64_t counts   = 0;  ///< Count bytes.
  std::uint64_t encoded  = 0;  ///< Lightweight-compressed payload bytes.

  /** @brief Sum of all parts. */
  [[nodiscard]] std::uint64_t total() const noexcept
  {
    return values + offsets + chars + validity + counts + encoded;
  }
};

/**
 * @brief Character bytes of a string slice from its first and last offset.
 *
 * For a sliced strings column these are `offsets[offset()]` and `offsets[offset() + size()]`, as
 * cuDF's string concatenation computes them; `strings_column_view::chars_size` ignores slicing.
 * Returns `last - first`, or zero after a counted loss if `last < first`.
 *
 * @param[in] first Offset of the slice's first character.
 * @param[in] last Offset one past the slice's last character.
 */
[[nodiscard]] std::uint64_t evidence_offset_span(std::int64_t first, std::int64_t last) noexcept;

/**
 * @brief Emit `gqe_evidence:op_outcome:<task label>:<index>:<kind>:<reason>` for the next site.
 *
 * Only for a branch that provably dispatches no device work. Inert without an operator plan.
 *
 * @param[in] kind Operator kind, such as `gather` or `copy`.
 * @param[in] reason `skipped_empty`, `single_chunk`, `count_only:<aggregation kind>`, or
 * `view_only`.
 */
void evidence_op_outcome(char const* kind, char const* reason) noexcept;

/**
 * @brief Emit `gqe_evidence:op_dispatch:<task label>:<index>:<k>:<kind>` in the open operator.
 *
 * Marks one computation stage of a multi-stage operator range immediately before its dispatch,
 * where `k` counts the stages from zero. Closing the range then emits
 * `gqe_evidence:op_dispatches:<task label>:<index>:<n>` with the number of stage marks, if any.
 * Inert outside an open `gqe_op` range.
 *
 * @param[in] kind Stage kind, such as `map_init`.
 */
void evidence_op_dispatch(char const* kind) noexcept;

/**
 * @brief Emit `gqe_evidence:op_dispatch_outcome:<task label>:<index>:<k>:<kind>:<reason>`.
 *
 * Takes the next stage index `k` of the open operator range for a stage that a code-proven branch
 * skips without device work, such as `skipped_empty` for zero rows. Counted in `op_dispatches`.
 * Inert outside an open `gqe_op` range.
 *
 * @param[in] kind Stage kind.
 * @param[in] reason Why the stage dispatches nothing.
 */
void evidence_op_dispatch_skipped(char const* kind, char const* reason) noexcept;

/**
 * @brief Emit `gqe_evidence:op_inventory_detail:<task label>:<index>:<kind>:<output position>`
 * for the next site of the plan, without taking it.
 *
 * Declares, from the operator's configuration, the aggregation kind and output position of the
 * site that follows, so that a verifier can bind that site's outcome to them. Inert without an
 * operator plan or when the plan has no further site.
 *
 * @param[in] kind Aggregation kind, such as `COUNT_VALID`.
 * @param[in] output_position Output position of the aggregate.
 */
void evidence_op_detail(char const* kind, std::uint64_t output_position) noexcept;

/**
 * @brief Emit `gqe_evidence:op_input:<task label>:<shape>:rows=<n>`.
 *
 * Records the input shape (`plain`, `masked`, `indirect`, or `count_only`) and row count of the
 * current call, so that a zero inventory explained as `view_only_input` or `count_only_input` is
 * bound to the input it describes. Inert when evidence is disabled.
 *
 * @param[in] shape Input shape.
 * @param[in] rows Input row count.
 */
void evidence_op_input(char const* shape, std::uint64_t rows) noexcept;

/**
 * @brief Range `gqe_op:<task label>:<index>:<kind>` around one device dispatch site.
 *
 * Copy sites use `gqe_op:<task label>:<index>:copy:dir=<direction>:bytes=<n>:part=<part>`. One
 * dispatch that copies several parts, such as a cuDF table copy, names the nonzero parts joined by
 * `+`, for example `part=offsets+chars`, and `bytes` is their sum. Such a range, and a compute
 * range given a payload, then emits `gqe_evidence:op_part:<task label>:<index>:<part>:bytes=<n>`
 * for each nonzero part immediately after opening. Memset sites use
 * `gqe_op:<task label>:<index>:memset:bytes=<n>`. The index is the next site of the thread's
 * operator plan. Inert without an operator plan.
 */
class evidence_op_range {
 public:
  /** @brief Construct an inert range. */
  evidence_op_range() noexcept = default;

  evidence_op_range(evidence_op_range const&)            = delete;
  evidence_op_range& operator=(evidence_op_range const&) = delete;
  evidence_op_range(evidence_op_range&&)                 = delete;
  evidence_op_range& operator=(evidence_op_range&&)      = delete;

  /** @brief Close the range if it is open. */
  ~evidence_op_range() { close(); }

  /**
   * @brief Take the next site and open a compute range, or emit `op_outcome` with `reason`.
   *
   * @param[in] kind Compute operator kind.
   * @param[in] skipped Whether the branch provably dispatches no device work.
   * @param[in] reason Outcome reason used when `skipped`.
   */
  void open(char const* kind, bool skipped = false, char const* reason = "skipped_empty") noexcept;

  /**
   * @brief Take the next site and open a compute range with payload part marks, or emit
   * `op_outcome` with `reason`.
   *
   * @param[in] kind Compute operator kind.
   * @param[in] payload Payload bytes the dispatch moves, per part.
   * @param[in] skipped Whether the branch provably dispatches no device work.
   * @param[in] reason Outcome reason used when `skipped`.
   */
  void open(char const* kind,
            evidence_payload const& payload,
            bool skipped       = false,
            char const* reason = "skipped_empty") noexcept;

  /**
   * @brief Take the next site and open a single-part copy range, or emit `op_outcome` with
   * `reason`.
   *
   * @param[in] direction Copy direction.
   * @param[in] bytes Payload bytes of `part`.
   * @param[in] part Copied payload part.
   * @param[in] skipped Whether the branch provably copies nothing.
   * @param[in] reason Outcome reason used when `skipped`.
   */
  void open_copy(evidence_copy_direction direction,
                 std::uint64_t bytes,
                 evidence_copy_part part,
                 bool skipped       = false,
                 char const* reason = "skipped_empty") noexcept;

  /**
   * @brief Take the next site and open a copy range over several parts, or emit `op_outcome`
   * with `reason`.
   *
   * @param[in] direction Copy direction.
   * @param[in] payload Payload bytes per part.
   * @param[in] skipped Whether the branch provably copies nothing.
   * @param[in] reason Outcome reason used when `skipped`.
   */
  void open_copy(evidence_copy_direction direction,
                 evidence_payload const& payload,
                 bool skipped       = false,
                 char const* reason = "skipped_empty") noexcept;

  /**
   * @brief Take the next site and open a memset range, or emit `op_outcome` with `reason`.
   *
   * @param[in] bytes Bytes set by the memset.
   * @param[in] skipped Whether the branch provably sets nothing.
   * @param[in] reason Outcome reason used when `skipped`.
   */
  void open_memset(std::uint64_t bytes,
                   bool skipped       = false,
                   char const* reason = "skipped_empty") noexcept;

  /** @brief Emit the dispatch count of the range, if any, and pop it. Idempotent. */
  void close() noexcept;

 private:
  /** @brief Open `gqe_op:<label>:<index>:<fields...>` and make it the dispatch context. */
  void open_site(std::size_t index,
                 std::string_view kind,
                 std::string_view direction = {},
                 std::string_view bytes     = {},
                 std::string_view part      = {}) noexcept;

  /** @brief Emit one `op_part` mark per nonzero part of `payload` in the open range. */
  void mark_parts(evidence_payload const& payload) noexcept;

  evidence_range _range;                                ///< The `gqe_op` range.
  detail::evidence_dispatch_context _previous_context;  ///< Restored by `close`.
  bool _owns_context = false;  ///< Whether this range is the dispatch context.
};

// ----- Expressions -----

/**
 * @brief Emit `gqe_evidence:expr_inventory:<task label>:<root count>` when enabled.
 *
 * Each expression-evaluation entry point emits it once, before evaluating any root. Each root then
 * appears under its root index as ordinal, `0` to `root_count - 1`, in a `gqe_expr` range or a
 * standalone `expr_outcome` mark. A masked attempt and its fallback share their root's ordinal.
 *
 * @param[in] root_count Number of root expressions the entry point evaluates.
 */
void evidence_expression_inventory(std::size_t root_count) noexcept;

/**
 * @brief Emit `gqe_evidence:expr_outcome:<task label>:<ordinal>:<type>:<mode>:<outcome>`.
 *
 * Inert when evidence is disabled.
 *
 * @param[in] ordinal Root index of the expression within its inventory.
 * @param[in] type Expression type name.
 * @param[in] mode Evaluation mode, such as `project` or `direct`.
 * @param[in] outcome Kernel-free outcome, such as `forwarded`.
 */
void evidence_expression_outcome(std::uint64_t ordinal,
                                 std::string_view type,
                                 std::string_view mode,
                                 std::string_view outcome) noexcept;

/**
 * @brief Dispatch-mark scope of one computing expression range.
 *
 * While the scope is alive, `evidence_expr_dispatch` emits
 * `gqe_evidence:expr_dispatch:<task label>:<ordinal>:<k>:<kind>` immediately before each kernel
 * dispatch of the expression, with `k` counting from zero. The destructor emits
 * `gqe_evidence:expr_dispatches:<task label>:<ordinal>:<n>` with the number of dispatch marks. The
 * count is emitted at the end of the range, because the trailing type cast is only known after the
 * last dispatch. Declare the scope after its `gqe_expr` range, so that both marks lie inside the
 * range. Inert when evidence is disabled.
 */
class evidence_expr_dispatch_scope {
 public:
  /** @param[in] ordinal Ordinal of the expression range. */
  explicit evidence_expr_dispatch_scope(std::uint64_t ordinal) noexcept;

  evidence_expr_dispatch_scope(evidence_expr_dispatch_scope const&)            = delete;
  evidence_expr_dispatch_scope& operator=(evidence_expr_dispatch_scope const&) = delete;
  evidence_expr_dispatch_scope(evidence_expr_dispatch_scope&&)                 = delete;
  evidence_expr_dispatch_scope& operator=(evidence_expr_dispatch_scope&&)      = delete;

  /** @brief Emit the dispatch count and restore the previous scope. */
  ~evidence_expr_dispatch_scope();

 private:
  detail::evidence_dispatch_context _previous;  ///< Scope restored on destruction.
  bool _is_active = false;                      ///< Whether the scope was installed.
};

/**
 * @brief Emit `gqe_evidence:expr_dispatch:<task label>:<ordinal>:<k>:<kind>` in the open scope.
 *
 * Inert outside an `evidence_expr_dispatch_scope`.
 *
 * @param[in] kind Dispatch kind, such as `compute_column` or `cast`.
 */
void evidence_expr_dispatch(char const* kind) noexcept;

/**
 * @brief Emit `gqe_evidence:expr_plan:<task label>:<ordinal>:<n>[:<kind>...]` at range start.
 *
 * Declares the dispatch sequence an expression evaluation will run, computed from the expression
 * tree and types before dispatching. `n` counts the mandatory kinds. A kind ending in `?` is
 * conditional and not counted, such as the trailing `cast?` whose need depends on the result type
 * cuDF produces. Inert when evidence is disabled.
 *
 * @param[in] ordinal Ordinal of the expression range.
 * @param[in] kinds Planned dispatch kinds in order.
 */
void evidence_expr_plan(std::uint64_t ordinal, std::span<char const* const> kinds) noexcept;

}  // namespace gqe::utility
