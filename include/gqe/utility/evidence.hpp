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

#include <array>
#include <cstddef>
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
 * tasks, expressions, and host-side paths. It is disabled unless the environment variable
 * `GQE_EVIDENCE` equals `1` when `evidence_enabled` is first called. The value is read once per
 * process.
 *
 * # Naming scheme
 *
 * Every message consists of fields separated by `:`. Only the last field may itself contain `:`
 * characters, for example a demangled C++ type name.
 *
 * - Marks have the form `gqe_evidence:<category>[:<detail>]`.
 * - Ranges have the form `<kind>:<field>...`, for example `gqe_task:<key>:<phase>:<type>` or
 *   `gqe_expr:<expression type>:<path>`.
 *
 * # Failure isolation
 *
 * Every function in this header is `noexcept` and catches all exceptions internally. A failed
 * allocation or NVTX call drops the evidence record and never changes engine control flow. When
 * evidence is disabled, no message is built and no NVTX call is made.
 */

namespace gqe::utility {

// ----- Configuration -----

/**
 * @brief Whether evidence instrumentation is enabled for this process.
 *
 * Reads `GQE_EVIDENCE` once, on the first call, and caches the result. Initialization of the
 * cached value is thread-safe.
 */
[[nodiscard]] bool evidence_enabled() noexcept;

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

}  // namespace detail

// ----- Marks and ranges -----

/**
 * @brief Emit the NVTX mark `gqe_evidence:<category>[:<detail>]` in the GQE domain when enabled.
 *
 * The detail field and its separator are omitted when `detail` is empty.
 *
 * @param[in] category Evidence category. Must not be null and must not contain `:`.
 * @param[in] detail Optional detail.
 */
void evidence_mark(char const* category, std::string_view detail = {}) noexcept;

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

/**
 * @brief Thread-local NVTX range in the GQE domain whose message is built only when enabled.
 *
 * The message joins the constructor arguments with `:`. The range is pushed in the constructor
 * and popped in the destructor on the same thread, as for `nvtx_scoped_range`. When evidence is
 * disabled, or building the message fails, the object is inert.
 *
 * The message string only needs to live through the push call because NVTX copies the payload.
 * The object stores no reference to its arguments.
 */
class evidence_range {
 public:
  /**
   * @brief Push the range `<parts[0]>:<parts[1]>:...` when evidence is enabled.
   *
   * @tparam Parts Types convertible to `std::string_view`, such as string literals, `std::string`,
   * and `std::string_view`. The constraint keeps the constructor from matching other types.
   *
   * @param[in] parts The message fields in order.
   */
  template <typename... Parts>
    requires(sizeof...(Parts) > 0 &&
             // Each field must be viewable as characters without allocation.
             (std::is_convertible_v<Parts const&, std::string_view> && ...))
  explicit evidence_range(Parts const&... parts) noexcept
  {
    if (!evidence_enabled()) { return; }
    std::array<std::string_view, sizeof...(Parts)> const fields{std::string_view(parts)...};
    push(std::span<std::string_view const>(fields));
  }

  evidence_range(evidence_range const&)            = delete;
  evidence_range& operator=(evidence_range const&) = delete;
  evidence_range(evidence_range&&)                 = delete;
  evidence_range& operator=(evidence_range&&)      = delete;

  /** @brief Pop the range if it was pushed. */
  ~evidence_range() = default;

 private:
  /** @brief Build the message and push the range. Leaves the object inert on failure. */
  void push(std::span<std::string_view const> fields) noexcept;

  std::optional<nvtx_scoped_range> _range;  ///< Engaged exactly when a range was pushed.
};

}  // namespace gqe::utility
