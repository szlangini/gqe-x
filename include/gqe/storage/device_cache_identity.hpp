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

#pragma once

#include <gqe/utility/uuid.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace gqe::storage {

/**
 * @brief Identity of the stored contents of one table, as one execution received them.
 *
 * The node manager sends `table_id` and `storage_revision` in the table's storage descriptor.
 * Every reader-visible change of a shared in-memory table advances `storage_revision`, and a
 * dropped and re-created table gets a new `table_id`. Together with the row groups a read covers,
 * the pair therefore names the bytes that the read returns. The device column cache keys its
 * entries on it (see `gqe::storage::device_column_cache`).
 */
struct device_cache_table_identity {
  utility::uuid table_id;  ///< Catalog registration of the table.

  std::uint64_t storage_revision{};  ///< Revision of the table's reader-visible storage.

  /// The output positions of one read whose column other read relations of the same plan also
  /// project. Their first read may fill the cache, because the plan proves the repeat. Set per
  /// read by QEP lowering; not part of the table's identity.
  std::vector<std::size_t> repeated_positions;

  bool operator==(device_cache_table_identity const&) const = default;
};

/**
 * @brief The client request one execution belongs to, as the device column cache scopes entries.
 *
 * The node manager sends the same `id` with every execution of one client query and sets
 * `is_final` on the last one. A query with a recursive CTE sends no scope with any execution: it
 * bypasses the cache (see `device_column_cache`).
 */
struct device_cache_scope {
  utility::uuid id;  ///< The request's scope id.

  bool is_final = false;  ///< Whether this is the request's last execution.

  /// Whether the node manager runs this execution's plan repeatedly within the request, so that
  /// its reads may fill on their first read. Currently never set: recursive requests bypass the
  /// cache.
  bool is_repeating_plan = false;

  bool operator==(device_cache_scope const&) const = default;
};

/**
 * @brief A source task whose output columns the device column cache may share within a request.
 *
 * QEP lowering sets the identity on in-memory read tasks whose table the node manager marked as
 * cacheable. Tasks without an identity never use the cache.
 */
class device_cacheable_source {
 public:
  virtual ~device_cacheable_source() = default;

  /**
   * @brief Set the identity of the table this source reads, or clear it.
   *
   * @param[in] identity The identity from the execution's storage descriptor.
   */
  virtual void set_device_cache_identity(
    std::optional<device_cache_table_identity> identity) noexcept = 0;
};

}  // namespace gqe::storage
