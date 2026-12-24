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

#include <gqe/storage/descriptor.hpp>
#include <gqe/storage/table.hpp>
#include <gqe/storage/table_provider.hpp>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gqe {
class task_manager_context;
}

namespace gqe::task_manager {

/**
 * @brief Cache for remote shared tables.
 *
 * The cache persists across queries to avoid repeatedly mapping the same tables into the local
 * process. The task manager refreshes a cached table when the table descriptor changes.
 *
 * # Design Limitations
 *
 * To avoid the need for a cache coherence protocol, the design makes the following simplifying
 * assumptions:
 *
 * - Table mappings are explicitly allowed to become stale. The node manager is assumed to manage
 * table lifetimes and never execute a query plan that references non-existing table.
 * - Descriptors of client tables are only replaced, never deleted: a dropped client table stays
 * until a table of the same name replaces it, or the task manager process ends. The node manager
 * evicts the tables that it names once and drops (the temporary tables of recursive CTEs) through
 * @ref evict, so that they do not accumulate over the process's lifetime.
 */
class remote_table_cache : public storage::table_provider {
 public:
  /**
   * @brief Construct a new remote table cache.
   *
   * @param[in] ctx Task manager context used to construct in-memory tables.
   */
  explicit remote_table_cache(task_manager_context* ctx);

  /**
   * @brief Update the cache with a new set of descriptors.
   *
   * New descriptors are added to the cache. If an existing descriptor for a table has changed, the
   * cached table is evicted and eagerly recreated from the new descriptor.
   *
   * @param[in] descriptors The descriptors received from the node manager.
   */
  void update(std::vector<storage::descriptor> descriptors);

  /**
   * @brief Forget the tables `table_names`, which the node manager dropped.
   *
   * Their descriptors, the attached tables (this process's row-group wrappers) and their device
   * cache identities are removed, and their device column cache entries freed. Names that the
   * cache does not hold are ignored. A later descriptor of the same name is attached anew.
   *
   * @param[in] table_names The names of the dropped tables.
   */
  void evict(std::vector<std::string> const& table_names);

  /** @copydoc storage::table_provider::get_table */
  [[nodiscard]] std::shared_ptr<storage::table> get_table(
    std::string_view table_name) const override;

  /**
   * @brief The identity of a shared-memory table the node manager marked as device cacheable.
   *
   * @return `{table_id, storage_revision}` of the table's current descriptor, or empty for other
   * tables.
   */
  [[nodiscard]] std::optional<storage::device_cache_table_identity> device_cache_identity(
    std::string_view table_name) const override;

 private:
  task_manager_context* _ctx;
  std::unordered_set<storage::descriptor> _descriptors;
  std::unordered_map<std::string, std::shared_ptr<storage::table>> _tables;
  std::unordered_map<std::string, storage::device_cache_table_identity>
    _device_cache_identities;  ///< Cacheable tables of the current descriptors, by name.
};

}  // namespace gqe::task_manager
