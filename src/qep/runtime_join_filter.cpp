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

#include <gqe/qep/runtime_join_filter.hpp>

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/evidence.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <stdexcept>
#include <utility>

namespace gqe::qep {

namespace {

/// The host value of one `cudf::minmax` scalar of a supported key type.
runtime_join_filter::bound host_bound(cudf::scalar const& value, cuda::stream_ref stream)
{
  switch (value.type().id()) {
    case cudf::type_id::INT32:
      return static_cast<cudf::numeric_scalar<std::int32_t> const&>(value).value(stream);
    case cudf::type_id::INT64:
      return static_cast<cudf::numeric_scalar<std::int64_t> const&>(value).value(stream);
    case cudf::type_id::TIMESTAMP_DAYS:
      return static_cast<cudf::timestamp_scalar<cudf::timestamp_D> const&>(value).value(stream);
    case cudf::type_id::STRING:
      return static_cast<cudf::string_scalar const&>(value).to_string(stream);
    default: break;
  }
  throw std::logic_error("runtime_join_filter: unsupported bound type");
}

/// A literal of one bound.
std::shared_ptr<gqe::expression> bound_literal(runtime_join_filter::bound const& value)
{
  return std::visit(
    [](auto const& v) -> std::shared_ptr<gqe::expression> {
      using value_type = std::decay_t<decltype(v)>;
      return std::make_shared<gqe::literal_expression<value_type>>(v);
    },
    value);
}

}  // namespace

runtime_join_filter::runtime_join_filter(cudf::data_type key_type,
                                         cudf::size_type build_key_position)
  : _key_type{key_type}, _build_key_position{build_key_position}
{
  GQE_EXPECTS(
    supports(key_type), "runtime_join_filter: unsupported key type", std::invalid_argument);
  GQE_EXPECTS(build_key_position >= 0,
              "runtime_join_filter: build key position must be non-negative",
              std::invalid_argument);
}

bool runtime_join_filter::supports(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::STRING: return true;
    default: return false;
  }
}

void runtime_join_filter::publish(std::optional<cudf::column_view> const& keys,
                                  cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(!keys.has_value() || keys->type() == _key_type,
              "runtime_join_filter::publish: key column type differs from the filter's key type",
              std::invalid_argument);
  // Opt-in evidence: one `minmax` site. `cudf::minmax` returns invalid scalars without a kernel for
  // an empty or entirely NULL column (reductions/minmax.cu), so that branch is skipped.
  bool const has_values = keys.has_value() && keys->size() > keys->null_count();
  utility::evidence_op_range evidence_minmax;
  if (utility::evidence_op_plan_active()) { evidence_minmax.open("minmax", !has_values); }
  std::optional<bounds> computed;
  if (has_values) {
    // A column with a non-null value has a valid minimum and maximum, so their validity is not
    // read back.
    auto const extremes = cudf::minmax(*keys, stream, mr);
    computed            = bounds{.min = host_bound(*extremes.first, stream),
                                 .max = host_bound(*extremes.second, stream)};
  }
  evidence_minmax.close();

  std::scoped_lock const guard{_mutex};
  if (_is_published) {
    // The single-publication invariant (see the class): a fold finalizes once. Any second
    // publication, with or without bounds, withdraws them for every later read.
    GQE_LOG_WARN("runtime_join_filter: published twice; withdrawing the bounds");
    _bounds.reset();
    return;
  }
  _is_published = true;
  _bounds       = std::move(computed);
}

void runtime_join_filter::record_use(bool applied,
                                     std::uint64_t partitions_total,
                                     std::uint64_t partitions_kept,
                                     std::uint64_t rows_total,
                                     std::uint64_t rows_kept) const
{
  std::scoped_lock const guard{_mutex};
  if (!applied) {
    ++_statistics.unapplied_reads;
    return;
  }
  ++_statistics.applied_reads;
  _statistics.partitions_total += partitions_total;
  _statistics.partitions_kept += partitions_kept;
  _statistics.rows_total += rows_total;
  _statistics.rows_kept += rows_kept;
}

runtime_join_filter::use_statistics runtime_join_filter::statistics() const
{
  std::scoped_lock const guard{_mutex};
  return _statistics;
}

std::optional<runtime_join_filter::bounds> runtime_join_filter::published() const
{
  std::scoped_lock const guard{_mutex};
  return _bounds;
}

std::unique_ptr<gqe::expression> runtime_join_filter::predicate(
  cudf::size_type table_column_index) const
{
  auto const value = published();
  if (!value.has_value()) { return nullptr; }
  // One column node per comparison: the zone-map transformer chooses MIN or MAX per node.
  return std::make_unique<gqe::logical_and_expression>(
    std::make_shared<gqe::greater_equal_expression>(
      std::make_shared<gqe::column_reference_expression>(table_column_index),
      bound_literal(value->min)),
    std::make_shared<gqe::less_equal_expression>(
      std::make_shared<gqe::column_reference_expression>(table_column_index),
      bound_literal(value->max)));
}

}  // namespace gqe::qep
