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

#include <gqe/rpc/serialization/plan_message.hpp>

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>

#include <limits>

namespace gqe::rpc {

namespace {

[[nodiscard]] bool parse_with_limit(google::protobuf::MessageLite& message,
                                    google::protobuf::io::ZeroCopyInputStream& stream,
                                    int recursion_limit)
{
  google::protobuf::io::CodedInputStream coded(&stream);
  coded.SetRecursionLimit(recursion_limit);
  return message.ParseFromCodedStream(&coded) && coded.ConsumedEntireMessage();
}

}  // namespace

bool parse_plan_message(google::protobuf::MessageLite& message,
                        void const* data,
                        std::size_t size,
                        int recursion_limit)
{
  if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) { return false; }
  google::protobuf::io::ArrayInputStream stream(data, static_cast<int>(size));
  return parse_with_limit(message, stream, recursion_limit);
}

bool parse_plan_message(google::protobuf::MessageLite& message,
                        std::istream& input,
                        int recursion_limit)
{
  // An unopened or failed stream reads as empty, which is a valid (empty) proto3 message, and a
  // read error ends the stream early, which can leave a valid prefix. Accept only a stream that is
  // readable before the parse and ends at a clean end of file after it.
  if (!input.good()) { return false; }
  {
    google::protobuf::io::IstreamInputStream stream(&input);
    if (!parse_with_limit(message, stream, recursion_limit)) { return false; }
  }
  return input.eof() && !input.bad();
}

}  // namespace gqe::rpc
