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

#include <gqe/storage/lightweight_codec.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace gqe::storage::lwc {

char const* scheme_name(scheme s) noexcept
{
  switch (s) {
    case scheme::plain: return "plain";
    case scheme::constant: return "const";
    case scheme::frame: return "for";
    case scheme::dict: return "dict";
    case scheme::alp: return "alp";
    case scheme::s_dict: return "s_dict";
    case scheme::s_for: return "s_for";
  }
  return "unknown";
}

namespace {

[[nodiscard]] std::uint64_t align8(std::uint64_t n) noexcept { return (n + 7) / 8 * 8; }

/**
 * @brief Append `count` values of `bits` bits, produced by `value(i)`, as whole 64-bit words.
 *
 * `value` is called for every `i` in order, also when `bits` is 0 (it may have side effects, such
 * as collecting ALP exceptions).
 */
template <class Value>
void pack_into(std::vector<std::byte>& out, std::uint64_t count, unsigned bits, Value&& value)
{
  auto const bytes = packed_bytes(count, bits);
  auto const start = out.size();
  out.resize(start + bytes, std::byte{0});
  if (bits == 0) {
    for (std::uint64_t i = 0; i < count; ++i) {
      static_cast<void>(value(i));
    }
    return;
  }
  auto* words      = reinterpret_cast<std::uint64_t*>(out.data() + start);
  auto const mask  = bits == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bits) - 1;
  for (std::uint64_t i = 0; i < count; ++i) {
    auto const v     = value(i) & mask;
    auto const bit   = i * bits;
    auto const word  = bit >> 6;
    auto const shift = static_cast<unsigned>(bit & 63);
    words[word] |= v << shift;
    if (shift + bits > 64) { words[word + 1] |= v >> (64 - shift); }
  }
}

/// Raw `width`-byte value `i`, zero-extended.
[[nodiscard]] std::uint64_t raw_at(std::byte const* data, unsigned width, std::uint64_t i) noexcept
{
  return load_bits(data + i * width, width);
}

/// `raw` as an ordered key: sign-extended for signed integers.
[[nodiscard]] std::int64_t signed_of(std::uint64_t raw, unsigned width) noexcept
{
  if (width >= 8) { return static_cast<std::int64_t>(raw); }
  auto const shift = 64 - 8 * width;
  return static_cast<std::int64_t>(raw << shift) >> shift;
}

/// One encoded partition before concatenation.
struct partition_result {
  partition_header header{};
  std::vector<std::byte> payload;
};

/// Open-addressing set of 64-bit keys with a size bound: `insert` fails once the bound is passed.
class bounded_key_set {
 public:
  explicit bounded_key_set(std::uint64_t bound) : _bound(bound)
  {
    std::uint64_t capacity = 16;
    while (capacity < 2 * (bound + 1)) {
      capacity <<= 1;
    }
    _slots.assign(capacity, 0);
    _used.assign(capacity, 0);
  }

  /// Insert `key`; false if the set would exceed its bound.
  bool insert(std::uint64_t key)
  {
    auto const mask = _slots.size() - 1;
    auto slot       = hash(key) & mask;
    while (_used[slot] != 0) {
      if (_slots[slot] == key) { return true; }
      slot = (slot + 1) & mask;
    }
    if (_size >= _bound) { return false; }
    _used[slot]  = 1;
    _slots[slot] = key;
    ++_size;
    return true;
  }

  /// Index of `key` in insertion order (only after `assign_codes`).
  [[nodiscard]] std::uint32_t code_of(std::uint64_t key) const
  {
    auto const mask = _slots.size() - 1;
    auto slot       = hash(key) & mask;
    while (_slots[slot] != key || _used[slot] == 0) {
      slot = (slot + 1) & mask;
    }
    return _codes[slot];
  }

  /// Give every key its code, in ascending key order, and return the keys in that order.
  std::vector<std::uint64_t> assign_codes()
  {
    std::vector<std::uint64_t> keys;
    keys.reserve(_size);
    for (std::size_t i = 0; i < _slots.size(); ++i) {
      if (_used[i] != 0) { keys.push_back(_slots[i]); }
    }
    std::sort(keys.begin(), keys.end());
    _codes.assign(_slots.size(), 0);
    for (std::size_t i = 0; i < _slots.size(); ++i) {
      if (_used[i] == 0) { continue; }
      _codes[i] = static_cast<std::uint32_t>(
        std::lower_bound(keys.begin(), keys.end(), _slots[i]) - keys.begin());
    }
    return keys;
  }

  [[nodiscard]] std::uint64_t size() const noexcept { return _size; }

 private:
  [[nodiscard]] static std::uint64_t hash(std::uint64_t key) noexcept
  {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
  }

  std::uint64_t _bound;
  std::uint64_t _size = 0;
  std::vector<std::uint64_t> _slots;
  std::vector<std::uint8_t> _used;
  std::vector<std::uint32_t> _codes;
};

/// The best ALP encoding of a FLOAT64 partition, if any.
struct alp_choice {
  int exponent             = -1;
  std::uint64_t bytes      = 0;
  std::int64_t min_k       = 0;
  unsigned bits            = 0;
  std::uint64_t exceptions = 0;
};

/// The ALP integer of `bits` at `e`, if `bits` round-trips exactly.
[[nodiscard]] bool alp_integer(std::uint64_t bits, int e, std::int64_t& k) noexcept
{
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  if (!std::isfinite(value)) { return false; }
  double const scaled = value * power_of_ten(e);
  if (!(std::fabs(scaled) < 9007199254740992.0)) { return false; }  // 2^53
  k = static_cast<std::int64_t>(std::nearbyint(scaled));
  return alp_value_bits(k, e) == bits;
}

[[nodiscard]] alp_choice choose_alp(std::byte const* data, std::uint64_t n)
{
  alp_choice best;
  if (n == 0) { return best; }
  // Exponent candidates from a sample: fewest exceptions, then the smallest exponents.
  auto const sample = std::min<std::uint64_t>(n, 1024);
  std::array<std::uint64_t, max_alp_exponent + 1> misses{};
  for (int e = 0; e <= max_alp_exponent; ++e) {
    for (std::uint64_t i = 0; i < sample; ++i) {
      std::int64_t k = 0;
      if (!alp_integer(raw_at(data, 8, i), e, k)) { ++misses[e]; }
    }
  }
  auto const fewest = *std::min_element(misses.begin(), misses.end());
  if (fewest * 4 > sample) { return best; }  // mostly exceptions: ALP cannot win
  int tried = 0;
  for (int e = 0; e <= max_alp_exponent && tried < 2; ++e) {
    if (misses[e] != fewest) { continue; }
    ++tried;
    std::int64_t min_k        = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_k        = std::numeric_limits<std::int64_t>::min();
    std::uint64_t exceptions  = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
      std::int64_t k = 0;
      if (alp_integer(raw_at(data, 8, i), e, k)) {
        min_k = std::min(min_k, k);
        max_k = std::max(max_k, k);
      } else {
        ++exceptions;
      }
    }
    if (exceptions == n) { continue; }
    auto const bits =
      bits_for(static_cast<std::uint64_t>(max_k) - static_cast<std::uint64_t>(min_k));
    auto const bytes = packed_bytes(n, bits) + align8(4 * exceptions) + 8 * exceptions;
    if (best.exponent < 0 || bytes < best.bytes) {
      best = {e, bytes, min_k, bits, exceptions};
    }
  }
  return best;
}

/// Bit-exact comparison of a fixed-width partition's re-decode with its input.
[[nodiscard]] bool verify_fixed(partition_result const& r,
                                std::byte const* data,
                                unsigned width,
                                std::vector<std::byte>& scratch)
{
  // The sections must lie inside the payload before anything is decoded from them.
  if (!fixed_header_valid(r.header, r.payload.size(), width)) { return false; }
  auto const bytes = static_cast<std::size_t>(r.header.num_rows) * width;
  scratch.resize(bytes);
  decode_fixed(r.header, r.payload.data(), width, scratch.data());
  return bytes == 0 || std::memcmp(scratch.data(), data, bytes) == 0;
}

[[nodiscard]] partition_result plain_fixed(std::byte const* data, std::uint64_t n, unsigned width)
{
  partition_result r;
  r.header.scheme_id     = static_cast<std::uint8_t>(scheme::plain);
  r.header.num_rows      = static_cast<std::uint32_t>(n);
  r.header.payload_bytes = align8(n * width);
  r.payload.assign(data, data + n * width);
  r.payload.resize(r.header.payload_bytes, std::byte{0});
  return r;
}

[[nodiscard]] partition_result encode_fixed_partition(std::byte const* data,
                                                      std::uint64_t n,
                                                      unsigned width,
                                                      value_kind kind,
                                                      encode_options const& options,
                                                      bool& fallback)
{
  fallback          = false;
  auto const plain  = n * width;
  auto const budget = static_cast<double>(plain) * (1.0 - options.min_saving);
  bool const is_int = kind == value_kind::signed_integer || kind == value_kind::unsigned_integer;

  // Statistics: min and max (integers), and whether all bits are equal.
  bool all_equal         = true;
  auto const first       = n > 0 ? raw_at(data, width, 0) : 0;
  std::int64_t smin      = std::numeric_limits<std::int64_t>::max();
  std::int64_t smax      = std::numeric_limits<std::int64_t>::min();
  std::uint64_t umin     = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t umax     = 0;
  for (std::uint64_t i = 0; i < n; ++i) {
    auto const raw = raw_at(data, width, i);
    all_equal      = all_equal && raw == first;
    if (kind == value_kind::signed_integer) {
      auto const v = signed_of(raw, width);
      smin         = std::min(smin, v);
      smax         = std::max(smax, v);
    } else {
      umin = std::min(umin, raw);
      umax = std::max(umax, raw);
    }
  }

  enum class pick { plain, constant, frame, dict, alp };
  pick choice              = pick::plain;
  std::uint64_t best_bytes = plain;
  auto const consider      = [&](pick p, std::uint64_t bytes) {
    if (bytes < best_bytes) {
      choice     = p;
      best_bytes = bytes;
    }
  };

  if (n > 0 && all_equal) { consider(pick::constant, 0); }

  std::uint64_t for_base = 0;
  unsigned for_bits      = 64;
  if (n > 0 && is_int && choice != pick::constant) {
    if (kind == value_kind::signed_integer) {
      for_base = static_cast<std::uint64_t>(smin);
      for_bits = bits_for(static_cast<std::uint64_t>(smax) - static_cast<std::uint64_t>(smin));
    } else {
      for_base = umin;
      for_bits = bits_for(umax - umin);
    }
    consider(pick::frame, packed_bytes(n, for_bits));
  }

  alp_choice alp;
  if (n > 0 && kind == value_kind::float64 && choice != pick::constant) {
    alp = choose_alp(data, n);
    if (alp.exponent >= 0) { consider(pick::alp, alp.bytes); }
  }

  // Dictionary: bounded so that its values alone stay below the best size found so far.
  std::vector<std::uint64_t> dict_keys;
  bounded_key_set* dict_set = nullptr;
  std::unique_ptr<bounded_key_set> set_storage;
  if (n > 1 && choice != pick::constant) {
    auto const bound = std::min<std::uint64_t>(
      {static_cast<std::uint64_t>(max_fixed_dict_size), n, best_bytes / width});
    if (bound >= 2) {
      set_storage = std::make_unique<bounded_key_set>(bound);
      bool fits   = true;
      for (std::uint64_t i = 0; i < n && fits; ++i) {
        fits = set_storage->insert(raw_at(data, width, i));
      }
      if (fits) {
        auto const d     = set_storage->size();
        auto const bytes = align8(d * width) + packed_bytes(n, bits_for(d - 1));
        // Tie order CONST, FOR, DICT, ALP: a dictionary as small as ALP replaces it.
        if (bytes < best_bytes || (bytes == best_bytes && choice == pick::alp)) {
          choice     = pick::dict;
          best_bytes = bytes;
        }
        dict_set = set_storage.get();
      }
    }
  }

  // Incompressible fallback: the directory entry counts against the saving.
  if (choice != pick::plain &&
      static_cast<double>(best_bytes + sizeof(partition_header)) > budget) {
    choice = pick::plain;
  }

  partition_result r;
  auto& h    = r.header;
  h.num_rows = static_cast<std::uint32_t>(n);
  switch (choice) {
    case pick::plain: return plain_fixed(data, n, width);
    case pick::constant:
      h.scheme_id = static_cast<std::uint8_t>(scheme::constant);
      h.base      = first;
      break;
    case pick::frame:
      h.scheme_id = static_cast<std::uint8_t>(scheme::frame);
      h.base      = for_base;
      h.bit_width = static_cast<std::uint8_t>(for_bits);
      pack_into(r.payload, n, for_bits, [&](std::uint64_t i) {
        auto const raw = raw_at(data, width, i);
        auto const v   = kind == value_kind::signed_integer
                           ? static_cast<std::uint64_t>(signed_of(raw, width))
                           : raw;
        return v - for_base;
      });
      break;
    case pick::dict: {
      h.scheme_id     = static_cast<std::uint8_t>(scheme::dict);
      dict_keys       = dict_set->assign_codes();
      auto const d    = dict_keys.size();
      h.dict_size     = static_cast<std::uint32_t>(d);
      h.bit_width     = static_cast<std::uint8_t>(bits_for(d - 1));
      r.payload.resize(align8(d * width), std::byte{0});
      for (std::size_t k = 0; k < d; ++k) {
        for (unsigned b = 0; b < width; ++b) {
          r.payload[k * width + b] = static_cast<std::byte>((dict_keys[k] >> (8 * b)) & 0xff);
        }
      }
      h.section1 = r.payload.size();
      pack_into(r.payload, n, h.bit_width, [&](std::uint64_t i) {
        return static_cast<std::uint64_t>(dict_set->code_of(raw_at(data, width, i)));
      });
      break;
    }
    case pick::alp: {
      h.scheme_id      = static_cast<std::uint8_t>(scheme::alp);
      h.exponent       = static_cast<std::int8_t>(alp.exponent);
      h.base           = static_cast<std::uint64_t>(alp.min_k);
      h.bit_width      = static_cast<std::uint8_t>(alp.bits);
      h.num_exceptions = static_cast<std::uint32_t>(alp.exceptions);
      std::vector<std::uint32_t> exception_rows;
      std::vector<std::uint64_t> exception_bits;
      exception_rows.reserve(alp.exceptions);
      exception_bits.reserve(alp.exceptions);
      pack_into(r.payload, n, alp.bits, [&](std::uint64_t i) {
        std::int64_t k = 0;
        auto const raw = raw_at(data, 8, i);
        if (alp_integer(raw, alp.exponent, k)) {
          return static_cast<std::uint64_t>(k) - h.base;
        }
        exception_rows.push_back(static_cast<std::uint32_t>(i));
        exception_bits.push_back(raw);
        return std::uint64_t{0};
      });
      h.section1 = r.payload.size();
      r.payload.resize(h.section1 + align8(4 * exception_rows.size()), std::byte{0});
      if (!exception_rows.empty()) {
        std::memcpy(r.payload.data() + h.section1, exception_rows.data(), 4 * exception_rows.size());
      }
      h.section2 = r.payload.size();
      r.payload.resize(h.section2 + 8 * exception_bits.size(), std::byte{0});
      if (!exception_bits.empty()) {
        std::memcpy(r.payload.data() + h.section2, exception_bits.data(), 8 * exception_bits.size());
      }
      break;
    }
  }
  r.payload.resize(align8(r.payload.size()), std::byte{0});
  h.payload_bytes = r.payload.size();

  std::vector<std::byte> scratch;
  if (!verify_fixed(r, data, width, scratch)) {
    fallback = true;
    return plain_fixed(data, n, width);
  }
  return r;
}

/// Partition-local offset `i` of a string partition that starts at row `start`.
struct offsets_reader {
  void const* offsets;
  bool wide;
  [[nodiscard]] std::int64_t at(std::uint64_t i) const noexcept
  {
    return wide ? static_cast<std::int64_t const*>(offsets)[i]
                : static_cast<std::int64_t>(static_cast<std::int32_t const*>(offsets)[i]);
  }
};

[[nodiscard]] partition_result s_for_partition(std::byte const* chars,
                                               offsets_reader const& offsets,
                                               std::uint64_t start,
                                               std::uint64_t n)
{
  partition_result r;
  auto& h            = r.header;
  auto const first   = offsets.at(start);
  auto const total   = static_cast<std::uint64_t>(offsets.at(start + n) - first);
  h.scheme_id        = static_cast<std::uint8_t>(scheme::s_for);
  h.num_rows         = static_cast<std::uint32_t>(n);
  h.chars_bytes      = total;
  h.bit_width        = static_cast<std::uint8_t>(bits_for(total));
  pack_into(r.payload, n + 1, h.bit_width, [&](std::uint64_t i) {
    return static_cast<std::uint64_t>(offsets.at(start + i) - first);
  });
  h.section1 = r.payload.size();
  r.payload.insert(r.payload.end(), chars + first, chars + first + total);
  r.payload.resize(align8(r.payload.size()), std::byte{0});
  h.payload_bytes = r.payload.size();
  return r;
}

[[nodiscard]] bool verify_strings(partition_result const& r,
                                  std::byte const* chars,
                                  offsets_reader const& offsets,
                                  std::uint64_t start)
{
  if (!string_header_valid(r.header, r.payload.size())) { return false; }
  std::vector<std::int64_t> out_offsets;
  std::vector<std::byte> out_chars;
  decode_strings(r.header, r.payload.data(), out_offsets, out_chars);
  auto const n     = static_cast<std::uint64_t>(r.header.num_rows);
  auto const first = offsets.at(start);
  for (std::uint64_t i = 0; i <= n; ++i) {
    if (out_offsets[i] != offsets.at(start + i) - first) { return false; }
  }
  auto const total = static_cast<std::size_t>(offsets.at(start + n) - first);
  return out_chars.size() == total &&
         (total == 0 || std::memcmp(out_chars.data(), chars + first, total) == 0);
}

[[nodiscard]] partition_result encode_string_partition(std::byte const* chars,
                                                       offsets_reader const& offsets,
                                                       std::uint64_t start,
                                                       std::uint64_t n,
                                                       encode_options const& options,
                                                       bool& fallback)
{
  fallback       = false;
  auto s_for     = s_for_partition(chars, offsets, start, n);
  auto const ref = s_for.header.payload_bytes;
  auto const budget = static_cast<double>(ref) * (1.0 - options.min_saving);

  // Dictionary of distinct strings, in order of first appearance, bounded by the S_FOR size.
  if (n > 1) {
    auto const* base = reinterpret_cast<char const*>(chars);
    std::unordered_map<std::string_view, std::uint32_t> codes;
    codes.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(n, 1u << 16)));
    std::vector<std::string_view> entries;
    std::vector<std::uint32_t> row_codes(n);
    std::uint64_t dict_chars = 0;
    bool fits                = true;
    for (std::uint64_t i = 0; i < n && fits; ++i) {
      auto const b = offsets.at(start + i);
      auto const e = offsets.at(start + i + 1);
      std::string_view const value(base + b, static_cast<std::size_t>(e - b));
      auto [it, inserted] = codes.try_emplace(value, static_cast<std::uint32_t>(entries.size()));
      if (inserted) {
        entries.push_back(value);
        dict_chars += value.size();
        fits = static_cast<double>(dict_chars) < budget;
      }
      row_codes[i] = it->second;
    }
    if (fits) {
      auto const d         = static_cast<std::uint64_t>(entries.size());
      auto const aux_bits  = bits_for(dict_chars);
      auto const code_bits = bits_for(d - 1);
      auto const bytes =
        packed_bytes(d + 1, aux_bits) + packed_bytes(n, code_bits) + align8(dict_chars);
      if (static_cast<double>(bytes + sizeof(partition_header)) <= budget) {
        partition_result r;
        auto& h       = r.header;
        h.scheme_id   = static_cast<std::uint8_t>(scheme::s_dict);
        h.num_rows    = static_cast<std::uint32_t>(n);
        h.dict_size   = static_cast<std::uint32_t>(d);
        h.aux_bits    = static_cast<std::uint8_t>(aux_bits);
        h.bit_width   = static_cast<std::uint8_t>(code_bits);
        h.chars_bytes = s_for.header.chars_bytes;
        std::vector<std::uint64_t> entry_offsets(d + 1, 0);
        for (std::uint64_t k = 0; k < d; ++k) {
          entry_offsets[k + 1] = entry_offsets[k] + entries[k].size();
        }
        pack_into(r.payload, d + 1, aux_bits, [&](std::uint64_t k) { return entry_offsets[k]; });
        h.section1 = r.payload.size();
        pack_into(r.payload, n, code_bits, [&](std::uint64_t i) {
          return static_cast<std::uint64_t>(row_codes[i]);
        });
        h.section2 = r.payload.size();
        for (auto const& entry : entries) {
          auto const* p = reinterpret_cast<std::byte const*>(entry.data());
          r.payload.insert(r.payload.end(), p, p + entry.size());
        }
        r.payload.resize(align8(r.payload.size()), std::byte{0});
        h.payload_bytes = r.payload.size();
        if (verify_strings(r, chars, offsets, start)) { return r; }
        fallback = true;
      }
    }
  }
  if (!verify_strings(s_for, chars, offsets, start)) {
    throw std::logic_error("lightweight codec: the plain string encoding does not round-trip");
  }
  return s_for;
}

/// Run `work(p)` for every partition `p < count` on up to `threads` threads.
template <class Work>
void parallel_partitions(std::uint64_t count, unsigned threads, Work&& work)
{
  if (threads == 0) {
    threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
  }
  threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, count));
  if (threads <= 1) {
    for (std::uint64_t p = 0; p < count; ++p) {
      work(p);
    }
    return;
  }
  std::atomic<std::uint64_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  std::vector<std::thread> pool;
  pool.reserve(threads);
  // A worker that cannot be created stops the others and is reported after they are joined, so
  // no joinable thread is destroyed (which would terminate the process).
  auto const join_all = [&] {
    for (auto& thread : pool) {
      if (thread.joinable()) { thread.join(); }
    }
  };
  for (unsigned t = 0; t < threads; ++t) {
    try {
      pool.emplace_back([&] {
        for (auto p = next.fetch_add(1); p < count; p = next.fetch_add(1)) {
          try {
            work(p);
          } catch (...) {
            std::scoped_lock lock(error_mutex);
            if (!error) { error = std::current_exception(); }
            next.store(count);
          }
        }
      });
    } catch (...) {
      next.store(count);
      join_all();
      throw;
    }
  }
  join_all();
  if (error) { std::rethrow_exception(error); }
}

/// Concatenate the partitions' payloads into `out`, setting their payload offsets.
void assemble(std::vector<partition_result>& parts, encoded_column& out)
{
  std::uint64_t total = 0;
  for (auto const& part : parts) {
    total += part.payload.size();
  }
  out.payload.reserve(total);
  out.headers.reserve(parts.size());
  for (auto& part : parts) {
    part.header.payload_offset = out.payload.size();
    out.payload.insert(out.payload.end(), part.payload.begin(), part.payload.end());
    out.headers.push_back(part.header);
    ++out.scheme_counts[part.header.scheme_id];
    std::vector<std::byte>().swap(part.payload);
  }
}

[[nodiscard]] std::uint64_t num_partitions(std::uint64_t rows, std::uint64_t partition_size)
{
  if (partition_size == 0) {
    throw std::invalid_argument("lightweight codec: the partition size must be positive");
  }
  return (rows + partition_size - 1) / partition_size;
}

}  // namespace

encoded_column encode_fixed(std::byte const* data,
                            std::uint64_t rows,
                            unsigned width,
                            value_kind kind,
                            std::uint64_t partition_size,
                            encode_options const& options)
{
  if (width != 1 && width != 2 && width != 4 && width != 8) {
    throw std::invalid_argument("lightweight codec: fixed width must be 1, 2, 4 or 8 bytes");
  }
  if (kind == value_kind::float64 && width != 8) {
    throw std::invalid_argument("lightweight codec: FLOAT64 needs 8-byte values");
  }
  if (partition_size > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("lightweight codec: partition size exceeds 32 bits");
  }
  encoded_column out;
  out.rows        = rows;
  out.plain_bytes = rows * width;
  auto const count = num_partitions(rows, partition_size);
  std::vector<partition_result> parts(count);
  std::atomic<std::uint64_t> fallbacks{0};
  parallel_partitions(count, options.threads, [&](std::uint64_t p) {
    auto const start = p * partition_size;
    auto const n     = std::min(partition_size, rows - start);
    bool fallback    = false;
    parts[p] = encode_fixed_partition(data + start * width, n, width, kind, options, fallback);
    if (fallback) { fallbacks.fetch_add(1); }
  });
  out.verify_fallbacks = fallbacks.load();
  assemble(parts, out);
  return out;
}

encoded_column encode_strings(std::byte const* chars,
                              void const* offsets,
                              bool offsets64,
                              std::uint64_t rows,
                              std::uint64_t partition_size,
                              encode_options const& options)
{
  if (partition_size > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("lightweight codec: partition size exceeds 32 bits");
  }
  offsets_reader const reader{offsets, offsets64};
  encoded_column out;
  out.rows = rows;
  if (rows > 0) {
    out.chars_bytes = static_cast<std::uint64_t>(reader.at(rows) - reader.at(0));
  }
  out.plain_bytes  = 4 * (rows + 1) + out.chars_bytes;
  auto const count = num_partitions(rows, partition_size);
  std::vector<partition_result> parts(count);
  std::atomic<std::uint64_t> fallbacks{0};
  parallel_partitions(count, options.threads, [&](std::uint64_t p) {
    auto const start = p * partition_size;
    auto const n     = std::min(partition_size, rows - start);
    bool fallback    = false;
    parts[p]         = encode_string_partition(chars, reader, start, n, options, fallback);
    if (fallback) { fallbacks.fetch_add(1); }
  });
  out.verify_fallbacks = fallbacks.load();
  assemble(parts, out);
  return out;
}

namespace {

/// Whether `[offset, offset + length)` lies inside `[0, limit)`, without unsigned wraparound.
[[nodiscard]] constexpr bool within(std::uint64_t offset,
                                    std::uint64_t length,
                                    std::uint64_t limit) noexcept
{
  return offset <= limit && length <= limit - offset;
}

}  // namespace

bool fixed_header_valid(partition_header const& h,
                        std::uint64_t payload_size,
                        unsigned width) noexcept
{
  // All products below are of a 32-bit count and a factor of at most 8: no overflow.
  auto const n = static_cast<std::uint64_t>(h.num_rows);
  if (h.payload_bytes != payload_size || h.bit_width > 64) { return false; }
  switch (h.kind()) {
    case scheme::plain: return within(0, n * width, payload_size);
    case scheme::constant: return true;
    case scheme::frame: return within(0, packed_bytes(n, h.bit_width), payload_size);
    case scheme::dict:
      return h.dict_size > 0 && h.bit_width >= bits_for(h.dict_size - 1) &&
             h.section1 % 8 == 0 && within(0, std::uint64_t{h.dict_size} * width, h.section1) &&
             within(h.section1, packed_bytes(n, h.bit_width), payload_size);
    case scheme::alp:
      return width == 8 && h.exponent >= 0 && h.exponent <= max_alp_exponent &&
             h.num_exceptions <= n && h.section1 % 8 == 0 && h.section2 % 8 == 0 &&
             within(0, packed_bytes(n, h.bit_width), h.section1) &&
             within(h.section1, 4 * std::uint64_t{h.num_exceptions}, h.section2) &&
             within(h.section2, 8 * std::uint64_t{h.num_exceptions}, payload_size);
    default: return false;
  }
}

bool string_header_valid(partition_header const& h, std::uint64_t payload_size) noexcept
{
  auto const n = static_cast<std::uint64_t>(h.num_rows);
  if (h.payload_bytes != payload_size || h.bit_width > 64 || h.aux_bits > 64) { return false; }
  switch (h.kind()) {
    case scheme::s_for:
      return h.section1 % 8 == 0 && within(0, packed_bytes(n + 1, h.bit_width), h.section1) &&
             within(h.section1, h.chars_bytes, payload_size);
    case scheme::s_dict:
      return h.dict_size > 0 && h.bit_width >= bits_for(h.dict_size - 1) &&
             h.section1 % 8 == 0 &&
             within(0, packed_bytes(std::uint64_t{h.dict_size} + 1, h.aux_bits), h.section1) &&
             within(h.section1, packed_bytes(n, h.bit_width), h.section2) &&
             within(h.section2, 0, payload_size);
    default: return false;
  }
}

void decode_fixed(partition_header const& h,
                  std::byte const* payload,
                  unsigned width,
                  std::byte* out) noexcept
{
  auto const n = static_cast<std::uint64_t>(h.num_rows);
  if (h.kind() == scheme::plain) {
    if (n > 0) { std::memcpy(out, payload, n * width); }
    return;
  }
  for (std::uint64_t i = 0; i < n; ++i) {
    auto const bits = fixed_base_bits(h, payload, width, i);
    for (unsigned b = 0; b < width; ++b) {
      out[i * width + b] = static_cast<std::byte>((bits >> (8 * b)) & 0xff);
    }
  }
  if (h.kind() == scheme::alp) {
    auto const* rows = reinterpret_cast<std::uint32_t const*>(payload + h.section1);
    auto const* bits = reinterpret_cast<std::uint64_t const*>(payload + h.section2);
    for (std::uint32_t k = 0; k < h.num_exceptions; ++k) {
      std::memcpy(out + static_cast<std::uint64_t>(rows[k]) * 8, bits + k, 8);
    }
  }
}

void decode_strings(partition_header const& h,
                    std::byte const* payload,
                    std::vector<std::int64_t>& offsets,
                    std::vector<std::byte>& chars)
{
  auto const n = static_cast<std::uint64_t>(h.num_rows);
  offsets.assign(n + 1, 0);
  chars.clear();
  chars.reserve(static_cast<std::size_t>(h.chars_bytes));
  for (std::uint64_t i = 0; i < n; ++i) {
    std::uint64_t first  = 0;
    std::uint64_t length = 0;
    string_span(h, payload, i, first, length);
    chars.insert(chars.end(), payload + first, payload + first + length);
    offsets[i + 1] = offsets[i] + static_cast<std::int64_t>(length);
  }
}

}  // namespace gqe::storage::lwc
