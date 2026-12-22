#pragma once

#include "model/Bfloat16.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace splash::model::nano {

inline uint32_t precision(const char *key, uint32_t alternate) {
  const char *value = std::getenv(key);
  if (!value) return 0;
  if (*value && !value[1] && (*value == '4' || *value == int('0' + alternate))) return *value - '0';
  throw std::invalid_argument(key);
}

// All offsets are multiples of 32 weights. Keep the low plane contiguous so
// Q4 and Q6 use the same load. Scales are rounded before fitting the codes.
template<unsigned Bits>
inline void pack(const uint16_t *src, uint8_t *low, uint8_t *high, uint16_t *scales, size_t count) noexcept {
  static_assert(Bits == 4 || Bits == 6 || Bits == 8);
  constexpr int limit = (1 << (Bits - 1)) - 1;
  for (size_t i = 0; i < count; i += 32) {
    float peak = 0;
    float x[32];
    for (unsigned j = 0; j < 32; ++j) {
      x[j] = widenBfloat16(src[i + j]);
      peak = std::max(peak, std::abs(x[j]));
    }
    const auto s = roundBfloat16(peak / float(limit));
    scales[i / 32] = s;
    const float inv = s ? 1.f / widenBfloat16(s) : 0.f;
    for (unsigned j = 0; j < 32; j += 4) {
      uint32_t q[4];
      for (unsigned k = 0; k < 4; ++k) {
        const int v = std::clamp(int(std::lround(x[j + k] * inv)), -limit, limit);
        if constexpr (Bits == 8) low[i + j + k] = static_cast<uint8_t>(v);
        else q[k] = static_cast<uint32_t>(v + limit + 1);
      }
      if constexpr (Bits < 8) {
        low[(i + j) / 2] = (q[0] & 15) | (q[1] << 4);
        low[(i + j) / 2 + 1] = (q[2] & 15) | (q[3] << 4);
        if constexpr (Bits == 6)
          high[(i + j) / 4] = (q[0] >> 4) | ((q[1] >> 4) << 2) | (q[2] & 48) | ((q[3] & 48) << 2);
      }
    }
  }
}

} // namespace splash::model::nano
