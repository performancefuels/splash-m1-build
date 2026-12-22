#pragma once

#include "metal/abi/LatentExperts.h"
#include <arm_neon.h>
#include <array>
#include <cstring>

namespace splash::model::nano {

// A 32-weight group uses 12 bytes of 3-bit indices, its original E8M0
// scale and a four-bit palette number. Pages on disk are smaller; GPU
// slots and both MXFP4 kernels retain the stock ABI.
inline constexpr unsigned blocks = LATENT_W1_SCALES_BYTES;
inline constexpr unsigned matrixBytes = blocks * 13 + blocks / 2;
inline constexpr unsigned expertBytes = matrixBytes * 2;
static_assert(expertBytes % 16384 == 0 && blocks == LATENT_W2_SCALES_BYTES);
inline constexpr int units[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
inline constexpr auto palette = [] {
  std::array<std::array<uint8_t, 8>, 16> p{};
  // Positive magnitudes of symmetric pairs, plus a signed fourth tail.
  constexpr uint8_t shapes[][4] = {{1,2,4,6},{1,3,5,7},{2,4,6,7},{1,3,6,7},
                                    {2,5,7,3},{1,4,7,2},{2,4,7,6},{1,2,3,5}};
  for (unsigned i = 0; i < 16; ++i) {
    const auto &s = shapes[i / 2];
    for (unsigned j = 0; j < 3; ++j) {
      p[i][1 + 2*j] = s[j];
      p[i][2 + 2*j] = s[j] + 8;
    }
    p[i][7] = s[3] + (i % 2) * 8;
  }
  return p;
}();

inline void encodeExpert(const uint8_t *src, uint8_t *dst) noexcept {
  struct Maps { uint8_t error[16][16]{}, choice[16][16]{}; };
  static constexpr auto maps = [] {
    Maps t;
    for (unsigned d = 0; d < 16; ++d) for (unsigned v = 0; v < 16; ++v) {
      int best = 256;
      for (unsigned k = 0; k < 8; ++k) {
        const int delta = units[v] - units[palette[d][k]];
        if (delta*delta < best) {
          best = delta*delta;
          t.error[d][v] = best;
          t.choice[d][v] = k;
        }
      }
    }
    return t;
  }();
  for (unsigned m = 0; m < 2; ++m, src += LATENT_W2_CODES_OFF, dst += matrixBytes) {
    std::memcpy(dst + 12*blocks, src + 16*blocks, blocks);
    for (unsigned i = 0; i < blocks; ++i) {
      const auto values = vld1q_u8(src + 16*i);
      const auto lo = vandq_u8(values, vdupq_n_u8(15)), hi = vshrq_n_u8(values, 4);
      unsigned best = ~0u, d = 0;
      for (unsigned k = 0; k < 16; ++k) {
        const auto errors = vld1q_u8(maps.error[k]);
        const unsigned e = vaddlvq_u8(vaddq_u8(vqtbl1q_u8(errors, lo), vqtbl1q_u8(errors, hi)));
        if (e < best) { best = e; d = k; }
      }
      auto &id = dst[13*blocks + i/2];
      if (i % 2) id |= d << 4;
      else id = d;
      const auto map = vld1q_u8(maps.choice[d]);
      const auto q = vreinterpretq_u32_u8(vorrq_u8(vqtbl1q_u8(map, lo), vshlq_n_u8(vqtbl1q_u8(map, hi), 4)));
      uint32_t words[3];
      for (unsigned j = 0; j < 3; ++j) words[j] = q[j] | ((q[3] << (3-j)) & 0x88888888u);
      std::memcpy(dst + 12*i, words, sizeof(words));
    }
  }
}

inline void expandExpert(uint8_t *slot) noexcept {
  // Reverse traversal permits uncached page-aligned reads directly into
  // the live slot. Only the palette IDs would be overwritten before use.
  uint8_t ids[blocks / 2];
  for (int m = 1; m >= 0; --m) {
    uint8_t *src = slot + m * matrixBytes;
    uint8_t *dst = slot + m * LATENT_W2_CODES_OFF;
    std::memcpy(ids, src + 13*blocks, sizeof(ids));
    std::memcpy(dst + 16*blocks, src + 12*blocks, blocks);
    for (unsigned i = blocks; i-- > 0;) {
      const unsigned d = (ids[i/2] >> (4*(i%2))) & 15;
      const uint8x16_t lut = vcombine_u8(vld1_u8(palette[d].data()), vdup_n_u8(0));
      uint32_t w[3];
      std::memcpy(w, src + 12*i, sizeof(w));
      const uint32_t last = ((w[0] & 0x88888888u) >> 3) | ((w[1] & 0x88888888u) >> 2) | ((w[2] & 0x88888888u) >> 1);
      const auto q = vreinterpretq_u8_u32(uint32x4_t{w[0], w[1], w[2], last});
      const auto mask = vdupq_n_u8(7);
      const auto lo = vqtbl1q_u8(lut, vandq_u8(q, mask));
      const auto hi = vqtbl1q_u8(lut, vandq_u8(vshrq_n_u8(q, 4), mask));
      vst1q_u8(dst + 16*i, vorrq_u8(lo, vshlq_n_u8(hi, 4)));
    }
  }
}

} // namespace splash::model::nano
