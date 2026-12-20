// Local M2 trial. Keep the release kernel's accumulation order and bf16 boundaries.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/softcapped_swiglu.h"

namespace single_row {
constant uint routed [[function_constant(0)]];
constant uint tileRows [[function_constant(1)]];

// Let the release MMA take its normal payload and coefficient path for
// shared Q5_K, without loading an adjacent expert's activations.
struct LiveInput { device const bfloat *row; };
template <uint FM>
inline void load_inputs(LiveInput x, uint width, uint k, sgmatrix::Lane l, thread uint2 (&v)[FM][2]) {
  gguf_mma::load_live_inputs<FM>(x.row, width, k, l, 1, v);
}

inline float live_column(thread float2 (&acc)[gguf_mma::FN][1], uint lane) {
  // Each lane takes one output from the lane holding (fm = lane % 8, fn = 0).
  const ushort source = ushort(2 * (lane & 3) + 4 * (lane & 4));
  float value = 0;
#pragma unroll
  for (uint i = 0; i < gguf_mma::FN; ++i) {
    const float v = simd_shuffle(acc[i][0].x, source);
    if (i == lane / 8) value = v;
  }
  return value;
}

// Four lanes per column, each reading just the chunk its MMA fragment needs.
// Broadcast the live input rather than fetching seven neighbouring rows.
// No shared weight stage or barrier on the K loop.
template <class F, uint K>
inline float register_dot(device const bfloat *x, MoeGgufSegment s, uint origin, uint lane, threadgroup half2 *table) {
  constexpr uint groups = K / 32;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[gguf_mma::FN][1];
  gguf_mma::zero<1>(acc);
  for (uint g = 0; g < groups; ++g) {
    const uint at = g * 32 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
    const uint2 v = *reinterpret_cast<device const uint2 *>(x + at);
    uint2 inputs[1][2] = {{v, v}};
    half4 lo[gguf_mma::FN], hi[gguf_mma::FN];
#pragma unroll
    for (uint i = 0; i < gguf_mma::FN; ++i) {
      const uint col = origin + 8 * i + l.fm;
      const ulong w = quant_tile_index(col, g, groups);
      const ulong m = quant_tile_index(col, g / F::MetaGroups, groups / F::MetaGroups);
      const auto q = F::loadChunk(s.w0 + w * F::P0, s.w1 + w * F::P1, l.fn / 2);
      const auto meta = F::loadMeta(s.meta + m * F::MetaBytes);
      QuantCoef k;
      if constexpr (F::ScaleInChunk) k = F::coef(meta, q);
      else k = F::coef(meta, ushort(g % F::MetaGroups));
      dequant_chunk<F>(q, k, table, lo[i], hi[i]);
    }
    gguf_mma::mma_group<1>(inputs, [&](uint i, uint j) { return half2(lo[i][j], hi[i][j]); }, acc);
  }
  return live_column(acc, lane);
}

template <uint K>
inline float project(device const bfloat *x, MoeGgufSegment s, uint origin, uint lane, threadgroup half2 *table,
                     threadgroup half *stage, bool columnTile) {
  // The shared expert keeps the padded tile even when only row zero is live.
  // Match the stock tile's reduction order without reading the padding.
  if (columnTile && moe_mma_column_format(s.format, tileRows)) {
    float sums[1];
    if (s.format == FmtQ5K::Id)
      column_dot<FmtQ5K, 1, true>(x, 1, K, s.w0, s.w1, s.meta, origin + lane, 0, K / 32, table, sums);
    else
      column_dot<FmtIQ2XXS, 1, true>(x, 1, K, s.w0, s.w1, s.meta, origin + lane, 0, K / 32, table, sums);
    return sums[0];
  }
  if (s.format == FmtQ5K::Id) {
    float2 acc[gguf_mma::FN][1];
    gguf_mma::zero<1>(acc);
    gguf_mma::accumulate<FmtQ5K, 1>(LiveInput{x}, s.w0, s.w1, s.meta, K, origin, stage, table, lane, 0, K / 32, acc);
    return live_column(acc, lane);
  }
  if (routed == FmtIQ1M::Id) return register_dot<FmtIQ1M, K>(x, s, origin, lane, table);
  if (routed == FmtIQ2XS::Id) return register_dot<FmtIQ2XS, K>(x, s, origin, lane, table);
  return register_dot<FmtIQ2XXS, K>(x, s, origin, lane, table);
}
} // namespace single_row

kernel void ds1214_single_gate_up(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *counts [[buffer(2)]], device uchar *gw0 [[buffer(3)]], device uchar *gw1 [[buffer(4)]],
    device uchar *gm [[buffer(5)]], device uchar *uw0 [[buffer(6)]], device uchar *uw1 [[buffer(7)]],
    device uchar *um [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *scales [[buffer(11)]], constant MoeGgufGateUpParams &p [[buffer(12)]], constant ulong *chunks [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat gate[32];
  threadgroup half2 unused[1]; // No pair tables for the four supported formats.
  threadgroup half stage[2 * gguf_mma::kSimdgroupStage];
  const uint t = moe_first_tile(counts, p.tiles) + group.y;
  if (t >= moe_end_tile(counts, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const auto s = moe_gguf_segment<1>(tile.expert, p.experts, 5120, 2304, p.gate_routed_format, p.gate_shared_format,
      p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots, sg, sg ? uw0 : gw0, sg ? uw1 : gw1, sg ? um : gm);
  const float scale = moe_expert_scale(scales, tile.expert, p.experts, sg);
  const float v = single_row::project<5120>(input + tile.first_row * 5120, s, group.x * 32, lane, unused,
                                             stage + sg * gguf_mma::kSimdgroupStage, moe_column_tile(tiles, t));
  const bfloat rounded = bfloat(v * scale);
  if (!sg) gate[lane] = rounded;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) output[tile.first_row * 2304 + group.x * 32 + lane] = bfloat(splash_swiglu(float(rounded), float(gate[lane]), p.swiglu_limit));
}

kernel void ds1214_single_down(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *counts [[buffer(2)]], device uchar *w0 [[buffer(3)]], device uchar *w1 [[buffer(4)]],
    device uchar *meta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *scales [[buffer(8)]], constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 unused[1];
  threadgroup half stage[2 * gguf_mma::kSimdgroupStage];
  const uint t = moe_first_tile(counts, p.tiles) + group.y;
  if (t >= moe_end_tile(counts, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const auto s = moe_gguf_segment<1>(tile.expert, p.experts, 2304, 5120, p.routed_format, p.shared_format,
      p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots, 2, w0, w1, meta);
  const uint origin = group.x * 64 + sg * 32;
  const float v = single_row::project<2304>(input + tile.first_row * 2304, s, origin, lane, unused,
                                             stage + sg * gguf_mma::kSimdgroupStage, moe_column_tile(tiles, t));
  output[tile.first_row * 5120 + origin + lane] = bfloat(v * moe_expert_scale(scales, tile.expert, p.experts, 2));
}

// Eight independent Q5_K projections, using the original partition order but
// reducing in one threadgroup per 32 columns. No scatter/gather or counters.
#define PLANES(i, g) device uchar *a##g [[buffer(i)]], device uchar *b##g [[buffer(i+1)]], device uchar *m##g [[buffer(i+2)]]
#define SELECT(g) case g: w0 = a##g; w1 = b##g; meta = m##g; break
kernel void ds1214_single_column_a(device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
    PLANES(2,0), PLANES(5,1), PLANES(8,2), PLANES(11,3), PLANES(14,4), PLANES(17,5), PLANES(20,6), PLANES(23,7),
    constant uint &splits [[buffer(26)]], uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[8][32];
  threadgroup half2 unused[1];
  const uint g = tile / 32, column = (tile % 32) * 32 + lane;
  device uchar *w0, *w1, *meta;
  switch (g) {
    SELECT(0); SELECT(1); SELECT(2); SELECT(3); SELECT(4); SELECT(5); SELECT(6); SELECT(7);
    default: return;
  }
  const uint length = 16 / splits;
  float total = 0;
  for (uint part = 0; part < splits; ++part) {
    const uint first = (part * 8 + sg) * length;
    float v[1];
    column_dot<FmtQ5K, 1>(input + g * 4096, 1, 4096, w0, w1, meta, column, first, first + length, unused, v);
    parts[sg][lane] = v[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
      float sum = 0;
      for (uint i = 0; i < 8; ++i) sum += parts[i][lane];
      total += sum;
    }
    if (part + 1 < splits) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!sg) output[tile * 32 + lane] = bfloat(total);
}

// The padded SGF plan reduces eight 512-input partitions in order. Each
// simdgroup computes one partition, broadcasting only the live activation
// row into the same mixed MMA fragments as gguf_sg::decode<FmtQ5K,1>.
kernel void ds1214_single_output_a(device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
    PLANES(2,0), PLANES(5,1), PLANES(8,2), PLANES(11,3), PLANES(14,4), PLANES(17,5), PLANES(20,6), PLANES(23,7),
    constant uint &splits [[buffer(26)]], uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[8][16];
  const uint g = tile / 64;
  device uchar *w0, *w1, *meta;
  switch (g) {
    SELECT(0); SELECT(1); SELECT(2); SELECT(3); SELECT(4); SELECT(5); SELECT(6); SELECT(7);
    default: return;
  }
  const auto l = sgmatrix::lane_map(lane);
  const uint column = (tile % 64) * 16 + l.fm;
  const uint offset = (l.fm >> 1) * 4 + (l.fm & 1);
  float2 acc[2] = {float2(0), float2(0)};
  for (uint unit = 2 * sg; unit < 2 * sg + 2; ++unit) {
    uint4 hdr[2];
#pragma unroll
    for (uint i = 0; i < 2; ++i)
      hdr[i] = FmtQ5K::loadMeta(meta + quant_tile_index(column + 8 * i, unit, 16) * FmtQ5K::MetaBytes);
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
      const uint k = unit * 8 + j;
      device const bfloat *x = input + g * 4096 + k * 32;
      // Same pair tree as write_input_sums, without the transposed table.
      const float value = float(x[lane]);
      float sum = value + simd_shuffle_xor(value, 1u);
      for (uint shift = 2; shift <= 16; shift *= 2) sum += simd_shuffle_xor(sum, shift);
      float2 b[4];
#pragma unroll
      for (uint f = 0; f < 4; ++f)
        b[f] = float2(simd_shuffle(value, ushort(offset + 16 * (f / 2) + 2 * (f & 1))) * (f & 1 ? 0.0625f : 1.0f));
#pragma unroll
      for (uint i = 0; i < 2; ++i) {
        const ulong at = quant_tile_index(column + 8 * i, k, 128);
        const auto codes = FmtQ5K::codes(FmtQ5K::loadChunk(w0 + at * FmtQ5K::P0, w1 + at * FmtQ5K::P1, l.fn / 2));
        float2 dot(0);
#pragma unroll
        for (uint f = 0; f < 4; ++f) {
          const half2 a = as_type<half2>((codes[f] << 4) | (f & 1 ? 0x4C004C00u : 0x3C003C00u));
          sgmatrix::mma_mixed(dot, a, b[f]);
        }
        const auto coef = FmtQ5K::coef(hdr[i], ushort(j));
        const float s = coef.s.x, m = fma(-128.0f, s, coef.m.x);
        acc[i] = fma(dot, 64.0f * s, acc[i]);
        acc[i] = fma(float2(sum), fma(64.0f, s, m), acc[i]);
      }
    }
  }
  if (!l.fn) {
    parts[sg][l.fm] = acc[0].x;
    parts[sg][8 + l.fm] = acc[1].x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < 16) {
    float total = 0;
    for (uint i = 0; i < splits; ++i) total += parts[i][lane];
    output[tile * 16 + lane] = bfloat(total);
  }
}
#undef SELECT
#undef PLANES
