// Experimental native (one source) loader for the eight IQ1_M, IQ2_XXS and
// IQ2_XS combinations in the installed 1214. Not a stored-plane kernel.
#include "metal/kernels/common/moe_expert_chunk.h"

// Every thread copies one 256-weight block. Its eight groups stay together
// for contiguous reads; adjacent lanes still write adjacent tiled units.
static_assert(QUANT_TILE_ROWS * (MOE_EXPERT_LOAD_SPAN / 8) == MOE_EXPERT_LOAD_THREADS);
kernel void ds1214_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                        device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                        constant ulong *chunks [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                        uint index [[thread_index_in_threadgroup]]) {
  constant MoeExpertLoadProjection &q = p.projections[group.z];
  const uint blocks = q.columns / 256, perSpan = MOE_EXPERT_LOAD_SPAN / 8;
  const uint spans = (blocks + perSpan - 1) / perSpan;
  const uint n = group.x / spans * QUANT_TILE_ROWS + index % QUANT_TILE_ROWS;
  const uint b = group.x % spans * perSpan + index / QUANT_TILE_ROWS;
  if (n >= q.rows || b >= blocks) return;
  const auto c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[group.y], group.z);
  device const uchar *row = staging + sources[group.y * 3 + group.z] + ulong(n) * q.row_bytes;
  device uchar *w0 = c.w0 + c.local * q.slot_bytes[0];
  device uchar *w1 = c.w1 + c.local * q.slot_bytes[1];
  device uchar *meta = c.meta + c.local * q.slot_bytes[2];
  const ulong dst = quant_tile_index(n, b * 8, blocks * 8), scale = quant_tile_index(n, b, blocks);
  if (q.format == GGUF_FMT_IQ1M) {
    device const uchar *block = row + 56 * b;
    for (uint j = 0; j < 8; ++j) {
      const ulong at = dst + j * QUANT_TILE_ROWS;
      ((device uint *)w0)[at] = ((device const uint *)block)[j];
      ((device ushort *)w1)[at] = ((device const ushort *)(block + 32))[j];
    }
    ((device uint2 *)meta)[scale] = *(device const uint2 *)(block + 48);
  } else {
    const bool xs = q.format == GGUF_FMT_IQ2XS;
    // The 66- and 74-byte strides guarantee only two-byte source alignment.
    device const uchar *block = row + (xs ? 74 : 66) * b;
    ((device ushort *)meta)[scale] = *(device const ushort *)block;
    for (uint j = 0; j < 8; ++j) {
      const ulong at = dst + j * QUANT_TILE_ROWS;
      ((device ushort4 *)w0)[at] = ushort4(((device const packed_ushort4 *)(block + 2))[j]);
      if (xs) w1[at] = block[66 + j];
    }
  }
}
