R"msl(
#include <metal_stdlib>
using namespace metal;

// Gather only the token rows in this graph. The regular wide_embed and
// prediction_pair kernels still perform all replication and normalization.
kernel void nano_gather(device const uint *ids [[buffer(0)]], device const uchar *table [[buffer(1)]],
                        device bfloat *rows [[buffer(2)]], device uint *seq [[buffer(3)]],
                        constant uint2 &p [[buffer(4)]], uint2 tid [[thread_position_in_grid]]) {
    if (tid.x == 0) seq[tid.y] = tid.y;
    uint i = ids[tid.y] * 3072u + tid.x;
    device const bfloat *scales = reinterpret_cast<device const bfloat *>(table + p.y);
    int v = p.x == 8 ? int(as_type<char>(table[i])) : int((table[i / 2] >> ((i & 1) * 4)) & 15) - 8;
    rows[tid.y * 3072u + tid.x] = bfloat(float(v) * float(scales[i / 32]));
}

// Adjacent nibbles in the low plane. The optional high plane is two
// bits per coefficient. A lane works on four adjacent coefficients.
inline float4 decode4(device const uchar *q, uint i, uint count, uint bits) {
    uint low = reinterpret_cast<device const ushort *>(q)[i];
    uint4 v = (uint4(low) >> uint4(0, 4, 8, 12)) & 15u;
    if (bits == 6) v |= ((uint4(q[count / 2 + i]) >> uint4(0, 2, 4, 6)) & 3u) << 4;
    return float4(v) - (bits == 6 ? 32.f : 8.f);
}

kernel void nano_unpack(device const uchar *q [[buffer(0)]], device const bfloat *sc [[buffer(1)]],
                        device bfloat4 *w [[buffer(2)]], constant uint2 &p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    w[i] = bfloat4(decode4(q, i, p.x, p.y) * float(sc[i / 8]));
}

struct Projection { uint inputs, outputs, rows, bits, ep; };
kernel void nano_ffn(device const bfloat4 *x [[buffer(0)]], device const uchar *q [[buffer(1)]],
                     device const bfloat *sc [[buffer(2)]], device bfloat *y [[buffer(3)]],
                     constant Projection &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint col = group.x * 4 + sg, row = group.y * 4;
    if (col >= p.outputs) return;
    const uint stride = p.inputs / 4, live = min(4u, p.rows - row);
    float4 sum = 0;
    for (uint k = lane; k < stride; k += 32) {
        const uint i = col * stride + k;
        const float4 w = decode4(q, i, p.inputs * p.outputs, p.bits) * float(sc[i / 8]);
        for (uint r = 0; r < live; ++r) sum[r] += dot(float4(x[(row + r) * stride + k]), w);
    }
    for (uint r = 0; r < live; ++r) {
        const float value = float(bfloat(simd_sum(sum[r])));
        if (lane == 0) {
            const uint i = (row + r) * p.outputs + col;
            if (p.ep == 1) {
                float a = 16.f * tanh(max(0.f, value) / 16.f);
                y[i] = bfloat(a * a);
            } else y[i] = bfloat(p.ep == 2 ? float(y[i]) + value : value);
        }
    }
}
)msl"
