// DeepSeek-V4.1-Flash vision tower kernels (ops/DeepSeek41Vision.cpp):
// patchify, 2D NeoX half-split rotary tables, bf16->fp32 init, fp32->bf16
// RMSNorm (eps 1e-6), QKV head scatter with half-split 2D RoPE, SwiGLU gate*up,
// 3x3 aligner unfold in [C][dy][dx] order, and sentinel assembly ([img_start],
// image rows + [image_newline], [img_end]).

#include "metal/abi/Vision.h"
#include "metal/kernels/common/activation.h"
#include <metal_stdlib>

using namespace metal;

constant ushort kDs41Heads = 16;
constant ushort kDs41HeadDim = 64;
constant ushort kDs41Hidden = 1024;
constant ushort kDs41Patch = 14;
constant ushort kDs41PatchValues = 3 * 14 * 14;
constant ushort kDs41PatchDim = 640;
constant ushort kDs41Intermediate = 2816;
constant ushort kDs41Merge = 3;
constant ushort kDs41MergedHidden = 9216;
constant ushort kDs41OutputHidden = 5120;
constant ushort kDs41RopeDim = 32;
constant float kDs41RopeTheta = SPLASH_DEEPSEEK41_VISION_ROPE_THETA;
constant float kDs41NormEps = SPLASH_DEEPSEEK41_VISION_NORM_EPSILON;

// Patchify: uint8 RGB pixels (H, W, 3) into bf16 patch rows (patches, 640),
// plain row-major patch order, each patch [channel, patch-row, patch-col]
// normalized x / 127.5 - 1, columns 588..639 padded with zero.
kernel void deepseek41_vision_patchify(
    device const uchar *pixels [[buffer(0)]],
    device bfloat *patches [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device bfloat *row = patches + ulong(token) * kDs41PatchDim;
    const uint py = token / params.grid_width;
    const uint px = token % params.grid_width;
    const uint image_width = params.grid_width * kDs41Patch;
    for (uint feature = thread_index; feature < kDs41PatchDim; feature += 256) {
        if (feature >= kDs41PatchValues) {
            row[feature] = bfloat(0.0f);
            continue;
        }
        const uint channel = feature / (kDs41Patch * kDs41Patch);
        const uint within = feature % (kDs41Patch * kDs41Patch);
        const uint y = py * kDs41Patch + within / kDs41Patch;
        const uint x = px * kDs41Patch + within % kDs41Patch;
        const float value = float(pixels[(ulong(y) * image_width + x) * 3 + channel]);
        row[feature] = bfloat(value * (1.0f / 127.5f) - 1.0f);
    }
}

// 2D half-split rotary tables: [patches, 32] cos/sin, [0..15] for row h,
// [16..31] for column w, theta^(-2 * pair / 32).
kernel void deepseek41_vision_rope_tables(
    device float *rope_cos [[buffer(0)]],
    device float *rope_sin [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    if (thread_index >= kDs41RopeDim) return;
    const uint py = token / params.grid_width;
    const uint px = token % params.grid_width;
    const uint pair = thread_index % (kDs41RopeDim / 2);
    const uint axis = thread_index < (kDs41RopeDim / 2) ? py : px;
    const float inv_freq = precise::pow(kDs41RopeTheta, -float(2 * pair) / float(kDs41RopeDim));
    const float angle = float(axis) * inv_freq;
    const ulong at = ulong(token) * kDs41RopeDim + thread_index;
    rope_cos[at] = precise::cos(angle);
    rope_sin[at] = precise::sin(angle);
}

// Initialize fp32 residual stream from bf16 patch embedding output.
kernel void deepseek41_vision_to_fp32(
    device const bfloat *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device const bfloat *src = input + ulong(token) * kDs41Hidden;
    device float *dst = output + ulong(token) * kDs41Hidden;
    for (uint dim = thread_index; dim < kDs41Hidden; dim += 256) {
        dst[dim] = float(src[dim]);
    }
}

// RMSNorm of fp32 residual stream -> bf16 rows (eps = 1e-6).
kernel void deepseek41_vision_rms_norm(
    device const float *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[8];
    device const float *src = input + ulong(token) * kDs41Hidden;
    device bfloat *dst = output + ulong(token) * kDs41Hidden;
    float sum_sq = 0.0f;
    for (uint dim = thread_index; dim < kDs41Hidden; dim += 256) {
        const float v = src[dim];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0) partials[simd_group] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < 8; ++g) total += partials[g];
    const float inv = precise::rsqrt(total / float(kDs41Hidden) + kDs41NormEps);
    for (uint dim = thread_index; dim < kDs41Hidden; dim += 256) {
        dst[dim] = bfloat(float(weight[dim]) * (src[dim] * inv));
    }
}

// QKV preparation: NeoX half-split 2D RoPE on queries and keys, scattered to
// (heads, padded_tokens, 64); padded key/value tokens zeroed for softmax.
kernel void deepseek41_vision_qkv_prepare(
    device const bfloat *qkv [[buffer(0)]],
    device const float *rope_cos [[buffer(1)]],
    device const float *rope_sin [[buffer(2)]],
    device bfloat *queries [[buffer(3)]],
    device bfloat *keys [[buffer(4)]],
    device bfloat *values [[buffer(5)]],
    constant VisionQkvParams &params [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const bool valid = token < params.tokens;
    device const bfloat *row = qkv + ulong(token) * 3 * kDs41Hidden;
    device const float *cos_row = rope_cos + ulong(token) * kDs41RopeDim;
    device const float *sin_row = rope_sin + ulong(token) * kDs41RopeDim;
    for (uint index = thread_index; index < kDs41Hidden; index += 256) {
        const uint head = index / kDs41HeadDim;
        const uint dim = index % kDs41HeadDim;
        const ulong plane = (ulong(head) * params.padded_tokens + token) * kDs41HeadDim + dim;
        if (!valid) {
            queries[plane] = bfloat(0.0f);
            keys[plane] = bfloat(0.0f);
            values[plane] = bfloat(0.0f);
            continue;
        }
        const uint r = dim & 31u;
        const uint partner = dim < 32u ? index + 32u : index - 32u;
        const float sign = dim < 32u ? -1.0f : 1.0f;
        const float c = cos_row[r];
        const float s = sin_row[r];
        queries[plane] = bfloat(float(row[index]) * c + sign * float(row[partner]) * s);
        keys[plane] = bfloat(float(row[kDs41Hidden + index]) * c + sign * float(row[kDs41Hidden + partner]) * s);
        values[plane] = row[2 * kDs41Hidden + index];
    }
}

// SwiGLU activation: [tokens, 5632] ([gate(2816); up(2816)]) -> [tokens, 2816] bf16.
kernel void deepseek41_vision_swiglu(
    device const bfloat *gate_up [[buffer(0)]],
    device bfloat *output [[buffer(1)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    device const bfloat *src = gate_up + ulong(token) * (2 * kDs41Intermediate);
    device bfloat *dst = output + ulong(token) * kDs41Intermediate;
    for (uint dim = thread_index; dim < kDs41Intermediate; dim += 256) {
        const float g = float(src[dim]);
        const float u = float(src[kDs41Intermediate + dim]);
        dst[dim] = bfloat((g * splash_sigmoid(g)) * u);
    }
}

// 3x3 aligner unfold: reads post-normed patches [n_vit_h, n_vit_w, 1024] bf16,
// zero-pads right/bottom to multiples of 3, and writes [n_llm_h * n_llm_w, 9216]
// in PyTorch F.unfold [channel][dy][dx] column order.
kernel void deepseek41_vision_unfold_3x3(
    device const bfloat *patches [[buffer(0)]],
    device bfloat *merged [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint llm_w = (params.grid_width + kDs41Merge - 1) / kDs41Merge;
    const uint llm_y = token / llm_w;
    const uint llm_x = token % llm_w;
    device bfloat *dst = merged + ulong(token) * kDs41MergedHidden;
    for (uint feature = thread_index; feature < kDs41MergedHidden; feature += 256) {
        const uint channel = feature / (kDs41Merge * kDs41Merge);
        const uint within = feature % (kDs41Merge * kDs41Merge);
        const uint py = llm_y * kDs41Merge + within / kDs41Merge;
        const uint px = llm_x * kDs41Merge + within % kDs41Merge;
        dst[feature] = (py < params.grid_height && px < params.grid_width)
                           ? patches[(ulong(py) * params.grid_width + px) * kDs41Hidden + channel]
                           : bfloat(0.0f);
    }
}

// Assemble full image span rows [span_tokens, 5120] bf16:
// [img_start] + ([aligner_rows] * n_llm_w + [image_newline]) * n_llm_h + [img_end].
kernel void deepseek41_vision_assemble(
    device const bfloat *aligner [[buffer(0)]],
    device const bfloat *sentinels [[buffer(1)]],
    device bfloat *embeddings [[buffer(2)]],
    constant VisionGridParams &params [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]])
{
    const uint llm_h = (params.grid_height + kDs41Merge - 1) / kDs41Merge;
    const uint llm_w = (params.grid_width + kDs41Merge - 1) / kDs41Merge;
    const uint span_tokens = llm_h * (llm_w + 1) + 2;
    device const bfloat *src = nullptr;
    if (token == 0) {
        src = sentinels;
    } else if (token + 1 == span_tokens) {
        src = sentinels + kDs41OutputHidden;
    } else {
        const uint local = token - 1;
        const uint row_stride = llm_w + 1;
        const uint ly = local / row_stride;
        const uint lx = local % row_stride;
        if (lx == llm_w) {
            src = sentinels + 2 * kDs41OutputHidden;
        } else {
            src = aligner + ulong(ly * llm_w + lx) * kDs41OutputHidden;
        }
    }
    device bfloat *dst = embeddings + ulong(token) * kDs41OutputHidden;
    for (uint dim = thread_index; dim < kDs41OutputHidden; dim += 256) {
        dst[dim] = src[dim];
    }
}
