#pragma once
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"

// What both GGUF GEMM families (kernels/shared/gguf_linear.metal and
// kernels/decode/linear_gguf_sgmatrix.metal) do to a finished fp32 sum.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow };

// The output of sum v at element `at`: v, v plus the residual aux[at], the bf16-rounded up value v times silu of the
// gate aux[at], both clamped by a SwiGLU limit > 0 (splash_swiglu), or silu of the bf16-rounded v over the streams, a
// hyper-connection mix's low step as hyper_connection_low computes it from the bf16 row, as the destination's type
// Out: bf16, or fp32 (the plain epilogue's logits).
template <GgufEpilogue Ep, class Out = bfloat>
inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at, float swiglu_limit = 0.0f) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = splash_swiglu(float(bfloat(v)), float(aux[at]), swiglu_limit);
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  return Out(v);
}

// A hyper-connection mix as an up projection's epilogue (ops::LinearEpilogue::HyperMix): the running sum over the
// streams of normalized * sigmoid(the bf16 gate), and its mean, as hyper_connection_mix computes them under Metal's
// default fast math, which the GGUF tiles otherwise turn off (reassociate(off)).
inline float hyper_mix_accum(float sum, float normalized_value, float gate) {
#pragma clang fp reassociate(on)
  return sum + normalized_value * splash_sigmoid(gate);
}
inline bfloat hyper_mix_finish(float sum) {
#pragma clang fp reassociate(on)
  return bfloat(sum / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
}
