#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// DeepSeek-V4.1-Flash's vision tower (kDeepSeek41VisionLayout):
//  - patchify: 14-pixel RGB patches in row-major order, normalized x/127.5 - 1,
//    padded to 640 columns -> linear patch embedding + bias -> fp32 residual;
//  - 32 pre-norm blocks: RMSNorm (eps 1e-6), 16-head dense attention with
//    NeoX half-split 2D RoPE (theta 10000), SwiGLU MLP (gate+up stacked);
//  - post RMSNorm -> 3x3 aligner unfold in [C][dy][dx] order -> 2-layer
//    GELU-erf MLP (9216 -> 5120 -> 5120);
//  - sentinel assembly: [img_start] + ([aligner] * n_llm_w + [newline]) * n_llm_h + [img_end].
class DeepSeek41Vision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  DeepSeek41Vision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);
  DeepSeek41Vision(const DeepSeek41Vision &) = delete;
  DeepSeek41Vision &operator=(const DeepSeek41Vision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override { return arena_.allocatedBytes(); }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override { return maximumPatches_; }

  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    GateUp,
    Intermediate,
    Queries,
    Keys,
    Values,
    Context,
    AlignerOut,
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return scratch_[static_cast<uint32_t>(tensor)];
  }
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  DenseAttention attention_;
  metal::MetalBuffer arena_;
  metal::MetalBuffer scratch_[static_cast<uint32_t>(Scratch::Count)];
};

} // namespace splash::ops
