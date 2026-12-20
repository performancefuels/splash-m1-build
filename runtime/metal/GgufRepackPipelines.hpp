#pragma once

#include "metal/DeviceCapabilities.hpp"
#include "metal/abi/MoE.h"

namespace splash::metal {

[[nodiscard]] inline constexpr const char *ggufRepackPipeline(GpuClass gpu) noexcept {
  return gpu == GpuClass::Apple7 ? "gguf_repack_apple7_8" : "gguf_repack";
}

[[nodiscard]] inline constexpr const char *expertLoadPipeline(GpuClass gpu) noexcept {
  return gpu == GpuClass::Apple7 ? "moe_expert_load_apple7_8" : "moe_expert_load";
}

inline constexpr char kExpertBlockLoad[] = "ds1214_load";

// ds1214_load reads one native 256-weight block per lane. Its IQ2_XXS
// branch is not a generic fallback, and all three projections share a grid.
[[nodiscard]] inline constexpr bool canLoadExpertBlocks(GpuClass gpu, const MoeExpertLoadParams &load) noexcept {
  if (gpu != GpuClass::Apple7 || load.source_planes != 1) return false;
  for (const auto &q : load.projections) {
    if (q.stored_bytes[0] || !q.rows || q.rows % QUANT_TILE_ROWS || !q.columns || q.columns % 256) return false;
    const uint32_t bytes = q.format == GGUF_FMT_IQ1M ? 56 : q.format == GGUF_FMT_IQ2XXS ? 66 :
                           q.format == GGUF_FMT_IQ2XS ? 74 : 0;
    if (!bytes || q.row_bytes != q.columns / 256 * bytes) return false;
  }
  return true;
}

} // namespace splash::metal
