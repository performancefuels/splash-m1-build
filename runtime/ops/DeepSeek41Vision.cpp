#include "DeepSeek41Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint64_t kBf16Bytes = 2;
constexpr uint64_t kFloatBytes = 4;
constexpr uint32_t kRopeDim = 32;


uint32_t maximumMergedTokens(uint32_t maximumPatches) noexcept {
  return std::max<uint32_t>(1, (maximumPatches + 2) / 3);
}

std::array<uint64_t, static_cast<size_t>(13)> scratchLayout(const VisionLayout &layout, uint32_t maximumPatches) {
  const uint64_t rows = DenseLinear::paddedRows(maximumPatches);
  const uint64_t padded = DenseAttention::paddedKeys(maximumPatches);
  const uint32_t maxMerged = maximumMergedTokens(maximumPatches);
  const uint64_t mergedRows = DenseLinear::paddedRows(maxMerged);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t headRows = uint64_t{layout.heads} * padded;
  return {
      rows * layout.paddedPatchDimension * kBf16Bytes,                                        // Patches
      uint64_t{maximumPatches} * kRopeDim * kFloatBytes,                                      // RopeCos
      uint64_t{maximumPatches} * kRopeDim * kFloatBytes,                                      // RopeSin
      uint64_t{maximumPatches} * hidden * kFloatBytes,                                        // Hidden
      std::max(rows * hidden, mergedRows * layout.mergedHiddenSize) * kBf16Bytes,             // Normalized
      std::max(rows * 3 * hidden, mergedRows * layout.outputHiddenSize) * kBf16Bytes,         // Qkv
      rows * 2 * layout.intermediateSize * kBf16Bytes,                                        // GateUp
      rows * layout.intermediateSize * kBf16Bytes,                                            // Intermediate
      headRows * layout.headDimension * kBf16Bytes,                                           // Queries
      headRows * layout.headDimension * kBf16Bytes,                                           // Keys
      headRows * layout.headDimension * kBf16Bytes,                                           // Values
      rows * hidden * kBf16Bytes,                                                             // Context
      uint64_t{maxMerged} * layout.outputHiddenSize * kBf16Bytes,                             // AlignerOut
  };
}

void requireLayout(const VisionLayout &layout) {
  if (layout != visionLayout(VisionTower::DeepSeek41, layout.outputHiddenSize) || !layout.outputHiddenSize ||
      layout.outputHiddenSize % DenseLinear::kOutputMultiple) {
    throw std::invalid_argument("vision kernels are specialized for the DeepSeek-V4.1 32-block tower");
  }
}

void requireRmsWeight(const LayerNormWeights &norm, uint32_t width, const std::string &name) {
  requireBytes(norm.weight, uint64_t{width} * kBf16Bytes, name);
}

void requireWeights(const VisionWeights &model) {
  const VisionLayout &layout = model.layout;
  requireLayout(layout);
  if (model.blocks.size() != layout.depth) {
    throw std::invalid_argument("vision tower holds " + std::to_string(model.blocks.size()) + " blocks, needs " +
                                std::to_string(layout.depth));
  }
  const uint32_t hidden = layout.hiddenSize;
  DenseLinear::requireWeights(model.patchEmbedding, hidden, layout.paddedPatchDimension, "vision patch embedding");
  requireRmsWeight(model.mergerNorm, hidden, "vision post norm");
  for (const VisionBlock &block : model.blocks) {
    requireRmsWeight(block.norm1, hidden, "vision attention norm");
    DenseLinear::requireWeights(block.qkv, 3 * hidden, hidden, "vision q/k/v");
    DenseLinear::requireWeights(block.projection, hidden, hidden, "vision attention projection");
    requireRmsWeight(block.norm2, hidden, "vision MLP norm");
    DenseLinear::requireWeights(block.upProjection, 2 * layout.intermediateSize, hidden, "vision gate/up projection");
    DenseLinear::requireWeights(block.downProjection, hidden, layout.intermediateSize, "vision down projection");
  }
  DenseLinear::requireWeights(model.mergerUpProjection, layout.outputHiddenSize, layout.mergedHiddenSize,
                              "vision aligner fc1");
  DenseLinear::requireWeights(model.mergerDownProjection, layout.outputHiddenSize, layout.outputHiddenSize,
                              "vision aligner fc2");
  requireBytes(model.sentinelTokens, 3 * uint64_t{layout.outputHiddenSize} * kBf16Bytes, "vision sentinel tokens");
}

} // namespace

uint64_t DeepSeek41Vision::scratchBytes(const VisionLayout &layout, uint32_t maximumPatches) {
  requireLayout(layout);
  if (!maximumPatches || maximumPatches > kMaximumImagePatches) {
    throw std::invalid_argument("invalid vision patch limit");
  }
  uint64_t total = 0;
  for (const uint64_t bytes : scratchLayout(layout, maximumPatches)) {
    total += alignUp(bytes);
  }
  return total;
}

DeepSeek41Vision::DeepSeek41Vision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches)
    : model_(model), maximumPatches_(maximumPatches), dense_(backend.capabilities()), attention_(backend.capabilities()) {
  requireWeights(model_);
  if (!maximumPatches || maximumPatches > kMaximumImagePatches) {
    throw std::invalid_argument("invalid vision patch limit");
  }
  const auto sizes = scratchLayout(model_.layout, maximumPatches_);
  const uint64_t total = scratchBytes(model_.layout, maximumPatches_);
  arena_ = backend.allocateBuffer(total, metal::BufferStorage::Private, "deepseek41 vision scratch");
  uint64_t offset = 0;
  for (size_t index = 0; index < sizes.size(); ++index) {
    scratch_[index] = backend.view(arena_, offset, sizes[index]);
    offset += alignUp(sizes[index]);
  }
}

void DeepSeek41Vision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                              const MetalBuffer &embeddings) const {
  const VisionLayout &layout = model_.layout;
  if (!grid.validFor(VisionTower::DeepSeek41) || grid.patches() > maximumPatches_) {
    throw std::invalid_argument("image grid exceeds the vision encoder");
  }
  requireBytes(pixels, grid.pixelBytes(layout.patchSize), "image pixel");
  const uint32_t spanTokens = grid.spanTokens(VisionTower::DeepSeek41);
  requireBytes(embeddings, uint64_t{spanTokens} * layout.outputHiddenSize * kBf16Bytes, "image embedding");

  const auto patches = static_cast<uint32_t>(grid.patches());
  const uint32_t padded = DenseAttention::paddedKeys(patches);
  const uint32_t llmH = (grid.height + layout.spatialMerge - 1) / layout.spatialMerge;
  const uint32_t llmW = (grid.width + layout.spatialMerge - 1) / layout.spatialMerge;
  const uint32_t merged = llmH * llmW;
  const uint32_t hiddenSize = layout.hiddenSize;
  const VisionGridParams gridParams{grid.height, grid.width};
  const VisionQkvParams qkvParams{patches, padded};
  const auto plane = [&](Scratch tensor) {
    return HeadTensor{scratch(tensor), padded * layout.headDimension, layout.headDimension};
  };
  const DenseAttentionTensors attention{plane(Scratch::Queries), plane(Scratch::Keys), plane(Scratch::Values),
                                        {scratch(Scratch::Context), layout.headDimension, hiddenSize}};
  const float scale = 1.0F / std::sqrt(static_cast<float>(layout.headDimension));
  const MetalBuffer &hidden = scratch(Scratch::Hidden);
  const MetalBuffer &normalized = scratch(Scratch::Normalized);
  const MetalBuffer &qkv = scratch(Scratch::Qkv);
  const MetalBuffer &gateUp = scratch(Scratch::GateUp);
  const MetalBuffer &intermediate = scratch(Scratch::Intermediate);
  const MetalBuffer &context = scratch(Scratch::Context);
  const MetalBuffer &alignerOut = scratch(Scratch::AlignerOut);

  graph.add("deepseek41_vision_patchify", {pixels, scratch(Scratch::Patches)}, gridParams, {patches, 1, 1},
            {256, 1, 1});
  graph.add("deepseek41_vision_rope_tables", {scratch(Scratch::RopeCos), scratch(Scratch::RopeSin)}, gridParams,
            {patches, 1, 1}, {32, 1, 1});
  dense_.add(graph, model_.patchEmbedding, hiddenSize, layout.paddedPatchDimension, scratch(Scratch::Patches),
             normalized, patches);
  graph.add("deepseek41_vision_to_fp32", {normalized, hidden}, {patches, 1, 1}, {256, 1, 1});

  for (const VisionBlock &block : model_.blocks) {
    graph.add("deepseek41_vision_rms_norm", {hidden, block.norm1.weight, normalized}, {patches, 1, 1}, {256, 1, 1});
    dense_.add(graph, block.qkv, 3 * hiddenSize, hiddenSize, normalized, qkv, patches);
    graph.add("deepseek41_vision_qkv_prepare",
              {qkv, scratch(Scratch::RopeCos), scratch(Scratch::RopeSin), scratch(Scratch::Queries),
               scratch(Scratch::Keys), scratch(Scratch::Values)},
              qkvParams, {padded, 1, 1}, {256, 1, 1});
    attention_.add(graph, attention, layout.heads, layout.headDimension, patches, scale);
    dense_.add(graph, block.projection, hiddenSize, hiddenSize, context, hidden, patches, DenseEpilogue::Residual);
    graph.add("deepseek41_vision_rms_norm", {hidden, block.norm2.weight, normalized}, {patches, 1, 1}, {256, 1, 1});
    dense_.add(graph, block.upProjection, 2 * layout.intermediateSize, hiddenSize, normalized, gateUp, patches);
    graph.add("deepseek41_vision_swiglu", {gateUp, intermediate}, {patches, 1, 1}, {256, 1, 1});
    dense_.add(graph, block.downProjection, hiddenSize, layout.intermediateSize, intermediate, hidden, patches,
               DenseEpilogue::Residual);
  }

  graph.add("deepseek41_vision_rms_norm", {hidden, model_.mergerNorm.weight, context}, {patches, 1, 1},
            {256, 1, 1});
  graph.add("deepseek41_vision_unfold_3x3", {context, normalized}, gridParams, {merged, 1, 1}, {256, 1, 1});
  dense_.add(graph, model_.mergerUpProjection, layout.outputHiddenSize, layout.mergedHiddenSize, normalized, qkv,
             merged, DenseEpilogue::GeluErf);
  dense_.add(graph, model_.mergerDownProjection, layout.outputHiddenSize, layout.outputHiddenSize, qkv, alignerOut,
             merged);
  graph.add("deepseek41_vision_assemble", {alignerOut, model_.sentinelTokens, embeddings}, gridParams,
            {spanTokens, 1, 1}, {256, 1, 1});
}

} // namespace splash::ops
