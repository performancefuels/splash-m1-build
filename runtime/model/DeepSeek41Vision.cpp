#include "model/DeepSeek41Vision.hpp"

#include "Checked.hpp"
#include "metal/abi/Vision.h"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

struct Planned {
  Section section;
  std::vector<std::string> tensors;
};

std::vector<Planned> sections(const ops::VisionLayout &l) {
  std::vector<Planned> result;
  const auto add = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
                       uint32_t storedColumns = 0, bool projection = false) {
    const bool stacked = tensors.size() > 1;
    result.push_back({{.mlx = {},
                       .gguf = std::move(label),
                       .rows = rows,
                       .columns = columns,
                       .storedRows = rows,
                       .storedColumns = storedColumns ? storedColumns : columns,
                       .stacked = stacked,
                       .projection = projection},
                      std::move(tensors)});
  };
  const auto projection = [&](std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns) {
    add(std::move(tensors), std::move(label), rows, columns, 0, true);
  };
  add({"v.patch_embd.weight"}, "v.patch_embd.weight", l.hiddenSize, l.patchDimension, l.paddedPatchDimension);
  add({"v.patch_embd.bias"}, "v.patch_embd.bias", l.hiddenSize);
  add({"v.post_ln.weight"}, "v.post_ln.weight", l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string block = "v.blk." + std::to_string(i) + ".";
    add({block + "ln1.weight"}, block + "ln1.weight", l.hiddenSize);
    projection({block + "attn_qkv.weight"}, block + "attn_qkv.weight", 3 * l.hiddenSize, l.hiddenSize);
    add({block + "attn_qkv.bias"}, block + "attn_qkv.bias", 3 * l.hiddenSize);
    projection({block + "attn_out.weight"}, block + "attn_out.weight", l.hiddenSize, l.hiddenSize);
    add({block + "attn_out.bias"}, block + "attn_out.bias", l.hiddenSize);
    add({block + "ln2.weight"}, block + "ln2.weight", l.hiddenSize);
    projection({block + "ffn_gate.weight", block + "ffn_up.weight"}, block + "ffn_gate_up.weight",
               2 * l.intermediateSize, l.hiddenSize);
    add({}, block + "ffn_gate_up.bias", 2 * l.intermediateSize);
    projection({block + "ffn_down.weight"}, block + "ffn_down.weight", l.hiddenSize, l.intermediateSize);
    add({}, block + "ffn_down.bias", l.hiddenSize);
  }
  projection({"mm.1.weight"}, "mm.1.weight", l.outputHiddenSize, l.mergedHiddenSize);
  add({"mm.1.bias"}, "mm.1.bias", l.outputHiddenSize);
  projection({"mm.2.weight"}, "mm.2.weight", l.outputHiddenSize, l.outputHiddenSize);
  add({"mm.2.bias"}, "mm.2.bias", l.outputHiddenSize);
  add({"v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline"}, "sentinel tokens", 3, l.outputHiddenSize);
  return result;
}

void requireMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  if (metadata.architecture() != "clip" || metadata.stringValue("clip.projector_type") != "deepseek41v")
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads},
           {"clip.vision.projector.scale_factor", layout.spatialMerge},
           {"clip.use_silu", 1}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) ||
      static_cast<float>(*epsilon) != static_cast<float>(SPLASH_DEEPSEEK41_VISION_NORM_EPSILON))
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

std::vector<uint64_t> tensorShape(const Section &s, uint32_t parts, uint32_t patchSize) {
  if (s.gguf == "v.patch_embd.weight") return {patchSize, patchSize, 3, s.rows};
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  if (rows == 1) return {s.columns};
  return {s.columns, rows};
}

} // namespace

Plan deepSeek41VisionPlan(const ops::VisionLayout &layout) {
  Plan result{layout.depth, layout.patchSize, 0, {}};
  for (auto &[section, tensors] : sections(layout)) result.sections.push_back(std::move(section));
  vision::placeSections(result);
  return result;
}

void bindDeepSeek41Mmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMetadata(gguf, layout);
  const std::vector<Planned> planned = sections(layout);
  if (planned.size() != plan.sections.size()) throw std::logic_error("DeepSeek-V4.1 vision plan mismatch");
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < planned.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned[index].tensors;
    const auto shape = tensorShape(s, static_cast<uint32_t>(std::max<size_t>(tensors.size(), 1)), layout.patchSize);
    for (const std::string &name : tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      if (dtype != "BF16" && dtype != "F16" && dtype != "F32")
        throw WeightStoreError("vision tensor " + name + " in " + gguf.source().path().string() + " is " + dtype +
                               "; preparation reads BF16, F16 or F32");
      used.insert(name);
      s.inputs.push_back({name, {&gguf.source(), dtype, t.dims, t.offset, t.bytes}});
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
  vision::placeSections(plan);
}

ops::VisionWeights readDeepSeek41Vision(WeightFile &file, const ops::VisionLayout &layout) {
  const auto bytes = [](uint64_t rows, uint64_t columns) {
    return checkedMultiply<WeightStoreError>(checkedMultiply<WeightStoreError>(rows, columns, "vision weight elements"),
                                            kBFloat16Bytes, "vision weight bytes");
  };
  const auto affine = [&](uint32_t output, uint32_t input, std::string_view label) -> ops::DenseWeights {
    return {file.section(bytes(output, input), label), file.section(bytes(output, 1), label)};
  };
  const auto rmsNorm = [&](std::string_view label) -> ops::LayerNormWeights {
    return {file.section(bytes(layout.hiddenSize, 1), label), {}};
  };
  ops::VisionWeights result;
  result.layout = layout;
  result.patchEmbedding = affine(layout.hiddenSize, layout.paddedPatchDimension, "patch-embed");
  result.mergerNorm = rmsNorm("post-norm");
  result.blocks.reserve(layout.depth);
  for (uint32_t index = 0; index < layout.depth; ++index) {
    ops::VisionBlock block;
    block.norm1 = rmsNorm("norm1");
    block.qkv = affine(3 * layout.hiddenSize, layout.hiddenSize, "qkv");
    block.projection = affine(layout.hiddenSize, layout.hiddenSize, "proj");
    block.norm2 = rmsNorm("norm2");
    block.upProjection = affine(2 * layout.intermediateSize, layout.hiddenSize, "ffn-gate-up");
    block.downProjection = affine(layout.hiddenSize, layout.intermediateSize, "ffn-down");
    result.blocks.push_back(std::move(block));
  }
  result.mergerUpProjection = affine(layout.outputHiddenSize, layout.mergedHiddenSize, "merger-fc1");
  result.mergerDownProjection = affine(layout.outputHiddenSize, layout.outputHiddenSize, "merger-fc2");
  result.sentinelTokens = file.section(bytes(3, layout.outputHiddenSize), "sentinel-tokens");
  return result;
}

} // namespace splash::model
