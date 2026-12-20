#pragma once
#include "ops/Linear.hpp"
#include <cstdlib>
#include <string_view>

namespace splash::ops {
// Trial process only. A missing or unknown setting keeps the release plans.
inline bool singleRowTrial(std::string_view pass) {
  static const std::string_view mode = [] {
    const char *value = std::getenv("SPLASH_DS1214_SINGLE");
    return std::string_view(value ? value : "");
  }();
  return mode == "1" || mode == pass;
}

// One live token. All eight groups must have the same plain Q5_K shape,
// so the first group's linear plan determines every group's K partition.
inline bool addSingleOutputA(metal::CommandGraph &graph, const Linear &linear, const std::vector<Projection> &groups,
                             const metal::MetalBuffer &input, const metal::MetalBuffer &output, uint32_t rows) {
  if (rows != 1 || !singleRowTrial("groups") || groups.size() != 8) return false;
  for (const auto &p : groups) {
    if (p.inputSize != 4096 || p.outputSize != 1024 || p.rotation || p.planeInputs() ||
        p.destination != FloatOutput::BFloat16 || p.blocks().segments.size() != 1) return false;
    const auto &s = p.blocks().segments.front();
    if (s.formatId != GGUF_FMT_Q5K || s.inputSize != p.inputSize || s.outputSize != p.outputSize || s.isFloat()) return false;
  }
  const auto config = linear.plan(groups.front(), 1).configuration();
  if (config.tile != LinearTile::GgufColumn || !config.validSplits() || config.splits > 16) return false;
  metal::BufferList buffers{input, output};
  for (const auto &p : groups) {
    const auto &s = p.blocks().segments.front();
    buffers.push_back(s.plane0);
    buffers.push_back(s.plane1Slot());
    buffers.push_back(s.meta);
  }
  graph.add("ds1214_single_output_a", std::move(buffers), config.splits, {256, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
  return true;
}
} // namespace splash::ops
