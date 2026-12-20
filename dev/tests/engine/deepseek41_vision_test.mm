// DeepSeek-V4.1-Flash vision kernels and full encoder (ops/DeepSeek41Vision.cpp)
// against an independent double-precision CPU reference matching inference/vision.py.
//
//   deepseek41-vision-test METALLIB

#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Vision.h"
#include "ops/DeepSeek41Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;

constexpr ops::VisionLayout kLayout = ops::visionLayout(ops::VisionTower::DeepSeek41, 5120);
constexpr uint32_t kHidden = kLayout.hiddenSize;
constexpr uint32_t kHeadDim = kLayout.headDimension;
constexpr uint32_t kHeads = kLayout.heads;
constexpr uint32_t kInter = kLayout.intermediateSize;
constexpr uint32_t kMerged = kLayout.mergedHiddenSize;
constexpr uint32_t kOutput = kLayout.outputHiddenSize;
constexpr uint32_t kPatch = kLayout.patchSize;
constexpr uint32_t kPatchDim = kLayout.paddedPatchDimension;
constexpr uint32_t kMerge = kLayout.spatialMerge;

MetalBuffer bf16Buffer(MetalBackend &backend, uint64_t elements, uint16_t fill = 0) {
  MetalBuffer buffer = test::sharedBuffer(backend, elements * 2);
  std::fill_n(static_cast<uint16_t *>(buffer.contents()), elements, fill);
  return buffer;
}

uint16_t *words(const MetalBuffer &b) { return static_cast<uint16_t *>(b.contents()); }

void randomizeBf16(const MetalBuffer &buffer, uint64_t elements, std::mt19937 &rng, float scale) {
  std::normal_distribution<float> dist(0.0F, scale);
  for (uint64_t i = 0; i < elements; ++i) words(buffer)[i] = floatToBf16(dist(rng));
}

double geluErf(double x) { return 0.5 * x * (1.0 + std::erf(x * M_SQRT1_2)); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

std::vector<double> bf16Vec(const MetalBuffer &b, uint64_t count) {
  std::vector<double> out(count);
  for (uint64_t i = 0; i < count; ++i) out[i] = bf16ToFloat(words(b)[i]);
  return out;
}

std::vector<double> matmul(const std::vector<double> &in, uint32_t rows, uint32_t inCols, const MetalBuffer &w,
                           const MetalBuffer &bias, uint32_t outCols) {
  const auto wv = bf16Vec(w, uint64_t{outCols} * inCols);
  const auto bv = bf16Vec(bias, outCols);
  std::vector<double> out(uint64_t{rows} * outCols);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t o = 0; o < outCols; ++o) {
      double acc = bv[o];
      for (uint32_t c = 0; c < inCols; ++c) acc += in[uint64_t{r} * inCols + c] * wv[uint64_t{o} * inCols + c];
      out[uint64_t{r} * outCols + o] = acc;
    }
  }
  return out;
}

std::vector<double> rmsNorm(const std::vector<double> &in, uint32_t rows, uint32_t cols, const MetalBuffer &w) {
  const auto wv = bf16Vec(w, cols);
  std::vector<double> out(in.size());
  for (uint32_t r = 0; r < rows; ++r) {
    double sq = 0.0;
    for (uint32_t c = 0; c < cols; ++c) {
      const double v = in[uint64_t{r} * cols + c];
      sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq / cols + SPLASH_DEEPSEEK41_VISION_NORM_EPSILON);
    for (uint32_t c = 0; c < cols; ++c) out[uint64_t{r} * cols + c] = wv[c] * (in[uint64_t{r} * cols + c] * inv);
  }
  return out;
}

std::vector<double> referenceEncode(const ops::VisionWeights &weights, ops::ImageGrid grid,
                                    const std::vector<uint8_t> &pixels) {
  const uint32_t patches = static_cast<uint32_t>(grid.patches());
  const uint32_t imgW = grid.width * kPatch;
  std::vector<double> patchRows(uint64_t{patches} * kPatchDim, 0.0);
  for (uint32_t t = 0; t < patches; ++t) {
    const uint32_t py = t / grid.width, px = t % grid.width;
    for (uint32_t f = 0; f < 3 * kPatch * kPatch; ++f) {
      const uint32_t ch = f / (kPatch * kPatch), within = f % (kPatch * kPatch);
      const uint32_t y = py * kPatch + within / kPatch, x = px * kPatch + within % kPatch;
      patchRows[uint64_t{t} * kPatchDim + f] =
          double(pixels[(uint64_t{y} * imgW + x) * 3 + ch]) / 127.5 - 1.0;
    }
  }
  std::vector<double> hidden = matmul(patchRows, patches, kPatchDim, weights.patchEmbedding.weight,
                                      weights.patchEmbedding.bias, kHidden);

  // 2D half-split rotary frequencies
  std::vector<double> cosTable(uint64_t{patches} * 32), sinTable(uint64_t{patches} * 32);
  for (uint32_t t = 0; t < patches; ++t) {
    const uint32_t py = t / grid.width, px = t % grid.width;
    for (uint32_t d = 0; d < 32; ++d) {
      const uint32_t pair = d % 16, axis = d < 16 ? py : px;
      const double angle = double(axis) * std::pow(SPLASH_DEEPSEEK41_VISION_ROPE_THETA, -2.0 * pair / 32.0);
      cosTable[uint64_t{t} * 32 + d] = std::cos(angle);
      sinTable[uint64_t{t} * 32 + d] = std::sin(angle);
    }
  }

  for (const ops::VisionBlock &b : weights.blocks) {
    const auto n1 = rmsNorm(hidden, patches, kHidden, b.norm1.weight);
    auto qkv = matmul(n1, patches, kHidden, b.qkv.weight, b.qkv.bias, 3 * kHidden);
    std::vector<double> q(uint64_t{patches} * kHidden), k(uint64_t{patches} * kHidden),
        v(uint64_t{patches} * kHidden);
    for (uint32_t t = 0; t < patches; ++t) {
      for (uint32_t h = 0; h < kHeads; ++h) {
        for (uint32_t r = 0; r < 32; ++r) {
          const double c = cosTable[uint64_t{t} * 32 + r], s = sinTable[uint64_t{t} * 32 + r];
          const uint32_t qBase = t * 3 * kHidden + h * kHeadDim;
          const uint32_t kBase = qBase + kHidden;
          const uint32_t vBase = qBase + 2 * kHidden;
          const double q1 = qkv[qBase + r], q2 = qkv[qBase + r + 32];
          q[t * kHidden + h * kHeadDim + r] = q1 * c - q2 * s;
          q[t * kHidden + h * kHeadDim + r + 32] = q2 * c + q1 * s;
          const double k1 = qkv[kBase + r], k2 = qkv[kBase + r + 32];
          k[t * kHidden + h * kHeadDim + r] = k1 * c - k2 * s;
          k[t * kHidden + h * kHeadDim + r + 32] = k2 * c + k1 * s;
          v[t * kHidden + h * kHeadDim + r] = qkv[vBase + r];
          v[t * kHidden + h * kHeadDim + r + 32] = qkv[vBase + r + 32];
        }
      }
    }
    const double scale = 1.0 / std::sqrt(double(kHeadDim));
    std::vector<double> ctx(uint64_t{patches} * kHidden, 0.0);
    for (uint32_t h = 0; h < kHeads; ++h) {
      for (uint32_t t = 0; t < patches; ++t) {
        std::vector<double> logits(patches);
        double maxL = -INFINITY;
        for (uint32_t j = 0; j < patches; ++j) {
          double dot = 0.0;
          for (uint32_t d = 0; d < kHeadDim; ++d)
            dot += q[t * kHidden + h * kHeadDim + d] * k[j * kHidden + h * kHeadDim + d];
          logits[j] = dot * scale;
          maxL = std::max(maxL, logits[j]);
        }
        double denom = 0.0;
        for (double &x : logits) {
          x = std::exp(x - maxL);
          denom += x;
        }
        for (uint32_t j = 0; j < patches; ++j) {
          const double p = logits[j] / denom;
          for (uint32_t d = 0; d < kHeadDim; ++d)
            ctx[t * kHidden + h * kHeadDim + d] += p * v[j * kHidden + h * kHeadDim + d];
        }
      }
    }
    const auto proj = matmul(ctx, patches, kHidden, b.projection.weight, b.projection.bias, kHidden);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj[i];

    const auto n2 = rmsNorm(hidden, patches, kHidden, b.norm2.weight);
    const auto gu = matmul(n2, patches, kHidden, b.upProjection.weight, b.upProjection.bias, 2 * kInter);
    std::vector<double> inter(uint64_t{patches} * kInter);
    for (uint32_t t = 0; t < patches; ++t) {
      for (uint32_t d = 0; d < kInter; ++d) {
        inter[t * kInter + d] = silu(gu[t * 2 * kInter + d]) * gu[t * 2 * kInter + kInter + d];
      }
    }
    const auto down = matmul(inter, patches, kInter, b.downProjection.weight, b.downProjection.bias, kHidden);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += down[i];
  }

  const auto post = rmsNorm(hidden, patches, kHidden, weights.mergerNorm.weight);
  const uint32_t llmH = (grid.height + kMerge - 1) / kMerge;
  const uint32_t llmW = (grid.width + kMerge - 1) / kMerge;
  const uint32_t merged = llmH * llmW;
  std::vector<double> unfolded(uint64_t{merged} * kMerged, 0.0);
  for (uint32_t m = 0; m < merged; ++m) {
    const uint32_t ly = m / llmW, lx = m % llmW;
    for (uint32_t f = 0; f < kMerged; ++f) {
      const uint32_t ch = f / (kMerge * kMerge), within = f % (kMerge * kMerge);
      const uint32_t py = ly * kMerge + within / kMerge, px = lx * kMerge + within % kMerge;
      if (py < grid.height && px < grid.width)
        unfolded[uint64_t{m} * kMerged + f] = post[(uint64_t{py} * grid.width + px) * kHidden + ch];
    }
  }
  auto mm1 = matmul(unfolded, merged, kMerged, weights.mergerUpProjection.weight, weights.mergerUpProjection.bias, kOutput);
  for (double &v : mm1) v = geluErf(v);
  const auto aligner =
      matmul(mm1, merged, kOutput, weights.mergerDownProjection.weight, weights.mergerDownProjection.bias, kOutput);
  const auto sentinels = bf16Vec(weights.sentinelTokens, 3 * kOutput);
  const uint32_t spanTokens = grid.spanTokens(ops::VisionTower::DeepSeek41);
  std::vector<double> out(uint64_t{spanTokens} * kOutput);
  for (uint32_t t = 0; t < spanTokens; ++t) {
    const double *src = nullptr;
    if (t == 0) src = sentinels.data();
    else if (t + 1 == spanTokens) src = sentinels.data() + kOutput;
    else {
      const uint32_t local = t - 1, ly = local / (llmW + 1), lx = local % (llmW + 1);
      src = lx == llmW ? sentinels.data() + 2 * kOutput : aligner.data() + uint64_t{ly * llmW + lx} * kOutput;
    }
    std::copy_n(src, kOutput, out.data() + uint64_t{t} * kOutput);
  }
  return out;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: deepseek41-vision-test METALLIB\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      std::mt19937 rng(41);

      // The full 32-block tower the encoder accepts, every block sharing one
      // block's weights (as the Qwen and Inkling tower tests do), so the
      // double-precision reference stays affordable.
      ops::VisionWeights weights;
      weights.layout = kLayout;
      weights.patchEmbedding = {bf16Buffer(backend, uint64_t{kHidden} * kPatchDim), bf16Buffer(backend, kHidden)};
      randomizeBf16(weights.patchEmbedding.weight, uint64_t{kHidden} * kPatchDim, rng, 0.04F);
      randomizeBf16(weights.patchEmbedding.bias, kHidden, rng, 0.02F);
      weights.mergerNorm = {bf16Buffer(backend, kHidden), {}};
      randomizeBf16(weights.mergerNorm.weight, kHidden, rng, 0.25F);
      ops::VisionBlock b;
      b.norm1 = {bf16Buffer(backend, kHidden), {}};
      b.qkv = {bf16Buffer(backend, 3 * uint64_t{kHidden} * kHidden), bf16Buffer(backend, 3 * kHidden)};
      b.projection = {bf16Buffer(backend, uint64_t{kHidden} * kHidden), bf16Buffer(backend, kHidden)};
      b.norm2 = {bf16Buffer(backend, kHidden), {}};
      b.upProjection = {bf16Buffer(backend, 2 * uint64_t{kInter} * kHidden), bf16Buffer(backend, 2 * kInter)};
      b.downProjection = {bf16Buffer(backend, uint64_t{kHidden} * kInter), bf16Buffer(backend, kHidden)};
      randomizeBf16(b.norm1.weight, kHidden, rng, 0.25F);
      randomizeBf16(b.qkv.weight, 3 * uint64_t{kHidden} * kHidden, rng, 0.03F);
      randomizeBf16(b.qkv.bias, 3 * kHidden, rng, 0.02F);
      randomizeBf16(b.projection.weight, uint64_t{kHidden} * kHidden, rng, 0.03F);
      randomizeBf16(b.projection.bias, kHidden, rng, 0.02F);
      randomizeBf16(b.norm2.weight, kHidden, rng, 0.25F);
      randomizeBf16(b.upProjection.weight, 2 * uint64_t{kInter} * kHidden, rng, 0.03F);
      randomizeBf16(b.downProjection.weight, uint64_t{kHidden} * kInter, rng, 0.03F);
      weights.blocks.assign(kLayout.depth, b);
      weights.mergerUpProjection = {bf16Buffer(backend, uint64_t{kOutput} * kMerged), bf16Buffer(backend, kOutput)};
      weights.mergerDownProjection = {bf16Buffer(backend, uint64_t{kOutput} * kOutput), bf16Buffer(backend, kOutput)};
      weights.sentinelTokens = bf16Buffer(backend, 3 * kOutput);
      randomizeBf16(weights.mergerUpProjection.weight, uint64_t{kOutput} * kMerged, rng, 0.02F);
      randomizeBf16(weights.mergerUpProjection.bias, kOutput, rng, 0.02F);
      randomizeBf16(weights.mergerDownProjection.weight, uint64_t{kOutput} * kOutput, rng, 0.02F);
      randomizeBf16(weights.mergerDownProjection.bias, kOutput, rng, 0.02F);
      randomizeBf16(weights.sentinelTokens, 3 * kOutput, rng, 0.2F);

      // Non-multiple-of-3 grid (5x7 patches -> 2x3 aligner -> 2*(3+1)+2 = 10 span tokens)
      const ops::ImageGrid grid{5, 7};
      const uint32_t spanTokens = grid.spanTokens(ops::VisionTower::DeepSeek41);
      require(spanTokens == 10, "5x7 patch grid produces 10 span tokens");
      std::vector<uint8_t> rawPixels(grid.pixelBytes(kPatch));
      std::uniform_int_distribution<int> byteDist(0, 255);
      for (uint8_t &px : rawPixels) px = static_cast<uint8_t>(byteDist(rng));

      const MetalBuffer pixelBuf = test::sharedBuffer(backend, rawPixels.size());
      std::memcpy(pixelBuf.contents(), rawPixels.data(), rawPixels.size());
      const MetalBuffer embedBuf = bf16Buffer(backend, uint64_t{spanTokens} * kOutput);

      ops::DeepSeek41Vision encoder(backend, weights, static_cast<uint32_t>(grid.patches()));
      CommandGraph graph;
      encoder.encode(graph, grid, pixelBuf, embedBuf);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

      const auto actual = bf16Vec(embedBuf, uint64_t{spanTokens} * kOutput);
      const auto expected = referenceEncode(weights, grid, rawPixels);
      double errSq = 0.0, refSq = 0.0;
      for (size_t i = 0; i < actual.size(); ++i) {
        const double d = actual[i] - expected[i];
        errSq += d * d;
        refSq += expected[i] * expected[i];
      }
      const double relRms = std::sqrt(errSq / std::max(refSq, 1e-12));
      std::cout << "DeepSeek41Vision 5x7->10 span tokens relRMS=" << relRms << '\n';
      require(std::isfinite(relRms) && relRms < 2e-2, "DeepSeek41Vision GPU output matches CPU reference");
      for (const uint32_t depth : {kLayout.depth - 1, kLayout.depth + 1}) {
        ops::VisionWeights changed = weights;
        changed.blocks.resize(depth, weights.blocks.back());
        test::rejects([&] { const ops::DeepSeek41Vision vision(backend, changed, static_cast<uint32_t>(grid.patches())); },
                      "vision tower holds " + std::to_string(depth) + " blocks, needs " + std::to_string(kLayout.depth),
                      "a tower of " + std::to_string(depth) + " blocks was accepted");
      }
      std::cout << "DeepSeek-V4.1 vision Metal tests PASS\n";
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "deepseek41-vision-test failed: " << e.what() << '\n';
      return 1;
    }
  }
}
