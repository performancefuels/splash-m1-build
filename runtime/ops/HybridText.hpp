#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentExperts.h"
#include "ops/DeltaProduct.hpp"
#include "ops/DenseLinear.hpp"

#include <functional>
#include <memory>
#include <span>

namespace splash::ops {

struct AttentionLane final {
  uint32_t rowOffset = 0;
  uint32_t rows = 0;
  uint32_t position = 0;
  metal::MetalBuffer pages;
};

struct TextMatrix final {
  metal::MetalBuffer values;
  uint32_t outputs, inputs;
  // Block-32 BF16 scales. The default scaled format is Q8, with Q4/Q6
  // restricted to the selected feed-forward projections.
  metal::MetalBuffer scales{};
  uint32_t packedBits = 0;
  [[nodiscard]] bool isQ8() const noexcept { return !packedBits && static_cast<bool>(scales); }
};

struct DraftHeadMatrix final {
  metal::MetalBuffer codes, scales;
  uint32_t outputs, inputs;
};

struct WideReader final {
  metal::MetalBuffer read, norm;
};

struct WideWriter final {
  metal::MetalBuffer write, retention;
};

struct ExpertMatrix final {
  metal::MetalBuffer codes, scales;
};

// What a decode step guesses future routed layer(s) will route, for missing
// experts to be read while this layer runs: for each row LATENT_ROUTES experts,
// best first, of which the first `perRow` are read ahead. Never changes output.
struct LatentGuess final {
  metal::MetalBuffer routes;
  uint32_t layer = 0, perRow = 0;
  metal::MetalBuffer routes2{};
  uint32_t layer2 = 0, perRow2 = 0;
};
inline constexpr uint32_t kLatentGuessRows = 8;
// Streamed MXFP4 routed expert store interface (implemented by
// model::LatentExpertStore). Keeps runtime/ops free of model dependencies.
class LatentExpertStream {
public:
  virtual ~LatentExpertStream() = default;
  virtual void addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
                       const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                       const std::function<void()> &beside = {}, const LatentGuess &guess = {}) const = 0;
  virtual void addSplitLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows,
                            const metal::MetalBuffer &tileDescs, const metal::MetalBuffer &,
                            const metal::MetalBuffer &, const std::function<void()> &besidePlan,
                            const std::function<void()> &besideFinish, const LatentGuess &guess = {}) const {
    addLoad(graph, layer, rows, false, {}, tileDescs, besidePlan, guess);
    if (besideFinish) besideFinish();
  }
  [[nodiscard]] virtual metal::MetalBuffer slotTable(uint32_t layer) const = 0;
  [[nodiscard]] virtual std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunks() const = 0;
};
struct LatentWeights final {
  TextMatrix gate, down, up;
  metal::MetalBuffer bias, norm;
  ExpertMatrix expand, contract;
  TextMatrix gateDown{};
  const LatentExpertStream *stream = nullptr;
  uint32_t streamLayer = 0;
};

struct SparseWeights final {
  TextMatrix q, k, v, out;
  TextMatrix indexQ, indexK, heads;
  metal::MetalBuffer normQ, biasQ, normK, biasK;
  TextMatrix kvIndexK{}, qHeads{};
};

struct PredictionWeights final {
  metal::MetalBuffer normE, normH;
  TextMatrix projection;
  metal::MetalBuffer attentionNorm, shortcutNorm, ffnNorm, outputNorm;
  SparseWeights attention;
  TextMatrix up, down;
  LatentWeights routed;
};

enum class SparsePass { Target, Prediction, PredictionCache };

enum class TextEpilogue { None, Relu2, Add };

struct SparseHistory final {
  metal::MetalBuffer keys, keyScales;
  metal::MetalBuffer values, valueScales;
  metal::MetalBuffer index, indexScales;
};

// Scratch belongs to one command at a time. Each layer consumes the preceding
// layer's residuals in place. The routed path's input survives the mixer.
class HybridText final {
public:
  using ScratchAllocator = std::function<metal::MetalBuffer(uint64_t bytes)>;
  HybridText(metal::MetalBackend &backend, uint32_t rows, uint32_t context, ScratchAllocator borrow = {});
  // Re-zeros the 64 guard rows beyond groupedLatent_ and expertHidden_ after borrowed memory held experts.
  void zeroGuardRows() const noexcept;
  void embed(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const metal::MetalBuffer &table,
             uint32_t rows) const;
  void read(metal::CommandGraph &graph, const WideReader &reader, const metal::MetalBuffer &out, uint32_t rows) const;
  void readPair(metal::CommandGraph &graph, const WideReader &readerA, const metal::MetalBuffer &outA,
                const WideReader &readerB, const metal::MetalBuffer &outB, uint32_t rows) const;
  void write(metal::CommandGraph &graph, const WideWriter &writer, uint32_t rows) const;
  void writeRead(metal::CommandGraph &graph, const WideWriter &writer, const WideReader &reader,
                 const metal::MetalBuffer &out, uint32_t rows) const;
  void writeReadPair(metal::CommandGraph &graph, const WideWriter &writer, const WideReader &readerA,
                     const metal::MetalBuffer &outA, const WideReader &readerB, const metal::MetalBuffer &outB,
                     uint32_t rows) const;
  void project(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
               const metal::MetalBuffer &out, uint32_t rows, bool floatOutput = false,
               TextEpilogue epilogue = TextEpilogue::None) const;
  void projectSplitF32Bf16(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                           const metal::MetalBuffer &outF32, const metal::MetalBuffer &outBf16, uint32_t out0,
                           uint32_t out1, uint32_t rows) const;
  void projectSplit2(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out0Buf, const metal::MetalBuffer &out1Buf, uint32_t out0,
                     uint32_t out1, uint32_t rows) const;
  void projectSplit3(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out0Buf, const metal::MetalBuffer &out1Buf,
                     const metal::MetalBuffer &out2Buf, uint32_t out0, uint32_t out1, uint32_t out2,
                     uint32_t rows) const;
  void dense(metal::CommandGraph &graph, const TextMatrix &up, const TextMatrix &down, uint32_t rows) const;
  void routedPrepare(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows) const;
  void routedExecute(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows) const;
  void routedExecuteDescs(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows,
                          const metal::MetalBuffer &descs) const;
  void routedCombine(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows) const;
  void routed(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows, bool isPrefill = false) const;
  // A measurement's (SPLASH_NANO_ROUTES=<file>): guess `which` of a decode step, what `weights`' router says of the
  // residuals as they stand now, read by `reader`; then record a visit's routes with the guesses made at it. Neither
  // changes what the model computes.
  static constexpr uint32_t guessCount = 3, guessRows = 8;
  [[nodiscard]] static const char *routesFile() noexcept;
  void guess(metal::CommandGraph &graph, uint32_t which, const WideReader &reader, const LatentWeights &weights,
             uint32_t rows) const;
  void recordRoutes(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, uint32_t guesses) const;
  // SPLASH_NANO_AHEAD=<n>: how many experts a row a decode step reads ahead for its next routed layer; 0, none.
  [[nodiscard]] static uint32_t aheadPerRow() noexcept;
  // SPLASH_NANO_AHEAD_L2=<n>: optional 2-layers-ahead guess count per row (0 = off).
  [[nodiscard]] static uint32_t aheadL2PerRow() noexcept;
  // SPLASH_NANO_SPLIT=1: overlap resident expert GPU execution with NVMe miss reads (bit-exact).
  [[nodiscard]] static bool splitEnabled() noexcept;
  // What `weights`' router, `layer` of the store, chooses from the residuals as they stand now, read by `reader`.
  [[nodiscard]] LatentGuess foretell(metal::CommandGraph &graph, const WideReader &reader, const LatentWeights &weights,
                                     uint32_t rows) const;
  [[nodiscard]] LatentGuess foretell2(metal::CommandGraph &graph, const WideReader &reader1,
                                      const LatentWeights &weights1, const WideReader *reader2,
                                      const LatentWeights *weights2, uint32_t rows) const;
  [[nodiscard]] const metal::MetalBuffer &routesBuffer() const noexcept { return routes_; }
  [[nodiscard]] const metal::MetalBuffer &tileDescsBuffer() const noexcept { return tileDescs_; }
  [[nodiscard]] const metal::MetalBuffer &hitTileDescsBuffer() const noexcept { return hitTileDescs_; }
  [[nodiscard]] const metal::MetalBuffer &missTileDescsBuffer() const noexcept { return missTileDescs_; }
  void attention(metal::CommandGraph &graph, const SparseWeights &weights, const SparseHistory &cache,
                 uint32_t offset, uint32_t rows, SparsePass pass = SparsePass::Target) const;
  void attention(metal::CommandGraph &graph, const SparseWeights &weights, const SparseHistory &cache,
                 std::span<const AttentionLane> lanes, SparsePass pass = SparsePass::Target) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const metal::MetalBuffer &embedding, const metal::MetalBuffer &hidden,
               uint32_t offset, uint32_t rows, bool cacheOnly) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const metal::MetalBuffer &embedding, const metal::MetalBuffer &hidden,
               std::span<const AttentionLane> lanes, bool cacheOnly) const;
  void propose(metal::CommandGraph &graph, const DraftHeadMatrix &head, const metal::MetalBuffer &id,
               uint32_t allowMask = TEXT_ALLOW_ALL, float invTemperature = 0.0f, uint64_t seed = 0,
               const metal::MetalBuffer &draftLogits = {}) const;
  void proposeBatch(metal::CommandGraph &graph, const DraftHeadMatrix &head, const metal::MetalBuffer &idsOut,
                    const metal::MetalBuffer &rowParams, uint32_t rows,
                    const metal::MetalBuffer &draftLogits = {}) const;
  void projectArgmax(metal::CommandGraph &graph, const TextMatrix &head, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t allowMask,
                     std::span<const uint32_t> rowMasks = {}) const;
  void logitsArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &rowMasks,
                    const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t outputs) const;
  void logitsGumbelArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
                          const metal::MetalBuffer &summaries, const metal::MetalBuffer &draftRowParams,
                          const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t outputs) const;
  void filterLogits(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
                    const metal::MetalBuffer &filterRows, const metal::MetalBuffer &summaries,
                    const metal::MetalBuffer &tgSums, const metal::MetalBuffer &candidates, uint32_t rows,
                    uint32_t outputs) const;
  void packVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &anchorIds,
                     const metal::MetalBuffer &draftIds, const metal::MetalBuffer &meta,
                     const metal::MetalBuffer &targetIds, uint32_t lanes) const;
  void packDFlashVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &treeTokens,
                           const metal::MetalBuffer &treeSizes, const metal::MetalBuffer &meta,
                           const metal::MetalBuffer &targetIds, uint32_t lanes) const;
  void packMtpCacheRows(metal::CommandGraph &graph, const metal::MetalBuffer &targetIds,
                        const metal::MetalBuffer &batchReadout, const metal::MetalBuffer &prevReadouts,
                        const metal::MetalBuffer &meta, const metal::MetalBuffer &mtpTokens,
                        const metal::MetalBuffer &mtpHidden, uint32_t maxCount, uint32_t lanes) const;
  void gatherRows(metal::CommandGraph &graph, const metal::MetalBuffer &src, const metal::MetalBuffer &indices,
                  const metal::MetalBuffer &dst, uint32_t count) const;

  // Between text commands only. Keep the tiled projections' zero guard rows private.
  [[nodiscard]] metal::MetalBuffer idleScratch() const {
    return expertHidden_.view(0, uint64_t{capacity_} * LATENT_ROUTES * LATENT_HIDDEN * 2);
  }

  metal::MetalBuffer prediction;

  metal::MetalBuffer streams, input, shortcut, update, pages;
  DeltaProductBuffers delta;

private:
  metal::MetalBackend &backend_;
  DenseLinear linear_;
  uint32_t capacity_, context_;
  metal::MetalBuffer zeros_, expanded_, latent_, logits_, routes_, grouped_, tileDescs_, hitTileDescs_, missTileDescs_,
      groupedLatent_, scales_, expertHidden_, expertOut_, routedOut_, unpacked_;
  metal::MetalBuffer guessNorm_, guessLogits_, guessRoutes_, guessRoutes2_, guessScales_;
  metal::MetalBuffer queries_, keys_, values_, indexQ_, indexK_, indexHeads_, scores_, positions_;
  metal::MetalBuffer selectScratch_, mqaPartials_, mqaMeta_;
};

} // namespace splash::ops
