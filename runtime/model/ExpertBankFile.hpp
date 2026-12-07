#pragma once

// The sidecar of a store's expert banks (SPLASH_EXPERT_BANKS): one GGUF of the experts a MoE block keeps in compact,
// permanent planes of formats of their own (ops::ExpertBanks) beside the cold experts its store streams. Nothing
// else selects it: a store of a model whose environment names no sidecar is unchanged, and one that names a sidecar
// the store cannot run is refused, never run on its cold rows alone.
//
// general.architecture is "splash-expert-banks". Each bank of store block B and ordinal K (0, then 1) is
//   blk.B.bank.K.ids       an integer array of the n routed experts' ids it holds, none twice in a block,
//   blk.B.bank.K.gate      the gate, up and down rows of those experts in the order of the ids, each a
//   blk.B.bank.K.up        quantized tensor [inputs, rows of an expert, n] of one GGUF format, whole plane tiles
//   blk.B.bank.K.down      (the cold rows' own shapes: gate and up hidden to intermediate, down back).
// Every tensor and every blk.* key must be a bank's, and every bank complete. Rows are read in place and repacked
// by the image writer as any GGUF's (model/GgufPreparation.hpp); a bank holds no scale of its own, so the store
// checks that the block's experts it names scale their products by 1 (ExpertStore::bind).

#include "metal/MetalBackend.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightStore.hpp"
#include "ops/MoE.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace splash::model {


// One bank of one store block as the sidecar plans it.
struct ExpertBankPlan final {
  uint32_t block = 0;
  ops::ExpertBank bank;
  // The planes of its three projections, repacked from the sidecar's rows, in an image of `bytes`.
  gguf::Image image;
  // Where each projection's plane0, plane1 and meta lie in the image: offset and bytes (no bytes for a format
  // without plane1).
  struct Plane final {
    uint64_t offset = 0, bytes = 0;
  };
  std::array<std::array<Plane, 3>, 3> planes{};
};

class ExpertBankFile final {
public:
  // Opens the sidecar at `path` for a store of `blocks` blocks of `shape`'s experts; throws GgufError for a file
  // that is no sidecar and std::invalid_argument for one that does not fit the model.
  [[nodiscard]] static std::shared_ptr<const ExpertBankFile> open(const std::filesystem::path &path,
                                                                  ops::MoeShape shape, uint32_t blocks);
  // The sidecar the environment names, or none when it names none.
  [[nodiscard]] static std::shared_ptr<const ExpertBankFile> fromEnvironment(ops::MoeShape shape, uint32_t blocks);
  ExpertBankFile(const ExpertBankFile &) = delete;
  ExpertBankFile &operator=(const ExpertBankFile &) = delete;

  // The banks, by block and ordinal.
  [[nodiscard]] const std::vector<ExpertBankPlan> &plans() const noexcept { return plans_; }
  // The bytes of every bank's image.
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  // The open file as it was opened (WeightSource::identity), which the persistent cache namespace names.
  [[nodiscard]] std::array<int64_t, 5> identity() const noexcept;
  // Writes `plan`'s planes into `image`, a buffer of plan.image.bytes, from the file; throws once it changed.
  void write(metal::MetalBackend &backend, const ExpertBankPlan &plan, const metal::MetalBuffer &image) const;

private:
  explicit ExpertBankFile(const std::filesystem::path &path);

  OpenGguf file_;
  std::vector<ExpertBankPlan> plans_;
  uint64_t bytes_ = 0;
};

} // namespace splash::model
