#pragma once

// What a resident expert is worth keeping: how likely the next few decode
// passes are to need it, estimated from how it was used. A trial's rule for
// the slots a streamed store recycles (SPLASH_EXPERT_KEEP names its file), in
// place of ARC's (model/SlotRecycler.hpp). It decides only what stays in
// memory, never what a step computes.
//
// The file, little-endian: "SXKP", version 1, the blocks, a block's experts
// and the features (uint32 each), then the features' weights and each
// expert's log popularity ([blocks][experts]), F32.
//
// One thread at a time uses it (no locking), as the recycler it ranks for.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace splash::model {

class ExpertWorth final {
public:
  static constexpr uint32_t kMagic = 0x504B5853, kVersion = 1;
  // The half-lives of the decayed use counts, in decode passes.
  static constexpr std::array<float, 6> kHalfLives{1, 3, 10, 30, 100, 400};
  static constexpr uint32_t kFeatures = kHalfLives.size() + 6;

  // Every weight and popularity zero, for a fit's first pass.
  ExpertWorth(uint32_t blocks, uint32_t experts, uint32_t expertsPerToken)
      : blocks_(blocks), experts_(experts), perToken_(expertsPerToken), popularity_(cells()),
        counts_(cells() * kHalfLives.size()), last_(cells(), kNever), share_(cells()), shareAt_(cells(), kNever),
        worth_(cells()), worthAt_(cells(), -1.0F) {
    if (!blocks || !experts || !expertsPerToken) throw std::invalid_argument("expert worths of no experts");
    for (size_t h = 0; h < kHalfLives.size(); ++h) decay_[h] = std::pow(0.5F, 1.0F / kHalfLives[h]);
  }
  ExpertWorth(const std::filesystem::path &path, uint32_t blocks, uint32_t experts, uint32_t expertsPerToken)
      : ExpertWorth(blocks, experts, expertsPerToken) {
    std::ifstream in(path, std::ios::binary);
    std::array<uint32_t, 5> head{};
    in.read(reinterpret_cast<char *>(head.data()), sizeof head);
    if (!in || head != std::array<uint32_t, 5>{kMagic, kVersion, blocks, experts, kFeatures})
      throw std::invalid_argument("an expert keep file of another model or version: " + path.string());
    in.read(reinterpret_cast<char *>(weights_.data()), sizeof weights_);
    in.read(reinterpret_cast<char *>(popularity_.data()), std::streamsize(popularity_.size() * sizeof(float)));
    if (!in || in.peek() != std::ifstream::traits_type::eof())
      throw std::invalid_argument("an expert keep file has another size: " + path.string());
    const auto finite = [](float value) { return std::isfinite(value); };
    if (!std::ranges::all_of(weights_, finite) || !std::ranges::all_of(popularity_, finite))
      throw std::invalid_argument("an expert keep file holds a value that is not finite: " + path.string());
  }

  // A decode pass begins: every count ages by one.
  void beginPass() {
    for (size_t at = 0; at < counts_.size(); at += kHalfLives.size())
      for (size_t h = 0; h < kHalfLives.size(); ++h) counts_[at + h] *= decay_[h];
    ++now_;
  }
  // A decode step of the pass runs the expert.
  void used(uint32_t block, uint32_t expert) {
    const size_t at = cell(block, expert);
    for (size_t h = 0; h < kHalfLives.size(); ++h) counts_[at * kHalfLives.size() + h] += 1.0F;
    last_[at] = now_;
    worthAt_[at] = -1.0F;
  }
  // `hits` of a prompt chunk's `rows` rows route to the expert: its share is a
  // running mean over such rows, half of it from the last kPromptRows.
  void prompted(uint32_t block, uint32_t expert, uint32_t hits, uint32_t rows) {
    if (!hits || !rows) return;
    const size_t at = cell(block, expert);
    const float old = std::pow(0.5F, float(rows) / kPromptRows);
    share_[at] = share_[at] * old + (1.0F - old) * float(hits) / float(rows) * float(experts_) / float(perToken_);
    shareAt_[at] = now_;
    last_[at] = std::max(last_[at], now_ - 1.0F);
    worthAt_[at] = -1.0F;
  }

  // The larger, the sooner it is likely to be needed.
  [[nodiscard]] float worth(uint32_t block, uint32_t expert) {
    const size_t at = cell(block, expert);
    if (worthAt_[at] != now_) {
      const std::array<float, kFeatures> f = features(block, expert);
      float sum = 0.0F;
      for (size_t i = 0; i < f.size(); ++i) sum += f[i] * weights_[i];
      worth_[at] = sum;
      worthAt_[at] = now_;
    }
    return worth_[at];
  }
  [[nodiscard]] std::array<float, kFeatures> features(uint32_t block, uint32_t expert) const {
    const size_t at = cell(block, expert), n = kHalfLives.size();
    std::array<float, kFeatures> f{};
    for (size_t h = 0; h < n; ++h) f[h] = std::sqrt(counts_[at * n + h] * (1.0F - decay_[h]));
    const float since = now_ - last_[at], aged = now_ - shareAt_[at], share = std::sqrt(share_[at]);
    f[n] = std::log1p(since) / 10.0F;
    f[n + 1] = popularity_[at];
    f[n + 2] = share * std::exp(-aged / 30.0F);
    f[n + 3] = share * std::exp(-aged / 300.0F);
    f[n + 4] = std::exp(-aged / 60.0F);
    f[n + 5] = 1.0F;
    return f;
  }
  [[nodiscard]] float now() const noexcept { return now_; }

private:
  static constexpr float kNever = -1e4F, kPromptRows = 256.0F;
  [[nodiscard]] size_t cells() const noexcept { return size_t{blocks_} * experts_; }
  [[nodiscard]] size_t cell(uint32_t block, uint32_t expert) const noexcept { return size_t{block} * experts_ + expert; }

  uint32_t blocks_ = 0, experts_ = 0, perToken_ = 0;
  std::array<float, kFeatures> weights_{};
  std::array<float, kHalfLives.size()> decay_{};
  std::vector<float> popularity_, counts_, last_, share_, shareAt_, worth_, worthAt_;
  // Decode passes begun. A float holds them exactly for 97 days at 2 a second.
  float now_ = 0.0F;
};

} // namespace splash::model
