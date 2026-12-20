#pragma once

#include <cstdint>
#include <optional>
#include <span>

namespace splash::model {

// The lane a request's images are prepared on, over as many attempts as it
// has images to encode (ResidentDecoder::resume). No request owns the lane
// until the attempt that grants it, and the engine does not say that a
// request without a lane ended: one that stopped coming back loses the lane
// to the second attempt in a row of another that finds no other.
class LanePreparation final {
public:
  struct Choice final {
    // The lane the attempt works on: none while every free lane is another
    // request's to prepare.
    std::optional<uint32_t> lane;
    // The lane holds what this request's earlier attempts encoded.
    bool continues = false;
    bool operator==(const Choice &) const = default;
  };

  // `owners` holds, by lane, the request that owns it.
  [[nodiscard]] Choice choose(uint64_t request, std::span<const std::optional<uint64_t>> owners) {
    if (kept_ && kept_->request == request) {
      kept_->contested = false;
      return {kept_->lane, true};
    }
    for (uint32_t lane = 0; lane < owners.size(); ++lane)
      if (!owners[lane] && !(kept_ && kept_->lane == lane))
        return {lane, false};
    if (!kept_)
      return {};
    if (!kept_->contested) {
      kept_->contested = true;
      return {};
    }
    const uint32_t lane = kept_->lane;
    kept_.reset();
    return {lane, false};
  }

  // The request goes on with `lane` at its next attempt.
  void keep(uint64_t request, uint32_t lane) noexcept { kept_ = Kept{request, lane}; }

  // The request's preparation is over: its lane was granted, or refused.
  void release(uint64_t request) noexcept {
    if (kept_ && kept_->request == request)
      kept_.reset();
  }

private:
  struct Kept final {
    uint64_t request = 0;
    uint32_t lane = 0;
    // Another request found no other lane since this one's last attempt.
    bool contested = false;
  };
  std::optional<Kept> kept_;
};

} // namespace splash::model
