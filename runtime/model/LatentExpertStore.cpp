#include "model/LatentExpertStore.hpp"
#include "model/NanoExpertCodec.hpp"

#include "model/ExpertWorth.hpp"
#include "model/SlotRecycler.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::model {
namespace {

bool isScan(bool isPrefill, uint32_t rows) {
  // A partial prompt page is reused like decode. Let its hits earn
  // residency without charging the work to decode.
  return isPrefill && rows >= kv::kPageTokens;
}

constexpr uint64_t kHostPageBytes = 16384;
constexpr uint32_t kInvalidSlot = UINT32_MAX;
// The readers a decode step's guesses are read on at once (SPLASH_NANO_AHEAD_READERS). Two experts at once take the
// drive's full speed or nearly; more would share it and all end late, where these end in order, the likeliest first,
// and those left when the layer asks are dropped.
uint32_t guessReaders() noexcept {
  static const uint32_t count = [] {
    const char *text = std::getenv("SPLASH_NANO_AHEAD_READERS");
    const long value = text ? std::strtol(text, nullptr, 10) : 2;
    return static_cast<uint32_t>(std::clamp<long>(value, 1, kSsdReaders));
  }();
  return count;
}
uint32_t specMaxItems() noexcept {
  static const uint32_t count = [] {
    const char *text = std::getenv("SPLASH_NANO_AHEAD_MAX");
    const long value = text ? std::strtol(text, nullptr, 10) : 4;
    return static_cast<uint32_t>(std::clamp<long>(value, 1, 8));
  }();
  return count;
}
constexpr uint64_t kGgufMxfp4BlockBytes = 17u;
constexpr uint64_t kGgufExpertBlocks = LATENT_W1_SCALES_BYTES; // 4096 * (768/32) = 768 * (4096/32) = 98,304
constexpr uint64_t kGgufExpertMatrixBytes = kGgufExpertBlocks * kGgufMxfp4BlockBytes;
static_assert(LATENT_W1_SCALES_BYTES == LATENT_W2_SCALES_BYTES &&
              LATENT_W1_CODES_BYTES == kGgufExpertBlocks * 16u &&
              LATENT_W2_CODES_BYTES == kGgufExpertBlocks * 16u);

uint64_t slotTableBytesFor(uint32_t numLayers) noexcept {
  return uint64_t{numLayers} * LATENT_EXPERTS * sizeof(uint32_t);
}

uint64_t expertKey(uint32_t layer, uint32_t expert) noexcept {
  return (uint64_t{layer} << 16) | expert;
}

uint32_t encodeSlot(uint32_t chunk, uint32_t local) noexcept {
  return (chunk << 24) | (local & 0xFFFFFFu);
}

struct AlignedRead final {
  const WeightSource *file = nullptr;
  uint64_t alignedStart = 0;
  uint64_t inPage = 0;
  uint64_t readLen = 0;
};

AlignedRead planAlignedRead(const WeightSource &file, uint64_t dataOffset, uint64_t len) {
  const uint64_t fileOff = file.dataOffset() + dataOffset;
  const uint64_t alignedStart = fileOff & ~(kHostPageBytes - 1);
  const uint64_t inPage = fileOff - alignedStart;
  const uint64_t alignedEnd = (fileOff + len + kHostPageBytes - 1) & ~(kHostPageBytes - 1);
  const uint64_t readLen = std::min(alignedEnd, file.bytes()) - alignedStart;
  if (inPage + len > readLen) throw std::invalid_argument("streamed expert slice runs past file end");
  return {&file, alignedStart, inPage, readLen};
}

struct PlannedSource final {
  LatentExpertSource raw;
  bool isGguf = false;
  bool contiguous = false;
  uint64_t fileOffset = 0;
  uint64_t alignedStart = 0;
  uint64_t inPage = 0;
  uint64_t readLen = 0;
  const WeightSource *mixed = nullptr;
  uint64_t mixedOffset = 0;
  AlignedRead ggufW1{};
  AlignedRead ggufW2{};
};

PlannedSource planSource(const LatentExpertSource &src) {
  if (!src.w1Codes) {
    if (!src.ggufW1.file || !src.ggufW2.file || src.ggufW1.bytes != kGgufExpertMatrixBytes ||
        src.ggufW2.bytes != kGgufExpertMatrixBytes)
      throw std::invalid_argument("missing or invalid streamed GGUF latent expert source");
    PlannedSource p{src};
    p.isGguf = true;
    p.ggufW1 = planAlignedRead(*src.ggufW1.file, src.ggufW1.offset, kGgufExpertMatrixBytes);
    p.ggufW2 = planAlignedRead(*src.ggufW2.file, src.ggufW2.offset, kGgufExpertMatrixBytes);
    return p;
  }
  if (!src.w1Scales || !src.w2Codes || !src.w2Scales)
    throw std::invalid_argument("missing streamed latent expert source tensor");
  if (src.w1Codes->bytes != LATENT_W1_CODES_BYTES || src.w1Scales->bytes != LATENT_W1_SCALES_BYTES ||
      src.w2Codes->bytes != LATENT_W2_CODES_BYTES || src.w2Scales->bytes != LATENT_W2_SCALES_BYTES)
    throw std::invalid_argument("unexpected streamed latent expert tensor size");
  PlannedSource p{src};
  if (src.w1Codes->file && src.w1Codes->file == src.w1Scales->file && src.w1Codes->file == src.w2Codes->file &&
      src.w1Codes->file == src.w2Scales->file && src.w1Scales->offset == src.w1Codes->offset + LATENT_W1_CODES_BYTES &&
      src.w2Codes->offset == src.w1Scales->offset + LATENT_W1_SCALES_BYTES &&
      src.w2Scales->offset == src.w2Codes->offset + LATENT_W2_CODES_BYTES) {
    const uint64_t fileOff = src.w1Codes->file->dataOffset() + src.w1Codes->offset;
    const uint64_t alignedStart = fileOff & ~(kHostPageBytes - 1);
    const uint64_t inPage = fileOff - alignedStart;
    const uint64_t alignedEnd = (fileOff + LATENT_EXPERT_SLOT_BYTES + kHostPageBytes - 1) & ~(kHostPageBytes - 1);
    const uint64_t readLen = std::min(alignedEnd, src.w1Codes->file->bytes()) - alignedStart;
    if (inPage + LATENT_EXPERT_SLOT_BYTES <= readLen && readLen <= LATENT_EXPERT_SLOT_STRIDE) {
      p.contiguous = true;
      p.fileOffset = fileOff;
      p.alignedStart = alignedStart;
      p.inPage = inPage;
      p.readLen = readLen;
    }
  }
  return p;
}

uint64_t readExpertIntoSlot(const PlannedSource &src, uint8_t *slotPtr) {
  if (src.mixed) {
    src.mixed->readFile(src.mixedOffset, {slotPtr, nano::expertBytes});
    nano::expandExpert(slotPtr);
    return nano::expertBytes;
  }
  if (src.isGguf) {
    thread_local std::vector<uint8_t> raw(kGgufExpertMatrixBytes + 2 * kHostPageBytes);
    src.ggufW1.file->readFile(src.ggufW1.alignedStart, {raw.data(), src.ggufW1.readLen});
    unpackGgmlMxfp4Matrix(raw.data() + src.ggufW1.inPage, slotPtr, slotPtr + LATENT_W1_SCALES_OFF, kGgufExpertBlocks);
    src.ggufW2.file->readFile(src.ggufW2.alignedStart, {raw.data(), src.ggufW2.readLen});
    unpackGgmlMxfp4Matrix(raw.data() + src.ggufW2.inPage, slotPtr + LATENT_W2_CODES_OFF,
                          slotPtr + LATENT_W2_SCALES_OFF, kGgufExpertBlocks);
    return src.ggufW1.readLen + src.ggufW2.readLen;
  }
  if (src.contiguous) {
    src.raw.w1Codes->file->readFile(src.alignedStart, {slotPtr, src.readLen});
    if (src.inPage) std::memmove(slotPtr, slotPtr + src.inPage, LATENT_EXPERT_SLOT_BYTES);
    return src.readLen;
  }
  src.raw.w1Codes->read(0, {slotPtr, LATENT_W1_CODES_BYTES});
  src.raw.w1Scales->read(0, {slotPtr + LATENT_W1_SCALES_OFF, LATENT_W1_SCALES_BYTES});
  src.raw.w2Codes->read(0, {slotPtr + LATENT_W2_CODES_OFF, LATENT_W2_CODES_BYTES});
  src.raw.w2Scales->read(0, {slotPtr + LATENT_W2_SCALES_OFF, LATENT_W2_SCALES_BYTES});
  return LATENT_EXPERT_SLOT_BYTES;
}

struct ChunkPlan final {
  std::vector<uint32_t> slotsPerChunk;
  std::vector<uint32_t> firstSlot;
  uint32_t capSlots = 0;
  uint32_t floorSlots = 0;
  uint32_t floorChunks = 0;
  // The lent chunk's slots. It is no chunk of the plan: while it is with the experts its slots follow the live
  // chunks', so the elastic chunks stay live while a prompt has it.
  uint32_t lentSlots = 0;
};

ChunkPlan buildChunkPlan(uint32_t numLayers, const LatentExpertStoreOptions &opt, uint64_t maxBufferBytes) {
  const uint64_t tables = slotTableBytesFor(numLayers);
  const uint32_t totalExperts = numLayers * LATENT_EXPERTS;
  const uint64_t minBytes = LatentExpertStore::minimumBytes(numLayers);
  if (opt.memoryBytes < minBytes)
    throw std::invalid_argument("expert memory (" + std::to_string(opt.memoryBytes >> 20) +
                                " MiB) is below minimum (" + std::to_string(minBytes >> 20) + " MiB)");
  const uint32_t capSlots =
      std::min<uint32_t>(totalExperts, static_cast<uint32_t>((opt.memoryBytes - tables) / LATENT_EXPERT_SLOT_STRIDE));
  if (capSlots < LATENT_EXPERTS)
    throw std::invalid_argument("expert memory does not hold one full layer of routed experts");

  uint32_t floorSlots = 0;
  if (opt.floorBytes > 0) {
    if (opt.floorBytes < minBytes || opt.floorBytes > opt.memoryBytes)
      throw std::invalid_argument("expert floor bytes outside [minimumBytes, memoryBytes]");
    floorSlots = std::clamp<uint32_t>(static_cast<uint32_t>((opt.floorBytes - tables) / LATENT_EXPERT_SLOT_STRIDE),
                                      LATENT_EXPERTS, capSlots);
  } else {
    const double share = std::clamp(opt.floorShare, 0.0, 1.0);
    floorSlots = std::clamp<uint32_t>(static_cast<uint32_t>(double(capSlots) * share), LATENT_EXPERTS, capSlots);
  }

  const uint64_t largestBuf = opt.bufferBytes ? std::min(opt.bufferBytes, maxBufferBytes) : maxBufferBytes;
  const uint32_t maxChunkSlots = static_cast<uint32_t>(largestBuf / LATENT_EXPERT_SLOT_STRIDE);
  if (!maxChunkSlots) throw std::invalid_argument("device maxBufferLength cannot hold a single expert slot");

  // The lent chunk is taken out of the floor, so that the floor and it together are the floor asked for and every
  // elastic slot stays releasable (Pixtral's loan); one full layer stays in the floor proper.
  uint32_t lentSlots = 0;
  if (opt.lend && capSlots > LATENT_EXPERTS) {
    const uint32_t wantLent =
        static_cast<uint32_t>((opt.lendBytes + LATENT_EXPERT_SLOT_STRIDE - 1u) / LATENT_EXPERT_SLOT_STRIDE);
    lentSlots = std::min({capSlots - LATENT_EXPERTS, maxChunkSlots, std::max(1u, wantLent)});
    const uint32_t fixedSlots = std::clamp<uint32_t>(floorSlots, LATENT_EXPERTS + lentSlots, capSlots);
    if ((fixedSlots - lentSlots + maxChunkSlots - 1u) / maxChunkSlots >= LATENT_EXPERT_MAX_CHUNKS) lentSlots = 0;
    else floorSlots = fixedSlots - lentSlots;
  }

  ChunkPlan plan;
  plan.capSlots = capSlots;
  plan.floorSlots = floorSlots;

  uint32_t remFloor = floorSlots;
  while (remFloor > 0) {
    const uint32_t take = std::min(remFloor, maxChunkSlots);
    plan.slotsPerChunk.push_back(take);
    remFloor -= take;
  }
  plan.floorChunks = static_cast<uint32_t>(plan.slotsPerChunk.size());

  uint32_t remElastic = capSlots - floorSlots - lentSlots;
  plan.lentSlots = lentSlots;
  const uint32_t fixedChunks = plan.floorChunks + (lentSlots ? 1u : 0u);
  if (remElastic > 0) {
    if (fixedChunks >= LATENT_EXPERT_MAX_CHUNKS)
      throw std::invalid_argument("expert floor already fills LATENT_EXPERT_MAX_CHUNKS");
    const uint32_t maxElasticChunks = LATENT_EXPERT_MAX_CHUNKS - fixedChunks;
    uint32_t elasticSlots =
        std::max<uint32_t>(1u, static_cast<uint32_t>(opt.elasticChunkBytes / LATENT_EXPERT_SLOT_STRIDE));
    const uint32_t minElasticSlots = (remElastic + maxElasticChunks - 1u) / maxElasticChunks;
    elasticSlots = std::clamp(std::max(elasticSlots, minElasticSlots), 1u, maxChunkSlots);
    while (remElastic > 0) {
      const uint32_t take = std::min(remElastic, elasticSlots);
      plan.slotsPerChunk.push_back(take);
      remElastic -= take;
    }
  }
  if (plan.slotsPerChunk.size() + (lentSlots ? 1u : 0u) > LATENT_EXPERT_MAX_CHUNKS)
    throw std::invalid_argument("expert cache exceeds LATENT_EXPERT_MAX_CHUNKS");
  plan.firstSlot.reserve(plan.slotsPerChunk.size() + 1);
  uint32_t cursor = 0;
  for (uint32_t n : plan.slotsPerChunk) {
    plan.firstSlot.push_back(cursor);
    cursor += n;
  }
  plan.firstSlot.push_back(cursor);
  return plan;
}

} // namespace

struct LatentExpertStore::Impl final {
  struct SlotOwner final {
    uint32_t layer = UINT32_MAX;
    uint32_t expert = UINT32_MAX;
    [[nodiscard]] bool valid() const noexcept { return layer != UINT32_MAX; }
  };
  struct PendingRead final {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t slot = 0;
  };
  struct AheadState final {
    uint32_t layer = UINT32_MAX;
    std::vector<PendingRead> items;
    std::shared_ptr<SsdReaders::Batch> batch;
    bool usePrefill = true;
  };

  metal::MetalBackend &backend;
  std::shared_ptr<const void> sourcesOwner;
  std::shared_ptr<SsdReaders> readers;
  std::function<void()> checkSources;
  std::vector<std::vector<PlannedSource>> layers;
  uint32_t numLayers = 0;
  uint32_t prefillLayers = 0;
  uint32_t prefillAheadMinRows = 1024u;
  uint32_t prefillAheadMinDistinct = 416u;
  ChunkPlan plan;

  mutable std::mutex mutex;
  std::vector<metal::MetalBuffer> slotTables;
  std::vector<metal::MetalBuffer> chunks;
  metal::MetalBuffer lentBuffer;
  uint32_t liveChunkCount = 0;
  uint32_t allocatedChunkCount = 0;
  uint64_t borrowedBytes = 0;
  std::atomic<bool> lendingState{false};
  std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunkList;

  SlotRecycler recycler;
  std::optional<ExpertWorth> worth;
  std::vector<SlotOwner> owners;
  uint64_t residentCount = 0;
  uint64_t loadSeq = 0;
  bool released = false;
  bool failed = false;
  std::string failure;

  // Scratch vectors reused across load() calls under mutex.
  std::vector<uint32_t> scratchMissing;
  std::vector<PendingRead> scratchReads;

  // The previous large chunk predicts the next layer's routes. A cold
  // layer prefetches all experts. Unpredicted routes still load on demand.
  using ExpertMask = std::array<uint64_t, LATENT_EXPERTS / 64>;
  std::vector<ExpertMask> previousRoutes;

  bool scanned = false;

  void resetPredictions() {
    scanned = false;
    previousRoutes.resize(numLayers);
    for (auto &mask : previousRoutes) mask.fill(~uint64_t{0});
  }

  // Prepared by load() and launched on `then` once the next GPU buffer is committed.
  AheadState pendingAhead;
  AheadState activeAhead;
  // Zero-pollution host-RAM speculative staging ring for decode read-ahead:
  // wrong or halted guesses never touch SlotRecycler or evict resident experts.
  struct SpecBuf final {
    std::vector<uint8_t> data;
    uint32_t layer = UINT32_MAX;
    uint32_t expert = UINT32_MAX;
    uint64_t inPage = 0;
    std::atomic<bool> ok{false};
    SpecBuf() : data(LATENT_EXPERT_SLOT_STRIDE) {}
  };
  struct DecodeAhead final {
    std::vector<std::shared_ptr<SpecBuf>> items;
    std::shared_ptr<SsdReaders::Batch> batch;
  };
  std::vector<std::shared_ptr<SpecBuf>> specPool;
  std::vector<std::shared_ptr<SpecBuf>> futureReady;
  DecodeAhead pendingSpec, activeSpec, drainingSpec;

  struct PendingSpecCopy final {
    size_t batchIdx = 0;
    std::shared_ptr<SpecBuf> buf;
    uint32_t slot = 0;
    uint32_t layer = 0;
    uint32_t expert = 0;
  };
  struct SplitInFlight final {
    uint32_t layer = 0;
    uint32_t rows = 0;
    uint64_t thisLoad = 0;
    uint32_t distinctCount = 0;
    uint32_t prefetchedHits = 0;
    std::vector<PendingRead> missReads;
    std::shared_ptr<SsdReaders::Batch> missBatch;
    std::shared_ptr<std::atomic<uint64_t>> missBytes;
    std::vector<PendingSpecCopy> specCopies;
    std::shared_ptr<SsdReaders::Batch> specBatch;
    std::vector<std::shared_ptr<SpecBuf>> specKeepAlive;
    bool active = false;
  };
  SplitInFlight split;

  mutable std::mutex statsMutex;
  ExpertStoreStats published;
  ExpertStoreStats::Use uses[2];
  struct StepTimes final {
    FineLatencyHistogram pickup, work, resume;
  };
  StepTimes stepTimes[2];
  std::atomic<uint64_t> aheadReadBytes[2]{{0}, {0}};
  std::atomic<uint64_t> totalReadBytes{0};
  uint64_t shrinks = 0;
  uint64_t regrows = 0;

  Impl(metal::MetalBackend &b, std::vector<std::vector<PlannedSource>> plannedLayers,
       std::shared_ptr<const void> owner, std::shared_ptr<SsdReaders> ssdReaders,
       std::function<void()> sourceCheck, uint32_t prefillLayerCount, uint32_t aheadMinRows,
       uint32_t aheadMinDistinct, ChunkPlan p)
      : backend(b), sourcesOwner(std::move(owner)), readers(std::move(ssdReaders)),
        checkSources(std::move(sourceCheck)), layers(std::move(plannedLayers)),
        numLayers(static_cast<uint32_t>(layers.size())), prefillLayers(prefillLayerCount),
        prefillAheadMinRows(aheadMinRows), prefillAheadMinDistinct(aheadMinDistinct), plan(std::move(p)),
        recycler(plan.floorSlots), owners(plan.floorSlots) {
    resetPredictions();
    scratchMissing.reserve(LATENT_EXPERTS);
    scratchReads.reserve(LATENT_EXPERTS);
    slotTables.reserve(numLayers);
    for (uint32_t l = 0; l < numLayers; ++l) {
      auto buf = backend.allocateBuffer(LATENT_EXPERTS * sizeof(uint32_t), metal::BufferStorage::Shared,
                                        "latent expert slots");
      std::fill_n(static_cast<uint32_t *>(buf.contents()), LATENT_EXPERTS, kInvalidSlot);
      slotTables.push_back(std::move(buf));
    }
    chunks.resize(plan.slotsPerChunk.size());
    for (uint32_t c = 0; c < plan.floorChunks; ++c) {
      chunks[c] = backend.allocateBuffer(uint64_t{plan.slotsPerChunk[c]} * LATENT_EXPERT_SLOT_STRIDE,
                                         metal::BufferStorage::Shared, "latent expert floor");
    }
    if (plan.lentSlots)
      lentBuffer = backend.allocateBuffer(uint64_t{plan.lentSlots} * LATENT_EXPERT_SLOT_STRIDE,
                                          metal::BufferStorage::Shared, "latent expert lent");
    allocatedChunkCount = liveChunkCount = plan.floorChunks;
    if (const char *keepPath = std::getenv("SPLASH_EXPERT_KEEP"); keepPath && *keepPath) {
      worth.emplace(std::filesystem::path(keepPath), numLayers, LATENT_EXPERTS, LATENT_ROUTES);
      recycler.rankBy([this](uint64_t key) {
        return worth->worth(static_cast<uint32_t>(key >> 16), static_cast<uint32_t>(key & 0xFFFFu));
      });
    }
    rebuildLiveChunksLocked();
    publishStatsLocked();
  }

  ~Impl() {
    const std::lock_guard lock(mutex);
    stopAheadLocked();
    pendingAhead = {};
  }

  bool lendingLocked() const noexcept { return lendingState.load(std::memory_order_relaxed); }

  uint32_t liveSlotsLocked() const noexcept {
    return plan.firstSlot[liveChunkCount] + (lendingLocked() ? plan.lentSlots : 0u);
  }

  // A slot's chunk, as the GPU's list of live chunks numbers it, and its place there. The lent chunk is the last.
  std::pair<uint32_t, uint32_t> locateSlotLocked(uint32_t slot) const noexcept {
    const uint32_t own = plan.firstSlot[liveChunkCount];
    if (slot >= own) return {liveChunkCount, slot - own};
    // Binary search over <= 64 chunks.
    auto it = std::upper_bound(plan.firstSlot.begin(), plan.firstSlot.begin() + liveChunkCount + 1, slot);
    const uint32_t chunk = static_cast<uint32_t>((it - plan.firstSlot.begin()) - 1);
    return {chunk, slot - plan.firstSlot[chunk]};
  }

  uint8_t *slotPointerLocked(uint32_t slot) const noexcept {
    const auto [c, local] = locateSlotLocked(slot);
    const metal::MetalBuffer &chunk = c == liveChunkCount ? lentBuffer : chunks[c];
    return static_cast<uint8_t *>(chunk.contents()) + uint64_t{local} * LATENT_EXPERT_SLOT_STRIDE;
  }

  uint32_t encodedSlotLocked(uint32_t slot) const noexcept {
    const auto [c, local] = locateSlotLocked(slot);
    return encodeSlot(c, local);
  }

  void writeSlotTableLocked(uint32_t layer, uint32_t expert, uint32_t encoded) noexcept {
    static_cast<uint32_t *>(slotTables[layer].contents())[expert] = encoded;
  }

  void rebuildLiveChunksLocked() {
    auto list = std::make_shared<std::vector<metal::MetalBuffer>>();
    list->reserve(liveChunkCount + 1u);
    for (uint32_t c = 0; c < liveChunkCount; ++c) list->push_back(chunks[c]);
    if (lendingLocked()) list->push_back(lentBuffer);
    liveChunkList = std::move(list);
  }

  void setOwnerLocked(uint32_t slot, uint32_t layer, uint32_t expert) noexcept {
    if (!owners[slot].valid()) ++residentCount;
    owners[slot] = {layer, expert};
  }

  void clearOwnerOnlyLocked(uint32_t slot) noexcept {
    if (owners[slot].valid()) {
      owners[slot] = {};
      --residentCount;
    }
  }

  void clearOwnerLocked(uint32_t slot) noexcept {
    if (owners[slot].valid()) {
      writeSlotTableLocked(owners[slot].layer, owners[slot].expert, kInvalidSlot);
      owners[slot] = {};
      --residentCount;
    }
  }

  // A fully prefetched layer may perform zero demand reads. Validate either
  // source of new slots before publishing any addresses to the GPU.
  void validateBatchLocked(const std::vector<PendingRead> &items, std::exception_ptr err = {}) {
    try {
      if (err) std::rethrow_exception(err);
      if (checkSources) checkSources();
    } catch (...) {
      for (const auto &it : items) {
        clearOwnerOnlyLocked(it.slot);
        recycler.free(it.slot);
      }
      failed = true;
      try {
        throw;
      } catch (const std::exception &ex) {
        failure = ex.what();
      } catch (...) {
        failure = "unknown SSD expert read failure";
      }
      publishStatsLocked();
      throw;
    }
  }

  void retireAheadBatchLocked(bool finishAll) {
    if (!activeAhead.batch) return;
    auto batch = std::move(activeAhead.batch);
    const auto items = std::move(activeAhead.items);
    const size_t useIdx = activeAhead.usePrefill ? 0 : 1;
    activeAhead = {};
    if (finishAll) {
      readers->finish(*batch);
      validateBatchLocked(items);
    } else {
      // Cancelled batches have no consumer. Discard even completed slots
      // so cleanup never publishes unchecked weights or calls user code.
      readers->stop(*batch);
    }
    const size_t taken = batch->taken();
    uint64_t completed = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      const PendingRead &it = items[i];
      if (finishAll && i < taken && batch->ended(i) && !batch->failed(i)) {
        writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(it.slot));
        ++completed;
      } else {
        if (owners[it.slot].layer == it.layer && owners[it.slot].expert == it.expert) clearOwnerOnlyLocked(it.slot);
        recycler.free(it.slot);
      }
    }
    const uint64_t movedAhead = aheadReadBytes[useIdx].exchange(0, std::memory_order_relaxed);
    const std::lock_guard sl(statsMutex);
    uses[useIdx].readAhead += completed;
    uses[useIdx].readBytes += movedAhead;
  }

  void recycleSpecBufLocked(std::shared_ptr<SpecBuf> buf) {
    if (!buf) return;
    buf->layer = UINT32_MAX;
    buf->expert = UINT32_MAX;
    buf->inPage = 0;
    buf->ok.store(false, std::memory_order_relaxed);
    if (specPool.size() < 16) specPool.push_back(std::move(buf));
  }

  std::shared_ptr<SpecBuf> acquireSpecBufLocked() {
    if (!specPool.empty()) {
      auto b = std::move(specPool.back());
      specPool.pop_back();
      b->ok.store(false, std::memory_order_relaxed);
      return b;
    }
    return std::make_shared<SpecBuf>();
  }

  void stopSpecAheadLocked() {
    if (activeSpec.batch) {
      readers->stop(*activeSpec.batch);
      activeSpec.batch.reset();
      for (auto &b : activeSpec.items) recycleSpecBufLocked(std::move(b));
      activeSpec.items.clear();
    }
    if (drainingSpec.batch) {
      readers->stop(*drainingSpec.batch);
      drainingSpec.batch.reset();
      for (auto &b : drainingSpec.items) recycleSpecBufLocked(std::move(b));
      drainingSpec.items.clear();
    }
    for (auto &b : pendingSpec.items) recycleSpecBufLocked(std::move(b));
    pendingSpec.items.clear();
    for (auto &b : futureReady) recycleSpecBufLocked(std::move(b));
    futureReady.clear();
  }

  void stopAheadLocked() {
    retireAheadBatchLocked(false);
    stopSpecAheadLocked();
  }

  void recordWorthLocked(uint32_t layer, uint32_t rows, bool isPrefill, const ExpertMask &needed,
                         const std::array<uint32_t, LATENT_EXPERTS> *counts = nullptr) {
    if (!worth) return;
    if (!isPrefill) {
      // A pass begins at the first target layer: the predictor's layer runs once per draft before it.
      if (layer == 0) worth->beginPass();
      for (uint32_t word = 0; word < needed.size(); ++word) {
        uint64_t bits = needed[word];
        while (bits) {
          const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
          bits &= (bits - 1);
          worth->used(layer, word * 64u + bit);
        }
      }
    } else if (counts) {
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e)
        if ((*counts)[e]) worth->prompted(layer, e, (*counts)[e], rows);
    }
  }

  void publishStatsLocked() {
    ExpertStoreStats s;
    const uint64_t tables = slotTableBytesFor(numLayers);
    const uint32_t minAlloc = plan.floorChunks;
    s.capBytes = tables + uint64_t{plan.capSlots} * LATENT_EXPERT_SLOT_STRIDE;
    s.floorBytes = tables + uint64_t{plan.firstSlot[minAlloc] + plan.lentSlots} * LATENT_EXPERT_SLOT_STRIDE;
    s.capChunks = plan.slotsPerChunk.size() + (plan.lentSlots ? 1u : 0u);
    s.experts = uint64_t{numLayers} * LATENT_EXPERTS;
    s.slotBytes = {LATENT_EXPERT_SLOT_STRIDE};
    s.shrinks = shrinks;
    s.regrows = regrows;
    s.failure = failure;
    if (!released) {
      const uint32_t liveSlots = liveSlotsLocked();
      const uint32_t allocSlots = plan.firstSlot[allocatedChunkCount] + plan.lentSlots;
      s.chunks = liveChunkCount + (lendingLocked() ? 1u : 0u);
      s.arenaBytes = uint64_t{allocSlots} * LATENT_EXPERT_SLOT_STRIDE;
      s.liveBytes = tables + s.arenaBytes;
      s.slots = liveSlots;
      s.resident = residentCount;
      if (!failed) {
        if (allocatedChunkCount > minAlloc) {
          s.releaseUnitBytes = uint64_t{plan.slotsPerChunk[allocatedChunkCount - 1]} * LATENT_EXPERT_SLOT_STRIDE;
          for (uint32_t c = allocatedChunkCount; c > minAlloc; --c)
            s.releaseUnits.push_back(uint64_t{plan.slotsPerChunk[c - 1]} * LATENT_EXPERT_SLOT_STRIDE);
        }
        if (allocatedChunkCount < plan.slotsPerChunk.size()) {
          s.growUnitBytes = uint64_t{plan.slotsPerChunk[allocatedChunkCount]} * LATENT_EXPERT_SLOT_STRIDE;
        }
      }
    }
    const std::lock_guard sl(statsMutex);
    s.uses[0] = uses[0];
    s.uses[1] = uses[1];
    published = std::move(s);
  }

  // The first layer has no read-ahead. Leave room for it and the two
  // layers in flight, then spread the other slots across the remaining layers.
  void retainScanLocked(uint32_t layer, const std::array<uint32_t, LATENT_EXPERTS> &counts) {
    constexpr uint32_t reserve = 3u * LATENT_EXPERTS;
    const uint32_t slots = liveSlotsLocked();
    if (prefillLayers <= 3 || layer >= prefillLayers || slots <= reserve) return;
    const uint32_t limit = layer == 0 ? LATENT_EXPERTS : (slots - reserve) / (prefillLayers - 3);
    std::array<uint32_t, LATENT_EXPERTS> ids;
    uint32_t n = 0;
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e)
      if (counts[e]) ids[n++] = e;
    if (n > limit)
      std::nth_element(ids.begin(), ids.begin() + limit, ids.begin() + n,
                       [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
    for (uint32_t i = 0; i < std::min(n, limit); ++i)
      if (const auto slot = recycler.find(expertKey(layer, ids[i]))) recycler.keepScan(*slot);
    scanned = true;
  }

  // Decode visits early layers first. Reorder only scan entries so late
  // layers give up their slots first, without changing decode frequency.
  void finishScanLocked() {
    for (uint32_t layer = prefillLayers; layer-- > 0;) {
      const auto &mask = previousRoutes[layer];
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        if (!(mask[e >> 6] & (uint64_t{1} << (e & 63u)))) continue;
        if (const auto slot = recycler.find(expertKey(layer, e))) recycler.keepScan(*slot);
      }
    }
    scanned = false;
  }

  // Drops item `it` of a read ahead that never ran: its slot is free again.
  void dropAheadLocked(const PendingRead &it) {
    if (owners[it.slot].layer == it.layer && owners[it.slot].expert == it.expert) clearOwnerOnlyLocked(it.slot);
    recycler.free(it.slot);
  }

  // Zero-pollution speculative read-ahead planning: picks up to SPLASH_NANO_AHEAD_MAX
  // missing experts (L+1 first, then optional L+2) into host staging buffers without
  // evicting any resident SlotRecycler entry.
  void planSpecLocked(const ops::LatentGuess &guess, uint32_t rows) {
    for (auto &b : pendingSpec.items) recycleSpecBufLocked(std::move(b));
    pendingSpec.items.clear();
    if (!guess.perRow || rows > ops::kLatentGuessRows || guess.layer >= numLayers) return;
    const uint32_t maxItems = specMaxItems();
    auto alreadyStaged = [&](uint32_t l, uint32_t e) {
      for (const auto &b : futureReady)
        if (b->layer == l && b->expert == e) return true;
      for (const auto &b : drainingSpec.items)
        if (b->layer == l && b->expert == e) return true;
      for (const auto &b : pendingSpec.items)
        if (b->layer == l && b->expert == e) return true;
      return false;
    };
    auto addFrom = [&](const metal::MetalBuffer &routesBuf, uint32_t targetLayer, uint32_t perRow) {
      if (!routesBuf || !perRow || targetLayer >= numLayers || pendingSpec.items.size() >= maxItems) return;
      const auto *ids = static_cast<const uint32_t *>(routesBuf.contents());
      const uint32_t limit = std::min<uint32_t>(perRow, LATENT_ROUTES);
      for (uint32_t rank = 0; rank < limit && pendingSpec.items.size() < maxItems; ++rank)
        for (uint32_t row = 0; row < rows && pendingSpec.items.size() < maxItems; ++row) {
          const uint32_t e = ids[row * LATENT_ROUTES + rank];
          if (e >= LATENT_EXPERTS) continue;
          if (recycler.find(expertKey(targetLayer, e))) continue;
          if (alreadyStaged(targetLayer, e)) continue;
          auto buf = acquireSpecBufLocked();
          buf->layer = targetLayer;
          buf->expert = e;
          pendingSpec.items.push_back(std::move(buf));
        }
    };
    addFrom(guess.routes, guess.layer, guess.perRow);
    if (guess.perRow2 && guess.routes2 && guess.layer2 < numLayers && guess.layer2 != guess.layer)
      addFrom(guess.routes2, guess.layer2, guess.perRow2);
  }

  // Harvest completed and in-flight speculative reads for `layer` without blocking.
  void harvestSpecLocked(uint32_t layer, const ExpertMask &needed,
                         std::vector<std::shared_ptr<SpecBuf>> &readyHits,
                         std::vector<std::pair<size_t, std::shared_ptr<SpecBuf>>> &inFlightHits,
                         std::shared_ptr<SsdReaders::Batch> &inFlightBatch,
                         std::vector<std::shared_ptr<SpecBuf>> &keepAlive) {
    // 1. Reclaim any expired futureReady entries and pull matching ones for `layer`.
    std::vector<std::shared_ptr<SpecBuf>> keptFuture;
    keptFuture.reserve(futureReady.size());
    for (auto &b : futureReady) {
      if (b->layer == layer && (needed[b->expert >> 6] >> (b->expert & 63u) & 1)) {
        readyHits.push_back(std::move(b));
      } else if (b->layer > layer) {
        keptFuture.push_back(std::move(b));
      } else {
        recycleSpecBufLocked(std::move(b));
      }
    }
    futureReady = std::move(keptFuture);

    // 2. Reap finished drainingSpec if its tasks all ended; otherwise stop before reusing slot.
    if (drainingSpec.batch) {
      readers->stop(*drainingSpec.batch);
      drainingSpec.batch.reset();
      for (auto &b : drainingSpec.items) {
        const bool ok = b->ok.load(std::memory_order_acquire);
        if (ok && b->layer == layer && (needed[b->expert >> 6] >> (b->expert & 63u) & 1)) readyHits.push_back(std::move(b));
        else if (ok && b->layer > layer) futureReady.push_back(std::move(b));
        else recycleSpecBufLocked(std::move(b));
      }
      drainingSpec.items.clear();
    }

    // 3. Halt activeSpec so demand reads get 100% of the SSD immediately.
    if (!activeSpec.batch) return;
    readers->halt(*activeSpec.batch);
    const size_t taken = activeSpec.batch->taken();
    for (size_t i = taken; i < activeSpec.items.size(); ++i) recycleSpecBufLocked(std::move(activeSpec.items[i]));
    activeSpec.items.resize(std::min(taken, activeSpec.items.size()));

    auto batch = std::move(activeSpec.batch);
    auto items = std::move(activeSpec.items);
    activeSpec = {};
    bool hasInFlight = false;
    for (size_t i = 0; i < items.size(); ++i) {
      auto &b = items[i];
      const bool wanted = b->layer == layer && (needed[b->expert >> 6] >> (b->expert & 63u) & 1);
      if (batch->ended(i)) {
        if (wanted && !batch->failed(i) && b->ok.load(std::memory_order_acquire)) {
          readyHits.push_back(std::move(b));
        } else if (b->layer > layer && !batch->failed(i) && b->ok.load(std::memory_order_acquire)) {
          futureReady.push_back(std::move(b));
        } else {
          recycleSpecBufLocked(std::move(b));
        }
      } else if (wanted) {
        inFlightHits.push_back({i, b});
        keepAlive.push_back(b);
        hasInFlight = true;
      } else {
        drainingSpec.items.push_back(std::move(b));
      }
    }
    if (hasInFlight) inFlightBatch = batch;
    if (!drainingSpec.items.empty()) drainingSpec.batch = std::move(batch);
  }
  void load(uint32_t layer, uint32_t rows, bool isPrefill, const metal::MetalBuffer &routesBuf,
            const metal::MetalBuffer &tileDescsBuf, const ops::LatentGuess &guess) {
    const std::lock_guard lock(mutex);
    if (failed) throw std::runtime_error("latent expert store failed: " + failure);
    if (released) throw std::logic_error("latent expert load while store is released");

    const size_t useIdx = isPrefill ? 0 : 1;
    // Drop any stale pending ahead that was never started.
    for (const auto &it : pendingAhead.items) dropAheadLocked(it);
    pendingAhead = {};
    for (auto &b : pendingSpec.items) recycleSpecBufLocked(std::move(b));
    pendingSpec.items.clear();

    // Finish matching prefill prefetch or cleanly stop mismatched prefetch.
    const bool atLayer = activeAhead.batch && activeAhead.layer == layer;
    const bool matchingAhead = atLayer && isPrefill && activeAhead.usePrefill;
    ExpertMask prefetchedMask{};
    if (matchingAhead)
      for (const auto &it : activeAhead.items) prefetchedMask[it.expert >> 6] |= (uint64_t{1} << (it.expert & 63u));
    retireAheadBatchLocked(matchingAhead);

    const bool large = isPrefill && rows >= prefillAheadMinRows;
    if (scanned && !large) finishScanLocked();
    const bool scan = isScan(isPrefill, rows);

    // Collect distinct routed experts for this layer.
    std::array<uint32_t, LATENT_EXPERTS> counts;
    const bool wantCounts = large || (isPrefill && worth.has_value());
    if (wantCounts) counts.fill(0);
    ExpertMask needed{};
    if (rows == 1) {
      const auto *r = static_cast<const uint32_t *>(routesBuf.contents());
      for (uint32_t i = 0; i < LATENT_ROUTES; ++i) {
        const uint32_t e = r[i];
        if (e < LATENT_EXPERTS) {
          needed[e >> 6] |= (uint64_t{1} << (e & 63u));
          if (wantCounts) ++counts[e];
        }
      }
    } else {
      const auto *descs = static_cast<const uint32_t *>(tileDescsBuf.contents());
      const uint32_t totalTiles = descs[1]; // tile_descs[0].y
      const uint32_t maxTiles = static_cast<uint32_t>(tileDescsBuf.sizeBytes() / 16u);
      const uint32_t capped = std::min(totalTiles, maxTiles > 2u ? maxTiles - 2u : 0u);
      for (uint32_t t = 0; t < capped; ++t) {
        const uint32_t *tile = descs + (2u + t) * 4u;
        const uint32_t e = tile[0];
        if (e >= LATENT_EXPERTS) continue;
        needed[e >> 6] |= (uint64_t{1} << (e & 63u));
        if (wantCounts) counts[e] += tile[2];
      }
    }
    recordWorthLocked(layer, rows, isPrefill, needed, wantCounts ? &counts : nullptr);

    std::vector<std::shared_ptr<SpecBuf>> specReady;
    std::vector<std::pair<size_t, std::shared_ptr<SpecBuf>>> specInFlight;
    std::shared_ptr<SsdReaders::Batch> specInFlightBatch;
    std::vector<std::shared_ptr<SpecBuf>> specKeep;
    if (!isPrefill)
      harvestSpecLocked(layer, needed, specReady, specInFlight, specInFlightBatch, specKeep);
    else
      stopSpecAheadLocked();
    // (distinct experts already collected above)
    ++loadSeq;
    const uint64_t thisLoad = loadSeq;
    uint32_t distinctCount = 0;
    uint32_t prefetchedHits = 0;
    auto &missingExperts = scratchMissing;
    missingExperts.clear();
    ExpertMask specReadyMask{};
    for (const auto &b : specReady) specReadyMask[b->expert >> 6] |= (uint64_t{1} << (b->expert & 63u));
    ExpertMask specFlightMask{};
    for (const auto &[_, b] : specInFlight) specFlightMask[b->expert >> 6] |= (uint64_t{1} << (b->expert & 63u));
    // Pass 1: pin all currently resident hits so evictions in Pass 2 never touch them.
    for (uint32_t word = 0; word < needed.size(); ++word) {
      uint64_t bits = needed[word];
      while (bits) {
        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
        bits &= (bits - 1);
        const uint32_t e = word * 64u + bit;
        ++distinctCount;
        const uint64_t key = expertKey(layer, e);
        if (const auto slot = recycler.find(key)) {
          recycler.touch(*slot, thisLoad, scan);
          writeSlotTableLocked(layer, e, encodedSlotLocked(*slot));
          if (prefetchedMask[word] & (uint64_t{1} << bit)) ++prefetchedHits;
        } else {
          if (!(specReadyMask[word] & (uint64_t{1} << bit)) && !(specFlightMask[word] & (uint64_t{1} << bit)))
            missingExperts.push_back(e);
        }
      }
    }
    // Claim slots for the speculative hits that ended. Their copies wait until this layer's own reads have started.
    std::vector<PendingRead> specPromoted;
    std::vector<std::pair<uint32_t, std::shared_ptr<SpecBuf>>> specCopies;
    for (auto &b : specReady) {
      const uint64_t key = expertKey(layer, b->expert);
      if (recycler.find(key)) { recycleSpecBufLocked(std::move(b)); continue; }
      const uint32_t slot = recycler.claim(key, thisLoad, scan);
      clearOwnerLocked(slot);
      setOwnerLocked(slot, layer, b->expert);
      specPromoted.push_back({layer, b->expert, slot});
      specCopies.emplace_back(slot, std::move(b));
      ++prefetchedHits;
    }
    const auto copySpec = [&] {
      for (auto &[slot, b] : specCopies) {
        std::memcpy(slotPointerLocked(slot), b->data.data() + b->inPage, LATENT_EXPERT_SLOT_BYTES);
        recycleSpecBufLocked(std::move(b));
      }
      specCopies.clear();
    };

    // Pass 2: claim slots for missing experts and read in parallel on SsdReaders.
    auto &reads = scratchReads;
    reads.clear();
    for (uint32_t e : missingExperts) {
      const uint64_t key = expertKey(layer, e);
      const uint32_t slot = recycler.claim(key, thisLoad, scan);
      clearOwnerLocked(slot);
      setOwnerLocked(slot, layer, e);
      reads.push_back({layer, e, slot});
    }

    std::shared_ptr<SsdReaders::Batch> batch;
    if (!reads.empty()) {
      uint64_t moved = 0;
      if (specCopies.empty()) {
        std::atomic<uint64_t> batchBytes{0};
        batch = readers->runBatch(reads.size(), [this, &reads, &batchBytes](size_t idx) {
          const PendingRead &req = reads[idx];
          uint8_t *dst = slotPointerLocked(req.slot);
          batchBytes.fetch_add(readExpertIntoSlot(layers[req.layer][req.expert], dst), std::memory_order_relaxed);
        });
        moved = batchBytes.load(std::memory_order_relaxed);
      } else {
        // The drive reads while the hits are copied.
        auto bytes = std::make_shared<std::atomic<uint64_t>>(0);
        std::vector<std::pair<const PlannedSource *, uint8_t *>> targets;
        targets.reserve(reads.size());
        for (const PendingRead &req : reads) targets.emplace_back(&layers[req.layer][req.expert], slotPointerLocked(req.slot));
        batch = readers->start(
            targets.size(),
            [targets = std::move(targets), bytes](size_t idx) {
              bytes->fetch_add(readExpertIntoSlot(*targets[idx].first, targets[idx].second), std::memory_order_relaxed);
            },
            readers->readers());
        copySpec();
        readers->finish(*batch);
        moved = bytes->load(std::memory_order_relaxed);
      }
      {
        const std::lock_guard sl(statsMutex);
        uses[useIdx].readBytes += moved;
      }
      totalReadBytes.fetch_add(moved, std::memory_order_relaxed);
    }
    copySpec();
    if (!specPromoted.empty()) {
      validateBatchLocked(specPromoted);
      for (const PendingRead &it : specPromoted) writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(it.slot));
    }
    if (batch) {
      validateBatchLocked(reads, batch->failure());
      for (const PendingRead &req : reads) {
        writeSlotTableLocked(req.layer, req.expert, encodedSlotLocked(req.slot));
      }
    }
    // Wait only for needed in-flight speculative reads, then promote (or retry on failure).
    if (!specInFlight.empty()) {
      std::vector<PendingRead> specDone, specRetry;
      for (auto &[idx, b] : specInFlight) {
        while (!specInFlightBatch->ended(idx)) std::this_thread::yield();
        const uint64_t key = expertKey(layer, b->expert);
        if (recycler.find(key)) continue;
        const uint32_t slot = recycler.claim(key, thisLoad, scan);
        clearOwnerLocked(slot);
        setOwnerLocked(slot, layer, b->expert);
        if (!specInFlightBatch->failed(idx) && b->ok.load(std::memory_order_acquire)) {
          std::memcpy(slotPointerLocked(slot), b->data.data() + b->inPage, LATENT_EXPERT_SLOT_BYTES);
          specDone.push_back({layer, b->expert, slot});
          ++prefetchedHits;
        } else {
          specRetry.push_back({layer, b->expert, slot});
        }
      }
      for (auto &b : specKeep) recycleSpecBufLocked(std::move(b));
      if (!specDone.empty()) {
        validateBatchLocked(specDone);
        for (const PendingRead &it : specDone) writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(it.slot));
      }
      if (!specRetry.empty()) {
        std::atomic<uint64_t> bytes{0};
        const auto retry = readers->runBatch(specRetry.size(), [&](size_t i) {
          bytes.fetch_add(readExpertIntoSlot(layers[specRetry[i].layer][specRetry[i].expert],
                                             slotPointerLocked(specRetry[i].slot)),
                          std::memory_order_relaxed);
        });
        totalReadBytes.fetch_add(bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
        {
          const std::lock_guard sl(statsMutex);
          uses[useIdx].readBytes += bytes.load(std::memory_order_relaxed);
        }
        validateBatchLocked(specRetry, retry->failure());
        for (const PendingRead &it : specRetry) writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(it.slot));
      }
    }
    {
      const uint64_t specMoved = aheadReadBytes[1].exchange(0, std::memory_order_relaxed);
      if (specMoved) {
        const std::lock_guard sl(statsMutex);
        uses[1].readBytes += specMoved;
      }
    }
    {
      const std::lock_guard sl(statsMutex);
      uses[useIdx].loads += 1;
      uses[useIdx].routed += distinctCount;
      uses[useIdx].read += reads.size() + prefetchedHits;
      uses[useIdx].prefetched += prefetchedHits;
      if (!isPrefill) uses[1].readAhead += prefetchedHits;
    }

    if (large) {
      previousRoutes[layer] = needed;
      if (rows > 1) retainScanLocked(layer, counts);
    }

    // Plan next-layer background prefetch during long diverse prefill chunks when enough unpinned slots exist.
    const uint32_t liveSlots = liveSlotsLocked();
    if (large && distinctCount >= prefillAheadMinDistinct &&
        layer + 1u < prefillLayers && liveSlots >= distinctCount + LATENT_EXPERTS) {
      const uint32_t nextLayer = layer + 1u;
      std::vector<uint32_t> nextMissing;
      nextMissing.reserve(LATENT_EXPERTS);
      uint32_t nextResident = 0;
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        if (!(previousRoutes[nextLayer][e >> 6] & (uint64_t{1} << (e & 63u)))) continue;
        if (const auto slot = recycler.find(expertKey(nextLayer, e))) {
          recycler.touch(*slot, thisLoad, true);
          ++nextResident;
        } else {
          nextMissing.push_back(e);
        }
      }
      const uint32_t room = liveSlots > distinctCount + nextResident ? liveSlots - distinctCount - nextResident : 0u;
      const size_t planCount = std::min<size_t>(nextMissing.size(), room);
      std::vector<PendingRead> nextReads;
      nextReads.reserve(planCount);
      for (size_t i = 0; i < planCount; ++i) {
        const uint32_t e = nextMissing[i];
        const uint32_t slot = recycler.claim(expertKey(nextLayer, e), thisLoad, true);
        clearOwnerLocked(slot);
        setOwnerLocked(slot, nextLayer, e);
        nextReads.push_back({nextLayer, e, slot});
      }
      if (!nextReads.empty()) {
        pendingAhead.layer = nextLayer;
        pendingAhead.items = std::move(nextReads);
        pendingAhead.usePrefill = isPrefill;
      }
    }
    if (!isPrefill && guess.perRow && rows <= ops::kLatentGuessRows && guess.layer < numLayers && guess.layer != layer)
      planSpecLocked(guess, rows);
    publishStatsLocked();
  }

  // Bit-exact Split Load Phase 1 (runs in ~30 us during mixer + shared_ffn):
  // partitions tileDescs into hitTileDescs (resident + finished spec hits) and
  // missTileDescs, writes ALL slotTable entries now, and starts NVMe miss reads async.
  void planSplitLoad(uint32_t layer, uint32_t rows, const metal::MetalBuffer &tileDescsBuf,
                     const metal::MetalBuffer &hitTileDescsBuf, const metal::MetalBuffer &missTileDescsBuf) {
    const std::lock_guard lock(mutex);
    if (failed) throw std::runtime_error("latent expert store failed: " + failure);
    if (released) throw std::logic_error("latent expert load while store is released");
    for (const auto &it : pendingAhead.items) dropAheadLocked(it);
    pendingAhead = {};
    for (auto &b : pendingSpec.items) recycleSpecBufLocked(std::move(b));
    pendingSpec.items.clear();
    retireAheadBatchLocked(false);
    if (scanned) finishScanLocked();

    const auto *descs = static_cast<const uint32_t *>(tileDescsBuf.contents());
    const uint32_t totalTiles = descs[1];
    const uint32_t maxTiles = static_cast<uint32_t>(tileDescsBuf.sizeBytes() / 16u);
    const uint32_t capped = std::min(totalTiles, maxTiles > 2u ? maxTiles - 2u : 0u);
    ExpertMask needed{};
    for (uint32_t t = 0; t < capped; ++t) {
      const uint32_t e = descs[(2u + t) * 4u];
      if (e < LATENT_EXPERTS) needed[e >> 6] |= (uint64_t{1} << (e & 63u));
    }
    recordWorthLocked(layer, rows, false, needed);

    std::vector<std::shared_ptr<SpecBuf>> specReady;
    std::vector<std::pair<size_t, std::shared_ptr<SpecBuf>>> specInFlight;
    std::shared_ptr<SsdReaders::Batch> specInFlightBatch;
    std::vector<std::shared_ptr<SpecBuf>> specKeep;
    harvestSpecLocked(layer, needed, specReady, specInFlight, specInFlightBatch, specKeep);

    ++loadSeq;
    const uint64_t thisLoad = loadSeq;
    uint32_t distinctCount = 0, prefetchedHits = 0;
    ExpertMask isHit{};
    ExpertMask specReadyMask{}, specFlightMask{};
    for (const auto &b : specReady) specReadyMask[b->expert >> 6] |= (uint64_t{1} << (b->expert & 63u));
    for (const auto &[_, b] : specInFlight) specFlightMask[b->expert >> 6] |= (uint64_t{1} << (b->expert & 63u));

    auto &missingExperts = scratchMissing;
    missingExperts.clear();
    for (uint32_t word = 0; word < needed.size(); ++word) {
      uint64_t bits = needed[word];
      while (bits) {
        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
        bits &= (bits - 1);
        const uint32_t e = word * 64u + bit;
        ++distinctCount;
        if (const auto slot = recycler.find(expertKey(layer, e))) {
          recycler.touch(*slot, thisLoad, false);
          writeSlotTableLocked(layer, e, encodedSlotLocked(*slot));
          isHit[word] |= (uint64_t{1} << bit);
        } else if (!(specReadyMask[word] & (uint64_t{1} << bit)) && !(specFlightMask[word] & (uint64_t{1} << bit))) {
          missingExperts.push_back(e);
        }
      }
    }
    // Speculative hits that ended run with the resident ones. Their copies wait until the misses' reads have started.
    std::vector<PendingRead> specPromoted;
    std::vector<std::pair<uint32_t, std::shared_ptr<SpecBuf>>> specCopies;
    for (auto &b : specReady) {
      const uint64_t key = expertKey(layer, b->expert);
      if (recycler.find(key)) { recycleSpecBufLocked(std::move(b)); continue; }
      const uint32_t slot = recycler.claim(key, thisLoad, false);
      clearOwnerLocked(slot);
      setOwnerLocked(slot, layer, b->expert);
      specPromoted.push_back({layer, b->expert, slot});
      isHit[b->expert >> 6] |= (uint64_t{1} << (b->expert & 63u));
      specCopies.emplace_back(slot, std::move(b));
      ++prefetchedHits;
    }

    // Partition tileDescs into hitTileDescs and missTileDescs (indirect headers at [0], [1]).
    auto *hitOut = static_cast<uint32_t *>(hitTileDescsBuf.contents());
    auto *missOut = static_cast<uint32_t *>(missTileDescsBuf.contents());
    uint32_t hitCount = 0, missCount = 0;
    for (uint32_t t = 0; t < capped; ++t) {
      const uint32_t *src = descs + (2u + t) * 4u;
      const uint32_t e = src[0];
      if (e < LATENT_EXPERTS && (isHit[e >> 6] >> (e & 63u) & 1)) {
        std::memcpy(hitOut + (2u + hitCount) * 4u, src, 16);
        ++hitCount;
      } else {
        std::memcpy(missOut + (2u + missCount) * 4u, src, 16);
        ++missCount;
      }
    }
    const uint32_t expX = descs[0], conX = descs[4];
    hitOut[0] = expX; hitOut[1] = hitCount; hitOut[2] = 1; hitOut[3] = 0;
    hitOut[4] = conX; hitOut[5] = hitCount; hitOut[6] = 1; hitOut[7] = 0;
    missOut[0] = expX; missOut[1] = missCount; missOut[2] = 1; missOut[3] = 0;
    missOut[4] = conX; missOut[5] = missCount; missOut[6] = 1; missOut[7] = 0;

    // Claim slots for ALL misses AND in-flight spec reads NOW and write slotTable NOW
    // so finishSplitLoad never touches slotTable while hitTileDescs executes on GPU!
    split = {};
    split.active = true;
    split.layer = layer;
    split.rows = rows;
    split.thisLoad = thisLoad;
    split.distinctCount = distinctCount;
    split.prefetchedHits = prefetchedHits;
    split.specBatch = std::move(specInFlightBatch);
    split.specKeepAlive = std::move(specKeep);

    for (auto &[idx, b] : specInFlight) {
      const uint64_t key = expertKey(layer, b->expert);
      if (recycler.find(key)) continue;
      const uint32_t slot = recycler.claim(key, thisLoad, false);
      clearOwnerLocked(slot);
      setOwnerLocked(slot, layer, b->expert);
      writeSlotTableLocked(layer, b->expert, encodedSlotLocked(slot));
      split.specCopies.push_back({idx, b, slot, layer, b->expert});
    }

    split.missReads.reserve(missingExperts.size());
    std::vector<std::pair<const PlannedSource *, uint8_t *>> targets;
    targets.reserve(missingExperts.size());
    for (uint32_t e : missingExperts) {
      const uint64_t key = expertKey(layer, e);
      const uint32_t slot = recycler.claim(key, thisLoad, false);
      clearOwnerLocked(slot);
      setOwnerLocked(slot, layer, e);
      writeSlotTableLocked(layer, e, encodedSlotLocked(slot));
      split.missReads.push_back({layer, e, slot});
      targets.emplace_back(&layers[layer][e], slotPointerLocked(slot));
    }
    if (!targets.empty()) {
      split.missBytes = std::make_shared<std::atomic<uint64_t>>(0);
      auto bytes = split.missBytes;
      split.missBatch = readers->start(
          targets.size(),
          [targets = std::move(targets), bytes = std::move(bytes)](size_t idx) {
            bytes->fetch_add(readExpertIntoSlot(*targets[idx].first, targets[idx].second), std::memory_order_relaxed);
          },
          readers->readers());
    }
    for (auto &[slot, b] : specCopies) {
      std::memcpy(slotPointerLocked(slot), b->data.data() + b->inPage, LATENT_EXPERT_SLOT_BYTES);
      recycleSpecBufLocked(std::move(b));
    }
    if (!specPromoted.empty()) {
      try {
        validateBatchLocked(specPromoted);
      } catch (...) {
        if (split.missBatch) readers->stop(*split.missBatch);
        split = {};
        throw;
      }
      for (const PendingRead &it : specPromoted) writeSlotTableLocked(it.layer, it.expert, encodedSlotLocked(it.slot));
    }
  }

  // Bit-exact Split Load Phase 2 (runs concurrently with resident hitTileDescs on GPU):
  // finishes async NVMe reads + any in-flight spec copies, validates, and plans next guesses.
  void finishSplitLoad(uint32_t layer, uint32_t rows, const ops::LatentGuess &guess) {
    const std::lock_guard lock(mutex);
    if (!split.active || split.layer != layer) throw std::logic_error("finishSplitLoad without matching planSplitLoad");
    auto st = std::move(split);
    split = {};
    uint64_t moved = 0;
    if (st.missBatch) {
      readers->finish(*st.missBatch);
      moved = st.missBytes ? st.missBytes->load(std::memory_order_relaxed) : 0;
      totalReadBytes.fetch_add(moved, std::memory_order_relaxed);
      validateBatchLocked(st.missReads, st.missBatch->failure());
    }
    if (!st.specCopies.empty()) {
      std::vector<PendingRead> specDone, specRetry;
      for (auto &sc : st.specCopies) {
        while (!st.specBatch->ended(sc.batchIdx)) std::this_thread::yield();
        if (!st.specBatch->failed(sc.batchIdx) && sc.buf->ok.load(std::memory_order_acquire)) {
          std::memcpy(slotPointerLocked(sc.slot), sc.buf->data.data() + sc.buf->inPage, LATENT_EXPERT_SLOT_BYTES);
          specDone.push_back({sc.layer, sc.expert, sc.slot});
          ++st.prefetchedHits;
        } else {
          specRetry.push_back({sc.layer, sc.expert, sc.slot});
        }
      }
      for (auto &b : st.specKeepAlive) recycleSpecBufLocked(std::move(b));
      if (!specDone.empty()) validateBatchLocked(specDone);
      if (!specRetry.empty()) {
        std::atomic<uint64_t> rbytes{0};
        const auto retry = readers->runBatch(specRetry.size(), [&](size_t i) {
          rbytes.fetch_add(readExpertIntoSlot(layers[specRetry[i].layer][specRetry[i].expert],
                                              slotPointerLocked(specRetry[i].slot)),
                           std::memory_order_relaxed);
        });
        const uint64_t rb = rbytes.load(std::memory_order_relaxed);
        totalReadBytes.fetch_add(rb, std::memory_order_relaxed);
        moved += rb;
        validateBatchLocked(specRetry, retry->failure());
      }
    }
    const uint64_t specMoved = aheadReadBytes[1].exchange(0, std::memory_order_relaxed);
    {
      const std::lock_guard sl(statsMutex);
      uses[1].loads += 1;
      uses[1].routed += st.distinctCount;
      uses[1].read += st.missReads.size() + st.prefetchedHits;
      uses[1].prefetched += st.prefetchedHits;
      uses[1].readAhead += st.prefetchedHits;
      uses[1].readBytes += moved + specMoved;
    }
    if (guess.perRow && rows <= ops::kLatentGuessRows && guess.layer < numLayers && guess.layer != layer)
      planSpecLocked(guess, rows);
    publishStatsLocked();
  }

  void startAhead() {
    const std::lock_guard lock(mutex);
    if (failed || released) return;
    if (!pendingAhead.items.empty()) {
      if (activeAhead.batch) retireAheadBatchLocked(false);
      activeAhead.layer = pendingAhead.layer;
      activeAhead.items = std::move(pendingAhead.items);
      activeAhead.usePrefill = pendingAhead.usePrefill;
      pendingAhead = {};
      const size_t count = activeAhead.items.size();
      const size_t useIdx = activeAhead.usePrefill ? 0 : 1;
      std::vector<std::pair<const PlannedSource *, uint8_t *>> targets;
      targets.reserve(count);
      for (const PendingRead &req : activeAhead.items)
        targets.emplace_back(&layers[req.layer][req.expert], slotPointerLocked(req.slot));
      activeAhead.batch = readers->start(
          count,
          [this, targets = std::move(targets), useIdx](size_t idx) {
            const uint64_t bytes = readExpertIntoSlot(*targets[idx].first, targets[idx].second);
            totalReadBytes.fetch_add(bytes, std::memory_order_relaxed);
            aheadReadBytes[useIdx].fetch_add(bytes, std::memory_order_relaxed);
          },
          readers->readers());
      return;
    }
    if (!pendingSpec.items.empty()) {
      if (activeSpec.batch) {
        readers->stop(*activeSpec.batch);
        activeSpec.batch.reset();
        for (auto &b : activeSpec.items) recycleSpecBufLocked(std::move(b));
        activeSpec.items.clear();
      }
      activeSpec.items = std::move(pendingSpec.items);
      pendingSpec.items.clear();
      const size_t count = activeSpec.items.size();
      std::vector<std::pair<const PlannedSource *, std::shared_ptr<SpecBuf>>> targets;
      targets.reserve(count);
      for (const auto &b : activeSpec.items) targets.emplace_back(&layers[b->layer][b->expert], b);
      activeSpec.batch = readers->start(
          count,
          [this, targets = std::move(targets)](size_t idx) {
            const PlannedSource &src = *targets[idx].first;
            SpecBuf &dst = *targets[idx].second;
            uint64_t bytes = 0;
            if (src.contiguous && !src.mixed && !src.isGguf) {
              src.raw.w1Codes->file->readFile(src.alignedStart, {dst.data.data(), src.readLen});
              dst.inPage = src.inPage;
              bytes = src.readLen;
            } else {
              bytes = readExpertIntoSlot(src, dst.data.data());
              dst.inPage = 0;
            }
            dst.ok.store(true, std::memory_order_release);
            totalReadBytes.fetch_add(bytes, std::memory_order_relaxed);
            aheadReadBytes[1].fetch_add(bytes, std::memory_order_relaxed);
          },
          std::min(readers->readers(), guessReaders()));
    }
  }

  metal::MetalBuffer borrowLocked(uint64_t bytes) {
    if (!plan.lentSlots || released) return {};
    const uint64_t aligned = (borrowedBytes + kHostPageBytes - 1u) & ~(kHostPageBytes - 1u);
    const uint64_t total = lentBuffer.sizeBytes();
    if (aligned > total || bytes > total - aligned) return {};
    borrowedBytes = aligned + bytes;
    return backend.view(lentBuffer, aligned, bytes);
  }

  void lendLocked(bool toExperts) {
    if (!plan.lentSlots || released || failed || backend.commandInFlight()) return;
    if (lendingLocked() == toExperts) return;
    stopAheadLocked();
    if (toExperts) {
      lendingState.store(true, std::memory_order_release);
      const uint32_t newSlots = liveSlotsLocked();
      recycler.resize(newSlots);
      owners.resize(newSlots);
    } else {
      const uint32_t ownSlots = plan.firstSlot[liveChunkCount];
      recycler.compact(
          ownSlots,
          [this](uint32_t slot) { clearOwnerLocked(slot); },
          [this](uint32_t from, uint32_t to) {
            std::memcpy(slotPointerLocked(to), slotPointerLocked(from), LATENT_EXPERT_SLOT_BYTES);
            const SlotOwner o = owners[from];
            owners[from] = {};
            owners[to] = o;
            if (o.valid()) writeSlotTableLocked(o.layer, o.expert, encodedSlotLocked(to));
          });
      owners.resize(ownSlots);
      lendingState.store(false, std::memory_order_release);
    }
    rebuildLiveChunksLocked();
    publishStatsLocked();
  }

  uint64_t shrinkToLocked(uint32_t targetChunks) {
    if (backend.commandInFlight()) return 0;
    stopAheadLocked();
    // The lent slots follow the chunks that go: they come back first, and the next writing step lends them again.
    lendLocked(false);
    if (lendingLocked()) return 0;
    const uint32_t minAlloc = plan.floorChunks;
    const uint32_t clamped = std::max(targetChunks, minAlloc);
    if (released || failed || clamped >= allocatedChunkCount) return 0;
    const uint32_t newAllocSlots = plan.firstSlot[clamped];
    const uint32_t oldAllocSlots = plan.firstSlot[allocatedChunkCount];
    if (liveChunkCount > clamped) {
      recycler.compact(
          newAllocSlots,
          [this](uint32_t slot) { clearOwnerLocked(slot); },
          [this](uint32_t from, uint32_t to) {
            std::memcpy(slotPointerLocked(to), slotPointerLocked(from), LATENT_EXPERT_SLOT_BYTES);
            const SlotOwner o = owners[from];
            owners[from] = {};
            owners[to] = o;
            if (o.valid()) writeSlotTableLocked(o.layer, o.expert, encodedSlotLocked(to));
          });
      owners.resize(newAllocSlots);
      liveChunkCount = clamped;
    }
    for (uint32_t c = clamped; c < allocatedChunkCount; ++c) chunks[c] = {};
    const uint32_t dropped = allocatedChunkCount - clamped;
    allocatedChunkCount = clamped;
    shrinks += dropped;
    rebuildLiveChunksLocked();
    publishStatsLocked();
    return uint64_t{oldAllocSlots - newAllocSlots} * LATENT_EXPERT_SLOT_STRIDE;
  }

  metal::AllocationResult growOneLocked(const metal::AllocationAdmission &admit) {
    if (backend.commandInFlight()) return {};
    stopAheadLocked();
    if (released || failed || allocatedChunkCount >= plan.slotsPerChunk.size()) return {};
    // The lent slots follow the chunk that comes: they come back first, and the next writing step lends them again.
    lendLocked(false);
    if (lendingLocked()) return {};
    const uint32_t nextChunk = allocatedChunkCount;
    const uint64_t chunkBytes = uint64_t{plan.slotsPerChunk[nextChunk]} * LATENT_EXPERT_SLOT_STRIDE;
    metal::MetalBuffer buf;
    const auto res = admit(chunkBytes, [&] {
      buf = backend.allocateBuffer(chunkBytes, metal::BufferStorage::Shared, "latent expert elastic");
    });
    if (!res) return res;
    chunks[nextChunk] = std::move(buf);
    allocatedChunkCount = liveChunkCount = nextChunk + 1;
    const uint32_t newSlots = liveSlotsLocked();
    recycler.resize(newSlots);
    owners.resize(newSlots);
    ++regrows;
    rebuildLiveChunksLocked();
    publishStatsLocked();
    return res;
  }
};

void unpackGgmlMxfp4Matrix(const uint8_t *src, uint8_t *dstCodes, uint8_t *dstScales, uint64_t blockCount) noexcept {
  for (uint64_t b = 0; b < blockCount; ++b) {
    const uint8_t *blk = src + b * kGgufMxfp4BlockBytes;
    dstScales[b] = blk[0];
    const uint8_t *qs = blk + 1;
    uint8_t *out = dstCodes + b * 16u;
    for (uint32_t k = 0; k < 8u; ++k) {
      const uint8_t a = qs[2u * k];
      const uint8_t c = qs[2u * k + 1u];
      out[k] = static_cast<uint8_t>((a & 0x0Fu) | ((c & 0x0Fu) << 4));
      out[8u + k] = static_cast<uint8_t>((a >> 4) | (c & 0xF0u));
    }
  }
}

uint64_t LatentExpertStore::minimumBytes(uint32_t numLayers) noexcept {
  return slotTableBytesFor(numLayers) + uint64_t{LATENT_EXPERTS} * LATENT_EXPERT_SLOT_STRIDE;
}

uint64_t LatentExpertStore::totalBytes(uint32_t numLayers) noexcept {
  return slotTableBytesFor(numLayers) + uint64_t{numLayers} * LATENT_EXPERTS * LATENT_EXPERT_SLOT_STRIDE;
}

LatentExpertStore::LatentExpertStore(metal::MetalBackend &backend,
                                     std::vector<std::vector<LatentExpertSource>> layers,
                                     std::shared_ptr<const void> sourcesOwner, LatentExpertStoreOptions options) {
  if (layers.empty()) throw std::invalid_argument("latent expert store requires at least one layer");
  std::vector<std::vector<PlannedSource>> planned;
  planned.reserve(layers.size());
  for (const auto &layer : layers) {
    if (layer.size() != LATENT_EXPERTS)
      throw std::invalid_argument("each latent expert layer must have LATENT_EXPERTS experts");
    std::vector<PlannedSource> row;
    row.reserve(LATENT_EXPERTS);
    for (const auto &src : layer) row.push_back(planSource(src));
    planned.push_back(std::move(row));
  }
  if (const char *path = std::getenv("SPLASH_NANO_MIX")) {
    // Only the 28 ordinary routed layers are eligible. The last layer is
    // the MTP predictor and always reads the original checkpoint.
    constexpr uint32_t eligible = 28 * LATENT_EXPERTS, headerBytes = 65536;
    auto file = std::make_shared<WeightSource>(path);
    std::array<uint32_t, headerBytes / 4> header;
    file->readFile(0, {reinterpret_cast<uint8_t *>(header.data()), headerBytes});
    const uint32_t count = header[1];
    if (header[0] != 0x314d434e || planned.size() != 29 || !count || count > eligible ||
        headerBytes + uint64_t{count} * nano::expertBytes != file->bytes())
      throw std::invalid_argument("invalid Nano mixed sidecar");
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t key = header[2 + i];
      if (key >= eligible || (i && key <= header[i + 1]))
        throw std::invalid_argument("invalid Nano expert ordering");
      auto &src = planned[key / LATENT_EXPERTS][key % LATENT_EXPERTS];
      if (!src.contiguous) throw std::invalid_argument("mixed Nano requires native expert weights");
      src.mixed = file.get();
      src.mixedOffset = headerBytes + uint64_t{i} * nano::expertBytes;
    }
    options.checkSources = [original = std::move(options.checkSources), file] {
      if (original) original();
      file->checkUnchanged();
    };
  }
  auto readers = options.readers ? std::move(options.readers) : std::make_shared<SsdReaders>(kSsdReaders);
  const uint32_t prefillLayers = options.prefillLayers ? std::min<uint32_t>(options.prefillLayers, planned.size())
                                                       : static_cast<uint32_t>(planned.size());
  // SPLASH_NANO_PREFILL_AHEAD_ROWS=<n>: the shortest prompt chunk whose next layer is read ahead (1024 without it). A
  // chunk of 128 rows already routes to some 470 of a layer's 512 experts.
  uint32_t aheadMinRows = options.prefillAheadMinRows ? options.prefillAheadMinRows : 1024u;
  uint32_t aheadMinDistinct = options.prefillAheadMinDistinct ? options.prefillAheadMinDistinct : 416u;
  if (const char *text = std::getenv("SPLASH_NANO_PREFILL_AHEAD_ROWS"); text && *text) {
    if (const long value = std::strtol(text, nullptr, 10); value > 0) {
      aheadMinRows = static_cast<uint32_t>(std::clamp<long>(value, 32, 8192));
      if (aheadMinRows < 1024u) aheadMinDistinct = std::min(aheadMinDistinct, 256u);
    }
  }
  ChunkPlan plan =
      buildChunkPlan(static_cast<uint32_t>(planned.size()), options, backend.capabilities().maxBufferLengthBytes);
  impl_ = std::make_shared<Impl>(backend, std::move(planned), std::move(sourcesOwner), std::move(readers),
                                 std::move(options.checkSources), prefillLayers, aheadMinRows, aheadMinDistinct,
                                 std::move(plan));
}

LatentExpertStore::~LatentExpertStore() = default;

void LatentExpertStore::addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
                                const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                                const std::function<void()> &beside, const ops::LatentGuess &guess) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  if (guess.perRow && !isPrefill && rows <= ops::kLatentGuessRows &&
      guess.routes.sizeBytes() < uint64_t{rows} * LATENT_ROUTES * 4)
    throw std::invalid_argument("a route guess holds fewer rows than its step");
  const size_t useIdx = isPrefill ? 0 : 1;
  const metal::HostStepGpu gpu = isScan(isPrefill, rows) ? metal::HostStepGpu::Idle : metal::HostStepGpu::Awake;
  auto timed = [impl = impl_, useIdx](const metal::HostStepTiming &t) {
    const auto ns = [](double s) { return uint64_t(s * 1e9); };
    const std::lock_guard sl(impl->statsMutex);
    impl->stepTimes[useIdx].pickup.add(ns(t.pickupSeconds));
    impl->stepTimes[useIdx].work.add(ns(t.workSeconds));
    impl->stepTimes[useIdx].resume.add(ns(t.resumeSeconds));
  };
  auto then = [impl = impl_] { impl->startAhead(); };
  std::vector<metal::MetalBuffer> writes;
  {
    const std::lock_guard lock(impl_->mutex);
    writes.reserve(1 + impl_->liveChunkList->size());
    writes.push_back(impl_->slotTables[layer]);
    for (const auto &chunk : *impl_->liveChunkList) writes.push_back(chunk);
  }
  graph.host(
      [impl = impl_, layer, rows, isPrefill, routes, tileDescs, guess] {
        impl->load(layer, rows, isPrefill, routes, tileDescs, guess);
      },
      std::move(timed), gpu, std::move(then), beside, std::move(writes));
}

void LatentExpertStore::addSplitLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows,
                                     const metal::MetalBuffer &tileDescs, const metal::MetalBuffer &hitTileDescs,
                                     const metal::MetalBuffer &missTileDescs, const std::function<void()> &besidePlan,
                                     const std::function<void()> &besideFinish, const ops::LatentGuess &guess) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  // The two steps are timed as the one load they are: picked up after routing, at work until the misses are read
  // (the mixer and shared FFN run beside it, as beside an unsplit load), and resumed by the GPU after that.
  auto span = std::make_shared<metal::HostStepTiming>();
  auto timedPlan = [span](const metal::HostStepTiming &t) { *span = t; };
  auto timedFinish = [impl = impl_, span](const metal::HostStepTiming &t) {
    const auto ns = [](double s) { return uint64_t(std::max(0.0, s) * 1e9); };
    const double work = span->workSeconds + span->resumeSeconds + t.pickupSeconds + t.workSeconds;
    const std::lock_guard sl(impl->statsMutex);
    impl->stepTimes[1].pickup.add(ns(span->pickupSeconds));
    impl->stepTimes[1].work.add(ns(work));
    impl->stepTimes[1].resume.add(ns(t.resumeSeconds));
  };
  std::vector<metal::MetalBuffer> planWrites{impl_->slotTables[layer], hitTileDescs, missTileDescs};
  graph.host(
      [impl = impl_, layer, rows, tileDescs, hitTileDescs, missTileDescs] {
        impl->planSplitLoad(layer, rows, tileDescs, hitTileDescs, missTileDescs);
      },
      std::move(timedPlan), metal::HostStepGpu::Idle, {}, besidePlan, std::move(planWrites));
  auto then = [impl = impl_] { impl->startAhead(); };
  graph.host(
      [impl = impl_, layer, rows, guess] { impl->finishSplitLoad(layer, rows, guess); },
      std::move(timedFinish), metal::HostStepGpu::Awake, std::move(then), besideFinish, {});
}

metal::MetalBuffer LatentExpertStore::slotTable(uint32_t layer) const {
  if (layer >= impl_->numLayers) throw std::out_of_range("latent expert store layer out of range");
  return impl_->slotTables[layer];
}

std::shared_ptr<const std::vector<metal::MetalBuffer>> LatentExpertStore::liveChunks() const {
  const std::lock_guard lock(impl_->mutex);
  return impl_->liveChunkList;
}

bool LatentExpertStore::released() const noexcept {
  const std::lock_guard lock(impl_->mutex);
  return impl_->released;
}

void LatentExpertStore::release() {
  const std::lock_guard lock(impl_->mutex);
  impl_->stopAheadLocked();
  impl_->pendingAhead = {};
  if (impl_->released) return;
  for (auto &c : impl_->chunks) c = {};
  impl_->lentBuffer = {};
  impl_->liveChunkCount = 0;
  impl_->allocatedChunkCount = 0;
  impl_->lendingState.store(false, std::memory_order_release);
  impl_->liveChunkList = std::make_shared<std::vector<metal::MetalBuffer>>();
  impl_->recycler.reset();
  for (auto &o : impl_->owners) o = {};
  impl_->residentCount = 0;
  for (auto &tbl : impl_->slotTables)
    std::fill_n(static_cast<uint32_t *>(tbl.contents()), LATENT_EXPERTS, kInvalidSlot);
  impl_->released = true;
  impl_->publishStatsLocked();
}

bool LatentExpertStore::restore(const metal::AllocationAdmission &admit) {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->released) return true;
  const uint32_t minAlloc = impl_->plan.floorChunks;
  const uint64_t lentBytes = uint64_t{impl_->plan.lentSlots} * LATENT_EXPERT_SLOT_STRIDE;
  const uint64_t floorArena = uint64_t{impl_->plan.firstSlot[minAlloc]} * LATENT_EXPERT_SLOT_STRIDE + lentBytes;
  std::vector<metal::MetalBuffer> restored(minAlloc);
  metal::MetalBuffer lent;
  const auto res = admit(floorArena, [&] {
    for (uint32_t c = 0; c < minAlloc; ++c) {
      restored[c] = impl_->backend.allocateBuffer(uint64_t{impl_->plan.slotsPerChunk[c]} * LATENT_EXPERT_SLOT_STRIDE,
                                                  metal::BufferStorage::Shared, "latent expert floor");
    }
    if (lentBytes)
      lent = impl_->backend.allocateBuffer(lentBytes, metal::BufferStorage::Shared, "latent expert lent");
  });
  if (!res) throw metal::MetalAllocationError("latent expert floor restore", res.failure);
  for (uint32_t c = 0; c < minAlloc; ++c) impl_->chunks[c] = std::move(restored[c]);
  impl_->lentBuffer = std::move(lent);
  impl_->allocatedChunkCount = impl_->liveChunkCount = minAlloc;
  impl_->lendingState.store(false, std::memory_order_release);
  impl_->recycler.resize(impl_->plan.floorSlots);
  impl_->recycler.reset();
  impl_->owners.assign(impl_->plan.floorSlots, {});
  impl_->residentCount = 0;
  for (auto &tbl : impl_->slotTables)
    std::fill_n(static_cast<uint32_t *>(tbl.contents()), LATENT_EXPERTS, kInvalidSlot);
  impl_->resetPredictions();
  impl_->released = false;
  impl_->rebuildLiveChunksLocked();
  impl_->publishStatsLocked();
  return true;
}

uint64_t LatentExpertStore::releaseAboveFloor() {
  const std::lock_guard lock(impl_->mutex);
  const uint32_t minAlloc = impl_->plan.floorChunks;
  if (impl_->allocatedChunkCount <= minAlloc) return 0;
  return impl_->shrinkToLocked(impl_->allocatedChunkCount - 1u);
}

uint64_t LatentExpertStore::releaseToFloor() {
  const std::lock_guard lock(impl_->mutex);
  return impl_->shrinkToLocked(impl_->plan.floorChunks);
}

metal::MetalBuffer LatentExpertStore::borrow(uint64_t bytes) const {
  const std::lock_guard lock(impl_->mutex);
  return impl_->borrowLocked(bytes);
}

void LatentExpertStore::lend(bool toExperts) {
  const std::lock_guard lock(impl_->mutex);
  impl_->lendLocked(toExperts);
}

bool LatentExpertStore::lending() const noexcept {
  return impl_->lendingState.load(std::memory_order_acquire);
}
metal::AllocationResult LatentExpertStore::growTowardCap(const metal::AllocationAdmission &admit) {
  const std::lock_guard lock(impl_->mutex);
  return impl_->growOneLocked(admit);
}

ExpertStoreStats LatentExpertStore::stats() const {
  const std::lock_guard sl(impl_->statsMutex);
  ExpertStoreStats s = impl_->published;
  for (size_t i = 0; i < 2; ++i) {
    s.uses[i].readBytes += impl_->aheadReadBytes[i].load(std::memory_order_relaxed);
    s.uses[i].pickup = impl_->stepTimes[i].pickup.snapshot();
    s.uses[i].work = impl_->stepTimes[i].work.snapshot();
    s.uses[i].resume = impl_->stepTimes[i].resume.snapshot();
  }
  return s;
}

uint64_t LatentExpertStore::readBytes() const noexcept {
  return impl_->totalReadBytes.load(std::memory_order_relaxed);
}

} // namespace splash::model
