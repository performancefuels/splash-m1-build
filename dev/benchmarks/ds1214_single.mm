// Single-token DeepSeek-1214. Compare to the release metallib, not a second
// build of the candidate. Run validation separately from the timed pairs.
#import <Foundation/Foundation.h>
#include "tests/engine/MoeFixture.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/MoE.h"
#include "model/GgufFile.hpp"
#include "ops/DeepSeek41Single.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/RowCopy.hpp"
#include <cstdio>
#include <cstdlib>

namespace {
using namespace splash;
using namespace gguf_reference;
using namespace moe_fixture;
using metal::MetalBuffer;
using metal::CommandGraph;
using metal::MetalBackend;

// Read only the requested rows of the installed tensors. In particular no
// expert store, context allocation or second resident engine is needed.
ops::QuantizedSegment planes(MetalBackend &backend, const model::GgufFile &file, const std::string &name,
                             Fmt f, uint32_t n, uint32_t k, uint32_t first = 0) {
  const auto &tensor = file.require(name);
  const uint32_t type = f == Q5K ? 13 : f == IQ2XXS ? 16 : f == IQ2XS ? 17 : 29;
  const uint64_t stride = rowBytes(f, k);
  if (tensor.type != type || tensor.columns() != k || (first + n) * stride > tensor.bytes)
    throw std::runtime_error("wrong tensor for trial: " + name);
  std::vector<uint8_t> native(n * stride);
  file.source(tensor.file).readData(tensor.offset + first * stride, native);
  return planeSegment(backend, f, repack(f, native, n, k, nullptr), n, k);
}

void compare(MetalBackend &backend, const std::string &name, CommandGraph (&graphs)[2], MetalBuffer (&out)[2],
             uint32_t values) {
  const auto run = [&](int which) { return backend.submitCommandAsync(graphs[which].command()).wait().gpuSeconds * 1e6; };
  const auto check = [&] {
    const auto *a = static_cast<const uint16_t *>(out[0].contents());
    const auto *b = static_cast<const uint16_t *>(out[1].contents());
    if (std::all_of(a, a + values, [](uint16_t v) { return v == 0; })) throw std::runtime_error(name + " blank reference");
    for (uint32_t i = 0; i < values + 32; ++i) {
      if (a[i] != b[i] || (i >= values && a[i] != 0)) {
        std::fprintf(stderr, "%s [%u] release %04x single %04x\n", name.c_str(), i, a[i], b[i]);
        throw std::runtime_error("different bf16 output or guard");
      }
    }
  };
  run(0); run(1); check();
  std::printf("exact %s values=%u\n", name.c_str(), values);
  if (std::getenv("MTL_SHADER_VALIDATION")) return;
  for (int pair = 0; pair < 18; ++pair) {
    double us[2];
    for (int j = 0; j < 2; ++j) {
      const int which = j ^ (pair & 1);
      us[which] = run(which);
    }
    if (pair >= 2) std::printf("us %s %d %.3f %.3f\n", name.c_str(), pair - 2, us[0], us[1]);
  }
  check();
}

void experts(MetalBackend &backend, const model::GgufFile &file, uint32_t layer, Fmt format, const std::string &name) {
  // Non-identity slot order and grouped rows; three routed hits, a shared
  // expert, then three misses. Pad the reference's final eight-row read.
  constexpr uint32_t H = 5120, I = 2304;
  const MoeTileDescriptor tiles[] = {{1,1,0},{3,1,1},{5,1,2},{6,1,3},{0,1,4},{2,1,5},{4,1,6}};
  const uint32_t count[] = {7,4}, slots[] = {4,2,5,0,1,3};
  float gains[18];
  for (uint32_t i = 0; i < 18; ++i) gains[i] = (i + 3) / 32.0f;
  auto td = upload(backend, tiles, sizeof tiles, "tiles"), tc = upload(backend, count, sizeof count, "count");
  auto st = upload(backend, slots, sizeof slots, "slots"), scales = upload(backend, gains, sizeof gains, "scales");
  auto chunks = std::make_shared<std::vector<MetalBuffer>>();
  const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
  const char *op[] = {"gate", "up", "down"};
  for (uint32_t z = 0; z < 3; ++z) {
    const auto r = planes(backend, file, prefix + op[z] + "_exps.weight", format, 6 * (z == 2 ? H : I), z == 2 ? I : H);
    chunks->insert(chunks->end(), {r.plane0, r.plane1Slot(), r.meta});
  }
  const auto gate = planes(backend, file, prefix + "gate_shexp.weight", Q5K, I, H);
  const auto up = planes(backend, file, prefix + "up_shexp.weight", Q5K, I, H);
  const auto down = planes(backend, file, prefix + "down_shexp.weight", Q5K, H, I);
  for (bool gu : {true, false}) {
    const uint32_t n = gu ? I : H, k = gu ? H : I;
    auto input = bfloatBuffer(backend, activations(14 * k), "grouped");
    CommandGraph graphs[2];
    MetalBuffer out[2];
    for (int b = 0; b < 2; ++b) {
      auto &g = graphs[b];
      out[b] = zeros(backend, (7 * n + 32) * 2, "projected");
      for (uint32_t range : {MOE_TILES_RESIDENT, MOE_TILES_LOADED}) {
        const uint32_t live = range == MOE_TILES_RESIDENT ? 4 : 3;
        if (gu) {
          g.add(b ? "ds1214_single_gate_up" : "moe_expert_gguf_mma_m8_gate_up",
                {input,td,tc,gate.plane0,gate.plane1Slot(),gate.meta,up.plane0,up.plane1Slot(),up.meta,out[b],st,scales},
                MoeGgufGateUpParams{H,I,6,format,Q5K,format,Q5K,6,6,range,0,7,10.0f,0}, {I/32,live,1}, {64,1,1});
        } else {
          g.add(b ? "ds1214_single_down" : "moe_expert_gguf_mma_m8_down",
                {input,td,tc,down.plane0,down.plane1Slot(),down.meta,out[b],st,scales},
                MoeGgufExpertParams{I,H,6,format,Q5K,6,6,range,0.0f,0}, {H/64,live,1}, {64,1,1});
        }
        if (b) g.specialize(std::array<uint32_t,1>{format});
        else if (gu) g.specialize(std::array<uint32_t,4>{Q5K,format,format,format});
        else g.specialize(std::array<uint32_t,2>{Q5K,format});
        g.addresses(chunks);
      }
    }
    compare(backend, name + (gu ? "_gu" : "_down"), graphs, out, 7 * n);
  }
}

void attention(MetalBackend &backend, const model::GgufFile &file) {
  constexpr uint32_t G = 8, K = 4096, N = 1024;
  auto input = bfloatBuffer(backend, activations(G * K), "attention");
  auto x = zeros(backend, K * 2, "group input"), y = zeros(backend, N * 2, "group output");
  std::vector<ops::Projection> weights;
  for (uint32_t g = 0; g < G; ++g) {
    const auto w = planes(backend, file, "blk.10.attn_output_a.weight", Q5K, N, K, g * N);
    weights.emplace_back(N, K, ops::BlockWeights{{w}});
  }
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::On);
  const auto selected = plans.linear().plan(weights.front(), 1).configuration();
  std::printf("device plan splits=%u\n", selected.splits);
  for (uint32_t splits : {1u,2u,4u,8u,16u}) {
    CommandGraph graphs[2];
    MetalBuffer out[2] = {zeros(backend, (G * N + 32) * 2, "joined A"), zeros(backend, (G * N + 32) * 2, "joined B")};
    auto partials = zeros(backend, splits * N * 4, "parts"), counters = zeros(backend, N / 32 * 4, "arrivals");
    metal::BufferList buffers{input, out[1]};
    for (uint32_t g = 0; g < G; ++g) {
      const auto &s = weights[g].blocks().segments.front();
      ops::RowCopy::add(graphs[0], input, {0,G*K,g*K}, x, {0,K,0}, 1, K);
      graphs[0].add("gguf_column_a", {x,s.plane0,s.plane1Slot(),s.meta,y,partials,counters},
                    GgufColumnParams{1,K,N,0,Q5K,splits}, {N/32,splits,1}, {256,1,1});
      graphs[0].specialize(std::array<uint32_t,3>{Q5K,Q5K,Q5K});
      ops::RowCopy::add(graphs[0], y, {0,N,0}, out[0], {0,G*N,g*N}, 1, N);
      if (splits != selected.splits) {
        buffers.push_back(s.plane0); buffers.push_back(s.plane1Slot()); buffers.push_back(s.meta);
      }
    }
    if (splits == selected.splits) {
      if (!ops::addSingleOutputA(graphs[1], plans.linear(), weights, input, out[1]))
        throw std::runtime_error("device plan did not take grouped output A");
    } else {
      graphs[1].add("ds1214_single_output_a", std::move(buffers), splits, {G*N/32,1,1}, {256,1,1});
    }
    compare(backend, "output_a_s" + std::to_string(splits), graphs, out, G * N);
  }
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 9) {
      std::fprintf(stderr, "usage: ds1214-single splash.metallib PART1 ... PART7\n");
      return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
      splash::metal::MetalBackend backend(argv[1]);
      const std::vector<std::filesystem::path> paths(argv + 2, argv + argc);
      const splash::model::OpenGguf source(paths);
      attention(backend, source.file());
      experts(backend, source.file(), 0, gguf_reference::IQ1M, "iq1m");
      experts(backend, source.file(), 39, gguf_reference::IQ2XS, "iq2xs");
      experts(backend, source.file(), 10, gguf_reference::IQ2XXS, "iq2xxs");
      source.checkUnchanged();
    } catch (const std::exception &e) {
      std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  }
}
