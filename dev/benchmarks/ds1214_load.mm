// Standalone benchmark and source packer for the local loader trial.
// From the port root: clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc -Iruntime -Idev
//   -framework Foundation -framework Metal dev/benchmarks/ds1214_load.mm -o build/tools/ds1214-load
// build/tools/ds1214-load build/splash.metallib dev/benchmarks/ds1214_load.metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal/abi/MoE.h"
#include "tests/engine/GgufFormatReference.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <set>
#include <string_view>

namespace {
using namespace gguf_reference;

std::string expand(const std::string &file, std::set<std::string> &seen) {
  if (!seen.insert(file).second) return {};
  std::ifstream in(file);
  if (!in) throw std::runtime_error("cannot read " + file);
  std::string source, line;
  while (std::getline(in, line)) {
    if (line.starts_with("#include \"")) {
      auto name = line.substr(10, line.find('"', 10) - 10);
      source += expand("runtime/" + name, seen);
    } else if (line != "#pragma once") source += line + '\n';
  }
  return source;
}

void check(bool ok, NSError *error) {
  if (!ok) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "missing Metal resource");
}

void compare(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> __strong (&pipelines)[2],
             Fmt gate, Fmt down) {
  constexpr uint32_t count = 8;
  const std::array<Fmt, 3> formats{gate, gate, down};
  MoeExpertLoadParams params{};
  params.source_planes = 1;
  params.floor_slots = params.chunk_slots = count / 2;
  uint64_t bytes = 0;
  uint32_t width = 0;
  for (unsigned z = 0; z < 3; ++z) {
    const auto &f = kQuantFormats[formats[z]];
    const uint32_t rows = z == 2 ? 5120 : 2304, columns = z == 2 ? 2304 : 5120;
    const uint64_t groups = uint64_t{rows} * (columns / 32);
    params.projections[z] = {formats[z], rows, columns, rowBytes(formats[z], columns), {0,0,0}, 0,
                             {groups * f.plane0_bytes, groups * f.plane1_bytes, groups / f.meta_groups * f.meta_bytes}};
    bytes += uint64_t{rows} * params.projections[z].row_bytes;
    width = std::max(width, rows / QUANT_TILE_ROWS * ((columns / 32 + MOE_EXPERT_LOAD_SPAN - 1) / MOE_EXPERT_LOAD_SPAN));
  }
  id<MTLBuffer> staging = [device newBufferWithLength:count * bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> planes = [device newBufferWithLength:count * bytes options:MTLResourceStorageModeShared];
  check(staging && planes, nil);
  uint64_t sources[count * 3], chunks[2 * MOE_EXPERT_CHUNK_ADDRESSES];
  uint32_t slots[count];
  std::vector<uint8_t> reference(count * bytes);
  std::mt19937 rng(1214);
  uint64_t offset = 0;
  for (unsigned z = 0; z < 3; ++z) {
    const auto &p = params.projections[z];
    const auto input = makeNative(formats[z], p.rows, p.columns, rng);
    const auto want = repack(formats[z], input, p.rows, p.columns, nullptr);
    const uint8_t *data[] = {want.w0.data(), want.w1.data(), want.meta.data()};
    for (uint32_t i = 0; i < count; ++i) {
      slots[i] = count - i - 1;
      sources[3*i+z] = offset + i * input.size();
      auto *src = static_cast<uint8_t *>(staging.contents) + sources[3*i+z];
      std::memcpy(src, input.data(), input.size());
      src[0] ^= i; // distinguish sources even across chunk boundaries
    }
    for (unsigned chunk = 0; chunk < 2; ++chunk) {
      for (unsigned k = 0; k < 3; ++k) {
        chunks[chunk * MOE_EXPERT_CHUNK_ADDRESSES + 3*z + k] = planes.gpuAddress + offset;
        for (uint32_t i = 0; i < count / 2; ++i) {
          std::memcpy(reference.data() + offset, data[k], p.slot_bytes[k]);
          // Native byte 0 is the first code for IQ1_M and the first scale for IQ2.
          if (k == (formats[z] == IQ1M ? 0u : 2u)) reference[offset] ^= count - 1 - (chunk * (count / 2) + i);
          offset += p.slot_bytes[k];
        }
      }
    }
  }
  if (offset != reference.size()) throw std::logic_error("different staged and stored sizes");
  for (const unsigned jobs : {1u, 4u, 8u}) {
    double samples[2][8];
    for (unsigned round = 0; round < 9; ++round) for (unsigned side = 0; side < 2; ++side) @autoreleasepool {
      const unsigned mode = side ^ (round & 1);
      if (!round) std::memset(planes.contents, 0xa5, offset);
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pipelines[mode]];
      [enc setBuffer:staging offset:0 atIndex:0];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc setBytes:chunks length:sizeof(chunks) atIndex:4];
      [enc useResource:planes usage:MTLResourceUsageWrite];
      for (uint32_t at = 0; at < count; at += jobs) {
        [enc setBytes:slots+at length:jobs*sizeof(*slots) atIndex:1];
        [enc setBytes:sources+3*at length:jobs*3*sizeof(*sources) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(width, jobs, 3) threadsPerThreadgroup:MTLSizeMake(MOE_EXPERT_LOAD_THREADS,1,1)];
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      check(cmd.status == MTLCommandBufferStatusCompleted, cmd.error);
      if (!round && std::memcmp(reference.data(), planes.contents, offset)) throw std::runtime_error("incorrect slot planes");
      if (round) samples[mode][round-1] = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3 * jobs / count;
    }
    for (auto &row : samples) std::sort(std::begin(row), std::end(row));
    printf("%s/%s jobs=%u bytes=%llu exact=both control_ms=%.5f candidate_ms=%.5f\n", fmtName(gate), fmtName(down),
           jobs, static_cast<unsigned long long>(offset), (samples[0][3]+samples[0][4])/2, (samples[1][3]+samples[1][4])/2);
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  @autoreleasepool {
    try {
      std::set<std::string> seen;
      const auto source = expand(argv[2], seen);
      if (std::string_view(argv[1]) == "--emit-source") {
        std::cout << "R\"metal(" << source << ")metal\"\n";
        return std::cout.flush() ? 0 : 1;
      }
      auto device = MTLCreateSystemDefaultDevice();
      auto queue = [device newCommandQueue];
      check(device && queue, nil);
      NSError *error = nil;
      auto original = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
      check(original != nil, error);
      auto options = [MTLCompileOptions new];
      options.languageVersion = MTLLanguageVersion4_0;
      auto changed = [device newLibraryWithSource:@(source.c_str()) options:options error:&error];
      check(changed != nil, error);
      id<MTLComputePipelineState> pipelines[2];
      pipelines[0] = [device newComputePipelineStateWithFunction:[original newFunctionWithName:@"moe_expert_load_apple7_8"] error:&error];
      check(pipelines[0] != nil, error);
      pipelines[1] = [device newComputePipelineStateWithFunction:[changed newFunctionWithName:@"ds1214_load"] error:&error];
      check(pipelines[1] != nil, error);
      const Fmt pools[][2] = {{IQ1M,IQ1M},{IQ1M,IQ2XXS},{IQ2XXS,IQ2XXS},{IQ2XXS,IQ1M},
                              {IQ2XS,IQ1M},{IQ2XXS,IQ2XS},{IQ2XS,IQ2XXS},{IQ2XS,IQ2XS}};
      for (const auto &p : pools) @autoreleasepool { compare(device,queue,pipelines,p[0],p[1]); }
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
}
