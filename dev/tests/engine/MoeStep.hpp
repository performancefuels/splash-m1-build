#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/MoE.hpp"

namespace splash::test {

// Match the target: overlap a load only when the store holds the step.
// Smaller stores load their own ranges inside addRouted.
inline void addMoeStep(metal::CommandGraph &graph, const ops::MoeBuffers &buffers,
                       const ops::BlockMoeWeights &weights, const ops::MoePlan &plan) {
  ops::MoE::addRouting(graph, buffers, weights, plan);
  if (ops::MoE::aroundLoad(buffers, weights, plan)) {
    const ops::MoeLoadPart part{&buffers, &plan};
    weights.stream->addLoad(graph, {&part, 1}, weights.streamBlock,
                            [&] { ops::MoE::addResident(graph, buffers, weights, plan); });
  }
  ops::MoE::addRouted(graph, buffers, weights, plan);
}

} // namespace splash::test
