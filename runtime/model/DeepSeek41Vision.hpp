#pragma once

// DeepSeek-V4.1-Flash's vision tower (ops::kDeepSeek41VisionLayout) from a
// clip deepseek41v mmproj GGUF: its image's plan, binding to an mmproj, and
// its weights read back from the image (vision/model.bin). Every tensor is
// stored in BF16 (patch embedding padded to 640 columns; FFN gate and up
// stacked into one [2 * intermediateSize][hiddenSize] projection with zero
// bias; FFN down with zero bias; RMSNorm weights without biases; and the three
// sentinel embeddings [img_start, img_end, image_newline] stacked [3][output]).

#include "model/GgufFile.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

namespace splash::model {

[[nodiscard]] vision::Plan deepSeek41VisionPlan(const ops::VisionLayout &layout);

void bindDeepSeek41Mmproj(const GgufFile &gguf, const ops::VisionLayout &layout, vision::Plan &plan);

[[nodiscard]] ops::VisionWeights readDeepSeek41Vision(WeightFile &file, const ops::VisionLayout &layout);

} // namespace splash::model
