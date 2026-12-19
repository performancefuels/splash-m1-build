#include "engine/MemoryAudit.hpp"
#include "Checked.hpp"
#include "engine/Json.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <utility>

namespace splash::engine {
namespace {

MemoryAuditResult fail(MemoryAuditError error, std::string message,
                       ActualMemoryReport actual) {
  MemoryAuditResult result;
  result.error = error;
  result.message = std::move(message);
  result.actual = std::move(actual);
  return result;
}

MemoryAuditResult auditFootprint(const ActualMemoryReport &actual, uint64_t categorized,
                                 uint64_t metalBudget, uint64_t reserves);

} // namespace

std::string_view memoryAuditErrorName(MemoryAuditError error) {
  switch (error) {
  case MemoryAuditError::None: return "none";
  case MemoryAuditError::MissingMeasurement: return "missing_measurement";
  case MemoryAuditError::CategoryExceedsPlan: return "category_exceeds_plan";
  case MemoryAuditError::BackendAccountingMismatch: return "backend_accounting_mismatch";
  case MemoryAuditError::RuntimeReserveExceeded: return "runtime_reserve_exceeded";
  case MemoryAuditError::HardBudgetExceeded: return "hard_budget_exceeded";
  case MemoryAuditError::DevicePeakDeviation: return "device_peak_deviation";
  case MemoryAuditError::ArithmeticOverflow: return "arithmetic_overflow";
  }
  return "unknown";
}

MemoryAuditResult auditActualMemory(const EngineMemoryPlan &plan,
                                    ActualMemoryReport actual) {
  const EngineMemoryBreakdown &budget = plan.breakdown();
  // Only models with a vision tower load vision weights.
  if (!actual.targetWeightsBytes || !actual.draftWeightsBytes || !actual.stateAllocatedBytes ||
      !actual.sharedPrefillBytes || !actual.sharedDecodeBytes || !actual.kvAllocatedBytes ||
      !actual.backendAllocatedBytes || !actual.deviceCurrentAllocatedBytes ||
      !actual.devicePeakAllocatedBytes || !actual.backendPeakAllocatedBytes)
    return fail(MemoryAuditError::MissingMeasurement, "warmup memory report is incomplete", actual);

  // Weights count at loaded size. Reserves bound unreported buffers; other categories have planned limits.
  uint64_t categorized = 0;
  for (const uint64_t weights : {actual.targetWeightsBytes, actual.draftWeightsBytes, actual.visionWeightsBytes})
    if (!checkedAdd(categorized, weights, categorized))
      return fail(MemoryAuditError::ArithmeticOverflow, "categorized memory sum overflowed", actual);
  struct Category {
    const char *name;
    uint64_t actual;
    uint64_t planned;
  };
  const Category categories[] = {
      {"shared prefill", actual.sharedPrefillBytes, budget.sharedPrefillBytes},
      {"shared decode", actual.sharedDecodeBytes, budget.sharedDecodeBytes},
      {"KV", actual.kvAllocatedBytes, budget.kvCapacityBytes},
      {"hot KV block cache", actual.spilledKvHotBytes, budget.kvSpill.hotLimitBytes},
      {"KV history staging", actual.spilledKvStagingBytes, budget.kvSpill.stagingBytes},
      {"spilled KV readers' tables", actual.spilledKvTableBytes, budget.kvSpill.tableBytes},
      {"state staging", actual.stateStagingBytes, budget.stateStagingBytes},
      {"Neural Engine split", actual.aneFfnBytes, budget.aneFfnBytes},
  };
  for (const Category &category : categories) {
    if (category.actual > category.planned) {
      std::ostringstream message;
      message << category.name << " actual bytes " << category.actual
              << " exceed planned bytes " << category.planned;
      return fail(MemoryAuditError::CategoryExceedsPlan, message.str(), actual);
    }
    if (!checkedAdd(categorized, category.actual, categorized))
      return fail(MemoryAuditError::ArithmeticOverflow, "categorized memory sum overflowed", actual);
  }
  // The streamed table's host row cache shares the hard budget but is outside Metal.
  if (actual.streamedTableBytes > budget.streamedTableBytes) {
    std::ostringstream message;
    message << "streamed table actual bytes " << actual.streamedTableBytes
            << " exceed planned bytes " << budget.streamedTableBytes;
    return fail(MemoryAuditError::CategoryExceedsPlan, message.str(), actual);
  }
  const uint64_t metalBudget = budget.hardBudgetBytes - std::min(budget.hardBudgetBytes, actual.streamedTableBytes);
  uint64_t dynamic = actual.stateAllocatedBytes;
  for (const uint64_t bytes : {actual.kvAllocatedBytes, actual.spilledKvHotBytes,
                               actual.spilledKvStagingBytes, actual.spilledKvTableBytes})
    if (!checkedAdd(dynamic, bytes, dynamic))
      return fail(MemoryAuditError::ArithmeticOverflow, "elastic memory sum overflowed", actual);
  if (!checkedAdd(categorized, actual.stateAllocatedBytes, categorized))
    return fail(MemoryAuditError::ArithmeticOverflow, "elastic memory sum overflowed", actual);
  // State and KV may borrow the expert store's held-back capacity until the store grows into it.
  const uint64_t weightsGrown = actual.targetWeightsBytes - std::min(actual.targetWeightsBytes, budget.targetWeightsBytes);
  const uint64_t ungrownBytes = budget.hostHeldBackBytes > weightsGrown ? budget.hostHeldBackBytes - weightsGrown : 0;
  if (dynamic > budget.dynamicBudgetBytes + ungrownBytes) {
    return fail(MemoryAuditError::CategoryExceedsPlan,
                "allocated state, KV and the readers of spilled KV exceed the "
                "unified dynamic budget and what the expert store has not grown into",
                actual);
  }
  return auditFootprint(actual, categorized, metalBudget, budget.pipelineReserveBytes + budget.runtimeOverheadReserveBytes);
}

MemoryAuditResult auditResidentMemory(const ResidentMemoryStart &start, uint64_t modelBytes, ActualMemoryReport actual) {
  if (!start.validPlan())
    return fail(MemoryAuditError::HardBudgetExceeded, "resident admission exceeds hard budget", actual);
  if (!modelBytes || !actual.backendAllocatedBytes || !actual.deviceCurrentAllocatedBytes ||
      !actual.devicePeakAllocatedBytes || !actual.backendPeakAllocatedBytes)
    return fail(MemoryAuditError::MissingMeasurement, "resident memory report is incomplete", actual);
  if (actual.backendPeakAllocatedBytes < actual.backendAllocatedBytes)
    return fail(MemoryAuditError::BackendAccountingMismatch, "resident backend peak below current", actual);
  return auditFootprint(actual, modelBytes, start.limitBytes, model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes);
}

namespace {
MemoryAuditResult auditFootprint(const ActualMemoryReport &actual, uint64_t categorized,
                                 uint64_t metalBudget, uint64_t reserves) {
  if (categorized > actual.backendAllocatedBytes || actual.backendAllocatedBytes > actual.deviceCurrentAllocatedBytes ||
      actual.deviceCurrentAllocatedBytes > actual.devicePeakAllocatedBytes)
    return fail(MemoryAuditError::BackendAccountingMismatch,
                "current backend/category totals are inconsistent with Metal", actual);

  const uint64_t backendUnclassified = actual.backendAllocatedBytes - categorized;
  const uint64_t deviceUntracked = actual.deviceCurrentAllocatedBytes - actual.backendAllocatedBytes;
  uint64_t backendPeakWithReserves = 0;
  if (!checkedAdd(actual.backendPeakAllocatedBytes, reserves, backendPeakWithReserves))
    return fail(MemoryAuditError::ArithmeticOverflow, "backend peak with the reserves overflowed", actual);
  if (actual.deviceCurrentAllocatedBytes > metalBudget ||
      actual.devicePeakAllocatedBytes > metalBudget ||
      backendPeakWithReserves > metalBudget) {
    return fail(MemoryAuditError::HardBudgetExceeded,
                "actual Metal footprint or the backend's peak with the "
                "reserves exceeds hard budget",
                actual);
  }
  if (actual.deviceCurrentAllocatedBytes - categorized > reserves)
    return fail(MemoryAuditError::RuntimeReserveExceeded,
                "pipeline and runtime allocations exceed their explicit reserve", actual);
  // Compare peaks using measured driver/pipeline bytes, not unused reserves. The reserve checks bound the sum.
  const uint64_t predicted = actual.backendPeakAllocatedBytes + deviceUntracked;
  const uint64_t difference = std::max(actual.devicePeakAllocatedBytes, predicted) -
                              std::min(actual.devicePeakAllocatedBytes, predicted);
  uint64_t basisPoints =
      difference > std::numeric_limits<uint64_t>::max() / 10'000
          ? std::numeric_limits<uint64_t>::max()
          : difference * 10'000 / predicted;
  if (basisPoints > kMaximumDevicePeakDeviationBasisPoints) {
    return fail(MemoryAuditError::DevicePeakDeviation,
                "Metal's device peak differs by more than 5% from the "
                "backend's peak plus the memory outside its buffers",
                actual);
  }

  MemoryAuditResult result;
  result.valid = true;
  result.message = "actual Metal memory fits immutable plan";
  result.actual = actual;
  result.categorizedBytes = categorized;
  result.backendUnclassifiedBytes = backendUnclassified;
  result.deviceUntrackedBytes = deviceUntracked;
  result.devicePeakDeviationBasisPoints = static_cast<uint32_t>(basisPoints);
  result.actualHeadroomBytes = metalBudget - actual.devicePeakAllocatedBytes;
  return result;
}
} // namespace

void writeJson(json::Writer &w, const MemoryAuditResult &audit, std::string_view scope) {
  w.object([&] {
    w.field("scope", scope)
        .field("valid", audit.valid)
        .field("error", memoryAuditErrorName(audit.error))
        .field("categorized_bytes", audit.categorizedBytes)
        .field("backend_unclassified_bytes", audit.backendUnclassifiedBytes)
        .field("device_untracked_bytes", audit.deviceUntrackedBytes)
        .field("device_peak_deviation_basis_points", audit.devicePeakDeviationBasisPoints)
        .field("actual_headroom_bytes", audit.actualHeadroomBytes)
        .field("backend_allocated_bytes", audit.actual.backendAllocatedBytes)
        .field("device_current_allocated_bytes", audit.actual.deviceCurrentAllocatedBytes)
        .field("device_peak_allocated_bytes", audit.actual.devicePeakAllocatedBytes)
        .field("backend_peak_allocated_bytes", audit.actual.backendPeakAllocatedBytes);
  });
}

std::string MemoryAuditResult::describe() const {
  std::ostringstream out;
  out << (valid ? "memory audit valid" : "memory audit failed") << " ["
      << memoryAuditErrorName(error) << "]: " << message
      << "; peak=" << actual.devicePeakAllocatedBytes
      << "; backend_peak=" << actual.backendPeakAllocatedBytes
      << "; headroom=" << actualHeadroomBytes;
  return out.str();
}

} // namespace splash::engine
