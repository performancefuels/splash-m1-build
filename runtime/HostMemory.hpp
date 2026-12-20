#pragma once

#include <cstdint>
#include <optional>

struct task_vm_info;
struct vm_statistics64;

namespace splash::engine {

// macOS's memory pressure, as the host reports it (MemoryGovernor).
enum class MemoryPressure : uint8_t {
  Normal,
  Warning,
  Critical,
};

struct HostMemoryPages {
  // Mach's free_count, which includes the speculative pages.
  uint64_t free = 0;
  uint64_t speculative = 0;
  uint64_t fileBacked = 0;
  uint64_t purgeable = 0;
  // Anonymous pages outside the compressor, and the compressor's own pages
  // and the pages it holds, whose ratio is what compressing them saves.
  uint64_t anonymous = 0;
  uint64_t compressor = 0;
  uint64_t compressed = 0;
};

// What macOS can hand out without swapping, two ways. Both count the free
// pages and the pageable file-backed and purgeable pages, active or
// inactive; memory in no VM queue (the firmware carve-out, tag storage) is
// never counted. With compression, available adds what compressing the
// anonymous pages frees at the compressor's present ratio, at most 2:1
// (2:1 also while the compressor holds nothing): what memory a request needs
// may take, other applications paying with compression. spare adds half of
// that credit (at most a quarter of the anonymous pages): what memory no
// request needs, the cache, may take, other applications paying half as much.
struct HostMemory final {
  uint64_t available = 0;
  uint64_t spare = 0;
};
[[nodiscard]] HostMemory estimateHostMemory(const HostMemoryPages &pages,
                                            uint64_t pageSize,
                                            bool compression) noexcept;
// The live estimate, counting compression unless macOS reports critical
// memory pressure (or none), so a Mac that uses its compressor as designed
// keeps serving: the credit shrinks as the anonymous pages it counts are
// compressed, and under critical pressure only the pages macOS can hand out
// as they are count.
[[nodiscard]] std::optional<HostMemory> queryHostMemory() noexcept;

// The host's memory as macOS counts it, reported in /status beside the
// governor's estimate and acted on by no rule, all in bytes: the process's
// physical footprint and the part of it macOS holds compressed
// (task_vm_info's phys_footprint and compressed), the host's file-backed
// pages and its inactive and speculative pages (vm_statistics64 splits
// neither queue into file and anonymous pages), and the file cache macOS
// keeps however short memory is (vm.vm_page_filecache_min).
struct HostTelemetry final {
  uint64_t physFootprintBytes = 0;
  uint64_t compressedBytes = 0;
  uint64_t fileBackedBytes = 0;
  uint64_t inactiveBytes = 0;
  uint64_t fileCacheMinimumBytes = 0;
};
// The telemetry of a task's `task` and the host's `pages` of `pageSize` bytes
// beside a file cache minimum of `fileCacheMinimumPages` pages.
[[nodiscard]] HostTelemetry hostTelemetryOf(const task_vm_info &task, const vm_statistics64 &pages,
                                            uint64_t fileCacheMinimumPages, uint64_t pageSize) noexcept;
// The live telemetry of this process and its host; none when macOS does not
// report any part of it.
[[nodiscard]] std::optional<HostTelemetry> queryHostTelemetry() noexcept;

// One spelling of the levels for status JSON and startup diagnostics.
[[nodiscard]] inline const char *
memoryPressureName(MemoryPressure pressure) noexcept {
  switch (pressure) {
  case MemoryPressure::Normal:
    return "normal";
  case MemoryPressure::Warning:
    return "warning";
  case MemoryPressure::Critical:
    return "critical";
  }
  return "critical";
}

[[nodiscard]] std::optional<MemoryPressure> querySystemMemoryPressure() noexcept;

} // namespace splash::engine
