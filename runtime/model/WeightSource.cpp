#include "model/WeightSource.hpp"
#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace splash::model {
namespace {

// A source is a model's own file, so its failures name it.
[[noreturn]] void fail(const char *operation, const std::filesystem::path &path) {
  throw std::system_error(errno, std::generic_category(), std::string(operation) + " " + path.string());
}

// The block a Blocks read takes (SourceRead).
constexpr uint64_t kBlockBytes = 4096;

// Bytes [offset, offset + size) of the file open at `fd`, of `fileBytes`
// bytes, as the aligned blocks they lie in, into the reading thread's buffer
// (grown to blockReadBufferBytes of the span when it is smaller), copied out;
// false when the span is wider than kBlockReadBytes or ends past the file.
bool readBlocks(int fd, uint64_t fileBytes, uint64_t offset, std::span<uint8_t> bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(bytes.data());
  if ((offset & (kBlockBytes - 1)) == 0 && (addr & (kBlockBytes - 1)) == 0 &&
      (bytes.size() & (kBlockBytes - 1)) == 0 && offset + bytes.size() <= fileBytes) {
    readWeightBytes(fd, offset, bytes);
    return true;
  }
  const uint64_t first = offset / kBlockBytes * kBlockBytes;
  const uint64_t end = std::min((offset + bytes.size() + kBlockBytes - 1) / kBlockBytes * kBlockBytes, fileBytes);
  if (bytes.size() > kBlockReadBytes || end < offset + bytes.size()) return false;
  struct Buffer final {
    std::unique_ptr<uint8_t, decltype(&std::free)> memory{nullptr, &std::free};
    uint64_t bytes = 0;
  };
  thread_local Buffer buffer;
  if (buffer.bytes < end - first) {
    const uint64_t grown = blockReadBufferBytes(bytes.size());
    void *memory = nullptr;
    if (posix_memalign(&memory, 16384, grown)) throw std::bad_alloc();
    buffer.memory.reset(static_cast<uint8_t *>(memory));
    buffer.bytes = grown;
  }
  readWeightBytes(fd, first, {buffer.memory.get(), end - first});
  std::memcpy(bytes.data(), buffer.memory.get() + (offset - first), bytes.size());
  return true;
}

// Non-throwing pread helper returning 0 on complete read or errno (EIO on unexpected EOF).
int tryReadWeightBytes(int fd, uint64_t offset, std::span<uint8_t> bytes, int injectedErr) noexcept {
  if (injectedErr != 0) return injectedErr;
  if (bytes.size() > uint64_t(std::numeric_limits<off_t>::max()) ||
      offset > uint64_t(std::numeric_limits<off_t>::max()) - bytes.size())
    return EOVERFLOW;
  while (!bytes.empty()) {
    const ssize_t count = pread(fd, bytes.data(), bytes.size(), static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) return errno ? errno : EIO;
    if (count == 0) return EIO;
    offset += static_cast<uint64_t>(count);
    bytes = bytes.subspan(static_cast<size_t>(count));
  }
  return 0;
}

} // namespace

void readWeightBytes(int fd, uint64_t offset, std::span<uint8_t> bytes) {
  if (bytes.size() > uint64_t(std::numeric_limits<off_t>::max()) ||
      offset > uint64_t(std::numeric_limits<off_t>::max()) - bytes.size())
    throw std::overflow_error("weight read offset overflow");
  while (!bytes.empty()) {
    const ssize_t count = pread(fd, bytes.data(), bytes.size(), static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) throw std::system_error(errno, std::generic_category(), "read weight bytes");
    if (!count) throw std::runtime_error("truncated weight file");
    offset += count;
    bytes = bytes.subspan(count);
  }
}

struct WeightSource::Impl {
  std::filesystem::path path;
  int file = -1;
  struct stat state{};
  uint64_t dataOffset = 0;
  WeightReads reads;
  std::array<int, kMaxStorageDevices> replicaFds{{-1, -1, -1, -1}};
  std::array<std::filesystem::path, kMaxStorageDevices> replicaPaths{};
  std::array<uint64_t, kMaxStorageDevices> priorBwBytesPerSec{{5620000000ULL, 3400000000ULL, 3400000000ULL, 3400000000ULL}};
  std::array<uint64_t, kMaxStorageDevices> baseLatencyNs{{65000ULL, 160000ULL, 160000ULL, 160000ULL}};
  std::array<std::string, kMaxStorageDevices> roles{{"internal_ans2", "ext_1", "ext_2", "ext_3"}};
  uint32_t configuredMask = 1u;
  mutable std::atomic<uint32_t> onlineMask{1u};
  mutable std::array<std::atomic<uint64_t>, kMaxStorageDevices> bytesRead{};
  mutable std::array<std::atomic<uint64_t>, kMaxStorageDevices> failovers{};
  mutable std::array<std::atomic<int>, kMaxStorageDevices> injectedErrno{};

  Impl(const std::filesystem::path &path, WeightReads reads, int flags = 0) : path(path), reads(reads) {
    file = open(path.c_str(), O_RDONLY | O_CLOEXEC | flags);
    if (file < 0) fail("unable to open", path);
    if (fstat(file, &state) || (reads == WeightReads::Uncached && fcntl(file, F_NOCACHE, 1))) {
      const int error = errno;
      close(file);
      errno = error;
      fail("unable to open", path);
    }
    if (!S_ISREG(state.st_mode)) {
      close(file);
      throw std::runtime_error("weight source is not a regular file: " + path.string());
    }
  }
  ~Impl() {
    for (uint32_t d = 1; d < kMaxStorageDevices; ++d)
      if (replicaFds[d] >= 0) close(replicaFds[d]);
    close(file);
  }
};

WeightSource::WeightSource(const std::filesystem::path &path, WeightReads reads)
    : impl_(std::make_unique<Impl>(path, reads)) {}
WeightSource::WeightSource(const std::filesystem::path &path, uint64_t maximumSnapshotBytes)
    : impl_(std::make_unique<Impl>(path, WeightReads::Uncached, O_NONBLOCK)) {
  if (bytes() > maximumSnapshotBytes) throw std::runtime_error("weight snapshot exceeds size limit: " + path.string());
  // An unnamed temporary file costs no permanent heap copy and disappears
  // with the last image that owns it. Copy only the size already admitted.
  std::unique_ptr<std::FILE, decltype(&std::fclose)> copy(std::tmpfile(), &std::fclose);
  if (!copy || fcntl(fileno(copy.get()), F_SETFD, FD_CLOEXEC)) fail("unable to create snapshot of", path);
  std::array<uint8_t, 65536> buffer;
  for (uint64_t at = 0; at < bytes();) {
    const size_t size = std::min<uint64_t>(buffer.size(), bytes() - at);
    readFile(at, std::span(buffer).first(size));
    if (std::fwrite(buffer.data(), 1, size, copy.get()) != size) fail("unable to copy", path);
    at += size;
  }
  checkUnchanged();
  if (std::fflush(copy.get()) || fstat(fileno(copy.get()), &impl_->state)) fail("unable to finish snapshot of", path);
  const int snapshot = fcntl(fileno(copy.get()), F_DUPFD_CLOEXEC, 0);
  if (snapshot < 0) fail("unable to retain snapshot of", path);
  close(impl_->file);
  impl_->file = snapshot;
}
WeightSource::~WeightSource() = default;
const std::filesystem::path &WeightSource::path() const noexcept { return impl_->path; }
int WeightSource::descriptor() const noexcept { return impl_->file; }
uint64_t WeightSource::bytes() const noexcept { return uint64_t(impl_->state.st_size); }
std::array<int64_t, 5> WeightSource::identity() const noexcept {
  const struct stat &opened = impl_->state;
  return {int64_t(opened.st_dev), int64_t(opened.st_ino), int64_t(opened.st_size), opened.st_mtimespec.tv_sec,
          opened.st_mtimespec.tv_nsec};
}
void WeightSource::setDataOffset(uint64_t offset) {
  if (offset > bytes()) throw std::runtime_error("weight source data starts past its end: " + impl_->path.string());
  impl_->dataOffset = offset;
}
uint64_t WeightSource::dataOffset() const noexcept { return impl_->dataOffset; }
void WeightSource::readData(uint64_t offset, std::span<uint8_t> bytes, SourceRead read) const {
  if (offset > std::numeric_limits<uint64_t>::max() - impl_->dataOffset)
    throw std::overflow_error("weight read offset overflow");
  readFile(impl_->dataOffset + offset, bytes, read);
}
void WeightSource::readFile(uint64_t offset, std::span<uint8_t> bytes, SourceRead read) const {
  readFileOnDevice(0, offset, bytes, read);
}
void WeightSource::readFileOnDevice(uint32_t deviceId, uint64_t offset, std::span<uint8_t> bytes,
                                    SourceRead read) const {
  if (deviceId > 0 && deviceId < kMaxStorageDevices && isDeviceOnline(deviceId) && impl_->replicaFds[deviceId] >= 0) {
    const int inj = impl_->injectedErrno[deviceId].load(std::memory_order_relaxed);
    const int err = tryReadWeightBytes(impl_->replicaFds[deviceId], offset, bytes, inj);
    if (err == 0) {
      impl_->bytesRead[deviceId].fetch_add(bytes.size(), std::memory_order_relaxed);
      return;
    }
    const uint32_t bit = 1u << deviceId;
    const uint32_t prev = impl_->onlineMask.fetch_and(~bit, std::memory_order_acq_rel);
    impl_->failovers[deviceId].fetch_add(1, std::memory_order_relaxed);
    if ((prev & bit) != 0) {
      logLine("External NVMe device ", deviceId, " (", impl_->roles[deviceId],
              ") went offline during read (errno=", err, "); failing over seamlessly to internal SSD.");
    }
  }
  try {
    if (read == SourceRead::Blocks && impl_->reads == WeightReads::Uncached &&
        offset <= std::numeric_limits<uint64_t>::max() - bytes.size() &&
        readBlocks(impl_->file, this->bytes(), offset, bytes)) {
      impl_->bytesRead[0].fetch_add(bytes.size(), std::memory_order_relaxed);
      return;
    }
    readWeightBytes(impl_->file, offset, bytes);
    impl_->bytesRead[0].fetch_add(bytes.size(), std::memory_order_relaxed);
  } catch (const std::exception &error) {
    throw std::runtime_error(std::string(error.what()) + ": " + impl_->path.string());
  }
}
void WeightSource::setDeviceProfile(uint32_t deviceId, uint64_t priorBwBytesPerSec, uint64_t baseLatencyNs,
                                    std::string role) {
  if (deviceId >= kMaxStorageDevices) throw std::invalid_argument("storage device id out of range");
  if (priorBwBytesPerSec > 0) impl_->priorBwBytesPerSec[deviceId] = priorBwBytesPerSec;
  if (baseLatencyNs > 0) impl_->baseLatencyNs[deviceId] = baseLatencyNs;
  if (!role.empty()) impl_->roles[deviceId] = std::move(role);
}
void WeightSource::attachReplica(uint32_t deviceId, const std::filesystem::path &replicaPath,
                                 uint64_t priorBwBytesPerSec, uint64_t baseLatencyNs, std::string role) {
  if (deviceId == 0 || deviceId >= kMaxStorageDevices)
    throw std::invalid_argument("replica deviceId must be in 1..3");
  const int rfd = open(replicaPath.c_str(), O_RDONLY | O_CLOEXEC);
  if (rfd < 0) fail("unable to open replica", replicaPath);
  struct stat rst{};
  if (fstat(rfd, &rst) || (impl_->reads == WeightReads::Uncached && fcntl(rfd, F_NOCACHE, 1))) {
    const int error = errno;
    close(rfd);
    errno = error;
    fail("unable to configure replica", replicaPath);
  }
  if (!S_ISREG(rst.st_mode)) {
    close(rfd);
    throw std::runtime_error("replica weight source is not a regular file: " + replicaPath.string());
  }
  if (uint64_t(rst.st_size) != bytes()) {
    close(rfd);
    throw std::runtime_error("replica size mismatch for " + replicaPath.string());
  }
  // Verify GGUF header / dataOffset byte parity against primary device 0.
  const uint64_t headCheck = std::min<uint64_t>(bytes(), std::max<uint64_t>(4096, std::min<uint64_t>(impl_->dataOffset, 65536)));
  if (headCheck > 0) {
    std::vector<uint8_t> a(headCheck), b(headCheck);
    readWeightBytes(impl_->file, 0, a);
    try {
      readWeightBytes(rfd, 0, b);
    } catch (...) {
      close(rfd);
      throw;
    }
    if (a != b) {
      close(rfd);
      throw std::runtime_error("replica header/dataOffset mismatch for " + replicaPath.string());
    }
  }
  if (impl_->dataOffset > 65536 && impl_->dataOffset <= bytes()) {
    const uint64_t tail = 4096;
    const uint64_t at = impl_->dataOffset - tail;
    std::vector<uint8_t> a(tail), b(tail);
    readWeightBytes(impl_->file, at, a);
    try {
      readWeightBytes(rfd, at, b);
    } catch (...) {
      close(rfd);
      throw;
    }
    if (a != b) {
      close(rfd);
      throw std::runtime_error("replica header tail mismatch at dataOffset for " + replicaPath.string());
    }
  }
  if (impl_->replicaFds[deviceId] >= 0) close(impl_->replicaFds[deviceId]);
  impl_->replicaFds[deviceId] = rfd;
  impl_->replicaPaths[deviceId] = replicaPath;
  setDeviceProfile(deviceId, priorBwBytesPerSec, baseLatencyNs, std::move(role));
  const uint32_t bit = 1u << deviceId;
  impl_->configuredMask |= bit;
  impl_->injectedErrno[deviceId].store(0, std::memory_order_relaxed);
  impl_->onlineMask.fetch_or(bit, std::memory_order_acq_rel);
}
uint32_t WeightSource::configuredDeviceMask() const noexcept { return impl_->configuredMask; }
uint32_t WeightSource::onlineDeviceMask() const noexcept { return impl_->onlineMask.load(std::memory_order_acquire); }
bool WeightSource::isDeviceOnline(uint32_t deviceId) const noexcept {
  return deviceId < kMaxStorageDevices && ((onlineDeviceMask() & (1u << deviceId)) != 0);
}
uint64_t WeightSource::devicePriorBw(uint32_t deviceId) const noexcept {
  return deviceId < kMaxStorageDevices ? impl_->priorBwBytesPerSec[deviceId] : 0;
}
uint64_t WeightSource::deviceBaseLatencyNs(uint32_t deviceId) const noexcept {
  return deviceId < kMaxStorageDevices ? impl_->baseLatencyNs[deviceId] : 0;
}
const std::string &WeightSource::deviceRole(uint32_t deviceId) const noexcept {
  static const std::string kEmpty;
  return deviceId < kMaxStorageDevices ? impl_->roles[deviceId] : kEmpty;
}
uint64_t WeightSource::deviceBytesRead(uint32_t deviceId) const noexcept {
  return deviceId < kMaxStorageDevices ? impl_->bytesRead[deviceId].load(std::memory_order_relaxed) : 0;
}
uint64_t WeightSource::deviceFailovers(uint32_t deviceId) const noexcept {
  return deviceId < kMaxStorageDevices ? impl_->failovers[deviceId].load(std::memory_order_relaxed) : 0;
}
void WeightSource::injectDeviceReadErrorForTest(uint32_t deviceId, int err) const noexcept {
  if (deviceId > 0 && deviceId < kMaxStorageDevices)
    impl_->injectedErrno[deviceId].store(err, std::memory_order_relaxed);
}
void WeightSource::checkUnchanged() const {
  struct stat current{};
  if (fstat(impl_->file, &current)) fail("unable to stat", impl_->path);
  const struct stat &opened = impl_->state;
  if (current.st_size != opened.st_size || current.st_mtimespec.tv_sec != opened.st_mtimespec.tv_sec ||
      current.st_mtimespec.tv_nsec != opened.st_mtimespec.tv_nsec)
    throw std::runtime_error("weight source was written while the model is loaded: " + impl_->path.string());
}

std::shared_ptr<const WeightSource> reopenWeightSource(const WeightSource &source, WeightReads reads) {
  std::shared_ptr<WeightSource> reopened;
  try {
    reopened = std::make_shared<WeightSource>(source.path(), reads);
  } catch (const std::runtime_error &) {
    // The path can now name a directory. Keep reading the original file.
    return nullptr;
  }
  if (reopened->identity() != source.identity()) return nullptr;
  reopened->setDataOffset(source.dataOffset());
  return reopened;
}

namespace {

struct MiniJson final {
  enum Type { Null, Number, String, Array, Object } type = Null;
  double num = 0.0;
  std::string str;
  std::vector<MiniJson> arr;
  std::map<std::string, MiniJson> obj;
};

struct MiniJsonParser final {
  std::string_view src;
  size_t pos = 0;

  void ws() {
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
  }
  char peek() {
    ws();
    return pos < src.size() ? src[pos] : '\0';
  }
  std::string parseString() {
    ws();
    if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("expected JSON string");
    ++pos;
    std::string out;
    while (pos < src.size() && src[pos] != '"') {
      if (src[pos] == '\\' && pos + 1 < src.size()) {
        ++pos;
        switch (src[pos]) {
        case '"': case '\\': case '/': out.push_back(src[pos]); break;
        case 'n': out.push_back('\n'); break;
        case 't': out.push_back('\t'); break;
        case 'r': out.push_back('\r'); break;
        default: out.push_back(src[pos]); break;
        }
      } else {
        out.push_back(src[pos]);
      }
      ++pos;
    }
    if (pos >= src.size()) throw std::runtime_error("unterminated JSON string");
    ++pos;
    return out;
  }
  MiniJson parseValue() {
    const char c = peek();
    if (c == '"') {
      MiniJson v;
      v.type = MiniJson::String;
      v.str = parseString();
      return v;
    }
    if (c == '{') {
      ++pos;
      MiniJson v;
      v.type = MiniJson::Object;
      if (peek() == '}') {
        ++pos;
        return v;
      }
      for (;;) {
        std::string k = parseString();
        ws();
        if (pos >= src.size() || src[pos] != ':') throw std::runtime_error("expected ':' in JSON object");
        ++pos;
        v.obj.emplace(std::move(k), parseValue());
        const char sep = peek();
        if (sep == ',') {
          ++pos;
          continue;
        }
        if (sep == '}') {
          ++pos;
          break;
        }
        throw std::runtime_error("expected ',' or '}' in JSON object");
      }
      return v;
    }
    if (c == '[') {
      ++pos;
      MiniJson v;
      v.type = MiniJson::Array;
      if (peek() == ']') {
        ++pos;
        return v;
      }
      for (;;) {
        v.arr.push_back(parseValue());
        const char sep = peek();
        if (sep == ',') {
          ++pos;
          continue;
        }
        if (sep == ']') {
          ++pos;
          break;
        }
        throw std::runtime_error("expected ',' or ']' in JSON array");
      }
      return v;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos;
      if (src[pos] == '-') ++pos;
      while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) || src[pos] == '.' ||
                                  src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+' || src[pos] == '-'))
        ++pos;
      MiniJson v;
      v.type = MiniJson::Number;
      v.num = std::strtod(std::string(src.substr(start, pos - start)).c_str(), nullptr);
      return v;
    }
    for (const std::string_view lit : {"true", "false", "null"}) {
      if (src.substr(pos, lit.size()) == lit) {
        pos += lit.size();
        return {};
      }
    }
    throw std::runtime_error("unexpected token in SPLASH_NVME_STRIPE JSON");
  }
};

} // namespace

void configureWeightSourceStriping(std::span<WeightSource *const> sources) {
  const char *env = std::getenv("SPLASH_NVME_STRIPE");
  if (!env || !*env || sources.empty()) return;
  std::string raw(env);
  if (raw.front() != '{') {
    std::ifstream in(raw);
    if (!in) return;
    std::ostringstream ss;
    ss << in.rdbuf();
    raw = ss.str();
  }
  if (raw.empty()) return;
  MiniJson root;
  try {
    MiniJsonParser parser{raw, 0};
    root = parser.parseValue();
  } catch (const std::exception &err) {
    logLine("Warning: ignoring malformed SPLASH_NVME_STRIPE (", err.what(), ").");
    return;
  }
  if (root.type != MiniJson::Object) return;

  uint64_t intBw = 5620000000ULL, intLat = 65000ULL;
  std::string intRole = "internal_ans2";
  if (auto it = root.obj.find("internal"); it != root.obj.end() && it->second.type == MiniJson::Object) {
    const auto &io = it->second.obj;
    if (auto b = io.find("bw_bytes_per_s"); b != io.end() && b->second.type == MiniJson::Number && b->second.num > 0)
      intBw = static_cast<uint64_t>(b->second.num);
    if (auto l = io.find("latency_ns"); l != io.end() && l->second.type == MiniJson::Number && l->second.num > 0)
      intLat = static_cast<uint64_t>(l->second.num);
    if (auto r = io.find("role"); r != io.end() && r->second.type == MiniJson::String && !r->second.str.empty())
      intRole = r->second.str;
  }
  for (WeightSource *src : sources) src->setDeviceProfile(0, intBw, intLat, intRole);

  auto extIt = root.obj.find("external_devices");
  if (extIt == root.obj.end() || extIt->second.type != MiniJson::Array || extIt->second.arr.empty()) return;

  uint32_t attachedDevices = 0;
  std::string roleSummary = intRole;
  uint32_t nextSlot = 1;
  for (const MiniJson &dev : extIt->second.arr) {
    if (dev.type != MiniJson::Object || nextSlot >= kMaxStorageDevices) break;
    const auto &dobj = dev.obj;
    auto shardsIt = dobj.find("shards");
    if (shardsIt == dobj.end() || shardsIt->second.type != MiniJson::Object) continue;
    uint64_t bw = 3400000000ULL, lat = 160000ULL;
    std::string role = "ext_" + std::to_string(nextSlot);
    if (auto b = dobj.find("bw_bytes_per_s"); b != dobj.end() && b->second.type == MiniJson::Number && b->second.num > 0)
      bw = static_cast<uint64_t>(b->second.num);
    if (auto l = dobj.find("latency_ns"); l != dobj.end() && l->second.type == MiniJson::Number && l->second.num > 0)
      lat = static_cast<uint64_t>(l->second.num);
    if (auto r = dobj.find("role"); r != dobj.end() && r->second.type == MiniJson::String && !r->second.str.empty())
      role = r->second.str;

    bool anyAttachedOnSlot = false;
    for (WeightSource *src : sources) {
      std::error_code ec;
      const std::string directName = src->path().filename().string();
      const std::filesystem::path canon = std::filesystem::weakly_canonical(src->path(), ec);
      const std::string canonName = ec ? directName : canon.filename().string();

      auto match = shardsIt->second.obj.find(canonName);
      if (match == shardsIt->second.obj.end()) match = shardsIt->second.obj.find(directName);
      if (match == shardsIt->second.obj.end() || match->second.type != MiniJson::String) continue;
      try {
        src->attachReplica(nextSlot, match->second.str, bw, lat, role);
        anyAttachedOnSlot = true;
      } catch (const std::exception &err) {
        logLine("Warning: skipping external replica ", match->second.str, " (", err.what(), ").");
      }
    }
    if (anyAttachedOnSlot) {
      ++attachedDevices;
      roleSummary += "+" + role;
      ++nextSlot;
    }
  }
  if (attachedDevices > 0) {
    logLine("Multi-controller NVMe striping: ", 1 + attachedDevices, " active queues (", roleSummary, ").");
  }
}

std::optional<FileCacheSample> sampleFileCache() noexcept {
  uint32_t level = 0, floor = 0;
  size_t levelSize = sizeof(level), floorSize = sizeof(floor);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &levelSize, nullptr, 0) ||
      levelSize != sizeof(level) || sysctlbyname("vm.vm_page_filecache_min", &floor, &floorSize, nullptr, 0) ||
      floorSize != sizeof(floor))
    return std::nullopt;
  const mach_port_t host = mach_host_self();
  vm_size_t pageSize = 0;
  vm_statistics64_data_t pages{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const bool sampled =
      host_page_size(host, &pageSize) == KERN_SUCCESS &&
      host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&pages), &count) == KERN_SUCCESS;
  mach_port_deallocate(mach_task_self(), host);
  if (!sampled || !pageSize) return std::nullopt;
  return FileCacheSample{.normalPressure = level == 1, // DISPATCH_MEMORYPRESSURE_NORMAL
                         .fileBackedBytes = uint64_t{pages.external_page_count} * pageSize,
                         .floorBytes = uint64_t{floor} * pageSize};
}

bool fileCacheRoom(const FileCacheSample &sample) noexcept {
  return sample.normalPressure && sample.fileBackedBytes >= sample.floorBytes;
}

TableFileCache tableFileCacheOf(TableFileCache asked, bool planes, uint64_t physicalMemoryBytes) noexcept {
  return asked == TableFileCache::Auto && (!planes || physicalMemoryBytes < (uint64_t{48} << 30)) ? TableFileCache::Off
                                                                                                   : asked;
}

CachedSpans::CachedSpans(std::vector<Span> spans, TableFileCache mode, Sampler sampler,
                         std::chrono::nanoseconds interval)
    : spans_(std::move(spans)), mode_(mode), sampler_(std::move(sampler)), interval_(interval) {
  for (const Span &span : spans_) bytes_ += span.bytes;
}

bool CachedSpans::cached() {
  const int64_t now = AwakeClock::now().time_since_epoch().count();
  if (now >= nextSample_.load(std::memory_order_relaxed)) {
    std::unique_lock lock(sampling_, std::try_to_lock);
    if (lock && now >= nextSample_.load(std::memory_order_relaxed)) {
      const std::optional<FileCacheSample> sample = sampler_();
      cached_.store(sample && sample->normalPressure && (mode_ == TableFileCache::On || fileCacheRoom(*sample)),
                    std::memory_order_relaxed);
      samples_.fetch_add(1, std::memory_order_relaxed);
      if (sample) {
        if (!sample->normalPressure && !pressed_ && drop()) drops_.fetch_add(1, std::memory_order_relaxed);
        pressed_ = !sample->normalPressure;
      }
      nextSample_.store((AwakeClock::now() + interval_).time_since_epoch().count(), std::memory_order_relaxed);
    }
  }
  return cached_.load(std::memory_order_relaxed);
}

CachedSpansStats CachedSpans::stats() const noexcept {
  return {bytes_, cached_.load(std::memory_order_relaxed), samples_.load(std::memory_order_relaxed),
          drops_.load(std::memory_order_relaxed)};
}

bool CachedSpans::drop() const noexcept {
  const uint64_t page = static_cast<uint64_t>(getpagesize());
  bool dropped = true;
  for (const Span &span : spans_) {
    if (!span.file || !span.bytes) continue;
    const uint64_t first = span.offset / page * page;
    const uint64_t length = span.offset + span.bytes - first;
    void *mapped = mmap(nullptr, length, PROT_READ, MAP_SHARED, span.file->descriptor(), static_cast<off_t>(first));
    if (mapped == MAP_FAILED) {
      dropped = false;
      continue;
    }
    dropped = msync(mapped, length, MS_INVALIDATE) == 0 && dropped;
    munmap(mapped, length);
  }
  return dropped;
}

void SourceTensor::read(uint64_t at, std::span<uint8_t> destination, SourceRead read) const {
  if (at > bytes || destination.size() > bytes - at) throw std::out_of_range("source tensor read is out of bounds");
  file->readData(offset + at, destination, read);
}

} // namespace splash::model
