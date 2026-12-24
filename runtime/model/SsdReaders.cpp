#include "model/SsdReaders.hpp"
#include "AwakeClock.hpp"

#include <pthread/qos.h>

#include <algorithm>
#include <stdexcept>

namespace splash::model {

bool SsdReaders::Batch::claim(size_t &index) noexcept {
  index = next_.fetch_add(1, std::memory_order_acq_rel);
  if (index == 0 && index < count_) {
    int64_t expected = 0;
    startedNs_.compare_exchange_strong(expected, AwakeClock::now().time_since_epoch().count(),
                                       std::memory_order_relaxed);
  }
  return index < count_;
}

void SsdReaders::Batch::end(size_t index, std::exception_ptr failure) {
  if (failure) {
    const std::lock_guard lock(mutex_);
    failures_.emplace_back(index, std::move(failure));
  }
  ends_[index].store(true, std::memory_order_release);
  const size_t done = done_.fetch_add(1, std::memory_order_acq_rel) + 1;
  // halt() may lower the limit to the tasks taken after this check; it then
  // wakes the waiters itself.
  if (done != limit_.load(std::memory_order_acquire)) return;
  endedNs_.store(AwakeClock::now().time_since_epoch().count(), std::memory_order_relaxed);
  if (done == count_ && ended_) ended_(*this);
  {
    const std::lock_guard lock(mutex_);
    endedReturned_ = done == count_;
  }
  changed_.notify_all();
}

uint64_t SsdReaders::Batch::elapsedNanoseconds() const noexcept {
  const int64_t s = startedNs_.load(std::memory_order_relaxed);
  const int64_t e = endedNs_.load(std::memory_order_relaxed);
  return (s > 0 && e > s) ? static_cast<uint64_t>(e - s) : 0;
}

void SsdReaders::Batch::wait() {
  std::unique_lock lock(mutex_);
  // Every task taken ended, and a batch whose every task ran also its end:
  // a waiter reads what `ended` wrote.
  changed_.wait(lock, [this] {
    const size_t limit = limit_.load(std::memory_order_acquire);
    return done_.load(std::memory_order_acquire) == limit && (limit < count_ || !ended_ || endedReturned_);
  });
}

bool SsdReaders::Batch::failed(size_t index) const {
  const std::lock_guard lock(mutex_);
  return std::ranges::any_of(failures_, [index](const auto &failure) { return failure.first == index; });
}

SsdReaders::Tally SsdReaders::Batch::tally() const {
  const std::lock_guard lock(mutex_);
  return {retries_.load(std::memory_order_relaxed), failures_.size()};
}

std::exception_ptr SsdReaders::Batch::failure() const {
  const std::lock_guard lock(mutex_);
  if (failures_.empty()) return nullptr;
  return std::ranges::min(failures_, {}, [](const auto &failure) { return failure.first; }).second;
}

SsdReaders::SsdReaders(unsigned readers) : SsdReaders(readers, std::make_shared<std::atomic<unsigned>>(0)) {}

SsdReaders::SsdReaders(unsigned readers, std::shared_ptr<std::atomic<unsigned>> sharedRunning)
    : running_(std::move(sharedRunning)) {
  threads_.reserve(readers);
  try {
    for (unsigned reader = 0; reader < readers; ++reader) threads_.emplace_back([this] { readerLoop(); });
  } catch (...) {
    {
      const std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    for (std::thread &thread : threads_) thread.join();
    throw;
  }
}

SsdReaders::~SsdReaders() {
  for (std::unique_ptr<SsdReaders> &ext : extPools_) ext.reset();
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  for (std::thread &thread : threads_) thread.join();
}

SsdReaders &SsdReaders::devicePool(uint32_t deviceId) {
  if (deviceId == 0 || deviceId >= kMaxReaderDevices) return *this;
  const std::lock_guard lock(extMutex_);
  if (!extPools_[deviceId]) {
    extPools_[deviceId] = std::unique_ptr<SsdReaders>(new SsdReaders(kExternalSsdReaders, running_));
  }
  return *extPools_[deviceId];
}

void SsdReaders::run(size_t count, const Task &task, Tally *tally) {
  const std::shared_ptr<Batch> batch = runBatch(count, task);
  if (tally) *tally = batch->tally();
  if (const std::exception_ptr failure = batch->failure()) std::rethrow_exception(failure);
}

std::shared_ptr<SsdReaders::Batch> SsdReaders::runBatch(size_t count, Task task) {
  const std::shared_ptr<Batch> batch(new Batch(count, std::move(task), readers(), {}));
  if (count) runNow(batch);
  return batch;
}

std::shared_ptr<SsdReaders::Batch> SsdReaders::start(size_t count, Task task, unsigned readers,
                                                           std::function<void(const Batch &)> ended) {
  if (!readers) throw std::invalid_argument("a background read without readers");
  const std::shared_ptr<Batch> batch(new Batch(count, std::move(task), readers, std::move(ended)));
  if (!count) {
    if (batch->ended_) batch->ended_(*batch);
    batch->endedReturned_ = true;
    return batch;
  }
  {
    const std::lock_guard lock(mutex_);
    background_.push_back(batch);
  }
  wakeReaders(std::min<size_t>(count, readers));
  return batch;
}

void SsdReaders::halt(Batch &batch) {
  // A halted batch keeps the tasks taken before.
  const size_t taken = batch.next_.exchange(batch.count_, std::memory_order_acq_rel);
  {
    // The last task taken may have ended against the old limit and woken no
    // one, so the waiters are woken here. The add to done_ orders the lower
    // limit with each task's count: a task counted after it reads the lower
    // limit, and one counted before it is seen by the waiters woken here.
    const std::lock_guard lock(batch.mutex_);
    batch.limit_.store(std::min({taken, batch.count_, batch.limit_.load(std::memory_order_acquire)}),
                       std::memory_order_release);
    batch.done_.fetch_add(0, std::memory_order_acq_rel);
  }
  batch.changed_.notify_all();
}

void SsdReaders::stop(Batch &batch) {
  halt(batch);
  batch.wait();
  const std::lock_guard lock(mutex_);
  std::erase_if(background_, [&](const std::shared_ptr<Batch> &queued) { return queued.get() == &batch; });
}

void SsdReaders::finish(Batch &batch) {
  std::shared_ptr<Batch> owned;
  {
    const std::lock_guard lock(mutex_);
    const auto queued =
        std::ranges::find_if(background_, [&](const std::shared_ptr<Batch> &each) { return each.get() == &batch; });
    if (queued != background_.end()) {
      owned = *queued;
      background_.erase(queued);
    }
  }
  // A batch no longer queued has no task left to take.
  if (owned) runNow(owned);
  else batch.wait();
}

std::shared_ptr<SsdReaders::Batch> SsdReaders::enqueueNow(size_t count, Task task, bool callerHelps) {
  const std::shared_ptr<Batch> batch(new Batch(count, std::move(task), readers(), {}));
  if (!count) return batch;
  batch->startedNs_.store(AwakeClock::now().time_since_epoch().count(), std::memory_order_relaxed);
  {
    const std::lock_guard lock(mutex_);
    now_.push_back(batch);
    running_->fetch_add(1, std::memory_order_acq_rel);
  }
  const size_t left = batch->left();
  const size_t wakeCount = callerHelps ? (left ? left - 1 : 0) : left;
  if (wakeCount) wakeReaders(wakeCount);
  return batch;
}

void SsdReaders::completeNow(const std::shared_ptr<Batch> &batch, bool callerHelps) {
  if (!batch->count_) return;
  if (callerHelps) work(batch, false);
  batch->wait();
  bool background;
  {
    const std::lock_guard lock(mutex_);
    std::erase(now_, batch);
    running_->fetch_sub(1, std::memory_order_acq_rel);
    background = !background_.empty();
  }
  if (background) wake_.notify_all();
}

void SsdReaders::runStriped(size_t count, const std::function<uint32_t(size_t)> &deviceOf, const Task &task,
                            std::span<uint64_t> deviceElapsedNs) {
  if (!deviceElapsedNs.empty()) std::ranges::fill(deviceElapsedNs, uint64_t{0});
  if (!count) return;
  std::array<std::vector<size_t>, kMaxReaderDevices> buckets;
  uint32_t activeMask = 0;
  uint32_t soleDevice = 0;
  for (size_t i = 0; i < count; ++i) {
    uint32_t d = deviceOf(i);
    if (d >= kMaxReaderDevices) d = 0;
    if (buckets[d].empty()) {
      activeMask |= (1u << d);
      soleDevice = d;
    }
    buckets[d].push_back(i);
  }
  if ((activeMask & (activeMask - 1u)) == 0) {
    SsdReaders &pool = devicePool(soleDevice);
    const auto &indices = buckets[soleDevice];
    auto batch = pool.enqueueNow(indices.size(), [&](size_t k) { task(indices[k]); }, true);
    pool.completeNow(batch, true);
    if (soleDevice < deviceElapsedNs.size()) deviceElapsedNs[soleDevice] = batch->elapsedNanoseconds();
    if (const std::exception_ptr failure = batch->failure()) std::rethrow_exception(failure);
    return;
  }

  std::array<std::shared_ptr<Batch>, kMaxReaderDevices> batches;
  // Wake external USB4/TB4 controller pools first so their tunnel I/O runs concurrently with internal ANS2.
  for (uint32_t d = 1; d < kMaxReaderDevices; ++d) {
    if (buckets[d].empty()) continue;
    const auto &indices = buckets[d];
    batches[d] = devicePool(d).enqueueNow(indices.size(), [&task, &indices](size_t k) { task(indices[k]); }, false);
  }
  std::exception_ptr firstFailure;
  if (!buckets[0].empty()) {
    const auto &indices0 = buckets[0];
    batches[0] = enqueueNow(indices0.size(), [&task, &indices0](size_t k) { task(indices0[k]); }, true);
    completeNow(batches[0], true);
    if (!deviceElapsedNs.empty()) deviceElapsedNs[0] = batches[0]->elapsedNanoseconds();
    firstFailure = batches[0]->failure();
  }
  for (uint32_t d = 1; d < kMaxReaderDevices; ++d) {
    if (!batches[d]) continue;
    devicePool(d).completeNow(batches[d], true);
    if (d < deviceElapsedNs.size()) deviceElapsedNs[d] = batches[d]->elapsedNanoseconds();
    if (!firstFailure) firstFailure = batches[d]->failure();
  }
  if (firstFailure) std::rethrow_exception(firstFailure);
}

void SsdReaders::runNow(const std::shared_ptr<Batch> &batch) {
  batch->startedNs_.store(AwakeClock::now().time_since_epoch().count(), std::memory_order_relaxed);
  {
    const std::lock_guard lock(mutex_);
    now_.push_back(batch);
    running_->fetch_add(1, std::memory_order_acq_rel);
  }
  // This thread takes a task too; a background batch it finishes may have
  // few or none left.
  const size_t left = batch->left();
  wakeReaders(left ? left - 1 : 0);
  work(batch, false);
  batch->wait();
  bool background;
  {
    // Under the lock, so that a reader that passed the background over while
    // this batch ran is woken for it.
    const std::lock_guard lock(mutex_);
    std::erase(now_, batch);
    running_->fetch_sub(1, std::memory_order_acq_rel);
    background = !background_.empty();
  }
  if (background) wake_.notify_all();
}

void SsdReaders::wakeReaders(size_t count) {
  if (count >= threads_.size()) wake_.notify_all();
  else
    for (size_t reader = 0; reader < count; ++reader) wake_.notify_one();
}

void SsdReaders::attempt(Batch &batch, size_t index) {
  std::exception_ptr failure;
  try {
    batch.task_(index);
  } catch (...) {
    batch.retries_.fetch_add(1, std::memory_order_relaxed);
    try {
      batch.task_(index);
    } catch (...) {
      failure = std::current_exception();
    }
  }
  batch.end(index, std::move(failure));
}

void SsdReaders::work(const std::shared_ptr<Batch> &batch, bool background) {
  for (size_t index; !(background && running_->load(std::memory_order_acquire)) && batch->claim(index);)
    attempt(*batch, index);
}

void SsdReaders::readerLoop() {
  // A step waits on their reads.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  std::unique_lock lock(mutex_);
  for (;;) {
    std::shared_ptr<Batch> batch;
    bool background = false;
    wake_.wait(lock, [&] {
      if (stopping_) return true;
      std::erase_if(now_, [](const std::shared_ptr<Batch> &queued) { return queued->exhausted(); });
      if (!now_.empty()) {
        batch = now_.front();
        return true;
      }
      if (running_->load(std::memory_order_acquire)) return false;
      std::erase_if(background_, [](const std::shared_ptr<Batch> &queued) { return queued->exhausted(); });
      const auto open = std::ranges::find_if(
          background_, [](const std::shared_ptr<Batch> &queued) { return queued->working_ < queued->readers_; });
      if (open == background_.end()) return false;
      batch = *open;
      background = true;
      return true;
    });
    if (stopping_) return;
    ++batch->working_;
    lock.unlock();
    work(batch, background);
    lock.lock();
    --batch->working_;
  }
}

} // namespace splash::model
