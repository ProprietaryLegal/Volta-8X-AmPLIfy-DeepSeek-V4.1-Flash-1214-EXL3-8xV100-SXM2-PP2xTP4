// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// How long the reader sleeps when nobody asks. A decode round waits for its rows, so its reader looks again after 5 us, which costs
// 44 % of a core. A second reader for long prompt chunks (v41bt23_engram.so) is built with 200000: chunks ask some 40 ms ahead.
#ifndef V41_ENGRAM_IDLE_NS
#define V41_ENGRAM_IDLE_NS 5000
#endif
#ifndef MADV_POPULATE_READ  // Linux 5.14
#define MADV_POPULATE_READ 22
#endif

namespace v41lk23 {

struct EngramTable {
  int fd;
  uint64_t offset, rows;
};

// The same shared-memory protocol as csrc/gguf_shared_engram.h (rank requests,
// ready and failed words, statistics), with another way of reading:
//   - a short request (a decode round: 144 rows a table) is read by the
//     coordinator itself. No thread is woken for it. Rows that are not in the
//     page cache are left to the pool.
//   - a long request goes to the pool and is ready when its rows are read. A
//     helper that wakes late finds nothing to do and nobody waits for it.
// The first reader waits for all of its 64 threads to wake and sign off on
// every request; on a loaded host the last one can take milliseconds.
//
// VLLM_V41_ENGRAM_MAPPED (map_tables): the tables lie in this process's address
// space, and a row is a copy instead of a call into the kernel. 144 rows of the
// 110 GB took 19 us that way and 260 us the other (12-core host at load 105).
// A thread of its own enters the pages into the page table, 216 MB
// of it, while rows are read as before. It never brings a table in from the
// disk: a page that is not in memory ends the attempt, and the calls stay.
// A mapped page that is thrown out later is read again when it is touched; one
// that can no longer be read ends the process (SIGBUS).
class QuickEngramReader {
 public:
  static constexpr uint64_t kChannels = 2, kRanks = 4, kHeader = 8;
  static constexpr uint64_t kShort = 1024;
  static constexpr size_t kBatch = 128;  // mapped rows asked for together
  enum Mapping : int { kNone, kFilling, kWhole, kRefused };

  static uint64_t rank_words(uint64_t maximum) { return maximum + 8; }
  static uint64_t channel_words(uint64_t maximum) {
    return kHeader + kRanks * rank_words(maximum);
  }
  static uint64_t control_words(uint64_t maximum) {
    return kChannels * channel_words(maximum);
  }

  QuickEngramReader(uint8_t* data, uint64_t bytes, uint64_t* control,
                    uint64_t maximum, uint64_t row_bytes,
                    std::vector<EngramTable> tables, uint64_t timeout_ns,
                    size_t helpers = 64)
      : data_(data),
        control_(control),
        maximum_(maximum),
        row_bytes_(row_bytes),
        timeout_(timeout_ns),
        tables_(std::move(tables)) {
    if (!data || !control || reinterpret_cast<uintptr_t>(control) % 64 ||
        !maximum || maximum > 16384 * 24 || row_bytes != 144 ||
        tables_.size() != kChannels || !timeout_ || !helpers ||
        bytes < kChannels * maximum * row_bytes)
      throw std::invalid_argument("invalid shared Engram geometry");
    try {
      for (const auto& table : tables_) {
        struct stat info{};
        if (table.fd < 0 || !table.rows || fstat(table.fd, &info) ||
            info.st_size < 0 || table.offset > uint64_t(info.st_size) ||
            table.rows > (uint64_t(info.st_size) - table.offset) / row_bytes)
          throw std::invalid_argument("shared Engram table exceeds its file");
        const int fd = fcntl(table.fd, F_DUPFD_CLOEXEC, 0);
        if (fd < 0)
          throw std::runtime_error("cannot duplicate Engram source fd");
        fds_.push_back(fd);
        // Decide here, not in the first round, whether this file system can
        // say "not in memory" instead of blocking.
        uint8_t row[144];
        if (cached(fd, row, table.offset) < 0)
          throw std::runtime_error(
              "the Engram file system does not take RWF_NOWAIT reads");
      }
      std::fill_n(control_, control_words(maximum), 0);
      unique_.reserve(maximum);
      for (size_t i = 0; i < helpers; ++i)
        helpers_.emplace_back([this] { help(); });
      coordinator_ = std::thread([this] { run(); });
    } catch (...) {
      stop_helpers();
      for (int fd : fds_) close(fd);
      throw;
    }
  }

  ~QuickEngramReader() {
    stop();
    if (filler_.joinable()) filler_.join();
    for (const auto& view : views_) munmap(view.base, view.bytes);
    for (int fd : fds_) close(fd);
  }

  // Once, by the thread that made the reader. Requests may come meanwhile.
  void map_tables() {
    if (mapping_.load() != kNone)
      throw std::runtime_error("the Engram tables are mapped already");
    const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
    for (size_t c = 0; c < kChannels; ++c) {
      struct stat info{};
      // To anybody else mincore() says that every page is in memory.
      if (fstat(fds_[c], &info) || info.st_uid != geteuid())
        throw std::runtime_error("the Engram table is another user's file");
      const uint64_t before = tables_[c].offset % page;
      const size_t bytes = before + tables_[c].rows * row_bytes_;
      void* at = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fds_[c],
                      off_t(tables_[c].offset - before));
      if (at == MAP_FAILED)
        throw std::runtime_error("the Engram table cannot be mapped");
      views_.push_back({static_cast<uint8_t*>(at), bytes, before});
    }
    mapping_.store(kFilling);
    filler_ = std::thread([this] { fill(); });
  }
  int mapping() const { return mapping_.load(std::memory_order_acquire); }

  void stop() {
    stopped_.store(true, std::memory_order_release);
    if (coordinator_.joinable()) coordinator_.join();
    stop_helpers();
    for (size_t c = 0; c < kChannels; ++c) store(header(c) + 1, 1);
  }

  std::string error() {
    std::lock_guard<std::mutex> guard(error_mutex_);
    return error_;
  }

  // Requests read by the coordinator alone, requests given to the pool, and
  // rows of short requests that were not in memory.
  std::array<uint64_t, 3> counts() const {
    return {short_.load(), pooled_.load(), cold_.load()};
  }

  // VLLM_V41_FOUR_ALIKE (diagnosis). From here on, when the four cards ask for
  // as many rows but not the same ones, all four get card 0's and the reader
  // keeps the control words as they were at the first such request.
  void go_on() { go_on_.store(true, std::memory_order_release); }

  // How often that has happened, and the words kept (`words` of them at most).
  uint64_t differed(uint64_t* out, uint64_t words) {
    std::lock_guard<std::mutex> guard(error_mutex_);
    std::copy_n(first_.begin(), std::min<uint64_t>(words, first_.size()), out);
    return differed_;
  }

 private:
  struct Row {
    uint64_t id, output;
    bool operator<(const Row& o) const {
      return id != o.id ? id < o.id : output < o.output;
    }
  };
  struct View {
    uint8_t* base;
    size_t bytes;
    uint64_t before;  // from the page's start to the table's
  };
  struct Task {
    const uint8_t* mapped;  // the table's first row, or null
    int fd;
    uint64_t offset;
    uint8_t* raw;
    std::vector<Row> rows;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<bool> failed{false};
  };

  static uint64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  static uint64_t load(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
  }
  static void store(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
  }
  static void nap(long ns) {
    const timespec t{0, ns};
    nanosleep(&t, nullptr);
  }
  uint64_t* header(size_t c) { return control_ + c * channel_words(maximum_); }
  uint64_t* rank(size_t c, size_t r) {
    return header(c) + kHeader + r * rank_words(maximum_);
  }
  void check(uint64_t begin) {
    if (stopped_.load(std::memory_order_acquire))
      throw std::runtime_error("shared Engram reader stopped during request");
    if (now() - begin >= timeout_)
      throw std::runtime_error("shared Engram request timed out");
  }

  // 1: the row is copied; 0: not whole (part of it is not in memory, or the
  // file ends: the pool's plain read tells which); -1: an error.
  static int cached(int fd, uint8_t* target, uint64_t offset) {
    iovec part{target, 144};
    const auto got = preadv2(fd, &part, 1, off_t(offset), RWF_NOWAIT);
    if (got == 144) return 1;
    return got >= 0 || errno == EAGAIN ? 0 : -1;
  }

  void fill() {
    const size_t page = size_t(sysconf(_SC_PAGESIZE)), slice = 16384 * page;
    std::vector<unsigned char> there(16384);
    for (const auto& view : views_) {
      for (size_t at = 0; at < view.bytes; at += slice) {
        if (stopped_.load(std::memory_order_acquire)) return;
        const size_t n = std::min(slice, view.bytes - at);
        const auto last = there.begin() + (n + page - 1) / page;
        if (mincore(view.base + at, n, there.data()) ||
            std::any_of(there.begin(), last, [](auto b) { return !(b & 1); }) ||
            madvise(view.base + at, n, MADV_POPULATE_READ)) {
          mapping_.store(kRefused, std::memory_order_release);
          return;
        }
      }
    }
    mapping_.store(kWhole, std::memory_order_release);
  }

  const uint8_t* mapped(size_t channel) const {
    if (mapping() != kWhole) return nullptr;
    return views_[channel].base + views_[channel].before;
  }

  // A random row misses every cache and the TLB, so the lines of a batch are
  // asked for before the first one is copied.
  void copy(const uint8_t* table, const Row* rows, size_t count,
            uint8_t* raw) const {
    for (size_t first = 0; first < count; first += kBatch) {
      const size_t last = std::min(count, first + kBatch);
      for (size_t i = first; i < last; ++i) {
        const auto* p = table + rows[i].id * row_bytes_;
        for (size_t line : {size_t(0), size_t(64), size_t(128), size_t(143)})
          __builtin_prefetch(p + line);
      }
      for (size_t i = first; i < last; ++i)
        std::memcpy(raw + rows[i].output * row_bytes_,
                    table + rows[i].id * row_bytes_, row_bytes_);
    }
  }

  static uint64_t faults() {
    rusage used{};
    getrusage(RUSAGE_THREAD, &used);
    return uint64_t(used.ru_majflt);
  }

  // Take rows until none is left. Every claimed row is counted, read or not,
  // so the coordinator's wait always ends.
  void work(Task& task) {
    while (task.mapped) {
      const size_t i = task.next.fetch_add(kBatch, std::memory_order_relaxed);
      if (i >= task.rows.size()) return;
      const size_t n = std::min(kBatch, task.rows.size() - i);
      copy(task.mapped, &task.rows[i], n, task.raw);
      task.done.fetch_add(n, std::memory_order_release);
    }
    for (;;) {
      const size_t i = task.next.fetch_add(1, std::memory_order_relaxed);
      if (i >= task.rows.size()) return;
      if (!task.failed.load(std::memory_order_relaxed)) {
        const Row row = task.rows[i];
        auto* target = task.raw + row.output * row_bytes_;
        uint64_t offset = task.offset + row.id * row_bytes_, left = row_bytes_;
        while (left) {
          const auto got = pread(task.fd, target, left, off_t(offset));
          if (got <= 0) {
            task.failed.store(true, std::memory_order_relaxed);
            break;
          }
          left -= uint64_t(got);
          offset += uint64_t(got);
          target += got;
        }
      }
      task.done.fetch_add(1, std::memory_order_release);
    }
  }

  void help() {
    uint64_t seen = 0;
    for (;;) {
      std::shared_ptr<Task> task;
      {
        std::unique_lock<std::mutex> guard(pool_mutex_);
        pool_ready_.wait(guard,
                         [&] { return pool_stopped_ || generation_ != seen; });
        if (pool_stopped_) return;
        seen = generation_;
        task = task_;
      }
      if (task) work(*task);
    }
  }

  void stop_helpers() {
    {
      std::lock_guard<std::mutex> guard(pool_mutex_);
      pool_stopped_ = true;
    }
    pool_ready_.notify_all();
    for (auto& helper : helpers_)
      if (helper.joinable()) helper.join();
  }

  void pool(size_t channel, std::vector<Row> rows, uint64_t begin) {
    auto task = std::make_shared<Task>();
    task->mapped = mapped(channel);
    task->fd = fds_[channel];
    task->offset = tables_[channel].offset;
    task->raw = data_ + channel * maximum_ * row_bytes_;
    task->rows = std::move(rows);
    {
      std::lock_guard<std::mutex> guard(pool_mutex_);
      task_ = task;
      ++generation_;
    }
    pool_ready_.notify_all();
    work(*task);
    // Rows still in a helper's hands. The buffer may not be published, and the
    // reader may not be torn down, before they are written.
    while (task->done.load(std::memory_order_acquire) != task->rows.size())
      nap(2000);
    {
      std::lock_guard<std::mutex> guard(pool_mutex_);
      task_.reset();
    }
    if (task->failed.load(std::memory_order_relaxed))
      throw std::runtime_error("shared Engram source returned a short read");
    check(begin);
  }

  void read_rows(size_t channel, uint64_t count, uint64_t begin) {
    auto* raw = data_ + channel * maximum_ * row_bytes_;
    const auto* ids = rank(channel, 0) + 8;
    const auto& table = tables_[channel];
    ordered_.resize(count);
    for (uint64_t i = 0; i < count; ++i) {
      if (ids[i] >= table.rows)
        throw std::runtime_error("shared Engram row id outside table");
      ordered_[i] = {ids[i], i};
    }
    std::sort(ordered_.begin(), ordered_.end());
    unique_.clear();
    for (uint64_t i = 0; i < count; ++i)
      if (!i || ordered_[i].id != ordered_[i - 1].id)
        unique_.push_back(ordered_[i]);
    const auto* there = mapped(channel);
    if (count <= kShort && there) {
      const uint64_t before = faults();
      copy(there, unique_.data(), unique_.size(), raw);
      cold_.fetch_add(faults() - before, std::memory_order_relaxed);
      short_.fetch_add(1, std::memory_order_relaxed);
    } else if (count <= kShort) {
      std::vector<Row> cold;
      for (const Row row : unique_) {
        const int got = cached(fds_[channel], raw + row.output * row_bytes_,
                               table.offset + row.id * row_bytes_);
        if (got < 0)
          throw std::runtime_error("shared Engram source returned an error");
        if (!got) cold.push_back(row);
      }
      if (!cold.empty()) {
        cold_.fetch_add(cold.size(), std::memory_order_relaxed);
        pool(channel, std::move(cold), begin);
      }
      short_.fetch_add(1, std::memory_order_relaxed);
    } else {
      pool(channel, unique_, begin);
      pooled_.fetch_add(1, std::memory_order_relaxed);
    }
    for (uint64_t i = 1, first = 0; i < count; ++i) {
      if (ordered_[i].id != ordered_[first].id)
        first = i;
      else
        std::memcpy(raw + ordered_[i].output * row_bytes_,
                    raw + ordered_[first].output * row_bytes_, row_bytes_);
    }
    auto* h = header(channel);
    h[2] = unique_.size();
    h[3] = unique_.size() * row_bytes_;
    h[4] = now() - begin;
    h[5] = count;
  }

  void run() {
    // The default slack lets the kernel deliver a 5 us sleep 50 us late.
    prctl(PR_SET_TIMERSLACK, 1UL);
    std::array<uint64_t, kChannels> sequence{1, 1}, started{0, 0};
    try {
      while (!stopped_.load(std::memory_order_acquire)) {
        bool worked = false;
        for (size_t c = 0; c < kChannels; ++c) {
          bool all = true, consumed = true;
          for (size_t r = 0; r < kRanks; ++r) {
            auto* request = rank(c, r);
            const auto tag = load(request);
            if (tag > sequence[c])
              throw std::runtime_error("shared Engram sequence skipped");
            if (tag == sequence[c] && !started[c]) started[c] = now();
            all &= tag == sequence[c];
            consumed &= load(request + 1) == sequence[c] - 1;
          }
          if (!started[c]) continue;
          check(started[c]);
          if (!all || !consumed) continue;
          const auto count = rank(c, 0)[2];
          if (!count || count > maximum_)
            throw std::runtime_error("invalid shared Engram row count");
          bool same = true;
          for (size_t r = 1; r < kRanks; ++r) {
            const bool alike = std::equal(
                rank(c, 0) + 8, rank(c, 0) + 8 + count, rank(c, r) + 8);
            same &= alike;
            if (rank(c, r)[2] != count ||
                (!alike && !go_on_.load(std::memory_order_acquire)))
              throw std::runtime_error(
                  "shared Engram ranks requested different rows");
          }
          if (!same) {
            std::lock_guard<std::mutex> guard(error_mutex_);
            if (!differed_++)
              first_.assign(control_,
                            control_ + kChannels * channel_words(maximum_));
          }
          read_rows(c, count, started[c]);
          store(header(c), sequence[c]);
          ++sequence[c];
          started[c] = 0;
          worked = true;
        }
        if (!worked) nap(V41_ENGRAM_IDLE_NS);
      }
    } catch (const std::exception& e) {
      {
        std::lock_guard<std::mutex> guard(error_mutex_);
        error_ = e.what();
      }
      for (size_t c = 0; c < kChannels; ++c) store(header(c) + 1, 1);
    }
  }

  uint8_t* data_;
  uint64_t* control_;
  uint64_t maximum_, row_bytes_, timeout_;
  std::vector<EngramTable> tables_;
  std::vector<int> fds_;
  std::vector<View> views_;  // complete before the filler starts
  std::atomic<int> mapping_{kNone};
  std::thread filler_;
  std::vector<Row> ordered_, unique_;
  std::atomic<bool> stopped_{false};
  std::atomic<uint64_t> short_{0}, pooled_{0}, cold_{0};
  std::thread coordinator_;
  std::vector<std::thread> helpers_;
  std::mutex pool_mutex_;
  std::condition_variable pool_ready_;
  std::shared_ptr<Task> task_;
  uint64_t generation_ = 0;
  bool pool_stopped_ = false;
  std::mutex error_mutex_;
  std::string error_;
  std::atomic<bool> go_on_{false};
  uint64_t differed_ = 0;        // under error_mutex_
  std::vector<uint64_t> first_;  // under error_mutex_
};
}  // namespace v41lk23
