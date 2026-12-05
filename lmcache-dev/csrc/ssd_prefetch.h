// SPDX-License-Identifier: Apache-2.0
// KVPilot CachedAttention baseline: SSD -> DRAM prefetch of the values a
// queued request will load (lmcache/v1/kvpilot_cachedattention.py).
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Reads values out of Mooncake bucket files on local SSD straight into host
// buffers (the DRAM replicas a PutStart allocated). O_DIRECT like the
// layerwise loader: through the page cache, the host's memory would serve a
// value read before. A value starts anywhere in its file, so each read takes
// the 4 KiB-aligned range around it into the thread's bounce buffer and
// copies the value out. read() blocks until every value is in place.
class SsdPrefetchReader {
 public:
  explicit SsdPrefetchReader(int64_t num_threads)
      : num_threads_(std::max<int64_t>(1, num_threads)) {}
  ~SsdPrefetchReader() {
    for (char* b : bufs_) std::free(b);
    for (auto& [_, fd] : fds_) close(fd);
  }
  SsdPrefetchReader(const SsdPrefetchReader&) = delete;
  SsdPrefetchReader& operator=(const SsdPrefetchReader&) = delete;

  // Value i: `size` bytes at byte offsets[i] of paths[file_idx[i]], copied
  // to host address dsts[i]. Throws std::runtime_error when a file cannot be
  // opened or a read fails.
  void read(const std::vector<std::string>& paths,
            const std::vector<int32_t>& file_idx,
            const std::vector<int64_t>& offsets,
            const std::vector<int64_t>& dsts, const int64_t size) {
    const size_t n = file_idx.size();
    if (offsets.size() != n || dsts.size() != n || size <= 0) {
      throw std::invalid_argument("SsdPrefetchReader: plan does not match");
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (fds_.size() > kMaxCachedFds) {
      for (auto& [_, fd] : fds_) close(fd);
      fds_.clear();
    }
    std::vector<int> fds(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
      fds[i] = open_cached(paths[i]);
      if (fds[i] < 0) {
        throw std::runtime_error("SsdPrefetchReader: open " + paths[i] + ": " +
                                 std::strerror(errno));
      }
    }
    const int64_t threads = std::min<int64_t>(num_threads_, n);
    // An unaligned value spans at most one page more than its aligned size.
    const int64_t buf_bytes = align_up(size) + kAlign;
    if (buf_bytes > buf_bytes_ || static_cast<int64_t>(bufs_.size()) < threads) {
      for (char* b : bufs_) std::free(b);
      bufs_.assign(threads, nullptr);
      buf_bytes_ = buf_bytes;
      for (char*& b : bufs_) {
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, buf_bytes_) != 0) {
          throw std::runtime_error("SsdPrefetchReader: posix_memalign failed");
        }
        b = static_cast<char*>(p);
      }
    }
    std::atomic<size_t> next{0};
    std::vector<std::string> errs(threads);
    std::vector<std::thread> pool;
    for (int64_t t = 0; t < threads; ++t) {
      pool.emplace_back([&, t] {
        char* buf = bufs_[t];
        for (size_t i; (i = next.fetch_add(1)) < n;) {
          const int32_t f = file_idx[i];
          if (f < 0 || f >= static_cast<int32_t>(fds.size())) {
            errs[t] = "bad file index";
            return;
          }
          const int64_t off = offsets[i];
          const int64_t at = align_down(off);
          const int64_t need = off - at + size;
          const int64_t len = align_up(need);
          // A read may come back short only at the end of the file, where
          // the value must still be whole.
          int64_t got = 0;
          while (got < need) {
            const ssize_t r = pread(fds[f], buf + got, len - got, at + got);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) {
              errs[t] = std::strerror(errno);
              return;
            }
            if (r == 0) {
              errs[t] = "unexpected end of file";
              return;
            }
            got += r;
            if (got < need && got % kAlign != 0) {
              errs[t] = "short read";
              return;
            }
          }
          std::memcpy(reinterpret_cast<char*>(dsts[i]), buf + (off - at), size);
        }
      });
    }
    for (auto& th : pool) th.join();
    for (const auto& e : errs) {
      if (!e.empty()) throw std::runtime_error("SsdPrefetchReader: read failed: " + e);
    }
  }

 private:
  static constexpr int64_t kAlign = 4096;
  // Bucket ids never repeat; past this many files the cache is dropped.
  static constexpr size_t kMaxCachedFds = 16384;
  static int64_t align_down(int64_t x) { return x & ~(kAlign - 1); }
  static int64_t align_up(int64_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }

  int open_cached(const std::string& path) {
    auto it = fds_.find(path);
    if (it != fds_.end()) return it->second;
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) fds_.emplace(path, fd);
    return fd;
  }

  const int64_t num_threads_;
  std::mutex mu_;
  std::unordered_map<std::string, int> fds_;
  std::vector<char*> bufs_;  // one bounce buffer per thread, 4 KiB aligned
  int64_t buf_bytes_ = 0;
};
