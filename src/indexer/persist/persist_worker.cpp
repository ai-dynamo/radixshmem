// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "persist_worker.hpp"
#include "failpoint.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace radixshmem::persist {

using Outcome = Attempt::Outcome;
using Status = CheckpointExport::Status;
using steady = std::chrono::steady_clock;

namespace {

uint64_t wall_ms() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace

void validate(const WorkerConfig& c) {
    if (!c.enabled()) return;
    if (c.stem.empty() || c.stem.find('/') != std::string::npos ||
        c.stem.find('\0') != std::string::npos || c.stem == "." || c.stem == "..")
        throw std::invalid_argument("persist: stem must be a file name, got '" + c.stem + "'");
    if (c.interval_ms == 0 || c.interval_ms > MAX_INTERVAL_MS)
        throw std::invalid_argument("persist: interval_ms must be in [1, " +
                                    std::to_string(MAX_INTERVAL_MS) + "], got " +
                                    std::to_string(c.interval_ms));
    if (c.geometry.size() > CKPT_MAX_GEOMETRY)
        throw std::invalid_argument("persist: geometry is longer than " +
                                    std::to_string(CKPT_MAX_GEOMETRY) + " bytes");
}

const char* outcome_name(Outcome o) {
    switch (o) {
        case Outcome::SKIPPED:       return "skipped";
        case Outcome::WRITTEN:       return "written";
        case Outcome::EXPORT_FAILED: return "export_failed";
        case Outcome::WRITE_FAILED:  return "write_failed";
        case Outcome::GAVE_UP:       return "gave_up";
    }
    return "?";
}

PersistWorker::PersistWorker(RadixShmemTree& tree, WorkerConfig cfg)
    : tree_(tree),
      counters_(static_cast<ShmHeader*>(tree.shm_base())->persist),
      cfg_(std::move(cfg)),
      path_(ckpt_paths(cfg_.dir, cfg_.stem).ckpt),
      next_seq_(cfg_.first_seq) {
    if (!cfg_.enabled()) throw std::invalid_argument("PersistWorker: persistence is off");
    validate(cfg_);
}

PersistWorker::~PersistWorker() { stop(); }

void PersistWorker::start() {
    if (thread_.joinable()) return;
    stop_.store(false, std::memory_order_relaxed);
    thread_ = std::thread(&PersistWorker::loop, this);
}

void PersistWorker::stop() {
    {
        std::lock_guard<std::mutex> g(stop_mu_);
        stop_.store(true, std::memory_order_relaxed);
    }
    stop_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void PersistWorker::loop() {
    const auto interval = std::chrono::milliseconds(cfg_.interval_ms);
    const auto stopping = [this] { return stop_.load(std::memory_order_relaxed); };
    uint64_t gen = tree_.reset_generation();
    auto due = steady::now() + interval;
    std::unique_lock<std::mutex> lk(stop_mu_);
    while (!stopping()) {
        stop_cv_.wait_until(lk, std::min(steady::now() + kResetPoll, due), stopping);
        if (stopping()) break;
        // Read without the lock: a reset checkpoints the empty tree at once.
        const uint64_t g = tree_.reset_generation();
        if (g == gen && steady::now() < due) continue;
        gen = g;
        lk.unlock();
        run_once(stopping);
        lk.lock();
        due = steady::now() + interval;
    }
}

Attempt PersistWorker::run_once(const std::function<bool()>& give_up) {
    std::lock_guard<std::mutex> g(run_mu_);
    try {
        return run_locked(give_up);
    } catch (...) {   // the loop and ~RadixServer must not see an exception
        fprintf(stderr, "[radixshmem] checkpoint %s failed: unexpected exception\n", path_.c_str());
        Attempt a;
        a.outcome = Outcome::EXPORT_FAILED;
        return a;
    }
}

void PersistWorker::count_failure(int err) {
    counters_.failed.fetch_add(1, std::memory_order_relaxed);
    counters_.failed_in_row.fetch_add(1, std::memory_order_relaxed);
    if (err != 0) counters_.last_errno.store(err, std::memory_order_relaxed);
}

Attempt PersistWorker::run_locked(const std::function<bool()>& give_up) {
    Attempt a;
    const auto* hdr = static_cast<const ShmHeader*>(tree_.shm_base());
    if (have_saved_ && hdr->mod_count.load(std::memory_order_relaxed) == saved_count_) return a;

    // Fixed buffers: the failure path must not allocate, since it also handles out of memory.
    int err = 0;
    char why[512] = "";
    try {
        CheckpointImage img(cfg_.geometry.size());
        a.exp = tree_.export_checkpoint(img, give_up);
        switch (a.exp.status) {
            case Status::GAVE_UP:
                a.outcome = Outcome::GAVE_UP;
                return a;
            case Status::NO_MEMORY:
                err = ENOMEM;
                [[fallthrough]];
            case Status::BAD_TREE:
                a.outcome = Outcome::EXPORT_FAILED;
                snprintf(why, sizeof(why), "export: %s", a.exp.reason.c_str());
                break;
            case Status::OK:
                // Unchanged under the lock: an evictor round that evicted nothing was in flight.
                if (have_saved_ && a.exp.mod_count == saved_count_) return a;
                std::string id = cfg_.index_id;
                if (cfg_.append_reset_generation) id += "." + std::to_string(a.exp.reset_generation);
                img.finish(CkptMeta{cfg_.geometry, id, wall_ms(), next_seq_});
                a.io = write_checkpoint(cfg_.dir, cfg_.stem, img.data(), img.size());
                if (a.io.ok()) {
                    a.outcome = Outcome::WRITTEN;
                    a.nodes = img.node_count();
                    a.blocks = img.block_count();
                } else {
                    a.outcome = Outcome::WRITE_FAILED;
                    err = a.io.err;
                    snprintf(why, sizeof(why), "%s: %s", io_operation_name(a.io.failed),
                             strerror(err));
                }
                break;
        }
    } catch (const std::bad_alloc&) {
        a.outcome = Outcome::EXPORT_FAILED;
        a.exp.status = Status::NO_MEMORY;
        err = ENOMEM;
        snprintf(why, sizeof(why), "out of memory");
    } catch (const std::system_error& e) {
        a.outcome = Outcome::EXPORT_FAILED;
        err = e.code().value();
        snprintf(why, sizeof(why), "%s", e.what());
    } catch (const std::exception& e) {
        a.outcome = Outcome::EXPORT_FAILED;
        snprintf(why, sizeof(why), "%s", e.what());
    }

    if (a.outcome != Outcome::WRITTEN) {
        count_failure(err);
        fprintf(stderr, "[radixshmem] checkpoint %s failed (%llu in a row): %s\n", path_.c_str(),
                (unsigned long long)counters_.failed_in_row.load(std::memory_order_relaxed), why);
        fp::hit(fp::AFTER_FAILURE);
        return a;
    }
    // Only now: a failed write must not make the next period skip.
    have_saved_ = true;
    saved_count_ = a.exp.mod_count;
    a.seq = next_seq_++;
    const uint64_t streak = counters_.failed_in_row.exchange(0, std::memory_order_relaxed);
    const uint64_t n = counters_.written.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || streak != 0) {
        char after[48] = "";
        if (streak != 0)
            snprintf(after, sizeof(after), ", after %llu failures", (unsigned long long)streak);
        fprintf(stderr, "[radixshmem] checkpoint %s written: %llu nodes, %llu blocks, seq %llu%s\n",
                path_.c_str(), (unsigned long long)a.nodes, (unsigned long long)a.blocks,
                (unsigned long long)a.seq, after);
    }
    return a;
}

Attempt PersistWorker::final_checkpoint(std::chrono::milliseconds lock_wait) {
    stop();
    const auto until = steady::now() + lock_wait;
    const Attempt a = run_once([until] { return steady::now() >= until; });
    const char* path = path_.c_str();
    switch (a.outcome) {
        case Outcome::WRITTEN:
            fprintf(stderr, "[radixshmem] final checkpoint %s: %llu nodes, %llu blocks, seq %llu\n",
                    path, (unsigned long long)a.nodes, (unsigned long long)a.blocks,
                    (unsigned long long)a.seq);
            break;
        case Outcome::SKIPPED:
            fprintf(stderr, "[radixshmem] final checkpoint %s: no change since the last one\n", path);
            break;
        case Outcome::GAVE_UP:
            fprintf(stderr,
                    "[radixshmem] final checkpoint %s skipped: the read lock was not free within "
                    "%lld ms\n",
                    path, (long long)lock_wait.count());
            break;
        case Outcome::EXPORT_FAILED:
        case Outcome::WRITE_FAILED:
            fprintf(stderr, "[radixshmem] final checkpoint %s failed; see above\n", path);
            break;
    }
    return a;
}

bool PersistWorker::saved_count(uint64_t* out) const {
    std::lock_guard<std::mutex> g(run_mu_);
    if (have_saved_ && out != nullptr) *out = saved_count_;
    return have_saved_;
}

} // namespace radixshmem::persist
