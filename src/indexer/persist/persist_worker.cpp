// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "persist_worker.hpp"
#include "checkpoint_store.hpp"
#include "export.hpp"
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

using Outcome = PersistWorker::Outcome;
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

PersistWorker::PersistWorker(RadixShmemTree& tree, WorkerConfig cfg)
    : tree_(tree),
      counters_(static_cast<ShmHeader*>(tree.shm_base())->persist),
      cfg_(std::move(cfg)),
      path_(ckpt_paths(cfg_.dir, cfg_.stem).ckpt) {
    if (!cfg_.enabled()) throw std::invalid_argument("PersistWorker: persistence is off");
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
        // A reset bypasses the normal interval.
        const uint64_t g = tree_.reset_generation();
        if (g == gen && steady::now() < due) continue;
        gen = g;
        lk.unlock();
        run_once(stopping);
        lk.lock();
        due = steady::now() + interval;
    }
}

Outcome PersistWorker::run_once(const std::function<bool()>& give_up) {
    std::lock_guard<std::mutex> g(run_mu_);
    try {
        return run_locked(give_up);
    } catch (...) {   // protect the worker loop and server destructor
        fprintf(stderr, "[radixshmem] checkpoint %s failed: unexpected exception\n", path_.c_str());
        return Outcome::EXPORT_FAILED;
    }
}

void PersistWorker::count_failure(int err) {
    counters_.failed.fetch_add(1, std::memory_order_relaxed);
    counters_.failed_in_row.fetch_add(1, std::memory_order_relaxed);
    if (err != 0) counters_.last_errno.store(err, std::memory_order_relaxed);
}

Outcome PersistWorker::run_locked(const std::function<bool()>& give_up) {
    const auto* hdr = static_cast<const ShmHeader*>(tree_.shm_base());
    if (saved_count_ == hdr->mod_count.load(std::memory_order_relaxed)) return Outcome::SKIPPED;

    Outcome outcome = Outcome::SKIPPED;
    CheckpointExport exp;
    // Avoid allocations when reporting out-of-memory errors.
    int err = 0;
    char why[512] = "";
    uint64_t nodes = 0, blocks = 0;
    try {
        CheckpointBuilder img(cfg_.geometry.size());
        exp = tree_.export_checkpoint(img, give_up);
        switch (exp.status) {
            case Status::GAVE_UP:
                return Outcome::GAVE_UP;
            case Status::NO_MEMORY:
                err = ENOMEM;
                [[fallthrough]];
            case Status::BAD_TREE:
                outcome = Outcome::EXPORT_FAILED;
                snprintf(why, sizeof(why), "export: %s", exp.reason.c_str());
                break;
            case Status::OK:
                // A no-op eviction may have rolled back mod_count.
                if (saved_count_ == exp.mod_count) return Outcome::SKIPPED;
                const std::string id =
                    cfg_.index_uuid + "." + std::to_string(exp.reset_generation);
                img.complete(CkptMeta{cfg_.geometry, id, wall_ms(), next_seq_});
                const IoResult io = write_checkpoint(cfg_.dir, cfg_.stem, img.data(), img.size());
                if (io.ok()) {
                    outcome = Outcome::WRITTEN;
                    nodes = img.node_count();
                    blocks = img.block_count();
                } else {
                    outcome = Outcome::WRITE_FAILED;
                    err = io.err;
                    snprintf(why, sizeof(why), "%s: %s", io_operation_name(io.failed),
                             strerror(err));
                }
                break;
        }
    } catch (const std::bad_alloc&) {
        outcome = Outcome::EXPORT_FAILED;
        err = ENOMEM;
        snprintf(why, sizeof(why), "out of memory");
    } catch (const std::system_error& e) {
        outcome = Outcome::EXPORT_FAILED;
        err = e.code().value();
        snprintf(why, sizeof(why), "%s", e.what());
    } catch (const std::exception& e) {
        outcome = Outcome::EXPORT_FAILED;
        snprintf(why, sizeof(why), "%s", e.what());
    }

    if (outcome != Outcome::WRITTEN) {
        count_failure(err);
        fprintf(stderr, "[radixshmem] checkpoint %s failed (%llu in a row): %s\n", path_.c_str(),
                (unsigned long long)counters_.failed_in_row.load(std::memory_order_relaxed), why);
        fp::hit(fp::AFTER_FAILURE);
        return outcome;
    }
    // Update only on success to allow retries.
    saved_count_ = exp.mod_count;
    const uint64_t seq = next_seq_++;
    const uint64_t streak = counters_.failed_in_row.exchange(0, std::memory_order_relaxed);
    const uint64_t n = counters_.written.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || streak != 0)
        fprintf(stderr, "[radixshmem] checkpoint %s written: %llu nodes, %llu blocks, seq %llu\n",
                path_.c_str(), (unsigned long long)nodes, (unsigned long long)blocks,
                (unsigned long long)seq);
    return outcome;
}

Outcome PersistWorker::final_checkpoint(std::chrono::milliseconds lock_wait) {
    stop();
    const auto until = steady::now() + lock_wait;
    const Outcome outcome = run_once([until] { return steady::now() >= until; });
    if (outcome == Outcome::GAVE_UP)
        fprintf(stderr, "[radixshmem] final checkpoint %s timed out waiting %lld ms for the read lock\n",
                path_.c_str(), (long long)lock_wait.count());
    return outcome;
}

} // namespace radixshmem::persist
