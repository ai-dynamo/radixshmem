// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// PersistWorker: writes the tree to <dir>/<stem>.ckpt every interval and right after a reset,
// skipping when ShmHeader::mod_count has not moved since the last checkpoint on disk.

#pragma once

#include "checkpoint_file.hpp"
#include "persist_config.hpp"
#include "radix_tree.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace radixshmem::persist {

struct Attempt {
    enum class Outcome : uint8_t {
        SKIPPED,         // mod_count equals the one of the last checkpoint on disk
        WRITTEN,
        EXPORT_FAILED,   // exp.status is NO_MEMORY or BAD_TREE, or the export threw
        WRITE_FAILED,    // io says which operation
        GAVE_UP,         // the read lock was not taken before give_up returned true
    };
    Outcome          outcome = Outcome::SKIPPED;
    CheckpointExport exp;      // when an export ran
    IoResult         io;       // WRITE_FAILED only
    uint64_t         seq = 0;  // WRITTEN only
    uint64_t         nodes = 0, blocks = 0;   // WRITTEN only
};
const char* outcome_name(Attempt::Outcome o);

class PersistWorker {
public:
    static constexpr std::chrono::milliseconds kResetPoll{100};

    // Validates cfg; does not start the thread.
    PersistWorker(RadixShmemTree& tree, WorkerConfig cfg);
    ~PersistWorker();   // stop()
    PersistWorker(const PersistWorker&) = delete;
    PersistWorker& operator=(const PersistWorker&) = delete;

    void start();
    // Joins the thread; an export waiting for the read lock gives up within 100 ms.
    void stop();

    // One checkpoint on the caller's thread, serialized with the worker's. Failures are counted
    // in ShmHeader::persist and logged; GAVE_UP is neither.
    Attempt run_once(const std::function<bool()>& give_up = {});
    // stop(), then run_once() waiting at most `lock_wait` for the read lock; logs the outcome.
    Attempt final_checkpoint(std::chrono::milliseconds lock_wait = std::chrono::seconds(5));

    // mod_count of the last checkpoint this worker put on disk; false before the first.
    bool saved_count(uint64_t* out) const;

private:
    void loop();
    Attempt run_locked(const std::function<bool()>& give_up);
    void count_failure(int err);

    RadixShmemTree& tree_;
    PersistCounters& counters_;
    const WorkerConfig cfg_;
    const std::string  path_;     // <dir>/<stem>.ckpt, for logs

    mutable std::mutex run_mu_;   // one attempt at a time; guards the fields below
    bool     have_saved_ = false;
    uint64_t saved_count_ = 0;
    uint64_t next_seq_;

    std::mutex              stop_mu_;
    std::condition_variable stop_cv_;
    std::atomic<bool>       stop_{false};
    std::thread             thread_;
};

} // namespace radixshmem::persist
