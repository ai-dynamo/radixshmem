// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checkpoint the tree periodically and after reset if it changed.

#pragma once

#include "checkpoint_store.hpp"
#include "export.hpp"
#include "radix_tree.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace radixshmem::persist {

inline constexpr uint64_t MAX_INTERVAL_MS = 365ull * 24 * 3600 * 1000;

struct WorkerConfig {
    std::string dir;                    // empty disables persistence
    std::string stem;                   // <dir>/<stem>.ckpt
    uint64_t    interval_ms = 60'000;
    std::string geometry;               // opaque JSON
    std::string index_id;
    uint64_t    first_seq = 1;
    bool        append_reset_generation = false;   // for server UUIDs

    bool enabled() const { return !dir.empty(); }
};

// Disabled configs skip validation.
void validate(const WorkerConfig& cfg);

struct Attempt {
    enum class Outcome : uint8_t {
        SKIPPED,         // unchanged mod_count
        WRITTEN,
        EXPORT_FAILED,
        WRITE_FAILED,
        GAVE_UP,         // cancelled while waiting for the read lock
    };
    Outcome          outcome = Outcome::SKIPPED;
    CheckpointExport exp;
    IoResult         io;       // failed write operation
    uint64_t         seq = 0;
    uint64_t         nodes = 0, blocks = 0;
};

class PersistWorker {
public:
    static constexpr std::chrono::milliseconds kResetPoll{100};

    PersistWorker(RadixShmemTree& tree, WorkerConfig cfg);
    ~PersistWorker();
    PersistWorker(const PersistWorker&) = delete;
    PersistWorker& operator=(const PersistWorker&) = delete;

    void start();
    // Join the worker. Lock waits check for cancellation every 100 ms.
    void stop();

    // Serialize with the worker. GAVE_UP does not count as a failure.
    Attempt run_once(const std::function<bool()>& give_up = {});
    // Stop first. The timeout applies only to acquiring the read lock.
    Attempt final_checkpoint(std::chrono::milliseconds lock_wait = std::chrono::seconds(5));

    // Last saved mod_count, or false before the first checkpoint.
    bool saved_count(uint64_t* out) const;

private:
    void loop();
    Attempt run_locked(const std::function<bool()>& give_up);
    void count_failure(int err);

    RadixShmemTree& tree_;
    PersistCounters& counters_;
    const WorkerConfig cfg_;
    const std::string  path_;

    mutable std::mutex run_mu_;   // guards saved_count_ and next_seq_
    std::optional<uint64_t> saved_count_;
    uint64_t next_seq_;

    std::mutex              stop_mu_;
    std::condition_variable stop_cv_;
    std::atomic<bool>       stop_{false};
    std::thread             thread_;
};

} // namespace radixshmem::persist
