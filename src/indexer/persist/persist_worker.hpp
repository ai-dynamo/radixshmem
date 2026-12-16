// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checkpoint the tree periodically and after reset if it changed.

#pragma once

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
    std::string index_uuid;             // header index_id is <index_uuid>.<reset generation>

    bool enabled() const { return !dir.empty(); }
};

// Disabled configs skip validation.
void validate(const WorkerConfig& cfg);

class PersistWorker {
public:
    static constexpr std::chrono::milliseconds kResetPoll{100};

    enum class Outcome : uint8_t {
        SKIPPED,         // unchanged mod_count
        WRITTEN,
        EXPORT_FAILED,
        WRITE_FAILED,
        GAVE_UP,         // cancelled while waiting for the read lock
    };

    PersistWorker(RadixShmemTree& tree, WorkerConfig cfg);
    ~PersistWorker();
    PersistWorker(const PersistWorker&) = delete;
    PersistWorker& operator=(const PersistWorker&) = delete;

    void start();
    // Join the worker. Lock waits check for cancellation every 100 ms.
    void stop();

    // Serialize with the worker. GAVE_UP does not count as a failure.
    Outcome run_once(const std::function<bool()>& give_up = {});
    // Stop first. The timeout applies only to acquiring the read lock.
    Outcome final_checkpoint(std::chrono::milliseconds lock_wait = std::chrono::seconds(5));

private:
    void loop();
    Outcome run_locked(const std::function<bool()>& give_up);
    void count_failure(int err);

    RadixShmemTree& tree_;
    PersistCounters& counters_;
    const WorkerConfig cfg_;
    const std::string  path_;

    std::mutex run_mu_;   // guards saved_count_ and next_seq_
    std::optional<uint64_t> saved_count_;
    uint64_t next_seq_ = 1;   // counts from 1 per server start

    std::mutex              stop_mu_;
    std::condition_variable stop_cv_;
    std::atomic<bool>       stop_{false};
    std::thread             thread_;
};

} // namespace radixshmem::persist
