// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

namespace radixshmem::persist {

inline constexpr uint64_t MAX_INTERVAL_MS = 365ull * 24 * 3600 * 1000;   // one year

// What PersistWorker needs; RadixServerConfig::persist.
struct WorkerConfig {
    std::string dir;                  // empty: persistence is off
    std::string stem;                 // files are <dir>/<stem>.ckpt*
    uint64_t    interval_ms = 60'000;   // 1 to MAX_INTERVAL_MS
    std::string geometry;             // copied into every header; opaque to C++
    std::string index_id;
    uint64_t    first_seq = 1;        // checkpoint_seq of the first file this worker writes

    bool append_reset_generation = false;   // when index_id is the server's instance UUID

    bool enabled() const { return !dir.empty(); }
};

// Throws std::invalid_argument when an enabled config cannot be used.
void validate(const WorkerConfig& cfg);

} // namespace radixshmem::persist
