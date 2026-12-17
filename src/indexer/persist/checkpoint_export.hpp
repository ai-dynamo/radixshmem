// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

namespace radixshmem {

// Discard the image on export failure.
struct CheckpointExport {
    // GAVE_UP means cancellation while waiting for the read lock.
    enum class Status : uint8_t { OK, NO_MEMORY, BAD_TREE, GAVE_UP };
    Status      status = Status::OK;
    uint64_t    mod_count = 0;   // captured with the records
    uint64_t    reset_generation = 0;   // index_id suffix
    std::string reason;
};

} // namespace radixshmem
