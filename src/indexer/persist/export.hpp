// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace radixshmem {

// Discard the image on preparation or export failure.
struct CheckpointExport {
    // GAVE_UP means cancellation while waiting for the read lock.
    enum class Status : uint8_t { OK, NO_MEMORY, BAD_TREE, GAVE_UP };
    Status      status = Status::OK;
    uint64_t    mod_count = 0;   // captured with the records
    uint64_t    reset_generation = 0;   // index_id suffix
    uint64_t    locked_ns = 0;   // read lock duration
    std::string reason;
};

class ExportWorkspace {
public:
    ExportWorkspace() = default;
    ExportWorkspace(ExportWorkspace&&) = default;

private:
    friend class RadixShmemTree;
    struct Frame {
        uint32_t id, parent_record, parent_node;
    };
    std::vector<Frame> stack;
    std::vector<uint64_t> visited;
};

} // namespace radixshmem
