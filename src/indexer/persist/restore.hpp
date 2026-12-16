// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "slot_meta.hpp"

#include <cstdint>
#include <string>

namespace radixshmem { class RadixShmemTree; }

namespace radixshmem::persist {

class CheckpointReader;

struct RestoreReport {
    // ABSENT or MISMATCH leaves the tree empty.
    MetaStatus  meta = MetaStatus::OK;
    std::string reason;
    uint64_t    records = 0;
    uint64_t    adopted = 0;   // adopt() calls
    PoolSlots   checkpoint{};
    PoolSlots   kept{};        // passed the slot metadata check
    MetaDrops   dropped_by_meta;
    PoolSlots   rejected{};    // rejected by adopt()
    PoolSlots   evicted{};     // evicted by later records
    PoolSlots   restored{};

    // Total checkpoint slots lost across all pools.
    uint64_t dropped() const;
    std::string describe() const;
};

// Replay in file order and rebuild LRUs before publishing the tree.
// `check` must come from check_against_meta() for the same `ck`.
RestoreReport restore_tree(RadixShmemTree& tree, const CheckpointReader& ck, const MetaCheck& check);

} // namespace radixshmem::persist
