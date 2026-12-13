// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Rebuilds a tree from a checkpoint and its slot meta check (design 6.4 steps 6-7).

#pragma once

#include "slot_meta.hpp"
#include "types.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace radixshmem { class RadixShmemTree; }

namespace radixshmem::persist {

class LoadedCheckpoint;

// One restore, slots per pool (ComponentType index).
struct RestoreReport {
    // OK: the tree was rebuilt. ABSENT or MISMATCH: the checkpoint was given up for `reason`
    // because of its slot meta file, and the tree starts empty.
    MetaStatus  meta = MetaStatus::OK;
    std::string reason;
    uint64_t    records = 0;
    uint64_t    adopted = 0;   // adopt() calls
    PoolSlots   checkpoint{};  // held by the checkpoint
    PoolSlots   kept{};        // left by the meta check
    MetaDrops   dropped_by_meta;
    PoolSlots   rejected{};    // kept, not taken by adopt()
    PoolSlots   evicted{};     // taken, then evicted to make room for later records
    PoolSlots   restored{};    // in the tree at the end

    // restore_dropped_blocks: slots of the checkpoint not in the restored tree, all pools.
    uint64_t dropped() const;
    std::string describe() const;   // one line for the log
};

// Sees each adopt() call of the build loop just before it is made. For tests.
using AdoptObserver = std::function<void(uint32_t record, const std::vector<uint64_t>& path, int n,
                                         const MovedPath& moved)>;

// On a tree create()d without `attachable` and still empty: marks the slots `check` keeps used
// and the rest free (step 6), then adopts each record at most once, the oldest leaf first and its
// unbuilt ancestors before it, and frees the slots adopt() did not take (step 7). Throws
// std::invalid_argument when `check` was not made for `ck`, or when the pool sizes `ck` was checked
// against differ from the tree's; std::logic_error as RadixShmemTree::rebuild_pool.
RestoreReport restore_tree(RadixShmemTree& tree, const LoadedCheckpoint& ck,
                           const MetaCheck& check, const AdoptObserver& observe = {});

} // namespace radixshmem::persist
