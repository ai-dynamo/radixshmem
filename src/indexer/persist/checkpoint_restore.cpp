// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint_restore.hpp"

#include "checkpoint_format.hpp"
#include "radix_tree.h"
#include "types.h"

#include <algorithm>
#include <climits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace radixshmem::persist {
namespace {

uint64_t sum(const PoolSlots& p) { return p[FULL] + p[SWA] + p[MAMBA]; }

std::string triple(const PoolSlots& p) {
    return std::to_string(p[FULL]) + "/" + std::to_string(p[SWA]) + "/" + std::to_string(p[MAMBA]);
}

std::string bad(const std::string& why) { return "restore_tree: " + why; }

} // namespace

uint64_t RestoreReport::dropped() const {
    const uint64_t have = sum(checkpoint), left = sum(restored);
    return have > left ? have - left : 0;
}

std::string RestoreReport::describe() const {
    std::ostringstream out;
    out << "restore: ";
    if (meta != MetaStatus::OK)
        out << "gave up the checkpoint (slot meta " << meta_status_name(meta) << ": " << reason << "), ";
    out << records << " records, " << adopted << " adopted; slots FULL/SWA/MAMBA: checkpoint "
        << triple(checkpoint) << ", restored " << triple(restored) << "; dropped " << dropped()
        << ": meta mismatch " << triple(dropped_by_meta.mismatch) << ", hash 0 " << dropped_by_meta.zero_hash
        << ", cut or parent dropped " << triple(dropped_by_meta.cascade) << ", rejected " << triple(rejected)
        << ", evicted " << triple(evicted);
    return out.str();
}

RestoreReport restore_tree(RadixShmemTree& tree, const CheckpointReader& ck, const MetaCheck& check) {
    if (!ck.structure_checked()) throw std::invalid_argument(bad("the checkpoint is not structure-checked"));
    const uint32_t pools[NUM_COMPONENT_TYPES] = {tree.mempool_total(), tree.swa_mempool_total(),
                                                 tree.mamba_mempool_total()};
    const size_t R = ck.num_records();
    if (check.checkpoint_crc32c != ck.file_crc32c() || check.kept.size() != R ||
        check.first_block.size() != R || check.mamba_kept.size() != R ||
        check.swa_kept.size() != ck.header().block_count)
        throw std::invalid_argument(bad("the meta check is for another checkpoint"));

    RestoreReport rep;
    rep.records = R;
    rep.dropped_by_meta = check.dropped;
    rep.kept = check.kept_slots;

    const uint64_t restore_now = tree.now_ts();
    // Reserve the first R clock ticks for ages that could collide after a reboot.
    const uint64_t cutoff = restore_now > R ? restore_now - R : 0;
    std::vector<uint64_t> old_ages;
    std::vector<int> start(R);
    // Reserve all retained slots before replay.
    {
        std::vector<int32_t> used[NUM_COMPONENT_TYPES];
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
            if (ck.pool_slots((ComponentType)k) != pools[k])
                throw std::invalid_argument(bad("the checkpoint was checked against other pool sizes"));
            rep.checkpoint[k] = ck.used_slot_count((ComponentType)k);
            used[k].reserve(rep.kept[k]);
        }
        uint64_t first = 0;
        for (size_t r = 0; r < R; r++) {
            const CkptRecord rec = ck.record(r);
            const uint32_t kept = check.kept[r];
            const uint32_t p = rec.parent_index;
            if (check.first_block[r] != first || kept > rec.num_blocks ||
                (check.mamba_kept[r] && kept != rec.num_blocks) ||
                (kept && p != CKPT_ROOT_PARENT && check.kept[p] != ck.record(p).num_blocks))
                throw std::invalid_argument(bad("invalid record prefix or block offset"));
            first += rec.num_blocks;
            if (!kept) continue;
            if (rec.age_ns >= cutoff) old_ages.push_back(rec.age_ns);
            if (p != CKPT_ROOT_PARENT) start[r] = start[p] + (int)check.kept[p];
            if (rec.num_blocks > (uint32_t)(INT_MAX - start[r]))
                throw std::invalid_argument(bad("a path is longer than INT_MAX blocks"));
            used[FULL].insert(used[FULL].end(), rec.full_slots, rec.full_slots + kept);
            for (uint32_t i = 0; i < kept; i++)
                if (check.swa_kept[check.first_block[r] + i]) used[SWA].push_back(rec.swa_slots[i]);
            if (check.mamba_kept[r]) used[MAMBA].push_back(rec.mamba_slot);
        }
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            tree.rebuild_pool((ComponentType)k, used[k].data(), used[k].size());
    }

    std::sort(old_ages.begin(), old_ages.end());
    const bool rebase = !old_ages.empty() && old_ages.back() >= restore_now;
    const uint64_t gen = tree.reset_generation();
    std::vector<int32_t> unused[NUM_COMPONENT_TYPES];
    std::vector<uint64_t> path;
    uint32_t previous = CKPT_ROOT_PARENT;
    for (size_t r = 0; r < R; ++r) {
        const uint32_t kept = check.kept[r];
        if (!kept) continue;
        const CkptRecord rec = ck.record(r);
        const int base = start[r], n = base + (int)kept;
        path.resize(base);
        // Parents precede children, but branches may interleave.
        for (uint32_t q = rec.parent_index; q != CKPT_ROOT_PARENT && q != previous;) {
            const CkptRecord part = ck.record(q);
            std::copy_n(part.hashes, check.kept[q], path.data() + start[q]);
            q = part.parent_index;
        }
        path.insert(path.end(), rec.hashes, rec.hashes + kept);
        previous = r;

        uint64_t age = rec.age_ns;
        if (rebase && age >= cutoff) {
            const auto pos = std::lower_bound(old_ages.begin(), old_ages.end(), age);
            age = cutoff + (pos - old_ages.begin());
        }
        MovedPath m;
        m.base = m.full_from = base;
        m.full.assign(rec.full_slots, rec.full_slots + kept);
        m.full_age_ns.assign(kept, age);
        for (uint32_t i = 0; i < kept; ++i)
            if (check.swa_kept[check.first_block[r] + i])
                m.cells.push_back({ComponentType::SWA, base + (int32_t)i, rec.swa_slots[i], age});
        if (check.mamba_kept[r])
            m.cells.push_back({ComponentType::MAMBA, n - 1, rec.mamba_slot, age});

        tree.adopt(path.data(), n, m, unused, gen, restore_now);
        ++rep.adopted;
    }
    tree.rebuild_lru();
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        rep.rejected[k] = unused[k].size();
        // A pool can exceed the int limit of recycle_slots().
        for (size_t i = 0; i < unused[k].size(); ) {
            const int n = (int)std::min<size_t>(INT_MAX, unused[k].size() - i);
            tree.recycle_slots(unused[k].data() + i, n, (ComponentType)k);
            i += n;
        }
    }

    // No concurrent allocations can inflate the restored counts.
    rep.restored[FULL] = tree.mempool_used();
    rep.restored[SWA] = tree.swa_mempool_total() - tree.swa_mempool_free();
    rep.restored[MAMBA] = tree.mamba_mempool_total() - tree.mamba_mempool_free();
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint64_t gone = rep.rejected[k] + rep.restored[k];
        rep.evicted[k] = rep.kept[k] > gone ? rep.kept[k] - gone : 0;
    }
    return rep;
}

} // namespace radixshmem::persist
