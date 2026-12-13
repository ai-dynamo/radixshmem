// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "restore.hpp"

#include "checkpoint_format.hpp"
#include "radix_tree.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <stdexcept>

namespace radixshmem::persist {
namespace {

constexpr int F = (int)ComponentType::FULL;
constexpr int S = (int)ComponentType::SWA;
constexpr int M = (int)ComponentType::MAMBA;

uint64_t sum(const PoolSlots& p) { return p[F] + p[S] + p[M]; }

std::string triple(const PoolSlots& p) {
    char b[96];
    snprintf(b, sizeof(b), "%llu/%llu/%llu", (unsigned long long)p[F], (unsigned long long)p[S],
             (unsigned long long)p[M]);
    return b;
}

std::string bad(const std::string& why) { return "restore_tree: " + why; }

} // namespace

uint64_t RestoreReport::dropped() const {
    const uint64_t have = sum(checkpoint), left = sum(restored);
    return have > left ? have - left : 0;
}

std::string RestoreReport::describe() const {
    std::string s = "restore: ";
    if (meta != MetaStatus::OK)
        s += std::string("gave up the checkpoint (slot meta ") + meta_status_name(meta) + ": " +
             reason + "), ";
    char b[64];
    snprintf(b, sizeof(b), "%llu records, %llu adopted; ", (unsigned long long)records,
             (unsigned long long)adopted);
    s += b;
    s += "slots FULL/SWA/MAMBA: checkpoint " + triple(checkpoint) + ", restored " + triple(restored);
    snprintf(b, sizeof(b), "; dropped %llu: ", (unsigned long long)dropped());
    s += b;
    s += "meta mismatch " + triple(dropped_by_meta.mismatch);
    snprintf(b, sizeof(b), ", hash 0 %llu", (unsigned long long)dropped_by_meta.zero_hash);
    s += b;
    s += ", cut or parent dropped " + triple(dropped_by_meta.cascade) + ", rejected " +
         triple(rejected) + ", evicted " + triple(evicted);
    return s;
}

RestoreReport restore_tree(RadixShmemTree& tree, const LoadedCheckpoint& ck, const MetaCheck& check,
                           const AdoptObserver& observe) {
    if (!ck.structure_checked()) throw std::invalid_argument(bad("the checkpoint is not structure-checked"));
    const uint32_t pools[NUM_COMPONENT_TYPES] = {tree.mempool_total(), tree.swa_mempool_total(),
                                                 tree.mamba_mempool_total()};
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        if (ck.pool_slots((ComponentType)k) != pools[k])
            throw std::invalid_argument(bad("the checkpoint was checked against other pool sizes"));
    const size_t R = ck.num_records();
    if (check.checkpoint_crc32c != ck.file_crc32c() || check.kept.size() != R ||
        check.first_block.size() != R || check.mamba_kept.size() != R ||
        check.swa_kept.size() != ck.header().block_count)
        throw std::invalid_argument(bad("the meta check is for another checkpoint"));

    RestoreReport rep;
    rep.records = R;
    rep.dropped_by_meta = check.dropped;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        rep.checkpoint[k] = ck.used_slots((ComponentType)k).size();
        rep.kept[k] = check.kept_slots[k];
    }

    // Step 6: the slots kept by the check are used, every other slot is free.
    {
        std::vector<int32_t> used[NUM_COMPONENT_TYPES];
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
            if (check.kept_slots[k] > rep.checkpoint[k])
                throw std::invalid_argument(bad("invalid retained slot count"));
            used[k].reserve(check.kept_slots[k]);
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
            used[F].insert(used[F].end(), rec.full_slots, rec.full_slots + kept);
            for (uint32_t i = 0; i < kept; i++)
                if (rec.swa_slots[i] != INVALID_COMPONENT_SLOT && check.swa_kept[check.first_block[r] + i])
                    used[S].push_back(rec.swa_slots[i]);
            if (rec.mamba_slot != INVALID_COMPONENT_SLOT && check.mamba_kept[r])
                used[M].push_back(rec.mamba_slot);
        }
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            if (used[k].size() != check.kept_slots[k])
                throw std::invalid_argument(bad("the meta check is for another checkpoint"));
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            tree.rebuild_pool((ComponentType)k, used[k].data(), used[k].size());
    }

    // Step 7, the build loop of design 6.4. start[r]: path position of record r's first block.
    std::vector<uint64_t> start(R, 0);
    std::vector<uint8_t> has_child(R, 0), done(R, 0);
    for (size_t r = 0; r < R; r++) {
        const CkptRecord rec = ck.record(r);
        const uint32_t p = rec.parent_index;   // check_structure: the root or an earlier record
        if (p != CKPT_ROOT_PARENT) {
            start[r] = start[p] + ck.record(p).num_blocks;
            if (check.kept[r] > 0) has_child[p] = 1;
        }
        if (start[r] + rec.num_blocks > (uint64_t)INT_MAX)
            throw std::invalid_argument(bad("a path is longer than INT_MAX blocks"));
    }
    std::vector<uint32_t> leaves;
    for (size_t r = 0; r < R; r++)
        if (check.kept[r] > 0 && !has_child[r]) leaves.push_back((uint32_t)r);
    // Oldest first; equal ages keep the file order.
    std::stable_sort(leaves.begin(), leaves.end(), [&](uint32_t a, uint32_t b) {
        return ck.record(a).age_ns > ck.record(b).age_ns;
    });

    const uint64_t gen = tree.reset_generation();
    std::vector<int32_t> unused[NUM_COMPONENT_TYPES];
    std::vector<uint32_t> chain, up;
    std::vector<uint64_t> path;
    for (const uint32_t leaf : leaves) {
        chain.clear();   // the leaf's records not yet built, leaf first
        uint32_t r = leaf;
        while (r != CKPT_ROOT_PARENT && !done[r]) {
            chain.push_back(r);
            r = ck.record(r).parent_index;
        }
        // The path to the nearest built ancestor r. A record with a kept block has every
        // ancestor kept whole, so these are whole records.
        up.clear();
        for (uint32_t q = r; q != CKPT_ROOT_PARENT; q = ck.record(q).parent_index) up.push_back(q);
        path.clear();
        for (auto it = up.rbegin(); it != up.rend(); ++it) {
            const CkptRecord a = ck.record(*it);
            path.insert(path.end(), a.hashes, a.hashes + a.num_blocks);
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const uint32_t c = *it;
            const CkptRecord rec = ck.record(c);
            done[c] = 1;   // before adopt(): a record that fails is not tried again
            const uint32_t k = check.kept[c];
            const int P = (int)start[c];
            if (path.size() != start[c])
                throw std::logic_error(bad("an ancestor on the path is not kept whole"));
            path.insert(path.end(), rec.hashes, rec.hashes + k);
            const int n = P + (int)k;

            MovedPath m;
            m.base = P;
            m.full_from = P;
            m.full.assign(rec.full_slots, rec.full_slots + k);
            m.full_age_ns.assign(k, rec.age_ns);
            for (uint32_t i = 0; i < k; i++)
                if (rec.swa_slots[i] != INVALID_COMPONENT_SLOT && check.swa_kept[check.first_block[c] + i])
                    m.cells.push_back({ComponentType::SWA, P + (int32_t)i, rec.swa_slots[i], rec.age_ns});
            // Only a record kept whole keeps its state, at its last block.
            if (rec.mamba_slot != INVALID_COMPONENT_SLOT && check.mamba_kept[c])
                m.cells.push_back({ComponentType::MAMBA, n - 1, rec.mamba_slot, rec.age_ns});

            if (observe) observe(c, path, n, m);
            (void)tree.adopt(path.data(), n, m, unused, gen);
            rep.adopted++;
        }
    }
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        rep.rejected[k] = unused[k].size();
        // A pool can have INT_MAX + 1 slots, while recycle_slots takes an int.
        for (size_t i = 0; i < unused[k].size(); ) {
            const int n = (int)std::min<size_t>(INT_MAX, unused[k].size() - i);
            tree.recycle_slots(unused[k].data() + i, n, (ComponentType)k);
            i += n;
        }
    }

    // Nothing else allocates during the restore, so the used slots are the tree's.
    rep.restored[F] = tree.mempool_used();
    rep.restored[S] = tree.swa_mempool_total() - tree.swa_mempool_free();
    rep.restored[M] = tree.mamba_mempool_total() - tree.mamba_mempool_free();
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint64_t gone = rep.rejected[k] + rep.restored[k];
        rep.evicted[k] = rep.kept[k] > gone ? rep.kept[k] - gone : 0;
    }
    return rep;
}

} // namespace radixshmem::persist
