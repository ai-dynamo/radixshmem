// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Persistence: restore_tree() rebuilds a tree from a checkpoint and its slot meta check, and
// RadixServer::bootstrap() restores before anything can attach.

#include "test_utils.h"
#include "checkpoint_format.hpp"
#include "restore.hpp"
#include "slot_meta.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace radixshmem;
using namespace radixshmem::persist;

namespace {

constexpr int F = (int)ComponentType::FULL;
constexpr int S = (int)ComponentType::SWA;
constexpr int M = (int)ComponentType::MAMBA;
constexpr int32_t X = INVALID_COMPONENT_SLOT;
const std::string kGeometry = "{}";
const std::string kStore = "store-1";

template <class E>
bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

struct TempDir {
    std::string path;
    TempDir() {
        char tmpl[] = "/tmp/radixshmem_restore_XXXXXX";
        const char* d = ::mkdtemp(tmpl);
        assert(d != nullptr);
        path = d;
    }
    ~TempDir() {
        DIR* d = opendir(path.c_str());
        if (d) {
            while (dirent* e = readdir(d))
                if (strcmp(e->d_name, ".") && strcmp(e->d_name, ".."))
                    ::unlink((path + "/" + e->d_name).c_str());
            closedir(d);
        }
        ::rmdir(path.c_str());
    }
    std::string file(const char* name) const { return path + "/" + name; }
};

ShmConfig cfg(int cs, uint32_t swa_window, uint32_t full = 512, uint32_t swa = 128,
              uint32_t mamba = 16) {
    ShmConfig c;
    c.max_nodes = 1024;
    c.max_blocks = full;
    c.register_chunk_tokens = cs;   // block_size 1: cs blocks
    c.hugepage_path = "";
    c.component_mask = COMPONENT_MASK_FULL;
    if (swa) {
        c.component_mask |= COMPONENT_MASK_SWA;
        c.swa_window_blocks = swa_window;
        c.swa_max_blocks = swa;
    }
    if (mamba) {
        c.component_mask |= COMPONENT_MASK_MAMBA;
        c.mamba_state_bytes = 256;
        c.mamba_max_slots = mamba;
    }
    return c;
}

PoolSlots pools_of(const RadixShmemTree& t) {
    return {t.mempool_total(), t.swa_mempool_total(), t.mamba_mempool_total()};
}

RadixShmemTree fresh(const char* name, const ShmConfig& c, bool attachable = true) {
    shm_unlink(name);
    return RadixShmemTree::create(name, c, attachable);
}

// ---- checkpoints ----

struct Rec {
    uint32_t parent;
    uint64_t age;
    int32_t mamba;
    std::vector<uint64_t> hashes;
    std::vector<int32_t> full, swa;
};

LoadedCheckpoint load(const CheckpointImage& img, const PoolSlots& pools) {
    LoadedCheckpoint ck;
    assert(ck.parse(ByteBuffer::copy_of(img.data(), img.size())).empty());
    const std::string why =
        ck.check_structure((uint32_t)pools[F], (uint32_t)pools[S], (uint32_t)pools[M]);
    if (!why.empty()) fprintf(stderr, "check_structure: %s\n", why.c_str());
    assert(why.empty());
    return ck;
}

LoadedCheckpoint build(const std::vector<Rec>& recs, const PoolSlots& pools) {
    CheckpointImage img(kGeometry.size());
    for (const Rec& r : recs) {
        const uint32_t n = (uint32_t)r.hashes.size();
        uint8_t* tail = img.add_record(r.parent, n, r.age, r.mamba);
        std::memcpy(tail, r.hashes.data(), 8ull * n);
        std::memcpy(tail + 8ull * n, r.full.data(), 4ull * n);
        std::memcpy(tail + 12ull * n, r.swa.data(), 4ull * n);
    }
    img.finish(CkptMeta{kGeometry, "idx", 0, 0});
    return load(img, pools);
}

LoadedCheckpoint export_ck(RadixShmemTree& t) {
    CheckpointImage img(kGeometry.size());
    assert(t.export_checkpoint(img).status == CheckpointExport::Status::OK);
    img.finish(CkptMeta{kGeometry, "idx", 0, 0});
    return load(img, pools_of(t));
}

std::vector<Rec> records(const LoadedCheckpoint& ck) {
    std::vector<Rec> out;
    for (size_t i = 0; i < ck.num_records(); i++) {
        const CkptRecord r = ck.record(i);
        const uint32_t n = r.num_blocks;
        out.push_back(Rec{r.parent_index, r.age_ns, r.mamba_slot,
                          std::vector<uint64_t>(r.hashes, r.hashes + n),
                          std::vector<int32_t>(r.full_slots, r.full_slots + n),
                          std::vector<int32_t>(r.swa_slots, r.swa_slots + n)});
    }
    return out;
}

// Entries equal to the hash of every block and state of the checkpoint.
SlotMetaArrays matching(const LoadedCheckpoint& ck, const PoolSlots& pools) {
    SlotMetaArrays a;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) a.pool[k].assign(pools[k], 0);
    for (const Rec& r : records(ck)) {
        for (size_t i = 0; i < r.hashes.size(); i++) {
            a.pool[F][r.full[i]] = r.hashes[i];
            if (r.swa[i] != X) a.pool[S][r.swa[i]] = r.hashes[i];
        }
        if (r.mamba != X) a.pool[M][r.mamba] = r.hashes.back();
    }
    return a;
}

void write_meta(const std::string& path, const SlotMetaArrays& a, const PoolSlots& pools) {
    assert(create_slot_meta(path, kStore, pools).ok());
    SlotMetaWriter w(path);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        for (size_t s = 0; s < a.pool[k].size(); s++)
            if (a.pool[k][s] != 0) w.publish((ComponentType)k, s, a.pool[k][s]);
}

// ---- tree snapshots, keyed by a node's first hash ----

struct Node {
    uint64_t parent;   // first hash of the parent, 0 for the root
    std::vector<uint64_t> hashes;
    std::vector<int32_t> full, swa;
    int32_t mamba;
    bool operator==(const Node& o) const {
        return parent == o.parent && hashes == o.hashes && full == o.full && swa == o.swa &&
               mamba == o.mamba;
    }
};

std::map<uint64_t, Node> nodes_of(const LoadedCheckpoint& ck,
                                  std::map<uint64_t, uint64_t>* ages = nullptr) {
    const std::vector<Rec> rs = records(ck);
    std::map<uint64_t, Node> out;
    for (const Rec& r : rs) {
        const uint64_t parent = r.parent == CKPT_ROOT_PARENT ? 0 : rs[r.parent].hashes[0];
        out[r.hashes[0]] = Node{parent, r.hashes, r.full, r.swa, r.mamba};
        if (ages) (*ages)[r.hashes[0]] = r.age;
    }
    return out;
}

// What restore_tree() should build from `ck` under `check`.
std::map<uint64_t, Node> expected(const LoadedCheckpoint& ck, const MetaCheck& check) {
    const std::vector<Rec> rs = records(ck);
    std::map<uint64_t, Node> out;
    for (size_t r = 0; r < rs.size(); r++) {
        const uint32_t k = check.kept[r];
        if (k == 0) continue;
        const Rec& rec = rs[r];
        Node n{rec.parent == CKPT_ROOT_PARENT ? 0 : rs[rec.parent].hashes[0],
               std::vector<uint64_t>(rec.hashes.begin(), rec.hashes.begin() + k),
               std::vector<int32_t>(rec.full.begin(), rec.full.begin() + k),
               std::vector<int32_t>(k, X), check.mamba_kept[r] ? rec.mamba : X};
        for (uint32_t i = 0; i < k; i++)
            if (check.swa_kept[check.first_block[r] + i]) n.swa[i] = rec.swa[i];
        out[rec.hashes[0]] = n;
    }
    return out;
}

ShmHeader* hdr_of(RadixShmemTree& t) { return static_cast<ShmHeader*>(t.shm_base()); }

// First hashes of the leaves, oldest first.
std::vector<uint64_t> leaf_order(RadixShmemTree& t) {
    std::map<uint32_t, uint64_t> first;
    for (const NodeHead& h : t.node_heads()) first[h.tree_node_id] = h.first_hash;
    const TreeNode* nodes =
        reinterpret_cast<const TreeNode*>((char*)t.shm_base() + hdr_of(t)->node_pool_offset);
    std::vector<uint64_t> out;
    for (uint32_t id = hdr_of(t)->leaf_list_head; id != INVALID_NODE_ID; id = nodes[id].leaf_next)
        out.push_back(first.at(id));
    return out;
}

std::set<int32_t> lru_slots(RadixShmemTree& t, ComponentType c) {
    const ShmHeader* h = hdr_of(t);
    const uint64_t off = c == ComponentType::SWA ? h->swa_lru_offset : h->mamba_lru_offset;
    std::set<int32_t> out;
    if (off == 0) return out;
    const auto* e = reinterpret_cast<const SlotLruEntry*>((char*)t.shm_base() + off);
    const AuxListAnchors& a = c == ComponentType::SWA ? h->swa_list : h->mamba_list;
    for (uint32_t s = a.head; s != INVALID_SLOT_LINK; s = e[s].next) out.insert((int32_t)s);
    return out;
}

// ---- building trees ----

std::vector<int32_t> alloc(RadixShmemTree& t, int n, ComponentType c) {
    std::vector<int32_t> s;
    assert(t.allocate_slots(n, s, c, false) == n);
    return s;
}

// Health checks the bitmap. Also drain each free stack without eviction to check its actual ids.
void check_free_stacks(RadixShmemTree& t) {
    expect_healthy(t);
    const LoadedCheckpoint ck = export_ck(t);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const auto c = (ComponentType)k;
        const int total = (int)ck.pool_slots(c);
        if (!total) continue;
        std::vector<int32_t> ids = ck.used_slots(c);
        std::vector<int32_t> free;
        assert(t.allocate_slots(total, free, c, false) == total - (int)ids.size());
        ids.insert(ids.end(), free.begin(), free.end());
        std::sort(ids.begin(), ids.end());
        assert((int)ids.size() == total);
        for (int i = 0; i < total; i++) assert(ids[i] == i);
        t.recycle_slots(free.data(), (int)free.size(), c);
    }
    expect_healthy(t);
}

// FULL slots for the whole path; SWA for the last `swa` blocks; a Mamba state at the end.
void add_path(RadixShmemTree& t, const std::vector<uint64_t>& h, int swa, bool mamba) {
    const int n = (int)h.size();
    const auto full = alloc(t, n, ComponentType::FULL);
    assert(t.insert(h.data(), n, full.data(), n).error == InsertError::OK);
    if (swa > 0) {
        const auto s = alloc(t, swa, ComponentType::SWA);
        assert(t.insert_swa(h.data(), n, s.data(), swa).error == InsertError::OK);
    }
    if (mamba) {
        const auto m = alloc(t, 1, ComponentType::MAMBA);
        assert(t.insert_mamba(h.data(), n, m.data(), 1).error == InsertError::OK);
    }
}

void touch(RadixShmemTree& t, const std::vector<uint64_t>& h) {
    (void)t.query_components(h.data(), (int)h.size(), COMPONENT_MASK_FULL, false, true);
}

std::vector<uint64_t> seq(uint64_t from, int n) {
    std::vector<uint64_t> v;
    for (int i = 0; i < n; i++) v.push_back(from + i);
    return v;
}

std::vector<uint64_t> cat(std::vector<uint64_t> a, const std::vector<uint64_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Call {
    uint32_t record;
    std::vector<uint64_t> path;
    int n, full_from;
    std::vector<int32_t> full;
    std::vector<std::tuple<int, int32_t, int32_t>> cells;   // component, pos, slot
    bool operator==(const Call& o) const {
        return record == o.record && path == o.path && n == o.n && full_from == o.full_from &&
               full == o.full && cells == o.cells;
    }
};

AdoptObserver recorder(std::vector<Call>& calls) {
    return [&calls](uint32_t r, const std::vector<uint64_t>& path, int n, const MovedPath& m) {
        Call c{r, path, n, m.full_from, m.full, {}};
        for (const MovedCell& x : m.cells) c.cells.emplace_back((int)x.component, x.pos, x.slot);
        calls.push_back(c);
    };
}

void check_report(const RestoreReport& rep) {
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        assert(rep.kept[k] == rep.restored[k] + rep.rejected[k] + rep.evicted[k]);
    assert(rep.dropped() == rep.dropped_by_meta.total() + rep.rejected[F] + rep.rejected[S] +
                                rep.rejected[M] + rep.evicted[F] + rep.evicted[S] + rep.evicted[M]);
}

// The design's example (6.3): A[h1 h2 h3] with children B[h4 h5], C[h6]; D[h7 h8]; SWA window 1.
std::vector<Rec> example() {
    const uint64_t s = 1000000000ull;
    return {
        {CKPT_ROOT_PARENT, 2 * s, X, {1, 2, 3}, {995, 996, 997}, {X, X, X}},
        {0, 5 * s, X, {4, 5}, {998, 999}, {X, 99}},
        {0, 2 * s, X, {6}, {994}, {98}},
        {CKPT_ROOT_PARENT, 9 * s, X, {7, 8}, {992, 993}, {X, 97}},
    };
}

} // namespace

// ==================================================================

static void test_round_trip() {
    TEST_BEGIN("round trip: nodes, slots, leaf order, LRU sets, ages");
    const char* name = "/test_prestore_trip";
    const ShmConfig c = cfg(4, 2);
    auto t = fresh(name, c);
    const auto p1 = seq(1, 10), p2 = cat(seq(1, 6), {20, 21}), p3 = seq(30, 8);
    const auto p4 = cat(seq(1, 4), {40}), p5 = cat(seq(1, 10), {50, 51});
    add_path(t, p1, 2, true);
    add_path(t, p2, 2, false);
    add_path(t, p3, 2, true);
    add_path(t, p4, 1, false);
    add_path(t, p5, 2, true);   // the SWA cells and the state at p1's end are now on an inner node
    for (const auto& p : {p3, p1, p4, p2, p5}) {
        touch(t, p);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const std::vector<uint64_t> leaves = leaf_order(t);
    const std::set<int32_t> swa = lru_slots(t, ComponentType::SWA);
    const std::set<int32_t> mamba = lru_slots(t, ComponentType::MAMBA);
    assert(leaves.size() == 4 && swa.size() == 9 && mamba.size() == 3);

    const auto t0 = std::chrono::steady_clock::now();
    const LoadedCheckpoint ck = export_ck(t);
    std::map<uint64_t, uint64_t> age1, age2;
    const auto before = nodes_of(ck, &age1);
    const SlotMetaArrays meta = matching(ck, pools_of(t));
    t.destroy();

    auto u = fresh(name, c, false);
    const MetaCheck check = check_against_meta(ck, meta);
    const RestoreReport rep = restore_tree(u, ck, check);
    u.make_attachable();
    const LoadedCheckpoint ck2 = export_ck(u);
    const auto elapsed = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - t0).count();
    assert(nodes_of(ck2, &age2) == before);
    assert(leaf_order(u) == leaves);
    assert(lru_slots(u, ComponentType::SWA) == swa && lru_slots(u, ComponentType::MAMBA) == mamba);
    // Each node's access time is now - age; the time since the first export is added to each age.
    for (const auto& [h, a] : age1) assert(age2.at(h) >= a && age2.at(h) - a <= elapsed);
    expect_healthy(u);
    assert(rep.meta == MetaStatus::OK && rep.records == ck.num_records() &&
           rep.adopted == ck.num_records());
    assert(rep.dropped() == 0 && rep.restored == rep.checkpoint);
    check_report(rep);
    u.destroy();
    TEST_PASS();
}

static void test_design_example() {
    TEST_BEGIN("design example: adopt calls, leaf order; slot 996 rewritten");
    const char* name = "/test_prestore_example";
    const ShmConfig c = cfg(0, 1, 1024, 128, 0);
    const PoolSlots pools = {1024, 128, 0};
    const LoadedCheckpoint ck = build(example(), pools);
    SlotMetaArrays meta = matching(ck, pools);
    {
        auto t = fresh(name, c, false);
        std::vector<Call> calls;
        const RestoreReport rep = restore_tree(t, ck, check_against_meta(ck, meta), recorder(calls));
        // The table of design 6.4: D, then A and B for leaf B, then C.
        const std::vector<Call> want = {
            {3, {7, 8}, 2, 0, {992, 993}, {{S, 1, 97}}},
            {0, {1, 2, 3}, 3, 0, {995, 996, 997}, {}},
            {1, {1, 2, 3, 4, 5}, 5, 3, {998, 999}, {{S, 4, 99}}},
            {2, {1, 2, 3, 6}, 4, 3, {994}, {{S, 3, 98}}},
        };
        assert(calls == want);
        assert(leaf_order(t) == (std::vector<uint64_t>{7, 4, 6}));
        assert(nodes_of(export_ck(t)) == nodes_of(ck));
        assert(rep.dropped() == 0 && rep.adopted == 4);
        expect_healthy(t);
        t.destroy();
    }
    {
        // Slot 996 was rewritten: A keeps [h1], B and C go, D stays whole.
        meta.pool[F][996] = 0xdead;
        auto t = fresh(name, c, false);
        std::vector<Call> calls;
        const RestoreReport rep = restore_tree(t, ck, check_against_meta(ck, meta), recorder(calls));
        const std::vector<Call> want = {
            {3, {7, 8}, 2, 0, {992, 993}, {{S, 1, 97}}},
            {0, {1}, 1, 0, {995}, {}},
        };
        assert(calls == want);
        assert(leaf_order(t) == (std::vector<uint64_t>{7, 1}));
        const auto got = nodes_of(export_ck(t));
        assert(got.size() == 2 && got.at(1).full == std::vector<int32_t>{995});
        assert(t.mempool_free() == 1024 - 3 && t.swa_mempool_free() == 128 - 1);
        assert(rep.dropped_by_meta.mismatch[F] == 1 && rep.dropped_by_meta.cascade[F] == 4 &&
               rep.dropped_by_meta.cascade[S] == 2);
        assert(rep.dropped() == 7 && rep.restored == (PoolSlots{3, 1, 0}));
        check_report(rep);
        check_free_stacks(t);
        t.destroy();
    }
    TEST_PASS();
}

static void test_random_meta() {
    TEST_BEGIN("random trees, part of the meta rewritten: kept parts only");
    const char* name = "/test_prestore_random";
    const ShmConfig c = cfg(4, 2, 2048, 256, 32);
    for (int iter = 0; iter < 30; iter++) {
        std::mt19937_64 rng(1000 + iter);
        auto t = fresh(name, c);
        std::vector<std::vector<uint64_t>> paths;
        uint64_t next = 1;
        for (int p = 0; p < 40; p++) {
            std::vector<uint64_t> h;
            if (!paths.empty() && rng() % 3 != 0) {
                const auto& base = paths[rng() % paths.size()];
                h.assign(base.begin(), base.begin() + 1 + rng() % base.size());
            }
            const int extra = 1 + (int)(rng() % 9);
            for (int i = 0; i < extra; i++) h.push_back(next++ * 0x9E3779B97F4A7C15ull | 1);
            const int swa = (int)std::min<uint64_t>(h.size(), rng() % 3);
            const bool mamba = rng() % 4 == 0 && t.mamba_mempool_free() > 0;
            add_path(t, h, t.swa_mempool_free() >= (uint32_t)swa ? swa : 0, mamba);
            paths.push_back(h);
            if (rng() % 2) touch(t, paths[rng() % paths.size()]);
        }
        const LoadedCheckpoint ck = export_ck(t);
        SlotMetaArrays meta = matching(ck, pools_of(t));
        t.destroy();
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            for (uint64_t& e : meta.pool[k])
                if (e != 0 && rng() % 10 == 0) e = rng() % 2 ? 0 : e ^ 0x10;

        auto u = fresh(name, c, false);
        const MetaCheck check = check_against_meta(ck, meta);
        const RestoreReport rep = restore_tree(u, ck, check);
        assert(nodes_of(export_ck(u)) == expected(ck, check));
        assert(rep.dropped() == check.dropped.total() && rep.restored == check.kept_slots);
        assert(u.mempool_free() == u.mempool_total() - check.kept_slots[F]);
        check_report(rep);
        expect_healthy(u);
        u.destroy();
    }
    TEST_PASS();
}

static void test_pool_pressure() {
    TEST_BEGIN("node or data pool too small: oldest leaves go, slots free");
    const char* name = "/test_prestore_pressure";
    for (const bool data_pool : {false, true}) {
        // 600 root paths of 6 blocks, one node each; the newer the path, the newer its access.
        const int paths = data_pool ? 600 : 40;
        ShmConfig c = cfg(0, 2, 4096, 2048, 16);
        auto t = fresh(name, c);
        for (int p = 0; p < paths; p++)
            add_path(t, seq(1000 * (p + 1), 6), 2, p % 50 == 0);
        const LoadedCheckpoint ck = export_ck(t);
        std::map<uint64_t, uint64_t> ages;
        (void)nodes_of(ck, &ages);
        const SlotMetaArrays meta = matching(ck, pools_of(t));
        t.destroy();

        // 16 nodes hold the root and 15 paths; 64 KB of data pool holds 512 nodes of 6 blocks.
        if (data_pool) c.data_pool_ratio = 0.01f;
        else c.max_nodes = 16;
        auto u = fresh(name, c, false);
        const RestoreReport rep = restore_tree(u, ck, check_against_meta(ck, meta));
        const size_t left = data_pool ? 512 : 15;
        const std::vector<uint64_t> leaves = leaf_order(u);
        assert(leaves.size() == left && u.total_radix_nodes() == left + 1);
        // The paths left are the newest ones.
        std::vector<std::pair<uint64_t, uint64_t>> by_age;
        for (const auto& [h, a] : ages) by_age.emplace_back(a, h);
        std::sort(by_age.begin(), by_age.end());
        for (size_t i = 0; i < left; i++)
            assert(std::find(leaves.begin(), leaves.end(), by_age[i].second) != leaves.end());
        assert(rep.evicted[F] == 6 * (paths - left) && rep.rejected[F] == 0);
        assert(rep.restored[F] == 6 * left && rep.evicted[S] == 2 * (paths - left));
        assert(rep.dropped() == rep.evicted[F] + rep.evicted[S] + rep.evicted[M]);
        check_report(rep);
        check_free_stacks(u);
        u.destroy();
    }
    TEST_PASS();
}

static void test_ancestor_cut() {
    TEST_BEGIN("ancestor's second chunk fails: no record adopted twice");
    const char* name = "/test_prestore_cut";
    // A spans the cs boundary at block 4, so it needs two nodes; B and C hang below it.
    const std::vector<Rec> recs = {
        {CKPT_ROOT_PARENT, 1, X, seq(1, 6), {0, 1, 2, 3, 4, 5}, std::vector<int32_t>(6, X)},
        {0, 3000, X, {7, 8}, {6, 7}, {X, X}},
        {0, 2000, X, {9}, {8}, {X}},
    };
    const PoolSlots pools = {64, 0, 0};
    const LoadedCheckpoint ck = build(recs, pools);
    const SlotMetaArrays meta = matching(ck, pools);
    ShmConfig c = cfg(4, 0, 64, 0, 0);
    {
        // Room for the root and one node: A's first chunk goes in, its second does not.
        c.max_nodes = 2;
        auto t = fresh(name, c, false);
        std::vector<Call> calls;
        const RestoreReport rep = restore_tree(t, ck, check_against_meta(ck, meta), recorder(calls));
        assert(calls.size() == 3 && calls[0].record == 0 && calls[1].record == 1 &&
               calls[2].record == 2);
        const auto got = nodes_of(export_ck(t));
        assert(got.size() == 1 && got.at(1).hashes == seq(1, 4));
        assert(rep.restored[F] == 4 && rep.rejected[F] == 5 && rep.evicted[F] == 0);
        assert(rep.dropped() == 5 && t.mempool_free() == 60);
        check_report(rep);
        check_free_stacks(t);
        t.destroy();
    }
    {
        // With room, A becomes two nodes and everything goes in.
        c.max_nodes = 8;
        auto t = fresh(name, c, false);
        const RestoreReport rep = restore_tree(t, ck, check_against_meta(ck, meta));
        assert(t.total_radix_nodes() == 5 && rep.dropped() == 0);
        expect_healthy(t);
        t.destroy();
    }
    TEST_PASS();
}

static void test_empty_restore() {
    TEST_BEGIN("empty checkpoint or no matching blocks: no adopts, all slots free");
    const PoolSlots pools = {1024, 128, 0};
    const auto empty = build({}, pools);
    const auto full = build(example(), pools);
    const auto zeros = matching(empty, pools);
    for (const auto* ck : {&empty, &full}) {
        auto t = fresh("/test_prestore_empty", cfg(0, 1, 1024, 128, 0), false);
        const auto rep = restore_tree(t, *ck, check_against_meta(*ck, zeros));
        assert(rep.adopted == 0 && rep.dropped() == (ck == &empty ? 0 : 11));
        assert(t.total_radix_nodes() == 1 && t.total_blocks() == 0);
        check_report(rep);
        check_free_stacks(t);
        t.destroy();
    }
    TEST_PASS();
}

static void test_restore_checks() {
    TEST_BEGIN("restore_tree: no attach while it runs, bad inputs");
    const char* name = "/test_prestore_checks";
    const ShmConfig c = cfg(0, 1, 1024, 128, 0);
    const PoolSlots pools = {1024, 128, 0};
    const LoadedCheckpoint ck = build(example(), pools);
    const SlotMetaArrays meta = matching(ck, pools);
    const MetaCheck check = check_against_meta(ck, meta);
    {
        auto t = fresh(name, c, false);
        int tried = 0;
        const AdoptObserver attach = [&](uint32_t, const std::vector<uint64_t>&, int, const MovedPath&) {
            assert(throws<std::runtime_error>([&] { (void)RadixShmemTree::attach(name, ""); }));
            tried++;
        };
        (void)restore_tree(t, ck, check, attach);
        assert(tried == 4);
        t.make_attachable();
        auto other = RadixShmemTree::attach(name, "");
        assert(other.total_blocks() == 8);
        other.detach();
        t.destroy();
    }
    {
        // A tree with other pool sizes, a check of another checkpoint, an attachable tree.
        auto t = fresh(name, cfg(0, 1, 512, 128, 0), false);
        assert(throws<std::invalid_argument>([&] { (void)restore_tree(t, ck, check); }));
        t.destroy();
        auto u = fresh(name, c, false);
        std::vector<Rec> other = example();
        other.back().hashes[0] = 123;   // same counts and slot ids, different content
        const LoadedCheckpoint changed = build(other, pools);
        assert(throws<std::invalid_argument>([&] { (void)restore_tree(u, changed, check); }));
        MetaCheck bad = check;
        bad.first_block.back() = UINT64_MAX;
        assert(throws<std::invalid_argument>([&] { (void)restore_tree(u, ck, bad); }));
        other.pop_back();
        const LoadedCheckpoint ck3 = build(other, pools);
        assert(throws<std::invalid_argument>([&] { (void)restore_tree(u, ck3, check); }));
        LoadedCheckpoint unchecked;
        assert(throws<std::invalid_argument>([&] { (void)restore_tree(u, unchecked, check); }));
        assert(u.mempool_free() == 1024);
        u.destroy();
        auto v = fresh(name, c, true);
        assert(throws<std::logic_error>([&] { (void)restore_tree(v, ck, check); }));
        v.destroy();
    }
    TEST_PASS();
}

static void test_server() {
    TEST_BEGIN("RadixServer: restore in bootstrap, meta absent/other/unreadable");
    TempDir d;
    RadixServerConfig sc;
    sc.name = "/test_prestore_srv";
    sc.register_chunk_tokens = 4;
    sc.shm = cfg(4, 2, 512, 128, 16);
    shm_unlink(sc.name.c_str());
    // The checkpoint, taken from a tree with the server's pool sizes.
    std::shared_ptr<const LoadedCheckpoint> ck;
    PoolSlots pools;
    {
        auto t = fresh("/test_prestore_src", sc.shm);
        add_path(t, seq(1, 10), 2, true);
        add_path(t, cat(seq(1, 6), {20, 21}), 2, false);
        add_path(t, seq(30, 3), 1, true);
        ck = std::make_shared<const LoadedCheckpoint>(export_ck(t));
        pools = pools_of(t);
        t.destroy();
    }
    const std::string meta_path = d.file("slots.meta");
    SlotMetaArrays meta = matching(*ck, pools);
    write_meta(meta_path, meta, pools);
    const uint64_t slots = ck->used_slots(ComponentType::FULL).size() +
                           ck->used_slots(ComponentType::SWA).size() +
                           ck->used_slots(ComponentType::MAMBA).size();

    const auto dropped_counter = [](const RadixServer& srv) {
        HealthReport r;
        srv.check_health(&r);
        assert(r.ok());
        return r.persist.restore_dropped_blocks;
    };
    {
        RadixServer srv(sc);
        srv.set_restore(ck, kStore, meta_path);
        assert(srv.bootstrap());
        assert(srv.restore_report() && srv.restore_report()->meta == MetaStatus::OK);
        assert(srv.restore_report()->dropped() == 0 && dropped_counter(srv) == 0);
        auto t = RadixShmemTree::attach(sc.name, "");
        assert(nodes_of(export_ck(t)) == nodes_of(*ck));
        t.detach();
        assert(throws<std::logic_error>([&] { srv.set_restore(ck, kStore, meta_path); }));
    }
    {
        // The first block of 30..32 was rewritten: that path is dropped, with its SWA cell and state.
        const int32_t first_slot = nodes_of(*ck).at(30).full.front();
        SlotMetaWriter(meta_path).invalidate(ComponentType::FULL, (uint64_t)first_slot);
        RadixServer srv(sc);
        srv.set_restore(ck, kStore, meta_path);
        assert(srv.bootstrap());
        assert(srv.restore_report()->dropped() == 5 && dropped_counter(srv) == 5);
        auto t = RadixShmemTree::attach(sc.name, "");
        assert(nodes_of(export_ck(t)).count(30) == 0 && t.total_blocks() == 12);
        t.detach();
    }
    for (const bool absent : {true, false}) {
        // No meta file, or one of another storage: the checkpoint is given up.
        RadixServer srv(sc);
        srv.set_restore(ck, absent ? kStore : "store-2", absent ? d.file("none") : meta_path);
        assert(srv.bootstrap());
        const RestoreReport& rep = *srv.restore_report();
        assert(rep.meta == (absent ? MetaStatus::ABSENT : MetaStatus::MISMATCH));
        assert(rep.dropped() == slots && dropped_counter(srv) == slots);
        assert(srv.total_blocks() == 0 && srv.mempool_free() == srv.mempool_total());
    }
    {
        // No restore: nothing to report, the region is attachable.
        RadixServer srv(sc);
        assert(srv.bootstrap() && srv.restore_report() == nullptr);
        auto t = RadixShmemTree::attach(sc.name, "");
        t.detach();
    }
    // Failures before the region exists leave none behind.
    const auto rejects = [&](RadixServerConfig cfg2, std::shared_ptr<const LoadedCheckpoint> c2,
                             const std::string& path, const char* why) {
        RadixServer srv(cfg2);
        srv.set_restore(std::move(c2), kStore, path);
        std::string what;
        try {
            srv.bootstrap();
        } catch (const std::exception& e) {
            what = e.what();
        }
        return what.find(why) != std::string::npos && srv.shm_name().empty();
    };
    {
        // A failed read must not turn a retry into an empty start.
        RadixServer srv(sc);
        const std::string retry = d.file("retry");
        assert(::mkdir(retry.c_str(), 0700) == 0);
        srv.set_restore(ck, kStore, retry);
        assert(throws<std::runtime_error>([&] { srv.bootstrap(); }));
        assert(srv.shm_name().empty() && ::rmdir(retry.c_str()) == 0);
        write_meta(retry, meta, pools);
        assert(srv.bootstrap());
        assert(srv.restore_report() && srv.total_blocks() == 15 && dropped_counter(srv) == 0);
    }
    RadixServerConfig other = sc;
    other.shm.max_blocks = 256;
    assert(rejects(other, ck, meta_path, "pool sizes"));
    other = sc;
    other.expected_min_nodes = 2;
    assert(rejects(other, ck, meta_path, "not supported in cluster mode"));
    {
        RadixServer srv(sc);
        assert(throws<std::invalid_argument>([&] { srv.set_restore(nullptr, kStore, meta_path); }));
        for (const char* bad : {"", "slots.meta", "./slots.meta"})
            assert(throws<std::invalid_argument>([&] { srv.set_restore(ck, kStore, bad); }));
    }
    ::unlink(("/dev/shm" + sc.name + ".lock").c_str());
    TEST_PASS();
}

int main() {
    printf("test_persist_restore\n");
    test_round_trip();
    test_design_example();
    test_random_meta();
    test_pool_pressure();
    test_ancestor_cut();
    test_empty_restore();
    test_restore_checks();
    test_server();
    return tests_report();
}
