// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Persistence: RadixShmemTree::export_checkpoint() copies the tree into checkpoint records.

#include "test_utils.h"
#include "checkpoint_file.hpp"
#include "checkpoint_format.hpp"
#include "tree_dump.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace radixshmem;
using namespace radixshmem::persist;
using Status = CheckpointExport::Status;

// The nothrow array new that ByteBuffer uses fails after this many more calls succeed; -1 = never.
static std::atomic<int> g_nothrow_left{-1};

void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    int left = g_nothrow_left.load();
    while (left >= 0 && !g_nothrow_left.compare_exchange_weak(left, left - 1)) {}
    if (left == 0) return nullptr;
    try {
        return ::operator new[](n);
    } catch (...) {
        return nullptr;
    }
}

namespace {

const std::string kGeometry = R"({"block_size": 16, "storage_id": "test-store"})";

ShmConfig base_cfg(uint32_t mask) {
    ShmConfig c;
    c.max_nodes = 512;
    c.max_blocks = 512;
    c.register_chunk_tokens = 0;   // unaligned nodes, so the tests choose the shape
    c.hugepage_path = "";
    c.component_mask = mask;
    if (mask & COMPONENT_MASK_SWA) {
        c.swa_window_blocks = 1;
        c.swa_max_blocks = 128;
    }
    if (mask & COMPONENT_MASK_MAMBA) {
        c.mamba_state_bytes = 256;
        c.mamba_max_slots = 16;
    }
    return c;
}

RadixShmemTree fresh(const char* name, const ShmConfig& c) {
    shm_unlink(name);
    return RadixShmemTree::create(name, c);
}

std::vector<int32_t> publish(RadixShmemTree& t, const std::vector<uint64_t>& h, ComponentType kind,
                             int count) {
    std::vector<int32_t> s;
    assert(t.allocate_slots(count, s, kind) == count);
    const auto r = t.insert(h.data(), (int)h.size(), s.data(), count, 0, true, kind);
    assert(r.error == InsertError::OK);
    return s;
}

uint64_t mod_count(RadixShmemTree& t) {
    t.read_lock();
    const uint64_t v = static_cast<const ShmHeader*>(t.shm_base())->mod_count.load();
    t.read_unlock();
    return v;
}

// White-box access to the shared memory, for tests that corrupt and then restore it.
ShmHeader* header_of(RadixShmemTree& t) { return static_cast<ShmHeader*>(t.shm_base()); }

TreeNode* nodes_of(RadixShmemTree& t) {
    return reinterpret_cast<TreeNode*>((char*)t.shm_base() + header_of(t)->node_pool_offset);
}

ChainHTEntry* entries_of(RadixShmemTree& t) {
    const ShmHeader* hdr = header_of(t);
    return reinterpret_cast<ChainHTEntry*>((char*)t.shm_base() + hdr->global_ht_offset +
                                           (uint64_t)hdr->global_ht_bucket_count * sizeof(uint32_t));
}

TreeNode* node_of(RadixShmemTree& t, uint64_t first_hash) {
    for (const NodeHead& h : t.node_heads())
        if (h.first_hash == first_hash) return nodes_of(t) + h.tree_node_id;
    assert(false && "no node with this first hash");
    return nullptr;
}

// The child-table entry that links `child` into its parent's sibling chain.
ChainHTEntry* link_of(RadixShmemTree& t, const TreeNode* child) {
    const uint32_t id = (uint32_t)(child - nodes_of(t));
    ChainHTEntry* e = entries_of(t);
    for (uint32_t i = nodes_of(t)[child->parent_id].first_child_entry; i != HT_END; i = e[i].sibling_next)
        if (e[i].child_node_id == id) return &e[i];
    assert(false && "child is not in its parent's chain");
    return nullptr;
}

// Exports, finishes and reparses; check_structure must pass with this tree's pool sizes.
LoadedCheckpoint export_and_load(RadixShmemTree& t, CheckpointExport* out = nullptr) {
    CheckpointImage img(kGeometry.size());
    const CheckpointExport r = t.export_checkpoint(img);
    assert(r.status == CheckpointExport::Status::OK && r.reason.empty());
    img.finish(CkptMeta{kGeometry, "idx-1", 5, 9});
    LoadedCheckpoint ck;
    assert(ck.parse(ByteBuffer::copy_of(img.data(), img.size())).empty());
    const std::string why =
        ck.check_structure(t.mempool_total(), t.swa_mempool_total(), t.mamba_mempool_total());
    if (!why.empty()) fprintf(stderr, "check_structure: %s\n", why.c_str());
    assert(why.empty());
    assert(ck.geometry() == kGeometry);
    if (out) *out = r;
    return ck;
}

struct Rec {
    uint32_t parent;
    uint64_t age;
    int32_t mamba;
    std::vector<uint64_t> hashes;
    std::vector<int32_t> full, swa;
};

bool operator==(const Rec& a, const Rec& b) {
    return a.parent == b.parent && a.age == b.age && a.mamba == b.mamba && a.hashes == b.hashes &&
           a.full == b.full && a.swa == b.swa;
}

std::vector<Rec> without_ages(std::vector<Rec> rs) {
    for (Rec& r : rs) r.age = 0;
    return rs;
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

// Index of the record whose first block is `h`.
size_t find(const std::vector<Rec>& rs, uint64_t h) {
    for (size_t i = 0; i < rs.size(); i++)
        if (rs[i].hashes[0] == h) return i;
    assert(false && "no record starts with this hash");
    return 0;
}

std::vector<int32_t> slice(const std::vector<int32_t>& v, size_t from, size_t to) {
    return std::vector<int32_t>(v.begin() + from, v.begin() + to);
}

const int32_t X = INVALID_COMPONENT_SLOT;

} // namespace

// ==================================================================

// The example tree of the design's file format section, with a 1-block SWA window.
static void test_example_tree() {
    TEST_BEGIN("the design's example tree exports as four records");
    const char* name = "/test_pexp_example";
    auto t = fresh(name, base_cfg(COMPONENT_MASK_FULL | COMPONENT_MASK_SWA));
    const std::vector<uint64_t> ab = {1, 2, 3, 4, 5}, ac = {1, 2, 3, 6}, d = {7, 8};
    const auto full_ab = publish(t, ab, ComponentType::FULL, 5);
    const auto swa_b = publish(t, ab, ComponentType::SWA, 1);
    const auto full_ac = publish(t, ac, ComponentType::FULL, 4);   // 3 of them recycled
    const auto swa_c = publish(t, ac, ComponentType::SWA, 1);
    const auto full_d = publish(t, d, ComponentType::FULL, 2);
    const auto swa_d = publish(t, d, ComponentType::SWA, 1);
    assert(t.total_radix_nodes() == 5 && t.total_blocks() == 8);

    CheckpointExport ex;
    LoadedCheckpoint ck = export_and_load(t, &ex);
    assert(ex.locked_ns > 0);
    assert(ck.header().node_count == 4 && ck.header().block_count == 8);
    assert(ck.header().records_len == 72 + 56 + 40 + 56);
    assert(ck.header().index_id == "idx-1" && ck.header().checkpoint_seq == 9);
    const auto rs = records(ck);
    const size_t a = find(rs, 1), b = find(rs, 4), c = find(rs, 6), dd = find(rs, 7);
    assert(rs[a].parent == CKPT_ROOT_PARENT && rs[dd].parent == CKPT_ROOT_PARENT);
    assert(rs[b].parent == a && rs[c].parent == a && a < b && a < c);
    assert((rs[a].hashes == std::vector<uint64_t>{1, 2, 3}));
    assert((rs[b].hashes == std::vector<uint64_t>{4, 5}));
    assert((rs[c].hashes == std::vector<uint64_t>{6}));
    assert((rs[dd].hashes == std::vector<uint64_t>{7, 8}));
    assert(rs[a].full == slice(full_ab, 0, 3) && rs[b].full == slice(full_ab, 3, 5));
    assert((rs[c].full == std::vector<int32_t>{full_ac[3]}) && rs[dd].full == full_d);
    assert((rs[a].swa == std::vector<int32_t>{X, X, X}));
    assert((rs[b].swa == std::vector<int32_t>{X, swa_b[0]}));
    assert((rs[c].swa == std::vector<int32_t>{swa_c[0]}));
    assert((rs[dd].swa == std::vector<int32_t>{X, swa_d[0]}));
    for (const Rec& r : rs) assert(r.mamba == X);

    // An attached handle exports the same records.
    auto peer = RadixShmemTree::attach(name, "");
    assert(without_ages(records(export_and_load(peer))) == without_ages(rs));
    peer.detach();

    // The same bytes through the file functions.
    char dir[] = "/tmp/test_pexp_XXXXXX";
    assert(mkdtemp(dir) != nullptr);
    CheckpointImage img(kGeometry.size());
    assert(t.export_checkpoint(img).status == CheckpointExport::Status::OK);
    img.finish(CkptMeta{kGeometry, "idx-1", 5, 9});
    assert(write_checkpoint(dir, "idx", img.data(), img.size()).ok());
    LoadResult lr = load_checkpoint(dir, "idx");
    assert(lr.status == LoadStatus::OK);
    assert(lr.ckpt->check_structure(t.mempool_total(), t.swa_mempool_total(), 0).empty());
    const auto rs2 = records(*lr.ckpt);
    assert(rs2.size() == rs.size());
    for (size_t i = 0; i < rs.size(); i++)
        assert(rs2[i].hashes == rs[i].hashes && rs2[i].full == rs[i].full &&
               rs2[i].swa == rs[i].swa && rs2[i].parent == rs[i].parent);
    assert(remove_checkpoint(dir, "idx").ok());
    assert(rmdir(dir) == 0);
    t.destroy();
    TEST_PASS();
}

static void test_lanes_by_config() {
    TEST_BEGIN("no SWA lane or Mamba pool: -1; a Mamba state stays at its node's end");
    {
        auto t = fresh("/test_pexp_full", base_cfg(COMPONENT_MASK_FULL));
        const auto full = publish(t, {1, 2, 3}, ComponentType::FULL, 3);
        node_of(t, 1)->mamba_checkpoint_slot = 3;   // the field is not read without a Mamba pool
        const auto rs = records(export_and_load(t));
        assert(rs.size() == 1 && rs[0].full == full);
        assert((rs[0].swa == std::vector<int32_t>{X, X, X}) && rs[0].mamba == X);
        t.destroy();
    }
    {
        auto t = fresh("/test_pexp_mamba", base_cfg(COMPONENT_MASK_FULL | COMPONENT_MASK_MAMBA));
        const std::vector<uint64_t> p = {1, 2, 3, 4, 5, 6, 7, 8}, q = {1, 2, 3, 4, 9};
        publish(t, p, ComponentType::FULL, 8);
        const auto m = publish(t, p, ComponentType::MAMBA, 1);
        publish(t, q, ComponentType::FULL, 5);   // splits p at 4
        const auto rs = records(export_and_load(t));
        assert(rs.size() == 3);
        assert(rs[find(rs, 1)].mamba == X && rs[find(rs, 9)].mamba == X);
        assert(rs[find(rs, 5)].mamba == m[0]);
        for (const Rec& r : rs) assert(std::all_of(r.swa.begin(), r.swa.end(), [](int32_t s) { return s == X; }));
        t.destroy();
    }
    {
        auto t = fresh("/test_pexp_all", base_cfg(COMPONENT_MASK_ALL));
        const std::vector<uint64_t> p = {1, 2, 3, 4};
        const auto full = publish(t, p, ComponentType::FULL, 4);
        const auto swa = publish(t, p, ComponentType::SWA, 1);
        const auto m = publish(t, p, ComponentType::MAMBA, 1);
        const auto rs = records(export_and_load(t));
        assert(rs.size() == 1 && rs[0].full == full && rs[0].mamba == m[0]);
        assert((rs[0].swa == std::vector<int32_t>{X, X, X, swa[0]}));
        t.destroy();
    }
    TEST_PASS();
}

static void test_empty_tree() {
    TEST_BEGIN("an empty tree, and a tree after reset(), export no records");
    auto t = fresh("/test_pexp_empty", base_cfg(COMPONENT_MASK_ALL));
    LoadedCheckpoint ck = export_and_load(t);
    assert(ck.num_records() == 0 && ck.header().node_count == 0 && ck.header().records_len == 0);
    publish(t, {1, 2, 3}, ComponentType::FULL, 3);
    assert(export_and_load(t).num_records() == 1);
    t.reset();
    assert(export_and_load(t).num_records() == 0);
    t.destroy();
    TEST_PASS();
}

static void test_mod_count() {
    TEST_BEGIN("export returns the mod_count read under its lock");
    auto t = fresh("/test_pexp_mc", base_cfg(COMPONENT_MASK_FULL));
    CheckpointExport r;
    export_and_load(t, &r);
    assert(r.mod_count == mod_count(t));
    const uint64_t before = r.mod_count;
    export_and_load(t, &r);
    assert(r.mod_count == before);   // the export itself does not count
    publish(t, {1, 2}, ComponentType::FULL, 2);
    export_and_load(t, &r);
    assert(r.mod_count > before && r.mod_count == mod_count(t));

    // The export waits for a writer's lock, so it returns the count after that writer's change.
    // A count read before the lock would be the one before it; a slow thread can only hide that.
    t.write_lock();
    CheckpointExport waited;
    std::thread e([&] { export_and_load(t, &waited); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    header_of(t)->mod_count.fetch_add(1);   // stands in for a change under this lock
    const uint64_t after = header_of(t)->mod_count.load();
    t.write_unlock();
    e.join();
    assert(waited.mod_count == after);
    t.destroy();
    TEST_PASS();
}

static void test_ages() {
    TEST_BEGIN("age is now minus last access, clamped at 0");
    auto t = fresh("/test_pexp_age", base_cfg(COMPONENT_MASK_FULL));
    const std::vector<uint64_t> p = {1, 2, 3}, q = {7, 8};
    publish(t, p, ComponentType::FULL, 3);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    publish(t, q, ComponentType::FULL, 2);
    auto rs = records(export_and_load(t));
    const uint64_t ap = rs[find(rs, 1)].age, aq = rs[find(rs, 7)].age;
    assert(ap >= aq + 50'000'000ull && ap < 10'000'000'000ull);

    // A query moves p's access time past q's.
    auto qr = t.query_components(p.data(), 3, COMPONENT_MASK_FULL, false, true);
    assert(qr.full_slots.size() == 3);
    rs = records(export_and_load(t));
    assert(rs[find(rs, 1)].age < rs[find(rs, 7)].age);

    // An access time after the export's clock reads as age 0.
    node_of(t, 7)->last_access_time.store(RadixShmemTree::now_ts() + 3'600'000'000'000ull);
    rs = records(export_and_load(t));
    assert(rs[find(rs, 7)].age == 0 && rs[find(rs, 1)].age > 0);
    t.destroy();
    TEST_PASS();
}

static void test_bad_tree_releases_lock() {
    TEST_BEGIN("corrupt trees fail with BAD_TREE and release the lock");
    auto t = fresh("/test_pexp_bad", base_cfg(COMPONENT_MASK_FULL));
    publish(t, {1, 2, 3}, ComponentType::FULL, 3);
    publish(t, {1, 2, 9}, ComponentType::FULL, 3);   // [1 2] with children [3] and [9]
    TreeNode* p = node_of(t, 1);
    TreeNode* nd = node_of(t, 9);
    ChainHTEntry* link = link_of(t, nd);
    const uint32_t p_id = (uint32_t)(p - nodes_of(t)), id = link->child_node_id;
    auto expect_bad = [&](const char* what) {
        CheckpointImage img(kGeometry.size());
        const CheckpointExport r = t.export_checkpoint(img);
        if (r.status != Status::BAD_TREE || r.reason.find(what) == std::string::npos)
            fprintf(stderr, "status %d, reason '%s', expected '%s'\n", (int)r.status, r.reason.c_str(), what);
        assert(r.status == Status::BAD_TREE && r.reason.find(what) != std::string::npos);
        assert(t.try_write_lock());   // the read lock is gone
        t.write_unlock();
    };

    nd->num_blocks = 0;
    expect_bad("bad block count or data offset");
    nd->num_blocks = BuddyHeader::MAX_DATA_BLOCKS + 1;
    expect_bad("bad block count or data offset");
    nd->num_blocks = 1;
    const uint64_t off = nd->data_offset;
    nd->data_offset = INVALID_OFFSET;
    expect_bad("bad block count or data offset");
    nd->data_offset = header_of(t)->data_pool_offset + header_of(t)->data_pool_total_size;
    expect_bad("bad block count or data offset");
    nd->data_offset = off;
    link->child_node_id = header_of(t)->node_pool_capacity;
    expect_bad("is outside the node pool");
    link->child_node_id = p_id;   // a cycle back to the parent
    expect_bad("is reached twice");
    link->child_node_id = id;
    nd->parent_id = id;
    expect_bad("does not point back to its parent");
    nd->parent_id = p_id;
    const uint32_t next = link->sibling_next;
    link->sibling_next = (uint32_t)(link - entries_of(t));   // the sibling chain loops
    expect_bad("has a bad child chain");
    link->sibling_next = next;
    assert(export_and_load(t).num_records() == 3);

    // Only a new image is accepted.
    auto rejects = [&](CheckpointImage& img) {
        try {
            (void)t.export_checkpoint(img);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CheckpointImage used(0), done(0);
    std::memset(used.add_record(CKPT_ROOT_PARENT, 1, 0, X), 0, 16);
    done.finish(CkptMeta{});
    assert(rejects(used) && rejects(done));
    expect_healthy(t);
    t.destroy();
    TEST_PASS();
}

static void test_no_memory() {
    TEST_BEGIN("allocation failures return NO_MEMORY and release the lock");
    auto t = fresh("/test_pexp_nomem", base_cfg(COMPONENT_MASK_FULL));
    for (uint64_t p = 1; p <= 4; p++) {
        std::vector<uint64_t> h(50);
        for (uint64_t i = 0; i < 50; i++) h[i] = p * 1000 + i;
        publish(t, h, ComponentType::FULL, 50);
    }
    const auto want = without_ages(records(export_and_load(t)));
    assert(want.size() == 4);
    {
        CheckpointImage img(kGeometry.size());
        g_nothrow_left = 0;   // the reservation fails
        const CheckpointExport r = t.export_checkpoint(img);
        assert(r.status == Status::NO_MEMORY && r.reason == "cannot reserve the checkpoint image");
        assert(g_nothrow_left == -1);
    }
    // Sized for no blocks, the image has to grow under the lock.
    const uint64_t blocks = header_of(t)->total_blocks.load();
    header_of(t)->total_blocks.store(0);
    {
        CheckpointImage img(kGeometry.size());
        g_nothrow_left = 1;   // the reservation succeeds, the growth under the lock fails
        const CheckpointExport r = t.export_checkpoint(img);
        assert(r.status == Status::NO_MEMORY && r.reason == "out of memory while exporting");
        assert(g_nothrow_left == -1);
        assert(t.try_write_lock());   // released while the bad_alloc unwound
        t.write_unlock();
    }
    assert(without_ages(records(export_and_load(t))) == want);   // the growth itself works
    header_of(t)->total_blocks.store(blocks);
    t.destroy();
    TEST_PASS();
}

namespace {

// Random prefixes on a tree: each new block gets a fresh hash, prefixes share by reusing earlier ones.
struct Workload {
    RadixShmemTree& t;
    std::mt19937_64 rng;
    std::vector<std::vector<uint64_t>> prefixes;
    uint64_t next_hash = 1000;

    void step() {
        std::vector<uint64_t> h;
        if (!prefixes.empty() && rng() % 4 != 0) {
            const auto& base = prefixes[rng() % prefixes.size()];
            h.assign(base.begin(), base.begin() + 1 + rng() % base.size());
        }
        const int extra = 1 + (int)(rng() % 6);
        for (int i = 0; i < extra; i++) h.push_back(next_hash++);
        const int n = (int)h.size();
        std::vector<int32_t> s;
        if (t.allocate_slots(n, s) < n) {
            if (!s.empty()) t.recycle_slots(s.data(), (int)s.size());
            t.try_evict_batch(32);
            return;
        }
        if (t.insert(h.data(), n, s.data(), n, 0, true).error != InsertError::OK) return;
        prefixes.push_back(h);
        if (prefixes.size() > 64) prefixes.erase(prefixes.begin());
        const int k = 1 + (int)(rng() % std::min(n, 2));
        std::vector<int32_t> w;
        if (t.allocate_slots(k, w, ComponentType::SWA) == k)
            (void)t.insert(h.data(), n, w.data(), k, 0, true, ComponentType::SWA);
        if (rng() % 8 == 0) t.try_evict_batch(1 + (int)(rng() % 16));
        if (rng() % 8 == 0) t.try_evict_component_batch(ComponentType::SWA, 1 + (int)(rng() % 4));
    }
};

// Node shape keyed by first hash: parent's first hash (0 at the root), hashes, SWA cells, Mamba.
using Shape = std::map<uint64_t, std::tuple<uint64_t, std::vector<uint64_t>, uint32_t, bool>>;

Shape shape_of(const std::vector<Rec>& rs) {
    Shape s;
    for (const Rec& r : rs) {
        const uint32_t cells = (uint32_t)std::count_if(r.swa.begin(), r.swa.end(),
                                                       [](int32_t v) { return v != X; });
        const uint64_t parent = r.parent == CKPT_ROOT_PARENT ? 0 : rs[r.parent].hashes[0];
        assert(s.emplace(r.hashes[0], std::make_tuple(parent, r.hashes, cells, r.mamba != X)).second);
    }
    return s;
}

Shape shape_of(const TreeDump& d) {
    Shape s;
    std::vector<uint64_t> first(d.parent.size(), 0);
    size_t off = 0;
    for (size_t i = 0; i < d.parent.size(); i++) {
        const uint32_t n = d.num_blocks[i];
        if (i == 0) continue;   // root, no blocks
        std::vector<uint64_t> h(d.hashes.begin() + off, d.hashes.begin() + off + n);
        off += n;
        first[i] = h[0];
        s.emplace(h[0], std::make_tuple(first[d.parent[i]], h, d.swa_blocks[i], d.mamba[i] != 0));
    }
    return s;
}

} // namespace

static void test_matches_tree() {
    TEST_BEGIN("random trees: records match dump_tree and queries");
    for (int chunk : {0, 4}) {
        ShmConfig c = base_cfg(COMPONENT_MASK_FULL | COMPONENT_MASK_SWA);
        c.register_chunk_tokens = chunk;
        c.swa_window_blocks = 2;
        auto t = fresh("/test_pexp_rand", c);
        Workload w{t, std::mt19937_64(42 + chunk)};
        for (int i = 0; i < 400; i++) w.step();

        LoadedCheckpoint ck = export_and_load(t);
        const auto rs = records(ck);
        assert(rs.size() > 20);
        assert(rs.size() == t.total_radix_nodes() - 1 && ck.header().block_count == t.total_blocks());
        const TreeDump d = dump_tree(t);
        assert(d.torn == 0 && !d.truncated);
        assert(shape_of(rs) == shape_of(d));

        // Every leaf path reads back the same FULL slots through a query.
        std::vector<bool> has_child(rs.size(), false);
        for (const Rec& r : rs)
            if (r.parent != CKPT_ROOT_PARENT) has_child[r.parent] = true;
        for (size_t i = 0; i < rs.size(); i++) {
            if (has_child[i]) continue;
            std::vector<uint64_t> path;
            std::vector<int32_t> slots;
            std::vector<size_t> chain;
            for (size_t j = i;; j = rs[j].parent) {
                chain.push_back(j);
                if (rs[j].parent == CKPT_ROOT_PARENT) break;
            }
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                path.insert(path.end(), rs[*it].hashes.begin(), rs[*it].hashes.end());
                slots.insert(slots.end(), rs[*it].full.begin(), rs[*it].full.end());
            }
            auto q = t.query_components(path.data(), (int)path.size(), COMPONENT_MASK_FULL, false,
                                        false);
            assert(q.full_slots == slots);
        }
        t.destroy();
    }
    TEST_PASS();
}

static void test_concurrent_writer() {
    TEST_BEGIN("concurrent writes and queries: equal counts mean equal records");
    const char* name = "/test_pexp_conc";
    ShmConfig c = base_cfg(COMPONENT_MASK_FULL | COMPONENT_MASK_SWA);
    c.swa_window_blocks = 2;
    auto t = fresh(name, c);
    auto writer_h = RadixShmemTree::attach(name, "");
    auto reader_h = RadixShmemTree::attach(name, "");
    auto other = RadixShmemTree::attach(name, "");   // exports alternate between t and this one
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        Workload w{writer_h, std::mt19937_64(7)};
        while (!stop.load()) {
            for (int i = 0; i < 8; i++) w.step();
            // The pause lets several exports see the same mod_count.
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    });
    std::thread reader([&] {
        std::mt19937_64 rng(3);
        while (!stop.load()) {
            const uint64_t h = 1000 + rng() % 4000;   // a hit moves the node's access time
            auto q = reader_h.query_components(&h, 1, COMPONENT_MASK_FULL, false, true);
            (void)q;
        }
    });

    // Under the read lock a tree changes only with a write lock, which bumps mod_count; so
    // exports with the same count must hold the same records.
    std::map<uint64_t, std::vector<Rec>> by_count;
    size_t exports = 0, repeats = 0;
    uint64_t last_mc = 0;
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (elapsed > std::chrono::milliseconds(300) && by_count.size() >= 10 && repeats >= 1) break;
        assert(elapsed < std::chrono::seconds(20));
        CheckpointExport r;
        auto rs = without_ages(records(export_and_load(exports % 2 ? other : t, &r)));
        assert(r.mod_count >= last_mc);
        last_mc = r.mod_count;
        const auto [it, added] = by_count.emplace(r.mod_count, rs);
        if (!added) {
            assert(it->second == rs);
            repeats++;
        }
        exports++;
    }
    stop = true;
    writer.join();
    reader.join();

    LoadedCheckpoint ck = export_and_load(t);
    const auto rs = records(ck);
    assert(rs.size() == t.total_radix_nodes() - 1 && ck.header().block_count == t.total_blocks());
    assert(shape_of(rs) == shape_of(dump_tree(t)));
    other.detach();
    reader_h.detach();
    writer_h.detach();
    t.destroy();
    TEST_PASS();
}

int main() {
    printf("test_persist_export\n");
    test_example_tree();
    test_lanes_by_config();
    test_empty_tree();
    test_mod_count();
    test_ages();
    test_bad_tree_releases_lock();
    test_no_memory();
    test_matches_tree();
    test_concurrent_writer();
    return tests_report();
}
