// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Persistence: Mempool::rebuild_with_used, and a tree created without its magic.

#include "test_utils.h"
#include "mempool.hpp"

#include <algorithm>
#include <cassert>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace radixshmem;

namespace {

template <class E>
bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

// A pool over a plain buffer, freshly initialized.
struct Pool {
    std::vector<MempoolHeader> mem;   // same alignment as each shared memory pool
    Mempool pool;
    explicit Pool(uint32_t total) : mem(Mempool::region_bytes(total) / sizeof(MempoolHeader)) {
        Mempool::init_region(mem.data(), total);
        pool = Mempool::attach_region(mem.data(), total);
    }
};

std::vector<int32_t> take(Mempool& p, int n) {
    std::vector<int32_t> out(n);
    out.resize(p.allocate(n, out.data()));
    return out;
}

bool all_free(const Mempool& p) {
    for (uint32_t i = 0; i < p.total(); i++)
        if (p.is_used(i)) return false;
    return p.num_free() == p.total();
}

ShmConfig cfg(bool aux) {
    ShmConfig c;
    c.max_nodes = 256;
    c.max_blocks = 256;
    c.register_chunk_tokens = 0;
    c.hugepage_path = "";
    if (aux) {
        c.component_mask = COMPONENT_MASK_FULL | COMPONENT_MASK_SWA | COMPONENT_MASK_MAMBA;
        c.swa_window_blocks = 1;
        c.swa_max_blocks = 64;
        c.mamba_state_bytes = 256;
        c.mamba_max_slots = 8;
    }
    return c;
}

} // namespace

// ==================================================================

static void test_mempool_rebuild() {
    TEST_BEGIN("rebuild_with_used: used ids, free stack order, reuse");
    const uint32_t total = 130;   // not a multiple of 64: the last bitmap word is partial
    Pool a(total);
    const std::vector<int32_t> used = {129, 0, 63, 64, 5};
    a.pool.rebuild_with_used(used.data(), used.size());
    assert(a.pool.num_used() == 5 && a.pool.num_free() == total - 5);
    for (uint32_t i = 0; i < total; i++)
        assert(a.pool.is_used(i) == (std::find(used.begin(), used.end(), (int32_t)i) != used.end()));
    // The highest free ids come first, as on a fresh pool.
    assert(take(a.pool, 3) == (std::vector<int32_t>{126, 127, 128}));
    Pool fresh(total);
    assert(take(fresh.pool, 3) == (std::vector<int32_t>{127, 128, 129}));
    // The rest are exactly the other free ids, each once.
    const std::vector<int32_t> rest = take(a.pool, (int)total);
    assert(rest.size() == total - 8);
    std::set<int32_t> seen(rest.begin(), rest.end());
    assert(seen.size() == rest.size());
    for (int32_t id : used) assert(!seen.count(id));
    for (int32_t id : {126, 127, 128}) assert(!seen.count(id));
    assert(take(a.pool, 1).empty() && a.pool.num_free() == 0);
    // A rebuilt used slot recycles like an allocated one.
    const int32_t one = 64;
    assert(a.pool.recycle(&one, 1) == 1 && a.pool.recycle(&one, 1) == 0);
    assert(take(a.pool, 1) == std::vector<int32_t>{64});

    // Over a dirty pool the result is the same as over a fresh one.
    Pool b(total);
    (void)take(b.pool, 70);
    b.pool.rebuild_with_used(used.data(), used.size());
    Pool c(total);
    c.pool.rebuild_with_used(used.data(), used.size());
    assert(take(b.pool, (int)total) == take(c.pool, (int)total));

    // No ids: every slot free, in the order of a fresh pool.
    Pool d(total);
    (void)take(d.pool, 10);
    d.pool.rebuild_with_used(nullptr, 0);
    assert(all_free(d.pool));
    Pool e(total);
    assert(take(d.pool, (int)total) == take(e.pool, (int)total));
    TEST_PASS();
}

static void test_mempool_rebuild_errors() {
    TEST_BEGIN("rebuild_with_used: bad ids throw and leave every slot free");
    const uint32_t total = 70;
    for (const std::vector<int32_t>& bad : {std::vector<int32_t>{1, -1},
                                           std::vector<int32_t>{2, 70},
                                           std::vector<int32_t>{3, 9, 3},
                                           std::vector<int32_t>{INT32_MIN}}) {
        Pool p(total);
        (void)take(p.pool, 5);
        assert(throws<std::invalid_argument>([&] { p.pool.rebuild_with_used(bad.data(), bad.size()); }));
        assert(all_free(p.pool));
    }
    Pool missing(total);
    (void)take(missing.pool, 1);
    assert(throws<std::invalid_argument>([&] { missing.pool.rebuild_with_used(nullptr, 1); }));
    assert(all_free(missing.pool));
    Mempool off;
    off.rebuild_with_used(nullptr, 0);
    const int32_t id = 0;
    assert(throws<std::invalid_argument>([&] { off.rebuild_with_used(&id, 1); }));
    TEST_PASS();
}

static void test_pool_alignment() {
    TEST_BEGIN("pool headers and child entries aligned for odd sizes and tiny trees");
    for (uint32_t nodes : {2u, 17u, 256u}) {
        auto c = cfg(true);
        c.max_nodes = nodes;
        c.max_blocks = 257;
        c.swa_max_blocks = 65;
        auto t = RadixShmemTree::create("/test_prebuild_alignment", c, false);
        const auto* h = static_cast<const ShmHeader*>(t.shm_base());
        assert((h->global_ht_offset + h->global_ht_bucket_count * sizeof(uint32_t)) %
               alignof(ChainHTEntry) == 0);
        for (uint64_t off : {h->mempool_offset, h->swa_mempool_offset, h->mamba_mempool_offset})
            assert(off && off % alignof(MempoolHeader) == 0);
        t.destroy();
    }
    TEST_PASS();
}

static void test_tree_without_magic() {
    TEST_BEGIN("create without magic: attach fails until make_attachable");
    const char* name = "/test_prebuild_magic";
    shm_unlink(name);
    auto t = RadixShmemTree::create(name, cfg(true), false);
    assert(throws<std::runtime_error>([&] { (void)RadixShmemTree::attach(name, ""); }));

    const std::vector<int32_t> full = {10, 11, 12}, swa = {7}, mamba = {2};
    t.rebuild_pool(ComponentType::FULL, full.data(), full.size());
    t.rebuild_pool(ComponentType::SWA, swa.data(), swa.size());
    t.rebuild_pool(ComponentType::MAMBA, mamba.data(), mamba.size());
    assert(t.mempool_free() == 256 - 3 && t.swa_mempool_free() == 64 - 1 &&
           t.mamba_mempool_free() == 8 - 1);
    // Rebuilt slots are used but not yet in the tree.
    const HealthReport before = check_health(t);
    assert(before.full.leaked == 3 && before.swa.leaked == 1 && before.mamba.leaked == 1);

    // The tree works before the magic: the slots go in as a path.
    const std::vector<uint64_t> h = {101, 102, 103};
    assert(t.insert(h.data(), 3, full.data(), 3).error == InsertError::OK);
    assert(t.insert_swa(h.data(), 3, swa.data(), 1).error == InsertError::OK);
    assert(t.insert_mamba(h.data(), 3, mamba.data(), 1).error == InsertError::OK);
    expect_healthy(t);
    assert(throws<std::runtime_error>([&] { (void)RadixShmemTree::attach(name, ""); }));
    // Only before the first insert.
    assert(throws<std::logic_error>([&] { t.rebuild_pool(ComponentType::FULL, nullptr, 0); }));

    t.make_attachable();
    t.make_attachable();
    auto other = RadixShmemTree::attach(name, "");
    assert(other.mempool_free() == 256 - 3 && other.total_blocks() == 3);
    assert(throws<std::logic_error>([&] { other.rebuild_pool(ComponentType::FULL, nullptr, 0); }));
    assert(throws<std::logic_error>([&] { other.make_attachable(); }));
    other.detach();
    t.destroy();
    TEST_PASS();
}

static void test_rebuild_pool_checks() {
    TEST_BEGIN("rebuild_pool: after make_attachable, absent pools, bad ids");
    const char* name = "/test_prebuild_checks";
    shm_unlink(name);
    auto t = RadixShmemTree::create(name, cfg(false));   // attachable, no SWA or Mamba pool
    assert(throws<std::logic_error>([&] { t.rebuild_pool(ComponentType::FULL, nullptr, 0); }));
    t.destroy();

    auto u = RadixShmemTree::create(name, cfg(false), false);
    const int32_t id = 0;
    u.rebuild_pool(ComponentType::SWA, nullptr, 0);
    assert(throws<std::invalid_argument>([&] { u.rebuild_pool(ComponentType::SWA, &id, 1); }));
    assert(throws<std::invalid_argument>([&] { u.rebuild_pool(ComponentType::MAMBA, &id, 1); }));
    const std::vector<int32_t> dup = {4, 4};
    u.rebuild_pool(ComponentType::FULL, &id, 1);
    assert(throws<std::invalid_argument>([&] { u.rebuild_pool(ComponentType::FULL, dup.data(), 2); }));
    assert(u.mempool_free() == 256);
    expect_healthy(u);
    u.destroy();
    TEST_PASS();
}

int main() {
    printf("test_persist_rebuild\n");
    test_mempool_rebuild();
    test_mempool_rebuild_errors();
    test_pool_alignment();
    test_tree_without_magic();
    test_rebuild_pool_checks();
    return tests_report();
}
