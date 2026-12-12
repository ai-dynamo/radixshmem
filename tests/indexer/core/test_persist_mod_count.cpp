// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Persistence: ShmHeader::mod_count counts write-lock acquires, so a checkpoint can be skipped when nothing changed.

#include "test_utils.h"
#include "radix_server.h"

#include <cassert>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

using namespace radixshmem;

namespace {

std::vector<uint64_t> seq(uint64_t base, int n) {
    std::vector<uint64_t> h(n);
    for (int i = 0; i < n; i++) h[i] = base + (uint64_t)i;
    return h;
}

ShmConfig full_cfg() {
    ShmConfig c;
    c.max_nodes = 64;
    c.max_blocks = 64;
    c.register_chunk_tokens = 4;
    c.hugepage_path = "";
    return c;
}

ShmConfig aux_cfg() {
    ShmConfig c = full_cfg();
    c.component_mask = COMPONENT_MASK_ALL;
    c.swa_window_blocks = 4;
    c.mamba_state_bytes = 256;
    c.swa_max_blocks = 16;
    c.mamba_max_slots = 4;
    return c;
}

void insert_fresh(RadixShmemTree& t, const std::vector<uint64_t>& h, int n) {
    std::vector<int32_t> slots;
    assert(t.allocate_slots(n, slots) == n);
    assert(t.insert(h.data(), n, slots.data(), n, 0, true).error == InsertError::OK);
}

void publish(RadixShmemTree& t, const std::vector<uint64_t>& h, int n, ComponentType kind,
             int count) {
    std::vector<int32_t> s;
    assert(t.allocate_slots(count, s, kind) == count);
    assert(t.insert(h.data(), n, s.data(), count, 0, true, kind).error == InsertError::OK);
}

// One 8-block prefix with a 4-slot SWA lane and a Mamba checkpoint at 8.
void aux_prefix(RadixShmemTree& t, uint64_t base) {
    auto h = seq(base, 8);
    insert_fresh(t, h, 8);
    publish(t, h, 8, ComponentType::SWA, 4);
    publish(t, h, 8, ComponentType::MAMBA, 1);
}

// Under the read lock, as the checkpoint export reads it: an evictor round's +1 and -1 are not visible.
uint64_t mod_count(RadixShmemTree& t) {
    t.read_lock();
    const uint64_t v = static_cast<const ShmHeader*>(t.shm_base())->mod_count.load();
    t.read_unlock();
    return v;
}

bool wait_for(const std::function<bool()>& done, int timeout_ms) {
    for (int i = 0; i < timeout_ms; i++) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done();
}

} // namespace

// ==================================================================
static void test_writes_bump_reads_do_not() {
    TEST_BEGIN("write_lock and try_write_lock bump mod_count; reads do not");
    const char* name = "/test_pmc_bump";
    shm_unlink(name);
    auto t = RadixShmemTree::create(name, full_cfg());
    auto peer = RadixShmemTree::attach(name, "");
    assert(mod_count(t) == 0);

    std::vector<int32_t> s;
    assert(t.allocate_slots(4, s) == 4);               // write_lock once
    assert(mod_count(t) == 1);
    peer.recycle_slots(s.data(), 4);                   // an attach shares the counter
    assert(mod_count(t) == 2 && mod_count(peer) == 2);

    auto h = seq(0x1000, 8);
    insert_fresh(t, h, 8);
    const uint64_t mc = mod_count(t);
    assert(mc > 2);
    auto r = t.query_components(h.data(), 8, COMPONENT_MASK_FULL);
    assert(r.full_slots.size() == 8);
    assert(mod_count(t) == mc);                        // read lock only

    assert(t.try_evict_batch(8) == 8);                 // try_write_lock once
    assert(mod_count(t) == mc + 1);
    expect_healthy(t);
    peer.detach();
    t.destroy();
    TEST_PASS();
}

static void test_noop_eviction_keeps_mod_count() {
    TEST_BEGIN("eviction rounds that evict nothing leave mod_count as it was");
    const char* name = "/test_pmc_noop";
    shm_unlink(name);
    auto t = RadixShmemTree::create(name, aux_cfg());
    uint64_t mc = mod_count(t);
    assert(t.try_evict_batch(8) == 0);                 // empty tree
    assert(t.try_evict_component_batch(ComponentType::SWA, 4) == 0);
    assert(t.try_evict_component_batch(ComponentType::MAMBA, 1) == 0);
    assert(mod_count(t) == mc);
    aux_prefix(t, 0x9000);
    mc = mod_count(t);
    assert(t.try_evict_component_batch(ComponentType::SWA, 4) == 4);
    assert(mod_count(t) == mc + 1);
    assert(t.try_evict_batch(8) == 8);
    assert(mod_count(t) == mc + 2);
    t.destroy();
    TEST_PASS();
}

static void test_evictor_stuck_keeps_mod_count() {
    TEST_BEGIN("evictor thread: a deficit nothing can cover leaves mod_count unchanged");
    const char* name = "/test_pmc_srv";
    shm_unlink(name);
    {
        ShmConfig c = full_cfg();
        c.background_evict_ratio = 0.25f;              // FULL threshold 16 of 64
        RadixServer srv(name, c);
        auto t = RadixShmemTree::attach(name, "");
        std::vector<int32_t> s;
        assert(t.allocate_slots(50, s) == 50);         // free 14 < 16, none in the tree
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const uint64_t mc = mod_count(t);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        assert(mod_count(t) == mc);
        assert(t.mempool_free() == 14);

        // Control: once there is something to evict, the evictor runs and the count moves.
        auto h = seq(0x2000, 4);
        assert(t.insert(h.data(), 4, s.data(), 4, 0, true).error == InsertError::OK);
        assert(wait_for([&] { return t.mempool_free() == 18; }, 2000));
        assert(mod_count(t) > mc + 1);
        t.recycle_slots(s.data() + 4, 46);
        t.detach();
    }
    TEST_PASS();
}

int main() {
    printf("test_persist_mod_count\n");
    test_writes_bump_reads_do_not();
    test_noop_eviction_keeps_mod_count();
    test_evictor_stuck_keeps_mod_count();
    return tests_report();
}
