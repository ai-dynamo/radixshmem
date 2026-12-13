// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Persistence: PersistWorker triggers, failure handling and shutdown; failpoints; RadixServer wiring.

#include "test_utils.h"
#include "checkpoint_file.hpp"
#include "checkpoint_format.hpp"
#include "failpoint.hpp"
#include "health_check.h"
#include "persist_worker.hpp"
#include "radix_server.h"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace radixshmem;
using namespace radixshmem::persist;
using Outcome = Attempt::Outcome;
using Status = CheckpointExport::Status;
using std::chrono::milliseconds;
using steady = std::chrono::steady_clock;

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

const std::string kGeometry = R"({"block_size": 16, "storage_id": "worker-test"})";
constexpr uint32_t kSlots = 256;

ShmConfig shm_cfg() {
    ShmConfig c;
    c.max_nodes = kSlots;
    c.max_blocks = kSlots;
    c.register_chunk_tokens = 0;
    c.hugepage_path = "";
    return c;
}

RadixShmemTree fresh(const char* name) {
    shm_unlink(name);
    return RadixShmemTree::create(name, shm_cfg());
}

void insert_path(RadixShmemTree& t, uint64_t base, int n) {
    std::vector<uint64_t> h(n);
    for (int i = 0; i < n; i++) h[i] = base + (uint64_t)i;
    std::vector<int32_t> s;
    assert(t.allocate_slots(n, s) == n);
    assert(t.insert(h.data(), n, s.data(), n, 0, true).error == InsertError::OK);
}

// A directory under /tmp, removed with its files.
struct TempDir {
    std::string path;
    TempDir() {
        char tmpl[] = "/tmp/rsm_pw_XXXXXX";
        assert(mkdtemp(tmpl) != nullptr);
        path = tmpl;
    }
    ~TempDir() {
        if (DIR* d = opendir(path.c_str())) {
            while (dirent* e = readdir(d))
                if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0)
                    ::unlink((path + "/" + e->d_name).c_str());
            closedir(d);
        }
        ::rmdir(path.c_str());
    }
    std::string ckpt() const { return path + "/idx.ckpt"; }
    std::string tmp() const { return path + "/idx.ckpt.tmp"; }
};

WorkerConfig worker_cfg(const TempDir& d, uint64_t interval_ms = 3'600'000) {
    WorkerConfig c;
    c.dir = d.path;
    c.stem = "idx";
    c.interval_ms = interval_ms;
    c.geometry = kGeometry;
    c.index_id = "uuid-1/0";
    return c;
}

bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

PersistCounters& counters(RadixShmemTree& t) {
    return static_cast<ShmHeader*>(t.shm_base())->persist;
}

uint64_t written(RadixShmemTree& t) { return counters(t).written.load(); }

// Parses <dir>/idx.ckpt and checks its structure against a kSlots FULL pool.
std::shared_ptr<LoadedCheckpoint> load(const TempDir& d) {
    const LoadResult r = load_checkpoint(d.path, "idx");
    assert(r.status == LoadStatus::OK);
    assert(r.ckpt->check_structure(kSlots, 0, 0).empty());
    assert(r.ckpt->geometry() == kGeometry);
    return r.ckpt;
}

// Same for the bytes of a file that load_checkpoint would not read, such as a .tmp.
uint64_t node_count_of(const std::string& bytes) {
    LoadedCheckpoint ck;
    assert(ck.parse(ByteBuffer::copy_of(bytes.data(), bytes.size())).empty());
    return ck.header().node_count;
}

bool has_record(const LoadedCheckpoint& ck, uint64_t first_hash, uint32_t n) {
    for (size_t i = 0; i < ck.num_records(); i++) {
        const CkptRecord r = ck.record(i);
        if (r.hashes[0] == first_hash && r.num_blocks == n) return true;
    }
    return false;
}

TreeNode* node_of(RadixShmemTree& t, uint64_t first_hash) {
    auto* base = static_cast<char*>(t.shm_base());
    auto* nodes = reinterpret_cast<TreeNode*>(base + static_cast<ShmHeader*>(t.shm_base())->node_pool_offset);
    for (const NodeHead& h : t.node_heads())
        if (h.first_hash == first_hash) return nodes + h.tree_node_id;
    assert(false && "no node with this first hash");
    return nullptr;
}

bool wait_for(const std::function<bool()>& done, int timeout_ms) {
    for (int i = 0; i < timeout_ms; i++) {
        if (done()) return true;
        std::this_thread::sleep_for(milliseconds(1));
    }
    return done();
}

long long ms_since(steady::time_point t0) {
    return std::chrono::duration_cast<milliseconds>(steady::now() - t0).count();
}

// Runs `body` in a forked child; the exit status, or -signal.
int in_child(const std::function<void()>& body) {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        body();
        _exit(0);
    }
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
}

// Execs this binary as `--write-twice <dir>` with RADIXSHMEM_FAILPOINTS set; status as in_child.
int exec_child(const std::string& failpoints, const std::string& dir) {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        const rlimit no_core{0, 0};   // the bad-value case aborts
        setrlimit(RLIMIT_CORE, &no_core);
        setenv("RADIXSHMEM_FAILPOINTS", failpoints.c_str(), 1);
        execl("/proc/self/exe", "test_persist_worker", "--write-twice", dir.c_str(), (char*)nullptr);
        _exit(127);
    }
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
}

} // namespace

// ==================================================================
static void test_run_once_writes_and_skips() {
    TEST_BEGIN("run_once: writes the tree, skips while mod_count is unchanged");
    TempDir d;
    auto t = fresh("/rsm_pw_once");
    PersistWorker w(t, worker_cfg(d));
    assert(!w.saved_count(nullptr));
    Attempt a = w.run_once();
    assert(a.outcome == Outcome::WRITTEN && a.seq == 1 && a.nodes == 0);
    uint64_t saved = 0;
    assert(w.saved_count(&saved) && saved == a.exp.mod_count);

    // Slots held outside the tree and evictor rounds that find nothing leave mod_count alone.
    std::vector<int32_t> held;
    assert(t.allocate_slots(16, held) == 16);
    assert(w.run_once().outcome == Outcome::WRITTEN);   // the allocation took the write lock
    for (int i = 0; i < 3; i++) assert(t.try_evict_batch(8) == 0);
    a = w.run_once();
    assert(a.outcome == Outcome::SKIPPED && a.exp.mod_count == 0);   // skipped before exporting
    t.recycle_slots(held.data(), (int)held.size());

    insert_path(t, 0x100, 4);
    insert_path(t, 0x200, 3);
    a = w.run_once();
    assert(a.outcome == Outcome::WRITTEN && a.seq == 3 && a.nodes == 2 && a.blocks == 7);
    auto ck = load(d);
    assert(ck->header().node_count == 2 && ck->header().block_count == 7);
    assert(ck->header().checkpoint_seq == 3 && ck->header().index_id == "uuid-1/0");
    assert(has_record(*ck, 0x100, 4) && has_record(*ck, 0x200, 3));

    // A query touches the LRU under the read lock only.
    const std::string before = slurp(d.ckpt());
    const uint64_t h[4] = {0x100, 0x101, 0x102, 0x103};
    (void)t.query_components(h, 4, COMPONENT_MASK_FULL);
    a = w.run_once();
    assert(a.outcome == Outcome::SKIPPED && a.exp.mod_count == 0 && slurp(d.ckpt()) == before);

    insert_path(t, 0x300, 2);
    a = w.run_once();
    assert(a.outcome == Outcome::WRITTEN && a.seq == 4 && a.nodes == 3);
    assert(written(t) == 4 && counters(t).failed.load() == 0);
    assert(check_health(t).persist.written == 4);
    t.destroy();
    TEST_PASS();
}

static void test_unchanged_under_lock() {
    TEST_BEGIN("run_once: an evictor round in flight at the first check writes nothing");
    TempDir d;
    auto t = fresh("/rsm_pw_inflight");
    insert_path(t, 0x100, 4);
    PersistWorker w(t, worker_cfg(d));
    assert(w.run_once().outcome == Outcome::WRITTEN);
    uint64_t saved = 0;
    assert(w.saved_count(&saved) && saved > 0);
    const std::string before = slurp(d.ckpt());
    auto& mc = static_cast<ShmHeader*>(t.shm_base())->mod_count;
    std::atomic<int> stage{0};   // 1: write lock held, 2: run_once waits for the read lock
    std::thread evictor([&] {
        t.write_lock();   // +1, as an evictor round does
        stage = 1;
        while (stage.load() != 2) std::this_thread::sleep_for(milliseconds(1));
        mc.fetch_sub(1);  // and takes it back: nothing evicted
        t.write_unlock();
    });
    while (stage.load() != 1) std::this_thread::sleep_for(milliseconds(1));
    // give_up runs after a 100 ms wait for the lock, so the first check saw the +1.
    const Attempt a = w.run_once([&] {
        stage = 2;
        return false;
    });
    evictor.join();
    assert(a.outcome == Outcome::SKIPPED && a.exp.mod_count == saved);   // exported, then skipped
    assert(slurp(d.ckpt()) == before && written(t) == 1);
    t.destroy();
    TEST_PASS();
}

static void test_periodic_thread() {
    TEST_BEGIN("thread: writes every interval, skips when nothing changed");
    TempDir d;
    auto t = fresh("/rsm_pw_period");
    insert_path(t, 0x100, 4);
    PersistWorker w(t, worker_cfg(d, 50));
    w.start();
    assert(wait_for([&] { return written(t) == 1; }, 10000));
    assert(load(d)->header().node_count == 1);
    fp::set(fp::EXPORT, {fp::Action::SLEEP, 0});      // counts exports
    std::this_thread::sleep_for(milliseconds(400));   // 8 intervals
    assert(written(t) == 1 && fp::fired(fp::EXPORT) == 0);
    insert_path(t, 0x200, 2);
    assert(wait_for([&] { return written(t) == 2; }, 10000));
    assert(fp::fired(fp::EXPORT) >= 1);
    fp::clear_all();
    w.stop();
    assert(load(d)->header().node_count == 2);
    t.destroy();
    TEST_PASS();
}

static void test_reset_triggers() {
    TEST_BEGIN("thread: a reset writes the empty tree without waiting for the interval");
    TempDir d;
    auto t = fresh("/rsm_pw_reset");
    insert_path(t, 0x100, 4);
    PersistWorker w(t, worker_cfg(d));   // one hour
    w.start();
    std::this_thread::sleep_for(milliseconds(300));
    assert(written(t) == 0 && !exists(d.ckpt()));
    const auto t0 = steady::now();
    t.reset();
    // Far below the one-hour interval; includes two fsyncs, which are slow on a busy disk.
    assert(wait_for([&] { return written(t) == 1; }, 10000));
    assert(ms_since(t0) < 10000);
    assert(load(d)->header().node_count == 0);
    w.stop();
    t.destroy();
    TEST_PASS();
}

static void test_write_failures() {
    TEST_BEGIN("write failures: counted, old file kept, the next run writes");
    struct Case {
        const char* site;
        IoOperation op;
        int err;
    };
    const Case cases[] = {
        {fp::UNLINK, IoOperation::UNLINK, EACCES}, {fp::OPEN, IoOperation::OPEN, EROFS},
        {fp::WRITE, IoOperation::WRITE, ENOSPC},   {fp::FSYNC, IoOperation::FSYNC, EIO},
        {fp::CLOSE, IoOperation::CLOSE, EDQUOT},   {fp::RENAME, IoOperation::RENAME, EXDEV},
        {fp::DIR_FSYNC, IoOperation::DIR_FSYNC, EBADF},
    };
    for (const Case& c : cases) {
        TempDir d;
        auto t = fresh("/rsm_pw_io");
        insert_path(t, 0x100, 4);
        counters(t).restore_dropped_blocks = 7;   // written by the restore; a distinct value
        PersistWorker w(t, worker_cfg(d));
        const Attempt first = w.run_once();
        assert(first.outcome == Outcome::WRITTEN);
        const std::string old = slurp(d.ckpt());
        insert_path(t, 0x200, 2);

        // Once (twice for WRITE), so the load below does not hit it.
        fp::set(c.site, {fp::Action::ERROR, c.err, 0, c.op == IoOperation::WRITE ? 2u : 1u});
        Attempt a = w.run_once();
        assert(a.outcome == Outcome::WRITE_FAILED && a.io.failed == c.op && a.io.err == c.err);
        assert(fp::fired(c.site) == 1);
        assert(counters(t).failed.load() == 1 && counters(t).failed_in_row.load() == 1);
        assert(counters(t).last_errno.load() == c.err && written(t) == 1);
        const HealthReport::Persist hp = check_health(t).persist;
        assert(hp.written == 1 && hp.failed == 1 && hp.failed_in_row == 1 &&
               hp.last_errno == c.err && hp.restore_dropped_blocks == 7);
        assert(!exists(d.tmp()));
        uint64_t saved = 0;
        assert(w.saved_count(&saved) && saved == first.exp.mod_count);
        if (c.op == IoOperation::DIR_FSYNC)
            assert(load(d)->header().node_count == 2);   // renamed, but not known to be durable
        else
            assert(slurp(d.ckpt()) == old);
        if (c.op == IoOperation::WRITE) {
            a = w.run_once();
            assert(a.outcome == Outcome::WRITE_FAILED && counters(t).failed_in_row.load() == 2);
        }
        fp::clear_all();

        a = w.run_once();
        assert(a.outcome == Outcome::WRITTEN && a.seq == 2);
        assert(counters(t).failed_in_row.load() == 0 && written(t) == 2);
        assert(counters(t).last_errno.load() == c.err);
        assert(load(d)->header().node_count == 2 && !exists(d.tmp()));
        const HealthReport::Persist hp2 = check_health(t).persist;   // failed > failed_in_row now
        assert(hp2.written == 2 && hp2.failed == counters(t).failed.load() && hp2.failed >= 1 &&
               hp2.failed_in_row == 0 && hp2.last_errno == c.err);
        t.destroy();
    }
    TEST_PASS();
}

static void test_export_failures() {
    TEST_BEGIN("export failures: counted, lock released, no write, the next run writes");
    TempDir d;
    auto t = fresh("/rsm_pw_export");
    insert_path(t, 0x100, 4);
    PersistWorker w(t, worker_cfg(d));
    assert(w.run_once().outcome == Outcome::WRITTEN);
    uint64_t first = 0;
    assert(w.saved_count(&first));
    const std::string old = slurp(d.ckpt());
    insert_path(t, 0x200, 2);
    // Nothing below changes mod_count, so the last run writes only if no failure set saved_count.
    const auto unchanged = [&] {
        uint64_t saved = 0;
        const HealthReport h = check_health(t);
        return w.saved_count(&saved) && saved == first && h.rwlock_readers == 0 &&
               !h.rwlock_writer_held && slurp(d.ckpt()) == old && !exists(d.tmp());
    };

    // Allocation fails in reserve(), inside the export; then in the image's constructor.
    for (int left : {1, 0}) {
        counters(t).last_errno = 0;
        g_nothrow_left = left;
        const Attempt a = w.run_once();
        g_nothrow_left = -1;
        assert(a.outcome == Outcome::EXPORT_FAILED && a.exp.status == Status::NO_MEMORY);
        assert(counters(t).last_errno.load() == ENOMEM);
        assert(unchanged());
    }
    assert(counters(t).failed.load() == 2 && counters(t).failed_in_row.load() == 2);

    // A bad back-link: BAD_TREE leaves last_errno as it was.
    TreeNode* n = node_of(t, 0x200);
    const uint32_t parent = n->parent_id;
    n->parent_id = kSlots - 1;
    counters(t).last_errno = EIO;
    Attempt a = w.run_once();
    assert(a.outcome == Outcome::EXPORT_FAILED && a.exp.status == Status::BAD_TREE);
    assert(a.exp.reason.find("does not point back") != std::string::npos);
    assert(counters(t).last_errno.load() == EIO && counters(t).failed.load() == 3);
    assert(unchanged());
    n->parent_id = parent;
    const uint64_t mc = static_cast<const ShmHeader*>(t.shm_base())->mod_count.load();
    a = w.run_once();
    assert(a.outcome == Outcome::WRITTEN && a.exp.mod_count == mc);
    assert(load(d)->header().node_count == 2 && counters(t).failed_in_row.load() == 0);
    t.destroy();
    TEST_PASS();
}

static void test_shutdown() {
    TEST_BEGIN("shutdown: final checkpoint, failure keeps the old file, no endless lock wait");
    {
        TempDir d;
        auto t = fresh("/rsm_pw_final");
        PersistWorker w(t, worker_cfg(d));
        w.start();
        insert_path(t, 0x100, 4);
        assert(w.final_checkpoint().outcome == Outcome::WRITTEN);
        assert(has_record(*load(d), 0x100, 4));
        assert(w.final_checkpoint().outcome == Outcome::SKIPPED);

        insert_path(t, 0x200, 2);
        const std::string old = slurp(d.ckpt());
        fp::set(fp::WRITE, {fp::Action::ERROR, ENOSPC});
        assert(w.final_checkpoint().outcome == Outcome::WRITE_FAILED);
        fp::clear_all();
        assert(slurp(d.ckpt()) == old && !exists(d.tmp()));
        t.destroy();
    }
    {
        // A writer that never unlocks, like a client killed inside the write lock.
        TempDir d;
        auto t = fresh("/rsm_pw_stuck");
        insert_path(t, 0x100, 4);
        PersistWorker w(t, worker_cfg(d, 50));
        std::atomic<int> stage{0};   // 1: locked, 2: unlock
        std::thread writer([&] {
            t.write_lock();
            stage = 1;
            while (stage.load() != 2) std::this_thread::sleep_for(milliseconds(1));
            t.write_unlock();
        });
        while (stage.load() != 1) std::this_thread::sleep_for(milliseconds(1));
        w.start();
        std::this_thread::sleep_for(milliseconds(200));   // the first run waits for the lock
        auto t0 = steady::now();
        w.stop();
        assert(ms_since(t0) < 2000);   // one 100 ms step, not the writer's lifetime
        t0 = steady::now();
        assert(w.final_checkpoint(milliseconds(300)).outcome == Outcome::GAVE_UP);
        const long long waited = ms_since(t0);
        assert(waited >= 300 && waited < 3000);
        assert(counters(t).failed.load() == 0 && !exists(d.ckpt()));
        stage = 2;
        writer.join();
        assert(w.run_once().outcome == Outcome::WRITTEN);
        t.destroy();
    }
    TEST_PASS();
}

static void test_failpoint_rules() {
    TEST_BEGIN("failpoints: syntax, skip and times, unknown sites, sleep");
    fp::set_from_string("ckpt.write=error:28@1*2");
    assert(fp::hit(fp::WRITE) == 0 && fp::hit(fp::WRITE) == 28 && fp::hit(fp::WRITE) == 28);
    assert(fp::hit(fp::WRITE) == 0 && fp::fired(fp::WRITE) == 2);
    assert(fp::detail::g_armed.load() == 0);   // disarmed itself after two firings
    fp::set_from_string(" ckpt.fsync=error:5*1 ; ckpt.unlink=error:13 ;");
    assert(fp::hit(fp::FSYNC) == 5 && fp::hit(fp::FSYNC) == 0 && fp::hit(fp::UNLINK) == 13);
    fp::clear(fp::UNLINK);
    assert(fp::hit(fp::UNLINK) == 0 && fp::fired(fp::UNLINK) == 0);
    fp::clear_all();
    assert(fp::detail::g_armed.load() == 0);

    for (const char* bad : {"ckpt.write", "ckpt.write=error", "ckpt.write=error:0",
                            "ckpt.write=boom:1", "ckpt.write=error:x", "ckpt.write=error:5@1@2",
                            "ckpt.write=error:5*", "ckpt.write=exit:256",
                            "ckpt.write=error:28;ckpt.nope=error:5"}) {
        bool threw = false;
        try {
            fp::set_from_string(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
        assert(fp::detail::g_armed.load() == 0 && fp::hit(fp::WRITE) == 0);   // none was set
    }
    bool threw = false;
    try {
        fp::set("ckpt.nope", {fp::Action::EXIT, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    fp::set(fp::EXPORT, {fp::Action::SLEEP, 50});
    const auto t0 = steady::now();
    assert(fp::hit(fp::EXPORT) == 0 && ms_since(t0) >= 50);
    fp::clear_all();
    TEST_PASS();
}

static void test_kill_points() {
    TEST_BEGIN("kill points: before and after rename, after a failure, during export");
    TempDir d;
    auto t = fresh("/rsm_pw_kill");
    insert_path(t, 0x100, 4);
    PersistWorker w(t, worker_cfg(d));
    assert(w.run_once().outcome == Outcome::WRITTEN);
    const std::string old = slurp(d.ckpt());
    insert_path(t, 0x200, 2);
    const auto run_in_child = [&](std::initializer_list<std::pair<const char*, fp::Spec>> sites) {
        return in_child([&] {
            for (const auto& [site, spec] : sites) fp::set(site, spec);
            PersistWorker child(t, worker_cfg(d));
            child.run_once();
        });
    };

    // Before rename: the complete .tmp and the old .ckpt; the next load drops the .tmp.
    assert(run_in_child({{fp::BEFORE_RENAME, {fp::Action::EXIT, 77}}}) == 77);
    assert(slurp(d.ckpt()) == old && node_count_of(slurp(d.tmp())) == 2);
    assert(load(d)->header().node_count == 1 && !exists(d.tmp()));

    // After a counted failure: the counters are in the shared header.
    assert(run_in_child({{fp::WRITE, {fp::Action::ERROR, ENOSPC}},
                         {fp::AFTER_FAILURE, {fp::Action::EXIT, 79}}}) == 79);
    assert(counters(t).failed.load() == 1 && counters(t).last_errno.load() == ENOSPC);
    assert(slurp(d.ckpt()) == old && !exists(d.tmp()));

    // After rename: the new file, before the directory fsync.
    assert(run_in_child({{fp::AFTER_RENAME, {fp::Action::EXIT, 78}}}) == 78);
    assert(load(d)->header().node_count == 2 && !exists(d.tmp()));

    // During export: the child dies holding the read lock, so writers wait forever.
    insert_path(t, 0x300, 1);
    assert(run_in_child({{fp::EXPORT, {fp::Action::EXIT, 80}}}) == 80);
    assert(check_health(t).rwlock_readers == 1 && !t.try_write_lock());
    assert(load(d)->header().node_count == 2);
    t.destroy();
    TEST_PASS();
}

static void test_env_failpoints() {
    TEST_BEGIN("RADIXSHMEM_FAILPOINTS: armed at load; a bad value aborts");
    TempDir d;
    assert(exec_child("ckpt.before_rename=exit:77@1", d.path) == 77);
    assert(exists(d.ckpt()) && exists(d.tmp()));   // the first write passed, the second stopped
    TempDir e;
    assert(exec_child("", e.path) == 0 && exists(e.ckpt()) && !exists(e.tmp()));
    assert(exec_child("ckpt.nope=error:5", e.path) == -SIGABRT);
    TEST_PASS();
}

static void test_server_wiring() {
    TEST_BEGIN("RadixServer: worker skips a stuck evictor, final checkpoint, rejections");
    {
        TempDir d;
        RadixServerConfig sc;
        sc.name = "/rsm_pw_srv";
        sc.shm = shm_cfg();
        sc.shm.background_evict_ratio = 0.25f;   // FULL threshold 64 of 256
        sc.persist = worker_cfg(d, 50);
        shm_unlink(sc.name.c_str());
        {
            RadixServer srv(sc);
            assert(srv.bootstrap());
            auto t = RadixShmemTree::attach(sc.name, "");
            assert(wait_for([&] { return written(t) == 1; }, 10000));   // the empty tree
            std::vector<int32_t> held;
            assert(t.allocate_slots(200, held) == 200);   // free 56 < 64, nothing to evict
            assert(wait_for([&] { return written(t) == 2; }, 10000));
            std::this_thread::sleep_for(milliseconds(500));
            assert(written(t) == 2);

            // Once there is something to evict, the count moves and the worker writes again.
            const uint64_t h[4] = {0x500, 0x501, 0x502, 0x503};
            assert(t.insert(h, 4, held.data(), 4, 0, true).error == InsertError::OK);
            assert(wait_for([&] { return written(t) >= 3; }, 10000));
            HealthReport rep;
            srv.check_health(&rep);
            assert(rep.persist.written >= 3 && rep.persist.failed == 0);
            t.recycle_slots(held.data() + 4, 196);
            t.detach();
        }
        assert(!exists(d.tmp()));
        load(d);
    }
    {
        // The interval never comes; the destructor writes the last state.
        TempDir d;
        RadixServerConfig sc;
        sc.name = "/rsm_pw_srv2";
        sc.shm = shm_cfg();
        sc.persist = worker_cfg(d);
        shm_unlink(sc.name.c_str());
        {
            RadixServer srv(sc);
            assert(srv.bootstrap());
            auto t = RadixShmemTree::attach(sc.name, "");
            insert_path(t, 0xA00, 2);
            t.detach();
            assert(!exists(d.ckpt()));
        }
        assert(has_record(*load(d), 0xA00, 2));
    }
    {
        TempDir d;
        // The server outlives the throw, so an empty shm_name() shows that no region was made.
        const auto rejects = [](RadixServerConfig sc, const char* why) {
            sc.shm = shm_cfg();
            RadixServer srv(sc);
            std::string what;
            try {
                srv.bootstrap();
            } catch (const std::exception& e) {
                what = e.what();
            }
            return what.find(why) != std::string::npos && srv.shm_name().empty();
        };
        RadixServerConfig sc;
        sc.name = "/rsm_pw_srv3";
        sc.persist = worker_cfg(d);
        sc.expected_min_nodes = 2;
        assert(rejects(sc, "not supported in cluster mode"));
        sc.expected_min_nodes = 0;
        sc.persist.stem = "a/b";
        assert(rejects(sc, "persist: stem"));
        sc.persist.stem = "idx";
        for (uint64_t ms : {uint64_t(0), MAX_INTERVAL_MS + 1}) {
            sc.persist.interval_ms = ms;
            assert(rejects(sc, "persist: interval_ms"));
        }
    }
    for (const char* name : {"/dev/shm/rsm_pw_srv.lock", "/dev/shm/rsm_pw_srv2.lock"})
        ::unlink(name);
    TEST_PASS();
}

int main(int argc, char** argv) {
    if (argc == 3 && strcmp(argv[1], "--write-twice") == 0) {
        const CkptMeta meta{kGeometry, "env", 1, 1};
        for (int i = 0; i < 2; i++)
            if (!write_empty_checkpoint(argv[2], "idx", meta).ok()) return 1;
        return 0;
    }
    printf("test_persist_worker\n");
    test_run_once_writes_and_skips();
    test_unchanged_under_lock();
    test_periodic_thread();
    test_reset_triggers();
    test_write_failures();
    test_export_failures();
    test_shutdown();
    test_failpoint_rules();
    test_kill_points();
    test_env_failpoints();
    test_server_wiring();
    return tests_report();
}
