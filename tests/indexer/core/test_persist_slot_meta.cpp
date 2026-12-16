// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Slot meta file: format, header checks, loading, the writer, and the check of checkpoint records
// against it (design 6.1, 6.4 step 4).

#include "checkpoint_format.hpp"
#include "crc32c.hpp"
#include "failpoint.hpp"
#include "slot_meta.hpp"
#include "test_utils.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace radixshmem;
using namespace radixshmem::persist;

namespace {

using Bytes = std::vector<uint8_t>;
constexpr int F = (int)ComponentType::FULL;
constexpr int S = (int)ComponentType::SWA;
constexpr int M = (int)ComponentType::MAMBA;
const std::string kStore = "store-A";
const PoolSlots kPools = {1000, 64, 3};

bool contains(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

struct TempDir {
    std::string path;
    TempDir() {
        char tmpl[] = "/tmp/radixshmem_meta_XXXXXX";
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

bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

uint64_t file_size(const std::string& p) {
    struct stat st;
    assert(::stat(p.c_str(), &st) == 0);
    return (uint64_t)st.st_size;
}

Bytes read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    assert(f);
    Bytes b;
    uint8_t buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
    fclose(f);
    return b;
}

void write_file(const std::string& p, const Bytes& b) {
    FILE* f = fopen(p.c_str(), "wb");
    assert(f);
    assert(fwrite(b.data(), 1, b.size(), f) == b.size());
    fclose(f);
}

uint32_t get32(const Bytes& b, size_t off) {
    uint32_t v;
    std::memcpy(&v, b.data() + off, 4);
    return v;
}
uint64_t get64(const Bytes& b, size_t off) {
    uint64_t v;
    std::memcpy(&v, b.data() + off, 8);
    return v;
}
void put32(Bytes& b, size_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); }
void put64(Bytes& b, size_t off, uint64_t v) { std::memcpy(b.data() + off, &v, 8); }
void recrc(Bytes& b) { put32(b, META_OFF_CRC, crc32c(0, b.data(), META_OFF_CRC)); }
size_t pool_off(int k) { return META_OFF_POOLS + (size_t)k * META_POOL_LEN; }

void create(const std::string& path, const std::string& id = kStore,
            const PoolSlots& pools = kPools) {
    const IoResult r = create_slot_meta(path, id, pools);
    assert(r.ok());
}

template <class E>
bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

// ---- checkpoint records ----

struct Rec {
    uint32_t parent, n;
    int32_t  mamba;
    std::vector<uint64_t> hashes;
    std::vector<int32_t>  full, swa;
};

LoadedCheckpoint build(const std::vector<Rec>& recs, const PoolSlots& pools) {
    const std::string geometry = "{}";
    CheckpointImage img(geometry.size());
    for (const Rec& r : recs) {
        uint8_t* tail = img.add_record(r.parent, r.n, 1000, r.mamba);
        std::memcpy(tail, r.hashes.data(), 8ull * r.n);
        std::memcpy(tail + 8ull * r.n, r.full.data(), 4ull * r.n);
        std::memcpy(tail + 12ull * r.n, r.swa.data(), 4ull * r.n);
    }
    CkptMeta meta;
    meta.geometry = geometry;
    img.finish(meta);
    LoadedCheckpoint ck;
    std::string why = ck.parse(ByteBuffer::copy_of(img.data(), img.size()));
    assert(why.empty());
    why = ck.check_structure((uint32_t)pools[F], (uint32_t)pools[S], (uint32_t)pools[M]);
    assert(why.empty());
    return ck;
}

// Entries equal to the hash of every block of recs.
SlotMetaArrays matching(const std::vector<Rec>& recs, const PoolSlots& pools) {
    SlotMetaArrays a;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) a.pool[k].assign(pools[k], 0);
    for (const Rec& r : recs) {
        for (uint32_t i = 0; i < r.n; i++) {
            a.pool[F][r.full[i]] = r.hashes[i];
            if (r.swa[i] != -1) a.pool[S][r.swa[i]] = r.hashes[i];
        }
        if (r.mamba != -1) a.pool[M][r.mamba] = r.hashes[r.n - 1];
    }
    return a;
}

// Design 6.3 example: A[h1 h2 h3] with children B[h4 h5], C[h6]; D[h7 h8]; SWA window 1 block.
std::vector<Rec> example() {
    return {
        {CKPT_ROOT_PARENT, 3, -1, {1, 2, 3}, {995, 996, 997}, {-1, -1, -1}},
        {0, 2, -1, {4, 5}, {998, 999}, {-1, 99}},
        {0, 1, -1, {6}, {994}, {98}},
        {CKPT_ROOT_PARENT, 2, -1, {7, 8}, {992, 993}, {-1, 97}},
    };
}

uint64_t pool_total(const MetaCheck& m, const MetaDrops& d, int k) {
    return m.kept_slots[k] + d.mismatch[k] + d.cascade[k] + (k == F ? d.zero_hash : 0);
}

} // namespace

static void test_create_layout() {
    TEST_BEGIN("create: header bytes, array layout, zero entries");
    TempDir d;
    const std::string p = d.file("a.meta");
    create(p);
    assert(!exists(p + ".tmp"));
    const Bytes b = read_file(p);
    // FULL at 4096 (8000 B, ends 12096), SWA at 12288 (512 B), MAMBA at 16384 (24 B).
    assert(b.size() == 16384 + 24 && file_size(p) == b.size());
    assert(std::memcmp(b.data(), "RSSLMETA", 8) == 0);
    assert(get32(b, META_OFF_VERSION) == 1 && get32(b, META_OFF_HEADER_LEN) == 4096);
    assert(get32(b, META_OFF_STORAGE_ID_LEN) == kStore.size() && get32(b, META_OFF_RESERVED) == 0);
    assert(std::memcmp(b.data() + META_OFF_STORAGE_ID, kStore.data(), kStore.size()) == 0);
    for (size_t i = META_OFF_STORAGE_ID + kStore.size(); i < META_OFF_CRC; i++)
        if (i < META_OFF_POOLS || i >= META_OFF_PAD) assert(b[i] == 0);
    const uint64_t offs[] = {4096, 12288, 16384};
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        assert(get64(b, pool_off(k)) == kPools[k] && get64(b, pool_off(k) + 8) == offs[k]);
    assert(get32(b, META_OFF_CRC) == crc32c(0, b.data(), META_OFF_CRC));
    for (size_t i = META_HEADER_LEN; i < b.size(); i++) assert(b[i] == 0);

    MetaHeader h;
    assert(parse_meta_header(b.data(), b.size(), h).empty());
    assert(h.storage_id == kStore && h.num_slots == kPools);
    assert(h.array_offset == (PoolSlots{4096, 12288, 16384}));
    MetaLoadResult r = load_slot_meta(p, kStore, kPools);
    assert(r.status == MetaStatus::OK && r.err == 0);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        assert(r.arrays.pool[k].size() == kPools[k]);
        for (uint64_t v : r.arrays.pool[k]) assert(v == 0);
    }

    // Absent pools take offset 0 and no space; the next array follows the previous one.
    create(p, kStore, {100, 0, 5});
    const Bytes b2 = read_file(p);
    assert(b2.size() == 8192 + 40);
    assert(get64(b2, pool_off(S)) == 0 && get64(b2, pool_off(S) + 8) == 0);
    assert(get64(b2, pool_off(M) + 8) == 8192);
    assert(load_slot_meta(p, kStore, {100, 0, 5}).status == MetaStatus::OK);
    create(p, kStore, {0, 0, 0});
    assert(file_size(p) == 4096 && load_slot_meta(p, kStore, {0, 0, 0}).status == MetaStatus::OK);

    // Re-creating replaces the file; a 255-byte storage_id fits, NUL terminated in the field.
    const std::string id255(255, 'x');
    create(p, id255, kPools);
    assert(read_file(p)[META_OFF_STORAGE_ID + 255] == 0);
    assert(load_slot_meta(p, id255, kPools).status == MetaStatus::OK);
    assert(!exists(p + ".tmp"));

    assert(throws<std::invalid_argument>([&] { create_slot_meta(p, "", kPools); }));
    assert(throws<std::invalid_argument>(
        [&] { create_slot_meta(p, std::string(256, 'x'), kPools); }));
    assert(throws<std::invalid_argument>(
        [&] { load_slot_meta(p, std::string(256, 'x'), kPools); }));
    assert(throws<std::invalid_argument>(
        [&] { create_slot_meta(p, kStore, {META_MAX_SLOTS + 1, 0, 0}); }));
    assert(throws<std::invalid_argument>([&] { load_slot_meta(p, "", kPools); }));
    assert(throws<std::invalid_argument>(
        [&] { load_slot_meta(p, kStore, {META_MAX_SLOTS + 1, 0, 0}); }));
    // A directory that does not exist.
    const IoResult bad = create_slot_meta(d.file("no/such/dir.meta"), kStore, kPools);
    assert(bad.failed == IoOperation::OPEN && bad.err == ENOENT);
    TEST_PASS();
}

static void test_invalidate_all() {
    TEST_BEGIN("invalidate_all: partial error, retry, all pools and existing handles");
    TempDir d;
    const std::string path = d.file("clear.meta");
    const PoolSlots sizes = {16385, 7, 3};
    create(path, kStore, sizes);
    const Bytes empty = read_file(path);
    SlotMetaWriter owner(path), worker(path);
    worker.publish(ComponentType::FULL, 0, 1);
    worker.publish(ComponentType::FULL, 8192, 2);
    worker.publish(ComponentType::FULL, sizes[F] - 1, 3);
    worker.publish(ComponentType::SWA, sizes[S] - 1, 4);
    worker.publish(ComponentType::MAMBA, sizes[M] - 1, 5);
    fp::set(fp::META_CLEAR, {fp::Action::ERROR, EIO, 1, 1});
    assert(throws<std::system_error>([&] { owner.invalidate_all(); }));
    fp::clear_all();
    assert(worker.read(ComponentType::FULL, 0) == 0);
    assert(worker.read(ComponentType::MAMBA, sizes[M] - 1) == 5);
    owner.invalidate_all();
    assert(read_file(path) == empty);
    assert(worker.read(ComponentType::MAMBA, sizes[M] - 1) == 0);
    worker.publish(ComponentType::FULL, 0, 42);
    assert(owner.read(ComponentType::FULL, 0) == 42);
    assert(load_slot_meta(path, kStore, sizes).arrays.pool[F][0] == 42);
    TEST_PASS();
}

static void test_writer() {
    TEST_BEGIN("writer: 8-byte entries, bounds, header untouched, concurrent writers");
    TempDir d;
    const std::string p = d.file("w.meta");
    create(p);
    Bytes header = read_file(p);
    header.resize(META_HEADER_LEN);
    {
        SlotMetaWriter w(p);
        assert(w.header().storage_id == kStore && w.header().num_slots == kPools);
        w.publish(ComponentType::FULL, 0, 0xA1);
        w.publish(ComponentType::FULL, 999, 0xA2);
        w.publish(ComponentType::SWA, 63, 0xB1);
        w.publish(ComponentType::MAMBA, 2, 0xC1);
        w.publish(ComponentType::FULL, 5, 0xA3);
        w.invalidate(ComponentType::FULL, 5);
        w.sync();
        assert(w.read(ComponentType::FULL, 0) == 0xA1 && w.read(ComponentType::FULL, 5) == 0);
        assert(throws<std::out_of_range>([&] { w.publish(ComponentType::FULL, 1000, 1); }));
        assert(throws<std::out_of_range>([&] { w.invalidate(ComponentType::MAMBA, 3); }));
        assert(throws<std::out_of_range>([&] { w.read(ComponentType::SWA, 64); }));
        assert(throws<std::invalid_argument>([&] { w.publish(ComponentType::FULL, 1, 0); }));
    }
    const Bytes after = read_file(p);
    assert(std::equal(header.begin(), header.end(), after.begin()));
    MetaLoadResult r = load_slot_meta(p, kStore, kPools);
    assert(r.status == MetaStatus::OK);
    assert(r.arrays.pool[F][0] == 0xA1 && r.arrays.pool[F][999] == 0xA2);
    assert(r.arrays.pool[F][5] == 0);
    assert(r.arrays.pool[S][63] == 0xB1 && r.arrays.pool[M][2] == 0xC1);
    assert(get64(after, 4096 + 8 * 999) == 0xA2);   // where the format puts it

    // Absent pool.
    const std::string p2 = d.file("w2.meta");
    create(p2, kStore, {10, 0, 0});
    {
        SlotMetaWriter w(p2);
        w.publish(ComponentType::FULL, 9, 1);
        w.invalidate_all();
        assert(w.read(ComponentType::FULL, 9) == 0);
        assert(throws<std::out_of_range>([&] { w.publish(ComponentType::SWA, 0, 1); }));
    }
    // Files that are not slot meta files.
    write_file(d.file("junk"), Bytes(5000, 7));
    assert(throws<std::runtime_error>([&] { SlotMetaWriter w(d.file("junk")); }));
    write_file(d.file("short"), Bytes(10, 0));
    assert(throws<std::runtime_error>([&] { SlotMetaWriter w(d.file("short")); }));
    assert(throws<std::system_error>([&] { SlotMetaWriter w(d.file("missing")); }));

    // Two processes write neighbouring entries of the same pages; no write undoes another's.
    constexpr int kProcs = 2, kRounds = 50;
    pid_t kids[kProcs];
    for (int c = 0; c < kProcs; c++) {
        kids[c] = fork();
        assert(kids[c] >= 0);
        if (kids[c] == 0) {
            SlotMetaWriter w(p);
            for (int round = 0; round < kRounds; round++)
                for (uint64_t s = (uint64_t)c; s < 1000; s += kProcs) {
                    w.invalidate(ComponentType::FULL, s);
                    w.publish(ComponentType::FULL, s, ((uint64_t)round << 32) | (s + 1));
                }
            _exit(0);
        }
    }
    for (pid_t k : kids) {
        int status = 0;
        assert(waitpid(k, &status, 0) == k && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    r = load_slot_meta(p, kStore, kPools);
    assert(r.status == MetaStatus::OK);
    for (uint64_t s = 0; s < 1000; s++)
        assert(r.arrays.pool[F][s] == (((uint64_t)(kRounds - 1) << 32) | (s + 1)));
    TEST_PASS();
}

static void test_header_checks() {
    TEST_BEGIN("header: each bad field, other storage or pool size -> MISMATCH");
    TempDir d;
    const std::string base_path = d.file("base.meta");
    create(base_path);
    const Bytes base = read_file(base_path);
    const std::string p = d.file("m.meta");

    // Writes base with `edit` applied (and the crc redone unless keep_crc), loads, returns reason.
    const auto mismatch = [&](const std::function<void(Bytes&)>& edit, bool keep_crc = false) {
        Bytes b = base;
        edit(b);
        if (!keep_crc) recrc(b);
        write_file(p, b);
        const MetaLoadResult r = load_slot_meta(p, kStore, kPools);
        assert(r.status == MetaStatus::MISMATCH && r.err == 0);
        for (const auto& a : r.arrays.pool) assert(a.empty());
        assert(contains(r.reason, p.c_str()));
        MetaHeader h;   // the same verdict without the file
        if (b.size() >= META_HEADER_LEN) {
            const std::string why = parse_meta_header(b.data(), b.size(), h);
            assert(why.empty() || contains(r.reason, why.c_str()));
        }
        return r.reason;
    };

    assert(contains(mismatch([](Bytes& b) { b[3] = 'X'; }, true), "bad magic"));
    assert(contains(mismatch([](Bytes& b) { put32(b, META_OFF_VERSION, 2); }), "format_version"));
    assert(contains(mismatch([](Bytes& b) { put32(b, META_OFF_HEADER_LEN, 8192); }), "header_len"));
    assert(contains(mismatch([](Bytes& b) { b[2000] = 1; }, true), "crc"));
    assert(contains(mismatch([](Bytes& b) { b[META_OFF_CRC] ^= 1; }, true), "crc"));
    assert(contains(mismatch([](Bytes& b) { put32(b, META_OFF_RESERVED, 1); }), "reserved"));
    assert(contains(mismatch([](Bytes& b) { put32(b, META_OFF_STORAGE_ID_LEN, 0); }),
                    "storage_id_len"));
    assert(contains(mismatch([](Bytes& b) { put32(b, META_OFF_STORAGE_ID_LEN, 256); }),
                    "storage_id_len"));
    assert(contains(mismatch([](Bytes& b) { b[META_OFF_STORAGE_ID + 200] = 'x'; }),
                    "NUL padded"));
    assert(contains(mismatch([](Bytes& b) { b[META_OFF_PAD] = 1; }), "padding"));
    assert(contains(mismatch([](Bytes& b) { b[META_OFF_CRC - 1] = 1; }), "padding"));
    // A storage_id_len that hides a byte of the id reads as another storage.
    assert(contains(mismatch([](Bytes& b) {
               put32(b, META_OFF_STORAGE_ID_LEN, 6);
               b[META_OFF_STORAGE_ID + 6] = 0;
           }),
           "storage_id is 'store-'"));
    // Pool entries.
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(S), 0); }),
                    "SWA pool has no slots but array_offset"));
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(F) + 8, 4097); }),
                    "multiple of 4096"));
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(F) + 8, 0); }), "inside the header"));
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(F), 1ull << 62); }), "overflows"));
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(S) + 8, 8192); }),
                    "FULL and SWA arrays overlap"));
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(M) + 8, 4096); }),
                    "FULL and MAMBA arrays overlap"));
    assert(contains(mismatch([](Bytes& b) { put64(b, pool_off(M) + 8, 24576); }),
                    "shorter than the MAMBA array"));
    // File length.
    assert(contains(mismatch([](Bytes& b) { b.resize(b.size() - 1); }, true),
                    "shorter than the MAMBA array"));
    assert(contains(mismatch([](Bytes& b) { b.resize(100); }, true), "shorter than the header"));
    assert(contains(mismatch([](Bytes& b) { b.clear(); }, true), "shorter than the header"));
    // This run's storage and pool sizes.
    const auto against = [&](const std::string& id, const PoolSlots& pools) {
        const MetaLoadResult r = load_slot_meta(base_path, id, pools);
        assert(r.status == MetaStatus::MISMATCH);
        return r.reason;
    };
    assert(contains(against("store-B", kPools),
                    "storage_id is 'store-A', this run's is 'store-B'"));
    assert(contains(against("store-AA", kPools), "storage_id"));
    assert(contains(against(kStore, {999, 64, 3}), "FULL pool has 1000 slots, this run's has 999"));
    assert(contains(against(kStore, {1000, 0, 3}), "SWA pool has 64 slots, this run's has 0"));
    assert(contains(against(kStore, {1000, 64, 4}), "MAMBA pool has 3 slots, this run's has 4"));

    // A file longer than its arrays is fine.
    Bytes longer = base;
    longer.resize(base.size() + 5000, 0xEE);
    write_file(p, longer);
    assert(load_slot_meta(p, kStore, kPools).status == MetaStatus::OK);
    TEST_PASS();
}

static void test_other_layouts() {
    TEST_BEGIN("layouts: arrays out of pool order, with a gap, touching");
    TempDir d;
    const std::string p = d.file("l.meta");
    const PoolSlots pools = {512, 64, 3};   // FULL is exactly 4096 bytes
    create(p, kStore, pools);
    // A layout a client may write itself: MAMBA first, a gap, FULL, then SWA right after FULL.
    const uint64_t off[NUM_COMPONENT_TYPES] = {12288, 16384, 4096};
    Bytes b = read_file(p);
    b.resize(META_HEADER_LEN);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) put64(b, pool_off(k) + 8, off[k]);
    recrc(b);
    b.resize(16384 + 8 * 64, 0);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        put64(b, off[k], 0x100 + k);                          // first entry
        put64(b, off[k] + 8 * (pools[k] - 1), 0x200 + k);     // last entry
    }
    write_file(p, b);
    MetaLoadResult r = load_slot_meta(p, kStore, pools);
    assert(r.status == MetaStatus::OK);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const std::vector<uint64_t>& a = r.arrays.pool[k];
        assert(a.size() == pools[k] && a.front() == 0x100u + k && a.back() == 0x200u + k);
        for (size_t i = 1; i + 1 < a.size(); i++) assert(a[i] == 0);
    }
    {
        SlotMetaWriter w(p);
        assert(w.header().array_offset == (PoolSlots{12288, 16384, 4096}));
        w.publish(ComponentType::FULL, 1, 0x301);
        w.publish(ComponentType::SWA, 1, 0x302);
        w.publish(ComponentType::MAMBA, 1, 0x303);
        assert(w.read(ComponentType::MAMBA, 2) == 0x202);
    }
    const Bytes after = read_file(p);
    assert(get64(after, 12288 + 8) == 0x301 && get64(after, 16384 + 8) == 0x302);
    assert(get64(after, 4096 + 8) == 0x303);
    // create_slot_meta itself puts arrays end to end when a pool is a multiple of 512 slots.
    create(p, kStore, {512, 512, 1});
    const Bytes c = read_file(p);
    assert(get64(c, pool_off(S) + 8) == 8192 && get64(c, pool_off(M) + 8) == 12288);
    assert(load_slot_meta(p, kStore, {512, 512, 1}).status == MetaStatus::OK);
    TEST_PASS();
}

static void test_load_errors() {
    TEST_BEGIN("load: absent, not a regular file, I/O errors, shrinking file");
    TempDir d;
    const std::string p = d.file("e.meta");
    MetaLoadResult r = load_slot_meta(p, kStore, kPools);
    assert(r.status == MetaStatus::ABSENT && r.err == 0 && contains(r.reason, p.c_str()));

    assert(::mkdir(d.file("dir").c_str(), 0755) == 0);
    r = load_slot_meta(d.file("dir"), kStore, kPools);
    assert(r.status == MetaStatus::IO_ERROR && r.err == EINVAL);
    ::rmdir(d.file("dir").c_str());
    assert(::mkfifo(d.file("fifo").c_str(), 0644) == 0);
    const auto t0 = std::chrono::steady_clock::now();
    r = load_slot_meta(d.file("fifo"), kStore, kPools);   // no writer: must not block
    assert(r.status == MetaStatus::IO_ERROR && r.err == EINVAL);
    assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));

    create(p);
    struct Case {
        const char* site;
        uint32_t skip;
        int err;
    };
    // meta.read fires for the header, then for the FULL, SWA and MAMBA arrays.
    const Case cases[] = {{fp::META_OPEN, 0, EACCES}, {fp::META_FSTAT, 0, EIO},
                          {fp::META_READ, 0, EIO},    {fp::META_READ, 1, EIO},
                          {fp::META_READ, 3, ENOMEM}};
    for (const Case& c : cases) {
        fp::set(c.site, {fp::Action::ERROR, c.err, c.skip, 1});
        r = load_slot_meta(p, kStore, kPools);
        assert(r.status == MetaStatus::IO_ERROR && r.err == c.err && fp::fired(c.site) == 1);
        for (const auto& a : r.arrays.pool) assert(a.empty());
        fp::clear_all();
    }
    fp::set(fp::META_OPEN, {fp::Action::ERROR, ENOENT, 0, 1});
    assert(load_slot_meta(p, kStore, kPools).status == MetaStatus::ABSENT);
    fp::clear_all();
    // The checkpoint's sites do not fire on the meta file.
    for (const char* s : {fp::OPEN, fp::FSTAT, fp::READ}) fp::set(s, {fp::Action::ERROR, EIO});
    assert(load_slot_meta(p, kStore, kPools).status == MetaStatus::OK);
    assert(fp::fired(fp::OPEN) == 0 && fp::fired(fp::READ) == 0);
    fp::clear_all();

    // Truncated between the fstat and the array read.
    fp::set(fp::META_READ, {fp::Action::SLEEP, 300, 1, 1});
    std::thread cutter([&] {
        while (fp::fired(fp::META_READ) == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        assert(::truncate(p.c_str(), META_HEADER_LEN + 100) == 0);
    });
    r = load_slot_meta(p, kStore, kPools);
    cutter.join();
    fp::clear_all();
    assert(r.status == MetaStatus::MISMATCH && contains(r.reason, "shrank"));
    assert(fp::detail::g_armed.load() == 0);
    TEST_PASS();
}

static void test_design_example() {
    TEST_BEGIN("design 6.4 step 4 example: slot 996 rewritten");
    const std::vector<Rec> recs = example();
    const PoolSlots pools = {1000, 100, 0};
    const LoadedCheckpoint ck = build(recs, pools);

    SlotMetaArrays meta = matching(recs, pools);
    MetaCheck m = check_against_meta(ck, meta);
    assert((m.kept == std::vector<uint32_t>{3, 2, 1, 2}));
    assert((m.first_block == std::vector<uint64_t>{0, 3, 5, 6}));
    assert((m.swa_kept == std::vector<uint8_t>{0, 0, 0, 0, 1, 1, 0, 1}));
    assert((m.mamba_kept == std::vector<uint8_t>{0, 0, 0, 0}));
    assert(m.kept_slots == (PoolSlots{8, 3, 0}) && m.dropped.total() == 0);

    meta.pool[F][996] = 0xDEAD;
    m = check_against_meta(ck, meta);
    // A keeps [h1]; B and C go with A's cut; D is whole with SWA slot 97.
    assert((m.kept == std::vector<uint32_t>{1, 0, 0, 2}));
    assert((m.swa_kept == std::vector<uint8_t>{0, 0, 0, 0, 0, 0, 0, 1}));
    assert(m.kept_slots == (PoolSlots{3, 1, 0}));
    const MetaDrops& dr = m.dropped;
    assert(dr.mismatch == (PoolSlots{1, 0, 0}) && dr.zero_hash == 0);
    assert(dr.cascade == (PoolSlots{4, 2, 0}) && dr.total() == 7);   // 997; 998 999; 994; 99, 98
    TEST_PASS();
}

static void test_cut_points() {
    TEST_BEGIN("cuts: first/middle/last block, SWA and Mamba alone, hash 0");
    // R0 [11 12 13 14], SWA on every block, Mamba 0; child R1 [15 16], SWA on 16, Mamba 1.
    const std::vector<Rec> recs = {
        {CKPT_ROOT_PARENT, 4, 0, {11, 12, 13, 14}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {0, 2, 1, {15, 16}, {4, 5}, {-1, 4}},
    };
    const PoolSlots pools = {10, 10, 4};
    const LoadedCheckpoint ck = build(recs, pools);
    const SlotMetaArrays good = matching(recs, pools);
    const auto run = [&](const std::function<void(SlotMetaArrays&)>& edit) {
        SlotMetaArrays a = good;
        edit(a);
        MetaCheck m = check_against_meta(ck, a);
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
            const uint64_t refs[] = {6, 5, 2};
            assert(pool_total(m, m.dropped, k) == refs[k]);
        }
        return m;
    };

    MetaCheck m = run([](SlotMetaArrays&) {});
    assert((m.kept == std::vector<uint32_t>{4, 2}) && m.kept_slots == (PoolSlots{6, 5, 2}));

    for (uint32_t cut : {0u, 2u, 3u}) {
        m = run([&](SlotMetaArrays& a) { a.pool[F][cut] = 0x99; });
        assert(m.kept[0] == cut && m.kept[1] == 0);
        for (uint32_t i = 0; i < 4; i++) assert(m.swa_kept[i] == (i < cut ? 1 : 0));
        assert(m.swa_kept[5] == 0 && m.mamba_kept[0] == 0 && m.mamba_kept[1] == 0);
        assert(m.dropped.mismatch == (PoolSlots{1, 0, 0}));
        assert(m.dropped.cascade == (PoolSlots{3 - cut + 2, 4 - cut + 1, 2}));
    }

    // An SWA entry alone: only that cell goes.
    m = run([](SlotMetaArrays& a) { a.pool[S][1] = 0; });
    assert((m.kept == std::vector<uint32_t>{4, 2}));
    assert((m.swa_kept == std::vector<uint8_t>{1, 0, 1, 1, 0, 1}));
    assert(m.mamba_kept[0] == 1 && m.mamba_kept[1] == 1);
    assert(m.dropped.mismatch == (PoolSlots{0, 1, 0}) && m.dropped.cascade == (PoolSlots{}));
    // The SWA entry matches but its FULL block is cut: it goes with the block.
    m = run([](SlotMetaArrays& a) { a.pool[F][1] = 0; });
    assert(m.swa_kept[1] == 0 && m.swa_kept[2] == 0 && m.dropped.mismatch[S] == 0);

    // A Mamba entry alone: the state goes, the blocks and the child stay.
    m = run([](SlotMetaArrays& a) { a.pool[M][0] = 0x77; });
    assert((m.kept == std::vector<uint32_t>{4, 2}) && m.mamba_kept[0] == 0 && m.mamba_kept[1] == 1);
    assert(m.dropped.mismatch == (PoolSlots{0, 0, 1}) && m.dropped.total() == 1);
    // A Mamba entry equal to the record's first hash, not its last.
    m = run([](SlotMetaArrays& a) { a.pool[M][0] = 11; });
    assert(m.mamba_kept[0] == 0 && m.dropped.mismatch[M] == 1);
    // The child's own cut leaves the parent alone.
    m = run([](SlotMetaArrays& a) { a.pool[F][5] = 0; });
    assert((m.kept == std::vector<uint32_t>{4, 1}) && m.mamba_kept[0] == 1 && m.mamba_kept[1] == 0);
    assert(m.swa_kept[5] == 0 && m.dropped.cascade == (PoolSlots{0, 1, 1}));

    // Hash 0 never matches, even an entry of 0.
    std::vector<Rec> zero = recs;
    zero[0].hashes[1] = 0;
    const LoadedCheckpoint ckz = build(zero, pools);
    SlotMetaArrays az = matching(zero, pools);
    assert(az.pool[F][1] == 0 && az.pool[S][1] == 0);
    MetaCheck mz = check_against_meta(ckz, az);
    assert(mz.kept[0] == 1 && mz.kept[1] == 0);
    assert(mz.dropped.zero_hash == 1 && mz.dropped.mismatch == (PoolSlots{}));
    assert(mz.dropped.total() == 5 + 4 + 2);   // FULL 1 + 2 + 2, SWA 3 + 1, Mamba 2
    zero[0].hashes[0] = 0;
    const LoadedCheckpoint ckz0 = build(zero, pools);
    mz = check_against_meta(ckz0, matching(zero, pools));
    assert(mz.kept[0] == 0 && mz.dropped.zero_hash == 1 && mz.kept_slots == (PoolSlots{}));
    assert(mz.dropped.total() == 6 + 5 + 2);
    TEST_PASS();
}

static void test_random_forest() {
    TEST_BEGIN("random forests: check matches the per-block definition");
    std::mt19937_64 rng(20261212);
    for (int iter = 0; iter < 300; iter++) {
        const uint32_t records = 1 + (uint32_t)(rng() % 60);
        std::vector<Rec> recs;
        uint32_t blocks = 0;
        for (uint32_t r = 0; r < records; r++) {
            Rec rec;
            rec.parent = (r == 0 || rng() % 10 < 3) ? CKPT_ROOT_PARENT : (uint32_t)(rng() % r);
            rec.n = 1 + (uint32_t)(rng() % 6);
            rec.mamba = -1;
            for (uint32_t i = 0; i < rec.n; i++)
                rec.hashes.push_back(rng() % 40 == 0 ? 0 : (rng() | 1));
            blocks += rec.n;
            recs.push_back(std::move(rec));
        }
        const PoolSlots pools = {2ull * blocks, 2ull * blocks, 2ull * records};
        std::vector<int32_t> perm[NUM_COMPONENT_TYPES];
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
            for (uint64_t s = 0; s < pools[k]; s++) perm[k].push_back((int32_t)s);
            std::shuffle(perm[k].begin(), perm[k].end(), rng);
        }
        size_t next[NUM_COMPONENT_TYPES] = {};
        for (Rec& rec : recs) {
            for (uint32_t i = 0; i < rec.n; i++) {
                rec.full.push_back(perm[F][next[F]++]);
                rec.swa.push_back(rng() % 10 < 4 ? perm[S][next[S]++] : -1);
            }
            if (rng() % 10 < 3) rec.mamba = perm[M][next[M]++];
        }
        const LoadedCheckpoint ck = build(recs, pools);
        SlotMetaArrays meta = matching(recs, pools);
        const uint64_t corrupt = 1 + rng() % 15;   // percent of entries changed
        for (auto& pool : meta.pool)
            for (uint64_t& v : pool)
                if (rng() % 100 < corrupt) v = (rng() % 3 == 0) ? 0 : rng();

        // The definition: a block stays when it and every block before it on its path have a
        // nonzero hash equal to their FULL entry; a cell or state stays when its block (or whole
        // record) stays and its own entry equals the hash.
        const auto ok = [&](uint32_t r, uint32_t i) {
            const Rec& x = recs[r];
            return x.hashes[i] != 0 && meta.pool[F][x.full[i]] == x.hashes[i];
        };
        std::function<bool(uint32_t)> path_whole = [&](uint32_t r) {   // r and its ancestors
            if (recs[r].parent != CKPT_ROOT_PARENT && !path_whole(recs[r].parent)) return false;
            for (uint32_t i = 0; i < recs[r].n; i++)
                if (!ok(r, i)) return false;
            return true;
        };
        const auto block_stays = [&](uint32_t r, uint32_t i) {
            if (recs[r].parent != CKPT_ROOT_PARENT && !path_whole(recs[r].parent)) return false;
            for (uint32_t j = 0; j <= i; j++)
                if (!ok(r, j)) return false;
            return true;
        };

        const MetaCheck m = check_against_meta(ck, meta);
        MetaDrops want;
        PoolSlots kept{};
        uint64_t base = 0;
        for (uint32_t r = 0; r < records; r++) {
            const Rec& x = recs[r];
            const bool parent_ok = x.parent == CKPT_ROOT_PARENT || path_whole(x.parent);
            uint32_t k = 0;
            bool first_bad_seen = false;
            for (uint32_t i = 0; i < x.n; i++) {
                const bool stays = block_stays(r, i);
                if (stays) {
                    assert(k == i);   // kept blocks are a prefix
                    k++;
                } else if (parent_ok && !first_bad_seen) {
                    first_bad_seen = true;
                    if (x.hashes[i] == 0) want.zero_hash++;
                    else want.mismatch[F]++;
                } else {
                    want.cascade[F]++;
                }
                if (x.swa[i] != -1) {
                    const bool cell = stays && meta.pool[S][x.swa[i]] == x.hashes[i];
                    assert(m.swa_kept[base + i] == (cell ? 1 : 0));
                    if (cell) kept[S]++;
                    else if (stays) want.mismatch[S]++;
                    else want.cascade[S]++;
                } else {
                    assert(m.swa_kept[base + i] == 0);
                }
            }
            assert(m.kept[r] == k && m.first_block[r] == base);
            kept[F] += k;
            if (x.mamba != -1) {
                const bool whole = path_whole(r);
                const bool state = whole && meta.pool[M][x.mamba] == x.hashes[x.n - 1];
                assert(m.mamba_kept[r] == (state ? 1 : 0));
                if (state) kept[M]++;
                else if (whole) want.mismatch[M]++;
                else want.cascade[M]++;
            } else {
                assert(m.mamba_kept[r] == 0);
            }
            base += x.n;
        }
        assert(m.kept_slots == kept);
        assert(m.dropped.mismatch == want.mismatch && m.dropped.cascade == want.cascade);
        assert(m.dropped.zero_hash == want.zero_hash);
        uint64_t want_total = want.zero_hash;
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            want_total += want.mismatch[k] + want.cascade[k];
        assert(m.dropped.total() == want_total);
        assert(m.kept_slots[F] + m.dropped.mismatch[F] + m.dropped.cascade[F] +
                   m.dropped.zero_hash == blocks);
    }
    TEST_PASS();
}

static void test_check_preconditions() {
    TEST_BEGIN("check: a structure-checked checkpoint, arrays of the checked pool sizes");
    const std::vector<Rec> recs = example();
    const PoolSlots pools = {1000, 100, 0};
    const LoadedCheckpoint unchecked;
    const SlotMetaArrays meta = matching(recs, pools);
    assert(throws<std::invalid_argument>([&] { check_against_meta(unchecked, meta); }));
    LoadedCheckpoint ck = build(recs, pools);
    assert(ck.pool_slots(ComponentType::FULL) == 1000 && ck.pool_slots(ComponentType::SWA) == 100);
    assert(ck.pool_slots(ComponentType::MAMBA) == 0);
    // Any size difference throws, whatever the entries hold: here only A's first block matches,
    // so no entry past 995 is read.
    SlotMetaArrays other = meta;
    other.pool[F][996] = 0xDEAD;
    other.pool[F].resize(999);
    assert(throws<std::invalid_argument>([&] { check_against_meta(ck, other); }));
    other.pool[F].resize(2000);
    assert(throws<std::invalid_argument>([&] { check_against_meta(ck, other); }));
    other = meta;
    other.pool[S].clear();
    assert(throws<std::invalid_argument>([&] { check_against_meta(ck, other); }));
    other = meta;
    other.pool[M].assign(1, 0);
    assert(throws<std::invalid_argument>([&] { check_against_meta(ck, other); }));
    // A failed or repeated check_structure replaces the sizes; a moved-from checkpoint has none.
    assert(!ck.check_structure(900, 100, 0).empty() && ck.pool_slots(ComponentType::FULL) == 0);
    assert(ck.check_structure(1200, 100, 0).empty() && ck.pool_slots(ComponentType::FULL) == 1200);
    assert(throws<std::invalid_argument>([&] { check_against_meta(ck, meta); }));
    const LoadedCheckpoint moved = std::move(ck);
    assert(moved.pool_slots(ComponentType::FULL) == 1200);
    assert(ck.pool_slots(ComponentType::FULL) == 0);
    TEST_PASS();
}

int main() {
    printf("test_persist_slot_meta\n");
    test_create_layout();
    test_writer();
    test_invalidate_all();
    test_header_checks();
    test_other_layouts();
    test_load_errors();
    test_design_example();
    test_cut_points();
    test_random_forest();
    test_check_preconditions();
    return tests_report();
}
