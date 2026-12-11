// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checkpoint format, CRC32C, validation and file operations (persistence).

#include "checkpoint_file.hpp"
#include "crc32c.hpp"
#include "test_utils.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace radixshmem;
using namespace radixshmem::persist;

namespace {

using Bytes = std::vector<uint8_t>;

uint32_t crc32c_bitwise(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
    }
    return ~c;
}

struct Rec {
    uint32_t parent, n;
    uint64_t age;
    int32_t mamba;
    std::vector<uint64_t> hashes;
    std::vector<int32_t> full, swa;
};

Bytes encode(const std::vector<Rec>& recs, const CkptMeta& meta) {
    CheckpointImage img(meta.geometry.size());
    for (const Rec& r : recs) {
        uint8_t* tail = img.add_record(r.parent, r.n, r.age, r.mamba);
        std::memcpy(tail, r.hashes.data(), 8ull * r.n);
        std::memcpy(tail + 8ull * r.n, r.full.data(), 4ull * r.n);
        std::memcpy(tail + 12ull * r.n, r.swa.data(), 4ull * r.n);
    }
    img.finish(meta);
    return Bytes(img.data(), img.data() + img.size());
}

std::string parse(const Bytes& b, LoadedCheckpoint& ck) {
    return ck.parse(ByteBuffer::copy_of(b.data(), b.size()));
}

void put32(Bytes& b, size_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); }
void put64(Bytes& b, size_t off, uint64_t v) { std::memcpy(b.data() + off, &v, 8); }
void recrc(Bytes& b) {
    const uint32_t c = crc32c(0, b.data(), b.size() - 4);
    put32(b, b.size() - 4, c);
}

bool contains(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

// Design 6.3 example: A[h1 h2 h3] with children B[h4 h5], C[h6]; D[h7 h8]; SWA window 1 block.
std::vector<Rec> example(bool with_mamba) {
    const uint64_t s = 1000000000ull;
    std::vector<Rec> v = {
        {CKPT_ROOT_PARENT, 3, 2 * s, -1, {1, 2, 3}, {995, 996, 997}, {-1, -1, -1}},
        {0, 2, 5 * s, -1, {4, 5}, {998, 999}, {-1, 99}},
        {0, 1, 2 * s, -1, {6}, {994}, {98}},
        {CKPT_ROOT_PARENT, 2, 9 * s, -1, {7, 8}, {992, 993}, {-1, 97}},
    };
    if (with_mamba) {
        v[1].mamba = 3;
        v[3].mamba = 7;
    }
    return v;
}

CkptMeta meta_with(std::string geometry) {
    CkptMeta m;
    m.geometry = std::move(geometry);
    m.index_id = "0123456789abcdef0123456789abcdef.7";
    m.created_ms = 1765400000123ull;
    m.checkpoint_seq = 42;
    return m;
}

void expect_records(const LoadedCheckpoint& ck, const std::vector<Rec>& recs) {
    assert(ck.num_records() == recs.size());
    for (size_t i = 0; i < recs.size(); i++) {
        const CkptRecord r = ck.record(i);
        const Rec& e = recs[i];
        assert(r.parent_index == e.parent && r.num_blocks == e.n && r.age_ns == e.age &&
               r.mamba_slot == e.mamba);
        for (uint32_t j = 0; j < e.n; j++)
            assert(r.hashes[j] == e.hashes[j] && r.full_slots[j] == e.full[j] &&
                   r.swa_slots[j] == e.swa[j]);
    }
}

std::string make_tmpdir() {
    char tmpl[] = "/tmp/radixshmem_ckpt_XXXXXX";
    const char* d = ::mkdtemp(tmpl);
    assert(d != nullptr);
    return tmpl;
}

bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

void write_file(const std::string& p, const Bytes& b) {
    FILE* f = fopen(p.c_str(), "wb");
    assert(f);
    assert(fwrite(b.data(), 1, b.size(), f) == b.size());
    fclose(f);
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

int count_suffix(const std::string& dir, const char* suffix) {
    DIR* d = opendir(dir.c_str());
    assert(d);
    int n = 0;
    const size_t sl = strlen(suffix);
    while (dirent* e = readdir(d)) {
        const size_t l = strlen(e->d_name);
        if (l >= sl && strcmp(e->d_name + l - sl, suffix) == 0) n++;
    }
    closedir(d);
    return n;
}

void remove_dir(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (!d) return;
    while (dirent* e = readdir(d)) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        const std::string p = dir + "/" + e->d_name;
        struct stat st;
        if (::lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) remove_dir(p);
        else ::unlink(p.c_str());
    }
    closedir(d);
    ::rmdir(dir.c_str());
}

} // namespace

static void test_crc32c() {
    TEST_BEGIN("crc32c: check value, matches bitwise, chains");
    assert(crc32c(0, "123456789", 9) == 0xE3069283u);
    assert(crc32c(0, "", 0) == 0);
    std::mt19937_64 rng(7);
    Bytes buf(1100);
    for (auto& b : buf) b = (uint8_t)rng();
    for (size_t off = 0; off < 8; off++)
        for (size_t len = 0; len < 300; len++)
            assert(crc32c(0, buf.data() + off, len) == crc32c_bitwise(buf.data() + off, len));
    for (size_t cut = 0; cut <= 1000; cut += 37)
        assert(crc32c(crc32c(0, buf.data(), cut), buf.data() + cut, 1000 - cut) ==
               crc32c(0, buf.data(), 1000));
    TEST_PASS();
}

static void test_design_example() {
    TEST_BEGIN("design 6.3 example: sizes and counts");
    const std::vector<Rec> recs = example(false);
    const CkptMeta meta = meta_with(R"({"block_size":16})");
    CheckpointImage img(meta.geometry.size());
    const uint32_t hl = ckpt_header_len(meta.geometry.size());
    assert(hl % 8 == 0 && hl >= CKPT_FIXED_HEADER + meta.geometry.size());
    const size_t want[] = {72, 56, 40, 56};
    size_t before = img.size();
    for (size_t i = 0; i < recs.size(); i++) {
        const Rec& r = recs[i];
        uint8_t* tail = img.add_record(r.parent, r.n, r.age, r.mamba);
        std::memcpy(tail, r.hashes.data(), 8ull * r.n);
        std::memcpy(tail + 8ull * r.n, r.full.data(), 4ull * r.n);
        std::memcpy(tail + 12ull * r.n, r.swa.data(), 4ull * r.n);
        assert(img.size() - before == want[i]);
        before = img.size();
    }
    assert(img.node_count() == 4 && img.block_count() == 8);
    img.finish(meta);
    assert(img.size() == hl + 224 + 4);

    LoadedCheckpoint ck;
    assert(parse(Bytes(img.data(), img.data() + img.size()), ck).empty());
    const CkptHeader& h = ck.header();
    assert(h.header_len == hl && h.records_len == 224 && h.node_count == 4 && h.block_count == 8);
    assert(ck.check_structure(1000, 100, 0).empty());
    expect_records(ck, recs);
    const auto& full = ck.used_slots(ComponentType::FULL);
    assert((full == std::vector<int32_t>{995, 996, 997, 998, 999, 994, 992, 993}));
    assert((ck.used_slots(ComponentType::SWA) == std::vector<int32_t>{99, 98, 97}));
    assert(ck.used_slots(ComponentType::MAMBA).empty());
    TEST_PASS();
}

static void test_roundtrip_random() {
    TEST_BEGIN("round trip: random forest and header fields");
    std::mt19937 rng(11);
    std::vector<int32_t> full_ids(5000), swa_ids(3000), mamba_ids(400);
    for (int i = 0; i < 5000; i++) full_ids[i] = i;
    for (int i = 0; i < 3000; i++) swa_ids[i] = i;
    for (int i = 0; i < 400; i++) mamba_ids[i] = i;
    std::shuffle(full_ids.begin(), full_ids.end(), rng);
    std::shuffle(swa_ids.begin(), swa_ids.end(), rng);
    std::shuffle(mamba_ids.begin(), mamba_ids.end(), rng);
    size_t fi = 0, si = 0, mi = 0;
    std::vector<Rec> recs;
    while (fi < 4800) {
        Rec r;
        const uint32_t idx = (uint32_t)recs.size();
        r.parent = (idx == 0 || rng() % 5 == 0) ? CKPT_ROOT_PARENT : (uint32_t)(rng() % idx);
        r.n = 1 + rng() % 20;
        r.age = ((uint64_t)rng() << 32) | rng();
        r.mamba = (rng() % 3 == 0 && mi < mamba_ids.size()) ? mamba_ids[mi++] : -1;
        for (uint32_t j = 0; j < r.n; j++) {
            r.hashes.push_back(((uint64_t)rng() << 32) | rng());
            r.full.push_back(full_ids[fi++]);
            r.swa.push_back((rng() % 2 && si < swa_ids.size()) ? swa_ids[si++] : -1);
        }
        recs.push_back(std::move(r));
    }
    std::string geom = "{\"pools\":{}}";
    geom.push_back('\0');   // opaque bytes, NUL included
    geom += "tail";
    CkptMeta meta = meta_with(geom);
    meta.index_id = std::string(70, 'x');   // cut to 63
    const Bytes b = encode(recs, meta);

    LoadedCheckpoint ck;
    assert(parse(b, ck).empty());
    const CkptHeader& h = ck.header();
    assert(h.format_version == CKPT_FORMAT_VERSION && h.created_ms == meta.created_ms &&
           h.checkpoint_seq == 42);
    assert(h.index_id == std::string(63, 'x'));
    assert(ck.geometry() == std::string_view(geom));
    assert(h.node_count == recs.size() && h.block_count == fi);
    assert(ck.check_structure(5000, 3000, 400).empty());
    expect_records(ck, recs);
    assert(ck.used_slots(ComponentType::FULL).size() == fi);
    assert(ck.used_slots(ComponentType::SWA).size() == si);
    assert(ck.used_slots(ComponentType::MAMBA).size() == mi);
    TEST_PASS();
}

static void test_layout_bytes() {
    TEST_BEGIN("layout: field offsets as literal bytes");
    std::vector<Rec> recs = example(true);
    CkptMeta meta = meta_with("{\"k\":2}");   // 7 bytes: header_len 136
    const Bytes b = encode(recs, meta);
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, b.data() + o, 4); return v; };
    auto u64 = [&](size_t o) { uint64_t v; std::memcpy(&v, b.data() + o, 8); return v; };
    assert(std::memcmp(b.data(), "RSCKPT01", 8) == 0);
    assert(u32(8) == 1 && u32(12) == 136 && u64(16) == 224);
    assert(u64(24) == 1765400000123ull && u64(32) == 42);
    assert(std::memcmp(b.data() + 40, "0123456789abcdef0123456789abcdef.7", 34) == 0);
    for (int i = 40 + 34; i < 104; i++) assert(b[i] == 0);
    assert(u64(104) == 4 && u64(112) == 8 && u32(120) == 7 && u32(124) == 0);
    assert(std::memcmp(b.data() + 128, "{\"k\":2}", 7) == 0 && b[135] == 0);
    // Record 1 (B): parent 0, 2 blocks, age 5 s, mamba 3; hashes, full, swa.
    const size_t r1 = 136 + 72;
    assert(u32(r1) == 0 && u32(r1 + 4) == 2 && u64(r1 + 8) == 5000000000ull);
    assert((int32_t)u32(r1 + 16) == 3 && u32(r1 + 20) == 0);
    assert(u64(r1 + 24) == 4 && u64(r1 + 32) == 5);
    assert(u32(r1 + 40) == 998 && u32(r1 + 44) == 999);
    assert((int32_t)u32(r1 + 48) == -1 && u32(r1 + 52) == 99);
    assert(b.size() == 136 + 224 + 4 && u32(b.size() - 4) == crc32c(0, b.data(), b.size() - 4));
    TEST_PASS();
}

static void test_image_limits() {
    TEST_BEGIN("image: geometry limit, misuse, reserve");
    auto throws = [](auto f) {
        try { f(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    assert(throws([] { CheckpointImage img(CKPT_MAX_GEOMETRY + 1); }));
    assert(!throws([] { CheckpointImage img(CKPT_MAX_GEOMETRY); }));
    CheckpointImage img(4);
    assert(img.reserve(100, 1000));
    const uint8_t* before = img.data();
    for (int i = 0; i < 100; i++) img.add_record(CKPT_ROOT_PARENT, 10, 0, -1);
    assert(img.data() == before && img.node_count() == 100 && img.block_count() == 1000);
    assert(throws([&] { img.finish(meta_with("{}")); }));   // geometry length differs
    img.finish(meta_with("abcd"));
    assert(throws([&] { img.finish(meta_with("abcd")); }));   // finished twice
    TEST_PASS();
}

static void test_moves() {
    TEST_BEGIN("moves leave the source empty");
    ByteBuffer a = ByteBuffer::copy_of("xyz", 3);
    ByteBuffer b = std::move(a);
    assert(b.size() == 3 && a.size() == 0 && a.data() == nullptr);
    assert(a.grow(2) != nullptr && a.size() == 2);   // reusable after the move
    const Bytes file = encode(example(false), meta_with("{}"));
    LoadedCheckpoint c1;
    assert(parse(file, c1).empty() && c1.check_structure(1000, 100, 0).empty());
    LoadedCheckpoint c2 = std::move(c1);
    assert(c2.parsed() && c2.structure_checked() && c2.num_records() == 4);
    assert(!c1.parsed() && !c1.structure_checked() && c1.num_records() == 0);
    assert(c1.geometry().empty() && c1.file_size() == 0 && c1.header().node_count == 0);
    assert(c1.used_slots(ComponentType::FULL).empty());
    TEST_PASS();
}

static void test_empty() {
    TEST_BEGIN("empty checkpoint: header and crc only");
    const CkptMeta meta = meta_with(R"({"storage_id":"s1"})");
    CheckpointImage img(meta.geometry.size());
    img.finish(meta);
    assert(img.size() == ckpt_header_len(meta.geometry.size()) + 4);
    LoadedCheckpoint ck;
    assert(parse(Bytes(img.data(), img.data() + img.size()), ck).empty());
    assert(ck.header().node_count == 0 && ck.header().records_len == 0);
    assert(ck.geometry() == meta.geometry);
    assert(ck.check_structure(0, 0, 0).empty() && ck.num_records() == 0);
    assert(ck.check_structure(64, 0, 0).empty());
    TEST_PASS();
}

static void test_corrupt_prefix_and_crc() {
    TEST_BEGIN("corrupt: magic, version, size, crc (checks 1-3)");
    const Bytes good = encode(example(false), meta_with("{}"));
    LoadedCheckpoint ck;
    assert(parse(good, ck).empty());
    auto bad = [&](Bytes b, const char* why) {
        LoadedCheckpoint c;
        const std::string got = parse(b, c);
        if (!contains(got, why)) fprintf(stderr, "\nexpected '%s', got '%s'\n", why, got.c_str());
        assert(contains(got, why) && !c.parsed());
    };
    bad(Bytes(good.begin(), good.begin() + 5), "shorter than magic");
    bad(Bytes(), "shorter than magic");
    Bytes b = good;
    b[0] = 'X';
    bad(b, "bad magic");
    b = good;
    put32(b, CKPT_OFF_VERSION, 2);
    bad(b, "unknown format_version 2");   // version is checked before the crc
    recrc(b);
    bad(b, "unknown format_version 2");
    bad(Bytes(good.begin(), good.begin() + 20), "shorter than header_len");
    bad(Bytes(good.begin(), good.end() - 1), "is not header_len");
    b = good;
    b.push_back(0);
    bad(b, "is not header_len");
    b = good;
    // header_len + records_len + 4 wraps to the file size: only the per-field bounds reject it.
    put32(b, CKPT_OFF_HEADER_LEN, (uint32_t)good.size() + 100);
    put64(b, CKPT_OFF_RECORDS_LEN, (uint64_t)good.size() - 4 - (good.size() + 100));
    bad(b, "is not header_len");
    b = good;
    b[good.size() - 30] ^= 1;   // inside the records
    bad(b, "crc32c mismatch");
    b = good;
    b[good.size() - 1] ^= 0x80;   // the trailer itself
    bad(b, "crc32c mismatch");
    b = good;
    b[CKPT_OFF_INDEX_ID] ^= 1;   // a header field is covered too
    bad(b, "crc32c mismatch");
    TEST_PASS();
}

static void test_corrupt_header() {
    TEST_BEGIN("corrupt: header consistency after a valid crc");
    const Bytes good = encode(example(false), meta_with("{\"a\":1}"));   // 7 bytes: 1 byte padding
    const uint32_t hl = ckpt_header_len(7);
    auto bad = [&](Bytes b, const char* why) {
        recrc(b);
        LoadedCheckpoint c;
        const std::string got = parse(b, c);
        if (!contains(got, why)) fprintf(stderr, "\nexpected '%s', got '%s'\n", why, got.c_str());
        assert(contains(got, why));
    };
    Bytes b = good;
    put32(b, CKPT_OFF_HEADER_LEN, hl + 4);   // keeps the file size: records_len - 4
    put64(b, CKPT_OFF_RECORDS_LEN, 224 - 4);
    bad(b, "bad header_len");
    b = good;
    put32(b, CKPT_OFF_HEADER_LEN, 120);
    put64(b, CKPT_OFF_RECORDS_LEN, 224 + hl - 120);
    bad(b, "bad header_len");
    b = good;
    put32(b, CKPT_OFF_GEOMETRY_LEN, 9);
    bad(b, "geometry_json_len 9");
    // With header_len 128, align8(128 + len) wraps to 128 in 32 bits for len > 2^32 - 8.
    b = encode(example(false), meta_with(""));
    put32(b, CKPT_OFF_GEOMETRY_LEN, UINT32_MAX);
    bad(b, "geometry_json_len 4294967295");
    b = good;
    put32(b, CKPT_OFF_GEOMETRY_LEN, 0);   // fits, but header_len would be 128
    bad(b, "geometry_json_len 0");
    b = good;
    put32(b, CKPT_OFF_RESERVED, 1);
    bad(b, "reserved header field");
    b = good;
    b[CKPT_FIXED_HEADER + 7] = 1;
    bad(b, "header padding");
    b = good;
    put64(b, CKPT_OFF_NODE_COUNT, CKPT_ROOT_PARENT);
    bad(b, "does not fit a u32");
    b = good;
    put64(b, CKPT_OFF_NODE_COUNT, 10);   // 224 / 24 = 9
    bad(b, "too small for node_count");
    TEST_PASS();
}

static void test_corrupt_structure() {
    TEST_BEGIN("corrupt: structure, one bad field each (check 5)");
    const std::vector<Rec> recs = example(true);
    const Bytes good = encode(recs, meta_with("{}"));
    const size_t H = ckpt_header_len(2);
    const size_t off[] = {H, H + 72, H + 128, H + 168};
    {
        LoadedCheckpoint c;
        assert(parse(good, c).empty() && c.check_structure(1000, 100, 10).empty());
        // Check 5 can run again with other sizes: a smaller pool fails, the right one passes.
        assert(contains(c.check_structure(996, 100, 10), "FULL slot 996 is outside [0, 996)"));
        assert(!c.structure_checked());
        assert(c.check_structure(1000, 100, 10).empty() && c.structure_checked());
        assert(contains(c.check_structure(1000, 100, 0), "MAMBA slot 3 is outside [0, 0)"));
        assert(contains(c.check_structure(1000, 99, 10), "SWA slot 99 is outside [0, 99)"));
        assert(c.num_records() == 0 && c.used_slots(ComponentType::FULL).empty());   // cleared
        assert(c.used_slots(ComponentType::SWA).empty());
    }
    auto bad = [&](Bytes b, const char* why) {
        recrc(b);
        LoadedCheckpoint c;
        assert(parse(b, c).empty());   // checks 1-3 pass: only check 5 catches these
        const std::string got = c.check_structure(1000, 100, 10);
        if (!contains(got, why)) fprintf(stderr, "\nexpected '%s', got '%s'\n", why, got.c_str());
        assert(contains(got, why) && !c.structure_checked());
        assert(c.num_records() == 0);
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            assert(c.used_slots((ComponentType)k).empty());
    };
    const size_t full2 = off[2] + 24 + 8;    // C's full slot
    const size_t swa2 = off[2] + 24 + 12;    // C's swa slot
    Bytes b = good;
    put32(b, off[1], 1);
    bad(b, "record 1: parent_index 1 is not an earlier record");
    b = good;
    put32(b, off[2], 3);
    bad(b, "record 2: parent_index 3");
    b = good;
    put32(b, full2, 1000);
    bad(b, "record 2: FULL slot 1000 is outside");
    b = good;
    put32(b, full2, (uint32_t)-1);
    bad(b, "record 2: FULL slot -1 is outside");
    b = good;
    put32(b, swa2, 100);
    bad(b, "record 2: SWA slot 100 is outside");
    b = good;
    put32(b, swa2, (uint32_t)-2);
    bad(b, "record 2: SWA slot -2 is outside");
    b = good;
    put32(b, off[1] + 16, 10);
    bad(b, "record 1: MAMBA slot 10 is outside");
    b = good;
    put32(b, off[1] + 16, (uint32_t)-2);
    bad(b, "record 1: MAMBA slot -2 is outside");
    b = good;
    put32(b, full2, 996);
    bad(b, "record 2: FULL slot 996 appears twice");
    b = good;
    put32(b, swa2, 99);
    bad(b, "record 2: SWA slot 99 appears twice");
    b = good;
    put32(b, off[3] + 16, 3);
    bad(b, "record 3: MAMBA slot 3 appears twice");
    b = good;
    put32(b, off[2] + 4, 0);
    bad(b, "record 2: num_blocks is 0");
    b = good;
    put32(b, off[2] + 20, 5);
    bad(b, "record 2: reserved is not 0");
    b = good;
    put32(b, off[3] + 4, 3);   // D claims one block more than is left
    bad(b, "record 3: crosses the end");
    for (uint32_t n : {0x10000000u, 0x80000000u, UINT32_MAX}) {   // 16n wraps in 32 bits
        b = good;
        put32(b, off[3] + 4, n);
        bad(b, "record 3: crosses the end");
    }
    b = good;
    put64(b, CKPT_OFF_NODE_COUNT, 3);
    bad(b, "more than node_count 3");
    b = good;
    put64(b, CKPT_OFF_NODE_COUNT, 5);
    bad(b, "node_count is 5 but the records hold 4");
    b = good;
    put64(b, CKPT_OFF_BLOCK_COUNT, 9);
    bad(b, "block_count is 9 but the records hold 8");
    b = good;   // 8 stray bytes at the end of the records
    b.insert(b.end() - 4, 8, 0);
    put64(b, CKPT_OFF_RECORDS_LEN, 224 + 8);
    put64(b, CKPT_OFF_NODE_COUNT, 5);
    bad(b, "record 4: head crosses the end");
    TEST_PASS();
}

static void test_file_ops() {
    TEST_BEGIN("files: write, load, .tmp, one .bad, remove");
    const std::string dir = make_tmpdir();
    const CkptPaths p = ckpt_paths(dir, "srv");
    assert(p.ckpt == dir + "/srv.ckpt" && p.tmp == dir + "/srv.ckpt.tmp");
    assert(p.bad == dir + "/srv.ckpt.bad");
    assert(ckpt_paths(dir + "/", "srv").ckpt == p.ckpt);

    write_file(p.tmp, Bytes{1, 2, 3});   // leftover .tmp goes even when no .ckpt exists
    LoadResult r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::ABSENT && !r.ckpt && !exists(p.tmp));

    const std::vector<Rec> recs = example(true);
    const Bytes good = encode(recs, meta_with("{\"g\":1}"));
    IoResult w = write_checkpoint(dir, "srv", good.data(), good.size());
    assert(w.ok() && !exists(p.tmp) && read_file(p.ckpt) == good);
    write_file(p.tmp, Bytes{9});
    r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::OK && r.ckpt && !exists(p.tmp));
    assert(r.ckpt->geometry() == "{\"g\":1}" && r.ckpt->file_size() == good.size());
    assert(r.ckpt->check_structure(1000, 100, 10).empty());
    expect_records(*r.ckpt, recs);

    // A corrupt file stays where it is until the caller quarantines it.
    Bytes bad1 = good;
    bad1[bad1.size() - 10] ^= 1;
    write_file(p.ckpt, bad1);
    r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::CORRUPT && contains(r.reason, "crc32c") && exists(p.ckpt));
    assert(quarantine_checkpoint(dir, "srv").ok() && !exists(p.ckpt) && read_file(p.bad) == bad1);
    Bytes bad2 = good;
    bad2[0] = 'Q';
    write_file(p.ckpt, bad2);
    r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::CORRUPT && contains(r.reason, "bad magic"));
    assert(quarantine_checkpoint(dir, "srv").ok());
    assert(count_suffix(dir, ".bad") == 1 && read_file(p.bad) == bad2);
    IoResult q = quarantine_checkpoint(dir, "srv");   // nothing left to rename
    assert(q.failed == IoOperation::RENAME && q.err == ENOENT);

    // Empty checkpoint: loads as intact with no records.
    const CkptMeta em = meta_with("{\"storage_id\":\"s2\"}");
    assert(write_empty_checkpoint(dir, "srv", em).ok());
    r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::OK && r.ckpt->header().node_count == 0);
    assert(r.ckpt->geometry() == em.geometry && r.ckpt->check_structure(1000, 100, 10).empty());

    assert(remove_checkpoint(dir, "srv").ok() && !exists(p.ckpt));
    assert(remove_checkpoint(dir, "srv").ok());   // ENOENT counts as removed
    assert(load_checkpoint(dir, "srv").status == LoadStatus::ABSENT);
    assert(count_suffix(dir, ".tmp") == 0);
    remove_dir(dir);
    TEST_PASS();
}

static void test_file_errors() {
    TEST_BEGIN("files: errors name the operation, no .tmp left");
    const std::string dir = make_tmpdir();
    const CkptPaths p = ckpt_paths(dir, "srv");
    const Bytes good = encode(example(false), meta_with("{}"));

    // .ckpt is a directory: load reports IO_ERROR, and rename onto it fails.
    assert(::mkdir(p.ckpt.c_str(), 0755) == 0);
    write_file(p.ckpt + "/x", Bytes{1});
    LoadResult r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::IO_ERROR && r.err == EINVAL && !r.ckpt);
    IoResult w = write_checkpoint(dir, "srv", good.data(), good.size());
    assert(w.failed == IoOperation::RENAME && w.err != 0 && !exists(p.tmp));
    IoResult rm = remove_checkpoint(dir, "srv");
    assert(rm.failed == IoOperation::UNLINK && rm.err == EISDIR);
    remove_dir(p.ckpt);

    // A symlink loop at .ckpt fails open; a FIFO is opened without waiting and rejected.
    assert(::symlink("srv.ckpt", p.ckpt.c_str()) == 0);
    r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::IO_ERROR && r.err == ELOOP);
    ::unlink(p.ckpt.c_str());
    assert(::mkfifo(p.ckpt.c_str(), 0600) == 0);
    r = load_checkpoint(dir, "srv");
    assert(r.status == LoadStatus::IO_ERROR && r.err == EINVAL);
    ::unlink(p.ckpt.c_str());

    // A symlink or FIFO at .tmp is replaced, not followed or opened.
    const std::string outside = dir + "/outside";
    write_file(outside, Bytes{7, 7, 7});
    assert(::symlink(outside.c_str(), p.tmp.c_str()) == 0);
    assert(write_checkpoint(dir, "srv", good.data(), good.size()).ok());
    assert(read_file(outside) == (Bytes{7, 7, 7}) && read_file(p.ckpt) == good);
    assert(::mkfifo(p.tmp.c_str(), 0600) == 0);
    assert(write_checkpoint(dir, "srv", good.data(), good.size()).ok() && !exists(p.tmp));
    assert(remove_checkpoint(dir, "srv").ok());

    const std::string gone = dir + "/missing";
    w = write_checkpoint(gone, "srv", good.data(), good.size());
    assert(w.failed == IoOperation::OPEN && w.err == ENOENT);
    rm = remove_checkpoint(gone, "srv");   // unlink sees ENOENT; the dir fsync then fails
    assert(rm.failed == IoOperation::DIR_FSYNC && rm.err == ENOENT);
    r = load_checkpoint(gone, "srv");   // the dir fsync fails before .ckpt is looked at
    assert(r.status == LoadStatus::IO_ERROR && r.err == ENOENT);
    assert(std::string(io_operation_name(IoOperation::DIR_FSYNC)) == "dir_fsync");
    assert(std::string(load_status_name(LoadStatus::IO_ERROR)) == "IO_ERROR");
    remove_dir(dir);
    TEST_PASS();
}

int main() {
    printf("test_persist_checkpoint\n");
    test_crc32c();
    test_design_example();
    test_layout_bytes();
    test_image_limits();
    test_moves();
    test_roundtrip_random();
    test_empty();
    test_corrupt_prefix_and_crc();
    test_corrupt_header();
    test_corrupt_structure();
    test_file_ops();
    test_file_errors();
    return tests_report();
}
