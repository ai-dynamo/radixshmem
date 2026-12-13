// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint_format.hpp"
#include "crc32c.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>

namespace radixshmem::persist {
namespace {

uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
int32_t  rdi32(const uint8_t* p) { int32_t v; std::memcpy(&v, p, 4); return v; }
uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
void wr32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void wri32(uint8_t* p, int32_t v) { std::memcpy(p, &v, 4); }
void wr64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

bool test_and_set(std::vector<uint64_t>& bits, uint32_t i) {
    uint64_t& w = bits[i >> 6];
    const uint64_t m = 1ull << (i & 63);
    const bool was = (w & m) != 0;
    w |= m;
    return was;
}

} // namespace

ByteBuffer ByteBuffer::copy_of(const void* data, size_t len) {
    ByteBuffer b;
    uint8_t* p = b.grow(len);
    if (p == nullptr) throw std::bad_alloc();
    if (len) std::memcpy(p, data, len);
    return b;
}

bool ByteBuffer::reserve(size_t cap) {
    if (cap <= cap_) return true;
    std::unique_ptr<uint8_t[]> q(new (std::nothrow) uint8_t[cap]);
    if (!q) return false;
    if (size_) std::memcpy(q.get(), p_.get(), size_);
    p_ = std::move(q);
    cap_ = cap;
    return true;
}

void ByteBuffer::touch_spare() {
    for (size_t i = size_; i < cap_; i += 4096) p_[i] = 0;
}

uint8_t* ByteBuffer::grow(size_t n) {
    if ((!p_ || size_ + n > cap_) && !reserve(std::max({size_ + n, cap_ + cap_ / 2, size_t(16)})))
        return nullptr;
    uint8_t* p = p_.get() + size_;
    size_ += n;
    return p;
}

CheckpointImage::CheckpointImage(size_t geometry_len)
    : geometry_len_(geometry_len), header_len_(ckpt_header_len(geometry_len)) {
    if (geometry_len > CKPT_MAX_GEOMETRY)
        throw std::invalid_argument("checkpoint geometry is larger than 1 MiB");
    if (buf_.grow(header_len_) == nullptr) throw std::bad_alloc();
}

bool CheckpointImage::reserve(uint64_t nodes, uint64_t blocks) {
    if (!buf_.reserve(header_len_ + CKPT_RECORD_HEAD * nodes + 16 * blocks + CKPT_TRAILER))
        return false;
    buf_.touch_spare();
    return true;
}

uint8_t* CheckpointImage::add_record(uint32_t parent_index, uint32_t num_blocks, uint64_t age_ns,
                                     int32_t mamba_slot) {
    uint8_t* rec = buf_.grow(ckpt_record_len(num_blocks));
    if (rec == nullptr) throw std::bad_alloc();
    wr32(rec + CKPT_REC_OFF_PARENT, parent_index);
    wr32(rec + CKPT_REC_OFF_NUM_BLOCKS, num_blocks);
    wr64(rec + CKPT_REC_OFF_AGE, age_ns);
    wri32(rec + CKPT_REC_OFF_MAMBA, mamba_slot);
    wr32(rec + CKPT_REC_OFF_RESERVED, 0);
    nodes_++;
    blocks_ += num_blocks;
    return rec + CKPT_RECORD_HEAD;
}

void CheckpointImage::finish(const CkptMeta& meta) {
    if (finished_) throw std::invalid_argument("checkpoint image already finished");
    if (meta.geometry.size() != geometry_len_)
        throw std::invalid_argument("checkpoint geometry length differs from the constructor's");
    uint8_t* h = buf_.data();
    std::memset(h, 0, header_len_);
    std::memcpy(h, CKPT_MAGIC, sizeof(CKPT_MAGIC));
    wr32(h + CKPT_OFF_VERSION, CKPT_FORMAT_VERSION);
    wr32(h + CKPT_OFF_HEADER_LEN, header_len_);
    wr64(h + CKPT_OFF_RECORDS_LEN, buf_.size() - header_len_);
    wr64(h + CKPT_OFF_CREATED_MS, meta.created_ms);
    wr64(h + CKPT_OFF_SEQ, meta.checkpoint_seq);
    std::memcpy(h + CKPT_OFF_INDEX_ID, meta.index_id.data(),
                std::min<size_t>(meta.index_id.size(), CKPT_INDEX_ID_LEN - 1));
    wr64(h + CKPT_OFF_NODE_COUNT, nodes_);
    wr64(h + CKPT_OFF_BLOCK_COUNT, blocks_);
    wr32(h + CKPT_OFF_GEOMETRY_LEN, (uint32_t)geometry_len_);
    if (geometry_len_) std::memcpy(h + CKPT_FIXED_HEADER, meta.geometry.data(), geometry_len_);
    const uint32_t crc = crc32c(0, buf_.data(), buf_.size());
    uint8_t* t = buf_.grow(CKPT_TRAILER);
    if (t == nullptr) throw std::bad_alloc();
    wr32(t, crc);
    finished_ = true;
}

std::string check_magic_and_size(const uint8_t* p, size_t avail, uint64_t file_size) {
    if (file_size < CKPT_OFF_HEADER_LEN || avail < CKPT_OFF_HEADER_LEN)
        return "file is shorter than magic and format_version";
    if (std::memcmp(p, CKPT_MAGIC, sizeof(CKPT_MAGIC)) != 0) return "bad magic";
    const uint32_t ver = rd32(p + CKPT_OFF_VERSION);
    if (ver != CKPT_FORMAT_VERSION) return fmt("unknown format_version %u", ver);
    if (file_size < CKPT_SIZE_FIELDS_END || avail < CKPT_SIZE_FIELDS_END)
        return "file is shorter than header_len and records_len";
    const uint64_t header_len = rd32(p + CKPT_OFF_HEADER_LEN);
    const uint64_t records_len = rd64(p + CKPT_OFF_RECORDS_LEN);
    if (header_len > file_size || records_len > file_size ||
        header_len + records_len + CKPT_TRAILER != file_size)
        return fmt("file size %llu is not header_len %llu + records_len %llu + 4",
                   (unsigned long long)file_size, (unsigned long long)header_len,
                   (unsigned long long)records_len);
    return "";
}

LoadedCheckpoint& LoadedCheckpoint::operator=(LoadedCheckpoint&& o) noexcept {
    if (this == &o) return *this;
    file_ = std::move(o.file_);
    hdr_ = std::move(o.hdr_);
    o.hdr_ = CkptHeader();
    geometry_len_ = std::exchange(o.geometry_len_, 0);
    parsed_ = std::exchange(o.parsed_, false);
    structure_ok_ = std::exchange(o.structure_ok_, false);
    offsets_ = std::move(o.offsets_);
    o.offsets_.clear();
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        used_[k] = std::move(o.used_[k]);
        o.used_[k].clear();
        limit_[k] = std::exchange(o.limit_[k], 0);
    }
    return *this;
}

std::string LoadedCheckpoint::parse(ByteBuffer file) {
    *this = LoadedCheckpoint();
    const uint8_t* p = file.data();
    const uint64_t size = file.size();
    std::string why = check_magic_and_size(p, size, size);
    if (!why.empty()) return why;
    if (crc32c(0, p, size - CKPT_TRAILER) != rd32(p + size - CKPT_TRAILER))
        return "crc32c mismatch";

    // Header fields are trusted only from here on.
    const uint32_t header_len = rd32(p + CKPT_OFF_HEADER_LEN);
    if (header_len < CKPT_FIXED_HEADER || header_len % 8 != 0)
        return fmt("bad header_len %u", header_len);
    const uint32_t glen = rd32(p + CKPT_OFF_GEOMETRY_LEN);
    if (glen > header_len - CKPT_FIXED_HEADER || ckpt_header_len(glen) != header_len)
        return fmt("geometry_json_len %u does not fit header_len %u", glen, header_len);
    if (rd32(p + CKPT_OFF_RESERVED) != 0) return "reserved header field is not 0";
    for (uint32_t i = CKPT_FIXED_HEADER + glen; i < header_len; i++)
        if (p[i] != 0) return "header padding is not 0";
    CkptHeader h;
    h.format_version = CKPT_FORMAT_VERSION;
    h.header_len = header_len;
    h.records_len = rd64(p + CKPT_OFF_RECORDS_LEN);
    h.created_ms = rd64(p + CKPT_OFF_CREATED_MS);
    h.checkpoint_seq = rd64(p + CKPT_OFF_SEQ);
    const char* id = reinterpret_cast<const char*>(p + CKPT_OFF_INDEX_ID);
    h.index_id.assign(id, strnlen(id, CKPT_INDEX_ID_LEN));
    h.node_count = rd64(p + CKPT_OFF_NODE_COUNT);
    h.block_count = rd64(p + CKPT_OFF_BLOCK_COUNT);
    if (h.node_count >= CKPT_ROOT_PARENT)
        return fmt("node_count %llu does not fit a u32 parent_index",
                   (unsigned long long)h.node_count);
    if (h.node_count > h.records_len / CKPT_RECORD_HEAD)
        return fmt("records_len %llu is too small for node_count %llu",
                   (unsigned long long)h.records_len, (unsigned long long)h.node_count);

    file_ = std::move(file);
    hdr_ = std::move(h);
    geometry_len_ = glen;
    parsed_ = true;
    return "";
}

std::string LoadedCheckpoint::check_structure(uint32_t full_slots, uint32_t swa_slots,
                                              uint32_t mamba_slots) {
    structure_ok_ = false;
    offsets_.clear();
    for (auto& u : used_) u.clear();
    for (auto& l : limit_) l = 0;
    if (!parsed_) return "checkpoint is not parsed";
    auto fail = [&](std::string why) {
        offsets_.clear();
        for (auto& u : used_) u.clear();
        return why;
    };
    const uint32_t limit[NUM_COMPONENT_TYPES] = {full_slots, swa_slots, mamba_slots};
    std::vector<uint64_t> seen[NUM_COMPONENT_TYPES];
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) seen[k].assign((limit[k] + 63ull) / 64, 0);
    offsets_.reserve(hdr_.node_count);   // parse() bounded it by records_len / 24
    used_[(int)ComponentType::FULL].reserve(std::min(hdr_.block_count, hdr_.records_len / 16));

    // Range and uniqueness of one slot; "" when it is fine.
    auto take = [&](ComponentType c, int32_t s, uint64_t r) -> std::string {
        const int k = (int)c;
        if (s < 0 || (uint32_t)s >= limit[k])
            return fmt("record %llu: %s slot %d is outside [0, %u)", (unsigned long long)r,
                       component_type_name(c), s, limit[k]);
        if (test_and_set(seen[k], (uint32_t)s))
            return fmt("record %llu: %s slot %d appears twice", (unsigned long long)r,
                       component_type_name(c), s);
        used_[k].push_back(s);
        return "";
    };

    const uint8_t* base = file_.data();
    uint64_t pos = hdr_.header_len;
    const uint64_t end = pos + hdr_.records_len;
    uint64_t blocks = 0;
    for (uint64_t r = 0; pos < end; r++) {
        const auto rn = (unsigned long long)r;
        if (r >= hdr_.node_count)
            return fail(fmt("records hold more than node_count %llu",
                            (unsigned long long)hdr_.node_count));
        if (end - pos < CKPT_RECORD_HEAD)
            return fail(fmt("record %llu: head crosses the end of the records", rn));
        const uint8_t* rec = base + pos;
        const uint32_t parent = rd32(rec + CKPT_REC_OFF_PARENT);
        const uint32_t n = rd32(rec + CKPT_REC_OFF_NUM_BLOCKS);
        const int32_t mamba = rdi32(rec + CKPT_REC_OFF_MAMBA);
        if (n == 0) return fail(fmt("record %llu: num_blocks is 0", rn));
        if (rd32(rec + CKPT_REC_OFF_RESERVED) != 0)
            return fail(fmt("record %llu: reserved is not 0", rn));
        if ((end - pos - CKPT_RECORD_HEAD) / 16 < n)
            return fail(fmt("record %llu: crosses the end of the records", rn));
        if (parent != CKPT_ROOT_PARENT && parent >= r)
            return fail(fmt("record %llu: parent_index %u is not an earlier record", rn, parent));
        const uint8_t* full = rec + CKPT_RECORD_HEAD + 8ull * n;
        const uint8_t* swa = rec + CKPT_RECORD_HEAD + 12ull * n;
        for (uint32_t i = 0; i < n; i++) {
            std::string why = take(ComponentType::FULL, rdi32(full + 4ull * i), r);
            if (!why.empty()) return fail(std::move(why));
        }
        for (uint32_t i = 0; i < n; i++) {
            const int32_t s = rdi32(swa + 4ull * i);
            if (s == INVALID_COMPONENT_SLOT) continue;
            std::string why = take(ComponentType::SWA, s, r);
            if (!why.empty()) return fail(std::move(why));
        }
        if (mamba != INVALID_COMPONENT_SLOT) {
            std::string why = take(ComponentType::MAMBA, mamba, r);
            if (!why.empty()) return fail(std::move(why));
        }
        offsets_.push_back(pos);
        blocks += n;
        pos += ckpt_record_len(n);
    }
    if (offsets_.size() != hdr_.node_count)
        return fail(fmt("node_count is %llu but the records hold %zu",
                        (unsigned long long)hdr_.node_count, offsets_.size()));
    if (blocks != hdr_.block_count)
        return fail(fmt("block_count is %llu but the records hold %llu",
                        (unsigned long long)hdr_.block_count, (unsigned long long)blocks));
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) limit_[k] = limit[k];
    structure_ok_ = true;
    return "";
}

uint32_t LoadedCheckpoint::file_crc32c() const {
    return parsed_ ? rd32(file_.data() + file_.size() - CKPT_TRAILER) : 0;
}

std::string_view LoadedCheckpoint::geometry() const {
    if (!parsed_) return {};
    return {reinterpret_cast<const char*>(file_.data() + CKPT_FIXED_HEADER), geometry_len_};
}

CkptRecord LoadedCheckpoint::record(size_t i) const {
    const uint8_t* rec = file_.data() + offsets_.at(i);
    const uint32_t n = rd32(rec + CKPT_REC_OFF_NUM_BLOCKS);
    // Records start 8-aligned in a 16-aligned buffer, so the lanes are aligned for their types.
    return CkptRecord{rd32(rec + CKPT_REC_OFF_PARENT), n, rd64(rec + CKPT_REC_OFF_AGE),
                      rdi32(rec + CKPT_REC_OFF_MAMBA),
                      reinterpret_cast<const uint64_t*>(rec + CKPT_RECORD_HEAD),
                      reinterpret_cast<const int32_t*>(rec + CKPT_RECORD_HEAD + 8ull * n),
                      reinterpret_cast<const int32_t*>(rec + CKPT_RECORD_HEAD + 12ull * n)};
}

} // namespace radixshmem::persist
