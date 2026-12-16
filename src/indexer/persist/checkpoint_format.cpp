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

template <class T>
T read_value(const uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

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

CheckpointBuilder::CheckpointBuilder(size_t geometry_len)
    : geometry_len_(geometry_len), header_len_(ckpt_header_len(geometry_len)) {
    if (geometry_len > CKPT_MAX_GEOMETRY)
        throw std::invalid_argument("checkpoint geometry is larger than 1 MiB");
    if (buf_.grow(header_len_) == nullptr) throw std::bad_alloc();
}

bool CheckpointBuilder::reserve(uint64_t nodes, uint64_t blocks) {
    if (!buf_.reserve(header_len_ + sizeof(CkptRecordHeader) * nodes + 16 * blocks + sizeof(uint32_t)))
        return false;
    buf_.touch_spare();
    return true;
}

uint8_t* CheckpointBuilder::add_record(uint32_t parent_index, uint32_t num_blocks, uint64_t age_ns,
                                       int32_t mamba_slot) {
    uint8_t* rec = buf_.grow(ckpt_record_len(num_blocks));
    if (rec == nullptr) throw std::bad_alloc();
    const CkptRecordHeader h{parent_index, num_blocks, age_ns, mamba_slot, 0};
    std::memcpy(rec, &h, sizeof(h));
    nodes_++;
    blocks_ += num_blocks;
    return rec + sizeof(h);
}

void CheckpointBuilder::complete(const CkptMeta& meta) {
    if (complete_) throw std::invalid_argument("checkpoint already complete");
    if (meta.geometry.size() != geometry_len_)
        throw std::invalid_argument("checkpoint geometry length differs from the constructor's");
    CkptDiskHeader h{};
    std::memcpy(h.magic, CKPT_MAGIC, sizeof(h.magic));
    h.format_version = CKPT_FORMAT_VERSION;
    h.header_len = header_len_;
    h.records_len = buf_.size() - header_len_;
    h.created_ms = meta.created_ms;
    h.checkpoint_seq = meta.checkpoint_seq;
    std::memcpy(h.index_id, meta.index_id.data(), std::min(meta.index_id.size(), sizeof(h.index_id) - 1));
    h.node_count = nodes_;
    h.block_count = blocks_;
    h.geometry_len = (uint32_t)geometry_len_;

    std::memcpy(buf_.data(), &h, sizeof(h));
    uint8_t* geometry = buf_.data() + sizeof(h);
    std::memcpy(geometry, meta.geometry.data(), geometry_len_);
    std::memset(geometry + geometry_len_, 0, header_len_ - sizeof(h) - geometry_len_);
    const uint32_t crc = crc32c(0, buf_.data(), buf_.size());
    uint8_t* trailer = buf_.grow(sizeof(crc));
    if (trailer == nullptr) throw std::bad_alloc();
    std::memcpy(trailer, &crc, sizeof(crc));
    complete_ = true;
}

std::string check_magic_and_size(const CkptDiskHeader& h, uint64_t file_size) {
    if (file_size < offsetof(CkptDiskHeader, header_len))
        return "file is shorter than magic and format_version";
    if (std::memcmp(h.magic, CKPT_MAGIC, sizeof(h.magic)) != 0) return "bad magic";
    if (h.format_version != CKPT_FORMAT_VERSION) return fmt("unknown format_version %u", h.format_version);
    if (file_size < offsetof(CkptDiskHeader, created_ms))
        return "file is shorter than header_len and records_len";
    if (h.header_len > file_size || h.records_len > file_size ||
        h.header_len + h.records_len + sizeof(uint32_t) != file_size)
        return fmt("file size %llu is not header_len %u + records_len %llu + 4",
                   (unsigned long long)file_size, h.header_len, (unsigned long long)h.records_len);
    return "";
}

CheckpointReader& CheckpointReader::operator=(CheckpointReader&& o) noexcept {
    if (this == &o) return *this;
    file_ = std::move(o.file_);
    hdr_ = std::exchange(o.hdr_, {});
    structure_ok_ = std::exchange(o.structure_ok_, false);
    offsets_ = std::exchange(o.offsets_, {});
    used_count_ = std::exchange(o.used_count_, {});
    limit_ = std::exchange(o.limit_, {});
    return *this;
}

std::string CheckpointReader::parse(ByteBuffer file) {
    *this = CheckpointReader();
    const uint8_t* p = file.data();
    const size_t size = file.size();
    CkptDiskHeader h{};
    if (size) std::memcpy(&h, p, std::min(size, sizeof(h)));
    std::string why = check_magic_and_size(h, size);
    if (!why.empty()) return why;
    const size_t body = size - sizeof(uint32_t);
    if (crc32c(0, p, body) != read_value<uint32_t>(p + body)) return "crc32c mismatch";

    if (h.header_len < sizeof(h) || h.header_len % 8 != 0)
        return fmt("bad header_len %u", h.header_len);
    if (h.geometry_len > h.header_len - sizeof(h) || ckpt_header_len(h.geometry_len) != h.header_len)
        return fmt("geometry_json_len %u does not fit header_len %u", h.geometry_len, h.header_len);
    if (h.reserved != 0) return "reserved header field is not 0";
    for (size_t i = sizeof(h) + h.geometry_len; i < h.header_len; i++)
        if (p[i] != 0) return "header padding is not 0";
    if (h.node_count >= CKPT_ROOT_PARENT)
        return fmt("node_count %llu does not fit a u32 parent_index",
                   (unsigned long long)h.node_count);
    if (h.node_count > h.records_len / sizeof(CkptRecordHeader))
        return fmt("records_len %llu is too small for node_count %llu",
                   (unsigned long long)h.records_len, (unsigned long long)h.node_count);

    hdr_.format_version = h.format_version;
    hdr_.header_len = h.header_len;
    hdr_.records_len = h.records_len;
    hdr_.created_ms = h.created_ms;
    hdr_.checkpoint_seq = h.checkpoint_seq;
    hdr_.index_id.assign(h.index_id, strnlen(h.index_id, sizeof(h.index_id)));
    hdr_.node_count = h.node_count;
    hdr_.block_count = h.block_count;
    hdr_.geometry_len = h.geometry_len;
    file_ = std::move(file);
    return "";
}

std::string CheckpointReader::check_structure(uint32_t full_slots, uint32_t swa_slots,
                                              uint32_t mamba_slots) {
    structure_ok_ = false;
    offsets_.clear();
    used_count_ = {};
    limit_ = {};
    if (!parsed()) return "checkpoint is not parsed";
    auto fail = [&](std::string why) {
        offsets_.clear();
        return why;
    };
    const std::array<uint32_t, NUM_COMPONENT_TYPES> limit{full_slots, swa_slots, mamba_slots};
    std::array<uint64_t, NUM_COMPONENT_TYPES> counts{};
    std::vector<uint64_t> seen[NUM_COMPONENT_TYPES];
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) seen[k].assign((limit[k] + 63ull) / 64, 0);
    offsets_.reserve(hdr_.node_count);

    auto take = [&](ComponentType c, int32_t s, uint64_t r) -> std::string {
        const int k = (int)c;
        if (s < 0 || (uint32_t)s >= limit[k])
            return fmt("record %llu: %s slot %d is outside [0, %u)", (unsigned long long)r,
                       component_type_name(c), s, limit[k]);
        if (test_and_set(seen[k], (uint32_t)s))
            return fmt("record %llu: %s slot %d appears twice", (unsigned long long)r,
                       component_type_name(c), s);
        ++counts[k];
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
        if (end - pos < sizeof(CkptRecordHeader))
            return fail(fmt("record %llu: head crosses the end of the records", rn));
        const auto h = read_value<CkptRecordHeader>(base + pos);
        const uint32_t n = h.num_blocks;
        if (n == 0) return fail(fmt("record %llu: num_blocks is 0", rn));
        if (h.reserved != 0) return fail(fmt("record %llu: reserved is not 0", rn));
        if (ckpt_record_len(n) > end - pos)
            return fail(fmt("record %llu: crosses the end of the records", rn));
        if (h.parent_index != CKPT_ROOT_PARENT && h.parent_index >= r)
            return fail(fmt("record %llu: parent_index %u is not an earlier record", rn, h.parent_index));
        const uint8_t* tail = base + pos + sizeof(h);
        const uint8_t* full = tail + 8ull * n;
        const uint8_t* swa = tail + 12ull * n;
        for (uint32_t i = 0; i < n; i++) {
            std::string why = take(ComponentType::FULL, read_value<int32_t>(full + 4ull * i), r);
            if (!why.empty()) return fail(std::move(why));
        }
        for (uint32_t i = 0; i < n; i++) {
            const int32_t s = read_value<int32_t>(swa + 4ull * i);
            if (s == INVALID_COMPONENT_SLOT) continue;
            std::string why = take(ComponentType::SWA, s, r);
            if (!why.empty()) return fail(std::move(why));
        }
        if (h.mamba_slot != INVALID_COMPONENT_SLOT) {
            std::string why = take(ComponentType::MAMBA, h.mamba_slot, r);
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
    used_count_ = counts;
    limit_ = limit;
    structure_ok_ = true;
    return "";
}

uint32_t CheckpointReader::file_crc32c() const {
    return parsed() ? read_value<uint32_t>(file_.data() + file_.size() - sizeof(uint32_t)) : 0;
}

std::string_view CheckpointReader::geometry() const {
    if (!parsed()) return {};
    return {reinterpret_cast<const char*>(file_.data() + sizeof(CkptDiskHeader)), hdr_.geometry_len};
}

CkptRecord CheckpointReader::record(size_t i) const {
    const uint8_t* rec = file_.data() + offsets_.at(i);
    const auto h = read_value<CkptRecordHeader>(rec);
    const uint8_t* tail = rec + sizeof(h);
    return CkptRecord{h.parent_index, h.num_blocks, h.age_ns, h.mamba_slot,
                      reinterpret_cast<const uint64_t*>(tail),
                      reinterpret_cast<const int32_t*>(tail + 8ull * h.num_blocks),
                      reinterpret_cast<const int32_t*>(tail + 12ull * h.num_blocks)};
}

} // namespace radixshmem::persist
