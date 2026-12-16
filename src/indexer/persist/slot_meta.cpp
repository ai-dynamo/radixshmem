// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "slot_meta.hpp"
#include "crc32c.hpp"
#include "failpoint.hpp"
#include "sys_io.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <stdexcept>
#include <sys/stat.h>
#include <system_error>

namespace radixshmem::persist {
namespace {

constexpr int FULL = (int)ComponentType::FULL;
constexpr int SWA = (int)ComponentType::SWA;
constexpr int MAMBA = (int)ComponentType::MAMBA;

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t rd64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
void wr32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void wr64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

bool all_zero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i] != 0) return false;
    return true;
}

const char* pool_name(int k) { return component_type_name((ComponentType)k); }

void check_storage_id(const std::string& id, const char* who) {
    if (id.empty() || id.size() > META_STORAGE_ID_MAX)
        throw std::invalid_argument(std::string(who) +
                                    ": storage_id must have 1 to 255 bytes, has " +
                                    std::to_string(id.size()));
}

MetaLoadResult load_failure(MetaStatus s, int err, std::string reason) {
    MetaLoadResult r;
    r.status = s;
    r.err = err;
    r.reason = std::move(reason);
    return r;
}

MetaLoadResult io_error(int e, const std::string& what) {
    return load_failure(MetaStatus::IO_ERROR, e, what + ": " + strerror(e));
}

MetaLoadResult mismatch(std::string why) {
    return load_failure(MetaStatus::MISMATCH, 0, std::move(why));
}

} // namespace

const char* meta_status_name(MetaStatus s) {
    switch (s) {
        case MetaStatus::ABSENT:   return "ABSENT";
        case MetaStatus::IO_ERROR: return "IO_ERROR";
        case MetaStatus::MISMATCH: return "MISMATCH";
        case MetaStatus::OK:       return "OK";
    }
    return "?";
}

std::string parse_meta_header(const uint8_t* h, uint64_t file_size, MetaHeader& out) {
    out = MetaHeader{};
    if (std::memcmp(h, META_MAGIC, sizeof(META_MAGIC)) != 0) return "bad magic";
    const uint32_t ver = rd32(h + META_OFF_VERSION);
    if (ver != META_FORMAT_VERSION) return fmt("unknown format_version %u", ver);
    const uint32_t hl = rd32(h + META_OFF_HEADER_LEN);
    if (hl != META_HEADER_LEN) return fmt("header_len is %u, not %u", hl, META_HEADER_LEN);
    if (crc32c(0, h, META_OFF_CRC) != rd32(h + META_OFF_CRC)) return "header crc mismatch";
    if (rd32(h + META_OFF_RESERVED) != 0) return "reserved is not 0";
    const uint32_t id_len = rd32(h + META_OFF_STORAGE_ID_LEN);
    if (id_len == 0 || id_len > META_STORAGE_ID_MAX)
        return fmt("storage_id_len %u is outside [1, %u]", id_len, META_STORAGE_ID_MAX);
    if (!all_zero(h + META_OFF_STORAGE_ID + id_len, META_STORAGE_ID_FIELD - id_len))
        return "storage_id is not NUL padded";
    if (!all_zero(h + META_OFF_PAD, META_OFF_CRC - META_OFF_PAD)) return "padding is not 0";

    MetaHeader m;
    m.storage_id.assign(reinterpret_cast<const char*>(h + META_OFF_STORAGE_ID), id_len);
    struct Span {
        uint64_t begin, end;
        int pool;
    };
    Span spans[NUM_COMPONENT_TYPES];
    int used = 0;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint8_t* e = h + META_OFF_POOLS + k * META_POOL_LEN;
        const uint64_t n = rd64(e), off = rd64(e + 8);
        const auto un = (unsigned long long)n, uoff = (unsigned long long)off;
        if (n == 0) {
            if (off != 0)
                return fmt("%s pool has no slots but array_offset %llu", pool_name(k), uoff);
            continue;
        }
        if (off % META_ARRAY_ALIGN != 0)
            return fmt("%s array_offset %llu is not a multiple of 4096", pool_name(k), uoff);
        if (off < META_HEADER_LEN)
            return fmt("%s array_offset %llu is inside the header", pool_name(k), uoff);
        if (n > (UINT64_MAX - off) / 8)
            return fmt("%s array of %llu slots at %llu overflows", pool_name(k), un, uoff);
        const uint64_t end = off + 8 * n;
        if (end > file_size)
            return fmt("file is %llu bytes, shorter than the %s array, which ends at %llu",
                       (unsigned long long)file_size, pool_name(k), (unsigned long long)end);
        m.num_slots[k] = n;
        m.array_offset[k] = off;
        spans[used++] = {off, end, k};
    }
    std::sort(spans, spans + used, [](const Span& a, const Span& b) {
        return a.begin != b.begin ? a.begin < b.begin : a.pool < b.pool;
    });
    for (int i = 1; i < used; i++)
        if (spans[i].begin < spans[i - 1].end)
            return fmt("%s and %s arrays overlap", pool_name(spans[i - 1].pool),
                       pool_name(spans[i].pool));
    out = std::move(m);
    return "";
}

MetaLoadResult load_slot_meta(const std::string& path, const std::string& storage_id,
                              const PoolSlots& num_slots) {
    check_storage_id(storage_id, "load_slot_meta");
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        if (num_slots[k] > META_MAX_SLOTS)
            throw std::invalid_argument(fmt("load_slot_meta: %s pool has %llu slots, above %llu",
                                            pool_name(k), (unsigned long long)num_slots[k],
                                            (unsigned long long)META_MAX_SLOTS));
    int fd = -1;
    // O_NONBLOCK: opening a FIFO must not wait for a writer; it is rejected below.
    if (const int e =
            sys::open_file(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK, 0, fd, fp::META_OPEN)) {
        if (e == ENOENT) return load_failure(MetaStatus::ABSENT, 0, path + " does not exist");
        return io_error(e, "open " + path);
    }
    sys::FdCloser closer{fd};
    struct stat st;
    if (const int e = sys::fstat_fd(fd, st, fp::META_FSTAT)) return io_error(e, "fstat " + path);
    if (!S_ISREG(st.st_mode))
        return load_failure(MetaStatus::IO_ERROR, EINVAL, path + " is not a regular file");
    const uint64_t size = (uint64_t)st.st_size;
    if (size < META_HEADER_LEN)
        return mismatch(path + ": " + std::to_string(size) + " bytes, shorter than the header");

    // A short read means the file shrank after the fstat: whoever did it may rewrite it.
    const auto read_at = [&](void* p, size_t len, uint64_t off) -> MetaLoadResult {
        const int e = sys::pread_all(fd, static_cast<uint8_t*>(p), len, off, fp::META_READ);
        if (e == sys::SHORT_READ) return mismatch(path + ": the file shrank while it was read");
        if (e != 0) return io_error(e, "read " + path);
        MetaLoadResult ok;
        ok.status = MetaStatus::OK;
        return ok;
    };
    uint8_t hdr[META_HEADER_LEN];
    if (MetaLoadResult r = read_at(hdr, sizeof(hdr), 0); r.status != MetaStatus::OK) return r;
    MetaHeader h;
    const std::string why = parse_meta_header(hdr, size, h);
    if (!why.empty()) return mismatch(path + ": " + why);
    if (h.storage_id != storage_id)
        return mismatch(path + ": storage_id is '" + h.storage_id + "', this run's is '" +
                        storage_id + "'");
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        if (h.num_slots[k] != num_slots[k])
            return mismatch(path + ": " + fmt("%s pool has %llu slots, this run's has %llu",
                                              pool_name(k), (unsigned long long)h.num_slots[k],
                                              (unsigned long long)num_slots[k]));

    MetaLoadResult r;
    try {
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++) r.arrays.pool[k].resize(num_slots[k]);
    } catch (const std::bad_alloc&) {
        uint64_t total = 0;
        for (uint64_t n : num_slots) total += 8 * n;
        return io_error(ENOMEM, "allocate " + std::to_string(total) + " bytes for " + path);
    }
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        if (num_slots[k] == 0) continue;
        MetaLoadResult e = read_at(r.arrays.pool[k].data(), 8 * num_slots[k], h.array_offset[k]);
        if (e.status != MetaStatus::OK) return e;
    }
    r.status = MetaStatus::OK;
    return r;
}

uint64_t MetaDrops::total() const {
    uint64_t t = zero_hash;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) t += mismatch[k] + cascade[k];
    return t;
}

MetaCheck check_against_meta(const LoadedCheckpoint& ck, const SlotMetaArrays& meta) {
    if (!ck.structure_checked())
        throw std::invalid_argument("check_against_meta: the checkpoint has not passed "
                                    "check_structure");
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint32_t want = ck.pool_slots((ComponentType)k);
        if (meta.pool[k].size() != want)
            throw std::invalid_argument(fmt("check_against_meta: the %s meta array has %zu "
                                            "entries, the checkpoint was checked against %u",
                                            pool_name(k), meta.pool[k].size(), want));
    }
    const size_t records = ck.num_records();
    MetaCheck m;
    m.checkpoint_crc32c = ck.file_crc32c();
    m.kept.assign(records, 0);
    m.first_block.assign(records, 0);
    m.mamba_kept.assign(records, 0);
    m.swa_kept.assign(ck.header().block_count, 0);   // check_structure matched it to the records
    std::vector<uint8_t> whole(records, 0);
    MetaDrops& d = m.dropped;

    // check_structure put every slot in [0, pool size), and the sizes match the arrays.
    const auto entry = [&](int k, int32_t s) { return meta.pool[k][(size_t)s]; };

    uint64_t base = 0;
    for (size_t r = 0; r < records; r++) {
        const CkptRecord rec = ck.record(r);
        const uint32_t n = rec.num_blocks;
        m.first_block[r] = base;
        // check_structure: parent_index is the root or an earlier record.
        const bool parent_whole = rec.parent_index == CKPT_ROOT_PARENT || whole[rec.parent_index];
        uint32_t kept = 0;
        if (parent_whole) {
            while (kept < n && rec.hashes[kept] != 0 &&
                   entry(FULL, rec.full_slots[kept]) == rec.hashes[kept])
                kept++;
            if (kept < n) {
                if (rec.hashes[kept] == 0) d.zero_hash++;
                else d.mismatch[FULL]++;
                d.cascade[FULL] += n - kept - 1;
            }
        } else {
            d.cascade[FULL] += n;
        }
        m.kept[r] = kept;
        whole[r] = kept == n;
        m.kept_slots[FULL] += kept;

        for (uint32_t i = 0; i < n; i++) {
            const int32_t s = rec.swa_slots[i];
            if (s == INVALID_COMPONENT_SLOT) continue;
            if (i >= kept) {
                d.cascade[SWA]++;
            } else if (entry(SWA, s) == rec.hashes[i]) {
                m.swa_kept[base + i] = 1;
                m.kept_slots[SWA]++;
            } else {
                d.mismatch[SWA]++;
            }
        }
        // The state belongs to the record's last block; a cut record has no place for it.
        if (rec.mamba_slot != INVALID_COMPONENT_SLOT) {
            if (kept < n) {
                d.cascade[MAMBA]++;
            } else if (entry(MAMBA, rec.mamba_slot) == rec.hashes[n - 1]) {
                m.mamba_kept[r] = 1;
                m.kept_slots[MAMBA]++;
            } else {
                d.mismatch[MAMBA]++;
            }
        }
        base += n;
    }
    return m;
}

IoResult create_slot_meta(const std::string& path, const std::string& storage_id,
                          const PoolSlots& num_slots) {
    check_storage_id(storage_id, "create_slot_meta");
    uint8_t h[META_HEADER_LEN] = {};
    std::memcpy(h, META_MAGIC, sizeof(META_MAGIC));
    wr32(h + META_OFF_VERSION, META_FORMAT_VERSION);
    wr32(h + META_OFF_HEADER_LEN, META_HEADER_LEN);
    wr32(h + META_OFF_STORAGE_ID_LEN, (uint32_t)storage_id.size());
    std::memcpy(h + META_OFF_STORAGE_ID, storage_id.data(), storage_id.size());
    uint64_t end = META_HEADER_LEN;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint64_t n = num_slots[k];
        if (n > META_MAX_SLOTS)
            throw std::invalid_argument(fmt("create_slot_meta: %s pool has %llu slots, above %llu",
                                            pool_name(k), (unsigned long long)n,
                                            (unsigned long long)META_MAX_SLOTS));
        if (n == 0) continue;
        const uint64_t off = (end + META_ARRAY_ALIGN - 1) / META_ARRAY_ALIGN * META_ARRAY_ALIGN;
        wr64(h + META_OFF_POOLS + k * META_POOL_LEN, n);
        wr64(h + META_OFF_POOLS + k * META_POOL_LEN + 8, off);
        end = off + 8 * n;
    }
    wr32(h + META_OFF_CRC, crc32c(0, h, META_OFF_CRC));

    const std::string tmp = path + ".tmp";
    if (const int e = sys::unlink_file(tmp, nullptr); e != 0 && e != ENOENT)
        return {IoOperation::UNLINK, e};
    int fd = -1;
    if (const int e =
            sys::open_file(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644, fd, nullptr))
        return {IoOperation::OPEN, e};
    IoResult r;
    // ftruncate leaves the arrays as holes, which read as zeros.
    if (const int e = sys::ftruncate_fd(fd, end, nullptr)) r = {IoOperation::WRITE, e};
    if (r.ok()) {
        if (const int e = sys::pwrite_all(fd, h, sizeof(h), 0, nullptr))
            r = {IoOperation::WRITE, e};
    }
    if (r.ok()) {
        if (const int e = sys::fsync_fd(fd, nullptr)) r = {IoOperation::FSYNC, e};
    }
    if (const int e = sys::close_fd(fd, nullptr); e != 0 && r.ok()) r = {IoOperation::CLOSE, e};
    if (r.ok()) {
        if (const int e = sys::rename_file(tmp, path, nullptr)) r = {IoOperation::RENAME, e};
    }
    if (!r.ok()) {
        sys::unlink_file(tmp, nullptr);
        return r;
    }
    if (const int e = sys::fsync_dir(sys::dir_of(path), nullptr))
        return {IoOperation::DIR_FSYNC, e};
    return r;
}

SlotMetaWriter::SlotMetaWriter(const std::string& path) {
    if (const int e = sys::open_file(path, O_RDWR | O_CLOEXEC, 0, fd_, nullptr))
        throw std::system_error(e, std::generic_category(), "open " + path);
    try {
        struct stat st;
        if (const int e = sys::fstat_fd(fd_, st, nullptr))
            throw std::system_error(e, std::generic_category(), "fstat " + path);
        if (!S_ISREG(st.st_mode)) throw std::runtime_error(path + " is not a regular file");
        const uint64_t size = (uint64_t)st.st_size;
        if (size < META_HEADER_LEN)
            throw std::runtime_error(path + ": " + std::to_string(size) +
                                     " bytes, shorter than the header");
        uint8_t hdr[META_HEADER_LEN];
        const int e = sys::pread_all(fd_, hdr, sizeof(hdr), 0, nullptr);
        if (e == sys::SHORT_READ) throw std::runtime_error(path + ": the file shrank while read");
        if (e != 0) throw std::system_error(e, std::generic_category(), "read " + path);
        const std::string why = parse_meta_header(hdr, size, hdr_);
        if (!why.empty()) throw std::runtime_error(path + ": " + why);
    } catch (...) {
        sys::close_fd(fd_, nullptr);
        fd_ = -1;
        throw;
    }
}

SlotMetaWriter::~SlotMetaWriter() {
    if (fd_ >= 0) sys::close_fd(fd_, nullptr);
}

uint64_t SlotMetaWriter::offset_of(ComponentType c, uint64_t slot) const {
    const int k = (int)c;
    if (!component_type_valid(c) || slot >= hdr_.num_slots[k])
        throw std::out_of_range(fmt("slot meta: %s slot %llu is outside [0, %llu)",
                                    component_type_name(c), (unsigned long long)slot,
                                    (unsigned long long)(component_type_valid(c)
                                                             ? hdr_.num_slots[k] : 0)));
    return hdr_.array_offset[k] + 8 * slot;
}

void SlotMetaWriter::put(ComponentType c, uint64_t slot, const uint64_t* values, size_t count) {
    const uint64_t off = offset_of(c, slot);
    const auto* p = reinterpret_cast<const uint8_t*>(values);
    if (const int e = sys::pwrite_all(fd_, p, count * sizeof(*values), off, nullptr))
        throw std::system_error(e, std::generic_category(), "slot meta: write");
}

void SlotMetaWriter::put_batch(ComponentType c, const int64_t* slots, const uint64_t* hashes, size_t count) {
    for (size_t i = 0; i < count; ++i) offset_of(c, slots[i]);
    // Other writers may own slots in the gaps.
    for (size_t i = 0; i < count;) {
        size_t end = i + 1;
        while (end < count && slots[end] == slots[end - 1] + 1) ++end;
        put(c, slots[i], hashes + i, end - i);
        i = end;
    }
}

void SlotMetaWriter::invalidate(ComponentType c, uint64_t slot) {
    const uint64_t zero = 0;
    put(c, slot, &zero, 1);
}

void SlotMetaWriter::invalidate_batch(ComponentType c, const int64_t* slots, size_t count) {
    const std::vector<uint64_t> zeros(count);
    put_batch(c, slots, zeros.data(), count);
}

void SlotMetaWriter::invalidate_all() {
    // Clear the arrays in place so existing workers keep using the same file.
    static constexpr uint8_t zeros[64 * 1024] = {};
    for (int k = 0; k < NUM_COMPONENT_TYPES; ++k) {
        uint64_t off = hdr_.array_offset[k];
        uint64_t left = hdr_.num_slots[k] * sizeof(uint64_t);
        while (left) {
            const size_t n = std::min<uint64_t>(left, sizeof(zeros));
            if (const int e = sys::pwrite_all(fd_, zeros, n, off, fp::META_CLEAR))
                throw std::system_error(e, std::generic_category(), "slot meta: invalidate_all");
            off += n;
            left -= n;
        }
    }
}

void SlotMetaWriter::publish(ComponentType c, uint64_t slot, uint64_t hash) {
    if (hash == 0) throw std::invalid_argument("slot meta: hash 0 means invalid; use invalidate()");
    put(c, slot, &hash, 1);
}

void SlotMetaWriter::publish_batch(ComponentType c, const int64_t* slots, const uint64_t* hashes, size_t count) {
    for (size_t i = 0; i < count; ++i)
        if (!hashes[i]) throw std::invalid_argument("slot meta: hash 0 means invalid; use invalidate_batch()");
    put_batch(c, slots, hashes, count);
}

uint64_t SlotMetaWriter::read(ComponentType c, uint64_t slot) const {
    uint64_t v = 0;
    const uint64_t off = offset_of(c, slot);
    const int e = sys::pread_all(fd_, reinterpret_cast<uint8_t*>(&v), sizeof(v), off, nullptr);
    if (e == sys::SHORT_READ)
        throw std::system_error(EIO, std::generic_category(), "slot meta: the file shrank");
    if (e != 0) throw std::system_error(e, std::generic_category(), "slot meta: read");
    return v;
}

void SlotMetaWriter::sync() {
    if (const int e = sys::fdatasync_fd(fd_, nullptr))
        throw std::system_error(e, std::generic_category(), "slot meta: fdatasync");
}

} // namespace radixshmem::persist
