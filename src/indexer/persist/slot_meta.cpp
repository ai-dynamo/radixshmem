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
#include <utility>

namespace radixshmem::persist {
namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

uint32_t header_crc(const MetaDiskHeader& h) {
    return crc32c(0, &h, offsetof(MetaDiskHeader, crc32c));
}

bool all_zero(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; i++)
        if (p[i] != 0) return false;
    return true;
}

const char* pool_name(int k) { return component_type_name((ComponentType)k); }

void validate_meta_config(const std::string& id, const PoolSlots& num_slots, const char* who) {
    if (id.empty() || id.size() > META_STORAGE_ID_MAX)
        throw std::invalid_argument(std::string(who) +
                                    ": storage_id must have 1 to 255 bytes, has " +
                                    std::to_string(id.size()));
    for (int k = 0; k < NUM_COMPONENT_TYPES; ++k)
        if (num_slots[k] > META_MAX_SLOTS)
            throw std::invalid_argument(fmt("%s: %s pool has %llu slots, above %llu", who,
                                            pool_name(k), (unsigned long long)num_slots[k],
                                            (unsigned long long)META_MAX_SLOTS));
}

MetaLoadResult load_failure(MetaStatus s, std::string reason) {
    MetaLoadResult r;
    r.status = s;
    r.reason = std::move(reason);
    return r;
}

MetaLoadResult io_error(int e, const std::string& what) {
    return load_failure(MetaStatus::IO_ERROR, what + ": " + strerror(e));
}

MetaLoadResult mismatch(std::string why) {
    return load_failure(MetaStatus::MISMATCH, std::move(why));
}

// The caller checks that the file holds the whole header. Returns '' on success.
std::string parse_meta_header(const uint8_t* hdr, uint64_t file_size, MetaHeader& out) {
    out = MetaHeader{};
    MetaDiskHeader h;
    std::memcpy(&h, hdr, sizeof(h));   // hdr may be unaligned
    if (std::memcmp(h.magic, META_MAGIC, sizeof(h.magic)) != 0) return "bad magic";
    if (h.format_version != META_FORMAT_VERSION)
        return fmt("unknown format_version %u", h.format_version);
    if (h.header_len != META_HEADER_LEN)
        return fmt("header_len is %u, not %u", h.header_len, META_HEADER_LEN);
    if (header_crc(h) != h.crc32c) return "header crc mismatch";
    if (h.reserved != 0) return "reserved is not 0";
    const uint32_t id_len = h.storage_id_len;
    if (id_len == 0 || id_len > META_STORAGE_ID_MAX)
        return fmt("storage_id_len %u is outside [1, %u]", id_len, META_STORAGE_ID_MAX);
    if (!all_zero(h.storage_id + id_len, sizeof(h.storage_id) - id_len))
        return "storage_id is not NUL padded";
    if (!all_zero(h.padding, sizeof(h.padding))) return "padding is not 0";

    MetaHeader m;
    m.storage_id.assign(h.storage_id, id_len);
    struct Span {
        uint64_t begin, end;
        int pool;
    };
    Span spans[NUM_COMPONENT_TYPES];
    int used = 0;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint64_t n = h.pools[k].num_slots, off = h.pools[k].array_offset;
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

enum class HeaderUse { RESTORE, WRITER };

MetaLoadResult read_meta_header(int fd, const std::string& path, MetaHeader& out, HeaderUse use) {
    const bool restore = use == HeaderUse::RESTORE;
    const auto failed = [&](int e, const char* op) {
        if (restore) return io_error(e, std::string(op) + " " + path);
        throw SlotMetaIOError(e, op, path);
    };
    struct stat st;
    if (const int e = sys::fstat_fd(fd, st, restore ? fp::META_FSTAT : nullptr))
        return failed(e, "fstat");
    if (!S_ISREG(st.st_mode))
        return load_failure(MetaStatus::IO_ERROR, path + " is not a regular file");
    const uint64_t size = (uint64_t)st.st_size;
    uint8_t hdr[META_HEADER_LEN];
    if (size < sizeof(hdr))
        return mismatch(path + ": " + std::to_string(size) + " bytes, shorter than the header");
    const int e = sys::pread_all(fd, hdr, sizeof(hdr), 0, restore ? fp::META_READ : nullptr);
    if (e == sys::SHORT_READ) return mismatch(path + ": the file shrank while it was read");
    if (e != 0) return failed(e, "read");
    const std::string why = parse_meta_header(hdr, size, out);
    if (!why.empty()) return mismatch(path + ": " + why);
    MetaLoadResult result;
    result.status = MetaStatus::OK;
    return result;
}

// Zero [off, stop) in chunks; unless blind, skip chunks that already read as zero.
int zero_chunks(int fd, uint64_t off, uint64_t stop, bool blind) {
    static constexpr uint8_t zeros[META_ARRAY_ALIGN] = {};
    uint8_t buf[sizeof(zeros)];
    while (off < stop) {
        const size_t n = std::min<uint64_t>(stop - off, sizeof(zeros));
        int e = blind ? 0 : sys::pread_all(fd, buf, n, off, nullptr);
        if (e == sys::SHORT_READ) return EIO;
        if (!e && (blind || !all_zero(buf, n))) e = sys::pwrite_all(fd, zeros, n, off, nullptr);
        if (e) return e;
        off += n;
    }
    return 0;
}

// The cache may show zeros over hashes still on disk: overwrite what SEEK_DATA reports as data, elsewhere
// zero only nonzero chunks.
int zero_after_failed_punch(int fd, uint64_t off, uint64_t end) {
    while (off < end) {
        uint64_t data = end, hole = end;
        const off_t d = ::lseek(fd, (off_t)off, SEEK_DATA);
        if (d >= 0 || errno != ENXIO) {  // ENXIO: no data at or after off
            const off_t h = d >= (off_t)off ? ::lseek(fd, d, SEEK_HOLE) : -1;
            // If either call fails or returns an offset out of order, treat the rest as data.
            data = h > d ? std::min(end, (uint64_t)d) : off;
            hole = h > d ? std::min(end, (uint64_t)h) : end;
        }
        if (const int e = zero_chunks(fd, off, data, false)) return e;
        if (const int e = zero_chunks(fd, data, hole, true)) return e;
        off = hole;
    }
    return 0;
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

MetaLoadResult load_slot_meta(const std::string& path, const std::string& storage_id,
                              const PoolSlots& num_slots) {
    validate_meta_config(storage_id, num_slots, "load_slot_meta");
    sys::FdCloser file{-1};
    // Avoid blocking on a FIFO before fstat.
    if (const int e =
            sys::open_file(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK, 0, file.fd, fp::META_OPEN)) {
        if (e == ENOENT) return load_failure(MetaStatus::ABSENT, path + " does not exist");
        return io_error(e, "open " + path);
    }
    MetaHeader h;
    MetaLoadResult r = read_meta_header(file.fd, path, h, HeaderUse::RESTORE);
    if (r.status != MetaStatus::OK) return r;
    if (h.storage_id != storage_id)
        return mismatch(path + ": storage_id is '" + h.storage_id + "', this run's is '" +
                        storage_id + "'");
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        if (h.num_slots[k] != num_slots[k])
            return mismatch(path + ": " + fmt("%s pool has %llu slots, this run's has %llu",
                                              pool_name(k), (unsigned long long)h.num_slots[k],
                                              (unsigned long long)num_slots[k]));

    try {
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++) r.arrays.pool[k].resize(num_slots[k]);
    } catch (const std::bad_alloc&) {
        uint64_t total = 0;
        for (uint64_t n : num_slots) total += 8 * n;
        return io_error(ENOMEM, "allocate " + std::to_string(total) + " bytes for " + path);
    }
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        if (num_slots[k] == 0) continue;
        auto* data = reinterpret_cast<uint8_t*>(r.arrays.pool[k].data());
        const int e = sys::pread_all(file.fd, data, sizeof(uint64_t) * num_slots[k],
                                     h.array_offset[k], fp::META_READ);
        if (e == sys::SHORT_READ) return mismatch(path + ": the file shrank while it was read");
        if (e != 0) return io_error(e, "read " + path);
    }
    return r;
}

MetaCheck check_against_meta(const CheckpointReader& ck, const SlotMetaArrays& meta) {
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
    m.swa_kept.assign(ck.header().block_count, 0);
    std::vector<uint8_t> whole(records, 0);
    MetaDrops& d = m.dropped;

    const auto entry = [&](int k, int32_t s) { return meta.pool[k][(size_t)s]; };

    uint64_t base = 0;
    for (size_t r = 0; r < records; r++) {
        const CkptRecord rec = ck.record(r);
        const uint32_t n = rec.num_blocks;
        m.first_block[r] = base;
        // Truncating a FULL prefix drops its descendants.
        const bool parent_whole = rec.parent_index == CKPT_ROOT_PARENT || whole[rec.parent_index];
        uint32_t kept = 0;
        if (parent_whole) {
            while (kept < n && rec.hashes[kept] != 0 &&
                   entry(FULL, rec.full_slots[kept]) == rec.hashes[kept])
                kept++;
            if (kept < n) {
                if (rec.hashes[kept] == 0) d.zero_hash++;
                else d.mismatch[FULL]++;
            }
        }
        m.kept[r] = kept;
        whole[r] = kept == n;
        m.kept_slots[FULL] += kept;

        for (uint32_t i = 0; i < kept; i++) {
            const int32_t s = rec.swa_slots[i];
            if (s == INVALID_COMPONENT_SLOT) continue;
            if (entry(SWA, s) == rec.hashes[i]) {
                m.swa_kept[base + i] = 1;
                m.kept_slots[SWA]++;
            } else {
                d.mismatch[SWA]++;
            }
        }
        // Mamba requires the complete record and its final hash.
        if (whole[r] && rec.mamba_slot != INVALID_COMPONENT_SLOT) {
            if (entry(MAMBA, rec.mamba_slot) == rec.hashes[n - 1]) {
                m.mamba_kept[r] = 1;
                m.kept_slots[MAMBA]++;
            } else {
                d.mismatch[MAMBA]++;
            }
        }
        base += n;
    }
    for (int k = 0; k < NUM_COMPONENT_TYPES; ++k) {
        const uint64_t total = ck.used_slot_count((ComponentType)k);
        const uint64_t direct = d.mismatch[k] + (k == FULL ? d.zero_hash : 0);
        d.cascade[k] = total - m.kept_slots[k] - direct;
    }
    return m;
}

IoResult create_slot_meta(const std::string& path, const std::string& storage_id,
                          const PoolSlots& num_slots) {
    validate_meta_config(storage_id, num_slots, "create_slot_meta");
    MetaDiskHeader h{};
    std::memcpy(h.magic, META_MAGIC, sizeof(h.magic));
    h.format_version = META_FORMAT_VERSION;
    h.header_len = sizeof(h);
    h.storage_id_len = (uint32_t)storage_id.size();
    std::memcpy(h.storage_id, storage_id.data(), storage_id.size());
    uint64_t end = sizeof(h);
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        const uint64_t n = num_slots[k];
        if (n == 0) continue;
        const uint64_t off = (end + META_ARRAY_ALIGN - 1) / META_ARRAY_ALIGN * META_ARRAY_ALIGN;
        h.pools[k] = {n, off};
        end = off + 8 * n;
    }
    h.crc32c = header_crc(h);

    const std::string tmp = path + ".tmp";
    if (const int e = sys::unlink_file(tmp, nullptr); e != 0 && e != ENOENT)
        return {IoOperation::UNLINK, e};
    int fd = -1;
    if (const int e =
            sys::open_file(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644, fd, nullptr))
        return {IoOperation::OPEN, e};
    IoResult r;
    // ftruncate leaves all hashes zero.
    if (const int e = sys::ftruncate_fd(fd, end, nullptr)) r = {IoOperation::WRITE, e};
    if (r.ok()) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&h);
        if (const int e = sys::pwrite_all(fd, bytes, sizeof(h), 0, nullptr))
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

SlotMetaWriter::SlotMetaWriter(const std::string& path) : path_(path) {
    sys::FdCloser file{-1};
    if (const int e = sys::open_file(path, O_RDWR | O_CLOEXEC, 0, file.fd, nullptr))
        throw SlotMetaIOError(e, "open", path);
    const auto result = read_meta_header(file.fd, path, hdr_, HeaderUse::WRITER);
    if (result.status != MetaStatus::OK) throw std::runtime_error(result.reason);
    fd_ = std::exchange(file.fd, -1);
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

void SlotMetaWriter::put(ComponentType c, uint64_t slot, const uint64_t* hashes, size_t count) {
    const uint64_t off = offset_of(c, slot);
    const auto* p = reinterpret_cast<const uint8_t*>(hashes);
    if (const int e = sys::pwrite_all(fd_, p, count * sizeof(*hashes), off, nullptr))
        throw SlotMetaIOError(e, "slot meta: write", path_);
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
    for (int k = 0; k < NUM_COMPONENT_TYPES; ++k) {
        const uint64_t off = hdr_.array_offset[k];
        const uint64_t end = off + hdr_.num_slots[k] * sizeof(uint64_t);
        if (end == off) continue;
        int err = sys::punch_hole(fd_, off, end - off, fp::META_CLEAR);
        if (err == EOPNOTSUPP || err == ENOSYS || err == EINVAL) {
            err = zero_chunks(fd_, off, end, false);  // without hole punching, skip zero chunks to keep holes
        } else if (err == ENOSPC || err == EDQUOT) {
            // ext4 with blocks smaller than pages can fail after zeroing cached pages; sync so a failed write raises.
            err = zero_after_failed_punch(fd_, off, end);
            if (!err) err = sys::fdatasync_fd(fd_, nullptr);
        }
        if (err) throw SlotMetaIOError(err, "slot meta: invalidate_all", path_);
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

void SlotMetaWriter::sync() {
    if (const int e = sys::fdatasync_fd(fd_, nullptr))
        throw SlotMetaIOError(e, "slot meta: fdatasync", path_);
}

} // namespace radixshmem::persist
