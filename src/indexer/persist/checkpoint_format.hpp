// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "component_kind.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace radixshmem::persist {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the checkpoint format is little endian");

inline constexpr char     CKPT_MAGIC[8] = {'R', 'S', 'C', 'K', 'P', 'T', '0', '1'};
inline constexpr uint32_t CKPT_FORMAT_VERSION = 1;
inline constexpr uint32_t CKPT_MAX_GEOMETRY = 1u << 20;
inline constexpr uint32_t CKPT_ROOT_PARENT = UINT32_MAX;   // parent_index for top-level records

// Followed by geometry, zero padding to header_len, records and a CRC32C trailer.
struct CkptDiskHeader {
    char     magic[sizeof(CKPT_MAGIC)];
    uint32_t format_version;
    uint32_t header_len;
    uint64_t records_len;
    uint64_t created_ms;
    uint64_t checkpoint_seq;
    char     index_id[64];
    uint64_t node_count;
    uint64_t block_count;
    uint32_t geometry_len;
    uint32_t reserved;
};

// Followed by hashes[n] (u64), FULL[n] (i32) and SWA[n] (i32).
struct CkptRecordHeader {
    uint32_t parent_index;
    uint32_t num_blocks;
    uint64_t age_ns;
    int32_t  mamba_slot;
    uint32_t reserved;
};

static_assert(std::is_standard_layout_v<CkptDiskHeader> && std::is_trivially_copyable_v<CkptDiskHeader>);
static_assert(sizeof(CkptDiskHeader) == 128 && offsetof(CkptDiskHeader, header_len) == 12);
static_assert(offsetof(CkptDiskHeader, created_ms) == 24 && offsetof(CkptDiskHeader, index_id) == 40);
static_assert(offsetof(CkptDiskHeader, node_count) == 104 && offsetof(CkptDiskHeader, geometry_len) == 120);
static_assert(std::is_standard_layout_v<CkptRecordHeader> && std::is_trivially_copyable_v<CkptRecordHeader>);
static_assert(sizeof(CkptRecordHeader) == 24 && offsetof(CkptRecordHeader, age_ns) == 8);
static_assert(offsetof(CkptRecordHeader, mamba_slot) == 16);

inline constexpr uint32_t ckpt_header_len(size_t geometry_len) {
    return (uint32_t)((sizeof(CkptDiskHeader) + geometry_len + 7) & ~size_t(7));
}
inline constexpr uint64_t ckpt_record_len(uint32_t num_blocks) {
    return sizeof(CkptRecordHeader) + 16ull * num_blocks;
}

// 16-byte aligned. New bytes are uninitialized.
class ByteBuffer {
public:
    ByteBuffer() = default;
    ByteBuffer(ByteBuffer&& o) noexcept { *this = std::move(o); }
    ByteBuffer& operator=(ByteBuffer&& o) noexcept {
        p_ = std::move(o.p_);
        size_ = std::exchange(o.size_, 0);
        cap_ = std::exchange(o.cap_, 0);
        return *this;
    }
    static ByteBuffer copy_of(const void* data, size_t len);

    bool reserve(size_t cap);          // false on allocation failure
    void touch_spare();                // prefault unused capacity
    uint8_t* grow(size_t n);           // new bytes, or nullptr on failure
    uint8_t* data() { return p_.get(); }
    const uint8_t* data() const { return p_.get(); }
    size_t size() const { return size_; }

private:
    std::unique_ptr<uint8_t[]> p_;
    size_t size_ = 0, cap_ = 0;
};

struct CkptMeta {
    std::string geometry;      // opaque to C++
    std::string index_id;      // diagnostic ID truncated to 63 bytes
    uint64_t    created_ms = 0;
    uint64_t    checkpoint_seq = 0;
};

class CheckpointBuilder {
public:
    explicit CheckpointBuilder(size_t geometry_len);   // 1 MiB limit
    // Prefaults the export buffer. Returns false on allocation failure.
    bool reserve(uint64_t nodes, uint64_t blocks);
    // Fill the returned tail (16 bytes per block) before the next append.
    uint8_t* add_record(uint32_t parent_index, uint32_t num_blocks, uint64_t age_ns,
                        int32_t mamba_slot);
    uint64_t node_count() const { return nodes_; }
    uint64_t block_count() const { return blocks_; }
    bool is_complete() const { return complete_; }
    // Writes the header and CRC32C. Geometry must be geometry_len bytes.
    void complete(const CkptMeta& meta);
    const uint8_t* data() const { return buf_.data(); }
    size_t size() const { return buf_.size(); }

private:
    size_t   geometry_len_;
    uint32_t header_len_;
    uint64_t nodes_ = 0, blocks_ = 0;
    bool     complete_ = false;
    ByteBuffer buf_;
};

struct CkptHeader {
    uint32_t    format_version = 0;
    uint32_t    header_len = 0;
    uint64_t    records_len = 0;
    uint64_t    created_ms = 0;
    uint64_t    checkpoint_seq = 0;
    std::string index_id;
    uint64_t    node_count = 0;
    uint64_t    block_count = 0;
    uint32_t    geometry_len = 0;
};

// Borrows arrays from CheckpointReader.
struct CkptRecord {
    uint32_t       parent_index;
    uint32_t       num_blocks;
    uint64_t       age_ns;
    int32_t        mamba_slot;
    const uint64_t* hashes;
    const int32_t*  full_slots;
    const int32_t*  swa_slots;
};

// Returns an empty string for valid magic, version and file size.
std::string check_magic_and_size(const CkptDiskHeader& header, uint64_t file_size);

class CheckpointReader {
public:
    CheckpointReader() = default;
    CheckpointReader(CheckpointReader&& o) noexcept { *this = std::move(o); }
    CheckpointReader& operator=(CheckpointReader&& o) noexcept;

    // Checks the header and CRC32C. Both validators return an empty string on success.
    std::string parse(ByteBuffer file);
    // Validate pool bounds and slot uniqueness before reading records or counts.
    std::string check_structure(uint32_t full_slots, uint32_t swa_slots, uint32_t mamba_slots);

    bool parsed() const { return file_.size() != 0; }
    bool structure_checked() const { return structure_ok_; }
    const CkptHeader& header() const { return hdr_; }
    std::string_view geometry() const;
    size_t num_records() const { return offsets_.size(); }
    CkptRecord record(size_t i) const;
    uint64_t used_slot_count(ComponentType c) const { return used_count_[(int)c]; }
    uint32_t pool_slots(ComponentType c) const { return limit_[(int)c]; }
    uint64_t file_size() const { return file_.size(); }
    uint32_t file_crc32c() const;   // verified trailer

private:
    ByteBuffer file_;
    CkptHeader hdr_;
    bool structure_ok_ = false;
    std::vector<uint64_t> offsets_;
    std::array<uint64_t, NUM_COMPONENT_TYPES> used_count_{};
    std::array<uint32_t, NUM_COMPONENT_TYPES> limit_{};
};

} // namespace radixshmem::persist
