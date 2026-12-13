// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "component_kind.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace radixshmem::persist {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the checkpoint format is little endian");

// File: fixed header, geometry, zero padding to header_len, records, crc32c of all bytes before it.
inline constexpr char     CKPT_MAGIC[8] = {'R', 'S', 'C', 'K', 'P', 'T', '0', '1'};
inline constexpr uint32_t CKPT_FORMAT_VERSION = 1;
inline constexpr uint32_t CKPT_OFF_VERSION = 8;
inline constexpr uint32_t CKPT_OFF_HEADER_LEN = 12;
inline constexpr uint32_t CKPT_OFF_RECORDS_LEN = 16;
inline constexpr uint32_t CKPT_SIZE_FIELDS_END = 24;   // magic, version, header_len, records_len
inline constexpr uint32_t CKPT_OFF_CREATED_MS = 24;
inline constexpr uint32_t CKPT_OFF_SEQ = 32;
inline constexpr uint32_t CKPT_OFF_INDEX_ID = 40;
inline constexpr uint32_t CKPT_OFF_NODE_COUNT = 104;
inline constexpr uint32_t CKPT_OFF_BLOCK_COUNT = 112;
inline constexpr uint32_t CKPT_OFF_GEOMETRY_LEN = 120;
inline constexpr uint32_t CKPT_OFF_RESERVED = 124;
inline constexpr uint32_t CKPT_FIXED_HEADER = 128;   // geometry_json starts here
inline constexpr uint32_t CKPT_INDEX_ID_LEN = 64;
inline constexpr uint32_t CKPT_MAX_GEOMETRY = 1u << 20;
inline constexpr uint32_t CKPT_TRAILER = 4;
inline constexpr uint32_t CKPT_ROOT_PARENT = UINT32_MAX;   // parent_index of the root's children

// Record head; the tail holds hashes[n] u64 at 24, full[n] i32 at 24 + 8n, swa[n] i32 at 24 + 12n.
inline constexpr uint32_t CKPT_REC_OFF_PARENT = 0;
inline constexpr uint32_t CKPT_REC_OFF_NUM_BLOCKS = 4;
inline constexpr uint32_t CKPT_REC_OFF_AGE = 8;
inline constexpr uint32_t CKPT_REC_OFF_MAMBA = 16;
inline constexpr uint32_t CKPT_REC_OFF_RESERVED = 20;
inline constexpr uint32_t CKPT_RECORD_HEAD = 24;

inline constexpr uint32_t ckpt_header_len(size_t geometry_len) {
    return (uint32_t)((CKPT_FIXED_HEADER + geometry_len + 7) & ~size_t(7));
}
inline constexpr uint64_t ckpt_record_len(uint32_t num_blocks) {
    return CKPT_RECORD_HEAD + 16ull * num_blocks;
}

// Growable byte buffer that leaves new bytes uninitialized; 16-byte aligned; moved-from is empty.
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

    bool reserve(size_t cap);          // false when the allocation fails
    void touch_spare();                // writes each page past size(), so filling it does not fault
    uint8_t* grow(size_t n);           // the n new bytes; nullptr when the allocation fails
    uint8_t* data() { return p_.get(); }
    const uint8_t* data() const { return p_.get(); }
    size_t size() const { return size_; }

private:
    std::unique_ptr<uint8_t[]> p_;
    size_t size_ = 0, cap_ = 0;
};

// Header fields the writer supplies; node and block counts come from the records.
struct CkptMeta {
    std::string geometry;      // opaque to C++
    std::string index_id;      // logs only; cut to 63 bytes
    uint64_t    created_ms = 0;
    uint64_t    checkpoint_seq = 0;
};

// A checkpoint file built in memory: records are appended, then finish() fills header and crc.
class CheckpointImage {
public:
    explicit CheckpointImage(size_t geometry_len);   // throws std::invalid_argument past 1 MiB
    // Room for this many records, with every page touched; false when the allocation fails.
    bool reserve(uint64_t nodes, uint64_t blocks);
    // Writes a record head; returns its 16n-byte tail to fill before the next add.
    uint8_t* add_record(uint32_t parent_index, uint32_t num_blocks, uint64_t age_ns,
                        int32_t mamba_slot);
    uint64_t node_count() const { return nodes_; }
    uint64_t block_count() const { return blocks_; }
    bool finished() const { return finished_; }
    // meta.geometry must have the length given to the constructor; throws std::invalid_argument.
    void finish(const CkptMeta& meta);
    const uint8_t* data() const { return buf_.data(); }
    size_t size() const { return buf_.size(); }

private:
    size_t   geometry_len_;
    uint32_t header_len_;
    uint64_t nodes_ = 0, blocks_ = 0;
    bool     finished_ = false;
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
};

// One record, pointing into the LoadedCheckpoint that owns the bytes.
struct CkptRecord {
    uint32_t       parent_index;
    uint32_t       num_blocks;
    uint64_t       age_ns;
    int32_t        mamba_slot;
    const uint64_t* hashes;
    const int32_t*  full_slots;
    const int32_t*  swa_slots;
};

// Magic and version, then file size == header_len + records_len + 4; "" when they pass.
std::string check_magic_and_size(const uint8_t* p, size_t avail, uint64_t file_size);

class LoadedCheckpoint {
public:
    LoadedCheckpoint() = default;
    LoadedCheckpoint(LoadedCheckpoint&& o) noexcept { *this = std::move(o); }
    LoadedCheckpoint& operator=(LoadedCheckpoint&& o) noexcept;   // leaves o empty

    // Magic and version, file size, crc, then the header fields' consistency; "" on success.
    std::string parse(ByteBuffer file);
    // Record structure against this run's pool sizes (0 = no pool); "" on success, else cleared.
    std::string check_structure(uint32_t full_slots, uint32_t swa_slots, uint32_t mamba_slots);

    bool parsed() const { return parsed_; }
    bool structure_checked() const { return structure_ok_; }
    const CkptHeader& header() const { return hdr_; }
    std::string_view geometry() const;
    size_t num_records() const { return offsets_.size(); }     // after check_structure
    CkptRecord record(size_t i) const;                         // after check_structure
    const std::vector<int32_t>& used_slots(ComponentType c) const { return used_[(int)c]; }
    uint32_t pool_slots(ComponentType c) const { return limit_[(int)c]; }   // after check_structure
    uint64_t file_size() const { return file_.size(); }
    uint32_t file_crc32c() const;   // verified trailer of a parsed file

private:
    ByteBuffer file_;
    CkptHeader hdr_;
    uint32_t   geometry_len_ = 0;
    bool       parsed_ = false;
    bool       structure_ok_ = false;
    std::vector<uint64_t> offsets_;                     // file offset of each record
    std::vector<int32_t>  used_[NUM_COMPONENT_TYPES];   // slots the records hold, per pool
    uint32_t              limit_[NUM_COMPONENT_TYPES] = {};   // pool sizes check_structure passed
};

} // namespace radixshmem::persist
