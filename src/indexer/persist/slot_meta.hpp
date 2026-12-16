// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Slot meta file (design 6.1): per storage slot, the hash of the block last written whole into
// it, 0 while it is being written. At bring-up the server reads it and keeps only the checkpoint
// blocks whose entry equals the block's hash (design 6.4 step 4). The client writes it; the server
// only reads it.

#pragma once

#include "checkpoint_file.hpp"
#include "checkpoint_format.hpp"
#include "component_kind.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace radixshmem::persist {

// Header: 4096 bytes, little endian; then one u64 array per pool, at the pool's array_offset.
inline constexpr char     META_MAGIC[8] = {'R', 'S', 'S', 'L', 'M', 'E', 'T', 'A'};
inline constexpr uint32_t META_FORMAT_VERSION = 1;
inline constexpr uint32_t META_HEADER_LEN = 4096;
inline constexpr uint32_t META_OFF_VERSION = 8;
inline constexpr uint32_t META_OFF_HEADER_LEN = 12;
inline constexpr uint32_t META_OFF_STORAGE_ID_LEN = 16;
inline constexpr uint32_t META_OFF_RESERVED = 20;
inline constexpr uint32_t META_OFF_STORAGE_ID = 24;    // char[256], NUL padded
inline constexpr uint32_t META_STORAGE_ID_FIELD = 256;
inline constexpr uint32_t META_STORAGE_ID_MAX = 255;   // as Geometry.storage_id (design 5.2)
inline constexpr uint32_t META_OFF_POOLS = 280;        // FULL, SWA, MAMBA: num_slots, array_offset
inline constexpr uint32_t META_POOL_LEN = 16;
inline constexpr uint32_t META_OFF_PAD = 328;          // zero up to the crc
inline constexpr uint32_t META_OFF_CRC = 4092;         // crc32c of bytes [0, 4092)
inline constexpr uint64_t META_ARRAY_ALIGN = 4096;
inline constexpr uint64_t META_MAX_SLOTS = 1ull << 31;   // checkpoint slots are i32

using PoolSlots = std::array<uint64_t, NUM_COMPONENT_TYPES>;   // per ComponentType; 0 = no pool

struct MetaHeader {
    std::string storage_id;
    PoolSlots   num_slots{};
    PoolSlots   array_offset{};
};

// Checks a 4096-byte header from a file of file_size bytes; "" on success. Beyond magic, version,
// header_len and crc: reserved and padding are 0, storage_id has 1-255 bytes and is NUL padded,
// an empty pool has array_offset 0, and arrays are 4096-aligned, after the header, inside the
// file and disjoint.
std::string parse_meta_header(const uint8_t* hdr, uint64_t file_size, MetaHeader& out);

enum class MetaStatus : uint8_t {
    ABSENT,     // no file: drop the checkpoint, start empty
    IO_ERROR,   // open, fstat or read failed, or not a regular file: bring-up fails
    MISMATCH,   // bad header, other storage_id or pool size, file shorter than its arrays: empty
    OK,
};
const char* meta_status_name(MetaStatus s);

struct SlotMetaArrays {
    std::vector<uint64_t> pool[NUM_COMPONENT_TYPES];   // entry per slot, by ComponentType
};

struct MetaLoadResult {
    MetaStatus     status = MetaStatus::ABSENT;
    int            err = 0;       // errno for IO_ERROR
    std::string    reason;        // why IO_ERROR or MISMATCH
    SlotMetaArrays arrays;        // OK only
};

// Reads the header, checks it against this run's storage_id and pool sizes, then preads every
// array through the page cache. Call it after the fence (design 5.3); entries read before it can
// be stale. A file that shrinks during the read is a MISMATCH. Throws std::invalid_argument for a
// storage_id that is empty or longer than 255 bytes, or a pool above META_MAX_SLOTS.
MetaLoadResult load_slot_meta(const std::string& path, const std::string& storage_id,
                              const PoolSlots& num_slots);

// Slots the check gives up, per pool (ComponentType index) and reason. Each slot counts once.
struct MetaDrops {
    // FULL: the block where a record is cut, its entry differing from its hash. SWA, MAMBA: the
    // cell of a kept block, or the state of a record kept whole, whose entry differs.
    PoolSlots mismatch{};
    uint64_t  zero_hash = 0;  // the block where a record is cut, its hash being 0
    // FULL: blocks after the cut, and every block of a record whose parent is not kept whole.
    // SWA, MAMBA: cells on or after the cut, and states of records not kept whole.
    PoolSlots cascade{};
    uint64_t total() const;
};

struct MetaCheck {
    uint32_t checkpoint_crc32c = 0;   // guard against mixing up two checkpoints of the same size
    std::vector<uint32_t> kept;          // per record: leading blocks kept
    std::vector<uint64_t> first_block;   // per record: index of its block 0 in swa_kept
    std::vector<uint8_t>  swa_kept;      // per block, records in file order: its SWA cell stays
    std::vector<uint8_t>  mamba_kept;    // per record: its Mamba slot stays
    PoolSlots             kept_slots{};  // per pool
    MetaDrops             dropped;
};

// Design 6.4 step 4, records in file order:
//   - a record whose parent is not kept whole is dropped;
//   - otherwise it keeps blocks up to the first whose hash is 0 or differs from meta_full;
//   - a kept block's SWA cell stays when meta_swa matches; cells past the cut go with the blocks;
//   - the Mamba slot stays when the record is kept whole and meta_mamba matches its last hash.
// Throws std::invalid_argument unless the checkpoint passed check_structure with pool sizes
// equal to the arrays' sizes.
MetaCheck check_against_meta(const LoadedCheckpoint& ck, const SlotMetaArrays& meta);

// Creates path for a new storage (design 6.1): the header and zeroed arrays go to <path>.tmp,
// which is fsynced and renamed over path; then the directory is fsynced. Arrays are laid out in
// pool order, each at the next multiple of 4096. A failed ftruncate is reported as WRITE. Throws
// std::invalid_argument for a bad storage_id or more than META_MAX_SLOTS slots in a pool.
IoResult create_slot_meta(const std::string& path, const std::string& storage_id,
                          const PoolSlots& num_slots);

// Writes entries of an existing meta file, each with one 8-byte pwrite through the page cache,
// so writers in other threads or processes never overwrite each other's entries. For every write
// into a slot S (design 6.1): invalidate(S); write the data and wait for all of it;
// publish(S, hash); insert. Without power-loss protection no fsync is needed.
class SlotMetaWriter {
public:
    // Opens path read-write and checks the header; throws std::runtime_error.
    explicit SlotMetaWriter(const std::string& path);
    ~SlotMetaWriter();
    SlotMetaWriter(const SlotMetaWriter&) = delete;
    SlotMetaWriter& operator=(const SlotMetaWriter&) = delete;

    const MetaHeader& header() const { return hdr_; }
    // Throw std::out_of_range for a slot outside the pool and std::system_error on I/O errors,
    // EIO when the file has shrunk.
    void invalidate(ComponentType c, uint64_t slot);
    // Drain all writers first. On error, retry the full clear before resetting the index.
    void invalidate_all();
    void publish(ComponentType c, uint64_t slot, uint64_t hash);   // invalid_argument for 0
    uint64_t read(ComponentType c, uint64_t slot) const;
    // fdatasync: with power-loss protection, after invalidations and before the data writes.
    void sync();

private:
    uint64_t offset_of(ComponentType c, uint64_t slot) const;
    void put(ComponentType c, uint64_t slot, uint64_t value);

    int        fd_ = -1;
    MetaHeader hdr_;
};

} // namespace radixshmem::persist
