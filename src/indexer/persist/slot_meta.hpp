// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "checkpoint_store.hpp"
#include "checkpoint_format.hpp"
#include "component_kind.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

namespace radixshmem::persist {

// One 64-bit hash per slot. Zero marks an invalid slot.
inline constexpr char     META_MAGIC[8] = {'R', 'S', 'S', 'L', 'M', 'E', 'T', 'A'};
inline constexpr uint32_t META_FORMAT_VERSION = 1;
inline constexpr uint32_t META_HEADER_LEN = 4096;
inline constexpr uint32_t META_STORAGE_ID_FIELD = 256;
inline constexpr uint32_t META_STORAGE_ID_MAX = META_STORAGE_ID_FIELD - 1;   // trailing NUL
inline constexpr uint64_t META_ARRAY_ALIGN = 4096;
inline constexpr uint64_t META_MAX_SLOTS = 1ull << 31;   // signed 32-bit slot IDs

struct MetaPoolDesc {
    uint64_t num_slots;
    uint64_t array_offset;
};

// Little-endian with zeroed unused bytes.
struct MetaDiskHeader {
    char         magic[sizeof(META_MAGIC)];
    uint32_t     format_version;
    uint32_t     header_len;
    uint32_t     storage_id_len;
    uint32_t     reserved;
    char         storage_id[META_STORAGE_ID_FIELD];
    MetaPoolDesc pools[NUM_COMPONENT_TYPES];   // FULL, SWA, MAMBA
    uint8_t      padding[3764];
    uint32_t     crc32c;                       // covers preceding header bytes
};

static_assert(std::is_standard_layout_v<MetaDiskHeader> && std::is_trivially_copyable_v<MetaDiskHeader>);
static_assert(sizeof(MetaPoolDesc) == 16 && offsetof(MetaPoolDesc, array_offset) == 8);
static_assert(sizeof(MetaDiskHeader) == META_HEADER_LEN);
static_assert(offsetof(MetaDiskHeader, format_version) == 8);
static_assert(offsetof(MetaDiskHeader, header_len) == 12);
static_assert(offsetof(MetaDiskHeader, storage_id_len) == 16);
static_assert(offsetof(MetaDiskHeader, reserved) == 20);
static_assert(offsetof(MetaDiskHeader, storage_id) == 24);
static_assert(offsetof(MetaDiskHeader, pools) == 280);
static_assert(offsetof(MetaDiskHeader, padding) == 328);
static_assert(offsetof(MetaDiskHeader, crc32c) == 4092);

inline constexpr int FULL = static_cast<int>(ComponentType::FULL);
inline constexpr int SWA = static_cast<int>(ComponentType::SWA);
inline constexpr int MAMBA = static_cast<int>(ComponentType::MAMBA);

using PoolSlots = std::array<uint64_t, NUM_COMPONENT_TYPES>;   // indexed by ComponentType

struct MetaHeader {
    std::string storage_id;
    PoolSlots   num_slots{};
    PoolSlots   array_offset{};
};

// ABSENT and MISMATCH skip recovery. IO_ERROR aborts startup.
enum class MetaStatus : uint8_t {
    ABSENT,
    IO_ERROR,
    MISMATCH,
    OK,
};
const char* meta_status_name(MetaStatus s);

struct SlotMetaArrays {
    std::vector<uint64_t> pool[NUM_COMPONENT_TYPES];
};

struct MetaLoadResult {
    MetaStatus     status = MetaStatus::ABSENT;
    std::string    reason;
    SlotMetaArrays arrays;        // OK only
};

// Recovery requires the exclusive writer lock.
MetaLoadResult load_slot_meta(const std::string& path, const std::string& storage_id,
                              const PoolSlots& num_slots);

struct MetaDrops {
    PoolSlots mismatch{};
    uint64_t  zero_hash = 0;  // FULL slots with a zero hash at the cut
    PoolSlots cascade{};      // slots lost to prefix truncation
};

struct MetaCheck {
    uint32_t checkpoint_crc32c = 0;
    std::vector<uint32_t> kept;          // FULL prefix length per record
    std::vector<uint64_t> first_block;   // per-record offset into swa_kept
    std::vector<uint8_t>  swa_kept;      // per block
    std::vector<uint8_t>  mamba_kept;    // per record
    PoolSlots             kept_slots{};
    MetaDrops             dropped;
};

// Requires check_structure() with matching pool sizes.
MetaCheck check_against_meta(const CheckpointReader& ck, const SlotMetaArrays& meta);

// For new storage only. Replaces the file with zeroed hashes.
IoResult create_slot_meta(const std::string& path, const std::string& storage_id,
                          const PoolSlots& num_slots);

struct SlotMetaIOError : std::system_error {
    SlotMetaIOError(int err, const char* op, const std::string& path)
        : std::system_error(err, std::generic_category(), op), path(path) {}
    std::string path;
};

// Invalidate before SSD writes. Publish after success, before indexing.
class SlotMetaWriter {
public:
    explicit SlotMetaWriter(const std::string& path);
    ~SlotMetaWriter();
    SlotMetaWriter(const SlotMetaWriter&) = delete;
    SlotMetaWriter& operator=(const SlotMetaWriter&) = delete;

    const MetaHeader& header() const { return hdr_; }
    void invalidate(ComponentType c, uint64_t slot);
    void invalidate_batch(ComponentType c, const int64_t* slots, size_t count);
    // Drain writers first. Retry failed clears before index reset.
    void invalidate_all();
    void publish(ComponentType c, uint64_t slot, uint64_t hash);
    void publish_batch(ComponentType c, const int64_t* slots, const uint64_t* hashes, size_t count);
    // Sync invalidations before data writes for power-loss protection.
    void sync();

private:
    uint64_t offset_of(ComponentType c, uint64_t slot) const;
    void put(ComponentType c, uint64_t slot, const uint64_t* hashes, size_t count);
    void put_batch(ComponentType c, const int64_t* slots, const uint64_t* hashes, size_t count);

    std::string path_;
    int         fd_ = -1;
    MetaHeader  hdr_;
};

} // namespace radixshmem::persist
