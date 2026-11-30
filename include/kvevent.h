// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace radixshmem {

static constexpr uint32_t KVEVENT_HASHES_PER_ENTRY = 14;

enum KvEventKind : uint32_t {
    KVEVENT_REMOVED = 0,
    KVEVENT_STORED = 1,
    KVEVENT_CLEARED = 2,   // tree reset; no hashes
};

struct KvEventEntry {
    std::atomic<uint64_t> seq;   // 1-based, written last (seqlock); 0 = never written
    uint32_t num_hashes;
    uint32_t kind;   // KvEventKind
    uint64_t hashes[KVEVENT_HASHES_PER_ENTRY];
};
static_assert(sizeof(KvEventEntry) == 128, "KvEventEntry must stay 128 bytes");

// Followed by `capacity` entries.
struct KvEventRingHeader {
    uint32_t capacity;       // power of two; 0 = no ring
    uint32_t _pad;
    std::atomic<uint64_t> head;   // entries ever reserved
};

inline uint64_t kvevent_ring_bytes(uint32_t capacity) {
    if (capacity == 0) return 0;
    return sizeof(KvEventRingHeader) + (uint64_t)capacity * sizeof(KvEventEntry);
}

uint32_t kvevent_ring_normalize_capacity(uint32_t requested);

// Lock-free, multi-producer; a full ring overwrites the oldest entries.
class KvEventRingWriter {
public:
    KvEventRingWriter() = default;
    explicit KvEventRingWriter(void* base);   // null = disabled

    bool enabled() const { return hdr_ != nullptr; }
    void publish(KvEventKind kind, const uint64_t* hashes, uint32_t count);
    static void init(void* base, uint32_t capacity);

private:
    KvEventRingHeader* hdr_ = nullptr;
    KvEventEntry* entries_ = nullptr;
};

class KvEventRingReader {
public:
    struct Record {
        KvEventKind kind;
        std::vector<uint64_t> hashes;
    };
    struct DrainResult {
        std::vector<Record> records;   // in order; adjacent entries of one kind merged
        bool overflow = false;         // entries were lost
    };

    KvEventRingReader() = default;
    explicit KvEventRingReader(void* base);

    bool enabled() const { return hdr_ != nullptr; }

    void seek_to_head();
    DrainResult drain(size_t max_hashes = 65536);

private:
    void lost(DrainResult& out, size_t& total);

    KvEventRingHeader* hdr_ = nullptr;
    KvEventEntry* entries_ = nullptr;
    uint64_t cursor_ = 0;
    uint64_t stuck_cursor_ = UINT64_MAX;
    std::chrono::steady_clock::time_point stuck_since_;
};

}  // namespace radixshmem
