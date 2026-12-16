// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "export.hpp"

#include "checkpoint_format.hpp"
#include "failpoint.hpp"
#include "radix_tree.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <new>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace radixshmem {

using persist::CheckpointBuilder;
using Status = CheckpointExport::Status;

namespace {

constexpr long kLockPollNs = 100'000'000;

// manylinux_2_28 lacks clockrdlock. Recompute the wall-clock deadline each poll.
bool read_lock_polling(pthread_rwlock_t* rw, const std::function<bool()>& give_up) {
    for (;;) {
        timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_nsec += kLockPollNs;
        if (until.tv_nsec >= 1'000'000'000) {
            until.tv_sec++;
            until.tv_nsec -= 1'000'000'000;
        }
        const int e = pthread_rwlock_timedrdlock(rw, &until);
        if (e == 0) return true;
        if (e != ETIMEDOUT)
            throw std::system_error(e, std::generic_category(), "pthread_rwlock_timedrdlock");
        if (give_up && give_up()) return false;
    }
}

// Adopts an already held read lock.
class ReadLockGuard {
public:
    explicit ReadLockGuard(RadixShmemTree& t) : t_(t) {}
    ~ReadLockGuard() { t_.read_unlock(); }
    ReadLockGuard(const ReadLockGuard&) = delete;
    ReadLockGuard& operator=(const ReadLockGuard&) = delete;

private:
    RadixShmemTree& t_;
};

CheckpointExport failed(Status s, std::string why) {
    CheckpointExport r;
    r.status = s;
    r.reason = std::move(why);
    return r;
}

CheckpointExport bad_node(uint32_t id, const char* what) {
    return failed(Status::BAD_TREE, "node " + std::to_string(id) + " " + what);
}

void require_new_image(const CheckpointBuilder& img) {
    if (img.is_complete() || img.node_count() != 0)
        throw std::invalid_argument("export_checkpoint: the image is not new");
}

} // namespace

CheckpointExport RadixShmemTree::prepare_export(CheckpointBuilder& img, ExportWorkspace& work) const try {
    require_new_image(img);
    work.visited.clear();
    // Allow for inserts before the read lock.
    uint64_t nodes = nodes_.size(), blocks = total_blocks();
    nodes += nodes / 8 + 16;
    blocks += blocks / 8 + 64;
    if (!img.reserve(nodes, blocks))
        return failed(Status::NO_MEMORY, "cannot reserve the checkpoint image");
    work.stack.resize(nodes);
    work.stack.clear();
    work.visited.assign((node_pool_capacity() + 63ull) / 64, 0);
    return {};
} catch (const std::bad_alloc&) {
    return failed(Status::NO_MEMORY, "out of memory while preparing export");
}

CheckpointExport RadixShmemTree::export_checkpoint(CheckpointBuilder& img, ExportWorkspace work,
                                                   const std::function<bool()>& give_up) try {
    require_new_image(img);
    if (work.visited.size() * 64 < node_pool_capacity())
        throw std::invalid_argument("export_checkpoint: workspace is not prepared for this tree");
    auto& stack = work.stack;
    auto& visited = work.visited;
    if (!read_lock_polling(rwlock(), give_up))
        return failed(Status::GAVE_UP, "gave up waiting for the read lock");
    ReadLockGuard lock(*this);
    persist::fp::hit(persist::fp::EXPORT);
    const uint64_t now = now_ts();
    const ShmHeader* hdr = header();
    CheckpointExport r;
    r.mod_count = hdr->mod_count.load(std::memory_order_relaxed);
    r.reset_generation = hdr->reset_generation.load(std::memory_order_relaxed);
    const uint32_t capacity = hdr->node_pool_capacity;
    const bool swa_lane = data_.has_swa_lane();
    const uint64_t data_lo = hdr->data_pool_offset;
    const uint64_t data_hi = std::min<uint64_t>(data_lo + hdr->data_pool_total_size, size_);
    auto push_children = [&](uint32_t id, uint32_t record) {
        return child_table_.for_each_child_checked(
            nodes_.get(id), [&](uint32_t c) { stack.push_back({c, record, id}); });
    };

    // Guard against cycles and out-of-bounds reads in a corrupt tree.
    const uint32_t root = hdr->root_node_id;
    if (root >= capacity) return failed(Status::BAD_TREE, "root id is outside the node pool");
    if (!push_children(root, persist::CKPT_ROOT_PARENT)) return bad_node(root, "has a bad child chain");
    while (!stack.empty()) {
        const auto f = stack.back();
        stack.pop_back();
        if (f.id >= capacity) return bad_node(f.id, "is outside the node pool");
        uint64_t& seen = visited[f.id >> 6];
        const uint64_t bit = 1ull << (f.id & 63);
        if (seen & bit) return bad_node(f.id, "is reached twice");
        seen |= bit;
        const TreeNode* nd = nodes_.get(f.id);
        if (nd->parent_id != f.parent_node) return bad_node(f.id, "does not point back to its parent");
        const uint32_t n = nd->num_blocks;
        const uint64_t off = nd->data_offset;
        if (n == 0 || n > (uint32_t)BuddyHeader::MAX_DATA_BLOCKS || off == INVALID_OFFSET ||
            off < data_lo || off + data_block_bytes((int)n, swa_lane) > data_hi)
            return bad_node(f.id, "has a bad block count or data offset");

        const uint64_t index = img.node_count();
        const uint64_t t = nd->last_access_time.load(std::memory_order_relaxed);
        // Concurrent readers can set last_access_time after `now`.
        uint8_t* tail = img.add_record(f.parent_record, n, now > t ? now - t : 0,
                                       has_mamba_ ? nd->mamba_checkpoint_slot
                                                  : INVALID_COMPONENT_SLOT);
        // DataPool stores hashes, FULL and optional SWA in record order.
        const auto* lanes = reinterpret_cast<const uint8_t*>(data_.get_hashes(off));
        if (swa_lane) {
            std::memcpy(tail, lanes, 16ull * n);
        } else {
            std::memcpy(tail, lanes, 12ull * n);
            std::memset(tail + 12ull * n, 0xFF, 4ull * n);   // INVALID_COMPONENT_SLOT
        }
        if (!push_children(f.id, (uint32_t)index)) return bad_node(f.id, "has a bad child chain");
    }
    r.locked_ns = now_ts() - now;
    return r;
} catch (const std::bad_alloc&) {
    return failed(Status::NO_MEMORY, "out of memory while exporting");
}

} // namespace radixshmem
