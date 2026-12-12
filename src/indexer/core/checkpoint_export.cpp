// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RadixShmemTree::export_checkpoint(): the tree's nodes as checkpoint records, copied under the read lock.

#include "radix_tree.h"
#include "checkpoint_format.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace radixshmem {

using persist::CheckpointImage;
using Status = CheckpointExport::Status;

namespace {

// Releases the read lock on every return, and when a growing image throws bad_alloc.
class ReadLockGuard {
public:
    explicit ReadLockGuard(RadixShmemTree& t) : t_(t) { t_.read_lock(); }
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

} // namespace

CheckpointExport RadixShmemTree::export_checkpoint(CheckpointImage& img) {
    if (img.finished() || img.node_count() != 0)
        throw std::invalid_argument("export_checkpoint: the image is not new");
    // Sized before the lock; the slack covers inserts that finish before it is taken.
    uint64_t nodes = nodes_.size(), blocks = total_blocks();
    nodes += nodes / 8 + 16;
    blocks += blocks / 8 + 64;
    std::vector<ExportFrame> stack;
    std::vector<uint64_t> visited;
    try {
        // Every page is written here, so the copy under the lock does not page-fault.
        if (!img.reserve(nodes, blocks))
            return failed(Status::NO_MEMORY, "cannot reserve the checkpoint image");
        stack.resize(nodes);
        stack.clear();
        visited.assign((header()->node_pool_capacity + 63ull) / 64, 0);
        return export_locked(img, stack, visited);
    } catch (const std::bad_alloc&) {
        return failed(Status::NO_MEMORY, "out of memory while exporting");
    }
}

CheckpointExport RadixShmemTree::export_locked(CheckpointImage& img, std::vector<ExportFrame>& stack,
                                               std::vector<uint64_t>& visited) {
    ReadLockGuard lock(*this);
    const uint64_t now = now_ts();
    const ShmHeader* hdr = header();
    CheckpointExport r;
    r.mod_count = hdr->mod_count.load(std::memory_order_relaxed);
    const uint32_t capacity = hdr->node_pool_capacity;
    const bool swa_lane = data_.has_swa_lane();
    const uint64_t data_lo = hdr->data_pool_offset;
    const uint64_t data_hi = std::min<uint64_t>(data_lo + hdr->data_pool_total_size, size_);
    auto push_children = [&](uint32_t id, uint32_t record) {
        return child_table_.for_each_child_checked(
            nodes_.get(id), [&](uint32_t c) { stack.push_back({c, record, id}); });
    };

    // A sound tree passes every check below; they keep a corrupt one from looping or reading
    // out of bounds while the lock is held, as tree_dump does.
    const uint32_t root = hdr->root_node_id;
    if (root >= capacity) return failed(Status::BAD_TREE, "root id is outside the node pool");
    if (!push_children(root, persist::CKPT_ROOT_PARENT)) return bad_node(root, "has a bad child chain");
    while (!stack.empty()) {
        const ExportFrame f = stack.back();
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
        // A query under a concurrent read lock can touch a node after `now`.
        uint8_t* tail = img.add_record(f.parent_record, n, now > t ? now - t : 0,
                                       has_mamba_ ? nd->mamba_checkpoint_slot
                                                  : INVALID_COMPONENT_SLOT);
        // The DataPool payload has the record tail's layout: hashes, full, then swa lane.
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
}

} // namespace radixshmem
