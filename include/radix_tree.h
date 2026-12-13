// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "data_pool.hpp"
#include "child_table.hpp"
#include "component_types.h"
#include "kvevent.h"
#include "fence.hpp"
#include "mempool.hpp"
#include "slot_lru.hpp"
#include "node_pool.hpp"
#include "types.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace radixshmem {

struct MatchedNodeSpanView;
class HealthAuditor;   // src/indexer/health_check.cpp (read-only audit)
namespace persist { class CheckpointImage; }

// A node by its RHT key (block-0 hash), its id and its length.
struct NodeHead {
    uint64_t first_hash;
    uint32_t tree_node_id;
    uint32_t num_blocks;
};

// A background-evicted leaf with its root path [0, end): [evicted_from, end)
// left the tree with its slots held, [0, evicted_from) stays pinned.
struct HeldEviction {
    std::vector<uint64_t> hashes;       // [0, end)
    std::vector<int32_t>  full_slots;   // [0, end)
    std::vector<int32_t>  swa_slots;    // [0, end), INVALID_COMPONENT_SLOT where none; empty without SWA
    std::vector<uint32_t> mamba_ends;   // END positions of the path's checkpoints, ascending
    std::vector<int32_t>  mamba_slots;  // parallel to mamba_ends
    uint32_t evicted_from = 0;
    uint64_t generation = 0;            // ShmHeader::reset_generation at eviction

    uint32_t end() const { return (uint32_t)hashes.size(); }
    void covered(uint64_t out[NUM_COMPONENT_TYPES]) const;
};

// What plan_dedup() moves, pinned until finish_dedup(); `moved` holds the source's slots.
struct DedupPlan {
    std::vector<MovedPath> moved;
    uint64_t top_hash = 0;                  // first block of the topmost dropped node
    uint64_t generation = 0;
    std::unordered_set<uint64_t> blocks;    // every block below and in that node
    std::unordered_set<uint64_t> swa;       // blocks whose SWA cell moves
    std::unordered_set<int32_t> mamba;      // checkpoints that move
};

// Result of one merge_leaf_into_parent() call.
struct MergeOutcome {
    bool     merged        = false;
    bool     full          = false;             // true: leaf absorbed & freed
    uint32_t parent_id     = INVALID_NODE_ID;
    uint64_t old_leaf_hash = 0;
    uint64_t new_leaf_hash = 0;                 // partial only: leaf's new first_hash
};

// What export_checkpoint() returns. On failure the image holds part of the tree; discard it.
struct CheckpointExport {
    // GAVE_UP: the give_up callback returned true before the read lock was taken.
    enum class Status : uint8_t { OK, NO_MEMORY, BAD_TREE, GAVE_UP };
    Status      status = Status::OK;
    uint64_t    mod_count = 0;   // read under the same read lock as the records
    uint64_t    reset_generation = 0;   // part of index_id, captured with the records
    uint64_t    locked_ns = 0;   // how long the read lock was held
    std::string reason;          // why it failed
};

struct ShmLayoutInfo {
    uint64_t total_size;
    uint64_t header_size;
    uint64_t node_pool_size;
    uint64_t component_state_size;   // NodeComponentState[max_nodes]
    uint64_t data_pool_size;
    uint64_t ht_size;
    uint64_t mempool_size;
    uint64_t swa_mempool_size;
    uint64_t mamba_mempool_size;
    uint64_t swa_lru_size;           // SlotLruEntry[swa_max_blocks]
    uint64_t mamba_lru_size;         // SlotLruEntry[mamba_max_slots]
    uint64_t kvevent_ring_size;      // KV-event ring; 0 = disabled
    uint32_t ht_bucket_count;
    uint32_t ht_entry_capacity;
    uint32_t kvevent_ring_capacity;  // entries; 0 = disabled
};

class RadixShmemTree {
public:
    ~RadixShmemTree();

    RadixShmemTree(RadixShmemTree&& other) noexcept;
    RadixShmemTree& operator=(RadixShmemTree&& other) noexcept;
    RadixShmemTree(const RadixShmemTree&) = delete;
    RadixShmemTree& operator=(const RadixShmemTree&) = delete;

    static ShmLayoutInfo compute_layout(const ShmConfig& config);
    // Without `attachable` the magic is not written: attach() fails until make_attachable().
    static RadixShmemTree create(const std::string& name, const ShmConfig& config,
                                 bool attachable = true);
    // Publishes the completed region. Only the owner may call this, including repeated calls.
    void make_attachable();
    // Restore (design 6.4 step 6), on an owner's tree before make_attachable() and before the
    // first insert: the component's pool gets `ids` used and every other slot free. Throws
    // std::logic_error otherwise, and std::invalid_argument as Mempool::rebuild_with_used.
    void rebuild_pool(ComponentType component, const int32_t* ids, size_t num);
    static RadixShmemTree attach(const std::string& name,
                               const std::string& hugepage_path = "/dev/hugepages",
                               bool writer_lock = true);

    // Release every live PinRecord before detach(), destroy(), or reset().
    void detach();
    void destroy();

    // With `generation`, refuses with RESET (nothing inserted) unless reset_generation() is still it.
    InsertResult insert(const uint64_t* hashes, int n,
                        const int32_t* slots, int num_slots,
                        int start = 0, bool auto_recycle = true,
                        ComponentType component = ComponentType::FULL,
                        const uint64_t* generation = nullptr);
    void flush_lru(const uint32_t* node_ids, int count);

    // Clear all tree data in place under the write lock (empty tree, single root,
    // slots free); layout/magic/locks untouched. Invalidates prior slot/node IDs.
    // With `left`, lists there the nodes it drops if a route was published since
    // route_publishes() returned `since`.
    void reset(std::vector<NodeHead>* left = nullptr, uint64_t since = 0);
    // One reset at a time across processes (flock on the shm file).
    void lock_reset();
    void unlock_reset();
    void note_route_publish();
    uint64_t route_publishes() const;

    // Background eviction: non-blocking write_lock, evict up to target_blocks.
    // Returns blocks freed (0 if lock was busy). With `held`, each task is a chain:
    // the leaf and every ancestor it leaves childless and unpinned.
    // budget: per pool, nullptr = none; a batch stops at the task that uses one up.
    int try_evict_batch(int target_blocks, std::vector<HeldEviction>* held = nullptr,
                        const uint64_t* budget = nullptr);
    void release_held(const std::vector<HeldEviction>& hs);
    uint32_t held_slots(ComponentType component) const;
    uint64_t reset_generation() const;

    int try_evict_component_batch(ComponentType component, int target_slots);

    int dedup_prefix(const uint64_t* hashes, int n);

    // Dedup that moves what would block it: the subtree below the match (<= tail_cap
    // blocks), each fork's side subtrees (<= branch_cap blocks) and the cells of the
    // dropped path, within budget[component] slots. False when nothing can be dropped.
    bool plan_dedup(const uint64_t* hashes, int n, int tail_cap, int branch_cap,
                    const uint32_t budget[NUM_COMPONENT_TYPES], DedupPlan& plan);
    // Unpins the plan; with `commit`, drops its subtree unless it changed. Returns blocks
    // freed, or -1 after a reset(): the plan's slots may hold other data by now.
    int finish_dedup(DedupPlan& plan, bool commit);
    // Publishes a moved path [0, n) and leaves what is already there untouched; new
    // entries take now - age as their access time. Slots not taken go to `unused`.
    InsertResult adopt(const uint64_t* hashes, int n, const MovedPath& p,
                       std::vector<int32_t> unused[NUM_COMPONENT_TYPES], uint64_t generation);

    std::vector<NodeBoundary> get_node_boundaries(const uint64_t* hashes, int n);

    // Component-aware peer of query(): mask selects enabled components, lock
    // pins whole-node ranges, and update_meta controls Full LRU metadata.
    // A `window` limits the pin to the part another rank folds in.
    [[nodiscard]] TreeComponentQueryResult query_components(
        const uint64_t* hashes, int n, uint32_t mask, bool lock = false,
        bool update_meta = true, const PinWindow* window = nullptr);

    // Positional SWA publish: the slots cover the trailing positions
    // [n - num_slots, n), 1 <= num_slots <= n. The window W only gates queries.
    InsertResult insert_swa(const uint64_t* hashes, int n,
                            const int32_t* slots, int num_slots,
                            bool auto_recycle = true, const uint64_t* generation = nullptr);
    InsertResult insert_mamba(const uint64_t* hashes, int n,
                              const int32_t* slots, int num_slots,
                              bool auto_recycle = true, const uint64_t* generation = nullptr);

    // Component ABI stamped at create time (from ShmConfig).
    ComponentConfig component_config() const;

    static uint64_t now_ts();

    void read_lock();
    void read_unlock();

    // ---- Component ref pair: keys in, release data out; caller-balanced.
    // Match-and-pin the CURRENT tree; fused callers use query_components(lock=true).
    [[nodiscard]] PinRecord inc_ref(const uint64_t* hashes, int n,
                                    uint32_t mask);
    // Legacy-trust release: re-walks the caller's hashes,
    // decrements unconditionally inside the ranges (clamped at zero).
    [[nodiscard]] bool dec_ref(const uint64_t* hashes, int n,
                               PinRecord&& pin);

    // Allocate slot IDs from the component's pool (FULL auto-evicts LRU and may
    // return fewer; SWA/Mamba are all-or-none — insufficient capacity returns 0).
    // Without `may_evict`, takes up to num_slots of the free ones.
    // `generation` gets reset_generation() as of the allocation.
    int allocate_slots(int num_slots, std::vector<int32_t>& out,
                       ComponentType component = ComponentType::FULL, bool may_evict = true,
                       uint64_t* generation = nullptr);

    // Return allocated slot IDs to the component's pool; safe on never-inserted slots.
    void recycle_slots(const int32_t* slots, int num,
                       ComponentType component = ComponentType::FULL);
    // Same, but only while reset_generation() is still `generation`; `held` uncounts them from held_slots.
    void recycle_slots_if(uint64_t generation, const int32_t* slots, int num,
                          ComponentType component, bool held);
    // Count `num` slots in held_slots while reset_generation() is still `generation`.
    bool hold_slots_if(uint64_t generation, uint32_t num, ComponentType component);

    void set_background_evict_ratio(float ratio) { background_evict_ratio_ = ratio; }
    float background_evict_ratio() const { return background_evict_ratio_; }

    void set_evict_policy(EvictPolicy p) { evict_policy_ = p; }
    EvictPolicy evict_policy() const { return evict_policy_; }

    // Optional eviction callback (RHT cleanup), fired AFTER the write lock drops.
    using EvictCallback = std::function<void(const std::vector<NodeHead>&)>;
    void set_evict_callback(EvictCallback cb) { evict_cb_ = std::move(cb); }

    KvEventRingWriter& kvevent_writer() { return kvevent_writer_; }
    uint64_t kvevent_ring_offset() const;   // 0 without a ring
    // True iff node_id is live again with this first hash: the evicted id was
    // recycled (LIFO pool) for the same prefix before its RHT removal ran.
    bool node_head_matches(uint32_t node_id, uint64_t first_hash);
    // Every node holding blocks, i.e. what this tree has routes for in the RHT.
    std::vector<NodeHead> node_heads();

    // Copies every node into `img`, which must be new (no records, not finished), as one
    // record each in DFS preorder; ages are taken against one now_ts(). The caller fills the
    // header with img.finish() after this returns, without the lock. While the read lock is not
    // available, `give_up` is called every 100 ms; without one it waits indefinitely. Throws
    // std::system_error when taking the lock fails other than by timing out.
    CheckpointExport export_checkpoint(persist::CheckpointImage& img,
                                       const std::function<bool()>& give_up = {});

    // Stats
    uint32_t total_radix_nodes() const;
    uint64_t total_blocks() const;
    float data_pool_utilization() const;
    uint32_t node_pool_capacity() const;
    uint32_t node_pool_free() const;
    uint32_t mempool_total() const;
    uint32_t mempool_free() const;
    uint32_t mempool_used() const;
    uint32_t swa_mempool_total() const;
    uint32_t swa_mempool_free() const;
    uint32_t mamba_mempool_total() const;
    uint32_t mamba_mempool_free() const;

    uint64_t insert_success_count() const;
    PeerFaultCounters* peer_faults() const;
    uint64_t insert_error_node_pool_count() const;
    uint64_t insert_error_data_pool_count() const;
    uint64_t insert_error_ht_pool_count() const;
    uint64_t insert_error_mempool_count() const;

    void print_tree() const;

    // RDMA support: expose shared memory region
    void* shm_base() const { return base_; }
    size_t shm_size() const { return size_; }

    // New-node alignment stride == cluster RHT probe granularity (from ShmHeader).
    int register_chunk_size() const { return cs_; }

    static void set_write_op(const char* op);
    // Write locking (public for ClusterNode distributed locking)
    bool try_write_lock();
    void rdma_writer_enter(bool trace);
    void write_lock();
    void write_unlock();

private:
    friend class RadixServer;
    void unlink_name();   // retire this instance's name without unmapping outstanding references

    friend class HealthAuditor;
    friend class TreeDumper;

    RadixShmemTree() = default;
    std::vector<NodeHead> collect_heads();

    void init_pools();

    // Allocate the empty root and publish it into the header (create/reset).
    void alloc_root();

    // Core insert; ext_slots positionally bound from `start`, new nodes align to cs_.
    // With `ts` (parallel to ext_slots) nothing on the path is touched and new nodes
    // take those access times.
    InsertResult insert_impl(const uint64_t* hashes, int n,
                             const int32_t* ext_slots, int ext_num_slots,
                             int start, bool auto_recycle,
                             const uint64_t* ts = nullptr,
                             const uint64_t* generation = nullptr);

    void* base_ = nullptr;
    size_t size_ = 0;
    std::string name_;
    bool is_owner_ = false;
    bool is_hugepage_ = false;
    int fd_ = -1;
    std::unique_ptr<persist::WriterLock> writer_lock_;

    NodePool nodes_;
    DataPool data_;
    ChildTable child_table_;
    Mempool mempool_;
    Mempool swa_mempool_;    // SWA slot-id space (absent unless configured)
    Mempool mamba_mempool_;  // Mamba checkpoint slot-id space
    SlotLru swa_lru_;        // per-slot LRU over the SWA pool
    SlotLru mamba_lru_;
    Mempool* try_component_pool(ComponentType component) noexcept;
    float background_evict_ratio_ = 0.05f;
    EvictPolicy evict_policy_ = EvictPolicy::LRU;
    int cs_ = 0;  // register_chunk_size, read from ShmHeader on create/attach
    // Mask-derived layout (ShmHeader::component_config): the SWA lane exists
    // only with SWA, the NodeComponentState table only with SWA or Mamba.
    bool has_swa_ = false;
    bool has_mamba_ = false;
    bool has_aux_ = false;

    // Eviction-cleanup plumbing (RHT); pending buffer is thread_local.
    EvictCallback evict_cb_;
    static std::vector<NodeHead>& evicted_pending();
    KvEventRingWriter kvevent_writer_;
    // Runs the RHT cleanup for the nodes detached under the lock.
    void flush_evicted();

    // ---- Shared memory accessors ----
    ShmHeader* header() const;

    // ---- Child management ----
    bool add_child(uint32_t parent_id, uint64_t token_hash, uint32_t child_id);
    void remove_child(uint32_t parent_id, uint64_t token_hash, uint32_t child_id);

    // ---- Structural operations ----
    uint32_t split_node(uint32_t node_id, int prefix_length);

    // Auto-merge only-child leaf into parent (inverse of split_node); caller holds
    // write_lock. abs_leaf_start = leaf's block offset from root (cs_ alignment).
    MergeOutcome merge_leaf_into_parent(uint32_t leaf_id, int abs_leaf_start);

    // ---- Leaf list (LRU ordered: head=LRU, tail=MRU) ----
    void leaf_list_add(uint32_t node_id);
    void leaf_list_remove(uint32_t node_id);
    void leaf_list_move_to_tail(uint32_t node_id);
    void leaf_list_insert_by_access_time(uint32_t node_id);
    bool is_in_leaf_list(uint32_t node_id) const;

    // ---- Component slot LRUs (SWA per block, Mamba per checkpoint) ----
    void retire_swa(uint32_t id, std::vector<int32_t>& out);
    void retire_mamba(uint32_t id, std::vector<int32_t>& out);
    void relink_swa(uint32_t id);   // entries := this node's lane; recount
    void aux_on_merge(uint32_t parent_id, uint32_t leaf_id);
    // Query-touch: the hit window's SWA blocks / the Mamba END checkpoint move
    // to the tail of their list.
    void aux_touch(const std::vector<MatchedNodeSpanView>& spans, uint32_t mask,
                   uint32_t common_hit, uint32_t swa_start, uint64_t ts);
    // Pop from the list head, skipping slots on pinned nodes, until need is met.
    int evict_swa_walk(int need_slots);
    int evict_mamba_walk(int need_slots);

    // ---- Eviction internals ----
    // Pin-eligibility: full/swa/mamba ref classes on the node are all zero.
    bool component_refs_zero(uint32_t node_id) const;
    int  evict_node(uint32_t node_id, std::vector<int32_t>& out, bool hold = false);
    int  detach_node(uint32_t node_id, std::vector<int32_t>& out, bool hold = false);
    std::vector<uint32_t> dedup_chain(const uint64_t* hashes, int n);
    struct MoveCost;
    // Paths of the subtree from block `skip` of `top` down, hanging at request position
    // `base`; stops once cost.blocks passes `cap`.
    void scan_moved(uint32_t top, int skip, int base, int cap, uint64_t now,
                    MoveCost& cost, std::vector<MovedPath>& out);
    int  evict_held_chain(uint32_t leaf, std::vector<int32_t>& out, HeldEviction& h);
    // Path [0, end of leaf) into h; the ancestors above `top` are pinned.
    void hold_path(uint32_t leaf, uint32_t top, HeldEviction& h);
    // protect: node to pin for the walk (INVALID_NODE_ID = none).
    int  evict(int need, uint32_t protect = INVALID_NODE_ID);
    int  evict_walk(int need, std::vector<HeldEviction>* held = nullptr,
                    const uint64_t* budget = nullptr);
    void post_evict_fixup(uint32_t parent_id);
    void touch_node(uint32_t node_id);

    void print_node(uint32_t node_id, int indent) const;

    // ---- Concurrency helpers ----
    pthread_rwlock_t* rwlock() const;
    void lru_lock();
    void lru_unlock();

    // DFS stack entry of export_checkpoint(): a node, its parent's record index and node id.
    struct ExportFrame {
        uint32_t id, parent_record, parent_node;
    };
    // The part of export_checkpoint() that holds the read lock.
    CheckpointExport export_locked(persist::CheckpointImage& img, std::vector<ExportFrame>& stack,
                                   std::vector<uint64_t>& visited,
                                   const std::function<bool()>& give_up);

    QueryInternalDetail query_internal(const uint64_t* hashes, int n, uint64_t ts,
                                       bool touch = true);
    void touch_node_atomic(uint32_t node_id, uint64_t ts);

    // Node-ID primitives — INTERNAL ONLY (not split-invariant); use hash-path forms externally.
    void inc_ref(uint32_t node_id);
    void dec_ref(uint32_t node_id);
    // Counter primitive: bounded decrement (floors at 0); true if decremented.
    static bool dec_ref(std::atomic<int64_t>& ref) noexcept;

    // Caller holds the read lock. Whole-node coverage: Full over [full_lo, full_hi),
    // SWA/Mamba at common_hit; `pin` is filled before the first increment.
    void inc_ref(const std::vector<MatchedNodeSpanView>& spans,
                 uint32_t mask, uint32_t common_hit, uint32_t swa_start,
                 uint32_t full_lo, uint32_t full_hi, PinRecord& pin);

    // Leaf-list move for a Full hit (node timestamps come from query_internal).
    void touch_full(const std::vector<MatchedNodeSpanView>& spans, uint32_t mask,
                   uint32_t full_hit, uint32_t last_node_id);

    // Matched path root->terminal, rebuilt from the terminal via parent_id;
    // only nodes with matched_blocks >= 1. Borrowed views, read lock held.
    std::vector<MatchedNodeSpanView> path_spans(const QueryInternalDetail& m);

    static uint32_t next_power_of_2(uint32_t v);
};

} // namespace radixshmem
