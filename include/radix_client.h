// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "component_types.h"
#include "health_check.h"
#include "tree_dump.h"
#include "types.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace radixshmem {

struct RemoteHit;

class LocalTreeConnector;
class RadixServer;
class KvEventRingReader;
class PeerRegistry;
class PeerIndexBackend;   // include/peer_index.h
class RhtBackend;         // include/rht_backend.h
struct PeerEntry;
struct RhtInsertEntry;
struct PeerFaultCounters;
struct ShardMapMsg;

class IRemoteOpClientTransport;
class PeerBreaker;

class RemotePeer {
public:
    RemotePeer(std::unique_ptr<IRemoteOpClientTransport> transport,
               std::string endpoint);

    ~RemotePeer();

    RemotePeer(RemotePeer&&) noexcept;
    RemotePeer& operator=(RemotePeer&&) noexcept;
    RemotePeer(const RemotePeer&) = delete;
    RemotePeer& operator=(const RemotePeer&) = delete;

    // pure slot alloc from the target's `component` pool; no hashes, no dedup
    AllocateReply allocate(int n, ComponentType component = ComponentType::FULL,
                           bool lease = false);

    AllocateComponentsReply allocate_components(const std::vector<ComponentCount>& components,
                                                bool lease = false);

    InsertResult insert(const uint64_t* hashes, int n, int start, int length,
                        const int32_t* slots, bool auto_recycle = true,
                        ComponentType component = ComponentType::FULL, uint64_t lease_id = 0);

    InsertPathResult insert_path(const uint64_t* hashes, int n, int start, int length,
                                 const int32_t* full_slots, const std::vector<ComponentRun>& runs,
                                 bool auto_recycle = true, uint64_t lease_id = 0);

    QueryReply query(const uint64_t* hashes, int n, const RemoteQuery& q);

    // Both return the target's comms status: OK on success, BAD_REQUEST/TIMEOUT/... on failure.
    RemoteStatus recycle(const int32_t* slots, int num_slots,
                         ComponentType component = ComponentType::FULL, uint64_t lease_id = 0);
    RemoteStatus renew(const uint64_t* lease_ids, int n, int* renewed = nullptr);
    RemoteStatus unlock(const uint64_t* hashes, int n, const PinRecord& pin);
    DedupReply dedup_prefix(const uint64_t* hashes, int n, const DedupRequest& req = {});

    const std::string& endpoint() const { return endpoint_; }

    // The peer rank this session talks to (set by peer_for; -1 when built directly).
    int  peer_rank() const { return peer_rank_; }
    void set_peer_rank(int r) { peer_rank_ = r; }
    void set_breaker(std::shared_ptr<PeerBreaker> breaker) { breaker_ = std::move(breaker); }

private:
    bool skipped();
    void observe(const char* op, RemoteStatus st, double secs);

    std::unique_ptr<IRemoteOpClientTransport> transport_;
    std::string endpoint_;
    int         peer_rank_    = -1;
    std::shared_ptr<PeerBreaker> breaker_;
};


// Client config resolving the local shm from /shm/<node_name> and cluster
// topology (peers/config) via etcd.
struct RadixClientConfig {
    std::string registry   = "etcd://127.0.0.1:2379";
    std::string cluster_id = "default";
    std::string node_name  = "";     // identity whose shm to attach (/shm/<node_name>)
    int         bootstrap_timeout_sec = 60;
    bool        rht_only   = false;  // build only RHT-plane QPs (eviction client)
    bool        no_local_tree = false;  // observer: no local server, rank -1, remote-only

    // Membership gate + settle window (mirror of the server-side gate).
    int         expected_min_nodes = 0;
    int         settle_ms          = 500;
    int         register_chunk_tokens = DEFAULT_REGISTER_CHUNK_TOKENS;  // informational; authoritative cs in /config
};

class RadixClient {
public:
    // Attach to an existing shm region by name. local_read_only=true attaches
    // the tree and nothing else: no etcd, RDMA or RHT plane even when the
    // region belongs to a cluster, so it is cheap to hold in every worker
    // process. Such a client reads only: query() is always local,
    // is_distributed() is false, and insert / allocate_slots / recycle_slots /
    // reset throw, since topology changes made without the RHT plane would
    // leave peers routing to nodes this process never unpublished.
    explicit RadixClient(const std::string& name, bool local_read_only = false,
                         bool writer_lock = true, const std::string& hugepage_path = "/dev/hugepages");

    // etcd-native form: discover shm via /shm/<node_name>, join cluster from etcd.
    explicit RadixClient(const RadixClientConfig& cfg);

    // Embedded form: piggy-back on a same-process RadixServer.
    explicit RadixClient(RadixServer& server);

    // Embedded eviction service: borrow an already-attached local tree instead
    // of re-attaching the shm. `borrowed` is owned by the caller (not freed here).
    // Builds the RHT plane only (rht_only implied). Distributed always.
    RadixClient(const RadixClientConfig& cfg, LocalTreeConnector* borrowed);

    ~RadixClient();

    RadixClient(const RadixClient&) = delete;
    RadixClient& operator=(const RadixClient&) = delete;

    // ==================== Datapath ====================

    // One call publishes one component; FULL is the positional prefix insert.
    // SWA/MAMBA use component-specific payload and pool contracts. With `generation`,
    // the tree refuses with RESET unless no reset() happened since it was read.
    InsertResult insert(const uint64_t* hashes, int n,
                        const int32_t* slots, int num_slots,
                        int start = 0, bool auto_recycle = true,
                        ComponentType component = ComponentType::FULL,
                        const uint64_t* generation = nullptr);

    // lock=true pins whole-node coverage, released only via the one-shot
    // result.finalize(); local_only=false adds at most one remote continuation.
    ComponentQueryResult query(const uint64_t* hashes, int n,
                               uint32_t component_mask = COMPONENT_MASK_FULL,
                               bool local_only  = false,
                               bool lock        = false,
                               bool update_meta = true);

    int allocate_slots(int num_slots, std::vector<int32_t>& out,
                       ComponentType component = ComponentType::FULL);
    void recycle_slots(const int32_t* slots, int num,
                       ComponentType component = ComponentType::FULL);

    // Clear cached data in place (node-local tree + owned RHT shards); per-node.
    // Invalidates every slot ID / query result obtained before the call.
    void reset();

    // Distributed-only helpers — no-op on single-node attach.
    void flush();

    // Node-wide counts of index-plane ops lost to unreachable peers; null
    // without a local tree.
    PeerFaultCounters* peer_faults() const;

    // ==================== KV-event ring ====================
    bool kvevent_enabled() const;
    struct KvEventRecord {
        uint32_t kind;                  // KvEventKind
        std::vector<uint64_t> hashes;   // empty for cleared
    };
    struct KvEventBatch {
        std::vector<KvEventRecord> records;
        bool overflow = false;          // records were lost
    };
    KvEventBatch kvevent_drain(size_t max_hashes = 65536);

    // Server-side eviction client: remove RHT entries for locally-evicted nodes
    // (only cells still matching this rank). Empty list ok; flushes at end.
    struct EvictedKey { uint64_t first_hash; uint32_t tree_node_id; };
    void remove_evicted_from_rht(const EvictedKey* entries, int count);
    // On rejoin, after stale routes have been removed and before serving remote operations.
    void publish_restored_routes();

    // recycle_slots while the tree's reset_generation() is still `generation`, checked under its lock.
    void recycle_slots_if(uint64_t generation, const int32_t* slots, int num, ComponentType component);
    // The instance id `rank` registered with; 0 while it is down or unknown.
    uint64_t peer_instance(int rank) const;
    // Server-side, on shutdown: removes the routes of every node of the local tree, so
    // peers stop picking this rank at once. Returns how many it removed.
    int drop_own_routes();

    // Remote ops are rank-first and stateless from the caller's view: the client
    // opens/reuses one cached session per rank internally. An illegal rank yields
    // BAD_TARGET / REMOTE_FAILED in the op result (never throws).

    // Phase 1: allocate `n` slots from the peer's `component` pool (no hashes, no dedup).
    // With `lease` the peer reserves them (reply lease_id) until an insert or recycle
    // naming the lease uses them, or the lease expires; remote_renew extends it.
    AllocateReply remote_allocate(int rank, int n,
                                  ComponentType component = ComponentType::FULL,
                                  bool lease = false);

    AllocateComponentsReply remote_allocate_components(
        int rank, const std::vector<ComponentCount>& components, bool lease = false);

    // Phase 2: publish `slots` on the peer; dedup + surplus recycle happen here.
    // FULL is the positional prefix insert; SWA / MAMBA follow the local insert's
    // component contract (start == 0, slots cover the tail / the END).
    // With `lease_id`, every slot must still be in that reservation, else LEASE_EXPIRED.
    InsertResult remote_insert(int rank, const uint64_t* hashes, int n,
                               int start, int length, const int32_t* slots,
                               bool auto_recycle = true,
                               ComponentType component = ComponentType::FULL,
                               uint64_t lease_id = 0);

    InsertPathResult remote_insert_path(int rank, const uint64_t* hashes, int n, int start,
                                        int length, const int32_t* full_slots,
                                        const std::vector<ComponentRun>& runs,
                                        bool auto_recycle = true, uint64_t lease_id = 0);

    // Recycle unpublished slots into the peer's `component` pool (abort / surplus); with
    // `lease_id` only those still in that reservation. Idempotent then.
    RemoteStatus remote_recycle(int rank, const int32_t* slots, int num_slots,
                                ComponentType component = ComponentType::FULL,
                                uint64_t lease_id = 0);
    // Extends the reservations still held; `renewed` (optional) gets how many were.
    RemoteStatus remote_renew(int rank, const uint64_t* lease_ids, int n, int* renewed = nullptr);

    QueryResult remote_query(int rank, const uint64_t* hashes, int n,
                             bool lock = false, bool update_meta = true);

    DedupReply remote_dedup_prefix(int rank, const uint64_t* hashes, int n,
                                   const DedupRequest& req = {});

    // After pulling [0, n) from `rank`: it drops its copy and writes what blocks the
    // drop into landing slots taken from our free ones, which we adopt. Returns the
    // blocks it freed.
    int dedup_move(int rank, const uint64_t* hashes, int n, int tail_cap, int branch_cap,
                   const int landing[NUM_COMPONENT_TYPES]);

    // ==================== Stats / accessors ====================

    bool is_distributed() const;
    int  rank() const;
    int  world_size() const;

    static std::vector<HashType> compute_hashes(const int64_t* token_ids,
                                                 int num_tokens,
                                                 int tokens_per_block);

    uint32_t total_radix_nodes() const;
    uint64_t total_blocks() const;
    // tokens per block, recovered from the region's ShmHeader.
    int      block_size() const;
    float    data_pool_utilization() const;
    uint32_t mempool_total() const;
    uint32_t mempool_free() const;
    uint32_t mempool_used() const;
    uint32_t swa_mempool_total() const;
    uint32_t mamba_mempool_total() const;
    ComponentConfig component_config() const;   // stamped at create time
    void     print_tree() const;
    const std::string& name() const;

    // Lock-free leak audit of the attached local tree: lock holders, mempool
    // vs tree slot accounting, pins, node accounting. Returns HealthFlag bits
    // (0 == healthy); HEALTH_NOT_ATTACHED for an observer. Never blocks.
    int check_health(HealthReport* report = nullptr) const;

    // Lock-free copy of the attached local tree for monitoring (see tree_dump.h);
    // throws for an observer. 0 = no limit.
    TreeDump dump_tree(uint32_t max_nodes = 0, uint64_t max_blocks = 0) const;

private:
    // `local_` attaches the node-local shm (null for an observer). The cluster
    // machinery below is built (bootstrap_cluster) only when distributed.
    // owns_local_ is false when a same-process RadixServer lends its connector
    // (embedded eviction service): the dtor releases without freeing it.
    std::unique_ptr<LocalTreeConnector> local_;
    bool owns_local_ = true;
    bool local_read_only_ = false;   // read-only attach, never joins the cluster
    std::mutex reset_mu_;
    void require_writable(const char* op) const;

    std::unique_ptr<KvEventRingReader> kvevent_reader_;
    KvEventRingReader* kvevent_reader();

    // Pin release, reachable only through a query(lock=true) finalize:
    // one PinRecord on the local tree / on peer pin.source_rank.
    void dec_ref(const uint64_t* hashes, int n, PinRecord pin);
    void dec_ref_remote(const uint64_t* hashes, int n, PinRecord pin);

    // ---- Cluster bring-up + teardown ----
    RadixClientConfig cfg_;            // set on the distributed ctors
    bool distributed_ = false;         // cluster machinery live

    // Run the etcd rendezvous + peer index / RHT bring-up. Throws on failure.
    void bootstrap_cluster();
    // Ordered teardown of the cluster planes (watcher → sessions → peer index → RHT).
    void teardown_cluster();
    bool wait_for_ready();
    ShardMapMsg read_topology();
    void admit_peer(const PeerEntry& e);
    void remove_peer(int rank);
    void update_rht(const uint64_t* hashes, int n, const InsertResult& r);
    // Distributed datapath (renamed to avoid colliding with the public facade).
    InsertResult dist_insert(const uint64_t* hashes, int n,
                             const int32_t* slots, int num_slots,
                             int start, bool auto_recycle, const uint64_t* generation);
    // Republish the root→leaf chain of [0, n) plus a split suffix off it (idempotent).
    void publish_chain(const uint64_t* hashes, int n, const InsertResult& r, int start);
    std::vector<RhtInsertEntry> local_routes() const;
    void         dist_flush();
    // Cached per-rank session; nullptr on illegal rank (self/oob/negative).
    std::shared_ptr<RemotePeer> peer_for(int rank);
    void drop_peer_session(int rank);
    RemoteStatus missing_peer_status(int rank) const;

    // Landing slots a timed-out move's source may still write; recycled after a delay.
    struct HeldLanding {
        std::chrono::steady_clock::time_point until;
        uint64_t generation = 0;   // pool generation when held
        std::vector<int32_t> slots[NUM_COMPONENT_TYPES];
    };
    std::mutex held_landing_mu_;
    std::deque<HeldLanding> held_landing_;
    void recycle_held_landing();

    // Step one, RHT probe from the deepest position not past the incumbent, with
    // the chunk-gap early-stop; returns best peer rank (-1 = none) plus its hints.
    int find_component_source(const uint64_t* hashes, int n, int incumbent,
                              std::vector<RemoteHit>& hits_out);
    // Authoritative local query/pin + RHT republish, then at most one remote
    // continuation folded as local prefix + remote suffix.
    ComponentQueryResult dist_query_components(const uint64_t* hashes, int n,
                                               uint32_t component_mask,
                                               bool lock, bool update_meta,
                                               std::vector<PinRecord>& pins);
    // Takes the local public result, returns it after at most one remote
    // continuation (step two, peer_index_), folded when it extends the hit.
    ComponentQueryResult query_components_remote_from(
        ComponentQueryResult result, const uint64_t* hashes, int n,
        uint32_t component_mask, bool lock, std::vector<PinRecord>& pins);

    struct Impl;                       // holds the RegistryClient (etcd topology)
    std::unique_ptr<Impl> etcd_;

    std::unique_ptr<PeerRegistry> peer_reg_;
    int      cluster_cs_ = 0;

    // Step two of a query; none on an rht_only client.
    std::unique_ptr<PeerIndexBackend> peer_index_;

    // Per-rank remote-op sessions, opened lazily by peer_for(), reused across
    // allocate→insert / query→unlock.
    std::unordered_map<int, std::shared_ptr<RemotePeer>> peer_cache_;
    std::mutex peer_cache_mu_;
    std::shared_ptr<PeerBreaker> rc_breaker_;
    bool debug_route_ = ::getenv("RADIXSHMEM_DEBUG_ROUTE") != nullptr;
    bool lazy_connect_ = ::getenv("RADIXSHMEM_LAZY_CONNECT") &&
                         ::getenv("RADIXSHMEM_LAZY_CONNECT")[0] == '1';
    void preconnect_peers();

    int64_t  peers_snapshot_rev_ = 0;

    std::unique_ptr<RhtBackend> rht_;
};

} // namespace radixshmem
