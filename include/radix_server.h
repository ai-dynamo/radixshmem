// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "health_check.h"
#include "dedup_writer.h"
#include "persist_config.hpp"
#include "types.h"
#include "writeback.h"

#include <cstdint>
#include <memory>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bilateral_transport.h"   // IRemoteOpServerTransport
#include "cluster_manifest.h"      // CLUSTER_TRANSPORT_*, CLUSTER_RHT_*, CLUSTER_PEER_INDEX_*

namespace radixshmem {

class RadixShmemTree;

class LocalTreeConnector;
class RadixClient;
class RdmaHost;    // src/indexer/transport/rdma/rdma_host.hpp
class RhtHolder;   // src/indexer/rht/rht_endpoint.h
class EtcdRegistry;
struct PeerEntry;
struct ShardMapMsg;
class RemoteOpService;
namespace persist {
class PersistWorker;
class LoadedCheckpoint;
struct RestoreReport;
}

struct RadixServerConfig {
    // POSIX shm name; identity-based, no rank suffix.
    std::string name = "/radixshmem";

    // Shm sizing / eviction policy.
    ShmConfig shm;

    bool  writeback_enabled = false;         // background eviction holds slots for write-back
    float writeback_max_held_ratio = 0.05f;  // it pauses at this in-flight share of a pool

    // rank: etcd-assigned dense rank, filled after bootstrap.
    int          rank        = 0;
    int          world_size  = 1;   // observed count(/peers) overrides at bootstrap
    int          bootstrap_timeout_sec = 60;
    // TTL of this node's etcd lease and of the shared cluster lease: how long a
    // killed node's keys, or a fully stopped cluster's /config, outlive it.
    int          lease_ttl_sec = 30;

    // Resolve the control IPv4 from explicit settings or the registry route into rpc_address.
    std::string  rpc_address;              // explicit IPv4, e.g. "192.168.1.11"
    std::string  rpc_interface;            // NIC name, e.g. "eth0"
    // gRPC endpoint peers reach: remote ops, peer queries, XRC setup; 0 = OS-assigned.
    uint16_t     rpc_port    = 0;
    int          register_chunk_tokens = DEFAULT_REGISTER_CHUNK_TOKENS;   // copied onto shm at bootstrap

    int          expected_min_nodes = 0;   // > 1 = distributed
    int          settle_ms          = 500;

    // Cluster bootstrap registry: "etcd://host:port" (etcd dynamic discovery).
    std::string       registry   = "etcd://127.0.0.1:2379";
    std::string       cluster_id = "default";   // etcd key namespace: radix/<cluster_id>/...
    std::string       node_name  = "";          // etcd identity; empty → auto "node<host-ip>"

    // Periodic checkpoints of the tree; off while persist.dir is empty. Standalone only for now.
    persist::WorkerConfig persist;
    double persist_fence_wait_s = 30;
};

// Reservation lease of remote allocations that ask for one, in ms: RADIXSHMEM_ALLOC_LEASE_MS
// (the macro, or the environment variable of that name); 0 = reservations off.
uint32_t alloc_lease_ms();

// Resolve cluster network settings in place and return a summary; throw on invalid or ambiguous choices.
std::string resolve_cluster_net(RadixServerConfig& cfg);

class RadixServer {
    friend class EtcdRegistry;
public:
    explicit RadixServer(const RadixServerConfig& cfg);

    // Convenience overload: constructs and immediately bootstraps (single-node).
    RadixServer(const std::string& name, const ShmConfig& cfg = ShmConfig{});

    ~RadixServer();

    RadixServer(const RadixServer&) = delete;
    RadixServer& operator=(const RadixServer&) = delete;

    // Bring the server up; world_size>1 does etcd+RDMA bootstrap (false on failure).
    bool bootstrap();
    // From another thread: bootstrap() throws std::runtime_error if it sees this at its start or
    // before it holds the writer fence; once past that point it completes.
    void cancel_bootstrap() { bootstrap_cancelled_.store(true, std::memory_order_relaxed); }

    // Before bootstrap(), which then restores the tree from `ck` (design 6.4 steps 4-8) instead
    // of starting empty. `ck` passed check_structure with this config's pool sizes; storage_id
    // and slot_meta_path (absolute) are this run's. Standalone only. Throws std::logic_error after
    // bootstrap().
    void set_restore(std::shared_ptr<const persist::LoadedCheckpoint> ck, std::string storage_id,
                     std::string slot_meta_path);
    // After bootstrap(): what the restore did; nullptr when set_restore() was not called.
    const persist::RestoreReport* restore_report() const { return restore_report_.get(); }

    // The Python server can close while a caller still holds its index. Stop writing
    // before releasing the checkpoint lock even if the destructor runs later.
    void finish_persistence();

    bool is_distributed() const { return cfg_.world_size > 1; }
    int  rank()       const { return cfg_.rank; }
    int  world_size() const { return cfg_.world_size; }
    const std::string& shm_name() const;
    const std::string& hugepage_path() const { return cfg_.shm.hugepage_path; }
    // etcd identity, resolved by bootstrap (auto "node<ip>" when unset).
    const std::string& node_name() const { return cfg_.node_name; }
    // etcd lease every key of this node hangs on; 0 when standalone.
    int64_t lease_id() const;

    // Attach a LocalTreeConnector on shm_name() to read or write the tree.
    RadixShmemTree& tree();
    const RadixShmemTree& tree() const;

    // Stats (forwarded to the tree).
    uint32_t total_radix_nodes() const;
    uint64_t total_blocks() const;
    float    data_pool_utilization() const;
    uint32_t mempool_total() const;
    uint32_t mempool_free() const;
    uint32_t mempool_used() const;
    uint32_t swa_mempool_total() const;
    uint32_t swa_mempool_free() const;
    uint32_t mamba_mempool_total() const;
    uint32_t mamba_mempool_free() const;
    ComponentConfig component_config() const;

    uint64_t insert_success_count() const;
    PeerFaultCounters* peer_faults() const;
    uint64_t insert_error_node_pool_count() const;
    uint64_t insert_error_data_pool_count() const;
    uint64_t insert_error_ht_pool_count() const;
    uint64_t insert_error_mempool_count() const;

    // Lock-free leak audit of the owned tree (see RadixClient::check_health).
    int check_health(HealthReport* report = nullptr) const;

    // Zero until the remote-op service runs (distributed only).
    LeaseStats lease_stats() const;

    WritebackQueue* writeback() { return writeback_.get(); }
    DedupWriteQueue* dedup_writes() { return dedup_writes_.get(); }

private:
    RadixServerConfig cfg_;

    // ---- shm region + background evictor ----
    std::unique_ptr<RadixShmemTree> tree_;
    std::string shm_name_;
    std::thread evictor_thread_;
    std::atomic<bool> evictor_running_{false};
    std::atomic<bool> bootstrap_cancelled_{false};
    std::unique_ptr<WritebackQueue> writeback_;   // refers to *tree_: reset before it
    std::unique_ptr<DedupWriteQueue> dedup_writes_ = std::make_unique<DedupWriteQueue>();
    std::unique_ptr<persist::PersistWorker> persist_;   // started last in bootstrap()
    struct RestoreSource {
        std::shared_ptr<const persist::LoadedCheckpoint> ck;
        std::string storage_id, slot_meta_path;
    };
    std::unique_ptr<RestoreSource> restore_src_;           // released after restore
    std::unique_ptr<persist::RestoreReport> restore_report_;

    void start_evictor();
    void stop_evictor();
    void evictor_loop();

    // ---- embedded eviction / remote-op service client ----
    std::unique_ptr<LocalTreeConnector>    svc_tree_;
    std::unique_ptr<RadixClient>   svc_client_;
    std::mutex                     svc_client_mu_;

    // ---- cluster bring-up ----
    std::string publish_ip_;   // PeerEntry.host; listeners bind the wildcard address
    std::unique_ptr<EtcdRegistry> registry_;   // holds the lease for the server's lifetime

    // The RDMA side peers' one-sided QPs reach; only when a plane runs on RDMA.
    std::unique_ptr<RdmaHost>          rdma_;

    // RHT shard (holders only): owns the shard shm + its MR (READ|WRITE) on rdma_.
    std::unique_ptr<RhtHolder>         rht_holder_;

    uint32_t                           rht_transport_ = CLUSTER_TRANSPORT_XRC;
    uint32_t                           peer_index_backend_ = CLUSTER_PEER_INDEX_GRPC;
    uint32_t                           peer_index_transport_ = CLUSTER_TRANSPORT_XRC;
    uint64_t                           dc_access_key_ = 0;

    // RADIXSHMEM_RHT_* and RADIXSHMEM_REDIS_* of this node.
    struct RhtEnv {
        uint32_t    backend = CLUSTER_RHT_REDIS;
        std::string redis;                      // "host:port,..."
        int         redis_timeout_ms = 50;
        struct {                                // backend rdma only
            int              shards = 0;        // M, 0 = one per node
            std::vector<int> holders;           // candidate holder ranks
            int              slots = 4;         // W
            uint32_t         transport = CLUSTER_TRANSPORT_XRC;
        } rdma;
    };
    RhtEnv rht_env_;
    // RADIXSHMEM_PEER_INDEX_* of this node.
    struct PeerIndexEnv {
        uint32_t backend = CLUSTER_PEER_INDEX_GRPC;
        uint32_t rdma_transport = CLUSTER_TRANSPORT_XRC;   // backend rdma only
    };
    PeerIndexEnv peer_index_env_;
    int rht_min_nodes() const {
        return rht_env_.backend == CLUSTER_RHT_RDMA ? rht_env_.rdma.shards : 0;
    }

    // Authoritative RHT (resolved on rank 0, broadcast to all).
    uint32_t             rht_backend_ = CLUSTER_RHT_REDIS;
    std::string          rht_redis_;
    uint32_t             rht_redis_timeout_ms_ = 50;
    int                  num_shards_ = 0;       // M
    uint32_t             rht_capacity_ = 0;     // requested per-shard buckets (RHT normalizes)
    uint32_t             rht_slots_ = 4;        // W: slots per bucket
    std::vector<int>     holder_of_shard_;      // size M: shard s → holder rank
    int                  my_local_shard_ = -1;  // shard this rank holds, or -1
    int                  rdma_sl_ = 5;          // authoritative QoS (rank 0)
    int                  rdma_tc_ = 160;

    // etcd rendezvous, install manifest, bring up the planes; true when all peers ready.
    bool cluster_bootstrap();

    void fill_local_entry(PeerEntry& e) const;
    int  register_chunk_size() const;
    void read_rht_env();
    void read_peer_index_env();
    void resolve_shard_map(int ranks);
    void adopt_shard_map(const ShardMapMsg& sm);
    // First field where `sm` disagrees with this node's own settings, "" if none.
    std::string shard_map_mismatch(const ShardMapMsg& sm) const;
    void stamp_shm_ready(int assigned_rank, int n_obs);
    // The tree is new, so routes published before this start are stale: the
    // leader of a new cluster deletes all of them, a node rejoining a formed
    // cluster those of its rank. Redis only.
    void drop_stale_routes(bool whole_cluster);
    // Removes this rank's routes, listed from the local tree (shutdown).
    void drop_own_routes(bool log = true);
    // Round 2 of the rendezvous, once the shard map is known: the RDMA side if a
    // plane needs it, the RHT shard (holders), the RPC endpoint.
    void setup_planes(PeerEntry& e);
    void setup_rdma(PeerEntry& e);
    void setup_local_rht_shard(PeerEntry& e);
    void setup_remote_op(PeerEntry& e);

    // ---- remote-op control plane (remote_op_service.cpp) ----
    std::unique_ptr<IRemoteOpServerTransport> rc_server_;
    uint64_t instance_id_ = 0;
    std::unique_ptr<RemoteOpService> rc_service_;   // built by rc_spawn on svc_*

    // Start serving once svc_* exist; rc_stop stops serving, then drops the service.
    void     rc_spawn();
    void     rc_stop();
};

} // namespace radixshmem
