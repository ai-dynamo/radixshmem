// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "radix_client.h"       // RadixClient / RadixClientConfig / RemotePeer
#include "radix_server.h"       // RadixClient(RadixServer&) ctor

#include "local.h"
#include "kvevent.h"
#include "cluster_protocol.h"
#include "cluster_manifest.h"
#include "bilateral_transport.h"
#include "peer_index.h"
#include "rht_endpoint.h"        // RdmaRht (+ rht_backend.h)
#include "rht_redis.h"
#include "rht_chain.h"
#include "peer_breaker.hpp"
#include "peer_registry.hpp"
#include "remote_op_factory.hpp"
#include "etcd_client.hpp"
#include "registry_client.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace radixshmem {

struct RadixClient::Impl {
    std::unique_ptr<RegistryClient> reg;
};

// ==================== Cluster plane ====================

void RadixClient::teardown_cluster() {
    // Stop the /peers watcher first: its callback admits into the registry and
    // reaches the peer index and the RHT, so it must be joined before they go.
    if (etcd_ && etcd_->reg) etcd_->reg->stop_watch();
    { std::lock_guard<std::mutex> g(peer_cache_mu_); peer_cache_.clear(); }
    peer_index_.reset();
    rht_.reset();
}

bool RadixClient::wait_for_ready() {
    // Same-host fast path: spin the local ready flag briefly, then defer to etcd.
    // Observers have no local shm, so they go straight to etcd.
    if (local_) {
        auto* hdr = static_cast<ShmHeader*>(local_->tree().shm_base());
        for (int i = 0; i < 50; i++) {
            if (hdr->cluster_ready_magic.load(std::memory_order_acquire)
                    == CLUSTER_MANIFEST_MAGIC)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    return etcd_->reg->wait_for_ready();
}

void RadixClient::admit_peer(const PeerEntry& e) {
    if (!peer_reg_->admit(e) || e.rank == peer_reg_->my_rank()) return;
    drop_peer_session(e.rank);
    rc_breaker_->retry_now(e.rank);
    if (rht_) rht_->peer_changed(e);
    if (!peer_index_) return;
    peer_index_->peer_changed(e);
    if (!lazy_connect_ && !peer_index_->preconnect(e.rank))
        fprintf(stderr, "[RadixClient rank %d] preconnect to peer rank %d failed\n",
                peer_reg_->my_rank(), e.rank);
}

void RadixClient::remove_peer(int rank) {
    if (rank == peer_reg_->my_rank()) return;
    peer_reg_->remove(rank);
    drop_peer_session(rank);
    rc_breaker_->left(rank, "left the cluster (etcd entry removed)");
    if (rht_) rht_->peer_left(rank);
    if (peer_index_) peer_index_->peer_left(rank);
}

void RadixClient::preconnect_peers() {
    if (lazy_connect_ || !peer_index_) return;
    int me = peer_reg_->my_rank(), ws = peer_reg_->world_size();
    for (int r = 0; r < ws; r++) {
        if (r == me) continue;
        {
            std::shared_lock<std::shared_mutex> lk(peer_reg_->mutex());
            if (peer_reg_->peers_locked()[r].rank != r) continue;   // node down
        }
        if (!peer_index_->preconnect(r))
            fprintf(stderr, "[RadixClient rank %d] preconnect to peer rank %d failed\n",
                    me, r);
    }
}

ShardMapMsg RadixClient::read_topology() {
    ClusterTopology t = etcd_->reg->read_topology();

    cluster_cs_ = (int)t.sm.register_chunk_size;

    if (t.my_rank < 0 && !cfg_.no_local_tree)
        throw std::runtime_error("RadixClient: own node '" + cfg_.node_name +
                                 "' not found in /peers");
    peer_reg_->seed(std::move(t.peers), t.world_size, t.my_rank);
    peers_snapshot_rev_  = t.peers_rev;
    return t.sm;
}

// Build the etcd rendezvous + peer index / RHT planes. Constructs peer_reg_/etcd_
// then runs the topology read + plane bring-up. Sets distributed_ on success;
// leaves it false (single-node local shm) or throws on failure.
void RadixClient::bootstrap_cluster() {
    peer_reg_ = std::make_unique<PeerRegistry>();
    etcd_     = std::make_unique<Impl>();

    // A local server may declare itself single-node; observers are always
    // distributed (they exist only to reach remote peers).
    if (local_) {
        auto* hdr = static_cast<ShmHeader*>(local_->tree().shm_base());
        if (hdr->is_distributed == 0) {
            peer_reg_->set_my_rank(0);
            return;   // single-node: distributed_ stays false
        }
    }
    RegistryClientConfig rc;
    rc.registry             = cfg_.registry;
    rc.cluster_id           = cfg_.cluster_id;
    rc.node_name            = cfg_.node_name;
    rc.expected_min_nodes   = cfg_.expected_min_nodes;
    rc.bootstrap_timeout_sec = cfg_.bootstrap_timeout_sec;
    etcd_->reg = std::make_unique<RegistryClient>(rc);
    etcd_->reg->connect();
    if (!wait_for_ready())
        throw std::runtime_error("RadixClient: cluster not ready (etcd timeout)");
    const ShardMapMsg sm = read_topology();

    int my_rank = peer_reg_->my_rank();
    rc_breaker_ = std::make_shared<PeerBreaker>(
        "[RadixClient rank " + std::to_string(my_rank) + "] remote ops", peer_faults());

    if (cfg_.rht_only) {
        fprintf(stderr, "[RadixClient rank %d] RHT-only mode (no peer index)\n", my_rank);
    } else {
        PeerIndexConfig pc;
        pc.registry = cfg_.registry;
        pc.bootstrap_timeout_sec = cfg_.bootstrap_timeout_sec;
        pc.faults                = peer_faults();
        if (local_) {
            pc.has_expected = true;
            pc.expected     = local_->tree().component_config();
        } else {
            // Observer: adopt the config only if every peer publishes the same
            // self-valid tuple; otherwise component queries stay fail-closed.
            std::shared_lock<std::shared_mutex> lk(peer_reg_->mutex());
            const auto& ps = peer_reg_->peers_locked();
            const PeerEntry* ref = nullptr;
            bool consensus = true;
            for (size_t i = 0; consensus && i < ps.size(); i++) {
                if (ps[i].rank < 0) continue;   // node down
                if (!ref) ref = &ps[i];
                consensus = peer_component_abi_valid(ps[i], ref->component_config);
            }
            pc.has_expected = consensus && ref;
            if (pc.has_expected)
                pc.expected = ref->component_config;
            else
                fprintf(stderr,
                        "[RadixClient observer] no component-config consensus "
                        "across %d peer(s); component queries disabled\n",
                        (int)ps.size());
        }
        peer_index_ = make_peer_index(sm, *peer_reg_, pc);
    }

    if (sm.rht_backend == CLUSTER_RHT_REDIS) {
        RedisRhtConfig rc{std::string(sm.rht_redis_seeds,
                                      strnlen(sm.rht_redis_seeds, sizeof(sm.rht_redis_seeds))),
                          redis_rht_prefix(cfg_.cluster_id), (int)sm.rht_redis_timeout_ms, {}};
        if (local_)
            rc.live = [this](uint64_t first_hash, uint32_t tree_node_id) {
                return local_->tree().node_head_matches(tree_node_id, first_hash);
            };
        if (local_ && cfg_.rht_only)   // the radix-server's client, one per rank
            rc.routes = [this] { return local_routes(); };
        rht_ = make_redis_rht(rc, peer_reg_->my_rank(), peer_faults());
    } else
        rht_ = std::make_unique<RdmaRht>(sm, *peer_reg_, peer_faults(),
                                         cfg_.bootstrap_timeout_sec, cfg_.registry);
    preconnect_peers();

    // Watch /peers for members that join, restart or leave. Anchor at the
    // snapshot rev so a PUT before establishment isn't lost.
    etcd_->reg->start_watch(peers_snapshot_rev_ + 1,
                            [this](const PeerEntry& e) { admit_peer(e); },
                            [this](int rank) { remove_peer(rank); });

    // Evict/merge on the connector's own tree must clean RHT, else the recycled node id orphans a stale anchor.
    if (local_) {
        local_->tree().set_evict_callback(
            [this](const std::vector<NodeHead>& evicted) {
                std::vector<EvictedKey> keys;
                keys.reserve(evicted.size());
                for (const auto& e : evicted)
                    keys.push_back({e.first_hash, e.tree_node_id});
                remove_evicted_from_rht(keys.data(), (int)keys.size());
            });
    }

    distributed_ = true;
}

// ==================== Datapath ====================

void RadixClient::update_rht(const uint64_t* hashes, int n, const InsertResult& r) {
    // RHT write half: needs a local tree to derive boundaries and a valid rank
    // to stamp ownership. Observers (rank < 0) publish nothing.
    int my_rank = peer_reg_->my_rank();
    if (my_rank < 0 || !local_) return;
    auto& tree = local_->tree();
    tree.note_route_publish();
    auto boundaries = tree.get_node_boundaries(hashes, n);
    if (boundaries.empty()) return;
    std::vector<RhtInsertEntry> entries;
    entries.reserve(boundaries.size() + 1);
    for (auto& b : boundaries)
        entries.push_back({b.first_hash, (int32_t)my_rank, b.tree_node_id,
                           b.node_blocks});
    if (r.split_node_id != INVALID_NODE_ID)   // suffix split off the [0, n) path
        entries.push_back({r.split_first_hash, (int32_t)my_rank, r.split_node_id,
                           r.split_num_blocks});
    rht_->insert_batch(entries.data(), (int)entries.size());
}

InsertResult RadixClient::dist_insert(const uint64_t* hashes, int n,
                                      const int32_t* slots, int num_slots,
                                      int start, bool auto_recycle, const uint64_t* generation) {
    auto& tree = local_->tree();
    // Node boundaries align to cs so peer RHT probes land on a node first_hash.
    InsertResult result = tree.insert(hashes, n, slots, num_slots,
                                      start, auto_recycle, ComponentType::FULL, generation);
    // Republish the whole root→leaf chain (idempotent), so merge/collision can't leave any node unrouted.
    if (result.error == InsertError::OK)
        publish_chain(hashes, n, result, start);
    return result;
}

void RadixClient::publish_chain(const uint64_t* hashes, int n, const InsertResult& r,
                                int start) {
    int my_rank = peer_reg_->my_rank();
    if (!rht_ || my_rank < 0) return;
    local_->tree().note_route_publish();
    std::vector<NodeBoundary> chain = local_->tree().get_node_boundaries(hashes, n);
    if (chain.empty()) return;
    std::vector<RhtInsertEntry> entries;
    entries.reserve(chain.size() + 1);
    for (const auto& b : chain)
        entries.push_back({b.first_hash, (int32_t)my_rank,
                           b.tree_node_id, b.node_blocks});
    if (r.split_node_id != INVALID_NODE_ID)   // suffix off the path
        entries.push_back({r.split_first_hash, (int32_t)my_rank,
                           r.split_node_id, r.split_num_blocks});
    rht_->insert_batch(entries.data(), (int)entries.size());
    if (debug_route_) {
        fprintf(stderr, "[pub r%d] n=%d start=%d h0=%08llx chain:",
                my_rank, n, start, (unsigned long long)(hashes[0] & 0xffffffffu));
        for (const auto& b : chain)
            fprintf(stderr, " %d+%d:%08llx:t%u/%u", b.offset, b.num_blocks,
                    (unsigned long long)(b.first_hash & 0xffffffffu),
                    b.tree_node_id, b.node_blocks);
        fprintf(stderr, "\n");
    }
}

std::vector<RhtInsertEntry> RadixClient::local_routes() const {
    const int32_t rank = peer_reg_->my_rank();
    const auto heads = local_->tree().node_heads();
    std::vector<RhtInsertEntry> routes;
    routes.reserve(heads.size());
    for (const NodeHead& h : heads)
        routes.push_back({h.first_hash, rank, h.tree_node_id, h.num_blocks});
    return routes;
}

void RadixClient::publish_restored_routes() {
    if (!local_ || !rht_ || peer_reg_->my_rank() < 0) return;
    local_->tree().note_route_publish();
    const auto routes = local_routes();
    constexpr size_t batch = 16384;
    for (size_t i = 0; i < routes.size(); i += batch)
        rht_->insert_batch(routes.data() + i, static_cast<int>(std::min(batch, routes.size() - i)));
    rht_->flush_restored(routes);
}

void RadixClient::dist_flush() { if (rht_) rht_->flush(); }

PeerFaultCounters* RadixClient::peer_faults() const {
    return local_ ? local_->tree().peer_faults() : nullptr;
}

int RadixClient::drop_own_routes() {
    if (!rht_ || !local_) return 0;
    const int32_t rank = peer_reg_->my_rank();
    if (rank < 0) return 0;
    std::vector<RhtRemoveEntry> own;
    for (const NodeHead& h : local_->tree().node_heads()) own.push_back({h.first_hash, rank, h.tree_node_id});
    if (own.empty()) return 0;
    rht_->remove_batch(own.data(), (int)own.size());
    rht_->flush();
    return (int)own.size();
}

void RadixClient::remove_evicted_from_rht(const EvictedKey* entries, int count) {
    if (!rht_ || count <= 0) return;
    int my_rank = peer_reg_->my_rank();
    if (my_rank < 0) return;   // write half: observers publish nothing
    std::vector<RhtRemoveEntry> rem;
    rem.reserve(count);
    for (int i = 0; i < count; i++) {
        // Skip ids already re-registered for the same prefix (LIFO reuse
        // between evict and this removal): the cell is live again.
        if (local_ && local_->tree().node_head_matches(entries[i].tree_node_id,
                                                       entries[i].first_hash)) {
            if (debug_route_)
                fprintf(stderr, "[unevict r%d] keep %08llx:t%u (reborn)\n", my_rank,
                        (unsigned long long)(entries[i].first_hash & 0xffffffffu),
                        entries[i].tree_node_id);
            continue;
        }
        rem.push_back({entries[i].first_hash, (int32_t)my_rank,
                       entries[i].tree_node_id});
    }
    if (rem.empty()) return;
    rht_->remove_batch(rem.data(), (int)rem.size());
}

// Lazily open (and cache) the per-rank session. Returns nullptr on any illegal
// rank (single-node, self, out of range, remote ops disabled) — callers map that
// to BAD_TARGET / REMOTE_FAILED, never a throw.
std::shared_ptr<RemotePeer> RadixClient::peer_for(int rank) {
    if (!distributed_) return nullptr;
    std::lock_guard<std::mutex> g(peer_cache_mu_);
    auto it = peer_cache_.find(rank);
    if (it != peer_cache_.end()) return it->second;
    PeerEntry p;
    if (rank == peer_reg_->my_rank() || !peer_reg_->entry(rank, p)) return nullptr;
    try {
        std::string endpoint;
        auto rc = std::make_shared<RemotePeer>(make_remote_op_client(p, endpoint),
                                               std::move(endpoint));
        rc->set_peer_rank(rank);
        rc_breaker_->name(rank, p.host);
        rc->set_breaker(rc_breaker_);
        peer_cache_.emplace(rank, rc);
        return rc;
    } catch (const std::exception&) {
        return nullptr;   // no remote-op endpoint
    }
}

// The rank re-registered with a new entry: the next op reopens from it; in-flight ops keep the old session alive.
void RadixClient::drop_peer_session(int rank) {
    std::lock_guard<std::mutex> g(peer_cache_mu_);
    peer_cache_.erase(rank);
}

RemoteStatus RadixClient::missing_peer_status(int rank) const {
    if (!distributed_ || !peer_reg_ || rank < 0 ||
        rank >= peer_reg_->world_size() || rank == peer_reg_->my_rank())
        return RemoteStatus::BAD_TARGET;
    return RemoteStatus::UNAVAILABLE;
}

// =====================================================================
// RadixClient
// =====================================================================

RadixClient::RadixClient(const std::string& name, bool local_read_only, bool writer_lock,
                         const std::string& hugepage_path)
    : local_read_only_(local_read_only) {
    if (!writer_lock && !local_read_only)
        throw std::invalid_argument("writer_lock=False requires a local_read_only monitor");
    local_ = std::make_unique<LocalTreeConnector>(name, hugepage_path, writer_lock);
    if (local_read_only_) return;   // tree only; the cluster plane is never built
    auto* hdr = static_cast<ShmHeader*>(local_->tree().shm_base());
    // The shm header carries the cluster identity; bootstrap_cluster reads
    // is_distributed and either sets distributed_ or returns single-node.
    cfg_.registry   = hdr->registry;
    cfg_.cluster_id = hdr->cluster_id;
    cfg_.node_name  = hdr->node_name;
    bootstrap_cluster();
}

void RadixClient::require_writable(const char* op) const {
    if (local_read_only_)
        throw std::runtime_error(std::string("RadixClient::") + op +
                                 ": local_read_only client cannot write");
}

namespace {
// Resolve /shm/<node_name> → local shm name via etcd.
std::string resolve_shm_name(const RadixClientConfig& cfg) {
    etcd::Client cli;
    cli.init(etcd::strip_scheme(cfg.registry));
    etcd::Keys keys;
    keys.cluster_id = cfg.cluster_id;
    std::string shm;
    if (!etcd::poll_until(cfg.bootstrap_timeout_sec,
                          [&] { return cli.get(keys.shm(cfg.node_name), shm); }))
        throw std::runtime_error(
            "RadixClient: /shm/" + cfg.node_name + " not published");
    return shm;
}
} // namespace

RadixClient::RadixClient(const RadixClientConfig& cfg)
    : cfg_(cfg)
{
    // Observer (no local server): skip the shm attach, join the cluster as a
    // remote-only reader with rank -1.
    if (!cfg_.no_local_tree)
        local_ = std::make_unique<LocalTreeConnector>(resolve_shm_name(cfg_));
    // Observers are always distributed; a local server may be single-node.
    // bootstrap_cluster resolves is_distributed off the attached header.
    bootstrap_cluster();
}

RadixClient::RadixClient(RadixServer& server)
    : RadixClient(server.shm_name(), false, true, server.hugepage_path()) {
    // Embedded form == name-attach form; client builds its own RDMA plane.
}

RadixClient::RadixClient(const RadixClientConfig& cfg, LocalTreeConnector* borrowed)
    : local_(borrowed), owns_local_(false), cfg_(cfg) {
    // Borrow the caller's already-attached tree; build the RHT plane only.
    cfg_.rht_only = true;
    try {
        bootstrap_cluster();
    } catch (...) {
        // The destructor does not run for a constructor that throws.
        teardown_cluster();
        (void)local_.release();
        throw;
    }
}

RadixClient::~RadixClient() {
    teardown_cluster();
    // Borrowed local tree is owned by the caller — don't free it.
    if (!owns_local_) (void)local_.release();
}

InsertResult RadixClient::insert(const uint64_t* hashes, int n,
                                 const int32_t* slots, int num_slots,
                                 int start, bool auto_recycle,
                                 ComponentType component, const uint64_t* generation) {
    if (!local_)
        throw std::runtime_error(
            "RadixClient::insert: no local tree (observer client is read-only)");
    require_writable("insert");
    if (distributed_ && component == ComponentType::FULL)
        return dist_insert(hashes, n, slots, num_slots, start, auto_recycle, generation);
    InsertResult result = local_->insert(hashes, n, slots, num_slots, start,
                                         auto_recycle, component, generation);
    if (distributed_ && component != ComponentType::FULL &&
        result.topology_changed)
        update_rht(hashes, n, result);
    return result;
}

// Probes local node boundaries + cs-aligned positions (the latter flagged
// for the gap early-stop); scored from the deepest probe not past incumbent,
// then the winner's route chain is followed to its end (rht_chain.h).
int RadixClient::find_component_source(const uint64_t* hashes, int n,
                                       int incumbent,
                                       std::vector<RemoteHit>& hits_out) {
    // Probe stride aligns to cs; /config is authoritative, local shm is fallback.
    int local_cs = local_ ? local_->tree().register_chunk_size() : 0;
    int cs = cluster_cs_ > 0 ? cluster_cs_ : local_cs;
    assert(!local_ || cluster_cs_ <= 0 || cluster_cs_ == local_cs);
    if (cs <= 0) cs = 1;   // keeps the stride sane for observers w/o /config

    int my_rank = peer_reg_->my_rank();
    int local_hit = incumbent;
    int best_remote_node = -1;
    std::vector<RemoteHit> remote_hits;

    if (local_hit < n) {
        std::vector<std::pair<int, bool>> probes;
        if (local_) {
            auto local_bounds = local_->tree().get_node_boundaries(hashes, n);
            for (auto& b : local_bounds)
                probes.push_back({b.offset, b.offset % cs == 0});
        }
        for (int pos = 0; pos < n; pos += cs)
            probes.push_back({pos, true});

        std::sort(probes.begin(), probes.end());
        std::vector<std::pair<int, bool>> merged;
        for (auto& p : probes) {
            if (!merged.empty() && merged.back().first == p.first)
                merged.back().second = merged.back().second || p.second;
            else
                merged.push_back(p);
        }
        probes = std::move(merged);

        // Probes from the deepest one <= local_hit on, plus the deepest
        // cs-aligned one <= local_hit: peers cut nodes on cs multiples, so
        // that key always names a peer node when the peer holds the prefix.
        int start_idx = 0;
        for (int i = (int)probes.size() - 1; i >= 0; i--) {
            if (probes[i].first <= local_hit) {
                start_idx = i; break;
            }
        }
        std::vector<int> sel;
        for (int i = start_idx - 1; i >= 0; i--) {
            if (probes[i].second) { sel.push_back(i); break; }
        }
        for (int i = start_idx; i < (int)probes.size(); i++) {
            if (probes[i].first >= n) break;
            sel.push_back(i);
        }
        int probe_count = (int)sel.size();
        std::vector<uint64_t> probe_keys(probe_count);
        for (int i = 0; i < probe_count; i++)
            probe_keys[i] = hashes[probes[sel[i]].first];

        // Each probe may return multiple candidates (W-way bucket chaining).
        std::vector<std::vector<RHTValue>> probe_results(probe_count);
        rht_->lookup_batch(probe_keys.data(), probe_count,
                           probe_results.data());

        // Collect remote candidates per position; tally positions hit per peer.
        struct FullHit { int pos; uint32_t tnid; int32_t remote; uint32_t len; };
        std::vector<FullHit> all_hits;
        std::unordered_map<int, int> peer_hit_positions;  // peer → #positions
        int chunk_misses = 0;
        for (int i = 0; i < probe_count; i++) {
            int pos = probes[sel[i]].first;
            bool is_chunk = probes[sel[i]].second;
            bool any_remote_here = false;
            // De-dup peers within this position so one peer counts once per pos.
            std::unordered_map<int, size_t> seen_here;  // peer → all_hits index
            for (auto& v : probe_results[i]) {
                if (v.empty() || v.node_id == my_rank) continue;
                any_remote_here = true;
                auto it = seen_here.find(v.node_id);
                if (it == seen_here.end()) {
                    seen_here[v.node_id] = all_hits.size();
                    all_hits.push_back({pos, v.tree_node_id, v.node_id,
                                        v.num_blocks});
                    peer_hit_positions[v.node_id]++;
                } else if (v.num_blocks > all_hits[it->second].len) {
                    all_hits[it->second].tnid = v.tree_node_id;
                    all_hits[it->second].len  = v.num_blocks;
                }
            }
            // Stop only if no remote node found yet: a cs-aligned probe can
            // land inside a node (RHT holds only first_hash).
            if (!any_remote_here && is_chunk && all_hits.empty() &&
                ++chunk_misses >= 2)
                break;
        }

        // Deepest probe position wins (hash chains: a hit at pos proves the
        // whole prefix). Among peers there: longest node, then most positions
        // covered, then lowest rank.
        int deepest = -1;
        for (auto& h : all_hits) deepest = std::max(deepest, h.pos);
        uint32_t best_len = 0; int best_cov = -1;
        for (auto& h : all_hits) {
            if (h.pos != deepest) continue;
            int cov = peer_hit_positions[h.remote];
            if (best_remote_node < 0 || h.len > best_len ||
                (h.len == best_len &&
                 (cov > best_cov ||
                  (cov == best_cov && h.remote < best_remote_node)))) {
                best_len = h.len; best_cov = cov; best_remote_node = h.remote;
            }
        }
        // Follow the winner's chain by RHT lengths from its deepest hit: the
        // chain end decides miss-without-walk; the hops become walker hints.
        int chain_end = -1;
        std::vector<RhtHop> hops;
        if (best_remote_node >= 0) {
            std::unordered_map<uint64_t, FullHit> known;
            for (auto& h : all_hits)
                if (h.remote == best_remote_node) {
                    remote_hits.push_back({h.pos, h.tnid});
                    known.emplace(hashes[h.pos], h);
                }
            std::unordered_set<uint64_t> probed(probe_keys.begin(), probe_keys.end());
            auto lookup = [&](uint64_t key, RhtHop& hop) {
                auto it = known.find(key);
                if (it != known.end()) {
                    hop.tree_node_id = it->second.tnid;
                    hop.num_blocks = it->second.len;
                    return true;
                }
                if (probed.count(key)) return false;   // the batch found no route of this peer
                std::vector<RHTValue> vals;
                rht_->lookup_batch(&key, 1, &vals);
                for (auto& v : vals)
                    if (!v.empty() && v.node_id == best_remote_node &&
                        v.num_blocks > hop.num_blocks) {
                        hop.tree_node_id = v.tree_node_id;
                        hop.num_blocks = v.num_blocks;
                    }
                return hop.num_blocks > 0;
            };
            chain_end = follow_rht_chain(hashes, n, deepest, best_len, lookup, hops);
            for (auto& h : hops) remote_hits.push_back({h.position, h.tree_node_id});
            if (chain_end <= local_hit) {
                best_remote_node = -1;
                remote_hits.clear();
            }
        }
        if (debug_route_) {
            fprintf(stderr, "[route r%d] n=%d inc=%d h0=%08llx probes:", my_rank, n,
                    incumbent, (unsigned long long)(hashes[0] & 0xffffffffu));
            for (int i = 0; i < probe_count; i++) {
                int pos = probes[sel[i]].first;
                fprintf(stderr, " %d%s:%08llx=[", pos,
                        probes[sel[i]].second ? "c" : "",
                        (unsigned long long)(hashes[pos] & 0xffffffffu));
                for (auto& v : probe_results[i])
                    fprintf(stderr, "r%d:t%u/%u,", v.node_id, v.tree_node_id,
                            v.num_blocks);
                fprintf(stderr, "]");
                if (::getenv("RADIXSHMEM_DEBUG_ROUTE")[0] == '2') {
                    std::vector<std::string> raw;
                    rht_->dump(probe_keys[i], raw);
                    fprintf(stderr, "{");
                    for (auto& c : raw)
                        fprintf(stderr, "%s ", c.c_str());
                    fprintf(stderr, "}");
                }
            }
            fprintf(stderr, " chain_end=%d (+%zu hops) -> best=r%d\n", chain_end,
                    hops.size(), best_remote_node);
        }
    }

    hits_out = std::move(remote_hits);
    return best_remote_node;
}

// Tree-level → public mapping; the Full run stays uncropped at [0, f) so a
// remote fold can cut it at c — the component query exit crops to common_hit.
static ComponentQueryResult to_public(TreeComponentQueryResult&& r,
                                      int32_t source_rank,
                                      std::vector<PinRecord>& pins) {
    ComponentQueryResult o;
    o.status = r.status;
    if (r.status != RemoteStatus::OK) return o;
    o.common_hit = (int)r.common_hit;
    if (!r.full_slots.empty())
        o.full_fragments.push_back(
            ComponentSlotFragment{source_rank, 0, std::move(r.full_slots)});
    o.swa = ComponentSlotFragment{r.swa_slots.empty() ? -1 : source_rank,
                             (int)r.swa_start, std::move(r.swa_slots)};
    if (r.mamba_checkpoint_slot != INVALID_COMPONENT_SLOT)
        o.mamba = ComponentCheckpoint{source_rank, r.mamba_checkpoint_slot};
    if (!r.pin.empty())
        pins.push_back(std::move(r.pin));   // source_rank stays -1: local
    return o;
}

ComponentQueryResult RadixClient::query(const uint64_t* hashes, int n,
                                        uint32_t component_mask,
                                        bool local_only, bool lock,
                                        bool update_meta) {
    ComponentQueryResult result;
    std::vector<PinRecord> pins;
    if (component_mask == 0 ||
        (component_mask & ~COMPONENT_MASK_ALL) != 0 ||
        n < 0 || (n > 0 && hashes == nullptr)) {
        result.status = RemoteStatus::BAD_REQUEST;
        return result;
    }
    if (distributed_ && !local_only) {
        result = dist_query_components(hashes, n, component_mask, lock,
                                       update_meta, pins);
    } else
    {
        if (!local_) {
            // local-only query needs a local tree (observer client is
            // remote-only); components fail closed instead of throwing.
            result.status = RemoteStatus::BAD_REQUEST;
            return result;
        }
        result = to_public(local_->tree().query_components(
                               hashes, n, component_mask, lock, update_meta),
                           (int32_t)rank(), pins);
    }

    // The local run is uncropped [0, f); crop to the final common_hit (a
    // remote fold already cut its runs to c/L and never exceeds it).
    if (result.full_fragments.size() == 1 &&
        result.full_fragments[0].slot_ids.size() > (size_t)result.common_hit) {
        result.full_fragments[0].slot_ids.resize((size_t)result.common_hit);
        if (result.full_fragments[0].slot_ids.empty())
            result.full_fragments.clear();
    }

    if (lock && !pins.empty()) {
        // finalize dec_refs every pinned tree, routed by source_rank.
        std::vector<uint64_t> hashes_copy(hashes, hashes + n);
        auto* self = this;
        result.finalize = FinalizeFn([self,
                                       hc = std::move(hashes_copy),
                                       pins = std::move(pins)]() {
            int hn = (int)hc.size();
            for (const PinRecord& p : pins) {
                if (p.source_rank < 0)
                    self->dec_ref(hc.data(), hn, p);
                else
                    self->dec_ref_remote(hc.data(), hn, p);
            }
        });
    }
    return result;
}


ComponentQueryResult RadixClient::dist_query_components(
        const uint64_t* hashes, int n, uint32_t component_mask, bool lock,
        bool update_meta, std::vector<PinRecord>& pins) {
    // Observers have no local tree: their query is purely remote (RHT route +
    // peer walk over the walker engine).
    if (!local_)
        return query_components_remote_from(ComponentQueryResult{}, hashes, n,
                                            component_mask, lock, pins);

    // Local query; update_meta bumps local LRU.
    TreeComponentQueryResult result = local_->tree().query_components(
        hashes, n, component_mask, lock, update_meta);
    if (result.status != RemoteStatus::OK) {
        ComponentQueryResult out;
        out.status = result.status;
        return out;
    }

    return query_components_remote_from(
        to_public(std::move(result), (int32_t)rank(), pins), hashes, n,
        component_mask, lock, pins);
}

ComponentQueryResult RadixClient::query_components_remote_from(
        ComponentQueryResult result, const uint64_t* hashes, int n,
        uint32_t component_mask, bool lock, std::vector<PinRecord>& pins) {
    // The local run is still uncropped: h = joint incumbent, f = Full extent.
    const int h = result.common_hit;
    const int f = result.full_fragments.empty()
                      ? 0
                      : (int)result.full_fragments[0].slot_ids.size();
    if (!rht_ || !peer_index_ || h >= n) {
        return result;
    }

    std::vector<RemoteHit> remote_hits;
    const int remote = find_component_source(hashes, n, h, remote_hits);
    if (remote < 0 || remote >= peer_reg_->world_size() || remote_hits.empty())
        return result;

    RemoteQuery q;
    q.mask   = component_mask;
    q.lock   = lock;
    q.window = {(uint32_t)h, (uint32_t)f};
    QueryReply r = peer_index_->query(remote, hashes, n, q, remote_hits);
    result.rdma_read_count   = r.rdma_read_count;
    result.rdma_atomic_count = r.rdma_atomic_count;
    if (r.status != RemoteStatus::OK || r.hit_length <= h) return result;

    // Fold: Full = local [0,c) + remote [c,L); SWA/Mamba belong whole to the
    // remote tail source.
    const int L = r.hit_length;
    const int c = std::min(f, L);
    result.common_hit = L;
    result.remote_instance = r.pin.source_instance;
    if ((component_mask & COMPONENT_MASK_FULL) != 0) {
        if (c > 0 && !result.full_fragments.empty())
            result.full_fragments[0].slot_ids.resize((size_t)c);
        else
            result.full_fragments.clear();
        if (L > c)
            result.full_fragments.push_back(
                ComponentSlotFragment{(int32_t)remote, c, std::move(r.slots)});
    }
    result.swa = ComponentSlotFragment{r.swa_slots.empty() ? -1 : (int32_t)remote,
                                       (int)r.swa_start, std::move(r.swa_slots)};
    if (r.mamba_slot != INVALID_COMPONENT_SLOT)
        result.mamba = ComponentCheckpoint{(int32_t)remote, r.mamba_slot};
    else
        result.mamba.reset();
    if (!r.pin.empty()) pins.push_back(std::move(r.pin));
    return result;
}


int RadixClient::allocate_slots(int num_slots, std::vector<int32_t>& out,
                                ComponentType component) {
    if (!local_)
        throw std::runtime_error(
            "RadixClient::allocate_slots: no local tree (observer client)");
    require_writable("allocate_slots");
    return local_->allocate_slots(num_slots, out, component);
}

void RadixClient::recycle_slots(const int32_t* slots, int num,
                                ComponentType component) {
    if (!local_)
        throw std::runtime_error(
            "RadixClient::recycle_slots: no local tree (observer client)");
    require_writable("recycle_slots");
    local_->recycle_slots(slots, num, component);
}

void RadixClient::recycle_slots_if(uint64_t generation, const int32_t* slots, int num,
                                   ComponentType component) {
    if (!local_)
        throw std::runtime_error(
            "RadixClient::recycle_slots_if: no local tree (observer client)");
    require_writable("recycle_slots_if");
    local_->tree().recycle_slots_if(generation, slots, num, component, false);
}

uint64_t RadixClient::peer_instance(int rank) const {
    PeerEntry e;
    return peer_reg_ && peer_reg_->entry(rank, e) ? e.instance_id : 0;
}

void RadixClient::reset() {
    require_writable("reset");
    std::lock_guard<std::mutex> g(reset_mu_);
    int32_t rank = -1;
    if (distributed_ && rht_) rank = peer_reg_->my_rank();
    if (!local_ && rank >= 0) rht_->reset(nullptr, -1);
    if (!local_) return;
    RadixShmemTree& tree = local_->tree();
    const uint64_t gen = tree.reset_generation();
    tree.lock_reset();
    struct Unlock {
        RadixShmemTree& t;
        ~Unlock() { t.unlock_reset(); }
    } unlock{tree};
    if (tree.reset_generation() != gen) return;
    if (rank < 0) {
        tree.reset();
        return;
    }
    // The routes go first, while the tree still lists them.
    const uint64_t published = tree.route_publishes();
    std::vector<RhtRemoveEntry> own;
    for (const NodeHead& h : tree.node_heads()) own.push_back({h.first_hash, rank, h.tree_node_id});
    rht_->reset(own.data(), (int)own.size());
    std::vector<NodeHead> left;
    tree.reset(&left, published);
    own.clear();
    for (const NodeHead& h : left) own.push_back({h.first_hash, rank, h.tree_node_id});
    if (!own.empty()) {
        rht_->remove_batch(own.data(), (int)own.size());
        rht_->flush();
    }
}


void RadixClient::dec_ref(const uint64_t* hashes, int n, PinRecord pin) {
    if (!local_) return;   // observer: nothing local to unpin
    (void)local_->tree().dec_ref(hashes, n, std::move(pin));
}

void RadixClient::flush() {
    if (distributed_) dist_flush();
}

void RadixClient::dec_ref_remote(const uint64_t* hashes, int n, PinRecord pin) {
    if (distributed_ && peer_index_) peer_index_->unlock(hashes, n, std::move(pin));
    (void)hashes; (void)n;
}


template <typename Op>
static RemoteStatus retry_unexecuted(Op op) {
    RemoteStatus st = op();
    for (int i = 0; i < 5 && st == RemoteStatus::RESOURCE_EXHAUSTED; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10 << i));
        st = op();
    }
    return st;
}

static void release_remote_pin(RemotePeer& peer, const std::vector<uint64_t>& hashes,
                               const PinRecord& pin) {
    RemoteStatus st = retry_unexecuted([&] {
        return peer.unlock(hashes.data(), (int)hashes.size(), pin);
    });
    if (st != RemoteStatus::OK && st != RemoteStatus::STALE_TARGET)
        fprintf(stderr, "[RadixClient] remote unlock on rank %d failed: status %d\n",
                peer.peer_rank(), (int)st);
}

AllocateReply RadixClient::remote_allocate(int rank, int n, ComponentType component,
                                           bool lease) {
    AllocateReply out;
    if (n <= 0) return out;                       // nothing to allocate, status OK
    auto p = peer_for(rank);
    if (!p) { out.status = missing_peer_status(rank); return out; }
    return p->allocate(n, component, lease); // serializes + caps internally
}

AllocateComponentsReply RadixClient::remote_allocate_components(
        int rank, const std::vector<ComponentCount>& components, bool lease) {
    AllocateComponentsReply out;
    if (components.empty()) return out;
    auto p = peer_for(rank);
    if (!p) { out.status = missing_peer_status(rank); return out; }
    return p->allocate_components(components, lease);
}

InsertResult RadixClient::remote_insert(int rank,
                                        const uint64_t* hashes, int n,
                                        int start, int length,
                                        const int32_t* slots, bool auto_recycle,
                                        ComponentType component, uint64_t lease_id) {
    InsertResult out;
    auto p = peer_for(rank);
    if (!p) {
        out.error = InsertError::REMOTE_FAILED;
        out.remote_status = missing_peer_status(rank);
        return out;
    }
    return p->insert(hashes, n, start, length, slots, auto_recycle, component, lease_id);
}

InsertPathResult RadixClient::remote_insert_path(int rank, const uint64_t* hashes, int n,
                                                 int start, int length, const int32_t* full_slots,
                                                 const std::vector<ComponentRun>& runs,
                                                 bool auto_recycle, uint64_t lease_id) {
    auto p = peer_for(rank);
    if (p) return p->insert_path(hashes, n, start, length, full_slots, runs, auto_recycle,
                                 lease_id);
    InsertPathResult out;
    out.remote_status = missing_peer_status(rank);
    out.full.error = InsertError::REMOTE_FAILED;
    out.full.remote_status = out.remote_status;
    out.runs.assign(runs.size(), out.full);
    return out;
}

RemoteStatus RadixClient::remote_recycle(int rank, const int32_t* slots, int num_slots,
                                         ComponentType component, uint64_t lease_id) {
    if (!slots || num_slots <= 0) return RemoteStatus::BAD_REQUEST;
    auto p = peer_for(rank);
    if (!p) return missing_peer_status(rank);
    return retry_unexecuted([&] { return p->recycle(slots, num_slots, component, lease_id); });
}

RemoteStatus RadixClient::remote_renew(int rank, const uint64_t* lease_ids, int n, int* renewed) {
    if (renewed) *renewed = 0;
    if (n <= 0) return RemoteStatus::OK;
    if (!lease_ids) return RemoteStatus::BAD_REQUEST;
    auto p = peer_for(rank);
    if (!p) return missing_peer_status(rank);
    return retry_unexecuted([&] { return p->renew(lease_ids, n, renewed); });
}

QueryResult RadixClient::remote_query(int rank, const uint64_t* hashes, int n,
                                      bool lock, bool update_meta) {
    QueryResult out;
    if (n <= 0) return out;                       // empty input, status OK
    auto p = peer_for(rank);
    if (!p) { out.status = missing_peer_status(rank); return out; }
    RemoteQuery q;
    q.lock = lock;
    q.update_meta = update_meta;
    QueryReply rep = p->query(hashes, n, q);

    out.status            = rep.status;
    out.total_hit_length  = rep.hit_length;
    out.remote_hit_length = rep.hit_length;
    out.local_hit_length  = 0;
    out.remote_slots      = std::move(rep.slots);  // len == hit_length
    out.remote_node_id    = p->peer_rank();
    if (lock && rep.status == RemoteStatus::OK && !rep.pin.empty()) {
        std::vector<uint64_t> hc(hashes, hashes + n);
        out.finalize = FinalizeFn([p, hc = std::move(hc), pin = std::move(rep.pin)]() {
            release_remote_pin(*p, hc, pin);
        });
    }
    return out;
}

DedupReply RadixClient::remote_dedup_prefix(int rank, const uint64_t* hashes, int n,
                                            const DedupRequest& req) {
    DedupReply out;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) out.unused[k] = req.landing[k];
    if (n <= 0) return out;
    auto p = peer_for(rank);
    if (!p) { out.status = missing_peer_status(rank); return out; }
    return p->dedup_prefix(hashes, n, req);
}

namespace {
// Well past the source's write timeout plus its grace (3 s + 1 s).
constexpr auto DEDUP_LANDING_HOLD = std::chrono::seconds(30);
}  // namespace

void RadixClient::recycle_held_landing() {
    std::lock_guard<std::mutex> g(held_landing_mu_);
    RadixShmemTree& tree = local_->tree();
    const auto now = std::chrono::steady_clock::now();
    while (!held_landing_.empty() && held_landing_.front().until <= now) {
        HeldLanding& h = held_landing_.front();
        // A reset dropped them with the pool.
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            if (!h.slots[k].empty())
                tree.recycle_slots_if(h.generation, h.slots[k].data(), (int)h.slots[k].size(),
                                      (ComponentType)k, true);
        held_landing_.pop_front();
    }
}

int RadixClient::dedup_move(int rank, const uint64_t* hashes, int n, int tail_cap,
                            int branch_cap, const int landing[NUM_COMPONENT_TYPES]) {
    if (n <= 0 || !local_ || !distributed_) return 0;
    RadixShmemTree& tree = local_->tree();
    recycle_held_landing();
    // Our copy must outlive the source's: hold it until what moves has landed.
    TreeComponentQueryResult held =
        tree.query_components(hashes, n, COMPONENT_MASK_FULL, true, false);
    if ((int)held.topology_match_length < n) {
        (void)tree.dec_ref(hashes, n, std::move(held.pin));
        return 0;
    }
    const uint64_t gen = tree.reset_generation();
    DedupRequest req;
    req.rank = peer_reg_->my_rank();
    req.tail_cap = tail_cap;
    req.branch_cap = branch_cap;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        if (landing[k] > 0)
            (void)tree.allocate_slots(landing[k], req.landing[k], (ComponentType)k, false);
    DedupReply rep = remote_dedup_prefix(rank, hashes, n, req);
    if (tree.reset_generation() != gen) {
        // Reset during the move: nothing to adopt, nothing of ours to return.
        (void)tree.dec_ref(hashes, n, std::move(held.pin));
        return 0;
    }
    std::vector<int32_t> unused[NUM_COMPONENT_TYPES];
    std::vector<uint64_t> path;
    for (const MovedPath& m : rep.moved) {
        path.assign(hashes, hashes + std::min(m.base, n));
        path.insert(path.end(), m.hashes.begin(), m.hashes.end());
        InsertResult r = tree.adopt(path.data(), (int)path.size(), m, unused, gen);
        if (r.error == InsertError::RESET) {
            (void)tree.dec_ref(hashes, n, std::move(held.pin));
            return 0;
        }
        publish_chain(path.data(), (int)path.size(), r, m.full_from);
    }
    HeldLanding hold;
    bool holding = false;
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
        unused[k].insert(unused[k].end(), rep.unused[k].begin(), rep.unused[k].end());
        if (!unused[k].empty())
            tree.recycle_slots_if(gen, unused[k].data(), (int)unused[k].size(),
                                  (ComponentType)k, false);
        // Neither adopted nor returned: a timeout or a late writer on the source.
        std::unordered_set<int32_t> seen(rep.unused[k].begin(), rep.unused[k].end());
        for (const MovedPath& m : rep.moved) {
            if (k == (int)ComponentType::FULL) seen.insert(m.full.begin(), m.full.end());
            for (const MovedCell& c : m.cells)
                if ((int)c.component == k) seen.insert(c.slot);
        }
        for (int32_t s : req.landing[k])
            if (!seen.count(s)) hold.slots[k].push_back(s);
        holding |= !hold.slots[k].empty();
    }
    if (holding) {
        std::lock_guard<std::mutex> g(held_landing_mu_);
        hold.until = std::chrono::steady_clock::now() + DEDUP_LANDING_HOLD;
        hold.generation = gen;
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            if (!hold.slots[k].empty() &&
                !tree.hold_slots_if(gen, (uint32_t)hold.slots[k].size(), (ComponentType)k))
                hold.slots[k].clear();
        held_landing_.push_back(std::move(hold));
    }
    (void)tree.dec_ref(hashes, n, std::move(held.pin));
    return rep.status == RemoteStatus::OK ? rep.freed : 0;
}


bool RadixClient::is_distributed() const {
    return distributed_;
}

int RadixClient::rank() const {
    if (distributed_) return peer_reg_->my_rank();
    // Without a cluster plane the tree's own stamp is the answer: 0 for a
    // standalone region, the owner's etcd rank for a local_read_only attach.
    if (local_)
        return (int)static_cast<const ShmHeader*>(local_->tree().shm_base())->my_rank;
    return 0;
}

int RadixClient::world_size() const {
    if (distributed_) return peer_reg_->world_size();
    return 1;
}

std::vector<HashType> RadixClient::compute_hashes(const int64_t* token_ids,
                                                    int num_tokens,
                                                    int tokens_per_block) {
    return LocalTreeConnector::compute_hashes(token_ids, num_tokens, tokens_per_block);
}

// Node-local stats: 0 / empty for an observer (no local tree).
uint32_t RadixClient::total_radix_nodes() const  { return local_ ? local_->total_radix_nodes() : 0; }
uint64_t RadixClient::total_blocks() const { return local_ ? local_->total_blocks() : 0; }
int RadixClient::block_size() const {
    if (!local_)
        throw std::runtime_error("RadixClient::block_size: no local tree (observer client)");
    return static_cast<ShmHeader*>(local_->tree().shm_base())->block_size;
}
float    RadixClient::data_pool_utilization() const { return local_ ? local_->data_pool_utilization() : 0.f; }
uint32_t RadixClient::mempool_total() const { return local_ ? local_->mempool_total() : 0; }
uint32_t RadixClient::mempool_free()  const { return local_ ? local_->mempool_free()  : 0; }
uint32_t RadixClient::mempool_used()  const { return local_ ? local_->mempool_used()  : 0; }
uint32_t RadixClient::swa_mempool_total()   const { return local_ ? local_->tree().swa_mempool_total()   : 0; }
uint32_t RadixClient::mamba_mempool_total() const { return local_ ? local_->tree().mamba_mempool_total() : 0; }
ComponentConfig RadixClient::component_config() const {
    return local_ ? local_->tree().component_config() : ComponentConfig{};
}
void     RadixClient::print_tree()    const { if (local_) local_->print_tree(); }

int RadixClient::check_health(HealthReport* report) const {
    HealthReport r;
    if (local_) r = radixshmem::check_health(local_->tree());
    else        r.flags = HEALTH_NOT_ATTACHED;
    if (report) *report = r;
    return (int)r.flags;
}
TreeDump RadixClient::dump_tree(uint32_t max_nodes, uint64_t max_blocks) const {
    if (!local_) throw std::runtime_error("RadixClient::dump_tree: no local tree (observer client)");
    return radixshmem::dump_tree(local_->tree(), max_nodes, max_blocks);
}
const std::string& RadixClient::name() const {
    static const std::string kNone;
    return local_ ? local_->name() : kNone;
}

// ==================== KV-event ring ====================

KvEventRingReader* RadixClient::kvevent_reader() {
    if (kvevent_reader_) return kvevent_reader_.get();
    if (!local_) return nullptr;
    auto& tree = local_->tree();
    const uint64_t off = tree.kvevent_ring_offset();
    if (off == 0) return nullptr;
    kvevent_reader_ = std::make_unique<KvEventRingReader>(
        (char*)tree.shm_base() + off);
    return kvevent_reader_.get();
}

bool RadixClient::kvevent_enabled() const {
    return const_cast<RadixClient*>(this)->kvevent_reader() != nullptr;
}

RadixClient::KvEventBatch RadixClient::kvevent_drain(size_t max_hashes) {
    KvEventBatch out;
    auto* r = kvevent_reader();
    if (r == nullptr) return out;
    auto res = r->drain(max_hashes);
    out.records.reserve(res.records.size());
    for (auto& rec : res.records)
        out.records.push_back({static_cast<uint32_t>(rec.kind), std::move(rec.hashes)});
    out.overflow = res.overflow;
    return out;
}

} // namespace radixshmem
