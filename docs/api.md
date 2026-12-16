# RadixShmem API Reference

RadixShmem keeps each node's KV cache index, a radix tree of block hashes, in shared memory. The C++ API has two classes: `RadixServer` creates the tree and, in a cluster, joins the other nodes through etcd; `RadixClient` attaches to the tree from any process on the node and runs inserts, queries, slot allocation and operations on other nodes' trees. Headers: `include/radix_server.h`, `include/radix_client.h`, `include/types.h`.

The Python package runs one server process per node, which holds the index and, in data mode, the KV slots and the transfer engine (`radixshmem.RadixServer`, started by `radix-server`), and a client for it (`radixshmem.RadixClient`). `radixshmem._core` exposes the C++ classes.

## Contents

- [1. Configuration](#1-configuration)
  - [1.1 `ShmConfig`](#11-shmconfig)
  - [1.2 `RadixServerConfig`](#12-radixserverconfig)
  - [1.3 `RadixClientConfig`](#13-radixclientconfig)
  - [1.4 Environment variables](#14-environment-variables)
- [2. `RadixServer`](#2-radixserver)
- [3. `RadixClient`](#3-radixclient)
  - [3.1 Construction](#31-construction)
  - [3.2 `insert`](#32-insert)
  - [3.3 `query`](#33-query)
  - [3.4 Slots, `reset` and `flush`](#34-slots-reset-and-flush)
  - [3.5 Remote operations](#35-remote-operations)
  - [3.6 Accessors and `compute_hashes`](#36-accessors-and-compute_hashes)
  - [3.7 `check_health`](#37-check_health)
- [4. Types and enums](#4-types-and-enums)
- [5. Python](#5-python)
  - [5.1 `radixshmem.RadixServer`](#51-radixshmemradixserver)
  - [5.2 `radixshmem.RadixClient`](#52-radixshmemradixclient)
  - [5.3 Write-back](#53-write-back)
  - [5.4 Transfer backends](#54-transfer-backends)
  - [5.5 `radixshmem._core`](#55-radixshmem_core)
  - [5.6 KV-event stream](#56-kv-event-stream)
  - [5.7 Persistent index-only storage](#57-persistent-index-only-storage)

## 1. Configuration

### 1.1 `ShmConfig`

The layout of one tree, fixed when the server creates it; processes that attach read it from the shm.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `max_nodes` | `uint32_t` | `0` | Tree node capacity; `0` = derived from `max_blocks` and `block_size`. |
| `max_blocks` | `uint32_t` | `0` | FULL slot pool capacity. `0` = no pool: `allocate_slots` returns 0 and slot ids are the caller's. |
| `block_size` | `int` | `1` | Tokens per block. |
| `register_chunk_tokens` | `int` | `4096` | Node alignment and RHT registration stride, in tokens. In blocks (`effective_register_chunk_size()`: at least 1, `0` = unaligned) it is also the longest node, at most 4096. |
| `background_evict_ratio` | `float` | `0.05` | Free share that background eviction keeps; `0` = off. `allocate_slots` evicts on demand either way. |
| `evict_policy` | `EvictPolicy` | `LRU` | Only `LRU`. |
| `data_pool_ratio` | `float` | `4.0` | Node data pool size: `max_blocks` × ratio × 12 bytes (16 with SWA). |
| `hugepage_path` | `std::string` | `"/dev/hugepages"` | The server tries hugetlbfs first. It can fall back to POSIX shm only if no old hugepage file remains. With a [writer fence](#restarting-a-persistent-index), it also clears the POSIX name before trying huge pages. |
| `component_mask` | `uint32_t` | `COMPONENT_MASK_FULL` | Enabled components, an OR of `COMPONENT_MASK_*`. |
| `swa_window_blocks` | `uint32_t` | `0` | SWA window W, in blocks; > 0 when SWA is enabled. |
| `mamba_state_bytes` | `uint64_t` | `0` | Bytes of one Mamba checkpoint, equal to the SlotStore's Mamba slot size. |
| `swa_max_blocks` | `uint32_t` | `0` | SWA slot pool capacity. |
| `mamba_max_slots` | `uint32_t` | `0` | Mamba slot pool capacity. |
| `kvevent_ring_capacity` | `uint32_t` | `0` | KV-event ring entries (rounded up to a power of two, at least 64; 128 bytes each); `0` = no ring. See [5.6](#56-kv-event-stream). |

### 1.2 `RadixServerConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | `std::string` | `"/radixshmem"` | shm name; in a cluster `_<node_name>` is appended. |
| `shm` | `ShmConfig` | `{}` | See [1.1](#11-shmconfig). |
| `persist` | `persist::WorkerConfig` | `{}` | C++ checkpoint settings. An empty `dir` disables checkpoints. Otherwise set `stem` for `<dir>/<stem>.ckpt`. The default `interval_ms` is 60,000. Python uses [`ServerConfig`](#configure-the-server-and-storage). |
| `persist_fence_wait_s` | `double` | `30` | Seconds to wait for old writers before slot reuse, including restarts with checkpointing disabled. |
| `rank` | `int` | `0` | Output: the rank etcd assigned, set by `bootstrap()`. |
| `world_size` | `int` | `1` | Output: the cluster's node count after `bootstrap()`. On input, > 1 selects cluster mode. |
| `registry` | `std::string` | `"etcd://127.0.0.1:2379"` | etcd endpoint. |
| `cluster_id` | `std::string` | `"default"` | etcd key namespace, `radix/<cluster_id>/`. With the Redis RHT it may not contain `{` or `}`. |
| `node_name` | `std::string` | `""` | The node's identity in etcd; empty = `node<control IP>`. |
| `rpc_address` | `std::string` | `""` | IPv4 address published to peers; `"0.0.0.0"` for tests on one host (then `node_name` is required). Empty: the address of `rpc_interface`, else the source address of the route to the registry; `bootstrap()` writes the result back. |
| `rpc_interface` | `std::string` | `""` | NIC whose IPv4 address to publish; takes precedence over `rpc_address`. In cluster mode, if the NIC has several IPv4 addresses, `rpc_address` must select one of them. It also narrows an RDMA index device to the GIDs of that NIC. See the single-node behavior below. |
| `rpc_port` | `uint16_t` | `0` | Port of the gRPC endpoint peers reach (remote operations, the grpc peer index, RDMA connection setup); `0` = chosen by the OS. A single-node server starts no endpoint. |
| `expected_min_nodes` | `int` | `0` | `bootstrap()` waits until this many nodes (with the RDMA RHT, at least `RADIXSHMEM_RHT_SHARDS`) have registered and stayed unchanged for `settle_ms`. > 1 selects cluster mode. |
| `settle_ms` | `int` | `500` | See `expected_min_nodes`. |
| `bootstrap_timeout_sec` | `int` | `60` | Timeout of the etcd rendezvous and connection setup. |
| `lease_ttl_sec` | `int` | `30` | TTL of the node's etcd lease (at least 5): how long the keys of a killed node, or the `/config` of a stopped cluster, outlive it. A node cut off from etcd for longer, which peers then see leave, gets the lease back under the same id with its keys once it reconnects, while its rank slot still names it. |
| `register_chunk_tokens` | `int` | `4096` | Copied into `shm.register_chunk_tokens` by `bootstrap()`. |
| `writeback_enabled` | `bool` | `false` | Background eviction holds evicted slots for write-back; see [write-back queue](#write-back-queue). |
| `writeback_max_held_ratio` | `float` | `0.05` | Background eviction pauses while unfinished write-backs hold this share of a pool. |

Cluster mode is `expected_min_nodes > 1 || world_size > 1`. `resolve_cluster_net()` (in Python, `_core.resolve_cluster_net`) settles the control address first: `rpc_interface`, then `rpc_address`, then the route to the registry; it throws `std::runtime_error` when none gives an IPv4 address, or when `0.0.0.0` is published without `node_name`. RDMA device discovery runs afterwards, only for an RDMA RHT or peer index, and throws with the candidate list when the choice is ambiguous. `RADIXSHMEM_REGISTRY`, `RADIXSHMEM_CLUSTER_ID` and `RADIXSHMEM_NODE_NAME` override `registry`, `cluster_id` and `node_name`.

**Multiple IPv4 addresses:** in cluster mode, `rpc_interface` with several IPv4 addresses is an error unless `rpc_address` matches one of them. Single-node bootstrap retains `resolve_publish_ip()`: it takes the first IPv4 returned by `getifaddrs()` for the interface and ignores `rpc_address` when both are set. That result only supplies the default node identity in this bootstrap path; no cluster endpoint is started. For a stable single-node identity, set `node_name`; to select a specific address instead, leave `rpc_interface` empty and set `rpc_address`. The registry-route fallback and resolved-address write-back described above apply to cluster mode only.

**Registry route hints:** for a comma- or semicolon-separated endpoint list, discovery tries hosts in order and uses the first route with a non-loopback IPv4 source address. DNS or route lookup failure advances to the next endpoint. This applies to both control-address fallback and RDMA index hints; it does not check etcd service health or prove RDMA reachability.

**Upgrade note — node names:** in cluster mode, `RADIXSHMEM_NODE_NAME` now overrides the node name before shm creation, so it affects both the registry identity and the `<name>_<node_name>` shm name. Previously, this environment override changed only the registry identity. Check client configurations that attach by an explicit shm name and cleanup scripts that use the old name when upgrading.

### 1.3 `RadixClientConfig`

C++ only. `RadixClient(const RadixClientConfig&)` finds its node's shm through etcd instead of by name.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `registry` | `std::string` | `"etcd://127.0.0.1:2379"` | As the server's. |
| `cluster_id` | `std::string` | `"default"` | As the server's. |
| `node_name` | `std::string` | `""` | Node whose shm to attach; the client takes its rank. Must be in `/peers` unless `no_local_tree`. |
| `bootstrap_timeout_sec` | `int` | `60` | Timeout of the etcd lookups and connection setup. |
| `rht_only` | `bool` | `false` | Join the RHT only, without the peer index (the server's own clients). |
| `no_local_tree` | `bool` | `false` | Observer: attach no shm; `rank()` is `-1` and queries see remote trees only. |
| `expected_min_nodes` | `int` | `0` | Wait until this many nodes are ready. |
| `settle_ms`, `register_chunk_tokens` | `int` | | Not used; the cluster's values come from etcd. |

Missing `/config`, an unknown `node_name`, a membership timeout or a failed connection throw `std::runtime_error`.

**Upgrade note — RDMA observers:** an observer (`no_local_tree = true`, rank `-1`) has no local server's device, port or GID to inherit. It uses local discovery and the registry-route hint instead of the previous first-device / GID 3 fallback. If several devices or GIDs remain, set `RADIXSHMEM_INDEX_DEV` and, when needed, `RADIXSHMEM_INDEX_PORT` / `RADIXSHMEM_INDEX_GID_IDX`. This applies only to an RDMA RHT or peer index; the default Redis + gRPC index needs no RDMA configuration.

### 1.4 Environment variables

The RHT (radix hash table) maps a prefix to the nodes that hold it; a query that finds more on another node continues there through the peer index. Rank 0's values of the RHT, peer index and RDMA QoS variables (`RADIXSHMEM_RHT_*`, `RADIXSHMEM_REDIS_ADDRS`, `RADIXSHMEM_REDIS_TIMEOUT_MS`, `RADIXSHMEM_PEER_INDEX_BACKEND`, `RADIXSHMEM_PEER_INDEX_RDMA_TRANSPORT`, `RADIXSHMEM_RDMA_SL`, `RADIXSHMEM_RDMA_TC`) apply to the whole cluster: other servers' values are ignored with a warning, and clients need none. A node that joins a running cluster with a different RHT or peer index setting is refused. With the defaults, the Redis RHT and the grpc peer index, the index uses no RDMA device.

| Variable | Default | Meaning |
|---|---|---|
| `RADIXSHMEM_RHT_BACKEND` | `redis` | `redis`: routes in a Redis Cluster ([deployment](redis_deployment.md)). `rdma`: in shards on holder ranks, accessed with one-sided RDMA. |
| `RADIXSHMEM_REDIS_ADDRS` | | redis, required: `host:port,...` of nodes of the Redis Cluster. |
| `RADIXSHMEM_REDIS_PASSWORD` | | redis: `AUTH` password. Every server and client process needs it; it is not stored in etcd. |
| `RADIXSHMEM_REDIS_TIMEOUT_MS` | `50` | redis: deadline of one batch of lookups. Lookups of a master that misses it go to its replica, if that is in sync, until it answers a PING within the deadline; writes to a master that does not answer at all are held until it does. Writes and connects wait at least 50 ms. |
| `RADIXSHMEM_RHT_SHARDS` | `0` | rdma: number of shards, `0` = one per node. Bootstrap waits for that many nodes. |
| `RADIXSHMEM_RHT_SHARD_HOLDERS` | ranks `0` to shards − 1 | rdma: ranks that hold the shards, e.g. `0,2,4,6`. |
| `RADIXSHMEM_RHT_SLOTS` | `4` | rdma: slots per bucket: 1, 2, 4 or 8. |
| `RADIXSHMEM_RHT_TRANSPORT` | `xrc` | rdma: `xrc` or `dc`. |
| `RADIXSHMEM_PEER_INDEX_BACKEND` | `grpc` | `grpc`: the peer matches the hashes in one RPC. `rdma`: the caller reads the peer's tree with one-sided RDMA. |
| `RADIXSHMEM_PEER_INDEX_RDMA_TRANSPORT` | `xrc` | rdma peer index: `xrc` or `dc`. |
| `RADIXSHMEM_PEER_INDEX_TIMEOUT_MS` | `500` | grpc peer index: deadline of one query or release; read by each client process. |
| `RADIXSHMEM_INDEX_DEV` | auto | RDMA device of the planes that run on RDMA; read only when the cluster selects an RDMA RHT or peer index. A server discovers an accessible ACTIVE port and publishes device, port and GID in `/peers`; a client without the variables inherits them. Several usable devices without a hint fail with the candidate list; `rpc_interface`, `rpc_address` and the route to the registry narrow the choice. A port with several IPv4 addresses (Calico VXLAN, VLAN interfaces, secondary IPs) has a GID for each, so naming the device is not enough there: set `RADIXSHMEM_INDEX_GID_IDX`, or make the control address one of them. |
| `RADIXSHMEM_INDEX_PORT` | auto | Port of that device (1–255). |
| `RADIXSHMEM_INDEX_GID_IDX` | auto | GID index (0–255). Without it, per port: RoCE v2 IPv4, then RoCE v2 global IPv6, RoCE v1 IPv4, RoCE v1 global IPv6; InfiniBand takes an IB GID. Link-local and unknown-type GIDs need an explicit index. |
| `RADIXSHMEM_RDMA_SL`, `RADIXSHMEM_RDMA_TC` | `5`, `160` | Service level and traffic class of the index's RDMA traffic. |
| `RADIXSHMEM_LAZY_CONNECT` | `0` | `1`: connect to a peer over RDMA on first use instead of at startup. |
| `RADIXSHMEM_REMOTE_OP_TIMEOUT_MS` | `5000` | Client deadline of one remote operation. |
| `RADIXSHMEM_REMOTE_OP_MAX_THREADS` | `256` | Server threads for remote operations; a request beyond them gets `RESOURCE_EXHAUSTED`. |
| `RADIXSHMEM_ALLOC_LEASE_MS` | `300000` | Lease of a `remote_allocate*(lease=true)` reservation; `0` turns reservations off. Set the same on every node. The build default is the macro of that name. |
| `RADIXSHMEM_ALLOC_LEASE_GRACE_MS` | `30000` | How long after its lease an unused reservation is reclaimed. |
| `RADIXSHMEM_DISABLE_AUTO_DEDUP` | `0` | `1`: clients send no dedup request after a pull, and servers drop nothing on one. |
| `RADIXSHMEM_DEDUP_TAIL_BLOCKS` | `256` | `tail_cap` of the dedup requests a pull sends. |
| `RADIXSHMEM_DEDUP_BRANCH_BLOCKS` | `16` | `branch_cap` of those requests. |
| `RADIXSHMEM_DISABLE_DEDUP_TAIL_BRANCH_MIGRATION` | `0` | `1`: those requests move no blocks to the puller. |
| `RADIXSHMEM_TRANSFER_PLUGIN_DIR` | directory of `_core` | Where the Mooncake transfer plugin is loaded from. |

## 2. `RadixServer`

One per node. It owns the tree and, in a cluster, the node's membership. Inserts and queries go through a `RadixClient`; in the same process, `RadixClient(server)`.

```cpp
explicit RadixServer(const RadixServerConfig& cfg);
RadixServer(const std::string& name, const ShmConfig& cfg = ShmConfig{});
bool bootstrap();
```

The first constructor only stores `cfg`. `bootstrap()` creates the shm, starts background eviction and, in cluster mode, registers the node in etcd, waits for the other nodes (`expected_min_nodes`), takes a rank and starts the endpoint peers reach. It blocks until the node is ready and returns `false` on failure (etcd unreachable, membership timeout, RDMA failure). An unresolvable control address or an ambiguous RDMA device choice throws `std::runtime_error` instead. The second constructor creates a single-node server and bootstraps it. All nodes and clients of a cluster must run the same version.

Once `bootstrap()` has created a tree, calling it again on the same server throws `std::logic_error`, even if cluster startup returned `false` and destroyed the tree. After `false`, destroy the server and create a new one. For recovery, call `set_restore()` again on the new server. A writer lock timeout happens before tree creation, so you can retry it on the same server.

The destructor stops background eviction, leaves the cluster and unlinks the shm; attached processes keep their mapping until they detach.

For C++ recovery, call `set_restore(ck, storage_id, slot_meta_path)` before `bootstrap()` with a checkpoint validated against the local geometry and pool sizes. Use the local storage ID and an absolute slot meta path. On shutdown, `finish_persistence()` stops eviction and checkpointing, attempts a final checkpoint and unlinks the shm name before the owner releases the checkpoint lock. The Python server handles both steps.

Another thread can call `cancel_bootstrap()`. If `bootstrap()` observes cancellation at entry or while acquiring the [writer locks](#restarting-a-persistent-index), it throws `std::runtime_error`.

| Method | Returns |
|---|---|
| `is_distributed()` | `world_size() > 1`. |
| `rank()`, `world_size()` | The node's rank and the cluster's node count. |
| `shm_name()` | Actual shm name; empty before `bootstrap()`. |
| `node_name()` | etcd identity resolved by `bootstrap()`. |
| `lease_id()` | etcd lease of the node's keys; `0` on a single node. |
| `total_radix_nodes()`, `total_blocks()` | Tree nodes in use, blocks in the tree. |
| `data_pool_utilization()` | Node data pool use, `[0, 1]`. |
| `mempool_total()`, `mempool_free()`, `mempool_used()` | FULL pool slots. |
| `swa_mempool_total()`, `swa_mempool_free()`, `mamba_mempool_total()`, `mamba_mempool_free()` | SWA and Mamba pool slots. |
| `component_config()` | `ComponentConfig` of the tree: `component_mask`, `logical_block_tokens`, `swa_window_blocks`, `mamba_state_bytes`. |
| `insert_success_count()` | Successful inserts. |
| `insert_error_node_pool_count()`, `insert_error_data_pool_count()`, `insert_error_ht_pool_count()` | Inserts that ran out of tree nodes, node data, child table entries. |
| `peer_faults()` | Index operations lost to unreachable peers, for the whole node. |
| `check_health(HealthReport* report = nullptr)` | As [`RadixClient::check_health`](#37-check_health), on the server's tree; `HEALTH_NOT_ATTACHED` before `bootstrap()`. |
| `writeback()` | The write-back queue; `nullptr` without `writeback_enabled`. |

The statistics are the node's own, read without locks.

### Write-back queue

```cpp
WritebackQueue* writeback();
std::vector<WritebackTask> WritebackQueue::pop(size_t max_tasks, int timeout_ms);
size_t WritebackQueue::complete(const std::vector<uint64_t>& ids);
void   WritebackQueue::drop_all();
void   WritebackQueue::set_active(bool on);
bool   WritebackQueue::active() const;
WritebackStats WritebackQueue::stats() const;   // queued, popped, produced, completed, dropped, inflight_slots[3]
```

While `active()` is false (the initial state), background eviction recycles what it evicts. While it is true, each evicted chain, a leaf and the ancestors it leaves childless and unpinned, becomes a `WritebackTask{id, HeldEviction h}` for its root path `[0, h.end())`: `hashes`, `full_slots`, `swa_slots` (`INVALID_COMPONENT_SLOT` where none), `mamba_ends` and `mamba_slots`, `evicted_from`, `generation`. `[evicted_from, end)` has left the tree and `[0, evicted_from)` stays pinned; no slot of the path is recycled until `complete()` or `drop_all()` releases the task. Background eviction pauses while held slots reach `writeback_max_held_ratio` of a pool. `reset()` releases every task, popped ones included: after reading a task's slots, compare `server.tree().reset_generation()` with `h.generation` and store the data only if they are equal. Eviction inside `allocate_slots` never produces tasks.

## 3. `RadixClient`

### 3.1 Construction

```cpp
explicit RadixClient(const std::string& name, bool local_read_only = false,
                     bool writer_lock = true, const std::string& hugepage_path = "/dev/hugepages");
explicit RadixClient(const RadixClientConfig& cfg);
explicit RadixClient(RadixServer& server);
```

- `name`: attaches the shm by name. If the server put it in a cluster, the client joins the cluster too, with the etcd settings stored in the shm.
- `local_read_only = true`: attaches the tree and never joins the cluster, for processes that only read. `query()` is always local, `is_distributed()` is false, `world_size()` is 1, `rank()` is the server's rank, and `insert`, `allocate_slots`, `recycle_slots` and `reset` throw `std::runtime_error`.
- `cfg`: finds the shm through etcd ([1.3](#13-radixclientconfig)).
- `server` uses the name and hugepage path of the server. For by-name attach, pass the server's `hugepage_path` (empty for POSIX only).
- `writer_lock` defaults to true. If the index's lock file exists, the client takes a shared lock before opening the region, even when checkpointing is disabled. Only a [persistent server](#restarting-a-persistent-index) or `WriterLock` creates the file. Only a local read-only monitor that never uses slots may set `writer_lock` to false.

A failure to join the cluster throws `std::runtime_error`. The destructor detaches; it does not unlink the shm.

### 3.2 `insert`

```cpp
InsertResult insert(const uint64_t* hashes, int n,
                    const int32_t* slots, int num_slots,
                    int start = 0, bool auto_recycle = true,
                    ComponentType component = ComponentType::FULL);
```

Publishes one component of the prefix `hashes[0, n)`. The local tree is updated before `insert` returns; in a cluster the routes go to the RHT asynchronously (see [`flush`](#34-slots-reset-and-flush)). `insert` never evicts.

With persistent index-only storage, [publish each slot's metadata](#write-a-slot) after completing its data writes and before calling `insert`.

**FULL** (default): `slots[i]` holds block `hashes[start + i]`. With `matched` the prefix the tree already holds:

| Case | Result |
|---|---|
| `matched < start` | Nothing is inserted and every slot is returned in `unused_slots`; `error` is still `OK`. |
| `matched == start` | The slots are placed on `hashes[start, start + num_slots)`. |
| `matched > start` | The first `matched - start` slots are skipped (another writer inserted those blocks) and returned in `unused_slots`. |

Surplus slots are returned too; with too few slots, the blocks past the last one are not inserted. Typical use:

```cpp
int matched = client.query(hashes, n, COMPONENT_MASK_FULL, /*local_only=*/true).common_hit;
std::vector<int32_t> slots;
if (client.allocate_slots(n - matched, slots) > 0) {
    // write the KV of hashes[matched, matched + slots.size()) into slots
    client.insert(hashes, n, slots.data(), (int)slots.size(), /*start=*/matched);
}
```

**SWA**: `slots` cover the tail `hashes[n - num_slots, n)`, `1 ≤ num_slots ≤ n`, `start = 0`. A block that already has an SWA slot keeps it, and the new slot is returned. The window W does not limit what is published: a query hits at `n` only once every block of `[max(0, n - W), n)` has an SWA slot.

**MAMBA**: one slot, the checkpoint at `n`, `start = 0`. If `n` falls inside a node, the node is split there; an existing checkpoint is kept. A checkpoint stays until the Mamba pool evicts it.

SWA and MAMBA slots must come from the matching pool, and the FULL path `[0, n)` must be in the tree.

| `error` | When |
|---|---|
| `OK` | Published, including when every block was already there. |
| `NODE_POOL_FULL`, `DATA_POOL_FULL`, `HT_POOL_FULL` | The tree ran out of nodes, node data or child table entries; what the call inserted is rolled back. |
| `BAD_REQUEST` | SWA or MAMBA: component not enabled, `num_slots` out of range, or `start != 0`. |
| `FULL_PATH_MISSING` | SWA or MAMBA: the FULL path `[0, n)` is not in the tree. |

Every input slot is either taken by the tree or returned in `unused_slots`. With `auto_recycle` the call recycles them itself; otherwise the caller does.

### 3.3 `query`

```cpp
ComponentQueryResult query(const uint64_t* hashes, int n,
                           uint32_t component_mask = COMPONENT_MASK_FULL,
                           bool local_only  = false,
                           bool lock        = false,
                           bool update_meta = true);
```

Finds `common_hit`, the longest prefix of `hashes[0, n)` that every component in `component_mask` accepts. `n == 0` is an `OK` miss.

| Parameter | Meaning |
|---|---|
| `component_mask` | A non-empty OR of `COMPONENT_MASK_*` within the enabled components, else `BAD_REQUEST`. A `ComponentType` is not a mask. |
| `local_only` | `false`: in a cluster, the query may continue on one other node. |
| `lock` | Pin the hit against eviction until `result.finalize()`. |
| `update_meta` | Refresh the LRU recency of the hit. |

What each component accepts as a boundary `L`:

- FULL: any block boundary of the matched path.
- SWA: `L` when every block of `[max(0, L - W), L)` has an SWA slot.
- MAMBA: a node end with a checkpoint, exactly at `L`.

**Other nodes.** With `local_only = false` the client looks up the node with the longest route in the RHT. If that extends the local hit, the query continues there through the peer index, and the result is the local prefix plus that node's suffix: `full_fragments` then has two entries, each with its `source_rank`, and `swa` and `mamba` come from the remote node. If the remote part fails, the local result stands. An observer has no local prefix.

**Pins.** With `lock`, FULL pins every node that intersects `[0, f)`, where `f` is the matched FULL length, SWA pins the nodes that intersect its window, and MAMBA the node that ends at `common_hit`. A remote suffix is pinned on its node, and only when it extends the local hit. `finalize()` releases all of them; it runs once and later calls do nothing. Without it the nodes stay pinned. Call it before `reset()` or the client's destruction; the client must outlive it.

**LRU.** `update_meta` refreshes FULL recency up to `f` only when the mask includes FULL; SWA refreshes its window only. A remote node's LRU is never touched.

### 3.4 Slots, `reset` and `flush`

```cpp
int  allocate_slots(int num_slots, std::vector<int32_t>& out,
                    ComponentType component = ComponentType::FULL);
void recycle_slots(const int32_t* slots, int num,
                   ComponentType component = ComponentType::FULL);
void reset();
void flush();
```

`allocate_slots` takes free slots from the component's pool and evicts by LRU when there are too few. FULL returns how many it allocated, possibly fewer than `num_slots`. SWA and MAMBA allocate all or none: they return `num_slots`, or `0` with `out` empty. A disabled pool returns `0`; `num_slots ≤ 0` or more than the pool holds returns `-1`. Each pool numbers its slots on its own.

`recycle_slots` returns slots to the component's pool; a slot that is already free is ignored. Do not recycle slots the tree holds or that a transfer may still write.

`reset()` empties the node's tree, returning every slot to its pool, and removes the node's routes from the RHT: with Redis the routes of this rank (retried for up to 30 s), with RDMA the shards this rank holds. Each node resets only itself; to clear a cluster, every node calls it. Calls on one node run one at a time, and a call that waited for another one's reset returns without a second reset. Slot ids, results and `FinalizeFn`s obtained before the call are invalid after it. With persistence enabled, the next checkpoint runs asynchronously. To prevent an older checkpoint from restoring cleared entries, [invalidate slot meta before reset](#recovery-outcomes).

`flush()` asks the routing backend to finish pending writes. With XRC, the last few writes may still be in flight when `flush()` returns. An immediate remote query can miss a newly inserted or restored route. On a single node `flush()` does nothing.

### 3.5 Remote operations

Remote operations act on another node's tree through its gRPC endpoint. The first argument is the target `rank`; the client keeps one session per rank.

- A bad rank (own, negative, out of range) gives `BAD_TARGET`, in `remote_status` for inserts; nothing throws.
- A rank without a `/peers` entry gives `UNAVAILABLE` without sending. So does a peer marked down after an `UNAVAILABLE` or a timeout, until it registers again or a backoff (1 s, doubling to 30 s) lets one request probe it.
- A restarted server rejects requests from an old gRPC session with `STALE_TARGET`. A new session can address the same rank, so discard old slot IDs after a restart or reset.
- `TIMEOUT` and `UNAVAILABLE` do not tell whether the target ran the operation: do not assume that slots it may have allocated are free. `RESOURCE_EXHAUSTED` and `STALE_TARGET` mean it did not run. An allocation or query that waited past its deadline on the target is not run; inserts, recycles, releases and dedup requests always run.
- One operation carries at most `MAX_REMOTE_OP_BLOCKS` (134,217,471) blocks; more is `BAD_REQUEST`.

#### `remote_allocate`

```cpp
AllocateReply remote_allocate(int rank, int n, ComponentType component = ComponentType::FULL,
                              bool lease = false);
```

Allocates `n` slots from the target's pool, bound to no prefix: phase 1 of a remote write. `error` is `MEMPOOL_FULL`, with `slots` empty, when the pool cannot supply all `n`. The slots stay allocated until `remote_insert` takes them or `remote_recycle` returns them.

With `lease`, the target keeps the slots in a reservation, `lease_id` in the reply (`0` when the target keeps none), for `lease_ms`. Only inserts and recycles that name the lease can use them. If neither takes them before the lease plus the grace period ends, the target reclaims them, unless its tree was reset meanwhile. `remote_renew` extends the lease. `MEMPOOL_FULL` is also returned when other reservations already hold slots of the pool and this one would take more than half of it.

#### `remote_allocate_components`

```cpp
AllocateComponentsReply remote_allocate_components(int rank, const std::vector<ComponentCount>& components,
                                                   bool lease = false);
```

Phase 1 for several pools, all or none: `n` slots from the pool of each `{component, n}`, each component at most once. `slots[i]` belongs to `components[i]`. An empty list returns `OK` without a request. With `lease`, all of them go into one reservation, as with `remote_allocate`. `RESET` means the target's tree was reset between two of the pools; nothing is allocated.

#### `remote_insert`

```cpp
InsertResult remote_insert(int rank, const uint64_t* hashes, int n,
                           int start, int length, const int32_t* slots,
                           bool auto_recycle = true,
                           ComponentType component = ComponentType::FULL,
                           uint64_t lease_id = 0);
```

Phase 2: the target runs [`insert`](#32-insert) with the `length` slots for `hashes[start, start + length)` and publishes the routes; a new prefix uses `start = 0, length = n`. Blocks the target already holds take no slot. With `auto_recycle` the target recycles the unused slots; otherwise return them with `remote_recycle`. A failed request gives `error = REMOTE_FAILED` with the cause in `remote_status`.

With `lease_id`, every slot must still be in that reservation: if one is not, the result is `LEASE_EXPIRED` and nothing changes. If the target's tree was reset since the allocation, the result is `RESET` and nothing is inserted. Without `auto_recycle`, unused slots go back into the reservation. Slots of a reservation sent without their `lease_id` are refused with `BAD_REQUEST`.

#### `remote_insert_path`

```cpp
InsertPathResult remote_insert_path(int rank, const uint64_t* hashes, int n,
                                    int start, int length, const int32_t* full_slots,
                                    const std::vector<ComponentRun>& runs,
                                    bool auto_recycle = true, uint64_t lease_id = 0);
```

Phase 2 for a whole path in one request: the FULL slots of `hashes[start, start + length)` (`length = 0`: none), then each run, `SWA` slots for `hashes[end - slots.size(), end)` or the `MAMBA` checkpoint at `end`. `full` and `runs[i]` are the results of the single inserts; a run whose path `[0, end)` the target lacks gets `FULL_PATH_MISSING`. A malformed request gives `remote_status = BAD_REQUEST` and changes nothing. With `lease_id`, either every part is taken out of the reservation or the request is refused, with `LEASE_EXPIRED` in `full` and in each run.

#### `remote_recycle`

```cpp
RemoteStatus remote_recycle(int rank, const int32_t* slots, int num_slots,
                            ComponentType component = ComponentType::FULL,
                            uint64_t lease_id = 0);
RemoteStatus remote_renew(int rank, const uint64_t* lease_ids, int n, int* renewed = nullptr);
```

Returns unpublished slots to the target's pool. Without `lease_id`, do not repeat it after a failure: the slots may have been recycled and allocated again. With `lease_id`, only the slots still in that reservation go back, and only if the target's tree was not reset since the allocation; repeating it is safe. `remote_renew` extends the leases the target still holds and sets `renewed` to their count.

#### `remote_query`

```cpp
QueryResult remote_query(int rank, const uint64_t* hashes, int n,
                         bool lock = false, bool update_meta = true);
```

FULL query of the target's tree alone. With `lock` the target pins the hit, whole nodes, until `finalize()`; with `update_meta = false` its LRU is not touched.

#### `remote_dedup_prefix`

```cpp
DedupReply remote_dedup_prefix(int rank, const uint64_t* hashes, int n, const DedupRequest& req = {});
int dedup_move(int rank, const uint64_t* hashes, int n, int tail_cap, int branch_cap,
               const int landing[NUM_COMPONENT_TYPES]);
```

Tells `rank` that the caller holds `hashes[0, n)`. If the target's match ends at a leaf inside `[0, n)`, the target drops that leaf and its ancestors up to the first one with another child or a pin, and recycles their slots; `freed` counts the FULL blocks dropped. A target started with `RADIXSHMEM_DISABLE_AUTO_DEDUP=1` drops nothing.

With landing slots in `req` (free slots of the caller's pools; `req.rank` is the caller), the target also moves what keeps its copy alive into them: the subtree below the match if it has at most `tail_cap` blocks, the side subtrees of at most `branch_cap` blocks along the path, and the SWA cells and Mamba checkpoints of the dropped part. It stops at a pin, at a larger side subtree, or when the landing slots run out. `moved` lists the paths written, with their slots and ages; `unused` lists the landing slots nothing was written to. Other landing slots not in `moved` may still be written and must not be reused.

`dedup_move` is the caller's side: it takes `landing[k]` free slots of each pool without evicting, sends the request, publishes the moved paths in the local tree with their ages, and recycles the landing slots not used. It returns `freed`, and does nothing when the caller no longer holds `[0, n)`.

### 3.6 Accessors and `compute_hashes`

| Method | Returns |
|---|---|
| `is_distributed()` | Whether the client joined a cluster. |
| `rank()` | The node's rank; `0` on a single node, `-1` for an observer. |
| `world_size()` | The cluster's node count; `1` on a single node. |
| `name()` | Name of the attached shm. |
| `block_size()` | Tokens per block of the tree. |
| `total_radix_nodes()`, `total_blocks()`, `data_pool_utilization()` | As on the server. |
| `mempool_total()`, `mempool_free()`, `mempool_used()` | FULL pool slots. |
| `swa_mempool_total()`, `mamba_mempool_total()` | SWA and Mamba pool capacity; `0` when disabled. |
| `component_config()` | As on the server. |
| `peer_faults()` | As on the server; null without a local tree. |
| `dump_tree(uint32_t max_nodes = 0, uint64_t max_blocks = 0)` | A copy of the local tree for monitoring; `0` = no limit. |
| `print_tree()` | Prints the local tree. |

```cpp
static std::vector<uint64_t> compute_hashes(const int64_t* token_ids, int num_tokens, int tokens_per_block);
```

One cumulative hash per full block of `tokens_per_block` tokens; a partial last block is dropped. All clients of a cluster must use the same `tokens_per_block`.

### 3.7 `check_health`

```cpp
int check_health(HealthReport* report = nullptr) const;
```

Audits the local tree for held locks, slots allocated but neither inserted nor recycled, and pins never released. Returns `HealthFlag` bits, `0` when healthy; `report` receives the details. It takes no lock and writes nothing, so it returns even while another process holds a lock. Meant for a quiet tree, at the end of a test: with concurrent writers it can report false positives. Each node audits only its own tree; a remote reader that did not finish shows as `HEALTH_RDMA_LOCK_HELD` on the node it read. Slots held for write-back count as leaked.

| `HealthFlag` | Set when |
|---|---|
| `HEALTH_RWLOCK_READ_HELD` | A process holds the tree's read lock. |
| `HEALTH_RWLOCK_WRITE_HELD` | A process holds or waits for the write lock. |
| `HEALTH_LRU_LOCK_HELD` | The LRU mutex is locked. |
| `HEALTH_RDMA_LOCK_HELD` | The local writer flag or the remote reader count is set. |
| `HEALTH_FULL_SLOT_LEAK`, `HEALTH_SWA_SLOT_LEAK`, `HEALTH_MAMBA_SLOT_LEAK` | A pool's allocated slots differ from the slots in the tree. |
| `HEALTH_REF_LEAK` | A node still has a pin. |
| `HEALTH_NODE_LEAK` | The nodes reachable from the root differ from the node pool's count. |
| `HEALTH_NOT_ATTACHED` | No local tree: an observer, or a server before `bootstrap()`. |

| `HealthReport` field | Meaning |
|---|---|
| `flags` | The return value; `ok()` is `flags == 0`. |
| `locks_inspected` | `false` on a non-glibc libc, where the three pthread lock flags are not checked. |
| `rwlock_readers`, `rwlock_writers_waiting`, `rwlock_writer_held`, `lru_locked` | Lock state. |
| `rdma_rwlock` | Bit 63: local writer; low bits: remote readers. |
| `full`, `swa`, `mamba` | One `Pool` per slot pool: `enabled`, `total`, `used`, `in_tree`, `leaked` (allocated, not in the tree), `dangling` (in the tree, free or out of range), `duplicate` (in the tree more than once), `held` (held for write-back). |
| `nodes_with_refs`, `ref_total` | Pinned nodes and the sum of their pins. |
| `nodes_reachable`, `nodes_in_pool` | Nodes reachable from the root, and the node pool's count. |
| `persist` | [Checkpoint and recovery counters](#recovery-outcomes) shared with `server.stats()["persist"]`. |
| `describe()` | One line per failure; `"healthy\n"` when healthy. |

## 4. Types and enums

**`InsertResult`**

| Field | Meaning |
|---|---|
| `error` | `InsertError`. |
| `remote_status` | Remote inserts: the `RemoteStatus` behind `REMOTE_FAILED`. `OK` otherwise. |
| `unused_slots` | Slots the tree did not take; already recycled when `auto_recycle`. |
| `topology_changed` | The call split a node. |

**`ComponentQueryResult`**

| Field | Meaning |
|---|---|
| `status` | `RemoteStatus`; the other fields are valid only when `OK`. |
| `common_hit` | Blocks every requested component accepts. |
| `full_fragments` | FULL slots of `[0, common_hit)` as one or two `ComponentSlotFragment`s (local prefix, remote suffix), ordered by `offset`; empty without FULL or on a miss. |
| `swa` | SWA slots of `[max(0, common_hit - W), common_hit)`, from one node; `source_rank` is `-1` when there are none. |
| `mamba` | The checkpoint at `common_hit`, from the node of `swa`; empty when there is none. |
| `rdma_read_count`, `rdma_atomic_count` | One-sided RDMA operations of the remote part; `0` with the grpc peer index. |
| `finalize` | Releases the pins of `lock`; empty when nothing was pinned. |

```cpp
struct ComponentSlotFragment {    // slot ids are valid in source_rank's SlotStore
    int32_t source_rank = -1;
    int offset = 0;               // block position of slot_ids[0]
    std::vector<int32_t> slot_ids;
};
struct ComponentCheckpoint {
    int32_t source_rank = -1;
    int32_t slot_id = INVALID_COMPONENT_SLOT;
};
```

**`QueryResult`**, returned by `remote_query` only:

| Field | Meaning |
|---|---|
| `status` | `RemoteStatus`; the other fields are valid only when `OK`. |
| `total_hit_length`, `remote_hit_length` | FULL blocks of the prefix the target holds. |
| `remote_node_id` | The target rank. |
| `remote_slots` | The target's slot ids of those blocks. |
| `local_hit_length`, `prefix_slots` | Always `0` and empty. |
| `rdma_read_count`, `rdma_atomic_count` | Always `0`. |
| `finalize` | With `lock` and a hit: releases the target's pin. A release refused with `RESOURCE_EXHAUSTED` is retried. |

**`FinalizeFn`**

```cpp
class FinalizeFn {
public:
    void operator()();               // runs once; later calls do nothing
    explicit operator bool() const;  // armed
    bool empty() const;
};
```

Destroying an armed `FinalizeFn` does not run it.

**Other request and reply types**

- `AllocateReply{status, error, slots}`, `AllocateComponentsReply{status, error, slots}` (one vector per requested component).
- `InsertPathResult{remote_status, full, runs}`.
- `ComponentCount{component, n}`, `ComponentRun{component, end, slots}`.
- `DedupRequest{rank, tail_cap, branch_cap, landing[3]}`, `DedupReply{status, freed, moved, unused[3]}`.
- `MovedPath{base, hashes, full_from, full, full_age_ns, cells}`: the request's `[0, base)` plus `hashes`, with landing slots for the FULL blocks `[full_from, base + hashes.size())` and for the SWA cells and Mamba checkpoints in `cells`.

**Enums and constants**

```cpp
enum class InsertError : uint32_t {
    OK                = 0,
    NODE_POOL_FULL    = 1,  // out of tree nodes
    DATA_POOL_FULL    = 2,  // out of node data
    HT_POOL_FULL      = 3,  // out of child table entries
    MEMPOOL_FULL      = 4,  // remote_allocate*: the target's pool cannot supply the slots
    REMOTE_FAILED     = 5,  // remote inserts: see InsertResult::remote_status
    BAD_REQUEST       = 6,  // SWA / MAMBA publish: invalid arguments
    FULL_PATH_MISSING = 7,  // SWA / MAMBA publish: the FULL path [0, n) is missing
    RESET             = 8,  // adopt, leased remote inserts: the tree was reset after its slots were allocated
    LEASE_EXPIRED     = 9,  // leased remote inserts: a slot is no longer in the reservation
};

enum class RemoteStatus : uint16_t {
    OK                 = 0,
    BAD_REQUEST        = 1,   // invalid request
    UNKNOWN_OP         = 2,   // the target does not know the operation
    TIMEOUT            = 4,   // no reply before the deadline
    BAD_REPLY          = 5,   // malformed reply
    BAD_TARGET         = 6,   // own rank or out of range; not sent
    INTERNAL           = 7,   // internal error, or the target's handler failed
    UNAVAILABLE        = 8,   // target unreachable, not serving, or marked down
    RESOURCE_EXHAUSTED = 9,   // the target had no thread for it; not run
    STALE_TARGET       = 10,  // the target restarted; not run
};

enum class EvictPolicy : uint32_t { LRU = 0 };

enum class ComponentType : uint8_t { FULL = 0, SWA = 1, MAMBA = 2 };   // a pool, not a mask
static constexpr uint32_t COMPONENT_MASK_FULL  = 1u << 0;
static constexpr uint32_t COMPONENT_MASK_SWA   = 1u << 1;
static constexpr uint32_t COMPONENT_MASK_MAMBA = 1u << 2;
static constexpr int32_t  INVALID_COMPONENT_SLOT = -1;
```

`RemoteStatus` describes delivery; `InsertError` the result on the target's tree, meaningful only when the status is `OK`. The `HealthFlag` bits are in [3.7](#37-check_health).

## 5. Python

`radixshmem.build_info()` returns the package, shm and protocol versions, whether rdma-core loads, and the available transfer backends.

### 5.1 `radixshmem.RadixServer`

```python
from radixshmem import RadixServer, ServerConfig
server = RadixServer(ServerConfig(name="/rsh", data_bytes=64 << 30)).start()
```

The server process of a node: the index, the SlotStore that holds the KV slots, and the transfer engine, served over gRPC at `endpoint` (`unix:///dev/shm/<name>.sock` by default). `ServerConfig` holds the operator's settings, with the cluster settings in `ServerConfig.cluster` (a `ClusterConfig`); their fields correspond to the `radix-server` flags (`radix-server --help`), with `role="decode"` for `--decode`. `data_bytes = 0` makes the server index-only: it has no SlotStore, and slot ids belong to the client's own storage. `ClusterConfig` has the cluster fields of [`RadixServerConfig`](#12-radixserverconfig); the node joins a cluster when `expected_min_nodes > 1`.

The server goes from `starting` to `waiting` (no geometry yet), `configuring` and `ready`, and ends `closed`. The geometry comes from a client's `configure` or, in a data-mode cluster, from another node's. A failed configuration returns the server to `waiting`, with the reason in `last_error`.

| Member | Meaning |
|---|---|
| `start()` | Serves the endpoint; returns in `waiting`. |
| `configure(geometry)` | Takes a geometry and starts the bring-up; returns in `configuring`. The same geometry again is accepted; a different one raises `GeometryMismatch`, one the server cannot take `ValueError`. |
| `wait_ready(timeout_s)` | Blocks until `ready`. `TimeoutError` while waiting or configuring, `RuntimeError` after a failed configuration. |
| `describe()` | The `NodeInfo` ([5.2](#52-radixshmemradixclient)). |
| `nodes()` | Every live server of the cluster as a dict (`node_name`, `role`, `rank`, `mode`, `data_plane`, `endpoint`), ranked nodes first. |
| `stats()` | Counters for transfers, jobs, the index and its pools. Includes `writeback` when active and [`persist`](#recovery-outcomes) when the index exists and checkpointing is enabled. |
| `close()` | Stops the server. It first removes the routes of its tree's nodes from the RHT, so peers stop picking it, then stops serving them and leaves the cluster. A killed server leaves its routes until it rejoins. |
| `mode`, `geometry`, `endpoint`, `index`, `writeback_handler` | Properties; `index` is the `_core.RadixServer`. |

#### Restarting a persistent index

Each index-only server checkpoints its own tree. Configure each node with its local slot counts, `storage_id` and `slot_meta_path`. Keep the server name, node name and storage identity stable across restarts. Use separate checkpoint directories for same-named servers on a shared filesystem. See [setup and example](#57-persistent-index-only-storage).

Each node rebuilds its tree, joins the cluster and republishes the recovered routes under its assigned rank using the usual [`flush()`](#34-slots-reset-and-flush). Wait for all nodes to report READY before resuming cross-node transfers. Drain local and incoming writes before replacing storage or restarting the cluster.

| Lock file | Who holds it and when |
|---|---|
| `<persist_dir>/<stem>.ckpt.lock` | The Python server holds an exclusive lock from startup through close so only one server writes this checkpoint. |
| `/dev/shm/<index_name>.lock` | Standalone servers and cluster nodes take this lock exclusively at startup if the file exists, even with checkpointing disabled. Persistent servers create it if needed. The server releases it once the new tree accepts attachments. Clients hold a shared lock for the lifetime of the mapping when the file exists. Only a read-only monitor may opt out. |
| `/dev/shm/<index_name>.peer.lock` | Only cluster nodes wait for this lock at startup. If present, they acquire it exclusively before the local index lock and hold it through bootstrap, even with checkpointing disabled. |

For the two `/dev/shm` paths, strip leading slashes from `NodeInfo.index_name` and replace remaining slashes with underscores. All processes using the local index **must share the same `/dev/shm` mount**, even with hugetlbfs. Keep the lock files in place across restarts so all processes lock the same inode. Before enabling persistence, upgrade all clients and I/O processes and stop clients that attached before the lock file existed.

Clients wait for the local lock during recovery. If the file appears during attachment, the client reopens the region under the lock. A persistent Python client rechecks the UUID on first attach and rejects a stale READY response. Use these steps to reconnect after a restart.

1. Check for [index replacement](#geometry-and-index-identity) in every long-lived client. If the UUID changes or disappears, stop using old slot IDs. A reset alone does not require reattachment.
2. Stop submitting work, drain all data and meta writes, then call `client.close()`. Do this before waiting for the replacement server to become ready, since it needs your shared lock to be released. Drop references to the old index, query results, finalizers and derived views or arrays. The shared lock lasts until the last mapping is released. Children created by fork can retain it until they detach, exec or exit.
3. Only then construct a new client, configure it and wait for READY. If `--persist-fence-wait-s` expires (default 30 seconds, zero tries once), the server returns to waiting. The checkpoint stays in place unless it is corrupt or has a different `hash_scheme`, in which case it has already moved to `.bad`. `wait_ready()` reports the path in `last_error`. Run `fuser -v` on the reported lock path to find holders. A process stuck on a tree lock left by a crashed server may need to exit. Retry Configure once the old clients are gone.

An I/O process without an index mapping must first call `client.wait_ready()` **without holding a writer lock**. Bootstrap needs exclusive access. Pass the returned nonempty `index_name` unchanged to `radixshmem.persist.WriterLock(index_name)` (C++ `radixshmem::persist::WriterLock` in `fence.hpp`). This takes a shared lock and creates the file if needed.

Under the lock, call `client.status()` to verify that the local server is still READY with the same `index_name`, the expected storage and the full nonempty [`index_id`](#geometry-and-index-identity) recorded at slot allocation. If the RPC or any check fails, release the lock and reject the request before changing data or meta, including `meta.invalidate()`.

Keep the lock until all data and meta writes have completed. Follow the [slot write order](#write-a-slot). After abrupt process exit a file lock can be released while asynchronous I/O is still in flight. Confirm completion or cancellation with the storage layer before allowing slot reuse.

### 5.2 `radixshmem.RadixClient`

```python
client = radixshmem.RadixClient("/rsh", radixshmem.Geometry(block_size=64, full_slot_bytes=slot_bytes))
client.wait_ready()
```

`RadixClient(name, geometry=None, *, endpoint=None, max_outstanding=1024, local_read_only=False)` connects to the server started with `name` and returns without waiting for it. With `geometry` it first calls `configure(geometry)`.

| Member | Meaning |
|---|---|
| `info`, `status()` | The server's `NodeInfo`; `status()` fetches it again. |
| `configure(geometry)`, `wait_ready(timeout_s=300)`, `nodes()` | As on the server. |
| `geometry` | The geometry the server published. |
| `index`, `store` | The `_core.RadixClient` and the SlotStore, attached on first use. `ServerNotReady` until the server is ready; `store` raises `DataPlaneUnavailable` on an index-only server. |
| `slot_view(slot, kind=FULL)` | The bytes of one slot. |
| `pull_async(...)`, `push_async(...)` | Below. |
| `wait(job, timeout=None)`, `wait_any(jobs, timeout=None)`, `cancel(job)` | Wait for one job, for the first of several, or give up a pull. |
| `index_changed()` | Compares the attached UUID with a fresh Describe. Returns false before attach. RPC errors propagate. |
| `close()` | Drops the client's references and cancels unclaimed pulls. Unfinished pushes complete with `complete=False`. |

Other attributes are those of `index`: `client.query(...)`, `client.insert(...)`, `client.allocate_slots(...)` and the rest of [5.5](#55-radixshmem_core). `local_read_only=True` attaches the index read-only, as in [3.1](#31-construction); `pull_async`, `push_async`, `insert`, `allocate_slots`, `recycle_slots` and `reset` then raise `RuntimeError`.

```python
pull_async(hashes, mask=COMPONENT_MASK_FULL, *, lock=True, timeout_ms=30000, block=True) -> PullJob
```

Queries the cluster, has the server copy the remote part into local slots, and publishes them in the local tree. `PullJob.wait(timeout=None)` returns `PullResult(common_hit, full_slots, swa_start, swa_slots, mamba_slot, remote_blocks, remote_bytes, source_rank, finalize)`, with local slots for `[0, common_hit)`. A failed transfer completes the job with the local hit; `wait()` does not raise for it. With `lock` the hit stays pinned until `finalize()`. At `max_outstanding` jobs the call blocks, or with `block=False` completes the job at once with the local hit. `PullJob.local_hit` and `planned_hit` are set when the call returns. `PullJob.cancel()` gives up the result; the transfer still completes and is published. After a pull that landed its planned hit, the client asks the nodes it read from to drop their copies (`dedup_move`, sent in the background; the dedup variables are in [1.4](#14-environment-variables)). Clients of a decode server send none.

```python
push_async(rank, hashes, full_slots, swa=(), mamba=(), *, valid=None, timeout_ms=30000, block=True) -> PushJob
```

Writes the path `hashes` from local slots to node `rank` and publishes it there. `swa`: `(end, slots)` runs covering `[end - len(slots), end)`; `mamba`: `(end, slot)` checkpoints; every `end` at most `len(hashes)`. The target keeps the prefix it already holds; the rest is reserved there with one leased `remote_allocate_components`, written, and published with one `remote_insert_path` if every write landed and `valid()`, when given, still returns True. The writes must end 2 s before the lease does: `timeout_ms` is shortened to that. `PushJob.wait()` returns `PushResult(common_hit, remote_hit, remote_blocks, remote_bytes, complete)` and never raises; `PushJob.no_space` is True when the target had no room. Keep the local slots until the job is done.

A transfer that fails while the engine still holds its batch is answered `"in flight"`: the data may still land, so its destination slots stay allocated. A pull's local slots go back once the server's next release of the batch succeeds (it retries every second), unless the tree was reset meanwhile; until then `check_health` reports them as leaked and `RadixServer.stats()["zombies"]` counts the batches. A push's slots on the target stay in its reservation: the server renews the lease while the engine holds the batch and returns the slots with `remote_recycle(lease_id)` once it is released. A push whose result the client never gets (server unreachable) leaves its slots to the lease. A batch the engine never lets go keeps its slots. A pull's items name the peer run its query was answered by, a push's the run the target was in before it reserved the slots: after the peer restarts, the server opens its new data segment for items of the new run and fails, without a transfer, items of the old one.

#### Geometry and index identity

```python
Geometry(block_size, full_slot_bytes=0, swa_slot_bytes=0, swa_window_blocks=0,
         mamba_slot_bytes=0, full_slots=0, swa_slots=0, mamba_slots=0,
         slot_align=0, register_chunk_tokens=0, hash_scheme="",
         storage_id="", slot_meta_path="")
```

A data-mode server takes byte sizes and plans pools from `data_bytes`. An index-only server takes slot counts. FULL is required. Supply a positive `swa_window_blocks` when using SWA. Zero for `slot_align` or `register_chunk_tokens` selects the server default. `radixshmem.check_pools_aligned(index, store)` checks that the index pools match the SlotStore pools.

| Field | What to supply |
|---|---|
| `storage_id` | For [persistent storage](#57-persistent-index-only-storage), a stable string of 1–255 UTF-8 bytes shared by all clients of the same storage. Generate it once when provisioning storage. The server compares it with the saved geometry and slot meta header. |
| `slot_meta_path` | For persistence, an absolute path without NUL to a regular file readable by the server. Configure rejects a relative path, which the server would resolve against its own working directory. While the server is configuring or ready, a second Configure with a different path string raises `GeometryMismatch`. The same file may move between restarts. |
| `hash_scheme` | A shared identifier for both the prefix hash algorithm and the KV content. The empty string selects `xxh64-v1`. The string labels the hashes supplied by the client. Setting it does not change how `compute_hashes` computes them. |

With persistence enabled, Configure requires both `storage_id` and `slot_meta_path`. With persistence off, the server ignores both fields. A running server raises `GeometryMismatch` for a different storage ID when persistence is enabled, or a different hash scheme in either mode.

`compute_hashes` accumulates token IDs from the start of the prefix through each complete block. Custom hashes must cover the same prefix extent. A hash of one block alone cannot distinguish identical tokens following different prefixes. Include a model and layout fingerprint in `hash_scheme`, for example `xxh64-v1:weights-a1:kv-fp16:tp4`. Change the string whenever the same tokens could produce different stored bytes, including changes to weights, KV dtype, quantization, layout or sharding. A seed change alone leaves the old geometry eligible for recovery. If the storage layout changes, also provision a new storage ID.

**On every `hash_scheme` change, including rollback**, stop clients and drain all writes before reusing storage. Call `meta.invalidate_all()` before Configure or provision a fresh `storage_id` and matching slot meta file. Never reuse a previous ID when provisioning. Slot meta stores only hashes, so two models can publish the same hash for different KV bytes. The server can quarantine only the checkpoint in its active directory. These steps also apply when checkpointing is disabled or the directory changes.

`NodeInfo` exposes `mode`, `data_plane`, `index_name`, `data_name`, `hugepage_path`, `geometry`, `rank`, `world_size`, `node_name`, `segment`, `data_bytes`, `last_error`, `swa_ratio`, `mamba_ratio`, `role` and `index_id`. The last field is `"<uuid>.<reset generation>"`, or `""` before the index is up. It identifies the index lifetime. The storage can survive a change of UUID.

In a cluster, `NodeInfo.index_name` and the planned geometry's `index_name` stay empty until READY, when both report the actual shared memory name `<name>_<node_name>`. A standalone server reports its configured name throughout startup.

`NodeInfo.persist_enabled` reports whether this server was started with `--persist-dir`, even before the first Configure. Read it with `RadixClient(name).info` to provision slot metadata before supplying the geometry. Keep maintaining existing slot metadata even if the server later runs without persistence.

Keep the ID for the attached index. Local tree operations use shared memory and can continue on an old mapping after a server crash. Poll `client.status()` for a fresh Describe over RPC. Use `client.index_changed()` when checking only for replacement after attach.

| Observation relative to the attached index | Client action |
|---|---|
| Same UUID, changed generation | A reset invalidated old slot IDs and results. Discard them and start new operations on the same mapping. `index_changed()` returns false. |
| Different UUID or empty ID in a successful reply | Stop using the old index. Follow the [restart procedure](#restarting-a-persistent-index) before creating a new client. |
| RPC failure | Retry Describe. An unreachable endpoint alone cannot tell you whether the index changed. |

Exceptions, all `RuntimeError`: `ServerNotReady` (with `mode` and `last_error`), `GeometryMismatch`, `DataPlaneUnavailable`, `ServerBusy` (the server's job table is full).

### 5.3 Write-back

A prefill server of a data-mode cluster with background eviction writes what background eviction takes to a ready decode node, with `radixshmem.writeback.PeerWriteback` ([write-back queue](#write-back-queue)); other servers run without write-back. `RadixServer.writeback_handler` is the handler, or None. A handler is a `radixshmem.WritebackHandler`:

| Method | Meaning |
|---|---|
| `start(client)` | Called once the server is ready, with an in-process `RadixClient`. |
| `active()` | While False, eviction recycles at once and hands nothing to `write`. |
| `write(tasks, done)` | Handles a batch of `WritebackTask`s; `done(task_ids)` releases them, from any thread. |
| `stop()` | Called first by `RadixServer.close()`, once `write` returns or after 5 s. |
| `stats()` | Counters added to `server.stats()["writeback"]`. |

`WritebackTask` has `task_id`, `hashes`, `full_slots`, `swa_slots`, `mamba_ends`, `mamba_slots`, `evicted_from`, `generation` and `end`. Data read from its slots may be stored only if `task.valid()` is still True after the read. `PeerWriteback` pushes each task with `push_async` to a decode node chosen by its first block hash and counts `pushed`, `incomplete`, `no_space`, `no_target` and `too_long`.

### 5.4 Transfer backends

The server moves slots through a `radixshmem.transfer.TransferBackend` chosen by `ServerConfig.transfer_backend`: `mooncake` (default; the C++ plugin behind `_core.NativeTransferBackend`) or `nixl` (NIXL's Python package, `pip install radixshmem[nixl]`). `available_backends()` lists the ones this installation can create; `create_transfer_backend(config)` creates one.

| `TransferBackend` member | Meaning |
|---|---|
| `name`, `local_segment` | Backend name; the segment name peers open this process's memory by. |
| `register_memory(addr, length, location="")`, `unregister_memory(addr)` | Register memory for transfers. |
| `open_segment(name)` | `(XFER_OK, SegmentInfo(id, base, length))` of a peer, or `(error, None)`. |
| `close_segment(seg_id)` | Closes it. |
| `submit(op, seg_id, local, remote, lengths)` | One batch of ranges, uint64 arrays of absolute addresses; a handle, or `INVALID_BATCH` if any range is refused. |
| `poll(handle)`, `wait(handle, timeout_ms)` | `(XferState, bytes done)`; the final `XferState`. |
| `release(handle)` | `XFER_OK`, or `XFER_EBUSY` while the batch runs. |
| `close()` | Closes the backend. |

`SlotTransfer(store, backend)` works in slots: `register_store()`, `attach_peer(segment, published_geometry)`, `read(peer, remote_slots, local_slots, kind=FULL)` and `write(peer, local_slots, remote_slots, kind=FULL)` returning `(handle, ranges)`, `poll`, `wait`, `release`, and `detach_peer(peer)`, which returns `XFER_EBUSY` while a batch to that peer is unreleased. Slots contiguous on both sides go in one range. `radixshmem._data` has the data-plane names of `_core` and `radixshmem.transfer`.

### 5.5 `radixshmem._core`

The C++ classes, with these differences:

- `RadixServer(config)`, and `RadixServer(name, ShmConfig)`, which bootstraps. `ShmConfig(...)` takes its fields as keywords; `RadixServerConfig()` is set by attribute (`cfg.rpc_port = 31001`). `RadixClientConfig` is not exported: the client constructors are `RadixClient(name, local_read_only=False, writer_lock=True, hugepage_path="/dev/hugepages")` and `RadixClient(server)`.
- Arrays are numpy: `uint64` hashes, `int32` slots, `int64` token ids. Result fields are read-only; slot vectors are `int32` arrays.
- `insert(hashes, slots, start=0, auto_recycle=True, *, component=ComponentType.FULL)`; `len(slots)` is `num_slots`.
- `query(hashes, mask=COMPONENT_MASK_FULL, local_only=False, lock=False, update_meta=True)`; a `ComponentType` as `mask` raises `TypeError`. `ComponentQueryResult` has `full_fragments` as `[(source_rank, offset, slots)]`, `swa_source_rank`, `swa_start`, `swa_slots`, and `mamba` as `None` or `(source_rank, slot_id)`.
- `finalize` is callable; `bool(finalize)` and `finalize.empty()` tell whether it is armed. A result keeps its client alive.
- `allocate_slots(num_slots, component=FULL)` returns an `int32` array, empty on an SWA or Mamba shortfall, and raises `ValueError` where C++ returns -1. `recycle_slots(slots, component=FULL)`.
- `remote_allocate(rank, n, component=FULL, lease=False)`, `remote_allocate_components(rank, [(component, n), ...], lease=False)`, `remote_insert(rank, hashes, start, length, slots, auto_recycle=True, component=FULL, lease_id=0)`, `remote_insert_path(rank, hashes, start, full_slots, [(component, end, slots), ...], auto_recycle=True, lease_id=0)`, `remote_recycle(rank, slots, component=FULL, lease_id=0)`, `remote_renew(rank, lease_ids)` (returns `(status, renewed)`), `remote_query(rank, hashes, lock=False, update_meta=True)`, `remote_dedup_prefix(rank, hashes)` (a `DedupReply` with `status` and `freed`), `dedup_move(rank, hashes, tail_cap, branch_cap, landing)`.
- `InsertResult` has `error`, `remote_status` and `unused_slots`.
- `check_health()` and `health_report()` on both classes; `HealthFlag` is an arithmetic enum (`int(HealthFlag.FULL_SLOT_LEAK)`). `peer_fault_counts()` returns a dict, `dump_tree(max_nodes=0, max_blocks=0)` a dict of numpy arrays.
- `RadixServer` adds `pop_writeback`, `complete_writeback`, `drop_writeback`, `set_writeback_active`, `writeback_stats` and `reset_generation` for the write-back queue.
- `compute_hashes(token_ids, tokens_per_block)`, also as `radixshmem.compute_hashes`.
- `kvevent_enabled()` and `kvevent_drain(max_hashes)` on `RadixClient` read the region's KV-event ring ([5.6](#56-kv-event-stream)); `kvevent_drain` returns `(records, overflow)`, records as `(kind, uint64 hashes)`. One reader per process; the server's publisher is the intended one.
- `EtcdKv(registry)`: `put`, `create` (put if absent), `get`, `get_prefix`, `count`, `delete`, `grant_lease`, `keep_alive`, `keep_alive_owned`, `keep_alive_stop`, `revoke`. `keep_alive` renews a lease again after a gap while it exists. `keep_alive_owned(lease, guard_key="", guard_value="")` is for a lease the process granted and uses alone: once it expired it is granted again under the same id with the keys the process put on it, unless one of them was taken meanwhile or `guard_key` no longer holds `guard_value`.
- Calls release the GIL while they run in C++.

### 5.6 KV-event stream

`radix-server --kv-events-endpoint tcp://*:PORT` (`ServerConfig.kv_events_endpoint`; needs `pip install radixshmem[kv-events]`, i.e. pyzmq and msgpack) gives the region a KV-event ring and publishes the node's placement on a ZMQ PUB socket, bound when the server starts. Every process that changes the tree writes to the ring under the tree's write lock, so the ring orders events as the tree changed: `stored` after an insert (the new blocks only), `removed` for every node detached (eviction, write-back, the source of a dedup move), `cleared` on a reset.

Each message is `[topic, seq, payload]`: `topic` is `b""`, `seq` an 8-byte big-endian batch number (+1 per batch from 0), `payload` a msgpack map:

```
{"v": 1, "cluster_id": str, "node": int, "node_name": str, "incarnation": str,
 "hash_scheme": str, "block_size": int,
 "events": [["stored" | "removed", [hash, ...]] | ["cleared", []], ...]}
```

`node` is the cluster rank (0 standalone); `incarnation` is the uuid of `NodeInfo.index_id`; hashes are signed 64-bit, the bits the clients inserted. The server drains the ring every 10 ms; a batch with no events, sent each idle second, is a heartbeat. When the ring lost entries (the publisher fell a lap behind) the batch leads with `cleared` and carries only what followed the loss. Each subscriber may queue 256 batches; one that falls further behind loses batches.

Consumers must compare the entire `hash_scheme` string, including any content fingerprint, and only combine placements with matching schemes and block sizes. Two models may emit identical token hashes for incompatible KV bytes.

A consumer drops what it knows about a node on a seq gap, a new `incarnation` or `cleared`, then relearns from later events. Limits:

- During checkpoint recovery, the server writes `stored` events before the publisher starts draining. The Python server's ring holds 65,536 records of up to 14 hashes each. If recovery fills more than one ring, the first batch starts with `cleared` and only surviving records can be sent. Consumers may miss restored blocks that the local index still holds.
- No snapshot: blocks stored before a consumer joined or reset its view, and still held, are not announced again until they are evicted and stored anew.
- Only FULL blocks: a node can drop the SWA or Mamba state of a block it still reports.

### 5.7 Persistent index-only storage

The server checkpoints the index, including the mapping from prefix hashes to slots. The storage owner keeps the KV bytes and one **slot meta file** that records the last complete block in each slot. During recovery the server compares the checkpoint with that file. It never reads the KV bytes. A stale meta entry can therefore turn a correct index lookup into a read of the wrong bytes.

[Setup](#configure-the-server-and-storage) · [Example](#example-with-a-clean-restart) · [Write order](#write-a-slot) · [Power loss](#process-crashes-and-power-loss) · [File format](#slot-meta-file-format-version-1) · [Recovery](#recovery-outcomes) · [Backup](#rebuild-or-back-up-storage)

#### Configure the server and storage

Use an index-only server with `data_bytes=0` (omit `--data-bytes` on the CLI). Set the options on `ServerConfig` or pass the corresponding flags to `radix-server`.

| Server option | CLI flag | Default | Effect |
|---|---|---|---|
| `persist_dir` | `--persist-dir` | `""` (off) | Local checkpoint directory. Use persistent storage to survive a reboot. A tmpfs directory only survives process restarts. The server rejects hugetlbfs. |
| `persist_interval_s` | `--persist-interval-s` | `60` | Seconds between periodic attempts, from 1 to 31,536,000. |
| `persist_fence_wait_s` | `--persist-fence-wait-s` | `30` | Seconds to wait for old writers. Zero makes one attempt. See [restart procedure](#restarting-a-persistent-index). |

When provisioning storage, generate a random `storage_id` and save it with the data. Call `radixshmem.persist.create_slot_meta(path, storage_id, full_slots, swa_slots=0, mamba_slots=0)` with the same ID and pool counts. **This replaces any existing file and invalidates every slot.** Call it once for new storage. On subsequent starts, read the saved ID and reopen the existing file with `SlotMetaWriter(path)`.

Clients configuring the same node supply the same ID, pool counts, server-visible path and content identity in [Geometry](#geometry-and-index-identity). The first Configure starts recovery. Wait for `client.wait_ready()` before using the index. Before writing, check the writer's `storage_id` and `num_slots` against the storage and geometry. A server reaching `ready` with an empty tree does not establish that the writer opened the right file.

#### Example with a clean restart

This example provisions eight FULL slots, writes one block, closes the client and server, then opens both again and checks the recovered bytes. It uses synchronous file I/O and assumes a single writer with no concurrent reset. The temporary directory is for the example only.

```python
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import os
import numpy as np

from radixshmem import (ComponentType, Geometry, InsertError, RadixClient,
                        RadixServer, ServerConfig, compute_hashes)
from radixshmem.persist import SlotMetaWriter, create_slot_meta

full = ComponentType.FULL
hashes = compute_hashes(np.array([10, 20, 30, 40], dtype=np.int64), 4)
payload = b"K" * 4096

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    data, identity = root / "kv.bin", root / "storage.id"
    path = str(root / "slots.meta")
    name = "/persist_demo_" + uuid4().hex[:12]

    # Provision new storage exactly once.
    identity.write_text(uuid4().hex)
    with data.open("xb") as f:
        f.truncate(8 * len(payload))
    create_slot_meta(path, identity.read_text(), full_slots=8)

    for first_start in (True, False):
        g = Geometry(block_size=4, full_slots=8, storage_id=identity.read_text(),
                     slot_meta_path=path, hash_scheme="xxh64-v1:demo:layout1")
        with ExitStack() as stack:
            server = RadixServer(ServerConfig(name=name, persist_dir=tmp)).start()
            stack.callback(server.close)
            client = RadixClient(name, g)
            stack.callback(client.close)
            client.wait_ready(30)
            meta = SlotMetaWriter(path)
            if meta.storage_id != g.storage_id or tuple(meta.num_slots) != (8, 0, 0):
                raise RuntimeError("wrong slot metadata")
            fd = stack.enter_context(data.open("r+b", buffering=0)).fileno()
            if first_start:
                slots = client.allocate_slots(1, full)
                if len(slots) != 1:
                    raise RuntimeError("no free slot")
                slot = int(slots[0])
                try:
                    meta.invalidate(full, slot)
                    if os.pwrite(fd, payload, slot * len(payload)) != len(payload):
                        raise OSError("short slot write")
                    meta.publish(full, slot, int(hashes[0]))
                except Exception:
                    client.recycle_slots(slots, full)  # synchronous I/O has finished
                    raise
                result = client.insert(hashes, slots, component=full)
                if result.error != InsertError.OK or len(result.unused_slots):
                    raise RuntimeError("slot was not inserted")
            else:
                hit = client.query(hashes, lock=True)
                try:
                    assert hit.common_hit == 1
                    restored = int(hit.full_fragments[0][2][0])
                    assert os.pread(fd, len(payload), restored * len(payload)) == payload
                finally:
                    hit.finalize()
                    del hit
            del meta
```

#### Write a slot

Obtain slots from `client.allocate_slots(count, component)` and check the returned length. Each pool has its own slot numbers. Never invent a slot ID or reuse one from an earlier index. Keep the source of a copy pinned or otherwise stable until the copy finishes.

For **every** write, even when rewriting the same hash, keep the mapping or [writer lock](#restarting-a-persistent-index) alive through these steps.

1. Call `meta.invalidate(component, slot)` and wait for the zero to be written. If it fails, stop before touching the data.
2. Write the data and any metadata needed to decode it, such as compressed lengths. Wait for every segment from every writer, including DMA. On a short or failed data write, leave the entry at zero and skip publication and insertion.
3. Call `meta.publish(component, slot, block_hash)` after all segments succeed. For FULL and SWA use the cumulative hash at that block. For MAMBA use the hash of the last block covered by the state. Zero means invalid. The writer rejects `publish(..., 0)`, and a block with hash zero cannot be recovered.
4. After publication succeeds, call `client.insert(..., component=component)` with the same hashes and slots. Follow the [component rules](#32-insert) for the FULL prefix, SWA tail and MAMBA endpoint. Check `error` and `unused_slots`. With the default `auto_recycle=True`, the index already recycles unused slots.

For a batch in one pool, use `meta.invalidate_batch(component, slots)` in step 1 and `meta.publish_batch(component, slots, hashes)` in step 3. Pass equal-length, one-dimensional, contiguous NumPy arrays of `int64` slot IDs and nonzero `uint64` hashes. Convert the `int32` IDs from `allocate_slots` with `slots.astype(np.int64)` for these calls. The writer combines runs of consecutive, increasing slot IDs in input order. An I/O error can leave part of a batch written. Wait for the whole invalidation to succeed before writing data, and for every data write to succeed before publishing the batch.

For example, suppose the last checkpoint maps prefix P to slot 7. If a writer reuses slot 7 for Q and crashes halfway through, step 1 keeps recovery from returning Q's partial bytes for P. Even if the next writer intends to store P again, the zero must stay in place until every byte of P is complete.

For each delegated write, local or remote, the caller must record the allocating node's full `index_id` at allocation and send it with the slot IDs. Remote allocation replies omit this field. Slot IDs can be reused after a restart or reset. The writer must [verify the supplied ID under the shared lock](#restarting-a-persistent-index) before step 1. Never substitute an ID fetched when the request leaves the queue.

A timeout can leave I/O in flight. The process that submitted it must wait for completion or confirmed cancellation before recycling an unpublished slot or releasing its lock. `WriterLock` does not block `reset()`. Before restarting or resetting a node, stop new submissions and drain queued and in-flight local and peer writes, inserts and recycling requests.

Use page-aligned data slots and a consistent I/O mode per file. Mixing buffered and direct writes can let a dirty page overwrite adjacent data. Apply this protocol to all writers, including tools and runs with checkpointing disabled or a different checkpoint directory. If any writer bypassed it, invalidate all entries or replace the storage identity before trusting an old checkpoint.

#### Process crashes and power loss

For process restarts on the same running kernel, wait for writes to reach the shared page cache or complete on the device. Flush any user-space buffers first. To cover power loss or a kernel crash, also enforce the following ordering on durable storage.

- After step 1, call `meta.sync()` (`fdatasync`) before submitting any data writes. A batch of invalidations can share one sync.
- After step 2, make the data and its decoding metadata durable before publishing hashes. For files use `os.fdatasync(fd)` or equivalent durability guarantees. Direct I/O alone does not ensure this.
- A lost final hash can cost a cache hit. Once the invalidation and data are durable in that order, recovery can safely reject entries still at zero.

If the storage cannot guarantee this ordering, detect an unclean machine restart and invalidate all entries or change the storage identity before recovery. The server can sync only its own checkpoint.

#### Slot meta file format (version 1)

All integers are little-endian. The immutable header occupies bytes 0 through 4095. Offsets are measured in bytes from the start of the file.

| Offset | Type | Contents |
|---|---|---|
| 0 | 8 bytes | ASCII `RSSLMETA` |
| 8 | u32 | Version `1` |
| 12 | u32 | Header length `4096` |
| 16 | u32 | UTF-8 byte length of `storage_id`, 1–255 |
| 20 | u32 | Reserved, zero |
| 24 | 256 bytes | `storage_id` followed by zero padding |
| 280, 296, 312 | two u64 per pool | `num_slots`, then `array_offset`, for FULL, SWA and MAMBA respectively |
| 328–4091 | bytes | All zero |
| 4092 | u32 | CRC32C (Castagnoli) over bytes `[0, 4092)`, initial and final XOR `0xffffffff` |

An absent pool has two zero fields. A pool may contain at most 2³¹ slots in this format. Each nonempty pool has a disjoint array of `num_slots` unsigned 64-bit hashes at a 4096-byte aligned offset at or beyond 4096. Arrays must fit in the file and may appear in any order with gaps or trailing space. Slot `s` starts at `array_offset + 8 * s`. A new file has all entries zero.

A custom writer should create the header and zeroed arrays in a temporary file, sync it, rename it into place and sync the directory. Update only the aligned eight-byte entries you own, individually or in contiguous runs, using buffered `pwrite` or a shared mapping. Rewriting a whole sector from an old copy could undo another writer's invalidation.

#### Recovery outcomes

The server keeps one checkpoint, `<stem>.ckpt`. The stem is the server name with leading slashes removed and remaining slashes replaced by underscores. Keep the same name and directory across restarts. Allow space for both the current file and `.ckpt.tmp`. The worker syncs the temporary file, atomically renames it over the previous checkpoint and syncs the directory. It checks for resets between intervals and attempts a final checkpoint on close.

After the first successful checkpoint, the worker skips writes until the tree structure, slot mappings or reset generation change. Reserving and recycling unused slots without eviction does not trigger a checkpoint. Access times are saved with the next snapshot. Inserts since the last successful checkpoint can be lost.

Recovery verifies the CRC32C and compares the saved geometry with the local configuration. For a compatible checkpoint, the server checks slot meta, reserves the retained slots, replays parents before children and rebuilds the LRU from saved node ages. If an age exceeds the time since boot, recovery preserves the relative order of the nodes by compressing the oldest timestamps.

| Condition during configuration | Result |
|---|---|
| Corrupt checkpoint or different `hash_scheme` | Move the checkpoint to `<stem>.ckpt.bad` and sync the directory, then start empty. The move happens before the writer fence, so it stands even if Configure then fails. A rollback cannot reuse the old mapping. |
| Missing checkpoint or other geometry mismatch, including storage ID or pool counts | Start empty without quarantine. Every local pool must have exactly the saved slot count. |
| Matching checkpoint but missing, truncated or invalid meta file, or a different header ID or pool count | Start empty. The server leaves provisioning to the storage owner. |
| I/O error reading a required file, non-regular file, failed quarantine or writer-lock timeout | Configuration fails. Check `last_error`, correct the cause and retry Configure. |
| FULL hash zero or slot entry missing the expected hash | Keep the matching prefix up to the first bad block. Drop that block, its suffix and dependent descendants. |
| SWA or MAMBA entry mismatch | Drop the affected auxiliary entry. SWA requires its FULL block, and MAMBA requires the complete FULL path to its endpoint. |

Inspect `server.stats()["persist"]` or `HealthReport.persist` for `written`, `failed`, `failed_in_row`, `last_errno` and `restore_dropped_blocks`. `restore_dropped_blocks` counts the FULL, SWA and MAMBA slots that recovery discarded, including those in dependent descendants. A missing meta file counts every slot referenced by a compatible checkpoint. Skipping an incompatible checkpoint leaves this counter at zero.

**Eviction and reset do not invalidate stored bytes.** Before the next checkpoint succeeds, an older checkpoint can restore an evicted or reset entry whose slot meta still matches. For a bad slot, invalidate its meta entry and prevent further live reads separately. The running tree does not consult slot meta on queries.

To discard all cached content, pause requests and drain all local and incoming peer writes. Call `meta.invalidate_all()` before `client.reset()`, even if checkpointing is temporarily disabled. This clears all pools in place and preserves the header, storage ID and open handles. If clearing fails, keep requests paused and retry the full operation. For power-loss protection, call `meta.sync()` after clearing or discard the storage on reboot.

#### Rebuild or back up storage

Keep the meta file on storage with the same lifetime as the data. Keep any decoding tables equally durable, or invalidate all entries on each start. Stop the server and all clients and drain I/O before backup or replacement. Back up and restore the data, decoding tables, identity, slot meta and checkpoint together. Restoring only one file can leave the IDs matching while the bytes differ.

Before truncating or rebuilding data, invalidate the old entries or retire the old ID first. Make that change durable if power loss matters. For rebuilt or lost storage, changed slot sizes or a changed slot-to-location mapping, generate a new ID and recreate the meta file with it. Restart the server and configure with the new ID. A running server rejects a different ID, and `reset()` cannot change it.
