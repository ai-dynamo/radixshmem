# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RadixServer: the one process per node that owns the index, the SlotStore,
the transfer engine and the etcd entries, and serves RadixClients over gRPC
(see ``radixshmem.rpc``).

``ServerConfig`` is what the operator knows when the node is deployed:
identity and cluster, the SlotStore budget (``data_bytes``, 0 = index-only)
and its split between the pools (``swa_ratio`` / ``mamba_ratio``; FULL takes
the rest), memory, transfer-engine and index tuning. What a slot looks like
comes from a client: ``configure(Geometry)`` (the Configure RPC) or, in a
cluster, the geometry another node's server already created in etcd.
Until then the server is ``waiting``. ``configure`` validates and plans
synchronously and returns; a thread then creates the regions and joins the
cluster (``configuring`` -> ``ready``, or back to ``waiting`` with
``last_error``). Clients never block unless they call ``wait_ready``.

Transfers are jobs: ``submit`` queues one, a single transfer thread feeds the
engine and polls completions, ``wait_any`` sleeps on an Event until one of the
caller's jobs is done. Nothing else polls. With ``transfer_log`` set, every
transfer that moved data is logged as one line (time, size, bandwidth); the
transfer thread only stamps times and queues a tuple, a log thread formats and
writes them.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from radixshmem import _core, _geometry, rpc
from radixshmem._core import ComponentType, EvictPolicy
from radixshmem.client import (MODE_CLOSED, MODE_CONFIGURING, MODE_READY, MODE_STARTING, MODE_WAITING,
                             XFER_IN_FLIGHT, XFER_READ, XFER_WRITE, NodeInfo, RadixClient, TransferItem,
                             TransferReply)
from radixshmem.persist import _Checkpoints
from radixshmem.rpc import DataPlaneUnavailable, GeometryMismatch, ServerBusy
from radixshmem.writeback import PeerWriteback, WritebackHandler, _Worker

# ClusterConfig fields copied one to one onto _core.RadixServerConfig.
_CLUSTER_FIELDS = (
    "expected_min_nodes", "settle_ms", "registry", "cluster_id", "node_name", "rpc_address",
    "rpc_interface", "rpc_port", "bootstrap_timeout_sec", "lease_ttl_sec")

_POLL_S = 0.5        # how often a waiting cluster node looks for a published geometry
_LEASE_TTL_S = 10    # etcd lease of the geometry and node keys; kept alive while the server runs
_KV_EVENTS_RING = 65536  # KV-event ring entries x 14 hashes, 8 MiB of shm

ROLES = ("prefill", "decode")
_RELEASED = (_core.XFER_OK, _core.XFER_ENOENT)   # release() results after which the engine holds no buffer


@dataclass
class ClusterConfig:
    """etcd rendezvous of the index (see _core.RadixServerConfig). Distributed
    when expected_min_nodes > 1; the RHT is configured with RADIXSHMEM_RHT_* and
    RADIXSHMEM_REDIS_*, the peer index with RADIXSHMEM_PEER_INDEX_*, and the RDMA
    device of either with RADIXSHMEM_INDEX_DEV / _PORT / _GID_IDX (docs/api.md)."""

    expected_min_nodes: int = 0
    settle_ms: int = 500
    registry: str = "etcd://127.0.0.1:2379"
    cluster_id: str = "default"
    node_name: str = ""
    rpc_address: str = ""             # control IP from rpc_interface, else the registry route
    rpc_interface: str = ""           # wins over rpc_address
    rpc_port: int = 0                 # gRPC endpoint peers reach, 0 = OS-assigned
    bootstrap_timeout_sec: int = 60
    lease_ttl_sec: int = 30           # etcd lease TTL of the node and of the cluster keys

    @property
    def distributed(self) -> bool:
        return self.expected_min_nodes > 1


@dataclass
class ServerConfig:
    """Everything the operator sets when the server starts; nothing here
    depends on the model. The slot shape arrives later from a client."""

    name: str = "/radixshmem"          # shm name; a cluster node gets "_<node_name>" appended
    # SlotStore budget and its split. 0 = index-only: no SlotStore, slot ids
    # belong to the client's own storage and the client's geometry brings the counts.
    data_bytes: int = 0
    swa_ratio: float = 0.0           # share of data_bytes for SWA slots; FULL takes what the aux pools leave
    mamba_ratio: float = 0.0
    data_name: str = ""              # SlotStore shm name, "" = <name>_data
    hugepage_path: str = ""          # hugetlbfs mount for both regions, "" = /dev/shm
    prefault: bool = True
    slot_align: int = 4096           # slot stride alignment unless the geometry brings its own
    # transfer engine (distributed data mode)
    transfer_backend: str = "mooncake"  # "mooncake" | "nixl"
    transfer_protocol: str = "rdma"
    transfer_devices: List[str] = field(default_factory=list)
    transfer_ip: str = ""            # "" = the cluster rpc address
    transfer_port: int = 0
    transfer_metadata: str = "P2PHANDSHAKE"
    # jobs
    max_inflight: int = 1024         # batches in flight at the engine
    max_pending_jobs: int = 4096     # queued + running + uncollected jobs before Submit is refused
    job_ttl_s: float = 300.0         # seconds an uncollected job is kept
    transfer_log: str = ""           # one line per transfer with bytes > 0: "-" = stdout, a path appends, "" = off
    # index tuning
    max_nodes: int = 0               # radix node pool, 0 = auto
    register_chunk_tokens: int = 4096  # RHT registration granularity unless the geometry brings its own
    background_evict_ratio: float = 0.05
    data_pool_ratio: float = 4.0     # DataPool bytes = full_slots x ratio x (12 | 16 with SWA)
    evict_policy: str = "lru"
    writeback_max_held_ratio: float = 0.05  # background eviction pauses at this in-flight share
    # ZMQ PUB endpoint of the placement stream, e.g. "tcp://*:5600"; also sizes the KV-event ring.
    kv_events_endpoint: str = ""
    # service
    endpoint: str = ""               # gRPC; "" = unix:///dev/shm/<name>.sock
    role: str = "prefill"            # PD disaggregation role: "prefill" | "decode"
    # monitoring endpoint (radixshmem.monitor): Prometheus /metrics with the tree, 0 = off
    monitor_port: int = 0            # first port tried; servers sharing a host take the next free one
    monitor_interval_s: float = 10.0  # tree copy period
    monitor_tree_nodes: int = 150    # nodes of this server's tree exported per copy, 0 = none
    monitor_cluster_nodes: int = 300  # nodes of the merged cluster tree the leader exports, 0 = none
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    persist_dir: str = ""
    persist_interval_s: float = 60
    persist_fence_wait_s: float = 30   # wait for old writers before reading slot meta

    def __post_init__(self) -> None:
        if self.persist_dir:
            if not self.index_only or self.distributed:
                raise ValueError("--persist-dir requires a standalone index-only server")
            if not 1 <= self.persist_interval_s <= 365 * 86400:
                raise ValueError("persist_interval_s must be between 1 second and 1 year")
            if not math.isfinite(self.persist_fence_wait_s) or self.persist_fence_wait_s < 0:
                raise ValueError("persist_fence_wait_s must be finite and nonnegative")
        if self.data_bytes < 0:
            raise ValueError("data_bytes must be >= 0")
        for k in ("swa_ratio", "mamba_ratio"):
            if not 0.0 <= float(getattr(self, k)) < 1.0:
                raise ValueError(f"{k} must be in [0, 1)")
        if self.swa_ratio + self.mamba_ratio >= 1.0:
            raise ValueError("swa_ratio + mamba_ratio must stay below 1 to leave FULL slots")
        if self.index_only and (self.swa_ratio or self.mamba_ratio):
            raise ValueError("pool ratios need data_bytes > 0; without it the server is index only")
        if self.slot_align <= 0 or self.slot_align & (self.slot_align - 1):
            raise ValueError("slot_align must be a power of two")
        if self.register_chunk_tokens <= 0:
            raise ValueError("register_chunk_tokens must be > 0")
        if self.evict_policy not in ("lru",):
            raise ValueError(f"unknown evict_policy {self.evict_policy!r}")
        if self.transfer_backend not in ("mooncake", "nixl"):
            raise ValueError(f"unknown transfer_backend {self.transfer_backend!r}")
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}")
        if not 0.0 < self.writeback_max_held_ratio <= 1.0:
            raise ValueError("writeback_max_held_ratio must be in (0, 1]")
        if not 0 <= self.monitor_port < 65536:
            raise ValueError("monitor_port must be in [0, 65536)")
        if self.monitor_tree_nodes < 0 or self.monitor_cluster_nodes < 0:
            raise ValueError("monitor_tree_nodes / monitor_cluster_nodes must be >= 0")

    @property
    def index_only(self) -> bool:
        return self.data_bytes <= 0

    @property
    def distributed(self) -> bool:
        return self.cluster.distributed

    @property
    def resolved_data_name(self) -> str:
        if self.index_only:
            return ""
        return self.data_name or f"{self.name}_data"

    @property
    def resolved_endpoint(self) -> str:
        return self.endpoint or rpc.endpoint_for(self.name)

    def resolved_transfer_ip(self) -> str:
        """Use transfer_ip or the resolved control address, mapping only 0.0.0.0 to loopback."""
        if self.transfer_ip:
            return self.transfer_ip
        a = self.cluster.rpc_address
        if a == "0.0.0.0":
            return "127.0.0.1"
        if not a:
            raise ValueError("no control address to publish for the transfer engine; "
                             "set transfer_ip or cluster.rpc_address / rpc_interface")
        return a


class _ServerRegistry:
    """The server's keys under ``radix/<cluster_id>/``, as JSON.

    ``geometry``: the uniform part of the cluster's geometry, ``{"geometry",
    "lease", "node"}``. The first node to accept a geometry creates it
    (put-if-absent, so concurrent configures cannot both win), before its
    rendezvous (the peers it waits for at the membership gate may be waiting
    for exactly this key). It lives on a lease every node that accepted it
    renews, so it goes away TTL after the last of them stops.

    ``nodes/<node>``: the node's record (role, rank, mode, ...), on this
    server's own lease. Published at start and rewritten on every mode change."""

    _HOLD_ATTEMPTS = 10
    # The Go wrapper keeps one renewal per lease id per process; servers of one
    # process that hold the same geometry lease share it by count.
    _renewals: Dict[int, int] = {}
    _renewals_mu = threading.Lock()

    def __init__(self, registry: str, cluster_id: str):
        self._kv = _core.EtcdKv(registry)
        self._base = f"radix/{cluster_id}/"
        self.lease = self._kv.grant_lease(_LEASE_TTL_S)
        self._kv.keep_alive_owned(self.lease)
        self.geometry_lease = 0          # the shared lease this server renews, 0 = none

    def _list(self, sub: str) -> List[Tuple[str, Dict[str, Any]]]:
        prefix = self._base + sub
        out = []
        for key, value in self._kv.get_prefix(prefix):
            try:
                out.append((key[len(prefix):], json.loads(value)))
            except ValueError:
                continue
        return out

    def _put(self, key: str, value: Dict[str, Any]) -> None:
        self._kv.put(self._base + key, json.dumps(value, sort_keys=True), self.lease)

    def geometry(self) -> Optional[Dict[str, Any]]:
        """The published record, or None."""
        raw = self._kv.get(self._base + "geometry")
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return None

    def hold_geometry(self, uniform: Dict[str, Any], node: str,
                      compare: Callable[[Dict[str, Any]], List[str]]) -> None:
        """Create the cluster's geometry from ``uniform``, or join the one
        already there when ``compare(published)`` finds no difference
        (``GeometryMismatch`` otherwise); either way renew its lease."""
        key = self._base + "geometry"
        for _ in range(self._HOLD_ATTEMPTS):
            raw = self._kv.get(key)
            if raw is None:
                lease = self._kv.grant_lease(_LEASE_TTL_S)
                value = json.dumps({"geometry": uniform, "lease": lease, "node": node}, sort_keys=True)
                if self._kv.create(key, value, lease):
                    self._renew(lease)
                    return
                self._kv.revoke(lease)
                continue
            rec = json.loads(raw)
            diffs = compare(rec["geometry"])
            if diffs:
                raise GeometryMismatch(
                    f"geometry differs from the cluster's (created by {rec.get('node', '?')}): "
                    + "; ".join(diffs) + "; use another cluster_id or stop every node of the cluster")
            self._renew(int(rec["lease"]))
            if self._kv.get(key) == raw:
                return
            self.release_geometry()     # the lease expired between the two reads
        raise RuntimeError(f"{key} kept changing over {self._HOLD_ATTEMPTS} attempts")

    def _renew(self, lease: int) -> None:
        if lease == self.geometry_lease:
            return
        self.release_geometry()
        with self._renewals_mu:
            n = self._renewals.get(lease, 0)
            if n == 0:
                self._kv.keep_alive(lease)
            self._renewals[lease] = n + 1
        self.geometry_lease = lease

    def release_geometry(self) -> None:
        """Stop renewing the geometry's lease without revoking it: other
        nodes may still hold it."""
        lease, self.geometry_lease = self.geometry_lease, 0
        if not lease:
            return
        with self._renewals_mu:
            n = self._renewals.pop(lease, 1) - 1
            if n > 0:
                self._renewals[lease] = n
            else:
                self._kv.keep_alive_stop(lease)

    def list_nodes(self) -> List[Dict[str, Any]]:
        return [rec for _, rec in self._list("nodes/")]

    def publish_node(self, node: str, record: Dict[str, Any]) -> None:
        self._put("nodes/" + node, record)

    def unpublish_node(self, node: str) -> None:
        self._kv.delete(self._base + "nodes/" + node)

    def close(self) -> None:
        try:
            self._kv.revoke(self.lease)
        except Exception:  # noqa: BLE001 - the lease expires on its own
            pass


def _parse_item(item) -> Tuple[int, int, List[int], List[int], str]:
    """A TransferItem with its op made explicit (4-tuples are reads)."""
    r, k, rs, ls = item[:4]
    op = item[4] if len(item) > 4 else XFER_READ
    if op not in (XFER_READ, XFER_WRITE):
        raise ValueError(f"unknown transfer op {op!r}")
    return int(r), int(k), [int(x) for x in rs], [int(x) for x in ls], op


def _item_instance(item) -> int:
    """The peer run a TransferItem's remote slots belong to, 0 when the caller does not say."""
    return int(item[5]) if len(item) > 5 else 0


def _item_lease(item) -> int:
    """The target's reservation of a write's remote slots, 0 when it keeps none."""
    return int(item[6]) if len(item) > 6 else 0


class _Job:
    __slots__ = ("ticket", "items", "segs", "replies", "left", "deadline", "done", "done_at", "waiters",
                 "submitted_ns", "adopt", "leases")

    def __init__(self, items: List[TransferItem], deadline: float):
        self.submitted_ns = time.perf_counter_ns()
        self.ticket = 0
        self.items = items
        self.segs: List[Optional[str]] = []
        self.replies: List[Optional[TransferReply]] = [None] * len(items)
        self.left = len(items)
        self.deadline = deadline
        self.done = False
        self.done_at = 0.0
        self.waiters: List[threading.Event] = []
        self.adopt = False      # on XFER_IN_FLIGHT the server recycles the destination slots once released
        self.leases = [0] * len(items)


class _TransferLog:
    """Per-transfer log lines. ``add`` (transfer thread) only appends a tuple
    of perf_counter_ns stamps and counts; a daemon thread formats and writes
    the queued records once per ``period_s``, and ``close`` writes the rest.

    Line: ``xfer <UTC end time> peer=<rank> kind=<pool> slots=<n> desc=<n>
    bytes=<n> us=<issue to completion> MBps=<bytes/us> wait_us=<submit to
    issue> inflight=<batches already in flight at issue>`` plus ``op=write``
    for a write and ``state=<..>`` when the transfer did not complete."""

    def __init__(self, target: str, period_s: float = 1.0):
        self._q: Deque[tuple] = deque()
        self._own = target != "-"
        self._out = open(target, "a", buffering=1) if self._own else sys.stdout
        self._base_ns = time.time_ns() - time.perf_counter_ns()
        self._period = period_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="radixshmem-xferlog", daemon=True)
        self._thread.start()

    def add(self, rec: tuple) -> None:
        self._q.append(rec)

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            self.flush()

    def flush(self) -> None:
        lines = []
        while True:
            try:
                submitted, issued, done, rank, kind, slots, ndesc, nbytes, state, inflight, op = self._q.popleft()
            except IndexError:
                break
            us = max(done - issued, 1) / 1000
            end = datetime.fromtimestamp((self._base_ns + done) / 1e9, timezone.utc)
            lines.append(f"xfer {end.strftime('%Y-%m-%dT%H:%M:%S.%f')}Z peer={rank} kind={_kind_name(kind)} "
                         f"slots={slots} desc={ndesc} bytes={nbytes} us={us:.1f} MBps={nbytes / us:.1f} "
                         f"wait_us={(issued - submitted) / 1000:.1f} inflight={inflight}"
                         f"{' op=write' if op == XFER_WRITE else ''}{'' if not state else ' state=' + state}\n")
        if lines:
            self._out.write("".join(lines))
            self._out.flush()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2 * self._period + 1)
        self.flush()
        if self._own:
            self._out.close()


def _kind_name(kind: int) -> str:
    try:
        return ComponentType(kind).name
    except Exception:  # noqa: BLE001
        return str(kind)


class RadixServer:
    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self._index_uuid = ""
        self._checkpoints: Optional[_Checkpoints] = None
        self._wb_handler = self._make_writeback_handler()
        self._wb: Optional[_Worker] = None
        self._wb_closed = False
        self._geometry: Optional[Dict[str, Any]] = None
        self.last_error = ""
        self._cv = threading.Condition(threading.RLock())
        self._mode = MODE_STARTING
        self._index = self._iclient = self._store = self._backend = self._xfer = self._dreg = None
        self._booting = None   # a persistent index inside bootstrap(), for close() to cancel
        self._kv_events = None
        self._kv_sock = None
        self._greg: Optional[_ServerRegistry] = None
        self._rejected: Optional[Dict[str, Any]] = None   # cluster geometry this node could not take
        self._peers: Dict[int, Tuple[str, int]] = {}   # rank -> (segment, the instance that published it)
        self._zombies: List[int] = []
        self._orphans: Dict[int, tuple] = {}   # zombie -> destination slots to recycle once it is released
        # Zombie writes into leased slots: renewed while held, then returned to the target.
        self._leased: Dict[int, tuple] = {}    # zombie -> (client, rank, lease, kind, remote slots)
        self._returns: List[tuple] = []        # released ones: (client, rank, lease, kind, slots, give up at)
        self._lease_mu = threading.Lock()
        self._keeper: Optional[threading.Thread] = None
        self.lease_renews = self.lease_renew_failures = self.lease_returns = self.lease_return_failures = 0
        self._rpc = None
        self._stop = threading.Event()
        self._poller: Optional[threading.Thread] = None
        self._worker: Optional[threading.Thread] = None
        self._jobs_mu = threading.Lock()
        self._jobs: Dict[int, _Job] = {}
        self._queue: Deque[_Job] = deque()
        self._next_ticket = 1
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self.transfers = self.transfer_failures = self.transfer_bytes = 0
        self._xlog: Optional[_TransferLog] = None
        self.monitor = None
        self._dw: Optional[Tuple[threading.Thread, threading.Event, Any]] = None

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "RadixServer":
        """Serve the endpoint and bring up what needs no geometry (etcd, the
        transfer engine); ``waiting`` on return. A cluster node with a data
        plane then follows the geometry its peers publish; every server takes
        a client's ``configure``."""
        # Lock before binding the socket, so a contender cannot disrupt a running server.
        if self.cfg.persist_dir:
            self._checkpoints = _Checkpoints(self.cfg)
        try:
            return self._start()
        except BaseException:
            if self._checkpoints is not None:
                self._checkpoints.close()
                self._checkpoints = None
            raise

    def _start(self) -> "RadixServer":
        self._rpc = rpc.serve({
            "Describe": lambda _: vars(self.describe()),
            "WaitReady": lambda r: vars(self.wait_ready(r["timeout_ms"] / 1000)),
            "Configure": lambda r: vars(self.configure(r["geometry"])),
            "Submit": lambda r: {"ticket": self.submit(r["items"], r["timeout_ms"])},
            "WaitAny": lambda r: self.wait_any(r["tickets"], r["timeout_ms"]),
            "Stats": lambda _: self.stats(),
            "Nodes": lambda _: {"nodes": self.nodes()},
        }, self.cfg.resolved_endpoint)
        if self.cfg.transfer_log and self._xlog is None:
            self._xlog = _TransferLog(self.cfg.transfer_log)
        try:
            self._preflight()
            self._start_monitor()
        except BaseException:
            self._rpc.stop(grace=0).wait()
            self._rpc = None
            if self._kv_sock is not None:
                self._kv_sock.close(0)
                self._kv_sock = None
            if self._greg is not None:
                self._greg.close()
                self._greg = None
            with self._cv:
                self._mode = MODE_CLOSED
                self._cv.notify_all()
            raise
        with self._cv:
            self._mode = MODE_WAITING
            self._cv.notify_all()
        self._publish_node()
        if self._greg is not None and not self.cfg.index_only:
            self._poller = threading.Thread(target=self._follow_cluster, name="radixshmem-geometry",
                                            daemon=True)
            self._poller.start()
        return self

    def _preflight(self) -> None:
        c = self.cfg
        if c.kv_events_endpoint and self._kv_sock is None:
            from radixshmem.kv_events import open_socket

            self._kv_sock = open_socket(c.kv_events_endpoint)
        if not c.index_only:
            from radixshmem import _data  # noqa: F401 - data mode needs the SlotStore extension
        if not c.distributed:
            return
        self._resolve_net()
        self._greg = _ServerRegistry(c.cluster.registry, c.cluster.cluster_id)
        if not c.index_only:
            self._backend = self._make_backend()

    def _resolve_net(self) -> None:
        """Normalize cluster settings before publishing or dialing any address."""
        cl = self.cfg.cluster
        cc = _core.RadixServerConfig()
        for k in _CLUSTER_FIELDS:
            setattr(cc, k, getattr(cl, k))
        summary = _core.resolve_cluster_net(cc)
        for k in _CLUSTER_FIELDS:
            setattr(cl, k, getattr(cc, k))
        print(f"[radixshmem] net: {summary}", file=sys.stderr, flush=True)

    def _start_monitor(self) -> None:
        c = self.cfg
        if not c.monitor_port or self.monitor is not None:
            return
        from radixshmem.monitor import MonitorProcess
        host = c.cluster.rpc_address if c.cluster.rpc_address not in ("", "0.0.0.0") else ""
        self.monitor = MonitorProcess(c, host)   # a child process: no share of this one's GIL

    def _make_backend(self):
        from radixshmem import _data

        c = self.cfg
        backend = _data.create_transfer_backend(_data.TransferConfig(
            backend=c.transfer_backend, metadata=c.transfer_metadata, ip_or_host=c.resolved_transfer_ip(),
            rpc_port=c.transfer_port, protocol=c.transfer_protocol,
            device_filter=list(c.transfer_devices), publish=True))
        if backend is None:
            raise RuntimeError(
                f"transfer backend {c.transfer_backend!r} unavailable (installed: {_data.TRANSFER_BACKENDS}; "
                f"the reason is on stderr)")
        return backend

    def close(self) -> None:
        self._stop_writeback(closing=True)   # first: its handler may still pull while it stops
        self._stop_dedup_writes()
        self._stop.set()
        with self._cv:
            booting = self._booting
        if booting is not None:
            _core._cancel_bootstrap(booting)   # the writer fence may otherwise wait its full time
        if self.monitor is not None:
            self.monitor.close()
            self.monitor = None
        if self._poller is not None:
            self._poller.join(2)
            self._poller = None
        if self._rpc is not None:
            self._rpc.stop(grace=1).wait()
            self._rpc = None
        if self._worker is not None and self._worker.is_alive():
            # Never release the directory lock while a restore could still start a writer.
            self._worker.join(None if self._checkpoints else self.cfg.cluster.bootstrap_timeout_sec + 30)
        with self._jobs_mu:
            self._running = False
            thread, self._thread = self._thread, None
        self._wake.set()
        if thread is not None:
            thread.join(2)
        if self._xlog is not None:
            self._xlog.close()
            self._xlog = None
        if self._greg is not None:
            self._greg.release_geometry()
            try:
                self._greg.unpublish_node(self._node_key())
            except Exception:  # noqa: BLE001
                pass
            self._greg.close()
        self._teardown_regions()
        if self._checkpoints is not None:
            self._checkpoints.close()
            self._checkpoints = None
        if self._kv_sock is not None:
            self._kv_sock.close(0)
            self._kv_sock = None
        if self._backend is not None:
            self._backend.close()
        self._backend = self._greg = None
        with self._cv:
            self._mode = MODE_CLOSED
            self._cv.notify_all()

    def _make_writeback_handler(self) -> Optional[WritebackHandler]:
        c = self.cfg
        if c.role == "prefill" and c.distributed and not c.index_only and c.background_evict_ratio > 0:
            return PeerWriteback()
        return None

    def _start_writeback(self) -> None:
        if self._wb_handler is None:
            return
        worker = _Worker(self._index, self._wb_handler, RadixClient._in_process(self))
        with self._cv:
            closed = self._wb_closed
            if not closed:
                self._wb = worker
        if closed:
            worker.stop()
        else:
            worker.start()

    def _stop_writeback(self, closing: bool = False) -> None:
        with self._cv:
            wb, self._wb = self._wb, None
            self._wb_closed |= closing
        if wb is not None:
            wb.stop()

    def _start_dedup_writes(self) -> None:
        with self._cv:
            index = self._index
            if index is None or self._xfer is None or self._dw is not None:
                return
            stop = threading.Event()
            t = threading.Thread(target=self._dedup_write_loop, args=(index, stop),
                                 name="radixshmem-dedup-write", daemon=True)
            self._dw = (t, stop, index)
        index.set_dedup_writer_active(True)
        t.start()

    def _stop_dedup_writes(self) -> None:
        with self._cv:
            dw, self._dw = self._dw, None
        if dw is not None:
            t, stop, index = dw
            stop.set()
            index.set_dedup_writer_active(False)
            t.join(10)

    def _dedup_write_loop(self, index, stop: threading.Event) -> None:
        """Runs the RDMA writes DedupPrefix handlers wait for (moves to the puller)."""
        while not stop.is_set():
            tickets: Dict[int, int] = {}
            try:
                batch = index.pop_dedup_writes(16, 200)
            except Exception as e:  # noqa: BLE001 - handlers fall back to dropping only
                print(f"radixshmem: dedup writes stopped: {type(e).__name__}: {e}", file=sys.stderr)
                index.set_dedup_writer_active(False)
                return
            for wid, rank, timeout_ms, local, remote in batch:
                items = [(rank, k, remote[k], local[k], XFER_WRITE) for k in range(len(local)) if local[k]]
                try:
                    tickets[self.submit(items, timeout_ms, adopt=False)] = wid
                except Exception:  # noqa: BLE001 - not issued: the handler keeps its copy
                    index.complete_dedup_write(wid, 1)
            while tickets:
                if stop.is_set():
                    for wid in tickets.values():
                        index.complete_dedup_write(wid, 2)
                    return
                r = self.wait_any(list(tickets), 1000)
                for t, replies in r["done"].items():
                    ok = all(rep[0] for rep in replies)
                    late = any(rep[3] == XFER_IN_FLIGHT for rep in replies)
                    index.complete_dedup_write(tickets.pop(t), 0 if ok else 2 if late else 1)
                for t in r["unknown"]:
                    index.complete_dedup_write(tickets.pop(t), 2)

    def _teardown_regions(self) -> None:
        """Drop the index, the SlotStore and the data-plane entry; the transfer
        engine and the etcd connection stay (they are the server's, not the
        geometry's)."""
        self._stop_writeback()
        self._stop_dedup_writes()
        with self._cv:
            index, store, dreg, xfer = self._index, self._store, self._dreg, self._xfer
            publisher, self._kv_events = self._kv_events, None
            self._index = self._iclient = self._store = self._xfer = self._dreg = None
            self._peers = {}
        if publisher is not None:
            publisher.close()
        if dreg is not None and index is not None:
            try:
                dreg.unpublish(index.node_name())
            except Exception:  # noqa: BLE001
                pass
        if xfer is not None:
            from radixshmem import _data

            self._zombies = [h for h in self._zombies if xfer.release(h) not in _RELEASED]
            self._orphans = {h: self._orphans[h] for h in self._zombies if h in self._orphans}
            if store is not None:
                # The next store registers anew; a stale range would split the segment peers open.
                rc = xfer.backend.unregister_memory(store.data_addr)
                if rc != _data.XFER_OK:
                    print(f"radixshmem: unregistering the old store failed rc={rc}", file=sys.stderr)
        if store is not None:
            from radixshmem import _data

            name, hp = store.name, self.cfg.hugepage_path
            del store
            _data.SlotStore.destroy(name, hp)
        if self._checkpoints and index is not None:
            _core._finish_persistence(index)
        del index

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def index(self):
        return self._index

    @property
    def writeback_handler(self) -> Optional[WritebackHandler]:
        return self._wb_handler

    @property
    def geometry(self) -> Optional[Dict[str, Any]]:
        """Planned geometry from ``configuring`` on; None while waiting."""
        return self._geometry

    @property
    def endpoint(self) -> str:
        return self.cfg.resolved_endpoint

    # ------------------------------------------------------------- control

    def describe(self) -> NodeInfo:
        with self._cv:
            idx, g, c = self._index, self._geometry, self.cfg
            return NodeInfo(
                mode=self._mode,
                data_plane=not c.index_only,
                persist_enabled=bool(c.persist_dir),
                index_name=idx.shm_name() if idx else (g["index_name"] if g else c.name),
                data_name=c.resolved_data_name,
                hugepage_path=c.hugepage_path,
                geometry=g,
                rank=idx.rank() if idx else -1,
                world_size=idx.world_size() if idx else 0,
                node_name=idx.node_name() if idx else c.cluster.node_name,
                segment=self._xfer.local_segment if self._xfer else "",
                data_bytes=c.data_bytes,
                last_error=self.last_error,
                swa_ratio=float(c.swa_ratio),
                mamba_ratio=float(c.mamba_ratio),
                role=c.role,
                index_id=f"{self._index_uuid}.{idx.reset_generation()}" if idx else "")

    def _node_record(self) -> Dict[str, Any]:
        info = self.describe()
        rec = {"node_name": self._node_key() if self.cfg.distributed else info.node_name,
               "role": info.role, "rank": info.rank, "mode": info.mode,
               "data_plane": info.data_plane, "endpoint": self.cfg.resolved_endpoint}
        if self.monitor is not None:
            rec["monitor"] = self.monitor.url
        return rec

    def _publish_node(self) -> None:
        if self._greg is None:
            return
        try:
            self._greg.publish_node(self._node_key(), self._node_record())
        except Exception as e:  # noqa: BLE001 - etcd hiccup; the next mode change rewrites it
            print(f"radixshmem: publishing nodes/{self._node_key()} failed: {e}", file=sys.stderr)

    def nodes(self) -> List[Dict[str, Any]]:
        """Every live server's record in this cluster (``nodes/`` in etcd),
        ranked nodes first in rank order; a standalone server only has its own."""
        if self._greg is None:
            return [self._node_record()]
        recs = self._greg.list_nodes()
        return sorted(recs, key=lambda r: (r.get("rank", -1) < 0, r.get("rank", -1), r.get("node_name", "")))

    def configure(self, geometry) -> NodeInfo:
        """Take a client's geometry: validate it, plan the pools, check it
        against the cluster's, and start the bring-up thread. Returns at once
        (``configuring``). A server that already has a geometry only compares:
        the same one is accepted again, a different one raises
        ``GeometryMismatch``. ValueError on a geometry that does not fit this
        server (wrong mode, unplannable budget)."""
        spec = _geometry.as_spec(geometry)
        with self._cv:
            self._cv.wait_for(lambda: self._mode != MODE_STARTING)
            if self._mode == MODE_CLOSED or self._stop.is_set():
                raise RuntimeError("server is closed")
            planned = _geometry.plan(spec, self.cfg)
            if self._mode in (MODE_CONFIGURING, MODE_READY):
                diffs = _geometry.diff_geometry(planned, self._geometry, counts=True)
                if diffs:
                    raise GeometryMismatch("server serves another geometry: " + "; ".join(diffs))
                return self.describe()
            if self._greg is not None:
                self._greg.hold_geometry(
                    _geometry.uniform_fields(planned), self._node_key(),
                    lambda published: _geometry.diff_geometry(planned, published, counts=False))
            self._geometry, self.last_error = planned, ""
            self._mode = MODE_CONFIGURING
            self._worker = threading.Thread(target=self._configure_thread, name="radixshmem-configure",
                                            daemon=True)
            self._worker.start()
            self._cv.notify_all()
            return self.describe()

    def _node_key(self) -> str:
        """This node's name under nodes/: the configured node_name, else the
        one the index derives from its published IP (node<ip>)."""
        c = self.cfg.cluster
        if c.node_name:
            return c.node_name
        return "node" + c.rpc_address

    def _configure_thread(self) -> None:
        try:
            self._bring_up()
            self._start_kv_events()
            with self._cv:
                self._mode = MODE_READY
                self._cv.notify_all()
            self._publish_node()
            self._start_writeback()
            self._start_dedup_writes()
        except Exception as e:  # noqa: BLE001 - reported through last_error, the server stays up
            self._teardown_regions()
            if self._greg is not None:
                self._greg.release_geometry()
            with self._cv:
                self.last_error = f"{type(e).__name__}: {e}"
                self._rejected = _geometry.uniform_fields(self._geometry)
                self._geometry = None
                self._mode = MODE_WAITING
                self._cv.notify_all()
            self._publish_node()

    def _follow_cluster(self) -> None:
        """Data-mode cluster node: adopt the geometry a peer published. A
        geometry this node rejected or failed on is not retried; a client's
        configure still is taken."""
        while not self._stop.wait(_POLL_S):
            with self._cv:
                if self._mode != MODE_WAITING:
                    continue
            try:
                rec = self._greg.geometry()
            except Exception:  # noqa: BLE001 - etcd hiccup, try again next round
                continue
            if rec is None:
                continue
            node, published = rec.get("node", "?"), rec["geometry"]
            if self._rejected is not None and not _geometry.diff_geometry(published, self._rejected,
                                                                          counts=False):
                continue
            try:
                self.configure(published)
            except Exception as e:  # noqa: BLE001 - a client's configure may still succeed
                with self._cv:
                    self.last_error = f"cluster geometry from {node} rejected: {e}"
                    self._rejected = published

    def wait_ready(self, timeout_s: float) -> NodeInfo:
        """Block until ``ready``. TimeoutError when the server is still
        waiting for a geometry or configuring after ``timeout_s``;
        RuntimeError when it is waiting after a failed configuration (the
        error is ``last_error``; a new configure clears it) or closed."""
        with self._cv:
            settled = lambda: (self._mode in (MODE_READY, MODE_CLOSED)  # noqa: E731
                               or (self._mode == MODE_WAITING and bool(self.last_error)))
            if not self._cv.wait_for(settled, timeout_s):
                raise TimeoutError(f"server still {self._mode} after {timeout_s:.0f}s")
            if self._mode == MODE_READY:
                return self.describe()
            if self._mode == MODE_WAITING:
                raise RuntimeError(f"configuration failed: {self.last_error}")
            raise RuntimeError("server is closed")

    def stats(self) -> Dict[str, Any]:
        idx = self._index
        with self._jobs_mu:
            out = {"mode": self._mode, "transfers": self.transfers,
                   "transfer_failures": self.transfer_failures, "transfer_bytes": self.transfer_bytes,
                   "pending_jobs": len(self._jobs), "queued_jobs": len(self._queue),
                   "zombies": len(self._zombies)}
        wb = self._wb
        if idx is not None and self._wb_handler is not None:
            out["writeback"] = {**self._wb_handler.stats(), **idx.writeback_stats(),
                                "failed": wb.failed if wb else 0}
        if idx is not None:
            if self._checkpoints:
                out["persist"] = _core._persist_stats(idx)
            out.update(rank=idx.rank(), world_size=idx.world_size(),
                       total_radix_nodes=idx.total_radix_nodes(), total_blocks=idx.total_blocks(),
                       data_pool_utilization=idx.data_pool_utilization(),
                       mempool_total=idx.mempool_total(), mempool_used=idx.mempool_used(),
                       insert_success=idx.insert_success_count(),
                       insert_errors=idx.insert_error_node_pool_count()
                       + idx.insert_error_data_pool_count() + idx.insert_error_ht_pool_count(),
                       **idx.peer_fault_counts())
            pools = {"full": (idx.mempool_used(), idx.mempool_total()),
                     "swa": (idx.swa_mempool_total() - idx.swa_mempool_free(), idx.swa_mempool_total()),
                     "mamba": (idx.mamba_mempool_total() - idx.mamba_mempool_free(), idx.mamba_mempool_total())}
            out["pools"] = {k: [int(u), int(n)] for k, (u, n) in pools.items() if n > 0}   # [used, total]
            # Reservations this node keeps for others, and the ones of its zombie writes on others.
            out["leases"] = {**idx.lease_stats(), "zombie_writes": len(self._leased), "renews": self.lease_renews,
                             "renew_failures": self.lease_renew_failures, "returns": self.lease_returns,
                             "return_failures": self.lease_return_failures}
        return out

    # ------------------------------------------------------------ bring-up

    def _core_config(self, shm, g) -> "_core.RadixServerConfig":
        cc = _core.RadixServerConfig()
        cc.name, cc.shm = self.cfg.name, shm
        if self._checkpoints:
            cc.persist_fence_wait_s = self.cfg.persist_fence_wait_s
        cc.register_chunk_tokens = int(g["register_chunk_tokens"])
        cc.writeback_enabled = self._wb_handler is not None
        cc.writeback_max_held_ratio = float(self.cfg.writeback_max_held_ratio)
        for k in _CLUSTER_FIELDS:
            setattr(cc, k, getattr(self.cfg.cluster, k))
        return cc

    def _bring_up(self) -> None:
        c, g = self.cfg, self._geometry
        shm = _geometry.shm_config(g, background_evict_ratio=c.background_evict_ratio,
                                   data_pool_ratio=c.data_pool_ratio,
                                   kvevent_ring_capacity=(
                                       _KV_EVENTS_RING if c.kv_events_endpoint else 0))
        shm.evict_policy = {"lru": EvictPolicy.LRU}[c.evict_policy]
        shm.max_nodes = shm.effective_max_nodes()
        cc = self._core_config(shm, g)
        index_uuid = uuid.uuid4().hex
        index = self._checkpoints.index(cc, g, index_uuid) if self._checkpoints else _core.RadixServer(cc)
        if self._checkpoints:
            with self._cv:   # close() sets _stop before it reads _booting
                if self._stop.is_set():
                    raise RuntimeError("server is closing")
                self._booting = index
        try:
            ok = index.bootstrap()
        finally:
            with self._cv:
                self._booting = None
        if not ok:
            raise RuntimeError("index bootstrap failed")
        try:
            iclient = _core.RadixClient(index)
            g["index_name"] = index.shm_name()      # a cluster node's name carries "_<node_name>"
            store = None
            if not c.index_only:
                from radixshmem import _data

                _data.SlotStore.destroy(g["data_name"], g["hugepage_path"])
                store = _data.SlotStore.create(_geometry.store_config(g, prefault=c.prefault))
                _geometry.check_attached(g, iclient, store)
            else:
                _geometry.check_attached(g, iclient, None)
            with self._cv:
                self._index, self._iclient, self._store = index, iclient, store
                self._index_uuid = index_uuid
        except BaseException:
            # The traceback keeps index alive past the return to waiting. Its destructor
            # must not checkpoint or unlink while a retry bootstraps the same name.
            if self._checkpoints:
                _core._finish_persistence(index)
            raise
        if store is not None and index.is_distributed():
            self._data_plane_up(index, store)

    def _start_kv_events(self) -> None:
        c, g, index = self.cfg, self._geometry, self._index
        if not c.kv_events_endpoint:
            return
        from radixshmem.kv_events import KvEventPublisher

        publisher = KvEventPublisher(
            self._iclient, self._kv_sock, incarnation=self._index_uuid, cluster_id=c.cluster.cluster_id,
            node=max(index.rank(), 0), node_name=index.node_name() or c.cluster.node_name,
            hash_scheme=_geometry.hash_scheme(g), block_size=int(g["block_size"]))
        with self._cv:
            self._kv_events = publisher

    def _data_plane_up(self, index, store) -> None:
        from radixshmem import _data

        c = self.cfg
        xfer = _data.SlotTransfer(store, self._backend)
        rc = xfer.register_store()   # the backend places the pool on its own NUMA node
        if rc != _data.XFER_OK:
            raise RuntimeError(f"register_store failed rc={rc}")
        dreg = _data.DataPlaneRegistry(c.cluster.registry, c.cluster.cluster_id)
        entry = _data.make_data_plane_entry(store.layout(), xfer.local_segment)
        ok, who, why = dreg.validate_uniform(entry)
        if not ok:
            raise RuntimeError(f"data plane of {who} is incompatible: {why}")
        dreg.publish(index.node_name(), entry, index.lease_id())
        with self._cv:
            self._xfer, self._dreg = xfer, dreg

    # ---------------------------------------------------------------- jobs

    def submit(self, items: Sequence[TransferItem], timeout_ms: int, adopt: bool = True) -> int:
        """Queue a job. With ``adopt``, an item answered XFER_IN_FLIGHT leaves its
        destination slots to the server, which recycles them once the engine
        releases the batch; without it the caller keeps them."""
        if self._mode != MODE_READY:
            raise DataPlaneUnavailable(f"server is {self._mode}")
        if self._store is None:
            raise DataPlaneUnavailable("index-only server has no data plane")
        if self._xfer is None:
            raise DataPlaneUnavailable("standalone server has no peers")
        job = _Job([_parse_item(it) for it in items], time.monotonic() + timeout_ms / 1000)
        job.adopt = adopt
        job.leases = [_item_lease(it) for it in items]
        for i, (rank, _, _, _, _) in enumerate(job.items):
            try:
                job.segs.append(self._peer(rank, _item_instance(items[i])))
            except Exception as e:  # noqa: BLE001
                job.segs.append(None)
                job.replies[i] = (False, 0, 0, str(e))
                job.left -= 1
        with self._jobs_mu:
            if self._stop.is_set():   # close() has stopped, or is stopping, the transfer loop
                raise DataPlaneUnavailable("server is closing")
            if len(self._jobs) >= self.cfg.max_pending_jobs:
                raise ServerBusy(f"{len(self._jobs)} jobs pending")
            job.ticket = self._next_ticket
            self._next_ticket += 1
            self._jobs[job.ticket] = job
            if job.left == 0:
                self._mark_done(job)
            else:
                self._queue.append(job)
            if self._thread is None:
                self._running = True
                self._thread = threading.Thread(target=self._transfer_loop, name="radixshmem-transfer",
                                                daemon=True)
                self._thread.start()
        self._wake.set()
        return job.ticket

    def wait_any(self, tickets: Sequence[int], timeout_ms: int) -> Dict[str, Any]:
        ev = threading.Event()
        with self._jobs_mu:
            jobs = {int(t): self._jobs.get(int(t)) for t in tickets}
            unknown = [t for t, j in jobs.items() if j is None]
            wait = not unknown and not any(j.done for j in jobs.values())
            if wait:
                for j in jobs.values():
                    j.waiters.append(ev)
        if wait:
            ev.wait(min(int(timeout_ms), 5000) / 1000)
        done = {}
        with self._jobs_mu:
            for t, j in jobs.items():
                if j is None:
                    continue
                if j.done:
                    done[t] = j.replies
                    del self._jobs[t]
                elif ev in j.waiters:
                    j.waiters.remove(ev)
        return {"done": done, "unknown": unknown}

    def _mark_done(self, job: _Job) -> None:
        job.done, job.done_at = True, time.monotonic()
        for ev in job.waiters:
            ev.set()
        job.waiters.clear()

    def _resolve(self, job: _Job, i: int, reply: TransferReply) -> None:
        with self._jobs_mu:
            job.replies[i] = reply
            job.left -= 1
            self.transfers += 1
            self.transfer_failures += not reply[0]
            self.transfer_bytes += reply[1]
            if job.left == 0:
                self._mark_done(job)

    def _transfer_loop(self) -> None:
        from radixshmem import _data

        c = self.cfg
        xlog = self._xlog
        clock = time.perf_counter_ns
        inflight: List[tuple] = []
        last_gc = time.monotonic()
        while self._running:
            while len(inflight) < c.max_inflight:
                with self._jobs_mu:
                    job = self._queue.popleft() if self._queue else None
                if job is None:
                    break
                expired = time.monotonic() >= job.deadline
                for i, (rank, kind, remote, local, op) in enumerate(job.items):
                    if job.replies[i] is not None:
                        continue
                    if expired:
                        self._resolve(job, i, (False, 0, 0, "deadline passed before the transfer was issued"))
                        continue
                    issued = clock() if xlog is not None else 0
                    try:
                        if op == XFER_WRITE:
                            h, nd = self._xfer.write(job.segs[i], local, remote, kind=ComponentType(kind))
                        else:
                            h, nd = self._xfer.read(job.segs[i], remote, local, kind=ComponentType(kind))
                    except Exception as e:  # noqa: BLE001
                        h, nd = _data.INVALID_BATCH, str(e)
                    if h == _data.INVALID_BATCH:
                        self._peers.pop(rank, None)
                        self._resolve(job, i, (False, 0, 0, nd if isinstance(nd, str) else
                                               "write rejected" if op == XFER_WRITE else "read rejected"))
                    else:
                        inflight.append((job, i, h, nd, issued, len(inflight)))
            progressed, now, still = False, time.monotonic(), []
            for job, i, h, nd, issued, ahead in inflight:
                st, done = self._xfer.poll(h)
                if st == _data.XferState.PENDING and now < job.deadline:
                    still.append((job, i, h, nd, issued, ahead))
                    continue
                if xlog is not None and done:
                    rank, kind, _, local, op = job.items[i]
                    xlog.add((job.submitted_ns, issued, clock(), rank, kind, len(local), int(nd), int(done),
                              "" if st == _data.XferState.COMPLETED else
                              ("TIMEOUT" if st == _data.XferState.PENDING else st.name), ahead, op))
                if st == _data.XferState.PENDING:
                    st = _data.XferState.TIMEOUT
                ok = st == _data.XferState.COMPLETED
                busy = self._xfer.release(h) not in _RELEASED
                if busy:
                    self._zombies.append(h)
                    if job.adopt and not ok:
                        self._orphan(h, job.items[i], job.leases[i])
                if not ok:
                    self._peers.pop(job.items[i][0], None)
                err = "" if ok else XFER_IN_FLIGHT if busy else str(st)
                self._resolve(job, i, (ok, int(done), int(nd), err))
                progressed = True
            inflight = still
            if now - last_gc > 1.0:
                last_gc = now
                self._reap()
                with self._jobs_mu:
                    for t in [t for t, j in self._jobs.items()
                              if j.done and now - j.done_at > c.job_ttl_s]:
                        del self._jobs[t]
            if inflight:
                time.sleep(0 if progressed else 0.00005)
            else:
                self._wake.wait(0.1)
                self._wake.clear()

    def _keep_leases(self) -> None:
        """Renews the targets' reservations of zombie writes ten times a lease (the cluster runs
        one RADIXSHMEM_ALLOC_LEASE_MS) and returns their slots once the zombie is released."""
        S = _core.RemoteStatus
        gone = (S.BAD_TARGET, S.STALE_TARGET)
        while not self._stop.wait(max(_core.alloc_lease_ms() / 10000, 0.05)):
            with self._lease_mu:
                ic_now = self._iclient
                for h in [h for h, w in self._leased.items() if w[0] is not ic_now]:
                    del self._leased[h]   # the index it came through is gone; the target reclaims them
                held = list(self._leased.items())
                returns, self._returns = [w for w in self._returns if w[0] is ic_now], []
            by_rank: Dict[int, List[Tuple[int, int]]] = {}
            for h, (_, rank, lease, _, _) in held:
                by_rank.setdefault(rank, []).append((h, lease))
            for rank, hl in by_rank.items():
                try:
                    st, renewed = ic_now.remote_renew(rank, [lease for _, lease in hl])
                except Exception:  # noqa: BLE001 - retried next round
                    st, renewed = S.INTERNAL, 0
                self.lease_renews += 1
                if st != S.OK:
                    self.lease_renew_failures += 1
                if st in gone or (st == S.OK and renewed == 0):
                    with self._lease_mu:
                        for h, _ in hl:
                            self._leased.pop(h, None)
            keep, now = [], time.monotonic()
            for w in returns:
                ic, rank, lease, kind, slots, until = w
                try:
                    st = ic.remote_recycle(rank, np.asarray(slots, dtype=np.int32), ComponentType(kind), lease)
                except Exception:  # noqa: BLE001
                    st = S.INTERNAL
                if st == S.OK:
                    self.lease_returns += 1
                else:
                    self.lease_return_failures += 1
                if st not in gone and st not in (S.OK, S.BAD_REQUEST) and now < until:
                    keep.append(w)
            with self._lease_mu:
                self._returns.extend(keep)

    def _peer(self, rank: int, instance: int = 0) -> str:
        """The data segment of `rank`'s current run. With `instance` (the run whose slots the item
        names) a restart since the segment was cached opens the new one, and a run other than the
        current one fails the item; without it a cached segment of an earlier run fails the item,
        since its slots may be the earlier run's."""
        from radixshmem import _data

        with self._cv:
            cur = int(self._iclient.peer_instance(rank)) if self._iclient is not None else 0
            cached = self._peers.get(rank)
            if instance and instance != cur:
                raise LookupError(f"rank {rank} restarted or left after the query")
            if cached and cached[1] == cur:
                return cached[0]
            if cached and not instance:
                self._peers.pop(rank, None)
                raise LookupError(f"rank {rank} restarted or left since its segment was opened")
            if rank == self._index.rank():
                raise ValueError("peer rank is this node")
            node = self._dreg.node_of_rank(rank)
            if not node:
                raise LookupError(f"rank {rank} is not in the cluster")
            e = self._dreg.lookup(node, 0)
            if e is None:
                raise LookupError(f"{node} publishes no data plane")
            if cached and cached[0] != e.segment:
                self._xfer.detach_peer(cached[0])   # busy while a zombie still reads it; stays open then
            rc, _ = self._xfer.attach_peer(e.segment, e.layout())
            if rc != _data.XFER_OK:
                raise RuntimeError(f"attach_peer({e.segment}) rc={rc}")
            self._peers[rank] = (e.segment, cur)
            return e.segment

    def _orphan(self, h: int, item: tuple, lease: int = 0) -> None:
        """A pull's local slots go back once the batch is released. A push's slots are the
        target's: with a lease they stay reserved while this server renews it and go back
        once released; without one the target keeps them."""
        rank, kind, remote, local, op = item
        if self._index is None:
            return
        if op == XFER_READ:
            self._orphans[h] = (self._iclient, self._index.reset_generation(), kind, local)
        elif lease:
            with self._lease_mu:
                self._leased[h] = (self._iclient, rank, lease, kind, remote)
                if self._keeper is None:
                    self._keeper = threading.Thread(target=self._keep_leases, name="radixshmem-leases",
                                                    daemon=True)
                    self._keeper.start()

    def _reap(self) -> None:
        xfer = self._xfer
        if xfer is None:
            return
        held = []
        for h in self._zombies:
            if xfer.release(h) not in _RELEASED:
                held.append(h)
                continue
            with self._lease_mu:
                w = self._leased.pop(h, None)
                if w is not None:
                    self._returns.append(w + (time.monotonic() + _core.alloc_lease_ms() / 1000,))
            orphan = self._orphans.pop(h, None)
            if orphan is None:
                continue
            ic, gen, kind, slots = orphan
            if ic is self._iclient and ic is not None:   # else the pool they came from is gone
                ic.recycle_slots_if(gen, np.asarray(slots, dtype=np.int32), ComponentType(kind))
        self._zombies = held
