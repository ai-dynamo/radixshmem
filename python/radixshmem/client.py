# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RadixClient: index maintenance plus ``pull_async`` and ``push_async``, the
calls that also move bytes. It attaches the index (and, in data mode, the
SlotStore) its RadixServer published; the server runs the transfers, this side
stages the slots they land in, submits, and publishes the result once the
server reports completion.

A client can be built before its server is ready. ``RadixClient(name,
geometry)`` hands the server the geometry (the Configure RPC) and returns at
once; ``status()`` asks the server where it stands without waiting;
``wait_ready()`` is the one call that blocks. The index and the SlotStore are
attached on the first index or data call, which raises ``ServerNotReady``
while the server is still waiting or configuring."""

from __future__ import annotations

import collections
import concurrent.futures
import copy
import os
import sys
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from radixshmem import _core, _geometry, rpc
from radixshmem._core import COMPONENT_MASK_FULL, ComponentType
from radixshmem.rpc import DataPlaneUnavailable, ResetBusy, ServerNotReady, ServerUnreachable

FULL, SWA, MAMBA = ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA

# Server lifecycle. Whether there is a data plane is NodeInfo.data_plane.
MODE_STARTING = "starting"          # start() has not finished its preflight
MODE_WAITING = "waiting"            # up, no geometry yet: a client's configure or a peer's publish
MODE_CONFIGURING = "configuring"    # geometry accepted, regions being created / cluster joining
MODE_READY = "ready"
MODE_CLOSED = "closed"

_ATTACH_TIMEOUT_MS = 30000          # a ready server's SlotStore is complete; attach never spins long

# (peer_rank, kind, remote_slots, local_slots[, op]) -> (ok, bytes, descriptors, error).
# op is XFER_READ ("r", the default: peer -> local) or XFER_WRITE ("w": local -> peer).
TransferItem = Union[Tuple[int, int, List[int], List[int]], Tuple[int, int, List[int], List[int], str]]
XFER_READ, XFER_WRITE = "r", "w"
XFER_IN_FLIGHT = "in flight"
CLIENT_CLOSED = "client closed"
PUSH_SETTLE_THREADS = 16
DEDUP_QUEUE = 1024
DEDUP_LANDING = (256, 512, 64)   # slots per pool a dedup source may move into
TransferReply = Tuple[bool, int, int, str]


@dataclass
class NodeInfo:
    mode: str
    data_plane: bool = False
    index_name: str = ""
    data_name: str = ""
    hugepage_path: str = ""
    geometry: Optional[Dict[str, Any]] = None
    rank: int = -1
    world_size: int = 0
    node_name: str = ""
    segment: str = ""
    data_bytes: int = 0
    last_error: str = ""            # why the last configuration failed; "" when none did
    swa_ratio: float = 0.0
    mamba_ratio: float = 0.0
    role: str = "prefill"           # PD disaggregation role: "prefill" | "decode"
    # New whenever the index starts over (new region, reconfiguration, reset); "" before it is up.
    index_id: str = ""


_NODE_INFO_FIELDS = frozenset(NodeInfo.__dataclass_fields__)


def _node_info(reply: Dict[str, Any]) -> NodeInfo:
    # Ignore fields of a newer server; the region version check decides compatibility.
    return NodeInfo(**{k: v for k, v in reply.items() if k in _NODE_INFO_FIELDS})


@dataclass
class PullResult:
    """Everything in [0, common_hit) is in the local SlotStore when this exists.
    ``finalize()`` drops the local pin taken with ``lock=True`` (no-op otherwise)."""

    common_hit: int
    full_slots: np.ndarray
    swa_start: int
    swa_slots: np.ndarray
    mamba_slot: int
    remote_blocks: int
    remote_bytes: int
    source_rank: int
    finalize: Callable[[], None]


class PullJob:
    """Handle of one pull_async(). ``wait()`` blocks until the job completed and
    returns its PullResult; a failed or refused transfer completes the job with
    the local hit, it never raises."""

    def __init__(self, job_id: int, client: "RadixClient"):
        self.job_id = job_id
        self._client = client
        self._f: concurrent.futures.Future = concurrent.futures.Future()
        self._q = None
        self._hashes: np.ndarray = np.empty(0, dtype=np.uint64)
        self._mask = 0
        self._lock = True
        self._hit = 0
        self._items: List[TransferItem] = []
        self._staged: Dict[ComponentType, Tuple[int, np.ndarray]] = {}
        self._src = -1
        self._ticket = -1
        self._gen: Optional[int] = None   # the index's reset_generation before the query and staging
        self._cancelled = False
        # Known when pull_async() returns: blocks the local tree already held, and
        # that plus the remote run being pulled (equal when nothing is pulled).
        self.local_hit = 0
        self.planned_hit = 0

    def done(self) -> bool:
        return self._f.done()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def wait(self, timeout: Optional[float] = None) -> PullResult:
        if self._cancelled:
            raise RuntimeError(f"job {self.job_id} was cancelled")
        try:
            r = self._f.result(timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"job {self.job_id} still running") from None
        self._client._jobs.pop(self.job_id, None)
        return r

    def cancel(self) -> None:
        """Give up on the result: the job leaves the client's table now. A
        transfer still in flight finishes in the background (the RDMA READ into
        the staged slots cannot be aborted), its blocks are published as usual,
        and no pin is left behind. ``wait()`` afterwards raises."""
        self._client.cancel(self)


@dataclass
class PushResult:
    """The target holds [0, common_hit), ``remote_hit`` of it from before;
    ``complete``: everything given was published there."""

    common_hit: int
    remote_hit: int
    remote_blocks: int
    remote_bytes: int
    complete: bool


class PushJob:
    """Handle of one push_async(); ``wait()`` returns its PushResult and never raises."""

    def __init__(self, job_id: int, client: "RadixClient", rank: int, hashes: np.ndarray):
        self.job_id = job_id
        self._client = client
        self._f: concurrent.futures.Future = concurrent.futures.Future()
        self._rank = rank
        self._hashes = hashes
        self._index = None
        self._store = None
        self._q = None                  # remote_query(lock=True): the target's pin on its hit
        self._hit = 0
        self._want: List[ComponentType] = []
        self._items: List[TransferItem] = []
        self._reserved: Dict[ComponentType, np.ndarray] = {}
        self._parts: Dict[ComponentType, List[Tuple[int, int]]] = {}
        self._valid: Optional[Callable[[], bool]] = None
        self._ticket = -1
        self._gen: Optional[int] = None
        self.no_space = False

    def done(self) -> bool:
        return self._f.done()

    def wait(self, timeout: Optional[float] = None) -> PushResult:
        try:
            r = self._f.result(timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"job {self.job_id} still running") from None
        self._client._jobs.pop(self.job_id, None)
        return r


def _empty() -> np.ndarray:
    return np.empty(0, dtype=np.int32)


class _Rpc:
    def __init__(self, endpoint: str):
        self._stub = rpc.Stub(endpoint)

    def describe(self) -> NodeInfo:
        return _node_info(self._stub.call("Describe", timeout=30))

    def wait_ready(self, timeout_s) -> NodeInfo:
        return _node_info(self._stub.call("WaitReady", {"timeout_ms": int(timeout_s * 1000)},
                                          timeout=timeout_s + 5))

    def configure(self, spec: Dict[str, Any]) -> NodeInfo:
        return _node_info(self._stub.call("Configure", {"geometry": spec}, timeout=30))

    def nodes(self) -> List[Dict[str, Any]]:
        return self._stub.call("Nodes", timeout=30)["nodes"]

    def submit(self, items, timeout_ms, generation=None) -> int:
        req = {"items": [[int(it[0]), int(it[1]), [int(x) for x in it[2]], [int(x) for x in it[3]],
                          *it[4:5]] for it in items], "timeout_ms": int(timeout_ms)}
        if generation is not None:
            req["generation"] = int(generation)
        return int(self._stub.call("Submit", req, timeout=30)["ticket"])

    def reset(self, force: bool = False) -> int:
        return int(self._stub.call("Reset", {"force": bool(force)}, timeout=60)["generation"])

    def wait_any(self, tickets, timeout_ms) -> Dict[str, Any]:
        r = self._stub.call("WaitAny", {"tickets": list(tickets), "timeout_ms": int(timeout_ms)},
                            timeout=timeout_ms / 1000 + 5)
        return {"done": {int(t): [tuple(x) for x in v] for t, v in r["done"].items()},
                "unknown": [int(t) for t in r["unknown"]]}

    def close(self) -> None:
        self._stub.close()


def _copied(info: NodeInfo) -> NodeInfo:
    return replace(info, geometry=copy.deepcopy(info.geometry))


class _LocalTransport:
    """``_Rpc`` without gRPC, for a client inside the server's process; the
    NodeInfo it returns does not share the server's geometry dict."""

    def __init__(self, server):
        self._s = server

    def describe(self) -> NodeInfo:
        return _copied(self._s.describe())

    def wait_ready(self, timeout_s) -> NodeInfo:
        return _copied(self._s.wait_ready(timeout_s))

    def configure(self, spec: Dict[str, Any]) -> NodeInfo:
        return _copied(self._s.configure(spec))

    def nodes(self) -> List[Dict[str, Any]]:
        return self._s.nodes()

    def submit(self, items, timeout_ms, generation=None) -> int:
        return self._s.submit(items, int(timeout_ms), generation)

    def reset(self, force: bool = False) -> int:
        return self._s.reset_index(force)

    def wait_any(self, tickets, timeout_ms) -> Dict[str, Any]:
        r = self._s.wait_any([int(t) for t in tickets], int(timeout_ms))
        return {"done": {int(t): [tuple(x) for x in v] for t, v in r["done"].items()},
                "unknown": [int(t) for t in r["unknown"]]}

    def close(self) -> None:
        pass


class RadixClient:
    """``RadixClient(name)`` connects to the server started as ``--name <name>``
    on this node (socket ``unix:///dev/shm/<name>.sock``; ``endpoint`` overrides
    it for TCP or another path). The server need not be ready: the constructor
    only talks gRPC and returns at once. With ``geometry`` (a ``Geometry`` or
    its dict) it hands the server the geometry first (idempotent; a different
    one raises ``GeometryMismatch``, one this server cannot take
    ``ValueError``). ``status()`` refreshes ``info`` without waiting,
    ``wait_ready(timeout_s)`` blocks until the server is ready, ``configure()``
    sends a geometry later. The index and, when the server has a data plane,
    the SlotStore are attached on the first index or data call; before the
    server is ready that call raises ``ServerNotReady``.

    ``geometry`` is what the server published; callers compare their own page
    size and bytes against it. Index methods (query, insert, allocate_slots,
    recycle_slots, flush, reset, check_health, stats) are those of the
    underlying index client. ``max_outstanding`` bounds the jobs in flight;
    ``pull_async`` and ``push_async`` block while it is reached.

    ``local_read_only=True`` is the light form for processes that only read: it
    attaches the index and the SlotStore, never joins the cluster (no etcd,
    RDMA or RHT plane) and does not start a completer thread. ``query()`` is
    always local, ``is_distributed()`` is False, and ``pull_async`` /
    ``push_async`` / ``insert`` / ``allocate_slots`` / ``recycle_slots`` /
    ``reset`` raise ``RuntimeError``;
    ``info`` still carries the server's rank and world size."""

    def __init__(self, name: str, geometry=None, *, endpoint: Optional[str] = None,
                 max_outstanding: int = 1024, local_read_only: bool = False):
        self._init(name, _Rpc(endpoint or rpc.endpoint_for(name)), max_outstanding, local_read_only)
        try:
            self.info = (self._t.configure(_geometry.as_spec(geometry)) if geometry is not None
                         else self._t.describe())
        except Exception:
            self._t.close()
            raise

    @classmethod
    def _in_process(cls, server, max_outstanding: int = 1024) -> "RadixClient":
        self = cls.__new__(cls)
        self._init(server.cfg.name, _LocalTransport(server), max_outstanding, False)
        self.info = self._t.describe()
        self._index, self._store = server._iclient, server._store
        return self

    def _init(self, name: str, transport, max_outstanding: int, local_read_only: bool) -> None:
        self.name = name
        self.local_read_only = local_read_only
        self._index = None
        self._store = None
        self._attach_mu = threading.Lock()
        self._t = transport
        self.transfer_failures = 0
        self.staging_shortfalls = 0
        self.promotion_shortfalls = 0
        self.saturated = 0
        self.dedup_sent = self.dedup_freed = self.dedup_failed = self.dedup_dropped = 0
        self._mu = threading.Lock()
        self._jobs: Dict[int, Union[PullJob, PushJob]] = {}
        self._pending: Dict[int, Union[PullJob, PushJob]] = {}
        self._next_id = 1
        self._slots = threading.Semaphore(max_outstanding)
        self._work = threading.Event()
        self._completer: Optional[threading.Thread] = None
        self._settlers: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._auto_dedup = os.environ.get("RADIXSHMEM_DISABLE_AUTO_DEDUP", "0") != "1"
        self._dedup_move = os.environ.get("RADIXSHMEM_DISABLE_DEDUP_TAIL_BRANCH_MIGRATION", "0") != "1"
        self._dedup_caps = (int(os.environ.get("RADIXSHMEM_DEDUP_TAIL_BLOCKS", "256")),
                            int(os.environ.get("RADIXSHMEM_DEDUP_BRANCH_BLOCKS", "16")))
        self._dedup_cv = threading.Condition()
        self._dedups: Deque[Tuple[int, np.ndarray]] = collections.deque()
        self._deduper: Optional[threading.Thread] = None
        self._closed = False

    # ------------------------------------------------------------- control

    def status(self) -> NodeInfo:
        """The server's state now: one RPC, no waiting. Refreshes ``info``."""
        self.info = self._t.describe()
        return self.info

    def configure(self, geometry) -> NodeInfo:
        """Hand the server a geometry; returns as soon as it is validated and
        planned (``mode`` configuring, or ready when it already served it)."""
        self.info = self._t.configure(_geometry.as_spec(geometry))
        return self.info

    def wait_ready(self, timeout_s: float = 300.0) -> NodeInfo:
        """Block until the server is ready. ``TimeoutError`` while it is still
        waiting for a geometry or configuring, ``RuntimeError`` (with the
        server's ``last_error``) when its configuration failed."""
        self.info = self._t.wait_ready(timeout_s)
        return self.info

    def nodes(self) -> List[Dict[str, Any]]:
        """Every live server of the cluster as the server reads them from etcd:
        dicts with node_name, role, rank (-1 before the rendezvous), mode,
        data_plane, endpoint; ranked nodes first in rank order. A standalone
        server returns only itself. Works in any server mode."""
        return self._t.nodes()

    def _attach(self):
        """The index client, attached on first use once the server is ready."""
        index = self._index
        if index is not None:
            return index
        with self._attach_mu:
            if self._index is not None:
                return self._index
            if self._closed:
                raise RuntimeError("client is closed")
            info = self.info if self.info.mode == MODE_READY else self.status()
            if info.mode != MODE_READY:
                raise ServerNotReady(info.mode, info.last_error)
            index = _core.RadixClient(info.index_name, local_read_only=self.local_read_only)
            store = None
            if info.data_plane:
                from radixshmem import _data

                store = _data.SlotStore.attach(info.data_name, info.hugepage_path, _ATTACH_TIMEOUT_MS)
            _geometry.check_attached(info.geometry, index, store)
            self._store, self._index = store, index
            return index

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._attach(), name)

    def reset(self, force: bool = False) -> None:
        """Clear this node's index through its server, which keeps the local slots an issued
        read may still write until the read ends. Raises ResetBusy while other nodes may write
        into slots granted to them, unless `force`. When nothing answers at the server's endpoint,
        reset the index directly, without the in-flight protection."""
        if self.local_read_only:
            raise RuntimeError("local_read_only client: reset() writes the index")
        try:
            self._t.reset(force)
        except ServerUnreachable as e:
            print(f"radixshmem: {e}; resetting the index without the server", file=sys.stderr)
            if not self._attach().reset(None, force):
                raise ResetBusy.of(*self._attach().write_grants()) from None

    @property
    def index(self):
        return self._attach()

    @property
    def geometry(self) -> Optional[Dict[str, Any]]:
        return self.info.geometry

    @property
    def store(self):
        self._attach()
        if self._store is None:
            raise DataPlaneUnavailable("index-only server: no SlotStore to read")
        return self._store

    def slot_view(self, slot: int, kind: ComponentType = FULL):
        return self.store.slot_view(int(slot), kind)

    def close(self) -> None:
        self._closed = True
        self._work.set()
        if self._completer is not None:
            self._completer.join(2)
        with self._mu:
            settlers = self._settlers
            pushes = {t: j for t, j in self._pending.items() if isinstance(j, PushJob)}
            for t in pushes:
                del self._pending[t]
                self._slots.release()
        if settlers is not None:
            settlers.shutdown(wait=False)
        if pushes:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(pushes), 32)) as pool:
                list(pool.map(lambda job: job._q.finalize(), pushes.values()))
        for job in pushes.values():
            job._f.set_result(PushResult(job._hit, job._hit, 0, 0, False))
        if settlers is not None:
            settlers.shutdown(wait=True)
        with self._dedup_cv:
            self._dedups.clear()
            self._dedup_cv.notify_all()
        if self._deduper is not None:
            self._deduper.join()
        self._store = None
        self._index = None
        self._t.close()

    # ----------------------------------------------- pull_async / push_async

    def pull_async(self, hashes, mask: int = COMPONENT_MASK_FULL, *, lock: bool = True,
                   timeout_ms: int = 30000, block: bool = True) -> PullJob:
        """query, stage local slots for every remote piece, hand the transfer to
        the server and return; the completer publishes the blocks when the
        server reports them and completes the job with local slots for
        [0, common_hit). With ``block=False`` a client at ``max_outstanding``
        does not wait: the job completes at once with the local hit."""
        if self.local_read_only:
            raise RuntimeError("local_read_only client: pull_async needs the cluster plane; "
                               "use query() for the local hit")
        self.store
        with self._mu:
            job = PullJob(self._next_id, self)
            self._next_id += 1
            self._jobs[job.job_id] = job
        job._hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
        job._mask, job._lock = mask, lock
        job._gen = int(self._index.reset_generation())
        job._q = q = self._index.query(job._hashes, mask=mask, local_only=False, lock=True,
                                       update_meta=True)
        job._hit = self._stage(job, int(q.common_hit) if int(q.status) == 0 else 0)
        job.planned_hit = job._hit
        if not job._items:
            self._complete(job, [])
        else:
            self._submit(job, timeout_ms, block)
        return job

    def push_async(self, rank: int, hashes, full_slots, swa=(), mamba=(), *,
                   valid: Optional[Callable[[], bool]] = None, timeout_ms: int = 30000,
                   block: bool = True) -> PushJob:
        """Reverse of ``pull_async``: write a path from local slots to peer
        ``rank`` and publish it there. ``swa``: ``(end, slots)`` runs of SWA
        cells covering ``[end - len(slots), end)``; ``mamba``: ``(end, slot)``
        checkpoints; every ``end`` is at most ``len(hashes)``. The target's
        hit stays pinned while the rest is written; ``valid``, if given, is
        checked after the write and False publishes nothing. Keep the local
        slots until the job is done."""
        if self.local_read_only:
            raise RuntimeError("local_read_only client: push_async needs the cluster plane")
        store = self.store
        h = np.ascontiguousarray(hashes, dtype=np.uint64)
        full = np.ascontiguousarray(full_slots, dtype=np.int32)
        swa = [(int(e), np.ascontiguousarray(s, dtype=np.int32)) for e, s in swa]
        mamba = [(int(e), int(s)) for e, s in mamba]
        if len(full) != len(h):
            raise ValueError(f"{len(full)} FULL slots for {len(h)} hashes")
        if any(not len(s) <= e <= len(h) for e, s in swa) or any(not 0 < e <= len(h) for e, _ in mamba):
            raise ValueError(f"an SWA run or a Mamba checkpoint ends outside the {len(h)}-block path")
        index = self._attach()
        with self._mu:
            job = PushJob(self._next_id, self, int(rank), h)
            self._next_id += 1
            self._jobs[job.job_id] = job
        job._index, job._store, job._valid = index, store, valid
        job._gen = int(index.reset_generation())
        job._q = q = index.remote_query(job._rank, h, lock=True, update_meta=False)
        try:
            if int(q.status) == 0:
                job._hit = int(q.total_hit_length)
                self._reserve(job, full, swa, mamba)
        except Exception as e:  # noqa: BLE001 - the push gives up; its pin and slots are returned
            self._complete_push(job, [(False, 0, 0, str(e))] * len(job._items))
            return job
        if not job._items:
            self._complete_push(job, [])
        else:
            self._submit(job, timeout_ms, block)
        return job

    def wait(self, job: Union[PullJob, PushJob, int],
             timeout: Optional[float] = None) -> Union[PullResult, PushResult]:
        return (self._jobs[job] if isinstance(job, int) else job).wait(timeout)

    def cancel(self, job: Union[PullJob, int]) -> None:
        """See ``PullJob.cancel``. Under ``_mu`` so that a result set by the
        completer at the same moment still gets its pin released. A push has
        nothing to give up: it raises ``TypeError`` and runs on."""
        job = self._jobs[job] if isinstance(job, int) else job
        if not isinstance(job, PullJob):
            raise TypeError(f"job {job.job_id} is a push: only a pull can be cancelled")
        with self._mu:
            job._cancelled = True
            self._jobs.pop(job.job_id, None)
            r = (job._f.result() if job._f.done() and job._f.exception() is None
                 else None)
        if r is not None:
            r.finalize()

    def wait_any(self, jobs: Sequence[Union[PullJob, PushJob]],
                 timeout: Optional[float] = None) -> List[Union[PullJob, PushJob]]:
        concurrent.futures.wait([j._f for j in jobs], timeout,
                                return_when=concurrent.futures.FIRST_COMPLETED)
        return [j for j in jobs if j.done()]

    def _run(self) -> None:
        while not self._closed:
            with self._mu:
                tickets = list(self._pending)
            if not tickets:
                self._work.wait()
                self._work.clear()
                continue
            try:
                rep = self._t.wait_any(tickets, 1000)
                lost = "lost by server"
            except Exception as e:  # noqa: BLE001 - server gone: pending jobs degrade
                rep, lost = {"done": {}, "unknown": tickets}, str(e)
            for ticket in list(rep["done"]) + list(rep["unknown"]):
                with self._mu:
                    job = self._pending.pop(ticket, None)
                if job is None:
                    continue
                replies = rep["done"].get(ticket) or [(False, 0, 0, lost)] * len(job._items)
                if isinstance(job, PushJob):
                    self._settle_later(job, replies)
                else:
                    try:
                        self._complete(job, replies)
                    except Exception as e:  # noqa: BLE001
                        job._q.finalize()
                        job._f.set_exception(e)
                self._slots.release()

    def _settle_later(self, job: PushJob, replies: Sequence[TransferReply]) -> None:
        try:
            self._settlers.submit(self._complete_push, job, replies)
        except RuntimeError:
            self._complete_push(job, replies)

    def _submit(self, job: Union[PullJob, PushJob], timeout_ms: int, block: bool) -> None:
        """Hand ``job._items`` to the server; a refusal completes the job at once."""
        if block:
            self._slots.acquire()
        elif not self._slots.acquire(blocking=False):
            self.saturated += 1
            self._complete_any(job, [(False, 0, 0, "client saturated")] * len(job._items))
            return
        push = isinstance(job, PushJob)
        if push and self._closed:
            self._slots.release()
            self._complete_push(job, [(False, 0, 0, CLIENT_CLOSED)] * len(job._items))
            return
        try:
            job._ticket = self._t.submit(job._items, timeout_ms, job._gen)
        except Exception as e:  # noqa: BLE001 - busy or unreachable server: nothing moves
            self._slots.release()
            self._complete_any(job, [(False, 0, 0, str(e))] * len(job._items))
            return
        with self._mu:
            closed = push and self._closed
            if not closed:
                self._pending[job._ticket] = job
                if push and self._settlers is None:
                    self._settlers = concurrent.futures.ThreadPoolExecutor(
                        max_workers=PUSH_SETTLE_THREADS, thread_name_prefix="radixshmem-push")
                if self._completer is None:
                    self._completer = threading.Thread(target=self._run, name="radixshmem-completer",
                                                       daemon=True)
                    self._completer.start()
        if closed:
            self._slots.release()
            job._q.finalize()
            job._f.set_result(PushResult(job._hit, job._hit, 0, 0, False))
            return
        self._work.set()

    def _complete_any(self, job: Union[PullJob, PushJob], replies: Sequence[TransferReply]) -> None:
        (self._complete_push if isinstance(job, PushJob) else self._complete)(job, replies)

    def _reserve(self, job: PushJob, full: np.ndarray, swa, mamba) -> None:
        """Allocate the target's slots of every part in one request: all of them or none."""
        n, m = len(full), job._hit
        swa_parts = [(e, s) for e, s in swa if len(s)]
        mamba_parts = [(e, np.asarray([s], dtype=np.int32)) for e, s in mamba if s >= 0]
        pieces = (([(FULL, [(n, full[m:])])] if m < n else []) + ([(SWA, swa_parts)] if swa_parts else [])
                  + ([(MAMBA, mamba_parts)] if mamba_parts else []))
        job._want = [kind for kind, _ in pieces]
        if not pieces:
            return
        local = [np.concatenate([s for _, s in parts]) for _, parts in pieces]
        counts = [(kind, len(x)) for (kind, _), x in zip(pieces, local)]
        r = job._index.remote_allocate_components(job._rank, counts)
        if r.status != _core.RemoteStatus.OK or r.error != _core.InsertError.OK:
            job.no_space = r.status == _core.RemoteStatus.OK and r.error == _core.InsertError.MEMPOOL_FULL
            return
        for (kind, parts), src, dst in zip(pieces, local, r.slots):
            remote = np.asarray(dst, dtype=np.int32)
            job._items.append((job._rank, int(kind), remote.tolist(), src.tolist(), XFER_WRITE))
            job._reserved[kind] = remote
            job._parts[kind] = [(e, len(s)) for e, s in parts]

    def _complete_push(self, job: PushJob, replies: Sequence[TransferReply]) -> None:
        try:
            self._settle_push(job, replies)
        except Exception as e:  # noqa: BLE001 - wait() never raises: the push completes as not published
            print(f"radixshmem: push job {job.job_id} to rank {job._rank} failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
            job._q.finalize()
            if not job._f.done():
                job._f.set_result(PushResult(job._hit, job._hit, 0, 0, False))

    def _settle_push(self, job: PushJob, replies: Sequence[TransferReply]) -> None:
        ok = {ComponentType(it[1]): rep[0] for it, rep in zip(job._items, replies)}
        late = {ComponentType(it[1]) for it, rep in zip(job._items, replies) if rep[3] == XFER_IN_FLIGHT}
        self.transfer_failures += sum(not v for v in ok.values())
        publish = bool(ok) and all(ok.values()) and (job._valid is None or job._valid())
        if not publish:
            for kind, remote in job._reserved.items():
                if kind not in late:
                    job._index.remote_recycle(job._rank, remote, kind)
        n, hit = len(job._hashes), job._hit
        landed = self._publish(job) if publish else {}
        whole = [k for k, count in landed.items() if count == len(job._reserved[k])]
        hit = n if FULL in whole else hit
        nbytes = sum(count * int(job._store.pool(k).slot_bytes) for k, count in landed.items())
        job._q.finalize()   # after the inserts: the pin's release covers a node they split
        job._f.set_result(PushResult(hit, job._hit, sum(landed.values()), nbytes,
                                     hit == n and all(k in whole for k in job._want)))

    def _publish(self, job: PushJob) -> Dict[ComponentType, int]:
        runs = []
        for kind in (SWA, MAMBA):
            a = 0
            for end, count in job._parts.get(kind, ()):
                runs.append((kind, end, job._reserved[kind][a:a + count]))
                a += count
        full = job._reserved.get(FULL, _empty())
        res = job._index.remote_insert_path(job._rank, job._hashes, job._hit, full, runs, True)
        if res.remote_status != _core.RemoteStatus.OK:
            return {}
        landed = dict.fromkeys(job._reserved, 0)
        if FULL in job._reserved and res.full.error == _core.InsertError.OK:
            landed[FULL] = len(full)
        for (kind, _, slots), r in zip(runs, res.runs):
            if r.error == _core.InsertError.OK:
                landed[kind] += len(slots)
        return landed

    def _stage(self, job: PullJob, hit: int) -> int:
        q, me = job._q, int(self._index.rank())
        remote = [(int(r), int(o), np.asarray(s, dtype=np.int32))
                  for r, o, s in q.full_fragments if r >= 0 and r != me]
        job.local_hit = int(remote[0][1]) if remote else hit
        if remote:
            job._src, off, rs = remote[0]
            st = self._index.allocate_slots(len(rs), FULL)
            if len(st) < len(rs):
                self._recycle(st, FULL)
                self.staging_shortfalls += 1
                return off
            job._items.append((job._src, int(FULL), rs.tolist(), st.tolist()))
            job._staged[FULL] = (off, st)
        swa_rank, swa = int(q.swa_source_rank), np.asarray(q.swa_slots, dtype=np.int32)
        if len(swa) and swa_rank >= 0 and swa_rank != me:
            st = self._index.allocate_slots(len(swa), SWA)
            if len(st) == len(swa):
                job._items.append((swa_rank, int(SWA), swa.tolist(), st.tolist()))
                job._staged[SWA] = (0, st)
            else:
                self._recycle(st, SWA)
                self.staging_shortfalls += 1
            job._src = swa_rank if job._src < 0 else job._src
        mamba = q.mamba
        if mamba is not None and int(mamba[0]) >= 0 and int(mamba[0]) != me:
            st = self._index.allocate_slots(1, MAMBA)
            if len(st) == 1:
                job._items.append((int(mamba[0]), int(MAMBA), [int(mamba[1])], st.tolist()))
                job._staged[MAMBA] = (0, st)
            else:
                self._recycle(st, MAMBA)
                self.staging_shortfalls += 1
            job._src = int(mamba[0]) if job._src < 0 else job._src
        return hit

    def _complete(self, job: PullJob, replies: Sequence[TransferReply]) -> None:
        ok = {ComponentType(k): rep[0] for (_, k, _, _), rep in zip(job._items, replies)}
        late = {ComponentType(k) for (_, k, _, _), rep in zip(job._items, replies) if rep[3] == XFER_IN_FLIGHT}
        self.transfer_failures += sum(not v for v in ok.values())
        # Unpinned parent absorbs the promoted leaf; an evicted prefix fails the insert (slots auto-recycled).
        # False: the source reset or restarted since its pin, so what was read may be new data.
        if not job._q.finalize():
            ok = dict.fromkeys(ok, False)
        if job._gen is not None and int(self._index.reset_generation()) != job._gen:
            # A reset freed the staged slots or keeps them for a read still in flight: they are not ours.
            self._finish(job, 0)
            return
        hit, pulled, nbytes = job._hit, 0, 0
        if FULL in job._staged:
            off, st = job._staged[FULL]
            if ok[FULL]:
                self._index.insert(job._hashes[:off + len(st)], st, start=off)
                pulled += len(st)
                nbytes += len(st) * int(self._store.pool(FULL).slot_bytes)
            else:
                if FULL not in late:
                    self._recycle(st, FULL)
                hit = off
        for kind in (SWA, MAMBA):
            if kind not in job._staged:
                continue
            st = job._staged[kind][1]
            if ok.get(FULL, True) and ok[kind]:
                self._index.insert(job._hashes[:hit], st, component=kind)
                pulled += len(st)
                nbytes += len(st) * int(self._store.pool(kind).slot_bytes)
            elif kind not in late:
                self._recycle(st, kind)
        common = self._finish(job, hit, pulled, nbytes)
        if pulled and common == job._hit:
            self._dedup(job, common)

    def _finish(self, job: PullJob, hit: int, pulled: int = 0, nbytes: int = 0) -> int:
        lock = job._lock and not job._cancelled
        r = (self._index.query(job._hashes[:hit], mask=job._mask, local_only=True,
                               lock=lock, update_meta=False) if hit > 0 else None)
        common = int(r.common_hit) if r is not None and int(r.status) == 0 else 0
        if common < hit:
            self.promotion_shortfalls += 1
        if common == 0:
            if r is not None:
                r.finalize()
            res = PullResult(0, _empty(), 0, _empty(), -1, pulled, nbytes, job._src, lambda: None)
        else:
            runs = [np.asarray(s, dtype=np.int32) for _, _, s in r.full_fragments]
            full = np.concatenate(runs)[:common] if runs else _empty()
            res = PullResult(common, full, int(r.swa_start),
                            np.asarray(r.swa_slots, dtype=np.int32),
                            int(r.mamba[1]) if r.mamba else -1, pulled, nbytes, job._src,
                            r.finalize)
        with self._mu:
            job._f.set_result(res)
            if job._cancelled:      # cancelled between the pin above and here
                res.finalize()
        return common

    def _dedup(self, job: PullJob, common: int) -> None:
        if not self._auto_dedup or self.info.role == "decode":
            return
        hashes = job._hashes[:common]
        with self._dedup_cv:
            if self._closed:
                return
            for rank in {int(item[0]) for item in job._items}:
                if len(self._dedups) < DEDUP_QUEUE:
                    self._dedups.append((rank, hashes))
                else:
                    self.dedup_dropped += 1
            if self._deduper is None:
                self._deduper = threading.Thread(target=self._run_dedup, name="radixshmem-dedup",
                                                 daemon=True)
                self._deduper.start()
            self._dedup_cv.notify()

    def _run_dedup(self) -> None:
        while True:
            with self._dedup_cv:
                while not self._dedups and not self._closed:
                    self._dedup_cv.wait()
                if self._closed:
                    return
                rank, hashes = self._dedups.popleft()
            try:
                if self._dedup_move:
                    freed = self._index.dedup_move(rank, hashes, *self._dedup_caps, DEDUP_LANDING)
                else:
                    freed = self._index.remote_dedup_prefix(rank, hashes).freed
                self.dedup_sent += 1
                self.dedup_freed += int(freed)
            except Exception as e:  # noqa: BLE001 - the next request still goes out
                self.dedup_failed += 1
                print(f"radixshmem: dedup on rank {rank} failed: {type(e).__name__}: {e}", file=sys.stderr)

    def _recycle(self, slots, kind: ComponentType) -> None:
        if len(slots):
            self._index.recycle_slots(np.asarray(slots, dtype=np.int32), kind)
