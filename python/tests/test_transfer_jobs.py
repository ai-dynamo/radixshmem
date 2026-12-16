# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import radixshmem
from radixshmem import ComponentType, PullJob, PushJob, PushResult, RadixClient, RadixServer, ServerConfig
from radixshmem.client import DEDUP_LANDING, MODE_READY, XFER_IN_FLIGHT, XFER_READ, XFER_WRITE, NodeInfo
from radixshmem.server import _Job

_data = getattr(radixshmem, "_data", None)
pytestmark = pytest.mark.skipif(_data is None, reason="radixshmem._data not built")

FULL, SWA, MAMBA = ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA


class FakeXfer:
    def __init__(self, plans):
        self.plans = list(plans)
        self.handles = {}
        self.calls = []

    def _issue(self, op, local, remote):
        plan = self.plans.pop(0)
        if plan is None:
            return _data.INVALID_BATCH, 0
        h = len(self.handles) + 1
        self.handles[h] = list(plan)
        self.calls.append((op, list(local), list(remote)))
        return h, 1

    def write(self, seg, local, remote, kind):
        return self._issue(XFER_WRITE, local, remote)

    def read(self, seg, remote, local, kind):
        return self._issue(XFER_READ, local, remote)

    def poll(self, h):
        state = self.handles[h][0]
        return state, 64 if state == _data.XferState.COMPLETED else 0

    def release(self, h):
        return self.handles[h][1]


def item(op=XFER_WRITE):
    return 1, int(FULL), [5, 6], [10, 11], op


def run(jobs, plans, srv=None):
    if srv is None:
        srv = RadixServer(ServerConfig(name="/py_tj"))
    srv._xfer = FakeXfer(plans)
    for ticket, job in enumerate(jobs, start=1):
        job.ticket, job.segs = ticket, ["seg"] * len(job.items)
        srv._jobs[ticket] = job
        srv._queue.append(job)
    srv._running = True
    loop = threading.Thread(target=srv._transfer_loop, daemon=True)
    loop.start()
    deadline = time.monotonic() + 10
    while not all(job.done for job in jobs):
        assert time.monotonic() < deadline, "the transfer loop did not resolve every item"
        time.sleep(0.01)
    srv._running = False
    srv._wake.set()
    loop.join(5)
    return srv


def test_a_transfer_is_in_flight_exactly_while_the_engine_keeps_it():
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    plans = [(S.COMPLETED, OK), (S.FAILED, EBUSY), (S.FAILED, OK), (S.PENDING, EBUSY),
             (S.PENDING, OK), (S.TIMEOUT, OK), (S.TIMEOUT, EBUSY), (S.INVALID, OK), None]
    job = _Job([item() for _ in plans], time.monotonic() + 0.3)
    srv = run([job], plans)
    assert [r[0] for r in job.replies] == [True] + [False] * 8
    assert [r[3] for r in job.replies] == ["", XFER_IN_FLIGHT, str(S.FAILED), XFER_IN_FLIGHT, str(S.TIMEOUT),
                                           str(S.TIMEOUT), XFER_IN_FLIGHT, str(S.INVALID), "write rejected"]
    assert sorted(srv._zombies) == [2, 4, 7]
    for h in srv._zombies:
        srv._xfer.handles[h][1] = OK
    srv._reap()
    assert srv._zombies == []


class Generation:
    def __init__(self):
        self.n = 1

    def reset_generation(self):
        return self.n


def adopting(job):
    job.adopt = True
    srv = RadixServer(ServerConfig(name="/py_tj_adopt"))
    srv._index, srv._iclient = Generation(), StubIndex()
    srv._iclient.gen = srv._index
    return srv


def test_a_released_zombie_returns_the_slots_it_was_reading_into():
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    job = _Job([item(XFER_READ) for _ in range(3)], time.monotonic() + 0.3)
    srv = run([job], [(S.FAILED, EBUSY), (S.PENDING, EBUSY), (S.FAILED, OK)], adopting(job))
    assert [r[3] for r in job.replies] == [XFER_IN_FLIGHT, XFER_IN_FLIGHT, str(S.FAILED)]
    srv._reap()
    assert srv._iclient.log == [] and sorted(srv._zombies) == [1, 2]
    srv._xfer.handles[2][1] = OK
    srv._reap()
    assert srv._iclient.log == [("local recycle", FULL, [10, 11])] and srv._zombies == [1]
    srv._xfer.handles[1][1] = _data.XFER_ENOENT
    srv._reap()
    assert srv._iclient.log == [("local recycle", FULL, [10, 11])] * 2
    assert srv._zombies == [] and srv._orphans == {}


def test_a_zombie_keeps_its_slots_on_backend_errors_and_drops_them_after_a_reset():
    S, OK = _data.XferState, _data.XFER_OK
    job = _Job([item(XFER_READ)], time.monotonic() + 5)
    srv = run([job], [(S.FAILED, _data.XFER_EBACKEND)], adopting(job))
    assert job.replies[0][3] == XFER_IN_FLIGHT and srv._zombies == [1]
    srv._index.n += 1
    srv._xfer.handles[1][1] = OK
    srv._reap()
    assert srv._iclient.log == [] and srv._zombies == [] and srv._orphans == {}


def test_a_caller_that_keeps_its_slots_gets_nothing_recycled():
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    job = _Job([item(XFER_READ)], time.monotonic() + 5)
    srv = adopting(job)
    job.adopt = False
    srv = run([job], [(S.FAILED, EBUSY)], srv)
    srv._xfer.handles[1][1] = OK
    srv._reap()
    assert srv._iclient.log == [] and srv._zombies == [] and srv._orphans == {}


def test_a_released_zombie_push_leaves_the_reserved_slots_to_the_target():
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    job = _Job([item(XFER_WRITE)], time.monotonic() + 5)
    srv = run([job], [(S.FAILED, EBUSY)], adopting(job))
    assert job.replies[0][3] == XFER_IN_FLIGHT and srv._zombies == [1] and srv._orphans == {}
    srv._xfer.handles[1][1] = OK
    srv._reap()
    assert srv._iclient.log == [] and srv._zombies == []


def wait_for(pred, timeout=5):
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_a_zombie_push_into_leased_slots_renews_them_and_returns_them_once_released(monkeypatch):
    monkeypatch.setenv("RADIXSHMEM_ALLOC_LEASE_MS", "500")
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    job = _Job([item(XFER_WRITE), item(XFER_WRITE)], time.monotonic() + 5)
    srv = adopting(job)
    job.leases = [77, 0]
    srv = run([job], [(S.FAILED, EBUSY), (S.FAILED, EBUSY)], srv)
    try:
        assert sorted(srv._zombies) == [1, 2] and list(srv._leased) == [1] and srv._orphans == {}
        wait_for(lambda: srv._iclient.log.count(("renew", 1, [77])) >= 2)
        srv._xfer.handles[1][1] = srv._xfer.handles[2][1] = OK
        srv._reap()
        wait_for(lambda: ("recycle", FULL, [5, 6], 77) in srv._iclient.log)
        time.sleep(0.2)
        log = srv._iclient.log
        assert log.count(("recycle", FULL, [5, 6], 77)) == 1 and log[-1] == ("recycle", FULL, [5, 6], 77)
        assert srv._zombies == [] and srv._leased == {} and srv._returns == []
    finally:
        srv._stop.set()


def test_a_lease_the_target_no_longer_holds_is_dropped(monkeypatch):
    monkeypatch.setenv("RADIXSHMEM_ALLOC_LEASE_MS", "500")
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    job = _Job([item(XFER_WRITE)], time.monotonic() + 5)
    srv = adopting(job)
    job.leases = [77]
    srv._iclient.renewed = 0
    srv = run([job], [(S.FAILED, EBUSY)], srv)
    try:
        wait_for(lambda: srv._leased == {})
        srv._xfer.handles[1][1] = OK
        srv._reap()
        time.sleep(0.2)
        assert [e[0] for e in srv._iclient.log] == ["renew"] and srv._returns == []
    finally:
        srv._stop.set()


class PeerXfer:
    def __init__(self):
        self.log = []

    def attach_peer(self, seg, layout):
        self.log.append(("attach", seg))
        return _data.XFER_OK, None

    def detach_peer(self, seg):
        self.log.append(("detach", seg))
        return _data.XFER_OK


def peer_server(instances, published):
    srv = RadixServer(ServerConfig(name="/py_tj_peer"))
    srv._index, srv._iclient, srv._xfer = SimpleNamespace(rank=lambda: 0), StubIndex(), PeerXfer()
    srv._iclient.instances = instances
    srv._dreg = SimpleNamespace(node_of_rank=lambda rank: f"node{rank}",
                                lookup=lambda node, gen: SimpleNamespace(segment=published["segment"],
                                                                         layout=lambda: None))
    return srv


def test_a_restarted_peer_is_opened_anew_for_the_items_of_its_new_run():
    instances, published = {1: 7}, {"segment": "old"}
    srv = peer_server(instances, published)
    assert srv._peer(1, 7) == "old" and srv._peer(1, 7) == "old"
    instances[1], published["segment"] = 8, "new"
    with pytest.raises(LookupError):
        srv._peer(1, 7)   # slots the old run handed out
    assert srv._peer(1, 8) == "new"
    assert srv._xfer.log == [("attach", "old"), ("detach", "old"), ("attach", "new")]
    instances[1] = 0      # it left
    with pytest.raises(LookupError):
        srv._peer(1, 8)


def test_an_item_that_names_no_run_fails_once_its_peer_restarted():
    instances, published = {1: 7}, {"segment": "old"}
    srv = peer_server(instances, published)
    assert srv._peer(1) == "old"
    instances[1], published["segment"] = 8, "new"
    with pytest.raises(LookupError):
        srv._peer(1)      # its slots may be the old run's
    assert srv._peer(1) == "new" and srv._xfer.log == [("attach", "old"), ("attach", "new")]


def test_teardown_releases_zombies_and_unregisters_the_store():
    S, EBUSY, OK = _data.XferState, _data.XFER_EBUSY, _data.XFER_OK
    srv = RadixServer(ServerConfig(name="/py_tj_teardown"))
    xfer, unregistered = FakeXfer([]), []
    xfer.handles = {1: [S.PENDING, EBUSY], 2: [S.COMPLETED, OK]}
    xfer.backend = SimpleNamespace(unregister_memory=lambda addr: unregistered.append(addr) or OK)
    srv._xfer, srv._zombies = xfer, [1, 2]
    srv._store = SimpleNamespace(data_addr=0x1000, name="/py_tj_teardown_store")
    srv._teardown_regions()
    assert unregistered == [0x1000]
    assert srv._zombies == [1] and srv._xfer is None and srv._store is None


def test_a_job_whose_deadline_passed_in_the_queue_is_not_issued():
    job = _Job([item(), item(XFER_READ)], time.monotonic() - 1)
    srv = run([job], [])
    assert srv._xfer.calls == []
    assert [r[0] for r in job.replies] == [False, False]
    assert all(r[3] == "deadline passed before the transfer was issued" for r in job.replies)


def test_items_go_out_in_their_direction_and_resolved_items_are_skipped():
    S, OK = _data.XferState, _data.XFER_OK
    job = _Job([item(XFER_WRITE), item(XFER_READ), item()], time.monotonic() + 5)
    job.replies[2], job.left = (False, 0, 0, "rank 1 is not in the cluster"), 2
    srv = run([job], [(S.COMPLETED, OK), (S.COMPLETED, OK)])
    assert srv._xfer.calls == [(XFER_WRITE, [10, 11], [5, 6]), (XFER_READ, [10, 11], [5, 6])]
    assert [r[0] for r in job.replies] == [True, True, False]


class StubIndex:
    def __init__(self, hit=0, status=None, full_error=None, run_errors=None, alloc=None, lease=(0, 0)):
        self.hit, self.next = hit, 100
        self.status, self.full_error, self.run_errors = status, full_error, run_errors or {}
        self.alloc, self.lease = alloc, lease
        self.log, self.allocs = [], []
        self.gen, self.instances = None, {}
        self.renewed = None   # remote_renew's count; None = every lease asked

    def remote_query(self, rank, hashes, lock, update_meta):
        return SimpleNamespace(status=0, total_hit_length=self.hit,
                               finalize=lambda: self.log.append(("unlock", rank)))

    def remote_allocate_components(self, rank, components, lease=False):
        self.allocs.append([(kind, n) for kind, n in components])
        status, error = self.alloc or (radixshmem.RemoteStatus.OK, radixshmem.InsertError.OK)
        if status != radixshmem.RemoteStatus.OK or error != radixshmem.InsertError.OK:
            return SimpleNamespace(status=status, error=error, slots=[], lease_id=0, lease_ms=0)
        slots = []
        for _, n in components:
            slots.append(np.arange(self.next, self.next + n, dtype=np.int32))
            self.next += n
        lease_id, lease_ms = self.lease if lease else (0, 0)
        return SimpleNamespace(status=status, error=error, slots=slots, lease_id=lease_id, lease_ms=lease_ms)

    def remote_insert_path(self, rank, hashes, start, full_slots, runs, auto_recycle, lease_id=0):
        self.log.append(("insert", len(hashes), start, [int(x) for x in full_slots],
                         [(kind, end, [int(x) for x in s]) for kind, end, s in runs], *([lease_id] if lease_id else [])))
        ok = radixshmem.InsertError.OK
        return SimpleNamespace(
            remote_status=radixshmem.RemoteStatus.OK if self.status is None else self.status,
            full=SimpleNamespace(error=ok if self.full_error is None else self.full_error),
            runs=[SimpleNamespace(error=self.run_errors.get((kind, end), ok)) for kind, end, _ in runs])

    def remote_recycle(self, rank, slots, kind, lease_id=0):
        self.log.append(("recycle", kind, [int(x) for x in slots], *([lease_id] if lease_id else [])))
        return radixshmem.RemoteStatus.OK

    def remote_renew(self, rank, lease_ids):
        self.log.append(("renew", rank, list(lease_ids)))
        return radixshmem.RemoteStatus.OK, len(lease_ids) if self.renewed is None else self.renewed

    def recycle_slots(self, slots, kind):
        self.log.append(("local recycle", kind, [int(x) for x in slots]))

    def recycle_slots_if(self, generation, slots, kind):
        if self.gen is None or self.gen.reset_generation() == generation:
            self.recycle_slots(slots, kind)

    def peer_instance(self, rank):
        return self.instances.get(rank, 0)


class StubTransport:
    def __init__(self, replies):
        self.replies = replies
        self.items = []

    def submit(self, items, timeout_ms):
        self.items, self.timeout_ms = list(items), timeout_ms
        return 1

    def wait_any(self, tickets, timeout_ms):
        if self.replies is None:
            raise ConnectionError("server unreachable")
        replies = [self.replies.get(ComponentType(it[1]), (True, 64, 1, "")) for it in self.items]
        return {"done": {1: replies}, "unknown": []}

    def close(self):
        pass


def client(index, replies=None, role="prefill"):
    c = RadixClient.__new__(RadixClient)
    c._init("/py_tj", StubTransport({} if replies is None else replies), 4, False)
    c._index, c._store = index, SimpleNamespace(pool=lambda kind: SimpleNamespace(slot_bytes=10))
    c.info = NodeInfo(MODE_READY, role=role)
    return c


def push(index, replies=None, valid=None):
    c = client(index, replies)
    try:
        return c.push_async(2, np.arange(1, 9, dtype=np.uint64), np.arange(10, 18, dtype=np.int32),
                            [(8, [20, 21, 22, 23])], [(5, 30), (8, 31)], valid=valid).wait(5)
    finally:
        c.close()


RUNS = [(SWA, 8, [105, 106, 107, 108]), (MAMBA, 5, [109]), (MAMBA, 8, [110])]


@pytest.mark.parametrize("stage", ["submit", "wait", "unknown", "short"])
def test_unconfirmed_push_keeps_the_reservation(stage):
    index = StubIndex(hit=3)
    c = client(index)

    def lost(*_):
        raise TimeoutError()

    if stage == "submit":
        c._t.submit = lost
    elif stage == "wait":
        c._t.wait_any = lost
    elif stage == "unknown":
        c._t.wait_any = lambda *_: {"done": {}, "unknown": [1]}
    else:
        c._t.wait_any = lambda *_: {"done": {1: [(True, 1, 1, "")]}, "unknown": []}
    try:
        job = c.push_async(2, np.arange(1, 9), np.arange(10, 18), [(8, [20, 21])])
        assert not job.wait(5).complete
        assert index.log == [("unlock", 2)]
    finally:
        c.close()


def test_push_publishes_every_part_in_one_insert_once_all_writes_landed():
    index = StubIndex(hit=3)
    assert push(index) == PushResult(8, 3, 11, 110, True)
    assert index.allocs == [[(FULL, 5), (SWA, 4), (MAMBA, 2)]]
    assert index.log == [("insert", 8, 3, [100, 101, 102, 103, 104], RUNS), ("unlock", 2)]


def test_push_skips_a_full_path_the_target_already_holds():
    index = StubIndex(hit=8)
    assert push(index) == PushResult(8, 8, 6, 60, True)
    assert index.allocs == [[(SWA, 4), (MAMBA, 2)]]
    assert index.log == [("insert", 8, 8, [], [(SWA, 8, [100, 101, 102, 103]), (MAMBA, 5, [104]),
                                                (MAMBA, 8, [105])]), ("unlock", 2)]


def test_push_of_a_path_the_target_holds_whole_sends_nothing():
    index = StubIndex(hit=8)
    c = client(index)
    try:
        job = c.push_async(2, np.arange(1, 9, dtype=np.uint64), np.arange(10, 18, dtype=np.int32))
        assert job.wait(0) == PushResult(8, 8, 0, 0, True) and not job.no_space
        assert index.allocs == [] and c._t.items == [] and index.log == [("unlock", 2)]
    finally:
        c.close()


@pytest.mark.parametrize("status, error, no_space", [
    (radixshmem.RemoteStatus.OK, radixshmem.InsertError.MEMPOOL_FULL, True),
    (radixshmem.RemoteStatus.UNAVAILABLE, radixshmem.InsertError.OK, False),
    (radixshmem.RemoteStatus.TIMEOUT, radixshmem.InsertError.OK, False),
])
def test_push_writes_nothing_when_the_target_reserves_nothing(status, error, no_space):
    index = StubIndex(hit=3, alloc=(status, error))
    c = client(index)
    try:
        job = c.push_async(*push_args())
        assert job.wait(0) == PushResult(3, 3, 0, 0, False) and job.no_space is no_space
        assert index.allocs == [[(FULL, 5), (SWA, 4), (MAMBA, 2)]]
        assert c._t.items == [] and index.log == [("unlock", 2)]
    finally:
        c.close()


def test_push_leaves_only_the_slots_a_write_may_still_reach():
    index = StubIndex(hit=3)
    replies = {FULL: (False, 0, 0, XFER_IN_FLIGHT), SWA: (False, 0, 0, "XferState.FAILED")}
    assert push(index, replies) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("recycle", SWA, [105, 106, 107, 108]), ("recycle", MAMBA, [109, 110]), ("unlock", 2)]


@pytest.mark.parametrize("failed", [FULL, SWA, MAMBA])
def test_push_publishes_nothing_unless_every_write_landed(failed):
    index = StubIndex(hit=3)
    assert push(index, {failed: (False, 0, 0, "XferState.FAILED")}) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("recycle", FULL, [100, 101, 102, 103, 104]), ("recycle", SWA, [105, 106, 107, 108]),
                         ("recycle", MAMBA, [109, 110]), ("unlock", 2)]


def test_push_recycles_landed_writes_when_the_task_is_no_longer_valid():
    index = StubIndex(hit=3)
    assert push(index, valid=lambda: False) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("recycle", FULL, [100, 101, 102, 103, 104]), ("recycle", SWA, [105, 106, 107, 108]),
                         ("recycle", MAMBA, [109, 110]), ("unlock", 2)]

    index = StubIndex(hit=3)
    assert push(index, {SWA: (False, 0, 0, XFER_IN_FLIGHT)}, valid=lambda: False).complete is False
    assert index.log == [("recycle", FULL, [100, 101, 102, 103, 104]), ("recycle", MAMBA, [109, 110]),
                         ("unlock", 2)]


def test_push_counts_only_the_parts_the_target_published():
    E = radixshmem.InsertError
    index = StubIndex(hit=3, run_errors={(MAMBA, 5): E.FULL_PATH_MISSING})
    assert push(index) == PushResult(8, 3, 10, 100, False)

    index = StubIndex(hit=3, full_error=E.DATA_POOL_FULL,
                      run_errors={(SWA, 8): E.FULL_PATH_MISSING, (MAMBA, 8): E.FULL_PATH_MISSING})
    assert push(index) == PushResult(3, 3, 1, 10, False)
    assert [entry[0] for entry in index.log] == ["insert", "unlock"]


def test_push_keeps_every_slot_when_the_insert_request_failed():
    index = StubIndex(hit=3, status=radixshmem.RemoteStatus.UNAVAILABLE)
    assert push(index) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("insert", 8, 3, [100, 101, 102, 103, 104], RUNS), ("unlock", 2)]


def leased(**kw):
    index = StubIndex(hit=3, lease=(77, 300000), **kw)
    index.instances[2] = 9
    return index


def test_a_leased_push_names_the_target_run_and_its_lease_in_every_write_and_request():
    index = leased()
    c = client(index)
    try:
        assert c.push_async(*push_args()).wait(5) == PushResult(8, 3, 11, 110, True)
        assert [it[5:] for it in c._t.items] == [(9, 77)] * 3 and c._t.timeout_ms == 30000
        assert index.log == [("insert", 8, 3, [100, 101, 102, 103, 104], RUNS, 77), ("unlock", 2)]
    finally:
        c.close()


def test_a_leased_push_recycles_only_by_its_lease():
    index = leased()
    replies = {FULL: (False, 0, 0, XFER_IN_FLIGHT), SWA: (False, 0, 0, "XferState.FAILED")}
    assert push(index, replies) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("recycle", SWA, [105, 106, 107, 108], 77), ("recycle", MAMBA, [109, 110], 77),
                         ("unlock", 2)]

    index = leased(status=radixshmem.RemoteStatus.UNAVAILABLE)
    assert push(index) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("insert", 8, 3, [100, 101, 102, 103, 104], RUNS, 77),
                         ("recycle", FULL, [100, 101, 102, 103, 104], 77), ("recycle", SWA, [105, 106, 107, 108], 77),
                         ("recycle", MAMBA, [109, 110], 77), ("unlock", 2)]


def test_a_leased_push_writes_only_while_the_reservation_lasts():
    index = StubIndex(hit=3, lease=(77, 5000))
    c = client(index)
    try:
        assert c.push_async(*push_args()).wait(5).complete
        assert 2500 < c._t.timeout_ms <= 3000
    finally:
        c.close()
    index = StubIndex(hit=3, lease=(77, 1500))
    c = client(index)
    try:
        assert c.push_async(*push_args()).wait(5) == PushResult(3, 3, 0, 0, False) and c._t.items == []
        assert [e[0] for e in index.log] == ["recycle"] * 3 + ["unlock"] and index.log[0][-1] == 77
    finally:
        c.close()


def test_a_push_whose_result_is_lost_leaves_its_slots_to_the_lease():
    index = leased()
    c = client(index)
    c._t.replies = None
    try:
        assert c.push_async(*push_args()).wait(5) == PushResult(3, 3, 0, 0, False)
        assert index.log == [("unlock", 2)]
    finally:
        c.close()


def test_push_rejects_parts_that_end_outside_the_path():
    c = client(StubIndex())
    h, full = np.arange(1, 9, dtype=np.uint64), np.arange(10, 18, dtype=np.int32)
    try:
        for swa, mamba in (([(9, [20])], []), ([(2, [20, 21, 22])], []), ([], [(0, 30)]), ([], [(9, 30)])):
            with pytest.raises(ValueError, match="ends outside"):
                c.push_async(2, h, full, swa, mamba)
        with pytest.raises(ValueError, match="FULL slots"):
            c.push_async(2, h, full[:4])
        assert c._index.log == []
    finally:
        c.close()


def pull_job(c, replies):
    job = PullJob(1, c)
    job._q, job._hashes = SimpleNamespace(finalize=lambda: None), np.arange(8, dtype=np.uint64)
    job._items = [(1, int(FULL), [5, 6], [10, 11]), (1, int(SWA), [7], [12])]
    job._staged = {FULL: (0, np.array([10, 11], dtype=np.int32)), SWA: (0, np.array([12], dtype=np.int32))}
    c._complete(job, replies)
    return job


def test_pull_keeps_the_staging_slots_a_read_may_still_reach():
    c = client(StubIndex())
    job = pull_job(c, [(False, 0, 0, XFER_IN_FLIGHT), (False, 0, 0, "XferState.FAILED")])
    assert c._index.log == [("local recycle", SWA, [12])]
    assert job.wait(0).common_hit == 0

    c = client(StubIndex())
    pull_job(c, [(False, 0, 0, "XferState.FAILED"), (False, 0, 0, XFER_IN_FLIGHT)])
    assert c._index.log == [("local recycle", FULL, [10, 11])]


class DedupIndex(StubIndex):
    def __init__(self, common, gate=None):
        super().__init__()
        self.common, self.gate, self.dedups, self.moves = common, gate, [], []

    def insert(self, hashes, slots, start=0, component=FULL):
        pass

    def query(self, hashes, mask, local_only, lock, update_meta):
        n = min(self.common, len(hashes))
        return SimpleNamespace(status=0, common_hit=n, full_fragments=[(0, 0, np.arange(n, dtype=np.int32))],
                               swa_start=0, swa_slots=[], mamba=None, finalize=lambda: None)

    def remote_dedup_prefix(self, rank, hashes):
        if self.gate is not None:
            self.gate.wait(5)
        self.dedups.append((rank, [int(x) for x in hashes]))

    def dedup_move(self, rank, hashes, tail_cap, branch_cap, landing):
        self.moves.append((tail_cap, branch_cap, tuple(landing)))
        self.remote_dedup_prefix(rank, hashes)


def full_pull(c):
    job = PullJob(1, c)
    job._q, job._hashes, job._hit = SimpleNamespace(finalize=lambda: None), np.arange(8, dtype=np.uint64), 8
    job._items = [(1, int(FULL), [5, 6], [10, 11]), (2, int(SWA), [7], [12])]
    job._staged = {FULL: (6, np.array([10, 11], dtype=np.int32)), SWA: (0, np.array([12], dtype=np.int32))}
    c._complete(job, [(True, 64, 1, ""), (True, 64, 1, "")])
    return job.wait(0).common_hit


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.mark.parametrize("move", ["1", "0"])
def test_a_full_pull_asks_every_source_to_drop_its_copy(monkeypatch, move):
    monkeypatch.setenv("RADIXSHMEM_DISABLE_DEDUP_TAIL_BRANCH_MIGRATION", "0" if move == "1" else "1")
    monkeypatch.setenv("RADIXSHMEM_DEDUP_BRANCH_BLOCKS", "8")
    index = DedupIndex(common=8)
    c = client(index)
    try:
        assert full_pull(c) == 8
        wait_for(lambda: len(index.dedups) == 2)
        assert sorted(index.dedups) == [(1, list(range(8))), (2, list(range(8)))]
        assert index.moves == ([(256, 8, DEDUP_LANDING)] * 2 if move == "1" else [])
    finally:
        c.close()


def test_a_failed_dedup_does_not_stop_the_next():
    class Flaky(DedupIndex):
        def dedup_move(self, rank, hashes, tail_cap, branch_cap, landing):
            if rank == 1:
                raise RuntimeError("peer went away")
            super().dedup_move(rank, hashes, tail_cap, branch_cap, landing)

    index = Flaky(common=8)
    c = client(index)
    try:
        assert full_pull(c) == 8
        wait_for(lambda: len(index.dedups) == 1)
        assert index.dedups == [(2, list(range(8)))] and c._deduper.is_alive()
    finally:
        c.close()


@pytest.mark.parametrize("common, env, role", [(6, "0", "prefill"), (8, "1", "prefill"), (8, "0", "decode")])
def test_no_dedup_after_a_short_pull_when_disabled_or_on_a_decode_node(monkeypatch, common, env, role):
    monkeypatch.setenv("RADIXSHMEM_DISABLE_AUTO_DEDUP", env)
    index = DedupIndex(common=common)
    c = client(index, role=role)
    try:
        assert full_pull(c) == common
        assert c._deduper is None and index.dedups == []
    finally:
        c.close()


def test_close_drops_queued_dedups_and_waits_for_the_one_in_flight():
    gate = threading.Event()
    index = DedupIndex(common=8, gate=gate)
    c = client(index)
    full_pull(c)
    wait_for(lambda: len(c._dedups) == 1)
    threading.Timer(0.2, gate.set).start()
    c.close()
    assert len(index.dedups) == 1 and not c._deduper.is_alive() and not c._dedups


def test_close_releases_the_pins_of_unfinished_pushes_concurrently():
    released, c = [], client(StubIndex())
    pushes = []
    for i in range(8):
        job = PushJob(i, c, 2, np.arange(8, dtype=np.uint64))
        job._q, job._hit = SimpleNamespace(finalize=lambda i=i: (time.sleep(0.3), released.append(i))), 3
        c._pending[100 + i] = job
        pushes.append(job)
    pull = PullJob(99, c)
    pins = []
    pull._q = SimpleNamespace(finalize=lambda: pins.append(99))
    c._pending[7] = pull
    t0 = time.monotonic()
    c.close()
    assert time.monotonic() - t0 < 1.2
    assert sorted(released) == list(range(8))
    assert not c._pending and pull.done() and pull.cancelled
    assert pins == [99] and pull._q is None
    with pytest.raises(RuntimeError, match="cancelled"):
        pull.wait(0)
    assert all(job.wait(0) == PushResult(3, 3, 0, 0, False) for job in pushes)


class ClosingIndex(StubIndex):
    def __init__(self, at, **kw):
        super().__init__(**kw)
        self.at, self.client = at, None

    def remote_allocate_components(self, rank, components, lease=False):
        if self.at == "allocate":
            self.at = None
            self.client.close()
        return super().remote_allocate_components(rank, components, lease)


class ClosingTransport(StubTransport):
    def __init__(self):
        super().__init__({})
        self.client = None

    def submit(self, items, timeout_ms):
        ticket = super().submit(items, timeout_ms)
        self.client.close()
        return ticket


def push_args():
    return (2, np.arange(1, 9, dtype=np.uint64), np.arange(10, 18, dtype=np.int32),
            [(8, [20, 21, 22, 23])], [(5, 30), (8, 31)])


def test_a_push_reaching_submit_after_close_recycles_its_slots_and_releases_its_pin():
    index = ClosingIndex("allocate", hit=3)
    c = index.client = client(index)
    job = c.push_async(*push_args())
    assert c._index is None and c._t.items == []
    assert job.wait(0) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("recycle", FULL, [100, 101, 102, 103, 104]), ("recycle", SWA, [105, 106, 107, 108]),
                         ("recycle", MAMBA, [109, 110]), ("unlock", 2)]
    assert c._pending == {} and c._completer is None and c._slots._value == 4


def test_a_push_submitted_while_closing_releases_its_pin_and_keeps_its_slots():
    index = StubIndex(hit=3)
    c = client(index)
    c._t = t = ClosingTransport()
    t.client = c
    job = c.push_async(*push_args())
    assert len(t.items) == 3 and job.wait(0) == PushResult(3, 3, 0, 0, False)
    assert index.log == [("unlock", 2)]
    assert c._pending == {} and c._completer is None and c._slots._value == 4


def test_close_lets_a_push_waiting_for_a_slot_finish():
    index = StubIndex(hit=3)
    c = client(index)
    c._slots = threading.Semaphore(1)
    held = PushJob(1, c, 2, np.arange(8, dtype=np.uint64))
    held._q = SimpleNamespace(finalize=lambda: index.log.append(("unlock held", 2)))
    c._slots.acquire()
    c._pending[1] = held
    jobs = []
    th = threading.Thread(target=lambda: jobs.append(c.push_async(*push_args())))
    th.start()
    time.sleep(0.2)
    assert th.is_alive() and index.log == []
    c.close()
    th.join(2)
    assert not th.is_alive() and jobs[0].wait(0) == PushResult(3, 3, 0, 0, False)
    assert held.wait(0) == PushResult(0, 0, 0, 0, False)
    assert sorted(index.log, key=str) == sorted([
        ("unlock held", 2), ("recycle", FULL, [100, 101, 102, 103, 104]), ("recycle", SWA, [105, 106, 107, 108]),
        ("recycle", MAMBA, [109, 110]), ("unlock", 2)], key=str)
    assert c._pending == {}


def test_a_push_after_close_takes_no_pin():
    index = StubIndex(hit=3)
    c = client(index)
    c.close()
    with pytest.raises(RuntimeError, match="closed"):
        c.push_async(*push_args())
    assert index.log == [] and c._jobs == {}


def test_a_push_cannot_be_cancelled_and_runs_on():
    index = StubIndex(hit=3)
    c = client(index)
    try:
        job = c.push_async(*push_args())
        for target in (job, job.job_id):
            with pytest.raises(TypeError, match="push"):
                c.cancel(target)
        assert c._jobs[job.job_id] is job and not hasattr(job, "_cancelled")
        assert job.wait(5) == PushResult(8, 3, 11, 110, True)
        assert index.log[-1] == ("unlock", 2)
    finally:
        c.close()


class FailingIndex(StubIndex):
    def __init__(self, fail, **kw):
        super().__init__(**kw)
        self.fail, self.client = fail, None

    def remote_allocate_components(self, rank, components, lease=False):
        if self.fail == "allocate":
            raise RuntimeError("allocate broke")
        return super().remote_allocate_components(rank, components, lease)

    def remote_insert_path(self, *args):
        if self.fail == "insert":
            raise RuntimeError("insert broke")
        if self.fail == "store":
            self.client._store = None
        return super().remote_insert_path(*args)


def test_a_push_whose_completion_raises_still_completes_and_releases_its_pin():
    index = FailingIndex("insert", hit=3)
    c = index.client = client(index)
    try:
        assert c.push_async(*push_args()).wait(5) == PushResult(3, 3, 0, 0, False)
        assert index.log == [("unlock", 2)]
    finally:
        c.close()


def test_a_push_whose_reservation_raises_releases_its_pin():
    index = FailingIndex("allocate", hit=3)
    c = index.client = client(index)
    try:
        job = c.push_async(*push_args())
        assert job.wait(0) == PushResult(3, 3, 0, 0, False) and c._t.items == []
        assert index.log == [("unlock", 2)]
    finally:
        c.close()


def test_a_push_counts_its_bytes_with_the_store_it_started_with():
    index = FailingIndex("store", hit=3)
    c = index.client = client(index)
    try:
        assert c.push_async(*push_args()).wait(5) == PushResult(8, 3, 11, 110, True)
    finally:
        c.close()


class ManyTransport(StubTransport):
    def __init__(self):
        super().__init__({})
        self.next, self.tickets = 1, []

    def submit(self, items, timeout_ms):
        ticket, self.next = self.next, self.next + 1
        self.tickets.append(ticket)
        return ticket

    def wait_any(self, tickets, timeout_ms):
        return {"done": {t: [(True, 64, 1, "")] * 3 for t in tickets}, "unknown": []}


class SlowIndex(StubIndex):
    def __init__(self, delay, **kw):
        super().__init__(**kw)
        self.delay, self.started = delay, threading.Event()
        self.mu, self.running, self.peak = threading.Lock(), 0, 0

    def remote_insert_path(self, *args):
        with self.mu:
            self.running += 1
            self.peak = max(self.peak, self.running)
        self.started.set()
        time.sleep(self.delay)
        with self.mu:
            self.running -= 1
        return super().remote_insert_path(*args)


def many_client(index):
    c = client(index)
    c._t, c._slots = ManyTransport(), threading.Semaphore(64)
    return c


def test_push_completions_run_in_parallel():
    index = SlowIndex(0.2, hit=3)
    c = many_client(index)
    try:
        t0 = time.monotonic()
        jobs = [c.push_async(*push_args()) for _ in range(32)]
        assert all(job.wait(5) == PushResult(8, 3, 11, 110, True) for job in jobs)
        assert time.monotonic() - t0 < 1.5
        assert index.peak == radixshmem.client.PUSH_SETTLE_THREADS
        assert sum(entry == ("unlock", 2) for entry in index.log) == 32
    finally:
        c.close()


def test_close_waits_for_the_pushes_being_completed():
    index = SlowIndex(0.3, hit=3)
    c = many_client(index)
    jobs = [c.push_async(*push_args()) for _ in range(4)]
    assert index.started.wait(2)
    c.close()
    assert all(job.done() for job in jobs)
    inserted = sum(entry[0] == "insert" for entry in index.log)
    assert inserted >= 1 and sum(job.wait(0).complete for job in jobs) == inserted
    assert sum(entry == ("unlock", 2) for entry in index.log) == 4


class WriteQueue:
    """The index side of RadixServer._dedup_write_loop: hands out `batches` once, then stops it."""

    def __init__(self, batches, stop, fail_pop=False):
        self.batches, self.stop, self.fail_pop = list(batches), stop, fail_pop
        self.done, self.active = {}, True

    def pop_dedup_writes(self, max_writes, timeout_ms):
        if self.fail_pop:
            raise RuntimeError("index closed")
        if self.batches:
            return self.batches.pop(0)
        self.stop.set()
        return []

    def complete_dedup_write(self, wid, result):
        self.done[wid] = result

    def set_dedup_writer_active(self, on):
        self.active = on


def write(wid, full, swa=()):
    return wid, 3, 100, [[1000 + s for s in full], [2000 + s for s in swa], []], [list(full), list(swa), []]


def test_dedup_writes_report_each_outcome():
    stop = threading.Event()
    index = WriteQueue([[write(1, [5]), write(2, [6], [7]), write(3, [8]), write(4, [9]), write(5, [10])]], stop)
    wid_of = {5: 1, 6: 2, 8: 3, 9: 4, 10: 5}
    issued = {}

    def submit(items, timeout_ms, adopt):
        assert adopt is False
        wid = wid_of[items[0][2][0]]
        if wid == 3:
            raise RuntimeError("server busy")
        issued[wid] = (items, timeout_ms)
        return wid

    replies = {1: [(True, 8, 1, "")], 2: [(True, 8, 1, ""), (False, 0, 0, "XferState.FAILED")],
               5: [(False, 0, 0, XFER_IN_FLIGHT)]}
    waits = []

    def wait_any(tickets, timeout_ms):
        waits.append(sorted(tickets))
        if len(waits) == 1:
            return {"done": {}, "unknown": []}
        return {"done": {t: replies[t] for t in tickets if t in replies}, "unknown": [t for t in tickets if t == 4]}

    RadixServer._dedup_write_loop(SimpleNamespace(submit=submit, wait_any=wait_any), index, stop)
    assert index.done == {1: 0, 2: 1, 3: 1, 4: 2, 5: 2}
    assert waits == [[1, 2, 4, 5], [1, 2, 4, 5]]
    items, timeout_ms = issued[2]
    assert timeout_ms == 100 and items == [(3, int(FULL), [6], [1006], XFER_WRITE),
                                           (3, int(SWA), [7], [2007], XFER_WRITE)]


def test_dedup_writes_stop_late_and_off_on_pop_error():
    stop = threading.Event()
    index = WriteQueue([[write(1, [5])]], stop)

    def wait_any(tickets, timeout_ms):
        stop.set()
        return {"done": {}, "unknown": []}

    RadixServer._dedup_write_loop(SimpleNamespace(submit=lambda items, ms, adopt: 1, wait_any=wait_any),
                                  index, stop)
    assert index.done == {1: 2}

    broken = WriteQueue([], threading.Event(), fail_pop=True)
    RadixServer._dedup_write_loop(SimpleNamespace(), broken, threading.Event())
    assert not broken.active and broken.done == {}
