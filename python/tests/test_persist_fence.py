# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hold old client mappings across an actual server restart. Only use dedicated test storage."""

import fcntl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radixshmem import Geometry, RadixClient, RadixServer, _core, _geometry, monitor, rpc
from radixshmem.persist import SlotMetaWriter, WriterLock
from persist_client import FULL
from test_persist_index_only import cfg, checkpoint, crash_server, running, seed, storage, wait_for


def lockfile(cfg):
    return Path("/dev/shm" + cfg.name + ".lock")


def free(cfg):
    with lockfile(cfg).open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def timeout(server, storage):
    server.configure(storage.geometry())
    with pytest.raises(RuntimeError, match="writer fence timed out"):
        server.wait_ready(5)
    assert server.mode == "waiting" and str(lockfile(server.cfg)) in server.last_error


def test_old_writer_after_sigkill(cfg, storage):
    seed(cfg, storage)
    raw = checkpoint(cfg).read_bytes()
    with crash_server(cfg, storage):
        old = RadixClient(cfg.name)
        storage.check(old, [7], 1)
        assert not old.index_changed()
    with pytest.raises(RuntimeError):
        old.index_changed()   # no RPC reply is not a generation change
    server = RadixServer(replace(cfg, persist_fence_wait_s=0.12)).start()
    try:
        for _ in range(2):
            start = time.monotonic()
            timeout(server, storage)
            assert time.monotonic() - start >= 0.1
            assert checkpoint(cfg).read_bytes() == raw

        def changed():
            try:
                return old.index_changed()
            except RuntimeError:  # gRPC reconnects in the background
                return False

        wait_for(changed)
        assert old.info.index_id == ""
        old.close()
        fresh = RadixClient(cfg.name, storage.geometry())
        try:
            fresh.wait_ready(5)
            storage.check(fresh, [7], 1)
        finally:
            fresh.close()
    finally:
        old.close()
        server.close()


def test_waits_before_reading_meta(cfg, storage):
    slots = seed(cfg, storage)
    with crash_server(cfg, storage):
        old = RadixClient(cfg.name, local_read_only=True)
        old.index
    server = RadixServer(replace(cfg, persist_fence_wait_s=3)).start()
    try:
        server.configure(storage.geometry())
        with pytest.raises(TimeoutError):
            server.wait_ready(0.1)
        slot, h = next(iter(slots.items()))
        SlotMetaWriter(storage.meta).invalidate(FULL, slot)
        old.close()
        server.wait_ready(5)
        c = RadixClient(cfg.name)
        try:
            storage.check(c, [h], 0)
            assert server.stats()["total_blocks"] == 7
        finally:
            c.close()
    finally:
        old.close()
        server.close()


def test_lock_only_even_without_checkpoint(cfg, storage):
    script = """import sys
from radixshmem.persist import WriterLock
lock = WriterLock(sys.argv[1])
print("locked", flush=True)
sys.stdin.read()
"""
    p = subprocess.Popen([sys.executable, "-c", script, cfg.name], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    server = RadixServer(replace(cfg, persist_fence_wait_s=0)).start()
    try:
        assert p.stdout.readline().strip() == "locked"
        assert not checkpoint(cfg).exists()
        timeout(server, storage)
        p.kill()
        p.wait(timeout=5)
        server.configure(storage.geometry())
        server.wait_ready(5)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)
        p.stdin.close()
        p.stdout.close()
        server.close()


def test_cached_ready_during_recovery(cfg, storage):
    with running(cfg, storage.geometry()) as (_, c):
        storage.put(c, [7])
    with crash_server(cfg, storage) as (c, _):
        storage.put(c, [8])   # only in the old region
        late = RadixClient(cfg.name)
        assert late.info.mode == "ready" and late._index is None

    def during_recovery(log):
        wait_for(lambda: "failpoint meta.open: sleep" in log.read_text())
        with ThreadPoolExecutor(2) as pool:
            direct = pool.submit(_core.RadixClient, cfg.name)
            python = pool.submit(lambda: late.index)
            time.sleep(0.05)
            assert not direct.done() and not python.done()
            # Both calls started while the old file still existed. The direct
            # client must open the new inode. Python also rejects the old UUID.
            storage.check(direct.result(5), [8], 0)
            storage.check(direct.result(), [7], 1)
            # The other Future's exception keeps this frame in its traceback.
            # Release the direct client explicitly before raising into the frame.
            del direct
            with pytest.raises(RuntimeError, match="index changed|server is configuring"):
                python.result(5)

    try:
        with crash_server(cfg, storage, "meta.open=sleep:900*1", before_ready=during_recovery):
            assert late._index is None
    finally:
        late.close()
    assert free(cfg)
    with running(cfg, storage.geometry()) as (_, c):
        storage.check(c, [7], 1)


def test_monitor_and_query_lifetimes(cfg, storage):
    m = monitor._Server(rpc.endpoint_for(cfg.name))
    try:
        with running(cfg, storage.geometry()) as (_, c):
            storage.put(c, [11])
            first = c.status().index_id
            c.reset()
            assert not c.index_changed() and c.info.index_id != first
            q = c.query(np.array([11], dtype=np.uint64), update_meta=False)
            m.index(m.describe())
            with pytest.raises(ValueError, match="local_read_only"):
                _core.RadixClient(cfg.name, writer_lock=False)
        assert not free(cfg)     # the query keeps its client
        q.finalize()
        del q
        assert free(cfg)         # the monitor still has the mapping
        with running(cfg, storage.geometry()) as (_, c):
            assert not free(cfg)  # the server's own client
    finally:
        m.drop()
        m._stub.close()


@pytest.mark.parametrize("view", ["slot_view", "pool_view", "data_view"])
def test_array_lifetime_and_unclaimed_jobs(cfg, view):
    if not hasattr(_core, "SlotStore"):
        pytest.skip("data plane not built")
    cfg = replace(cfg, persist_dir="", data_bytes=4 << 20, prefault=False)
    WriterLock(cfg.name)   # left by an earlier persistent run: attach locks it without persistence too
    with running(cfg, Geometry(block_size=4, full_slot_bytes=8192)) as (_, c):
        h = np.array([13], dtype=np.uint64)
        slots = c.allocate_slots(1)
        c.insert(h, slots)
        pull = c.pull_async(h)
        cancelled = c.pull_async(h)
        cancelled.cancel()
        push = c.push_async(1, h, slots)
        assert pull.done() and push.done()
        if view == "slot_view":
            data = c.slot_view(0)
        elif view == "pool_view":
            data = c.store.pool_view(FULL)
        else:
            data = c.store.data_view()
        arr = np.frombuffer(data[1:3], dtype=np.uint8)
        arr[:] = [42, 43]
        del data
    assert cancelled.cancelled and pull.cancelled and not c._jobs and not c._pending
    assert not free(cfg)
    assert arr.tolist() == [42, 43]
    del arr
    assert free(cfg)  # unclaimed job handles are still in scope


def test_lock_file_identity_and_failed_attach(cfg, storage):
    path = lockfile(cfg)
    with pytest.raises(RuntimeError):
        _core.RadixClient(cfg.name)
    assert not path.exists()   # only the persistent server or WriterLock creates it
    inodes = set()
    for _ in range(2):
        with running(cfg, storage.geometry()):
            inodes.add(path.stat().st_ino)
    assert free(cfg) and len(inodes) == 1 and path.stat().st_ino in inodes
    lock = WriterLock(cfg.name.lstrip("/"))
    assert not free(cfg)
    del lock
    assert free(cfg)


def test_no_lock_file_without_persistence(cfg):
    with running(replace(cfg, persist_dir=""), Geometry(block_size=4, full_slots=8)) as (_, c):
        c.index
        direct = _core.RadixClient(cfg.name, hugepage_path="")
        assert not lockfile(cfg).exists()
        del direct
    assert not lockfile(cfg).exists()


def test_close_cancels_fence_wait(cfg, storage):
    held = WriterLock(cfg.name)
    server = RadixServer(replace(cfg, persist_fence_wait_s=60)).start()
    try:
        server.configure(storage.geometry())
        wait_for(lambda: server._booting is not None)
        time.sleep(0.05)
    finally:
        start = time.monotonic()
        server.close()
    assert time.monotonic() - start < 10
    assert "cancelled" in server.last_error
    del held


def test_failure_after_bootstrap_stops_persistence(cfg, storage, monkeypatch):
    kept = []

    def fail(*args):
        kept.append(sys._getframe(1).f_locals["index"])   # as a traceback that outlives the bring-up
        raise RuntimeError("after bootstrap")

    seed(cfg, storage)
    server = RadixServer(cfg).start()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(_geometry, "check_attached", fail)
            server.configure(storage.geometry())
            with pytest.raises(RuntimeError, match="after bootstrap"):
                server.wait_ready(5)
        assert len(kept) == 1 and not Path("/dev/shm" + cfg.name).exists()
        server.configure(storage.geometry())
        server.wait_ready(5)
        kept.clear()   # the old index must not checkpoint or unlink the new one
        c = RadixClient(cfg.name, storage.geometry())
        try:
            c.wait_ready(5)
            storage.check(c, [1], 1)
        finally:
            c.close()
    finally:
        server.close()
    with running(cfg, storage.geometry()) as (_, c):
        storage.check(c, [1], 1)


def test_symlink_is_not_a_fence(cfg, tmp_path):
    target = tmp_path / "some_file"
    target.touch()
    lockfile(cfg).symlink_to(target)
    with pytest.raises(RuntimeError, match="open writer fence"):
        WriterLock(cfg.name)
    assert target.read_bytes() == b""


def test_previous_posix_fallback_is_gone(cfg, storage):
    # Use a temporary directory for the file-backed path, no huge page reservation needed.
    with crash_server(cfg, storage) as (old, _):
        storage.put(old, [3])
    posix = Path("/dev/shm" + cfg.name)
    assert posix.exists()
    with running(replace(cfg, hugepage_path=cfg.persist_dir), storage.geometry()) as (_, c):
        storage.check(c, [3], 0)
        assert not posix.exists()
        with pytest.raises(RuntimeError, match="shm_open"):
            _core.RadixClient(cfg.name, hugepage_path="")


def test_failure_after_attach_does_not_block_retry(cfg, storage, monkeypatch):
    server = RadixServer(replace(cfg, persist_fence_wait_s=0)).start()
    try:
        with monkeypatch.context() as patch:
            def fail():
                raise RuntimeError("after attach")
            patch.setattr(server, "_start_kv_events", fail)
            server.configure(storage.geometry())
            with pytest.raises(RuntimeError, match="after attach"):
                server.wait_ready(5)
        assert free(cfg)
        server.configure(storage.geometry())
        server.wait_ready(5)
    finally:
        server.close()
