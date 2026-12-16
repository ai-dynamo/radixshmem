# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only run with dedicated storage. This stage restarts the server and writers together."""

import errno
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radixshmem import ClusterConfig, GeometryMismatch, RadixClient, RadixServer, ServerConfig
from radixshmem import _core, _geometry, cli, monitor
from radixshmem.persist import SlotMetaWriter
from persist_client import Storage, FULL, SWA, MAMBA
from test_persist_checkpoint import ROOT, encode


@pytest.fixture
def cfg(tmp_path):
    config = ServerConfig(name="/py_persist_" + uuid.uuid4().hex[:12], persist_dir=str(tmp_path),
                          background_evict_ratio=0)
    yield config
    for suffix in (".lock", "", ".sock"):   # a killed server leaves its region and socket
        Path("/dev/shm" + config.name + suffix).unlink(missing_ok=True)


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path, create=True)


def checkpoint(cfg):
    return Path(cfg.persist_dir) / (cfg.name.lstrip("/") + ".ckpt")


@contextmanager
def running(cfg, geometry, wait=10):
    s = RadixServer(cfg).start()
    try:
        c = RadixClient(cfg.name, geometry)
        try:
            c.wait_ready(wait)
            yield s, c
        finally:
            c.close()
    finally:
        s.close()


def seed(cfg, storage):
    with running(cfg, storage.geometry()) as (_, c):
        return {int(storage.put(c, [h])[0]): h for h in range(1, 9)}


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for server"
        time.sleep(0.02)


def test_slot_meta_batch(storage):
    meta = SlotMetaWriter(storage.meta)
    slots = np.array([6, 7, 1, 2, 4], dtype=np.int64)
    hashes = np.array([2**64 - 1, 9, 8, 7, 6], dtype=np.uint64)
    meta.publish(FULL, 3, 42)
    meta.publish_batch(FULL, slots, hashes)
    assert [meta.read(FULL, i) for i in slots] == hashes.tolist()
    with pytest.raises(ValueError):
        meta.publish_batch(FULL, slots, hashes[:-1])
    with pytest.raises(ValueError):
        meta.publish_batch(FULL, [1, 2, 4], [10, 11, 0])
    with pytest.raises(IndexError):
        meta.invalidate_batch(FULL, [1, 7, 8])
    assert [meta.read(FULL, i) for i in slots] == hashes.tolist()
    meta.invalidate_batch(FULL, slots)
    assert [meta.read(FULL, i) for i in range(8)] == [0, 0, 0, 42, 0, 0, 0, 0]


def test_geometry(cfg, storage):
    g = storage.geometry()
    local = _geometry.plan(g.to_dict(), cfg)
    assert local["storage_id"] == storage.sid and local["slot_meta_path"] == storage.meta
    other = dict(local, storage_id="another")
    assert _geometry.diff_geometry(local, other, counts=True)
    assert not _geometry.diff_geometry(local, other, counts=False)
    assert not _geometry.diff_geometry(local, dict(local, slot_meta_path="moved"), counts=True)
    assert _geometry.uniform_fields(local) == _geometry.uniform_fields(other)
    assert "storage_id" not in _geometry.uniform_fields(local)
    off = _geometry.plan(g.to_dict(), replace(cfg, persist_dir=""))
    assert off["storage_id"] == off["slot_meta_path"] == ""
    assert len(_geometry.plan(storage.geometry(storage_id="树" * 85).to_dict(), cfg)["storage_id"]) == 85
    for changes in (dict(storage_id=""), dict(storage_id="树" * 86), dict(slot_meta_path=""),
                    dict(slot_meta_path="/bad\x00suffix"), dict(slot_meta_path="slots.meta"),
                    dict(slot_meta_path="./slots.meta")):
        with pytest.raises(ValueError):
            _geometry.plan(storage.geometry(**changes).to_dict(), cfg)


@pytest.mark.parametrize("enabled", [True, False])
def test_describe_persistence_before_configure(cfg, storage, enabled):
    server = RadixServer(cfg if enabled else replace(cfg, persist_dir="")).start()
    try:
        client = RadixClient(cfg.name)
        try:
            assert client.info.mode == "waiting" and client.info.persist_enabled is enabled
            client.configure(storage.geometry())
            assert client.wait_ready(10).persist_enabled is enabled
        finally:
            client.close()
    finally:
        server.close()


def test_cli_and_modes(cfg, monkeypatch):
    args = ["--persist-dir", cfg.persist_dir, "--persist-interval-s", "11", "--persist-fence-wait-s", "3"]
    c = cli.build_config(cli.parse_args(args))
    assert (c.persist_dir, c.persist_interval_s, c.persist_fence_wait_s) == (cfg.persist_dir, 11, 3)
    cluster = ClusterConfig(expected_min_nodes=2)
    assert replace(cfg, cluster=cluster).distributed
    off = RadixServer(replace(c, persist_dir="", cluster=cluster))
    assert off._core_config(_core.ShmConfig(), {"register_chunk_tokens": 4096}).persist_fence_wait_s == 3
    for bad in (dict(data_bytes=100), dict(data_bytes=100, cluster=cluster),
                dict(persist_interval_s=0), dict(persist_interval_s=365 * 86400 + 1),
                dict(persist_fence_wait_s=-1),
                dict(persist_dir="", cluster=cluster, persist_fence_wait_s=float("inf"))):
        with pytest.raises(ValueError):
            replace(cfg, **bad)
    if Path("/dev/hugepages").is_dir() and _core._is_hugetlbfs("/dev/hugepages"):
        with pytest.raises(ValueError, match="hugetlbfs"):
            RadixServer(replace(cfg, persist_dir="/dev/hugepages")).start()
    monkeypatch.setattr(_core, "_is_hugetlbfs", lambda _: True)
    with pytest.raises(ValueError, match="hugetlbfs"):
        RadixServer(cfg).start()


def test_lock_and_retry(cfg, storage):
    ck = checkpoint(cfg)
    ck.mkdir()    # non-regular file is an I/O error
    srv = RadixServer(cfg).start()
    try:
        srv.configure(storage.geometry())
        with pytest.raises(RuntimeError, match="configuration failed"):
            srv.wait_ready(5)
        assert srv.mode == "waiting" and ck.is_dir()
        with pytest.raises(BlockingIOError, match="ckpt.lock"):
            RadixServer(cfg).start()
        ck.rmdir()
        srv.configure(storage.geometry())
        srv.wait_ready(5)
    finally:
        srv.close()
    with running(cfg, storage.geometry()) as (s, _):
        assert s.mode == "ready"


def test_meta_io_error_keeps_checkpoint(cfg, storage):
    seed(cfg, storage)
    original = checkpoint(cfg).read_bytes()
    s = RadixServer(cfg).start()
    try:
        s.configure(storage.geometry(slot_meta_path=cfg.persist_dir))   # directory
        with pytest.raises(RuntimeError, match="slot meta"):
            s.wait_ready(5)
        assert checkpoint(cfg).read_bytes() == original
        s.configure(storage.geometry())
        s.wait_ready(5)
        assert s.stats()["total_blocks"] == 8
    finally:
        s.close()


def test_quarantine_failure_keeps_checkpoint(cfg, storage):
    ck = checkpoint(cfg)
    ck.write_bytes(b"bad")
    Path(str(ck) + ".bad").mkdir()
    s = RadixServer(cfg).start()
    try:
        s.configure(storage.geometry())
        with pytest.raises(RuntimeError, match="quarantine failed"):
            s.wait_ready(5)
        assert ck.read_bytes() == b"bad"
    finally:
        s.close()


def test_start_failure_releases_lock(cfg, storage, monkeypatch):
    with monkeypatch.context() as patch:
        def fail():
            raise RuntimeError("preflight failed")
        s = RadixServer(cfg)
        patch.setattr(s, "_preflight", fail)
        with pytest.raises(RuntimeError, match="preflight"):
            s.start()
    with running(cfg, storage.geometry()) as (other, _):
        assert other.mode == "ready"


def test_shm_directory(cfg, storage):
    cfg = replace(cfg, persist_dir="/dev/shm")
    ck = checkpoint(cfg)
    try:
        with running(cfg, storage.geometry()) as (_, c):
            storage.put(c, [3])
        with running(cfg, storage.geometry()) as (_, c):
            storage.check(c, [3], 1)
    finally:
        for suffix in ("", ".lock", ".tmp", ".bad"):
            Path(str(ck) + suffix).unlink(missing_ok=True)


def test_graceful_restart_and_reset(cfg, storage):
    g = storage.geometry()
    with running(cfg, g) as (s, c):
        first = c.status().index_id
        for kind in (FULL, SWA, MAMBA):
            storage.put(c, [1, 2, 3, 4], kind)
        index = s.index  # close must finish checkpointing even with a live reference
    assert checkpoint(cfg).is_file()
    del index
    with running(cfg, g) as (s, c):
        assert c.status().index_id != first
        storage.check(c, [1, 2, 3, 4], 4, aux=True)
        c.reset()
        after_reset = c.status().index_id
        storage.put(c, [42, 43])
    ck = _core.load_checkpoint(cfg.persist_dir, cfg.name[1:]).checkpoint
    assert json.loads(ck.geometry)["storage_id"] == storage.sid
    assert ck.header.index_id == after_reset
    with running(cfg, g) as (s, c):
        storage.check(c, [1, 2, 3, 4], 0)
        storage.check(c, [42, 43], 2)
        assert s.stats()["persist"]["restore_dropped_blocks"] == 0


def test_retained_index_cannot_unlink_new_server(cfg, storage):
    with running(cfg, storage.geometry()) as (s, c):
        old = s.index
        storage.put(c, [7])
    with running(cfg, storage.geometry()) as (_, c):
        del old
        # The new client attaches by name for the first time after the old index is gone.
        storage.check(c, [7], 1)


def test_rejected_configure_and_live_mismatch(cfg, storage):
    seed(cfg, storage)
    raw = checkpoint(cfg).read_bytes()
    srv = RadixServer(cfg).start()
    try:
        for key in ("storage_id", "slot_meta_path"):
            with pytest.raises(ValueError, match=key):
                srv.configure(storage.geometry(**{key: ""}))
            assert srv.mode == "waiting" and checkpoint(cfg).read_bytes() == raw
        srv.configure(storage.geometry())
        srv.wait_ready(5)
        with pytest.raises(GeometryMismatch, match="storage_id"):
            srv.configure(storage.geometry(storage_id="replaced"))
        srv.configure(storage.geometry(slot_meta_path="/some/client/path"))
        assert srv.stats()["total_blocks"] == 8 and checkpoint(cfg).read_bytes() == raw
    finally:
        srv.close()


@pytest.mark.parametrize("change", [dict(full_slots=2), dict(block_size=8), dict(hash_scheme="other"),
                                    dict(swa_slots=2), dict(mamba_slots=3), dict(storage_id="another")])
def test_geometry_mismatch_keeps_file(cfg, storage, change):
    seed(cfg, storage)
    ck = checkpoint(cfg)
    raw = ck.read_bytes()
    with running(cfg, storage.geometry(**change)) as (s, _):
        assert s.stats()["total_blocks"] == 0
        assert ck.read_bytes() == raw and not Path(str(ck) + ".bad").exists()


@pytest.mark.parametrize("bad", ["crc", "json", "duplicate"])
def test_corrupt_quarantine(cfg, storage, bad):
    g = storage.geometry()
    geometry = json.dumps(_geometry.plan(g.to_dict(), cfg)).encode()
    raw = {"crc": b"broken", "json": encode(b"{", []),
           "duplicate": encode(geometry, [(ROOT, [1, 2], [0, 0], [-1, -1])])}[bad]
    ck = checkpoint(cfg)
    ck.write_bytes(raw)
    with running(cfg, g) as (s, _):
        assert s.stats()["total_blocks"] == 0 and not ck.exists()
        assert Path(str(ck) + ".bad").read_bytes() == raw


@pytest.mark.parametrize("what", ["missing", "zeroed", "new"])
def test_storage_changed(cfg, storage, what):
    seed(cfg, storage)
    if what == "new":
        other = Storage(cfg.persist_dir, create=True)
        assert other.sid != storage.sid
        storage = other
    elif what == "missing":
        os.unlink(storage.meta)
    else:
        path = Path(storage.meta)
        path.write_bytes(bytes(path.stat().st_size))
    with running(cfg, storage.geometry()) as (s, _):
        assert s.stats()["total_blocks"] == 0
        if what != "new":
            assert s.stats()["persist"]["restore_dropped_blocks"] == 8


def test_intervening_run_without_persistence(cfg, storage):
    old = seed(cfg, storage)
    with running(replace(cfg, persist_dir=""), storage.geometry()) as (s, c):
        slot = int(storage.put(c, [900])[0])
        assert "persist" not in s.stats()
    with running(cfg, storage.geometry()) as (s, c):
        for k, h in old.items():
            storage.check(c, [h], int(k != slot))
        storage.check(c, [900], 0)
        assert s.stats()["persist"]["restore_dropped_blocks"] == 1


@contextmanager
def crash_server(cfg, storage, failpoint="", interval=60, before_ready=None):
    """Start the CLI via exec so it reads its own failpoint table. Only kill our child."""
    path = Path(cfg.persist_dir) / "server.log"
    cmd = [sys.executable, "-m", "radixshmem.cli", "--name", cfg.name,
           "--persist-dir", cfg.persist_dir, "--persist-interval-s", str(interval),
           "--background-evict-ratio", "0", "--transfer-log", ""]
    with path.open("wb") as output:
        p = subprocess.Popen(cmd, env=dict(os.environ, RADIXSHMEM_FAILPOINTS=failpoint),
                             stdout=output, stderr=subprocess.STDOUT)
        try:
            def listening():
                assert p.poll() is None, path.read_text()
                return "Waiting for a client" in path.read_text()
            wait_for(listening)
            c = RadixClient(cfg.name, storage.geometry())
            try:
                if before_ready:
                    before_ready(path)
                c.wait_ready(10)
                yield c, path
            finally:
                c.close()
        finally:
            if p.poll() is None:
                p.kill()
            assert p.wait(timeout=10) == -signal.SIGKILL, path.read_text()


def test_periodic_checkpoint_after_sigkill(cfg, storage):
    with crash_server(cfg, storage, interval=1) as (c, log):
        for kind in (FULL, SWA, MAMBA):
            storage.put(c, [31, 32, 33, 34], kind)
        wait_for(lambda: "4 blocks, seq" in log.read_text())
    with running(cfg, storage.geometry()) as (s, c):
        assert s.stats()["total_blocks"] == 4
        storage.check(c, [31, 32, 33, 34], 4, aux=True)


@pytest.mark.parametrize("point", ["allocated", "io_error", "write_failed", "before_rename"])
def test_reuse_around_checkpoint(cfg, storage, point):
    old = seed(cfg, storage)
    original = checkpoint(cfg).read_bytes()
    fail = {"before_rename": "ckpt.before_rename=sleep:30000", "write_failed": "ckpt.write=error:28"}
    changed = set()
    with crash_server(cfg, storage, fail.get(point, ""), interval=1 if point in fail else 60) as (c, log):
        if point == "before_rename":
            wait_for(lambda: "failpoint ckpt.before_rename: sleep" in log.read_text())
            assert Path(str(checkpoint(cfg)) + ".tmp").exists()
        # Allocate from a full tree. Evict four one-block paths, rewrite only two of them.
        slots = c.allocate_slots(4)
        assert len(slots) == 4
        if point == "io_error":
            with pytest.raises(OSError) as e:
                storage.put(c, [900], slots=slots[:1], crash="io_error")
            assert e.value.errno == errno.EBADF
            assert SlotMetaWriter(storage.meta).read(FULL, int(slots[0])) == 0
            changed.add(int(slots[0]))
        elif point != "allocated":
            storage.put(c, [900, 901], slots=slots[:2])
            changed.update(map(int, slots[:2]))
        if point == "write_failed":
            status = monitor._Server(cfg.resolved_endpoint)
            try:
                wait_for(lambda: status.stats()["persist"]["failed"] >= 1)
                p = status.stats()["persist"]
                assert p["last_errno"] == errno.ENOSPC and p["failed_in_row"] >= 1
            finally:
                status._stub.close()
    assert checkpoint(cfg).read_bytes() == original
    with running(cfg, storage.geometry()) as (s, c):
        assert not Path(str(checkpoint(cfg)) + ".tmp").exists()
        assert s.stats()["total_blocks"] == 8 - len(changed)
        for slot, h in old.items():
            storage.check(c, [h], int(slot not in changed))
        storage.check(c, [900, 901], 0)


def test_invalidate_middle_then_kill(cfg, storage):
    hashes = [71, 72, 73, 74]
    with running(cfg, storage.geometry()) as (_, c):
        slots = storage.put(c, hashes)
    with crash_server(cfg, storage):
        SlotMetaWriter(storage.meta).invalidate(FULL, int(slots[2]))
    with running(cfg, storage.geometry()) as (s, c):
        storage.check(c, hashes, 2)
        assert s.stats()["persist"]["restore_dropped_blocks"] == 2
        view = monitor._Server(s.endpoint)
        m = monitor.Monitor(view, 0, host="127.0.0.1", name=cfg.name).start()
        try:
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", m.port, timeout=5)
            conn.request("GET", "/metrics")
            text = conn.getresponse().read().decode()
            conn.close()
            for name in ("written_total", "failed_total", "last_errno", "failed_in_row",
                         "restore_dropped_blocks"):
                assert f"radixshmem_persist_{name}{{" in text
            assert any(l.startswith("radixshmem_persist_restore_dropped_blocks{") and
                       float(l.split()[-1]) == 2 for l in text.splitlines())
        finally:
            m.close()
            view.drop()
            view._stub.close()


def test_recovered_events_use_new_incarnation(cfg, storage):
    zmq = pytest.importorskip("zmq")
    msgpack = pytest.importorskip("msgpack")
    with running(cfg, storage.geometry()) as (_, c):
        old = c.status().index_id.split(".")[0]
        storage.put(c, [45, 46])
    endpoint = "inproc://" + uuid.uuid4().hex
    srv = RadixServer(replace(cfg, kv_events_endpoint=endpoint)).start()
    sub = zmq.Context.instance().socket(zmq.SUB)
    try:
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.RCVTIMEO, 3000)
        sub.connect(endpoint)
        srv.configure(storage.geometry())
        new = srv.wait_ready(10).index_id.split(".")[0]
        msg = msgpack.unpackb(sub.recv_multipart()[2], raw=False)
        assert msg["incarnation"] == new != old
        assert msg["events"] == [["stored", [45, 46]]]
    finally:
        sub.close(0)
        srv.close()
