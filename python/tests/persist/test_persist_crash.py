# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify restored paths and bytes after clean restarts and server or writer crashes."""

import errno
import os
import resource
import signal
import struct
import subprocess
import sys
import time
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from radixshmem import RadixClient, RadixServer, ServerConfig, _core, _geometry
from radixshmem.persist import SlotMetaWriter, _Checkpoints

import persist_workload
from persist_audit import ALL, bad_blocks, blocks, check_tree, crc32c, decode, expected, per_pool
from persist_client import Storage, FULL, SWA, MAMBA, SIZE, slot_hashes

HERE = Path(__file__).parent


@pytest.fixture
def cfg(tmp_path):
    config = ServerConfig(name="/py_persist_" + uuid.uuid4().hex[:12], persist_dir=str(tmp_path),
                          background_evict_ratio=0)
    yield config
    for suffix in (".lock", "", ".sock"):
        Path("/dev/shm" + config.name + suffix).unlink(missing_ok=True)


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path, create=True)


def checkpoint(cfg):
    return Path(cfg.persist_dir) / (cfg.name.lstrip("/") + ".ckpt")


@contextmanager
def running(cfg, storage, wait=10):
    with closing(RadixServer(cfg).start()) as server, closing(RadixClient(cfg.name, storage.geometry())) as client:
        client.wait_ready(wait)
        yield server, client


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for server"
        time.sleep(0.02)


@contextmanager
def crash_server(cfg, geometry, interval=60):
    """Kill a real server without giving it a chance to checkpoint on close."""
    path = Path(cfg.persist_dir) / "server.log"
    cmd = [sys.executable, "-m", "radixshmem.cli", "--name", cfg.name,
           "--persist-dir", cfg.persist_dir, "--persist-interval-s", str(interval),
           "--background-evict-ratio", "0", "--transfer-log", ""]
    with path.open("wb") as output:
        p = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT)
        try:
            def listening():
                assert p.poll() is None, path.read_text()
                return "Waiting for a client" in path.read_text()
            wait_for(listening)
            with closing(RadixClient(cfg.name, geometry)) as client:
                client.wait_ready(10)
                yield p, client
        finally:
            if p.poll() is None:
                p.kill()
            assert p.wait(timeout=10) == -signal.SIGKILL, path.read_text()


def test_slot_meta_writer_errors(tmp_path):
    path = str(tmp_path / "slots.meta")
    with pytest.raises(FileNotFoundError) as exc:
        SlotMetaWriter(path)
    assert exc.value.errno == errno.ENOENT and exc.value.filename == path


def test_graceful_restart_and_reset(cfg, storage):
    hashes = [1, 2, 3, 4]
    with running(cfg, storage) as (server, client):
        first = client.status().index_id
        for kind in (FULL, SWA, MAMBA):
            storage.put(client, hashes, kind)
        old_index = server.index  # keep the index alive past close()
    assert checkpoint(cfg).is_file()

    with running(cfg, storage) as (_, client):
        del old_index  # must leave the new index attachable
        assert client.status().index_id != first
        storage.check(client, hashes, 4, aux=True)
        client.reset()
        storage.put(client, [42, 43])

    with running(cfg, storage) as (server, client):
        storage.check(client, hashes, 0)
        storage.check(client, [42, 43], 2)
        assert server.stats()["persist"]["restore_dropped_blocks"] == 0


def test_restore_lru_after_reboot(cfg, storage):
    with running(cfg, storage) as (_, client):
        for hashes in ([1, 2], [3, 4]):
            for kind in (FULL, SWA, MAMBA):
                storage.put(client, hashes, kind)

    # Replay the hotter leaf first, with both ages older than the new clock.
    raw = bytearray(checkpoint(cfg).read_bytes())
    _, _, (hot, cold) = decode(raw)
    offset = struct.unpack_from("<I", raw, 12)[0]
    for i, record in enumerate((hot, cold)):
        struct.pack_into("<Q", raw, offset + 8, (1 << 63) + i)
        offset += 24 + 16 * len(record[1])
    struct.pack_into("<I", raw, -4, crc32c(raw[:-4]))
    checkpoint(cfg).write_bytes(raw)

    with running(cfg, storage) as (_, client):
        for kind, n in ((SWA, 1), (MAMBA, 1), (FULL, client.mempool_free() + 1)):
            client.recycle_slots(client.allocate_slots(n, kind), kind)
        storage.check(client, hot[1], 2, aux=True)
        storage.check(client, cold[1], 0)


def test_failed_cluster_bootstrap_preserves_checkpoint(cfg, storage, monkeypatch):
    with running(cfg, storage) as (_, client):
        storage.put(client, [42])
        geometry = client.info.geometry
    saved = checkpoint(cfg).read_bytes()

    cc = _core.RadixServerConfig()
    cc.name, node = cfg.name.rsplit("_", 1)
    cc.expected_min_nodes = 2
    cc.rpc_address = "127.0.0.1"
    cc.shm = _geometry.shm_config(geometry, background_evict_ratio=0, data_pool_ratio=cfg.data_pool_ratio)
    cc.register_chunk_tokens = geometry["register_chunk_tokens"]
    monkeypatch.setenv("RADIXSHMEM_NODE_NAME", node)
    monkeypatch.setenv("RADIXSHMEM_REGISTRY", "etcd://")  # Fail after restore without dialing etcd.
    with closing(_Checkpoints(cfg)) as checkpoints:
        index = checkpoints.index(cc, geometry, uuid.uuid4().hex)
        assert index.bootstrap() is False
        assert index.shm_name() == cfg.name
        with pytest.raises(RuntimeError, match="new RadixServer"):
            index.bootstrap()
        del index

    assert checkpoint(cfg).read_bytes() == saved
    with running(cfg, storage) as (_, client):
        storage.check(client, [42], 1)


def test_hash_scheme_rollback_after_crash(cfg, storage, monkeypatch):
    with running(cfg, storage) as (_, client):
        storage.put(client, [42])
    ckpt = checkpoint(cfg)
    saved = ckpt.read_bytes()
    before = slot_hashes(storage.meta)
    data = storage.data.read_bytes()

    # Model B reuses the same slot and hash but writes different KV bytes.
    other = replace(storage.geometry(), hash_scheme="xxh64-v1:model-b")
    with crash_server(cfg, other) as (_, client):
        storage.check(client, [42], 0)
        monkeypatch.setattr("persist_client.payload", lambda kind, h: b"B" * SIZE)
        storage.put(client, [42])
        assert storage.data.read_bytes() != data
        assert slot_hashes(storage.meta) == before

    with running(cfg, storage) as (_, client):
        storage.check(client, [42], 0)
        assert not ckpt.exists()
        assert Path(f"{ckpt}.bad").read_bytes() == saved


@pytest.mark.parametrize("state", ["partial_tmp", "complete_tmp", "published", "write_error"])
def test_recover_last_published_checkpoint(cfg, storage, state):
    ckpt = checkpoint(cfg)
    tmp = Path(f"{ckpt}.tmp")
    with crash_server(cfg, storage.geometry(), interval=1) as (server, client):
        storage.put(client, [1, 2])
        wait_for(lambda: ckpt.exists() and decode(ckpt.read_bytes())[2])
        saved = ckpt.read_bytes()
        seq, _, _ = decode(saved)
        if state == "write_error":
            # Limit only the server so the next, larger checkpoint fails mid-write.
            _, hard = resource.prlimit(server.pid, resource.RLIMIT_FSIZE)
            resource.prlimit(server.pid, resource.RLIMIT_FSIZE, (len(saved), hard))
        storage.put(client, [3, 4])
        if state == "write_error":
            wait_for(lambda: client.health_report().persist.failed > 0)
            assert client.health_report().persist.last_errno == errno.EFBIG
        else:
            wait_for(lambda: decode(ckpt.read_bytes())[0] > seq)

    assert not tmp.exists()
    latest = ckpt.read_bytes()
    if state == "write_error":
        assert latest == saved
    else:
        assert decode(latest)[0] == seq + 1
    if state in ("partial_tmp", "complete_tmp"):
        # Reconstruct the files left by a crash before rename.
        tmp.write_bytes(latest if state == "complete_tmp" else latest[:len(latest) // 2])
        ckpt.write_bytes(saved)

    with running(cfg, storage) as (_, client):
        assert not tmp.exists()
        storage.check(client, [1, 2], 2)
        storage.check(client, [3, 4], 2 if state == "published" else 0)


class Writer:
    """Control the writer subprocess."""

    def __init__(self, directory, name):
        ctl = directory / "writer"
        ctl.mkdir()
        self.ctl, self.log = ctl, ctl / "writer.log"
        cmd = [sys.executable, str(HERE / "persist_workload.py"), str(directory), name, str(ctl)]
        env = dict(os.environ, PERSIST_WORKLOAD_PARENT=str(os.getpid()))
        with self.log.open("wb") as out:
            self.p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)

    def wait_until(self, predicate):
        def check():
            assert self.p.poll() is None, self.log.read_text()
            return predicate()

        wait_for(check, timeout=30)

    def finish(self):
        (self.ctl / "go").touch()
        assert self.p.wait(timeout=60) == 0, self.log.read_text()

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait(timeout=10)


def test_server_killed_while_slots_are_reused(cfg, tmp_path):
    storage = Storage(tmp_path, create=True, counts=persist_workload.COUNTS)
    writer = None
    try:
        with crash_server(cfg, storage.geometry(), interval=1) as (_, client):
            writer = Writer(tmp_path, cfg.name)
            writer.wait_until(lambda: (writer.ctl / "ready").exists())
            written = client.health_report().persist.written
            wait_for(lambda: client.health_report().persist.written > written)

        # The old client keeps writing until it detects the replacement server.
        seq, _, records = decode(checkpoint(cfg).read_bytes())
        writer.wait_until(lambda: min(expected(records, storage.meta)[1]) >= 2)
        held = blocks(records)

        with running(replace(cfg, persist_interval_s=1), storage, wait=30) as (s, c):
            writer.wait_until(lambda: (writer.ctl / "reattached").exists())
            want, mismatched = expected(records, storage.meta)
            wait_for(lambda: s.stats()["persist"]["written"] >= 1)
            _, index_id, now = decode(checkpoint(cfg).read_bytes())
            assert index_id.partition(".")[0] == s.describe().index_id.partition(".")[0]
            got = blocks(now)
            assert Counter(got) == Counter(want)
            assert not bad_blocks(storage, got)
            check_tree(c, got)
            for hashes in persist_workload.CONTROL:
                assert c.query(hashes, mask=ALL, update_meta=False).common_hit == len(hashes)
            for hashes in persist_workload.ANCHORS:
                assert c.query(hashes, update_meta=False).common_hit == len(hashes)
            assert s.stats()["persist"]["restore_dropped_blocks"] == len(held) - len(got)
            assert all(mismatched), mismatched  # require reuse in every pool
            print(f"\ncheckpoint seq {seq} FULL/SWA/MAMBA {per_pool(held)}, restored "
                  f"{per_pool(got)}, dropped for their meta {mismatched}, bad 0")
            writer.finish()

        # A clean restart must retain every slot from the final checkpoint.
        _, _, final = decode(checkpoint(cfg).read_bytes())
        with running(cfg, storage) as (s, c):
            assert s.stats()["persist"]["restore_dropped_blocks"] == 0
            check_tree(c, blocks(final))
        assert not bad_blocks(storage, blocks(final))
    finally:
        if writer is not None:
            writer.kill()


# All pools evict [1, 2] first. Reusing a FULL slot also drops its SWA and Mamba data.
SEED = [([1, 2], (SWA, MAMBA)), ([3, 4], (SWA,)), ([5, 6], (MAMBA,)), ([7, 8], ())]
NAMES = {FULL: "full", SWA: "swa", MAMBA: "mamba"}


@pytest.mark.parametrize("kind", NAMES, ids=list(NAMES.values()))
@pytest.mark.parametrize("point", ["invalid", "partial", "data", "published", "pqp"])
def test_writer_killed_while_reusing_a_slot(cfg, storage, kind, point):
    with running(cfg, storage) as (_, c):
        for hashes, aux in SEED:
            for k in (FULL, *aux):
                storage.put(c, hashes, k)
    saved = checkpoint(cfg).read_bytes()
    before = slot_hashes(storage.meta)
    with crash_server(cfg, storage.geometry()):
        proc = subprocess.run([sys.executable, str(HERE / "persist_client.py"), cfg.persist_dir,
                               cfg.name, point, str(int(kind))], timeout=15)
        assert proc.returncode == -signal.SIGKILL
    after = slot_hashes(storage.meta)
    changed = [key for key in before if after[key] != before[key]]
    assert len(changed) == 1 and changed[0][0] == kind
    assert after[changed[0]] == (900 if point == "published" else 0)
    _, _, records = decode(saved)
    held = blocks(records)
    # The checkpoint still names the old hash.
    assert [p[-1] for k, s, p in held if (k, s) == changed[0]] == [before[changed[0]]]

    want, mismatched = expected(records, storage.meta)
    assert mismatched == [int(k == kind) for k in (FULL, SWA, MAMBA)]
    with running(cfg, storage) as (s, c):
        assert s.stats()["persist"]["restore_dropped_blocks"] == len(held) - len(want) > 0
        check_tree(c, want)
    _, _, now = decode(checkpoint(cfg).read_bytes())
    got = blocks(now)
    assert got and Counter(got) == Counter(want)
    assert not bad_blocks(storage, got)
    print(f"\n{NAMES[kind]}/{point}: checkpoint FULL/SWA/MAMBA {per_pool(held)}, restored "
          f"{per_pool(got)}, dropped for their meta {mismatched}, bad 0")
