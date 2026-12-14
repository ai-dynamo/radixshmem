# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Crash tests of index-only persistence: SIGKILL the server at each checkpoint point while a
writer rewrites slots of all three pools, and SIGKILL a writer between the steps of the slot meta
protocol. After each restart the restored blocks must be exactly what the checkpoint on disk and
the slot meta allow (persist_audit.expected), and each must hold the bytes of its hash.
"""

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from radixshmem.persist import SlotMetaWriter
import persist_workload
from persist_audit import ALL, bad_blocks, blocks, check_tree, decode, expected, per_pool
from persist_client import Storage, FULL, SWA, MAMBA
from test_persist_index_only import cfg, checkpoint, crash_server, running, storage, wait_for

HERE = Path(__file__).parent

# The first three checkpoints are written; the writer pins its prefixes before the third. The
# fourth stops at the site until the server is killed.
SERVER_POINTS = {
    "export": ("ckpt.export", "ckpt.export=sleep:60000@3"),   # holds the read lock
    "before_rename": ("ckpt.before_rename", "ckpt.before_rename=sleep:60000@3"),
    "after_rename": ("ckpt.after_rename", "ckpt.after_rename=sleep:60000@3"),
    "after_failure": ("ckpt.after_failure", "ckpt.write=error:28@3*1;ckpt.after_failure=sleep:60000"),
}


class Writer:
    """persist_workload in a child process. Only this child is killed."""

    def __init__(self, directory, name, ctl, post=False):
        ctl.mkdir()
        self.ctl, self.log = ctl, ctl / "writer.log"
        cmd = [sys.executable, str(HERE / "persist_workload.py"), str(directory), name, str(ctl)]
        env = dict(os.environ, PERSIST_WORKLOAD_PARENT=str(os.getpid()))
        with self.log.open("wb") as out:
            self.p = subprocess.Popen(cmd + ["--post"] * post, stdout=out, stderr=subprocess.STDOUT,
                                      env=env)

    def has(self, name):
        found = (self.ctl / name).exists()
        assert found or self.p.poll() is None, self.log.read_text()
        return found

    def ops(self):
        assert self.p.poll() is None, self.log.read_text()
        path = self.ctl / "ops"
        return int(path.read_text()) if path.exists() else 0

    def blocked(self, quiet=1.0):
        """The writer is alive and has finished no operation for `quiet` seconds."""
        last = [self.ops(), time.monotonic()]
        def still():
            n = self.ops()
            if n != last[0]:
                last[:] = [n, time.monotonic()]
            return time.monotonic() - last[1] >= quiet
        wait_for(still)

    def finish(self):
        assert self.p.wait(timeout=60) == 0, self.log.read_text()
        return json.loads((self.ctl / "done.json").read_text())

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
        return self.p.wait(timeout=10)


@pytest.mark.parametrize("point", SERVER_POINTS)
def test_server_killed_while_slots_are_reused(cfg, tmp_path, point):
    site, failpoints = SERVER_POINTS[point]
    storage = Storage(tmp_path, create=True, counts=persist_workload.COUNTS)
    writer = None
    try:
        # The export point cannot wait for rewrites before the kill, so it gets two seconds of
        # writes between its checkpoints.
        interval = 2 if point == "export" else 1
        with crash_server(cfg, storage, failpoints, interval=interval) as (_, log):
            writer = Writer(tmp_path, cfg.name, tmp_path / "w1")
            wait_for(lambda: writer.has("ready"))
            wait_for(lambda: f"failpoint {site}: sleep" in log.read_text(), timeout=30)
            saved = checkpoint(cfg).read_bytes()
            seq, _, records = decode(saved)
            if point == "export":
                writer.blocked()   # on the tree lock the export holds
            else:                  # the writer goes on rewriting slots the checkpoint holds
                def rewritten():
                    writer.ops()   # asserts the writer is alive
                    return min(expected(records, storage.meta)[1]) >= 2
                wait_for(rewritten, timeout=30)
            tmp_left = Path(f"{checkpoint(cfg)}.tmp").exists()
        if point == "export":   # it would wait forever for the lock the dead server held
            assert writer.kill() == -signal.SIGKILL
        assert seq == (4 if point == "after_rename" else 3)
        assert tmp_left == (point == "before_rename")
        held = blocks(records)

        with running(replace(cfg, persist_interval_s=1), storage.geometry(), wait=30) as (s, c):
            # Restore read the slot meta after the writer let go of the old index; it writes
            # again only after "go".
            want, mismatched = expected(records, storage.meta)
            if point != "export":
                wait_for(lambda: writer.has("reattached"), timeout=30)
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
            assert all(mismatched), mismatched   # each pool rewrote slots of that checkpoint
            print(f"\n{point}: checkpoint seq {seq} FULL/SWA/MAMBA {per_pool(held)}, restored "
                  f"{per_pool(got)}, dropped for their meta {mismatched}, bad 0")
            if point == "export":
                writer = Writer(tmp_path, cfg.name, tmp_path / "w2", post=True)
            else:
                (writer.ctl / "go").touch()
            assert writer.finish()["reattached"] == (point != "export")

        # A clean stop after more reuse on the restored index: everything comes back.
        _, _, final = decode(checkpoint(cfg).read_bytes())
        with running(cfg, storage.geometry()) as (s, c):
            assert s.stats()["persist"]["restore_dropped_blocks"] == 0
            check_tree(c, blocks(final))
        assert not bad_blocks(storage, blocks(final))
    finally:
        if writer is not None:
            writer.kill()


# Fills the three pools: FULL 8 = 4 x 2, SWA 4 = 2 x 2, Mamba 2. Each pool evicts [1, 2] first,
# so reusing one of its FULL slots also drops its SWA window and Mamba state with the cut node.
SEED = [([1, 2], (SWA, MAMBA)), ([3, 4], (SWA,)), ([5, 6], (MAMBA,)), ([7, 8], ())]
NAMES = {FULL: "full", SWA: "swa", MAMBA: "mamba"}


def meta(storage):
    w = SlotMetaWriter(storage.meta)
    return {(k, s): w.read(k, s) for k in (FULL, SWA, MAMBA) for s in range(storage.counts[int(k)])}


@pytest.mark.parametrize("kind", NAMES, ids=list(NAMES.values()))
@pytest.mark.parametrize("point", ["invalid", "partial", "data", "published", "pqp"])
def test_writer_killed_while_reusing_a_slot(cfg, storage, kind, point):
    with running(cfg, storage.geometry()) as (_, c):
        for hashes, aux in SEED:
            for k in (FULL, *aux):
                storage.put(c, hashes, k)
    saved = checkpoint(cfg).read_bytes()
    before = meta(storage)
    with crash_server(cfg, storage):
        proc = subprocess.run([sys.executable, str(HERE / "persist_client.py"), cfg.persist_dir,
                               cfg.name, point, str(int(kind))], timeout=15)
        assert proc.returncode == -signal.SIGKILL
    after = meta(storage)
    changed = [key for key in before if after[key] != before[key]]
    assert len(changed) == 1 and changed[0][0] == kind
    assert after[changed[0]] == (900 if point == "published" else 0)
    _, _, records = decode(saved)
    held = blocks(records)
    # The checkpoint holds the reused slot with its old hash.
    assert [p[-1] for k, s, p in held if (k, s) == changed[0]] == [before[changed[0]]]

    want, mismatched = expected(records, storage.meta)
    assert mismatched == [int(k == kind) for k in (FULL, SWA, MAMBA)]
    with running(cfg, storage.geometry()) as (s, c):
        assert s.stats()["persist"]["restore_dropped_blocks"] == len(held) - len(want) > 0
        check_tree(c, want)
    _, _, now = decode(checkpoint(cfg).read_bytes())
    got = blocks(now)
    assert got and Counter(got) == Counter(want)
    assert not bad_blocks(storage, got)
    print(f"\n{NAMES[kind]}/{point}: checkpoint FULL/SWA/MAMBA {per_pool(held)}, restored "
          f"{per_pool(got)}, dropped for their meta {mismatched}, bad 0")
