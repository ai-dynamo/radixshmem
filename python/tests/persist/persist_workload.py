# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse slots in all pools across a server restart and wait for the parent to audit recovery."""

import ctypes
import gc
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

from radixshmem import InsertError, RadixClient
from persist_audit import ALL
from persist_client import Storage, FULL, SWA, MAMBA

COUNTS = (64, 12, 6)
CONTROL = [np.arange(10 * k, 10 * k + 4, dtype=np.uint64) for k in (1, 2, 3)]
# Pin only FULL so SWA and Mamba slots can be reused.
ANCHORS = [np.arange(10 * k, 10 * k + 4, dtype=np.uint64) for k in (4, 5, 6)]
STEMS = 6
WARMUP, RATE, POST_OPS = 60, 5, 200
POLL_S = 0.05


def prefix(i):
    """Share two blocks every STEMS prefixes, then add a unique suffix."""
    stem = 1000 * (1 + i % STEMS)
    own = [1_000_000 + 10 * i + j for j in range(1 + i * 7 % 3)]
    return np.asarray([stem, stem + 1] + own, dtype=np.uint64)


def add(c, storage, hashes, kind, start=0):
    n = {FULL: len(hashes) - start, SWA: 2, MAMBA: 1}[kind]
    slots = c.allocate_slots(n, kind)
    if len(slots) < n:  # FULL can return a partial allocation
        c.recycle_slots(slots, kind)
        return
    storage.write(kind, slots, hashes[len(hashes) - n:])
    r = c.insert(hashes, slots, start=start, component=kind)
    assert r.error == InsertError.OK, r.error  # insert recycles duplicate slots


def op(c, storage, i):
    hashes = prefix(i)
    q = c.query(hashes, lock=True)  # pin the stem during allocation
    try:
        if q.common_hit < len(hashes):
            add(c, storage, hashes, FULL, int(q.common_hit))
    finally:
        q.finalize()
    if i % 2 == 0:
        add(c, storage, hashes, SWA)
    if i % 3 == 0:
        add(c, storage, hashes, MAMBA)
    if i % 5 == 0:
        anchor = ANCHORS[i // 5 % len(ANCHORS)]
        add(c, storage, anchor, SWA)
        add(c, storage, anchor, MAMBA)


def pin_control(c, storage):
    """Seed missing control paths and pin them across evictions."""
    if not c.query(CONTROL[0], update_meta=False).common_hit:
        for hashes in CONTROL + ANCHORS:
            for kind in (FULL, SWA, MAMBA):
                add(c, storage, hashes, kind)
    pins = [c.query(h, mask=ALL, lock=True) for h in CONTROL]
    pins += [c.query(h, lock=True) for h in ANCHORS]
    assert [int(q.common_hit) for q in pins] == [len(h) for h in CONTROL + ANCHORS]
    return pins


def connect(name, geometry, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        try:
            c = RadixClient(name, geometry)
        except RuntimeError:
            assert time.monotonic() < deadline
            time.sleep(POLL_S)
            continue
        try:
            c.wait_ready(10)
            return c
        except (RuntimeError, TimeoutError):  # retry after a fence timeout
            c.close()
            assert time.monotonic() < deadline


def replaced(c):
    try:
        return c.index_changed()
    except (RuntimeError, TimeoutError):  # wait for a confirmed index change
        return False


def wait_file(path, timeout=60):
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"no {path}"
        time.sleep(POLL_S)


def main(directory, name, ctl):
    # Exit with the parent even if a dead server left the tree locked.
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    if os.getppid() != int(os.environ.get("PERSIST_WORKLOAD_PARENT", os.getppid())):
        sys.exit("the test exited")
    ctl = Path(ctl)
    storage = Storage(directory)
    geometry = storage.geometry()
    c = connect(name, geometry)
    pins = pin_control(c, storage)
    old_id = c.info.index_id
    for i in range(WARMUP):
        op(c, storage, i)
    (ctl / "ready").touch()
    i = WARMUP
    while not replaced(c):
        op(c, storage, i)
        i += 1
        time.sleep(1 / RATE)

    c.close()
    del c, pins
    gc.collect()
    c = connect(name, geometry)
    assert c.info.index_id and c.info.index_id != old_id
    (ctl / "reattached").touch()
    wait_file(ctl / "go")
    pins = pin_control(c, storage)
    for j in range(i, i + POST_OPS):
        op(c, storage, j)
    for q in pins:
        q.finalize()
    c.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])
