# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A writer that keeps inserting into full FULL, SWA and Mamba pools, so allocation evicts and
slots are rewritten all the time. Run as `persist_workload.py <dir> <name> <ctl> [--post]`.

It pins the CONTROL prefixes whole and the FULL blocks of the ANCHORS, writes <ctl>/ready and
goes on at RATE operations per second, writing the number done to <ctl>/ops after each. When the
index is replaced it follows the restart procedure of docs/api.md: it stops, drops every
reference to the old index, writes <ctl>/detached, configures a new client, writes
<ctl>/reattached and waits for <ctl>/go. After that, or at once with --post, it runs POST_OPS
operations at full speed, writes <ctl>/done.json and exits.
"""

import ctypes
import gc
import json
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
# Their FULL blocks stay; their SWA cells and Mamba states are evicted, rewritten and added again.
ANCHORS = [np.arange(10 * k, 10 * k + 4, dtype=np.uint64) for k in (4, 5, 6)]
STEMS = 6
WARMUP, RATE, POST_OPS = 60, 5, 200
POLL_S = 0.05


def prefix(i):
    """Two stem blocks shared by every STEMS-th prefix, then one to three blocks of its own."""
    stem = 1000 * (1 + i % STEMS)
    own = [1_000_000 + 10 * i + j for j in range(1 + i * 7 % 3)]
    return np.asarray([stem, stem + 1] + own, dtype=np.uint64)


def add(c, storage, hashes, kind, start=0):
    n = {FULL: len(hashes) - start, SWA: 2, MAMBA: 1}[kind]
    slots = c.allocate_slots(n, kind)
    if len(slots) < n:      # FULL returns what eviction could free
        c.recycle_slots(slots, kind)
        return
    storage.write(kind, slots, hashes[len(hashes) - n:])
    r = c.insert(hashes, slots, start=start, component=kind)
    assert r.error == InsertError.OK, r.error   # a cell or state already there: insert recycles ours


def op(c, storage, i):
    hashes = prefix(i)
    q = c.query(hashes, lock=True)   # the stem must survive the tail's allocation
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
    """Pins of CONTROL and ANCHORS, inserting them first if the index has none of them."""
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
        except RuntimeError:            # no server on the socket yet
            assert time.monotonic() < deadline
            time.sleep(POLL_S)
            continue
        try:
            c.wait_ready(10)
            return c
        except (RuntimeError, TimeoutError):   # the fence timed out: configure again
            c.close()
            assert time.monotonic() < deadline


def replaced(c):
    try:
        return c.index_changed()
    except (RuntimeError, TimeoutError):   # no reply is not a replacement
        return False


def count(ctl, i):
    (ctl / "ops.tmp").write_text(str(i))
    os.replace(ctl / "ops.tmp", ctl / "ops")


def wait_file(path, timeout=60):
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"no {path}"
        time.sleep(POLL_S)


def main(directory, name, ctl, post=False):
    # Die with the test, also when it blocks on the tree lock of a killed server.
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    if os.getppid() != int(os.environ.get("PERSIST_WORKLOAD_PARENT", os.getppid())):
        sys.exit("the test exited")
    ctl = Path(ctl)
    storage = Storage(directory)
    geometry = storage.geometry()
    c = connect(name, geometry)
    pins = pin_control(c, storage)
    (ctl / "ready").touch()
    i, polled, left, reattached = 0, 0.0, POST_OPS if post else None, 0
    while left != 0:
        if left is None and time.monotonic() - polled >= POLL_S:
            polled = time.monotonic()
            if replaced(c):
                c.close()
                del c, pins
                gc.collect()
                (ctl / "detached").touch()
                c = connect(name, geometry)
                (ctl / "reattached").write_text(c.info.index_id)
                wait_file(ctl / "go")
                pins = pin_control(c, storage)
                left, reattached = POST_OPS, reattached + 1
                continue
        op(c, storage, i)
        i += 1
        count(ctl, i)
        if left is not None:
            left -= 1
        elif i > WARMUP:
            time.sleep(1 / RATE)
    for q in pins:
        q.finalize()
    (ctl / "done.json").write_text(json.dumps({"ops": i, "reattached": reattached}))
    c.close()


if __name__ == "__main__":
    main(*sys.argv[1:4], post="--post" in sys.argv[4:])
