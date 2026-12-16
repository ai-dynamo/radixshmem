# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Force slot reuse across all pools during a server restart.

Drop the old index and pins before reconnecting. Wait for the parent's `go`
before resuming writes. With --post, run only the final burst.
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


def count(ctl, i):
    (ctl / "ops.tmp").write_text(str(i))
    os.replace(ctl / "ops.tmp", ctl / "ops")


def wait_file(path, timeout=60):
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"no {path}"
        time.sleep(POLL_S)


def main(directory, name, ctl, post=False):
    # Exit with the parent even if a dead server left the tree locked.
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
