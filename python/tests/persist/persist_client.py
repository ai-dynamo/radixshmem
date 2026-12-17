# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File-backed client for testing crashes during slot writes."""

import os
import signal
import struct
import sys
import uuid
from pathlib import Path

import numpy as np

from radixshmem import (COMPONENT_MASK_FULL, COMPONENT_MASK_MAMBA, COMPONENT_MASK_SWA,
                        ComponentType, Geometry, InsertError, RadixClient)
from radixshmem.persist import SlotMetaWriter, create_slot_meta

FULL, SWA, MAMBA = ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA
COUNTS = (8, 4, 2)
HEADER, SIZE = 32, 64


def payload(kind, h):
    return struct.pack("<QQ", int(h), int(kind)) * (SIZE // 16)


def slot_hashes(path):
    """Read v1 slot hashes by (pool, slot) independently of the writer."""
    data = Path(path).read_bytes()
    assert struct.unpack_from("<8sII", data) == (b"RSSLMETA", 1, 4096)
    result = {}
    for kind in (FULL, SWA, MAMBA):
        count, offset = struct.unpack_from("<QQ", data, 280 + 16 * int(kind))
        hashes = struct.unpack_from(f"<{count}Q", data, offset)
        result.update(((kind, i), h) for i, h in enumerate(hashes))
    return result


class Storage:
    def __init__(self, directory, create=False, counts=COUNTS):
        self.data = Path(directory) / "storage.bin"
        self.meta = str(Path(directory) / "slots.meta")
        if create:
            storage_id = uuid.uuid4().hex
            with self.data.open("wb") as f:
                f.write(storage_id.encode())
                f.truncate(HEADER + SIZE * sum(counts))
            create_slot_meta(self.meta, storage_id, *counts)
        with self.data.open("rb") as f:
            self.sid = f.read(HEADER).decode()
        self.counts = tuple(SlotMetaWriter(self.meta).num_slots)

    def offset(self, kind, slot):
        assert 0 <= slot < self.counts[int(kind)]
        return HEADER + SIZE * (sum(self.counts[:int(kind)]) + slot)

    def geometry(self):
        return Geometry(block_size=4, full_slots=self.counts[0], swa_slots=self.counts[1],
                        swa_window_blocks=2, mamba_slots=self.counts[2], storage_id=self.sid,
                        slot_meta_path=self.meta)

    def put(self, client, hashes, kind=FULL, crash=None):
        n = {FULL: len(hashes), SWA: 2, MAMBA: 1}[kind]
        slots = client.allocate_slots(n, kind)
        assert len(slots) == n
        self.write(kind, slots, hashes[-n:], crash)
        r = client.insert(np.asarray(hashes, dtype=np.uint64), slots, component=kind)
        assert r.error == InsertError.OK and not len(r.unused_slots)

    def write(self, kind, slots, hashes, crash=None):
        """Invalidate each slot before writing and publish its hash last."""
        w = SlotMetaWriter(self.meta)
        assert w.storage_id == self.sid and tuple(w.num_slots) == self.counts

        def point(where):
            if crash == where:
                os.kill(os.getpid(), signal.SIGKILL)

        with self.data.open("r+b", buffering=0) as data:
            for slot, h in zip(slots, hashes):
                slot, h = int(slot), int(h)
                pos = self.offset(kind, slot)
                if crash == "pqp":
                    # Publish Q before partially restoring P.
                    h = slot_hashes(self.meta)[kind, slot]
                    w.invalidate(kind, slot)
                    assert os.pwrite(data.fileno(), payload(kind, 900), pos) == SIZE
                    w.publish(kind, slot, 900)
                w.invalidate(kind, slot)
                point("invalid")
                b = payload(kind, h)
                assert os.pwrite(data.fileno(), b[:SIZE // 2], pos) == SIZE // 2
                point("partial")
                point("pqp")
                assert os.pwrite(data.fileno(), b[SIZE // 2:], pos + SIZE // 2) == SIZE // 2
                point("data")
                w.publish(kind, slot, h)
                point("published")

    def check(self, client, hashes, count, aux=False):
        mask = COMPONENT_MASK_FULL
        if aux:
            mask |= COMPONENT_MASK_SWA | COMPONENT_MASK_MAMBA
        q = client.query(np.asarray(hashes, dtype=np.uint64), mask=mask, update_meta=False)
        assert q.common_hit == count
        if not count:
            return
        meta = slot_hashes(self.meta)
        with self.data.open("rb") as f:
            def verify(kind, slot, h):
                assert meta[kind, int(slot)] == h
                assert os.pread(f.fileno(), SIZE, self.offset(kind, int(slot))) == payload(kind, h)
            assert sum(len(slots) for _, _, slots in q.full_fragments) == count
            for _, start, slots in q.full_fragments:
                for i, slot in enumerate(slots):
                    verify(FULL, slot, hashes[start + i])
            if aux:
                assert len(q.swa_slots) == 2
                for slot, h in zip(q.swa_slots, hashes[count-2:count]):
                    verify(SWA, slot, h)
                verify(MAMBA, q.mamba[1], hashes[count - 1])


if __name__ == "__main__":
    # Reuse one slot and crash at the requested write step.
    directory, name, point, *pool = sys.argv[1:]
    kind = ComponentType(int(pool[0])) if pool else FULL
    storage = Storage(directory)
    client = RadixClient(name, storage.geometry())
    client.wait_ready(10)
    storage.put(client, [900, 901] if kind == SWA else [900], kind, crash=point)
    raise AssertionError("kill point was not reached")
