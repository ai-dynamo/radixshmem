# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks a restored index against the checkpoint it came from and the storage of persist_client.

A block is (kind, slot, path). path holds the hashes from the root through the block, or through
the end of its node for a Mamba state, so a block restored under another parent does not match.
The checkpoint is decoded here from the file format, and the expected restore follows the slot
meta rules of the design (6.4 step 4) independently of C++.
"""

import os
import struct
from collections import Counter

import numpy as np

from radixshmem import COMPONENT_MASK_FULL, COMPONENT_MASK_MAMBA, COMPONENT_MASK_SWA
from radixshmem.persist import SlotMetaWriter
from persist_client import FULL, SWA, MAMBA, SIZE, payload
from test_persist_checkpoint import ROOT, crc32c

ALL = COMPONENT_MASK_FULL | COMPONENT_MASK_SWA | COMPONENT_MASK_MAMBA


def decode(data: bytes):
    """(checkpoint_seq, index_id, records); a record is (parent, hashes, full, swa, mamba)."""
    (magic, _, header_len, records_len, _, seq, index_id, nodes, total, _,
     _) = struct.unpack_from("<8sIIQQQ64sQQII", data)
    assert magic == b"RSCKPT01" and len(data) == header_len + records_len + 4
    assert struct.unpack_from("<I", data, len(data) - 4)[0] == crc32c(data[:-4])
    records, off = [], header_len
    for _ in range(nodes):
        parent, n, _, mamba, _ = struct.unpack_from("<IIQiI", data, off)
        hashes = struct.unpack_from(f"<{n}Q", data, off + 24)
        full = struct.unpack_from(f"<{n}i", data, off + 24 + 8 * n)
        swa = struct.unpack_from(f"<{n}i", data, off + 24 + 12 * n)
        records.append((parent, hashes, full, swa, mamba))
        off += 24 + 16 * n
    assert off == header_len + records_len and sum(len(r[1]) for r in records) == total
    return seq, index_id.rstrip(b"\0").decode(), records


def _paths(records):
    """For each record: (path through its last block, depth of its first block)."""
    out = []
    for parent, hashes, *_ in records:
        base = out[parent][0] if parent != ROOT else ()
        out.append((base + tuple(hashes), len(base)))
    return out


def blocks(records):
    out = []
    for (path, at), (_, _, full, swa, mamba) in zip(_paths(records), records):
        out += [(FULL, s, path[:at + i + 1]) for i, s in enumerate(full)]
        out += [(SWA, s, path[:at + i + 1]) for i, s in enumerate(swa) if s >= 0]
        if mamba >= 0:
            out.append((MAMBA, mamba, path))
    return out


def expected(records, meta_path):
    """(kept, mismatched): the blocks a restore keeps under the slot meta file as it is now, and
    per pool the blocks dropped for their own meta entry rather than with a cut node or parent."""
    w = SlotMetaWriter(meta_path)
    whole, out, mismatched = [], [], [0, 0, 0]
    for (path, at), (parent, hashes, full, swa, mamba) in zip(_paths(records), records):
        kept = 0
        if parent == ROOT or whole[parent]:
            while kept < len(hashes) and hashes[kept] and w.read(FULL, full[kept]) == hashes[kept]:
                kept += 1
            mismatched[0] += kept < len(hashes)
        whole.append(kept == len(hashes))
        out += [(FULL, full[i], path[:at + i + 1]) for i in range(kept)]
        for i in range(kept):
            if swa[i] >= 0:
                if w.read(SWA, swa[i]) == hashes[i]:
                    out.append((SWA, swa[i], path[:at + i + 1]))
                else:
                    mismatched[1] += 1
        if mamba >= 0 and whole[-1]:
            if w.read(MAMBA, mamba) == hashes[-1]:
                out.append((MAMBA, mamba, path))
            else:
                mismatched[2] += 1
    return out, mismatched


def per_pool(found):
    c = Counter(kind for kind, _, _ in found)
    return [c[FULL], c[SWA], c[MAMBA]]


def bad_blocks(storage, found):
    """The blocks whose meta entry or bytes are not those of their hash."""
    w = SlotMetaWriter(storage.meta)
    bad = []
    with storage.data.open("rb") as f:
        for kind, slot, path in found:
            data = os.pread(f.fileno(), SIZE, storage.offset(kind, slot))
            if w.read(kind, slot) != path[-1] or data != payload(kind, path[-1]):
                bad.append((kind, slot, path[-1]))
    return bad


def check_tree(client, found):
    """The live tree holds exactly `found`. Queries read back the slot of every FULL block, of
    every SWA cell in a complete window and of every Mamba state."""
    assert len({(k, s) for k, s, _ in found}) == len(found), "a slot is used twice"
    slot = {(k, p): s for k, s, p in found}
    assert len(slot) == len(found), "a path is held twice in one pool"
    d = client.dump_tree()
    assert d["torn"] == 0 and not d["truncated"]
    assert [int(d["total_blocks"]), int(d["swa_blocks"].sum()), int(d["mamba"].sum())] == per_pool(found)
    ends = np.cumsum(d["num_blocks"])
    paths = []
    for i, parent in enumerate(d["parent"]):
        own = tuple(int(h) for h in d["hashes"][ends[i] - d["num_blocks"][i]:ends[i]])
        path = (paths[parent] if parent >= 0 else ()) + own
        paths.append(path)
        if not own:
            continue
        hashes = np.asarray(path, dtype=np.uint64)
        q = client.query(hashes, update_meta=False)
        assert q.common_hit == len(path)
        assert [int(s) for _, _, run in q.full_fragments for s in run] == \
            [slot[(FULL, path[:p + 1])] for p in range(len(path))]
        for p in range(len(path) - len(own), len(path)):
            q = client.query(hashes[:p + 1], mask=COMPONENT_MASK_FULL | COMPONENT_MASK_SWA,
                             update_meta=False)
            for j, s in enumerate(q.swa_slots):
                assert int(s) == slot[(SWA, path[:q.swa_start + j + 1])]
        if d["mamba"][i]:
            q = client.query(hashes, mask=COMPONENT_MASK_FULL | COMPONENT_MASK_MAMBA,
                             update_meta=False)
            assert q.common_hit == len(path) and int(q.mamba[1]) == slot[(MAMBA, path)]
    report = client.health_report()
    assert report.ok(), report.describe()
