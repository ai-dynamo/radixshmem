# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint bindings: load_checkpoint, LoadedCheckpoint.check_structure, quarantine_checkpoint.

The files are encoded here from the checkpoint format (fixed 128-byte header, geometry, records,
CRC32C trailer), independently of the C++ encoder.
"""

import errno
import os
import struct

from radixshmem import _core

S = _core.CheckpointLoadStatus
ROOT = 0xFFFFFFFF
STEM = "idx"


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def pack_record(parent, hashes, full, swa, mamba=-1, age_ns=0):
    n = len(hashes)
    return (struct.pack("<IIQiI", parent, n, age_ns, mamba, 0)
            + struct.pack(f"<{n}Q", *hashes)
            + struct.pack(f"<{n}i", *full)
            + struct.pack(f"<{n}i", *swa))


def encode(geometry: bytes, records, index_id=b"node-a", seq=7, created_ms=1234) -> bytes:
    body = b"".join(pack_record(*r) for r in records)
    header_len = (128 + len(geometry) + 7) & ~7
    head = struct.pack("<8sIIQQQ64sQQII", b"RSCKPT01", 1, header_len, len(body), created_ms, seq,
                       index_id, len(records), sum(len(r[1]) for r in records), len(geometry), 0)
    assert len(head) == 128
    data = (head + geometry).ljust(header_len, b"\0") + body
    return data + struct.pack("<I", crc32c(data))


# The design's example tree: A [h1 h2 h3] with children B and C, and D; a 1-block SWA window.
EXAMPLE = [
    (ROOT, [11, 12, 13], [995, 996, 997], [-1, -1, -1], -1, 2_000_000_000),
    (0, [14, 15], [998, 999], [-1, 99], -1, 5_000_000_000),
    (0, [16], [994], [98], -1, 2_000_000_000),
    (ROOT, [17, 18], [992, 993], [-1, 97], -1, 9_000_000_000),
]
# Not a multiple of 8, so the header has zero padding; non-ASCII, so the bytes must pass unchanged.
GEOMETRY = '{"block_size": 16, "storage_id": "存储-1"}'.encode()


def write(tmp_path, data: bytes, name=STEM + ".ckpt"):
    (tmp_path / name).write_bytes(data)


def test_crc32c_helper():
    assert crc32c(b"123456789") == 0xE3069283


def test_absent(tmp_path):
    r = _core.load_checkpoint(str(tmp_path), STEM)
    assert r.status == S.ABSENT and r.checkpoint is None and r.errno == 0


def test_ok_header_and_geometry(tmp_path):
    data = encode(GEOMETRY, EXAMPLE)
    assert len(GEOMETRY) % 8 != 0
    write(tmp_path, data)
    r = _core.load_checkpoint(str(tmp_path), STEM)
    assert r.status == S.OK and r.reason == ""
    ck = r.checkpoint
    assert ck.geometry == GEOMETRY
    h = ck.header
    assert (h.format_version, h.header_len) == (1, (128 + len(GEOMETRY) + 7) & ~7)
    assert (h.records_len, h.node_count, h.block_count) == (224, 4, 8)
    assert (h.index_id, h.checkpoint_seq, h.created_ms) == ("node-a", 7, 1234)
    assert ck.file_size == len(data)
    assert not ck.structure_checked and ck.num_records == 0

    assert ck.check_structure(1000, 100, 0) == ""
    assert ck.structure_checked and ck.num_records == 4
    # The object owns the bytes: it outlives the file.
    os.unlink(tmp_path / (STEM + ".ckpt"))
    assert ck.geometry == GEOMETRY


def test_check_structure_reasons(tmp_path):
    write(tmp_path, encode(GEOMETRY, EXAMPLE))
    ck = _core.load_checkpoint(str(tmp_path), STEM).checkpoint
    why = ck.check_structure(997, 100)   # full slot 997 is outside [0, 997)
    assert "FULL slot 997 is outside [0, 997)" in why
    assert not ck.structure_checked and ck.num_records == 0
    assert "outside [0, 0)" in ck.check_structure(1000)   # SWA cells without an SWA pool
    assert ck.check_structure(full_slots=1000, swa_slots=100) == ""
    assert ck.num_records == 4

    dup = [EXAMPLE[0], (0, [14, 15], [998, 995], [-1, 99], -1, 0)]
    write(tmp_path, encode(GEOMETRY, dup))
    ck = _core.load_checkpoint(str(tmp_path), STEM).checkpoint
    assert "appears twice" in ck.check_structure(1000, 100)


def test_check_structure_mamba_pool(tmp_path):
    recs = [EXAMPLE[0], (0, [14, 15], [998, 999], [-1, 99], 3, 0)]
    write(tmp_path, encode(GEOMETRY, recs))
    ck = _core.load_checkpoint(str(tmp_path), STEM).checkpoint
    assert "MAMBA slot 3 is outside [0, 3)" in ck.check_structure(1000, 100, 3)
    assert ck.check_structure(1000, 100, 4) == ""
    assert ck.check_structure(full_slots=1000, swa_slots=100, mamba_slots=4) == ""


def test_index_id_not_utf8(tmp_path):
    write(tmp_path, encode(GEOMETRY, EXAMPLE, index_id=b"node-\xff"))
    h = _core.load_checkpoint(str(tmp_path), STEM).checkpoint.header
    assert h.index_id == "node-\ufffd"


def test_empty_checkpoint(tmp_path):
    write(tmp_path, encode(b"{}", []))
    ck = _core.load_checkpoint(str(tmp_path), STEM).checkpoint
    assert ck.header.node_count == 0 and ck.geometry == b"{}"
    assert ck.check_structure(8) == "" and ck.num_records == 0


def test_corrupt_then_quarantine(tmp_path):
    data = bytearray(encode(GEOMETRY, EXAMPLE))
    data[200] ^= 1
    write(tmp_path, bytes(data))
    r = _core.load_checkpoint(str(tmp_path), STEM)
    assert r.status == S.CORRUPT and r.checkpoint is None and "crc32c" in r.reason

    q = _core.quarantine_checkpoint(str(tmp_path), STEM)
    assert q.ok and q.failed == _core.CheckpointIoOperation.NONE and q.errno == 0
    assert not (tmp_path / (STEM + ".ckpt")).exists()
    assert (tmp_path / (STEM + ".ckpt.bad")).read_bytes() == bytes(data)
    assert _core.load_checkpoint(str(tmp_path), STEM).status == S.ABSENT

    write(tmp_path, encode(GEOMETRY, EXAMPLE)[:-1])   # truncated
    r = _core.load_checkpoint(str(tmp_path), STEM)
    assert r.status == S.CORRUPT and "file size" in r.reason


def test_quarantine_without_file(tmp_path):
    q = _core.quarantine_checkpoint(str(tmp_path), STEM)
    assert not q.ok and q.failed == _core.CheckpointIoOperation.RENAME
    assert q.errno == errno.ENOENT


def test_io_error_on_non_regular_file(tmp_path):
    (tmp_path / (STEM + ".ckpt")).mkdir()
    r = _core.load_checkpoint(str(tmp_path), STEM)
    assert r.status == S.IO_ERROR and r.checkpoint is None
    assert r.errno == errno.EINVAL and "not a regular file" in r.reason


def test_io_error_on_missing_dir(tmp_path):
    r = _core.load_checkpoint(str(tmp_path / "missing"), STEM)
    assert r.status == S.IO_ERROR and r.errno == errno.ENOENT


def test_leftover_tmp_is_removed(tmp_path):
    write(tmp_path, b"partial", name=STEM + ".ckpt.tmp")
    write(tmp_path, encode(GEOMETRY, EXAMPLE))
    r = _core.load_checkpoint(str(tmp_path), STEM)
    assert r.status == S.OK
    assert not (tmp_path / (STEM + ".ckpt.tmp")).exists()


def test_health_report_has_checkpoint_counters():
    cfg = _core.ShmConfig()
    cfg.max_nodes = 64
    cfg.max_blocks = 64
    cfg.hugepage_path = ""
    srv = _core.RadixServer("/py_persist_health", cfg)   # persistence off
    try:
        p = srv.health_report().persist
        assert (p.written, p.failed, p.failed_in_row, p.last_errno,
                p.restore_dropped_blocks) == (0, 0, 0, 0, 0)
    finally:
        del srv
