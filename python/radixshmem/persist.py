# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-node index persistence. Hold an attached client or WriterLock through the last SSD write."""

import fcntl
import json
import logging
import os
import stat

from radixshmem import _core, _geometry
from radixshmem._core import SlotMetaWriter, WriterLock

__all__ = ["create_slot_meta", "SlotMetaWriter", "WriterLock"]
log = logging.getLogger(__name__)


def create_slot_meta(path, storage_id: str, full_slots: int, swa_slots: int = 0,
                     mamba_slots: int = 0) -> None:
    """Create or replace the meta file with all slots invalid, only for new storage."""
    result = _core.create_slot_meta(os.fspath(path), storage_id, (full_slots, swa_slots, mamba_slots))
    if not result.ok:
        raise OSError(result.errno, f"create slot meta failed at {result.failed.name}", path)


class _Checkpoints:
    """One checkpoint writer per directory and stem, from start through close."""

    def __init__(self, cfg):
        self.dir = os.path.abspath(cfg.persist_dir)
        self.stem = cfg.name.lstrip("/").replace("/", "_")
        if self.stem in ("", ".", ".."):
            raise ValueError("persistence needs a nonempty checkpoint name")
        self.interval_ms = int(cfg.persist_interval_s * 1000)
        os.makedirs(self.dir, exist_ok=True)
        if _core._is_hugetlbfs(self.dir):
            raise ValueError(f"--persist-dir cannot be on hugetlbfs: {self.dir}")
        self.path = os.path.join(self.dir, self.stem + ".ckpt")
        lock = self.path + ".lock"
        # Avoid blocking on FIFOs or following symlinks.
        self._lock = open(lock, "ab", opener=lambda p, flags:
                          os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK))
        try:
            if not stat.S_ISREG(os.fstat(self._lock.fileno()).st_mode):
                raise ValueError(f"expected a regular checkpoint lock file at {lock}")
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.close()
            raise OSError(exc.errno, "cannot lock checkpoint", lock) from exc
        except ValueError:
            self.close()
            raise

    def close(self):
        self._lock.close()   # all writers must lock the same inode

    def _quarantine(self, reason):
        result = _core.quarantine_checkpoint(self.dir, self.stem)
        moved = result.ok or result.failed == _core.CheckpointIoOperation.DIR_FSYNC
        if moved:
            log.warning("Moved checkpoint %s to .bad (%s)", self.path, reason)
        if not result.ok:
            raise OSError(result.errno, f"quarantine failed at {result.failed.name}",
                          self.dir if moved else self.path)

    def _load(self, planned):
        status = _core.CheckpointLoadStatus
        result = _core.load_checkpoint(self.dir, self.stem)
        if result.status == status.ABSENT:
            return None
        if result.status == status.IO_ERROR:
            raise OSError(result.errno, result.reason, self.path)
        if result.status == status.CORRUPT:
            self._quarantine(result.reason)
            return None

        ck = result.checkpoint
        try:
            saved = json.loads(ck.geometry.decode("utf-8"))
            _geometry.validate_spec(saved)
            diffs = _geometry.diff_geometry(planned, saved, counts=True)
        except (ValueError, AttributeError, TypeError, OverflowError, RecursionError) as exc:
            self._quarantine(f"invalid geometry ({exc})")
            return None
        if diffs:
            reason = ", ".join(diffs)
            # A rollback could match the same slot and hash after another model overwrote the KV bytes.
            if _geometry.hash_scheme(planned) != _geometry.hash_scheme(saved):
                self._quarantine(reason)
            else:
                log.warning("Starting empty, checkpoint %s has different geometry (%s)", self.path, reason)
            return None
        pools = planned["pools"]
        why = ck.check_structure(*(pools.get(k, {}).get("num_slots", 0) for k in _geometry.POOL_KINDS))
        if why:
            self._quarantine(why)
            return None
        return ck

    def index(self, config, geometry, index_uuid):
        ck = self._load(geometry)
        _core._configure_persistence(config, self.dir, self.stem, self.interval_ms,
                                     json.dumps(geometry, separators=(",", ":")), index_uuid)
        index = _core.RadixServer(config)
        if ck is not None:
            _core._set_restore_source(index, ck, geometry["storage_id"], geometry["slot_meta_path"])
        return index
