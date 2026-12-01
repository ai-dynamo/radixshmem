# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node placement stream from the KV-event ring; wire format in docs/api.md, 5.6."""

from __future__ import annotations

import logging
import struct
import threading
from typing import Any, List

import numpy as np

log = logging.getLogger("radixshmem.kv_events")

KVEVENT_REMOVED, KVEVENT_STORED, KVEVENT_CLEARED = 0, 1, 2
_KIND_NAMES = {KVEVENT_REMOVED: "removed", KVEVENT_STORED: "stored", KVEVENT_CLEARED: "cleared"}
WIRE_VERSION = 1
MAX_HASHES_PER_BATCH = 65536
# Batches queued per subscriber; one that falls further behind loses batches.
SEND_HWM = 256


def open_socket(endpoint: str):
    """The bound PUB socket; called at server start, so missing deps or a taken port fail there."""
    import msgpack  # noqa: F401
    import zmq

    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, SEND_HWM)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.bind(endpoint)
    except Exception:
        sock.close(0)
        raise
    return sock


def records_to_events(records, overflow: bool) -> List[List[Any]]:
    """Ring records -> wire events; an overflow leads with ``cleared``."""
    events: List[List[Any]] = [["cleared", []]] if overflow else []
    for kind, hashes in records:
        name = _KIND_NAMES.get(int(kind))
        if name is None:
            continue
        signed = np.asarray(hashes, dtype=np.uint64).view(np.int64)
        events.append([name, signed.tolist()])
    return events


class KvEventPublisher:
    """Publishes each drain of ``client``'s KV-event ring as one batch, with idle heartbeats."""

    def __init__(self, client, sock, *, incarnation: str, cluster_id: str, node: int,
                 node_name: str, hash_scheme: str, block_size: int,
                 interval_s: float = 0.01, heartbeat_s: float = 1.0):
        import zmq

        if not client.kvevent_enabled():
            raise ValueError("the region has no KV-event ring; start radix-server with "
                             "--kv-events-endpoint")
        self._client = client
        self._header = {"v": WIRE_VERSION, "cluster_id": cluster_id, "node": int(node),
                        "node_name": node_name, "incarnation": incarnation,
                        "hash_scheme": hash_scheme, "block_size": int(block_size)}
        self._interval_s = interval_s
        self._heartbeat_s = heartbeat_s
        self._sock = sock
        self.endpoint = self._sock.getsockopt_string(zmq.LAST_ENDPOINT)
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="radixshmem-kv-events", daemon=True)
        self._thread.start()
        log.info("publishing node placement on %s (incarnation %s)", self.endpoint,
                 self._header["incarnation"])

    @property
    def incarnation(self) -> str:
        return self._header["incarnation"]

    def _send(self, events) -> None:
        import msgpack

        payload = dict(self._header)
        payload["events"] = events
        self._sock.send_multipart([b"", struct.pack(">Q", self._seq),
                                   msgpack.packb(payload, use_bin_type=True)])
        self._seq += 1

    def publish_once(self) -> int:
        """One drain -> at most one batch. Returns the number of hashes sent."""
        records, overflow = self._client.kvevent_drain(MAX_HASHES_PER_BATCH)
        if not records and not overflow:
            return 0
        if overflow:
            log.warning("KV-event ring lapped the publisher; announcing cleared")
        events = records_to_events(records, overflow)
        self._send(events)
        return sum(len(e[1]) for e in events)

    def _run(self) -> None:
        since_send = 0.0
        while not self._stop.wait(self._interval_s):
            try:
                if self.publish_once():
                    since_send = 0.0
                    continue
                since_send += self._interval_s
                if since_send >= self._heartbeat_s:
                    self._send([])
                    since_send = 0.0
            except Exception:  # noqa: BLE001 - the stream must outlive one bad drain
                log.exception("KV-event publish failed")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2)


__all__ = ["KvEventPublisher", "open_socket", "records_to_events", "KVEVENT_REMOVED", "KVEVENT_STORED",
           "KVEVENT_CLEARED", "WIRE_VERSION"]
