# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure slot metadata writes and optionally the FlexKV SSD restart path."""

import argparse
import math
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np

from radixshmem import ComponentType, ServerConfig
from radixshmem.persist import SlotMetaWriter, create_slot_meta


def measure_meta(directory, rounds):
    count, batch, size = 8192, 16, 16384
    path = str(directory / "slots.meta")
    create_slot_meta(path, "bench", count, 0, 0)
    meta = SlotMetaWriter(path)
    full = ComponentType.FULL
    hashes = np.arange(1, count + 1, dtype=np.uint64)
    payload = b"x" * size
    initial = b"0" * size
    with tempfile.TemporaryFile(dir=directory) as data:
        fd = data.fileno()
        for slot in range(count):
            if os.pwrite(fd, initial, slot * size) != size:
                raise IOError("short warm-up write")
            meta.invalidate(full, slot)
        os.fsync(fd)
        for pattern in ("sequential", "shuffled"):
            ids = np.arange(count, dtype=np.int32)
            if pattern == "shuffled":
                np.random.default_rng(17).shuffle(ids)
            groups = [(g, hashes[g]) for g in ids.reshape(-1, batch)]
            modes = ["data", "meta", "both"]
            for trial in range(1, rounds + 1):
                for mode in modes:
                    write_meta, write_data = mode != "data", mode != "meta"
                    samples = []
                    for slots, values in groups:
                        start = now()
                        if write_meta:
                            for slot in slots:
                                meta.invalidate(full, int(slot))
                        if write_data:
                            for slot in slots:
                                if os.pwrite(fd, payload, int(slot) * size) != size:
                                    raise IOError("short data write")
                        if write_meta:
                            for slot, h in zip(slots, values):
                                meta.publish(full, int(slot), int(h))
                        samples.append(now() - start)
                    p99 = sorted(samples)[math.ceil(0.99 * len(samples)) - 1]
                    print(f"client pattern={pattern} mode={mode} trial={trial} batch={batch} "
                          f"slot_us={sum(samples) / count / 1e3:.5f} batch_p99_us={p99 / 1e3:.5f}")
                modes = modes[1:] + modes[:1]
            for slot in range(count):
                assert meta.read(full, slot) == int(hashes[slot])
                assert os.pread(fd, size, slot * size) == payload


def hold_write(t, engine, disk, clients, pool, release):
    graph, _, handle, callbacks, _ = engine.put(13, *t.request(200), 0)
    ops = list(graph._op_map.values())
    for op in ops:
        if op.transfer_type == t.T.D2H:
            disk[op.pool_id].cpu_blocks.view(t.torch.uint8)[op.dst_block_ids] = 41
            callbacks[op.op_id]()
    writes = [op for op in ops if op.transfer_type == t.T.H2DISK]
    for op in writes[:-1]:
        t.transfer(disk[op.pool_id], op)
        callbacks[op.op_id](t.CompletedOp(graph.graph_id, op.op_id))
    last = writes[-1]
    worker = disk[last.pool_id]
    issue = worker._issue_ssd_transfer
    entered = Event()

    def hold(*args):
        entered.set()
        if not release.wait(20):
            raise TimeoutError("SSD transfer was never released")
        return issue(*args)

    clients.enter_context(patch.object(worker, "_issue_ssd_transfer", hold))
    future = pool.submit(t.transfer, worker, last)
    if not entered.wait(5):
        raise TimeoutError("worker did not enter SSD I/O")

    def complete():
        future.result(timeout=10)
        callbacks[last.op_id](t.CompletedOp(graph.graph_id, last.op_id))
        handle()

    return complete


def restart(t, directory, delay, swa, trial):
    name = "/bench_persist_" + uuid.uuid4().hex
    cfg = ServerConfig(name=name, persist_dir=str(directory / "ckpt"),
                       persist_interval_s=600, background_evict_ratio=0)
    release, detected = Event(), Event()
    stamps = {}
    with ExitStack() as clients, ThreadPoolExecutor(1) as pool:
        for suffix in ("", ".sock", ".lock"):
            clients.callback(Path("/dev/shm" + name + suffix).unlink, missing_ok=True)
        try:
            with t.cli_server(cfg, directory):
                engine = clients.enter_context(t.planner(cfg, directory, swa=swa))
                disk = clients.enter_context(t.workers(engine))
                saved = t.seed(engine, disk)
                t.wait_for(lambda: t.checkpoint_ready(cfg))
                old = engine.ssd_cache_engine
                changed, close = old.client.index_changed, old.close

                def watch():
                    if not changed():
                        return False
                    stamps["detect"] = now()
                    detected.set()
                    return True

                def drop():
                    close()
                    stamps["close"] = now()

                clients.enter_context(patch.object(old.client, "index_changed", watch))
                clients.enter_context(patch.object(old, "close", drop))
                if delay >= 0:
                    complete = hold_write(t, engine, disk, clients, pool, release)
                elif swa == 8:
                    t.put(engine, disk, 200)
            killed = now()
            assert t.checkpoint_ready(cfg), "the next checkpoint overtook the kill"
            fresh = clients.enter_context(t.server(cfg))
            geo = t.boot.ssd_index_geometry(engine.cache_config)
            start = now()
            fresh.configure(geo)
            if not detected.wait(10):
                raise TimeoutError("client did not detect replacement")
            if delay >= 0:
                time.sleep(delay / 1000)
                assert fresh.mode == "configuring" and engine._ssd_recovery.active == 1
        finally:
            release.set()
        if delay >= 0:
            complete()
        fresh.wait_ready(10)
        ready = now()
        t.wait_for(lambda: engine.ssd_cache_engine is not old)
        assert old.client is None and fresh.stats()["total_blocks"] == 12
        dropped = fresh.stats()["persist"]["restore_dropped_blocks"]
        if swa == 8:
            assert dropped == 4
            t.read(engine, disk, 100, saved[100])
        else:
            assert dropped == 0
            t.verify(engine, disk, saved)
        print(f"fence delay_ms={delay} swa={swa} trial={trial} dropped={dropped} "
              f"detect_ms={(stamps['detect'] - killed) / 1e6:.5f} "
              f"release_ms={(stamps['close'] - stamps['detect']) / 1e6:.5f} "
              f"ready_ms={(ready - start) / 1e6:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("rounds", type=int)
    parser.add_argument("--flexkv", action="store_true", help="run only the FlexKV restart measurements")
    args = parser.parse_args()
    if args.rounds <= 0 or not __debug__:
        parser.error("use positive rounds and enable Python assertions")
    if args.flexkv:
        import test_ssd_persistence as t

        for trial in range(1, args.rounds + 1):
            for delay, swa in ((-1, 16), (0, 16), (50, 16), (250, 16), (-1, 8), (50, 8)):
                with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
                    restart(t, Path(tmp), delay, swa, trial)
    else:
        with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
            measure_meta(Path(tmp), args.rounds)


if __name__ == "__main__":
    main()
