#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two radix-server processes on one host, each owning index + SlotStore +
transfer engine; a client configures node0, node1 takes the geometry from
etcd, then a client on node1 pulls node0's blocks with concurrent
pull_async() jobs. Then node0 is killed between node1's query and its read:
the failed read must hand node1's staging slots back. Last, node0 restarts
(twice) under its name: node1's first pull from each new run reads the new
data segment, not the one it opened before.

    python3 test_p2p_pull.py [--index-dev mlx5_bond_0] [--transfer-dev mlx5_bond_0] [--gid-idx 3]

Needs etcd, an RDMA device and the Mooncake backend; exits 77 when missing.
RADIXSHMEM_TEST_LEASE_S=45 sleeps that long before the reader attaches, past the
etcd lease TTL, to prove the lease keepalive. Clients are re-exec'd, never
forked (the etcd Go runtime and ibverbs do not survive fork()).
"""

import argparse
import glob
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

from test_cluster import prerequisite_error

NAME = "/py_p2p"
PREFIXES = 8
PREFIX_LEN = 32
SLOT_BYTES = 65536


def _pattern(k: int, i: int) -> bytes:
    return (struct.pack("<i", k * 1000 + i * 7 + 3) * (SLOT_BYTES // 4))[:SLOT_BYTES]


def client_main(role: str, endpoint: str, gate: str = "") -> int:
    import numpy as np
    import radixshmem

    c = radixshmem.RadixClient(NAME, endpoint=endpoint)
    assert c.geometry["pools"]["full"]["slot_bytes"] == SLOT_BYTES
    out = {"role": role, "rank": c.rank(), "world_size": c.world_size(), "mode": c.info.mode}
    hs = [radixshmem.compute_hashes(np.arange(1000 * (k + 1), 1000 * (k + 1) + PREFIX_LEN, dtype=np.int64), 1)
          for k in range(PREFIXES)]
    if role == "writer":
        errors = set()
        for k, h in enumerate(hs):
            slots = c.allocate_slots(PREFIX_LEN)
            for i, s in enumerate(slots):
                c.slot_view(int(s))[:] = _pattern(k, i)
            errors.add(str(c.insert(h, slots).error))
        c.flush()
        out["insert_errors"] = sorted(errors)
    elif role == "scattered":
        slots = c.allocate_slots(2 * PREFIX_LEN)    # every other slot: a read of it is many ranges
        c.recycle_slots(np.ascontiguousarray(slots[1::2]))
        out["insert_errors"] = [str(c.insert(_doomed_hashes(), np.ascontiguousarray(slots[::2])).error)]
        c.flush()
    elif role == "doomed":
        submit, complete, errors = c._t.submit, c._complete, []

        def gated(items, timeout_ms):
            open(gate + ".submit", "w").close()
            while not os.path.exists(gate + ".killed"):
                time.sleep(0.05)
            return submit(items, timeout_ms)

        def recorded(job, replies):
            errors.extend(rep[3] for rep in replies)
            complete(job, replies)

        c._t.submit, c._complete = gated, recorded
        job = c.pull_async(_doomed_hashes())
        r = job.wait(120)
        r.finalize()
        health, deadline = -1, time.monotonic() + 60
        while health != 0 and time.monotonic() < deadline:
            time.sleep(0.5)
            health = int(c.check_health())
        out.update(planned=job.planned_hit, hit=r.common_hit, errors=errors, health=health,
                   report=c.health_report().describe().strip())
    elif role.startswith("rewriter:"):   # a prefix on the restarted node's new run
        base = int(role.split(":")[1])
        slots = c.allocate_slots(PREFIX_LEN)
        for i, s in enumerate(slots):
            c.slot_view(int(s))[:] = _pattern(base, i)
        out["insert_errors"] = [str(c.insert(_restart_hashes(base), slots).error)]
        c.flush()
    elif role.startswith("first_pull:"):
        base = int(role.split(":")[1])
        t0 = time.monotonic()
        r = c.pull_async(_restart_hashes(base)).wait(60)
        out.update(secs=time.monotonic() - t0, hit=r.common_hit, remote_blocks=r.remote_blocks,
                   bytes_ok=sum(bytes(c.slot_view(int(s))) == _pattern(base, i) for i, s in enumerate(r.full_slots)))
        r.finalize()
    elif role == "reader":
        jobs = [c.pull_async(h) for h in hs]
        results = [j.wait(120) for j in jobs]
        out.update(hits=sum(r.common_hit for r in results),
                   remote_blocks=sum(r.remote_blocks for r in results),
                   source_ranks=sorted({r.source_rank for r in results}),
                   bytes_ok=sum(bytes(c.slot_view(int(s))) == _pattern(k, i)
                                for k, r in enumerate(results) for i, s in enumerate(r.full_slots)))
        for r in results:
            r.finalize()
        out["local_hit_after"] = sum(int(c.query(h, local_only=True, update_meta=False).common_hit)
                                     for h in hs)
        src, left, deadline = results[0].source_rank, -1, time.monotonic() + 10
        while left != 0 and time.monotonic() < deadline:
            left = sum(int(c.remote_query(src, h, False, False).total_hit_length) for h in hs)
            time.sleep(0.05)
        out["source_hit_after"] = left
    elif role == "health":
        out["health"] = int(c.check_health())
        out["report"] = c.health_report().describe().strip()
    print("RESULT " + json.dumps(out), flush=True)
    c.close()
    return 0


def _restart_hashes(base):
    import numpy as np
    import radixshmem

    return radixshmem.compute_hashes(np.arange(base * 1000, base * 1000 + PREFIX_LEN, dtype=np.int64), 1)


def _doomed_hashes():
    import numpy as np
    import radixshmem

    return radixshmem.compute_hashes(np.arange(90000, 90000 + PREFIX_LEN, dtype=np.int64), 1)


# ------------------------------------------------------------ orchestrator

def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_etcd(workdir):
    cport, pport = free_port(), free_port()
    proc = subprocess.Popen(
        ["etcd", "--name", "p2p", "--data-dir", os.path.join(workdir, "etcd-data"),
         "--listen-client-urls", f"http://127.0.0.1:{cport}",
         "--advertise-client-urls", f"http://127.0.0.1:{cport}",
         "--listen-peer-urls", f"http://127.0.0.1:{pport}",
         "--initial-advertise-peer-urls", f"http://127.0.0.1:{pport}",
         "--initial-cluster", f"p2p=http://127.0.0.1:{pport}"],
        stdout=open(os.path.join(workdir, "etcd.log"), "wb"), stderr=subprocess.STDOUT)
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("etcd died during startup")
        try:
            with socket.create_connection(("127.0.0.1", cport), timeout=0.5):
                return proc, cport
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("etcd did not come up")


def read(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def wait_log(logs, procs, needle, timeout):
    deadline = time.time() + timeout
    pending = set(range(len(logs)))
    while pending and time.time() < deadline:
        for i in list(pending):
            if procs[i].poll() is not None:
                raise RuntimeError(f"server {i} exited (rc={procs[i].returncode}):\n{read(logs[i])[-3000:]}")
            if needle in read(logs[i]):
                pending.discard(i)
        time.sleep(0.2)
    if pending:
        raise RuntimeError(f"timeout waiting for {needle!r} on {sorted(pending)}:\n"
                           + read(logs[sorted(pending)[0]])[-3000:])


def start_client(role, endpoint, *extra):
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--client", role, endpoint, *extra],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def client_result(p, role, timeout=240):
    out, err = p.communicate(timeout=timeout)
    lines = [l for l in out.splitlines() if l.startswith("RESULT ")]
    if not lines:
        raise RuntimeError(f"client {role} rc={p.returncode}\nstdout:\n{out}\nstderr:\n{err[-3000:]}")
    return json.loads(lines[0][len("RESULT "):])


def run_clients(roles_endpoints, timeout=240):
    procs = [start_client(role, ep) for role, ep in roles_endpoints]
    return [client_result(p, role, timeout) for p, (role, _) in zip(procs, roles_endpoints)]


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok  {msg}")


def orchestrate(a) -> int:
    import radixshmem

    missing = prerequisite_error(a.index_dev, a.transfer_dev)
    if missing:
        print(f"SKIP: {missing}")
        return 77
    workdir = tempfile.mkdtemp(prefix="radixshmem-p2p-")
    cluster_id = f"p2p{os.getpid()}"
    etcd_proc, servers, logs, cmds = None, [], [], []
    try:
        etcd_proc, cport = start_etcd(workdir)
        registry = f"etcd://127.0.0.1:{cport}"
        endpoints = [f"unix://{workdir}/node{i}.sock" for i in range(2)]
        print(f"etcd on {registry}   logs in {workdir}")

        print("\n[1] two radix-server processes, index + data plane, no geometry on the command line")
        for i in range(2):
            logs.append(os.path.join(workdir, f"server{i}.log"))
            cmd = [sys.executable, "-m", "radixshmem.cli", "--name", NAME, "--node-name", f"node{i}",
                   "--data-name", f"{NAME}_data{i}", "--data-bytes", "64M", "--no-prefault",
                   "--endpoint", endpoints[i], "--registry", registry, "--cluster-id", cluster_id,
                   "--expected-min-nodes", "2", "--rpc-address", "0.0.0.0", "--transfer-ip", "127.0.0.1",
                   "--bootstrap-timeout", str(a.bootstrap_timeout),
                   "--background-evict-ratio", "0"]
            cmd += [f"--transfer-dev={d}" for d in a.transfer_dev]
            cmds.append(cmd)
            servers.append(subprocess.Popen(cmd, stdout=open(logs[i], "wb"), stderr=subprocess.STDOUT,
                                            env=dict(os.environ, PYTHONUNBUFFERED="1")))
        try:
            wait_log(logs, servers, "Waiting for a client's geometry", 60)
        except RuntimeError as e:
            if "transfer backend" in str(e) and "unavailable" in str(e):
                print("SKIP: Mooncake transfer backend unavailable")
                return 77
            raise
        # this process only talks gRPC: a client that never calls the index never attaches shm
        probes = [radixshmem.RadixClient(NAME, endpoint=ep) for ep in endpoints]
        for i, cl in enumerate(probes):
            check(cl.info.mode == "waiting" and cl.info.geometry is None, f"node{i} is waiting for a geometry")

        print("\n[2] a client brings node0 the geometry; node1 takes it from etcd; the cluster forms")
        cl0 = radixshmem.RadixClient(NAME, radixshmem.Geometry(block_size=1, full_slot_bytes=SLOT_BYTES),
                                   endpoint=endpoints[0])
        info = cl0.info
        check(info.mode == "configuring" and info.geometry["pools"]["full"]["num_slots"] == (64 << 20) // SLOT_BYTES,
              f"the constructor returned at once with {info.geometry['pools']['full']['num_slots']} planned FULL slots")
        wait_log(logs, servers, "Cluster ready", a.bootstrap_timeout + 30)
        for i, cl in enumerate(probes):
            info = cl.wait_ready(10)
            check(info.mode == "ready" and info.geometry["pools"]["full"]["slot_bytes"] == SLOT_BYTES,
                  f"node{i} is ready with the client's slot shape")
            cl.close()
        cl0.close()
        ranks = [int(read(l).split("rank=")[1].split("/")[0]) for l in logs]
        check(sorted(ranks) == [0, 1], f"etcd handed out ranks {ranks}")
        try:
            radixshmem.RadixClient(NAME, radixshmem.Geometry(block_size=2, full_slot_bytes=SLOT_BYTES),
                                 endpoint=endpoints[1])
        except radixshmem.GeometryMismatch as e:
            check("block_size" in str(e), f"node1 refuses another geometry ({e})")
        else:
            raise AssertionError("node1 accepted a conflicting geometry")

        print(f"\n[3] writer on node0 fills slots and publishes {PREFIXES} prefixes")
        w, = run_clients([("writer", endpoints[0])])
        print(f"  {w}")
        check(w["insert_errors"] == ["InsertError.OK"] and w["mode"] == "ready", "writer inserted")

        lease_s = float(os.environ.get("RADIXSHMEM_TEST_LEASE_S", "0"))
        if lease_s > 0:
            print(f"\n[3b] sleeping {lease_s:.0f}s past the etcd lease TTL")
            time.sleep(lease_s)

        total = PREFIXES * PREFIX_LEN
        print(f"\n[4] reader on node1 pulls them with {PREFIXES} concurrent pull_async jobs")
        r, = run_clients([("reader", endpoints[1])])
        print(f"  {r}")
        check(r["hits"] == total, f"jobs hit all {total} blocks")
        check(r["remote_blocks"] == total and r["source_ranks"] == [ranks[0]],
              f"all blocks came from rank {ranks[0]}")
        check(r["bytes_ok"] == total, "every slot holds the writer's bytes")
        check(r["local_hit_after"] == total, "node1 now serves the prefixes locally")
        check(r["source_hit_after"] == 0, "node0 dropped the prefixes node1 pulled")

        print("\n[5] both trees are leak-free")
        for i, h in enumerate(run_clients([("health", endpoints[0]), ("health", endpoints[1])])):
            check(h["health"] == 0, f"node{i} check_health == 0 ({h['report']})")

        print("\n[6] node0 dies after node1 queried a prefix and before it reads it")
        w, = run_clients([("scattered", endpoints[0])])
        check(w["insert_errors"] == ["InsertError.OK"], "writer inserted a prefix on every other slot")
        gate = os.path.join(workdir, "gate")
        doomed = start_client("doomed", endpoints[1], gate)
        deadline = time.time() + 60
        while not os.path.exists(gate + ".submit"):
            if doomed.poll() is not None or time.time() > deadline:
                doomed.kill()
                raise RuntimeError(f"the doomed pull never reached its read: {client_result(doomed, 'doomed')}")
            time.sleep(0.05)
        servers[0].kill()
        servers[0].wait(timeout=20)
        open(gate + ".killed", "w").close()
        d = client_result(doomed, "doomed")
        print(f"  {d}")
        check(d["planned"] == PREFIX_LEN and d["hit"] == 0 and d["errors"] and "" not in d["errors"],
              "the read from the dead node failed")
        check(d["health"] == 0, f"node1 got its staging slots back ({d['report']}; errors {d['errors']})")

        def restart_node0(step):
            log = os.path.join(workdir, f"server0.{step}.log")
            servers[0] = subprocess.Popen(cmds[0], stdout=open(log, "wb"), stderr=subprocess.STDOUT,
                                          env=dict(os.environ, PYTHONUNBUFFERED="1"))
            wait_log([log], [servers[0]], "Cluster ready", a.bootstrap_timeout + 30)
            time.sleep(1)   # node1 sees node0's new entry

        def pull_from_new_run(base, what):
            w, = run_clients([(f"rewriter:{base}", endpoints[0])])
            check(w["insert_errors"] == ["InsertError.OK"], f"node0's new run holds prefix {base}")
            r, = run_clients([(f"first_pull:{base}", endpoints[1])])
            print(f"  {r}")
            check(r["hit"] == r["remote_blocks"] == r["bytes_ok"] == PREFIX_LEN and r["secs"] < 2,
                  f"{what} reads it whole in {r['secs']:.2f} s")

        print("\n[7] node0 restarts under its name; node1 pulls from its new run")
        restart_node0(7)
        pull_from_new_run(60, "node1's first pull")
        print("\n[8] node0 is killed and restarts again; node1 still holds its earlier segment")
        servers[0].kill()
        servers[0].wait(timeout=20)
        restart_node0(8)
        pull_from_new_run(70, "node1's first pull after the restart")
        print("\nPASS")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"\nFAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        for p in servers:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p in servers:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        if etcd_proc is not None:
            etcd_proc.terminate()
            etcd_proc.wait(timeout=10)
        for stale in glob.glob(f"/dev/shm{NAME}*"):
            try:
                os.unlink(stale)
            except OSError:
                pass
        if os.environ.get("RADIXSHMEM_KEEP_LOGS"):
            print(f"logs kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--client":
        return client_main(*sys.argv[2:5])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-dev", default="mlx5_bond_0")
    p.add_argument("--transfer-dev", action="append", default=None)
    p.add_argument("--gid-idx", type=int, default=3)
    p.add_argument("--bootstrap-timeout", type=int, default=120)
    a = p.parse_args()
    # The device of the planes that run on RDMA; the servers inherit it.
    os.environ["RADIXSHMEM_INDEX_DEV"] = a.index_dev
    os.environ["RADIXSHMEM_INDEX_GID_IDX"] = str(a.gid_idx)
    if a.transfer_dev is None:
        a.transfer_dev = [a.index_dev] if a.index_dev else []
    return orchestrate(a)


if __name__ == "__main__":
    sys.exit(main())
