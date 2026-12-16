# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize bench_persist and bench_persist_client.py stdout by case."""

import fileinput
from collections import defaultdict
from statistics import median


KEYS = {
    "tree": ("n", "shape"),
    "insert": ("n", "shape"),
    "crc": ("n",),
    "lru": ("n", "profile", "sorted"),
    "client": ("pattern", "mode"),
    "fence": ("delay_ms", "swa"),
}


def main():
    cases = defaultdict(list)
    for line in fileinput.input():
        fields = line.split()
        if not fields or fields[0] not in KEYS:
            continue
        name = fields[0]
        row = dict(item.split("=", 1) for item in fields[1:])
        key = (name, *(f"{k}={row.pop(k)}" for k in KEYS[name]))
        row.pop("trial")
        row.pop("crc", None)
        values = {k: float(v) for k, v in row.items()}
        if name == "crc":
            for impl in ("sw", "hw"):
                ms = values[impl + "_ms"]
                if ms:
                    values[impl + "_GBps"] = values["bytes"] / ms / 1e6
        if name == "tree":
            values["restore_ms"] = sum(values[k + "_ms"] for k in (
                "load", "structure", "meta_read", "meta_check", "create", "rebuild"))
        cases[key].append(values)
    if not cases:
        raise SystemExit("no benchmark rows found")
    for key, rows in cases.items():
        metrics = [f"{k}={median(row[k] for row in rows):.5f}" for k in rows[0]]
        print(*key, f"trials={len(rows)}", *metrics)


if __name__ == "__main__":
    main()
