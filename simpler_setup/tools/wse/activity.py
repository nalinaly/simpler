# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure WSEsim arithmetic and remote TSTORE concurrency on one dispatch."""

import argparse
import json
from pathlib import Path

import numpy as np

# Paired with wse_activity.h. Timestamps and CPU durations are nanoseconds.
EVENT = np.dtype(
    [
        ("begin", "<i8"),
        ("end", "<i8"),
        ("cpu", "<i8"),
        ("bytes", "<u4"),
        ("target", "<i2"),
        ("core", "u1"),
        ("pe", "u1"),
    ]
)


def union(spans):
    """Coalesce overlapping half-open intervals, counting each instant once."""
    if len(spans) == 0:
        return np.empty((0, 2), dtype=np.int64)
    ordered = spans[np.argsort(spans[:, 0], kind="stable")]
    ends = np.maximum.accumulate(ordered[:, 1])
    cuts = np.flatnonzero(ordered[1:, 0] > ends[:-1]) + 1
    return np.column_stack((ordered[np.r_[0, cuts], 0], ends[np.r_[cuts - 1, -1]]))


def elapsed(spans):
    return int((spans[:, 1] - spans[:, 0]).sum())


def covered(spans, points):
    """Duration of disjoint, sorted spans before each timestamp."""
    if not len(spans):
        return np.zeros(points.shape, dtype=np.int64)
    prefix = np.r_[0, np.cumsum(spans[:, 1] - spans[:, 0])]
    index = np.searchsorted(spans[:, 0], points)
    return prefix[index] - np.where(index > 0, np.maximum(0, spans[index - 1, 1] - points), 0)


def intersection(spans, other):
    return covered(spans, other[:, 1]) - covered(spans, other[:, 0])


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _merge(blocks):
    # Merge on bounded batches. Wide PE fanout usually collapses to few spans.
    result = union([])
    parts = []
    size = 0
    for part in blocks:
        if not len(part):
            continue
        parts.append(part)
        size += len(part)
        if size >= 2000000:
            result = union(np.concatenate([result, *parts]))
            parts = []
            size = 0
    return union(np.concatenate([result, *parts])) if parts else result


def _read(directory, start, end, cores):
    for path in sorted(directory.glob("*.bin")):
        if path.stat().st_size % EVENT.itemsize:
            raise ValueError(f"Truncated activity file {path}")
        if not path.stat().st_size:
            continue
        raw = np.memmap(path, dtype=EVENT, mode="r")
        core, pe = map(int, path.stem.split("."))
        if core < 0 or core >= cores or np.any(raw["core"] != core) or np.any(raw["pe"] != pe % 256):
            raise ValueError(f"Wrong WSE lane for {path}")
        if np.any(raw["end"] < raw["begin"]) or np.any(raw["begin"][1:] < raw["end"][:-1]):
            raise ValueError(f"Unordered activity on {path}")
        lo, hi = np.searchsorted(raw["begin"], (start, end))
        events = raw[lo:hi]
        if len(events) and events["end"][-1] > end:
            raise ValueError("Activity extends beyond kernel exit")
        if len(events):
            yield core, pe, events


def _spans(events):
    return np.column_stack((events["begin"], events["end"]))


def analyze(directory, dispatch, *, bins=1600):
    capture = json.loads((dispatch / "chip_swimlane_records.json").read_bytes())
    if capture.get("dma_records") or capture["chip_swimlane_level"] < 2:
        raise ValueError("Require a TSTORE-only capture at chip swimlane level 2 or higher")
    cores = capture["metadata"]["core_count"]
    records = capture["pe_records"]
    start = min(e["monotonic_ns"] for e in records if e["kind"] in ("KERNEL_BEGIN", "CORE_KERNEL_BEGIN"))
    end = max(e["monotonic_ns"] for e in records if e["kind"] in ("KERNEL_END", "CORE_KERNEL_END"))
    retired = sum(e["kind"] == "ROW_RETIRED" for e in records)
    if retired != sum(t["block_num"] for t in capture["tasks"]):
        raise ValueError("Incomplete WSE dispatch")
    del records, capture
    events = list(_read(directory, start, end, cores))
    if not events:
        raise ValueError("No activity events in this dispatch")
    compute = _merge(_spans(e[e["target"] < 0]) for _, _, e in events)
    matrix = _merge(_spans(e[e["target"] == -2]) for _, _, e in events)
    remote = _merge(_spans(e[e["target"] >= 0]) for _, _, e in events)
    simultaneous = int(intersection(compute, remote).sum())
    # A second measurement drops arithmetic intervals that include a
    # detectable preemption. All transfers stay in the denominator.
    active = _merge(_spans(e[(e["target"] < 0) & (e["cpu"] >= e["end"] - e["begin"])]) for _, _, e in events)
    active_overlap = int(intersection(active, remote).sum())
    steps = np.linspace(start, end, bins + 1, dtype=np.int64)
    lanes = np.zeros((2, cores, bins), dtype=np.int64)
    traffic = np.zeros((cores, cores), dtype=np.int64)
    calls = cpu = work = pe_overlap = pe_total = 0
    for core, _, e in events:
        x = e["target"] >= 0
        work += int((~x).sum())
        stores = e[x]
        calls += len(stores)
        if np.any(stores["target"] == core) or np.any(stores["target"] >= cores) or np.any(stores["bytes"] == 0):
            raise ValueError("Invalid remote destination or payload")
        np.add.at(traffic[core], stores["target"], stores["bytes"])
        sends = _spans(stores)
        cpu += int(np.minimum(stores["cpu"], stores["end"] - stores["begin"]).sum())
        pe_total += elapsed(sends)
        pe_overlap += int(intersection(compute, sends).sum())
        lanes[0, core] += np.diff(covered(_spans(e[~x]), steps))
        lanes[1, core] += np.diff(covered(sends, steps))
    return (
        dict(
            start_ns=start,
            end_ns=end,
            elapsed_ns=end - start,
            retired=retired,
            arithmetic_ns=elapsed(compute),
            matrix_ns=elapsed(matrix),
            remote_ns=elapsed(remote),
            simultaneous_ns=simultaneous,
            overlap=ratio(simultaneous, elapsed(remote)),
            matrix_only_overlap=ratio(int(intersection(matrix, remote).sum()), elapsed(remote)),
            active_overlap=ratio(active_overlap, elapsed(remote)),
            store_weighted_overlap=ratio(pe_overlap, pe_total),
            remote_pe_ns=pe_total,
            remote_cpu_ns=cpu,
            remote_bytes=int(traffic.sum()),
            stores=calls,
            arithmetic_calls=work,
        ),
        lanes,
        traffic,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    metrics, lanes, traffic = analyze(options.tiles, options.dispatch)
    options.out.mkdir(parents=True, exist_ok=True)
    (options.out / "activity.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(options.out / "lanes.npz", arithmetic=lanes[0], stores=lanes[1], traffic=traffic)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
