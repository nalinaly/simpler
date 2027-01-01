# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the three MLA handoffs independently of the backbone kernels."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    DEFAULT_CORE_IDS,
    FA_GROUPS,
    interleaved_owner,
)
from tests.st.wse.host_build_graph.scene_helpers import build_callable, byte_args, capture_config, dma_worker

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]
HC = tuple(DEFAULT_CORE_IDS[interleaved_owner(rank)] for rank in range(80))
KV = tuple(DEFAULT_CORE_IDS[interleaved_owner(rank) + 20] for rank in range(40))
FA = tuple(DEFAULT_CORE_IDS[core] for group in FA_GROUPS for core in group)


def _reference(op, inputs):
    if op == 229:
        # [source, layer, byte] -> [KV owner, layer, half, byte]
        return inputs.reshape(40, 2, 40, 1024).transpose(0, 2, 1, 3).reshape(40, -1)
    if op == 226:
        record = np.concatenate((inputs[:, :128].flatten(), inputs[:, 128:].flatten()))
        return np.tile(record, (64, 1))
    # [head, token, byte] -> [token, half, lane, head within half, byte]
    per_half = inputs.reshape(64, 8, 1024).transpose(1, 0, 2).reshape(16, -1)
    return np.repeat(per_half, 5, axis=0)


@pytest.mark.parametrize(
    ("op", "sources", "targets", "width"),
    [(229, HC, KV, 40 * 1024), (226, HC, HC[:64], 132), (216, HC[:64], FA, 8192)],
    ids=["hidden-40", "qr", "compact"],
)
def test_mla_handoff(tmp_path, st_platform, st_device_ids, op, sources, targets, width):
    inputs = np.random.default_rng(op).integers(0, 256, size=(len(sources), width), dtype=np.uint8)
    expected = _reference(op, inputs)
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "mla.cpp",
        [D.IN] * len(sources) + [D.OUT] * len(targets) + [D.SCALAR],
        [("../../write_notify/ddf/kernels/copy.cpp", [D.IN, D.OUT])],
        pools=tuple((c, 65536) for c in targets),
    )
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        memory = worker.device_memory()
        handle = worker.register(program)
        src = memory.alloc_local(sources, shape=(width,), dtype=DataType.UINT8)
        dst = memory.alloc_local(targets, shape=(expected.shape[1],), dtype=DataType.UINT8)
        for buf, row in zip(src, inputs, strict=True):
            worker.copy_to(buf, row)
        args = byte_args([*src, *dst], op, inputs=len(src))
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=90)
        actual = np.empty_like(expected)
        for buf, row in zip(dst, actual, strict=True):
            worker.copy_from(row, buf)
        np.testing.assert_array_equal(actual, expected)
        memory.free_local([*src, *dst])
    cal = json.loads((tmp_path / "calendar.json").read_text())
    assert all(task["kind"] == "compute" for task in cal["bindings"])
    roots = json.loads((tmp_path / "wse_sram.json").read_text())["intermediates"]
    assert {v["core"] for v in roots} == set(targets)
    assert len(roots) == len(targets)
    chip = json.loads((tmp_path / "chip_swimlane_records.json").read_text())
    assert not chip.get("dma_records")
    # Every completed output is visible to its reader, including local terms.
    sends = {}
    for core, lane in enumerate(cal["cores"]):
        for row in lane:
            for w in row.get("tensor_waits", ()):
                assert w["core"] == core
                writer = cal["bindings"][w["task"]]["blocks"][w["block"]]
                assert writer["views"][w["slot"]]["bytes"] == w["bytes"]
                sends[w["task"], w["block"], w["slot"]] = writer["core"], core, w["bytes"]
    if op == 229:
        assert len(cal["bindings"]) == 80
        assert len(sends) == 40 * 80 and all(n == 1024 for _, _, n in sends.values())
        for c in targets:
            readers = cal["cores"][c]
            assert [r["tensor_waits"][0]["target"] for r in readers] == [2048 * i for i in range(1, 41)]
            assert len({w["counter"] for r in readers for w in r["tensor_waits"]}) == 1
        return

    # Compare the published TSTORE graph as a multiset. QR has a binary tree,
    # compact Query has sixteen independent chains of five receivers each.
    actual = Counter(sends.values())
    expected_edges = Counter()
    last = {v["core"]: v["last_task"] for v in roots}
    size, fanout = (64, 2) if op == 226 else (5, 1)
    payload = expected.shape[1]
    for start in range(0, len(targets), size):
        group = targets[start : start + size]
        root = group[0]
        first = (start // size % 2) * 32
        owners = sources if op == 226 else sources[first : first + 32]
        for src in owners:
            for part_bytes in (128, 4) if op == 226 else (1024,):
                expected_edges[src, root, part_bytes] += 1
        for i, c in enumerate(group):
            if i:
                expected_edges[group[(i - 1) // fanout], c, payload] += 1
            rows = cal["cores"][c]
            reader = next(r for r in rows if r["task"] == last[c])
            assert not reader["waits"]
            assert {w["target"] for w in reader["tensor_waits"]} == {payload}
            children = group[fanout * i + 1 : fanout * (i + 1) + 1]
            if children:
                relays = [
                    r
                    for r in rows
                    if r["task"] != last[c]
                    and cal["bindings"][r["task"]]["blocks"][r["block"]]["views"][1]["bytes"] == payload
                ]
                assert len(relays) == len(children)
                assert all(r["tick"] < reader["tick"] for r in relays)
                assert reader["ready_checks"] == 0
    assert actual == expected_edges
