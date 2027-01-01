# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check regular Kernel submissions generated from distributed Tensor operations."""

import json
import socket
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable, byte_args, capture_config, dma_worker

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def test_delivery_and_reduction(tmp_path, st_platform, st_device_ids, capfd):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "plan.cpp",
        [D.IN, D.IN, D.IN, D.OUT, D.OUT, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT]), ("sum.cpp", [D.IN, D.OUT])],
        pools=tuple((c, 4096) for c in (0, 3, 4, 5)),
    )
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        memory = worker.device_memory()
        handle = worker.register(program)
        sources = memory.alloc_local([0, 1, 2], shape=(2, 64), dtype=DataType.FLOAT32)
        outputs = memory.alloc_local([0, 3], shape=(6, 64), dtype=DataType.FLOAT32)
        c = np.arange(128, dtype=np.float32).reshape(2, 64) + 1
        a = np.full_like(c, 2**32)
        b = -a
        for addr, values in zip(sources, (a, b, c)):
            worker.copy_to(addr, values)
        # One receiver needs a local contribution, the other only remote writes.
        for mode, rows in enumerate((6, 4, 4, 2, 2, 2, 2, 2, 2)):
            args = TaskArgs()
            for src in sources:
                args.add_tensor(src.tensor((2, 64), DataType.FLOAT32), TensorArgType.INPUT)
            for dst in outputs:
                args.add_tensor(dst.tensor((rows, 64), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(mode)
            if mode in (2, 4, 7, 8):
                guard = np.full((rows, 64), 17, dtype=np.float32)
                for dst in outputs:
                    worker.copy_to(dst, guard)
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=30)
                if mode == 2:
                    assert "overlap" in capfd.readouterr().err
                if mode in (7, 8):
                    # One reader misses the join or sees only the old user's Ready.
                    assert "redefined without ordering all prior users" in capfd.readouterr().err
                for dst in outputs:
                    actual = np.empty_like(guard)
                    worker.copy_from(actual, dst)
                    np.testing.assert_array_equal(actual, guard)
                continue
            path = tmp_path / str(mode)
            path.mkdir()
            worker.submit(handle, args, capture_config(path)).wait(timeout=30)
            expected = np.vstack((a, b, c)) if mode == 0 else c
            pair = (np.vstack((b, c)), np.vstack((c, b))) if mode == 1 else (expected, expected)
            for addr, reference in zip(outputs, pair):
                actual = np.empty_like(reference)
                worker.copy_from(actual, addr)
                np.testing.assert_array_equal(actual, reference)
            cal = json.loads((path / "calendar.json").read_text())
            _check_delivery_calendar(cal, mode)
        memory.free_local([*sources, *outputs])


def _check_delivery_calendar(cal, mode):
    assert all(task["kind"] == "compute" for task in cal["bindings"])
    if mode == 6:
        assert cal["waits"] == [[], [0], [0], []]
        assert all(cal["cores"][core][-1]["ready_checks"] == 1 for core in (0, 3))
    if mode == 0:
        assert len(cal["bindings"][0]["blocks"]) == 3
        assert [b["core"] for b in cal["bindings"][1]["blocks"]] == [0]
        assert not cal["cores"][0][-1]["waits"]
        assert len(cal["cores"][0][-1]["tensor_waits"]) == 3
        (reader,) = cal["cores"][3]
        assert not reader["waits"]
        (ready,) = reader["tensor_waits"]
        assert ready["task"] == 1 and ready["target"] == ready["bytes"] == 1536
    if mode == 1:
        first, second = cal["cores"][3]
        assert first["tensor_waits"][0]["counter"] == second["tensor_waits"][0]["counter"]
        assert [r["tensor_waits"][0]["target"] for r in (first, second)] == [1024, 2048]
    if mode == 3:
        # Both row owners run an ordinary local fold after their own rank frame arrives.
        for owner in (4, 5):
            fold = next(r for r in cal["cores"][owner] if r["task"] == 1)
            assert not fold["waits"] and len(fold["tensor_waits"]) == 3
            assert {w["target"] for w in fold["tensor_waits"]} == {3 * 64 * 4}
    if mode == 5:
        # Local and remote terms publish to the same receiver counter.
        remote = next(r for r in cal["cores"][5] if r.get("tensor_waits"))
        assert not remote["waits"] and len(remote["tensor_waits"]) == 3
        mixed = next(r for r in cal["cores"][0] if r.get("tensor_waits"))
        assert mixed["task"] == remote["task"] and not mixed["waits"]
        assert len(mixed["tensor_waits"]) == 3


def test_broadcast(tmp_path, st_platform, st_device_ids, monkeypatch):
    targets = [45, 9, 37, 1, 68, 2, 114, 21]
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "broadcast.cpp",
        [D.IN] + [D.OUT] * len(targets) + [D.SCALAR, D.SCALAR],
        [("delayed_copy.cpp", [D.IN, D.OUT])],
        pools=tuple((c, 8192) for c in targets),
    )
    host, pe = socket.socketpair()
    monkeypatch.setenv("SIMPLER_TEST_RELAY_FD", str(pe.fileno()))
    with host, pe, dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        host.settimeout(30)
        memory = worker.device_memory()
        handle = worker.register(program)
        # A sparse placement with an external publisher, then one in the replica set.
        for source in (81, 37):
            width = 4103
            expected = np.random.default_rng(source).integers(0, 256, size=width, dtype=np.uint8)
            (src,) = memory.alloc_local([source], shape=(width,), dtype=DataType.UINT8)
            dst = memory.alloc_local(targets, shape=(width,), dtype=DataType.UINT8)
            worker.copy_to(src, expected)
            path = tmp_path / str(source)
            path.mkdir()
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, byte_args([src, *dst], source, 1)).wait(timeout=30)
            submission = worker.submit(handle, byte_args([src, *dst], source, 0), capture_config(path))
            try:
                # Hold Core 45 until leaf 21 has consumed its frame via sibling 9.
                assert {host.recv(1), host.recv(1)} == {b"R", b"L"}
            finally:
                host.sendall(b"G")
                submission.wait(timeout=30)
            for addr in dst:
                actual = np.empty_like(expected)
                worker.copy_from(actual, addr)
                np.testing.assert_array_equal(actual, expected)
            memory.free_local([src, *dst])

            members = [source] + [c for c in targets if c != source]
            chip = json.loads((path / "chip_swimlane_records.json").read_text())
            assert not chip.get("dma_records")
            cal = json.loads((path / "calendar.json").read_text())
            for i, core in enumerate(members[1:], 1):
                (w,) = cal["cores"][core][0]["tensor_waits"]
                assert w["target"] == w["bytes"] == width
                writer = cal["bindings"][w["task"]]["blocks"][w["block"]]
                assert writer["core"] == members[(i - 1) // 3]
            internal = cal["cores"][targets[0]]
            assert len(internal) == 3 + 8
            assert len({r["task"] for r in internal[:3]}) == len({r["task"] for r in internal[3:]}) == 1
            assert internal[0]["task"] < internal[3]["task"]
            assert not any(r["waits"] for r in internal)
            assert [r["ready_checks"] for r in internal] == [1] + [0] * 10


def _check_hops(path, n, mode, length):
    calendar = json.loads((path / "calendar.json").read_bytes())
    assert not any(calendar["waits"]) and not calendar["sync_words"]
    assert not json.loads((path / "chip_swimlane_records.json").read_bytes()).get("dma_records")
    outputs = {}
    counters = {}
    for core, lane in enumerate(calendar["cores"]):
        for row in lane:
            for w in row.get("tensor_waits", []):
                assert w["core"] == core
                sender = calendar["bindings"][w["task"]]["blocks"][w["block"]]["core"]
                edge = sender, core, w["bytes"]
                assert outputs.setdefault((w["task"], w["block"], w["slot"]), edge) == edge
                assert counters.setdefault((core, w["counter_id"]), w["target"]) == w["target"]
    pools = json.loads((path / "wse_sram.json").read_bytes())["hbg_pools"]
    assert {(p["core"], i): value for p in pools for i, value in enumerate(p["counter_values"])} == counters
    remote = [(s, d, b) for s, d, b in outputs.values() if s != d]
    if n == 8 and length in (136, 32768):
        assert len(remote) == (7, 7, 7, 14, 7, 24, 48, None, 40)[mode]
        if mode == 6:
            # Three forward and three reverse exchanges with exactly the same partners.
            cores = [91, 1, 38, 19, 60, 12, 56, 110]
            expected = [
                (c, cores[i ^ bit], 4 * length * bit // n) for bit in (4, 2, 1, 1, 2, 4) for i, c in enumerate(cores)
            ]
            assert sorted(remote) == sorted(expected)


def test_graph_collectives(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "collectives.cpp",
        [D.IN] * 8 + [D.OUT] * 8 + [D.SCALAR] * 2,
        [("copy.cpp", [D.IN, D.OUT]), ("combine.cpp", [D.IN, D.IN, D.OUT])],
        pools=tuple((c, 512 * 1024) for c in (91, 1, 38, 19, 60, 12, 56, 110)),
    )
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        memory = worker.device_memory()
        handle = worker.register(program)
        cores = [91, 1, 38, 19, 60, 12, 56, 110]
        inputs = memory.alloc_local(cores, shape=(32768,), dtype=DataType.FLOAT32)
        outputs = memory.alloc_local(cores, shape=(32768,), dtype=DataType.FLOAT32)
        data = np.random.default_rng(7).integers(-2048, 2048, (8, 32768)).astype(np.float32)
        for src, x in zip(inputs, data, strict=True):
            worker.copy_to(src, x)
        for n, length in ((8, 136), (6, 102), (1, 17), (3, 1), (8, 131), (8, 32768)):
            x = data[:n, :length]
            total = x.sum(axis=0)
            for mode in (6,) if length == 32768 else range(8):
                if mode == 7 and n == 1:
                    continue
                count = length * n if mode in (2, 3) else max(1, length // n) if mode in (1, 5) else length
                args = TaskArgs()
                for src in inputs:
                    args.add_tensor(src.tensor((length,), DataType.FLOAT32), TensorArgType.INPUT)
                for dst in outputs:
                    args.add_tensor(dst.tensor((count,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                args.add_scalar(n)
                args.add_scalar(mode)
                if mode == 7 or (mode in (1, 5) and length % n):
                    with pytest.raises(RunPreparationRefused):
                        worker.submit(handle, args).wait(timeout=30)
                    continue
                path = tmp_path / f"{n}_{length}_{mode}"
                path.mkdir()
                worker.submit(handle, args, capture_config(path)).wait(timeout=30)
                _check_hops(path, n, mode, length)
                for i in range(1 if mode in (2, 4) else n):
                    actual = np.empty(count, dtype=np.float32)
                    worker.copy_from(actual, outputs[i])
                    part = slice(i * count, (i + 1) * count)
                    expected = (x[0], x[0, part], x.ravel(), x.ravel(), total, total[part], total)[mode]
                    np.testing.assert_array_equal(actual, expected)
        # A folded rank contributes data without taking a replica. Also
        # exercise uneven Scatter and reject missing or excess row ranges.
        for mode, n, length in ((8, 8, 136), (8, 6, 102), (8, 1, 2), (8, 6, 11), (9, 3, 9), (9, 3, 8), (9, 3, 10)):
            x = data[:n, :length]
            args = TaskArgs()
            for src in inputs:
                args.add_tensor(src.tensor((length,), DataType.FLOAT32), TensorArgType.INPUT)
            sizes = [length // 2] * 8 if mode == 8 else [1, 3, 5] + [1] * 5
            for dst, size in zip(outputs, sizes, strict=True):
                args.add_tensor(dst.tensor((size,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(n)
            args.add_scalar(mode)
            if (mode == 8 and (n == 1 or length % 2)) or (mode == 9 and length != 9):
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=30)
                continue
            path = tmp_path / f"{n}_{length}_{mode}"
            path.mkdir()
            worker.submit(handle, args, capture_config(path)).wait(timeout=30)
            _check_hops(path, n, mode, length)
            if mode == 8:
                copies = (1 << (n.bit_length() - 1)) // 2
                expected_parts = [part for part in np.split(x.sum(axis=0), 2) for _ in range(copies)]
            else:
                expected_parts = np.split(x[0], [1, 4])
            for i, expected in enumerate(expected_parts):
                actual = np.empty_like(expected)
                worker.copy_from(actual, outputs[i])
                np.testing.assert_array_equal(actual, expected)
        memory.free_local([*inputs, *outputs])
