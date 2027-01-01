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
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, dma_worker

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
        for mode, rows in ((0, 6), (1, 4), (2, 4), (3, 2), (4, 2), (5, 2)):
            args = TaskArgs()
            for src in sources:
                args.add_tensor(src.tensor((2, 64), DataType.FLOAT32), TensorArgType.INPUT)
            for dst in outputs:
                args.add_tensor(dst.tensor((rows, 64), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(mode)
            if mode in (2, 4):
                guard = np.full((rows, 64), 17, dtype=np.float32)
                for dst in outputs:
                    worker.copy_to(dst, guard)
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=30)
                if mode == 2:
                    assert "overlap" in capfd.readouterr().err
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
            assert all(task["kind"] == "compute" for task in cal["bindings"])
            if mode == 0:
                assert len(cal["bindings"][0]["blocks"]) == 6
                assert cal["cores"][0][-1]["waits"] == [0]
                (reader,) = cal["cores"][3]
                assert not reader["waits"]
                assert [w["bytes"] for w in reader["tensor_waits"]] == [512] * 3
                assert {w["target"] for w in reader["tensor_waits"]} == {1536}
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
                # A local term on Core 0 cannot add a completion wait on Core 5.
                remote = next(r for r in cal["cores"][5] if r.get("tensor_waits"))
                assert not remote["waits"] and len(remote["tensor_waits"]) == 3
                mixed = next(r for r in cal["cores"][0] if r["waits"] == [0])
                assert mixed["task"] != remote["task"] and not mixed.get("tensor_waits")
        memory.free_local([*sources, *outputs])
