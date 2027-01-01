# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare InCore notifications, explicit transfers and layout-driven delivery."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse._arena import build_hbg_callable

from simpler_setup.kernel_compiler import KernelCompiler

KERNELS = Path(__file__).resolve().parent / "kernels"
SRC = [30 * (i % 4) + i // 4 for i in range(80)]
DST = [30 * (r % 4) + 20 + r // 4 for r in range(40)]
MODES = ("incore", "task", "distensor")


def build(incore):
    compiler = KernelCompiler("wsesim")
    includes = compiler.get_orchestration_include_dirs("host_build_graph")

    def kernel(name, signature):
        code = compiler.compile_incore(str(KERNELS / name), core_type="", extra_include_dirs=includes)
        return CoreCallable.build(signature=signature, binary=code)

    source = D.INOUT if incore else D.IN
    send = kernel("incore.cpp" if incore else "push.cpp", [source, D.OUT])
    return build_hbg_callable(
        signature=[source] * len(SRC) + [D.OUT] * len(DST) + [D.SCALAR],
        pools=[(c, 4096) for c in SRC + DST],
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(KERNELS / "orchestration.cpp")),
        children=[(0, kernel("add_one.cpp", [D.IN, D.OUT])), (1, send)],
    )


def run(worker, handle, mode, path):
    memory = worker.device_memory()
    src = memory.alloc_local(SRC, shape=(1024,), dtype=DataType.UINT8)
    dst = memory.alloc_local(DST, shape=(2048,), dtype=DataType.UINT8)
    x = np.random.default_rng(41).integers(0, 250, size=(len(src), 1024), dtype=np.uint8)
    args = TaskArgs()
    for piece, addr in zip(x, src, strict=True):
        worker.copy_to(addr, piece)
        args.add_tensor(
            addr.tensor((1024,), DataType.UINT8), TensorArgType.INOUT if mode == "incore" else TensorArgType.INPUT
        )
    for addr in dst:
        args.add_tensor(addr.tensor((2048,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
    args.add_scalar(MODES.index(mode))
    path.mkdir()
    config = CallConfig()
    config.output_prefix = str(path)
    config.enable_chip_swimlane = 2
    worker.submit(handle, args, config).wait(timeout=60)
    expected = x.reshape(len(dst), 2048) + 2
    actual = np.empty_like(expected)
    for row, addr in zip(actual, dst, strict=True):
        worker.copy_from(row, addr)
    memory.free_local([*src, *dst])
    np.testing.assert_array_equal(actual, expected)
    cal = json.loads((path / "calendar.json").read_text())
    for r, core in enumerate(DST):
        (reader,) = cal["cores"][core]
        assert not reader["waits"]
        waits = reader["tensor_waits"]
        assert [w["bytes"] for w in waits] == [1024, 1024]
        assert {w["target"] for w in waits} == {2048}
        assert len({w["counter"] for w in waits}) == 1
        for half, w in enumerate(waits):
            send = cal["bindings"][w["task"]]["blocks"][w["block"]]
            assert send["core"] == SRC[2 * r + half]
            assert send["views"][1]["offset"] == half * 1024
    print(f"{mode} passed with {len(cal['bindings'])} ordinary Tasks and 40 independent arrivals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--communication", choices=MODES)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    requested = (args.communication,) if args.communication else MODES
    target = Path(mkdtemp(prefix="wse-hidden-kv-"))
    print("Capture directory", target, flush=True)
    with Worker(WorkerSpec(2, device_id=args.device), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        handles = {}
        for mode in requested:
            incore = mode == "incore"
            if incore not in handles:
                handles[incore] = worker.register(build(incore))
            run(worker, handles[incore], mode, target / mode)


if __name__ == "__main__":
    main()
