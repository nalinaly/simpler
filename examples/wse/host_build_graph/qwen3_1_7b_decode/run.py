# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run Qwen3-1.7B decode on 36 physical wsesim Cores and export the computed tensors."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker
from simpler.wse._arena import build_hbg_callable

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.scene_test import add_wse_trace_options

from .deployment import (
    CONTEXT,
    CORES,
    HEAD,
    HIDDEN,
    KV_BYTES,
    KV_HEADS,
    KV_PAGE_ROWS,
    LAYERS,
    OUTPUT_COLUMN_CUTS,
    PHASES,
    QKV_CORES,
    SCRATCH_BYTES,
    SCRATCH_OFFSET,
    SINGLE_LAYER_SCRATCH_BYTES,
    VOCAB,
    Scratch,
    hidden_archive_core,
    root_core,
    upload_weights,
)
from .gate_projection import GATE_COLUMN_SPLIT, PES
from .output_projection import EMBEDDING_RECORD_CUTS, QKV_COLUMN_CUTS, output_compute_ranks
from .split import Decode

WIRE_WORDS_PER_CORE = 48
SYNC_BYTES = CORES * (64 + 2 * PES + WIRE_WORDS_PER_CORE) * 4
EMBEDDING_POOL_BYTES = 4096
EMBEDDING_MODES = ("auto", "data-driven", "ddf")
SPLIT = ("task", "distensor", "incore")
KERNELS = Path(__file__).resolve().parent / "kernels"
SWIMLANE_TASK_NAMES = {
    "EMBED": "Embedding",
    "EMBED_DELIVERY": "Embedding delivery",
    "QKV": "QKV",
    "ATTENTION": "Attention",
    "O_FFN_DOWN": "Output + FFN + Down",
    "OUTPUT_PROJECTION": "Output Projection",
    "GATE_UP": "Gate/up",
    "DOWN": "Down",
    "VOCAB": "Vocabulary",
    "LOCAL_BEST": "Local Best",
    "GREEDY": "Greedy",
}


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def embedding_pools(token, mode):
    if not 0 <= token < VOCAB:
        raise ValueError("embedding token is outside the vocabulary")
    if mode is None:
        return {}
    if mode not in EMBEDDING_MODES + SPLIT:
        raise ValueError("unknown embedding dependency mode")
    pools = {c: (640 if mode == "task" else 16) * 1024 for c in range(CORES)}
    if mode == "ddf":
        owner = next(c for c in range(CORES) if token // 32 < VOCAB // 32 * (c + 1) // CORES)
        pools[owner] += QKV_CORES * (EMBEDDING_POOL_BYTES + 64)
    return pools


def build(output, *, pools, graph):
    compiler = KernelCompiler("wsesim")
    includes = compiler.get_orchestration_include_dirs("host_build_graph")

    graph.write(output / "routes.h")
    includes = [*includes, str(output.resolve())]
    # Scratch, up to two inputs and an optional carry output occupy four
    # slots. Null scalars pad the argument list up to the offset table.
    kernels = [("phase.cpp", [D.INOUT] + [D.IN] * count + [D.SCALAR] * (14 - count)) for count in range(3)] + [
        ("copy.cpp", [D.IN, D.OUT]),
        ("embedding.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
    ]
    kernels.extend(
        ("phase.cpp", [D.INOUT] + [D.IN] * count + [D.OUT] + [D.SCALAR] * (13 - count)) for count in range(3)
    )
    children, images = [], {}
    for index, (source, signature) in enumerate(kernels):
        if source not in images:
            images[source] = compiler.compile_incore(str(KERNELS / source), core_type="", extra_include_dirs=includes)
        children.append((index, CoreCallable.build(signature=signature, binary=images[source])))
    hashes = {name: hashlib.sha256(image).hexdigest() for name, image in images.items()}
    orch = compiler.compile_orchestration(
        "host_build_graph", str(KERNELS / "split.cpp"), extra_include_dirs=[str(output.resolve())]
    )
    if output is not None:
        write_json(
            output / "images.json",
            {
                "kernel_sha256": hashes["phase.cpp"],
                "kernels": hashes,
                "orchestration_sha256": hashlib.sha256(orch).hexdigest(),
                "sources": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(KERNELS.iterdir()) if p.is_file()
                },
            },
        )
    program = dict(func_name="aicpu_orchestration_entry", binary=orch, children=children)
    return build_hbg_callable(
        signature=[D.INOUT] * CORES + [D.SCALAR] * (3 + CORES),
        pools=pools.items(),
        **program,
    )


def copy_at(worker, address, dtype, count):
    data = torch.empty(count, dtype=dtype)
    worker.copy_from(data, address)
    return data


def scratch_data(worker, address, name, dtype, count):
    return copy_at(worker, address + SCRATCH_OFFSET + getattr(Scratch, name).offset, dtype, count)


def read_hidden_archive(worker, windows, layer):
    offset = SCRATCH_OFFSET + Scratch.hidden_fallback.offset + layer * HIDDEN * 2
    width = HIDDEN // PES
    owners = [windows[hidden_archive_core(layer, lane, True)] for lane in range(PES)]
    return torch.cat(
        [copy_at(worker, owner + offset + lane * width * 2, torch.bfloat16, width) for lane, owner in enumerate(owners)]
    )


def kv_offset(layer, group, kind, position):
    return ((((layer * KV_HEADS + group) * 2 + kind) * CONTEXT + position) * HEAD) * 2


def memory_annotations(layout, restored_scratch_bytes):
    regions = []

    def add(location, name, kind, offset, size, *, from_host=False):
        if size:
            regions.append(
                {**location, "name": name, "kind": kind, "offset": offset, "bytes": size, "host_origin": from_host}
            )

    scratch = []
    cursor = layout["scratch_offset"]
    for field in layout["scratch"]:
        name, start = field["name"], field["offset"]
        if start > cursor:
            scratch.append(("Scratch padding", "runtime_sync", cursor, start))
        kind = "activation"
        if name == "kv_page":
            kind = "kv_cache"
        elif name in ("ffn_tiles", "gate_lengths", "gemv_alignment", "arrivals"):
            kind = "runtime_sync"
        cursor = start + field["bytes"]
        scratch.append((name, kind, start, cursor))
    for core in layout["cores"]:
        local = {"memory": "local", "core_id": core["core_id"]}
        cursor = core["metadata_bytes"]
        add(local, "Weight index", "runtime_sync", 0, cursor, from_host=True)
        for shard in core["weights"]:
            offset = shard["offset"]
            add(local, "Weight image padding", "runtime_sync", cursor, offset - cursor, from_host=True)
            add(local, shard["name"], "weight", offset, shard["bytes"], from_host=True)
            cursor = offset + shard["bytes"]
        initialized_end = core["scratch_offset"] + restored_scratch_bytes
        for name, kind, start, end in scratch:
            # A single-layer snapshot can end in the middle of a scratch field.
            split = min(end, max(start, initialized_end))
            add(local, name, kind, start, split - start, from_host=True)
            add(local, name, kind, split, end - split)
    for layer in range(LAYERS):
        for head in range(KV_HEADS):
            for index, name in enumerate(("K", "V")):
                add(
                    {"memory": "global"},
                    f"L{layer:02d} {name} head {head}",
                    "kv_cache",
                    kv_offset(layer, head, index, 0),
                    CONTEXT * HEAD * 2,
                    from_host=True,
                )
    add({"memory": "sync"}, "Qwen readiness words", "runtime_sync", layout["sync"]["offset"], layout["sync"]["bytes"])
    return {"title": "Qwen3-1.7B decode", "regions": regions}


def stage_range(layer):
    return (0 if layer == 0 else 1, len(PHASES) if layer == LAYERS - 1 else PHASES.index("O_FFN_DOWN") + 1)


def select_stages(graph, layer, stages):
    """Keep the original seven diagnostic checkpoints using the full decode placement.

    A snapshot contains scratch only. Finish transfers within their producer
    stage so a resumed Worker does not need the predecessor's SRAM pool.
    """
    begin, end = stage_range(layer)
    if stages:
        first, stop = map(int, stages.split(":"))
        if not begin <= first < stop <= end:
            raise ValueError("stage interval outside this layer's calendar")
        begin, end = first, stop
    selected, tasks = [], []
    for info, task in zip(graph.plan, graph.tasks, strict=True):
        if info["layer"] != layer:
            continue
        name = info["name"]
        if name in PHASES:
            phase = PHASES.index(name)
        else:
            phase = {
                "HIDDEN_GATHER": 0,
                "QKV_CARRY": 1,
                "CONTEXT_GATHER": 2,
                "VOCAB_GATHER": 4,
                "CANDIDATES": 5,
            }.get(name, 3)
        if begin <= phase < end:
            selected.append(dict(info, stage=phase))
            tasks.append(task)
    graph.debug = True
    graph.plan, graph.tasks = selected, tasks


def restore_layer(worker, windows, global_mem, first, state, previous_hidden, token, position):
    layer, stage = first["layer"], first["stage"]
    if state is not None:
        if state["resume"].tolist() != [layer, stage, token, position] or state["scratch"].shape != (
            CORES,
            SINGLE_LAYER_SCRATCH_BYTES,
        ):
            raise ValueError("snapshot does not precede this layer, stage, token or scratch layout")
        for core, window in enumerate(windows):
            worker.copy_to(window + SCRATCH_OFFSET, state["scratch"][core])
        for group in range(KV_HEADS):
            for kind in range(2):
                worker.copy_to(global_mem + kv_offset(layer, group, kind, position), state["append"][group, kind])
    elif stage != stage_range(layer)[0]:
        raise ValueError("a mid-layer start requires the preceding --state")
    elif previous_hidden is not None:
        for window in windows:
            worker.copy_to(window + SCRATCH_OFFSET + Scratch.hidden.offset, previous_hidden)


def physical_phases(plan, bindings):
    """Expand layout conversions to the actual registered gather and relay Tasks."""
    phases = []
    for stage in plan:
        start = len(phases)
        if stage.get("transport") == "tensor":
            while len(phases) < len(bindings):
                # Copies bind two equal dense views. Compute starts with its local Scratch.
                first = bindings[len(phases)]["blocks"][0]["views"]
                if len(first) != 2 or first[0]["bytes"] != first[1]["bytes"]:
                    break
                phases.append(
                    dict(stage, logical_task=stage.get("logical_task", stage["task_id"]), task_id=len(phases))
                )
        else:
            phases.append(dict(stage, logical_task=stage.get("logical_task", stage["task_id"]), task_id=start))
        if len(phases) == start:
            raise RuntimeError(f"Missing communication stage {stage['name']}")
    if len(phases) != len(bindings):
        raise RuntimeError("Missing Qwen phase for scheduled Blocks")
    return phases


def launch_calendar(worker, handle, windows, global_mem, plan, token_at_position, level, target):
    token, position = token_at_position
    args = TaskArgs()
    for window in windows:
        span = window.tensor(shapes=(SCRATCH_OFFSET + SCRATCH_BYTES,), dtype=DataType.UINT8)
        args.add_tensor(span, TensorArgType.INOUT)
    for scalar in (global_mem.base, token, position, *(w.base for w in windows)):
        args.add_scalar(scalar)
    config = CallConfig()
    config.output_prefix = str(target)
    config.enable_chip_swimlane = level
    worker.run(handle, args, config)
    if (target / "calendar.json").exists() and any(row.get("transport") == "tensor" for row in plan):
        plan = physical_phases(plan, json.loads((target / "calendar.json").read_bytes())["bindings"])
    write_json(target / "phase_names.json", plan)
    if level:
        task_names = {}
        for task in plan:
            name = f"L{task['layer']:02d} · {SWIMLANE_TASK_NAMES.get(task['name'], task['name'])}"
            if "part" in task:
                name = f"{name} · {task['part']}"
            if "kv_head" in task:
                name = f"{name} · KV head {task['kv_head']}"
            if "collector_band" in task:
                name = f"{name} · Collector band {task['collector_band']}"
            if "column_group" in task:
                name = f"{name} · K group {task['column_group']}"
            task_names[str(task["task_id"])] = name
        write_json(target / "name_map_qwen.json", {"level": 2, "task_id_to_name": task_names})


def collect_logits(worker, root, windows, meta):
    norm = scratch_data(worker, root, "normalized", torch.bfloat16, HIDDEN).float()
    shards = [
        scratch_data(worker, window, "logits", torch.bfloat16, weights.vocab_count)
        for window, weights in zip(windows, meta, strict=True)
    ]
    logits = torch.cat(shards).float()
    if logits.numel() != VOCAB:
        raise ValueError("vocabulary partition does not cover the output")
    score, greedy = struct.unpack("=fi", bytes(scratch_data(worker, root, "best", torch.uint8, 8).tolist()))
    if greedy != logits.argmax().item() or score != logits[greedy].item():
        raise ValueError(f"device greedy result {greedy} disagrees with the computed vocabulary")
    return norm, logits, greedy


def collect_ffn_tiles(worker, windows, metadata, plan, out):
    layers = sorted({row["layer"] for row in plan if row["name"] in ("GATE_UP", "O_FFN_DOWN")})
    if not layers:
        return
    per_core = []
    for core, (window, weights) in enumerate(zip(windows, metadata, strict=True)):
        counts = scratch_data(worker, window, "ffn_tiles", torch.int32, LAYERS * 4).reshape(LAYERS, 4)[layers]
        for layer, row in zip(layers, counts.tolist(), strict=True):
            blocks = weights.layers[layer].ffn_width // 32
            partner = weights.gate_partners[layer][core]
            other = abs(partner) - 1
            if partner:
                blocks += metadata[other].layers[layer].ffn_width // 32
            rotation = 0 if partner else core + layer
            expected = [sum((block + rotation) % 4 == pe for block in range(blocks)) for pe in range(4)]
            if row != expected:
                raise ValueError(f"Core {core}, layer {layer}: inconsistent measured FFN tile distribution {row}")
        per_core.append({"core_id": core, "tiles": counts.tolist()})
    write_json(
        out / "ffn_tiles.json", {"rows_per_tile": 32, "layer_ids": layers, "pe_ids": list(range(4)), "cores": per_core}
    )


def read_inputs(options):
    # Full decode reads only the prompt token and position from the decode fixture.
    with safe_open(str(options.reference / f"{options.case}.safetensors"), framework="pt") as fixture:
        token_tensor = fixture.get_tensor("token_id")
        position_tensor = fixture.get_tensor("position")
        previous_hidden = (
            fixture.get_slice("hidden_states")[options.layer - 1].to(torch.bfloat16)
            if options.layer is not None and options.layer > 0 and not options.state
            else None
        )
    prefix = load_file(str(options.reference / "prefix.safetensors"))
    token, position = int(token_tensor.item()), int(position_tensor.item())
    if position != CONTEXT - 1:
        raise ValueError("expected 511 historical KV positions")
    return token_tensor, position_tensor, token, position, previous_hidden, prefix


def run(options):
    torch.set_num_threads(1)
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # DynamoRIO opens its raw data file before starting the application.
    active_raw = out / "memory_access_records.jsonl" if os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID") else None
    existing = [p for p in out.rglob("*") if p.is_file() and p != active_raw]
    if existing:
        raise ValueError(f"choose a new output directory: {existing[0]} already exists")
    token_tensor, position_tensor, token, position, previous_hidden, prefix = read_inputs(options)
    layers = list(range(LAYERS)) if options.layer is None else [options.layer]
    if options.stages is not None and options.layer is None:
        raise ValueError("--stages requires --layer")
    policy = options.communication or (
        "task" if options.layer is not None else "incore" if options.embedding_dep else "distensor"
    )
    worker = Worker(WorkerSpec(2, device_id=options.device), runtime="host_build_graph", platform="wsesim")
    worker.init()
    try:
        memory = worker.device_memory()
        windows = [memory.get_base_addr(coreid=c) for c in range(CORES)]
        global_mem = memory.get_base_addr(memory="global")
        if global_mem.nbytes < KV_BYTES:
            raise ValueError(f"Global KV cache requires {KV_BYTES} bytes")
        meta, layout = upload_weights(worker, windows, options.model, head_owned_qkv=True)
        geometry = {
            "cores": layout,
            "scratch_offset": SCRATCH_OFFSET,
            "scratch": [
                {"name": name, "offset": SCRATCH_OFFSET + getattr(Scratch, name).offset, "bytes": ct.sizeof(dtype)}
                for name, dtype in Scratch._fields_
            ],
            "global_kv": {"offset": 0, "bytes": KV_BYTES, "axes": ["layer", "head", "key_or_value", "time", "dim"]},
            "sync": {"offset": 0, "bytes": SYNC_BYTES},
        }
        cache = torch.zeros((LAYERS, KV_HEADS, 2, CONTEXT, HEAD), dtype=torch.bfloat16)
        for kind, name in enumerate(("key", "value")):
            cache[:, :, kind, :position] = prefix[name].permute(0, 2, 1, 3)
        worker.copy_to(global_mem, cache)
        geometry["global_kv"].update(
            base=global_mem.base,
            window_bytes=global_mem.nbytes,
            host_copy={"offset": 0, "bytes": cache.nbytes},
        )
        graph = Decode(meta, policy, lowering=options.lowering, embedding_dep=options.embedding_dep).build(token)
        if options.layer is not None:
            select_stages(graph, options.layer, options.stages)
        blank = torch.zeros(Scratch.arrivals.size, dtype=torch.uint8)
        for window in windows:
            worker.copy_to(window + SCRATCH_OFFSET + Scratch.arrivals.offset, blank)
        pools = embedding_pools(token, graph.embedding_dep if graph.packed else policy)
        handle = worker.register(build(out, pools=pools, graph=graph))
        state = load_file(str(options.state)) if options.state else None
        plan = graph.schedule
        restore_layer(worker, windows, global_mem, plan[0], state, previous_hidden, token, position)
        restored_bytes = SINGLE_LAYER_SCRATCH_BYTES if state is not None else 0
        if previous_hidden is not None:
            restored_bytes = previous_hidden.nbytes
        write_json(out / "memory_annotations.json", memory_annotations(geometry, restored_bytes))

        def decode(directory):
            launch_calendar(
                worker,
                handle,
                windows,
                global_mem,
                plan,
                (token, position),
                options.enable_chip_swimlane,
                directory,
            )
            collect_ffn_tiles(worker, windows, meta, plan, directory)
            hidden_rows, keys, values = [], [], []
            norm, logits, greedy = None, None, None
            stop = plan[-1]["stage"] + 1
            for layer in layers:
                root = windows[root_core(layer)]
                if len(layers) == 1 and stop <= PHASES.index("O_FFN_DOWN"):
                    hidden = scratch_data(worker, root, "hidden", torch.bfloat16, HIDDEN)
                else:
                    hidden = read_hidden_archive(worker, windows, layer)
                hidden_rows.append(hidden.float())
                append = torch.stack(
                    [
                        torch.stack(
                            [
                                copy_at(worker, global_mem + kv_offset(layer, h, k, position), torch.bfloat16, HEAD)
                                for k in range(2)
                            ]
                        )
                        for h in range(KV_HEADS)
                    ]
                )
                keys.append(append[:, 0].contiguous())
                values.append(append[:, 1].contiguous())
                if options.save_state:
                    scratch = torch.stack(
                        [copy_at(worker, w + SCRATCH_OFFSET, torch.uint8, SINGLE_LAYER_SCRATCH_BYTES) for w in windows]
                    )
                    save_file(
                        {
                            "scratch": scratch,
                            "append": append,
                            "resume": torch.tensor([layer, stop, token, position]),
                        },
                        str(options.save_state),
                    )
                if layer == LAYERS - 1 and (len(layers) > 1 or stop == len(PHASES)):
                    norm, logits, greedy = collect_logits(worker, root, windows, meta)

            actual = {
                "layer_ids": torch.tensor(layers),
                "token_id": token_tensor,
                "position": position_tensor,
                "hidden_states": torch.stack(hidden_rows),
                "key_append": torch.stack(keys),
                "value_append": torch.stack(values),
            }
            if logits is not None:
                actual.update(final_norm=norm, logits=logits, greedy_token=torch.tensor([greedy]))
            return actual, greedy

        actual, greedy = decode(out)
        if options.repeat > 1:
            # Retain the Worker's sync SRAM across calls. A stale ready
            # word would let a reader consume the next invocation too early.
            blank = torch.zeros(SCRATCH_BYTES, dtype=torch.uint8)
            for attempt in range(2, options.repeat + 1):
                directory = out / f"replay-{attempt}"
                directory.mkdir()
                for window in windows:
                    worker.copy_to(window + SCRATCH_OFFSET, blank)
                worker.copy_to(global_mem, cache)
                replay, _ = decode(directory)
                for key, value in actual.items():
                    lhs = value.reshape(-1).view(torch.uint8)
                    rhs = replay[key].reshape(-1).view(torch.uint8)
                    if not torch.equal(lhs, rhs):
                        raise RuntimeError(f"Qwen replay {attempt} changed {key}")

        trace = json.loads((out / "wse_sram.json").read_text())
        for item, static in zip(layout, trace["cores"][:CORES], strict=True):
            item["capacity"] = static["capacity"]
            item["reserve"] = static["reserve"]
        write_json(out / "layout.json", geometry)
        save_file(actual, str(out / "actual.safetensors"))
        packed = graph.packed
        split_format = "lossless_bf16" if graph.incore else "raw_bf16"
        write_json(
            out / "manifest.json",
            {
                "model": "Qwen3-1.7B",
                "repeat": options.repeat,
                "mode": options.mode,
                "attention_output": "row_sharded",
                "attention_residual": split_format,
                "ffn_output": "row_sharded",
                "ffn_input": split_format,
                "ffn_stream": False,
                "down_column_groups": len(layers) > 1,
                "down_chunk_schedule": len(layers) > 1,
                "packed_down_carry": graph.incore,
                "ffn_collectors": [list(meta[0].ffn_collectors[layer]) for layer in layers] if len(layers) > 1 else [],
                "down_column_cuts": [list(cuts) for cuts in meta[0].down_cuts] if len(layers) > 1 else [],
                "down_group_cores": [
                    [[(root_core(layer) + rank) % CORES for rank in group] for group in meta[0].down_ranks[layer]]
                    for layer in layers
                ]
                if len(layers) > 1
                else [],
                "packed_residual": graph.incore,
                "residual_exponent_prefix": graph.incore,
                "residual_last_writer": False,
                "shared_hidden_rms": False,
                "shared_attention_rms": False,
                "cached_attention_exponents": len(layers) > 1,
                "attention_query_pair_ready": len(layers) > 1,
                "attention_early_value_prefetch": len(layers) > 1,
                "kv_page_rows": KV_PAGE_ROWS,
                "attention_rms_last_publisher": False,
                "gate_up_early_compute": graph.generated and graph.lowering != "fused",
                "gate_columns": [list(meta[0].gate_partners[layer]) for layer in layers] if len(layers) > 1 else [],
                "gate_column_split": GATE_COLUMN_SPLIT if len(layers) > 1 else 0,
                "packed_gate_carry": graph.incore,
                "ffn_coalesced_upload": False,
                "direct_ffn_spill": False,
                "ffn_local_edges": False,
                "down_local_prefix": len(layers) > 1,
                "down_singleton_prefix": len(layers) > 1,
                "down_local_segments": len(layers) > 1,
                "ffn_first_shards": [list(meta[0].ffn_first_shards[layer]) for layer in layers]
                if len(layers) > 1
                else [],
                "ffn_collector_trim": False,
                "head_owned_qkv": len(layers) > 1,
                "packed_embedding": False,
                "embedding_dep": graph.embedding_dep if packed else None,
                "split_graph": not graph.fuse_delivery,
                "logical_steps": len(graph.tasks),
                "logical_cross_core_bytes": graph.logical_cross_core_bytes if not graph.debug else None,
                "lowering": graph.lowering,
                "communication": policy,
                "fused_first_attention": False,
                "embedding_qkv_columns": len(layers) > 1,
                "embedding_record_cuts": EMBEDDING_RECORD_CUTS if packed else (),
                "qkv_chunk_schedule": len(layers) > 1,
                "qkv_column_cuts": QKV_COLUMN_CUTS if len(layers) > 1 else (),
                "qkv_rotary_reuse": False,
                "down_within_ffn": False,
                "hidden_archive_cores": [
                    [hidden_archive_core(layer, lane, True) for lane in range(4)] for layer in range(LAYERS)
                ],
                "cross_layer_pipeline": False,
                "resident_decoder": False,
                "resident_tail": False,
                "layer_calendar": len(layers) > 1,
                "output_tail_carry": False,
                "output_carry_pes": PES,
                "output_context_slices": len(layers) > 1,
                "raw_local_inputs": len(layers) > 1,
                "output_context_chunk_schedule": len(layers) > 1,
                "output_column_cuts": list(OUTPUT_COLUMN_CUTS) if len(layers) > 1 else [],
                "output_ranks": [list(output_compute_ranks(layer > layers[0])) for layer in layers]
                if len(layers) > 1
                else [],
                "hidden_input": split_format,
                "case": options.case,
                "token_id": token,
                "position": position,
                "layers": layers,
                "stages": options.stages,
                "layer_input": "device"
                if options.layer is None
                else ("snapshot" if state else "reference" if options.layer else "embedding"),
                "greedy": greedy,
            },
        )
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("compact",), default="compact")
    parser.add_argument("--case", choices=("primary", "alternate"), default="primary")
    parser.add_argument(
        "--embedding-dep",
        choices=EMBEDDING_MODES,
        help="Diagnose embedding TSTORE with per-Block arrivals, Task completion (auto), or a DDF transfer",
    )
    parser.add_argument(
        "--communication",
        choices=SPLIT,
        help="Choose InCore, explicit Tasks or layout-generated communications (default)",
    )
    parser.add_argument(
        "--lowering",
        choices=("fused", "split", "stream"),
        help="Use separate products and streamed reductions (default), staged split, or fused projections",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="Run this full decode repeatedly on one Worker and check bitwise equality"
    )
    parser.add_argument("--layer", type=int, choices=range(LAYERS))
    parser.add_argument("--stages", help="half-open stage interval FIRST:STOP, with --layer")
    parser.add_argument("--state", type=Path, help="resume an explicitly saved single-layer scratch image")
    parser.add_argument("--save-state", type=Path, help="write a snapshot after the last requested stage")
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--enable-chip-swimlane", nargs="?", const=4, default=0, type=int, choices=range(5))
    add_wse_trace_options(parser.add_argument)
    options = parser.parse_args()
    if options.repeat < 1 or (options.repeat > 1 and options.layer is not None):
        parser.error("--repeat needs a positive count and a full decode for multiple calls")
    if options.lowering and options.communication != "distensor":
        parser.error("--lowering requires --communication distensor")
    if options.communication and options.layer is not None:
        parser.error("--communication requires full decode")
    if options.communication and options.embedding_dep:
        parser.error("choose --communication or the embedding diagnostic --embedding-dep")
    if options.embedding_dep and options.layer is not None:
        parser.error("--embedding-dep requires full decode")
    if (options.save_state or options.state) and options.layer is None:
        parser.error("snapshots require --layer")
    memory, sync = options.enable_memory_trace, options.enable_sync_trace
    if memory or sync:
        from simpler_setup.tools.wse.runner import capture_directory, run_capture  # noqa: PLC0415

        if capture_directory() is None:
            run_capture(
                options.out.resolve(),
                [sys.executable, "-m", __spec__.name, *sys.argv[1:]],
                memory=memory,
                sync=sync,
                chip_level=options.enable_chip_swimlane,
            )
            return
    run(options)
    if options.enable_chip_swimlane and not (memory or sync):
        from simpler_setup.tools.wse.capture_export import export_capture  # noqa: PLC0415

        export_capture(options.out.resolve(), memory=False, sync=False, chip_level=options.enable_chip_swimlane)


if __name__ == "__main__":
    main()
