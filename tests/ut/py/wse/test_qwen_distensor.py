# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pre-upload checks on distributed Qwen checkpoint layouts."""

import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from simpler.wse.distensor import VerificationError

from examples.wse.host_build_graph.qwen3_1_7b_decode import capacity_audit, run
from examples.wse.host_build_graph.qwen3_1_7b_decode.deployment import CORES, LAYERS, checked_weight_slices, core_layout
from examples.wse.host_build_graph.qwen3_1_7b_decode.split import Decode, Explicit, address, carry_groups
from simpler_setup.kernel_compiler import KernelCompiler

EMBED = "model.embed_tokens.weight"
KEY_NORM = "model.layers.0.self_attn.k_norm.weight"


def _plans(partitioned=True, initial_layer=0):
    # Only the safetensors header is needed for placement.
    shapes = {EMBED: (151936, 2048), "model.norm.weight": (2048,)}
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix + norm + ".weight"] = (2048,)
        for norm in ("q_norm", "k_norm"):
            shapes[prefix + f"self_attn.{norm}.weight"] = (128,)
        for field in "qkvo":
            shapes[prefix + f"self_attn.{field}_proj.weight"] = (2048 if field in "qo" else 1024, 2048)
        for field in ("gate", "up", "down"):
            shapes[prefix + f"mlp.{field}_proj.weight"] = (2048, 6144) if field == "down" else (6144, 2048)

    def header(name):
        return SimpleNamespace(get_dtype=lambda: "BF16", get_shape=lambda: list(shapes[name]))

    sources = {"weights": SimpleNamespace(get_slice=header)}
    index = dict.fromkeys(shapes, "weights")
    plans = [
        core_layout(core, index, sources, [0] * CORES, head_owned_qkv=partitioned, initial_layer=initial_layer)
        for core in range(CORES)
    ]
    return shapes, plans


@pytest.mark.parametrize(("partitioned", "start"), [(True, 0), (True, 4), (False, 0)])
def test_checkpoint_slices_match_consumer_roles(partitioned, start):
    shapes, plans = _plans(partitioned, start)
    slices = checked_weight_slices(shapes, plans, head_owned_qkv=partitioned)
    core = plans[0][0]
    assert slices[0, core.vocab_offset] == (slice(0, 4192), slice(0, 2048))
    assert slices[0, core.layers[0].output] == (
        (slice(0, 512), slice(0, 592)) if partitioned else (slice(0, 128), slice(0, 2048))
    )
    lane = 2 if partitioned else 0
    assert slices[lane, plans[lane][0].layers[0].k_norm] == (slice(0, 128),)


@pytest.mark.parametrize("name", [EMBED, "self_attn.o", "self_attn.q", "mlp.down", "mlp.gate"])
def test_exchanging_equal_size_tiles_preserves_coverage_but_breaks_consumption(name):
    shapes, plans = _plans()
    key = name if name == EMBED else f"model.layers.0.{name}_proj.weight"
    entries = [r for _, weights, _ in plans for r in weights if r["name"] == key]
    a, b = next((a, b) for i, a in enumerate(entries) for b in entries[i + 1 :] if a["bytes"] == b["bytes"])
    for field in ("low", "high", "columns"):
        if field in a:
            a[field], b[field] = b[field], a[field]
    with pytest.raises(VerificationError, match="consumer"):
        checked_weight_slices(shapes, plans, head_owned_qkv=True)


@pytest.mark.parametrize("fault", ["overlap", "tail", "size", "missing", "alias", "owner"])
def test_invalid_upload_plan(fault):
    shapes, plans = _plans()
    first = plans[0][1]
    last = plans[-1][1]
    assert first[-1]["name"] == last[-1]["name"] == EMBED
    if fault == "overlap":
        last[-1]["low"] -= 1
        last[-1]["high"] -= 1
    elif fault == "tail":
        last.pop()
    elif fault == "size":
        last[-1]["bytes"] -= 2
    elif fault == "missing":
        for _, records, _ in plans:
            records[:] = [r for r in records if r["name"] != KEY_NORM]
    elif fault == "owner":
        q = next(r for r in first if r["name"] == KEY_NORM.replace("k_norm", "q_norm"))
        k = next(r for r in plans[2][1] if r["name"] == KEY_NORM)
        k["name"], q["name"] = q["name"], k["name"]
    else:
        first[-1]["offset"] = first[-2]["offset"]
    with pytest.raises(VerificationError):
        checked_weight_slices(shapes, plans, head_owned_qkv=True)


def test_identically_sized_norm_replicas_must_match_consumer_offsets():
    shapes, plans = _plans()
    records = plans[0][1]
    before = next(r for r in records if r["name"] == "model.layers.0.input_layernorm.weight")
    after = next(r for r in records if r["name"] == "model.layers.0.post_attention_layernorm.weight")
    before["name"], after["name"] = after["name"], before["name"]
    with pytest.raises(VerificationError, match="consumer"):
        checked_weight_slices(shapes, plans, head_owned_qkv=True)


def test_embedding_pool_owner_matches_checkpoint_shard():
    _, plans = _plans()
    for owner, (meta, *_) in enumerate(plans):
        for token in (meta.vocab_first, meta.vocab_first + meta.vocab_count - 1):
            receivers = {core: 16 * 1024 for core in range(CORES)}
            assert run.embedding_pools(token, None) == {}
            for mode in ("data-driven", "auto"):
                assert run.embedding_pools(token, mode) == receivers
            assert run.embedding_pools(token, "ddf") == {**receivers, owner: 16 * 1024 + 32 * (4096 + 64)}
    for token in (-1, run.VOCAB):
        with pytest.raises(ValueError, match="vocabulary"):
            run.embedding_pools(token, "ddf")


def test_embedding_delivery_adds_one_task_to_full_decode_only():
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    token = meta[-1].vocab_first

    def lower(mode):
        graph = Decode(meta, "incore", embedding_dep=mode).build(token)
        graph.lower()
        return [row["name"] for row in graph.schedule]

    direct = lower("data-driven")
    assert direct == lower("auto")
    staged = lower("ddf")
    assert len(direct) == 144 and len(staged) == 145
    assert staged.pop(1) == "HIDDEN_GATHER"
    assert staged == direct


@pytest.mark.parametrize("policy", ["incore", "task", "distensor"])
def test_physical_routes_are_source_pushes_with_unique_local_slots(policy):
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    graph = Decode(meta, policy).build(meta[-1].vocab_first)
    tasks, blocks, packets = graph.lower()
    assert [task["task_id"] for task in graph.schedule] == list(range(len(tasks)))
    assert (
        sum(row.get("transport") == "tensor" for row in graph.schedule)
        == {"task": 338, "distensor": 142, "incore": 0}[policy]
    )
    for _, _, first, count, *_ in tasks:
        sends, receives = [], []
        for core, _, start, ns, nw, successor, *link in blocks[first : first + count]:
            for peer, *packet in packets[start : start + ns]:
                sends.append((core, peer, *packet))
            for slot, (peer, *packet) in enumerate(packets[start + ns : start + ns + nw]):
                assert packet[-1] == slot < 64
                receives.append((peer, core, *packet))
            if successor:
                assert core != successor - 1 and link[-1] > 0
        assert sorted(sends) == sorted(receives)


def test_generated_deliveries_materialize_after_layout_verification(monkeypatch):
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    token = meta[-1].vocab_first
    baseline = Decode(meta, "incore").build(token)
    _, _, expected_packets = baseline.lower()

    def reject_explicit(*args):
        pytest.fail("DistTensor must obtain routes and projection order from the declared layout")

    monkeypatch.setattr(Explicit, "routes", reject_explicit)
    monkeypatch.setattr(Decode, "explicit_projection", reject_explicit)
    for lowering in ("split", "fused", "stream"):
        graph = Decode(meta, "distensor", lowering=lowering).build(token)
        logical = graph.plan.copy()
        tasks, blocks, packets = graph.lower()
        assert graph.plan == logical
        # The current K and V move directly to the attention owner in addition
        # to the InCore decoder's existing logical packet set.
        extra = Counter(packets) - Counter(expected_packets)
        assert not (Counter(expected_packets) - Counter(packets))
        assert sum(extra.values()) == 2 * LAYERS * 8
        assert all(p[1] == p[2] == address("prepared") + 512 and p[3] == 512 for p in extra)
        for _, _, first, count, _, op in tasks:
            if op == "ddf::Operation::Reduce":
                group = blocks[first : first + count]
                assert len({bool(b[5]) for b in group}) == 1
                assert not {b[0] for b in group} & {b[5] - 1 for b in group}
        deliveries = [row for row in graph.schedule if row.get("transport") == "tensor"]
        assert len(deliveries) == 142
        assert all(row["operation"] in ("Copy", "Gather", "AllGather") for row in deliveries)
        assert all("delivery" not in row for row in graph.schedule)
        assert graph.embedding_dep == ("ddf" if lowering == "split" else "data-driven")
        assert graph.schedule[1]["name"] == "HIDDEN_GATHER"
        assert (len(logical), len(tasks)) == ((286, 538) if lowering == "fused" else (398, 650))


def test_carry_waves_validate_placement_and_order():
    assert carry_groups([0, 1, 2, 3], {3: (1,), 0: (2,)}) == [[2], [3], [0], [1]]
    for links in ({0: (2,), 1: (1,)}, {1: (3,)}, {1: (1,), 0: (1,)}):
        with pytest.raises(ValueError):
            carry_groups([0, 1], links)


def test_stream_products_precede_local_folds_and_only_folds_wait_for_carries():
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    graph = Decode(meta, "distensor").build(meta[0].vocab_first)
    tasks, blocks, _ = graph.lower()
    calendar = {"cores": [[] for _ in range(CORES)]}
    pending = {}
    for stage, (_, _, first, count, _, _) in zip(graph.schedule, tasks, strict=True):
        if stage.get("part") not in ("partial", "reduce"):
            continue
        for core, _, _, _, _, successor, *_ in blocks[first : first + count]:
            row = {"task": stage["task_id"], "tensor_waits": pending.pop(core, [])}
            calendar["cores"][core].append(row)
            if successor:
                pending[successor - 1] = [{"task": row["task"]}]
    assert not pending
    assert capacity_audit.check_ordered_reductions(graph.schedule, calendar, range(LAYERS)) == {
        "products": 2800,
        "folds": 2800,
        "carry_waits": 1568,
    }
    lane = next(rows for rows in calendar["cores"] if rows[1]["tensor_waits"])
    lane[0]["tensor_waits"] = lane[1]["tensor_waits"]
    with pytest.raises(ValueError, match="Product waits"):
        capacity_audit.check_ordered_reductions(graph.schedule, calendar, range(LAYERS))


def test_replica_placement_prefers_local_bytes_and_rotates_ties():
    graph = Decode([], "distensor")
    # Receiver 9 has the largest local slice. Equally remote peers
    # switch order when the layer's first rank moves from Core 0 to 5.
    incoming = {1: [(9, 0, 0, 64)], 5: [(9, 0, 0, 64)], 9: [(9, 0, 0, 64)]}
    assert graph._groups(0, {}, incoming, {}, {}) == [[9, 1, 5]]
    assert graph._groups(1, {}, incoming, {}, {}) == [[9, 5, 1]]


def test_debug_snapshot_stage_owns_its_input_and_final_gather():
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    graph = Decode(meta, "task").build(meta[-1].vocab_first)
    run.select_stages(graph, 27, "1:3")
    graph.lower()
    assert [row["name"] for row in graph.schedule] == ["QKV", "QKV_CARRY", "QKV", "ATTENTION", "CONTEXT_GATHER"]
    assert [row["stage"] for row in graph.schedule] == [1, 1, 1, 2, 2]


def test_explicit_carries_have_distinct_delivery_tasks():
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    # The embedding source can sit outside the initial QKV placement.
    explicit = Decode(meta, "task").build(meta[-1].vocab_first)
    assert len(explicit.tasks) == 706
    assert sum(task[-1] != "Compute" for task in explicit.tasks) == 338
    assert all(
        key > max(explicit.inputs[start : start + count], default=0) for _, key, start, count, _, _ in explicit.blocks
    )
    for layer in range(LAYERS):
        names = {stage["name"] for stage in explicit.plan if stage["layer"] == layer}
        assert {
            "QKV_CARRY",
            "CONTEXT_GATHER",
            "OUTPUT_CARRY",
            "RESIDUAL_GATHER",
            "GATE_CARRY",
            "FFN_GATHER",
            "DOWN_CARRY",
        } <= names


def test_ordered_projection_allows_concurrent_local_products():
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    token = meta[-1].vocab_first
    baseline = Decode(meta, "task").build(token)
    graphs = [Decode(meta, "distensor", lowering=policy).build(token) for policy in ("split", "fused", "stream")]
    assert Decode(meta, "distensor").lowering == "stream"
    with pytest.raises(ValueError, match="distensor"):
        Decode(meta, "task", lowering="fused")
    with pytest.raises(ValueError, match="distensor"):
        Decode(meta, "distensor", lowering="other")

    def routes(graph, *, omit_residuals=False):
        # Retain the layer in the comparison. Reusing a scratch offset
        # across layers does not imply the two versions are interchangeable.
        result = []
        for info, (layer, _, first, count, *_) in zip(graph.plan, graph.tasks, strict=True):
            if omit_residuals and info["name"] == "KV_APPEND":
                continue
            if omit_residuals and info["name"] in ("HIDDEN_GATHER", "RESIDUAL_GATHER", "VOCAB_GATHER"):
                continue
            for c, key, _, _, start, n_moves in graph.blocks[first : first + count]:
                for owner, src, dst, n in graph.moves[start : start + n_moves]:
                    result.append((layer, owner, c, src, dst, n))
                if key in graph.links:
                    owner, src, dst, n, _ = graph.links[key]
                    if n:
                        result.append((layer, owner, c, src, dst, n))
        return sorted(result)

    expected_routes = routes(graphs[0])
    assert routes(graphs[0], omit_residuals=True) == routes(baseline, omit_residuals=True)
    for graph in graphs:
        assert len(graph.tasks) == (286 if graph.lowering == "fused" else 398)
        assert routes(graph) == expected_routes
        assert (
            0 < graph.logical_cross_core_bytes == graphs[0].logical_cross_core_bytes < baseline.logical_cross_core_bytes
        )
        for layer in range(LAYERS):
            for name, ranks in (("QKV", 32), ("OUTPUT_PROJECTION", 16), ("GATE_UP", 36), ("DOWN", 16)):
                sequence = [t for t in graph.plan if t["name"] == name and t["layer"] == layer]
                expected = ["fused"] if graph.lowering == "fused" else ["partial", "reduce"]
                assert [t["part"] for t in sequence] == expected
                _, _, start, count, *_ = graph.tasks[sequence[0]["task_id"]]
                rows = graph.blocks[start : start + count]
                assert len({b[0] for b in rows}) == count == ranks
                assert all(max(graph.inputs[i : i + n]) < rows[0][1] for _, _, i, n, _, _ in rows)
                if graph.lowering != "fused":
                    assert all(key not in graph.links for _, key, *_ in rows)
                    _, _, begin, count, *_ = graph.tasks[sequence[1]["task_id"]]
                    assert count == ranks
                    for product, fold in zip(rows, graph.blocks[begin : begin + count], strict=True):
                        core, key, index, arity, *_ = fold
                        assert core == product[0] and key in graph.links
                        assert graph.inputs[index : index + arity] == [product[1]]


def test_projection_views_cover_local_k_residual_and_rms_once():
    _, plans = _plans()
    meta = [m for m, *_ in plans]
    graph = Decode(meta, "distensor").build(meta[-1].vocab_first)
    for info, (layer, _, first, count, *_) in zip(graph.plan, graph.tasks, strict=True):
        name = info["name"]
        if name not in ("HIDDEN_GATHER", "RESIDUAL_GATHER", "VOCAB_GATHER"):
            continue
        root = (4 * layer + layer % 4) % CORES
        for core, _, _, _, index, n in graph.blocks[first : first + count]:
            rank = (core - root) % CORES
            low, high = 0, 2048
            tail = []
            if name == "HIDDEN_GATHER":
                low, high = (0, 888) if rank % 2 else (888, 2048)
                tail = [25, 27, 28, 30] if layer else [24, 26, 28, 30]
            if name == "RESIDUAL_GATHER":
                partner = meta[0].gate_partners[layer][core]
                low, high = (888 if partner < 0 else 0, 888 if partner > 0 else 2048)
                tail = list(meta[0].down_ranks[layer][-1])
            expected = set(range(low, high))
            if rank in tail:
                start = tail.index(rank) * 512
                expected.update(range(start, start + 512))
            base = address("after_attention" if name == "RESIDUAL_GATHER" else "hidden")
            got = []
            sums = []
            for _, _, out, size in graph.moves[index : index + n]:
                if base <= out < base + 4096:
                    got.extend(range((out - base) // 2, (out - base + size) // 2))
                else:
                    sums.extend(range(out - address("rms_partial"), out - address("rms_partial") + size))
            assert sorted(got) == sorted(expected)
            assert sorted(sums) == list(range(16))


def test_lossless_bf16_frames(tmp_path):
    compiler = KernelCompiler("wsesim")
    binary = tmp_path / "qwen_wire_check"
    kernels = Path(run.__file__).parent / "kernels"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            "-O2",
            f"-I{kernels}",
            str(Path(__file__).with_name("qwen_wire_check.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=20)
