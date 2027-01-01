# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Distributed logical values checked on the host before WSE submission."""

from typing import cast

import pytest
from simpler.wse.distensor import (
    Copy,
    DistTensor,
    Layout,
    Movement,
    OpaqueWrite,
    Shard,
    Slot,
    SumFP32,
    VerificationError,
    redistribute,
)


def test_replicated_ragged_shards_and_shared_read():
    value = DistTensor("Q", (8, 7), "bf16", version=3)
    left, right = ((0, 8), (0, 3)), ((0, 8), (3, 7))
    layout = value.bind((Shard(2, 0, left), Shard(3, 0, left), Shard(3, 48, right), Shard(4, 0, right)), replicas=2)
    assert layout.require(3, right) == Shard(3, 48, right, 64)
    assert layout.require(4, left, allow_remote=True) == layout.require(2, left)
    with pytest.raises(VerificationError, match="local"):
        layout.require(4, left)
    with pytest.raises(VerificationError, match="missing"):
        layout.require(3)


@pytest.mark.parametrize(
    ("pieces", "reason"),
    [
        ([Shard(0, 0, ((0, 3),))], "cover"),
        ([Shard(0, 0, ((0, 3),)), Shard(1, 0, ((2, 4),))], "overlap"),
        ([Shard(0, 0, ((0, 5),))], "bounds"),
        ([Shard(0, 0), Shard(0, 16)], "Core"),
        ([Shard(0, 0), Shard(1, 0)], "replica"),
        ([Shard(0, 0, ((0, 2),)), Shard(0, 4, ((2, 4),))], "storage"),
        ([Shard(0, 0, nbytes=4)], "bytes"),
    ],
)
def test_reject_invalid_layout(pieces, reason):
    with pytest.raises(VerificationError, match=reason):
        DistTensor("weight", (4,), "fp32").bind(pieces)


def test_reduce_before_replica():
    cores = (36, 0, 108, 72)
    x = DistTensor("KV", (2, 64), "fp32")
    local = tuple(Shard(c, 0) for c in cores)
    partial = x.partial(local, axis="K", members=cores)
    target = x.bind(local, replicas=4)
    with pytest.raises(VerificationError, match="ordered sum"):
        partial.verify(target, [], width=32)
    plan = partial.all_reduce(target, width=32, owners=cores[:2])
    assert plan.output == target
    assert len(plan.effects) == 16


def test_reduce_scatter_then_all_gather():
    x = DistTensor("X", (2, 8), "fp32")
    cores = (36, 0)
    local = [Shard(c, 0) for c in cores]
    parts = x.partial(local, axis="K", members=cores)
    rows = x.bind([Shard(c, 64, ((i, i + 1), (0, 8))) for i, c in enumerate(cores)])
    reduced = parts.reduce_scatter(rows, width=4)
    assert reduced.effects[2] == SumFP32((Slot(36, 32), Slot(0, 32)), Slot(0, 64))
    out = x.bind([Shard(c, 96) for c in cores], replicas=2)
    with pytest.raises(VerificationError, match="missing delivery"):
        parts.verify(out, reduced.effects, width=4)
    gather = [
        Copy(Slot(cores[row], 64 + i), Slot(c, 96 + 32 * row + i)) for row in range(2) for c in cores for i in (0, 16)
    ]
    parts.verify(out, [*reduced.effects, *gather], width=4)


def test_low_level_gather_keeps_contributions_partial_until_local_sum():
    # Manual effects can be assembled independently of the checking layer.
    members = (1, 2, 0)
    gather = [
        Copy(Slot(owner, 0), Slot(dst, 64 + rank * 16)) for owner, rank in zip(members, range(3)) for dst in members
    ]
    local = [SumFP32(tuple(Slot(c, i) for i in (64, 80, 96)), Slot(c, 64)) for c in members]
    x = DistTensor("scores", (1, 4), "fp32", version=2)
    parts = x.partial([Shard(c, 0) for c in members], axis="K", members=members)
    out = x.bind([Shard(c, 64) for c in members], replicas=3)
    with pytest.raises(VerificationError, match="ordered sum"):
        parts.verify(out, gather, width=4)
    parts.verify(out, gather + local, width=4)
    with pytest.raises(VerificationError, match="unverified kernel"):
        parts.verify(out, [*gather, *local, OpaqueWrite(Slot(0, 64))], width=4)


def test_non_associative_order_and_true_aliases():
    x = DistTensor("projection", (1, 4), "fp32")
    cores = (2, 3, 4)
    p = x.partial([Shard(c, 0) for c in cores], axis="K", members=cores)
    out = x.bind([Shard(4, 0)])
    a, b, c = (Slot(k, 0) for k in cores)
    copy = Slot(7, 0)
    p.verify(out, [Copy(a, copy), SumFP32((copy, b), a), SumFP32((a, c), c)], width=4)
    for actions in (
        [Copy(a, copy), SumFP32((a, copy, c), c)],
        [SumFP32((a, b), c)],
        [SumFP32((b, c), c), SumFP32((a, c), c)],
        [SumFP32((b, a, c), c)],
    ):
        with pytest.raises(VerificationError, match="projection@0 tile 0 on Core 4"):
            p.verify(out, actions, width=4)


def test_wrong_row_stale_version_and_damaged_buffers():
    x = DistTensor("score", (2, 4), "fp32", version=24)
    p = x.partial([Shard(0, 0), Shard(1, 0)], axis="K", members=(0, 1))
    stale = DistTensor("score", (2, 4), "fp32", version=20)
    old = stale.partial([Shard(0, 32), Shard(1, 32)], axis="K", members=(0, 1))
    out = x.bind([Shard(2, 0)])
    plan = [SumFP32((Slot(0, i), Slot(1, i)), Slot(2, i)) for i in (0, 16)]
    p.verify(out, plan, width=4)
    for source in (Slot(2, 16), Slot(0, 32)):
        with pytest.raises(VerificationError, match="ordered sum"):
            p.verify(out, [*plan, Copy(source, Slot(2, 0))], width=4, other_inputs=(old,))
    with pytest.raises(VerificationError, match="version mismatch"):
        p.verify(stale.bind([Shard(2, 0)]), plan, width=4)
    with pytest.raises(VerificationError, match="Overlapping"):
        p.verify(out, [*plan, OpaqueWrite(Slot(2, 4))], width=4)
    with pytest.raises(VerificationError, match="before definition"):
        p.verify(out, [Copy(Slot(2, 0), Slot(0, 0)), *plan], width=4)


@pytest.mark.parametrize("foreign", [(3, 2), (1, 0)])
def test_rank_count_alone_cannot_identify_a_contribution_group(foreign):
    value = DistTensor("KV", (1, 4), "fp32")
    inputs = value.partial([Shard(0, 0), Shard(1, 0)], axis="K", members=(0, 1))
    other = value.partial([Shard(c, 16) for c in foreign], axis="K", members=foreign)
    out = value.bind([Shard(0, 32)])
    wrong = SumFP32(tuple(Slot(c, 16) for c in foreign), Slot(0, 32))
    with pytest.raises(VerificationError, match="ordered sum"):
        inputs.verify(out, [wrong], width=4, other_inputs=(other,))


def test_fused_all_reduce_revalidates_new_buffer_offsets_and_members():
    value = DistTensor("KV", (8, 512), "fp32")
    cores = (72, 36, 0, 108)
    inputs = [Shard(c, c * 4096) for c in cores]
    parts = value.partial(inputs, axis="K", members=cores)
    out = value.bind(inputs, replicas=4)
    assert parts.inplace_all_reduce(out, width=32, owners=cores[:2]).shards == out.shards
    moved = [Shard(c, c * 4096 + 16384) for c in cores]
    relocated = value.bind(moved, replicas=4)
    other = value.partial(moved, axis="K", members=cores)
    assert other.inplace_all_reduce(relocated, width=32, owners=cores[:2]) == relocated
    with pytest.raises(VerificationError, match="in-place"):
        parts.inplace_all_reduce(relocated, width=32, owners=cores[:2])
    with pytest.raises(VerificationError, match="owners"):
        other.inplace_all_reduce(relocated, width=32, owners=[1])
    with pytest.raises(VerificationError, match="members"):
        value.partial(inputs, axis="K", members=cores[::-1])


def test_redistribute_rows_prefer_local_and_reject_unreduced_values():
    x = DistTensor("activation", (2, 3), "bf16", version=4)
    left, right = ((0, 2), (0, 1)), ((0, 2), (1, 3))
    src = x.bind([Shard(1, 0, left), Shard(2, 64, left), Shard(1, 128, right), Shard(3, 256, right)], replicas=2)
    dst = x.bind([Shard(2, 512)])
    assert redistribute(src, dst) == (
        Movement(2, 2, 64, 512, 2),
        Movement(2, 2, 66, 518, 2),
        Movement(1, 2, 128, 514, 4),
        Movement(1, 2, 132, 520, 4),
    )
    stale = DistTensor("activation", (2, 3), "bf16", version=3).bind([Shard(2, 512)])
    with pytest.raises(VerificationError, match="version"):
        redistribute(src, stale)
    partial = DistTensor("projection", (2, 32), "fp32").partial([Shard(1, 0), Shard(2, 0)], axis="K", members=(1, 2))
    with pytest.raises(VerificationError, match="reduction"):
        redistribute(cast(Layout, partial), dst)


@pytest.mark.parametrize(
    ("policy", "steps"), [("split", ("compute", "reduce")), ("fused", ("fused",)), ("stream", ("compute", "stream"))]
)
def test_ordered_reduction_keeps_the_declared_rank_chain(policy, steps):
    t = DistTensor("carry", (8,), "bf16", version=3)
    left, right = ((0, 3),), ((3, 8),)
    a, b, c, d, e = Shard(5, 16, left), Shard(2, 32, left), Shard(0, 0, left), Shard(1, 64, right), Shard(4, 80, right)
    partial = t.ordered_partial([a, b, c, d, e], axis="K")
    target = t.bind([c, e])
    plan = partial.reduce(order=[[2, 5, 0], [1, 4]], output=target, accumulation="bf16", lowering=policy)
    assert plan.steps == steps and plan.output == target
    assert plan.moves == (Movement(2, 5, 32, 16, 6), Movement(5, 0, 16, 0, 6), Movement(1, 4, 64, 80, 10))
    with pytest.raises(VerificationError, match="reduction"):
        redistribute(cast(Layout, partial), target)
    for order in ([[5, 2, 0], [4]], [[5, 2, 0], [1, 1, 4]], [[5, 2, 1], [0, 4]], [[5, 0, 2], [1, 4]], [[5, 2, 0], []]):
        with pytest.raises(VerificationError):
            partial.reduce(order=order, output=target, accumulation="bf16", lowering=policy)
    with pytest.raises(VerificationError, match="BF16"):
        partial.reduce(order=[[2, 5, 0], [1, 4]], output=target, accumulation="fp32", lowering=policy)
    with pytest.raises(VerificationError, match="BF16"):
        stale = DistTensor("carry", (8,), "bf16", version=4).bind([c, e])
        partial.reduce(order=[[2, 5, 0], [1, 4]], output=stale, accumulation="bf16", lowering=policy)
