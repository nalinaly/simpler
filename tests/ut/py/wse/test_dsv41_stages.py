# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the same DSv4.1 stage declarations as the HBG entry."""

import ctypes
from pathlib import Path

import pytest

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39 import program


def test_dsv41_layouts_match_registered_collectives(tmp_path):
    includes = Path(program.__file__).parents[2] / "common/communication"
    source = tmp_path / "stages.cpp"
    source.write_text("""
#include "phases.h"
extern "C" int verify() {
    using namespace dsv41::orchestration;
    using Mode = ddf::Mode;
    using Op = ddf::Operation;
    using F = ddf::Form;
    if (ddf::conversion(F::Local, F::Replica) != Op::Broadcast ||
        ddf::conversion(F::Local, F::Shard) != Op::Scatter ||
        ddf::conversion(F::Shard, F::Local) != Op::Gather ||
        ddf::conversion(F::Shard, F::Replica) != Op::AllGather ||
        ddf::conversion(F::Partial, F::Local) != Op::Reduce ||
        ddf::conversion(F::Partial, F::Shard) != Op::ReduceScatter ||
        ddf::conversion(F::Partial, F::Replica) != Op::AllReduce) return -100;
    for (bool exchange : {false, true})
        for (unsigned batches : {1u, 2u}) {
            for (int op : {201, 1,   14,  17,  20, 230, 137, 18,  221, 104, 60,  61,  130,
                           131, 132, 138, 134, 26, 101, 234, 238, 244, 136, 229, 226, 216}) {
                const auto a = stages(Mode::Explicit, op, exchange, batches);
                const auto b = stages(Mode::Distributed, op, exchange, batches);
                if (a.stages().empty() || a.stages().size() != b.stages().size()) return op;
                for (size_t i = 0; i < a.stages().size(); ++i) {
                    const auto &x = a.stages().at(i), &y = b.stages().at(i);
                    if (!x.valid() || !y.valid() || x.op != y.op || x.phase != i + 1 || x.phase != y.phase ||
                        x.generated || !y.generated)
                        return op;
                }
            }
        }
    using L = ddf::Lowering;
    const auto fused = stages(Mode::Distributed, 18, false, 1, L::Fused);
    const auto &phase = fused.stages().front();
    if (fused.stages().size() != 1 || !phase.executes(1) || !phase.executes(2) || !phase.allows_transfer()) return -1;
    for (int op : {229, 226, 216, 221}) {
        const auto single = stages(Mode::Distributed, op, false, 1, L::Fused);
        if (single.stages().size() != 1 || !single.stages().front().communication()) return -2;
    }
    const auto kv = stages(Mode::Distributed, 18, false, 1);
    const auto wo = stages(Mode::Distributed, 101, false, 1);
    const auto weight = stages(Mode::Distributed, 131, false, 1);
    if (kv.stages().back().op != Op::AllReduce || wo.stages().back().op != Op::ReduceScatter ||
        weight.stages().at(1).op != Op::Reduce)
        return -4;
    const auto index = stages(Mode::Distributed, 130, true, 1);
    if (index.stages().front().op != Op::Exchange) return -5;
    const auto compressor = stages(Mode::Distributed, 61, false, 2);
    if (compressor.stages().size() != 10 || compressor.stages().at(7).op != Op::AllReduce) return -6;
    const auto attention = stages(Mode::Distributed, 134, false, 1, L::Stream);
    if (attention.stages().size() != 22) return -7;
    for (unsigned i = 6; i < 22; i += 2) {
        if (attention.stages()[i].op != Op::Gather || attention.stages()[i + 1].op != Op::Compute) return -8;
    }
    // Check the 16-word ABI and preserve the fragment metadata and transfer count.
    constexpr uint64_t source = (uint64_t{43} << 32) | (uint64_t{5} << 16) | 4u;
    uint64_t words[CORE_MAX_SCALAR_ARGS] = {source};
    CoreTaskArgs original, invocation;
    original.add_scalars(words, CORE_MAX_SCALAR_ARGS);
    dsv41::phases::bind(invocation, original, 0, 2, dsv41::Phase::QueryShift);
    if (invocation.has_error() || invocation.scalar_count() != CORE_MAX_SCALAR_ARGS) return -9;
    invocation.pack_scalars(words);
    const dsv41::Phase reader(words[0], dsv41::Phase::QueryShift);
    if (reader(1) || !reader(2) || (words[0] & ~dsv41::Phase::mask(dsv41::Phase::QueryShift)) != source) return -10;
    try {
        CoreTaskArgs twice;
        dsv41::phases::bind(twice, invocation, 0, 1, dsv41::Phase::QueryShift);
        return -11;
    } catch (const std::invalid_argument &) {}
    ddf::Program p(Mode::Distributed);
    ddf::LayoutFlow f(p, ddf::Form::Shard);
    f.compute(ddf::Form::Shard, ddf::Form::Partial);
    if (p.stages().size() != 1) return -2;
    try {
        f.finish(ddf::Form::Partial);
        return -3;
    } catch (const std::invalid_argument &) {}
    return 0;
}
""")
    image = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(source), extra_include_dirs=[str(includes)]
    )
    binary = tmp_path / "stages.so"
    binary.write_bytes(image)
    assert ctypes.CDLL(str(binary)).verify() == 0


@pytest.mark.parametrize(
    ("communication", "lowering"),
    [("other", None), ("incore", "fused"), ("task", "split"), ("distensor", "unknown")],
)
def test_invalid_schedule_is_rejected_before_build(communication, lowering, tmp_path):
    with pytest.raises(ValueError):
        with program.deploy(
            None, (), device_ids=None, build_dir=tmp_path, communication=communication, lowering=lowering
        ):
            pytest.fail("invalid schedule reached the worker")
