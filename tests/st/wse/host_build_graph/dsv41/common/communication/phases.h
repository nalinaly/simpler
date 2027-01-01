/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include "orchestration_api.h"
#include "stages.h"
#include "phase.h"

namespace dsv41::phases {
// Single-operator and one-layer callers keep the native entry point. A backbone
// picks its schedule for the duration of one graph construction.
inline thread_local ddf::Mode mode = ddf::Mode::InCore;
inline thread_local ddf::Lowering policy = ddf::Lowering::Split;
struct Scope {
    ddf::Mode previous = mode;
    ddf::Lowering lowering = policy;
    Scope(ddf::Mode next, ddf::Lowering choice) {
        mode = next;
        policy = choice;
    }
    ~Scope() {
        mode = previous;
        policy = lowering;
    }
};

// Use a spare byte of the control scalar so the 16-scalar expert ABI also fits. All
// data operands retain the same typed views, including the inout scratch that
// carries the intermediate result from one invocation to the next.
inline void bind(CoreTaskArgs &dst, const CoreTaskArgs &src, unsigned control, unsigned phase, unsigned shift) {
    if (src.has_error() || control >= unsigned(src.scalar_count()))
        throw std::invalid_argument("invalid phase binding");
    for (int i = 0; i < src.tensor_count(); ++i) {
        switch (src.tag(i)) {
        case TensorArgType::INPUT:
            dst.add_input(src.tensor(i).ref());
            break;
        case TensorArgType::INOUT:
            dst.add_inout(src.tensor(i).ref());
            break;
        case TensorArgType::OUTPUT_EXISTING:
            dst.add_output(src.tensor(i).ref());
            break;
        case TensorArgType::NO_DEP:
            dst.add_no_dep(src.tensor(i).ref());
            break;
        default:
            throw std::invalid_argument("phase requires existing tensor views");
        }
    }
    uint64_t words[CORE_MAX_SCALAR_ARGS];
    src.pack_scalars(words);
    if (phase > 255 || (words[control] & Phase::mask(shift))) throw std::invalid_argument("invalid phase control word");
    words[control] |= uint64_t(phase) << shift;
    dst.add_scalars(words, src.scalar_count());
}

inline TaskOutputTensors submit(
    int op, int kernel, const CoreTaskArgs &args, const WseLaunchSpec &placement, unsigned control = 0,
    unsigned batches = 1, bool exchange = false
) {
    if (mode == ddf::Mode::InCore) return rt_submit_wse_task(kernel, args, placement);
    const auto program = orchestration::stages(mode, op, exchange, batches, policy);
    if (program.stages().size() == 1) return rt_submit_wse_task(kernel, args, placement);
    if (placement.block_args.empty()) throw std::invalid_argument("missing phase block bindings");
    auto launch = placement;
    // Each phase changes one control scalar and writes only the Tensor data.
    launch.reuse_tensor_args = true;
    for (const auto &stage : program.stages()) {
        std::vector<CoreTaskArgs> blocks(placement.block_args.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            bind(
                blocks[i], *placement.block_args[i], control, stage.phase,
                (op == 130 || op == 131) ? Phase::QueryShift : Phase::RankShift
            );
            launch.block_args[i] = &blocks[i];
        }
        if (&stage == &program.stages().back()) return rt_submit_wse_task(kernel, args, launch);
        rt_submit_wse_task(kernel, args, launch);
        if (rt_is_fatal()) throw std::runtime_error("DSv4.1 failed phase submission");
    }
    throw std::invalid_argument("missing DSv4.1 phase");
}
}  // namespace dsv41::phases
