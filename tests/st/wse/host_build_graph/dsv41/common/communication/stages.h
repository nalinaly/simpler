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
#include "ddf/distribution.h"
namespace dsv41::orchestration {
// Each operator implements a sequence of local entry points. The explicit
// interface specifies every collective, including the in-place reductions.
inline void explicit_stages(ddf::Program &plan, int op, bool index_exchange, unsigned batches) {
    using Op = ddf::Operation;
    auto emit = [&](std::initializer_list<ddf::Operation> ops) {
        for (auto action : ops) {
            const unsigned phase = plan.stages().size() + 1;
            if (action == Op::Compute) plan.compute(phase);
            else plan.communicate(phase, action);
        }
    };
    switch (op) {
    case 201:
        emit({Op::Gather, Op::Compute, Op::AllReduce, Op::Compute});
        break;
    case 1:
        emit({Op::Compute, Op::AllReduce, Op::Compute});
        break;
    case 230:
    case 14:
    case 17:
    case 20:
    case 137:
        emit({Op::Compute});
        break;
    case 18:
        emit({Op::Compute, Op::AllReduce});
        break;
    case 216:
    case 226:
    case 221:
        emit({Op::AllGather});
        break;
    case 229:
        emit({Op::Exchange});
        break;
    case 104:
        emit({Op::Compute, Op::AllGather, Op::Compute, Op::AllReduce, Op::Compute});
        break;
    case 60:
    case 61:
        for (unsigned b = 0; b < batches; ++b) {
            emit({Op::Exchange, Op::Compute, Op::AllReduce, Op::Compute, Op::Exchange});
        }
        break;
    case 130:
        if (index_exchange) emit({Op::Exchange});
        emit({Op::Compute});
        break;
    case 131:
        emit({Op::Compute, Op::Reduce, Op::Compute});
        break;
    case 132:
        emit({Op::Compute, Op::Reduce, Op::Compute, Op::Broadcast});
        break;
    case 138:
        emit({Op::Exchange, Op::Compute, Op::Gather, Op::Compute, Op::Broadcast, Op::AllGather});
        break;
    case 134:
        emit({Op::Exchange, Op::Compute, Op::AllGather, Op::Compute, Op::Gather, Op::Compute});
        // A split entry consumes each four-head landing before the next Gather.
        for (unsigned round = 0; round < 8; ++round)
            emit({Op::Gather, Op::Compute});
        break;
    case 26:
        emit({Op::Gather, Op::Compute, Op::AllGather, Op::Compute});
        break;
    case 101:
        emit({Op::Gather, Op::Compute, Op::ReduceScatter});
        break;
    case 234:
        emit({Op::Gather, Op::Compute, Op::AllReduce, Op::Compute});
        break;
    case 238:
        emit({Op::Gather, Op::Compute, Op::AllReduce, Op::Compute, Op::Gather, Op::Compute, Op::Exchange, Op::Compute});
        break;
    case 244:
        emit({Op::Exchange, Op::Compute, Op::AllGather, Op::Compute, Op::Gather, Op::Compute});
        break;
    case 136:
        emit({Op::Exchange, Op::Compute});
        break;
    default:
        throw std::invalid_argument("unknown DSv4.1 operator");
    }
}

// The layout interface specifies the input/output of the local calculations.
// F::Indexed values have their reader set resolved by the route or cache table
// at execution time. A F::Shard is consumed locally when the next layout agrees.
inline void tensor_stages(ddf::Program &plan, int op, bool index_exchange, unsigned batches) {
    using F = ddf::Form;
    auto input = [&](ddf::Form f) {
        return ddf::LayoutFlow(plan, f);
    };
    switch (op) {
    case 201:
    case 234:  // HC norm / post
        input(F::Shard).compute(F::Local, F::Partial).compute(F::Replica, F::Shard);
        break;
    case 1:  // QA
        input(F::Shard).compute(F::Shard, F::Partial).compute(F::Replica, F::Shard);
        break;
    case 230:
    case 14:
    case 17:
    case 20:
    case 137:
        input(F::Shard).compute(F::Shard, F::Shard);
        break;
    case 18:  // KV
        input(F::Shard).compute(F::Shard, F::Partial).finish(F::Replica);
        break;
    case 216:
    case 226:
    case 221:
        input(F::Shard).finish(F::Replica);
        break;
    case 229:
        input(F::Indexed).finish(F::Shard);
        break;
    case 104:  // Engram lookup, projection and gate
        input(F::Local).compute(F::Local, F::Shard).compute(F::Replica, F::Partial).compute(F::Replica, F::Shard);
        break;
    case 60:
    case 61:
        for (unsigned b = 0; b < batches; ++b)
            input(F::Indexed).compute(F::Shard, F::Partial).compute(F::Replica, F::Shard).finish(F::Indexed);
        break;
    case 130:
        input(index_exchange ? F::Indexed : F::Local).compute(F::Local, F::Shard);
        break;
    case 131:  // Reduce the partial rows to the owner.
        input(F::Shard).compute(F::Shard, F::Partial).compute(F::Local, F::Local);
        break;
    case 132:
        input(F::Shard).compute(F::Shard, F::Partial).compute(F::Local, F::Local).finish(F::Replica);
        break;
    case 138:  // F::Local scores, global top-k, returned selection and FA replicas.
        input(F::Indexed).compute(F::Shard, F::Shard).compute(F::Local, F::Local).finish(F::Replica);
        input(F::Shard).finish(F::Replica);
        break;
    case 134:  // F::Indexed KV, max, mass, denominator and weighted merge.
        input(F::Indexed).compute(F::Shard, F::Shard).compute(F::Replica, F::Shard).compute(F::Local, F::Shard);
        for (unsigned round = 0; round < 8; ++round)
            input(F::Shard).compute(F::Local, F::Local);
        break;
    case 26:
        input(F::Shard).compute(F::Local, F::Shard).compute(F::Replica, F::Shard);
        break;
    case 101:
        input(F::Shard).compute(F::Local, F::Partial).finish(F::Shard);
        break;
    case 238:  // Router scores, selection, routed input and shared input.
        input(F::Shard)
            .compute(F::Local, F::Partial)
            .compute(F::Replica, F::Shard)
            .compute(F::Local, F::Indexed)
            .compute(F::Shard, F::Shard);
        break;
    case 244:  // Expert up, down and token packing.
        input(F::Indexed).compute(F::Shard, F::Shard).compute(F::Replica, F::Shard).compute(F::Local, F::Shard);
        break;
    case 136:
        input(F::Indexed).compute(F::Shard, F::Shard);
        break;
    default:
        throw std::invalid_argument("unknown DSv4.1 tensor contract");
    }
}

inline ddf::Program
stages(ddf::Mode mode, int op, bool index_exchange, unsigned batches, ddf::Lowering lowering = ddf::Lowering::Split) {
    ddf::Program plan(mode);
    if (mode == ddf::Mode::Distributed) tensor_stages(plan, op, index_exchange, batches);
    else explicit_stages(plan, op, index_exchange, batches);
    // A native delivery is already a standalone collective. Keep its
    // communication role when lowering compute plus communication to fused code.
    if (plan.stages().size() == 1 && plan.stages().front().communication()) return plan;
    // Native collectives synchronize the participating PEs before reduction.
    // Keep the split boundary for a stream request without lane publication.
    return plan.lower(lowering);
}
}  // namespace dsv41::orchestration
