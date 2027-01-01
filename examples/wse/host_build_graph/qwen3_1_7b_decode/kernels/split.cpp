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
#include "ddf/ddf.h"
#include "routes_types.h"
#include <array>
#include <stdexcept>
#include <vector>

namespace {
using namespace qwen;
constexpr unsigned CopyKernel = 3, EmbeddingKernel = 4;
struct Input {
    ddf::View value;
    unsigned offset;
};
using Pending = std::array<std::vector<Input>, CORES>;

ddf::View buffer(unsigned core, uint32_t bytes, bool driven) {
    const TensorCreateInfo info(&bytes, 1, DataType::UINT8);
    return rt_wse_tensor(core, info, driven ? DepMode::DATA_DRIVEN : DepMode::AUTO);
}

void embedding(const ChipTaskArgs &a, Pending &pending) {
    std::array<CoreTaskArgs, QKV_CORES> producers;
    WseLaunchSpec launch;
    std::vector<ddf::Block> transfers;
    transfers.reserve(QKV_CORES);
    auto row = a.tensor(EmbeddingOwner).ref().slice(0, EmbeddingOffset, EmbeddingOffset + HIDDEN * sizeof(BF16));
    for (unsigned c = 0; c < QKV_CORES; ++c) {
        // The local rank consumes the weight row directly. Including an AUTO
        // output in the same transfer would gate remote Blocks on completion.
        if (c == EmbeddingOwner) {
            pending[c].push_back({row, 0});
            continue;
        }
        const auto size = embedding_bytes(c);
        auto &packet = pending[c].emplace_back(Input{buffer(c, size, DriveEmbedding), 0});
        auto &producer = producers[c];
        producer.add_input(row);
        if (StageEmbedding) {
            auto &copy =
                transfers.emplace_back(ddf::Block{EmbeddingOwner, buffer(EmbeddingOwner, size, false), packet.value});
            producer.add_output(copy.input);
        } else producer.add_output(packet.value);
        producer.add_scalar(a.scalar(3 + EmbeddingOwner));
        producer.add_scalar(c);
        launch.placement.emplace_back(EmbeddingOwner, std::vector<uint32_t>{c % PES});
        launch.block_args.push_back(&producer);
    }
    CoreTaskArgs group;
    group.launch_spec.set_block_num(launch.block_args.size());
    rt_submit_wse_task(EmbeddingKernel, group, launch);
    if (StageEmbedding) ddf::submit(CopyKernel, transfers);
}

// A fixed-width delivery gets a contiguous landing view on each receiver.
// All its writers issue their own DMA and the next local compute Block takes
// the landing view as an actual input. Local contributions use AUTO.
void deliver(const ChipTaskArgs &a, const Task &task, Pending &pending) {
    std::vector<ddf::Block> moves;
    for (unsigned i = 0; i < task.count; ++i) {
        const auto &b = Blocks[task.first + i];
        if (!b.waits) continue;
        const Packet *first = Packets + b.start + b.sends;
        unsigned offset = first->dst, size = 0;
        bool driven = true;
        for (unsigned j = 0; j < b.waits; ++j) {
            offset = std::min(offset, first[j].dst);
            size += first[j].bytes;
            if (first[j].peer == b.core) driven = false;
        }
        auto dst = buffer(b.core, size, driven);
        pending[b.core].push_back({dst, offset});
        for (unsigned j = 0; j < b.waits; ++j) {
            const auto &p = first[j];
            auto src = a.tensor(p.peer).ref().slice(0, p.src, p.src + p.bytes);
            moves.push_back({p.peer, src, dst.slice(0, p.dst - offset, p.dst + p.bytes - offset)});
        }
    }
    ddf::submit(CopyKernel, moves);
}

void compute(const ChipTaskArgs &a, Pending &pending, unsigned index) {
    const auto &task = Tasks[index];
    WseLaunchSpec launch;
    launch.thread_num = task.phase == LOCAL_BEST || task.phase == GREEDY ? 1 : PES;
    std::vector<CoreTaskArgs> blocks(task.count);
    std::vector<ddf::View> scratch(task.count);
    const auto count = pending[Blocks[task.first].core].size();
    for (unsigned i = 0; i < task.count; ++i) {
        const auto &b = Blocks[task.first + i];
        auto &args = blocks[i];
        launch.placement.emplace_back(b.core);
        // The fixed window supplies local scratch; graph tensors carry only
        // the inputs actually consumed by this particular Block.
        scratch[i] = a.tensor(b.core).ref().slice(0, SCRATCH_OFFSET, SCRATCH_OFFSET + sizeof(Scratch));
        args.add_inout(scratch[i]);
        auto &inputs = pending[b.core];
        if (inputs.size() != count || count > 2) throw std::logic_error("Qwen phase input arity");
        for (const auto &input : inputs)
            args.add_input(input.value);
        for (unsigned j = count; j < 2; ++j)
            args.add_scalar(0);
        for (unsigned j = 0; j < 2; ++j)
            args.add_scalar(j < count ? inputs[j].offset : 0);
        args.add_scalar(a.scalar(0));
        args.add_scalar(a.scalar(3 + b.core));
        args.add_scalar(task.layer);
        args.add_scalar(task.phase);
        args.add_scalar(a.scalar(1));
        args.add_scalar(a.scalar(2));
        args.add_scalar(index);
        args.add_scalar(task.first + i);
        launch.block_args.push_back(&args);
    }
    CoreTaskArgs group;
    group.launch_spec.set_block_num(task.count);
    rt_submit_wse_task(count, group, launch);
    for (unsigned i = 0; i < task.count; ++i)
        pending[Blocks[task.first + i].core].clear();
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = static_cast<int>(args.tensor_count() + 3 + CORES)};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &a) {
    if (a.tensor_count() != 2 * CORES || rt_available_core_count() < CORES)
        throw std::invalid_argument("Qwen requires one fixed root and one graph pool per Core");
    rt_wse_bind_sram(CORES);
    Pending pending;
    for (unsigned index = 0; index < std::size(Tasks); ++index) {
        const auto &task = Tasks[index];
        if (Packed && task.phase == EMBED) embedding(a, pending);
        else if (Packed && !task.layer && task.phase == HIDDEN_GATHER) continue;
        else if (GraphCopies && task.op > ddf::Operation::Compute) deliver(a, task, pending);
        else compute(a, pending, index);
        if (rt_is_fatal()) return;
    }
}
