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

namespace {
constexpr uint32_t Sources = 80, Targets = 40, Bytes = 1024;
constexpr int Add = 0, Send = 1;
constexpr unsigned owner(unsigned rank) { return 30 * (rank % 4) + rank / 4; }

ddf::View local(unsigned core, uint32_t bytes, DepMode mode) {
    auto result = rt_wse_tensor(core, TensorCreateInfo(&bytes, 1, DataType::UINT8), mode);
    if (rt_is_fatal()) throw std::runtime_error("hidden shard allocation failed");
    return result;
}

// The InCore producer increments its writable input and pushes into a view.
void fused(const ChipTaskArgs &root, unsigned first, const ddf::View &frame) {
    CoreTaskArgs task, blocks[2];
    const ddf::View halves[]{frame.slice(0, 0, Bytes), frame.slice(0, Bytes, 2 * Bytes)};
    task.launch_spec.set_block_num(2);
    WseLaunchSpec launch;
    for (unsigned half = 0; half < 2; ++half) {
        blocks[half].add_inout(root.tensor(first + half).ref());
        blocks[half].add_output(halves[half]);
        launch.placement.emplace_back(owner(first + half));
        launch.block_args.push_back(&blocks[half]);
    }
    rt_submit_wse_task(Send, task, launch);
    if (rt_is_fatal()) throw std::runtime_error("InCore producer submission failed");
}

ddf::View split(const ChipTaskArgs &root, unsigned first, unsigned target, bool by_layout) {
    std::vector<ddf::Shard> parts;
    for (unsigned rank = first; rank < first + 2; ++rank) {
        const auto core = owner(rank);
        auto hidden = local(core, Bytes, DepMode::AUTO);
        ddf::submit(Add, {{core, root.tensor(rank).ref(), hidden}});
        parts.push_back({core, hidden});
    }
    // The layout supplies ordered shards and a single recipient.
    if (by_layout) return ddf::all_gather(Send, parts, {target}).front();

    // The explicit version owns the offsets in the destination.
    auto frame = local(target, 2 * Bytes, DepMode::DATA_DRIVEN);
    ddf::submit(
        Send, {{parts[0].core, parts[0].value, frame.slice(0, 0, Bytes)},
               {parts[1].core, parts[1].value, frame.slice(0, Bytes, 2 * Bytes)}}
    );
    return frame;
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 2 * (Sources + Targets) + 1};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    rt_wse_bind_sram(Sources + Targets);
    const auto mode = root.scalar<unsigned>(0);
    if (mode > 2) throw std::invalid_argument("unknown hidden delivery");
    std::vector<ddf::Block> readers;
    for (unsigned r = 0; r < Targets; ++r) {
        const auto target = owner(r) + 20;
        auto frame = mode == 0 ? local(target, 2 * Bytes, DepMode::DATA_DRIVEN) : split(root, 2 * r, target, mode == 2);
        if (mode == 0) fused(root, 2 * r, frame);
        readers.push_back({target, frame, root.tensor(Sources + r).ref()});
    }
    ddf::submit(Add, readers);
}
