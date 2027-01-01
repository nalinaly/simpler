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
constexpr int Copy = 0;
constexpr uint32_t Rounds = 40;

constexpr uint32_t owner(uint32_t rank) { return (rank % 4) * 30 + rank / 4; }

// K229. Each KV owner receives two consecutive HC shards. The same 40
// logical destinations survive all layers. Each read closes one generation.
void hidden(const ChipTaskArgs &args) {
    rt_wse_bind_sram(120);
    std::vector<ddf::View> roots;
    const uint32_t size[]{2048};
    for (uint32_t i = 0; i < 40; ++i)
        roots.push_back(rt_wse_tensor(owner(i) + 20, TensorCreateInfo(size, 1, DataType::UINT8), DepMode::DATA_DRIVEN));

    std::vector<TaskId> previous;
    for (uint32_t layer = 0; layer < Rounds; ++layer) {
        std::vector<ddf::Block> sends, readers;
        for (uint32_t i = 0; i < roots.size(); ++i) {
            for (uint32_t j = 0; j < 2; ++j) {
                const auto rank = 2 * i + j;
                auto src = args.tensor(rank).ref().slice(0, 1024 * layer, 1024 * (layer + 1));
                sends.push_back({owner(rank), src, roots[i].slice(0, j * 1024, (j + 1) * 1024)});
            }
            const auto out = args.tensor(i + 80).ref().slice(0, 2048 * layer, 2048 * (layer + 1));
            readers.push_back({owner(i) + 20, roots[i], out});
        }
        ddf::submit(Copy, sends, previous);
        previous = {ddf::submit(Copy, readers)};
    }
}

// K226. The 80 QA packets each contain 128 codes and a four-byte scale.
// Preserve order within both fields. The first query owner packs its local
// contribution with the remote ones before publishing to the other 63.
void qr(const ChipTaskArgs &args) {
    rt_wse_bind_sram(144);
    std::vector<ddf::Shard> parts;
    for (auto field : {0u, 128u}) {
        for (uint32_t i = 0; i < 80; ++i) {
            const auto &packet = args.tensor(i).ref();
            parts.push_back({owner(i), packet.slice(0, field, field == 0 ? 128 : 132)});
        }
    }
    const auto root = ddf::all_gather(Copy, parts, {owner(0)}).front();
    std::vector<uint32_t> targets;
    for (uint32_t i = 1; i < 64; ++i)
        targets.push_back(owner(i));
    const auto replicas = ddf::all_gather(Copy, {{owner(0), root}}, targets);
    std::vector<ddf::Block> readers;
    ddf::submit(Copy, {{owner(0), root, args.tensor(80).ref()}});
    for (uint32_t i = 1; i < 64; ++i)
        readers.push_back({owner(i), replicas[i - 1], args.tensor(80 + i).ref()});
    ddf::submit(Copy, readers);
}

// K216. Projection ranks interleave Reticles. Each half of one token
// feeds five independent receivers in the compact attention layout.
void query(const ChipTaskArgs &args) {
    rt_wse_bind_sram(144);
    std::vector<ddf::Block> readers;
    for (uint32_t group = 0; group < 16; ++group) {
        const auto token = group / 2, half = group % 2;
        std::vector<ddf::Shard> parts;
        for (uint32_t i = 0; i < 32; ++i) {
            const auto rank = 32 * half + i;
            parts.push_back({owner(rank), args.tensor(rank).ref().slice(0, 1024 * token, 1024 * (token + 1))});
        }
        std::vector<uint32_t> targets;
        for (uint32_t lane = 0; lane < 5; ++lane)
            targets.push_back(30 * (token / 2) + 6 * lane + 3 * (token % 2) + half);
        const auto replicas = ddf::all_gather(Copy, parts, targets);
        // Completion edges apply to all Blocks of a Task. Keep a mixed
        // receiver out of the Task whose remote inputs can arrive independently.
        std::vector<ddf::Block> mixed;
        for (uint32_t lane = 0; lane < targets.size(); ++lane) {
            const auto c = targets[lane];
            const bool local = ddf::has_local_part(c, parts);
            (local ? mixed : readers).push_back({c, replicas[lane], args.tensor(64 + group * 5 + lane).ref()});
        }
        if (!mixed.empty()) ddf::submit(Copy, mixed);
    }
    ddf::submit(Copy, readers);
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.scalar<uint32_t>(0) == 229 ? 161 : args.scalar<uint32_t>(0) == 226 ? 209 : 225};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    switch (args.scalar<uint32_t>(0)) {
    case 229:
        return hidden(args);
    case 226:
        return qr(args);
    case 216:
        return query(args);
    default:
        throw std::invalid_argument("unknown MLA delivery");
    }
}
