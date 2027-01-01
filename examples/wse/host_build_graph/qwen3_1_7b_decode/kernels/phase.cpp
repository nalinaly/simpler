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
#include "compute.h"
#include "tensor.h"

namespace {
using namespace qwen;

void consume(const Run &run, const Tensor &input, unsigned offset) {
    const auto *data = input.data_as<uint8_t>() + input.start_offset;
    if (offset) {
        std::memcpy(run.base(run.core) + offset, data, input.nbytes());
        return;
    }
    // Only the first QKV projection consumes a discontiguous embedding packet.
    auto &s = run.scratch(run.core);
    if (run.layer || run.phase != QKV) throw std::logic_error("Invalid Qwen embedding consumer");
    if (run.core == EmbeddingOwner) {
        if (input.nbytes() != sizeof(s.hidden)) throw std::logic_error("Invalid local Qwen embedding row");
        std::memcpy(s.hidden, data, sizeof(s.hidden));
        for (unsigned i = 0; i < PES; ++i) {
            auto *lane = s.hidden + i * RESIDUAL_LANE_ROWS;
            s.rms_partial[i] = dot(lane, lane, RESIDUAL_LANE_ROWS);
        }
        return;
    }
    if (input.nbytes() != embedding_bytes(run.core)) throw std::logic_error("Invalid Qwen embedding input");
    std::memcpy(s.rms_partial, data, sizeof(s.rms_partial));
    data += sizeof(s.rms_partial);
    for (unsigned i = 0; i < EMBED_RECORDS; ++i) {
        if (!(EmbeddingMask[run.core] & (1u << i))) continue;
        const unsigned length = (EMBED_CUTS[i + 1] - EMBED_CUTS[i]) * sizeof(BF16);
        std::memcpy(s.hidden + EMBED_CUTS[i], data, length);
        data += length;
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto run = qwen::make_run(args, args + 5);
    const auto &task = qwen::Tasks[args[11]];
    const auto &block = qwen::Blocks[args[12]];
    run.link = block.link;
    run.stage = {static_cast<uint16_t>(task.phase + 1), task.op, qwen::Packed, task.execution};
    const unsigned threads = task.phase == qwen::LOCAL_BEST || task.phase == qwen::GREEDY ? 1 : qwen::PES;
    if (args[1]) {
        if (!run.pe) {
            consume(run, *reinterpret_cast<const Tensor *>(args[1]), args[3]);
            if (args[2]) consume(run, *reinterpret_cast<const Tensor *>(args[2]), args[4]);
        }
        if (threads > 1) run.local();
    }
    if (block.compute) run.dispatch_split();
    if (!block.sends && !block.waits) return;
    if (block.compute && threads > 1) run.local();
    for (unsigned j = run.pe; j < block.sends; j += threads)
        run.send(qwen::Packets[block.start + j]);
    for (unsigned j = run.pe; j < block.waits; j += threads)
        run.receive(qwen::Packets[block.start + block.sends + j]);
}
