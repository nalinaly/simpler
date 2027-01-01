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

// A Block writes one receiver. Each PE owns one reusable staging slot and
// releases it before reuse. Staged delivery writes a graph-owned local view.
extern "C" void kernel_entry(int64_t *args) {
    using namespace qwen;
    const auto &row = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &dst = *reinterpret_cast<const Tensor *>(args[1]);
    const unsigned rank = args[3];
    const auto *src = reinterpret_cast<const BF16 *>(row.data_as<uint8_t>() + row.start_offset);
    if (rank >= QKV_CORES || row.nbytes() != sizeof(BF16) * HIDDEN || dst.nbytes() != embedding_bytes(rank))
        throw std::logic_error("Invalid Qwen embedding view");
    constexpr unsigned stride = HIDDEN * sizeof(BF16) + PES * sizeof(float);
    static_assert(PES * stride <= sizeof(Scratch::hidden_archive));
    auto *s = reinterpret_cast<Scratch *>(args[2] + SCRATCH_OFFSET);
    const bool direct = StageEmbedding && !GraphCopies;
    auto *data = direct ? dst.data_as<uint8_t>() + dst.start_offset :
                          reinterpret_cast<uint8_t *>(s->hidden_archive) + (rank % PES) * stride;
    float sums[PES];
    for (unsigned i = 0; i < PES; ++i) {
        const auto *lane = src + i * RESIDUAL_LANE_ROWS;
        sums[i] = dot(lane, lane, RESIDUAL_LANE_ROWS);
    }
    std::memcpy(data, sums, sizeof(sums));
    unsigned bytes = sizeof(sums);
    for (unsigned i = 0; i < EMBED_RECORDS; ++i) {
        if (!(EmbeddingMask[rank] & (1u << i))) continue;
        const unsigned length = (EMBED_CUTS[i + 1] - EMBED_CUTS[i]) * sizeof(BF16);
        std::memcpy(data + bytes, src + EMBED_CUTS[i], length);
        bytes += length;
    }
    if (!direct) wse::tstore_copy(args, dst, reinterpret_cast<uint64_t>(data), bytes);
}
