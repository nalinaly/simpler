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

#include "ddf/stage.h"
#include "wire.h"

namespace qwen {
struct Task {
    unsigned layer, phase, first, count;
    ddf::Lowering execution;
    ddf::Operation op;
};
struct Link {
    unsigned successor, src, dst, bytes;
};
struct Block {
    unsigned core, compute, start, sends, waits;
    Link link;
};
struct Packet {
    unsigned peer, src, dst, bytes, frame, slot;
};
#include "routes.h"

// Fixed-width graph views carry exactly the BF16 columns and FP32 sums consumed
// by this rank. Variable-length residuals use the frame path after layer zero.
inline unsigned embedding_bytes(unsigned rank) {
    unsigned bytes = PES * sizeof(float);
    for (unsigned i = 0; i < EMBED_RECORDS; ++i)
        if (EmbeddingMask[rank] & (1u << i)) bytes += sizeof(BF16) * (EMBED_CUTS[i + 1] - EMBED_CUTS[i]);
    return bytes;
}
}  // namespace qwen
