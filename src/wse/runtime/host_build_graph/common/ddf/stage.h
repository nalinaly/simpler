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

#include <cstdint>

namespace ddf {
enum class Mode : uint8_t { InCore, Explicit, Distributed };
enum class Operation : uint8_t {
    None,
    Compute,
    Copy,
    Gather,
    AllGather,
    Scatter,
    Exchange,
    Reduce,
    ReduceScatter,
    AllReduce,
    Broadcast
};
// This policy is independent of how the graph described the value.
// A streamed entry covers a producer and its adjacent reduction, and
// can hand off each PE's contribution before the Block retires.
enum class Lowering : uint8_t { Split, Fused, Stream };
struct Stage {
    uint16_t phase{};
    Operation op{};
    bool generated{};
    Lowering lowering{};
    bool communication() const { return lowering == Lowering::Split && op > Operation::Compute; }
    const char *role() const {
        if (lowering == Lowering::Fused) return "fused";
        if (lowering == Lowering::Stream) return "stream";
        return communication() ? "communication" : "compute";
    }
    bool allows_transfer() const { return communication() || lowering != Lowering::Split; }
    bool valid() const {
        if (lowering == Lowering::Split) return op == Operation::None || (phase && op <= Operation::Broadcast);
        if (!generated || !phase) return false;
        if (lowering == Lowering::Fused) return op == Operation::Compute || op == Operation::Reduce;
        return lowering == Lowering::Stream && phase < UINT16_MAX &&
               (op == Operation::Reduce || op == Operation::ReduceScatter || op == Operation::AllReduce);
    }
    bool executes(uint16_t entry) const {
        return op == Operation::None || lowering == Lowering::Fused || phase == entry ||
               (lowering == Lowering::Stream && phase + 1 == entry);
    }
};

}  // namespace ddf
