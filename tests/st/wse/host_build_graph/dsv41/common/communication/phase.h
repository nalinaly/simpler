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

namespace dsv41 {
// The native entry has a zero phase and runs the uninterrupted operator.
// Q senders use the low 24 bits. Indexer weights also pack fragment metadata in the high word.
struct Phase {
    static constexpr unsigned RankShift = 32, QueryShift = 24;
    static constexpr uint64_t mask(unsigned shift) { return uint64_t{255} << shift; }
    unsigned id;
    explicit Phase(int64_t control, unsigned shift = RankShift) :
        id((static_cast<uint64_t>(control) & mask(shift)) >> shift) {}
    bool operator()(unsigned phase) const { return !id || phase == id; }
};
}  // namespace dsv41
