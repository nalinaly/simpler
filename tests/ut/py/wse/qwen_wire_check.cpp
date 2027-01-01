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
#include "wire.h"

#include <array>
#include <cassert>
#include <random>

using namespace qwen;

int main() {
    // Switching back to InCore on the same Worker must leave every
    // InCore counter untouched, even for the highest numbered record.
    assert(wire::slot(0, wire::Embedding) >= READY_WORDS);
    assert((wire::slot(CORES - 1, wire::Down + PES - 1) + 1) * sizeof(uint32_t) <= SYNC_BYTES);
    std::mt19937 rng(913);
    std::array<BF16, RESIDUAL_LANE_ROWS + 1> input{};
    bool raw = false, packed = false;
    for (unsigned words = 1; words <= RESIDUAL_LANE_ROWS; ++words) {
        // Include uncommon exponents, signed zero, denormals and NaN payloads.
        for (bool narrow : {false, true}) {
            for (auto &word : input)
                word = narrow ? (rng() & 0x807f) | 0x3f00 : rng();
            auto frame = input;
            const auto bytes = words * sizeof(BF16);
            const auto n = wire::pack(frame.data(), bytes);
            assert(0 < n && n <= bytes);
            if (words == RESIDUAL_LANE_ROWS) {
                raw |= n == bytes;
                packed |= n < bytes;
            }
            assert(std::equal(input.begin() + words, input.end(), frame.begin() + words));
            std::memset(reinterpret_cast<uint8_t *>(frame.data()) + n, 0, bytes - n);
            wire::unpack(frame.data(), bytes, n);
            assert(frame == input);
        }
    }
    assert(raw && packed);
    for (unsigned length : {0u, 1u, wire::MaxBytes + 1}) {
        try {
            wire::unpack(input.data(), wire::MaxBytes, length);
            return 1;
        } catch (const std::logic_error &) {}
    }
}
