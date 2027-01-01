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

#include "hidden_packet.h"
#include "layout.h"

#include <stdexcept>

namespace qwen::wire {
// Control words in the existing kernel sync allocation. HBG dependencies
// or OrderedLink publish the payload. A length alone never releases a PE.
enum Record : unsigned {
    Embedding = 0,
    Attention = Embedding + EMBED_RECORDS,
    Hidden = Attention + EMBED_RECORDS,
    Context = Hidden + EMBED_RECORDS,
    Ffn = Context + PES,
    Qkv = Ffn + PES,
    Output = Qkv + 2 * PES,
    Gate = Output + PES,
    Down = Gate + PES,
};
static_assert(Down + PES <= WIRE_WORDS_PER_CORE);
static_assert(GATE_COLUMN_SPLIT == QKV_COLUMN_SPLIT, "Shared residual packets require matching K boundaries");

// A length has exactly the lifetime of its source buffer. Each new
// producer overwrites both before publishing the corresponding shard.
inline unsigned slot(unsigned core, unsigned record) {
    if (core >= CORES || record >= WIRE_WORDS_PER_CORE) throw std::out_of_range("Invalid Qwen wire slot");
    return READY_WORDS + core * WIRE_WORDS_PER_CORE + record;
}

// A frame occupies at most its original BF16 extent. Encode complete
// blocks independently and retain the short tail of a ragged K interval.
constexpr unsigned MaxBytes = RESIDUAL_LANE_ROWS * sizeof(BF16);
template <class F>
inline unsigned blocks(unsigned words, F process) {
    unsigned first = 0;
    for (; first + 128 <= words; first += 128)
        process(first, std::integral_constant<unsigned, 128>{});
    for (; first + 32 <= words; first += 32)
        process(first, std::integral_constant<unsigned, 32>{});
    return first;
}

inline unsigned pack(void *data, unsigned bytes) {
    if (!bytes || bytes > MaxBytes || bytes % sizeof(BF16)) throw std::invalid_argument("Qwen frame size");
    BF16 raw[RESIDUAL_LANE_ROWS];
    std::memcpy(raw, data, bytes);
    // Each raw block can grow by one tag byte until the frame-level fallback.
    uint8_t encoded[MaxBytes + RESIDUAL_LANE_ROWS / 32];
    unsigned length = 0;
    const unsigned first = blocks(bytes / sizeof(BF16), [&](unsigned start, auto width) {
        length += hidden_packet::encode_residual_stream<decltype(width)::value>(raw + start, encoded + length);
    });
    const unsigned tail = bytes - first * sizeof(BF16);
    if (length + tail >= bytes) return bytes;
    std::memcpy(encoded + length, raw + first, tail);
    std::memcpy(data, encoded, length + tail);
    return length + tail;
}

inline void unpack(void *data, unsigned bytes, unsigned length) {
    if (!length || length > bytes || bytes > MaxBytes || bytes % sizeof(BF16))
        throw std::invalid_argument("Invalid Qwen wire length");
    if (length == bytes) return;
    BF16 raw[RESIDUAL_LANE_ROWS];
    auto *encoded = static_cast<const uint8_t *>(data);
    unsigned cursor = 0;
    const unsigned first = blocks(bytes / sizeof(BF16), [&](unsigned start, auto width) {
        const auto used =
            hidden_packet::decode_stream<decltype(width)::value>(encoded + cursor, length - cursor, raw + start);
        if (!used || used > length - cursor) throw std::logic_error("Invalid Qwen BF16 frame");
        cursor += used;
    });
    const unsigned tail = bytes - first * sizeof(BF16);
    if (cursor + tail != length) throw std::logic_error("Invalid Qwen BF16 frame tail");
    std::memcpy(raw + first, encoded + cursor, tail);
    std::memcpy(data, raw, bytes);
}
}  // namespace qwen::wire
