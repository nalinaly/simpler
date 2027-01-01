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
#include "wse/tstore_with_notify.h"
#include "wse/dma.h"
#include <algorithm>
#include <cstring>

namespace wse {
namespace detail {
inline void tile_copy(uint64_t dst, uint64_t src, uint64_t bytes) {
    // Store aligned payloads as 512-byte tiles. Byte views handle short
    // or unaligned tails without touching a neighbouring landing slot.
    if (((src | dst) & 7) == 0) {
        using Chunk = pto::global_tensor<uint64_t, pto::RowMajor<32, 2>>;
        while (bytes >= 512) {
            pto::VecTileM32<uint64_t, 32, 2> value;
            Chunk from(reinterpret_cast<uint64_t *>(src)), to(reinterpret_cast<uint64_t *>(dst));
            pto::TLOAD(value, from);
            pto::TSTORE(to, value);
            bytes -= 512;
            src += 512;
            dst += 512;
        }
    }
    constexpr unsigned cols = 128;
    using Row = pto::global_tensor<uint8_t, pto::RowMajor<1, cols>>;
    for (uint64_t off = 0; off < bytes; off += cols) {
        const auto count = std::min<uint64_t>(cols, bytes - off);
        pto::VecTileM16<uint8_t, 1, cols, 1, pto::DYNAMIC> value(count);
        Row from(reinterpret_cast<uint8_t *>(src + off)), to(reinterpret_cast<uint8_t *>(dst + off));
        pto::TLOAD(value, from);
        pto::TSTORE(to, value);
    }
}
}  // namespace detail

// One synchronous transfer. The byte counter is published only after every
// valid lane has been stored. A short tail never reads the next source view.
inline void tstore_bytes(const int64_t *args, uint64_t dst, uint64_t src, uint64_t bytes, uint64_t counter) {
    const auto &local = *reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto &global = *reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    const auto &access = *reinterpret_cast<const SramAccess *>(global.sram_base + global.sram_access_offset);
    SramView from, to, word;
    if (!bytes || bytes > UINT32_MAX || !resolve_sram(global.sram_base, access, src, bytes, from, local.core_id) ||
        !resolve_sram(global.sram_base, access, dst, bytes, to))
        throw std::invalid_argument("WSE TSTORE needs local source and valid destination SRAM");
    if (counter && (!local.store_complete || counter % sizeof(uint32_t) ||
                    !resolve_sram(global.sram_base, access, counter, sizeof(uint32_t), word, to.owner) ||
                    (counter < dst + bytes && dst < counter + sizeof(uint32_t))))
        throw std::invalid_argument("WSE TSTORE needs a separate destination counter");
    check_sram_reads();
    if (src < dst + bytes && dst < src + bytes)
        std::memmove(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), bytes);
    else detail::tile_copy(dst, src, bytes);
    check_sram_reads();
    if (counter) local.store_complete(local.notify_context, to.owner, counter, static_cast<uint32_t>(bytes));
}

inline void
tstore_copy(const int64_t *args, const Tensor &output, uint64_t src, uint64_t bytes, uint64_t dst_offset = 0) {
    detail::write_output(args, output, bytes, dst_offset, [&](uint64_t dst, uint64_t counter) {
        tstore_bytes(args, dst, src, bytes, counter);
    });
}

// Pack the valid tile rectangle into a contiguous output at a byte offset.
// The graph binds the counter. A completed TSTORE has no DMA source ticket.
template <typename Tile>
inline void tstore_with_notify(const int64_t *args, const Tensor &output, Tile &tile, uint64_t dst_offset = 0) {
    using Element = pto::linx_cpu::dtype_t<Tile>;
    const uint64_t rows = pto::linx_cpu::validRows(tile);
    const uint64_t cols = pto::linx_cpu::validCols(tile);
    const auto bytes = detail::tstore_bytes<Element>(rows, cols);
    detail::write_output(args, output, bytes, dst_offset, [&](uint64_t dst, uint64_t counter) {
        const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
        const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
        const auto &access = *reinterpret_cast<const SramAccess *>(global->sram_base + global->sram_access_offset);
        SramView view{};
        if (dst % alignof(Element) || !resolve_sram(global->sram_base, access, dst, bytes, view) ||
            view.owner == static_cast<uint32_t>(local->core_id))
            throw std::invalid_argument("WSE TSTORE notification requires an aligned remote SRAM output");
        pto::global_tensor<Element, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>> target(
            reinterpret_cast<Element *>(dst), rows, cols, cols
        );
        detail::tstore_and_publish(target, tile, bytes, [&](uint32_t written) {
            if (counter) local->store_complete(local->notify_context, view.owner, counter, written);
        });
    });
}
}  // namespace wse
