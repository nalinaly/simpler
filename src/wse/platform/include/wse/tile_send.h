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
#include "wse/collective.h"

namespace wse {
// A producer may finish a column slice of several contiguous AllToAllV
// rows together. Publish only valid bytes, leaving the row gaps untouched.
template <uint32_t Pitch, size_t N, class Tile>
inline void send_columns(
    const int64_t *args, const CollectiveGroup<N> &group, const AllToAllVSend *rows, uint32_t count, uint32_t column,
    Tile &tile
) {
    using T = pto::linx_cpu::dtype_t<Tile>;
    const uint32_t height = pto::linx_cpu::validRows(tile);
    const uint32_t width = pto::linx_cpu::validCols(tile);
    const auto bytes = detail::tstore_bytes<T>(height, width);
    if (!rows || !bytes || count != height || column > Pitch || width > Pitch - column)
        throw std::invalid_argument("invalid WSE tile send");
    const auto &first = rows[0];
    const auto &dst = detail::rank_window(args, group, first.dst_rank);
    const auto base = uint64_t(first.dst_offset);
    const uint64_t stride = Pitch * sizeof(T);
    const bool remote = first.dst_rank != group.rank();
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    if (base % alignof(T) || base + height * stride > dst.bytes ||
        (remote &&
         (!local->store_complete || first.notify_offset % 4 || uint64_t(first.notify_offset) + 8 > dst.bytes ||
          detail::overlaps(base, height * stride, first.notify_offset, 8))))
        throw std::invalid_argument("invalid WSE row destination");
    for (unsigned i = 0; i < count; ++i)
        if (rows[i].dst_rank != first.dst_rank || rows[i].dst_offset != base + i * stride || rows[i].bytes != stride ||
            rows[i].notify_offset != first.notify_offset)
            throw std::invalid_argument("inconsistent WSE row layout");
    pto::global_tensor<T, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>> target(
        reinterpret_cast<T *>(dst.base + base) + column, height, width, Pitch
    );
    detail::tstore_and_publish(target, tile, bytes, [&](uint32_t written) {
        if (remote) local->store_complete(local->notify_context, dst.owner, dst.base + first.notify_offset, written);
    });
}
}  // namespace wse
