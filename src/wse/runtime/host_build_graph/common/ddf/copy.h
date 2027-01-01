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
#include "sram_args.h"
#include "wse/dma.h"
#include <cstring>

namespace ddf {
// Register this single-PE entry with [IN, OUT] for dense SRAM transfers.
// Local contributions use AUTO. A remote write keeps the original output
// descriptor so the runtime can resolve the receiver's notification slot.
inline void copy(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    const auto core = static_cast<uint32_t>(get_core_id());
    uint64_t src{}, dst{}, bytes{}, size{};
    wse::SramView source, target;
    if (!input.is_contiguous || !output.is_contiguous || !wse::tensor_span(input, src, bytes) ||
        !wse::tensor_span(output, dst, size) || !bytes || bytes != size ||
        !wse::make_sram_view(args, input, source, core) || !wse::make_sram_view(args, output, target))
        throw std::invalid_argument("expected equal contiguous SRAM views and a local source");
    if (target.owner == core) std::memmove(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), bytes);
    else wse::dma_with_notify_sync(args, output, src, bytes);
}
}  // namespace ddf
