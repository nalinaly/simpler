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
#include <wse/dma.h>
#include <wse/tstore_with_notify.h>
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    constexpr unsigned bytes = 4096;
    const auto sa = wse::bind_sa(args);
    const auto key = get_kernel_sync_region(args).at(16, 8, 8);
    if (args[3]) {
        sa.init(key, UINT32_MAX - 2 * bytes);
        return;
    }
    const auto dst = reinterpret_cast<const Tensor *>(args[2])->buffer.addr;
    if (get_core_id() == 0) {
        const auto src = reinterpret_cast<const Tensor *>(args[0])->buffer.addr;
        wse::dma_copy_sync(args, {dst, src, 1, bytes, 0, 0, key});
    } else if (get_core_id() == 1) {
        const auto src = reinterpret_cast<const Tensor *>(args[1])->buffer.addr;
        using View = pto::global_tensor<uint8_t, pto::RowMajor<32, 128>>;
        View from(reinterpret_cast<uint8_t *>(src)), to(reinterpret_cast<uint8_t *>(dst + bytes));
        pto::VecTileM32<uint8_t, 32, 128> tile;
        pto::TLOAD(tile, from);
        wse::tstore_publish(args, to, tile, key);
    } else {
        sa.subscribe(key, UINT32_MAX, 6);
        sa.wait(6);
    }
}
