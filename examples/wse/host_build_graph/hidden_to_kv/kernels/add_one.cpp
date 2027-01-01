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
#include "tensor.h"
#include <cstdint>

// Both ends use this one-PE kernel so the result checks every byte in order.
extern "C" void kernel_entry(int64_t *args) {
    const auto &x = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &y = *reinterpret_cast<const Tensor *>(args[1]);
    const auto *src = x.data_as<uint8_t>() + x.start_offset;
    auto *dst = y.data_as<uint8_t>() + y.start_offset;
    for (uint32_t i = 0; i < x.shapes[0]; ++i)
        dst[i] = static_cast<uint8_t>(src[i] + 1);
}
