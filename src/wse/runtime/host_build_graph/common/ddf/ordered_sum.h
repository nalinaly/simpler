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
#include "tensor.h"

namespace ddf {
// InCore entry for the FP32 policy. Link as a regular child kernel. Scale
// and output conversion belong to the caller's consuming kernel.
inline void ordered_sum(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    const auto *src = reinterpret_cast<const float *>(input.buffer.addr) + input.start_offset;
    auto *dst = reinterpret_cast<float *>(output.buffer.addr) + output.start_offset;
    const auto width = input.shapes[1];
    for (uint32_t col = 0; col < width; ++col) {
        float acc = src[col];
        for (uint32_t rank = 1; rank < input.shapes[0]; ++rank)
            acc += src[rank * width + col];
        dst[col] = acc;
    }
}
}  // namespace ddf
