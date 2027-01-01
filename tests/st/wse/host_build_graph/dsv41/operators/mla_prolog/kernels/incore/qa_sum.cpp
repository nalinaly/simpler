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
#include "ddf/ordered_sum.h"

// Preserve the native sequential FP32 sum and its single conversion to BF16.
extern "C" void kernel_entry(int64_t *args) {
    constexpr unsigned ranks = 80, width = 1280, cols = 32;
    using namespace pto;
    using Row = global_tensor<float, RowMajor<1, cols>>;
    using Out = global_tensor<__bf16, RowMajor<1, cols>>;
    const auto &src = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &dst = *reinterpret_cast<const Tensor *>(args[1]);
    auto *data = reinterpret_cast<float *>(ddf::detail::local_range(args, src, ranks * width * sizeof(float)));
    if (dst.dtype != DataType::BFLOAT16 || dst.nbytes() != width * sizeof(__bf16))
        throw std::invalid_argument("invalid QA row");
    ddf::detail::local_result(args, dst, [&](uint64_t addr) {
        for (unsigned i = 0; i < width; i += cols) {
            VecTileM16<float, 1, cols> acc, x;
            Row first(data + i);
            TLOAD(acc, first);
            for (unsigned rank = 1; rank < ranks; ++rank) {
                Row row(data + rank * width + i);
                TLOAD(x, row);
                TADD(acc, acc, x);
            }
            VecTileM16<__bf16, 1, cols> rounded;
            TCVT(rounded, acc);
            Out out(reinterpret_cast<__bf16 *>(addr) + i);
            TSTORE(out, rounded);
        }
    });
}
