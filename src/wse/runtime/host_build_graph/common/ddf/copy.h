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
#include "wse/tensor_store.h"

namespace ddf {
// Register this single-PE entry with [IN, OUT] for dense SRAM transfers.
inline void copy(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    uint64_t src{}, bytes{};
    if (!input.is_contiguous || !wse::tensor_span(input, src, bytes) || bytes != output.nbytes())
        throw std::invalid_argument("expected equal contiguous SRAM views");
    wse::tstore_copy(args, output, src, bytes);
}
}  // namespace ddf
