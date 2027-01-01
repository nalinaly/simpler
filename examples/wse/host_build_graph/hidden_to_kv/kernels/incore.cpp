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
#include <wse/tensor_store.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &local = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &dst = *reinterpret_cast<const Tensor *>(args[1]);
    auto *packet = local.data_as<uint8_t>() + local.start_offset;
    for (uint32_t i = 0; i < local.nbytes(); ++i)
        ++packet[i];

    // The original output descriptor identifies the notification counter.
    wse::tstore_copy(args, dst, reinterpret_cast<uint64_t>(packet), dst.nbytes());
}
