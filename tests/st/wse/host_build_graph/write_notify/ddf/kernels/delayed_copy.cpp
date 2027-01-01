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
#include "ddf/copy.h"
#include <cstdlib>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto *channel = std::getenv("SIMPLER_TEST_RELAY_FD");
    if (!channel) throw std::runtime_error("missing relay test channel");
    const auto fd = std::atoi(channel);
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    // Consumer Blocks on Core 45 use smaller views. Only the relay copies the full frame.
    if (get_core_id() == 45 && !get_block_idx(args) && input.nbytes() == 4103) {
        char resume;
        if (write(fd, "R", 1) != 1 || read(fd, &resume, 1) != 1 || resume != 'G')
            throw std::runtime_error("relay handshake failed");
    }
    ddf::copy(args);
    if (get_core_id() == 21 && write(fd, "L", 1) != 1) throw std::runtime_error("leaf handshake failed");
}
