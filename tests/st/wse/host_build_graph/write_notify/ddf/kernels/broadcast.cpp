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
#include "ddf/ddf.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 19}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(9);
    std::vector<uint32_t> targets{45, 9, 37, 1, 68, 2, 114, 21};
    const auto source = args.scalar<uint32_t>(0);
    if (args.scalar<uint32_t>(1)) targets.back() = targets.front();
    const auto frames = ddf::broadcast(0, {source, args.tensor(0).ref()}, targets);

    // A wide local consumer has higher scheduling priority than a short relay.
    std::vector<ddf::Block> slices;
    const auto &output = args.tensor(1).ref();
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t begin = frames[0].shapes[0] * i / 8;
        const uint32_t end = frames[0].shapes[0] * (i + 1) / 8;
        slices.push_back({targets[0], frames[0].slice(0, begin, end), output.slice(0, begin, end)});
    }
    ddf::submit(0, slices);
    for (uint32_t i = 1; i < targets.size(); ++i)
        ddf::submit(0, {{targets[i], frames[i], args.tensor(i + 1).ref()}});
}
