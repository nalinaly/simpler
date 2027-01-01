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
#include "orchestration_api.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 3}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(1);
    const auto &window = args.tensor(0).ref();
    for (unsigned half = 0; half < 2; ++half) {
        const auto view = window.slice(0, half * 512, (half + 1) * 512);
        for (unsigned phase = 0; phase < 22; ++phase) {
            CoreTaskArgs step;
            step.add_inout(view);
            step.add_scalar(phase);
            rt_submit_wse_task(0, step, {.placement = {{0}}, .reuse_tensor_args = args.scalar<unsigned>(0) != 0});
            if (rt_is_fatal()) return;
        }
    }
}
