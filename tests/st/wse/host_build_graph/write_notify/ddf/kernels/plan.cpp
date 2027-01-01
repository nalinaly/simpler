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
#include "ddf/reduce.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 9}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(5);
    constexpr int copy = 0, sum = 1;
    const auto &a = args.tensor(0).ref();
    const auto &b = args.tensor(1).ref();
    const auto &c = args.tensor(2).ref();
    const auto &out0 = args.tensor(3).ref();
    const auto &out3 = args.tensor(4).ref();
    const auto mode = args.scalar<unsigned>(0);
    if (mode == 0) {
        const auto replicas = ddf::all_gather(copy, {{0, a}, {1, b}, {2, c}}, {0, 3});
        ddf::submit(copy, {{0, replicas[0], out0}});
        ddf::submit(copy, {{3, replicas[1], out3}});
    } else if (mode == 1 || mode == 2) {
        // The second epoch writes the same two slices, swapping the sources.
        const auto dst = ddf::all_gather(copy, {{1, b}, {2, c}}, {3}).front();
        const auto reader = ddf::submit(copy, {{3, dst, out0}});
        std::vector<TaskId> after;
        if (mode == 1) after.push_back(reader);
        ddf::gather_into(copy, dst, {{2, c}, {1, b}}, after);
        ddf::submit(copy, {{3, dst, out3}});
    } else if (mode >= 6) {
        // Rebinding a Group requires a completion prerequisite common to both readers.
        const TensorCreateInfo info(c.shapes, c.ndims, c.dtype);
        auto x = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
        auto y = rt_wse_tensor(3, info, DepMode::DATA_DRIVEN);
        auto scratch = rt_wse_tensor(4, info);
        rt_define_wse_group(0, {{2, 0}});
        CoreTaskArgs prior;
        prior.add_input(c);
        prior.add_output(mode == 8 ? x : scratch);
        auto done = rt_submit_wse_task(copy, prior, {.placement = {{2}}, .group_ids = {0}}).task_id();
        if (mode != 8) ddf::submit(copy, {{2, c, x}}, {done});
        if (mode == 7) ddf::submit(copy, {{2, c, y}});
        else ddf::submit(copy, {{2, c, y}}, {done});
        rt_define_wse_group(0, {{0, 0}, {3, 0}});
        CoreTaskArgs group, left, right;
        left.add_input(x);
        left.add_output(out0);
        right.add_input(y);
        right.add_output(out3);
        group.launch_spec.set_block_num(2);
        rt_submit_wse_task(copy, group, {.placement = {{0}, {3}}, .block_args = {&left, &right}, .group_ids = {0}});
    } else {
        // Reverse physical submission order. The logical ranks determine accumulation order.
        const unsigned rank = mode == 4 ? 1 : 2;
        const unsigned first = mode == 5 ? 0 : 4;
        const auto reduced = ddf::reduce_scatter({{rank, 2, c}, {1, 1, b}, {0, 0, a}}, {first, 5}, {3, copy, sum});
        const auto replicas = ddf::all_gather(copy, reduced, {0, 3});
        ddf::submit(copy, {{0, replicas[0], out0}, {3, replicas[1], out3}});
    }
}
