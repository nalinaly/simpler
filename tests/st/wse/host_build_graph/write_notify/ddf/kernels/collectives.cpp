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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 26}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(16);
    std::vector<uint32_t> cores{91, 1, 38, 19, 60, 12, 56, 110};
    const auto n = args.scalar<uint32_t>(0), mode = args.scalar<uint32_t>(1);
    if (!n || n > cores.size()) throw std::invalid_argument("bad rank count");
    cores.resize(n);
    std::vector<ddf::Shard> data;
    for (unsigned i = 0; i < n; ++i)
        data.push_back({cores[i], args.tensor(i).ref()});
    constexpr ddf::Reduction ops{0, 1};
    std::vector<ddf::View> result;
    switch (mode) {
    case 0:
        result = ddf::broadcast(0, data.front(), cores);
        break;
    case 1:
        result = ddf::scatter(0, data.front(), cores);
        break;
    case 2:
        result = {ddf::gather(0, data, cores.front())};
        break;
    case 3:
        result = ddf::all_gather(0, data, cores);
        break;
    case 4:
        result = {ddf::reduce(ops, data)};
        break;
    case 5:
        result = ddf::reduce_scatter(ops, data);
        break;
    case 6:
        result = ddf::all_reduce(ops, data);
        break;
    case 7:
        data.back().core = cores.front();
        result = ddf::all_reduce(ops, data);
        break;
    case 8:
        result = ddf::reduce_scatter(ops, data, 2);
        break;
    case 9:
        result = ddf::scatter(0, data.front(), cores, {1, 3, 5});
        break;
    default:
        throw std::invalid_argument("unknown operation");
    }
    std::vector<ddf::Block> reads;
    for (unsigned i = 0; i < result.size(); ++i)
        reads.push_back({cores[i], result[i], args.tensor(8 + i).ref()});
    ddf::submit(0, reads);
}
