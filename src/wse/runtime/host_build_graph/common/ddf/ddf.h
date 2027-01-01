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
#include "distribution.h"
#include "orchestration_api.h"
#include <algorithm>

namespace ddf {
using View = simpler::hbg::Tensor;
struct Shard {
    uint32_t core;
    View value;
};
struct Block {
    uint32_t core;
    View input, output;
};

// Bind a registered [IN, OUT] kernel. The views outlive the borrowed CoreTaskArgs.
inline TaskId submit(int32_t kernel, const std::vector<Block> &blocks, const std::vector<TaskId> &after = {}) {
    check(!blocks.empty() && blocks.size() <= INT16_MAX, "invalid WSE Block count");
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    if (!after.empty()) invocation.set_dependencies(after.data(), after.size());
    WseLaunchSpec launch;
    std::vector<CoreTaskArgs> args(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        args[i].add_input(blocks[i].input);
        args[i].add_output(blocks[i].output);
        launch.placement.emplace_back(blocks[i].core);
        launch.block_args.push_back(&args[i]);
    }
    auto result = rt_submit_wse_task(kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("WSE kernel submission failed");
    return result.task_id();
}

// A local copy contributes no remote bytes. A consumer with a local
// contributor must stay separate from independently ready remote consumers.
inline bool has_local_part(uint32_t core, const std::vector<Shard> &parts) {
    return std::any_of(parts.begin(), parts.end(), [core](const auto &part) {
        return part.core == core;
    });
}

namespace detail {
inline View receiver(uint32_t core, const TensorCreateInfo &info, const std::vector<Shard> &parts) {
    const auto mode = has_local_part(core, parts) ? DepMode::AUTO : DepMode::DATA_DRIVEN;
    auto view = rt_wse_tensor(core, info, mode);
    if (rt_is_fatal()) throw std::runtime_error("WSE receiver allocation failed");
    return view;
}

// Dense concatenation along dimension zero in the caller's logical order.
inline TensorCreateInfo shape(const std::vector<Shard> &parts) {
    check(!parts.empty(), "empty WSE gather");
    const auto &first = parts.front().value;
    check(first.ndims && first.ndims <= MAX_TENSOR_DIMS, "invalid WSE gather rank");
    TensorCreateInfo info(first.shapes, first.ndims, first.dtype);
    info.shapes[0] = 0;
    for (const auto &part : parts) {
        const auto &v = part.value;
        check(
            v.dtype == info.dtype && v.ndims == info.ndims && v.is_contiguous && v.shapes[0] &&
                v.shapes[0] <= UINT32_MAX - info.shapes[0] &&
                std::equal(info.shapes + 1, info.shapes + info.ndims, v.shapes + 1),
            "incompatible WSE gather shard"
        );
        info.shapes[0] += v.shapes[0];
    }
    return info;
}
inline void gather(std::vector<Block> &blocks, const View &dst, const std::vector<Shard> &parts) {
    uint32_t start = 0;
    for (const auto &[core, part] : parts) {
        const auto end = start + part.shapes[0];
        blocks.push_back({core, part, dst.slice(0, start, end)});
        start = end;
    }
}
}  // namespace detail

// Reusing an existing receiver in another round requires ordering all previous readers.
inline TaskId
gather_into(int32_t kernel, const View &dst, const std::vector<Shard> &parts, const std::vector<TaskId> &after = {}) {
    const auto info = detail::shape(parts);
    check(
        dst.is_contiguous && dst.dtype == info.dtype && dst.ndims == info.ndims &&
            std::equal(info.shapes, info.shapes + info.ndims, dst.shapes),
        "incompatible WSE gather destination"
    );
    std::vector<Block> blocks;
    detail::gather(blocks, dst, parts);
    return submit(kernel, blocks, after);
}

inline std::vector<View>
all_gather(int32_t kernel, const std::vector<Shard> &parts, const std::vector<uint32_t> &receivers) {
    const auto info = detail::shape(parts);
    check(!receivers.empty() && receivers.size() <= INT16_MAX / parts.size(), "invalid WSE AllGather Block count");
    std::vector<View> outputs;
    std::vector<Block> blocks;
    blocks.reserve(parts.size() * receivers.size());
    for (auto core : receivers) {
        outputs.push_back(detail::receiver(core, info, parts));
        detail::gather(blocks, outputs.back(), parts);
    }
    submit(kernel, blocks);
    return outputs;
}
}  // namespace ddf
