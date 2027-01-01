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
#include "ddf.h"

namespace ddf {
struct Partial {
    uint32_t rank, core;
    View value;
};
struct OrderedFp32 {
    uint32_t members;
    int32_t copy_kernel, sum_kernel;
};

// A row owner receives one [rank, column] frame. Only the local kernel
// turns partials into reduced shards. DMA completion order does not matter.
inline std::vector<Shard>
reduce_scatter(const std::vector<Partial> &partials, const std::vector<uint32_t> &row_owners, OrderedFp32 policy) {
    check(policy.members && policy.members == partials.size() && !row_owners.empty(), "invalid reduction group");
    check(row_owners.size() <= INT16_MAX / policy.members, "invalid WSE ReduceScatter Block count");
    check(partials.front().value.ndims == 2, "expected FP32 partial matrices");
    const auto width = partials.front().value.shapes[1];
    std::vector<Shard> ranks(policy.members);
    std::vector<bool> seen(policy.members);
    for (const auto &[rank, core, v] : partials) {
        check(rank < policy.members && !seen[rank], "duplicate or invalid WSE partial rank");
        seen[rank] = true;
        check(
            v.ndims == 2 && v.is_contiguous && v.dtype == DataType::FLOAT32 && v.shapes[0] == row_owners.size() &&
                width && v.shapes[1] == width,
            "incompatible FP32 partial"
        );
        ranks[rank] = {core, v};
    }
    const uint32_t frame[]{policy.members, width}, row[]{1, width};
    std::vector<Shard> outputs;
    std::vector<Block> sends, local_sums, remote_sums;
    sends.reserve(partials.size() * row_owners.size());
    for (uint32_t i = 0; i < row_owners.size(); ++i) {
        const auto core = row_owners[i];
        auto dst = detail::receiver(core, TensorCreateInfo(frame, 2), ranks);
        for (uint32_t rank = 0; rank < policy.members; ++rank) {
            const auto &src = ranks[rank];
            sends.push_back({src.core, src.value.slice(0, i, i + 1), dst.slice(0, rank, rank + 1)});
        }
        auto result = rt_wse_tensor(core, TensorCreateInfo(row, 2));
        if (rt_is_fatal()) throw std::runtime_error("WSE sum allocation failed");
        outputs.push_back({core, result});
        auto &sums = has_local_part(core, ranks) ? local_sums : remote_sums;
        sums.push_back({core, dst, result});
    }
    submit(policy.copy_kernel, sends);
    // AUTO waits apply to the entire invocation, including unrelated Blocks.
    if (!remote_sums.empty()) submit(policy.sum_kernel, remote_sums);
    if (!local_sums.empty()) submit(policy.sum_kernel, local_sums);
    return outputs;
}
}  // namespace ddf
