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
#include "wse/collective_requirements.h"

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
// turns partials into reduced shards. Arrival order does not matter.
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
    std::vector<Block> sends, sums;
    sends.reserve(partials.size() * row_owners.size());
    for (uint32_t i = 0; i < row_owners.size(); ++i) {
        const auto core = row_owners[i];
        auto dst = detail::receiver(core, TensorCreateInfo(frame, 2));
        for (uint32_t rank = 0; rank < policy.members; ++rank) {
            const auto &src = ranks[rank];
            sends.push_back({src.core, src.value.slice(0, i, i + 1), dst.slice(0, rank, rank + 1)});
        }
        auto result = detail::receiver(core, TensorCreateInfo(row, 2));
        outputs.push_back({core, result});
        sums.push_back({core, dst, result});
    }
    submit(policy.copy_kernel, sends);
    submit(policy.sum_kernel, sums);
    return outputs;
}

// The caller registers a dense transfer [IN, OUT] and a local binary
// reduction [IN, IN, OUT]. Each kernel publishes its own result bytes.
struct Reduction {
    int32_t copy_kernel, combine_kernel;
};

namespace detail {
inline void validate_partials(const std::vector<Shard> &inputs) {
    check(!inputs.empty() && inputs.size() <= INT16_MAX, "invalid WSE reduction size");
    const auto info = shape({inputs.front()});
    std::set<uint32_t> seen;
    for (const auto &[core, v] : inputs) {
        check(seen.insert(core).second, "duplicate WSE reduction Core");
        check(
            v.is_contiguous && v.dtype == info.dtype && v.ndims == info.ndims &&
                std::equal(info.shapes, info.shapes + info.ndims, v.shapes),
            "incompatible WSE reduction inputs"
        );
    }
}

inline View landing(uint32_t core, const View &like) {
    return receiver(core, TensorCreateInfo(like.shapes, like.ndims, like.dtype));
}

// A step is two Tasks. A combine Block can start when its own inputs
// arrive, including when another pair is still sending.
struct ReductionStep {
    struct Pair {
        uint32_t core;
        View input, peer, output;
    };
    std::vector<Block> sends;
    std::vector<Pair> pairs;
    void add(const Shard &local, const Shard &other, const View &out) {
        auto received = landing(local.core, other.value);
        sends.push_back({other.core, other.value, received});
        pairs.push_back({local.core, local.value, received, out});
    }
    void emit(Reduction kernels) const {
        submit(kernels.copy_kernel, sends);
        launch_blocks(kernels.combine_kernel, pairs);
    }
};

inline std::vector<View> butterfly(Reduction kernels, const std::vector<Shard> &inputs, uint32_t groups) {
    const bool replicate = groups != 0;
    validate_partials(inputs);
    const uint32_t n = inputs.size();
    const auto &first = inputs.front().value;
    const auto rows = first.shapes[0];
    check(replicate || rows % n == 0, "WSE ReduceScatter requires equal nonempty row ranges");
    const uint32_t active = 1u << wse::detail::levels(n), extra = n - active;
    check(
        groups <= 1 || (groups <= active && active % groups == 0 && rows % groups == 0),
        "invalid WSE replicated row groups"
    );
    if (n == 1) return {gather(kernels.copy_kernel, inputs, inputs.front().core)};
    const uint32_t copies = replicate ? active / groups : 1;
    // Keep the peer order of the respective native collectives. ReduceScatter
    // pairs adjacent owners to keep each range contiguous. AllReduce pairs
    // the excess ranks with the leading ranks.
    auto rank = [&](uint32_t i) {
        return replicate ? i : wse::detail::boundary(i, extra);
    };
    auto other = [&](uint32_t i) {
        return replicate ? active + i : rank(i) + 1;
    };
    auto offset = [&](uint32_t i) -> uint32_t {
        return replicate ? (uint64_t(rows) * i / active) : (rows / n) * rank(i);
    };
    // Adjacent ranks consume the same shard. Reverse only the dimensions
    // inside each group, omitting unused rows and producer-only replicas.
    auto local_part = [&](const View &value, uint32_t lane, uint32_t start, uint32_t end) {
        const auto base = offset(lane & ~(copies - 1));
        return value.slice(0, start - base, end - base);
    };
    std::vector<View> outputs(groups > 1 ? active : n), current;
    if (replicate)
        for (uint32_t i = 0; i < outputs.size(); ++i)
            outputs[i] = landing(inputs[i].core, first.slice(0, 0, rows / groups));
    ReductionStep fold;
    for (uint32_t i = 0; i < active; ++i) {
        const auto &src = inputs[rank(i)];
        if (i < extra) {
            current.push_back(landing(src.core, first));
            fold.add(src, inputs[other(i)], current.back());
        } else current.push_back(src.value);
    }
    if (extra) fold.emit(kernels);

    // Reduce the half we keep. A thin frame can leave empty halves,
    // which carry no payload and require no subscription.
    for (auto bit = active / 2; bit; bit >>= 1) {
        ReductionStep step;
        std::vector<View> next(active);
        for (uint32_t i = 0; i < active; ++i) {
            const auto start = offset(i & ~(bit - 1)), end = offset((i & ~(bit - 1)) + bit);
            if (start == end) continue;
            const auto base = offset(i & ~(2 * bit - 1));
            const auto src = current[i].slice(0, start - base, end - base);
            const auto peer = current[i ^ bit].slice(0, start - base, end - base);
            const auto core = inputs[rank(i)].core;
            next[i] = bit == 1 && replicate ? local_part(outputs[i], i, start, end) : landing(core, src);
            step.add({core, src}, {inputs[rank(i ^ bit)].core, peer}, next[i]);
        }
        step.emit(kernels);
        current.swap(next);
    }
    std::vector<Block> returns;
    if (!replicate) {
        for (uint32_t i = 0; i < active; ++i) {
            if (i >= extra) {
                outputs[rank(i)] = current[i];
                continue;
            }
            const auto count = rows / n;
            outputs[rank(i)] = current[i].slice(0, 0, count);
            const auto tail = current[i].slice(0, count, 2 * count);
            outputs[other(i)] = landing(inputs[other(i)].core, tail);
            returns.push_back({inputs[rank(i)].core, tail, outputs[other(i)]});
        }
    } else {
        // Reverse the same pairs. Receive directly into the missing
        // part of the final frame. A later step reads only completed slices.
        for (uint32_t bit = 1; bit < copies; bit <<= 1) {
            std::vector<Block> sends;
            for (uint32_t i = 0; i < active; ++i) {
                const auto start = offset(i & ~(bit - 1)), end = offset((i & ~(bit - 1)) + bit);
                if (start != end)
                    sends.push_back(
                        {inputs[i].core, local_part(outputs[i], i, start, end),
                         local_part(outputs[i ^ bit], i, start, end)}
                    );
            }
            submit(kernels.copy_kernel, sends);
        }
        for (uint32_t i = 0; groups == 1 && i < extra; ++i)
            returns.push_back({inputs[i].core, outputs[i], outputs[other(i)]});
    }
    if (!returns.empty()) submit(kernels.copy_kernel, returns);
    return outputs;
}
}  // namespace detail

// Binomial tree in caller rank order. The root is the first listed rank.
inline View reduce(Reduction kernels, std::vector<Shard> inputs) {
    detail::validate_partials(inputs);
    if (inputs.size() == 1) return gather(kernels.copy_kernel, inputs, inputs.front().core);
    for (size_t bit = 1; bit < inputs.size(); bit *= 2) {
        detail::ReductionStep step;
        for (size_t i = 0; i + bit < inputs.size(); i += 2 * bit) {
            auto &left = inputs[i];
            auto out = detail::landing(left.core, left.value);
            step.add(left, inputs[i + bit], out);
            left.value = out;
        }
        step.emit(kernels);
    }
    return inputs.front().value;
}

inline std::vector<View> reduce_scatter(Reduction kernels, const std::vector<Shard> &inputs) {
    return detail::butterfly(kernels, inputs, 0);
}
// Each consecutive group of active ranks receives one complete row range.
// Extra ranks contribute to the reduction but do not consume an output.
inline std::vector<View> reduce_scatter(Reduction kernels, const std::vector<Shard> &inputs, uint32_t row_groups) {
    check(row_groups > 1, "WSE replicated ReduceScatter needs multiple groups");
    return detail::butterfly(kernels, inputs, row_groups);
}
inline std::vector<View> all_reduce(Reduction kernels, const std::vector<Shard> &inputs) {
    return detail::butterfly(kernels, inputs, 1);
}
}  // namespace ddf
