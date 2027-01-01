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
#include <map>
#include <set>
#include <tuple>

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

namespace detail {
// All views outlive the borrowed CoreTaskArgs, including both inputs of a local reduction.
template <class B>
inline TaskId launch_blocks(
    int32_t kernel, const std::vector<B> &blocks, const std::vector<TaskId> &after = {}, bool forward_inputs = false
) {
    check(!blocks.empty() && blocks.size() <= INT16_MAX, "invalid WSE Block count");
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    if (!after.empty()) invocation.set_dependencies(after.data(), after.size());
    WseLaunchSpec launch;
    launch.forward_inputs = forward_inputs;
    launch.local_sram_order = true;
    std::vector<CoreTaskArgs> args(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        args[i].add_input(blocks[i].input);
        if constexpr (!std::is_same_v<B, Block>) args[i].add_input(blocks[i].peer);
        args[i].add_output(blocks[i].output);
        launch.placement.emplace_back(blocks[i].core);
        launch.block_args.push_back(&args[i]);
    }
    auto result = rt_submit_wse_task(kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("WSE kernel submission failed");
    return result.task_id();
}
}  // namespace detail

inline TaskId submit(int32_t kernel, const std::vector<Block> &blocks, const std::vector<TaskId> &after = {}) {
    return detail::launch_blocks(kernel, blocks, after, false);
}

namespace detail {
inline View receiver(uint32_t core, const TensorCreateInfo &info) {
    auto view = rt_wse_tensor(core, info, DepMode::DATA_DRIVEN);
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

// Compare k * bytes / bandwidth + tree depth * hop latency in byte units.
// The WSE-lite model uses 245 GB/s and 20 ns per hop. Include the publisher.
inline size_t relay_fanout(size_t members, uint64_t bytes) {
    constexpr uint64_t hop_bytes = 4900;
    size_t best = 1;
    uint64_t cost = UINT64_MAX;
    for (size_t k = 1; k < members; ++k) {
        size_t depth = 0;
        for (auto last = members - 1; last; last = (last - 1) / k)
            ++depth;
        const auto candidate = k * bytes + depth * hop_bytes;
        if (candidate < cost) {
            cost = candidate;
            best = k;
        }
    }
    return best;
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

// Consumers may already have bound their input views during graph construction.
inline void all_gather_into(int32_t kernel, const std::vector<Shard> &parts, const std::vector<Shard> &receivers) {
    const auto info = detail::shape(parts);
    check(!receivers.empty() && parts.size() <= INT16_MAX, "invalid WSE AllGather size");
    std::set<uint32_t> members;
    std::vector<Shard> tree;
    const auto root = parts.size() == 1 ? std::find_if(
                                              receivers.begin(), receivers.end(),
                                              [&](const Shard &s) {
                                                  return s.core == parts.front().core;
                                              }
                                          ) :
                                          receivers.begin();
    // An external publisher already holds the entire frame. A batch first
    // meets at the designated receiver in the caller's logical rank order.
    tree.push_back(root == receivers.end() ? parts.front() : *root);
    for (auto it = receivers.begin(); it != receivers.end(); ++it) {
        check(members.insert(it->core).second, "duplicate WSE replica Core");
        const auto &v = it->value;
        check(
            v.is_contiguous && v.dtype == info.dtype && v.ndims == info.ndims &&
                std::equal(info.shapes, info.shapes + info.ndims, v.shapes),
            "incompatible WSE replica"
        );
        if (it != root) tree.push_back(*it);
    }
    if (root != receivers.end()) gather_into(kernel, root->value, parts);
    const auto k = detail::relay_fanout(tree.size(), info.buffer_size_bytes());
    for (size_t child = 1; child < tree.size();) {
        const auto parent = (child - 1) / k;
        const auto &src = tree[parent];
        std::vector<Block> sends;
        const auto end = std::min(tree.size(), child + k);
        for (; child < end; ++child)
            sends.push_back({src.core, src.value, tree[child].value});
        detail::launch_blocks(kernel, sends, {}, true);
    }
}

inline std::vector<View>
all_gather(int32_t kernel, const std::vector<Shard> &parts, const std::vector<uint32_t> &receivers) {
    const auto info = detail::shape(parts);
    std::vector<Shard> targets;
    std::vector<View> outputs;
    for (auto core : receivers) {
        outputs.push_back(detail::receiver(core, info));
        targets.push_back({core, outputs.back()});
    }
    all_gather_into(kernel, parts, targets);
    return outputs;
}

inline std::vector<View> broadcast(int32_t kernel, const Shard &source, const std::vector<uint32_t> &receivers) {
    return all_gather(kernel, {source}, receivers);
}

inline View gather(int32_t kernel, const std::vector<Shard> &parts, uint32_t core) {
    auto frame = detail::receiver(core, detail::shape(parts));
    gather_into(kernel, frame, parts);
    return frame;
}

// Each receiver gets a different consecutive range along dimension zero.
inline std::vector<View> scatter(
    int32_t kernel, const Shard &source, const std::vector<uint32_t> &receivers,
    const std::vector<uint32_t> &lengths = {}
) {
    auto info = detail::shape({source});
    const auto rows = info.shapes[0];
    const auto n = receivers.size();
    check(
        n && n <= INT16_MAX && std::set<uint32_t>(receivers.begin(), receivers.end()).size() == n,
        "invalid WSE scatter placement"
    );
    check(lengths.empty() ? rows % n == 0 : lengths.size() == n, "invalid WSE scatter lengths");
    std::vector<Block> sends;
    std::vector<View> outputs;
    uint32_t start = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t size = lengths.empty() ? rows / n : lengths[i];
        check(size && size <= rows - start, "invalid WSE scatter slice");
        info.shapes[0] = size;
        outputs.push_back(detail::receiver(receivers[i], info));
        sends.push_back({source.core, source.value.slice(0, start, start + size), outputs.back()});
        start += size;
    }
    check(start == rows, "incomplete WSE scatter");
    submit(kernel, sends);
    return outputs;
}

struct Delivery {
    uint32_t core;
    std::vector<Shard> pieces;
};

// Only identical ordered input ranges can share a broadcast. Different
// receiving offsets are a local unpacking decision of the consumer.
inline std::vector<View> redistribute(int32_t kernel, const std::vector<Delivery> &requests) {
    using Piece = std::tuple<uint32_t, uint64_t, int32_t, uint64_t, uint32_t, DataType>;
    std::map<std::vector<Piece>, std::vector<size_t>> groups;
    for (size_t i = 0; i < requests.size(); ++i) {
        std::vector<Piece> key;
        for (const auto &[core, v] : requests[i].pieces) {
            check(v.ndims == 1 && v.is_contiguous, "expected dense WSE delivery ranges");
            key.emplace_back(core, v.buffer.addr, v.version, v.start_offset, v.shapes[0], v.dtype);
        }
        groups[std::move(key)].push_back(i);
    }
    std::vector<View> result(requests.size());
    for (const auto &[key, indices] : groups) {
        std::vector<uint32_t> owners;
        for (auto i : indices)
            owners.push_back(requests[i].core);
        auto frames = all_gather(kernel, requests[indices.front()].pieces, owners);
        for (size_t i = 0; i < indices.size(); ++i)
            result[indices[i]] = frames[i];
    }
    return result;
}
}  // namespace ddf
