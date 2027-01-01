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
#include "wse/collective.h"

namespace ddf {
namespace detail {
inline uint64_t local_range(const int64_t *args, const Tensor &tensor, uint64_t bytes) {
    const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
    const auto &access = *reinterpret_cast<const wse::SramAccess *>(global->sram_base + global->sram_access_offset);
    uint64_t addr{}, size{};
    wse::SramView view{};
    if (!tensor.is_contiguous || !wse::tensor_span(tensor, addr, size) || bytes != size || addr % alignof(float) ||
        !wse::resolve_sram(global->sram_base, access, addr, bytes, view, get_core_id(args)))
        throw std::invalid_argument("expected dense local WSE reduction operand");
    return addr;
}

// Each local fold is also a producer. Publish once after its last valid store.
template <class Compute>
inline void local_result(const int64_t *args, const Tensor &output, Compute compute) {
    const auto bytes = output.nbytes();
    local_range(args, output, bytes);
    wse::detail::write_output(args, output, bytes, 0, [&](uint64_t dst, uint64_t counter) {
        const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
        wse::check_sram_reads();
        compute(dst);
        wse::check_sram_reads();
        if (counter) local->store_complete(local->notify_context, local->core_id, counter, bytes);
    });
}
}  // namespace detail

// Register with [IN, IN, OUT]. A byte frame may carry aligned packed FP32 rows.
template <class T = float>
inline void combine(int64_t *args, wse::ReduceOp op = wse::ReduceOp::SUM) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, int32_t>);
    const auto &lhs = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &rhs = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &out = *reinterpret_cast<const Tensor *>(args[2]);
    const auto bytes = out.nbytes();
    constexpr auto dtype = std::is_same_v<T, float> ? DataType::FLOAT32 : DataType::INT32;
    if (!bytes || bytes % sizeof(T) || lhs.dtype != out.dtype || rhs.dtype != out.dtype ||
        (out.dtype != dtype && out.dtype != DataType::UINT8) ||
        (op != wse::ReduceOp::SUM && op != wse::ReduceOp::MAX && op != wse::ReduceOp::MIN))
        throw std::invalid_argument("invalid WSE pair reduction");
    const auto a = detail::local_range(args, lhs, bytes), b = detail::local_range(args, rhs, bytes);
    detail::local_result(args, out, [&](uint64_t dst) {
        wse::detail::tile_reduce_into<T>(dst, a, b, bytes, op);
    });
}

// A strict rank fold is a different floating point contract from a tree.
inline void ordered_sum(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    if (input.ndims != 2 || !input.shapes[0] || input.dtype != DataType::FLOAT32 || output.dtype != input.dtype ||
        output.nbytes() != input.shapes[1] * sizeof(float))
        throw std::invalid_argument("invalid WSE ordered sum");
    const auto src = detail::local_range(args, input, input.nbytes());
    const auto width = output.nbytes();
    detail::local_result(args, output, [&](uint64_t dst) {
        wse::detail::tile_copy(dst, src, width);
        for (uint32_t rank = 1; rank < input.shapes[0]; ++rank)
            wse::detail::tile_reduce<float>(dst, src + rank * width, width, wse::ReduceOp::SUM);
    });
}
}  // namespace ddf
