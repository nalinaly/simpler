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

#include "layout.h"
#include "gemv.h"
#include "intrinsic.h"
#include <wse/tensor_store.h>
#include <wse/group.h>
#include "routes_types.h"
#include "hidden_packet.h"
#include "wire.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qwen {
static_assert(FFN_ARCHIVE_BYTES_PER_BLOCK == hidden_packet::FFN_BYTES);
namespace {
float fp(BF16 value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

BF16 bf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<BF16>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float reduce_dot_lanes(const float (&lanes)[8]) {
    return ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
}

float dot(const BF16 *a, const BF16 *b, int n) {
    float lanes[8]{};
    for (int j = 0; j < n; j += 8)
        for (int i = 0; i < 8; ++i)
            lanes[i] = std::fma(fp(a[j + i]), fp(b[j + i]), lanes[i]);
    return reduce_dot_lanes(lanes);
}

std::array<float, 2> query_dot_pair(const BF16 *query0, const BF16 *query1, const BF16 *key) {
    static_assert(HEAD % 8 == 0);
    float lanes0[8]{}, lanes1[8]{};
    for (unsigned block = 0; block < HEAD; block += 8) {
        for (unsigned lane = 0; lane < 8; ++lane) {
            const unsigned column = block + lane;
            const float value = fp(key[column]);
            lanes0[lane] = std::fma(fp(query0[column]), value, lanes0[lane]);
            lanes1[lane] = std::fma(fp(query1[column]), value, lanes1[lane]);
        }
    }
    return {reduce_dot_lanes(lanes0), reduce_dot_lanes(lanes1)};
}

void norm(const BF16 *input, const BF16 *gamma, BF16 *out, unsigned n, unsigned begin, unsigned end) {
    const float inv = 1.0f / std::sqrt(dot(input, input, n) / n + 1e-6f);
    for (unsigned j = begin; j < end; ++j)
        out[j] = bf(fp(bf(fp(input[j]) * inv)) * fp(gamma[j]));
}

bool better(Scratch::Candidate x, Scratch::Candidate y) {
    return x.score > y.score || (x.score == y.score && x.id < y.id);
}

struct Run {
    const Metadata &meta;
    BF16 *kv;
    uint32_t *sync_ready;
    unsigned layer, phase, token, pos, core, pe;
    const LayerWeights &w;
    unsigned rank, group, quarter;
    int64_t *args;
    Link link{};
    ddf::Stage stage{};
    const Tensor *carry_input{};
    unsigned carry_base{};
    const Tensor *carry_output{};
    void local() const { wse::init_block_group(args).sync(); }

    // The independent reduction reopens the PE's FP32 chunks in local
    // SRAM. The incoming BF16 carry is an input to that Task alone.
    bool partial_only() const { return stage.generated && stage.op == ddf::Operation::Compute; }
    bool fold_only() const { return GraphCopies && ordered() && stage.lowering != ddf::Lowering::Fused; }
    bool ordered() const { return stage.op == ddf::Operation::Reduce; }

    // The projection owns one contiguous BF16 carry per PE. Gate and Up
    // store their FP32 chunk sums separately but publish adjacent rows.
    template <unsigned Rows>
    void fold_chunks(
        BF16 *carry, const float *partials, unsigned chunks, unsigned stride = Rows * OUTPUT_ROWS_PER_PE,
        unsigned pitch = OUTPUT_ROWS_PER_PE
    ) const {
        using namespace pto;
        constexpr unsigned width = OUTPUT_ROWS_PER_PE;
        using Wide = VecTileM16<float, Rows, width>;
        using Narrow = VecTileM16<__bf16, Rows, width>;
        static_assert(3 * Wide::StorageBytes + Narrow::StorageBytes <= gemv::TILE_BYTES);
        global_tensor<__bf16, RowMajor<Rows, width>> lane(reinterpret_cast<__bf16 *>(carry));
        Narrow rounded;
        constexpr auto bytes = Rows * width * sizeof(BF16);
        if (carry_input) {
            // Each PE reads just its own stripe from the Ready local view.
            const auto offset = carry_offset(carry, bytes, carry_base, carry_input->nbytes());
            const auto *src = carry_input->data_as<uint8_t>() + carry_input->start_offset + offset;
            global_tensor<const __bf16, RowMajor<Rows, width>> incoming(reinterpret_cast<const __bf16 *>(src));
            TLOAD(rounded, incoming);
        } else TLOAD(rounded, lane);
        // The BF16 boundary follows each FP32 chunk, even across ranks.
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            global_tensor<const float, RowMajor<DYNAMIC, DYNAMIC>> src(partials + chunk * stride, Rows, width, pitch);
            Wide value, delta, sum;
            TCVT(value, rounded);
            TLOAD(delta, src);
            TADD(sum, value, delta);
            TCVT(rounded, sum);
        }
        if (carry_output && stage.lowering == ddf::Lowering::Stream) {
            const auto offset = carry_offset(carry, bytes, link.src, link.bytes);
            wse::tstore_with_notify(args, *carry_output, rounded, offset);
        } else TSTORE(lane, rounded);
    }

    bool column_qkv() const { return layer > meta.initial_layer; }
    static unsigned qkv_first(unsigned rank) { return rank % 2 == 0 ? QKV_COLUMN_SPLIT : 0; }
    static unsigned qkv_end(unsigned rank) { return rank % 2 == 0 ? HIDDEN : QKV_COLUMN_SPLIT; }

    uint8_t *base(unsigned c) const { return reinterpret_cast<uint8_t *>(meta.local_base[c]); }
    Scratch &scratch(unsigned c) const { return *reinterpret_cast<Scratch *>(base(c) + SCRATCH_OFFSET); }
    const BF16 *weight(uint64_t off) const { return reinterpret_cast<const BF16 *>(base(core) + off); }
    static void copy(const void *src, void *dst, size_t bytes) {
        if (src != dst) std::memcpy(dst, src, bytes);
    }
    BF16 *kv_row(bool value, unsigned index) const {
        return kv + ((((layer * 8 + group) * 2 + value) * CONTEXT + index) * HEAD);
    }
    float local_rms_partial(const BF16 *input) const {
        const auto *lane = input + pe * RESIDUAL_LANE_ROWS;
        return dot(lane, lane, RESIDUAL_LANE_ROWS);
    }
    static float rms_inverse(float sum) { return 1.0f / std::sqrt(sum / HIDDEN + 1e-6f); }
    void normalize_columns(
        Scratch &s, const BF16 *input, uint64_t weight_offset, float inverse, unsigned first, unsigned end
    ) const {
        using namespace pto;
        constexpr unsigned width = OUTPUT_ROWS_PER_PE;
        constexpr unsigned height = RESIDUAL_LANE_ROWS / width;
        using Narrow = VecTileM16<__bf16, height, width, DYNAMIC, DYNAMIC>;
        using Wide = VecTileM16<float, height, width, DYNAMIC, DYNAMIC>;
        using Input = global_tensor<const __bf16, RowMajor<height, width>>;
        static_assert(2 * Narrow::StorageBytes + 3 * Wide::StorageBytes <= gemv::TILE_BYTES);
        const auto *gamma = weight(weight_offset);
        for (unsigned j = first; j < end;) {
            const unsigned rows = std::max(1u, (end - j) / width), cols = std::min(width, end - j);
            Input src(reinterpret_cast<const __bf16 *>(input + j)), scale(reinterpret_cast<const __bf16 *>(gamma + j));
            global_tensor<__bf16, RowMajor<height, width>> dst(reinterpret_cast<__bf16 *>(s.normalized + j));
            Narrow x(rows, cols), g(rows, cols);
            Wide value(rows, cols), product(rows, cols), weight_value(rows, cols);
            TLOAD(x, src);
            TLOAD(g, scale);
            TCVT(value, x);
            TMULS(product, value, inverse);
            TCVT(x, product);
            TCVT(value, x);
            TCVT(weight_value, g);
            TMUL(product, value, weight_value);
            TCVT(x, product);
            TSTORE(dst, x);
            j += rows * cols;
        }
    }
    void project(
        const BF16 *weights, const BF16 *x, unsigned k, unsigned first, float (&out)[32],
        const float *prepared = nullptr, unsigned prepared_col = 0
    ) const {
        auto &s = scratch(core);
        gemv::project(
            weights, x, k, first, s.gemv_store[pe], PROJECTION_ROUND_STEP,
            [](float x) {
                return fp(bf(x));
            },
            prepared, prepared_col
        );
        std::copy_n(s.gemv_store[pe], 32, out);
    }
    void store_ready(unsigned slot, unsigned value) const {
        __atomic_store_n(sync_ready + slot, value, __ATOMIC_RELEASE);
    }
    using RotaryCoefficients = std::array<BF16, HEAD>;
    RotaryCoefficients rotary_coefficients() const {
        RotaryCoefficients coefficients;
        for (unsigned j = 0; j < HEAD / 2; ++j) {
            const float angle = static_cast<float>(pos) / std::pow(1e6f, 2.0f * j / HEAD);
            coefficients[j] = bf(std::cos(angle));
            coefficients[j + HEAD / 2] = bf(std::sin(angle));
        }
        return coefficients;
    }
    void prepare_rotary(Scratch &s) const {
        static_assert(sizeof(RotaryCoefficients) <= sizeof(Scratch::context_archive));
        const auto coefficients = rotary_coefficients();
        // Context uses the stream archive in resident decode, leaving this scratch available.
        std::memcpy(s.context_archive, coefficients.data(), sizeof(coefficients));
    }
    void prepare_head(Scratch &s, unsigned projection, const BF16 *head) const {
        auto *prepared = s.prepared[projection];
        if (projection < 3) {
            BF16 normalized[HEAD];
            norm(head, weight(projection == 2 ? w.k_norm : w.q_norm), normalized, HEAD, 0, HEAD);
            RotaryCoefficients coefficients;
            if (column_qkv()) std::memcpy(coefficients.data(), s.context_archive, sizeof(coefficients));
            else coefficients = rotary_coefficients();
            for (unsigned j = 0; j < HEAD / 2; ++j) {
                const float cosine = fp(coefficients[j]), sine = fp(coefficients[j + HEAD / 2]);
                const float x = fp(normalized[j]), y = fp(normalized[j + HEAD / 2]);
                prepared[j] = bf(fp(bf(x * cosine)) + fp(bf(-y * sine)));
                prepared[j + HEAD / 2] = bf(fp(bf(y * cosine)) + fp(bf(x * sine)));
            }
        } else {
            std::copy_n(head, HEAD, prepared);
        }
        if (projection >= 2) copy(prepared, kv_row(projection == 3, pos), HEAD * sizeof(BF16));
    }
    void project_qkv_columns(Scratch &s, bool key_prefetched = false) const {
        constexpr unsigned rows = OUTPUT_ROWS_PER_PE, projections = 2;
        static_assert(QKV_CHUNKS * rows * projections <= MAX_VOCAB / PES);
        const unsigned first = qkv_first(rank), end = qkv_end(rank), width = end - first;
        const unsigned low_chunk = first / PROJECTION_ROUND_STEP;
        const unsigned high_chunk = (end + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        const uint64_t offsets[] = {w.q0, w.q1, w.k, w.v};
        const unsigned pair = quarter / projections * projections;
        const unsigned first_row = pe * rows;
        gemv::PairedProjection projection(
            {weight(offsets[pair]) + first_row * width, weight(offsets[pair + 1]) + first_row * width},
            s.normalized + first, width, nullptr
        );
        auto *partials = temporary_partial_sums(s);
        if (!fold_only()) {
            unsigned boundary = 1;
            for (unsigned chunk = low_chunk; chunk < high_chunk; ++chunk) {
                const unsigned col = chunk * PROJECTION_ROUND_STEP - first;
                auto *sum = partials + chunk * rows;
                auto *other = sum + QKV_CHUNKS * rows;
                std::fill_n(sum, rows, 0.f);
                std::fill_n(other, rows, 0.f);
                projection.accumulate(col, std::min(col + PROJECTION_ROUND_STEP, width), boundary, {sum, other});
            }
        }
        if (partial_only()) return;
        const bool finish = first != 0;
        // The other pair's gathered rows are idle on this Core.
        const unsigned carry_pair = pair ^ projections;
        // The existing K prefix is readable while the Q0/Q1 column carry is still in flight.
        if (finish && quarter == 0 && !key_prefetched) prefetch_kv_prefix(s, false);
        for (unsigned p = 0; p < projections; ++p) {
            auto *out = s.gathered[(finish ? pair : carry_pair) + p] + first_row;
            if (!finish) std::fill_n(out, rows, BF16{0});
            else if (ordered()) acquire_carry(out, rows, wire::Qkv + p * PES);
            fold_chunks<1>(out, partials + (p * QKV_CHUNKS + low_chunk) * rows, high_chunk - low_chunk);
            if (ordered() && !finish) push_carry(out, rows * sizeof(BF16), wire::Qkv + p * PES);
        }
        if (!finish) return;
        local();
        if (pe) return;
        for (unsigned p = pair; p < pair + projections; ++p)
            prepare_head(s, p, s.gathered[p]);
    }
    unsigned attention_first() const { return (pos + 1) * pe / PES; }
    unsigned attention_end() const { return (pos + 1) * (pe + 1) / PES; }
    void prefetch_kv_prefix(Scratch &s, bool value) const {
        const unsigned first = attention_first(), end = std::min(attention_end(), pos);
        if (first < end) copy(kv_row(value, first), s.kv_page[pe], (end - first) * HEAD * sizeof(BF16));
    }
    template <typename Consume>
    void attention_rows(Scratch &s, bool value, bool prefetched, Consume consume) const {
        if (!prefetched) prefetch_kv_prefix(s, value);
        const unsigned first = attention_first(), end = attention_end();
        auto &page = s.kv_page[pe];
        for (unsigned row = first; row < std::min(end, pos); ++row)
            consume(row, page[row - first]);
        if (end > pos) {
            const auto *current = GraphCopies && Packed ? s.prepared[2 + unsigned(value)] : kv_row(value, pos);
            copy(current, page[0], HEAD * sizeof(BF16));
            consume(pos, page[0]);
        }
    }
    template <bool TrackMax>
    void scores(Scratch &s, bool prefetched) const {
        constexpr float empty = -std::numeric_limits<float>::infinity();
        std::array<float, 2> peaks{empty, empty};
        attention_rows(s, false, prefetched, [&](unsigned token_index, const BF16 *key) {
            const auto pair = query_dot_pair(s.prepared[0], s.prepared[1], key);
            for (unsigned h = 0; h < pair.size(); ++h) {
                const float score = fp(bf(fp(bf(pair[h])) * (1.f / std::sqrt(128.f))));
                s.scores[h][token_index] = score;
                if constexpr (TrackMax) peaks[h] = std::max(peaks[h], score);
            }
        });
        if constexpr (TrackMax) std::copy(peaks.cbegin(), peaks.cend(), s.score_max[pe]);
    }
    static float score_max(const Scratch &s, unsigned head) {
        float maximum = s.scores[head][0];
        for (unsigned member = 0; member < PES; ++member)
            maximum = std::max(maximum, s.score_max[member][head]);
        return maximum;
    }
    unsigned first_softmax_pe() const { return (layer + group) % PES; }
    unsigned softmax_head() const { return (pe + PES - first_softmax_pe()) % PES; }
    void prepare_softmax(Scratch &s, unsigned head) const {
        const unsigned n = pos + 1;
        const float maximum = score_max(s, head);
        float denominator = 0;
        for (unsigned t = 0; t < n; ++t) {
            const float numerator = std::exp(s.scores[head][t] - maximum);
            s.scores[head][t] = numerator;
            denominator += numerator;
        }
        // Attention retains its head denominators until all PEs finish consuming V.
        s.rms_partial[head] = denominator;
    }
    template <bool CachedExponents>
    void values(Scratch &s, bool prefetched = false) const {
        const unsigned n = pos + 1;
        float maximum[2]{}, denominator[2]{};
        for (unsigned h = 0; h < 2; ++h) {
            if constexpr (CachedExponents) {
                denominator[h] = s.rms_partial[h];
            } else {
                maximum[h] = *std::max_element(s.scores[h], s.scores[h] + n);
                for (unsigned t = 0; t < n; ++t)
                    denominator[h] += std::exp(s.scores[h][t] - maximum[h]);
            }
            std::fill_n(s.weighted[pe][h], HEAD, 0.f);
        }
        auto &weighted = s.weighted[pe];
        attention_rows(s, true, prefetched, [&](unsigned token_index, const BF16 *value) {
            float probability[2];
            for (unsigned h = 0; h < 2; ++h) {
                const float score = s.scores[h][token_index];
                const float numerator = CachedExponents ? score : std::exp(score - maximum[h]);
                probability[h] = fp(bf(numerator / denominator[h]));
            }
            for (unsigned column = 0; column < HEAD; ++column) {
                const float x = fp(value[column]);
                weighted[0][column] += probability[0] * x;
                weighted[1][column] += probability[1] * x;
            }
        });
    }
    void merge(Scratch &s) const {
        for (unsigned h = 0; h < 2; ++h) {
            for (unsigned j = pe * 32; j < (pe + 1) * 32; ++j) {
                float sum = 0;
                for (unsigned p = 0; p < PES; ++p)
                    sum += s.weighted[p][h][j];
                s.context[h * HEAD + j] = bf(sum);
            }
        }
    }
    void attention(Scratch &s, bool key_prefetched = false) const {
        scores<true>(s, key_prefetched);
        local();
        const unsigned head = softmax_head();
        if (head >= 2) prefetch_kv_prefix(s, true);
        else prepare_softmax(s, head);
        local();
        values<true>(s, head >= 2);
        local();
        merge(s);
    }
    unsigned output_index() const {
        if (!column_qkv()) return rank / OUTPUT_RANK_STRIDE;
        for (unsigned index = 0; index < PES * PES; ++index)
            if (OUTPUT_CONTEXT_RANKS[index] == rank) return index;
        return PES * PES;
    }
    static constexpr unsigned CONTEXT_HEAD_COLUMNS = 2 * HEAD;
    static BF16 *output_carry(Scratch &s) { return s.output_column_input + HIDDEN - RESIDUAL_LANE_ROWS; }

    static constexpr unsigned OUTPUT_CARRY_ROWS = RESIDUAL_LANE_ROWS / PES;
    void
    compute_output_chunks(unsigned width, unsigned first, const BF16 *input, float *partials, unsigned batch) const {
        constexpr unsigned rows = OUTPUT_CARRY_ROWS;
        for (unsigned row = 0; row < rows; row += OUTPUT_ROWS_PER_PE) {
            gemv::Projection projection(weight(w.output) + (first + row) * width, input, width, nullptr);
            unsigned boundary = 1;
            for (unsigned remaining = batch; remaining; remaining &= remaining - 1) {
                const unsigned chunk = __builtin_ctz(remaining), col = chunk * PROJECTION_ROUND_STEP;
                auto *sum = partials + chunk * rows + row;
                std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                projection.accumulate(col, std::min(col + PROJECTION_ROUND_STEP, width), boundary, sum);
            }
        }
    }
    void output_column_project(Scratch &s) const {
        constexpr unsigned rows = OUTPUT_CARRY_ROWS;
        static_assert(rows * 2 <= MAX_VOCAB / PES);
        const unsigned index = output_index();
        const unsigned column_group = index / PES, row_lane = index % PES;
        const unsigned col0 = OUTPUT_COLUMN_CUTS[column_group], col1 = OUTPUT_COLUMN_CUTS[column_group + 1];
        const unsigned width = col1 - col0, first = pe * rows;
        const auto *input = s.output_column_input + col0 % CONTEXT_HEAD_COLUMNS;
        auto *partials = temporary_partial_sums(s);
        const unsigned chunks = (width + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        if (!fold_only()) compute_output_chunks(width, first, input, partials, (1u << chunks) - 1);
        if (partial_only()) return;
        auto *carry = output_carry(s) + first;
        if (column_group) {
            if (ordered()) acquire_carry(carry, rows, wire::Output);
        } else std::fill_n(carry, rows, BF16{0});
        fold_chunks<rows / OUTPUT_ROWS_PER_PE>(carry, partials, chunks);

        if (ordered() && link.successor) push_carry(carry, rows * sizeof(BF16), wire::Output);
        if (column_group + 1 == PES) {
            const unsigned out = row_lane * RESIDUAL_LANE_ROWS + first;
            for (unsigned row = 0; row < rows; ++row)
                s.attention_fallback[out + row] = bf(fp(s.hidden[out + row]) + fp(carry[row]));
            if (ordered()) {
                local();
                if (!pe) pack_lane(s, s.attention_fallback, row_lane, wire::Attention);
            }
        }
    }
    unsigned ffn_begin(unsigned c) const {
        const unsigned wide_begin = (layer * 12) % CORES;
        const unsigned wide_cores = std::min(c, wide_begin + 12) - std::min(c, wide_begin);
        return c * 160 + wide_cores * 32;
    }
    unsigned down_column_group() const { return meta.down_position[layer] / PES; }
    unsigned down_row_lane() const { return meta.down_position[layer] % PES; }
    std::pair<unsigned, unsigned> down_local_prefix() const {
        const auto &columns = meta.down_prefixes[layer];
        return {columns[0], columns[1]};
    }
    void compute_down_chunks(
        Scratch &s, unsigned first, unsigned col0, unsigned width, const unsigned *boundaries, unsigned batch,
        float *partials, std::pair<unsigned, unsigned> prefix
    ) const {
        constexpr unsigned rows = RESIDUAL_LANE_ROWS / PES;
        for (unsigned row = 0; row < rows; row += OUTPUT_ROWS_PER_PE) {
            gemv::Projection down(weight(w.down) + (first + row) * width, s.ffn_input + col0, width, boundaries);
            unsigned next_boundary = 1;
            for (unsigned remaining = batch; remaining; remaining &= remaining - 1) {
                const unsigned chunk = __builtin_ctz(remaining), col = chunk * DOWN_ROUND_STEP;
                auto *sum = partials + chunk * rows + row;
                const unsigned end_column = std::min(width, col + DOWN_ROUND_STEP);
                if (prefix.second <= prefix.first || prefix.first < col0 + col || prefix.first >= col0 + end_column) {
                    std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                    down.accumulate(col, end_column, next_boundary, sum);
                    continue;
                }
                if (prefix.first != col0 + col) {
                    // Fold the cached producer's sum at its original position in the FP32 accumulation.
                    std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                    down.accumulate(col, prefix.first - col0, next_boundary, sum);
                    const auto *local = partials + MAX_DOWN_CHUNKS * rows + row;
                    for (unsigned n = 0; n < OUTPUT_ROWS_PER_PE; ++n)
                        sum[n] += local[n];
                }
                const unsigned begin_column = prefix.second - col0;
                if (begin_column < end_column) down.accumulate(begin_column, end_column, next_boundary, sum);
            }
        }
    }
    void down_column_project(Scratch &s) const {
        const unsigned column_group = down_column_group(), row_lane = down_row_lane();
        const auto prefix = down_local_prefix();

        constexpr unsigned rows = RESIDUAL_LANE_ROWS / PES;
        constexpr unsigned max_chunks = MAX_DOWN_CHUNKS;
        static_assert(rows % OUTPUT_ROWS_PER_PE == 0);
        static_assert(PES * rows * (max_chunks + 1) <= MAX_VOCAB);
        const unsigned first = pe * rows;
        const auto *cuts = meta.down_cuts[layer];
        const unsigned col0 = cuts[column_group], col1 = cuts[column_group + 1];
        const unsigned width = col1 - col0;
        const unsigned chunks = (width + DOWN_ROUND_STEP - 1) / DOWN_ROUND_STEP;
        if (!width || chunks > max_chunks) throw std::logic_error("Qwen Down column range is invalid");
        std::array<unsigned, CORES + 1> boundaries;
        unsigned count = 1;
        for (unsigned c = 1; c < CORES; ++c) {
            const unsigned boundary = ffn_begin(c);
            if (col0 < boundary && boundary < col1) boundaries[count++] = boundary - col0;
        }
        boundaries[count] = width;
        auto *partials = temporary_partial_sums(s);
        if (!fold_only()) {
            if (prefix.first < prefix.second) {
                const unsigned local_begin = prefix.first - col0, local_end = prefix.second - col0;
                const unsigned chunk = local_begin % DOWN_ROUND_STEP ? max_chunks : local_begin / DOWN_ROUND_STEP;
                const bool pair_output = gate_partner() != 0;
                const unsigned weight_first = pair_output ? 0 : local_begin;
                // A singleton's original ffn is now an encoded source frame.
                // Read its decoded local prefix just like any remote delivery.
                const auto *input = pair_output     ? s.ffn_input + col0 :
                                    stage.generated ? s.ffn_input + prefix.first :
                                                      s.ffn + (prefix.first - ffn_begin(core));
                for (unsigned row = 0; row < rows; row += OUTPUT_ROWS_PER_PE) {
                    gemv::Projection down(
                        weight(w.down) + (first + row) * width + weight_first, input, width,
                        pair_output ? boundaries.data() : nullptr
                    );
                    auto *sum = partials + chunk * rows + row;
                    std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                    unsigned next_boundary = 1;
                    down.accumulate(local_begin - weight_first, local_end - weight_first, next_boundary, sum);
                }
            }
            compute_down_chunks(s, first, col0, width, boundaries.data(), (1u << chunks) - 1, partials, prefix);
        }
        if (partial_only()) return;
        // A Down core owns a single contiguous 512-row carry in its output-input scratch.
        auto *carry = s.output_input + first;
        if (column_group) {
            if (ordered()) acquire_carry(carry, rows, wire::Down);
        } else std::fill_n(carry, rows, BF16{0});
        fold_chunks<rows / OUTPUT_ROWS_PER_PE>(carry, partials, chunks);

        if (ordered() && link.successor) push_carry(carry, rows * sizeof(BF16), wire::Down);
        if (column_group + 1 == PES) {
            auto *raw = s.hidden_fallback[layer];
            const unsigned out = row_lane * RESIDUAL_LANE_ROWS + first;
            for (unsigned row = 0; row < rows; ++row)
                raw[out + row] = bf(fp(s.after_attention[out + row]) + fp(carry[row]));
            if (ordered()) {
                std::copy_n(raw + out, rows, s.hidden_wire + out);
                local();
                if (!pe) pack_lane(s, s.hidden_wire, row_lane, wire::Hidden);
            }
        }
    }
    float *temporary_partial_sums(Scratch &s) const { return s.logits + pe * (MAX_VOCAB / PES); }
    int gate_partner() const { return meta.gate_partners[layer][core]; }
    unsigned gate_first_block() const { return gate_partner() ? pe : (pe + PES - (core + layer) % PES) % PES; }
    std::pair<unsigned, unsigned> gate_columns() const {
        const int partner = gate_partner();
        return {partner < 0 ? GATE_COLUMN_SPLIT : 0, partner > 0 ? GATE_COLUMN_SPLIT : HIDDEN};
    }
    unsigned gate_neighbour() const {
        const int partner = gate_partner();
        return (partner > 0 ? partner : -partner) - 1;
    }
    void compute_gate_chunks(
        Scratch &s, unsigned col0, unsigned width, unsigned blocks, unsigned chunks, unsigned batch, float *partials
    ) const {
        constexpr unsigned rows = OUTPUT_ROWS_PER_PE;
        for (unsigned block = gate_first_block(); block < blocks; block += PES) {
            gemv::PairedProjection projection(
                {weight(w.gate) + block * rows * width, weight(w.up) + block * rows * width}, s.normalized + col0,
                width, nullptr
            );
            unsigned boundary = 1;
            for (unsigned mask = batch; mask; mask &= mask - 1) {
                const unsigned chunk = __builtin_ctz(mask), col = chunk * PROJECTION_ROUND_STEP;
                auto *sum = partials + (block / PES * 2 * chunks + chunk) * rows;
                auto *up = sum + chunks * rows;
                std::fill_n(sum, rows, 0.f);
                std::fill_n(up, rows, 0.f);
                projection.accumulate(col, std::min(col + PROJECTION_ROUND_STEP, width), boundary, {sum, up});
            }
        }
    }
    static constexpr unsigned GATE_VALUES_PER_BLOCK = 2 * OUTPUT_ROWS_PER_PE;
    static unsigned gate_pe_values(unsigned blocks, unsigned member) {
        return ((blocks + PES - 1 - member) / PES) * GATE_VALUES_PER_BLOCK;
    }
    static unsigned gate_pe_offset(unsigned blocks, unsigned member) {
        return (blocks / PES * member + std::min(blocks % PES, member)) * GATE_VALUES_PER_BLOCK;
    }
    void gate_up_columns(Scratch &s) const {
        constexpr unsigned rows = OUTPUT_ROWS_PER_PE;
        constexpr unsigned max_width = std::max(GATE_COLUMN_SPLIT, HIDDEN - GATE_COLUMN_SPLIT);
        constexpr unsigned max_chunks = (max_width + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        constexpr unsigned max_blocks = GATE_PAIR_ROWS / rows;
        static_assert(PES * 2 * max_chunks * ((max_blocks + PES - 1) / PES) * rows <= MAX_VOCAB);
        static_assert(2 * QKV_CHUNKS * ((MAX_FFN / rows + PES - 1) / PES) * rows <= MAX_VOCAB / PES);
        const bool paired = gate_partner() != 0;
        const unsigned other = paired ? gate_neighbour() : core;
        const unsigned low_core = std::min(core, other), high_core = std::max(core, other);
        const unsigned blocks = (ffn_begin(high_core + 1) - ffn_begin(low_core)) / rows;
        const auto [col0, col1] = gate_columns();
        const unsigned width = col1 - col0;
        const unsigned chunks = (width + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        auto *partials = temporary_partial_sums(s);
        if (!fold_only()) compute_gate_chunks(s, col0, width, blocks, chunks, (1u << chunks) - 1, partials);
        if (partial_only()) return;
        const unsigned start = gate_first_block();
        auto *lane_carry = s.gate_carry + gate_pe_offset(blocks, start);
        if (col0 && ordered()) acquire_carry(lane_carry, gate_pe_values(blocks, pe), wire::Gate);
        unsigned count = 0;
        for (unsigned block = start; block < blocks; block += PES) {
            BF16 *carry = lane_carry + count * 2 * rows;
            if (!col0) std::fill_n(carry, 2 * rows, BF16{0});
            fold_chunks<2>(carry, partials + count * 2 * chunks * rows, chunks, rows, chunks * rows);
            if (col1 == HIDDEN) {
                BF16 out[rows];
                for (unsigned row = 0; row < rows; ++row) {
                    const float gate = fp(carry[row]), up = fp(carry[rows + row]);
                    out[row] = bf(fp(bf(gate / (1.f + std::exp(-gate)))) * up);
                }
                if (paired) std::memcpy(s.gate_wire + block * rows * sizeof(BF16), out, rows * sizeof(BF16));
                else std::copy_n(out, rows, s.ffn + block * rows);
            }
            ++count;
        }
        s.ffn_tiles[layer][pe] = count;
        if (ordered() && col1 < HIDDEN) push_carry(lane_carry, gate_pe_values(blocks, pe) * sizeof(BF16), wire::Gate);
    }
    void store_vocab_logit(Scratch &s, unsigned index, float rounded, Scratch::Candidate &best) const {
        const BF16 bits = bf(rounded);
        // The FP32 projection workspace has retired once all PEs publish their normalized lanes.
        auto *output = reinterpret_cast<uint8_t *>(s.logits);
        std::memcpy(output + index * sizeof(bits), &bits, sizeof(bits));
        const Scratch::Candidate match{fp(bits), static_cast<int32_t>(meta.vocab_first + index)};
        if (better(match, best)) best = match;
    }
    void vocab(Scratch &s) const {
        Scratch::Candidate best{-std::numeric_limits<float>::infinity(), INT32_MAX};
        for (unsigned first = pe * 32; first < meta.vocab_count; first += PES * 32) {
            float out[32];
            project(weight(meta.vocab_offset), s.normalized, HIDDEN, first, out);
            for (unsigned j = 0; j < 32; ++j)
                store_vocab_logit(s, first + j, out[j], best);
        }
        s.candidate[pe] = best;
    }
    void local_best(Scratch &s) const {
        auto best = s.candidate[0];
        for (unsigned p = 1; p < PES; ++p)
            if (better(s.candidate[p], best)) best = s.candidate[p];
        s.best = best;
    }
    void pack_frame(void *data, unsigned bytes, unsigned record) const {
        store_ready(wire::slot(core, record), wire::pack(data, bytes));
    }
    // The producer publishes the encoded length before the synchronous store.
    // A receiver first observes a local arrival for this exact packet, then
    // consumes all bytes even when the transport completes it in fragments.
    static unsigned length_slot(unsigned owner, unsigned slot) {
        constexpr unsigned slots = 64 + 2 * PES;
        static_assert(slots * CORES <= READY_WORDS);
        return owner * slots + slot;
    }
    void send(const Packet &packet) const {
        const auto [peer, src, dst, bytes, frame, slot] = packet;
        const unsigned length =
            frame ? __atomic_load_n(sync_ready + wire::slot(core, frame - 1), __ATOMIC_ACQUIRE) : bytes;
        if (!length || length > bytes) throw std::logic_error("Invalid Qwen frame length");
        if (frame) store_ready(length_slot(peer, slot), length);
        auto *arrival = scratch(peer).arrivals + slot;
        if (peer == core) {
            if (dst != src) std::memmove(base(core) + dst, base(core) + src, length);
            __atomic_store_n(arrival, length, __ATOMIC_RELEASE);
        } else {
            wse::tstore_bytes(
                args, meta.local_base[peer] + dst, meta.local_base[core] + src, length,
                reinterpret_cast<uint64_t>(arrival)
            );
        }
    }
    void await(unsigned slot, unsigned dst, unsigned bytes, bool packed) const {
        auto *counter = scratch(core).arrivals + slot;
        auto wait = [&](unsigned length) {
            auto sub = wse::dma_subscribe(args, reinterpret_cast<uint64_t>(counter), length);
            wse::dma_wait_notify(args, sub.with_group_timeout());
        };
        if (packed) {
            wait(1);
            const unsigned length = __atomic_load_n(sync_ready + length_slot(core, slot), __ATOMIC_ACQUIRE);
            if (!length || length > bytes) throw std::logic_error("Invalid Qwen packet length");
            wait(length);
            wire::unpack(base(core) + dst, bytes, length);
        } else wait(bytes);
        __atomic_store_n(counter, 0u, __ATOMIC_RELEASE);
    }
    void receive(const Packet &packet) const { await(packet.slot, packet.dst, packet.bytes, packet.frame != 0); }
    unsigned carry_slot(unsigned record) const { return 64 + pe + (record == wire::Qkv + PES ? PES : 0); }
    void acquire_carry(BF16 *dst, unsigned count, unsigned record) const {
        if (GraphCopies && Packed) return;
        await(carry_slot(record), reinterpret_cast<uint64_t>(dst) - meta.local_base[core], count * sizeof(BF16), true);
    }
    unsigned carry_offset(const void *data, unsigned bytes, uint64_t start, uint64_t extent) const {
        const auto src = reinterpret_cast<uint64_t>(data) - meta.local_base[core];
        if (bytes > extent || src < start || src - start > extent - bytes)
            throw std::logic_error("Qwen carry outside its ordered stripe");
        return src - start;
    }
    void push_carry(void *data, unsigned bytes, unsigned record) const {
        if (!link.successor || (GraphCopies && Packed && !carry_output)) throw std::logic_error("missing carry output");
        if (carry_output && stage.lowering == ddf::Lowering::Stream) return;  // Already sent from the Tile.
        const auto offset = carry_offset(data, bytes, link.src, link.bytes);
        if (carry_output) {
            if (stage.lowering == ddf::Lowering::Fused) local();
            wse::tstore_copy(args, *carry_output, reinterpret_cast<uint64_t>(data), bytes, offset);
        } else {
            pack_frame(data, bytes, record + pe);
            send(
                {link.successor - 1, link.src + offset, link.dst + offset, bytes, record + pe + 1, carry_slot(record)}
            );
        }
    }
    void pack_lane(Scratch &s, BF16 *data, unsigned lane, unsigned role) const {
        const auto *rows = data + lane * RESIDUAL_LANE_ROWS;
        s.rms_values[layer][role == wire::Attention][lane] = dot(rows, rows, RESIDUAL_LANE_ROWS);
        if (GraphCopies) return;
        for (unsigned i = 0; i < EMBED_RECORDS; ++i) {
            const unsigned first = EMBED_CUTS[i];
            if (first / RESIDUAL_LANE_ROWS == lane)
                pack_frame(data + first, (EMBED_CUTS[i + 1] - first) * sizeof(BF16), role + i);
        }
    }
    // Each source can straddle a consumer K boundary. Encode each intersection
    // once for all replicas. No other Core is involved in this local rendezvous.
    void pack_columns(void *data, unsigned first, unsigned end, const unsigned *cuts, unsigned role) const {
        if (GraphCopies) return;
        local();
        const unsigned low = std::max(first, cuts[pe]);
        const unsigned high = std::min(end, cuts[pe + 1]);
        if (low < high)
            pack_frame(
                static_cast<uint8_t *>(data) + (low - first) * sizeof(BF16), (high - low) * sizeof(BF16), role + pe
            );
    }
    void split_norm(Scratch &s, const BF16 *input, uint64_t gamma) const {
        unsigned first = pe * RESIDUAL_LANE_ROWS, end = first + RESIDUAL_LANE_ROWS;
        if (!stage.generated) {
            s.rms_partial[pe] = local_rms_partial(input);
            local();
        } else if (phase != VOCAB) {
            const auto columns = phase == QKV ? std::make_pair(qkv_first(rank), qkv_end(rank)) : gate_columns();
            // Divide only the requested K range across all four PEs.
            const auto blocks = (columns.second - columns.first + OUTPUT_ROWS_PER_PE - 1) / OUTPUT_ROWS_PER_PE;
            first = columns.first + (pe * blocks / PES) * OUTPUT_ROWS_PER_PE;
            end = std::min(columns.second, columns.first + ((pe + 1) * blocks / PES) * OUTPUT_ROWS_PER_PE);
        }
        float sum = 0;
        for (float partial : s.rms_partial)
            sum += partial;
        normalize_columns(s, input, gamma, rms_inverse(sum), first, end);
        local();
    }
    void dispatch_split() const {
        auto &s = scratch(core);
        switch (phase) {
        case EMBED: {
            const unsigned lane = pe * RESIDUAL_LANE_ROWS;
            std::copy_n(
                weight(meta.vocab_offset) + (token - meta.vocab_first) * HIDDEN + lane, RESIDUAL_LANE_ROWS,
                (stage.generated ? s.hidden_wire : s.hidden) + lane
            );
            if (stage.generated) pack_lane(s, s.hidden_wire, pe, wire::Embedding);
            break;
        }
        case QKV:
            if (!fold_only()) {
                if (column_qkv() && !pe) prepare_rotary(s);
                split_norm(s, s.hidden, w.pre_norm);
            }
            project_qkv_columns(s);
            break;
        case ATTENTION:
            attention(s, true);
            if (stage.generated)
                pack_columns(s.context, group * 2 * HEAD, (group + 1) * 2 * HEAD, OUTPUT_COLUMN_CUTS, wire::Context);
            break;
        case OUTPUT_PROJECTION:
            output_column_project(s);
            break;
        case GATE_UP:
            if (!fold_only()) split_norm(s, s.after_attention, w.post_norm);
            gate_up_columns(s);
            if (stage.generated && ordered() && gate_partner() <= 0) {
                const unsigned peer = gate_partner() ? gate_neighbour() : core;
                void *data = gate_partner() ? static_cast<void *>(s.gate_wire) : static_cast<void *>(s.ffn);
                pack_columns(
                    data, ffn_begin(std::min(peer, core)), ffn_begin(std::max(peer, core) + 1), meta.down_cuts[layer],
                    wire::Ffn
                );
            }
            break;
        case DOWN:
            down_column_project(s);
            break;
        case VOCAB:
            split_norm(s, s.hidden, meta.final_norm);
            vocab(s);
            break;
        case LOCAL_BEST:
            local_best(s);
            break;
        case GREEDY: {
            static_assert(sizeof(Scratch::Candidate) == 8);
            for (unsigned c = 0; c < CORES; ++c) {
                Scratch::Candidate candidate;
                std::memcpy(
                    &candidate, reinterpret_cast<const uint8_t *>(s.output_input) + c * sizeof(candidate),
                    sizeof(candidate)
                );
                if (better(candidate, s.best)) s.best = candidate;
            }
            break;
        }
        default:
            throw std::logic_error("unknown Qwen compute phase");
        }
    }
};
inline Run make_run(int64_t *args, const int64_t *scalars) {
    auto &m = *reinterpret_cast<const Metadata *>(scalars[1]);
    const unsigned layer = scalars[2], core = get_core_id(args), pe = get_pe_id(args);
    const unsigned root = (4 * layer + layer % 4) % CORES, rank = (core + CORES - root) % CORES;
    auto sync = get_kernel_sync_region(args);
    const uint64_t ready = sync.at(SYNC_READY_OFFSET, SYNC_BYTES - SYNC_READY_OFFSET, alignof(uint32_t));
    return {
        m,
        reinterpret_cast<BF16 *>(scalars[0]),
        reinterpret_cast<uint32_t *>(ready),
        layer,
        static_cast<unsigned>(scalars[3]),
        static_cast<unsigned>(scalars[4]),
        static_cast<unsigned>(scalars[5]),
        core,
        pe,
        m.layers[layer],
        rank,
        rank / 4,
        rank % 4,
        args
    };
}
}  // namespace
}  // namespace qwen
