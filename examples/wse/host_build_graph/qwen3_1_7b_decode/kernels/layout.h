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

#include <cstdint>
#include <type_traits>

namespace qwen {
constexpr unsigned CORES = 36;
constexpr unsigned PES = 4;
constexpr unsigned LAYERS = 28;
constexpr unsigned HIDDEN = 2048;
constexpr unsigned HEAD = 128;
constexpr unsigned CONTEXT = 512;
constexpr unsigned KV_PAGE_ROWS = (CONTEXT + PES - 1) / PES;
constexpr unsigned MAX_FFN = 192;
constexpr unsigned INTERMEDIATE = 6144;
constexpr unsigned MAX_VOCAB = 4224;
constexpr unsigned SYNC_READY_OFFSET = 0;
// Per-destination lengths use a separate range from each sender's source records.
constexpr unsigned READY_WORDS = CORES * (64 + 2 * PES);
constexpr unsigned WIRE_WORDS_PER_CORE = 48;
constexpr unsigned SYNC_BYTES = SYNC_READY_OFFSET + (READY_WORDS + CORES * WIRE_WORDS_PER_CORE) * sizeof(uint32_t);
constexpr unsigned METADATA_BYTES = 8192;
constexpr uint64_t SCRATCH_OFFSET = 96ULL << 20;
constexpr unsigned QKV_CORES = 32;
constexpr unsigned KV_HEADS = QKV_CORES / PES;
constexpr unsigned EMBED_RECORDS = PES + 1;
constexpr unsigned OUTPUT_ROWS_PER_PE = 32;
constexpr unsigned OUTPUT_ROWS_PER_CORE = PES * OUTPUT_ROWS_PER_PE;
constexpr unsigned OUTPUT_RANK_STRIDE = QKV_CORES / (HIDDEN / OUTPUT_ROWS_PER_CORE);
constexpr unsigned ARCHIVE_BYTES_PER_BLOCK = 49;
constexpr unsigned CONTEXT_ARCHIVE_BYTES_PER_BLOCK = 53;
constexpr unsigned FFN_ARCHIVE_BYTES_PER_BLOCK = 53;
constexpr unsigned HIDDEN_ARCHIVE_RANK = 5;
constexpr unsigned RESIDUAL_LANE_ROWS = HIDDEN / PES;
constexpr unsigned PROJECTION_CORES_PER_LANE = HIDDEN / PES / OUTPUT_ROWS_PER_CORE;
constexpr unsigned FFN_COLLECTOR_WIDTH = CORES / PES;
constexpr unsigned PROJECTION_ROUND_STEP = 296;
constexpr unsigned GATE_COLUMN_SPLIT = 3 * PROJECTION_ROUND_STEP;
constexpr unsigned GATE_PAIR_ROWS = 2 * MAX_FFN;
constexpr unsigned GATE_MAX_PE_VALUES = 2 * GATE_PAIR_ROWS / PES;
constexpr unsigned FFN_SPILL_BYTES = GATE_PAIR_ROWS / OUTPUT_ROWS_PER_PE * (1 + 2 * OUTPUT_ROWS_PER_PE);

constexpr unsigned QKV_COLUMN_SPLIT = 3 * PROJECTION_ROUND_STEP;
constexpr unsigned OUTPUT_TAIL_LANE = QKV_COLUMN_SPLIT / RESIDUAL_LANE_ROWS;
constexpr unsigned OUTPUT_TAIL_ROWS = (OUTPUT_TAIL_LANE + 1) * RESIDUAL_LANE_ROWS - QKV_COLUMN_SPLIT;
constexpr unsigned OUTPUT_COLUMN_CUTS[] = {0, 592, 1184, 1776, HIDDEN};
constexpr unsigned DOWN_ROUND_STEP = 324;
constexpr unsigned CANDIDATE_ID_BITS = 18;
constexpr unsigned CANDIDATE_BYTES = (16 + CANDIDATE_ID_BITS + 7) / 8;
constexpr unsigned VOCAB_SIZE = 151936;
static_assert(VOCAB_SIZE < (1u << CANDIDATE_ID_BITS) - 1);

constexpr unsigned OUTPUT_CONTEXT_RANKS[] = {0, 2, 4, 6, 8, 10, 12, 16, 14, 24, 20, 22, 25, 27, 28, 30};

constexpr unsigned EMBED_CUTS[EMBED_RECORDS + 1] = {
    0, RESIDUAL_LANE_ROWS, QKV_COLUMN_SPLIT, 2 * RESIDUAL_LANE_ROWS, 3 * RESIDUAL_LANE_ROWS, HIDDEN
};

enum Phase : uint32_t { EMBED, QKV, ATTENTION, O_FFN_DOWN, VOCAB, LOCAL_BEST, GREEDY, PHASE_COUNT };
constexpr unsigned OUTPUT_PROJECTION = 1000;
constexpr unsigned GATE_UP = 1001;
constexpr unsigned DOWN = 1002;
constexpr unsigned HIDDEN_GATHER = 1003, RESIDUAL_GATHER = 1004, CONTEXT_GATHER = 1005, FFN_GATHER = 1006,
                   VOCAB_GATHER = 1007;
constexpr unsigned MAX_DOWN_CHUNKS = 5;
constexpr unsigned QKV_CHUNKS = (HIDDEN + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;

// All offsets are bytes relative to the owning Core's local window.
struct LayerWeights {
    uint64_t pre_norm, post_norm, q0, q1, k, v, output, q_norm, k_norm, gate, up, down, ffn_width;
};

struct Metadata {
    uint64_t local_base[CORES];
    uint64_t vocab_offset, vocab_first, vocab_count, final_norm;
    LayerWeights layers[LAYERS];
    uint64_t initial_layer;
    uint32_t down_cuts[LAYERS][PES + 1];
    int8_t gate_partners[LAYERS][CORES];
    uint8_t ffn_collectors[LAYERS][PES];
    uint8_t down_ranks[LAYERS][PES][PES];
    uint8_t down_position[LAYERS];
    uint8_t ffn_first_shards[LAYERS][PES];
    uint16_t down_prefixes[LAYERS][2];
};
static_assert(sizeof(Metadata) <= METADATA_BYTES);

using BF16 = uint16_t;

// Fields persist through their final consumer. PE-private KV pages occupy disjoint slots.
struct alignas(64) Scratch {
    BF16 hidden[HIDDEN], normalized[HIDDEN], after_attention[HIDDEN];
    BF16 qkv_fragment[4][32], gathered[4][HEAD], prepared[4][HEAD], context[2 * HEAD];
    BF16 output_input[HIDDEN], output_shard[OUTPUT_ROWS_PER_CORE];
    BF16 ffn[MAX_FFN], ffn_input[INTERMEDIATE];
    float scores[2][CONTEXT], weighted[PES][2][HEAD];
    BF16 kv_page[PES][KV_PAGE_ROWS][HEAD];
    float logits[MAX_VOCAB];
    struct Candidate {
        float score;
        int32_t id;
    } candidate[PES], best;
    float rms_partial[PES];
    alignas(64) float gemv_store[PES][32];
    uint32_t ffn_tiles[LAYERS][PES];
    struct alignas(64) Panel {
        BF16 weights[32][128];
        BF16 input[128][16];
    } panel[PES][2];
    uint8_t hidden_packet[PES][FFN_COLLECTOR_WIDTH * MAX_FFN / OUTPUT_ROWS_PER_PE * FFN_ARCHIVE_BYTES_PER_BLOCK];
    uint8_t ffn_archive[INTERMEDIATE / OUTPUT_ROWS_PER_PE][FFN_ARCHIVE_BYTES_PER_BLOCK];
    uint8_t context_archive[2 * HEAD / OUTPUT_ROWS_PER_PE][CONTEXT_ARCHIVE_BYTES_PER_BLOCK];
    uint8_t attention_archive[HIDDEN / OUTPUT_ROWS_PER_PE][ARCHIVE_BYTES_PER_BLOCK];
    BF16 attention_fallback[HIDDEN];
    uint8_t hidden_archive[LAYERS][HIDDEN / OUTPUT_ROWS_PER_PE][ARCHIVE_BYTES_PER_BLOCK];
    BF16 hidden_fallback[LAYERS][HIDDEN];
    uint8_t output_packet[PES][ARCHIVE_BYTES_PER_BLOCK];
    uint8_t best_packet[CANDIDATE_BYTES];
    BF16 gate_carry[2 * GATE_PAIR_ROWS];
    uint8_t gate_records[GATE_PAIR_ROWS / OUTPUT_ROWS_PER_PE][2 + 2 * OUTPUT_ROWS_PER_PE];
    uint8_t gate_wire[2 * GATE_PAIR_ROWS * sizeof(BF16)];
    uint16_t gate_lengths[PES];
    BF16 output_column_input[HIDDEN];
    // Each layer keeps its producer's packed slice live until all Down PEs have read it.
    uint8_t ffn_spill[LAYERS][FFN_SPILL_BYTES];
    uint8_t output_tail_packet[(RESIDUAL_LANE_ROWS / 2 + OUTPUT_TAIL_ROWS) * sizeof(BF16)];
    float score_max[PES][2];
    float rms_values[LAYERS][2][PES];
    // Reused after all QKV inputs retire. Keep each layer's BF16 readback intact.
    BF16 hidden_wire[HIDDEN];
    // One byte counter per delivery, plus two independent QKV carries per PE.
    uint32_t arrivals[64 + 2 * PES];
};
static_assert(std::is_standard_layout_v<Scratch>);
static_assert(SCRATCH_OFFSET + sizeof(Scratch) < (100ULL << 20) - (256ULL << 10));
}  // namespace qwen
