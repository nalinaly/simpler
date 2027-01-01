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
#include "wse/pe_identity.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace wse::activity {
// One record per arithmetic call or synchronous remote TSTORE. Match to
// the PE swimlane by (Core, PE, monotonic time) after the dispatch.
struct Event {
    uint64_t begin, end, cpu;
    uint32_t bytes;
    int16_t target;  // negative for vector (-1) and matrix (-2) arithmetic
    uint8_t core, pe;
};
static_assert(sizeof(Event) == 32);

struct Buffer {
    const Invocation &context;
    std::vector<Event> events;
    bool nested{};
};
inline thread_local Buffer *current{};

class Capture {
    Buffer buffer;

public:
    explicit Capture(const Invocation &ctx) :
        buffer{ctx, {}} {
        current = &buffer;
    }
    ~Capture() { current = nullptr; }
    void flush() const {
        if (buffer.events.empty()) return;
        const auto *dir = std::getenv("SIMPLER_WSE_ACTIVITY_DIR");
        if (!dir) throw std::runtime_error("missing WSE activity directory");
        const auto path = std::string(dir) + "/" + std::to_string(buffer.context.core) + "." +
                          std::to_string(buffer.context.pe) + ".bin";
        auto *fp = std::fopen(path.c_str(), "ab");
        if (!fp) throw std::runtime_error("cannot open WSE activity file");
        const auto n = std::fwrite(buffer.events.data(), sizeof(Event), buffer.events.size(), fp);
        if (std::fclose(fp) || n != buffer.events.size()) throw std::runtime_error("cannot write WSE activity file");
    }
};

inline uint64_t time_ns(clockid_t id) {
    timespec value{};
    clock_gettime(id, &value);
    return uint64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
}

class Span {
    Event *record{};
    void begin(int target, uint32_t bytes) {
        const auto &ctx = current->context;
        current->nested = true;
        record = &current->events.emplace_back();
        record->target = target;
        record->core = ctx.core;
        record->pe = ctx.pe;
        record->bytes = bytes;
        record->cpu = time_ns(CLOCK_THREAD_CPUTIME_ID);
        record->begin = time_ns(CLOCK_MONOTONIC);
    }

public:
    Span() = default;
    Span(const Span &) = delete;
    explicit Span(std::string_view name) {
        // Data movement and rendezvous never count as arithmetic.
        if (name == "copy" || name == "moveShared" || name == "sharedExtract" || name == "gather" || name == "scatter")
            return;
        if (current && !current->nested) begin(name == "matrix" ? -2 : -1, 0);
    }
    void store(uintptr_t address, uint32_t bytes) {
        if (!current || current->nested) return;
        const auto &ctx = current->context;
        if (address < ctx.first || address >= ctx.end) return;
        const auto &local = ctx.regions[ctx.core];
        if (address >= local.base && address < local.runtime_base) return;
        for (uint32_t i = 0; i < ctx.count; ++i) {
            const auto &region = ctx.regions[i];
            if (address >= region.base && address < region.runtime_base) return begin(i, bytes);
        }
    }
    ~Span() {
        if (!record) return;
        record->end = time_ns(CLOCK_MONOTONIC);
        record->cpu = time_ns(CLOCK_THREAD_CPUTIME_ID) - record->cpu;
        current->nested = false;
    }
};
}  // namespace wse::activity
