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

#include "stage.h"
#include <stdexcept>
#include <vector>

namespace ddf {
inline void check(bool condition, const char *reason) {
    if (!condition) throw std::invalid_argument(reason);
}

enum class Form { Local, Shard, Replica, Partial, Indexed };

inline Operation conversion(Form from, Form to) {
    if (from == Form::Partial) {
        if (to == Form::Replica) return Operation::AllReduce;
        if (to == Form::Shard) return Operation::ReduceScatter;
        if (to == Form::Local) return Operation::Reduce;
        throw std::invalid_argument("partial needs a reduction");
    }
    check(to != Form::Partial, "copy cannot produce a partial sum");
    if (from == Form::Indexed || to == Form::Indexed) return Operation::Exchange;
    if (from == Form::Shard && to == Form::Replica) return Operation::AllGather;
    if (from == Form::Shard && to == Form::Local) return Operation::Gather;
    if (from == Form::Local && to == Form::Replica) return Operation::Broadcast;
    if (from == Form::Local && to == Form::Shard) return Operation::Scatter;
    if (from == Form::Shard && to == Form::Shard) return Operation::Exchange;
    return Operation::Copy;
}

// Each step is submitted as its own HBG Task. The same registered binary can
// implement different local entry points, selected by the immutable phase.
class Program {
    Mode mode_;
    std::vector<Stage> stages_;

public:
    explicit Program(Mode mode) :
        mode_(mode) {
        check(mode == Mode::Explicit || mode == Mode::Distributed, "missing split program policy");
    }
    void compute(uint16_t phase) { stages_.push_back({phase, Operation::Compute, mode_ == Mode::Distributed}); }
    void communicate(uint16_t phase, Operation op) {
        check(mode_ == Mode::Explicit && op > Operation::Compute, "invalid explicit transfer");
        stages_.push_back({phase, op, false});
    }
    void require(uint16_t phase, Form from, Form to) {
        check(mode_ == Mode::Distributed, "layout conversion requires a distribution");
        stages_.push_back({phase, conversion(from, to), true});
    }
    const auto &stages() const { return stages_; }
    // Lower only after verifying the complete sequence of layout changes.
    // Full fusion uses the kernel's original entry point. Streaming requires
    // an operator that publishes individual lanes inside its reduction.
    Program lower(Lowering policy, bool lane_reduction = false) const {
        if (policy == Lowering::Split) return *this;
        check(mode_ == Mode::Distributed && !stages_.empty(), "missing layout program");
        Program result(mode_);
        if (policy == Lowering::Fused) {
            result.stages_.push_back({1, Operation::Compute, true, policy});
            return result;
        }
        check(policy == Lowering::Stream, "unknown lowering");
        for (const auto &s : stages_) {
            if (lane_reduction && !result.stages_.empty() && result.stages_.back().op == Operation::Compute &&
                result.stages_.back().phase + 1 == s.phase &&
                (s.op == Operation::Reduce || s.op == Operation::ReduceScatter || s.op == Operation::AllReduce)) {
                auto &producer = result.stages_.back();
                producer.op = s.op;
                producer.lowering = Lowering::Stream;
            } else result.stages_.push_back(s);
        }
        return result;
    }
    // A kernel family may share entry IDs even when a particular variant
    // omits a conversion. Bind emitted steps to that fixed kernel ABI.
    void bind_phase(size_t step, uint16_t phase) {
        check(phase, "invalid stage entry point");
        stages_.at(step).phase = phase;
    }
};

// A compute stage declares its operand and result forms. A change of
// form inserts a separate communication stage before the consumer.
// The registered operator implements the resulting collective on its
// physical peer table. Consecutive compatible forms need no transfer.
class LayoutFlow {
    Program &plan_;
    Form current_;
    uint16_t next() const { return static_cast<uint16_t>(plan_.stages().size() + 1); }

public:
    LayoutFlow(Program &plan, Form input) :
        plan_(plan),
        current_(input) {}
    LayoutFlow &materialize(Form required) {
        if (current_ != required) {
            plan_.require(next(), current_, required);
            current_ = required;
        }
        return *this;
    }
    LayoutFlow &compute(Form input, Form output) {
        check(input != Form::Partial, "unreduced input to local stage");
        materialize(input);
        plan_.compute(next());
        current_ = output;
        return *this;
    }
    void finish(Form output) {
        check(output != Form::Partial, "unresolved reduction");
        materialize(output);
    }
};
}  // namespace ddf
