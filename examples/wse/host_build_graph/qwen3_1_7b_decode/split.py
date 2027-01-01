# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit DDF and layout-driven Qwen decode. Addresses are relative to the bound SRAM roots."""

from collections import defaultdict
from dataclasses import dataclass

from simpler.wse.distensor import DistTensor, Movement, Shard, redistribute

from .deployment import CORES, HEAD, HIDDEN, LAYERS, SCRATCH_OFFSET, Scratch, root_core
from .gate_projection import GATE_COLUMN_SPLIT, PES, ffn_row_bounds, gate_columns
from .output_projection import (
    EMBEDDING_RECORD_CUTS,
    OUTPUT_COLUMN_CUTS,
    QKV_COLUMN_CUTS,
    output_compute_ranks,
    qkv_columns,
)

# Same numeric phases as layout.h. Each physical transfer is issued by its producer.
PHASE = {
    "EMBED": 0,
    "QKV": 1,
    "ATTENTION": 2,
    "VOCAB": 4,
    "LOCAL_BEST": 5,
    "GREEDY": 6,
    "OUTPUT_PROJECTION": 1000,
    "GATE_UP": 1001,
    "DOWN": 1002,
    "HIDDEN_GATHER": 1003,
    "RESIDUAL_GATHER": 1004,
    "CONTEXT_GATHER": 1005,
    "FFN_GATHER": 1006,
    "VOCAB_GATHER": 1007,
}


@dataclass(frozen=True)
class Region:
    core: int
    offset: int
    begin: int
    end: int
    value: int = 0

    def as_shard(self):
        return Shard(self.core, self.offset, ((self.begin, self.end),), self.end - self.begin)


class Explicit:
    """A model-written gather of ordered slices into each receiver."""

    @staticmethod
    def routes(name, parts, readers, replicas):
        for dst in readers:
            for src in parts:
                first = max(src.begin, dst.begin)
                end = min(src.end, dst.end)
                if first < end:
                    yield Movement(
                        src.core, dst.core, src.offset + first - src.begin, dst.offset + first - dst.begin, end - first
                    )


class Distributed:
    """Declare a producer layout and the views required by consumers."""

    @staticmethod
    def routes(name, parts, readers, replicas):
        x = DistTensor(name, (max(s.end for s in parts),), "uint8")
        source = x.bind(s.as_shard() for s in parts)
        target = x.bind((d.as_shard() for d in readers), replicas=replicas)
        return redistribute(source, target)


def carry_groups(owners, links):
    """Group independent Blocks with identical carry input and output signatures."""
    previous = {link[0] - 1: c for c, link in links.items()}
    if len(previous) != len(links) or not (previous.keys() | links.keys()) <= set(owners):
        raise ValueError("invalid Qwen ordered carry placement")
    groups = defaultdict(list)
    for core in owners:
        depth, start = 0, core
        while start in previous:
            start = previous[start]
            depth += 1
            if depth >= len(owners):
                raise ValueError("cyclic Qwen carry")
        groups[depth, core in links].append(core)
    return [groups[k] for k in sorted(groups)]


class Decode:
    def __init__(self, meta, policy, *, lowering=None, embedding_dep=None):
        if policy not in ("incore", "task", "distensor"):
            raise ValueError("Qwen decode requires incore, task or distensor")
        self.meta = meta
        self.generated = policy == "distensor"
        self.incore = policy == "incore"
        self.packed = self.generated or self.incore
        self.debug = False
        if lowering is not None and (not self.generated or lowering not in ("split", "fused", "stream")):
            raise ValueError("select split, fused or stream with distensor")
        self.lowering = (lowering or "stream") if self.generated else None
        # Choose physical fusion only after the frontend has described its
        # dataflow. Split retains a separate embedding transfer and gathers.
        self.fuse_delivery = self.incore
        self.embedding_dep = embedding_dep or ("ddf" if self.lowering == "split" else "data-driven")
        self.backend = Distributed if self.generated else Explicit
        self.links = {}
        self.plan = []
        self.tasks = []
        self.blocks = []
        self.inputs = []
        self.moves = []
        self.layer = 0

    def submit(self, name, dependencies, packets=None, *, operation="Compute", execution="split", **extra):
        if not dependencies:
            raise ValueError(f"no owners of {name}")
        index = len(self.tasks)
        phase = PHASE.get(name, 3) if packets is not None else PHASE[name]
        self.plan.append(
            dict(
                task_id=index,
                layer=self.layer,
                stage=phase,
                name=name,
                operation=operation,
                execution=execution,
                **extra,
            )
        )
        start = len(self.blocks)
        outputs = {}
        for owner, values in dependencies.items():
            deps = sorted(set(values))
            copies = packets[owner] if packets else []
            key = len(self.blocks) + 1
            self.blocks.append((owner, key, len(self.inputs), len(deps), len(self.moves), len(copies)))
            self.inputs.extend(deps)
            self.moves.extend(copies)
            outputs[owner] = key
        self.tasks.append((self.layer, phase, start, len(self.blocks) - start, execution, operation))
        return outputs

    def deliver(self, name, *requirements, **extra):
        deps = {}
        packets = {}
        for parts, readers, replicas in requirements:
            writers = {s.core: s.value for s in parts}
            if len(writers) != len(parts):
                raise ValueError("duplicate Qwen value owner")
            for op in self.backend.routes(name, parts, readers, replicas):
                deps.setdefault(op.target, []).append(writers[op.source])
                packets.setdefault(op.target, []).append((op.source, op.src, op.dst, op.nbytes))
        operation = "AllGather" if any(r > 1 for _, _, r in requirements) else "Gather"
        if all(len(parts) == 1 for parts, _, _ in requirements):
            operation = "Copy"
        return self.submit(name, deps, packets, operation=operation, **extra)

    @property
    def logical_cross_core_bytes(self):
        """Raw bytes in remote views, including the full ordered carry once per link."""
        gathers = sum(
            size
            for core, _, _, _, start, count in self.blocks
            for owner, _, _, size in self.moves[start : start + count]
            if owner != core
        )
        return gathers + sum(size for _, _, _, size, _ in self.links.values())

    def _record(self, route, owner, dst):
        """Zero means uncompressed. Otherwise index the frame length by its producer record plus one."""
        if not self.packed:
            return 0
        name, layer = route["name"], route["layer"]
        if name == "CONTEXT_GATHER":
            rank = (owner - root_core(layer)) % CORES
            index = list(output_compute_ranks(layer > 0)).index(rank) // PES
            return f"wire::Context+{1 + index}"
        if name == "FFN_GATHER":
            return f"wire::Ffn+{1 + self.meta[owner].down_position[layer] // PES}"
        if name in ("HIDDEN_GATHER", "RESIDUAL_GATHER", "VOCAB_GATHER"):
            attention = name == "RESIDUAL_GATHER"
            offset = dst - address("after_attention" if attention else "hidden")
            if 0 <= offset < HIDDEN * 2:
                index = EMBEDDING_RECORD_CUTS.index(offset // 2)
                field = "Attention" if attention else "Hidden" if layer else "Embedding"
                return f"wire::{field}+{1 + index}"
        return 0  # RMS partial sums and candidates

    def _groups(self, layer, active, incoming, outgoing, links):
        owners = active.keys() | incoming.keys() | outgoing.keys()
        if self.generated and links:
            return carry_groups(sorted(owners), links)
        if active or not self.generated:
            return [sorted(owners)]

        # DDF forms trees in receiver order. Prefer a root that already
        # owns part of its frame. Rotate ties to spread relay descriptors.
        def placement(core):
            local = sum(size for src, _, _, size, *_ in incoming.get(core, ()) if src == core)
            return -local, (core - root_core(layer)) % CORES

        return [sorted(owners, key=placement)]

    def lower(self):
        """Transpose logical receiver views into sends on the source and waits on the owner."""
        tasks, blocks, packets = [], [], []
        self.schedule = []
        index = 0
        while index < len(self.tasks):
            layer, phase, first, count, execution, operation = self.tasks[index]
            info = self.plan[index].copy()
            compute = operation in ("Compute", "Reduce")
            active = dict((core, key) for core, key, *_ in self.blocks[first : first + count]) if compute else {}
            incoming, outgoing, links = defaultdict(list), defaultdict(list), {}
            for core, key in active.items():
                if key in self.links:
                    prev, src, dst, size, _ = self.links[key]
                    if size:
                        links[prev] = (core + 1, src, dst, size)
            # The verified packet list is unchanged when its gather is issued
            # directly from a projection, attention or local-best kernel.
            fuse = (
                self.fuse_delivery
                and compute
                and index + 1 < len(self.tasks)
                and self.tasks[index + 1][-1] in ("Copy", "Gather", "AllGather")
            )
            if phase == PHASE["EMBED"] and self.embedding_dep == "ddf":
                fuse = False
            if fuse:
                index += 1
                info["delivery"] = self.plan[index]["name"]
                info["delivery_layer"] = self.plan[index]["layer"]
            if not compute or fuse:
                _, _, begin, n, *_ = self.tasks[index]
                for dst, _, _, _, start, length in self.blocks[begin : begin + n]:
                    if length > 64:
                        raise ValueError("too many simultaneous Qwen deliveries to one Core")
                    for slot, (src, source, target, size) in enumerate(self.moves[start : start + length]):
                        record = self._record(self.plan[index], dst, target)
                        outgoing[src].append((dst, source, target, size, record, slot))
                        incoming[dst].append((src, source, target, size, record, slot))
            if (
                self.packed
                and not layer
                and (phase == PHASE["EMBED"] or (self.incore and phase == PHASE["HIDDEN_GATHER"]))
            ):
                info["transport"] = "embedding"
            elif not self.fuse_delivery and not compute and not self.debug:
                info["transport"] = "tensor"
            for members in self._groups(layer, active, incoming, outgoing, links):
                self.schedule.append(
                    dict(info, task_id=len(tasks), logical_task=index)
                    if self.generated
                    else dict(info, task_id=len(tasks))
                )
                tasks.append(
                    (
                        layer,
                        phase,
                        len(blocks),
                        len(members),
                        f"ddf::Lowering::{execution.title()}",
                        f"ddf::Operation::{operation}",
                    )
                )
                for core in members:
                    sends, waits = outgoing[core], incoming[core]
                    blocks.append(
                        (
                            core,
                            int(core in active),
                            len(packets),
                            len(sends),
                            len(waits),
                            *links.get(core, (0, 0, 0, 0)),
                        )
                    )
                    packets.extend(sends)
                    packets.extend(waits)
            index += 1
        return tasks, blocks, packets

    def write(self, path):
        tasks, blocks, packets = self.lower()
        with path.open("w") as out:
            print("constexpr bool Packed =", int(self.packed), ";", file=out)
            print("constexpr bool GraphCopies =", int(not self.fuse_delivery and not self.debug), ";", file=out)
            print("constexpr bool StageEmbedding =", int(self.embedding_dep == "ddf"), ";", file=out)
            print("constexpr bool DriveEmbedding =", int(self.embedding_dep != "auto"), ";", file=out)
            print("constexpr unsigned EmbeddingOwner =", self.blocks[0][0], ";", file=out)
            print("constexpr unsigned EmbeddingOffset =", self.embedding_offset, ";", file=out)
            # Preserve the exact projection and residual intersections derived by the frontend.
            masks = [0] * 32
            if self.packed:
                _, _, first, count, *_ = self.tasks[1]
                for owner, _, _, _, start, n in self.blocks[first : first + count]:
                    for _, _, dst, _ in self.moves[start : start + n]:
                        offset = dst - address("hidden")
                        if 0 <= offset < 2 * HIDDEN:
                            masks[owner] |= 1 << EMBEDDING_RECORD_CUTS.index(offset // 2)
                if not all(masks):
                    raise ValueError("missing QKV embedding records")
            print("constexpr unsigned EmbeddingMask[] = {" + ",".join(map(str, masks)) + "};", file=out)
            for typ, name, rows in (
                ("Task", "Tasks", tasks),
                ("Block", "Blocks", blocks),
                ("Packet", "Packets", packets),
            ):
                print(f"constexpr {typ} {name}[] = {{", file=out)
                for row in rows:
                    print("{" + ",".join(map(str, row)) + "},", file=out)
                print("};", file=out)

    def project(self, name, paths, operands):
        """One path per output stripe, in the required order along K.

        Each path names the BF16 carry storage on its owners. FP32 chunk
        sums stay private to their PE until the local fold consumes them.
        """
        if self.incore:
            nodes = self.submit(name, operands, operation="Reduce", execution="stream")
            for width, chain in paths:
                for (src, off), (dst, target) in zip(chain[:-1], chain[1:], strict=True):
                    self.links[nodes[dst]] = (src, off, target, 2 * width, 0)
            return {chain[-1][0]: nodes[chain[-1][0]] for _, chain in paths}
        if not self.generated:
            return self.explicit_projection(name, paths, operands)
        assert self.lowering is not None
        parts = []
        ends = []
        order = []
        first = 0
        for width, chain in paths:
            bounds = ((first, first + width),)
            parts.extend(Shard(c, off, bounds) for c, off in chain)
            ends.append(parts[-1])
            order.append(tuple(c for c, _ in chain))
            first += width
        tensor = DistTensor(name, (first,), "bf16", version=self.layer)
        reduction = tensor.ordered_partial(parts, axis="K").reduce(
            order=order, output=tensor.bind(ends), accumulation="bf16", lowering=self.lowering
        )
        if set(operands) != {s.core for s in parts}:
            raise ValueError("missing ordered projection operands")
        incoming = {move.target: move for move in reduction.moves}
        outgoing = {move.source: move.target + 1 for move in reduction.moves}
        dependencies = operands
        for step in reduction.steps:
            if step == "compute":
                # Only the fold needs a carry. Every rank, including a
                # singleton Gate/Up stripe, can start its own product now.
                partials = self.submit(name, dependencies, part="partial")
                dependencies = {c: [key] for c, key in partials.items()}
                continue
            nodes = self.submit(
                name,
                dependencies,
                operation="Reduce",
                execution="split" if step == "reduce" else step,
                part="fused" if step == "fused" else "reduce",
            )
            for c, key in nodes.items():
                move = incoming.get(c)
                source = (move.source, move.src, move.dst, move.nbytes) if move else (0, 0, 0, 0)
                self.links[key] = (*source, outgoing.get(c, 0))
        return {s.core: nodes[s.core] for s in reduction.output.shards}

    def explicit_projection(self, name: str, paths, operands):
        """Low-level reference: copy the carry before launching each consumer."""
        carry_name = {"OUTPUT_PROJECTION": "OUTPUT", "GATE_UP": "GATE"}.get(name, name) + "_CARRY"
        produced = {}
        for i in range(max(len(chain) for _, chain in paths)):
            deps = {}
            transfers = []
            for width, chain in paths:
                if i >= len(chain):
                    continue
                c, off = chain[i]
                deps[c] = list(operands[c])
                if i:
                    prev, src = chain[i - 1]
                    transfers.append(
                        ([Region(prev, src, 0, 2 * width, produced[prev])], [Region(c, off, 0, 2 * width)], 1)
                    )
            if transfers:
                for c, key in self.deliver(carry_name, *transfers, column_group=i).items():
                    deps[c].append(key)
            produced.update(self.submit(name, deps, column_group=i))
        return {chain[-1][0]: produced[chain[-1][0]] for _, chain in paths}

    def normalized_input(self, name, parts, columns, residual=()):
        """Only request the union of local K columns and the final add's residual lane."""
        attention = name == "RESIDUAL_GATHER"
        dst = "after_attention" if attention else "hidden"
        if not self.packed:
            return self.deliver(name, (parts, replicate(columns, dst, HIDDEN * 2), len(columns)))

        # Cut at both the add and projection boundaries. Each interval has
        # its own replica set, including readers that consume it twice.
        lane_width = HIDDEN // PES
        views = []
        for first, last in zip(EMBEDDING_RECORD_CUTS[:-1], EMBEDDING_RECORD_CUTS[1:], strict=True):
            lane = first // lane_width
            readers = [
                c for c, (lo, hi) in columns.items() if (lo < last and first < hi) or (residual and c == residual[lane])
            ]
            source = next(part for part in parts if part.begin <= 2 * first and part.end >= 2 * last)
            size = 2 * (last - first)
            producer = Region(source.core, source.offset + 2 * first - source.begin, 0, size, source.value)
            targets = [Region(c, address(dst) + 2 * first, 0, size) for c in readers]
            views.append(([producer], targets, len(targets)))

        # All four FP32 sums still participate in RMSNorm, in lane order.
        # Transfer them as data, including from lanes that send no K rows.
        origin = self.layer - int(name == "HIDDEN_GATHER" and self.layer > 0)
        base = address("rms_values") + 4 * PES * (2 * origin + int(attention))
        for part in parts:
            start, end = (4 * (bound // (2 * lane_width)) for bound in (part.begin, part.end))
            producer = Region(part.core, base + start, 0, end - start, part.value)
            targets = [Region(c, address("rms_partial") + start, 0, end - start) for c in columns]
            views.append(([producer], targets, len(targets)))
        return self.deliver(name, *views)

    def layer_plan(self, previous):
        layer = self.layer
        root = root_core(layer)

        def core(rank):
            return (root + rank) % CORES

        qcores = [core(r) for r in range(32)]
        # Prefix projections carry rounded BF16 values. Their order is
        # part of the model, so they are not reassociated as FP32 sums.
        ranks = list(output_compute_ranks(layer > 0))
        hidden = self.normalized_input(
            "HIDDEN_GATHER",
            previous,
            {c: qkv_columns(r, QKV_COLUMN_CUTS) for r, c in enumerate(qcores)},
            [core(r) for r in ranks[-PES:]],
        )
        pairs = []
        for r in range(0, 32, 2):
            base = address("gathered")
            pair = 4 * HEAD
            half = (r // 2) % 2
            pairs.append((2 * HEAD, [(core(r + 1), base + (1 - half) * pair), (core(r), base + half * pair)]))
        qkv = self.project("QKV", pairs, {c: [hidden[c]] for c in qcores})
        current = {core(r): qkv[core(r + 2)] for r in range(0, 32, 4)}
        if self.generated:
            # The current KV rows arrive directly from the local projection.
            # Historical rows are still read from the prefix cache.
            at, size = address("prepared") + 4 * HEAD, 4 * HEAD
            current = self.deliver(
                "KV_APPEND",
                *(
                    ([Region(core(r + 2), at, 0, size, qkv[core(r + 2)])], [Region(core(r), at, 0, size)], 1)
                    for r in range(0, 32, 4)
                ),
            )
        attn = self.submit("ATTENTION", {c: [qkv[c], key] for c, key in current.items()})
        heads = [
            Region(c, address("context"), i * 4 * HEAD, (i + 1) * 4 * HEAD, v) for i, (c, v) in enumerate(attn.items())
        ]
        context = []
        for i, rank in enumerate(ranks):
            first, last = OUTPUT_COLUMN_CUTS[i // 4 : i // 4 + 2]
            context.append(
                Region(core(rank), address("output_column_input") + 2 * (first % (2 * HEAD)), 2 * first, 2 * last)
            )
        gathered = self.deliver("CONTEXT_GATHER", (heads, context, 4))
        out_carry = address("output_column_input") + 2 * (HIDDEN - 512)
        groups = [[core(r) for r in ranks[4 * g : 4 * g + 4]] for g in range(4)]
        last = self.project(
            "OUTPUT_PROJECTION",
            column_paths(groups, out_carry),
            {c: [gathered[c], hidden[c]] for group in groups for c in group},
        )
        owners = [[core(r) for r in group] for group in self.meta[0].down_ranks[layer]]
        partners = list(self.meta[0].gate_partners[layer])
        normalized = self.normalized_input(
            "RESIDUAL_GATHER",
            lanes(last, "attention_fallback"),
            {c: gate_columns(partner, GATE_COLUMN_SPLIT) for c, partner in enumerate(partners)},
            owners[-1],
        )
        begin = ffn_row_bounds(layer)
        paths = []
        for c, p in enumerate(partners):
            if p > 0:
                other = p - 1
                width = 2 * (begin[max(c, other) + 1] - begin[min(c, other)])
                paths.append((width, [(c, address("gate_carry")), (other, address("gate_carry"))]))
            elif not p:
                paths.append((begin[c + 1] - begin[c], [(c, address("ffn"))]))
        gate = self.project("GATE_UP", paths, {c: [v] for c, v in normalized.items()})
        parts = []
        for c, p in enumerate(partners):
            if p > 0:
                continue
            other = -p - 1 if p else c
            lo, hi = min(c, other), max(c, other) + 1
            parts.append(Region(c, address("gate_wire" if p else "ffn"), 2 * begin[lo], 2 * begin[hi], gate[c]))
        # Each Down owner asks for its K interval. These boundaries need
        # not coincide with the Gate/Up row partition.
        cuts = list(self.meta[0].down_cuts[layer])
        targets = [
            Region(c, address("ffn_input") + 2 * cuts[g], 2 * cuts[g], 2 * cuts[g + 1])
            for g, group in enumerate(owners)
            for c in group
        ]
        down = self.deliver("FFN_GATHER", (parts, targets, 4))
        last = self.project(
            "DOWN",
            column_paths(owners, address("output_input")),
            {c: [down[c], normalized[c]] for group in owners for c in group},
        )
        if self.packed:
            return lanes(last, "hidden_wire")
        return lanes(last, "hidden_fallback", 2 * HIDDEN * layer)

    def build(self, token):
        owner = next(i for i, m in enumerate(self.meta) if m.vocab_first <= token < m.vocab_first + m.vocab_count)
        self.embedding_offset = self.meta[owner].vocab_offset + 2 * HIDDEN * (token - self.meta[owner].vocab_first)
        embedding = self.submit("EMBED", {owner: []})
        hidden = [Region(owner, address("hidden_wire" if self.packed else "hidden"), 0, HIDDEN * 2, embedding[owner])]
        for layer in range(LAYERS):
            self.layer = layer
            hidden = self.layer_plan(hidden)
        vocab = self.normalized_input("VOCAB_GATHER", hidden, dict.fromkeys(range(CORES), (0, HIDDEN)))
        logits = self.submit("VOCAB", {c: [key] for c, key in vocab.items()})
        best = self.submit("LOCAL_BEST", {c: [key] for c, key in logits.items()})
        root = root_core(self.layer)
        candidates = [Region(c, address("best"), 8 * c, 8 * c + 8, key) for c, key in best.items()]
        collected = self.deliver("CANDIDATES", (candidates, [Region(root, address("output_input"), 0, 8 * CORES)], 1))
        self.submit("GREEDY", {root: [collected[root]]})
        return self


def address(name):
    return SCRATCH_OFFSET + getattr(Scratch, name).offset


def lanes(owners, name, base=0):
    return [
        Region(c, address(name) + base + 1024 * i, 1024 * i, 1024 * (i + 1), key)
        for i, (c, key) in enumerate(owners.items())
    ]


def replicate(cores, name, nbytes):
    return [Region(c, address(name), 0, nbytes) for c in cores]


def column_paths(groups, offset):
    return [(HIDDEN // 4, [(c, offset) for c in lane]) for lane in zip(*groups, strict=True)]
