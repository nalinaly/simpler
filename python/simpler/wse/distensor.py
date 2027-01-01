# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Optional, host-only distribution contracts for one WSE device.

Coordinates are half-open logical element intervals. Offsets use bytes and
one common SRAM origin per Core. Bindings describe dense regions. No method
allocates memory, creates a task or waits for a transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import product
from math import prod
from typing import Union

Bounds = tuple[tuple[int, int], ...]
_BYTES = {"uint8": 1, "int8": 1, "bf16": 2, "fp16": 2, "int32": 4, "uint32": 4, "fp32": 4, "fp64": 8}


class VerificationError(ValueError):
    """A distribution or a dataflow effect violates the operator contract."""


def _natural(n):
    return type(n) is int and n >= 0


@dataclass(frozen=True)
class Shard:
    """One dense local instance. Empty bounds denote the full tensor."""

    core: int
    offset: int
    bounds: Bounds = ()
    nbytes: int | None = None

    def __post_init__(self):
        if not _natural(self.core) or not _natural(self.offset):
            raise VerificationError("Expected nonnegative Core ID and byte offset")
        if self.nbytes is not None and (not _natural(self.nbytes) or not self.nbytes):
            raise VerificationError("Expected positive shard bytes")


@dataclass(frozen=True)
class DistTensor:
    """Logical identity shared by all pieces of one tensor version."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    version: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not _natural(self.version):
            raise VerificationError("Expected a tensor name and nonnegative version")
        if self.dtype not in _BYTES:
            raise VerificationError(f"{self.name}: unsupported dtype {self.dtype}")
        object.__setattr__(self, "shape", tuple(self.shape))
        if not self.shape or any(not _natural(n) or n == 0 for n in self.shape):
            raise VerificationError(f"{self.name}: expected positive extents")

    def _bounds(self, bounds):
        if bounds == ():
            return tuple((0, n) for n in self.shape)
        try:
            box = tuple((lo, hi) for lo, hi in bounds)
        except (TypeError, ValueError) as exc:
            raise VerificationError(f"{self.name}: malformed bounds") from exc
        if len(box) != len(self.shape) or any(
            not _natural(lo) or not _natural(hi) or not lo < hi <= n for (lo, hi), n in zip(box, self.shape)
        ):
            raise VerificationError(f"{self.name}: invalid bounds {box} for shape {self.shape}")
        return box

    def _normalize(self, shard):
        box = self._bounds(shard.bounds)
        size = _BYTES[self.dtype] * _volume(box)
        if shard.nbytes is not None and shard.nbytes != size:
            raise VerificationError(
                f"{self.name}: Core {shard.core} expected {size} bytes for {box}, got {shard.nbytes}"
            )
        if shard.offset % _BYTES[self.dtype]:
            raise VerificationError(f"{self.name}: misaligned offset on Core {shard.core}")
        return Shard(shard.core, shard.offset, box, size)

    def bind(self, shards, *, replicas=1) -> Layout:
        """Check geometry only. A bound target does not prove it has received data."""
        return Layout(self, tuple(shards), replicas)

    def ordered_partial(self, shards, *, axis: str) -> OrderedPartial:
        """Declare carry storage for a sequence of rounded contributions."""
        return OrderedPartial(self, axis, tuple(shards))

    def partial(self, shards, *, axis: str, members) -> Partial:
        """Declare one full-size local contribution per ordered logical rank."""
        return Partial(self, axis, tuple(members), tuple(shards))


def _volume(box):
    return prod(hi - lo for lo, hi in box)


@dataclass(frozen=True)
class Layout:
    """Exact tiling with a specified number of independent instances per tile."""

    tensor: DistTensor
    shards: tuple[Shard, ...]
    replicas: int

    def __post_init__(self):
        name = self.tensor.name
        if not _natural(self.replicas) or not self.replicas:
            raise VerificationError(f"{name}: expected positive replica count")
        pieces = tuple(self.tensor._normalize(s) for s in self.shards)
        object.__setattr__(self, "shards", pieces)
        groups = {}
        spans = {}
        for s in pieces:
            cores = groups.setdefault(s.bounds, set())
            if s.core in cores:
                raise VerificationError(f"{name}: repeated Core {s.core} for {s.bounds}")
            cores.add(s.core)
            spans.setdefault(s.core, []).append((s.offset, s.offset + s.nbytes))
        for core, intervals in spans.items():
            intervals.sort()
            if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
                raise VerificationError(f"{name}: overlapping storage on Core {core}")
        # Disjoint boxes inside the domain cover it exactly iff their volumes add up.
        boxes = sorted(groups)
        for i, box in enumerate(boxes):
            if len(groups[box]) != self.replicas:
                raise VerificationError(f"{name}: expected {self.replicas} replicas of {box}, got {len(groups[box])}")
            for j in range(i + 1, len(boxes)):
                other = boxes[j]
                if other[0][0] >= box[0][1]:
                    break
                if all(a < d and c < b for (a, b), (c, d) in zip(box, other)):
                    raise VerificationError(f"{name}: logical overlap between {box} and {other}")
        if sum(map(_volume, boxes)) != prod(self.tensor.shape):
            raise VerificationError(f"{name}: incomplete shard coverage")

    def require(self, core: int, bounds: Bounds = (), *, allow_remote=False) -> Shard:
        """Select an exact slice, preferring local storage. A shared read creates no replica."""
        if not _natural(core):
            raise VerificationError("Invalid reader Core")
        box = self.tensor._bounds(bounds)
        first = None
        for shard in self.shards:
            if shard.bounds == box:
                if shard.core == core:
                    return shard
                if first is None:
                    first = shard
        if first is None:
            raise VerificationError(f"{self.tensor.name}: missing slice {box}")
        if not allow_remote:
            raise VerificationError(f"{self.tensor.name}: no local instance of {box} on Core {core}")
        return first


@dataclass(frozen=True)
class Slot:
    """Local address of one contiguous group of FP32 elements."""

    core: int
    offset: int

    def __post_init__(self):
        if not _natural(self.core) or not _natural(self.offset) or self.offset % 4:
            raise VerificationError(f"Invalid FP32 slot {self}")


@dataclass(frozen=True)
class Copy:
    src: Slot
    dst: Slot


@dataclass(frozen=True)
class SumFP32:
    """Ordered left fold, with no implicit zero or reassociation."""

    sources: tuple[Slot, ...]
    dst: Slot

    def __post_init__(self):
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.sources:
            raise VerificationError("Empty FP32 sum")


@dataclass(frozen=True)
class OpaqueWrite:
    """A low-level write with no known value contract."""

    dst: Slot


Effect = Union[Copy, SumFP32, OpaqueWrite]


@dataclass(frozen=True)
class ReductionPlan:
    """Checked effects in dependency order. Several effects may share one kernel."""

    output: Layout
    width: int
    effects: tuple[Effect, ...]


def _add(left, right):
    return ("add_fp32", left, right)


def _slot(shard, index, width):
    return Slot(shard.core, shard.offset + 4 * index * width)


@dataclass(frozen=True)
class Partial:
    """Rank-ordered FP32 contributions to a particular version of a matrix."""

    tensor: DistTensor
    axis: str
    members: tuple[int, ...]
    shards: tuple[Shard, ...]

    def __post_init__(self):
        t = self.tensor
        if t.dtype != "fp32" or len(t.shape) != 2 or not isinstance(self.axis, str) or not self.axis:
            raise VerificationError(f"{t.name}: expected an FP32 matrix and a reduction axis")
        object.__setattr__(self, "members", tuple(self.members))
        sources = tuple(t._normalize(s) for s in self.shards)
        if (
            not sources
            or any(not _natural(c) for c in self.members)
            or tuple(s.core for s in sources) != self.members
            or len(set(self.members)) != len(sources)
        ):
            raise VerificationError(f"{t.name}: sources must match the ordered distinct Core members")
        if any(s.bounds != t._bounds(()) for s in sources):
            raise VerificationError(f"{t.name}: partials must cover the entire output")
        object.__setattr__(self, "shards", sources)

    def _tiles(self, width):
        if not _natural(width) or not width or self.tensor.shape[1] % width:
            raise VerificationError(f"{self.tensor.name}: tile width must divide the row")
        return range(prod(self.tensor.shape) // width)

    def _targets(self, output, width):
        if output.tensor != self.tensor:
            raise VerificationError(f"{self.tensor.name}: target value or version mismatch")
        columns = self.tensor.shape[1] // width
        for shard in output.shards:
            (first, end), (lo, hi) = shard.bounds
            if lo % width or hi % width:
                raise VerificationError(f"{self.tensor.name}: output cuts a tile at {shard.bounds}")
            for row in range(first, end):
                for col in range(lo, hi, width):
                    local = ((row - first) * (hi - lo) + col - lo) // width
                    yield row * columns + col // width, _slot(shard, local, width)

    def all_reduce(self, output: Layout, *, width: int, owners=None) -> ReductionPlan:
        """Reduce tiles to rotating owners, then collect the sums in every replica."""
        tiles = self._tiles(width)
        by_core = {s.core: s for s in output.shards}
        if output.tensor != self.tensor or output.replicas != len(output.shards) or set(by_core) != set(self.members):
            raise VerificationError(f"{self.tensor.name}: AllReduce requires one full replica per member")
        owners = self.members if owners is None else tuple(owners)
        if not owners or any(not _natural(c) or c not in by_core for c in owners):
            raise VerificationError(f"{self.tensor.name}: invalid reduction owners")
        reduced, transfers = [], []
        for i in tiles:
            result = _slot(by_core[owners[i % len(owners)]], i, width)
            reduced.append(SumFP32(tuple(_slot(s, i, width) for s in self.shards), result))
            for s in output.shards:
                if s.core != result.core:
                    transfers.append(Copy(result, _slot(s, i, width)))
        return self.verify(output, reduced + transfers, width=width)

    def inplace_all_reduce(self, output: Layout, *, width: int, owners=None) -> Layout:
        """Check a fused Reduce/Gather contract and return its live peer bindings.

        Exact in-place buffers on distinct cores admit a bijection to logical
        ranks with base zero. Reuse only the proof of that address-free plan.
        """
        if output.tensor != self.tensor or output.shards != self.shards:
            raise VerificationError(f"{self.tensor.name}: expected in-place replicas in logical rank order")
        self._tiles(width)
        owners = self.members if owners is None else tuple(owners)
        ranks = {core: rank for rank, core in enumerate(self.members)}
        if not owners or any(not _natural(c) or c not in ranks for c in owners):
            raise VerificationError(f"{self.tensor.name}: invalid reduction owners")
        _prove_inplace(self.tensor.shape, len(ranks), width, tuple(ranks[c] for c in owners))
        return output

    def reduce_scatter(self, output: Layout, *, width: int) -> ReductionPlan:
        """Deliver each tile's sum to its one designated owner."""
        if output.replicas != 1:
            raise VerificationError(f"{self.tensor.name}: ReduceScatter requires one owner per slice")
        effects = (
            SumFP32(tuple(_slot(s, i, width) for s in self.shards), dst) for i, dst in self._targets(output, width)
        )
        return self.verify(output, effects, width=width)

    def _initial(self, width, other_inputs):
        tiles = self._tiles(width)
        state = {}
        expected = {}
        for src in (self, *other_inputs):
            if src.tensor.shape != self.tensor.shape:
                raise VerificationError("Incompatible partial shapes")
            key = (src.tensor, src.axis, src.members)
            for i in tiles:
                terms = tuple((key, i, rank) for rank in range(len(src.members)))
                if src is self:
                    expected[i] = reduce(_add, terms)
                for shard, term in zip(src.shards, terms):
                    slot = _slot(shard, i, width)
                    if slot in state:
                        raise VerificationError(f"Overlapping input bindings at {slot}")
                    state[slot] = term

        return state, expected

    def verify(self, output: Layout, effects, *, width: int, other_inputs=()) -> ReductionPlan:
        """Verify declared effects, not the instructions implementing a kernel.

        Each tile starts with a distinct symbolic contribution at each rank.
        Copy preserves the expression, even when the source is still partial.
        Overwriting a slot replaces its contents for subsequent reads.
        """
        state, expected = self._initial(width, other_inputs)

        def read(slot):
            if slot not in state:
                raise VerificationError(f"{self.tensor.name}: read before definition at {slot}")
            return state[slot]

        actions = tuple(effects)
        for op in actions:
            if isinstance(op, Copy):
                state[op.dst] = read(op.src)
            elif isinstance(op, SumFP32):
                state[op.dst] = reduce(_add, map(read, op.sources))
            elif isinstance(op, OpaqueWrite):
                state[op.dst] = None
            else:
                raise VerificationError(f"Unknown reduction effect {type(op).__name__}")
        # Exact aliases are one state entry. Partial overlap would need a
        # finer tile width to model which elements were overwritten.
        spans = {}
        for location in state:
            if not isinstance(location, Slot):
                raise VerificationError(f"Invalid FP32 output slot {location!r}")
            spans.setdefault(location.core, []).append(location.offset)
        for core, offsets in spans.items():
            offsets.sort()
            if any(b - a < 4 * width for a, b in zip(offsets, offsets[1:])):
                raise VerificationError(f"Overlapping FP32 tiles on Core {core}")
        for index, target in self._targets(output, width):
            label = f"{self.tensor.name}@{self.tensor.version} tile {index} on Core {target.core}"
            if target not in state:
                raise VerificationError(f"{label}: missing delivery")
            if state[target] is None:
                raise VerificationError(f"{label}: unverified kernel output")
            if state[target] != expected[index]:
                raise VerificationError(f"{label}: expected ordered sum over {self.axis}")
        return ReductionPlan(output, width, actions)


@lru_cache(maxsize=32)
def _prove_inplace(shape, count, width, owners):
    """Cache successful checks only. No addresses or per-run objects escape."""
    ranks = tuple(range(count))
    template = DistTensor("in-place sum", shape, "fp32")
    slots = tuple(Shard(rank, 0) for rank in ranks)
    parts = template.partial(slots, axis="K", members=ranks)
    parts.all_reduce(template.bind(slots, replicas=count), width=width, owners=owners)


@dataclass(frozen=True)
class Movement:
    """One contiguous range of a layout conversion, in Core-relative bytes."""

    source: int
    target: int
    src: int
    dst: int
    nbytes: int


def _rows(src, dst, size):
    common = tuple((max(a, c), min(b, d)) for (a, b), (c, d) in zip(src.bounds, dst.bounds, strict=True))
    if any(a >= b for a, b in common):
        return

    def locate(shard, indices):
        offset = 0
        for (low, high), i in zip(shard.bounds, indices, strict=True):
            offset = offset * (high - low) + i - low
        return shard.offset + size * offset

    last, end = common[-1]
    for prefix in product(*(range(lo, hi) for lo, hi in common[:-1])):
        coord = (*prefix, last)
        yield Movement(src.core, dst.core, locate(src, coord), locate(dst, coord), (end - last) * size)


def redistribute(source: Layout, target: Layout) -> tuple[Movement, ...]:
    """Lower exact dense shard and replica layouts to receiver-local copy operations.

    Rank-local boxes are packed in row-major order. A local source wins over
    another replica. Partial sums must first pass through a reduction plan.
    """
    if not isinstance(source, Layout) or not isinstance(target, Layout):
        raise VerificationError("partial needs a reduction before redistribution")
    if source.tensor != target.tensor:
        raise VerificationError("redistribution changes tensor identity or version")
    width = _BYTES[source.tensor.dtype]
    boxes = dict.fromkeys(s.bounds for s in source.shards)
    moves = []
    for dst in target.shards:
        count = 0
        for box in boxes:
            src = source.require(dst.core, box, allow_remote=True)
            for op in _rows(src, dst, width):
                count += op.nbytes
                moves.append(op)
        if count != dst.nbytes:
            raise VerificationError("uncovered distributed input")
    return tuple(moves)


@dataclass(frozen=True)
class OrderedPlan:
    """A local calculation and a strictly ordered carry along each output stripe."""

    output: Layout
    steps: tuple[str, ...]
    moves: tuple[Movement, ...]


@dataclass(frozen=True)
class OrderedPartial:
    """One carry view per owner. The kernel supplies its own local FP32 chunks.

    Unlike a plain FP32 sum, the result of every local chunk is rounded
    before the next chunk is added. The order must survive lowering.
    """

    tensor: DistTensor
    axis: str
    shards: tuple[Shard, ...]

    def __post_init__(self):
        if self.tensor.dtype != "bf16" or not isinstance(self.axis, str) or not self.axis:
            raise VerificationError("expected BF16 carries and a reduction axis")
        parts = tuple(self.tensor._normalize(s) for s in self.shards)
        if not parts or len({s.core for s in parts}) != len(parts):
            raise VerificationError("expected one ordered contribution per participating Core")
        object.__setattr__(self, "shards", parts)

    def reduce(self, *, order, output: Layout, accumulation: str, lowering: str) -> OrderedPlan:
        """Bind each ordered rank list to a single destination shard.

        Split and stream expose independent local products. The stream
        reduction can publish each PE's carry as soon as it is ready.
        Fused keeps both operations in a single task.
        """
        if accumulation != "bf16" or output.tensor != self.tensor or output.replicas != 1:
            raise VerificationError("expected a matching BF16 shard output")
        if lowering not in ("split", "fused", "stream"):
            raise VerificationError("unknown ordered reduction lowering")
        parts = {s.core: s for s in self.shards}
        pending = {s.bounds: s for s in output.shards}
        moves = []
        for chain in order:
            previous = None
            for core in chain:
                if not _natural(core) or core not in parts:
                    raise VerificationError("missing or repeated ordered contribution")
                current = parts.pop(core)
                if previous is not None:
                    if previous.bounds != current.bounds:
                        raise VerificationError("carry crosses output shards")
                    assert current.nbytes is not None  # _normalize binds the full byte extent.
                    moves.append(Movement(previous.core, current.core, previous.offset, current.offset, current.nbytes))
                previous = current
            if previous is None or pending.pop(previous.bounds, None) != previous:
                raise VerificationError("ordered result must remain on the final owner")
        if parts or pending:
            raise VerificationError("incomplete ordered reduction")
        steps = {"split": ("compute", "reduce"), "stream": ("compute", "stream"), "fused": ("fused",)}
        return OrderedPlan(output, steps[lowering], tuple(moves))
