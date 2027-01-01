# Lightweight DDF on WSE

A WSE application can describe layouts, write explicit transfers, or keep
communication inside its compute Kernel. These choices can coexist in a
single host-built graph (HBG). The application selects the implementation
before graph construction. Simpler sees registered Kernels, Blocks, Tensor
views, placement and dependencies. It plans SRAM and schedules the Blocks.

## From a logical value to a physical transfer

The [Python distribution checker](../../../python/simpler/wse/distensor.py)
tracks shape, dtype, version, Core, byte offset, logical bounds and replica
count. A repeated region is a replica only when each copy contains the
complete value. A partial names an outstanding reduction and its members.

```python
from simpler.wse.distensor import DistTensor, Shard

x = DistTensor("X", (2, 8), "fp32")
cores = (36, 0)
parts = x.partial([Shard(c, 0) for c in cores], axis="K", members=cores)
rows = x.bind([Shard(c, 64, ((i, i + 1), (0, 8))) for i, c in enumerate(cores)])
plan = parts.reduce_scatter(rows, width=4)
parts.verify(rows, plan.effects, width=4)
```

The rank order here is Core 36 followed by Core 0. A copy alone cannot
produce either reduced row. The verifier checks the declared reads,
writes, coverage and reduction order. The registered Kernel implementation
must still be tested for numerical correctness. Qwen uses a separate
ordered BF16 carry contract because changing the rounding points changes
the result. See the [negative and positive tests](../../../tests/ut/py/wse/test_distensor.py).

The deployment supplies concrete placement, layouts, externally owned
weights and other persistent buffers. A remote source returned by layout
lookup identifies the Core that can send the value. A Kernel can only
read SRAM local to its Core.

## Building ordinary Tasks

The orchestration includes [ddf/ddf.h](../runtime/host_build_graph/common/ddf/ddf.h).
Register an ordinary single-PE child with signature `[IN, OUT]` for a dense
copy. Its entry can call [ddf::copy](../runtime/host_build_graph/common/ddf/copy.h).

```cpp
// x0 and x1 are contiguous views on Core 0 and Core 36 respectively.
const auto frames = ddf::all_gather(copy_id, {{0, x0}, {36, x1}}, {20, 56});
ddf::submit(consume_id, {{20, frames[0], y0}, {56, frames[1], y1}});
```

The first Task gathers the two pieces on Core 20, concatenated along
dimension zero. A forwarding Task on Core 20 reads that frame and pushes
it to Core 56. The final Task has one consumer Block per Core. Only three
payload stores are needed. Use `all_gather_into` with prebound destination
shards when downstream operators already hold their input descriptors.

For nonuniform fanout, give `ddf::redistribute` a list of
`Delivery{receiver_core, ordered_pieces}` requests. Each piece is a
contiguous one-dimensional view. The result has one frame per request
in the same order. The Host groups identical lists by source Core, root,
version, offset, extent and type. Different ranges stay independent.
The Python checker describes logical ranges. The C++ template selects
the physical routes after placement and before SRAM binding.

### Seven graph collectives

Use the following functions in Host orchestration. Each call returns one
managed view or a vector in logical receiver order. Supply a copy Kernel
ID `copy`, a `Shard source`, ordered `vector<Shard> parts` and ordered
`vector<uint32_t> cores` as appropriate. For reductions, include
[ddf/reduce.h](../runtime/host_build_graph/common/ddf/reduce.h).

| Layout change | Host call | Generated data path |
| --- | --- | --- |
| Local → Replica | `broadcast(copy, source, cores)` | A fanout tree with a forwarding Task per internal Core |
| Local → Shard | `scatter(copy, source, cores)` | One direct Block per distinct slice. Pass a fourth argument with positive row counts for an uneven split. |
| Shard → Local | `gather(copy, parts, root_core)` | Each sender writes its own range directly into the root's frame |
| Shard → Replica | `all_gather(copy, parts, cores)` | Gather once, then forward from the first receiver |
| Partial → Local | `reduce(ops, parts)` | Binomial tree, combining at each parent. The first rank owns the result. |
| Partial → Shard | `reduce_scatter(ops, parts)` | Pairwise halving of the rows, with one equal range per rank |
| Partial → Replica | `all_reduce(ops, parts)` | Pairwise halving followed by the reverse exchanges into the final views |

The entries above are in namespace `ddf`. Concatenation and splitting
use dimension zero. Scatter and Gather generate ordinary point-to-point
Blocks because each range has only one destination. A single rank still
publishes a local result. A native `wse::` call inside a Kernel retains its
own implementation. The framework can plan only the transfers declared
by the Host.

```cpp
// Host. Register copy_id with [IN, OUT] and add_id with [IN, IN, OUT].
const ddf::Reduction ops{copy_id, add_id};
const auto y = ddf::all_reduce(ops, {{36, first}, {0, second}, {12, third}});
```

The [local pair Kernel](../runtime/host_build_graph/common/ddf/ordered_sum.h)
can call `ddf::combine<float>(args)` for sum. It also supports `int32_t`
and an explicit `wse::ReduceOp::MAX` or `MIN`. Match the actual element
type and alignment at each split. Each peer pushes to a temporary local
view. The combine Block waits on its own two inputs and publishes its
result after the last store. No reduction step waits for all pairs.

For non-power-of-two counts, the halving algorithm first folds extra
ranks into the largest power-of-two group and returns any required
results to the folded ranks. With `reduce_scatter(ops, parts, row_groups)`
only that leading group consumes outputs. Each consecutive group of
readers gets the same row range. The group count must exceed one and
divide both the active rank count and the row count. DSv4.1 uses eight
groups of four readers for its 40-rank KV projection.

Tree order determines floating-point rounding. Select the ordered fold
below when the model requires a linear sum. The
[graph tests](../../../tests/st/wse/host_build_graph/write_notify/ddf/test_ddf.py)
also verify the eight-rank, 128 KiB AllReduce. It uses 48 remote edges
carrying 1,835,008 bytes, with identical partners in the two directions.

### How a replica reaches its readers

A single source starts at its own Core. For a batch, the first listed
receiver gathers the pieces into its own frame. The remaining destinations
follow the caller's placement order in a breadth-first tree. For each
candidate fanout `k`, the Host minimizes `k * payload_bytes + depth * 4900`.
The hop cost comes from 245 GB/s times 20 ns in the WSE-lite model. This
estimate excludes contention. A chain and direct sends are both candidates.

Each non-leaf submits one ordinary copy Task with one Block per child.
A relay waits for the complete local frame, so it needs no packet ordering
guarantee. The same landing serves as the outgoing source and local input.
Host Calendar edges place all outgoing Blocks before local consumers of
that frame, even when a consumer has a longer critical path. Other Blocks
in the same consumer Task keep their own input waits. Simpler resolves
each hop's actual destination address and receiver-local counter. Physical
offsets and counter numbers can therefore differ across Cores.

The [Hidden to KV example](../../../examples/wse/host_build_graph/hidden_to_kv/README.md)
compares explicit, layout-driven and fused implementations.

For a rank-ordered FP32 reduction, register a second child that calls
[ddf::ordered_sum](../runtime/host_build_graph/common/ddf/ordered_sum.h).
[ddf::reduce_scatter](../runtime/host_build_graph/common/ddf/reduce.h)
checks for one dense matrix per rank. It stages all contributions for a
row in rank order on that row's owner, then runs the local fold. Applying
`all_gather` to the reduced rows gives replicas. This particular template
requires enough receiver space for a full rank frame.

## Readiness and lifetime

- The copy Kernel loads only local SRAM. It uses `TSTORE` for each
  valid tile and publishes the exact byte count after the final store.
  An incomplete store cannot release a reader. There is no outgoing ticket.
- Managed DDF replicas use `DATA_DRIVEN`. A local contribution to a gather
  publishes its bytes to the same counter as the remote pieces. Distinct
  reader sets can split a frame across several counters.
- With `local_sram_order`, an invocation guarantees that accesses to
  fixed local SRAM retire with the issuing Block. Both sides must opt
  in. The Host checks physical ownership and orders the corresponding
  Blocks on one Core. Remote operands, explicit predecessors, synchronized
  starts and Group launches retain their ordinary completion rules.
- Reusing a receiver across generations requires the same root and
  interval set. Use `gather_into` on the existing destination and order
  the next writers after all previous readers. A stable counter advances
  by the byte count of each generation. The [SRAM planner](sram.md#reusing-a-data_driven-tensor-across-rounds)
  checks the actual Core calendar and Task joins before binding addresses.
  Distinct landing buffers may share storage once the calendar proves
  that all accesses to the earlier buffer finish before the next write.

The [MLA probes](../../../tests/st/wse/host_build_graph/dsv41-ddf/README.md)
verify these rules with K229, K226 and K216. They use the same tree
planner and TSTORE Kernel as the resident model. The
[broadcast test](../../../tests/st/wse/host_build_graph/write_notify/ddf/test_ddf.py)
holds a relay until a leaf on another branch consumes its data. It also
checks local consumer order, a non-aligned tail and duplicate placement.

## Selecting a model schedule

[LayoutFlow](../runtime/host_build_graph/common/ddf/distribution.h) converts
changes in data form into communication operations. A model-specific
registration supplies the physical implementation. Explicit phase sequences
are available for the same Kernels. The selected lowering can preserve the
phase boundary, run the fused entry point, or stream a reduction when its
producer can publish individual lanes.

- [Qwen3-1.7B](../../../examples/wse/host_build_graph/qwen3_1_7b_decode/README.md)
  checks placement-specific routes, shared frames and ordered carry
  arithmetic. Inspect the graph-level Tensor waits separately from the
  counters polled inside a Kernel.
- [DSv4.1](../../../tests/st/wse/host_build_graph/dsv41/multilayers/l0_l39/spec.md)
  uses one HBG for all 40 layers. DistTensor lowers QA and KV into
  graph-level transfers and local reductions. The remaining native
  reductions retain split boundaries for Stream and use their fused
  entry for Fused.

## Scope of the WSE-lite mapping

Both default graphs use one static Calendar per Core for one submission.
The Host plans the complete graph before dispatch. The following limits
matter when adapting the distributed runtime design to WSEsim.

| Design requirement | WSEsim implementation |
| --- | --- |
| Unicast with arrival notification | A synchronous TSTORE publishes valid bytes. A short tail contributes only its valid length. Hardware transaction counts in units of 512 bytes would require different thresholds. |
| Replica placement | Each outgoing Block carries the resolved destination view and counter. The SRAM allocator can choose different offsets and counter IDs on each Core. |
| Relay progress | Each relay waits for the full frame before forwarding. Streaming a prefix requires a transport ordering guarantee. |
| Storage and step boundary | Landing slots and temporary outputs share a static pool. The Host proves non-overlap of live accesses. Each submission initializes its counters. No Device heap or reverse release messages are needed for this graph. |
| Mixed dependencies | Qwen DistTensor has no Task completion waits. DSv4.1 uses Block arrivals for MLA deliveries and QA and KV reductions. It retains joins for native workspaces and Groups. A Group can use a prior completion implied by every sending path. A sender's own Ready never proves its retirement. |
| External inputs | The models use known lengths and placements per launch. Open streams with credits, variable-length headers, concurrent service chains and cross-chip step boundaries are outside these single-Device graphs. |

## Reproducing the basic checks

Run from the repository root with WSEsim installed and the pinned PTO ISA
checkout available.

```bash
python -m pytest tests/ut/py/wse/test_distensor.py --ut-arches wse
python -m pytest tests/st/wse/host_build_graph/{write_notify/ddf,dsv41-ddf} \
  --platform wsesim --runtime host_build_graph --device 0 --require-pto-isa
python examples/wse/host_build_graph/hidden_to_kv/run.py --device 0
```
