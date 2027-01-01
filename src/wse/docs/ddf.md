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

This emits a four-Block copy Task followed by a two-Block consumer Task.
The transfer template concatenates the ordered shards on dimension zero.
Each consumer reads exactly one replica. For explicit offsets use
`ddf::submit` with a source Core, input view and destination slice per Block.
The [Hidden to KV example](../../../examples/wse/host_build_graph/hidden_to_kv/README.md)
runs the explicit, layout-driven and fused versions side by side.

For a rank-ordered FP32 reduction, register a second child that calls
[ddf::ordered_sum](../runtime/host_build_graph/common/ddf/ordered_sum.h).
[ddf::reduce_scatter](../runtime/host_build_graph/common/ddf/reduce.h)
checks for one dense matrix per rank. It stages all contributions for a
row in rank order on that row's owner, then runs the local fold. Applying
`all_gather` to the reduced rows gives replicas. This particular template
requires enough receiver space for a full rank frame.

## Readiness and lifetime

- A remote copy uses `dma_with_notify_sync`. The issuing Kernel consumes
  its ticket before returning. The source remains live during the copy.
- A destination with exclusively remote contributors uses `DATA_DRIVEN`.
  Consumers can wait on a local byte threshold while other outputs of the
  sender are still in progress. The threshold protects the requested
  views. Explicit Task waits and synchronized starts can add constraints.
- A local copy contributes zero remote notification bytes. The template
  uses `AUTO` for a receiver with any local term. Keep mixed readers in
  separate Tasks from independently ready remote readers, since an
  ordinary completion edge applies to the whole consumer Task.
- Reusing a receiver across generations requires the same root and
  interval set. Use `gather_into` on the existing destination and order
  the next writers after all previous readers. A stable counter advances
  by the byte count of each generation. The [SRAM planner](sram.md#reusing-a-data_driven-tensor-across-rounds)
  checks the actual Core calendar and Task joins before binding addresses.
  Distinct landing buffers may share storage once the calendar proves
  that all accesses to the earlier buffer finish before the next write.

The [MLA probes](../../../tests/st/wse/host_build_graph/dsv41-ddf/README.md)
verify these rules with K229, K226 and K216. The probes use a direct
copy implementation. The full model also exercises its registered native
collectives and their private workspace.

## Selecting a model schedule

[LayoutFlow](../runtime/host_build_graph/common/ddf/distribution.h) converts
changes in data form into communication operations. A model-specific
registration supplies the physical implementation. Explicit phase sequences
are available for the same Kernels. The selected lowering can preserve the
phase boundary, run the fused entry point, or stream a reduction when its
producer can publish individual lanes.

- [Qwen3-1.7B](../../../examples/wse/host_build_graph/qwen3_1_7b_decode/README.md)
  checks placement-specific routes, compressed transfers and ordered carry
  arithmetic. Inspect the graph-level Tensor waits separately from the
  counters polled inside a Kernel.
- [DSv4.1](../../../tests/st/wse/host_build_graph/dsv41/multilayers/l0_l39/spec.md)
  uses one HBG for all 40 layers. Its native reductions synchronize
  participants before the fold, so a Stream request retains the split
  boundary for those operations. A Fused request uses the native entry.

## Reproducing the basic checks

Run from the repository root with WSEsim installed and the pinned PTO ISA
checkout available.

```bash
python -m pytest tests/ut/py/wse/test_distensor.py --ut-arches wse
python -m pytest tests/st/wse/host_build_graph/{write_notify/ddf,dsv41-ddf} \
  --platform wsesim --runtime host_build_graph --device 0 --require-pto-isa
python examples/wse/host_build_graph/hidden_to_kv/run.py --device 0
```
