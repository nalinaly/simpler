# Hidden to KV on one WSE device

Each of 80 Cores increments a local 1024-byte shard. Each of 40 KV owners
reads two consecutive shards in rank order, increments the resulting 2048-byte
frame, and exports it. All modes use identical inputs, placement and checks.

Run from the repository root after installing the WSE simulator.

```bash
python examples/wse/host_build_graph/hidden_to_kv/run.py --device 0
```

Use `--communication incore`, `task` or `distensor` to select one case.
The script prints the capture directory and checks all output bytes as well
as the two contributors to each consumer's Ready condition.

| Mode | How the sender is expressed | Ordinary Tasks |
| ---- | --------------------------- | -------------: |
| InCore | Two Blocks per pair increment in place and send in one invocation. | 41 |
| Task | Each producer writes a local temporary. A two-Block copy writes explicit half-frame views. | 121 |
| DistTensor | The same producers supply ordered shards. The DDF gather builds the destination and both views. | 121 |

The [orchestration](kernels/orchestration.cpp) groups sends by KV owner.
In the split cases each send consumes two local producer results through
ordinary Tensor dependencies. All 40 consumer Blocks share one Task.
Each Block waits on its own 2048-byte threshold. Neither half alone releases
it. [InCore](kernels/incore.cpp) and the [copy template](kernels/push.cpp)
consume the DMA ticket before returning. These counts describe this
example's grouping, not a performance ranking.
