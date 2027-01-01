# DSv4.1 DDF handoffs

This independent HBG exercises the MLA input and output layouts with
deterministic byte patterns. The [full L0–L39 model](../dsv41/multilayers/l0_l39/spec.md)
owns the typed network deployment, projection math and operator workspaces.
The probes use the non-rotated placement. They do not load model weights.

| Boundary | Registered copy Kernel work | Acceptance |
| -------- | --------------------------- | ---------- |
| K229 | 80 HC shards to 40 KV owners over 40 generations | Each owner keeps one root and one counter. Its threshold advances by 2048 bytes per generation. |
| K226 | Gather 80 records at the first query owner, then publish to 63 peers | All 10240 code bytes precede all 320 scale bytes. The local owner reads after the gather. |
| K216 | 16 groups of 32 heads, five replicas per group | 20 mixed receivers wait for their own group. The other 60 Blocks wait only on their own 32768 bytes. |

The tests check every byte and the simulator's actual DMA and notification
volumes. K229 deliberately closes the preceding reader Task before the
next generation writes. K216 separates the mixed readers because an
`AUTO` completion edge on a Task would constrain every Block in it.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41-ddf \
  --platform wsesim --runtime host_build_graph --device 0 --require-pto-isa
```
