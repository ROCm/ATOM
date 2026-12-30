# BF16 weight publication

The default ATOM Ray RDMA path sends full buckets. To use sparse updates,
run matching trainer and rollout builds and set the following AtomRL options.
Disable rollout sleep mode (`enable_sleep_mode: false`) for direct writes.

```yaml
weight_sync:
  enabled: true
  backend: rdma
  rdma:
    codec: auto
    direct_sparse: true
```

The first publication seeds a full baseline. Only a committed version can
serve as the next base. The sender still gathers HF tensors and retains
the previous eligible BF16 buckets. Budget memory for this snapshot.

* `auto` chooses 32-bit indices or a bitmap by byte count. Both store the
  new BF16 words. `index32` and `bitmap` force the representation.
* `gap_delta` stores position gaps and modular differences of 16-bit words
  with escapes for large values. No floating-point rounding is involved.
* Unchanged buckets use a skip token. Mixed-dtype buckets use the raw path.
  Dense changes fall back to full buckets when compression saves no bytes.

With `direct_sparse: false`, the receiver reconstructs full buckets.
With it enabled, eligible contiguous BF16 parameters serve as their own
baseline. The loader maps checkpoint positions to local rows, columns,
packed Q/K/V (including replicated KV heads) and gate/up slices. Other
entries retain a checkpoint copy for the regular loader. A stale direct
baseline requires a full resync. Restart the sync session when changing
modes. FP8 sync is unsupported with delta codecs.

For GPU buckets with at least 1,048,576 BF16 elements, `auto`, `index32`
and `bitmap` use a block count and prefix sum. A second pass emits the
wire bytes in checkpoint order without materializing an element mask or
a list of 64-bit indices. One host count read determines the payload size.

Buckets with at least four contiguous, unsharded, non-overlapping direct
destinations can share one GPU scatter launch. The receiver builds the
address table locally from the full update and rechecks the layout before
using it. Contiguous TP1 QKV and gate/up slices share this path after
checking their offsets and disjoint spans. Mixed buckets and TP splits
retain their per-entry loader.

Direct writes can reduce receiver snapshot memory even when latency is
limited by packing or collective waits. Compare against the same codec
with direct writes disabled before enabling it for a workload.

### Experimental training-side TP diff

For a single dense `megatron_native` TP group in global rank order, set
`weight_sync.rdma.local_diff: true` with `codec: index32`. This requires
BF16 export, complete KV groups on each TP rank and the ATOM Ray RDMA
backend. Leave export integrity mode and FP8 disabled. The default stays
off. This path keeps the actor allocator cache across sends, which may
increase reserved memory. It does not change optimizer communication.

Each actor uses its local GPT bridge to split GQA and gate/up, retaining
one packed local baseline per bucket. Rank zero owns replicated tensors.
Ranks exchange lengths and gather padded patches to rank zero, which maps
row and column positions into sorted checkpoint indices for the existing
rollout broadcast. A missing acknowledged baseline on any rank or a dense
update forces the entire bucket through a full gather. Initial sync still
transfers all weights. The sender gather timer includes local packing,
diff, TP communication and sorting in this mode.
