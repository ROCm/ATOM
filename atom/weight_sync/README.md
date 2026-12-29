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

Direct writes can reduce receiver snapshot memory even when latency is
limited by packing or collective waits. Compare against the same codec
with direct writes disabled before enabling it for a workload.
