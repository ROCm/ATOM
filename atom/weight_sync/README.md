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
serve as the next base. With any delta codec, **training rank 0 retains
the previous eligible BF16 buckets on its GPU between updates**. Budget
roughly two extra bytes per exported BF16 element on that rank, even with
direct writes. The wire payload size does not determine this allocation.
On Qwen3-30B-A3B the snapshot added about 61 GB. A run that fit with full
sync ran out of memory during the next training step at 16,384 tokens
per GPU. Check training peak memory after the seed before enabling deltas.
Keep `codec: full` if the snapshot would reduce the training token budget.

To verify the first sync, set `weight_sync.check_initial_update: true`
(default `false`) on a fresh, awake rollout loaded from the same checkpoint.
The check hashes reloadable parameters, inverts their bytes while generation
is paused, then verifies the restored contents, worker identities and rank
coverage after the update. It is independent of the codec. This is an
AtomRL RDMA check and does not expose a vLLM HTTP checker endpoint.

Full and sparse publication share the same training export. The training
engine handles resharding and streams complete, named Hugging Face (HF)
tensors to the sender. The sender packs these tensors into buckets before
computing a diff. Sparse positions refer to the HF bucket layout. Only
the rollout loader maps them to inference shards.

* `auto` chooses 32-bit indices or a bitmap by byte count. Both store the
  new BF16 words. `index32` and `bitmap` force the representation.
* `gap_delta` stores position gaps and modular differences of 16-bit words
  with escapes for large values. No floating-point rounding is involved.
* `gap12d4` packs a positive gap and a signed word difference into one
  16-bit pair. Gaps start relative to position -1. The upper 12 bits
  hold 1 through 4095, the lower four hold -7 through 7 except zero.
  A zero field consumes the next value from its own escape stream.
  The payload is an int32 count, that many pairs, then int32 gaps and
  int16 differences in encounter order, without padding. The decoder
  checks the exact lengths, canonical escapes and bounds before writing.
* `compact` uses the bitmap when it costs less than the index array.
  Otherwise it tries `gap12d4` and keeps `index32` when the packed pairs
  and escapes save no bytes. This is a size heuristic. Extra GPU work
  and synchronization can outweigh bandwidth savings on fast links.
* Unchanged buckets use a skip token. Mixed-dtype buckets use the raw path.
  Dense changes fall back to full buckets when compression saves no bytes.

With `direct_sparse: false`, the receiver reconstructs full buckets.
With it enabled, eligible contiguous BF16 parameters serve as their own
baseline. The loader maps checkpoint positions to local rows, columns,
packed Q/K/V (including replicated KV heads) and gate/up slices. Other
entries retain a checkpoint copy for the regular loader. Adjacent fallback
tensors share a private snapshot when their byte ranges are contiguous.
The receiver patches and clones each range once, then passes separate
tensor views to the regular loader. Expert routing, coverage checks and
the fence before each resident write stay in the loader. A stale direct
baseline requires a full resync. Restart the sync session when changing
modes. FP8 sync is unsupported with delta codecs.

For native unquantized BF16 experts at inference TP1/EP1, the direct
loader can group regularly spaced views from one checkpoint allocation.
Each projection uses its explicit expert IDs, including interleaved
training ranks. Each grouped write waits for readers. The normal
per-expert coverage and final layout conversion still run. Irregular
storage, padding, custom loaders and unsupported mappings fall back
to the original per-tensor path before any write in that group.

For GPU buckets with at least 1,048,576 BF16 elements, `auto`, `index32`
and `bitmap` use a block count and prefix sum. A second pass emits the
wire bytes in checkpoint order without materializing an element mask or
a list of 64-bit indices. One host count read determines the payload size.
The large-bucket `gap12d4` path shares that count and compaction pass,
then looks up the old words at changed positions and packs the escapes.

Buckets with at least four contiguous, unsharded, non-overlapping direct
destinations can share one GPU scatter launch. The receiver builds the
address table locally from the full update and rechecks the layout before
using it. Contiguous TP1 QKV and gate/up slices share this path after
checking their offsets and disjoint spans. Mixed buckets and TP splits
retain their per-entry loader.

Direct writes can reduce receiver snapshot memory even when latency is
limited by packing or collective waits. Compare against the same codec
with direct writes disabled before enabling it for a workload.
