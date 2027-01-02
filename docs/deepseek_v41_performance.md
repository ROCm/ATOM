# DeepSeek-V4.1 cache format and graph execution

V4.1 reuses ATOM's V4 attention, MoE and graph execution infrastructure.
Model arithmetic, cache representation and execution policy have separate
owners. See [the runtime guide](deepseek_v41_runtime.md) for configuration
admission and [the model recipe](../recipes/DeepSeek-V4.1-Flash.md) for launch
commands.

## Shared V4 primitives

Target and draft use `atom.model_ops.layernorm.RMSNorm` for attention and FFN
inputs, Q/KV, index keys and compressor output. Eligible fused FP8 layers
combine Q/KV normalization with KV RoPE, quantization and window storage in
`norm_rope_quant_window`; Q rotation belongs to fused attention. The unfused
path retains `DualRMSNormMXFP8` followed by `rope_quant_window` (or the
per-token/BF16 normalization required by its projections). Other forward
RoPE uses AITER's `rope_cached_positions_fwd_inplace`; the V4.1 adapter
supplies its positions, rotary lanes and YaRN cache. V4.1 does not apply V4's
weightless per-head Q normalization.

Dense projections use native FP8 microscaling with FP32 accumulation. On
gfx950 their 32x32 FP8 weights are (16, 16)-shuffled at load for AITER's
preshuffled group32 GEMM, a FlyDSL kernel with its own tuned table
(`ATOM_GROUP32_WEIGHT_PRESHUFFLE=0` keeps checkpoint bytes). The
grouped `wo_a` output projection keeps its FP8 weight and 32x32 e8m0 scale:
fused attention writes the inverse-rotated MXFP8 (1x32) input directly.
On the unfused path, AITER's `inverse_rope_group_quant` performs that step
against the BF16 RoPE table. Both feed the existing preshuffled grouped
`wo_a` GEMM, including its fused output quantization when supported.
Where `wo_a` runs in BF16 (no group32 FP8 GEMM), the inverse RoPE runs in
place and `wo_a` is one bmm; on the 80-CU MI308X one decode row does both in
a single AITER launch (`inverse_rope_group_gemv`).
Delayed mHC uses AITER stages.

Native group32 FP8 linears need an AITER build with
[ROCm/aiter#8086](https://github.com/ROCm/aiter/pull/8086); an older one fails
at model build. `native_quant_linear` still carries a compatibility FP8 GEMM
for a build without the native group32 interface, which no linear reaches. It
keeps two pipeline stages, including its four-way packed-K layout.
Triton 3.7's async LDS load can lose the neutral scale for masked K/N tails,
including the TP2 shared-expert down projection at K=1152. The packed kernel
loads weight scales from bounded addresses and explicitly selects E8M0 code
127 for padding, preserving the scale value without disabling the pipeline.
This handling also applies inside FULL graph execution.

V4/FusedMoE owns expert activation formats, routing-weight placement, GEMM
dispatch, shared-expert overlap and expert-parallel exchange. V4.1 supplies
its image routing bias through the shared `mm_topk` operator; see
[image routing](deepseek_v41_vision.md#routing-and-engram).

## Request metadata

Request metadata reuses V4's persistent `CpuGpuBuffer` storage, token-layout
helpers and state-slot publisher. V4.1 consumes `v4_meta_state_slot_out`.
Pool-slot conversion belongs to the cache geometry.

Actual request and token counts are `scheduled_bs` / `scheduled_tokens`;
execution capacities are `running_bs` / `running_tokens`. Block-table stride
and buffer addresses remain fixed across steps. Padding tokens carry V4's
`-1` request-ID sentinel; padding requests have zero query length.

## Cache format and attention boundary

The main pool accepts `kv_cache_dtype="fp8"` (the deployed configuration),
`"bf16"` or `"fp4"`. The index plane is independent: `index_cache_dtype="fp8"`
(default; E4M3 with a per-key power-of-two scale) or `"fp4"` (values and
scales in two planes, `index_plane.py`).

| Region | FP8 main-pool configuration | BF16 main-pool configuration | FP4 main-pool configuration |
|---|---|---|---|
| Main KV, 512 dimensions | MXFP8: separate E4M3 data and E8M0 scale planes, group 32 (512 + 16 B per logical row) | BF16 | Separate E2M1 FP4 data and E4M3 scale planes, group 16 (256 + 32 B per logical row) |
| SWA, 512 dimensions | Same MXFP8 planes | BF16 | Separate E4M3 data and E8M0 scale planes, group 32 |
| Index keys, 128 dimensions | Per `index_cache_dtype` | Per `index_cache_dtype` | Per `index_cache_dtype` |

Each quantized CSA source and each layer's SWA source exposes contiguous
data and scale planes. The 528 B MXFP8 cost is a logical row's total across
those planes, not an interleaved physical row stride. CSA and SWA have
independent row spaces; prefill stages the batch's rings followed by current
KV in the SWA source, while decode reads the persistent ring directly.

The FP8 pool holds 1.84x the rows of the BF16 one. Its sources use int32 row
indices, and attention reads the data and scale planes as they are stored:
eligible native and vLLM plugin layers use AITER's
`fused_norm_rope_attn_rope_cast` by default. It takes raw BF16 Q, fuses Q
RoPE/quantization and sparse attention, and writes inverse-rotated MXFP8
output into caller-owned data/scale planes. ATOM requires MXFP8 Q latents,
eight-head output groups and a quantized `wo_a`. AITER's public
`is_fused_norm_rope_attn_rope_cast_supported` query owns device, shape and
RoPE support; ATOM caches its answer per layer for that metadata.
FP4PTPC, BF16 projections and other ineligible FP8 layers retain explicit
query quantization and AITER's `mla_sparse_prefill_v41`
(`fp8_attention.sparse_attn_v41_paged_2src`) over the same pool and window,
prefill and decode alike.

Where AITER's MXFP8 sparse attention does not serve the device (gfx942 today;
AITER's `get_mla_sparse_prefill_v41_backend` decides, through
`fp8_attention.native_fp8_attention_on`), the cache hands out no MXFP8 query
and these layers attend with the BF16 query over the same MXFP8 planes
(`fp8_attention.sparse_attn_v41_paged_2src_bf16`). Split-KV launches and graph
capture use a Triton kernel that decodes the MXFP8 rows in registers. A
full-width prefill decodes the rows it names once into bounded BF16 scratch
and runs V4's BF16 sparse attention; past the bound it takes the in-register
kernel. The SGLang bridge still refuses FP8 KV on such a device. FP8 KV stays
opt-in.

These paths describe the ordinary attention forward; eligible Mono decode has
its own execution path.

The index writer stores scales as FP32 in preshuffled tiles. Global owner
regions share block IDs while keeping separate index planes. FP32 compressor
tails and committed Engram histories retain their precision and checkpoint
semantics. `V41PoolGeometry` declares allocation sizes, alignment and image
layout identity; memory planning and checkpoint copies use those declarations.

For FP4 KV, `ATOM_DSV41_A8W4_ATTN=auto` (the default) asks AITER whether
the live query can use A8W4 over NVFP4 CSA and MXFP8 SWA planes. On eligible
gfx950 configurations, OPUS takes prequantized MXFP8 Q and returns BF16.
On eligible gfx1250 configurations, `mla_sparse_prefill_v41_fused` takes raw
BF16 Q and RoPE tables and writes inverse-rotated MXFP8 output for the grouped
projection. `ATOM_DSV41_A8W4_NORM_ROPE=1` (the default) folds KV RoPE and
quantization into the dual RMSNorm for supported layers and caches. Set it to
`0` to keep the separate KV preparation launch. `ATOM_DSV41_A8W4_ATTN=off`,
or an ineligible query/backend, uses the BF16 adapter.

On that adapter, `packed_rows.py` decodes selected plane rows, and
`packed_attention.py` uses bounded BF16 scratch and
passes ordinary int32 row indices to V4 attention. Prefill keeps the current
chunk in BF16; decode preserves V4's batch size and split-K dispatch. Neither
path materializes the entire historical main KV pool.

On the BF16 pool (and on the FP8 pool through its MXFP8 twin above), decode
attention reads two sources (`sparse_attn_v4_paged_2src`): the selection from
the pool, and the window
through the layer's own ring (`ring_view`), whose rows are one list shared by
every layer. An index group's layers share one selection plane. The OPUS kernel
splits each token's keys across blocks when the step has too few tokens to
fill the GPU.

A compressed main row is written by the compressor's own kernel
(`fused_compress_attn`) in the pool's row format: BF16, or on the FP8 / FP4
pools (`quant_mode` "planar_fp8" / "planar_fp4") the row rounded to BF16 and
quantized by `quantize_fp8` / `quantize_fp4`'s rule into separate data and
scale planes. The
kernel resolves each plan row's PAGE through the block table; padding rows are
skipped on the device, including during graph replay.

## Graph ownership

Use `CompilationConfig(level=0, cudagraph_mode=CUDAGraphMode.FULL)` with
`enforce_eager=False` for whole-forward decode capture. The existing runner
owns one target graph per `(batch size, query bucket)`. Non-speculative decode
replays one target graph; DSpark additionally replays its request-count-keyed
draft graph. Prefill and host Engram lookup stay outside these graphs.

Capture and replay use the forward's declared execution capacity. Compression
plans have fixed capacity and sentinel-filled tails. Host cursor publication
occurs during input preparation, since replay does not execute Python.
`BatchStep.begin_forward` clears derived per-forward tensors before capture.

Startup capture uses the serving allocation and block 0 for synthetic
requests. The runtime validator checks that capture preserves live cache pages.
`TR_HYBRID` is also accepted by the runtime; development and validation use
level 0, and broader compiler support remains outside the supported scope.

## Memory and numerical limits

The FP4 index plane packs the scorer's FP32 logits: each row as long as its own
visibility, aligned, in one buffer sized from the PAGE pool the memory budget
can hold rather than from the model length. A step whose rows overflow that
buffer -- requests sharing a prefix the pool stores once -- runs eagerly,
scored in bands, instead of from a decode graph. The FP8 plane
keeps a plane band at the int32 addressing limit, which can require nearly
8 GiB, plus its tile tables; reserve scratch headroom for it when sizing
long-context workloads. Quantized queries and selection workspace occupy memory
beside either.

A Reindex layer scores `candidate_topk_blocks` blocks rather than the whole
context: the index plane is paged at `candidate_block_size`, so the candidate
source's list is the scorer's block table. Compaction clamps the last kept
block's visible span to one block, so its context stays within the actual
kept count even if selection omits the newest block. Candidate ranking still
pins the newest block independently.

Cache packing and expert activation quantization affect numerical behavior.
Native FP8/FP4 execution does not promise bitwise equality with an all-BF16
implementation or the mathematical reference. Validate quality for the chosen
cache format, batch shape and workload. Image quality limitations are described
in [the vision guide](deepseek_v41_vision.md#current-limitations); speculative
execution has [separate constraints](deepseek_v41_dspark.md#current-limitations).

For throughput and latency, use the standard benchmark in
[the serving guide](serving_benchmarking_guide.md) with matched request lengths,
concurrency, cache configuration and graph mode. Include warmup and repeated,
alternating runs. Cache capacity savings and isolated kernel timings do not
establish end-to-end serving speedups.
