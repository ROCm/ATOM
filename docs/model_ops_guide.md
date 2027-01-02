# ATOM model operations guide

ATOM (AiTer Optimized Model) wraps AITER kernels with model-level abstractions for LLM inference on AMD ROCm/HIP GPUs. This guide documents every operator class in `atom/model_ops/`, their AITER kernel mappings, quantization paths, and fused kernel chains.

## Quick reference

| ATOM Class | File | AITER Kernel / Import | Purpose |
|---|---|---|---|
| `LinearBase` | `linear.py` | `tgemm.mm`, `gemm_a8w8`, `gemm_a8w8_bpreshuffle`, `gemm_a8w8_blockscale_bpreshuffle`, `gemm_a4w4` | Quantized linear dispatch |
| `ColumnParallelLinear` | `linear.py` | (inherits `LinearBase`) | Column-sharded TP linear |
| `RowParallelLinear` | `linear.py` | (inherits `LinearBase`) | Row-sharded TP linear |
| `QKVParallelLinear` | `linear.py` | (inherits `ColumnParallelLinear`) | Fused Q/K/V projection |
| `MergedColumnParallelLinear` | `linear.py` | (inherits `LinearBase`) | Merged gate+up projection |
| `Attention` | `base_attention.py` | `unified_attention_with_output_base` (custom op) | Unified attention entry |
| MHA `Attention` | `attention_mha.py` | `flash_attn_varlen_func`, `pa_fwd_asm`, `pa_persistent_fwd`, `pa_decode_gluon` | Multi-head attention |
| `MLAAttention` | `attention_mla.py` | `mla_decode_fwd`, `concat_and_cache_mla`, `fused_qk_rope_concat_and_cache_mla` | Multi-head latent attention |
| Shared DSA indexer scorer | `indexer/` | `deepgemm_fp8_paged_mqa_logits`, `fp8_mqa_logits`, `flydsl_pa_mqa_logits_fp4`, `pa_mqa_logits_mxfp4`, `top_k_per_row_decode`, `top_k_per_row_prefill` | Scoring and top-k for every DSA indexer (DeepSeek-V3.2 / GLM-5.x, GLM-5.3 kpool, DeepSeek-V4, V4.1): the attention builder publishes a step's rows once (`attn_metadata.index_rows`: `fp8_rows`, `fp4_rows`, `concat_rows`, a DCP or TP rank's share by `RowSplit`) cut to its logits plane (`LogitsWorkspace`), and a model calls `score_topk` against its cache (`IndexCache`) |
| DSA FP4 index cache | `sparse_indexer_fp4.py` | `indexer_qk_rope_quant_and_cache` | FP4 (E2M1 + e8m0) index-cache geometry and the DSA FP4 predicate |
| `Fp4MqaRaggedMetadata` | `fp4_mqa_ragged_metadata.py` | `make_fp4_mqa_plan` | FP4 MQA scoring's ragged rows (DeepSeek-V4, V4.1, V3.2 decode and its DCP shard): rows grouped into sequences (`query_start_loc`, `max_qlen`, block tables, `pages_per_block`), each row's bound, and their shape-only launch plan |
| `pack_row_selections` | `attentions/selection_pack.py` | Triton `_pack_selections_kernel` | Sparse MLA's MTP draft steps 1+ reuse step 0's top-k: chosen rows' selections packed in place to the front of the sparse index buffer, one program a sequence, each waiting on its predecessors' published lengths (an epoch-tagged flag, so eager-only) |
| `FusedMoE` | `moe.py` | `aiter.fused_moe.fused_moe`, `asm_moe` | Mixture of experts |
| `RMSNorm` | `layernorm.py` | `rmsnorm2d_fwd`, `rmsnorm2d_fwd_with_add`, `fused_add_rmsnorm_pad` | RMS normalization |
| `LayerNorm` | `layernorm.py` | `layernorm2d_fwd`, `layernorm2d_fwd_with_add` | Layer normalization |
| `GemmaRMSNorm` (per_1x32 FP8 mode) | `layernorm.py`, `gemma_rmsnorm_mxfp8.py` | Triton `_gemma_rmsnorm_mxfp8_kernel` | Gemma RMSNorm (`x * (1 + w)`, optional residual add) writing the MXFP8 input (E4M3 values, an E8M0 scale per 32 columns) of the native 1x32 FP8 linear it feeds; opted into with `mxfp8_out=True` and a per_1x32 FP8 quant config (a DSpark draft passes `mxfp8_input_config(linear)`); a per_1x32 config alone keeps the bf16 norm |
| `SiluAndMul` | `activation.py` | `aiter.silu_and_mul` | SiLU gated activation |
| `VocabParallelEmbedding` | `embed_head.py` | `F.embedding` + TP all-reduce | Vocab embedding |
| `ParallelLMHead` | `embed_head.py` | `tgemm.mm` + `tensor_model_parallel_all_gather` | LM output head |
| `shared_peer_embedding` | `peer_embedding.py` | Triton `_peer_embedding_kernel` (HIP IPC) | A vocab-parallel embedding read from each row's owner rank's shard in one launch (a DSpark draft shares its target's). DeepSeek-V4.1's native DSpark draft reads its anchors through it inside the block-state launch (`deepseek_v41/dspark.py` `build_peer_block_state`) and its noise row once, never through the custom all-reduce |
| `VerifyHead`, `ShardedPicks`, `ArgmaxVerifyHead`, `argmax_lm_head` | `verify_head.py`, `lm_head_argmax.py` | `tgemm.mm` + Triton `_lm_head_argmax_pack_kernel` | What `ModelRunner` asks of a verify head after the forward (`VerifyHead.verify_step` selects picks or the V4.1 mono head's fused probability-ratio verify), a vocab-sharded head's picks (`ShardedPicks`), and a drafted model's Triton verify head (`ArgmaxVerifyHead`, behind the shared mono LM head launch `atom/mono/lm_head` where that serves): each row's id over the vocab shards (greedy, or a temperature row's Gumbel-max sample) and the verify on them, in place of the logits' gather, the sampler and the rejection sampler |
| `IdVerifiers`, `IdVerifier`, `VerifyOutput`, `HeadTemperatureSampling` | `verify_ids.py` | Triton `_verify_ids_kernel` | A verify's output ids and spec status from a head's ids (exact match, or forced acceptance), at fixed addresses per width, and the step's sampling parameters. The mono head prepares one verifier per scheduled width admitted for picks or ratio, including widths absent from graph warmup. |
| `RotaryEmbedding` | `rotary_embedding.py` | `aiter.rope_cached_positions_2c_fwd_inplace` | Rotary position embedding |
| `Sampler` | `sampler.py` | `aiter.mixed_sample_outer_exponential`, `aiter.ops.triton.fusions.fused_mixed_sample.fused_mixed_sample`, `aiter.ops.triton.topk.topk`, `aiter.ops.triton.softmax.softmax` | Token sampling |
| `RejectionSampler` | `rejection_sampler.py`, `verify_kernels.py`, `spec_sampling/verify/` (`ratio_verify.py`, `softmax_tile_stats_from_logits.py`, `renorm/top_k_top_p_renorm_from_tile_stats.py`, `renorm/pending_floor_helper_ctas.py`, `floor_bin_counts.py`, `pending_floor_queue.py`, `chain_speculative_sampling_from_renorm.py`) | Triton `rejection_greedy_sample_kernel`, FlyDSL `softmax_tile_stats` / `top_k_top_p_renorm` and `chain_speculative_sampling` (with the floor counts' helper CTAs), Triton `rejection_relaxed_sample_kernel`, `rejection_synthetic_sample_kernel` | Speculative decoding |
| `apply_packed_bitmask` | `triton_structured_output.py` | Triton packed-bitmask kernel | JSON grammar masks on selected target logits |
| `constrain_logits`, `advance_states` | `triton_required_channel.py` | Triton `_constrain_logits_kernel`, `_advance_states_kernel` | `tool_choice="required"` channel mask (Kimi-K3) |

## AITER integration overview

ATOM is a thin model-level inference engine. Every compute-heavy operation delegates to an AITER kernel. The general pattern is:

1. An ATOM `nn.Module` owns model weights and configuration.
2. Its `forward()` method selects the appropriate AITER function based on quantization type, parallelism settings, and phase (prefill vs. decode).
3. Results are optionally reduced across tensor-parallel (TP) or data-parallel (DP) groups.

### AITER kernel mapping table

| ATOM Wrapper | AITER Function / Import Path | Backend Type |
|---|---|---|
| `LinearBase.forward` (No quant) | `aiter.tuned_gemm.tgemm.mm` | hipBLASLt |
| `LinearBase.forward` (per_Tensor FP8) | `aiter.tuned_gemm.tgemm.mm` with scales | hipBLASLt |
| `LinearBase.forward` (per_Token INT8) | `aiter.gemm_a8w8` | CK |
| `LinearBase.forward` (per_Token FP8) | `aiter.gemm_a8w8_bpreshuffle` | CK |
| `LinearBase.forward` (per_1x128 FP8) | `aiter.gemm_a8w8_blockscale_bpreshuffle` | CK |
| `LinearBase.forward` (per_1x32 MXFP4) | `aiter.gemm_a4w4` | CK |
| MHA prefill | `aiter.flash_attn_varlen_func` | ASM / CK |
| MHA decode (ASM) | `aiter.pa_fwd_asm` | ASM |
| MHA decode (persistent ASM) | `aiter.pa_persistent_fwd` | ASM |
| MHA decode (Triton) | `aiter.ops.triton.gluon.pa_decode_gluon` | Triton |
| MHA prefill (Triton unified) | `aiter.ops.triton.unified_attention.unified_attention` | Triton |
| MLA decode | `aiter.mla.mla_decode_fwd` | ASM |
| MLA prefill (sglang plugin, dense) | `aiter.mla.mla_prefill_fwd` | ASM |
| MLA KV cache | `aiter.concat_and_cache_mla` | CK |
| RoPE | `aiter.rope_cached_positions_2c_fwd_inplace` | Triton |
| RMSNorm | `aiter.rmsnorm2d_fwd` | CK |
| SiLU+Mul | `aiter.silu_and_mul` | CK |
| TopK routing | `aiter.topk_softmax`, `aiter.grouped_topk`, `aiter.biased_grouped_topk` | CK |
| Sampling | `aiter.mixed_sample_outer_exponential` | CK |
| FusedMoE | `aiter.fused_moe.fused_moe` | CK |
| ASM MoE | `aiter.fused_moe_bf16_asm.asm_moe` | ASM |
| Quantization | `aiter.get_hip_quant(QuantType)` | CK / Triton |

## Linear operations

All linear layers inherit from `LinearBase` in `atom/model_ops/linear.py`.

### Class hierarchy

```text
LinearBase (nn.Module)
  +-- ReplicatedLinear          # No TP sharding
  |     +-- MergedReplicatedLinear
  +-- ColumnParallelLinear      # tp_dim=0, shard output
  |     +-- QKVParallelLinear   # Fused Q/K/V with per-head sharding
  +-- MergedColumnParallelLinear # tp_dim=0, merged gate+up
  +-- RowParallelLinear          # tp_dim=1, shard input, optional all-reduce
```

### Quantization dispatch

`LinearBase.forward()` dispatches to different GEMM kernels based on `QuantType`:

| `QuantType` | Weight dtype | GEMM Kernel | Scale Shape |
|---|---|---|---|
| `No` | BF16/FP16 | `tgemm.mm` (hipBLASLt) | None |
| `per_Tensor` | FP8 | `tgemm.mm` with `scale_a`, `scale_b` | `[num_partitions, 1]` |
| `per_Token` (INT8) | INT8 | `gemm_a8w8` | `[output_size, 1]` |
| `per_Token` (FP8) | FP8 | `gemm_a8w8_bpreshuffle` | `[output_size, 1]` |
| `per_1x128` | FP8 | `gemm_a8w8_blockscale_bpreshuffle` | `[ceil(N/128), ceil(K/128)]` |
| `per_1x32` | MXFP4 (`fp4x2`) | `gemm_a4w4` (preshuffled: K a multiple of 256, see MXFP4 K alignment) | `[N, ceil(K/32)]` (e8m0) |

When `x_scale` is not provided, the input is dynamically quantized via `get_hip_quant(quant_type)`.

### Tensor parallel sharding

- **ColumnParallelLinear** (`tp_dim=0`): Shards weight rows (output dimension) across GPUs. Each GPU owns `output_size / tp_size` rows.
- **RowParallelLinear** (`tp_dim=1`): Shards weight columns (input dimension). If `reduce_results=True`, output is all-reduced across TP group.
- **QKVParallelLinear**: Extends `ColumnParallelLinear` with per-head sharding. Q heads are evenly divided; KV heads are either divided or replicated when `num_kv_heads < tp_size`.
- **MergedColumnParallelLinear**: Handles gate and up projections merged into a single weight with `output_sizes` as a list (e.g., `[intermediate_size, intermediate_size]`).

### Weight processing

After loading, `process_weights_after_loading()` handles:
- **e4m3fn to e4m3fnuz normalization** (AMD FP8 format conversion).
- **Weight reshuffling** via `shuffle_weights()` for pre-shuffled GEMM kernels.
- **Scale reshuffling** via `fp4_utils.e8m0_shuffle()` for MXFP4 block scales.
- **MXFP4 K alignment**: a preshuffled MXFP4 weight must have K a multiple of 256 (`MXFP4_PRESHUFFLE_K_ALIGN`); the preshuffled GEMMs walk K in 256-wide steps and do not mask a tail. A `gate_up -> act -> down` MLP whose per-rank intermediate is unaligned pads it as a pair, like MoE's `intermediate_pad`: pass `mxfp4_k_pad_align(quant_config, down_prefix)` as `output_pad_align` to `MergedColumnParallelLinear` and `input_pad_align` to `RowParallelLinear`. Only a pair that is MXFP4 or bf16 in the checkpoint is padded (a bf16 pair may be quantized online; its zeroed rows quantize to zero): the padded parameters are zeroed when allocated, and every load path writes the real shard at the front of its padded slot (requires `act(0, 0) == 0`). A padded layer requantized online from a quantized source (NVFP4, FP8), or a static pair whose halves aren't both MXFP4 or bf16, is refused at construction. Any preshuffled MXFP4 weight still unaligned is refused here at load. Exempt: the gfx1250 32x4 scale layout, whose kernels take K % 128 (`mxfp4_k_pad_align` pads to 128 there), and `ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1`, whose GEMM reads the raw layout. A refused layer can be kept out of MXFP4 (online quant: `exclude_layer`).
- **Per-tensor requantization** via `requantize_with_max_scale()` when multiple output partitions have separate scales.

## Attention operations

### Base: `Attention` (`base_attention.py`)

The top-level `Attention` class in `base_attention.py` is a dispatcher. It:

1. Selects the backend via `get_attn_backend()` from `atom/utils/selector.py`.
2. Instantiates the backend's implementation class (`impl_cls`).
3. Registers itself in `compilation_config.static_forward_context` under `layer_name`.
4. On `forward()`, calls `torch.ops.aiter.unified_attention_with_output_base`, which is a custom op decorated with `@mark_spliting_op` — this prevents `torch.compile` from tracing into attention internals, enabling full-graph capture.

Backend selection logic (in `selector.py`):

| Condition | Backend Class | Implementation |
|---|---|---|
| `use_mla=True` | `AiterMLABackend` | `MLAAttention` from `attention_mla.py` |
| `use_mla=False` | `AiterBackend` | `Attention` from `attention_mha.py` |

### Multi-head attention (`attention_mha.py`)

The MHA `Attention` class handles standard models (Llama, Qwen3, Mixtral, etc.).

**Forward flow:**

1. Reshape Q, K, V to `[num_tokens, num_heads, head_dim]`.
2. Apply RoPE + KV cache write via `rope_cache()`.
3. Dispatch to the appropriate backend via `dispatch_backend()`.

**RoPE + KV cache paths:**

| Condition | Kernel Chain |
|---|---|
| `q_norm` + `k_norm` + `rotary_emb` present | `fused_qk_norm_rope_cache_quant_shuffle` (single fused kernel for QK norm, RoPE, cache write, optional FP8 quant) |
| Triton path (`sliding_window != -1` or `head_dim != 128`) + `rotary_emb` | `fused_qk_rope_reshape_and_cache` (Triton fused RoPE + reshape + cache) |
| ASM path + `rotary_emb` | `rotary_emb(position, q, k)` then `reshape_and_cache` or `reshape_and_cache_with_pertoken_quant` |

**Attention dispatch:**

| Phase | Condition | Method | AITER Kernel |
|---|---|---|---|
| Prefill | Always | `prefill_attention` | `aiter.flash_attn_varlen_func` |
| Decode | `ATOM_USE_UNIFIED_ATTN` and `block_size == 256` | `paged_attention_persistent_asm` | `aiter.pa_persistent_fwd` |
| Decode | past a paged kernel's envelope, or `ATOM_USE_UNIFIED_ATTN` / `use_flash_layout` | `paged_attention_unified` | `aiter.ops.triton.unified_attention` |
| Decode | `use_triton_attn=True` | `paged_attention_triton` | `torch.ops.aiter.pa_decode_gluon` |
| Decode | Default | `paged_attention_asm` | `aiter.pa_fwd_asm` |

The `use_triton_attn` flag is set when `sliding_window != -1` or `head_dim != 128`.

Both paged kernels stop short of unified, at different points, and drafting
multiplies the query group into both limits (`base_attention.py`):

| Kernel | Envelope | Past it |
|---|---|---|
| gluon | `query_length <= 4` and `next_pow2(qlen) * max(16 // next_pow2(qlen), next_pow2(ratio)) <= 64`, where `ratio = q_heads / kv_heads` | no layout arm; Triton fails to compile |
| `pa_fwd_asm` | `qlen x q_heads/kv_heads <= 16` | `get_heuristic_kernel` silently re-runs with `mtp=1` |

`_dispatch_decode` is the single place that answers this; the runners do not
re-decide. Unified carries one descale for the whole tensor, so a per-token
quantized layer routed there raises rather than returning wrong numbers.

### Multi-head latent attention (`attention_mla.py`)

`MLAAttention` implements DeepSeek's MLA with a compressed KV representation. Key data structures:

```python
@dataclass
class MLAModules:
    q_lora_rank: Optional[int]
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    qk_head_dim: int
    v_head_dim: int
    rotary_emb: torch.nn.Module
    q_proj: Optional[torch.nn.Module]
    kv_b_proj: torch.nn.Module
    o_proj: torch.nn.Module
    indexer: Optional[torch.nn.Module]
```

**Forward flow:**

1. If prefill and not sparse: Standard MHA-style prefill with `flash_attn_varlen_func`, preceded by `kv_b_proj` GEMM to produce K_nope and V from compressed `kv_c_normed`.
2. Otherwise: Fused Q projection + K up-projection via batched FP8/FP4 BMM (`_q_proj_and_k_up_proj`), then:
   - `fused_qk_rope_concat_and_cache_mla` writes to KV cache.
   - Decode: `mla_decode_fwd` (ASM persistent MLA kernel).
   - Prefill (sparse): `mla_decode_fwd` with one query token per row, for every KV dtype; persistent except the non-persistent DCP sparse prefill. BF16 rows are planned whole, so a row's output does not depend on its batch.
3. V up-projection + O projection via batched BMM (`_v_up_proj_and_o_proj`).

**Decode query-head width.** A rank with fewer query heads than the decode dispatches pads its query with zero heads (`padded_num_heads`, dropped again after the kernel). `mla_dense_min_query_heads` is the one model-level floor: `MLAAttention` pads to it and `AiterMLAMetadataBuilder` plans the step's single `work_*` plan for it. It is 16, or 12 on a rank with exactly 12 heads (Kimi-K3 at `-tp 8`, which then decodes unpadded) when all of these hold:

- ATOM measured 12 heads faster: an fp8 KV cache at an 8-token verify (`_MLA_NARROW_QLEN`; Kimi-K3's interactive band, DSpark 7). The MI355X numbers are in the comment on `_MLA_NARROW_QLEN` in `atom/model_ops/attention_mla.py`.
- The decode is the one the builder plans for: native ATOM (not the vLLM, SGLang or RTP-LLM plugins, whose builders plan the decode themselves), no indexer (`has_mla_indexer`; every layer of such a model, dense or sparse, keeps 16), no DCP, neither the Triton MLA decode (`ATOM_USE_TRITON_MLA`) nor the shuffled KV layout (`ATOM_MLA_KV_SHUFFLED`), and persistent by `mla_decode_is_persistent`, the predicate `MLAAttention.decode_is_persistent` uses (so page size 1).
- ATOM asks `aiter.ops.attention.get_mla_decode_shape_support` about that decode, described as `_forward_decode` calls `mla_decode_fwd`, and it answers native and supported at 12 heads.

Anything else keeps 16, including a bf16 KV cache (not measured), decoding without speculation, any other verify width, and any other head count on a rank (fewer than 12 heads still pad to 16).

**Batched GEMM backends for MLA projections:**

| Condition | Kernel |
|---|---|
| `ATOM_USE_TRITON_MXFP4_BMM=True` | `batched_gemm_a16wfp4` (Triton FP4 BMM) |
| Default | `batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` (Triton FP8 BMM) |

**Prefill GEMM optimizations** (for `kv_b_proj`):

| Condition | Kernel |
|---|---|
| `ATOM_USE_TRITON_GEMM=True` + FP4 weights | `fused_gemm_afp4wfp4_preshuffle_split_cat` (GEMM + split K/V + cat rope in one kernel) |
| `ATOM_USE_TRITON_GEMM=True` + FP8 weights | `fused_gemm_a8w8_blockscale_preshuffle_split_cat` |
| Default | `kv_b_proj(kv_c_normed)` then manual split + cat |

### Native QSA sparse decode (`qwen4_exp/ops/qsa.py`)

`qsa_sparse_paged_gqa` applies MI308X (`aiter.jit.utils.chip_info.is_mi308x()`)
tuning to BF16 KV decode/verify (`num_decode_requests` supplied) when
`topk >= 1024` and `rows * kv_heads > 64`. Under that single condition it loads
K/V through L1 (`cache_modifier=""`) for reuse across overlapping speculative
selections and grouped query heads, and selects 8 automatic KV splits for
`rows * kv_heads <= 512` (larger grids keep L1 with the generic 1 split and no
partial-output buffer). Prefill, FP8 KV, smaller grids, narrower selections and
other devices keep `.cg` K/V loads and the generic CU-occupancy heuristic; an
explicit `kv_splits` still overrides automatic split
selection. Importing `qsa.py` requires an AITER build with
`aiter.jit.utils.chip_info.is_mi308x` (`ROCm/aiter#9537`, commit `991ed8b6bca8`
or later). Host policy and public-entry launch gating are pinned in
`tests/model_ops/test_qsa_mi308x_decode.py`.

### Backend abstraction (`attentions/backends.py`)

The `AttentionBackend` abstract class defines three required methods:

- `get_name()` — Returns backend identifier string.
- `get_builder_cls()` — Returns the `AttentionMetadataBuilder` subclass.
- `get_impl_cls()` — Returns the attention implementation class.

`CommonAttentionBuilder` provides shared metadata preparation (slot mapping, block tables, cumulative sequence lengths) used by both `AiterBackend` and `AiterMLABackend`. It marshals `block_tables` on every prefill step out to `running_bs`, zero rows past the scheduled requests, whether or not that step also uploads the buffer, because the slot arithmetic in `token_layout/prefill.py` reads the packed table back rather than the batch's ragged rows. A prefill that uploads it (`_prefill_block_table_rows`) uploads `running_bs` rows, like a decode.

### KV cache operations

| Operation | AITER Kernel | Used By |
|---|---|---|
| Standard KV cache write | `aiter.reshape_and_cache` | MHA (BF16 KV) |
| FP8 KV cache write | `aiter.reshape_and_cache_with_pertoken_quant` | MHA (FP8 KV) |
| MLA KV cache write | `aiter.concat_and_cache_mla` | MLA prefill |
| Fused QK RoPE + MLA cache | `aiter.fused_qk_rope_concat_and_cache_mla` | MLA decode |

## Mixture of experts (MoE)

### `FusedMoE` class (`moe.py`)

`FusedMoE` is the top-level MoE module. It handles:
- Expert routing via `select_experts()`.
- Weight creation and quantization dispatch via `quant_method`.
- Tensor/Expert/Data parallelism via `FusedMoEParallelConfig`.
- Optional shared expert fusion and MORI communication.

**Constructor parameters:**
```python
FusedMoE(
    num_experts: int,        # Global number of experts
    top_k: int,              # Experts per token
    hidden_size: int,        # Input hidden dimension
    intermediate_size: int,  # Expert intermediate dimension
    reduce_results: bool,    # Whether to all-reduce output
    renormalize: bool,       # Renormalize routing weights
    use_grouped_topk: bool,  # Use grouped top-k (DeepSeek)
    activation: ActivationType,  # Silu, Gelu, Swiglu, etc.
    ...
)
```

### Quantization methods

`FusedMoE` selects a `quant_method` at construction time:

| Quant Config | Method Class | GEMM Kernel |
|---|---|---|
| `QuantType.No` | `UnquantizedFusedMoEMethod` | `aiter.fused_moe.fused_moe` |
| FP8 (`dtypes.fp8`) | `Fp8MoEMethod` | `aiter.fused_moe.fused_moe` with quant_type |
| FP8 compressed-tensors | `CompressedTensorsFp8MoEMethod` | `aiter.fused_moe.fused_moe` or `asm_moe` |
| MXFP4 (`dtypes.fp4x2`) | `Mxfp4MoEMethod` | `aiter.fused_moe.fused_moe` or Triton `triton_kernel_fused_experts` |

The ASM MoE path (`asm_moe` from `aiter.fused_moe_bf16_asm`) is used by FP8 methods and supports `a16` mode where activations remain in BF16/FP16 while weights are FP8/INT8.

### TopK routing (`topK.py`)

| Routing Function | AITER Kernel | Used For |
|---|---|---|
| `rocm_aiter_topk_softmax` | `aiter.topk_softmax` | Standard top-k (Mixtral) |
| `rocm_aiter_grouped_topk` | `aiter.grouped_topk` | Grouped top-k (DeepSeek) |
| `rocm_aiter_biased_grouped_topk` | `aiter.biased_grouped_topk` | Biased grouped top-k (DeepSeek V3) |

`rocm_aiter_topk_softmax` selects `triton_topk_softmax` for power-of-two routed expert counts from 32 to 512, top-k from 4 to 32, and either no scored shared experts or 1, 2, 4, or 8 sigmoid-scored shared experts. gfx950 keeps its cutoff of 20 rows per effective CU. On gfx942, renormalized routing uses an absolute cutoff of 64 rows at 80 effective CUs; other CU counts keep AITER. This common cutoff covers the measured geometries without extrapolating their different crossovers into a per-CU rule.

The renormalized Triton path matches AITER's output bits, including flushing FP32 subnormal routed weights and shared scores to positive zero on every architecture; both count a NaN logit as -inf (ROCm/aiter#8385), so a row short of finite logits takes distinct ids at weight 0. Without renormalization (gfx950 only) the ids match and the weights agree within the fp32 rounding of the denominator, which the two kernels sum in different orders. Under an `HSA_CU_MASK` set outside ATOM, export `CU_NUM` (the CUs it leaves) at process start: the cutoff counts AITER's cached `get_cu_num()`, which ignores the mask. RapidServe uses its smallest stream's effective CU count.

**Shared expert fusion:** When `is_rocm_aiter_fusion_shared_expert_enabled()` returns `True`, the top-k buffers are extended with shared expert IDs appended after routed expert IDs. This allows shared expert computation to be fused into the same MoE kernel call. The metadata is initialized via `init_aiter_topK_meta_data()`. On a layer EPLB places, the shared expert is fused as a routed expert. Without EPLB, DP + EP on MegaMoE's MoRI dispatch (MoRI v2 with stage 1 not fused, see `ATOM_MEGA_STAGE1_FUSED`) keeps the shared expert separate whatever `ATOM_FUSE_SHARED_EXPERT` says: that dispatch gives wrong output for `LOCAL_REPLICA` shared-expert rows ([ROCm/aiter#8734](https://github.com/ROCm/aiter/issues/8734)); with EPLB on, `FusedMoE` refuses a layer EPLB does not place there, since it would get such rows: use the compact dispatch or run without EPLB. The compact dispatch follows the switch. Under MoRI v1, fusion is wired up only for MXFP4 / NVFP4 routed experts; FP8 MoE models such as DeepSeek-V3 must run with `ATOM_FUSE_SHARED_EXPERT=0`, or `FusedMoE` raises `NotImplementedError`. A gated shared expert (`shared_expert_scoring_func` set, e.g. Qwen3-Next) is refused (`NotImplementedError`) on an all2all-fused MXFP4 layout, whose routing scores no shared column: run without EPLB on the MoRI dispatch with `ATOM_FUSE_SHARED_EXPERT=0` (the RCCL dispatch does not read that switch).

### `FusedMoEParallelConfig`

```python
@dataclass
class FusedMoEParallelConfig:
    tp_size: int       # Tensor parallel size
    dp_size: int       # Data parallel size
    ep_size: int       # Expert parallel size
    tp_rank: int
    dp_rank: int
    ep_rank: int
    use_ep: bool       # Whether expert parallelism is active
    local_ep_size: int # Local EP size (GPUs per node * TP)
```

Key properties:
- `use_all2all_kernels`: `True` when `dp_size > 1`, EP is enabled, and MORI is available.
- `use_mori_kernels`: Always `True` (currently).

### MORI integration (`fused_moe/mori_prepare_finalize.py`)

MORI (MoE Router Infrastructure) provides all-to-all communication kernels for expert parallelism. `MoriPrepareAndFinalize` implements:

- `prepare()`: Dispatches tokens to remote experts via `mori_op.dispatch()`, in the layer's routed-rows wire (MXFP8 with e8m0 scales where the experts take MXFP8, `ATOM_MORI_FP4_DISPATCH` for MXFP4, bf16 otherwise).
- `finalize()`: Combines expert outputs via `mori_op.combine()` and copies results back.

The `FusedMoEModularKernel` orchestrates the prepare-compute-finalize pipeline.

### Routing before the rows move (`fused_moe/routed_rows.py`)

A MoE method splits into `select_experts(layer, x, router_logits)` (logical
routes), `place_experts(layer, topk_weights, topk_ids, gathered)` (the EPLB
remap and load record, the shared column in the layer's expert layout) and
`apply(layer, x, topk_weights, topk_ids, ..., x_scale=None)`. `FusedMoE` routes
on the rank that owns the rows, before any of them move: the MORI dispatch, the
DP gather (DP attention without the all2all kernels), the PCP gather
(`ATOM_PCP_MOE_MERGE`, inside `FusedMoE._run_experts`) and the comm-fused DPA
gather all carry top-k weights and ids rather than router logits. Rows are
placed after every gather, so a gathered row -- held alike by every rank --
picks the same EPLB replica on each (`gathered`); and where the legacy layout
widens in the prefilled shared column (`LEGACY_AITER`), whose ids say by row
position which rank runs a row's shared expert, a gather is followed by
`reassign_gathered_shared_ids`, which gives the rows this rank's ids for their
gathered positions. Every routing kernel takes the pass's real row count,
`Context.scheduled_tokens_gpu` (an entry of the step's
`forward_vars["batch_info"]`, read on device so a replayed graph follows its
own step), and routes the rows past it to -1, so they are neither sent nor
computed. Only a consumer of the pass's whole rows (`running_tokens`) gets the
count (`pass_scheduled_tokens_gpu`): the MoE sort reads it as its row count, so
a subset of the rows -- a PCP shard, gathered rows -- gets None and runs every
row, unless it declares a pass of its own with its own count
(`ForwardContext.use_pass_rows`, as V4.1's decoder does over a prefill's tails
with `ReplayPlan.filled_gpu` / `finishing_gpu`). The rows travel in
`RoutedRowsWire`, the method's `routed_rows_wire` -- the one format both the
gathers and the MoRI v1 dispatch use: MXFP4 under `ATOM_MORI_FP4_DISPATCH`,
MXFP8 where the experts take MXFP8 activations (FlyDSL `fused_moe`, the Triton
a8w4 EP experts), bf16 otherwise (the TP Triton path, MegaMoE, the MoRI v2
transport). Rows already in the wire carry their e8m0 rows as `x_scale` through
`apply`, the modular kernel and `prepare`, so nothing is quantized twice.

### MoE quantization config (`fused_moe/config.py`)

`FusedMoEQuantConfig` describes activation and weight quantization for MoE layers:

```python
@dataclass
class FusedMoEQuantConfig:
    _a1: FusedMoEQuantDesc   # First activation (input to gate_up)
    _a2: FusedMoEQuantDesc   # Second activation (input to down_proj)
    _w1: FusedMoEQuantDesc   # gate_up_proj weights
    _w2: FusedMoEQuantDesc   # down_proj weights
```

Factory functions:
- `fp8_w8a8_moe_quant_config()` — FP8 weights and activations.
- `mxfp4_w4a16_moe_quant_config()` — MXFP4 weights, unquantized activations.
- `FUSED_MOE_UNQUANTIZED_CONFIG` — No quantization.

### Triton MoE fallback (`fused_moe_triton.py`)

`triton_kernel_fused_experts()` provides a Triton-based MoE path. It takes rows routed already (`FusedMoE.select_experts`, before any gather or dispatch): `routing_from_dispatched()` sorts their top-k ids into the Triton routing data, with a `gate_valid` mask for rows another rank owns or rows past the real row count, and the expert GEMMs run on that. This path is used for MXFP4 MoE under `ATOM_USE_TRITON_MOE`.

## Normalization

### `RMSNorm` (`layernorm.py`)

`RMSNorm` supports multiple forward paths depending on configuration flags:

| Condition | Kernel / Path | Returns |
|---|---|---|
| `x_pad_to_multiple > 0`, no residual | `fused_rmsnorm_pad_` (Triton `fused_add_rmsnorm_pad`) | Padded output |
| `x_pad_to_multiple > 0`, with residual | `fused_add_rmsnorm_pad_` | (output, residual) |
| `fused_allreduce=True` and `tp_size > 1` | `tensor_model_parallel_fused_allreduce_rmsnorm` | (output, residual) |
| `fused_quant=True` and `x_scale` provided | `fused_rms_fp8_per_tensor_static_quant` | (FP8 output, scale) |
| `fused_quant=True` and `per_1x32` | `fused_rms_mxfp4_quant` | (MXFP4 output, scale) |
| Default, no residual | `rmsnorm2d_fwd` | Output |
| Default, with residual | `rmsnorm2d_fwd_with_add` | (output, residual) |

Constructor parameters:
```python
RMSNorm(
    dim: int,
    eps: float = 1e-6,
    x_pad_to_multiple: int = 0,
    fused_allreduce: bool = False,
    fused_quant: bool = False,
    quant_config: Optional[QuantizationConfig] = None,
)
```

### `LayerNorm` (`layernorm.py`)

`LayerNorm` wraps `layernorm2d_fwd` and `layernorm2d_fwd_with_add` (with bias support):

```python
LayerNorm(dim: int, eps: float = 1e-6)
```

- Without residual: `layernorm2d_fwd(x, weight, bias, eps)`
- With residual: `layernorm2d_fwd_with_add(out, x, residual, residual_out, weight, bias, eps)`

## Activation functions

### `SiluAndMul` (`activation.py`)

`SiluAndMul` computes `SiLU(x_first_half) * x_second_half`. It splits the last dimension in half.

| Condition | Kernel | Output |
|---|---|---|
| `fused_quant=True` + `x_scale` provided (FP8) | `fused_silu_mul_fp8_per_tensor_static_quant` | `(FP8 output, scale)` |
| `fused_quant=True` + `per_1x32` (MXFP4) | `fused_reduce_act_mul_and_mxfp4_quant` (via `mxfp4_act_mul_quant_fuse`) | `(MXFP4 output, scale)` |
| Default | `aiter.silu_and_mul(out, x)` | BF16 output |

Constructor:
```python
SiluAndMul(
    fused_quant: bool = False,
    quant_config: Optional[QuantizationConfig] = None,
)
```

## Embedding and output head

### `VocabParallelEmbedding` (`embed_head.py`)

Partitions the vocabulary across TP ranks. Each rank holds `num_embeddings / tp_size` rows.

**Forward:**
1. Mask input token IDs to this rank's partition range `[vocab_start_idx, vocab_end_idx)`.
2. `F.embedding()` on local partition.
3. Zero out out-of-range positions.
4. `all_reduce()` across TP group.

### `ParallelLMHead` (`embed_head.py`)

Extends `VocabParallelEmbedding` for the output projection. Key differences:

- **Forward** extracts only the last token per sequence during prefill (via `cu_seqlens_q[1:] - 1`).
- Uses `tgemm.mm(x, self.weight, self.bias)` for the logit computation (not `F.linear`).
- Calls `tensor_model_parallel_all_gather()` to gather logits across TP ranks.
- Returns `(num_tokens, num_vocab_shards, vocab_shard_size)`: every path one
  shard of the whole vocabulary (a view), except the DP-sharded head's
  all2all (`ATOM_DP_LM_HEAD_MODE=all2all`), which leaves each peer's vocab
  shard where the exchange received it, `num_vocab_shards` the DP size, a
  strided view of the receive buffer. The ratio verify, the logprobs, the
  grammar and required-channel masks and the rollout vocabulary mask read
  that view in place; a consumer that needs each token's logits contiguous
  (the plain sampler, the exact-match verify, the vLLM / SGLang plugin
  boundaries) reshapes to `(num_tokens, vocab_size)`, a copy only past one
  shard.

## Rotary position embedding (RoPE)

### `RotaryEmbedding` (`rotary_embedding.py`)

Precomputes cos/sin caches at initialization and applies RoPE in-place.

**Constructor:**
```python
RotaryEmbedding(
    head_size: int,
    rotary_dim: int,
    max_position_embeddings: int,
    base: float,
    is_neox_style: bool = True,
    dtype: Optional[torch.dtype] = None,
)
```

**Forward:** Calls `aiter.rope_cached_positions_2c_fwd_inplace(query_, key_, cos, sin, positions, rotate_style, ...)` which applies RoPE to Q and K tensors in-place using precomputed caches indexed by position IDs.

### `get_rope()` factory

```python
get_rope(head_size, rotary_dim, max_position, base, rope_scaling=None)
```

Returns a cached `RotaryEmbedding` instance. Currently `rope_scaling` must be `None`.

### Integration in attention

- **MHA** (`attention_mha.py`): RoPE is applied during the `rope_cache()` phase, either via the fused `fused_qk_norm_rope_cache_quant_shuffle` kernel, via `fused_qk_rope_reshape_and_cache`, or via standalone `rotary_emb(position, q, k)`.
- **MLA** (`attention_mla.py`): RoPE is applied to `q_pe` and `k_rope` tensors. During decode, this is fused into `fused_qk_rope_concat_and_cache_mla`. During prefill, it is applied via `self.rotary_emb(positions, prefill_q_pe, k_rope)`.

## Sampling

### `Sampler` (`sampler.py`)

Unified sampling supporting both greedy (temperature at or below `SAMPLER_EPS`, `sampling_params.is_greedy`: the one test the API, the host and every kernel apply) and random sampling in a single kernel call.

**Forward:**
```python
def forward(self, logits, temperatures) -> sampled_tokens:
    mixed_sample_outer_exponential(sampled_tokens, logits, exponential, temperatures, eps)
```

`aiter.mixed_sample_outer_exponential` performs temperature-scaled exponential sampling: it divides logits by temperature, then uses the Gumbel-max trick with pre-generated exponential random variates.

**Fallback methods** (currently unreachable due to early return):
- `greedy_sample()`: `aiter.ops.triton.topk.topk(logits, 1)`
- `random_sample()`: `aiter.ops.triton.softmax.softmax(logits)` followed by exponential sampling and `topk`.

**Per-row noise.** When a batch needs independent noise and has no top-k/top-p, the sampler samples a `(num_tokens, vocab_size)` `exponential_` tensor (one noise row per token) and calls aiter's `fused_mixed_sample` (ROCm/aiter#7416): the same race as `mixed_sample_outer_exponential` plus the greedy override (rows at or below `SAMPLER_EPS` take the lowest-id argmax), in one aiter call. That covers the speculative bonus token and exact-match verification rows of a non-greedy batch, any batch with `n>1` fan-out siblings, and every unfiltered batch under `--sampler-independent-noise` that is not all greedy (an all-greedy batch takes the argmax first and samples no noise). A sampling row can differ from `mixed_sample_outer_exponential` only on a near tie of its two best race keys. Other unfiltered batches share one broadcast noise row and keep `mixed_sample_outer_exponential` + `topk_select`.

### Shared token constraints

`TokenConstraints` in `atom/model_engine/token_constraints.py` is the shared
pre-sampling boundary for K3 required channels and JSON Schema: K3 keeps its GPU
state machine, llguidance keeps its packed vocabulary masks.

A request carries at most one of the two: request admission
(`InputOutputProcessor.preprocess_fanout`, which `LLMEngine.add_request`, the
API server and atomesh call) rejects a JSON Schema or strict tool grammar
together with a required channel. Accepted tokens advance channel and grammar
state after verification and broadcasts. Grammar input copies still overlap
target forward, and channel state uses the existing GPU carry when deferred
output means the host is one step behind. No constraints means no
constraint-step allocation or new mask kernel.

### Required channel (`triton_required_channel.py`)

Holds a request with a `RequiredChannel` (`atom/sampling_params.py`; today only
Kimi-K3 under `tool_choice="required"`) to its tools channel by masking the
target logits before any sampler reads them. Until the channel opens, the end
ids (the format's own plus the engine's EOS and `stop_token_ids`) are `-inf`;
once the output ends with `after` (K3: `<|close|>response<|sep|>`), each next
row keeps only the forced id of `opening`. The channel is open once `opening`
is written, or once the model writes `opening[:opens_at]` itself (K3:
`<|open|>tools<|sep|>`); the state is then `UNCONSTRAINED` and the request
costs nothing more.

- `constrain_logits` masks a step's rows in place: plain decode and prefill
  rows by the request's state, verification rows as if the drafts before them
  were accepted, and the bonus row after every draft. A mismatching draft is
  therefore rejected by the ordinary rejection sampler.
- `advance_states` folds the step's emitted ids into each state on the GPU, so
  a deferred-output step reads its predecessor's states through `decode_src`
  before the host has seen those ids.

`constrain_logits` runs `VOCAB_PROGRAMS` (16) programs per request, each
writing every 16th 1,024-column block of a forced row without reading it;
`advance_states` runs one per request. On MI355X over K3's vocabulary a step
with no forced row costs what one program per request did (5-7 us for a
DSpark7 verify step at bs 1-64), and one with all seven draft rows forced
15-52 us. A batch with no unopened channel launches neither kernel.
`constrain_logits_reference` / `advance_states_reference` (`required_channel.py`)
are the pure-torch twins the tests hold the kernels to.

### `RejectionSampler` (`rejection_sampler.py`)

Implements rejection sampling for speculative decoding (MTP, EAGLE, DSpark). Given the drafted token IDs, the target logits at each draft position and the bonus token sampled at each request's last row, it accepts each request's drafts until the first rejection and returns `(output_token_ids, verify_outcome)`, where `verify_outcome` is `[accepted, rejected, anchor row]` per request. One of four rules runs per launch:

1. **Exact match** (default): a draft is accepted iff it equals the target's own token at that row — the lowest-id argmax for greedy requests (`topk_select(..., tie="low")`), the target's temperature/top-k/top-p sample (`Sampler.sample_verification_tokens`) otherwise. On mismatch the target's token is emitted. Kernel: `rejection_greedy_sample_kernel`.
2. **Probability ratio** (`ATOM_SPEC_LOSSLESS_SAMPLING=1`, DSpark or MTP drafts sampled from `q`; `verify/ratio_verify.py`): accept iff `u * q(x) < p(x)`; on rejection sample from `relu(p - q)` by inverse CDF on one uniform. Greedy rows of the same batch take exact match (a head that softcaps in fp32, Muse Spark, has its logits cast to bf16 for this verify, so such a row matches the argmax of the bf16-rounded logits, ties to the lowest id; an all-greedy step never takes this verify). bf16, fp16 or fp32 logits, each format read by its own build (`logit_format`); a drafter takes bf16 logits alone (`supports_logits_dtype`): a tile's window counts keys, four of bf16's binades but half of fp16's, so a filtered fp16 row nearly always goes pending, and the floor counts resolve 16-bit keys, so a filtered verify of fp32 logits has no build yet.
   - `p = softmax(logits / T)` is never materialized. Three launches over every draft and bonus row of the batch, read straight from the step's logits at the tokens the drafter lays them at (`drafter.verify_logits_indices`; each kernel derives a token's index from `cu_num_draft_tokens`, `logits.verify_token_index`, and reads no index): `verify/softmax_tile_stats_from_logits.py` (FlyDSL, a CTA per run of a row's 4096-id tiles, its 16 slices over them, a tile's runs on 1, 2 or 4 slices (`slices_per_tile`): the logits read once into each tile's max, its lowest id and `sum exp`, and under a filter the counts of the 512 bf16 keys ending at the tile's max, bf16 pairs handled by packed 16-bit instructions, `atom/mono/device/halves.py`), `verify/renorm/top_k_top_p_renorm_from_tile_stats.py` (FlyDSL, a CTA per row: its `p_f` statistics, floor, `p_f(x)`, `q(x)`, `p_f` at the stored `q` ids, and each tile's survivors' mass and its stored ids' share of it) and `verify/chain_speculative_sampling_from_renorm.py` (FlyDSL, a CTA per request: the verify outcome and its one sample, at the row it stops at, which reads only that row's chosen tile again). All of them are recorded once a batch form and fired again on its later steps (`atom/mono/runtime/launch_replay.py`).
   - `1 / T` enters every kernel as one exp2 scale a request, fp32 log2(e) over the request's clamped temperature, which each kernel divides itself from `RatioVerifyInputs.temperatures` (`sampling_request.exp2_scale`): one division, the same bits in every kernel. No kernel reads a greedy request's.
   - Ratio verify subtracts the maximum before applying the temperature scale in both tile sums and per-token weights. This keeps a finite maximum's weight exactly one even at low temperatures. The standalone verify and the mono LM head share this calculation.
   - With top-k/top-p, `p` is `Sampler`'s filtered `p_f`, aiter's kept set: every id at or above one floor key per row. The renorm lays each tile's window of key counts onto the row's and runs the survival rule (`sampling_filter`) over exact fixed-point prefix sums, so every sum is the same in any order; a row whose floor lies below that window (a flat row, such as the bonus row past rejected drafts) is pending: its row CTA queues it (`verify/pending_floor_queue.py`, one queue in `queue_parts` parts, as many as the target's wave has lanes (a part's count a lane), a count each so the row CTAs' count atomics, which take their turns on one word, spread over as many words, a row in part `row % parts`; a CTA finds a queued row's part by one ballot over the parts' counts summed in part order, `queued_ends` / `queue_entry`, and nothing a row computes depends on its part or its place in it; in one of two sync sets a filtered launch counts in while it zeroes the other for the next one, the host alternating them by its count of filtered launches, `FilteredLaunchCount`, `sync_sets`), and marks its done word pending (else finished, `queue_if_pending_and_signal`). The row CTA writes the row's record with it (`layout.PendingRecord`, `pending_record_words`: its Z, exp2 scale, top-k/top-p, draft id and its logit, stored q's row and count and each thread's share of the stored ids' logits, `4 * (16 + 256 * q_entries_per_thread_for(num_q_candidates))` bytes a row), everything it holds that does not wait on the floor. A coarse and a fine count of all its keys follow (`verify/floor_bin_counts.py`, a fine unit reading its row's parameters and Z before it waits on the coarse count), then the row's finish (`finish_pending_slot`), which reads only that record, the floor counts and the stored q's ids and probabilities, runs the floor down the one coarse bin it lies in and stores the row's outputs as the row CTA does (`_finish`). They run in the chain launch, on every CTA of it: each helper CTA (past the request CTAs in the grid) from its start, each request CTA once its own requests are done (`verify/renorm/pending_floor_helper_ctas.py`: a coarse and a fine phase, each a row's tiles a unit of as many as the phase's tiles over the helpers (one to `floor_bin_counts.MAX_RUN_TILES`, `tiles_per_unit`), row by row, helper `h` holding unit `h` of a phase, every unit past the helpers taken by a ticket, one atomic add to the sync set's take count (`TAKEN_COUNT_WORD`, zeroed with the queue's counts), the coarse units' tickets first; a CTA takes a ticket only to run its unit at once, so a CTA that is ahead takes more and a CU's CTAs end together; which CTA counts a tile changes no sum (integer adds, fine sums stored a tile); the unit that makes the row's fine count whole finishing it). No CTA waits for a finish: a request CTA reading a pending slot adds its pending slots to its request's count of unfinished slots, each finisher takes its slot off once its outputs have landed (`add_unfinished_slots`), and the add that brings the count back to zero runs the request's chain, there, between that CTA's units. The one wait, a fine unit's on its row's coarse count, is only ever on units a running CTA holds: the CTA counting a coarse unit swaps the launch's tag into the unit's claim word (`queue.claim_unit`; the tag the host's count of filtered launches plus one, so no launch zeroes a claim), a unit is held where it is claimed or its ticket taken, and a fine unit that finds one of its row's coarse units unheld claims and counts it first (`wait_for_count_or_unheld`). So no wait depends on which CTAs of the launch are resident or in what order they were dispatched, and `chain_grid` sizes the grid for speed alone (by the build's compiled occupancy, `launcher_ctas_per_cu`, on the device's CUs: a request CTA a request while they leave the helpers' reserve -- a helper a CU, at most half the places --, else that many request CTAs each taking the requests the request CTAs apart; the helpers the places left, so every CTA runs at once where the launch has the device to itself). They agree with aiter to fp32 rounding, not bit for bit: aiter ranks by fp32 `p`, which can tie two distinct logits near 0, and its top-p compares a sum against `top_p`.
   - The sampling walks fixed regions in a fixed order: the stored `q` ids (ascending), then every other id by tile (a tile's survivors' mass less its stored ids'), then by id inside the one tile it lands in.
   - `q` comes from `dspark_markov_sample` (`draft/dspark_markov_sample.py`): the top entries (`sparse_q_store.NUM_Q_CANDIDATES`, 1024, cut further to the request's top-k/top-p) of `softmax((base + W1[x_{k-1}] W2^T) / T)`, renormalized, sampled from exactly (`draft/markov_logits_and_tile_stats.py`, `draft/q_select_and_sample.py`) and kept in a per-request `SparseQStore` (`sparse_q_store.py`). `q` is 0 off the stored set; `p` is never truncated.
   - The race draft (`ATOM_SPEC_LOSSLESS_RACE`, on by default on gfx950 and opt-in on gfx1250 (`ATOM_SPEC_LOSSLESS_RACE=1`) subject to `race_plan.race_unsupported_reason` and the residency checks below): a block of up to `ATOM_SPEC_LOSSLESS_RACE_MAX_BS` rows (`race_sample.race_max_rows`; one bound at any shard the race arms on) is drafted by `draft/race_sample.py` instead (on DeepSeek-V4.1 Mono inside the fused draft head wherever it serves the step, the same max-relative race on its 128-id tasks, one task a `race_sample` tile, so it draws the same ids bit for bit; its records crossing the ranks through the head's MTOP / MRANK pairs and the MTOPR / MRANKR regions a race plan's peer layout adds), `q = softmax(l / T)` over the whole vocab (no top-n, no filter on the draft side), each token drawn by an exponential race taken relative to the row's max logit, so it holds at any sampled temperature (Philox noise, each TP rank its shard, one 8-word record a row a position crossing the ranks); its `SparseQStore` row holds the drafted id alone, and the rank's shard of the logits `l` with the row's max and `log Z` stay in its `RaceStore`, at rows of the race's own slot map. The logits path uses `RaceVerify.fixup` to decide those requests' stop and token from dense `q` (`verify/race_verify.py`: the block rule's masses over `relu(w p_f - q)` and, short of the whole block, the token at the stop drawn by an exponential race over it, from `p_f` where it has no mass; the per-slot records crossing the TP ranks through an IPC peer buffer). The host stages which requests the race drew (`DraftQStaging`), so a batch mixing both drafts verifies both, and a verify with no raced request launches nothing more. The V4.1 Flash TP8 fused Race head supports block verification through 246 scheduled tokens (41 requests with five drafts and a bonus), including steps where the layers run natively. Other V4.1 ratio plans retain the 96-token limit. The head can verify both sparse and dense q in one batch. This does not increase the draft sampler's default Race batch limit. Widths outside the admitted plan use the logits verify.
   - A draft model with `lossless_block_verify` (DeepSeek-V4.1, MiniMax-M3.1) has each sampled request with `q` verified as one block (Sun et al. 2024, `RatioVerifyInputs.block`) rather than token by token: with `w_0 = 1` and `w_i = min(w_{i-1} p(x_i) / q(x_i), 1)`, draft `i` is a stopping point with probability `h_i = R_i / (R_i + 1 - w_i)`, where `R_i = sum_v relu(w_i p_{i+1}(v) - q_{i+1}(v))` is the next position's residual mass (`h = w` at the last draft); the request keeps its first `tau = max{i : u_i <= h_i}` drafts and, short of the whole block, resamples position `tau` from `relu(w_tau p - q)`. The output law is the token rule's and the expected number of accepted drafts is never lower. With the top-n draft, `R_i` reads `p` only at the next row's stored ids (`q` is 0 elsewhere, so the rest contributes `w_i (1 - p(stored))`); with the race draft `q` is dense and `R_i` sums over the whole vocab (`race_verify`). Greedy rows and requests without `q` keep the token rule; Kimi-K3 and Muse Spark DFlash2 keep the token rule.
   - No warmup or capture forward verifies, so `warmup_ratio_verify` compiles these kernels at startup: every filter variant on one request, and the statistics at every share (`SLICES_PER_TILE_CHOICES`, a build each, one of which a batch's width and bound count pick; `stats_launcher`, the one share-to-build map the launch and `warmup_every_share` both take), at each `num_vocab_shards` the LM head lays a token's logits in.
   - When the V4.1 mono head verifies by ratio (`VerifyHead.verify_step`), it consumes the scheduled requests' verify tokens and the draft's `VerifyStep` (ratio inputs and any staged Race rows). The runner skips the logits gather and rejection sampler. Each rank fuses the projection and the three ratio stages over its own vocabulary shard. The drafter reports whether Race is armed. The head plan records `chain`, `anchor` or `fused` in `RatioVerifyBuild.race`, the kernel symbol and the cache key. A head without Race uses `chain`. With Race armed on gfx950 at TP8 with 16160 ids per shard and two to eight positions per request including the bonus, `fused` runs the shared FlyDSL stages through `lm_head/ratio_race.py` to compute the dense residual race in the same launch. Each rank publishes tagged mass and candidate records. One wave per request combines the ranks in order. Greedy and sparse requests keep their regular chain. For other armed configurations, `anchor` leaves the dense verdict to `RaceVerify.fixup`. The result matches the logits path at `num_vocab_shards = tp` and is identical across ranks, so the runner skips the broadcast. Its builds, every filter variant at every width it takes (`ratio_plan.filter_variant_builds`), are built with the head's picks by CPU child processes into aiter's FlyDSL AOT cache (`atom/mono/lm_head/aot.py`, `aot_preload`) and loaded and gated on every rank when the head is bound (`MonoLmHead.prepare`), none while serving; a width any rank refuses verifies through the logits.
   - `RatioVerifyBuild.window_read` selects the window read at build time by architecture, shard geometry and filter. Measured gfx950 layouts broadcast key offsets, with a sign-bit shift on the eight-shard layout without per-request top-k. Other layouts and standalone verify broadcast tile maxima.
   - V4.1 selects the same `ratio_schedule` for AOT and binding. Fused block verification with six positions requests up to 246 tokens when the dot supports direct loads (two waves per row group and one block per task). Other ratio configurations request 96. The head still checks its task count and every filter variant before serving a width.
   - With two K splits per row group, picks, ratio and the V4.1 draft head all assign alternating 16-token chunks to the two waves. Each wave sends its partial sums for the other wave's chunks through LDS. The chunk owner adds split 0 and split 1 in order and rounds once to bf16. For picks it also computes the chunk's best. The draft head stores the merged logits in LDS, then split 0 computes the position bests.
   - The shared mono head streams bf16 weights with non-temporal loads by default. DeepSeek-V4.1 sets `reuse_weight` for the target and draft GEMMs sharing the shard. On gfx950, `dot.weight_cache_modifier` uses default loads for those shards up to 256 MiB (`target.MALL_BYTES`), which selects TP8 for V4.1-Flash. TP4 and TP2 retain non-temporal loads. Any head with the measured shard geometry (16160 vocabulary rows, hidden size 5120) splits K across two waves, except a race draft head, which keeps one wave a row group so that a task stays one `race_sample` tile (`DraftHeadBuild.shape`). `tuning.k_split` depends only on the shard dimensions, so `dot.task_shape` gives the same reduction order at every batch size and rank. Drafts that sample gathered logits keep the logits verify and its ID broadcast.
   - The drafter binds one `RatioVerifySpec` when the loaded head determines the sampling layout. Warmup, logits verification and the mono head use its block rule and conditional fp32 acceptance rates. Only a draft with identical q rows across TP ranks can use the fused ratio head.
   - `PicksBuild` and `RatioHeadBuild` have separate ABIs and AOT caches. The workers process both in width order. Changes to the verify sources listed in `ratio_launch.SOURCE_PATHS` invalidate only ratio builds. Draft kernels are outside both lists. Changes to the shared dot or normalization invalidate both.
   - The `mono_lm_head_num_tokens` profiler prefix covers both modes. Picks report `num_tokens_per_req`, `greedy_eps` and `seed`. Ratio verify reports `slots_per_req`, `num_q_candidates`, the filter flags, `block_verification` and a fixed-length digest of any forced acceptance rates. Only the ratio host launcher's cache directory uses a shortened name. The JIT and AOT keys retain the build fields and source digest.
   - The host runs a verify's FlyDSL launches (the statistics through the chain) from a `VerifyPlan` (`launch_replay.LaunchPlan`): the first step of a batch structure, filter kind and sync set records them (each launch's launcher and argument values, every argument a step changes declared at its launch as a `StepArg` by its kernel parameter's name), the second is checked against a fresh recording, and every later one launches the launchers again through aiter's `_run_compiled` with that step's values (`_step_arg_values`: the caller's tensors' addresses, the batch's top-k / top-p values and the filtered launch's tag) without running the launch functions again. The plan's key (`_launch_plan_key`) holds no per-step value; it holds how many of the batch's filters bound (`active_bound_count`), which with the width picks the statistics' share.
3. **Relaxed** (`ATOM_ENABLE_RELAXED_MTP=1`, all-greedy batches only; a sampled batch keeps exact match): accept a draft that is among the target's top `RELAXED_TOP_N` (10) ids with probability within `RELAXED_DELTA` (0.6) of the top-1's; on rejection emit the top-1. Not distribution-preserving, so a drafter refuses it where `ATOM_SPEC_LOSSLESS_SAMPLING` arms. Kernel: `rejection_relaxed_sample_kernel`.
4. **Synthetic** (`--spec-decode-acceptance-length` / `-rate`): forces a configured acceptance curve for benchmarking, ignoring the real comparison. Kernel: `rejection_synthetic_sample_kernel`; a step the probability ratio verifies runs that verify whole instead, its accept decision taken from the rates (`RatioVerifyInputs.synthetic_rates`, `first_forced_rejection` in `chain_speculative_sampling_from_renorm`, `docs/forced_acceptance_length.md`).

Every rank must reach the same verdict. Each rule gets there its own way:

- **Probability ratio**: Philox keyed on one SPMD step counter, the step each forward stages (`DraftQStaging`) and hands the verify in `RatioVerifyInputs.step`: the draft's noise (purpose 0), the accept coins and the residual sample (1, 2), and the race verify's accept coins and residual race (3, 4, `race_plan.ACCEPT_PURPOSE` / `RESIDUAL_PURPOSE`) each under their own high key word. The draft's noise is counted by the draft position, the row's batch index and the token id; the accept coins and the residual sample by the request's noise stream (its request id, `batch.req_ids`, 64-bit) and the row's position, never its batch index (the race verify's residual race also by the token id) -- so every TP rank samples the same coins without exchanging them, and a request's verify samples alike whatever else the batch holds.
- **Exact match**: the target's own sample comes from `Sampler` and is broadcast from TP rank 0 before the kernel compares against it.
- **Synthetic**: a per-device `torch.Generator` re-seeded from a step counter each step; inside the probability-ratio verify, its accept uniforms.
- **Relaxed** and greedy rows sample nothing.

Only the tokens are broadcast (not on a step verified by the probability ratio with a TP-sharded DSpark draft, `RatioVerifySpec.ids_agree`, whose ranks already hold the same ids; under PCP/SP they are still broadcast) and every rank computes its own verdict, so every rule also needs the target logits bitwise equal across TP ranks; otherwise accepted counts differ while tokens follow rank 0, and `next_token_locs`, the KDA state commit and the KV release diverge silently. **Minimum aiter**: a build that includes ROCm/aiter#6954. From aiter `2039d2b96c` (2026-09-13) until that PR, the custom all-reduce's LL/LL128 paths summed ranks in a rank-dependent order.

#### Lossless speculative sampling (`ATOM_SPEC_LOSSLESS_SAMPLING`)

The flag arms both halves at once: the draft (a DSpark block, or each step of an MTP draft) samples from `softmax(logits / T)` and the verify accepts by the ratio. Either half alone is a regression: the ratio rule over a greedy `q` is exact match, and a sampled draft is matched less often than a greedy one.

- **Defaults off**: both rules are target-exact, but they are not the same sampling. A request's `seed` does not reach the draft's or the verify's samples: both are keyed on one SPMD step counter, so every TP rank samples alike without exchanging noise.
- **Filters and `Sampler`**: once armed, every `Sampler` sample keeps a tie group at the top-k cut whole, as aiter's fused kernel does, rather than taking aiter's top-k-first path (exactly k ids for a uniform top-k <= 256 with a top-p at a vocab >= 65536); on such a cut tokens can differ from the flag off. An engine that does not arm (a refused configuration, a P/D producer, another drafter) keeps aiter's own law, and says why once at startup. The native fallback keeps exactly k, so the verify does not arm there.
- **Which draft block runs**: greedy rows keep exact-match acceptance. Armed with `data_parallel_size == 1`, `DSparkProposer` captures the block twice, sampled (`block`) and greedy (`block_greedy`), and a step in which no row samples a `q` (all-greedy, dummy, align-only, or every row mid-prompt; `DraftQStaging.samples_q`) replays the greedy one, the block an unarmed drafter runs (the argmax op's two launches per draft position; MiniMax-M3.1's sharded block op, `dspark_markov_block_argmax_tp`, counts its launches differently), each row's argmax as the sampled op takes it except where two logits nearly tie (the two ops' GEMVs sum in different orders), and no `q` written. Any other step runs the sampled block for every row, greedy rows included: two FlyDSL launches per draft position (where the race draft arms, a block of up to `race_max_rows()` rows takes `race_sample_block` instead: per position one Triton launch, its records all-gathered across the TP ranks, then one closing launch (the race draft above); under DeepSeek-V4.1 mono the fused draft head races such a block itself, its records crossing the ranks inside its launch), the planes and tile statistics (`markov_logits_and_tile_stats`) and the sampling (`q_select_and_sample`; over a sharded head `markov_sample_across_ranks`); on one GPU at a wide batch four, the ``survivors`` form (**Large batch**), the same bits. With DP > 1 only the sampled block is declared, as the choice is per rank while a replay is agreed across the DP group. `ATOM_DSPARK_FUSED_MARKOV_SAMPLE=0` selects the reference block on Kimi-K3 only in the greedy block.
- **Serial MTP draft** (`EagleProposer` with a `SampledMTPDraft`, `atom/models/sampled_mtp.py`: `DeepSeekMTP` and its GLM-5.3-Flash subclass): draft step `k` runs the sampled op on its own logits, with zero Markov tables since the previous draft is already an input of its forward, and writes the request's `q` row `k`. Steps 1+ do so inside their recording, one per step (`SerialDraftLossless.step_passes`), as a recording bakes its `q` row and noise offset. With `data_parallel_size == 1` a step no request samples on replays the greedy recording. With DP > 1 only the sampled ones are declared: whether a request samples is per rank, while the greedy head may exchange vocab shards with the DP peers (`ATOM_DP_DRAFT_ARGMAX`). The sampled head runs the whole vocab on each rank and exchanges nothing over DP. Under TP it gathers the draft's `[B, V]` logits, which the greedy head does not, and a sampled verify takes the gathered target logits rather than the verify head's ids. Several MTP layers are no different from the greedy draft: every step runs the first layer and its head.
- **Sharded draft head**: a flavor whose greedy block keeps the LM head vocab-sharded under TP (`_sharded_markov_sample`: DeepSeek-V4.1 per position through `dspark_markov_argmax_tp`, MiniMax-M3.1 through the block op `dspark_markov_block_argmax_tp`) keeps it sharded in the sampled block too (`dspark_markov_sample_tp`, `markov_sample_across_ranks`; a block the race draft takes aside): each rank writes its own shard's key and low planes and tile statistics (`markov_logits_and_tile_stats`); each row is sampled once, on its owner rank (row t rank `t % tp`'s; a batch of up to `REPLICATED_MAX_TOKENS` rows on every rank instead, the replicated launch, the same bits; by default on gfx950 only, `ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS`): every rank sends the owner its blocks' heads and its own n largest keys in reach of its own max (n the row's cap, equal keys lowest id first, each with its low half) through the sample peer buffer (`sample_peer_buffer`), the owner merges the heads (the row max, Z and argmax are the whole row's), selects the row's n largest among the candidates, weighs, cuts top-p and samples, and pushes the stored q row and drafted id into every rank's buffer, which each rank copies into its store, each push flagged with the launch's tag: two launches per draft position (the planes and the sampling, its CTAs up to what the GPU holds at once for speed, each taking rows a grid apart, every hand-off pushed before any wait, a wait running any task of its rank no CTA holds) and no host gather instead of the `[B, V]` logits. The stored set and the sampled id are the whole-vocab op's bit for bit where each shard starts on a statistics tile. Where the greedy head gathers the logits, so does the sampled one.
- **Memory**, allocated before the KV cache is sized: the `q` store, `2 * max_num_seqs * T * (8 * K + 8)` bytes (128 MiB at `max_num_seqs=512`, T=16, K=1024); the draft's work buffers (`dspark_markov_sample_work`), allocated for the op the loaded draft samples with (`DSparkLossless.bind_target`, after load: the head the draft shares with its target decides it), of which the key and low planes its launches hand over are two int16 planes: `(max_num_seqs, V)` on each rank over the whole vocab (320 MiB at 512, V=163840), or `(max_num_seqs, V / tp)` on each TP rank under a sharded head (DeepSeek-V4.1, MiniMax-M3.1); an MTP draft's `[V, 64]` bf16 zero table on each rank (19 MiB at V=154880), which the log line below does not count; the ``survivors`` form's hand-offs (`survivors_max_num_tokens`) hold rows only where a one-GPU batch of up to `max_num_seqs` takes that form; the verify's per-step scratch, about 407 MiB, of which 340 MiB are the tile statistics' window counts (`max_num_seqs * (T + 1) * ceil(V / 4096) * 512` int16), which only a filtered request's rows read. The `Lossless speculative sampling armed` log line, printed at that bind, gives the draft's and whether it holds the whole vocab or a vocab shard; the logits verifier allocates its scratch in `RejectionSampler.arm_ratio`. Only a head bound for ratio verification allocates `MonoLmHead.ratio_work` (`RatioWork.scratch` and the corresponding peer regions) at bind after KV allocation. These bytes are outside the KV sizing calculation.
- **Which K**: any K is exact, as the draft samples only the stored entries; a smaller K gives up `q`'s tail mass, i.e. some acceptance. The stored set is every id within 19 nats of the max (`MAX_GAP`), cut to the K = `NUM_Q_CANDIDATES` (1024) largest bf16 keys, equal keys lowest id first, which likewise only moves acceptance.
- **Large batch**: the first launch (`markov_logits_and_tile_stats`) writes each row's bf16 keys once, and the sampling's radix select reads them: over a row's units, a CTA a unit, where the batch's units fit one launch and hold at most `unit_plan.MAX_SPLIT_KEYS` keys a thread (`split`), else a CTA a row reading only the run maxima and its candidate runs (`fused`); over TP ranks each row on its owner rank (`markov_sample_across_ranks`). On one GPU (a draft not sampled off a vocab shard, `lossless_sample_shard` None: TP 1 among them, and each DP rank under DP attention over its own rows), from `SURVIVORS_MIN_TOKENS` rows of a Markov rank it lists, the ``survivors`` form's first launch writes no planes: `markov_candidate_tiles` takes each row's floor and candidate tiles, `markov_survivors` recomputes those tiles' logits and keeps their keys at or above the floor, and `survivor_select_and_sample` samples from those; only the survivors a record cannot hold and a row of more survivors than `unit_plan.MAX_NUM_SURVIVORS` go into the planes.
  `aiter.topk_select` is not a drop-in: its stream backend at large B returns ids in a nondeterministic order, so TP ranks would store different rows, and the per-request top-k/top-p cut needs sorted output. Like K, the select moves acceptance only, not the law.
- **Where it does not arm**: only a draft model with `supports_lossless_draft` (today both Kimi-K3 DSpark drafts, MLA and GQA, the Muse Spark DFlash2 draft, the DeepSeek-V4.1 and MiniMax-M3.1 DSpark drafts, and `DeepSeekMTP`); others keep the greedy pair and say so once. Where it would arm, `ATOM_ENABLE_RELAXED_MTP` is refused; under `synthetic_acceptance_rates` it arms, requests keep their sampling and only the verify's accept decision follows the rates. It warns and keeps the greedy pair where the Markov tables cannot run the fused sampled op (`sampled_weights_unsupported`), where the draft block is narrower than the verify, where an MTP draft's step returns its head's input instead of hidden states (`draft_returns_head_input`), under PP (`forward_vars` is ringed per in-flight step, and the draft binds one slot's filters), under PCP (draft ids are broadcast, their `q` is not), on a P/D producer (it drafts for handoff only), without aiter's top-k/top-p ops, or on a GPU its kernels are not written for (`spec_sampling/targets.py`, `IMPLEMENTED_ARCHS`: gfx942, gfx950, gfx1250); under `synthetic_acceptance_rates` each of these but the P/D producer, and a DSpark draft model without `supports_lossless_draft`, refuses to start instead (unset the flag to force acceptance on the greedy pair); so does a draft with `lossless_unpins_greedy_admission` (Muse Spark DFlash2, whose requests the API server then admits with their own sampling), which also needs the fused candidate walk (bf16 codebooks, power-of-two top-k and rank); an MTP or EAGLE3 draft without a sampled one starts on the greedy pair, its requests admitted greedy (`SpeculativeConfig.synthetic_forces_greedy`). Where it arms on DeepSeek-V4.1, the gfx1250 single-launch step stands down and the mono hi path (`hi_gate`, `ATOM_DSV41_MONO_HI=1`) refuses the deployment, as their draft publishes no `q`. Read at drafter construction, so set it before the server starts. Resident kernels fall back under a process CU mask (`ROC_GLOBAL_CU_MASK`, `HSA_CU_MASK` or `HIP_CU_MASK`) or a CU-limited RapidServe stream. A refused Race bind keeps the top-n draft.

## Fused kernel chains

ATOM uses fused kernels to reduce memory traffic by combining multiple operations into a single kernel launch.

| Fused Operation | Components | Controlled By | AITER Kernel |
|---|---|---|---|
| RMSNorm + FP8 quant | RMSNorm, per-tensor FP8 static quant | `RMSNorm(fused_quant=True)` + `x_scale` | `fused_rms_fp8_per_tensor_static_quant` |
| RMSNorm + MXFP4 quant | RMSNorm, per-1x32 MXFP4 quant | `RMSNorm(fused_quant=True)` + `QuantType.per_1x32` | `fused_rms_mxfp4_quant` |
| RMSNorm + add + pad | Residual add, RMSNorm, output padding | `RMSNorm(x_pad_to_multiple>0)` | `fused_add_rmsnorm_pad` |
| AllReduce + RMSNorm | TP all-reduce, RMSNorm | `RMSNorm(fused_allreduce=True)` | `tensor_model_parallel_fused_allreduce_rmsnorm` |
| SiLU + mul + FP8 quant | SiLU activation, multiply, FP8 quant | `SiluAndMul(fused_quant=True)` + `x_scale` | `fused_silu_mul_fp8_per_tensor_static_quant` |
| SiLU + mul + MXFP4 quant | SiLU activation, multiply, MXFP4 quant | `SiluAndMul(fused_quant=True)` + `QuantType.per_1x32` | `fused_reduce_act_mul_and_mxfp4_quant` |
| QK norm + RoPE + cache + quant | Q/K norm, RoPE, KV cache write, optional FP8 quant, weight shuffle | `q_norm` + `k_norm` + `rotary_emb` all present | `fused_qk_norm_rope_cache_quant_shuffle` |
| RoPE + reshape + cache | RoPE, K reshape, KV cache write | Triton attention path | `fused_qk_rope_reshape_and_cache` |
| QK RoPE + MLA cache | Q RoPE, KV concat, MLA cache write, FP8 quant | MLA decode path | `fused_qk_rope_concat_and_cache_mla` |
| GEMM + split + cat (FP4) | KV_b_proj GEMM, split K_nope/V, cat K_rope | `ATOM_USE_TRITON_GEMM=True` + FP4 weights | `fused_gemm_afp4wfp4_preshuffle_split_cat` |
| GEMM + split + cat (FP8) | KV_b_proj GEMM, split K_nope/V, cat K_rope | `ATOM_USE_TRITON_GEMM=True` + FP8 weights | `fused_gemm_a8w8_blockscale_preshuffle_split_cat` |
| FP8 BMM + RoPE + cache (MLA) | Batched FP8 BMM, RoPE, MLA KV cache write | MLA decode with FP8 | `fused_fp8_bmm_rope_cat_and_cache_mla` |
| FP4 BMM + RoPE + cache (MLA) | Batched FP4 BMM, RoPE, MLA KV cache write | MLA decode with MXFP4 | `fused_fp4_bmm_rope_cat_and_cache_mla` |
| MiniMax-M3 QKV front chain | QKV MXFP8 GEMM, q/k/index RMSNorm, partial RoPE, NVFP4 K/V/index-K insert (1-128 decode rows) | `MiniMaxM3SparseAttention.qkv_front` (TP4, NVFP4 K/V + index caches, preshuffled 1x32 MXFP8 qkv weight; eager decode steps and CUDA-graph captured decode via `MiniMaxM3Model.runs_eager`, never compiled code) | `qkv_chain_insert` (`aiter.ops.flydsl.kernels.qkv_chain`) |

## Source files

### `atom/model_ops/`

| File | Description |
|---|---|
| `linear.py` | `LinearBase`, `ColumnParallelLinear`, `RowParallelLinear`, `QKVParallelLinear`, `MergedColumnParallelLinear`, `ReplicatedLinear`, `MergedReplicatedLinear` |
| `activation.py` | `SiluAndMul` with fused FP8/MXFP4 quantization |
| `layernorm.py` | `RMSNorm`, `LayerNorm` with fused allreduce/quant/pad variants |
| `gemma_rmsnorm_mxfp8.py` | `gemma_rmsnorm_mxfp8`: Gemma RMSNorm -> MXFP8, `GemmaRMSNorm`'s per_1x32 FP8 fused-quant mode |
| `base_attention.py` | Top-level `Attention` dispatcher with custom op registration |
| `attention_mha.py` | MHA implementation: prefill (flash), decode (ASM/Triton paged attention) |
| `attention_mla.py` | `MLAAttention`, `MLAModules` — DeepSeek MLA with compressed KV |
| `moe.py` | `FusedMoE`, `FusedMoEParallelConfig`, `UnquantizedFusedMoEMethod`, `Fp8MoEMethod`, `Mxfp4MoEMethod`, `CompressedTensorsFp8MoEMethod` |
| `fused_moe_triton.py` | `triton_kernel_fused_experts` — Triton MoE experts on rows routed already (`routing_from_dispatched`) |
| `embed_head.py` | `VocabParallelEmbedding`, `ParallelLMHead` |
| `rotary_embedding.py` | `RotaryEmbedding`, `get_rope` |
| `topK.py` | `rocm_aiter_topk_softmax`, `rocm_aiter_grouped_topk`, `init_aiter_topK_meta_data` |
| `triton_topk_softmax.py` | `triton_topk_softmax` -- softmax top-k; renormalized outputs match AITER bit for bit, subnormal output weights flushed on all architectures (without renormalization the same ids, weights within the fp32 rounding of the denominator) |
| `sampler.py` | `Sampler` — unified greedy/random sampling |
| `rejection_sampler.py` | `RejectionSampler` — speculative decoding rejection sampling; dispatches between the accept rules |
| `verify_kernels.py` | `_draft_token`, `_finish_request` — the Triton helpers the Triton verify kernels share (exact match, synthetic, relaxed, the verify from a head's ids); the probability-ratio verify (FlyDSL) writes its own |
| `tile_argmax.py` | `argmax_lowest_id`, `argmax_of_tiles` — the lowest-id tile argmax the Triton greedy DSpark Markov kernels share (`dspark_markov_argmax`, `dspark_markov_persistent`), and its combine over a row's tiles; the lossless sampling kernels (FlyDSL) keep the lowest id in their own code |
| `packed_argmax.py` | `pack_max_id`, `unpack_id`, `ranks_best` — a `(value, id)` packed into one int64 whose signed order is value then lowest id, so tiles fold it with `atomic_max` and ranks with a max over the all-gathered words |
| `spec_sampling/verify/ratio_verify.py` | `ratio_verify`, `RatioVerifyInputs`, `ratio_verify_scratch`, `supports_logits_dtype`, `filter_variant` — the probability-ratio accept rule (any vocab): the tile statistics, the renorm, the floor counts where a filtered row needs them, and the chain, all from one verify plan (recorded, checked, then fired with each step's `VerifyArg` values; the inputs' layout checked where a step records); and its startup compile (`warmup_ratio_verify`, `warmup_forms`): every filter variant on one request, the statistics at every share (`softmax_tile_stats_from_logits.warmup_every_share`), at each `num_vocab_shards` the LM head lays a row in (`vocab_shard_counts`, `embed_head.lm_head_vocab_shard_counts`: one, and the DP size under the all2all DP head), the scratch sized for the most tiles of them (`num_vocab_tiles`) |
| `spec_sampling/verify/verify_step.py` | `VerifyStep` supplies dense inputs to the head and finishes any raced requests left for standalone verification. |
| `spec_sampling/verify/race_plan.py` | `race_unsupported_reason` requires a TP-sharded head, equal four-id-aligned shards of at most `RACE_REF_SHARD` ids, no confidence scheduling, at most 63 draft positions and a GPU in `RACE_ARCHS`. `scannable_shard` checks capacity and complete vectors for static admission, workspace creation and kernel construction. `cta_counts` enumerates the launch geometries for warmup and compilation tests. |
| `spec_sampling/verify/race_stages.py` | Shared FlyDSL dense residual race, rank reduction and acceptance. The head and standalone launch use the same 64-stripe reduction, Philox streams and lowest-ID tie break. On gfx1250 the standalone verifier processes both halves of each 256-ID stripe in one wave32 and combines corresponding lanes at the wave64 tree's offset-32 step. Requests wider than a wave use two groups of positions. Scores near a tie can round differently from the former Triton implementation. |
| `spec_sampling/verify/race_launch.py` | Standalone verification chunks the batch at request boundaries to fit a resident grid. A device counter advances on each replay. The first request synchronizes the ranks even in a chunk with no raced rows. |
| `spec_sampling/verify/race_verify.py` | `race_verify_fixup`, `RaceVerifyWork`, `race_verify_warmup` — the race draft's re-decision after the logits verify or a head without an in-grid race (`RaceVerify.fixup`): each raced request's block-rule masses and residual race from its dense `q` (`RaceStore`), the per-slot records crossing the TP ranks through the work's IPC peer buffer (`open_peers`), every rank deciding alike; compiled at startup by `race_verify_warmup` |
| `spec_sampling/verify/layout.py` | `TILE`, `WINDOW`, `THREADS`, `cta_waves`, `IDS_PER_THREAD`, `NO_ID`, `MASS_FRAC_BITS`, `ROW_MASS_BITS`, `tile_groups`, `group_tiles`, `tile_reduce_lanes`, `group_span`, `group_tile`, `wave_tile_words`, `at_group`, `fold_groups`, `group_pick`, `mass_frac_bits`, `q_entries_per_thread_for`, `q_ragged`, `PendingRecord`, `PENDING_RECORD_HEAD`, `pending_record_words` — the layout every verify launch shares (a tile, its key window, a CTA and its waves' lanes, a mass's fixed point, a thread's share of a stored q row of any number of q candidates, a pending slot's record and its size from the stored q's candidates). The renorm and the chain hold a slot's tile c in lane `c % wave_size` of its group `c // wave_size` (a group a register, `wave_size` the traced target's wave, each group function taking it; a served vocab is one group on a 64-lane wave), so any vocab and either wave is taken; a slot's fixed-point mass keeps `MASS_FRAC_BITS` fraction bits up to 2**22 ids and fewer past them, so its whole mass stays below 2**`ROW_MASS_BITS`; `LogitFormat`, `logit_format`, `BF16`, `F16`, `F32` — the logits' formats the verify reads (bytes a logit, key bits, the infinity's magnitude bits, the floor that keeps every logit), a build parameter of every verify kernel; `chain_grid` — the chain launch's request CTAs and the helper CTAs that count a filtered verify's pending floors (a request CTA taking the requests the request CTAs apart where they do not all fit beside the helpers' reserve: a helper a CU, at most half the places), a choice for speed alone: no CTA waits on one that is not running, so any grid finishes; `Region`, `scratch_bytes`, `scratch_buffer`, `carve_scratch_regions`, `SCRATCH_ALIGN` — the ratio verify's work regions: one byte buffer allocated before KV sizing and carved once at the largest batch into named views (a NamedTuple of `Region`s in, the same NamedTuple of tensors out), each on a `SCRATCH_ALIGN` boundary. Plain Python, without FlyDSL |
| `spec_sampling/verify/launch_keys.py` | `stats_symbol`, `renorm_symbol`, `chain_speculative_sampling_symbol` — each verify kernel's symbol, every build parameter in it (a field by its full name, one parameter across them, e.g. the logits' format `logit_format`); `VerifyArg`, `StepValues`, `step_args`, `index_entry_words` — the arguments a verify step sets, resolved once a step by `ratio_verify` and named by every launch's `launch_replay.StepArg` |
| `spec_sampling/verify/logits.py` | `LogitLayout`, `logit_layout`, `LogitShards`, `logit_shards`, `vocab_shard_stride`, `vocab_shard_stride_arg`, `tile_vocab_shard_and_offset`, `tile_of_id`, `logit_offset` — where a verify's logits lie, `(num_tokens, num_vocab_shards, vocab_shard_size)` as the head hands them (one shard a token, or the pure-DP head's all2all vocab shards read where the exchange received them, the vocab shard stride a step argument), and its tiles cut per shard; `LogitsArgs`, `verify_token_index`, `token_logits_base`, `slot_span_and_logits_base`, `slot_span_and_logits_base_from_words`, `StepTokenLogits` / `step_token_logits` (a token's logits reader: `tile_read` a tile's `TileRead`, its loads at the reader's `TileRead.access`, `q_candidate_logit_where` a lane's stored id's logit by its entry, `uniform_logit_where` one uniform id's; the module functions of those names dispatch to a reader's, so a stage takes the step's logits or another kernel's reader alike), `tile_words`, `load_words`, `unpack_logit_bits`, `is_nan_bits`, `ids_left_in_vocab_shard`, `logit_bits_to_f32`, `logit_type`, `logit_key`, `key_below`, `logit_keys`, `keys_below`, `logit_key_pair`, `key_below_pair`, `max_key`, `key_logit`, `load_index_entry` — a slot's token logits and their tiles as every verify kernel reads them (the token's index derived from `cu_num_draft_tokens` as the drafter lays it, `drafter.verify_logits_indices`: no index read; a thread's ids left in the vocab shard taken once), and a logit's value and order key in its format (16-bit keys `0x8000 ± magnitude`, fp32's `± magnitude`; a key's distance below a top without a select, `key_below`; a tile's keys a word at a time, a 16-bit format's two in one packed pair, `logit_keys` / `keys_below`) |
| `spec_sampling/verify/softmax_tile_stats_from_logits.py` | `softmax_tile_stats_from_logits`, `TileStats`, `tile_stats_layout`, `NEG_INF`, `LANES_PER_SLICE`, `SLICES_PER_CTA`, `IDS_PER_RUN`, `BINS_PER_TILE` — the verify's one read of the logits (FlyDSL; a CTA's slices, a slice's lanes, a lane's runs of ids, a tile's window bins): each (slot, tile)'s max, lowest id at it, `sum exp`, and under a filter its window of logit key counts; `slot_tile_stats`, `stats_smem`, `TileStatsOut` — that read of one (slot, tile) as a stage, from a `logits.TileRead` into each copy of `TileStatsOut` at its `hand_off.HandOffAccess`, any CTA width; `slices_per_tile`, `SLICES_PER_TILE_CHOICES`, `stats_cta_count`, `active_bound_count`, `share_cost`, `wave_cost`, `ROUND_COST`, `RUN_COST_BY_BOUND_COUNT` — the slices (waves of one CTA) a tile's runs are split over, chosen at each width by a cost model of the launch's resident rounds and a CTA's run over its share; `stats_launcher`, `warmup_every_share` — a share's build, the one map the launch and the startup compile take, and that compile at every share |
| `spec_sampling/verify/renorm/top_k_top_p_renorm_from_tile_stats.py` | `top_k_top_p_renorm_from_tile_stats`, `renorm_slot`, `finish_pending_slot` (stages: a token logits reader, `logits.StepTokenLogits`' methods, and each hand-off's access, `RenormAccess`; the verify's launches `RATIO_VERIFY_LAUNCHES`; `renorm_slot`'s `await_tile_stats` the wait for statistics whose writers run in the same launch, the mono LM head's ratio build, `atom/mono/lm_head/ratio.py`, past the slot's own reads, given its stored q as issued and its token logits' reader: the mono LM head lays there the places of the stored q's logits its ranks hand over, `atom/mono/lm_head/ratio_q_logits.py`), `renorm_smem`, `renorm_build_params`, `RenormBuildParams`, `renorm_key`, `renorm_context`, `RenormedProbs`, `renormed_probs`, `RenormBuild`, `RenormRegions`, `hand_off_regions` — a slot's `p_f` from its tiles (FlyDSL): statistics, the top-k/top-p floor from the window counts, `p_f(x)`, `q(x)`, `p_f` at the stored ids, each tile's survivors' mass and stored share; a pending slot handed on with its record (`layout.PendingRecord`) and finished by the chain launch's helpers from that record, its floor counts and its stored q's ids and probabilities (`finish_pending_slot`), when `queue_pending=True`. With `queue_pending=False` the mono LM head finishes the slot in its own CTA once its floor is counted |
| `spec_sampling/verify/renorm/kernel_args.py` | `LOGIT_ARGS`, `SLOT_INPUT_ARGS`, `FILTER_ARGS`, `FLOOR_ARGS`, `FLOOR_BIN_ARGS`, `Q_READ_ARGS`, `Q_ARGS`, `RENORM_OUTPUT_ARGS`, `PENDING_RECORD_ARGS`, `PENDING_QUEUE_ARGS`, `ANNOUNCE_ARGS`, `PENDING_FINISH_ARGS`, the helpers' `HELPER_*_ARGS`, `RENORM_FINISH_ARGS`, `logits_args` — the renorm kernel's arguments by the part of a CTA that reads them, each table read at that part's start (`atom/mono/device/kernargs.py` `read_stage_args`); the ones the chain's helpers finish a slot with; a pending slot's max and record, stored for a finish in its own launch (`PENDING_RECORD_ARGS`) or queued for the chain launch's floor units (`PENDING_QUEUE_ARGS`) |
| `spec_sampling/verify/renorm/q_candidates.py` | `QCandidates`, `QCandidateLoads`, `load_q_row_base`, `issue_q_candidate_loads` / `gather_q_candidate_logits` / `issued_q_candidate_words`, `q_candidate_count`, `q_candidate_read_id`, `recorded_q_candidates`, `load_q_candidate_words`, `park_q_candidate_ids` / `parked_q_candidate_words`, `p_at_q_candidates` — a draft row's stored q in the renorm: its request's row base loaded with the tile statistics, its ids and probabilities issued before the statistics, their logits gathered once they land (its entries and the id an entry's logit is read at, `q_candidate_count` / `q_candidate_read_id`, the gather's and the mono LM head's hand-over's one reading) (a filtered row's past its window counts' issue, so the counts wait on the tile statistics alone and the gather lands under the floor), the ids and probabilities parked in LDS across a filtered row's floor (its probabilities copied there by LDS DMA as issued, its ids stored once they land) (a pending row's read where its record locates them), then `p_f` at every stored id, `q(x)` and each tile's stored share, every group's in one halving tree (`lane_reduce_scatters`, a tile's compares of all groups one leaf) |
| `spec_sampling/verify/renorm/pending_floor_helper_ctas.py` | `run_floor_units`, `read_queued_counts`, `floor_start`, `FLOOR_UNIT_ARGS`, `helper_smem`, `helper_lds`, `HelperLds`, `HelperBuild`, `tiles_per_unit`, `HELPER_OCCUPANCY` — the chain launch's floor units, run by every CTA of it (a helper at once, a request CTA past its requests): the queued rows' floor counts as a coarse and a fine phase, a unit of a row's tiles at a time (the phase's tiles over the helpers, one to `floor_bin_counts.MAX_RUN_TILES`), helper `h` holding unit `h` of a phase and every unit past the helpers taken by a ticket, a CTA taking one only to run its unit at once; a coarse unit counted by the one CTA that claims it, a fine unit waiting only once every coarse unit of its row is held (claimed, or its ticket taken), claiming and counting any that is not first; the unit that makes a row's fine count whole finishing it and leaving its units, for its CTA to take the row off its request's unfinished slots (and run the request's chain where it was the last) and go on |
| `spec_sampling/verify/floor_bin_counts.py` | `FloorWork`, `floor_work`, `coarse_bins`, `coarse_totals`, `fine_bins` (a tile wholly below the floor bin by its statistics' max not visited, `tile_below_bin`), `load_coarse_bin`, `find_floor_bin`, `store_fine_counts` (into one `FineOut` for the CTA finishing the slot in this launch; a tile's counts word and survivors' mass alone, `fine_count_pair` and `fine_survivor_mass`, for a count that holds its tiles' and pushes them past its last, the mono LM head's pending token), `BINS`, `KEYS_PER_BIN`, `MAX_RUN_TILES`, `COUNTED_KEY_BITS`, `NUM_HIST_COPIES`, `reduce_scratch_words` — the coarse and fine counts of a pending row's 16-bit keys (bf16, fp16) and its floor's coarse bin: the device functions the helpers run, a CTA's LDS bins in `NUM_HIST_COPIES` copies, a fine copy's Int32 bins where the coarse copy's Int64 ones lie (the two counts one LDS place, `helper_smem`); `mass_unit`, `split_mass_limbs`, `join_mass_limbs` — a probability mass in fixed point of the row's `layout.mass_frac_bits` (p scaled by a power of two, exact, its integer and fraction words each truncated to a u32: `trunc_u32`, `hw_fract`), and an Int64 mass scanned as Int32 limbs, for the renorm's floor and the floor counts |
| `spec_sampling/verify/pending_floor_queue.py` | `store_pending_slot`, `load_pending_record`, `queue_if_pending_and_signal`, `queued_part_counts`, `any_queued`, `queued_ends`, `queue_entry`, `queued_count_word`, `TAKEN_COUNT_WORD`, `load_taken_count`, `queue_parts`, `RENORMED`, `was_pending`, `add_unfinished_slots`, `wait_for_count_or_unheld` (over `queue.load_unit_claims` / `first_unheld`), `signal_arrival` / `post_arrival` (an arrival count raised past a CTA's hand-offs, its result read / not), `FloorSync`, `FilteredLaunchCount` / `FilteredLaunch`, `load_pending_i32` / `_f32`, `store_pending` (a hand-off word as its `hand_off.HandOffAccess` says, a reader in the launch -- another CTA's or a TP peer's -- through `store_hand_off` / `load_hand_off`) — how the renorm launch hands its pending rows on to the chain launch's CTAs: one queue in `queue_parts` parts (a target's wave lanes, the scratch sized by the target's own) and a count each, read whole past the launch boundary (their running sums, a ballot finding an entry's part), in one of two sync sets the host alternates by its count of filtered launches, with the chain's take count; a done word a slot, finished or pending, read with its outputs; each request's count of unfinished slots, whose add back to zero runs the request's chain; each coarse unit's claim word, the launch's tag (that count plus one) swapped in by the one CTA that counts it (`queue.claim_unit`) |
| `spec_sampling/verify/chain_speculative_sampling_from_renorm.py` | `chain_speculative_sampling_from_renorm`, `chain_request`, `chain_smem`, `ChainBuild` — the ratio verify's last launch (FlyDSL, a CTA a request; filtered, the request CTAs each taking the requests the request CTAs apart, `chain_grid`, the floor helpers past them, and every CTA running the floor units, a request's chain run by the add that leaves none of its slots unfinished): the kernel and its launch, from the renorm's `RenormedProbs` through the verify outcome and the sampling to the rejection sampler's outputs, its per-step arguments the verify plan's `VerifyArg`s; a request's chain no slot of which is left pending as a stage (`chain_request`, its arguments `REQUEST_CHAIN_ARGS`, the renorm's outputs by the chain's names `RENORM_NAMES`, its LDS `chain_smem`, a token logits reader as the renorm's stages take; `await_renorms` the wait for its slots' renorms where they run in the same launch, the mono LM head's ratio build, past the request's own reads, the verdict's inputs no CTA of the launch writes -- its Philox uniforms and stored q's counts, `_verdict_inputs` -- made ahead of it); the chain's token rule (`first_greedy_mismatch`, greedy exact match, else `first_rejected_draft`, `u q(x) < p_f(x)`) and the step's Philox uniforms it and the sampling take (`philox_uniform`, over `atom/mono/device/race.philox4x32`, Triton's Philox4x32-10, the round function the lossless draft's sample takes too); a request's slots a lane each in groups of a wave's lanes, any slot count (`slot_lanes`, `slot_at`, `slot_readlane` / `slot_readlane_f64`, `put_slot`, `slot_min` / `slot_max`); its block rule (`block_verify`, `block_accepted_prefix`, `slot_batches`, `num_block_residual_sum_words`, Sun et al. 2024): the stop, its weight, and each draft's residual mass on its stored ids, the draft rows read and summed a register-bounded batch at a time; the stop row's stored q entries below its count (`mask_q_candidates_past_count`) |
| `spec_sampling/verify/residual_inverse_cdf_sampling.py` | `sample_residual_or_bonus_token` — the chain's one inverse-CDF sample at the stop row from its residual: the stored ids first (the stop row's residual mass summed here unless the block rule did), then the one tile it lands in (its stored ids marked in that tile's own bitmap; only a thread whose running sums can straddle the target adds them, `_first_passing_and_last_with_mass`; the stop slot's tile masses staged in LDS up to a wave's slots, read from global past them, the chain's `_tile_masses_at_sample_position`) |
| `spec_sampling/verify/residual_mass.py` | `residual_f32`, `round_down_to_residual_grid`, `wave_sum_grid_values`, `store_wave_grid_sums` / `cta_grid_sum` — the stored ids' residual `relu(w p_f - q)` on a fixed fp64 grid, so the chain's residual masses and running sums are exact in any order (a wave's sums, and a CTA's through its waves' sums in LDS); `cta_residual_sums` — residuals' sums over a CTA on that grid in one exchange, the one sum the block rule and the sample position share; `readlane_f64` — an fp64 lane read (fp64 prefixes in lane and thread order are `atom/mono/device/ops.py`'s `wave_prefix_dpp` / `block_excl_scan`) |
| `dspark_markov_stage1.py` | `markov_logits_tile` / `markov_logits_tile_of`, `publish_tile_argmax`, `markov_launch_geometry` — stage 1 of the greedy DSpark Markov op (`dspark_markov_argmax`): the bias GEMV tile (ids loaded, or handed in), its (max, lowest id), and its launch geometry; the lossless sampled op has its own FlyDSL GEMV (`markov_logits_and_tile_stats`) |
| `dspark_markov_argmax.py` | `dspark_markov_argmax` / `dspark_markov_argmax_tp` — the default greedy DSpark draft position (full-vocab and vocab-sharded head); `dspark_markov_block_argmax_tp` — the whole greedy block over a vocab-sharded head: one launch per position with a packed-word `atomic_max` up to `MARKOV_ATOMIC_MAX_ROWS` rows, `dspark_markov_argmax_tp` per position above (MiniMax-M3.1 uses it; DeepSeek-V4.1 still calls `dspark_markov_argmax_tp`, as its confidence head needs each position's `W1[prev]` rows) |
| `spec_sampling/draft/dspark_markov_sample.py` | `dspark_markov_sample`, `dspark_markov_sample_tp` — the lossless DSpark draft: samples each block position and stores its top-K `q` for the ratio verify, over the whole vocab or a TP-sharded LM head; the ops' registration, fake and input checks (`sampled_weights_unsupported`, the check lossless sampling's arming also asks) and a drafter's call of either (`sample_position`) |
| `spec_sampling/draft/markov_sample_plan.py` | Host decisions for `QSampleInputs`, survivors eligibility and capacity, split and fused build sizes, and the peer layout and replication offsets (`sample_layout`, `candidate_regions`) |
| `spec_sampling/draft/markov_sample_launch.py` | `dspark_markov_sample_work` allocates `MarkovWork` and opens peers at bind time. `logits_and_sample` chooses the launches before the first kernel writes its planes or statistics. At allocation, `warmup_survivors` compiles the statistics, candidate, survivor and sampling kernels for reachable int32 draft widths. It runs survivors, split or fused on one GPU and replicated or owner sampling over TP ranks. |
| `spec_sampling/draft/markov_tile_gemv.py` | `resident_gemv`, `resident`, `RESIDENT_MARKOV_RANK`, `w2_operands`, `b_quad`, `lane_values`, `lane_logits_and_rare`, `lane_plane_words` — the Markov GEMV of a wave's tile as the lossless draft's kernels compute it, apart from any one kernel, so a kernel recomputing some tiles' logits (`markov_survivors`) gets the first launch's bits: the tables as a build addresses them (`Tables`, `row_layout`, `TABLE_OFFSET_BYTES`), a tile's W2 rows as the MFMAs' A operands, a K step's `W1[prev]` B quad from memory, the products in K order off the token's row in LDS, and the lane's logits, their rare arm and their plane words |
| `spec_sampling/draft/markov_logits_and_tile_stats.py` | `markov_logits_and_tile_stats`, `balanced_cta_grid` — the lossless DSpark draft's first launch (FlyDSL): the Markov GEMV at any rank (an even rank up to `RESIDENT_MARKOV_RANK` keeps a wave's W2 rows in registers and the `W1[prev]` rows in LDS, `markov_tile_gemv.resident_gemv`; past it, or at an odd rank, whose rows start off the word, both operands stream from memory in K passes; a rank short of a 32-column K step masks its last step on both operands; the tables' rows at any stride, `row_layout`: contiguous rows a build constant, else each table's stride a kernel argument, an odd stride read as an odd rank's rows are; bf16, fp16 or fp32 base logits (`logit_format`) and bf16 or fp16 tables, each pair a build of its own; tables past 2 GiB, `TABLE_OFFSET_BYTES`, read from each row's 64-bit base, a streamed `W1[prev]` row by each lane's own global loads, `pointers.g_ld_words`; a wave a tile, a CTA's waves the widest whose tiles leave no CU idle of those whose LDS a CTA holds on the target (`_fitting_wave_counts`, `_lds_layout`; gfx942's 64 KiB drops the widest fp32-logit builds), `cta_grid`, each width a build of its own; where that is the widest, a narrower width, a token CTA a group, whose busiest CU moves fewer bytes, taken where the CTAs a CU holds (HIP's answer on the device, `code_objects.launcher_ctas_per_cu`) put at least the widest's waves on a CU and no more rounds on the busiest CU, a width a CU's LDS cannot hold enough of passed over uncompiled, `balanced_cta_grid`; at the widest, where a CTA holds more than one token group, the next group's MFMAs issued before this group's epilogue so the two overlap, `_is_pipelined`), each id's bf16 order key and the low half of its fp32 logit (two int16 planes; none in a build without `has_planes`), each tile's max, lowest id at it and sum of exponentials at the row's exp2 scale (`sampling_request.exp2_scale`, divided in the kernel from the row's temperature; the sampling's row head divides the same), and, for a fused sampling alone (a build with `has_run_maxima`), each `RUN_IDS`-id run's largest key (`run_max_keys`) |
| `spec_sampling/draft/q_select_and_sample.py` | `build_stage`, `fits_one_launch` (whether a row's units and head blocks fit a ``split`` launch's LDS) — its second launch (FlyDSL, one CTA a row, or a row split over C CTAs at the narrow end, the same bits for every C): the row's n largest keys within reach by two radix passes, their exact fp32 weights, top-k / top-p on fixed-point masses, the stored q and the sample (an exponential race); a split row on one GPU is one launch, its units handing each pass's histograms over as arrival-count words beside the row's counter and staging their entries as `sync.Mailbox` pairs of the row's staging tag (`STAGING_TAG_WORD`, in the counter's line), unit 0's holder polling them and sampling, each unit run by the CTA that claims it (`queue.claim_unit`, tag `CLAIMED`: a CTA's own unit unless another claimed it first, and, as a rescue, any unit its first pass finds not yet arrived and held by no CTA), so a CTA waits only on units running CTAs hold, and the last to finish zeroes the counter, the arrival-count words and the claims and moves the tag on; a fused row selects its candidate runs from the run maxima (`RUN_IDS` ids a run), then its n keys from those runs' keys alone, the same n as over the whole plane, any vocabulary (past one launch's head blocks, the build's `max_head_blocks`, `q_sample_device.head_block_limit`, its heads merged a wave's blocks a trip and its run maxima read `FUSED_SEGMENT_KEYS` a thread a segment a trip, none held) |
| `spec_sampling/draft/markov_candidate_tiles.py` | `build_candidate_tiles`, `candidate_tiles_launcher`, `launch_args`, `head_and_floor`, `tile_keys_per_thread`, `waves_per_head_block`, `num_tile_words`, `MAX_NUM_TILES`, `HEAD_AND_FLOOR_WORDS`, `FLOOR_WORD` — the ``survivors`` form's second launch (FlyDSL, a CTA a row), over the tile statistics alone: each row's head as a ``fused`` row's, its floor (its n largest keys lie at or above it) and its candidate tiles (those whose max reaches the floor), into ``heads_and_floors`` and ``candidate_tiles`` |
| `spec_sampling/draft/markov_survivors.py` | `build_survivors`, `launch_args`, `survivors_batch_unsupported`, `survivor_buffers_unsupported`, `survivors_launcher`, `SURVIVORS_ARCHS`, `shares_rows`, `base_rows_aligned`, `survivor_entry`, `lowest_id`, `SURVIVOR_RECORD_WORDS` — its third launch (FlyDSL, on the grid of `cta_grid`, a wave a tile): each candidate tile's logits recomputed by the first launch's GEMV (`markov_tile_gemv.resident_gemv`, the same bits), its keys at or above the row's floor (its survivors) stored as a record a (row, tile), the rest in place in the planes, a CTA's waves walking its tokens on `W1[prev]` rows copied into LDS once (`shares_rows`, where the target holds that walk); `survivors_batch_unsupported` the batches it refuses by their shape, tables, logits' dtype and GPU, `survivor_buffers_unsupported` the inputs and hand-offs it refuses |
| `spec_sampling/draft/survivor_select_and_sample.py` | `build_survivor_sample`, `survivor_sample_launcher`, `launch_args`, `survivor_tiles_per_thread`, `SURVIVOR_KEYS_PER_THREAD` — its last launch (FlyDSL, a CTA a row): the row's survivors gathered from its candidate tiles' records (and the planes past a record's two) into LDS in id order (those past a record's two, two of every tile a trip), one block scan placing them, and the n largest from the floor selected (the radix passes, the cuts `top_k_radix_select.high_byte_cut_shared` / `low_byte_cut_shared`, then `write_selected_slots`), the n a ``fused`` row selects in the same slots, then weighed, cut, stored and sampled (`weigh_cut_store_and_sample`); a row of more survivors than `unit_plan.MAX_NUM_SURVIVORS` (many equal keys, rare) writes its candidate tiles' key plane row whole, survivors kept and 0 elsewhere, and selects it a segment at a time (`PlaneSegments`) |
| `spec_sampling/draft/markov_sample_across_ranks.py` | `build_across_ranks` — exchange each rank's candidates and block heads at system scope, then select, apply top-p and sample on every rank for the replicated launch or on the owner for the three-phase launch. The owner pushes its q row and drafted id for each rank to copy. Tasks issue their pushes before waiting and can claim unstarted work on their rank. |
| `spec_sampling/draft/unit_plan.py` | `shard_bits`, `least_shard_bits`, `keys_per_thread` — how a row splits into units (no GPU compiler): the shards a one-GPU plane row takes at a batch, 0 (a CTA a row, ``fused``) where they would leave a unit more than `MAX_SPLIT_KEYS` keys a thread (over TP ranks a rank's plane row is one unit); a thread's keys of a CTA's ids (`keys_per_thread`); the selection's sizes (`THREADS`, `BLOCK_IDS`, `MAX_KEYS`, `MAX_SPLIT_KEYS`, `UNIT_HIST_WORDS`, `MAX_UNITS`, `MAX_NUM_SURVIVORS`, `SURVIVORS_PER_RECORD`) |
| `spec_sampling/draft/race_sample.py` | `race_sample_block`, `RaceBlock`, `race_work`, `RaceWork`, `RaceStore`, `race_disabled_reason`, `race_enabled`, `race_max_rows`, `race_custom_gather` — `dspark_lossless` reads `race_disabled_reason` for the `ATOM_SPEC_LOSSLESS_RACE` deployment switch. `race_enabled` is its boolean form. An exponential race draws a block of up to `race_max_rows` rows over each rank's vocab shard, relative to the row's max (one launch a position, after each of which one 8-word record a row crosses the ranks by an all-gather, then one closing launch), the dense logits and the row's max and `log Z` stored for the verify at the race's own slot rows; where a race build takes the block, DeepSeek-V4.1 Mono races it inside its fused draft head instead (`models/deepseek_v41/mono/kernels/draft_head.py`), and `race_sample_block(..., has_stored_logits=True)` races the logits that head stored again, unchanged, for `ATOM_MONO_CHECK` (`deepseek_v41/mono/check.py`, `check_race_head`) |
| `spec_sampling/draft/sample_peer_buffer.py` | `sample_peer_layout`, `task_claims` — the cross-rank sampling's peer buffer: the candidate and q-row flags, the rank's task claims (a token's candidates, then an owned token's sampling, each read and swapped by the rank's own CTAs alone), the candidate rows (a row's ranks' candidates and heads at its owner) and the q rows (the owner's stored q and drafted id at every rank), one copy each (the replicated launch's candidate rows and flags two, by launch parity). |
| `spec_sampling/peer_buffer.py` | `open_sample_peers` creates a separate `SamplePeers` for each owner. Markov and standalone Race share the protocol in `begin_peer_launch` and `finish_peer_launch`. Each owner has independent generation and arrival counters. A single-rank Markov launch allocates no payload. |
| `spec_sampling/draft/top_k_radix_select.py` | `select_top_n`, `radix_cut`, `high_byte_cut_shared`, `low_byte_cut_shared`, `CUT_WAVE`, `bins_per_lane`, `lds_add` — the selection the sampling launches run: the radix passes (a histogram copy a lane, folded), the cut (`radix_cut`: `high_byte_cut`, then `low_byte_cut`, over histogram copies a stride apart; or the CTA's one cut computed by one wave alone, `CUT_WAVE`, and handed to the other threads through LDS past a barrier, `high_byte_cut_shared` / `low_byte_cut_shared`: `markov_candidate_tiles`' floor over `count_parts`' copies, `survivor_select_and_sample`'s cut) and each thread's keys above it into id-ordered slots (`write_selected_slots`: a slot moved by both halves' 0 / 1 at once, one packed min, one packed subtract and one dot product; a slot's word its global id less the slot's LDS byte address, read by `selected_id`; a row's keys too many to hold as `PlaneSegments`, each pass a segment a trip), a split row's unit histograms |
| `spec_sampling/draft/q_sample_device.py` | `block_head` (`block_stats`, a block's tiles or ``tiles_per_lane`` of them a lane, then `stats_head`), `merge_heads`, `heads_out`, `head_block_limit`, `clear_selection_lds`, `entry_words`, `step_row_stores`, `token_sampling_inputs`, `samples_token`, `fused_lds_share`, `store_point_mass`, `weigh_cut_store_and_sample` — the CTA-level steps the sampling kernels share around the selection, read by `q_select_and_sample` (``fused``, ``split``), `markov_sample_across_ranks`, `markov_candidate_tiles` and `survivor_select_and_sample`: the row's head from its tile statistics (a CTA's heads, `heads_out`; a build's head blocks, `head_block_limit`), the selection's LDS cleared, a selected entry's hand-off words, a row's stores and sampling inputs, a CTA-a-token build's share of the LDS (`fused_lds_share`; a ``fused`` or `survivor_select_and_sample` build asserts where its fewest copies exceed it), a deterministic row's point mass, the weights, top-p, stored q and sample |
| `spec_sampling/draft/kernel_symbols.py` | `STAGES` and the builds' kernel symbols — the sampled Markov op's build keys, importable without the GPU compiler |
| `spec_sampling/sparse_q_store.py` | `SparseQStore`, `NUM_Q_CANDIDATES`, `num_q_candidates_for`, `q_or_zero_if_invalid`, `q_words`, `load_q_candidate_row` — the sparse draft `q` a drafter writes and the ratio verify reads, independent of any drafter; `q_or_zero_if_invalid` the stored q as every verify kernel reads it (0 where it is not a probability), `q_words` a thread's share of the draft's q row read across launches (a share past the q row's end, `layout.q_ragged`, word by word through the q row's resource, reading 0), `load_q_candidate_row` a q-store row read only by the threads holding its entries |
| `spec_sampling/sampling_filter.py` | `request_filters`, `RequestFilters`, `top_k_enabled`, `top_p_enabled`, `any_filter_enabled`, `writes_window_counts`, `reads_window_counts`, `TOP_K_DISABLED` — a batch's top-k/top-p as the ratio verify's kernels read them (`RequestFilters.kernel_args`), and the one source of the host's rules and the verify kernels' predicates on them: whether a request filters, and whether the statistics write and the renorm reads a token's window counts |
| `spec_sampling/sampling_request.py` | `request_span_words` / `request_span_from_words`, `request_filter`, `request_filter_words` / `request_filter_from_words`, `exp2_scale`, `filter_bounds`, `survives` — what every FlyDSL sampling kernel reads of a request: its draft rows, its exp2 scale and its top-k/top-p, by `sampling_filter`'s rules (a span's or a filter's words issued apart from the values made of them, so a kernel can issue its other reads before it waits on them), and the survival rule the renorm's floor and the floor counts share |
| `spec_sampling/targets.py` | Pure Python, independent of FlyDSL. DSpark lossless declines devices outside `IMPLEMENTED_ARCHS`. For each target, `test_spec_sampling_builds_on_every_target.py` compiles the deployment keys and checks the mono build gate. `RACE_ARCHS` lists dense Race targets and `DEFAULT_RACE_ARCHS` those enabled without opt-in. The measured `RACE_REF_SHARD` bounds Race admission and selects FUSED at equality when the other head conditions hold. |
| `atom/mono/device/hand_off.py` | `HandOffAccess` selects `WITHIN_LAUNCH`, `ACROSS_RANKS` or `ACROSS_LAUNCHES`. `store_hand_off`, `load_hand_off` and their `_at` variants require an explicit in-launch reader scope. The announcing operations (`sync.publish`, `pending_floor_queue.signal_arrival` and `post_arrival`) drain the stores. Read after the matching announcement. `store_for` and `load_for` also support later launches with the default policy. `word_runs` and `load_word_run` group consecutive words in runs of four, two and one. `words_as_f32` reinterprets each word as a float. |
| `required_channel.py` | `DeviceChannel` and the pure-torch twins of the channel kernels — `tool_choice="required"` channel mask (Kimi-K3) |
| `triton_required_channel.py` | `constrain_logits`, `advance_states` — the channel mask kernels |
| `base_config.py` | `QuantizeMethodBase` abstract class |
| `minimax_m3/qkv_chain.py` | MiniMax-M3 decode QKV front chain: static eligibility (`layer_ok`, `linear_ok`), the per-call check (`takes_chain`: the step's sparse-metadata flag, then aiter's row window), the activation quantizer, the chain weight scale and the load-time warm-up around aiter's `qkv_chain_insert`; the layer's own path is `MiniMaxM3SparseAttention.qkv_front`, bound as its `project_qkv` by `post_load`, the insert `SparseMHAPagedAttentionImpl.rope_cache_chain` |
| `utils.py` | Helper utilities: `shuffle_weights`, `normalize_e4m3fn_to_e4m3fnuz`, `per_tensor_dequantize`, etc. |

### `atom/spec_decode/` (lossless sampling)

| File | Description |
|---|---|
| `draft_q_slots.py` | `DraftQSlots` — which `SparseQStore` rows each live request's draft `q` occupies across steps |
| `draft_q_staging.py` | `DraftQStaging` — the host staging of each step's Philox key and q row bases (the draft reads the target's own temperatures and filters) |
| `dspark_lossless.py` | `DSparkLossless` — arms the feature for a drafter and owns its `q` store, scratch and staged inputs |
| `serial_lossless.py` | `SerialDraftLossless` — the same for `EagleProposer` with a `SampledMTPDraft`, plus its draft steps' sampled passes and heads |

### `atom/model_ops/attentions/`

| File | Description |
|---|---|
| `backends.py` | `AttentionBackend`, `AttentionMetadataBuilder`, `CommonAttentionBuilder`, `AttentionImpl` abstract classes |
| `aiter_attention.py` | `AiterBackend`, `AiterAttentionMetadataBuilder` — MHA backend with persistent ASM paged attention support |
| `aiter_mla.py` | `AiterMLABackend`, `AiterMLAMetadataBuilder` — MLA backend with sparse attention support |

### `atom/model_ops/attentions/pool_layout/` and `.../token_layout/`

Two packages, two axes. `pool_layout` answers **where a byte lives** in the
cache pools and is a function of the config; `token_layout` answers **where
this step's tokens go** and is a function of the batch, so it is rebuilt every
step. A backend consumes both and belongs to neither.

Membership has three parts, and only the third is machine-checkable. **By
topic** — the axis decides, not the dependencies. **Arithmetic, not staging** —
a member computes an answer and does not write or upload a `forward_vars`
mirror; `page_unit_geometry` is a mixin over `self.model_runner` and still
qualifies because it only reads, so taking `self` is not the line, having a
side effect on the step's buffers is. **Reachable without `aiter` or the rest
of `atom`**, so a member is importable on a runner with no AITER build and no
GPU — CI is such a runner, and one import failure during collection aborts the
whole run rather than one test, so `tests/test_layout_packages.py` enforces
that part over both packages. Do not mistake the checkable part for the rule.

Two absences are deliberate. `v4_kernels/pool_index.py` is
`v4_pool_geometry`'s device-side half — the same row formulas as `@triton.jit`
device functions for the eight kernels that address the pool — and stays with
the kernels; `tests/gpu/test_pool_index.py` pins the two sides together. And a
per-token shape that only one caller has stays with that caller: V4's decode
positions are ragged, and the one-token decode slot mapping comes from
`last_block_num_tokens` rather than from a position.

| File | Description |
|---|---|
| `pool_layout/sub_pool_spec.py` | `SubPoolSpec`, `page_pool`, `state_pool`, `plan_pools` — sub-pool sizing as arithmetic over a byte budget |
| `pool_layout/v4_pool_geometry.py` | `UnifiedPoolGeometry`, `WindowParams`, the compress ratios — where a DeepSeek-V4 row lives, and which rows a step may see |
| `pool_layout/page_unit_geometry.py` | `PageUnitGeometryMixin` — where a K3 checkpoint image's bytes land in the MLA paged pool |
| `pool_layout/entry_arena.py` | `EntryField`, `entry_bytes_for`, `plan_regions`, `EntryMajorArena` — what one entry of a cache class holds, and where those bytes are put |
| `pool_layout/paged_state_copy.py` | `plan_segmented_copy`, `launch_copy_descriptor` — scattering that byte run across PAGE units and back |
| `token_layout/prefill.py` | `prefill_positions` — where a ragged prefill chunk's tokens sit in their own sequences |
| `token_layout/decode.py` | `decode_positions` — the same for the rectangular speculative decode step |
| `token_layout/slots.py` | `slot_mapping` — which KV slot a token is written to, one gather for both sides |
| `token_layout/batch_ids.py` | `build_batch_ids` — builds the token → sequence map every kernel resolves per-sequence data through. Query lengths in gives `batch_id_per_q_token`, context lengths in gives `batch_id_per_k_token`; the two axes are not interchangeable. `build_query_layout` writes a step's `cu_seqlens_q` and `batch_id_per_q_token` out to its running width, `build_cu_seqlens` the offsets alone |

### `atom/model_ops/fused_moe/`

| File | Description |
|---|---|
| `config.py` | `FusedMoEConfig`, `FusedMoEQuantConfig`, `FusedMoEQuantDesc`, `GroupShape`, factory functions (`fp8_w8a8_moe_quant_config`, `mxfp4_w4a16_moe_quant_config`) |
| `modular_kernel.py` | `FusedMoEModularKernel`, `FusedMoEPrepareAndFinalize`, `ExpertTokensMetadata` — modular MoE kernel pipeline |
| `mori_prepare_finalize.py` | `MoriPrepareAndFinalize` — MORI all-to-all dispatch/combine for expert parallelism |
| `routed_rows.py` | `RoutedRowsWire`, `resolve_routed_rows_wire` — the format routed rows travel in across a dispatch or a DP / PCP gather |
| `utils.py` | MoE utility functions |

### `atom/utils/`

| File | Description |
|---|---|
| `selector.py` | `get_attn_backend()` — selects `AiterBackend` or `AiterMLABackend` based on `use_mla` flag |
