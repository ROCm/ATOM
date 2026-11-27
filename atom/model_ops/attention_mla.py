# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import logging
from dataclasses import dataclass
from functools import partial as functools_partial
from typing import TYPE_CHECKING, ClassVar, Protocol

import torch
import triton
import triton.language as tl
from aiter import (
    QuantType,
    concat_and_cache_mla,
    dtypes,
    flash_attn_varlen_func,
    fused_qk_rope_concat_and_cache_mla,
    get_hip_quant,
    get_mla_metadata_v1,
)
from aiter import indexer_qk_rope_quant_and_cache as _indexer_qk_rope_quant_and_cache

# The segmented (page_size>1) MLA cache kernels only exist in newer aiter
# builds. Import them lazily so that the default page_size=1 path keeps working
# on aiter versions that do not ship the seg variants.
try:
    from aiter import (
        concat_and_cache_mla_seg,
        fused_qk_rope_concat_and_cache_mla_seg,
    )
except ImportError:
    concat_and_cache_mla_seg = None
    fused_qk_rope_concat_and_cache_mla_seg = None
from aiter.dist.parallel_state import get_dp_group, get_tensor_model_parallel_rank
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.mla import mla_decode_fwd, mla_prefill_fwd
from aiter.ops.attention import (
    MLA_DECODE_KERNEL_HEAD_COUNTS,
    get_mla_decode_num_heads,
    get_mla_decode_shape_support,
)
from aiter.ops.triton.attention.mla import mla_decode_fwd as triton_mla_decode_fwd
from aiter.ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla import (
    fused_bf16_bmm_cat_quant_pad_mla,
)
from aiter.ops.triton.fusions.fused_kv_cache import (
    fused_qk_rope_cat_and_cache_mla as triton_fused_qk_rope_cat_and_cache_mla,
)
from aiter.ops.triton.gather_kv_b_proj import gather_kv_b_proj
from aiter.ops.triton.kv_cache import cat_and_cache_mla as triton_cat_and_cache_mla
from torch import nn

from atom.config import (
    get_current_atom_config,
    q_proj_is_qrep_widened,
    qrep_enabled_for_layer,
    qrep_for_step,
)
from atom.distributed.dcp_utils import (
    NONPS_MAX_Q_ROWS,
    _runs_on_gfx950,
    dcp_persistent_supported,
    dcp_prefill_merge_bf16_ok,
    get_dcp_group,
    get_dcp_rank,
    get_dcp_world_size,
    mla_cache_dtype,
    mla_dcp_decode_call,
    mla_dcp_decode_is_persistent,
    mla_dcp_decode_shape_support,
    mla_dcp_sparse_prefill_is_persistent,
    mla_dcp_sparse_prefill_kv_splits,
    mla_dcp_sparse_prefill_mode,
    mla_dcp_sparse_prefill_uses_nonps,
)
from atom.distributed.pcp_utils import (
    get_pcp_world_size,
    pcp_allgather_rerange_many,
    pcp_is_enabled,
)
from atom.model_ops.attentions.sparse_mla_head_groups import (
    PERSISTENT_WORK_BUFFERS,
    sparse_prefill_kv_granularity,
    sparse_prefill_rows_whole,
)
from atom.model_ops.dcp_ops import (
    dcp_all_gather_prefill_query_heads,
    dcp_gather_sparse_prefill_kv,
)
from atom.model_ops.indexer.schedule import skips_index_topk
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import use_triton_gemm
from atom.model_ops.mla_fused.q_out_writer import select_decode_q_writer
from atom.model_ops.mla_query_heads import _MLA_MIN_HEADS
from atom.model_ops.sparse_mla_work_plan import patch_work_kv_ranges
from atom.model_ops.triton_fused_mla_ctx_kv import fused_mla_ctx_norm_rope_cache
from atom.model_ops.triton_fused_qkv_quant import (
    fused_kv_per_tensor_quant,
    fused_qkv_per_tensor_quant,
)
from atom.model_ops.triton_mla_prefill_k_cat import cat_prefill_k, kernel_arch
from atom.model_ops.utils import (
    dynamic_per_batched_tensor_quant,
    get_and_maybe_dequant_weights,
    quant_fp8_per_tensor,
)
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs, get_hf_text_config
from atom.utils.decorators import mark_trace
from atom.utils.forward_context import (
    AttentionMetaData,
    ForwardContext,
    get_forward_context,
    pass_scheduled_tokens_gpu,
)
from atom.utils.region_graph import eager_region, prefill_token_graph_capture
from atom.utils.selector import has_mla_indexer

if TYPE_CHECKING:
    from atom.model_ops.dcp_ops import DcpAllGatherHandle

# DCP prefix-gather prefetch only pays for steps with at least this many new
# tokens in a sequence: below it the step is host-launch bound, there is no long
# kernel to hide a gather behind, and the side-stream bookkeeping only adds host
# time (measured on MI355: +5 ms on a 1024-token tail step).
_DCP_AG_PREFETCH_MIN_NEW_TOKENS = 8192

# Cap on the KV-split budget: aiter cuts the KV walk into
# `min(num_clusters, cap * batch_size)` parts, and a negative cap means uncapped
# -- as many parts as the machine has clusters (v1_2_device.cuh:894).
_MLA_SPLIT_BUDGET_AUTO = -1


def indexer_qk_rope_quant_and_cache(
    q: torch.Tensor,
    q_out: torch.Tensor,
    weights: torch.Tensor,
    weights_out: torch.Tensor,
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    positions: torch.Tensor | None,
    cos_cache: torch.Tensor | None,
    sin_cache: torch.Tensor | None,
    epsilon: float,
    quant_block_size: int,
    scale_fmt: str | None,
    weights_scale: float,
    preshuffle: bool = False,
    is_neox: bool = True,
    q_scale_out: torch.Tensor | None = None,
    kv_cache_scale: torch.Tensor | None = None,
    *,
    scale_layout: str = "flydsl",
    rope_dim: int = 64,
) -> None:
    """Run AITER's fused HIP indexer writer with ATOM's DCP query semantics.

    The two scale buffers together switch the op to packed E2M1 + e8m0 outputs.
    Supplying only one is refused before it can write FP8 into FP4 buffers.
    OPUS accepts NoPE and publishes all Q rows. The writer receives the
    explicit layout and RoPE width on every call, including FP8/FlyDSL defaults.
    """
    if (q_scale_out is None) != (kv_cache_scale is None):
        raise ValueError(
            "FP4 output needs both q_scale_out and kv_cache_scale, got only "
            + ("q_scale_out" if q_scale_out is not None else "kv_cache_scale")
        )
    fp4_out = (
        {"q_scale_out": q_scale_out, "kv_cache_scale": kv_cache_scale}
        if q_scale_out is not None
        else {}
    )
    if scale_layout != "flydsl" and q_scale_out is None:
        raise ValueError("An explicit FP4 layout requires both scale buffers")
    _indexer_qk_rope_quant_and_cache(
        q,
        q_out,
        weights,
        weights_out,
        k,
        kv_cache,
        slot_mapping,
        norm_weight,
        norm_bias,
        positions,
        cos_cache,
        sin_cache,
        epsilon,
        quant_block_size,
        scale_fmt,
        weights_scale,
        preshuffle=preshuffle,
        is_neox=is_neox,
        # OPUS has always published every Q row, including negative K slots.
        compute_all_q_rope=scale_layout == "opus" or get_dcp_world_size() > 1,
        scale_layout=scale_layout,
        rope_dim=rope_dim,
        **fp4_out,
    )


def _sparse_index_workspace(
    out: torch.Tensor | None,
    total_out: int,
    *,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if out is None:
        return torch.empty(total_out, dtype=torch.int32, device=device)
    if out.numel() < total_out:
        raise RuntimeError(
            f"{name} requires {total_out} int32 sparse-index slots, "
            f"but workspace has only {out.numel()}."
        )
    return out[:total_out]


from aiter.ops.triton.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (  # isort: skip
    batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant as _aiter_triton_fp8_bmm,
)
from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (  # isort: skip
    # Triton BF16 batched GEMM (Y[i] = X[i] @ W[i]^T). Used for the BF16 MLA-absorb
    # path: gfx1250 hipBLASLt's bf16 batched GEMM (what torch.bmm dispatches to)
    # memory-faults, so route BF16 absorb through this Triton kernel instead.
    batched_gemm_bf16 as _aiter_triton_bf16_bmm,
)

concat_and_cache_mla = mark_trace(
    concat_and_cache_mla, prefix="kv_cache", torch_compile=False
)
if concat_and_cache_mla_seg is not None:
    concat_and_cache_mla_seg = mark_trace(
        concat_and_cache_mla_seg, prefix="kv_cache_seg", torch_compile=False
    )
fused_qk_rope_concat_and_cache_mla = mark_trace(
    fused_qk_rope_concat_and_cache_mla, prefix="rope_and_kv_cache", torch_compile=False
)
if fused_qk_rope_concat_and_cache_mla_seg is not None:
    fused_qk_rope_concat_and_cache_mla_seg = mark_trace(
        fused_qk_rope_concat_and_cache_mla_seg,
        prefix="rope_and_kv_cache",
        torch_compile=False,
    )
fused_bf16_bmm_cat_quant_pad_mla = mark_trace(
    fused_bf16_bmm_cat_quant_pad_mla,
    prefix="k_up_proj_q_pack",
    torch_compile=False,
)
mla_decode_fwd = mark_trace(mla_decode_fwd, prefix="mla_decode", torch_compile=False)

# Paged Triton decode supports both interleaved and shuffled KV caches.
triton_mla_decode_fwd = mark_trace(
    triton_mla_decode_fwd, prefix="mla_decode_triton", torch_compile=False
)
triton_cat_and_cache_mla = mark_trace(
    triton_cat_and_cache_mla, prefix="kv_cache_shuffle", torch_compile=False
)
triton_fused_qk_rope_cat_and_cache_mla = mark_trace(
    triton_fused_qk_rope_cat_and_cache_mla,
    prefix="rope_and_kv_cache_shuffle",
    torch_compile=False,
)

# torch.set_printoptions(threshold=10_000)

logger = logging.getLogger("atom")

# _MLA_MIN_HEADS (16, from mla_query_heads): the MLA decode query-head floor;
# see mla_dense_min_query_heads.
# The one verify width at which ATOM decodes Kimi-K3's 12 heads a rank unpadded
# (mla_dense_min_query_heads). A measured choice, not a kernel rule: aiter
# mla_decode_fwd on MI355X (aiter 0dd2716), fp8 KV, 12- vs 16-head time,
# median over ctx 4k/32k/128k: at qlen 8, -2.4% / -3.1% / -3.7% / -9.1% at
# bs 1 / 2 / 4 / 8, with bit-identical output. At qlen 1-4 12 heads is slower
# at every batch size, 10-43% (medians over ctx; 3.5-44% per shape). At qlen
# 5-7 the medians run +6.4% to -5.0%, slower at bs 1.
_MLA_NARROW_QLEN = 8

# Keep the measured small-prefill range on one packed collective.
_DCP_BF16_PACKED_TAIL_MAX_ROWS = 32


def mla_dense_min_query_heads(atom_config, num_heads: int, dcp_world_size: int) -> int:
    """Query-head floor of every MLA layer's decode in native ATOM.

    The one model-level value MLAAttention pads its query to and
    AiterMLAMetadataBuilder plans the step's single ``work_*`` plan for, so
    the two cannot disagree. ``num_heads`` (Kimi-K3's 12 at tp8, which then
    decodes unpadded) when both hold:

    - ATOM measured 12 heads a rank faster: an fp8 KV cache at an 8-token
      verify (``_MLA_NARROW_QLEN``, the Kimi-K3 interactive band's DSpark 7);
    - ATOM asks aiter's ``get_mla_decode_shape_support`` about the decode it
      runs, and it answers native and supported at 12 heads.

    16 otherwise, including:

    - a model with an indexer (``has_mla_indexer``): its sparse layers'
      plans and kernels are sized for 16, and its dense layers share that plan;
    - plugin mode: vLLM, SGLang and RTP-LLM plan the decode in their own
      builders, and vLLM runs it non-persistent under DP;
    - DCP: its decode dispatches the gathered width;
    - a decode that is not aiter's persistent asm over the builder's plan.
    """
    spec = atom_config.speculative_config
    max_seqlen_q = 1 + (spec.num_speculative_tokens if spec else 0)
    # ATOM's measured choice (see _MLA_NARROW_QLEN), on fp8 only.
    narrow_is_faster = (
        num_heads == 12
        and atom_config.kv_cache_dtype == "fp8"
        and max_seqlen_q == _MLA_NARROW_QLEN
    )
    if not narrow_is_faster or is_plugin_mode() or dcp_world_size > 1:
        return _MLA_MIN_HEADS
    hf_config = get_hf_text_config(atom_config.hf_config)
    if has_mla_indexer(hf_config):
        return _MLA_MIN_HEADS
    # The decode the builder plans for: _forward_decode's asm branch (not the
    # Triton or shuffled-KV one), persistent by the layer's own predicate.
    persistent = (
        not envs.ATOM_USE_TRITON_MLA
        and not envs.ATOM_MLA_KV_SHUFFLED
        and mla_decode_is_persistent(
            dpa_persistent_supported=supports_dpa_persistent_mode(
                atom_config,
                kv_cache_dtype=atom_config.kv_cache_dtype,
                num_heads=num_heads,
                num_kv_heads=1,
            ),
            dcp_world_size=1,
            # Unread at dcp1; DCP returned 16 above.
            dcp_persistent_supported=False,
        )
    )
    if not persistent:
        return _MLA_MIN_HEADS
    # Described as _forward_decode calls mla_decode_fwd on this path: Q in the
    # KV cache's dtype (the builder's dtype_q), one KV head, a kv_lora_rank-wide
    # output, causal, no LSE (only DCP asks for it), no CP, and the builder's
    # fast_mode plan. arch is the current device's, as at launch.
    kv_dtype = dtypes.d_dtypes[atom_config.kv_cache_dtype]
    shape = get_mla_decode_shape_support(
        num_heads,
        max_seqlen_q,
        kv_dtype,
        kv_dtype,
        num_heads_k=1,
        v_head_dim=hf_config.kv_lora_rank,
        return_lse=False,
        causal=True,
        persistent=True,
        cp_world_size=1,
        page_size=envs.ATOM_MLA_PAGE_SIZE,
        fast_mode=True,
    )
    return num_heads if shape.native and shape.supported else _MLA_MIN_HEADS


def check_kv_shuffled_supported(
    atom_config,
    *,
    use_triton_mla: bool,
    is_sparse_mla: bool,
    dcp_world_size: int,
    mla_page_size: int,
) -> None:
    unsupported = []
    if not use_triton_mla and atom_config.speculative_config:
        unsupported.append("speculative decoding without ATOM_USE_TRITON_MLA")
    if is_sparse_mla:
        unsupported.append("sparse MLA")
    if dcp_world_size > 1:
        unsupported.append("DCP>1")
    if mla_page_size > 1:
        unsupported.append("ATOM_MLA_PAGE_SIZE>1")
    if atom_config.enable_tbo and (
        atom_config.enable_prefix_caching or atom_config.enable_chunked_prefill
    ):
        unsupported.append("TBO with prefix caching or chunked prefill")
    if unsupported:
        raise ValueError(
            "ATOM_MLA_KV_SHUFFLED does not support: " + ", ".join(unsupported)
        )


def check_sparse_mla_page_size(*, mla_page_size: int, is_sparse_mla: bool) -> None:
    # The indexer emits token slots; a paged kernel would read them as page ids.
    if is_sparse_mla and mla_page_size > 1:
        raise RuntimeError(
            "Sparse MLA requires ATOM_MLA_PAGE_SIZE=1: its top-k indices are "
            f"token slots, not pages (got {mla_page_size})."
        )


def mla_kernel_num_heads(num_heads: int, min_heads: int = _MLA_MIN_HEADS) -> int:
    """Round a query-head count using the layer's minimum width.

    ``min_heads`` is the layer's floor (``MLAAttention.min_query_heads``, from
    ``mla_dense_min_query_heads``): a count at or below it pads to it. Past it,
    the count pads to 16 and above 16 rounds up to a multiple of 16. With the
    12-head floor, 12 heads stay 12 and 13 to 16 pad to 16.

    This arithmetic does not establish support for the rounded width: DCP
    callers apply their route-specific dispatch queries and limits below.
    """
    if num_heads <= min_heads:
        return min_heads
    if num_heads <= _MLA_MIN_HEADS:
        return _MLA_MIN_HEADS
    return -(-num_heads // _MLA_MIN_HEADS) * _MLA_MIN_HEADS


# Widest gathered query aiter has any MLA decode dispatch for; past it
# mla_decode_fwd asserts rather than falling back to anything.
#
# On gfx950, persistent decode reaches every multiple of 16 up to that: fp8
# widths without a dedicated kernel (48, 80, 112) fold onto the 16-head one, which
# reinterprets head groups as extra sequence rows and rebuilds qo_indptr and the
# kv indptrs to match, so the round-robin mask survives it. A NON-persistent one
# does not -- aiter's fold is guarded on persistent mode -- so it stays on the
# width sets below, which only hold widths that have their own kernel.
_MLA_DCP_MAX_KERNEL_HEADS = 128


def mla_dcp_decode_query_len(atom_config) -> int:
    """The longest query a dense target layer's DCP decode takes: with
    speculative decode the verify pass, the drafted tokens plus the one they
    follow; 1 otherwise. ``mla_dcp_decode_query_lens`` gives every length the
    layer decodes, the set the layer and the metadata builders size the gathered
    width from; ``_layer_dcp_decode_query_lens`` gives it per layer.
    """
    spec_config = atom_config.speculative_config
    if spec_config is None:
        return 1
    return spec_config.num_speculative_tokens + 1


def mla_dcp_decode_query_lens(atom_config) -> tuple[int, ...]:
    """Every query length a dense causal layer's DCP decode runs at.

    Without speculative decode, 1. With k drafted tokens, the verify's k + 1 and
    1: the MTP draft steps after the first run one row per sequence on layers of
    the same kind (``deepseek_mtp`` builds ``DeepseekV2DecoderLayer``), on the
    target's persistent work plan (``prepare_mtp_decode``). Native MTP / Eagle,
    and DSpark without ``confidence_schedule``, verify all k drafted tokens on
    every step (``num_spec_step`` is k; DSpark's ``apply_q_bucket`` is a no-op
    without the schedule). Every length from 1 to k + 1 only where a decode batch
    also carries shorter verifies: under the vLLM plugin (requests verifying
    fewer drafted tokens) and with DSpark's ``confidence_schedule`` (its
    per-step q buckets). The layer and the metadata builders size the gathered
    width from this one set, so they agree on it.
    """
    verify = mla_dcp_decode_query_len(atom_config)
    if verify == 1:
        return (1,)
    # A stand-in config (unit tests) may carry no dspark: no schedule then.
    dspark = getattr(atom_config, "dspark", None)
    if is_plugin_mode() or getattr(dspark, "confidence_schedule", None):
        return tuple(range(1, verify + 1))
    return (1, verify)


def _layer_dcp_decode_query_lens(layer) -> tuple[int, ...]:
    """Every query length ``layer``'s DCP decode hands ``mla_decode_fwd``.

    Sparse / DSA layers decode, and run MTP verify, as per-token q_len=1 rows
    without round-robin KV. The DSpark draft's non-causal block runs at its
    block width T (``decode_query_len``) only. Every other layer runs
    ``mla_dcp_decode_query_lens``.
    """
    if layer.is_sparse_mla:
        return (1,)
    if not layer.causal_decode and layer.decode_query_len:
        return (layer.decode_query_len,)
    return mla_dcp_decode_query_lens(get_current_atom_config())


def _aiter_reasons(
    gathered: int,
    query_lens: tuple[int, ...],
    kv_cache_dtype: str,
    dcp_world_size: int,
    causal: bool,
) -> str:
    """aiter's own explanation, per query length, of the call it does not serve
    at ``gathered`` heads, for an error."""
    arch, parts = "?", []
    for q in sorted(set(query_lens)):
        support = mla_dcp_decode_shape_support(
            gathered, kv_cache_dtype, dcp_world_size, q, causal
        )
        arch = support.arch
        if support.reasons:
            parts.append(f"q={q}: " + "; ".join(support.reasons))
    return f"aiter on {arch}: {' | '.join(parts) or 'no reason given'}"


def _persistent_multi_token_num_heads(
    gathered: int,
    max_seqlen_q: int,
    kv_cache_dtype: str,
    dcp_world_size: int,
    causal: bool,
) -> int | None:
    """Width a persistent decode of more than one query row pads its gathered
    heads to: the head count aiter names for exactly this call (LSE, KV dtype,
    query length, causality and round-robin KV over the DCP group), or None
    when aiter names none.
    """
    dtype = mla_cache_dtype(kv_cache_dtype)
    return get_mla_decode_num_heads(
        gathered,
        max_seqlen_q,
        dtype,
        dtype,
        **mla_dcp_decode_call(dcp_world_size, max_seqlen_q, causal),
    )


def _persistent_width(
    gathered: int,
    query_lens: tuple[int, ...],
    kv_cache_dtype: str,
    dcp_world_size: int,
    causal: bool,
) -> int | None:
    """One width a persistent DCP decode can pad ``gathered`` heads to at every
    length in ``query_lens``, or None.

    One row only (no speculative decode): the gathered width as is, a dedicated
    kernel or a fold, where ``dcp_persistent_supported`` says it runs.

    Past one row, aiter names a width for each length
    (``_persistent_multi_token_num_heads``). Its widths need not nest, so the
    widest of them, then each wider kernel head count, is tried, and the first
    that runs at every length is taken: past one row where aiter names that
    width for itself, at one row where ``dcp_persistent_supported`` says so (the
    one-row route must also write the LSE the DCP merge reads).
    """
    lens = sorted(set(query_lens))
    if lens == [1]:
        if dcp_persistent_supported(gathered, kv_cache_dtype, dcp_world_size):
            return gathered
        return None
    named = {}
    for q in lens:
        if q > 1:
            width = _persistent_multi_token_num_heads(
                gathered, q, kv_cache_dtype, dcp_world_size, causal
            )
            if width is None:
                return None
            named[q] = width

    def runs(width: int, q: int) -> bool:
        if q == 1:
            return dcp_persistent_supported(width, kv_cache_dtype, dcp_world_size)
        return named[q] == width or width == _persistent_multi_token_num_heads(
            width, q, kv_cache_dtype, dcp_world_size, causal
        )

    widest = max(named.values())
    for width in (widest, *(w for w in MLA_DECODE_KERNEL_HEAD_COUNTS if w > widest)):
        if all(runs(width, q) for q in lens):
            return width
    return None


_MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT = (16, 32, 128)
_MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT_FP8 = (16, 128)
_MLA_DCP_SPARSE_PREFILL_WIDTHS = (16, 128)
_MLA_DCP_SPARSE_PREFILL_WIDTHS_PERSISTENT = (16, 32, 64, 128)

_dcp_kernel_width_warned = False
_dcp_sparse_prefill_width_warned = False


def mla_dcp_kernel_num_heads(
    num_heads: int,
    dcp_world_size: int,
    min_kernel_heads: int = _MLA_MIN_HEADS,
    *,
    kv_cache_dtype: str,
    persistent: bool,
    max_seqlen_q: int = 1,
    causal: bool = True,
    query_lens: tuple[int, ...] | None = None,
) -> int:
    """Width to gather the query heads to for a DCP decode.

    DCP decode all-gathers Q on the head dim before calling the kernel, so what
    gets dispatched on is ``num_heads * dcp_world_size``; a single rank's head
    count is never seen and is the wrong thing to round. A persistent decode
    takes that width as-is once it is a multiple of 16, dedicated kernel or
    fold; a non-persistent one has no fold to fall back on and must be padded
    onto a width that has its own kernel.

    ``kv_cache_dtype`` only selects the non-persistent set: gqa=64 is excluded
    for both dtypes there (fp8 aborts on it, bf16 silently miscomputes it), and
    fp8 lacks a gqa=32 kernel on top of that while bf16 does not.

    ``query_lens``: every query length this layer's decode runs at
    (``_layer_dcp_decode_query_lens``; ``(max_seqlen_q,)`` when omitted). Past
    one row, a persistent decode takes one width that runs at all of them
    (``_persistent_width``), on every arch. Whether there is one is
    ``mla_dcp_persistent_width``'s answer; asking for a persistent width where
    there is none is a caller error and raises.
    """
    gathered = mla_kernel_num_heads(max(num_heads * dcp_world_size, min_kernel_heads))
    query_lens = tuple(query_lens or (max_seqlen_q,))
    if persistent and max(query_lens) > 1:
        width = _persistent_width(
            gathered, query_lens, kv_cache_dtype, dcp_world_size, causal
        )
        if width is None:
            reasons = _aiter_reasons(
                gathered, query_lens, kv_cache_dtype, dcp_world_size, causal
            )
            raise ValueError(
                f"No persistent MLA decode takes {gathered} gathered query heads "
                f"at query lengths {query_lens} ({kv_cache_dtype} KV; {reasons}); "
                "mla_dcp_persistent_width is None for this call."
            )
        return width
    if persistent:
        if gathered <= _MLA_DCP_MAX_KERNEL_HEADS:
            return gathered
    else:
        widths = (
            _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT_FP8
            if kv_cache_dtype.startswith("fp8")
            else _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT
        )
        for width in widths:
            if width >= gathered:
                return width
    global _dcp_kernel_width_warned
    if not _dcp_kernel_width_warned:
        _dcp_kernel_width_warned = True
        logger.warning(
            f"DCP decode gathers {gathered} query heads, past the widest MLA "
            f"kernel aiter dispatches ({_MLA_DCP_MAX_KERNEL_HEADS}); it serves "
            "neither a kernel nor a fold that wide and will abort in "
            "mla_decode_fwd. Lower decode_context_parallel_size or raise tp."
        )
    return gathered


def mla_dcp_persistent_width(
    num_heads: int,
    dcp_world_size: int,
    min_kernel_heads: int = _MLA_MIN_HEADS,
    *,
    kv_cache_dtype: str,
    max_seqlen_q: int = 1,
    causal: bool = True,
    query_lens: tuple[int, ...] | None = None,
) -> int | None:
    """Gathered width a persistent DCP decode runs at, at every query length in
    ``query_lens`` (``(max_seqlen_q,)`` when omitted), or None when DCP is off
    or no width runs persistent at all of those calls (``_persistent_width``).
    None keeps the callers non-persistent, and a speculative verify is then
    refused where the layer pads its queries
    (``MLAAttention._configure_dcp_decode_head_padding``).
    """
    if dcp_world_size <= 1:
        return None
    return _persistent_width(
        mla_kernel_num_heads(max(num_heads * dcp_world_size, min_kernel_heads)),
        tuple(query_lens or (max_seqlen_q,)),
        kv_cache_dtype,
        dcp_world_size,
        causal,
    )


def mla_dcp_layers_persistent_width(
    layers,
    num_heads: int,
    dcp_world_size: int,
    min_kernel_heads: int = _MLA_MIN_HEADS,
    *,
    kv_cache_dtype: str,
) -> int | None:
    """Width a metadata builder plans the persistent DCP decode of ``layers``
    at: the calls the layers make, at the width they pad their queries to for
    them (``_configure_dcp_decode_head_padding``) -- the DSpark draft's
    non-causal block at its block width T, a dense layer at every query length
    it runs (``mla_dcp_decode_query_lens``, causal), sparse / DSA layers at 1.
    ``mla_dcp_persistent_width``'s answer. A builder without layers, or over
    layers whose calls differ, plans the target's.
    """
    calls = {
        (_layer_dcp_decode_query_lens(layer), layer.causal_decode) for layer in layers
    }
    if len(calls) == 1:
        query_lens, causal = calls.pop()
    else:
        if calls:
            logger.warning(
                "MLA metadata builder spans layers whose DCP decode calls differ "
                f"{sorted(calls)}; planning the target's."
            )
        query_lens = mla_dcp_decode_query_lens(get_current_atom_config())
        causal = True
    return mla_dcp_persistent_width(
        num_heads,
        dcp_world_size,
        min_kernel_heads,
        kv_cache_dtype=kv_cache_dtype,
        causal=causal,
        query_lens=query_lens,
    )


def mla_dcp_sparse_prefill_num_heads(
    num_heads: int,
    dcp_world_size: int,
    min_kernel_heads: int = _MLA_MIN_HEADS,
    *,
    persistent: bool = False,
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
) -> tuple[int, bool]:
    """Return the "q" prefill width and whether its plan is known native.

    A "q" prefill uses the group-wide query heads, gathered or already
    replicated: ``num_heads * dcp_world_size``, not the per-rank count. It needs
    its own kernel support query since decode's widths differ here.

    ``persistent`` must come from ``mla_dcp_sparse_prefill_is_persistent``,
    not decode's predicate. Unknown or folded support keeps the conservative
    padding; the layer rebuilds folded work metadata after selecting its keys.
    """
    gathered = max(num_heads * dcp_world_size, min_kernel_heads)
    if persistent:
        for candidate in range(
            mla_kernel_num_heads(gathered),
            _MLA_DCP_MAX_KERNEL_HEADS + 1,
            _MLA_MIN_HEADS,
        ):
            # Keep the established BF16 buckets, including the 128-head groups.
            if (
                dtype_kv == torch.bfloat16
                and candidate not in _MLA_DCP_SPARSE_PREFILL_WIDTHS_PERSISTENT
            ):
                continue
            support = get_mla_decode_shape_support(
                candidate,
                1,
                dtype_q,
                dtype_kv,
                persistent=True,
                return_lse=True,
                page_size=1,
            )
            if support.supported is True and support.native:
                return candidate, True
    widths = (
        _MLA_DCP_SPARSE_PREFILL_WIDTHS_PERSISTENT
        if persistent
        else _MLA_DCP_SPARSE_PREFILL_WIDTHS
    )
    for width in widths:
        if width >= gathered:
            return width, False
    global _dcp_sparse_prefill_width_warned
    if not _dcp_sparse_prefill_width_warned:
        _dcp_sparse_prefill_width_warned = True
        logger.warning(
            f"DCP sparse prefill gathers {gathered} query heads, past the widest "
            f"width measured correct for this path "
            f"({widths[-1]}); falling back to the rounded "
            "width, which is unverified here and has silently returned wrong "
            "results at other widths. Lower decode_context_parallel_size or "
            "raise tp."
        )
    return mla_kernel_num_heads(gathered), False


# The fused seg MLA kernels (fused_qk_rope_concat_and_cache_mla_seg +
# concat_and_cache_mla_seg + the gfx1250 mla_decode_fwd asm) share a single
# segmented KV cache layout (all tokens' nope packed first, then all tokens'
# pe) and a fixed page size hard-coded in the kernels.
_MLA_SEG_PAGE_SIZE = 64
# The gfx1250 decode asm consumes an fp8 Q whose per-head row stride is padded
# to 768 bytes (poc_kl pack_q_page1_padded layout). q_out is allocated with this
# padded last dim and sliced to the logical kv_lora_rank + qk_rope_head_dim
# columns; the padding tail is never read by the decode kernel.
_MLA_Q_OUT_PADDED_DIM = 768
# Dims the fused seg kernels are compiled against (KV_LORA / PE_DIM constexprs).
_MLA_SEG_KV_LORA_RANK = 512
_MLA_SEG_PE_DIM = 64

if False:
    try:
        from aiter.ops.triton.fused_gemm_a8w8_blockscale_split_cat import (
            fused_gemm_a8w8_blockscale_preshuffle_split_cat,
        )
        from aiter.ops.triton.fused_gemm_afp4wfp4_split_cat import (
            fused_gemm_afp4wfp4_preshuffle_split_cat,
        )
    except ImportError as e:
        logger.warning(f"Triton fused GEMM split_cat not available: {e}")
        fused_gemm_afp4wfp4_preshuffle_split_cat = None
        fused_gemm_a8w8_blockscale_preshuffle_split_cat = None
fused_gemm_afp4wfp4_preshuffle_split_cat = None
fused_gemm_a8w8_blockscale_preshuffle_split_cat = None


def qrep_tp_override(tp_size: int) -> dict:
    """Effective-TP kwargs for the query projection under QREP, or ``{}`` if off.

    QREP shards q_proj on ``tp/dcp`` so each rank materializes its whole DCP
    group's query head set and decode can skip the per-step AllGather Q.

    Lives here rather than in the model that builds the layer because
    ``MLAAttention`` owns the rest of that contract: the W_K DCP gather, the
    prefill row view, and the ``group=True`` decode path all assume q_proj was
    sharded this way. Keeping the producer next to its consumers is what makes
    the invariant visible.
    """
    if not get_current_atom_config().dcp_config.enable_query_replication:
        return {}
    dcp_size = get_dcp_world_size()
    assert (
        tp_size % dcp_size == 0
    ), f"QREP needs tp ({tp_size}) divisible by dcp ({dcp_size})"
    return {
        "override_tp_size": tp_size // dcp_size,
        "override_tp_rank": get_tensor_model_parallel_rank() // dcp_size,
    }


def is_rocm_aiter_fp4bmm_enabled() -> bool:
    return envs.ATOM_USE_TRITON_MXFP4_BMM


def _mla_absorb_bf16_enabled() -> bool:
    """Keep the MLA-absorb weights (W_K/W_V from kv_b_proj, the absorbed up-proj
    matrices) in BF16 instead of per-batched-tensor FP8. Mirrors sglang
    SGLANG_MLA_ABSORB_BF16 (PR #31604): on the tight MLPerf DeepSeek-R1 accuracy
    gate the low-precision absorb bmm is decisive, and BF16 recovers the margin.
    Default off (unchanged FP8 behavior)."""
    return envs.ATOM_MLA_ABSORB_BF16


def _maybe_view_mxfp4_weight_for_gather(
    kv_b_proj: nn.Module, weight: torch.Tensor
) -> torch.Tensor:
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_dtype is None or weight.dtype != torch.uint8:
        return weight

    layer_quant_config = getattr(kv_b_proj, "layer_quant_config", None)
    is_mxfp4 = getattr(kv_b_proj, "params_dtype", None) == dtypes.fp4x2 or (
        layer_quant_config is not None
        and getattr(layer_quant_config, "quant_dtype", None) == dtypes.fp4x2
    )
    if is_mxfp4:
        return weight.view(fp4_dtype)
    return weight


if is_rocm_aiter_fp4bmm_enabled():
    # from aiter.ops.triton.batched_gemm_afp4wfp4_pre_quant import  batched_gemm_afp4wfp4_pre_quant
    from aiter.ops.triton.batched_gemm_a16wfp4 import batched_gemm_a16wfp4

    from atom.model_ops.utils import quark_post_load_weights


# Optional flydsl backend for `_kv_b_proj_gather`, gated by
# ATOM_USE_FLYDSL_GATHER_KV_B_PROJ.
try:
    from aiter.ops.flydsl import (
        gather_kv_b_proj_flydsl,
        gather_kv_b_proj_flydsl_fp8_supported,
        gather_kv_b_proj_flydsl_supported,
    )

    _FLYDSL_GATHER_AVAILABLE = True
except Exception:  # noqa: BLE001 -- optional kernel; absence is the whole answer
    _FLYDSL_GATHER_AVAILABLE = False

# Optional FP8 prefill backend, gated by ATOM_USE_FLYDSL_FP8_PREFILL_ATTN.
try:
    from aiter.ops.flydsl import (
        flydsl_flash_attn_fp8_func,
        flydsl_flash_attn_fp8_supported,
    )

    _FLYDSL_FP8_MHA_AVAILABLE = True
except Exception:  # noqa: BLE001 -- optional kernel; absence is the whole answer
    _FLYDSL_FP8_MHA_AVAILABLE = False

# The gfx1250 counterpart: the a8w8 FMHA. Builds whose entry takes no Q/K/V
# descales cannot serve prequantized inputs, so they count as unavailable.
try:
    from aiter.ops.flydsl.kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
        flash_attn_a8w8_m32x8_supported,
        flash_attn_varlen_a8w8_m32x8,
    )

    _FLYDSL_FP8_MHA_GFX1250_AVAILABLE = (
        "q_descale" in inspect.signature(flash_attn_varlen_a8w8_m32x8).parameters
    )
    # Builds whose varlen entry can merge into a running (O, LSE) as it stores.
    _FLYDSL_FP8_MHA_GFX1250_CARRY = (
        _FLYDSL_FP8_MHA_GFX1250_AVAILABLE
        and "carry_state" in inspect.signature(flash_attn_varlen_a8w8_m32x8).parameters
    )
except Exception:  # noqa: BLE001 -- optional kernel; absence is the whole answer
    _FLYDSL_FP8_MHA_GFX1250_AVAILABLE = False
    _FLYDSL_FP8_MHA_GFX1250_CARRY = False

# Chunked-context prefill merges inside the FMHA when the kernel can
# (`_chunk_carry_ok`); ATOM_MLA_CHUNK_CARRY=0 keeps merge_attn_states.
_MLA_CHUNK_CARRY = bool(envs.ATOM_MLA_CHUNK_CARRY)


def _chunk_carry_ok(layer, q_fp8, new_out, new_lse) -> bool:
    """Whether the context chunks can merge into (new_out, new_lse) inside
    the FMHA: the gfx1250 FP8 FlyDSL backend with a ``carry_state`` build,
    and the new tokens' result in the layout that kernel writes."""
    return bool(
        _MLA_CHUNK_CARRY
        and _FLYDSL_FP8_MHA_GFX1250_CARRY
        and layer._fp8_mha_ok
        and layer._fp8_mha_backend == "flydsl_gfx1250"
        and q_fp8 is not None
        and new_lse is not None
        and new_out.dtype == torch.bfloat16
        and new_out.is_contiguous()
        and new_lse.dtype == torch.float32
        and new_lse.is_contiguous()
    )


def _flydsl_fp8_mha_gfx1250_supported(
    num_heads: int, num_kv_heads: int, head_dim: int, head_dim_v: int
) -> bool:
    # The predicate reads only shapes and dtypes, so meta tensors stand in for Q/K/V.
    def probe(heads: int, dim: int) -> torch.Tensor:
        return torch.empty((1, heads, dim), dtype=torch.float8_e4m3fn, device="meta")

    return flash_attn_a8w8_m32x8_supported(
        "varlen",
        probe(num_heads, head_dim),
        probe(num_kv_heads, head_dim),
        probe(num_kv_heads, head_dim_v),
    )


# gfx1250 ASM FP8 FMHA (D192x128, per-tensor Q/K/V descales), gated by
# ATOM_USE_ASM_FP8_PREFILL_ATTN.
try:
    from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported
    from aiter.ops.mha import fmha_fwd_fp8_varlen_asm

    _ASM_FP8_MHA_AVAILABLE = True
except Exception:  # noqa: BLE001 -- optional kernel; absence is the whole answer
    _ASM_FP8_MHA_AVAILABLE = False


def _asm_fp8_mha_supported(
    num_heads: int, num_kv_heads: int, head_dim: int, head_dim_v: int
) -> bool:
    return (
        head_dim == 192
        and head_dim_v == 128
        and num_kv_heads > 0
        and num_heads % num_kv_heads == 0
        and is_gfx1250_asm_supported()
    )


# MLA Specific Arguments
@dataclass
class MLAModules:
    """Modules used in MLA."""

    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    qk_head_dim: int
    v_head_dim: int
    rotary_emb: torch.nn.Module
    q_proj: torch.nn.Module | None
    kv_b_proj: torch.nn.Module
    o_proj: torch.nn.Module
    indexer: torch.nn.Module | None
    # Model-level sparse flag. A v3.2 / GLM-5.2 model runs sparse MLA on ALL its
    # layers. GLM-5.2 IndexShare "shared" layers carry no indexer module yet must
    # still run sparse attention (reusing the prior "full" layer's top-k), so
    # sparsity must be derived from the model, not from whether this layer owns
    # an indexer. Defaults keep non-sparse models unchanged.
    # True when `qk_rope_head_dim` lanes exist only as ZERO PADDING, i.e. a NoPE
    # model widened so the latent/cache side matches what the MLA kernels
    # hard-code (576). The padded lanes contribute `sum(0*0) == 0` to every QK
    # dot product, so prefill may -- and must -- drop them: `qk_nope_head_dim`
    # is already 256 for GLM-5.3 and CK's flash-attention caps head_dim at 256,
    # so a padded 320-wide query is refused outright.
    rope_is_zero_pad: bool = False
    is_sparse: bool = False
    topk_tokens: int | None = None


class _MLAOutputShape(Protocol):
    o_proj: nn.Module
    num_heads: int
    v_head_dim: int


def _mla_output_width(impl: _MLAOutputShape, hidden_size: int) -> int:
    if isinstance(getattr(impl, "o_proj", None), nn.Identity):
        return impl.num_heads * impl.v_head_dim
    return hidden_size


@eager_region()
def _mla_prefill_core(
    prefill_q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    q8: torch.Tensor | None,
    k8: torch.Tensor | None,
    v8: torch.Tensor | None,
    fp8_scales: tuple[torch.Tensor, ...] | None,
    layer_name: str,
) -> torch.Tensor:
    """The eager break of `MLAAttention.forward_prefill_split`: the KV-cache
    write and the attention, on every row of the bucket. A pad row belongs to
    no request: the KV write skips its slot (-1), no request's attention
    reads it (it lies past every request's `cu_seqlens`), and its output rows
    are don't-care."""
    impl = (
        get_current_atom_config()
        .compilation_config.static_forward_context[layer_name]
        .impl
    )
    return impl._prefill_attend(
        prefill_q, k_new, v_new, k_nope, k_rope, q8, k8, v8, fp8_scales
    )


def supports_dpa_persistent_mode(
    atom_config,
    *,
    kv_cache_dtype: str,
    num_heads: int,
    num_kv_heads: int,
) -> bool:
    """Whether this model supports the persistent-mode exception under DPA.

    AITER's FP8 Q/FP8 KV GQA64 kernel is available only in persistent mode.
    Keep this gate exact so other DPA models retain the existing non-persistent
    policy and all MLA variants continue to use the common 576-wide KV layout.

    Takes no ``MLAModules``, so the metadata builder, which has no layer, can
    call it through ``mla_dense_min_query_heads``.
    """
    # Force-enabled for now: persistent mode is turned on for all MLA models
    # under DPA. Re-introduce the per-model gate here if a model regresses.
    return True


def should_use_persistent_mode(
    *,
    dp_size: int,
    dpa_persistent_supported: bool,
    page_size: int,
    dcp_world_size: int,
    dcp_persistent_supported: bool,
) -> bool:
    """Apply the common persistent-mode policy and required exceptions."""
    return (
        (dp_size <= 1 or dpa_persistent_supported)
        and page_size <= 1
        and (dcp_world_size <= 1 or dcp_persistent_supported)
    )


def mla_decode_is_persistent(
    *,
    dpa_persistent_supported: bool,
    dcp_world_size: int,
    dcp_persistent_supported: bool,
) -> bool:
    """Whether an MLA layer's asm decode runs aiter's persistent kernel over
    the metadata builder's work plan, at this DP size and ATOM_MLA_PAGE_SIZE.

    The one predicate ``MLAAttention.decode_is_persistent`` and
    ``mla_dense_min_query_heads`` share. It does not look at the Triton or
    shuffled-KV decode: ``_forward_decode`` branches to those before it asks.
    """
    return should_use_persistent_mode(
        dp_size=get_dp_group().world_size,
        dpa_persistent_supported=dpa_persistent_supported,
        page_size=envs.ATOM_MLA_PAGE_SIZE,
        dcp_world_size=dcp_world_size,
        dcp_persistent_supported=dcp_persistent_supported,
    )


class MLAAttention(nn.Module):
    # (heads, padded heads, floor) already logged, so each decode width logs once.
    _decode_widths_logged: ClassVar[set[tuple[int, int, int]]] = set()
    # Decode q writer (`mla_fused.q_out_writer`), chosen at init; None: default.
    _decode_q_writer = None
    # DCP prefix-gather prefetch (ATOM_DCP_PREFILL_KV_AG_OVERLAP): the layer numbers
    # that gather a cached prefix, and the one in-flight prefetch
    # (attn_metadata, layer_num, {chunk: DcpAllGatherHandle}) its predecessor started.
    _dcp_layers: ClassVar[set[int]] = set()
    _dcp_prefetched: ClassVar[tuple | None] = None

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
        layer_num: int = 0,
        mla_modules: MLAModules = None,
        dtype: torch.dtype = torch.bfloat16,
        **kwargs,
    ) -> None:
        super().__init__()
        self.use_asm_fp8_prefill_attn, self.use_flydsl_fp8_prefill_attn = (
            self._fp8_prefill_attn_flags()
        )
        self._fp8_mha_ok: bool | None = None
        self._fp8_mha_backend: str | None = None
        # Prefill K by `cat_prefill_k` on gfx1250 layers; elsewhere each site keeps
        # main's expression (`torch.cat`, or two copies at the vLLM plugin sites).
        self._prefill_k_cat_arch = kernel_arch()
        # Set by a model whose prefill token graph records up to the attention
        # core (`records_prefill_split`).
        self.split_prefill_recording = False
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = "fp8" if kv_cache_dtype.startswith("fp8") else "auto"
        self.dtype = dtype

        # The model's floor (`mla_dense_min_query_heads`), which the metadata
        # builder plans the work for, unless the caller passes its own (a
        # DSpark draft, which plans its own work).
        self.min_query_heads = kwargs.get("min_query_heads")
        if self.min_query_heads is None:
            self.min_query_heads = mla_dense_min_query_heads(
                get_current_atom_config(), num_heads, get_dcp_world_size()
            )
        # False for the DSpark draft, whose block pass decodes non-causally.
        self.causal_decode = kwargs.get("causal_decode", True)
        # Query rows of that non-causal block pass (the draft's block width T);
        # 0 for layers whose decode is the target's verify.
        self.decode_query_len = kwargs.get("decode_query_len", 0)
        # Pad to the floor, and past it to a multiple of 16: 24 heads (K3 at
        # tp4) pad to 32.
        self.padded_num_heads = mla_kernel_num_heads(num_heads, self.min_query_heads)
        # Heads past num_heads are dead lanes: the MLA kernels compute them and
        # `_restore_query_heads` throws them away. They are zeros rather than
        # repeats of the real heads because zeros are what a producer can write
        # once, up front -- under `_fused_q_head_pad` the fused q writer fills a
        # slice of an already-zeroed padded buffer, which a repeat could not do
        # (no producer kernel writes a head twice).
        self.head_pad = self.padded_num_heads - num_heads
        decode_width = (num_heads, self.padded_num_heads, self.min_query_heads)
        if decode_width not in MLAAttention._decode_widths_logged:
            MLAAttention._decode_widths_logged.add(decode_width)
            logger.info(
                f"MLA decode query heads: {num_heads} -> {self.padded_num_heads} "
                f"(floor {self.min_query_heads})"
            )

        self.q_lora_rank = mla_modules.q_lora_rank
        self.kv_lora_rank = mla_modules.kv_lora_rank
        self.qk_nope_head_dim = mla_modules.qk_nope_head_dim
        self.qk_rope_head_dim = mla_modules.qk_rope_head_dim
        self.qk_head_dim = mla_modules.qk_head_dim
        self.v_head_dim = mla_modules.v_head_dim
        self.rope_is_zero_pad = mla_modules.rope_is_zero_pad
        self.rotary_emb = mla_modules.rotary_emb
        self.q_proj = mla_modules.q_proj
        self.o_proj = mla_modules.o_proj
        self.kv_b_proj = mla_modules.kv_b_proj
        # The cached-prefix gather and the Triton split-cat read kv_b_proj's scale
        # directly, so the loader keeps it e8m0-shuffled.
        self.kv_b_proj.needs_e8m0_shuffled_scale = True
        self.kv_cache = torch.tensor([])
        self.one_scale = torch.tensor(1.0, dtype=torch.float32)
        self._k_scale = self.one_scale
        self._q_scale = self.one_scale
        # A device copy for write_context_kv_latent's fused store, which reads
        # the scale from a Triton pointer. The scales above are host tensors --
        # the aiter store kernels take them as host scalars -- and a host
        # pointer is not addressable from the GPU. Made here so the fused path
        # neither allocates nor synchronizes on the per-step path.
        self._k_scale_device = self._k_scale.to(
            torch.cuda.current_device(), non_blocking=True
        )
        atom_config = get_current_atom_config()
        self._dpa_persistent_supported = supports_dpa_persistent_mode(
            atom_config,
            kv_cache_dtype=self.kv_cache_dtype,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
        )
        # Derive sparsity from the model-level flag, not from whether THIS layer
        # owns an indexer: GLM-5.2 IndexShare "shared" layers have indexer=None
        # but must still run sparse MLA, reusing the prior "full" layer's top-k.
        # (`mla_modules.is_sparse` defaults False, so non-sparse models and the
        # `indexer is not None` fallback keep their previous behavior.)
        self.is_sparse_mla = mla_modules.is_sparse or (mla_modules.indexer is not None)
        # A layer that runs its own top-k produces a new layer-local DCP compact
        # indptr. A layer that skips it (IndexShare "shared", or a DeepSeek
        # index_topk_freq skip, which still holds its indexer module) reuses
        # both the prior layer's indices and the work plan rebuilt from them.
        self.owns_sparse_indexer = mla_modules.indexer is not None and not (
            skips_index_topk(atom_config.hf_config, layer_num)
        )
        # Bound by the metadata builder when owners may split a small BF16
        # sparse prefill into head groups; see SparsePrefillHeadGroups.
        self.sparse_prefill_head_groups = None
        self.topk_tokens = (
            mla_modules.indexer.topk_tokens
            if mla_modules.indexer is not None
            else mla_modules.topk_tokens
        )
        # Bound one sparse row for BF16 rebuilds and small-prefill head groups.
        # Pooled indexers publish their wider physical row capacity, including
        # the incomplete pool tail; ordinary indexers are bounded by top-k.
        self._sparse_prefill_kv_granularity = (
            triton.next_power_of_2(
                getattr(mla_modules.indexer, "topk_out_width", self.topk_tokens)
            )
            if self.topk_tokens is not None
            else 16
        )
        # Not read by this layer (its forward reads `sparse_kv_indices`): the
        # metadata builder rebinds it to the shared `_sparse_kv_indices_gpu`,
        # where a mono layer writes its selection
        # (`glm52.mono.contract.shared_sparse_buffer`).
        self.sparse_kv_indices_buffer = (
            mla_modules.indexer.sparse_kv_indices_buffer
            if mla_modules.indexer is not None
            else None
        )
        self.layer_num = layer_num
        # When the triton MLA backend is selected we keep the original
        # interleaved KV cache layout (concat_and_cache_mla /
        # fused_qk_rope_concat_and_cache_mla) and an unpadded 576-wide q_out;
        # only the gfx1250 asm decode path needs the segmented layout + 768 pad.
        self.use_triton_mla = bool(envs.ATOM_USE_TRITON_MLA)
        self.kv_cache_block_size = atom_config.kv_cache_block_size
        # On the non-triton (aiter) path, ATOM_MLA_PAGE_SIZE selects the KV cache
        # layout: >1 uses the segmented (paged) seg kernels + padded q_out, while
        # ==1 falls back to the original interleaved per-token (page_size=1)
        # kernels with an unpadded 576-wide q_out. The triton path never uses seg.
        self.use_seg_mla = (not self.use_triton_mla) and envs.ATOM_MLA_PAGE_SIZE > 1
        # Shuffled KV cache; the decode kernel follows use_triton_mla.
        self.kv_shuffled = bool(envs.ATOM_MLA_KV_SHUFFLED)
        self._decode_q_writer = select_decode_q_writer(self)
        self.use_flydsl_gather_kv_b_proj = bool(envs.ATOM_USE_FLYDSL_GATHER_KV_B_PROJ)
        # Resolved on the first gather, when the weights and cache exist; see
        # `_kv_b_proj_gather`. None = not asked yet.
        self._flydsl_gather_ok: bool | None = None
        self._flydsl_gather_fp8_ok: bool | None = None
        # Not only under seg: sparse prefill passes this page size with the
        # Triton MLA decode too.
        check_sparse_mla_page_size(
            mla_page_size=envs.ATOM_MLA_PAGE_SIZE, is_sparse_mla=self.is_sparse_mla
        )
        if self.use_seg_mla:
            if envs.ATOM_MLA_PAGE_SIZE != _MLA_SEG_PAGE_SIZE:
                raise RuntimeError(
                    f"Segmented MLA requires ATOM_MLA_PAGE_SIZE={_MLA_SEG_PAGE_SIZE} "
                    f"(got {envs.ATOM_MLA_PAGE_SIZE})."
                )
            if get_current_atom_config().kv_cache_block_size != _MLA_SEG_PAGE_SIZE:
                raise RuntimeError(
                    f"Segmented MLA requires kv_cache_block_size={_MLA_SEG_PAGE_SIZE} "
                    f"(got {get_current_atom_config().kv_cache_block_size})."
                )
            if (
                concat_and_cache_mla_seg is None
                or fused_qk_rope_concat_and_cache_mla_seg is None
            ):
                raise RuntimeError(
                    "ATOM_MLA_PAGE_SIZE > 1 requires the segmented MLA kernels "
                    "(concat_and_cache_mla_seg / fused_qk_rope_concat_and_cache_mla_seg), "
                    "which are not available in the installed aiter build. Upgrade "
                    "aiter or set ATOM_MLA_PAGE_SIZE=1."
                )

        # Context-row KV fusion (write_context_kv_latent). Resolved once here,
        # like use_seg_mla above, so a drafter pays no env/attr lookup per layer
        # per step. The seg and shuffled-KV layouts are excluded rather than
        # supported: their store kernels own byte layouts the fused kernel does
        # not reproduce, and guessing at them is worse than the per-op path.
        # RoPE must be the plain single-position kind covering exactly the pe
        # lane, with the half-width (reuse_freqs_front_part) cos/sin cache
        # get_rope builds -- anything else (M-RoPE, partial rotary, full-width
        # freqs) indexes the cache differently.
        rope = self.rotary_emb
        self._ctx_kv_fusion_enabled = (
            envs.ATOM_DSPARK_FUSED_CTX_KV
            and not self.use_seg_mla
            and not self.kv_shuffled
            and rope is not None
            and getattr(rope, "rotary_dim", None) == self.qk_rope_head_dim
            and getattr(rope, "mrope_section", None) is None
            and getattr(rope, "cos_cache", None) is not None
            and rope.cos_cache.shape[-1] == self.qk_rope_head_dim // 2
        )

        # Decode context parallel (DCP): KV cache is sharded across TP ranks, so
        # decode attention runs locally then combines via all-gather LSE +
        # reduce-scatter. Disabled (world_size==1) unless -dcp is set.
        self.dcp_world_size = get_dcp_world_size()
        if self.kv_shuffled:
            check_kv_shuffled_supported(
                atom_config,
                use_triton_mla=self.use_triton_mla,
                is_sparse_mla=self.is_sparse_mla,
                dcp_world_size=self.dcp_world_size,
                mla_page_size=envs.ATOM_MLA_PAGE_SIZE,
            )
        if self.dcp_world_size > 1:
            from atom.model_ops.dcp_ops import CPTritonContext

            self.dcp_group = get_dcp_group()
            self.dcp_rank = get_dcp_rank()
            self._cp_triton_ctx = CPTritonContext()
            MLAAttention._dcp_layers.add(layer_num)
        else:
            self.dcp_group = None
            self.dcp_rank = 0
            self._cp_triton_ctx = None

        # DCP Query Replication (QREP): q_proj is sharded on effective TP =
        # tp/dcp so decode can skip the per-step AllGather Q; W_K is gathered
        # to match, at load. Gate on actual q_proj width (qrep_enabled_for_layer),
        # not just the config flag, so a model that never wired
        # qrep_tp_override (see _QREP_UNWIRED_MODELS) falls back safely
        # instead of misreading a narrow q as the wide QREP layout.
        self.qrep_num_heads = self.num_heads * self.dcp_world_size
        wants_qrep = (
            self.dcp_world_size > 1
            and get_current_atom_config().dcp_config.enable_query_replication
        )
        self.qrep_enabled = qrep_enabled_for_layer(
            wants_qrep, self.q_proj, self.qrep_num_heads, self.qk_head_dim
        )
        self.dcp_prefill_qrep = envs.ATOM_DCP_PREFILL_QREP
        # Keyed on type(self), not the MLAAttention base class: subclasses
        # (SGLangATOMGLM52MLAAttention, the vLLM plugin's AttentionForVllmMLA)
        # would otherwise share one base-class flag/set and mask each other.
        log_cls = type(self)
        if (
            wants_qrep
            and self.qrep_enabled
            and not getattr(log_cls, "_qrep_enabled_logged", False)
        ):
            log_cls._qrep_enabled_logged = True
            logger.info(
                "dcp_config.enable_query_replication is on and active "
                "(q_proj built with qrep_tp_override)."
            )
        # Dedup key is per layer_num, not a single once-flag: otherwise one
        # layer's fallback would permanently mask a later, different layer's
        # fallback (a real regression) from ever being logged.
        qrep_fallback_logged_layers = getattr(
            log_cls, "_qrep_fallback_logged_layers", frozenset()
        )
        if (
            wants_qrep
            and not self.qrep_enabled
            and self.layer_num not in qrep_fallback_logged_layers
        ):
            log_cls._qrep_fallback_logged_layers = qrep_fallback_logged_layers | {
                self.layer_num
            }
            # qrep_enabled_for_layer only returns the AND, not which operand
            # failed; re-derive it here (construction-time, so the extra
            # call costs nothing) so the message names the actual cause
            # instead of always blaming q_proj's width.
            if q_proj_is_qrep_widened(
                self.q_proj, self.qrep_num_heads, self.qk_head_dim
            ):
                reason = "q_proj's quant type cannot be row-sliced by _local_q_proj"
            else:
                # Not just "never called qrep_tp_override": also covers a
                # wrapper that hides .weight from us while its inner linear
                # really was overridden (see q_proj_is_qrep_widened's "Known
                # residual gap" docstring note) -- don't name a specific
                # cause we can't actually distinguish here.
                reason = (
                    "q_proj is not QREP-widened (no qrep_tp_override, or its "
                    "width does not match the DCP-group head set)"
                )
            logger.warning(
                "dcp_config.enable_query_replication is on, but layer %d's "
                "%s -- falling back to AllGather Q for it.",
                self.layer_num,
                reason,
            )
        if self.qrep_enabled:
            assert self.qrep_num_heads >= _MLA_MIN_HEADS, (
                "DCP query replication requires the DCP-group head set "
                f"(num_heads*dcp={self.qrep_num_heads}) >= {_MLA_MIN_HEADS}."
            )
        # Project-before-merge (PBM): apply W_V before the merge, so it
        # exchanges v_head_dim per head instead of kv_lora_rank. Legal because
        # the merge is a per-(token, head) scalar weighting plus a cross-rank
        # sum and W_V is per-head linear -- they commute. fp4 is excluded: its
        # W_V scale is block structured, so gather-then-requantize breaks.
        self.pbm_enabled = (
            self.dcp_world_size > 1
            and get_current_atom_config().dcp_config.enable_project_before_merge
            and not is_rocm_aiter_fp4bmm_enabled()
        )
        # Which collective pattern the output merge uses; see _dcp_merge.
        self.dcp_comm_backend = get_current_atom_config().dcp_config.comm_backend
        assert self.dcp_comm_backend != "auto", "Config resolves comm_backend"
        # Collective, once per (DCP group, heads, head dim): every DCP rank
        # builds the same MLA layers in the same order, as for the weights.
        if self.dcp_world_size > 1 and self.dcp_comm_backend == "mailbox":
            self._prepare_dcp_mailbox()

        # Row view of q_proj used by prefill; see _local_q_proj. Initialized here
        # rather than in process_weights_after_loading so it exists no matter
        # which quantization branch that method takes.
        self._qrep_local_proj = None
        self._qrep_local_src = None

        self.dcp_prefill_merge_bf16_ok = dcp_prefill_merge_bf16_ok()
        # Every sparse DCP shape is per-token q_len=1 rows -- one per sequence
        # in decode, one per query token in sparse prefill and MTP verify.
        # Plugin DCP reconfigures its group after construction.
        self.sparse_dcp_metadata_rebuild = (
            self.is_sparse_mla and self.dcp_world_size > 1
        )

        self._configure_dcp_decode_head_padding(self.dcp_world_size)
        # Read from the same predicate the width/rebuild decision came from,
        # not a hand-rolled restatement of it -- see mla_dcp_decode_is_persistent.
        if mla_dcp_decode_is_persistent(
            True,
            self.dcp_world_size,
            self.dcp_persistent_supported,
            sparse_metadata_rebuild=self.sparse_dcp_metadata_rebuild,
        ) and not getattr(log_cls, "_sparse_dcp_persistent_logged", False):
            log_cls._sparse_dcp_persistent_logged = True
            logger.info(
                "Sparse DCP persistent attention enabled: rebuilding metadata "
                "after each full indexer layer (kernel heads=%d).",
                self.dcp_kernel_num_heads,
            )

        # Fold the query-head pad into the fused q write instead of paying a
        # separate pad kernel per layer: allocate q_out at the padded width and
        # hand the writer the real-head slice, which it fills through the
        # runtime q_out strides it already takes. Restricted to the plain aiter
        # write -- the seg and shuffled-KV kernels own byte layouts this has not
        # been checked against, and under DCP q_out is all-gathered on the head
        # dim, so the pad must go on after the gather, not before it.
        self._fused_q_head_pad = (
            self.head_pad > 0
            and self.dcp_world_size <= 1
            and not self.use_seg_mla
            and not self.kv_shuffled
        )

    def _configure_dcp_decode_head_padding(self, dcp_world_size: int) -> None:
        """Configure the kernel width used after DCP gathers query heads.

        The vLLM plugin initializes its process groups independently from the
        native ATOM config, so it calls this again with vLLM's DCP size.
        """
        # Sparse / DSA layers decode and verify as q_len=1 rows, so the
        # round-robin refusal below never reaches them; speculative decode + DCP
        # on them is validated on gfx950 only, so refuse it elsewhere.
        if (
            self.is_sparse_mla
            and dcp_world_size > 1
            and get_gfx() != "gfx950"
            and get_current_atom_config().speculative_config is not None
        ):
            raise ValueError(
                "Speculative decode + DCP on sparse / DSA MLA layers is validated "
                f"on gfx950 only (got {get_gfx()}). Disable DCP or speculative "
                "decode."
            )
        # Whether aiter runs this layer's DCP decode persistent, at one width
        # the persistent path gathers to for every call this layer makes: a
        # dense layer under speculative decode decodes the verify, the one-row
        # draft steps and any shorter verifies on the same width.
        query_lens = _layer_dcp_decode_query_lens(self)
        max_seqlen_q = max(query_lens)
        self.dcp_persistent_supported = (
            mla_dcp_persistent_width(
                self.num_heads,
                dcp_world_size,
                self.min_query_heads,
                kv_cache_dtype=self.kv_cache_dtype,
                causal=self.causal_decode,
                query_lens=query_lens,
            )
            is not None
        )
        # A speculative verify (q > 1) over the round-robin KV shard needs the
        # persistent kernel, which masks on GLOBAL positions; the
        # non-persistent fallback masks on local order: wrong output, no error.
        if (
            dcp_world_size > 1
            and max_seqlen_q > 1
            and self.causal_decode
            and not mla_dcp_decode_is_persistent(
                False, dcp_world_size, self.dcp_persistent_supported
            )
        ):
            gathered = mla_kernel_num_heads(
                max(self.num_heads * dcp_world_size, self.min_query_heads)
            )
            reasons = _aiter_reasons(
                gathered, query_lens, self.kv_cache_dtype, dcp_world_size, True
            )
            raise ValueError(
                "Speculative decode + DCP needs the persistent round-robin MLA "
                f"decode for {gathered} gathered query heads at every query length "
                f"the layer decodes {query_lens} ({self.kv_cache_dtype} KV; "
                f"{reasons}) and ATOM_MLA_PAGE_SIZE <= 1 (got "
                f"{envs.ATOM_MLA_PAGE_SIZE}). Disable DCP or speculative decode."
            )
        # DCP decode all-gathers Q on the head dim, so the width reaching
        # mla_decode_fwd is the gathered num_heads * dcp rounded up to a
        # dispatchable one. The pad sits entirely inside _forward_decode: it goes
        # on after the gather and comes off before the cross-rank combine, so it
        # never costs collective traffic.
        self.dcp_kernel_num_heads = self.num_heads
        self.dcp_head_pad = 0
        if dcp_world_size > 1:
            self.dcp_kernel_num_heads = mla_dcp_kernel_num_heads(
                self.num_heads,
                dcp_world_size,
                self.min_query_heads,
                kv_cache_dtype=self.kv_cache_dtype,
                persistent=mla_dcp_decode_is_persistent(
                    self.is_sparse_mla,
                    dcp_world_size,
                    self.dcp_persistent_supported,
                    sparse_metadata_rebuild=getattr(
                        self, "sparse_dcp_metadata_rebuild", False
                    ),
                ),
                max_seqlen_q=max_seqlen_q,
                causal=self.causal_decode,
                query_lens=query_lens,
            )
            self.dcp_head_pad = (
                self.dcp_kernel_num_heads - self.num_heads * dcp_world_size
            )

        # A "q" sparse prefill gathers query heads too, and needs its own width
        # (mla_dcp_sparse_prefill_num_heads), sized here so the vllm plugin's
        # re-init picks both up. Uses its own persistence predicate so it
        # can't silently borrow decode's answer if the two ever diverge.
        self.dcp_sparse_prefill_persistent = False
        self.dcp_sparse_prefill_num_heads = self.num_heads
        self.dcp_sparse_prefill_nonps = False
        self.dcp_sparse_prefill_plan_native = False
        if dcp_world_size > 1 and self.is_sparse_mla:
            dtype = mla_cache_dtype(self.kv_cache_dtype)
            self.dcp_sparse_prefill_persistent = mla_dcp_sparse_prefill_is_persistent(
                dcp_world_size,
                self.dcp_persistent_supported,
                # getattr: the vllm plugin re-runs this with its own DCP size
                # before/after the flag is set, same as decode's use below.
                sparse_metadata_rebuild=getattr(
                    self, "sparse_dcp_metadata_rebuild", False
                ),
            )
            self.dcp_sparse_prefill_num_heads, native = (
                mla_dcp_sparse_prefill_num_heads(
                    self.num_heads,
                    dcp_world_size,
                    self.min_query_heads,
                    persistent=self.dcp_sparse_prefill_persistent,
                    dtype_q=dtype,
                    dtype_kv=dtype,
                )
            )
            self.dcp_sparse_prefill_nonps = mla_dcp_sparse_prefill_uses_nonps(
                dcp_world_size,
                self.num_heads * dcp_world_size,
                self.kv_cache_dtype.startswith("fp8"),
                get_current_atom_config().max_num_batched_tokens,
            )
            (
                self.dcp_sparse_prefill_persistent,
                self.dcp_sparse_prefill_num_heads,
            ) = mla_dcp_sparse_prefill_mode(
                self.dcp_sparse_prefill_nonps,
                self.dcp_sparse_prefill_persistent,
                self.dcp_sparse_prefill_num_heads,
            )
            self.dcp_sparse_prefill_plan_native = (
                self.dcp_sparse_prefill_persistent and native
            )

    def _pad_sparse_prefill_query_heads(self, q: torch.Tensor) -> torch.Tensor:
        """Head padding for a DCP sparse prefill.

        q arrives already gathered across the DCP group, so it is that width --
        not the per-rank one -- that has to reach a dispatchable kernel, and the
        widths this call site computes correctly are not the decode ones.

        Zero pad, never ``repeat_interleave``: duplicating heads is exactly how
        the old per-rank padding put dcp2 on width 32 and dcp4 on 64, both of
        which return silently wrong results here.
        """
        pad = self.dcp_sparse_prefill_num_heads - q.shape[1]
        if pad > 0:
            return torch.nn.functional.pad(q, (0, 0, 0, pad))
        return q

    def _restore_sparse_prefill_query_heads(
        self, x: torch.Tensor, num_heads: int
    ) -> torch.Tensor:
        """Undo `_pad_sparse_prefill_query_heads` on an output or per-head LSE."""
        if x.shape[1] == num_heads:
            return x
        # Keep the `.contiguous()`. Returning the strided view instead was
        # measured and does not help: output stays bit-identical, but
        # aten::copy_ over the prefill is unchanged (59,717 -> 59,793 us across
        # 154 -> 152 launches). The copy is not removed, only moved -- the PBM
        # leg's reshape/bmm materialises it instead. Removing it for real means
        # teaching that bmm to take a strided input, which is an aiter change.
        return x[:, :num_heads, ...].contiguous()

    def _pad_decode_query_heads(self, q: torch.Tensor) -> torch.Tensor:
        """Head padding for the decode kernel. Under DCP q arrives already
        gathered across the DCP group, so it is that width -- not the per-rank
        one -- that has to reach a dispatchable kernel."""
        if self.dcp_world_size > 1:
            if self.dcp_head_pad > 0:
                return torch.nn.functional.pad(q, (0, 0, 0, self.dcp_head_pad))
            return q
        return self._pad_query_heads(q)

    def _restore_decode_query_heads(
        self, x: torch.Tensor, num_heads: int
    ) -> torch.Tensor:
        """Undo `_pad_decode_query_heads` on an output or per-head LSE."""
        if self.dcp_world_size > 1:
            if self.dcp_head_pad > 0:
                return x[:, :num_heads, ...].contiguous()
            return x
        return self._restore_query_heads(x, num_heads)

    def _pad_query_heads(self, q: torch.Tensor) -> torch.Tensor:
        if self.head_pad > 0:
            return torch.nn.functional.pad(q, (0, 0, 0, self.head_pad))
        return q

    def _drop_rope_pad(self, *tensors):
        """Slice the zero rope-pad lanes off q/k before flash-attention.

        A NoPE model widened to `kv_lora_rank + 64` for the MLA kernels also
        widens the per-head q/k to `qk_nope_head_dim + 64`. For GLM-5.3 that is
        320, and CK's flash-attention caps head_dim at 256. The trailing lanes
        are identically zero, so dropping them is exact. Applied at EVERY
        flash_attn_varlen_func site: prefill has several variants (plain,
        cached-single-pass, chunked context/suffix) and fixing only the one that
        a short-prompt smoke test happens to reach leaves the others to fail
        later, under chunked prefill, as a head-dim error.

        The slice is deliberately NOT made contiguous. On q and on the gathered
        workspace K it leaves ``stride(-2) == qk_nope_head_dim + pad`` against
        ``size(-1) == qk_nope_head_dim``, and flash-attention takes it as is.
        On gfx1250, K from kv_b_proj is already the split view (row pitch
        ``qk_nope_head_dim + v_head_dim``, like V), and the slice is a no-op on
        it; other arches slice the concatenated K like q.
        Measured on gfx950 rather than assumed: against a ``.contiguous()``
        copy of the same slice the output is bit-identical (max abs diff 0.0),
        so the kernel takes its row pitch from the stride and not from
        ``size(-1)``, and the call is ~1.5% slower at 4096 tokens -- far
        cheaper than materializing K per chunk per layer.

        Also idempotent, which is what makes the two sites that rebind
        ``prefill_q`` inside a loop correct.
        """
        if not self.rope_is_zero_pad:
            return tensors if len(tensors) > 1 else tensors[0]
        out = tuple(t[..., : self.qk_nope_head_dim] for t in tensors)
        return out if len(out) > 1 else out[0]

    @staticmethod
    def _fp8_prefill_attn_flags() -> tuple[bool, bool]:
        """The (ASM, FlyDSL) FP8 prefill attention flags. They are exclusive:
        with both set, ASM is used and the FlyDSL flag is ignored."""
        asm = bool(envs.ATOM_USE_ASM_FP8_PREFILL_ATTN)
        flydsl = bool(envs.ATOM_USE_FLYDSL_FP8_PREFILL_ATTN)
        if asm and flydsl:
            if not getattr(MLAAttention, "_fp8_prefill_both_flags_logged", False):
                MLAAttention._fp8_prefill_both_flags_logged = True
                logger.warning(
                    "ATOM_USE_ASM_FP8_PREFILL_ATTN=1 and "
                    "ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1 are both set; set only one. "
                    "Using ASM FP8 prefill attention and ignoring "
                    "ATOM_USE_FLYDSL_FP8_PREFILL_ATTN."
                )
            flydsl = False
        return asm, flydsl

    def _check_fp8_prefill_mha(self, q: torch.Tensor) -> None:
        """Resolve the selected FP8 kernel's support before any FP8 preparation.

        ATOM_USE_ASM_FP8_PREFILL_ATTN selects the ASM kernel (gfx1250
        D192x128), ATOM_USE_FLYDSL_FP8_PREFILL_ATTN the FlyDSL one (gfx1250
        a8w8, or gfx950); a layer the selected kernel cannot serve uses BF16.
        Like `_flydsl_gather_ok`, this is cached per layer: projected Q's
        device, dtype and head layout do not change with sequence lengths.
        Choosing BF16 here also prevents cached gather from overwriting BF16
        workspaces with FP8, so the fallback retains the original Q/K/V.
        """
        if self._fp8_mha_ok is not None:
            return
        if not (self.use_asm_fp8_prefill_attn or self.use_flydsl_fp8_prefill_attn):
            self._fp8_mha_ok = False
            return
        head_dim = self.qk_nope_head_dim if self.rope_is_zero_pad else q.shape[-1]
        if self.use_asm_fp8_prefill_attn:
            kernel, backend = "ASM", "asm"
            supported = (
                _asm_fp8_mha_supported
                if _ASM_FP8_MHA_AVAILABLE and get_gfx_runtime() == "gfx1250"
                else None
            )
        elif _FLYDSL_FP8_MHA_GFX1250_AVAILABLE and get_gfx_runtime() == "gfx1250":
            kernel, backend = "FlyDSL", "flydsl_gfx1250"
            supported = _flydsl_fp8_mha_gfx1250_supported
        else:
            kernel, backend = "FlyDSL", "flydsl_gfx950"
            supported = (
                functools_partial(flydsl_flash_attn_fp8_supported, q.device)
                if _FLYDSL_FP8_MHA_AVAILABLE
                else None
            )
        self._fp8_mha_ok = (
            supported is not None
            and q.dtype == torch.bfloat16
            # Cached FP8 gather currently retains the synthetic RoPE padding.
            # Until that tuple is trimmed too, NoPE models use the BF16 path.
            and not self.rope_is_zero_pad
            and supported(q.shape[-2], self.num_heads, head_dim, self.v_head_dim)
        )
        self._fp8_mha_backend = backend if self._fp8_mha_ok else None
        if not self._fp8_mha_ok and not getattr(
            MLAAttention, "_fp8_prefill_fallback_logged", False
        ):
            MLAAttention._fp8_prefill_fallback_logged = True
            logger.warning(
                "ATOM_USE_%s_FP8_PREFILL_ATTN=1 requested, but %s FP8 prefill "
                "attention is unavailable or unsupported for device=%s, dtype=%s, "
                "heads=%d, qk_dim=%d, v_dim=%d. Falling back to BF16 attention.",
                kernel.upper(),
                kernel,
                q.device,
                q.dtype,
                q.shape[-2],
                head_dim,
                self.v_head_dim,
            )

    def _prepare_prefill_k(self, k_nope, k_rope):
        """Keep K split for FP8 quantization; materialize it for BF16 attention.

        Other arches concatenate K as on main. On gfx1250 with a zero rope pad,
        K is the kv_b_proj split view itself (row pitch ``qk_nope_head_dim +
        v_head_dim``, like V); `_drop_rope_pad` is then a no-op on it.
        """
        if self._fp8_mha_ok:
            return k_nope, None if self.rope_is_zero_pad else k_rope
        if not self._prefill_k_cat_arch:
            return (
                torch.cat((k_nope, k_rope.expand((*k_nope.shape[:-1], -1))), dim=-1),
                None,
            )
        if self.rope_is_zero_pad:
            return k_nope, None
        return cat_prefill_k(k_nope, k_rope), None

    def _flash_attn_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        min_seqlen_q: int,
        dropout_p: float,
        causal: bool,
        return_lse: bool = False,
        q_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_fp8: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None,
        k_rope: torch.Tensor | None = None,
        carry_into: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Dispatch MLA prefill to the FP8 backend or AITER varlen attention.

        ``carry_into=(out, lse)`` (gfx1250 FlyDSL backend with ``carry_state``
        only, see `_chunk_carry_ok`): ``out`` / ``lse`` hold these queries'
        attention over other keys, and the kernel merges this call's keys into
        them in place; returns ``(out, lse)``.

        Every FP8 backend uses bottom-right causal masking and returns
        natural-log FP32 LSE in [heads, total_q] layout. Unsupported device/model configurations
        select BF16 before quantization. Per-call validation and kernel
        execution failures still propagate; there is no retry after launch.

        ``q_fp8`` reuses ``(q8, q_descale)`` across cached chunks. ``kv_fp8``
        supplies ``(k8, v8, k_descale, v_descale)`` from FP8 gather and skips
        K/V quantization. These outputs can alias the BF16 workspaces.
        ``k_rope`` supplies the separate RoPE columns when K has not been
        concatenated yet; the fused QKV quantizer joins them directly in FP8.
        """
        if self._fp8_mha_ok:
            # The direct AITER FP8 APIs have no dropout argument.
            if dropout_p != 0.0:
                raise ValueError("FP8 prefill attention requires dropout_p=0")
            if q_fp8 is None and kv_fp8 is None:
                q8, k8, v8, qs, ks, vs, _, _ = fused_qkv_per_tensor_quant(
                    q, k, v, k_rope=k_rope
                )
                q_fp8 = (q8, qs)
                kv_fp8 = (k8, v8, ks, vs)
            q8, q_descale = q_fp8 or quant_fp8_per_tensor(q)
            if kv_fp8 is None:
                # Gather workspaces are contiguous; normalize other views once.
                k8, v8, k_descale, v_descale = fused_kv_per_tensor_quant(
                    k.contiguous(), v.contiguous()
                )
            else:
                k8, v8, k_descale, v_descale = kv_fp8
            # Empty per-sequence cached chunks require the FMHA kernel's
            # masked-row handling: zero output and -inf LSE for the merge.
            if self._fp8_mha_backend == "asm":
                out, lse = fmha_fwd_fp8_varlen_asm(
                    q8,
                    k8,
                    v8,
                    q_descale,
                    k_descale,
                    v_descale,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    softmax_scale=self.scale,
                    is_causal=causal,
                    return_lse=return_lse,
                )
                if not return_lse:
                    return out
                # The kernel writes LSE as [total_q, heads, 1].
                return out, lse.squeeze(-1).transpose(0, 1).contiguous()
            if self._fp8_mha_backend == "flydsl_gfx1250":
                carry = {}
                if carry_into is not None:
                    carry = {
                        "out": carry_into[0],
                        "lse": carry_into[1],
                        "carry_state": True,
                    }
                return flash_attn_varlen_a8w8_m32x8(
                    q8,
                    k8,
                    v8,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    softmax_scale=self.scale,
                    causal=causal,
                    return_lse=return_lse,
                    q_descale=q_descale,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    **carry,
                )
            if carry_into is not None:
                raise ValueError("carry_into needs the gfx1250 FlyDSL FP8 backend")
            return flydsl_flash_attn_fp8_func(
                q8,
                k8,
                v8,
                softmax_scale=self.scale,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_k,
                cross_seqlen=True,
                causal=causal,
                return_lse=return_lse,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                # Use the current stream for copies and launch, including graph capture.
                stream=None,
            )

        if kv_fp8 is not None:
            raise ValueError("FP8 K/V require a supported FP8 prefill backend")
        return flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            min_seqlen_q=min_seqlen_q,
            dropout_p=dropout_p,
            softmax_scale=self.scale,
            causal=causal,
            return_lse=return_lse,
        )

    def _restore_query_heads(
        self, output: torch.Tensor, num_heads: int | None = None
    ) -> torch.Tensor:
        """Drop the dead pad lanes off an MLA output or per-head LSE, whichever
        width the kernel was run at (the layer's pad, or a prefill kernel's).

        Returns a view, not a copy: the only consumer is the v-up bmm, which
        takes its operand strides at runtime and reads the real heads in place.
        Materialising them instead costs a full-output copy per layer.
        """
        return output[:, : (num_heads or self.num_heads), ...]

    def _seg_kv_cache_view(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """Reshape the KV cache buffer into the page-level flat seg layout
        ``[num_blocks, page_size*(kv_lora_rank + qk_rope_head_dim)]`` that the
        seg write kernels expect (they derive page_size from ``stride(0)``).

        The cache is allocated token-major as ``[num_blocks*page_size, ..., entry]``
        (so ``kv_cache.shape[0]`` is the total slot count, not the block count).
        A plain view groups every ``page_size`` consecutive token slots into one
        block, i.e. slot = block*page_size + offset, which matches slot_mapping
        and the page-level view used on the decode side
        (``kv_buffer.view(-1, page_size, 1, entry)``). Using
        ``kv_cache.view(kv_cache.shape[0], -1)`` here is WRONG: it keeps the
        token-level stride (entry), so the kernel derives page_size=1 and writes
        an interleaved layout that the page_size=64 decode then misreads."""
        page_size = get_current_atom_config().kv_cache_block_size
        entry = self.kv_lora_rank + self.qk_rope_head_dim
        return kv_cache.view(-1, page_size * entry)

    def process_weights_after_loading(self):
        if is_rocm_aiter_fp4bmm_enabled():
            kv_b_proj_weight = get_and_maybe_dequant_weights(self.kv_b_proj)
            self.W_K, self.W_K_scale, W_V, self.W_V_scale = quark_post_load_weights(
                self, kv_b_proj_weight, "mxfp4"
            )
            self.W_V = W_V.contiguous().transpose(1, 2)

            self.W_K = self.W_K.transpose(-2, -1).contiguous()
            self.W_K_scale = self.W_K_scale.transpose(-2, -1).contiguous()
            self.W_V = self.W_V.transpose(-2, -1).contiguous()
            self.W_V_scale = self.W_V_scale.transpose(-2, -1).contiguous()
        else:  # is_rocm_aiter_fp8bmm_enabled()
            kv_b_proj_weight = get_and_maybe_dequant_weights(self.kv_b_proj).T
            assert kv_b_proj_weight.shape == (
                self.kv_lora_rank,
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            ), (
                f"{kv_b_proj_weight.shape=}, "
                f"{self.kv_lora_rank=}, "
                f"{self.num_heads=}, "
                f"{self.qk_nope_head_dim=}, "
                f"{self.v_head_dim=}"
            )
            kv_b_proj_weight = kv_b_proj_weight.view(
                self.kv_lora_rank,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            )
            W_UK, W_UV = kv_b_proj_weight.split(
                [self.qk_nope_head_dim, self.v_head_dim], dim=-1
            )
            W_K = W_UK.transpose(0, 1)  # 16 512 128
            W_V = W_UV.permute(1, 2, 0)  # 16 128 512
            absorb_bf16 = _mla_absorb_bf16_enabled()
            if absorb_bf16:
                # BF16 absorb: keep the up-proj matrices in BF16 and skip the
                # per-batched-tensor FP8 quant; the bmm sites run AITER's Triton
                # batched_gemm_bf16. A None scale is the BF16 marker the bmm
                # paths branch on.
                self.W_K, self.W_K_scale = W_K.contiguous(), None
                self.W_V, self.W_V_scale = W_V.contiguous(), None
            else:
                self.W_K, self.W_K_scale = dynamic_per_batched_tensor_quant(
                    W_K, dtype=dtypes.fp8
                )
                self.W_V, self.W_V_scale = dynamic_per_batched_tensor_quant(
                    W_V, dtype=dtypes.fp8
                )
            if self.qrep_enabled:
                # Gather bf16 and quantize once: gathering fp8 would need the
                # per-rank scalar scales stitched together. Head order already
                # matches the effective-TP q_proj shard. self.W_K stays for prefill.
                W_K_qrep = self.dcp_group.all_gather(W_K.contiguous(), dim=0)
                if absorb_bf16:
                    self.W_K_qrep, self.W_K_qrep_scale = W_K_qrep.contiguous(), None
                else:
                    self.W_K_qrep, self.W_K_qrep_scale = (
                        dynamic_per_batched_tensor_quant(W_K_qrep, dtype=dtypes.fp8)
                    )
            if self.pbm_enabled:
                # PBM projects the head-gathered output, i.e. before the merge
                # would have cut it back to this rank's heads -- so W_V must too.
                W_V_dcp = self.dcp_group.all_gather(W_V.contiguous(), dim=0)
                if absorb_bf16:
                    self.W_V_dcp, self.W_V_dcp_scale = W_V_dcp.contiguous(), None
                else:
                    self.W_V_dcp, self.W_V_dcp_scale = dynamic_per_batched_tensor_quant(
                        W_V_dcp, dtype=dtypes.fp8
                    )
        self._configure_dcp_prefill_routes()

    def _configure_dcp_prefill_routes(self):
        """Bind fixed projection/absorb choices after weights and scales exist."""
        # Keep the existing prefill shape restrictions with AITER's NoPE writer.
        self._absorb_q_pack_enabled = (
            not is_rocm_aiter_fp4bmm_enabled()
            and self.qrep_enabled
            and self.W_K_qrep_scale is None
            and self.dtype == torch.bfloat16
            and self.W_K_qrep.dtype == torch.bfloat16
            and not self.kv_shuffled
            and _runs_on_gfx950()
            and self.qk_nope_head_dim == triton.next_power_of_2(self.qk_nope_head_dim)
            and self.qk_nope_head_dim <= 256
            and self.kv_lora_rank % 64 == 0
        )
        head_major = (
            self.pbm_enabled
            and self.W_V_dcp_scale is None
            and self.dcp_comm_backend in ("a2a", "mailbox")
            and (
                not self.dcp_prefill_merge_bf16_ok
                or self._dcp_fused_quant_dtype() is None
            )
        )
        self._dcp_prefill_merge_out = (
            self._dcp_project_merge_out_prefill
            if head_major
            else self._dcp_project_merge_out
        )

    def _dcp_project_merge_out_prefill(
        self, o, lse, merge_in_fp32=False, owned_counts=None
    ):
        """Keep short BF16 projections on the one-collective packed tail."""
        merge_out = (
            self._dcp_project_merge_out
            if o.shape[0] <= _DCP_BF16_PACKED_TAIL_MAX_ROWS
            else self._dcp_project_merge_out_head_major
        )
        return merge_out(o, lse, merge_in_fp32=merge_in_fp32, owned_counts=owned_counts)

    @mark_trace(prefix="dcp_project_merge_out_head_major", torch_compile=False)
    def _dcp_project_merge_out_head_major(
        self,
        o,
        lse,
        merge_in_fp32=False,
        owned_counts=None,
    ):
        """BF16 PBM prefill: project directly into each destination's head storage."""
        from atom.model_ops.dcp_ops import cp_lse_a2a_head_major

        x = o.reshape(-1, o.shape[1], self.kv_lora_rank).transpose(0, 1)
        projected = torch.empty(
            (x.shape[0], x.shape[1], self.W_V_dcp.shape[1]),
            dtype=torch.bfloat16,
            device=x.device,
        )
        _aiter_triton_bf16_bmm(x, self.W_V_dcp, YQ=projected)
        merged = cp_lse_a2a_head_major(
            projected.float() if merge_in_fp32 else projected,
            lse,
            self.dcp_group,
            owned_counts=owned_counts,
        )
        if merge_in_fp32:
            merged = merged.to(projected.dtype)
        return self.o_proj(merged.reshape(-1, self.num_heads * self.v_head_dim))

    def _local_q_proj(self):
        """This rank's rows of the QREP-widened q_proj, built on first use.

        Dense prefill, sparse prefill without ATOM_DCP_PREFILL_QREP and a "kv"
        sparse prefill step need only their own heads, and slicing the OUTPUT
        still pays for the whole group's GEMM -- so it projects through a
        zero-copy row view of the weight. Decode keeps the full q_proj; that
        is what lets it skip the AllGather Q. See
        ``ColumnParallelLinear.make_row_view``.
        """
        w = self.q_proj.weight.data
        if self._qrep_local_src is not w:
            rows = self.num_heads * self.qk_head_dim
            self._qrep_local_proj = self.q_proj.make_row_view(
                self.dcp_rank * rows, rows
            )
            self._qrep_local_src = w
        return self._qrep_local_proj

    def _prepare_dcp_mailbox(self):
        """Map the mailbox merge's peer buffer while every rank builds the same
        layer (collective, and before the KV cache is sized). Plugin mode never
        gets here: Config resolves it to all-to-all."""
        from atom.model_ops.dcp_ops import dcp_mailbox_max_tokens, prepare_dcp_mailbox

        if not prepare_dcp_mailbox(
            self.dcp_group,
            self.num_heads,
            self.v_head_dim if self.pbm_enabled else self.kv_lora_rank,
            dcp_mailbox_max_tokens(get_current_atom_config()),
        ):  # prepare_dcp_mailbox logged why, once
            self.dcp_comm_backend = "a2a"

    def _dcp_merge(
        self, o, lse, ctx=None, owned_counts=None, quant_dtype=None, decode=False
    ):
        """Bind this layer's DCP group and backend to ``dcp_ops.dcp_lse_merge``.
        The mailbox backend serves decode only; prefill merges with a2a."""
        from atom.model_ops.dcp_ops import dcp_lse_merge

        backend = self.dcp_comm_backend
        if backend == "mailbox" and not decode:
            backend = "a2a"
        return dcp_lse_merge(
            o,
            lse,
            self.dcp_group,
            backend,
            ctx=ctx,
            owned_counts=owned_counts,
            quant_dtype=quant_dtype,
        )

    def _dcp_fused_quant_dtype(self):
        """o_proj's activation dtype if the combine may emit it, else None.

        The combine can only absorb the quant when o_proj reads its output
        directly (PBM) and wants exactly a per-token FP8 activation. The
        mailbox combine emits bf16 even then (``(rows, None)``); the a2a
        combine it falls back to quantizes. A static
        input_scale is not a per-token scale, and the block schemes need a scale
        per channel GROUP with a layout choice; all of those keep the standalone
        quant kernel they have today.
        """
        if not self.pbm_enabled:
            return None
        if self.dcp_comm_backend not in ("a2a", "mailbox"):
            return None
        op = getattr(self, "o_proj", None)
        qt = getattr(op, "quant_type", None)
        # QuantType is compared by .value throughout ATOM: the enum can be
        # re-imported under a different module identity, breaking `is`/`==`.
        if qt is None or getattr(qt, "value", None) != QuantType.per_Token.value:
            return None
        # Same set the sibling predicate in attention_residual.py accepts, and
        # the layer's own spelling is what comes back: `dtypes.fp8` is e4m3fn
        # here but e4m3fnuz on MI300, so matching one identity would skip the
        # fusion for the other, and returning the constant rather than what the
        # layer holds would quantize to the wrong FP8 format.
        params_dtype = getattr(op, "params_dtype", None)
        if params_dtype not in (dtypes.fp8, torch.float8_e4m3fn):
            return None
        if getattr(op, "input_scale", None) is not None:
            return None
        return params_dtype

    @mark_trace(prefix="dcp_project_merge_out", torch_compile=False)
    def _dcp_project_merge_out(
        self, o, lse, ctx=None, merge_in_fp32=False, owned_counts=None, decode=False
    ):
        """Shared tail of both DCP paths: PBM projection, merge, o_proj.

        With PBM the V up-projection runs on the whole group's head set BEFORE
        the merge, so o_proj then takes an already-projected tensor. Without it
        the merge carries the latent and ``_v_up_proj_and_o_proj`` does both.
        """
        if self.pbm_enabled:
            o = self._v_up_proj(
                o, self.W_V_dcp, self.W_V_dcp_scale, num_heads=o.shape[1]
            )
        # Only PBM hands the merge output straight to o_proj, so it is the only
        # path whose activation quant the combine can absorb. The fp32 merge is
        # a prefill-accuracy path and keeps its bf16 store.
        fused_quant = None if merge_in_fp32 else self._dcp_fused_quant_dtype()
        if merge_in_fp32:
            dtype = o.dtype
            o = self._dcp_merge(o.float(), lse, ctx=ctx, owned_counts=owned_counts).to(
                dtype
            )
        else:
            o = self._dcp_merge(
                o,
                lse,
                ctx=ctx,
                owned_counts=owned_counts,
                quant_dtype=fused_quant,
                decode=decode,
            )
        if fused_quant is not None:
            o, o_scale = o
            if o_scale is not None:
                return self.o_proj(
                    o.reshape(-1, self.num_heads * self.v_head_dim), o_scale
                )
            # Single-rank DCP, or the mailbox combine: the rows came back
            # unquantized and o_proj quantizes them as it always has.
        if self.pbm_enabled:
            return self.o_proj(o.reshape(-1, self.num_heads * self.v_head_dim))
        return self._v_up_proj_and_o_proj(o)

    @mark_trace(prefix="dcp_sparse_prefill", torch_compile=False)
    def _dcp_sparse_prefill(self, q_out, kv_cache, attn_metadata, use_qrep=False):
        """Sparse prefill under DCP. The "q" transport: each rank holds a
        disjoint slice of the global top-k, so its partial output must be
        merged like decode's. The "kv" one (a step whose metadata carries
        ``dcp_sparse_prefill_kv``) is `_dcp_sparse_prefill_kv`.

        Merge dtype is platform-dependent -- on gfx942 the bf16 ReduceScatter
        sum costs ~3.5pp, on gfx950 it is free even at ctx~32k with fp8 KV.
        See ``dcp_prefill_merge_bf16_ok``.

        QREP skips the gather, as in ``_dcp_decode``: q_out already carries the
        group's heads, in the same order the gather concatenates them. Without
        it the prefill gather fuses rank-to-token reordering with head
        padding, so attention receives its dispatch width directly.
        """
        # Join the indexer exchange before attention reads sparse_kv_indices,
        # dcp_sparse_kv_indptr and dcp_owned_counts. This also precedes the query
        # gather when QREP is off.
        if attn_metadata.index_exchange_done is not None:
            attn_metadata.index_exchange_done.wait()
            attn_metadata.index_exchange_done = None
        if attn_metadata.dcp_sparse_prefill_kv is not None:
            # forward() turns QREP off for a "kv" step: its plan is per-rank heads.
            assert not use_qrep, "a DCP kv prefill got the group's query heads"
            return self._dcp_sparse_prefill_kv(q_out, kv_cache, attn_metadata)
        if not use_qrep:
            q_out = dcp_all_gather_prefill_query_heads(
                self.dcp_group, q_out, self.dcp_sparse_prefill_num_heads
            )
        o, lse = self._forward_prefill_mla(
            q_out,
            kv_cache,
            attn_metadata,
            return_lse=True,
            q_prepadded=not use_qrep,
        )
        return self._dcp_prefill_merge_out(
            o,
            lse,
            merge_in_fp32=not self.dcp_prefill_merge_bf16_ok,
            owned_counts=attn_metadata.dcp_owned_counts[: q_out.shape[0]],
        )

    def _hold_dcp_sparse_prefill_scratch(self, num_tokens, device):
        """Dummy prefill: allocate, and free, what a "kv" sparse prefill adds
        in this layer, so the memory profile that sizes the KV cache counts it;
        the dummy run skips the attention itself."""
        from atom.model_ops.dcp_ops import (
            dcp_sparse_prefill_kv_blocker,
            dcp_sparse_prefill_kv_max_tokens_env,
            dcp_sparse_prefill_kv_profile_rows,
            dcp_sparse_prefill_kv_scratch_bytes,
            dcp_sparse_prefill_mode_env,
        )

        page = max(1, envs.ATOM_MLA_PAGE_SIZE)
        mode = dcp_sparse_prefill_mode_env()
        if (
            mode == "q"
            or dcp_sparse_prefill_kv_blocker(self.kv_cache_dtype, page) is not None
        ):
            return
        config = get_current_atom_config()
        # A real step takes up to the batch budget, more than a short dummy
        # prefill, and the gathered rows and the per-token scratch grow with it.
        num_tokens = max(num_tokens, config.max_num_batched_tokens)
        kv_rows = dcp_sparse_prefill_kv_profile_rows(
            mode,
            num_tokens,
            self.num_heads,
            config.max_num_seqs,
            config.kv_cache_block_size,
            self.dcp_world_size,
            dcp_sparse_prefill_kv_max_tokens_env(),
        )
        nbytes = dcp_sparse_prefill_kv_scratch_bytes(
            num_tokens,
            self.num_heads,
            self.padded_num_heads,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            1,  # fp8 KV, which the blocker requires
            self.dcp_world_size,
            kv_rows,
        )
        torch.empty(nbytes, dtype=torch.uint8, device=device)

    @mark_trace(prefix="dcp_sparse_prefill_kv", torch_compile=False)
    def _dcp_sparse_prefill_kv(self, q_out, kv_cache, attn_metadata):
        """Sparse prefill under DCP, "kv" transport: gather the step's KV rows
        from the group and attend this rank's own heads over the whole top-k
        (the indexer wrote it as rows of the gathered KV). No LSE, no merge:
        the output is what the dcp=1 prefill computes for these heads."""
        kv = dcp_gather_sparse_prefill_kv(
            self.dcp_group, kv_cache, attn_metadata.dcp_sparse_prefill_kv
        )
        return self._forward_prefill_mla(q_out, kv, attn_metadata, dcp_kv=True)

    @mark_trace(prefix="dcp_decode", torch_compile=False)
    def _dcp_decode(
        self, q_out, kv_cache, attn_metadata, use_qrep, q_prepadded=False, back=None
    ):
        """Decode under DCP: gather the group's query heads, decode locally with
        LSE, then merge the partials across ranks.

        ``back``: ``(o, lse) -> attention output`` in place of
        ``_dcp_project_merge_out`` (the Kimi-K3 mono MLA back half,
        ``mla_back_gfx1250``): the decode's partials as that would take them.

        QREP skips the gather -- q_out already carries the full group head set
        from the replicated q_proj + W_K_qrep. Only real heads cross the wire;
        the pad the kernel width needs lives inside ``_forward_decode``, unless
        ``q_prepadded`` (QREP only): q_out's producer wrote it at the kernel
        width, its pad heads zero.
        """
        from atom.model_ops.dcp_ops import dcp_all_gather_query_heads

        if not use_qrep:
            assert not q_prepadded, "a padded q_out is the whole group's (QREP)"
            q_out = dcp_all_gather_query_heads(self.dcp_group, q_out)
        o, lse = self._forward_decode(
            q_out, kv_cache, attn_metadata, return_lse=True, q_prepadded=q_prepadded
        )
        if back is not None:
            return back(o, lse)
        owned_counts = (
            attn_metadata.dcp_owned_counts[: q_out.shape[0]]
            if self.is_sparse_mla and attn_metadata.dcp_owned_counts is not None
            else None
        )
        return self._dcp_project_merge_out(
            o,
            lse,
            ctx=self._cp_triton_ctx,
            owned_counts=owned_counts,
            decode=True,
        )

    def _v_up_proj(self, x, W_V=None, W_V_scale=None, num_heads=None):
        """V up-projection only: ``[B, N, kv_lora_rank] -> [B, N, v_head_dim]``.

        Split out so DCP decode can run it BEFORE the merge (project-before-
        merge). Weight and head count are arguments because that path projects
        the whole group with ``W_V_dcp``; every other caller uses ``self.W_V``.
        """
        W_V = self.W_V if W_V is None else W_V
        W_V_scale = self.W_V_scale if W_V_scale is None else W_V_scale
        num_heads = self.num_heads if num_heads is None else num_heads
        # Convert from (B, N, L) to (N, B, L). reshape, not view: the PBM caller
        # passes the raw decode output, which is not guaranteed contiguous the
        # way the post-ReduceScatter tensor is.
        x = x.reshape(-1, num_heads, self.kv_lora_rank).transpose(0, 1)
        # All V-up GEMMs write into the same contiguous (B, N, V) output.
        output = torch.empty(
            x.shape[1],
            x.shape[0],
            W_V.shape[1],
            device=x.device,
            dtype=torch.bfloat16,
        )
        if is_rocm_aiter_fp4bmm_enabled():
            batched_gemm_a16wfp4(
                x,
                W_V,
                W_V_scale,
                y=output,
                transpose_bm=True,
                prequant=True,
                y_scale=None,
            )
        elif W_V_scale is None:
            # BF16 absorb via Triton batched GEMM (gfx1250-safe; torch.bmm's
            # hipBLASLt bf16 batched path memory-faults). batched_gemm_bf16 does
            # X @ W^T with W (B,N,K): x (N,B,L) @ W_V (N,V,L)^T -> (N,B,V),
            # stored through output strides into a contiguous (B,N,V) buffer so
            # the (B, N*V) view o_proj takes needs no transpose copy.
            _aiter_triton_bf16_bmm(x, W_V, YQ=output.transpose(0, 1))
        else:
            _aiter_triton_fp8_bmm(
                x, W_V, W_V_scale, group_size=128, YQ=output, transpose_bm=True
            )
        return output

    @mark_trace(prefix="v_up_proj_and_o_proj", torch_compile=False)
    def _v_up_proj_and_o_proj(self, x):
        x = self._v_up_proj(x)
        # Convert from (B, N, V) to (B, N * V)
        return self.o_proj(x.reshape(-1, self.num_heads * self.v_head_dim))

    def _absorb_into_q_out(self, kv_cache, dtype_q):
        return (
            self._absorb_q_pack_enabled
            and dtype_q == dtypes.fp8
            and kv_cache.numel() > 0
        )

    @mark_trace(prefix="q_proj_and_k_up_proj", torch_compile=False)
    def _q_proj_and_k_up_proj(
        self, x, x_scale=None, group=False, k_up_proj=True, q_nope_out=None
    ):
        # q_nope_out: optional (B, N, L) destination (BF16-absorb path only),
        # e.g. the q_nope slice of the fused-rope q_out; the GEMM stores into
        # it in its dtype and it is returned as the K-up result.
        # QREP: q_proj emits the full DCP-group head set. group=True (decode)
        # keeps them all and uses W_K_qrep, so the caller skips the AllGather Q;
        # group=False (prefill / non-QREP) takes only this rank's heads.
        # k_up_proj=False returns q_nope un-absorbed, (B, N, P), for a caller
        # that absorbs it into q_out itself.
        if self.qrep_enabled and not group:
            # Row-view weight: computes only this rank's heads, so the redundant
            # group-wide GEMM never happens (the old code projected all group
            # heads and then dropped 7/8 of the result).
            q = self._local_q_proj()(x, x_scale).view(
                -1, self.num_heads, self.qk_head_dim
            )
        else:
            n_heads_out = self.qrep_num_heads if self.qrep_enabled else self.num_heads
            q = self.q_proj(x, x_scale).view(-1, n_heads_out, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if not k_up_proj:
            return q_nope, q_pe

        # Convert from (B, N, P) to (N, B, P)
        q_nope = q_nope.transpose(0, 1)

        if self.qrep_enabled and group:
            W_K, W_K_scale = self.W_K_qrep, self.W_K_qrep_scale
        else:
            W_K, W_K_scale = self.W_K, self.W_K_scale

        if is_rocm_aiter_fp4bmm_enabled():
            # FP4 BMM: (N, B, P) x (N, P, L) -> (N, B, L)
            ql_nope = batched_gemm_a16wfp4(
                q_nope,
                W_K,
                W_K_scale,
                y=None,
                transpose_bm=True,
                prequant=True,
                y_scale=None,
            )
        elif W_K_scale is None:
            # BF16 absorb via Triton batched GEMM (gfx1250-safe; torch.bmm's
            # hipBLASLt bf16 batched path memory-faults). batched_gemm_bf16 does
            # X @ W^T with W (B,N,K): q_nope (N,B,P) @ W_K (N,L,P)^T -> (N,B,L),
            # then -> (B,N,L) to match the fp8/fp4 output layout. A prestored q_out
            # (q_nope_out) takes the result through YQ's transposed strides.
            if q_nope_out is None:
                ql_nope = _aiter_triton_bf16_bmm(q_nope, W_K).transpose(0, 1)
            else:
                _aiter_triton_bf16_bmm(q_nope, W_K, YQ=q_nope_out.transpose(0, 1))
                ql_nope = q_nope_out
        else:
            # Multiply (N, B, P) x (N, P, L) -> (N, B, L), Convert from (N, B, L) to (B, N, L)
            # ql_nope = torch.bmm(q_nope, self.W_UK_T).transpose(0, 1)
            ql_nope = _aiter_triton_fp8_bmm(
                q_nope, W_K, W_K_scale, group_size=128, transpose_bm=True
            )
        return ql_nope, q_pe

    def fused_kv_bmm(
        self, x, x_scale, k_nope, k_rope, positions, kv_cache, attn_metadata
    ):
        q_nope, q_pe = (
            self.q_proj(x, x_scale)
            .view(-1, self.num_heads, self.qk_head_dim)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        )

        q_nope = q_nope.transpose(0, 1)

        if is_rocm_aiter_fp4bmm_enabled():
            from aiter.ops.triton.fusions.fused_bmm_rope_kv_cache import (
                fused_fp4_bmm_rope_cat_and_cache_mla,
            )

            result, _, _, _ = fused_fp4_bmm_rope_cat_and_cache_mla(
                q_nope,
                self.W_K,
                self.W_K_scale,
                q_pe,
                k_nope.view(-1, self.num_kv_heads, self.kv_lora_rank),
                k_rope.view(-1, self.num_kv_heads, self.qk_rope_head_dim),
                kv_cache,
                attn_metadata.slot_mapping,
                positions,
                self.rotary_emb.cos_cache,
                self.rotary_emb.sin_cache,
                y=None,
                transpose_bm=True,
                prequant=True,
                y_scale=None,
                k_scale=self._k_scale,
                is_neox=self.rotary_emb.is_neox_style,
                q_out_dtype=kv_cache.dtype,
                num_decode_toks_for_zeros=0,
            )
        else:
            from aiter.ops.triton.fusions.fused_bmm_rope_kv_cache import (
                fused_fp8_bmm_rope_cat_and_cache_mla,
            )

            result, _, _, _ = fused_fp8_bmm_rope_cat_and_cache_mla(
                q_nope,
                self.W_K,
                self.W_K_scale,
                q_pe,
                k_nope.view(-1, self.num_kv_heads, self.kv_lora_rank),
                k_rope.view(-1, self.num_kv_heads, self.qk_rope_head_dim),
                kv_cache,
                attn_metadata.slot_mapping,
                positions,
                self.rotary_emb.cos_cache,
                self.rotary_emb.sin_cache,
                group_size=128,
                transpose_bm=True,
                k_scale=self._k_scale,
                is_neox=self.rotary_emb.is_neox_style,
                q_out_dtype=kv_cache.dtype,
                num_decode_toks_for_zeros=0,
            )

        return result

    def _forward_prefill_cached_single_pass(
        self,
        prefill_q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
        kv_c_normed_new: torch.Tensor | None = None,
        k_rope_new: torch.Tensor | None = None,
        q_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_out_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Legacy single-pass path: gather the full cached+new context into
        k_full / v_full and run one flash_attn. OOMs on long contexts (peak
        ≈ total_kv × heads × (qk_dim + v_dim) × dtype).

        With FP8 attention and a gather that can write FP8, K/V are gathered
        straight into FP8 buffers with the chunked path's scales, and only Q
        (with the new tokens' K/V, for those scales) is quantized: the caller's
        ``q_fp8`` / ``kv_out_scales``, else `_quantize_new_tokens` of
        ``kv_c_normed_new`` / ``k_rope_new``. Otherwise Q/K/V are quantized
        together after a BF16 gather, as before; a caller's ``q_fp8`` (the
        prefill split's ``(q8, q_descale)``, quantized over the step's rows by
        `forward_prefill_split`) is kept either way."""
        self._check_fp8_prefill_mha(prefill_q)
        fp8_gather = bool(
            self._fp8_mha_ok
            and (kv_out_scales is not None or kv_c_normed_new is not None)
            and self._gather_writes_fp8(kv_cache)
        )
        if not fp8_gather:
            # A prefill split's Q stays the one quantized over the step's rows.
            kv_out_scales = None
        elif kv_out_scales is None:
            prefill_q, k_new, v_new, quant_k_rope = self._new_token_kv(
                prefill_q, kv_c_normed_new, k_rope_new
            )
            q_fp8, _, kv_out_scales = self._quantize_new_tokens(
                prefill_q, k_new, v_new, quant_k_rope
            )
        kv_dtype = torch.float8_e4m3fn if fp8_gather else self.dtype
        k_full = torch.empty(
            (
                attn_metadata.total_kv,
                self.num_heads,
                self.qk_nope_head_dim + self.qk_rope_head_dim,
            ),
            device=prefill_q.device,
            dtype=kv_dtype,
        )
        v_full = torch.empty(
            (attn_metadata.total_kv, self.num_heads, self.v_head_dim),
            device=prefill_q.device,
            dtype=kv_dtype,
        )
        kv_fp8 = self._gather_cached_kv_b_proj(
            kv_cache,
            attn_metadata.kv_indptr,
            attn_metadata.kv_indices,
            attn_metadata.cu_seqlens_k,
            k_full,
            v_full,
            getattr(attn_metadata, "shuffle_kv_block_indptr", None),
            getattr(attn_metadata, "shuffle_kv_block_indices", None),
            kv_out_scales=kv_out_scales,
        )
        prefill_q, k_full = self._drop_rope_pad(prefill_q, k_full)
        output = self._flash_attn_prefill(
            prefill_q,
            k_full,
            v_full,
            cu_seqlens_q=attn_metadata.cu_seqlens_q,
            cu_seqlens_k=attn_metadata.cu_seqlens_k,
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_seqlen_k=attn_metadata.max_seqlen_k,
            min_seqlen_q=attn_metadata.min_seqlen_q,
            dropout_p=attn_metadata.dropout_p,
            causal=True,
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
        )
        return self.o_proj(output.flatten(start_dim=-2))

    def _gather_writes_fp8(self, kv_cache: torch.Tensor) -> bool:
        """Whether `_kv_b_proj_gather` writes FP8 K/V from its epilogue for
        this layer (FlyDSL gather on an unshuffled cache, FP8 outputs served).
        Resolves the same per-layer flags; their probes read only shapes,
        dtypes and devices, so one-row stand-ins answer for any length."""
        if self.kv_shuffled or not (
            self.use_flydsl_gather_kv_b_proj and _FLYDSL_GATHER_AVAILABLE
        ):
            return False
        if self._flydsl_gather_ok is None or (
            self._flydsl_gather_ok and self._flydsl_gather_fp8_ok is None
        ):
            weight = _maybe_view_mxfp4_weight_for_gather(
                self.kv_b_proj, self.kv_b_proj.weight
            )
            weight_scale = getattr(self.kv_b_proj, "weight_scale", None)
            qk_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

            def rows(dtype):
                return (
                    kv_cache.new_empty((1, self.num_heads, qk_dim), dtype=dtype),
                    kv_cache.new_empty(
                        (1, self.num_heads, self.v_head_dim), dtype=dtype
                    ),
                )

            if self._flydsl_gather_ok is None:
                self._flydsl_gather_ok = gather_kv_b_proj_flydsl_supported(
                    kv_cache, weight, weight_scale, *rows(self.dtype)
                )
            if self._flydsl_gather_ok:
                scale = kv_cache.new_ones(1, dtype=torch.float32)
                self._flydsl_gather_fp8_ok = gather_kv_b_proj_flydsl_fp8_supported(
                    kv_cache,
                    weight,
                    weight_scale,
                    *rows(torch.float8_e4m3fn),
                    k_out_scale=scale,
                    v_out_scale=scale,
                )
        return bool(self._flydsl_gather_ok and self._flydsl_gather_fp8_ok)

    def _gather_cached_kv_b_proj(
        self,
        kv_cache: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        shuffle_kv_block_indptr: torch.Tensor | None = None,
        shuffle_kv_block_indices: torch.Tensor | None = None,
        kv_out_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        weight = self.kv_b_proj.weight
        if self.kv_shuffled:
            # Shuffled KV: read the block_size-shuffled cache with block-granular
            # CSR indices built by the metadata builder. cu_seqlens_k stays the
            # token-granular context cumsum (output token positions).
            kv_buffer = self._shuffled_kv_view(kv_cache)
            gather_kv_b_proj(
                kv_buffer.squeeze(1),  # [num_blocks, block_size, kv_lora+rope]
                self._k_scale,
                shuffle_kv_block_indptr,
                shuffle_kv_block_indices,
                cu_seqlens_k,
                _maybe_view_mxfp4_weight_for_gather(self.kv_b_proj, weight),
                getattr(self.kv_b_proj, "weight_scale", None),
                k_out,
                v_out,
                weight_preshuffle=getattr(self.kv_b_proj.weight, "is_shuffled", False),
                shuffled_kv_cache=True,
            )
        else:
            return self._kv_b_proj_gather(
                kv_cache,
                kv_indptr,
                kv_indices,
                cu_seqlens_k,
                k_out,
                v_out,
                kv_out_scales=kv_out_scales,
            )

    def _kv_b_proj_gather(
        self,
        kv_buffer: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        kv_out_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Gather compressed KV rows and decompress them into k/v, in one pass.

        One kernel for the whole chain: row gather, KV-cache dequant,
        ``kv_b_proj``, the k_nope/v split and the k_pe concat. ``kv_buffer`` is
        any ``[rows, block, kv_lora_rank + qk_rope_head_dim]`` compressed-KV
        tensor -- the paged cache for the non-DCP path, the AllGather block for
        DCP -- and ``kv_indices`` selects rows out of it.

        With ``kv_out_scales`` the FlyDSL epilogue writes FP8 into the first
        half of each contiguous BF16 workspace (or into FP8 outputs as given,
        which only callers that checked `_gather_writes_fp8` pass) and returns
        the FP8 views and descales. BF16 output returns None so the caller
        quantizes separately.
        """
        weight = self.kv_b_proj.weight
        gather_weight = _maybe_view_mxfp4_weight_for_gather(self.kv_b_proj, weight)
        weight_scale = getattr(self.kv_b_proj, "weight_scale", None)
        preshuffled = getattr(weight, "is_shuffled", False)

        # `_FLYDSL_GATHER_AVAILABLE` says the import worked, which is a different
        # question from whether that backend serves THESE tensors: it is gfx950,
        # page_size 1, fp8 cache and fp8 weight only. A bf16 cache (GLM-5.2), an
        # unquantized weight (Kimi-K3) or an MXFP4 one make it raise, and that
        # used to take the engine down rather than reach the Triton op below,
        # which covers all of them. Every term is fixed by the weights and the
        # cache, so ask once and keep the answer.
        if self.use_flydsl_gather_kv_b_proj and _FLYDSL_GATHER_AVAILABLE:
            if self._flydsl_gather_ok is None:
                self._flydsl_gather_ok = gather_kv_b_proj_flydsl_supported(
                    kv_buffer, gather_weight, weight_scale, k_out, v_out
                )
            if self._flydsl_gather_ok:
                fp8_outputs = (
                    self._flydsl_gather_fp8_ok is not False
                    and kv_out_scales is not None
                    and all(
                        t.dtype in (torch.bfloat16, torch.float8_e4m3fn)
                        and t.is_contiguous()
                        for t in (k_out, v_out)
                    )
                )
                k_gather, v_gather = k_out, v_out
                out_kwargs = {}
                if fp8_outputs:
                    k_fp8, v_fp8 = (
                        (
                            t
                            if t.dtype == torch.float8_e4m3fn
                            else t.view(torch.float8_e4m3fn)
                            .view(-1)[: t.numel()]
                            .view(t.shape)
                        )
                        for t in (k_out, v_out)
                    )
                    if self._flydsl_gather_fp8_ok is None:
                        self._flydsl_gather_fp8_ok = (
                            gather_kv_b_proj_flydsl_fp8_supported(
                                kv_buffer,
                                gather_weight,
                                weight_scale,
                                k_fp8,
                                v_fp8,
                                k_out_scale=kv_out_scales[0],
                                v_out_scale=kv_out_scales[1],
                            )
                        )
                    fp8_outputs = self._flydsl_gather_fp8_ok
                    if fp8_outputs:
                        k_gather, v_gather = k_fp8, v_fp8
                        out_kwargs = {
                            "k_out_scale": kv_out_scales[0],
                            "v_out_scale": kv_out_scales[1],
                        }
                gather_kv_b_proj_flydsl(
                    kv_buffer,
                    self._k_scale,
                    kv_indptr,
                    kv_indices,
                    cu_seqlens_k,
                    gather_weight,
                    weight_scale,
                    k_gather,
                    v_gather,
                    weight_preshuffle=preshuffled,
                    **out_kwargs,
                )
                if fp8_outputs:
                    return k_gather, v_gather, *kv_out_scales
                return None

        gather_kv_b_proj(
            kv_buffer,
            self._k_scale,
            kv_indptr,
            kv_indices,
            cu_seqlens_k,
            gather_weight,
            weight_scale,
            k_out,
            v_out,
            weight_preshuffle=preshuffled,
        )

    def _forward_prefill_cached_chunked(
        self,
        prefill_q: torch.Tensor,
        kv_c_normed_new: torch.Tensor,
        k_rope_new: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
        chunk_meta,
        ctx_gathers: "dict[int, DcpAllGatherHandle] | None" = None,
    ) -> torch.Tensor:
        """Chunked prefill for the has_cached branch.

        Pattern (mirrors atom/plugin/attention_mha.py:extend_forward): the
        cached prefix and the new tokens are attended separately and merged
        via softmax-LSE recombination. This bounds peak memory to
        ``CHUNK_TOKENS × heads × (qk_dim + v_dim)``, independent of context
        length.

        Step 1 — new-tokens self-attention (causal). New k/v come from
        kv_b_proj on the input latent kv_c_normed; cu_seqlens_k = cu_seqlens_q.
        Step 2 — per chunk c of the cached prefix: gather expanded K/V into
        the shared workspace, flash_attn(causal=False, return_lse), merge
        into a running (chunked_out, chunked_lse).
        Step 3 — final merge of (chunked_out, chunked_lse) with (new_out,
        new_lse). The cached prefix is the "prefix" side (smaller token
        positions), new tokens are the "suffix".
        """
        gather_ready = self._dcp_prefetch_ready(attn_metadata, chunk_meta)
        # Step 1's inputs: new-token K/V via kv_b_proj on the latent.
        prefill_q, k_new, v_new, quant_k_rope = self._new_token_kv(
            prefill_q, kv_c_normed_new, k_rope_new
        )
        # Quantize Q once and reuse it across the new tokens and cached chunks.
        q_fp8 = new_kv_fp8 = kv_out_scales = None
        if self._fp8_mha_ok:
            q_fp8, new_kv_fp8, kv_out_scales = self._quantize_new_tokens(
                prefill_q, k_new, v_new, quant_k_rope
            )
        output = self._chunked_prefill_attention(
            prefill_q,
            k_new,
            v_new,
            q_fp8,
            new_kv_fp8,
            kv_out_scales,
            kv_cache,
            attn_metadata,
            chunk_meta,
            gather_ready=gather_ready,
            ctx_gathers=ctx_gathers,
        )
        return self.o_proj(output.flatten(start_dim=-2))

    def _new_token_kv(
        self,
        prefill_q: torch.Tensor,
        kv_c_normed_new: torch.Tensor,
        k_rope_new: torch.Tensor,
    ):
        """``(prefill_q, k_new, v_new, quant_k_rope)`` for the new tokens."""
        self._check_fp8_prefill_mha(prefill_q)
        if k_rope_new.dim() == 2:
            k_rope_new = k_rope_new.unsqueeze(1)
        kv_nope_new = self.kv_b_proj(kv_c_normed_new).view(
            -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope_new, v_new = kv_nope_new.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_new, quant_k_rope = self._prepare_prefill_k(k_nope_new, k_rope_new)
        prefill_q, k_new = self._drop_rope_pad(prefill_q, k_new)
        return prefill_q, k_new, v_new, quant_k_rope

    def _quantize_new_tokens(
        self,
        prefill_q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        quant_k_rope: torch.Tensor | None,
        num_rows: torch.Tensor | None = None,
    ):
        """``(q_fp8, new_kv_fp8, kv_out_scales)``, or Nones on the BF16 path."""
        if not self._fp8_mha_ok:
            return None, None, None
        q8, k8, v8, qs, ks, vs, gather_ks, gather_vs = fused_qkv_per_tensor_quant(
            prefill_q, k_new, v_new, k_rope=quant_k_rope, num_rows=num_rows
        )
        return (q8, qs), (k8, v8, ks, vs), (gather_ks, gather_vs)

    def _chunked_prefill_attention(
        self,
        prefill_q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        q_fp8,
        new_kv_fp8,
        kv_out_scales,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
        chunk_meta,
        gather_ready=None,
        ctx_gathers: "dict[int, DcpAllGatherHandle] | None" = None,
    ) -> torch.Tensor:
        """Steps 1-3 of `_forward_prefill_cached_chunked`. ``gather_ready``
        (`_dcp_prefetch_ready`) is where the DCP prefix gathers may start, and
        ``ctx_gathers`` the ones a predecessor already prefetched
        (`_dcp_take_prefetched`); with neither, the gathers run in place."""
        from atom.model_ops.attentions.triton_merge_attn_states import merge_attn_states

        new_out, new_lse = self._flash_attn_prefill(
            prefill_q,
            k_new,
            v_new,
            cu_seqlens_q=attn_metadata.cu_seqlens_q,
            cu_seqlens_k=attn_metadata.cu_seqlens_q,
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_seqlen_k=attn_metadata.max_seqlen_q,
            min_seqlen_q=attn_metadata.min_seqlen_q,
            dropout_p=attn_metadata.dropout_p,
            causal=True,
            return_lse=True,
            q_fp8=q_fp8,
            kv_fp8=new_kv_fp8,
        )
        # Launched behind the new-token attention, so their host launch cost is
        # paid while that kernel runs. This layer's own gathers only if no
        # predecessor prefetched them (the first one); then the next layer's.
        if ctx_gathers is None:
            ctx_gathers = self._dcp_start_context_gathers(
                kv_cache, chunk_meta, gather_ready
            )
        self._dcp_prefetch_next(attn_metadata, chunk_meta, gather_ready)

        # Step 2: chunked cached-prefix attention.
        chunked_out: torch.Tensor | None = None
        chunked_lse: torch.Tensor | None = None
        if getattr(chunk_meta, "is_dcp", False):
            # DCP: the cached context KV is sharded (interleaved) across ranks,
            # so the per-chunk gather becomes gather-local -> AllGather ->
            # reorg -> kv_b_proj. The rest of the merge logic below
            # is identical to the non-DCP path.
            carry = _chunk_carry_ok(self, q_fp8, new_out, new_lse)
            carry_kw = {"carry_into": (new_out, new_lse)} if carry else {}
            chunked_out, chunked_lse = self._dcp_compute_prefill_context(
                prefill_q,
                kv_cache,
                attn_metadata,
                chunk_meta,
                q_fp8=q_fp8,
                kv_out_scales=kv_out_scales,
                ctx_gathers=ctx_gathers,
                **carry_kw,
            )
            if carry:
                # The chunks merged into the new tokens' result as they ran.
                return new_out
        else:
            # Carry-state FMHA: each chunk folds its partial softmax into the
            # new tokens' (O, LSE) in place as it stores -- no merge_attn_states
            # and no per-chunk O/LSE, and a chunk leaves the rows of sequences it
            # holds no keys of untouched. A global-axis chunk holds keys of only
            # ~2 sequences, so the pairwise merges below rewrite the whole
            # [T, H, D_v] output ~num_chunks times for ~2 x T changed rows.
            carry = _chunk_carry_ok(self, q_fp8, new_out, new_lse)
            carry_kw = {"carry_into": (new_out, new_lse)} if carry else {}
            k_workspace = chunk_meta.k_workspace
            v_workspace = chunk_meta.v_workspace
            for c in range(chunk_meta.num_chunks):
                n_tok = chunk_meta.total_tokens[c]
                if n_tok == 0:
                    continue
                k_chunk = k_workspace[:n_tok]
                v_chunk = v_workspace[:n_tok]
                kv_fp8 = self._gather_cached_kv_b_proj(
                    kv_cache,
                    chunk_meta.kv_indptr[c],
                    chunk_meta.kv_indices[c],
                    chunk_meta.cu_seqlens_k[c],
                    k_chunk,
                    v_chunk,
                    kv_out_scales=kv_out_scales,
                    shuffle_kv_block_indptr=(
                        chunk_meta.shuffle_kv_block_indptr[c]
                        if chunk_meta.shuffle_kv_block_indptr is not None
                        else None
                    ),
                    shuffle_kv_block_indices=(
                        chunk_meta.shuffle_kv_block_indices[c]
                        if chunk_meta.shuffle_kv_block_indices is not None
                        else None
                    ),
                )
                prefill_q, k_chunk = self._drop_rope_pad(prefill_q, k_chunk)
                suf_out, suf_lse = self._flash_attn_prefill(
                    prefill_q,
                    k_chunk,
                    v_chunk,
                    # As many q-cums as k-cums -- varlen takes its batch from
                    # the q side, and the chunk's were built unpadded.
                    cu_seqlens_q=attn_metadata.cu_seqlens_q[
                        : chunk_meta.cu_seqlens_k[c].shape[0]
                    ],
                    cu_seqlens_k=chunk_meta.cu_seqlens_k[c],
                    max_seqlen_q=attn_metadata.max_seqlen_q,
                    max_seqlen_k=chunk_meta.max_seqlen_k[c],
                    min_seqlen_q=attn_metadata.min_seqlen_q,
                    dropout_p=attn_metadata.dropout_p,
                    causal=False,
                    return_lse=True,
                    q_fp8=q_fp8,
                    kv_fp8=kv_fp8,
                    **carry_kw,
                )
                if carry:
                    continue
                if chunked_out is None:
                    chunked_out = suf_out
                    chunked_lse = suf_lse
                else:
                    tmp_out = torch.empty_like(new_out)
                    tmp_lse = torch.empty_like(new_lse)
                    merge_attn_states(
                        output=tmp_out,
                        output_lse=tmp_lse,
                        prefix_output=chunked_out,
                        prefix_lse=chunked_lse,
                        suffix_output=suf_out,
                        suffix_lse=suf_lse,
                    )
                    chunked_out = tmp_out
                    chunked_lse = tmp_lse
            if carry:
                # Step 3 already happened chunk by chunk.
                return new_out

        # Step 3: merge cached prefix (prefix) with new tokens (suffix).
        # If every seq happened to have zero cached tokens this iter, fall
        # back to the new-only output (should not happen since has_cached
        # implies ≥1 seq has cached_len > 0).
        if chunked_out is None:
            return new_out
        output = torch.empty_like(new_out)
        merge_attn_states(
            output=output,
            prefix_output=chunked_out,
            prefix_lse=chunked_lse,
            suffix_output=new_out,
            suffix_lse=new_lse,
        )
        return output

    def _dcp_prefetch_ready(self, attn_metadata, chunk_meta):
        """The point from which this step's prefix gathers may start, or None.

        The gathers read only the cache as of the previous step, so they may
        start as soon as everything queued so far is done, not after the
        new-token work. None (they run in place) unless overlap is on, the
        step has a DCP cached prefix, and its sequences have at least
        ``_DCP_AG_PREFETCH_MIN_NEW_TOKENS`` new tokens (``max_seqlen_q`` is the
        same on every rank).
        """
        if not (
            getattr(chunk_meta, "is_dcp", False)
            and attn_metadata.max_seqlen_q >= _DCP_AG_PREFETCH_MIN_NEW_TOKENS
        ):
            return None
        from atom.model_ops.dcp_ops import dcp_all_gather_ready

        return dcp_all_gather_ready(self.dcp_group)

    def _dcp_start_context_gathers(
        self, kv_cache: torch.Tensor, chunk_meta, ready
    ) -> "dict[int, DcpAllGatherHandle]":
        """Start every context chunk's KV gather on the side stream, or none.

        The gather reads only the already-cached prefix and the step's
        metadata, never this layer's q or new-token KV, so it may run under any
        earlier layer's compute. The new tokens' cache write lands in other
        slots than the real prefix; the padding rows a chunk's last partial
        block carries may race it, but the reorg drops them. {} (the gathers
        then run in place) when ``ready`` is None, i.e. overlap is off; chunks
        with no local tokens are skipped on every rank.
        """
        if ready is None:
            return {}
        from atom.model_ops.dcp_ops import (
            DcpAllGatherHandle,
            dcp_gather_compressed_kv,
        )

        return {
            c: DcpAllGatherHandle(
                self.dcp_group,
                functools_partial(
                    dcp_gather_compressed_kv, kv_cache, chunk_meta.local_slot_ids[c]
                ),
                0,
                ready,
            )
            for c in range(chunk_meta.num_chunks)
            if chunk_meta.seq_tot[c] != 0
        }

    def _dcp_prefetch_next(self, attn_metadata, chunk_meta, ready) -> None:
        """Start the next DCP MLA layer's prefix gathers (cross-layer prefetch).

        They read only that layer's already-cached prefix, so they run beside
        this layer's attention instead of in front of the next layer's.
        Nothing after the last layer.
        """
        nxt = min(
            (n for n in MLAAttention._dcp_layers if n > self.layer_num), default=None
        )
        if ready is None or nxt is None:
            return
        entry = get_forward_context().kv_cache_data.get(f"layer_{nxt}")
        if entry is None:
            return
        MLAAttention._dcp_prefetched = (
            attn_metadata,
            nxt,
            self._dcp_start_context_gathers(entry.k_cache, chunk_meta, ready),
        )

    def _dcp_take_prefetched(
        self, attn_metadata
    ) -> "dict[int, DcpAllGatherHandle] | None":
        """This layer's prefetched gathers, or None (nobody prefetched, or they
        belong to another step or layer)."""
        pre, MLAAttention._dcp_prefetched = MLAAttention._dcp_prefetched, None
        if pre is not None and pre[0] is attn_metadata and pre[1] == self.layer_num:
            return pre[2]
        return None

    def _dcp_compute_prefill_context(
        self,
        prefill_q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
        chunk_meta,
        q_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_out_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
        ctx_gathers: "dict[int, DcpAllGatherHandle] | None" = None,
        carry_into: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """DCP chunked cached-prefix context attention.

        With ``carry_into=(out, lse)`` (see `_chunk_carry_ok`) every chunk's
        FMHA merges into ``out`` / ``lse`` in place and nothing is returned
        (``(None, None)``); otherwise the chunks are LSE-merged here.

        Per chunk: index_select this rank's local compressed KV, AllGather it
        across the DCP group, then one fused pass turns the rank-major
        AllGather block into the k/v the attention kernel wants, run
        flash_attn(causal=False), and LSE-merge across chunks. The context
        attention is unmasked, so the rank-major token order within a sequence
        does not affect the result.

        Everything between the collective and the attention is a single kernel:
        the reorg back to per-sequence order is the fused gather's index map, so
        the fp8 dequant, the reorg copies, the ``kv_b_proj`` decompress and the
        k_pe concat all ride along with it instead of costing a kernel (and, for
        the reorg, a per-layer Python walk over every (seq, rank) segment) each.

        ``ctx_gathers`` holds the chunks whose gather the layer already started
        (see ``_dcp_start_context_gathers``); any other chunk's gather runs in
        place, as before.
        """
        from atom.model_ops.attentions.triton_merge_attn_states import merge_attn_states
        from atom.model_ops.dcp_ops import dcp_all_gather, dcp_gather_compressed_kv

        chunked_out: torch.Tensor | None = None
        chunked_lse: torch.Tensor | None = None
        for c in range(chunk_meta.num_chunks):
            if chunk_meta.seq_tot[c] == 0:
                # No local tokens on any rank here. Rank-invariant (the padded
                # local length is), so every rank skips the collective together.
                continue
            # 1+2. gather this rank's local compressed KV for the chunk (keeps the
            #    cache dtype, so fp8 stays fp8 here) and AllGather it across DCP
            #    ranks -> [seq_tot * dcp_world_size, d]. It is a copy-only
            #    collective, so an fp8 payload is safe (no fp8 arithmetic, unlike
            #    an all-reduce) and keeps the wire at half the bf16 traffic. fp8
            #    has no entry in the custom collective's dtype enum, so
            #    dcp_all_gather pairs the bytes into fp16 rather than give the
            #    gather up to pynccl. Already in flight if overlap started it.
            gather = ctx_gathers.pop(c, None) if ctx_gathers else None
            if gather is not None:
                ag_kv = gather.wait()
            else:
                local_kv = dcp_gather_compressed_kv(
                    kv_cache, chunk_meta.local_slot_ids[c]
                )
                ag_kv = dcp_all_gather(self.dcp_group, local_kv, 0)

            sum_seq_len = chunk_meta.total_tokens[c]
            if sum_seq_len == 0:
                # All tokens in this chunk are padding for every seq (tail
                # chunk); collective already ran, just skip the compute.
                continue

            # 3. reorg + dequant + kv_b_proj + k_pe concat, fused. block_size 1
            #    on the AllGather buffer makes the row map a plain token index.
            k_chunk, v_chunk = self._dcp_context_kv_buffers(chunk_meta, sum_seq_len)
            kv_fp8 = self._kv_b_proj_gather(
                ag_kv.unsqueeze(1),
                chunk_meta.cu_seqlens_k[c],
                chunk_meta.ag_row_indices[c],
                chunk_meta.cu_seqlens_k[c],
                k_chunk,
                v_chunk,
                kv_out_scales=kv_out_scales,
            )

            # 4. flash attention over the (unmasked) context chunk.
            # main's fused `_kv_b_proj_gather` above replaces the hand-written
            # decompress this branch used to do, so its `k`/`v` are gone -- but
            # the pad still has to come off. `_dcp_context_kv_buffers` hands
            # back either the chunk workspace or a fresh buffer of
            # `self.qk_head_dim`, and both are the WIDENED 320 for a NoPE
            # model, which CK's 256 head-dim cap refuses.
            prefill_q, k_chunk = self._drop_rope_pad(prefill_q, k_chunk)
            ctx_out, ctx_lse = self._flash_attn_prefill(
                prefill_q,
                k_chunk,
                v_chunk,
                cu_seqlens_q=attn_metadata.cu_seqlens_q[
                    : chunk_meta.cu_seqlens_k[c].shape[0]
                ],
                cu_seqlens_k=chunk_meta.cu_seqlens_k[c],
                max_seqlen_q=attn_metadata.max_seqlen_q,
                max_seqlen_k=chunk_meta.max_seqlen_k[c],
                min_seqlen_q=attn_metadata.min_seqlen_q,
                dropout_p=attn_metadata.dropout_p,
                causal=False,
                return_lse=True,
                q_fp8=q_fp8,
                kv_fp8=kv_fp8,
                **({"carry_into": carry_into} if carry_into is not None else {}),
            )

            # 5. LSE-merge across chunks (inside the FMHA under carry_into).
            if carry_into is not None:
                continue
            if chunked_out is None:
                chunked_out = ctx_out
                chunked_lse = ctx_lse
            else:
                tmp_out = torch.empty_like(ctx_out)
                tmp_lse = torch.empty_like(ctx_lse)
                merge_attn_states(
                    output=tmp_out,
                    output_lse=tmp_lse,
                    prefix_output=chunked_out,
                    prefix_lse=chunked_lse,
                    suffix_output=ctx_out,
                    suffix_lse=ctx_lse,
                )
                chunked_out = tmp_out
                chunked_lse = tmp_lse

        return chunked_out, chunked_lse

    def _dcp_context_kv_buffers(
        self, chunk_meta, sum_seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Destination k/v for one DCP context chunk's fused gather.

        Prefers the shared chunk workspace, which is sized to
        ``attn_prefill_chunk_size`` tokens. DCP chunks the cached prefix per
        sequence and its window must stay block-aligned, so a step carrying more
        cached-prefix sequences than the token budget can divide into
        block-sized windows produces a chunk wider than that; allocate for those
        rather than write past the workspace.
        """
        k_workspace = chunk_meta.k_workspace
        if k_workspace is not None and sum_seq_len <= k_workspace.shape[0]:
            return k_workspace[:sum_seq_len], chunk_meta.v_workspace[:sum_seq_len]
        kwargs = {"dtype": self.dtype, "device": self.kv_b_proj.weight.device}
        return (
            torch.empty((sum_seq_len, self.num_heads, self.qk_head_dim), **kwargs),
            torch.empty((sum_seq_len, self.num_heads, self.v_head_dim), **kwargs),
        )

    def _forward_prefill_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_rope: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
    ) -> torch.Tensor:
        assert attn_metadata is not None
        self._check_fp8_prefill_mha(q)

        if k_rope.dim() == 2:
            k_rope = k_rope.unsqueeze(1)

        quant_k_rope = None
        if use_triton_gemm():
            weight = self.kv_b_proj.weight
            weight_scale = self.kv_b_proj.weight_scale
            if (
                fused_gemm_afp4wfp4_preshuffle_split_cat is not None
                and weight.dtype == dtypes.fp4x2
            ):  # FP4 GEMM + split + cat
                m = kv_c_normed.shape[0]
                # from aiter.ops.triton.quant import dynamic_mxfp4_quant
                # input = kv_c_normed
                # input_2d = input.view(-1, input.shape[-1])
                output_dtype = kv_c_normed.dtype

                # q_input, x_scale = dynamic_mxfp4_quant(input_2d)
                quant_func = get_hip_quant(QuantType.per_1x32)
                q_input, x_scale = quant_func(
                    kv_c_normed,
                    quant_dtype=dtypes.fp4x2,
                    shuffle=(m >= 32),
                )

                if m >= 32:
                    x_scale = x_scale.view(torch.uint8).view(x_scale.shape[0] // 32, -1)
                else:
                    x_scale = x_scale[:m, ...].view(torch.uint8)

                k, v = fused_gemm_afp4wfp4_preshuffle_split_cat(
                    q_input.view(torch.uint8),
                    weight.view(torch.uint8).view(weight.shape[0] // 16, -1),
                    k_rope.expand((-1, self.num_heads, -1)),
                    x_scale,
                    weight_scale.view(torch.uint8).view(
                        weight_scale.shape[0] // 32, -1
                    ),
                    self.qk_nope_head_dim,
                    self.v_head_dim,
                    output_dtype,
                )
            elif (
                fused_gemm_a8w8_blockscale_preshuffle_split_cat is not None
                and weight.dtype == dtypes.fp8
            ):  # FP8 GEMM + split + cat
                weight_shuffled = weight.reshape(
                    weight.shape[0] // 16, weight.shape[1] * 16
                )

                output_dtype = kv_c_normed.dtype

                quant_func = functools_partial(
                    get_hip_quant(QuantType.per_1x128), transpose_scale=True
                )
                q_input, x_scale = quant_func(
                    kv_c_normed,
                    quant_dtype=dtypes.fp8,
                    scale=getattr(self.kv_b_proj, "input_scale", None),
                )

                k, v = fused_gemm_a8w8_blockscale_preshuffle_split_cat(
                    q_input,
                    weight_shuffled,
                    k_rope.expand((-1, self.num_heads, -1)),
                    x_scale,
                    weight_scale,
                    self.qk_nope_head_dim,
                    self.v_head_dim,
                    output_dtype,
                )
            else:
                kv_nope = self.kv_b_proj(kv_c_normed).view(
                    -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
                )
                k_nope, v = kv_nope.split(
                    [self.qk_nope_head_dim, self.v_head_dim], dim=-1
                )

                k, quant_k_rope = self._prepare_prefill_k(k_nope, k_rope)
        else:
            kv_nope = self.kv_b_proj(kv_c_normed).view(
                -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

            k, quant_k_rope = self._prepare_prefill_k(k_nope, k_rope)

        q, k = self._drop_rope_pad(q, k)
        output = self._flash_attn_prefill(
            q,
            k,
            v,
            cu_seqlens_q=attn_metadata.cu_seqlens_q,
            cu_seqlens_k=attn_metadata.cu_seqlens_k,
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_seqlen_k=attn_metadata.max_seqlen_k,
            min_seqlen_q=attn_metadata.min_seqlen_q,
            dropout_p=attn_metadata.dropout_p,
            causal=True,
            k_rope=quant_k_rope,
        )

        return self.o_proj(output.flatten(start_dim=-2))

    def _forward_prefill_mla(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
        return_lse: bool = False,
        q_prepadded: bool = False,
        dcp_kv: bool = False,
    ) -> torch.Tensor:
        assert attn_metadata is not None
        # Dense MLA prefill runs on _forward_prefill_mha.
        assert self.is_sparse_mla
        B = q.shape[0]

        # Under DCP the sparse path has already gathered the group's query heads,
        # so it pads to its own kernel width, from its own query -- not decode's
        # (see mla_dcp_sparse_prefill_is_persistent). Every other caller pads
        # the per-rank count.
        # A "kv" DCP prefill (`_dcp_sparse_prefill_kv`) runs as dcp=1 does: this
        # rank's heads over the global top-k of a gathered KV.
        dcp_sparse = self.dcp_world_size > 1 and not dcp_kv
        if q_prepadded:
            # Fused Q writing pads local heads; DCP gather pads the whole group.
            # Restore all real group heads before the cross-rank merge.
            num_heads_q = (
                self.num_heads * self.dcp_world_size if dcp_sparse else self.num_heads
            )
        else:
            num_heads_q = q.shape[1]
            q = (
                self._pad_sparse_prefill_query_heads(q)
                if dcp_sparse
                else self._pad_query_heads(q)
            )

        # In the seg path q arrives with a padded per-head row stride
        # (_MLA_Q_OUT_PADDED_DIM); slice back to the logical
        # kv_lora_rank + qk_rope_head_dim columns. The slice keeps the padded row
        # stride, which the asm kernel expects. The triton and non-seg
        # (page_size=1) paths use an unpadded 576-wide q_out, so no slicing.
        if self.use_seg_mla:
            q = q[..., : self.kv_lora_rank + self.qk_rope_head_dim]

        o = torch.empty(
            B,
            q.shape[1],
            self.kv_lora_rank,
            dtype=self.dtype,
            device=q.device,
        )

        paged_cu_seqlens_q = attn_metadata.sparse_cu_seqlens_q
        paged_kv_indptr = attn_metadata.sparse_kv_indptr
        paged_kv_indices = attn_metadata.sparse_kv_indices
        # Sparse attention needs one last-page len per query token; the dense
        # kv_last_page_lens (per-seq) would over-read -> illegal access.
        kv_last_page_lens = attn_metadata.sparse_kv_last_page_lens
        if dcp_sparse:
            # The indexer compacted this rank's owned candidates to the front
            # of each query token's region, so the region lengths are the
            # per-rank (and per-layer) ones, not the global sparse_kv_indptr.
            # Same substitution the decode path makes.
            paged_kv_indptr = attn_metadata.dcp_sparse_kv_indptr[
                : paged_cu_seqlens_q.shape[0]
            ]
        max_q_len = 1

        final_lse = None
        if kv_c_and_k_pe_cache.numel() > 0:
            # Sparse MLA refuses ATOM_MLA_PAGE_SIZE > 1 at init.
            page_size = 1
            # Every KV dtype runs on mla_decode_fwd: it returns the LSE DCP
            # merges, and for bf16 KV it is faster than the asm prefill kernel,
            # which also mis-addresses KV past 4 GiB on gfx942.
            is_fp8 = self.kv_cache_dtype.startswith("fp8")
            # A full indexer layer selects its own rank-local regions.
            # Native whole-row plans patch those ranges; folded plans and
            # small BF16 head groups rebuild. Non-persistent calls use no plan.
            #
            # Read from the same predicate the gathered pad width came from
            # rather than re-deriving the gate: on the persistent kernel set
            # gqa=64 is correct only in persistent mode, so running one way
            # while the width was chosen for the other silently miscomputes.
            # The non-persistent gqa64 kernel (dcp_sparse_prefill_nonps) is
            # the exception, and runs at 64 non-persistent by design. The
            # assert keeps the two spellings honest if either side gains a
            # condition.
            sparse_dcp_persistent = dcp_sparse and self.dcp_sparse_prefill_persistent
            assert sparse_dcp_persistent == (
                dcp_sparse
                and self.sparse_dcp_metadata_rebuild
                and self.dcp_persistent_supported
                # The predicate's page-size term holds: sparse page is always 1.
                and not self.dcp_sparse_prefill_nonps
            ), (
                "DCP sparse prefill would run in a different mode than the "
                "one its gathered query width was padded for; update "
                "mla_dcp_sparse_prefill_is_persistent alongside this gate."
            )
            nonps = dcp_sparse and self.dcp_sparse_prefill_nonps
            assert not nonps or q.shape[0] <= NONPS_MAX_Q_ROWS, (
                f"non-persistent DCP sparse prefill got total_q={q.shape[0]} "
                f"q rows, more than the {NONPS_MAX_Q_ROWS} it takes; the "
                "max_num_batched_tokens gate should have kept it persistent."
            )
            head_groups = self.sparse_prefill_head_groups
            group_heads = (
                head_groups is not None
                and sparse_dcp_persistent
                and self.owns_sparse_indexer
                and head_groups.applies(
                    q,
                    o,
                    kv_c_and_k_pe_cache,
                    self._sparse_prefill_kv_granularity,
                )
            )
            kernel_q, kernel_o = q, o
            if group_heads:
                (
                    kernel_q,
                    kernel_o,
                    paged_cu_seqlens_q,
                    paged_kv_indptr,
                    paged_kv_indices,
                    kv_last_page_lens,
                ) = head_groups.prepare(q, o, paged_kv_indptr, paged_kv_indices)
            elif sparse_dcp_persistent and self.owns_sparse_indexer:
                if self.dcp_sparse_prefill_plan_native:
                    patch_work_kv_ranges(
                        attn_metadata.sparse_prefill_work_info_set,
                        attn_metadata.sparse_prefill_work_indptr,
                        paged_kv_indptr,
                        B,
                    )
                else:
                    self._rebuild_sparse_dcp_persistent_metadata(
                        attn_metadata,
                        q,
                        kv_c_and_k_pe_cache,
                        paged_cu_seqlens_q,
                        paged_kv_indptr,
                        kv_last_page_lens,
                        q.shape[1],
                        work_prefix="sparse_prefill_",
                    )
            # Not gated on is_fp8: the sparse_prefill_work_* buffers are
            # planned for the layer's real KV dtype, bf16 included.
            use_work_meta = self.dcp_world_size <= 1 or dcp_kv or sparse_dcp_persistent
            if group_heads:
                work = head_groups.work
            elif use_work_meta:
                work = {
                    name: getattr(attn_metadata, f"sparse_prefill_{name}", None)
                    for name in PERSISTENT_WORK_BUFFERS
                }
            else:
                work = {}
            _, final_lse = mla_decode_fwd(
                kernel_q,
                kv_c_and_k_pe_cache.view(-1, page_size, 1, q.shape[-1]),
                kernel_o,
                paged_cu_seqlens_q,
                paged_kv_indptr,
                paged_kv_indices,
                kv_last_page_lens,
                max_q_len,
                page_size=page_size,
                # Must not be None: aiter then drops the work plan for
                # 16-head BF16 at large batch (split-KV kernel), losing batch
                # invariance and the > 4 GiB addressing on gfx950.
                num_kv_splits=mla_dcp_sparse_prefill_kv_splits(
                    nonps, 1 if dcp_kv else self.dcp_world_size
                ),
                sm_scale=self.scale,
                q_scale=self._q_scale if is_fp8 else None,
                kv_scale=self._k_scale if is_fp8 else None,
                return_lse=return_lse,
                # A whole-row plan has no split rows: skip the reduce launch.
                # bf16 plans are whole on every path; fp8 ones only as the
                # builder's native "q" plan, which IndexShare consumers reuse.
                # Ignored without a work plan (non-persistent split-KV kernel).
                has_partials=not (
                    sparse_prefill_rows_whole(kernel_q.dtype, kv_c_and_k_pe_cache.dtype)
                    or (sparse_dcp_persistent and self.dcp_sparse_prefill_plan_native)
                ),
                **work,
            )
            if group_heads and final_lse is not None:
                final_lse = final_lse.view(B, q.shape[1])

        restore = (
            self._restore_sparse_prefill_query_heads
            if dcp_sparse
            else self._restore_query_heads
        )
        o = restore(o, num_heads_q)
        if final_lse is not None:
            final_lse = restore(final_lse, num_heads_q)

        if return_lse:
            assert final_lse is not None, (
                "return_lse requested but the attention kernel produced no LSE "
                "(empty KV cache?)"
            )
            if self.dcp_world_size > 1:
                # One kernel for what torch spelled in five.
                #
                # `torch.where(torch.isfinite(lse).unsqueeze(-1), o, 0.0)` costs
                # four launches to build the mask -- torch decomposes isfinite
                # into abs/ne/eq/mul -- plus one to apply it. The mask is a few
                # KB, so those four are pure launch overhead: 5.5 us each,
                # 22.3 us per layer, measured.
                #
                # The fifth is the expensive one and the reason for the kernel:
                # `where` reads and rewrites every byte of `o` even though a
                # non-finite LSE is an edge case and nearly every row survives
                # untouched. The Triton version returns before touching `o` for
                # a finite row.
                from atom.model_ops.dcp_ops import zero_nonfinite_rows

                zero_nonfinite_rows(o, final_lse)
            # These feed a cross-rank combine, not the bmm, so the head slice
            # has to be materialised rather than left as a view. (Handing the
            # view down instead was measured: same tokens, same copy cost --
            # see `_restore_sparse_prefill_query_heads`.)
            return o.contiguous(), final_lse.contiguous()

        return self._v_up_proj_and_o_proj(o)

    def _shuffled_kv_view(self, kv_cache: torch.Tensor):
        """View the flat ``[num_token_slots, 1, d]`` MLA cache as the
        ``[num_blocks, num_kv_heads=1, block_size, d]`` shuffled (16x16-tiled)
        layout, read by both the Triton/Gluon and the aiter MLA decode.

        This is a pure view: ``num_token_slots == num_blocks * block_size`` by
        construction (block_ratio == kv_cache_block_size), and the per-block
        ``block_size * d`` region is contiguous, which is all the shuffled
        kernels require (they compute their own within-block byte offsets).
        """
        if not hasattr(self, "_shuffle_block_size_cached"):
            self._shuffle_block_size_cached = int(
                get_current_atom_config().kv_cache_block_size
            )
        block_size = self._shuffle_block_size_cached
        d = self.kv_lora_rank + self.qk_rope_head_dim
        num_token_slots = kv_cache.shape[0]
        num_blocks = num_token_slots // block_size
        # [num_token_slots, 1, d] -> [num_blocks, block_size, d] -> [.., 1, ..]
        return kv_cache.view(num_blocks, block_size, d).unsqueeze(1)

    def _should_rebuild_sparse_dcp_persistent_metadata(
        self, use_persistent_mode: bool
    ) -> bool:
        return (
            use_persistent_mode
            and self.is_sparse_mla
            and self.dcp_world_size > 1
            and self.owns_sparse_indexer
        )

    def _rebuild_sparse_dcp_persistent_metadata(
        self,
        attn_metadata: AttentionMetaData,
        q: torch.Tensor,
        kv_buffer: torch.Tensor,
        paged_cu_seqlens_q: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_last_page_lens: torch.Tensor,
        gathered_num_heads: int,
        work_prefix: str = "",
    ) -> None:
        """Rebuild persistent work/reduce metadata from this layer's DCP top-k.

        A full GLM IndexShare layer rewrites ``dcp_sparse_kv_indptr``
        after selecting and compacting the rank-owned top-k. Persistent work
        descriptors embed those region boundaries, so they must be rebuilt
        after that mutation rather than once per decode step from the global
        sparse indptr. Shared IndexShare layers reuse the preceding full layer's
        indices, compact indptr, and work plan and therefore skip this call.

        ``gathered_num_heads`` is the caller's gathered/padded width; it is not
        inferred here. Sparse prefill patches a native whole-row plan;
        folded or unknown plans rebuild from the current layer's keys.
        """
        if not work_prefix:
            assert attn_metadata.max_seqlen_q == 1, (
                "The unprefixed sparse DCP work buffers describe a q_len=1 step; "
                'an MTP verify step must pass work_prefix="sparse_mtp_".'
            )
        elif work_prefix == "sparse_mtp_":
            assert attn_metadata.max_seqlen_q > 1, (
                "sparse_mtp_ work buffers describe the per-token verify layout; "
                "a q_len=1 step must use the unprefixed ones."
            )
        assert q.shape[1] == gathered_num_heads
        get_mla_metadata_v1(
            paged_cu_seqlens_q,
            paged_kv_indptr,
            paged_kv_last_page_lens,
            gathered_num_heads,
            1,  # nhead_kv
            True,
            getattr(attn_metadata, f"{work_prefix}work_meta_data"),
            getattr(attn_metadata, f"{work_prefix}work_info_set"),
            getattr(attn_metadata, f"{work_prefix}work_indptr"),
            getattr(attn_metadata, f"{work_prefix}reduce_indptr"),
            getattr(attn_metadata, f"{work_prefix}reduce_final_map"),
            getattr(attn_metadata, f"{work_prefix}reduce_partial_map"),
            page_size=1,
            dtype_q=q.dtype,
            dtype_kv=kv_buffer.dtype,
            # Preserve the BF16 prefill reduction order when rebuilding a fold.
            kv_granularity=(
                sparse_prefill_kv_granularity(
                    q.dtype, kv_buffer.dtype, self._sparse_prefill_kv_granularity
                )
                if work_prefix == "sparse_prefill_"
                else 16
            ),
            max_seqlen_qo=1,
            uni_seqlen_qo=1,
            fast_mode=1,
            max_split_per_batch=_MLA_SPLIT_BUDGET_AUTO,
        )

    def decode_is_persistent(self) -> bool:
        """Whether this layer's aiter decode runs the persistent kernel over the
        step's work plan (`mla_decode_is_persistent`)."""
        return mla_decode_is_persistent(
            dpa_persistent_supported=self._dpa_persistent_supported,
            dcp_world_size=self.dcp_world_size,
            dcp_persistent_supported=self.dcp_persistent_supported,
        )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: AttentionMetaData,
        return_lse: bool = False,
        q_prepadded: bool = False,
    ) -> torch.Tensor:
        # attn_metadata.causal is True for the target; False only for DSpark's
        # bidirectional draft block (set by the proposer). The asm kernel picks
        # a different .co by this flag, so the target must stay causal.
        causal = attn_metadata.causal
        assert kv_c_and_k_pe_cache.numel() > 0
        assert attn_metadata is not None
        B = q.shape[0]

        if q_prepadded:
            # The fused q write already produced the padded width, so q.shape[1]
            # is the kernel width and the real head count is this rank's own --
            # under DCP the gathered group's, the kernel width less its pad.
            num_heads_q = (
                q.shape[1] - self.dcp_head_pad
                if self.dcp_world_size > 1
                else self.num_heads
            )
        else:
            num_heads_q = q.shape[1]
            q = self._pad_decode_query_heads(q)

        # In the seg path q arrives with a padded per-head row stride
        # (_MLA_Q_OUT_PADDED_DIM); slice back to the logical
        # kv_lora_rank + qk_rope_head_dim columns. The slice keeps the padded row
        # stride, which the asm kernel expects. The triton and non-seg
        # (page_size=1) paths use an unpadded 576-wide q_out, so no slicing.
        if self.use_seg_mla:
            q = q[..., : self.kv_lora_rank + self.qk_rope_head_dim]

        o = torch.empty(
            B,
            q.shape[1],
            self.kv_lora_rank,
            dtype=self.dtype,
            device=q.device,
        )

        final_lse = None

        if self.use_triton_mla:
            if self.kv_shuffled:
                kv_buffer = self._shuffled_kv_view(kv_c_and_k_pe_cache)
            else:
                # block_tables contains scheduler block IDs, while the plain
                # cache is stored as token rows. Group rows into those blocks;
                # the Triton kernel widens block offsets to int64 internally.
                kv_buffer = kv_c_and_k_pe_cache.view(
                    -1, self.kv_cache_block_size, 1, q.shape[-1]
                )
            triton_mla_decode_fwd(
                q,
                kv_buffer,
                o,
                attn_metadata.cu_seqlens_q,
                attn_metadata.context_lens,
                int(attn_metadata.max_seqlen_k),
                attn_metadata.block_tables,
                self.scale,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                causal,
                self._q_scale if q.element_size() == 1 else None,
                self._k_scale,
                shuffled_kv_cache=self.kv_shuffled,
            )
        elif self.kv_shuffled:
            kv_buffer = self._shuffled_kv_view(kv_c_and_k_pe_cache)
            _, final_lse = mla_decode_fwd(
                q,
                kv_buffer,
                o,
                attn_metadata.cu_seqlens_q,
                None,  # kv_shuffled takes seq_lens/page_table, not CSR
                None,
                None,
                attn_metadata.max_seqlen_q,
                page_size=kv_buffer.shape[2],
                kv_layout="kv_shuffled",
                seq_lens=attn_metadata.context_lens[:B],
                page_table=attn_metadata.block_tables[:B],
                sm_scale=self.scale,
                causal=causal,
                q_scale=self._q_scale if q.element_size() == 1 else None,
                kv_scale=self._k_scale,
                return_lse=return_lse,
            )
        else:
            kv_buffer = kv_c_and_k_pe_cache.unsqueeze(2)
            paged_cu_seqlens_q = attn_metadata.cu_seqlens_q
            paged_kv_indptr = attn_metadata.kv_indptr
            paged_kv_indices = attn_metadata.kv_indices
            paged_kv_last_page_lens = attn_metadata.kv_last_page_lens
            max_q_len = attn_metadata.max_seqlen_q
            if self.is_sparse_mla:
                if attn_metadata.max_seqlen_q > 1:
                    # MTP verify: per-token layout with max_q_len=1.
                    # Persistent metadata is per-token (from _set_mla_persistent_worker_buffers_sparse_mtp).
                    # Cut to q's rows: the drafter's step 0 runs fewer than the
                    # padded running_tokens these are published for, and the
                    # DCP rebuild below plans from them.
                    paged_cu_seqlens_q = attn_metadata.sparse_cu_seqlens_q[: B + 1]
                    paged_kv_indptr = attn_metadata.sparse_kv_indptr
                    paged_kv_last_page_lens = attn_metadata.sparse_kv_last_page_lens[:B]
                    paged_kv_indices = attn_metadata.sparse_kv_indices
                    max_q_len = 1
                    # The persistent kernel reads q and writes o for every work
                    # item, so a plan over more rows than q holds runs past both.
                    # The MTP drafter's step 0 reuses this plan with the
                    # target's unpadded stream (#287), hence the check on q's
                    # own rows. Host ints only: no sync, safe under capture.
                    # DCP rebuilds the sparse_mtp_ plan per layer below.
                    planned_tokens = getattr(
                        attn_metadata, "sparse_mtp_num_tokens", None
                    )
                    if self.dcp_world_size == 1 and planned_tokens is not None:
                        assert planned_tokens <= B, (
                            f"sparse MTP plan covers {planned_tokens} query "
                            f"rows but q holds {B}: the decode would read q "
                            f"and write o past their ends"
                        )
                else:
                    # Non-MTP sparse decode: KV is packed per token at
                    # page_size=1, so last_page_len is 1 for every seq. Use the
                    # all-1s sparse buffer, NOT the dense per-block
                    # kv_last_page_lens (which makes the asm kernel over-read
                    # past the written sparse-index region -> illegal access).
                    paged_cu_seqlens_q = attn_metadata.cu_seqlens_q[: B + 1]
                    paged_kv_indptr = attn_metadata.sparse_kv_indptr[: B + 1]
                    paged_kv_indices = attn_metadata.sparse_kv_indices
                    paged_kv_last_page_lens = attn_metadata.sparse_kv_last_page_lens[:B]
                if self.dcp_world_size > 1:
                    # The indexer compacted this layer's owned top-k, so the
                    # real lengths are here, not in sparse_kv_indptr; `B` is a
                    # token count on both branches.
                    paged_kv_indptr = attn_metadata.dcp_sparse_kv_indptr[: B + 1]

            use_persistent_mode = self.decode_is_persistent()
            # Sparse DCP persistent decode rebuilds the work plan below from
            # the layer-local compact indptr; MTP verify is per-token q_len=1
            # rows and rebuilds into the sparse_mtp_ buffers.
            if self.is_sparse_mla and self.dcp_world_size > 1:
                use_persistent_mode = (
                    use_persistent_mode and self.sparse_dcp_metadata_rebuild
                )

            # Sparse layers in MTP verify use separate persistent metadata
            # (per-token, max_seqlen_qo=1) while dense layers use normal metadata
            # (max_seqlen_qo=2).
            is_sparse_mtp = self.is_sparse_mla and attn_metadata.max_seqlen_q > 1

            if self._should_rebuild_sparse_dcp_persistent_metadata(use_persistent_mode):
                self._rebuild_sparse_dcp_persistent_metadata(
                    attn_metadata,
                    q,
                    kv_buffer,
                    paged_cu_seqlens_q,
                    paged_kv_indptr,
                    paged_kv_last_page_lens,
                    self.dcp_kernel_num_heads,
                    work_prefix="sparse_mtp_" if is_sparse_mtp else "",
                )

            if not use_persistent_mode:
                work_meta_data = None
                work_indptr = None
                work_info_set = None
                reduce_indptr = None
                reduce_final_map = None
                reduce_partial_map = None
            elif is_sparse_mtp:
                work_meta_data = attn_metadata.sparse_mtp_work_meta_data
                work_indptr = attn_metadata.sparse_mtp_work_indptr
                work_info_set = attn_metadata.sparse_mtp_work_info_set
                reduce_indptr = attn_metadata.sparse_mtp_reduce_indptr
                reduce_final_map = attn_metadata.sparse_mtp_reduce_final_map
                reduce_partial_map = attn_metadata.sparse_mtp_reduce_partial_map
            else:
                work_meta_data = attn_metadata.work_meta_data
                work_indptr = attn_metadata.work_indptr
                work_info_set = attn_metadata.work_info_set
                reduce_indptr = attn_metadata.reduce_indptr
                reduce_final_map = attn_metadata.reduce_final_map
                reduce_partial_map = attn_metadata.reduce_partial_map

            # persistent lets metadata (reduce_partial_map) drive the split, so
            # 16 is inert; the non-persistent fallback (gfx942 DCP) still needs
            # the DCP-scaled split to keep the fp32 `logits` small (CUDA-graph OOM).
            num_kv_splits = (
                16 if use_persistent_mode else max(1, 16 // self.dcp_world_size)
            )

            # TODO refactor this
            if envs.ATOM_MLA_PAGE_SIZE is not None:
                page_size = envs.ATOM_MLA_PAGE_SIZE
            else:
                page_size = 1

            # DCP + MTP (max_q_len>1): KV is round-robin sharded across ranks, so
            # the intra-block causal mask must be applied on GLOBAL positions
            # g(j)=j*W+r. Pass the cprr params (g_kv_indptr + cp world/rank) so the
            # kernel selects the cprr variant and masks correctly. qlen=1 keeps the
            # plain path (single query sees all local KV -> no mask needed), and so
            # does a non-causal block (DSpark drafts bidirectionally: every query
            # legitimately sees every KV row, so there is no mask to place).
            cp_world_size = 1
            cp_rank = 0
            g_kv_indptr = None
            if self.dcp_world_size > 1 and max_q_len > 1 and causal:
                cp_world_size = self.dcp_world_size
                cp_rank = self.dcp_rank
                g_kv_indptr = getattr(attn_metadata, "g_kv_indptr", None)
                assert g_kv_indptr is not None, (
                    "MTP+DCP decode requires attn_metadata.g_kv_indptr; the "
                    "metadata builder / cudagraph-capture path must set it."
                )

            seg_kv_buffer_4d = kv_buffer.view(-1, page_size, 1, q.shape[-1])
            _, final_lse = mla_decode_fwd(
                q,
                seg_kv_buffer_4d,
                o,
                paged_cu_seqlens_q,
                paged_kv_indptr,
                paged_kv_indices,
                paged_kv_last_page_lens,
                max_q_len,
                page_size=page_size,
                # The seg/asm decode path runs with a single kv split; the
                # page_size=1 persistent path keeps 16 splits (metadata-derived).
                num_kv_splits=None if self.use_seg_mla else num_kv_splits,
                sm_scale=self.scale,
                work_meta_data=work_meta_data,
                work_indptr=work_indptr,
                work_info_set=work_info_set,
                reduce_indptr=reduce_indptr,
                reduce_final_map=reduce_final_map,
                reduce_partial_map=reduce_partial_map,
                q_scale=self._q_scale,
                kv_scale=self._k_scale,
                return_lse=return_lse,
                g_kv_indptr=g_kv_indptr,
                cp_world_size=cp_world_size,
                cp_rank=cp_rank,
                causal=causal,
            )

        o = self._restore_decode_query_heads(o, num_heads_q)
        if final_lse is not None:
            final_lse = self._restore_decode_query_heads(final_lse, num_heads_q)

        if return_lse:
            # Bound for a cross-rank combine rather than the bmm: materialise.
            return o.contiguous(), final_lse.contiguous()

        return self._v_up_proj_and_o_proj(o)

    def _write_kv(self, kv_cache, k_nope, k_rope, slot_mapping):
        """Write an already-roped k (kv_lora + rope) into the k-cache at
        ``slot_mapping``, in this layer's cache layout (shuffled, segmented or
        plain), with the per-op kernels. `k_rope` must already be
        rotary-embedded.

        The per-op writer of whole k rows: the dense (`not use_prefill_mla`)
        prefill and its recorded split (`_prefill_attend`), the PCP prefill
        materialising the full sequence's KV after the fused MLA kernel produced
        q_out on 1/pcp queries, and the per-op path of a drafter's context rows
        (`write_context_kv_latent`). The fused kernels write their own rows,
        in the same layouts: the absorbed path's RoPE + cache write
        (`fused_qk_rope_concat_and_cache_mla[_seg]`,
        `triton_fused_qk_rope_cat_and_cache_mla`) and the fused context write
        (`fused_mla_ctx_norm_rope_cache`).
        """
        if self.kv_shuffled:
            shuffled_cache = self._shuffled_kv_view(kv_cache)
            triton_cat_and_cache_mla(
                k_nope.view(-1, self.num_kv_heads, self.kv_lora_rank),
                k_rope.view(-1, self.num_kv_heads, self.qk_rope_head_dim),
                shuffled_cache,
                slot_mapping.flatten(),
                self._k_scale,
                apply_scale=True,
                shuffled_kv_cache=True,
            )
        elif self.use_seg_mla:
            # Write the KV cache in the segmented layout so the decode-phase
            # mla_decode_fwd (which reads seg layout) sees a consistent cache
            # for tokens written during prefill. kv_cache is flattened to
            # [num_blocks, page_size*(kv_lora_rank + qk_rope_head_dim)] so the
            # kernel derives page_size from stride(0).
            kv_cache_seg = self._seg_kv_cache_view(kv_cache)
            concat_and_cache_mla_seg(
                k_nope,
                k_rope.squeeze(1),
                kv_cache_seg,
                slot_mapping.flatten(),
                kv_cache_dtype=self.kv_cache_dtype,
                scale=self._k_scale,
            )
        else:
            concat_and_cache_mla(
                k_nope,
                k_rope.squeeze(1),
                kv_cache,
                slot_mapping.flatten(),
                kv_cache_dtype=self.kv_cache_dtype,
                scale=self._k_scale,
            )

    # One diagnostic line per outcome per process, not per layer: see the log
    # below. Two entries at most -- the first write necessarily takes the per-op
    # path (it is what moves the rope cache to the device), so logging only the
    # very first call would report a fusion that is in fact running.
    _ctx_kv_fusion_logged: ClassVar[set[bool]] = set()

    def write_context_kv_latent(
        self,
        kv_cache: torch.Tensor,
        kv_lora: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_a_layernorm: nn.Module,
    ) -> None:
        """Norm + RoPE + store raw latent rows at an explicit slot_mapping.

        A drafter that writes target-derived CONTEXT rows into its own paged
        cache (Kimi-K3 DSpark's ``write_context_kv``) has no query and no
        attn_metadata for those rows, so it cannot reach the cache through
        ``forward_impl``; it holds the raw ``kv_lora`` and the slots itself.
        This lives here rather than in the model so that the cache layouts stay
        with this class: the fused path writes the rows itself
        (``fused_mla_ctx_norm_rope_cache``), the per-op path through
        ``_write_kv``.

        ``kv_lora`` is ``[N, kv_lora_rank + qk_rope_head_dim]`` straight off the
        projection -- normally the strided ``[..., q_lora_rank:]`` half of a
        fused q/kv projection, which both paths below read without copying.
        """
        use_fused = self._ctx_kv_fusion_enabled and (
            # A plain [num_blocks, block_size, entry] cache (a per-token cache
            # is that with block_size 1). The empty pre-allocation every layer
            # holds before allocate_kv_cache fails here too, so a premature
            # write still aborts in the per-op kernels rather than scribbling.
            kv_cache.dim() == 3
            and kv_cache.shape[-1] == self.kv_lora_rank + self.qk_rope_head_dim
            and kv_cache.stride(-1) == 1
            and kv_lora.dim() == 2
            and kv_lora.stride(-1) == 1
            # get_rope leaves cos/sin on the host until its first forward, which
            # also casts them to the activation dtype. Until that has happened
            # the kernel cannot read them (and would read fp32 where the per-op
            # path reads bf16), so the first write of a layer takes the per-op
            # path and moves them; every later one fuses.
            and self.rotary_emb.cos_cache.device == kv_cache.device
            # The fused kernel inlines ATOM RMSNorm's math; a Gemma-style norm
            # (x * (1 + w)) or any other flavour must keep calling its module.
            and isinstance(kv_a_layernorm, RMSNorm)
        )
        # Every rejection above is silent and per call, so a layout the kernel
        # does not recognise would otherwise leave the fusion inert with nothing
        # in the log to say so. One line, first write of the process.
        if use_fused not in MLAAttention._ctx_kv_fusion_logged:
            MLAAttention._ctx_kv_fusion_logged.add(use_fused)
            logger.info(
                "MLA context-row KV write: %s (ATOM_DSPARK_FUSED_CTX_KV=%d, "
                "cache %s %s, kv_lora %s)",
                "FUSED" if use_fused else "per-op",
                int(envs.ATOM_DSPARK_FUSED_CTX_KV),
                tuple(kv_cache.shape),
                kv_cache.dtype,
                tuple(kv_lora.shape),
            )
        if use_fused:
            fused_mla_ctx_norm_rope_cache(
                kv_lora,
                kv_a_layernorm.weight,
                positions,
                self.rotary_emb.cos_cache,
                self.rotary_emb.sin_cache,
                slot_mapping.flatten(),
                kv_cache,
                self._k_scale_device,
                kv_a_layernorm.eps,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                self.rotary_emb.is_neox_style,
                # An "auto" cache is a straight copy in aiter's kAuto branch and
                # ignores _k_scale entirely; only fp8 dequant-scales the store.
                self.kv_cache_dtype.startswith("fp8"),
            )
            return

        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c = kv_a_layernorm(kv_c)
        # RoPE the positional lane only -- there is no query on the context
        # path. The rope kernel is 2-component (rotates query AND key, in place
        # on the rotary_dim views) and the YaRN variant
        # (DeepseekScalingRotaryEmbedding) declares `key` as a REQUIRED
        # positional, unlike the base class whose `forward_native` takes it as
        # optional. So pass a throwaway for the query side, exactly as
        # deepseek_v2 does for its own k-only rope under PCP.
        k_pe = k_pe.view(-1, 1, self.qk_rope_head_dim)
        _, k_pe = self.rotary_emb(positions, torch.empty_like(k_pe), k_pe)
        self._write_kv(kv_cache, kv_c, k_pe, slot_mapping)

    def _prefill_q(
        self,
        q: torch.Tensor,
        q_scale: torch.Tensor | None,
        k_rope: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """A dense prefill's query, with RoPE applied (``k_rope`` in place)."""
        # QREP: q_proj emits the whole DCP-group head set, but dense prefill
        # needs only this rank's heads: its MHA path never gathers q, so there
        # is no AllGather Q for QREP to remove here.
        proj = self._local_q_proj() if self.qrep_enabled else self.q_proj
        prefill_q = proj(q, x_scale=q_scale).view(-1, self.num_heads, self.qk_head_dim)
        prefill_q_pe = prefill_q[..., self.qk_nope_head_dim :]
        self.rotary_emb(positions, prefill_q_pe, k_rope)
        return prefill_q

    # ---- Dense prefill split for token graphs: the head (Q projection, the
    # new tokens' kv_b_proj and FP8 quantization) is sized by the rows alone,
    # so a token graph records it; only the KV write and the attention break.

    def records_prefill_split(self) -> bool:
        """Whether this forward runs `forward_prefill_split`: a prefill
        token-graph recording, or the capture's warmup forward before it
        (`prefill_token_graph_capture`, which a KDA layer's split reads too)."""
        return (
            self.split_prefill_recording
            and prefill_token_graph_capture()
            and self.prefill_split_supported()
        )

    def prefill_split_supported(self) -> bool:
        """Dense, no ``o_proj`` inside, no PCP group of more than one rank (a
        group of one shards nothing), and the plain ``kv_b_proj`` the eager
        prefill uses: under ``ATOM_USE_TRITON_GEMM`` a prefill without a cached
        prefix takes the fused GEMM + split + cat instead, which the recorded
        head would not. Kimi records no token graphs unless every MLA layer of
        its own passes (`supports_token_graph`)."""
        return (
            not self.is_sparse_mla
            and isinstance(self.o_proj, nn.Identity)
            and not (pcp_is_enabled() and get_pcp_world_size() > 1)
            and not use_triton_gemm()
        )

    def forward_prefill_split(
        self,
        q: torch.Tensor,
        q_scale: torch.Tensor | None,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        positions: torch.Tensor,
        layer_name: str,
    ) -> torch.Tensor:
        """A dense prefill as a token graph records it: the head lands in the
        graph, the KV write and the attention break (`_mla_prefill_core`)."""
        prefill_q = self._prefill_q(q, q_scale, k_rope, positions)
        prefill_q, k_new, v_new, quant_k_rope = self._new_token_kv(
            prefill_q, k_nope, k_rope
        )
        # A bucket's pad rows are not zeros (the regions' outputs there are
        # don't-care): the FP8 descales must see the live row count, which
        # every replay reads in place. Every FP8 attention of the step takes
        # these, the cached prefix's too.
        num_rows = pass_scheduled_tokens_gpu(prefill_q.shape[0])
        assert (
            num_rows is not None or not self._fp8_mha_ok
        ), "a recorded FP8 prefill needs the step's row count"
        q_fp8, new_kv_fp8, kv_out_scales = self._quantize_new_tokens(
            prefill_q, k_new, v_new, quant_k_rope, num_rows=num_rows
        )
        q8 = k8 = v8 = fp8_scales = None
        if q_fp8 is not None:
            (q8, q_descale), (k8, v8, k_descale, v_descale) = q_fp8, new_kv_fp8
            fp8_scales = (q_descale, k_descale, v_descale, *kv_out_scales)
        out = _mla_prefill_core(
            prefill_q, k_new, v_new, k_nope, k_rope, q8, k8, v8, fp8_scales, layer_name
        )
        return out.flatten(start_dim=-2)

    def _prefill_attend(
        self,
        prefill_q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        q8: torch.Tensor | None,
        k8: torch.Tensor | None,
        v8: torch.Tensor | None,
        fp8_scales: tuple[torch.Tensor, ...] | None,
    ) -> torch.Tensor:
        """The KV write and `forward_impl`'s attention on the live step:
        ``[T, heads, v_head_dim]``. The recording's dummy step touches no KV
        and hands back zeros, so its warmup forward runs the rest of the layer
        on finite rows."""
        fwd_ctx = get_forward_context()
        if fwd_ctx.context.is_dummy_run:
            return prefill_q.new_zeros(
                (prefill_q.shape[0], self.num_heads, self.v_head_dim)
            )
        attn_metadata = fwd_ctx.attn_metadata
        ctx_gathers = self._dcp_take_prefetched(attn_metadata)
        kv_cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"].k_cache
        if kv_cache.numel() > 0:
            self._write_kv(kv_cache, k_nope, k_rope, attn_metadata.slot_mapping)
        q_fp8 = new_kv_fp8 = kv_out_scales = None
        if fp8_scales is not None:
            q_descale, k_descale, v_descale, gather_k, gather_v = fp8_scales
            q_fp8 = (q8, q_descale)
            new_kv_fp8 = (k8, v8, k_descale, v_descale)
            kv_out_scales = (gather_k, gather_v)
        chunk_meta = getattr(attn_metadata, "mla_chunk_meta", None)
        if attn_metadata.has_cached and chunk_meta is not None:
            output = self._chunked_prefill_attention(
                prefill_q,
                k_new,
                v_new,
                q_fp8,
                new_kv_fp8,
                kv_out_scales,
                kv_cache,
                attn_metadata,
                chunk_meta,
                gather_ready=self._dcp_prefetch_ready(attn_metadata, chunk_meta),
                ctx_gathers=ctx_gathers,
            )
        elif attn_metadata.has_cached:
            output = self._forward_prefill_cached_single_pass(
                prefill_q,
                kv_cache,
                attn_metadata,
                q_fp8=q_fp8,
                kv_out_scales=kv_out_scales,
            )
        else:
            output = self._flash_attn_prefill(
                prefill_q,
                k_new,
                v_new,
                cu_seqlens_q=attn_metadata.cu_seqlens_q,
                cu_seqlens_k=attn_metadata.cu_seqlens_k,
                max_seqlen_q=attn_metadata.max_seqlen_q,
                max_seqlen_k=attn_metadata.max_seqlen_k,
                min_seqlen_q=attn_metadata.min_seqlen_q,
                dropout_p=attn_metadata.dropout_p,
                causal=True,
                q_fp8=q_fp8,
                kv_fp8=new_kv_fp8,
            )
        # The single pass returns its rows with the heads flattened.
        return output.view(-1, self.num_heads, self.v_head_dim)

    def forward_impl(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        positions: torch.Tensor = None,
        q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # kv_cache = self.kv_cache
        forward_context: ForwardContext = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        context = forward_context.context
        use_prefill_mla = self.is_sparse_mla and attn_metadata.run_sparse
        if forward_context.context.is_dummy_run:
            if self.is_sparse_mla and self.dcp_world_size > 1 and context.is_prefill:
                self._hold_dcp_sparse_prefill_scratch(q.shape[0], q.device)
            output_shape = list(q.shape)
            atom_config = get_current_atom_config()
            output_shape[-1] = _mla_output_width(
                self, atom_config.hf_config.hidden_size
            )
            output_dtype = atom_config.torch_dtype
            output = torch.empty(output_shape, dtype=output_dtype, device=q.device)
            return output
        kv_cache_data = forward_context.kv_cache_data
        kv_cache = kv_cache_data[f"layer_{self.layer_num}"].k_cache

        if context.is_prefill and not use_prefill_mla:
            ctx_gathers = self._dcp_take_prefetched(attn_metadata)
            prefill_q = self._prefill_q(q, q_scale, k_rope, positions)
            if kv_cache.numel() > 0:
                self._write_kv(kv_cache, k_nope, k_rope, attn_metadata.slot_mapping)

            if attn_metadata.has_cached:
                # Shuffled KV takes either path too: the builder gives the chunked
                # path block-granular per-chunk CSR, and the single-pass path a
                # full-context one.
                chunk_meta = getattr(attn_metadata, "mla_chunk_meta", None)
                if chunk_meta is not None:
                    output = self._forward_prefill_cached_chunked(
                        prefill_q,
                        k_nope,
                        k_rope,
                        kv_cache,
                        attn_metadata,
                        chunk_meta,
                        ctx_gathers,
                    )
                else:
                    output = self._forward_prefill_cached_single_pass(
                        prefill_q, kv_cache, attn_metadata, k_nope, k_rope
                    )
            else:
                output = self._forward_prefill_mha(
                    prefill_q, k_nope, k_rope, kv_cache, attn_metadata
                )
        else:
            # DCP Query Replication (QREP): decode produces the full group-head
            # query locally so it can skip the AllGather Q below. Correctness holds
            # even when use_qrep is False (group=False slices back to per-rank heads
            # and the AG path runs as before); use_qrep only toggles the optimization.
            # Sparse prefill joins under ATOM_DCP_PREFILL_QREP (see qrep_for_step).
            # A "kv" prefill attends only this rank's heads.
            use_qrep = qrep_for_step(
                self.qrep_enabled,
                self.use_seg_mla,
                context.is_prefill,
                context.is_prefill
                and self.dcp_prefill_qrep
                and attn_metadata.dcp_sparse_prefill_kv is None,
            )
            q_out_prestored = None
            absorb_into_q_out = (
                use_qrep
                and context.is_prefill
                and self._absorb_into_q_out(kv_cache, attn_metadata.dtype_q)
            )
            if absorb_into_q_out:
                q_nope, q_rope = self._q_proj_and_k_up_proj(
                    q, x_scale=q_scale, group=use_qrep, k_up_proj=False
                )
            elif (
                self._decode_q_writer is not None
                and (
                    pre := self._decode_q_writer.prepare(
                        self,
                        q=q,
                        q_scale=q_scale,
                        k_nope=k_nope,
                        k_rope=k_rope,
                        positions=positions,
                        kv_cache=kv_cache,
                        attn_metadata=attn_metadata,
                        use_qrep=use_qrep,
                    )
                )
                is not None
            ):
                if pre.rope_cache_done:
                    # The writer also wrote the RoPE slice and the KV cache, on
                    # pure decode: only the decode attention is left.
                    return self._forward_decode(pre.q_out, kv_cache, attn_metadata)
                q_nope, q_rope, q_out_prestored = pre.q_nope, pre.q_rope, pre.q_out
            else:
                q_nope, q_rope = self._q_proj_and_k_up_proj(
                    q, x_scale=q_scale, group=use_qrep
                )

            # ---- Prefill Context Parallel --------------------------------
            # q is this rank's 1/pcp queries, so q_out is naturally 1/pcp. But
            # the k-cache must hold the FULL sequence (every rank keeps full KV).
            # The fused MLA kernel below couples q_out with the k-write on one
            # token count, so under PCP it runs on the owned slots (q_out is
            # correct; its k-write is throwaway) and the full k-cache is written
            # afterwards from the all-gathered k. Gather the raw (un-roped) k and
            # key positions BEFORE the fused kernel ropes k in place.
            pcp = (
                pcp_is_enabled()
                and context.is_prefill
                and not context.is_dummy_run
                and use_prefill_mla
            )
            if pcp:
                pcp_ws = get_pcp_world_size()
                n_real = attn_metadata.slot_mapping.shape[0]
                k_nope_full, k_rope_full, positions_full = (
                    g[:n_real]
                    for g in pcp_allgather_rerange_many(
                        [k_nope, k_rope, positions], pcp_ws
                    )
                )
                write_slot_mapping = attn_metadata.slot_mapping_owned
            else:
                write_slot_mapping = attn_metadata.slot_mapping

            if q_out_prestored is not None:
                q_out = q_out_prestored
            elif self.use_seg_mla:
                # Seg path: allocate q_out with a padded last dim so each head row
                # has a 768-byte stride (required by the gfx1250 decode asm). The
                # kernel only writes the first kv_lora_rank + qk_rope_head_dim
                # columns; the padding tail is left untouched and never read.
                q_out = torch.empty(
                    (
                        q_nope.shape[0],
                        self.num_heads,
                        _MLA_Q_OUT_PADDED_DIM,
                    ),
                    dtype=attn_metadata.dtype_q,
                    device=q_nope.device,
                )
            elif self._fused_q_head_pad:
                # Allocate at the width the MLA kernels dispatch on, zeroed so
                # the dead lanes match what F.pad used to produce, and let the
                # fused write below fill the real-head slice in place. `q_out`
                # therefore reaches attention already padded.
                q_out = torch.zeros(
                    (
                        q_nope.shape[0],
                        self.padded_num_heads,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                    ),
                    dtype=attn_metadata.dtype_q,
                    device=q_nope.device,
                )
            else:
                q_out = torch.empty(
                    (
                        q_nope.shape[0],
                        self.qrep_num_heads if use_qrep else self.num_heads,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                    ),
                    dtype=attn_metadata.dtype_q,
                    device=q_nope.device,
                )
            # What the fused writer fills: the real heads only. Under
            # `_fused_q_head_pad` that is a slice of the padded buffer above,
            # reached through the kernel's runtime q_out strides.
            q_out_write = (
                q_out[:, : self.num_heads] if self._fused_q_head_pad else q_out
            )
            if kv_cache.numel() > 0:
                if self.kv_shuffled:
                    shuffled_cache = self._shuffled_kv_view(kv_cache)
                    triton_fused_qk_rope_cat_and_cache_mla(
                        q_nope,
                        q_rope,
                        k_nope.view(-1, self.num_kv_heads, self.kv_lora_rank),
                        k_rope.view(-1, self.num_kv_heads, self.qk_rope_head_dim),
                        shuffled_cache,
                        write_slot_mapping,
                        positions,
                        self.rotary_emb.cos_cache,
                        self.rotary_emb.sin_cache,
                        self._k_scale,
                        self.rotary_emb.is_neox_style,
                        num_decode_toks_for_zeros=0,
                        apply_scale=True,
                        q_out=q_out,
                        shuffled_kv_cache=True,
                        q_nope_prestored=q_out_prestored is not None,
                    )
                elif self.use_seg_mla and self.dcp_world_size <= 1:
                    kv_cache_seg = self._seg_kv_cache_view(kv_cache)
                    fused_qk_rope_concat_and_cache_mla_seg(
                        q_nope,
                        q_rope,
                        k_nope,
                        k_rope,
                        # Flat seg layout: [num_blocks, page_size*(kv_lora + pe)].
                        kv_cache_seg,
                        q_out,
                        write_slot_mapping,
                        self._k_scale,
                        self._q_scale,
                        positions,
                        self.rotary_emb.cos_cache,
                        self.rotary_emb.sin_cache,
                        is_neox=self.rotary_emb.is_neox_style,
                    )
                else:
                    # DCP: q_out is head all-gathered, so every rank must compute
                    # Q RoPE for all tokens (incl. slot=-1 non-owned). Non-DCP
                    # keeps the default (early-return on padded tokens).
                    fused_qk_rope_concat_and_cache_mla(
                        # Absorbing into q_out, this op is wanted only for the
                        # rope half and the KV write: a one-row stand-in keeps
                        # it off q_nope, and the absorb below overwrites the
                        # nope half it stores. shortcut: that nope store is one
                        # wasted FP8 q_out[..., :L] write; drop it once the
                        # absorb kernel also writes the rope half, or aiter's
                        # q_nope_prestored writer runs off gfx1250.
                        (
                            q_rope.new_empty(self.kv_lora_rank).expand(
                                *q_rope.shape[:2], -1
                            )
                            if absorb_into_q_out
                            else q_nope
                        ),
                        q_rope,
                        k_nope,
                        k_rope,
                        kv_cache.view(
                            kv_cache.shape[0],
                            -1,
                            self.kv_lora_rank + self.qk_rope_head_dim,
                        ),
                        q_out_write,
                        write_slot_mapping,
                        self._k_scale,
                        self._q_scale,
                        positions,
                        self.rotary_emb.cos_cache,
                        self.rotary_emb.sin_cache,
                        is_neox=self.rotary_emb.is_neox_style,
                        is_nope_first=True,
                        compute_all_q_rope=self.dcp_world_size > 1,
                    )
                    if absorb_into_q_out:
                        fused_bf16_bmm_cat_quant_pad_mla(
                            q_nope.transpose(0, 1),
                            self.W_K_qrep.transpose(1, 2),
                            None,
                            self._q_scale,
                            out=q_out_write,
                        )
                # q_out = self.fused_kv_bmm(q, q_scale, k_nope, k_rope, positions, kv_cache, attn_metadata)

                if pcp:
                    # Complete the full k-cache: rope the gathered full k (in
                    # place) then write every real slot, overwriting the fused
                    # kernel's throwaway owned-slot write. The rope kernel is
                    # 2-component and needs a non-None partner, so pass a
                    # throwaway query of matching length.
                    self.rotary_emb(
                        positions_full, k_rope_full, torch.empty_like(k_rope_full)
                    )
                    self._write_kv(
                        kv_cache,
                        k_nope_full,
                        k_rope_full,
                        attn_metadata.slot_mapping,
                    )

            if context.is_prefill:
                if self.is_sparse_mla and self.dcp_world_size > 1:
                    output = self._dcp_sparse_prefill(
                        q_out, kv_cache, attn_metadata, use_qrep
                    )
                else:
                    output = self._forward_prefill_mla(
                        q_out,
                        kv_cache,
                        attn_metadata,
                        q_prepadded=self._fused_q_head_pad,
                    )
            elif self.dcp_world_size > 1:
                output = self._dcp_decode(q_out, kv_cache, attn_metadata, use_qrep)
            else:
                output = self._forward_decode(
                    q_out,
                    kv_cache,
                    attn_metadata,
                    q_prepadded=self._fused_q_head_pad,
                )

        return output

    def forward_decode_q_out(
        self, q_out: torch.Tensor, prepadded: bool = False, back=None
    ) -> torch.Tensor:
        """``forward_impl``'s dense decode from its ``q_out`` on: the caller
        has produced q_out and written the step's KV-cache entries exactly as
        ``_q_proj_and_k_up_proj`` and ``fused_qk_rope_concat_and_cache_mla``
        do (the Kimi-K3 mono MLA absorb, ``mla_absorb_gfx1250``) -- for the
        DCP group's heads under QREP, else this rank's, padded where
        ``_fused_q_head_pad`` folds the pad in. ``prepadded`` (DCP): q_out is
        already at ``dcp_kernel_num_heads``, the pad heads zero, as
        ``_pad_decode_query_heads`` would leave it. ``back`` (DCP only):
        ``_dcp_decode``'s, the decode's partials to the attention output."""
        forward_context: ForwardContext = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        kv_cache = forward_context.kv_cache_data[f"layer_{self.layer_num}"].k_cache
        if self.dcp_world_size > 1:
            use_qrep = qrep_for_step(
                self.qrep_enabled,
                self.use_seg_mla,
                False,
                envs.ATOM_DCP_PREFILL_QREP,
            )
            if back is None:
                return self._dcp_decode(
                    q_out, kv_cache, attn_metadata, use_qrep, q_prepadded=prepadded
                )
            return self._dcp_decode(
                q_out,
                kv_cache,
                attn_metadata,
                use_qrep,
                q_prepadded=prepadded,
                back=back,
            )
        if back is not None:
            raise ValueError("the back half takes the DCP decode's partials")
        return self._forward_decode(
            q_out,
            kv_cache,
            attn_metadata,
            q_prepadded=self._fused_q_head_pad,
        )

    def forward(
        self,
        query: torch.Tensor,  # query in unified attn
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        kv_cache: torch.Tensor = None,
        attn_metadata=None,
        positions: torch.Tensor = None,
        q_scale: torch.Tensor | None = None,
        output: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.forward_impl(
            q=query,
            k_nope=k_nope,
            k_rope=k_rope,
            positions=positions,
            q_scale=q_scale,
        )


@triton.jit(do_not_specialize=["OUT_NUMEL", "TOKEN_ROWS", "KV_INDICES_NUMEL"])
def _convert_req_index_to_global_index_kernel(
    qo_indptr,  # int32 [num_requests]
    kv_indptr,  # int32 [num_requests+1]
    page_kv_indptr,  # int32 [num_requests+1]
    kv_indices,  # int32 [num_requests * max_num_blocks_per_req]
    token_indices_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    out_kv_indices,  # int32
    # Fixed top-k/tile geometry; runtime bounds retain all safety masks.
    NUM_TOPK_TOKENS: tl.constexpr,
    OUT_NUMEL,
    TOKEN_ROWS,
    KV_INDICES_NUMEL,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tile width along columns
    # strides (in elements)
    ti_stride0,
    ti_stride1,
):
    # program_id(0) -> batch_id (row)
    # program_id(1) -> tile index along columns
    batch_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    # Each program covers BLOCK_N consecutive columns
    indice_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load request id for this token (no mask: grid is exact)
    kv_start = tl.load(kv_indptr + batch_id)
    kv_end = tl.load(kv_indptr + batch_id + 1)
    out_kv_start = tl.load(page_kv_indptr + batch_id)
    # This request OWNS only [out_kv_start, out_kv_end); the output is packed
    # by page_kv_indptr, so anything past it belongs to request batch_id + 1.
    out_kv_end = tl.load(page_kv_indptr + batch_id + 1)
    kv_len = kv_end - kv_start
    qo_start = tl.load(qo_indptr + batch_id)
    qo_end = tl.load(qo_indptr + batch_id + 1)

    for token_id in range(qo_start, qo_end):
        # Load token indices for this tile
        ti_ptr = token_indices_ptr + token_id * ti_stride0 + indice_id * ti_stride1
        valid_token_row = (token_id >= 0) & (token_id < TOKEN_ROWS)
        tok = tl.load(ti_ptr, mask=valid_token_row, other=-1)  # int32

        # Split masks: store_mask = column-valid, load_mask adds tok-bound
        # guard to prevent OOB GPU fault (masked load yields 0 = valid page).
        valid_col_mask = (indice_id < kv_len) & (indice_id < NUM_TOPK_TOKENS)
        kv_offset = kv_start + tok
        load_mask = (
            valid_token_row
            & valid_col_mask
            & (tok >= 0)
            & (tok < kv_len)
            & (kv_offset >= 0)
            & (kv_offset < KV_INDICES_NUMEL)
        )
        out_val = tl.load(
            kv_indices + kv_offset,
            mask=load_mask,
            other=0,
        )
        out_val = tl.where(out_val >= 0, out_val, 0)

        # Store results
        out_offset = out_kv_start + indice_id
        # `valid_col_mask` bounds the column by kv_len, which counts entries on
        # the INPUT side; it is not the width of this request's output region.
        # A pooled selection makes the two diverge -- the row is padded out to
        # `round_up(index_topk + kpool - 1, 128)` columns while the region holds
        # at most `index_topk + kpool - 1` -- and a long context makes kv_len
        # exceed both, so every column stores. The surplus columns are the top-k
        # padding, -1, which `tl.where(out_val >= 0, ...)` turns into cache slot
        # 0 and writes over the START of request batch_id + 1. OUT_NUMEL only
        # catches the final request, so the corruption is silent for the rest.
        store_mask = (
            valid_token_row
            & valid_col_mask
            & (out_offset >= 0)
            & (out_offset < out_kv_end)
            & (out_offset < OUT_NUMEL)
        )
        out_ptr_ij = out_kv_indices + out_offset
        tl.store(
            out_ptr_ij,
            out_val,
            mask=store_mask,
        )


def triton_convert_req_index_to_global_index(
    qo_indptr: torch.Tensor,  # int32 [num_tokens + 1]
    kv_indptr: torch.Tensor,  # int32 [num_tokens + 1]
    page_kv_indptr: torch.Tensor,  # int32 [num_tokens + 1]
    kv_indices: torch.Tensor,  # int32 [total_kv_seqlen]
    token_indices: torch.Tensor,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    BLOCK_SIZE: int = 1,  # page_block_size = 1 for now
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 128,  # tile width along columns
    out: torch.Tensor | None = None,
):
    """
    out[token_id, indice_id] =
        block_table[req_id[token_id],
            token_indices[token_id, indice_id] // BLOCK_SIZE] * BLOCK_SIZE
        + token_indices[token_id, indice_id] % BLOCK_SIZE

    Invalid metadata is mapped to cache slot 0 so it cannot become a negative
    or out-of-range address in the downstream assembly MLA kernel.
    """
    assert kv_indices.dtype == torch.int32
    assert token_indices.dtype == torch.int32
    assert token_indices.shape[1] == NUM_TOPK_TOKENS
    assert (
        NUM_TOPK_TOKENS % BLOCK_N == 0
    ), f"NUM_TOPK_TOKENS ({NUM_TOPK_TOKENS}) must be divisible by BLOCK_N ({BLOCK_N})"

    # DP attention can expose transient local/global metadata length skew.
    # Launch only rows represented by every indptr; otherwise the kernel reads
    # qo/page indptr one row past its allocation before payload guards apply.
    num_batch = min(
        qo_indptr.shape[0] - 1,
        kv_indptr.shape[0] - 1,
        page_kv_indptr.shape[0] - 1,
    )
    tiles_per_row = NUM_TOPK_TOKENS // BLOCK_N

    # Ensure contiguous tensors on the same device
    qo_indptr_c = qo_indptr[: num_batch + 1].contiguous()
    kv_indptr_c = kv_indptr[: num_batch + 1].contiguous()
    kv_indices_c = kv_indices.contiguous()
    token_indices_c = token_indices.contiguous()
    page_kv_indptr_c = page_kv_indptr[: num_batch + 1].contiguous()
    # Sparse output is packed by page_kv_indptr.  Its workspace upper bound is
    # rows * topk, not the dense kv_indices length.
    total_out = num_batch * NUM_TOPK_TOKENS
    new_kv_indices = _sparse_index_workspace(
        out,
        total_out,
        device=token_indices.device,
        name="triton_convert_req_index_to_global_index",
    )

    # Strides in elements
    ti_stride0, ti_stride1 = token_indices_c.stride()

    # Exact 2D grid: tokens x column tiles
    grid = (num_batch, tiles_per_row)

    _convert_req_index_to_global_index_kernel[grid](
        qo_indptr_c,
        kv_indptr_c,
        page_kv_indptr_c,
        kv_indices_c,
        token_indices_c,
        new_kv_indices,
        # shapes / constexprs
        NUM_TOPK_TOKENS,
        new_kv_indices.numel(),
        token_indices_c.shape[0],
        kv_indices_c.numel(),
        BLOCK_SIZE,
        BLOCK_N,
        # strides
        ti_stride0,
        ti_stride1,
    )
    return new_kv_indices


@triton.jit(do_not_specialize=["OUT_NUMEL", "NUM_REQ"])
def _convert_req_index_to_global_index_dsa_prefill_kernel(
    dsa_qo_indptr,  # int32 [num_tokens + 1]
    dsa_kv_indptr,  # int32 [num_tokens + 1]
    batch_id_per_q_token,  # int32 [num_tokens]
    topk_indices,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    block_table,  # int32 [num_req, max_num_blocks_per_req]
    cu_seqlens_k,  # int32 [num_req + 1]
    row_starts,  # optional int32 [num_tokens], gathered-key base of each row
    out_kv_indices,  # int32
    # Fixed top-k/tile geometry; runtime bounds retain all safety masks.
    NUM_TOPK_TOKENS: tl.constexpr,
    OUT_NUMEL,
    NUM_REQ,
    MAX_NUM_BLOCKS_PER_REQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tile width along columns
    # strides (in elements)
    ti_stride0: tl.int64,  # topk_indices stride 0
    ti_stride1: tl.constexpr,  # topk_indices stride 1
    bt_stride0: tl.int64,  # block_table stride 0
    bt_stride1: tl.constexpr,  # block_table stride 1
    rs_stride: tl.int64,
):
    token_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    col_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)

    req_id = tl.load(batch_id_per_q_token + token_id)  # int32
    valid_req = (req_id >= 0) & (req_id < NUM_REQ)

    kv_start = tl.load(dsa_kv_indptr + token_id)
    kv_end = tl.load(dsa_kv_indptr + token_id + 1)
    kv_len = kv_end - kv_start

    # Load token indices for this tile
    indice = tl.load(
        topk_indices + token_id * ti_stride0 + col_id * ti_stride1
    )  # int32
    req_kv_start = tl.load(cu_seqlens_k + req_id, mask=valid_req, other=0)
    req_kv_end = tl.load(cu_seqlens_k + req_id + 1, mask=valid_req, other=0)
    req_kv_len = req_kv_end - req_kv_start

    # A direct FP8 prefill consumer receives gathered-key column IDs. Fold
    # the request-base subtraction into this mapping rather than rewriting
    # the entire top-k tensor first. Existing consumers supply local IDs.
    seq_token_idx = indice
    if row_starts is not None:
        seq_token_idx -= tl.load(row_starts + token_id * rs_stride)
    block_id = seq_token_idx // PAGE_SIZE
    inblock_offset = seq_token_idx % PAGE_SIZE

    # Guard block_table access
    out_offset = kv_start + col_id
    store_mask = (
        (col_id < kv_len)
        & (col_id < NUM_TOPK_TOKENS)
        & (out_offset >= 0)
        & (out_offset < OUT_NUMEL)
    )
    valid_mask = (
        valid_req
        & store_mask
        & (indice >= 0)
        & (seq_token_idx >= 0)
        & (seq_token_idx < req_kv_len)
        & (block_id >= 0)
        & (block_id < MAX_NUM_BLOCKS_PER_REQ)
    )
    physical_block = tl.load(
        block_table + req_id * bt_stride0 + block_id * bt_stride1,
        mask=valid_mask,
        other=-1,
    )
    physical_valid = valid_mask & (physical_block >= 0)
    out_val = tl.where(physical_valid, physical_block * PAGE_SIZE + inblock_offset, 0)

    # Store results
    out_ptr_ij = out_kv_indices + out_offset
    tl.store(
        out_ptr_ij,
        out_val,
        mask=store_mask,
    )


def triton_convert_req_index_to_global_index_dsa_prefill(
    dsa_qo_indptr: torch.Tensor,  # int32 [num_tokens + 1]
    dsa_kv_indptr: torch.Tensor,  # int32 [num_tokens + 1]
    batch_id_per_q_token: torch.Tensor,  # int32 [num_tokens]
    topk_indices: torch.Tensor,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    block_table: torch.Tensor,  # int32 [num_req, max_num_blocks_per_req]
    cu_seqlens_k: torch.Tensor,  # int32 [num_req + 1]
    # dsa_kv_indices: torch.Tensor,  # int32 [total_kv_seqlen]           -->>>     output for this kernel
    PAGE_SIZE: int = 1,
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 1024,  # tile width along columns
    out: torch.Tensor | None = None,
    row_starts: torch.Tensor | None = None,
):
    """Map request-local top-k IDs to packed physical slots. If `row_starts`
    is supplied, input IDs instead address gathered keys and each row's base
    is subtracted in the same kernel. Negative IDs remain invalid.
    """
    assert topk_indices.shape[1] == NUM_TOPK_TOKENS
    assert (
        NUM_TOPK_TOKENS % BLOCK_N == 0
    ), f"NUM_TOPK_TOKENS ({NUM_TOPK_TOKENS}) must be divisible by BLOCK_N ({BLOCK_N})"

    num_tokens = min(
        dsa_qo_indptr.shape[0] - 1,
        dsa_kv_indptr.shape[0] - 1,
        batch_id_per_q_token.shape[0],
        topk_indices.shape[0],
    )
    dsa_qo_indptr = dsa_qo_indptr[: num_tokens + 1]
    dsa_kv_indptr = dsa_kv_indptr[: num_tokens + 1]
    batch_id_per_q_token = batch_id_per_q_token[:num_tokens]
    topk_indices = topk_indices[:num_tokens]
    if row_starts is not None and (
        row_starts.ndim != 1
        or row_starts.shape[0] < num_tokens
        or row_starts.dtype != torch.int32
        or row_starts.device != topk_indices.device
    ):
        raise ValueError("row_starts must be int32 [num_tokens] on the index device")
    tiles_per_row = NUM_TOPK_TOKENS // BLOCK_N

    total_out = num_tokens * NUM_TOPK_TOKENS
    new_kv_indices = _sparse_index_workspace(
        out,
        total_out,
        device=topk_indices.device,
        name="triton_convert_req_index_to_global_index_dsa_prefill",
    )
    num_req = min(block_table.shape[0], cu_seqlens_k.shape[0] - 1)
    max_num_blocks_per_req = block_table.shape[1]

    # Strides in elements
    ti_stride0, ti_stride1 = topk_indices.stride()
    bt_stride0, bt_stride1 = block_table.stride()

    grid = (num_tokens, tiles_per_row)

    _convert_req_index_to_global_index_dsa_prefill_kernel[grid](
        dsa_qo_indptr,
        dsa_kv_indptr,
        batch_id_per_q_token,
        topk_indices,
        block_table,
        cu_seqlens_k,
        row_starts,
        new_kv_indices,
        # shapes / constexprs
        NUM_TOPK_TOKENS,
        new_kv_indices.numel(),
        num_req,
        max_num_blocks_per_req,
        PAGE_SIZE,
        BLOCK_N,
        # strides
        ti_stride0,
        ti_stride1,
        bt_stride0,
        bt_stride1,
        row_starts.stride(0) if row_starts is not None else 0,
    )
    return new_kv_indices


@triton.jit
def _gather_kv_indices_sparse_kernel(
    sparse_kv_indptr,
    batch_id_per_q_token,
    topk_indices,
    kv_indices,
    kv_indptr,
    out_kv_indices,
    NUM_TOPK_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ti_stride0: tl.int64,
    ti_stride1: tl.constexpr,
):
    token_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    col_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)

    # `-1` marks a CUDAGraph pad token (see token_layout/batch_ids.py). Its row
    # must be inert, and both halves of that matter: the `kv_indptr` loads would
    # read one entry BEFORE the buffer, and the gather below would index
    # `block_table` at row -1 for any pad row whose topk slot still holds a
    # stale non-negative id.
    req_id = tl.load(batch_id_per_q_token + token_id)
    valid_req = req_id >= 0

    out_start = tl.load(sparse_kv_indptr + token_id)
    out_end = tl.load(sparse_kv_indptr + token_id + 1)
    kv_len = out_end - out_start

    pos = tl.load(topk_indices + token_id * ti_stride0 + col_id * ti_stride1)

    kv_base = tl.load(kv_indptr + req_id, mask=valid_req, other=0)
    kv_end = tl.load(kv_indptr + req_id + 1, mask=valid_req, other=0)
    req_kv_len = kv_end - kv_base

    store_mask = (col_id < kv_len) & (col_id < NUM_TOPK_TOKENS)
    valid_mask = store_mask & valid_req & (pos >= 0) & (pos < req_kv_len)

    out_val = tl.load(
        kv_indices + kv_base + pos,
        mask=valid_mask,
        other=0,
    )

    tl.store(
        out_kv_indices + out_start + col_id,
        out_val,
        mask=store_mask,
    )


def triton_gather_kv_indices_sparse(
    sparse_kv_indptr: torch.Tensor,
    batch_id_per_q_token: torch.Tensor,
    topk_indices: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 1024,
    out: torch.Tensor | None = None,
):
    assert topk_indices.shape[1] == NUM_TOPK_TOKENS
    assert NUM_TOPK_TOKENS % BLOCK_N == 0

    # MTP decode can carry metadata tensors padded to a larger query layout
    # than the number of rows produced by the current indexer call. Keep all
    # per-token inputs aligned to the actual valid intersection before launch;
    # otherwise the kernel may read past topk_indices.
    num_tokens = min(
        batch_id_per_q_token.shape[0],
        topk_indices.shape[0],
        sparse_kv_indptr.shape[0] - 1,
    )
    sparse_kv_indptr = sparse_kv_indptr[: num_tokens + 1]
    batch_id_per_q_token = batch_id_per_q_token[:num_tokens]
    topk_indices = topk_indices[:num_tokens]
    tiles_per_row = NUM_TOPK_TOKENS // BLOCK_N

    total_out = num_tokens * NUM_TOPK_TOKENS
    out_buf = _sparse_index_workspace(
        out,
        total_out,
        device=topk_indices.device,
        name="triton_gather_kv_indices_sparse",
    )

    ti_stride0, ti_stride1 = topk_indices.stride()
    grid = (num_tokens, tiles_per_row)

    _gather_kv_indices_sparse_kernel[grid](
        sparse_kv_indptr,
        batch_id_per_q_token,
        topk_indices,
        kv_indices,
        kv_indptr,
        out_buf,
        NUM_TOPK_TOKENS,
        BLOCK_N,
        ti_stride0,
        ti_stride1,
    )
    return out_buf
