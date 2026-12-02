# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3.1 decode QKV front chain: aiter's ``qkv_chain_insert`` (QKV MXFP8 GEMM + q / k / index RMSNorm + partial
RoPE + NVFP4 K / V / index-K insert) in place of the qkv linear + ``fused_qknorm_idxrqknorm``.

The M3 sparse attention layer owns the path (``MiniMaxM3SparseAttention.qkv_front``): on a step whose sparse metadata
allows it (``MiniMaxM3SparseMetadata.qkv_chain``, decode only) and whose row count aiter serves (``chain_supported``),
its qkv front only quantizes the activation (``quant_activation``) and parks the codes on the layer's own attention
impl, whose ``rope_cache`` runs the chain on them. Every other step runs the qkv linear unchanged.

Static eligibility (``layer_ok`` / ``linear_ok``) is the kernel's TP4 head layout, NVFP4 K / V and index caches (which
``minimax_m3/config.py`` accepts on gfx950 only) and a native 1x32 MXFP8 qkv weight; the weight also has to be the
(16, 16)-preshuffled one the chain's GEMM reads, known after load (``MiniMaxM3SparseAttention.post_load``).

Techniques and the kernel's numerics (bitwise the unfused split-3 chain) are amd-kernels'
``mxfp8_qkv_norm_rope_nvfp4_insert``, ported into aiter (ROCm/aiter#8607).
"""

import torch
from aiter import dtypes
from aiter.ops.flydsl.kernels.qkv_chain import (
    COOP_ROWS,
    SPLIT_ROWS,
    K,
    N,
    chain_supported,
    qkv_chain_insert,
)
from aiter.ops.quant import per_group_quant_hip
from aiter.ops.shuffle import shuffle_scale_a16w4

from atom.utils.forward_context import get_forward_context

__all__ = [
    "chain_supported",
    "chain_weight_scale",
    "layer_ok",
    "linear_ok",
    "qkv_chain_insert",
    "quant_activation",
    "takes_chain",
    "warm",
]


def layer_ok(
    num_heads,
    num_kv_heads,
    num_idx_heads,
    rotary_dim,
    kv_dtype,
    index_dtype,
    skip_index_topk,
    per_token_fp8_out,
) -> bool:
    """Static (init-time) eligibility of a sparse attention layer: the kernel's TP4 head layout and NVFP4 caches."""
    return (
        (num_heads, num_kv_heads, num_idx_heads, rotary_dim) == (16, 1, 1, 64)
        and kv_dtype == "nvfp4"
        and index_dtype == "nvfp4"
        and not skip_index_topk
        and not per_token_fp8_out
    )


def linear_ok(linear) -> bool:
    """Static eligibility of the qkv linear's weight: a native group32 (1x32) MXFP8 weight with its own FP8 GEMM, of
    the one shape the chain kernel serves (aiter's ``N`` x ``K``, the TP4 M3.1 QKV; aiter exports no shape predicate,
    only these constants, which ``qkv_chain_insert`` validates); online-requantized, per-token, 32x32, MXFP4 or
    BF16-fallback weights and other widths keep their linear.
    """
    return (
        tuple(linear.weight.shape) == (N, K)
        and linear.native_a8_group_rows == 1
        and linear.params_dtype == torch.float8_e4m3fn
        and not linear.runs_bf16
        and linear.bias is None
    )


def takes_chain(m: int) -> bool:
    """This forward's ``m``-row qkv front takes the chain: the step's sparse metadata allows it (decode, set once per
    step at build) and no token graph is recording or replaying (a replay re-runs the captured quantizer but not the
    hand-off to the attention, an eager region), and aiter serves ``m`` rows."""
    fctx = get_forward_context()
    md = getattr(fctx.attn_metadata, "sparse_attention_metadata", None)
    return (
        md is not None and md.qkv_chain and fctx.tr_graph is None and chain_supported(m)
    )


def quant_activation(x2: torch.Tensor):
    """The chain's activation: row-major E4M3 codes ``[m, K]`` and 1x32 E8M0 scales ``[m, K / 32]``
    (``per_group_quant_hip``, the input contract of ``qkv_chain_insert``)."""
    return per_group_quant_hip(
        x2, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
    )


def chain_weight_scale(weight_scale: torch.Tensor) -> torch.Tensor:
    """The qkv weight's row-major 1x32 E8M0 scale ``[N, K / 32]`` -> the shuffled layout the chain's GEMM reads.
    (On gfx950, the only arch with NVFP4 caches, the linear keeps this scale row-major.)
    """
    return shuffle_scale_a16w4(
        weight_scale.view(dtypes.fp8_e8m0).contiguous(), 1, False
    )


_warmed: set[torch.device] = set()


def warm(weight: torch.Tensor, chain_scale: torch.Tensor) -> None:
    """Eager calls at load, once per device: compile every row count ``qkv_chain_insert`` serves and create its
    counter pool outside graph capture (a first call inside capture raises). Every slot is -1: no page is written.
    """
    dev = weight.device
    if dev in _warmed:
        return
    nw = torch.zeros(128, dtype=torch.bfloat16, device=dev)
    cs = torch.zeros((128, 64), dtype=torch.bfloat16, device=dev)
    kv = torch.zeros((1, 2, 128, 72), dtype=torch.uint8, device=dev)
    idx = torch.zeros((1, 128, 72), dtype=torch.uint8, device=dev)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    for m in range(COOP_ROWS[0], SPLIT_ROWS[1] + 1):
        if not chain_supported(m):
            continue
        codes, scales = quant_activation(
            torch.zeros((m, K), dtype=torch.bfloat16, device=dev)
        )
        pos = torch.zeros(m, dtype=torch.int64, device=dev)
        skip = torch.full((m,), -1, dtype=torch.int64, device=dev)
        q = torch.empty((m, 2048), dtype=torch.bfloat16, device=dev)
        iq = torch.empty((m, 128), dtype=torch.float8_e4m3fn, device=dev)
        qkv_chain_insert(
            codes.view(torch.float8_e4m3fn),
            scales,
            weight,
            chain_scale,
            m,
            nw,
            nw,
            nw,
            nw,
            cs,
            pos,
            skip,
            skip,
            kv,
            idx,
            one,
            one,
            q,
            iq,
            num_heads=16,
            num_kv_heads=1,
            num_index_heads=1,
            eps=1e-6,
        )
    torch.cuda.synchronize(dev)
    _warmed.add(dev)
