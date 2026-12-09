# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3.1 decode QKV front chain: aiter's ``qkv_chain_insert`` (QKV MXFP8 GEMM + q / k / index RMSNorm + partial
RoPE + NVFP4 K / V / index-K insert) in place of the qkv linear + ``fused_qknorm_idxrqknorm``.

Scope: the eager forward only -- an eager deployment's decode steps and the CUDA-graph capture of a decode step
(``MiniMaxM3Model.runs_eager`` makes ``support_torch_compile`` record the eager forward there). Compiled code holds no
chain: a compiled step runs the qkv linear and pays nothing for it.

The M3 sparse attention layer owns the path: ``post_load`` binds its ``project_qkv`` to ``qkv_front`` where the chain
is enabled (to the qkv linear everywhere else, so a model or layer without the chain calls exactly main's linear). On
an eager step whose sparse metadata allows the chain (``MiniMaxM3SparseMetadata.qkv_chain``, decode only) and whose rows
aiter serves (``chain_supported``), ``qkv_front`` only quantizes the activation (``quant_activation``) and parks the
codes on the layer's own attention impl, whose ``rope_cache`` runs the chain on them. Every other step runs the qkv
linear unchanged.

Static eligibility (``layer_ok`` / ``linear_ok``) is the kernel's TP4 head layout, NVFP4 K / V and index caches (which
``minimax_m3/config.py`` accepts on gfx950 only) and a native 1x32 MXFP8 qkv weight; the weight also has to be the
(16, 16)-preshuffled one the chain's GEMM reads, known after load (``MiniMaxM3SparseAttention.post_load``).

Techniques and the kernel's numerics (bitwise the unfused split-3 chain) are amd-kernels'
``mxfp8_qkv_norm_rope_nvfp4_insert``, ported into aiter (ROCm/aiter#8607).
"""

import functools

import torch
from aiter import dtypes
from aiter.ops.flydsl.kernels.qkv_chain import (
    COOP_ROWS,
    ROT,
    SPLIT_ROWS,
    K,
    N,
    chain_supported,
    qkv_chain_insert,
)
from aiter.ops.quant import per_group_quant_hip
from aiter.ops.shuffle import shuffle_scale_a16w4

from atom.model_ops.minimax_m3.sparse_attn import qkv_chain_step

__all__ = [
    "capture_rows",
    "chain_supported",
    "chain_weight_scale",
    "layer_ok",
    "linear_ok",
    "qkv_chain_insert",
    "quant_activation",
    "shuffled_rows",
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
        (num_heads, num_kv_heads, num_idx_heads, rotary_dim) == (16, 1, 1, ROT)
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


def shuffled_rows(m: int) -> bool:
    """aiter's choice of the chain's activation layout at ``m`` rows: whether
    the AR should write it preshuffled (``shuffled_activation_preferred``; an
    aiter without it: never)."""
    try:
        from aiter.ops.flydsl.kernels.qkv_chain import shuffled_activation_preferred
    except ImportError:
        return False
    return shuffled_activation_preferred(m)


@functools.cache
def fused_ar_mxfp8_shuffled_served() -> bool:
    """Whether the input AR + RMSNorm (`fused_ar_mxfp8_served`) also writes the
    chain's MXFP8 activation in the preshuffled GEMM operand layout in the same
    launch (``fused_allreduce_gemma_rms_norm_quant(..., shuffle=True)``; aiter
    builds it wherever it builds the MXFP8 output). Elsewhere a shuffled call
    still runs, as the row-major output and then a relayout, so the chain asks
    for it only where this holds."""
    from atom.model_ops.layernorm import fused_ar_mxfp8_served

    if not fused_ar_mxfp8_served():
        return False
    try:
        from aiter.dist.ar_rms_quant import GROUP_QUANTS
    except ImportError:
        return False
    return "mxfp8_shuffled" in GROUP_QUANTS


def _serves(m: int, layout: str) -> bool:
    """aiter's chain serves ``m`` rows of this activation layout (the layout asked only when shuffled: the 129-512
    row tiles pay only on the shuffled activation; an aiter without the argument: its one-launch rows only).
    """
    if layout == "row":
        return chain_supported(m)
    try:
        return chain_supported(m, shuffle=True)
    except TypeError:
        return COOP_ROWS[0] <= m <= COOP_ROWS[1]


def capture_rows(m: int) -> bool:
    """A graph capture of an ``m``-row decode step records the eager forward for the chain: aiter serves ``m``
    row-major rows, or ``m`` shuffled rows where it asks for the shuffled activation (`shuffled_rows`).
    """
    return _serves(m, "row") or (shuffled_rows(m) and _serves(m, "shuffled"))


def takes_chain(m: int, layout: str = "row") -> bool:
    """This forward's ``m``-row qkv front takes the chain: the step allows it (`qkv_chain_step`, read first, so a
    step that does not costs one flag read) and aiter serves ``m`` rows of the ``layout`` activation.
    """
    return qkv_chain_step() and _serves(m, layout)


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


def warm(
    weight: torch.Tensor, chain_scale: torch.Tensor, shuffled: bool = False
) -> None:
    """Eager calls at load, once per device: compile every row count ``qkv_chain_insert`` serves, so no kernel is
    built mid-serving or inside a graph capture. Every slot is -1: no page is written. ``shuffled``: the input AR
    writes the activation preshuffled (`fused_ar_mxfp8_shuffled_served`), so also compile the shuffled-activation
    kernel of every 16-row padded count ``shuffled_rows`` takes (aiter builds one per padded count and layout; the
    eager warm-up step never takes that layout, only a graph capture does).
    """
    dev = weight.device
    if dev in _warmed:
        return
    nw = torch.zeros(128, dtype=torch.bfloat16, device=dev)
    cs = torch.zeros((128, 64), dtype=torch.bfloat16, device=dev)
    kv = torch.zeros((1, 2, 128, 72), dtype=torch.uint8, device=dev)
    idx = torch.zeros((1, 128, 72), dtype=torch.uint8, device=dev)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    runs = [
        (m, "row") for m in range(COOP_ROWS[0], SPLIT_ROWS[1] + 1) if chain_supported(m)
    ]
    if shuffled:
        # one call per padded count: aiter keys the kernel on ceil16(m)
        runs += [
            (m, "shuffled")
            for m in range(16, SPLIT_ROWS[1] + 1, 16)
            if _serves(m, "shuffled")
            and any(shuffled_rows(r) for r in range(m - 15, m + 1))
        ]
    for m, layout in runs:
        if layout == "row":
            codes, scales = quant_activation(
                torch.zeros((m, K), dtype=torch.bfloat16, device=dev)
            )
        else:
            # zeros: the same bytes in either layout; codes padded to 16 rows, scales to 32
            codes, scales = quant_activation(
                torch.zeros((-(-m // 32) * 32, K), dtype=torch.bfloat16, device=dev)
            )
            codes = codes[:m]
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
            **({"shuffle": True} if layout == "shuffled" else {}),
        )
    torch.cuda.synchronize(dev)
    _warmed.add(dev)
