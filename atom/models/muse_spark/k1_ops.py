# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Torch custom ops that wrap the FlyDSL kernels so the compiled Muse text model sees one
node per fused chain.  Only used on gfx950 with the Muse TP4 + EP4 shapes (hidden 8192, expert_dim 4096,
top_k 8, 32 q / 4 kv heads of dim 64 per rank); everything else keeps the original code path.

Numerics: identical to what Inductor generates for the original chains (verified in tests):
no intermediate bf16 rounding (Inductor elides ``x.to(bf16).to(fp32)`` round trips), fp32 stream,
bf16 stores of the normalized outputs.
"""

import logging

import torch

logger = logging.getLogger("atom")

_HIDDEN, _EXPERT_DIM, _TOPK, _HEAD_DIM = 8192, 4096, 8, 64


def k1_decision(
    hidden_size: int,
    expert_dim: int,
    top_k: int,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
) -> tuple[bool, str]:
    """(enabled, reason).  Never silent: the caller logs the reason once on rank 0, so a model
    that falls back to the stock Inductor chains (wrong chip, FlyDSL missing or failing to import,
    other shapes) is visible in the server log."""
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        gfx = get_gfx_runtime()
        if gfx != "gfx950":
            return False, f"chip is {gfx}, the fused kernels are gfx950-only"
        import flydsl  # noqa: F401
    except Exception as exc:  # report, do not swallow
        logger.debug("fused kernels unavailable", exc_info=True)
        return False, f"import failed: {type(exc).__name__}: {exc}"
    shape = (hidden_size, expert_dim, top_k, head_dim, num_heads, num_kv_heads)
    want = (_HIDDEN, _EXPERT_DIM, _TOPK, _HEAD_DIM, 32, 4)
    if shape != want:
        return (
            False,
            f"model shape (hidden, expert_dim, top_k, head_dim, q_heads/rank, kv_heads/rank)={shape} != {want}",
        )
    return True, f"gfx950, shape {want}"


def k1_supported(*args) -> bool:
    return k1_decision(*args)[0]


# ---- gate boundary (post-attn / post-FFN / final norm, optional DFlash2 tap) ---------------------
@torch.library.custom_op("muse_k1::gate_boundary", mutates_args=("aux",))
def gate_boundary(
    x: torch.Tensor,  # branch bf16 [M, H]
    stream: torch.Tensor,  # fp32 [M, H]
    alpha: torch.Tensor,  # fp32 [H]
    beta: torch.Tensor,  # fp32 [H]
    w_pre: (
        torch.Tensor | None
    ),  # bf16 [H]  (post-FFN input scale) or None (weightless post-attn norm)
    w2: torch.Tensor,  # bf16 [H]  weight of the following RMSNorm
    aux: (
        torch.Tensor | None
    ),  # DFlash2 tap buffer [>=M, H] or None; receives new stream
    eps1: float,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from atom.models.muse_spark.k1_flydsl import boundary_flydsl

    x = x if x.is_contiguous() else x.contiguous()
    return boundary_flydsl(x, stream, alpha, beta, eps1, w_pre, w2, eps2, aux=aux)


@gate_boundary.register_fake
def _(x, stream, alpha, beta, w_pre, w2, aux, eps1, eps2):
    return torch.empty_like(stream), torch.empty(
        x.shape, dtype=torch.bfloat16, device=x.device
    )


# ---- gate boundary + next layer's E4M3 qkvg input (encode_rows fusion) ------------------------
@torch.library.custom_op(
    "muse_k1::gate_boundary_encode", mutates_args=("aux", "codes_buf", "scales_buf")
)
def gate_boundary_encode(
    x: torch.Tensor,
    stream: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    w_pre: torch.Tensor | None,
    w2: torch.Tensor,
    aux: torch.Tensor | None,
    codes_buf: torch.Tensor,
    scales_buf: torch.Tensor,
    eps1: float,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``gate_boundary`` that also writes the next layer's E4M3 codes and fp32
    scales into the reusable ``codes_buf`` / ``scales_buf`` scratch when
    ``fp8_projection_applies`` holds for the current step's row count and phase.

    Evaluated inside an opaque custom op so ``@support_torch_compile`` does not
    fold the prefill warm-up's phase decision into captured decode graphs, and
    outside the FP8 window runs ``boundary_flydsl`` with zero extra allocation."""
    from atom.models.muse_spark.fixed_fp8 import fp8_projection_applies
    from atom.models.muse_spark.k1_flydsl import (
        boundary_encode_flydsl,
        boundary_flydsl,
    )
    from atom.utils.forward_context import get_forward_context

    x = x if x.is_contiguous() else x.contiguous()
    if fp8_projection_applies(x.shape[0], get_forward_context().context.is_prefill):
        s_out, out2, _, _ = boundary_encode_flydsl(
            x,
            stream,
            alpha,
            beta,
            eps1,
            w_pre,
            w2,
            eps2,
            aux=aux,
            codes_out=codes_buf,
            scales_out=scales_buf,
        )
        return s_out, out2
    return boundary_flydsl(x, stream, alpha, beta, eps1, w_pre, w2, eps2, aux=aux)


@gate_boundary_encode.register_fake
def _gate_boundary_encode_fake(
    x, stream, alpha, beta, w_pre, w2, aux, codes_buf, scales_buf, eps1, eps2
):
    return (
        torch.empty_like(stream),
        torch.empty(x.shape, dtype=torch.bfloat16, device=x.device),
    )


def warm_up(device=None) -> None:
    """Build and load the boundary-encode FlyDSL kernel variants before graph capture."""
    from atom.models.muse_spark.k1_flydsl import boundary_encode_warm_up

    boundary_encode_warm_up(device)


# ---- post-expert combine --------------------------------------------------------------------
@torch.library.custom_op("muse_k1::post_expert_combine", mutates_args=())
def post_expert_combine(
    y: torch.Tensor, scores: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    from atom.models.muse_spark.k1_flydsl import combine_flydsl

    y = y if y.is_contiguous() else y.contiguous()
    scores = scores.float().contiguous()
    return combine_flydsl(y, scores, weight, eps)


@post_expert_combine.register_fake
def _(y, scores, weight, eps):
    return torch.empty(
        (scores.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=y.device
    )


# ---- attention prologue ---------------------------------------------------------------------
@torch.library.custom_op("muse_k1::attn_prologue", mutates_args=())
def attn_prologue(
    qkv: torch.Tensor,  # bf16 [T, 2560], unit column stride
    positions: torch.Tensor,
    cos: torch.Tensor | None,  # bf16 [max_pos, 32] or None (NoPE layer)
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from atom.models.muse_spark.k1_prologue import prologue_flydsl

    return prologue_flydsl(
        qkv, positions, cos, sin, qk_scale, eps, rope=cos is not None
    )


@attn_prologue.register_fake
def _(qkv, positions, cos, sin, qk_scale, eps):
    T = qkv.shape[0]
    mk = lambda n: torch.empty((T, n), dtype=torch.bfloat16, device=qkv.device)
    return mk(32 * _HEAD_DIM), mk(4 * _HEAD_DIM), mk(4 * _HEAD_DIM)


# ---- attention output head-norm x sigmoid(gate) ----------------------------------------------
@torch.library.custom_op("muse_k1::attn_out_gate", mutates_args=())
def attn_out_gate(o: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    from atom.models.muse_spark.k1_extra import attn_out_gate_flydsl

    o = o if o.is_contiguous() else o.contiguous()
    gate = gate if gate.stride(-1) == 1 else gate.contiguous()
    return attn_out_gate_flydsl(o, gate, eps)


@attn_out_gate.register_fake
def _(o, gate, eps):
    return torch.empty_like(o)


# ---- pre-expert RMSNorm + top_k-fold row expansion --------------------------------------------
@torch.library.custom_op("muse_k1::pre_expert_norm_expand", mutates_args=())
def pre_expert_norm_expand(
    x: torch.Tensor, weight: torch.Tensor, eps: float, top_k: int
) -> torch.Tensor:
    from atom.models.muse_spark.k1_extra import norm_expand_flydsl

    x = x if x.is_contiguous() else x.contiguous()
    return norm_expand_flydsl(x, weight, eps, top_k)


@pre_expert_norm_expand.register_fake
def _(x, weight, eps, top_k):
    return torch.empty(
        (x.shape[0] * top_k, x.shape[1]), dtype=torch.bfloat16, device=x.device
    )
