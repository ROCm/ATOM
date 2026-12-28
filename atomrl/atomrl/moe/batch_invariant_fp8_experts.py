# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Batch-invariant per_1x128 FP8 MoE experts shared by ATOM rollout and the trainer.

Used with ATOMRL_CONSISTENT=1 when rollout runs ATOM ``per_block_fp8`` experts.

Weights (``quant_weight_atom``): ATOM's online 128x128 quantizer
(``quantize_weight_to_fp8_128x128_blockscale``: fp32 block amax, ``amax / 448``
clamped at the fp32 tiny, ``w / scale`` clamped to +-448, round-to-nearest-even)
as one Triton kernel that stores the (16, 16)-shuffled layout ATOM's FusedMoE
holds, so the trainer gets the bytes and scales ATOM loads and syncs. The 2-D dense linears
use ``fp8_dense._quant_weights`` instead (ATOM's ``quantize_weight_to_fp8_128x128_blockscale``),
which writes the same bytes; no weight goes through both.

Experts (``batch_invariant_fp8_experts_core``): aiter per_1x128 ``fused_moe`` on
expanded rows, then the fixed-order fp32 reduce of ``batch_invariant_experts``.
aiter picks its MoE dispatch from the row count; ``pin_fp8_moe_dispatch`` fixes
every topk=1 per_1x128 call to 2-stage CK without split-K, whose rows do not
depend on the batch.

Trainer (``BatchInvariantFp8HFExperts``): forward is the core on quantized
copies of the HF parameters, cached until the next optimizer step; backward is
the BF16 grouped-mm experts of ``batch_invariant_experts``.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import threading

import torch
import triton
import triton.language as tl
from torch import nn

from atomrl.lumen.ops.gemm.fp8_dense import _store_tile
from atomrl.lumen.ops.gemm.weight_generation import WeightGeneration
from atomrl.moe.batch_invariant_experts import (
    _dense,
    _expanded_reduce,
    experts_backward,
)

_BLOCK = 128
_FP8_MAX = 448.0
_INV_FP8_MAX = (torch.ones((), dtype=torch.float32) / _FP8_MAX).item()
# Floor of a block scale, so an all-zero block divides by a normal number.
_FP32_TINY = torch.finfo(torch.float32).tiny
# aiter's per_1x128 heuristic picks block_m 16 at 16 tokens and 64 at 4096.
_SMALL_TOKEN = 16
_PIN_TOKEN = 4096
_SMALL_ROWS = 1024


@triton.jit
def _atom_quant_kernel(
    w_ptr,
    q_ptr,
    s_ptr,
    rows,
    cols,
    n_rb,
    n_cb,
    fp8_max,
    inv_fp8_max,
    tiny,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    rb = tl.program_id(1)
    cb = tl.program_id(2)
    r = rb * BLOCK + tl.arange(0, BLOCK)
    c = cb * BLOCK + tl.arange(0, BLOCK)
    off = e * rows * cols + r[:, None].to(tl.int64) * cols + c[None, :]
    x = tl.load(w_ptr + off).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
    # torch's divide by a Python scalar multiplies by the fp32 reciprocal.
    scale = tl.maximum(amax * inv_fp8_max, tiny)
    q = tl.div_rn(x, scale)
    q = tl.minimum(tl.maximum(q, -fp8_max), fp8_max).to(q_ptr.dtype.element_ty)
    # (E, rows, cols) shuffles as (E * rows, cols): the (16, 16) layout groups 16 rows.
    _store_tile(q_ptr, q, (e * rows + rb * BLOCK).to(tl.int32), cb * BLOCK, cols)
    tl.store(s_ptr + (e * n_rb + rb) * n_cb + cb, scale)


def quant_weight_atom(w):
    """ATOM's per-expert 128x128 FP8 quant of (E, rows, cols), (16, 16)-shuffled.

    Returns (q (E, rows, cols), scale (E, rows/128, cols/128)).
    """
    from aiter import dtypes

    w = w.contiguous()
    e, rows, cols = w.shape
    if rows % _BLOCK or cols % _BLOCK:
        raise ValueError(f"expert weight {tuple(w.shape)} is not 128-aligned")
    q = torch.empty(e, rows, cols, dtype=dtypes.fp8, device=w.device)
    n_rb, n_cb = rows // _BLOCK, cols // _BLOCK
    s = torch.empty(e, n_rb, n_cb, dtype=torch.float32, device=w.device)
    if e:
        _atom_quant_kernel[(e, n_rb, n_cb)](
            w,
            q,
            s,
            rows,
            cols,
            n_rb,
            n_cb,
            _FP8_MAX,
            _INV_FP8_MAX,
            _FP32_TINY,
            BLOCK=_BLOCK,
            num_warps=8,
        )
    return q, s


def pin_fp8_moe_dispatch() -> None:
    """Fix aiter's topk=1 per_1x128 ``fused_moe`` dispatch to 2-stage CK without split-K.

    block_m 16 (up to ``_SMALL_ROWS`` rows) and block_m 64 give the same bits
    per row, so the tile follows the row count for speed.
    """
    import aiter.fused_moe as fm
    from aiter import QuantType

    orig = fm.get_2stage_cfgs
    if getattr(orig, "_atomrl_fp8_pinned", False):
        return

    # no_splitk briefly removes the per_1x128 rows from the shared
    # fused_moe_1stage_dict; every lookup through this wrapper holds the lock,
    # so no other thread's dispatch reads the dict in that window.
    lock = threading.RLock()

    # The key is every argument of the lookup (tile token, dims, dtypes, quant
    # type), as for aiter's own lru_cache on get_2stage_cfgs, so a hit returns
    # what a fresh call would. The table rows are back in place before a call
    # returns; a hit needs none removed, and pinned() holds the lock either way.
    # Because of the cache, the pop-and-restore window opens only on the first
    # call for each key. Every later lookup is a cache hit that never touches
    # the shared dict, so the window is one-shot per key, and the lock above is
    # what keeps even that first call invisible to other threads.
    @functools.cache
    def no_splitk(token, args, kwargs):
        held = {}
        for gfx, table in fm.fused_moe_1stage_dict.items():
            held[gfx] = {
                key: table.pop(key)
                for key in [key for key in table if key[1] == QuantType.per_1x128]
            }
        try:
            meta = orig(token, *args, **dict(kwargs))
        finally:
            for gfx, entries in held.items():
                fm.fused_moe_1stage_dict[gfx].update(entries)
        if (
            meta.run_1stage
            or meta.stage1 is None
            or "splitk" not in meta.stage1.keywords
        ):
            raise RuntimeError(
                f"per_1x128 MoE pin expected a 2-stage CK config, got {meta}"
            )
        stage1 = meta.stage1
        stage1 = functools.partial(
            stage1.func, *stage1.args, **{**stage1.keywords, "splitk": 0}
        )
        return dataclasses.replace(meta, stage1=stage1, ksplit=0)

    def pinned(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        dtype,
        q_dtype_a,
        q_dtype_w,
        q_type,
        *args,
        **kwargs,
    ):
        with lock:
            if topk != 1 or q_type != QuantType.per_1x128:
                return orig(
                    token,
                    model_dim,
                    inter_dim,
                    expert,
                    topk,
                    dtype,
                    q_dtype_a,
                    q_dtype_w,
                    q_type,
                    *args,
                    **kwargs,
                )
            tile_token = _SMALL_TOKEN if token <= _SMALL_ROWS else _PIN_TOKEN
            return no_splitk(
                tile_token,
                (
                    model_dim,
                    inter_dim,
                    expert,
                    topk,
                    dtype,
                    q_dtype_a,
                    q_dtype_w,
                    q_type,
                )
                + args,
                tuple(sorted(kwargs.items())),
            )

    pinned._atomrl_fp8_pinned = True
    fm.get_2stage_cfgs = pinned


def _expanded_fp8_experts(
    x,
    w13,
    w2,
    w13_scale,
    w2_scale,
    top_index,
    ones=None,
    x_rep=None,
    expert_mask=None,
    activation=None,
):
    """Per-(token, slot) expert outputs (m * k, H) from the pinned per_1x128 CK path."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    pin_fp8_moe_dispatch()
    if activation is None:
        activation = ActivationType.Silu
    m, k = top_index.shape
    ids = top_index.to(torch.int32).contiguous().view(m * k, 1)
    if ones is None:
        ones = torch.ones(m * k, 1, dtype=torch.float32, device=x.device)
    if x_rep is None:
        x_rep = x.repeat_interleave(k, dim=0)
    return fused_moe(
        x_rep,
        w13,
        w2,
        ones,
        ids,
        expert_mask=expert_mask,
        activation=activation,
        quant_type=QuantType.per_1x128,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
    )


def batch_invariant_fp8_experts_core(
    x,
    w13,
    w2,
    w13_scale,
    w2_scale,
    top_weights,
    top_index,
    ones=None,
    x_rep=None,
    expert_mask=None,
    activation=None,
):
    """Expanded-row per_1x128 experts plus the fixed-order reduce on ATOM's FP8 weights."""
    y = _expanded_fp8_experts(
        x, w13, w2, w13_scale, w2_scale, top_index, ones, x_rep, expert_mask, activation
    )
    return _expanded_reduce(y, top_weights)


# Frees every cached FP8 expert weight after ``optimizer.step()``.
_WEIGHTS = WeightGeneration("_atomrl_fp8_w")
_OWNERS = _WEIGHTS.owners


def _cached_weights(owner, gate_up, down):
    """ATOM-quantized (w13, s13, w2, s2) of the HF experts, kept until the next optimizer step.

    ``ATOMRL_FP8_MOE_WEIGHT_CACHE=0`` requantizes on every forward.
    """
    generation = _WEIGHTS.value
    entry = owner.__dict__.get("_atomrl_fp8_w")
    if entry is not None and entry[0] == generation:
        return entry[1]
    with torch.no_grad():
        w13, s13 = quant_weight_atom(gate_up.detach())
        w2, s2 = quant_weight_atom(down.detach())
    weights = (w13, s13, w2, s2)
    if os.environ.get("ATOMRL_FP8_MOE_WEIGHT_CACHE", "1") == "1":
        _WEIGHTS.ensure_hook()
        owner.__dict__["_atomrl_fp8_w"] = (generation, weights)
        _WEIGHTS.track(owner)
    return weights


class _BatchInvariantFp8Experts(torch.autograd.Function):
    """Forward: the expanded FP8 experts on ATOM-quantized copies of the HF parameters.
    Backward: the BF16 grouped-mm experts on the same parameters."""

    @staticmethod
    def forward(ctx, x, gate_up, down, top_index, top_weights, w13, s13, w2, s2):
        x = x.contiguous()
        out = batch_invariant_fp8_experts_core(
            x, w13, w2, s13, s2, top_weights, top_index
        )
        ctx.save_for_backward(x, gate_up, down, top_index, top_weights)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        needs = ctx.needs_input_grad
        g_x, g_gu, g_dn, g_w = experts_backward(
            (needs[0], needs[4]), ctx.saved_tensors, grad_out
        )
        return g_x, g_gu, g_dn, None, g_w, None, None, None, None


class BatchInvariantFp8HFExperts(nn.Module):
    """``Qwen3MoeExperts`` replacement: same HF parameters, rollout-identical FP8 forward."""

    def __init__(self, experts: nn.Module):
        super().__init__()
        self.gate_up_proj = experts.gate_up_proj
        self.down_proj = experts.down_proj
        self.num_experts = int(self.gate_up_proj.shape[0])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        gate_up, down = _dense(self.gate_up_proj), _dense(self.down_proj)
        w13, s13, w2, s2 = _cached_weights(self, gate_up, down)
        return _BatchInvariantFp8Experts.apply(
            hidden_states, gate_up, down, top_k_index, top_k_weights, w13, s13, w2, s2
        )
