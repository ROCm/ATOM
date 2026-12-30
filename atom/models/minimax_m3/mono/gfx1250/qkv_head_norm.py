# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's QKV GEMM with the q / k / index norm + RoPE + NVFP4 insert in its epilogue
(ATOM_MINIMAX_M3_QKV_HEAD_NORM): aiter's ``run_gemm_a8w8_mxfp8_32_qkv_insert_gfx1250``. The bytes of the two launches it
stands for.
"""

from __future__ import annotations

import functools
import inspect
import logging
from types import SimpleNamespace

import torch

from atom.model_ops import ext_kernels
from atom.utils import envs

from .qk_norm_insert import _arch_served

logger = logging.getLogger("atom")


@functools.cache
def _aiter():
    """aiter's entries, or None where the GEMM and the insert stay two launches. Asked once, when the first layer is
    built; the start log has the answer."""
    name = "ATOM_MINIMAX_M3_QKV_HEAD_NORM"
    if not envs.ATOM_MINIMAX_M3_FLY_QK_NORM:
        why = "ATOM_MINIMAX_M3_FLY_QK_NORM is off"
    elif not _arch_served():
        why = "the GEMM is gfx1250's"
    else:
        try:
            gemm = ext_kernels.aiter("ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250")
            launch = gemm.run_gemm_a8w8_mxfp8_32_qkv_insert_gfx1250
            entries = SimpleNamespace(
                launch=launch,
                rope_rows=gemm.head_norm_rope_rows,
                takes=gemm.mxfp8_32_head_norm_supported,
                scales_query="q_gain" in inspect.signature(launch).parameters,
            )
        except (ImportError, AttributeError):
            why = "this aiter has no QKV GEMM with the insert"
        else:
            logger.info(f"{name} armed: the QKV GEMM's epilogue norms and inserts")
            return entries
    logger.info(
        f"{name} declined: the QKV GEMM and the insert stay two launches, {why}"
    )
    return None


def armed() -> bool:
    """Whether this host can run the GEMM with the insert."""
    return _aiter() is not None


@functools.cache
def _log_plain() -> None:
    logger.info(
        "MiniMax-M3's QKV GEMM keeps the insert a launch of its own: its operands are not contiguous group-32 MXFP8"
    )


@functools.cache
def _log_unscaled() -> None:
    logger.info(
        "ATOM_MINIMAX_M3_QKV_SCALED_QUERY declined: this aiter's QKV GEMM has no factor for the q heads"
    )


class QkvHeadNorm:
    """The launch of one call, not run yet. ``qkv``: the projection as the layer's other code sees it, which nothing
    writes. ``q_gain``: what it multiplies the q heads by (ATOM_MINIMAX_M3_QKV_SCALED_QUERY), and nothing else.
    """

    def __init__(self, codes, scales, linear, rope_rows, q_gain=1.0):
        self.codes, self.scales = codes, scales
        self.linear, self.rope_rows = linear, rope_rows
        self.q_gain = q_gain
        shape = codes.shape[0], linear.weight.shape[0]
        self.qkv = torch.empty(shape, dtype=torch.bfloat16, device=codes.device)

    def __call__(self, q_out, index_q_out, weights, slots, index_slots, pools, eps):
        """``weights``: of the q, k, index-q and index-k norm; ``pools``: K, V, their scales, the index keys and
        theirs."""
        m = self.codes.shape[0]
        _aiter().launch(
            self.codes,
            self.linear.weight,
            self.scales.view(torch.float8_e8m0fnu),
            self.linear.weight_scale,
            self.qkv,
            q_out.view(m, -1),
            index_q_out.view(m, -1),
            self.rope_rows,
            weights,
            slots[:m],
            index_slots[:m],
            *pools,
            eps,
            **({} if self.q_gain == 1.0 else {"q_gain": self.q_gain}),
        )


def _step_rope_rows(step, layer: int, cos_sin: torch.Tensor, positions: torch.Tensor):
    """The cos / sin rows of the step's tokens, gathered by its first layer and kept on ``step``, an object of the
    step's own. A layer that is not behind the last one to ask is another pass (a graph's warm-up and its recording
    share their metadata) and gathers anew."""
    key = positions.data_ptr(), positions.shape[0], cos_sin.data_ptr()
    last = getattr(step, "_qkv_head_norm_rope", None)
    if last is not None and last[0] < layer and last[1] == key:
        rows = last[2]
    else:
        rows = _aiter().rope_rows(cos_sin, positions)
    step._qkv_head_norm_rope = (layer, key, rows)
    return rows


def qkv_head_norm(
    codes: torch.Tensor,
    scales: torch.Tensor,
    linear,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_heads: int,
    step,
    layer: int,
    q_gain: float = 1.0,
) -> QkvHeadNorm | None:
    """The GEMM on MXFP8 ``codes`` ``[M, K]`` and row-major ``scales`` ``[M, K / 32]``, or None: the plain one. For a
    host where it is `armed`. ``q_gain``: wanted of the q heads; the launch's own is 1 where aiter's GEMM has none.
    """
    m, (n, k) = codes.shape[0], linear.weight.shape
    weight_scale = linear.weight_scale
    if not (
        linear.weight.dtype == torch.float8_e4m3fn
        and getattr(linear.weight, "is_shuffled", False)
        and getattr(linear, "native_a8_group_rows", None) == 1
        and getattr(linear, "bias", None) is None
        and tuple(weight_scale.shape) == (n, k // 32)
        and weight_scale.is_contiguous()
        and codes.is_contiguous()
        and tuple(scales.shape) == (m, k // 32)
        and scales.is_contiguous()
        and scales.dtype in (torch.float8_e8m0fnu, torch.uint8)
        and cos_sin_cache.dtype == torch.bfloat16
        and positions.dtype == torch.int64
        and tuple(positions.shape) == (m,)
    ):
        _log_plain()
        return None
    if not _aiter().takes(m, n, k, num_heads * 128, cos_sin_cache.shape[-1]):
        return None  # a short step, among others: two launches
    rows = _step_rope_rows(step, layer, cos_sin_cache, positions)
    if q_gain != 1.0 and not _aiter().scales_query:
        _log_unscaled()
        q_gain = 1.0
    return QkvHeadNorm(codes, scales, linear, rows, q_gain)
