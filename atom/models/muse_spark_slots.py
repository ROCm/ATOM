# SPDX-License-Identifier: MIT
"""Native top-eight AITER dispatch with one unweighted output row per slot."""

import inspect
import os

import torch
from aiter import ActivationType, QuantType, dtypes

from atom.utils.custom_register import direct_register_custom_op


def has_native_slots() -> bool:
    try:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4
    except ImportError:
        return False
    return (
        "return_slots" in inspect.signature(grouped_gemm_gfx1250_a8w4).parameters
        and os.environ.get("AITER_DISABLE_GROUPED_A8W4") != "1"
    )


def _fake(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((ids.numel(), x.shape[1]))


def _run(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4

    if ids.numel() == 0:
        return _fake(x, ids, w1, w2, s1, s2)
    out = grouped_gemm_gfx1250_a8w4(
        x,
        w1,
        w2,
        torch.ones_like(ids, dtype=torch.float32),
        ids,
        E=w1.shape[0],
        model_dim=x.shape[1],
        inter_dim=w1.shape[1] // 2,
        dtype=x.dtype,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp4x2,
        q_dtype_w=dtypes.fp4x2,
        isG1U1=True,
        doweight_stage1=False,
        w1_scale=s1,
        w2_scale=s2,
        expert_mask=None,
        hidden_pad=0,
        intermediate_pad=0,
        bias1=None,
        bias2=None,
        return_slots=True,
    )
    if out is None:
        # Honour an AITER runtime configuration that declines the grouped backend.
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        expanded = x.repeat_interleave(ids.shape[1], dim=0)
        rows = ids.reshape(-1, 1)
        return fused_moe(
            expanded,
            w1,
            w2,
            torch.ones_like(rows, dtype=torch.float32),
            rows,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_1x32,
            w1_scale=s1,
            w2_scale=s2,
            gate_mode=GateMode.INTERLEAVE.value,
        )
    return out


muse_native_slots = direct_register_custom_op("muse_native_slots", _run, [], _fake)
