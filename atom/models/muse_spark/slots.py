# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native top-eight AITER dispatch with one unweighted output row per slot.

TP: ``muse_native_slots`` (AITER's ``return_slots``). Plain EP: ``muse_native_slots_ep``
and, without materialising the slots, ``muse_native_slots_ep_combine``."""

import inspect

import torch
from aiter import ActivationType, QuantType, dtypes

from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op


def has_native_slots() -> bool:
    try:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4
    except ImportError:
        return False
    return (
        "return_slots" in inspect.signature(grouped_gemm_gfx1250_a8w4).parameters
        and not envs.AITER_DISABLE_GROUPED_A8W4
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


def _slots(x, ids, w1, w2, s1, s2, mask):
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
        expert_mask=mask,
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
            expert_mask=mask,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_1x32,
            w1_scale=s1,
            w2_scale=s2,
            gate_mode=GateMode.INTERLEAVE.value,
        )
    return out


def _run(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    return _slots(x, ids, w1, w2, s1, s2, None)


muse_native_slots = direct_register_custom_op("muse_native_slots", _run, [], _fake)


def has_bf16_slots_ep() -> bool:
    """The BF16 route needs unit weights but no grouped A8W4 GEMM."""
    try:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import _slot_unit_weights
    except ImportError:
        return False
    return callable(_slot_unit_weights)


def has_native_slots_ep() -> bool:
    """Whether AITER's grouped a8w4 GEMM returns unweighted slots under EP."""
    if envs.AITER_DISABLE_GROUPED_A8W4 or not has_bf16_slots_ep():
        return False
    try:
        from aiter.ops.flydsl import grouped_moe_gfx1250
    except ImportError:
        return False
    return bool(getattr(grouped_moe_gfx1250, "GROUPED_RETURN_SLOTS_EP", False))


def has_native_slot_rows_ep() -> bool:
    """Whether the EP slots can skip their gather: AITER's grouped a8w4 GEMM
    returns the grouped rows and their route map, and the FlyDSL combine
    reads them."""
    if not has_native_slots_ep():
        return False
    from aiter.ops.flydsl import grouped_moe_gfx1250, muse_post_expert_combine

    return bool(
        getattr(grouped_moe_gfx1250, "GROUPED_RETURN_SLOT_ROWS_EP", False)
    ) and hasattr(muse_post_expert_combine, "flydsl_muse_post_expert_combine_rows")


def _valid_rows(rows: int) -> torch.Tensor | None:
    """The pass's real row count on the device when ``rows`` are its rows."""
    from atom.utils.forward_context import pass_scheduled_tokens_gpu

    try:
        valid = pass_scheduled_tokens_gpu(rows)
    except AssertionError:  # no forward context (operator tests)
        return None
    return None if valid is None else valid.reshape(-1)[:1].to(torch.int32)


def _fake_ep(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    expert_mask: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((ids.numel(), x.shape[1]))


def _run_ep(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    expert_mask: torch.Tensor,
) -> torch.Tensor:
    """``ids`` are global. The weight tensors ``w1`` and ``w2``
    hold this rank's experts, and a slot routed to another rank's expert comes
    back as zeros, so the per-slot combine runs before the EP all-reduce.

    Rows of tokens past the pass's real row count are skipped and left
    unwritten; the forward discards those tokens."""
    if ids.numel() == 0:
        return _fake_ep(x, ids, w1, w2, s1, s2, expert_mask)
    out = _grouped_ep(x, ids, w1, w2, s1, s2, expert_mask, _valid_rows(len(ids)))
    if out is None:
        out = _expanded_ep(x, ids, w1, w2, s1, s2, expert_mask)
    return out


def _grouped_ep(x, ids, w1, w2, s1, s2, expert_mask, valid, slot_rows=False):
    """AITER's grouped a8w4 GEMM on the EP slots, or None when it declines."""
    from aiter.ops.flydsl.grouped_moe_gfx1250 import (
        _slot_unit_weights,
        grouped_gemm_gfx1250_a8w4,
    )

    tokens, topk = ids.shape
    return grouped_gemm_gfx1250_a8w4(
        x,
        w1,
        w2,
        _slot_unit_weights(tokens, topk, x.device),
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
        expert_mask=expert_mask,
        hidden_pad=0,
        intermediate_pad=0,
        bias1=None,
        bias2=None,
        num_local_tokens=valid,
        return_slots=True,
        return_slot_rows=slot_rows,
    )


def _expanded_ep(x, ids, w1, w2, s1, s2, expert_mask):
    """The EP slots through fused_moe on pre-expanded top-1 rows, as FusedMoE
    would run them, for an AITER configuration that declines the grouped GEMM."""
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.grouped_moe_gfx1250 import _slot_unit_weights
    from aiter.ops.flydsl.moe_common import GateMode

    tokens, topk = ids.shape
    return fused_moe(
        x.repeat_interleave(topk, dim=0),
        w1,
        w2,
        _slot_unit_weights(tokens, topk, x.device).reshape(-1, 1),
        ids.reshape(-1, 1),
        expert_mask=expert_mask,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        w1_scale=s1,
        w2_scale=s2,
        gate_mode=GateMode.INTERLEAVE.value,
    )


muse_native_slots_ep = direct_register_custom_op(
    "muse_native_slots_ep", _run_ep, [], _fake_ep
)


def _fake_ep_combine(
    x: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    expert_mask: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], x.shape[1]))


def _run_ep_combine(
    x: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    expert_mask: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``muse_native_slots_ep`` followed by the FlyDSL post-expert combine,
    without materialising the slots: the combine reads every slot from its
    grouped expert row. Equal to the two steps bit for bit; tokens past the
    pass's real row count come out zero. Returns this rank's partial combine,
    before the EP all-reduce."""
    from aiter.ops.flydsl.muse_post_expert_combine import (
        flydsl_muse_post_expert_combine,
        flydsl_muse_post_expert_combine_rows,
    )

    if ids.numel() == 0:
        return _fake_ep_combine(
            x, ids, scores, w1, w2, s1, s2, expert_mask, norm_weight, eps
        )
    valid = _valid_rows(len(ids))
    out = _grouped_ep(x, ids, w1, w2, s1, s2, expert_mask, valid, slot_rows=True)
    if out is not None:
        rows, route_rows = out
        return flydsl_muse_post_expert_combine_rows(
            rows, route_rows, scores, norm_weight, eps, num_valid_tokens=valid
        )
    slots = _expanded_ep(x, ids, w1, w2, s1, s2, expert_mask)
    return flydsl_muse_post_expert_combine(
        slots.view(len(ids), ids.shape[1], x.shape[1]), scores, norm_weight, eps
    )


muse_native_slots_ep_combine = direct_register_custom_op(
    "muse_native_slots_ep_combine", _run_ep_combine, [], _fake_ep_combine
)
