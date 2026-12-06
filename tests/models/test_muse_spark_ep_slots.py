# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse's EP experts on the top-k ids against the pre-expanded top-1 slots.

GPU-only (gfx1250). Under plain EP the model used to repeat each pre-expert
row eight times and run top-1 slots through `fused_moe` with the expert mask,
then combine the eight slots. `muse_native_slots_ep` (unexpanded rows, top-k
ids) must return the same slots, and `muse_native_slots_ep_combine` (the
combine reading the grouped rows) the same combine, bit for bit, with the
tokens past a row count left zero.
"""

import pytest
import torch
from conftest import gpu_stack_import

HIDDEN, INTER, EXPERTS, LOCAL, TOP_K, EPS = 4096, 4096, 256, 64, 8, 1e-8


def _gfx1250():
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        pytest.skip("requires gfx1250")


def _experts(gen):
    from aiter import dtypes
    from aiter.ops.shuffle import moe_shuffle_scale

    def u8(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, generator=gen, device="cuda"
        )

    w1 = u8((LOCAL, 2 * INTER, HIDDEN // 2)).view(dtypes.fp4x2)
    w2 = u8((LOCAL, HIDDEN, INTER // 2)).view(dtypes.fp4x2)
    s1 = moe_shuffle_scale(
        u8((LOCAL * 2 * INTER, HIDDEN // 32), 118, 123),
        LOCAL,
        is_guinterleave=True,
        gate_up=True,
    )
    s2 = moe_shuffle_scale(
        u8((LOCAL * HIDDEN, INTER // 32), 118, 123),
        LOCAL,
        is_guinterleave=True,
        gate_up=False,
    )
    return w1, w2, s1, s2


def _expanded(h, ids, w1, w2, s1, s2, mask):
    """The pre-expanded path: eight top-1 slots per token through fused_moe."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    rows = ids.reshape(-1, 1).float().to(torch.int32)
    return fused_moe(
        h.repeat_interleave(TOP_K, dim=0),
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
        swiglu_limit=0.0,
    )


@pytest.mark.parametrize("tokens", [1, 75, 2000, 9000])
@pytest.mark.parametrize("rank", [0, 3])
def test_ep_slots_match_the_expanded_slots(tokens, rank):
    _gfx1250()
    slots_mod = gpu_stack_import("atom.models.muse_spark_slots")
    if not slots_mod.has_native_slot_rows_ep():
        pytest.skip("AITER lacks the EP slot rows")
    from aiter.ops.flydsl import (
        flydsl_muse_post_expert_combine,
        flydsl_muse_post_expert_combine_rows,
    )

    gen = torch.Generator(device="cuda").manual_seed(tokens * 4 + rank)
    w1, w2, s1, s2 = _experts(gen)
    mask = torch.zeros(EXPERTS, dtype=torch.int32, device="cuda")
    mask[rank * LOCAL : (rank + 1) * LOCAL] = 1
    h = torch.randn((tokens, HIDDEN), generator=gen, device="cuda").bfloat16()
    ids = (
        torch.rand((tokens, EXPERTS), generator=gen, device="cuda")
        .topk(TOP_K, 1)
        .indices.int()
    )
    scores = torch.rand((tokens, TOP_K), generator=gen, device="cuda")
    scores /= scores.sum(-1, keepdim=True)
    weight = (1 + 0.125 * torch.randn(HIDDEN, generator=gen, device="cuda")).bfloat16()

    expanded = _expanded(h, ids, w1, w2, s1, s2, mask)
    slots = slots_mod._run_ep(h, ids, w1, w2, s1, s2, mask)
    assert torch.equal(slots.view(torch.int16), expanded.view(torch.int16))
    remote = ~mask[ids.long()].bool().reshape(-1)
    assert (slots[remote] == 0).all()

    combined = flydsl_muse_post_expert_combine(
        expanded.view(tokens, TOP_K, HIDDEN), scores, weight, EPS
    )
    fused = slots_mod._run_ep_combine(h, ids, scores, w1, w2, s1, s2, mask, weight, EPS)
    assert torch.equal(fused.view(torch.int16), combined.view(torch.int16))

    # A device row count, as a CUDA-graph pass passes: the rows before it are
    # unchanged and the padded tokens combine to zero.
    valid = max(1, tokens - tokens // 7)
    count = torch.tensor([valid], dtype=torch.int32, device="cuda")
    rows, route_rows = slots_mod._grouped_ep(
        h, ids, w1, w2, s1, s2, mask, count, slot_rows=True
    )
    tail = flydsl_muse_post_expert_combine_rows(
        rows, route_rows, scores, weight, EPS, num_valid_tokens=count
    )
    assert torch.equal(
        tail[:valid].view(torch.int16), combined[:valid].view(torch.int16)
    )
    assert (tail[valid:] == 0).all()
