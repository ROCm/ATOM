# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routed MoE's gather-reduce inside the next layer's input norm (gfx1250, ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM):
``minimax_m3_norm_mxfp8`` on a MoE output whose gather-reduce was deferred (aiter ``moe_defer_tail``) against the same
call after that gather-reduce ran. Every byte of the E4M3 rows, the scales and the residual; the MoE output itself is
not written, and the wait for the shared expert's stream runs once.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs gfx1250 kernels; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the one-launch tail is gfx1250's", allow_module_level=True)

from aiter.ops.flydsl import moe_deferred_tail as D

from atom.models.minimax_m3.mono.gfx1250 import gemma_norm as G

H = 6144


def make_case(n, dropped, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def bf16(*shape, by=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * by).bfloat16()

    rows = 4 * n
    grouped = bf16(1, rows + 64, H, by=0.4)
    of = torch.randperm(rows + 64, generator=g, device="cuda")[:rows].view(n, 4)
    of = of.to(torch.int32).contiguous()
    if dropped:
        of[torch.rand(n, 4, generator=g, device="cuda") < 0.2] = -1
    w = torch.rand(n, 4, generator=g, device="cuda")
    w = (w / w.sum(1, keepdim=True)).contiguous()
    return grouped, of, w, bf16(n, H, by=0.3), bf16(n, H, by=2.0), bf16(H, by=0.1)


def norm_of_deferred(case, scale, addend, fused):
    grouped, of, w, shared, res, weight = case
    n = of.shape[0]
    out = torch.full((n, H), float("nan"), device="cuda", dtype=torch.bfloat16)
    joins = []
    tail = D.MoeDeferredTail(
        out, grouped, of, w, shared if addend else None, scale, lambda: joins.append(1)
    )
    with D.moe_defer_tail():
        assert D.register_deferred_moe_tail(tail)
    if not fused:
        D.materialize_deferred_moe_tail(out)
    got = G.minimax_m3_norm_mxfp8(out, res, weight, 1e-6)
    assert joins == [1] and not D.has_deferred_moe_tail()
    return got, bool(out.isnan().all())


@pytest.mark.parametrize("dropped", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("n", [1, 7, 255, 2048, 2049, 16384])
def test_same_bytes_as_two_launches(n, scale, dropped):
    case = make_case(n, dropped, seed=n)
    two, _ = norm_of_deferred(case, scale, addend=True, fused=False)
    one, unwritten = norm_of_deferred(case, scale, addend=True, fused=True)
    assert unwritten
    for a, b in zip(one, two):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("scale", [1.0, 2.0, 2.5])
def test_same_bytes_off_the_common_path(scale):
    """NaN, infinities, zeros of either sign and subnormals, in a routed row, the addend or the residual of a token."""
    case = make_case(19, dropped=False, seed=3)
    (rows,), of, _, shared, res, _ = case
    odd = (float("nan"), float("inf"), float("-inf"), 1e-39, -0.0)
    for i, v in enumerate(odd):
        rows[of[i, i % 4].long(), 50 * i] = v
        shared[5 + i, 50 * i] = v
        res[10 + i, 50 * i] = v
    g = torch.Generator(device="cuda").manual_seed(0)
    small = torch.randint(-9, 9, (8, H), generator=g, device="cuda").float() * 2.0**-133
    rows[of[15].long()], shared[15], res[15] = -0.0, -0.0, -0.0
    rows[of[16].long()], shared[16], res[16] = small[:4].bfloat16(), 0.0, 0.0
    rows[of[17].long()], shared[17] = small[4:].bfloat16(), small[0].bfloat16()
    two, _ = norm_of_deferred(case, scale, addend=True, fused=False)
    one, unwritten = norm_of_deferred(case, scale, addend=True, fused=True)
    assert unwritten
    for a, b in zip(one, two):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_without_a_shared_expert_the_gather_reduce_runs():
    case = make_case(300, dropped=False)
    two, _ = norm_of_deferred(case, 1.0, addend=False, fused=False)
    one, unwritten = norm_of_deferred(case, 1.0, addend=False, fused=True)
    assert not unwritten
    for a, b in zip(one, two):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
