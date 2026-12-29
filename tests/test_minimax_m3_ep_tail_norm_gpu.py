# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The EP combine tail with the next layer's input norm in one launch (gfx1250) against the two launches it
replaces: the combine tail (top-k sum, bf16, ``* scale``, ``+ addend``) and the TP 1 input norm
(aiter's fused_qk_rmsnorm_group_quant, residual add + Gemma RMSNorm + group-32
MXFP8).

The launch is built without its cross-device barrier (``barrier=False``, no peers on one GPU); production's build
runs the same reduce and epilogue behind ``_arrive_and_wait``. The combine is emulated in torch with the kernel's
rounding steps (fp32 sum from +0 in k order, bf16, scale, bf16, add, bf16), which the plain tail matches bit for bit.

* the residual (``out + residual``, the stream the next layer and the DSpark taps read) is byte-exact;
* the E8M0 scales and E4M3 codes equal the unfused norm's but for the rare row whose reciprocal root rounds
  differently (the square sum is summed in another order): such a byte is at most one step away;
* rows past the token count are not written; two launches write the same bytes;
* ``exact`` (ATOM_MINIMAX_M3_FLY_NORM, ``kernels/ep_tail_norm.py``): every byte is that of the combine tail followed
  by the model's own input norm.
"""

import types

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "runs the gfx1250 EP combine tail kernel; needs a GPU", allow_module_level=True
    )

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the EP combine tail kernels are gfx1250's", allow_module_level=True)

from atom.models.minimax_m3.mono.gfx1250 import ep_combine_tail as T
from atom.models.minimax_m3.mono.gfx1250 import gemma_norm


def tp1_gemma_rms_norm_mxfp8(x, res, w, eps):
    """The TP 1 input norm the fused launch mirrors: aiter's fused_qk_rmsnorm_group_quant (residual add + Gemma
    RMSNorm + group-32 MXFP8): (E4M3, E8M0, residual)."""
    from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm_group_quant

    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    qs = torch.empty(
        (x.shape[0], x.shape[1] // 32), dtype=torch.float8_e8m0fnu, device=x.device
    )
    ro = torch.empty_like(x)
    fused_qk_rmsnorm_group_quant(
        q, qs, x, w, eps, q_res_out=ro, q_residual=res, group_size=32, gemma_norm=True
    )
    return q, qs, ro


H, TOPK, EPS = 6144, 4, 1e-6
SLOT = H * 2 + 512  # a padded slot pitch: the reduce must stay inside each slot's row
BOUND = 256  # the build's token bound (the buffer resources' range)
PAD = 3  # rows past the token count whose bytes must stay untouched


def make_case(n, scale, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    comb = (
        torch.randn(BOUND * TOPK, SLOT // 2, generator=g, device="cuda") * 0.5
    ).bfloat16()
    c = types.SimpleNamespace(
        n=n,
        scale=scale,
        comb=comb,
        add=(torch.randn(n, H, generator=g, device="cuda") * 0.5).bfloat16(),
        res=(torch.randn(n, H, generator=g, device="cuda") * 2.0).bfloat16(),
        w=(torch.randn(H, generator=g, device="cuda") * 0.1).bfloat16(),
    )
    c.args = types.SimpleNamespace(
        arena=0, xdb_offset=0, phase_flag=torch.zeros(1, dtype=torch.int64, device="cuda"),
        comb_inp=comb.data_ptr(), comb_inp_nbytes=comb.numel() * 2, slot_stride=SLOT, topk=TOPK, hidden=H,
        rank=0, world_size=1, max_tokens=BOUND, token_count=n, addend=c.add, scale=scale, before=None,
    )  # fmt: skip
    return c


def unfused(c, norm=None):
    """The combine tail's output, then the TP 1 input norm (production's two launches)."""
    slots = c.comb[: c.n * TOPK, :H].float().view(c.n, TOPK, H)
    acc = torch.zeros(c.n, H, device="cuda")
    for k in range(TOPK):
        acc = acc + slots[:, k]
    out = acc.bfloat16()
    if c.scale != 1.0:
        out = (out.float() * c.scale).bfloat16()
    out = (out.float() + c.add.float()).bfloat16()
    return (norm or tp1_gemma_rms_norm_mxfp8)(out, c.res, c.w, EPS)


def fused(c, exact=False):
    q = torch.full((c.n + PAD, H), 0x7F, dtype=torch.uint8, device="cuda")
    qs = torch.full((c.n + PAD, H // 32), 0x7F, dtype=torch.uint8, device="cuda")
    ro = torch.full((c.n + PAD, H), -3.0, dtype=torch.bfloat16, device="cuda")
    call = T._Call(
        args=c.args, out=None, n=c.n, hidden=H, bound=BOUND, scale=float(c.scale)
    )
    T._norm_launch(call, c.res, c.w, EPS, q, qs, ro, barrier=False, exact=exact)
    torch.cuda.synchronize()
    return q, qs, ro


def deq(q, qs):
    """E4M3 codes times their group's 2^(E8M0 - 127), fp64."""
    vals = q.view(torch.float8_e4m3fn).double().view(q.shape[0], -1, 32)
    return (vals * torch.exp2(qs.double() - 127.0)[..., None]).view(q.shape[0], -1)


@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("n", [1, 8, 16, 33, 64, 80, 96, 112, 128, 200])
def test_fused_matches_the_two_launches(n, scale):
    c = make_case(n, scale, seed=n * 11 + int(scale * 2))
    rq, rqs, rres = unfused(c)
    q, qs, ro = fused(c)

    # the residual stream: byte-exact
    assert torch.equal(ro[:n].view(torch.int16), rres.view(torch.int16))
    # rows past n untouched
    assert (q[n:] == 0x7F).all() and (qs[n:] == 0x7F).all() and (ro[n:] == -3.0).all()

    rqs_u8 = rqs.view(torch.uint8)
    d_scale = (qs[:n].int() - rqs_u8.int()).abs()
    assert d_scale.max().item() <= 1 and (d_scale > 0).double().mean().item() < 1e-3
    rq_u8 = rq.view(torch.uint8)
    same = (q[:n] == rq_u8).double().mean().item()
    assert same > 0.995, same
    # a differing code is one E4M3 step away in value (or one scale step: the same magnitude)
    ref, got = deq(rq_u8, rqs_u8), deq(q[:n], qs[:n])
    step = torch.maximum(ref.abs(), got.abs()) / 8 + 2.0**-9 * torch.exp2(
        rqs_u8.double() - 127.0
    ).repeat_interleave(32, 1)
    assert ((got - ref).abs() <= step).all()

    # deterministic
    q2, qs2, ro2 = fused(c)
    assert (
        torch.equal(q, q2)
        and torch.equal(qs, qs2)
        and torch.equal(ro.view(torch.int16), ro2.view(torch.int16))
    )


@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("n", [1, 33, 200, BOUND])
def test_exact_writes_the_two_launches_bytes(n, scale):
    """``exact`` (ATOM_MINIMAX_M3_FLY_NORM): the bytes of the combine tail, then ``gemma_norm``'s input norm."""
    c = make_case(n, scale, seed=n * 7 + int(scale * 2))
    ref = unfused(c, gemma_norm.minimax_m3_norm_mxfp8)
    got = fused(c, exact=True)
    for a, b in zip(got, ref):
        assert torch.equal(a[:n].view(torch.uint8), b.view(torch.uint8))
    q, qs, ro = got
    assert (q[n:] == 0x7F).all() and (qs[n:] == 0x7F).all() and (ro[n:] == -3.0).all()


@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_exact_off_the_common_path(scale):
    """The same for NaN, infinities, zeros of either sign and subnormals in a slot, the addend or the residual."""
    c = make_case(17, scale, seed=3)
    for i, v in enumerate((float("nan"), float("inf"), float("-inf"), 1e-39, -0.0)):
        c.comb[i * TOPK + i % TOPK, 50 * i] = v
        c.add[5 + i, 50 * i] = v
        c.res[10 + i, 50 * i] = v
    c.comb[15 * TOPK : 16 * TOPK], c.add[15], c.res[15] = -0.0, -0.0, -0.0
    c.comb[16 * TOPK : 17 * TOPK], c.add[16], c.res[16] = 3 * 2.0**-133, 0.0, 0.0
    ref = unfused(c, gemma_norm.minimax_m3_norm_mxfp8)
    for a, b in zip(fused(c, exact=True), ref):
        assert torch.equal(a[: c.n].view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("exact", [False, True])
def test_zero_rows_launch_writes_nothing(exact):
    c = make_case(0, 1.0, seed=5)
    q, qs, ro = fused(c, exact)
    assert (q == 0x7F).all() and (qs == 0x7F).all() and (ro == -3.0).all()


def test_production_builds_compile():
    """The builds production launches, each behind the cross-device barrier: the plain tail and the fused one.
    The tests above build the fused launch without the barrier, so this is what traces ``_arrive_and_wait``.
    Compile-only (no peers on one GPU): nothing runs."""
    from atom.mono.runtime.compile import compile_only

    c = make_case(8, 2.5, seed=7)
    q = torch.empty(c.n, H, dtype=torch.uint8, device="cuda")
    qs = torch.empty(c.n, H // 32, dtype=torch.uint8, device="cuda")
    ro = torch.empty(c.n, H, dtype=torch.bfloat16, device="cuda")
    call = T._Call(
        args=c.args,
        out=torch.empty_like(c.add),
        n=c.n,
        hidden=H,
        bound=BOUND,
        scale=2.5,
    )
    with compile_only():
        T._plain_launch(call)
        for exact in (False, True):
            T._norm_launch(call, c.res, c.w, EPS, q, qs, ro, exact=exact)
