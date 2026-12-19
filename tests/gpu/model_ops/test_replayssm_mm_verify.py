# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx950 matrix-product ReplaySSM verify (`_replayssm_mm3_fwd_kernel`) and the
split-K hyper-connection down GEMM (`hc_down_silu`) against the kernels they replace.

ReplaySSM: on the same step the checkpoint (flushing slots included) and the g records
match the serial kernel bit for bit, the k records to one BF16 ulp, and outputs and u
records agree at BF16 rounding. HC: d and the scaled-SiLU gate match the GEMM + `scaled_silu` pair at BF16
rounding."""

import pytest
import torch

from atom.model_ops.fla_ops import replayssm as replay

pytestmark = pytest.mark.arch("gfx950")

H, HV, D, CAP = 16, 48, 128, 16  # Qwen3.8-Flash-Next GDN, TP1


def _step(n, window, cursors, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    slots = n + 2
    lens = [window - (i % 2) if window > 2 else window for i in range(n)]
    t = sum(lens)
    write_pos = torch.zeros(slots, dtype=torch.int32, device="cuda")
    write_pos[1 : n + 1] = torch.tensor(cursors, dtype=torch.int32, device="cuda")
    state = {
        "ckpt": torch.randn(slots, HV, D, D, device="cuda", generator=g) * 0.05,
        "buf_k": (torch.randn(slots, HV, CAP, D, device="cuda", generator=g) * 0.1).to(
            torch.bfloat16
        ),
        "buf_u": (torch.randn(slots, HV, CAP, D, device="cuda", generator=g) * 0.1).to(
            torch.bfloat16
        ),
        "buf_g": -torch.rand(slots, HV, CAP, device="cuda", generator=g) * 0.1,
    }
    inputs = {
        "q": torch.randn(1, t, H, D, device="cuda", generator=g).to(torch.bfloat16),
        "k": torch.randn(1, t, H, D, device="cuda", generator=g).to(torch.bfloat16),
        "v": (torch.randn(1, t, HV, D, device="cuda", generator=g) * 0.1).to(
            torch.bfloat16
        ),
        "g": -torch.rand(1, t, HV, device="cuda", generator=g) * 0.1,
        "beta": (torch.rand(1, t, HV, device="cuda", generator=g) * 0.5).to(
            torch.bfloat16
        ),
        "write_pos": write_pos,
        "slot_idx": torch.arange(1, n + 1, dtype=torch.int32, device="cuda"),
        "cu_seqlens": torch.tensor([0] + lens, device="cuda").cumsum(0).int(),
        "max_query_len": window,
        "use_qk_l2norm_in_kernel": True,
        "flush_arrivals": torch.zeros(slots, HV, dtype=torch.int32, device="cuda"),
        "flush_wait": replay.replayssm_flush_wait(),
    }
    return state, inputs


def _run(state, inputs, mm, monkeypatch):
    monkeypatch.setattr(replay, "_MM_VERIFY", mm)
    state = {k: v.clone() for k, v in state.items()}
    out = replay.replayssm_gated_delta_rule(**inputs, **state)
    return out.float(), state


@pytest.mark.parametrize(
    "n,window,cursors",
    [
        (2, 2, [0, 5]),
        (4, 4, [0, 3, 8, 9]),  # 9: flushes (h + 2T > CAP)
        (17, 4, [i % 12 for i in range(17)]),
        (34, 4, [(3 * i) % 12 for i in range(34)]),
    ],
)
def test_mm_verify_matches_serial(n, window, cursors, monkeypatch):
    state, inputs = _step(n, window, cursors)
    o_ref, ref = _run(state, inputs, False, monkeypatch)
    o_mm, mm = _run(state, inputs, True, monkeypatch)
    assert torch.equal(mm["ckpt"], ref["ckpt"])
    # k records: the l2 norm's fp32 sum runs in another order; at most one BF16 ulp.
    k_ref, k_mm = ref["buf_k"].float(), mm["buf_k"].float()
    assert ((k_mm - k_ref).abs() <= k_ref.abs() * 2.0**-7).all()
    assert torch.equal(mm["buf_g"], ref["buf_g"])
    scale = o_ref.abs().max()
    assert (o_mm - o_ref).abs().max() <= 1e-2 * scale
    u_ref, u_mm = ref["buf_u"].float(), mm["buf_u"].float()
    assert (u_mm - u_ref).abs().max() <= 1e-2 * u_ref.abs().max()


def _spy_mm3(monkeypatch):
    calls = []
    kernel = replay._replayssm_mm3_fwd_kernel
    monkeypatch.setattr(
        replay,
        "_replayssm_mm3_fwd_kernel",
        type(
            "Spy",
            (),
            {"__getitem__": lambda self, grid: (calls.append(grid), kernel[grid])[1]},
        )(),
    )
    return calls


def test_mm_verify_single_sequence_keeps_serial(monkeypatch):
    calls = _spy_mm3(monkeypatch)
    state, inputs = _step(1, 4, [3])
    _run(state, inputs, True, monkeypatch)
    assert not calls
    state, inputs = _step(2, 4, [3, 4])
    _run(state, inputs, True, monkeypatch)
    assert calls


def test_mm_verify_only_on_the_auto_route(monkeypatch):
    calls = _spy_mm3(monkeypatch)
    state, inputs = _step(4, 4, [0, 3, 8, 9])
    _run(state, {**inputs, "route": "serial"}, True, monkeypatch)
    assert not calls
    _run(state, {**inputs, "route": "auto"}, True, monkeypatch)
    assert calls


def test_mm_verify_keeps_serial_outside_its_shapes(monkeypatch):
    calls = _spy_mm3(monkeypatch)
    # a 5-token window: (I + A)^-1 = (I - A)(I + A^2) is exact only up to 4 tokens
    state, inputs = _step(4, 5, [0, 1, 2, 3])
    _run(state, inputs, True, monkeypatch)
    # head-wise beta [1, T, HV, V]
    state, inputs = _step(4, 4, [0, 3, 8, 9])
    inputs["beta"] = inputs["beta"][..., None].expand(-1, -1, -1, D).contiguous()
    _run(state, inputs, True, monkeypatch)
    # a BF16 checkpoint
    state, inputs = _step(4, 4, [0, 3, 8, 9])
    state["ckpt"] = state["ckpt"].to(torch.bfloat16)
    _run(state, inputs, True, monkeypatch)
    assert not calls


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_mm_verify_keeps_serial_for_other_record_dtypes(dtype, monkeypatch):
    calls = _spy_mm3(monkeypatch)
    state, inputs = _step(4, 4, [0, 3, 8, 9])
    state["buf_k"], state["buf_u"] = state["buf_k"].to(dtype), state["buf_u"].to(dtype)
    _run(state, inputs, True, monkeypatch)
    assert not calls


@pytest.mark.parametrize("mm", [False, True])
def test_mm_verify_zeroes_padded_rows(mm, monkeypatch):
    # a padded CUDA-graph batch: entry 1 is idle (PAD_SLOT_ID) and its rows must
    # come out zero whatever the destination held, as the serial kernel writes them
    state, inputs = _step(4, 4, [0, 3, 8, 9])
    inputs["slot_idx"][1] = -1
    t = inputs["q"].shape[1]
    inputs["o"] = torch.full((t, HV, D), float("nan"), device="cuda").to(torch.bfloat16)
    o, _ = _run(state, inputs, mm, monkeypatch)
    o = o.reshape(t, HV, D)
    bos, eos = inputs["cu_seqlens"][1].item(), inputs["cu_seqlens"][2].item()
    assert torch.equal(o[bos:eos], torch.zeros_like(o[bos:eos]))
    assert not o.isnan().any()


def test_hc_splitk_dispatch_rows(monkeypatch):
    from atom.model_ops.qwen4_exp import hyperconnection as hcm

    monkeypatch.setattr(hcm, "_HC_SPLITK", True)
    lo, hi = hcm.HC_SPLITK_ROWS
    k = 4 * 2560  # Qwen3.8-Flash-Next: hc 4, hidden 2560
    assert [hcm.use_hc_splitk(r, k) for r in (lo - 1, lo, hi, hi + 1)] == [
        False,
        True,
        True,
        False,
    ]
    # hidden 2304 with hc 4: K = 9216 is no whole number of split-K tiles
    assert not hcm.use_hc_splitk(136, 4 * 2304)
    monkeypatch.setattr(hcm, "_HC_SPLITK", False)
    assert not hcm.use_hc_splitk(lo, k)


@pytest.mark.parametrize("rows", [128, 136, 160, 256])
def test_hc_down_silu_matches_gemm_and_silu(rows):
    from aiter.tuned_gemm import tgemm

    from atom.model_ops.qwen4_exp.ops.gated import scaled_silu
    from atom.model_ops.qwen4_exp.ops.hc_fused import hc_down_silu

    torch.manual_seed(rows)
    hc, hidden, rank = 4, 2560, 320
    normed = torch.randn(rows, hc * hidden, device="cuda").to(torch.bfloat16)
    w_cat = (torch.randn(rank + hc, hc * hidden, device="cuda") * 0.01).to(
        torch.bfloat16
    )
    d_ref = tgemm.mm(normed, w_cat, otype=torch.bfloat16)
    gate_ref = scaled_silu(d_ref[:, :rank], hc)
    d, gate = hc_down_silu(normed, w_cat, rank, hc)
    assert d.shape == d_ref.shape and gate.shape == gate_ref.shape
    tol = 1e-2 * d_ref.float().abs().max()
    assert (d.float() - d_ref.float()).abs().max() <= tol
    assert (gate.float() - gate_ref.float()).abs().max() <= tol
