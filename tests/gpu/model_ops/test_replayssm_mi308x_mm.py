# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MI308X (gfx942) GPU parity and dispatch tests for ReplaySSM route='mm'."""

import pytest
import torch

from atom.model_ops.fla_ops import replayssm as replay

pytestmark = pytest.mark.arch("gfx942")


class _LaunchRecorder:
    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = 0

    def __getitem__(self, grid):
        launcher = self.kernel[grid]

        def run(*args, **kwargs):
            self.calls += 1
            return launcher(*args, **kwargs)

        return run


@pytest.mark.parametrize("hv", [8, 16, 32], ids=["hv8", "hv16", "hv32"])
@pytest.mark.parametrize(
    "ckpt_dtype", [torch.float32, torch.bfloat16], ids=["fp32-ckpt", "bf16-ckpt"]
)
@pytest.mark.parametrize("use_qk_l2norm", [False, True], ids=["nonorm", "norm"])
def test_mi308x_mm_matches_serial_with_varlen_pad_and_mixed_flush(
    monkeypatch, hv, ckpt_dtype, use_qk_l2norm
):
    """Variable T in 1..4, PAD_SLOT_ID, mixed flush/non-flush, and custom scale."""
    device = "cuda"
    h, k_dim, v_dim, cap, window = hv // 2, 128, 128, 32, 4
    lens = [1, 2, 3, 4, 4, 2, 3, 4]
    n = len(lens)
    t_tot = sum(lens)
    torch.manual_seed(4573 + hv)

    q = torch.randn(1, t_tot, h, k_dim, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn_like(q) * 0.2
    v = torch.randn(1, t_tot, hv, v_dim, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(1, t_tot, hv, dtype=torch.float32, device=device) * 0.15
    beta = torch.sigmoid(torch.randn_like(g))
    cu_seqlens = torch.tensor(
        [0] + [sum(lens[: i + 1]) for i in range(n)], dtype=torch.int32, device=device
    )
    slot_idx = torch.arange(n, dtype=torch.int32, device=device)
    slot_idx[2] = replay.PAD_SLOT_ID
    write_pos = torch.tensor(
        [0, 5, 10, 24, 25, 26, 12, 25], dtype=torch.int32, device=device
    )
    ckpt0 = torch.randn(n, hv, k_dim, v_dim, dtype=ckpt_dtype, device=device) * 0.05
    bk0 = torch.randn(n, hv, cap, k_dim, dtype=torch.bfloat16, device=device) * 0.2
    bu0 = torch.randn(n, hv, cap, v_dim, dtype=torch.bfloat16, device=device) * 0.2
    bg0 = -torch.rand(n, hv, cap, dtype=torch.float32, device=device) * 0.15
    flush_arrivals = torch.zeros(n, hv, dtype=torch.int32, device=device)
    flush_wait = replay.replayssm_flush_wait()

    monkeypatch.setattr(replay, "is_mi308x", lambda: True)
    route = replay.resolve_replayssm_route(
        "auto",
        max_query_len=window,
        num_v_heads=hv,
        head_k_dim=k_dim,
        head_v_dim=v_dim,
        ckpt_dtype=ckpt_dtype,
        record_dtype=torch.bfloat16,
        cache_len=cap,
        auto_mm=False,
        auto_mm_mi308x=True,
    )
    assert route == "mm"

    mm_rec = _LaunchRecorder(replay._replayssm_mm3_fwd_kernel)
    ser_rec = _LaunchRecorder(replay._replayssm_fwd_kernel)
    monkeypatch.setattr(replay, "_replayssm_mm3_fwd_kernel", mm_rec)
    monkeypatch.setattr(replay, "_replayssm_fwd_kernel", ser_rec)

    c_ser, k_ser, u_ser, g_ser = ckpt0.clone(), bk0.clone(), bu0.clone(), bg0.clone()
    c_mm, k_mm, u_mm, g_mm = ckpt0.clone(), bk0.clone(), bu0.clone(), bg0.clone()

    o_ser = replay.replayssm_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        c_ser,
        k_ser,
        u_ser,
        g_ser,
        write_pos,
        slot_idx,
        cu_seqlens,
        max_query_len=window,
        scale=0.17,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        route="serial",
        flush_arrivals=flush_arrivals,
        flush_wait=flush_wait,
    )
    o_mm = replay.replayssm_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        c_mm,
        k_mm,
        u_mm,
        g_mm,
        write_pos,
        slot_idx,
        cu_seqlens,
        max_query_len=window,
        scale=0.17,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        route=route,
        flush_arrivals=flush_arrivals,
        flush_wait=flush_wait,
    )

    assert ser_rec.calls == 1 and mm_rec.calls == 1
    assert torch.equal(c_mm, c_ser)  # checkpoint flushes are bit-identical
    torch.testing.assert_close(o_mm, o_ser, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(k_mm, k_ser, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(u_mm, u_ser, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(g_mm, g_ser, atol=1e-5, rtol=1e-5)
    assert bool((o_mm[:, cu_seqlens[2] : cu_seqlens[3]] == 0).all())


@pytest.mark.parametrize(
    "hv, n, expect_mm",
    [
        (8, 5, False),
        (8, 6, True),
        (16, 2, False),
        (16, 3, True),
        (32, 2, False),
        (32, 3, True),
    ],
)
def test_mi308x_mm_crossover_executes_expected_kernel(monkeypatch, hv, n, expect_mm):
    device = "cuda"
    h, k_dim, v_dim, cap, window = hv // 2, 128, 128, 32, 4
    t_tot = n * window
    torch.manual_seed(7 + hv + n)

    q = torch.randn(1, t_tot, h, k_dim, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn_like(q) * 0.2
    v = torch.randn(1, t_tot, hv, v_dim, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(1, t_tot, hv, dtype=torch.float32, device=device) * 0.15
    beta = torch.sigmoid(torch.randn_like(g))
    cu_seqlens = torch.arange(0, t_tot + 1, window, dtype=torch.int32, device=device)
    slot_idx = torch.arange(n, dtype=torch.int32, device=device)
    write_pos = torch.full((n,), 25, dtype=torch.int32, device=device)
    ckpt = torch.randn(n, hv, k_dim, v_dim, dtype=torch.float32, device=device) * 0.05
    bk = torch.randn(n, hv, cap, k_dim, dtype=torch.bfloat16, device=device) * 0.2
    bu = torch.randn(n, hv, cap, v_dim, dtype=torch.bfloat16, device=device) * 0.2
    bg = -torch.rand(n, hv, cap, dtype=torch.float32, device=device) * 0.15
    flush_arrivals = torch.zeros(n, hv, dtype=torch.int32, device=device)
    flush_wait = replay.replayssm_flush_wait()

    mm_rec = _LaunchRecorder(replay._replayssm_mm3_fwd_kernel)
    ser_rec = _LaunchRecorder(replay._replayssm_fwd_kernel)
    monkeypatch.setattr(replay, "_replayssm_mm3_fwd_kernel", mm_rec)
    monkeypatch.setattr(replay, "_replayssm_fwd_kernel", ser_rec)

    replay.replayssm_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        ckpt,
        bk,
        bu,
        bg,
        write_pos,
        slot_idx,
        cu_seqlens,
        max_query_len=window,
        use_qk_l2norm_in_kernel=True,
        route="mm",
        flush_arrivals=flush_arrivals,
        flush_wait=flush_wait,
    )
    assert mm_rec.calls == int(expect_mm)
    assert ser_rec.calls == int(not expect_mm)
