# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU parity tests for the gfx942 factorized multi-token T<=4 ReplaySSM kernel."""

import pytest
import torch
import triton

from atom.model_ops.fla_ops.replayssm import (
    _replay_dot_mode,
    _replayssm_factorized_t4_fwd_kernel,
    _replayssm_fwd_kernel,
    _serial_launch_config,
    replayssm_flush_wait,
)

# Exercises the gfx942-specific factorized T<=4 ReplaySSM kernel.
pytestmark = pytest.mark.arch("gfx942")


def _run_parity(
    *,
    lens: list[int],
    init_write_pos: int,
    H: int,
    HV: int,
    use_qk_l2norm: bool,
    g_override: torch.Tensor | None = None,
    pad_indices: tuple[int, ...] = (),
):
    torch.manual_seed(42)
    device = "cuda"
    K = V = 128
    CAP = 32
    T_MAX = 4
    N = len(lens)

    cu_seqlens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    T_tot = int(cu_seqlens[-1].item())
    num_slots = N + 4

    q = torch.randn(1, T_tot, H, K, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(1, T_tot, H, K, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(1, T_tot, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    if g_override is not None:
        g = g_override.to(device=device, dtype=torch.float32)
    else:
        g = -torch.rand(1, T_tot, HV, dtype=torch.float32, device=device) * 0.15
    beta = torch.sigmoid(torch.randn(1, T_tot, HV, dtype=torch.float32, device=device))

    ckpt_ref = (
        torch.randn(num_slots, HV, K, V, dtype=torch.float32, device=device) * 0.05
    )
    buf_k_ref = (
        torch.randn(num_slots, HV, CAP, K, dtype=torch.bfloat16, device=device) * 0.05
    )
    buf_u_ref = (
        torch.randn(num_slots, HV, CAP, V, dtype=torch.bfloat16, device=device) * 0.05
    )
    buf_g_ref = (
        -torch.rand(num_slots, HV, CAP, dtype=torch.float32, device=device) * 0.15
    )

    ckpt_fac = ckpt_ref.clone()
    buf_k_fac = buf_k_ref.clone()
    buf_u_fac = buf_u_ref.clone()
    buf_g_fac = buf_g_ref.clone()

    write_pos = torch.full(
        (num_slots,), init_write_pos, dtype=torch.int32, device=device
    )
    slot_idx = torch.arange(N, dtype=torch.int32, device=device)
    for pad_i in pad_indices:
        slot_idx[pad_i] = -1

    o_fac = torch.full((T_tot, HV, V), 99.0, dtype=torch.bfloat16, device=device)
    o_ref = torch.full((T_tot, HV, V), 99.0, dtype=torch.bfloat16, device=device)
    flush_arrivals = torch.zeros(num_slots, HV, dtype=torch.int32, device=device)

    BH = max(16, triton.next_power_of_2(CAP - T_MAX))
    scale = K**-0.5

    _replayssm_factorized_t4_fwd_kernel[(1, N * HV)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o_fac,
        ckpt=ckpt_fac,
        buf_k=buf_k_fac,
        buf_u=buf_u_fac,
        buf_g=buf_g_fac,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        scale=scale,
        N=N,
        T_TOT=T_tot,
        T_MAX=T_MAX,
        CAP=CAP,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=128,
        BV=128,
        BH=BH,
        BK_TILE=64,
        stride_ckpt_slot=ckpt_fac.stride(0),
        stride_bufk_slot=buf_k_fac.stride(0),
        stride_bufk_pos=buf_k_fac.stride(2),
        stride_bufk_hv=buf_k_fac.stride(1),
        stride_bufu_slot=buf_u_fac.stride(0),
        stride_bufu_pos=buf_u_fac.stride(2),
        stride_bufu_hv=buf_u_fac.stride(1),
        stride_bufg_slot=buf_g_fac.stride(0),
        stride_bufg_pos=buf_g_fac.stride(2),
        stride_bufg_hv=buf_g_fac.stride(1),
        stride_beta_tok=beta.stride(1),
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        num_warps=1,
        num_stages=2,
    )

    BV, nw, ns = _serial_launch_config(N, HV, V, T_MAX, False)
    NV = triton.cdiv(V, BV)
    _replayssm_fwd_kernel[(NV, N * HV)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o_ref,
        ckpt=ckpt_ref,
        buf_k=buf_k_ref,
        buf_u=buf_u_ref,
        buf_g=buf_g_ref,
        flush_arrivals=flush_arrivals,
        WAIT=replayssm_flush_wait(),
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        scale=scale,
        N=N,
        T_TOT=T_tot,
        T_MAX=T_MAX,
        CAP=CAP,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=128,
        BV=BV,
        BH=BH,
        stride_ckpt_slot=ckpt_ref.stride(0),
        stride_bufk_slot=buf_k_ref.stride(0),
        stride_bufk_pos=buf_k_ref.stride(2),
        stride_bufk_hv=buf_k_ref.stride(1),
        stride_bufu_slot=buf_u_ref.stride(0),
        stride_bufu_pos=buf_u_ref.stride(2),
        stride_bufu_hv=buf_u_ref.stride(1),
        stride_bufg_slot=buf_g_ref.stride(0),
        stride_bufg_pos=buf_g_ref.stride(2),
        stride_bufg_hv=buf_g_ref.stride(1),
        stride_beta_tok=beta.stride(1),
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        IS_KDA=False,
        IS_BETA_HEADWISE=False,
        DOT_MODE=_replay_dot_mode(buf_u_ref.dtype),
        T1_FAST=False,
        T1_TILED=False,
        num_warps=nw,
        num_stages=ns,
    )

    torch.testing.assert_close(o_fac, o_ref, atol=1.5e-2, rtol=1.5e-2)
    for pad_i in pad_indices:
        b, e = int(cu_seqlens[pad_i].item()), int(cu_seqlens[pad_i + 1].item())
        assert torch.count_nonzero(o_fac[b:e]) == 0
    torch.testing.assert_close(ckpt_fac, ckpt_ref, atol=2e-3, rtol=2e-3)
    do_flush = init_write_pos + 2 * T_MAX > CAP
    base = 0 if do_flush else init_write_pos
    for i in range(N):
        s = int(slot_idx[i].item())
        if s < 0:
            continue
        t_len = lens[i]
        torch.testing.assert_close(
            buf_u_fac[s, :, base : base + t_len],
            buf_u_ref[s, :, base : base + t_len],
            atol=1.5e-2,
            rtol=1.5e-2,
        )
        torch.testing.assert_close(
            buf_k_fac[s, :, base : base + t_len],
            buf_k_ref[s, :, base : base + t_len],
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            buf_g_fac[s, :, base : base + t_len],
            buf_g_ref[s, :, base : base + t_len],
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("use_qk_l2norm", [False, True])
@pytest.mark.parametrize(
    "init_write_pos", [0, 12, 25], ids=["empty", "nonflush", "flush"]
)
@pytest.mark.parametrize(
    "N, H, HV", [(16, 4, 8), (16, 8, 16)], ids=["nhv128", "nhv256"]
)
def test_factorized_t4_matches_serial_kernel(use_qk_l2norm, init_write_pos, N, H, HV):
    """Compare factorized T<=4 against _replayssm_fwd_kernel across variable T in
    {1,2,3,4}, PAD_SLOT_ID rows, non-flush and flush steps, and optional QK L2 norm."""
    lens = [(i % 4) + 1 for i in range(N)]
    _run_parity(
        lens=lens,
        init_write_pos=init_write_pos,
        H=H,
        HV=HV,
        use_qk_l2norm=use_qk_l2norm,
        pad_indices=(2, N - 1),
    )


def test_factorized_t4_large_reset_gate_preserves_interval_decays():
    """Regression test: a large negative reset gate (-1e8) on token 0 must not erase
    subsequent interval decays (e20, e30, e31) via FP32 prefix subtraction."""
    N, H, HV = 16, 4, 8
    lens = [4] * N
    pattern = torch.tensor([-1e8, -1.0, -1.0, -1.0], dtype=torch.float32)
    g = pattern.repeat(N)[:, None].expand(4 * N, HV).contiguous().unsqueeze(0)
    _run_parity(
        lens=lens,
        init_write_pos=0,
        H=H,
        HV=HV,
        use_qk_l2norm=False,
        g_override=g,
    )
