# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU numerical parity tests for AMD Wave32 FLA and GDN operators."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "FLA/GDN Triton kernels require a ROCm/CUDA GPU",
        allow_module_level=True,
    )

from atom.model_ops.fla_ops import utils as fla_utils
from atom.model_ops.fla_ops.chunk_delta_h_vk import chunk_gated_delta_rule_fwd_h_vk
from atom.model_ops.fla_ops.wy_fast import recompute_w_u_fwd


def test_is_validated_amd_wave32_excludes_nvidia_and_is_fork_safe_on_cdna(monkeypatch):
    from types import SimpleNamespace

    # On CDNA (gfx942/gfx950), is_validated_amd_wave32() must short-circuit via
    # get_gfx_runtime() WITHOUT touching torch.cuda.current_device() (fork-safe).
    def _forbid_cuda():
        raise AssertionError("torch.cuda.current_device() must not run on CDNA")

    for cdna_arch in ("gfx942", "gfx950", "gfx1250", "gfx1100"):
        monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", None)
        monkeypatch.setattr(fla_utils, "is_amd", True)
        monkeypatch.setattr(
            "aiter.jit.utils.chip_info.get_gfx_runtime", lambda a=cdna_arch: a
        )
        monkeypatch.setattr(torch.cuda, "current_device", _forbid_cuda)
        assert fla_utils.is_validated_amd_wave32() is False

    # NVIDIA CUDA (is_amd=False) must return False; gfx1201 wave32 returns True
    for is_amd_val, warp_sz, arch, expect in [
        (False, 32, "gfx1201", False),
        (True, 64, "gfx1201", False),
        (True, 32, "gfx1201", True),
    ]:
        monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", None)
        monkeypatch.setattr(fla_utils, "is_amd", is_amd_val)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _d=0, ws=warp_sz: SimpleNamespace(warp_size=ws),
        )
        monkeypatch.setattr(
            "aiter.jit.utils.chip_info.get_gfx_runtime", lambda a=arch: a
        )
        assert fla_utils.is_validated_amd_wave32() is expect


def test_chunk_delta_h_vk_and_wy_fast_numerical_parity():
    torch.manual_seed(0)
    T, H, K, V, BT = 128, 4, 128, 128, 64
    k = torch.randn((1, T, H, K), device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn((1, T, H, V), device="cuda", dtype=torch.bfloat16) * 0.1
    beta = torch.rand((1, T, H), device="cuda", dtype=torch.float32) * 0.5
    g = -torch.rand((1, T, H), device="cuda", dtype=torch.float32) * 0.2
    A = (
        torch.eye(BT, device="cuda", dtype=torch.bfloat16)
        .view(1, 1, BT, 1, BT)
        .expand(1, T // BT, BT, H, BT)
        .reshape(1, T, H, BT)
        .contiguous()
    )
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, g_cumsum=g, A=A, cu_seqlens=cu)
    ref_u = (beta.unsqueeze(-1) * v.float()).to(torch.bfloat16)
    ref_w = ((beta * torch.exp(g)).unsqueeze(-1) * k.float()).to(torch.bfloat16)
    torch.testing.assert_close(u, ref_u, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w, ref_w, atol=2e-2, rtol=2e-2)

    h, v_new, final_state = chunk_gated_delta_rule_fwd_h_vk(
        k=k, w=w, u=u, g=g, cu_seqlens=cu, chunk_size=BT, output_final_state=True
    )
    h_ref = torch.zeros((H, V, K), device="cuda", dtype=torch.float32)
    h_chunks = []
    v_new_chunks = []
    for c in range(T // BT):
        s, e = c * BT, (c + 1) * BT
        h_chunks.append(h_ref.to(torch.bfloat16))
        wc = w[0, s:e].float().transpose(0, 1)
        uc = u[0, s:e].float().transpose(0, 1)
        kc = k[0, s:e].float().transpose(0, 1)
        gc = g[0, s:e].float().transpose(0, 1)
        v_c = uc - torch.bmm(wc, h_ref.transpose(1, 2))
        v_new_chunks.append(v_c.transpose(0, 1).to(torch.bfloat16))
        g_last = gc[:, -1:]
        v_scaled = v_c * torch.exp(g_last - gc).unsqueeze(-1)
        h_ref = h_ref * torch.exp(g_last).unsqueeze(-1) + torch.bmm(
            v_scaled.transpose(1, 2), kc
        )
    ref_v_new = torch.cat(v_new_chunks, dim=0).unsqueeze(0)
    ref_h = torch.stack(h_chunks, dim=0).unsqueeze(0)
    torch.testing.assert_close(v_new, ref_v_new, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(h, ref_h, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(final_state[0], h_ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["varlen_b1", "batched_t1", "batched_multi_t"])
def test_fused_sigmoid_gating_zero_copy_strided_qkv_matches_contiguous(
    monkeypatch, state_dtype, mode
):
    from atom.model_ops.fla_ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(3)
    H, HV, K, V = 8, 16, 128, 128
    packed = 2 * H * K + HV * V
    if mode == "varlen_b1":
        B, T = 1, 8
        mix = torch.randn((T, packed), device="cuda", dtype=torch.bfloat16)
        q_s = mix[:, : H * K].view(1, T, H, K)
        k_s = mix[:, H * K : 2 * H * K].view(1, T, H, K)
        v_s = mix[:, 2 * H * K :].view(1, T, HV, V)
        a = torch.randn((T, HV), device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn((T, HV), device="cuda", dtype=torch.bfloat16) * 0.2
        idx = torch.arange(T, device="cuda", dtype=torch.int32)
        cu = torch.arange(T + 1, device="cuda", dtype=torch.int32)
        n_states = T
    elif mode == "batched_t1":
        B, T = 8, 1
        mix = torch.randn((B, packed), device="cuda", dtype=torch.bfloat16)
        q_s = mix[:, : H * K].view(B, 1, H, K)
        k_s = mix[:, H * K : 2 * H * K].view(B, 1, H, K)
        v_s = mix[:, 2 * H * K :].view(B, 1, HV, V)
        a = torch.randn((B, 1, HV), device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn((B, 1, HV), device="cuda", dtype=torch.bfloat16) * 0.2
        idx = torch.arange(B * T, device="cuda", dtype=torch.int32).view(B, T)
        cu = None
        n_states = B * T
    else:
        B, T = 4, 3
        mix = torch.randn((B, T, packed), device="cuda", dtype=torch.bfloat16)
        q_s = mix[:, :, : H * K].view(B, T, H, K)
        k_s = mix[:, :, H * K : 2 * H * K].view(B, T, H, K)
        v_s = mix[:, :, 2 * H * K :].view(B, T, HV, V)
        a = torch.randn((B, T, HV), device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn((B, T, HV), device="cuda", dtype=torch.bfloat16) * 0.2
        idx = torch.arange(B * T, device="cuda", dtype=torch.int32).view(B, T)
        cu = None
        n_states = B * T

    assert not q_s.is_contiguous() and not v_s.is_contiguous()
    A_log = torch.randn((HV,), device="cuda", dtype=torch.float32) * 0.1
    dt_b = torch.zeros((HV,), device="cuda", dtype=torch.float32)
    st1 = torch.randn((n_states, HV, K, V), device="cuda", dtype=state_dtype) * 0.1
    st2 = st1.clone()

    # Force Wave32 path ON so IS_STRIDED_QKV=True executes even on CDNA CI,
    # and compare against upstream non-Wave32 contiguous path (IS_STRIDED_QKV=False).
    monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", True)
    o_s, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_b,
        q=q_s,
        k=k_s,
        v=v_s,
        initial_state=st1,
        ssm_state_indices=idx,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", False)
    o_c, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_b,
        q=q_s.contiguous(),
        k=k_s.contiguous(),
        v=v_s.contiguous(),
        initial_state=st2,
        ssm_state_indices=idx,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(o_s, o_c, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(st1, st2, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dim", [2048, 4096, 8192])
def test_causal_conv1d_update_wave32_matches_pytorch_ref(monkeypatch, dim):
    from atom.model_ops.mamba_ops.causal_conv1d import causal_conv1d_update

    # Force Wave32 path ON so BLOCK_N=1024/512 executes even on CDNA CI
    monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", True)

    torch.manual_seed(5)
    B, width = 8, 4
    k_sz = dim // 4
    v_sz = dim // 2
    x = torch.randn((B, dim), device="cuda", dtype=torch.bfloat16) * 0.5
    st = (
        torch.randn((B, width - 1, dim), device="cuda", dtype=torch.bfloat16) * 0.5
    ).transpose(1, 2)
    st_ref = st.clone()
    w = torch.randn((dim, width), device="cuda", dtype=torch.bfloat16) * 0.5
    idx = torch.arange(B, device="cuda", dtype=torch.int32)

    q_out, k_out, v_out = causal_conv1d_update(
        x,
        st,
        w,
        k_dim_size=k_sz,
        v_dim_size=v_sz,
        activation="silu",
        conv_state_indices=idx,
        validate_data=False,
    )
    win = torch.cat([st_ref, x.unsqueeze(-1)], dim=-1).float()
    conv_ref = (win * w.float().unsqueeze(0)).sum(dim=-1)
    act_ref = (conv_ref * torch.sigmoid(conv_ref)).to(torch.bfloat16)
    torch.testing.assert_close(q_out, act_ref[:, :k_sz], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, act_ref[:, k_sz : 2 * k_sz], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_out, act_ref[:, 2 * k_sz :], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(st, win[:, :, 1:].to(torch.bfloat16), atol=0.0, rtol=0.0)
