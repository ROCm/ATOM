# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU parity tests for the gfx942 factorized multi-token T<=4 ReplaySSM kernel."""

import pytest
import torch
import triton

from atom.model_ops.fla_ops.replayssm import (
    _replayssm_factorized_t4_fwd_kernel,
    replayssm_flush_wait,
    replayssm_gated_delta_rule,
    resolve_replayssm_route,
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
    cap: int = 32,
    window: int = 4,
    requested_route: str = "auto",
    auto_factorized: bool = True,
):
    torch.manual_seed(42)
    device = "cuda"
    K = V = 128
    CAP = cap
    T_MAX = window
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
        # Keep interval-cancellation errors well above BF16 parity tolerance.
        q *= 2.5
        k *= 2.5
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

    route = resolve_replayssm_route(
        requested_route,
        max_query_len=T_MAX,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        ckpt_dtype=ckpt_ref.dtype,
        record_dtype=buf_u_ref.dtype,
        cache_len=CAP,
        auto_factorized=auto_factorized,
    )
    common = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "write_pos": write_pos,
        "slot_idx": slot_idx,
        "cu_seqlens": cu_seqlens,
        "max_query_len": T_MAX,
        # Non-default scale and norm catch incorrect dispatcher arguments.
        "scale": 0.17,
        "use_qk_l2norm_in_kernel": use_qk_l2norm,
        "flush_arrivals": flush_arrivals,
        "flush_wait": replayssm_flush_wait(),
    }
    replayssm_gated_delta_rule(
        **common,
        ckpt=ckpt_fac,
        buf_k=buf_k_fac,
        buf_u=buf_u_fac,
        buf_g=buf_g_fac,
        route=route,
        o=o_fac,
    )
    replayssm_gated_delta_rule(
        **common,
        ckpt=ckpt_ref,
        buf_k=buf_k_ref,
        buf_u=buf_u_ref,
        buf_g=buf_g_ref,
        route="serial",
        o=o_ref,
    )

    torch.testing.assert_close(o_fac, o_ref, atol=1.5e-2, rtol=1.5e-2)
    for pad_i in pad_indices:
        b, e = int(cu_seqlens[pad_i].item()), int(cu_seqlens[pad_i + 1].item())
        assert torch.count_nonzero(o_fac[b:e]) == 0
    torch.testing.assert_close(ckpt_fac, ckpt_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(buf_u_fac, buf_u_ref, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(buf_k_fac, buf_k_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(buf_g_fac, buf_g_ref, atol=1e-5, rtol=1e-5)
    assert torch.all(write_pos == init_write_pos)


@pytest.mark.parametrize("window", [1, 2, 3, 4])
@pytest.mark.parametrize("cache", [16, 32, "bh64"])
@pytest.mark.parametrize("flush", [False, True])
def test_public_factorized_supported_boundaries(window, cache, flush):
    cap = window + 64 if cache == "bh64" else cache
    _run_parity(
        lens=[window] * 16,
        init_write_pos=cap - 2 * window + int(flush),
        H=4,
        HV=8,
        use_qk_l2norm=True,
        cap=cap,
        window=window,
        requested_route="factorized",
        pad_indices=(3,),
    )


@pytest.mark.parametrize("n", [8, 16, 48, 49])
@pytest.mark.parametrize("flush", [False, True])
def test_public_auto_batch_and_serial_bv_boundaries(n, flush):
    _run_parity(
        lens=[4] * n,
        init_write_pos=25 if flush else 24,
        H=4,
        HV=8,
        use_qk_l2norm=True,
        pad_indices=(1,),
    )


@pytest.mark.parametrize("flush", [False, True])
def test_native_public_auto_retains_serial_default(flush):
    _run_parity(
        lens=[4] * 16,
        init_write_pos=25 if flush else 24,
        H=4,
        HV=8,
        use_qk_l2norm=True,
        auto_factorized=False,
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


def _sequential_oracle_step(
    *,
    q,
    k,
    v,
    g,
    beta,
    ckpt,
    buf_k,
    buf_u,
    buf_g,
    write_pos,
    slot_idx,
    cu_seqlens,
    T_max: int,
    cap: int,
    scale: float,
):
    """FP64 sequential recurrence oracle (free of prefix subtraction)."""
    N = cu_seqlens.numel() - 1
    H = q.shape[2]
    HV, V = v.shape[2], v.shape[3]
    group = HV // H
    T_tot = q.shape[1]

    o_ref = torch.zeros(T_tot, HV, V, dtype=torch.float64, device=q.device)
    ckpt_ref = ckpt.double().clone()
    buf_k_ref = buf_k.double().clone()
    buf_u_ref = buf_u.double().clone()
    buf_g_ref = buf_g.double().clone()

    for i in range(N):
        s = int(slot_idx[i].item())
        bos = int(cu_seqlens[i].item())
        eos = int(cu_seqlens[i + 1].item())
        if s < 0 or eos <= bos:
            continue
        h = max(int(write_pos[s].item()), 0)
        do_flush = h + 2 * T_max > cap
        base = 0 if do_flush else h

        S = ckpt_ref[s].clone()  # [HV, K, V]
        for j in range(h):
            decay = torch.exp(buf_g_ref[s, :, j])[:, None, None]
            S = (
                S * decay
                + buf_k_ref[s, :, j][:, :, None] * buf_u_ref[s, :, j][:, None, :]
            )
        if do_flush:
            ckpt_ref[s] = S

        for t_off, tok in enumerate(range(bos, eos)):
            q_t = q[0, tok].double().repeat_interleave(group, dim=0) * scale
            k_t = k[0, tok].double().repeat_interleave(group, dim=0)
            v_t = v[0, tok].double()
            g_t = g[0, tok].double()
            b_t = beta[0, tok].double()
            S = S * torch.exp(g_t)[:, None, None]
            sk = (S * k_t[:, :, None]).sum(dim=1)
            u_t = b_t[:, None] * (v_t - sk)
            S = S + k_t[:, :, None] * u_t[:, None, :]
            o_ref[tok] = (S * q_t[:, :, None]).sum(dim=1)
            buf_k_ref[s, :, base + t_off] = k_t
            buf_u_ref[s, :, base + t_off] = u_t
            buf_g_ref[s, :, base + t_off] = g_t

    return (
        o_ref.to(q.dtype),
        ckpt_ref.to(ckpt.dtype),
        buf_k_ref.to(buf_k.dtype),
        buf_u_ref.to(buf_u.dtype),
        buf_g_ref.to(buf_g.dtype),
    )


@pytest.mark.parametrize(
    "cap, init_write_pos", [(32, 4), (11, 4)], ids=["nonflush", "flush"]
)
def test_factorized_t4_committed_history_reset_gate_matches_sequential_oracle(
    cap, init_write_pos
):
    """Regression test: committed buf_g=(-1e8, -1, -1, -1) must produce exact
    exclusive suffix weights (exp(-3), exp(-2), exp(-1), 1) for both non-flush
    outputs and flush checkpoint reconstruction."""
    torch.manual_seed(7)
    device = "cuda"
    N, H, HV, K, V, T_MAX = 16, 4, 8, 128, 128, 4
    lens = [4] * N
    cu_seqlens = torch.arange(0, 4 * N + 1, 4, dtype=torch.int32, device=device)
    T_tot = 4 * N
    num_slots = N + 2

    q = torch.randn(1, T_tot, H, K, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(1, T_tot, H, K, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(1, T_tot, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(1, T_tot, HV, dtype=torch.float32, device=device) * 0.15
    beta = torch.sigmoid(torch.randn(1, T_tot, HV, dtype=torch.float32, device=device))

    ckpt = torch.randn(num_slots, HV, K, V, dtype=torch.float32, device=device) * 0.05
    buf_k = (
        torch.randn(num_slots, HV, cap, K, dtype=torch.bfloat16, device=device) * 0.2
    )
    buf_u = (
        torch.randn(num_slots, HV, cap, V, dtype=torch.bfloat16, device=device) * 0.2
    )
    buf_g = torch.zeros(num_slots, HV, cap, dtype=torch.float32, device=device)
    buf_g[:, :, :4] = torch.tensor(
        [-1e8, -1.0, -1.0, -1.0], dtype=torch.float32, device=device
    )

    write_pos = torch.full(
        (num_slots,), init_write_pos, dtype=torch.int32, device=device
    )
    slot_idx = torch.arange(N, dtype=torch.int32, device=device)
    scale = K**-0.5

    o_ref, ckpt_ref, buf_k_ref, buf_u_ref, buf_g_ref = _sequential_oracle_step(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        T_max=T_MAX,
        cap=cap,
        scale=scale,
    )

    o_fac = torch.empty((T_tot, HV, V), dtype=torch.bfloat16, device=device)
    BH = max(16, triton.next_power_of_2(cap - T_MAX))
    _replayssm_factorized_t4_fwd_kernel[(1, N * HV)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o_fac,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        scale=scale,
        N=N,
        T_TOT=T_tot,
        T_MAX=T_MAX,
        CAP=cap,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=128,
        BV=128,
        BH=BH,
        BK_TILE=64,
        stride_ckpt_slot=ckpt.stride(0),
        stride_bufk_slot=buf_k.stride(0),
        stride_bufk_pos=buf_k.stride(2),
        stride_bufk_hv=buf_k.stride(1),
        stride_bufu_slot=buf_u.stride(0),
        stride_bufu_pos=buf_u.stride(2),
        stride_bufu_hv=buf_u.stride(1),
        stride_bufg_slot=buf_g.stride(0),
        stride_bufg_pos=buf_g.stride(2),
        stride_bufg_hv=buf_g.stride(1),
        stride_beta_tok=beta.stride(1),
        USE_QK_L2NORM_IN_KERNEL=False,
        num_warps=4,
        num_stages=2,
    )

    torch.testing.assert_close(o_fac, o_ref, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(ckpt, ckpt_ref, atol=2e-3, rtol=2e-3)
    do_flush = init_write_pos + 2 * T_MAX > cap
    base = 0 if do_flush else init_write_pos
    for i in range(N):
        s = int(slot_idx[i].item())
        t_len = lens[i]
        torch.testing.assert_close(
            buf_u[s, :, base : base + t_len],
            buf_u_ref[s, :, base : base + t_len],
            atol=1.5e-2,
            rtol=1.5e-2,
        )
        torch.testing.assert_close(
            buf_k[s, :, base : base + t_len],
            buf_k_ref[s, :, base : base + t_len],
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            buf_g[s, :, base : base + t_len],
            buf_g_ref[s, :, base : base + t_len],
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("value_heads", [8, 16, 32], ids=["hv8", "hv16", "hv32"])
@pytest.mark.parametrize("at_crossover", [False, True], ids=["below", "at"])
@pytest.mark.parametrize(
    "window, cap, requested_route",
    [(1, 16, "factorized"), (4, 32, "auto")],
    ids=["t1", "t4-auto"],
)
def test_public_factorized_reset_history_crossover(
    value_heads, at_crossover, window, cap, requested_route, record_property
):
    """Every supported head count must replay and dispatch at its own crossover."""
    torch.manual_seed(7)
    device = "cuda"
    H, HV, K, V, history = value_heads // 2, value_heads, 128, 128, 4
    n = 128 // HV - int(not at_crossover)
    tokens = n * window
    q = torch.randn(1, tokens, H, K, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn_like(q) * 0.2
    v = torch.randn(1, tokens, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(1, tokens, HV, device=device) * 0.15
    beta = torch.sigmoid(torch.randn_like(g))
    ckpt = torch.randn(n, HV, K, V, device=device) * 0.05
    buf_k = torch.randn(n, HV, cap, K, dtype=torch.bfloat16, device=device) * 0.2
    buf_u = torch.randn(n, HV, cap, V, dtype=torch.bfloat16, device=device) * 0.2
    buf_g = torch.zeros(n, HV, cap, device=device)
    buf_g[:, :, :history] = torch.tensor([-1e8, -1.0, -1.0, -1.0], device=device)
    write_pos = torch.full((n,), history, dtype=torch.int32, device=device)
    slot_idx = torch.arange(n, dtype=torch.int32, device=device)
    cu_seqlens = torch.arange(0, tokens + 1, window, dtype=torch.int32, device=device)
    common = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "write_pos": write_pos,
        "slot_idx": slot_idx,
        "cu_seqlens": cu_seqlens,
        "scale": K**-0.5,
    }
    expected = _sequential_oracle_step(
        **common,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        T_max=window,
        cap=cap,
    )
    route = resolve_replayssm_route(
        requested_route,
        max_query_len=window,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        ckpt_dtype=ckpt.dtype,
        record_dtype=buf_u.dtype,
        cache_len=cap,
        auto_factorized=True,
    )
    state = {"ckpt": ckpt, "buf_k": buf_k, "buf_u": buf_u, "buf_g": buf_g}
    serial_state = {name: tensor.clone() for name, tensor in state.items()}
    output = torch.empty(tokens, HV, V, dtype=q.dtype, device=device)
    serial_output = torch.empty_like(output)
    flush_arrivals = torch.zeros(n, HV, dtype=torch.int32, device=device)
    serial_arrivals = torch.zeros_like(flush_arrivals)
    flush_wait = replayssm_flush_wait()

    def launch():
        replayssm_gated_delta_rule(
            **common,
            **state,
            max_query_len=window,
            route=route,
            o=output,
            flush_arrivals=flush_arrivals,
            flush_wait=flush_wait,
        )

    # Warm compilation outside the profile. No flush or cursor advance occurs:
    # the launch only overwrites uncommitted rows, never its own input history.
    launch()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        launch()
        torch.cuda.synchronize()
    replayssm_gated_delta_rule(
        **common,
        **serial_state,
        max_query_len=window,
        route="serial",
        o=serial_output,
        flush_arrivals=serial_arrivals,
        flush_wait=flush_wait,
    )
    for actual, serial, reference, tolerance in zip(
        (output, *state.values()),
        (serial_output, *serial_state.values()),
        expected,
        (1.5e-2, 2e-3, 1e-2, 1.5e-2, 1e-5),
    ):
        torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(serial, reference, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(actual, serial, atol=tolerance, rtol=tolerance)

    # Check executed GPU events, not host dispatch names or mocked launch calls.
    kernels = {
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and "_replayssm_" in event.name
    }
    record_property("executed_replay_kernels", sorted(kernels))
    physical_cu = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    pool_factorized = requested_route == "factorized" or physical_cu == 80
    expected_kernel = (
        "_replayssm_factorized_t4_fwd_kernel"
        if pool_factorized and n * HV >= 128
        else "_replayssm_fwd_kernel"
    )
    assert kernels, "profiler did not record executed ReplaySSM GPU kernels"
    assert all(expected_kernel in name for name in kernels), kernels
    assert torch.all(write_pos == history)
