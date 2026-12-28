# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pool-static route contracts and CPU public-dispatch crossover/argument wiring."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture
def resolve(monkeypatch):
    with atom_under_stubs() as load:
        replay = load("atom.model_ops.fla_ops.replayssm")
        monkeypatch.setattr(replay, "get_gfx_runtime", lambda: "gfx942")
        monkeypatch.setattr(replay.triton, "cdiv", lambda a, b: (a + b - 1) // b)
        monkeypatch.setattr(
            replay.triton,
            "next_power_of_2",
            lambda n: 1 << max(n - 1, 0).bit_length(),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(multi_processor_count=80),
        )

        def call(route="auto", **changes):
            shape = {
                "max_query_len": 4,
                "num_v_heads": 8,
                "head_k_dim": 128,
                "head_v_dim": 128,
                "ckpt_dtype": torch.float32,
                "record_dtype": torch.bfloat16,
                "cache_len": 32,
                "auto_factorized": True,
            }
            shape.update(changes)
            return replay.resolve_replayssm_route(route, **shape)

        yield replay, call


def test_sglang_measured_pool_selects_factorized(resolve):
    _, call = resolve
    assert call() == "factorized"
    assert call("serial") == "serial"


@pytest.mark.parametrize(
    "changes",
    [
        {"max_query_len": 1},
        {"max_query_len": 2},
        {"max_query_len": 3},
        {"cache_len": 16},
        {"cache_len": 68},
        {"cache_len": 33},
        {"num_v_heads": 48},
        {"auto_factorized": False},
        {"is_kda": True},
        {"head_k_dim": 64},
        {"head_v_dim": 64},
        {"ckpt_dtype": torch.bfloat16},
        {"record_dtype": torch.float32},
    ],
)
def test_unmeasured_auto_pool_retains_existing_route(resolve, changes):
    _, call = resolve
    assert call(**changes) == "auto"


@pytest.mark.parametrize("cu", [64, 104, 304])
def test_other_cu_counts_do_not_automatically_opt_in(resolve, monkeypatch, cu):
    replay, call = resolve
    monkeypatch.setattr(
        replay.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=cu),
    )
    assert call() == "auto"


@pytest.mark.parametrize(
    "physical_cu, override, expected",
    [(304, "80", "auto"), (80, "304", "factorized")],
)
def test_cu_override_cannot_change_physical_eligibility(
    resolve, monkeypatch, physical_cu, override, expected
):
    _, call = resolve
    monkeypatch.setenv("CU_NUM", override)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    def properties(device):
        assert device == 3
        return SimpleNamespace(multi_processor_count=physical_cu)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert call() == expected
    # Explicit supported pools are not restricted to the measured 80-CU device.
    assert call("factorized") == "factorized"


@pytest.mark.parametrize("gfx", ["gfx950", "gfx1250", "gfx90a"])
def test_other_architectures_keep_existing_route(resolve, monkeypatch, gfx):
    replay, call = resolve
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
    assert call() == "auto"
    with pytest.raises(ValueError, match="factorized"):
        call("factorized")


@pytest.mark.parametrize("window, cap", [(1, 16), (2, 16), (3, 32), (4, 68)])
def test_explicit_factorized_validates_supported_unmeasured_pools(resolve, window, cap):
    _, call = resolve
    assert call("factorized", max_query_len=window, cache_len=cap) == "factorized"


@pytest.mark.parametrize(
    "changes",
    [
        {"max_query_len": 5},
        {"cache_len": 7},
        {"cache_len": 69},
        {"head_k_dim": 64},
        {"head_v_dim": 64},
        {"is_kda": True},
        {"ckpt_dtype": torch.bfloat16},
        {"record_dtype": torch.float32},
    ],
)
def test_explicit_factorized_fails_off_shape(resolve, changes):
    _, call = resolve
    with pytest.raises(ValueError, match="factorized"):
        call("factorized", **changes)


@pytest.mark.parametrize("window", [1, 2, 3, 4])
def test_explicit_factorized_rejects_history_beyond_bh64(resolve, window):
    _, call = resolve
    assert (
        call("factorized", max_query_len=window, cache_len=window + 64) == "factorized"
    )
    with pytest.raises(ValueError, match="factorized"):
        call("factorized", max_query_len=window, cache_len=window + 65)


class _LaunchSpy:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _make_dispatch_tensors(replay, *, N, H, HV, max_query_len, cache_len, T_tot=None):
    if T_tot is None:
        T_tot = N * max_query_len
    K = V = 128
    num_slots = N + 1
    k_shape, u_shape, g_shape = replay.replayssm_buffer_shapes(
        cache_len, HV, K, V, False
    )
    q = torch.empty(1, T_tot, H, K, dtype=torch.bfloat16)
    k = torch.empty(1, T_tot, H, K, dtype=torch.bfloat16)
    v = torch.empty(1, T_tot, HV, V, dtype=torch.bfloat16)
    g = torch.empty(1, T_tot, HV, dtype=torch.float32)
    beta = torch.empty(1, T_tot, HV, dtype=torch.bfloat16)
    ckpt = torch.empty(num_slots, HV, K, V, dtype=torch.float32)
    buf_k = torch.empty((num_slots, *k_shape), dtype=torch.bfloat16)
    buf_u = torch.empty((num_slots, *u_shape), dtype=torch.bfloat16)
    buf_g = torch.empty((num_slots, *g_shape), dtype=torch.float32)
    write_pos = torch.zeros(num_slots, dtype=torch.int32)
    slot_idx = torch.arange(N, dtype=torch.int32)
    cu_seqlens = torch.linspace(0, T_tot, N + 1, dtype=torch.int32)
    flush_arrivals = torch.zeros(num_slots, HV, dtype=torch.int32)
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "ckpt": ckpt,
        "buf_k": buf_k,
        "buf_u": buf_u,
        "buf_g": buf_g,
        "write_pos": write_pos,
        "slot_idx": slot_idx,
        "cu_seqlens": cu_seqlens,
        "flush_arrivals": flush_arrivals,
        "flush_wait": "s_waitcnt vmcnt(0)",
    }


@pytest.mark.parametrize(
    "requested_route, N, HV, expect_factorized",
    [
        ("auto", 15, 8, False),
        ("auto", 16, 8, True),
        ("auto", 7, 16, False),
        ("auto", 8, 16, True),
        ("auto", 3, 32, False),
        ("auto", 4, 32, True),
        ("serial", 16, 8, False),
    ],
    ids=[
        "auto-hv8-below-128",
        "auto-hv8-at-128",
        "auto-hv16-below-128",
        "auto-hv16-at-128",
        "auto-hv32-below-128",
        "auto-hv32-at-128",
        "explicit-serial-at-128",
    ],
)
def test_public_dispatch_enforces_factorized_crossover_from_resolved_route(
    resolve, monkeypatch, requested_route, N, HV, expect_factorized
):
    replay, call = resolve
    resolved = call(requested_route, num_v_heads=HV)
    assert resolved == ("serial" if requested_route == "serial" else "factorized")

    fact_spy = _LaunchSpy()
    serial_spy = _LaunchSpy()
    monkeypatch.setattr(replay, "_replayssm_factorized_t4_fwd_kernel", fact_spy)
    monkeypatch.setattr(replay, "_replayssm_fwd_kernel", serial_spy)

    tensors = _make_dispatch_tensors(
        replay, N=N, H=4, HV=HV, max_query_len=4, cache_len=32
    )
    out = replay.replayssm_gated_delta_rule(**tensors, max_query_len=4, route=resolved)
    assert out.shape == (1, N * 4, HV, 128)
    if expect_factorized:
        assert len(fact_spy.calls) == 1 and serial_spy.calls == []
        assert fact_spy.calls[0][0] == (1, N * HV)
    else:
        assert len(serial_spy.calls) == 1 and fact_spy.calls == []


@pytest.mark.parametrize(
    "requested_route, max_query_len, cache_len, expected_bh, use_qk_l2norm, scale",
    [
        ("auto", 4, 32, 32, True, 0.125),
        ("auto", 4, 32, 32, False, 0.25),
        ("factorized", 3, 67, 64, True, 0.375),
        ("factorized", 1, 16, 16, False, 0.5),
    ],
    ids=[
        "auto-t4-bh32-norm",
        "auto-t4-bh32-nonorm",
        "explicit-t3-bh64",
        "explicit-t1-bh16",
    ],
)
def test_public_dispatch_forwards_window_scale_norm_and_strides(
    resolve,
    monkeypatch,
    requested_route,
    max_query_len,
    cache_len,
    expected_bh,
    use_qk_l2norm,
    scale,
):
    replay, call = resolve
    resolved = call(
        requested_route,
        max_query_len=max_query_len,
        cache_len=cache_len,
        num_v_heads=8,
    )
    assert resolved == "factorized"

    fact_spy = _LaunchSpy()
    serial_spy = _LaunchSpy()
    monkeypatch.setattr(replay, "_replayssm_factorized_t4_fwd_kernel", fact_spy)
    monkeypatch.setattr(replay, "_replayssm_fwd_kernel", serial_spy)

    # Use T_tot != max_query_len so swapping T_MAX and T_TOT is caught.
    N, H, HV = 16, 4, 8
    T_tot = N * max_query_len + 3
    tensors = _make_dispatch_tensors(
        replay,
        N=N,
        H=H,
        HV=HV,
        max_query_len=max_query_len,
        cache_len=cache_len,
        T_tot=T_tot,
    )
    out = replay.replayssm_gated_delta_rule(
        **tensors,
        max_query_len=max_query_len,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        route=resolved,
    )

    assert out.shape == (1, T_tot, HV, 128)
    assert serial_spy.calls == []
    assert len(fact_spy.calls) == 1
    grid, _, kw = fact_spy.calls[0]
    assert grid == (1, N * HV)
    assert kw["T_MAX"] == max_query_len
    assert kw["T_TOT"] == T_tot
    assert kw["N"] == N
    assert kw["CAP"] == cache_len
    assert kw["H"] == H and kw["HV"] == HV and kw["K"] == 128 and kw["V"] == 128
    assert kw["BH"] == expected_bh
    assert kw["scale"] == pytest.approx(scale)
    assert kw["USE_QK_L2NORM_IN_KERNEL"] is use_qk_l2norm
    assert kw["stride_ckpt_slot"] == tensors["ckpt"].stride(0)
    assert kw["stride_bufk_slot"] == tensors["buf_k"].stride(0)
    assert kw["stride_bufk_hv"] == tensors["buf_k"].stride(1)
    assert kw["stride_bufk_pos"] == tensors["buf_k"].stride(2)
    assert kw["stride_bufk_pos"] != kw["stride_bufk_hv"]
    assert kw["stride_bufu_slot"] == tensors["buf_u"].stride(0)
    assert kw["stride_bufu_hv"] == tensors["buf_u"].stride(1)
    assert kw["stride_bufu_pos"] == tensors["buf_u"].stride(2)
    assert kw["stride_bufg_slot"] == tensors["buf_g"].stride(0)
    assert kw["stride_bufg_hv"] == tensors["buf_g"].stride(1)
    assert kw["stride_bufg_pos"] == tensors["buf_g"].stride(2)
    assert kw["stride_beta_tok"] == tensors["beta"].stride(1)
    assert kw["num_warps"] == 2 and kw["num_stages"] == 2
