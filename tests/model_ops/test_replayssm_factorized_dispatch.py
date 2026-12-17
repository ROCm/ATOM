# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU launcher-spy tests for gfx942 factorized T<=4 ReplaySSM dispatch."""

import pytest
import torch
from aiter_stub import atom_under_stubs


def _next_pow2(n: int) -> int:
    return 1 << (max(int(n), 1) - 1).bit_length()


@pytest.fixture
def replay(monkeypatch):
    with atom_under_stubs() as load:
        module = load("atom.model_ops.fla_ops.replayssm")
        monkeypatch.setattr(module.triton, "next_power_of_2", _next_pow2)
        monkeypatch.setattr(module.triton, "cdiv", lambda a, b: (a + b - 1) // b)
        yield module


def _call_dispatch(
    replay,
    monkeypatch,
    *,
    gfx: str = "gfx942",
    route: str = "auto",
    is_kda: bool = False,
    headwise_beta: bool = False,
    max_query_len: int = 4,
    N: int = 16,
    H: int = 4,
    HV: int = 8,
    K: int = 128,
    V: int = 128,
    cap: int = 32,
):
    launched = []

    def _spy(name):
        class _Kernel:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    launched.append((name, grid, kwargs))

                return _launch

        return _Kernel()

    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(
        replay, "_replayssm_factorized_t4_fwd_kernel", _spy("factorized")
    )
    monkeypatch.setattr(replay, "_replayssm_fwd_kernel", _spy("serial"))
    monkeypatch.setattr(replay, "_replayssm_ut_fwd_kernel", _spy("ut"))

    T_tot = N * max_query_len
    cu_seqlens = torch.arange(0, T_tot + 1, max_query_len, dtype=torch.int32)
    q = torch.empty(1, T_tot, H, K, dtype=torch.bfloat16)
    k = torch.empty(1, T_tot, H, K, dtype=torch.bfloat16)
    v = torch.empty(1, T_tot, HV, V, dtype=torch.bfloat16)
    g = (
        torch.empty(1, T_tot, HV, K, dtype=torch.float32)
        if is_kda
        else torch.empty(1, T_tot, HV, dtype=torch.float32)
    )
    beta = (
        torch.empty(1, T_tot, HV, V, dtype=torch.float32)
        if headwise_beta
        else torch.empty(1, T_tot, HV, dtype=torch.float32)
    )
    num_slots = N + 1
    ckpt = torch.empty(num_slots, HV, K, V, dtype=torch.float32)
    buf_k = torch.empty(num_slots, HV, cap, K, dtype=torch.bfloat16)
    buf_u = torch.empty(num_slots, HV, cap, V, dtype=torch.bfloat16)
    buf_g = (
        torch.empty(num_slots, HV, cap, K, dtype=torch.float32)
        if is_kda
        else torch.empty(num_slots, HV, cap, dtype=torch.float32)
    )
    write_pos = torch.zeros(num_slots, dtype=torch.int32)
    slot_idx = torch.arange(N, dtype=torch.int32)
    flush_arrivals = torch.zeros(num_slots, HV, dtype=torch.int32)

    replay.replayssm_gated_delta_rule(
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
        max_query_len=max_query_len,
        is_kda=is_kda,
        route=route,
        flush_arrivals=flush_arrivals,
        flush_wait="s_waitcnt vmcnt(0)",
    )
    assert len(launched) == 1
    return launched[0]


@pytest.mark.parametrize(
    "overrides, expected_bh",
    [
        ({}, 32),  # default: gfx942, T=4, N*HV=128, cap=32 -> BH=32
        ({"max_query_len": 2, "cap": 16}, 16),  # min T=2, BH floor=16
        ({"max_query_len": 3, "cap": 32}, 32),  # mid T=3
        ({"max_query_len": 4, "cap": 68}, 64),  # exact history boundary: cap-T=64
        ({"N": 32, "HV": 16, "H": 8}, 32),  # larger N*HV=512
    ],
    ids=["default-t4", "t2-cap16", "t3-cap32", "history-bound-64", "nhv-512"],
)
def test_factorized_t4_dispatches_for_eligible_gfx942_inputs(
    replay, monkeypatch, overrides, expected_bh
):
    name, grid, kwargs = _call_dispatch(replay, monkeypatch, **overrides)
    N = overrides.get("N", 16)
    HV = overrides.get("HV", 8)
    assert name == "factorized"
    assert grid == (1, N * HV)
    assert kwargs["BH"] == expected_bh
    assert kwargs["BV"] == 128
    assert kwargs["BK_TILE"] == 64


@pytest.mark.parametrize(
    "overrides, expected_kernel",
    [
        ({"route": "serial"}, "serial"),  # explicit serial route stays on serial
        ({"route": "ut"}, "ut"),  # explicit UT route stays on UT
        ({"gfx": "gfx950"}, "serial"),  # non-gfx942 architecture
        ({"gfx": "gfx1250"}, "serial"),  # non-gfx942 architecture
        ({"gfx": "gfx90a"}, "serial"),  # non-gfx942 architecture
        ({"is_kda": True}, "serial"),  # KDA excluded
        ({"headwise_beta": True}, "serial"),  # headwise beta excluded
        ({"max_query_len": 1}, "serial"),  # T=1 stays on T1 fast path
        ({"max_query_len": 5}, "serial"),  # T>4 excluded
        ({"K": 64}, "serial"),  # K!=128 excluded
        ({"V": 64}, "serial"),  # V!=128 excluded
        ({"N": 15, "HV": 8}, "serial"),  # N*HV=120 < 128 excluded
        ({"cap": 72, "max_query_len": 4}, "serial"),  # cap-T=68 > 64 excluded
    ],
    ids=[
        "explicit-serial",
        "explicit-ut",
        "gfx950",
        "gfx1250",
        "gfx90a",
        "is-kda",
        "headwise-beta",
        "t1",
        "t5",
        "k64",
        "v64",
        "nhv-120",
        "history-68",
    ],
)
def test_factorized_t4_excludes_ineligible_inputs(
    replay, monkeypatch, overrides, expected_kernel
):
    name, _grid, _kwargs = _call_dispatch(replay, monkeypatch, **overrides)
    assert name == expected_kernel
