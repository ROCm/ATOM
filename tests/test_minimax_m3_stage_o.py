# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Stage O (`atom/models/minimax_m3/launch_a.py`, C4 decode round 1) without a GPU:
which layers bind the seam, which calls the fused launch serves (aiter's AR + norm
dispatch mirrored: only where production takes the k5 Gluon-order kernel), the k5
context layout it accepts, and production's calls for every other call."""

import ctypes
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from atom.models.minimax_m3 import launch_a

HIDDEN = launch_a.HIDDEN


@pytest.fixture
def state(monkeypatch):
    """A fresh seam registry and caches, the flag on, the kernel available."""
    monkeypatch.setitem(launch_a._S, "enabled", True)
    monkeypatch.setitem(launch_a._S, "route", {})
    monkeypatch.setitem(launch_a._S, "pending", {})
    monkeypatch.setitem(launch_a._S, "topk", {})
    monkeypatch.setitem(launch_a._S, "qkv", {})
    monkeypatch.setitem(launch_a._S, "logged", set())
    monkeypatch.setitem(
        launch_a._S, "calls", {"fused": 0, "production": 0, "pa_flushed": 0}
    )
    monkeypatch.setattr(launch_a, "_SEAMS", {})
    kernel = SimpleNamespace(
        DEFERS_PA=False, hosts=lambda t: False, rows_ok=lambda m: 0 < m <= 32
    )
    monkeypatch.setitem(launch_a._S, "kernel", kernel)
    return kernel


def _fake_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture
def deployment(monkeypatch):
    """TP4 on gfx1250, no SP / plugin mode; each test may change one."""
    env = SimpleNamespace(tp=4, gfx="gfx1250", sp=1, plugin=False)
    _fake_module(
        monkeypatch,
        "aiter.dist.parallel_state",
        get_tensor_model_parallel_world_size=lambda: env.tp,
    )
    _fake_module(monkeypatch, "aiter.jit.utils.chip_info", get_gfx=lambda: env.gfx)
    import atom.distributed.ulysses_sp as usp
    import atom.plugin.prepare as prep

    monkeypatch.setattr(usp, "get_sp_world_size", lambda: env.sp)
    monkeypatch.setattr(prep, "is_plugin_mode", lambda: env.plugin)
    return env


def _layer(moe=True, mxfp8_out=True, fast=True):
    attn = SimpleNamespace(
        attend_mxfp8=lambda *a: None,
        sparse_pa_mxfp8_out=mxfp8_out,
        fast_oproj=fast,
        attn=SimpleNamespace(impl=object()),
        o_proj=object(),
        layer_num=3,
    )
    return SimpleNamespace(
        is_moe_layer=moe,
        self_attn=attn,
        block_sparse_moe=object(),
        post_attention_layernorm=object(),
    )


def test_a_tp4_moe_layer_with_the_mxfp8_o_proj_binds(state, deployment):
    assert launch_a.bind(_layer(), "model.layers.3") == "model.layers.3.launch_a"
    with pytest.raises(ValueError):
        launch_a.bind(_layer(), "model.layers.3")


@pytest.mark.parametrize("kw", [{"moe": False}, {"mxfp8_out": False}, {"fast": False}])
def test_other_layers_keep_production(state, deployment, kw):
    assert launch_a.bind(_layer(**kw), "model.layers.0") is None


@pytest.mark.parametrize(
    "field, value",
    [("tp", 8), ("tp", 1), ("gfx", "gfx950"), ("sp", 2), ("plugin", True)],
)
def test_other_deployments_keep_production(state, deployment, field, value):
    setattr(deployment, field, value)
    assert launch_a.bind(_layer(), "model.layers.0") is None


def test_the_flag_off_keeps_production(state, deployment, monkeypatch):
    monkeypatch.setitem(launch_a._S, "enabled", False)
    assert launch_a.bind(_layer(), "model.layers.0") is None


def test_no_kernel_keeps_production(state, deployment, monkeypatch):
    monkeypatch.setitem(launch_a._S, "kernel", False)
    assert launch_a.bind(_layer(), "model.layers.0") is None


# ── the AR + norm route (aiter's fused_allreduce_rmsnorm, mirrored) ──────────


class _CA:
    def __init__(self, ar2s=False, lamport=False, k5=True):
        self._ar2s, self._lamport, self._k5 = ar2s, lamport, k5

    def should_ar2s_rms(self, *a):
        return self._ar2s

    def should_lamport_ar_rms(self, *a):
        return self._lamport

    def should_k5_ar(self, *a):
        return self._k5


def _route_env(monkeypatch, *, ca, gluon=True, split=False, gluon_ar=None):
    comm = SimpleNamespace(ca_comm=ca, gluon_ar=gluon_ar)
    _fake_module(
        monkeypatch,
        "aiter.dist.parallel_state",
        get_tp_group=lambda: SimpleNamespace(device_communicator=comm),
    )
    _fake_module(
        monkeypatch,
        "aiter.dist.device_communicators.communicator_cuda",
        _GLUON_AR_MAX_BYTES=8 << 20,
        _AR2S_RMS_MIN_BYTES=1 << 30,
        _AR2S_RMS_MAX_TOTAL_BYTES=1 << 31,
        _use_lamport_split_ar_norm=lambda *a: split,
        _use_gluon_ar_norm=lambda comm, x, r, w, lamport: gluon,
    )


def _res(m=8):
    return torch.zeros(m, HIDDEN, dtype=torch.bfloat16), torch.zeros(HIDDEN)


def test_the_k5_gluon_order_kernel_is_served(state, monkeypatch):
    _route_env(monkeypatch, ca=_CA())
    assert launch_a._k5_gluon_route(*_res(), launch_a.TAIL_AR_NORM)


@pytest.mark.parametrize(
    "kw",
    [
        {"ca": _CA(k5=False)},  # production: the Gluon kernel itself
        {"ca": _CA(lamport=True), "gluon": False},  # k5 in Lamport order
        {"ca": _CA(), "split": True},  # Lamport two-shot + split norm
        {"ca": None},  # no custom all-reduce
    ],
)
def test_any_other_production_route_keeps_production(state, monkeypatch, kw):
    _route_env(monkeypatch, **kw)
    assert not launch_a._k5_gluon_route(*_res(), launch_a.TAIL_AR_NORM)


def test_the_route_is_decided_once_a_shape(state, monkeypatch):
    _route_env(monkeypatch, ca=_CA())
    assert launch_a._k5_gluon_route(*_res(), launch_a.TAIL_AR_NORM)
    _route_env(monkeypatch, ca=_CA(k5=False))
    assert launch_a._k5_gluon_route(*_res(), launch_a.TAIL_AR_NORM)  # cached
    assert not launch_a._k5_gluon_route(*_res(4), launch_a.TAIL_AR_NORM)


# ── the k5 context ───────────────────────────────────────────────────────────


def _ctx(monkeypatch, *, rank=1, max_rows=256, slot=None, ctr_off=0):
    slot = max_rows * (HIDDEN // 8) if slot is None else slot
    inbox = [0x10000000 * (i + 1) for i in range(4)]
    ctr = inbox[rank] + 3 * 4 * slot * 16 + ctr_off
    raw = (ctypes.c_uint64 * 8)(rank, max_rows, slot, *inbox, ctr)
    ca = SimpleNamespace(_k5_ctx=ctypes.addressof(raw))
    comm = SimpleNamespace(ca_comm=ca)
    _fake_module(
        monkeypatch,
        "aiter.dist.parallel_state",
        get_tp_group=lambda: SimpleNamespace(device_communicator=comm),
    )
    return raw, inbox, ctr


def test_the_k5_context_is_read_as_aiter_lays_it_out(state, monkeypatch):
    _raw, inbox, ctr = _ctx(monkeypatch)
    k5 = launch_a._k5()
    assert (k5.rank, k5.max_rows, k5.inbox, k5.ctr) == (1, 256, inbox, ctr)


def test_another_k5_layout_keeps_production(state, monkeypatch):
    _raw, _, _ = _ctx(monkeypatch, ctr_off=64)
    assert launch_a._k5() is None
    _raw, _, _ = _ctx(monkeypatch, slot=12345)
    assert launch_a._k5() is None


# ── the op ───────────────────────────────────────────────────────────────────


def test_a_call_the_launch_does_not_serve_runs_production_in_order(state, monkeypatch):
    """o_proj on the attention's MXFP8 output, then the plain AR + norm."""
    calls = []
    seam = SimpleNamespace(
        name="s", o_proj="o_proj", norm="norm", layer_num=3, moe=object()
    )
    monkeypatch.setitem(launch_a._SEAMS, "s", seam)
    monkeypatch.setattr(launch_a, "_plan", lambda *a: None)
    import atom.models.minimax_m3 as pkg

    m3 = types.ModuleType("atom.models.minimax_m3.model")
    m3._o_proj_mxfp8 = lambda o, x, s: calls.append(("o_proj", o)) or "h"
    monkeypatch.setitem(sys.modules, "atom.models.minimax_m3.model", m3)
    monkeypatch.setattr(pkg, "model", m3, raising=False)
    _fake_module(
        monkeypatch,
        "atom.model_ops.layernorm",
        fused_allreduce_gemma_rms_norm=lambda h, r, n: calls.append(("ar_norm", h, n))
        or ("out", "res"),
        sp_fused_allreduce_gemma_rms_norm=None,
    )
    x = torch.zeros(8, 2048)
    out = launch_a.minimax_m3_attn_tail(
        x, torch.zeros(8, 64), torch.zeros(8, HIDDEN), torch.zeros(HIDDEN), 1e-6,
        "s", launch_a.TAIL_AR_NORM,
    )  # fmt: skip
    assert out == ("out", "res")
    assert calls == [("o_proj", "o_proj"), ("ar_norm", "h", "norm")]
    assert launch_a.stats()["production"] == 1


def test_a_served_call_is_one_launch(state, monkeypatch):
    seam = SimpleNamespace(name="s", layer_num=3, moe=object())
    monkeypatch.setitem(launch_a._SEAMS, "s", seam)
    call = SimpleNamespace(x=torch.zeros(8, 2048))
    monkeypatch.setattr(launch_a, "_plan", lambda *a: call)
    state.run = lambda c: ("fused", c)
    out = launch_a.minimax_m3_attn_tail(
        torch.zeros(8, 2048), torch.zeros(8, 64), torch.zeros(8, HIDDEN),
        torch.zeros(HIDDEN), 1e-6, "s", launch_a.TAIL_AR_NORM,
    )  # fmt: skip
    assert out == ("fused", call)
    assert launch_a.stats()["fused"] == 1


def test_plan_keeps_production_off_its_shapes(state, monkeypatch):
    """Rows past the launch's cap, a BF16 attention output, another hidden size."""
    monkeypatch.setattr(launch_a, "_k5_gluon_route", lambda *a: True)
    k5 = launch_a.K5(inbox=[0] * 4, ctr=0, slot=0, rank=0, max_rows=256)
    monkeypatch.setattr(launch_a, "_k5", lambda: k5)
    monkeypatch.setattr(launch_a, "_ctl", lambda dev: torch.zeros(16))
    seam = SimpleNamespace(name="s")
    fp8 = torch.zeros(8, 2048).to(torch.float8_e4m3fn)
    ok = (fp8, torch.zeros(8, 64), torch.zeros(8, HIDDEN, dtype=torch.bfloat16))
    norm = torch.zeros(HIDDEN)
    assert launch_a._plan(seam, None, *ok, norm, 1e-6, 0) is not None
    assert launch_a._plan(seam, None, ok[0].float(), *ok[1:], norm, 1e-6, 0) is None
    big = torch.zeros(40, 2048).to(torch.float8_e4m3fn)
    big_res = torch.zeros(40, HIDDEN, dtype=torch.bfloat16)
    assert (
        launch_a._plan(seam, None, big, torch.zeros(40, 64), big_res, norm, 1e-6, 0)
        is None
    )
    assert launch_a._plan(seam, None, *ok[:2], ok[2][:, :4096], norm, 1e-6, 0) is None
