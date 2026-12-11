# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_M3_NORM_ROUTER_FUSION's hand-off: a post-attention norm left to the routed
MoE's router launch (`RouterNorm`, `moe_router_norm`) is taken by
`forward_impl_fused_router` for the MoE input it writes, run in aiter's fused
norm + router launch where aiter serves it, else as its own launch before the
router; never twice, never for another tensor. A norm that also asks for its
MXFP8 copy (the shared expert's input under ATOM_M3_MEGA_FUSED_SHARED) gets it
from the fused launch (``mxfp8_out``), or from the norm kernel where aiter's
launch cannot write it. Launches are stubbed (CPU).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    moe_ops = _load("atom.model_ops.moe")
FusedMoE = moe_ops.FusedMoE

ROWS, K = 16, 64


def _moe():
    moe = SimpleNamespace(
        top_k=4,
        e_score_correction_bias=torch.zeros(128, dtype=torch.float32),
        renormalize=True,
        sp_mega_moe=None,
    )
    moe.forward_impl = MagicMock(return_value="out")
    return moe


@pytest.fixture
def launches(monkeypatch):
    """The plain router, the fused norm + router and the norm's own launch
    stubbed; every launch recorded in order."""
    log = []

    def router(x, w, bias, top_k, split_k, **kw):
        log.append(("router", x.data_ptr()))
        return torch.ones(x.shape[0], top_k), torch.zeros(
            x.shape[0], top_k, dtype=torch.int32
        )

    def fused(
        attn,
        residual,
        weight,
        eps,
        w,
        bias,
        top_k,
        split_k,
        *,
        normed,
        residual_out,
        **kw,
    ):
        log.append(("norm+router", normed.data_ptr(), residual_out.data_ptr(), eps))
        return torch.ones(attn.shape[0], top_k), torch.zeros(
            attn.shape[0], top_k, dtype=torch.int32
        )

    served = {"on": True}

    def supported(m, k, split_k):
        return served["on"]

    def run_plain(self):
        log.append(("norm", self.normed.data_ptr()))
        self.done = True

    monkeypatch.setattr(moe_ops, "_flydsl_moe_router_topk", router)
    monkeypatch.setattr(moe_ops, "_router_split_k", lambda *a: 8)
    monkeypatch.setattr(moe_ops, "pass_scheduled_tokens_gpu", lambda rows: None)
    monkeypatch.setattr(moe_ops, "_norm_router_ops", lambda: (fused, supported))
    monkeypatch.setattr(moe_ops.RouterNorm, "run_plain", run_plain)
    monkeypatch.setattr(moe_ops, "get_dp_group", lambda: SimpleNamespace(world_size=4))
    return log, served


def _norm():
    x = torch.zeros(ROWS, K, dtype=torch.bfloat16)
    return moe_ops.RouterNorm(
        x=x,
        residual=torch.zeros_like(x),
        weight=torch.zeros(K, dtype=torch.bfloat16),
        eps=1e-6,
        normed=torch.empty_like(x),
        residual_out=torch.empty_like(x),
    )


def test_the_router_launch_runs_the_norm_it_was_handed(launches):
    log, _ = launches
    norm = _norm()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    order = []
    with (
        moe_ops.moe_router_norm(norm),
        moe_ops.moe_after_router_hook(lambda: order.append(len(log))),
    ):
        assert FusedMoE.forward_impl_fused_router(moe, norm.normed, w) == "out"
    assert log == [
        ("norm+router", norm.normed.data_ptr(), norm.residual_out.data_ptr(), 1e-6)
    ]
    assert norm.done and norm.fused
    assert order == [1]  # the shared MLP forks after the one launch
    assert moe.forward_impl.call_args.args[0] is norm.normed


def test_rows_aiter_does_not_serve_run_the_norm_first(launches):
    log, served = launches
    served["on"] = False
    norm = _norm()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    with moe_ops.moe_router_norm(norm):
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)
    assert log == [("norm", norm.normed.data_ptr()), ("router", norm.normed.data_ptr())]
    assert norm.done and not norm.fused


def test_dp_1_keeps_the_norm_its_own_launch(launches, monkeypatch):
    log, _ = launches
    monkeypatch.setattr(moe_ops, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    norm = _norm()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    with moe_ops.moe_router_norm(norm):
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)
    assert [e[0] for e in log] == ["norm", "router"] and not norm.fused


def _mxfp8_buffers():
    return (
        torch.empty(ROWS, K, dtype=torch.float8_e4m3fn),
        torch.empty(ROWS, K // 32, dtype=torch.float8_e8m0fnu),
    )


@pytest.fixture
def fused_kwargs(launches, monkeypatch):
    """The fused launch's keyword arguments, recorded per launch; aiter's fused
    launch takes ``mxfp8_out`` unless a test says otherwise."""
    log, served = launches
    seen = []
    real = moe_ops._norm_router_ops()[0]

    def fused(*args, **kw):
        seen.append(kw)
        return real(*args, **kw)

    monkeypatch.setattr(
        moe_ops, "_norm_router_ops", lambda: (fused, lambda m, k, s: served["on"])
    )
    monkeypatch.setattr(moe_ops, "_norm_router_writes_mxfp8", lambda: True)
    return log, seen


def test_the_shared_experts_mxfp8_copy_rides_the_fused_launch(fused_kwargs):
    """ATOM_M3_MEGA_FUSED_SHARED: the norm's MXFP8 copy (the shared expert's input)
    is written by the same launch, into the buffers the block handed over."""
    log, seen = fused_kwargs
    norm = _norm()
    norm.mxfp8 = _mxfp8_buffers()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    with moe_ops.moe_router_norm(norm):
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)
    assert [e[0] for e in log] == ["norm+router"] and norm.fused and norm.done
    (kw,) = seen
    q8, s8 = kw["mxfp8_out"]
    assert q8 is norm.mxfp8[0] and s8 is norm.mxfp8[1]


def test_no_copy_asked_keeps_the_fused_launch_as_before(fused_kwargs):
    _log, seen = fused_kwargs
    norm = _norm()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    with moe_ops.moe_router_norm(norm):
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)
    (kw,) = seen
    assert "mxfp8_out" not in kw, "the launch without the copy is unchanged"


def test_an_aiter_without_the_copy_runs_the_norm_kernel_first(
    fused_kwargs, monkeypatch
):
    """The norm kernel writes the MXFP8 copy itself (`run_plain`): same bytes,
    the norm its own launch again."""
    log, seen = fused_kwargs
    monkeypatch.setattr(moe_ops, "_norm_router_writes_mxfp8", lambda: False)
    norm = _norm()
    norm.mxfp8 = _mxfp8_buffers()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    with moe_ops.moe_router_norm(norm):
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)
    assert [e[0] for e in log] == ["norm", "router"] and not seen
    assert norm.done and not norm.fused


def test_run_plain_keeps_the_norm_kernels_copy_where_asked(monkeypatch):
    """`run_plain` hands the norm kernel the asked-for MXFP8 buffers (else
    scratch it drops)."""
    import sys
    import types

    calls = []
    fake = types.ModuleType("atom.model_ops.layernorm")
    fake.gemma_rms_norm_bf16_and_mxfp8_into = lambda *a: calls.append(a)
    monkeypatch.setitem(sys.modules, "atom.model_ops.layernorm", fake)
    norm = _norm()
    norm.mxfp8 = _mxfp8_buffers()
    moe_ops.RouterNorm.run_plain(norm)
    (args,) = calls
    assert args[4] is norm.mxfp8[0] and args[5] is norm.mxfp8[1]
    assert args[6] is norm.normed and args[7] is norm.residual_out and norm.done
    calls.clear()
    plain = _norm()
    moe_ops.RouterNorm.run_plain(plain)
    (args,) = calls
    assert args[4].shape == (ROWS, K) and args[5].shape == (ROWS, K // 32)


def test_the_copy_is_asked_of_aiter_only_where_its_launch_takes_it(monkeypatch):
    def with_copy(*a, mxfp8_out=None, **kw):
        pass

    def without_copy(*a, **kw):
        pass

    for fn, want in ((with_copy, True), (without_copy, False)):
        monkeypatch.setattr(moe_ops, "_norm_router_ops", lambda fn=fn: (fn, None))
        moe_ops._norm_router_writes_mxfp8.cache_clear()
        assert moe_ops._norm_router_writes_mxfp8() is want
    monkeypatch.setattr(moe_ops, "_norm_router_ops", lambda: None)
    moe_ops._norm_router_writes_mxfp8.cache_clear()
    assert moe_ops._norm_router_writes_mxfp8() is False
    moe_ops._norm_router_writes_mxfp8.cache_clear()


def test_another_tensor_or_a_second_launch_does_not_take_it(launches):
    log, _ = launches
    norm = _norm()
    moe, w = _moe(), torch.zeros(128, K, dtype=torch.bfloat16)
    other = torch.zeros(ROWS, K, dtype=torch.bfloat16)
    with moe_ops.moe_router_norm(norm):
        FusedMoE.forward_impl_fused_router(moe, other, w)
        assert not norm.done  # not its MoE input
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)
        FusedMoE.forward_impl_fused_router(moe, norm.normed, w)  # taken once
    assert [e[0] for e in log] == ["router", "norm+router", "router"]
