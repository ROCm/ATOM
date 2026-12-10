# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_M3_NORM_ROUTER_FUSION's hand-off: a post-attention norm left to the routed
MoE's router launch (`RouterNorm`, `moe_router_norm`) is taken by
`forward_impl_fused_router` for the MoE input it writes, run in aiter's fused
norm + router launch where aiter serves it, else as its own launch before the
router; never twice, never for another tensor. Launches are stubbed (CPU).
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
