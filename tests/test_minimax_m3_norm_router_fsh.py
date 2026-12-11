# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_NORM_ROUTER_FUSION together with ATOM_M3_MEGA_FUSED_SHARED (CPU stand-ins).

The post-attention norm left to the router launch used to fork the shared expert's
stream to run the norm kernel for the shared MLP's MXFP8 input -- and so never handed
the shared expert to MegaMoE: with both switches set the fused shared expert silently
stayed on the second stream. A call the fused shared expert serves now runs on one
stream: the router launch writes the normalized rows, the residual out and their MXFP8
copy (`RouterNorm.mxfp8`), and that copy is the `SharedExperts` input MegaMoE reads.
A call it does not serve keeps the path it had.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

_MORI = ("mori", "mori.cco", "mori.cco.device", "mori.cco.device.flydsl")
with atom_under_stubs() as _load:
    _added = [n for n in _MORI if n not in sys.modules]
    sys.modules.update({n: MagicMock(name=n) for n in _added})
    try:
        moe_ops = _load("atom.model_ops.moe")
        mm = _load("atom.models.minimax_m3.model")
    finally:
        for _n in _added:
            sys.modules.pop(_n, None)

ROWS, H = 24, 64


def _block(log, fsh=True):
    """A MoE block stand-in: its `_fused_shared_forward` takes the pending norm
    the way the routed MoE's router launch does (`_take_router_norm` on the
    MoE input), recording what MegaMoE's shared expert would read."""
    moe = SimpleNamespace(
        prefix="model.layers.3.block_sparse_moe",
        _fsh={"w1": 1} if fsh else None,
        _fsh_ready=True,
        _use_dual_stream=True,
        alt_stream=MagicMock(),
    )

    def fused_shared_forward(hidden, shared_in):
        norm = moe_ops._take_router_norm(hidden)
        log.append(("fsh", hidden, shared_in, norm))
        if norm is not None:
            norm.fused = norm.done = True
        return torch.zeros_like(hidden)

    moe._fused_shared_forward = fused_shared_forward
    moe._fused_shared_norm_moe = lambda *a: mm.MiniMaxM3MoE._fused_shared_norm_moe(
        moe, *a
    )
    moe.single_stream_moe_forward = MagicMock(return_value=torch.zeros(ROWS, H))
    return moe


def _inputs():
    attn = torch.randn(ROWS, H).to(torch.bfloat16)
    res = torch.randn(ROWS, H).to(torch.bfloat16)
    return attn, res, torch.zeros(H, dtype=torch.bfloat16)


@pytest.fixture
def no_streams(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        MagicMock(side_effect=AssertionError("no streams")),
    )
    monkeypatch.setattr(
        torch.cuda, "Event", MagicMock(side_effect=AssertionError("no fork / join"))
    )


def test_the_router_launch_writes_the_shared_experts_input(no_streams):
    log = []
    moe = _block(log)
    attn, res, w = _inputs()
    out, res_out = mm.MiniMaxM3MoE.norm_moe_forward(moe, attn, res, w, 1e-6)
    ((_, hidden, shared_in, norm),) = log
    assert norm is not None, "the MoE input is the pending norm's output"
    assert hidden is norm.normed
    assert res_out.data_ptr() == norm.residual_out.data_ptr(), "the norm's residual out"
    q8, s8 = shared_in
    assert norm.mxfp8 is not None
    assert (
        q8 is norm.mxfp8[0] and s8 is norm.mxfp8[1]
    ), "MegaMoE's shared expert reads the copy the router launch writes"
    assert q8.shape == (ROWS, H) and q8.dtype == mm.dtypes.fp8
    assert s8.shape == (ROWS, H // 32) and s8.dtype == torch.float8_e8m0fnu
    assert norm.x.data_ptr() == attn.data_ptr() and norm.eps == 1e-6
    assert norm.residual.data_ptr() == res.data_ptr()
    assert out.shape == attn.shape
    moe.single_stream_moe_forward.assert_not_called()
    moe.alt_stream.assert_not_called()


def test_a_norm_nobody_ran_is_an_error(no_streams):
    moe = _block([])
    moe._fused_shared_forward = lambda hidden, shared_in: torch.zeros_like(hidden)
    attn, res, w = _inputs()
    with pytest.raises(RuntimeError, match="was not run"):
        mm.MiniMaxM3MoE.norm_moe_forward(moe, attn, res, w, 1e-6)


def test_a_call_the_fused_shared_expert_does_not_serve_keeps_its_path(monkeypatch):
    """No fused shared expert (the default): the norm kernel, then the block,
    exactly as before (here the single-stream branch)."""
    log, kernel = [], []
    moe = _block(log, fsh=False)
    monkeypatch.setattr(
        mm._module_dispatch_ops, "_dual_stream_is_active", lambda self, rows: False
    )
    monkeypatch.setattr(
        mm, "gemma_rms_norm_bf16_and_mxfp8_into", lambda *a: kernel.append(a)
    )
    attn, res, w = _inputs()
    mm.MiniMaxM3MoE.norm_moe_forward(moe, attn, res, w, 1e-6)
    assert len(kernel) == 1 and not log
    (call,) = moe.single_stream_moe_forward.call_args_list
    normed, (q8, s8) = call.args
    assert q8 is kernel[0][4] and s8 is kernel[0][5] and normed is kernel[0][6]


def test_zero_rows_are_not_the_fused_shared_experts(monkeypatch):
    """`_fused_shared_serves` needs rows: an empty call keeps the old path."""
    moe = _block([])
    assert not mm._fused_shared_serves(moe, torch.zeros(0, H))
    assert mm._fused_shared_serves(moe, torch.zeros(ROWS, H))
