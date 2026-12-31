# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1's row-parallel prefill front op (`kimi_k3_dsa_front`,
``ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT``) on CPU: it runs the indexer itself,
handing ATOM's indexer forward the front's wq_b output, and a plugin's
routing forward (instance ``forward`` without ``projected_q``, as
plugin_poc's mono DSA indexer binds) only what that forward takes. The
numerics on the device are tests/gpu/models/test_kimi_k3_dsa_front.py's."""

from types import MethodType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

SIZES = [16, 8, 4, 8, 2]  # q_a, kv_a, rope, index keys, index heads
Q, KV, HIDDEN, INDEX_Q = 16, 8, 32, 12


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            kimi=load("atom.models.kimi_k3.model"),
            dispatch=load("atom.model_ops.module_dispatch_ops"),
        )


class _Linear:
    def __init__(self, weight):
        self.weight = weight

    def supports_out(self):
        return True

    def __call__(self, x, x_scale=None, out=None):
        y = x @ self.weight.T
        return y if out is None else out.copy_(y)

    def make_row_view(self, start, length):
        return _Linear(self.weight[start : start + length])


class _Indexer(nn.Module):
    """ATOM's indexer forward's signature; records each call."""

    n_head, head_dim = 3, 4  # INDEX_Q columns of wq_b

    def __init__(self, wq_b):
        super().__init__()
        self.wq_b = wq_b
        self.calls = []

    def forward(
        self,
        hidden_states,
        qr,
        qr_scale,
        positions,
        rotary_emb=None,
        *,
        projected_k_weights=None,
        projected_q=None,
    ):
        self.calls.append(("atom", qr, projected_k_weights, projected_q))


def _plugin_routed(module):
    """plugin_poc's mono DSA indexer binding: the module's forward replaced by
    one without ``projected_q``."""

    def forward(
        hidden_states,
        qr,
        qr_scale,
        positions,
        rotary_emb=None,
        *,
        projected_k_weights=None,
    ):
        module.calls.append(("plugin", qr, projected_k_weights, None))

    module.forward = forward


def _layer(kimi, routed):
    torch.manual_seed(0)
    indexer = _Indexer(_Linear(torch.randn(INDEX_Q, Q)))
    if routed:
        _plugin_routed(indexer)
    attn = SimpleNamespace(
        q_lora_rank=Q,
        kv_lora_rank=KV,
        projection_split_sizes=SIZES,
        fused_qkv_a_proj=_Linear(torch.randn(sum(SIZES), HIDDEN)),
        indexer=indexer,
        _qk_norms=lambda q, kv: (q * 2, kv * 3),
    )
    attn._dsa_front_rows = MethodType(kimi.KimiFullAttention._dsa_front_rows, attn)
    attn.dsa_front = MethodType(kimi.KimiFullAttention.dsa_front, attn)
    return attn


def _front_plan(kimi, first, end):
    """A front step's `DsaRowParallel`: the front reads its rows alone."""
    plan = object.__new__(kimi.dsa_row_parallel.DsaRowParallel)
    plan.split = SimpleNamespace(first=first, end=end)
    plan.new_slots = torch.arange(end - first)
    return plan


def _close(a, b):
    # A GEMM of fewer rows may sum in another order.
    return torch.allclose(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("front", [False, True])
def test_the_op_runs_the_indexer_with_what_its_forward_takes(
    modules, monkeypatch, routed, front
):
    kimi, dispatch = modules.kimi, modules.dispatch
    attn = _layer(kimi, routed)
    plan = _front_plan(kimi, 4, 7) if front else None
    metadata = SimpleNamespace(dcp_sparse_prefill_kv=plan)
    monkeypatch.setattr(
        kimi, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    context = {"layers.3.self_attn.dsa_front": attn}
    monkeypatch.setattr(
        dispatch,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=context)
        ),
    )
    x, positions = torch.randn(10, HIDDEN), torch.arange(10)
    out = dispatch.kimi_k3_dsa_front(x, positions, "layers.3.self_attn.dsa_front")
    fake = dispatch._kimi_k3_dsa_front_fake(
        x, positions, "layers.3.self_attn.dsa_front"
    )
    assert [t.shape for t in out] == [t.shape for t in fake]
    projected, q, kv = out
    full = x @ attn.fused_qkv_a_proj.weight.T
    rows = slice(4, 7) if front else slice(None)
    k = slice(sum(SIZES[:3]), sum(SIZES[:4]))
    assert _close(projected[rows], full[rows])
    assert _close(projected[:, k], full[:, k])  # every row's index keys
    assert _close(q[rows], full[rows, :Q] * 2)
    assert _close(kv[rows], full[rows, Q : Q + KV] * 3)
    ((who, qr, (index_k, weights), index_q),) = attn.indexer.calls
    assert who == ("plugin" if routed else "atom") and qr is q
    assert _close(index_k, full[:, k])
    assert _close(weights[rows], full[rows, sum(SIZES[:4]) :])
    if routed:
        assert index_q is None  # the plugin's forward projects q itself
    else:
        assert _close(index_q[rows], q[rows] @ attn.indexer.wq_b.weight.T)


def test_the_indexer_forward_passes_projected_q_only_when_given(modules, monkeypatch):
    """GLM-5.3-Flash's ``forward_impl`` overrides take no ``projected_q``."""
    with atom_without_aiter() as load:
        v2 = load("atom.models.deepseek_v2")
    monkeypatch.setattr(v2, "pcp_is_enabled", lambda: False)
    calls = []

    def forward_impl(*args, projected_k_weights=None):
        calls.append(projected_k_weights)

    v2.Indexer.forward(
        SimpleNamespace(forward_impl=forward_impl), None, None, None, None
    )
    assert calls == [None]
