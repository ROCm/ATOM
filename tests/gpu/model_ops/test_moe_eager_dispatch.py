# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FusedMoE.forward and the FP8 MoE methods' rocm_aiter_fused_moe run through
`direct_register_custom_op` callers: directly in eager mode, through torch.ops
under a tracer. The MoE ops are registered for CUDA and run AITER kernels; the
caller itself, on a CPU op, is checked in tests/model_ops/test_moe_eager_dispatch.py,
which also holds `_paths` (how an op ran, read off the profiler).
"""

from types import SimpleNamespace

import pytest
import torch
from model_ops.test_moe_eager_dispatch import _paths


@pytest.fixture
def moe_mod():
    from atom.model_ops import moe

    return moe


def _layer(moe_mod, monkeypatch, forward_impl):
    """A FusedMoE whose forward_impl is `forward_impl`, registered under its name."""
    # The plugin-mode lazy wrapper subclasses FusedMoE under the same name; take
    # the class that defines forward.
    cls = next(c for c in moe_mod.FusedMoE.__mro__ if "forward" in vars(c))
    assert cls.__name__ == "FusedMoE"
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.balance_router_logits = None
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.forward_impl = forward_impl
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={layer.layer_name: layer}
        )
    )
    monkeypatch.setattr(moe_mod, "get_current_atom_config", lambda: config)
    return layer


def test_fused_moe_forward_calls_moe_forward_directly(moe_mod, monkeypatch):
    calls = []

    def forward_impl(hidden_states, router_logits):
        calls.append(router_logits)
        return hidden_states + router_logits.sum(-1, keepdim=True)

    layer = _layer(moe_mod, monkeypatch, forward_impl)
    x = torch.randn(4, 8, device="cuda")
    logits = torch.randn(4, 3, device="cuda")
    out, ran = _paths(lambda: layer(x, logits), "aiter::moe_forward")
    assert ran == {"direct"}
    assert len(calls) == 1 and calls[0] is logits
    torch.testing.assert_close(out, x + logits.sum(-1, keepdim=True), rtol=0, atol=0)

    ref, ran = _paths(
        lambda: torch.ops.aiter.moe_forward(x, logits, layer.layer_name),
        "aiter::moe_forward",
    )
    assert ran == {"op"}
    assert torch.equal(out, ref)


def test_fused_moe_forward_stays_an_op_under_torch_compile(moe_mod, monkeypatch):
    layer = _layer(moe_mod, monkeypatch, lambda h, r: h * 3)
    targets = []

    def recording_backend(gm, example_inputs):
        targets.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    x = torch.randn(4, 8, device="cuda")
    compiled = torch.compile(lambda h, r: layer(h, r), backend=recording_backend)
    try:
        out = compiled(x, torch.randn(4, 3, device="cuda"))
    finally:
        torch._dynamo.reset()
    assert any("moe_forward" in t for t in targets), targets
    assert torch.equal(out, x * 3)


def _fp8_moe_inputs(M=300, E=64, D=2048, inter=512, topk=8):
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(0)

    def weight(e, n, k):
        w = (torch.randn(e, n, k, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
        scale = w.abs().amax(-1, keepdim=True).float() / torch.finfo(dtypes.fp8).max
        q = shuffle_weight((w / scale.to(w.dtype)).to(dtypes.fp8), layout=(16, 16))
        q.is_shuffled = True
        return q, scale

    w13, w13_s = weight(E, 2 * inter, D)
    w2, w2_s = weight(E, D, inter)
    x = torch.randn(M, D, device="cuda", generator=g).to(torch.bfloat16)
    weights, ids = torch.topk(
        torch.randn(M, E, device="cuda", generator=g).softmax(-1), topk, dim=-1
    )
    # One nonzero top-k weight per token: the atomic adds of the other routes
    # are exact zeros, so the output is reproducible bit for bit.
    weights[:, 1:] = 0
    return x, w13, w2, weights, ids.to(torch.int32), w13_s, w2_s


def test_rocm_aiter_fused_moe_direct_call_matches_the_op(moe_mod):
    from aiter import ActivationType, QuantType

    x, w13, w2, weights, ids, w13_s, w2_s = _fp8_moe_inputs()

    def run(fused_moe):
        return fused_moe(
            x,
            w13,
            w2,
            weights,
            ids,
            expert_mask=None,
            activation=ActivationType.Silu.value,
            quant_type=QuantType.per_Token.value,
            w1_scale=w13_s,
            w2_scale=w2_s,
            a1_scale=None,
            a2_scale=None,
            doweight_stage1=False,
            gate_mode="separated",
            swiglu_limit=0.0,
            scheduled_tokens_gpu=None,
        )

    name = "aiter::rocm_aiter_fused_moe"
    out, ran = _paths(lambda: run(moe_mod.rocm_aiter_fused_moe_op), name)
    assert ran == {"direct"}
    ref, ran = _paths(lambda: run(torch.ops.aiter.rocm_aiter_fused_moe), name)
    assert ran == {"op"}
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
