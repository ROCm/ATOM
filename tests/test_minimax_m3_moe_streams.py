# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib.abc
import importlib.util
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import _ExternalModuleLoader, atom_under_stubs
from torch import nn


class _FlyDSLStub(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] == "flydsl":
            return importlib.util.spec_from_loader(
                name, _ExternalModuleLoader(), is_package=True
            )
        return None


@pytest.fixture(scope="module")
def m3():
    # The model's mono imports reach FlyDSL, which the CPU job does not have.
    saved = {n: m for n, m in sys.modules.items() if n.partition(".")[0] == "flydsl"}
    for name in saved:
        del sys.modules[name]
    finder = _FlyDSLStub()
    sys.meta_path.insert(0, finder)
    try:
        with atom_under_stubs() as load:
            yield load("atom.models.minimax_m3.model"), load(
                "atom.model_ops.module_dispatch_ops"
            )
    finally:
        sys.meta_path.remove(finder)
        for name in [n for n in sys.modules if n.partition(".")[0] == "flydsl"]:
            del sys.modules[name]
        sys.modules.update(saved)


def _fake_streams(monkeypatch, log):
    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            log.append(f"{self.name} waits {other.name}")

    @contextmanager
    def on(stream):
        log.append(f"enter {stream.name}")
        yield
        log.append(f"leave {stream.name}")

    main = Stream("main")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda t, s: log.append(f"record {s.name}")
    )
    return Stream("alt")


def _moe(model, **attrs):
    """A MiniMaxM3MoE holding only what its forward paths read."""
    moe = model.MiniMaxM3MoE.__new__(model.MiniMaxM3MoE)
    nn.Module.__init__(moe)
    defaults = {
        "_glue_epilogue": None,
        "_fused_router": False,
        "fuse_shared_experts": False,
        "routed_scaling_factor": 1.0,
    }
    for name, value in {**defaults, **attrs}.items():
        setattr(moe, name, value)
    return moe


def test_dual_stream_matches_single_stream(m3, monkeypatch):
    model, _ = m3
    log = []
    moe = _moe(
        model,
        alt_stream=_fake_streams(monkeypatch, log),
        shared_experts=lambda h: (log.append("shared"), h * 2)[1],
        routed_expert_forward=lambda h: (log.append("routed"), h + 1)[1],
    )
    x = torch.randn(2, 3, 8)

    dual = moe.dual_stream_moe_forward(x)

    assert log == ["alt waits main", "enter alt", "shared", "leave alt"] + [
        "routed",
        "main waits alt",
        "record main",
    ]
    assert torch.equal(dual, moe.single_stream_moe_forward(x))


@pytest.mark.parametrize("taken", [True, False])
def test_glue_epilogue_matches_the_separate_scale_and_add(m3, monkeypatch, taken):
    """aiter's moe_output_epilogue adds `routed * scale + shared` in the routed
    gather-reduce (the join right before it) when it takes it; else the
    scale and the add run separately after the join. Same output."""
    model, _ = m3
    log = []

    @contextmanager
    def epilogue(addend, scale, before=None):
        handle = SimpleNamespace(
            addend=addend, scale=scale, before=before, consumed=False
        )
        epilogue.open = handle
        yield handle
        log.append("epilogue closed")

    def experts(hidden_states, router_logits):
        log.append("routed")
        out = hidden_states + 1
        if not taken:
            return out
        handle = epilogue.open
        if handle.before is not None:
            handle.before()
        handle.consumed = True
        return out * handle.scale + handle.addend

    moe = _moe(
        model,
        alt_stream=_fake_streams(monkeypatch, log),
        _glue_epilogue=epilogue,
        routed_scaling_factor=2.0,
        gate=lambda h: None,
        experts=experts,
        shared_experts=lambda h: (log.append("shared"), h * 3)[1],
    )
    x = torch.randn(2, 3, 8)
    expected = (x + 1) * 2.0 + x * 3

    assert torch.equal(moe.dual_stream_moe_forward(x), expected)
    head = ["alt waits main", "enter alt", "shared", "leave alt", "routed"]
    if taken:
        tail = ["main waits alt", "epilogue closed", "record main"]
    else:
        tail = ["epilogue closed", "main waits alt", "record main"]
    assert log == head + tail
    assert torch.equal(moe.single_stream_moe_forward(x), expected)


@pytest.mark.parametrize("tbo", [False, True])
def test_dual_stream_dispatch(m3, monkeypatch, tbo):
    model, ops = m3
    cfg = SimpleNamespace(
        enable_tbo=tbo, compilation_config=SimpleNamespace(static_forward_context={})
    )
    decode = SimpleNamespace(context=SimpleNamespace(is_prefill=False))
    monkeypatch.setattr(model, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(ops, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(ops, "get_forward_context", lambda: decode)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model, "ReplicatedLinear", lambda *a, **k: None)
    monkeypatch.setattr(model, "MiniMaxM3MLP", lambda **k: object())
    monkeypatch.setattr(
        model,
        "FusedMoE",
        lambda **k: SimpleNamespace(
            quant_method=None,
            num_fused_shared_experts=0,
            supports_fused_router=lambda: False,
        ),
    )
    monkeypatch.setattr(
        model.envs, "ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", 4, raising=False
    )
    hf = SimpleNamespace(
        hidden_size=8,
        num_local_experts=8,
        num_experts_per_tok=2,
        intermediate_size=8,
        n_shared_experts=1,
    )
    moe = model.MiniMaxM3MoE(hf, layer_id=0, prefix="moe", alt_stream=object())
    moe.dual_stream_moe_forward = lambda h: "dual"
    moe.single_stream_moe_forward = lambda h: "single"

    assert moe._use_dual_stream is not tbo
    assert (moe._glue_epilogue is not None) is not tbo
    if tbo:
        assert moe.forward(torch.empty(4, 8)) == "single"
    else:
        rows = (4, 5)  # at and past the threshold
        got = [ops.maybe_dual_stream_forward(torch.empty(n, 8), "moe") for n in rows]
        assert got == ["dual", "single"]


@pytest.mark.parametrize("fused", [True, False])
def test_routed_experts_take_the_fused_router(m3, fused):
    model, _ = m3

    def gate(h):
        return "logits"

    def experts(hidden_states, router_logits):
        return ("experts", router_logits)

    gate.weight = "gate weight"
    experts.forward_fused_router = lambda h, w: ("fused", w)
    moe = SimpleNamespace(_fused_router=fused, gate=gate, experts=experts)

    got = model.MiniMaxM3MoE._routed_experts(moe, torch.empty(2, 8))

    assert got == (("fused", "gate weight") if fused else ("experts", "logits"))


@pytest.mark.parametrize(
    "change, expected",
    [({}, True), ({"use_grouped_topk": True}, False), ({"op": None}, False)],
)
def test_supports_fused_router(m3, monkeypatch, change, expected):
    moe_ops = importlib.import_module("atom.model_ops.moe")
    if "op" in change:
        monkeypatch.setattr(moe_ops, "flydsl_moe_router_topk", change.pop("op"))
    layer = SimpleNamespace(
        scoring_func="sigmoid",
        use_grouped_topk=False,
        custom_routing_function=None,
        num_fused_shared_experts=0,
        balance_router_logits=None,
    )
    vars(layer).update(change)

    assert moe_ops.FusedMoE.supports_fused_router(layer) is expected


@pytest.mark.parametrize("supported", [True, False])
def test_fused_router_hands_aiter_the_layers_topk_gating(m3, monkeypatch, supported):
    """Where aiter takes the call, its routing (from the layer's topk_gating
    arguments) goes to forward_impl; else the router GEMM's logits do."""
    moe_ops = importlib.import_module("atom.model_ops.moe")
    calls = []

    def record(name, result):
        return lambda *a, **k: (calls.append((name, a, k)), result)[1]

    monkeypatch.setattr(
        moe_ops, "flydsl_moe_router_topk_supported", record("supported", supported)
    )
    monkeypatch.setattr(moe_ops, "flydsl_moe_router_topk", record("router", "routing"))
    monkeypatch.setattr(
        importlib.import_module("aiter.tuned_gemm"),
        "tgemm",
        SimpleNamespace(mm=record("mm", "logits")),
    )
    monkeypatch.setattr(moe_ops, "pass_scheduled_tokens_gpu", lambda rows: "valid")
    monkeypatch.setattr(moe_ops, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    layer = SimpleNamespace(
        top_k=4,
        e_score_correction_bias="bias",
        renormalize=True,
        scoring_func="sigmoid",
        sp_mega_moe=None,
        forward_impl=lambda h, logits, routing=None: (logits, routing),
    )
    x = torch.empty(3, 8)

    got = moe_ops.FusedMoE.forward_impl_fused_router(layer, x, "w")

    args = (x, "w", 4, "bias", True, 1.0, "sigmoid")
    assert calls[0] == ("supported", args, {"num_valid_rows": "valid"})
    if supported:
        assert calls[1:] == [("router", args, {"num_valid_rows": "valid"})]
        assert got == (None, "routing")
    else:
        assert [c[0] for c in calls[1:]] == ["mm"]
        assert got == ("logits", None)
