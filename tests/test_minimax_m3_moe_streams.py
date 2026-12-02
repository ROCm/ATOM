# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib.abc
import importlib.util
import sys
import weakref
from contextlib import contextmanager, nullcontext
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
        "_routed_first": False,
        "_tail_in_ar": False,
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
    monkeypatch.setattr(moe_ops, "router_quant_rows_buffers", None)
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


def test_routed_first_launches_the_shared_mlp_after_the_router(m3, monkeypatch):
    """The shared MLP waits for the fork (the MoE input) only, but launches
    right after the router (moe_after_router_hook), before the experts; its
    output is the epilogue's addend, joined right before the gather-reduce."""
    model, _ = m3
    moe_ops = importlib.import_module("atom.model_ops.moe")
    log = []
    alt = _fake_streams(monkeypatch, log)
    alt.wait_event = lambda event: log.append(f"alt waits {event.name}")
    fork = SimpleNamespace(name="fork")
    fork.record = lambda stream: log.append(f"fork on {stream.name}")
    monkeypatch.setattr(torch.cuda, "Event", lambda: fork)

    @contextmanager
    def epilogue(addend, scale, before=None):
        handle = SimpleNamespace(
            addend=addend, scale=scale, before=before, consumed=False
        )
        epilogue.open = handle
        yield handle

    def fused_router(h, w):
        log.append("router")
        moe_ops._run_after_router_hook()
        log.append("experts")
        handle = epilogue.open
        handle.before()
        handle.consumed = True
        return (h + 1) * handle.scale + handle.addend

    moe = _moe(
        model,
        alt_stream=alt,
        _glue_epilogue=epilogue,
        _fused_router=True,
        _routed_first=True,
        routed_scaling_factor=2.0,
        gate=SimpleNamespace(weight="w"),
        experts=SimpleNamespace(forward_fused_router=fused_router),
        shared_experts=lambda h: (log.append("shared"), h * 3)[1],
    )
    x = torch.randn(2, 3, 8)

    assert torch.equal(moe.dual_stream_moe_forward(x), (x + 1) * 2.0 + x * 3)
    assert log == ["fork on main", "router", "alt waits fork"] + [
        "enter alt",
        "shared",
        "leave alt",
        "experts",
        "main waits alt",
        "record main",
    ]


def test_tail_in_ar_only_where_nothing_else_reads_the_output(m3, monkeypatch):
    model, _ = m3
    log = []

    @contextmanager
    def defer():
        log.append("defer")
        yield
        log.append("deferred")

    monkeypatch.setattr(model, "_moe_defer_tail", defer)
    owner, nxt = nn.Module(), nn.Module()
    owner._next_layer = weakref.ref(nxt)
    moe = _moe(
        model,
        _tail_in_ar=True,
        _owner_layer=weakref.ref(owner),
        _glue_epilogue=lambda *a, **k: nullcontext(SimpleNamespace(consumed=True)),
        gate=lambda h: None,
        experts=lambda **k: log.append("experts") or "unwritten",
    )
    rows = torch.empty(model._TAIL_IN_AR_MAX_ROWS, 8)

    assert moe._routed_plus_shared(rows, "shared") == "unwritten"
    assert log == ["defer", "experts", "deferred"]
    assert not moe._defer_tail_now(torch.empty(len(rows) + 1, 8))
    for register in (
        owner.register_forward_hook,  # a DSpark tap on this layer's output
        nxt.register_forward_pre_hook,  # a tap on the next layer's input
    ):
        handle = register(lambda *a: None)
        assert not moe._defer_tail_now(rows)
        handle.remove()
    assert moe._defer_tail_now(rows)


@pytest.mark.parametrize("buffers", [True, False])
def test_fused_router_hands_its_mxfp4_rows_to_the_experts(m3, monkeypatch, buffers):
    """With aiter's row buffers the router also writes the MXFP4 rows, and the
    experts run inside moe_router_quant_rows (after the routed-first hook)."""
    moe_ops = importlib.import_module("atom.model_ops.moe")
    log = []
    held = SimpleNamespace(quant_rows="mxfp4 rows")

    @contextmanager
    def hand_off(topk_ids, quant_rows):
        log.append(("rows for", topk_ids, quant_rows is held))
        yield
        log.append("rows released")

    monkeypatch.setattr(
        moe_ops, "flydsl_moe_router_topk_supported", lambda *a, **k: True
    )
    monkeypatch.setattr(
        moe_ops,
        "flydsl_moe_router_topk",
        lambda *a, **k: (log.append(("router", k)), ("weights", "ids"))[1],
    )
    monkeypatch.setattr(
        moe_ops, "router_quant_rows_buffers", lambda *a, **k: held if buffers else None
    )
    monkeypatch.setattr(moe_ops, "moe_router_quant_rows", hand_off)
    monkeypatch.setattr(moe_ops, "pass_scheduled_tokens_gpu", lambda rows: "valid")
    monkeypatch.setattr(moe_ops, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    layer = SimpleNamespace(
        top_k=4,
        e_score_correction_bias=None,
        renormalize=True,
        scoring_func="sigmoid",
        sp_mega_moe=None,
        forward_impl=lambda h, logits, routing=None: log.append(("experts", routing)),
    )

    with moe_ops.moe_after_router_hook(lambda: log.append("hook")):
        moe_ops.FusedMoE.forward_impl_fused_router(layer, torch.empty(16, 8), "w")

    experts = ("experts", ("weights", "ids"))
    if buffers:
        assert log == [
            ("router", {"num_valid_rows": "valid", "quant_rows": "mxfp4 rows"}),
            "hook",
            ("rows for", "ids", True),
            experts,
            "rows released",
        ]
    else:
        assert log == [("router", {"num_valid_rows": "valid"}), "hook", experts]
