# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cold start of the Muse FlyDSL launchers.

On the first call ``_ensure_flydsl()`` binds ``_run_compiled`` and ``fx`` on
the module.  The wrappers used to call the still-unbound global
``_run_compiled(build_*(...), ...)``: Python loads the callable before it
evaluates the arguments, so the kernel build that runs ``_ensure_flydsl()``
never got the chance to bind it.  Every wrapper now binds
``run, fx = _ensure_flydsl()`` locally first.  These CPU tests exercise each
call site with no globals bound yet, and check no other function in the five
modules reads ``_run_compiled`` as a module global.
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    "k1_prologue",
    "l3_experts",
    "k1_extra",
    "k1_flydsl",
    "moe_prep",
)


@pytest.fixture(scope="module")
def stub_stack():
    with atom_under_stubs() as load:
        yield load


@pytest.mark.parametrize("missing", [None, "combine", "gate", "split"])
def test_muse_fusions_require_all_three_ops(stub_stack, monkeypatch, missing):
    model = stub_stack("atom.models.muse_spark.model")
    config = SimpleNamespace(
        torch_dtype=torch.bfloat16, hf_config=SimpleNamespace(hidden_size=8192)
    )
    monkeypatch.setattr(model, "get_gfx_runtime", lambda: "gfx1250")
    ops = {
        "combine": (
            "flydsl.muse_post_expert_combine",
            "flydsl_muse_post_expert_combine",
        ),
        "gate": ("flydsl.muse_residual_gate", "flydsl_muse_residual_gate_rmsnorm"),
        "split": ("topk", "biased_grouped_topk_split"),
    }
    for key, (path, name) in ops.items():
        module = SimpleNamespace()
        if key != missing:
            setattr(module, name, object())
        monkeypatch.setitem(sys.modules, f"aiter.ops.{path}", module)
    model._muse_fused_ops.cache_clear()
    try:
        monkeypatch.delenv("ATOM_MUSE_FLYDSL", raising=False)
        assert model._use_muse_flydsl(config) is (missing is None)
        monkeypatch.setenv("ATOM_MUSE_FLYDSL", "0")
        assert not model._use_muse_flydsl(config)
    finally:
        model._muse_fused_ops.cache_clear()


@pytest.mark.parametrize("available", [False, True])
def test_bf16_ep_slots_require_unit_weights(stub_stack, monkeypatch, available):
    model = stub_stack("atom.models.muse_spark.model")
    slots = stub_stack("atom.models.muse_spark.slots")
    method = type("BF16Method", (), {})
    monkeypatch.setitem(
        sys.modules,
        "atom.models.muse_spark.bf16",
        SimpleNamespace(MuseSparkBF16MoEMethod=method),
    )
    grouped = SimpleNamespace(GROUPED_RETURN_SLOTS_EP=True)
    if available:
        grouped._slot_unit_weights = torch.ones
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.grouped_moe_gfx1250", grouped)
    monkeypatch.setattr(model, "get_gfx_runtime", lambda: "gfx1250")
    experts = SimpleNamespace(
        use_ep=True, tp_size=1, dp_size=1, expert_map=torch.arange(8), has_bias=False
    )
    layer = SimpleNamespace(experts=experts, top_k=8)
    select = model.MuseSparkMoE._ep_slots_kind
    monkeypatch.setenv("AITER_DISABLE_GROUPED_A8W4", "1")
    assert not slots.has_native_slots_ep()
    assert select(layer, method()) == ("bf16" if available else "")
    experts.tp_size = 2
    assert select(layer, method()) == ""


@pytest.mark.parametrize("preload, enabled", [("1", "1"), ("0", "0"), ("0", "1")])
def test_router_post_load_respects_preload_and_opt_out(
    stub_stack, monkeypatch, preload, enabled
):
    model = stub_stack("atom.models.muse_spark.model")
    monkeypatch.setenv("ATOM_PRELOAD", preload)
    monkeypatch.setenv("ATOM_MUSE_MERGED_ROUTER_PREPROJ", enabled)
    weight = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    split = torch.ones(2, 4, dtype=torch.bfloat16)
    pre = SimpleNamespace(weight=weight, bias=None, quant_type=model.QuantType.No)
    layer = SimpleNamespace(
        pre_expert_proj=pre,
        gate=SimpleNamespace(split_weight=split),
        router_preproj_weight=None,
        expert_dim=4,
        use_muse_flydsl=True,
        use_aiter_routing=True,
    )
    before = weight.data_ptr()
    model.MuseSparkMoE.post_load(layer)
    if preload == "1" or enabled == "0":
        assert layer.router_preproj_weight is None
        assert pre.weight.data_ptr() == before
        assert layer.gate.split_weight is split
    else:
        merged = layer.router_preproj_weight
        assert merged.shape == (6, 4)
        assert pre.weight.data_ptr() == merged.data_ptr()
        assert layer.gate.split_weight.data_ptr() == merged[4:].data_ptr()
        model.MuseSparkMoE.post_load(layer)
        assert layer.router_preproj_weight is merged


def test_prefill_routes_warm_each_local_layout_once(stub_stack, monkeypatch):
    model = stub_stack("atom.models.muse_spark.model")
    routing = stub_stack("atom.model_ops.fused_moe_triton")
    calls = []

    def record(kind):
        def launch(x, ids, *args):
            calls.append((kind, tuple(ids.shape)))

        return launch

    monkeypatch.setattr(routing, "routing_from_dispatched", record("sort"))
    monkeypatch.setattr(model, "muse_native_slots_ep", record("grouped"))
    monkeypatch.setattr(model, "muse_native_slots_ep_combine", record("combine"))
    experts = SimpleNamespace(
        use_ep=True,
        local_num_experts=64,
        expert_map=torch.arange(257),
        expert_mask=None,
        w13_weight=None,
        w2_weight=None,
        w13_weight_scale=None,
        w2_weight_scale=None,
    )

    def layer(kind):
        return SimpleNamespace(
            mlp=SimpleNamespace(
                experts=experts,
                expert_dim=4,
                ep_slots=kind,
                top_k=8,
                post_expert_norm=SimpleNamespace(effective_weight=None),
                post_norm_eps=1e-5,
            )
        )

    layers = [layer(k) for k in ("bf16", "bf16", "", "mxfp4", "mxfp4-rows")]
    model._warmup_ep_routes(layers, 16384)
    assert len(calls) == len(set(calls)) < 64
    for size in (1, 15, 16, 543, 544, 1055, 1056, 2079, 2080, 16384):
        assert ("sort", (size, 8)) in calls
        assert ("sort", (size * 8, 1)) in calls
    for kind in ("grouped", "combine"):
        assert (kind, (128, 8)) in calls
        assert (kind, (16384, 8)) in calls
    assert model._prefill_route_sizes(1, 8, 256) == [1]


@pytest.fixture(autouse=True)
def _no_cuda_stream(monkeypatch):
    # CPU host: the kernel never runs, the stand-in launcher ignores the stream.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)


def _fresh(load, leaf):
    name = f"atom.models.muse_spark.{leaf}"
    sys.modules.pop(name, None)
    pkg = sys.modules.get("atom.models.muse_spark")
    if pkg is not None and hasattr(pkg, leaf):
        delattr(pkg, leaf)
    return load(name)


def _prologue(mod):
    qkv = torch.empty((2, 40 * 64), dtype=torch.bfloat16)
    positions = torch.arange(2, dtype=torch.int64)
    cos = torch.empty((8, 32), dtype=torch.bfloat16)
    sin = torch.empty((8, 32), dtype=torch.bfloat16)
    q, k, v = mod.prologue_flydsl(qkv, positions, cos, sin, 1.0, 1e-5)
    assert q.shape == (2, 32 * 64)
    assert k.shape == (2, 4 * 64)
    assert v.shape == (2, 4 * 64)
    return mod.build_prologue(True, True, 32, 4, 4, 64, 0)


def _combine_masked(mod):
    y = torch.empty((2, 8, 4096), dtype=torch.bfloat16)
    scores = torch.empty((2, 8), dtype=torch.float32)
    ids = torch.empty((2, 8), dtype=torch.int32)
    weight = torch.empty((4096,), dtype=torch.bfloat16)
    out = torch.empty((2, 4096), dtype=torch.bfloat16)
    mod.combine_masked(y, scores, ids, 0, weight, 1e-5, out)
    return mod.build_combine_masked(4096, 8, mod.LOCAL_EXPERTS)


def _attn_out_gate(mod):
    o = torch.empty((2, 32 * 64), dtype=torch.bfloat16)
    gate = torch.empty((2, 32 * 64), dtype=torch.bfloat16)
    mod.attn_out_gate_flydsl(o, gate, 1e-5)
    return mod.build_attn_out_gate(32, 64)


def _norm_expand(mod):
    x = torch.empty((2, 4096), dtype=torch.bfloat16)
    weight = torch.empty((4096,), dtype=torch.bfloat16)
    out = mod.norm_expand_flydsl(x, weight, 1e-5, 8)
    assert out.shape == (16, 4096)
    return mod.build_norm_expand(4096, 8)


def _combine(mod):
    y = torch.empty((16, 4096), dtype=torch.bfloat16)
    scores = torch.empty((2, 8), dtype=torch.float32)
    weight = torch.empty((4096,), dtype=torch.bfloat16)
    mod.combine_flydsl(y, scores, weight, 1e-5)
    return mod.build_combine(4096, 8, False, 3)


def _boundary(mod):
    x = torch.empty((2, 8192), dtype=torch.bfloat16)
    stream = torch.empty((2, 8192), dtype=torch.float32)
    alpha = torch.empty((8192,), dtype=torch.float32)
    beta = torch.empty((8192,), dtype=torch.float32)
    w2 = torch.empty((8192,), dtype=torch.bfloat16)
    out_stream, out2 = mod.boundary_flydsl(
        x, stream, alpha, beta, 1e-5, w2=w2, eps2=1e-6
    )
    assert out_stream.shape == (2, 8192) and out2.shape == (2, 8192)
    return mod.build_boundary(8192, False, True, False, False, 1024)


def _moe_prep(mod):
    h = torch.empty((2, 4096), dtype=torch.bfloat16)
    norm_w = torch.empty((4096,), dtype=torch.bfloat16)
    ids = torch.empty((2, 8), dtype=torch.int32)
    out = mod.moe_prep(h, norm_w, 1e-5, ids, 0)
    assert len(out) == 7
    return mod.build_prep(4096, mod.DECODE_ROWS, mod.BM_SMALL, 0, 2)


def _moe_prep_route(mod):
    h = torch.empty((2, 4096), dtype=torch.bfloat16)
    norm_w = torch.empty((4096,), dtype=torch.bfloat16)
    p = torch.empty((8, 2, 512), dtype=torch.float32)
    bias = torch.empty((256,), dtype=torch.float32)
    out = mod.moe_prep_route(h, norm_w, 1e-5, p, bias, 0)
    assert len(out) == 9
    return mod.build_prep(4096, mod.DECODE_ROWS, mod.BM_SMALL, mod.ROUTE_KS)


CASES = [
    ("k1_prologue", _prologue),
    ("l3_experts", _combine_masked),
    ("k1_extra", _attn_out_gate),
    ("k1_extra", _norm_expand),
    ("k1_flydsl", _combine),
    ("k1_flydsl", _boundary),
    ("moe_prep", _moe_prep),
    ("moe_prep", _moe_prep_route),
]


@pytest.mark.parametrize(
    "leaf,call", CASES, ids=[f"{leaf}-{call.__name__}" for leaf, call in CASES]
)
def test_cold_start_launches(stub_stack, leaf, call):
    mod = _fresh(stub_stack, leaf)
    assert "_run_compiled" not in vars(mod)
    assert "fx" not in vars(mod)
    shim = stub_stack("aiter.ops.flydsl.kernels.tensor_shim")
    calls_before = shim._run_compiled.call_count
    fn = call(mod)
    assert mod._flydsl_ready
    run = vars(mod)["_run_compiled"]
    assert run is shim._run_compiled
    assert run.call_count == calls_before + 1
    assert run.call_args.args[0] is fn


@pytest.mark.parametrize("leaf", MODULES)
def test_no_other_function_reads_run_compiled_global(leaf):
    tree = ast.parse(
        (ROOT / "atom" / "models" / "muse_spark" / f"{leaf}.py").read_text()
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "_ensure_flydsl":
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            assert "_run_compiled" not in names, f"{leaf}:{node.name}"
    ensure = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_ensure_flydsl"
    )
    returns = [n for n in ast.walk(ensure) if isinstance(n, ast.Return)]
    assert len(returns) == 2
    for ret in returns:
        assert isinstance(ret.value, ast.Tuple)
        assert [e.id for e in ret.value.elts] == ["_run_compiled", "fx"]
