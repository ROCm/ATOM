# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Tests for atomrl.lumen.models.megatron_cuda_graph (attention-only local graphs)."""

import gc
import itertools
import sys
import types
from enum import Enum
from types import SimpleNamespace

import pytest
import torch
from atomrl.lumen.models import megatron_cuda_graph as cg


class _Scope(Enum):
    attn = 1
    moe = 2


def _args(impl, scope):
    return SimpleNamespace(cuda_graph_impl=impl, cuda_graph_scope=scope)


def test_wants_attention_graph_for_local_attn_scope():
    assert cg.wants_attention_cuda_graph(_args("local", "attn"))
    assert cg.wants_attention_cuda_graph(_args("local", [_Scope.attn]))


def test_wants_attention_graph_rejects_other_impls_and_scopes():
    assert not cg.wants_attention_cuda_graph(_args("none", "attn"))
    assert not cg.wants_attention_cuda_graph(_args("transformer_engine", "attn"))
    assert not cg.wants_attention_cuda_graph(_args("local", "full"))
    # A wider scope is Megatron's to handle; it must not be narrowed to attention.
    assert not cg.wants_attention_cuda_graph(_args("local", [_Scope.attn, _Scope.moe]))


def test_graphed_class_is_cached_per_attention_class():
    class Attn(torch.nn.Module):
        pass

    first = cg._graphed_class(Attn)
    assert first is cg._graphed_class(Attn)
    assert issubclass(first, Attn)
    assert issubclass(first, cg._AttentionGraphMixin)
    assert first.__name__ == "CudaGraphedAttn"


def test_attention_graphs_paused_bypasses_the_manager_and_nests():
    class Attn(torch.nn.Module):
        def forward(self, x):
            return x + 1

    class Manager(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("manager must not run while paused")

    attn = Attn()
    attn.cudagraph_manager = Manager()  # registered as a submodule, like Megatron's
    attn._cuda_graph_layer_ref = lambda: None
    attn.__class__ = cg._graphed_class(Attn)

    with cg.attention_graphs_paused():
        with cg.attention_graphs_paused():
            assert attn(torch.zeros(1)).item() == 1
        # Still paused after the inner context exits.
        assert attn(torch.zeros(1)).item() == 1
    assert cg._EAGER_DEPTH == 0


# ---------------------------------------------------------------------------
# Paths that need Megatron, tested against minimal stand-ins for its classes.
# ---------------------------------------------------------------------------


class _Identity(torch.nn.Module):
    """Stands in for ``IdentityOp`` (a layer without self-attention)."""


class _Layer(torch.nn.Module):
    """Stands in for ``TransformerLayer``: Megatron attaches a manager to it."""

    def __init__(self, identity_attention=False):
        super().__init__()
        self.self_attention = _Identity() if identity_attention else _Attn()
        self.cudagraph_manager = _Manager(None)
        self.current_microbatch = 0


class _Attn(torch.nn.Module):
    def forward(self, x):
        return x


class _Manager(torch.nn.Module):
    """Stands in for ``CudaGraphManager`` (the 0.17 signature, with ``vp_stage``)."""

    def __init__(self, config, vp_stage=None):
        super().__init__()
        self.config = config
        self.cudagraph_runners = []
        self.calls = []
        self.first = None

    def set_is_first_microbatch(self, value):
        self.first = value

    def forward(self, module, args, kwargs):
        self.calls.append((module, args, kwargs, self.first))
        return "graph-output"


class _ManagerWithoutSetter(torch.nn.Module):
    """The 0.15 manager takes no ``vp_stage`` and exposes a plain attribute."""

    def __init__(self, config):
        super().__init__()
        self.cudagraph_runners = []
        self.is_first_microbatch = None
        self.calls = []

    def forward(self, module, args, kwargs):
        self.calls.append(module)
        return "graph-output"


class _Runner:
    def __init__(self, base_module, mempool_attr="mempool"):
        self.base_module = base_module
        self.is_first_layer = True
        self.is_last_layer = True
        self.seen_flags = None
        if mempool_attr == "mempool":
            self.mempool = None
        else:
            self.fwd_mempool = self.bwd_mempool = None


def _make_record():
    """Stands in for ``_CudagraphGlobalRecord``; one fresh class per test."""

    def create_cudagraphs(cls):
        for entry in cls.cudagraph_record:
            runner = entry[0]
            runner.seen_flags = (runner.is_first_layer, runner.is_last_layer)
        cls.captured = True

    return type(
        "_CudagraphGlobalRecord",
        (),
        {
            "cudagraph_created": False,
            "cudagraph_record": [],
            "captured": False,
            "create_cudagraphs": classmethod(create_cudagraphs),
        },
    )


def _make_pool():
    """Stands in for ``TensorReusePool``; ``insert`` records what it is given."""
    return type(
        "TensorReusePool",
        (),
        {"inserts": [], "insert": lambda self, tensor: self.inserts.append(tensor)},
    )


def _module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


@pytest.fixture
def megatron(monkeypatch):
    """Minimal ``megatron`` modules; they replace any real ones for one test."""
    record = _make_record()
    pool = _make_pool()
    printed = []
    stubs = {
        "megatron": _module("megatron"),
        "megatron.core": _module("megatron.core"),
        "megatron.core.transformer": _module("megatron.core.transformer"),
        "megatron.core.transformer.cuda_graphs": _module(
            "megatron.core.transformer.cuda_graphs",
            CudaGraphManager=_Manager,
            TensorReusePool=pool,
            _CudagraphGlobalRecord=record,
        ),
        "megatron.core.transformer.identity_op": _module(
            "megatron.core.transformer.identity_op", IdentityOp=_Identity
        ),
        "megatron.core.transformer.transformer_layer": _module(
            "megatron.core.transformer.transformer_layer", TransformerLayer=_Layer
        ),
        "megatron.training": _module(
            "megatron.training", print_rank_0=lambda *a, **k: printed.append(a)
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    handles = itertools.count()
    monkeypatch.setattr(
        torch.cuda, "graph_pool_handle", lambda: ("pool", next(handles)), raising=False
    )
    monkeypatch.setattr(cg, "_GROUPED_POOL_MANAGERS", [])
    return types.SimpleNamespace(
        record=record, pool=pool, printed=printed, modules=stubs
    )


def _model(*layers):
    return torch.nn.ModuleList(layers)


def test_enable_replaces_layer_managers_with_attention_managers(megatron):
    layers = [_Layer(), _Layer(identity_attention=True), _Layer()]
    config = types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)

    graphed = cg.enable_attention_cuda_graphs(_model(*layers), config)

    assert graphed == 2
    for layer in layers:
        # Megatron routes through the layer manager when the attribute exists, so
        # it has to be gone, not None.
        assert not hasattr(layer, "cudagraph_manager")
    attn = layers[0].self_attention
    assert isinstance(attn.cudagraph_manager, _Manager)
    assert isinstance(attn, cg._AttentionGraphMixin)
    assert type(attn).__name__ == "CudaGraphed_Attn"
    assert "cudagraph_manager" not in layers[1].self_attention._modules


def test_enable_is_idempotent(megatron):
    layers = [_Layer()]
    config = types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    model = _model(*layers)

    cg.enable_attention_cuda_graphs(model, config)
    manager = layers[0].self_attention.cudagraph_manager
    cls = type(layers[0].self_attention)
    assert cg.enable_attention_cuda_graphs(model, config) == 0

    assert layers[0].self_attention.cudagraph_manager is manager
    assert type(layers[0].self_attention) is cls


def test_enabled_attention_routes_through_its_manager(megatron):
    layer = _Layer()
    cg.enable_attention_cuda_graphs(
        _model(layer), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )
    attn = layer.self_attention
    manager = attn.cudagraph_manager

    assert attn(torch.zeros(1), mask=None) == "graph-output"
    layer.current_microbatch = 3
    attn(torch.zeros(1))

    assert [call[3] for call in manager.calls] == [True, False]
    assert manager.calls[0][0] is attn
    assert manager.calls[0][2] == {"mask": None}


def test_manager_without_setter_gets_the_flag_attribute(megatron, monkeypatch):
    monkeypatch.setattr(
        megatron.modules["megatron.core.transformer.cuda_graphs"],
        "CudaGraphManager",
        _ManagerWithoutSetter,
    )
    layer = _Layer()
    layer.current_microbatch = 2
    cg.enable_attention_cuda_graphs(
        _model(layer), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )

    layer.self_attention(torch.zeros(1))

    assert layer.self_attention.cudagraph_manager.is_first_microbatch is False


def test_attention_fails_loudly_when_its_layer_is_gone(megatron):
    layer = _Layer()
    cg.enable_attention_cuda_graphs(
        _model(layer), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )
    layer.self_attention._cuda_graph_layer_ref = lambda: None

    with pytest.raises(RuntimeError, match="garbage-collected"):
        layer.self_attention(torch.zeros(1))


def test_enable_keeps_graph_input_buffers_private(megatron):
    cg.enable_attention_cuda_graphs(
        _model(_Layer()), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )

    megatron.pool().insert("buffer")

    assert megatron.pool.inserts == []


def _capture_with_runners(megatron, layers, runners):
    megatron.record.cudagraph_record[:] = [(r, "fwd") for r in runners]
    megatron.record.create_cudagraphs()


def test_capture_clears_layer_flags_only_while_capturing_and_collects_once(
    megatron, monkeypatch
):
    layers = [_Layer(), _Layer()]
    cg.enable_attention_cuda_graphs(
        _model(*layers), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )
    collections = []
    monkeypatch.setattr(gc, "collect", lambda *a: collections.append(1) or 0)
    runners = [_Runner(layer.self_attention) for layer in layers for _ in range(3)]
    layer_runner = _Runner(object())  # a runner that is not an attention graph

    _capture_with_runners(megatron, layers, runners + [layer_runner])

    assert megatron.record.captured
    assert all(r.seen_flags == (False, False) for r in runners)
    assert all((r.is_first_layer, r.is_last_layer) == (True, True) for r in runners)
    assert layer_runner.seen_flags == (True, True)
    assert len(collections) == 1


def test_capture_hooks_are_installed_once(megatron, monkeypatch):
    config = types.SimpleNamespace(overlap_moe_expert_parallel_comm=True)
    layers = [_Layer(), _Layer()]
    cg.enable_attention_cuda_graphs(_model(*layers), config)
    cg.enable_attention_cuda_graphs(_model(_Layer()), config)
    collections = []
    monkeypatch.setattr(gc, "collect", lambda *a: collections.append(1) or 0)

    _capture_with_runners(megatron, layers, [_Runner(layers[0].self_attention)])

    assert len(collections) == 1


def test_capture_after_graphs_exist_does_nothing_extra(megatron, monkeypatch):
    layer = _Layer()
    cg.enable_attention_cuda_graphs(
        _model(layer), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )
    collections = []
    monkeypatch.setattr(gc, "collect", lambda *a: collections.append(1) or 0)
    megatron.record.cudagraph_created = True
    runner = _Runner(layer.self_attention)

    _capture_with_runners(megatron, [layer], [runner])

    assert runner.seen_flags == (True, True)
    assert collections == []


def test_ep_overlap_groups_runner_pools_by_slot(megatron):
    config = types.SimpleNamespace(overlap_moe_expert_parallel_comm=True)
    layers = [_Layer(), _Layer(), _Layer()]
    cg.enable_attention_cuda_graphs(_model(*layers), config)
    managers = [layer.self_attention.cudagraph_manager for layer in layers]
    # Layers 0 and 1 alternate between two runners; layer 2 uses one.
    runners = [
        [_Runner(layers[0].self_attention), _Runner(layers[0].self_attention)],
        [_Runner(layers[1].self_attention), _Runner(layers[1].self_attention)],
        [_Runner(layers[2].self_attention)],
    ]
    for manager, group in zip(managers, runners):
        manager.cudagraph_runners = group

    _capture_with_runners(megatron, layers, [r for group in runners for r in group])

    # Same (runners per manager, index) -> same pool; different slots differ.
    assert runners[0][0].mempool == runners[1][0].mempool
    assert runners[0][1].mempool == runners[1][1].mempool
    assert runners[0][0].mempool != runners[0][1].mempool
    assert runners[2][0].mempool not in (runners[0][0].mempool, runners[0][1].mempool)
    assert any("mempool groups" in str(line) for line in megatron.printed)


def test_ep_overlap_groups_megatron_015_runner_pools(megatron):
    config = types.SimpleNamespace(overlap_moe_expert_parallel_comm=True)
    layer = _Layer()
    cg.enable_attention_cuda_graphs(_model(layer), config)
    runner = _Runner(layer.self_attention, mempool_attr="fwd_mempool")
    layer.self_attention.cudagraph_manager.cudagraph_runners = [runner]

    _capture_with_runners(megatron, [layer], [runner])

    assert runner.fwd_mempool is not None
    assert runner.fwd_mempool == runner.bwd_mempool


def test_pools_are_left_alone_without_ep_overlap(megatron):
    layer = _Layer()
    cg.enable_attention_cuda_graphs(
        _model(layer), types.SimpleNamespace(overlap_moe_expert_parallel_comm=False)
    )
    runner = _Runner(layer.self_attention)
    layer.self_attention.cudagraph_manager.cudagraph_runners = [runner]

    _capture_with_runners(megatron, [layer], [runner])

    assert runner.mempool is None


class _Config:
    """Stands in for ``TransformerConfig``; ``__post_init__`` records what it sees."""

    def __init__(self, impl, scope, overlap, fail=False):
        self.cuda_graph_impl = impl
        self.cuda_graph_scope = scope
        self.overlap_moe_expert_parallel_comm = overlap
        self.fail = fail
        self.seen = []

    def __post_init__(self):
        self.seen.append(self.cuda_graph_impl)
        if self.fail:
            raise ValueError("invalid config")


@pytest.fixture
def config_cls(megatron, monkeypatch):
    cls = type("TransformerConfig", (_Config,), {})
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.transformer.transformer_config",
        _module("megatron.core.transformer.transformer_config", TransformerConfig=cls),
    )
    return cls


def test_config_check_sees_te_for_attention_only_local_graphs_with_ep_overlap(
    config_cls,
):
    cg.allow_attention_graphs_with_ep_overlap()
    cfg = config_cls("local", [_Scope.attn], True)

    cfg.__post_init__()

    assert cfg.seen == ["transformer_engine"]
    assert cfg.cuda_graph_impl == "local"


@pytest.mark.parametrize(
    "impl, scope, overlap",
    [
        ("local", [_Scope.attn], False),
        ("local", [_Scope.attn, _Scope.moe], True),
        ("local", "full", True),
        ("transformer_engine", [_Scope.attn], True),
        ("none", [], True),
    ],
)
def test_config_check_is_unchanged_for_other_configs(config_cls, impl, scope, overlap):
    cg.allow_attention_graphs_with_ep_overlap()
    cfg = config_cls(impl, scope, overlap)

    cfg.__post_init__()

    assert cfg.seen == [impl]
    assert cfg.cuda_graph_impl == impl


def test_config_check_restores_impl_when_validation_fails(config_cls):
    cg.allow_attention_graphs_with_ep_overlap()
    cfg = config_cls("local", [_Scope.attn], True, fail=True)

    with pytest.raises(ValueError):
        cfg.__post_init__()

    assert cfg.cuda_graph_impl == "local"


def test_config_patch_is_installed_once(config_cls):
    cg.allow_attention_graphs_with_ep_overlap()
    cg.allow_attention_graphs_with_ep_overlap()
    cfg = config_cls("local", [_Scope.attn], True)

    cfg.__post_init__()

    assert cfg.seen == ["transformer_engine"]
