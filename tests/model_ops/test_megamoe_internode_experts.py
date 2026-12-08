# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU regressions at the EP16 adapter's AITER/MoRI boundaries."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from conftest import atom_config_double

import atom.config as atom_config
from atom.config import Config, is_internode_mega, use_custom_atom_config

_RUNS_INTERNODE_MEGA = atom_config._runs_internode_mega


@pytest.fixture(autouse=True)
def gfx950(monkeypatch):
    monkeypatch.setattr(atom_config, "_runs_internode_mega", lambda: True)


@pytest.fixture
def internode(atom_modules, monkeypatch):
    module = importlib.import_module(
        "atom.model_ops.fused_moe.megamoe_internode_experts"
    )
    group_max_tokens = module._group_max_tokens
    built = []

    class Operator:
        def __init__(self, **kwargs):
            self.settings = kwargs
            self.device = torch.device("cpu")
            self.mtpr = kwargs["max_tok_per_rank"]
            self.quant = kwargs["quant"]
            self.close = Mock()
            self.bind_weights = Mock()
            self.calls = []
            # Inference tensors cannot back the op's own buffers or outputs.
            self.inference_modes = [torch.is_inference_mode_enabled()]
            built.append(self)

        def forward(self, x, weights, ids):
            self.inference_modes.append(torch.is_inference_mode_enabled())
            self.calls.append((x.clone(), weights.clone(), ids.clone()))
            return x.clone()

    kernel = importlib.import_module("aiter.ops.flydsl.kernels.mega_moe_internode")
    monkeypatch.setattr(kernel, "MegaMoEInternode", Operator)
    # One ActivationType, as in production: the backend imports it from aiter
    # at call time, and an earlier test may have imported `moe` against another.
    monkeypatch.setattr(
        importlib.import_module("aiter"),
        "ActivationType",
        atom_modules.moe.ActivationType,
    )
    monkeypatch.setattr(module, "_INSTANCES", {})
    monkeypatch.setattr(module, "_COMMUNICATORS", {})
    monkeypatch.setattr(module, "_CAPACITY_LOGGED", set())
    monkeypatch.setattr(module, "_AGREED_BUDGETS", {})
    communicators = []
    real_communicator = module._communicator
    real_rank_world = module._rank_world

    def communicator(family, capacities, **shape):
        communicators.append((family, capacities, shape))
        return module._COMMUNICATORS.setdefault(family, object())

    monkeypatch.setattr(module, "_communicator", communicator)
    monkeypatch.setattr(
        importlib.import_module("atom.model_ops.fused_moe.mega_cco"), "_CLOSERS", []
    )
    monkeypatch.setattr(module, "_rank_world", lambda: (0, 16))
    monkeypatch.setattr(module, "_group_max_tokens", lambda max_tokens: max_tokens)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(module, "_PREFILL_MTPR", 8)
    monkeypatch.setattr(module, "_DECODE_MTPRS", (2, 4))
    yield SimpleNamespace(
        module=module,
        built=built,
        communicators=communicators,
        real_communicator=real_communicator,
        real_rank_world=real_rank_world,
        moe=atom_modules.moe,
        group_max_tokens=group_max_tokens,
    )
    module.close_internode_instances()


# What the inherited `apply` passes for a SwiGLU layer.
SILU = {"swiglu_limit": 10.0}
# Not the operator's default, so a dropped quant argument shows.
QUANT = "a4w4"


def _weights(**overrides):
    layer = SimpleNamespace(
        _mi_w1=torch.empty(1),
        _mi_w1_scale=torch.empty(1),
        _mi_w2=torch.empty(1),
        _mi_w2_scale=torch.empty(1),
        w13_weight=None,
        w2_weight=None,
        w13_weight_scale=None,
        w2_weight_scale=None,
        w13_bias=None,
        w2_bias=None,
        expert_mask=None,
        swiglu_limit=10.0,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    vars(layer).update(overrides)
    return layer


def _instance(state, capacity=2, **overrides):
    settings = {
        "capacities": (8, 2, 4),
        "model_dim": 64,
        "inter_dim": 32,
        "experts": 256,
        "topk": 2,
        "quant": QUANT,
        "layer": _weights(),
        "activation": "silu",
        "swiglu_limit": 10.0,
    }
    settings.update(overrides)
    return state.module._get_instance(capacity, **settings)


def _production_capacities(internode, monkeypatch):
    monkeypatch.setattr(internode.module, "_PREFILL_MTPR", 4096)
    monkeypatch.setattr(
        internode.module, "_DECODE_MTPRS", (32, 64, 128, 256, 512, 1024)
    )


@pytest.mark.parametrize(
    "budget,expected",
    [
        (1, (32,)),
        (32, (32,)),
        (33, (64, 32)),
        (128, (128, 32, 64)),
        (129, (256, 32, 64, 128)),
        (513, (1024, 32, 64, 128, 256, 512)),
        (1025, (2048, 32, 64, 128, 256, 512, 1024)),
        (4096, (4096, 32, 64, 128, 256, 512, 1024)),
        (8192, (4096, 32, 64, 128, 256, 512, 1024)),
    ],
)
def test_token_budget_limits_actual_operator_allocations(
    internode, monkeypatch, budget, expected
):
    _production_capacities(internode, monkeypatch)
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=budget, quant=QUANT
    )
    monkeypatch.setattr(internode.module, "_group_rows", lambda: budget)
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    result = backend(
        hidden_states=x,
        topk_weights=torch.ones(1, 2),
        topk_ids=torch.zeros(1, 2, dtype=torch.int32),
        global_num_experts=256,
        moe_extra_args=SILU,
    )
    assert torch.equal(result, x)
    assert tuple(op.mtpr for op in internode.built) == expected
    assert all(
        op.mtpr <= 4096 and op.mtpr & (op.mtpr - 1) == 0 for op in internode.built
    )
    active = [op for op in internode.built if op.calls]
    assert len(active) == 1 and active[0].mtpr == expected[0]
    assert len(active[0].calls) == (budget + expected[0] - 1) // expected[0]


def _ep_budgets(internode, monkeypatch, budgets):
    import torch.distributed as dist

    ep = SimpleNamespace(world_size=len(budgets), cpu_group=object())
    calls = []

    def gather(out, local_budget, *, group):
        assert group is ep.cpu_group and len(out) == ep.world_size
        assert not torch.is_inference_mode_enabled()
        calls.append(local_budget)
        out[:] = budgets

    state = importlib.import_module("aiter.dist.parallel_state")
    monkeypatch.setattr(state, "get_ep_group", lambda: ep)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(
        internode.module, "_group_max_tokens", internode.group_max_tokens
    )
    return calls


def test_different_rank_budgets_produce_one_preallocation_sequence(
    internode, monkeypatch
):
    _production_capacities(internode, monkeypatch)
    calls = _ep_budgets(internode, monkeypatch, [129] + [128] * 15)
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 1)
    for local_budget in (128, 129):
        with torch.inference_mode():
            backend = internode.module.MegaInternodeFusedExperts(
                _weights(),
                model_dim=64,
                inter_dim=32,
                max_tokens=local_budget,
                quant=QUANT,
            )
            assert torch.is_inference_mode_enabled()
        assert backend._prefill_mtpr == 256
        assert backend._decode_mtprs == (32, 64, 128)
        backend(
            hidden_states=torch.zeros(1, 64, dtype=torch.bfloat16),
            topk_weights=torch.ones(1, 2),
            topk_ids=torch.zeros(1, 2, dtype=torch.int32),
            global_num_experts=256,
            moe_extra_args=SILU,
        )
    assert calls == [128, 129]
    assert [op.mtpr for op in internode.built] == [256, 32, 64, 128]


@pytest.mark.parametrize("invalid", [0, -1])
def test_invalid_rank_budget_is_rejected_before_operator_allocation(
    internode, monkeypatch, invalid
):
    calls = _ep_budgets(internode, monkeypatch, [128] * 15 + [invalid])
    with pytest.raises(ValueError, match="token budgets must be positive"):
        internode.module.MegaInternodeFusedExperts(
            _weights(), model_dim=64, inter_dim=32, max_tokens=128, quant=QUANT
        )
    assert calls == [128] and not internode.built


def test_budgeted_capacities_are_ready_for_padded_and_idle_graph_steps(
    internode, monkeypatch
):
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=4, quant=QUANT
    )

    def run(rows, valid):
        monkeypatch.setattr(internode.module, "_group_rows", lambda: rows)
        ids = torch.zeros(rows, 2, dtype=torch.int32)
        ids[valid:] = -1
        return backend(
            hidden_states=torch.ones(rows, 64, dtype=torch.bfloat16),
            topk_weights=torch.ones(rows, 2),
            topk_ids=ids,
            global_num_experts=256,
            moe_extra_args=SILU,
        )

    run(1, 1)  # Small startup forward must prebuild the wider reachable bucket.
    assert [op.mtpr for op in internode.built] == [4, 2]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    run(4, 3)  # Speculative/graph padding at the configured token limit.
    run(2, 0)  # An idle rank still participates at its graph's padded width.
    assert [op.mtpr for op in internode.built] == [4, 2]
    wider, smaller = internode.built
    assert (wider.calls[-1][2][3:] == -1).all()
    assert (smaller.calls[-1][2] == -1).all()


def test_cold_graph_step_cannot_allocate_a_budgeted_operator(internode, monkeypatch):
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=4, quant=QUANT
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="was not built before graph capture"):
        backend(
            hidden_states=torch.zeros(4, 64, dtype=torch.bfloat16),
            topk_weights=torch.ones(4, 2),
            topk_ids=torch.zeros(4, 2, dtype=torch.int32),
            global_num_experts=256,
            moe_extra_args=SILU,
        )
    assert not internode.built


def test_initialization_is_cached_and_closed(internode):
    first = _instance(internode)
    assert first["op"].quant == QUANT
    assert _instance(internode) is first
    assert len(internode.built) == 1
    first["op"].close.assert_not_called()
    internode.module.close_internode_instances()
    first["op"].close.assert_called_once_with()


@pytest.mark.parametrize("start,rows", [(0, 2), (2, 1), (4, 0)])
def test_chunk_forwards_actual_views_and_invalid_routes(internode, start, rows):
    instance = _instance(internode, capacity=4)
    x = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64).to(torch.bfloat16)
    weights = torch.ones(3, 2)
    ids = torch.tensor([[0, -1], [-1, 2], [3, 4]], dtype=torch.int32)
    result = internode.module._run_chunk(
        instance, _weights(), x, ids, weights, start, rows
    )
    actual_x, actual_weights, actual_ids = instance["op"].calls[-1]
    assert result.shape == (rows, 64)
    assert torch.equal(actual_x, x[start : start + rows])
    assert torch.equal(actual_weights, weights[start : start + rows])
    assert torch.equal(actual_ids, ids[start : start + rows])
    layer = _weights()
    internode.module._run_chunk(instance, layer, x, ids, weights, start, rows)
    bound = instance["op"].bind_weights.call_args.args
    expected = (layer._mi_w1, layer._mi_w1_scale, layer._mi_w2, layer._mi_w2_scale)
    assert all(a is b for a, b in zip(bound, expected, strict=True))


@pytest.mark.parametrize("local_rows", [0, 3, 10])
def test_mixed_dp_phase_uses_group_chunks_even_on_an_idle_rank(
    internode, monkeypatch, local_rows
):
    from atom.utils import forward_context

    group_rows = 10
    context = SimpleNamespace(
        running_tokens=local_rows,
        running_tokens_are_unified=False,
        running_tokens_across_dp=None,
        is_prefill=local_rows == group_rows,
        is_draft=False,
    )
    metadata = forward_context.DPMetadata(np.array([local_rows, group_rows]))
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(context=context, dp_metadata=metadata),
    )
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=group_rows, quant=QUANT
    )
    x = torch.arange(local_rows * 64).reshape(local_rows, 64).to(torch.bfloat16)
    result = backend(
        hidden_states=x,
        topk_weights=torch.ones(local_rows, 2),
        topk_ids=torch.zeros(local_rows, 2, dtype=torch.int32),
        global_num_experts=256,
        activation=internode.moe.ActivationType.Silu,
        moe_extra_args=SILU,
    )
    assert torch.equal(result, x)
    prefill = next(op for op in internode.built if op.mtpr == 8)
    assert [call[0].shape[0] for call in prefill.calls] == [
        min(local_rows, 8),
        max(local_rows - 8, 0),
    ]
    assert all(not op.calls for op in internode.built if op.mtpr != 8)


@pytest.mark.parametrize(
    "unified,running,dp_rows,expected",
    [(True, 4, None, 4), (False, 3, 10, 10), (True, 0, 10, 10)],
)
def test_group_rows_uses_the_agreed_step_width(
    internode, monkeypatch, unified, running, dp_rows, expected
):
    from atom.utils import forward_context

    context = SimpleNamespace(
        running_tokens=running,
        running_tokens_are_unified=unified,
        running_tokens_across_dp=None,
    )
    metadata = (
        forward_context.DPMetadata(np.array([running, dp_rows]))
        if dp_rows is not None
        else None
    )
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(context=context, dp_metadata=metadata),
    )
    assert internode.module._group_rows() == expected


def test_teardown_attempts_every_capacity_in_reverse_order(internode):
    first, second = _instance(internode), _instance(internode, capacity=4)
    calls = []
    first["op"].close.side_effect = lambda: calls.append(2)

    def fail():
        calls.append(4)
        raise RuntimeError("close failed")

    second["op"].close.side_effect = fail
    with pytest.raises(RuntimeError, match="close failed"):
        internode.module.close_internode_instances()
    assert calls == [4, 2] and not internode.module._INSTANCES


def test_the_operators_close_through_mega_cco(internode):
    mega_cco = importlib.import_module("atom.model_ops.fused_moe.mega_cco")
    ops = [_instance(internode, capacity=c)["op"] for c in (2, 4)]
    assert mega_cco._CLOSERS == [internode.module.close_internode_instances]
    mega_cco.close_mega_operators()
    for op in ops:
        op.close.assert_called_once_with()
    assert not internode.module._INSTANCES and not internode.module._COMMUNICATORS


def test_every_capacity_gets_the_layers_settings_on_one_communicator(
    internode, monkeypatch
):
    ep = SimpleNamespace(rank_in_group=5, world_size=16)
    state = importlib.import_module("aiter.dist.parallel_state")
    monkeypatch.setattr(state, "get_ep_group", lambda: ep)
    monkeypatch.setattr(internode.module, "_rank_world", internode.real_rank_world)
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 1)
    layer = _weights()
    backend = internode.module.MegaInternodeFusedExperts(
        layer, model_dim=64, inter_dim=32, max_tokens=8, quant=QUANT
    )
    with torch.inference_mode():
        out = backend(
            hidden_states=torch.zeros(1, 64, dtype=torch.bfloat16),
            topk_weights=torch.ones(1, 3, dtype=torch.bfloat16),
            topk_ids=torch.zeros(1, 3, dtype=torch.int64),
            global_num_experts=288,
            moe_extra_args=SILU,
        )
    assert out.dtype == torch.bfloat16
    assert not any(mode for op in internode.built for mode in op.inference_modes)
    shape = {"model_dim": 64, "inter_dim": 32, "experts": 288, "topk": 3}
    assert [call[1:] for call in internode.communicators] == [
        ((8, 2, 4), {**shape, "quant": QUANT})
    ] * 3
    [family_comm] = internode.module._COMMUNICATORS.values()
    weights = ("w1", "w1_scale", "w2", "w2_scale")
    for op in internode.built:
        settings = dict(op.settings)
        for name in weights:
            assert settings.pop(name) is getattr(layer, f"_mi_{name}"), name
        assert settings.pop("communicator") is family_comm
        assert settings == {
            **shape,
            "rank": 5,
            "world_size": 16,
            "quant": QUANT,
            "max_tok_per_rank": op.mtpr,
            "act": "silu",
            "swiglu_limit": 10.0,
            "situ_beta": 1.0,
            "situ_linear_beta": 1.0,
        }
    [(_, routed_weights, routed_ids)] = [c for op in internode.built for c in op.calls]
    assert (routed_weights.dtype, routed_ids.dtype) == (torch.float32, torch.int32)


def test_a_family_sizes_one_communicator_for_all_its_capacities(internode, monkeypatch):
    mega_cco = importlib.import_module("atom.model_ops.fused_moe.mega_cco")
    asked, backends, own, sized = [], [], [], []
    manager = SimpleNamespace(
        get_or_create_cco_communicator=lambda vmm: asked.append(vmm) or "manager"
    )
    ep = SimpleNamespace(
        world_size=6,
        rank_in_group=5,
        # The EP group's global ranks: its leader is not global rank 0.
        ranks=list(range(32, 38)),
        device_communicator=SimpleNamespace(
            get_or_create_all2all_manager=lambda b: backends.append(b) or manager
        ),
    )
    state = importlib.import_module("aiter.dist.parallel_state")
    monkeypatch.setattr(state, "get_ep_group", lambda: ep)
    kernel = importlib.import_module("aiter.ops.flydsl.kernels.mega_moe_internode")
    monkeypatch.setattr(
        kernel.MegaMoEInternode,
        "required_vmm_bytes",
        classmethod(
            lambda cls, **shape: sized.append(shape) or shape["max_tok_per_rank"] << 20
        ),
        raising=False,
    )
    monkeypatch.setattr(mega_cco, "_init_cco_comm", lambda *a: own.append(a) or "own")
    monkeypatch.setattr(mega_cco, "_BORROWED_COMMUNICATOR", None)
    monkeypatch.setattr(mega_cco, "_OWN_COMMUNICATORS", [])
    shape = {
        "model_dim": 64,
        "inter_dim": 32,
        "experts": 256,
        "topk": 2,
        "quant": QUANT,
    }
    target = internode.real_communicator("target", (8, 2, 4), **shape)
    assert internode.real_communicator("target", (8, 2, 4), **shape) == target
    draft_shape = {**shape, "experts": 128, "topk": 1}
    draft = internode.real_communicator("draft", (8, 2, 4), **draft_shape)
    # The target borrows the MoRI v2 manager's; the draft gets its own.
    assert (target, draft) == ("manager", "own")
    assert asked == [14 << 20]
    assert own == [(6, 5, 32, 14 << 20)]
    assert backends == ["mori_v2", "mori_v2"]
    assert sized == [
        {**s, "world_size": 6, "max_tok_per_rank": m}
        for s in (shape, draft_shape)
        for m in (8, 2, 4)
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_dim", 65),
        ("inter_dim", 33),
        ("experts", 128),
        ("topk", 3),
        ("quant", "a8w4"),
        ("activation", "situv2"),
        ("swiglu_limit", 7.0),
        ("situ_beta", 5.0),
        ("situ_linear_beta", 26.0),
        ("device", 1),
        ("rank", 1),
        ("world", 8),
    ],
)
def test_every_operator_setting_keys_its_own_instance(
    internode, monkeypatch, field, value
):
    first = _instance(internode)
    assert _instance(internode) is first
    changed = {}
    if field == "device":
        monkeypatch.setattr(torch.cuda, "current_device", lambda: value)
    elif field == "rank":
        monkeypatch.setattr(internode.module, "_rank_world", lambda: (value, 16))
    elif field == "world":
        monkeypatch.setattr(internode.module, "_rank_world", lambda: (0, value))
    else:
        changed[field] = value
    assert _instance(internode, **changed) is not first


@pytest.mark.parametrize("situ", [False, True])
def test_inherited_apply_passes_model_activation_parameters(
    internode, monkeypatch, situ
):
    layer = _weights()
    backend = internode.module.MegaInternodeFusedExperts(
        layer, model_dim=64, inter_dim=32, max_tokens=8, quant=QUANT
    )
    method = object.__new__(internode.moe.MegaInternodeMxfp4MoEMethod)
    method.fused_experts = backend
    method.use_triton = method.use_triton_ep = method.use_triton_decode = False
    method.use_flydsl_herd = False
    method.fp8_activations = method.is_guinterleave = False
    method.quant_type = internode.moe.QuantType.per_1x32
    method.hidden_pad = method.intermediate_pad = 0
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 2)
    activation = (
        internode.moe.ActivationType.Situv2
        if situ
        else internode.moe.ActivationType.Silu
    )
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    result = method.apply(
        layer,
        x,
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
        global_num_experts=256,
        activation=activation,
    )
    assert torch.equal(result, x)
    for op in internode.built:
        assert op.settings["act"] == ("situv2" if situ else "silu")
        assert op.settings["swiglu_limit"] == (0.0 if situ else 10.0)
        assert op.settings["situ_beta"] == (4.0 if situ else 1.0)
        assert op.settings["situ_linear_beta"] == (25.0 if situ else 1.0)


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({"beta": 6.0, "linear_beta": 30.0}, (6.0, 30.0)),
        ({"beta": None, "linear_beta": None}, (1.0, 1.0)),
    ],
)
def test_situ_defaults_and_explicit_parameters(internode, monkeypatch, extra, expected):
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=8, quant=QUANT
    )
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 1)
    backend(
        hidden_states=torch.zeros(1, 64, dtype=torch.bfloat16),
        topk_weights=torch.ones(1, 2),
        topk_ids=torch.zeros(1, 2, dtype=torch.int32),
        global_num_experts=256,
        activation=internode.moe.ActivationType.Situv2,
        moe_extra_args=extra,
    )
    assert [
        (op.settings["situ_beta"], op.settings["situ_linear_beta"])
        for op in internode.built
    ] == [expected] * 3


def _dp(size, local):
    """A ParallelConfig double: `local` of `size` DP ranks on this node."""
    return SimpleNamespace(
        data_parallel_size=size,
        data_parallel_size_local=local,
        is_multinode_dp=local < size,
    )


def _config(**overrides):
    settings = {
        "moe_backend": "mega",
        "enable_expert_parallel": True,
        "enable_dp_attention": True,
        "tensor_parallel_size": 1,
        "parallel_config": _dp(16, 8),
    }
    settings.update(overrides)
    return atom_config_double(**settings)


def _parallel(atom_modules, monkeypatch, config):
    moe = atom_modules.moe
    monkeypatch.setattr(moe, "get_dp_group", lambda: SimpleNamespace(rank_in_group=3))
    parallel_state = importlib.import_module("aiter.dist.parallel_state")
    monkeypatch.setattr(
        parallel_state, "get_prefill_context_model_parallel_world_size", lambda: 1
    )
    with use_custom_atom_config(config):
        return moe.FusedMoEParallelConfig.make(1, 16, config)


def test_unflattened_dp_is_rejected_before_loading_weights():
    with pytest.raises(ValueError, match="shard experts across DP ranks"):
        Config._init_moe_backend(_config(enable_dp_attention=False))


@pytest.mark.parametrize(
    "backend,sp,dp,local,expected",
    [
        ("standard", 1, 16, 8, False),
        ("mega", 1, 8, 8, False),
        ("mega", 1, 16, 8, True),
        ("mega", 2, 1, 1, False),
        ("mega", 2, 16, 8, False),
    ],
)
def test_mega_implementation_is_selected_by_topology(backend, sp, dp, local, expected):
    config = _config(
        moe_backend=backend,
        sequence_parallel_size=sp,
        parallel_config=_dp(dp, local),
    )
    Config._init_moe_backend(config)
    assert is_internode_mega(config) is expected


def test_a_single_node_worker_past_rank_zero_stays_single_node():
    # In a DP worker data_parallel_rank is its own rank, so is_multinode_dp is
    # true on ranks 1.. of a single-node group.
    config = _config(
        parallel_config=SimpleNamespace(
            data_parallel_size=8,
            data_parallel_size_local=8,
            data_parallel_rank=3,
            is_multinode_dp=True,
        ),
    )
    assert not is_internode_mega(config)


def test_a_fake_eplb_worker_on_one_node_stays_single_node():
    # --fake-eplb shrinks a worker's data_parallel_size_local to the visible
    # devices (`_resolve_dp_engine_count`): 8 ranks on 4 devices.
    config = _config(fake_eplb=True, parallel_config=_dp(8, 4))
    assert not is_internode_mega(config)
    assert is_internode_mega(_config(parallel_config=_dp(8, 4)))


def test_mega_stays_single_node_off_gfx950(atom_modules, monkeypatch):
    monkeypatch.setattr(atom_config, "_runs_internode_mega", lambda: False)
    config = _config(tensor_parallel_size=4)
    Config._init_moe_backend(config)
    assert not is_internode_mega(config)
    with use_custom_atom_config(config):
        assert atom_modules.moe._mxfp4_moe_method_cls() is (
            atom_modules.moe.MegaMxfp4MoEMethod
        )


@pytest.mark.parametrize(
    "arch,expected",
    [("gfx950", True), ("gfx942", False), ("gfx1250", False), ("gfx951", False)],
)
def test_internode_mega_runs_on_gfx950_only(atom_modules, monkeypatch, arch, expected):
    chip_info = importlib.import_module("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch, raising=False)
    assert _RUNS_INTERNODE_MEGA() is expected


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"tensor_parallel_size": 2}, "two-node EP16"),
        ({"pipeline_parallel_size": 2}, "two-node EP16"),
        ({"prefill_context_parallel_size": 2}, "two-node EP16"),
        ({"enable_expert_parallel": False}, "two-node EP16"),
        (
            {"parallel_config": _dp(32, 8)},
            "two-node EP16",
        ),
        (
            {"parallel_config": _dp(16, 4)},
            "two-node EP16",
        ),
        ({"enable_tbo": True}, "disable TBO"),
        ({"enable_tbo_decode": True}, "disable TBO"),
        ({"eplb_enable": True}, "does not support EPLB"),
    ],
)
def test_internode_mega_refuses_unsupported_topology_and_overlap(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        Config._init_moe_backend(_config(**overrides))


@pytest.mark.parametrize(
    "backend,ep,dp,local,method_name",
    [
        ("standard", True, 16, 8, "Mxfp4MoEMethod"),
        ("mega", True, 8, 8, "MegaMxfp4MoEMethod"),
        ("mega", True, 16, 8, "MegaInternodeMxfp4MoEMethod"),
        ("mega", False, 1, 1, "Mxfp4MoEMethod"),
    ],
)
def test_method_factory_preserves_single_node_and_sp_mega(
    atom_modules, monkeypatch, backend, ep, dp, local, method_name
):
    moe = atom_modules.moe
    config = _config(
        moe_backend=backend,
        enable_expert_parallel=ep,
        parallel_config=_dp(dp, local),
    )
    methods = {}
    for name in ("Mxfp4MoEMethod", "MegaMxfp4MoEMethod", "MegaInternodeMxfp4MoEMethod"):
        methods[name] = object()
        monkeypatch.setattr(moe, name, lambda *args, result=methods[name]: result)
    with use_custom_atom_config(config):
        assert moe._make_mxfp4_moe_method(None, None) is methods[method_name]


@pytest.mark.parametrize(
    "attention,flatten", [(True, False), (False, True), (True, True)]
)
def test_supported_config_shards_experts_over_all_sixteen_ranks(
    atom_modules, monkeypatch, attention, flatten
):
    config = _config(enable_dp_attention=attention, moe_ep_flatten_tp_across_dp=flatten)
    Config._init_moe_backend(config)
    parallel = _parallel(atom_modules, monkeypatch, config)
    assert parallel.use_ep and parallel.ep_size == 16 and parallel.ep_rank == 3
    assert parallel.local_ep_size == 8 and parallel.tp_size == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_ep": False},
        {"tp_size": 2},
        {"ep_size": 1},
        {"dp_size": 8},
        {"local_ep_size": 16},
    ],
)
def test_method_rejects_actual_sharding_mismatch(atom_modules, monkeypatch, overrides):
    parallel = _parallel(atom_modules, monkeypatch, _config())
    vars(parallel).update(overrides)
    with pytest.raises(ValueError, match="two-node EP16"):
        atom_modules.moe.MegaInternodeMxfp4MoEMethod(
            None, SimpleNamespace(moe_parallel_config=parallel)
        )


@pytest.mark.parametrize(
    "backend,disable_mori,installed",
    [
        ("none", False, True),
        ("auto", True, True),
        ("mori", True, True),
        ("auto", False, False),
        ("mori", False, False),
    ],
)
def test_dp_gather_fallback_is_rejected_before_method_initialization(
    atom_modules, monkeypatch, backend, disable_mori, installed
):
    moe = atom_modules.moe
    monkeypatch.setattr(moe.envs, "ATOM_DISABLE_MORI_EP", disable_mori)
    monkeypatch.setattr(moe, "_has_module", lambda name: installed)
    parallel = _parallel(
        atom_modules, monkeypatch, _config(moe_all2all_backend=backend)
    )
    assert not parallel.use_all2all_kernels
    with pytest.raises(ValueError, match="requires the MoRI all-to-all path"):
        moe.MegaInternodeMxfp4MoEMethod(
            None, SimpleNamespace(moe_parallel_config=parallel)
        )


@pytest.mark.parametrize("backend", ["auto", "mori"])
def test_supported_method_keeps_rows_on_the_alltoall_path(
    atom_modules, monkeypatch, backend
):
    moe = atom_modules.moe
    monkeypatch.setattr(moe.envs, "ATOM_DISABLE_MORI_EP", False)
    monkeypatch.setattr(moe, "_has_module", lambda name: True)
    monkeypatch.setattr(moe, "get_gfx", lambda: "gfx950")
    # Asks the inherited method for Triton experts after the EP dispatch.
    monkeypatch.setenv("ATOM_USE_TRITON_MOE", "1")
    config = _config(moe_all2all_backend=backend)
    parallel = _parallel(atom_modules, monkeypatch, config)
    fused_config = moe.FusedMoEConfig(
        num_experts=256,
        experts_per_token=2,
        hidden_dim=64,
        num_local_experts=16,
        moe_parallel_config=parallel,
        expert_layout=moe.MoEExpertLayout.make(
            num_routed=256,
            num_fused_shared_experts=0,
            num_configured_redundant=0,
            ep_size=16,
            use_all2all=True,
            eplb_enabled=False,
        ),
        in_dtype=torch.bfloat16,
    )
    quant = SimpleNamespace(
        quant_type=moe.QuantType.per_1x32,
        quant_dtype=moe.dtypes.fp4x2,
        quant_method="",
        is_dynamic=True,
    )
    with use_custom_atom_config(config):
        method = moe.MegaInternodeMxfp4MoEMethod(quant, fused_config)
    assert parallel.use_all2all_kernels and not method.use_triton_ep


def test_the_token_budget_is_agreed_once_for_every_layer(internode, monkeypatch):
    calls = _ep_budgets(internode, monkeypatch, [128] * 16)
    for _ in range(3):
        internode.module.MegaInternodeFusedExperts(
            _weights(), model_dim=64, inter_dim=32, max_tokens=128, quant=QUANT
        )
    assert calls == [128]


def _raw_weights(experts=2, local=2, inter=64, hidden=128):
    return SimpleNamespace(
        w13_weight=torch.zeros(experts, 2 * inter, hidden // 2, dtype=torch.uint8),
        w13_weight_scale=torch.zeros(experts, 2 * inter, hidden // 32),
        w2_weight=torch.zeros(experts, hidden, inter // 2, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(experts, hidden, inter // 32),
        w13_bias=None,
        w2_bias=None,
        local_num_experts=local,
    )


@pytest.fixture
def layouts(internode, monkeypatch):
    """What `build_internode_weights` hands the op's `prepare_weights`, and
    the distinct layouts it returns, recorded."""
    calls, laid_out = [], []
    kernel = importlib.import_module("aiter.ops.flydsl.kernels.mega_moe_internode")

    def prepare(w1, w1_scale, w2, w2_scale):
        calls.append((w1, w1_scale, w2, w2_scale))
        laid_out[:] = [t.clone() for t in (w1, w1_scale, w2, w2_scale)]
        return tuple(laid_out)

    monkeypatch.setattr(
        kernel.MegaMoEInternode, "prepare_weights", staticmethod(prepare), raising=False
    )
    return SimpleNamespace(calls=calls, laid_out=laid_out)


def test_weights_take_the_ops_layouts(internode, layouts):
    layer = _raw_weights()
    raw = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    pointers = [getattr(layer, name).data_ptr() for name in raw]
    internode.module.build_internode_weights(layer)
    [args] = layouts.calls
    assert [t.data_ptr() for t in args] == pointers
    built = ("_mi_w1", "_mi_w1_scale", "_mi_w2", "_mi_w2_scale")
    assert all(
        getattr(layer, name) is out
        for name, out in zip(built, layouts.laid_out, strict=True)
    )


def test_weights_must_be_this_ranks_experts(internode, layouts):
    with pytest.raises(RuntimeError, match="local weights 2 != local_num_experts 4"):
        internode.module.build_internode_weights(_raw_weights(local=4))
    assert not layouts.calls


@pytest.mark.parametrize("bias", ["w13_bias", "w2_bias"])
def test_expert_biases_are_refused(internode, layouts, bias):
    method = object.__new__(internode.moe.MegaInternodeMxfp4MoEMethod)
    layer = _raw_weights()
    setattr(layer, bias, torch.zeros(1))
    with pytest.raises(NotImplementedError, match="expert biases"):
        method._process_weight_layout_after_loading(layer)
    assert not layouts.calls


def test_raw_weights_and_scales_are_released(internode, layouts):
    method = object.__new__(internode.moe.MegaInternodeMxfp4MoEMethod)
    layer = _raw_weights()
    method._process_weight_layout_after_loading(layer)
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        assert getattr(layer, name).numel() == 0, name


@pytest.mark.parametrize(
    "method_name,error",
    [
        ("MegaInternodeMxfp4MoEMethod", None),
        ("MegaMxfp4MoEMethod", "internode MegaMoE supports only MXFP4"),
        ("Mxfp4MoEMethod", "internode MegaMoE supports only MXFP4"),
    ],
)
def test_internode_backend_check(atom_modules, monkeypatch, method_name, error):
    moe = atom_modules.moe
    layer = SimpleNamespace(quant_method=object.__new__(getattr(moe, method_name)))
    with use_custom_atom_config(_config()):
        if error is None:
            moe.FusedMoE._validate_moe_backend(layer)
        else:
            with pytest.raises(TypeError, match=error):
                moe.FusedMoE._validate_moe_backend(layer)


def test_closing_agrees_on_the_budget_again(internode, monkeypatch):
    calls = _ep_budgets(internode, monkeypatch, [128] * 16)
    internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=128, quant=QUANT
    )
    internode.module.close_internode_instances()
    internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=128, quant=QUANT
    )
    assert calls == [128, 128]


def _call(backend, rows=1, **overrides):
    kwargs = {
        "hidden_states": torch.zeros(rows, 64, dtype=torch.bfloat16),
        "topk_weights": torch.ones(rows, 2),
        "topk_ids": torch.zeros(rows, 2, dtype=torch.int32),
        "global_num_experts": 256,
        "moe_extra_args": SILU,
    }
    return backend(**(kwargs | overrides))


@pytest.mark.parametrize(
    "refused,error",
    [
        ("x_scale", NotImplementedError),
        ("apply_router_weight_on_input", NotImplementedError),
        ("activation", NotImplementedError),
    ],
)
def test_quantized_rows_input_side_router_weights_and_other_activations_are_refused(
    internode, monkeypatch, refused, error
):
    overrides = {
        "x_scale": torch.ones(1),
        "apply_router_weight_on_input": True,
        "activation": internode.moe.ActivationType.Swiglu,
    }
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=8, quant=QUANT
    )
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 1)
    with pytest.raises(error):
        _call(backend, **{refused: overrides[refused]})
    assert not any(op.calls for op in internode.built)


def test_local_rows_past_the_group_rows_are_refused(internode, monkeypatch):
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=8, quant=QUANT
    )
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 2)
    with pytest.raises(RuntimeError, match="local rows 3 > group rows 2"):
        _call(backend, rows=3)
    assert not any(op.calls for op in internode.built)


def test_a_layer_selects_its_operators_once(internode, monkeypatch):
    backend = internode.module.MegaInternodeFusedExperts(
        _weights(), model_dim=64, inter_dim=32, max_tokens=8, quant=QUANT
    )
    monkeypatch.setattr(internode.module, "_group_rows", lambda: 1)
    _call(backend)
    looked_up = Mock(side_effect=AssertionError("looked up again"))
    monkeypatch.setattr(internode.module, "_get_instance", looked_up)
    _call(backend)
    _call(backend, rows=1)
    assert sum(len(op.calls) for op in internode.built) == 3


def test_the_method_builds_its_backend_for_the_scheduler_budget(internode, monkeypatch):
    seen = {}
    backend, quant_config = object(), object()
    layer = _weights()

    def build(built_layer, **kwargs):
        assert built_layer is layer
        seen.update(kwargs)
        return backend

    monkeypatch.setattr(internode.module, "MegaInternodeFusedExperts", build)
    method = object.__new__(internode.moe.MegaInternodeMxfp4MoEMethod)
    method.moe = SimpleNamespace(max_num_tokens=96)
    method.hidden_size, method.intermediate_size = 64, 32
    method.routed_rows_wire = object()
    monkeypatch.setattr(method, "get_fused_moe_quant_config", lambda _: quant_config)
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", QUANT)
    method.init_prepare_finalize(layer)
    assert seen == {"model_dim": 64, "inter_dim": 32, "max_tokens": 96, "quant": QUANT}
    assert method.fused_experts is backend
    assert method.moe_quant_config is quant_config
    # MegaMoEInternode quantizes the bf16 rows itself.
    assert method.routed_rows_wire is None


@pytest.mark.parametrize("two_node", [False, True])
def test_two_node_mega_keeps_shared_experts_out_of_the_routed_launch(
    atom_modules, monkeypatch, two_node
):
    topk = importlib.import_module("atom.model_ops.topK")
    spec = SimpleNamespace(quant_dtype="fp4", quant_type="1x32", is_dynamic=True)
    config = SimpleNamespace(
        moe_backend="mega" if two_node else "standard",
        sequence_parallel_size=1,
        fake_eplb=False,
        parallel_config=SimpleNamespace(
            data_parallel_size=16, data_parallel_size_local=8, is_multinode_dp=True
        ),
        moe_ep_flatten_tp_across_dp=False,
        moe_all2all_backend="mori",
        enable_expert_parallel=True,
        eplb_enable=False,
        quant_config=None,
    )
    monkeypatch.setattr(topk, "get_current_atom_config", lambda: config)
    # The MoRI dispatch takes the fused shared expert's rows when asked to.
    monkeypatch.setattr(topk, "_has_module", lambda name: True)
    monkeypatch.setattr(topk.envs, "ATOM_DISABLE_MORI_EP", False)
    monkeypatch.setattr(topk.envs, "ATOM_FUSE_SHARED_EXPERT", True)
    monkeypatch.setattr(
        topk, "_dispatch_accepts_local_replica_shared_expert", lambda: True
    )
    quant = SimpleNamespace(get_layer_quant_config=lambda *a, **k: spec)
    fuses = topk.is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config(
        quant, "model.layers.3.ffn.shared_experts", "model.layers.3.ffn.experts"
    )
    assert fuses is not two_node


def test_mono_decode_gets_no_routed_expert_copies(internode):
    method = object.__new__(internode.moe.MegaInternodeMxfp4MoEMethod)
    with pytest.raises(NotImplementedError, match="no routed-expert copies"):
        method.routed_expert_copies(_weights())
