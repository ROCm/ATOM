# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

moe_mod = None


@pytest.fixture(scope="module", autouse=True)
def _moe_module():
    """`atom.model_ops.moe`; on a host without a usable AITER (the CPU job)
    loaded against its stand-ins, so these cases run there too."""
    global moe_mod
    with atom_without_aiter() as load:
        moe_mod = load("atom.model_ops.moe")
        yield
    moe_mod = None


def test_mega_method_is_mxfp4_specialization():
    assert issubclass(moe_mod.MegaMxfp4MoEMethod, moe_mod.Mxfp4MoEMethod)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("backend_name", ["standard", "mega"])
def test_mxfp4_method_selection(monkeypatch, backend_name, ep):
    standard_method = object()
    mega_method = object()
    config = SimpleNamespace(moe_backend=backend_name, enable_expert_parallel=ep)
    monkeypatch.setattr(moe_mod, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(moe_mod, "Mxfp4MoEMethod", lambda *_args: standard_method)
    monkeypatch.setattr(moe_mod, "MegaMxfp4MoEMethod", lambda *_args: mega_method)
    selected = moe_mod._make_mxfp4_moe_method(object(), object())

    # `mega` is the EP MegaMoE method; without EP (SP / TP MegaMoE) it runs
    # over the standard method's weights.
    use_mega = backend_name == "mega" and ep
    assert selected is (mega_method if use_mega else standard_method)
    if not ep:
        # Nor does it hold the layer to the EP backend's requirements.
        moe_mod.FusedMoE._validate_moe_backend(SimpleNamespace(quant_method=selected))


def _mxfp4_method(monkeypatch, gfx, fp8_activations):
    """An Mxfp4MoEMethod on `gfx` with ATOM_MOE_GU_ITLV off."""
    monkeypatch.setattr(
        moe_mod, "get_current_atom_config", lambda: SimpleNamespace(eplb_enable=False)
    )
    monkeypatch.setattr(moe_mod, "get_gfx", lambda: gfx)
    monkeypatch.setattr(moe_mod.envs, "is_set", lambda _name: True)
    monkeypatch.setattr(moe_mod.envs, "ATOM_USE_TRITON_MOE", False)
    monkeypatch.setattr(moe_mod.envs, "ATOM_MOE_GU_ITLV", False)
    # AITER_FLYDSL_USE_HERD unset, as by default (AITER's stand-in reads it set).
    monkeypatch.setattr(moe_mod, "_FLYDSL_USE_HERD", False)
    quant_config = SimpleNamespace(
        quant_type=object(), quant_dtype=object(), quant_method=None, is_dynamic=True
    )
    moe_config = SimpleNamespace(
        a_quant_dtype=None,
        mxfp4_fp8_activations=fp8_activations,
        use_ep=False,
        in_dtype=torch.bfloat16,
        hidden_dim=256,
    )
    return moe_mod.Mxfp4MoEMethod(quant_config, moe_config)


@pytest.mark.parametrize("fp8_activations", [False, True])
def test_fp8_activations_interleave_without_the_env_flag(monkeypatch, fp8_activations):
    # aiter's A8W4 kernels read interleaved gate/up rows only, so a layer that
    # asks for MXFP8 activations must get that layout whatever the env says.
    method = _mxfp4_method(monkeypatch, "gfx950", fp8_activations)

    assert method.fp8_activations is fp8_activations
    assert method.is_guinterleave is fp8_activations
    # Routed rows that move between ranks travel in the MXFP8 the experts take.
    wire = method.routed_rows_wire
    assert (wire is not None and wire.dtype == moe_mod.dtypes.fp8) is fp8_activations


@pytest.mark.parametrize("fp8_activations", [False, True])
def test_gfx1250_interleaves_without_the_env_flag(monkeypatch, fp8_activations):
    # aiter's gfx1250 fused_moe rejects the separated gate/up layout, so every
    # MXFP4 layer there gets interleaved rows, MXFP8 activations or not.
    method = _mxfp4_method(monkeypatch, "gfx1250", fp8_activations)

    assert method.is_gfx1250 is True
    assert method.is_guinterleave is True


@pytest.mark.parametrize(
    ("eplb_enabled", "expected_triton"),
    [(False, True), (True, False)],
)
def test_eplb_controls_effective_triton_backend(
    monkeypatch, eplb_enabled, expected_triton
):
    config = SimpleNamespace(eplb_enable=eplb_enabled)
    monkeypatch.setattr(moe_mod, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(moe_mod, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(moe_mod.envs, "is_set", lambda _name: True)
    monkeypatch.setattr(moe_mod.envs, "ATOM_USE_TRITON_MOE", True)
    monkeypatch.setattr(moe_mod.envs, "ATOM_USE_TRITON_MOE_DECODE", True)
    monkeypatch.setattr(moe_mod.envs, "ATOM_MOE_GU_ITLV", False)

    quant_config = SimpleNamespace(
        quant_type=object(),
        quant_dtype=object(),
        quant_method=None,
        is_dynamic=True,
    )
    # TP, not EP: `use_triton` is `use_triton_moe and not use_ep`, so the
    # expectation below is about the TP half of that pair.
    moe_config = SimpleNamespace(
        a_quant_dtype=None, mxfp4_fp8_activations=False, use_ep=False
    )

    method = moe_mod.Mxfp4MoEMethod(quant_config, moe_config)

    assert method.use_triton is expected_triton
    assert method.use_triton_decode is expected_triton


@pytest.mark.parametrize("fp8_activations", [False, True])
def test_standard_post_routing_arguments_are_preserved(monkeypatch, fp8_activations):
    calls = []

    def fake_fused_moe(*args, **kwargs):
        calls.append((args, kwargs))
        return "output"

    monkeypatch.setattr(moe_mod, "fused_moe", fake_fused_moe)
    method = object.__new__(moe_mod.Mxfp4MoEMethod)
    method.fused_experts = None
    method.use_flydsl_herd = False
    method.quant_type = "mxfp4"
    method.is_guinterleave = True
    method.fp8_activations = fp8_activations
    method.hidden_pad = 0
    method.intermediate_pad = 0
    # Skip the Triton block so apply() reaches the FlyDSL tail.
    # use_triton_decode=False also short-circuits get_forward_context().
    # `use_triton_ep` is the EP half of the same pair and is read further down;
    # False keeps this on the TP path the FlyDSL tail belongs to.
    method.use_triton = False
    method.use_triton_decode = False
    method.use_triton_ep = False
    layer = SimpleNamespace(
        w13_weight="w1",
        w2_weight="w2",
        w13_weight_scale="w1_scale",
        w2_weight_scale="w2_scale",
        w13_input_scale="a1_scale",
        w2_input_scale="a2_scale",
        w13_bias="b1",
        w2_bias="b2",
        expert_mask="mask",
        swiglu_limit=7.0,
    )

    result = method.apply(
        layer=layer,
        x="x",
        topk_weights="topk_weights",
        topk_ids="topk_ids",
        global_num_experts=16,
        expert_map="expert_map",
        activation="silu",
        apply_router_weight_on_input=False,
    )

    assert result == "output"
    args, kwargs = calls.pop()
    assert args == ("x", "w1", "w2", "topk_weights", "topk_ids")
    # An A8W4 layer names its activation dtype rather than leaving it to
    # aiter's per-arch default.
    assert kwargs.pop("quant_dtype_a", None) == (
        moe_mod.dtypes.fp8 if fp8_activations else None
    )
    assert kwargs == {
        "expert_mask": "mask",
        "activation": "silu",
        "quant_type": "mxfp4",
        "w1_scale": "w1_scale",
        "w2_scale": "w2_scale",
        "a1_scale": "a1_scale",
        "a2_scale": "a2_scale",
        "doweight_stage1": False,
        "bias1": "b1",
        "bias2": "b2",
        # No count: these rows were not marked as this rank's own.
        "num_local_tokens": None,
        "gate_mode": moe_mod.GateMode.INTERLEAVE.value,
        "swiglu_limit": 7.0,
    }


def test_mega_eplb_views_are_expert_major_aliases():
    layer = SimpleNamespace(
        _mega_w1=torch.arange(24),
        _mega_w1_scale=torch.arange(12),
        _mega_w2=torch.arange(36),
        _mega_w2_scale=torch.arange(8),
        local_num_experts=4,
    )
    method = object.__new__(moe_mod.MegaMxfp4MoEMethod)

    views = method.get_eplb_weight_views(layer)

    assert [tuple(view.shape) for view in views] == [(4, 6), (4, 3), (4, 9), (4, 2)]
    views[0][2, 1] = -1
    assert layer._mega_w1.view(4, -1)[2, 1].item() == -1


def test_mega_eplb_views_reject_non_expert_major_storage():
    layer = SimpleNamespace(
        _mega_w1=torch.arange(10),
        _mega_w1_scale=torch.arange(12),
        _mega_w2=torch.arange(36),
        _mega_w2_scale=torch.arange(8),
        local_num_experts=4,
    )
    method = object.__new__(moe_mod.MegaMxfp4MoEMethod)

    with pytest.raises(RuntimeError, match="evenly divisible"):
        method.get_eplb_weight_views(layer)


def test_mega_eplb_views_include_shared_expert():
    layer = SimpleNamespace(
        _mega_w1=torch.arange(30),
        _mega_w1_scale=torch.arange(15),
        _mega_w2=torch.arange(45),
        _mega_w2_scale=torch.arange(10),
        local_num_experts=5,
    )
    method = object.__new__(moe_mod.MegaMxfp4MoEMethod)

    views = method.get_eplb_weight_views(layer)

    assert [tuple(view.shape) for view in views] == [(5, 6), (5, 3), (5, 9), (5, 2)]
    assert torch.equal(views[0], layer._mega_w1.view(5, -1))


def test_mega_rejects_the_legacy_shared_expert_fusion(monkeypatch):
    monkeypatch.setattr(
        moe_mod,
        "get_current_atom_config",
        lambda: SimpleNamespace(moe_backend="mega", enable_expert_parallel=True),
    )
    monkeypatch.setattr(moe_mod, "sp_is_enabled", lambda: False)
    layer = SimpleNamespace(
        quant_method=object.__new__(moe_mod.MegaMxfp4MoEMethod),
        expert_layout=SimpleNamespace(mode=moe_mod.SharedExpertMode.LEGACY_AITER),
    )

    with pytest.raises(NotImplementedError, match="dispatch space"):
        moe_mod.FusedMoE._validate_moe_backend(layer)

    layer.expert_layout.mode = moe_mod.SharedExpertMode.LOCAL_REPLICA
    moe_mod.FusedMoE._validate_moe_backend(layer)
    layer.expert_layout.mode = moe_mod.SharedExpertMode.EPLB_ROUTED
    moe_mod.FusedMoE._validate_moe_backend(layer)


def test_mega_backend_uses_global_dispatch_width(monkeypatch):
    from atom.model_ops.fused_moe import flydsl_mega_experts as mega_module

    captured = {}

    def fake_route(_layer, **kwargs):
        captured.update(kwargs)
        return "route"

    def fake_run(_layer, _hidden, _weights, _ids, *, route):
        assert route == "route"
        return "output"

    monkeypatch.setattr(mega_module, "mega_route", fake_route)
    monkeypatch.setattr(mega_module, "run_mega_moe", fake_run)
    layer = SimpleNamespace(
        _mega_w1=torch.empty(33, 1),
        local_num_experts=33,
        swiglu_limit=0.0,
    )
    backend = mega_module.MegaFusedExperts(
        layer,
        model_dim=16,
        inter_dim=8,
        mtpr=256,
    )

    output = backend(
        hidden_states="hidden",
        topk_weights="weights",
        topk_ids=SimpleNamespace(shape=(1, 9)),
        global_num_experts=264,
    )

    assert output == "output"
    assert captured["experts"] == 264
    assert captured["topk"] == 9
    assert (captured["model_dim"], captured["inter_dim"]) == (16, 8)


def _m31_experts(monkeypatch):
    """The experts layer MiniMax-M3.1's MoE block builds, its FusedMoE recorded."""
    import atom.models.minimax_m3.model as m3

    class Experts(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.activation = kwargs["activation"]
            self.quant_method = None

    monkeypatch.setattr(m3, "FusedMoE", Experts)
    monkeypatch.setattr(m3, "ReplicatedLinear", lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(m3, "_tp_mega_layer", lambda config, layer_id: False)
    config = SimpleNamespace(
        num_local_experts=128,
        num_experts_per_tok=4,
        hidden_size=16,
        intermediate_size=8,
        swiglu_limit=7.0,
    )
    return m3.MiniMaxM3MoE(config, layer_id=3).experts


def _mega_layer(**attrs):
    return SimpleNamespace(
        # Emptied: Mega's weights replace it.
        w13_weight=torch.empty(0, dtype=torch.uint8),
        w2_weight=torch.empty(0, dtype=torch.uint8),
        _mega_w1=torch.empty(4, 2, dtype=torch.uint8),
        _mega_w1_scale=torch.empty(4, 3),
        _mega_w2=torch.empty(4, 5, dtype=torch.uint8),
        _mega_w2_scale=torch.empty(4, 6),
        local_num_experts=4,
        **attrs,
    )


def _mega_method(monkeypatch, layer, a_quant_dtype=None):
    """A MegaMxfp4MoEMethod after the real init_prepare_finalize on `layer`,
    recording the inherited apply (Mega's step) and any all2all kernel build."""
    from atom.model_ops.fused_moe import flydsl_mega_experts as mega_module

    state = SimpleNamespace(mega=[], prepared=0)

    def inherited_apply(method, layer, x, *_args, **kwargs):
        assert isinstance(method.fused_experts, mega_module.MegaFusedExperts)
        state.mega.append(x.shape[0])
        return x

    monkeypatch.setattr(moe_mod.Mxfp4MoEMethod, "apply", inherited_apply)

    method = object.__new__(moe_mod.MegaMxfp4MoEMethod)
    method.moe = SimpleNamespace(max_num_tokens=512, a_quant_dtype=a_quant_dtype)
    method.fused_experts = None
    method.hidden_size = 16
    method.intermediate_size = 8

    def make_prepare_finalize():
        state.prepared += 1

    method.maybe_make_prepare_finalize = make_prepare_finalize
    method.get_fused_moe_quant_config = lambda _layer: "quant config"
    method.init_prepare_finalize(layer)
    state.method, state.layer = method, layer
    state.mega_module = mega_module
    return state


def test_m31_mega_combines_over_a_bf16_wire_with_swiglu_oai(monkeypatch):
    from atom.model_ops.fused_moe import flydsl_mega_experts as mega_module

    experts = _m31_experts(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        mega_module,
        "mega_route",
        lambda _layer, **kwargs: captured.update(kwargs) or "route",
    )
    monkeypatch.setattr(
        mega_module, "run_mega_moe", lambda _layer, hidden, *_args, route: hidden
    )
    experts._mega_w1 = torch.empty(4, 1)
    experts.local_num_experts = 4
    backend = mega_module.MegaFusedExperts(experts, model_dim=16, inter_dim=8, mtpr=256)
    backend(
        hidden_states="hidden",
        topk_weights="weights",
        topk_ids=SimpleNamespace(shape=(1, 4)),
        global_num_experts=128,
        activation=experts.activation,
    )

    assert captured["combine_wire"] == "bf16"
    assert captured["act"] == "swigluoai"
    assert captured["swiglu_limit"] == 7.0


def test_m31_hands_its_shared_expert_to_the_routed_call(monkeypatch):
    """M3.1's MoE block attaches its SwiGLU-OAI shared expert where the
    constants are MegaMoE's, and an attached block's forward returns the routed
    call's output (2 * routed + shared) without running the shared expert."""
    m3 = pytest.importorskip("atom.models.minimax_m3.model")

    class Experts(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.quant_method = None
            self.scoring_func = kwargs["scoring_func"]
            self.routed_scaling_factor = kwargs["config"].routed_scaling_factor
            self._shared_in_expert = None

        def forward(self, hidden_states, router_logits):
            return hidden_states + 1

    class Shared(torch.nn.Module):
        def __init__(self, config, **_kwargs):
            super().__init__()
            self.swiglu_alpha = config.swiglu_alpha
            self.swiglu_beta = 1.0
            self.swiglu_limit = config.swiglu_limit

        def forward(self, x):
            raise AssertionError("ran")

    calls = []
    monkeypatch.setattr(m3, "FusedMoE", Experts)
    monkeypatch.setattr(m3, "MiniMaxM3MLP", Shared)
    monkeypatch.setattr(m3, "ReplicatedLinear", lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(m3, "_tp_mega_layer", lambda config, layer_id: False)
    monkeypatch.setattr(
        m3,
        "attach_mega_shared_expert",
        lambda experts, shared, **kw: calls.append((experts, shared, kw)),
    )

    def block(alpha):
        config = SimpleNamespace(
            num_local_experts=128,
            num_experts_per_tok=4,
            hidden_size=16,
            intermediate_size=8,
            n_shared_experts=1,
            swiglu_alpha=alpha,
            swiglu_limit=7.0,
            routed_scaling_factor=2.0,
        )
        return m3.MiniMaxM3MoE(config, layer_id=3)

    moe = block(1.702)
    assert calls == [
        (
            moe.experts,
            moe.shared_experts,
            {"is_draft_layer": False, "tp_size": 1, "use_dual_stream": False},
        )
    ]
    block(1.5)  # a SwiGLU alpha MegaMoE's shared tiles do not apply
    assert len(calls) == 1

    moe.experts._shared_in_expert = moe.shared_experts
    x = torch.zeros(2, 16)
    assert torch.equal(moe._forward(x), x + 1)


def _m31_vl_config():
    """MiniMax-M3.1's config as ATOM loads it: the checkpoint's Quark
    quantization_config on the VL root, none on the text_config the model's
    layers are built from."""
    from transformers import PretrainedConfig

    quant = {
        "quant_method": "quark",
        "global_quant_config": {
            "input_tensors": {"dtype": "fp4", "group_size": 32},
            "weight": {"dtype": "fp4", "group_size": 32},
        },
    }
    root = PretrainedConfig(quantization_config=quant)
    root.text_config = PretrainedConfig(hidden_size=6144, num_local_experts=128)
    return root


def test_m31_mega_takes_the_checkpoints_mxfp4_activations():
    """M3.1's experts get the text_config, so the declared activation dtype
    comes from the root config: Mega builds a4w4."""
    import atom.models.minimax_m3.model as m3

    root = _m31_vl_config()
    layer_config = m3._get_text_config(root)
    assert not hasattr(layer_config, "quantization_config")

    a_quant_dtype = moe_mod.declared_input_quant_dtype(layer_config, None)
    checkpoint = moe_mod.declared_input_quant_dtype(layer_config, root)

    # the other MoE methods keep the layer config's (none): M3.1 on Triton stays a16w4
    assert a_quant_dtype is None
    assert checkpoint == "fp4"
    moe = SimpleNamespace(
        a_quant_dtype=a_quant_dtype, checkpoint_a_quant_dtype=checkpoint
    )
    assert moe_mod.MegaMxfp4MoEMethod.mega_quant(moe) == "a4w4"


def test_a_layer_without_a_config_declares_no_activation_quant():
    assert moe_mod.declared_input_quant_dtype(None, _m31_vl_config()) is None


def test_m31_mega_builds_a4w4_and_no_mori_kernel(monkeypatch):
    """M3.1's experts run on MegaFusedExperts at a4w4, and no MoRI
    prepare/finalize kernel is built (there is no small-step fallback)."""
    rows = 4
    experts = _m31_experts(monkeypatch)
    state = _mega_method(
        monkeypatch,
        _mega_layer(
            activation=experts.activation,
            swiglu_limit=experts.swiglu_limit,
            mega_combine_wire=experts.mega_combine_wire,
        ),
        a_quant_dtype="fp4",
    )
    x = torch.zeros(rows, 16, dtype=torch.bfloat16)
    state.method.apply(state.layer, x, torch.ones(rows, 4), torch.zeros(rows, 4))

    assert state.mega == [rows]
    assert state.prepared == 0
    assert isinstance(state.method.fused_experts, state.mega_module.MegaFusedExperts)
    assert state.method.fused_experts._quant == "a4w4"


@pytest.mark.parametrize(
    ("a_quant_dtype", "quant"),
    # None / "": no declared activation quantization keeps a8w4 (DeepSeek-V4).
    [
        ("fp4", "a4w4"),
        ("uint8", "a4w4"),
        ("fp8_e4m3", "a8w4"),
        (None, "a8w4"),
        ("", "a8w4"),
    ],
)
def test_mega_quant_follows_the_declared_activation_quant(
    monkeypatch, a_quant_dtype, quant
):
    state = _mega_method(monkeypatch, _mega_layer(), a_quant_dtype)

    assert state.method.fused_experts._quant == quant
    assert moe_mod.MegaMxfp4MoEMethod.mega_quant(state.method.moe) == quant


@pytest.mark.parametrize(
    ("a_quant_dtype", "override", "quant"),
    [
        ("fp4", "a8w4", "a8w4"),
        ("fp8_e4m3", "a4w4", "a4w4"),
        ("fp4", "auto", "a4w4"),
    ],
)
def test_an_explicit_mega_moe_quant_overrides_the_checkpoint(
    monkeypatch, a_quant_dtype, override, quant
):
    """ATOM_MEGA_MOE_QUANT a8w4 / a4w4 wins over the declared activation quant;
    auto keeps the checkpoint's answer (ROCm/ATOM#4177 with this PR)."""
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", override)
    state = _mega_method(monkeypatch, _mega_layer(), a_quant_dtype)

    assert state.method.fused_experts._quant == quant
    assert moe_mod.MegaMxfp4MoEMethod.mega_quant(state.method.moe) == quant
