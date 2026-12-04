# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import

moe_mod = gpu_stack_import("atom.model_ops.moe")


def test_mega_method_is_mxfp4_specialization():
    assert issubclass(moe_mod.MegaMxfp4MoEMethod, moe_mod.Mxfp4MoEMethod)


@pytest.mark.parametrize("sp", [False, True])
@pytest.mark.parametrize("backend_name", ["standard", "mega"])
def test_mxfp4_method_selection(monkeypatch, backend_name, sp):
    standard_method = object()
    mega_method = object()
    config = SimpleNamespace(moe_backend=backend_name)
    monkeypatch.setattr(moe_mod, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(moe_mod, "sp_is_enabled", lambda: sp)
    monkeypatch.setattr(moe_mod, "Mxfp4MoEMethod", lambda *_args: standard_method)
    monkeypatch.setattr(moe_mod, "MegaMxfp4MoEMethod", lambda *_args: mega_method)

    selected = moe_mod._make_mxfp4_moe_method(object(), object())

    # Under SP, `mega` is SP MegaMoE over the standard method's weights.
    use_mega = backend_name == "mega" and not sp
    assert selected is (mega_method if use_mega else standard_method)
    if sp:
        # Nor does it hold the layer to the EP backend's requirements.
        moe_mod.FusedMoE._validate_moe_backend(SimpleNamespace(quant_method=selected))


def _raw_mega_layer():
    experts = 2
    return SimpleNamespace(
        local_num_experts=experts,
        w13_weight=SimpleNamespace(
            data=torch.zeros((experts, 64, 64), dtype=torch.uint8)
        ),
        w13_weight_scale=SimpleNamespace(
            data=torch.zeros((experts, 64, 5), dtype=torch.uint8)
        ),
        w2_weight=SimpleNamespace(
            data=torch.zeros((experts, 32, 64), dtype=torch.uint8)
        ),
        w2_weight_scale=SimpleNamespace(
            data=torch.zeros((experts, 32, 5), dtype=torch.uint8)
        ),
    )


def test_mega_weight_build_keeps_the_ordinary_allocation_path(monkeypatch):
    import aiter.ops.shuffle as shuffle_mod

    import atom.model_ops.fused_moe.flydsl_mega_experts as mega

    calls = []

    def fake_shuffle(src, *_args, out=None, **_kwargs):
        calls.append(out)
        return src.clone()

    monkeypatch.setattr(mega.envs, "ATOM_ENABLE_MOONEP", False)
    monkeypatch.setattr(shuffle_mod, "shuffle_weight_a16w4", fake_shuffle)
    monkeypatch.setattr(shuffle_mod, "shuffle_scale_a16w4", fake_shuffle)
    layer = _raw_mega_layer()

    mega.build_mega_weights(layer)

    assert calls == [None, None, None, None]
    assert not hasattr(layer, "_moonep_weight_pool")


def _stub_ep_group(monkeypatch, ep):
    # Stand-in module: aiter.dist does not import in every test environment.
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(get_ep_group=lambda: ep),
    )


def test_moonep_weight_build_shuffles_directly_into_symmetric_home(monkeypatch):
    import aiter.ops.shuffle as shuffle_mod

    import atom.model_ops.fused_moe.flydsl_mega_experts as mega

    class FakePool:
        def __init__(self, *, experts_per_rank, prefetch_slots, parts, **_kwargs):
            self.home = [
                torch.empty((experts_per_rank, *shape), dtype=dtype)
                for shape, dtype in parts
            ]
            self.prefetch_slots = prefetch_slots
            self.finished = False

        def finish_home(self):
            self.finished = True

    outputs = []

    def fake_shuffle(src, *_args, out=None, **_kwargs):
        assert out is not None
        outputs.append(out)
        out.zero_()
        return out

    manager = SimpleNamespace(rank=0, world_size=4)
    ep = SimpleNamespace(device_communicator=SimpleNamespace(all2all_manager=manager))
    monkeypatch.setattr(mega.envs, "ATOM_ENABLE_MOONEP", True)
    monkeypatch.setattr(mega.envs, "MOONEP_PREFETCH_SLOTS", 3)
    monkeypatch.setattr(
        mega, "get_current_atom_config", lambda: SimpleNamespace(eplb_enable=False)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    _stub_ep_group(monkeypatch, ep)
    fake_weights = ModuleType("aiter.ops.flydsl.kernels.moonep_weights")
    fake_weights.MoonEPWeightPool = FakePool
    monkeypatch.setitem(sys.modules, fake_weights.__name__, fake_weights)
    monkeypatch.setattr(shuffle_mod, "shuffle_weight_a16w4", fake_shuffle)
    monkeypatch.setattr(shuffle_mod, "shuffle_scale_a16w4", fake_shuffle)
    layer = _raw_mega_layer()

    mega.build_mega_weights(layer)

    pool = layer._moonep_weight_pool
    assert pool.finished
    assert [tensor.data_ptr() for tensor in outputs] == [
        tensor.data_ptr() for tensor in pool.home
    ]
    assert layer._mega_w1.data_ptr() == pool.home[0].data_ptr()
    assert layer._mega_w1_scale.data_ptr() == pool.home[1].data_ptr()
    assert layer._mega_w2.data_ptr() == pool.home[2].data_ptr()
    assert layer._mega_w2_scale.data_ptr() == pool.home[3].data_ptr()


def test_moonep_home_rows_take_the_real_padded_scale_shuffle(monkeypatch):
    """Real aiter shuffles: the 5-column scales land 8 wide in the pool."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    import atom.model_ops.fused_moe.flydsl_mega_experts as mega

    class FakePool:
        def __init__(self, *, experts_per_rank, prefetch_slots, parts, **_kwargs):
            self.home = [
                torch.empty((experts_per_rank, *shape), dtype=dtype)
                for shape, dtype in parts
            ]

        def finish_home(self):
            pass

    manager = SimpleNamespace(rank=0, world_size=4)
    ep = SimpleNamespace(device_communicator=SimpleNamespace(all2all_manager=manager))
    monkeypatch.setattr(mega.envs, "ATOM_ENABLE_MOONEP", True)
    monkeypatch.setattr(mega.envs, "MOONEP_PREFETCH_SLOTS", 3)
    monkeypatch.setattr(
        mega, "get_current_atom_config", lambda: SimpleNamespace(eplb_enable=False)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    _stub_ep_group(monkeypatch, ep)
    fake_weights = ModuleType("aiter.ops.flydsl.kernels.moonep_weights")
    fake_weights.MoonEPWeightPool = FakePool
    monkeypatch.setitem(sys.modules, fake_weights.__name__, fake_weights)
    layer = _raw_mega_layer()
    gen = torch.Generator().manual_seed(0)
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        data = getattr(layer, name).data
        data.copy_(torch.randint(0, 256, data.shape, generator=gen, dtype=torch.uint8))

    mega.build_mega_weights(layer)

    pool = layer._moonep_weight_pool
    for index, name, shuffled, gate_up in (
        (1, "w13", layer._mega_w1_scale, True),
        (3, "w2", layer._mega_w2_scale, False),
    ):
        raw = getattr(layer, f"{name}_weight_scale").data
        experts, rows, _ = raw.shape
        assert pool.home[index].shape == (experts, rows, 8)
        assert shuffled.data_ptr() == pool.home[index].data_ptr()
        flat = raw.reshape(experts * rows, 5)
        expected = shuffle_scale_a16w4(flat, experts, gate_up)
        assert torch.equal(pool.home[index].reshape(expected.shape), expected)
        # The 3 pad columns are E8M0 1.0, as if the raw scales had carried them.
        padded = torch.nn.functional.pad(flat, (0, 3), value=0x7F)
        assert torch.equal(shuffle_scale_a16w4(padded, experts, gate_up), expected)


def _mxfp4_method(monkeypatch, gfx, fp8_activations):
    """An Mxfp4MoEMethod on `gfx` with ATOM_MOE_GU_ITLV off."""
    monkeypatch.setattr(
        moe_mod, "get_current_atom_config", lambda: SimpleNamespace(eplb_enable=False)
    )
    monkeypatch.setattr(moe_mod, "get_gfx", lambda: gfx)
    monkeypatch.setattr(moe_mod.envs, "is_set", lambda _name: True)
    monkeypatch.setattr(moe_mod.envs, "ATOM_USE_TRITON_MOE", False)
    monkeypatch.setattr(moe_mod.envs, "ATOM_MOE_GU_ITLV", False)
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
        moe_mod, "get_current_atom_config", lambda: SimpleNamespace(moe_backend="mega")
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
    pytest.importorskip(
        "triton", reason="MegaMoE imports its Triton row-zeroing kernel"
    )
    from atom.model_ops.fused_moe import flydsl_mega_experts as mega_module

    captured = {}

    def fake_run(_layer, _hidden, _weights, _ids, **kwargs):
        captured.update(kwargs)
        return "output"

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
