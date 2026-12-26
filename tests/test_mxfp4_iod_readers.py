# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage of the FlyDSL weight loader and readers of its shuffled bytes."""

import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            moe=load("atom.model_ops.moe"),
            iod=load("atom.model_ops.iod_placement"),
            load=load,
        )


def _experts(moe):
    method = object.__new__(moe.Mxfp4MoEMethod)
    method.use_triton = method.use_triton_ep = method.use_triton_decode = False
    method.is_gfx1250 = method.is_guinterleave = True
    method.hidden_pad = method.intermediate_pad = 0
    method.num_experts = 2
    layer = torch.nn.Module()
    layer.quant_method = method
    layer.has_inplace_expert_reader = False
    layer.global_num_experts = 2
    layer.num_fused_shared_experts = 0
    layer.w13_bias = None
    for name, rows in (("w13_weight", 64), ("w2_weight", 32)):
        for suffix, width in (("", 16), ("_scale", 1)):
            value = torch.zeros(2, rows, width, dtype=torch.uint8)
            setattr(
                layer, name + suffix, torch.nn.Parameter(value, requires_grad=False)
            )
    return layer


@pytest.mark.parametrize(
    "reader,allowed",
    [
        ("grouped", True),
        ("decode", False),
        ("eplb", False),
        ("inplace", False),
        ("rapidserve", False),
        ("server", False),
        ("daemon", False),
    ],
)
def test_flydsl_weight_pairs(modules, monkeypatch, reader, allowed):
    moe = modules.moe
    layer = _experts(moe)
    method = layer.quant_method
    method.use_triton = method.use_triton_decode = reader == "decode"
    layer.has_inplace_expert_reader = reader == "inplace"
    config = SimpleNamespace(
        eplb_enable=reader == "eplb",
        enable_rapidserve=reader == "rapidserve",
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    monkeypatch.setenv("ATOM_PRELOAD", "1" if reader == "server" else "0")
    if reader == "daemon":
        # The daemon CLI may start without the server's environment.
        monkeypatch.setenv("MASTER_ADDR", "localhost")
        monkeypatch.setenv("MASTER_PORT", "1234")
        modules.load("atom.process_env").setup_weight_cache_rank_process(
            master_addr="localhost", master_port="1234"
        )
    returned = {}

    def shuffle(w, scale, experts, *, is_guinterleave, gate_up, allow_relayout):
        name = "w13_weight" if gate_up else "w2_weight"
        if not gate_up:
            # Release the old W13 before allocating W2, not after both calls.
            assert layer.w13_weight.data_ptr() == returned["w13_weight"].data_ptr()
            assert (
                layer.w13_weight_scale.data_ptr()
                == returned["w13_weight_scale"].data_ptr()
            )
        assert name not in returned
        assert w is getattr(layer, name)
        assert scale.data_ptr() == getattr(layer, name + "_scale").data_ptr()
        assert allow_relayout is allowed
        assert experts == 2 and is_guinterleave
        returned[name] = w.detach().clone()
        returned[name + "_scale"] = scale.detach().clone()
        return returned[name], returned[name + "_scale"]

    monkeypatch.setattr(moe, "moe_shuffle_weight_scale", shuffle)
    method._process_weight_layout_after_loading(layer)
    assert len(returned) == 4
    for name, tensor in returned.items():
        assert getattr(layer, name).data_ptr() == tensor.data_ptr()


def test_aiter_without_iod_locality(modules, monkeypatch):
    # The ATOM image's own AITER may predate the module; ATOM still has to
    # import there, and shuffle a pair as the two calls did.
    old_shuffle = SimpleNamespace(
        moe_shuffle_weight=Mock(return_value="weight"),
        moe_shuffle_scale=Mock(return_value="scale"),
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", old_shuffle)
    name = "aiter.ops.flydsl.iod_locality"
    monkeypatch.setitem(sys.modules, name, None)
    old = runpy.run_path(modules.iod.__file__)
    assert old["is_placed"](torch.zeros(1)) is False
    assert old["moe_shuffle_weight_scale"](
        "w", "s", 2, is_guinterleave=True, gate_up=True, allow_relayout=True
    ) == ("weight", "scale")
    old_shuffle.moe_shuffle_weight.assert_called_once_with(
        "w", experts_cnt=2, is_guinterleave=True, gate_up=True
    )
    old_shuffle.moe_shuffle_scale.assert_called_once_with(
        "s", 2, is_guinterleave=True, gate_up=True
    )

    # A dependency missing inside a newer AITER is an error, not an old AITER.
    broken = ModuleType(name)
    broken.__getattr__ = Mock(side_effect=ModuleNotFoundError("flydsl", name="flydsl"))
    monkeypatch.setitem(sys.modules, name, broken)
    with pytest.raises(ModuleNotFoundError, match="flydsl"):
        runpy.run_path(modules.iod.__file__)


@pytest.mark.parametrize(
    "enabled,refusal,sglang,expected",
    [
        (True, None, False, True),
        (True, "DSpark ragged verify", False, False),
        (False, None, False, False),
        (False, None, True, True),
    ],
)
def test_v41_expert_readers(modules, monkeypatch, enabled, refusal, sglang, expected):
    v41 = modules.load("atom.models.deepseek_v41.moe")
    mono = modules.load("atom.models.deepseek_v41.mono.gfx1250")
    target = SimpleNamespace(load_dummy=False)
    calls = []
    monkeypatch.setattr(v41, "get_current_atom_config", lambda: target)
    monkeypatch.setattr(v41, "is_sglang", lambda: sglang)
    monkeypatch.setattr(mono, "enabled", lambda: enabled)
    monkeypatch.setattr(mono.envs, "ATOM_ENGRAM_UVA", True)
    monkeypatch.setattr(mono.envs, "ATOM_ENGRAM_OVERLAP", True)
    monkeypatch.setattr(
        mono, "config_refusal", lambda cfg, dims: calls.append((cfg, dims)) or refusal
    )
    experts = [_experts(modules.moe) for _ in range(2)]
    v41.mark_inplace_expert_readers(
        [SimpleNamespace(ffn=SimpleNamespace(experts=e)) for e in experts]
    )
    assert all(e.has_inplace_expert_reader is expected for e in experts)
    assert calls == ([(target, mono.Dims)] if enabled and not sglang else [])


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_readers_reject_placed_weights(modules, monkeypatch, stage):
    layer = _experts(modules.moe)
    layer.w13_weight.is_shuffled = True
    weight = getattr(layer, stage)
    planes = modules.load("atom.models.deepseek_v41.mono.gfx1250.weights.planes")
    eplb = modules.load("atom.model_ops.eplb")
    for module in (modules.iod, modules.moe, planes, eplb):
        monkeypatch.setattr(module, "is_placed", lambda t: t is weight)
    with pytest.raises(planes.MonoUnsupported, match="IOD-placed"):
        planes.routed_experts(layer)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        layer.quant_method._triton_views_of_flydsl_weights(layer)

    export = modules.load("atom.model_loader.weight_cache.export")
    ipc = modules.load("atom.model_engine.ipc_utils")
    exported = []
    monkeypatch.setattr(ipc, "_export_tensor", exported.append)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        ipc.export_model_weight_handles(layer)
    assert all(t is not weight for t in exported)
    # Reach the CUDA-only guards without allocating device storage.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is weight))
    with pytest.raises(RuntimeError, match="IOD-placed"):
        export._Exporter().tensor(weight)
    # A daemon loading a new checkpoint reuses a previously accepted plan;
    # reject the new bytes before even mapping the destination.
    meta = {"shape": weight.shape, "dtype": weight.dtype}
    plan = {"": {"delete": [], "params": {stage: meta}}}
    with pytest.raises(RuntimeError, match="IOD-placed"):
        export.refill(layer, plan, lambda _: pytest.fail("mapped a placed weight"))
    with pytest.raises(RuntimeError, match="IOD-placed"):
        eplb.EPLBManager.expert_weight_views(layer, 2)


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_sglang_refuses_before_copy(modules, monkeypatch, stage):
    # Compaction does not use the SGLang scheduler or its forward context.
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.forward_context",
        SimpleNamespace(get_req_to_token_pool=None, get_token_to_kv_pool=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.forward_batch_info",
        SimpleNamespace(ForwardMode=None),
    )
    bridge = modules.load("atom.plugin.sglang.deepseek_v41_bridge")
    layer = _experts(modules.moe)
    before = [p.data_ptr() for p in layer.parameters()]
    monkeypatch.setattr(modules.iod, "is_placed", lambda t: t is getattr(layer, stage))
    monkeypatch.setattr(torch.cuda, "memory_stats", dict)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        bridge.compact_v41_moe_buffers(layer)
    assert [p.data_ptr() for p in layer.parameters()] == before
