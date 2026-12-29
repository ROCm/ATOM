# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage of the FlyDSL weight loader and readers of its shuffled bytes."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            moe=load("atom.model_ops.moe"),
            iod=load("aiter.ops.flydsl.iod_locality"),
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
    layer.expert_layout = SimpleNamespace(routed_physical_per_rank=2)
    layer.num_fused_shared_experts = 0
    layer.w13_bias = None
    for name, rows in (("w13_weight", 64), ("w2_weight", 32)):
        for suffix, width in (("", 16), ("_scale", 1)):
            v = torch.zeros(2, rows, width, dtype=torch.uint8)
            setattr(layer, name + suffix, torch.nn.Parameter(v, requires_grad=False))
    return layer


_READERS = (
    ("grouped", True),
    ("gfx950", False),
    ("decode", False),
    ("eplb", True),
    ("inplace", False),
    ("rapidserve", False),
    ("server", False),
    ("daemon", False),
)


@pytest.mark.parametrize("reader,allowed", _READERS)
def test_flydsl_weight_pairs(modules, monkeypatch, reader, allowed):
    moe, layer = modules.moe, _experts(modules.moe)
    method = layer.quant_method
    method.use_triton = method.use_triton_decode = reader == "decode"
    method.is_gfx1250 = reader != "gfx950"
    layer.has_inplace_expert_reader = reader == "inplace"
    cfg = SimpleNamespace(
        eplb_enable=reader == "eplb", enable_rapidserve=reader == "rapidserve"
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: cfg)
    monkeypatch.setenv("ATOM_PRELOAD", "1" if reader == "server" else "0")
    if reader == "daemon":
        monkeypatch.setenv("MASTER_ADDR", "localhost")
        monkeypatch.setenv("MASTER_PORT", "1234")
        modules.load("atom.process_env").setup_weight_cache_rank_process(
            master_addr="localhost", master_port="1234"
        )
    returned = {}

    def shuffle(w, scale, experts, *, is_guinterleave, gate_up, allow_relayout):
        name = "w13_weight" if gate_up else "w2_weight"
        if not gate_up:
            for k in ("w13_weight", "w13_weight_scale"):
                assert getattr(layer, k).data_ptr() == returned[k].data_ptr()
        assert name not in returned and w is getattr(layer, name)
        assert scale.data_ptr() == getattr(layer, name + "_scale").data_ptr()
        assert allow_relayout is allowed and experts == 2 and is_guinterleave
        returned[name] = w.detach().clone()
        returned[name + "_scale"] = scale.detach().clone()
        return returned[name], returned[name + "_scale"]

    monkeypatch.setattr(moe, "moe_shuffle_weight_scale", shuffle)
    method._process_weight_layout_after_loading(layer)
    assert len(returned) == 4
    assert all(
        getattr(layer, k).data_ptr() == v.data_ptr() for k, v in returned.items()
    )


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
    target, calls, set_ = (
        SimpleNamespace(tensor_parallel_size=4, load_dummy=False),
        [],
        monkeypatch.setattr,
    )
    set_(v41, "get_current_atom_config", lambda: target)
    set_(v41, "is_sglang", lambda: sglang)
    set_(mono, "enabled", lambda: enabled)
    set_(mono.envs, "ATOM_ENGRAM_UVA", True)
    set_(mono.envs, "ATOM_ENGRAM_OVERLAP", True)
    set_(mono, "config_refusal", lambda c, d: calls.append((c, d)) or refusal)
    experts = [_experts(modules.moe) for _ in range(2)]
    v41.mark_inplace_expert_readers(
        [SimpleNamespace(ffn=SimpleNamespace(experts=e)) for e in experts]
    )
    assert all(e.has_inplace_expert_reader is expected for e in experts)
    assert calls == ([(target, mono.Dims)] if enabled and not sglang else [])


@pytest.mark.parametrize("sglang", [False, True])
def test_tp1_does_not_import_the_single_launch_abi(modules, monkeypatch, sglang):
    v41 = modules.load("atom.models.deepseek_v41.moe")
    mono = modules.load("atom.models.deepseek_v41.mono")
    monkeypatch.delattr(mono, "gfx1250", raising=False)
    monkeypatch.setitem(sys.modules, f"{mono.__name__}.gfx1250", None)
    monkeypatch.setattr(v41, "is_sglang", lambda: sglang)
    cfg = SimpleNamespace(tensor_parallel_size=1)
    monkeypatch.setattr(v41, "get_current_atom_config", lambda: cfg)
    ex = _experts(modules.moe)
    v41.mark_inplace_expert_readers([SimpleNamespace(ffn=SimpleNamespace(experts=ex))])
    assert ex.has_inplace_expert_reader is sglang


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_readers_reject_placed_weights(modules, monkeypatch, stage):
    layer = _experts(modules.moe)
    layer.w13_weight.is_shuffled = True
    weight, set_ = getattr(layer, stage), monkeypatch.setattr
    planes = modules.load("atom.models.deepseek_v41.mono.gfx1250.weights.planes")
    slots = modules.load("atom.model_ops.iod_placement")
    for mod in (modules.iod, modules.moe, planes, slots):
        set_(mod, "is_placed", lambda t: t.data_ptr() == weight.data_ptr())
    set_(slots, "read_experts", lambda *a: None)
    with pytest.raises(planes.MonoUnsupported, match="IOD-placed"):
        planes.routed_experts(layer)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        layer.quant_method._triton_views_of_flydsl_weights(layer)
    export = modules.load("atom.model_loader.weight_cache.export")
    ipc, exported = modules.load("atom.model_engine.ipc_utils"), []
    set_(ipc, "_export_tensor", exported.append)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        ipc.export_model_weight_handles(layer)
    assert all(t.data_ptr() != weight.data_ptr() for t in exported)
    set_(torch.Tensor, "is_cuda", property(lambda t: t is weight))
    with pytest.raises(RuntimeError, match="IOD-placed"):
        export._Exporter().tensor(weight)
    meta = {"shape": weight.shape, "dtype": weight.dtype}
    plan = {"": {"delete": [], "params": {stage: meta}}}
    with pytest.raises(RuntimeError, match="IOD-placed"):
        export.refill(layer, plan, lambda _: pytest.fail("mapped a placed weight"))
    layer.local_num_experts = 2
    layer.expert_layout = SimpleNamespace(routed_physical_per_rank=1)
    placed = layer.quant_method.get_eplb_weight_views(layer)
    assert isinstance(placed, slots.IodExpertSlots) and placed[0].shape[0] == 1
    assert [pair[2] for pair in placed.pairs] == [weight]


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_sglang_refuses_before_copy(modules, monkeypatch, stage):
    p = "sglang.srt.model_executor."
    monkeypatch.setitem(
        sys.modules,
        p + "forward_context",
        SimpleNamespace(get_req_to_token_pool=None, get_token_to_kv_pool=None),
    )
    monkeypatch.setitem(
        sys.modules, p + "forward_batch_info", SimpleNamespace(ForwardMode=None)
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
