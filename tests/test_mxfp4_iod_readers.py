# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU coverage of the FlyDSL weight loader and readers of its shuffled bytes."""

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
        ("mono_tp4", False),
        ("mono_tp8_draft", False),
        ("mono_off", True),
        ("ep4", True),
        ("server", False),
        ("daemon", False),
    ],
)
def test_flydsl_weight_pairs(modules, monkeypatch, reader, allowed):
    moe = modules.moe
    layer = _experts(moe)
    method = layer.quant_method
    method.use_triton = method.use_triton_decode = reader == "decode"
    model = (
        "deepseek_v41_text" if reader.startswith("mono") or reader == "ep4" else "other"
    )
    config = SimpleNamespace(
        eplb_enable=reader == "eplb",
        enable_expert_parallel=reader == "ep4",
        tensor_parallel_size=8 if reader == "mono_tp8_draft" else 4,
        hf_config=SimpleNamespace(
            model_type="deepseek_v41_dspark" if reader == "mono_tp8_draft" else model
        ),
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0" if reader == "mono_off" else "1")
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


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_readers_reject_placed_weights(modules, monkeypatch, stage):
    layer = _experts(modules.moe)
    layer.w13_weight.is_shuffled = True
    weight = getattr(layer, stage)
    monkeypatch.setattr(modules.iod, "is_placed", lambda t: t is weight)
    planes = modules.load("atom.models.deepseek_v41.mono.gfx1250.weights.planes")
    with pytest.raises(planes.MonoUnsupported, match="IOD-placed"):
        planes.routed_experts(layer)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        layer.quant_method._triton_views_of_flydsl_weights(layer)

    export = modules.load("atom.model_loader.weight_cache.export")
    eplb = modules.load("atom.model_ops.eplb")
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
