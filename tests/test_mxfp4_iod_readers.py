# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage of the FlyDSL weight loader and readers of its shuffled bytes."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        moe, iod = load("atom.model_ops.moe"), load("aiter.ops.flydsl.iod_locality")
        yield NS(moe=moe, iod=iod, load=load)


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
    layer.expert_layout = NS(routed_physical_per_rank=2)
    layer.num_fused_shared_experts = 0
    layer.w13_bias = None
    for name, rows in (("w13_weight", 64), ("w2_weight", 32)):
        for suffix, width in (("", 16), ("_scale", 1)):
            v = torch.zeros(2, rows, width, dtype=torch.uint8)
            setattr(layer, name + suffix, torch.nn.Parameter(v, requires_grad=False))
    return layer


_ALLOW = ("grouped", "eplb")
_DENY = ("gfx950", "decode", "inplace", "rapidserve", "server", "daemon")
_READERS = [(r, True) for r in _ALLOW] + [(r, False) for r in _DENY]


@pytest.mark.parametrize("reader,allowed", _READERS)
def test_flydsl_weight_pairs(modules, monkeypatch, reader, allowed):
    moe, layer = modules.moe, _experts(modules.moe)
    method = layer.quant_method
    method.use_triton = method.use_triton_decode = reader == "decode"
    method.is_gfx1250 = reader != "gfx950"
    layer.has_inplace_expert_reader = reader == "inplace"
    cfg = NS(eplb_enable=reader == "eplb", enable_rapidserve=reader == "rapidserve")
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: cfg)
    monkeypatch.setenv("ATOM_PRELOAD", "1" if reader == "server" else "0")
    if reader == "daemon":
        monkeypatch.setenv("MASTER_ADDR", "localhost")
        monkeypatch.setenv("MASTER_PORT", "1234")
        modules.load("atom.process_env").setup_weight_cache_rank_process(
            master_addr="localhost", master_port="1234"
        )
    out = {}

    def shuffle(w, scale, experts, *, is_guinterleave, gate_up, allow_relayout):
        name = "w13_weight" if gate_up else "w2_weight"
        if not gate_up:
            for k in ("w13_weight", "w13_weight_scale"):
                assert getattr(layer, k).data_ptr() == out[k].data_ptr()
        assert name not in out and w is getattr(layer, name)
        assert scale.data_ptr() == getattr(layer, name + "_scale").data_ptr()
        assert allow_relayout is allowed and experts == 2 and is_guinterleave
        out[name] = w.detach().clone()
        out[name + "_scale"] = scale.detach().clone()
        return out[name], out[name + "_scale"]

    monkeypatch.setattr(moe, "moe_shuffle_weight_scale", shuffle)
    method._process_weight_layout_after_loading(layer)
    assert len(out) == 4
    assert all(getattr(layer, k).data_ptr() == v.data_ptr() for k, v in out.items())


@pytest.mark.parametrize(
    "enabled,refusal,expected",
    [(True, None, True), (True, "DSpark ragged verify", False), (False, None, False)],
)
def test_v41_expert_readers(modules, monkeypatch, enabled, refusal, expected):
    v41 = modules.load("atom.models.deepseek_v41.moe")
    mono = modules.load("atom.models.deepseek_v41.mono.gfx1250")
    target = NS(tensor_parallel_size=4, load_dummy=False)
    calls, set_ = [], monkeypatch.setattr
    set_(v41, "get_current_atom_config", lambda: target)
    set_(mono, "enabled", lambda: enabled)
    set_(mono.envs, "ATOM_ENGRAM_UVA", True)
    set_(mono.envs, "ATOM_ENGRAM_OVERLAP", True)
    set_(mono, "config_refusal", lambda c, d: calls.append((c, d)) or refusal)
    experts = [_experts(modules.moe) for _ in range(2)]
    v41.mark_inplace_expert_readers([NS(ffn=NS(experts=e)) for e in experts])
    assert all(e.has_inplace_expert_reader is expected for e in experts)
    assert calls == ([(target, mono.Dims)] if enabled else [])


def test_tp1_does_not_import_the_single_launch_abi(modules, monkeypatch):
    v41 = modules.load("atom.models.deepseek_v41.moe")
    mono = modules.load("atom.models.deepseek_v41.mono")
    monkeypatch.delattr(mono, "gfx1250", raising=False)
    monkeypatch.setitem(sys.modules, f"{mono.__name__}.gfx1250", None)
    monkeypatch.setattr(
        v41, "get_current_atom_config", lambda: NS(tensor_parallel_size=1)
    )
    ex = _experts(modules.moe)
    v41.mark_inplace_expert_readers([NS(ffn=NS(experts=ex))])
    assert not ex.has_inplace_expert_reader


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_readers_reject_placed_weights(modules, monkeypatch, stage):
    layer = _experts(modules.moe)
    layer.w13_weight.is_shuffled = True
    weight, set_ = getattr(layer, stage), monkeypatch.setattr
    planes = modules.load("atom.models.deepseek_v41.mono.gfx1250.weights.planes")
    slots = modules.load("atom.model_ops.iod_placement")
    ipc, exported = modules.load("atom.model_engine.ipc_utils"), []
    for mod in (modules.iod, modules.moe, planes, slots, ipc):
        set_(mod, "is_placed", lambda t: t.data_ptr() == weight.data_ptr())
    set_(slots, "read_experts", lambda *a: None)
    with pytest.raises(planes.MonoUnsupported, match="IOD-placed"):
        planes.routed_experts(layer)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        layer.quant_method._triton_views_of_flydsl_weights(layer)
    export = modules.load("atom.model_loader.weight_cache.export")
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
    layer.expert_layout = NS(routed_physical_per_rank=1)
    placed = layer.quant_method.get_eplb_weight_views(layer)
    assert isinstance(placed, slots.IodExpertSlots) and placed[0].shape[0] == 1
    assert [pair[2] for pair in placed.pairs] == [weight]


@pytest.mark.parametrize("stage", ["w13_weight", "w2_weight"])
def test_sglang_refuses_before_copy(modules, monkeypatch, stage):
    load, set_, Mod = modules.load, monkeypatch.setattr, torch.nn.Module
    fc = NS(get_req_to_token_pool=None, get_token_to_kv_pool=None)
    fb = NS(ForwardMode=None, ForwardBatch=None, PPProxyTensors=None)
    dc = NS(parse_dspark_draft_config=lambda **_: NS(mask_token_id=1))
    lc = NS(LoadConfig=NS(_atom_online_quant_patch=True))
    for mod, ns in (
        ("model_executor.forward_context", fc),
        ("model_executor.forward_batch_info", fb),
        ("model_executor.runner_utils.capture_mode", NS(get_is_capture_mode=None)),
        ("configs.load_config", lc),
        ("layers.logits_processor", NS(LogitsProcessorOutput=None)),
        ("layers.quantization.base_config", NS(QuantizationConfig=object)),
        ("models.dspark", NS(BaseDSparkMarkovHead=Mod)),
        ("speculative.dspark_components.dspark_config", dc),
    ):
        monkeypatch.setitem(sys.modules, "sglang.srt." + mod, ns)
    bridge = load("atom.plugin.sglang.deepseek_v41_bridge")
    layer = _experts(modules.moe)
    before = [p.data_ptr() for p in layer.parameters()]
    set_(modules.iod, "is_placed", lambda t: t is getattr(layer, stage))
    set_(torch.cuda, "memory_stats", dict)
    set_(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(RuntimeError, match="IOD-placed"):
        bridge.compact_v41_moe_buffers(layer)
    assert [p.data_ptr() for p in layer.parameters()] == before
    model = Mod()
    model.experts, model.other = layer, torch.nn.Linear(2, 2)
    model.layers, model.replay = (), False
    arch = load("atom.plugin.sglang.runtime.model_arch")
    set_(arch, "install_v41_chunk_decoder_gate", lambda: None)
    set_(arch, "install_v41_decoder_floor_gate", lambda: None)
    arch._install_deepseek_v41_adapters(model)
    assert layer.has_inplace_expert_reader
    assert not hasattr(model.other, "has_inplace_expert_reader")
    dw = load("atom.plugin.sglang.models.deepseek_v41_dspark_wrapper")
    draft, dm, k = _experts(modules.moe), Mod(), dw.V41_DSPARK_DRAFT_TOKENS
    dm.block_size, stages = k, [Mod() for _ in range(dw.V41_DSPARK_STAGES)]
    for i, st in enumerate(stages):
        st.attn = NS(spec=NS(layer_id=i))
    stages[0].experts, stages[-1].markov_head = draft, Mod()
    stages[-1].markov_head.vocab_size, stages[-1].markov_head.rank = 8, 2
    dm.mtp = torch.nn.ModuleList(stages)
    hf = NS(
        model_type=dw.V41_DSPARK_DRAFT_MODEL_TYPE,
        architectures=[dw.V41_DSPARK_DRAFT_ARCH],
    )
    hf.dspark_target_layer_ids, hf.dspark_noise_token_id = (), 1
    hf.hidden_size = hf.vocab_size = 4
    hf.dspark_n_routed_experts = hf.dspark_num_experts_per_tok = 4
    spec = NS(num_speculative_tokens=k, draft_model_hf_config=hf)
    set_(dw, "_speculative_algorithm", lambda: dw.V41_DSPARK_ALGORITHM)
    set_(dw, "v41_dspark_capability_error", lambda c: None)
    set_(dw, "is_v41_dspark_atom_config", lambda c: True)
    cfg_mod = load("atom.config")
    set_(cfg_mod, "get_current_atom_config", lambda: NS(speculative_config=spec))
    set_(load("atom.models.deepseek_v41.dspark"), "DeepseekV41DSpark", lambda c: dm)
    dw.DeepseekV4ForCausalLMDSpark(NS(model_type="deepseek_v41"))
    assert draft.has_inplace_expert_reader
