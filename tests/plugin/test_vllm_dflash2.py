# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

EXPECTED_WRAPPER = "atom.plugin.vllm.models.dflash2:DFlash2Qwen3ForCausalLM"


@pytest.fixture(scope="session", autouse=True)
def _load_real_dflash_plugin_stack():
    if torch.cuda.is_available():
        importlib.import_module("atom.plugin.vllm.models.dflash2")
    yield


def _eagle3_target_wrapper(model_wrapper, configured_layers, profile=None):
    atom_model_base = model_wrapper.ATOMModelBase

    class Wrapper:
        _enable_eagle3_target_interface = (
            atom_model_base._enable_eagle3_target_interface
        )
        _resolve_eagle3_aux_hidden_state_layers = (
            atom_model_base._resolve_eagle3_aux_hidden_state_layers
        )

    wrapper = Wrapper()
    wrapper.model_arch = "Qwen3_5ForConditionalGeneration"
    wrapper.model = SimpleNamespace(
        set_aux_hidden_state_layers=lambda layers: None,
        get_eagle3_aux_hidden_state_layers=lambda: (2, 5, 7),
    )
    wrapper.is_dspark = False
    wrapper.atom_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            eagle3_aux_layer_ids=configured_layers,
            dflash2_profile=profile,
        )
    )
    return wrapper


@pytest.mark.parametrize(
    ("configured_layers", "expected"),
    [
        ((), (6, 20, 34, 48, 62)),
        ((3, 17, 60), (3, 17, 60)),
    ],
)
def test_shared_eagle3_target_setup_accepts_profile_defaults(
    configured_layers,
    expected,
):
    with atom_under_stubs() as load:
        model_wrapper = load("atom.plugin.vllm.model_wrapper")
    profile = SimpleNamespace(target_layer_ids=(5, 19, 33, 47, 61))
    wrapper = _eagle3_target_wrapper(model_wrapper, configured_layers, profile)

    wrapper._enable_eagle3_target_interface()

    assert wrapper.get_eagle3_default_aux_hidden_state_layers() == expected


def test_shared_eagle3_target_setup_keeps_ordinary_model_default():
    with atom_under_stubs() as load:
        model_wrapper = load("atom.plugin.vllm.model_wrapper")
    wrapper = _eagle3_target_wrapper(model_wrapper, ())

    wrapper._enable_eagle3_target_interface()

    assert wrapper.get_eagle3_default_aux_hidden_state_layers() == (2, 5, 7)


def test_indexer_registration_uses_preloaded_base_class_and_accepts_subclasses(
    monkeypatch,
):
    with atom_under_stubs() as load:
        model_wrapper = load("atom.plugin.vllm.model_wrapper")

    class DeepseekV32IndexerCache(nn.Module):
        pass

    class DerivedIndexerCache(DeepseekV32IndexerCache):
        pass

    deepseek_module = types.ModuleType("atom.models.deepseek_v2")
    deepseek_module.DeepseekV32IndexerCache = DeepseekV32IndexerCache
    monkeypatch.setitem(sys.modules, "atom.models.deepseek_v2", deepseek_module)

    cache = DerivedIndexerCache()
    cache.prefix = "model.layers.0.self_attn.indexer.k_cache"
    wrapper = model_wrapper.ATOMForCausalLM.__new__(model_wrapper.ATOMForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.model = SimpleNamespace(named_modules=lambda: iter([("cache", cache)]))
    wrapper.atom_config = object()
    static_forward_context = {}
    wrapper.vllm_compilation_config = SimpleNamespace(
        static_forward_context=static_forward_context
    )

    wrapper._register_indexer_caches_with_vllm()

    assert static_forward_context == {cache.prefix: cache}
    assert cache.atom_config is wrapper.atom_config


def _bare_conv(cls, hidden_size=32, block_size=8):
    conv = cls.__new__(cls)
    torch.nn.Module.__init__(conv)
    conv.block_size = block_size
    conv.taps = 2
    conv.group_size = 16
    conv.num_groups = hidden_size // conv.group_size
    conv.base_kernel = torch.nn.Parameter(
        torch.empty(2, 2, hidden_size, dtype=torch.bfloat16),
        requires_grad=False,
    )
    conv.kernel_projection = torch.nn.Linear(
        hidden_size,
        2 * conv.taps * conv.num_groups,
        bias=False,
        dtype=torch.bfloat16,
    )
    return conv


def _tiny_conv(hidden_size=32, block_size=8):
    from atom.plugin.vllm.models.dflash2 import ATOMDFlashGroupedConv

    return _bare_conv(ATOMDFlashGroupedConv, hidden_size, block_size)


def _exact_dflash_configs():
    draft_values = {
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "mask_token_id": 248070,
        "target_layer_ids": [5, 19, 33, 47, 61],
    }
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=17408,
        num_target_layers=64,
        sliding_window=2048,
        max_position_embeddings=262144,
        rope_parameters={"rope_theta": 10000000, "rope_type": "default"},
        attention_bias=False,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        layer_types=["sliding_attention"] * 5,
        dflash_config=draft_values,
    )
    target_text = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=64,
        num_attention_heads=24,
    )
    target = SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        text_config=target_text,
    )
    return draft, target


def _the_targets_stored_profile(monkeypatch, wrapper, draft, target):
    """What the draft finds when vLLM builds it: the target's `Config`
    admission has stored the pair's profile on its speculative config."""
    from atom.spec_decode.dflash2_contract import resolve_dflash2_profile

    profile = resolve_dflash2_profile(draft, target)
    monkeypatch.setattr(
        wrapper,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            speculative_config=SimpleNamespace(dflash2_profile=profile)
        ),
    )
    return profile


def test_plugin_checks_vllms_runtime_against_the_stored_profile_before_model_init(
    monkeypatch,
):
    import atom.plugin.vllm.models.dflash2 as wrapper
    from atom.spec_decode import dflash2_contract

    draft, target = _exact_dflash_configs()
    profile = _the_targets_stored_profile(monkeypatch, wrapper, draft, target)
    seen = []
    real_deployment = dflash2_contract.validate_dflash2_deployment

    def deployment(*args, **kwargs):
        seen.append(args)
        return real_deployment(*args, **kwargs)

    monkeypatch.setattr(wrapper, "validate_dflash2_deployment", deployment)
    monkeypatch.setattr(
        dflash2_contract,
        "resolve_dflash2_profile",
        lambda *args: pytest.fail("the draft resolves the profile again"),
    )
    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3ForCausalLM,
        "__init__",
        lambda self, **kwargs: nn.Module.__init__(self),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=target, dtype=torch.bfloat16),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7,
            kv_cache_dtype=None,
            draft_model_config=SimpleNamespace(
                hf_config=draft,
                multimodal_config=None,
            ),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
            enable_dbo=False,
        ),
        kv_transfer_config=None,
    )
    model = wrapper.DFlash2Qwen3ForCausalLM(vllm_config=config)
    assert seen == [(profile, 7)]
    assert model._dflash2_profile is profile

    config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline parallelism"):
        wrapper.DFlash2Qwen3ForCausalLM(vllm_config=config)


def test_shared_admission_rejects_draft_mrope_and_multimodal():
    from atom.spec_decode.dflash2_contract import validate_dflash2_admission

    draft, target = _exact_dflash_configs()
    for kwargs, expected in (
        ({"draft_uses_mrope": True}, "MRoPE"),
        ({"draft_is_multimodal": True}, "multimodal"),
    ):
        with pytest.raises(ValueError, match=expected):
            validate_dflash2_admission(draft, target, 7, **kwargs)


def _plugin_profile_draft(monkeypatch, profile_id, target_dtype, *, atom_config=None):
    """Build the plugin's draft for a registered profile on a TP4 host whose
    resolved dtype is ``target_dtype``; returns the vLLM config and the
    upstream ``__init__`` calls. By default the target's `Config` admitted the
    profile; ``atom_config`` is instead what `get_current_atom_config` gives
    (a target ATOM did not build)."""
    import atom.plugin.vllm.models.dflash2 as wrapper
    from tests.dflash2_profile_fixtures import dflash2_profile_configs

    draft, target = dflash2_profile_configs(profile_id)
    if atom_config is None:
        _the_targets_stored_profile(monkeypatch, wrapper, draft, target)
    else:
        monkeypatch.setattr(wrapper, "get_current_atom_config", atom_config)
    calls = []
    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3ForCausalLM,
        "__init__",
        lambda self, **kwargs: (nn.Module.__init__(self), calls.append(kwargs))[-1],
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=target, dtype=target_dtype),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7,
            kv_cache_dtype=None,
            draft_model_config=SimpleNamespace(
                hf_config=draft,
                multimodal_config=None,
            ),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_dbo=False,
        ),
        kv_transfer_config=None,
    )
    wrapper.DFlash2Qwen3ForCausalLM(vllm_config=config)
    return config, calls


@pytest.mark.parametrize("profile_id", ["minimax_m31_flash", "glm53_flash", "glm53"])
def test_plugin_admits_registered_profiles_and_constructs_upstream_draft(
    monkeypatch, profile_id
):
    config, calls = _plugin_profile_draft(monkeypatch, profile_id, torch.bfloat16)
    assert calls == [{"vllm_config": config, "prefix": ""}]


@pytest.mark.parametrize("atom_config", ["unset", "no_profile"])
def test_plugin_draft_names_the_targets_it_serves_for_a_vllm_native_target(
    monkeypatch, atom_config
):
    """A target ATOM does not build sets no ATOM config (or admits no
    profile): building the draft refuses by name, not by a bare assertion.
    Built through the constructor, so it pins the constructor's use of the
    check."""
    import atom.plugin.vllm.models.dflash2 as wrapper

    def current_atom_config():
        if atom_config == "unset":
            raise AssertionError("Current atom config is not set")
        return SimpleNamespace(speculative_config=None)

    with pytest.raises(
        ValueError, match="Qwen3_5ForConditionalGeneration.*ATOM_DISABLE_VLLM_PLUGIN"
    ) as refusal:
        _plugin_profile_draft(
            monkeypatch,
            "minimax_m31_flash",
            torch.bfloat16,
            atom_config=current_atom_config,
        )
    # Only the targets the plugin can serve are named, each once: Kimi's
    # profile has an MLA draft, which the plugin's Qwen3 GQA decoder cannot
    # build, and several profile identities share an architecture.
    message = str(refusal.value)
    assert "Kimi" not in message
    for architecture in wrapper.PLUGIN_DRAFT_TARGETS:
        assert message.count(architecture) == 1
    assert "Qwen3_5ForConditionalGeneration" in wrapper.PLUGIN_DRAFT_TARGETS


def test_plugin_draft_refuses_a_profile_with_an_mla_draft(monkeypatch):
    """Kimi-K3's draft is MLA (`KimiK3DFlash2`); the plugin builds vLLM's Qwen3
    GQA layer for every admitted profile, so it is refused before that."""
    import atom.plugin.vllm.models.dflash2 as wrapper
    from atom.spec_decode.dflash2_contract import DFLASH2_PROFILES

    (kimi,) = (p for p in DFLASH2_PROFILES if p.profile_id == "kimi_k31_pro")
    assert kimi.is_mla
    monkeypatch.setattr(
        wrapper,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            speculative_config=SimpleNamespace(dflash2_profile=kimi)
        ),
    )
    with pytest.raises(ValueError, match="kimi_k31_pro has an MLA draft") as refusal:
        wrapper.target_dflash2_profile()
    assert "ATOM_DISABLE_VLLM_PLUGIN" in str(refusal.value)


def test_plugin_draft_refuses_glm53_flash_on_a_non_bf16_host(monkeypatch):
    """The draft hands the host's resolved dtype to the profile's dtype rule:
    GLM-5.3-Flash's taps are bf16 only."""
    with pytest.raises(ValueError, match="requires a torch.bfloat16 target"):
        _plugin_profile_draft(monkeypatch, "glm53_flash", torch.float16)


def test_actual_five_layer_wrapper_walk_and_full_state_loading(monkeypatch):
    import atom.models.dflash2.layers as native_dflash2
    import atom.plugin.vllm.models.dflash2 as wrapper

    draft, target = _exact_dflash_configs()
    calls = []

    def light_conv_init(
        self,
        hidden_size,
        taps,
        group_size,
        block_size,
        params_dtype,
        prefix,
        quant_config=None,
    ):
        nn.Module.__init__(self)
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = nn.Linear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            dtype=params_dtype,
        )

    def light_layer_init(self, *args, **kwargs):
        nn.Module.__init__(self)

    monkeypatch.setattr(wrapper.VllmDFlashGroupedConv, "__init__", light_conv_init)
    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3DecoderLayer,
        "__init__",
        light_layer_init,
    )
    monkeypatch.setattr(
        native_dflash2,
        "dflash2_grouped_conv",
        lambda x, delta, base, block_size, group_size: (
            calls.append((base, block_size, group_size)) or x
        ),
    )
    _the_targets_stored_profile(monkeypatch, wrapper, draft, target)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=target),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7,
            kv_cache_dtype=None,
            draft_model_config=SimpleNamespace(
                hf_config=draft,
                multimodal_config=None,
            ),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
            enable_dbo=False,
        ),
        kv_transfer_config=None,
    )
    model = wrapper.ATOMDFlash2Qwen3Model.__new__(wrapper.ATOMDFlash2Qwen3Model)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(
        wrapper.ATOMDFlash2Qwen3DecoderLayer(
            vllm_config,
            config=draft,
            layer_idx=layer,
            prefix=f"model.layers.{layer}",
        )
        for layer in range(5)
    )
    assert len(model.layers) == 5
    convs = [
        conv
        for layer in model.layers
        for conv in (layer.attention_conv, layer.mlp_conv)
    ]
    assert len(convs) == 10
    assert all(isinstance(conv, wrapper.ATOMDFlashGroupedConv) for conv in convs)

    hidden = torch.zeros(8, 5120, dtype=torch.bfloat16)
    for conv in convs:
        prepared, coefficients = conv.prepare(hidden)
        conv.finish(prepared, coefficients)
    assert len(calls) == 20

    def light_causal_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.model = model

    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3ForCausalLM,
        "__init__",
        light_causal_init,
    )
    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3ForCausalLM,
        "forward",
        lambda self, input_ids, positions, inputs_embeds=None: inputs_embeds,
    )
    full_wrapper = wrapper.DFlash2Qwen3ForCausalLM(vllm_config=vllm_config)
    dummy_output = full_wrapper(
        torch.zeros(8, dtype=torch.long),
        torch.arange(8),
        inputs_embeds=hidden,
    )
    assert dummy_output is hidden

    state = full_wrapper.state_dict()
    assert len([name for name in state if name.endswith("base_kernel")]) == 10
    assert (
        len([name for name in state if name.endswith("kernel_projection.weight")]) == 10
    )
    loaded = {
        name: torch.full_like(value, index % 7)
        for index, (name, value) in enumerate(state.items())
    }
    full_wrapper.load_state_dict(loaded)
    assert all(
        torch.equal(full_wrapper.state_dict()[name], value)
        for name, value in loaded.items()
    )


def test_wrapper_conv_preserves_parameters_and_representative_weight_load():
    from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv

    conv = _tiny_conv()
    upstream = _bare_conv(DFlashGroupedConv)
    assert set(conv.state_dict()) == set(upstream.state_dict())
    assert (
        dict(conv.named_parameters()).keys() == dict(upstream.named_parameters()).keys()
    )

    base = torch.arange(128, dtype=torch.bfloat16).reshape(2, 2, 32)
    state = upstream.state_dict()
    state["base_kernel"] = base
    conv.load_state_dict(state)
    assert torch.equal(conv.base_kernel, base)


def test_plugin_routes_all_twenty_convolutions_through_atom_aiter_adapter(monkeypatch):
    import atom.models.dflash2.layers as native_dflash2

    calls = []

    def shared(x, delta, base, block_size, group_size):
        calls.append((tuple(x.shape), tuple(delta.shape), block_size, group_size))
        return x

    monkeypatch.setattr(native_dflash2, "dflash2_grouped_conv", shared)
    layers = [
        SimpleNamespace(attention_conv=_tiny_conv(), mlp_conv=_tiny_conv())
        for _ in range(5)
    ]
    for layer in layers:
        for conv in (layer.attention_conv, layer.mlp_conv):
            x = torch.zeros(16, 32, dtype=torch.bfloat16)
            delta = torch.zeros(16, 2, 2, dtype=torch.bfloat16)
            conv._convolve(x, delta, 0)
            conv._convolve(x, delta, 1)

    assert len(calls) == 20
    assert all(call == ((16, 32), (16, 2, 2), 8, 16) for call in calls)


def test_upstream_vllm_grouped_conv_op_is_never_called(monkeypatch):
    import vllm.model_executor.models.qwen3_dflash2 as upstream

    import atom.models.dflash2.layers as native_dflash2

    monkeypatch.setattr(
        upstream,
        "dflash2_grouped_conv",
        lambda *_args, **_kwargs: pytest.fail("upstream grouped conv was called"),
    )
    expected = torch.randn(16, 32, dtype=torch.bfloat16)
    monkeypatch.setattr(
        native_dflash2, "dflash2_grouped_conv", lambda *_args, **_kwargs: expected
    )
    conv = _tiny_conv()
    actual = conv._convolve(
        torch.zeros_like(expected),
        torch.zeros(16, 2, 2, dtype=torch.bfloat16),
        0,
    )
    assert actual is expected


def test_shared_conv_numerical_parity_with_upstream_cpu_reference(monkeypatch):
    from vllm.model_executor.models.qwen3_dflash2 import _grouped_conv

    import atom.models.dflash2.layers as native_dflash2

    torch.manual_seed(7)
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    delta = torch.randn(16, 2, 2, dtype=torch.bfloat16)
    base = torch.randn(2, 32, dtype=torch.bfloat16)
    expected = _grouped_conv(x, delta, base, 8, 2, 16, 2)

    def reference(x, delta, base, block_size, group_size):
        return _grouped_conv(
            x,
            delta,
            base,
            block_size,
            x.shape[1] // group_size,
            group_size,
            base.shape[0],
        )

    monkeypatch.setattr(native_dflash2, "dflash2_grouped_conv", reference)
    conv = _tiny_conv()
    conv.base_kernel.data[0].copy_(base)
    actual = conv._convolve(x, delta, 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_wrapper_compute_candidates_and_selector_surfaces_are_unchanged():
    from vllm.model_executor.models.qwen3_dflash2 import (
        DFlash2Qwen3ForCausalLM as UpstreamModel,
    )

    from atom.plugin.vllm.models.dflash2 import DFlash2Qwen3ForCausalLM

    assert (
        DFlash2Qwen3ForCausalLM.compute_candidates is UpstreamModel.compute_candidates
    )


def test_fake_compile(monkeypatch):
    import atom.models.dflash2.layers as native_dflash2

    monkeypatch.setattr(
        native_dflash2,
        "dflash2_grouped_conv",
        lambda x, *_args, **_kwargs: torch.empty_like(x),
    )
    conv = _tiny_conv()
    compiled = torch.compile(
        lambda x, delta: conv._convolve(x, delta, 0), backend="eager"
    )
    output = compiled(
        torch.zeros(16, 32, dtype=torch.bfloat16),
        torch.zeros(16, 2, 2, dtype=torch.bfloat16),
    )
    assert output.shape == (16, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm")
def test_real_shared_conv_eager_compile_and_graph_never_touch_upstream(
    monkeypatch,
):
    from vllm.model_executor.models.qwen3_dflash2 import _grouped_conv

    conv = _tiny_conv().cuda()
    torch.manual_seed(13)
    x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn(16, 2, 2, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16)
    conv.base_kernel.data[0].copy_(base)
    expected = _grouped_conv(x.cpu(), delta.cpu(), base.cpu(), 8, 2, 16, 2).cuda()

    monkeypatch.setattr(
        torch.ops.vllm,
        "dflash2_grouped_conv",
        lambda *_args, **_kwargs: pytest.fail(
            "torch.ops.vllm.dflash2_grouped_conv was called"
        ),
    )
    eager = conv._convolve(x, delta, 0)
    torch.testing.assert_close(eager, expected, rtol=2e-2, atol=2e-2)

    compiled = torch.compile(
        lambda inputs, coefficients: conv._convolve(inputs, coefficients, 0),
        fullgraph=True,
    )
    compiled_output = compiled(x, delta)
    torch.testing.assert_close(compiled_output, expected, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = conv._convolve(x, delta, 0)
    x.copy_(torch.flip(x, dims=(0,)))
    expected_replay = _grouped_conv(
        x.cpu(), delta.cpu(), base.cpu(), 8, 2, 16, 2
    ).cuda()
    graph.replay()
    torch.testing.assert_close(graph_output, expected_replay, rtol=2e-2, atol=2e-2)


def test_vllm_model_inspection_subprocess_loads_wrapper():
    from vllm.model_executor.models import registry

    registry.ModelRegistry.register_model("DFlash2DraftModel", EXPECTED_WRAPPER)
    registry._try_inspect_model_cls.cache_clear()
    info = registry.ModelRegistry._try_inspect_model_cls("DFlash2DraftModel")
    assert info is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm")
def test_upstream_candidate_sampler_walk_and_cache_contract():
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

    device = torch.device("cuda")
    sampler = CandidateSampler(1, 2, 2, device)
    candidate_ids = torch.tensor(
        [[[11, 12], [21, 22]]], device=device, dtype=torch.int64
    )
    scores = torch.tensor(
        [[[[0.0, 3.0], [2.0, 1.0]], [[1.0, 0.0], [5.0, 2.0]]]],
        device=device,
    )
    sample_pos = torch.tensor([[1, 2]], device=device, dtype=torch.int64)
    idx_mapping = torch.zeros((1, 2), device=device, dtype=torch.int32)
    draft_tokens = torch.zeros((1, 2), device=device, dtype=torch.int64)
    sampler.sample(
        candidate_ids,
        scores,
        1,
        sample_pos,
        idx_mapping,
        torch.zeros(1, device=device),
        torch.tensor([123], device=device, dtype=torch.int64),
        draft_tokens,
        None,
        False,
    )
    assert draft_tokens.tolist() == [[12, 21]]

    draft_logits = torch.full((1, 2, 32), -float("inf"), device=device)
    sampler._cache_draft_logits(
        candidate_ids,
        2,
        idx_mapping,
        draft_logits,
    )
    assert draft_logits[0, 0, 11:13].tolist() == [0.0, 3.0]
    assert draft_logits[0, 1, 21:23].tolist() == [5.0, 2.0]

    replacement = candidate_ids + 4
    sampler.scores.copy_(torch.tensor([[[7.0, 6.0], [9.0, 8.0]]], device=device))
    sampler._cache_draft_logits(replacement, 2, idx_mapping, draft_logits)
    assert torch.isneginf(draft_logits[0, 0, 11:13]).all()
    assert draft_logits[0, 0, 15:17].tolist() == [7.0, 6.0]


def test_init_speculator_keeps_upstream_dflash2_v2_routing(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode import init_speculator
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator

    sentinel = object()
    monkeypatch.setattr(
        speculator,
        "DFlash2Speculator",
        lambda vllm_config, device: sentinel,
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dflash",
            draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
        )
    )
    assert init_speculator(config, torch.device("cuda")) is sentinel


def test_target_qwen35_wrapper_and_dflash2_speculator_protocol_coexist():
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
        CandidateSampler,
        DFlash2Speculator,
    )

    from atom.plugin.vllm.register import _VLLM_MODEL_REGISTRY_OVERRIDES

    assert _VLLM_MODEL_REGISTRY_OVERRIDES["Qwen3_5ForConditionalGeneration"] == (
        "atom.plugin.vllm.models.qwen3_5:Qwen3_5ForConditionalGeneration"
    )
    assert _VLLM_MODEL_REGISTRY_OVERRIDES["DFlash2DraftModel"] == EXPECTED_WRAPPER
    assert DFlash2Speculator.__module__.startswith("vllm.")
    assert CandidateSampler.__module__.startswith("vllm.")


@pytest.fixture
def qwen3_5():
    with atom_under_stubs() as load:
        yield load("atom.models.qwen3_5")


def test_atom_qwen35_dflash2_aux_taps_are_post_layer_materialized(monkeypatch, qwen3_5):
    class Layer(nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx
            self.mlp = SimpleNamespace(reduce_results=True)

        def forward(self, positions, hidden_states, residual):
            rows, width = hidden_states.shape
            mlp_output = torch.full(
                (rows, width),
                self.layer_idx + 1,
                dtype=hidden_states.dtype,
            )
            residual = torch.full(
                (rows, width),
                100 * (self.layer_idx + 1),
                dtype=hidden_states.dtype,
            )
            return mlp_output, residual

        def aux_hidden_state(self, output):
            return qwen3_5.Qwen3_5DecoderLayer.aux_hidden_state(self, output)

    class FinalNorm(nn.Module):
        def forward(self, hidden_states, residual):
            return hidden_states + residual, None

    monkeypatch.setattr(
        qwen3_5,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    # The tap is Qwen3-Next's (`Qwen3_5DecoderLayer` inherits it): TP1 here.
    monkeypatch.setattr(
        sys.modules[qwen3_5.Qwen3_5DecoderLayer.aux_hidden_state.__module__],
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    def make_model():
        model = qwen3_5.Qwen3_5Model.__new__(qwen3_5.Qwen3_5Model)
        nn.Module.__init__(model)
        model.start_layer = 0
        model.end_layer = 64
        model.layers = nn.ModuleList(Layer(index) for index in range(64))
        model.norm = FinalNorm()
        model.aux_hidden_state_layers = ()
        return model

    model = make_model()
    other = make_model()
    defaulted = make_model()
    assert defaulted.get_eagle3_aux_hidden_state_layers() == (2, 32, 61)
    model.set_aux_hidden_state_layers((6, 20, 34, 48, 62))
    other.set_aux_hidden_state_layers((3, 17, 60))
    assert model.get_eagle3_aux_hidden_state_layers() == (6, 20, 34, 48, 62)
    assert other.get_eagle3_aux_hidden_state_layers() == (3, 17, 60)

    final_hidden, taps = qwen3_5.Qwen3_5Model.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        inputs_embeds=torch.zeros(2, 4),
    )

    assert final_hidden.shape == (2, 4)
    assert len(taps) == 5
    for tap, layer_id in zip(taps, (5, 19, 33, 47, 61), strict=True):
        assert tap.shape == (2, 4)
        assert torch.all(tap == 101 * (layer_id + 1))
        assert not isinstance(tap, tuple)

    other_hidden, other_taps = qwen3_5.Qwen3_5Model.forward(
        other,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        inputs_embeds=torch.zeros(2, 4),
    )
    assert other_hidden.shape == (2, 4)
    assert len(other_taps) == 3
    for tap, output_layer in zip(other_taps, (3, 17, 60), strict=True):
        assert torch.all(tap == 101 * output_layer)
    assert model.get_eagle3_aux_hidden_state_layers() == (6, 20, 34, 48, 62)

    model.aux_hidden_state_layers = ()
    ordinary_output = qwen3_5.Qwen3_5Model.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        inputs_embeds=torch.zeros(2, 4),
    )
    assert isinstance(ordinary_output, torch.Tensor)
