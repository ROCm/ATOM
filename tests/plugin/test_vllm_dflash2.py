# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import ast
import builtins
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from conftest import gpu_stack_import
from torch import nn

EXPECTED_WRAPPER = "atom.plugin.vllm.models.dflash2:DFlash2Qwen3ForCausalLM"


@pytest.fixture(scope="session", autouse=True)
def _load_real_dflash_plugin_stack():
    if torch.cuda.is_available():
        gpu_stack_import("atom.plugin.vllm.models.dflash2")
    yield


def test_qwen_wrapper_does_not_import_unrelated_deepseek_indexer(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "atom.models.deepseek_v2":
            pytest.fail("Qwen startup imported unrelated DeepSeek model code")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    path = Path(__file__).resolve().parents[2] / "atom/plugin/vllm/model_wrapper.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ATOMModelBase"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_register_indexer_caches_with_vllm"
    )
    namespace = {}
    exec(  # noqa: S102 - execute the checked-in production method in isolation
        compile(
            ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
            str(path),
            "exec",
        ),
        namespace,
    )
    wrapper = SimpleNamespace(
        model=SimpleNamespace(named_modules=lambda: iter([("", nn.Linear(1, 1))]))
    )
    namespace["_register_indexer_caches_with_vllm"](wrapper)


def test_pinned_vllm_dflash2_contract_is_exact():
    from vllm.model_executor.models.qwen3_dflash2 import (
        DFlash2Qwen3ForCausalLM as UpstreamModel,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
        CandidateSampler,
        DFlash2Speculator,
    )

    from atom.plugin.vllm.models.dflash2 import (
        DFlash2Qwen3ForCausalLM,
        validate_vllm_dflash2_contract,
    )

    validate_vllm_dflash2_contract()
    assert issubclass(DFlash2Qwen3ForCausalLM, UpstreamModel)
    assert inspect.signature(DFlash2Qwen3ForCausalLM.__init__) == inspect.signature(
        UpstreamModel.__init__
    )
    assert list(inspect.signature(DFlash2Speculator.draft_logits_spec).parameters) == [
        "self",
        "vllm_config",
    ]
    assert list(inspect.signature(DFlash2Speculator._generate_draft).parameters) == [
        "self",
        "num_reqs",
        "num_tokens_padded",
        "attn_metadata",
        "slot_mappings",
        "num_tokens_across_dp",
        "cudagraph_runtime_mode",
    ]
    assert list(inspect.signature(DFlash2Speculator._score_candidates).parameters) == [
        "self",
        "candidate_ids",
        "unary_logits",
        "hidden_states",
    ]
    assert list(inspect.signature(CandidateSampler.sample).parameters) == [
        "self",
        "candidate_ids",
        "scores",
        "num_reqs",
        "sample_pos",
        "idx_mapping",
        "temperature",
        "seeds",
        "draft_tokens",
        "draft_logits",
        "use_fp64",
    ]
    assert list(inspect.signature(CandidateSampler._cache_draft_logits).parameters) == [
        "self",
        "candidate_ids",
        "num_sample",
        "idx_mapping",
        "draft_logits",
    ]


def test_version_and_missing_symbol_errors_are_actionable(monkeypatch):
    import importlib.metadata

    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator

    from atom.plugin.vllm.models.dflash2 import (
        PINNED_VLLM_COMMIT,
        validate_vllm_dflash2_contract,
    )

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda package: "0.31.1" if package == "vllm" else real_version(package),
    )
    with pytest.raises(RuntimeError, match=r"vLLM 0\.31\.0.*0\.31\.1"):
        validate_vllm_dflash2_contract()

    monkeypatch.setattr(importlib.metadata, "version", real_version)
    monkeypatch.delattr(speculator.CandidateSampler, "_cache_draft_logits")
    with pytest.raises(RuntimeError) as error:
        validate_vllm_dflash2_contract()
    assert "CandidateSampler._cache_draft_logits" in str(error.value)
    assert PINNED_VLLM_COMMIT in str(error.value)


def test_plain_release_version_without_commit_or_source_fingerprint_is_rejected(
    monkeypatch,
):
    import importlib.metadata

    import atom.plugin.vllm.models.dflash2 as wrapper

    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda package: "0.31.0",
    )
    monkeypatch.setattr(
        wrapper,
        "_read_vllm_commit_id",
        lambda: None,
        raising=False,
    )
    monkeypatch.setattr(
        wrapper,
        "_vllm_source_fingerprints",
        lambda: {"qwen3_dflash2": "not-the-pinned-source"},
        raising=False,
    )
    with pytest.raises(RuntimeError, match="source fingerprint"):
        wrapper.validate_vllm_dflash2_contract()


def test_actual_pinned_wheel_exposes_exact_commit_fingerprint():
    from atom.plugin.vllm.models.dflash2 import (
        PINNED_VLLM_COMMIT,
        _read_vllm_commit_id,
    )

    assert _read_vllm_commit_id() == f"g{PINNED_VLLM_COMMIT[:9]}"


def test_exact_source_fingerprint_is_accepted_but_descendant_is_rejected(monkeypatch):
    import importlib.metadata

    import atom.plugin.vllm.models.dflash2 as wrapper

    monkeypatch.setattr(importlib.metadata, "version", lambda package: "0.31.0")
    monkeypatch.setattr(wrapper, "_read_vllm_commit_id", lambda: None)
    wrapper.validate_vllm_dflash2_contract()

    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda package: "0.31.2.dev0+g123456789abc",
    )
    monkeypatch.setattr(wrapper, "_read_vllm_commit_id", lambda: "123456789abcdef")
    with pytest.raises(RuntimeError, match="commit identity"):
        wrapper.validate_vllm_dflash2_contract()


@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        ("hierarchy", "DFlash2Qwen3Model hierarchy"),
        ("compile_tag", "CandidateSelector compile tag"),
        ("model_tag", "candidate-selector compile tag"),
        ("sampler_owner", "CandidateSampler ownership"),
        ("generate_default", "cudagraph_runtime_mode"),
        ("v2_forcing", "V2"),
        ("registry", "registry"),
    ],
)
def test_semantic_contract_drift_is_rejected(monkeypatch, drift, expected):
    from vllm.config import VllmConfig
    from vllm.model_executor.models import qwen3_dflash2, registry
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator

    from atom.plugin.vllm.models.dflash2 import validate_vllm_dflash2_contract

    if drift == "hierarchy":
        monkeypatch.setattr(qwen3_dflash2, "DFlash2Qwen3Model", nn.Module)
    elif drift == "compile_tag":
        monkeypatch.delattr(qwen3_dflash2.CandidateSelector, "_ignore_compile_vllm")
    elif drift == "model_tag":
        monkeypatch.setattr(
            qwen3_dflash2.DFlash2Qwen3Model,
            "__init__",
            lambda self, **kwargs: None,
        )
    elif drift == "sampler_owner":
        monkeypatch.setattr(
            speculator.CandidateSampler,
            "__module__",
            "drifted.candidate_sampler",
        )
    elif drift == "generate_default":
        signature = inspect.signature(speculator.DFlash2Speculator._generate_draft)
        parameters = list(signature.parameters.values())
        parameters[-1] = parameters[-1].replace(default=None)
        monkeypatch.setattr(
            speculator.DFlash2Speculator._generate_draft,
            "__signature__",
            signature.replace(parameters=parameters),
            raising=False,
        )
    elif drift == "v2_forcing":
        monkeypatch.setattr(
            VllmConfig,
            "_is_dflash_candidate_draft",
            lambda self: False,
        )
    else:
        monkeypatch.setitem(
            registry.ModelRegistry.models,
            "DFlash2DraftModel",
            SimpleNamespace(
                module_name="vllm.model_executor.models.qwen3_dflash2",
                class_name="WrongDFlash2Model",
            ),
        )

    with pytest.raises(RuntimeError, match=expected):
        validate_vllm_dflash2_contract()


@pytest.mark.parametrize(
    ("owner_name", "method_name"),
    [
        ("DFlashGroupedConv", "__init__"),
        ("DFlashGroupedConv", "prepare"),
        ("DFlashGroupedConv", "finish"),
        ("DFlash2Qwen3DecoderLayer", "__init__"),
        ("DFlash2Qwen3DecoderLayer", "forward"),
        ("CandidateSelector", "__init__"),
        ("CandidateSelector", "forward"),
        ("DFlash2Qwen3Model", "__init__"),
        ("DFlash2Qwen3Model", "forward"),
        ("DFlash2Qwen3Model", "load_weights"),
        ("DFlash2Qwen3ForCausalLM", "forward"),
        ("DFlash2Qwen3ForCausalLM", "load_weights"),
        ("DFlash2Qwen3ForCausalLM", "compute_candidates"),
        ("DFlash2Qwen3ForCausalLM", "precompute_and_store_context_kv"),
        ("DFlash2Qwen3ForCausalLM", "get_draft_kv_cache_layer_names"),
    ],
)
def test_every_wrapper_dependency_signature_drift_is_rejected(
    monkeypatch,
    owner_name,
    method_name,
):
    from vllm.model_executor.models import qwen3_dflash2

    from atom.plugin.vllm.models.dflash2 import validate_vllm_dflash2_contract

    owner = getattr(qwen3_dflash2, owner_name)
    method = getattr(owner, method_name)
    signature = inspect.signature(method)
    monkeypatch.setattr(
        method,
        "__signature__",
        inspect.Signature(
            [inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)]
        ),
        raising=False,
    )
    assert inspect.signature(method) != signature
    with pytest.raises(RuntimeError, match=rf"{owner_name}\.{method_name}"):
        validate_vllm_dflash2_contract()


def test_registry_override_replaces_upstream_and_is_idempotent(monkeypatch):
    from vllm.model_executor.models import registry

    import atom.plugin.vllm.register as plugin_register
    from atom.plugin.vllm.models.dflash2 import (
        assert_dflash2_registry_override,
        validate_vllm_dflash2_contract,
    )

    arch = "DFlash2DraftModel"
    upstream = registry.ModelRegistry.models[arch]
    assert upstream.module_name.endswith(".qwen3_dflash2")
    assert upstream.class_name == "DFlash2Qwen3ForCausalLM"
    assert plugin_register._VLLM_MODEL_REGISTRY_OVERRIDES[arch] == EXPECTED_WRAPPER

    monkeypatch.setattr(plugin_register, "_install_shared_vllm_patches", lambda: None)
    monkeypatch.setattr(plugin_register, "apply_vllm_spec_decode_patch", lambda: None)
    monkeypatch.setattr(
        plugin_register, "_register_dflash2_model", lambda: None, raising=False
    )
    registry.ModelRegistry.register_model(arch, EXPECTED_WRAPPER)
    assert_dflash2_registry_override()
    validate_vllm_dflash2_contract()
    registry.ModelRegistry.register_model(arch, EXPECTED_WRAPPER)
    assert_dflash2_registry_override()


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
    )
    target = SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        text_config=target_text,
    )
    return draft, target


def test_plugin_uses_framework_neutral_native_admission_before_model_init(
    monkeypatch,
):
    import atom.plugin.vllm.models.dflash2 as wrapper
    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    draft, target = _exact_dflash_configs()
    seen = []

    def admission(*args, **kwargs):
        seen.append((args, kwargs))
        return validate_dflash2_admission(*args, **kwargs)

    monkeypatch.setattr(wrapper, "validate_dflash2_admission", admission)
    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3ForCausalLM,
        "__init__",
        lambda self, **kwargs: nn.Module.__init__(self),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=target),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7,
            draft_model_config=SimpleNamespace(
                hf_config=draft,
                multimodal_config=None,
            ),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    wrapper.DFlash2Qwen3ForCausalLM(vllm_config=config)
    assert len(seen) == 1

    draft.dflash_config["selector_top_k"] = 15
    with pytest.raises(ValueError, match="selector_top_k"):
        wrapper.DFlash2Qwen3ForCausalLM(vllm_config=config)


def test_shared_admission_rejects_draft_mrope_multimodal_and_mono():
    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    draft, target = _exact_dflash_configs()
    for kwargs, expected in (
        ({"draft_uses_mrope": True}, "MRoPE"),
        ({"draft_is_multimodal": True}, "multimodal"),
        ({"mono_enabled": True}, "Mono"),
    ):
        with pytest.raises(ValueError, match=expected):
            validate_dflash2_admission(draft, target, 7, **kwargs)


@pytest.mark.parametrize("profile_id", ["minimax_m31_flash", "glm53_flash", "glm53"])
def test_plugin_admits_registered_profiles_and_constructs_upstream_draft(
    monkeypatch, profile_id
):
    import atom.plugin.vllm.models.dflash2 as wrapper
    from tests.dflash2_profile_fixtures import dflash2_profile_configs

    draft, target = dflash2_profile_configs(profile_id)
    calls = []
    monkeypatch.setattr(
        wrapper.VllmDFlash2Qwen3ForCausalLM,
        "__init__",
        lambda self, **kwargs: (nn.Module.__init__(self), calls.append(kwargs))[-1],
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=target),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7,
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
        ),
    )
    wrapper.DFlash2Qwen3ForCausalLM(vllm_config=config)
    assert calls == [{"vllm_config": config, "prefix": ""}]


def test_plugin_resolves_minimax_dflash_taps_to_one_based_target_layers():
    from atom.plugin.vllm.model_wrapper import ATOMForCausalLM
    from tests.dflash2_profile_fixtures import dflash2_profile_configs

    draft, _ = dflash2_profile_configs("minimax_m31_flash")
    wrapper = ATOMForCausalLM.__new__(ATOMForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.is_dflash2_target = True
    wrapper.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft)
        )
    )
    wrapper.atom_config = SimpleNamespace(
        speculative_config=SimpleNamespace(eagle3_aux_layer_ids=[])
    )
    wrapper.model = SimpleNamespace(
        get_eagle3_aux_hidden_state_layers=lambda: (2, 30, 57)
    )
    assert wrapper._resolve_eagle3_aux_hidden_state_layers() == (
        6,
        17,
        27,
        38,
        48,
        59,
    )


def test_plugin_resolves_glm53_flash_taps_to_one_based_target_layers():
    from atom.plugin.vllm.model_wrapper import ATOMForCausalLM
    from tests.dflash2_profile_fixtures import dflash2_profile_configs

    draft, _ = dflash2_profile_configs("glm53_flash")
    wrapper = ATOMForCausalLM.__new__(ATOMForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.is_dflash2_target = True
    wrapper.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft)
        )
    )
    wrapper.atom_config = SimpleNamespace(
        speculative_config=SimpleNamespace(eagle3_aux_layer_ids=[])
    )
    wrapper.model = SimpleNamespace(
        get_eagle3_aux_hidden_state_layers=lambda: (2, 22, 42)
    )
    assert wrapper._resolve_eagle3_aux_hidden_state_layers() == (
        6,
        15,
        25,
        34,
        43,
    )


def test_plugin_resolves_glm53_dsa_taps_to_one_based_target_layers():
    from atom.plugin.vllm.model_wrapper import ATOMForCausalLM
    from tests.dflash2_profile_fixtures import dflash2_profile_configs

    draft, _ = dflash2_profile_configs("glm53")
    wrapper = ATOMForCausalLM.__new__(ATOMForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.is_dflash2_target = True
    wrapper.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft)
        )
    )
    wrapper.atom_config = SimpleNamespace(
        speculative_config=SimpleNamespace(eagle3_aux_layer_ids=[])
    )
    wrapper.model = SimpleNamespace(
        get_eagle3_aux_hidden_state_layers=lambda: (2, 39, 75)
    )
    assert wrapper._resolve_eagle3_aux_hidden_state_layers() == (
        6,
        20,
        34,
        48,
        62,
        76,
    )


def test_actual_five_layer_wrapper_walk_and_full_state_loading(monkeypatch):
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
        wrapper,
        "dflash2_grouped_conv",
        lambda x, delta, base, block_size, group_size: (
            calls.append((base, block_size, group_size)) or x
        ),
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=target),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7,
            draft_model_config=SimpleNamespace(
                hf_config=draft,
                multimodal_config=None,
            ),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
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
    import atom.plugin.vllm.models.dflash2 as wrapper

    calls = []

    def shared(x, delta, base, block_size, group_size):
        calls.append((tuple(x.shape), tuple(delta.shape), block_size, group_size))
        return x

    monkeypatch.setattr(wrapper, "dflash2_grouped_conv", shared)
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

    import atom.plugin.vllm.models.dflash2 as wrapper

    monkeypatch.setattr(
        upstream,
        "dflash2_grouped_conv",
        lambda *_args, **_kwargs: pytest.fail("upstream grouped conv was called"),
    )
    expected = torch.randn(16, 32, dtype=torch.bfloat16)
    monkeypatch.setattr(
        wrapper, "dflash2_grouped_conv", lambda *_args, **_kwargs: expected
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

    import atom.plugin.vllm.models.dflash2 as wrapper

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

    monkeypatch.setattr(wrapper, "dflash2_grouped_conv", reference)
    conv = _tiny_conv()
    conv.base_kernel.data[0].copy_(base)
    actual = conv._convolve(x, delta, 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_wrapper_compute_candidates_and_selector_surfaces_are_unchanged():
    from vllm.model_executor.models.qwen3_dflash2 import (
        CandidateSelector,
    )
    from vllm.model_executor.models.qwen3_dflash2 import (
        DFlash2Qwen3ForCausalLM as UpstreamModel,
    )

    from atom.plugin.vllm.models.dflash2 import DFlash2Qwen3ForCausalLM

    assert (
        DFlash2Qwen3ForCausalLM.compute_candidates is UpstreamModel.compute_candidates
    )
    assert list(inspect.signature(CandidateSelector.forward).parameters) == [
        "self",
        "candidate_ids",
        "unary_logits",
        "hidden_states",
        "anchor_token_ids",
    ]


def test_fake_compile_and_text_only_guards(monkeypatch):
    import atom.plugin.vllm.models.dflash2 as wrapper

    monkeypatch.setattr(
        wrapper,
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

    model = wrapper.DFlash2Qwen3ForCausalLM.__new__(wrapper.DFlash2Qwen3ForCausalLM)
    torch.nn.Module.__init__(model)
    positions = torch.ones(3, 2, dtype=torch.long)
    positions[1, 1] += 1
    with pytest.raises(ValueError, match="text-only.*MRoPE"):
        model.forward(
            torch.ones(2, dtype=torch.long),
            positions,
        )


@pytest.mark.parametrize("profile_id", ["qwen38", "minimax_m31_flash", "glm53_flash"])
def test_dflash_target_embed_seam_rejects_only_actual_multimodal_rows(
    profile_id, monkeypatch
):
    from atom.plugin.vllm.model_wrapper import ATOMForConditionalGeneration

    calls = []
    wrapper = ATOMForConditionalGeneration.__new__(ATOMForConditionalGeneration)
    nn.Module.__init__(wrapper)
    wrapper.is_dflash2_target = True
    wrapper.model = SimpleNamespace(
        embed_input_ids=lambda *args, **kwargs: calls.append((args, kwargs))
        or torch.ones(2, 4)
    )
    input_ids = torch.tensor([1, 2])

    text = wrapper.embed_input_ids(
        input_ids,
        multimodal_embeddings=[],
        is_multimodal=torch.tensor([False, False]),
    )
    assert text.shape == (2, 4)
    assert len(calls) == 1

    with pytest.raises(ValueError, match=rf"DFlash2.*text-only|{profile_id}.*text"):
        wrapper.embed_input_ids(
            input_ids,
            multimodal_embeddings=[torch.ones(1, 4)],
            is_multimodal=torch.tensor([False, True]),
        )
    assert len(calls) == 1


def _bare_dflash_target_wrapper(monkeypatch):
    from atom.plugin.vllm import model_wrapper

    wrapper = model_wrapper.ATOMForConditionalGeneration.__new__(
        model_wrapper.ATOMForConditionalGeneration
    )
    nn.Module.__init__(wrapper)
    wrapper.is_dflash2_target = True
    wrapper.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    wrapper.model_arch = "Qwen3_5ForConditionalGeneration"
    wrapper._is_deepseek_v4 = False
    wrapper._is_deepseek_v4_mtp = False
    wrapper._is_deepseek_v41 = False
    wrapper.is_eagle3_draft_model = False
    wrapper.atom_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    calls = []
    wrapper.model = lambda **kwargs: calls.append(kwargs) or torch.ones(2, 4)
    monkeypatch.setattr(model_wrapper, "is_forward_context_available", lambda: False)
    return wrapper, calls


def test_dflash_target_forward_rejects_mm_kwargs_before_target_write(monkeypatch):
    wrapper, calls = _bare_dflash_target_wrapper(monkeypatch)
    with pytest.raises(ValueError, match="multimodal|text-only"):
        wrapper.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2),
            pixel_values=torch.ones(1, 3, 2, 2),
        )
    assert calls == []


def test_dflash_target_forward_accepts_text_embeds_and_identical_mrope(monkeypatch):
    wrapper, calls = _bare_dflash_target_wrapper(monkeypatch)
    scalar = torch.arange(2)
    embeds = torch.ones(2, 4)
    output = wrapper.forward(
        input_ids=None,
        positions=scalar.expand(3, -1).clone(),
        inputs_embeds=embeds,
    )
    assert output.shape == (2, 4)
    assert calls[0]["inputs_embeds"] is embeds


def test_dflash_target_forward_rejects_nonidentical_mrope_before_target_write(
    monkeypatch,
):
    wrapper, calls = _bare_dflash_target_wrapper(monkeypatch)
    positions = torch.arange(2).expand(3, -1).clone()
    positions[1, 1] += 1
    with pytest.raises(ValueError, match="MRoPE|text-only"):
        wrapper.forward(input_ids=torch.tensor([1, 2]), positions=positions)
    assert calls == []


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
            self.fuse_allreduce_norm = False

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

    class FinalNorm(nn.Module):
        def forward(self, hidden_states, residual):
            return hidden_states + residual, None

    monkeypatch.setattr(
        qwen3_5,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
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
