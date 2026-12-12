import pytest

import atom.plugin.config as plugin_config


class _Obj:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _FakeConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _FakeCompilationConfig:
    def __init__(self, level, use_cudagraph, cudagraph_mode):
        self.level = level
        self.use_cudagraph = use_cudagraph
        self.cudagraph_mode = cudagraph_mode


def _patch_atom_config_module(monkeypatch):
    import atom.config as atom_config_module

    monkeypatch.setattr(atom_config_module, "Config", _FakeConfig, raising=False)
    monkeypatch.setattr(
        atom_config_module, "CompilationConfig", _FakeCompilationConfig, raising=False
    )


def test_generate_from_vllm_translates_core_fields(monkeypatch):
    _patch_atom_config_module(monkeypatch)

    vllm_cfg = _Obj(
        model_config=_Obj(model="m1", max_model_len=4096),
        scheduler_config=_Obj(max_num_batched_tokens=2048, max_num_seqs=8),
        cache_config=_Obj(
            gpu_memory_utilization=0.5,
            block_size=16,
            num_gpu_blocks=1024,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=_Obj(
            rank=1, tensor_parallel_size=2, enable_expert_parallel=False
        ),
        compilation_config=_Obj(mode=3),
        quant_config=_Obj(name="q"),
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.model == "m1"
    assert cfg.max_num_batched_tokens == 2048
    assert cfg.max_num_seqs == 8
    assert cfg.max_model_len == 4096
    assert cfg.tensor_parallel_size == 2
    assert cfg.enforce_eager is True
    assert cfg.compilation_config.level == 3
    assert cfg.plugin_config.is_plugin_mode is True
    assert cfg.plugin_config.is_vllm is True
    assert cfg.plugin_config.is_sglang is False


def _vllm_cfg(
    additional_config=None,
    *,
    quantization=None,
    hf_config=None,
    hf_text_config=None,
    quant_config=None,
):
    model_kwargs = {"model": "m1", "max_model_len": 4096}
    if quantization is not None:
        model_kwargs["quantization"] = quantization
    if hf_config is not None:
        model_kwargs["hf_config"] = hf_config
    if hf_text_config is not None:
        model_kwargs["hf_text_config"] = hf_text_config
    return _Obj(
        model_config=_Obj(**model_kwargs),
        scheduler_config=_Obj(max_num_batched_tokens=2048, max_num_seqs=8),
        cache_config=_Obj(
            gpu_memory_utilization=0.5,
            block_size=16,
            num_gpu_blocks=1024,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=_Obj(
            rank=1, tensor_parallel_size=2, enable_expert_parallel=False
        ),
        compilation_config=_Obj(mode=3),
        quant_config=quant_config if quant_config is not None else _Obj(name="q"),
        additional_config=additional_config if additional_config is not None else {},
    )


def test_online_quant_config_unset_is_none(monkeypatch):
    _patch_atom_config_module(monkeypatch)

    cfg = plugin_config._generate_atom_config_from_vllm_config(_vllm_cfg())

    assert cfg.online_quant_config is None


def test_online_quant_config_from_additional_config(monkeypatch):
    _patch_atom_config_module(monkeypatch)

    oqc = {
        "global_quant_config": "ptpc_fp8",
        "layer_quant_config": {"*expert*": "mxfp4"},
        "exclude_layer": ["lm_head", "*.gate.*"],
    }
    cfg = plugin_config._generate_atom_config_from_vllm_config(
        _vllm_cfg({"online_quant_config": oqc})
    )

    assert cfg.online_quant_config == oqc


@pytest.mark.parametrize("v41", [False, True])
def test_v41_transport_is_left_to_the_platform(monkeypatch, v41):
    """V4.1's model validator knows only ATOM's connector registry, so a vLLM
    connector is gated by `enforce_deepseek_v41_constraints` instead; every
    other model's validator still sees the transport."""
    import atom.plugin.vllm.deepseek_v41_bridge as bridge

    _patch_atom_config_module(monkeypatch)
    monkeypatch.setattr(bridge, "is_deepseek_v41_vllm_config", lambda _cfg: v41)
    monkeypatch.setattr(bridge, "v41_kv_cache_dtype", lambda _cfg: "bf16")
    vllm_cfg = _vllm_cfg()
    vllm_cfg.kv_transfer_config = {
        "kv_connector": "AtomLMCacheOffloadConnector",
        "kv_load_failure_policy": "recompute",
    }

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.kv_transfer_config == ({} if v41 else vllm_cfg.kv_transfer_config)


@pytest.mark.parametrize(
    ("v41", "tp_size", "dp_size", "enable_ep", "expected"),
    [
        (True, 1, 8, True, True),
        (True, 2, 8, True, False),
        (True, 1, 1, True, False),
        (True, 1, 8, False, False),
        (False, 1, 8, True, False),
    ],
)
def test_v41_dp_ep_enables_dp_attention(
    monkeypatch, v41, tp_size, dp_size, enable_ep, expected
):
    import atom.plugin.vllm.deepseek_v41_bridge as bridge

    _patch_atom_config_module(monkeypatch)
    monkeypatch.setattr(bridge, "is_deepseek_v41_vllm_config", lambda _cfg: v41)
    monkeypatch.setattr(bridge, "v41_kv_cache_dtype", lambda _cfg: "bf16")
    vllm_cfg = _vllm_cfg()
    vllm_cfg.parallel_config = _Obj(
        rank=0,
        tensor_parallel_size=tp_size,
        data_parallel_size=dp_size,
        enable_expert_parallel=enable_ep,
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.enable_dp_attention is expected


def test_generate_atom_config_requires_plugin_mode(monkeypatch):
    import atom.config as atom_config_module
    import atom.plugin as plugin_module
    import atom.plugin.config as config_module

    monkeypatch.setattr(plugin_module, "is_vllm", lambda: False, raising=False)
    monkeypatch.setattr(plugin_module, "is_sglang", lambda: False, raising=False)
    monkeypatch.setattr(
        atom_config_module, "set_current_atom_config", lambda _cfg: None, raising=False
    )

    with pytest.raises(ValueError, match="running in plugin mode"):
        config_module.generate_atom_config_for_plugin_mode(config=None)


@pytest.mark.parametrize(
    ("quant_flag", "expected_format"),
    [
        ("fp8", "ptpc_fp8"),
        ("FP8", "ptpc_fp8"),
        ("fp8_per_channel", "ptpc_fp8"),
        ("fp8_per_tensor", "ptpc_fp8"),
    ],
)
def test_vllm_online_fp8_flag_bridges_to_atom_online_quant(
    monkeypatch, quant_flag, expected_format
):
    _patch_atom_config_module(monkeypatch)
    vllm_cfg = _vllm_cfg(
        quantization=quant_flag,
        hf_config=_Obj(quantization_config=None),
        quant_config=_Obj(
            ignored_layers=["model.layers.0.self_attn.q_proj"],
            args=_Obj(ignore=["model.layers.1.mlp.down_proj", "lm_head"]),
        ),
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.online_quant_config is not None
    assert cfg.online_quant_config["global_quant_config"] == expected_format
    excludes = cfg.online_quant_config["exclude_layer"]
    for required in (
        "lm_head",
        "*embed_tokens*",
        "*conv1d*",
        "*in_proj_a*",
        "*in_proj_b*",
        "*in_proj_ba*",
        "*.mlp.gate",
        "*.mlp.shared_expert_gate",
        "*.block_sparse_moe.gate",
        "*.eh_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.mlp.down_proj",
    ):
        assert required in excludes
    # Deduplicated: lm_head appears once even when repeated in vLLM ignore list.
    assert excludes.count("lm_head") == 1


def test_vllm_online_fp8_treats_empty_hf_quant_dict_as_unquantized(monkeypatch):
    _patch_atom_config_module(monkeypatch)
    vllm_cfg = _vllm_cfg(
        quantization="fp8",
        hf_config=_Obj(quantization_config={}),
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.online_quant_config is not None
    assert cfg.online_quant_config["global_quant_config"] == "ptpc_fp8"


def test_vllm_online_fp8_does_not_override_explicit_additional_config(monkeypatch):
    _patch_atom_config_module(monkeypatch)
    explicit = {"global_quant_config": "mxfp4", "exclude_layer": ["lm_head"]}
    vllm_cfg = _vllm_cfg(
        {"online_quant_config": explicit},
        quantization="fp8",
        hf_config=_Obj(quantization_config=None),
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.online_quant_config == explicit


def test_vllm_online_fp8_respects_explicit_none_additional_config(monkeypatch):
    _patch_atom_config_module(monkeypatch)
    vllm_cfg = _vllm_cfg(
        {"online_quant_config": None},
        quantization="fp8",
        hf_config=_Obj(quantization_config=None),
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.online_quant_config is None


@pytest.mark.parametrize(
    ("hf_config", "hf_text_config", "quant_config"),
    [
        (
            _Obj(quantization_config={"quant_method": "fp8"}),
            None,
            _Obj(name="fp8"),
        ),
        (
            _Obj(
                quantization_config=None,
                text_config=_Obj(quantization_config={"quant_method": "quark"}),
            ),
            None,
            _Obj(name="fp8"),
        ),
        (
            _Obj(
                quantization_config=None,
                text_config={"quantization_config": {"quant_method": "fp8"}},
            ),
            _Obj(quantization_config=None),
            _Obj(name="fp8"),
        ),
        (
            _Obj(quantization_config=None),
            _Obj(quantization_config={"quant_method": "fp8"}),
            _Obj(name="fp8"),
        ),
        (
            _Obj(quantization_config=None),
            None,
            _Obj(is_checkpoint_fp8_serialized=True),
        ),
    ],
)
def test_vllm_online_fp8_skips_prequantized_checkpoints(
    monkeypatch, hf_config, hf_text_config, quant_config
):
    _patch_atom_config_module(monkeypatch)
    vllm_cfg = _vllm_cfg(
        quantization="fp8",
        hf_config=hf_config,
        hf_text_config=hf_text_config,
        quant_config=quant_config,
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.online_quant_config is None


@pytest.mark.parametrize(
    "quant_flag", [None, "awq", "gptq", "mxfp4", "compressed-tensors", "fp8_per_block"]
)
def test_vllm_non_online_fp8_quant_methods_not_bridged(monkeypatch, quant_flag):
    _patch_atom_config_module(monkeypatch)
    vllm_cfg = _vllm_cfg(
        quantization=quant_flag,
        hf_config=_Obj(quantization_config=None),
    )

    cfg = plugin_config._generate_atom_config_from_vllm_config(vllm_cfg)

    assert cfg.online_quant_config is None


def test_vllm_online_fp8_excludes_routers_and_conv1d_but_quantizes_mlp_and_attn():
    """Real QuantizationConfig integration test (no mocked QuantizationConfig)."""
    import torch

    from atom.config import QuantizationConfig
    from atom.quant_spec import QuantType

    vllm_cfg = _vllm_cfg(
        quantization="fp8",
        hf_config=_Obj(quantization_config=None, torch_dtype=torch.bfloat16),
    )

    online_cfg = plugin_config._vllm_online_quant_config(vllm_cfg)
    assert online_cfg is not None

    hf_cfg = _Obj(torch_dtype=torch.bfloat16, quantization_config=None)
    qc = QuantizationConfig(hf_cfg, online_quant_config=online_cfg)
    assert qc.online_quant is True

    # Quantized projections (including MLP gate_proj / gate_up_proj and merged GDN)
    for quantized_layer in (
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.linear_attn.in_proj_qkvzba",
        "model.layers.0.linear_attn.out_proj",
    ):
        spec = qc.get_layer_quant_config(quantized_layer, use_online_quant=True)
        assert spec.quant_type == QuantType.per_Token, quantized_layer

    # High-precision exclusions (routers, conv1d, separate ba, eh_proj, lm_head, vision)
    for excluded_layer in (
        "lm_head",
        "model.embed_tokens",
        "model.layers.0.linear_attn.conv1d",
        "model.layers.0.linear_attn.in_proj_ba",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate",
        "model.layers.0.block_sparse_moe.gate",
        "model.layers.61.eh_proj",
        "mtp.fc",
        "visual.blocks.0.attn.qkv",
    ):
        spec = qc.get_layer_quant_config(excluded_layer, use_online_quant=True)
        assert spec.quant_type == QuantType.No, excluded_layer
        assert spec.quant_dtype == torch.bfloat16, excluded_layer
