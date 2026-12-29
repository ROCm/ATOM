# SPDX-License-Identifier: MIT
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.config import DSparkConfig
from atom.models.deepseek_v41.config import (
    DeepseekV41TextConfig,
    validate_speculative_config,
)


def config():
    return SimpleNamespace(
        model="/model",
        tensor_parallel_size=4,
        enable_dp_attention=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        kv_cache_dtype="bf16",
        index_cache_dtype="fp8",
        hf_config=SimpleNamespace(num_attention_heads=64, head_dim=512),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=5,
            model="/model",
            synthetic_acceptance_rates=None,
        ),
        dspark=DSparkConfig(),
    )


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_static_and_explicitly_calibrated_native_dspark(tp_size):
    value = config()
    value.tensor_parallel_size = tp_size
    validate_speculative_config(value)
    value.dspark = DSparkConfig(
        confidence_schedule=True, ragged=True, calibration_profile="profile.json"
    )
    validate_speculative_config(value)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "fp4"])
def test_dspark_accepts_supported_target_kv_cache_dtypes(kv_dtype):
    cfg = config()
    cfg.kv_cache_dtype = kv_dtype
    validate_speculative_config(cfg)


def test_dspark_rejects_unsupported_kv_cache_dtype():
    cfg = config()
    cfg.kv_cache_dtype = "fp16"
    with pytest.raises(ValueError, match="KV cache"):
        validate_speculative_config(cfg)


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", "mtp"),
        ("num_speculative_tokens", 4),
        ("model", "/another_model"),
    ],
)
def test_incompatible_draft_contract_is_rejected(field, value):
    cfg = config()
    setattr(cfg.speculative_config, field, value)
    with pytest.raises(ValueError):
        validate_speculative_config(cfg)


def test_dynamic_schedule_cannot_use_synthetic_costs():
    cfg = config()
    cfg.dspark = DSparkConfig(confidence_schedule=True, ragged=True)
    with pytest.raises(ValueError, match="calibration_profile"):
        validate_speculative_config(cfg)


def test_multimodal_rejection_belongs_to_the_model_request_contract():
    cfg = DeepseekV41TextConfig()
    cfg.validate_request(num_draft_tokens=0, multimodal_data={"image": 1})
    cfg.validate_request(num_draft_tokens=5, multimodal_data=None)
    with pytest.raises(ValueError, match="text requests only"):
        cfg.validate_request(num_draft_tokens=5, multimodal_data={"image": 1})


def test_unused_or_invalid_profile_configuration_is_rejected():
    with pytest.raises(ValueError, match="confidence_schedule"):
        DSparkConfig(calibration_profile="profile.json")
    with pytest.raises(ValueError, match="requires a path"):
        DSparkConfig(confidence_schedule=True, calibration_profile="")


def test_relaxed_acceptance_cannot_bypass_target_distribution(monkeypatch):
    monkeypatch.setenv("ATOM_ENABLE_RELAXED_MTP", "1")
    with pytest.raises(ValueError, match="strict target verification"):
        validate_speculative_config(config())


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("rates", [None, [1.0] * 5, [0.8] * 5])
def test_native_and_fixed_acceptance_schedules_are_admitted(tp_size, rates):
    cfg = config()
    cfg.tensor_parallel_size = tp_size
    cfg.speculative_config.synthetic_acceptance_rates = rates
    validate_speculative_config(cfg)


@pytest.mark.parametrize(
    "tp,dp", [(1, 1), (2, 1), (4, 1), (8, 1), (1, 2), (1, 4), (1, 8), (2, 2), (4, 2)]
)
def test_dpa_dspark_admission_does_not_fix_parallel_width(tp, dp):
    value = config()
    value.enable_dp_attention = True
    value.tensor_parallel_size = tp
    value.parallel_config.data_parallel_size = dp
    validate_speculative_config(value)


@pytest.mark.parametrize("dpa", [False, True])
@pytest.mark.parametrize("draft_tokens", [0, 5])
@pytest.mark.parametrize("media", [None, {"image": 1}])
def test_request_admission_checks_dpa_independently_of_dspark(dpa, draft_tokens, media):
    cfg = DeepseekV41TextConfig()
    kwargs = {
        "num_draft_tokens": draft_tokens,
        "multimodal_data": media,
        "enable_dp_attention": dpa,
    }
    if media and (dpa or draft_tokens):
        with pytest.raises(ValueError, match="text requests only"):
            cfg.validate_request(**kwargs)
    else:
        cfg.validate_request(**kwargs)


def test_mixed_accepts_text_on_a_vision_capable_checkpoint():
    cfg = DeepseekV41TextConfig()
    cfg.validate_request(
        num_draft_tokens=0, multimodal_data=None, enable_mixed_prefill_decode=True
    )
    cfg.validate_request(
        num_draft_tokens=0,
        multimodal_data={"image": 1},
        enable_mixed_prefill_decode=False,
    )


@pytest.mark.parametrize(
    "dpa,draft_tokens,mixed,reason",
    [
        (True, 0, False, "DP attention"),
        (True, 5, False, "DP attention"),
        (False, 0, True, "mixed scheduling"),
    ],
)
@pytest.mark.parametrize("entry", ["preprocess", "preprocess_fanout", "add_request"])
def test_media_rejected_before_tokenization_and_sequence_creation(
    dpa, draft_tokens, mixed, reason, entry
):
    from atom.model_engine.llm_engine import InputOutputProcessor
    from atom.sampling_params import SamplingParams

    def unexpected_encode(prompt):
        pytest.fail("Unsupported media reached tokenization")

    processor = InputOutputProcessor.__new__(InputOutputProcessor)
    processor.__dict__.update(
        config=SimpleNamespace(
            hf_config=DeepseekV41TextConfig(),
            enable_dp_attention=dpa,
            enable_mixed_prefill_decode=mixed,
        ),
        num_speculative_tokens=draft_tokens,
        tokenizer=SimpleNamespace(encode=unexpected_encode),
    )
    with pytest.raises(ValueError, match=f"{reason} supports text requests only"):
        if entry == "add_request":
            from atom.model_engine.llm_engine import LLMEngine

            engine = SimpleNamespace(io_processor=processor)
            LLMEngine.add_request(
                engine,
                ["image prompt"],
                SamplingParams(n=2),
                multimodal_data_list=[{"image": 1}],
            )
        else:
            getattr(processor, entry)(
                "image prompt",
                SamplingParams(n=1 if entry == "preprocess" else 2),
                multimodal_data={"image": 1},
            )


@pytest.fixture
def a8w8_runtime(monkeypatch):
    """Load the real validator with only its capability query stubbed; how
    that query asks AITER is pinned in `test_fp8_cache.py`."""
    query = Mock(return_value=True)
    api = ModuleType("atom.model_ops.attentions.deepseek_v41.fp8_attention")
    api.native_fp8_attention_on = query
    name = "atom.models.deepseek_v41.draft_kv"
    path = Path(__file__).resolve().parents[3] / "atom/models/deepseek_v41/draft_kv.py"
    spec = importlib.util.spec_from_file_location(name, path)
    draft_kv = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, api.__name__, api)
        spec.loader.exec_module(draft_kv)
    monkeypatch.setitem(sys.modules, name, draft_kv)
    return query


@pytest.mark.parametrize("target_dtype", ["fp8", "fp4"])
def test_quantized_draft_is_native_only(target_dtype, a8w8_runtime):
    cfg = config()
    cfg.hf_config.model_type = "deepseek_v41_text"
    cfg.plugin_config = None
    cfg.kv_cache_dtype = target_dtype
    setting = DSparkConfig.from_dict({"draft_kv_dtype": "fp8"})
    setting.validate_draft_kv(cfg)
    invalid = [
        ("kv_cache_dtype", "bf16"),
        ("speculative_config", None),
        ("plugin_config", object()),
    ]
    for field, value in invalid:
        previous = getattr(cfg, field)
        setattr(cfg, field, value)
        with pytest.raises(ValueError, match="native DeepSeek-V4.1"):
            setting.validate_draft_kv(cfg)
        setattr(cfg, field, previous)
    cfg.hf_config.model_type = "deepseek_v4"
    with pytest.raises(ValueError, match="native DeepSeek-V4.1"):
        setting.validate_draft_kv(cfg)


@pytest.mark.parametrize("dtype", ["fp4", "fp16"])
def test_quantized_draft_requires_an_explicit_supported_dtype(dtype):
    assert DSparkConfig().draft_kv_dtype == "auto"
    with pytest.raises(ValueError, match="draft_kv_dtype"):
        DSparkConfig.from_dict({"draft_kv_dtype": dtype})


@pytest.mark.parametrize("target_dtype", ["fp4", "fp8"])
@pytest.mark.parametrize("tp,dpa", [(1, False), (4, False), (8, False), (4, True)])
@pytest.mark.parametrize("backend", ["opus", "asm", None])
def test_explicit_fp8_draft_uses_public_capability(
    target_dtype, tp, dpa, backend, a8w8_runtime
):
    cfg = config()
    cfg.hf_config.model_type = "deepseek_v41_text"
    cfg.plugin_config = None
    cfg.kv_cache_dtype = target_dtype
    cfg.tensor_parallel_size = tp
    cfg.enable_dp_attention = dpa
    a8w8_runtime.return_value = backend is not None
    setting = DSparkConfig(draft_kv_dtype="fp8")
    if backend is None:
        with pytest.raises(ValueError, match="AITER V4.1 A8W8.*draft_kv_dtype=auto"):
            setting.validate_draft_kv(cfg)
    else:
        setting.validate_draft_kv(cfg)
    a8w8_runtime.assert_called_once_with(
        torch.device("cuda"), 64 if dpa else 64 // tp, 512
    )
    assert cfg.kv_cache_dtype == target_dtype


def test_fp8_draft_capability_errors_are_not_hidden(a8w8_runtime):
    cfg = config()
    cfg.hf_config.model_type = "deepseek_v41_text"
    cfg.plugin_config = None
    cfg.kv_cache_dtype = "fp4"
    a8w8_runtime.side_effect = RuntimeError("device query failed")
    with pytest.raises(RuntimeError, match="device query failed"):
        DSparkConfig(draft_kv_dtype="fp8").validate_draft_kv(cfg)


def test_default_draft_needs_no_a8w8_capability_probe(a8w8_runtime):
    setting = DSparkConfig()
    setting.validate_draft_kv(config())
    a8w8_runtime.assert_not_called()
    assert setting.draft_kv_dtype == "auto"
