# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the plugin reports as vLLM's KV transport, to every model.

This translation is not V4.1's. The ATOM `Config` it fills is built for every
plugin model. `qwen4_exp_attn` checks a configured value against its offload
rules, `EngineCore` sets
`kv_transfer_enabled` from it, and `simulated_tp` rejects on it. So "no
transport" has to translate to something falsy, which is what the function's
docstring promises.

It did not. The pinned vLLM's `KVTransferConfig` is a pydantic *dataclass*
with no `model_dump`, so the field-by-field branch is the one that runs, and
its defaults alone -- a load-failure policy and an empty extra-config --
produced a truthy dict for a configuration naming no connector at all.

The connector's name is not carried: it is vLLM's.

No vLLM here, so CPU CI collects it: the translation is executed by AST extraction,
and `Config` built through the plugin with the one vLLM import stubbed.
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig

from atom.kv_transfer.disaggregation.pd_producer import pd_roles
from atom.kv_transfer.disaggregation.types import kv_config_has_producer
from atom.kv_transfer.offload.config import DEFAULT_MIN_LOAD_TOKENS
from atom.plugin.host_framework import HOST_FRAMEWORK_CONNECTOR

SOURCE = Path(__file__).resolve().parents[1] / "atom/plugin/config.py"


def _translate():
    tree = ast.parse(SOURCE.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_vllm_kv_transfer_config"
    )
    scope = {"Any": object}
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"),
        scope,
    )
    return scope["_vllm_kv_transfer_config"]


def _vllm_config(transfer):
    return SimpleNamespace(kv_transfer_config=transfer)


class _PydanticDataclassLike:
    """vLLM's shape: attributes, defaults, and no `model_dump`."""

    def __init__(self, **fields):
        self.kv_connector = fields.get("kv_connector")
        self.kv_role = fields.get("kv_role")
        self.kv_connector_module_path = fields.get("kv_connector_module_path")
        self.kv_load_failure_policy = fields.get("kv_load_failure_policy", "fail")
        self.kv_connector_extra_config = fields.get("kv_connector_extra_config", {})


def test_no_transfer_config_at_all_is_off():
    assert _translate()(_vllm_config(None)) == {}
    assert _translate()(SimpleNamespace()) == {}


def test_a_config_naming_no_connector_is_off():
    """The regression: vLLM builds the object before deciding what goes in it.

    Its defaults alone used to come back as a truthy dict, which every reader
    takes as "a transport is configured"; `qwen4_exp_attn` checks it against its
    offload rules.
    """
    translated = _translate()(_vllm_config(_PydanticDataclassLike()))
    assert translated == {}
    assert not translated


@pytest.mark.parametrize(
    "empty", [None, ""], ids=["connector-None", "connector-empty-string"]
)
def test_an_empty_connector_name_is_off(empty):
    assert _translate()(_vllm_config(_PydanticDataclassLike(kv_connector=empty))) == {}
    assert (
        _translate()(_vllm_config({"kv_connector": empty, "kv_role": "kv_both"})) == {}
    )


@pytest.mark.parametrize(
    "name", ["AtomLMCacheOffloadConnector", "LMCacheMPConnector", "NixlConnector"]
)
@pytest.mark.parametrize("shape", ["dataclass", "dict", "model_dump"])
def test_a_connector_is_carried_through_without_its_name(name, shape):
    """The name is the host framework's, one ATOM's registry does not know or
    knows as a backend of its own; everything else in the config is carried."""
    original = {
        "kv_connector": name,
        "kv_role": "kv_producer",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {"a": 1},
    }
    given = {
        "dataclass": _PydanticDataclassLike(**original),
        "dict": original,
        "model_dump": SimpleNamespace(model_dump=lambda: original),
    }[shape]
    translated = _translate()(_vllm_config(given))
    assert translated == {**original, "kv_connector": HOST_FRAMEWORK_CONNECTOR}
    assert original["kv_connector"] == name


def _plugin_config(monkeypatch, transfer, *, v41=False, **vllm_fields):
    """The plugin's ATOM `Config` for a small TP1 model, built as it is under vLLM
    but for the V4.1 bridge, which imports vLLM, and the quantization parser."""
    from atom import config as config_module
    from atom.plugin import config as plugin_config
    from atom.plugin import prepare

    hf = PretrainedConfig(
        architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        hidden_size=64,
        max_position_embeddings=4096,
    )
    hf.model_type = "qwen3"
    monkeypatch.setattr(config_module, "get_hf_config", lambda *a, **kw: hf)
    monkeypatch.setattr(config_module, "get_generation_config", lambda _: None)
    quant = SimpleNamespace(exclude_layers=[], compute_hash=lambda: "")
    monkeypatch.setattr(config_module, "QuantizationConfig", lambda *a, **kw: quant)
    monkeypatch.setattr(prepare, "_CURRENT_FRAMEWORK", "vllm")
    bridge = SimpleNamespace(
        is_deepseek_v41_vllm_config=lambda _config: v41,
        v41_kv_cache_dtype=lambda _config: "bf16",
    )
    monkeypatch.setitem(sys.modules, "atom.plugin.vllm.deepseek_v41_bridge", bridge)
    parallel = config_module.ParallelConfig()
    parallel.rank, parallel.tensor_parallel_size = 0, 1
    parallel.enable_expert_parallel = False
    return plugin_config._generate_atom_config_from_vllm_config(
        SimpleNamespace(
            model_config=SimpleNamespace(model="unused", max_model_len=4096),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=4096, max_num_seqs=8
            ),
            cache_config=SimpleNamespace(
                gpu_memory_utilization=0.5,
                block_size=16,
                num_gpu_blocks=1024,
                cache_dtype="bf16",
                enable_prefix_caching=True,
            ),
            parallel_config=parallel,
            compilation_config=SimpleNamespace(mode=0),
            quant_config=None,
            kv_transfer_config=transfer,
            **vllm_fields,
        )
    )


@pytest.mark.parametrize("v2", [True, False])
def test_vllms_routed_experts_flag_reaches_the_config_and_its_checks(monkeypatch, v2):
    """vLLM keeps the flag in `aux_output_config`. Under Model Runner V1 it would
    drop the routes of a plugin platform, so ATOM's `Config` refuses that."""
    fields = {
        "aux_output_config": SimpleNamespace(enable_return_routed_experts=True),
        "use_v2_model_runner": v2,
    }
    if not v2:
        with pytest.raises(ValueError, match="Model Runner V2"):
            _plugin_config(monkeypatch, None, **fields)
        return
    assert _plugin_config(monkeypatch, None, **fields).enable_return_routed_experts
    assert not _plugin_config(monkeypatch, None).enable_return_routed_experts


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.parametrize(
    "name", ["AtomLMCacheOffloadConnector", "LMCacheMPConnector", "MultiConnector"]
)
def test_the_registry_answers_for_a_vllm_connector_without_its_name(
    monkeypatch, name, role
):
    """What `Config` and its compile cache key ask the registry at TP1, with the
    load threshold left to the connector: an answer, and one of no transport of
    ATOM's own. What only asks whether there is a transport, or a producer, is
    answered from the rest of the config."""
    monkeypatch.delenv("OFFLOAD_MIN_LOAD_TOKENS", raising=False)
    config = _plugin_config(
        monkeypatch, _PydanticDataclassLike(kv_connector=name, kv_role=role)
    )
    assert config.offload_min_load_tokens == DEFAULT_MIN_LOAD_TOKENS
    assert config.compute_hash()
    assert pd_roles(config) == (False, False)
    assert config.kv_transfer_config["kv_role"] == role
    assert kv_config_has_producer(config.kv_transfer_config) is (role == "kv_producer")


def test_no_connector_and_v41_leave_the_config_without_a_transport(monkeypatch):
    """V4.1's transport is the platform's to gate, by its vLLM name."""
    assert _plugin_config(monkeypatch, None).kv_transfer_config == {}
    given = _PydanticDataclassLike(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    assert _plugin_config(monkeypatch, given, v41=True).kv_transfer_config == {}


def test_model_dump_naming_no_connector_is_off():
    """A newer pydantic would take this branch; it must honour the same rule."""
    translate = _translate()
    assert (
        translate(
            _vllm_config(
                SimpleNamespace(model_dump=lambda: {"kv_load_failure_policy": "fail"})
            )
        )
        == {}
    )
