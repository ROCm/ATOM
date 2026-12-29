# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared vLLM GDN opt-in neither probes when off nor hides broken imports."""

import ast
import builtins
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "atom/plugin/vllm/attention/layer_gdn.py"
POLICY = ROOT / "atom/model_ops/fla_ops/gdn_flydsl.py"
DEPENDENCY = "aiter.ops.flydsl.linear_attention_kernels"


def _load_source(path, name, import_dependency, monkeypatch):
    # Load the complete real module through Python's normal source loader. Only
    # its dependency boundary is replaced; no function bodies are copied out.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": import_dependency,
    }
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _triton():
    return SimpleNamespace(
        jit=lambda fn: fn,
        cdiv=lambda a, b: -(-a // b),
        language=SimpleNamespace(constexpr=object),
    )


def _selection(import_dependency, enabled, monkeypatch, *, arch="gfx950"):
    monkeypatch.setenv("ATOM_GDN_DECODE_BACKEND", "flydsl" if enabled else "triton")
    torch = SimpleNamespace(
        version=SimpleNamespace(hip="6.4"),
        bfloat16="bf16",
        float32="fp32",
        Tensor=object,
    )
    triton = _triton()
    dependencies = {
        "torch": torch,
        "triton": triton,
        "triton.language": triton,
        "chunk_o": SimpleNamespace(chunk_fwd_o=None),
        "l2norm": SimpleNamespace(l2norm_fwd=None),
    }

    def dependency(name, *args, **kwargs):
        if name in dependencies:
            return dependencies[name]
        if not (name == "aiter" or name.startswith("aiter.")):
            return builtins.__import__(name, *args, **kwargs)
        result = import_dependency(name, *args, **kwargs)
        if name == "aiter.jit.utils.chip_info":
            return SimpleNamespace(get_gfx_runtime=lambda: arch)
        return result

    policy = _load_source(POLICY, "_gdn_flydsl_import_probe", dependency, monkeypatch)
    return policy.select_vllm_decode(
        head_k_dim=128,
        head_v_dim=128,
        activation_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        dt_bias_dtype=torch.bfloat16,
        a_log_dtype=torch.float32,
    )


@pytest.mark.parametrize("available", [False, True])
def test_disabled_does_not_import_flydsl(available, monkeypatch):
    imports = []

    def dependency(name, *args, **kwargs):
        imports.append(name)
        if not available:
            raise ImportError("FlyDSL is not installed")
        return SimpleNamespace(flydsl_gdr_decode=object())

    assert _selection(dependency, False, monkeypatch) is None
    assert not imports


def test_enabled_propagates_dependency_import_error(monkeypatch):
    failure = ImportError("broken FlyDSL dependency")

    def dependency(name, *args, **kwargs):
        if name == "aiter.jit.utils.chip_info":
            return SimpleNamespace()
        assert name == DEPENDENCY
        raise failure

    with pytest.raises(ImportError) as caught:
        _selection(dependency, True, monkeypatch)
    assert caught.value is failure


def test_enabled_binds_the_requested_kernel_without_prefill_imports(monkeypatch):
    kernel = object()
    imports = []

    def dependency(name, *args, **kwargs):
        imports.append(name)
        return SimpleNamespace(flydsl_gdr_decode=kernel)

    assert _selection(dependency, True, monkeypatch) is kernel
    assert imports == ["aiter.jit.utils.chip_info", DEPENDENCY]


def test_unsupported_arch_does_not_import_the_decoder(monkeypatch):
    imports = []

    def dependency(name, *args, **kwargs):
        imports.append(name)
        if name == DEPENDENCY:
            raise ImportError("FlyDSL decoder is not installed")
        return SimpleNamespace()

    assert _selection(dependency, True, monkeypatch, arch="gfx1250") is None
    assert imports == ["aiter.jit.utils.chip_info"]


def test_shared_policy_is_the_only_decode_import_owner():
    layer = ast.parse(SOURCE.read_text())
    policy = ast.parse(POLICY.read_text())
    decode_op = next(
        node
        for node in policy.body
        if isinstance(node, ast.FunctionDef) and node.name == "decode_op"
    )
    guarded = set(ast.walk(decode_op))
    lazy_imports = {
        child
        for node in policy.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"decode_op", "ops", "_gpu_arch"}
        for child in ast.walk(node)
    }
    decode_imports = []
    for tree in (layer, policy):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name == "aiter" or name.startswith("aiter.") for name in names):
                assert (
                    tree is policy and node in lazy_imports
                ), f"AITER import outside the shared lazy owner at line {node.lineno}"
            if DEPENDENCY in names:
                decode_imports.append(node)
                assert node in guarded, f"Decode import outside owner at {node.lineno}"
    assert len(decode_imports) == 1
    assert "ATOM_USE_FLYDSL_GDR" not in SOURCE.read_text()


def test_vllm_binds_once_from_model_and_allocator_config(monkeypatch):
    layer = ast.parse(SOURCE.read_text())
    cls = next(node for node in layer.body if isinstance(node, ast.ClassDef))
    init = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    binding_calls = [
        node
        for node in ast.walk(layer)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "select_vllm_decode"
    ]
    assert len(binding_calls) == 1 and binding_calls[0] in set(ast.walk(init))
    dtype_calls, bindings = [], []
    kernel = object()

    def state_dtype(*args):
        dtype_calls.append(args)
        return "conv_dtype", "ssm_dtype"

    def select(**kwargs):
        bindings.append(kwargs)
        return kernel

    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype="activation_dtype"),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto", mamba_ssm_cache_dtype="float32"
        ),
    )
    triton = _triton()
    dependencies = {
        "torch": SimpleNamespace(Tensor=object, nn=SimpleNamespace(Module=object)),
        "triton": triton,
        "triton.language": triton,
        "einops": SimpleNamespace(rearrange=None),
        "vllm.config": SimpleNamespace(get_current_vllm_config=lambda: config),
        "vllm.distributed": SimpleNamespace(
            get_tensor_model_parallel_world_size=lambda: 2
        ),
        "vllm.forward_context": SimpleNamespace(get_forward_context=None),
        "vllm.model_executor.layers.mamba.mamba_utils": SimpleNamespace(
            MambaStateDtypeCalculator=SimpleNamespace(
                gated_delta_net_state_dtype=state_dtype
            )
        ),
        "vllm.v1.attention.backend": SimpleNamespace(AttentionMetadata=object),
        "vllm.v1.attention.backends.gdn_attn": SimpleNamespace(
            GDNAttentionMetadata=object
        ),
        "atom.model_ops.fla_ops.chunk_vk": SimpleNamespace(
            chunk_gated_delta_rule_vk=None
        ),
        "atom.model_ops.fla_ops.fused_sigmoid_gating": SimpleNamespace(
            fused_sigmoid_gating_delta_rule_update=None
        ),
        "atom.model_ops.fla_ops.gdn_flydsl": SimpleNamespace(select_vllm_decode=select),
        "atom.model_ops.mamba_ops.causal_conv1d": SimpleNamespace(
            causal_conv1d_fn=None, causal_conv1d_update=None
        ),
    }

    def dependency(name, *args, **kwargs):
        return dependencies[name]

    loaded = _load_source(SOURCE, "_vllm_gdn_bind_probe", dependency, monkeypatch)
    bound = loaded.GatedDeltaNet(
        hidden_size=2048,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        key_dim=2048,
        value_dim=4096,
        dt_bias=SimpleNamespace(dtype="bias_dtype"),
        A_log=SimpleNamespace(dtype="log_dtype"),
        conv1d=None,
        activation=None,
    )
    assert dtype_calls == [("activation_dtype", "auto", "float32")]
    assert bindings == [
        {
            "head_k_dim": 128,
            "head_v_dim": 128,
            "activation_dtype": "activation_dtype",
            "state_dtype": "ssm_dtype",
            "dt_bias_dtype": "bias_dtype",
            "a_log_dtype": "log_dtype",
        }
    ]
    assert bound._flydsl_decode is kernel
