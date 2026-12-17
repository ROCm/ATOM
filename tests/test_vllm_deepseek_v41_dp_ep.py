# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for DeepSeek-V4.1 vLLM plugin-mode DP+EP support."""

import importlib.abc
import importlib.machinery
import sys
import types

import numpy as np
import pytest


def _stub_vllm_modules(monkeypatch):
    class _StubMeta(type):
        def __getattr__(cls, attr):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return attr

    def _stub_getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        if attr == "eager_break_during_capture":
            return lambda fn: fn
        return _StubMeta(attr, (), {})

    class _VllmStubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            mod = types.ModuleType(spec.name)
            mod.__path__ = []
            mod.__getattr__ = _stub_getattr
            monkeypatch.setitem(sys.modules, spec.name, mod)
            return mod

        def exec_module(self, module):
            pass

    class _VllmStubFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == "vllm" or fullname.startswith("vllm."):
                return importlib.machinery.ModuleSpec(
                    fullname, _VllmStubLoader(), is_package=True
                )
            return None

    monkeypatch.setattr(sys, "meta_path", [_VllmStubFinder(), *sys.meta_path])


def _vllm_cfg(*, tp_size=1, dp_size=8, enable_ep=True):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            model="deepseek-ai/DeepSeek-V4.1-Flash",
            max_model_len=4096,
            trust_remote_code=True,
        ),
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=8192, max_num_seqs=16
        ),
        cache_config=types.SimpleNamespace(
            cache_dtype="fp8",
            block_size=16,
            num_gpu_blocks=1024,
            gpu_memory_utilization=0.9,
            enable_prefix_caching=False,
        ),
        parallel_config=types.SimpleNamespace(
            rank=0,
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            enable_expert_parallel=enable_ep,
            enable_dbo=False,
        ),
        compilation_config=types.SimpleNamespace(mode=0),
        quant_config=None,
        kv_transfer_config=None,
        speculative_config=None,
    )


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
def test_vllm_v41_dp_ep_enables_dp_attention(
    monkeypatch, v41, tp_size, dp_size, enable_ep, expected
):
    from aiter_stub import atom_under_stubs

    _stub_vllm_modules(monkeypatch)
    with atom_under_stubs() as load_mod:
        plugin_config = load_mod("atom.plugin.config")
        bridge = load_mod("atom.plugin.vllm.deepseek_v41_bridge")

        class _FakeConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class _FakeCompilationConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        fake_atom_config = types.ModuleType("atom.config")
        fake_atom_config.Config = _FakeConfig
        fake_atom_config.CompilationConfig = _FakeCompilationConfig
        monkeypatch.setitem(sys.modules, "atom.config", fake_atom_config)
        monkeypatch.setattr(bridge, "is_deepseek_v41_vllm_config", lambda _cfg: v41)
        monkeypatch.setattr(bridge, "v41_kv_cache_dtype", lambda _cfg: "fp8")

        cfg = plugin_config._generate_atom_config_from_vllm_config(
            _vllm_cfg(tp_size=tp_size, dp_size=dp_size, enable_ep=enable_ep)
        )
    assert cfg.enable_dp_attention is expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], True),
        ([16], True),
        ([16, 16, 16, 16, 16, 16, 16, 16], True),
        ([0, 0, 0, 0], True),
        ([16, 0, 16, 0], False),
        ([16, 16, 16, 15], False),
    ],
)
def test_running_tokens_are_unified_from_gathered_dp_ranks(
    monkeypatch, values, expected
):
    from aiter_stub import atom_under_stubs

    _stub_vllm_modules(monkeypatch)
    with atom_under_stubs() as load_mod:
        bridge = load_mod("atom.plugin.vllm.deepseek_v41_bridge")

    arr = np.asarray(values, dtype=np.int32)
    assert bridge._running_tokens_are_unified(arr) is expected
