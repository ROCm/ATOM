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
    ("values", "any_prefill", "expected"),
    [
        ([], False, True),
        ([16], False, True),
        ([16], True, True),
        ([16, 16, 16, 16, 16, 16, 16, 16], False, True),
        ([16, 16, 16, 16], True, False),
        ([0, 0, 0, 0], False, True),
        ([16, 0, 16, 0], False, False),
        ([16, 16, 16, 15], False, False),
    ],
)
def test_running_tokens_are_unified_from_gathered_dp_ranks(
    monkeypatch, values, any_prefill, expected
):
    from aiter_stub import atom_under_stubs

    _stub_vllm_modules(monkeypatch)
    with atom_under_stubs() as load_mod:
        bridge = load_mod("atom.plugin.vllm.deepseek_v41_bridge")

    arr = np.asarray(values, dtype=np.int32)
    assert (
        bridge._running_tokens_are_unified(arr, any_rank_has_prefill=any_prefill)
        is expected
    )


@pytest.mark.parametrize(
    ("peer_tokens", "peer_prefill", "local_state", "expected_unified"),
    [
        ([16, 16], [0, 0], "decode", True),
        ([16, 16], [0, 1], "decode", False),
        ([16, 0], [0, 0], "decode", False),
        ([16, 16], [1, 1], "prefill", False),
    ],
)
def test_forward_context_publishes_unified_flag_and_single_dp_collective(
    monkeypatch, peer_tokens, peer_prefill, local_state, expected_unified
):
    import torch
    import torch.distributed as dist
    from aiter_stub import atom_under_stubs

    _stub_vllm_modules(monkeypatch)
    with atom_under_stubs() as load_mod:
        bridge = load_mod("atom.plugin.vllm.deepseek_v41_bridge")

        reduce_calls = []

        def fake_all_reduce(tensor, group=None):
            reduce_calls.append(tensor.numel())
            tensor[:-1].copy_(torch.tensor(peer_tokens, dtype=torch.int32))
            tensor[-1] = sum(peer_prefill)

        monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
        import aiter.dist.parallel_state as ps

        monkeypatch.setattr(
            ps, "get_dp_group", lambda: types.SimpleNamespace(cpu_group="dp_cpu")
        )

        captured_ctx = {}

        def fake_set_forward_context(**kwargs):
            captured_ctx.update(kwargs)

        import atom.utils.forward_context as fc

        monkeypatch.setattr(fc, "set_forward_context", fake_set_forward_context)
        monkeypatch.setattr(fc, "reset_forward_context", lambda: None)

        step = types.SimpleNamespace(
            running_bs=len(peer_tokens),
            running_tokens=peer_tokens[0],
            scheduled_bs=1,
            scheduled_tokens=peer_tokens[0],
        )
        metadata = types.SimpleNamespace(
            state=types.SimpleNamespace(value=local_state),
            step=step,
            positions=torch.zeros(peer_tokens[0], dtype=torch.long),
        )
        builder = types.SimpleNamespace(
            consume_staged_step=lambda: metadata,
            stage_dummy_step=lambda *a, **kw: metadata,
        )
        atom_config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                data_parallel_size=len(peer_tokens),
                data_parallel_rank=0,
            )
        )
        vllm_config = types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={})
        )
        input_ids = torch.zeros(peer_tokens[0], dtype=torch.long)
        positions = torch.zeros(peer_tokens[0], dtype=torch.long)

        prepared = types.SimpleNamespace(
            metadata=metadata,
            positions=positions,
            running_bs=len(peer_tokens),
            running_tokens=peer_tokens[0],
            dummy=False,
        )
        monkeypatch.setattr(
            bridge, "_v41_prepared_for_this_step", lambda _layer: prepared
        )

        with bridge.atom_deepseek_v41_forward_context(
            atom_config=atom_config,
            builder=builder,
            input_ids=input_ids,
            positions=positions,
            vllm_config=vllm_config,
        ):
            pass

    assert len(reduce_calls) == 1
    assert captured_ctx["context"].running_tokens_are_unified is expected_unified
    assert captured_ctx["running_tokens_per_dp_rank"].tolist() == peer_tokens
