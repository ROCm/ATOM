# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pins for SGLang 1.0.0 ABI gaps that broke MiniMax / DeepSeek-V4 accuracy.

Calls the draft-extend builders and the DeepSeek-V4 proxy with stubs so a
wrong plan/runner_ids value fails even when the spelling still matches.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
_FULL_ATTN = (
    REPO / "atom" / "plugin" / "sglang" / "attention_backend" / "full_attention"
)
BACKEND = _FULL_ATTN / "full_attention_backend.py"


def _load_forward_metadata():
    """Load ForwardMetadata without importing full_attention/__init__.py."""
    path = _FULL_ATTN / "metadata.py"
    spec = importlib.util.spec_from_file_location("atom_abi_pin_forward_metadata", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.ForwardMetadata


ForwardMetadata = _load_forward_metadata()


def _method_source(method_name: str) -> str:
    text = BACKEND.read_text(encoding="utf-8")
    marker = f"    def {method_name}("
    start = text.index(marker)
    rest = text[start:]
    lines = rest.splitlines()
    body = [lines[0].removeprefix("    ")]
    for line in lines[1:]:
        if line.startswith(("    def ", "class ")):
            break
        body.append(line.removeprefix("    "))
    return "\n".join(body)


def _bind_draft_extend(name: str):
    """Load one draft-extend method without importing aiter-heavy backend."""
    source = "\n".join(
        [
            "import torch",
            "from types import SimpleNamespace",
            "from atom_abi_pin_forward_metadata import ForwardMetadata",
            "_sglang_aiter = SimpleNamespace(_use_mla_ps_kernel=False)",
            "",
            _method_source(name),
            "",
        ]
    )
    with tempfile.NamedTemporaryFile(
        "w", suffix=f"_{name}.py", delete=False, encoding="utf-8"
    ) as handle:
        handle.write(source)
        path = Path(handle.name)
    spec = importlib.util.spec_from_file_location(f"atom_abi_pin_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    runner_ids = object()
    backend = SimpleNamespace(
        runner_ids=runner_ids,
        kv_last_page_len=torch.zeros(8, dtype=torch.int32),
    )
    backend._max_len = lambda self_cpu, self_gpu: 1
    return types.MethodType(getattr(mod, name), backend), backend


def _stub_spec_info(*, accept_length=None, num_accept_tokens=None):
    calls = []

    def generate_attn_arg_prefill(**kwargs):
        calls.append(kwargs)
        indptr = torch.zeros(2, dtype=torch.int32)
        indices = torch.zeros(1, dtype=torch.int32)
        qo = torch.zeros(2, dtype=torch.int32)
        mask = torch.zeros(1, dtype=torch.bool)
        return indices, indptr, qo, mask

    spec = SimpleNamespace(
        generate_attn_arg_prefill=generate_attn_arg_prefill,
        num_tokens_per_req=1,
        accept_length=accept_length,
        num_accept_tokens=(
            num_accept_tokens
            if num_accept_tokens is not None
            else torch.ones(1, dtype=torch.int32)
        ),
    )
    return spec, calls


def test_draft_extend_v2_mha_forwards_runner_ids_and_iteration_ids():
    """MiniMax EAGLE3 died on missing kv_index_translator (0.5.x API)."""
    method, backend = _bind_draft_extend("_init_draft_extend_v2_mha")
    spec, calls = _stub_spec_info()
    plan = object()
    forward_batch = SimpleNamespace(
        spec_info=spec,
        req_pool_indices=torch.zeros(1, dtype=torch.int32),
        seq_lens=torch.ones(1, dtype=torch.int32),
        seq_lens_sum=1,
        seq_lens_cpu=torch.ones(1, dtype=torch.int32),
        iteration_ids=plan,
    )
    method(1, forward_batch)
    assert len(calls) == 1
    assert calls[0]["runner_ids"] is backend.runner_ids
    assert calls[0]["plan"] is plan
    assert "kv_index_translator" not in calls[0]
    assert "kv_loc_plan" not in calls[0]
    assert isinstance(backend.forward_metadata, ForwardMetadata)


def test_draft_extend_mha_and_mla_forward_runner_ids():
    for name in ("_init_draft_extend_mha", "_init_draft_extend_mla"):
        method, backend = _bind_draft_extend(name)
        spec, calls = _stub_spec_info(
            accept_length=torch.ones(1, dtype=torch.int32),
        )
        plan = object()
        forward_batch = SimpleNamespace(
            spec_info=spec,
            req_pool_indices=torch.zeros(1, dtype=torch.int32),
            seq_lens=torch.ones(1, dtype=torch.int32),
            seq_lens_sum=1,
            seq_lens_cpu=torch.ones(1, dtype=torch.int32),
            extend_seq_lens_cpu=torch.ones(1, dtype=torch.int32),
            extend_seq_lens=torch.ones(1, dtype=torch.int32),
            iteration_ids=plan,
            kv_loc_plan=None,
        )
        method(1, forward_batch)
        assert len(calls) == 1
        assert calls[0]["runner_ids"] is backend.runner_ids
        assert calls[0]["plan"] is plan
        assert "req_to_token" not in calls[0]


def test_dsv4_proxy_request_window_memory_and_clear(monkeypatch):
    """DeepSeek-V4-Pro died when reset_request_rows / verify missed ABI attrs."""
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        bridge = load("atom.plugin.sglang.deepseek_v4_bridge")
        monkeypatch.setattr(bridge, "_resolve_sglang_spec_steps", lambda: 0)
        pool = bridge.ATOMDeepSeekV4ProxyKVPool(
            max_num_reqs=1,
            swa_size=128,
            c4_size=1,
            c128_size=1,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            page_size=128,
            swa_page_size=128,
            dtype=torch.bfloat16,
            layer_num=0,
            device="cpu",
            compression_ratios=[],
        )
        assert pool.request_window is None
        assert pool.request_window_memory is None
        pool.clear_unaccepted_c128_draft_states(
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            1,
        )


def test_dsv41_proxy_exposes_request_window_memory_none(monkeypatch):
    """V4.1 pool must publish the same 1.0.0 reset_request_rows ABI field."""
    from aiter_stub import atom_under_stubs

    base = ModuleType("sglang.srt.mem_cache.base_swa_memory_pool")
    base.BaseSWAKVPool = object
    for name, mod in (
        ("sglang", ModuleType("sglang")),
        ("sglang.srt", ModuleType("sglang.srt")),
        ("sglang.srt.mem_cache", ModuleType("sglang.srt.mem_cache")),
        ("sglang.srt.mem_cache.base_swa_memory_pool", base),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    with atom_under_stubs() as load:
        bridge = load("atom.plugin.sglang.deepseek_v41_bridge")
        cls = bridge._make_proxy_pool_cls()
        assert cls.request_window is None
        assert cls.request_window_memory is None
