# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Real MLAAttention layers on the CPU, against the stand-in AITER: what
conftest's ``aiter_shape`` / ``native`` fixtures set up, and the layer and
configuration helpers the MLA decode tests build on.

aiter's get_mla_decode_shape_support needs the device (or its JIT modules) to
answer, so ``aiter_shape`` replaces it by a fake that records ATOM's call and
returns the answer a test asks for."""

from types import SimpleNamespace

import torch
from aiter_stub import atom_under_stubs
from torch import nn

from atom import config as atom_config_module
from atom.plugin import prepare

with atom_under_stubs() as load:
    attention_mla = load("atom.model_ops.attention_mla")
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
dtypes = attention_mla.dtypes

FP8 = torch.float8_e4m3fn
MLAAttention = attention_mla.MLAAttention


class _AiterShapeSupport:
    """Fake get_mla_decode_shape_support: answers ``native`` / ``supported``
    for every shape and records each call."""

    def __init__(self):
        self.native = True
        self.supported = True
        self.calls = []

    def __call__(self, num_heads, max_seqlen_qo, q_dtype, kv_dtype, **kwargs):
        self.calls.append(((num_heads, max_seqlen_qo, q_dtype, kv_dtype), kwargs))
        # The two fields of aiter's MlaDecodeShapeSupport that ATOM reads.
        return SimpleNamespace(native=self.native, supported=self.supported)


def fake_shape_support(monkeypatch):
    """conftest's ``aiter_shape``: the fake, set in place of aiter's."""
    fake = _AiterShapeSupport()
    monkeypatch.setattr(attention_mla, "get_mla_decode_shape_support", fake)
    return fake


def native_config(monkeypatch):
    """conftest's ``native``: native ATOM on a rank with 12 heads (96 at
    tp8), an fp8 KV cache, no indexer, no DCP and the Kimi-K3 interactive
    band's DSpark 7 (an 8-token verify), where aiter reports 12 heads native:
    the configuration the 12-head decode is for. Tests change one thing each."""
    cfg = SimpleNamespace(
        kv_cache_dtype="fp8",
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        decode_context_parallel_size=1,
        kv_cache_block_size=1,
        hf_config=SimpleNamespace(num_attention_heads=96, kv_lora_rank=512),
        enable_tbo=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        dcp_config=SimpleNamespace(
            enable_query_replication=False,
            enable_project_before_merge=False,
            comm_backend="ag",
        ),
    )
    monkeypatch.setattr(atom_config_module, "_current_atom_config", cfg)
    monkeypatch.setattr(prepare, "_CURRENT_FRAMEWORK", "atom")
    monkeypatch.setattr(
        attention_mla, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(attention_mla, "dcp_persistent_supported", lambda: True)
    monkeypatch.setattr(attention_mla, "dcp_prefill_merge_bf16_ok", lambda: True)
    # The stand-in AITER names no fp8 for the arch; pin e4m3fn.
    monkeypatch.setitem(dtypes.d_dtypes, "fp8", FP8)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    for name in ("ATOM_USE_TRITON_MLA", "ATOM_MLA_KV_SHUFFLED", "ATOM_MLA_PAGE_SIZE"):
        monkeypatch.delenv(name, raising=False)
    return cfg


def _layer(cfg, *, sparse=False, num_heads=12, **kwargs):
    modules = attention_mla.MLAModules(
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
        rotary_emb=None,
        q_proj=nn.Linear(1, 1),
        kv_b_proj=nn.Linear(1, 1),
        o_proj=nn.Identity(),
        indexer=None,
        is_sparse=sparse,
        topk_tokens=2048 if sparse else None,
    )
    return MLAAttention(
        num_heads, 576, 1.0, 1, cfg.kv_cache_dtype, 0, modules, **kwargs
    )


def _set(monkeypatch, cfg, change, aiter_shape=None):
    if change == "aiter folds 12":
        aiter_shape.native = False
    elif change == "aiter has no kernel":
        aiter_shape.supported = False
    elif change == "aiter cannot tell":
        aiter_shape.supported = None
    elif change == "page size 64":
        monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "64")
        cfg.kv_cache_block_size = 64
    elif change == "bf16 kv":
        cfg.kv_cache_dtype = "bf16"
    elif change == "triton mla":
        monkeypatch.setenv("ATOM_USE_TRITON_MLA", "1")
    elif change == "dp2":
        monkeypatch.setattr(
            attention_mla, "get_dp_group", lambda: SimpleNamespace(world_size=2)
        )
    elif change == "dp2, no dpa persistent":
        _set(monkeypatch, cfg, "dp2")
        monkeypatch.setattr(
            attention_mla, "supports_dpa_persistent_mode", lambda *a, **k: False
        )
    elif change == "indexer":
        cfg.hf_config.index_topk = 2048
    elif change.startswith("qlen "):
        qlen = int(change.split()[1])
        cfg.speculative_config = (
            SimpleNamespace(num_speculative_tokens=qlen - 1) if qlen > 1 else None
        )
    elif change == "vllm":
        monkeypatch.setattr(prepare, "_CURRENT_FRAMEWORK", "vllm")
    elif change != "none":
        raise AssertionError(change)
