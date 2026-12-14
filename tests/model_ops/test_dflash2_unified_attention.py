# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib
import runpy
from pathlib import Path
from types import ModuleType

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "atom" / "model_ops" / "dflash2_attention.py"


@pytest.mark.parametrize("sliding_window", [2048, 0])
@pytest.mark.parametrize("proposals", [1, 3, 7])
def test_adapter_routes_dynamic_block_metadata_to_unified_attention(
    monkeypatch, proposals, sliding_window
):
    calls = []
    module = ModuleType("aiter.ops.unified_attention")

    def unified_attention(**kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    module.unified_attention = unified_attention
    monkeypatch.setattr(importlib, "import_module", lambda name: module)
    namespace = runpy.run_path(str(ADAPTER))

    query_width = proposals + 1
    batch = 3
    query = torch.randn(batch * query_width, 8, 64, dtype=torch.bfloat16)
    k_cache = torch.randn(11, 16, 2, 64, dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.arange(12, dtype=torch.int32).view(batch, 4)
    kv_lens = torch.tensor(
        [31 + query_width, 45 + query_width, 52 + query_width],
        dtype=torch.int32,
    )
    query_start_loc = torch.arange(
        0, (batch + 1) * query_width, query_width, dtype=torch.int32
    )
    k_descale = torch.ones(1, dtype=torch.float32)
    v_descale = torch.ones(1, dtype=torch.float32)

    actual = namespace["dflash2_paged_block_attention"](
        query,
        k_cache,
        v_cache,
        block_tables,
        kv_lens,
        query_start_loc,
        query_width,
        int(kv_lens.max()),
        k_descale,
        v_descale,
        16,
        sliding_window,
    )

    assert actual.shape == query.shape
    assert actual.dtype == query.dtype
    assert len(calls) == 1
    call = calls[0]
    assert call["q"] is query
    assert call["k"] is k_cache
    assert call["v"] is v_cache
    assert call["out"] is actual
    assert call["cu_seqlens_q"] is query_start_loc
    assert call["max_seqlen_q"] == query_width
    assert call["seqused_k"] is kv_lens
    if sliding_window:
        assert call["max_seqlen_k"] == sliding_window + query_width - 1
        assert call["window_size"] == (sliding_window - 1, 0)
    else:
        assert call["max_seqlen_k"] == int(kv_lens.max())
        assert call["window_size"] == (-1, -1)
    assert call["softmax_scale"] == pytest.approx(64**-0.5)
    assert call["causal"] is True
    assert call["block_table"] is block_tables
    assert call["softcap"] == 0.0
    assert call["q_descale"] is None
    assert call["k_descale"] is k_descale
    assert call["v_descale"] is v_descale
    assert call["equal_seqlen_q"] is True
    assert call["bidirectional_query_block"] is True


def test_adapter_rejects_nonuniform_runtime_width_metadata(monkeypatch):
    module = ModuleType("aiter.ops.unified_attention")
    module.unified_attention = lambda **kwargs: kwargs["out"]
    monkeypatch.setattr(importlib, "import_module", lambda name: module)
    namespace = runpy.run_path(str(ADAPTER))

    query = torch.randn(7, 8, 64, dtype=torch.bfloat16)
    cache = torch.randn(4, 16, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="uniform active query width"):
        namespace["dflash2_paged_block_attention"](
            query,
            cache,
            cache,
            torch.zeros(2, 2, dtype=torch.int32),
            torch.tensor([19, 20], dtype=torch.int32),
            torch.tensor([0, 3, 7], dtype=torch.int32),
            4,
            20,
            torch.ones(1),
            torch.ones(1),
            16,
            2048,
        )


def test_glm53_h4096_32q_8kv_d128_routes_to_unified_attention(monkeypatch):
    calls = []
    module = ModuleType("aiter.ops.unified_attention")

    def unified_attention(**kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    module.unified_attention = unified_attention
    monkeypatch.setattr(importlib, "import_module", lambda name: module)
    namespace = runpy.run_path(str(ADAPTER))

    query_width, batch = 8, 2
    query = torch.randn(batch * query_width, 32, 128, dtype=torch.bfloat16)
    k_cache = torch.randn(9, 64, 8, 128, dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    cu = torch.tensor([0, 8, 16], dtype=torch.int32)
    lengths = torch.tensor([40, 56], dtype=torch.int32)
    output = namespace["dflash2_paged_block_attention"](
        query,
        k_cache,
        v_cache,
        torch.arange(4, dtype=torch.int32).view(batch, 2),
        lengths,
        cu,
        query_width,
        56,
        torch.ones(1),
        torch.ones(1),
        64,
        2048,
    )

    assert output.shape == (batch * query_width, 32, 128)
    assert calls[0]["q"].shape[-2:] == (32, 128)
    assert calls[0]["k"].shape[-2:] == (8, 128)
    assert calls[0]["max_seqlen_q"] == 8
    assert calls[0]["bidirectional_query_block"] is True


def test_deleted_standalone_attention_api_is_not_referenced():
    stale = "paged_" + "sliding_block_attention"
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".md"}:
            continue
        assert stale not in path.read_text(encoding="utf-8"), path
