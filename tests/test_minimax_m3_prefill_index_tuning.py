# SPDX-License-Identifier: MIT
"""MiniMax-M3 prefill indexer launch tuning by env: the Triton selector's tile
cap (``ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K``; unset, the MI455X tuning) and the
fused op's ``key=int`` options. Neither changes the selection. Plain Python:
the kernels are stand-ins."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from conftest import gpu_stack_import

m = gpu_stack_import("atom.model_ops.minimax_m3.index_topk")

D, PAGE, TOPK = 128, 128, 16
TILE = "ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K"
AITER_OP = "aiter.ops.flydsl.index_score_prefill"


@pytest.fixture
def aiter_scorer(monkeypatch):
    """Stand-in for aiter's prefill scorer module: records each launch."""
    calls = []
    mod = types.ModuleType(AITER_OP)
    mod.index_score_prefill_nvfp4_supported = lambda *a: True
    mod.index_score_prefill_nvfp4 = lambda *a, **kw: calls.append((a, kw))
    monkeypatch.setitem(sys.modules, AITER_OP, mod)
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL", "1")
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS", "1")
    return calls


def _prefill(monkeypatch):
    """One prefill through `minimax_m3_index_topk` with the Triton kernels
    replaced; returns the selector launch's (block_size_k, num_warps)."""
    selected = []
    monkeypatch.setattr(m, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(m, "_compute_units", lambda device_index: 256)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(m, "_launch_select", lambda *a, **kw: selected.append((a, kw)))
    rows, heads, cached = 300, 4, 200000
    blocks = -(-(cached + rows) // PAGE)
    q = torch.zeros(rows, heads, D, dtype=torch.bfloat16)
    payload = torch.zeros(blocks, PAGE, D // 2, dtype=torch.uint8)
    scale = torch.zeros(blocks, PAGE, D // 16, dtype=torch.uint8)
    out = m.minimax_m3_index_topk(
        q,
        payload,
        torch.arange(blocks, dtype=torch.int32).view(1, blocks),
        torch.tensor([0, rows], dtype=torch.int32),
        torch.tensor([cached + rows], dtype=torch.int32),
        torch.tensor([cached], dtype=torch.int32),
        rows,
        cached + rows,
        TOPK,
        0,
        1,
        heads,
        D**-0.5,
        index_kv_scale=scale,
    )
    assert out.shape == (heads, rows, TOPK)
    ((_, kw),) = selected
    return kw["block_size_k"], kw["num_warps"]


def test_unset_is_the_tuned_tile(monkeypatch, aiter_scorer):
    monkeypatch.delenv(TILE, raising=False)
    assert _prefill(monkeypatch) == (256, m.PREFILL_TOPK_NUM_WARPS)
    ((args, kw),) = aiter_scorer
    assert kw == {} and len(args) == 11


def test_the_selector_gets_the_tile_asked_for(monkeypatch, aiter_scorer):
    monkeypatch.setenv(TILE, "1024")
    assert _prefill(monkeypatch) == (1024, m.PREFILL_TOPK_NUM_WARPS)


@pytest.mark.parametrize(
    "arch,cap,max_block,want",
    [
        ("gfx950", None, 1, 128),
        ("gfx950", None, 600, 1024),
        ("gfx950", None, 5000, 1024),
        ("gfx950", "", 5000, 1024),  # empty: unset
        ("gfx1250", None, 1, 128),
        ("gfx1250", None, 200, 256),
        ("gfx1250", None, 5000, 256),
        ("gfx950", "256", 1, 128),
        ("gfx950", "256", 200, 256),
        ("gfx950", "256", 5000, 256),
        ("gfx1250", "128", 5000, 128),
        ("gfx1250", "1024", 5000, 1024),
        ("gfx950", "4096", 5000, 4096),
    ],
)
def test_tile_cap(monkeypatch, arch, cap, max_block, want):
    if cap is None:
        monkeypatch.delenv(TILE, raising=False)
    else:
        monkeypatch.setenv(TILE, cap)
    assert m._prefill_topk_block_size_k(arch, max_block) == want


@pytest.mark.parametrize("cap", ["0", "64", "300", "-256"])
def test_a_tile_cap_the_kernel_cannot_sort_raises(monkeypatch, cap):
    monkeypatch.setenv(TILE, cap)
    with pytest.raises(ValueError):
        m._prefill_topk_block_size_k("gfx1250", 5000)


def test_score_opts_parse():
    assert m._flydsl_prefill_topk_opts("") == ()
    assert m._flydsl_prefill_topk_opts(" , ") == ()
    assert m._flydsl_prefill_topk_opts("chunk_blocks=64") == (("chunk_blocks", 64),)
    for bad in ("chunk_blocks", "chunk_blocks=wide", "128"):
        with pytest.raises(ValueError):
            m._flydsl_prefill_topk_opts(bad)


SCORE_FLAG = "ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL"


def _triton_scorer(monkeypatch):
    launched = []

    class Launch:
        def __getitem__(self, grid):
            return lambda *a, **k: launched.append(grid)

    monkeypatch.setattr(m, "_index_block_score_kernel", Launch())
    return launched


def test_the_flydsl_scorer_is_on_by_default(monkeypatch, aiter_scorer):
    monkeypatch.delenv(SCORE_FLAG, raising=False)
    triton_launches = _triton_scorer(monkeypatch)
    _prefill(monkeypatch)
    assert len(aiter_scorer) == 1 and not triton_launches


def test_off_keeps_the_triton_scorer(monkeypatch, aiter_scorer):
    monkeypatch.setenv(SCORE_FLAG, "0")
    monkeypatch.setitem(sys.modules, AITER_OP, None)  # not even imported
    triton_launches = _triton_scorer(monkeypatch)
    _prefill(monkeypatch)
    assert len(triton_launches) == 1 and not aiter_scorer
