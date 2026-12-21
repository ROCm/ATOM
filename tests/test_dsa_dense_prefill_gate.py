# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""When the FP8 prefill plan goes dense (`ATOM_DSA_PREFILL_DENSE_HIP`).

`_plan_concat_passes` lists each pass's requests (`ConcatPass.requests`), the
plan the dense HIP scorer runs, only with the flag set, every row on this rank
(a DCP group of one, no PCP split), a request of
`ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS` keys and an indexer shape aiter's HIP
kernel serves. Any one of them missing plans the packed path, the default. The
builder decides the flag, the DCP group and the kernel once
(`_dense_prefill_min_keys`), so a default step reads one attribute.

The planner runs unbound of `__init__` on a builder carrying only what it reads,
so the code under test is the shipped code. `aiter_mla` is loaded against
AITER's stand-ins on a host without a GPU (the CPU job), and with the real AITER
on a GPU host; aiter's kernel probe is stood in either way.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS, KEYS = (4, 3), (1000, 20000)  # a short request, and one past 16384 keys


@pytest.fixture
def mods(monkeypatch):
    with atom_without_aiter() as load:
        mla = load("atom.model_ops.attentions.aiter_mla")
        score = load("atom.model_ops.indexer.score")
        monkeypatch.setattr(score, "dense_hip_supported", lambda heads, dim: True)
        monkeypatch.setattr(mla, "get_pcp_world_size", lambda: 2)
        monkeypatch.setattr(mla, "get_pcp_rank", lambda: 0)
        monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP", "1")
        monkeypatch.delenv("ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS", raising=False)
        yield SimpleNamespace(mla=mla, score=score)


def _builder(mla, dcp=1):
    cu_q = np.concatenate([[0], np.cumsum(ROWS)]).astype(np.int32)
    cu_k = np.concatenate([[0], np.cumsum(KEYS)]).astype(np.int32)
    var = {
        "cu_seqlens_q": SimpleNamespace(np=cu_q),
        "cu_seqlens_k": SimpleNamespace(np=cu_k),
        "index_logits_offsets": SimpleNamespace(np=np.zeros(sum(ROWS), np.int32)),
    }
    b = mla.AiterMLAMetadataBuilder.__new__(mla.AiterMLAMetadataBuilder)
    b.model_runner = SimpleNamespace(
        forward_vars=var,
        config=SimpleNamespace(hf_config=SimpleNamespace(index_head_dim=128)),
    )
    b.index_n_heads = 32
    b.dcp_rank, b.dcp_world_size = 0, dcp
    b.index_prefill_key_workspace = SimpleNamespace(capacity=1 << 20)
    b.index_logits_workspace = SimpleNamespace(capacity=1 << 24)
    return b


def _plan(builder, pcp_split=False):
    """The builder's passes over the two requests (under a PCP split of two,
    rank 0's rows)."""
    ends = np.concatenate(
        [np.arange(k - r, k, dtype=np.int32) + 1 for r, k in zip(ROWS, KEYS)]
    )
    if pcp_split:
        padded = np.zeros(-(-len(ends) // 2) * 2, np.int32)
        padded[: len(ends)] = ends
        ends = padded[0::2]
    group = SimpleNamespace(set_counts=lambda counts: None)
    return builder._plan_concat_passes(len(ROWS), ends, pcp_split, True, group, "")


def _dense(passes):
    return any(p.requests for p in passes)


def test_every_condition_held_lists_each_requests_rows_and_keys(mods):
    passes = _plan(_builder(mods.mla))
    assert [p.requests for p in passes] == [((0, 4, 0, 1000), (4, 7, 1000, 21000))]


def test_flag_off_plans_packed(mods, monkeypatch):
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP", "0")
    assert not _dense(_plan(_builder(mods.mla)))


def test_pcp_split_plans_packed(mods):
    assert not _dense(_plan(_builder(mods.mla), pcp_split=True))


def test_dcp_group_plans_packed(mods):
    assert not _dense(_plan(_builder(mods.mla, dcp=2)))


@pytest.mark.parametrize("min_keys,dense", [(20000, True), (20001, False)])
def test_a_step_dense_only_from_a_request_of_min_keys(
    mods, monkeypatch, min_keys, dense
):
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS", str(min_keys))
    assert _dense(_plan(_builder(mods.mla))) is dense


def test_a_shape_aiter_does_not_serve_plans_packed(mods, monkeypatch):
    monkeypatch.setattr(mods.score, "dense_hip_supported", lambda heads, dim: False)
    assert not _dense(_plan(_builder(mods.mla)))


def test_the_builder_decides_the_flag_once(mods, monkeypatch):
    """The flag, the DCP group and the kernel are read on the first plan and
    kept: a default step pays one attribute read, not an environment lookup."""
    builder = _builder(mods.mla)
    assert _dense(_plan(builder))
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP", "0")
    assert _dense(_plan(builder))
    assert not _dense(_plan(_builder(mods.mla)))


def _score_with_plan(score, monkeypatch, requests, *, stable, dense_ok=True):
    """`score_topk` on a plan whose first pass lists `requests`; which of the
    dense and the packed scorer ran."""
    ran = []
    monkeypatch.setattr(
        score,
        "_score_concat_passes_dense",
        lambda *a: ran.append("dense") or dense_ok,
    )
    monkeypatch.setattr(score, "_score_concat_passes", lambda *a: ran.append("packed"))
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP_CHECK", "0")
    rows = SimpleNamespace(
        split=SimpleNamespace(stripe=False),
        passes=(SimpleNamespace(requests=requests),),
        out_rows=4,
    )
    out = torch.empty(4, 8, dtype=torch.int32)
    score.score_topk(
        None, torch.empty(4, 1), None, rows, topk=8, stable=stable, out=out
    )
    return ran


DENSE_PLAN = ((0, 4, 0, 20000),)


def test_a_stable_top_k_never_takes_the_dense_path(mods, monkeypatch):
    """TP > 1 asks for a stable top-k; the dense one is not stable, so the
    packed path runs even when the plan lists requests."""
    assert _score_with_plan(mods.score, monkeypatch, DENSE_PLAN, stable=True) == [
        "packed"
    ]


def test_a_dense_plan_takes_the_dense_path(mods, monkeypatch):
    assert _score_with_plan(mods.score, monkeypatch, DENSE_PLAN, stable=False) == [
        "dense"
    ]


def test_a_packed_plan_never_calls_the_dense_path(mods, monkeypatch):
    """The default plan lists no requests: the dense code is not called."""
    assert _score_with_plan(mods.score, monkeypatch, (), stable=False) == ["packed"]


def test_a_dense_step_the_scorer_declines_falls_back_to_packed(mods, monkeypatch):
    ran = _score_with_plan(
        mods.score, monkeypatch, DENSE_PLAN, stable=False, dense_ok=False
    )
    assert ran == ["dense", "packed"]
