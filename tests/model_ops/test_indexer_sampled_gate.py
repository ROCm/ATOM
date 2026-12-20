# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSA_PREFILL_TOPK_SAMPLED's routing on CPU, against aiter's stand-ins:
which bands the sampled prefill top-k takes and what it asks aiter for. The
ids themselves are checked on the GPU
(tests/gpu/model_ops/test_indexer_sampled_topk.py)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def mods():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            ss=load("atom.model_ops.indexer.sampled_select"),
            score=load("atom.model_ops.indexer.score"),
        )


def plane(rows, width):
    return torch.empty(1).expand(rows, width)


def test_takes_tall_wide_eager_supported_bands(mods, monkeypatch):
    ss = mods.ss
    monkeypatch.setattr(ss, "_supports", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert ss.takes(plane(384, 81920), 2048)
    assert not ss.takes(plane(383, 81920), 2048)
    assert not ss.takes(plane(384, 81919), 2048)
    monkeypatch.setattr(ss, "_supports", lambda *a: False)
    assert not ss.takes(plane(512, 131072), 2048)
    monkeypatch.setattr(ss, "_supports", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not ss.takes(plane(512, 131072), 2048)


def test_stable_sampled_topk_asks_for_the_stable_ragged_select(mods, monkeypatch):
    seen = {}

    def sampled(scores, starts, ends, out, values, rows, pitch, stride1, **kw):
        seen.update(starts=starts.clone(), rows=rows, pitch=pitch, values=values)
        seen["kw"] = kw

    monkeypatch.setattr(mods.ss, "top_k_per_row_prefill_sampled", sampled)
    scores = torch.zeros(400, 8)
    mods.ss.stable_sampled_topk(scores, torch.ones(400, dtype=torch.int32), None, 2048)
    assert seen["rows"] == 400 and seen["pitch"] == 8 and seen["values"] is None
    assert seen["starts"].shape == (400,) and not seen["starts"].any()
    assert seen["kw"] == {"k": 2048, "ragged": True, "stable": True}


@pytest.mark.parametrize(
    "asked,stable,next_n,sampled",
    [
        (True, True, 1, True),
        (False, True, 1, False),
        (True, False, 1, False),
        (True, True, 2, False),
    ],
)
def test_score_topk_asks_only_for_stable_one_row_items(
    mods, monkeypatch, asked, stable, next_n, sampled
):
    """A TP=1 prefill (not stable) and multi-token items keep the one-block
    kernel whatever the caller asks: only the stable emit's ids are matched."""
    seen = []
    monkeypatch.setattr(mods.score, "_score_paged", lambda *args: seen.append(args))
    monkeypatch.setattr(mods.score, "_gather_split", lambda *args: None)
    rows = SimpleNamespace(
        split=SimpleNamespace(stripe=False),
        passes=None,
        concat=None,
        next_n=next_n,
        out_rows=4,
    )
    mods.score.score_topk(
        None,
        torch.zeros(4, 1),
        None,
        rows,
        topk=2048,
        stable=stable,
        out=torch.zeros(4, 2048, dtype=torch.int32),
        sampled_topk=asked,
    )
    assert [args[-1] for args in seen] == [sampled]


def test_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_DSA_PREFILL_TOPK_SAMPLED", raising=False)
    assert envs.ATOM_DSA_PREFILL_TOPK_SAMPLED is False
    monkeypatch.setenv("ATOM_DSA_PREFILL_TOPK_SAMPLED", "1")
    assert envs.ATOM_DSA_PREFILL_TOPK_SAMPLED is True
