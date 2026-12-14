# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU-only coverage for ATOM_DP_LM_HEAD_SHARD_MAX_ROWS: the DP-sharded decode
head serves a step only up to a padded height, above it the replicated head.

The verdict must stay DP-agreed (every rank the same answer, or the head's
fixed-size collectives deadlock), so it may read the DP-agreed padded height
(`running_tokens` under `running_tokens_are_unified`) and nothing per-rank.
"""

import pytest
import torch

embed_head = pytest.importorskip(
    "atom.model_ops.embed_head",
    reason="embed_head requires the Triton/AITER runtime",
    exc_type=ImportError,
)
from atom.utils import envs as envs_mod  # noqa: E402


class _Ctx:
    def __init__(self, *, running_tokens, scheduled_tokens=None, unified=True):
        self.is_draft = False
        self.is_prefill = False
        self.running_tokens_are_unified = unified
        self.running_tokens = running_tokens
        # per-rank, must not matter
        self.scheduled_tokens = (
            running_tokens if scheduled_tokens is None else scheduled_tokens
        )


class _FwdCtx:
    def __init__(self, context, dp_metadata=object()):
        self.context = context
        self.dp_metadata = dp_metadata


def _head():
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size = 1
    head.num_embeddings = 16
    head.dp_shards_vocab = True
    return head


def _install(monkeypatch, *, bound, ctx, mode="all2all"):
    monkeypatch.setattr(embed_head.envs, "ATOM_DP_LM_HEAD_SHARD_MAX_ROWS", bound)
    monkeypatch.setattr(embed_head.envs, "ATOM_DP_LM_HEAD_MODE", mode)
    monkeypatch.setattr(embed_head, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(embed_head, "get_forward_context", lambda: _FwdCtx(ctx))


@pytest.mark.parametrize("rows", [8, 64, 72, 256, 2048])
def test_no_bound_serves_every_height(monkeypatch, rows):
    ctx = _Ctx(running_tokens=rows)
    _install(monkeypatch, bound=0, ctx=ctx)
    assert _head()._can_use_dp_sharded_head(ctx) is True


@pytest.mark.parametrize(
    "rows,expect", [(8, True), (56, True), (64, True), (72, False), (128, False)]
)
def test_bound_is_inclusive(monkeypatch, rows, expect):
    ctx = _Ctx(running_tokens=rows)
    _install(monkeypatch, bound=64, ctx=ctx)
    assert _head()._can_use_dp_sharded_head(ctx) is expect


@pytest.mark.parametrize("own", [0, 8, 24, 72])
def test_verdict_ignores_the_rank_own_rows(monkeypatch, own):
    # Two ranks of one step: same padded height, different own rows -> same verdict.
    ctx = _Ctx(running_tokens=72, scheduled_tokens=own)
    _install(monkeypatch, bound=64, ctx=ctx)
    assert _head()._can_use_dp_sharded_head(ctx) is False
    ctx = _Ctx(running_tokens=64, scheduled_tokens=own)
    _install(monkeypatch, bound=64, ctx=ctx)
    assert _head()._can_use_dp_sharded_head(ctx) is True


def test_earlier_refusals_still_win(monkeypatch):
    # The bound only narrows: a ragged step, a draft, no DP metadata stay refused.
    ctx = _Ctx(running_tokens=8, unified=False)
    _install(monkeypatch, bound=64, ctx=ctx)
    assert _head()._can_use_dp_sharded_head(ctx) is False
    ctx = _Ctx(running_tokens=8)
    ctx.is_draft = True
    assert _head()._can_use_dp_sharded_head(ctx) is False
    ctx = _Ctx(running_tokens=8)
    monkeypatch.setattr(
        embed_head, "get_forward_context", lambda: _FwdCtx(ctx, dp_metadata=None)
    )
    assert _head()._can_use_dp_sharded_head(ctx) is False


def test_greedy_row_ids_follow_the_bound(monkeypatch):
    # Above the bound the verify takes the replicated head's logits (None here).
    ctx = _Ctx(running_tokens=72)
    _install(monkeypatch, bound=64, ctx=ctx)
    assert _head().dp_greedy_row_ids(torch.zeros(72, 4)) is None


@pytest.mark.parametrize("raw,expect", [(None, 0), ("0", 0), ("64", 64), ("-5", 0)])
def test_env_parsing(monkeypatch, raw, expect):
    if raw is None:
        monkeypatch.delenv("ATOM_DP_LM_HEAD_SHARD_MAX_ROWS", raising=False)
    else:
        monkeypatch.setenv("ATOM_DP_LM_HEAD_SHARD_MAX_ROWS", raw)
    assert envs_mod.environment_variables["ATOM_DP_LM_HEAD_SHARD_MAX_ROWS"]() == expect
