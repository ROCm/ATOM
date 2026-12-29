# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unified-attention prefill on a step with no scheduled sequence: an idle DP
rank's dummy step runs no attention and returns zeros.

The impl is made with ``__new__`` and given only what the method reads, and
``unified_attention`` is replaced by a recorder, so no device is needed."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS, H, D = 4, 2, 8


@pytest.fixture(scope="module")
def mha():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attention_mha")


def _impl(mha):
    impl = object.__new__(mha.PagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.kv_cache_dtype = "bf16"
    impl.sliding_window = -1
    impl.use_flash_layout = True
    impl.scale = D**-0.5
    impl.kv_scale = impl.sinks = None
    impl._reject_per_token_scales_on_unified = lambda *args: None
    return impl


def _ctx(scheduled_bs):
    metadata = SimpleNamespace(
        has_cached=False,
        cu_seqlens_q=torch.tensor([0, ROWS], dtype=torch.int32),
        context_lens=torch.tensor([ROWS], dtype=torch.int32),
        max_seqlen_q=ROWS,
        max_seqlen_k=ROWS,
        block_tables=None,
    )
    return SimpleNamespace(
        attn_metadata=metadata, context=SimpleNamespace(scheduled_bs=scheduled_bs)
    )


def _prefill(monkeypatch, mha, scheduled_bs, unified):
    monkeypatch.setenv("ATOM_USE_UNIFIED_ATTN", "1" if unified else "0")
    calls = []
    monkeypatch.setattr(
        mha, "unified_attention", lambda *args, **kwargs: calls.append(kwargs)
    )
    q = torch.randn(ROWS, H, D)
    k, v = torch.randn(ROWS, 1, D), torch.randn(ROWS, 1, D)
    out = _impl(mha).prefill_attention_triton(
        q, k, v, "k_cache", "v_cache", None, None, _ctx(scheduled_bs)
    )
    return q, out, calls


@pytest.mark.parametrize("unified", [False, True])
def test_an_idle_dp_rank_runs_no_attention_and_returns_zeros(monkeypatch, mha, unified):
    q, out, calls = _prefill(monkeypatch, mha, 0, unified)

    assert calls == []
    assert out.shape == q.shape
    assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("unified", [False, True])
def test_a_scheduled_prefill_attends_its_sequences(monkeypatch, mha, unified):
    q, out, calls = _prefill(monkeypatch, mha, 1, unified)

    ((kwargs),) = calls
    assert kwargs["seqused_k"].tolist() == [ROWS]
    assert kwargs["cu_seqlens_q"].tolist() == [0, ROWS]
    assert out.shape == q.shape
