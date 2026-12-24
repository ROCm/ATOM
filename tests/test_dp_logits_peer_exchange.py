# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for ParallelLMHead._dp_sharded_logits peer-exchange fast path and fallback."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter, importable

eh_mod = None


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global eh_mod
    if importable("aiter"):
        from atom.model_ops import embed_head

        eh_mod = embed_head
        yield
    else:
        with atom_without_aiter() as load:
            eh_mod = load("atom.model_ops.embed_head")
            yield


def test_dp_sharded_logits_peer_exchange_and_fallback(monkeypatch):
    monkeypatch.setattr(eh_mod.envs, "ATOM_USE_CUSTOM_ALL_GATHER", True)
    monkeypatch.setattr(eh_mod.envs, "ATOM_DP_LOGITS_PEER_EXCHANGE", True)

    ws = 4
    vshard = 64
    vocab = ws * vshard
    dim = 32
    max_rows = 8
    local_rows = 5
    dp_rank = 2

    weight = torch.randn((vocab, dim), dtype=torch.bfloat16)
    x = torch.randn((local_rows, dim), dtype=torch.bfloat16)
    peer_xs = [torch.randn((max_rows, dim), dtype=torch.bfloat16) for _ in range(ws)]
    x_padded = torch.cat(
        [x, torch.zeros((max_rows - local_rows, dim), dtype=torch.bfloat16)], dim=0
    )
    peer_xs[dp_rank] = x_padded
    all_x = torch.cat(peer_xs, dim=0)
    all_shards = [all_x @ weight[p * vshard : (p + 1) * vshard].T for p in range(ws)]
    expected_2d = torch.cat(all_shards, dim=1)[
        dp_rank * max_rows : dp_rank * max_rows + local_rows
    ]
    expected_3d = expected_2d.unsqueeze(1)

    monkeypatch.setattr(
        eh_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(running_tokens=max_rows)),
    )
    monkeypatch.setattr(
        eh_mod.tgemm,
        "mm",
        lambda inp, w, bias=None, out=None: (
            out.copy_(inp @ w.T) if out is not None else (inp @ w.T)
        ),
    )

    inbox_storage = torch.empty((ws * max_rows, vshard), dtype=torch.bfloat16)
    calls: list[str] = []

    class FakeCaComm:
        def __init__(self, return_none: bool = False):
            self.return_none = return_none

        def should_dp_logits_peer_exchange(self, mr, vs, dt):
            assert mr in (0, max_rows) and (vs, dt) == (vshard, torch.bfloat16)
            return True

        def dp_logits_inbox_view(self, shape, dt):
            calls.append("inbox_view")
            assert shape == (ws * max_rows, vshard)
            return inbox_storage

        def dp_logits_peer_exchange(self, *, max_rows, local_rows, vshard, dtype):
            calls.append("peer_exchange")
            if self.return_none:
                return None
            return expected_2d.clone()

    class FakeDpGroup:
        world_size = ws
        rank_in_group = dp_rank

        def __init__(self, ca_comm):
            self.device_communicator = SimpleNamespace(ca_comm=ca_comm)

        def all_gather(self, t, dim=0, use_custom=False):
            if dim == 0:
                calls.append("ag_hidden_dim0")
                return all_x
            calls.append("ag_logits_dim1")
            # Verify fallback reuses the already-computed inbox_storage without re-running GEMM!
            assert t.data_ptr() == inbox_storage.data_ptr()
            return torch.cat(all_shards, dim=1)

    head = object.__new__(eh_mod.ParallelLMHead)
    head.num_embeddings = vocab
    head.weight = weight
    head.bias = None

    # 1. Fast path: writes directly into inbox_view and returns 3D [local_rows, 1, vocab]
    monkeypatch.setattr(
        eh_mod, "get_dp_group", lambda: FakeDpGroup(FakeCaComm(return_none=False))
    )
    out_fast = head._dp_sharded_logits(x, "allgather")
    assert out_fast.shape == (local_rows, 1, vocab)
    assert torch.equal(out_fast, expected_3d)
    assert calls == ["ag_hidden_dim0", "inbox_view", "peer_exchange"]

    # 2. Sealed-miss fallback: reuses inbox_storage in all_gather(dim=1) without recomputing GEMM
    calls.clear()
    monkeypatch.setattr(
        eh_mod, "get_dp_group", lambda: FakeDpGroup(FakeCaComm(return_none=True))
    )
    out_fb = head._dp_sharded_logits(x, "allgather")
    assert out_fb.shape == (local_rows, 1, vocab)
    assert torch.equal(out_fb, expected_3d)
    assert calls == ["ag_hidden_dim0", "inbox_view", "peer_exchange", "ag_logits_dim1"]

    # 3. Zero-row edge case (max_rows=0, local_rows=0): returns [0, 1, vocab] cleanly without collectives
    calls.clear()
    monkeypatch.setattr(
        eh_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(running_tokens=0)),
    )
    out_zero = head._dp_sharded_logits(x[:0], "allgather")
    assert out_zero.shape == (0, 1, vocab)
    assert calls == []


def test_can_use_dp_sharded_head_draft_and_max_tokens_cap(monkeypatch):
    monkeypatch.setattr(eh_mod, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh_mod, "dp_lockstep", lambda cfg: True)
    monkeypatch.setattr(eh_mod, "get_current_atom_config", lambda: SimpleNamespace())
    monkeypatch.setattr(
        eh_mod, "get_dp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=1)
    )
    monkeypatch.setattr(eh_mod.envs, "ATOM_DP_LM_HEAD_MODE", "allgather")
    monkeypatch.setattr(eh_mod.envs, "ATOM_DP_LM_HEAD_MAX_TOKENS", 96)

    head = object.__new__(eh_mod.ParallelLMHead)
    head.tp_size = 1
    head.num_embeddings = 256
    head._init_dp_head()

    def make_ctx(
        *,
        is_draft: bool,
        is_prefill: bool,
        unified: bool,
        running_tokens: int,
        has_dp: bool = True,
    ):
        ctx = SimpleNamespace(
            is_draft=is_draft,
            is_prefill=is_prefill,
            running_tokens_are_unified=unified,
            running_tokens=running_tokens,
        )
        monkeypatch.setattr(
            eh_mod,
            "get_forward_context",
            lambda: SimpleNamespace(
                context=ctx, dp_metadata=(object() if has_dp else None)
            ),
        )
        return ctx

    # Target C32 (48) & C64 (96) -> True; Target C128 (192) & C256 (384) -> False
    assert head._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=False, unified=True, running_tokens=48)
    )
    assert head._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=False, unified=True, running_tokens=96)
    )
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=False, unified=True, running_tokens=192)
    )
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=False, unified=True, running_tokens=384)
    )

    # DSpark draft always stays local (zero cross-rank LM-head barrier) across all row counts
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=True, is_prefill=False, unified=True, running_tokens=40)
    )
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=True, is_prefill=False, unified=True, running_tokens=80)
    )
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=True, is_prefill=False, unified=True, running_tokens=160)
    )

    # Non-unified or prefill Target -> False; subclass with dp_sharded_dispatch=False -> False
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=False, unified=False, running_tokens=48)
    )
    assert not head._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=True, unified=True, running_tokens=48)
    )
    head_no_disp = object.__new__(eh_mod.ParallelLMHead)
    head_no_disp.tp_size = 1
    head_no_disp.num_embeddings = 256
    head_no_disp.dp_sharded_dispatch = False
    head_no_disp._init_dp_head()
    assert not head_no_disp._can_use_dp_sharded_head(
        make_ctx(is_draft=False, is_prefill=False, unified=True, running_tokens=48)
    )


def test_optional_nonnegative_int_env(monkeypatch):
    from atom.utils import envs as envs_mod

    monkeypatch.delenv("ATOM_TEST_OPT_NONNEG", raising=False)
    assert envs_mod._optional_nonnegative_int_env("ATOM_TEST_OPT_NONNEG") is None
    monkeypatch.setenv("ATOM_TEST_OPT_NONNEG", "   ")
    assert envs_mod._optional_nonnegative_int_env("ATOM_TEST_OPT_NONNEG") is None
    monkeypatch.setenv("ATOM_TEST_OPT_NONNEG", "0")
    assert envs_mod._optional_nonnegative_int_env("ATOM_TEST_OPT_NONNEG") == 0
    monkeypatch.setenv("ATOM_TEST_OPT_NONNEG", "192")
    assert envs_mod._optional_nonnegative_int_env("ATOM_TEST_OPT_NONNEG") == 192
    monkeypatch.setenv("ATOM_TEST_OPT_NONNEG", "-3")
    assert envs_mod._optional_nonnegative_int_env("ATOM_TEST_OPT_NONNEG") is None
    monkeypatch.setenv("ATOM_TEST_OPT_NONNEG", "bad")
    assert envs_mod._optional_nonnegative_int_env("ATOM_TEST_OPT_NONNEG") is None
