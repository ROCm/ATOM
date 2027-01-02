# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ``mailbox`` DCP merge backend (aiter's FlyDSL ``dcp_lse_combine``)
without a GPU: when a merge takes it, when it falls back to all-to-all, and
how its workspace is sized.

`atom.model_ops.dcp_ops` imports Triton. The MLA layer's routing to it and
the merge across real ranks, in and out of a CUDA graph, are in
tests/gpu/test_dcp_mailbox_merge.py (which also holds ``_group``); that
``mailbox`` is a configurable backend at all is checked in
tests/test_dcp_mailbox_merge.py."""

import sys
from types import SimpleNamespace

import pytest
import torch
from gpu.test_dcp_mailbox_merge import _group

from atom.model_ops import dcp_ops


@pytest.fixture
def a2a_calls(monkeypatch):
    calls = []

    def fake_a2a(
        out,
        lse,
        group,
        owned_counts=None,
        quant_dtype=None,
        head_major=False,
    ):
        assert not head_major
        calls.append(quant_dtype)
        return "a2a"

    monkeypatch.setattr(dcp_ops, "cp_lse_a2a", fake_a2a)
    return calls


@pytest.fixture
def capturing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)


def test_without_a_workspace_the_mailbox_merge_is_all_to_all(a2a_calls, capturing):
    group = _group()
    out = torch.zeros(2, 16, 128, dtype=torch.bfloat16)
    lse = torch.zeros(2, 16)
    assert dcp_ops.dcp_lse_merge(out, lse, group, backend="mailbox") == "a2a"
    assert a2a_calls == [None]


@pytest.mark.parametrize(
    "tokens,dtype", [(9, torch.bfloat16), (0, torch.bfloat16), (2, torch.float32)]
)
def test_a_call_the_workspace_cannot_take_is_all_to_all(
    monkeypatch, a2a_calls, capturing, tokens, dtype
):
    group = _group()
    key = dcp_ops._mailbox_key(group, 4, 128)
    monkeypatch.setitem(dcp_ops._MAILBOX_WORKSPACES, key, SimpleNamespace(max_tokens=8))
    out = torch.zeros(tokens, 16, 128, dtype=dtype)
    lse = torch.zeros(tokens, 16)
    assert dcp_ops.dcp_lse_merge(out, lse, group, backend="mailbox") == "a2a"


def test_empty_rows_are_masked_by_the_combine(monkeypatch, capturing):
    """Sparse MLA's owned_counts reach the combine as its row_counts, with the
    LSE handed over unmasked."""
    group = _group()
    key = dcp_ops._mailbox_key(group, 4, 128)
    monkeypatch.setitem(dcp_ops._MAILBOX_WORKSPACES, key, SimpleNamespace(max_tokens=8))
    seen = {}

    def combine(ws, o, l, base_e, row_counts=None):
        seen.update(lse=l, row_counts=row_counts)
        return o

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dcp_mailbox",
        SimpleNamespace(dcp_lse_combine=combine),
    )
    out = torch.zeros(2, 16, 128, dtype=torch.bfloat16)
    lse = torch.ones(2, 16)
    # a2a accepts a buffer longer than the step; the combine wants one per row
    owned = torch.tensor([3, 0, 7, 7], dtype=torch.int32)
    dcp_ops.dcp_lse_merge(out, lse, group, backend="mailbox", owned_counts=owned)
    assert seen["row_counts"].tolist() == [3, 0]
    assert seen["row_counts"].data_ptr() == owned.data_ptr()
    assert torch.equal(seen["lse"], lse)


def test_an_eager_step_is_all_to_all(monkeypatch, a2a_calls):
    """An eager call re-traces the FlyDSL kernel on the host every time (tens
    of ms); a capture pays that once."""
    group = _group()
    key = dcp_ops._mailbox_key(group, 4, 128)
    monkeypatch.setitem(dcp_ops._MAILBOX_WORKSPACES, key, SimpleNamespace(max_tokens=8))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    out = torch.zeros(2, 16, 128, dtype=torch.bfloat16)
    lse = torch.zeros(2, 16)
    assert dcp_ops.dcp_lse_merge(out, lse, group, backend="mailbox") == "a2a"


def test_an_aiter_without_the_mailbox_fails_startup_with_the_way_out(monkeypatch):
    """No probing: a missing module raises, naming the a2a escape hatch."""
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.dcp_mailbox", None)
    monkeypatch.setattr(dcp_ops, "_MAILBOX_WORKSPACES", {})
    group = SimpleNamespace(world_size=4, rank_in_group=0, cpu_group="gloo")
    with pytest.raises(ImportError, match='"comm_backend": "a2a"'):
        dcp_ops.prepare_dcp_mailbox(group, 16, 256, 64)


def test_a_layout_too_wide_for_one_token_falls_back_once_with_a_reason(monkeypatch):
    """The layers share one attempt, and it says why it took a2a."""
    warned = []
    monkeypatch.setattr(
        dcp_ops, "logger", SimpleNamespace(warning=lambda *a: warned.append(a))
    )
    monkeypatch.setattr(dcp_ops, "_MAILBOX_WORKSPACES", {})
    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group="gloo")
    heads = dcp_ops._MAILBOX_MAX_ELEMS // (8 * 128) + 1  # one token > the limit
    for _ in range(3):  # three MLA layers
        assert not dcp_ops.prepare_dcp_mailbox(group, heads, 128, 64)
    assert len(warned) == 1 and "exceeds" in warned[0][0]


def test_a_failed_mapping_falls_back_once(monkeypatch):
    """aiter raises on every rank alike when the peer memory cannot be
    allocated or mapped; the layers share that one attempt."""
    tries = []

    class Workspace:
        def __init__(self, *a):
            tries.append(a)
            raise RuntimeError("peer memory allocation failed on another TP rank")

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dcp_mailbox",
        SimpleNamespace(CombineWorkspace=Workspace),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dcp_ops, "_MAILBOX_WORKSPACES", {})
    group = SimpleNamespace(world_size=4, rank_in_group=0, cpu_group="gloo")
    for _ in range(3):  # three MLA layers
        assert not dcp_ops.prepare_dcp_mailbox(group, 16, 256, 64)
    assert len(tries) == 1


@pytest.mark.parametrize(
    "ranks, heads, dim, widest, sized",
    [
        (4, 16, 256, 1024, 160),  # GLM-5.2 DCP4, 256 seqs x MTP3: 160 caps it
        (4, 16, 256, 16, 16),
        (8, 8, 256, 160, 160),  # GLM-5.3 DCP8, 40 seqs x MTP3: past 2^21 (128)
        (8, 8, 256, 1024, 160),
        (8, 12, 128, 80, 80),  # Kimi-K3 DCP8, 80 seqs: under the cap (170)
        (8, 12, 128, 2048, 170),  # 2^21 already allows more than 160
        (8, 16, 256, 1024, 64),  # 2^15 a token: 2^21 alone caps it
    ],
)
def test_the_workspace_is_sized_for_merges_the_mailbox_can_take(
    monkeypatch, ranks, heads, dim, widest, sized
):
    """Merges past _mailbox_token_cap take a2a, so the peer buffer stops there
    instead of growing with max_num_seqs."""
    built = []

    class Workspace:
        def __init__(self, group, device, heads, dim, max_tokens):
            built.append(max_tokens)
            self.peers = SimpleNamespace(bytes=torch.empty(0))

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dcp_mailbox",
        SimpleNamespace(
            CombineWorkspace=Workspace,
            dcp_lse_combine=lambda ws, out, lse, base_e=True, row_counts=None: out,
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dcp_ops, "_MAILBOX_WORKSPACES", {})
    group = SimpleNamespace(world_size=ranks, rank_in_group=0, cpu_group="gloo")
    assert dcp_ops.prepare_dcp_mailbox(group, heads, dim, widest)
    assert built == [sized]


def test_max_tokens_is_the_widest_decode_step():
    spec = SimpleNamespace(num_speculative_tokens=3)
    cfg = SimpleNamespace(max_num_seqs=16, speculative_config=spec)
    assert dcp_ops.dcp_mailbox_max_tokens(cfg) == 64
    cfg.speculative_config = None
    assert dcp_ops.dcp_mailbox_max_tokens(cfg) == 16
