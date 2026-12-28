# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The post-capture check that every rank captured the same DCP mailbox
merges, and which merges it counts. `atom.model_ops.dcp_ops` imports Triton;
which backend ``dcp.comm_backend="auto"`` resolves to is checked in
tests/test_dcp_mailbox_default.py."""

import sys
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import dcp_ops


def _peer_vote(peer_count):
    """all_reduce stub: one peer that captured `peer_count` merges."""

    def all_reduce(t, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        assert group == "gloo", "the vote must cross the workspace's CPU group"
        t.copy_(torch.minimum(t, torch.tensor([peer_count, -peer_count])))

    return all_reduce


@pytest.mark.parametrize("peer, ok", [(5, True), (6, False), (4, False)])
def test_ranks_that_captured_different_mailbox_merges_refuse_to_serve(
    monkeypatch, peer, ok
):
    key = ("g", 4, 128)
    other = ("g", 4, 512)  # a layout whose mapping fell back: not voted on
    monkeypatch.setattr(
        dcp_ops,
        "_MAILBOX_WORKSPACES",
        {key: SimpleNamespace(group="gloo"), other: None},
    )
    monkeypatch.setattr(dcp_ops, "_MAILBOX_LAUNCHES", {key: 5})
    monkeypatch.setattr(torch.distributed, "all_reduce", _peer_vote(peer))
    if ok:
        dcp_ops.check_dcp_mailbox_launches()
    else:
        with pytest.raises(RuntimeError, match="captured between"):
            dcp_ops.check_dcp_mailbox_launches()


def test_only_a_merge_that_takes_the_mailbox_is_counted(monkeypatch):
    group = SimpleNamespace(world_size=4, rank_in_group=0)
    key = dcp_ops._mailbox_key(group, 4, 128)
    monkeypatch.setitem(dcp_ops._MAILBOX_WORKSPACES, key, SimpleNamespace(max_tokens=8))
    monkeypatch.setattr(dcp_ops, "_MAILBOX_LAUNCHES", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(dcp_ops, "cp_lse_a2a", lambda *a, **k: "a2a")
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dcp_mailbox",
        SimpleNamespace(dcp_lse_combine=lambda ws, o, l, base_e, row_counts=None: o),
    )
    lse = torch.zeros(16, 16)
    dcp_ops.dcp_lse_merge(
        torch.zeros(2, 16, 128, dtype=torch.bfloat16), lse[:2], group, backend="mailbox"
    )
    # Over capacity: a2a, not counted.
    dcp_ops.dcp_lse_merge(
        torch.zeros(9, 16, 128, dtype=torch.bfloat16), lse[:9], group, backend="mailbox"
    )
    assert dcp_ops._MAILBOX_LAUNCHES == {key: 1}
