# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS: how many tokens a rank ATOM's one-launch EP combine tail takes. A stand-in for
aiter's arguments; nothing is launched."""

import types

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("the tail checks device tensors; needs a GPU", allow_module_level=True)

from atom.models.minimax_m3.mono.gfx1250 import ep_combine_tail as E

H = 6144


def call(n, max_tokens=16384, slot=2 * H):
    return types.SimpleNamespace(
        addend=torch.zeros(n, H, dtype=torch.bfloat16, device="cuda"),
        token_count=n,
        hidden=H,
        world_size=2,
        slot_stride=slot,
        max_tokens=max_tokens,
        topk=4,
        comb_inp_nbytes=max_tokens * 4 * slot,
        phase_flag=torch.zeros(1, dtype=torch.int64, device="cuda"),
        arena=1,
        comb_inp=1,
        rank=0,
        xdb_offset=0,
        scale=2.0,
        before=None,
    )


@pytest.fixture
def taken(monkeypatch):
    """The calls the tail takes, recorded instead of launched."""
    calls = []
    monkeypatch.setattr(E, "_plain_launch", calls.append)
    return calls


def test_decode_sizes_by_default(monkeypatch, taken):
    monkeypatch.delenv("ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS", raising=False)
    assert E.tail_max_tokens() == E.TAIL_MAX_TOKENS
    assert E.launch_ep_combine_tail(call(E.TAIL_MAX_TOKENS)) is not None
    assert E.launch_ep_combine_tail(call(E.TAIL_MAX_TOKENS + 1)) is None
    assert [c.n for c in taken] == [E.TAIL_MAX_TOKENS]


def test_a_prefill_step(monkeypatch, taken):
    monkeypatch.setenv("ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS", "16384")
    out = E.launch_ep_combine_tail(call(16384))
    assert out.shape == (16384, H) and taken[0].bound == 16384
    assert E.launch_ep_combine_tail(call(100, max_tokens=8192)) is not None
    assert taken[1].bound == 8192  # the arena, where it is smaller


def test_slots_past_2_gib_decline(monkeypatch, taken):
    monkeypatch.setenv("ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS", "65536")
    assert E.launch_ep_combine_tail(call(64, max_tokens=65536)) is None
    assert not taken


def test_workgroups():
    assert [E._workgroups(n, 512) for n in (0, 1, 512, 4096)] == [1, 1, 512, 512]
    assert [E._workgroups(n, 512) for n in (4097, 16384)] == [1024, 1024]
