# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``DraftMonoRunner._bind_head``'s launch arguments, on the CPU job under the
stand-ins: they name every argument of the draft head's ABI the runner owns
(all but the anchor and the peer buffer's, set at the call), the race
arguments (``draft_head.RACE_ARGS``) too, 0 in a greedy head, so every head
launch packs the whole ABI (``ABI.pack``)."""

from types import SimpleNamespace

import torch
from aiter_stub import atom_under_stubs


def _t(*shape, dtype=torch.bfloat16):
    return torch.zeros(*shape, dtype=dtype)


def test_the_head_args_cover_the_heads_abi():
    with atom_under_stubs() as load:
        dr = load("atom.models.deepseek_v41.mono.draft_runner")
    vocab, hidden, rank_r, rows = 64, 32, 8, 12
    markov = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=_t(vocab, rank_r)),
        markov_w2=SimpleNamespace(weight=_t(vocab, rank_r)),
    )
    proj = SimpleNamespace(weight=_t(1, hidden + rank_r))
    draft = SimpleNamespace(
        head=SimpleNamespace(weight=_t(vocab, hidden)),
        mtp=[
            SimpleNamespace(
                norm=SimpleNamespace(weight=_t(hidden)),
                markov_head=markov,
                confidence_head=SimpleNamespace(proj=proj),
            )
        ],
    )
    f32 = torch.float32
    me = SimpleNamespace(
        heads={2: object()},
        scratch=_t(1),
        plan=SimpleNamespace(max_rows=rows),
        gates_ffn=(_t(rows, 4, dtype=f32), _t(rows, 4, dtype=f32), _t(rows, 4, 4)),
        res_ffn=_t(rows, hidden),
        ffn_out=_t(rows, hidden),
    )
    dr.DraftMonoRunner._bind_head(me, draft)
    at_call = {"anchor", "sym", "peers", "rank"}
    assert set(me.head_args) == set(dr.dh.ABI.names) - at_call
    assert all(me.head_args[name] == 0 for name in dr.dh.RACE_ARGS)
