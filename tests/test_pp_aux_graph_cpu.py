# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""PP graph aux ownership and PP7 context KV with real CPU Torch operations.

Only external AITER/Triton imports use the repository's CPU stand-ins. The
relay, capture hooks, Drafter and DSparkProposer methods are imported from
production modules, not copied or extracted. No HIP graph execution is claimed.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn


@pytest.fixture
def aux_modules(monkeypatch):
    with atom_without_aiter() as load:
        drafter = load("atom.spec_decode.drafter")
        relay = load("atom.spec_decode.pp_aux_relay")
        ctx = SimpleNamespace(
            is_draft=False,
            ubatch_token_offset=0,
            ubatch_token_order=None,
            target_pcp_split=False,
            scheduled_bs=1,
        )
        fc = SimpleNamespace(context=ctx, attn_metadata=None)
        monkeypatch.setattr(drafter, "get_forward_context", lambda: fc)
        monkeypatch.setattr(drafter, "get_pcp_world_size", lambda: 1)
        yield SimpleNamespace(load=load, drafter=drafter, relay=relay, fc=fc)


def _stage(mods, *, start, end, taps, last=False, resident=True):
    missing = mods.load("atom.models.utils").PPMissingLayer
    target = nn.Module()
    target.layers = nn.ModuleList(
        nn.Identity() if start <= lid < end else missing() for lid in range(93)
    )
    target.embed_tokens = nn.Identity()
    spec = mods.drafter.AuxCaptureSpec(
        layer_ids=taps, hidden_size=4, extract=lambda output, module: output
    )
    mods.relay.get_pp_group = lambda: SimpleNamespace(
        is_first_rank=start == 0, is_last_rank=last
    )
    relay = mods.relay.PPAuxRelay(
        spec, target, max_tokens=8 if resident else None, dtype=torch.float32
    )
    relay.arm(target)
    return relay, target, spec


@pytest.mark.parametrize("resident", [False, True])
def test_all_eight_f_stages_relay_current_aux_in_tap_order(aux_modules, resident):
    mods = aux_modules
    split = (12, 13, 13, 13, 12, 11, 11, 8)
    taps = (2, 23, 47, 71, 89)
    stages, start = [], 0
    for rank, width in enumerate(split):
        stages.append(
            _stage(
                mods,
                start=start,
                end=start + width,
                taps=taps,
                last=rank == 7,
                resident=resident,
            )
        )
        start += width
    for step, rows in enumerate((8, 3, 1, 8)):
        payload = None
        for relay, target, _ in stages[:-1]:
            for lid in relay.own_ids:
                target.layers[lid](torch.full((rows, 4), float(step * 100 + lid)))
            payload = relay.pack(payload, rows)
        seen = []
        stages[-1][0].absorb(payload, SimpleNamespace(take_relayed_aux=seen.append))
        assert len(seen) == 1
        for col, lid in enumerate(taps[:-1]):
            torch.testing.assert_close(
                seen[0][:, col * 4 : (col + 1) * 4],
                torch.full((rows, 4), float(step * 100 + lid)),
            )


def test_resident_pack_does_not_need_python_hook_to_reopen_it(aux_modules):
    relay, target, _ = _stage(aux_modules, start=12, end=25, taps=(2, 23, 47))
    buffer = relay._send
    target.layers[23](torch.ones(8, 4))
    relay.pack(torch.ones(8, 4), 8)
    # A recorded GPU copy writes the resident address without executing the
    # hook's Python. Model those writes, including an eager bucket miss/tail.
    for rows, value in ((3, 5.0), (8, 7.0), (1, 11.0)):
        buffer[:rows, 4:].fill_(value)
        packed = relay.pack(torch.full((rows, 4), value + 1), rows)
        assert relay._send is buffer and packed.data_ptr() == buffer.data_ptr()
        assert packed.shape == (rows, 8) and packed.is_contiguous()
        torch.testing.assert_close(packed[:, 4:], torch.full((rows, 4), value))
        torch.testing.assert_close(packed[:, :4], torch.full((rows, 4), value + 1))


def test_eager_bucket_fallback_keeps_the_resident_capture_address(aux_modules):
    relay, target, _ = _stage(aux_modules, start=12, end=25, taps=(2, 23, 47))
    pointer = relay._send.data_ptr()
    for rows in (8, 3, 1, 8):
        target.layers[23](torch.full((rows, 4), 23.0))
        packed = relay.pack(torch.full((rows, 4), 2.0), rows)
        assert packed.data_ptr() == pointer
        torch.testing.assert_close(packed[:, 4:], torch.full((rows, 4), 23.0))


def test_pp7_context_only_writes_current_aux_and_slots_without_padding(
    aux_modules, monkeypatch
):
    mods = aux_modules
    proposer = mods.load("atom.spec_decode.dspark_proposer")
    monkeypatch.setattr(proposer, "get_forward_context", lambda: mods.fc)
    monkeypatch.setattr(proposer, "pcp_aux_rows", lambda rows: None)
    relay, target, spec = _stage(
        mods, start=85, end=93, taps=(2, 23, 47, 71, 89), last=True
    )
    state = SimpleNamespace(
        _aux_capture_spec=lambda: spec,
        max_num_tokens=8,
        device="cpu",
        dtype=torch.float32,
        _relayed_aux=None,
        config=SimpleNamespace(decode_context_parallel_size=1),
        runner=SimpleNamespace(
            tokenID_processor=SimpleNamespace(is_pd_producer=True), forward_vars={}
        ),
        draft_kv_duplicates_propose=False,
    )
    state._make_aux_hook = lambda i, extract: mods.drafter.Drafter._make_aux_hook(
        state, i, extract
    )
    state.take_relayed_aux = lambda block: mods.drafter.Drafter.take_relayed_aux(
        state, block
    )
    state.aux_for = lambda hidden: mods.drafter.Drafter.aux_for(state, hidden)
    state._write_context = lambda *args: proposer.DSparkProposer._write_pooled_context(
        state, *args
    )
    mods.drafter.Drafter.arm_aux_capture(state, target)
    assert mods.drafter.Drafter.context_kv_only.fget(state)
    assert relay._send is None
    seen = []
    state.model = SimpleNamespace(
        kv_pool_spec=None,
        write_context_kv=lambda taps, positions, slots: seen.append(
            ([tap.clone() for tap in taps], positions.clone(), slots.clone())
        ),
    )
    for step, (bucket, valid) in enumerate(((8, 8), (8, 3), (4, 1), (8, 7))):
        incoming = torch.full((bucket, 16), float(step + 1))
        relay.absorb(incoming, state)
        target.layers[89](torch.full((bucket, 4), float(step + 11)))
        positions = torch.arange(valid) + step * 20
        slots = torch.arange(bucket) + step * 100
        mods.fc.attn_metadata = SimpleNamespace(served_by_round=0, slot_mapping=slots)
        proposer.DSparkProposer.compute_draft_kv(
            state, positions, torch.zeros(bucket, 4), None
        )
        taps, got_positions, got_slots = seen[-1]
        assert [tuple(t.shape) for t in taps] == [(valid, 16), (valid, 4)]
        torch.testing.assert_close(taps[0], incoming[:valid])
        torch.testing.assert_close(taps[1], torch.full((valid, 4), float(step + 11)))
        torch.testing.assert_close(got_positions, positions)
        torch.testing.assert_close(got_slots, slots[:valid])
