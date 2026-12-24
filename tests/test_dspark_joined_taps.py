# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DSPARK_JOINED_TAPS: the DSpark taps captured into the column blocks of
one buffer, which the FC reads joined without a copy (`concat_taps`). CPU only:
the buffers, the hook's row writes into them, the zero-copy join against
`torch.cat` and the start line that says which it is."""

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def mods():
    with atom_without_aiter() as load:
        yield (
            load("atom.models.dspark_draft"),
            load("atom.spec_decode.drafter"),
        )


H, TAPS, ROWS = 8, 5, 12


def _buffers(drafter, joined, own=None):
    ids = tuple(range(10, 10 + TAPS))
    return drafter.aux_capture_buffers(
        ids, ids if own is None else own, ROWS, H, "cpu", torch.bfloat16, joined=joined
    )


@pytest.mark.parametrize("rows", [0, 1, 3, ROWS])
def test_joined_buffers_concatenate_as_a_view(mods, rows):
    draft, drafter = mods
    bufs = _buffers(drafter, joined=True)
    assert len(bufs) == TAPS and all(b.shape == (ROWS, H) for b in bufs)
    # the capture hook's in-place row writes (`buffer[tokens] = tensor`)
    for i, b in enumerate(bufs):
        b[slice(0, ROWS)] = torch.randn(ROWS, H).to(torch.bfloat16) + i
    taps = [b[:rows] for b in bufs]  # `compute_draft_kv`'s row cut
    got = draft.DSparkDraftModel.concat_taps(taps)
    assert torch.equal(got, torch.cat(taps, dim=-1))
    if rows:  # a view of the capture buffer, not a copy
        assert got.data_ptr() == bufs[0].data_ptr()


def test_separate_buffers_are_concatenated(mods):
    draft, drafter = mods
    bufs = _buffers(drafter, joined=False)
    assert len({b.untyped_storage().data_ptr() for b in bufs}) == TAPS
    for b in bufs:
        b.copy_(torch.randn(ROWS, H).to(torch.bfloat16))
    assert draft.joined_columns(bufs) is None
    assert torch.equal(draft.DSparkDraftModel.concat_taps(bufs), torch.cat(bufs, -1))


def test_a_tap_from_an_earlier_pp_stage_keeps_separate_buffers(mods):
    _, drafter = mods
    ids = tuple(range(10, 10 + TAPS))
    bufs = _buffers(drafter, joined=True, own=ids[1:])
    assert bufs[0].shape == (0, H)
    assert len({b.untyped_storage().data_ptr() for b in bufs[1:]}) == TAPS - 1


def test_out_of_order_or_strided_blocks_are_not_a_join(mods):
    draft, _ = mods
    block = torch.randn(ROWS, TAPS * H).to(torch.bfloat16)
    cols = [block[:, i * H : (i + 1) * H] for i in range(TAPS)]
    assert torch.equal(draft.joined_columns(cols), block)
    assert draft.joined_columns(cols[::-1]) is None  # not in order
    assert draft.joined_columns(cols[:-1]) is None  # rows hold one more block
    assert draft.joined_columns([c[::2] for c in cols]) is None  # strided rows
    wide = torch.randn(ROWS, (TAPS + 1) * H).to(torch.bfloat16)
    assert (
        draft.joined_columns([wide[:, i * H : (i + 1) * H] for i in range(TAPS)])
        is None
    )


def test_the_switch_reads_the_env_and_the_pcp_size(mods, monkeypatch):
    _, drafter = mods
    monkeypatch.setattr(drafter, "get_pcp_world_size", lambda: 1)
    monkeypatch.setenv("ATOM_DSPARK_JOINED_TAPS", "1")
    assert drafter._joined_taps()
    monkeypatch.setattr(drafter, "get_pcp_world_size", lambda: 2)
    assert not drafter._joined_taps()
    monkeypatch.setattr(drafter, "get_pcp_world_size", lambda: 1)
    monkeypatch.setenv("ATOM_DSPARK_JOINED_TAPS", "0")
    assert not drafter._joined_taps()


@pytest.mark.parametrize(
    "env,pcp,ids,own,line",
    [
        (
            "1",
            1,
            (3, 17, 31),
            (3, 17, 31),
            f"armed: 3 of 3 taps in one [{ROWS}, {3 * H}] buffer, no concat before the projection",
        ),
        (
            "1",
            1,
            (3, 17, 31),
            (17, 31),
            "declined: 0 of 3 taps joined, 1 of them on an earlier PP stage",
        ),
        (
            "1",
            2,
            (3, 17, 31),
            (3, 17, 31),
            "declined: 0 of 3 taps joined, context parallelism gathers each tap's rows on their own",
        ),
        ("1", 1, (3,), (3,), "declined: 0 of 1 taps joined, nothing to join"),
        ("0", 1, (3, 17, 31), (3, 17, 31), None),
    ],
)
def test_the_start_says_whether_the_taps_are_joined(
    mods, monkeypatch, caplog, env, pcp, ids, own, line
):
    """`arm_aux_capture`'s one line a rank, off the buffers it made."""
    _, drafter = mods
    monkeypatch.setenv("ATOM_DSPARK_JOINED_TAPS", env)
    monkeypatch.setattr(drafter, "get_pcp_world_size", lambda: pcp)
    monkeypatch.setattr(drafter, "_resolve_decoder_layers", lambda target: None)
    monkeypatch.setattr(drafter, "tap_is_resident", lambda layers, lid: lid in own)
    monkeypatch.setattr(drafter, "install_aux_taps", lambda *args: None)
    self = SimpleNamespace(
        _aux_capture_spec=lambda: drafter.AuxCaptureSpec(ids, H, lambda out, m: out),
        max_num_tokens=ROWS,
        device="cpu",
        dtype=torch.bfloat16,
    )
    with caplog.at_level(logging.INFO, logger="atom"):
        drafter.Drafter.arm_aux_capture(self, torch.nn.Module())
    said = [r.message for r in caplog.records if "ATOM_DSPARK_JOINED_TAPS" in r.message]
    assert said == ([] if line is None else [f"ATOM_DSPARK_JOINED_TAPS {line}"])
    assert len(self._aux_buffers) == len(ids)
