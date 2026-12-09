# SPDX-License-Identifier: MIT
"""The packed DP all_gather's row layout.

Every per-step scalar a DP group must agree on rides one collective as a row of
one int32 tensor, so the rows are a wire format: pack and unpack are two pieces
of index arithmetic that have to stay in step. Nothing else checks them -- a
shifted row reads a plausible number out of the wrong field and shows up as a
hang on eight ranks, not as a failure here.

The collective itself is faked, so this runs on CPU with no DP group.
"""

import numpy as np
import torch

from atom.utils.tbo.ubatching import sync_dp_metadata


class _FakeGroup:
    """Stands in for the ranks. Each entry is one rank's field vector."""

    def __init__(self, peers):
        self.peers = peers


def _sync(monkeypatch, *, peers, **kw):
    """Run `sync_dp_metadata` against `peers` other ranks' field vectors.

    `peers` is a list of callables taking this rank's packed tensor and
    returning that rank's -- built relative to ours so a test says only how a
    peer DIFFERS.
    """

    def fake_all_gather(out_list, local, group=None):
        out_list[0].copy_(local)
        for i, make in enumerate(peers, start=1):
            out_list[i].copy_(make(local))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    return sync_dp_metadata(
        dp_group=_FakeGroup(peers),
        dp_size=1 + len(peers),
        running_tokens_per_dp_rank=np.zeros(1 + len(peers), dtype=np.int32),
        **kw,
    )


def _base(**kw):
    base = {
        "scheduled_tokens": 10,
        "scheduled_bs": 2,
        "is_prefill": False,
        "tbo_on": False,
    }
    return {**base, **kw}


def _with(idx, value):
    """A peer identical to us except in row `idx`."""

    def make(local):
        peer = local.clone()
        peer[idx] = value
        return peer

    return make


def test_the_batch_is_reduced_by_max_and_not_by_something_that_looks_like_it(
    monkeypatch,
):
    """A rank holding 2 sequences alongside one holding 7 must leave with 7.

    Chosen so no other reduction lands on the same answer: sum is 9, min is 2,
    ours is 2. Only MAX gives 7, so a row read out of the wrong field or
    reduced the wrong way cannot pass.
    """
    r = _sync(monkeypatch, peers=[_with(1, 7)], **_base(scheduled_bs=2))
    assert r.max_bs_across_dp == 7


def test_the_batch_and_the_token_count_do_not_read_each_other(monkeypatch):
    """They are the same step in two units and sit in adjacent rows.

    Given distinct values on both, a one-row shift would swap them and every
    downstream shape would be wrong by a factor of the per-seq token count --
    which on a decode step is a plausible-looking number.
    """
    r = _sync(
        monkeypatch,
        peers=[_with(0, 99)],
        **_base(scheduled_tokens=10, scheduled_bs=3),
    )
    assert int(r.scheduled_tokens_per_dp_rank.max()) == 99
    assert r.max_bs_across_dp == 3


def test_the_prefill_flag_still_reads_as_a_flag_after_the_batch_row(monkeypatch):
    """`is_prefill` moved down one row when the batch was folded in.

    It OR-reduces, so a row shift onto the batch would make it True whenever
    any rank had a non-empty batch -- which is every step, and it silently
    disables the uniform-decode path for the whole group.
    """
    assert not _sync(
        monkeypatch, peers=[], **_base(is_prefill=False)
    ).any_rank_has_prefill
    assert _sync(monkeypatch, peers=[], **_base(is_prefill=True)).any_rank_has_prefill
    # A peer prefilling turns it on for everyone; our own batch does not.
    r = _sync(
        monkeypatch, peers=[_with(2, 1)], **_base(is_prefill=False, scheduled_bs=5)
    )
    assert r.any_rank_has_prefill and r.max_bs_across_dp == 5


def test_the_eager_flag_is_its_own_row_after_the_prefill_flag(monkeypatch):
    """Both OR-reduce and sit side by side, so a one-row shift would read one
    as the other: a peer needing eager would turn on prefill for everyone, or
    a peer prefilling would stop every rank replaying. Pinned with each set
    alone."""
    eager = _sync(monkeypatch, peers=[_with(3, 1)], **_base())
    assert eager.any_rank_needs_eager and not eager.any_rank_has_prefill
    prefill = _sync(monkeypatch, peers=[_with(2, 1)], **_base())
    assert prefill.any_rank_has_prefill and not prefill.any_rank_needs_eager
    assert _sync(monkeypatch, peers=[], **_base(needs_eager=True)).any_rank_needs_eager


def test_the_tbo_rows_survive_the_batch_being_folded_in(monkeypatch):
    """TBO's four fields shifted down with everything else.

    `can_split` AND-reduces and `meets_min_tokens` OR-reduces, so reading each
    other's row inverts the gate. Pinned with the two disagreeing.
    """
    r = _sync(
        monkeypatch,
        peers=[],
        **_base(
            tbo_on=True,
            local_meets_min_tokens=True,
            local_can_split=True,
            local_ub_tokens=(4, 6),
        ),
    )
    assert r.tbo_collective_active
    assert [max(row) for row in r.ub_tokens_across_dp] == [4, 6]

    # One rank that cannot split vetoes the whole group.
    vetoed = _sync(
        monkeypatch,
        peers=[_with(6, 0)],
        **_base(
            tbo_on=True,
            local_meets_min_tokens=True,
            local_can_split=True,
            local_ub_tokens=(4, 6),
        ),
    )
    assert not vetoed.tbo_collective_active


def test_an_idle_rank_splits_its_padding_beside_a_prefill(monkeypatch):
    """A rank with no request runs two tokens of padding beside a TBO prefill
    and splits them 1 + 1: it neither vetoes nor turns on TBO."""

    def idle(local):
        peer = local.clone()
        peer[0] = peer[1] = peer[2] = peer[5] = peer[6] = peer[7] = peer[8] = 0
        return peer

    r = _sync(
        monkeypatch,
        peers=[idle],
        **_base(
            scheduled_tokens=10,
            is_prefill=True,
            tbo_on=True,
            local_meets_min_tokens=True,
            local_can_split=True,
            local_ub_tokens=(4, 6),
        ),
    )
    assert r.tbo_collective_active
    assert r.ub_tokens_across_dp == ((4, 1), (6, 1))


def test_the_dspark_block_starts_after_the_tbo_block_in_both_widths(monkeypatch):
    """DSpark's rows are placed at an offset computed from `tbo_on`.

    Both widths are exercised because the offset is the thing that moved, and
    with TBO off it is the only arithmetic between the fixed head and DSpark.
    The length is read off a PEER carrying a value no other row holds, so a
    shifted offset reads one of the head's fields and reports it.
    """
    for tbo_on in (False, True):
        head = 9 if tbo_on else 5
        r = _sync(
            monkeypatch,
            peers=[_with(head, 9)],
            **_base(tbo_on=tbo_on, max_seqlen_q=3),
        )
        assert r.max_seqlen_q_across_dp == 9, f"tbo_on={tbo_on}"
        alone = _sync(monkeypatch, peers=[], **_base(tbo_on=tbo_on, max_seqlen_q=3))
        assert alone.max_seqlen_q_across_dp == 3, f"tbo_on={tbo_on}"


def test_the_prefill_flags_come_back_per_rank_in_dp_order(monkeypatch):
    """Not only OR-reduced: a model whose prefill runs some layers on other
    rows sizes a decoding peer's collectives by that peer's own rows."""
    sync = _sync(monkeypatch, peers=[_with(2, 0)], **_base(is_prefill=True))
    assert sync.prefill_across_dp == (True, False)


def test_final_requests_are_max_reduced_from_their_own_row(monkeypatch):
    """Between the eager flag and the TBO block, with a value no neighbor
    holds: a shifted row reads a flag or a TBO field instead."""
    r = _sync(
        monkeypatch,
        peers=[_with(4, 6)],
        **_base(
            is_prefill=True,
            final_requests=3,
            tbo_on=True,
            local_meets_min_tokens=True,
            local_can_split=True,
            local_ub_tokens=(4, 7),
        ),
    )
    assert r.max_final_requests_across_dp == 6
    assert not r.any_rank_needs_eager
    assert [max(row) for row in r.ub_tokens_across_dp] == [4, 7]
    alone = _sync(monkeypatch, peers=[], **_base(final_requests=3))
    assert alone.max_final_requests_across_dp == 3


def test_the_greedy_verify_vote_is_the_last_row_and_and_reduced(monkeypatch):
    """ATOM_DP_LM_HEAD_PICKS_EXCHANGE's vote rides after every other block, in
    each width (TBO on / off, DSpark on / off), and is AND-reduced: one peer
    voting no turns the exchange off for the group."""
    for tbo_on in (False, True):
        for dspark in (None, 3):
            last = (9 if tbo_on else 5) + (1 if dspark else 0)
            kw = _base(tbo_on=tbo_on, max_seqlen_q=dspark, greedy_verify=True)
            agree = _sync(monkeypatch, peers=[_with(last, 1)], **kw)
            assert agree.greedy_verify_across_dp is True, (tbo_on, dspark)
            veto = _sync(monkeypatch, peers=[_with(last, 0)], **kw)
            assert veto.greedy_verify_across_dp is False, (tbo_on, dspark)
            if dspark:
                # the DSpark row is not read as the vote, nor the vote as it
                assert agree.max_seqlen_q_across_dp == 3
            no = _sync(
                monkeypatch,
                peers=[_with(last, 1)],
                **_base(tbo_on=tbo_on, max_seqlen_q=dspark, greedy_verify=False),
            )
            assert no.greedy_verify_across_dp is False, (tbo_on, dspark)


def test_the_greedy_verify_row_is_not_sent_when_the_exchange_is_off(monkeypatch):
    """Without a vote (None) the wire keeps its old width and the result says
    None, so a deployment without the exchange sends exactly what it did."""
    widths = []

    def fake_all_gather(out_list, local, group=None):
        widths.append(local.numel())
        for out in out_list:
            out.copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    for vote in (None, True):
        r = sync_dp_metadata(
            dp_group=_FakeGroup([]),
            dp_size=2,
            running_tokens_per_dp_rank=np.zeros(2, dtype=np.int32),
            **_base(greedy_verify=vote),
        )
        assert (r.greedy_verify_across_dp is None) == (vote is None)
    assert widths == [5, 6]


def test_an_idle_rank_vetoes_the_greedy_verify_exchange(monkeypatch):
    """An idle peer's row is its own 0 -- it verifies nothing -- and is not
    patched from the group's the way its prefill flag is."""

    def idle_peer(local):
        peer = local.clone()
        peer[0] = peer[1] = peer[5] = 0
        return peer

    r = _sync(monkeypatch, peers=[idle_peer], **_base(greedy_verify=True))
    assert r.greedy_verify_across_dp is False
