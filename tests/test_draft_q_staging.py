# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DraftQStaging`: what lossless draft staging writes into each row.

What staging owes the kernels: every row the captured block head runs names a
destination (a slot its own request owns, or -1), every verifying request names
the rows its drafts were sampled into (or -1), and the draft's temperature and
greedy mask and filters follow the target's. Numpy only, so this runs in the
CPU unit suite; `tests/gpu/test_spec_lossless_staging.py` covers the proposer wiring
around it.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from atom.sampling_params import SAMPLER_EPS as EPS
from atom.spec_decode.draft_q_slots import DraftQSlots
from atom.spec_decode.draft_q_staging import DraftQStaging

MAX_BS = 4
ROWS_PER_SLOT = 3


def staging(slots=2 * MAX_BS):
    arrays = {
        "seed": np.zeros(1, np.int32),
        "q_row_base": np.full(MAX_BS, -1, np.int32),
        "verify_q_row_base": np.full(MAX_BS, -1, np.int32),
    }
    return (
        DraftQStaging(DraftQSlots(slots, ROWS_PER_SLOT), **arrays),
        SimpleNamespace(**arrays),
    )


def batch(
    req_ids,
    temperatures=None,
    *,
    top_ks=None,
    top_ps=None,
    dummy=False,
    final_chunk=None,
):
    n = len(req_ids)
    temps = np.ones(n, np.float32) if temperatures is None else temperatures
    return SimpleNamespace(
        req_ids=list(req_ids),
        temperatures=np.asarray(temps, np.float32),
        # `ScheduledBatch`'s spelling: -1 and 1.0 are "off".
        top_ks=np.asarray([-1] * n if top_ks is None else top_ks, np.int32),
        top_ps=np.asarray([1.0] * n if top_ps is None else top_ps, np.float32),
        is_dummy_run=dummy,
        is_final_chunk=final_chunk,
    )


def stage(st, scheduled_batch, *, verifiable=True, verifies=True):
    """One forward's staging."""
    n = len(scheduled_batch.req_ids)
    return st.stage(
        scheduled_batch,
        n,
        drafts_verifiable=verifiable,
        verifies=verifies,
        running_bs=n,
    )


def test_staging_requires_the_running_bs():
    """``running_bs`` decides whether the race takes a block; a caller that
    drops it fails rather than racing on the scheduled ``bs``."""
    st, _ = staging()
    with pytest.raises(TypeError, match="running_bs"):
        st.stage(batch(["a"]), 1, drafts_verifiable=True, verifies=True)


def test_a_verify_finds_the_rows_its_drafts_were_written_to():
    st, a = staging()
    stage(st, batch(["a", "b", "c"]))
    drafted = dict(zip("abc", a.q_row_base[:3].tolist()))
    assert a.verify_q_row_base[:3].tolist() == [-1, -1, -1], "nothing drafted yet"
    # Reordered, with a request that never drafted.
    stage(st, batch(["c", "x", "a"]))
    assert a.verify_q_row_base[:3].tolist() == [drafted["c"], -1, drafted["a"]]
    # The same requests draft back into the rows they own.
    assert a.q_row_base[0] == drafted["c"] and a.q_row_base[2] == drafted["a"]


def test_a_dummy_forward_claims_nothing_and_verifies_nothing():
    """Warmup and DP dummies carry ids 0..n-1 and -1; none may enter the map,
    or a real request 0 would later verify against a dummy's q."""
    st, a = staging()
    rows = stage(st, batch([0, 1, -1], dummy=True), verifiable=False, verifies=False)
    assert a.q_row_base[:3].tolist() == [-1, -1, -1]
    assert rows.verify_q_row_base is None
    assert len(st.slots) == 0
    stage(st, batch([0]))
    assert a.verify_q_row_base[0] == -1


def test_an_align_only_propose_writes_no_q_and_keeps_other_slots():
    st, a = staging()
    stage(st, batch(["d"]))
    d = a.q_row_base[0]
    rows = stage(st, batch(["m1", "m2"]), verifiable=False, verifies=False)
    assert a.q_row_base[:2].tolist() == [-1, -1]
    assert rows.q_row_base == 2
    assert "m1" not in st.slots and "m2" not in st.slots
    stage(st, batch(["d"]))
    assert a.verify_q_row_base[0] == d


def test_a_request_re_prefilled_after_its_slot_expired_reads_its_new_slot():
    """Re-prefilled in chunks after its slot expired, a request finds no q
    until its final chunk claims a slot, and its first verify reads that
    slot."""
    st, a = staging(slots=1)
    stage(st, batch(["a"]))
    stage(st, batch(["b"]))  # a expires
    stage(st, batch(["a"]), verifiable=False, verifies=False)  # middle chunk
    stage(st, batch(["a"], final_chunk=[True]), verifies=False)
    claimed = a.q_row_base[0]
    stage(st, batch(["a"]))
    assert a.verify_q_row_base[0] == claimed


def test_a_mid_prompt_member_expired_by_its_own_batch_loses_nothing():
    """A skipped member keeps its map entry through the claims, so a new
    request in the same batch may expire it. Its drafts are dropped until its
    final chunk, which claims again before its first verify reads."""
    st, a = staging(slots=2)
    stage(st, batch(["m"]))
    stage(st, batch(["b"]))
    stage(
        st,
        batch(["m", "c"], final_chunk=[False, True]),
        verifies=False,
    )
    assert "m" not in st.slots
    assert a.q_row_base[0] == -1
    stage(st, batch(["m"], final_chunk=[True]), verifies=False)
    claimed = a.q_row_base[0]
    assert claimed >= 0
    stage(st, batch(["m"]))
    assert a.verify_q_row_base[0] == claimed


def test_an_all_greedy_step_does_not_touch_the_slots():
    """The runner passes ``verifies`` False for an all-greedy batch, whose
    exact-match verify reads no q: no lookup, no host write, no verify row
    published. The next sampled verify still finds its q."""
    st, a = staging()
    stage(st, batch(["s", "g"], [1.0, 0.0]))
    drafted = a.q_row_base[0]
    before = a.verify_q_row_base.copy()
    with mock.patch.object(
        st.slots, "verify_bases", wraps=st.slots.verify_bases
    ) as lookup:
        rows = stage(st, batch(["g"], [0.0]), verifies=False)
        lookup.assert_not_called()
        assert rows.verify_q_row_base is None
        np.testing.assert_array_equal(a.verify_q_row_base, before)
        rows = stage(st, batch(["s", "g"], [1.0, 0.0]))
        lookup.assert_called_once()
    assert rows.verify_q_row_base == 2
    assert a.verify_q_row_base[:2].tolist() == [drafted, -1]


def test_a_greedy_request_claims_no_slot_and_writes_no_q():
    """Its verify is exact match and never reads q; a sampled request beside
    it, filtered or not, still gets the rows its q is read from."""
    st, a = staging()
    for top_k in (-1, 5):
        stage(st, batch(["g", "s"], [0.0, 1.0], top_ks=[top_k, top_k]))
        assert a.q_row_base[0] == -1 and a.q_row_base[1] >= 0
        assert "g" not in st.slots and "s" in st.slots
    stage(st, batch(["g", "s"], [0.0, 1.0]))
    assert a.verify_q_row_base[0] == -1
    assert a.verify_q_row_base[1] == a.q_row_base[1]


def test_a_request_still_mid_prompt_claims_no_slot():
    """In a prefill batch where some requests finish their prompt and others
    do not, the unfinished ones' drafts are dropped, so they claim nothing."""
    st, a = staging()
    stage(
        st,
        batch(["done", "mid", "done2"], final_chunk=[True, False, True]),
        verifies=False,
    )
    assert a.q_row_base[1] == -1
    assert a.q_row_base[0] >= 0 and a.q_row_base[2] >= 0
    assert "mid" not in st.slots
    stage(st, batch(["mid"], final_chunk=[True]), verifies=False)
    assert "mid" in st.slots and a.q_row_base[0] >= 0


@pytest.mark.parametrize(
    "scheduled_batch, verifiable, samples_q",
    [
        (batch(["s", "g"], [1.0, 0.0]), True, True),
        (batch(["g", "h"], [0.0, 0.0]), True, False),
        (batch(["e"], [EPS]), True, False),
        (batch(["a", "b"]), False, False),
        (batch(["m", "n"], final_chunk=[False, False]), True, False),
        (batch(["d", "m"], final_chunk=[True, False]), True, True),
        (batch([]), True, False),
    ],
    ids=[
        "mixed",
        "all-greedy",
        "eps-temperature",
        "dummy-or-align-only",
        "all-mid-prompt",
        "one-final-chunk",
        "empty",
    ],
)
def test_a_step_samples_q_only_where_some_row_names_a_destination(
    scheduled_batch, verifiable, samples_q
):
    """`samples_q` is what picks the greedy block: False exactly when no row of
    the step was handed a q destination. `will_draw_q` answers the same
    predicate side-effect-free ahead of `sync_dp_metadata`."""
    st, a = staging()
    assert (
        st.will_draw_q(
            scheduled_batch,
            len(scheduled_batch.req_ids),
            drafts_verifiable=verifiable,
        )
        is samples_q
    )
    assert len(st.slots) == 0 and int(a.seed[0]) == 0
    stage(st, scheduled_batch, verifiable=verifiable, verifies=False)
    assert st.samples_q is samples_q
    assert st.draws_q is samples_q
    assert samples_q is bool((a.q_row_base >= 0).any())


def test_clearing_the_destinations_samples_no_q():
    st, _ = staging()
    stage(st, batch(["a"]))
    assert st.samples_q
    st.clear_destinations()
    assert not st.samples_q


def test_a_smaller_batch_clears_the_larger_ones_pad_rows():
    """The block runs at `running_bs >= scheduled_bs`; a pad row still naming a
    previous batch's slot would write its q into a live request's rows."""
    st, a = staging()
    assert stage(st, batch(list("abcd"))).q_row_base == 4
    rows = stage(st, batch(list("ab")))
    assert a.q_row_base[2:].tolist() == [-1, -1]
    assert rows.q_row_base == 4, "the cleared tail is published too"
    assert stage(st, batch(list("ab"))).q_row_base == 2


def test_the_philox_key_advances_once_per_step():
    st, a = staging()
    keys = []
    for _ in range(3):
        stage(st, batch(["a"]))
        keys.append(int(a.seed[0]))
    assert keys == [0, 1, 2]


def test_an_empty_batch_publishes_only_the_key_and_any_stale_tail():
    st, a = staging()
    stage(st, batch(["a", "b"]))
    rows = stage(st, batch([]))
    assert rows.seed == 1 and rows.verify_q_row_base is None
    assert rows.q_row_base == 2 and a.q_row_base[:2].tolist() == [-1, -1]


def test_a_propose_needs_a_staging_of_its_own():
    """Same batch size twice in a row is not enough: each propose must consume
    a staging of its own, or it would draft through stale row bases."""
    st, _ = staging()
    with pytest.raises(RuntimeError, match="fresh DSparkLossless.stage"):
        st.consume()
    for _ in range(2):
        stage(st, batch(["a", "b"]))
        st.consume()
        with pytest.raises(RuntimeError, match="fresh DSparkLossless.stage"):
            st.consume()


def test_clearing_the_destinations_keeps_the_slot_map():
    """What a draft-graph re-warm needs: no row writes q, yet requests that
    span it keep the slots their q lives in."""
    st, a = staging()
    stage(st, batch(["a", "b", "c"]))
    st.clear_destinations()
    assert a.q_row_base.tolist() == [-1] * MAX_BS
    assert {"a", "b", "c"} <= set(st.slots._slot_of)
    # The next step after it clears only what it must.
    assert stage(st, batch(["a"])).q_row_base == 1


# ---- the race draft's rows (`arm_race`) ---------------------------------------

RACE_ROWS = 2


def race_staging(race_slots=2 * RACE_ROWS, q_slots=2 * MAX_BS):
    st, a = staging(q_slots)
    a.race_row_base = np.full(MAX_BS, -1, np.int32)
    a.verify_race_row_base = np.full(MAX_BS, -1, np.int32)
    st.arm_race(
        DraftQSlots(race_slots, ROWS_PER_SLOT),
        RACE_ROWS,
        a.race_row_base,
        a.verify_race_row_base,
    )
    return st, a


def race_stage(st, scheduled_batch, running_bs=None, **kwargs):
    n = len(scheduled_batch.req_ids)
    return st.stage(
        scheduled_batch,
        n,
        drafts_verifiable=kwargs.get("verifiable", True),
        verifies=kwargs.get("verifies", True),
        running_bs=n if running_bs is None else running_bs,
    )


def test_a_raced_block_gives_its_sampled_requests_race_rows_and_a_verify_reads_them():
    """A block of at most the race's rows races: every sampled request claims
    race rows (a greedy one none), and its next verify reads both its q rows
    and its race rows; the verify says it races."""
    st, a = race_staging()
    rows = race_stage(st, batch(["a", "g"], [1.0, 0.0]))
    assert rows.race_row_base == 2
    assert rows.verify_race_row_base is None, "nothing drafted yet"
    raced = a.race_row_base[0]
    assert raced >= 0 and a.race_row_base[1] == -1
    assert not st.verify_races
    q_rows = a.q_row_base[0]
    rows = race_stage(st, batch(["a", "g"], [1.0, 0.0]))
    assert rows.verify_race_row_base == 2
    assert a.verify_q_row_base[0] == q_rows
    assert a.verify_race_row_base[:2].tolist() == [raced, -1]
    assert st.verify_races


def test_a_block_past_the_races_rows_drafts_top_n_and_its_verify_reads_no_race_rows():
    """The step's draft block runs ``running_bs`` rows: past the race's rows
    it drafts top-n, its requests get no race rows, and their next verify
    reads their q rows alone, looks no race slot up and does not race."""
    st, a = race_staging()
    race_stage(st, batch(["a"]))
    assert "a" in st._race.slots
    rows = race_stage(st, batch(["a"]), running_bs=RACE_ROWS + 1)
    assert rows.race_row_base is None, "the draft reads no race row"
    q_rows = a.q_row_base[0]

    def no_lookup(*args):
        raise AssertionError("a verify of top-n drafts looked a race slot up")

    st._race.slots.verify_bases = no_lookup
    rows = race_stage(st, batch(["a"]), running_bs=RACE_ROWS + 1)
    assert a.verify_q_row_base[0] == q_rows
    assert rows.verify_race_row_base is None
    assert not st.verify_races


def test_past_the_bound_with_no_raced_draft_outstanding_the_race_costs_nothing():
    """Once no q slot is marked raced, a block past the race's bound neither
    scans the marks nor writes or publishes a race row base, on the draft
    side or the verify side; the next raced block clears its pad rows back
    to the last raced block's claims."""
    st, a = race_staging(race_slots=8)
    race_stage(st, batch(["a", "b"]))
    race_stage(st, batch(["a", "b", "c"]), running_bs=RACE_ROWS + 1)
    assert not st._has_raced_slots, "every raced q slot was redrafted top-n"
    race_before = a.race_row_base.copy()
    verify_before = a.verify_race_row_base.copy()
    st._q_slot_raced = None  # any read or write of the marks now raises
    rows = race_stage(st, batch(["a", "b", "c"]), running_bs=RACE_ROWS + 1)
    assert rows.race_row_base is None and rows.verify_race_row_base is None
    assert not st.verify_races
    np.testing.assert_array_equal(a.race_row_base, race_before)
    np.testing.assert_array_equal(a.verify_race_row_base, verify_before)
    st._q_slot_raced = np.zeros(st.slots.num_slots, dtype=bool)
    # A raced block of one row after them: rows 1.. name no race slot.
    rows = race_stage(st, batch(["d"]))
    assert rows.race_row_base == 2, "publishes the last raced block's rows"
    assert a.race_row_base[0] >= 0 and (a.race_row_base[1:] == -1).all()


def test_raced_requests_that_leave_cost_nothing_after_one_step_past_the_bound():
    """Raced requests finish and new ones run past the race's bound: the
    first such step expires the raced q slots it did not claim and clears
    every mark, so from the next step no mark is read and no race row is
    written. A raced request that was only waiting verifies with no q row,
    lossless as any expiry."""
    st, a = race_staging(race_slots=8)
    race_stage(st, batch(["a", "b"]))
    race_stage(st, batch(["a", "b"]))
    assert st._has_raced_slots
    rows = race_stage(st, batch(["c", "d", "e"]), running_bs=RACE_ROWS + 1)
    assert rows.race_row_base is None
    assert not st._has_raced_slots and not st._q_slot_raced.any()
    assert "a" not in st.slots and "b" not in st.slots
    assert {"c", "d", "e"} <= set(st.slots._slot_of)
    race_before = a.race_row_base.copy()
    verify_before = a.verify_race_row_base.copy()
    marks = st._q_slot_raced
    st._q_slot_raced = None  # any read or write of the marks now raises
    rows = race_stage(st, batch(["c", "d", "e"]), running_bs=RACE_ROWS + 1)
    assert rows.race_row_base is None and rows.verify_race_row_base is None
    assert not st.verify_races
    np.testing.assert_array_equal(a.race_row_base, race_before)
    np.testing.assert_array_equal(a.verify_race_row_base, verify_before)
    st._q_slot_raced = marks
    rows = race_stage(st, batch(["a"]))
    assert a.verify_q_row_base[0] == -1
    assert rows.verify_race_row_base is None and not st.verify_races


def test_a_request_raced_again_after_a_top_n_block_keeps_its_race_slot():
    """A block past the race's rows gives no race slot back: a request that
    races again drafts into the one it held."""
    st, a = race_staging()
    race_stage(st, batch(["a"]))
    raced = a.race_row_base[0]
    race_stage(st, batch(["a"]), running_bs=RACE_ROWS + 1)
    rows = race_stage(st, batch(["a"]))
    assert a.race_row_base[0] == raced
    assert rows.verify_race_row_base is None, "its last draft was top-n"
    assert not st.verify_races
    race_stage(st, batch(["a"]))
    assert a.verify_race_row_base[0] == raced and st.verify_races


def test_a_raced_request_whose_race_slot_expired_is_verified_with_no_q():
    """Its one-entry q row alone is not the q it was drawn from, so its
    verify gets no q row either: the verify rejects its first draft and
    samples the target alone, as for an expired q slot."""
    st, a = race_staging(race_slots=1)
    race_stage(st, batch(["a"]))
    race_stage(st, batch(["b"]), verifies=False)  # a's race slot expires
    assert "a" in st.slots and "a" not in st._race.slots
    race_stage(st, batch(["a"]))
    assert a.verify_q_row_base[0] == -1
    assert a.verify_race_row_base[0] == -1
    assert not st.verify_races


def test_a_request_with_no_q_row_reads_no_race_row():
    """Where its q slot expired, its race rows (still held) are not read:
    the verify's accept ratios read the q row."""
    st, a = race_staging(q_slots=1)
    race_stage(st, batch(["a"]))
    race_stage(st, batch(["b"]), verifies=False)  # a's q slot expires
    assert "a" not in st.slots and "a" in st._race.slots
    race_stage(st, batch(["a"]))
    assert a.verify_q_row_base[0] == -1
    assert a.verify_race_row_base[0] == -1
    assert not st.verify_races


def test_a_verify_mixes_raced_and_top_n_requests():
    """Requests drafted by a raced block and by a top-n block verify in one
    batch, each by its own draft: a top-n request still holding a race slot
    from an earlier raced draft reads no race row."""
    st, a = race_staging(race_slots=4, q_slots=4)
    race_stage(st, batch(["t1"]))
    race_stage(st, batch(["t1", "t2", "t3"]), verifies=False)  # top-n: 3 > 2
    assert "t1" in st._race.slots, "t1 still holds its race slot"
    race_stage(st, batch(["r"]), verifies=False)
    race_stage(st, batch(["r", "t1"]))
    assert a.verify_race_row_base[0] >= 0
    assert a.verify_race_row_base[1] == -1
    assert (a.verify_q_row_base[:2] >= 0).all()
    assert st.verify_races


def test_race_rows_follow_the_q_rows_pad_and_clear_rules():
    """A smaller batch clears the larger one's pad race rows; an align-only
    step and a clear write none."""
    st, a = race_staging(race_slots=8)
    assert race_stage(st, batch(["a", "b"])).race_row_base == 2
    assert race_stage(st, batch(["a"])).race_row_base == 2, "clears pad row 1"
    assert a.race_row_base[1] == -1
    race_stage(st, batch(["c"]), verifiable=False, verifies=False)
    assert a.race_row_base[0] == -1
    race_stage(st, batch(["a"]))
    st.clear_destinations()
    assert (a.race_row_base == -1).all()


def test_unarmed_staging_publishes_no_race_rows():
    st, _ = staging()
    rows = stage(st, batch(["a"]))
    assert rows.race_row_base is None and rows.verify_race_row_base is None
    assert not st.races and not st.verify_races
