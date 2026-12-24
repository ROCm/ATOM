# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The host half of a lossless draft step.

`DSparkLossless` owns a `DraftQStaging`, which owns the `DraftQSlots` and
writes the row bases the draft head writes through and the accept kernel reads
through; where the race draft is armed (`arm_race`), also the race's own slot
map and its row bases.
"""

from typing import NamedTuple

import numpy as np

from atom.sampling_params import is_greedy
from atom.spec_decode.draft_q_slots import DraftQSlots


def race_takes_block(running_bs: int, race_rows: int) -> bool:
    """Whether the race draft takes a draft block of ``running_bs`` rows: the
    one decision, over the one bound (`RaceWork.race_rows`), that the host's
    staging (`DraftQStaging.stage`) and the draft head
    (`DSparkMarkovHead.sample_block`) both take."""
    return running_bs <= race_rows


class StagedRows(NamedTuple):
    """How many leading rows of each staged buffer to publish (None: none)."""

    seed: int
    q_row_base: int | None
    verify_q_row_base: int | None
    race_row_base: int | None = None
    verify_race_row_base: int | None = None


class _RaceStaging(NamedTuple):
    """The race draft's host state: its slot map (a slot a raced request's
    ``rows_per_slot`` race rows), the most rows a block races (the race
    work's own `RaceWork.race_rows`), and the staged row bases."""

    slots: DraftQSlots
    race_rows: int
    row_base: np.ndarray
    verify_row_base: np.ndarray


class DraftQStaging:
    """The host half of a lossless draft step: what to stage, row by row.

    Writes, into numpy views of `DSparkLossless`'s pinned staging buffers, the
    inputs the captured draft head and the ratio verify read beyond the
    target's own (temperatures and filters, which the draft reads from the
    runner): the Philox step, each row's q destination and each request's
    verify q row, and with the race armed each row's race destination and
    each request's verify race row. `stage` returns how many leading rows of
    each buffer to publish (`StagedRows`); `DSparkLossless.stage` turns those
    into the runner's publication counts. Free of torch and aiter, so the
    policy is testable on any host.
    """

    def __init__(
        self,
        slots: DraftQSlots,
        *,
        seed,
        q_row_base,
        verify_q_row_base,
    ):
        self.slots = slots
        self._seed = seed
        self._dest = q_row_base
        self._verify = verify_q_row_base
        self._step = 0
        # Leading destination rows that may still name a slot.
        self._dest_hi = 0
        # Staged since the last propose consumed a staging.
        self._fresh = False
        # Some row of the staged step names a q destination.
        self._samples_q = False
        self._race = None
        # Whether each q slot's last draft was raced (with the race armed).
        self._q_slot_raced = None
        # Some q slot may be marked raced: set by a raced block, cleared by the
        # first drafting block past the race's bound (which expires the raced
        # q slots it did not claim), so past the bound the host's race
        # bookkeeping costs one step.
        self._has_raced_slots = False
        # Leading race destination rows that may still name a race slot.
        self._race_dest_hi = 0
        # Some request of the staged verify was raced.
        self._verify_races = False

    def arm_race(self, slots: DraftQSlots, race_rows: int, row_base, verify_row_base):
        """Stage the race draft too: a block `race_takes_block` over
        ``race_rows`` (the race work's `RaceWork.race_rows`) races, each of
        its sampled requests claiming a slot of ``slots`` (``rows_per_slot``
        race rows), written into ``row_base``; a verify reads each request's
        from ``verify_row_base``."""
        self._race = _RaceStaging(slots, race_rows, row_base, verify_row_base)
        self._q_slot_raced = np.zeros(self.slots.num_slots, dtype=bool)
        self._has_raced_slots = False
        self._race_dest_hi = 0
        row_base[:] = -1
        verify_row_base[:] = -1

    @property
    def races(self) -> bool:
        """Whether the race draft is armed (`arm_race`)."""
        return self._race is not None

    @property
    def verify_races(self) -> bool:
        """Whether some request of the staged verify was raced: its race
        verify runs (`DSparkLossless.after_ratio_verify`), else it launches
        nothing."""
        return self._verify_races

    @property
    def draws_q(self) -> bool:
        """Backward-compatible alias for :attr:`samples_q`."""
        return self._samples_q

    def _skip_mask(self, batch, bs: int):
        skip = is_greedy(batch.temperatures[:bs])
        if batch.is_final_chunk is not None:
            skip |= ~np.asarray(batch.is_final_chunk[:bs], dtype=bool)
        return skip

    def will_draw_q(self, batch, bs: int, *, drafts_verifiable: bool) -> bool:
        """Pure query matching the ``samples_q`` bit :meth:`stage` computes for
        this batch, so ``ModelRunner.prepare_model`` can fold it into the
        single per-step DP metadata sync before ``prepare_sample`` runs."""
        if not (drafts_verifiable and bs):
            return False
        return not bool(self._skip_mask(batch, bs).all())

    def stage(
        self,
        batch,
        bs: int,
        *,
        drafts_verifiable: bool,
        verifies: bool,
        running_bs: int,
    ):
        """Stage one step and return the rows to publish (`StagedRows`).

        ``drafts_verifiable``: this step's propose emits drafts a later verify
        may read. False for a dummy forward and an align-only middle chunk:
        those claim no slot and write no q, so their ids (warmup's 0..n-1, the
        DP dummy's -1) never enter the slot map.

        ``verifies``: this forward's verify reads q: it scores drafts
        (`ModelRunner._verifies_drafts`) and the batch is not all greedy, the
        gate `postprocess` asks `DSparkLossless.verify_inputs` under. False for
        a prefill, align-only, dummy or all-greedy forward: no lookup is made
        and no verify row is published, so the device rows keep an earlier
        step's bases, which nothing reads.

        ``running_bs``: the rows the step's draft block runs (the forward's
        `ForwardMode.running_bs`; required, never inferred from ``bs``). With
        the race armed, the block races where `race_takes_block` says so, the
        decision the draft head takes on the same number
        (`DSparkMarkovHead.sample_block`).

        With the race armed, its bookkeeping (the q slots' raced marks, the
        race slot lookups and race row writes) runs only where the block
        races or some q slot is marked raced; the first drafting block past
        the race's bound clears every mark (`_claim_race_rows`), and from then
        on it does nothing. A row base nobody reads this step
        is not published (None): the draft's race rows where the block does
        not race, the verify's where `verify_races` is False.
        """
        # The Philox key. A plain SPMD counter, so every TP rank reaches the
        # same number without exchanging it.
        self._seed[0] = self._step
        self._step = (self._step + 1) & 0x7FFFFFFF
        self._fresh = True
        req_ids = batch.req_ids[:bs]
        race = self._race
        self._verify_races = False
        # The race row bases' published rows (None: none, nothing changed).
        race_rows = None
        # Verify bases before claims: a claim may hand a slot to a new request,
        # and a request's verify must still read the slot its drafts came from.
        verify_rows = None
        if verifies:
            self.slots.verify_bases(req_ids, self._verify)
            if race is not None and self._has_raced_slots:
                self._verify_race_bases(req_ids, bs)
            verify_rows = bs or None
        # Every row the block runs must name a destination, the pad rows up to
        # `running_bs` included, and a pad row left holding a larger previous
        # batch's base would write its q into a live request's slot. So clear
        # back down to wherever the last claim reached.
        hi = max(bs, self._dest_hi)
        if drafts_verifiable and bs:
            # Per request, rows whose q nobody reads claim no slot and write no
            # q (the draft still emits the argmax for them):
            # * a greedy request: its verify is exact match against the target
            #   argmax;
            # * a request still mid-prompt in a mixed prefill batch: its drafts
            #   are dropped, like a whole align-only batch's.
            skip = is_greedy(batch.temperatures[:bs])
            if batch.is_final_chunk is not None:
                skip |= ~np.asarray(batch.is_final_chunk[:bs], dtype=bool)
            skip = skip if skip.any() else None
            self.slots.claim_bases(req_ids, self._dest, skip)
            if race is not None:
                race_rows = self._claim_race_rows(req_ids, bs, skip, running_bs)
            self._dest[bs:hi] = -1
            self._dest_hi = bs
            self._samples_q = skip is None or not skip.all()
        else:
            self._dest[:hi] = -1
            if race is not None:
                race_rows = max(hi, self._race_dest_hi)
                race.row_base[:race_rows] = -1
                self._race_dest_hi = 0
            self._dest_hi = 0
            self._samples_q = False
        return StagedRows(
            seed=1,
            q_row_base=hi or None,
            verify_q_row_base=verify_rows,
            race_row_base=race_rows or None,
            verify_race_row_base=verify_rows if self._verify_races else None,
        )

    def _verify_race_bases(self, req_ids, bs: int) -> None:
        """Each request's verify race row (-1: not raced), after its q row:
        a request whose last draft the race drew reads both; one whose race
        slot expired since gets no q row either, as its one-entry q row alone
        is not the q it was drawn from (the verify then rejects its first
        draft and samples the target alone); one the top-n draft drew, or with
        no q row, gets no race row. Called only while some q slot may be
        marked raced (`_has_raced_slots`)."""
        race = self._race
        race_base = race.verify_row_base[:bs]
        q_base = self._verify[:bs]
        has_q = q_base >= 0
        raced = np.zeros(bs, dtype=bool)
        raced[has_q] = self._q_slot_raced[q_base[has_q] // self.slots.rows_per_slot]
        if not raced.any():
            # every draft of the verify is top-n: no race slot to look up,
            # and no race row is published (`verify_races` stays False)
            return
        race.slots.verify_bases(req_ids, race.verify_row_base)
        q_base[raced & (race_base < 0)] = -1
        race_base[~raced] = -1
        self._verify_races = bool((race_base >= 0).any())

    def _claim_race_rows(self, req_ids, bs: int, skip, running_bs: int) -> int | None:
        """The race destinations of a drafting step, and how many leading race
        row bases to publish (None: none, the draft reads no race row).

        Where its block races (`race_takes_block`), every request that claimed
        a q slot claims a race slot too, and its q slot is marked raced; the
        rows to publish reach back down to the last raced block's claims, so
        its pad rows are cleared on the device too.

        A block past the race's bound touches no race slot and writes no race
        row. The first such block ends the race bookkeeping, whatever became
        of the raced requests: the q slots it claimed draft top-n, and every
        other q slot still marked raced is expired (`DraftQSlots.expire`), so
        no raced draft is left to verify and the marks are cleared. A request
        that finished loses nothing; one still waiting (a prefill burst) gets
        no q row at its verify, which rejects its first draft and samples the
        target alone, as any expiry does. From then until the next raced
        block, staging reads no mark. A race slot its requests still hold is
        read by no verify and expires like any."""
        race = self._race
        if race_takes_block(running_bs, race.race_rows):
            q_base = self._dest[:bs]
            self._q_slot_raced[q_base[q_base >= 0] // self.slots.rows_per_slot] = True
            self._has_raced_slots = True
            race.slots.claim_bases(req_ids, race.row_base, skip)
            # Pad rows up to `running_bs` must name no race slot: clear back
            # down to wherever the last raced block's claims reached, on the
            # host and, by publishing that far, on the device. Race rows from
            # `_race_dest_hi` up are -1 on both already.
            race_hi = max(bs, self._race_dest_hi)
            race.row_base[bs:race_hi] = -1
            self._race_dest_hi = bs
            return race_hi
        if self._has_raced_slots:
            raced = self._q_slot_raced
            q_base = self._dest[:bs]
            raced[q_base[q_base >= 0] // self.slots.rows_per_slot] = False
            self.slots.expire(np.flatnonzero(raced).tolist())
            raced[:] = False
            self._has_raced_slots = False
        return None

    @property
    def samples_q(self) -> bool:
        """Whether some row of the staged step names a q destination. False
        for an all-greedy, dummy or align-only step, or one whose every row is
        mid-prompt: its draft writes no q, and its drafts are verified by
        exact match or dropped, so the greedy block may draft it instead
        (`DSparkProposer.block_greedy`). That block also drafts each row's
        argmax, but of logits its own GEMV sums in another order than the
        sampled block's, so where two logits nearly tie it may draft another
        id: that changes which drafts are proposed, not what the step
        emits."""
        return self._samples_q

    def consume(self) -> None:
        """Claim the staging for the propose about to run, or refuse one that
        an earlier propose already drafted through: a second propose without
        a `stage` would draft through stale destination rows, into slots other
        requests may own by now. Every forward path stages
        (`ModelRunner.prepare_sample`) before it proposes."""
        if not self._fresh:
            raise RuntimeError(
                "propose without a fresh DSparkLossless.stage: the q row bases "
                "are an earlier propose's"
            )
        self._fresh = False

    def clear_destinations(self) -> None:
        """Point every host-side destination row at no q row."""
        self._dest[:] = -1
        if self._race is not None:
            self._race.row_base[:] = -1
            self._race_dest_hi = 0
        self._dest_hi = 0
        self._samples_q = False
