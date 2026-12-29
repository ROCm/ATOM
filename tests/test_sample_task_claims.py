# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The draft sampling's task claims (`queue.claim_unit`) on the CPU: each
protocol modelled step by step, every interleaving of its CTAs' steps
explored (a finished CTA's place taken by one not yet started, in any order).

* ``split`` (`q_select_and_sample`), at every residency (the CTAs a GPU
  runs at once): a token's units, each a CTA's, claimed with a constant tag,
  a unit no CTA holds claimed and run by a CTA whose pass-0 wait would be on
  it; each unit's entries staged with the token's staging tag (none from a
  unit that selects none), polled by unit 0's holder, which samples --
  unit 0's entries, where its own CTA holds it and takes no rescue, kept in
  that CTA's threads; the counter's CTAs finished, the last of them
  zeroing the words and moving the tag on.
* over TP ranks (`markov_sample_across_ranks`), two launches in a row, one
  CTA of a rank resident at a time: a rank's tasks claimed with the launch's
  tag, a token's candidates and an owned token's sampling each run only
  where its claim won, a wait claiming and running a task no CTA holds.

Every interleaving finishes (no reachable state but the final one leaves
every CTA blocked, and no state returns to itself through others); each
unit's entries are handed to the sampler (staged, or kept in its threads)
and each owned token sampled exactly once; no candidates are
read past their overwrite; the words are left as the next launch takes
them."""

from typing import NamedTuple

import pytest

CLAIMED = 1


def explore(initial, successors, check_final):
    """Every state reachable from ``initial`` through ``successors(state)``
    (the states one step on; a step that changes nothing is none): none
    without a successor but a final one (``check_final(state)`` asserts its
    words and says whether it is final), no cycle. -> the number of states
    reached."""
    seen, on_path = {initial}, {initial}
    stack = [(initial, iter(successors(initial)))]
    num_final = 0
    while stack:
        state, nexts = stack[-1]
        following = next(nexts, None)
        if following is None:
            stack.pop()
            on_path.discard(state)
            continue
        assert following not in on_path, f"a cycle through {following}"
        if following in seen:
            continue
        seen.add(following)
        followers = successors(following)
        if not followers:
            assert check_final(following), f"blocked: {following}"
            num_final += 1
            continue
        on_path.add(following)
        stack.append((following, iter(followers)))
    assert num_final > 0
    return len(seen)


def replace_at(values, index, value):
    return values[:index] + (value,) + values[index + 1 :]


# -- split: a token's units, a CTA a unit -------------------------------------

#: A wave's pass-0 check of its unit (`top_k_radix_select.arrived_unit_hists`
#: with the claims): its bins to read, its claim to read, spinning on a held
#: unit, kept, or masked for the CTA's rescue.
BINS, CLAIM, SPIN, KEPT, MASKED = range(5)


class SplitCta(NamedTuple):
    pc: str
    held: tuple
    waves: tuple
    mask: tuple
    rescue_index: int
    is_last_to_finish: bool
    #: the staging tag read at its start (`_staging_tag`)
    tag: int


class Split(NamedTuple):
    claims: tuple
    arrived: tuple  # (pass 0, pass 1), a flag a unit
    counter: int  # CTAs finished
    #: the staging tag word (`STAGING_TAG_WORD`)
    tag_word: int
    #: the times each unit's entries were handed to the sampler
    num_hand_offs: tuple
    #: the tag of each unit's staged entries (0: none staged)
    entries: tuple
    #: whether each unit's entries are kept in the sampler's threads, none
    #: staged (`q_select_and_sample`'s ``hand_off_own_unit``)
    is_kept_in_threads: tuple
    num_samples: int
    ctas: tuple  # None not started, "done", else a SplitCta


class SplitShape(NamedTuple):
    num_units: int
    num_resident_ctas: int
    #: the units that select no entry, so stage none
    empty_units: tuple = ()
    #: False: every wave spins on its unit whether or not a CTA holds it
    #: (a positive control's wait)
    checks_claims: bool = True
    #: True: the sampler zeroes the arrival words past its sampling (a
    #: positive control's broken protocol), not the last CTA to finish
    is_arrival_cleared_by_sampler: bool = False


def put(state: Split, pass_index: int, unit: int) -> Split:
    """Unit ``unit``'s histogram of the pass arrived (`hist_arrive`), once."""
    assert not state.arrived[pass_index][unit], (pass_index, unit, state)
    passes = replace_at(state.arrived[pass_index], unit, True)
    return state._replace(arrived=replace_at(state.arrived, pass_index, passes))


def split_check(state: Split, cta: SplitCta, checks_claims: bool):
    """The pass-0 check's steps: a wave's each, then past them all the
    barrier (`q_select_and_sample`'s ``rescue_units``). Not
    ``checks_claims``: every wave spins on its unit whether or not a CTA
    holds it (the positive control's wait)."""
    steps = []
    for unit, wave in enumerate(cta.waves):
        after = None
        if wave == BINS:
            after = KEPT if state.arrived[0][unit] else CLAIM
        elif wave == CLAIM:
            is_held = state.claims[unit] == CLAIMED or not checks_claims
            after = SPIN if is_held else MASKED
        elif wave == SPIN and state.arrived[0][unit]:
            after = KEPT
        if after is not None:
            steps.append(
                (state, cta._replace(waves=replace_at(cta.waves, unit, after)))
            )
    if all(wave in (KEPT, MASKED) for wave in cta.waves):
        mask = tuple(unit for unit, wave in enumerate(cta.waves) if wave == MASKED)
        steps.append((state, cta._replace(pc="rescue" if mask else "put1", mask=mask)))
    return steps


def split_rescue(state: Split, cta: SplitCta):
    """`q_select_and_sample`'s ``rescue_and_select``: each masked unit
    claimed, a won one's pass-0 put a step past its claim."""
    if cta.pc == "rescue_put":
        return [(put(state, 0, cta.held[-1]), cta._replace(pc="rescue"))]
    if cta.rescue_index == len(cta.mask):
        return [(state, cta._replace(pc="rescued"))]
    unit = cta.mask[cta.rescue_index]
    claims = replace_at(state.claims, unit, CLAIMED)
    following = cta._replace(rescue_index=cta.rescue_index + 1)
    if state.claims[unit] != CLAIMED:
        following = following._replace(pc="rescue_put", held=cta.held + (unit,))
    return [(state._replace(claims=claims), following)]


def split_stage(state: Split, cta: SplitCta, shape: SplitShape):
    """Past the pass-1 wait: the held units' entries handed off -- unit 0's,
    where it is the CTA's own (its first held) and the CTA takes no rescue,
    kept in its threads; any other's staged (entries of the CTA's tag where
    the unit selects any) -- then unit 0's holder polls the staged."""
    num_hand_offs, entries, is_kept_in_threads = (
        state.num_hand_offs,
        state.entries,
        state.is_kept_in_threads,
    )
    keeps_unit_0 = cta.held[:1] == (0,) and not cta.mask
    for unit in cta.held:
        num_hand_offs = replace_at(num_hand_offs, unit, num_hand_offs[unit] + 1)
        if unit == 0 and keeps_unit_0:
            is_kept_in_threads = replace_at(is_kept_in_threads, unit, True)
        elif unit not in shape.empty_units:
            entries = replace_at(entries, unit, cta.tag)
    pc = "poll" if 0 in cta.held else "finish"
    handed = state._replace(
        num_hand_offs=num_hand_offs,
        entries=entries,
        is_kept_in_threads=is_kept_in_threads,
    )
    return [(handed, cta._replace(pc=pc))]


def split_finish(state: Split, cta: SplitCta, shape: SplitShape):
    """The sampler's poll, its add and its sampling; any other CTA's
    `_finish`; then the last CTA to finish's words."""
    num_units = len(state.claims)
    cleared = ((False,) * num_units,) * 2
    if cta.pc == "poll":
        staged_units = [
            unit
            for unit in range(num_units)
            if unit not in shape.empty_units and not state.is_kept_in_threads[unit]
        ]
        if any(state.entries[unit] != cta.tag for unit in staged_units):
            return []
        return [(state, cta._replace(pc="add"))]
    if cta.pc in ("add", "finish"):
        is_last_to_finish = state.counter + 1 == num_units
        following = cta._replace(is_last_to_finish=is_last_to_finish)
        if cta.pc == "add":
            following = following._replace(pc="sample")
        elif is_last_to_finish:
            following = following._replace(pc="clear")
        else:
            following = "done"
        return [(state._replace(counter=state.counter + 1), following)]
    if cta.pc == "sample":
        sampled = state._replace(num_samples=state.num_samples + 1)
        if shape.is_arrival_cleared_by_sampler:
            sampled = sampled._replace(arrived=cleared)
        following = cta._replace(pc="clear") if cta.is_last_to_finish else "done"
        return [(sampled, following)]
    assert cta.pc == "clear", cta
    words = state._replace(counter=0, claims=(0,) * num_units, tag_word=cta.tag)
    if not shape.is_arrival_cleared_by_sampler:
        words = words._replace(arrived=cleared)
    return [(words, "done")]


def split_steps(state: Split, cta_idx: int, cta: SplitCta, shape: SplitShape):
    """CTA ``cta_idx``'s next steps (its unit ``cta_idx``): [(the state past
    it, the CTA past it)]."""
    if cta.pc == "claim":
        claims = replace_at(state.claims, cta_idx, CLAIMED)
        if state.claims[cta_idx] == CLAIMED:
            return [(state._replace(claims=claims), cta._replace(pc="finish"))]
        held = (cta_idx,)
        return [(state._replace(claims=claims), cta._replace(pc="put0", held=held))]
    if cta.pc == "put0":
        return [(put(state, 0, cta_idx), cta._replace(pc="check"))]
    if cta.pc == "check":
        return split_check(state, cta, shape.checks_claims)
    if cta.pc in ("rescue", "rescue_put"):
        return split_rescue(state, cta)
    if cta.pc == "rescued":
        if all(state.arrived[0][unit] for unit in cta.mask):
            return [(state, cta._replace(pc="put1"))]
        return []
    if cta.pc == "put1":
        following = state
        for unit in cta.held:
            following = put(following, 1, unit)
        return [(following, cta._replace(pc="wait1"))]
    if cta.pc == "wait1":
        if not all(state.arrived[1]):
            return []
        return split_stage(state, cta, shape)
    return split_finish(state, cta, shape)


def split_successors(state: Split, shape: SplitShape):
    num_units = len(state.claims)
    running = sum(cta not in (None, "done") for cta in state.ctas)
    out = []
    for cta_idx, cta in enumerate(state.ctas):
        if cta is None and running < shape.num_resident_ctas:
            started = SplitCta(
                "claim", (), (BINS,) * num_units, (), 0, False, state.tag_word + 1
            )
            out.append(state._replace(ctas=replace_at(state.ctas, cta_idx, started)))
        if cta in (None, "done"):
            continue
        out += [
            following._replace(ctas=replace_at(following.ctas, cta_idx, after))
            for following, after in split_steps(state, cta_idx, cta, shape)
        ]
    return out


def split_final(state: Split, shape: SplitShape) -> bool:
    if not all(cta == "done" for cta in state.ctas):
        return False
    num_units = len(state.claims)
    assert state.num_samples == 1, state
    assert state.num_hand_offs == (1,) * num_units, state
    assert not any(state.is_kept_in_threads[1:]), state
    assert state.entries == tuple(
        0 if unit in shape.empty_units or state.is_kept_in_threads[unit] else 1
        for unit in range(num_units)
    ), state
    assert state.claims == (0,) * num_units, state
    assert state.counter == 0, state
    assert state.tag_word == 1, state
    assert state.arrived == ((False,) * num_units,) * 2, state
    return True


def explore_split(shape: SplitShape) -> int:
    num_units = shape.num_units
    initial = Split(
        claims=(0,) * num_units,
        arrived=((False,) * num_units,) * 2,
        counter=0,
        tag_word=0,
        num_hand_offs=(0,) * num_units,
        entries=(0,) * num_units,
        is_kept_in_threads=(False,) * num_units,
        num_samples=0,
        ctas=(None,) * num_units,
    )
    return explore(
        initial,
        lambda state: split_successors(state, shape),
        lambda state: split_final(state, shape),
    )


@pytest.mark.parametrize(
    "num_units, num_resident_ctas", [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
)
@pytest.mark.parametrize("empty", ["none", "unit 0", "the last unit"])
def test_a_split_token_finishes_at_any_residency(num_units, num_resident_ctas, empty):
    empty_units = {"none": (), "unit 0": (0,), "the last unit": (num_units - 1,)}
    shape = SplitShape(num_units, num_resident_ctas, empty_units[empty])
    assert explore_split(shape) > 1


def test_split_waves_spinning_on_every_unit_block_below_full_residency():
    """The positive control: every wave spinning on its unit, held by a
    running CTA or not, blocks where the token's units are not all
    resident."""
    with pytest.raises(AssertionError, match="blocked"):
        explore_split(SplitShape(3, 2, checks_claims=False))


def test_a_sampler_zeroing_the_arrival_words_can_block_a_unit_with_no_entry():
    """The positive control: the sampler zeroing the arrival words past its
    sampling blocks a CTA whose unit stages no entry, still in its pass-1
    wait as the sampler polls the other units' entries."""
    with pytest.raises(AssertionError, match="blocked"):
        explore_split(
            SplitShape(2, 2, empty_units=(1,), is_arrival_cleared_by_sampler=True)
        )


# -- over TP ranks: two launches in a row --------------------------------------


class Shape(NamedTuple):
    tp_size: int
    num_tokens: int
    grid: int
    num_resident_ctas: int
    #: the task positions of a wait's segment, a wave's lanes
    #: (`_spin_or_claim`)
    wave_size: int = 2
    num_launches: int = 2
    #: False: the sampling's owner runs whatever its verdict (the positive
    #: control's broken protocol)
    owner_heeds_verdict: bool = True

    def num_owned(self, rank):
        return len(range(rank, self.num_tokens, self.tp_size))

    def tasks(self, rank, phase, cta_idx):
        count = self.num_owned(rank) if phase == 1 else self.num_tokens
        return range(cta_idx, count, self.grid)

    def check_end(self, rank, phase):
        """A wait's checked positions: a sampling's every token's
        candidates, a store's every task of the rank."""
        return self.num_tokens + (0 if phase == 1 else self.num_owned(rank))


class Across(NamedTuple):
    """Every rank's words: ``claims[rank][position]`` the launch tag last
    swapped in; ``candidates[owner][token][source]`` the tag of the source
    rank's candidate row (and its flag) in the owner's buffer;
    ``q_rows[rank][token]`` the tag of the token's q row there;
    ``launches[rank]`` the launch it runs (past the last: finished),
    ``finished[rank]`` its CTAs finished, ``ctas[rank]`` its CTAs (None not
    started, "done", else (phase, task index, frames)); ``samples`` each
    (launch, rank, owned index)'s runs."""

    claims: tuple
    candidates: tuple
    q_rows: tuple
    launches: tuple
    finished: tuple
    ctas: tuple
    samples: tuple


class Wait(NamedTuple):
    """A wait's frame (`await_flags`): its flags (``target`` a token's
    candidates, else its q row), positions ``[0, check_end)``."""

    on_candidates: bool
    target: int
    check_end: int
    stage: str  # "first" poll, "claims" of a segment to read, "decide"
    segment: int = 0
    checked: int = 0
    unheld: int = -1


#: A task's frames: ("candidates", token, claims_first, stage),
#: ("sample", owned index, stage), a Wait; innermost last.


def swap(world: Across, rank, position, launch):
    """The rank's claim at ``position`` swapped to ``launch``: (world, the
    tag before)."""
    claims = replace_at(world.claims[rank], position, launch)
    before = world.claims[rank][position]
    return world._replace(claims=replace_at(world.claims, rank, claims)), before


def set_cta(world: Across, rank, cta_idx, cta):
    """CTA ``cta_idx`` of ``rank`` as ``cta``; the rank's last CTA done
    starts its next launch (past its every q row read)."""
    ctas = replace_at(world.ctas, rank, replace_at(world.ctas[rank], cta_idx, cta))
    world = world._replace(ctas=ctas)
    if cta != "done":
        return world
    finished = world.finished[rank] + 1
    if finished < len(ctas[rank]):
        return world._replace(finished=replace_at(world.finished, rank, finished))
    return world._replace(
        finished=replace_at(world.finished, rank, 0),
        launches=replace_at(world.launches, rank, world.launches[rank] + 1),
        ctas=replace_at(ctas, rank, (None,) * len(ctas[rank])),
    )


def wait_steps(world: Across, shape: Shape, rank, cta_idx, wait: Wait):
    """[(world, frames replacing the wait)] (`_spin_or_claim`): the flags
    in, the wait done; else from the CTA's segment, a segment's claims read,
    then the flags read and the first unheld position claimed -- won, it run
    and the wait polled first again; once around, the flags alone."""
    launch = world.launches[rank]
    if wait.on_candidates:
        is_in = all(tag == launch for tag in world.candidates[rank][wait.target])
    else:
        is_in = world.q_rows[rank][wait.target] == launch
    num_segments = -(-wait.check_end // shape.wave_size)
    if wait.stage == "first":
        spinning = wait._replace(
            stage="claims", segment=cta_idx % num_segments, checked=0
        )
        return [(world, () if is_in else (spinning,))]
    if wait.stage == "claims":
        if wait.checked == num_segments:
            return [(world, ())] if is_in else []
        first = wait.segment * shape.wave_size
        free = [
            position
            for position in range(first, min(first + shape.wave_size, wait.check_end))
            if world.claims[rank][position] != launch
        ]
        return [
            (world, (wait._replace(stage="decide", unheld=free[0] if free else -1),))
        ]
    assert wait.stage == "decide", wait
    if wait.unheld < 0:
        advanced = wait._replace(
            stage="claims",
            segment=(wait.segment + 1) % num_segments,
            checked=wait.checked + 1,
        )
        return [(world, () if is_in else (advanced,))]
    world, before = swap(world, rank, wait.unheld, launch)
    if before == launch:
        return [(world, () if is_in else (wait._replace(stage="claims"),))]
    if wait.unheld < shape.num_tokens:
        claimed = ("candidates", wait.unheld, False, 1)
    else:
        claimed = ("sample", wait.unheld - shape.num_tokens, "wait")
    return [(world, (wait._replace(stage="first"), claimed))]


def sample_steps(world: Across, shape: Shape, rank, frame):
    """A sampling's frame: the owner's claim (its verdict), the wait on
    every rank's candidates, then the run: the candidates read, the q row
    pushed to every rank."""
    _, owned_index, stage = frame
    launch = world.launches[rank]
    token = owned_index * shape.tp_size + rank
    if stage == "swap":
        world, before = swap(world, rank, shape.num_tokens + owned_index, launch)
        if before == launch and shape.owner_heeds_verdict:
            return [(world, ())]
        stage = "wait"
    if stage == "wait":
        wait = Wait(True, token, shape.check_end(rank, 1), "first")
        return [(world, (("sample", owned_index, "run"), wait))]
    assert stage == "run", frame
    assert all(
        tag == launch for tag in world.candidates[rank][token]
    ), f"candidates read past their overwrite: {world}"
    samples = dict(world.samples)
    key = (launch, rank, owned_index)
    samples[key] = samples.get(key, 0) + 1
    q_rows = tuple(replace_at(row, token, launch) for row in world.q_rows)
    return [(world._replace(q_rows=q_rows, samples=tuple(sorted(samples.items()))), ())]


def frame_steps(world: Across, shape: Shape, rank, cta_idx, frames):
    """[(world, frames)] one step of the innermost frame on."""
    frame, outer = frames[-1], frames[:-1]
    if isinstance(frame, Wait):
        steps = wait_steps(world, shape, rank, cta_idx, frame)
    elif frame[0] == "sample":
        steps = sample_steps(world, shape, rank, frame)
    else:
        _, token, claims_first, stage = frame
        launch = world.launches[rank]
        if stage == 0 and claims_first:
            # lost: the task the other CTA's to finish (its heads, stored
            # again with the same bytes, no flag: not modelled)
            world, before = swap(world, rank, token, launch)
            run = () if before == launch else (("candidates", token, True, 1),)
            steps = [(world, run)]
        else:
            owner = token % shape.tp_size
            rows = world.candidates[owner]
            row = replace_at(rows[token], rank, launch)
            candidates = replace_at(
                world.candidates, owner, replace_at(rows, token, row)
            )
            steps = [(world._replace(candidates=candidates), ())]
    return [(after, outer + inner) for after, inner in steps]


def cta_steps(world: Across, shape: Shape, rank, cta_idx, cta):
    """CTA ``cta_idx``'s next worlds: its phases' tasks in turn, a task's
    frames stepped until none is left."""
    phase, index, frames = cta
    if frames:
        return [
            set_cta(after, rank, cta_idx, (phase, index + (not inner), inner))
            for after, inner in frame_steps(world, shape, rank, cta_idx, frames)
        ]
    if phase == 3:
        return [set_cta(world, rank, cta_idx, "done")]
    tasks = shape.tasks(rank, phase, cta_idx)
    if index == len(tasks):
        return [set_cta(world, rank, cta_idx, (phase + 1, 0, ()))]
    task = tasks[index]
    first_frame = (
        ("candidates", task, True, 0),
        ("sample", task, "swap"),
        Wait(False, task, shape.check_end(rank, 2), "first"),
    )[phase]
    return [set_cta(world, rank, cta_idx, (phase, index, (first_frame,)))]


def across_successors(world: Across, shape: Shape):
    out = []
    for rank in range(shape.tp_size):
        if world.launches[rank] > shape.num_launches:
            continue
        ctas = world.ctas[rank]
        running = sum(cta not in (None, "done") for cta in ctas)
        for cta_idx, cta in enumerate(ctas):
            if cta is None and running < shape.num_resident_ctas:
                out.append(set_cta(world, rank, cta_idx, (0, 0, ())))
            if cta in (None, "done"):
                continue
            out += cta_steps(world, shape, rank, cta_idx, cta)
    return out


def across_final(world: Across, shape: Shape) -> bool:
    if any(launch <= shape.num_launches for launch in world.launches):
        return False
    samples = dict(world.samples)
    for launch in range(1, shape.num_launches + 1):
        for rank in range(shape.tp_size):
            for owned_index in range(shape.num_owned(rank)):
                key = (launch, rank, owned_index)
                num_samples = samples.get(key, 0)
                assert num_samples == 1, f"{key} sampled {num_samples} times: {world}"
    assert all(tag == shape.num_launches for row in world.q_rows for tag in row)
    return True


def explore_across(shape: Shape) -> int:
    positions = [
        shape.num_tokens + shape.num_owned(rank) for rank in range(shape.tp_size)
    ]
    initial = Across(
        claims=tuple((0,) * n for n in positions),
        candidates=tuple(
            tuple((0,) * shape.tp_size for _ in range(shape.num_tokens))
            for _ in range(shape.tp_size)
        ),
        q_rows=tuple((0,) * shape.num_tokens for _ in range(shape.tp_size)),
        launches=(1,) * shape.tp_size,
        finished=(0,) * shape.tp_size,
        ctas=tuple((None,) * shape.grid for _ in range(shape.tp_size)),
        samples=(),
    )
    return explore(
        initial,
        lambda world: across_successors(world, shape),
        lambda world: across_final(world, shape),
    )


@pytest.mark.parametrize(
    "num_tokens, grid, num_resident_ctas",
    [(2, 1, 1), (2, 2, 1), (3, 2, 1), (3, 3, 1)],
)
def test_launches_over_ranks_finish_with_one_cta_resident_a_rank(
    num_tokens, grid, num_resident_ctas
):
    assert explore_across(Shape(2, num_tokens, grid, num_resident_ctas)) > 1


def test_an_owner_running_whatever_its_verdict_can_hang_the_next_launch():
    """The positive control: the sampling's owner run whatever its verdict
    leaves some interleaving broken -- a late owner waiting on candidates the
    next launch overwrote, or a token sampled twice."""
    with pytest.raises(AssertionError, match="blocked|sampled"):
        explore_across(Shape(2, 2, 2, 1, owner_heeds_verdict=False))
