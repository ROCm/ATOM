# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of the in-place arena re-layout planner."""

import random

import pytest

from atom.parallel_switch.relayout import (
    Piece,
    plan_relayout,
    plan_with_least_scratch,
    simulate,
)


def _fill(pieces, ranks, arena):
    arenas = {r: bytearray(arena) for r in range(ranks)}
    rng = random.Random(7)
    payload = []
    for p in pieces:
        data = bytes(rng.randrange(256) for _ in range(p.nbytes))
        payload.append(data)
        r, off = p.src
        arenas[r][off : off + p.nbytes] = data
    return arenas, payload


def _check(pieces, ranks, arena, **kw):
    plan = plan_relayout(pieces, arena, **kw)
    arenas, payload = _fill(pieces, ranks, arena)
    simulate(plan, arenas)
    for p, data in zip(pieces, payload):
        for r, off in p.dsts:
            assert bytes(arenas[r][off : off + p.nbytes]) == data
    return plan


def _pp_tp_layout(ranks, layers, shard_bytes, replicated_bytes=0):
    """PP: rank r holds layers [r*L/R, (r+1)*L/R), each layer's R shards in a
    row. TP: rank r holds shard r of every layer. The shard of layer l that a
    rank keeps sits at the same offset in both layouts (layer l's slot k on
    the PP rank is where the TP layout puts its shard k of the PP rank's own
    layer group), as the design pairs the two offset tables."""
    per = layers // ranks
    pieces = []
    for l in range(layers):
        pp_rank, li = divmod(l, per)
        for s in range(ranks):
            pp_off = (li * ranks + s) * shard_bytes
            # TP: layer l's shard s on rank s; the slot of (pp_rank's group,
            # local layer li) -- a kept piece when s == pp_rank
            tp_off = (pp_rank * per + li) * shard_bytes
            if s == pp_rank:
                tp_off = pp_off
            else:
                # the slots of a rank not kept by its own group
                tp_off = None
            pieces.append([l, s, (pp_rank, pp_off), tp_off])
    # assign TP offsets for moved shards: the free slots of rank s in a fixed order
    used = {r: set() for r in range(ranks)}
    for l, s, src, tp_off in pieces:
        if tp_off is not None:
            used[s].add(tp_off)
    nslots = per * ranks
    free = {
        r: [k * shard_bytes for k in range(nslots) if k * shard_bytes not in used[r]]
        for r in range(ranks)
    }
    out = []
    for l, s, src, tp_off in pieces:
        if tp_off is None:
            tp_off = free[s].pop(0)
        out.append(Piece(shard_bytes, src, ((s, tp_off),)))
    arena = nslots * shard_bytes
    if replicated_bytes:
        # a norm on rank 0 under PP, on every rank under TP (after the shards)
        out.append(
            Piece(
                replicated_bytes,
                (0, arena),
                tuple((r, arena) for r in range(ranks)),
            )
        )
        arena += replicated_bytes
    return out, arena


@pytest.mark.parametrize("scratch", [1, 2])
def test_pp4_to_tp4_shards(scratch):
    pieces, arena = _pp_tp_layout(4, 8, 96, replicated_bytes=40)
    plan = _check(pieces, 4, arena, chunk_bytes=32, scratch_slots=scratch)
    assert plan.kept_bytes == 8 * 96 + 40
    assert plan.moved_bytes == 8 * 3 * 96 + 3 * 40


def test_tp4_to_pp4_is_the_reverse():
    pieces, arena = _pp_tp_layout(4, 8, 64)
    rev = [Piece(p.nbytes, p.dsts[0], (p.src,)) for p in pieces]
    _check(rev, 4, arena, chunk_bytes=32)


def test_local_cycle_needs_scratch():
    # two pieces swap places on one rank
    pieces = [Piece(16, (0, 0), ((0, 16),)), Piece(16, (0, 16), ((0, 0),))]
    plan = _check(pieces, 1, 32, chunk_bytes=16, scratch_slots=1)
    assert any(op.dst_slot is not None for ops in plan.rounds for op in ops)
    with pytest.raises(RuntimeError):
        plan_relayout(pieces, 32, chunk_bytes=16, scratch_slots=0)


def test_unaligned_overlaps():
    # sources and destinations overlap at offsets that are not chunk aligned
    pieces = [
        Piece(50, (0, 0), ((1, 10),)),
        Piece(30, (1, 0), ((0, 5),)),
        Piece(40, (1, 40), ((0, 60),)),
    ]
    with pytest.raises(RuntimeError):
        plan_relayout(pieces, 120, chunk_bytes=16, scratch_slots=1)
    plan = plan_with_least_scratch(pieces, 120, chunk_bytes=16)
    assert plan.scratch_slots == 2
    _check(pieces, 2, 120, chunk_bytes=16, scratch_slots=2)


def test_random_permutations():
    rng = random.Random(3)
    for _ in range(30):
        ranks, slots, size = rng.randint(1, 4), rng.randint(2, 12), 24
        cells = [(r, k * size) for r in range(ranks) for k in range(slots)]
        dst = cells[:]
        rng.shuffle(dst)
        pieces = [Piece(size, s, (d,)) for s, d in zip(cells, dst)]
        _check(
            pieces,
            ranks,
            slots * size,
            chunk_bytes=rng.choice([8, 16, 24]),
            max_sends=rng.randint(1, 3),
            max_recvs=rng.randint(1, 3),
        )


def test_round_link_limits():
    pieces, arena = _pp_tp_layout(4, 4, 32)
    plan = plan_relayout(pieces, arena, chunk_bytes=32, max_sends=1, max_recvs=1)
    for ops in plan.rounds:
        sends, recvs = {}, {}
        for op in ops:
            if op.src_rank == op.dst_rank:
                continue
            sends[op.src_rank] = sends.get(op.src_rank, 0) + 1
            recvs[op.dst_rank] = recvs.get(op.dst_rank, 0) + 1
        assert max(sends.values(), default=0) <= 1
        assert max(recvs.values(), default=0) <= 1


def test_overlapping_layout_refused():
    pieces = [Piece(16, (0, 0), ((0, 0),)), Piece(16, (0, 8), ((0, 32),))]
    with pytest.raises(ValueError):
        plan_relayout(pieces, 64, chunk_bytes=16)


# -- per-peer budget, cycle staging and coalescing (the owner's options) -------


def _links(ops):
    out = {}
    for op in ops:
        if op.src_rank != op.dst_rank:
            key = (op.src_rank, op.dst_rank)
            out[key] = out.get(key, 0) + op.nbytes
    return out


def test_a_round_spreads_over_every_peer_within_its_link_budget():
    pieces, arena = _pp_tp_layout(4, 8, 96)
    kw = {"chunk_bytes": 32, "scratch_slots": 4, "max_sends": 6, "max_recvs": 6}
    plan = _check(pieces, 4, arena, peer_chunks=2, stage_all=True, **kw)
    for ops in plan.rounds:
        assert max(_links(ops).values(), default=0) <= 2 * 32
    # rounds use many links of the full mesh at once
    assert max(len(_links(ops)) for ops in plan.rounds) >= 6
    # a layout that is all cycles: one staging a round chains them one at a
    # time (84 rounds of one op here); breaking them all at once takes 15
    single = plan_relayout(pieces, arena, **kw)
    assert max(len(ops) for ops in single.rounds) == 1
    assert len(plan.rounds) * 4 < len(single.rounds)


def test_coalescing_merges_contiguous_chunks_into_one_op():
    # one 4-chunk piece 0 -> 1, plus a local 2-chunk move on rank 0
    pieces = [
        Piece(128, (0, 0), ((1, 128),)),
        Piece(64, (0, 128), ((0, 192),)),
    ]
    plan = _check(
        pieces, 2, 256, chunk_bytes=32, max_sends=4, max_recvs=4, coalesce=True
    )
    assert len(plan.rounds) == 1
    assert sorted((op.src_rank, op.dst_rank, op.nbytes) for op in plan.rounds[0]) == [
        (0, 0, 64),
        (0, 1, 128),
    ]


def test_coalescing_keeps_apart_a_local_copy_onto_its_own_source():
    # a local shift by half its size: merged, the copy would read what it
    # writes; its chunks stay separate ops
    pieces = [Piece(64, (0, 0), ((0, 32),))]
    plan = _check(pieces, 1, 96, chunk_bytes=32, coalesce=True)
    ops = [op for r in plan.rounds for op in r]
    assert all(op.nbytes <= 32 for op in ops)


def _swaps(n, size=16):
    """``n`` disjoint swaps on rank 0: n cycles, each needs a staging."""
    pieces = []
    for k in range(n):
        a, b = 2 * k * size, (2 * k + 1) * size
        pieces += [Piece(size, (0, a), ((0, b),)), Piece(size, (0, b), ((0, a),))]
    return pieces, 2 * n * size


def _staging_rounds(plan):
    return sum(any(op.dst_slot is not None for op in ops) for ops in plan.rounds)


def test_staging_all_breaks_every_cycle_in_one_round():
    pieces, arena = _swaps(3)
    one = _check(pieces, 1, arena, chunk_bytes=16, scratch_slots=3)
    every = _check(pieces, 1, arena, chunk_bytes=16, scratch_slots=3, stage_all=True)
    assert _staging_rounds(one) == 3
    assert _staging_rounds(every) == 1
    assert len(every.rounds) < len(one.rounds)


def test_staging_all_within_the_slots_it_has():
    pieces, arena = _swaps(3)
    plan = _check(pieces, 1, arena, chunk_bytes=16, scratch_slots=2, stage_all=True)
    staged = [sum(op.dst_slot is not None for op in ops) for ops in plan.rounds]
    assert max(staged) == 2
    # the least-scratch search keeps one slot when that is enough
    least = plan_with_least_scratch(pieces, arena, chunk_bytes=16, stage_all=True)
    assert least.scratch_slots == 1


@pytest.mark.parametrize("seed", range(20))
def test_random_permutations_with_the_owners_options(seed):
    rng = random.Random(100 + seed)
    ranks, slots = rng.randint(1, 4), rng.randint(2, 12)
    size = rng.choice([16, 24, 48])
    cells = [(r, k * size) for r in range(ranks) for k in range(slots)]
    dst = cells[:]
    rng.shuffle(dst)
    pieces = [Piece(size, s, (d,)) for s, d in zip(cells, dst)]
    peer = rng.randint(1, 3)
    plan = plan_with_least_scratch(
        pieces,
        slots * size,
        chunk_bytes=rng.choice([8, 16, 24]),
        max_sends=peer * 3,
        max_recvs=peer * 3,
        peer_chunks=peer,
        stage_all=True,
        coalesce=True,
        prefetch_slots=rng.choice([0, 1, 4]),
    )
    arenas, payload = _fill(pieces, ranks, slots * size)
    simulate(plan, arenas)
    for p, data in zip(pieces, payload):
        for r, off in p.dsts:
            assert bytes(arenas[r][off : off + p.nbytes]) == data


def _chain(n, size=16):
    """Moves on rank 0 each writing where the next one reads: n rounds when
    each waits for the next one's read."""
    return [Piece(size, (0, (k + 1) * size), ((0, k * size),)) for k in range(n)], (
        n + 1
    ) * size


def test_prefetch_collapses_a_chain():
    pieces, arena = _chain(12)
    plain = _check(pieces, 1, arena, chunk_bytes=16)
    ahead = _check(pieces, 1, arena, chunk_bytes=16, prefetch_slots=16)
    assert len(plain.rounds) == 12
    assert len(ahead.rounds) == 2
    # the reads ahead land in the prefetch slots, past the scratch ones
    staged = [op.dst_slot for ops in ahead.rounds for op in ops if op.dst_slot]
    assert staged and min(staged) >= ahead.scratch_slots


def test_prefetch_slots_bound_the_reads_ahead():
    pieces, arena = _chain(12)
    plan = _check(pieces, 1, arena, chunk_bytes=16, prefetch_slots=3)
    for ops in plan.rounds:
        assert sum(op.dst_slot is not None for op in ops) <= 3 + plan.scratch_slots
    assert len(plan.rounds) < 12


def test_prefetch_across_ranks_keeps_the_link_budget():
    pieces, arena = _pp_tp_layout(4, 8, 96)
    kw = {"chunk_bytes": 32, "scratch_slots": 4, "max_sends": 6, "max_recvs": 6}
    plan = _check(
        pieces, 4, arena, peer_chunks=2, stage_all=True, prefetch_slots=8, **kw
    )
    for ops in plan.rounds:
        assert max(_links(ops).values(), default=0) <= 2 * 32
    without = plan_relayout(pieces, arena, peer_chunks=2, stage_all=True, **kw)
    assert len(plan.rounds) <= len(without.rounds)
