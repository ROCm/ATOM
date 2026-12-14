# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A shared KV pool handed over without waiting for the transfers in flight
(`atom/parallel_switch/kv_handover.py`), on CPU: the leaving server's held
blocks as pool bytes, the coming one's blocks over those bytes locked and
given back as the file shrinks."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.parallel_switch import kv_handover as kh
from atom.parallel_switch.kv_handover import BLOCK, SLOT, PoolRegion

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore

POOL = 1 << 16


def _layer_major(fields, unit, count, offset=0, kind=BLOCK):
    """One region a field, back to back: a layer-major pool layout."""
    out = []
    for _ in range(fields):
        out.append(PoolRegion(offset, unit * count, unit, kind))
        offset += unit * count
    return out, offset


def _guest_pp(rank):
    # PP stage: 2 layers x (K, V), 64 B a block, 100 blocks
    return _layer_major(4, 64, 100)[0]


def _owner_tp(rank):
    # TP rank: 8 layers x (K, V) of a quarter of the heads, 16 B a block, 150
    # blocks, after 512 B of something else
    return _layer_major(16, 16, 150, offset=512)[0]


def _brute(regions, kind, intervals, count):
    """Ids of ``kind`` any of whose bytes overlap ``intervals``, byte by byte."""
    hit = np.zeros(POOL, dtype=bool)
    for s, e, *_ in intervals:
        hit[s:e] = True
    out = set()
    for r in regions:
        if r.kind != kind:
            continue
        for i in range(min(r.count, count)):
            o = int(r.unit_offset(np.int64(i)))
            if hit[o : o + r.unit].any():
                out.add(i)
    return out


def test_held_blocks_map_onto_the_other_layouts_blocks():
    g, o = _guest_pp(0), _owner_tp(0)
    held = {"send:a": [3, 4, 5], "save:b": [10], "req:c": [99]}
    iv = kh.held_intervals(g, held)
    # one interval a region and run: 3 runs x 4 regions
    assert len(iv) == 12
    assert {h for *_, h in iv} == set(held)
    starts, ends = kh.merged(iv)
    got = kh.units_overlapping(o, BLOCK, starts, ends, 150)
    assert set(np.flatnonzero(got).tolist()) == _brute(o, BLOCK, iv, 150)
    # and the guest's own blocks map back onto themselves exactly
    back = kh.units_overlapping(g, BLOCK, starts, ends, 100)
    assert set(np.flatnonzero(back).tolist()) == {3, 4, 5, 10, 99}


def test_reverse_indexed_regions_and_slots():
    rev = [PoolRegion(1000, 40 * 8, 40, SLOT, reverse=True)]
    iv = kh.held_intervals(rev, {}, {"state": [0, 1, 5]})
    # slot 0 is the region's last 40 B; slots 0-1 one run
    assert [(s, e) for s, e, _ in iv] == [(1080, 1120), (1240, 1320)]
    starts, ends = kh.merged(iv)
    got = kh.units_overlapping(rev, SLOT, starts, ends, 8)
    assert set(np.flatnonzero(got).tolist()) == {0, 1, 5}
    fwd = [PoolRegion(1000, 30 * 10, 30, SLOT)]
    got = kh.units_overlapping(fwd, SLOT, starts, ends, 10)
    assert set(np.flatnonzero(got).tolist()) == _brute(fwd, SLOT, iv, 10)


@pytest.mark.parametrize("seed", range(10))
def test_random_layouts_match_a_byte_by_byte_overlap(seed):
    rng = np.random.default_rng(seed)
    g, end = _layer_major(int(rng.integers(1, 6)), int(rng.integers(8, 96)), 60)
    o = []
    off = int(rng.integers(0, 300))
    while off < end:
        unit = int(rng.integers(8, 80))
        o.append(PoolRegion(off, unit * 40, unit, BLOCK, bool(rng.integers(0, 2))))
        off += unit * 40 + int(rng.integers(0, 50))
    held = {"x": rng.choice(60, size=int(rng.integers(1, 20)), replace=False).tolist()}
    iv = kh.held_intervals(g, held)
    starts, ends = kh.merged(iv)
    got = kh.units_overlapping(o, BLOCK, starts, ends, 40)
    assert set(np.flatnonzero(got).tolist()) == _brute(o, BLOCK, iv, 40)


def test_regions_outside_the_pool_are_left_out():
    region = lambda base, total, unit, rev=False: SimpleNamespace(
        base_addr=base, total_bytes=total, unit_bytes=unit, reverse_indexed=rev
    )
    tt = SimpleNamespace(
        pages=[
            SimpleNamespace(region=region(5000, 100, 10)),
            SimpleNamespace(region=region(99999, 100, 10)),
        ],
        slot_regions=[region(5200, 64, 16, True)],
        swa_block_regions=[region(1, 64, 16)],  # private memory
    )
    got = kh.regions_of(tt, 5000, 1000)
    assert got == [
        PoolRegion(0, 100, 10, BLOCK),
        PoolRegion(200, 64, 16, SLOT, True),
    ]


# -- the block pool's lock ------------------------------------------------------


def test_locked_blocks_are_never_allocated():
    pool = BlockPool(8)
    held = pool.pop()
    pool.allocate(held)
    assert pool.lock([held, 2, 3]) == 2  # the held one leaves when freed
    got = []
    while pool.has_free(1):
        b = pool.pop()
        pool.allocate(b)
        got.append(b)
    assert not {held, 2, 3} & set(got) and len(got) == 5
    for b in got:
        pool.free(b)
    pool.free(held)  # freed while locked: parked, not free
    assert pool.num_free == 5 and pool.num_locked == 3
    assert pool.unlock([2, held]) == 2
    assert pool.num_free == 7
    assert pool.unlock([3]) == 1 and pool.num_free == 8


def test_a_locked_cached_block_loses_its_hash():
    pool = BlockPool(4)
    b = pool.pop()
    pool.allocate(b)
    pool.publish(b, 1234, __import__("array").array("i", [1, 2]))
    pool.free(b)
    assert pool.lookup(1234) == b
    pool.lock([b])
    assert pool.lookup(1234) == -1


def test_the_null_block_is_never_locked():
    """A pool reserving block 0 (padding reads) never hands it out, so nothing
    a request writes is there; locking it is a no-op either way."""
    pool = BlockPool(4, reserve_null_block=True)
    assert pool.lock([0]) == 0 and pool.num_locked == 0
    plain = BlockPool(4)
    # without a reserved null block, block 0 is an ordinary block: locked
    assert plain.lock([0]) == 1


# -- the block manager: blocks and state slots ----------------------------------


def _bm(blocks=12, slots=4, transfer=2):
    cfg = MockConfig(
        num_kvcache_blocks=blocks,
        pool_entries={"state": slots + transfer},
        pool_entries_per_req={"state": 1},
        state_transfer_slots=transfer,
    )
    return BlockManager(cfg)


def test_state_slots_and_transfer_slots_lock_and_come_back():
    bm = _bm()
    live_free = bm.state.num_free()
    taken, taken_slots = bm.lock_shared({1, 2}, {0, 4})
    assert (taken, taken_slots) == (2, 2)
    assert bm.state.num_free() == live_free - 1
    assert 4 not in bm._free_transfer_slots
    blocks, slots = bm.units_in_use()
    assert blocks == set() and slots == set()  # locked is not this server's
    assert bm.unlock_shared({1, 2}, {0, 4}) == (2, 2)
    assert bm.state.num_free() == live_free and 4 in bm._free_transfer_slots


def test_a_slot_in_use_when_locked_is_parked_on_release():
    bm = _bm()
    s = bm.state.pop()
    assert bm.lock_shared(set(), {s}) == (0, 0)
    _, slots = bm.units_in_use()
    assert s in slots  # still this server's own
    bm.state.release(s)
    assert not bm.state.is_free(s)
    assert bm.unlock_shared(set(), {s}) == (0, 1)
    assert bm.state.is_free(s)


# -- the engine: publish, lock, progressive release, timeout --------------------


class _Scheduler(SimpleNamespace):
    pass


def _engine(directory, role, bm, *, deferred=None, world=2, dp=None, group=0):
    """``dp``: (local DP rank, DP size) of a DP attention engine (TP 1);
    ``group``: a guest's of several on the owner's GPUs."""
    engine = EngineCore.__new__(EngineCore)
    engine.label = role
    engine.kv_transfer_enabled = True
    engine._next_idle_kv_drain = 0.0
    config = SimpleNamespace(
        parallel_switch_role=role,
        parallel_switch_share_kv=True,
        parallel_switch_dir=str(directory),
        tensor_parallel_size=world if dp is None else 1,
        pipeline_parallel_size=1,
        parallel_switch_group=group,
    )
    if dp is not None:
        config.parallel_config = SimpleNamespace(
            data_parallel_rank_local=dp[0], data_parallel_size=dp[1]
        )
    engine.scheduler = _Scheduler(
        config=config,
        block_manager=bm,
        deferred_free_blocks=deferred if deferred is not None else {},
        kv_connector=None,
        running=[],
        waiting=[],
    )
    return engine


def _write_layouts(directory, world=2):
    for r in range(world):
        kh.write_regions(directory, "guest", r, _guest_pp(r), POOL)
        kh.write_regions(directory, "owner", r, _owner_tp(r), POOL)


def _guest_and_owner(tmp_path):
    _write_layouts(str(tmp_path))
    guest_bm = _bm(blocks=100, slots=0, transfer=0)
    owner_bm = _bm(blocks=150, slots=0, transfer=0)
    sends = {}
    for sid, n in ((7, 3), (8, 2)):
        table = []
        for _ in range(n):
            b = guest_bm.kv.pop()
            guest_bm.kv.allocate(b)
            table.append(b)
        sends[sid] = SimpleNamespace(
            block_table=table, kv_transfer_params={"transfer_id": f"t{sid}"}
        )
    guest = _engine(tmp_path, "guest", guest_bm, deferred=dict(sends))
    owner = _engine(tmp_path, "owner", owner_bm)
    return guest, owner, sends


def test_a_retiring_guest_publishes_and_the_owner_locks_what_overlaps(tmp_path):
    guest, owner, sends = _guest_and_owner(tmp_path)
    assert guest._hand_kv_over()
    stats = guest.kv_handover_stats()
    assert stats["published_bytes"] > 0 and stats["locked_blocks"] == 0
    assert owner._hand_kv_over()
    o = owner.kv_handover_stats()
    held = sorted(b for s in sends.values() for b in s.block_table)
    iv = kh.held_intervals(_guest_pp(0), {"x": held})
    want = _brute(_owner_tp(0), BLOCK, iv, 150)
    assert o["locked_blocks"] == len(want) > 0
    assert o["locked_pct"] == pytest.approx(100 * len(want) / 150, abs=1e-3)
    # the owner's pool hands out every other block, never a locked one
    kv = owner.scheduler.block_manager.kv
    got = set()
    while kv.has_free(1):
        b = kv.pop()
        kv.allocate(b)
        got.add(b)
    assert got == set(range(150)) - want


def test_the_owner_gets_blocks_back_as_the_guests_transfers_end(tmp_path):
    guest, owner, _ = _guest_and_owner(tmp_path)
    guest._hand_kv_over()
    owner._hand_kv_over()
    locked0 = owner.kv_handover_stats()["locked_blocks"]
    # send 8 ends: the guest frees its blocks and republishes
    gbm = guest.scheduler.block_manager
    done = guest.scheduler.deferred_free_blocks.pop(8)
    for b in done.block_table:
        gbm.kv.free(b)
    guest.has_pending_kv_work = lambda: False
    guest.poll_kv_handover()
    owner.poll_kv_handover()
    locked1 = owner.kv_handover_stats()["locked_blocks"]
    assert 0 < locked1 < locked0
    # the rest ends: everything comes back
    for b in guest.scheduler.deferred_free_blocks.pop(7).block_table:
        gbm.kv.free(b)
    guest.poll_kv_handover()
    owner.poll_kv_handover()
    assert owner.kv_handover_stats()["locked_blocks"] == 0
    assert owner.scheduler.block_manager.kv.num_free == 150


def test_a_given_up_transfer_stays_locked_until_its_blocks_are_freed(tmp_path):
    """A send past its deadline keeps its interval while its blocks are held
    (the connector frees them only once the RDMA work is confirmed ended or
    cancelled): a timeout alone gives nothing back."""
    guest, owner, sends = _guest_and_owner(tmp_path)
    guest._hand_kv_over()
    owner._hand_kv_over()
    before = owner.kv_handover_stats()["locked_blocks"]
    # the deadline passes: the request leaves the deferred list but its
    # blocks wait for the cancel to be confirmed (still held)
    guest.scheduler.deferred_free_blocks.clear()
    guest.has_pending_kv_work = lambda: True
    guest._kv_handover_next_publish = 0.0
    guest.poll_kv_handover()
    owner.poll_kv_handover()
    assert owner.kv_handover_stats()["locked_blocks"] == before
    # confirmed: freed, and only then given back
    gbm = guest.scheduler.block_manager
    for s in sends.values():
        for b in s.block_table:
            gbm.kv.free(b)
    guest.has_pending_kv_work = lambda: False
    guest.poll_kv_handover()
    owner.poll_kv_handover()
    assert owner.kv_handover_stats()["locked_blocks"] == 0


def test_holders_are_named(tmp_path):
    guest, _owner, _ = _guest_and_owner(tmp_path)
    blocks, slots = guest._kv_holders()
    assert set(blocks) == {"send:t7", "send:t8"} and slots == {}
    guest._hand_kv_over()
    import json

    got = json.loads((tmp_path / kh.held_name("guest", 1)).read_text())
    assert {h for *_, h in got["intervals"]} == {"send:t7", "send:t8"}
    assert got["version"] == 1


def test_a_clear_with_requests_to_recompute_waits_as_before(tmp_path):
    guest, _owner, _ = _guest_and_owner(tmp_path)
    guest.scheduler.running = [object()]
    assert not guest._hand_kv_over()


def _held_blocks(bm, n):
    for _ in range(n):
        bm.kv.allocate(bm.kv.pop())


def test_dp_owner_engines_hand_over_their_own_gpus_and_a_pp_guest_all(tmp_path):
    """A DP attention owner (an engine a GPU) publishes and locks its own GPU's
    files only; the PP guest (one engine) reads every owner GPU's."""
    d = str(tmp_path)
    _write_layouts(d, world=4)
    owners = []
    for r in range(4):
        bm = _bm(blocks=150, slots=0, transfer=0)
        _held_blocks(bm, 3 * (r + 1))  # each GPU's engine holds others
        owners.append(_engine(tmp_path, "owner", bm, dp=(r, 4)))
    guest = _engine(tmp_path, "guest", _bm(blocks=100, slots=0, transfer=0), world=4)
    for r, owner in enumerate(owners):
        assert owner._hand_kv_over()
        assert owner.kv_handover().ranks == [r]
        assert [
            os.path.exists(tmp_path / kh.held_name("owner", i)) for i in range(4)
        ] == [i <= r for i in range(4)]
    assert guest._hand_kv_over()
    want = set()
    for r in range(4):
        iv = kh.held_intervals(_owner_tp(r), {"held": range(3 * (r + 1))})
        assert kh.held_by_path(d, "owner", r)[0].size > 0
        want |= _brute(_guest_pp(r), BLOCK, iv, 100)
    assert guest.kv_handover_stats()["locked_blocks"] == len(want) > 0
    assert guest.kv_handover().locked_blocks == want


def test_a_dp_owner_engine_locks_against_its_own_gpus_guest_file(tmp_path):
    d = str(tmp_path)
    _write_layouts(d, world=4)
    gbm = _bm(blocks=100, slots=0, transfer=0)
    _held_blocks(gbm, 5)
    guest = _engine(tmp_path, "guest", gbm, world=4)
    assert guest._hand_kv_over()  # one file a GPU, all four
    kh.write_held(d, "guest", 3, 9, [])  # GPU 3's transfers ended
    locked = []
    for r in range(4):
        owner = _engine(
            tmp_path, "owner", _bm(blocks=150, slots=0, transfer=0), dp=(r, 4)
        )
        assert owner._hand_kv_over()
        locked.append(owner.kv_handover_stats()["locked_blocks"])
    assert locked[0] == locked[1] == locked[2] > 0 and locked[3] == 0


def test_two_guests_each_hand_over_their_own_half_of_a_dp8_owner(tmp_path):
    d = str(tmp_path)
    _write_layouts(d, world=8)
    gbm = _bm(blocks=100, slots=0, transfer=0)
    _held_blocks(gbm, 5)
    second = _engine(tmp_path, "guest", gbm, world=4, group=1)
    assert second._hand_kv_over()
    assert second.kv_handover().ranks == [4, 5, 6, 7]
    held = [os.path.exists(tmp_path / kh.held_name("guest", r)) for r in range(8)]
    assert held == [False] * 4 + [True] * 4
    locked = []
    for r in range(8):
        owner = _engine(
            tmp_path, "owner", _bm(blocks=150, slots=0, transfer=0), dp=(r, 8)
        )
        assert owner._hand_kv_over()
        locked.append(owner.kv_handover_stats()["locked_blocks"])
    assert locked[:4] == [0] * 4 and min(locked[4:]) > 0


def test_zeroing_spares_the_held_bytes():
    pool = torch.ones(100, dtype=torch.uint8)
    starts, ends = kh.merged([(10, 20, "a"), (15, 30, "b"), (90, 120, "c")])
    assert kh.zero_outside(pool, starts, ends) == 100 - 20 - 10
    assert pool[10:30].eq(1).all() and pool[90:].eq(1).all()
    assert pool[:10].eq(0).all() and pool[30:90].eq(0).all()


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def test_the_runner_zeroes_around_both_servers_held_bytes(tmp_path, runner_module):
    ModelRunner = runner_module.ModelRunner
    kh.write_held(str(tmp_path), "guest", 0, 1, [(8, 16, "a")])
    kh.write_held(str(tmp_path), "owner", 0, 1, [(40, 48, "b")])
    runner = ModelRunner.__new__(ModelRunner)
    runner.parallel_switch = SimpleNamespace(directory=str(tmp_path), rank=0)
    runner.config = SimpleNamespace(parallel_switch_share_kv=True)
    runner.kv_cache = torch.ones(64, dtype=torch.uint8)
    starts, ends = runner._shared_pool_held()
    assert starts.tolist() == [8, 40] and ends.tolist() == [16, 48]
