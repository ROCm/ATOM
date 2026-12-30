# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`ATOM_STATE_CHECKPOINT_PROMPT_END`: a prompt that goes on from an earlier one
resumes at that one's exact end, in the middle of a hash block, and every KV row
and state it goes on from is the one its own tokens would have given."""

import ctypes
import os
from collections import Counter
from types import SimpleNamespace

import pytest
import test_scheduler_switches_random as traffic
import torch
from test_lmcache_mp_native_scheduler import (
    Adapter,
    _deferred_out,
    engine_scheduler,
    storage_config,  # noqa: F401
)

from atom.model_engine.sequence import Sequence
from atom.model_ops.attentions.pool_layout import page_unit_geometry
from atom.sampling_params import SamplingParams

SWITCH = "ATOM_STATE_CHECKPOINT_PROMPT_END"
HASH_BLOCK = 8


class _NothingStored(Adapter):
    def check_lookup_result(self, request_id):
        return 0


# -- the scheduler and the block manager, a request at a time ---------------------


@pytest.fixture
def engine(monkeypatch, storage_config):  # noqa: F811
    monkeypatch.setenv(SWITCH, "1")
    return _engine(monkeypatch)


def _engine(monkeypatch, **config):
    monkeypatch.setenv("ATOM_SCHED_DROP_SUPERSEDED_CKPT", "1")
    engine, _, _ = engine_scheduler(
        monkeypatch,
        adapter=_NothingStored(),
        role="kv_consumer",  # nothing is saved, so nothing waits for a save
        midstep=True,
        **{
            "kv_cache_block_size": HASH_BLOCK,
            "num_kvcache_blocks": 60,
            "state_checkpoint_interval_tokens": -1,
            "max_num_batched_tokens": 256,
            "max_model_len": 512,
            **config,
        },
    )
    return engine


def _request(engine, tokens, max_tokens=4):
    seq = Sequence(
        list(tokens),
        HASH_BLOCK,
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        has_per_req_cache=True,
    )
    engine.add(seq)
    return seq


def _run(engine, *seqs):
    """Steps until `seqs` have ended; every batch."""
    batches, owed = [], []
    for _ in range(60):
        batch, scheduled = engine.schedule()
        if batch.req_ids:
            batches.append(batch)
        out, owed = _deferred_out(owed), [(r, (77,)) for r in batch.req_ids]
        engine.postprocess(list(scheduled.values()), out, batch=batch)
        if not engine.running and not engine.waiting:
            return batches
    raise AssertionError([(s.id, s.status) for s in seqs])


def _kept(engine):
    """Tokens past the last whole block of every READY image, -1 for one that ends
    with the block."""
    store = engine.block_manager.paged_state_checkpoints.store
    return sorted(
        -1 if (tail := store.records[i].tail) is None else len(tail.tokens) // 4
        for i in store.hash_to_checkpoint.values()
    )


def test_the_next_turn_resumes_where_the_last_prompt_ended(engine):
    prompt = list(range(100, 121))  # two hash blocks and five tokens
    first = _request(engine, prompt)
    batch, scheduled = engine.schedule()
    table = list(first.block_table)
    engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
    _run(engine, first)
    assert _kept(engine) == [-1, 5]
    # The image keeps the block it shares with the first request, which is gone.
    assert engine.block_manager.kv.num_used == 2 * 3 + 1

    # Another answer than the one given, then something new.
    second = _request(engine, prompt + list(range(300, 330)))
    batch, scheduled = engine.schedule()
    assert batch.num_cached_tokens == [21] and batch.num_scheduled_tokens[0] == 30
    own = list(second.block_table)
    assert own[:2] == table[:2] and own[2] != table[2]
    ops = batch.state_maintenance_ops
    assert ops.block_copies == ((table[2], own[2]),)
    assert [op.dst_slot for op in ops.checkpoint_restores] == [second.state_slot]
    engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
    _run(engine, second)
    # Its own two images; those of the first turn went with the second landing.
    assert _kept(engine) == [-1, 3]
    assert engine.block_manager.prompt_end_tokens == 5
    engine.block_manager.clear_cache()
    assert engine.block_manager.kv.num_used == 0


def _three_prompts_and_one_slot(monkeypatch, on, max_tokens=4, tail=5):
    monkeypatch.setenv(SWITCH, on)
    engine = _engine(monkeypatch, max_num_seqs=3, pool_entries={"state": 4})
    prompts = [list(range(1000 * k, 1000 * k + 16 + tail)) for k in (1, 2, 3)]
    seqs = [_request(engine, p, max_tokens) for p in prompts]
    batch, scheduled = engine.schedule()
    engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
    return engine, prompts, seqs, [int(n) for n in batch.num_scheduled_tokens]


def test_a_prompt_that_finds_no_slot_for_its_anchor_is_not_cut(
    monkeypatch, storage_config  # noqa: F811
):
    """Three prompts end in one step and one state slot is free: all three end in it,
    and the next turn of each resumes where it ended."""
    engine, prompts, seqs, tokens = _three_prompts_and_one_slot(monkeypatch, "1")
    bm = engine.block_manager
    assert tokens == [21, 21, 21]
    assert (bm.chunks_cut_for_end, bm.anchors_left_out) == (0, 2)
    _run(engine, *seqs)
    assert _kept(engine) == [-1, 5, 5, 5]
    for k, prompt in enumerate(prompts):
        turn = _request(engine, prompt + list(range(9000 + k * 50, 9030 + k * 50)))
        batch, scheduled = engine.schedule()
        assert batch.num_cached_tokens == [21]
        engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
        _run(engine, turn)


@pytest.mark.parametrize(
    "on, max_tokens, tail",
    [
        ("0", 4, 5),  # no image at the exact end
        ("1", 1, 5),  # the request is gone before its slot could be copied
        ("1", 4, 0),  # the prompt ends with a block: the anchor is its only image
    ],
)
def test_without_an_image_at_its_end_it_is_cut_as_before(
    monkeypatch, storage_config, on, max_tokens, tail  # noqa: F811
):
    engine, _, _, tokens = _three_prompts_and_one_slot(
        monkeypatch, on, max_tokens, tail
    )
    whole, cut = 16 + tail, 16 if tail else 8
    assert tokens == [whole, cut, cut]
    assert engine.block_manager.anchors_left_out == 0


@pytest.mark.parametrize("on", (None, "0"))
def test_off_by_default_it_resumes_on_the_grid(
    monkeypatch, storage_config, on  # noqa: F811
):
    monkeypatch.delenv(SWITCH, raising=False)
    if on is not None:
        monkeypatch.setenv(SWITCH, on)
    engine = _engine(monkeypatch)
    prompt = list(range(100, 121))
    _run(engine, _request(engine, prompt))
    assert _kept(engine) == [-1] and not engine.block_manager.keeps_prompt_end
    _request(engine, prompt + list(range(300, 330)))
    batch, _ = engine.schedule()
    assert batch.num_cached_tokens == [16]
    assert not batch.state_maintenance_ops.block_copies


@pytest.mark.parametrize(
    "tokens, resumes",
    [
        (list(range(100, 121)), 16),  # the same prompt again: a row must be left
        (list(range(100, 119)) + [1, 2, 3, 4], 16),  # parts inside the tail
        (list(range(100, 122)), 21),  # one more token
        (list(range(100, 112)) + [9] * 20, 0),  # parts before the last whole block
    ],
)
def test_only_a_prompt_that_repeats_the_whole_tail_takes_it(engine, tokens, resumes):
    _run(engine, _request(engine, list(range(100, 121))))
    _request(engine, tokens)
    batch, _ = engine.schedule()
    assert batch.num_cached_tokens == [resumes]


def test_two_prompts_that_part_inside_a_block_each_find_their_own(engine):
    head = list(range(100, 116))
    a, b = head + [1, 2, 3], head + [1, 2, 4, 5]
    for tokens in (a, b):
        _run(engine, _request(engine, tokens))
    for tokens in (a, b):
        seq = _request(engine, tokens + [6] * 9)
        batch, scheduled = engine.schedule()
        assert batch.num_cached_tokens == [len(tokens)]
        engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
        _run(engine, seq)


def test_an_answer_the_next_prompt_repeats_does_not_hide_the_prompt_end(engine):
    """Whole blocks past the prompt match too, but no image is there."""
    first = _request(engine, list(range(100, 121)), max_tokens=12)
    _run(engine, first)
    said = [t for t in first.token_ids if t >= 0]
    assert len(said) > 4 * HASH_BLOCK
    _request(engine, said + [5] * 9)
    batch, _ = engine.schedule()
    assert batch.num_cached_tokens == [21]


def test_an_image_goes_with_the_block_in_front_of_it(engine):
    bm = engine.block_manager
    _run(engine, _request(engine, list(range(100, 121))))
    store = bm.paged_state_checkpoints.store
    [parent] = store.tails
    assert _kept(engine) == [-1, 5]
    bm._record_evicted(parent)
    assert _kept(engine) == [] and not store.tails and bm.kv.num_used == 0


def test_the_grid_image_goes_once_the_tier_has_it(engine):
    store = engine.block_manager.paged_state_checkpoints.store
    first = _request(engine, list(range(100, 121)))
    batch, scheduled = engine.schedule()
    engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
    boundary = engine.block_manager.full_prompt_chain(first)[1]
    store.note_saved(boundary)  # before either is READY: nothing to give up
    batches = _run(engine, first)
    assert batches and _kept(engine) == [-1, 5]
    store.note_saved(boundary)
    assert _kept(engine) == [5]
    # It still serves the next turn, and comes back from the tier if it is lost.
    _request(engine, list(range(100, 121)) + [3] * 9)
    batch, _ = engine.schedule()
    assert batch.num_cached_tokens == [21]


def test_a_grid_image_the_tier_had_first_goes_as_the_prompt_end_lands(
    monkeypatch, storage_config  # noqa: F811
):
    """A prompt in two steps: the tier may have stored the first one's image before
    the second one's is there."""
    monkeypatch.setenv(SWITCH, "1")
    engine = _engine(monkeypatch, max_num_batched_tokens=16)
    store = engine.block_manager.paged_state_checkpoints.store
    seq = _request(engine, list(range(100, 121)), max_tokens=8)
    boundary, kept = engine.block_manager.full_prompt_chain(seq)[1], []
    for _ in range(4):
        batch, scheduled = engine.schedule()
        store.note_saved(boundary)
        kept.append(_kept(engine))
        engine.postprocess(list(scheduled.values()), _deferred_out([]), batch=batch)
    assert kept == [[], [], [-1], [5]]


def test_a_grid_image_other_prompts_share_stays(engine):
    store = engine.block_manager.paged_state_checkpoints.store
    head = list(range(100, 116))  # two hash blocks, as a system prompt would be
    for tail in ([1, 2, 3], [4, 5, 6]):  # the second resumes at the first's image
        seq = _request(engine, head + tail)
        _run(engine, seq)
    store.note_saved(engine.block_manager.full_prompt_chain(seq)[1])
    assert _kept(engine) == [-1, 3, 3]


def test_a_full_pool_counts_the_block_only_an_image_holds(engine):
    bm = engine.block_manager
    _run(engine, _request(engine, list(range(100, 121))))
    usable = bm.kv.num_usable_blocks
    assert bm.kv.num_free == usable - 7
    assert bm._has_page_units(usable) and not bm._has_page_units(usable + 1)
    assert bm._ensure_page_units(usable) and bm.kv.num_free == usable


def test_the_image_a_waiting_turn_resumes_from_is_spent_last(
    monkeypatch, storage_config  # noqa: F811
):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
    engine = _engine(monkeypatch)
    for first in (100, 200):  # the older conversation is the one that goes on
        _run(engine, _request(engine, list(range(first, first + 21))))
    seq = _request(engine, list(range(100, 121)) + [3] * 9)
    engine.waiting_retention.refresh(engine.waiting)
    waits = set(engine.block_manager.full_prompt_chain(seq))
    store, spent = engine.block_manager.paged_state_checkpoints.store, []
    while (victim := store._next_victim()) >= 0:
        spent.append(store.records[victim].boundary in waits)
        store._evict(victim)
    assert spent == [False, False, True, True]


def test_a_request_taken_back_before_its_batch_copies_nothing(engine):
    bm = engine.block_manager
    _run(engine, _request(engine, list(range(100, 121))))
    seq = Sequence(list(range(100, 121)) + [3] * 9, HASH_BLOCK, has_per_req_cache=True)
    blocks = bm.can_allocate(seq)
    assert blocks == 2 and bm.hit_tokens(seq, blocks) == 21
    assert bm.hit_tokens(seq, 1) == HASH_BLOCK  # a hit lowered since
    assert bm.allocate(seq, blocks) and seq.num_cached_tokens == 21
    bm.deallocate(seq)
    ops = bm.take_state_maintenance_ops()
    assert not ops.block_copies and not ops.checkpoint_restores
    assert seq.prompt_end_hit is None and _kept(engine) == [-1, 5]


def test_refused_with_a_warning_where_it_cannot_run(
    monkeypatch, storage_config, caplog  # noqa: F811
):
    monkeypatch.setenv(SWITCH, "1")
    engine = _engine(monkeypatch, state_checkpoint_interval_tokens=0)
    assert not engine.block_manager.keeps_prompt_end
    assert SWITCH in caplog.text


# -- the runner's copy ---------------------------------------------------------------


def test_a_copy_takes_every_byte_of_the_block_and_no_other(monkeypatch):
    """The descriptor's rows, run on the host as the kernel runs them."""
    monkeypatch.setattr(
        page_unit_geometry,
        "launch_copy_descriptor",
        lambda rows, plan: [ctypes.memmove(d, s, n) for s, d, n in rows.tolist()],
    )
    shapes = (3, 6, 4, 9), (2, 6, 4, 64, 16), (2, 6, 2, 32, 4)  # keys, codes, scales
    planes = [torch.randint(0, 255, shape, dtype=torch.uint8) for shape in shapes]

    class Builder(page_unit_geometry.PageUnitGeometryMixin):
        model_runner = SimpleNamespace(
            block_size=4, config=SimpleNamespace(max_num_seqs=2), state_runtime=None
        )

        def _page_unit_kv_cache(self):
            return planes[0]

        def _page_unit_index_cache(self):
            return tuple(planes[1:])

    want = [plane.clone() for plane in planes]
    for plane in want:
        plane[:, 4], plane[:, 0] = plane[:, 1].clone(), plane[:, 5].clone()
    builder = Builder()
    builder.copy_paged_blocks(((1, 4), (5, 0)))
    assert all(torch.equal(a, b) for a, b in zip(planes, want))
    with pytest.raises(ValueError, match="descriptor"):  # more than the seats
        builder.copy_paged_blocks(((0, 1),) * 3)


# -- random traffic: where every row and every state came from ----------------------


class _Run(traffic._Run):
    """`traffic._Run` down to single tokens, and with the states: every KV row,
    state slot and image is named by the tokens it was computed from, moves as the
    batches move it, and is checked where a batch reads it."""

    def __init__(self, monkeypatch, seed, block, **config):
        self.block = block
        self.kv, self.slots, self.prefilled = {}, {}, {}
        self.resumed, self.computed = Counter(), 0
        monkeypatch.setattr(traffic, "BLOCK", block)
        retain = {"ATOM_SCHED_RETAIN_WAITING_PREFIX": str(int(seed % 4 < 2))}
        super().__init__(
            monkeypatch,
            seed,
            {**traffic.SWITCHES, **retain},
            turns=5,
            kv_cache_block_size=block,
            **config,
        )

    @staticmethod
    def _keys(tokens):
        """A name for each token and all before it."""
        out, key = [], 0
        for t in tokens:
            out.append(key := hash((key, int(t))))
        return out

    def _state(self, tokens, end):
        return self._keys(tokens[:end])[-1]

    def _arrivals(self):
        """Half of the turns go on from the answer their request gave, half from
        another one, as a replayed conversation does; some of these change the last
        tokens of the prompt as well."""
        for session in self.sessions:
            seq = session.get("seq")
            if seq is not None and seq.id not in self.live and self.rng.random() < 0.5:
                told = seq.num_prompt_tokens
                if self.rng.random() < 0.3:
                    told -= self.rng.randrange(1, self.block)
                tokens = [t for t in seq.token_ids if t >= 0]
                tokens[told:] = self._new(len(tokens) - told)
                session["seq"] = SimpleNamespace(id=seq.id, token_ids=tokens)
        super()._arrivals()

    # What the base class asks of whole blocks, here of rows.
    def _expect(self, tokens, table, start, end, what):
        keys = self._keys(tokens[:end])
        for p in range(start, end):
            block, row = table[p // self.block], p % self.block
            assert (
                self.kv.get(block, {}).get(row) == keys[p]
            ), f"{what}: token {p} in block {block} at tick {self.tick}"

    def _fill(self, tokens, table, start, end):
        keys = self._keys(tokens[:end])
        for p in range(start, end):
            block = table[p // self.block]
            assert block not in self.filling, f"written under a load: {block}"
            self.kv.setdefault(block, {})[p % self.block] = keys[p]

    def _write_image(self, units, state):
        for i, unit in enumerate(units):
            self.kv[unit] = {"image": (state, i)}

    def _image(self, units):
        """The state in `units`; a unit written over since is no image's."""
        held = [self.kv.get(unit, {}) for unit in units]
        assert all(rows.keys() == {"image"} for rows in held), "an image written over"
        states = {rows["image"][0] for rows in held}
        assert len(states) == 1 and [rows["image"][1] for rows in held] == list(
            range(len(units))
        )
        return states.pop()

    def _maintain(self, ops):
        assert not ops.relocations
        # Stores and restores are one launch, and the blocks' copies the next.
        restored = [
            (op.dst_slot, self._image(op.unit_ids)) for op in ops.checkpoint_restores
        ]
        for op in ops.checkpoint_stores:
            self._write_image(op.unit_ids, self.slots[op.src_slot])
        self.slots.update(restored)
        for src, dst in ops.block_copies:
            self.kv[dst] = dict(self.kv[src])

    def _forward(self, batch, scheduled):
        self._maintain(batch.state_maintenance_ops)
        rows = list(scheduled.values())
        n = batch.total_seqs_num_prefill
        for i, seq in enumerate(rows[:n]):
            start = int(batch.num_cached_tokens[i])
            self.computed += int(batch.num_scheduled_tokens[i])
            if start:
                assert self.slots.get(seq.state_slot) == self._state(
                    seq.token_ids, start
                ), f"request {seq.id} goes on at {start} from another state"
                self.resumed["inside" if start % self.block else "whole"] += 1
        super()._forward(batch, scheduled)  # its keys, then the new rows
        for i, seq in enumerate(rows):
            if i < n:
                end = int(batch.num_cached_tokens[i]) + int(
                    batch.num_scheduled_tokens[i]
                )
                for slot, pos in batch.state_save_all[batch.state_rows.index(i)]:
                    self.slots[slot] = self._state(seq.token_ids, pos)
                self.slots[seq.state_slot] = self._state(seq.token_ids, end)
                self.prefilled[seq.id] = end
                continue
            # A decode writes from there on, tokens nobody knows yet.
            self.slots[seq.state_slot] = "an answer"
            for p in range(self.prefilled[seq.id], seq.num_tokens + 1):
                if p // self.block < len(seq.block_table):
                    block = seq.block_table[p // self.block]
                    self.kv.setdefault(block, {})[p % self.block] = "an answer"

    def _dispatch(self, meta):
        requests = getattr(meta, "requests", [])
        for r in requests:
            if r.save_operation is not None:
                end = r.native_state.boundary_tokens
                assert self._image(r.native_state.unit_ids) == self._state(
                    self.every[r.req_id].token_ids, end
                ), "the tier is given another state"
        super()._dispatch(meta)
        loads = [r for r in requests if r.save_operation is None]
        for load, r in zip(self.loads[len(self.loads) - len(loads) :], loads):
            load["native"] = r.native_state

    def _complete(self):
        loads, failed = list(self.loads), set(self.failed)
        super()._complete()
        for load in loads:
            if load in self.loads or load["op"].req_id in self.failed - failed:
                continue
            state = self._state(load["tokens"], load["end"])
            self.slots[load["native"].destination_slot] = state
            self._write_image(load["native"].unit_ids, state)


@pytest.mark.parametrize("seed", range(int(os.environ.get("SEEDS", "10"))))
@pytest.mark.parametrize("block", (8, 4))  # as long as the tier's chunk, and half
@pytest.mark.parametrize("spare", (2, 1, 0))  # state slots above one a seat
@pytest.mark.parametrize("on", ("1", "0"))
def test_random_traffic_reads_what_its_tokens_say(
    monkeypatch, storage_config, on, spare, block, seed  # noqa: F811
):
    monkeypatch.setenv(SWITCH, on)
    # Every other pool so small that blocks and images are evicted under way.
    blocks = {8: 230, 4: 420}[block] * (1 if seed % 2 else 4)
    slots = {"state": traffic.SEATS + spare}
    run = _Run(monkeypatch, seed, block, num_kvcache_blocks=blocks, pool_entries=slots)
    run.run(9000)
    bm = run.engine.block_manager
    if on == "0" or not seed % 2:  # a small pool may have lost every image in time
        assert (bm.prompt_end_resumes > 0) == (on == "1")
    assert bm.state_gate_lost_boundary == 0  # a hit whose state was not there
    print(
        f"FUZZ {SWITCH}={on} block {block} seed {seed}: ticks {run.tick}, computed "
        f"{run.computed}, resumed {dict(run.resumed)}, {bm.prompt_end_resumes} at a "
        f"prompt's end, {bm.prompt_end_tokens} tokens; {spare} spare slots, "
        f"{bm.anchors_left_out} left out, {bm.chunks_cut_for_end} cut; loads {run.loaded}, "
        f"{bm.state_checkpoint_fates()}"
    )
    bm.clear_cache()
    for _ in range(3):
        run.step()
    store = bm.paged_state_checkpoints.store
    assert not store.records and not store.tails and bm.kv.num_used == 0
