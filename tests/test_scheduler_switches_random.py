# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Random multi-turn traffic over a real Scheduler, BlockManager and LMCache MP
scheduler with the queue switches on: every request ends, nothing stays held, a
prefill step fits its budget and its context cap, and every block a prefill
reads, a store sends or a load fills holds what the prompt says it holds."""

import os
import random
import time
from types import SimpleNamespace

import pytest
from test_lmcache_mp_native_scheduler import (
    Adapter,
    _deferred_out,
    _EarlyDelayer,
    engine_scheduler,
    storage_config,  # noqa: F401
)

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
)
from atom.kv_transfer.offload.mp.deployment import _mp_session_id
from atom.kv_transfer.offload.mp.native_state_worker import (
    NATIVE_STATE_MP_STORE_CHANNEL,
)
from atom.model_engine import prefill_order
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

BLOCK, CHUNK, BUDGET, SEATS, BLOCKS = 4, 8, 128, 4, 420
CAP = 320
TICK_S = 0.05
SWITCHES = {
    "ATOM_SCHED_SHORTEST_FIRST_TIER_HIT": "1",
    "ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG": "1",
    "ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS": str(CAP),
    "ATOM_SCHED_PARTIAL_FIRST_TOKENS": "64",
    "ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS": "48",
    "ATOM_OFFLOAD_EARLY_LOAD_MP": "1",
}


class _Answer:
    def __init__(self, value, polls):
        self.value, self.polls = value, polls

    def query(self):
        self.polls -= 1
        return self.polls < 0

    def result(self, timeout=None):
        return self.value


class _Tier(Adapter):
    """A cache server that holds prefixes and counts the read locks on them."""

    lmcache_tokens_per_chunk = CHUNK

    def __init__(self, rng):
        super().__init__()
        self.rng = rng
        self.held = set()  # stored prefixes, whole
        self.locks = {}  # request id -> [start, end) its lookup still locks
        self._client = self
        self._parallel = SimpleNamespace(tp_size=1)
        self._pending_lookups, self._lookup_results = set(), {}
        self._asked = {}

    def _create_key(self, token_ids, start, end, request_id, worker_id):
        return (tuple(token_ids[start:end]), request_id)

    def lookup(self, key, tp_size):
        self._asked[key[1]] = key[0]
        return _Answer(None, self.rng.randrange(3))

    def _hit(self, request_id):
        tokens = self._asked[request_id]
        hit = next(
            (n for n in range(len(tokens), 0, -CHUNK) if tokens[:n] in self.held), 0
        )
        self.locks[request_id] = [0, hit]
        return hit

    def query_prefetch_status(self, request_id):
        return _Answer(self._hit(request_id) // CHUNK, self.rng.randrange(3))

    def maybe_submit_lookup_request(self, request_id, token_ids):
        if request_id not in self._pending_lookups:
            end = len(token_ids) // CHUNK * CHUNK
            self._asked[request_id] = tuple(token_ids[:end])
            self._pending_lookups.add(request_id)
            self._lookup_results[request_id] = self._hit(request_id)

    def check_lookup_result(self, request_id):
        return self._lookup_results.get(request_id)

    def free_lookup_locks(self, *, token_ids, start, end, request_id):
        lock = self.locks[request_id]
        assert lock[0] <= start <= end <= lock[1], "a lock is given back twice"
        if start == lock[0]:
            lock[0] = end
        else:
            assert end == lock[1]
            lock[1] = start

    def cleanup_lookup_result(self, request_id):
        self._pending_lookups.discard(request_id)
        self._lookup_results.pop(request_id, None)

    def end_session(self, request_id):
        super().end_session(request_id)
        self.locks.pop(request_id, None)


class _Run:
    def __init__(self, monkeypatch, seed, switches, turns, **config):
        self.rng = rng = random.Random(seed)
        self.clock = 1000.0
        self.gap = rng.choice((4, 12, 60, 300))  # ticks between two turns
        # Its own clock: the age cap and the lookup's wait count ticks.
        fake = SimpleNamespace(time=lambda: self.clock)
        monkeypatch.setattr(prefill_order, "time", fake)
        for name, value in {
            "ATOM_SCHED_SHORTEST_FIRST_AGE_S": "6",
            "ATOM_SCHED_PARTIAL_RESERVE_TOKENS": "64",
            "ATOM_SCHED_ANCHOR_TIER_CHUNK": "1",
            "ATOM_SCHED_SAVE_PENDING_CKPT": "1",
            "ATOM_SCHED_DROP_SUPERSEDED_CKPT": "1",
            "ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC": "0.4",
            "ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK": "0.8",
            **switches,
        }.items():
            monkeypatch.setenv(name, value)
        self.tier = _Tier(rng)
        self.engine, self.connector, _ = engine_scheduler(
            monkeypatch,
            adapter=self.tier,
            midstep=True,
            **{
                "state_checkpoint_interval_tokens": -1,
                "state_checkpoint_demand": True,
                "pool_entries": {"state": SEATS + 2},
                "num_kvcache_blocks": BLOCKS,
                "max_num_seqs": SEATS,
                "max_num_batched_tokens": BUDGET,
                "max_model_len": 1024,
                "enable_rapidserve": False,
                "parallel_config": SimpleNamespace(data_parallel_size=1),
                **config,
            },
        )
        self.engine.set_prefill_delayer(
            PrefillDelayer(
                1, None, BUDGET, prefill_decode_interval=6, clock=lambda: self.clock
            )
        )
        self.impl = self.connector._require_impl()
        refuse = self.impl._mark_load_skip

        def refused(seq, reason, *rest):
            if reason != "hbm_satisfies_after_alloc":
                self.refused.add(seq.id)
            return refuse(seq, reason, *rest)

        monkeypatch.setattr(self.impl, "_mark_load_skip", refused)
        self.content = {}  # block id -> the prefix that ends with its tokens
        self.stores, self.loads, self.failed = [], [], set()
        self.held_out, self.k = [], 0
        self.live, self.every, self.waited, self.loaded = {}, {}, [], 0
        head = [7] * 40
        self.sessions = [
            {"tokens": head + self._new(rng.choice((20, 60, 200, 400))), "turns": turns}
            for _ in range(9)
        ]
        self.tick = 0

    def _new(self, n):
        return [self.rng.randrange(10, 10**6) for _ in range(n)]

    def _arrivals(self):
        for session in self.sessions:
            seq = session.get("seq")
            if seq is not None and seq.id not in self.live:
                # What it said, then something new; now and then a fresh start.
                said = [t for t in seq.token_ids if t >= 0]
                more = self._new(self.rng.choice((6, 30, 90, 170)))
                session["tokens"] = (said + more)[:900]
                session["seq"] = seq = None
                session["at"] = self.tick + self.rng.randrange(self.gap)
            if seq is None and session["turns"] and self.tick >= session.get("at", 0):
                session["turns"] -= 1
                seq = Sequence(
                    list(session["tokens"]),
                    BLOCK,
                    sampling_params=SamplingParams(
                        max_tokens=self.rng.randrange(1, 25), ignore_eos=True
                    ),
                    has_per_req_cache=True,
                )
                seq.arrive_time = self.clock
                session["seq"] = self.live[seq.id] = seq
                seq._came = self.tick
                self.every[seq.id] = seq
                self.engine.add(seq)

    def _prefix(self, tokens, index):
        return hash(tuple(tokens[: (index + 1) * BLOCK]))

    def _expect(self, tokens, table, start, end, what):
        for i in range(start // BLOCK, end // BLOCK):
            assert self.content.get(table[i]) == self._prefix(
                tokens, i
            ), f"{what}: block {i} ({table[i]}) at tick {self.tick}"

    def _fill(self, tokens, table, start, end):
        for i in range(start // BLOCK, end // BLOCK):
            assert table[i] not in self.filling, f"written under a load: {table[i]}"
            self.content[table[i]] = self._prefix(tokens, i)

    @property
    def filling(self):
        return {b for load in self.loads for b in load["into"]}

    def _dispatch(self, meta):
        for r in getattr(meta, "requests", []):
            end = r.native_state.boundary_tokens
            tokens = list(self.every[r.req_id].token_ids[:end])
            table = list(r.block_ids)
            if r.save_operation is not None:
                # It reads what the tier has not got: from `saved_before` on.
                start = self.impl._native_saves[r.save_operation].saved_before
                self._expect(tokens, table, start, end, "a store of")
                self.stores.append(
                    {"op": r.save_operation, "tokens": tokens, "table": table,
                     "start": start, "end": end}
                )  # fmt: skip
                continue
            seq = self.every[r.req_id]
            start = seq.offload_load_start_tokens
            self._expect(tokens, table, 0, start, "a load on top of")
            into = table[start // BLOCK : end // BLOCK]
            held = {
                b for s in self.live.values() if s is not seq for b in s.block_table
            }
            assert not held & set(into) and not self.filling & set(into)
            assert not {
                b
                for s in self.stores
                for b in s["table"][s["start"] // BLOCK : s["end"] // BLOCK]
            } & set(into), "a load into what a store still reads"
            key = _mp_session_id(self.impl._config, str(r.req_id))
            # The worker gives these back from here on.
            assert self.tier.locks.pop(key) == [start, end], "not what was locked"
            slots = [s.state_slot for s in self.live.values() if s.state_slot >= 0]
            assert slots.count(r.native_state.destination_slot) == 1
            self.loads.append(
                {"op": r.load_operation, "tokens": tokens, "table": table,
                 "start": start, "end": end, "into": into}
            )  # fmt: skip

    def _complete(self):
        done = KVConnectorOutput()
        stores = [s for s in self.stores if self.rng.random() < 0.3]
        for s in stores:
            self._expect(
                s["tokens"], s["table"], s["start"], s["end"], "a finished store of"
            )
            self.stores.remove(s)
            self.tier.held.add(tuple(s["tokens"]))
        done.finished_saving = {s["op"] for s in stores}
        done.connector_completions = {
            ConnectorCompletion(NATIVE_STATE_MP_STORE_CHANNEL, s["op"], True)
            for s in stores
        }
        for load in [x for x in self.loads if self.rng.random() < 0.3]:
            self.loads.remove(load)
            if self.rng.random() < 0.1:
                done.failed_loading.add(load["op"])
                self.failed.add(load["op"].req_id)  # resumes whatever is left
                continue
            self._fill(load["tokens"], load["table"], load["start"], load["end"])
            self.loaded += 1
            done.finished_loading.add(load["op"])
        self.engine._update_from_kv_xfer_finished(done)

    def _forward(self, batch, scheduled):
        n = batch.total_seqs_num_prefill
        tokens = [int(t) for t in batch.num_scheduled_tokens]
        assert sum(tokens[:n]) <= BUDGET
        starts = [int(t) for t in batch.num_cached_tokens]
        ends = [a + b for a, b in zip(starts, tokens)]
        # Not the ones whose load was refused (a pool with no room for the image)
        # after the order and the cap had let them by.
        fresh = [
            i for i in range(n) if batch.req_ids[i] not in self.partial | self.refused
        ]
        if self.engine._prefill_context_cap and fresh and n > 1:
            others = sum(e for i, e in enumerate(ends[:n]) if i not in fresh)
            padded = sum(-(-ends[i] // BLOCK) * BLOCK for i in fresh)
            assert padded + others <= CAP or (len(fresh) == 1 and fresh[0] == 0)
        # A prompt whose last rows alone wait for a free state slot has as good as
        # ended: the order took it for done.
        going = [
            i
            for i, seq in enumerate(scheduled.values())
            if i < n and seq.num_tokens - ends[i] > CHUNK
        ]
        if getattr(self.engine.prefill_order, "skip_long", False) and any(
            batch.req_ids[i] in self.partial for i in going
        ):
            late = {i for i in going if batch.req_ids[i] not in self.failed}
            assert not late & set(fresh), "one more partial"
        order = self.engine.prefill_order
        if order.first_tokens or order.long_tokens:
            cut = [
                i for i in going if i in fresh and batch.req_ids[i] not in self.failed
            ]
            assert len(cut) <= 1, "two prompts cut in a step"
            if order.first_tokens and not order.long_tokens and cut and n > 1:
                # 8 tokens of a chunk unit may be left over, and an image's rung.
                assert tokens[cut[0]] >= order.first_tokens - CHUNK or cut == [0]
        for i, seq in enumerate(scheduled.values()):
            if i < n:
                self._expect(
                    seq.token_ids, seq.block_table, 0, starts[i], "a prefill on"
                )
                self._fill(seq.token_ids, seq.block_table, starts[i], ends[i])
                if seq.id not in self.partial and seq._came is not None:
                    self.waited.append(self.tick - seq._came)
                    seq._came = None
        self.partial = (self.partial - set(batch.req_ids)) | {
            batch.req_ids[i] for i in range(n) if not batch.is_final_chunk[i]
        }

    partial: set = frozenset()  # requests midway through a chunked prefill

    def step(self):
        self.tick += 1
        self.clock += TICK_S
        self._arrivals()
        if self.rng.random() < 0.01 and self.live:
            seq = self.rng.choice(list(self.live.values()))
            self.engine.abort_request(seq.id)
        if self.rng.random() < 0.02 and self.tier.held:
            self.tier.held.discard(self.rng.choice(sorted(self.tier.held)))
        self.refused = set()
        result = self.engine.schedule()
        batch = result[0] if result is not None else None
        if batch is not None:
            self._dispatch(batch.connector_meta_output)
        if batch is None or not batch.req_ids:
            if self.engine.owes_output():
                self.engine.postprocess((), _deferred_out(self.held_out), batch=None)
                self.held_out = []
        else:
            self._forward(batch, result[1])
            out, self.held_out = _deferred_out(self.held_out), []
            for i, rid in enumerate(batch.req_ids):
                if i < batch.total_seqs_num_prefill and not batch.is_final_chunk[i]:
                    continue
                self.k += 1
                self.held_out.append((rid, (10**6 + self.k,)))
            self.engine.postprocess(list(result[1].values()), out, batch=batch)
        for seq in self.live.values():  # what a decode wrote, once its token is known
            if seq.block_table and not seq.is_partial_prefill:
                known = min(seq.num_cached_tokens, len(seq.token_ids))
                for i in range(seq.num_prompt_tokens // BLOCK, known // BLOCK):
                    if i < len(seq.block_table):
                        self.content[seq.block_table[i]] = self._prefix(
                            seq.token_ids, i
                        )
        self._complete()
        while self.engine._rejected:
            self.live.pop(self.engine._rejected.pop().id)
        for rid in [
            r for r, s in self.live.items() if s.status == SequenceStatus.FINISHED
        ]:
            del self.live[rid]

    def run(self, limit):
        while self.live or any(s["turns"] for s in self.sessions):
            self.step()
            assert self.tick < limit, [
                (s.id, s.status, s.num_tokens, s.num_cached_tokens)
                for s in self.live.values()
            ]
        for _ in range(80):  # the stores still on their way
            self.step()
        engine = self.engine
        assert not engine.waiting and not engine.running and not self.loads
        assert engine._num_parked_remote_kv == 0 and not engine._early_load.entries
        assert not engine.deferred_free_blocks
        left = {k: v for k, v in self.tier.locks.items() if v[1] > v[0]}
        assert not left, "read locks nobody gives back"
        # What is still lent holds a checkpoint the next batch will store.
        lent = engine.block_manager.paged_state_checkpoints._scratch_queued
        assert engine.block_manager.free_state_groups() + len(lent) >= SEATS


@pytest.mark.parametrize("seed", range(int(os.environ.get("SEEDS", 12))))
@pytest.mark.parametrize("on", [(), *[(k,) for k in SWITCHES], tuple(SWITCHES)])
def test_random_traffic(monkeypatch, on, seed):
    run = _Run(monkeypatch, seed, {k: SWITCHES[k] for k in on}, turns=5)
    run.run(6000)
    early = run.engine._early_load.submitted_total
    assert ("ATOM_OFFLOAD_EARLY_LOAD_MP" in on) or not early
    EARLY[on] = EARLY.get(on, 0) + early
    print(
        f"FUZZ {len(on)} {(on or ('none',))[0][:40]} seed {seed} ticks {run.tick} "
        f"loads {run.loaded} early {run.engine._early_load.submitted_total} "
        f"prefills {len(run.waited)} wait mean {sum(run.waited) / len(run.waited):.1f} "
        f"max {max(run.waited)}"
    )


EARLY: dict = {}  # loads started ahead of a turn, by the switches that were on


def test_random_traffic_did_load_early():
    """Behind the runs above: with the switch on they started loads early."""
    if not EARLY:
        pytest.skip("test_random_traffic has not run in this process")
    assert all(
        n > 0 for on, n in EARLY.items() if "ATOM_OFFLOAD_EARLY_LOAD_MP" in on
    ), EARLY


class _BesideOneInProgress:
    """Steps of 256 tokens with a reserve of 128, both queue switches on, and a
    prompt in progress with `left` tokens to go. `self.tier` answers with the
    longest prefix it holds with a state at its end."""

    def __init__(self, monkeypatch, left, **config):
        for name, value in {
            "ATOM_SCHED_SHORTEST_FIRST_AGE_S": "60",
            "ATOM_SCHED_PARTIAL_RESERVE_TOKENS": "128",
            "ATOM_SCHED_SHORTEST_FIRST_TIER_HIT": "1",
            "ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG": "1",
        }.items():
            monkeypatch.setenv(name, value)
        self.tier = _Tier(random.Random(0))
        self.engine, _, _ = engine_scheduler(
            monkeypatch,
            adapter=self.tier,
            pool_entries={"state": 40},
            num_kvcache_blocks=2400,
            max_num_seqs=8,
            max_num_batched_tokens=256,
            max_model_len=1024,
            enable_rapidserve=False,
            parallel_config=SimpleNamespace(data_parallel_size=1),
            **config,
        )
        self.engine.set_prefill_delayer(delayer := _EarlyDelayer())
        self.delayer, self.at, self.batch = delayer, 10_000, None
        self.running = self.prompt(256 + left)
        assert self.step(self.running) == {self.running.id: 256}

    def prompt(self, n, held=0):
        self.at += 10_000
        seq = Sequence(list(range(self.at, self.at + n)), BLOCK, has_per_req_cache=True)
        if held:
            self.tier.held.add(tuple(seq.token_ids[:held]))
        return seq

    def wait(self, *new, ticks=8):
        for seq in new:
            self.engine.add(seq)
            seq.arrive_time = time.time()
        self.delayer.allow = False
        for _ in range(ticks):  # the lookups answer while the delayer holds
            self.engine.schedule()

    def step(self, *new, ticks=8):
        """The tokens the next prefill step computes, by request."""
        if self.batch is not None:
            self.engine.postprocess(
                list(self.engine.running), _deferred_out([]), batch=self.batch
            )
        self.wait(*new, ticks=ticks)
        self.delayer.allow = True
        self.batch, _ = self.engine.schedule()
        self.loads = {
            r.req_id: r.load_operation
            for r in getattr(self.batch.connector_meta_output, "requests", [])
            if r.load_operation is not None
        }
        return dict(
            zip(self.batch.req_ids, self.batch.num_scheduled_tokens, strict=True)
        )

    def end_load(self, seq, *, failed=False):
        done = KVConnectorOutput()
        (done.failed_loading if failed else done.finished_loading).add(
            self.loads[seq.id]
        )
        self.engine._update_from_kv_xfer_finished(done)


def _loading(seq):
    return seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_a_cold_long_prompt_does_not_take_what_a_load_leaves(monkeypatch):
    """The prompt in progress goes on after the step. The one the tier holds starts
    its load, which computes nothing; the cold one behind it must not take the room
    left and become a second prompt in progress, ahead of every shorter one."""
    run = _BesideOneInProgress(monkeypatch, 562)
    held, cold = run.prompt(900, held=880), run.prompt(900)
    assert run.step(cold, held) == {run.running.id: 192}
    assert _loading(held)
    assert cold.status == SequenceStatus.WAITING and not cold.block_table


def test_a_cold_long_prompt_starts_in_the_last_step_of_the_one_before(monkeypatch):
    run = _BesideOneInProgress(monkeypatch, 50)
    held, cold = run.prompt(900, held=880), run.prompt(900)
    assert run.step(cold, held) == {run.running.id: 50, cold.id: 192}
    assert _loading(held)


def test_a_loaded_prompt_ends_beside_the_one_in_progress(monkeypatch):
    run = _BesideOneInProgress(monkeypatch, 562)
    held = run.prompt(900, held=880)
    assert run.step(held) == {run.running.id: 192}
    run.end_load(held)
    assert run.step() == {run.running.id: 192, held.id: 20}


def test_every_load_starts_in_one_step_and_the_short_prompt_runs(monkeypatch):
    run = _BesideOneInProgress(monkeypatch, 562)
    held, too, short = (
        run.prompt(900, held=880),
        run.prompt(900, held=880),
        run.prompt(40),
    )
    assert run.step(held, too, short) == {run.running.id: 192, short.id: 40}
    assert _loading(held) and _loading(too)


def test_a_prompt_is_ordered_by_what_the_last_stored_state_leaves(monkeypatch):
    """The tier may hold pages past the last state it holds: its answer ends at the
    state, and 388 tokens of 900 are to be computed."""
    run = _BesideOneInProgress(monkeypatch, 562)
    longer, held, shorter = run.prompt(500), run.prompt(900, held=512), run.prompt(300)
    run.wait(longer, held, shorter)
    assert list(run.engine.waiting) == [shorter, held, longer]


def test_a_prompt_the_tier_holds_is_found_behind_twenty_cold_ones(monkeypatch):
    """The tier is asked for the head of the queue alone, 16 requests by default: a
    server that orders 64 asks for as many."""
    monkeypatch.setenv("OFFLOAD_ASYNC_LOOKUP_DEPTH", "64")
    run = _BesideOneInProgress(monkeypatch, 562)
    cold = [run.prompt(900) for _ in range(20)]
    held = run.prompt(900, held=880)
    run.wait(*cold, held, ticks=24)
    assert run.engine.waiting[0] is held


def test_a_prompt_whose_load_failed_is_computed_and_not_loaded_again(monkeypatch):
    run = _BesideOneInProgress(monkeypatch, 562)
    held = run.prompt(900, held=880)
    assert run.step(held) == {run.running.id: 192}
    run.tier.held.clear()
    run.end_load(held, failed=True)
    done = 0
    while done < 900:  # the one in progress first, then all of its own tokens
        tokens = run.step()
        done += tokens.get(held.id, 0)
        assert tokens and not _loading(held) and held.id not in run.loads
    assert done == 900


def test_a_loaded_prompt_is_not_held_to_what_another_was_left(monkeypatch):
    """ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS alone: 228 tokens start with 128 beside 80
    that run whole; in the next step a loaded prompt of 150 runs whole too."""
    monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "120")
    run = _BesideOneInProgress(monkeypatch, 40)
    whole, held, long = run.prompt(80), run.prompt(662, held=512), run.prompt(228)
    first = run.step(whole, held, long)
    assert first == {run.running.id: 40, whole.id: 80, long.id: 128}
    run.end_load(held)
    assert run.step() == {long.id: 100, held.id: 150}
    cold = run.prompt(300)
    assert run.step(cold) == {cold.id: 256}  # nobody goes on any more


def test_a_loaded_prompt_takes_its_tokens_of_the_step(monkeypatch):
    """ATOM_SCHED_PARTIAL_FIRST_TOKENS alone: the chunk of the one in progress ends at a
    checkpoint, and a loaded prompt takes half of the 192 tokens left, up to its own. One
    of 120 waits; it does not become a second one in progress on the rest."""
    monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", "64")
    run = _BesideOneInProgress(monkeypatch, 562, state_checkpoint_interval_tokens=512)
    held, mid = run.prompt(612, held=512), run.prompt(120)
    assert run.step(held) == {run.running.id: 192}
    run.end_load(held)
    assert run.step(mid) == {run.running.id: 64, held.id: 96}


def _next_turn(monkeypatch, stored):
    """100 tokens on from the end of the one in progress. HBM keeps 296 tokens of that
    prefix with the state; the tier holds `stored` of the turn, and a load of fewer than
    64 is not worth it."""
    monkeypatch.setenv("ATOM_SCHED_ANCHOR_TIER_CHUNK", "1")
    run = _BesideOneInProgress(
        monkeypatch,
        44,
        midstep=True,
        state_checkpoint_interval_tokens=-1,
        state_checkpoint_demand=True,
        offload_min_load_tokens=64,
    )
    impl = run.engine.kv_connector._require_impl()
    monkeypatch.setattr(impl, "_min_load_tokens", 64)
    for _ in range(3):  # its last chunk, and the image of its state
        run.step()
    tokens = [*run.running.token_ids[:300], *range(900_000, 900_100)]
    run.tier.held.add(tuple(tokens[:stored]))
    return run, Sequence(tokens, BLOCK, has_per_req_cache=True)


@pytest.mark.parametrize("stored", [296, 336])
def test_a_prompt_hbm_serves_as_far_is_not_loaded_early(monkeypatch, stored):
    """As far, or nearly: the early pass leaves it to its turn, and the tier's answer
    with it. The tier is asked once, and the reserve counts its 104 tokens beside a
    prompt in progress, as no load is to come."""
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MP", "1")
    run, turn = _next_turn(monkeypatch, stored)
    long = run.prompt(900)
    run.step(long)
    asked = []
    ask = run.tier.lookup
    monkeypatch.setattr(run.tier, "lookup", lambda *a: asked.append(a) or ask(*a))
    assert run.step(turn) == {long.id: 128, turn.id: 104}
    assert len(asked) == 1 and not run.engine._early_load.submitted_total


@pytest.mark.parametrize("switch", ["0", "1"])
def test_a_prompt_hbm_serves_as_far_needs_no_seat_for_a_load(monkeypatch, switch):
    """Every free seat is promised to a load. The connector asks for one at every tier hit,
    and the step ends there; with one of the three switches on, which would make that
    common, only at a prompt that would load."""
    monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", switch)
    run, turn = _next_turn(monkeypatch, 296)
    run.engine._num_parked_remote_kv = run.engine.max_num_seqs - 1
    assert run.step(turn).get(turn.id) == (104 if switch == "1" else None)
