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
    def __init__(self, monkeypatch, seed, switches, turns):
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
            state_checkpoint_interval_tokens=-1,
            state_checkpoint_demand=True,
            pool_entries={"state": SEATS + 2},
            num_kvcache_blocks=BLOCKS,
            max_num_seqs=SEATS,
            max_num_batched_tokens=BUDGET,
            max_model_len=1024,
            enable_rapidserve=False,
            parallel_config=SimpleNamespace(data_parallel_size=1),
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
            assert self.content.get(table[i]) == self._prefix(tokens, i), (
                f"{what}: block {i} ({table[i]}) at tick {self.tick}"
            )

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
            held = {b for s in self.live.values() if s is not seq for b in s.block_table}
            assert not held & set(into) and not self.filling & set(into)
            assert not {
                b for s in self.stores for b in s["table"][s["start"] // BLOCK : s["end"] // BLOCK]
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
            i
            for i in range(n)
            if batch.req_ids[i] not in self.partial | self.refused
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
        for i, seq in enumerate(scheduled.values()):
            if i < n:
                self._expect(seq.token_ids, seq.block_table, 0, starts[i], "a prefill on")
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
                        self.content[seq.block_table[i]] = self._prefix(seq.token_ids, i)
        self._complete()
        while self.engine._rejected:
            self.live.pop(self.engine._rejected.pop().id)
        for rid in [r for r, s in self.live.items() if s.status == SequenceStatus.FINISHED]:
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
        assert engine.block_manager.free_state_groups() >= SEATS


@pytest.mark.parametrize("seed", range(int(os.environ.get("SEEDS", 12))))
@pytest.mark.parametrize("on", [(), *[(k,) for k in SWITCHES], tuple(SWITCHES)])
def test_random_traffic(monkeypatch, on, seed):
    run = _Run(monkeypatch, seed, {k: SWITCHES[k] for k in on}, turns=5)
    run.run(6000)
    print(
        f"FUZZ {len(on)} {(on or ('none',))[0][:40]} seed {seed} ticks {run.tick} "
        f"loads {run.loaded} early {run.engine._early_load.submitted_total} "
        f"prefills {len(run.waited)} wait mean {sum(run.waited) / len(run.waited):.1f} "
        f"max {max(run.waited)}"
    )


def _beside_one_in_progress(monkeypatch, left, reserve="128"):
    """One step of 256 tokens with a prompt in progress that has `left` tokens to
    go. Behind it wait one of 900 tokens of which the tier holds 880, and one of 900
    that nobody holds. Returns the three and what the step computes of each."""
    for name, value in {
        "ATOM_SCHED_SHORTEST_FIRST_AGE_S": "60",
        "ATOM_SCHED_PARTIAL_RESERVE_TOKENS": reserve,
        "ATOM_SCHED_SHORTEST_FIRST_TIER_HIT": "1",
        "ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG": "1",
    }.items():
        monkeypatch.setenv(name, value)
    tier = _Tier(random.Random(0))
    engine, _, _ = engine_scheduler(
        monkeypatch,
        adapter=tier,
        pool_entries={"state": 12},
        num_kvcache_blocks=1200,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=1024,
        enable_rapidserve=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    engine.set_prefill_delayer(delayer := _EarlyDelayer())
    running, held, cold = (
        Sequence(list(range(at, at + n)), BLOCK, has_per_req_cache=True)
        for at, n in ((10_000, 256 + left), (20_000, 900), (30_000, 900))
    )
    tier.held.add(tuple(held.token_ids[:880]))

    def step(*new):
        for seq in new:
            engine.add(seq)
            seq.arrive_time = time.time()
        delayer.allow = False
        for _ in range(8):  # the lookups answer while the delayer holds
            engine.schedule()
        delayer.allow = True
        batch, _ = engine.schedule()
        return batch, dict(zip(batch.req_ids, batch.num_scheduled_tokens, strict=True))

    batch, tokens = step(running)
    assert tokens == {running.id: 256}
    engine.postprocess([running], _deferred_out([]), batch=batch)
    assert running.is_partial_prefill
    _, tokens = step(cold, held)
    return running, held, cold, tokens


def test_a_cold_long_prompt_does_not_take_what_a_load_leaves(monkeypatch):
    """The prompt in progress goes on after the step. The one the tier holds starts
    its load, which computes nothing; the cold one behind it must not take the room
    left and become a second prompt in progress, ahead of every shorter one."""
    running, held, cold, tokens = _beside_one_in_progress(monkeypatch, 562)
    assert tokens == {running.id: 192}
    assert held.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert cold.status == SequenceStatus.WAITING and not cold.block_table


def test_a_cold_long_prompt_starts_in_the_last_step_of_the_one_before(monkeypatch):
    running, held, cold, tokens = _beside_one_in_progress(monkeypatch, 50)
    assert tokens == {running.id: 50, cold.id: 192}
    assert held.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
