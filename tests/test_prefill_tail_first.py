# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which partial prefill takes its chunk first (ATOM_PREFILL_TAIL_FIRST,
`prefill_order.TailFirstOrder`)."""

from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import MockConfig
from test_prefill_short_first import _Delayer
from test_scheduler import _ConnectorNamespace
from test_scheduler_early_load import _Connector
from test_state_checkpoint import DEFAULT_STATE_RUNTIME

from atom.model_engine.prefill_order import (
    ShortestFirstAdmission,
    TailFirstOrder,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

BLOCK = 4


class _Engine:
    """A scheduler and the engine loop around it: `depth` batches in flight (a
    pipeline's), each retired `depth - 1` steps after it was scheduled."""

    def __init__(self, monkeypatch, *, tail=0, stateful=False, **config):
        monkeypatch.setenv("ATOM_PREFILL_TAIL_FIRST", str(tail))
        config = {
            "max_num_seqs": 8,
            "num_kvcache_blocks": 2000,
            "kv_cache_block_size": BLOCK,
            "max_model_len": 4096,
            "max_num_batched_tokens": 128,
            "enable_prefix_caching": True,
            "enable_rapidserve": False,
            "parallel_config": SimpleNamespace(data_parallel_size=1),
            **config,
        }
        runtime = {}
        if stateful:
            config = {
                "pool_entries": {"state": 32},
                "state_checkpoint_interval_tokens": -1,  # prompt ends only
                **config,
            }
            runtime["state_runtime"] = DEFAULT_STATE_RUNTIME
        self.stateful = stateful
        self.sched = Scheduler(MockConfig(**config), **runtime)
        self.depth = config.get("pipeline_parallel_size", 1)
        self.in_flight = []
        self.computed = {}  # prompt tokens computed for each request

    def add(self, tokens, max_tokens=1):
        seq = Sequence(
            list(tokens),
            BLOCK,
            sampling_params=SamplingParams(max_tokens=max_tokens),
            has_per_req_cache=self.stateful,
        )
        self.sched.add(seq)
        return seq

    def step(self):
        """One pass; what it scheduled, as (request id, tokens) in order."""
        result = self.sched.schedule()
        taken = []
        if result is not None and result[0].req_ids:
            batch, seqs = result
            taken = [(q, int(n)) for q, n in zip(seqs, batch.num_scheduled_tokens)]
            for q, n in taken[: batch.total_seqs_num_prefill]:
                self.computed[q] = self.computed.get(q, 0) + n
            self.in_flight.append(result)
            if self.depth > 1:
                self.sched.mark_pp_inflight(batch)
        if self.in_flight and (not taken or len(self.in_flight) >= self.depth):
            self.retire()
        return taken

    def retire(self):
        batch, seqs = self.in_flight.pop(0)
        if self.depth > 1:
            self.sched.release_pp_inflight(batch)
        done = [
            q
            for i, q in enumerate(batch.req_ids)
            if i >= batch.total_seqs_num_prefill or batch.is_final_chunk[i]
        ]
        if self.depth > 1 and not done:
            self.sched.register_prefill_hashes(batch, seqs.values())
            return
        self.sched.postprocess(
            list(seqs.values()) if self.depth > 1 else list(self.sched.running),
            ScheduledBatchOutput(
                req_ids=done,
                token_ids=[(999,)] * len(done),
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            ),
            batch=batch,
        )

    def drain(self, limit=2000):
        """Step until nothing is left; the steps it took."""
        for n in range(limit):
            if not (self.sched.waiting or self.sched.running or self.in_flight):
                return n
            self.step()
        pytest.fail("a request is still there")


# ── ATOM_PREFILL_TAIL_FIRST ─────────────────────────────────────────────────


def _long_and_tail(engine):
    """A long prefill, and behind it in `running` a prompt with 20 tokens left."""
    engine.sched.long_prefill_token_threshold = 64
    long, short = engine.add(range(1000, 1600)), engine.add(range(2000, 2084))
    assert engine.step() == [(long.id, 64), (short.id, 64)]
    engine.sched.long_prefill_token_threshold = 0
    return long, short


@pytest.mark.parametrize("tail", [0, 16, 20, 10**9])
def test_a_short_tail_goes_ahead_of_a_long_prefill(monkeypatch, tail):
    engine = _Engine(monkeypatch, tail=tail)
    long, short = _long_and_tail(engine)
    if tail < 20:  # running order: the long one fills this step and the next
        assert engine.step() == [(long.id, 128)]
        assert engine.step() == [(long.id, 128)]
    else:
        assert engine.step() == [(short.id, 20), (long.id, 64)]


def test_a_tail_goes_first_in_a_step_that_also_decodes(monkeypatch):
    """--enable-mixed-prefill-decode: the decodes keep their token, and the
    prefills beside them take what is left in the same order."""
    engine = _Engine(monkeypatch, tail=20, enable_mixed_prefill_decode=True)
    decode = engine.add(range(5000, 5010), max_tokens=100)
    assert engine.step() == [(decode.id, 10)]
    engine.sched.long_prefill_token_threshold = 48
    long, short = engine.add(range(1000, 1600)), engine.add(range(2000, 2060))
    assert engine.step() == [(long.id, 48), (short.id, 48), (decode.id, 1)]
    engine.sched.long_prefill_token_threshold = 0
    taken = engine.step()
    assert [q for q, _ in taken] == [short.id, long.id, decode.id]
    assert dict(taken)[short.id] == 12
    engine.drain()


def test_a_tail_goes_first_with_batches_in_flight(monkeypatch):
    """Under pipeline parallelism a prefill gets its next chunk while the last
    one is still in the pipeline: what it has left counts that chunk as done."""
    engine = _Engine(monkeypatch, tail=20, pipeline_parallel_size=2)
    long, short = _long_and_tail(engine)
    assert len(engine.in_flight) == 1
    assert engine.step() == [(short.id, 20), (long.id, 64)]
    engine.drain()
    assert engine.computed == {long.id: 600, short.id: 84}


def test_a_tail_goes_first_on_a_pd_prefill_server(monkeypatch):
    """A request ends there at its first token and its blocks wait for the decode
    to take them, which changes nothing in who goes first."""
    producer = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    with mock.patch("atom.utils.forward_context.get_kvconnector", return_value=None):
        engine = _Engine(monkeypatch, tail=20, kv_transfer_config=producer)
    assert engine.sched.caps_handoff_output
    unsent = set()
    engine.sched.kv_connector = _ConnectorNamespace(
        is_producer=True,
        request_finished=lambda seq: unsent.add(seq.id),
        should_defer_free=lambda seq: seq.id in unsent,
    )
    long, short = _long_and_tail(engine)
    assert engine.step() == [(short.id, 20), (long.id, 64)]
    engine.drain()
    assert engine.computed == {long.id: 600, short.id: 84}
    assert list(engine.sched.deferred_free_blocks) == [short.id, long.id]


class _Tier(_Connector):
    """An offload tier that loads early and holds the first `hit` tokens."""

    def __init__(self, hit):
        super().__init__()
        self.match = (hit, True)

    def should_park_partial_prefill_for_load(self, seq):
        return False


def test_a_tail_goes_first_beside_an_offload_tier(monkeypatch):
    """A request whose prefix the tier loads is no partial prefill until the
    load is in: the ones that compute keep their order around it."""
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    engine = _Engine(monkeypatch, tail=20)
    long, short = _long_and_tail(engine)
    engine.sched.kv_connector = _Tier(64)
    loading = engine.add(range(7000, 7100))
    taken = engine.step()
    assert taken[:2] == [(short.id, 20), (long.id, 64)]
    assert loading.status is SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert loading.id not in dict(taken)


def test_the_cost_estimate_reads_the_order_that_runs(monkeypatch):
    """The DP group balances the step on this estimate: it is of the chunks
    Phase 1 takes, not of the ones running order would give."""
    engine = _Engine(monkeypatch, tail=20)
    _long_and_tail(engine)
    sched = engine.sched
    chunks = sched._partial_prefill_chunks(sched.max_num_batched_tokens)
    assert chunks == [(64, 20), (64, 64)]
    assert [n for _, n in chunks] == [n for _, n in engine.step()]


def test_no_prefill_is_passed_over_for_ever(monkeypatch):
    """Under a DP cost target a step without room for a prefill far into its
    prompt can still start a fresh request, which goes ahead of it in the next."""
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", "128")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", "100")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_SLACK", "0")

    def longest_wait(max_skips):
        engine = _Engine(
            monkeypatch,
            tail=10**9,
            max_num_seqs=64,
            num_kvcache_blocks=40000,
            max_model_len=16000,
            max_num_batched_tokens=256,
            enable_prefix_caching=False,
            enable_dp_attention=True,
            parallel_config=SimpleNamespace(data_parallel_size=2),
        )
        engine.sched.prefill_order.max_skips = max_skips
        engine.sched.set_prefill_delayer(_Delayer([209920.0]))
        long = engine.add(range(8000))
        for _ in range(4):
            engine.step()
        waited = [0]
        for _ in range(100):
            engine.add([7] * 1112)
            ran = long.id in dict(engine.step())
            waited.append(0 if ran else waited[-1] + 1)
        return max(waited)

    assert longest_wait(10**9) > 90  # without the bound: never again
    assert longest_wait(TailFirstOrder.max_skips) == TailFirstOrder.max_skips


def test_the_reserve_of_shortest_first_admission_keeps_its_tails_moving(monkeypatch):
    """A request the reserve admits beside a long prefill ends at its prompt-end
    checkpoint. Nobody waits by then, so nothing is reserved and in running
    order its last chunk waits for the end of the long prefill."""

    def last_chunk_step(tail):
        engine = _Engine(monkeypatch, tail=tail, stateful=True)
        assert isinstance(engine.sched.prefill_order, ShortestFirstAdmission)
        engine.add(range(1000, 2280))
        engine.step()
        short = engine.add(range(3000, 3040))
        for n in range(20):
            engine.step()
            if engine.computed.get(short.id) == 40:
                return n

    monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_TOKENS", "64")
    assert last_chunk_step(tail=0) > 8
    assert last_chunk_step(tail=64) == 1


def test_tail_first_is_refused_where_it_would_not_apply(monkeypatch):
    with pytest.raises(ValueError, match="--enable-rapidserve"):
        _Engine(monkeypatch, tail=64, enable_rapidserve=True)
    with pytest.raises(ValueError, match="--scheduler-delay-factor"):
        _Engine(monkeypatch, tail=64, scheduler_delay_factor=0.5)
    monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_ROWS", "8")
    with pytest.raises(ValueError, match="ATOM_PREFILL_SHORT_FIRST_ROWS"):
        _Engine(monkeypatch, tail=64)
