# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The in-flight hold under deferred output, and a P/D producer on it.

Deferred output (every role unless PP > 1, a P/D producer included) holds a
seq whose in-flight tokens already reach its output budget in the scheduler's
one in-flight set (`_inflight_token_block`, shared with PP): never decoded,
never preempted, released when its output lands -- with the next step, a pure
middle-chunk step (`ScheduledBatch.flush_prev`) or an idle flush
(`owes_output` / `flush_owed_output`). A producer caps each handoff request at
`max_tokens` 1 on admission, so the hold always keeps its T0 from a decode on
P. Covers the rule (output identical, one decode row fewer per capped finish),
PP and RapidServe decode left as they are, the prefill delayer's decode load,
the producer wiring through the real constructor (`add` and `extend`), the
runner taking owed ids (idle, middle-chunk forward, drafts), the engine's idle
sites, and the final-chunk events from record to state copy. CPU only.

A producer whose attention keeps recurrent state defers only under
`ATOM_PD_PRODUCER_DEFER_OUTPUT=1`; this module sets it for every test (the
machinery it covers is what that flag turns on) except the default-rule tests,
which clear it.
"""

import logging
import queue
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import MockConfig

import atom.model_engine.scheduler as sched_mod
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.scheduler import (
    DecodeScheduler,
    ProducerHoldWatch,
    ScheduledBatch,
    ScheduledBatchOutput,
    Scheduler,
    defers_output,
    is_deferred_pd_producer,
)
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams
from atom.utils.selector import Family

PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}


def _cfg(kv, pp=1):
    return SimpleNamespace(pipeline_parallel_size=pp, kv_transfer_config=kv)


@pytest.fixture(autouse=True)
def _producer_defer_flag(monkeypatch):
    monkeypatch.setenv("ATOM_PD_PRODUCER_DEFER_OUTPUT", "1")


_RECURRENT = [f for f in Family if f.has_recurrent_state]
_PAGED = [f for f in Family if not f.has_recurrent_state]


# ── defers_output: the default rule (flag unset) ────────────────────────────


@pytest.mark.parametrize("family", _RECURRENT)
def test_default_a_recurrent_state_producer_does_not_defer(monkeypatch, family):
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    assert defers_output(_cfg(PRODUCER), family) is False
    assert is_deferred_pd_producer(_cfg(PRODUCER), family) is False


def test_default_covers_deepseek_v41():
    """DeepSeek-V4.1 (CSA2) is one of them: its P/D producer runs undeferred."""
    assert Family.CSA2 in _RECURRENT


@pytest.mark.parametrize("family", _PAGED)
def test_default_a_paged_producer_defers(monkeypatch, family):
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    assert defers_output(_cfg(PRODUCER), family) is True
    assert is_deferred_pd_producer(_cfg(PRODUCER), family) is True


@pytest.mark.parametrize("family", list(Family))
@pytest.mark.parametrize("kv", [CONSUMER, {}, None])
def test_default_a_non_producer_defers_whatever_the_family(monkeypatch, kv, family):
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    assert defers_output(_cfg(kv), family) is True
    assert defers_output(_cfg(kv, pp=2), family) is False


def test_default_resolves_the_family_from_the_config(monkeypatch):
    """Without `family` (the scheduler has no runner) it is read off
    `hf_config`, as the runner reads it."""
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    config = SimpleNamespace(
        pipeline_parallel_size=1, kv_transfer_config=PRODUCER, hf_config=object()
    )
    with (
        mock.patch.object(sched_mod, "get_hf_text_config"),
        mock.patch.object(sched_mod, "attn_family", return_value=Family.CSA2),
    ):
        assert defers_output(config) is False
        assert is_deferred_pd_producer(config) is False
    with (
        mock.patch.object(sched_mod, "get_hf_text_config"),
        mock.patch.object(sched_mod, "attn_family", return_value=Family.MHA),
    ):
        assert defers_output(config) is True


@pytest.mark.parametrize("raw", ["0", "", "off", "false"])
def test_flag_off_values_keep_the_default(monkeypatch, raw):
    monkeypatch.setenv("ATOM_PD_PRODUCER_DEFER_OUTPUT", raw)
    assert defers_output(_cfg(PRODUCER), Family.CSA2) is False


@pytest.mark.parametrize("family", list(Family))
def test_flag_makes_every_producer_defer(family):
    assert defers_output(_cfg(PRODUCER), family) is True
    assert is_deferred_pd_producer(_cfg(PRODUCER), family) is True
    # PP is unchanged by the flag.
    assert defers_output(_cfg(PRODUCER, pp=2), family) is False


def _pre_4289_defers_output(config, family):
    """`defers_output` as it was on main before #4289 (2a226653e), copied
    verbatim apart from taking `family` resolved: the default must match it."""
    if getattr(config, "pipeline_parallel_size", 1) > 1:
        return False
    if not sched_mod.kv_config_has_producer(
        getattr(config, "kv_transfer_config", {}) or {}
    ):
        return True
    return not family.has_recurrent_state


def test_default_a_dsv41_flash_producer_does_not_defer(monkeypatch):
    """A DeepSeek-V4.1-Flash P/D producer as deployed: Mooncake P/D plus the
    Mooncake Store offload connector, PP=1, CSA2 attention resolved from the
    HF config's architecture. Undeferred by default, deferred with the flag."""
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    hf = SimpleNamespace(
        model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"]
    )
    config = SimpleNamespace(
        pipeline_parallel_size=1,
        kv_transfer_config={
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                {"kv_connector": "mooncake_store", "kv_role": "kv_both"},
            ],
        },
        hf_config=hf,
    )
    with mock.patch.object(sched_mod, "get_hf_text_config", side_effect=lambda c: c):
        assert sched_mod.attn_family(hf) is Family.CSA2
        assert defers_output(config) is False
        assert is_deferred_pd_producer(config) is False
        monkeypatch.setenv("ATOM_PD_PRODUCER_DEFER_OUTPUT", "1")
        assert defers_output(config) is True
        assert is_deferred_pd_producer(config) is True


@pytest.mark.parametrize("pp", [1, 2, 4])
@pytest.mark.parametrize("family", list(Family))
@pytest.mark.parametrize(
    "kv",
    [
        PRODUCER,
        CONSUMER,
        {"kv_connector": "mooncake", "kv_role": "kv_both"},
        {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                {"kv_connector": "mooncake_store", "kv_role": "kv_both"},
            ],
        },
        {},
        None,
    ],
)
def test_default_matches_main_before_4289(monkeypatch, kv, family, pp):
    """Flag unset, the rule is the pre-#4289 one for every role x family x PP,
    with the family passed (runner) or resolved from the config (scheduler)."""
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    config = SimpleNamespace(
        pipeline_parallel_size=pp, kv_transfer_config=kv, hf_config=object()
    )
    expected = _pre_4289_defers_output(config, family)
    assert defers_output(config, family) is expected
    with (
        mock.patch.object(sched_mod, "get_hf_text_config"),
        mock.patch.object(sched_mod, "attn_family", return_value=family),
    ):
        assert defers_output(config) is expected


# ── defers_output: under ATOM_PD_PRODUCER_DEFER_OUTPUT=1 ────────────────────


@pytest.mark.parametrize("kv", [PRODUCER, CONSUMER, {}])
def test_every_role_defers_unless_under_pp(kv):
    assert defers_output(_cfg(kv)) is True
    # Never under PP (Kimi-K3 PP2 verifies its own drafts on the host path).
    assert defers_output(_cfg(kv, pp=2)) is False


@pytest.mark.parametrize("kv", [PRODUCER, CONSUMER, {}, None])
@pytest.mark.parametrize("pp", [1, 2])
def test_a_deferred_producer_is_a_producer_that_defers(kv, pp):
    assert is_deferred_pd_producer(_cfg(kv, pp=pp)) is (kv is PRODUCER and pp == 1)


# ── Scheduler: the generic in-flight hold ───────────────────────────────────


def _config(**overrides):
    return MockConfig(
        **{
            "num_kvcache_blocks": 64,
            "kv_cache_block_size": 4,
            "max_num_batched_tokens": 64,
            "max_model_len": 64,
            **overrides,
        }
    )


def _sched(**overrides):
    sched = Scheduler(_config(**overrides))
    assert sched.is_deferred_out
    return sched


def _producer_sched(kv=PRODUCER, **overrides):
    """The real constructor with a producer/consumer role; the connector
    itself is not needed for the hold."""
    with mock.patch("atom.utils.forward_context.get_kvconnector", return_value=None):
        return Scheduler(_config(kv_transfer_config=kv, **overrides))


def _out(ids_tokens, deferred=True):
    req_ids = [rid for rid, _ in ids_tokens]
    n = len(req_ids)
    return ScheduledBatchOutput(
        req_ids=req_ids,
        token_ids=[tuple(tok) for _, tok in ids_tokens],
        num_rejected=np.zeros(n, np.int32),
        num_bonus=np.zeros(n, np.int32),
        draft_token_ids=None,
        is_deferred_out=deferred,
    )


def _prefill(
    sched, seq_factory, max_tokens=1, prompt=6, kv_transfer_params=None, admit="add"
):
    seq = seq_factory(
        list(range(10, 10 + prompt)),
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )
    if kv_transfer_params is not None:
        seq.kv_transfer_params = kv_transfer_params
    if admit == "add":
        sched.add(seq)
    else:
        # `EngineCore` admits through `extend`.
        sched.extend([seq])
    batch, seqs = sched.schedule()
    assert batch.total_seqs_num_prefill == 1 and seq.id in seqs
    # Deferred: this step's output is the previous step's (nothing yet).
    finished = sched.postprocess(list(seqs.values()), _out([]), batch=batch)
    assert finished == []
    return seq


def _scheduled_ids(result):
    if result is None or result[0] is None:
        return []
    return list(result[0].req_ids)


def test_a_one_token_request_is_held_for_its_first_token(seq_factory):
    """Any server: the final chunk's token is in flight and is the whole
    budget, so the request is not decoded again for it."""
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    assert sched.owes_output() and seq.id in sched._inflight_token_block
    assert list(seq.output_tokens) == [sched.eos_token_id]  # the placeholder

    assert seq.id not in _scheduled_ids(sched.schedule())
    assert seq in sched.running
    # Not preemptable while its token is in flight.
    assert not sched._is_preemptable(seq)
    assert not sched.preempt(seq)

    # It lands with a later step's output (here an idle flush: no batch).
    finished = sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    assert finished == [seq]
    assert list(seq.output_tokens) == [42]
    assert seq.leave_reason == "max_tokens"
    assert not sched.owes_output()


def test_a_decode_is_held_when_its_in_flight_token_is_the_last(seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory, max_tokens=3)
    # Room for 3, one in flight: decoded as usual.
    assert not sched.owes_output()
    batch, seqs = sched.schedule()
    assert list(batch.req_ids) == [seq.id]
    sched.postprocess(list(seqs.values()), _out([(seq.id, (40,))]), batch=batch)
    assert not sched.owes_output()  # 1 landed + 1 in flight < 3
    batch, seqs = sched.schedule()
    assert list(batch.req_ids) == [seq.id]
    sched.postprocess(list(seqs.values()), _out([(seq.id, (41,))]), batch=batch)
    # 2 landed + 1 in flight reach the cap: held, not decoded a 4th time.
    assert sched._inflight_token_block == {seq.id}
    assert seq.id not in _scheduled_ids(sched.schedule())
    finished = sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    assert finished == [seq] and list(seq.output_tokens) == [40, 41, 42]
    assert not sched._inflight_token_block


def test_a_seq_that_did_not_run_is_not_held(seq_factory):
    """Only a seq with a forward in flight is held: one that landed its token
    without running this step has nothing coming."""
    sched = _sched()
    seq = _prefill(sched, seq_factory, max_tokens=2)
    finished = sched.postprocess((), _out([(seq.id, (40,))]), batch=None)
    assert finished == [] and not sched.owes_output()
    assert _scheduled_ids(sched.schedule()) == [seq.id]


def test_an_eos_finish_is_not_held(seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory, max_tokens=3)
    batch, seqs = sched.schedule()
    sched.postprocess(list(seqs.values()), _out([(seq.id, (40,))]), batch=batch)
    batch, seqs = sched.schedule()
    finished = sched.postprocess(
        list(seqs.values()), _out([(seq.id, (sched.eos_token_id,))]), batch=batch
    )
    assert finished == [seq] and seq.leave_reason == "eos"
    assert not sched._inflight_token_block


def test_an_aborted_held_request_ends_without_its_output(seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    assert sched.abort_request(seq.id)
    finished = sched.postprocess((), _out([]), batch=None)
    assert finished == [seq]
    assert not sched.owes_output()
    # A late token for it lands on nothing.
    assert sched.postprocess((), _out([(seq.id, (42,))]), batch=None) == []


def test_a_flush_with_nothing_owed_drops_the_holds(seq_factory, caplog):
    """The runner owed nothing, so nothing held is in flight: the holds end
    instead of making every idle step flush again."""
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert sched.postprocess((), _out([]), batch=None) == []
    assert not sched.owes_output()
    assert any("no output owed" in r.getMessage() for r in caplog.records)
    assert _scheduled_ids(sched.schedule()) == [seq.id]


def test_a_middle_chunk_is_not_held(seq_factory):
    sched = _sched(max_num_batched_tokens=16, enable_chunked_prefill=True)
    seq = seq_factory(list(range(10, 50)), sampling_params=SamplingParams(max_tokens=1))
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert list(batch.is_final_chunk) == [False]
    assert batch.flush_prev is False
    # A pure middle chunk's runner output: no ids, not deferred.
    sched.postprocess(list(seqs.values()), _out([], deferred=False), batch=batch)
    assert not sched.owes_output()
    for _ in range(3):
        batch, seqs = sched.schedule()
        sched.postprocess(list(seqs.values()), _out([]), batch=batch)
        if list(batch.is_final_chunk) == [True]:
            break
    assert sched._inflight_token_block == {seq.id}


def test_a_prefill_batch_asks_for_the_owed_output_while_one_is_held(seq_factory):
    """`flush_prev`: a later step of pure middle chunks hands the held
    request's output back (`ModelRunner._take_prev_output`)."""
    sched = _sched(max_num_batched_tokens=16, enable_chunked_prefill=True)
    held = _prefill(sched, seq_factory)
    long = seq_factory(
        list(range(10, 50)), sampling_params=SamplingParams(max_tokens=4)
    )
    sched.add(long)
    batch, _ = sched.schedule()
    assert list(batch.req_ids) == [long.id] and list(batch.is_final_chunk) == [False]
    assert batch.flush_prev is True
    sched.postprocess([long], _out([(held.id, (42,))]), batch=batch)
    assert held.leave_reason == "max_tokens" and not sched.owes_output()
    batch, _ = sched.schedule()
    assert batch.flush_prev is False


def test_a_mixed_batch_with_a_hold_still_slices(seq_factory):
    """A held request beside a mixed prefill+decode step: the step samples, so
    it hands back the owed ids itself and asks for no flush. `flush_prev` on
    it made `slice_rows` (DeepSeek V4's `prepare_mixed`) refuse the batch."""
    sched = _sched(
        max_num_batched_tokens=16,
        enable_chunked_prefill=True,
        enable_mixed_prefill_decode=True,
    )
    held = _prefill(sched, seq_factory)
    decoding = _prefill(sched, seq_factory, max_tokens=8)
    assert sched._inflight_token_block == {held.id}
    long = seq_factory(
        list(range(10, 50)), sampling_params=SamplingParams(max_tokens=4)
    )
    sched.add(long)
    batch, _ = sched.schedule()
    assert batch.is_mixed and decoding.id in batch.req_ids
    assert held.id not in batch.req_ids and sched.owes_output()
    assert batch.flush_prev is False
    n_p = batch.total_seqs_num_prefill
    prefill, decode = batch.slice_rows(0, n_p), batch.slice_rows(
        n_p, batch.total_seqs_num
    )
    assert list(prefill.req_ids) == [long.id]
    assert list(decode.req_ids) == [decoding.id]
    # The flag is shared by a slice when set (an output-less parent).
    batch.flush_prev = True
    assert batch.slice_rows(0, n_p).flush_prev is True


# ── Output identity: the hold drops only decode rows nobody reads ───────────


class _DeferredRunner:
    """The runner's deferred output on the host: each step hands back the
    previous sampling step's ids; output token k of a request is
    `_token(id, k)`. Counts the decode rows it ran."""

    def __init__(self):
        self.prev = None
        self.next_index = {}
        self.decode_rows = 0

    @staticmethod
    def token(req_id, k):
        return 1_000_000 + 100 * req_id + k

    def _owed(self):
        prev, self.prev = self.prev, None
        return _out(prev or [])

    def forward(self, batch):
        if not batch.produces_output():
            if batch.flush_prev:
                return self._owed()
            return _out([], deferred=False)
        out = _out(self.prev or [])
        sampled = []
        final = batch.is_final_chunk
        n_prefill = batch.total_seqs_num_prefill
        for i, rid in enumerate(batch.req_ids):
            if i < n_prefill and final is not None and not final[i]:
                sampled.append((rid, (-1,)))  # dropped by postprocess
                continue
            k = self.next_index.get(rid, 0)
            self.next_index[rid] = k + 1
            self.decode_rows += i >= n_prefill
            sampled.append((rid, (self.token(rid, k),)))
        self.prev = sampled
        return out

    def flush(self):
        return self._owed()


def _drive(sched, requests, seq_factory):
    """The engine loop: forward, or flush on a step with nothing to forward
    while output is owed. Returns {id: output} and the runner."""
    runner = _DeferredRunner()
    seqs = []
    for prompt, max_tokens in requests:
        seq = seq_factory(
            list(range(10, 10 + prompt)),
            sampling_params=SamplingParams(max_tokens=max_tokens),
        )
        seqs.append(seq)
        sched.add(seq)
    done = {}
    for _ in range(500):
        result = sched.schedule()
        if result is None or result[0] is None or not result[0].req_ids:
            if not sched.owes_output():
                assert not sched.running, "stalled with nothing owed"
                if not sched.waiting:
                    break
                continue
            finished = sched.postprocess((), runner.flush(), batch=None)
        else:
            batch, ran = result
            finished = sched.postprocess(
                list(ran.values()), runner.forward(batch), batch=batch
            )
        for seq in finished:
            done[seq.id] = list(seq.output_tokens)
    assert len(done) == len(seqs)
    return {seq.id: done[seq.id] for seq in seqs}, runner, seqs


_REQUESTS = [(6, 1), (5, 2), (7, 3), (20, 5), (3, 1), (9, 4), (30, 2)]


def test_the_hold_keeps_output_identical_and_drops_the_wasted_decode(
    seq_factory, monkeypatch
):
    held_out, held_runner, seqs = _drive(
        _sched(max_num_batched_tokens=16), _REQUESTS, seq_factory
    )
    for seq, (_, max_tokens) in zip(seqs, _REQUESTS):
        assert held_out[seq.id] == [
            _DeferredRunner.token(seq.id, k) for k in range(max_tokens)
        ]
    # Exactly the rows the output needs: one per token after the first.
    assert held_runner.decode_rows == sum(n - 1 for _, n in _REQUESTS)

    # Without the hold (the previous rule): the same output, plus a decode
    # row for each request whose last token was still in flight.
    monkeypatch.setattr(Scheduler, "_settle_deferred_holds", lambda *a, **k: None)
    plain_out, plain_runner, plain_seqs = _drive(
        _sched(max_num_batched_tokens=16), _REQUESTS, seq_factory
    )
    for seq, plain in zip(seqs, plain_seqs):
        assert [t - 100 * seq.id for t in held_out[seq.id]] == [
            t - 100 * plain.id for t in plain_out[plain.id]
        ]
    assert plain_runner.decode_rows > held_runner.decode_rows


# ── PP keeps its own semantics ──────────────────────────────────────────────


def test_pp_postprocess_neither_holds_nor_releases(seq_factory):
    """Under PP the set belongs to the head (`mark_pp_inflight` /
    `release_pp_inflight`): an undeferred postprocess never clears a mark,
    even one whose seq just landed its token (a middle-chunk batch landing
    before the final chunk's), and adds no budget hold."""
    sched = Scheduler(_config(pipeline_parallel_size=2))
    assert not sched.is_deferred_out and not sched.owes_output()
    seq = seq_factory(list(range(10, 16)), sampling_params=SamplingParams(max_tokens=2))
    sched.add(seq)
    batch, seqs = sched.schedule()
    sched.mark_pp_inflight(batch)
    assert sched._inflight_token_block == {seq.id}
    sched.postprocess(list(seqs.values()), _out([(seq.id, (40,))], False), batch=batch)
    assert sched._inflight_token_block == {seq.id}  # only the head releases
    sched.release_pp_inflight(batch)
    assert not sched._inflight_token_block
    # One token short of the cap, undeferred: no hold, decoded as before.
    assert _scheduled_ids(sched.schedule()) == [seq.id]
    assert not sched._inflight_token_block


def test_the_decode_scheduler_never_holds(seq_factory):
    """RapidServe decode (`DecodeScheduler`) decodes every running seq and
    its engine has no idle flush: a seq whose last token is in flight is
    decoded again, as before, never held (it could not be preempted)."""
    sched = DecodeScheduler(_config(), disagg_cu_shm_name="")
    assert sched.is_deferred_out and not sched.holds_inflight_budget
    seq = seq_factory(list(range(10, 16)), sampling_params=SamplingParams(max_tokens=2))
    sched.add(seq)
    assert sched.allocate_waiting() == [seq]
    sched.on_prefill_done(seq.id, 6, 40)  # T0 landed: one token left
    batch, seqs = sched.schedule()
    assert list(batch.req_ids) == [seq.id]
    # Its last token is in flight; the base scheduler would hold it here.
    assert sched.postprocess(list(seqs.values()), _out([]), batch=batch) == []
    assert not sched._inflight_token_block and not sched.owes_output()
    assert _scheduled_ids(sched.schedule()) == [seq.id]


# ── The prefill delayer: a held request is not decode load ──────────────────


class _LocalDelayer:
    """A local coalescer (DP 1) that protects decode while there is any and
    records the decode load the scheduler reports."""

    is_local = True
    max_queue_ms = None
    ttft_max_ticks = 5
    rank_prefill_costs = ()

    def __init__(self, protects):
        self.protects = protects
        self.loads = []

    def protects_decode(self, running_decode_batch):
        self.loads.append(running_decode_batch)
        return self.protects and running_decode_batch > 0

    def should_allow_prefill(self, prefillable, pending_tokens, **kwargs):
        self.loads.append(kwargs["running_decode_batch"])
        hold = self.protects and kwargs["running_decode_batch"] > 0
        return PrefillDecision(allow=not hold, prefillable_ranks=int(prefillable))


@pytest.mark.parametrize("protects", [False, True])
def test_held_requests_are_not_decode_load_for_the_delayer(seq_factory, protects):
    """Only held requests running (a producer between arrivals): no decode
    load. The coalescer takes its "no decode -> fire" fast path instead of
    probing the queue, and decode protection does not hold the prefill for
    a decode that cannot run."""
    sched = _sched()
    held = _prefill(sched, seq_factory)
    assert list(sched.running) == [held] and sched.owes_output()
    delayer = _LocalDelayer(protects)
    sched.set_prefill_delayer(delayer)

    def no_probe(*a, **k):
        raise AssertionError("probed the queue: held requests counted as decode")

    sched._local_prefill_pending_work = no_probe
    fresh = seq_factory(
        list(range(60, 66)), sampling_params=SamplingParams(max_tokens=4)
    )
    sched.add(fresh)
    batch, _ = sched.schedule()
    assert delayer.loads and set(delayer.loads) == {0}
    assert list(batch.req_ids) == [fresh.id] and batch.total_seqs_num_prefill == 1


def test_a_pp_inflight_mark_is_still_decode_load_for_the_delayer(seq_factory):
    """Undeferred (PP), `mark_pp_inflight` fills the same set while the
    pipeline is filled, but those requests are decoded once their token
    lands: the delayer still counts them as decode load."""
    sched = Scheduler(_config(pipeline_parallel_size=2))
    assert not sched.is_deferred_out
    seq = seq_factory(list(range(10, 16)), sampling_params=SamplingParams(max_tokens=4))
    sched.add(seq)
    batch, seqs = sched.schedule()
    sched.mark_pp_inflight(batch)
    sched.postprocess(list(seqs.values()), _out([(seq.id, (40,))], False), batch=batch)
    assert list(sched.running) == [seq] and sched._inflight_token_block == {seq.id}
    delayer = _LocalDelayer(protects=True)
    sched.set_prefill_delayer(delayer)
    sched.add(seq_factory(list(range(60, 66))))
    sched.schedule()
    assert delayer.loads and set(delayer.loads) == {1}


def test_a_decode_beside_a_hold_is_still_decode_load(seq_factory):
    sched = _sched()
    _prefill(sched, seq_factory)  # held
    _prefill(sched, seq_factory, max_tokens=8)  # decoding
    delayer = _LocalDelayer(protects=True)
    sched.set_prefill_delayer(delayer)
    sched.add(seq_factory(list(range(60, 66))))
    batch, _ = sched.schedule()
    assert delayer.loads and set(delayer.loads) == {1}
    assert batch.total_seqs_num_prefill == 0


# ── A P/D producer, through the real constructor ────────────────────────────


@pytest.mark.parametrize("admit", ["add", "extend"])
@pytest.mark.parametrize("role", ["producer", "consumer"])
def test_the_producer_wiring_arms_only_on_a_producer(seq_factory, role, admit):
    sched = _producer_sched(PRODUCER if role == "producer" else CONSUMER)
    producer = role == "producer"
    assert sched.is_deferred_out
    assert sched.caps_handoff_output is producer
    assert isinstance(sched._producer_watch, ProducerHoldWatch) is producer
    # A handoff request with a budget its proxy did not cap.
    seq = _prefill(
        sched,
        seq_factory,
        max_tokens=8,
        kv_transfer_params={"do_remote_decode": True},
        admit=admit,
    )
    assert seq.max_tokens == (1 if producer else 8)
    # The producer holds it for its T0; elsewhere it is an ordinary decode.
    assert (seq.id in sched._inflight_token_block) is producer
    assert (seq.id in _scheduled_ids(sched.schedule())) is not producer


def test_default_an_undeferred_recurrent_producer_still_caps_handoff(
    monkeypatch, seq_factory
):
    """Flag unset, a recurrent-state producer (DeepSeek-V4.1 CSA2) runs
    undeferred but still caps a handoff request at `max_tokens` 1: it
    finishes on T0 and is never decoded on P, so the handed-off state is not
    advanced past T0. No hold, so no watchdog."""
    monkeypatch.delenv("ATOM_PD_PRODUCER_DEFER_OUTPUT")
    with (
        mock.patch.object(sched_mod, "get_hf_text_config"),
        mock.patch.object(sched_mod, "attn_family", return_value=Family.CSA2),
    ):
        sched = _producer_sched()
    assert not sched.is_deferred_out
    assert sched.caps_handoff_output and sched._producer_watch is None
    seq = seq_factory(list(range(10, 16)), sampling_params=SamplingParams(max_tokens=8))
    seq.kv_transfer_params = {"do_remote_decode": True}
    sched.add(seq)
    assert seq.max_tokens == 1
    batch, seqs = sched.schedule()
    assert batch.total_seqs_num_prefill == 1 and seq.id in seqs
    finished = sched.postprocess(
        list(seqs.values()), _out([(seq.id, (42,))], deferred=False), batch=batch
    )
    assert finished == [seq] and list(seq.output_tokens) == [42]
    assert not sched._inflight_token_block
    assert seq.id not in _scheduled_ids(sched.schedule())


def test_a_producer_under_pp_is_left_as_it_was(seq_factory):
    sched = _producer_sched(pipeline_parallel_size=2)
    assert not sched.caps_handoff_output and sched._producer_watch is None
    seq = seq_factory(list(range(10, 16)), sampling_params=SamplingParams(max_tokens=8))
    seq.kv_transfer_params = {"do_remote_decode": True}
    sched.add(seq)
    assert seq.max_tokens == 8


def test_a_producer_request_without_handoff_keeps_its_budget(seq_factory):
    sched = _producer_sched()
    seq = _prefill(sched, seq_factory, max_tokens=3)
    assert seq.max_tokens == 3 and not sched.owes_output()
    assert _scheduled_ids(sched.schedule()) == [seq.id]


# ── Watchdog and rate-limited warnings (producer only, observe only) ────────


def _defer_warnings(caplog, text):
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


def test_a_hold_kept_too_long_warns_once_per_interval(seq_factory, caplog):
    sched = _producer_sched()
    watch = sched._producer_watch
    seq = _prefill(sched, seq_factory)
    held = sched._inflight_token_block
    # Postprocess saw it first on the real clock; restart on this test's.
    watch.held_since.clear()
    t0 = 1.0e9  # past any real monotonic clock, so later real scans are gated
    with caplog.at_level(logging.WARNING, logger="atom"):
        watch.observe(held, now=t0)  # first seen
        assert watch.holds_stuck == 0
        watch.observe(held, now=t0 + sched_mod._HOLD_WARN_S + 1)
        assert watch.holds_stuck == 1
        # Within the warning interval: counted, not logged again.
        watch.observe(held, now=t0 + sched_mod._HOLD_WARN_S + 5)
        assert watch.holds_stuck == 1
        # Scans faster than `_HOLD_SCAN_S` are skipped.
        watch.observe(held, now=t0 + sched_mod._HOLD_WARN_S + 5.5)
    msgs = _defer_warnings(caplog, "waiting for their output")
    assert len(msgs) == 1 and f"oldest {seq.id} " in msgs[0]

    # Observe only: still held and not decoded; its T0 still releases it.
    assert seq.id not in _scheduled_ids(sched.schedule())
    finished = sched.postprocess((), _out([(seq.id, (42,))]), batch=None)
    assert finished == [seq] and list(seq.output_tokens) == [42]
    assert watch.held_since == {} and watch.holds_stuck == 0


def test_decoding_a_handoff_request_warns_once_per_interval(caplog):
    watch = ProducerHoldWatch()

    def _seq(i, handoff=True):
        return SimpleNamespace(
            id=i, kv_transfer_params={"do_remote_decode": True} if handoff else None
        )

    with caplog.at_level(logging.WARNING, logger="atom"):
        for i in range(5):
            watch.note_decodes([_seq(7), _seq(9, handoff=False)], now=100.0 + i)
        watch.note_decodes([_seq(8)], now=100.0 + sched_mod._PD_DEFER_WARN_INTERVAL_S)
    msgs = _defer_warnings(caplog, "decoding handoff request")
    assert watch.handoff_decodes == 6
    assert msgs == [
        "[PD-PRODUCER-DEFER] decoding handoff request 7 (1 so far)",
        "[PD-PRODUCER-DEFER] decoding handoff request 8 (6 so far)",
    ]


def test_the_schedule_path_counts_a_handoff_decode(seq_factory):
    """Only reachable if the cap is bypassed: the decode is counted."""
    sched = _producer_sched()
    seq = _prefill(sched, seq_factory, max_tokens=3)
    seq.kv_transfer_params = {"do_remote_decode": True}
    batch, _ = sched.schedule()
    assert list(batch.req_ids) == [seq.id]
    assert sched._producer_watch.handoff_decodes == 1


# ── Runner: the previous step's ids on a step that samples nothing ──────────


_MODS = {}


@pytest.fixture(scope="module")
def _stand_ins():
    """The real runner and engine modules, AITER stood in for (one context)."""
    with atom_without_aiter() as load:
        _MODS["runner"] = load("atom.model_engine.model_runner")
        _MODS["engine"] = load("atom.model_engine.engine_core")
        yield _MODS


@pytest.fixture
def runner_mod(_stand_ins):
    return _stand_ins["runner"]


@pytest.fixture
def engine_mod(_stand_ins):
    return _stand_ins["engine"]


class _FakeGpuTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device, non_blocking=False):
        return self.values.clone()


@pytest.fixture
def processor(runner_mod, monkeypatch):
    original_empty = torch.empty

    def empty(*args, pin_memory=False, **kwargs):
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: mock.MagicMock())
    proc = object.__new__(runner_mod.tokenIDProcessor)
    proc.async_copy_stream = mock.Mock()
    proc._output_request_capacity = 4
    proc.num_spec_tokens = 0
    proc.is_deferred_out = True
    proc.clean()
    return proc


def _batch(req_ids):
    return SimpleNamespace(
        req_ids=list(req_ids),
        total_seqs_num=len(req_ids),
        return_logprobs=[False] * len(req_ids),
    )


def test_take_prev_output_hands_back_the_previous_steps_ids(processor):
    a = _batch([10, 11])
    ids = _FakeGpuTensor(torch.tensor([5, 6], dtype=torch.int32))
    assert processor.prepare_sampled_ids(a, ids, mock.Mock()) == ({}, None)
    assert processor.take_prev_output() is not None


def test_take_prev_output_then_the_next_step_owes_nothing(processor):
    a = _batch([10, 11])
    processor.prepare_sampled_ids(
        a, _FakeGpuTensor(torch.tensor([5, 6], dtype=torch.int32)), mock.Mock()
    )
    taken = processor.take_prev_output()
    token_ids, logprobs, rejected, bonus, drafts = taken
    assert token_ids == {10: (5,), 11: (6,)}
    assert logprobs is None and drafts is None
    assert rejected.tolist() == [0, 0] and bonus.tolist() == [0, 0]
    assert processor.token_ids_cpu == []
    # Nothing is owed twice.
    assert processor.take_prev_output() is None
    # The next sampling step hands back nothing for `a` (already taken).
    b = _batch([12])
    got, _ = processor.prepare_sampled_ids(
        b, _FakeGpuTensor(torch.tensor([7], dtype=torch.int32)), mock.Mock()
    )
    assert got == {}
    got, _ = processor.prepare_sampled_ids(
        _batch([13]),
        _FakeGpuTensor(torch.tensor([8], dtype=torch.int32)),
        mock.Mock(),
    )
    assert got == {12: (7,)}


class _CarriedOver(Exception):
    pass


def test_a_take_keeps_the_device_carryover_for_rows_that_continue(processor):
    """Only the host copy is taken: `prev_batch`, its ids and its drafts stay
    on the device, so a request of it that goes on decoding is carried over
    (`get_token_locations`, its drafts staged from the GPU) as without the
    flush. Dropping them sent it down the first-decode path, which stages
    neither its drafts nor its previous status."""
    a = _batch([10, 11])
    ids = _FakeGpuTensor(torch.tensor([5, 6], dtype=torch.int32))
    processor.prepare_sampled_ids(a, ids, mock.Mock())
    drafts = object()
    processor.draft_token_ids = drafts
    processor.pre_num_decode_token_per_seq = 3
    assert processor.take_prev_output() is not None
    assert processor.prev_batch is a and processor.prev_token_ids is ids
    assert processor.draft_token_ids is drafts
    assert processor.pre_num_decode_token_per_seq == 3

    processor.input_ids = SimpleNamespace(np=np.zeros(8, dtype=np.int32))
    processor.use_spec = True
    processor._publish_input_ids = mock.Mock(return_value="first decode")
    processor.get_token_locations = mock.Mock(side_effect=_CarriedOver)
    decode = SimpleNamespace(
        scheduled_tokens=np.zeros(4, dtype=np.int32),
        total_tokens_num=4,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=4,
        total_seqs_num_prefill=0,
        is_mixed=False,
    )
    with pytest.raises(_CarriedOver):
        processor._stage_input_ids(decode, 4, None)
    processor._publish_input_ids.assert_not_called()


def test_take_prev_output_takes_the_status_queued_with_the_ids(processor):
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    processor.spec_status_queue.send(torch.tensor([[1], [0]], dtype=torch.int32))
    _, _, rejected, bonus, _ = processor.take_prev_output()
    assert rejected.tolist() == [0] and bonus.tolist() == [1]
    # Read, not taken: the next output step maps it onto its carried rows.
    rejected, bonus = processor.recv_spec_status()
    assert rejected.tolist() == [0] and bonus.tolist() == [1]
    assert processor.recv_spec_status() == (None, None)


def test_take_prev_output_takes_the_drafts_queued_with_the_ids(processor):
    """With a drafter each output step queues one draft set with its ids: a
    take hands them back with the ids, so the next output step's
    `prepare_draft_ids` does not read `prev_batch`'s drafts as its own."""
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    processor.send_draft_token_ids_to_cpu(torch.tensor([[7, 8]], dtype=torch.int32))
    processor.pre_num_decode_token_per_seq = 3
    *_, drafts = processor.take_prev_output()
    assert np.asarray(drafts).tolist() == [[7, 8]]
    assert processor.recv_draft_token_ids().size == 0  # nothing left queued


def _middle_chunk_runner(runner_mod, processor, monkeypatch):
    """A runner whose `forward` reaches the pure-middle-chunk return: the
    model, the KV hooks and the forward context stood in for."""
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = processor
    runner._settle_outputs = None
    runner.spec_status_deferred = False
    for name in (
        "_advance_forward_vars",
        "_gate_staging_reuse",
        "_mark_staging_h2d_enqueued",
        "_settle_target_pcp_split",
        "_finish_pp_aux",
        "_kv_after_forward",
        "_record_forward_vars_event",
    ):
        setattr(runner, name, lambda *a: None)
    runner._record_kv_cache_ready = lambda batch: None
    runner.prepare_model = lambda batch: (None,) * 6
    runner.run_model = lambda input_ids, batch: None
    monkeypatch.setattr(runner_mod, "prepare_token_constraints", lambda *a: None)
    monkeypatch.setattr(
        runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(runner_mod, "reset_forward_context", lambda: None)
    monkeypatch.setattr(
        runner_mod,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=1, is_last_rank=True),
    )
    return runner


@pytest.mark.parametrize("flush_prev", [True, False])
def test_a_pure_middle_chunk_forward_hands_back_the_owed_ids(
    runner_mod, processor, monkeypatch, flush_prev
):
    """`ScheduledBatch.flush_prev` on a step of pure middle chunks: `forward`
    returns the previous step's ids (its forward only). Without the flag the
    ids stay owed, as before."""
    runner = _middle_chunk_runner(runner_mod, processor, monkeypatch)
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    middle = SimpleNamespace(
        req_ids=[20],
        total_seqs_num=1,
        produces_output=lambda: False,
        flush_prev=flush_prev,
        is_dummy_run=False,
    )
    out = runner.forward(middle)
    if flush_prev:
        assert out.req_ids == [10] and out.token_ids == [(5,)]
        assert out.is_deferred_out is True
        assert not processor.owes_prev_output()
    else:
        assert out.req_ids == [20] and out.token_ids == []
        assert processor.owes_prev_output()


def test_take_prev_output_is_off_when_undeferred(processor):
    processor.is_deferred_out = False
    processor.prev_batch = _batch([1])
    assert processor.take_prev_output() is None


def test_flush_deferred_output_is_empty_when_nothing_is_owed(runner_mod, processor):
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = processor
    runner._settle_outputs = None
    out = runner.flush_deferred_output()
    assert out.req_ids == [] and out.token_ids == []
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    out = runner.flush_deferred_output()
    assert out.req_ids == [10] and out.token_ids == [(5,)]
    assert out.is_deferred_out is True and out.get_idx(10) == 0


def test_a_flush_settles_the_ids_it_hands_out(runner_mod, processor):
    """A flush is a hand-out like `postprocess`'s: the step override's guard
    (gfx1250 `OutputGuard`) checks the ids' step before they leave, and counts
    the hand-out. Nothing owed, nothing handed out, nothing settled."""
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = processor
    settled = []
    runner._settle_outputs = settled.append
    assert runner.flush_deferred_output().req_ids == []
    assert settled == []
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    out = runner.flush_deferred_output()
    assert out.req_ids == [10] and settled == [True]


def test_a_timed_out_step_s_ids_do_not_leave_through_a_flush(runner_mod, processor):
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = processor

    def settle(deferred):
        raise RuntimeError("stale step")

    runner._settle_outputs = settle
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    with pytest.raises(RuntimeError, match="stale step"):
        runner.flush_deferred_output()


# ── Runner: the state copy behind its final chunk, and the events' lifetime ─


def _relocating_runner(runner_mod, monkeypatch, ready):
    main, side = mock.Mock(name="main"), mock.Mock(name="side")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: main)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: side)
    entered = []

    class _Ctx:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            entered.append(self.stream)

        def __exit__(self, *exc):
            entered.pop()

    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    runner = object.__new__(runner_mod.ModelRunner)
    runner.device = "cuda:0"
    runner._final_chunk_ready = ready
    runner._final_chunk_released = []
    calls = []
    runner.attn_metadata_builder = SimpleNamespace(
        state_owner=None,
        relocate_state_slots=lambda pairs: calls.append(("copy", entered[-1], pairs)),
        release_requests=lambda ids: calls.append(("release", ids)),
    )
    runner._kv_pool_memory = lambda: SimpleNamespace(writes_issued=lambda: None)
    connector = SimpleNamespace(
        note_state_stages=lambda stages: calls.append(("note", entered[-1], stages))
    )
    return runner, connector, main, side, calls


def test_the_state_copy_waits_only_for_its_final_chunk(runner_mod, monkeypatch):
    final = object()
    runner, connector, main, side, calls = _relocating_runner(
        runner_mod, monkeypatch, {7: final}
    )
    stages = {7: (3, 60), 8: (4, 61)}
    runner._relocate_behind_final_chunks(connector, stages)
    side.wait_event.assert_called_once_with(final)
    # No record for 8: as before, behind this stream.
    side.wait_stream.assert_called_once_with(main)
    assert calls == [("copy", side, [(3, 60), (4, 61)]), ("note", side, stages)]
    main.wait_stream.assert_called_once_with(side)
    assert 7 not in runner._final_chunk_ready


def test_a_final_chunk_s_event_orders_its_state_copy(runner_mod, monkeypatch):
    """From the final chunk's forward (`_record_kv_cache_ready`) through the
    dispatch RPC (`_process_kvconnector_output_relocating`): the copy waits on
    that chunk's event on the side stream, not on everything queued since
    (`side.wait_stream(main)`)."""
    runner, connector, main, side, calls = _relocating_runner(
        runner_mod, monkeypatch, {}
    )
    recorded = []

    class _Event:
        def record(self):
            recorded.append(self)

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    connector.start_load_kv = lambda meta: calls.append(("dispatch", meta))
    monkeypatch.setattr(runner_mod, "get_kvconnector", lambda: connector)
    final = SimpleNamespace(
        total_seqs_num_prefill=2, req_ids=[7, 8], is_final_chunk=[True, False]
    )
    runner._record_kv_cache_ready(final)
    assert len(recorded) == 1 and runner._final_chunk_ready == {7: recorded[0]}

    meta = SimpleNamespace(state_stages={7: (3, 60)})
    runner._process_kvconnector_output_relocating(meta)
    side.wait_event.assert_called_once_with(recorded[0])
    side.wait_stream.assert_not_called()
    assert calls == [
        ("copy", side, [(3, 60)]),
        ("note", side, {7: (3, 60)}),
        ("dispatch", meta),
    ]
    main.wait_stream.assert_called_once_with(side)
    assert runner._final_chunk_ready == {}


@pytest.mark.parametrize(
    "kv, pp, slots, keeps",
    [
        (PRODUCER, 1, 8, True),
        (CONSUMER, 1, 8, False),
        (PRODUCER, 2, 8, False),
        (PRODUCER, 1, 0, False),
    ],
)
def test_a_deferred_producer_runner_asks_for_finished_requests(
    runner_mod, kv, pp, slots, keeps
):
    """Its final-chunk events are per-request state: the runner reports it
    keeps some (`keeps_request_state`), so the engine sends `release_requests`
    and the map does not grow for the life of the server, even when the
    attention builder keeps none."""
    runner = object.__new__(runner_mod.ModelRunner)
    runner.attn_metadata_builder = SimpleNamespace(keeps_request_state=lambda: False)
    config = SimpleNamespace(
        state_transfer_slots=slots, kv_transfer_config=kv, pipeline_parallel_size=pp
    )
    runner._bind_state_transfer_slots(config)
    assert (runner._final_chunk_ready == {}) is keeps
    assert runner._keeps_request_state() is keeps
    relocating = (
        runner.process_kvconnector_output
        == runner._process_kvconnector_output_relocating
    )
    assert relocating is bool(slots)


def test_a_released_requests_event_survives_until_its_copy(runner_mod, monkeypatch):
    """`release_requests` comes with the postprocess that finished the
    request, before the metadata that relocates its copy: dropping its event
    there would put the copy behind the whole queued step again. It is
    dropped at the next forward instead, after that relocation."""
    handed_off, aborted = object(), object()
    runner, connector, _main, side, calls = _relocating_runner(
        runner_mod, monkeypatch, {7: handed_off, 9: aborted}
    )
    runner.release_requests([], [], [7, 9])
    assert ("release", [7, 9]) in calls
    assert set(runner._final_chunk_ready) == {7, 9}
    # The next step's metadata relocates 7's copy behind its own final chunk.
    runner._relocate_behind_final_chunks(connector, {7: (3, 60)})
    side.wait_event.assert_called_once_with(handed_off)
    side.wait_stream.assert_not_called()
    # The next forward drops what was released before it (9 never staged).
    decode = SimpleNamespace(total_seqs_num=1, total_seqs_num_prefill=0)
    runner._record_kv_cache_ready(decode)
    assert runner._final_chunk_ready == {} and runner._final_chunk_released == []


def test_a_dp_dummy_keeps_a_released_requests_event(runner_mod, monkeypatch):
    """Under DP an idle flush can finish a held request (release) and a dummy
    forward follows before the step that relocates its copy: the dummy has
    no requests and keeps the event, so the copy still waits on its final
    chunk only. The next forward with requests drops it."""
    final = object()
    runner, connector, _main, side, _calls = _relocating_runner(
        runner_mod, monkeypatch, {7: final}
    )
    runner.release_requests([], [], [7])
    # As `dummy_execution` builds it.
    dummy = ScheduledBatch(seqs={}, num_scheduled_tokens=[], total_tokens_num=0)
    runner._record_kv_cache_ready(dummy)
    assert runner._final_chunk_ready == {7: final}
    assert runner._final_chunk_released == [7]
    runner._relocate_behind_final_chunks(connector, {7: (3, 60)})
    side.wait_event.assert_called_once_with(final)
    side.wait_stream.assert_not_called()
    runner._record_kv_cache_ready(
        SimpleNamespace(total_seqs_num=1, total_seqs_num_prefill=0)
    )
    assert runner._final_chunk_released == []


def test_only_requests_with_an_event_are_queued_for_release(runner_mod, monkeypatch):
    """A request without a final-chunk event (rejected at admission, aborted
    before its final chunk) has nothing to drop: it is not queued, so a run
    of such releases with no forward between them cannot grow the queue."""
    final = object()
    runner, *_ = _relocating_runner(runner_mod, monkeypatch, {7: final})
    for rejected in range(100, 110):
        runner.release_requests([], [], [rejected])
    assert runner._final_chunk_released == []
    runner.release_requests([], [], [11, 7])
    assert runner._final_chunk_released == [7]
    runner._final_chunk_ready.clear()
    runner._final_chunk_released.clear()
    runner.release_requests([], [], [7])
    assert runner._final_chunk_released == []


def test_a_runner_without_the_map_only_releases_the_builder(runner_mod):
    runner = object.__new__(runner_mod.ModelRunner)
    released = []
    runner.attn_metadata_builder = SimpleNamespace(release_requests=released.append)
    runner.release_requests([], [], [7])
    assert released == [[7]]
    assert runner._final_chunk_ready is None and runner._final_chunk_released == ()


# ── EngineCore: the idle flush ──────────────────────────────────────────────


@pytest.mark.parametrize("owed", [False, True])
def test_an_idle_step_flushes_owed_output(engine_mod, owed):
    core = object.__new__(engine_mod.EngineCore)
    core.scheduler = SimpleNamespace(owes_output=lambda: owed)
    out = object()
    core.runner_mgr = SimpleNamespace(call_func=mock.Mock(return_value=out))
    core._postprocess = mock.Mock()
    assert engine_mod.flush_owed_output(core) is owed
    if owed:
        core.runner_mgr.call_func.assert_called_once_with(
            "flush_deferred_output", wait_out=True
        )
        core._postprocess.assert_called_once_with((), out, None)
    else:
        core.runner_mgr.call_func.assert_not_called()


@pytest.mark.parametrize("scheduled", [None, (None, {})])
def test_an_empty_schedule_flushes_before_idling(engine_mod, scheduled):
    """Both no-batch returns of `schedule()`: nothing at all, and no batch."""
    core = object.__new__(engine_mod.EngineCore)
    core.kv_transfer_enabled = False
    core.step_hooks = []
    core.label = "Engine Core"
    core.scheduler = SimpleNamespace(
        schedule=lambda: scheduled,
        take_rejected=list,
        owes_output=lambda: True,
    )
    order = []
    core.runner_mgr = SimpleNamespace(
        call_func=lambda *a, **k: order.append(a[0]) or "out"
    )
    core._postprocess = lambda *a: order.append("postprocess")
    core._advance_idle_kv_transfer = lambda *a, **k: order.append("idle")
    assert core._process_engine_step_inner() is False
    assert order == ["flush_deferred_output", "postprocess", "idle"]


@pytest.mark.parametrize("kv_transfer", [False, True])
def test_a_step_with_only_held_requests_lands_their_output(
    engine_mod, seq_factory, kv_transfer
):
    """A P/D producer between arrivals: every running request is held, so
    `schedule()` returns an empty decode batch. That step lands the owed
    output (the held request finishes and hands off) instead of idling with
    it, which would hold the request forever and spin the engine."""
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    core = object.__new__(engine_mod.EngineCore)
    core.kv_transfer_enabled = kv_transfer
    core._wake_event = mock.Mock()
    core.step_hooks = []
    core.label = "Engine Core"
    core.scheduler = sched
    calls = []

    def call_func(name, *args, **kwargs):
        calls.append(name)
        assert name == "flush_deferred_output", name
        return _out([(seq.id, (42,))])

    core.runner_mgr = SimpleNamespace(call_func=call_func)
    polled = []
    core._poll_kv_transfer_progress = lambda: polled.append(True) or False
    core._wait_for_kv_progress = mock.Mock()
    core._release_request_resources = mock.Mock()
    core.stream_output_queue = queue.Queue()
    core.output_queue = queue.Queue()

    assert core._process_engine_step_inner() is False
    # The empty-batch site (after the forward/poll), not the no-batch ones.
    assert polled == [True]
    assert calls == ["flush_deferred_output"]
    outputs = []
    while not core.output_queue.empty():
        outputs.append(core.output_queue.get_nowait())
    assert outputs[-1] == [seq]  # finished, after its stream output
    assert list(seq.output_tokens) == [42] and not sched.owes_output()
    core._release_request_resources.assert_called_once_with([seq])
    core._wait_for_kv_progress.assert_not_called()


def test_held_status_does_not_leak_into_running(seq_factory):
    sched = _sched()
    seq = _prefill(sched, seq_factory)
    assert seq.status == SequenceStatus.RUNNING


# ── A held request is no running decode (load wait, pre-phase, DP vote) ─────


def _held_and_waiting(seq_factory, decoding=False):
    """A deferred producer with one handoff request held for its T0 (its
    `max_tokens` capped to 1 on admission) and the next one waiting. With
    `decoding`, also a request without handoff that decodes on (returned
    in place of the waiting one)."""
    sched = _producer_sched()
    held = _prefill(
        sched, seq_factory, max_tokens=8, kv_transfer_params={"do_remote_decode": True}
    )
    assert held.max_tokens == 1 and held.id in sched._inflight_token_block
    assert held in sched.running and not held.is_partial_prefill
    if decoding:
        seq = _prefill(sched, seq_factory, max_tokens=4)
        # Its first token lands (budget 4: it decodes on); `held` stays held.
        sched.postprocess((), _out([(seq.id, (7,))]), batch=None)
        assert seq.id not in sched._inflight_token_block
        assert held.id in sched._inflight_token_block
        return sched, held, seq
    waiting = seq_factory(
        list(range(30, 36)), sampling_params=SamplingParams(max_tokens=8)
    )
    waiting.kv_transfer_params = {"do_remote_decode": True}
    sched.add(waiting)
    return sched, held, waiting


def test_a_held_request_is_no_running_decode(seq_factory):
    sched, held, _ = _held_and_waiting(seq_factory)
    assert sched.is_deferred_out and sched._partial_prefill_count == 0
    assert not sched.has_running_decode()
    # Not a decode candidate either: the same rule `_schedule()` applies.
    assert held not in list(sched._decode_candidates())


def test_a_held_request_does_not_stop_the_pre_phase(seq_factory):
    """The pre-schedule tier-load pass runs with only holds running, and
    reaches the early-load walk for the waiting request (lookup answered)."""
    from atom.kv_transfer.offload import load_wait

    sched, _, waiting = _held_and_waiting(seq_factory)
    with (
        mock.patch.object(sched, "_prefetch_waiting_lookups") as prefetch,
        mock.patch.object(sched, "_early_load_tier_prefixes", return_value=[]) as early,
    ):
        assert load_wait.prestart_tier_loads(sched) == []
    prefetch.assert_called_once_with()
    early.assert_called_once_with()
    assert waiting in sched.waiting


def test_a_real_decode_next_to_a_hold_is_a_running_decode(seq_factory):
    from atom.kv_transfer.offload import load_wait

    sched, _, decoding = _held_and_waiting(seq_factory, decoding=True)
    sched.add(
        seq_factory(list(range(30, 36)), sampling_params=SamplingParams(max_tokens=8))
    )
    assert decoding in list(sched._decode_candidates())
    assert sched.has_running_decode()
    with mock.patch.object(sched, "_early_load_tier_prefixes") as early:
        assert load_wait.prestart_tier_loads(sched) == []
    early.assert_not_called()


def test_a_partial_prefill_and_a_hold_are_no_running_decode(seq_factory):
    sched, _, _ = _held_and_waiting(seq_factory)
    sched.running.append(SimpleNamespace(is_partial_prefill=True, id=-1))
    sched._partial_prefill_count += 1
    assert not sched.has_running_decode()
    sched.running.append(SimpleNamespace(is_partial_prefill=False, id=-2))
    assert sched.has_running_decode()


def test_under_pp_the_in_flight_batch_still_counts_as_decoding():
    """PP marks the head's in-flight decodes in the same set; they decode
    again once released, so they stay counted (no deferred output)."""
    sched = object.__new__(Scheduler)
    sched.is_deferred_out = False
    sched.running = [SimpleNamespace(is_partial_prefill=False, id=1)]
    sched._partial_prefill_count = 0
    sched._inflight_token_block = {1}
    assert sched.has_running_decode()


def test_holds_only_leave_the_dp_group_not_decoding(
    engine_mod, seq_factory, monkeypatch
):
    """`_sync_dp_state` sends this rank's `has_running_decode`: with only
    holds running, the group is not decoding, so the load wait keeps its
    budget (`LoadWaitState.budget_s`)."""
    sched, _, _ = _held_and_waiting(seq_factory)
    p = engine_mod.DPEngineCoreProc.__new__(engine_mod.DPEngineCoreProc)
    p.label = "dp0"
    p._shutting_down = False
    p.dp_group = object()
    p.scheduler = sched
    sent = []

    def all_reduce(tensor, op=None, group=None):
        sent.append(tensor.tolist())

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    p._sync_dp_state(True, False, False)
    assert sent[-1][4] == 0 and p.dp_group_decoding is False
    # A real decode on this rank is sent as one.
    p.scheduler, _, _ = _held_and_waiting(seq_factory, decoding=True)
    p._sync_dp_state(True, False, False)
    assert sent[-1][4] == 1 and p.dp_group_decoding is True


# ── The idle flush does not wait on the GPU ahead of a DP dummy ─────────────


def _flush_core(engine_mod, cls, ready, owed=True):
    core = object.__new__(cls)
    core.scheduler = SimpleNamespace(owes_output=lambda: owed)
    calls = []
    out = object()

    def call_func(name, *args, **kwargs):
        calls.append(name)
        if name == "deferred_output_ready":
            return ready
        return out

    core.runner_mgr = SimpleNamespace(call_func=call_func)
    core._postprocess = mock.Mock()
    return core, calls, out


@pytest.mark.parametrize("ready", [False, True])
def test_a_dp_idle_flush_takes_only_landed_output(engine_mod, ready):
    core, calls, out = _flush_core(engine_mod, engine_mod.DPEngineCoreProc, ready)
    assert engine_mod.flush_owed_output(core) is True
    if ready:
        assert calls == ["deferred_output_ready", "flush_deferred_output"]
        core._postprocess.assert_called_once_with((), out, None)
    else:
        # Left owed: the dummy that follows lands it behind its own launch.
        assert calls == ["deferred_output_ready"]
        core._postprocess.assert_not_called()


@pytest.mark.parametrize("ready", [False, True])
def test_without_dp_and_when_asked_the_flush_waits(engine_mod, ready):
    core, calls, _ = _flush_core(engine_mod, engine_mod.EngineCore, ready)
    assert engine_mod.flush_owed_output(core) is True
    assert calls == ["flush_deferred_output"]
    core, calls, _ = _flush_core(engine_mod, engine_mod.DPEngineCoreProc, ready)
    assert engine_mod.flush_owed_output(core, wait=True) is True
    assert calls == ["flush_deferred_output"]


def test_nothing_owed_asks_the_runner_nothing(engine_mod):
    core, calls, _ = _flush_core(
        engine_mod, engine_mod.DPEngineCoreProc, ready=False, owed=False
    )
    assert engine_mod.flush_owed_output(core) is False
    assert calls == []


def test_a_dp_step_with_only_holds_does_not_wait_before_its_dummy(engine_mod):
    """The empty-batch site: owed output not yet on the host is left to the
    dummy forward; the step neither flushes nor sleeps on KV progress."""
    core = object.__new__(engine_mod.DPEngineCoreProc)
    core.kv_transfer_enabled = True
    core._wake_event = mock.Mock()
    core.step_hooks = []
    core.label = "dp0"
    batch = SimpleNamespace(req_ids=[], connector_meta_output=None)
    core.scheduler = SimpleNamespace(
        schedule=lambda: (batch, {}),
        take_rejected=list,
        owes_output=lambda: True,
        prefill_delayer=None,
    )
    calls = []
    core.runner_mgr = SimpleNamespace(
        call_func=lambda name, *a, **k: calls.append(name) or False
    )
    core._poll_kv_transfer_progress = lambda: False
    core._wait_for_kv_progress = mock.Mock()
    core._postprocess = mock.Mock()
    assert core._process_engine_step_inner() is False
    assert calls == ["deferred_output_ready"]
    core._wait_for_kv_progress.assert_not_called()
    core._postprocess.assert_not_called()


def test_deferred_output_ready_queries_the_copy_event(runner_mod, processor):
    runner = object.__new__(runner_mod.ModelRunner)
    runner.tokenID_processor = processor
    assert runner.deferred_output_ready() is True  # nothing owed
    processor.prepare_sampled_ids(
        _batch([10]), _FakeGpuTensor(torch.tensor([5], dtype=torch.int32)), mock.Mock()
    )
    event = processor.token_ids_cpu[0][1]
    event.query = mock.Mock(return_value=False)
    event.synchronize = mock.Mock(side_effect=AssertionError("waited"))
    assert runner.deferred_output_ready() is False
    event.query.return_value = True
    assert runner.deferred_output_ready() is True
    event.synchronize.assert_not_called()
