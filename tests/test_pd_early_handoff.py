# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D early handoff, negotiated per request.

P offers it (`/kv_transfer_info` `early_handoff`), D declares what it can
receive (`chunked_receive`), the router asks per request. P answers when its
scheduler first schedules the request's prefill (never while it queues), with
an NDJSON body whose second line marks the end of the prefill, and may
allocate before D's write request only while its pool provably keeps room for
every registered chunked request.

CPU only. Reuses the chunked-transfer protocol fixtures (real schedulers, real
producer/consumer workers, CPU buffers in place of HBM and the NIC).
"""

import asyncio
import json
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_pd_chunked_transfer import (
    decode_worker,
    dispatch,
    idle_producer,
    mc,
    post_write_requests,
    publish,
)
from wait_helpers import WAIT_S, until

from atom.kv_transfer.disaggregation.types import KVConnectorOutput

TRANSFER = "early-xfer"


class _AnswerRecorder:
    """Stands in for `EarlyAnswerSender`: records each transfer P's scheduler
    connector told its front end to answer."""

    def __init__(self, address):
        self.address = address
        self.sent = []
        self._taken = 0

    def send(self, transfer_id):
        self.sent.append(transfer_id)

    def take(self):
        """The answers sent since the last call (what the router relays)."""
        new = self.sent[self._taken :]
        self._taken = len(self.sent)
        return new


def make_scheduler_connector(
    monkeypatch, is_producer, *, early, speculative=None, num_kvcache_blocks=100, **kv
):
    conn = _make_scheduler_connector(
        monkeypatch,
        is_producer,
        early=early,
        speculative=speculative,
        num_kvcache_blocks=num_kvcache_blocks,
        **kv,
    )
    if conn._early_answer is not None:
        conn._early_answer = _AnswerRecorder(conn._early_answer.address)
    return conn


def _make_scheduler_connector(
    monkeypatch, is_producer, *, early, speculative=None, num_kvcache_blocks=100, **kv
):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1" if early else "0")
    if speculative is None:
        monkeypatch.delenv("ATOM_PD_EARLY_HANDOFF_SPECULATIVE", raising=False)
    else:
        monkeypatch.setenv(
            "ATOM_PD_EARLY_HANDOFF_SPECULATIVE", "1" if speculative else "0"
        )
    monkeypatch.setattr(mc, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(mc, "get_open_port", lambda: 6400)
    role = "kv_producer" if is_producer else "kv_consumer"
    config = SimpleNamespace(
        kv_transfer_config={"kv_role": role, **kv},
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_cache_block_size=4,
        decode_context_parallel_size=1,
        num_kvcache_blocks=num_kvcache_blocks,
    )
    return mc.MooncakeConnectorScheduler(config)


def p_params(transfer_id=TRANSFER, early=True):
    """What `api_server._early_handoff_params` makes of the router's leg
    (`early=False`: a router-chunked leg, which always keeps the gate)."""
    params = {
        "chunked_transfer": True,
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": transfer_id,
    }
    if early:
        params["pd_early_handoff"] = True
    return params


def d_params(transfer_id=TRANSFER):
    """What the router relay hands D from P's early answer."""
    return {
        "chunked_transfer": True,
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "transfer_id": transfer_id,
        "block_size": 4,
        "dcp_size": 1,
        "remote_host": "cpu",
        "remote_handshake_port": 6301,
        "remote_pp_size": 1,
        "tp_size": 1,
        "remote_tp_size": 1,
        "remote_dp_size": 1,
        "remote_dp_rank": 0,
    }


def _ack(p, seq, succeeded=True):
    """D's write request reached every P rank (the worker's report)."""
    p.process_pd_completions(
        KVConnectorOutput(
            connector_completions={
                mc.ConnectorCompletion("pd_admission_ready", seq.id, succeeded)
            }
        )
    )


def _allocate(p, seq, blocks):
    """What the scheduler does once `admission_ready` said yes."""
    from atom.model_engine.sequence import new_block_table

    seq.block_table = new_block_table(blocks)
    p.update_state_after_alloc(seq)
    p.note_scheduled_tokens({seq.id: seq}, [1])
    return p.build_connector_meta()


def _finish_prefill(p, seq, token=42):
    seq.prefill_completed = True
    seq.append_token(token)
    p.request_finished(seq)


def _prompt(pages, start=0):
    """A prompt of exactly `pages` 4-token pages (the last one partial)."""
    return list(range(start, start + 4 * pages - 2))


def _register(p, *seqs):
    """Register genuine legacy D-first reservations through admission."""
    for seq in seqs:
        seq.kv_transfer_params.pop("pd_early_handoff", None)
        assert not p.admission_ready(seq)


# ------------------------------------------------------------ admission rule


def test_flag_off_keeps_existing_config(monkeypatch, seq_factory):
    plain = make_scheduler_connector(monkeypatch, True, early=False)
    assert not plain.enable_chunked_transfer and not plain._speculative
    seq = seq_factory(list(range(10)), kv_transfer_params=p_params())
    with pytest.raises(ValueError, match="enable_chunked_transfer"):
        plain.admission_ready(seq)


def test_flag_enables_chunked_producer_but_not_consumer(monkeypatch):
    assert make_scheduler_connector(
        monkeypatch, True, early=True
    ).enable_chunked_transfer
    d = make_scheduler_connector(monkeypatch, False, early=True)
    assert not d.enable_chunked_transfer and not d._speculative


def test_early_request_on_an_idle_pool_allocates_before_d(monkeypatch, seq_factory):
    """Nothing else registered: P may allocate at once, so P's prefill overlaps
    the router->D->P hop. Asking registers nothing and answers nothing; the
    allocation registers its owned source internally; the first positive
    prefill commit answers it once."""
    p = make_scheduler_connector(monkeypatch, True, early=True)
    seq = seq_factory(list(range(10)), kv_transfer_params=p_params())
    for _ in range(3):  # The scheduler asks on every pass.
        assert p.admission_ready(seq)
    assert p._early_answer.sent == [] and not p._chunked_waiting
    assert p.build_connector_meta().chunked_admissions == {}
    meta = _allocate(p, seq, [0, 1, 2])
    assert p._early_answer.sent == [TRANSFER]
    assert meta.chunked_admissions == {seq.id: TRANSFER}
    assert p._spec_pins == {str(seq.id): 3}
    assert p.admission_ready(seq)  # holds its send claim: re-admitted
    assert p.build_connector_meta().chunked_admissions == {}
    assert p._early_answer.sent == [TRANSFER]


def test_answering_follows_the_request_to_its_end(monkeypatch, seq_factory):
    """The answered mark lives in the P/D connector and leaves with the
    request (finished or aborted)."""
    p = make_scheduler_connector(monkeypatch, True, early=True)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    _allocate(p, a, [0, 1, 2])
    assert p._answered == {a.id}
    _finish_prefill(p, a)
    assert not p._answered


def test_connector_channel_uses_configured_handshake_port(monkeypatch):
    """The connector derives its notification channel from its handshake port."""
    from atom.kv_transfer.disaggregation.mooncake.early_answer import (
        early_answer_address,
    )

    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    monkeypatch.setattr(mc, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(mc, "get_open_port", lambda: 6400)
    config = SimpleNamespace(
        kv_transfer_config={"kv_role": "kv_producer", "handshake_port": 31520},
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_cache_block_size=4,
        decode_context_parallel_size=1,
        num_kvcache_blocks=100,
    )
    conn = mc.MooncakeConnectorScheduler(config)
    assert conn._early_answer.address == early_answer_address(31520)
    assert conn._early_answer._socket is None  # opened on the first answer
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "0")
    assert mc.MooncakeConnectorScheduler(config)._early_answer is None


def test_early_answer_channel_round_trip(monkeypatch, tmp_path):
    """The real PUSH/PULL pair: an expected answer runs its callback once; an
    answer nobody expects (any more) is dropped."""
    import tempfile
    import threading

    from atom.kv_transfer.disaggregation.mooncake import early_answer

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    address = early_answer.early_answer_address(4242)
    assert address == f"ipc://{tmp_path}/atom-pd-early-answer-4242"
    listener = early_answer.EarlyAnswerListener(address)
    sender = early_answer.EarlyAnswerSender(address)
    got, done = [], threading.Event()
    listener.expect("t-1", lambda: (got.append("t-1"), done.set()))
    listener.expect("t-2", lambda: got.append("t-2"))
    listener.forget("t-2")
    sender.send("t-2")  # forgotten: dropped
    sender.send("t-0")  # never expected: dropped
    sender.send("t-1")
    assert done.wait(WAIT_S)
    sender.send("t-1")  # a repeat runs nothing
    time.sleep(0.1)
    assert got == ["t-1"]


def test_a_prompt_over_half_the_pool_still_skips_on_an_idle_pool(
    monkeypatch, seq_factory
):
    """The fixed 50% cap of #3773 sent this to the gate; the rule does not:
    with nothing else registered, a 5-page prompt fits a 6-page pool."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    big = seq_factory(_prompt(5), kv_transfer_params=p_params("early-big"))
    assert p.admission_ready(big)


def test_router_chunked_leg_keeps_the_gate(monkeypatch, seq_factory):
    """A router-chunked leg (no `pd_early_handoff`): D got the request at the
    same time as P and may reserve requests P has not registered yet, so the
    rule's premise does not hold and it waits for D."""
    p = make_scheduler_connector(monkeypatch, True, early=True)
    seq = seq_factory(list(range(10)), kv_transfer_params=p_params(early=False))
    assert not p.admission_ready(seq)
    _ack(p, seq)
    assert p.admission_ready(seq)


def test_obsolete_speculative_env_cannot_answer_a_queued_request(
    monkeypatch, seq_factory
):
    """The removed SPEC=0 knob cannot re-enable the arrival-time answer."""
    p = make_scheduler_connector(monkeypatch, True, early=True, speculative=False)
    seq = seq_factory(list(range(10)), kv_transfer_params=p_params())
    assert p.admission_ready(seq)
    assert not p._early_answer.sent and not p._chunked_waiting
    _allocate(p, seq, [0, 1, 2])
    assert p._early_answer.sent == [TRANSFER]
    assert p._pinned_pages == 3


def test_allocation_charges_pins_but_zero_work_does_not_answer(
    monkeypatch, seq_factory
):
    from atom.model_engine.sequence import new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=4)
    first = seq_factory(_prompt(3), kv_transfer_params=p_params("first"))
    next_request = seq_factory(_prompt(2), kv_transfer_params=p_params("next"))
    first.block_table = new_block_table([0, 1, 2])
    p.update_state_after_alloc(first)
    assert p._pinned_pages == 3 and not p._early_answer.sent
    assert not p.admission_ready(next_request)  # same-pass capacity is already charged
    p.note_scheduled_tokens({first.id: first}, [0])
    assert not p._early_answer.sent
    assert p._pending_chunked_admissions == {first.id: "first"}
    p.note_scheduled_tokens({first.id: first}, [1])
    p.note_scheduled_tokens({first.id: first}, [1])
    assert p._early_answer.sent == ["first"] and p._pinned_pages == 3


def test_lifecycle_without_early_handoff_touches_no_early_source_state(
    monkeypatch, seq_factory
):
    """Undo, finish, send and D's report reach no early-handoff record on a
    connector that keeps none (as `tests/test_pd_source_claim.py`'s stand-in)."""
    p = make_scheduler_connector(monkeypatch, True, early=False)
    p.enable_chunked_transfer = True
    del p._early_sources
    seq = seq_factory(list(range(10)), kv_transfer_params=p_params(early=False))
    p.admission_ready(seq)
    _ack(p, seq)
    assert p.admission_ready(seq)
    from atom.model_engine.sequence import new_block_table

    seq.block_table = new_block_table([0, 1, 2])
    p.update_state_after_alloc(seq)
    p.cancel_preadmission(seq)  # an undispatched allocation is undone
    _allocate(p, seq, [0, 1, 2])
    _ack(p, seq, succeeded=False)
    _finish_prefill(p, seq)
    p.send_finished(seq.id)
    assert p._early_answer is None


@pytest.mark.parametrize(
    "pool,a_ready,b_ready",
    [
        (6, False, False),  # 3 + 4 > 6 and 4 + 3 > 6: both wait for D
        (7, True, True),  # 3 + 4 <= 7
    ],
)
def test_room_is_kept_for_the_largest_other_registered_request(
    monkeypatch, seq_factory, pool, a_ready, b_ready
):
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=pool)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    b = seq_factory(_prompt(4, 100), kv_transfer_params=p_params("early-b"))
    _register(p, b)  # Legacy B is D-first; early A must leave room for it.
    assert p.admission_ready(a) is a_ready
    assert not p.admission_ready(b)  # Legacy request still waits for D.
    # D reached B: B no longer needs room kept by anybody else's rule.
    _ack(p, b)
    assert p.admission_ready(b)


def test_pins_count_until_d_reaches_p(monkeypatch, seq_factory):
    """A source allocated before D waits on D: it counts against the pool
    until D's report, then it is an ordinary allocation."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=7)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    b = seq_factory(_prompt(4, 100), kv_transfer_params=p_params("early-b"))
    c = seq_factory(_prompt(1, 200), kv_transfer_params=p_params("early-c"))
    _register(p, b)
    assert p.admission_ready(a)  # 0 + 3 + 4 <= 7
    _allocate(p, a, [0, 1, 2])
    assert p._spec_pins == {str(a.id): 3}
    assert not p.admission_ready(c)  # 3 pinned + 1 + room for B (4) > 7
    assert not p.admission_ready(b)  # 3 pinned + 4 + room for C (1) > 7
    _ack(p, a)  # D reached A: its source no longer waits on D.
    assert not p._spec_pins
    assert p.admission_ready(c)
    assert not p.admission_ready(b)
    _ack(p, b)
    assert p.admission_ready(b)


def test_allocated_and_aborted_requests_leave_the_waiting_set(monkeypatch, seq_factory):
    from atom.model_engine.sequence import SequenceStatus

    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=7)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    big = seq_factory(_prompt(5, 100), kv_transfer_params=p_params("early-big"))
    _register(p, big)
    assert not p.admission_ready(a)  # 3 + 5 > 7
    big.status = SequenceStatus.ABORTED
    big.leave_reason = "aborted"
    p.request_finished(big)  # leaves `_chunked_waiting`; its heap entry is stale
    assert p._largest_waiting_pages(a) == 0
    assert p.admission_ready(a)


def test_waiting_heap_stays_bounded(monkeypatch, seq_factory):
    p = make_scheduler_connector(monkeypatch, True, early=True)
    for i in range(300):
        s = seq_factory(_prompt(1, i * 10), kv_transfer_params=p_params(f"x{i}"))
        _register(p, s)
        _ack(p, s)
        _allocate(p, s, [0])
    assert len(p._waiting_pages) <= 2 * len(p._chunked_waiting) + 65


def test_speculation_needs_a_sized_pool(monkeypatch):
    with pytest.raises(ValueError, match="sized KV pool"):
        make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=-1)


def test_allocation_after_d_reached_p_takes_no_pin(monkeypatch, seq_factory):
    """D reached P first: the source never waits on D, so it is an ordinary
    allocation and keeps no room from later early requests."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    b = seq_factory(_prompt(3, 100), kv_transfer_params=p_params("early-b"))
    _register(p, a)
    _ack(p, a)
    assert p.admission_ready(a)
    _allocate(p, a, [0, 1, 2])
    assert not p._spec_pins
    assert p.admission_ready(b)  # 0 pinned + 3 <= 6


def test_reallocation_after_d_reached_p_takes_no_pin(monkeypatch, seq_factory):
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    assert p.admission_ready(a)
    _allocate(p, a, [0, 1, 2])
    assert p._spec_pins == {str(a.id): 3}
    _ack(p, a)
    assert not p._spec_pins
    assert p.admission_ready(a)  # It holds its send claim: re-admitted.
    _allocate(p, a, [0, 1, 2, 3])
    assert not p._spec_pins


@pytest.mark.parametrize("as_str", [False, True])
def test_send_finished_releases_the_pin(monkeypatch, seq_factory, as_str):
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    assert p.admission_ready(a)
    _allocate(p, a, [0, 1, 2])
    _finish_prefill(p, a)
    assert p._spec_pins == {str(a.id): 3} and p.should_defer_free(a)
    p.send_finished(str(a.id) if as_str else a.id)
    assert not p._spec_pins and not p.should_defer_free(a)


def test_aborted_early_request_releases_the_pin(monkeypatch, seq_factory):
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    assert p.admission_ready(a)
    _allocate(p, a, [0, 1, 2])
    a.leave_reason = "aborted"
    p.request_finished(a)
    assert not p._spec_pins
    assert p.build_connector_meta().reqs_to_save[a.id].prefill_aborted


def test_request_the_rule_refuses_waits_unanswered_without_a_clock(
    monkeypatch, seq_factory
):
    """No room before D (a registered request needs it): the request is not
    answered, so D holds nothing for it and no admission clock runs; it does
    not expire however long it waits, and goes once the room is back."""
    from atom.model_engine.sequence import SequenceStatus

    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=3)
    other = seq_factory(_prompt(3, 100), kv_transfer_params=p_params("early-o"))
    seq = seq_factory(_prompt(3), kv_transfer_params=p_params())
    clock = [100.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: clock[0])
    _register(p, other)
    p._chunked_waiting[other.id] = (other, float("inf"))  # only seq's clock matters
    assert not p.admission_ready(seq)  # 3 + room for the other (3) > 3
    clock[0] += 10 * p._chunked_admission_timeout_s
    assert not p.admission_ready(seq)
    p.build_connector_meta()  # the expiry sweep
    assert seq.status != SequenceStatus.ABORTED
    assert seq.id not in p._chunked_waiting and seq.id not in p._answered
    assert p._early_answer.sent == []
    _ack(p, other)  # D reached the other one; it allocates and leaves
    _allocate(p, other, [0, 1, 2])
    _ack(p, other)
    assert p.admission_ready(seq)  # nothing registered is left to keep room for


@pytest.mark.parametrize(
    "name,raw,expected",
    [
        ("ATOM_PD_EARLY_HANDOFF", None, True),
        ("ATOM_PD_EARLY_HANDOFF", "1", True),
        ("ATOM_PD_EARLY_HANDOFF", "0", False),
    ],
)
def test_env_defaults(monkeypatch, name, raw, expected):
    from atom.utils import envs

    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    assert getattr(envs, name) == expected


def test_removed_spec0_does_not_start_a_queued_schedulers_admission_clock(
    monkeypatch, seq_factory
):
    """Real Scheduler.add + idle metadata sweep, 301 seconds without a
    scheduling pass: the former SPEC=0 path must not answer or expire it."""
    from atom.model_engine.sequence import SequenceStatus

    clock = [100.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: clock[0])
    p = _p_scheduler(monkeypatch, num_blocks=6, speculative=False)
    seq = seq_factory(_prompt(3), kv_transfer_params=p_params())
    p.extend([seq])
    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert not p.kv_connector._early_answer.sent
    assert not p.kv_connector._chunked_waiting
    assert not p.kv_connector._pending_chunked_admissions
    clock[0] += 301
    p.kv_connector.build_connector_meta()
    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert not p.kv_connector._early_answer.sent
    assert not p.kv_connector._chunked_waiting


def test_registering_legacy_waiter_invalidates_unanswered_room(
    monkeypatch, seq_factory
):
    """A new D-first registration must invalidate already memoized room."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    first = seq_factory(_prompt(2), kv_transfer_params=p_params("first"))
    other = seq_factory(_prompt(4), kv_transfer_params=p_params("legacy", early=False))
    later = seq_factory(_prompt(3), kv_transfer_params=p_params("later"))
    assert p.admission_ready(first) and p._unanswered_page_room == 6
    assert not p.admission_ready(other)  # Real legacy D-first registration.
    assert not p.admission_ready(later)  # 3 > 6 - the registered 4 pages.


def test_real_scheduler_commit_dispatch_cannot_take_back_early_source(
    monkeypatch, seq_factory
):
    """Production's positive note immediately dispatches and clears undo."""
    p = _p_scheduler(monkeypatch, num_blocks=6)
    seq = seq_factory(_prompt(1), kv_transfer_params=p_params("committed"))
    p.extend([seq])
    batch, scheduled = p.schedule()
    connector = p.kv_connector
    assert seq.id in scheduled and batch.num_scheduled_tokens[0] > 0
    assert connector._early_answer.sent == ["committed"]
    assert not connector._producer_admission_undo
    before = (
        list(seq.block_table),
        connector._pinned_pages,
        set(connector._awaiting_send),
    )
    connector.cancel_preadmission(seq)
    assert before == (
        list(seq.block_table),
        connector._pinned_pages,
        set(connector._awaiting_send),
    )
    assert not connector._chunked_waiting and not connector._pending_early_answers


def test_blocks_changed_before_the_first_forward_are_named_again(
    monkeypatch, seq_factory
):
    """A tier load that fails moves the prompt into other blocks."""
    from atom.model_engine.sequence import new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=True)
    seq = seq_factory(_prompt(1), kv_transfer_params=p_params("moved"))
    seq.block_table = new_block_table([0])
    p.update_state_after_alloc(seq)
    assert p.build_connector_meta().reqs_to_save[seq.id].local_block_ids == [0]
    seq.block_table = new_block_table([3])
    p.note_scheduled_tokens({seq.id: seq}, [1])
    assert p.build_connector_meta().reqs_to_save[seq.id].local_block_ids == [3]


def test_every_moved_source_in_a_batch_is_named_again(monkeypatch, seq_factory):
    """With early handoff off, so no early answer keeps the batch being read."""
    from atom.model_engine.sequence import new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=False)
    p.enable_chunked_transfer = True
    seqs = [
        seq_factory(_prompt(1), kv_transfer_params=p_params(name, early=False))
        for name in ("kept", "moved", "moved-too")
    ]
    for block, seq in enumerate(seqs):
        seq.block_table = new_block_table([block])
        p.update_state_after_alloc(seq)
    assert set(p.build_connector_meta().reqs_to_save) == {seq.id for seq in seqs}
    for block, seq in enumerate(seqs[1:], start=3):
        seq.block_table = new_block_table([block])
    p.note_scheduled_tokens({seq.id: seq for seq in seqs}, [1] * len(seqs))
    again = p.build_connector_meta().reqs_to_save
    assert {i: save.local_block_ids for i, save in again.items()} == {
        seqs[1].id: [3],
        seqs[2].id: [4],
    }


def test_unchanged_blocks_are_not_named_again(monkeypatch, seq_factory):
    from atom.model_engine.sequence import new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=True)
    seq = seq_factory(_prompt(1), kv_transfer_params=p_params("same"))
    seq.block_table = new_block_table([0])
    p.update_state_after_alloc(seq)
    assert seq.id in p.build_connector_meta().reqs_to_save
    p.note_scheduled_tokens({seq.id: seq}, [1])
    assert seq.id not in p.build_connector_meta().reqs_to_save


@pytest.mark.parametrize("cleanup", ["answer", "cancel", "forget", "abort"])
def test_pending_notice_tracks_real_source_lifetime(monkeypatch, seq_factory, cleanup):
    from atom.model_engine.sequence import SequenceStatus, new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    seq = seq_factory(_prompt(1), kv_transfer_params=p_params("pending"))
    seq.block_table = new_block_table([0])
    p.update_state_after_alloc(seq)
    assert p._pending_early_answers == {seq.id: seq}
    if cleanup == "answer":
        p.note_scheduled_tokens({seq.id: seq}, [0])
        assert p._pending_early_answers == {seq.id: seq}
        p.note_scheduled_tokens({seq.id: seq}, [1])
    elif cleanup == "cancel":
        p.cancel_preadmission(seq)
    elif cleanup == "forget":
        p._forget_early_source(str(seq.id))
    else:
        seq.status = SequenceStatus.ABORTED
        seq.leave_reason = "aborted"
        p.request_finished(seq)
    assert not p._pending_early_answers
    # Only forgetting the early source keeps the blocks noted for the first
    # forward; every other way out drops them.
    assert (seq.id in p._source_tables) is (cleanup == "forget")


def test_pending_notice_does_not_answer_reused_id_without_its_allocation(
    monkeypatch, seq_factory
):
    from atom.model_engine.sequence import new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=True)
    old = seq_factory(_prompt(1), kv_transfer_params=p_params("old"))
    old.block_table = new_block_table([0])
    p.update_state_after_alloc(old)
    replacement = seq_factory(_prompt(1), kv_transfer_params=p_params("new"))
    replacement.id = old.id
    p.note_scheduled_tokens({replacement.id: replacement}, [1])
    assert not p._early_answer.sent
    p.cancel_preadmission(old)
    replacement.block_table = new_block_table([1])
    p.update_state_after_alloc(replacement)
    p.note_scheduled_tokens({old.id: old}, [1])
    assert not p._early_answer.sent
    save = p.build_connector_meta().reqs_to_save[replacement.id]
    assert (save.transfer_id, save.local_block_ids) == ("new", [1])
    replacement.block_table = new_block_table([2])
    p.note_scheduled_tokens({replacement.id: replacement}, [1])
    assert p._early_answer.sent == ["new"] and not p._pending_early_answers
    # The stale callback left the replacement's snapshot: its change is named.
    assert p.build_connector_meta().reqs_to_save[replacement.id].local_block_ids == [2]


@pytest.mark.parametrize("leaves", ["finishes", "is_taken_back"])
def test_a_leaving_sequence_keeps_the_blocks_another_named_under_its_id(
    monkeypatch, seq_factory, leaves
):
    from atom.model_engine.sequence import SequenceStatus, new_block_table

    p = make_scheduler_connector(monkeypatch, True, early=True)
    old = seq_factory(_prompt(1), kv_transfer_params=p_params("old"))
    replacement = seq_factory(_prompt(1), kv_transfer_params=p_params("new"))
    replacement.id = old.id
    old.block_table = new_block_table([0])
    p.update_state_after_alloc(old)
    replacement.block_table = new_block_table([1])
    p.update_state_after_alloc(replacement)
    if leaves == "finishes":
        old.status = SequenceStatus.ABORTED
        old.leave_reason = "aborted"
        p.request_finished(old)
    else:
        p.cancel_preadmission(old)
    p.build_connector_meta()
    replacement.block_table = new_block_table([2])
    p.note_scheduled_tokens({replacement.id: replacement}, [1])
    assert p.build_connector_meta().reqs_to_save[replacement.id].local_block_ids == [2]


def test_later_prefill_steps_do_not_iterate_the_batch(monkeypatch, seq_factory):
    p = make_scheduler_connector(monkeypatch, True, early=True)
    seq = seq_factory(_prompt(1), kv_transfer_params=p_params())
    _allocate(p, seq, [0])

    class UnreadBatch(dict):
        def values(self):
            raise AssertionError(
                "An already answered batch must take the empty fast path"
            )

    p.note_scheduled_tokens(UnreadBatch({seq.id: seq}), [1])


def test_unanswered_requests_share_room_until_resources_change(
    monkeypatch, seq_factory
):
    """A refused queue of arbitrary prompt sizes must not revisit the heap
    per entry; retiring the blocking registered request opens admission."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=4)
    other = seq_factory(_prompt(4), kv_transfer_params=p_params("early-other"))
    _register(p, other)
    seqs = [
        seq_factory(_prompt(n), kv_transfer_params=p_params(f"early-{n}"))
        for n in (1, 2, 3)
    ]
    assert not p.admission_ready(seqs[0])
    largest = p._largest_waiting_pages
    calls = []

    def observed_largest(exclude=None):
        calls.append(exclude)
        return largest(exclude)

    monkeypatch.setattr(p, "_largest_waiting_pages", observed_largest)
    for _ in range(4):
        assert all(not p.admission_ready(s) for s in seqs)
    assert not calls  # all use the already computed shared reservation
    other.leave_reason = "aborted"
    p.request_finished(other)
    assert all(p.admission_ready(s) for s in seqs)
    assert len(calls) == 1


def test_reused_request_id_cannot_keep_a_stale_larger_heap_reservation(
    monkeypatch, seq_factory
):
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=3)
    old = seq_factory(_prompt(3), kv_transfer_params=p_params("early-old"))
    _register(p, old)
    candidate = seq_factory(_prompt(2), kv_transfer_params=p_params("candidate"))
    assert not p.admission_ready(candidate)
    old.leave_reason = "aborted"
    p.request_finished(old)
    replacement = seq_factory(_prompt(1), kv_transfer_params=p_params("replacement"))
    replacement.id = old.id
    replacement.has_per_req_cache = True
    _register(p, replacement)
    _register(p, replacement)  # refresh does not double-charge a state slot
    assert p._waiting_stateful == 1
    assert p.admission_ready(candidate)  # 1 + 2 pages fits, old 3-page entry is stale
    replacement.leave_reason = "aborted"
    p.request_finished(replacement)
    assert p._waiting_stateful == 0


# ------------------------------------------- real P and D schedulers and workers


def _p_scheduler(monkeypatch, num_blocks=6, speculative=None):
    from conftest import MockConfig

    from atom.model_engine.scheduler import Scheduler

    p = Scheduler(MockConfig(num_kvcache_blocks=num_blocks, max_num_batched_tokens=4))
    p.kv_connector = make_scheduler_connector(
        monkeypatch,
        True,
        early=True,
        speculative=speculative,
        num_kvcache_blocks=num_blocks,
    )
    p.kv_connector.bind_block_manager(p.block_manager)  # as `Scheduler` does
    return p


def _d_scheduler(monkeypatch, num_blocks=6):
    from conftest import MockConfig

    from atom.model_engine.scheduler import Scheduler

    d = Scheduler(MockConfig(num_kvcache_blocks=num_blocks, max_num_batched_tokens=4))
    d.kv_connector = make_scheduler_connector(monkeypatch, False, early=True)
    return d


def _wire(pw, dw, results=None):
    import msgpack

    def receive(_addr, message):
        assert message[0] == mc.MSG_WRITE_REQUEST
        dispatch(pw, msgpack.loads(message[1]))

    def complete(data, success, started_writes=None):
        if results is None:
            assert success
        else:
            results.append((data["transfer_id"], success))
        dw._record_write_done(
            data["request_id"],
            0,
            0,
            data["write_nonce"],
            success=success,
            handoff=data.get("prefill_handoff"),
            # As the real one outside a transfer: it may have written.
            started_writes=True if started_writes is None else started_writes,
        )

    dw._send_on_socket.side_effect = receive
    pw._notify_transfer_result.side_effect = complete
    pw._ack_write_request = MagicMock(
        side_effect=lambda data: dw._record_write_ack(
            {
                "request_id": data["request_id"],
                "write_nonce": data["write_nonce"],
                "pp_rank": 0,
                "tp_rank": 0,
                "write_window_s": mc._write_window_s(),
            }
        )
    )


def _pair(seq_factory, name, prompt):
    from atom.sampling_params import SamplingParams

    ps = seq_factory(
        prompt,
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params=p_params(name),
    )
    ds = seq_factory(
        prompt,
        sampling_params=SamplingParams(max_tokens=2),
        kv_transfer_params=d_params(name),
    )
    return ps, ds


def _drive(p, d, pw, dw, monkeypatch, done, watch=None):
    """Step D and P alternately until `done()`; returns (finished on D, the
    order P started requests in)."""
    from atom.model_engine.scheduler import ScheduledBatchOutput

    finished, started = [], []
    pool = ThreadPoolExecutor(1)
    pw._send_executor = pool
    deadline = time.monotonic() + WAIT_S
    try:
        while not done(finished):
            assert time.monotonic() < deadline, f"D finished only {finished}"
            time.sleep(0.01)  # let the send thread write what was published
            d._update_from_kv_xfer_finished(dw.get_finished())
            out = d.schedule()
            if out is not None:
                batch, seqs = out
                dw.start_load_kv(batch.connector_meta_output)
                if seqs:
                    ids = list(seqs)
                    finished += d.postprocess(
                        list(seqs.values()),
                        ScheduledBatchOutput(ids, [(43,)] * len(ids), None, None, None),
                        batch=batch,
                    )
            if dw._write_queue:
                post_write_requests(dw, monkeypatch)
            p._update_from_kv_xfer_finished(pw.get_finished())
            if watch is not None:
                watch()
            out = p.schedule()
            if out is None:
                # The engine's idle drain still ships the connector's meta.
                pw.start_load_kv(p.kv_connector.build_connector_meta())
                continue
            batch, seqs = out
            pw.start_load_kv(batch.connector_meta_output)
            for sid, seq in seqs.items():
                if sid not in started:
                    started.append(sid)
                state = pw._chunked_prefills[seq.kv_transfer_params["transfer_id"]]
                publish(state, int(batch.context_lens[0]))
                pw._dispatch_ready_chunked_requests()
                p.postprocess(
                    [seq],
                    ScheduledBatchOutput([sid], [(42,)], None, None, None),
                    batch=batch,
                )
                pw.start_load_kv(p.kv_connector.build_connector_meta())
    finally:
        pool.shutdown(wait=True)
    return finished, started


@pytest.mark.parametrize("forwards_before_d", [1, 3])
def test_p_prefills_before_d_arrives_and_d_receives_every_page(
    monkeypatch, seq_factory, forwards_before_d
):
    """An idle P allocates and prefills at once (3 = the whole prefill, the
    handoff included, is done before D arrives). D's reader starts from block
    0: every page lands byte-identical, D gets the first token, and P frees its
    source only once D's reader finished."""
    import ctypes

    from atom.model_engine.scheduler import ScheduledBatchOutput

    p = _p_scheduler(monkeypatch)
    d = _d_scheduler(monkeypatch)
    ps, ds = _pair(seq_factory, TRANSFER, list(range(10)))
    pw, _, src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    _wire(pw, dw)
    p.extend([ps])

    def p_forward(forward):
        batch, seqs = p.schedule()
        assert list(seqs) == [ps.id]
        assert batch.context_lens.tolist() == [min(4 * (forward + 1), 10)]
        pw.start_load_kv(batch.connector_meta_output)
        publish(pw._chunked_prefills[TRANSFER], int(batch.context_lens[0]))
        pw._dispatch_ready_chunked_requests()
        p.postprocess(
            list(seqs.values()),
            ScheduledBatchOutput([ps.id], [(42,)], None, None, None),
            batch=batch,
        )
        pw.start_load_kv(p.kv_connector.build_connector_meta())

    pool = ThreadPoolExecutor(1)
    pw._send_executor = pool
    try:
        for forward in range(forwards_before_d):
            p_forward(forward)
            assert ps.block_table and not p._is_preemptable(ps)
            assert pw.transfer_engine.writes.empty()
        assert p.kv_connector._spec_pins == {str(ps.id): 3}
        d.extend([ds])
        batch, seqs = d.schedule()
        assert not seqs and len(ds.block_table) == 3
        dw.start_load_kv(batch.connector_meta_output)
        post_write_requests(dw, monkeypatch)
        p._update_from_kv_xfer_finished(pw.get_finished())
        for forward in range(forwards_before_d, 3):
            p_forward(forward)
        pool.shutdown(wait=True)
    finally:
        pool.shutdown(wait=True)
    pw._send_executor = SimpleNamespace(submit=lambda fn, *a, **kw: fn(*a, **kw))
    p._update_from_kv_xfer_finished(pw.get_finished())
    assert not ps.block_table and not p.deferred_free_blocks
    assert not p.kv_connector._chunked_waiting and not p.kv_connector._spec_pins
    d._update_from_kv_xfer_finished(dw.get_finished())
    batch, seqs = d.schedule()
    assert list(seqs) == [ds.id]
    assert ds.kv_transfer_params["first_token_id"] == 42
    sent = []
    while not pw.transfer_engine.writes.empty():
        sources, dsts, sizes = pw.transfer_engine.writes.get_nowait()
        sent += list(zip(sources, dsts, sizes, strict=True))
    base_src, base_dst = ctypes.addressof(src), ctypes.addressof(destinations[0])
    assert sum(size for _, _, size in sent) == 12
    for s, t, size in sent:
        assert bytes(src[s - base_src : s - base_src + size]) == bytes(
            destinations[0][t - base_dst : t - base_dst + size]
        )


def test_after_a_failed_tier_load_d_gets_the_blocks_p_computed_into(
    monkeypatch, seq_factory
):
    """`multi`, Mooncake P/D beside a state tier. P names its blocks to its worker
    while they stand on an HBM prefix and the request waits for that prefix's state.
    The load fails, the scheduler disowns the prefix and computes the prompt into
    other blocks. D receives those and finishes its decode."""
    from test_multi_connector import FakeSchedSub
    from test_state_checkpoint import PAGED_COPY_RUNTIME, boundary_hash, ckpt_config

    from atom.kv_transfer.disaggregation.multi import multi_connector as multi
    from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
    from atom.model_engine.sequence import SequenceStatus
    from atom.model_engine.state_offload import StateOffloadIndex

    tier = FakeSchedSub(is_offload=True, offload_methods=True)  # carries no bytes
    tier.admission_ready = lambda seq: True
    tier.process_pd_completions = lambda output: output
    tier.take_state_load_survived = set
    tier.take_state_touch_verdicts = dict
    tier.save_abandon_timeout_s = float
    mooncake = make_scheduler_connector(monkeypatch, True, early=True)
    monkeypatch.setattr(
        multi, "_build_subconnectors", lambda config, role: [mooncake, tier]
    )
    # 12 blocks: what the fake workers' 48-byte buffers hold.
    p = Scheduler(ckpt_config(num_kvcache_blocks=12), state_runtime=PAGED_COPY_RUNTIME)
    p.kv_connector = multi.MultiConnectorScheduler(SimpleNamespace())
    p.kv_connector.bind_block_manager(p.block_manager)  # as `Scheduler` does

    # An earlier request still holds this prefix's KV; its state is in the tier only.
    bm = p.block_manager
    first = seq_factory(list(range(10)), has_per_req_cache=True)
    assert bm.allocate(first, bm.can_allocate(first))
    bm.hash_blocks(first, bm.checkpoint_limit(first))
    prefix = boundary_hash(bm, first)
    bm.take_state_maintenance_ops()
    bm.complete_previous_state_batch()
    bm.paged_state_checkpoints.unindex(prefix)
    bm.state_offload = StateOffloadIndex()
    bm.state_offload.note_stored(prefix)
    bm.paged_state_checkpoints.attach_offload(bm.state_offload)

    d = _d_scheduler(monkeypatch)
    ps, ds = _pair(seq_factory, TRANSFER, list(range(10)))
    ps.has_per_req_cache = True
    pw, _, src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    _wire(pw, dw)
    p.extend([ps])

    batch, seqs = p.schedule()
    assert not seqs and ps.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert tier.state_loads == [(ps.id, prefix, ps.state_slot)]
    pw.start_load_kv(batch.connector_meta_output.metas[0])  # as `MultiConnector`
    named = list(ps.block_table)
    assert named[:2] == list(first.block_table[:2])  # on the HBM prefix
    assert pw._chunked_prefills[TRANSFER].block_ids == tuple(named)
    assert not mooncake._early_answer.sent

    p._update_from_kv_xfer_finished(KVConnectorOutput(failed_loading={ps.id}))
    for end in (8, 10):  # the forward is cut at the state checkpoint
        batch, seqs = p.schedule()
        assert list(seqs) == [ps.id] and batch.context_lens.tolist() == [end]
        pw.start_load_kv(batch.connector_meta_output.metas[0])
        publish(pw._chunked_prefills[TRANSFER], end)
        p.postprocess(
            list(seqs.values()),
            ScheduledBatchOutput([ps.id], [(42,)], None, None, None),
            batch=batch,
        )
        pw.start_load_kv(p.kv_connector.build_connector_meta().metas[0])
    computed = list(ps.block_table)
    # Disowned in place: the claimed prefix moved, the private tail stayed.
    assert not set(computed[:2]) & set(first.block_table) and computed[2] == named[2]

    assert mooncake._early_answer.sent == [TRANSFER]  # only now does D hear of it
    d.extend([ds])
    batch, seqs = d.schedule()
    assert not seqs
    pages = list(ds.block_table)
    dw.start_load_kv(batch.connector_meta_output)
    post_write_requests(dw, monkeypatch)  # D's write request: P's worker sends
    p._update_from_kv_xfer_finished(pw.get_finished())
    assert not ps.block_table  # P's source is released
    d._update_from_kv_xfer_finished(dw.get_finished())
    batch, seqs = d.schedule()
    assert list(seqs) == [ds.id]
    finished = d.postprocess(
        list(seqs.values()),
        ScheduledBatchOutput([ds.id], [(43,)], None, None, None),
        batch=batch,
    )
    assert finished == [ds] and list(ds.token_ids[-2:]) == [42, 43]
    for block, page in zip(computed, pages, strict=True):
        got = bytes(destinations[0][4 * page : 4 * page + 4])
        assert got == bytes(src[4 * block : 4 * block + 4])


def _relay(p, d, pairs, reverse=False, log=None):
    """The router: each answer P sent since the last call reaches D (D admits
    those that arrive together in reverse with `reverse`). D learns of a
    request in no other way. `log` gets (transfer, P's pins) per answer."""
    d_of = {ps.kv_transfer_params["transfer_id"]: ds for ps, ds in pairs}

    def relay():
        sent = p.kv_connector._early_answer.take()
        if log is not None:
            log.extend((t, dict(p.kv_connector._spec_pins)) for t in sent)
        d.extend([d_of[t] for t in (reversed(sent) if reverse else sent)])

    return relay


@pytest.mark.parametrize("byte_limit", [False, True])
def test_one_prompt_of_room_answers_one_request_at_a_time(
    monkeypatch, seq_factory, byte_limit
):
    """Copilot's / valar-cop's opposite-order cycle needed D to hold B while
    P pinned A. Room for one prompt per side: P allocates A and answers it;
    B stays unanswered (so D cannot reserve it) until D reached A and A's pin
    dropped. Both finish, nothing is cancelled, both pools end whole."""
    from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController

    p = _p_scheduler(monkeypatch, num_blocks=3)
    d_blocks = 6 if byte_limit else 3
    d = _d_scheduler(monkeypatch, num_blocks=d_blocks)
    if byte_limit:
        d.pd_admission = PdAdmissionController(12, 4, d.kv_connector, d.block_manager)
    pa, da = _pair(seq_factory, "early-a", list(range(10)))
    pb, db = _pair(seq_factory, "early-b", list(range(10)))
    p.extend([pa, pb])
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    _wire(pw, dw)
    log = []
    finished, started = _drive(
        p,
        d,
        pw,
        dw,
        monkeypatch,
        lambda f: len(f) == 2,
        watch=_relay(p, d, [(pa, da), (pb, db)], log=log),
    )
    assert [t for t, _ in log] == ["early-a", "early-b"]
    assert str(pa.id) not in log[1][1], "B was answered while A still waited on D"
    assert started == [pa.id, pb.id]
    assert [s.id for s in finished] == [da.id, db.id]
    assert pw._notify_transfer_result.call_count == 2  # `_wire` asserts success
    assert p.block_manager.kv.num_free == 3
    assert d.block_manager.kv.num_free == d_blocks
    assert not p.deferred_free_blocks and not d.deferred_free_blocks


def test_unequal_prompts_progress_without_an_abort(monkeypatch, seq_factory):
    """Copilot's unequal case, which #3773's 50% cap could only end in a
    60 s stall and an abort: P has 6 pages, D 4; A takes 3, B 4. 3 + 4 > 6,
    so B is answered only once A no longer waits on D; both finish."""
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.05)
    p = _p_scheduler(monkeypatch, num_blocks=6)
    d = _d_scheduler(monkeypatch, num_blocks=4)
    pa, da = _pair(seq_factory, "early-a", _prompt(3))
    pb, db = _pair(seq_factory, "early-b", _prompt(4, 100))
    p.extend([pa, pb])
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    results = []
    _wire(pw, dw, results)
    log = []
    finished, started = _drive(
        p,
        d,
        pw,
        dw,
        monkeypatch,
        lambda f: len(f) == 2,
        watch=_relay(p, d, [(pa, da), (pb, db)], log=log),
    )
    assert [t for t, _ in log] == ["early-a", "early-b"]
    assert str(pa.id) not in log[1][1]
    assert started == [pa.id, pb.id]
    assert [s.id for s in finished] == [da.id, db.id]
    assert sorted(results) == [("early-a", True), ("early-b", True)]
    assert p.block_manager.kv.num_free == 6 and d.block_manager.kv.num_free == 4
    assert not p.kv_connector._spec_pins


def test_late_larger_request_is_answered_only_when_p_allocates_it(
    monkeypatch, seq_factory
):
    """What used to be the rule's remaining gap. A (3 pages) is pinned before
    D; only then does B (4 pages) reach P. At dispatch-time answers D could
    reserve B ahead of A while P had no room for B, until the lookup timeout
    aborted A. Now B is not answered while it cannot allocate, so D never
    holds it early: A completes, then B, nothing is aborted."""
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.05)
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    p = _p_scheduler(monkeypatch, num_blocks=6)
    d = _d_scheduler(monkeypatch, num_blocks=4)
    pa, da = _pair(seq_factory, "early-a", _prompt(3))
    pb, db = _pair(seq_factory, "early-b", _prompt(4, 100))
    p.extend([pa])
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    results = []
    _wire(pw, dw, results)
    log = []
    relay = _relay(p, d, [(pa, da), (pb, db)], reverse=True, log=log)
    arrived = []

    def b_arrives_after_a_is_pinned():
        if not arrived and str(pa.id) in p.kv_connector._spec_pins:
            arrived.append(True)
            p.extend([pb])
        relay()

    finished, started = _drive(
        p,
        d,
        pw,
        dw,
        monkeypatch,
        lambda f: len(f) == 2,
        watch=b_arrives_after_a_is_pinned,
    )
    assert arrived and [t for t, _ in log] == ["early-a", "early-b"]
    assert str(pa.id) not in log[1][1]
    assert started == [pa.id, pb.id]
    assert {s.id for s in finished} == {da.id, db.id}
    assert da.leave_reason != "aborted" and db.leave_reason != "aborted"
    assert sorted(results) == [("early-a", True), ("early-b", True)]
    assert p.block_manager.kv.num_free == 6 and d.block_manager.kv.num_free == 4
    assert not p.kv_connector._spec_pins


@pytest.mark.parametrize("pool", [3, 6])
def test_legacy_router_chunked_requests_follow_d_without_deadlock(
    monkeypatch, seq_factory, pool
):
    """Concurrent router-chunked mode already sent both legs; P waits for D
    without answering the early-handoff channel, and follows D's order."""
    p = _p_scheduler(monkeypatch, num_blocks=pool)
    d = _d_scheduler(monkeypatch, num_blocks=3)
    pa, da = _pair(seq_factory, "early-a", list(range(10)))
    pb, db = _pair(seq_factory, "early-b", list(range(10)))
    pa.kv_transfer_params.pop("pd_early_handoff")
    pb.kv_transfer_params.pop("pd_early_handoff")
    p.extend([pa, pb])
    assert not p.kv_connector._early_answer.sent
    d.extend([db, da])
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    _wire(pw, dw)
    finished, started = _drive(
        p,
        d,
        pw,
        dw,
        monkeypatch,
        lambda f: len(f) == 2,
    )
    assert started == [pb.id, pa.id]
    assert {s.id for s in finished} == {da.id, db.id}
    assert p.block_manager.kv.num_free == pool and d.block_manager.kv.num_free == 3
    assert not p.deferred_free_blocks and not d.deferred_free_blocks


def test_legacy_router_chunked_gate_can_idle_without_a_scheduling_pass(
    monkeypatch, seq_factory
):
    """Concurrent mode already sent D its leg; P's idle gate registers the
    transfer on arrival without emitting an early answer."""
    p = _p_scheduler(monkeypatch)
    seq = seq_factory(list(range(10)), kv_transfer_params=p_params(early=False))
    p.extend([seq])
    assert not p.kv_connector._early_answer.sent
    assert not p.has_forward_work()  # blocked at the gate: the rank idles
    _ack(p.kv_connector, seq)  # D reached P
    assert p.has_forward_work()
    assert not p.kv_connector._early_answer.sent


def test_queued_requests_are_neither_answered_nor_timed(monkeypatch, seq_factory):
    """The c1024 cold-start failure, on one rank: many early requests queue
    behind P's own prefill. Only what P schedules is answered (and so
    registered with the worker and timed); the queue makes D reserve nothing
    and starts no clock, so however long it waits nothing expires. Each
    request is answered exactly when P first allocates it."""
    from atom.model_engine.scheduler import ScheduledBatchOutput
    from atom.model_engine.sequence import SequenceStatus
    from atom.sampling_params import SamplingParams

    clock = [100.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: clock[0])
    p = _p_scheduler(monkeypatch, num_blocks=200)
    conn = p.kv_connector
    seqs = [
        seq_factory(
            _prompt(3, 100 * i),
            sampling_params=SamplingParams(max_tokens=1),
            kv_transfer_params=p_params(f"early-{i}"),
        )
        for i in range(24)
    ]
    p.extend(seqs)  # dispatched to this rank: nothing answered yet
    assert conn._early_answer.sent == [] and not conn._chunked_waiting
    assert not conn._pending_chunked_admissions
    allocated = []
    for _ in range(12):
        out = p.schedule()
        batch, scheduled = out
        meta = batch.connector_meta_output
        for seq in scheduled.values():
            if seq.id not in allocated:
                allocated.append(seq.id)
        answered = set(conn._early_answer.sent)
        sent = [s.id for s in seqs if s.kv_transfer_params["transfer_id"] in answered]
        assert sent == allocated, "answered exactly the requests P allocated"
        assert set(meta.chunked_admissions) <= set(allocated)
        assert not conn._chunked_waiting  # nobody waits on D unallocated
        clock[0] += conn._chunked_admission_timeout_s  # a long queue wait
        p.postprocess(
            list(scheduled.values()),
            ScheduledBatchOutput(
                list(scheduled), [(42,)] * len(scheduled), None, None, None
            ),
            batch=batch,
        )
    queued = [s for s in seqs if s.id not in allocated]
    assert len(allocated) < len(seqs) and queued
    assert all(s.status == SequenceStatus.WAITING for s in queued)
    assert all(s.id not in conn._answered for s in queued)


def test_d_never_arrives_for_a_finished_source(monkeypatch, seq_factory):
    """P prefilled an early request before D; D never comes (router or D died
    after the early answer). P keeps the pin and send claim until the worker's
    lookup timeout reports the source safe; then the pool is whole again."""
    from atom.model_engine.scheduler import ScheduledBatchOutput
    from atom.sampling_params import SamplingParams

    p = _p_scheduler(monkeypatch, num_blocks=6)
    a = seq_factory(
        _prompt(3),
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params=p_params("early-a"),
    )
    p.extend([a])
    for _ in range(3):
        batch, seqs = p.schedule()
        assert list(seqs) == [a.id]
        p.postprocess(
            list(seqs.values()),
            ScheduledBatchOutput([a.id], [(42,)], None, None, None),
            batch=batch,
        )
    handoff = p.kv_connector.build_connector_meta().reqs_to_save[a.id]
    assert not handoff.prefill_aborted
    assert p.kv_connector._spec_pins == {str(a.id): 3}
    assert a.id in p.deferred_free_blocks
    p._update_from_kv_xfer_finished(
        KVConnectorOutput(
            connector_completions={mc.ConnectorCompletion("pd_source_safe", a.id, True)}
        )
    )
    assert not p.kv_connector._spec_pins
    assert not p.deferred_free_blocks and p.block_manager.kv.num_free == 6


def test_late_write_request_before_p_allocation_is_not_expired(monkeypatch):
    """D can reach P's listener while P still queues the request (gated
    early request). Registration keeps it from being retired as an orphan."""
    from atom.kv_transfer.disaggregation.types import ConnectorMetadata

    pw, request, _, _ = idle_producer()
    request["transfer_id"] = TRANSFER
    meta = ConnectorMetadata()
    meta.chunked_admissions = {7: TRANSFER}
    pw.start_load_kv(meta)
    with pw._completed_prefills_lock:
        pw._pending_chunked_requests.append(
            (request, mc.time.monotonic() - mc.PREFILL_LOOKUP_TIMEOUT - 1)
        )
    pw._dispatch_ready_chunked_requests()
    assert pw._pending_chunked_requests, "a registered transfer must keep waiting"
    pw._notify_transfer_result.assert_not_called()


# ------------------------------- a retired transfer releases its early source


def test_worker_reports_a_retired_transfers_source_safe():
    """A save for a transfer the worker already retired creates no source
    (no reader can acquire it), so the worker reports the send claim safe;
    `continue`-ing silently left the finished request's blocks and state slot
    deferred forever (c2048 hang)."""
    from atom.kv_transfer.disaggregation.types import ConnectorMetadata

    pw, _, _, _ = idle_producer()
    with pw._completed_prefills_lock:
        pw._retire_chunked_transfer(TRANSFER)
    meta = ConnectorMetadata()
    meta.add_new_req_to_save(
        7,
        [0, 1, 2],
        {"transfer_id": TRANSFER, "chunked_transfer": True, "num_prompt_tokens": 10},
    )
    pw.start_load_kv(meta)
    assert TRANSFER not in pw._chunked_prefills
    out = pw.get_finished()
    assert mc.ConnectorCompletion("pd_source_safe", 7, True) in (
        out.connector_completions
    )


def test_flag_off_router_chunked_retired_transfer_releases_only_its_own_claim(
    monkeypatch, seq_factory
):
    """Main's router-chunked mode, ATOM_PD_EARLY_HANDOFF=0. There P
    allocates only after D reached it, so a save can meet a retired transfer
    only as the cancellation of a request that never got a source: D's write
    request expired as an orphan (P stuck in a long step), P's registration is
    then refused, and the aborted request's cancellation reaches the worker.
    The worker now reports that save safe once; the scheduler finds no claim
    and no deferred blocks, so nothing else changes. A repeat is not reported
    again. (A late handoff for a transfer that already reported safe stays
    silent: `test_late_metadata_cannot_resurrect_retired_source`.)"""
    from conftest import MockConfig
    from test_pd_chunked_transfer import pd_sequence, scheduler_connector

    from atom.model_engine.scheduler import Scheduler
    from atom.model_engine.sequence import SequenceStatus

    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "0")
    p = Scheduler(MockConfig())
    p.kv_connector = conn = scheduler_connector(monkeypatch, True)
    assert conn.enable_chunked_transfer and not conn._speculative
    free = p.block_manager.kv.num_free
    pw, request, _src, _dst = idle_producer()
    with pw._completed_prefills_lock:
        pw._pending_chunked_requests.append(
            (request, mc.time.monotonic() - mc.PREFILL_LOOKUP_TIMEOUT - 1)
        )
    pw._dispatch_ready_chunked_requests()
    pw._notify_transfer_result.assert_called_once_with(
        request, success=False, started_writes=False
    )
    assert dict(pw._retired_chunked_transfers) == {"xfer-a": False}

    seq = pd_sequence(seq_factory)  # transfer "xfer-a", as D's write request
    p.add(seq)
    pw.start_load_kv(conn.build_connector_meta())
    p._update_from_kv_xfer_finished(pw.get_finished())
    assert seq.status == SequenceStatus.ABORTED  # a retired ID authorizes nothing
    batch, scheduled = p.schedule()
    assert not scheduled and not seq.block_table
    cancel = batch.connector_meta_output
    assert cancel.reqs_to_save[seq.id].prefill_aborted
    pw.start_load_kv(cancel)
    out = pw.get_finished()
    assert out.connector_completions == {
        mc.ConnectorCompletion("pd_source_safe", seq.id, True)
    }
    p._update_from_kv_xfer_finished(out)
    assert not conn._awaiting_send and not conn._chunked_waiting
    assert not p.deferred_free_blocks and p.block_manager.kv.num_free == free
    assert not pw._chunked_prefills and not pw._chunked_local_ids
    assert dict(pw._retired_chunked_transfers) == {"xfer-a": True}
    pw.start_load_kv(cancel)  # a repeated cancellation reports nothing more
    assert not pw.get_finished().connector_completions


def test_failed_report_for_an_allocated_early_source_aborts_it(
    monkeypatch, seq_factory
):
    """`pd_admission_ready(False)` for a source allocated before D (not in
    `_chunked_waiting` any more) used to be ignored, so P prefilled for
    nobody. Now it is marked aborted, as a waiting request refused by the
    same report is (and as `Scheduler.abort_request` marks a running one)."""
    from atom.model_engine.sequence import SequenceStatus

    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    b = seq_factory(_prompt(1, 100), kv_transfer_params=p_params("early-b"))
    for s in (a, b):
        assert p.admission_ready(s)
        _allocate(p, s, [0, 1, 2] if s is a else [3])
        s.status = SequenceStatus.RUNNING
    assert set(p._early_sources) == {str(a.id), str(b.id)}
    _ack(p, a, succeeded=False)
    _ack(p, b)  # D reached B: not aborted, no longer tracked
    assert a.status == SequenceStatus.ABORTED
    assert b.status == SequenceStatus.RUNNING
    # Recorded for the scheduler: one still waiting on a load leaves the queue
    # at the next tick's start. The record is taken once.
    assert p.take_aborted_waiting() == [a] and p.take_aborted_waiting() == []
    _ack(p, a, succeeded=False)  # a repeated report changes nothing more
    assert not p._early_sources and not p._spec_pins


def _p_scheduler_with_state_slots(monkeypatch, num_blocks, state_slots):
    from conftest import MockConfig

    from atom.model_engine.kv_block import STATE_SLOT_CLASS
    from atom.model_engine.scheduler import Scheduler

    p = Scheduler(
        MockConfig(
            num_kvcache_blocks=num_blocks,
            max_num_batched_tokens=4,
            pool_entries={STATE_SLOT_CLASS: state_slots},
        )
    )
    p.kv_connector = make_scheduler_connector(
        monkeypatch, True, early=True, num_kvcache_blocks=num_blocks
    )
    p.kv_connector.bind_block_manager(p.block_manager)  # as `Scheduler` does
    return p


@pytest.mark.parametrize("per_req_state", [False, True])
def test_p_stall_past_the_lookup_timeout_releases_the_early_source(
    monkeypatch, seq_factory, per_req_state
):
    """The c2048 P0 wedge, end to end. P allocates an early source before D
    (idle pool), then that step stalls past PREFILL_LOOKUP_TIMEOUT before its
    metadata (the registration and the save) reaches the worker. D's write
    request queues meanwhile; out of the stall, `get_finished` runs before
    the metadata and retires it as an orphan, telling D it failed. The
    registration and the save then arrive for a retired transfer.

    P must stop the prefill, and the source -- its blocks and its state slot
    -- must come back (before the fix: `released 0 of N`, `state: 128/128`
    and Running 0 for good). D must abort the receive and free its pages."""
    from atom.model_engine.scheduler import ScheduledBatchOutput
    from atom.model_engine.sequence import SequenceStatus
    from atom.sampling_params import SamplingParams

    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 0.05)
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    p = _p_scheduler_with_state_slots(monkeypatch, 6, 1 if per_req_state else 0)
    d = _d_scheduler(monkeypatch)
    ps = seq_factory(
        _prompt(3),
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params=p_params(TRANSFER),
        has_per_req_cache=per_req_state,
    )
    _, ds = _pair(seq_factory, TRANSFER, _prompt(3))
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    results = []
    _wire(pw, dw, results)
    p_free, d_free = p.block_manager.kv.num_free, d.block_manager.kv.num_free

    p.extend([ps])
    batch, seqs = p.schedule()
    assert list(seqs) == [ps.id] and str(ps.id) in p.kv_connector._spec_pins
    if per_req_state:
        assert ps.state_slot >= 0 and not p.block_manager.state.has_free(1)
    stalled_meta = batch.connector_meta_output  # this step stalls
    # D got P's early answer and reaches P's listener during the stall.
    d.extend([ds])
    d_batch, _ = d.schedule()
    dw.start_load_kv(d_batch.connector_meta_output)
    post_write_requests(dw, monkeypatch)
    assert pw._pending_chunked_requests
    time.sleep(0.1)  # the stall outlasts the (shortened) lookup timeout
    # Out of the stall: get_finished runs before the step's metadata.
    p._update_from_kv_xfer_finished(pw.get_finished())
    assert results == [(TRANSFER, False)]  # retired as an orphan, D told
    pw.start_load_kv(stalled_meta)  # registration + save of a retired transfer
    p._update_from_kv_xfer_finished(pw.get_finished())
    assert ps.status == SequenceStatus.ABORTED, "P must not prefill for nobody"
    # The stalled forward returns; the aborted request leaves.
    p.postprocess(
        [ps], ScheduledBatchOutput([ps.id], [(42,)], None, None, None), batch=batch
    )
    pw.start_load_kv(p.kv_connector.build_connector_meta())
    p._update_from_kv_xfer_finished(pw.get_finished())
    assert ps.status == SequenceStatus.FINISHED and ps.leave_reason == "aborted"
    assert not p.deferred_free_blocks and not ps.block_table
    assert p.block_manager.kv.num_free == p_free
    if per_req_state:
        assert p.block_manager.state.has_free(1)
    conn = p.kv_connector
    assert not conn._spec_pins and not conn._early_sources
    assert not conn._awaiting_send and not conn._chunked_waiting
    assert not pw._chunked_prefills and not pw._chunked_local_ids
    # D gives up on the receive and frees its reservation.
    d._update_from_kv_xfer_finished(dw.get_finished())
    assert ds.leave_reason == "aborted"
    assert d.block_manager.kv.num_free == d_free

    # The rank is not wedged: the next early request allocates (its state
    # slot included) and completes with D.
    ps2, ds2 = _pair(seq_factory, "early-next", _prompt(3, 100))
    ps2.has_per_req_cache = per_req_state
    p.extend([ps2])
    d.extend([ds2])
    finished, _ = _drive(p, d, pw, dw, monkeypatch, lambda f: ds2 in f)
    assert ds2 in finished and ("early-next", True) in results
    assert not p.deferred_free_blocks and p.block_manager.kv.num_free == p_free


def _bind(p, *, usable_pages, state_slots=0, per_req=1, reserve_null_block=False):
    """`bind_block_manager` with a real `BlockPool` for the pages."""
    from atom.model_engine.block_pool import BlockPool

    pages = usable_pages + int(reserve_null_block)
    kv = BlockPool(pages, reserve_null_block=reserve_null_block)
    assert kv.num_usable_blocks == usable_pages
    p.bind_block_manager(
        SimpleNamespace(kv=kv, num_state_slots=state_slots, state_slots_per_req=per_req)
    )


def test_the_rule_counts_only_the_allocators_usable_pages(monkeypatch, seq_factory):
    """Copilot: a checkpoint-enabled pool reserves a null block that
    `num_kvcache_blocks` still counts. Seven physical blocks, six usable:
    A (3) + room for B (4) does not fit, so A waits for D."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=7)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    b = seq_factory(_prompt(4, 100), kv_transfer_params=p_params("early-b"))
    _register(p, b)
    assert p.admission_ready(a)  # 3 + 4 <= 7 before the allocator is known
    _bind(p, usable_pages=6, reserve_null_block=True)
    assert not p.admission_ready(a)  # 3 + 4 > 6 usable
    assert not p.admission_ready(b)


def test_state_slots_keep_a_stateful_request_behind_the_gate(monkeypatch, seq_factory):
    """Copilot: six pages and one state slot on P. Pages alone admit A
    (3 + 3 <= 6) though B is registered; if D reserves B first, A would hold
    the only slot and B could not allocate. The rule keeps room for B's slot
    too, so both wait for D, and B goes first when D reaches it."""
    p = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    a = seq_factory(_prompt(3), kv_transfer_params=p_params("early-a"))
    b = seq_factory(_prompt(3, 100), kv_transfer_params=p_params("early-b"))
    a.has_per_req_cache = b.has_per_req_cache = True
    # Production binds before checking admission. B is a legacy D-first
    # reservation; A is a new early request.
    _bind(p, usable_pages=6, state_slots=1)
    _register(p, b)
    assert not p._early_answer.sent
    assert not p.admission_ready(a)
    assert not p.admission_ready(a)  # 1 + room for B's slot > 1
    assert not p.admission_ready(b)
    _ack(p, b)  # D reached B first: the opposite order
    assert p.admission_ready(b)
    _allocate(p, b, [0, 1, 2])
    assert not p._spec_pins and not p._spec_state_pins
    # With two slots A may go before D, and its slot counts until D's report.
    p2 = make_scheduler_connector(monkeypatch, True, early=True, num_kvcache_blocks=6)
    _bind(p2, usable_pages=6, state_slots=2)
    c = seq_factory(_prompt(1, 200), kv_transfer_params=p_params("early-c"))
    d = seq_factory(_prompt(1, 300), kv_transfer_params=p_params("early-d"))
    e = seq_factory(_prompt(1, 400), kv_transfer_params=p_params("early-e"))
    for s in (c, d, e):
        s.has_per_req_cache = True
    _register(p2, e)
    assert p2.admission_ready(c)  # 0 pinned + 1 + 1 <= 2
    _allocate(p2, c, [0])
    assert p2._spec_state_pins == {str(c.id)}
    assert not p2.admission_ready(d)  # 1 pinned + 1 + room for legacy E > 2
    _ack(p2, c)
    assert not p2._spec_state_pins and p2.admission_ready(d)


def test_stateful_requests_complete_one_state_slot_at_a_time(monkeypatch, seq_factory):
    """The same case with real schedulers and workers: P has six pages and
    one state slot, D room for one request. At dispatch-time answers D could
    reserve B while A held P's only slot, and both stalled until the lookup
    timeout aborted A. Now B is answered only once A's slot no longer waits
    on D."""
    p = _p_scheduler_with_state_slots(monkeypatch, 6, 1)
    d = _d_scheduler(monkeypatch, num_blocks=3)
    pa, da = _pair(seq_factory, "early-a", _prompt(3))
    pb, db = _pair(seq_factory, "early-b", _prompt(3, 100))
    pa.has_per_req_cache = pb.has_per_req_cache = True
    p.extend([pa, pb])
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    results = []
    _wire(pw, dw, results)
    log = []
    finished, started = _drive(
        p,
        d,
        pw,
        dw,
        monkeypatch,
        lambda f: len(f) == 2,
        watch=_relay(p, d, [(pa, da), (pb, db)], reverse=True, log=log),
    )
    assert [t for t, _ in log] == ["early-a", "early-b"]
    assert {s.id for s in finished} == {da.id, db.id}
    assert started == [pa.id, pb.id]
    assert ("early-a", True) in results and ("early-b", True) in results
    assert p.block_manager.state.has_free(1)
    assert not p.deferred_free_blocks and not d.deferred_free_blocks


# ----------------------------------------------------- negotiation (P and D API)


@pytest.fixture
def api(monkeypatch):
    from atom.entrypoints.openai import api_server

    monkeypatch.setattr(api_server, "_early_handoff_endpoint_cache", [])
    monkeypatch.setattr("atom.utils.network.get_ip", lambda: "10.0.0.1")
    return api_server


def _config(role="kv_producer", **kw):
    sub = {"kv_connector": "mooncake", "kv_role": role, "handshake_port": 31520}
    cfg = SimpleNamespace(
        kv_transfer_config={"kv_connector": "multi", "connectors": [sub]},
        tensor_parallel_size=kw.get("tp", 1),
        pipeline_parallel_size=kw.get("pp", 1),
        kv_cache_block_size=16,
        decode_context_parallel_size=kw.get("dcp", 1),
        parallel_config=SimpleNamespace(
            is_multinode_dp=kw.get("multinode", False), data_parallel_size=4
        ),
        hf_config=SimpleNamespace(model_type=kw.get("model_type", "deepseek_v3")),
    )
    return cfg, sub


class _Listener:
    """Stands in for `EarlyAnswerListener`: `answer()` is P's scheduler
    connector saying it scheduled the request."""

    def __init__(self):
        self.waiting = {}

    def expect(self, transfer_id, callback):
        self.waiting[transfer_id] = callback

    def forget(self, transfer_id):
        self.waiting.pop(transfer_id, None)

    def answer(self):
        (transfer_id,) = self.waiting
        self.waiting.pop(transfer_id)()


def _engine(api, monkeypatch, *, rank=2, multinode=False, cfg=None, scheduled=True):
    """`scheduled`: P's scheduler schedules the request as soon as it is
    submitted; otherwise it waits in P's queue until `calls.schedule()`."""
    seq = SimpleNamespace(
        id=11,
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        max_tokens=1,
        pd_routed_dp_rank=None,
    )
    listener = _Listener()
    monkeypatch.setattr(api, "_early_answer_listener", [listener])
    calls = SimpleNamespace(aborted=[], params=None, callback=None, listener=listener)
    calls.schedule = listener.answer

    def preprocess(_prompt, _sampling, stream_callback=None, **kw):
        calls.params = kw["kv_transfer_params"]
        calls.callback = stream_callback
        return seq

    class CoreMgr:
        reports_dp_rank = True

        def add_request(self, seqs):
            if rank is not None:
                seqs[0].pd_routed_dp_rank = rank
            if scheduled and listener.waiting:
                listener.answer()

        def abort_request(self, seq_id):
            calls.aborted.append(seq_id)

    if cfg is None:
        cfg, _ = _config(multinode=multinode)
    engine = SimpleNamespace(
        io_processor=SimpleNamespace(preprocess=preprocess, requests={11: seq}),
        core_mgr=CoreMgr(),
        config=cfg,
    )
    monkeypatch.setattr(api, "engine", engine)
    monkeypatch.setattr(api, "_validate_sequence_context_length", lambda *_a: None)
    return seq, calls


ROUTER_ASKS = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "early_handoff": True,
}


def _finished(calls, reason="length"):
    calls.callback(
        SimpleNamespace(
            output_tokens=[5],
            logprobs=None,
            finished=True,
            finish_reason=reason,
            num_cached_tokens=0,
            kv_transfer_params_output=None,
        )
    )


@pytest.mark.parametrize("flag", ["0", "1"])
def test_p_offers_early_handoff_only_with_the_flag(monkeypatch, api, flag):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", flag)
    _engine(api, monkeypatch)
    info = asyncio.run(api.kv_transfer_info())
    assert info["kv_role"] == "kv_producer"
    assert "chunked_transfer" not in info and "chunked_receive" not in info
    assert ("early_handoff" in info) is (flag == "1")
    if flag == "1":
        assert info["early_handoff"] == {"version": 1}


def test_flag_on_with_an_incompatible_d_keeps_the_legacy_relay(monkeypatch, api):
    """ATOM_PD_EARLY_HANDOFF=1: P offers early handoff,
    a Kimi-K3 DCP8 D declares it cannot receive chunked transfer, so the
    router does not ask and P answers after its prefill (legacy relay); were
    chunked metadata sent anyway, D would refuse it."""
    from fastapi import HTTPException

    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    d_cfg, _ = _config("kv_consumer", tp=8, dcp=8, model_type="kimi_linear")
    _engine(api, monkeypatch, cfg=d_cfg)
    assert asyncio.run(api.kv_transfer_info())["chunked_receive"]["accepts"] is False
    with pytest.raises(HTTPException):
        api._validate_chunked_receive(
            {"chunked_transfer": True, "do_remote_prefill": True, "remote_tp_size": 1}
        )

    api._early_handoff_endpoint_cache.clear()
    _engine(api, monkeypatch)
    assert asyncio.run(api.kv_transfer_info())["early_handoff"] == {"version": 1}
    # The router's request for an incompatible D carries no `early_handoff`.
    assert api._early_handoff_params({"do_remote_decode": True}) is None


def test_flag_on_with_a_compatible_pair_answers_early(monkeypatch, api):
    """ATOM_PD_EARLY_HANDOFF=1: a compatible D declares it can receive,
    the router asks, and P answers early with chunked metadata."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    d_cfg, _ = _config("kv_consumer", tp=8)
    _engine(api, monkeypatch, cfg=d_cfg)
    cap = asyncio.run(api.kv_transfer_info())["chunked_receive"]
    assert cap["accepts"] is True and cap["tp_size"] == 8

    api._early_handoff_endpoint_cache.clear()
    _, calls = _engine(api, monkeypatch)
    assert asyncio.run(api.kv_transfer_info())["early_handoff"] == {"version": 1}
    assert api._early_handoff_params(dict(ROUTER_ASKS)) is not None

    async def go():
        (out,) = [o async for o in _generate(api, dict(ROUTER_ASKS))]
        kv = out["kv_transfer_output_meta_info"]
        assert kv["chunked_transfer"] is True
        assert kv["transfer_id"].startswith("early-")
        assert calls.params["pd_early_handoff"] is True
        _finished(calls)

    asyncio.run(go())


def test_router_chunked_mode_takes_precedence(monkeypatch, api):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _engine(api, monkeypatch)
    (sub,) = api.engine.config.kv_transfer_config["connectors"]
    sub["enable_chunked_transfer"] = True
    info = asyncio.run(api.kv_transfer_info())
    assert info["chunked_transfer"]["remote_handshake_port"] == 31520
    assert "early_handoff" not in info


@pytest.mark.parametrize("router_chunked", [False, True])
def test_no_decode_first_request_runs_beside_last_pass_handovers(
    monkeypatch, api, seq_factory, router_chunked
):
    """Six pages on P. An early request of three, pinned with its last pass, and one of
    four whose decode holds its pages already would wait for each other, so P refuses
    the second. In router-chunked mode it takes that one and does not use the setting:
    the early one waits until there is room for both."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF_LAST_PASS", "0")
    mode = {"enable_chunked_transfer": router_chunked}
    p = make_scheduler_connector(
        monkeypatch, True, early=True, num_kvcache_blocks=6, **mode
    )
    _engine(api, monkeypatch)
    api.engine.config.kv_transfer_config["connectors"][0].update(mode)
    early = seq_factory(_prompt(3), kv_transfer_params=p_params("early"))
    first = p_params("decode-first", early=False)
    if router_chunked:
        api._validate_kv_transfer_params(first)
        _register(p, seq_factory(_prompt(4, 100), kv_transfer_params=first))
        assert not p.admission_ready(early)  # 3 + 4 > 6
        return
    with pytest.raises(api.HTTPException) as refused:
        api._validate_kv_transfer_params(first)
    assert refused.value.status_code == 400
    api._validate_kv_transfer_params(dict(ROUTER_ASKS))
    assert p.admission_ready(early)


@pytest.mark.parametrize(
    "shape,accepts",
    [
        ({}, True),
        ({"tp": 8, "dcp": 8, "model_type": "deepseek_v3"}, True),  # GLM/DSA-like DCP
        ({"tp": 8, "dcp": 8, "model_type": "kimi_linear"}, False),  # Kimi-K3 D
        ({"tp": 8, "dcp": 8, "model_type": "deepseek_v4"}, False),  # V4.1 under DCP
        ({"pp": 2}, False),
    ],
)
def test_d_declares_what_it_can_receive_and_refuses_exactly_that(
    monkeypatch, api, shape, accepts
):
    """D's declaration and D's 400 come from the same checks: whatever D
    declares it cannot receive, it also refuses; whatever it declares it can,
    it accepts (from a P whose TP divides D's)."""
    from fastapi import HTTPException

    from atom.model_engine.per_request_state import STATE_MODEL_TYPES

    if "model_type" in shape and not accepts:
        # The shapes this test calls per-request-state models must be ones.
        assert shape["model_type"] in STATE_MODEL_TYPES
    cfg, _ = _config("kv_consumer", **shape)
    _engine(api, monkeypatch, cfg=cfg)
    info = asyncio.run(api.kv_transfer_info())
    assert info["kv_role"] == "kv_consumer"
    cap = info["chunked_receive"]
    assert cap["accepts"] is accepts
    assert cap["tp_size"] == cfg.tensor_parallel_size
    assert (cap["reason"] is None) is accepts
    params = {"chunked_transfer": True, "do_remote_prefill": True, "remote_tp_size": 1}
    if accepts:
        api._validate_chunked_receive(params)
    else:
        with pytest.raises(HTTPException) as err:
            api._validate_chunked_receive(params)
        assert err.value.status_code == 400


def test_a_d_without_a_mooncake_consumer_declares_no_receive(monkeypatch, api):
    cfg, sub = _config("kv_consumer")
    sub["kv_connector"] = "moriio"
    _engine(api, monkeypatch, cfg=cfg)
    cap = api.chunked_receive_capability(cfg)
    assert cap["accepts"] is False and "Mooncake" in cap["reason"]


@pytest.mark.parametrize(
    "flag,params,multinode",
    [
        ("0", ROUTER_ASKS, False),  # P does not offer it
        ("1", {"do_remote_decode": True}, False),  # router did not ask
        ("1", ROUTER_ASKS, True),  # multi-node DP
        ("1", None, False),  # not a PD prefill leg
        ("1", {"do_remote_prefill": True, "early_handoff": True}, False),
        ("1", {**ROUTER_ASKS, "chunked_transfer": True}, False),
    ],
)
def test_p_answers_after_prefill_unless_asked_and_able(
    monkeypatch, api, flag, params, multinode
):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", flag)
    _engine(api, monkeypatch, multinode=multinode)
    assert api._early_handoff_params(params) is None


def test_core_managers_that_do_not_report_the_rank_keep_the_legacy_path(
    monkeypatch, api
):
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.entrypoints.openai.frontend_workers import RemoteCoreManager
        from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager

    assert CoreManager.reports_dp_rank is True
    assert DisaggCoreManager.reports_dp_rank is False
    assert RemoteCoreManager.reports_dp_rank is False
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    for mgr_cls in (DisaggCoreManager, RemoteCoreManager):
        _engine(api, monkeypatch)
        api.engine.core_mgr = mgr_cls.__new__(mgr_cls)
        api._early_handoff_endpoint_cache.clear()
        assert api._early_handoff_params(ROUTER_ASKS) is None
        assert "early_handoff" not in asyncio.run(api.kv_transfer_info())
    _engine(api, monkeypatch)
    api.engine.core_mgr = CoreManager.__new__(CoreManager)
    api._early_handoff_endpoint_cache.clear()
    assert api._early_handoff_params(ROUTER_ASKS) is not None


def _generate(api, params, return_ids=True):
    from atom.sampling_params import SamplingParams

    return api.generate_async(
        [1, 2, 3],
        SamplingParams(max_tokens=1),
        "req",
        kv_transfer_params=params,
        return_token_ids=return_ids,
    )


async def _body_lines(response):
    lines = []
    async for chunk in response.body_iterator:
        lines.append(chunk if isinstance(chunk, str) else chunk.decode())
    return lines


def test_p_answers_when_scheduled_and_ends_the_body_when_the_prefill_ends(
    monkeypatch, api
):
    """Line 1 leaves once P schedules the request, with the chunked metadata;
    line 2 only once the engine finished the prefill. A router reading the
    body to its end therefore holds P's load for the whole prefill."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch)

    async def go():
        (out,) = [o async for o in _generate(api, dict(ROUTER_ASKS))]
        kv = out["kv_transfer_output_meta_info"]
        tid = kv["transfer_id"]
        assert tid.startswith("early-")
        assert calls.params == {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "chunked_transfer": True,
            "transfer_id": tid,
            "pd_early_handoff": True,
        }
        assert kv == {
            "remote_host": "10.0.0.1",
            "remote_handshake_port": 31520,
            "remote_pp_size": 1,
            "block_size": 16,
            "dcp_size": 1,
            "tp_size": 1,
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "chunked_transfer": True,
            "transfer_id": tid,
            "dp_rank": 2,
        }
        body = {"kv_transfer_params": kv, "prompt_token_ids": out["prompt_token_ids"]}

        class Sent(dict):
            "A body a weak reference can watch."

        sent = Sent(body)
        held = weakref.ref(sent)
        response = api._nonstream_response(sent, out)
        del sent
        assert response.headers[api.EARLY_HANDOFF_HEADER] == "1"
        assert response.media_type == "application/x-ndjson"
        it = response.body_iterator
        line1 = await it.__anext__()
        assert json.loads(line1) == body
        assert held() is None, "the prefill still runs: its ids are not kept"
        line2 = asyncio.ensure_future(it.__anext__())
        await asyncio.sleep(0.05)
        assert not line2.done(), "line 2 must wait for the end of the prefill"
        assert 11 in api.engine.io_processor.requests
        _finished(calls)
        assert json.loads(await line2) == {
            api.EARLY_HANDOFF_DONE_KEY: {"ok": True, "finish_reason": "length"}
        }
        with pytest.raises(StopAsyncIteration):
            await it.__anext__()
        assert 11 not in api.engine.io_processor.requests

    asyncio.run(go())
    assert calls.aborted == []


def test_p_failure_after_the_early_answer_reaches_the_router(monkeypatch, api):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch)

    async def go():
        (out,) = [o async for o in _generate(api, dict(ROUTER_ASKS))]
        response = api._nonstream_response({"x": 1}, out)
        _finished(calls, reason="aborted")
        lines = await _body_lines(response)
        assert json.loads(lines[1])[api.EARLY_HANDOFF_DONE_KEY]["ok"] is False

    asyncio.run(go())


def test_router_hanging_up_aborts_the_prefill(monkeypatch, api):
    """D failed (or the client left) and the router dropped P's body: nobody
    will read this prefill, so P stops computing it."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch)

    async def go():
        (out,) = [o async for o in _generate(api, dict(ROUTER_ASKS))]
        response = api._nonstream_response({"x": 1}, out)
        it = response.body_iterator
        await it.__anext__()
        pending = asyncio.ensure_future(it.__anext__())
        await asyncio.sleep(0.01)
        pending.cancel()  # Starlette cancels the body on http.disconnect
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.sleep(0)
        assert 11 not in api.engine.io_processor.requests

    asyncio.run(go())
    assert calls.aborted == [11]


def test_no_answer_while_the_request_waits_in_ps_queue(monkeypatch, api):
    """Dispatched but still queued on P: no line 1 (so D reserves nothing).
    P schedules it: line 1 leaves; line 2 still waits for the prefill's end."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    seq, calls = _engine(api, monkeypatch, scheduled=False)

    async def go():
        gen = _generate(api, dict(ROUTER_ASKS))
        first = asyncio.ensure_future(gen.__anext__())
        await until(lambda: calls.listener.waiting, "the request waiting in P's queue")
        assert seq.pd_routed_dp_rank == 2, "dispatched to its DP rank"
        assert not first.done(), "no answer before P schedules the request"
        (tid,) = calls.listener.waiting
        assert tid == calls.params["transfer_id"]
        calls.schedule()
        out = await first
        assert out["kv_transfer_output_meta_info"]["transfer_id"] == tid
        assert out["kv_transfer_output_meta_info"]["dp_rank"] == 2
        assert not calls.listener.waiting
        it = api._nonstream_response({"x": 1}, out).body_iterator
        await it.__anext__()
        line2 = asyncio.ensure_future(it.__anext__())
        await asyncio.sleep(0.02)
        assert not line2.done()
        _finished(calls)
        assert json.loads(await line2)[api.EARLY_HANDOFF_DONE_KEY]["ok"] is True

    asyncio.run(go())
    assert calls.aborted == []


@pytest.mark.parametrize("reason", ["aborted", "unschedulable: too long"])
def test_a_request_ending_unscheduled_fails(monkeypatch, api, reason):
    """Ended before P scheduled it (aborted, rejected): it was never
    prefilled, so the router gets an error, not line 1."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch, scheduled=False)

    async def go():
        gen = _generate(api, dict(ROUTER_ASKS))
        first = asyncio.ensure_future(gen.__anext__())
        await until(lambda: calls.listener.waiting, "the request waiting in P's queue")
        _finished(calls, reason=reason)
        with pytest.raises(RuntimeError, match="before its answer was due"):
            await first

    asyncio.run(go())
    assert calls.aborted == []  # it already ended
    assert 11 not in api.engine.io_processor.requests
    assert not calls.listener.waiting


def test_a_prefill_ending_before_its_notice_is_still_answered(monkeypatch, api):
    """P's notice and the engine's output travel on different sockets: a
    prefill that already handed its KV off was scheduled, so P answers, and
    line 2 follows at once."""
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch, scheduled=False)

    async def go():
        gen = _generate(api, dict(ROUTER_ASKS))
        first = asyncio.ensure_future(gen.__anext__())
        await until(lambda: calls.listener.waiting, "the request waiting in P's queue")
        _finished(calls)
        out = await first
        assert out["kv_transfer_output_meta_info"]["chunked_transfer"] is True
        lines = await _body_lines(api._nonstream_response({"x": 1}, out))
        assert json.loads(lines[1])[api.EARLY_HANDOFF_DONE_KEY]["ok"] is True

    asyncio.run(go())
    assert calls.aborted == [] and not calls.listener.waiting


def test_router_leaving_before_the_answer_aborts(monkeypatch, api):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch, scheduled=False)

    async def go():
        gen = _generate(api, dict(ROUTER_ASKS))
        first = asyncio.ensure_future(gen.__anext__())
        await until(lambda: calls.listener.waiting, "the request waiting in P's queue")
        assert not first.done()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

    asyncio.run(go())
    assert calls.aborted == [11]
    assert 11 not in api.engine.io_processor.requests
    assert not calls.listener.waiting


def test_legacy_answer_is_plain_json(monkeypatch, api):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _engine(api, monkeypatch)
    response = api._nonstream_response({"x": 1}, {"text": ""})
    assert response.media_type == "application/json"
    assert api.EARLY_HANDOFF_HEADER not in response.headers


def test_p_fails_closed_without_a_rank(monkeypatch, api):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _, calls = _engine(api, monkeypatch, rank=None)

    async def go():
        return [o async for o in _generate(api, dict(ROUTER_ASKS))]

    with pytest.raises(RuntimeError, match="DP rank unknown"):
        asyncio.run(go())
    assert calls.aborted == [11]
    assert 11 not in api.engine.io_processor.requests
    assert not calls.listener.waiting


def test_early_answer_carries_the_pp_size(monkeypatch, api):
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "1")
    _engine(api, monkeypatch, rank=0)
    api.engine.config.pipeline_parallel_size = 2

    async def go():
        (out,) = [o async for o in _generate(api, dict(ROUTER_ASKS))]
        out["_early_prefill"].task.cancel()
        return out

    kv = asyncio.run(go())["kv_transfer_output_meta_info"]
    assert kv["remote_pp_size"] == 2 and kv["dp_rank"] == 0


@pytest.mark.parametrize(
    "reason,ok",
    [
        ("length", True),
        ("stop", True),
        ("aborted", False),
        ("unschedulable: too long", False),
        ("logprob_error", False),
        (None, False),
    ],
)
def test_prefill_success_follows_the_engine_leave_reason(api, reason, ok):
    assert api._prefill_succeeded(reason) is ok


# --------------------------------------------- CoreManager: dispatched DP rank


def test_unset_routed_rank_is_not_pickled(seq_factory):
    import pickle

    seq = seq_factory([1, 2, 3])
    assert seq.pd_routed_dp_rank is None
    assert "pd_routed_dp_rank" not in seq.__getstate__()
    seq.pd_routed_dp_rank = 3
    assert pickle.loads(pickle.dumps(seq)).pd_routed_dp_rank == 3


def _core_mgr(monkeypatch, *, pp_size=1, engines=1):
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import engine_core_mgr as ecm

    mgr = ecm.CoreManager.__new__(ecm.CoreManager)
    mgr.label = "t"
    mgr.pp_size = pp_size
    mgr._seq_id_to_callback = {}
    sent = []
    mgr._send_request = lambda rank, frame: sent.append(rank)
    monkeypatch.setattr(ecm, "_add_frame", lambda seqs: b"")
    monkeypatch.setattr(
        ecm.CoreManager, "_routable_engine_count", engines, raising=False
    )
    monkeypatch.setattr(ecm.tracing, "bind_sequences", lambda _s: None)
    return mgr, sent


@pytest.mark.parametrize("pp_size", [1, 2, 4])
def test_core_manager_reports_rank_0_for_a_single_engine_or_pp_head(
    monkeypatch, pp_size
):
    mgr, sent = _core_mgr(monkeypatch, pp_size=pp_size)
    seqs = [SimpleNamespace(id=i, stream_callback=None) for i in range(2)]
    mgr._add_prepared_requests(seqs)
    assert [s.pd_routed_dp_rank for s in seqs] == [0, 0] and sent == [0]


def test_dispatch_to_dp_ranks_records_each_rank_after_the_send():
    import pickle

    from test_dp_load_balance import _FakeSeq, _make_mgr

    class Socket:
        def __init__(self, fail=False):
            self.fail, self.messages = fail, []

        def send_multipart(self, parts, copy=False):
            if self.fail:
                raise RuntimeError("send failed")
            self.messages.append(parts)

    mgr = _make_mgr(4, strategy="least_requests")
    mgr.engine_core_identities = [b"e0", b"e1", b"e2", b"e3"]
    mgr.input_sockets = [Socket() for _ in range(4)]
    seqs = [_FakeSeq(i, 10, data_parallel_rank=r) for i, r in enumerate([2, 0, 3])]
    seqs.append(_FakeSeq(3, 10))  # load-balanced: the only idle rank, 1
    mgr._dispatch_to_dp_ranks(seqs)
    assert [s.pd_routed_dp_rank for s in seqs] == [2, 0, 3, 1]
    for sock in mgr.input_sockets:
        (msg,) = sock.messages
        _, sent = pickle.loads(msg[1])
        assert all(not hasattr(s, "pd_routed_dp_rank") for s in sent)

    mgr = _make_mgr(4, strategy="least_requests")
    mgr.engine_core_identities = [b"e0", b"e1", b"e2", b"e3"]
    mgr.input_sockets = [Socket(), Socket(fail=True), Socket(), Socket()]
    seqs = [_FakeSeq(10 + r, 10, data_parallel_rank=r) for r in range(4)]
    with pytest.raises(RuntimeError):
        mgr._dispatch_to_dp_ranks(seqs)
    assert [getattr(s, "pd_routed_dp_rank", None) for s in seqs] == [
        0,
        None,
        None,
        None,
    ]


def test_router_kill_switch_is_documented():
    """The router's early-handoff switch (read in Rust, not `envs.py`) has a
    row in the env reference like every `ATOM_PD_*` knob."""
    import re
    from pathlib import Path

    root = Path(__file__).parents[1]
    rust = (root / "atom/mesh/src/core/placement/backend/atom.rs").read_text()
    name = re.search(r'EARLY_HANDOFF_ENV: &str = "([A-Z_]+)"', rust).group(1)
    doc = (root / "docs/environment_variables.md").read_text()
    assert f"**{name}**" in doc
