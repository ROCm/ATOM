# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unread-prefix release on the producer's scheduler: a finished source the
decode skips the first k blocks of gives those k back once every decode rank
asked, while its send holds the rest; the send's release frees only the rest."""

from queue import Queue
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import MultiConnector
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
)
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus

with stubbed_aiter():
    from atom.model_engine.pp_engine_core import PPEngineCoreProc

BLOCK = 4
EOS = 2
PROMPT = list(range(10, 26))  # four full blocks


class _Producer(KVConnectorSchedulerBase):
    """A P/D producer claiming each finished source; `saving` adds a Store leg."""

    is_producer = True

    def __init__(self):
        self.sending: set[str] = set()
        self.saving: set[str] = set()
        self.stalled_releases: list = []

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def update_state_after_alloc(self, seq): ...
    def build_connector_meta(self):
        return None

    def request_finished(self, seq):
        self.sending.add(str(seq.id))

    def send_finished(self, req_id):
        self.sending.discard(str(req_id))

    def abort_send(self, seq):
        """A chunked sender keeps its claim until its readers drain."""

    def source_blocks_released(self, seq): ...
    def release_stalled_save(self, seq):
        self.stalled_releases.append(seq.id)

    def should_defer_free(self, seq):
        return str(seq.id) in self.sending | self.saving

    def deferring_legs(self, seq):
        held = (("send", self.sending), ("save", self.saving))
        return tuple(leg for leg, ids in held if str(seq.id) in ids)


def _scheduler(**overrides):
    config = MockConfig(
        enable_prefix_caching=True,
        num_kvcache_blocks=24,
        max_model_len=64,
        **overrides,
    )
    sched = Scheduler(config)
    sched.kv_connector = _Producer()
    return sched


def _run(sched, prompt, **seq_kwargs):
    seq = Sequence(prompt, BLOCK, **seq_kwargs)
    sched.add(seq)
    sched.schedule()
    return seq


def _finish(sched, seq):
    output = ScheduledBatchOutput(
        req_ids=[seq.id],
        token_ids=[(EOS,)],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    sched.postprocess([seq], output)
    assert sched.deferred_free_blocks[seq.id] is seq


def _finished(sched, prompt=PROMPT, **seq_kwargs):
    seq = _run(sched, prompt, **seq_kwargs)
    _finish(sched, seq)
    return seq


def _report(sched, **fields):
    sched._update_from_kv_xfer_finished(KVConnectorOutput(**fields))


def _refs(pool, block_ids):
    return [pool.block(b).ref_count for b in block_ids]


def test_a_send_only_source_frees_its_unread_prefix_and_keeps_it_hashed():
    sched = _scheduler()
    pool = sched.block_manager.kv
    start = pool.num_free
    seq = _finished(sched)
    table = list(seq.block_table)
    held = pool.num_free

    _report(sched, unread_prefix={seq.id: 2})

    assert pool.num_free == held + 2
    assert _refs(pool, table[:2]) == [0, 0]
    # Still hashed and indexed: a later prompt over the same prefix hits them.
    assert all(pool.lookup(pool.block(b).hash) == b for b in table[:2])
    assert _refs(pool, table[2:]) == [1] * len(table[2:])
    # The table keeps only what the source still holds.
    assert list(seq.block_table) == table[2:] and seq.id in sched.deferred_free_blocks
    # A save escaped through its stall must not read the returned blocks later.
    assert sched.kv_connector.stalled_releases == [seq.id]

    _report(sched, finished_sending={seq.id})

    assert pool.num_free == start and pool.num_used == 0
    assert _refs(pool, table) == [0] * len(table)  # each block freed once
    assert seq.id not in sched.deferred_free_blocks
    assert not seq.block_table


def test_a_new_prompt_over_the_released_prefix_still_hits_it():
    sched = _scheduler()
    pool = sched.block_manager.kv
    seq = _finished(sched)
    table = list(seq.block_table)
    _report(sched, unread_prefix={seq.id: 2})

    other = _run(sched, PROMPT[: 2 * BLOCK] + list(range(40, 48)))

    assert list(other.block_table[:2]) == table[:2]
    assert other.num_cached_tokens >= 2 * BLOCK
    assert _refs(pool, table[:2]) == [1, 1]  # the new prompt's share only
    _report(sched, finished_sending={seq.id})
    assert _refs(pool, table[:2]) == [1, 1]


def test_a_block_a_live_request_shares_keeps_its_reference():
    sched = _scheduler()
    pool = sched.block_manager.kv
    seq = _finished(sched)
    table = list(seq.block_table)
    live = _run(sched, PROMPT[: 2 * BLOCK] + list(range(40, 48)))
    assert list(live.block_table[:2]) == table[:2]
    assert _refs(pool, table[:2]) == [2, 2]

    _report(sched, unread_prefix={seq.id: 2})
    assert _refs(pool, table[:2]) == [1, 1]
    _report(sched, finished_sending={seq.id})

    assert _refs(pool, table[:2]) == [1, 1]
    assert list(live.block_table[:2]) == table[:2]


def test_the_state_slot_stays_until_the_send_releases_it():
    sched = _scheduler(pool_entries={"state": 2}, pool_entries_per_req={"state": 1})
    seq = _finished(sched, has_per_req_cache=True)
    slots = list(seq.state_slots)
    assert slots and seq.state_slot >= 0
    free_slots = sched.block_manager.state.num_free()

    _report(sched, unread_prefix={seq.id: 2})

    assert seq.state_slots == slots
    assert sched.block_manager.state.num_free() == free_slots

    _report(sched, finished_sending={seq.id})

    assert not seq.state_slots
    assert sched.block_manager.state.num_free() == free_slots + len(slots)


def test_the_send_and_the_unread_report_in_one_output_free_each_block_once():
    sched = _scheduler()
    pool = sched.block_manager.kv
    start = pool.num_free
    seq = _finished(sched)

    table = list(seq.block_table)

    _report(sched, unread_prefix={seq.id: 3}, finished_sending={seq.id})

    assert pool.num_free == start and pool.num_used == 0
    assert _refs(pool, table) == [0] * len(table)


def _pending_save(sched, seq):
    sched.kv_connector.saving.add(str(seq.id))


def _sent(sched, seq):
    _report(sched, finished_sending={seq.id})


@pytest.mark.parametrize(
    ("before", "blocks"),
    [
        (_pending_save, 2),
        (_sent, 2),
        (None, 0),
    ],
    ids=["send-and-save", "after-done-sending", "k=0"],
)
def test_nothing_is_freed_unless_only_the_send_holds_the_source(before, blocks):
    sched = _scheduler()
    pool = sched.block_manager.kv
    seq = _finished(sched)
    table = list(seq.block_table)
    if before is not None:
        before(sched, seq)
    free = pool.num_free
    refs = _refs(pool, table)

    _report(sched, unread_prefix={seq.id: blocks})

    assert pool.num_free == free
    assert _refs(pool, table) == refs
    assert list(seq.block_table) == ([] if before is _sent else table)
    assert sched.kv_connector.stalled_releases == []


def test_an_aborted_request_whose_load_is_in_flight_frees_nothing(
    monkeypatch, seq_factory
):
    """The load still writes the blocks: the abort path, not a test, sets the flag."""
    from test_scheduler_early_load import _make

    sched, _, (seq,) = _make(monkeypatch, seq_factory)
    sched.kv_connector.deferring_legs = lambda seq: ("send",)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched.abort_request(seq.id)
    pool = sched.block_manager.kv
    table = list(seq.block_table)
    free = pool.num_free

    _report(sched, unread_prefix={seq.id: 2})

    assert pool.num_free == free and list(seq.block_table) == table


def test_an_aborted_source_whose_chunk_is_in_flight_keeps_its_table():
    """The chunk's hashes are filed by block position when it lands, so a
    source aborted with it in flight must not drop its leading blocks."""
    sched = _scheduler(max_num_batched_tokens=2 * BLOCK)
    seq = Sequence(PROMPT, BLOCK)
    sched.add(seq)
    batch, _ = sched.schedule()  # the first chunk, two blocks, is in flight
    assert sched.abort_request(seq.id)
    no_output = ScheduledBatchOutput(
        req_ids=[],
        token_ids=[],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    sched.postprocess([seq], no_output)  # another batch's pass finishes it
    assert sched.deferred_free_blocks[seq.id] is seq
    table = list(seq.block_table)

    _report(sched, unread_prefix={seq.id: 2})
    sched.register_prefill_hashes(batch, [seq])  # the chunk comes back

    assert list(seq.block_table) == table
    other = _run(sched, PROMPT[: 2 * BLOCK] + list(range(40, 48)))
    assert list(other.block_table[:2]) == table[:2]


def test_a_second_report_frees_nothing_more():
    sched = _scheduler()
    pool = sched.block_manager.kv
    start = pool.num_free
    seq = _finished(sched)
    table = list(seq.block_table)
    _report(sched, unread_prefix={seq.id: 2})
    free = pool.num_free

    _report(sched, unread_prefix={seq.id: 3})

    assert pool.num_free == free and list(seq.block_table) == table[2:]
    _report(sched, finished_sending={seq.id})
    assert pool.num_free == start and pool.num_used == 0


def test_the_deferred_free_metric_counts_only_the_blocks_still_held():
    sched = _scheduler()
    seq = _finished(sched)
    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    held = len(seq.block_table)
    assert handler.collect_metrics()["kv_blocks_deferred_free"] == held

    _report(sched, unread_prefix={seq.id: 2})

    metrics = handler.collect_metrics()
    assert metrics["kv_blocks_deferred_free"] == held - 2
    assert metrics["requests_deferred_free"] == 1


def test_the_pp_head_hands_the_unread_prefix_to_its_scheduler():
    seen = []
    head = object.__new__(PPEngineCoreProc)
    head.kv_transfer_enabled = True
    head.pp_size = 4
    head._pp_kv_aggregator = None
    head.scheduler = SimpleNamespace(_update_from_kv_xfer_finished=seen.append)
    head.runner_mgr = SimpleNamespace(
        call_func_with_aggregation=lambda name: KVConnectorOutput(unread_prefix={7: 3})
    )
    head.pp_transport = SimpleNamespace(recv_kv_status=lambda timeout_ms: [])

    head._poll_kv_transfer_progress()

    [output] = seen
    assert output.unread_prefix == {7: 3}


def test_the_tp_aggregator_reports_the_fewest_once_every_worker_did():
    agg = KVOutputAggregator(world_size=2)
    first = agg.aggregate(
        [KVConnectorOutput(unread_prefix={7: 4}), KVConnectorOutput()]
    )
    assert first.unread_prefix == {}

    out = agg.aggregate([KVConnectorOutput(), KVConnectorOutput(unread_prefix={7: 2})])

    assert out.unread_prefix == {7: 2}
    assert agg.aggregate([KVConnectorOutput()] * 2).unread_prefix == {}
    assert not agg._unread_prefix


def _sent_by_both(req_id):
    return [KVConnectorOutput(finished_sending={req_id})] * 2


def _source_safe_on_both(req_id):
    done = ConnectorCompletion("pd_source_safe", req_id, True)
    return [KVConnectorOutput(connector_completions={done})] * 2


@pytest.mark.parametrize("retire", [_sent_by_both, _source_safe_on_both])
def test_a_retired_send_drops_a_report_only_some_workers_made(retire):
    agg = KVOutputAggregator(world_size=2)
    agg.aggregate([KVConnectorOutput(unread_prefix={7: 4}), KVConnectorOutput()])

    agg.aggregate(retire(7))

    assert not agg._unread_prefix
    late = agg.aggregate([KVConnectorOutput(), KVConnectorOutput(unread_prefix={7: 2})])
    assert late.unread_prefix == {}
    assert not agg._unread_prefix


def test_the_retired_send_record_is_bounded():
    agg = KVOutputAggregator(world_size=1, terminal_tombstone_limit=2)
    for req_id in (1, 2, 3):
        agg.aggregate([KVConnectorOutput(finished_sending={req_id})])

    assert list(agg._retired_sends) == [2, 3]


def test_a_last_report_with_the_send_completion_is_still_emitted():
    agg = KVOutputAggregator(world_size=2)
    agg.aggregate([KVConnectorOutput(unread_prefix={7: 4}), KVConnectorOutput()])

    out = agg.aggregate(
        [
            KVConnectorOutput(finished_sending={7}),
            KVConnectorOutput(finished_sending={7}, unread_prefix={7: 2}),
        ]
    )

    assert out.unread_prefix == {7: 2} and out.finished_sending == {7}
    assert not agg._unread_prefix


def test_a_multi_connector_carries_its_producers_unread_prefix():
    store = SimpleNamespace(get_finished=lambda: KVConnectorOutput())
    pd = SimpleNamespace(get_finished=lambda: KVConnectorOutput(unread_prefix={7: 3}))
    multi = MultiConnector.__new__(MultiConnector)
    multi._connectors = [pd, store]

    assert multi.get_finished().unread_prefix == {7: 3}


@pytest.mark.parametrize(
    ("is_offload", "is_producer", "defers", "legs"),
    [
        (False, True, True, ("send",)),
        (True, False, True, ("save",)),
        (False, False, True, ()),
        (False, True, False, ()),
    ],
)
def test_a_connector_names_the_leg_that_holds_a_source(
    is_offload, is_producer, defers, legs
):
    connector = SimpleNamespace(
        is_offload=is_offload,
        is_producer=is_producer,
        should_defer_free=lambda seq: defers,
    )
    assert KVConnectorSchedulerBase.deferring_legs(connector, None) == legs
