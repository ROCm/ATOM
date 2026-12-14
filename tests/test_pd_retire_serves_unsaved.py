# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A retiring P/D producer beside a Store gives up only the unpulled prefills
whose Store save finished; it keeps serving the others' pulls, and the
decodes keep pulling those (`still_served`). On CPU."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from test_mha_landing import mc


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture
def retiring(monkeypatch, tmp_path):
    flag = tmp_path / "retire"
    monkeypatch.setenv("ATOM_PD_RETIRE_FILE", str(flag))
    monkeypatch.setenv("ATOM_PD_UNPULLED_SOURCE_S", "600")
    return flag


def producer(pp_rank=0):
    c = object.__new__(mc.MooncakeConnector)
    c.is_producer, c.is_consumer = True, False
    c._init_transfer_state()
    c.pp_rank = pp_rank
    return c


def test_a_retiring_producer_serves_what_the_store_has_not_saved(retiring):
    c = producer()
    c._store_saved_sources = frozenset({"a"})
    c._track_unpulled(["a", "b", "c"])
    retiring.write_text("1")
    c._expire_unpulled_sources()
    # Saved: given up (the decode loads it from the Store). Not yet: served.
    assert c.done_sending == {"a"}
    assert c._claim_unpulled("a") is False
    assert c._claim_unpulled("b") is True
    # c's save finishes: it is given up at the next look.
    c._store_saved_sources = frozenset({"a", "c"})
    c._expire_unpulled_sources()
    assert c.done_sending == {"a", "c"}
    assert c._claim_unpulled("c") is False


def test_a_producer_never_told_gives_up_everything(retiring):
    c = producer()
    c._track_unpulled(["a", "b"])
    retiring.write_text("1")
    c._expire_unpulled_sources()
    assert c.done_sending == {"a", "b"}


def test_the_saved_set_reaches_the_workers_when_it_changes(monkeypatch):
    from test_pd_store_local_load import _decode  # a scheduler-side connector

    from atom.kv_transfer.disaggregation.types import ConnectorMetadata

    _, conn = _decode(monkeypatch, store=False)
    conn.is_producer = True
    conn.set_store_saved([3, 1])
    meta = conn.build_connector_meta()
    assert meta.store_saved_sources == {"ids": [1, 3]} and meta.has_work()
    conn.set_store_saved({1, 3})
    assert conn.build_connector_meta().store_saved_sources is None
    conn.set_store_saved([])
    assert conn.build_connector_meta().store_saved_sources == {"ids": []}
    # A worker takes it in.
    c = producer()
    meta = ConnectorMetadata()
    meta.store_saved_sources = {"ids": [1, 3]}
    c.start_load_kv(meta)
    assert c._store_saved_sources == frozenset({1, 3})


def test_the_scheduler_splits_its_sources_by_save(monkeypatch):
    from conftest import MockConfig

    from atom.model_engine.scheduler import Scheduler

    sched = Scheduler(MockConfig(num_kvcache_blocks=16))
    seqs = {i: SimpleNamespace(id=i) for i in (1, 2, 3)}
    told = []
    sched.kv_connector = SimpleNamespace(
        tracks_store_saves=True,
        source_claims=lambda seq: seq.id != 3,  # 3: only the save holds it
        offload_holds=lambda seq: seq.id == 2,
        set_store_saved=told.append,
    )
    sched.deferred_free_blocks = dict(seqs)
    sched.publish_source_saves()
    assert told == [[1]]
    assert sched.pd_still_served() == [2]
    sched.kv_connector.tracks_store_saves = False
    assert sched.pd_still_served() == []


def test_a_multi_producer_beside_a_store_tracks_saves(monkeypatch):
    from atom.kv_transfer.disaggregation.multi import multi_connector as multi

    told = []

    def sub(**kw):
        base = {
            "is_producer": False,
            "is_offload": False,
            "cancels_undispatched_loads": False,
            "store_layout": None,
        }
        return SimpleNamespace(**{**base, **kw})

    pd = sub(
        is_producer=True,
        should_defer_free=lambda seq: seq.id in (1, 2),
        set_store_saved=told.append,
    )
    tier = sub(is_offload=True, should_defer_free=lambda seq: seq.id == 2)
    monkeypatch.setattr(multi, "_build_subconnectors", lambda c, role: [pd, tier])
    monkeypatch.setattr(multi, "_store_layout", lambda config: None)
    m = multi.MultiConnectorScheduler(SimpleNamespace())
    assert m.tracks_store_saves
    one, two = SimpleNamespace(id=1), SimpleNamespace(id=2)
    assert m.source_claims(one) and m.source_claims(two)
    assert not m.offload_holds(one) and m.offload_holds(two)
    m.set_store_saved([1])
    assert told == [[1]]


def test_a_decode_keeps_pulling_what_the_retiring_p_still_serves(monkeypatch):
    from test_pd_store_local_load import _decode, _remote_receive

    _, conn = _decode(monkeypatch, store=False)
    served, retired = _remote_receive(), _remote_receive()
    result = conn.source_retired(
        "127.0.0.1",
        30000,
        [served, retired],
        still_served=[served.kv_transfer_params["transfer_id"]],
    )
    assert result == {"resumed": [str(retired.id)], "pulling": [str(served.id)]}
    assert served.kv_transfer_params["do_remote_prefill"]
    assert not retired.kv_transfer_params["do_remote_prefill"]


# -- the kept prefills' queued saves are dropped: only the pull holds them -----


def _tier(monkeypatch):
    from test_lmcache_mp import _full_prompt_hit_scheduler

    scheduler, _ = _full_prompt_hit_scheduler(monkeypatch, chunk_size=4)
    scheduler._do_save = True
    return scheduler


def _finished(seq_id, computed=16):
    return SimpleNamespace(
        id=seq_id,
        num_prompt_tokens=16,
        num_cached_tokens=computed,
        token_ids=list(range(16)),
        block_table=[10, 11, 12, 13],
    )


def test_dropping_queued_saves_leaves_nothing_holding_the_blocks(monkeypatch):
    from atom.kv_transfer.disaggregation.types import SaveOperationId

    tier = _tier(monkeypatch)
    queued, flying = _finished(1), _finished(2)
    tier._save_tracker["1"] = [queued, 4]  # 12 tokens still to save
    tier._save_tracker["2"] = [flying, 4]
    operation = SaveOperationId(2, 0)
    tier._save_inflight["2"] = operation
    assert tier.should_defer_free(queued) and tier.should_defer_free(flying)
    assert tier.drop_queued_saves([queued, flying]) == 1
    # Nothing more is saved of the queued one: its blocks are free to go.
    assert not tier.should_defer_free(queued)
    # The window in flight lands, and is its last.
    assert tier.should_defer_free(flying)
    tier.save_finished(operation)
    tier.build_connector_meta()
    assert not tier.should_defer_free(flying)
    assert not tier._save_tracker and not tier._saves_dropped
    assert not tier.has_pending_work()


def test_a_retiring_p_drains_once_the_pulls_end(monkeypatch):
    """The scheduler side of a retire: the finished prefills a decode may
    still pull and whose save is behind are kept for the pulls, their queued
    saves dropped; once the pulls are reported sent nothing pending is left."""
    from conftest import MockConfig

    from atom.model_engine.scheduler import Scheduler

    tier = _tier(monkeypatch)
    sched = Scheduler(MockConfig(num_kvcache_blocks=16))
    pulled, saved = _finished(1), _finished(2)
    tier._save_tracker["1"] = [pulled, 4]  # behind
    claims = {1, 2}
    told = []
    sched.kv_connector = SimpleNamespace(
        tracks_store_saves=True,
        source_claims=lambda seq: seq.id in claims,
        offload_holds=tier.should_defer_free,
        drop_queued_saves=tier.drop_queued_saves,
        set_store_saved=told.append,
    )
    sched.deferred_free_blocks = {1: pulled, 2: saved}
    assert sched.pd_retire_sources() == [1]
    # Its queued saves are gone; it stays out of the saved set (never given
    # up by the workers) though the tier no longer holds it.
    assert not tier.should_defer_free(pulled) and not tier.has_pending_work()
    assert told[-1] == [2]
    sched.publish_source_saves()
    assert told[-1] == [2]
    # D pulled it: the P/D claim ends, nothing else holds it.
    claims.discard(1)
    assert not any(
        sched.kv_connector.offload_holds(seq) or sched.kv_connector.source_claims(seq)
        for seq in (pulled,)
    )


def test_a_kept_source_is_given_up_at_the_unpulled_bound(retiring, monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(mc.time, "monotonic", lambda: clock.now)
    c = producer()
    c._store_saved_sources = frozenset()
    c._track_unpulled(["b"])
    retiring.write_text("1")
    c._expire_unpulled_sources()
    assert c.done_sending == set()
    clock.now += 600
    c._expire_unpulled_sources()
    assert c.done_sending == {"b"}


# -- the clear says what it waits for ------------------------------------------


def test_the_tier_summarizes_its_saves(monkeypatch):
    from atom.kv_transfer.disaggregation.types import SaveOperationId

    tier = _tier(monkeypatch)
    queued, flying = _finished(1), _finished(2)
    tier._save_tracker["1"] = [queued, 4]
    tier._save_tracker["2"] = [flying, 4]
    operation = SaveOperationId(2, 0)
    tier._save_inflight["2"] = operation
    tier._save_inflight_tokens[operation] = 12
    assert tier.pending_work_summary() == {
        "saves": 1,
        "save_tokens": 12,
        "queued_saves": 1,
    }


def test_a_producer_summarizes_its_pending_pulls():
    sched = object.__new__(mc.MooncakeConnectorScheduler)
    sched.is_producer = True
    sched._awaiting_send = {"7", "9"}
    assert sched.pending_work_summary() == {"pull_reqs": frozenset({"7", "9"})}
    sched.is_producer = False
    assert sched.pending_work_summary() == {}


def test_a_multi_connector_merges_its_members_summaries():
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )

    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [
        SimpleNamespace(pending_work_summary=lambda: {"pull_reqs": frozenset({"7"})}),
        SimpleNamespace(pending_work_summary=lambda: {"saves": 2, "save_tokens": 64}),
        SimpleNamespace(pending_work_summary=lambda: {"saves": 1}),
        SimpleNamespace(),
    ]
    assert multi.pending_work_summary() == {
        "pull_reqs": frozenset({"7"}),
        "saves": 3,
        "save_tokens": 64,
    }


def _engine(deferred, summary):
    from atom.model_engine.engine_core import EngineCore

    engine = EngineCore.__new__(EngineCore)
    engine.label = "guest"
    engine.kv_transfer_enabled = True
    engine._next_idle_kv_drain = 0.0
    config = SimpleNamespace(
        pool_entry_bytes={"kv": 1 << 20, "state": 1 << 30},
        pool_entries_per_req={"state": 1},
        kv_cache_block_size=16,
    )
    engine.scheduler = SimpleNamespace(
        deferred_free_blocks=deferred,
        can_recompute_prompts=False,
        config=config,
        kv_connector=SimpleNamespace(
            pending_work_summary=lambda: dict(summary),
            has_pending_work=lambda: True,
        ),
    )
    return engine


def test_the_engine_says_what_a_clear_waits_for():
    held = SimpleNamespace(block_table=[1, 2, 3, 4])
    saving = SimpleNamespace(block_table=[5, 6])
    engine = _engine(
        {7: held, 8: saving},
        {"pull_reqs": frozenset({"7", "99"}), "saves": 1, "save_tokens": 32},
    )
    line = engine.pending_kv_summary()
    assert "2 requests hold blocks (6 blocks, 6.0MiB)" in line
    # One pull is held here; the other's request already let its blocks go.
    assert "2 pulls pending (1 held here, 4 blocks, 4.0MiB)" in line
    assert "1 saves in flight (32 tokens, 2.0MiB)" in line
    assert "0 saves queued" in line


def test_a_clear_that_times_out_says_what_it_waited_for(monkeypatch):
    engine = _engine({7: SimpleNamespace(block_table=[1])}, {"pull_reqs": {"7"}})
    monkeypatch.setattr(engine, "_advance_idle_kv_transfer", lambda **_: None)
    with pytest.raises(RuntimeError, match="1 pulls pending"):
        engine.prepare_kv_change(weights=False, deadline=0.0)


# -- saved means the Store confirmed every chunk, not "nothing in flight" ------


def test_a_source_is_saved_only_once_the_store_confirmed_it():
    from conftest import MockConfig

    from atom.model_engine.scheduler import Scheduler

    sched = Scheduler(MockConfig(num_kvcache_blocks=16))
    seqs = {i: SimpleNamespace(id=i) for i in (1, 2, 4)}
    told = []
    sched.kv_connector = SimpleNamespace(
        tracks_store_saves=True,
        source_claims=lambda seq: True,
        # nothing holds 1 or 4 right now, but only 4's chunks are all stored:
        # 1's last window was not emitted yet (or was dropped)
        offload_holds=lambda seq: seq.id == 2,
        store_confirmed=lambda seq: seq.id == 4,
        set_store_saved=told.append,
    )
    sched.deferred_free_blocks = dict(seqs)
    sched.publish_source_saves()
    assert told == [[4]]
    assert sched.pd_still_served() == [1, 2]


def test_the_tier_confirms_a_source_window_by_window(monkeypatch):
    from atom.kv_transfer.disaggregation.types import SaveOperationId
    from atom.kv_transfer.offload import chunked_scheduler as cs

    tier = _tier(monkeypatch)
    seq = _finished(7)  # 16 prompt tokens, chunks of 4
    tier._save_tracker["7"] = [seq, 4]
    cs._note_store_hit(seq, 4)  # a lookup found the first chunk in the Store
    assert not tier.store_confirmed(seq)  # 12 tokens never saved
    first, second = SaveOperationId(7, 0), SaveOperationId(7, 1)
    cs._note_store_window(seq, first, 4, 8)
    cs._note_store_window(seq, second, 8, 16)
    tier._save_tracker["7"][1] = 16  # both emitted: nothing queued, ...
    tier._save_previous_owner[second] = seq
    tier._save_inflight["7"] = second
    tier._store_finished(second, succeeded=True)
    # ... the later window is stored, the earlier one not yet: not saved
    assert not tier.store_confirmed(seq)
    tier._save_previous_owner[first] = seq
    tier._save_inflight["7"] = first
    tier._store_finished(first, succeeded=True)
    assert tier.store_confirmed(seq)


def test_a_failed_window_leaves_the_source_unsaved(monkeypatch):
    from atom.kv_transfer.disaggregation.types import SaveOperationId
    from atom.kv_transfer.offload import chunked_scheduler as cs

    tier = _tier(monkeypatch)
    seq = _finished(8)
    tier._save_tracker["8"] = [seq, 0]
    op = SaveOperationId(8, 0)
    cs._note_store_window(seq, op, 0, 16)
    tier._save_previous_owner[op] = seq
    tier._save_previous_frontier[op] = 0
    tier._save_inflight["8"] = op
    tier._save_quiescent.add(op)
    tier._store_finished(op, succeeded=False)
    assert not tier.store_confirmed(seq)


def test_a_multi_connector_asks_its_offload_members():
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )

    m = object.__new__(MultiConnectorScheduler)
    pd = SimpleNamespace(is_offload=False, store_confirmed=lambda seq: True)
    tier = SimpleNamespace(is_offload=True, store_confirmed=lambda seq: seq.id == 1)
    m._connectors = [pd, tier]
    assert m.store_confirmed(SimpleNamespace(id=1)) is True
    assert m.store_confirmed(SimpleNamespace(id=2)) is False
    m._connectors = [pd]
    assert m.store_confirmed(SimpleNamespace(id=1)) is None


def test_the_offload_shell_forwards_the_store_confirmation():
    from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler

    shell = object.__new__(LMCacheOffloadConnectorScheduler)
    shell._impl = SimpleNamespace(store_confirmed=lambda seq: seq.id == 1)
    assert shell.store_confirmed(SimpleNamespace(id=1)) is True
    assert shell.store_confirmed(SimpleNamespace(id=2)) is False
    shell._impl = SimpleNamespace()  # an implementation that cannot tell
    assert shell.store_confirmed(SimpleNamespace(id=1)) is None


def test_a_save_floor_on_an_hbm_prefix_is_not_the_store_s(monkeypatch):
    """A save floor that stands on an HBM prefix hit (a detached lookup that
    did not answer before the request finished) says nothing about the
    Store: the source is served, not given up to a Store that lacks it."""
    from atom.kv_transfer.disaggregation.types import SaveOperationId
    from atom.kv_transfer.offload import chunked_scheduler as cs

    tier = _tier(monkeypatch)
    seq = _finished(9)
    tier._save_tracker["9"] = [seq, 12]  # HBM prefix: 12 tokens, unknown to the Store
    op = SaveOperationId(9, 0)
    cs._note_store_window(seq, op, 12, 16)
    tier._save_tracker["9"][1] = 16
    tier._save_previous_owner[op] = seq
    tier._save_inflight["9"] = op
    tier._store_finished(op, succeeded=True)
    assert not tier.should_defer_free(seq)  # nothing holds it ...
    assert not tier.store_confirmed(seq)  # ... but the Store lacks [0, 12)
    cs._note_store_hit(seq, 12)  # its lookup answers: the Store has them
    assert tier.store_confirmed(seq)
