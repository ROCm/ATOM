# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests of the save pin budget.

Real BlockManager + real DenseOffloadScheduler (same stack the early-release tests use);
the store is faked by simply never (or selectively) reporting completions.
"""

import random
from types import SimpleNamespace

import pytest
from conftest import MockConfig, with_min_load

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload import save_pin_budget as spb
from atom.kv_transfer.offload.dense.connector import (
    DENSE_PAGE_SOURCE_SAFE_CHANNEL,
    DENSE_PAGE_STORE_CHANNEL,
    DenseOffloadScheduler,
)
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.sequence import Sequence

BS = 4  # tokens per block
CHUNK = 8  # save granularity (tokens)


def _config():
    return with_min_load(
        SimpleNamespace(
            kv_transfer_config={"kv_role": "kv_producer"},
            kv_cache_block_size=BS,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
        )
    )


def _mk(monkeypatch, pool_blocks=64, fraction=0.25, stale_s=120.0, prefix=True):
    monkeypatch.setattr(
        offcfg,
        "build_lmcache_config",
        lambda _config=None: SimpleNamespace(chunk_size=CHUNK),
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_a: object())
    monkeypatch.setattr(spb, "SAVE_PIN_FRACTION", fraction)
    monkeypatch.setattr(spb, "STALE_HELD_SAVE_S", stale_s)
    monkeypatch.setattr(spb, "SAVE_PIN_MIN_BLOCKS", 1)
    sched = DenseOffloadScheduler(_config())
    bm = BlockManager(
        MockConfig(
            num_kvcache_blocks=pool_blocks,
            kv_cache_block_size=BS,
            enable_prefix_caching=prefix,
        )
    )
    sched.bind_block_manager(bm)
    return sched, bm


_next_token = [1000]


def _admit(sched, bm, req_id, n_tokens, *, computed=None):
    """A request with its own distinct prompt, fully allocated and hashed."""
    base = _next_token[0]
    _next_token[0] += n_tokens + 7
    seq = Sequence(list(range(base, base + n_tokens)), BS, id=req_id)
    assert bm.can_allocate(seq) >= 0
    assert bm.allocate(seq, bm.can_allocate(seq))
    bm.hash_blocks(seq, n_tokens, start_tokens=0)
    sched.update_state_after_alloc(seq)
    seq.num_cached_tokens = n_tokens if computed is None else computed
    return seq


def _finish(sched, bm, seq):
    """What Scheduler does for a finished request that must defer its free."""
    sched.request_finished(seq)
    protected = sched.protected_block_ids(seq)
    assert protected is not None
    bm.deallocate_partial(seq, protected)
    sched.activate_block_leases(seq, protected)
    return protected


def _complete(sched, op, ranges):
    sched.connector_completion(
        ConnectorCompletion(
            DENSE_PAGE_SOURCE_SAFE_CHANNEL, SaveSourceGroupId(op, tuple(ranges)), True
        )
    )
    for released in sched.take_source_safe_releases():
        bm = sched._block_manager
        bm.free_leased_blocks(released)
    sched.connector_completion(ConnectorCompletion(DENSE_PAGE_STORE_CHANNEL, op, True))


def _emitted(meta):
    return [r.req_id for r in meta.requests]


def test_budget_holds_a_save_back_and_keeps_its_watermark(monkeypatch):
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.25)  # budget ~15 blocks
    _admit(sched, bm, 1, 48)  # 12 blocks
    _admit(sched, bm, 2, 48)
    meta = sched.build_connector_meta()
    assert _emitted(meta) == [1]  # A fits (pinned 0), B would make 24 > 15
    assert sched._save_tracker["2"][1] == 0  # watermark untouched
    assert sched.save_budget_skips == 1
    assert sched.save_budget_skipped_tokens == 48
    assert sched.pinned_save_blocks() == 12
    # B is retried every step while A's save is unfinished ...
    assert _emitted(sched.build_connector_meta()) == []
    # ... and goes out once A's blocks are source-safe and released.
    op = sched._save_inflight["1"]
    _complete(sched, op, [(0, 48)])
    assert sched.pinned_save_blocks() == 0
    assert _emitted(sched.build_connector_meta()) == [2]
    assert sched._save_tracker["2"][1] == 48


def test_unbounded_when_budget_disabled(monkeypatch):
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=None)
    _admit(sched, bm, 1, 48)
    _admit(sched, bm, 2, 48)
    assert sorted(_emitted(sched.build_connector_meta())) == [1, 2]
    assert sched.save_budget_skips == 0


def test_oversized_save_goes_alone_then_others_wait(monkeypatch):
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.05)  # budget ~3 blocks
    _admit(sched, bm, 1, 48)  # 12 blocks > budget, nothing pinned: serialized, goes
    _admit(sched, bm, 2, 8)  # 2 blocks; pinned 12 > budget: held
    meta = sched.build_connector_meta()
    assert _emitted(meta) == [1]
    assert sched.save_budget_skips == 1
    # no save can starve forever: after the first completes the next one goes
    _complete(sched, sched._save_inflight["1"], [(0, 48)])
    assert _emitted(sched.build_connector_meta()) == [2]


def test_shared_blocks_count_once(monkeypatch):
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.9)
    a = _admit(sched, bm, 1, 16)
    sched.build_connector_meta()
    op = sched._save_inflight["1"]
    # the same blocks appear as an unfinished operation and as a lease
    _finish(sched, bm, a)
    assert sched.pinned_save_blocks() == len(
        set(sched._save_operation_blocks[op].values())
    )
    assert sched.pinned_save_blocks() == 4


def test_finished_requests_are_served_before_running_ones(monkeypatch):
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.2)  # budget ~12
    _admit(sched, bm, 1, 40)  # 10 blocks, still running
    done = _admit(sched, bm, 2, 40)
    _finish(sched, bm, done)  # finished; its save is not emitted yet (late save)
    assert sched._save_tracker["2"][0] is done
    meta = sched.build_connector_meta()
    # only one of the two fits the budget: the finished request's tail goes first
    assert _emitted(meta) == [2]
    assert sched._save_tracker["1"][1] == 0


def test_a_finished_requests_leased_suffix_is_not_counted_twice(monkeypatch):
    # Without prefix caching teardown leases the unemitted suffix of the table.
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.25, prefix=False)
    done = _admit(sched, bm, 1, 48)  # 12 blocks
    _finish(sched, bm, done)
    # The teardown lease already pins the 12 blocks of the suffix its save emits.
    assert sched._save_lease_blocks and sched.pinned_save_blocks() == 12
    meta = sched.build_connector_meta()
    assert _emitted(meta) == [1]  # 12 <= 16; counted again it would be 24 > 16
    assert sched.save_budget_skips == 0
    assert sched.pinned_save_blocks() == 12


def test_stale_held_tail_of_a_finished_request_is_dropped(monkeypatch):
    sched, bm = _mk(monkeypatch, pool_blocks=64, fraction=0.2, stale_s=0.0)
    _admit(sched, bm, 1, 40)
    sched.build_connector_meta()  # pins 10 blocks
    done = _admit(sched, bm, 2, 40)
    _finish(sched, bm, done)
    sched.build_connector_meta()  # held, stale_s=0 -> dropped at the second visit
    sched.build_connector_meta()
    assert "2" not in sched._save_tracker
    assert sched.stale_saves_dropped == 1
    assert sched.stale_saves_dropped_tokens == 40


@pytest.mark.parametrize("fraction", [0.1, 0.2, 0.3])
def test_pins_stay_bounded_when_the_store_never_drains(monkeypatch, fraction):
    """The freeze mechanism: saves queue behind a store that does not drain and
    pin the pool. With the budget the pinned total never exceeds it; without,
    it grows with the request rate."""

    def walk(frac):
        sched, bm = _mk(monkeypatch, pool_blocks=512, fraction=frac)
        rng = random.Random(3)
        live, peak, rid, emitted = [], 0, 0, 0
        for step in range(400):
            if len(live) < 8 and rng.random() < 0.6:
                n = rng.choice([32, 64, 96, 128])
                seq = Sequence(
                    list(range(_next_token[0], _next_token[0] + n)), BS, id=rid
                )
                _next_token[0] += n + 3
                rid += 1
                if bm.can_allocate(seq) >= 0 and bm.allocate(seq, bm.can_allocate(seq)):
                    bm.hash_blocks(seq, n, start_tokens=0)
                    sched.update_state_after_alloc(seq)
                    seq.num_cached_tokens = 0
                    live.append(seq)
            for seq in live:  # prefill advances 32 tokens per step
                seq.num_cached_tokens = min(
                    seq.num_prompt_tokens, seq.num_cached_tokens + 32
                )
            meta = sched.build_connector_meta()
            emitted += len(meta.requests)
            peak = max(peak, sched.pinned_save_blocks())
            if live and rng.random() < 0.3:
                seq = live.pop(rng.randrange(len(live)))
                if seq.num_cached_tokens >= seq.num_prompt_tokens:
                    _finish(sched, bm, seq)
        return (peak, emitted), sched

    (peak_off, _), _ = walk(None)
    (peak_on, emitted_on), sched = walk(fraction)
    budget = int(sched._block_manager.kv.eviction_stats()["blocks_total"] * fraction)
    print(
        f"PEAKS fraction={fraction} budget={budget} peak_on={peak_on} peak_off={peak_off} skips={sched.save_budget_skips}"
    )
    assert peak_on <= max(budget, 32), (peak_on, budget)
    # The walk must actually exceed the budget without the rule, or it proves
    # nothing; with the rule it holds saves back and still saves the others.
    assert peak_off > budget, (peak_off, budget)
    assert peak_on < peak_off
    assert sched.save_budget_skips > 0
    assert emitted_on > 0


def test_kv_occupancy_snapshot_reads_the_connector(monkeypatch):
    from atom.model_engine import kv_occupancy_diag

    sched, bm = _mk(monkeypatch)
    _admit(sched, bm, 1, 48)
    sched.build_connector_meta()
    fake = SimpleNamespace(
        block_manager=bm,
        kv_connector=sched,
        running=[],
        waiting=[],
        deferred_free_blocks={},
        _partial_prefill_count=0,
        _num_parked_remote_kv=0,
        decode_blocked_steps=3,
    )
    s = kv_occupancy_diag.snapshot(fake)
    assert s["save_pinned"] == 12 and s["save_inflight"] == 1 and s["dec_blocked"] == 3
    assert s["total"] > 0 and s["used"] > 0


def test_watchdog_reports_a_stall_with_its_reason(monkeypatch, caplog):
    import logging

    from atom.model_engine import kv_occupancy_diag

    sched, bm = _mk(monkeypatch)
    fake = SimpleNamespace(
        block_manager=bm,
        kv_connector=sched,
        running=[object()],
        waiting=[],
        deferred_free_blocks={},
        _partial_prefill_count=0,
        _num_parked_remote_kv=0,
        decode_blocked_steps=1,
        _decode_block_reason="decode_pages_pinned_by_save",
    )
    clock = [1000.0]
    monkeypatch.setattr(kv_occupancy_diag.time, "monotonic", lambda: clock[0])
    ok = (SimpleNamespace(is_dummy_run=False), {1: object()})
    kv_occupancy_diag.on_schedule(fake, ok)
    with caplog.at_level(logging.WARNING, logger="atom"):
        kv_occupancy_diag.on_schedule(fake, None)  # first blocked call: stall starts
        clock[0] += 2.5
        kv_occupancy_diag.on_schedule(fake, None)
        clock[0] += 2.0
        kv_occupancy_diag.on_schedule(fake, ok)  # forward again: stall ends
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "[KV-STALL] end dur=4.5s reason=decode_pages_pinned_by_save" in text
