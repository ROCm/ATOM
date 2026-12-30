# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`OffloadExecutor`, the thread pool of the offload connectors:
`ThreadPoolExecutor.submit` can raise with the job queued, and a later thread
runs it. An offload job must not: its memory was handed on.

The dense connector, Kimi-K3's state tier and the vLLM plugin's KDA tier are
covered here, DSV4 in `test_lmcache_offload_v4_page_slot`, Muse Spark's tails in
`test_swa_tail_from_image`.
"""

import threading
from types import SimpleNamespace

import pytest
from test_offload_load_fence import (
    PendingForward,
    _dense,
    _kv_load,
    _kv_save,
    _with_state_tier,
)
from wait_helpers import WAIT_S

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    StateStoreOperationId,
)
from atom.kv_transfer.offload._offload_common import LoadExecutor, OffloadExecutor
from atom.kv_transfer.offload.dense.connector import DenseOffloadConnector
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    STATE_INDEX_CHANNEL,
    STATE_SOURCE_CHANNEL,
    KimiK3OffloadConnector,
)
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.plugin.vllm.kv_transfer.kda_state import KdaLoad, KdaStateTier, KdaStore


@pytest.fixture
def rings():
    """One entry per ring of the doorbell."""
    seen = []
    progress_doorbell.install(lambda: seen.append(1), coalesce=False)
    yield seen
    progress_doorbell.install(None)


@pytest.mark.parametrize("pool_class", [OffloadExecutor, LoadExecutor])
def test_a_job_whose_submit_raised_never_runs(pool_class, rings, refuse_next_thread):
    ran = []
    with pool_class(max_workers=1) as pool:
        refuse_next_thread()
        with pytest.raises(RuntimeError, match="can't start new thread"):
            pool.submit(ran.append, "refused")
        assert pool._work_queue.qsize() == 1  # what makes the rule necessary
        pool.submit(ran.append, "next").result(timeout=WAIT_S)
    assert ran == ["next"]
    assert len(rings) == (pool_class is LoadExecutor)


@pytest.mark.parametrize("pool_class", [OffloadExecutor, LoadExecutor])
def test_a_job_a_thread_had_taken_is_not_reported_refused(
    pool_class, rings, refuse_once_taken
):
    started, go_on = threading.Event(), threading.Event()

    def job():
        started.set()
        assert go_on.wait(WAIT_S)
        return 7

    with pool_class(max_workers=2) as pool:
        refuse_once_taken(pool, started)
        future = pool.submit(job)
        assert not future.done()
        go_on.set()
        assert future.result(timeout=WAIT_S) == 7
    # The job that kept the first thread busy rings too.
    assert len(rings) == 2 * (pool_class is LoadExecutor)


def test_the_future_holds_what_the_job_raised():
    with OffloadExecutor(max_workers=1) as pool:
        job = pool.submit(int, "no number")
        assert isinstance(job.exception(timeout=WAIT_S), ValueError)


def test_keyword_arguments_reach_the_job():
    with OffloadExecutor(max_workers=1) as pool:
        job = pool.submit(dict, [("req", 1)], producer_event=2)
        assert job.result(timeout=WAIT_S) == {"req": 1, "producer_event": 2}


def _step(**fields):
    metadata = LMCacheOffloadMetadata()
    for name, value in fields.items():
        setattr(metadata, name, value)
    return metadata


@pytest.mark.parametrize("leg", ["load", "save"])
def test_a_dense_job_whose_submit_raised_raises_and_never_runs(
    monkeypatch, refuse_next_thread, leg
):
    """Nobody reports it here: the step fails. The job must not outlive that."""
    gpu = PendingForward(monkeypatch)
    gpu.finish()
    worker = _dense(gpu, DenseOffloadConnector)
    request = _kv_load if leg == "load" else _kv_save
    refuse_next_thread()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        worker.start_load_kv(_step(requests=[request("refused", 10)]))
    worker.start_load_kv(_step(requests=[request("later", 20)]))
    worker.wait_for_requests(["refused", "later"])
    done = worker.get_finished()
    worker.close()
    if leg == "load":
        assert gpu.writes == [("kv", (20, 21))]
        assert {op.req_id for op in done.finished_loading} == {"later"}
        assert done.failed_loading == set()
    else:
        assert worker._engine.stored == ["later"]
        assert {op.req_id for op in done.finished_saving} == {"later"}


@pytest.fixture
def worker(monkeypatch):
    gpu = PendingForward(monkeypatch)
    gpu.finish()
    worker = _with_state_tier(gpu, KimiK3OffloadConnector)
    worker.gpu = gpu
    yield worker
    worker.close()


def test_a_k3_state_load_whose_submit_raised_writes_no_slot(worker, refuse_next_thread):
    """Its request was sent to recompute: the slot is written by that prefill,
    or belongs to another request."""
    refuse_next_thread()
    worker.start_load_kv(_step(state_loads=[("r1", 77, 3)]))
    assert worker.get_finished().failed_loading == {"r1"}

    worker.start_load_kv(_step(state_loads=[("r2", 78, 5)]))
    worker._state_tier.drain()
    done = worker.get_finished()
    assert worker.gpu.writes == [("state", 5)]
    assert (done.finished_loading, done.failed_loading) == ({"r2"}, set())
    assert not worker._state_tier.loads_unreported()


def test_a_k3_state_store_whose_submit_raised_reads_no_units(
    worker, refuse_next_thread
):
    """Its units went back to the pool: their next owner's bytes would be stored
    under this prefix."""
    refused, later = StateStoreOperationId(1, 1), StateStoreOperationId(2, 1)
    refuse_next_thread()
    worker.start_load_kv(_step(state_stores=[(refused, [3, 4])]))
    assert worker.get_finished().connector_completions == {
        ConnectorCompletion(STATE_INDEX_CHANNEL, refused, False),
        ConnectorCompletion(STATE_SOURCE_CHANNEL, refused, True),
    }
    # Not counted as a store that hangs.
    assert worker._state_tier.oldest_store_age_s() == 0.0

    worker.start_load_kv(_step(state_stores=[(later, [5, 6])]))
    worker._state_tier.drain()
    assert worker._state_tier.codec.stored == [(5, 6)]
    assert worker.get_finished().connector_completions == {
        ConnectorCompletion(STATE_INDEX_CHANNEL, later, True),
        ConnectorCompletion(STATE_SOURCE_CHANNEL, later, True),
    }


@pytest.mark.parametrize("leg", ["load", "store"])
def test_a_kda_job_whose_submit_raised_raises_and_never_runs(refuse_next_thread, leg):
    """The vLLM plugin's twin of Kimi-K3's state tier."""
    moved = []

    def move(prefix_hash, _block_ids):
        moved.append(prefix_hash)
        return True

    tier = KdaStateTier(SimpleNamespace(get=move, put=move))
    if leg == "load":
        submit = tier.submit_load
        refused, later = KdaLoad("refused", 77, (3,)), KdaLoad("later", 78, (5,))
    else:
        submit = tier.submit_store
        refused, later = KdaStore(1, 77, (3,)), KdaStore(2, 78, (5,))
    fence = SimpleNamespace(synchronize=lambda: None)
    refuse_next_thread()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        submit(refused, fence)
    assert tier._inflight == {}

    submit(later, fence)
    tier.close()
    assert moved == [78] and tier._inflight == {}
    assert set(tier.take_load_results()) == ({"later"} if leg == "load" else set())
    assert tier.take_store_reports() == ({} if leg == "load" else {2: 1}, {})
