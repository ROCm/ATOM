# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`submit_job`: `ThreadPoolExecutor.submit` can raise with the job queued, and
a later thread runs it. An offload job must not: its memory was handed on.

Kimi-K3's state tier is covered here, DSV4 in `test_lmcache_offload_v4_page_slot`,
Muse Spark's tails in `test_swa_tail_from_image`.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from test_offload_load_fence import PendingForward, _with_state_tier
from wait_helpers import WAIT_S

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    StateStoreOperationId,
)
from atom.kv_transfer.offload._offload_common import submit_job
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
    STATE_INDEX_CHANNEL,
    STATE_SOURCE_CHANNEL,
    KimiK3OffloadConnector,
)
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata


def test_a_job_whose_submit_raised_never_runs(refuse_next_thread):
    ran = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        refuse_next_thread()
        with pytest.raises(RuntimeError, match="can't start new thread"):
            submit_job(pool, ran.append, "refused")
        assert pool._work_queue.qsize() == 1  # what makes the wrapper necessary
        submit_job(pool, ran.append, "next").result(timeout=WAIT_S)
    assert ran == ["next"]


def test_a_job_that_had_started_is_not_reported_refused():
    ran = []

    class _RunsThenRaises:
        def submit(self, fn, *args):
            fn(*args)
            raise RuntimeError("can't start new thread")

    assert submit_job(_RunsThenRaises(), ran.append, "job") is None
    assert ran == ["job"]


@pytest.fixture
def worker(monkeypatch):
    gpu = PendingForward(monkeypatch)
    gpu.finish()
    worker = _with_state_tier(gpu, KimiK3OffloadConnector)
    worker.gpu = gpu
    yield worker
    worker.close()


def _step(**fields):
    metadata = LMCacheOffloadMetadata()
    for name, value in fields.items():
        setattr(metadata, name, value)
    return metadata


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
def test_a_k3_state_job_that_had_started_reports_for_itself(worker, leg):
    tier = worker._state_tier
    lane = f"_{leg}_executor"
    pool = getattr(tier, lane)

    class _RunsThenRaises:
        shutdown = pool.shutdown

        def submit(self, fn, *args):
            pool.submit(fn, *args).result(timeout=WAIT_S)
            raise RuntimeError("can't start new thread")

    setattr(tier, lane, _RunsThenRaises())
    operation = StateStoreOperationId(1, 1)
    if leg == "load":
        worker.start_load_kv(_step(state_loads=[("r1", 77, 3)]))
    else:
        worker.start_load_kv(_step(state_stores=[(operation, [3, 4])]))
    done = worker.get_finished()
    assert done.failed_loading == set()
    if leg == "load":
        assert done.finished_loading == {"r1"}
    else:
        assert done.connector_completions == {
            ConnectorCompletion(STATE_INDEX_CHANNEL, operation, True),
            ConnectorCompletion(STATE_SOURCE_CHANNEL, operation, True),
        }
