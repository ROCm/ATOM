# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fixtures every LMCache MP worker test file shares.

Imported into a test module, the autouse fixtures apply to its tests: producer
events work on CPU torch, and every worker a test builds has its transfer
thread closed in teardown, so none outlives its test and reads another test's
clock.
"""

from __future__ import annotations

from array import array
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.kv_transfer.offload.mp import transfer_thread
from atom.kv_transfer.offload.mp import worker as mp_worker
from atom.kv_transfer.offload.mp.metadata import MPReqMeta
from atom.kv_transfer.offload.mp.token_shipping import (
    TokenPrefix,
    TokenShipper,
    WorkerTokens,
)


class FakeCudaEvent:
    """An interprocess event stand-in: counts its records."""

    def __init__(self, interprocess: bool = False) -> None:
        self.interprocess = interprocess
        self.records = 0

    def record(self, stream=None) -> None:
        self.records += 1

    def query(self) -> bool:
        return True


class FakeStream:
    """The forward thread's stream: idle unless a test makes it busy."""

    def __init__(self) -> None:
        self.idle = True

    def query(self) -> bool:
        return self.idle


@pytest.fixture(autouse=True)
def cpu_step_events(monkeypatch):
    """Producer events on CPU torch, which has no interprocess events."""
    stream = FakeStream()
    cuda = SimpleNamespace(
        Event=FakeCudaEvent, current_stream=lambda: stream, stream=stream
    )
    for module in (mp_worker, transfer_thread):
        monkeypatch.setattr(module, "torch", SimpleNamespace(cuda=cuda))
    # Not read from the installed torch: on a ROCm build every fake is emulated.
    monkeypatch.setattr(transfer_thread, "_HIP", False)


@pytest.fixture(autouse=True)
def close_workers(monkeypatch):
    """Close the transfer and reaper threads of every worker built during the test."""
    built = []
    init = mp_worker.LMCacheMPConnector.__init__

    def tracking_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(mp_worker.LMCacheMPConnector, "__init__", tracking_init)
    yield
    for worker in built:
        transfer, worker._transfer = worker._transfer, None
        if transfer is not None:
            transfer.close(timeout=5.0)
        reaper, worker._reaper = worker._reaper, None
        if reaper is not None:
            assert reaper.close(timeout=5.0), "event reaper did not exit"


def step_event(worker) -> FakeCudaEvent:
    """The step's producer event, as `start_load_kv` hands to a submit."""
    return FakeCudaEvent(interprocess=True)


def start_transfers(worker, rank: int = 0) -> None:
    """Start the transfer thread as registration does, if the worker runs one."""
    worker._start_transfer_thread(rank)


def settle(worker) -> None:
    """Let a polling transfer thread submit what is queued, then poll it.

    An asked-for round runs after the submission in progress, not after the
    queue, so the queue is drained first. A thread whose round failed runs no
    more. A worker that polls on the forward thread runs nothing between steps.
    """
    transfer = worker._transfer
    if transfer is not None and transfer.polls:
        assert transfer.drain(5.0), "queued submissions did not go out"
        assert (
            transfer.wait_round(transfer.request_round(), 5.0) or transfer._poll_failed
        ), "no transfer-thread round finished"


def bare_mp_scheduler():
    """An `LMCacheMPConnectorScheduler` built without `__init__`, with the
    token shipper its transfers use; tests set the rest."""
    sched = mp_scheduler.LMCacheMPConnectorScheduler.__new__(
        mp_scheduler.LMCacheMPConnectorScheduler
    )
    sched._token_shipper = TokenShipper()
    return sched


def shipped_tokens(req):
    """The token ids, as a list, a worker hands the transfer for `req`: a
    request's first shipment carries its whole prefix (`WorkerTokens`)."""
    import copy

    meta = SimpleNamespace(requests=[copy.copy(req)])
    WorkerTokens().resolve(meta)
    return list(meta.requests[0].token_ids.toarray())


def worker_request(*, token_ids, **fields) -> MPReqMeta:
    """A transfer as a worker submits it, its tokens resolved (`WorkerTokens`)."""
    tokens = TokenPrefix(array("i", token_ids), len(token_ids))
    return MPReqMeta(token_ids=tokens, **fields)
