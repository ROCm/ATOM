# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fixtures every LMCache MP worker test file shares.

Imported into a test module, the autouse fixtures apply to its tests: producer
events work on CPU torch, and every worker a test builds has its transfer
thread closed in teardown, so none outlives its test and reads another test's
clock.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.mp import _lmcache_backend as lmc_backend
from atom.kv_transfer.offload.mp import api, deployment, transfer_thread
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.kv_transfer.offload.mp import worker as mp_worker
from atom.kv_transfer.offload.mp.token_shipping import (
    TokenShipper,
    WorkerTokens,
    token_list,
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


@pytest.fixture(autouse=True)
def close_workers(monkeypatch):
    """Close the transfer thread of every worker built during the test."""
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
    """The token ids (a list) a worker hands the transfer for `req`: a
    request's first shipment carries its whole prefix (`WorkerTokens`)."""
    import copy

    meta = SimpleNamespace(requests=[copy.copy(req)])
    WorkerTokens().resolve(meta)
    return token_list(meta.requests[0].token_ids)


def lookup_backend(adapter) -> lmc_backend.LMCacheLookupBackend:
    """A fake LMCache scheduler adapter behind the in-repo backend, as
    `make_lookup` would build it."""
    return lmc_backend.LMCacheLookupBackend(adapter)


def transfer_backend(
    adapter,
    *,
    native_state=None,
    native_layout=None,
    tp_replicas: int = 1,
    world_size: int = 1,
) -> lmc_backend.LMCacheTransferBackend:
    """A fake LMCache worker adapter behind the in-repo backend, as
    `make_transfer` would build it. With ``native_layout`` (an
    `api.StoreLayout`) it takes the PAGE blocks per chunk `register` would
    derive from it, without registering."""
    backend = lmc_backend.LMCacheTransferBackend(
        adapter,
        parallel=api.ParallelView(
            world_size=world_size, worker_id=0, tp_size=world_size
        ),
        tp_replicas=tp_replicas,
        native_state=native_state,
    )
    if native_layout is not None:
        backend._blocks_per_chunk = lmc_backend._page_blocks_per_chunk(
            native_layout, backend.chunk_tokens
        )
    return backend


def patch_scheduler_adapter(monkeypatch, connect) -> None:
    """Schedulers built in the test connect through ``connect(config,
    **kwargs)``, which returns a fake LMCache scheduler adapter."""
    monkeypatch.setattr(
        mp_scheduler,
        "make_lookup_backend",
        lambda config, **kwargs: lookup_backend(connect(config, **kwargs)),
    )


def patch_worker_adapter(monkeypatch, connect) -> None:
    """Workers built in the test connect through ``connect(config, rank,
    **kwargs)``, which returns a fake LMCache worker adapter."""

    def make(config, rank, *, tp_replicas, checkpoint_spec=None, images=True):
        adapter = connect(config, rank, checkpoint_spec=checkpoint_spec, images=images)
        return lmc_backend.LMCacheTransferBackend(
            adapter,
            parallel=deployment.parallel_view(config, rank),
            tp_replicas=tp_replicas,
            native_state=deployment._native_state(checkpoint_spec, images),
        )

    monkeypatch.setattr(deployment, "make_transfer_backend", make)
