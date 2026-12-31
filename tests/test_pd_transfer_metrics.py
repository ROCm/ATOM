# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:pd_send_phase_seconds`, through `MooncakeConnector._execute_transfer`."""

import functools
import importlib
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter
from prometheus_client import CollectorRegistry
from test_pd_pp import _make_transfer_connector, _stateful_write_request

from atom.metrics.background import BackgroundObserver
from atom.metrics.pd_transfer import SEND_PHASE_BUCKETS, PDSendMetrics, SendTimer

RANKS = {"dp_rank": 1, "pp_rank": 2, "tp_rank": 3}


@pytest.fixture(scope="module")
def mc():
    """The connector binds `aiter.dist` names at import (as in test_pd_pp)."""
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield importlib.import_module(
            "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"
        )


def _observed(registry):
    """{(phase, outcome): (count, sum)} of the rank's series."""
    seen = {}
    for sample in (s for family in registry.collect() for s in family.samples):
        phase, outcome = sample.labels.pop("phase"), sample.labels.pop("outcome")
        if sample.name.endswith(("_count", "_sum")):
            assert sample.labels == {name: str(rank) for name, rank in RANKS.items()}
            seen.setdefault((phase, outcome), []).append(pytest.approx(sample.value))
    return seen


def test_nothing_is_recorded_without_a_metrics_directory():
    registry = CollectorRegistry()
    PDSendMetrics(None, **RANKS, registry=registry).record(SendTimer(0.0), ok=False)
    assert _observed(registry) == {}


def test_the_top_bucket_is_the_transfer_deadline(mc):
    """No RDMA write starts past it."""
    assert SEND_PHASE_BUCKETS[-1] == mc.PD_TRANSFER_DEADLINE_S


_FAILS, _RAISES = MagicMock(return_value=False), MagicMock(side_effect=RuntimeError)
_PHASES = {"queue": 0.5, "lookup": 0.1, "write": 1.0, "notify": 0.05, "total": 1.65}


@pytest.mark.parametrize(
    "fails, reads",
    [
        ({}, [10.5, 10.6, 11.6, 11.65]),
        ({"_execute_block_slot_transfer": _FAILS}, [10.5, 10.6, 11.6, 70.5]),
        ({"_get_kv_cache_ready_event": _RAISES}, [10.5, 70.5]),
        # Refused: its source was retired, which a PP stage may only know after a wait.
        ({"_begin_send": _FAILS}, [10.5, 70.5]),
    ],
)
def test_a_send_records_every_phase_or_its_failure(mc, monkeypatch, fails, reads):
    """From its receipt at 10, on a clock that is read at exactly these times."""
    registry, observer, clock = CollectorRegistry(), BackgroundObserver(), iter(reads)
    timer = functools.partial(SendTimer, clock=clock.__next__)
    monkeypatch.setattr(mc, "SendTimer", timer)
    prefill = {"block_ids": [3], "slot_index": 3, "swa_block_ids": [3]}
    conn = _make_transfer_connector(prefill, [])
    conn._send_write_done = MagicMock()
    conn._send_phase_metrics = PDSendMetrics(observer, **RANKS, registry=registry)
    vars(conn).update(fails)
    conn._execute_transfer(_stateful_write_request(_received_at=10.0))
    assert conn._send_write_done.call_args.kwargs["success"] is (not fails)
    assert not list(clock)  # timed as it happens, not when it is observed
    baseline = {("total", "failed"): [0, 0]}
    assert _observed(registry) == baseline  # queued only
    observer.flush()
    sent = {(phase, "ok"): [1, seconds] for phase, seconds in _PHASES.items()}
    failed = {("total", "failed"): [1, 60.5]}
    assert _observed(registry) == (failed if fails else baseline | sent)


def test_a_send_process_connector_records_under_its_stages_ranks(mc, monkeypatch):
    observer = BackgroundObserver()
    monkeypatch.setattr(mc, "background_observer", lambda: observer)
    sp = importlib.import_module(mc.__package__ + ".send_process")
    state = {"_per_block_bytes_list": [], **RANKS}
    conn = sp._connector_class().create(state, {}, print)
    conn.zmq_context.term()
    assert conn._send_phase_metrics.ranks == {k: str(v) for k, v in RANKS.items()}
    conn._send_phase_metrics.record(SendTimer(0.0), ok=False)
    assert len(observer._queued) == 1
