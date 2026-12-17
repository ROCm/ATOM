# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A request the P/D connector is not ready for is walked past and goes back
to its place, not to the tail of waiting."""

from conftest import MockConfig
from test_pd_chunked_transfer import scheduler_connector

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
)
from atom.model_engine.scheduler import Scheduler


def _chunked(seq_factory, xfer):
    return seq_factory(
        list(range(10)),
        kv_transfer_params={
            "chunked_transfer": True,
            "do_remote_decode": True,
            "transfer_id": xfer,
        },
    )


def test_a_not_ready_request_keeps_its_place(monkeypatch, seq_factory):
    sched = Scheduler(MockConfig(max_num_batched_tokens=4))
    connector = sched.kv_connector = scheduler_connector(monkeypatch, True)
    a, b, c, d = (_chunked(seq_factory, f"xfer-{n}") for n in "abcd")
    for seq in (a, b, c, d):
        sched.add(seq)
        assert not connector.admission_ready(seq)
    # D has reserved space for c and d only.
    connector.process_pd_completions(
        KVConnectorOutput(
            connector_completions={
                ConnectorCompletion("pd_admission_ready", s.id, True) for s in (c, d)
            }
        )
    )
    _batch, seqs = sched.schedule()
    # a and b are walked past either way; c takes the step's whole budget.
    assert c.id in seqs and a.id not in seqs and b.id not in seqs
    assert [s.id for s in sched.waiting] == [a.id, b.id, d.id]
