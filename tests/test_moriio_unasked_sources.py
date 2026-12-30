# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source that no decode asks for.

The source of a finished prefill, its blocks and its state slot, is held until a
decode releases it. A decode that ends the request before allocating its receive
says so.

The real schedulers and connectors, on the AITER stand-ins.
"""

from unittest import mock

import pytest
import test_moriio_prefill_restart as restart
from aiter_stub import stubbed_aiter
from test_mooncake_prefill_restart import prefilled
from test_moriio_prefill_restart import (
    MoRIIOConnector,
    MoRIIOFabricConnector,
    engine_scheduler,
    hear,
    prefill_scheduler,
)

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.sequence import Sequence

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore

worker = restart.worker
BACKENDS = pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])


@pytest.fixture
def prefill():
    """A prefill with one state slot, so a held source blocks admission."""
    return prefill_scheduler(
        pool_entries={"state": 1}, pool_entries_per_req={"state": 1}
    )


@pytest.fixture
def decode():
    return engine_scheduler("kv_consumer", num_kvcache_blocks=100)


def answered(sched):
    """A request the prefill finished and answered."""
    return prefilled(sched, has_per_req_cache=True)


def admits_another(sched) -> bool:
    seq = Sequence([5, 6, 7, 8], 4, has_per_req_cache=True)
    return sched.block_manager.can_allocate(seq, record=False) >= 0


def relayed(seq, prompt=range(8), **changed):
    """The decode's request, with the prefill's answer as the router relays it."""
    params = {**seq.kv_transfer_params_output, **changed}
    params["remote_dp_rank"] = params.pop("dp_rank")
    return Sequence(list(prompt), 4, kv_transfer_params=params)


def poll(sched, finished_sending=()):
    """The engine's completion poll, with what the workers reported."""
    output = KVConnectorOutput(finished_sending=set(finished_sending))
    sched._update_from_kv_xfer_finished(output)


# -- The decode says so ------------------------------------------------------


@BACKENDS
@pytest.mark.parametrize("how", ["aborted", "unschedulable"])
def test_a_receive_ended_before_allocation_releases_its_source(
    prefill, decode, worker, cls, how
):
    p_seq = answered(prefill)
    assert not admits_another(prefill)

    d_seq = relayed(p_seq, prompt=range(80 if how == "unschedulable" else 8))
    decode.add(d_seq)
    if how == "aborted":
        assert decode.abort_request(d_seq.id)
    batch, _ = decode.schedule()
    assert decode.take_rejected() == [d_seq]
    meta = batch.connector_meta_output
    assert meta.has_work()

    p_rank, d_rank = worker("kv_producer", cls), worker("kv_consumer", cls)
    d_rank.start_load_kv(meta)
    assert len(d_rank.sent) == 1 and not d_rank._awaiting_write
    # The scheduler has finished the request, so no failure is reported.
    assert not d_rank.get_finished().failed_recving
    # Once.
    assert not decode.kv_connector.build_connector_meta().has_work()

    hear(p_rank, d_rank.sent)
    poll(prefill, p_rank.get_finished().finished_sending)
    assert not p_seq.block_table and admits_another(prefill)


def test_a_receive_that_was_allocated_is_released_by_its_transfer(prefill, decode):
    d_seq = relayed(answered(prefill))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {d_seq.id}
    decode.kv_connector.request_finished(d_seq)
    assert not decode.kv_connector.has_pending_work()


def test_params_naming_no_producer_do_not_stop_the_decode(prefill, decode, caplog):
    d_seq = relayed(answered(prefill), dp_rank="first")
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    assert not decode.kv_connector.has_pending_work()
    assert "name no producer" in caplog.text


def test_an_idle_decode_still_sends_its_releases(prefill, decode):
    """No step follows the abort: the idle drain builds the metadata."""
    d_seq = relayed(answered(prefill))
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    core = object.__new__(EngineCore)
    core.kv_transfer_enabled = True
    core.scheduler = decode
    core.runner_mgr = mock.MagicMock()
    assert core.has_pending_kv_work()
    core._dispatch_idle_offload_work()
    (name, meta), _ = core.runner_mgr.call_func.call_args
    assert name == "process_kvconnector_output"
    assert set(meta.reqs_to_release) == {d_seq.id}
    assert not core.has_pending_kv_work()
    # Nothing left: the drain does not build for a decode again.
    core._dispatch_idle_offload_work()
    core.runner_mgr.call_func.assert_called_once()
