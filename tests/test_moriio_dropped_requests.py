# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source whose request the decode drops.

The twin of `test_mooncake_dropped_requests.py`: a decode that ends a request before it
allocates its receive releases the source, over RDMA and over the fabric.

The real schedulers and connectors, on the AITER stand-ins.
"""

import pytest
import test_moriio_prefill_restart as restart
from test_mooncake_dropped_requests import (
    ONE_STATE_SLOT,
    admits_another,
    drained_idle,
    prefilled,
    relayed,
)
from test_moriio_prefill_restart import (
    MoRIIOConnector,
    MoRIIOFabricConnector,
    engine_scheduler,
    hear,
    prefill_scheduler,
)

from atom.kv_transfer.disaggregation.types import KVConnectorOutput

worker = restart.worker


@pytest.fixture
def prefill():
    return prefill_scheduler(**ONE_STATE_SLOT)


@pytest.fixture
def decode():
    return engine_scheduler("kv_consumer", num_kvcache_blocks=100)


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
@pytest.mark.parametrize("how", ["aborted", "unschedulable"])
def test_a_dropped_request_gives_its_source_back(prefill, decode, worker, cls, how):
    p_seq = prefilled(prefill, has_per_req_cache=True)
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

    hear(p_rank, d_rank.sent)
    done = p_rank.get_finished().finished_sending
    prefill._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending=done))
    assert not p_seq.block_table and admits_another(prefill)


def test_a_request_that_asked_for_its_kv_is_not_dropped(prefill, decode):
    d_seq = relayed(prefilled(prefill, has_per_req_cache=True))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {d_seq.id}
    decode.kv_connector.request_finished(d_seq)
    assert not decode.kv_connector.has_pending_work()


def test_an_idle_decode_still_sends_its_releases(prefill, decode):
    d_seq = relayed(prefilled(prefill, has_per_req_cache=True))
    assert set(drained_idle(decode, d_seq).reqs_to_release) == {d_seq.id}
