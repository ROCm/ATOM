# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`pd_admission` on a MoRIIO decode: the scheduler, its blocks and the credits
are real, the workers' terminal reports are the test's."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs
from conftest import MockConfig

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus

BLOCK_BYTES = 1024


@pytest.fixture
def build(monkeypatch, seq_factory):
    """A decode whose byte budget takes one 8-token request (2 blocks), and
    its receives."""
    with atom_under_stubs() as load:
        moriio_connector = load(
            "atom.kv_transfer.disaggregation.moriio.moriio_connector"
        )
    monkeypatch.setattr(moriio_connector, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(moriio_connector, "get_open_port", lambda: 30000)
    # As with MLA rows; the mode still decides (`_push_keeps_prefix`).
    monkeypatch.setattr(moriio_connector, "_layout_keeps_prefix", lambda _: True)

    def make(
        *, role="kv_consumer", budget_blocks=2, mode="read", policy=(), **overrides
    ):
        config = MockConfig(
            num_kvcache_blocks=64,
            pool_entry_bytes={"kv": BLOCK_BYTES},
            pool_entries_per_req={"kv": 0},
            tensor_parallel_size=1,
            parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
            kv_transfer_config={
                "kv_connector": "moriio",
                "kv_role": role,
                "moriio_mode": mode,
                "pd_admission": {
                    "enabled": True,
                    "max_pending_kv_bytes": budget_blocks * BLOCK_BYTES,
                    **dict(policy),
                },
            },
            **overrides,
        )
        connector = moriio_connector.MoRIIOConnectorScheduler(config)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector", lambda *_: connector
        )

        def receive(tokens=8):
            seq = seq_factory(list(range(tokens)))
            seq.kv_transfer_params = {
                "do_remote_prefill": True,
                "transfer_id": f"p-{seq.id}",
                "remote_block_ids": list(range((tokens + 3) // 4)),
                "remote_host": "127.0.0.1",
                "remote_port": 30000,
                "remote_handshake_port": 30000,
                "tp_size": 1,
                "block_size": 4,
                "dcp_size": 1,
                "first_token_id": 42,
            }
            return seq

        return Scheduler(config), receive

    return make


def _received(batch):
    return set(batch.connector_meta_output.reqs_to_recv)


def test_a_receive_past_the_budget_waits_for_the_first_forward_of_the_one_ahead(build):
    sched, receive = build()
    first, second = receive(), receive()
    sched.extend([first, second])
    batch, _ = sched.schedule()
    assert _received(batch) == {first.id}
    assert not second.block_table
    assert sched.pd_admission.pending_bytes == 2 * BLOCK_BYTES

    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={first.id}))
    batch, _ = sched.schedule()
    assert first.id in batch.req_ids and not second.block_table
    assert not sched.pd_admission.pending
    batch, _ = sched.schedule()
    assert _received(batch) == {second.id}


@pytest.mark.parametrize("report", ["finished_recving", "failed_recving"])
def test_an_aborted_receive_keeps_blocks_and_credit_until_its_report(build, report):
    sched, receive = build()
    first, second = receive(), receive()
    sched.extend([first, second])
    sched.schedule()
    assert sched.abort_request(first.id)
    batch, _ = sched.schedule()
    assert _received(batch) == set()
    assert first.block_table and not second.block_table
    assert sched.pd_admission.pending_states["cancel_draining"] == 1

    sched._update_from_kv_xfer_finished(KVConnectorOutput(**{report: {first.id}}))
    assert not first.block_table and not sched.pd_admission.pending
    batch, _ = sched.schedule()
    assert _received(batch) == {second.id}


@pytest.mark.parametrize("mode, kept", [("read", (0, 0)), ("write", (1, 2))])
def test_a_cached_prefix_is_charged_if_the_receive_rewrites_it(build, mode, kept):
    """A read writes it again, and a push skips it."""
    sched, receive = build(enable_prefix_caching=True, budget_blocks=5, mode=mode)
    cached = receive(12)
    sched.add(cached)
    sched.schedule()
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={cached.id}))
    sched.schedule()
    # D serves the prompt's first two blocks from its cache.
    assert sched.block_manager.can_allocate(receive(12)) == 2
    ahead, again = receive(8), receive(12)
    sched.extend([ahead, again])
    batch, _ = sched.schedule()
    # Of 2 and 3 blocks, the first 1 and 2 are D's own already.
    assert _received(batch) == {ahead.id, again.id}
    held = [set(seq.block_table) & set(cached.block_table) for seq in (ahead, again)]
    assert tuple(map(len, held)) == kept
    assert sched.pd_admission.pending_bytes == (5 - sum(kept)) * BLOCK_BYTES


def test_a_full_decode_pulls_the_next_receive_and_decodes_it_in_a_freed_slot(build):
    sched, receive = build(
        budget_blocks=8,
        policy={"num_reserved_decode_tokens": 8, "num_receives_ahead": 1},
        max_num_seqs=1,
    )
    first, second, third = (receive() for _ in range(3))
    sched.add(first)
    sched.schedule()
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={first.id}))
    sched.schedule()
    assert list(sched.running) == [first]
    sched.extend([second, third])
    batch, _ = sched.schedule()
    assert _received(batch) == {second.id} and not third.block_table
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={second.id}))
    batch, _ = sched.schedule()
    assert set(batch.req_ids) == {first.id}

    sched.running.remove(first)
    first.status = SequenceStatus.FINISHED
    sched.block_manager.deallocate(first)
    batch, _ = sched.schedule()
    assert set(batch.req_ids) == {second.id}
    assert _received(batch) == {third.id}


@pytest.mark.parametrize("report", ["finished_recving", "failed_recving"])
def test_an_aborted_receive_ahead_keeps_its_place_until_its_report(build, report):
    sched, receive = build(
        budget_blocks=8,
        policy={"num_reserved_decode_tokens": 8, "num_receives_ahead": 1},
        max_num_seqs=1,
    )
    first, second, third = (receive() for _ in range(3))
    sched.add(first)
    sched.schedule()
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={first.id}))
    sched.schedule()
    sched.extend([second, third])
    sched.schedule()
    assert sched.abort_request(second.id)
    batch, _ = sched.schedule()
    assert _received(batch) == set() and second.block_table
    sched._update_from_kv_xfer_finished(KVConnectorOutput(**{report: {second.id}}))
    batch, _ = sched.schedule()
    assert _received(batch) == {third.id} and not second.block_table


def test_a_producer_has_no_receives_to_admit(build):
    with pytest.raises(ValueError, match="Mooncake or MoRIIO consumer"):
        build(role="kv_producer")
