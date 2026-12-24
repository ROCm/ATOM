# SPDX-License-Identifier: MIT
"""CPU regressions through the MoRIIO consumer and the real scheduler.

The transport is represented by terminal worker reports. Scheduler allocation,
PAGE ownership, STATE capacity, admission credits and metadata are real.
"""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs
from conftest import MockConfig

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.model_engine.state_runtime import StateRuntime, StateTransfer


@pytest.fixture
def moriio(monkeypatch):
    with atom_under_stubs() as load:
        module = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")
        monkeypatch.setattr(module, "get_ip", lambda: "127.0.0.1")
        monkeypatch.setattr(module, "get_open_port", lambda: 30000)
        yield module


@pytest.fixture
def build(monkeypatch, moriio, seq_factory):
    def make(
        *,
        options=None,
        prefix=False,
        incremental=True,
        mode="write",
        m3=False,
        state_slots=4,
        spec_tokens=3,
        **overrides,
    ):
        monkeypatch.setenv("ATOM_MORIIO_INCREMENTAL_PUSH", str(int(incremental)))
        monkeypatch.setenv("ATOM_MORIIO_INCREMENTAL_PUSH_ALL", "0")
        monkeypatch.setenv("ATOM_MORIIO_VERIFY", "0")
        config = MockConfig(
            num_kvcache_blocks=64,
            pool_entry_bytes={"kv": 1024},
            pool_entries_per_req={"kv": 0},
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
            enable_prefix_caching=prefix,
            kv_transfer_config={
                "kv_connector": "moriio",
                "kv_role": "kv_consumer",
                "moriio_backend": "fabric" if mode == "write" else "rdma",
                "moriio_mode": mode,
                "handshake_port": 6301,
                "pd_admission": options
                if options is not None
                else {"enabled": True, "max_pending_kv_bytes": 2048},
            },
        )
        runtime = None
        if m3:
            config.speculative_config = SimpleNamespace(
                draft_model_hf_config=SimpleNamespace(
                    architectures=["DSparkMiniMaxDraftModel"],
                    sliding_window=16,
                    num_key_value_heads=4,
                ),
                num_speculative_tokens=spec_tokens,
                use_dspark=lambda: True,
            )
            config.dspark = SimpleNamespace(draft_window_state=True)
            config.hf_config = SimpleNamespace(
                architectures=["MiniMaxM3ForCausalLM"],
                model_type="minimax_m3",
                num_hidden_layers=4,
            )
            config.pool_entries = {"state": state_slots}
            config.pool_entry_bytes["state"] = 5120
            config.pool_entries_per_req["state"] = 1
            config.state_checkpoint_interval_tokens = -1
            config.state_rebuild = StateRebuild(tokens=48, resume_read_tokens=40)
            spec = PagedStateCheckpointSpec(
                1024, 5120, "dspark-window-test", image_bytes=5120
            )
            runtime = StateRuntime(
                transfer=StateTransfer.copy(spec.layout_id), checkpoint_spec=spec
            )
        for name, value in overrides.items():
            setattr(config, name, value)
        connector = moriio.MoRIIOConnectorScheduler(config)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector", lambda *args: connector
        )
        sched = Scheduler(config, state_runtime=runtime) if m3 else Scheduler(config)
        assert sched.block_manager._kv_connector is connector

        def request(tokens=8):
            seq = seq_factory(list(range(tokens)), has_per_req_cache=m3)
            seq.kv_transfer_params = {
                "do_remote_prefill": True,
                "transfer_id": f"p-{seq.id}",
                "remote_block_ids": list(range((tokens + 3) // 4)),
                "block_size": 4,
                "dcp_size": 1,
                "remote_host": "127.0.0.1",
                "remote_port": 30000,
                "remote_handshake_port": 30000,
                "tp_size": 1,
                "remote_pp_size": 2,
                "first_token_id": 42,
            }
            if m3:
                seq.kv_transfer_params["remote_slot_index"] = 0
            return seq

        return sched, request

    return make


def terminal(seq, *, success=True):
    field = "finished_recving" if success else "failed_recving"
    return KVConnectorOutput(**{field: {str(seq.id)}})


@pytest.mark.parametrize("mode", ["write", "read"])
def test_ready_credit_lasts_until_first_scheduled_decode(build, mode):
    sched, request = build(mode=mode)
    a, b = request(), request()
    sched.extend([a, b])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id}
    assert not b.block_table
    assert sched.pd_admission.pending_bytes == 2048
    sched._update_from_kv_xfer_finished(terminal(a))
    assert sched.pd_admission.pending[str(a.id)].ready
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    assert not b.block_table
    assert not sched.pd_admission.pending
    assert a.block_table
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}
    assert a.id in batch.req_ids
    assert sched.total_preemptions == 0


@pytest.mark.parametrize("reject_at", ["record_allocation", "allocate"])
def test_failed_allocation_takes_no_credit_and_retry_commits_once(
    build, monkeypatch, reject_at
):
    sched, request = build()
    seq = request()
    bm, policy, connector = sched.block_manager, sched.pd_admission, sched.kv_connector
    original = getattr(bm, reject_at)
    events = []
    original_commit = policy.commit
    original_notify = connector.update_state_after_alloc

    def commit(candidate, plan):
        events.append("commit")
        assert candidate.block_table
        assert not connector._reqs_need_recv
        original_commit(candidate, plan)

    def notify(candidate):
        events.append("notify")
        assert str(candidate.id) in policy.pending
        original_notify(candidate)

    monkeypatch.setattr(policy, "commit", commit)
    monkeypatch.setattr(connector, "update_state_after_alloc", notify)
    monkeypatch.setattr(bm, reject_at, lambda *args, **kwargs: False)
    sched.add(seq)
    sched.schedule()
    assert not seq.block_table
    assert not policy.pending and policy.pending_bytes == 0
    assert not connector._reqs_need_recv
    assert seq.kv_transfer_params["do_remote_prefill"]
    assert events == []
    monkeypatch.setattr(bm, reject_at, original)
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {seq.id}
    assert events == ["commit", "notify"]
    assert policy.pending_bytes == 2048
    assert len(policy.pending) == 1


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("m3", [False, True])
def test_published_cancel_holds_page_state_and_credit_until_terminal(
    build, success, m3
):
    sched, request = build(m3=m3, state_slots=1)
    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    pages, state_slot = list(a.block_table), a.state_slot
    free_before = sched.block_manager.kv.num_free
    assert sched.abort_request(a.id)
    assert sched.pd_admission.pending[str(a.id)].cancelled
    sched.schedule()
    assert list(a.block_table) == pages and a.state_slot == state_slot
    assert sched.block_manager.kv.num_free == free_before
    assert not b.block_table and sched.pd_admission.pending_bytes == 2048
    sched._update_from_kv_xfer_finished(terminal(a, success=success))
    assert not a.block_table and not sched.pd_admission.pending
    if m3:
        assert a.state_slot == -1
    sched.schedule()
    assert b.block_table
    if m3:
        assert b.state_slot == state_slot
    # Repeated or reordered reports for A cannot retire B's allocation.
    b_pages = list(b.block_table)
    sched._update_from_kv_xfer_finished(terminal(a, success=not success))
    assert set(sched.pd_admission.pending) == {str(b.id)}
    assert list(b.block_table) == b_pages


def test_cancel_before_metadata_dispatch_releases_immediately(build, monkeypatch):
    sched, request = build()
    seq = request()
    connector = sched.kv_connector
    original_build = connector.build_connector_meta

    def abort_before_build():
        assert seq.id in connector._reqs_need_recv
        assert str(seq.id) in sched.pd_admission.pending
        assert sched.abort_request(seq.id)
        return original_build()

    monkeypatch.setattr(connector, "build_connector_meta", abort_before_build)
    sched.add(seq)
    batch, _ = sched.schedule()
    assert not batch.connector_meta_output.reqs_to_recv
    release = batch.connector_meta_output.reqs_to_release[seq.id]
    assert not release.local_block_ids
    assert not seq.block_table
    assert not sched.pd_admission.pending
    assert sched.block_manager.kv.num_free == 64


@pytest.mark.parametrize(
    "mode,incremental,offset",
    [("write", True, 4), ("write", False, 0), ("read", True, 0)],
)
def test_shared_prefix_and_metadata_charge_the_same_private_suffix(
    build, seq_factory, mode, incremental, offset
):
    sched, request = build(
        mode=mode,
        incremental=incremental,
        prefix=True,
        options={"enabled": True, "max_pending_kv_bytes": 32768},
    )
    bm = sched.block_manager
    holder = seq_factory(list(range(16)))
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_tokens)
    a, b = request(20), request(20)
    sched.extend([a, b])
    batch, _ = sched.schedule()
    metas = batch.connector_meta_output.reqs_to_recv
    assert set(metas) == {a.id, b.id}
    suffixes = []
    for seq in (a, b):
        meta = metas[seq.id]
        assert meta.num_computed_blocks == offset
        assert seq.block_table[:offset] == holder.block_table[:offset]
        suffix = seq.block_table[offset:]
        assert set(suffix).isdisjoint(holder.block_table)
        assert all(bm.kv.block(page).hash == -1 for page in suffix)
        assert sched.pd_admission.pending[str(seq.id)].blocks == frozenset(suffix)
        suffixes.append(set(suffix))
    assert suffixes[0].isdisjoint(suffixes[1])
    assert sched.pd_admission.pending_bytes == 2 * (5 - offset) * 1024
    expected_refs = 3 if offset else 1
    assert all(
        bm.kv.block(page).ref_count == expected_refs for page in holder.block_table
    )
    sched._update_from_kv_xfer_finished(terminal(a))
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    assert sched.pd_admission.pending_bytes == (5 - offset) * 1024
    assert all(
        bm.kv.block(page).ref_count == expected_refs for page in holder.block_table
    )


def test_m3_state_capacity_is_hard_even_with_spare_page_credit(build):
    sched, request = build(
        m3=True,
        state_slots=1,
        options={"enabled": True, "max_pending_kv_bytes": 65536},
    )
    a, b = request(), request()
    sched.extend([a, b])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id}
    assert a.state_slot >= 0 and b.state_slot == -1
    assert not b.block_table
    # Checkpoint PAGE storage has one reserved null page.
    assert sched.block_manager.kv.num_free == 61
    assert sched.pd_admission.pending_bytes == 2048
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 0}
    sched._update_from_kv_xfer_finished(terminal(a, success=False))
    assert not a.block_table and a.state_slot == -1
    assert not sched.pd_admission.pending
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}
    assert b.state_slot >= 0


def test_m3_checkpoint_coordinator_keeps_incremental_kv_prefix(build):
    sched, request = build(m3=True, prefix=True)
    bm = sched.block_manager
    assert bm.paged_state_checkpoints is not None
    holder = request(16)
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.register_received_prefix(holder)
    seq = request(20)
    assert bm.receives_state_whole(seq)
    sched.add(seq)
    batch, _ = sched.schedule()
    meta = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert meta.num_computed_blocks == 4
    assert meta.local_block_ids[:4] == list(holder.block_table[:4])
    assert seq.state_slot >= 0 and seq.state_slot != holder.state_slot
    assert seq.kv_transfer_params["local_slot_index"] == seq.state_slot
    assert not bm.paged_state_checkpoints.restore_queued_for(seq.state_slot)
    assert sched.pd_admission.pending_bytes == 1024
    assert sched.pd_admission.pending[str(seq.id)].blocks == frozenset(
        seq.block_table[4:]
    )


@pytest.mark.parametrize(
    "pages,reserve,ready_runs,admitted,preemptions",
    [
        (5, None, False, True, 1),
        (6, None, True, True, 0),
        (5, 2, True, False, 0),
        (6, 2, True, False, 0),
        (7, 2, True, True, 0),
    ],
)
def test_mixed_disabled_decode_growth_needs_an_explicit_token_reserve(
    build, pages, reserve, ready_runs, admitted, preemptions
):
    options = {"enabled": True, "max_pending_kv_bytes": 65536}
    if reserve is not None:
        options["num_reserved_decode_tokens"] = reserve
    sched, request = build(
        num_kvcache_blocks=pages,
        enable_mixed_prefill_decode=False,
        options=options,
    )
    a, b = request(), request(12)
    sched.add(a)
    sched.schedule()
    sched._update_from_kv_xfer_finished(terminal(a))
    sched.add(b)
    batch, _ = sched.schedule()
    # A byte cap by itself admits B into all three free pages of a five-page
    # pool. Protecting growth is opt-in, including with mixed scheduling off.
    # The two-token reserve covers A's first decode and B's later growth.
    assert (a.id in batch.req_ids) is ready_runs
    assert bool(b.block_table) is admitted
    assert len(a.block_table) == (3 if ready_runs else 0)
    assert sched.total_preemptions == preemptions


@pytest.mark.parametrize("pages,admitted", [(8, False), (9, True)])
def test_mixed_disabled_ready_pending_and_draft_reserve_count_once(
    build, pages, admitted
):
    sched, request = build(
        num_kvcache_blocks=pages,
        enable_mixed_prefill_decode=False,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            use_dspark=lambda: True,
            draft_model_hf_config=None,
        ),
        options={"enabled": True, "num_reserved_decode_tokens": 8},
    )
    a, b = request(), request()
    sched.add(a)
    sched.schedule()
    assert len(a.block_table) == 2
    sched._update_from_kv_xfer_finished(terminal(a))
    sched.add(b)
    # Promotion appends T0 and three verify placeholders to A. Its current
    # length is then 12, and the eight-token growth reserve reaches five
    # pages. B needs two prompt pages and two growth pages. Nine fit exactly.
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    assert len(a.block_table) == 4
    assert bool(b.block_table) is admitted
    if admitted:
        assert len(b.block_table) == 2
        sched._update_from_kv_xfer_finished(terminal(b))
        batch, _ = sched.schedule()
        assert b.id in batch.req_ids
        assert sched.block_manager.draft_writes_allocated(b)
    assert sched.total_preemptions == 0


@pytest.mark.parametrize("reserve", [15, 16])
def test_m3_k7_reserve_covers_first_decode_reach(build, reserve):
    options = {
        "enabled": True,
        "max_pending_kv_fraction": 0.15,
        "num_reserved_decode_tokens": reserve,
    }
    if reserve == 15:
        with pytest.raises(ValueError, match="at least the 16 tokens"):
            build(m3=True, spec_tokens=7, options=options)
        return
    sched, request = build(m3=True, spec_tokens=7, options=options)
    assert sched.pd_admission.first_decode_tokens == 16
    assert sched.pd_admission.max_bytes == int(64 * 1024 * 0.15)
    seq = request()
    sched.add(seq)
    sched.schedule()
    sched._update_from_kv_xfer_finished(terminal(seq))
    batch, _ = sched.schedule()
    assert seq.id in batch.req_ids
    assert sched.block_manager.draft_writes_allocated(seq)
    assert sched.total_preemptions == 0


def test_ready_promoted_but_unscheduled_keeps_credit_until_abort(build):
    sched, request = build()
    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    sched._update_from_kv_xfer_finished(terminal(a))
    sched.mtp_k, sched.use_spec, sched.max_num_batched_tokens = 4, True, 4
    batch, _ = sched.schedule()
    assert a.status == SequenceStatus.RUNNING and not batch.req_ids
    assert set(sched.pd_admission.pending) == {str(a.id)}
    assert not b.block_table
    assert sched.abort_request(a.id)
    finished = sched.postprocess(
        [], ScheduledBatchOutput([], [], None, None, None), batch=batch
    )
    assert finished == [a]
    assert not a.block_table and not sched.pd_admission.pending
