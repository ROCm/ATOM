# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for post-reply drafter overlap and DraftGraph 2-slot output ring."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.spec_decode.draft_graph import (
    DraftGraph,
    StagedInput,
    _alloc_ring_slot,
)


@pytest.fixture(scope="module")
def _engine_mods():
    with atom_without_aiter() as load:
        mr_mod = load("atom.model_engine.model_runner")
        ap_mod = load("atom.model_engine.async_proc")
        yield mr_mod, ap_mod


def _make_runner(
    runner_cls,
    *,
    post_reply_enabled: bool = True,
    is_deferred_out: bool = True,
    is_pd_producer: bool = False,
    final_chunk_ready=None,
    context_kv_only: bool = False,
    verify_scheduler=None,
    eplb_enable: bool = False,
    include_draft_layers: bool = False,
):
    runner = runner_cls.__new__(runner_cls)
    runner._async_io_post_reply_enabled = post_reply_enabled
    runner._deferred_draft_args = None
    runner._post_reply_work = None
    runner._bound_post_reply_draft = runner._run_post_reply_draft
    runner._final_chunk_ready = final_chunk_ready
    runner.profiler = None
    runner.config = SimpleNamespace(
        eplb_enable=eplb_enable,
        eplb_config=SimpleNamespace(include_draft_layers=include_draft_layers),
    )
    runner.tokenID_processor = SimpleNamespace(
        is_deferred_out=is_deferred_out,
        is_pd_producer=is_pd_producer,
        _skip_next_draft_recv=False,
    )
    runner.drafter = SimpleNamespace(
        context_kv_only=context_kv_only,
        verify_scheduler=verify_scheduler,
    )
    return runner


def test_post_reply_fires_after_primary_send_and_reuses_bound_method(
    _engine_mods, monkeypatch
):
    """In AsyncIOProc.busy_loop, _post_reply_work executes strictly after
    primary_output.send(out) and before the next RPC is dequeued, using a
    pre-bound method with no per-step closure allocation."""
    mr_mod, ap_mod = _engine_mods
    events: list[str] = []

    class _FakeSender:
        def send(self, obj):
            events.append(f"send:{obj}")

    runner = _make_runner(mr_mod.ModelRunner, post_reply_enabled=False)
    monkeypatch.setattr(mr_mod, "get_kvconnector", lambda: None)
    monkeypatch.setattr(
        mr_mod, "reset_forward_context", lambda: events.append("reset_ctx")
    )
    runner._record_forward_vars_event = lambda: events.append("fv_event")
    runner._record_kv_cache_ready = lambda batch: events.append(f"kv_ready:{batch.tag}")

    def _draft_or_commit(*args):
        assert runner.tokenID_processor._skip_next_draft_recv is True
        events.append(f"draft:{args[0].tag}")

    runner._draft_or_commit = _draft_or_commit

    def _forward(batch):
        assert runner._can_defer_post_reply_draft(batch) is True
        runner._deferred_draft_args = (batch, None, None, None, None)
        runner._post_reply_work = runner._bound_post_reply_draft
        events.append(f"forward_ret:{batch.tag}")
        return f"out:{batch.tag}"

    runner.forward = _forward
    runner.exit = lambda: events.append("exit")

    worker = ap_mod.AsyncIOProc.__new__(ap_mod.AsyncIOProc)
    worker.label = "test"
    worker.rank = 0
    worker._side_kv_error = None
    worker.primary_output = _FakeSender()
    worker.kv_output = None
    worker.rpc_output = None
    worker.all_ranks_barrier = None
    worker.runners = [runner]

    b0 = SimpleNamespace(tag="s0", total_seqs_num_prefill=0)
    b1 = SimpleNamespace(tag="s1", total_seqs_num_prefill=0)
    calls = iter([("forward", [b0]), ("forward", [b1]), ("exit", [])])
    worker.get_func = lambda: next(calls)

    worker.busy_loop()

    assert runner._async_io_post_reply_enabled is True
    assert events == [
        "forward_ret:s0",
        "send:out:s0",
        "draft:s0",
        "fv_event",
        "kv_ready:s0",
        "reset_ctx",
        "forward_ret:s1",
        "send:out:s1",
        "draft:s1",
        "fv_event",
        "kv_ready:s1",
        "reset_ctx",
        "exit",
    ]
    assert runner._post_reply_work is None
    assert runner._deferred_draft_args is None


def test_guard_disables_deferral_for_non_deferred_and_pd_producer(
    _engine_mods, monkeypatch
):
    """Deferral is disabled whenever is_deferred_out=False, on RapidServe, on
    any PD KV-producer, when _final_chunk_ready is present, on prefill steps
    with a KV-connector ready hook, when EPLB monitors draft layers, or when
    ATOM_POST_REPLY_DRAFTER=0."""
    mr_mod, _ = _engine_mods
    ModelRunner = mr_mod.ModelRunner
    RapidServeModelRunner = mr_mod.RapidServeModelRunner

    decode_batch = SimpleNamespace(total_seqs_num_prefill=0)
    prefill_batch = SimpleNamespace(total_seqs_num_prefill=2)

    monkeypatch.setattr(mr_mod, "get_kvconnector", lambda: None)
    monkeypatch.setenv("ATOM_POST_REPLY_DRAFTER", "1")

    # Happy path: non-producer decode & prefill without KV connector.
    ok_runner = _make_runner(ModelRunner)
    assert ok_runner._can_defer_post_reply_draft(decode_batch) is True
    assert ok_runner._can_defer_post_reply_draft(prefill_batch) is True

    # RapidServeModelRunner must stay inline.
    assert RapidServeModelRunner._supports_post_reply_draft is False
    assert (
        _make_runner(RapidServeModelRunner)._can_defer_post_reply_draft(decode_batch)
        is False
    )

    # EPLB monitoring draft layers must stay inline; EPLB without draft layers defers.
    assert (
        _make_runner(
            ModelRunner, eplb_enable=True, include_draft_layers=True
        )._can_defer_post_reply_draft(decode_batch)
        is False
    )
    assert (
        _make_runner(
            ModelRunner, eplb_enable=True, include_draft_layers=False
        )._can_defer_post_reply_draft(decode_batch)
        is True
    )

    # Non-deferred output must run inline.
    assert (
        _make_runner(ModelRunner, is_deferred_out=False)._can_defer_post_reply_draft(
            decode_batch
        )
        is False
    )
    # PD KV-producer must run inline (never race _record_kv_cache_ready).
    assert (
        _make_runner(ModelRunner, is_pd_producer=True)._can_defer_post_reply_draft(
            decode_batch
        )
        is False
    )
    assert (
        _make_runner(ModelRunner, final_chunk_ready={})._can_defer_post_reply_draft(
            decode_batch
        )
        is False
    )
    # context_kv_only or verify_scheduler must run inline.
    assert (
        _make_runner(ModelRunner, context_kv_only=True)._can_defer_post_reply_draft(
            decode_batch
        )
        is False
    )
    assert (
        _make_runner(
            ModelRunner, verify_scheduler=object()
        )._can_defer_post_reply_draft(decode_batch)
        is False
    )
    # Runner outside AsyncIOProc must run inline.
    assert (
        _make_runner(ModelRunner, post_reply_enabled=False)._can_defer_post_reply_draft(
            decode_batch
        )
        is False
    )

    # PD-decode consumer with connector: decode defers, local prefill stays inline.
    fake_conn = SimpleNamespace(record_kv_cache_ready=lambda req_ids: None)
    monkeypatch.setattr(mr_mod, "get_kvconnector", lambda: fake_conn)
    assert ok_runner._can_defer_post_reply_draft(decode_batch) is True
    assert ok_runner._can_defer_post_reply_draft(prefill_batch) is False

    # Env opt-out disables deferral.
    monkeypatch.setattr(mr_mod, "get_kvconnector", lambda: None)
    monkeypatch.setenv("ATOM_POST_REPLY_DRAFTER", "0")
    assert ok_runner._can_defer_post_reply_draft(decode_batch) is False


def test_post_reply_always_resets_forward_context_on_exception(
    _engine_mods, monkeypatch
):
    """If _draft_or_commit raises, finally still clears _skip_next_draft_recv
    and calls reset_forward_context() so forward context cannot leak."""
    mr_mod, _ = _engine_mods
    reset_calls: list[int] = []
    monkeypatch.setattr(mr_mod, "reset_forward_context", lambda: reset_calls.append(1))

    runner = _make_runner(mr_mod.ModelRunner)
    runner._deferred_draft_args = (SimpleNamespace(), None, None, None, None)

    def _boom(*args):
        raise RuntimeError("draft failure")

    runner._draft_or_commit = _boom
    runner._record_forward_vars_event = lambda: pytest.fail(
        "should not record fv event after draft failure"
    )
    runner._record_kv_cache_ready = lambda batch: pytest.fail(
        "should not record kv ready after draft failure"
    )

    with pytest.raises(RuntimeError, match="draft failure"):
        runner._bound_post_reply_draft()

    assert reset_calls == [1]
    assert runner.tokenID_processor._skip_next_draft_recv is False
    assert runner._deferred_draft_args is None


def test_draft_graph_two_slot_output_ring_alternates(req_graph_recordings):
    """Captured epilogue replays ping-pong between 2 pre-allocated ring slots
    (zero per-step .clone() allocations) while keeping model-owned buffers untouched."""
    pool_ids = torch.full((4, 3), 1, dtype=torch.int32)
    owned_conf = torch.zeros((4, 3), dtype=torch.float32)
    req_graph_recordings.owned.append(owned_conf)

    g = DraftGraph(
        forward=lambda running_bs, **rows: running_bs,
        epilogue=lambda out, running_bs, **rows: out,
        capture_epilogue=True,
        inputs={"row": StagedInput(dtype=torch.int32)},
    )
    config = dataclasses.make_dataclass("C", [("max_num_seqs", int)])(32)
    g.bind(config, torch.device("cpu"))

    req_graph_recordings.add(4, (pool_ids, owned_conf))
    clones = g._graph.allocated(4, (pool_ids, owned_conf))
    assert clones == (True, False)
    g._out_rings[4] = (
        _alloc_ring_slot((pool_ids, owned_conf), clones),
        _alloc_ring_slot((pool_ids, owned_conf), clones),
    )
    g._out_slot[4] = 0

    src = {"row": torch.zeros(4, dtype=torch.int32)}

    pool_ids.fill_(11)
    out0_ids, out0_conf = g.run(4, **g.stage(4, src))
    pool_ids.fill_(22)
    out1_ids, out1_conf = g.run(4, **g.stage(4, src))
    pool_ids.fill_(33)
    out2_ids, _ = g.run(4, **g.stage(4, src))

    # Slot 0 and Slot 1 are distinct storages; step 2 reuses Slot 0.
    assert out0_ids.data_ptr() != out1_ids.data_ptr()
    assert out2_ids.data_ptr() == out0_ids.data_ptr()
    # Model-owned output is handed back directly without copying.
    assert out0_conf is owned_conf
    assert out1_conf is owned_conf
    # Values copied accurately without clobbering the previous slot.
    assert out1_ids.tolist() == [[22, 22, 22]] * 4
    assert out2_ids.tolist() == [[33, 33, 33]] * 4

    # release_graphs clears the pre-allocated rings.
    g.release_graphs()
    assert g._out_rings == {}
    assert g._out_slot == {}
