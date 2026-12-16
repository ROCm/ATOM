# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deferred DSpark decode's device verdict and early output.

* The Aiter builder takes the previous verdict on the device only for its own
  decode metadata on an eligible verify step, and shifts only the step that
  said so; which steps are eligible (`ATOM_M3_DEVICE_VERDICT`, one engine or a
  DP-attention group, a whole-forward graph, the one status the host would
  receive). The shift itself: `tests/test_spec_decode_shift.py`.
* Under DP attention each rank decides alone (no collective): a rank with
  carried requests shifts them, a dummy or idle rank does not, and the step's
  status is still taken (after the launch) on every rank.
* Early output (`ATOM_DSPARK_EARLY_OUTPUT`) takes the previous step's ids,
  logprobs and drafts from the same FIFO entries, in the same order, as the
  late path."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            aiter_attention=load("atom.model_ops.attentions.aiter_attention"),
        )


def _builder(m, cls=None, *, eligible=True, mrope=False):
    builder = object.__new__(cls or m.aiter_attention.AiterAttentionMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        device_verdict_eligible=eligible, use_mrope=mrope
    )
    return builder


@pytest.mark.parametrize(
    "q,eligible,mrope,own_stage,state_owner,want",
    [
        (8, True, False, False, None, True),
        (1, True, False, False, None, False),  # no verify window
        (8, False, False, False, None, False),  # the runner's side says no
        (8, True, True, False, None, False),  # M-RoPE positions
        (8, True, False, True, None, False),  # its own decode metadata
        # a draft window kept as state stages its ring slots from the host
        # positions (`DraftWindowStateBuilder.stage_step`)
        (8, True, False, False, object(), False),
    ],
)
def test_the_builder_consumes_the_device_verdict_only_for_its_own_metadata(
    m, q, eligible, mrope, own_stage, state_owner, want
):
    base = m.aiter_attention.AiterAttentionMetadataBuilder
    cls = type("Own", (base,), {"stage_decode": lambda *a: None}) if own_stage else base
    builder = _builder(m, cls, eligible=eligible, mrope=mrope)
    builder.state_owner = state_owner
    assert builder.consumes_device_verdict(None, q) is want
    # The step's answer is what `finish_decode` shifts by.
    assert builder._device_verdict_step is want


def test_finish_decode_shifts_only_the_step_that_consumed_and_only_once(m, monkeypatch):
    """A step that said no (a prefill, an eager decode, a dummy) is never
    shifted, whatever ran before it; the answer is taken once."""
    base = m.aiter_attention.AiterAttentionMetadataBuilder
    shifted = []
    monkeypatch.setattr(
        base, "_shift_to_device_verdict", lambda self, *a: shifted.append(a)
    )
    # Past the shift, `finish_decode` builds the rest of the metadata: off here.
    monkeypatch.setattr(
        m.aiter_attention.CommonAttentionBuilder,
        "finish_decode",
        lambda *a, **k: None,
    )
    builder = _builder(m)
    builder.block_size = 16
    builder._dense_decode_metadata_read = False
    builder._has_sparse_attention = False
    batch = SimpleNamespace(total_seqs_num_decode=3)
    attn = SimpleNamespace(max_seqlen_k=64)

    assert builder.consumes_device_verdict(batch, 8)
    builder.finish_decode(batch, attn, 4, 32, 8)
    builder.finish_decode(batch, attn, 4, 32, 8)  # a second build: not again
    assert shifted == [(attn, 3, 4, 8)]

    builder.model_runner.device_verdict_eligible = False
    assert not builder.consumes_device_verdict(batch, 8)
    builder.finish_decode(batch, attn, 4, 32, 8)
    assert len(shifted) == 1


class _FakeGpuTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device, non_blocking=False):
        return self.values.clone()


@pytest.fixture
def processor(monkeypatch, m):
    original_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, pin_memory=False, **k: original_empty(*a, **k)
    )
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: mock.MagicMock())
    p = object.__new__(m.runner.tokenIDProcessor)
    p.async_copy_stream = mock.Mock()
    p._output_request_capacity = 4
    p.num_spec_tokens = 2
    p.is_deferred_out = True
    p.clean()
    return p


def _step(p, batch, ids, drafts, early):
    """One deferred step's report: (ids by request, drafts), early or late."""
    if early:
        got = p.take_deferred_output()
    report = p.prepare_sampled_ids(batch, _FakeGpuTensor(ids), mock.Mock())
    got_drafts = p.prepare_draft_ids(batch, drafts)
    if early:
        assert (report[0], got_drafts) == (got[0], got[2])
        assert p._early_taken is None
    return report[0], got_drafts.tolist()


@pytest.mark.parametrize("early", [False, True])
def test_early_output_reports_what_the_late_path_does(processor, early):
    b1 = SimpleNamespace(req_ids=[5, 6], return_logprobs=None)
    b2 = SimpleNamespace(req_ids=[5, 6], return_logprobs=None)
    b3 = SimpleNamespace(req_ids=[6], return_logprobs=None)
    d1 = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    d2 = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
    d3 = torch.tensor([[11, 12]], dtype=torch.int32)
    assert _step(processor, b1, torch.tensor([30, 40]), d1, False) == ({}, [])
    # step 2 reports step 1's ids and drafts; step 3 step 2's
    ids, drafts = _step(processor, b2, torch.tensor([31, 41]), d2, early)
    assert ids == {5: (30,), 6: (40,)} and drafts == [[1, 2], [3, 4]]
    ids, drafts = _step(processor, b3, torch.tensor([42]), d3, early)
    assert ids == {5: (31,), 6: (41,)} and drafts == [[7, 8], [9, 10]]


def test_the_spec_status_queue_counts_what_it_holds(processor):
    """`pending`: what `_device_verdict_eligible` checks before it lets the
    device's counts stand for the host's."""
    queue = processor.spec_status_queue
    assert queue.pending == 0
    queue.send(torch.zeros(2, 3, dtype=torch.int32))
    assert queue.pending == 1
    queue.send(torch.zeros(2, 1, dtype=torch.int32))
    assert queue.pending == 2
    queue.receive()
    assert queue.pending == 1


# ── which steps take the verdict on the device ──────────────────────────────


def _runner(
    m, monkeypatch, *, dp=4, pp=1, pcp=1, sp=False, on=True, dv_dp=True, pending=1
):
    monkeypatch.setattr(m.runner, "get_pcp_world_size", lambda: pcp)
    monkeypatch.setattr(m.runner, "sp_is_enabled", lambda: sp)
    monkeypatch.setattr(m.runner, "get_kvconnector", lambda: None)
    runner = object.__new__(m.runner.ModelRunner)
    runner.config = SimpleNamespace(
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )
    runner._device_verdict_on = on
    runner._device_verdict_dp = on and dv_dp
    runner._early_output_on = on
    runner.tokenID_processor = SimpleNamespace(
        is_deferred_out=True,
        prev_batch=object(),
        prev_spec_counts_gpu=object(),
        spec_status_queue=SimpleNamespace(pending=pending),
    )
    runner.drafter = SimpleNamespace(is_block_drafter=True)
    runner._tr_hybrid_active = lambda: False
    return runner


def _decode(**kw):
    batch = {
        "is_dummy_run": False,
        "total_seqs_num_prefill": 0,
        "total_seqs_num_decode": 13,
        "structured_requests": None,
    }
    batch.update(kw)
    return SimpleNamespace(**batch)


def _mode(**kw):
    mode = {"use_cudagraph": True, "ubatch_slices": None}
    mode.update(kw)
    return SimpleNamespace(**mode)


@pytest.mark.parametrize("dp", [1, 4, 8])
def test_a_dp_attention_decode_takes_the_verdict_on_the_device(m, monkeypatch, dp):
    """Each DP rank shifts its own requests (`_verdict_group`)."""
    runner = _runner(m, monkeypatch, dp=dp)
    assert runner._device_verdict_eligible(_decode(), _mode())


def test_the_flag_off_takes_it_on_time(m, monkeypatch):
    """`ATOM_M3_DEVICE_VERDICT=0` / `ATOM_DSPARK_EARLY_OUTPUT=0`: every step
    as on the base."""
    runner = _runner(m, monkeypatch, on=False)
    assert not runner._device_verdict_eligible(_decode(), _mode())
    assert not runner._early_output_step(_decode())


@pytest.mark.parametrize("dp, want", [(1, True), (4, False)])
def test_by_default_only_one_engine_takes_it_on_the_device(m, monkeypatch, dp, want):
    """`ATOM_M3_DEVICE_VERDICT` unset: the one-engine decode the C4 build was
    measured on; a DP-attention group asks for it with ``=1``."""
    runner = _runner(m, monkeypatch, dp=dp, dv_dp=False)
    assert runner._device_verdict_eligible(_decode(), _mode()) is want


@pytest.mark.parametrize(
    "raw, on, dp",
    [(None, True, False), ("1", True, True), ("0", False, False), ("", True, False)],
)
def test_the_device_verdict_env_reads_three_ways(monkeypatch, raw, on, dp):
    from atom.utils import envs

    if raw is None:
        monkeypatch.delenv("ATOM_M3_DEVICE_VERDICT", raising=False)
    else:
        monkeypatch.setenv("ATOM_M3_DEVICE_VERDICT", raw)
    value = envs.ATOM_M3_DEVICE_VERDICT
    assert (value is not False, value is True) == (on, dp)


@pytest.mark.parametrize("raw, want", [(None, True), ("0", False), ("1", True)])
def test_early_output_is_on_by_default(monkeypatch, raw, want):
    from atom.utils import envs

    if raw is None:
        monkeypatch.delenv("ATOM_DSPARK_EARLY_OUTPUT", raising=False)
    else:
        monkeypatch.setenv("ATOM_DSPARK_EARLY_OUTPUT", raw)
    assert envs.ATOM_DSPARK_EARLY_OUTPUT is want


@pytest.mark.parametrize("pending", [0, 2])
def test_a_status_the_device_does_not_hold_takes_it_on_time(m, monkeypatch, pending):
    """The host receives the queue's OLDEST status, the device holds the
    LAST one sent: they are one only when exactly one is pending."""
    runner = _runner(m, monkeypatch, pending=pending)
    assert not runner._device_verdict_eligible(_decode(), _mode())


@pytest.mark.parametrize("kw", [{"pp": 2}, {"pcp": 2}, {"sp": True}])
def test_pp_pcp_and_sp_take_it_on_time(m, monkeypatch, kw):
    runner = _runner(m, monkeypatch, **kw)
    assert not runner._device_verdict_eligible(_decode(), _mode())


@pytest.mark.parametrize(
    "batch_kw, mode_kw",
    [
        # a DP rank with nothing scheduled runs a dummy step
        ({"is_dummy_run": True}, {}),
        ({"total_seqs_num_decode": 0}, {}),
        ({"total_seqs_num_prefill": 1}, {}),
        ({"structured_requests": [object()]}, {}),
        # an eager step (a DP peer prefills): host lengths reach a kernel
        ({}, {"use_cudagraph": False}),
        # TBO decode lays its metadata out per micro-batch
        ({}, {"ubatch_slices": (object(), object())}),
    ],
)
def test_other_steps_take_it_on_time(m, monkeypatch, batch_kw, mode_kw):
    runner = _runner(m, monkeypatch)
    assert not runner._device_verdict_eligible(_decode(**batch_kw), _mode(**mode_kw))


def test_nothing_to_shift_by_takes_it_on_time(m, monkeypatch):
    runner = _runner(m, monkeypatch)
    runner.tokenID_processor.prev_batch = None  # a consumer's first decode
    assert not runner._device_verdict_eligible(_decode(), _mode())
    runner = _runner(m, monkeypatch)
    runner.tokenID_processor.prev_spec_counts_gpu = None
    assert not runner._device_verdict_eligible(_decode(), _mode())


def test_a_token_graph_hybrid_takes_it_on_time(m, monkeypatch):
    """Region graphs run attention eagerly, reading the host's lengths."""
    runner = _runner(m, monkeypatch)
    runner._tr_hybrid_active = lambda: True
    assert not runner._device_verdict_eligible(_decode(), _mode())


@pytest.mark.parametrize("dp, want", [(1, True), (4, False)])
def test_early_output_stays_one_engine(m, monkeypatch, dp, want):
    """Unchanged: the early output keeps `_single_group`."""
    assert _runner(m, monkeypatch, dp=dp)._early_output_step(_decode()) is want


def test_early_output_skips_a_step_override(m, monkeypatch):
    """A step override settles its ids just before they leave (`postprocess`)."""
    runner = _runner(m, monkeypatch, dp=1)
    runner._settle_outputs = lambda deferred: None
    assert not runner._early_output_step(_decode())


# ── one DP-attention step, rank by rank ─────────────────────────────────────


def test_dp_ranks_decide_alone(m, monkeypatch):
    """A DP-attention step's ranks agree on the graph (`ForwardMode.decide`)
    and nothing else here: a rank carrying requests takes the verdict on the
    device, a dummy rank and a rank whose requests are all new take it on time,
    and none of them runs a collective to decide."""
    collectives = []
    monkeypatch.setattr(
        torch.distributed, "all_gather", lambda *a, **k: collectives.append(a)
    )
    mode = _mode()  # the group's graph replay, the same on every rank
    carried = _runner(m, monkeypatch, dp=4)
    dummy = _runner(m, monkeypatch, dp=4)
    fresh = _runner(m, monkeypatch, dp=4)
    fresh.tokenID_processor.prev_batch = None
    assert carried._device_verdict_eligible(_decode(), mode)
    assert not dummy._device_verdict_eligible(
        _decode(is_dummy_run=True, total_seqs_num_decode=0), mode
    )
    assert not fresh._device_verdict_eligible(_decode(), mode)
    assert collectives == []


def test_the_device_verdict_line_is_logged_once_then_counted(m, monkeypatch):
    """`device verdict: on` at the first step served, then a coverage line
    every `_DV_REPORT_STEPS` decode steps; dummies are not counted."""
    monkeypatch.setattr(m.runner, "_DV_REPORT_STEPS", 3)
    lines = []
    monkeypatch.setattr(m.runner.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    runner = _runner(m, monkeypatch)
    runner.label = "R0"
    runner._note_device_verdict(_decode(), False, 8)
    runner._note_device_verdict(_decode(is_dummy_run=True), True, 8)
    runner._note_device_verdict(_decode(), True, 8)
    runner._note_device_verdict(_decode(), True, 8)
    runner._note_device_verdict(_decode(), True, 8)
    assert [line.split(": ", 1)[1].split(" --")[0] for line in lines] == [
        "device verdict: on",
        "device verdict: 2 of the last 3 decode steps",
    ]


# ── the shift's inputs, as the builder hands them over ──────────────────────


def test_the_builder_shifts_by_the_previous_rows_rejected_counts(m, monkeypatch):
    """`_shift_to_device_verdict` hands the kernel the rejected row of the
    counts the previous step sent (`prev_spec_counts_gpu[1]`), this step's
    `decode_src`, its requests and the builder's widest q (one compile for
    every DSpark q bucket); it shifts nothing when no request was carried."""
    import atom.model_ops.spec_decode_shift as shift_mod

    calls = []
    monkeypatch.setattr(
        shift_mod, "shift_decode_metadata", lambda **kw: calls.append(kw)
    )
    builder = _builder(m)
    builder.max_bs = 64
    builder.block_size = 16
    counts = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    var = {
        "cu_seqlens_q": SimpleNamespace(gpu="cu"),
        "positions": SimpleNamespace(gpu="pos"),
        "max_qlen": 8,
    }
    tp = SimpleNamespace(
        _status_locs=SimpleNamespace(deferred_curr=np.array([0, 2])),
        spec_status_owed=True,
        decode_src=SimpleNamespace(gpu="src"),
        prev_spec_counts_gpu=counts,
    )
    builder.model_runner = SimpleNamespace(
        tokenID_processor=tp, forward_vars=var, block_size=128
    )
    attn = SimpleNamespace(
        block_tables="bt", context_lens="ctx", slot_mapping="slots", kv_indptr="ip"
    )
    builder._shift_to_device_verdict(attn, 3, 4, 4)
    (kw,) = calls
    assert torch.equal(kw.pop("rejected"), counts[1])
    assert kw == {
        "decode_src": "src",
        "cu_seqlens_q": "cu",
        "block_tables": "bt",
        "context_lens": "ctx",
        "positions": "pos",
        "slot_mapping": "slots",
        "kv_indptr": "ip",
        "bs": 3,
        "running_bs": 4,
        "max_q": 8,  # the builder's widest q, not this step's 4
        "max_bs": 64,
        "page_size": 128,
        "kv_block_size": 16,
    }
    tp._status_locs = SimpleNamespace(deferred_curr=np.array([], dtype=np.intp))
    builder._shift_to_device_verdict(attn, 3, 4, 4)
    assert len(calls) == 1
