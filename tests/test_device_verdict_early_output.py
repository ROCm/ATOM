# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deferred DSpark decode's device verdict and early output.

* The Aiter builder takes the previous verdict on the device only for its own
  decode metadata on an eligible verify step; which steps are eligible (one
  engine or a DP-attention group). The shift itself:
  `tests/test_spec_decode_shift.py`.
* Early output takes the previous step's ids, logprobs and drafts from the same
  FIFO entries, in the same order, as the late path."""

from types import SimpleNamespace
from unittest import mock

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


@pytest.mark.parametrize(
    "q,eligible,mrope,own_stage,want",
    [
        (8, True, False, False, True),
        (1, True, False, False, False),  # no verify window
        (8, False, False, False, False),  # the runner's side says no
        (8, True, True, False, False),  # M-RoPE positions
        (8, True, False, True, False),  # a builder with its own decode metadata
    ],
)
def test_the_builder_consumes_the_device_verdict_only_for_its_own_metadata(
    m, q, eligible, mrope, own_stage, want
):
    base = m.aiter_attention.AiterAttentionMetadataBuilder
    cls = type("Own", (base,), {"stage_decode": lambda *a: None}) if own_stage else base
    builder = object.__new__(cls)
    builder.model_runner = SimpleNamespace(
        device_verdict_eligible=eligible, use_mrope=mrope
    )
    assert builder.consumes_device_verdict(None, q) is want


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


# ── which steps take the verdict on the device ──────────────────────────────


def _runner(m, monkeypatch, *, dp=4, pp=1, pcp=1, sp=False):
    monkeypatch.setattr(m.runner, "get_pcp_world_size", lambda: pcp)
    monkeypatch.setattr(m.runner, "sp_is_enabled", lambda: sp)
    monkeypatch.setattr(m.runner, "get_kvconnector", lambda: None)
    runner = object.__new__(m.runner.ModelRunner)
    runner.config = SimpleNamespace(
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )
    runner.tokenID_processor = SimpleNamespace(
        is_deferred_out=True, prev_batch=object(), prev_spec_counts_gpu=object()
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


@pytest.mark.parametrize("dp", [1, 4])
def test_a_dp_attention_decode_takes_the_verdict_on_the_device(m, monkeypatch, dp):
    """Each DP rank shifts its own requests (`_verdict_group`)."""
    runner = _runner(m, monkeypatch, dp=dp)
    assert runner._device_verdict_eligible(_decode(), _mode())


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


@pytest.mark.parametrize("dp, want", [(1, True), (4, False)])
def test_early_output_stays_one_engine(m, monkeypatch, dp, want):
    """Unchanged: the early output keeps `_single_group`."""
    assert _runner(m, monkeypatch, dp=dp)._early_output_step(_decode()) is want
