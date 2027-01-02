# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ``StepOverrideModel`` contract on the runner: one-time runner binding,
the optional ``prepare_step`` hook (skipping or keeping the production input
staging), and a served step's ``served_draft_ids`` bypassing the drafter's
``compute_draft_kv`` / ``propose``."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

from atom.mono.runtime.step_override import StepOverrideModel


@pytest.fixture(scope="module")
def mod():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


class _PlainOverride(StepOverrideModel):
    pass


class _PrepOverride(StepOverrideModel):
    def __init__(self):
        self.runner = None
        self.prepared = None

    def bind_runner(self, runner) -> None:
        self.runner = runner

    def prepare_step(self, batch, forward_mode):
        return self.prepared


def _runner(mod):
    runner = object.__new__(mod.ModelRunner)
    runner.device = torch.device("cpu")
    return runner


def test_default_contract_methods_are_noops():
    model = _PlainOverride()
    runner = object()
    assert model.bind_runner(runner) is None
    assert model.prepare_step(object(), object()) is None
    assert model.startup(object(), object()) is None
    assert model.settle_outputs(False) is None
    with pytest.raises(NotImplementedError):
        model.step_override(None, 1, None)


def test_bind_step_override_binds_runner_once_and_hook_only_when_overridden(mod):
    runner = _runner(mod)
    plain = _PlainOverride()
    plain.bound = []
    plain.bind_runner = lambda r: plain.bound.append(r)
    runner.model = plain
    mod.ModelRunner._bind_step_override(runner)
    assert plain.bound == [runner]
    assert runner._prepare_step is None

    custom = _PrepOverride()
    runner.model = custom
    mod.ModelRunner._bind_step_override(runner)
    assert custom.runner is runner
    assert runner._prepare_step == custom.prepare_step


def _prepare_runner(mod, *, prepare_step):
    mode = SimpleNamespace(
        sync=SimpleNamespace(any_rank_has_prefill=False),
        is_prefill=False,
        running_bs=1,
        running_tokens=8,
        decode_ubatch_slices=None,
        max_seqlen_q=8,
        ubatch_slices=None,
        pcp_groups=None,
        scheduled_bs=1,
        scheduled_tokens=8,
        running_tokens_are_unified=True,
        use_cudagraph=True,
    )
    runner = object.__new__(mod.ModelRunner)
    runner._dspark_apply_q_bucket = lambda b: None
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_dwdp=False,
        kv_transfer_config=None,
    )
    runner.enforce_eager = False
    runner.graphs_off = False
    runner.capture_sizes_np = np.array([1], np.int64)
    runner.running_tokens_per_dp_rank = np.zeros(1, np.int64)
    runner.tbo_decode_graphs = False
    runner._local_tbo_eligibility = lambda b: (False, False, 0, 0)
    runner._producer_graph_shapes = lambda: None
    runner._cut_ubatches = lambda m, b: m
    runner.prepare_sample = mock.Mock(return_value=(None, None, None, True, False))
    runner.prepare_inputs = mock.Mock()
    runner.tokenID_processor = SimpleNamespace(
        prepare_input_ids=mock.Mock(return_value="ids"),
        is_deferred_out=False,
    )
    runner.attn_metadata_builder = SimpleNamespace(
        step_needs_eager=lambda b: False,
        query_lengths=lambda *a: (None, False),
        prepare_query_metadata=mock.Mock(return_value={}),
        consumes_device_verdict=mock.Mock(return_value=False),
        settles_spec_status=lambda *a: False,
        take_spec_status=mock.Mock(),
    )
    runner.h2d_groups = {"token_inputs": SimpleNamespace(set_counts=lambda c: None)}
    runner._prepare_step = prepare_step
    return runner, mode


def test_prepare_model_uses_override_tuple_and_skips_stock_staging(monkeypatch, mod):
    prepared = (torch.zeros(8), None, None, None, True, False)
    runner, mode = _prepare_runner(mod, prepare_step=lambda batch, fm: prepared)
    monkeypatch.setattr(mod, "ForwardMode", SimpleNamespace(decide=lambda **_: mode))
    out = mod.ModelRunner.prepare_model(
        runner, SimpleNamespace(num_spec_step=7, is_mixed=False, is_dummy_run=False)
    )
    assert out is prepared
    runner.prepare_sample.assert_not_called()
    runner.tokenID_processor.prepare_input_ids.assert_not_called()
    runner.prepare_inputs.assert_not_called()


def test_prepare_model_falls_through_when_override_returns_none(monkeypatch, mod):
    runner, mode = _prepare_runner(mod, prepare_step=lambda batch, fm: None)
    monkeypatch.setattr(mod, "ForwardMode", SimpleNamespace(decide=lambda **_: mode))
    out = mod.ModelRunner.prepare_model(
        runner, SimpleNamespace(num_spec_step=7, is_mixed=False, is_dummy_run=False)
    )
    assert out == ("ids", None, None, None, True, False)
    runner.prepare_sample.assert_called_once()
    runner.tokenID_processor.prepare_input_ids.assert_called_once()
    runner.prepare_inputs.assert_called_once()


def test_prepare_model_class_default_has_no_hook(monkeypatch, mod):
    runner, mode = _prepare_runner(mod, prepare_step=None)
    monkeypatch.setattr(mod, "ForwardMode", SimpleNamespace(decide=lambda **_: mode))
    out = mod.ModelRunner.prepare_model(
        runner, SimpleNamespace(num_spec_step=7, is_mixed=False, is_dummy_run=False)
    )
    assert out == ("ids", None, None, None, True, False)
    runner.prepare_sample.assert_called_once()


def test_prepare_model_never_offers_prefill_or_dummy_to_override(monkeypatch, mod):
    prepare_step = mock.Mock(return_value=None)
    runner, mode = _prepare_runner(mod, prepare_step=prepare_step)
    mode.is_prefill = True
    monkeypatch.setattr(mod, "ForwardMode", SimpleNamespace(decide=lambda **_: mode))
    mod.ModelRunner.prepare_model(
        runner, SimpleNamespace(num_spec_step=7, is_mixed=False, is_dummy_run=False)
    )
    mode.is_prefill = False
    mod.ModelRunner.prepare_model(
        runner, SimpleNamespace(num_spec_step=7, is_mixed=False, is_dummy_run=True)
    )
    prepare_step.assert_not_called()


def test_served_draft_ids_returns_directly_and_skips_propose(mod):
    runner = object.__new__(mod.ModelRunner)
    runner.drafter = SimpleNamespace(
        context_kv_only=False,
        propose=mock.Mock(side_effect=AssertionError("propose ran")),
    )
    sentinel = np.zeros((1, 7), dtype=np.int64)
    runner._served = SimpleNamespace(served_draft_ids=lambda bs: sentinel)
    batch = SimpleNamespace(total_seqs_num=1)
    out = mod.ModelRunner._draft_or_commit(runner, batch, None, None, None, None)
    assert out is sentinel
    runner.drafter.propose.assert_not_called()


def test_served_draft_ids_skips_compute_draft_kv(monkeypatch, mod):
    runner = mock.MagicMock()
    runner.profiler = None
    runner.prepare_model.return_value = (
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(1),
        None,
        None,
        True,
        False,
    )
    runner.spec_status_deferred = False
    runner.device = torch.device("cpu")
    runner.drafter = SimpleNamespace(
        compute_draft_kv=mock.Mock(),
        draft_kv_duplicates_propose=False,
    )
    runner._dp_draft_lockstep_active.return_value = False
    runner._is_pure_middle_chunk.return_value = False
    runner._has_served_drafts = lambda: mod.ModelRunner._has_served_drafts(runner)
    runner._served = SimpleNamespace(served_draft_ids=lambda bs: None)

    class _Stop(Exception):
        pass

    runner.run_lm_head.return_value = None
    runner.postprocess.side_effect = _Stop
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_mixed=False,
        next_token_ids=None,
        produces_output=lambda: True,
        total_tokens_num=8,
        total_seqs_num=1,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=1,
        num_spec_step=7,
        req_ids=["r"],
        flush_prev=False,
    )
    fc = SimpleNamespace(
        spec_decode_metadata=None,
        context=SimpleNamespace(positions=torch.arange(8)),
    )
    pp = SimpleNamespace(world_size=1, is_last_rank=True)
    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)
    monkeypatch.setattr(mod, "prepare_token_constraints", lambda *a: None)
    monkeypatch.setattr(mod, "get_pp_group", lambda: pp)
    with pytest.raises(_Stop):
        mod.ModelRunner.forward(runner, batch)
    runner.drafter.compute_draft_kv.assert_not_called()

    runner._served = None
    runner.postprocess.side_effect = _Stop
    with pytest.raises(_Stop):
        mod.ModelRunner.forward(runner, batch)
    runner.drafter.compute_draft_kv.assert_called_once()


def test_prepare_step_none_check_cost_ns():
    """Measure the per-step cost of the ``if self._prepare_step is not None:`` guard when unset."""
    import time

    class _R:
        _prepare_step = None

    runner = _R()
    iters = 2_000_000
    runner._prepare_step = None
    start = time.perf_counter_ns()
    for _ in range(iters):
        pass
    base = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    for _ in range(iters):
        if runner._prepare_step is not None:
            raise AssertionError
    elapsed = time.perf_counter_ns() - start
    print(
        f"prepare_step_guard_ns={(elapsed - base) / iters:.3f} "
        f"raw={elapsed / iters:.3f} base={base / iters:.3f}"
    )
