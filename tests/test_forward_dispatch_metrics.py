# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:forward_steps`: each real forward counted where its route is taken."""

from itertools import product
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from prometheus_client import CollectorRegistry

from atom.metrics import gpu
from atom.metrics.gpu import GPUForwardMetrics, record_gpu_forward
from atom.spec_decode.draft_graph import DraftGraph

KEYS = list(product(("target", "draft"), ("prefill", "decode"), ("false", "true")))


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield NS(
            drafter=load("atom.spec_decode.drafter"),
            runner=load("atom.model_engine.model_runner"),
            rollout=load("atom.rollout.model_runner_ext"),
            mono=load("atom.models.deepseek_v4.mono.engine"),
        )


def _batch(req_ids=("a",), dummy=False):
    b = NS(req_ids=list(req_ids), is_dummy_run=dummy, produces_output=lambda: 1)
    b.__dict__.update(total_tokens_num=2, total_seqs_num_prefill=0, num_spec_step=0)
    b.__dict__.update(total_seqs_num_decode=2, context_lens=np.full(2, 8))
    return b


def _metrics(tp_rank=0, reg=None):
    metrics = GPUForwardMetrics(tp_rank=tp_rank, registry=reg or CollectorRegistry())
    metrics.begin(_batch(), is_prefill=False)
    return metrics


def _counts(metrics):
    return {KEYS[i]: n for i, n in enumerate(metrics.route_counts) if n}


def test_only_tp_rank_zero_counts():
    metrics = _metrics(tp_rank=1)
    metrics.count_target(True)
    assert metrics.route_counts is None


def test_counts_stay_plain_ints_until_poll_publishes_them():
    registry = CollectorRegistry()
    metrics = _metrics(reg=registry)
    metrics.count_target(True)
    labels = dict(zip(("dp_rank", "pp_rank", "engine_role"), ("0", "0", "default")))
    labels.update(zip(("model", "phase", "cudagraph"), KEYS[3]))
    total = lambda: registry.get_sample_value("atom:forward_steps_total", labels)
    assert (total(), _counts(metrics)) == (0, {KEYS[3]: 1})
    metrics.poll()
    metrics.poll()  # published once
    assert (total(), _counts(metrics)) == (1, {})


def test_an_untimed_forward_skips_the_device_timer():
    runner = NS(gpu_forward_metrics=_metrics())
    with mock.patch.object(GPUForwardMetrics, "measure") as measure:
        assert record_gpu_forward(lambda self, ids, batch: ids + 1)(runner, 1) == 2
    measure.assert_not_called()


@pytest.mark.parametrize(
    "rank,timed,out", [(0, 0, (None,)), (1, 0, None), (1, 1, (9,))]
)
def test_rank_zero_always_gets_metrics_timed_ranks_too(monkeypatch, rank, timed, out):
    monkeypatch.setattr(gpu, "GPUForwardMetrics", lambda factory, **labels: (factory,))
    ranks = NS(data_parallel_rank=0, pipeline_parallel_rank=0)
    config = NS(parallel_config=ranks, enable_rapidserve=False)
    assert gpu.build_forward_metrics(config, rank, timed, 9) == out


# tr_hybrid, use_cudagraph, token_graph, batch, served, replay ran eagerly, counted
@pytest.mark.parametrize(
    "case",
    [
        (0, 1, 0, _batch(), 0, 0, "true"),  # request graph replay
        (0, 1, 0, _batch(), 0, 1, "false"),  # ... that ran the step eagerly: once
        (0, 0, 1, _batch(), 0, 0, "true"),  # eager branch, token graph
        (1, 1, 0, _batch(), 0, 0, "false"),  # TR_HYBRID, eager
        (0, 1, 0, _batch(dummy=True), 0, 0, None),
        (0, 1, 0, _batch(req_ids=()), 0, 0, None),
        (0, 1, 0, _batch(), 1, 0, None),  # served by the step override
    ],
)
def test_run_model_counts_the_branch_it_takes(mods, monkeypatch, case):
    tr_hybrid, cudagraph, token_graph, batch, served, eager, counted = case
    mode = mock.Mock(unsafe=True, use_cudagraph=cudagraph, token_graph=token_graph)
    mode.configure_mock(is_prefill=False, running_tokens=2, scheduled_tokens=2)
    mode.configure_mock(pcp_groups=None, sync=NS(prefill_across_dp=(0,)))
    context = NS(scheduled_bs=2, running_bs=2, is_prefill=False, forward_mode=mode)
    context.positions = torch.arange(2)
    ctx = NS(context=context, attn_metadata=NS(max_seqlen_q=1), ubatch_slices=None)
    monkeypatch.setattr(mods.runner, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(mods.runner, "get_pp_group", lambda: NS(world_size=1))
    runner = mods.runner.ModelRunner.__new__(mods.runner.ModelRunner)
    metrics = runner.gpu_forward_metrics = _metrics()
    runner._step_override = lambda *a: object() if served else None
    runner.__dict__.update(sp_mega_moe=None, _dynamic_chunking=mock.Mock())
    runner.config = NS(prefill_context_parallel_size=1)
    runner._detailed_label_suffix = lambda batch: ""
    runner._tr_hybrid_active = lambda: tr_hybrid
    runner.model = lambda ids, pos: torch.zeros(2, 1)
    runner.forward_vars = {"outputs": torch.zeros(2, 1)}
    runner.req_graph = NS(replay=lambda key: eager and metrics.count_target(False))
    runner._padded_inputs = lambda mode: (torch.arange(2), torch.arange(2))
    runner.run_model(torch.arange(2), batch)
    assert _counts(metrics) == ({("target", "decode", counted): 1} if counted else {})


@pytest.mark.parametrize("captured", [0, 1])
def test_a_draft_pass_counts_the_route_it_takes(captured):
    graph = DraftGraph(forward=lambda running_bs: None)
    graph._graph = mock.MagicMock(**{"__contains__.return_value": captured})
    graph._runner = NS(gpu_forward_metrics=_metrics())
    graph.run(4)
    graph.run(4)  # every pass of the step counts
    assert _counts(graph._runner.gpu_forward_metrics) == {KEYS[6 + captured]: 2}


def test_a_pass_sharing_its_owners_buffers_is_bound_to_the_runner():
    owner = DraftGraph(forward=lambda running_bs: None, inputs={"x": None})
    owner._buffers = {"x": "storage"}
    shared = DraftGraph(forward=owner.forward, inputs={"x": None}, buffers_of=owner)
    assert shared.bind("config", "cpu", "runner")._runner == "runner"


def test_the_drafter_binds_its_passes_to_the_runner(mods):
    seen, drafter = [], NS(config="config", device="cpu", runner="runner")
    drafter._declare_draft_graphs = lambda: (NS(bind=lambda *args: seen.append(args)),)
    mods.drafter.Drafter._build_draft_graphs(drafter)
    assert seen == [("config", "cpu", "runner")]


@pytest.mark.parametrize("running_tokens,counted", [(256, "false"), (142, "true")])
def test_an_extraction_prefill_replays_unpadded(
    mods, monkeypatch, running_tokens, counted
):
    mode = NS(token_graph=True, running_tokens=running_tokens, scheduled_tokens=142)
    context = NS(is_prefill=True, positions=torch.arange(142), forward_mode=mode)
    ctx = NS(context=context)
    monkeypatch.setattr(mods.rollout, "get_forward_context", lambda: ctx)
    runner = object.__new__(cls := mods.rollout.RLHFModelRunner)
    runner.__dict__.update(_extract_mode=True, _use_hook_capture=False)
    runner._aux_layer_ids = []
    metrics = runner.gpu_forward_metrics = _metrics()  # run_model opens the step
    runner.model = lambda ids, pos, **kw: torch.zeros(ids.shape[0], 1)
    cls.run_model(runner, torch.arange(142), _batch())
    assert _counts(metrics) == {("target", "prefill", counted): 1}


def test_a_request_graph_fallback_counts_the_step_eager(mods, monkeypatch):
    engine = mock.Mock(selected=True, cache_generation=0)
    engine.prepare_step.return_value = (None, None, (2, 1), False)  # no recording
    engine.session.forward.return_value = torch.ones(2, 1)
    engine.owner.forward_vars = {"outputs": torch.zeros(2, 1)}
    engine.owner._padded_inputs.return_value = (None, None)
    monkeypatch.setattr(mods.mono, "get_forward_context", mock.Mock())
    graph = object.__new__(mods.mono.V4MonoReqGraph)
    graph.engine, graph.cache_generation = engine, 0
    engine.owner.req_graph = graph
    graph.replay(key=(2, 1))
    engine.owner.gpu_forward_metrics.count_target.assert_called_once_with(False)
