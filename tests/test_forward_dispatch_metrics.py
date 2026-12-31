# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:forward_steps`: each real forward counted where its route is taken,
by model, phase and whether it replayed a recording, in plain ints that
`GPUForwardMetrics.poll` publishes."""

import types
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from prometheus_client import CollectorRegistry

from atom.metrics.gpu import GPUForwardMetrics, record_gpu_forward
from atom.spec_decode.draft_graph import DraftGraph


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            drafter=load("atom.spec_decode.drafter"),
            runner=load("atom.model_engine.model_runner"),
            rollout=load("atom.rollout.model_runner_ext"),
            mono=load("atom.models.deepseek_v4.mono.engine"),
        )


def _samples(registry):
    return {
        (s.labels["model"], s.labels["phase"], s.labels["cudagraph"]): s.value
        for metric in registry.collect()
        for s in metric.samples
        if s.name == "atom:forward_steps_total"
    }


def _batch(req_ids=("a",), dummy=False):
    return types.SimpleNamespace(req_ids=list(req_ids), is_dummy_run=dummy)


def _published(metrics, registry):
    metrics.poll()
    return {key: n for key, n in _samples(registry).items() if n}


def test_every_series_reads_zero_before_any_step():
    registry = CollectorRegistry()
    GPUForwardMetrics(registry=registry)
    samples = _samples(registry)
    assert len(samples) == 8 and set(samples.values()) == {0.0}


def test_each_pp_stage_counts_under_its_own_pp_rank():
    registry = CollectorRegistry()
    GPUForwardMetrics(pp_rank=1, registry=registry)
    assert {
        s.labels["pp_rank"]
        for metric in registry.collect()
        for s in metric.samples
        if s.name == "atom:forward_steps_total"
    } == {"1"}


def test_only_tp_rank_zero_counts():
    """A count is forwards, not forwards times TP ranks."""
    registry = CollectorRegistry()
    metrics = GPUForwardMetrics(tp_rank=1, registry=registry)
    metrics.begin(_batch(), is_prefill=False)
    metrics.count_target(True)
    metrics.poll()
    assert metrics.route_counts is None and _samples(registry) == {}


def test_counts_stay_plain_ints_until_poll_publishes_them():
    registry = CollectorRegistry()
    metrics = GPUForwardMetrics(registry=registry)
    for is_prefill, target, drafts in (
        (False, True, (True, True)),
        (False, True, (False,)),
        (True, False, ()),
    ):
        metrics.begin(_batch(), is_prefill)
        metrics.count_target(target)
        for draft in drafts:
            metrics.count_draft(draft)
    assert set(_samples(registry).values()) == {0.0}
    assert _published(metrics, registry) == {
        ("target", "decode", "true"): 2,
        ("target", "prefill", "false"): 1,
        ("draft", "decode", "true"): 2,
        ("draft", "decode", "false"): 1,
    }
    # Published once: the next poll adds nothing.
    assert not any(metrics.route_counts)
    assert sum(_published(metrics, registry).values()) == 6


@pytest.mark.parametrize("batch", [None, _batch(dummy=True), _batch(req_ids=())])
def test_a_dummy_or_empty_forward_counts_nothing(batch):
    registry = CollectorRegistry()
    metrics = GPUForwardMetrics(registry=registry)
    metrics.begin(_batch(), is_prefill=False)  # a real step before it
    metrics.begin(batch, is_prefill=False)
    metrics.count_target(True)
    metrics.count_draft(True)
    assert _published(metrics, registry) == {}


def test_the_first_target_route_of_a_step_stands():
    """A request graph that falls back counts the step inside its replay; the
    runner's count after the replay does not add a second one."""
    registry = CollectorRegistry()
    metrics = GPUForwardMetrics(registry=registry)
    metrics.begin(_batch(), is_prefill=False)
    metrics.count_target(False)
    metrics.count_target(True)
    assert _published(metrics, registry) == {("target", "decode", "false"): 1}


def test_an_untimed_forward_skips_the_device_timer():
    """The default path: no events and no `measure` around the forward."""

    class Runner:
        gpu_forward_metrics = GPUForwardMetrics(registry=CollectorRegistry())

        @record_gpu_forward
        def run_model(self, input_ids, batch=None):
            return input_ids + 1

    runner = Runner()
    with mock.patch.object(GPUForwardMetrics, "measure") as measure:
        assert runner.run_model(1, _batch()) == 2
    measure.assert_not_called()


def _run_model(
    modules,
    monkeypatch,
    *,
    tr_hybrid,
    use_cudagraph,
    token_graph,
    batch=None,
    served=False,
    replay=None,
):
    """Drive the real `ModelRunner.run_model` on the CPU; returns the
    published counts."""
    scheduled_bs = 2
    mode = mock.Mock(
        unsafe=True,  # its `assert_shape_contract` is a method, not a check
        use_cudagraph=use_cudagraph,
        token_graph=token_graph,
        is_prefill=False,
        running_tokens=scheduled_bs,
        scheduled_tokens=scheduled_bs,
        pcp_groups=None,
        sync=types.SimpleNamespace(prefill_across_dp=(False,)),
    )
    ctx = types.SimpleNamespace(
        context=types.SimpleNamespace(
            scheduled_bs=scheduled_bs,
            running_bs=scheduled_bs,
            is_prefill=False,
            positions=torch.arange(scheduled_bs),
            forward_mode=mode,
        ),
        attn_metadata=types.SimpleNamespace(max_seqlen_q=1),
        ubatch_slices=None,
    )
    runner_module = modules.runner
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        runner_module, "get_pp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    registry = CollectorRegistry()
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.gpu_forward_metrics = GPUForwardMetrics(registry=registry)
    runner._step_override = mock.Mock(return_value=object() if served else None)
    runner.sp_mega_moe = None
    runner.config = types.SimpleNamespace(prefill_context_parallel_size=1)
    runner._detailed_label_suffix = lambda batch: ""
    runner._tr_hybrid_active = lambda: tr_hybrid
    runner._dynamic_chunking = mock.Mock()
    runner.model = lambda ids, pos: torch.zeros(ids.shape[0], 1)
    runner.req_graph = mock.Mock()
    if replay is not None:
        runner.req_graph.replay.side_effect = lambda **kw: replay(runner)
    runner._padded_inputs = lambda mode: (
        torch.arange(scheduled_bs),
        torch.arange(scheduled_bs),
    )
    runner.forward_vars = {"outputs": torch.zeros(scheduled_bs, 1)}
    if batch is None:
        batch = _batch()
    batch.__dict__.update(
        produces_output=lambda: True,
        total_tokens_num=scheduled_bs,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=scheduled_bs,
        num_spec_step=0,
        context_lens=np.full(scheduled_bs, 8),
    )
    runner.run_model(torch.arange(scheduled_bs), batch)
    return _published(runner.gpu_forward_metrics, registry)


@pytest.mark.parametrize(
    "tr_hybrid,use_cudagraph,token_graph,replayed",
    [
        (False, True, False, True),  # request graph replay
        (False, False, False, False),  # eager decode
        (False, False, True, True),  # eager branch, token bucket replay
        (True, True, True, True),  # TR_HYBRID, token bucket replay
        (True, True, False, False),  # TR_HYBRID, token bucket skipped
    ],
)
def test_run_model_counts_the_branch_it_takes(
    modules, monkeypatch, tr_hybrid, use_cudagraph, token_graph, replayed
):
    assert _run_model(
        modules,
        monkeypatch,
        tr_hybrid=tr_hybrid,
        use_cudagraph=use_cudagraph,
        token_graph=token_graph,
    ) == {("target", "decode", str(replayed).lower()): 1}


def test_a_request_graph_that_runs_the_step_eagerly_counts_it_once(
    modules, monkeypatch
):
    assert _run_model(
        modules,
        monkeypatch,
        tr_hybrid=False,
        use_cudagraph=True,
        token_graph=False,
        replay=lambda runner: runner.gpu_forward_metrics.count_target(False),
    ) == {("target", "decode", "false"): 1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch": _batch(dummy=True)},
        {"batch": _batch(req_ids=())},
        {"served": True},
    ],
)
def test_run_model_skips_dummy_empty_and_override_served_steps(
    modules, monkeypatch, kwargs
):
    assert (
        _run_model(
            modules,
            monkeypatch,
            tr_hybrid=False,
            use_cudagraph=True,
            token_graph=False,
            **kwargs,
        )
        == {}
    )


class _Recordings:
    def __init__(self, sizes):
        self.sizes = sizes

    def __contains__(self, running_bs):
        return running_bs in self.sizes

    def replay(self, key):
        return ("replayed", key)


@pytest.mark.parametrize("captured", [False, True])
def test_a_draft_pass_counts_the_route_it_takes(captured):
    registry = CollectorRegistry()
    metrics = GPUForwardMetrics(registry=registry)
    graph = DraftGraph(forward=lambda running_bs: ("eager", running_bs))
    graph._graph = _Recordings({4} if captured else set())
    graph._runner = types.SimpleNamespace(gpu_forward_metrics=metrics)
    metrics.begin(_batch(), is_prefill=False)
    for _ in range(2):  # every pass of the step counts
        graph.run(4)
    assert _published(metrics, registry) == {
        ("draft", "decode", str(captured).lower()): 2
    }
    # A dummy step's draft is not counted; an unbound pass has no recorder.
    metrics.begin(_batch(dummy=True), is_prefill=False)
    graph.run(4)
    graph._runner = None
    graph.run(4)
    assert not any(metrics.route_counts)


def test_a_pass_sharing_its_owners_buffers_is_bound_to_the_runner():
    owner = DraftGraph(forward=lambda running_bs: None, inputs={"x": None})
    owner._buffers = {"x": "storage"}
    shared = DraftGraph(
        forward=lambda running_bs: None, inputs={"x": None}, buffers_of=owner
    )
    assert shared.bind("config", "cpu", "runner") is shared
    assert shared._runner == "runner"
    assert shared._buffers is owner._buffers


def test_the_drafter_binds_its_passes_to_the_runner(modules):
    seen = []
    drafter = types.SimpleNamespace(
        config="config",
        device="cpu",
        runner="runner",
        _declare_draft_graphs=lambda: (
            types.SimpleNamespace(bind=lambda *args: seen.append(args) or args),
        ),
    )
    modules.drafter.Drafter._build_draft_graphs(drafter)
    assert seen == [("config", "cpu", "runner")]


@pytest.mark.parametrize(
    "running_tokens,token_graph,replayed",
    [(142, False, False), (256, True, False), (142, True, True)],
)
def test_a_hidden_state_extraction_prefill_is_counted(
    modules, monkeypatch, running_tokens, token_graph, replayed
):
    """The extraction prefill runs the model itself on the scheduled ids,
    before the base `run_model`: it replays only where they fill the bucket."""
    tokens = 142
    mode = types.SimpleNamespace(
        token_graph=token_graph,
        running_tokens=running_tokens,
        scheduled_tokens=tokens,
    )
    ctx = types.SimpleNamespace(
        context=types.SimpleNamespace(
            is_prefill=True, positions=torch.arange(tokens), forward_mode=mode
        )
    )
    monkeypatch.setattr(modules.rollout, "get_forward_context", lambda: ctx)
    cls = modules.rollout.RLHFModelRunner
    runner = object.__new__(cls)
    runner._extract_mode = True
    runner._use_hook_capture = False
    runner._aux_layer_ids = []
    registry = CollectorRegistry()
    runner.gpu_forward_metrics = GPUForwardMetrics(registry=registry)
    runner.model = lambda ids, pos, **kw: torch.zeros(ids.shape[0], 1)
    cls.run_model(runner, torch.arange(tokens), _batch())
    assert _published(runner.gpu_forward_metrics, registry) == {
        ("target", "prefill", str(replayed).lower()): 1
    }


@pytest.mark.parametrize("use_graph", [True, False])
def test_a_request_graph_fallback_counts_where_it_is_taken(
    modules, monkeypatch, use_graph
):
    """A request graph whose live layout has no recording of its own runs the
    step eagerly and counts it there; a replay leaves the count to the runner."""
    engine_module = modules.mono
    engine = mock.Mock(selected=True, cache_generation=0)
    engine.prepare_step.return_value = (None, None, (2, 1), use_graph)
    engine.session.forward.return_value = torch.ones(2, 1)
    engine.session.graph_replays = 0
    engine.owner.forward_vars = {"outputs": torch.zeros(2, 1)}
    engine.owner._padded_inputs.return_value = (None, None)
    monkeypatch.setattr(engine_module, "get_forward_context", mock.Mock())
    graph = object.__new__(engine_module.V4MonoReqGraph)
    graph.engine, graph.cache_generation = engine, 0
    engine.owner.req_graph = graph
    monkeypatch.setattr(engine_module.ReqGraph, "replay", mock.Mock())
    graph.replay(key=(2, 1))
    metrics = engine.owner.gpu_forward_metrics
    if use_graph:
        metrics.count_target.assert_not_called()
    else:
        metrics.count_target.assert_called_once_with(False)


@pytest.mark.parametrize(
    "rank,timed,installed",
    [(0, False, True), (1, False, False), (1, True, True), (0, True, True)],
)
def test_the_constructor_installs_one_recorder_after_warmup(
    modules, monkeypatch, rank, timed, installed
):
    """Through the real `ModelRunner.__init__`, its model build stubbed: no
    recorder while the warmup runs; then TP rank 0 always gets one, and every
    rank gets one with the device timer, timed only then."""
    from atom.model_engine import model_setup
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder as Builder,
    )
    from atom.model_ops.fused_moe import sp_mega_moe
    from atom.utils import debug_helper

    mr = modules.runner
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    monkeypatch.setenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", "1" if timed else "0")

    def builder(runner=None, *, model_runner=None):
        obj = Builder.__new__(Builder)
        obj.model_runner = model_runner
        return obj

    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            model_type="deepseek_v4", architectures=["test"]
        ),
        kv_cache_block_size=4,
        kv_cache_dtype="bf16",
        enforce_eager=True,
        tensor_parallel_size=1,
        tp_world_size=1,
        torch_dtype=torch.bfloat16,
        parallel_config=types.SimpleNamespace(
            data_parallel_rank_local=0,
            data_parallel_size=1,
            data_parallel_rank=2,
            pipeline_parallel_rank=1,
        ),
        torch_profiler_dir=None,
        speculative_config=None,
        max_num_batched_tokens=8,
        max_num_seqs=4,
        max_model_len=16,
        quant_config=mock.Mock(),
        enable_tbo=False,
        enable_dwdp=False,
        enable_mixed_prefill_decode=False,
        enable_rapidserve=True,
        disagg_is_decode=True,
        compilation_config=types.SimpleNamespace(level=0, cudagraph_mode=None),
    )
    for name, value in {
        "set_current_atom_config": lambda _: None,
        "DynamicChunkingWorker": lambda _: None,
        "attn_family": lambda _: None,
        "has_mla_indexer": lambda _: False,
        "get_attn_backend": lambda _: types.SimpleNamespace(
            get_builder_cls=lambda: builder
        ),
        "init_exit_handler": lambda _: None,
        "tokenIDProcessor": lambda *a: None,
        "sampler_from_config": lambda _: None,
        "sp_is_enabled": lambda: False,
        "mono_decode_installers": {},
        "initialize_eplb_runtime": lambda _: None,
        # One per process in a server; a stand-in keeps the global registry
        # free of a second registration.
        "GPUForwardMetrics": lambda event_factory, **labels: (
            event_factory is not None,
            labels,
        ),
    }.items():
        monkeypatch.setattr(mr, name, value)
    monkeypatch.setattr(mr.PPAuxRelay, "build", lambda *a: None)
    monkeypatch.setattr(model_setup, "support_model_arch_dict", {"test": "test"})
    monkeypatch.setattr(model_setup, "resolve_obj_by_qualname", lambda _: object)
    monkeypatch.setattr(sp_mega_moe, "initialize_sp_mega_moe", lambda *a: None)
    monkeypatch.setattr(debug_helper, "install_block_forward_hooks", lambda _: 0)
    monkeypatch.setattr(debug_helper, "maybe_dump_weights_and_exit", lambda _: None)
    monkeypatch.setattr(torch, "set_default_dtype", lambda _: None)
    monkeypatch.setattr(torch, "set_default_device", lambda _: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a: None)
    warmups = []

    class Runner(mr.ModelRunner):
        def _setup_device_and_distributed(self, *args):
            self.device = torch.device("cpu")

        def _build_and_load_model(self, config, model_class, device):
            return torch.nn.Identity()

        def allocate_forward_vars(self):
            self.forward_vars = {"mtp_k": 0}

        def _arm_lossless(self, _):
            pass

        def _state_pool_names(self):
            return []

        def _refuse_unrelayed_pp_taps(self, _):
            pass

        def _init_forward_vars_ring(self):
            self._fv_ring = [self.forward_vars]
            self._fv_idx = 0

        def _init_h2d_publication(self):
            self.h2d_groups = {}
            self.h2d_owner = object()

        def _diag_point(self, _):
            pass

        def _maybe_warmup(self):
            warmups.append(self.gpu_forward_metrics)

    runner = Runner(rank, cfg)
    assert warmups == [None]
    labels = {"dp_rank": 2, "pp_rank": 1, "tp_rank": rank, "engine_role": "decode"}
    assert runner.gpu_forward_metrics == ((timed, labels) if installed else None)
