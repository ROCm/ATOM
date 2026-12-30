# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:forward_steps`: every real forward counted once, by model, phase and
whether it replayed a recording, read off the `ForwardMode` the runner decided."""

import types
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from prometheus_client import CollectorRegistry

from atom.metrics.dispatch import ForwardDispatchMetrics
from atom.utils.forward_context import ForwardMode
from atom.utils.region_graph import ReqGraph, TokenGraph

LADDER = np.asarray([1, 2, 4, 8, 16, 32, 64], dtype=np.int32)
VERIFY_ROWS = 4
# Prefill token-graph buckets, as a backend with `supports_token_graph` records.
PREFILL_BUCKETS = (256, 512, 1024, 2048)


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            drafter=load("atom.spec_decode.drafter"),
            runner=load("atom.model_engine.model_runner"),
            forward_context=load("atom.utils.forward_context"),
            rollout=load("atom.rollout.model_runner_ext"),
        )


@pytest.fixture(scope="module")
def Drafter(modules):
    return modules.drafter.Drafter


def _samples(registry):
    return {
        (s.labels["model"], s.labels["phase"], s.labels["cudagraph"]): s.value
        for metric in registry.collect()
        for s in metric.samples
        if s.name == "atom:forward_steps_total"
    }


def _decide(batch, max_seqlen_q, buckets=()):
    with mock.patch.object(
        TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: buckets if phase == "prefill" else ()),
    ):
        return ForwardMode.decide(
            batch=batch,
            dp_size=1,
            dp_group=None,
            enforce_eager=False,
            step_needs_eager=False,
            capture_sizes=LADDER,
            is_block_drafter=True,
            tbo_on=False,
            local_tbo=(False, False, 0, 0),
            max_seqlen_q=max_seqlen_q,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
        )


def _decode(bs):
    batch = types.SimpleNamespace(
        total_seqs_num=bs,
        total_seqs_num_prefill=0,
        total_tokens_num=bs * VERIFY_ROWS,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=bs * VERIFY_ROWS,
        num_scheduled_tokens=np.full(bs, VERIFY_ROWS, dtype=np.int32),
        has_prefill=False,
        is_dummy_run=False,
        final_prefill_requests=lambda: 0,
    )
    return _decide(batch, VERIFY_ROWS)


def _prefill(tokens, buckets):
    batch = types.SimpleNamespace(
        total_seqs_num=1,
        total_seqs_num_prefill=1,
        total_tokens_num=tokens,
        total_tokens_num_prefill=tokens,
        total_tokens_num_decode=0,
        num_scheduled_tokens=np.array([tokens], dtype=np.int32),
        has_prefill=True,
        is_dummy_run=False,
        final_prefill_requests=lambda: 1,
    )
    return _decide(batch, tokens, buckets)


def test_every_series_reads_zero_before_any_step():
    registry = CollectorRegistry()
    ForwardDispatchMetrics(registry=registry)
    samples = _samples(registry)
    assert len(samples) == 8 and set(samples.values()) == {0.0}


def test_each_pp_stage_counts_under_its_own_pp_rank():
    registry = CollectorRegistry()
    ForwardDispatchMetrics(pp_rank=1, registry=registry)
    assert {
        s.labels["pp_rank"]
        for metric in registry.collect()
        for s in metric.samples
        if s.name == "atom:forward_steps_total"
    } == {"1"}


def test_each_forward_lands_in_its_own_series():
    registry = CollectorRegistry()
    metrics = ForwardDispatchMetrics(registry=registry)
    metrics.record("target", is_prefill=False, cudagraph=True)
    metrics.record("target", is_prefill=False, cudagraph=True)
    metrics.record("target", is_prefill=True, cudagraph=False)
    metrics.record("draft", is_prefill=True, cudagraph=True)
    samples = _samples(registry)
    assert samples[("target", "decode", "true")] == 2
    assert samples[("target", "prefill", "false")] == 1
    assert samples[("draft", "prefill", "true")] == 1
    assert sum(samples.values()) == 4


def test_decodes_on_the_ladder_replay_and_past_it_run_eagerly():
    registry = CollectorRegistry()
    metrics = ForwardDispatchMetrics(registry=registry)
    for bs in range(1, int(LADDER[-1]) + 2):
        mode = _decode(bs)
        metrics.record("target", mode.is_prefill, mode.replays_graph(tr_hybrid=False))
    samples = _samples(registry)
    assert samples[("target", "decode", "true")] == LADDER[-1]
    assert samples[("target", "decode", "false")] == 1


def test_a_prefill_that_replays_its_token_graph_counts_as_a_replay():
    """A short prefill pads to a recorded bucket and replays it; one past every
    bucket, or with none recorded, runs eagerly."""
    registry = CollectorRegistry()
    metrics = ForwardDispatchMetrics(registry=registry)
    for tokens, buckets in ((142, PREFILL_BUCKETS), (4096, PREFILL_BUCKETS)):
        mode = _prefill(tokens, buckets)
        assert not mode.use_cudagraph
        metrics.record("target", mode.is_prefill, mode.replays_graph(tr_hybrid=False))
    mode = _prefill(142, ())
    metrics.record("target", mode.is_prefill, mode.replays_graph(tr_hybrid=False))
    samples = _samples(registry)
    assert samples[("target", "prefill", "true")] == 1
    assert samples[("target", "prefill", "false")] == 2


class _Pass:
    def __init__(self, sizes):
        self.sizes = sizes

    def is_captured(self, running_bs):
        return running_bs in self.sizes


def test_a_draft_replays_only_where_every_declared_pass_was_recorded(Drafter):
    def drafter(*passes):
        return types.SimpleNamespace(draft_graphs=passes)

    both = drafter(_Pass({1, 2, 4}), _Pass({1, 2, 4}))
    assert Drafter.draft_replays(both, 4)
    assert not Drafter.draft_replays(both, 8)
    assert not Drafter.draft_replays(drafter(_Pass({4}), _Pass({2})), 4)
    assert not Drafter.draft_replays(drafter(), 4)


def test_a_hybrid_decode_whose_token_bucket_was_skipped_counts_as_eager():
    """Under TR_HYBRID a decode replays no request graph: a ladder decode
    replays only its token bucket, and one whose bucket capture skipped runs
    eagerly."""
    mode = _decode(2)
    assert mode.use_cudagraph and not mode.token_graph
    assert not mode.replays_graph(tr_hybrid=True)
    assert mode.replays_graph(tr_hybrid=False)
    hybrid_replay = _prefill(142, PREFILL_BUCKETS)
    assert hybrid_replay.replays_graph(tr_hybrid=True)


def _run_model(
    modules,
    monkeypatch,
    *,
    tr_hybrid,
    use_cudagraph,
    token_graph,
    dummy=False,
    scheduled_bs=2,
    served=False,
    ran_eagerly=False,
    req_graph=None,
):
    """Drive the real `ModelRunner.run_model` on the CPU; returns the recorder."""
    fc = modules.forward_context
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
    mode.replays_graph = lambda tr: fc.ForwardMode.replays_graph(mode, tr)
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
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.dispatch_metrics = mock.Mock()
    runner._step_override = mock.Mock(return_value=object() if served else None)
    runner.sp_mega_moe = None
    runner.config = types.SimpleNamespace(prefill_context_parallel_size=1)
    runner._detailed_label_suffix = lambda batch: ""
    runner._tr_hybrid_active = lambda: tr_hybrid
    runner._dispatch_tr_hybrid = tr_hybrid
    runner._dynamic_chunking = mock.Mock()
    runner.model = lambda ids, pos: torch.zeros(ids.shape[0], 1)
    # The graph says how the step ran only once it has replayed it.
    runner.req_graph = mock.Mock(ran_eagerly=not ran_eagerly)
    runner.req_graph.replay.side_effect = lambda **kw: setattr(
        runner.req_graph, "ran_eagerly", ran_eagerly
    )
    if req_graph is not None:
        runner.req_graph = req_graph
    runner._padded_inputs = lambda mode: (
        torch.arange(scheduled_bs),
        torch.arange(scheduled_bs),
    )
    runner.forward_vars = {"outputs": torch.zeros(scheduled_bs, 1)}
    batch = types.SimpleNamespace(
        is_dummy_run=dummy,
        produces_output=lambda: True,
        total_tokens_num=scheduled_bs,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=scheduled_bs,
        num_spec_step=0,
        context_lens=np.full(scheduled_bs, 8),
    )
    runner.run_model(torch.arange(scheduled_bs), batch)
    return runner


@pytest.mark.parametrize(
    "tr_hybrid,use_cudagraph,token_graph,ran_eagerly,replayed",
    [
        (False, True, False, False, True),  # request graph replay
        (False, True, False, True, False),  # request graph ran it eagerly
        (False, False, False, False, False),  # eager decode
        (True, True, True, False, True),  # token bucket replay
        (True, True, False, False, False),  # ladder decode, token bucket skipped
    ],
)
def test_run_model_counts_one_real_target_forward_as_it_ran(
    modules, monkeypatch, tr_hybrid, use_cudagraph, token_graph, ran_eagerly, replayed
):
    runner = _run_model(
        modules,
        monkeypatch,
        tr_hybrid=tr_hybrid,
        use_cudagraph=use_cudagraph,
        token_graph=token_graph,
        ran_eagerly=ran_eagerly,
    )
    runner.dispatch_metrics.record.assert_called_once_with("target", False, replayed)


def test_a_plain_request_graph_replay_counts_as_a_replay(modules, monkeypatch):
    """A `ReqGraph` that never falls back leaves `ran_eagerly` at its class
    default, so its replay counts as one."""
    graph = ReqGraph.__new__(ReqGraph)
    graph.replay = lambda **kw: None  # the recording itself needs a GPU
    runner = _run_model(
        modules,
        monkeypatch,
        tr_hybrid=False,
        use_cudagraph=True,
        token_graph=False,
        req_graph=graph,
    )
    runner.dispatch_metrics.record.assert_called_once_with("target", False, True)


@pytest.mark.parametrize(
    "kwargs", [{"dummy": True}, {"scheduled_bs": 0}, {"served": True}]
)
def test_run_model_skips_dummy_empty_and_override_served_steps(
    modules, monkeypatch, kwargs
):
    runner = _run_model(
        modules,
        monkeypatch,
        tr_hybrid=False,
        use_cudagraph=True,
        token_graph=False,
        **kwargs,
    )
    runner.dispatch_metrics.record.assert_not_called()


@pytest.mark.parametrize(
    "align_only,dummy,req_ids,served,counted",
    [
        (False, False, ["a"], False, True),
        (True, False, ["a"], False, False),
        (False, True, ["a"], False, False),
        (False, False, [], False, False),
        (False, False, ["a"], True, False),
    ],
)
@pytest.mark.parametrize("is_prefill", [False, True])
def test_one_draft_proposal_is_counted_once(
    modules, monkeypatch, align_only, dummy, req_ids, served, counted, is_prefill
):
    runner_module = modules.runner
    fc = types.SimpleNamespace(
        context=types.SimpleNamespace(
            is_prefill=is_prefill, running_bs=4, positions=torch.arange(1)
        )
    )
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: fc)
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    drafter = mock.Mock(spec=modules.drafter.Drafter, verify_scheduler=None)
    drafter.draft_replays.return_value = True
    drafter.propose.return_value = torch.zeros(1, 1)
    runner = types.SimpleNamespace(
        drafter=drafter,
        dispatch_metrics=mock.Mock(),
        _served=object() if served else None,
        _commit_target_step=lambda *a: torch.arange(1),
        tokenID_processor=types.SimpleNamespace(
            prepare_draft_ids=lambda batch, drafts: drafts,
            await_draft_ids_copy=lambda stream: None,
        ),
    )
    batch = types.SimpleNamespace(
        is_mixed=False, is_dummy_run=dummy, req_ids=req_ids, next_token_ids=None
    )
    runner_module.ModelRunner.propose_draft_token_ids(
        runner, batch, None, None, torch.zeros(1), None, None, align_only=align_only
    )
    if counted:
        runner.dispatch_metrics.record.assert_called_once_with(
            "draft", is_prefill, True
        )
        drafter.draft_replays.assert_called_once_with(4)
    else:
        runner.dispatch_metrics.record.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
def test_only_tp_rank_zero_gets_a_recorder(modules, monkeypatch, rank):
    """One recorder per DP rank and PP stage, so a count is steps, not steps
    times TP ranks."""
    runner_module = modules.runner
    monkeypatch.setattr(
        runner_module, "ForwardDispatchMetrics", lambda **labels: labels
    )
    config = types.SimpleNamespace(
        enable_rapidserve=True,
        disagg_is_decode=True,
        parallel_config=types.SimpleNamespace(
            data_parallel_rank=2, pipeline_parallel_rank=1
        ),
    )
    expected = {"dp_rank": 2, "pp_rank": 1, "engine_role": "decode"}
    assert runner_module._dispatch_metrics(config, rank) == (
        expected if rank == 0 else None
    )


@pytest.mark.parametrize(
    "tokens,buckets,replayed",
    [(142, (), False), (142, PREFILL_BUCKETS, False), (256, PREFILL_BUCKETS, True)],
)
def test_a_hidden_state_extraction_prefill_is_counted(
    modules, monkeypatch, tokens, buckets, replayed
):
    """The extraction prefill runs the model itself on the unpadded ids,
    before the base `run_model`; it is a real target forward all the same,
    and replays only where its token count is a recorded bucket."""
    mode = _prefill(tokens, buckets)
    ctx = types.SimpleNamespace(
        context=types.SimpleNamespace(
            scheduled_bs=1,
            is_prefill=True,
            positions=torch.arange(tokens),
            forward_mode=mode,
        )
    )
    monkeypatch.setattr(modules.rollout, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(modules.runner, "get_forward_context", lambda: ctx)
    cls = modules.rollout.RLHFModelRunner
    runner = object.__new__(cls)
    runner._extract_mode = True
    runner._use_hook_capture = False
    runner._aux_layer_ids = []
    runner.gpu_forward_metrics = None
    runner.dispatch_metrics = mock.Mock()
    runner.model = lambda ids, pos, **kw: torch.zeros(ids.shape[0], 1)
    cls.run_model(
        runner, torch.arange(tokens), types.SimpleNamespace(is_dummy_run=False)
    )
    runner.dispatch_metrics.record.assert_called_once_with("target", True, replayed)


@pytest.mark.parametrize("use_graph", [True, False])
def test_a_request_graph_reports_a_step_it_ran_eagerly(monkeypatch, use_graph):
    """A request graph whose live layout has no recording of its own runs the
    step eagerly: it says so, and `run_model` counts that step as eager."""
    with atom_without_aiter() as load:
        engine_module = load("atom.models.deepseek_v4.mono.engine")
    rows = torch.ones(2, 1)
    engine = mock.Mock(selected=True, cache_generation=0)
    engine.prepare_step.return_value = (None, None, (2, 1), use_graph)
    engine.session.forward.return_value = rows
    engine.session.graph_replays = 0
    engine.owner.forward_vars = {"outputs": torch.zeros(2, 1)}
    engine.owner._padded_inputs.return_value = (None, None)
    monkeypatch.setattr(engine_module, "get_forward_context", mock.Mock())
    graph = object.__new__(engine_module.V4MonoReqGraph)
    graph.engine, graph.cache_generation = engine, 0
    engine.owner.req_graph = graph
    replay = mock.Mock()
    monkeypatch.setattr(engine_module.ReqGraph, "replay", replay)
    graph.replay(key=(2, 1))
    assert graph.ran_eagerly is not use_graph
    assert replay.called is use_graph
    # The same graph's next step goes the other way: the flag follows it.
    engine.prepare_step.return_value = (None, None, (2, 1), not use_graph)
    graph.replay(key=(2, 1))
    assert graph.ran_eagerly is use_graph


@pytest.mark.parametrize("tr_hybrid", [False, True])
def test_the_constructor_installs_the_recorder_after_warmup(
    modules, monkeypatch, tr_hybrid
):
    """Through the real `ModelRunner.__init__`, its model build stubbed: no
    recorder while the warmup runs, rank 0's recorder once it has run, and
    the TR_HYBRID answer the recorder reads decided there."""
    from atom.config import CUDAGraphMode
    from atom.model_engine import model_setup
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder as Builder,
    )
    from atom.model_ops.fused_moe import sp_mega_moe
    from atom.utils import debug_helper

    mr = modules.runner
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    monkeypatch.delenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", raising=False)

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
        enforce_eager=not tr_hybrid,
        tensor_parallel_size=1,
        tp_world_size=1,
        torch_dtype=torch.bfloat16,
        parallel_config=types.SimpleNamespace(
            data_parallel_rank_local=0,
            data_parallel_size=1,
            data_parallel_rank=0,
            pipeline_parallel_rank=0,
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
        enable_rapidserve=False,
        compilation_config=types.SimpleNamespace(
            level=0, cudagraph_mode=CUDAGraphMode.TR_HYBRID if tr_hybrid else None
        ),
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
        "ForwardDispatchMetrics": lambda **labels: ("recorder", labels),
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
            warmups.append(self.dispatch_metrics)

    runner = Runner(0, cfg)
    assert warmups == [None]
    assert runner.dispatch_metrics == (
        "recorder",
        {"dp_rank": 0, "pp_rank": 0, "engine_role": "default"},
    )
    assert runner._dispatch_tr_hybrid is tr_hybrid
