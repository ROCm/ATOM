# SPDX-License-Identifier: MIT
"""CPU contracts for AITER Phase 2 at the native target call boundary."""

from __future__ import annotations

import ast
import inspect
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from atom.model_engine.dep4 import (
    dep4_enabled,
    dep4_runner_enabled,
    dep4_target_forward,
)

ATOM = Path(__file__).resolve().parents[1] / "atom"


def _methods(path, owner, names, **bindings):
    """Run the checked-in methods without importing their GPU dependencies."""
    tree = ast.parse(path.read_text())
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == owner)
    methods = [
        m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name in names
    ]
    for method in methods:
        method.decorator_list = []
    scope = {
        "torch": torch,
        "np": np,
        "nullcontext": nullcontext,
        "dep4_target_forward": dep4_target_forward,
        **bindings,
    }
    exec(  # noqa: S102 - only the production methods from this checkout
        compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope
    )
    return type(owner, (), {name: scope[name] for name in names})


@pytest.mark.parametrize(
    "arch,dp,flag,enabled",
    [
        ("DeepseekV4ForCausalLM", True, "1", False),
        ("DeepseekV41ForCausalLM", True, "1", True),
        ("DeepseekV4ForCausalLM", True, None, False),
        ("DeepseekV41ForCausalLM", True, "0", False),
        ("DeepseekV41ForCausalLM", True, "true", False),
        ("DeepseekV41ForCausalLM", False, "1", False),
        ("DeepseekV4MTPModel", True, "1", False),
        ("DeepseekV41DSparkModel", True, "1", False),
        ("DeepseekV3ForCausalLM", True, "1", False),
    ],
)
def test_opt_in(monkeypatch, arch, dp, flag, enabled):
    if flag is None:
        monkeypatch.delenv("AITER_DEP4_PHASE2", raising=False)
    else:
        monkeypatch.setenv("AITER_DEP4_PHASE2", flag)
    config = NS(enable_dp_attention=dp, hf_config=NS(architectures=[arch]))
    assert dep4_enabled(config) is enabled


@pytest.fixture
def active(monkeypatch):
    state = threading.local()

    def active():
        return getattr(state, "active", False)

    @contextmanager
    def decode_scope(*, prepare):
        assert not active()
        state.active = True
        try:
            yield
        finally:
            state.active = False

    monkeypatch.setitem(
        sys.modules, "aiter.ops.flydsl.dep4", NS(decode_scope=decode_scope)
    )
    return active


def _context(mode=None, *, prefill=False, draft=False):
    return NS(is_prefill=prefill, is_draft=draft, forward_mode=mode)


def test_stock_calls_do_not_import_dep4(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.dep4", None)
    model = Mock()
    for context in (_context(prefill=True), _context(draft=True)):
        assert dep4_target_forward(model, context) is model


@pytest.mark.parametrize(
    "prefill,peer,graph,expected",
    [
        (False, False, False, True),  # eager decode
        (False, False, True, True),  # TR_HYBRID eager regions
        (True, False, False, False),  # prefill warmup
        (False, True, False, False),  # peer prefill, including token graph replay
    ],
)
def test_live_runner(active, prefill, peer, graph, expected):
    mode = NS(
        assert_shape_contract=Mock(),
        sync=NS(any_rank_has_prefill=peer or prefill, prefill_across_dp=[prefill]),
        is_prefill=prefill,
        use_cudagraph=graph,
        running_tokens=4,
        scheduled_tokens=4,
        pcp_groups=None,
        token_graph=graph or peer,
        prefill_token_graph=peer,
    )
    ctx = _context(mode, prefill=prefill)
    ctx.scheduled_bs = ctx.running_bs = 2
    ctx.scheduled_tokens = 4
    ctx.positions = np.arange(4)
    runner = _methods(
        ATOM / "model_engine/model_runner.py",
        "ModelRunner",
        ["run_model", "_target_forward"],
        get_forward_context=lambda: NS(
            context=ctx, attn_metadata=None, ubatch_slices=None
        ),
        get_pp_group=lambda: NS(world_size=1),
        record_function=nullcontext,
        build_run_label=Mock(),
    )()
    runner._dep4_phase2 = True
    runner.config = NS(prefill_context_parallel_size=1)
    runner.sp_mega_moe = None
    runner._dynamic_chunking = Mock()
    runner._detailed_label_suffix = Mock()
    runner._is_pure_middle_chunk = lambda batch: False
    runner._tr_hybrid_active = lambda: graph
    runner._padded_inputs = lambda mode: (ctx.positions, ctx.positions)
    runner.model = lambda ids, pos: [active()]
    assert runner.run_model(ctx.positions) == [expected]
    assert not active()
    # Other runner frontends can call the method on an unwrapped model host.
    del runner._dep4_phase2
    runner._target_forward = Mock(side_effect=AssertionError)
    assert runner.run_model(ctx.positions) == [False]


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_capture_warms_and_records_target_only(monkeypatch, active, hybrid, enabled):
    # Exercise the real capture loop, including the callback ReqGraph records.
    monkeypatch.setitem(
        sys.modules, "atom.distributed.indexer_cp", NS(warmup_exchange=Mock())
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.dcp_ops",
        NS(reset_dcp_mailbox_launches=Mock(), check_dcp_mailbox_launches=Mock()),
    )
    # Capture now prepares and seals the two V4.1 modules independently.
    # Keep this CPU fixture independent of installed device extensions.
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.dsv41_moe_pre_mono",
        NS(prepare_moe_pre_mono=Mock(), finish_capture=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.dsv41_attn_mono",
        NS(prepare_attn_mono=Mock(), finish_capture=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.gemm_iod_prefill",
        NS(seal_prefill_iod=Mock(), stats=Mock()),
    )
    events = []
    fc = NS(tr_graph=None)
    cuda = Mock(
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        mem_get_info=lambda: (1, 1),
    )
    runner = _methods(
        ATOM / "model_engine/model_runner.py",
        "ModelRunner",
        [
            "_target_forward",
            "capture_cudagraph",
            "_record_prefill_graphs",
            "_run_capture_prefill",
        ],
        torch=NS(cuda=cuda),
        np=np,
        gc=Mock(),
        logger=Mock(),
        inspect=inspect,
        time=time,
        wraps=wraps,
        partial=partial,
        contextmanager=contextmanager,
        graph_capture=nullcontext,
        torch_reserved_cap=Mock(),
        retain_eager_cache=lambda *a: nullcontext(),
        release_eager_cache=Mock(),
        get_forward_context=lambda: fc,
        set_forward_context=Mock(),
        reset_forward_context=Mock(),
        max_schedulable_decode_bs=lambda *args: 2,
        sp_is_enabled=lambda: False,
        sp_local_len=lambda n: n,
        request_bucket=lambda b, q: (b, q),
        ReqGraph=lambda: NS(record=lambda run, key: run(), keys=lambda: ()),
        TokenGraph=NS(captured_sizes=lambda *a: ()),
    )()
    runner._dep4_phase2 = enabled
    runner.warmup_kv_cache = lambda: False
    runner.config = NS(
        hf_config=NS(architectures=["DeepseekV41ForCausalLM"]),
        capture_sizes=[2],
        max_num_seqs=2,
        max_num_batched_tokens=4,
        enable_tbo_decode=False,
        disagg_is_decode=False,
        dcp_config=NS(comm_backend="none"),
        gpu_memory_utilization=0.9,
    )
    runner.rank = runner.world_size = 1
    runner.device = "cpu"
    runner.mark_trace = runner.use_mrope = False
    runner._tr_hybrid_active = lambda: hybrid
    runner._skip_token_bucket = lambda rows: False
    runner._dspark_capture_q_buckets = lambda q: [q]
    runner._maybe_calibrate_dspark_sps = runner.start_capture_profiler = Mock()
    runner.capture_profiler = nullcontext()
    runner.capture_vote = Mock()
    runner._diag_point = Mock()
    runner._cap_torch_allocator = Mock()
    runner._recapture = NS(
        configure_custom_all_reduce=Mock(),
        voter=NS(failure_told=lambda: nullcontext()),
        mark_capture_succeeded=Mock(),
    )
    runner.h2d_owner = Mock()
    runner.running_tokens_per_dp_rank = np.zeros(2)
    runner.forward_vars = {
        "input_ids": NS(gpu=np.zeros(4)),
        "positions": NS(gpu=np.zeros(4), np=np.zeros(4)),
        "outputs": np.zeros(4),
    }
    runner._build_capture = lambda build, **kwargs: (None, _context())
    runner.attn_metadata_builder = Mock(supports_token_graph=True)
    runner.attn_metadata_builder.build_for_cudagraph_capture = lambda bs: None
    runner.drafter = NS(
        mtp_k=1,
        context_kv_only=False,
        uses_confidence_schedule=False,
        warmup_draft_graphs=lambda *args: events.append(("draft", active())),
    )
    runner._bucket_ubatches = lambda bs, q: None
    runner.verify_head = NS(
        sample_token_ids=lambda *args: events.append(("head", active()))
    )
    runner._record_prefill_req_graphs = Mock()
    prefill = NS(scheduled_tokens=4, positions=np.zeros(4), is_prefill=True)
    runner._record_tr_graphs = lambda: runner._run_capture_prefill(
        None, prefill, "record"
    )

    def model(ids, positions):
        events.append((fc.tr_graph, active()))
        return ids

    runner.model = model
    runner.capture_cudagraph()
    assert events == [
        (None, enabled),
        ("head", False),
        ("record" if hybrid else None, enabled),
        ("draft", False),
        ("record", False),
    ]
    assert runner.model is model and not active()


def test_shared_selection_at_runtime_with_reused_compiled_graph(active, monkeypatch):
    if not hasattr(sys.modules.get("z3"), "ExprRef"):
        monkeypatch.setitem(sys.modules, "z3", None)
    # Like maybe_dual_stream_forward, keep the selector in an opaque op.
    calls = []

    @torch.library.custom_op("atom_test::dep4_shared", mutates_args=())
    def shared(x: torch.Tensor) -> torch.Tensor:
        calls.append((x.shape[0], active()))
        return x.clone()

    @shared.register_fake
    def _(x):
        return x.clone()

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    model = torch.compile(lambda x: shared(x), backend=backend, fullgraph=True)
    x = torch.zeros(336, 1, dtype=torch.bfloat16)
    for prefill, peer in [(True, False), (False, False), (False, True), (False, False)]:
        mode = NS(sync=NS(any_rank_has_prefill=prefill or peer))
        dep4_target_forward(model, _context(mode, prefill=prefill))(x)
        assert not active()
    assert len(graphs) == 1
    assert calls == [(336, on) for on in (False, True, False, True)]


def test_split_decode_scopes_workers_not_parent(monkeypatch, active):
    # Schedule real _run_ubatches jobs on CPU threads, not CUDA streams.
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    contexts = [nullcontext(), nullcontext()]
    contexts[0].cpu_wait_event = Mock()
    wrapper = _methods(
        ATOM / "utils/tbo/ubatch_wrapper.py",
        "UBatchWrapper",
        ["_run_ubatches"],
        make_tbo_contexts=lambda **kwargs: contexts,
        _forward_context_local=threading.local(),
        logger=Mock(),
    )()
    wrapper._ensure_comm_stream = wrapper._ensure_workers = Mock()
    wrapper._make_ubatch_dp_metadata = wrapper._ub_tokens_across_dp = Mock(
        return_value=None
    )
    wrapper._make_ubatch_context = Mock()
    wrapper._merge_ubatch_outputs = lambda outputs, order: outputs
    wrapper._validate_ubatch_output = lambda output: output
    wrapper.attn_metadata_builder = wrapper.comm_stream = None
    wrapper.ready_barrier = Mock()
    wrapper._num_workers = 2
    wrapper._worker_jobs = [None, None]
    wrapper._worker_job_done = [Mock(), Mock()]
    wrapper.worker_forward_selector = dep4_target_forward
    wrapper.model = lambda ids, pos: active()
    ctx = NS(
        context=_context(),
        attn_metadata=NS(ubatch_token_order=None),
        ubatch_slices=[NS(token_slice=slice(i, i + 1)) for i in range(2)],
    )
    with ThreadPoolExecutor(max_workers=2) as workers:

        def launch(i):
            assert not active()
            future = workers.submit(wrapper._worker_jobs[i])
            wrapper._worker_job_done[i].wait = future.result

        wrapper._worker_job_ready = [NS(set=partial(launch, i)) for i in range(2)]
        ids = torch.arange(2)
        assert wrapper._run_ubatches(ids, ids, ctx) == [True, True]
        ctx.context = _context(prefill=True)
        assert wrapper._run_ubatches(ids, ids, ctx) == [False, False]


def test_worker_reuse_after_failure(active):
    def fail():
        assert active()
        raise ValueError("model failed")

    with ThreadPoolExecutor(max_workers=1) as worker:
        target = dep4_target_forward(fail, _context())
        with pytest.raises(ValueError, match="model failed"):
            worker.submit(target).result()
        assert not worker.submit(active).result()


@pytest.mark.parametrize("hf", [NS(), NS(architectures=None), NS(architectures=[])])
def test_missing_architecture(monkeypatch, hf):
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    assert not dep4_enabled(NS(enable_dp_attention=True, hf_config=hf))


@pytest.mark.parametrize(
    "changes,partition,expected",
    [
        ({}, True, True),
        ({}, False, False),
        ({"enforce_eager": True}, True, False),
        ({"enable_rapidserve": True, "disagg_is_decode": False}, True, False),
        ({"enable_rapidserve": True, "disagg_is_decode": True}, True, False),
        (
            {"kv_transfer_config": {"connectors": [{"kv_role": "kv_producer"}]}},
            True,
            False,
        ),
        ({"kv_transfer_config": {"kv_role": "kv_consumer"}}, True, True),
    ],
)
def test_runner_reservation_scope(monkeypatch, changes, partition, expected):
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dep4",
        NS(partition_supported=lambda index: partition and index == 3),
    )
    # Use the real nested producer predicate without importing connector backends.
    path = ATOM / "kv_transfer/disaggregation/types.py"
    fn = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "kv_config_has_producer"
    )
    bindings = {}
    exec(  # noqa: S102 - only the production methods from this checkout
        compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), bindings
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.kv_transfer.disaggregation",
        NS(kv_config_has_producer=bindings[fn.name]),
    )
    config = NS(
        enable_dp_attention=True,
        hf_config=NS(architectures=["DeepseekV41ForCausalLM"]),
        enforce_eager=False,
    )
    vars(config).update(changes)
    assert dep4_runner_enabled(config, torch.device("cuda:3")) is expected


@pytest.mark.parametrize("local,peer", [(True, True), (True, False), (False, True)])
def test_runner_partition_agreement(local, peer):
    calls = []

    def agree(ok, group):
        calls.append(group)
        return ok and (group != "dp" or peer)

    runner = _methods(
        ATOM / "model_engine/model_runner.py",
        "ModelRunner",
        ["_dep4_supported"],
        dep4_enabled=lambda cfg: True,
        dep4_runner_enabled=lambda cfg, device: local,
        torch=NS(distributed=NS(is_initialized=lambda: True)),
        get_tp_group=lambda: NS(cpu_group="tp", world_size=2),
        get_dp_group=lambda: NS(cpu_group="dp", world_size=4),
        get_pcp_group=lambda: NS(cpu_group="pcp", world_size=2),
        group_agree=agree,
    )()
    runner.config = NS()
    runner.device = "cpu"
    assert runner._dep4_supported() is (local and peer)
    assert calls == ["tp", "dp", "pcp"]


@pytest.mark.parametrize("flag,active", [("1", True), ("0", True)])
def test_reload_refused_before_model_access(monkeypatch, flag, active):
    monkeypatch.setenv("AITER_DEP4_PHASE2", flag)
    policy = _methods(
        ATOM / "rollout/reload_policy.py",
        "ReloadPolicyMixin",
        ["_reload_refusal"],
        os=os,
    )()
    policy._dep4_phase2 = active
    assert "AITER_DEP4_PHASE2" in policy._reload_refusal()
