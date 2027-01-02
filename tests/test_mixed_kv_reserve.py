# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mixed startup profiling uses actual token/query/sequence limits."""

import gc
import math
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_engine.collective_rpc import RpcResult
from atom.model_engine.dynamic_chunking_worker import DynamicChunkingWorker
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.mixed_profile import (
    _batch,
    dp_decode_profile_shapes,
    dp_head_max_tokens,
    mixed_profile_intermediate_shapes,
    mixed_profile_shapes,
)


@pytest.fixture
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


@pytest.fixture(params=["base", "rollout"])
def profile_runner_cls(request, runner_module):
    if request.param == "rollout":
        from atom.rollout.model_runner_ext import RLHFModelRunner

        return RLHFModelRunner
    return runner_module.ModelRunner


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("budget", [2048, 8192, 32768])
@pytest.mark.parametrize("max_seqs", [2, 256, 1024])
@pytest.mark.parametrize("max_len", [8192, 1048576])
def test_profiles_are_schedulable_and_cover_decode_heavy_shapes(
    width, budget, max_seqs, max_len
):
    shapes = mixed_profile_shapes(budget, max_seqs, width, max_len)
    assert shapes
    for prefill, decodes, q in shapes:
        assert prefill > 0 and decodes > 0 and q == width
        assert prefill + decodes * q <= budget
        assert math.ceil(prefill / max_len) + decodes <= max_seqs
    assert shapes[0][1] == 1
    assert shapes[-1][1] == min(max_seqs - 1, (budget - 1) // width)


@pytest.mark.parametrize("width", [1, 8])
def test_profile_covers_short_prefill_with_unused_token_budget(width):
    shapes = mixed_profile_shapes(100 * width, 101, width, 8192)
    assert (width, 99, width) in shapes


def test_impossible_mixed_shape_is_not_profiled():
    assert mixed_profile_shapes(8, 10, 8, 100) == []
    assert mixed_profile_shapes(2048, 1, 8, 4096) == []


@pytest.mark.parametrize("fail_forward", [False, True])
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("world_size", [None, 1, 2])
@pytest.mark.parametrize("tbo", [False, True])
def test_pre_capture_warmup_keeps_cache_and_cleans_real_kv(
    monkeypatch, fail_forward, speculative, world_size, tbo
):
    from atom.model_engine import mixed_profile

    events = []
    pool = torch.zeros(8)
    original_ptr = pool.data_ptr()
    verify = SimpleNamespace(ell_by_req={})
    memory = {"allocated": 100, "reserved": 120}
    cuda = mixed_profile.torch.cuda
    monkeypatch.setattr(
        torch.distributed, "is_initialized", lambda: world_size is not None
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    collective = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", collective)
    monkeypatch.setattr(cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(
        cuda, "memory_stats", lambda: {"num_alloc_retries": 0, "num_ooms": 0}
    )
    monkeypatch.setattr(cuda, "memory_allocated", lambda: memory["allocated"])
    monkeypatch.setattr(cuda, "memory_reserved", lambda: memory["reserved"])
    monkeypatch.setattr(cuda, "mem_get_info", lambda: (1000 - memory["reserved"], 1000))

    def empty_cache():
        events.append("empty")
        memory["reserved"] = memory["allocated"] + 3  # holes it cannot release

    monkeypatch.setattr(cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(
        mixed_profile, "_batch", lambda runner, p, d, q, **kw: ((p, d, q), 200)
    )

    def reset():
        events.append("reset")
        pool.zero_()

    runner = SimpleNamespace(
        device="cpu",
        config=SimpleNamespace(
            enable_tbo=tbo,
            enable_tbo_decode=False,
            enable_mixed_prefill_decode=True,
            enable_dp_attention=True,
            parallel_config=SimpleNamespace(data_parallel_size=8),
            max_num_batched_tokens=16384,
            num_kvcache_blocks=54513,
            max_num_seqs=512,
            max_model_len=1048576,
            speculative_config=(
                SimpleNamespace(use_dspark=lambda: True) if speculative else None
            ),
        ),
        pool_plan=SimpleNamespace(paged_entries=54513),
        warmup_max_tokens=lambda: 16384,
        gpu_forward_metrics=object(),
        tokenID_processor=SimpleNamespace(
            clean=lambda: events.append("clean"), is_pd_producer=False
        ),
        attn_metadata_builder=SimpleNamespace(reset_cache_after_capture=reset),
    )
    runner._dynamic_chunking = DynamicChunkingWorker(runner)
    runner._dynamic_chunking._calibrator = object()
    if speculative:
        runner.drafter = SimpleNamespace(mtp_k=7, verify_scheduler=verify)
    observed = []
    modes = []

    def forward(batch):
        # Only KV-initialization leftovers are cleared, before the first step.
        # Every later priming step must retain the preceding steps' cache.
        assert memory["reserved"] == 103 + len(observed)
        assert runner.gpu_forward_metrics is None
        assert runner._dynamic_chunking._calibrator is None
        assert runner.pool_plan.paged_entries == 54513
        pool.fill_(42)
        if speculative:
            verify.ell_by_req = {1: 1}
        observed.append(batch)
        modes.append((runner.config.enable_tbo, runner.config.enable_tbo_decode))
        memory["reserved"] += 1
        if fail_forward and not runner.config.enable_tbo:
            raise RuntimeError("synthetic forward failed")

    runner.forward = forward
    original_metrics = runner.gpu_forward_metrics
    original_calibrator = runner._dynamic_chunking._calibrator
    if fail_forward:
        with pytest.raises(RuntimeError, match="synthetic forward failed"):
            mixed_profile.warmup_mixed_cache(runner)
    else:
        assert mixed_profile.warmup_mixed_cache(runner) is True
        expected = [(16383, 1, 1), (15873, 511, 1), (0, 512, 1)]
        if speculative:
            expected = [(16376, 1, 8), (12296, 511, 8), *expected[:-1], (0, 512, 8)]
        assert observed == expected * (2 if tbo else 1)
        assert modes == [(tbo, False)] * len(expected) + (
            [(False, False)] * len(expected) if tbo else []
        )
        assert all(p + d * q <= 16384 for p, d, q in observed)
    assert memory["reserved"] == 103 + len(observed)
    # What priming left cached; the KV-init leftovers empty_cache dropped are not
    assert runner.primed_cache_bytes == (0 if fail_forward else len(observed))
    assert events[0] == "empty" and events.count("empty") == 1
    assert pool.data_ptr() == original_ptr and not pool.any()
    assert runner.gpu_forward_metrics is original_metrics
    assert runner._dynamic_chunking._calibrator is original_calibrator
    assert verify.ell_by_req == {}
    assert events[-2:] == ["clean", "reset"]
    assert collective.call_count == (1 if world_size == 2 else 0)
    assert (runner.config.enable_tbo, runner.config.enable_tbo_decode) == (tbo, False)


@pytest.mark.parametrize("enabled,max_seqs", [(False, 512), (True, 1)])
def test_cache_priming_skips_disabled_or_unschedulable_batches(
    monkeypatch, runner_module, enabled, max_seqs
):
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        enable_mixed_prefill_decode=enabled,
        max_num_seqs=max_seqs,
        max_model_len=8192,
        speculative_config=None,
    )
    runner.pool_plan = SimpleNamespace(paged_entries=512)
    runner.warmup_max_tokens = lambda: 2048
    runner.forward = Mock(side_effect=AssertionError("unexpected forward"))
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda: pytest.fail("unexpected GPU operation")
    )
    # A successful no-op must still reply to the eager-startup RPC.
    assert runner.warmup_kv_cache() is False
    runner.forward.assert_not_called()


@pytest.mark.parametrize("local_pages", [100, 1000])
def test_cache_priming_pool_limit_is_agreed_before_forward(
    monkeypatch, caplog, local_pages
):
    from atom.model_engine import mixed_profile

    runner = SimpleNamespace(
        device="cpu",
        config=SimpleNamespace(
            enable_mixed_prefill_decode=True,
            enable_dp_attention=True,
            parallel_config=SimpleNamespace(data_parallel_size=8),
            max_num_batched_tokens=16384,
            max_num_seqs=512,
            max_model_len=8192,
            speculative_config=None,
        ),
        pool_plan=SimpleNamespace(paged_entries=local_pages),
        warmup_max_tokens=lambda: 16384,
        tokenID_processor=SimpleNamespace(is_pd_producer=False),
        forward=Mock(side_effect=AssertionError("unexpected forward")),
    )
    monkeypatch.setattr(mixed_profile, "_batch", lambda *a, **kw: (None, 200))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)

    def agree(tensor, *, op):
        assert tensor.item() == local_pages
        assert op == torch.distributed.ReduceOp.MIN
        tensor.fill_(100)

    monkeypatch.setattr(torch.distributed, "all_reduce", agree)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda: pytest.fail("unexpected GPU forward")
    )
    with caplog.at_level("WARNING", logger="atom"):
        assert mixed_profile.warmup_mixed_cache(runner) is False
    runner.forward.assert_not_called()
    assert "smallest serving pool has 100" in caplog.text


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("max_seqs", [1, 4])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("tbo", [False, True])
def test_budget_and_serving_prime_the_same_sequence(
    monkeypatch, runner_module, width, max_seqs, enabled, tbo
):
    from atom.model_engine import mixed_profile

    events = []
    memory = {"allocated": 100, "reserved": 100, "peak": 100}
    cleaned = False

    def clean():
        nonlocal cleaned
        events.append("clean")
        cleaned = True

    def forward(batch):
        nonlocal cleaned
        assert cleaned, "every synthetic forward must drain the previous token copies"
        cleaned = False
        events.append((batch.shape, batch.long_context, runner.config.enable_tbo))
        memory.update(
            peak=memory["allocated"]
            + (
                105
                if batch.long_context
                and batch.shape not in mixed_profile._prime_shapes(runner)
                else 30 if batch.long_context else 20
            ),
            reserved=memory["allocated"] + 60,
        )

    @contextmanager
    def temporary_pool(pages):
        memory.update(allocated=120, reserved=120)
        try:
            yield
        finally:
            memory["allocated"] = 100

    def empty_cache():
        events.append("empty")
        memory["reserved"] = memory["allocated"]

    def batch(runner, p, d, q, *, long_context):
        return (
            SimpleNamespace(
                shape=(p, d, q), long_context=long_context, context_lens=[16384]
            ),
            1,
        )

    runner = SimpleNamespace(
        config=SimpleNamespace(
            enable_tbo=tbo,
            enable_mixed_prefill_decode=enabled,
            max_num_seqs=max_seqs,
            max_num_batched_tokens=64,
            max_model_len=16384,
            enable_tbo_decode=False,
            parallel_config=SimpleNamespace(data_parallel_size=2),
            pipeline_parallel_size=1,
            speculative_config=SimpleNamespace(use_dspark=lambda: True),
        ),
        max_bs=max_seqs,
        block_size=64,
        pool_plan=SimpleNamespace(paged_entries=1024),
        warmup_max_tokens=lambda: 64,
        gpu_forward_metrics=None,
        tokenID_processor=SimpleNamespace(clean=clean, is_pd_producer=False),
        attn_metadata_builder=SimpleNamespace(
            temporary_profile_cache=temporary_pool,
            reset_cache_after_capture=lambda: None,
        ),
        drafter=SimpleNamespace(mtp_k=width - 1, verify_scheduler=None),
        forward=forward,
        model=torch.nn.Module(),
    )
    runner._dynamic_chunking = DynamicChunkingWorker(runner)
    monkeypatch.setattr(mixed_profile, "_batch", batch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    cuda = mixed_profile.torch.cuda
    monkeypatch.setattr(cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(cuda, "memory_allocated", lambda: memory["allocated"])
    monkeypatch.setattr(cuda, "memory_reserved", lambda: memory["reserved"])
    monkeypatch.setattr(cuda, "max_memory_allocated", lambda: memory["peak"])
    monkeypatch.setattr(cuda, "max_memory_reserved", lambda: memory["reserved"])
    monkeypatch.setattr(cuda, "mem_get_info", lambda: (1000 - memory["reserved"], 1000))
    monkeypatch.setattr(
        cuda, "memory_stats", lambda: {"num_alloc_retries": 0, "num_ooms": 0}
    )

    should_prime = enabled and max_seqs > 1
    assert mixed_profile.profile_mixed_memory(runner) == (
        205 if max_seqs > 1 else 130,
        0,
    )
    # Context-sized prefill metadata must also overlap the intermediate decode
    # workspace. A short-only sweep would miss the 105-byte live peak above.
    intermediate = mixed_profile_intermediate_shapes(
        64, max_seqs, width, 16384 - width + 1
    )
    for shape in intermediate:
        assert (shape, False, False) in events
        assert (shape, True, False) in events
    # The final allocation history follows the last cold boundary and ends
    # before profiling releases its scratch pool/cache. Ignore workspace probes.
    boundaries = [i for i, event in enumerate(events) if event == "empty"]
    profiled = events[boundaries[-2] + 1 : boundaries[-1]] if should_prime else []
    events.clear()
    cleaned = False
    assert mixed_profile.warmup_mixed_cache(runner) is should_prime
    expected = (
        [
            event
            for mode in ([True, False] if tbo else [False])
            for shape in mixed_profile._prime_shapes(runner)
            for event in ("clean", (shape, True, mode))
        ]
        + ["clean"]
        if should_prime
        else []
    )
    assert profiled == expected
    assert events == (["empty", *expected] if should_prime else [])
    assert (runner.config.enable_tbo, runner.config.enable_tbo_decode) == (tbo, False)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fail_forward", [False, True])
def test_capture_retains_eager_cache_only_in_startup_scope(
    monkeypatch, enabled, fail_forward
):
    from atom.utils import region_graph

    events = []
    graph = SimpleNamespace(
        capture_begin=lambda **kw: events.append(("begin", kw)),
        capture_end=lambda: events.append("end"),
    )

    @contextmanager
    def default_capture(g, pool, **kwargs):
        assert g is graph and pool == (1, 2)
        events.append("empty")
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "graph", default_capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))

    def forward():
        events.append("forward")
        if fail_forward:
            raise ValueError("forward failed")

    def record():
        with region_graph.retain_eager_cache(enabled):
            region_graph._record_whole(forward, pool=(1, 2))

    if fail_forward:
        with pytest.raises(ValueError, match="forward failed"):
            record()
    else:
        record()
    if enabled:
        assert events == [
            "sync",
            ("begin", {"pool": (1, 2), "capture_error_mode": "thread_local"}),
            "forward",
            "end",
        ]
    else:
        assert events == ["empty", "forward"]
    events.clear()
    region_graph._record_whole(lambda: None, pool=(1, 2))
    assert events == ["empty"]


@pytest.mark.parametrize("primed", [False, True])
def test_prefill_capture_preserves_primed_mixed_cache(
    monkeypatch, runner_module, primed
):
    events = []
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(disagg_is_decode=False)
    runner.attn_metadata_builder = SimpleNamespace(supports_token_graph=True)
    runner._record_tr_graphs = lambda: events.append("token")
    runner._record_prefill_req_graphs = lambda: events.append("request")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    from atom.utils.region_graph import retain_eager_cache

    with retain_eager_cache(primed):
        runner._record_prefill_graphs()
    assert events == (["token", "request"] if primed else ["token", "request", "empty"])


@pytest.mark.parametrize("previous_sizes", [[0], [1, 2, 4]])
def test_capture_priming_does_not_replay_released_decode_buckets(
    monkeypatch, runner_module, previous_sizes
):
    from atom.distributed import indexer_cp
    from atom.model_engine.recapture import RunnerRecapture

    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner._recapture = RunnerRecapture()
    runner.device = "cpu"
    runner.config = SimpleNamespace(
        capture_sizes=[1, 2, 4],
        max_num_seqs=4,
        max_num_batched_tokens=32,
        enable_mixed_prefill_decode=True,
        enable_tbo_decode=False,
        enforce_eager=False,
    )
    # A fresh startup has [0]; sleep/wake leaves the old ladder behind even
    # though the recordings were released. Exercise the real capture entry.
    runner.capture_sizes_np = np.asarray(previous_sizes, dtype=np.int32)
    runner.forward_vars = {}
    runner._tr_hybrid_active = lambda: False
    runner.start_capture_profiler = lambda: None
    monkeypatch.setattr(indexer_cp, "warmup_exchange", lambda *args: None)

    def all_gather(outputs, local, group):
        for output in outputs:
            output.copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    batch = SimpleNamespace(
        total_seqs_num=4,
        total_tokens_num=4,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=4,
        has_prefill=False,
        final_prefill_requests=lambda: 0,
    )

    class Primed(Exception):
        pass

    def prime():
        mode = runner_module.ForwardMode.decide(
            batch=batch,
            dp_size=2,
            dp_group=None,
            enforce_eager=False,
            step_needs_eager=False,
            capture_sizes=runner.capture_sizes_np,
            is_block_drafter=False,
            tbo_on=False,
            local_tbo=(False, False, 0, 0),
            max_seqlen_q=1,
            running_tokens_per_dp_rank=np.zeros(2, dtype=np.int32),
        )
        if mode.use_cudagraph:
            # Reproduce the missing-key failure from the actual empty store.
            runner.req_graph.replay(
                key=runner_module.request_bucket(mode.running_bs, 1)
            )
        assert not mode.use_cudagraph and mode.running_bs == 4
        raise Primed

    runner.warmup_kv_cache = prime
    with pytest.raises(Primed):
        runner.capture_cudagraph()


def test_a_capture_forgets_an_earlier_primed_cache(monkeypatch, runner_module):
    """A capture that fails before priming leaves no primed cache from the
    last one for the cap a failed recapture sets again."""
    from atom.distributed import indexer_cp
    from atom.model_engine.recapture import RunnerRecapture

    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner._recapture = RunnerRecapture()
    runner.device, runner.config = "cpu", SimpleNamespace(max_num_seqs=1)
    runner.primed_cache_bytes = 99
    monkeypatch.setattr(runner_module.torch_reserved_cap, "lift", lambda: None)

    def fail(*args):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(indexer_cp, "warmup_exchange", fail)
    with pytest.raises(RuntimeError, match="capture failed"):
        runner.capture_cudagraph()
    assert runner.primed_cache_bytes == 0


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("primed", [False, True])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_capture_uses_priming_result_for_request_and_prefill_cache(
    monkeypatch, runner_module, primed, diagnostics, override
):
    from atom.distributed import indexer_cp
    from atom.model_engine.recapture import RunnerRecapture
    from atom.utils import region_graph

    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner._recapture = RunnerRecapture()
    runner.enforce_eager = False
    # Simulate a prior failed recapture: a successful capture_cudagraph (e.g.
    # rollout wake) must clear graphs_failed and restore graphs_off = False.
    runner._recapture.graphs_failed = "prior oom"
    runner.graphs_off = True
    runner.device, runner.rank = "cpu", 0
    runner.rank_name = "rank_0"
    runner.state_checksum = Mock()
    runner._maybe_calibrate_dspark_sps = Mock()
    runner.config = SimpleNamespace(
        capture_sizes=[1],
        max_num_seqs=1,
        max_num_batched_tokens=32,
        enable_tbo_decode=False,
        disagg_is_decode=False,
        enable_mixed_prefill_decode=True,
        dcp_config=SimpleNamespace(comm_backend="auto"),
        gpu_memory_utilization=0.9,
        enforce_eager=False,
        # the drafter's (``mtp_k`` below): a decode graph's one token a request
        speculative_config=SimpleNamespace(num_speculative_tokens=0),
    )
    runner.forward_vars = {
        "input_ids": SimpleNamespace(gpu=torch.arange(7, 10)),
        "positions": SimpleNamespace(gpu=torch.zeros(1), np=np.zeros(1)),
        "outputs": torch.zeros(1),
    }
    runner.model = Mock(return_value=torch.zeros(1))
    runner.use_mrope = runner.mark_trace = False
    runner.verify_head = None
    runner._step_override = object() if override else None
    runner.running_tokens_per_dp_rank = np.zeros(1, dtype=np.int32)
    runner.profiled_activation_bytes = 7
    runner._bucket_ubatches = lambda *args: None
    runner._build_capture = lambda build, *args, **kwargs: build(*args, **kwargs)
    runner._tr_hybrid_active = lambda: False
    runner.start_capture_profiler = lambda: None

    def warm():  # as warmup_mixed_cache: what it primed, 0 when it skips
        runner.primed_cache_bytes = 6 if primed else 0
        return primed

    runner.warmup_kv_cache = Mock(side_effect=warm)
    runner._dspark_capture_q_buckets = lambda _: [1]
    runner.h2d_owner = Mock()
    metadata = object()
    runner.attn_metadata_builder = SimpleNamespace(
        blank_cache_write_targets=lambda: None,
        build_for_cudagraph_capture=lambda **kwargs: (metadata, SimpleNamespace()),
        publish_query_metadata=Mock(),
        supports_token_graph=False,
        reset_cache_after_capture=Mock(),
    )
    events = []
    runner._record_prefill_req_graphs = lambda: events.append("prefill")
    monkeypatch.setattr(indexer_cp, "warmup_exchange", lambda *args: None)
    monkeypatch.setattr(runner_module, "graph_capture", nullcontext)
    monkeypatch.setattr(runner_module, "set_forward_context", lambda **kwargs: None)
    monkeypatch.setattr(runner_module, "reset_forward_context", lambda: None)
    monkeypatch.setenv("ATOM_DIAG_DIR", "unused" if diagnostics else "")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (64, 128))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 10)
    allocated = iter([4])  # then 5: capture keeps 1 byte of the primed cache live
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: next(allocated, 5))
    caps = []
    monkeypatch.setattr(
        runner_module.torch_reserved_cap, "lift", lambda: caps.append("lift")
    )
    monkeypatch.setattr(
        runner_module.torch_reserved_cap,
        "apply",
        lambda headroom, room=0, cached=0: caps.append((room, cached)),
    )
    monkeypatch.setattr(region_graph, "graph_pool", lambda: (1, 2))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(
        torch.cuda,
        "CUDAGraph",
        lambda: SimpleNamespace(
            capture_begin=lambda **kw: events.append("begin"),
            capture_end=lambda: events.append("end"),
        ),
    )

    @contextmanager
    def default_capture(*args, **kwargs):
        torch.cuda.empty_cache()
        yield

    def draft_capture(*args):
        region_graph._record_whole(lambda: events.append("draft"))

    runner.drafter = SimpleNamespace(
        mtp_k=0,
        uses_confidence_schedule=False,
        context_kv_only=False,
        warmup_draft_graphs=draft_capture,
    )
    monkeypatch.setattr(torch.cuda, "graph", default_capture)
    runner.capture_profiler = nullcontext()

    runner.capture_cudagraph()
    assert runner._recapture.graphs_failed is None and runner.graphs_off is False
    assert runner._recapture.pool_resident is True
    assert isinstance(runner._recapture.graph_pool_bytes, int)
    runner.warmup_kv_cache.assert_called_once_with()
    # The torch cap, lifted while capturing, then set: the profiled peak, less
    # the primed cache capture left free.
    assert caps == ["lift", (7, 5 if primed else 0)]
    if primed:
        assert events == ["begin", "end", "begin", "draft", "end", "prefill"]
    else:
        assert events.count("empty") == 3 + (4 if diagnostics else 0)
        assert [e for e in events if e != "empty"] == ["draft", "prefill"]
    assert [call.args[0] for call in runner.state_checksum.call_args_list] == (
        ["capture_bs1_q1", "capture_draft", "capture_prefill", "post_capture"]
        if diagnostics
        else []
    )
    # A step override prepares its launches from the captured decode batch.
    if override:
        runner.model.startup.assert_called_once()
        tokens, startup_metadata = runner.model.startup.call_args.args
        assert tokens.tolist() == [7]  # one request, one token of the buffer
        assert startup_metadata is metadata
    else:
        runner.model.startup.assert_not_called()
    events.clear()
    region_graph.release_eager_cache()
    assert events == ["empty"]


def test_release_eager_cache_restores_nested_scope_on_error(monkeypatch, runner_module):
    from atom.utils.region_graph import release_eager_cache, retain_eager_cache

    empty = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    release_eager_cache()
    with retain_eager_cache(True):
        release_eager_cache()
        with (
            pytest.raises(RuntimeError, match="capture failed"),
            retain_eager_cache(False),
        ):
            release_eager_cache()
            raise RuntimeError("capture failed")
        release_eager_cache()
    release_eager_cache()
    assert empty.call_count == 3


def _startup_runners(monkeypatch, core, eager):
    calls = []
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(control_address="unused", data_parallel_size=1),
        tp_world_size=2,
        pipeline_parallel_size=1,
        pcp_group_size=1,
        runner_qualname="unused",
        is_multinode_tp=False,
        enable_dynamic_chunking=False,
        enforce_eager=eager,
        disagg_is_decode=False,
        weight_sync_runner=True,
        kv_transfer_config=None,
        prefill_admit_policy="interval",
        enable_dwdp=False,
    )

    def call(name, *args, **kwargs):
        calls.append(name)
        assert kwargs == {"wait_out": True}
        if name == "get_num_blocks":
            return {"num_kvcache_blocks": 16, "state_runtime": {}}
        if name == "capture_cudagraph":
            return 0, [1], 0
        return name != "warmup_kv_cache"  # False still completes the RPC.

    runners = SimpleNamespace(call_func=call)
    monkeypatch.setattr(core, "AsyncIOProcManager", lambda *a, **kw: runners)
    monkeypatch.setattr(core.threading, "Thread", Mock())
    monkeypatch.setattr(
        core, "init_exit_handler", lambda obj: setattr(obj, "_finalizer", Mock())
    )
    monkeypatch.setattr(core, "StateRuntime", SimpleNamespace(from_wire=lambda _: None))
    for name in (
        "_init_data_parallel",
        "_post_model_load_hook",
        "_freeze_after_startup",
    ):
        monkeypatch.setattr(core.EngineCore, name, lambda *args: None)
    monkeypatch.setattr(core, "Scheduler", Mock())
    monkeypatch.setattr(core.tracing, "initialize", Mock())
    return config, runners, calls


@pytest.mark.parametrize("eager", [False, True])
def test_engine_startup_runs_cache_hook_without_graphs(monkeypatch, caplog, eager):
    # Set, the torch cap warns where no capture will apply it.
    monkeypatch.setenv("ATOM_TORCH_CAP_HEADROOM_GIB", "6")
    with atom_without_aiter() as load:
        core = load("atom.model_engine.engine_core")
        config, _, calls = _startup_runners(monkeypatch, core, eager)

        class Initialized(Exception):
            pass

        def done(*args):
            raise Initialized

        monkeypatch.setattr(core, "ask_what_runners_cannot_take", done)
        with pytest.raises(Initialized), caplog.at_level("WARNING", logger="atom"):
            core.EngineCore(config, "unused", "unused")
        assert any("no torch cap" in r.message for r in caplog.records) is eager
        assert calls == [
            "get_num_blocks",
            "allocate_kv_cache",
            "warmup_kv_cache" if eager else "capture_cudagraph",
        ]


def test_engine_startup_reports_a_weight_release_refusal(monkeypatch):
    with atom_without_aiter() as load:
        core = load("atom.model_engine.engine_core")
        config, runners, _ = _startup_runners(monkeypatch, core, eager=False)
        refusal = {"weight_release": "cannot rebuild these weights"}

        def capabilities(method, payload, timeout):
            assert method == "get_worker_capabilities"
            return [
                RpcResult(
                    payload.request_id,
                    0,
                    value={"features": [], "unavailable": refusal},
                ),
                RpcResult(
                    payload.request_id,
                    1,
                    value={"features": ["weight_release"], "unavailable": {}},
                ),
            ]

        runners.utility_rpc = capabilities
        engine = core.EngineCore(config, "unused", "unused")
        kind, ready = engine.output_queue.get_nowait()
        assert kind == "READY"
        assert ready["weight_syncs_unavailable"] == refusal


@pytest.mark.parametrize(
    "budget,max_seqs,width,max_len",
    [
        (16384, 512, 8, 1048576),
        (16384, 512, 1, 8192),
        (16, 4, 8, 128),
        (2048, 2, 8, 512),
        (16, 1, 8, 128),
        (8, 4, 8, 128),
    ],
)
def test_intermediate_profile_has_bounded_schedulable_shapes(
    budget, max_seqs, width, max_len
):
    shapes = mixed_profile_intermediate_shapes(budget, max_seqs, width, max_len)
    if max_seqs < 2 or budget <= width:
        assert not shapes
        return
    assert shapes[0][1] == 0
    assert 2 <= len(shapes) <= 18
    assert len({p for p, _, _ in shapes}) == 1
    totals = [p + d * q for p, d, q in shapes]
    assert totals == sorted(set(totals))
    for p, d, q in shapes:
        assert p > 0 and q == width and p + d * q <= budget
        assert math.ceil(p / max_len) + d <= max_seqs
    if budget == 16384 and width == 8 and max_seqs == 512:
        assert shapes[1] == (16128, 2, 8)
        assert shapes[-1] == (16128, 32, 8)


@pytest.mark.parametrize(
    "decode_bs, width, bound, expected",
    [
        (0, 7, 64, []),
        # No sharded head, or unbounded: only the maximum.
        (128, 7, 0, [(0, 128, 7)]),
        # DEP8 MTP6 all2all: the maximum (896 tokens) runs the replicated head,
        # so add the largest sharded decode, 9 x 7 = 63 <= 64 tokens.
        (128, 7, 64, [(0, 128, 7), (0, 9, 7)]),
        # allgather's 12: one 7-token request is its largest sharded decode.
        (128, 7, 12, [(0, 128, 7), (0, 1, 7)]),
        # The maximum itself is within the bound: it already runs sharded.
        (9, 7, 64, [(0, 9, 7)]),
        (64, 1, 64, [(0, 64, 1)]),
        (65, 1, 64, [(0, 65, 1), (0, 64, 1)]),
        # Even one request is above the bound: no decode runs sharded.
        (128, 7, 6, [(0, 128, 7)]),
    ],
)
def test_dp_decode_profile_covers_the_sharded_head_at_its_bound(
    decode_bs, width, bound, expected
):
    """The mixed profile also runs the largest decode the DP-sharded head still
    takes when the maximum decode is above its token bound, so its exchange
    buffers are measured before KV sizing."""
    shapes = dp_decode_profile_shapes(decode_bs, width, bound)
    assert shapes == expected
    for _, n_decode, q in shapes[1:]:
        assert n_decode * q <= bound < decode_bs * width


@pytest.mark.parametrize(
    "decode_bs, width, bound, expected",
    [
        # Decode TBO pads an odd request count up by one before capture, so
        # the probe is the largest even count within the bound.
        (16, 1, 9, [(0, 16, 1), (0, 8, 1)]),
        (16, 1, 8, [(0, 16, 1), (0, 8, 1)]),
        (128, 7, 64, [(0, 128, 7), (0, 8, 7)]),
        # One request is odd too: no even count fits, so no probe.
        (16, 1, 1, [(0, 16, 1)]),
    ],
)
def test_dp_decode_profile_probe_is_even_under_decode_tbo(
    decode_bs, width, bound, expected
):
    shapes = dp_decode_profile_shapes(decode_bs, width, bound, tbo_decode=True)
    assert shapes == expected
    for _, n_decode, _ in shapes[1:]:
        assert n_decode % 2 == 0


def _lm_head(bound):
    """A `ParallelLMHead` (the loaded stand-in) holding token bound ``bound``."""
    from atom.model_ops.embed_head import ParallelLMHead

    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.dp_head_max_tokens = bound
    return head


def test_dp_head_bound_comes_from_the_models_heads(runner_module):
    class _NotAHead(torch.nn.Module):
        # Only `ParallelLMHead`s are read, whatever else carries the name.
        dp_head_max_tokens = 4096

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2), _lm_head(None), _lm_head(0), _lm_head(64), _NotAHead()
    )
    assert dp_head_max_tokens(model) == 64
    assert dp_head_max_tokens(torch.nn.Linear(2, 2)) == 0
    # Unbounded (None: argmax, `=0`, uncalibrated) needs no at-bound probe.
    assert dp_head_max_tokens(torch.nn.Sequential(_lm_head(None))) == 0
    # Measured 0: the sharded head never runs, so nothing to probe either.
    assert dp_head_max_tokens(torch.nn.Sequential(_lm_head(None), _lm_head(0))) == 0


@pytest.mark.parametrize(
    "drafter_k, spec_k, producer, expected",
    [
        # No speculation: one token per request, max_num_seqs binds.
        (None, None, False, (64, 1)),
        # The drafter's verify width.
        (6, 6, False, (64, 7)),
        # A PP stage without the drafter: the speculative config's width.
        (None, 3, False, (64, 4)),
        # A P/D producer never verifies: q=1 though it keeps its drafter.
        (6, 6, True, (64, 1)),
        (None, 3, True, (64, 1)),
    ],
)
def test_max_schedulable_decode_is_the_schedulers(
    drafter_k, spec_k, producer, expected
):
    """One helper gives the largest decode a rank can schedule to the DP
    decode warmup, the mixed profile and the lm_head calibration ladder."""
    from atom.model_engine.mixed_budget import max_schedulable_decode

    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=64,
            max_num_batched_tokens=4096,
            speculative_config=(
                None
                if spec_k is None
                else SimpleNamespace(num_speculative_tokens=spec_k)
            ),
        ),
        tokenID_processor=SimpleNamespace(is_pd_producer=producer),
    )
    if drafter_k is not None:
        runner.drafter = SimpleNamespace(mtp_k=drafter_k)
    assert max_schedulable_decode(runner) == expected
    # A tight token budget binds at the full width (224 // 7 = 32 requests).
    runner.config.max_num_batched_tokens = 224
    assert max_schedulable_decode(runner) == (min(64, 224 // expected[1]), expected[1])


@pytest.mark.parametrize("dp_size", [1, 8])
def test_sharded_head_bound_probe_is_profiled_not_primed(runner_module, dp_size):
    from atom.model_engine import mixed_profile

    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=512,
            max_num_batched_tokens=16384,
            max_model_len=8192,
            parallel_config=SimpleNamespace(data_parallel_size=dp_size),
            pipeline_parallel_size=1,
            enable_tbo_decode=False,
            speculative_config=None,
        ),
        warmup_max_tokens=lambda: 16384,
        drafter=SimpleNamespace(mtp_k=6),
        tokenID_processor=SimpleNamespace(is_pd_producer=False),
        model=torch.nn.Sequential(_lm_head(64)),
    )
    prime = mixed_profile._prime_shapes(runner)
    profile = mixed_profile._profile_shapes(runner)
    assert len(profile) == len(set(profile))
    assert set(prime) <= set(profile)
    at_bound = (0, 64 // 7, 7)
    assert at_bound not in prime
    assert (at_bound in profile) == (dp_size > 1)


@pytest.mark.parametrize("holds_head", [False, True])
def test_mixed_profile_runs_the_pp_agreed_bound_probe_on_every_stage(
    runner_module, monkeypatch, holds_head
):
    """Mixed scheduling with PP and DP: only the last stage holds the head,
    but the stages pass activations on, so every stage's mixed profile must
    run the same DP decode probes. A stage without the head takes the last
    stage's bound (64) from the PP MAX, so it runs the at-bound probe too;
    its own bound (0) would skip it and leave the stages on different
    forwards."""
    from atom.model_engine import mixed_profile

    reduced = []

    def pp_max(t, op=None, group=None):
        reduced.append((group, op))
        t.copy_(torch.maximum(t, torch.tensor([64])))

    monkeypatch.setattr(
        mixed_profile, "_pp_group", lambda: SimpleNamespace(device_group="pp")
    )
    monkeypatch.setattr(mixed_profile.torch.distributed, "all_reduce", pp_max)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=512,
            max_num_batched_tokens=16384,
            max_model_len=8192,
            parallel_config=SimpleNamespace(data_parallel_size=8),
            pipeline_parallel_size=2,
            enable_tbo_decode=False,
            speculative_config=SimpleNamespace(
                num_speculative_tokens=6, use_dspark=lambda: False
            ),
        ),
        device="cpu",
        warmup_max_tokens=lambda: 16384,
        tokenID_processor=SimpleNamespace(is_pd_producer=False),
        model=torch.nn.Sequential(
            _lm_head(64) if holds_head else torch.nn.Linear(2, 2)
        ),
    )
    if holds_head:
        runner.drafter = SimpleNamespace(mtp_k=6)
    profile = mixed_profile._profile_shapes(runner)
    assert (0, 512, 7) in profile and (0, 64 // 7, 7) in profile
    assert reduced == [("pp", torch.distributed.ReduceOp.MAX)]
    # The default (mixed-off) warmup runs this same list: one owner.
    assert mixed_profile.dp_decode_probe_shapes(runner) == [
        (0, 512, 7),
        (0, 64 // 7, 7),
    ]


def test_million_token_profile_does_not_materialize_history(monkeypatch):
    from atom.model_engine import mixed_profile

    original = mixed_profile.Sequence
    rows = []

    def bounded_sequence(tokens, **kwargs):
        # Fail before an accidental full-context allocation can multiply by 1024.
        assert len(tokens) <= 16384
        seq = original(tokens, **kwargs)
        rows.append(seq)
        return seq

    monkeypatch.setattr(mixed_profile, "Sequence", bounded_sequence)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=1048576, max_num_seqs=1024, speculative_config=None
        ),
        block_size=256,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    batch, _ = _batch(runner, 8192, 1023, 8, long_context=True)
    assert batch.total_seqs_num == 1024
    assert batch.total_tokens_num == 8192 + 1023 * 8
    assert batch.context_lens.tolist() == [1048570] * 2 + [8192] * 1022
    assert not batch.scheduled_tokens.any()
    assert all(isinstance(seq.token_ids, mixed_profile._ProfileTokens) for seq in rows)
    assert all(
        len(seq.token_ids) == seq.num_tokens == context
        for seq, context in zip(rows, batch.context_lens)
    )
    assert all(seq.token_ids[-1] == 0 for seq in rows)
    assert list(rows[-1].token_ids[-8:]) == [0] * 8


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("long_context", [False, True])
@pytest.mark.parametrize("block_drafter", [False, True])
@pytest.mark.parametrize("max_len", [256, 257])
def test_profile_addresses_include_full_draft_lookahead(
    width, long_context, block_drafter, max_len
):
    lookahead = 7 if block_drafter else 6
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=max_len,
            max_num_seqs=8,
            speculative_config=SimpleNamespace(use_dspark=lambda: block_drafter),
        ),
        block_size=64,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    for prefill, decodes, q in mixed_profile_shapes(400, 8, width, max_len - lookahead):
        batch, pages = _batch(runner, prefill, decodes, q, long_context=long_context)
        assert batch.num_spec_step == 7
        assert batch.total_tokens_num <= 400
        assert batch.total_seqs_num <= 8
        # The allocated table has room for the draft's lookahead and fits the
        # configured max-context metadata even when verification uses q=1.
        private_pages = []
        for context, table in zip(batch.context_lens, batch.block_tables):
            assert len(table) <= math.ceil(max_len / runner.block_size)
            assert len(table) * runner.block_size >= context + lookahead
            private_pages.extend(p for p in table if p)
        assert len(set(private_pages)) == len(private_pages)
        assert pages == max(private_pages) + 1
        assert all(
            len(draft) == 7 for draft in batch.scheduled_spec_decode_tokens[-decodes:]
        )


@pytest.mark.parametrize("decodes", [0, 2])
def test_profile_prefill_does_not_claim_verification_output_width(decodes):
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=1048576,
            max_num_seqs=512,
            speculative_config=SimpleNamespace(use_dspark=lambda: True),
        ),
        block_size=64,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    batch, _ = _batch(runner, 16128, decodes, 8, long_context=False)
    assert batch.num_spec_step == (7 if decodes else 0)
    assert batch.is_mixed == bool(decodes)
    assert batch.total_tokens_num == 16128 + decodes * 8


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("deferred", [False, True])
def test_pure_decode_profile_preserves_full_k_through_postprocess(
    runner_module, profile_runner_cls, monkeypatch, width, deferred
):
    from atom.model_ops import rejection_sampler

    runner = profile_runner_cls.__new__(profile_runner_cls)
    runner._true_vocab_size = 0
    runner._pp_ipc_rx = None
    runner._settle_outputs = None
    runner.config = SimpleNamespace(
        max_model_len=257,
        max_num_seqs=4,
        speculative_config=SimpleNamespace(use_dspark=lambda: True),
        parallel_config=SimpleNamespace(data_parallel_size=2),
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_dwdp=False,
    )
    runner.block_size = 64
    runner.pool_plan = SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2})
    runner.drafter = SimpleNamespace(
        mtp_k=7,
        is_block_drafter=True,
        uses_confidence_schedule=True,
        verify_scheduler=SimpleNamespace(ell_by_req={}, ell_nonblocking=lambda: None),
        context_kv_only=False,
        compute_draft_kv=Mock(),
        lossless=None,
        runner=runner,
    )
    runner._dspark_apply_q_bucket = lambda batch: width if width < 8 else None
    full, full_pages = _batch(runner, 0, 4, 8, long_context=True)
    batch, pages = _batch(runner, 0, 4, width, long_context=True)
    assert batch.block_tables == full.block_tables
    assert pages == full_pages
    assert batch.context_lens.tolist() == full.context_lens.tolist()
    assert runner.drafter.mtp_k == 7

    def all_gather(outputs, local, group):
        for output in outputs:
            output.copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(
        runner_module, "get_dp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    runner.enforce_eager = True
    runner.capture_sizes_np = np.array([0], dtype=np.int32)
    runner.running_tokens_per_dp_rank = np.zeros(2, dtype=np.int32)
    runner.tbo_decode_graphs = False
    runner._local_tbo_eligibility = lambda batch: (False, False, 0, 0)
    runner._producer_graph_shapes = lambda: None
    runner._cut_ubatches = lambda mode, batch: mode
    runner.prepare_sample = lambda batch, group, *_: (None, None, None, True, False)
    runner.h2d_groups = {"token_inputs": Mock(), "spec_decode": Mock()}
    lengths = batch.num_scheduled_tokens
    cu = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    runner.attn_metadata_builder = Mock(
        step_needs_eager=Mock(return_value=False),
        consumes_device_verdict=Mock(return_value=False),
        settles_spec_status=Mock(return_value=False),
        query_lengths=Mock(return_value=(batch.num_scheduled_tokens, False)),
        decode_spans=Mock(return_value=(4, lengths, cu)),
    )
    runner.arange_np = np.arange(32, dtype=np.int32)
    runner.forward_vars = {}
    for name in (
        "target_logits_indices",
        "cu_num_draft_tokens",
        "bonus_logits_indices",
    ):
        host = np.zeros(32, dtype=np.int32)
        runner.forward_vars[name] = SimpleNamespace(np=host, gpu=torch.from_numpy(host))
    runner.drafter.prepare_spec_decode_indices = lambda *args: (
        runner_module.Drafter.prepare_spec_decode_indices(runner.drafter, *args)
    )
    context = SimpleNamespace(spec_decode_metadata=None)

    def prepare_inputs(batch, ids, *, forward_mode, spec_decode_indices):
        context.spec_decode_metadata = runner_module.Drafter.calc_spec_decode_metadata(
            runner.drafter, ids, spec_decode_indices
        )
        context.context = SimpleNamespace(
            forward_mode=forward_mode,
            pcp_split=False,
            positions=torch.arange(4 * width),
        )

    runner.prepare_inputs = Mock(side_effect=prepare_inputs)
    runner.tokenID_processor = SimpleNamespace(
        is_pd_producer=False,
        is_pipeline_parallel=False,
        is_deferred_out=deferred,
        prev_batch=None,
        prev_rejected_num=np.zeros(4, dtype=np.int32),
        prev_bonus_num=np.zeros(4, dtype=np.int32),
        spec_status_queue=Mock(),
        input_ids=SimpleNamespace(gpu=torch.zeros(4 * width + 1, dtype=torch.int32)),
        prepare_input_ids=Mock(return_value=torch.zeros(4 * width, dtype=torch.int32)),
        prepare_sampled_ids=Mock(
            side_effect=lambda batch, ids, *args, **kwargs: (
                {rid: row[row >= 0].tolist() for rid, row in zip(batch.req_ids, ids)},
                {},
            )
        ),
    )
    for name in (
        "_advance_forward_vars",
        "_gate_staging_reuse",
        "_mark_staging_h2d_enqueued",
        "_record_forward_vars_event",
        "_record_kv_cache_ready",
        "_kv_after_forward",
    ):
        setattr(runner, name, Mock())
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(runner_module, "reset_forward_context", lambda: None)
    for name in ("get_tp_group", "get_pp_group"):
        monkeypatch.setattr(runner_module, name, lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(runner_module, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "sp_is_enabled", lambda: False)
    runner._served = runner.verify_head = runner.structured_output = None
    runner.forward_done_event = Mock()
    runner.run_model = lambda ids, batch: torch.zeros(len(ids), 2)
    runner.model = SimpleNamespace(
        compute_logits=lambda hidden: torch.zeros(len(hidden), 8)
    )
    runner.sampler = lambda **kwargs: torch.arange(4, dtype=torch.int32)
    runner.rejection_sampler = rejection_sampler.RejectionSampler()
    drafts = np.zeros((4, 7), dtype=np.int32)
    runner.propose_draft_token_ids = Mock(return_value=drafts)

    # Replace only GPU kernels: retain the real sampler's full-K allocation,
    # metadata construction, postprocess reshape/gather, and draft dispatch.
    class AcceptAll:
        def __getitem__(self, grid):
            def launch(
                out,
                status,
                cu_drafts,
                ids,
                indices,
                target,
                bonus,
                bonus_indices,
                k,
                **kwargs,
            ):
                counts = torch.diff(cu_drafts, prepend=cu_drafts.new_zeros(1))
                out.fill_(-1)
                for i, n in enumerate(counts.tolist()):
                    out[i, :n] = 0
                    out[i, n] = bonus[i]
                status[0] = counts
                status[1] = k - counts
                status[2] = bonus_indices

            return launch

    monkeypatch.setattr(
        rejection_sampler, "rejection_greedy_sample_kernel", AcceptAll()
    )
    monkeypatch.setattr(
        rejection_sampler,
        "topk_select",
        lambda logits, *a, **k: (None, logits.argmax(-1)),
    )
    monkeypatch.setattr(rejection_sampler, "RELAXED_TOP_N", 1)
    result = runner.forward(batch)
    mode = runner.prepare_inputs.call_args.kwargs["forward_mode"]
    assert not mode.is_prefill and mode.running_tokens_are_unified
    assert mode.max_seqlen_q == width
    assert mode.running_bs == 4 and mode.running_tokens == 4 * width
    assert runner.tokenID_processor.prepare_input_ids.call_args.args[1] == width
    metadata = context.spec_decode_metadata
    assert batch.num_spec_step == metadata.num_spec_steps == 7
    assert metadata.num_draft_tokens_np.tolist() == [width - 1] * 4
    sampled = runner.tokenID_processor.prepare_sampled_ids.call_args.args[1]
    assert sampled.shape == (4, 8)
    torch.testing.assert_close(
        sampled[:, width - 1], torch.arange(4, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.propose_draft_token_ids.call_args.args[3],
        torch.arange(4, dtype=torch.int32),
    )
    assert result.draft_token_ids is drafts


@pytest.mark.parametrize("max_seqs", [512, 1024])
@pytest.mark.parametrize("budget", [2048, 16384])
@pytest.mark.parametrize("width", [1, 8])
def test_long_context_work_is_bounded_without_reducing_query_shapes(
    max_seqs, budget, width
):
    max_len = 1048576 - 7
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=1048576,
            max_num_seqs=max_seqs,
            speculative_config=SimpleNamespace(use_dspark=lambda: True),
        ),
        block_size=256,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    for prefill, decodes, q in reversed(
        mixed_profile_shapes(budget, max_seqs, width, max_len)
    ):
        short, _ = _batch(runner, prefill, decodes, q, long_context=False)
        long, _ = _batch(runner, prefill, decodes, q, long_context=True)
        # The full token and sequence envelopes still reach the model/drafter.
        assert long.total_tokens_num == short.total_tokens_num == prefill + decodes * q
        assert long.total_seqs_num == short.total_seqs_num == 1 + decodes
        assert long.num_spec_step == short.num_spec_step == 7
        # At c=1024 this is about 10M logical positions, rather than 1B.
        assert sum(long.context_lens) <= 2 * max_len + (max_seqs - 2) * 8192
        assert long.context_lens[:2].tolist() == [max_len, max_len]
        assert all(context == 8192 for context in long.context_lens[2:])


@pytest.mark.parametrize("fail_unsplit", [False, True])
@pytest.mark.parametrize("confidence", [False, True])
@pytest.mark.parametrize("dp_attention,dp_size", [(False, 1), (False, 2), (True, 2)])
@pytest.mark.parametrize("token_budget", [17, 64])
@pytest.mark.parametrize("cache_multiplier", [1, 3])
@pytest.mark.parametrize("tbo", [False, True])
def test_profile_budgets_live_and_retained_cache_and_releases_scratch(
    monkeypatch,
    runner_module,
    profile_runner_cls,
    fail_unsplit,
    confidence,
    dp_attention,
    dp_size,
    token_budget,
    cache_multiplier,
    tbo,
):
    from atom.model_engine import mixed_profile
    from atom.spec_decode.dspark_verify import VerifyScheduler
    from atom.utils.forward_context import ForwardMode

    verify = VerifyScheduler.__new__(VerifyScheduler)
    verify._ell_map = {}
    verify._ell_pending = []

    config = SimpleNamespace(
        enable_tbo=tbo,
        max_num_seqs=4,
        enable_mixed_prefill_decode=True,
        max_num_batched_tokens=token_budget * (1 if dp_attention else dp_size),
        max_model_len=16384,
        speculative_config=(
            SimpleNamespace(use_dspark=lambda: True) if confidence else None
        ),
        enable_dp_attention=dp_attention,
        enable_tbo_decode=False,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        pipeline_parallel_size=1,
    )
    memory = {"allocated": 80, "reserved": 80, "peak": 85, "reserved_peak": 85}
    observed = []
    modes = []
    decode_contexts = []
    shapes = []
    cache_clears = []
    pool_open = False
    pool_pages = 0

    def all_gather(outputs, local, group):
        for output in outputs:
            output.copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)

    @contextmanager
    def temporary_pool(pages):
        nonlocal pool_open, pool_pages
        pool_open = True
        pool_pages = pages
        memory.update(allocated=100, reserved=100)
        try:
            yield
        finally:
            pool_open = False
            memory["allocated"] = 80

    def forward(self, batch):
        assert runner.gpu_forward_metrics is None
        assert max(page for table in batch.block_tables for page in table) < pool_pages
        observed.append(memory["reserved"])
        modes.append((config.enable_tbo, config.enable_tbo_decode))
        pure_decode = not batch.has_prefill
        width = 8 if confidence else 1
        q = (
            int(batch.num_scheduled_tokens[-1])
            if batch.total_seqs_num_decode
            else width
        )
        shapes.append((batch.total_tokens_num_prefill, batch.total_seqs_num_decode, q))
        if pure_decode:
            # Exercise the real batch, including the full-K metadata that
            # postprocess/drafting need. No profile-only forward argument.
            assert not batch.is_mixed and not batch.is_dummy_run
            width = 8 if confidence else 1
            assert batch.num_spec_step == width - 1
            assert batch.total_seqs_num_decode <= (
                2
                if confidence and token_budget == 17 and (dp_attention or dp_size == 1)
                else 4
            )
            assert batch.total_tokens_num == batch.total_seqs_num_decode * width
            assert batch.total_tokens_num <= config.max_num_batched_tokens
            if confidence:
                assert batch.scheduled_spec_decode_tokens.shape == (
                    batch.total_seqs_num_decode,
                    width - 1,
                )
            else:
                assert batch.scheduled_spec_decode_tokens is None
            assert (batch.num_scheduled_tokens == width).all()
            mode = ForwardMode.decide(
                batch=batch,
                dp_size=2,
                dp_group=None,
                enforce_eager=False,
                step_needs_eager=False,
                capture_sizes=np.asarray([0], dtype=np.int32),
                is_block_drafter=confidence,
                tbo_on=False,
                local_tbo=(False, False, 0, 0),
                max_seqlen_q=width,
                running_tokens_per_dp_rank=np.zeros(2, dtype=np.int32),
            )
            assert mode.running_tokens_are_unified and not mode.is_prefill
            assert mode.running_tokens == batch.total_tokens_num
            assert not mode.use_cudagraph  # KV profiling precedes graph capture.
            decode_contexts.append(
                (batch.total_seqs_num_decode, width, max(batch.context_lens))
            )
        if confidence:
            verify._ell_map = {42: 1}
            verify._ell_pending.append(object())
        if fail_unsplit and not config.enable_tbo and (pure_decode or dp_size == 1):
            raise RuntimeError("unsplit forward failed")
        allocated, reserved = (148, 170) if pure_decode else (128, 140)
        if config.enable_tbo:
            allocated, reserved = 120, 130
        # Only the cold priming pass is retained; discard the probes' history.
        reserved *= cache_multiplier if len(cache_clears) == 3 else 100
        memory.update(peak=allocated, reserved_peak=reserved, reserved=reserved)
        memory["non_torch"] = 13 if pure_decode else 7

    # Retain the real rollout override between profiling and model execution.
    monkeypatch.setattr(runner_module.ModelRunner, "forward", forward)
    runner = profile_runner_cls.__new__(profile_runner_cls)
    runner.__dict__.update(
        config=config,
        gpu_forward_metrics=object(),
        max_bs=4,
        block_size=1,
        warmup_max_tokens=lambda: token_budget,
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
        attn_metadata_builder=SimpleNamespace(temporary_profile_cache=temporary_pool),
        tokenID_processor=SimpleNamespace(clean=lambda: None, is_pd_producer=False),
        model=torch.nn.Module(),
    )
    if confidence:
        runner.drafter = SimpleNamespace(mtp_k=7, verify_scheduler=verify)
    cuda = mixed_profile.torch.cuda
    monkeypatch.setattr(cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(
        cuda,
        "empty_cache",
        lambda: (
            cache_clears.append(True),
            memory.update(reserved=memory["allocated"]),
        ),
    )
    monkeypatch.setattr(cuda, "memory_allocated", lambda: memory["allocated"])
    monkeypatch.setattr(cuda, "memory_reserved", lambda: memory["reserved"])
    monkeypatch.setattr(cuda, "max_memory_allocated", lambda: memory["peak"])
    monkeypatch.setattr(cuda, "max_memory_reserved", lambda: memory["reserved_peak"])
    monkeypatch.setattr(
        cuda,
        "mem_get_info",
        lambda: (1000 - memory["reserved"] - memory["non_torch"], 1000),
    )

    original_metrics = runner.gpu_forward_metrics
    if fail_unsplit:
        with pytest.raises(RuntimeError, match="unsplit forward failed"):
            mixed_profile.profile_mixed_memory(runner)
    else:
        # Charge live demand OR the cache left by the actual priming pass,
        # excluding scratch KV and the 100x discarded workspace-probe history.
        expected_retained = (170 if dp_size > 1 else 140) * cache_multiplier - 100
        assert mixed_profile.profile_mixed_memory(runner) == (
            80 + max(48, expected_retained),
            13,
        )
        if dp_size > 1:
            rows = 2 if confidence and token_budget == 17 and dp_attention else 4
            width = 8 if confidence else 1
            max_context = 16377 if confidence else 16384
            assert (rows, width, 8192) in decode_contexts
            assert (rows, width, max_context) in decode_contexts
        intermediate = mixed_profile_intermediate_shapes(
            token_budget, 4, 8 if confidence else 1, 16377 if confidence else 16384
        )
        assert set(intermediate) <= set(shapes)
        assert {(0, n, q) for _, n, q in intermediate if n} <= set(shapes)
        repeats = 2 if tbo else 1
        prime_shapes = mixed_profile._prime_shapes(runner) * repeats
        assert shapes[-len(prime_shapes) :] == prime_shapes
        short_probes = mixed_profile._profile_shapes(runner)
        long_probes = [s for s in short_probes if s[0] and s not in prime_shapes]
        assert (
            shapes[: -len(prime_shapes)]
            == short_probes * repeats + long_probes * repeats
        )
        assert observed[-len(prime_shapes)] == 100
    assert not pool_open
    assert runner.gpu_forward_metrics is original_metrics
    assert observed
    assert verify._ell_pending == []
    assert verify.ell_by_req == {}
    assert (config.enable_tbo, config.enable_tbo_decode) == (tbo, False)
    assert modes[0] == (tbo, False) and (False, False) in modes


@pytest.fixture
def builder_cls():
    with atom_without_aiter() as load:
        yield load(
            "atom.model_ops.attentions.deepseek_v4_attn"
        ).DeepseekV4AttentionMetadataBuilder


@pytest.mark.parametrize("fail_forward", [False, True])
def test_profile_drops_region_layout_when_serving_reuses_addresses(
    monkeypatch, builder_cls, fail_forward
):
    storage = torch.zeros(128, dtype=torch.uint8)
    plane = torch.zeros(64, dtype=torch.uint8)
    serving = storage.view(2, 4, 16)
    plan = SimpleNamespace(entries={})
    plan.with_paged_entries = lambda blocks: plan
    runner = SimpleNamespace(
        model=torch.nn.Module(),
        pool_plan=plan,
        config=SimpleNamespace(speculative_config=None),
        index_pool=serving,
    )
    builder = SimpleNamespace(
        model_runner=runner,
        pool_geometry=SimpleNamespace(envelope_rows=4),
        num_blocks=4,
        csa_layers=[0, 1],
        _page_unit_region_owners=(),
        _kv_planes=lambda: [plane],
        _plane_row_widths=lambda: [8],
        _indexer_page_pools=lambda: [(runner.index_pool, None)],
        allocate_kv_cache_tensors=lambda **_: {
            "index_pool": storage[:64].view(2, 2, 16)
        },
        allocate_per_req_cache=lambda _: {},
        build_kv_cache_tensor=lambda _: None,
    )
    runner.attn_metadata_builder = builder
    builder._invalidate_pool_caches = lambda: builder_cls._invalidate_pool_caches(
        builder
    )
    builder.warmup_per_req_cache = lambda: builder_cls._page_unit_regions(builder)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def profile():
        with builder_cls.temporary_profile_cache(builder, 2):
            bases, _ = builder_cls._page_unit_regions(builder)
            assert bases[-1] == storage.data_ptr() + 32
            if fail_forward:
                raise RuntimeError("profile failed")

    if fail_forward:
        with pytest.raises(RuntimeError, match="profile failed"):
            profile()
    else:
        profile()
    assert runner.index_pool is serving
    bases, _ = builder_cls._page_unit_regions(builder)
    assert bases[-1] == serving.data_ptr() + serving.stride(0)


@pytest.mark.parametrize("fail_forward", [False, True])
@pytest.mark.parametrize("independent_draft", [False, True])
def test_temporary_pool_restores_registered_buffers(
    monkeypatch, fail_forward, independent_draft, builder_cls
):
    module = torch.nn.Module()
    placeholder = torch.ones(1)
    module.register_buffer("kv_cache", placeholder)
    module.scale = placeholder
    old_plan = SimpleNamespace()
    plan = SimpleNamespace(entries={})
    old_plan.with_paged_entries = lambda blocks: plan
    runner = SimpleNamespace(
        model=module,
        pool_plan=old_plan,
        config=SimpleNamespace(speculative_config=None),
    )
    weak_pools = []

    def allocate(**kwargs):
        pool = torch.zeros(64)
        weak_pools.append(weakref.ref(pool))
        return {"test_pool": pool}

    def bind(layer):
        layer.kv_cache = runner.test_pool[:8]
        layer.scale = runner.test_pool[8:16]
        layer.new_view = runner.test_pool[16:24]

    builder = SimpleNamespace(
        model_runner=runner,
        pool_geometry="original",
        num_blocks=0,
        allocate_kv_cache_tensors=allocate,
        allocate_per_req_cache=lambda entries: {},
        warmup_per_req_cache=lambda: None,
        build_kv_cache_tensor=bind,
        _invalidate_pool_caches=lambda: None,
    )
    runner.attn_metadata_builder = builder
    draft = torch.nn.Module()
    draft.register_buffer("kv_cache", placeholder)
    if independent_draft:
        runner.config.speculative_config = object()
        runner.drafter = SimpleNamespace(model=draft)

        def bind_draft(layer):
            layer.kv_cache = runner.test_pool[24:32]
            return layer.kv_cache

        runner.draft_kv_builder = SimpleNamespace(build_kv_cache_tensor=bind_draft)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def profile():
        with builder_cls.temporary_profile_cache(builder, 64):
            assert module.kv_cache.numel() == 8
            assert module.scale.numel() == 8
            if independent_draft:
                assert draft.kv_cache.numel() == 8
                assert draft.kv_cache.data_ptr() == runner.test_pool[24:].data_ptr()
            if fail_forward:
                raise RuntimeError("forward failed")

    if fail_forward:
        with pytest.raises(RuntimeError, match="forward failed"):
            profile()
    else:
        profile()
    gc.collect()
    assert module.kv_cache is placeholder
    assert module.scale is placeholder
    assert draft.kv_cache is placeholder
    assert not hasattr(module, "new_view")
    assert not hasattr(runner, "test_pool")
    assert runner.pool_plan is old_plan
    assert all(ref() is None for ref in weak_pools)


def test_binding_falls_back_only_for_unrecognized_draft_modules():
    from atom.model_engine.kv_cache_binding import kv_cache_bindings

    target, draft, shared = object(), object(), object()
    target_calls, draft_calls = [], []

    def target_bind(module):
        target_calls.append(module)
        return "target" if module is target else "shared"

    def draft_bind(module):
        draft_calls.append(module)
        return "draft" if module is draft else None

    runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [target]),
        drafter=SimpleNamespace(model=SimpleNamespace(modules=lambda: [draft, shared])),
        config=SimpleNamespace(speculative_config=object()),
        attn_metadata_builder=SimpleNamespace(build_kv_cache_tensor=target_bind),
        draft_kv_builder=SimpleNamespace(build_kv_cache_tensor=draft_bind),
    )
    assert list(kv_cache_bindings(runner)) == [
        (target, "target"),
        (draft, "draft"),
        (shared, "shared"),
    ]
    assert target_calls == [target, shared]
    assert draft_calls == [draft, shared]


def _budgeted_runner(
    monkeypatch,
    runner_module,
    *,
    paged_state,
    daemon_extra_gib,
    keeps_request_state,
    kv_transfer_config=None,
    state_transfer_slots=0,
):
    """A runner whose `get_num_blocks` profiles a mixed step on CPU stand-ins;
    returns it and the `profile_mixed_memory` mock."""
    import torch

    from atom.model_engine.kv_block import STATE_SLOT_CLASS
    from atom.model_engine.state_runtime import DEFAULT_STATE_RUNTIME, StateTransfer
    from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
        PoolPlan,
        page_pool,
        state_pool,
    )

    gib = 1 << 30
    stats = {
        "allocated_bytes.all.peak": 102 * gib,
        "allocated_bytes.all.current": 100 * gib,
    }
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: stats)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda: ((100 - daemon_extra_gib) * gib, 200 * gib)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 100 * gib)
    monkeypatch.setattr(
        runner_module, "daemon_load_extra", lambda: daemon_extra_gib * gib
    )
    monkeypatch.setattr(
        runner_module.KVConnectorFactory, "kv_budget_reserve_bytes", lambda config: 0
    )
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.device = "cpu"
    runner.block_size = 4
    runner.pool_plan = PoolPlan.empty()
    runner.state_runtime = DEFAULT_STATE_RUNTIME
    runner.config = SimpleNamespace(
        hf_config=SimpleNamespace(head_dim=128),
        enable_mixed_prefill_decode=True,
        enforce_eager=False,
        max_num_seqs=4,
        max_model_len=64,
        gpu_memory_utilization=0.9,
        pipeline_parallel_size=1,
        is_multinode_tp=False,
        enable_rapidserve=False,
        kv_transfer_config=kv_transfer_config,
        disagg_is_decode=False,
        enable_dwdp=False,
    )
    runner.drafter = SimpleNamespace(uses_confidence_schedule=True, mtp_k=7)
    runner._tr_hybrid_active = lambda: False
    runner._dspark_capture_q_buckets = lambda q: [1, 2, 4, 8]
    runner._sub_pool_specs = lambda: [page_pool(gib)] + (
        [state_pool(STATE_SLOT_CLASS, 512, entries_per_req=1)] if paged_state else []
    )
    runner.attn_metadata_builder = SimpleNamespace(
        state_owner=None,
        supports_token_graph=False,
        state_transfer_slots=lambda: state_transfer_slots,
        state_transfer=lambda: (
            StateTransfer.copy("test-layout")
            if paged_state
            else DEFAULT_STATE_RUNTIME.transfer
        ),
        checkpoint_image_bytes=lambda: 256,
        checkpoint_page_unit_bytes=lambda: gib,
        sub_pool_specs=runner._sub_pool_specs,
        keeps_request_state=lambda: keeps_request_state,
        prefill_req_graph_sizes=(),
    )

    def profile(runner):
        spec = runner.state_runtime.checkpoint_spec
        if paged_state:
            assert spec is not None
            assert (spec.page_unit_bytes, spec.slot_bytes, spec.image_bytes) == (
                gib,
                512,
                256,
            )
            assert spec.layout_id == "test-layout"
        else:
            assert spec is None
        stats["allocated_bytes.all.peak"] = 100 * gib
        return 112 * gib, (2 + daemon_extra_gib) * gib

    profile = Mock(side_effect=profile)
    monkeypatch.setattr(runner_module, "profile_mixed_memory", profile)
    return runner, profile


@pytest.mark.parametrize("keeps_request_state", [False, True])
@pytest.mark.parametrize("paged_state", [False, True])
@pytest.mark.parametrize("daemon_extra_gib", [0, 3])
def test_mixed_profile_is_not_charged_to_graph_pools(
    monkeypatch,
    caplog,
    paged_state,
    daemon_extra_gib,
    keeps_request_state,
    runner_module,
):
    runner, profile = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=paged_state,
        daemon_extra_gib=daemon_extra_gib,
        keeps_request_state=keeps_request_state,
    )
    with caplog.at_level("INFO", logger="atom"):
        result = runner.get_num_blocks()
    # 180 GiB budget - 112 live - 2 non-torch - 1.6 graphs - 4 safety.
    assert result["num_kvcache_blocks"] == 60
    assert result["keeps_request_state"] is keeps_request_state
    assert profile.call_count == 1
    assert sum("Memory budget:" in r.message for r in caplog.records) == 1


def test_get_num_blocks_checks_the_connector_reserve_on_the_agreed_free(
    monkeypatch, runner_module
):
    """`get_num_blocks` checks the connector reserve on the group-agreed
    `free`: a rank with room of its own still raises when a peer is short,
    so no rank raises alone while the others wait in the next collective."""
    import sys

    gib = 1 << 30
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    monkeypatch.setattr(
        runner_module.KVConnectorFactory,
        "kv_budget_reserve_bytes",
        lambda config: 2 * gib,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    pair = SimpleNamespace(world_size=2, cpu_group=None)
    monkeypatch.setattr(runner_module, "get_tp_group", lambda: pair)
    monkeypatch.setattr(runner_module, "get_pcp_group", lambda: pair)
    # The peer has 1 GiB free, below the 2 GiB reserve; this rank has 100.
    agreement = sys.modules[runner_module.agree_kv_budget.__module__]
    monkeypatch.setattr(agreement, "group_min", lambda value, group: min(value, gib))
    with pytest.raises(RuntimeError, match="KV connector"):
        runner.get_num_blocks()


def test_get_num_blocks_refuses_a_peers_bad_reading_with_the_plan(
    monkeypatch, runner_module
):
    """With ATOM_KV_MEMORY_PLAN a rank whose own reading is fine still raises
    when a peer's driver reports more free than total, so no rank raises alone."""
    monkeypatch.setenv("ATOM_KV_MEMORY_PLAN", "1")
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    pair = SimpleNamespace(world_size=2, cpu_group=None)
    monkeypatch.setattr(runner_module, "get_tp_group", lambda: pair)
    monkeypatch.setattr(runner_module, "get_pcp_group", lambda: pair)
    votes = []
    monkeypatch.setattr(
        runner_module, "group_agree", lambda ok, group: votes.append(ok) and False
    )
    with pytest.raises(RuntimeError, match="here or on a peer rank"):
        runner.get_num_blocks()
    assert votes and votes[0] is True  # this rank's own reading was fine


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
_CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}


@pytest.mark.parametrize(
    "kv_transfer_config, slots, keeps",
    [
        (_PRODUCER, 8, True),
        (_PRODUCER, 0, False),
        (_CONSUMER, 8, False),
        (None, 8, False),
    ],
)
def test_get_num_blocks_reports_a_deferred_producer_keeps_request_state(
    monkeypatch, runner_module, kv_transfer_config, slots, keeps
):
    """The engine reads `keeps_request_state` from what `get_num_blocks`
    ships (`EngineCore`), not from the runner's helper: a deferred producer
    with state transfer slots keeps final-chunk events per request, so the
    shipped entry is True even though its attention builder keeps none."""
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=True,
        daemon_extra_gib=0,
        keeps_request_state=False,
        kv_transfer_config=kv_transfer_config,
        state_transfer_slots=slots,
    )
    result = runner.get_num_blocks()
    assert result["state_transfer_slots"] == slots
    assert (runner._final_chunk_ready == {}) is keeps
    assert result["keeps_request_state"] is keeps


def test_the_torch_cap_gets_the_profiled_activation_peak(monkeypatch, runner_module):
    """`ATOM_TORCH_CAP_HEADROOM_GIB` must leave torch room for the activation
    peak `get_num_blocks` profiled: the 112 GiB mixed peak less the 100 GiB
    live then, not the whole peak (nor 0, which sets no cap)."""
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    runner.get_num_blocks()
    seen = []
    monkeypatch.setattr(
        runner_module.torch_reserved_cap,
        "apply",
        lambda headroom, device=None, room=0, cached=0: seen.append(
            (headroom, room, cached)
        ),
    )
    monkeypatch.setenv("ATOM_TORCH_CAP_HEADROOM_GIB", "6")
    runner._cap_torch_allocator(5 << 30)
    assert seen == [(6.0, 12 << 30, 5 << 30)]


def test_the_memory_plan_sizes_the_pool_and_reaches_the_settle_and_report(
    monkeypatch, runner_module
):
    """`ATOM_KV_MEMORY_PLAN=1` through `get_num_blocks`: the plan replaces the
    formula's budget, and the plan it saves is the one the settle checks and the
    stage reports."""
    import torch

    from atom.model_engine.memory_plan import DeviceMemory, StageMemoryReport

    gib = 1 << 30
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    runner.label, runner.rank = "stage0", 0
    off = runner.get_num_blocks()["num_kvcache_blocks"]
    runner.pool_plan = runner_module.PoolPlan.empty()
    monkeypatch.setenv("ATOM_KV_MEMORY_PLAN", "1")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    on = runner.get_num_blocks()["num_kvcache_blocks"]
    plan = runner.memory_plan
    # The 2 GiB the mixed step allocated outside torch on first use is the margin
    # (the floor is 2 GiB too); no 2% share comes off the 180 GiB budget.
    assert plan.total == 200 * gib and plan.margin == 2 * gib
    assert plan.kv_bytes == runner.pool_plan.total_reserved_bytes == on * gib
    assert on > off

    runner.config.parallel_config = SimpleNamespace(
        pipeline_parallel_rank=0, pp_stage_memory_addr=""
    )
    live = plan.planned_peak - plan.workspace - plan.non_torch
    monkeypatch.setattr(
        runner_module,
        "read_device_memory",
        lambda device: DeviceMemory(
            total=200 * gib,
            free=200 * gib - live - plan.non_torch,
            reserved=live,
            allocated=live,
        ),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setenv("ATOM_STAGE_MEMORY_SLACK_GIB", "0")
    runner._settle_memory_plan("CUDA graph capture")
    report = StageMemoryReport.from_wire(runner.memory_report())
    assert report.planned_peak == plan.planned_peak and report.headroom == 0


def test_the_memory_plan_counts_its_margin_in_the_pool_too_small_advice(
    monkeypatch, runner_module
):
    """Under the plan the budget never passes total - margin, so per-request
    pools that would fit below 1.0 without the margin get the "even 1.0 is
    insufficient" advice, not a utilization that cannot work."""
    import torch

    from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
        InsufficientPoolBudget,
    )

    gib = 1 << 30
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    runner.label, runner.rank = "stage0", 0
    monkeypatch.setenv("ATOM_KV_MEMORY_PLAN", "1")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    # Free memory is not the binding limit, so the advice is about utilization.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (199 * gib, 200 * gib))
    plan_pools = runner_module.plan_pools

    def pools_too_large(specs, available, max_num_seqs):
        if available >= 200 * gib:  # the per-request sizing at full HBM
            return plan_pools(specs, available, max_num_seqs)
        # Fits under 1.0 x total (about 199.6 GiB with the overhead), not
        # under total - margin (198 GiB).
        raise InsufficientPoolBudget(84 * gib, available, max_num_seqs)

    monkeypatch.setattr(runner_module, "plan_pools", pools_too_large)
    with pytest.raises(RuntimeError, match="Even --gpu-memory-utilization 1.0"):
        runner.get_num_blocks()


@pytest.mark.parametrize("req_sizes", [(), (1, 2)])
@pytest.mark.parametrize("sizes", ["256,512", "", "8192"])
def test_the_memory_plan_counts_the_prefill_graph_reserve_once(
    monkeypatch, caplog, runner_module, sizes, req_sizes
):
    """The prefill token graphs' reserve lives in the graph estimate
    (`_prefill_token_graph_overhead`): the plan takes it there and adds no copy
    of it. Only the request-bucket graphs, which no estimate counts, get the 2%
    share they otherwise come out of. So the KV pool shrinks by each once
    (nothing when no bucket will be recorded: none set, or all over the limit)."""
    import torch

    gib = 1 << 30
    monkeypatch.setenv("ATOM_KV_MEMORY_PLAN", "1")
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", sizes)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def plan(records):
        runner, _ = _budgeted_runner(
            monkeypatch,
            runner_module,
            paged_state=False,
            daemon_extra_gib=0,
            keeps_request_state=False,
        )
        runner.label, runner.rank = "stage0", 0
        runner.warmup_max_tokens = lambda: 4096
        runner.warmup_tokens = 4096
        runner.attn_metadata_builder.supports_token_graph = records
        runner.attn_metadata_builder.prefill_req_graph_sizes = (
            req_sizes if records else ()
        )
        token = []
        overhead = runner._prefill_token_graph_overhead
        runner._prefill_token_graph_overhead = (
            lambda act: token.append(overhead(act)) or token[-1]
        )
        plans = []
        measure = runner._measured_memory_plan
        runner._measured_memory_plan = lambda *a: plans.append(measure(*a)) or plans[0]
        runner.get_num_blocks()
        return plans[0], sum(token)

    without, none = plan(False)
    caplog.clear()
    with caplog.at_level("INFO", logger="atom"):
        memory, token = plan(True)
    assert none == 0
    assert (token > 0) == (sizes == "256,512")
    req = int(200 * gib * 0.02) if req_sizes else 0
    reserves = dict(memory.reserves)
    assert "prefill_graphs" not in reserves
    assert reserves["prefill_req_graphs"] == req
    assert reserves["cudagraph"] - dict(without.reserves)["cudagraph"] == token
    # The budget line names the plan's margin and reserves, not the 2% share.
    (line,) = [r.message for r in caplog.records if "Memory budget:" in r.message]
    assert "safety=" not in line and "free_after_runtime=" in line
    assert f"margin={memory.margin / gib:.2f}GB" in line
    assert f"prefill_req_graphs:{req / gib:.2f}GB" in line
    assert without.kv_by_budget - memory.kv_by_budget == token + req


@pytest.mark.parametrize(
    "config",
    [
        {"enforce_eager": True},
        {"disagg_is_decode": True},
        {"kv_transfer_config": {"kv_connector": "mooncake", "kv_role": "kv_consumer"}},
    ],
)
def test_the_memory_plan_keeps_no_request_graph_reserve_where_none_is_recorded(
    monkeypatch, runner_module, config
):
    """An eager stage captures no graph, and a decode instance records no prefill
    graph (`_records_prefill_graphs`): neither keeps the `prefill_req_graphs`
    share, even with request buckets set."""
    import torch

    monkeypatch.setenv("ATOM_KV_MEMORY_PLAN", "1")
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    runner.label, runner.rank = "stage0", 0
    runner.warmup_max_tokens = lambda: 4096
    runner.attn_metadata_builder.prefill_req_graph_sizes = (1, 2)
    for key, value in config.items():
        setattr(runner.config, key, value)
    plans = []
    measure = runner._measured_memory_plan
    runner._measured_memory_plan = lambda *a: plans.append(measure(*a)) or plans[0]
    runner.get_num_blocks()
    assert dict(plans[0].reserves)["prefill_req_graphs"] == 0
