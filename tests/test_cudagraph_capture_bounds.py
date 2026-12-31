# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CUDAGraph decode buckets must stay inside what the scheduler can hand them.

`capture_cudagraph` used to filter capture sizes by `max_num_seqs` alone. That
is only one of the two bounds `Scheduler.schedule_decode` applies, and under
speculation it is not the one that binds: `mtp_k=3` turns 256 sequences into
1024 tokens, past a 512-token budget. Capturing there wrote past the per-token
forward buffers (sized `max_num_batched_tokens`) and surfaced as a bare
`could not broadcast input array from shape (1024,) into shape (512,)`.
"""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture(scope="module")
def model_runner(load):
    return load("atom.model_engine.model_runner")


@pytest.fixture
def max_schedulable_decode_bs(model_runner):
    return model_runner.max_schedulable_decode_bs


class TestMaxSchedulableDecodeBs:
    def test_sequence_count_binds_when_the_token_budget_is_ample(
        self, max_schedulable_decode_bs
    ):
        # Default serving shape: 16384 // 4 = 4096 sequences' worth of budget,
        # far past max_num_seqs, so the sequence cap is what's left.
        assert max_schedulable_decode_bs(256, 16384, 4) == 256

    def test_token_budget_binds_under_speculation(self, max_schedulable_decode_bs):
        # The regression: 256 sequences * (mtp_k=3 + 1) = 1024 > 512.
        assert max_schedulable_decode_bs(256, 512, 4) == 128

    def test_no_speculation_charges_one_token_per_sequence(
        self, max_schedulable_decode_bs
    ):
        assert max_schedulable_decode_bs(256, 512, 1) == 256

    @pytest.mark.parametrize("full_q_len", [1, 2, 4, 8])
    def test_bound_is_never_exceeded_by_the_bucket_it_admits(
        self, max_schedulable_decode_bs, full_q_len
    ):
        # The property the capture loop relies on: every admitted bs, at the
        # full speculative width, fits the token budget. Smaller q buckets fit
        # a fortiori, which is why one filter covers them all.
        budget = 512
        bs = max_schedulable_decode_bs(1024, budget, full_q_len)
        assert bs * full_q_len <= budget

    def test_budget_below_one_sequence_yields_zero_not_a_partial_bucket(
        self, max_schedulable_decode_bs
    ):
        # Caller turns this into an actionable assert rather than capturing a
        # bucket it cannot fill.
        assert max_schedulable_decode_bs(256, 2, 4) == 0

    def test_matches_the_scheduler_admission_loop(self, max_schedulable_decode_bs):
        # Mirrors `schedule_decode`: charge `tokens_per_decode_seq` per seq and
        # stop at either bound. Pins the two to each other rather than to a
        # comment — if the scheduler ever charges the replayed q instead of the
        # full width, this is what should fail.
        for max_num_seqs in (1, 7, 128, 256):
            for budget in (1, 4, 500, 512, 16384):
                for full_q_len in (1, 4, 8):
                    admitted, tokens = 0, 0
                    while admitted < max_num_seqs:
                        if tokens + full_q_len > budget:
                            break
                        tokens += full_q_len
                        admitted += 1
                    assert (
                        max_schedulable_decode_bs(max_num_seqs, budget, full_q_len)
                        == admitted
                    )


def _config(capture_sizes, *, max_num_seqs=256, tokens=16384, eager=False):
    return SimpleNamespace(
        capture_sizes=capture_sizes,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=tokens,
        enforce_eager=eager,
    )


class TestCapturedDecodeSizes:
    """The batch sizes `capture_cudagraph` captures, which the mono runners'
    AOT preloads build their kernels at too (`aot_keys.graph_rows`)."""

    def test_the_ladder_within_the_schedulable_bound_widest_first(self, model_runner):
        # mtp_k=3 under a 512-token budget: 128 sequences
        config = _config([1, 2, 4, 8, 16, 32, 64, 128, 256], tokens=512)
        assert model_runner.captured_decode_sizes(config, 4) == [
            128,
            64,
            32,
            16,
            8,
            4,
            2,
            1,
        ]

    def test_a_runners_own_ladder_replaces_the_configs(self, model_runner):
        # (the SP ladder, `split_rows_graph_ladder`)
        config = _config([1, 2, 4], max_num_seqs=30)
        sizes = model_runner.captured_decode_sizes(config, 1, [4, 8, 16, 30, 32])
        assert sizes == [30, 16, 8, 4]

    def test_eager_captures_none(self, model_runner):
        config = _config([1, 2, 4], eager=True)
        assert model_runner.captured_decode_sizes(config, 1) == []


def test_num_tokens_per_req(model_runner):
    """A decode graph's tokens a request: the draft tokens and one where the
    rank runs the drafter; one without a speculative config, or on a PP
    stage without the drafter."""
    spec = SimpleNamespace(num_speculative_tokens=5)
    config = SimpleNamespace(speculative_config=spec)
    assert model_runner.num_tokens_per_req(config) == 6
    assert model_runner.num_tokens_per_req(config, has_drafter=False) == 1
    plain = SimpleNamespace(speculative_config=None)
    assert model_runner.num_tokens_per_req(plain) == 1


class _CaptureSized(Exception):
    """Raised at ``capture_cudagraph``'s first look at its buffers, past
    its capture sizes."""


class _StopAtBuffers:
    def __contains__(self, name):
        raise _CaptureSized


def _capture_sizes(
    monkeypatch,
    load,
    model_runner,
    *,
    tr_hybrid=False,
    sp=1,
    num_speculative_tokens=None,
    has_drafter=False,
    **config,
):
    """``capture_cudagraph``'s capture sizes and the sizes it warned it
    dropped, stopped before it records anything: SP over ``sp`` ranks (none
    at 1), a speculative config of ``num_speculative_tokens`` draft tokens
    (none where None), and the runner with a drafter or not."""
    monkeypatch.setattr(
        load("atom.model_ops.dcp_ops"), "reset_dcp_mailbox_launches", lambda: None
    )
    monkeypatch.setattr(
        load("atom.distributed.indexer_cp"), "warmup_exchange", lambda *a: None
    )
    monkeypatch.setattr(
        model_runner, "torch_reserved_cap", SimpleNamespace(lift=lambda: None)
    )
    monkeypatch.setattr(model_runner, "sp_is_enabled", lambda: sp > 1)
    monkeypatch.setattr(model_runner, "get_sp_world_size", lambda: sp)
    warned = []
    logger = SimpleNamespace(
        info=lambda *args: None,
        warning=lambda msg, dropped, *args: warned.append(dropped),
    )
    monkeypatch.setattr(model_runner, "logger", logger)
    spec = None
    if num_speculative_tokens is not None:
        spec = SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
    runner = SimpleNamespace(
        _recapture=SimpleNamespace(configure_custom_all_reduce=lambda: None),
        config=SimpleNamespace(speculative_config=spec, **_config(**config).__dict__),
        device="cpu",
        capture_vote=None,
        _tr_hybrid_active=lambda: tr_hybrid,
        forward_vars=_StopAtBuffers(),
    )
    if has_drafter:
        runner.drafter = SimpleNamespace(mtp_k=num_speculative_tokens)
    with pytest.raises(_CaptureSized):
        model_runner.ModelRunner.capture_cudagraph(runner)
    return runner.capture_sizes, warned


def test_capture_takes_the_sp_ladder_under_tr_hybrid(monkeypatch, load, model_runner):
    """TR_HYBRID under SP captures the SP ladder (``split_rows_graph_ladder``):
    each rung rounded up to whole SP shards, the top one clamped to the
    schedulable bound, none dropped."""
    ladder = [1, 2, 4, 8, 16, 32]
    sizes, warned = _capture_sizes(
        monkeypatch,
        load,
        model_runner,
        tr_hybrid=True,
        sp=4,
        capture_sizes=ladder,
        max_num_seqs=30,
    )
    assert sizes == [30, 16, 8, 4] and warned == []
    # without TR_HYBRID, the config's ladder within the bound; the warning
    # names the sizes ``captured_decode_sizes`` dropped
    sizes, warned = _capture_sizes(
        monkeypatch,
        load,
        model_runner,
        tr_hybrid=False,
        sp=4,
        capture_sizes=ladder,
        max_num_seqs=30,
    )
    assert sizes == [16, 8, 4, 2, 1] and warned == [[32]]


@pytest.mark.parametrize(
    "has_drafter, captured, dropped",
    [
        # 3 draft tokens: 4 tokens a request, 512 // 4 = 128 requests
        (True, [128, 64, 32, 16, 8, 4, 2, 1], [[256]]),
        # the same runner without the drafter (a PP stage short of the
        # last): 1 token a request, max_num_seqs binds
        (False, [256, 128, 64, 32, 16, 8, 4, 2, 1], []),
    ],
)
def test_capture_charges_the_draft_tokens_where_the_rank_drafts(
    monkeypatch, load, model_runner, has_drafter, captured, dropped
):
    """Under a speculative config, capture charges a request its draft
    tokens and one only on a rank that runs the drafter."""
    sizes, warned = _capture_sizes(
        monkeypatch,
        load,
        model_runner,
        num_speculative_tokens=3,
        has_drafter=has_drafter,
        capture_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        tokens=512,
    )
    assert sizes == captured and warned == dropped


@pytest.mark.parametrize("sp", [2, 4, 8])
@pytest.mark.parametrize("max_bs", [1, 2, 6, 12, 250, 512])
def test_split_rows_graph_ladder_covers_every_schedulable_batch(
    model_runner, sp, max_bs
):
    # Rounding to SP multiples used to run past `max_bs` and get filtered out,
    # leaving the top batch sizes eager (or no ladder at all).
    ladder = model_runner.split_rows_graph_ladder(
        list(range(1, 9)) + list(range(16, 513, 16)), sp, max_bs
    )
    assert max(ladder) == max_bs
    assert len({-(-r // sp) for r in ladder}) == len(ladder)


def test_sp_token_graphs_are_bucketed_by_step_rows(monkeypatch, load, model_runner):
    # Under SP the recording unit runs this rank's shard of the step; its bucket
    # is the step's rows, which capture dedups on and a decode step looks up.
    region_graph = load("atom.utils.region_graph")
    forward_context = load("atom.utils.forward_context")
    sp_wrapper = load("atom.utils.sp_wrapper")
    ulysses_sp = load("atom.distributed.ulysses_sp")
    monkeypatch.setattr(ulysses_sp, "get_sp_world_size", lambda: 4)
    monkeypatch.setattr(
        load("aiter.dist.parallel_state"),
        "get_pcp_group",
        lambda: SimpleNamespace(rank_in_group=3),
    )
    state = SimpleNamespace(tr_graph=None, context=None)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: state)
    monkeypatch.setattr(sp_wrapper, "get_forward_context", lambda: state)
    monkeypatch.setattr(sp_wrapper, "sp_gather_tokens", lambda x, rows: x)
    monkeypatch.setattr(region_graph, "graph_pool", lambda: None)
    monkeypatch.setattr(region_graph, "drain_nccl_works", lambda: None)

    def record(forward, *args, pool=None, **kwargs):
        output = forward(*args, **kwargs)
        return SimpleNamespace(replay=output.clone), output

    monkeypatch.setattr(region_graph.TokenGraph, "_record", staticmethod(record))

    @region_graph.token_graph
    class Shard(torch.nn.Module):
        runs = 0

        def forward(self, ids, positions):
            Shard.runs += 1
            return torch.full((ids.shape[0], 1), positions.shape[0])

    model = sp_wrapper.SPModelWrapper(Shard())
    ids = torch.zeros(64, dtype=torch.int64)

    def step(rows, mode):
        state.tr_graph = mode
        state.context = forward_context.Context(positions=ids[:rows])
        return model(ids[:rows], ids[:rows])

    def recorded(rows):
        return forward_context.ForwardMode._running_tokens(
            is_prefill=False,
            unified=True,
            running_bs=rows,
            scheduled_tokens=rows,
            running_tokens_per_dp_rank=None,
            packed_decode=False,
            max_seqlen_q=1,
        )

    ladder = model_runner.split_rows_graph_ladder([1, 2, 4, 8, 16, 32], 4, 30)
    for rows in ladder:
        step(rows, "record")
    assert region_graph.TokenGraph.captured_sizes("decode") == (4, 8, 16, 30)
    runs = Shard.runs
    for rows in ladder:
        assert recorded(rows) == (rows, True)
        assert step(rows, "replay").unique().tolist() == [rows]
    assert Shard.runs == runs
    # 29 rows shard like 30 but no graph was recorded at 29.
    assert recorded(29) == (29, False)
    model.model.__dict__["_token_graph"].release_graphs()


@pytest.mark.parametrize("peer", ["get_dp_group", "get_tp_group", "get_pcp_group"])
def test_memory_guard_skips_a_bucket_any_peer_cannot_fit(
    monkeypatch, model_runner, peer
):
    # A rank with ample free memory must still skip the bucket a peer skips,
    # or the peers' captured collectives pair mismatched buckets.
    for name in ("get_dp_group", "get_tp_group", "get_pcp_group"):
        group = SimpleNamespace(world_size=4 if name == peer else 1, cpu_group=name)
        monkeypatch.setattr(model_runner, name, lambda group=group: group)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (40 << 30, 80 << 30))
    reduced = []

    def all_reduce(free, op, group):
        # group_min reduces negated values with MAX.
        assert op == torch.distributed.ReduceOp.MAX
        assert free.item() == -(40 << 30)
        reduced.append(group)
        free.fill_(-(5 << 30))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    from atom.model_engine.recapture import RunnerRecapture

    runner = SimpleNamespace(
        rank=0,
        _recapture=RunnerRecapture(),
        config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=model_runner.get_dp_group().world_size
            ),
            hf_config=SimpleNamespace(hidden_size=6144),
        ),
    )
    assert model_runner.ModelRunner._skip_token_bucket(runner, 1024)
    assert reduced == [peer]


def _bucket_runner(model_runner, own=None, limit=16384):
    """A runner whose attention builder declares ``own`` prefill buckets and
    whose warmup forward carries ``limit`` tokens."""
    runner = SimpleNamespace(
        attn_metadata_builder=SimpleNamespace(prefill_token_graph_sizes=own),
        warmup_max_tokens=lambda: limit,
    )
    runner.prefill_token_buckets = MethodType(
        model_runner.ModelRunner.prefill_token_buckets, runner
    )
    return runner


def test_prefill_buckets_are_the_variable_then_the_backends_then_the_default(
    monkeypatch, model_runner
):
    monkeypatch.delenv("ATOM_TOKEN_GRAPH_SIZES", raising=False)
    default = _bucket_runner(model_runner).prefill_token_buckets()
    assert default == [3072, 2048, 1024, 512, 256]
    # Largest first, once each, none past what one warmup forward carries.
    own = _bucket_runner(model_runner, (256, 2304, 4096, 2304, 0), limit=3000)
    assert own.prefill_token_buckets() == [2304, 256]
    # Set, even empty, the variable wins over the backend's own.
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "512,256")
    assert own.prefill_token_buckets() == [512, 256]
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "")
    assert own.prefill_token_buckets() == []


def test_prefill_token_graphs_are_recorded_largest_first_and_their_cost_logged(
    monkeypatch, model_runner
):
    # Each bucket's buffers are leading slices of the first recording's.
    monkeypatch.delenv("ATOM_TOKEN_GRAPH_SIZES", raising=False)
    runner = _bucket_runner(model_runner, (1024, 3072, 2304))
    passes, logged = [], []
    runner.rank = 0
    runner.running_tokens_per_dp_rank = np.zeros(1, dtype=np.int64)
    runner.attn_metadata_builder.build_for_token_graph_capture = lambda n: ("md", n)
    runner._build_capture = lambda build, n: build(n)
    runner.capture_vote = lambda: None
    runner._run_capture_prefill = lambda md, n, mode: passes.append(
        (n, int(runner.running_tokens_per_dp_rank[0]), mode)
    )
    free = iter([10 << 30, 9 << 30])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(free), 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        model_runner, "logger", SimpleNamespace(info=lambda f, *a: logged.append(f % a))
    )
    model_runner.ModelRunner._record_tr_graphs(runner)
    assert passes == [(n, n, m) for n in (3072, 2304, 1024) for m in (None, "record")]
    assert len(logged) == 1
    assert "free memory -1.00 GiB, torch reserved +0.00 GiB" in logged[0]
    # Nothing to record: no pass, no log line.
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "")
    passes.clear()
    model_runner.ModelRunner._record_tr_graphs(runner)
    assert passes == [] and len(logged) == 1


def _instance(role):
    """The config of an instance: serving (None), a RapidServe decode one, or
    a P/D one in ``role``."""
    pd = role in ("kv_producer", "kv_consumer")
    return SimpleNamespace(
        disagg_is_decode=role == "rapidserve",
        kv_transfer_config=(
            {"kv_connector": "mooncake", "kv_role": role} if pd else None
        ),
    )


@pytest.mark.parametrize(
    "declared, supports, role, env, largest",
    [
        ((256, 1024, 3072), True, None, None, 3072),  # scaled to 3072 rows
        ((256, 1024, 3072), True, None, "512,256", 512),  # the variable's largest
        ((256, 1024, 3072), True, None, "", 0),  # no bucket recorded
        ((256, 1024, 3072), False, None, None, 0),  # a backend that records none
        ((256, 1024, 3072), True, "rapidserve", None, 0),  # a decode instance
        ((256, 1024, 3072), True, "kv_consumer", None, 0),  # a P/D decode one
        ((256, 1024, 3072), True, "kv_producer", None, 3072),  # a P/D prefill one
        (None, True, None, None, 0),  # the variable's default buckets: not measured
    ],
)
def test_the_kv_budget_reserves_the_prefill_token_graphs(
    monkeypatch, model_runner, declared, supports, role, env, largest
):
    if env is None:
        monkeypatch.delenv("ATOM_TOKEN_GRAPH_SIZES", raising=False)
    else:
        monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", env)
    runner = _bucket_runner(model_runner, declared)
    runner.attn_metadata_builder.supports_token_graph = supports
    runner.config = _instance(role)
    runner._records_prefill_graphs = MethodType(
        model_runner.ModelRunner._records_prefill_graphs, runner
    )
    runner.warmup_max_tokens = lambda: 16384
    runner.warmup_tokens = 12000  # the rows the warmup ran, under the budget
    gib = 1 << 30
    reserve = model_runner.ModelRunner._prefill_token_graph_overhead(runner, 8 * gib)
    # The pool (twice the activations, scaled to the largest bucket) and 0.2 GiB
    # a recorded bucket.
    buckets = {3072: 3, 512: 2, 0: 0}[largest]
    assert reserve == int(2 * 8 * gib * largest / 12000 + buckets * 0.2 * gib)


@pytest.mark.parametrize(
    "role, records",
    [
        (None, True),
        ("kv_producer", True),
        ("kv_consumer", False),
        ("rapidserve", False),
    ],
)
def test_a_decode_instance_records_no_prefill_graphs(
    monkeypatch, model_runner, role, records
):
    # Whatever the model: DeepSeek-V4.1 and MiniMax-M3 record too.
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    runner.config = _instance(role)
    runner.attn_metadata_builder = SimpleNamespace(supports_token_graph=True)
    events = []
    runner._record_tr_graphs = lambda: events.append("token")
    runner._record_prefill_req_graphs = lambda: events.append("request")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    runner._record_prefill_graphs()
    # Either way the eager cache is released; main skipped that on a RapidServe
    # decode instance.
    assert events == (["token", "request"] if records else []) + ["empty"]


@pytest.mark.parametrize("tr_hybrid", [False, True])
def test_the_graph_estimate_adds_the_prefill_token_graphs(
    monkeypatch, model_runner, tr_hybrid
):
    gib = 1 << 30
    stats = {
        "allocated_bytes.all.peak": 15 * gib,
        "allocated_bytes.all.current": 10 * gib,
    }
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: stats)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            enforce_eager=False,
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1]),
            gpu_memory_utilization=0.9,
            max_num_batched_tokens=16,
            parallel_config=SimpleNamespace(data_parallel_size=1),
        ),
        _tr_hybrid_active=lambda: tr_hybrid,
        _token_graph_bytes_per_token=lambda: 0,
        _prefill_token_graph_overhead=lambda act: act // 5,
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 80 * gib))
    # The decode graphs' estimate (FULL: 0.2 of the warmup's activations; here
    # TR_HYBRID's is 0), the prefill buckets on top.
    estimate = model_runner.ModelRunner._estimate_cudagraph_overhead(runner)
    assert estimate == (0 if tr_hybrid else int(5 * gib * 0.2)) + gib
